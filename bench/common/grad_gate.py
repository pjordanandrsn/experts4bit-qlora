#!/usr/bin/env python3
"""grad_gate.py -- did the faster arm compute the same gradients? One step of it against a reference arm, before any speed is read.

A step that skips part of the backward is faster. From 0.49.0 to 0.60.0 one memory setting left the attention adapters of the layers it
touched without a gradient, 24 of 36 on a three-layer model with every layer kept, and the layers below them with wrong ones. The loss was
right, and torch only warned. No clock can see that, so a lane that claims training speed records this gate for each arm, outside its timed
window, and its reducer passes every speed through ``speed_reading``.

    import grad_gate
    model_a.train(); model_b.train()                         # as the arms train: that fault does not run in eval mode, so read() refuses it
    ref = grad_gate.read(model_a, backward_a, arm="reference", base=base, batch=batch, objective=obj, commits=commits)
    again = grad_gate.read(model_a, backward_a, arm="reference", base=base, batch=batch, objective=obj, commits=commits)
    new = grad_gate.read(model_b, backward_b, arm="fused", base=base, batch=batch, objective=obj, commits=commits)
    record = grad_gate.compare(ref, new, control=again)      # verdict PASS, DIFFER or VOID; again: the reference, read a second time
    grad_gate.write(record, "grad_gate-fused.json")

    backward   runs ONE optimizer step's forward and backward (every micro-batch), as the arm trains, and returns the loss, or a list of them
    base       the frozen start, equal in both arms: {"model": "<repo>@<revision>", "quantization": "nf4", ...}
    batch      {"input_ids": tensor, "labels": tensor, ...}; hashed
    objective  the loss in words, its divisor included: "mean CE over 1,024 label tokens, 4 micro-batches"
    commits    {"experts4bit-qlora": "<40 hex>", "grouped-nf4-gemm": "<40 hex>"}, what is installed

WHAT IS EXPECTED is the adapters that are INSTALLED (``installed_adapters``), never the tensors that happened to get a gradient. Another
framework, or an arm that freezes some adapters on purpose, passes ``expected=[(name, parameter), ...]``, one name for one tensor in both arms.
Any other parameter set to train is refused until ``left_out=["model.layers.*.mlp.gate.weight"]`` names it; the record lists it. A speed whose
record left an installed adapter out reads VOID until the reducer names that adapter too.

THE START. LoRA's B begins at zero, and then every A has a zero gradient: a first step tests half the adapters. So ``read`` gives every
expected tensor small seeded values, by name and exact in bf16, the same in both arms whatever their init or dtype.

WHAT IS PUT BACK, also after a crash: the expected tensors' values, torch's random state on the CPU and every CUDA device, and no gradients.
NOT put back: buffers (a quantized model's are its weights), Python's and numpy's random state, the allocator's peak counters. A kit that
reads this gate before a timed window in the same process resets the peak counters after it.

DIFFER: an expected gradient of the new arm is missing, not finite, all zero, or not the reference's. That means not the same bytes; +0 and -0
count as equal, and ``zero_signs`` says how many tensors differ in nothing else. An arm that changes a precision or the order of a sum cannot meet that, and passes ``tolerance={"relative": 0.01, "reason":
"...", "registered": "bench/x/X-PREREG.md#gradients"}``: the largest ||new - ref|| / ||ref|| of any one tensor, at most CAP, written before the
run in the registration, which is a file here: at that path, or by its name beside this file or in the working directory, as a flat staging
folder holds it. Call ``check_tolerance(tolerance)`` before the first reading, or a misnamed file shows only when the box has run. An adapter over all experts is one tensor: each expert's slice (each group's, where experts share
an adapter) is held to the bar on its own. A slice that lost its gradient is DIFFER whatever its share of the tensor, and so is one that has a
gradient where the reference has none. So is a row of a matrix, one rank or one output, that lost its gradient. A slice that is zero in both is
no fault: the batch never reached it, and ``slices`` counts it.

VOID: the comparison proves nothing. The arms do not share start, batch or objective, or have one name; the reference itself lacks a gradient,
or has one that is all zero (two zeros agree and say nothing); ``control`` shows that the reference does not repeat itself; or the record is
incomplete. VOID and DIFFER both leave the speed unread.

THE REPEAT: ``repeat(ref, again)`` holds two readings of ONE arm, same name and commits, against each other, and never takes a tolerance.
``compare`` runs it on ``control`` by itself. A kit that wants the answer before it reads another arm calls it and writes its record, whose
``kind`` is "repeat": it says that the arm repeats itself, never that another arm is right, and ``speed_reading`` refuses it.

Two processes: ``save(reading, path)`` in each, then

    python3 grad_gate.py repeat REF.pt REF2.pt --out grad_gate-repeat.json
    python3 grad_gate.py compare REF.pt NEW.pt --out grad_gate-fused.json [--control REF2.pt] [--relative 0.01 --reason ... --registered ...]
    python3 grad_gate.py check grad_gate-fused.json        exit 0 PASS, 1 DIFFER, 2 VOID

Reading a record needs only the standard library. For 48 layers, 128 experts and rank 16 a reading takes about 13 s and 2.5 GB of host memory
(half in bf16), a comparison about 14 s, and nothing stays on the card.
"""
from __future__ import annotations

import argparse
import contextlib
import fnmatch
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

SCHEMA = "grad-gate/1"
#: The scale of the seeded adapter values: about a fresh lora_A's on a 2,048-wide layer.
SCALE = 1e-2
#: No registration may allow more than this, per tensor and per slice.
CAP = 0.05
#: A record names at most this many tensors of each kind; the counts are always whole.
SHOWN = 8
FAULTS = ("missing", "not_finite", "zero", "different")
#: What two arms must share for a comparison to mean anything.
SHARED = ("base", "objective", "seed", "adapters_sha256", "batch_sha256", "left_out")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")
#: What a registration's file is called.
PREREG = re.compile(r"(?:^|/)[^/\s]*PREREG[^/\s]*\.md$")


# -- one arm -------------------------------------------------------------------------------------------------------------------------
def installed_adapters(model) -> list:
    """``[(name, parameter)]`` of every adapter tensor this package installed on ``model``, whether or not it is set to train."""
    from experts4bit_qlora.lora import ExpertsLoRA, LoRALinear
    return [(f"{name}.{n}" if name else n, p) for name, mod in model.named_modules() if isinstance(mod, (ExpertsLoRA, LoRALinear))
            for n, p in mod.named_parameters(recurse=False) if "lora" in n]


def _sha(items) -> str:
    """sha256 over ``(name, tensor)`` pairs by name, shape and bytes; floating tensors as fp32, so bf16 and fp32 copies agree."""
    import torch
    h = hashlib.sha256()
    for name, t in sorted(items, key=lambda x: x[0]):
        t = t.detach().to("cpu")
        t = (t.float() if t.is_floating_point() else t.to(torch.int64)).contiguous()
        h.update(f"{name}|{tuple(t.shape)}|".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().data)
    return h.hexdigest()


def batch_sha256(batch) -> str:
    """The digest a record holds of its batch: a kit takes it of the timed batch too, for ``speed_reading``."""
    if not batch:
        raise ValueError("grad_gate: the batch is empty: pass the tensors of the step, {'input_ids': ..., 'labels': ...}")
    return _sha(batch.items())


def _seed_values(named, seed):
    import torch
    for name, p in named:
        g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f"{seed}|{name}".encode()).digest()[:7], "big"))
        p.copy_((torch.randn(p.shape, generator=g) * SCALE).to(torch.bfloat16).to(p.dtype))


def _must_train(watched):
    """Refuse eval mode anywhere in ``watched``, ``{module: name}``: checkpointing and dropout are off there."""
    off = [name for m, name in watched.items() if not m.training]
    if off:
        raise ValueError(f"grad_gate: call model.train() first; in eval mode are {off[:SHOWN]}. The gate must run the path that trains, "
                         "and from_pretrained returns eval mode")


@contextlib.contextmanager
def _watch(watched):
    """``_must_train`` at each call of a watched module, for a step that switches the mode and back. A global hook: a hook on a module would
    change the path, since the engines leave a hooked module unfused or refuse it."""
    from torch.nn.modules.module import register_module_forward_pre_hook

    def look(module, _args):
        if module in watched and not module.training:
            _must_train({module: watched[module]})
    hook = register_module_forward_pre_hook(look)
    try:
        yield
    finally:
        hook.remove()


def _left_out(model, named, patterns) -> dict:
    """What is not expected: ``trains``, the parameters set to train, refused unless ``patterns`` names them; ``adapters``, the installed ones."""
    ids = {id(p) for _, p in named}
    trains = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in ids]
    unnamed = [n for n in trains if not any(fnmatch.fnmatchcase(n, x) for x in patterns)]
    if unnamed:
        raise ValueError(f"grad_gate: {len(unnamed)} parameter(s) train but are not expected, such as {unnamed[:SHOWN]}: pass them in "
                         "expected=, or name them in left_out=")
    try:
        adapters = [n for n, p in installed_adapters(model) if id(p) not in ids]
    except ImportError:                                      # another framework's model, without this package
        adapters = []
    return {"trains": sorted(trains), "adapters": sorted(adapters)}


def _loss(x):
    """A step's loss as numbers: one, or a list where the step returns one per micro-batch."""
    many = isinstance(x, (list, tuple)) or getattr(x, "dim", int)() > 0
    return [float(v) for v in x] if many else float(x)


def _plain(x):
    """``x`` as JSON gives it back (a tuple is a list), so that a live value and one from a file compare equal."""
    return json.loads(json.dumps(x))


def read(model, backward, *, arm, base, batch, objective, commits, expected=None, left_out=(), seed=0) -> dict:
    """One arm's reading: every expected tensor's gradient (None if it got none) after ``backward()``, and what identifies the step."""
    import torch
    named = list(installed_adapters(model) if expected is None else expected)
    names = [n for n, _ in named]
    ids = {id(p) for _, p in named}
    if not named or len(set(names)) != len(names) or len(ids) != len(named):
        raise ValueError("grad_gate: the expected tensors must be a non-empty list, one name for one tensor")
    batch_sha = batch_sha256(batch)
    watched = {m: n or type(m).__name__ for n, m in model.named_modules() if m is model or any(id(p) in ids for p in m.parameters())}
    _must_train(watched)
    others = _left_out(model, named, left_out)
    before = [p.detach().to("cpu", copy=True) for _, p in named]
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            torch.manual_seed(seed)
            with torch.no_grad():
                _seed_values(named, seed)
            start = _sha(named)
            model.zero_grad(set_to_none=True)
            for _, p in named:
                p.grad = None
            with _watch(watched):
                loss = _loss(backward())
            grads = {n: None if p.grad is None else p.grad.detach().to("cpu", copy=True) for n, p in named}
            if _sha(named) != start:
                raise ValueError("grad_gate: backward() changed the adapters: it must take no optimizer step")
            _must_train(watched)
    finally:
        with torch.no_grad():
            for (_, p), t in zip(named, before):
                p.copy_(t)
                p.grad = None
        model.zero_grad(set_to_none=True)
    return {"schema": SCHEMA, "reading": os.urandom(8).hex(), "arm": str(arm), "mode": "train", "loss": loss, "objective": str(objective),
            "base": _plain(base), "commits": _plain(commits), "seed": seed, "adapters_sha256": start, "batch_sha256": batch_sha,
            "expected_from": "installed adapters" if expected is None else "the caller", "left_out": others,
            "frozen": sorted(n for n, p in named if not p.requires_grad), "grads": grads}


def table(reading) -> list:
    """One row for each expected tensor of a reading: name, missing, finite, zero, norm, and the sha256 of its gradient's own bytes."""
    import torch
    rows = []
    for name, g in sorted(reading["grads"].items()):
        row = {"name": name, "missing": g is None, "finite": None, "zero": None, "norm": None, "sha256": None}
        if g is not None:
            row.update(finite=bool(torch.isfinite(g).all()), zero=not g.any(), norm=g.double().norm().item(),
                       sha256=hashlib.sha256(g.contiguous().reshape(-1).view(torch.uint8).numpy().data).hexdigest())
        rows.append(row)
    return rows


def save(reading, path):
    import torch
    torch.save(reading, path)


def load(path) -> dict:
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


# -- two arms ------------------------------------------------------------------------------------------------------------------------
def _gap(r, t) -> dict:
    """``t`` against ``r``: ``same`` values; ``signs``, the same but for the sign of a zero; ``relative``, the largest ||t - r|| / ||r||, None
    where there is no such number; ``at``, its slice. A tensor of three dimensions holds one adapter per expert or group and is read slice by
    slice, so that none can hide in the norm of the others: ``slices``, how many; ``idle``, how many are zero in both. ``dead``: the first slice, or
    row of a matrix, that is zero here and not in ``r``."""
    import torch
    parts = r.dim() >= 3
    out = {"same": False, "signs": False, "relative": None, "at": None, "dead": None, "slices": r.shape[0] if parts else 0, "idle": 0}
    if r.shape != t.shape:
        return out
    if parts:
        out["idle"] = int((~r.flatten(1).any(dim=1) & ~t.flatten(1).any(dim=1)).sum())
    if r.dtype == t.dtype and torch.equal(r, t):
        out.update(same=True, relative=0.0, signs=not torch.equal(torch.signbit(r), torch.signbit(t)))
        return out
    a, b = (x.double().flatten(1) if parts else x.double().reshape(1, -1) for x in (r, t))
    size, gap = a.norm(dim=1), (b - a).norm(dim=1)
    rel = torch.where(size > 0, gap / size.clamp_min(torch.finfo(torch.float64).tiny), torch.where(gap > 0, math.inf, 0.0))
    x, y = (r, t) if r.dim() == 2 else (a, b)
    i, dead = int(rel.argmax()), (x.any(dim=1) & ~y.any(dim=1)).nonzero()
    out.update(relative=rel[i].item() if math.isfinite(rel[i].item()) else None, at=i if parts else None)
    if len(dead):
        out["dead"] = int(dead[0])
    return out


def _registration_sha(tolerance):
    """The digest of the file ``registered`` names; None if it is no ``*PREREG*.md`` or is not here."""
    path = str((tolerance or {}).get("registered") or "").split("#")[0]
    if not PREREG.search(path):
        return None
    flat = [root / Path(path).name for root in (Path.cwd(), Path(__file__).resolve().parent)]
    for f in (*(root / path for root in (Path.cwd(), *Path(__file__).resolve().parents)), *flat):
        if f.is_file():
            return hashlib.sha256(f.read_bytes()).hexdigest()
    return None


def check_tolerance(tolerance):
    """Raise if ``compare`` would read VOID on this tolerance. A kit calls it before its first reading, from the folder it runs in.
    None, the default of ``compare``, holds the arms to the same bytes and needs no file."""
    if tolerance is None:
        return
    why = _bad_tolerance({**tolerance, "registered_sha256": _registration_sha(tolerance)})
    if why:
        raise ValueError(f"grad_gate: {why}")


def _hold(kind, reference, new, tolerance=None, control=None) -> dict:
    import torch
    a, b = reference["grads"], new["grads"]
    names = sorted(a.keys() | b.keys())
    found = {k: [] for k in ("reference_unusable", "reference_zero", *FAULTS)}
    same, signs, slices, idle, worst = 0, 0, 0, 0, None
    for n in names:
        r, t = a.get(n), b.get(n)
        sound = r is not None and bool(torch.isfinite(r).all())
        if not sound:
            found["reference_unusable"].append(n)
        elif not r.any():
            found["reference_zero"].append(n)
        if t is None:
            found["missing"].append(n)
        elif not torch.isfinite(t).all():
            found["not_finite"].append(n)
        elif sound:
            g = _gap(r, t)
            same, signs, slices, idle = same + g["same"], signs + g["signs"], slices + g["slices"], idle + g["idle"]
            if g["same"]:
                continue
            if worst is None or (worst["relative"] is not None and (g["relative"] is None or g["relative"] > worst["relative"])):
                worst = {"name": n, "slice": g["at"], "relative": g["relative"]}
            if g["dead"] is not None:
                found["zero"].append(f"{n}[{g['dead']}]" if t.any() else n)
            elif tolerance is None or g["relative"] is None or not g["relative"] <= tolerance["relative"]:
                found["different"].append(n)
    record = {
        "schema": SCHEMA, "kind": kind, "reference": reference["arm"], "arm": new["arm"],
        "readings": {"reference": reference["reading"], "arm": new["reading"]}, "mode": {"reference": reference["mode"], "arm": new["mode"]},
        "loss": {k: x["loss"] if _finite(x["loss"]) else str(x["loss"]) for k, x in (("reference", reference), ("arm", new))},
        "losses_equal": reference["loss"] == new["loss"],
        "expected": len(names), "expected_from": {"reference": reference["expected_from"], "arm": new["expected_from"]},
        "names_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
        "left_out": {"count": len({*new["left_out"]["trains"], *new["left_out"]["adapters"]}), "names": new["left_out"]["trains"][:SHOWN],
                     "adapters": new["left_out"]["adapters"]},
        "frozen": {"reference": len(reference["frozen"]), "arm": len(new["frozen"])},
        "same_bytes": same, "zero_signs": signs, **{k: len(v) for k, v in found.items()},
        "examples": {k: v[:SHOWN] for k, v in found.items() if v}, "worst": worst,
        "slices": {"compared": slices, "not_exercised": idle},
        "tolerance": None if tolerance is None else {**{k: tolerance.get(k) for k in ("relative", "reason", "registered")},
                                                     "registered_sha256": _registration_sha(tolerance)},
        "control": control, "unlike": [k for k in SHARED if reference[k] != new[k]],
        **{k: new[k] for k in ("base", "objective", "seed", "adapters_sha256", "batch_sha256")},
        "commits": {"reference": reference["commits"], "arm": new["commits"]}}
    record["verdict"] = _read(record)[0]
    return record


def repeat(reference, again) -> dict:
    """The record of one arm read twice: PASS if every gradient came back the same. It never takes a tolerance, and proves no other arm."""
    return _hold("repeat", reference, again)


def compare(reference, new, tolerance=None, *, control=None) -> dict:
    """The record of ``new`` held against ``reference``: counts, the worst difference, the digests, and the ``verdict`` read from them.
    ``control``: a second reading of the reference arm. Without it, a reference that is not deterministic reads as an arm that differs."""
    if control is not None:
        r = repeat(reference, control)
        control = {"reading": control["reading"], "verdict": r["verdict"], "why": verdict(r)[1], "examples": r["examples"], "worst": r["worst"]}
    return _hold("arms", reference, new, tolerance, control)


def write(record, path):
    text = json.dumps(record, indent=1, sort_keys=True, allow_nan=False) + "\n"        # whole, or no file
    Path(path).write_text(text, encoding="utf-8")


# -- a record, read with the standard library ----------------------------------------------------------------------------------------
def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _finite(x) -> bool:
    return all(map(_number, x)) and bool(x) if isinstance(x, list) else _number(x)


def _pair(r, key) -> tuple:
    x = r.get(key)
    return (x.get("reference"), x.get("arm")) if isinstance(x, dict) else (None, None)


def _frozen_hint(r) -> str:
    return " (some are set not to train: if that is meant, pass expected= with those that do)" if any(_pair(r, "frozen")) else ""


def _bad_tolerance(tol):
    """Why a tolerance does not stand, or None."""
    if not (isinstance(tol, dict) and _number(tol.get("relative")) and 0 < tol["relative"] <= CAP):
        return f"the tolerance is not a number above 0 and at most {CAP}"
    if not str(tol.get("reason") or "").strip():
        return "the tolerance names no reason"
    if not _SHA.match(str(tol.get("registered_sha256"))):
        return f"the registration of the tolerance, {tol.get('registered')!r}, is no *PREREG*.md that was found"
    return None


def _void(r) -> list:
    """Why the comparison proves nothing."""
    out, n, tol, control = [], r["expected"], r.get("tolerance"), r.get("control")
    arms, twice = (r.get("reference"), r.get("arm")), r.get("kind") == "repeat"
    if r.get("kind") not in ("arms", "repeat"):
        out.append("the record does not say what kind it is")
    if not all(isinstance(x, str) and x.strip() for x in arms):
        out.append("an arm has no name")
    elif twice != (arms[0] == arms[1]):
        out.append(f"a repeat reads one arm twice, not {arms[0]!r} and {arms[1]!r}" if twice else f"both arms are named {arms[0]!r}")
    if twice and _pair(r, "commits")[0] != _pair(r, "commits")[1]:
        out.append("a repeat has one set of package commits")
    if twice and (tol is not None or control is not None):
        out.append("a repeat takes no tolerance and no control")
    if control is not None and (not isinstance(control, dict) or control.get("verdict") != "PASS"):
        why = control.get("why") if isinstance(control, dict) else None
        out.append(f"the reference does not repeat itself: {'; '.join(why) if isinstance(why, list) else 'its control is not readable'}")
    ids = [*_pair(r, "readings"), *([control.get("reading")] if isinstance(control, dict) else [])]
    if not all(isinstance(x, str) and x for x in ids) or len(set(ids)) != len(ids):
        out.append("the readings are not separate ones")
    if _pair(r, "mode") != ("train", "train"):
        out.append("an arm was not read in train mode")
    if not n:
        out.append("no gradient was expected")
    if r["reference_unusable"]:
        out.append(f"the reference itself lacks a finite gradient for {r['reference_unusable']} of {n}{_frozen_hint(r)}")
    if r["reference_zero"]:
        out.append(f"{r['reference_zero']} of {n} reference gradients are all zero")
    if r.get("unlike") != []:
        out.append(f"the arms do not share {r.get('unlike')}")
    if not (isinstance(r.get("base"), dict) and r["base"] and str(r.get("objective") or "").strip()):
        out.append("the frozen start or the objective is not named")
    if any(not _SHA.match(str(r.get(k))) for k in ("adapters_sha256", "batch_sha256", "names_sha256")):
        out.append("a digest is missing")
    if not all(_finite(x) for x in _pair(r, "loss")):
        out.append("a loss is missing or not finite")
    for k, c in zip(("reference", "new"), _pair(r, "commits")):
        if not (isinstance(c, dict) and c and all(_COMMIT.match(str(v)) for v in c.values())):
            out.append(f"the {k} arm's package commits are not full hashes")
    if tol is not None and _bad_tolerance(tol):
        out.append(_bad_tolerance(tol))
    return out


def _differ(r) -> list:
    """How the new arm's gradients are not the reference's."""
    n, tol, worst = r["expected"], r.get("tolerance"), r.get("worst")
    words = ("missing", "not finite", "all zero, whole or in a slice or row, where the reference is not", "different")
    out = [f"{r[k]} of {n} gradients {w}{_frozen_hint(r) if k == 'missing' else ''}" for k, w in zip(FAULTS, words) if r[k]]
    if not out and r["same_bytes"] != n:                       # the counts say no fault: the rest must be inside the tolerance
        rel = worst.get("relative") if isinstance(worst, dict) else None
        if tol is None or not _number(rel) or rel > tol["relative"]:
            out.append(f"{n - r['same_bytes']} of {n} gradients are not the same bytes, the worst by {rel}")
    return out


def _read(r) -> tuple:
    counts = ("expected", "same_bytes", "zero_signs", "reference_unusable", "reference_zero", *FAULTS)
    if any(not isinstance(r.get(k), int) or isinstance(r[k], bool) or r[k] < 0 for k in counts):
        return "VOID", ["a count is missing"]
    void = _void(r)
    if void:
        return "VOID", void
    differ = _differ(r)
    return ("DIFFER", differ) if differ else ("PASS", [])


def verdict(record) -> tuple:
    """``("PASS", [])``, or ``"DIFFER"`` / ``"VOID"`` with the reasons. Read again from the counts, so an edited verdict is no pass."""
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        return "VOID", [f"no {SCHEMA} record"]
    out = _read(record)
    return out if out[0] == record.get("verdict") else ("VOID", [f"the record says {record.get('verdict')!r}, its counts say {out[0]}", *out[1]])


def _notes(r) -> list:
    """What a passing record leaves open."""
    out, left, slices = [], r.get("left_out"), r.get("slices")
    if r["kind"] == "arms" and r.get("control") is None:
        out.append("no control: whether the reference repeats itself was not read")
    if isinstance(left, dict) and left.get("count"):
        names = [*dict.fromkeys([*(left.get("names") or []), *(left.get("adapters") or [])])]            # an adapter that trains is in both
        out.append(f"{left['count']} parameters left out, such as {names[:SHOWN]}")
    if r["zero_signs"]:
        out.append(f"{r['zero_signs']} but for the sign of a zero")
    if isinstance(slices, dict) and slices.get("not_exercised"):
        out.append(f"{slices['not_exercised']} of {slices.get('compared')} expert slices not exercised by this batch")
    if r.get("losses_equal") is not True:
        out.append("the losses are not equal")
    return out


def speed_reading(reading, record, *, arm, commits, base, batch_sha256, objective, left_out=()) -> tuple:
    """``(reading, [])`` if ``record`` passed for the timed run described here, else ``("VOID", reasons)``: what a reducer publishes for a
    training speed. ``record``: the loaded JSON, or None if there is none. The rest is the TIMED run's own, from its receipts. ``left_out``:
    patterns for the installed adapters that the gate was told to leave out; any other that it left out makes the speed VOID."""
    says, why = verdict(record)
    if says == "PASS" and record["kind"] != "arms":
        why = ["the gradient record only shows that one arm repeats itself"]
    elif says == "PASS":
        timed = {"arm": arm, "package commits": _plain(commits), "frozen start": _plain(base), "batch": batch_sha256, "objective": objective}
        gated = {"arm": record["arm"], "package commits": record["commits"]["arm"], "frozen start": record["base"],
                 "batch": record["batch_sha256"], "objective": record["objective"]}
        why = [f"the gradient record's {k} is {gated[k]!r}, the timed run's {timed[k]!r}" for k in timed if gated[k] != timed[k]]
        left = record.get("left_out") if isinstance(record.get("left_out"), dict) else {"count": None}
        if left.get("count") != 0:                               # (a record of the first version has no list of adapters)
            adapters = left.get("adapters")
            unnamed = [n for n in adapters if not any(fnmatch.fnmatchcase(n, x) for x in left_out)] if isinstance(adapters, list) else ["unknown"]
            if unnamed:
                why.append(f"the gradient record left out {len(unnamed)} installed adapter tensor(s), such as {unnamed[:SHOWN]}")
    return ("VOID", why) if why else (reading, [])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the gradient gate before a training speed claim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("compare", "repeat"):
        c = sub.add_parser(cmd)
        c.add_argument("reference")
        c.add_argument("new")
        c.add_argument("--out", required=True)
    c = sub.choices["compare"]
    c.add_argument("--control", help="a second reading of the reference arm")
    c.add_argument("--relative", type=float)
    c.add_argument("--reason", default="")
    c.add_argument("--registered", default="")
    sub.add_parser("check").add_argument("record")
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        tol = None if a.relative is None else {"relative": a.relative, "reason": a.reason, "registered": a.registered}
        record = compare(load(a.reference), load(a.new), tol, control=load(a.control) if a.control else None)
        write(record, a.out)
    elif a.cmd == "repeat":
        record = repeat(load(a.reference), load(a.new))
        write(record, a.out)
    else:
        with open(a.record, encoding="utf-8") as f:
            record = json.load(f)
    says, why = verdict(record)
    notes = [f"{record['expected']} compared, {record['same_bytes']} the same", *_notes(record)] if says == "PASS" else []
    print(f"{'REPEAT' if isinstance(record, dict) and record.get('kind') == 'repeat' else 'GRADIENTS'} {says}: " + "; ".join(why or notes))
    return {"PASS": 0, "DIFFER": 1}.get(says, 2)


if __name__ == "__main__":
    sys.exit(main())
