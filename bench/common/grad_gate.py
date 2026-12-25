#!/usr/bin/env python3
"""grad_gate.py -- did the faster arm compute the same gradients? One step of it against a reference arm, before any speed is read.

A step that skips part of the backward is faster. From 0.49.0 to 0.60.0 one memory setting left the attention adapters of the layers it
touched without a gradient: 24 of 36 on a three-layer model with every layer kept. The loss was right, and torch only warned. No clock can see
that, so a lane that claims training speed records this gate for each arm, outside its timed window, and a reducer reads no win without the
record (``speed_reading``).

    import grad_gate
    ref = grad_gate.read(model_a, backward_a, arm="reference", base=base, batch=batch, objective=obj, commits=commits)
    new = grad_gate.read(model_b, backward_b, arm="fused", base=base, batch=batch, objective=obj, commits=commits)
    record = grad_gate.compare(ref, new, control=again)      # verdict PASS, DIFFER or VOID; again: the reference, read a second time
    grad_gate.write(record, "grad_gate-fused.json")

    backward   runs ONE optimizer step's forward and backward (every micro-batch), as the arm trains, and returns the loss
    base       the frozen start, equal in both arms: {"model": "<repo>@<revision>", "quantization": "nf4", ...}
    batch      {"input_ids": tensor, "labels": tensor, ...}; hashed
    objective  the loss in words, its divisor included: "mean CE over 1,024 label tokens, 4 micro-batches"
    commits    {"experts4bit-qlora": "<40 hex>", "grouped-nf4-gemm": "<40 hex>"}, what is installed

WHAT IS EXPECTED is the adapters that are INSTALLED (``installed_adapters``), never the tensors that happened to get a gradient. Another
framework, or an arm that trains only some adapters, passes ``expected=[(name, parameter), ...]`` with one name for one tensor in both arms.

THE START. LoRA's B begins at zero, and then every A has a zero gradient: a first step tests half the adapters. So ``read`` gives every
expected tensor small seeded values, by name and exact in bf16, the same in both arms whatever their init or dtype. It puts the weights, the
random state and the empty gradients back, so the arm then trains as if it had not run.

DIFFER: an expected gradient of the new arm is missing, not finite, all zero, or not the reference's. That means not the same bytes (the sign of
a zero aside). An arm that changes a precision or the order of a sum cannot meet that, and passes ``tolerance={"relative": 0.01, "reason":
"...", "registered": "bench/x/X-PREREG.md#gradients"}``: the largest ||new - ref|| / ||ref|| of any one tensor, written in the registration
before the run.

VOID: the comparison proves nothing. The arms do not share start, batch or objective; the reference itself lacks a gradient, or has one that is
all zero (two zeros agree and say nothing); ``control`` shows that the reference does not repeat itself; or the record is incomplete. VOID and
DIFFER both leave the speed unread.

Two processes: ``save(reading, path)`` in each, then

    python3 grad_gate.py compare REF.pt NEW.pt --out grad_gate-fused.json [--control REF2.pt] [--relative 0.01 --reason ... --registered ...]
    python3 grad_gate.py check grad_gate-fused.json        exit 0 PASS, 1 DIFFER, 2 VOID

Reading a record needs only the standard library.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys

SCHEMA = "grad-gate/1"
#: The scale of the seeded adapter values: about a fresh lora_A's on a 2,048-wide layer.
SCALE = 1e-2
#: A record names at most this many tensors of each kind of failure; the counts are always whole.
SHOWN = 8
FAULTS = ("missing", "not_finite", "zero", "different")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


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


def _seed_values(named, seed):
    import torch
    for name, p in named:
        g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f"{seed}|{name}".encode()).digest()[:7], "big"))
        p.copy_((torch.randn(p.shape, generator=g) * SCALE).to(torch.bfloat16).to(p.dtype))


def read(model, backward, *, arm, base, batch, objective, commits, expected=None, seed=0) -> dict:
    """One arm's reading: every expected tensor's gradient (None if it got none) after ``backward()``, and what identifies the step."""
    import torch
    named = list(installed_adapters(model) if expected is None else expected)
    names = [n for n, _ in named]
    if not named or len(set(names)) != len(names) or len({id(p) for _, p in named}) != len(named):
        raise ValueError("grad_gate: the expected tensors must be a non-empty list, one name for one tensor")
    before = [p.detach().to("cpu", copy=True) for _, p in named]
    devices = sorted({p.device.index for _, p in named if p.device.type == "cuda"})
    try:
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            with torch.no_grad():
                _seed_values(named, seed)
            start = _sha(named)
            model.zero_grad(set_to_none=True)
            for _, p in named:
                p.grad = None
            loss = backward()
            grads = {n: None if p.grad is None else p.grad.detach().to("cpu", copy=True) for n, p in named}
    finally:
        with torch.no_grad():
            for (_, p), t in zip(named, before):
                p.copy_(t)
                p.grad = None
        model.zero_grad(set_to_none=True)
    return {"schema": SCHEMA, "arm": str(arm), "loss": float(loss), "objective": str(objective), "base": dict(base), "commits": dict(commits),
            "seed": seed, "adapters_sha256": start, "batch_sha256": _sha(batch.items()), "grads": grads}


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
def _shared(x, y) -> list:
    return [k for k in ("base", "objective", "seed", "adapters_sha256", "batch_sha256") if x[k] != y[k]]


def _gap(r, t) -> tuple:
    """``(the same bytes?, ||t - r|| / ||r||)``; None where there is no such number."""
    import torch
    if r.shape == t.shape and r.dtype == t.dtype and torch.equal(r, t):
        return True, 0.0
    if r.shape != t.shape or not r.any() or not torch.isfinite(t).all():
        return False, None
    return False, ((t.double() - r.double()).norm() / r.double().norm()).item()


def compare(reference, new, tolerance=None, *, control=None) -> dict:
    """The record of ``new`` held against ``reference``: counts, the worst difference, the digests, and the ``verdict`` read from them.
    ``control``: a second reading of the reference arm. Without it, a reference that is not deterministic reads as an arm that differs."""
    import torch
    a, b = reference["grads"], new["grads"]
    names = sorted(a.keys() | b.keys())
    found = {k: [] for k in ("reference_unusable", "reference_zero", "reference_unrepeated", *FAULTS)}
    same, worst = 0, None

    def far(equal, rel):
        return not equal and (tolerance is None or rel is None or not rel <= tolerance["relative"])
    for n in names:
        r, t = a.get(n), b.get(n)
        sound = r is not None and bool(torch.isfinite(r).all())
        if not sound:
            found["reference_unusable"].append(n)
        elif not r.any():
            found["reference_zero"].append(n)
        if sound and control is not None:
            again = control["grads"].get(n)
            if again is None or far(*_gap(r, again)):
                found["reference_unrepeated"].append(n)
        if t is None:
            found["missing"].append(n)
        elif not torch.isfinite(t).all():
            found["not_finite"].append(n)
        elif sound and r.any() and not t.any():
            found["zero"].append(n)
        elif sound:
            equal, rel = _gap(r, t)
            same += equal
            if not equal and (worst is None or (worst["relative"] is not None and (rel is None or rel > worst["relative"]))):
                worst = {"name": n, "relative": rel}
            if far(equal, rel):
                found["different"].append(n)
    record = {
        "schema": SCHEMA, "reference": reference["arm"], "arm": new["arm"], "loss": {"reference": reference["loss"], "arm": new["loss"]},
        "expected": len(names), "same_bytes": same, "names_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
        **{k: len(v) for k, v in found.items()}, "examples": {k: v[:SHOWN] for k, v in found.items() if v}, "worst": worst,
        "control": control is not None,
        "tolerance": None if tolerance is None else {k: tolerance.get(k) for k in ("relative", "reason", "registered")},
        "unlike": sorted({*_shared(reference, new), *(_shared(reference, control) if control is not None else ())}),
        **{k: new[k] for k in ("base", "objective", "seed", "adapters_sha256", "batch_sha256")},
        "commits": {"reference": reference["commits"], "arm": new["commits"]}}
    record["verdict"] = _read(record)[0]
    return record


def write(record, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1, sort_keys=True, allow_nan=False)
        f.write("\n")


# -- a record, read with the standard library ----------------------------------------------------------------------------------------
def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _void(r) -> list:
    """Why the comparison proves nothing."""
    out, n = [], r["expected"]
    if not n:
        out.append("no gradient was expected")
    if r["reference_unusable"]:
        out.append(f"the reference itself lacks a finite gradient for {r['reference_unusable']} of {n}")
    if r["reference_zero"]:
        out.append(f"{r['reference_zero']} of {n} reference gradients are all zero")
    if r["reference_unrepeated"]:
        out.append(f"the reference does not repeat itself: {r['reference_unrepeated']} of {n} gradients changed when it was read again")
    if r.get("unlike") != []:
        out.append(f"the arms do not share {r.get('unlike')}")
    if not (isinstance(r.get("base"), dict) and r["base"] and str(r.get("objective") or "").strip()):
        out.append("the frozen start or the objective is not named")
    if any(not _SHA.match(str(r.get(k))) for k in ("adapters_sha256", "batch_sha256", "names_sha256")):
        out.append("a digest is missing")
    loss, commits, tol = r.get("loss"), r.get("commits"), r.get("tolerance")
    if not (isinstance(loss, dict) and _number(loss.get("reference")) and _number(loss.get("arm"))):
        out.append("a loss is missing or not finite")
    for k in ("reference", "arm"):
        c = commits.get(k) if isinstance(commits, dict) else None
        if not (isinstance(c, dict) and c and all(_COMMIT.match(str(v)) for v in c.values())):
            out.append(f"the {k} arm's package commits are not full hashes")
    if tol is not None:
        if not (isinstance(tol, dict) and _number(tol.get("relative")) and 0 < tol["relative"] < 1):
            out.append("the tolerance is not a number between 0 and 1")
        elif not (str(tol.get("reason") or "").strip() and str(tol.get("registered") or "").strip()):
            out.append("the tolerance names no reason, or no registration that wrote it before the run")
    return out


def _differ(r) -> list:
    """How the new arm's gradients are not the reference's."""
    n, tol, worst = r["expected"], r.get("tolerance"), r.get("worst")
    words = ("missing", "not finite", "all zero where the reference is not", "different")
    out = [f"{r[k]} of {n} gradients {w}" for k, w in zip(FAULTS, words) if r[k]]
    if not out and r["same_bytes"] != n:                       # the counts say no fault: the rest must be inside the tolerance
        rel = worst.get("relative") if isinstance(worst, dict) else None
        if tol is None or not _number(rel) or rel > tol["relative"]:
            out.append(f"{n - r['same_bytes']} of {n} gradients are not the same bytes, the worst by {rel}")
    return out


def _read(r) -> tuple:
    counts = ("expected", "same_bytes", "reference_unusable", "reference_zero", "reference_unrepeated", *FAULTS)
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


def speed_reading(reading, record, *, arm, commits) -> tuple:
    """``(reading, [])`` if ``record`` passed for this ``arm`` at these ``commits``, else ``("VOID", reasons)``: what a reducer publishes for
    a training speed. ``record``: the loaded JSON, or None if there is none."""
    says, why = verdict(record)
    if says == "PASS" and record["arm"] != arm:
        why = [f"the gradient record is of arm {record['arm']!r}, not {arm!r}"]
    elif says == "PASS" and record["commits"]["arm"] != dict(commits):
        why = ["the gradient record is of other package commits than the timed run"]
    return ("VOID", why) if why else (reading, [])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the gradient gate before a training speed claim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("reference")
    c.add_argument("new")
    c.add_argument("--out", required=True)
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
    else:
        with open(a.record, encoding="utf-8") as f:
            record = json.load(f)
    says, why = verdict(record)
    print(f"GRADIENTS {says}: " + ("; ".join(why) or f"{record['expected']} compared, {record['same_bytes']} the same bytes"))
    return {"PASS": 0, "DIFFER": 1}.get(says, 2)


if __name__ == "__main__":
    sys.exit(main())
