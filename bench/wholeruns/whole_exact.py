# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Whether e4b's fast path only rounds, or is wrong: how far it and e4b's plain loop each are from the same calculation in fp32, for every expert
(bench/fullpass/WHOLERUNS-AMENDMENT-4.md).

    whole_exact.py again|other|planted --rows FILE --settings JSON --proof FILE --out FOLDER
    whole_exact.py read FOLDER
    whole_exact.py simulate

The gradient check runs first, as it is registered. It keeps what each expert module was given, and the gradient of its output. The third calculation
is the plain loop on exactly that, with weights, adapters and tokens in fp32. So no error of another module is in it."""

import argparse
import contextlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import whole_sides as W  # noqa: E402
import whole_train as T  # noqa: E402

RUNS = ("again", "other", "planted")
WHOLE, FEW = 1.5, 2.0                                      # how many times the plain loop's distance from fp32 the fast path's may be: as a whole, and for a few adapters alone
BAR = 0.03                                                 # the registered check's, for the two paths' distance from each other
TOKENS = (1, 2, 4, 8, 16, 64)                              # the groups by number of tokens begin here


# ---- on the card ----------------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def listening(F):
    """Keeps what the check drops when it is done: its tape, the model, its readings and what they have in common. The check itself is as it is."""
    import grad_gate
    kept, tape, read = {"readings": []}, F.Tape, grad_gate.read

    def taped(*a):
        kept["tape"] = tape(*a)
        return kept["tape"]

    def reading(model, backward, *, arm, **same):
        got = read(model, backward, arm=arm, **same)
        kept["readings"].append(got)
        kept.update(model=model, same=same)
        return got
    F.Tape, grad_gate.read = taped, reading
    try:
        yield kept
    finally:
        F.Tape, grad_gate.read = tape, read


def in_fp32(kept):
    """The gradients of the experts' adapters by the plain loop in fp32, on the inputs and output gradients of the fast path's own step."""
    import grad_gate
    import torch
    from experts4bit_qlora.engines.train_determinism import deterministic_backward
    tape, model = kept["tape"], kept["model"]
    calls = [c for c in tape.calls if c["name"].endswith("mlp.experts")]

    def lift(tree):
        return torch.utils._pytree.tree_map(lambda t: t.float().requires_grad_(t.requires_grad) if isinstance(t, torch.Tensor) and t.is_floating_point() else t, tree)
    for m in {id(c["module"]): c["module"] for c in calls}.values():
        m.base.compute_dtype = torch.float32
        for p in m.parameters():
            if p.requires_grad:
                p.data = p.data.float()

    def again():
        for c in calls:
            args, kwargs = lift(tape._moved((c["args"], c["kwargs"]), tape.device))
            outs = tape._live(c["module"](*args, **kwargs))
            W.require(all(t.dtype == torch.float32 for t in outs), "the third calculation is not in fp32")
            with deterministic_backward(True):
                torch.autograd.backward(*zip(*[(t, g.to(tape.device).float()) for t, g in zip(outs, c["grads"], strict=True) if g is not None], strict=True))
        return kept["readings"][0]["loss"]
    return grad_gate.read(model, again, arm="fp32", **kept["same"])


def tokens(kept):
    """How many tokens each expert got whose output has a gradient: {layer: [one number an expert]}."""
    import torch
    found = {}
    for c in kept["tape"].calls:
        if c["name"].endswith("mlp.experts"):
            leaves = [t for t in torch.utils._pytree.tree_leaves((c["args"], c["kwargs"])) if isinstance(t, torch.Tensor)]
            chosen, given = next(t for t in leaves if not t.is_floating_point()), next(g for g in c["grads"] if g is not None)
            asked = chosen.reshape(-1, chosen.shape[-1])[given.reshape(-1, given.shape[-1]).any(dim=1)]
            n = torch.bincount(asked.flatten().long(), minlength=c["module"].base.num_experts)
            name = c["name"].split(".")[0]
            found[name] = found[name] + n if name in found else n
    return {k: v.tolist() for k, v in found.items()}


def table(fast, plain, exact):
    """For each stack of the experts' adapters, a column for each figure and a place in it for each expert: the size of its gradient in fp32, how far
    the fast path and the plain loop are from that, and how far they are from each other. None where all three gradients are zero."""
    import torch
    device, found = "cuda" if torch.cuda.is_available() else "cpu", {}
    for name, e in sorted(exact.items()):
        if ".mlp.experts." not in name:
            continue
        f, p, e = (g.to(device).double().flatten(1) for g in (fast[name], plain[name], e))
        size, by = e.norm(dim=1), p.norm(dim=1)
        columns = {"size": size, "fast": (f - e).norm(dim=1) / size, "plain": (p - e).norm(dim=1) / size, "apart": (f - p).norm(dim=1) / by}
        idle = ((size == 0) & (by == 0) & (f.norm(dim=1) == 0)).tolist()
        found[name] = {k: [None if none else float(f"{x:.4g}") for x, none in zip(v.tolist(), idle, strict=True)] for k, v in columns.items()}
    return found


def look(what, rows, settings, out, proof, *, model_of=None):
    """One process: the registered check, clean or with the planted faults, and then the third calculation."""
    _, F = T.harness()
    from bench.fullpass import fullpass_bar as B
    with listening(F) as kept:
        if what == "planted":
            got = {}
            at = B.planted(lambda **how: got.update(T.check(rows, settings, out, proof, model_of=model_of, **how)))
        else:
            got, at = T.check(rows, settings, out, proof, model_of=model_of, skip=int(what == "other")), None
    W.require(len(kept["readings"]) == 3, "the check has not read its three gradients")
    fast, plain, _ = (r["grads"] for r in kept["readings"])
    print("the check is done, now the plain loop in fp32", flush=True)
    return {"what": what, "settings": settings, "check": {**got, "only_too_far": T.only_too_far(got)}, "planted": at, "tokens": tokens(kept), "table": table(fast, plain, in_fp32(kept)["grads"]), "e4b": W.e4b_used(ROOT)}


# ---- the reading ----------------------------------------------------------------------------------------------------------------
def slices(doc, but=None):
    """[(name, tokens, size, fast, plain, apart)] of every expert's adapter whose expert got a token. The others are left out before a distance is read."""
    out = []
    for name, columns in doc["table"].items():
        got = doc["tokens"][next(name.split(".")[i + 1] for i, part in enumerate(name.split(".")) if part == "layers")]
        out += [(f"{name}[{i}]", got[i], *row) for i, row in enumerate(zip(*(columns[k] for k in ("size", "fast", "plain", "apart")), strict=True)) if got[i]]
    return [s for s in out if s[0] != but]


def judge(found):
    """The rule: {what is compared: {"fast", "plain": their distances from fp32, "most": how many times the plain loop's the fast path's may be, "beyond"}}.
    The two means are over the same adapters on both paths, picked by whichever path is further off, so that the picking favours neither."""
    fast, plain = (sorted(s[i] for s in found) for i in (3, 4))
    either, n = sorted(found, key=lambda s: -max(s[3], s[4])), len(found)
    one = max(25, n // 100)

    def mean(some, i):
        return sum(s[i] for s in some) / len(some)
    rows = [("the middle one", fast[n // 2], plain[n // 2], WHOLE), ("99 of 100 are nearer", fast[math.ceil(.99 * n) - 1], plain[math.ceil(.99 * n) - 1], WHOLE),
            ("the 1 in 100 furthest on either path, mean", mean(either[:one], 3), mean(either[:one], 4), WHOLE), ("the 25 furthest on either path, mean", mean(either[:25], 3), mean(either[:25], 4), FEW),
            ("the furthest", fast[-1], plain[-1], FEW)]
    return {name: {"fast": f, "plain": p, "most": most, "beyond": not f <= most * p} for name, f, p, most in rows}


def by_tokens(found):
    """How far the two paths are from each other, by the number of tokens that the expert got."""
    out = []
    for i, low in enumerate(TOKENS):
        high = TOKENS[i + 1] - 1 if i + 1 < len(TOKENS) else None
        some = sorted(s[5] for s in found if low <= s[1] <= (high or s[1]))
        if some:
            out.append({"tokens": f"{low} and more" if high is None else str(low) if high == low else f"{low} to {high}", "slices": len(some), "middle": some[len(some) // 2], "furthest": some[-1], "beyond the bar": sum(x > BAR for x in some)})
    return out


def unread(what, doc):
    """Why one process is no reading. A distance is no reason, however large it is."""
    if not doc:
        return [f"{what}: no receipt"]
    held = (doc["check"].get("against_plain") or {})
    why = [w for w in doc["check"]["wrong"] if w not in {f"against the plain loop: {x}" for x in held.get("too_far") or ()}]
    bad = [s[0] for s in slices(doc) if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in s[2:])]
    idle = without(doc)
    return [f"{what}: {w}" for w in (*why, *(["another e4b than the installed one"] if (doc.get("e4b") or {}).get("of_the_kit") is not False else []),
                                     *([f"{len(bad)} adapters whose expert got a token have no gradient or none on one side, first {bad[0]}"] if bad else []),
                                     *([f"{idle['with a gradient']} adapters have a gradient though their expert got no token"] if idle["with a gradient"] else []))]


def without(doc):
    """The adapters whose expert got no token: how many, and how many of them have a gradient all the same."""
    some = [size for name, columns in doc["table"].items() for size, n in zip(columns["size"], doc["tokens"][name.split(".layers.")[1].split(".")[0]], strict=True) if not n]
    return {"adapters": len(some), "with a gradient": sum(s is not None for s in some)}


def read(folder):
    """ROUNDING, FAULT, CANNOT_TELL or NOT_READ, and what it rests on."""
    files = {what: Path(folder) / f"exact-{what}.json" for what in RUNS}
    docs = {what: json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None for what, f in files.items()}
    out = {"verdict": "NOT_READ", "why": [w for what, d in docs.items() for w in unread(what, d)], "runs": {}, "planted": None}
    if out["why"]:
        return out
    at = docs["planted"]["planted"]["experts"]["gradient"][0]
    for what, d in docs.items():
        found = slices(d, at if what == "planted" else None)
        out["runs"][what] = {"judged": judge(found), "adapters": len(found), "without a token": without(d)["adapters"], "by_tokens": by_tokens(found),
                             "furthest": [dict(zip(("name", "tokens", "size", "fast", "plain", "apart"), s, strict=True)) for s in sorted(found, key=lambda s: -max(s[3:]))[:50]]}
    reads = next((s[3] for s in slices(docs["planted"]) if s[0] == at), None)
    seen = reads is not None and reads > FEW * out["runs"]["planted"]["judged"]["the furthest"]["plain"]
    out["planted"] = {"at": at, "reads": reads, "seen": seen}
    beyond = {most: [f"{what}: {name}, {r['fast']:.4f} from fp32 against the plain loop's {r['plain']:.4f}" for what, run in out["runs"].items() for name, r in run["judged"].items() if r["beyond"] and r["most"] == most] for most in (WHOLE, FEW)}
    if beyond[WHOLE]:
        out.update(verdict="FAULT", why=beyond[WHOLE] + beyond[FEW])
    elif beyond[FEW] or not seen:
        out.update(verdict="CANNOT_TELL", why=beyond[FEW] + ([] if seen else [f"the planted fault at {at} reads {reads}"]))
    else:
        out["verdict"] = "ROUNDING"
    return out


def report(got):
    lines = ["# e4b's fast path and its plain loop, each against fp32", "", f"**{got['verdict']}**" + (": " + "; ".join(got["why"]) if got["why"] else "")]
    for what, r in got["runs"].items():
        lines += ["", f"## {what}: {r['adapters']} adapters, and {r['without a token']} whose expert got no token", "", "| distance from fp32 | fast path | plain loop | may be |", "|---|---:|---:|---:|",
                  *(f"| {k} | {x['fast']:.4f} | {x['plain']:.4f} | {x['most']} times |" for k, x in r["judged"].items()),
                  "", "| tokens | adapters | fast from plain, middle | furthest | beyond 0.03 |", "|---|---:|---:|---:|---:|", *(f"| {b['tokens']} | {b['slices']} | {b['middle']:.4f} | {b['furthest']:.4f} | {b['beyond the bar']} |" for b in r["by_tokens"])]
    return "\n".join(lines) + "\n"


# ---- the rule, tried before any number was seen ----------------------------------------------------------------------------------
def simulate(times=200, faults=20, n=20000, seed=3410):
    """How often the rule names something on made-up distances: with none but rounding on both paths, and with three faults in the fast path. Each path's
    distance is drawn by itself, or half of it (as a power) is common to both. Also the rule that was proposed first: the one adapter furthest apart, fast
    beyond 1.5 times plain."""
    import numpy as np
    g = np.random.default_rng(seed)

    def drawn(tail, heavy, common):
        c, a, b = (np.exp(tail * g.standard_normal(n)) if not heavy else (1 - g.random(n)) ** (-1 / tail) for _ in range(3))
        return (0.006 * c ** common * x ** (1 - common) for x in (a, b))

    def off(first, by):
        return lambda f: np.where(np.arange(n) < first, np.hypot(f, by), f)
    lines = ["| made-up fault | tail | common | first proposal | " + " | ".join(judge([("", 1, 1, 1, 1, 1)] * 100)) + " |", "|---|---|---:|" + "---:|" * 6]
    for fault, how in (("none", lambda f: f), ("16 adapters by 0.10", off(16, .10)), ("1 in 50 by 0.03", off(n // 50, .03)), ("all by 1.6 times", lambda f: 1.6 * f)):
        for name, tail, heavy in (("lognormal 0.5", .5, False), ("lognormal 0.8", .8, False), ("Pareto 4", 4, True), ("Pareto 2.5", 2.5, True)):
            for common in (0, .5):
                many, hits = times if fault == "none" else faults, np.zeros(6)
                for _ in range(many):
                    fast, plain = drawn(tail, heavy, common)
                    fast = how(fast)
                    worst = int(np.argmax(np.hypot(fast, plain)))
                    hits += [fast[worst] > 1.5 * plain[worst], *(x["beyond"] for x in judge([("", 1, 1, f, p, 0) for f, p in zip(fast.tolist(), plain.tolist(), strict=True)]).values())]
                lines.append(f"| {fault} | {name} | {common} | " + " | ".join(f"{100 * h / many:.0f}%" for h in hits) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=(*RUNS, "read", "simulate"))
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--rows", type=Path)
    ap.add_argument("--settings", type=json.loads)
    ap.add_argument("--proof", type=Path)
    ap.add_argument("--out", type=Path)
    o = ap.parse_args(argv)
    if o.what == "simulate":
        print(simulate())
        return 0
    if o.what == "read":
        got = read(o.folder)
        print(report(got))
        return 0 if got["verdict"] != "NOT_READ" else 1
    o.out.mkdir(parents=True, exist_ok=True)
    doc = look(o.what, T.read(o.rows), o.settings, o.out, json.loads(o.proof.read_text(encoding="utf-8")))
    (o.out / "exact.json").write_text(json.dumps(doc, default=str), encoding="utf-8")
    print(f"{o.what}: the table is written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
