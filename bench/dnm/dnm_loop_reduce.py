#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 4: does e4b's own training loop run with both switches on a card? What each run is started with, and the reading (DNM-AMENDMENT-4.md). Standard
library only.

    dnm_loop_reduce.py score FOLDER    dnm_loop_reading.json, and the verdict on the last line"""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_reduce as red  # noqa: E402
import whole_sides as W  # noqa: E402

PLAN, OPEN = "DNM-AMENDMENT-4.md", ()                      # a box is refused while anything is open
BUDGET, ACCUM = red.SETTINGS["micro_tokens"], red.SETTINGS["accum"]
#: the trainer's own variables. What is not named here has the trainer's default, its data too
COMMON = {"MODEL": W.MODEL["e4b"], "SEQ": str(W.RECIPE["seq"]), "R": str(W.RECIPE["r"]), "ALPHA": str(W.RECIPE["alpha"]), "LR": str(W.RECIPE["lr"]), "TOKEN_BUDGET": str(BUDGET), "GRAD_ACCUM": str(ACCUM),
          "FAST_TRAIN": "1", "DO_GEN": "0", "SEED": "0", "TR1_CENSUS": "1"}
ONE, MAJOR = "one by one", "layer-major"
LOOPS = {ONE: {"STEPS": "40", "EVAL_EVERY": "20", "TRAIN_ATTN_4BIT": "1"}, MAJOR: {"STEPS": "10", "EVAL_EVERY": "50", "OFFLOAD_EXPERTS": "1", "LAYER_MAJOR": "1"}}
#: {run: (which loop, which of the lane's arms)}, in this order. What tells least comes last
RUNS = {"today": (ONE, "A"), "both": (ONE, "C"), "major-today": (MAJOR, "A"), "major-both": (MAJOR, "C"), "today-again": (ONE, "A")}
PAIRS = {ONE: ("today", "both", "today-again"), MAJOR: ("major-today", "major-both", None)}
LONG = 2048                                                # positions from which every call has 128 rows for each of 128 experts, so none may stay on today's route
HELD = 0.01                                                # how far a held-out loss may lie from today's. Four processes of this trainer ended within 0.3 % (bench/p146/RESULTS-p146.md)
MORE = 0.3e9                                               # bytes that both switches may hold beyond today
WARM = 3                                                   # steps before the clock is read
RUNS_, FAILS, OTHER, MEMORY, UNCLEAR, UNREAD = "RUNS", "DOES NOT RUN", "OTHER LOSSES", "NEEDS MORE MEMORY", red.UNCLEAR, red.UNREAD


def environment(name, out):
    """The variables of one run. ``out``: where the trainer puts its adapters."""
    loop, arm = RUNS[name]
    return {**COMMON, **LOOPS[loop], **red.ARMS[arm][0], "OUT": str(out)}


def positions(batch):
    rows, width, _ = batch
    return rows * width


def padded(batch):
    return positions(batch) > batch[2]


def wrong(doc, name):
    """Why a run is not what its name says, or did not get to its end."""
    if not doc:
        return ["no receipt"]
    if doc.get("failed"):
        return [doc["failed"]]
    loop, arm = RUNS[name]
    steps, every = int(LOOPS[loop]["STEPS"]), int(LOOPS[loop]["EVAL_EVERY"])
    why = [] if (doc.get("e4b") or {}).get("of_the_kit") is False else ["another e4b than the installed one"]
    if doc["switches"] != red.ARMS[arm][0]:
        why.append(f"its switches were {doc['switches']}")
    losses, held = [s["loss"] for s in doc["steps"]], doc["held_out"]
    if len(losses) != steps or not all(map(red.number, losses)):
        why.append(f"{len(losses)} steps of {steps}, and {sum(not red.number(x) for x in losses)} losses are no number")
    if len(held) != 2 + steps // every or not all(map(red.number, held)):
        why.append(f"its held-out losses are {held}")
    if doc["budget"] != BUDGET or len(doc["batches"]) != steps * ACCUM:
        why.append(f"it ended with {doc['budget']} tokens a micro-batch, and made {len(doc['batches'])} of them for {steps * ACCUM}")
    a = doc["adapter"]
    if not a["tensors"] or a["not finite"] or a["never trained"]:
        why.append(f"its adapter has {a['tensors']} tensors, {a['not finite']} not finite and {a['never trained']} never trained")
    return why + switched_wrong(doc, arm)


def switched_wrong(doc, arm):
    """What does not show that the loop's own forwards and backwards did what the switches say. A short micro-batch may stay on today's route."""
    _, once, mask = red.ARMS[arm]
    n, passes = {**doc["routes"], **doc["calls"]}, red.LAYERS * len(doc["batches"])
    long, pads = (red.LAYERS * sum(map(f, doc["batches"])) for f in (lambda b: positions(b) >= LONG, padded))
    why = []
    if n["kernel"] + n["decoded_dgrad"] != 2 * passes or n["dense"] or n["loop"]:
        why.append(f"its counts {n} do not show the two frozen products of {passes} layer passes")
    elif (n["decoded_dgrad"] < 2 * long or n["decoded_fwd"] < n["decoded_dgrad"] or not long) if once else (n["decoded_dgrad"] or n["decoded_fwd"]):
        why.append(f"its counts {n} do not show its route, with {long} layer passes on long micro-batches")
    if not pads or red.mask_wrong(n, mask, passes, pads):
        why.append(f"its attention was to get {'the' if mask else 'no'} mask, and its counts are {n}, with {pads} of {passes} layer passes on padding")
    return why


def apart(a, b):
    """How far ``b``'s losses lie from ``a``'s, as shares of them: the furthest step, the mean of all, and every held-out loss."""
    x, y = ([s["loss"] for s in d["steps"]] for d in (a, b))
    mean = statistics.fmean(x)
    return {"the furthest step": max(abs(q - p) / abs(p) for p, q in zip(x, y, strict=True)), "the first step": abs(y[0] - x[0]) / abs(x[0]), "the mean": abs(statistics.fmean(y) - mean) / abs(mean),
            "held out": [abs(q - p) / abs(p) for p, q in zip(a["held_out"], b["held_out"], strict=True)]}


def beyond(d):
    """The lane's own bars, 10 % for one step and 3 % for the mean of all, and 1 % for a held-out loss."""
    return [f"{what}: {x:.2%}, {most:.0%} at most" for what, x, most in (("the furthest step", d["the furthest step"], red.ALIKE), ("the mean", d["the mean"], red.ALIKE_MEAN), ("held out", max(d["held out"]), HELD)) if not x <= most]


def pace(doc):
    """ms a micro-batch, the middle step after the first few. Reported only: these are one process each, on rows of another kind than the lane timed."""
    return statistics.median(s["step_wall_ms"] for s in doc["steps"][WARM:]) / ACCUM


def judge(loop, docs):
    today, both, again = (docs.get(n) if n else None for n in PAIRS[loop])
    first, second, third = PAIRS[loop]
    if why := wrong(today, first):
        return {"verdict": UNREAD, "why": [f"{first}: {w}" for w in why]}
    if why := wrong(both, second):
        return {"verdict": UNREAD if not both or both.get("cut off") else FAILS, "why": [f"{second}: {w}" for w in why]}
    if today["batches"] != both["batches"]:
        return {"verdict": UNREAD, "why": ["the two runs had other micro-batches"]}
    out = {"losses": apart(today, both), "peak_gb": [round(d["peak"] / 1e9, 2) for d in (today, both)], "held_out": [d["held_out"] for d in (today, both)],
           "ms a micro-batch": [round(pace(d), 1) for d in (today, both)], "positions": round(statistics.fmean(map(positions, today["batches"])))}
    lacking = third and wrong(again, third)
    usual = None if not third or lacking or again["batches"] != today["batches"] else apart(today, again)
    if third:
        out["today twice"] = {"why": lacking or ["other micro-batches"]} if usual is None else {**usual, "peak_gb": round(again["peak"] / 1e9, 2), "ms a micro-batch": round(pace(again), 1), "held_out": again["held_out"]}
    learned = 1 - today["held_out"][-1] / today["held_out"][0]
    far, grown = beyond(out["losses"]), both["peak"] - today["peak"]
    if loop == ONE and not learned > red.ALIKE_MEAN:
        return {**out, "verdict": UNCLEAR, "why": [f"today's loop lowered the held-out loss by {learned:.1%}, and below {red.ALIKE_MEAN:.0%} the bars show nothing"]}
    if far:
        same = third and (usual is None or beyond(usual))
        return {**out, "verdict": UNCLEAR if same else OTHER, "why": far + ([f"today's second run: {'; '.join(beyond(usual)) if usual else 'none to compare'}"] if same else [])}
    if grown > MORE:
        return {**out, "verdict": MEMORY, "why": [f"{grown / 1e9:.2f} GB more than today, {MORE / 1e9:.1f} at most"]}
    return {**out, "verdict": RUNS_, "why": []}


def reading(folder):
    docs = {}
    for name in RUNS:
        try:
            docs[name] = json.loads((Path(folder) / f"loop-{name}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    loops = {loop: judge(loop, docs) for loop in PAIRS}
    return {"loops": loops, "verdict": "; ".join(f"{loop}: {r['verdict']}" + (f" ({'; '.join(r['why'][:3])})" if r["why"] else "") for loop, r in loops.items())}


def main(argv):
    folder = Path(argv[1])
    out = reading(folder)
    (folder / "dnm_loop_reading.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"VERDICT {out['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
