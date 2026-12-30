#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 6: does e4b's trainer learn as much with the new switches as with today's settings, over whole trainings, and how much sooner is it done? What each run is
started with, and the reading (DNM-AMENDMENT-6.md). Standard library only.

    dnm_whole_reduce.py score FOLDER    dnm_whole_reading.json, and the verdict on the last line"""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_pad_reduce as pad  # noqa: E402

loop, red = pad.loop, pad.red
PLAN, OPEN = "DNM-AMENDMENT-6.md", ()                      # a box is refused while anything is open
NEW = "Q"                                                  # the arm of dnm_pad_reduce.ARMS that is held against A
SEEDS, ROWS, STEPS, HELD_ROWS = 6, 4000, 80, 256           # 4,000 of alpaca's rows are about 80 steps: once through all of them
#: {run: (the seed, the arm)}, in this order: by turns A comes first and the other one
RUNS = {f"{arm}-{seed}": (seed, arm) for seed in range(SEEDS) for arm in (("A", NEW) if seed % 2 == 0 else (NEW, "A"))}
LEAST = 5                                                  # seeds with both runs, below which nothing is said: one may be lost
EARLY = 20                                                 # steps after which the training's own loss is read: until then it falls fast
WORSE_BY = 0.005                                           # how much higher a loss may be, as a share, with the whole interval
SWITCHES = sorted({k for env, *_ in pad.ARMS.values() for k in env})                 # what a run's receipt says of its environment
GOOD, HIGHER, BREAKS, UNCLEAR, UNREAD = "AS GOOD", "HIGHER", "BREAKS", red.UNCLEAR, red.UNREAD


def environment(name, out):
    """The variables of one run, set from outside as a user sets them."""
    seed, arm = RUNS[name]
    return {**loop.COMMON, **loop.LOOPS[loop.ONE], "STEPS": str(STEPS), "EVAL_EVERY": "100000", "N_TRAIN": str(ROWS), "SEED": str(seed), **pad.ARMS[arm][0], "OUT": str(out)}


def broken(doc):
    """What a run did that no training should do. A run that our time ended, or that was killed or never begun, did not break by itself."""
    if not doc:
        return []
    losses, held = [s["loss"] for s in doc.get("steps", ())], doc.get("held_out", ())
    why = [doc["failed"]] if doc.get("failed") and not doc.get("cut off") else []
    if lost := sum(not red.number(x) for x in (*losses, *held)):
        why.append(f"{lost} of its losses are no number")
    if n := (doc.get("adapter") or {}).get("not finite"):
        why.append(f"{n} tensors of its adapter are not finite")
    return why


def wrong(doc, name):
    """Why a run is not what its name says, or did not get to its end."""
    return faults(doc, RUNS[name][1], STEPS, 2, HELD_ROWS, budget=loop.BUDGET)


def faults(doc, arm, steps, looks, held_rows, more=None, budget=loop.BUDGET, accum=loop.ACCUM):
    """The same for an arm of dnm_pad_reduce.ARMS in so many steps, with so many held-out losses and ``more`` variables. dnm_sort_reduce.py asks it too."""
    if not doc:
        return ["no receipt"]
    if doc.get("failed"):
        return [doc["failed"]]
    env, once, mask = pad.ARMS[arm]
    why = [] if (doc.get("e4b") or {}).get("of_the_kit") is False else ["another e4b than the installed one"]
    if doc["switches"] != {**env, **(more or {})}:
        why.append(f"its switches were {doc['switches']}")
    losses, held, batches = [s["loss"] for s in doc["steps"]], doc["held_out"], doc["batches"]
    if len(losses) != steps or not all(map(red.number, losses)):
        why.append(f"{len(losses)} steps of {steps}, and {sum(not red.number(x) for x in losses)} losses are no number")
    if len(held) != looks or not all(red.number(x) and x > 0 for x in held) or doc["held_out_rows"] != held_rows or doc["held_out_split"] != f"train[{ROWS}:{ROWS + held_rows + 64}]":
        why.append(f"its held-out losses are {held}, on {doc['held_out_rows']} rows of {doc['held_out_split']}")
    if doc["budget"] != budget or len(batches) != steps * accum:
        why.append(f"it ended with {doc['budget']} tokens a micro-batch, and made {len(batches)} of them for {steps * accum}")
    a = doc["adapter"]
    if not a["tensors"] or a["not finite"] or a["never trained"]:
        why.append(f"its adapter has {a['tensors']} tensors, {a['not finite']} not finite and {a['never trained']} never trained")
    n, passes = {**doc["routes"], **doc["calls"]}, red.LAYERS * len(batches)
    pads, away = red.LAYERS * sum(map(loop.padded, batches)), 2 * red.LAYERS * sum(loop.positions(b) - b[2] for b in batches)
    if n["kernel"] + n["decoded_dgrad"] != 2 * passes or n["dense"] or n["loop"] or (not once and (n["decoded_dgrad"] or n["decoded_fwd"])):
        why.append(f"its counts {n} do not show its route in {passes} layer passes")
    least = pad.must_decode(red.LAYERS, [b[2] if pad.left_out(arm) else loop.positions(b) for b in batches]) if once else 0
    if n["decoded_dgrad"] < least or n["decoded_fwd"] < n["decoded_dgrad"]:
        why.append(f"at least {least} of its products were to be decoded once, and its counts are {n}")
    if red.mask_wrong(n, mask, passes, pads):
        why.append(f"its attention was to get {'the' if mask else 'no'} mask, and its counts are {n}")
    if n["left_out"] != (away if "E4B_TRAIN_PAD_EXPERTS" in env else 0):
        why.append(f"its experts left {n['left_out']} places out, and {away} are padding, the recompute's too")
    return why


def seconds(doc):
    """The training alone, by the trainer's own clock."""
    return sum(s["step_wall_ms"] for s in doc["steps"]) / 1000


def later(doc):
    """The training's own loss once the first fast fall is over. The stream goes through the rows once, so no step has seen its rows before."""
    return statistics.fmean(s["loss"] for s in doc["steps"][EARLY:])


def bar(more):
    return GOOD if more[2] <= WORSE_BY else HIGHER if more[1] > 0 else UNCLEAR


def judge(docs):
    why, both, broke = [], [], []
    for seed in range(SEEDS):
        a, b = (docs.get(f"{arm}-{seed}") for arm in ("A", NEW))
        bad = [f"{arm}-{seed}: {w}" for arm, d in (("A", a), (NEW, b)) for w in wrong(d, f"{arm}-{seed}")]
        if not bad and a["batches"] != b["batches"]:
            bad = [f"seed {seed}: the two runs had other micro-batches"]
        if not bad:
            both.append((a, b))
        if not wrong(a, f"A-{seed}"):
            broke += [f"{NEW}-{seed}: {w}" for w in broken(b)]
        why += bad
    out = {"seeds": len(both), "why": why, "with": pad.ARMS[NEW][0]}
    if broke:                                              # one is enough, and it is not dropped as a seed that does not count
        return {**out, "verdict": BREAKS, "time": UNREAD, "why": broke}
    if len(both) < LEAST:
        return {**out, "verdict": UNREAD, "time": UNREAD}
    learned = [1 - a["held_out"][-1] / a["held_out"][0] for a, _ in both]
    more = {"held-out": red.interval([b["held_out"][-1] / a["held_out"][-1] - 1 for a, b in both], 5), "training": red.interval([later(b) / later(a) - 1 for a, b in both], 5)}
    saved = red.interval([seconds(a) - seconds(b) for a, b in both], 1)
    usual = statistics.fmean(seconds(a) for a, _ in both)
    out.update({"held-out loss": {"before": round(statistics.fmean(a["held_out"][0] for a, _ in both), 4), "today": [round(a["held_out"][-1], 5) for a, _ in both], "new": [round(b["held_out"][-1], 5) for _, b in both]}, "training loss": {"today": [round(later(a), 5) for a, _ in both], "new": [round(later(b), 5) for _, b in both]}, "higher by": more,
                "between today's seeds": round(statistics.stdev(a["held_out"][-1] for a, _ in both) / statistics.fmean(a["held_out"][-1] for a, _ in both), 5),
                "seconds of training": {"today": [round(seconds(a), 1) for a, _ in both], "new": [round(seconds(b), 1) for _, b in both]}, "saves_s": saved, "share": round(saved[0] / usual, 3), "time": red.says(saved, usual),
                "tokens a second": {k: round(statistics.fmean(sum(b[2] for b in d["batches"]) / seconds(d) for d in ds)) for k, ds in zip(("today", "new"), zip(*both))}, "peak_gb": {k: round(max(d["peak"] for d in ds) / 1e9, 2) for k, ds in zip(("today", "new"), zip(*both))}})
    if min(learned) <= red.ALIKE_MEAN:
        return {**out, "verdict": UNCLEAR, "why": [*why, f"one of today's runs lowered the held-out loss by {min(learned):.1%}, and below {red.ALIKE_MEAN:.0%} that shows nothing"]}
    said = {k: bar(v) for k, v in more.items()}
    return {**out, "each": said, "verdict": next(v for v in (HIGHER, UNCLEAR, GOOD) if v in said.values())}


def reading(folder):
    docs = {}
    for name in RUNS:
        try:
            docs[name] = json.loads((Path(folder) / f"loop-{name}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    got = judge(docs)
    losses = "; ".join(f"{k} loss {v[0]:+.2%}, {v[1]:+.2%} to {v[2]:+.2%}{', higher but within the bar' if v[1] > 0 and v[2] <= WORSE_BY else ''}" for k, v in got.get("higher by", {}).items())
    said = f"training {got['verdict']} ({losses or got['why'][0]})" + f"; time {got['time']}" + (f" ({got['saves_s'][0]} s, {got['share']:.0%})" if "share" in got else "")
    return {**got, "verdict": said, "says": got["verdict"]}


def main(argv):
    folder = Path(argv[1])
    out = reading(folder)
    (folder / "dnm_whole_reading.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"VERDICT {out['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
