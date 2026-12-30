#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 7: does e4b's trainer learn as much from the same rows when it sorts 256 of them by length at a time and not 64, and how much sooner is it through them?
What each run is started with, and the reading (DNM-AMENDMENT-7.md). Standard library only.

    dnm_sort_reduce.py score FOLDER    dnm_sort_reading.json, and the verdict on the last line"""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_whole_reduce as whole  # noqa: E402

pad, loop, red = whole.pad, whole.loop, whole.red
PLAN, OPEN = "DNM-AMENDMENT-7.md", ()                      # a box is refused while anything is open
ARM = "Q"                                                  # of dnm_pad_reduce.ARMS: every run has all three switches
USUAL, NEW = 64, 256                                       # SORT_ROWS
SEEDS, ROWS, HELD_ROWS, LEAST = 6, 4000, 128, 5
STEPS = {USUAL: 80, NEW: 51}                               # once through the 4,000 rows, but for the last micro-batch
EVERY = {USUAL: 10, NEW: 6}                                # steps between two looks at the held-out loss: about 500 rows. The end is looked at in any case
ALMOST = 0.97                                              # the share of the rows that a run has to train on at least
#: {run: (the seed, rows sorted at a time)}, in this order: by turns the usual one comes first and the other one
RUNS = {f"{n}-{seed}": (seed, n) for seed in range(SEEDS) for n in ((USUAL, NEW) if seed % 2 == 0 else (NEW, USUAL))}
WORSE_BY = 0.01                                            # how much higher the held-out loss may be, as a share, with the whole interval
SWITCHES = sorted({*whole.SWITCHES, "SORT_ROWS"})
GOOD, HIGHER, BREAKS, UNCLEAR, UNREAD = whole.GOOD, whole.HIGHER, whole.BREAKS, whole.UNCLEAR, whole.UNREAD


def environment(name, out):
    """The variables of one run, set from outside as a user sets them."""
    seed, n = RUNS[name]
    return {**loop.COMMON, **loop.LOOPS[loop.ONE], "STEPS": str(STEPS[n]), "EVAL_EVERY": str(EVERY[n]), "N_TRAIN": str(ROWS), "SEED": str(seed), **pad.ARMS[ARM][0], "SORT_ROWS": str(n), "OUT": str(out)}


def looks(n):
    """The steps after which the held-out loss is taken. 0 is before the training, and the trainer always looks once more when it is done, also right after a look."""
    return [*range(0, STEPS[n] + 1, EVERY[n]), STEPS[n]]


def trained_on(doc, steps=None):
    return sum(rows for rows, *_ in doc["batches"][:None if steps is None else steps * loop.ACCUM])


def fell(docs, n):
    """The held-out loss over the rows trained on, as the mean of the seeds, and the first look from which it stays within WORSE_BY of its end."""
    curve = [[trained_on(docs[0], s), round(statistics.fmean(d["held_out"][i] for d in docs), 4)] for i, s in enumerate(looks(n))]
    far = [i for i, (_, x) in enumerate(curve) if abs(x / curve[-1][1] - 1) > WORSE_BY]
    return curve, curve[far[-1] + 1 if far else 0][0]


def wrong(doc, name):
    n = RUNS[name][1]
    why = whole.faults(doc, ARM, STEPS[n], len(looks(n)), HELD_ROWS, {"SORT_ROWS": str(n)}, loop.BUDGET)
    if not why and not ALMOST * ROWS <= trained_on(doc) <= ROWS:
        why.append(f"it trained on {trained_on(doc)} rows of {ROWS}")
    return why


def seconds(doc):
    """For 4,000 rows. The two settings leave out a last micro-batch of different size."""
    return whole.seconds(doc) * ROWS / trained_on(doc)


def judge(docs):
    why, both, broke = [], [], []
    for seed in range(SEEDS):
        a, b = (docs.get(f"{n}-{seed}") for n in (USUAL, NEW))
        bad = {n: wrong(d, f"{n}-{seed}") for n, d in ((USUAL, a), (NEW, b))}
        if not any(bad.values()):
            both.append((a, b))
        if not bad[USUAL] and (b or {}).get("batches"):      # before its first micro-batch the sorting has changed nothing
            broke += [f"{NEW}-{seed}: {w}" for w in whole.broken(b)]
        why += [f"{n}-{seed}: {w}" for n, x in bad.items() for w in x]
    out = {"seeds": len(both), "why": why}
    if broke:
        return {**out, "verdict": BREAKS, "time": UNREAD, "why": broke}
    if len(both) < LEAST:
        return {**out, "verdict": UNREAD, "time": UNREAD}
    sides = dict(zip((USUAL, NEW), zip(*both)))
    def more(look):
        return red.interval([b["held_out"][look] / a["held_out"][look] - 1 for a, b in both], 5)
    saved = red.interval([seconds(a) - seconds(b) for a, b in both], 1)
    last, usual = more(-1), statistics.fmean(map(seconds, sides[USUAL]))
    falls = {n: fell(ds, n) for n, ds in sides.items()}
    learned = min(1 - a["held_out"][-1] / a["held_out"][0] for a in sides[USUAL])
    out.update({"held-out loss": {n: [round(d["held_out"][-1], 5) for d in ds] for n, ds in sides.items()}, "higher by": last, "higher by, at the first look": more(1),
                "after so many rows": {n: curve for n, (curve, _) in falls.items()}, "at its end from": {n: rows for n, (_, rows) in falls.items()},
                "between the seeds": {n: round(statistics.stdev(d["held_out"][-1] for d in ds) / statistics.fmean(d["held_out"][-1] for d in ds), 5) for n, ds in sides.items()},
                "seconds for 4,000 rows": {n: [round(seconds(d), 1) for d in ds] for n, ds in sides.items()}, "saves_s": saved, "share": round(saved[0] / usual, 3), "time": red.says(saved, usual),
                "rows": {n: trained_on(ds[0]) for n, ds in sides.items()}, "tokens a micro-batch": {n: round(statistics.fmean(b[2] for b in ds[0]["batches"])) for n, ds in sides.items()},
                "padding": {n: round(1 - sum(b[2] for b in ds[0]["batches"]) / sum(map(loop.positions, ds[0]["batches"])), 3) for n, ds in sides.items()}, "peak_gb": {n: round(max(d["peak"] for d in ds) / 1e9, 2) for n, ds in sides.items()}})
    if learned <= red.ALIKE_MEAN:
        return {**out, "verdict": UNCLEAR, "why": [*why, f"a run with {USUAL} lowered the held-out loss by {learned:.1%}, and below {red.ALIKE_MEAN:.0%} that shows nothing"]}
    return {**out, "verdict": GOOD if last[2] <= WORSE_BY else HIGHER if last[1] > 0 else UNCLEAR}


def reading(folder):
    docs = {}
    for name in RUNS:
        try:
            docs[name] = json.loads((Path(folder) / f"loop-{name}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    got = judge(docs)
    x = got.get("higher by")
    said = f"held-out loss {got['verdict']} (" + (f"{x[0]:+.2%}, {x[1]:+.2%} to {x[2]:+.2%}{', higher but within the bar' if x[1] > 0 and x[2] <= WORSE_BY else ''}" if x else got["why"][0]) + f"); time {got['time']}" + (f" ({got['saves_s'][0]} s, {got['share']:.0%})" if x else "")
    return {**got, "verdict": said, "says": got["verdict"]}


def main(argv):
    folder = Path(argv[1])
    out = reading(folder)
    (folder / "dnm_sort_reading.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"VERDICT {out['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
