#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 8: one pass of e4b's trainer over the same rows with today's settings, and with the three switches in two micro-batches a step or in one of twice the size.
What each run is started with, and the reading (DNM-AMENDMENT-8.md). Standard library only.

    dnm_full_reduce.py score FOLDER    dnm_full_reading.json, and the verdict on the last line"""
import json
import statistics
import sys
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_sort_reduce as sort  # noqa: E402

whole, pad, loop, red = sort.whole, sort.pad, sort.loop, sort.red
PLAN, OPEN = "DNM-AMENDMENT-8.md", ()                      # a box is refused while anything is open


class Side(NamedTuple):
    arm: str                                               # of dnm_pad_reduce.ARMS: A is today's, Q has all three switches
    sort_rows: int
    budget: int                                            # places a micro-batch may have
    accum: int                                             # micro-batches a step
    steps: int                                             # once through the 4,000 rows, but for the last micro-batch
    every: int                                             # steps to the look halfway


TODAY, TWO, ONE = "today", "two", "one"
SIDES = {TODAY: Side("A", 64, 4096, 2, 80, 40), TWO: Side("Q", 256, 4096, 2, 51, 26), ONE: Side("Q", 512, 8192, 1, 51, 26)}
SEEDS, ROWS, HELD_ROWS, LEAST, ALMOST = 5, 4000, 128, 4, 0.97
WORSE_BY = 0.01                                            # how much higher the held-out loss may be, as a share, with the whole interval
#: {run: (the seed, the side)}, in this order: by turns another side comes first
RUNS = {f"{side}-{seed}": (seed, side) for seed in range(SEEDS) for side in (*list(SIDES)[seed % 3:], *list(SIDES)[:seed % 3])}
#: {what is compared: (the usual side, the new one)}. The first is judged, and the second says whether the bigger micro-batch is worth it
PAIRS = {"one against today": (TODAY, ONE), "one against two": (TWO, ONE), "two against today": (TODAY, TWO)}
SWITCHES = sort.SWITCHES
GOOD, HIGHER, BREAKS, UNCLEAR, UNREAD = sort.GOOD, sort.HIGHER, sort.BREAKS, sort.UNCLEAR, sort.UNREAD


def environment(name, out):
    """The variables of one run, set from outside as a user sets them."""
    seed, s = RUNS[name][0], SIDES[RUNS[name][1]]
    return {**loop.COMMON, **loop.LOOPS[loop.ONE], "TOKEN_BUDGET": str(s.budget), "GRAD_ACCUM": str(s.accum), "STEPS": str(s.steps), "EVAL_EVERY": str(s.every), "N_TRAIN": str(ROWS),
            "SEED": str(seed), **pad.ARMS[s.arm][0], "SORT_ROWS": str(s.sort_rows), "OUT": str(out)}


def looks(s):
    """The steps after which the held-out loss is taken. 0 is before the training, and the trainer always looks once more when it is done, also right after a look."""
    return [*range(0, s.steps + 1, s.every), s.steps]


def trained_on(doc):
    return sum(rows for rows, *_ in doc["batches"])


def wrong(doc, name):
    s = SIDES[RUNS[name][1]]
    why = whole.faults(doc, s.arm, s.steps, len(looks(s)), HELD_ROWS, {"SORT_ROWS": str(s.sort_rows)}, s.budget, s.accum)
    if not why and not ALMOST * ROWS <= trained_on(doc) <= ROWS:
        why.append(f"it trained on {trained_on(doc)} rows of {ROWS}")
    return why


def card(docs):
    """What the kernels and the allocator did, as the most of any run: adapter calls that went expert by expert, because their padded block would have had more than 2 GiB,
    allocations that failed at first and were tried again, and the memory that was live and that was held."""
    calls = [d.get("adapter_calls") or {} for d in docs]
    return {"adapter calls one by one": max(c.get("loop", 0) / max(1, sum(c.values())) for c in calls), "allocation retries": max(d.get("alloc_retries", 0) for d in docs),
            "peak_gb": round(max(d["peak"] for d in docs) / 1e9, 2), "reserved_gb": round(max(d.get("reserved", 0) for d in docs) / 1e9, 2)}


def seconds(doc):
    """For 4,000 rows. The sides leave out a last micro-batch of different size."""
    return whole.seconds(doc) * ROWS / trained_on(doc)


def compare(both):
    """Two sides over the seeds that have both: how much higher the new one's held-out loss is at the end, and the time that it saves."""
    usual = statistics.fmean(seconds(a) for a, _ in both)
    saved = red.interval([seconds(a) - seconds(b) for a, b in both], 1)
    return {"seeds": len(both), "higher by": red.interval([b["held_out"][-1] / a["held_out"][-1] - 1 for a, b in both], 5), "saves_s": saved, "share": [round(x / usual, 3) for x in saved], "time": red.says(saved, usual)}


def judge(docs):
    bad = {name: wrong(docs.get(name), name) for name in RUNS}
    why = sorted((f"{name}: {w}" for name, x in bad.items() for w in x), key=lambda w: "tokens a micro-batch" not in w)     # a budget that did not fit is said first
    good = {side: [docs[f"{side}-{seed}"] for seed in range(SEEDS) if not bad[f"{side}-{seed}"]] for side in SIDES}
    pairs = {}
    for what, (a, b) in PAIRS.items():
        both = [(docs[f"{a}-{seed}"], docs[f"{b}-{seed}"]) for seed in range(SEEDS) if not bad[f"{a}-{seed}"] and not bad[f"{b}-{seed}"]]
        pairs[what] = compare(both) if len(both) >= LEAST else {"seeds": len(both), "time": UNREAD}
    out = {"pairs": pairs, "why": why, "sides": {side: {
        "held-out loss": [[round(x, 5) for x in d["held_out"]] for d in ds], "seconds for 4,000 rows": [round(seconds(d), 1) for d in ds], **card(ds), "rows": trained_on(ds[0]),
        "tokens a micro-batch": round(statistics.fmean(b[2] for b in ds[0]["batches"])), "padding": round(1 - sum(b[2] for b in ds[0]["batches"]) / sum(map(loop.positions, ds[0]["batches"])), 3)} for side, ds in good.items() if ds}}
    broke = [f"{ONE}-{seed}: {w}" for seed in range(SEEDS) if not bad[f"{TODAY}-{seed}"] and (docs.get(f"{ONE}-{seed}") or {}).get("batches") for w in whole.broken(docs[f"{ONE}-{seed}"])]
    if broke:
        return {**out, "verdict": BREAKS, "why": broke}
    first = pairs["one against today"]
    if "higher by" not in first:
        return {**out, "verdict": UNREAD}
    learned = min(1 - d["held_out"][-1] / d["held_out"][0] for d in good[TODAY])
    if learned <= red.ALIKE_MEAN:
        return {**out, "verdict": UNCLEAR, "why": [*why, f"a run with today's settings lowered the held-out loss by {learned:.1%}, and below {red.ALIKE_MEAN:.0%} that shows nothing"]}
    x = first["higher by"]
    return {**out, "verdict": GOOD if x[2] <= WORSE_BY else HIGHER if x[1] > 0 else UNCLEAR}


def reading(folder):
    docs = {}
    for name in RUNS:
        try:
            docs[name] = json.loads((Path(folder) / f"loop-{name}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    got = judge(docs)
    x = got["pairs"]["one against today"].get("higher by")
    said = f"held-out loss {got['verdict']} (" + (f"{x[0]:+.2%}, {x[1]:+.2%} to {x[2]:+.2%}{', higher but within the bar' if x[1] > 0 and x[2] <= WORSE_BY else ''}" if x and got["verdict"] != BREAKS else got["why"][0]) + ")"
    for what, p in got["pairs"].items():
        said += f"; time of {what} {p['time']}" + (f" ({p['saves_s'][0]} s, {p['share'][0]:.0%})" if "share" in p else "")
    return {**got, "verdict": said, "says": got["verdict"]}


def main(argv):
    folder = Path(argv[1])
    out = reading(folder)
    (folder / "dnm_full_reading.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"VERDICT {out['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
