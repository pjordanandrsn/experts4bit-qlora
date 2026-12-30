#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 12: whole trainings at the trainer's own default token budget, with today's settings and with all four new ones. What each run is started with, and the reading
(DNM-AMENDMENT-12.md). It is dnm_whole_reduce.py's reading with other arms and bounds. Standard library only.

    dnm_default_reduce.py score FOLDER    dnm_default_reading.json, and the verdict on the last line"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_bucket_reduce as bucket  # noqa: E402


def _own():
    """dnm_whole_reduce.py once more, under another name, so that what is set below changes nothing for Amendment 6."""
    spec = importlib.util.spec_from_file_location("dnm_whole_reduce_at_the_default", HERE / "dnm_whole_reduce.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


own = _own()
environment_, faults_, judge_ = own.environment, own.faults, own.judge
own.pad, own.PLAN, own.OPEN = bucket.pad, "DNM-AMENDMENT-12.md", ()
own.BUDGET = bucket.BUDGET[bucket.USUAL]                   # places a micro-batch may have: the trainer's default
own.NEW, own.SEEDS, own.LEAST = "C", 5, 4                  # the three switches and buckets
own.HELD_ROWS = 128                                        # as in Amendment 8: a look at 256 takes 45 s
own.STEPS, own.EARLY = 124, 30                             # once through the 4,000 rows, and about as many of them before the training's own loss is read as in Amendment 6
own.RUNS = {f"{arm}-{seed}": (seed, arm) for seed in range(own.SEEDS) for arm in (("A", own.NEW) if seed % 2 == 0 else (own.NEW, "A"))}
own.SWITCHES = sorted({k for env, *_ in own.pad.ARMS.values() for k in env})


def environment(name, out):
    return {**environment_(name, out), "TOKEN_BUDGET": str(own.BUDGET)}


def wrong(doc, name):
    """Beside Amendment 6's: which way the adapters went, over the training and its two looks."""
    arm = own.RUNS[name][1]
    if why := faults_(doc, arm, own.STEPS, 2, own.HELD_ROWS, budget=own.BUDGET):
        return why
    single, buckets, by_one = (doc["adapter_calls"].get(k, 0) for k in bucket.WAYS)
    calls = own.red.LAYERS * (4 * len(doc["batches"]) + 2 * doc["held_out_rows"] * len(doc["held_out"]))          # the recompute's too, and a held-out row goes through alone
    long = 4 * own.red.LAYERS * sum(own.loop.positions(b) >= own.loop.LONG for b in doc["batches"])
    if single + buckets + by_one != calls or ((single or not buckets) if "NF4_QLORA_PAD_BUCKETS" in own.pad.ARMS[arm][0] else (not single or buckets > long)):
        return [f"its adapters went {single} times in one block, {buckets} in buckets and {by_one} expert by expert, in {calls} calls with {long} in long micro-batches"]
    return []


def judge(docs):
    """With what no verdict asks: how many of the training's calls went expert by expert, and how many of its products were decoded once. In short micro-batches the first switch
    has hardly anything to do, and a run in which it did nothing is still one with it."""
    ran = {arm: {name: d for name, d in docs.items() if own.RUNS[name][1] == arm and not wrong(d, name)} for arm in ("A", own.NEW)}
    return {**judge_(docs), "of the training's calls": {arm: {"expert by expert": {name: round(d["adapter_calls"]["loop"] / (4 * own.red.LAYERS * len(d["batches"])), 4) for name, d in ds.items()},
                                                              "decoded once": {name: round(d["routes"]["decoded_dgrad"] / (2 * own.red.LAYERS * len(d["batches"])), 4) for name, d in ds.items()}} for arm, ds in ran.items()}}


own.environment, own.wrong, own.judge = environment, wrong, judge


def main(argv):
    folder = Path(argv[1])
    out = own.reading(folder)
    (folder / "dnm_default_reading.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"VERDICT {out['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
