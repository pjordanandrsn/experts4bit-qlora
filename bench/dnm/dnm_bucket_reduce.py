#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 10: do the adapters' products cost less in short micro-batches when every call pads by buckets? The arms, the two token budgets and the reading
(DNM-AMENDMENT-10.md). It is dnm_pad_reduce.py's reading with other arms. Standard library only.

    dnm_bucket_reduce.py score FOLDER    dnm_bucket_reading.json, and the verdict on the last line"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]


def _own():
    """dnm_pad_reduce.py once more, under another name, so that what is set below changes nothing for Amendment 5."""
    spec = importlib.util.spec_from_file_location("dnm_pad_reduce_for_buckets", HERE / "dnm_pad_reduce.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


pad = _own()
loop, red = pad.loop, pad.red
PLAN, OPEN = "DNM-AMENDMENT-10.md", ()                     # a box is refused while anything is open
BUCKETS = {"NF4_QLORA_PAD_BUCKETS": "1"}                   # every call. Unset, a call buckets from 16,384 routed rows on, which are loop.LONG tokens with eight experts each
FULL, USUAL = "4,096 places", "2,048 places"               # a micro-batch: the lane's budget, and the trainer's own default
BUDGET = {FULL: 4096, USUAL: 2048}
three = pad.ARMS["Q"]
pad.PLAN, pad.OPEN = PLAN, OPEN
pad.ARMS = {"A": ({}, False, True), "C": ({**three[0], **BUCKETS}, *three[1:]), "P": (BUCKETS, False, True), "Q": three}
pad.SAID = {"A": "today", "C": "the three switches and buckets", "P": "today and buckets", "Q": "the three switches"}
pad.ONE, pad.SHORT = USUAL, {"2048": USUAL, "4096": FULL}  # the pairs come from behind the rows of the first
pad.GROUPS, pad.PASSES, pad.PROFILED = {USUAL: 24, FULL: 24}, {USUAL: 2, FULL: 2}, {USUAL: "QC", FULL: ""}
pad.CHANGES = {"buckets beside the three switches": ("Q", "C"), "buckets with today's settings": ("A", "P"), "all four": ("A", "C"), "the three switches": ("A", "Q")}
pad.DECIDES = tuple(pad.CHANGES)[:3]                       # the last one was judged on the sixth box
pad.PAIRED = ("A", "P", "C")                               # the three switches alone were judged there too


def environment(name, out):
    """The trainer's variables. It is started with the padding left out and with the mask; every step then has its own arm's."""
    return {**loop.COMMON, **loop.LOOPS[loop.ONE], "TOKEN_BUDGET": str(BUDGET[name]), "STEPS": str(len(pad.plan(name))), "EVAL_EVERY": "100000", "LR": "0", **pad.OUT, "OUT": str(out)}


def adapters_wrong(step, group):
    """Why a step's adapters did not go the way that its arm says. A block of more than 2 GiB goes expert by expert in every arm."""
    arm, path, each = step["arm"], step["path"], 4 * red.LAYERS                          # two calls in each layer's forward, and in its recompute
    long = each * sum((n if pad.left_out(arm) else rows * width) >= loop.LONG for rows, width, n in group)
    calls, single, buckets = each * len(group), path["padded"], path["padded_bucketed"]
    if single + buckets + path["loop"] != calls or (single if "NF4_QLORA_PAD_BUCKETS" in pad.ARMS[arm][0] else buckets > long or single > calls - long):
        return [f"{arm}: its adapters' calls {path} do not show its way, with {long} of {calls} in long micro-batches"]
    return []


WAYS = ("padded", "padded_bucketed", "loop")


def pairs_wrong(doc):
    """Why the pairs' arms did not go their ways. Each layer's forward has two calls, and is not computed again here."""
    long, why = any(b["positions"] >= loop.LONG for p in doc["pairs"] for b in p["batches"]), []
    for arm in pad.PAIRED:
        single, buckets, by_one = ((doc["counts"].get(arm) or {}).get(f"adapters {k}", 0) for k in WAYS)
        if single + buckets + by_one != 2 * doc["layer_passes"] or ((single or not buckets) if "NF4_QLORA_PAD_BUCKETS" in pad.ARMS[arm][0] else (not single or buckets and not long)):
            why.append(f"{arm}: its adapters went {single} times in one block, {buckets} in buckets and {by_one} one by one, in {2 * doc['layer_passes']} calls")
    return why


unsound_, pairs_unread_ = pad.unsound, pad.pairs_unread
pad.environment = environment
pad.unsound = lambda name, step, group: unsound_(name, step, group) + adapters_wrong(step, group)
pad.pairs_unread = lambda doc: pairs_unread_(doc) or pairs_wrong(doc)


def reading(folder):
    return pad.reading(folder)


def main(argv):
    folder = Path(argv[1])
    out = reading(folder)
    (folder / "dnm_bucket_reading.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"VERDICT {out['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
