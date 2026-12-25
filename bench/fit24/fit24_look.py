#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Look FIT24, the second one: its pins, its settings, the order, and what "fits" means (FIT24-LOOK-2.md). Standard library only.

    fit24_look.py order            the gradient checks and the draws, one a line, in their order
    fit24_look.py read FOLDER      one table and one word for each setting; writes fit24_read.json. A look: no number of it is a result"""
import calendar
import json
import re
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# -- the pins ------------------------------------------------------------------------------------------------------------------------------------
E4B_SHA, GNF4_SHA = "0683d1c82125cddf4ea5f7f147af8e0f631920c3", "00b10cb020adf9c0d37888bf418616b7cbe6063e"
TORCH, TRITON = "2.14.1+cu130", "3.7.1"
ARM_FILE_SHA256 = "cdaf26d92c2d46579a15bc7f27aa85ae4a09e300b1794819cbf4a74bfd191889"
TEXT_SHA256, TOKENS_SHA256 = "5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb", "bfc742f67e376ecfee191e2c6fd34170ab2ed310260a8c89bc79c46e3e7521ac"

# -- the settings --------------------------------------------------------------------------------------------------------------------------------
LAYERS, STEPS, ACCUM, PROFILED, FIRST_READ = 48, 60, 4, 3, 11
LIMITS = {"S": None, "N": None, "N230": 23.0}         # keep_layers_under_gb. S is what the packages do by themselves
NODE = {"S": False, "N": True, "N230": True}          # the training loss as one autograd node, which the package leaves off
#: KBL_KEEP tells lane KBL's hook to ask the package for the setting; the value is this look's
SWITCHES = {arm: {**({} if gb is None else {"KBL_KEEP": "F", "FIT24_LIMIT_GB": str(gb)}), **({"E4B_ONE_NODE_LOSS": "1"} if NODE[arm] else {})} for arm, gb in LIMITS.items()}
GATES = ("gate-S", "gate-S-again", "gate-N", "gate-N230")
DRAWS = ("S-1", "N-1", "N230-1")                      # the riskiest last: a run that is cut loses that one
TOLERANCE = {}                                        # every gradient must be S's bytes
CARD, CAPABILITY, CLOCK_MHZ = "NVIDIA GeForce RTX 4090", (8, 9), 2400
#: how many layers each limit keeps by length on this card, from the package's own formula on a CPU. The box computes it again from what it installed
TABLE = json.loads((HERE / "fit24_layers.json").read_text(encoding="utf-8")) if (HERE / "fit24_layers.json").exists() else {}
LONG = ("second_longest_as_left", "longest_as_left", "longest_micro_batch")

# -- what the words mean, fixed before the run -----------------------------------------------------------------------------------------------------
ROOM_BYTES = 500_000_000
TIME_COUNTS = 0.05                                     # one draw each: a smaller difference of two step times is none
END_S, GAP_S = 1.0, 5.0                                # the readings from outside have to reach the draw's end, and leave no longer hole
FITS, TIGHT, FULL, UNREAD = "FITS WITH ROOM", "FITS, TIGHT", "DOES NOT FIT", "NOT READ"


def arm_of(tag):
    return re.sub(r"^gate-|-again$|-\d+$", "", re.sub(r"-again$", "", tag))


def layers(arm, positions, first):
    """How many layers ``arm`` keeps in a micro-batch of ``positions``; ``first``: no adapter has a gradient yet."""
    return 0 if LIMITS[arm] is None else sum(positions <= p for p in TABLE[arm]["first" if first else "later"])


def _json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def gradients(folder):
    """{arm: what the shared gate said of its gradients against S's}; S's own is its second reading against its first."""
    out = {}
    for gate in GATES[1:]:
        arm, doc, made = arm_of(gate), _json(folder / f"{gate}.json"), _json(folder / f"grad_gate-{arm_of(gate)}.json")
        if (doc or {}).get("out_of_memory"):
            out[arm] = {"verdict": "OUT OF MEMORY", "why": [doc["out_of_memory"][:200]]}
        elif made is None:
            out[arm] = {"verdict": "NOT READ", "why": [str((doc or {}).get("refused") or "its process left no gradients")]}
        elif (doc or {}).get("node_calls") != ACCUM * NODE[arm]:
            out[arm] = {"verdict": "NOT READ", "why": [f"the node took {(doc or {}).get('node_calls')} of the {ACCUM} micro-batches, not {ACCUM * NODE[arm]}"]}
        else:
            out[arm] = {"verdict": made["verdict"], "why": [] if made["verdict"] == "PASS" else [f"{made.get('same_bytes')} of {made.get('expected')} the same bytes"],
                        **{k: made.get(k) for k in ("expected", "same_bytes", "worst")}}
    return out


def used(path):
    """[(seconds since 1970, bytes)] of the card's used memory, from nvidia-smi's lines ``2026/12/25 16:38:25.123, 24081``."""
    out = []
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return out
    for line in lines:
        m = re.fullmatch(r"\s*(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d)\.(\d+), (\d+)\s*", line)
        if m:
            out.append((calendar.timegm(time.strptime(m[1], "%Y/%m/%d %H:%M:%S")) + float(f"0.{m[2]}"), int(m[3]) * 2 ** 20))
    return out


def wrong_layers(arm, rec):
    """The timed micro-batches that kept another number of layers than the table says."""
    kept = rec.get("kept_by_micro_batch") or []
    if LIMITS[arm] is None:
        return ["the default kept layers"] if kept else []
    if len(kept) != STEPS * ACCUM:
        return [f"{len(kept)} of {STEPS * ACCUM} micro-batches were written down"]
    off = [(k, p, n) for k, (p, n) in enumerate(kept) if n != layers(arm, p, k % ACCUM == 0)]
    return [f"micro-batch {off[0][0]} of {off[0][1]} positions kept {off[0][2]} layers; {len(off)} such"] if off else []


def wrong_loss(arm, rec):
    """The steps and the untimed long texts whose loss was not the one the setting asks for."""
    calls, node = (rec.get("fit24") or {}).get("node_calls") or [], int(NODE[arm])
    if len(calls) != STEPS + 1:
        return ["the node's count was not written down after every step"]
    took = {f"step {i}": (b - a, ACCUM * node) for i, (a, b) in enumerate(zip(calls, calls[1:]), 1)}
    took.update({k.replace("_", " "): (rec[k].get("node_calls"), 2 * node) for k in LONG if len((rec.get(k) or {}).get("passes") or []) == 2})
    off = [f"{n} micro-batches of {what}, not {want}" for what, (n, want) in took.items() if n != want]
    return [f"the node took {off[0]}; {len(off)} such"] if off else []


def reading(tag, folder):
    """One draw in one row. A number that could not be read is None, never a guess."""
    arm, r = arm_of(tag), _json(folder / f"{tag}.json")
    row = {"setting": arm, "limit_gb": LIMITS[arm], "word": UNREAD, "why": []}
    seen = used(folder / f"used-{tag}.txt")
    if seen:
        row["most_used"] = max(b for _, b in seen)
        row["samples"], row["longest_gap_s"] = len(seen), round(max((b[0] - a[0] for a, b in zip(seen, seen[1:])), default=0), 2)
    if r is None:
        return {**row, "why": ["no receipt"]}
    row["card"] = (_json(folder / "card.json") or {}).get("handed_out")
    if r.get("status") == "oom":
        w = _json(folder / f"where-{tag}.json") or {}
        return {**row, "word": FULL, "why": [f"out of memory in step {w.get('step')}, micro-batch {w.get('micro_batch')} of {w.get('positions')} positions" if w else str(r.get("reason"))[:300]]}
    if r.get("status") != "ok":
        return {**row, "why": [f"{r.get('status')}: {str(r.get('reason'))[:200]}"]}
    rec = (r.get("arm_hook") or {}).get("record") or {}
    mem, own = rec.get("fit24") or {}, (rec.get("own") or {}).get("step_ms") or []
    edges, ends = rec.get("edges") or [], mem.get("after_each_step") or []
    row.update(ms_a_step=round(statistics.median(own[FIRST_READ - 1:]), 1) if len(own) == STEPS else None, held_out=r.get("eval_loss_final"),
               allocated_in_the_steps=edges[-1]["peak_allocated"] if edges else None, reserved_in_the_steps=edges[-1]["peak_reserved"] if edges else None,
               kept=round(sum(n for _, n in rec.get("kept_by_micro_batch") or []) / (STEPS * ACCUM * LAYERS), 4))
    if edges and seen:                                 # the 60 steps alone, by the edges' own stamps
        row["most_used_in_the_steps"] = max((b for t, b in seen if edges[0]["t"] <= t <= edges[-1]["t"]), default=None)
    row["long"] = {x: {"positions": (rec.get(x) or {}).get("slots"), "full": bool((rec.get(x) or {}).get("out_of_memory")), "finished": len((rec.get(x) or {}).get("passes") or []) == 2,
                       "allocated": max((p["loss_backward"]["peak"] for p in (rec.get(x) or {}).get("passes") or []), default=None),
                       "reserved": ((rec.get(x) or {}).get("memory") or {}).get("peak_reserved")} for x in LONG}
    for what in ("allocated", "reserved"):             # the highest of the whole draw, the long texts among it
        row[what] = max((x for x in (row[f"{what}_in_the_steps"], *(t[what] for t in row["long"].values())) if x is not None), default=None)
    start, end = mem.get("after_load"), mem.get("at_the_end")
    inside = [m["card_used"] for m in (start, *ends, *((rec.get(x) or {}).get("memory") for x in LONG), end) if m]
    row["most_used_seen_from_inside"] = max(inside, default=None)
    row["gave_back"] = end["gave_back"] - start["gave_back"] if start and end else None
    row["gave_back_in_the_steps"] = ends[-1]["gave_back"] - start["gave_back"] if start and ends else None
    row["clock"] = {k: (_json(folder / f"clock-{tag}.json") or {}).get(k) for k in ("verdict", "sm_median")}
    row["why"] = wrong_layers(arm, rec) + wrong_loss(arm, rec)
    if row["why"]:                                     # another setting than the one asked for: its numbers say nothing of this one
        return row
    full = [k.replace("_", " ") for k, x in row["long"].items() if x["full"]]
    if full:
        return {**row, "word": FULL, "why": [f"ran the {STEPS} steps, then out of memory: {', '.join(full)}"]}
    unread = [k.replace("_", " ") for k, x in row["long"].items() if not x["finished"]]
    if unread:
        return {**row, "why": [f"nothing was read of {', '.join(unread)}"]}
    if None in (row.get("most_used"), row["card"], row["gave_back"]):
        return {**row, "why": ["the card's used memory or the allocator's count is missing"]}
    if seen[0][0] > start["t"] or seen[-1][0] < end["t"] - END_S or row["longest_gap_s"] > GAP_S:
        return {**row, "why": ["the readings of the card's used memory do not cover the draw"]}
    row["most_used"] = max(row["most_used"], *inside)  # the same quantity, read by the process itself between its steps and after each long text
    row["room"] = row["card"] - row["most_used"]
    tight = [f"the allocator gave its cache back {row['gave_back']} times"] * bool(row["gave_back"]) + [f"only {row['room'] / 1e9:.2f} GB were never used"] * (row["room"] < ROOM_BYTES)
    return {**row, "word": TIGHT if tight else FITS, "why": tight}


def times(rows):
    """Two step times side by side. Under ``TIME_COUNTS`` there is no difference to speak of, and above it one draw each is a hint."""
    ms, out = {r["setting"]: r.get("ms_a_step") for r in rows if r["word"] != UNREAD}, {}
    for a, b in (("N", "S"), ("N230", "N")):
        if ms.get(a) and ms.get(b):
            d = ms[a] / ms[b] - 1
            out[f"{a} against {b}"] = {"ratio": round(ms[a] / ms[b], 4), "says": "no difference seen" if abs(d) < TIME_COUNTS else f"a hint: {'slower' if d > 0 else 'faster'}"}
    return out


def shown(x, unit=1e9, digits=2):
    return "-" if x is None else f"{x / unit:.{digits}f}"


def read(folder):
    rows, grads = [reading(t, folder) for t in DRAWS], gradients(folder)
    doc = {"look": "FIT24, the second", "pins": {"experts4bit-qlora": E4B_SHA, "grouped-nf4-gemm": GNF4_SHA}, "box": _json(folder / "box.json"), "card": _json(folder / "card.json"),
           "gradients": grads, "settings": rows, "times": times(rows), "not_a_result": "one card, one host, one draw for each setting"}
    lines = [f"{'setting':8} {'s a step':>8} {'held-out':>8} {'kept':>5} {'alloc.':>7} {'reserved':>8} {'card used':>9} {'room':>5} {'gave back':>9}  gradients       word"]
    for r in rows:
        lines.append(f"{r['setting']:8} {shown(r.get('ms_a_step'), 1e3, 3):>8} {r.get('held_out') if r.get('held_out') is not None else '-':>8} {shown(r.get('kept'), .01, 0):>5} {shown(r.get('allocated')):>7} "
                     f"{shown(r.get('reserved')):>8} {shown(r.get('most_used')):>9} {shown(r.get('room')):>5} {'-' if r.get('gave_back') is None else r['gave_back']:>9}  "
                     f"{(grads.get(r['setting']) or {}).get('verdict', '-'):14}  {r['word']}{': ' if r['why'] else ''}{'; '.join(r['why'])}")
    return doc, lines + [f"{pair}: {x['ratio']:.3f} of its step time, {x['says']}" for pair, x in doc["times"].items()]


def main(argv):
    if argv[0] == "order":
        print(*GATES, *DRAWS, sep="\n")
        return 0
    folder = Path(argv[1])
    doc, lines = read(folder)
    (folder / "fit24_read.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(*lines, "LOOK FIT24 " + "; ".join(f"{r['setting']} {r['word']}" for r in doc["settings"]), sep="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
