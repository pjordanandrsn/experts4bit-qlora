#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 9: is a held-out evaluation of e4b's trainer sooner done with several rows in one forward (EVAL_TOKENS), and is its number the same? What each run is started
with, and the reading (DNM-AMENDMENT-9.md). Standard library only.

    dnm_eval_reduce.py score FOLDER    dnm_eval_reading.json, and the verdict on the last line"""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_whole_reduce as whole  # noqa: E402

pad, loop, red = whole.pad, whole.loop, whole.red
PLAN, OPEN = "DNM-AMENDMENT-9.md", ()                      # a box is refused while anything is open
TOKENS = 4096                                              # EVAL_TOKENS of the new way. The usual one is 0, a row at a time
CARD, HOST = "card", "host"                                # where the experts are: on the card, or in the host's memory and on the card a layer at a time
PLACES = {CARD: loop.ONE, HOST: loop.MAJOR}
HELD = {CARD: 256, HOST: 64}                               # rows of a look. 64 is what the trainer takes by itself
#: {run: (where the experts are, the arm)}, in this order. A is today's settings, Q has the three switches
RUNS = {f"{place}-{said}": (place, arm) for place in PLACES for said, arm in (("today", "A"), ("new", "Q"))}
LOOKS = (0, TOKENS, TOKENS, 0, 0, TOKENS)                  # the looks behind the training, all at the same weights
STEPS, ROWS, EVERY = 10, whole.ROWS, 50                    # EVERY: after how many steps the trainer looks by itself
APART = 0.003                                              # how far the number may lie from the one a row at a time gives, as a share. Four processes of this trainer ended within that (bench/p146)
ALIKE = 0.001                                              # how far looks of the same way may lie apart, as a share
SWITCHES = sorted({*whole.SWITCHES, "EVAL_TOKENS"})        # what a run's receipt says of its environment
SAME, OTHER, UNCLEAR, UNREAD, FASTER, NOT_FASTER = "SAME", "OTHER", red.UNCLEAR, red.UNREAD, "FASTER", "NOT FASTER"


def environment(name, out):
    """The variables of one run, set from outside as a user sets them."""
    place, arm = RUNS[name]
    return {**loop.COMMON, **loop.LOOPS[PLACES[place]], "STEPS": str(STEPS), "EVAL_EVERY": "100000", "N_TRAIN": str(ROWS), **pad.ARMS[arm][0], "EVAL_TOKENS": str(TOKENS), "OUT": str(out)}


def look_wrong(x, tokens, rows, mask):
    """Why one look is not what it was to be. ``mask``: whether rows together get the padding mask. A row alone never has one."""
    if x["tokens"] != tokens:
        return f"it had {x['tokens']} for EVAL_TOKENS, and not {tokens}"
    if len(x["rows"]) != rows or not all(map(red.number, (*x["rows"], x["loss"]))) or abs(statistics.fmean(x["rows"]) - x["loss"]) > 1e-6:
        return f"its loss {x['loss']} is not the mean of {rows} rows' own"
    forwards = len(x["forwards"]) if tokens else rows
    calls, padded = x["calls"], sum(map(loop.padded, x["forwards"]))
    if sum(calls.values()) != red.LAYERS * forwards:
        return f"its attention was called {sum(calls.values())} times for {forwards} forwards, so not every one had the memory it needed"
    if calls["masked"] < red.LAYERS * padded if tokens and mask else calls["masked"]:
        return f"its attention's calls were {calls}, with {padded} of {forwards} forwards padded and {'the' if tokens and mask else 'no'} mask to give"
    if tokens and (sum(n for n, *_ in x["forwards"]) != rows or max(map(loop.positions, x["forwards"])) > tokens):
        return f"its forwards were {x['forwards']}"
    return ""


def wrong(doc, name):
    """Why a run is not what its name says, or did not get to its end."""
    if not doc:
        return ["no receipt"]
    if doc.get("failed"):
        return [doc["failed"]]
    place, arm = RUNS[name]
    why = [] if (doc.get("e4b") or {}).get("of_the_kit") is False else ["another e4b than the installed one"]
    if doc["switches"] != {**pad.ARMS[arm][0], "EVAL_TOKENS": str(TOKENS)}:
        why.append(f"its switches were {doc['switches']}")
    losses = [s["loss"] for s in doc["steps"]]
    if len(losses) != STEPS or not all(map(red.number, losses)):
        why.append(f"{len(losses)} steps of {STEPS}, and {sum(not red.number(x) for x in losses)} losses are no number")
    a = doc["adapter"]
    if not a["tensors"] or a["not finite"] or a["never trained"]:
        why.append(f"its adapter has {a['tensors']} tensors, {a['not finite']} not finite and {a['never trained']} never trained")
    want = (TOKENS, *LOOKS)                                # the first one is before the training, with what the environment says
    if len(doc["looks"]) != len(want):
        return [*why, f"it looked {len(doc['looks'])} times, and not {len(want)}"]
    return why + [f"look {i}: {w}" for i, (x, tokens) in enumerate(zip(doc["looks"], want)) if (w := look_wrong(x, tokens, HELD[place], pad.ARMS[arm][2]))]


def compare(doc, name):
    """One run's looks behind its training: how far the two ways' numbers lie apart, and how long they take."""
    ways = {tokens: [x for x in doc["looks"][1:] if x["tokens"] == tokens] for tokens in (0, TOKENS)}
    alone, together = ways[0], ways[TOKENS]
    loss, took = ({k: [x[what] for x in xs] for k, xs in ways.items()} for what in ("loss", "seconds"))
    usual, new = (statistics.median(took[k]) for k in (0, TOKENS))
    step = statistics.median(s["step_wall_ms"] for s in doc["steps"][loop.WARM:]) / 1000
    rows = [b - a for a, b in zip(alone[0]["rows"], together[0]["rows"])]
    out = {"apart": statistics.fmean(loss[TOKENS]) / statistics.fmean(loss[0]) - 1, "looks of the same way": max(max(x) / min(x) - 1 for x in loss.values()), "loss": {"alone": loss[0], "together": loss[TOKENS]}, "a row's own, the furthest": max(map(abs, rows)), "a row's own, on average": statistics.fmean(map(abs, rows)),
           "seconds": {"alone": [round(x, 2) for x in took[0]], "together": [round(x, 2) for x in took[TOKENS]]}, "times as fast": round(usual / new, 1), "time": FASTER if max(took[TOKENS]) < min(took[0]) else NOT_FASTER,
           "forwards": {"alone": HELD[RUNS[name][0]], "together": len(together[0]["forwards"])}, "padding": round(1 - sum(b[2] for b in together[0]["forwards"]) / sum(map(loop.positions, together[0]["forwards"])), 3),
           "peak_gb": {"training": round(doc["looks"][1]["peak before"] / 1e9, 2), "alone": round(max(x["peak"] for x in alone) / 1e9, 2), "together": round(max(x["peak"] for x in together) / 1e9, 2)}, "step_s": round(step, 2)}
    if HELD[RUNS[name][0]] == 64:                          # the trainer's own look
        out["share of a training that looks every 50 steps"] = {k: round(x / (EVERY * step + x), 3) for k, x in (("alone", usual), ("together", new))}
    return out


def judge(docs):
    bad = {name: wrong(docs.get(name), name) for name in RUNS}
    runs = {name: compare(docs[name], name) for name in RUNS if not bad[name]}
    places = {}
    for place in PLACES:
        both = [runs[n] for n, (p, _) in RUNS.items() if p == place and n in runs]
        whole_ = len(both) == sum(p == place for p, _ in RUNS.values())
        places[place] = {"number": UNREAD, "time": UNREAD} if not whole_ else {"number": UNCLEAR if any(r["looks of the same way"] > ALIKE for r in both) else SAME if all(abs(r["apart"]) <= APART for r in both) else OTHER, "time": FASTER if all(r["time"] == FASTER for r in both) else NOT_FASTER}
    return {"places": places, "runs": runs, "why": [f"{name}: {w}" for name, x in bad.items() for w in x]}


def reading(folder):
    docs = {}
    for name in RUNS:
        try:
            docs[name] = json.loads((Path(folder) / f"loop-{name}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    got = judge(docs)
    said = "; ".join(f"experts on the {p}: number {v['number']}, time {v['time']}" + "".join(f", {n.split('-')[1]} {r['apart']:+.3%} and {r['times as fast']} times as fast" for n, r in got["runs"].items() if RUNS[n][0] == p) for p, v in got["places"].items())
    return {**got, "verdict": said + (f" ({got['why'][0]})" if got["why"] else ""), "says": {p: v["number"] for p, v in got["places"].items()}}


def main(argv):
    folder = Path(argv[1])
    out = reading(folder)
    (folder / "dnm_eval_reading.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"VERDICT {out['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
