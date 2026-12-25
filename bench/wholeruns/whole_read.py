# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The two decisions of the whole runs, over the receipts of the boxes (bench/fullpass/WHOLERUNS-PREREG.md). Standard library only.

    python whole_read.py decide E4B.json UNSLOTH.json AXOLOTL.json --out race.json     target, lengths, settings and time limits, from the development boxes
    python whole_read.py read race.json BOX.json ... --causes causes.json --out R.json    the race. It refuses while a stop has no named cause
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from whole_sides import EXAMPLES, GBIT, SHORT, SIDES, require  # noqa: E402

WAY, SHORT_WAY = 0.90, 0.95                                # how much of the way down to the worse competitor a run on 3,000 examples has to go, and one on 1,000
POINTS = 5                                                 # points over the untrained model
DEV_ANSWERS, HELD = 400, 821
SAME_LOSS = 0.001                                          # the untrained model's loss on two boxes
SLACK, BOX_S = 2.0, 6 * 3600                               # a time limit over its prediction, and the longest a box may run
START_S = 12 * 60                                          # of those hours, until the machine is up and the kit is on it
CHECKS_S, SCORING_S = 8 * 60, 13 * 60                      # before the first side, and for each adapter and the untrained model after the last
BOXES, T, GAP = 6, 3.1634, 0.05                            # Student's t, 5 degrees of freedom, 98.75%: both answers together hold at 95%
VOID, MISS = ("machine", "network", "kit"), ("library", "instructions")
NAMES = {"e4b": "e4b", "unsloth": "Unsloth", "axolotl": "Axolotl"}


# ---- after the development boxes -------------------------------------------------------------------------------------------
def useful(right, untrained, n):
    return 100 * (right - untrained) >= POINTS * n


def decide(boxes):
    """``boxes``: {side: {"base": {"digest", "loss", "right"}, "pace_s", "runs": [{"examples", "settings", "loss", "right", "predicted_s"}]}}.
    Everything the race needs, or ``race`` None and why. ``pace_s`` is e4b's documented start on that box, so it says how fast the machine is."""
    require(set(boxes) == set(SIDES), "one development box for each side")
    bases = [b["base"] for b in boxes.values()]
    if len({b["digest"] for b in bases}) > 1 or max(b["loss"] for b in bases) - min(b["loss"] for b in bases) > SAME_LOSS:
        return {"race": None, "why": "the untrained model is not the same on the three boxes, so their losses are not compared"}
    start, slowest = statistics.fmean(b["loss"] for b in bases), max(b["pace_s"] for b in boxes.values())

    def passes(side, run, target):
        return run["loss"] is not None and run["loss"] <= target and useful(run["right"], boxes[side]["base"]["right"], DEV_ANSWERS)
    setters = {}
    for side in ("unsloth", "axolotl"):
        long = [r for r in boxes[side]["runs"] if r["examples"] == EXAMPLES and r["loss"] is not None]
        best = min(long, key=lambda r: r["loss"], default=None)
        if best and best["loss"] < start and useful(best["right"], boxes[side]["base"]["right"], DEV_ANSWERS):
            setters[side] = best["loss"]
    if not setters:
        return {"race": None, "why": "neither competitor's adapter gained five points, so nothing sets a target"}
    by = max(setters, key=setters.get)
    down = start - setters[by]
    target = {EXAMPLES: start - WAY * down, SHORT: start - SHORT_WAY * down}
    sides, left = {}, {}
    for side, box in boxes.items():
        good = [r for r in box["runs"] if passes(side, r, target[r["examples"]])]
        if not good:
            left[side] = "no run of its own passed"
            continue
        run = min(good, key=lambda r: r["predicted_s"])
        sides[side] = {"settings": run["settings"], "examples": run["examples"], "predicted_s": run["predicted_s"],
                       "limit_s": math.ceil(SLACK * run["predicted_s"] * slowest / box["pace_s"])}
    needs = CHECKS_S + sum(s["limit_s"] for s in sides.values()) + SCORING_S * (len(sides) + 1)
    out = {"target": target[EXAMPLES], "set_by": by, "untrained_loss": start, "sides": sides, "not_raced": left, "box_needs_s": needs}
    if "e4b" not in sides or len(sides) < 2:
        return {**out, "race": None, "why": "without e4b and one more side there is no race"}
    if needs > BOX_S - START_S:
        return {**out, "race": None, "why": f"the limits, checks and scoring need {needs / 3600:.1f} hours, and a box has {(BOX_S - START_S) / 3600:.1f}"}
    return {**out, "race": True, "why": None}


# ---- the race -----------------------------------------------------------------------------------------------------------------
def outcome(side, box, causes, target):
    """(what this run counts as, why). ``stop`` is where the box says it ended early; only its reader says whose fault that was."""
    run = box["sides"][side]
    if run["stop"] == "limit" and not run.get("cut_short"):                                                      # cut short: the box ran out before the side's own limit
        return "incomplete", "it reached the time limit"
    if run["stop"]:
        cause = causes.get(box["id"], {}).get(side)
        require(cause and cause["cause"] in VOID + MISS, f"{box['id']} {side}: stopped at {run['stop']}, and nobody has named the cause")
        return ("void" if cause["cause"] in VOID else "missed"), f"{cause['cause']}: {cause['why']}"
    if run["loss"] <= target and useful(run["right"], box["untrained"]["raw"], HELD):
        return "reached", None
    return "missed", "its adapter did not reach the level"


def counted(boxes, causes, sides, target):
    """The box that counts for each order and seed: the first, or the second if the first is void. None where both are."""
    slots = {}
    for box in boxes:
        slots.setdefault((tuple(box["order"]), box["seed"]), []).append(box)
    require(len(slots) == BOXES == len({o for o, _ in slots}) and len({s for _, s in slots}) == BOXES, "not six boxes with six orders and six seeds")
    kept, voids = [], []
    for slot in slots.values():
        require(len(slot) <= 2, "an order was run more than twice")
        for i, box in enumerate(slot):
            got = {s: outcome(s, box, causes, target) for s in sides}
            void = box.get("lost") or any(o == "void" for o, _ in got.values())
            require(void or i == len(slot) - 1, f"{box['id']} counts, so its order must not be run again")
            (voids if void else kept).append({"box": box, "outcomes": got})
    return kept, voids


def computed(run):
    """The same run with its bytes at 1 Gbit/s: the seconds in which it really downloaded are taken out."""
    return run["whole_s"] - run["downloading_s"] + run["bytes"] / GBIT


def ratio(values):
    """The mean of the logarithms and its 97.5% interval, as ratios."""
    logs = [math.log(v) for v in values]
    mean, half = statistics.fmean(logs), T * statistics.stdev(logs) / math.sqrt(len(logs))
    return {"ratio": math.exp(mean), "low": math.exp(mean - half), "high": math.exp(mean + half), "scatter": statistics.stdev(logs), "each": list(values)}


def pair(other, kept):
    """e4b against one other side."""
    both = ("e4b", other)
    reached = {s: sum(k["outcomes"][s][0] == "reached" for k in kept) for s in both}
    out = {"other": other, "reached": reached, "boxes": len(kept), "faster": None, "times": None}
    if min(reached.values()) < BOXES:
        return {**out, "verdict": "not compared"}
    runs = [(k["box"]["sides"]["e4b"], k["box"]["sides"][other]) for k in kept]
    times = {name: ratio([f(a) / f(b) for a, b in runs]) for name, f in (("measured", lambda r: r["whole_s"]), ("computed", computed), ("after_install", lambda r: r["whole_s"] - r["install_s"]),
                                                                       ("training", lambda r: r["training_s"]))}
    m, c = times["measured"], times["computed"]
    clear = (m["high"] < 1 or m["low"] > 1) and abs(m["ratio"] - 1) >= GAP and (m["ratio"] < 1) == (c["ratio"] < 1)
    return {**out, "times": times, "faster": (("e4b" if m["ratio"] < 1 else other) if clear else None), "verdict": "faster" if clear else "undecided"}


def words(p, form):
    """One pair's half of the headline."""
    e, o = "e4b", NAMES[p["other"]]
    if p["verdict"] == "not compared":
        return f"{e} reached the level in {p['reached']['e4b']} of {BOXES} runs and {o} in {p['reached'][p['other']]}, so their times are not compared"
    m, t = p["times"]["measured"], p["times"]["training"]["ratio"]
    if p["verdict"] == "undecided":
        return f"neither {e} nor {o} was faster ({e}'s time over {o}'s: {m['ratio']:.2f}, 97.5% interval {m['low']:.2f} to {m['high']:.2f}; training alone {t:.2f})"
    first, second = (e, o) if p["faster"] == "e4b" else (o, e)
    r, low, high, t = (m["ratio"], m["low"], m["high"], t) if first == e else (1 / m["ratio"], 1 / m["high"], 1 / m["low"], 1 / t)
    return f"{first} took {100 * (1 - r):.0f}% less {form} than {second} (97.5% interval {100 * (1 - high):.0f}% to {100 * (1 - low):.0f}%; training alone: {t:.2f} of its time)"


def form_share(kept, side):
    """How much of a side's gain on the raw prompt the untrained model gets from the chat form alone. None without a gain."""
    raw, chat = (statistics.fmean(k["box"]["untrained"][f] for k in kept) for f in ("raw", "chat"))
    got = [k["box"]["sides"][side]["right"] for k in kept if k["box"]["sides"][side]["right"] is not None]
    gain = statistics.fmean(got) - raw if got else 0
    return (chat - raw) / gain if gain > 0 else None


def read(race, boxes, causes):
    sides, target = list(race["sides"]), race["target"]
    kept, voids = counted(boxes, causes, sides, target)
    pairs = [pair(s, kept) for s in sides if s != "e4b"]
    shares = {s: form_share(kept, s) if kept else None for s in sides}
    mostly = [s for s in sides if shares[s] is not None and shares[s] > 0.5]
    before = {s: [k["box"]["sides"][s]["first_update_s"] / k["box"]["sides"][s]["whole_s"] for k in kept if k["outcomes"][s][0] == "reached"] for s in sides}
    form = "time to the raw-prompt output" if mostly else "time"
    order = sorted(pairs, key=lambda p: (p["faster"] in (None, "e4b"), p["faster"] is None))                 # a loss first, then a win, then the rest
    said = [words(p, form) for p in order]
    lines = []
    if mostly:
        lines.append(f"More than half of the gain on the raw prompt is the answer's form ({', '.join(NAMES[s] for s in mostly)}).")
    lines.append(f"From a clean machine to a held-out loss of {target:.3f} on tool calls, on {BOXES} RTX 5090 boxes: " + "; ".join(said) + ".")
    differ = len({race["sides"][s]["examples"] for s in sides}) > 1
    if differ:
        lines.append("The sides trained on different numbers of examples (" + ", ".join(f"{NAMES[s]} {race['sides'][s]['examples']:,}" for s in sides) + "), so this is a time to the level and not the speed of the same work.")
    return {"headline": lines, "pairs": pairs, "form_share": shares, "share_before_first_update": before,
            "may_say_trains_faster": all(statistics.fmean(v) <= 0.5 for v in before.values() if v),
            "runs": [{"box": k["box"]["id"], "void": v, "outcomes": k["outcomes"], "whole_s": {s: k["box"]["sides"][s]["whole_s"] for s in sides}} for v, group in ((False, kept), (True, voids)) for k in group]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("decide", "read"))
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--causes", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    o = ap.parse_args(argv)
    docs = [json.loads(f.read_text(encoding="utf-8")) for f in o.files]
    got = decide({d["side"]: d for d in docs}) if o.what == "decide" else read(docs[0], docs[1:], json.loads(o.causes.read_text(encoding="utf-8")) if o.causes else {})
    o.out.write_text(json.dumps(got, indent=1) + "\n", encoding="utf-8")
    print("\n".join(got["headline"]) if o.what == "read" else json.dumps({k: got[k] for k in ("race", "why")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
