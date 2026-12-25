# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The two decisions of the whole runs, over the receipts of the boxes (bench/fullpass/WHOLERUNS-PREREG.md). Standard library only.

    python whole_read.py decide E4B.json UNSLOTH.json AXOLOTL.json --causes causes.json --out race.json     target, lengths, settings and time limits, from the development boxes
    python whole_read.py read race.json BOX.json ... --causes causes.json --out R.json                       the race

``causes.json`` is written by an independent reader, from the logs: {side or box: {what stopped: {"cause", "why"}}}. Both decisions refuse while a stop
or a missing score has no named cause, and ``read`` refuses a receipt that is not from the race that race.json describes."""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import whole_sides as W  # noqa: E402
from whole_sides import EXAMPLES, GBIT, MISS, SHORT, SIDES, VOID, require  # noqa: E402

WAY, SHORT_WAY = 0.90, 0.95                                # how much of the way down to the worse competitor a run on 3,000 examples has to go, and one on 1,000
POINTS = 5                                                 # points over the untrained model
DEV_ANSWERS, HELD = 400, 821
SAME_LOSS = 0.001                                          # the untrained model's loss on two boxes
SAME_WORK = 0.10                                           # a run's rows and updates against its development run's. Another seed shuffles and packs them differently
SLACK = 2.0                                                # a time limit over its prediction
BOXES, T, GAP = 6, 3.1634, 0.05                            # Student's t, 5 degrees of freedom, 98.75%: both answers together hold at 95%
NAMES = {"e4b": "e4b", "unsloth": "Unsloth", "axolotl": "Axolotl"}


# ---- causes -----------------------------------------------------------------------------------------------------------------
def named(causes, where, what, happened):
    """The cause that the reader named for it: (kind, why). ``VOID`` kinds are not the library's doing, ``MISS`` kinds are."""
    c = causes.get(where, {}).get(what)
    require(c and c.get("cause") in VOID + MISS and c.get("why"), f"{where}, {what}: {happened}, and nobody has named the cause")
    return c["cause"], c["why"]


# ---- after the development boxes -------------------------------------------------------------------------------------------
def useful(right, untrained, n):
    return 100 * (right - untrained) >= POINTS * n


def missing(box):
    """Whatever a development box did not bring home: [(what, what happened)]."""
    if box.get("stopped") or not box.get("done"):
        return [("box", (box.get("stopped") or {"why": "it did not finish"})["why"])]
    out = [(r["name"], f"stopped at {r['stop']}") for r in box["trials"] + box["runs"] if r["stop"]]
    out += [(f"score {r['name']}", f"no score: {r.get('why')}") for r in box["runs"] if not r["stop"] and None in (r["loss"], r["right"])]
    out += [(f"rows {r['name']}", "no count of its rows") for r in box["runs"] if not r["stop"] and not (r["facts"] or {}).get("rows")]
    out += [] if box["snapshots"] else [("models", "no record of which models it used")]
    return out + [("check", f"no answer from the gradient check: {g['why']}") for g in box["gradients"].values() if g["answer"] is None]


def decide(boxes, causes):
    """``boxes``: {side: what ``whole_box.py dev`` wrote}. Everything the race needs, or ``race`` None and why. ``pace_s`` is e4b's documented start on
    that box, so it says how fast the machine is. What is missing for a cause of ours, the machine's or the network's is measured again first."""
    require(set(boxes) == set(SIDES) and all(b["side"] == s for s, b in boxes.items()), "one development box for each side")
    found = {side: {} for side in boxes}
    for side, box in boxes.items():
        for what, happened in missing(box):
            kind, why = named(causes, side, what, happened)
            require(kind in MISS, f"{side}, {what}: {happened}. The cause is the {kind} ({why}), so that box is run again before anything is decided")
            found[side][what] = {"cause": kind, "why": why, "happened": happened}
    there, left = {s: b for s, b in boxes.items() if "box" not in found[s]}, {s: f"its box stopped: {found[s]['box']['why']}" for s in boxes if "box" in found[s]}
    known = {"causes": {s: f for s, f in found.items() if f}, "not_raced": left}
    if "e4b" not in there or len(there) < 2:
        return {**known, "race": None, "why": "without e4b and one more side there is no race"}
    bases = [b["base"] for b in there.values()]
    for what in ("versions", "torch"):
        require(len({json.dumps(b[what], sort_keys=True) for b in there.values()}) == 1, f"the development boxes did not run the same {what}")
    if len({b["digest"] for b in bases}) > 1 or max(b["loss"] for b in bases) - min(b["loss"] for b in bases) > SAME_LOSS:
        return {**known, "race": None, "why": "the untrained model is not the same on the development boxes, so their losses are not compared"}
    start, slowest = statistics.fmean(b["loss"] for b in bases), max(b["pace_s"] for b in there.values())

    def passes(side, run, target):
        return run["loss"] is not None and run["loss"] <= target and useful(run["right"], there[side]["base"]["right"], DEV_ANSWERS)
    setters = {}
    for side in ("unsloth", "axolotl"):
        long = [r for r in there.get(side, {"runs": []})["runs"] if r["examples"] == EXAMPLES and r["loss"] is not None]
        best = min(long, key=lambda r: r["loss"], default=None)
        if best and best["loss"] < start and useful(best["right"], there[side]["base"]["right"], DEV_ANSWERS):
            setters[side] = best["loss"]
    if not setters:
        return {**known, "race": None, "why": "neither competitor's adapter gained five points, so nothing sets a target"}
    by = max(setters, key=setters.get)
    down = start - setters[by]
    target = {EXAMPLES: start - WAY * down, SHORT: start - SHORT_WAY * down}
    sides = {}
    for side, box in there.items():
        good = [r for r in box["runs"] if not r["stop"] and passes(side, r, target[r["examples"]])]
        if not good:
            left[side] = "no run of its own passed"
            continue
        run = min(good, key=lambda r: r["predicted_s"])
        sides[side] = {"settings": run["settings"], "examples": run["examples"], "updates": run["updates"], "rows": (run["facts"] or {}).get("rows"), "predicted_s": run["predicted_s"],
                       "limit_s": math.ceil(SLACK * run["predicted_s"] * slowest / box["pace_s"]), "snapshots": box["snapshots"]}
    needs = W.seconds(W.race_schedule(sides)) + sum(s["limit_s"] for s in sides.values())
    out = {**known, "versions": there["e4b"]["versions"], "torch": there["e4b"]["torch"], "target": target[EXAMPLES], "set_by": by, "untrained": {"loss": start, "digest": bases[0]["digest"]},
           "sides": sides, "boxes": W.boxes(sides), "box_needs_s": needs}
    if "e4b" not in sides or len(sides) < 2:
        return {**out, "race": None, "why": "without e4b and one more side there is no race"}
    if needs > (has := W.BOX_S - W.START_S - W.END_S):
        return {**out, "race": None, "why": f"the limits, checks and scoring need {needs / 3600:.1f} hours, and a box has {has / 3600:.1f}"}
    return {**out, "race": True, "why": None}


# ---- the race -----------------------------------------------------------------------------------------------------------------
def near(got, planned):
    return got is not None and abs(got - planned) <= SAME_WORK * planned


def belongs(race, box):
    """What in a box's receipt is not the race that race.json describes: a list of reasons. Such a receipt is no outcome of any kind."""
    if box.get("lost"):
        return []
    wrong, ran, now = [], box["sides"], {"versions": race["versions"], "torch": race["torch"]}
    if box["versions"] != now["versions"]:
        wrong.append("other releases")
    if list(ran) != box["order"][:len(ran)] or any(b["began_s"] < a["began_s"] + a["whole_s"] for a, b in zip([*ran.values()], [*ran.values()][1:])):
        wrong.append("the sides did not run in its order")
    for side, r in ran.items():
        plan = race["sides"][side]
        wrong += [f"{side}: another {what}" for what, got, want in (("release", r["version"], now["versions"][side]), ("seed", r["seed"], box["seed"]), ("length", r["examples"], plan["examples"]),
                                                                  ("time limit", r["limit_s"], plan["limit_s"])) if got != want]
        if r["settings"] != plan["settings"]:
            wrong.append(f"{side}: other settings")
        if r["stop"] is None:
            wrong += [f"{side}: another {what}" for what, off in (("build of torch", r["torch"] != now["torch"]), ("number of updates", not near(r["updates"], plan["updates"])),
                                                                 ("model on the server", not r["snapshots"] or not set(r["snapshots"]) <= set(plan["snapshots"]))) if off]
            rows = (r["facts"] or {}).get("rows")
            if rows and plan["rows"] and not near(rows, plan["rows"]):
                wrong.append(f"{side}: another number of rows")
    return wrong


def whole_box(race, box):
    """What is wrong with the box itself, so that nothing on it is read. None if nothing is."""
    if box.get("lost") or not box.get("done"):
        return "it was lost or did not finish"
    if (u := box["untrained"]) is None:
        return f"no score of the untrained model: {box.get('untrained_why')}"
    if u["digest"] != race["untrained"]["digest"] or abs(u["loss"] - race["untrained"]["loss"]) > SAME_LOSS:
        return "its untrained model is not the development boxes'"
    return None


def outcome(side, box, causes, target):
    """(what this run counts as, why). ``stop`` is where the box says it ended early; only its reader says whose fault that was."""
    run = box["sides"][side]
    if run["stop"] == "limit" and not run["cut_short"]:    # cut short: the box ran out before the side's own limit
        return "incomplete", "it reached the time limit"
    if run["stop"] or None in (run["loss"], run["right"]):
        kind, why = named(causes, box["id"], side, f"stopped at {run['stop']}" if run["stop"] else f"no score: {run.get('why')}")
        return ("void" if kind in VOID else "missed"), f"{kind}: {why}"
    if run["loss"] <= target and useful(run["right"], box["untrained"]["raw"], HELD):
        return "reached", None
    return "missed", "its adapter did not reach the level"


def counted(race, boxes, causes):
    """The box that counts for each order and seed: the first, or the second if the first is void. None where both are."""
    sides, slots = list(race["sides"]), {(tuple(b["order"]), b["seed"]): [] for b in race["boxes"]}
    for box in boxes:
        at = (tuple(box["order"]), box["seed"])
        require(at in slots, f"{box['id']}: the plan has no box with this order and seed")
        require(not (wrong := belongs(race, box)), f"{box['id']} is not of this race: {'; '.join(wrong)}")
        slots[at].append(box)
    marks = [b["mark"] for b in boxes if not b.get("lost")]
    require(len(set(marks)) == len(marks) and len({b["id"] for b in boxes}) == len(boxes), "one box's receipt was handed in twice")
    require(len(slots) == BOXES and all(slots.values()), f"no box for {[k for k, v in slots.items() if not v]}")
    kept, voids = [], []
    for slot in slots.values():
        require(len(slot) <= 2, "an order was run more than twice")
        for i, box in enumerate(slot):
            if broken := whole_box(race, box):
                kind, why = named(causes, box["id"], "box", broken)
                require(kind in VOID, f"{box['id']}: {broken}. That is no library's doing, so its cause is one of {', '.join(VOID)}")
                got = {"box": ("void", f"{kind}: {why}")}
            else:
                got = {s: outcome(s, box, causes, race["target"]) for s in sides}
            void = any(o == "void" for o, _ in got.values())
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
    require(race.get("race"), "race.json holds no race")
    sides, target = list(race["sides"]), race["target"]
    kept, voids = counted(race, boxes, causes)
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
            "runs": [{"box": k["box"]["id"], "void": v, "outcomes": k["outcomes"], "whole_s": {s: r["whole_s"] for s, r in k["box"].get("sides", {}).items()},
                      "rows": {s: (r["facts"] or {}).get("rows") for s, r in k["box"].get("sides", {}).items()}, "updates": {s: r["updates"] for s, r in k["box"].get("sides", {}).items()},
                      "packed": {s: (r["facts"] or {}).get("packed") for s, r in k["box"].get("sides", {}).items()}} for v, group in ((False, kept), (True, voids)) for k in group]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("decide", "read"))
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--causes", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    o = ap.parse_args(argv)
    docs = [json.loads(f.read_text(encoding="utf-8")) for f in o.files]
    causes = json.loads(o.causes.read_text(encoding="utf-8")) if o.causes else {}
    got = decide({d["side"]: d for d in docs}, causes) if o.what == "decide" else read(docs[0], docs[1:], causes)
    o.out.write_text(json.dumps(got, indent=1) + "\n", encoding="utf-8")
    print("\n".join(got["headline"]) if o.what == "read" else json.dumps({k: got[k] for k in ("race", "why")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
