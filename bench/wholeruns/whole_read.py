# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The two decisions of the whole runs, over the receipts of the boxes (bench/fullpass/WHOLERUNS-PREREG.md). Standard library only.

    python whole_read.py decide E4B.json UNSLOTH.json AXOLOTL.json --causes causes.json --out race.json     target, lengths, settings and time limits, from the development boxes
                                [--published PROOF.json]     whole_proof.py's word on the published packages, if those boxes ran the release's commits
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
SLOW_MHZ = 2700                                            # a card whose clock lay below this under load is named. Nothing hangs on it
BOXES, T, GAP = 6, 3.1634, 0.05                            # Student's t, 5 degrees of freedom, 98.75%: both answers together hold at 95%
NAMES = {"e4b": "e4b", "unsloth": "Unsloth", "axolotl": "Axolotl"}


# ---- causes -----------------------------------------------------------------------------------------------------------------
def named(causes, where, what, happened):
    """The cause that the reader named for it: (kind, why). ``VOID`` kinds are not the library's doing, ``MISS`` kinds are."""
    c = causes.get(where, {}).get(what)
    require(c and c.get("cause") in VOID + MISS and c.get("why"), f"{where}, {what}: {happened}, and nobody has named the cause")
    return c["cause"], c["why"]


def not_its_own(side, r):
    """Why a library's failure here says nothing about ``side``: it was our own time limit, or another side's program. None if it was the side's own."""
    return "our own time limit stopped it" if r.get("limit") else f"it was not {NAMES[side]}'s program but {NAMES.get(r.get('whose'), 'our kit')}'s" if r.get("whose") != side else None


def scored(run):
    """Whether a run has a score. A loss that is no number is none."""
    return None not in (run["loss"], run["right"]) and math.isfinite(run["loss"])


# ---- after the development boxes -------------------------------------------------------------------------------------------
def useful(right, untrained, n):
    return 100 * (right - untrained) >= POINTS * n


def missing(box):
    """Whatever a development box did not bring home: [(what, what happened, {"whose": the program that stopped, "limit": whether we stopped it})]."""
    if box.get("stopped") or not box.get("done"):
        stopped = box.get("stopped") or {"why": "it did not finish"}
        return [("box", stopped["why"], stopped)]
    out = [(r["name"], f"stopped at {r['stop']}", r) for r in box["trials"] + box["runs"] if r["stop"]]
    out += [(f"score {r['name']}", f"no score: {r.get('why') or r['loss']}", r) for r in box["runs"] if not r["stop"] and not scored(r)]
    out += [(f"rows {r['name']}", "no count of its rows", {"whose": "kit"}) for r in box["runs"] if not r["stop"] and not (r["facts"] or {}).get("rows")]
    out += [] if box["snapshots"] else [("models", "no record of which models it used", {"whose": "kit"})]
    return out + [("check", f"no answer from the gradient check: {g['why']}", {**g, "whose": "e4b"}) for g in box["gradients"].values() if g["answer"] is None]


def same_files(proof, published):
    """Whether the published packages, installed from the index, are file for file those of the commits that e4b's development box ran."""
    return bool(proof and published) and all(published.get(p, {}).get("from") == "the index" and all(published[p].get(k) == proof[p][k] for k in ("version", "commit", "files", "sha256")) for p in proof)


def decide(boxes, causes, published=None):
    """``boxes``: {side: what ``whole_box.py dev`` wrote}. Everything the race needs, or ``race`` None and why. ``pace_s`` is e4b's documented start on
    that box, so it says how fast the machine is. What is missing for a cause of ours, the machine's or the network's is measured again first, and so
    is what one of the other libraries or our own time limit stopped there."""
    require(set(boxes) == set(SIDES) and all(b["side"] == s for s, b in boxes.items()), "one development box for each side")
    found = {side: {} for side in boxes}
    for side, box in boxes.items():
        for what, happened, r in missing(box):
            kind, why = named(causes, side, what, happened)
            again = f"the cause is the {kind}" if kind in VOID else not_its_own(side, r)
            require(not again, f"{side}, {what}: {happened} ({why}). But {again}, so that box is run again before anything is decided")
            found[side][what] = {"cause": kind, "why": why, "happened": happened}
    there, left = {s: b for s, b in boxes.items() if "box" not in found[s]}, {s: f"its box stopped: {found[s]['box']['why']}" for s in boxes if "box" in found[s]}
    known = {"causes": {s: f for s, f in found.items() if f}, "not_raced": left}
    if "e4b" not in there or len(there) < 2:
        return {**known, "race": None, "why": "without e4b and one more side there is no race"}
    bases = [b["base"] for b in there.values()]
    for what in ("versions", "commits", "torch"):
        require(len({json.dumps(b.get(what), sort_keys=True) for b in there.values()}) == 1, f"the development boxes did not run the same {what}")
    if len({b["digest"] for b in bases}) > 1 or not all(abs(a["loss"] - b["loss"]) <= SAME_LOSS for a in bases for b in bases):
        return {**known, "race": None, "why": "the untrained model is not the same on the development boxes, so their losses are not compared"}
    start, slowest = statistics.fmean(b["loss"] for b in bases), max(b["pace_s"] for b in there.values())

    untrained = there["e4b"]["base"]["right"]              # answered on e4b's box alone. By now the model is the same on all, by its digest and its loss (WHOLERUNS-AMENDMENT-3.md)

    def passes(run, target):
        return scored(run) and run["loss"] <= target and useful(run["right"], untrained, DEV_ANSWERS)
    setters = {}
    for side in ("unsloth", "axolotl"):
        long = [r for r in there.get(side, {"runs": []})["runs"] if r["examples"] == EXAMPLES and scored(r)]
        best = min(long, key=lambda r: r["loss"], default=None)
        if best and best["loss"] < start and useful(best["right"], untrained, DEV_ANSWERS):
            setters[side] = best["loss"]
    if not setters:
        return {**known, "race": None, "why": "neither competitor's adapter gained five points, so nothing sets a target"}
    by = max(setters, key=setters.get)
    down = start - setters[by]
    target = {EXAMPLES: start - WAY * down, SHORT: start - SHORT_WAY * down}
    sides = {}
    for side, box in there.items():
        good = [r for r in box["runs"] if not r["stop"] and passes(r, target[r["examples"]])]
        if not good:
            left[side] = "no run of its own passed"
            continue
        run = min(good, key=lambda r: r["predicted_s"])
        sides[side] = {"settings": run["settings"], "examples": run["examples"], "updates": run["updates"], "rows": run["facts"]["rows"], "predicted_s": run["predicted_s"],
                       "limit_s": math.ceil(SLACK * run["predicted_s"] * slowest / box["pace_s"]), "snapshots": box["snapshots"]}
    needs = W.seconds(W.race_schedule(sides)) + sum(s["limit_s"] for s in sides.values())
    out = {**known, "versions": there["e4b"]["versions"], "commits": there["e4b"].get("commits"), "torch": there["e4b"]["torch"], "target": target[EXAMPLES], "set_by": by, "untrained": {"loss": start, "digest": bases[0]["digest"]},
           "sides": sides, "boxes": W.boxes(sides), "box_needs_s": needs}
    if "e4b" not in sides or len(sides) < 2:
        return {**out, "race": None, "why": "without e4b and one more side there is no race"}
    if far := [g["why"] for g in there["e4b"]["gradients"].values() if g["answer"] == "too far"]:
        return {**out, "race": None, "why": f"e4b's gradients lie beyond bars that nobody has calibrated for whole modules, and no bar has been fixed from these distances yet: {'; '.join(far)}"}
    if out["commits"] and not same_files(there["e4b"].get("proof"), published):
        return {**out, "race": None, "why": "e4b's development box ran the release's commits, and " + ("the published packages are other files. That box is void and is repeated" if published else "the published packages have not been held against them")}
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
            if rows and not near(rows, plan["rows"]):      # without a count the pair is not compared
                wrong.append(f"{side}: another number of rows")
    return wrong


def whole_box(race, box):
    """What is wrong with the box itself, so that nothing on it is read. None if nothing is."""
    if box.get("lost") or not box.get("done"):
        return "it was lost or did not finish"
    if (u := box["untrained"]) is None:
        return f"no score of the untrained model: {box.get('untrained_why')}"
    if u["digest"] != race["untrained"]["digest"] or not abs(u["loss"] - race["untrained"]["loss"]) <= SAME_LOSS:
        return "its untrained model is not the development boxes'"
    return None


def outcome(side, box, causes, target):
    """(what this run counts as, why). ``stop`` is where the box says it ended early; only its reader says whose fault that was."""
    run = box["sides"][side]
    if run["stop"] or not scored(run):
        kind, why = named(causes, box["id"], side, f"stopped at {run['stop']}" if run["stop"] else f"no score: {run.get('why') or run['loss']}")
        if kind in VOID or run["cut_short"] and run["stop"] == "limit":                                                    # cut short: the box ran out before the side's own limit
            return "void", f"{kind}: {why}"
        if run["stop"] == "limit":                         # it hung by itself, or it was slow
            return "incomplete", f"it reached the time limit: {why}"
        other = not_its_own(side, run)
        return ("void", f"{kind}: {why}. But {other}") if other else ("missed", f"{kind}: {why}")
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
    uncounted = [s for s in both if any(not (k["box"]["sides"][s]["facts"] or {}).get("rows") for k in kept)]              # nobody can say then that it was the planned work
    out = {"other": other, "reached": reached, "boxes": len(kept), "faster": None, "times": None, "rows_not_known": uncounted}
    if min(reached.values()) < BOXES or uncounted:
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
    if p["verdict"] == "not compared" and min(p["reached"].values()) == BOXES:
        return f"{e} and {o} reached the level in all {BOXES} runs, but the rows that {' and '.join(NAMES[s] for s in p['rows_not_known'])} trained on are not known for each, so their times are not compared"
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


def answers(box):
    """For the untrained model on both prompts and for each adapter: [answers that are calls at all, right ones among them]."""
    u = box.get("untrained") or {}
    return {**{f"untrained, {form}": [u.get(f"{form}_parsed"), u.get(form)] for form in ("raw", "chat")}, **{s: [r.get("parsed"), r["right"]] for s, r in box.get("sides", {}).items()}}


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
    busy = {k["box"]["id"]: {s: (r.get("card") or {}).get("busy") for s, r in k["box"].get("sides", {}).items()} for k in kept + voids}
    clocks = {k["box"]["id"]: {s: r["card"]["mhz"] for s, r in k["box"].get("sides", {}).items() if r.get("card") and r["card"]["mhz"]} for k in kept + voids}
    return {"headline": lines, "slow_cards": {b: c for b, c in clocks.items() if c and min(c.values()) < SLOW_MHZ}, "pairs": pairs, "form_share": shares, "share_before_first_update": before,
            "may_say_trains_faster": all(statistics.fmean(v) <= 0.5 for v in before.values() if v),
            "runs": [{"box": k["box"]["id"], "void": v, "outcomes": k["outcomes"], "whole_s": {s: r["whole_s"] for s, r in k["box"].get("sides", {}).items()},
                      "rows": {s: (r["facts"] or {}).get("rows") for s, r in k["box"].get("sides", {}).items()}, "updates": {s: r["updates"] for s, r in k["box"].get("sides", {}).items()},
                      "packed": {s: (r["facts"] or {}).get("packed") for s, r in k["box"].get("sides", {}).items()}, "mhz": clocks[k["box"]["id"]], "busy_threads": busy[k["box"]["id"]], "answers": answers(k["box"])} for v, group in ((False, kept), (True, voids)) for k in group]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("decide", "read"))
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--causes", type=Path)
    ap.add_argument("--published", type=Path, help="with decide")
    ap.add_argument("--out", type=Path, required=True)
    o = ap.parse_args(argv)
    docs = [json.loads(f.read_text(encoding="utf-8")) for f in o.files]
    causes = json.loads(o.causes.read_text(encoding="utf-8")) if o.causes else {}
    published = json.loads(o.published.read_text(encoding="utf-8")) if o.published else None
    got = decide({d["side"]: d for d in docs}, causes, published) if o.what == "decide" else read(docs[0], docs[1:], causes)
    o.out.write_text(json.dumps(got, indent=1) + "\n", encoding="utf-8")
    print("\n".join(got["headline"]) if o.what == "read" else json.dumps({k: got[k] for k in ("race", "why")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
