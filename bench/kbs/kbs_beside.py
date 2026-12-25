#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBS: what lane KBR's test read for the tested commits on a first machine and for the release's code on two others, side by side (KBS-PREREG.md). It
runs at home, on folders of receipts. Standard library only. The second side may stand on a host with a faster core (KBS-PREREG-AMENDMENT-2.md).

    kbs_beside.py host BOX              before any comparison: is this host of the class, at its start and at its door? Writes kbs_host.json beside draws/
    kbs_beside.py both FIRST BOX        the first machine and one box of the release's code; writes kbs_beside.json beside that box's draws/
    kbs_beside.py three FIRST ONE TWO   the same for both boxes, and what the two together say of the release; writes kbs_three.json beside TWO's draws/

FIRST, ONE and TWO are the runs' folders in the receipt store. What may be said is on the last line.

Nothing new is judged here. Each box is scored again by the scorer that it held, against the plan that it held, and that must be the verdict that the box wrote."""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbs_kit  # noqa: E402

Refused = kbs_kit.Refused
MET = "MET BY THE TESTED COMMITS ON THE FIRST MACHINE"
BOTH = f"{MET}, AND BY THE RELEASE'S CODE ON ANOTHER"
OTHER = f"{MET}, AND BY THE RELEASE'S CODE ON ANOTHER, WHICH IS NOT OF THE NAMED CLASS"
ONE = f"{MET}. THE RELEASE'S CODE MISSED IT ON ANOTHER"
SILENT = f"{MET}. OF THE RELEASE'S CODE NOTHING IS SAID"
CLEARED = "THE RELEASE'S CODE MET THE REQUIREMENT ON BOTH OF ITS MACHINES"
FASTER = "THE RELEASE'S CODE MET THE REQUIREMENT ON TWO MACHINES, ONE OF THE CLASS AND ONE WITH A FASTER PROCESSOR"
HELD = "THE RELEASE'S CODE MISSED THE REQUIREMENT, AND THE RELEASE IS HELD"
OPEN = "THE RELEASE IS NOT CLEARED: ITS CODE HAS NOT MET THE REQUIREMENT ON TWO MACHINES OF THE CLASS"
RUNS, SIDES = ("kbr-5090-", "kbs-5090-"), ("kbs-5090-1", "kbs-5090-2")
CLASS = (15.0, 19.0)                                         # Mops of one core, for every box, whatever its own door lets in
PYTHON = 311                                                 # the class was read under this version, and another one runs the loop at another speed


def scorers():
    """((the first machine's scorer, its plan's digest), (the first side's, its own plan's), (the second side's, the same plan's)). They differ in the lines of kbs_kit alone."""
    kbs_kit.held()
    plan = hashlib.sha256(kbs_kit.PLAN.read_bytes()).hexdigest()
    return ((kbs_kit.load("kbs_first_scorer", kbs_kit.KIT / "kbr_reduce.py"), kbs_kit.FILES["KBR-PREREG.md"]), (kbs_kit.load("kbs_second_scorer", kbs_kit.SCORER), plan),
            (kbs_kit.load("kbs_third_scorer", kbs_kit.SCORER_2), plan))


def scored(red, plan, folder):
    """(the receipts of every draw, first tries included, and the verdict), when the scorer gives here what the box wrote."""
    found, firsts = red.receipts(folder), red.receipts(folder, ".first")
    doc = red.verdict(found, red.gradients(folder), red.kml._read(folder / "box.json"), plan, firsts, red.started(folder, "draws"))
    if json.loads(json.dumps(doc)) != red.kml._read(folder / "kbr_verdict.json"):
        raise Refused(f"{folder}: the verdict on file is not what the scorer reads in the receipts")
    return [*found.values(), *firsts.values()], doc


def cards(receipts):
    """The cards by their own ids. A draw without one cannot show that it is another card."""
    ids = {((r.get("env") or {}).get("host") or {}).get("uuid") for r in receipts}
    if not ids or not all(isinstance(x, str) and x for x in ids):
        raise Refused("a draw does not name its card")
    if len(ids) > 1:
        raise Refused(f"the draws of one box name {len(ids)} cards")
    return ids


def read(path):
    try:
        x = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        x = None
    return x if isinstance(x, dict) else {}


def host(run):
    """What one core read when the box came up, and what the door read about a minute later: of the class if both are. The first side's door asks for that itself,
    the second side's no longer does. Opens those two files and no draw."""
    out = {"run": run.resolve().name}
    for name, file, key in (("core_at_the_start_mops", "host_facts.json", "cpu_loop_mops"), ("core_at_the_door_mops", "tc1/draws/box.json", "single_thread_mops")):
        out[name] = read(run / file).get(key)
        if type(out[name]) not in (int, float) or not math.isfinite(out[name]) or not out[name] > 0:
            raise Refused(f"{run.name}: no {key} in {file}")
    if read(run / "host_facts.json").get("cpu_loop_python") != PYTHON:
        raise Refused(f"{run.name}: its core was read at the start under Python {read(run / 'host_facts.json').get('cpu_loop_python')}, not {PYTHON}")
    return {**out, "of_the_class": all(CLASS[0] <= out[k] <= CLASS[1] for k in ("core_at_the_start_mops", "core_at_the_door_mops"))}


def faster(where):
    """Outside the class, and only because the core is faster."""
    return not where["of_the_class"] and min(where["core_at_the_start_mops"], where["core_at_the_door_mops"]) >= CLASS[0]


def machine(run, prefix):
    """The rented machine's own id, from a run whose name and record agree. It is printed for whoever checks, and stays out of the file."""
    r = read(run / "receipt.json")
    if not run.resolve().name.startswith(prefix) or r.get("experiment_id") != run.resolve().name:
        raise Refused(f"{run.name} is not a finished run of {prefix}: its record says {r.get('experiment_id')}")
    if not (r.get("environment") or {}).get("vast_machine_id"):
        raise Refused(f"{run.name} does not name its machine")
    return str(r["environment"]["vast_machine_id"])


def box(red, doc, where):
    """One machine's numbers, whatever its verdict."""
    draws = doc.get("draws") or {}
    f, d = ([draws[t]["ms_a_step"] for t in red.DRAWS[a] if t in draws] for a in ("F", "D"))
    return {"verdict": doc["verdict"], "commits": {p: doc["packages"][p] for p in ("experts4bit-qlora", "grouped-nf4-gemm")}, "host": doc["host"], **where, "F_ms": f, "D_ms": d,
            "F_over_D": doc.get("F_over_D"), "held_out_F_minus_D": doc.get("held_out_F_minus_D"),
            "gradient_digests": sorted({x for g in (doc.get("gradients") or {}).values() for x in (g.get("gradients_sha256") or {}).values() if x}),
            "peak_bytes": max((n for t in red.DRAWS["F"] if t in draws for n in draws[t]["peaks_allocated_bytes"].values() if n is not None), default=None)}


def missed(red, doc):
    """What a box has shown against the requirement, whatever else it did not get to read. The scorer keeps every finding in ``established``; the two that end a run
    before its first draw stand in the verdict alone."""
    said = doc.get("established") or [doc["verdict"]]
    return [x for x in said if x.startswith((red.MEMORY, red.SPEED, red.QUALITY, red.DIFFER, red.NO_ROOM))]


def beside(first, second):
    """(what the two boxes read and what may be said, their machines' ids, the second's card)"""
    (red, plan), *sides = scorers()
    ours, own_plan = sides[second.resolve().name.startswith(SIDES[1])]                               # the scorer that this side's box held
    ids = [machine(run, prefix) for run, prefix in zip((first, second), RUNS)]
    if ids[0] == ids[1]:
        raise Refused("both runs were on the same machine")
    where = [host(run) for run in (first, second)]
    if not where[0]["of_the_class"]:
        raise Refused(f"the first machine's core read {where[0]['core_at_the_start_mops']} Mops at the start and {where[0]['core_at_the_door_mops']} at the door: it is not of the class itself")
    if read(second / "tc1/kbs_host.json") != where[1]:
        raise Refused("the second host's reading is not written down yet: run `kbs_beside.py host` first")
    (one, a), (two, b) = scored(red, plan, first / "tc1/draws"), scored(ours, own_plan, second / "tc1/draws")
    if a["verdict"] != red.MET:
        raise Refused(f"the first machine's verdict is {a['verdict']}: this lane is only for a requirement that was met there")
    doc = {"rules": "KBS-PREREG.md", "first": box(red, a, where[0]), "second": box(ours, b, where[1])}
    card = cards(two) if two else set()
    if card & cards(one):
        raise Refused("both boxes had the same card")
    x, y = doc["first"]["gradient_digests"], doc["second"]["gradient_digests"]
    doc["one_gradient_digest_on_both"] = x == y and len(x) == 1                                       # a prediction of the plan, and no part of the requirement
    doc["another_card"] = "shown by the cards' own ids" if two else "NOT SHOWN: the second box left no draw that names its card"
    x, y = doc["first"]["F_ms"], doc["second"]["F_ms"]
    if len(x) == len(y) == 2:                                  # the scorer lists no draw that says nothing, and none at all of a void box
        mean = [sum(v) / 2 for v in (x, y)]
        doc["spread_of_F"] = {"lowest_ms": min(x + y), "highest_ms": max(x + y), "between_the_two_draws_ms": [abs(v[0] - v[1]) for v in (x, y)], "second_mean_minus_first_ms": mean[1] - mean[0],
                              "draws_under_the_bar": sum(v < red.BAR_MS for v in x + y)}
    outside = "" if where[1]["of_the_class"] else f" (a host outside the named class: one core read {where[1]['core_at_the_start_mops']} Mops at the start and {where[1]['core_at_the_door_mops']} at the door)"
    if b["verdict"] == ours.MET:
        doc["says"] = (OTHER if outside else BOTH) + outside
    else:
        doc["says"] = f"{ONE if missed(ours, b) else SILENT}{outside}: {b['verdict']}"
    return doc, ids, card


def three(first, one, two):
    """Both boxes of the release's code. Each is judged alone. A miss outlasts whatever the other box says, and nothing is averaged. The second one's host may be
    faster than the class, never slower, and then the last line says so. What the plan alone would say stands beside it."""
    for run, side in zip((one, two), SIDES):
        if not re.fullmatch(side + r"(-r\d+)?", run.resolve().name):
            raise Refused(f"{run.name} is not a run of {side}")
    (a, ids, card), (b, others, other_card) = beside(first, one), beside(first, two)
    if ids[1] == others[1]:
        raise Refused("both boxes of the release's code were on the same machine")
    if card & other_card:
        raise Refused("both boxes of the release's code had the same card")
    said = [a["says"], b["says"]]
    fast = said[0] == BOTH and said[1].startswith(OTHER) and faster(b["second"])
    plan = HELD if any(x.startswith(ONE) for x in said) else CLEARED if said == [BOTH, BOTH] else OPEN
    return {"rules": "KBS-PREREG.md, KBS-PREREG-AMENDMENT-2.md", "one": a, "two": b, "by_the_plan_alone": plan, "says": FASTER if fast else plan}, [*ids, others[1]]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=("host", "both", "three"))
    p.add_argument("runs", type=Path, nargs="+")
    a = p.parse_args()
    if len(a.runs) != {"host": 1, "both": 2, "three": 3}[a.what]:
        p.error("host takes one box's folder, both the first machine's and a box's, three the first machine's and both boxes'")
    try:
        if a.what == "host":
            kbs_kit.held()
            doc = host(a.runs[0])
            last = f"OF THE CLASS AT ITS START AND AT ITS DOOR: {'YES' if doc['of_the_class'] else 'NO, ITS CORE IS FASTER' if faster(doc) else 'NO'}"
        else:
            doc, ids = beside(*a.runs)[:2] if a.what == "both" else three(*a.runs)
            print(f"machines (not for publication): {', '.join(ids)}")
            last = doc["says"]
    except Refused as e:
        print(f"REFUSED: {e}")
        return 1
    (a.runs[-1] / "tc1" / {"host": "kbs_host.json", "both": "kbs_beside.json", "three": "kbs_three.json"}[a.what]).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(doc, indent=1))
    print(last)
    return 0


if __name__ == "__main__":
    sys.exit(main())
