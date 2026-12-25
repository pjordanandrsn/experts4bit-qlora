#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBS: what lane KBR's registered test read on a first and on a second machine, side by side (KBS-PREREG.md). It runs at home, on two folders of receipts.
Standard library only.

    kbs_beside.py host SECOND           before the comparison: is the second host of the class by its start reading? Writes kbs_host.json beside draws/
    kbs_beside.py both FIRST SECOND     both machines; writes kbs_beside.json beside the second's draws/, with what may be said on the last line

FIRST and SECOND are the runs' folders in the receipt store.

Nothing new is judged here. Each box is scored again by lane KBR's own scorer against lane KBR's own plan, and that must be the verdict that the box wrote."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent / "kbr"
#: the kit that ran on the first machine, as it was registered. The second box runs these bytes, and they score both
FILES = {"KBR-PREREG.md": "9bb472015ce36207956901edf27311f4c51f09e0980fd7382b073f4537b96c68",
         "kbr_run.sh": "68929bbc12f398d3960bb339403e7f984393a0d359c0677bd893fd4b17a61ece",
         "kbr_box.py": "460b7be1f61ce5c2f6e9e75e400d063a72f2d49e73a6a6cca548209193f84e18",
         "kbr_hook.py": "3b920a253feb0afb48e7100ad41230adb8880be28cad996458e1713ae7119420",
         "kbr_reduce.py": "9c3fd3afdf2563ec76aed43613d02b2959e6fd24bcb3c40f4d8c7486539a3590",
         "kbr_pair.py": "454b5fb4df7bb5a36720d08259a25a4cbd7ab1adf57a69f96a9f0792166aca6e"}
BOTH = "THE REGISTERED REQUIREMENT IS MET ON TWO MACHINES OF THE NAMED CLASS"
OTHER = "MET ON THE FIRST MACHINE; THE SECOND MET IT TOO AND IS NOT OF THE NAMED CLASS"
ONE = "MET ON THE FIRST MACHINE AND NOT ON THE SECOND, SO IT IS SAID OF THE FIRST ALONE"
RUNS = ("kbr-5090-", "kbs-5090-")
PYTHON = 311                                                 # the class was read under this version, and another one runs the loop at another speed
SILENT = "MET ON THE FIRST MACHINE; THE SECOND SAYS NOTHING"


class Refused(Exception):
    """These two folders cannot be set side by side."""


def scorer():
    for name, want in FILES.items():
        got = hashlib.sha256((KIT / name).read_bytes()).hexdigest()
        if got != want:
            raise Refused(f"bench/kbr/{name} is {got[:16]}, not the registered {want[:16]}")
    spec = importlib.util.spec_from_file_location("kbs_kbr_reduce", KIT / "kbr_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scored(red, folder):
    """(the receipts of every draw, first tries included, and the verdict), when the scorer gives here what the box wrote."""
    found, firsts = red.receipts(folder), red.receipts(folder, ".first")
    doc = red.verdict(found, red.gradients(folder), red.kml._read(folder / "box.json"), FILES["KBR-PREREG.md"], firsts, red.started(folder, "draws"))
    if json.loads(json.dumps(doc)) != red.kml._read(folder / "kbr_verdict.json"):
        raise Refused(f"{folder}: the verdict on file is not what the scorer reads in the receipts")
    return [*found.values(), *firsts.values()], doc


def cards(receipts):
    """The cards by their own ids. A draw without one cannot show that it is another card."""
    ids = {((r.get("env") or {}).get("host") or {}).get("uuid") for r in receipts}
    if not ids or not all(isinstance(x, str) and x for x in ids):
        raise Refused("a draw does not name its card")
    return ids


def read(path):
    try:
        x = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        x = None
    return x if isinstance(x, dict) else {}


def host(red, run):
    """What one core read when the box came up, and what the door read about a minute later. Opens those two files and no draw."""
    out = {"run": run.resolve().name}
    for name, file, key in (("core_at_the_start_mops", "host_facts.json", "cpu_loop_mops"), ("core_at_the_door_mops", "tc1/draws/box.json", "single_thread_mops")):
        out[name] = read(run / file).get(key)
        if type(out[name]) not in (int, float) or not out[name] > 0:
            raise Refused(f"{run.name}: no {key} in {file}")
    if read(run / "host_facts.json").get("cpu_loop_python") != PYTHON:
        raise Refused(f"{run.name}: its core was read at the start under Python {read(run / 'host_facts.json').get('cpu_loop_python')}, not {PYTHON}")
    low, high = red.MOPS
    return {**out, "of_the_class": low <= out["core_at_the_start_mops"] <= high}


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
    return {"verdict": doc["verdict"], "host": doc["host"], **where, "F_ms": f, "D_ms": d, "F_over_D": doc.get("F_over_D"), "held_out_F_minus_D": doc.get("held_out_F_minus_D"),
            "peak_bytes": max((n for t in red.DRAWS["F"] if t in draws for n in draws[t]["peaks_allocated_bytes"].values() if n is not None), default=None)}


def missed(red, doc):
    """What a box has shown against the requirement, whatever else it did not get to read. The scorer keeps every finding in ``established``; the two that end a run
    before its first draw stand in the verdict alone."""
    said = doc.get("established") or [doc["verdict"]]
    return [x for x in said if x.startswith((red.MEMORY, red.SPEED, red.QUALITY, red.DIFFER, red.NO_ROOM))]


def beside(first, second):
    red = scorer()
    ids = [machine(run, prefix) for run, prefix in zip((first, second), RUNS)]
    if ids[0] == ids[1]:
        raise Refused("both runs were on the same machine")
    where = [host(red, run) for run in (first, second)]
    if not where[0]["of_the_class"]:
        raise Refused(f"the first machine's core read {where[0]['core_at_the_start_mops']} Mops at the start: it is not of the class itself")
    if read(second / "tc1/kbs_host.json") != where[1]:
        raise Refused("the second host's reading is not written down yet: run `kbs_beside.py host` first")
    (one, a), (two, b) = scored(red, first / "tc1/draws"), scored(red, second / "tc1/draws")
    if a["verdict"] != red.MET:
        raise Refused(f"the first machine's verdict is {a['verdict']}: this lane is only for a requirement that was met there")
    doc = {"rules": "KBS-PREREG.md", "first": box(red, a, where[0]), "second": box(red, b, where[1])}
    if two and cards(one) & cards(two):
        raise Refused("both boxes had the same card")
    doc["another_card"] = "shown by the cards' own ids" if two else "NOT SHOWN: the second box left no draw that names its card"
    x, y = doc["first"]["F_ms"], doc["second"]["F_ms"]
    if len(x) == len(y) == 2:                                  # the scorer lists no draw that says nothing, and none at all of a void box
        mean = [sum(v) / 2 for v in (x, y)]
        doc["spread_of_F"] = {"lowest_ms": min(x + y), "highest_ms": max(x + y), "between_the_two_draws_ms": [abs(v[0] - v[1]) for v in (x, y)], "second_mean_minus_first_ms": mean[1] - mean[0],
                              "draws_under_the_bar": sum(v < red.BAR_MS for v in x + y)}
    outside = "" if where[1]["of_the_class"] else f" (a host outside the named class: one core read {where[1]['core_at_the_start_mops']} Mops at the start)"
    if b["verdict"] == red.MET:
        doc["says"] = (OTHER if outside else BOTH) + outside
    else:
        doc["says"] = f"{ONE if missed(red, b) else SILENT}{outside}: {b['verdict']}"
    return doc, ids


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=("host", "both"))
    p.add_argument("runs", type=Path, nargs="+")
    a = p.parse_args()
    if len(a.runs) != (1 if a.what == "host" else 2):
        p.error("host takes the second run's folder, both takes the first's and the second's")
    try:
        if a.what == "host":
            doc = host(scorer(), a.runs[0])
            last = f"OF THE CLASS BY ITS START READING: {'YES' if doc['of_the_class'] else 'NO'}"
        else:
            doc, ids = beside(*a.runs)
            print(f"machines (not for publication): {ids[0]} and {ids[1]}")
            last = doc["says"]
    except Refused as e:
        print(f"REFUSED: {e}")
        return 1
    (a.runs[-1] / "tc1" / f"kbs_{'host' if a.what == 'host' else 'beside'}.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(doc, indent=1))
    print(last)
    return 0


if __name__ == "__main__":
    sys.exit(main())
