#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBS: what lane KBR's registered test read on a first and on a second machine, side by side (KBS-PREREG.md). It runs at home, on two folders of receipts.
Standard library only.

    kbs_beside.py FIRST SECOND    the two draws/ folders; writes kbs_beside.json into the second one, with what may be said on the last line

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
ONE = "MET ON THE FIRST MACHINE AND NOT ON THE SECOND, SO IT IS SAID OF THE FIRST ALONE"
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


def box(red, doc):
    """One machine's numbers, whatever its verdict."""
    draws = doc.get("draws") or {}
    f, d = ([draws[t]["ms_a_step"] for t in red.DRAWS[a] if t in draws] for a in ("F", "D"))
    return {"verdict": doc["verdict"], "host": doc["host"], "F_ms": f, "D_ms": d, "F_over_D": doc.get("F_over_D"), "held_out_F_minus_D": doc.get("held_out_F_minus_D"),
            "peak_bytes": max((n for t in red.DRAWS["F"] if t in draws for n in draws[t]["peaks_allocated_bytes"].values() if n is not None), default=None)}


def beside(first, second):
    red = scorer()
    (one, a), (two, b) = scored(red, first), scored(red, second)
    if a["verdict"] != red.MET:
        raise Refused(f"the first machine's verdict is {a['verdict']}: this lane is only for a requirement that was met there")
    doc = {"rules": "KBS-PREREG.md", "first": box(red, a), "second": box(red, b)}
    # a box whose draws say nothing has no number that may stand beside the first one's
    nothing = b["verdict"].startswith("VOID")
    if two and cards(one) & cards(two):
        raise Refused("both boxes had the same card")
    x, y = doc["first"]["F_ms"], doc["second"]["F_ms"]
    if len(x) == len(y) == 2 and not nothing:
        mean = [sum(v) / 2 for v in (x, y)]
        doc["spread_of_F"] = {"lowest_ms": min(x + y), "highest_ms": max(x + y), "between_the_two_draws_ms": [abs(v[0] - v[1]) for v in (x, y)], "second_mean_minus_first_ms": mean[1] - mean[0],
                              "draws_under_the_bar": sum(v < red.BAR_MS for v in x + y)}
    doc["says"] = BOTH if b["verdict"] == red.MET else f"{SILENT}: {b['verdict']}" if nothing or b["verdict"].startswith(red.INCOMPLETE) else f"{ONE}: {b['verdict']}"
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    a = p.parse_args()
    try:
        doc = beside(a.first, a.second)
    except Refused as e:
        print(f"REFUSED: {e}")
        return 1
    (a.second / "kbs_beside.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(doc, indent=1))
    print(doc["says"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
