#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBS once more, on the commits that go out (../kbs/KBS-PREREG-AMENDMENT-3.md): its own kit and its own comparison, with two other commits, another plan and two other runs' names.
Nothing else is set here, and no file of bench/kbr, bench/kbs or bench/kbs2 is changed for it. Standard library only.

    kbs3.py show                          the lines that differ from lane KBR's scorer
    kbs3.py stage REPO [2]                the files for the box, as kbs_kit.py lists them. With 2, those of the side that may have a faster processor
    kbs3.py host BOX                      as kbs_beside.py: is this host of the class?
    kbs3.py both FIRST BOX                as kbs_beside.py: the first machine and one box
    kbs3.py three FIRST ONE TWO           as kbs_beside.py: both boxes, and what they say of the release"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KBS = HERE.parent / "kbs"
#: all that is another in the repeat's scorer: (lane KBR's line, the repeat's)
LINES = (('E4B_SHA = "3ba15753aa3de66d4c125ade9af604bd2593d1ec"', 'E4B_SHA = "4807f8a0ffe91fa7a31bb947a343d8cd24fd31ba"'),
         ('GNF4_SHA = "7615b745a61ef9e61d4bf51911838fb9a124ae7b"', 'GNF4_SHA = "4dd4f227dfc5bc9b40640e9f775ada5f00037fc6"'),
         ('PLAN = "KBR-PREREG.md"', 'PLAN = "KBS-PREREG-AMENDMENT-3.md"'))
SIDES = ("kbs-5090-3", "kbs-5090-4")                          # of the class; of the class or with a faster processor
RULES = "KBS-PREREG.md, KBS-PREREG-AMENDMENT-2.md, KBS-PREREG-AMENDMENT-3.md"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def repeat():
    """(the kit, the comparison): modules of their own, so that lane KBS's stay as they are in a process that has both."""
    pins, before = _load("kbs_kit_of_the_repeat", KBS / "kbs_kit.py"), sys.modules.get("kbs_kit")
    pins.LINES, pins.PLAN = LINES, KBS / LINES[2][1].split('"')[1]
    pins.SCORER, pins.SCORER_2 = HERE / "kbr_reduce.py", HERE.parent / "kbs4" / "kbr_reduce.py"
    sys.modules["kbs_kit"] = pins
    try:
        beside = _load("kbs_beside_of_the_repeat", KBS / "kbs_beside.py")
    finally:
        del sys.modules["kbs_kit"]
        if before is not None:
            sys.modules["kbs_kit"] = before
    beside.SIDES = SIDES
    two, three = beside.beside, beside.three

    def both(first, second):
        doc, *more = two(first, second)
        return ({**doc, "rules": RULES}, *more)

    def all_three(*runs):
        doc, *more = three(*runs)
        return ({**doc, "rules": RULES}, *more)
    beside.beside, beside.three = both, all_three
    return pins, beside


def main(argv):
    pins, beside = repeat()
    if argv[:1] and argv[0] in ("host", "both", "three"):
        return beside.main()
    if argv[:1] and argv[0] in ("show", "stage"):
        return pins.main(argv)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
