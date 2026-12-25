#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBS's kit is lane KBR's, byte for byte, but for three lines of its scorer: the two commits that a box installs, and the plan that it is held to
(KBS-PREREG.md). bench/kbs/kbr_reduce.py is that scorer. The second side's differs from it in one line more, the bounds of the host's core
(KBS-PREREG-AMENDMENT-2.md): bench/kbs2/kbr_reduce.py. Standard library only.

    kbs_kit.py show                the lines that differ
    kbs_kit.py stage REPO [2]      the files that go to the box beside the driver's own, as bench/kbr/kbr_box.py lists them, with this lane's scorer and plan.
                                   With 2, those of the second side"""
import hashlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent / "kbr"
#: the kit that ran on the first machine, as it was registered
FILES = {"KBR-PREREG.md": "9bb472015ce36207956901edf27311f4c51f09e0980fd7382b073f4537b96c68",
         "kbr_run.sh": "68929bbc12f398d3960bb339403e7f984393a0d359c0677bd893fd4b17a61ece",
         "kbr_box.py": "460b7be1f61ce5c2f6e9e75e400d063a72f2d49e73a6a6cca548209193f84e18",
         "kbr_hook.py": "3b920a253feb0afb48e7100ad41230adb8880be28cad996458e1713ae7119420",
         "kbr_reduce.py": "9c3fd3afdf2563ec76aed43613d02b2959e6fd24bcb3c40f4d8c7486539a3590",
         "kbr_pair.py": "454b5fb4df7bb5a36720d08259a25a4cbd7ab1adf57a69f96a9f0792166aca6e"}
#: all that is another in this lane's scorer: (lane KBR's line, this lane's)
LINES = (('E4B_SHA = "3ba15753aa3de66d4c125ade9af604bd2593d1ec"', 'E4B_SHA = "1d54d01557ac6562855a9404d1152dd0af84a9d8"'),
         ('GNF4_SHA = "7615b745a61ef9e61d4bf51911838fb9a124ae7b"', 'GNF4_SHA = "00b10cb020adf9c0d37888bf418616b7cbe6063e"'),
         ('PLAN = "KBR-PREREG.md"', 'PLAN = "KBS-PREREG.md"'))
SCORER, PLAN = HERE / "kbr_reduce.py", HERE / "KBS-PREREG.md"
#: amendment 2, for the second side alone: (the first side's line, the second's), and the scorer that has it
LINE_2 = ("MOPS = (15.0, 19.0)                                   # one core's speed, from the one reading at the door: a slow host, on purpose",
          'MOPS = (15.0, float("inf"))                           # one core\'s speed, from the one reading at the door. The second side takes a faster host too: KBS-PREREG-AMENDMENT-2.md')
SCORER_2 = HERE.parent / "kbs2" / "kbr_reduce.py"             # a folder like the others: a scorer finds the other lanes' beside its own


class Refused(Exception):
    """This is not the kit, or these two folders cannot be set side by side."""


def held():
    """Refuse a kit that is not lane KBR's with the three lines, and the second side's one more, and nothing else, changed."""
    for name, want in FILES.items():
        got = hashlib.sha256((KIT / name).read_bytes()).hexdigest()
        if got != want:
            raise Refused(f"bench/kbr/{name} is {got[:16]}, not the registered {want[:16]}")
    lines = (KIT / "kbr_reduce.py").read_text(encoding="utf-8").split("\n")
    for changed, scorer, says in ((LINES, SCORER, "bench/kbs/kbr_reduce.py is not lane KBR's scorer with the three lines changed"),
                                  ((LINE_2,), SCORER_2, "bench/kbs2/kbr_reduce.py is not the first side's scorer with the one line changed")):
        for theirs, ours in changed:
            if lines.count(theirs) != 1:
                raise Refused(f"lane KBR's scorer has the line {theirs!r} {lines.count(theirs)} times")
            lines[lines.index(theirs)] = ours
        if scorer.read_bytes() != "\n".join(lines).encode("utf-8"):
            raise Refused(says)


def load(name, path, first=()):
    """The file at ``path`` as a module. ``first``: folders where its imports are looked for before all others."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path[:0] = map(str, first)
    try:
        spec.loader.exec_module(mod)
    finally:
        del sys.path[:len(first)]
    return mod


def stage(repo, side="1"):
    """Lane KBR's own list, each file held to its pinned bytes, with this lane's scorer, that of the side, and plan in the place of lane KBR's."""
    held()
    scorer = {"1": SCORER, "2": SCORER_2}[side]
    box = load("kbr_box", KIT / "kbr_box.py", first=(scorer.parent, KIT))   # it finds this side's scorer first
    if Path(box.red.__file__).resolve() != scorer:
        raise Refused(f"the box's helper took {box.red.__file__} for its scorer")
    box.decided()
    ours = {f"bench/kbr/{f.name}": Path(repo) / "bench" / f.relative_to(HERE.parent) for f in (scorer, PLAN)}
    if [p.resolve() for p in ours.values()] != [scorer, PLAN]:
        raise Refused(f"{repo} is not the repository that this file belongs to")
    if not ours.keys() <= box.FILES.keys():
        raise Refused(f"the box's list lacks {sorted(ours.keys() - box.FILES.keys())}")
    paths = {f: ours.get(f, Path(repo) / f) for f in box.FILES}
    box.kml.staged(paths)
    return [str(p) for f, p in paths.items() if f not in box.kml.BY_THE_DRIVER]


def main(argv):
    try:
        if argv[:1] == ["stage"] and (len(argv) == 2 or argv[2:] == ["2"]):
            print(" ".join(stage(*argv[1:])))
        elif argv == ["show"]:
            held()
            print("\n".join(f"- {a}\n+ {b}" for a, b in LINES) + "\nthe second side alone:\n- {}\n+ {}".format(*LINE_2))
        else:
            print(__doc__)
            return 2
    except Exception as e:                                     # the box's helper has a refusal of its own
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
