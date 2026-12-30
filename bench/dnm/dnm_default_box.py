#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 12, on the box: dnm_box.py's floors, install, proof and model, and then e4b's own trainer once for every seed and setting (dnm_default_reduce.own.RUNS), each in a
process of its own.

    python3 dnm_default_box.py --work FOLDER [--hours H]

Exit codes as in dnm_box.py. Standard library only."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_box as K  # noqa: E402
import dnm_loop_box as L  # noqa: E402
import dnm_pad_box as P  # noqa: E402
from dnm_default_reduce import own as red  # noqa: E402

COMMITS, NEEDS_S = HERE / "dnm_sort_commits.json", 3900
INSTALL_S = 900                                            # as in DNM-AMENDMENT-11.md
MOST_S, LEAST_S = 780, 400                                 # seconds a run may take, and with fewer than which none is begun
door = P.door


def run(box):
    return L.run(box, red, "dnm_default_card.py", "dnm_default_reading", MOST_S, LEAST_S)


if __name__ == "__main__":
    K.W.LIMIT_S["install e4b"] = INSTALL_S
    sys.exit(K.main(lane=sys.modules[__name__]))
