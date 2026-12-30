#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 13, on the box: dnm_box.py's floors, install, proof and model, and then dnm_keep_card.py's processes.

    python3 dnm_keep_box.py --work FOLDER [--hours H]

Exit codes as in dnm_box.py. Standard library only."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_box as K  # noqa: E402
import dnm_pad_box as P  # noqa: E402
from dnm_keep_reduce import own as red  # noqa: E402

COMMITS, NEEDS_S = HERE / "dnm_keep_commits.json", 1500
INSTALL_S = 900                                            # as in DNM-AMENDMENT-11.md
#: {the process: (its receipt, seconds it may take)}, in this order: without the first there is no yes
PARTS = {"turns-bytes": ("turns-bytes", 600), "turns-2048": ("turns-2048", 900), "turns-4096": ("turns-4096", 900)}
door = P.door


def run(box):
    return P.run(box, red, "dnm_keep_card.py", PARTS, "dnm_keep_reading")


if __name__ == "__main__":
    K.W.LIMIT_S["install e4b"] = INSTALL_S
    sys.exit(K.main(lane=sys.modules[__name__]))
