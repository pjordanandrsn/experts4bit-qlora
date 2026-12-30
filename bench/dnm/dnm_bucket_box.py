#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 10, on the box: dnm_box.py's floors, install, proof and model, and then dnm_bucket_card.py's processes.

    python3 dnm_bucket_box.py --work FOLDER [--hours H]

Exit codes as in dnm_box.py. Standard library only."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_box as K  # noqa: E402
import dnm_pad_box as P  # noqa: E402
import dnm_bucket_reduce as red  # noqa: E402

COMMITS, NEEDS_S = HERE / "dnm_sort_commits.json", 2700
#: {the process: (its receipt, seconds it may take)}, in this order. What tells least comes last
PARTS = {"turns-2048": ("turns-2048", 900), "pairs": ("dnm-pad-pairs", 900), "turns-4096": ("turns-4096", 1200)}
door = P.door


def run(box):
    return P.run(box, red.pad, "dnm_bucket_card.py", PARTS, "dnm_bucket_reading")


if __name__ == "__main__":
    sys.exit(K.main(lane=sys.modules[__name__]))
