# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 7, on the card: one whole training by e4b's own trainer with its rows sorted 64 or 256 at a time, under dnm_whole_card.py's watcher.

    dnm_sort_card.py RUN --out FOLDER       with that run's variables in the environment (dnm_sort_reduce.environment)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_sort_reduce as red  # noqa: E402
import dnm_whole_card as C  # noqa: E402

if __name__ == "__main__":
    sys.exit(C.main(plan=red, about=__doc__))
