# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 12, on the card: one whole training by e4b's own trainer at its default token budget, under dnm_whole_card.py's watcher.

    dnm_default_card.py RUN --out FOLDER       with that run's variables in the environment (dnm_default_reduce.environment)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_default_reduce as red  # noqa: E402
import dnm_whole_card as C  # noqa: E402

if __name__ == "__main__":
    sys.exit(C.main(plan=red.own, about=__doc__))
