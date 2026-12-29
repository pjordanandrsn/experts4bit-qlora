#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 4, on the box: dnm_box.py's floors, install, proof and model, and then e4b's own trainer five times (dnm_loop_reduce.RUNS), each in a process of its own.

    python3 dnm_loop_box.py --work FOLDER [--hours H]

Exit codes as in dnm_box.py. Standard library only."""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_box as K  # noqa: E402
import dnm_loop_reduce as red  # noqa: E402

B, W = K.B, K.W
COMMITS, NEEDS_S = HERE / "dnm_loop_commits.json", 3600
MOST_S, LEAST_S = 600, 240                                 # seconds a run may take, and with fewer than which none is begun
ALPACA = "import datasets; print(len(datasets.load_dataset('tatsu-lab/alpaca', split='train')))"          # the trainer's own rows, so that no run has to fetch them
W.LIMIT_S["dnm loop"] = MOST_S


def run(box, red=red, program="dnm_loop.py", reads="dnm_loop_reading", most=None, least=None):
    """``red``, ``program`` and ``reads``: whose runs, by which program, and what their reading is called. dnm_whole_box.py gives its own."""
    own, env = K.ready(box)
    py, failed = f"{own['env']}/bin/python", {}
    try:
        box.step("alpaca", [py, "-c", ALPACA], env, "data")
    except B.Stop as e:                                    # each run asks for them again by itself
        failed["alpaca"] = e.said
    with K.Watched(box.receipts / "gpuclk.txt"):
        for name in red.RUNS:
            try:
                left = box.until - time.monotonic()
                if left < (least or LEAST_S):
                    raise B.Stop(f"loop-{name}: {max(0, left):.0f} s were left, and it was not begun", B.OUT_OF_TIME)
                W.LIMIT_S["dnm loop"] = min(most or MOST_S, left)
                box.step(f"loop-{name}-log", [py, f"{box.kit}/bench/dnm/{program}", name, "--out", str(box.receipts)], {**env, **red.environment(name, box.work / "out" / name)}, "dnm loop", whose="e4b")
            except B.Stop as e:                            # the other runs are worth having without it
                failed[name] = e.said
                stopped(box, name, e)
    return K.told(box, red, failed, reads)


def stopped(box, name, e):
    """What the run wrote down itself, and whether it was stopped by our time, killed or never begun. Then it did not fail, and its receipt has to say so."""
    path = box.receipts / f"loop-{name}.json"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    box.write(path.stem, {**doc, "failed": doc.get("failed") or str(e), "cut off": bool(e.said["limit"]) or e.said["why"].endswith("exit code -9")})


if __name__ == "__main__":
    sys.exit(K.main(lane=sys.modules[__name__]))
