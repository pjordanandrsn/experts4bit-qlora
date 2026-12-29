#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 5, on the box: dnm_box.py's floors, install, proof and model, and then dnm_pad_card.py's three processes.

    python3 dnm_pad_box.py --work FOLDER [--hours H]

Exit codes as in dnm_box.py. Standard library only."""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_box as K  # noqa: E402
import dnm_loop_box as L  # noqa: E402
import dnm_pad_reduce as red  # noqa: E402

B, W = K.B, K.W
COMMITS, NEEDS_S = HERE / "dnm_pad_commits.json", 3600
#: {the process: (its receipt, seconds it may take)}, in this order. What tells least comes last
PARTS = {"turns-one": ("turns-one", 1500), "pairs": ("dnm-pad-pairs", 900), "turns-major": ("turns-major", 1080)}
LEAST_S = 420                                              # with fewer left, a process is not begun


def run(box):
    own, env = K.ready(box)
    py, failed = f"{own['env']}/bin/python", {}
    try:
        box.step("alpaca", [py, "-c", L.ALPACA], env, "data")
    except B.Stop as e:                                    # each process asks for them again by itself
        failed["alpaca"] = e.said
    with K.Watched(box.receipts / "gpuclk.txt"):
        for name, (receipt, most) in PARTS.items():
            try:
                left = box.until - time.monotonic()
                if left < LEAST_S:
                    raise B.Stop(f"{name}: {max(0, left):.0f} s were left, and it was not begun", B.OUT_OF_TIME)
                W.LIMIT_S["dnm pad"] = left = min(most, left)
                if name == "pairs":
                    own_env = {**env, **red.loop.COMMON, **W.threads(), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
                else:
                    own_env = {**env, **red.environment(red.SHORT[name.split("-")[1]], box.work / "out" / name)}
                box.step(f"{name}-log", [py, f"{box.kit}/bench/dnm/dnm_pad_card.py", name, "--out", str(box.receipts), "--until", f"{time.time() + left - 45:.0f}"], own_env, "dnm pad", whose="e4b")
            except B.Stop as e:                            # the others are worth having without it, and what it wrote down itself is read
                failed[name] = e.said
                if not (box.receipts / f"{receipt}.json").exists():
                    box.write(receipt, {"failed": str(e)})
    return K.told(box, red, failed, "dnm_pad_reading")


if __name__ == "__main__":
    sys.exit(K.main(lane=sys.modules[__name__]))
