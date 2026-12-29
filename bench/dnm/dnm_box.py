#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM on the box (DNM-PREREG.md and its amendments), with the whole runs' own helper (bench/wholeruns/whole_box.py): the same floors, install, proof, rows and model.

    python3 dnm_box.py --work FOLDER [--hours H]

Everything is written to FOLDER/receipts as soon as it is known. Exit codes: 0 done, 10 the machine or the plan is refused before anything of ours has run, 11 the install,
12 the box's hours ran out, 1 stopped at something else. Standard library only."""
import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_reduce as red  # noqa: E402
import whole_box as B  # noqa: E402
import whole_clock as C  # noqa: E402
import whole_sides as W  # noqa: E402

TORCH = "2.14.1"
#: seconds, at most. On the first box the gradients took two minutes and the times seventeen; the losses in fp32 take what is left of the first
W.LIMIT_S.update({"dnm gradients": 1200, "dnm times": 1500, "dnm expert": 420})
NEEDS_S = 3600                                             # with less than this left, nothing is begun
WATCH = ["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu,power.draw", "--format=csv,noheader,nounits", "-lms", "1000"]


class Watched:
    """The card's clock, once a second, with the time in front of every line."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.p = subprocess.Popen(WATCH, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.t = threading.Thread(target=self.lines, daemon=True)
        self.t.start()

    def lines(self):
        with open(self.path, "a", encoding="utf-8") as f:
            for line in self.p.stdout:
                f.write(f"{time.time():.2f} {line}")
                f.flush()

    def __exit__(self, *_):
        self.p.terminate()
        self.p.wait()
        self.t.join(5)


def run(box):
    own = box.kit_env = box.install("e4b", box.work / "e4b")
    torch = B.build(own["env"])
    box.write("torch", {"e4b": torch})
    if (torch or {}).get("torch") != TORCH:
        raise B.Stop(f"torch is {json.dumps(torch)} here, and the plan has {TORCH}", B.NOT_INSTALLED)
    box.prove()
    box.get_rows()
    box.begin()
    settings, py, card = red.SETTINGS, f"{own['env']}/bin/python", f"{box.kit}/bench/dnm/dnm_card.py"
    env = C.inside(own["env"], {**own["vars"], **box.hub, **W.environment("e4b", settings)})
    box.step("load-e4b", W.fetch("e4b", W.START["e4b"], env=own["env"], kit=box.kit, rows=box.rows(W.TRIAL), out=box.work / "load"), {**env, **W.threads()}, "fetch 61 GB", whose="e4b")
    rows, failed = ["--rows", str(box.rows(W.TRIAL)), "--out", str(box.receipts)], {}
    left = min(box.limit("dnm gradients"), box.until - time.monotonic() - box.limit("dnm times"))       # the losses in fp32 end in time for the times
    try:
        box.step("gradients", [py, card, "gradients", *rows, "--until", f"{time.time() + left - 45:.0f}"], {**env, **W.threads(), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, "dnm gradients")
    except B.Stop as e:                                    # the times are still taken. Without a reading of the gradients they name no speed, and the receipt has both
        if e.code == B.OUT_OF_TIME:
            raise
        failed["gradients"] = e.said
        if not (box.receipts / "dnm-gradients.json").exists():     # it is written whole or not at all, and a finished one stays
            box.write("dnm-gradients", {"failed": str(e)})
    left = min(box.limit("dnm times"), box.until - time.monotonic())
    try:
        with Watched(box.receipts / "gpuclk.txt"):
            box.step("times", [py, card, "times", *rows, "--training-rows", str(box.rows(W.EXAMPLES)), "--until", f"{time.time() + left - 45:.0f}"], env, "dnm times")
    except B.Stop as e:                                    # what was written until then is scored
        failed["times"] = e.said
    left = min(box.limit("dnm expert"), box.until - time.monotonic())
    try:                                                   # last, and in a process of its own: whatever becomes of it, the two above stand
        box.step("expert", [py, card, "expert", *rows, "--until", f"{time.time() + left - 45:.0f}"], {**env, **W.threads(), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, "dnm expert")
    except B.Stop as e:
        failed["expert"] = e.said
        if not (box.receipts / "dnm-expert.json").exists():
            box.write("dnm-expert", {"failed": str(e)})
    try:
        got = red.reading(box.receipts)
    except Exception as e:                                 # the receipts come home and can be read again there
        failed["reading"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        got = {"verdict": f"{red.UNREAD}: the reading itself failed, {type(e).__name__}"}
    if failed:
        box.write("failed", failed)
    box.write("dnm_reading", got)
    print(f"VERDICT {got['verdict']}")
    return B.STOPPED if failed else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--hours", type=float, default=1.2)
    o = ap.parse_args(argv)
    if red.OPEN or 3600 * o.hours < NEEDS_S:
        print(f"BOX REFUSED: {'the plan is not finished: ' + ', '.join(red.OPEN) if red.OPEN else f'{o.hours:.2f} hours are left, and {NEEDS_S / 3600:.2f} are the least'}")
        return B.REFUSED
    until, work = time.monotonic() + 3600 * o.hours, o.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    W.require(not any(work.iterdir()), f"{work} is not empty")
    with C.Net() as net:
        given = [json.loads((HERE.parent / "wholeruns" / name).read_text(encoding="utf-8")) for name in ("whole_pins.json", "whole_commits.json")]
        box = B.Box(work, versions=given[0], net=net, until=until, commits=given[1])
        try:
            box.write("machine", B.floors(work))
        except B.Refusal as e:
            print(f"BOX REFUSED: {e}")
            return B.REFUSED
        try:
            return run(box)
        except B.Stop as e:
            box.write("stopped", {**e.said, "code": e.code})
            print(f"STOPPED: {e}")
            return e.code


if __name__ == "__main__":
    sys.exit(main())
