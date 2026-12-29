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
#: seconds, at most. On the third box the gradients took under two minutes, the losses in fp32 five and the times nineteen
W.LIMIT_S.update({"dnm gradients": 1200, "dnm pairs": 900, "dnm times": 1500})
NEEDS_S = 3600                                             # with less than this left, nothing is begun
COMMITS = HERE / "dnm_commits.json"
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


def ready(box):
    """Everything before the first process of ours on the card: the packages, installed and proven, the rows and the model's files. (e4b's environment, its variables)."""
    own = box.kit_env = box.install("e4b", box.work / "e4b")
    torch = B.build(own["env"])
    box.write("torch", {"e4b": torch})
    if (torch or {}).get("torch") != TORCH:
        raise B.Stop(f"torch is {json.dumps(torch)} here, and the plan has {TORCH}", B.NOT_INSTALLED)
    box.prove()
    box.get_rows()
    box.begin()
    env = C.inside(own["env"], {**own["vars"], **box.hub, **W.environment("e4b", red.SETTINGS)})
    box.step("load-e4b", W.fetch("e4b", W.START["e4b"], env=own["env"], kit=box.kit, rows=box.rows(W.TRIAL), out=box.work / "load"), {**env, **W.threads()}, "fetch 61 GB", whose="e4b")
    return own, env


def told(box, reader, failed, name):
    """The reading, the verdict on the last line, and the box's exit code."""
    try:
        got = reader.reading(box.receipts)
    except Exception as e:                                 # the receipts come home and can be read again there
        failed["reading"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        got = {"verdict": f"{red.UNREAD}: the reading itself failed, {type(e).__name__}"}
    if failed:
        box.write("failed", failed)
    box.write(name, got)
    print(f"VERDICT {got['verdict']}")
    return B.STOPPED if failed else 0


def run(box):
    own, env = ready(box)
    py, card = f"{own['env']}/bin/python", f"{box.kit}/bench/dnm/dnm_card.py"
    rows, failed = ["--rows", str(box.rows(W.TRIAL)), "--out", str(box.receipts)], {}
    fixed = {**env, **W.threads(), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}

    def step(name, more, env, *then):
        """One process on the card. It leaves those in ``then`` their time, and what it lost is written down."""
        what = f"dnm {name}"
        left = min(box.limit(what), box.until - time.monotonic() - sum(box.limit(f"dnm {x}") for x in then))
        try:
            box.step(name, [py, card, name, *rows, *more, "--until", f"{time.time() + left - 45:.0f}"], env, what)
        except B.Stop as e:
            if e.code == B.OUT_OF_TIME and then:
                raise
            failed[name] = e.said
            if name != "times" and not (box.receipts / f"dnm-{name}.json").exists():     # a finished receipt stays, and what was written until then is scored
                box.write(f"dnm-{name}", {"failed": str(e)})
                return False
        return True
    if step("gradients", [], fixed, "pairs", "times"):     # the kernels' switch runs on a card for the first time there. Without its receipt nothing else could be read
        step("pairs", [], fixed, "times")
        with Watched(box.receipts / "gpuclk.txt"):
            step("times", ["--training-rows", str(box.rows(W.EXAMPLES))], env)
    return told(box, red, failed, "dnm_reading")


def main(argv=None, lane=None):
    """``lane``: the module whose ``run``, ``red``, ``NEEDS_S`` and ``COMMITS`` are taken, and its ``door`` if it has one: what else a machine has to show before it counts."""
    lane = lane or sys.modules[__name__]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--hours", type=float, default=1.2)
    o = ap.parse_args(argv)
    if lane.red.OPEN or 3600 * o.hours < lane.NEEDS_S:
        print(f"BOX REFUSED: {'the plan is not finished: ' + ', '.join(lane.red.OPEN) if lane.red.OPEN else f'{o.hours:.2f} hours are left, and {lane.NEEDS_S / 3600:.2f} are the least'}")
        return B.REFUSED
    until, work = time.monotonic() + 3600 * o.hours, o.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    W.require(not any(work.iterdir()), f"{work} is not empty")
    with C.Net() as net:
        given = [json.loads(path.read_text(encoding="utf-8")) for path in (HERE.parent / "wholeruns/whole_pins.json", lane.COMMITS)]
        box = B.Box(work, versions=given[0], net=net, until=until, commits=given[1])
        try:
            box.write("machine", {**B.floors(work), **getattr(lane, "door", dict)()})
        except B.Refusal as e:
            print(f"BOX REFUSED: {e}")
            return B.REFUSED
        try:
            return lane.run(box)
        except B.Stop as e:
            box.write("stopped", {**e.said, "code": e.code})
            print(f"STOPPED: {e}")
            return e.code


if __name__ == "__main__":
    sys.exit(main())
