# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""LGC's extra runs (LGC-PREREG.md, "The extra box" and "The two runs that start over"): the reader's command on the screen's few rows, each with one thing done to it.

    tight    a helper holds the host's memory down to ``FREE_GIB`` before the command starts
    cut      the card gives the run less memory from update ``CUT_AFTER`` on
    killed   the run is killed once it has saved, and goes on with ``train --resume``
    crowded  a helper takes part of the card once the run has its plan: the experts have no room there, and it has to start over
    squeezed the card gives the run less memory from update ``CUT_AFTER`` on than any way with the experts on it needs: the same, from the middle

    python lgc_extra.py tight|cut|killed|crowded|squeezed --out EVIDENCE --work SCRATCH --run-id ID --seconds N"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import lgc_box as B
import lgc_plan as P

GiB = 1 << 30
CGROUP = Path("/sys/fs/cgroup")


def free_now() -> dict:
    """The container's hard limit and what is left of it, as the package reads them; and every figure they come from."""
    from loggetta.hardware import _probe_host, cgroup_memory

    raw = {}
    for f in ("memory.max", "memory.current", "memory.peak", "memory.events", "memory.swap.max", "memory.swap.current"):
        try:
            raw[f] = (CGROUP / f).read_text().strip()
        except OSError:
            raw[f] = None
    return {"limit": cgroup_memory().get("limit"), "free": _probe_host().memory_available.value, "raw": raw}


def hold(free: float, ready: str) -> None:
    """The helper: takes memory until ``free`` bytes are left, says so, and keeps it while its parent lives."""
    parent, blocks = os.getppid(), []
    while (over := (free_now()["free"] or 0) - free) > 64 << 20:
        blocks.append(b"\1" * int(min(over, GiB)))
    Path(ready).write_text(str(sum(map(len, blocks))))
    while os.getppid() == parent:
        time.sleep(1)


def take(gib: float, folder: str, ready: str) -> None:
    """The helper on the card: waits for the run's plan, takes ``gib`` there in one piece, says so, and keeps it while its parent lives."""
    import torch                                                      # before the wait: it takes seconds, and nothing of the card

    parent, kept = os.getppid(), None
    while os.getppid() == parent and not list(Path(folder).glob("*/plan.json")):
        time.sleep(0.1)
    if P.DEVICE == "cuda":
        kept = torch.empty(int(gib * GiB), dtype=torch.uint8, device="cuda")
    Path(ready).write_text(str(int(gib * GiB) if kept is None else kept.numel()))
    while os.getppid() == parent:
        time.sleep(1)


def first_to_be_killed() -> None:
    """In the run's process: were memory to run out, the run dies and not the helper or this box's shell."""
    Path("/proc/self/oom_score_adj").write_text("1000")


def tight(args, out) -> dict:
    before = free_now()
    if not before["limit"]:
        return {"why": "this host sets no hard limit", "before": before}
    if before["free"] < P.FREE_GIB * GiB:
        return {"why": "this host has less free than is to be left", "before": before}
    ready = args.work / "held"
    helper = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "hold", str(P.FREE_GIB * GiB), str(ready)])
    try:
        while not ready.exists() and helper.poll() is None:
            time.sleep(0.5)
        start = free_now()
        command, folder = B.reader(args, "tight", "screen.jsonl", [])
        run = B.follow(command, out, args.seconds, preexec_fn=first_to_be_killed)
        kept, swapped = B.held(helper.pid)
        return B.record(out, folder, name="tight", options=[], before=before, start=start, end=free_now(), helper={"took": int(ready.read_text()) if ready.exists() else 0,
                        "alive": helper.poll() is None, "holds": kept, "swapped": swapped}, **run)
    finally:
        helper.kill()
        helper.wait()


def cut(args, out) -> dict:
    command, folder = B.reader(args, "cut", "screen.jsonl", [], own=("--cut-after", str(P.CUT_AFTER)))
    return B.record(out, folder, name="cut", options=[], **B.follow(command, out, args.seconds))


def crowded(args, out) -> dict:
    command, folder = B.reader(args, "crowded", "screen.jsonl", [])
    ready = args.work / "taken"
    with open(out / "helper.txt", "w") as said:
        helper = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "take", str(P.TAKEN_GIB), str(folder), str(ready)], stdout=said, stderr=subprocess.STDOUT)
    try:
        run = B.follow(command, out, args.seconds)
        return B.record(out, folder, name="crowded", options=[], helper={"took": int(ready.read_text()) if ready.exists() else 0, "alive": helper.poll() is None}, **run)
    finally:
        helper.kill()
        helper.wait()


def squeezed(args, out) -> dict:
    command, folder = B.reader(args, "squeezed", "screen.jsonl", [], own=("--squeeze-after", str(P.CUT_AFTER)))
    return B.record(out, folder, name="squeezed", options=[], **B.follow(command, out, args.seconds))


def killed(args, out) -> dict:
    options = ["--save-minutes", "1"]
    command, folder = B.reader(args, "killed", "screen.jsonl", options)
    began = time.monotonic()

    def saves() -> list:
        return sorted(p.name for p in folder.glob("*/saves/update-*"))

    def stop() -> bool:
        return f"step {P.KILL_AT}/" in (out / "before" / "output.txt").read_text(errors="replace") and len(saves()) >= P.SAVES_BY_THEN

    first = B.follow(command, out / "before", args.seconds, stop)
    first["said_update"] = max(map(int, re.findall(r"step (\d+)/", (out / "before" / "output.txt").read_text(errors="replace"))), default=0)
    there, runs = saves(), [p for p in folder.glob("*/") if (p / "saves").is_dir()]
    if first["rc"] != -9 or len(runs) != 1:
        B.record(out, folder, name="killed", options=options, first=first, saves=there, **first)
        return {"why": "it was not killed between two saves", "first": first, "saves": there}
    command = [sys.executable, str(B.HERE / "lgc_cli.py"), str(out / "paths.json"), "train", "--resume", str(runs[0])]
    return B.record(out, folder, name="killed", options=options, first=first, saves=there, resumed=command[3:5], **B.follow(command, out, args.seconds - (time.monotonic() - began)))


def main(argv=None) -> int:
    import argparse

    if (argv or sys.argv[1:])[:1] == ["hold"]:
        hold(float(sys.argv[2]), sys.argv[3])
        return 0
    if (argv or sys.argv[1:])[:1] == ["take"]:
        take(float(sys.argv[2]), *sys.argv[3:5])
        return 0
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=P.EXTRA + P.OVER)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--seconds", type=float, required=True)
    args = p.parse_args(argv)
    out = args.out / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    doc = {"tight": tight, "cut": cut, "killed": killed, "crowded": crowded, "squeezed": squeezed}[args.name](args, out)
    if doc.get("why"):
        B.write(out / "not-done.json", doc)
        print(json.dumps(doc)[:600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
