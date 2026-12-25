# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""One side's run, timed from outside, in the same way for all three (bench/fullpass/WHOLERUNS-PREREG.md, *The race*).

Nothing of ours sits inside another project's process. Every trainer prints each update's loss, and the moment that line arrives is the end of that
update. The clock stops at the last write to the file that holds the trained model, not when the process ends. Standard library only."""

import contextlib
import json
import os
import re
import select
import signal
import statistics
import subprocess
import threading
import time
from pathlib import Path

import whole_sides as W

LOSS = re.compile(rb"""['"]loss['"]:\s*['"]?([-+0-9.eE]+|nan|inf)""")
KEPT = ("PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "CUDA_VISIBLE_DEVICES", "SSL_CERT_FILE")
LATE = "its time was up"                                    # what follows a finished run took longer than we give it
GRACE_S = 10                                               # between asking a process to stop and killing it
MOVING = 1e6                                               # bytes in a second from which that second counts as downloading


class Net:
    """The bytes this machine received, looked at once a second."""

    def __init__(self, path="/proc/net/dev", every=1.0):
        self.path, self.every, self.seen, self.over = path, every, [], threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)

    def total(self):
        with open(self.path, encoding="ascii") as fh:
            lines = [line.split(":", 1) for line in fh if ":" in line]
        return sum(int(rest.split()[0]) for name, rest in lines if name.strip() != "lo")

    def look(self):
        self.seen.append((time.monotonic(), self.total()))

    def _watch(self):
        while not self.over.wait(self.every):
            self.look()

    def __enter__(self):
        self.look()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.over.set()
        self.thread.join()

    def between(self, a, b):
        """(bytes received from a to b, seconds of that time in which something was downloading)."""
        got, busy = 0, 0.0
        for (t0, n0), (t1, n1) in zip(self.seen, self.seen[1:]):
            inside = max(0.0, min(t1, b) - max(t0, a))
            if inside and t1 > t0:
                got += (n1 - n0) * inside / (t1 - t0)
                busy += inside if (n1 - n0) / (t1 - t0) >= MOVING else 0.0
        return got, busy


def number(text):
    try:
        return float(text)
    except ValueError:                                     # "[N/A]"
        return None


def ticks(stat="/proc/stat"):
    """The whole machine's busy and all ticks since it started, over all its threads, and how many threads it has. None where the kernel doesn't say."""
    try:
        rows = [line.split() for line in Path(stat).read_text(encoding="ascii").splitlines() if line.startswith("cpu")]
    except OSError:
        return None
    all_ = [int(n) for n in rows[0][1:9]]                  # user nice system idle iowait irq softirq steal; a guest's time is in user already
    return sum(all_) - all_[3] - all_[4], sum(all_), len(rows) - 1


class Card:
    """The card's clock, power draw and temperature, and how many of the machine's threads are busy, every five seconds while a training runs. They stand
    beside its times and decide nothing. The threads are the whole machine's, a neighbour's on a shared host and our own among them."""
    ASK = ("nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu", "--format=csv,noheader,nounits", "-i", "0")
    every = 5.0

    def __init__(self):
        self.seen, self.over = [], threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self):
        before = ticks()
        while True:
            try:
                said = subprocess.run(self.ASK, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10).stdout.split(",")
            except (OSError, subprocess.SubprocessError):  # no driver here, or no answer from it
                said = []
            now, busy = ticks(), None
            if before and now and now[1] > before[1]:
                before, busy = now, now[2] * (now[0] - before[0]) / (now[1] - before[1])                                     # since the last look
            if len(said) == 3 or busy is not None:
                self.seen.append((time.monotonic(), *(map(number, said) if len(said) == 3 else (None,) * 3), busy))
            if self.over.wait(self.every):
                return

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):                              # without waiting for a last answer: a merge that follows is on the clock
        self.over.set()

    def between(self, a, b):
        """What it showed from a to b: the middle clock and power, the highest temperature, the mean of the busy threads, and every look. None without one."""
        each = [(t - a, *rest) for t, *rest in self.seen if a <= t <= b]
        clock, power, heat, busy = ([v for v in column if v is not None] for column in zip(*(e[1:] for e in each))) if each else ([], [], [], [])
        return {"mhz": statistics.median(clock) if clock else None, "watts": statistics.median(power) if power else None, "celsius": max(heat, default=None), "busy": statistics.fmean(busy) if busy else None, "each": each} if each else None


def fresh(folder, extra=None):
    """An environment with an empty home of its own, so that every cache of every tool starts empty."""
    home, tmp = Path(folder) / "home", Path(folder) / "tmp"
    home.mkdir(parents=True)
    tmp.mkdir()
    return {**{k: os.environ[k] for k in KEPT if k in os.environ}, "HOME": str(home), "TMPDIR": str(tmp), **(extra or {})}


def inside(folder, env):
    """The same variables with that environment activated: a library's command starts others by their names."""
    return {**env, "VIRTUAL_ENV": str(folder), "PATH": f"{folder}/bin:{env.get('PATH', '')}"}


def watched(argv, *, env, cwd, log, deadline, after=0.0):
    """One command to its end. Its output goes to ``log``, each line with the second it came. ``deadline``: when the whole process group is stopped.
    Once it says that its adapter is saved, the deadline has been met, and it has ``after`` seconds for what is ours."""
    began, stopped, at, losses, saved = time.monotonic(), [], [], [], None
    p = subprocess.Popen(argv, shell=isinstance(argv, str), env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)

    def end_group(*signals):
        for sig in signals:
            try:
                os.killpg(p.pid, sig)
            except (ProcessLookupError, PermissionError):  # nobody left; macOS says so in the second way
                return
            t = time.monotonic()
            while p.poll() is None and time.monotonic() - t < GRACE_S:
                time.sleep(0.05)

    def stop():
        if p.poll() is None:
            stopped.append(True)
            end_group(signal.SIGTERM, signal.SIGKILL)
    timer = threading.Timer(max(0.0, deadline - began), stop)
    timer.start()
    rest = b""
    with open(log, "ab") as out:
        out.write(f"$ {argv if isinstance(argv, str) else ' '.join(argv)}\n".encode())
        while True:
            ready, _, _ = select.select([p.stdout], [], [], 0.2)
            if not ready:
                if p.poll() is None:
                    continue
                break                                      # it ended, and something it started still holds the output open
            chunk, now = os.read(p.stdout.fileno(), 65536), time.monotonic()
            if not chunk:
                break
            *lines, rest = re.split(rb"[\r\n]", rest + chunk)
            for line in filter(None, lines):
                out.write(f"[{now - began:9.2f}] ".encode() + line + b"\n")
                if found := LOSS.search(line):
                    at.append(now)
                    losses.append(float(found[1]))
                if W.SAVED in line and saved is None and not stopped:
                    timer.cancel()
                    saved = now
                    timer = threading.Timer(after, stop)
                    timer.start()
            out.flush()
        out.write(rest)
    rc, ended = p.wait(), time.monotonic()
    timer.cancel()
    end_group(signal.SIGKILL)                              # a process left behind would run beside the next side
    p.stdout.close()
    return {"rc": rc, "began": began, "ended": ended, "at_limit": bool(stopped), "saved": saved, "loss_at": at, "losses": losses}


def written(path):
    """When the result was last written, on this process's clock. None if it is not there or empty."""
    path = Path(path)
    files = [f for f in (path.rglob("*") if path.is_dir() else [path]) if f.is_file()]
    if not files or not sum(f.stat().st_size for f in files):
        return None
    return time.monotonic() - (time.time() - max(f.stat().st_mtime for f in files))


def train(side, settings, *, env_folder, env, kit, rows, examples, seed, out, deadline, after="after"):
    """One training with an installed library, to the file that holds the trained model. ``after``: by its name in ``LIMIT_S``, how long our own part may take then. What our own part of the process does after that file is
    closed can neither end the run nor count in its time."""
    out = Path(out)
    out.mkdir(parents=True)
    log = out / "log.txt"
    if side == "axolotl":
        (out / "config.yaml").write_text(json.dumps(W.axolotl_config(settings, rows=rows, out=out, seed=seed), indent=1), encoding="utf-8")
    env, began, stop, at, losses, parts, ours, card = inside(env_folder, {**env, **W.environment(side, settings)}), time.monotonic(), None, [], [], {}, None, Card()
    for name, argv in W.commands(side, settings, env=env_folder, kit=kit, rows=rows, out=out, seed=seed):
        with card if name == "train" else contextlib.nullcontext():
            got = watched(argv, env=env, cwd=out, log=log, deadline=deadline, after=W.LIMIT_S[after])
        parts[name] = got["ended"] - got["began"]
        if name == "train":
            at, losses = got["loss_at"], got["losses"]
        if got["at_limit"] or got["rc"]:
            if got["saved"] is not None:
                ours = LATE if got["at_limit"] else f"exit code {got['rc']}"
                break
            stop = "limit" if got["at_limit"] else "first update" if not at else name
            break
    end = written(W.result(side, settings, out))
    if stop is None and (end is None or not at):
        stop = "no result" if at else "first update"
    warned = b"NVFP4 MERGE WARNING" in log.read_bytes()
    return {"side": side, "settings": settings, "examples": examples, "seed": seed, "stop": stop, "after_the_clock": ours, "began": began, "ended": end if stop is None else time.monotonic(), "parts_s": parts,
            "loss_at": at, "losses": losses, "updates": len(at), "card": card.between(at[0], at[-1]) if at else None, "merge_warning": warned, "result": W.result(side, settings, out)}


def relative(run):
    """The same run with its times counted from its own start, for a receipt."""
    return {**{k: v for k, v in run.items() if k not in ("began", "ended", "loss_at")}, "seconds": run["ended"] - run["began"], "loss_at": [t - run["began"] for t in run["loss_at"]]}


def whole(side, settings, *, version, kit, rows, examples, seed, folder, limit, net, accept=lambda env: None):
    """One side of the race: an empty home, the install command, and the training with its own download. ``accept`` looks at the finished environment
    and gives the reason why nothing may be trained in it, or None."""
    folder = Path(folder)
    env, venv = fresh(folder), folder / "env"
    began = time.monotonic()
    deadline = began + limit
    stop = None
    for line in W.install(side, venv, version):
        got = watched(line, env=env, cwd=folder, log=folder / "install.txt", deadline=deadline)
        if got["rc"] or got["at_limit"]:
            stop = "limit" if got["at_limit"] else "install"
            break
    installed = time.monotonic()
    stop = stop or accept(venv)
    run = stop and {"stop": stop, "after_the_clock": None, "ended": installed, "loss_at": [], "updates": 0, "result": None, "parts_s": {}, "losses": [], "card": None, "merge_warning": False}
    run = run or train(side, settings, env_folder=venv, env=env, kit=kit, rows=rows, examples=examples, seed=seed, out=folder / "run", deadline=deadline)
    time.sleep(2 * net.every)                              # so that the last look at the network lies after the end
    received, busy = net.between(began, run["ended"])
    at = run["loss_at"]
    return {"side": side, "settings": settings, "examples": examples, "seed": seed, "version": version, "began": began, "stop": run["stop"], "after_the_clock": run["after_the_clock"], "limit_s": limit, "whole_s": run["ended"] - began, "install_s": installed - began,
            "first_update_s": at[0] - began if at else None, "training_s": at[-1] - at[0] if at else None, "updates": run["updates"], "losses": run["losses"], "bytes": received,
            "downloading_s": busy, "parts_s": run["parts_s"], "card": run["card"], "merge_warning": run["merge_warning"], "result": run["result"]}
