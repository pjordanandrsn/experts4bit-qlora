#!/usr/bin/env python3
"""card_clock_timed.py -- the card-clock floor read over the TIMED STEPS alone, and the card's stock power limit checked at the burn.

``card_clock.py`` (TC1 amendment 83) takes a run's busy SM median over the WHOLE clock log: the load, the held-out evaluations, the profile
export and the timed steps alike. A card that waits does not hold its loaded clock, so the median depends on how much of the log is waiting,
and an arm that finishes its steps sooner has more of it. TC1 amendment 80's box read 2872 MHz on the slower arm and 2415-2434 MHz on the
faster one, on one card whose clock under load was 2880 and 2902 MHz. The faster arm was void on its idle seconds.

THE RULE, for a lane that registers it (no lane registered before it is re-scored, and ``card_clock.py`` is unchanged):
    - a draw is judged on the clock samples inside its timed steps, by ``card_clock.passes(..., mode="clock")`` itself: the busy SM median at
      the lane's floor, no slowdown bit on any of those samples, Reliability on under 95 % of the busy ones, SwPowerCap recorded only;
    - the harness stamps the steps (``make``, below). A step's window is its stamp plus its own measured duration;
    - fewer than MIN_SAMPLES (20) busy samples inside them, or no usable stamps, is UNREAD: neither a pass nor a refusal of the card;
    - at the burn, before install, the card's enforced power limit is at least the registered stock limit, else the host is refused.

THE STAMPS come from ``tc1_arm.py``'s observe-only hook, so that file keeps its bytes:
    TC1_ARM_HOOK=card_clock_timed:make  TC1_ARM_HOOK_SHA256=<this file's sha256>
``step_edge(i)`` runs just before step i, outside its clock. A lane with its own hook stores the same ``edges`` (``{"i": i, "t": time.time()}``).
On the step where the profiler starts, its start-up sits between the stamp and the step, so that step is left out (``profile_warm``).

    python3 card_clock_timed.py burn --floor 2700 --stock-watts 575 [--seconds 20] [--out card_clock.json]
        the power limit, then ``card_clock.burn``. Exit 0 on a pass, 18 otherwise (a host floor); a card that can't be read is refused.
    python3 card_clock_timed.py check-draw GPUCLK_TXT ARM_RECEIPT_JSON --floor 2700
        prints the verdict as JSON. Exit 0 PASS, 1 REFUSE, 2 UNREAD.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time

MIN_SAMPLES = 20
#: Steps this close together are one stretch: between two steps the loop only writes its log line. An evaluation takes seconds.
JOIN_GAP_S = 0.25
#: A step may overrun its next stamp by this much: the stamp is wall-clock time and the step's duration is not.
OVERLAP_S = 0.05
HOST_FLOOR_RC = 18
POWER_QUERY = "enforced.power.limit,power.limit,power.default_limit"


def _card_clock():
    """``card_clock.py`` beside this file (bench/common, or staged flat on the box)."""
    spec = importlib.util.spec_from_file_location("card_clock", os.path.join(os.path.dirname(os.path.abspath(__file__)), "card_clock.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# -- the stamps ----------------------------------------------------------------------------------------------------------------------
class StepStamps:
    """The observe-only hook: one wall-clock stamp before each step and one after the last. It does no device work."""

    def __init__(self):
        self.edges = []

    def step_edge(self, i):
        self.edges.append({"i": int(i), "t": time.time()})

    def record(self):
        return {"card_clock_timed": 1, "edges": self.edges}


def make():
    return StepStamps()


# -- the timed steps -----------------------------------------------------------------------------------------------------------------
def step_windows(edges, step_ms, skip=()):
    """``(windows, why)``: the stretches of consecutive timed steps as (start, end) epoch seconds, or (None, why) when the stamps do not
    describe the steps: N + 1 increasing stamps i = 0..N for N positive durations, no step running past its next stamp."""
    try:
        index, t = [e["i"] for e in edges], [float(e["t"]) for e in edges]
        dur = [float(ms) / 1000.0 for ms in step_ms]
    except (TypeError, KeyError, ValueError):
        return None, "the step stamps or the step durations are missing or unreadable"
    if not dur or index != list(range(len(dur) + 1)):
        return None, f"{len(index)} stamps for {len(dur)} steps (need one before each step and one after the last)"
    if not all(math.isfinite(v) for v in t + dur) or min(dur) <= 0:
        return None, "a stamp or a step duration is not a positive finite number"
    late = [i for i, d in enumerate(dur) if t[i] + d > t[i + 1] + OVERLAP_S]
    if late:
        return None, f"step {late[0]} runs past its next stamp: the stamps and the durations are not of one run"
    out = []
    for i, d in enumerate(dur):
        if i in skip:
            continue
        if out and t[i] - out[-1][1] <= JOIN_GAP_S:
            out[-1][1] = t[i] + d
        else:
            out.append([t[i], t[i] + d])
    return [tuple(w) for w in out], ""


def timed_samples(rows, windows):
    """The log rows (epoch, sm, mem, temp, mask) read inside the windows. The log stamps whole seconds, so a row stamped E was read
    between E and E + 1, and it counts only when that whole second is inside one stretch."""
    return [r for r in rows if any(a <= r[0] and r[0] + 1 <= b for a, b in windows)]


def read_draw(gpuclk_path, receipt, floor_mhz, *, min_samples=MIN_SAMPLES):
    """One draw's verdict: PASS, REFUSE (the card was read during the steps and fails the floor) or UNREAD, with the reason and the
    figures it rests on. ``receipt`` is the arm's JSON (``step_ms``, ``profile_warm``, ``profile_steps``, ``arm_hook.record.edges``)."""
    cc = _card_clock()
    receipt = receipt if isinstance(receipt, dict) else {}
    out = {"rule": "timed_steps", "floor_mhz": floor_mhz, "min_samples": min_samples}
    edges = ((receipt.get("arm_hook") or {}).get("record") or {}).get("edges")
    skip = (receipt.get("profile_warm"),) if receipt.get("profile_steps") else ()
    windows, why = step_windows(edges, receipt.get("step_ms"), skip)
    if windows is None:
        return dict(out, verdict="UNREAD", why=why)
    try:
        with open(gpuclk_path, encoding="utf-8", errors="replace") as fh:
            rows = [r for r in map(cc.parse_gpuclk_line, fh) if r is not None]
    except OSError as e:
        return dict(out, verdict="UNREAD", why=f"no clock log ({type(e).__name__})")
    inside = timed_samples(rows, windows)
    summary = cc.summarize([r[1:] for r in inside])
    out.update(summary, timed_seconds=round(sum(b - a for a, b in windows), 1), stretches=len(windows),
               whole_log_sm_median=cc.summarize([r[1:] for r in rows])["sm_median"])          # recorded, never judged
    if summary["busy_samples"] < min_samples:
        return dict(out, verdict="UNREAD", why=f"{summary['busy_samples']} busy samples inside the timed steps < {min_samples}")
    ok, why = cc.passes(summary, floor_mhz, min_busy=min_samples, mode="clock")
    return dict(out, verdict="PASS" if ok else "REFUSE", why=why)


# -- the power limit and the burn ----------------------------------------------------------------------------------------------------
def judge_power(text, stock_watts):
    """``(ok, why, facts)`` from one line of ``nvidia-smi --query-gpu=POWER_QUERY --format=csv,noheader,nounits``. The enforced limit must
    be at least the registered stock limit. A limit above it passes and is recorded. An unreadable one is refused."""
    parts = [p.strip() for p in (text or "").strip().splitlines()[0].split(",")] if (text or "").strip() else []
    names, facts = POWER_QUERY.split(","), {}
    for name, value in zip(names, parts):
        try:
            facts[name] = float(value) if math.isfinite(float(value)) else None
        except ValueError:
            facts[name] = None
    enforced = facts.get("enforced.power.limit")
    if len(parts) != len(names) or enforced is None:
        return False, f"the enforced power limit is unreadable: {(text or '').strip()[:120]!r}", facts
    if enforced < stock_watts:
        return False, f"enforced power limit {enforced:g} W < the registered stock limit {stock_watts:g} W", facts
    return True, "", facts


def _power_line():
    return subprocess.run(["nvidia-smi", f"--query-gpu={POWER_QUERY}", "--format=csv,noheader,nounits", "-i", "0"],
                          capture_output=True, text=True, timeout=10).stdout


def screen_card(floor_mhz, stock_watts, seconds=20.0, power_line=_power_line, burn=None):
    """The pre-install screen: the power limit, then ``card_clock.burn`` judged by its own ``clock`` mode. ``pass`` needs both."""
    cc = _card_clock()
    out = {"rule": "timed_steps", "floor_mhz": floor_mhz, "stock_watts": stock_watts, "mode": "clock"}
    try:
        ok, why, facts = judge_power(power_line(), stock_watts)
    except (OSError, subprocess.SubprocessError) as e:
        ok, why, facts = False, f"nvidia-smi failed ({type(e).__name__})", {}
    out["power"] = facts
    if not ok:
        read = facts.get("enforced.power.limit") is not None
        return dict(out, **{"pass": False, "why": why, "refusal": "power_limit" if read else "probe_error"})
    try:
        summary = (burn or cc.burn)(seconds)
    except Exception as e:                               # no torch, no CUDA: an unscreened card is never passed
        return dict(out, **{"pass": False, "why": f"{type(e).__name__}: {e}", "refusal": "probe_error"})
    ok, why = cc.passes(summary, floor_mhz, burn=True, mode="clock")
    return dict(out, **summary, **{"pass": ok, "why": why, "refusal": None if ok else "below_floor"})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("burn")
    b.add_argument("--floor", type=float, required=True)
    b.add_argument("--stock-watts", type=float, required=True)
    b.add_argument("--seconds", type=float, default=20.0)
    b.add_argument("--out", default=None)
    c = sub.add_parser("check-draw")
    c.add_argument("gpuclk")
    c.add_argument("receipt")
    c.add_argument("--floor", type=float, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "burn":
        out = screen_card(a.floor, a.stock_watts, a.seconds)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=1)
        print("CARD_CLOCK " + json.dumps(out, sort_keys=True))
        return 0 if out["pass"] else HOST_FLOOR_RC
    try:
        with open(a.receipt, encoding="utf-8") as fh:
            receipt = json.load(fh)
    except (OSError, ValueError):
        receipt = None
    out = read_draw(a.gpuclk, receipt, a.floor)
    print(json.dumps(out, sort_keys=True))
    return {"PASS": 0, "REFUSE": 1, "UNREAD": 2}[out["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
