#!/usr/bin/env python3
"""rdf_rss_sampler.py -- lane RDF's out-of-process memory sampler (bench/rdf/RDF-PREREG-AMENDMENT-2.md, 1; #2302).

Started by rdf_run.sh beside one segment's process, never inside it. Every ``--interval`` seconds (5 on a box) it reads
``/proc/<pid>/status`` and keeps the sample with the largest ``VmRSS``, with that sample's ``RssAnon``, ``RssFile`` and
``RssShmem`` (bytes). It reads the process's state and start time from ``/proc/<pid>/stat`` on every read and stops when
the process is gone: its files are missing, it has exited and waits to be reaped (state Z or X: its files remain, with no
memory lines), its status has no ``VmRSS``, or the id now names another process. Then it writes ``--out`` (REPORTING; no
rule reads it). On SIGTERM (the runner bounds it after the segment) it writes what it has and exits 0.

    python rdf_rss_sampler.py --pid PID --segment K --out DIR/seg<K>_rss_peak.json [--interval 5] [--proc /proc]
"""
import argparse
import json
import os
import signal
import sys
import time

FIELDS = ("VmHWM", "VmRSS", "RssAnon", "RssFile", "RssShmem")


def read_status(path):
    out = {}
    with open(path) as fh:
        for line in fh:
            key, _, rest = line.partition(":")
            if key in FIELDS:
                parts = rest.split()
                if len(parts) == 2 and parts[1] == "kB" and parts[0].isdigit():
                    out[key] = int(parts[0]) * 1024
    return out


def stat_fields(path):
    """(state, start time): fields 3 and 22 of /proc/<pid>/stat (after the parenthesised command, which may hold
    spaces)."""
    with open(path) as fh:
        text = fh.read()
    rest = text[text.rindex(")") + 2:].split()
    return rest[0], rest[19]


def new_record(pid, interval):
    return {"pid": pid, "interval_s": interval, "samples": 0, "peak": None, "last_vmhwm": None, "ended": None}


def sample(pid, interval, proc="/proc", clock=time.monotonic, sleep=time.sleep, max_samples=None, rec=None):
    base = os.path.join(proc, str(pid))
    rec = new_record(pid, interval) if rec is None else rec
    t0, ident = clock(), None
    while max_samples is None or rec["samples"] < max_samples:
        try:
            state, st = stat_fields(os.path.join(base, "stat"))
            if ident is None:
                ident = st
            elif st != ident:
                rec["ended"] = "pid reused"
                break
            if state in ("Z", "X"):
                rec["ended"] = "process exited"
                break
            s = read_status(os.path.join(base, "status"))
        except (OSError, ValueError, IndexError):
            rec["ended"] = "process gone"
            break
        if s.get("VmRSS") is None:                          # a process past its exit has no memory lines
            rec["ended"] = "process exited"
            break
        rec["samples"] += 1
        rec["last_vmhwm"] = s.get("VmHWM")
        if s.get("VmRSS") is not None and (rec["peak"] is None or s["VmRSS"] > rec["peak"]["VmRSS"]):
            rec["peak"] = {**{f: s.get(f) for f in FIELDS}, "t_s": round(clock() - t0, 1)}
        sleep(interval)
    if rec["ended"] is None:
        rec["ended"] = "sample cap"
    return rec


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--pid", type=int, required=True)
    p.add_argument("--segment", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--interval", type=float, default=5.0)
    p.add_argument("--proc", default="/proc")
    a = p.parse_args(argv)
    rec = new_record(a.pid, a.interval)
    rec["segment"] = a.segment

    def write():
        with open(a.out, "w") as fh:
            json.dump(rec, fh, sort_keys=True)
        print("RDF_RSS_PEAK " + json.dumps(rec, sort_keys=True), flush=True)

    def on_term(signum, frame):                             # the runner's bound: keep what was sampled, then go
        rec["ended"] = rec["ended"] or "terminated by the runner"
        write()
        os._exit(0)

    signal.signal(signal.SIGTERM, on_term)
    sample(a.pid, a.interval, a.proc, rec=rec)
    write()
    return 0


if __name__ == "__main__":
    sys.exit(main())
