#!/usr/bin/env python3
"""bpc_reduce.py -- lane BPC's reducer (bench/bpc/BPC-PREREG.md, #2298): Part A's verdicts recomputed from micro.json's
repetitions (bpc_micro.analyse, the registered rule), Part B from BPH's reducer's verdict of each process (S: the knob
unset; C: E4B_BACKWARD_PREFETCH_CHUNK_MB=16), the mechanism gate on Q1, Q2 and the replication (REPORTING), and P5: the
bytes of the deterministic probe's moe_group 1 arms, equal across the two processes.

    python bpc_reduce.py --dir DIR --out verdict.json      # DIR holds micro.json, S/ and C/
    python bpc_reduce.py --self-test
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import bpc_micro as M  # noqa: E402

CHUNK_ENV = "E4B_BACKWARD_PREFETCH_CHUNK_MB"
CHUNK_C = "16"
P5_TAGS = ("P1_off_1", "P1_on_1")            # BPH's deterministic probe at moe_group 1
Q2_DIRECTION_S = -0.10                       # registered direction: busy_s(on1) - busy_s(off1) <= -0.10 s


def _read(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _env(path):
    """KEY=VALUE lines the runner dumped for a process; None if the file is missing."""
    try:
        with open(path) as f:
            return dict(ln.rstrip("\n").split("=", 1) for ln in f if "=" in ln)
    except OSError:
        return None


def part_a(micro):
    if micro is None:
        return {"status": "MISSING", **{a: {"verdict": "UNTESTED"} for a in M.ARMS}}
    if micro.get("smoke"):
        return {"status": "SMOKE", **{a: {"verdict": "VOID"} for a in M.ARMS}}
    comp = M._median(micro.get("compute") or [])
    cop = M._median(micro.get("copy") or [])
    return {"status": "READ", "compute_ms": comp, "copy_ms": cop, "k": micro.get("k"),
            **M.analyse(micro.get("reps") or [], comp, cop)}


def probe_bytes(probe, tag):
    arm = ((probe or {}).get("arms") or {}).get(tag)
    if not arm or arm.get("error") or not arm.get("steps"):
        return None
    return [(s.get("losses_hex"), s.get("grad_sha")) for s in arm["steps"]]


def p5(probe_s, probe_c):
    out = {}
    for tag in P5_TAGS:
        a, b = probe_bytes(probe_s, tag), probe_bytes(probe_c, tag)
        out[tag] = "UNTESTED" if a is None or b is None else ("HELD" if a == b else "FALSIFIED")
    vals = set(out.values())
    verdict = "FALSIFIED" if "FALSIFIED" in vals else ("UNTESTED" if "UNTESTED" in vals else "HELD")
    return {"verdict": verdict, "arms": out}


def busy_delta(busy):
    arms = (busy or {}).get("arms") or {}
    on, off = (arms.get("on1") or {}).get("busy_s"), (arms.get("off1") or {}).get("busy_s")
    if on is None or off is None:
        return {"delta_s": None, "direction_met": None}
    d = on - off
    return {"delta_s": d, "direction": Q2_DIRECTION_S, "direction_met": d <= Q2_DIRECTION_S}


def reduce(d):
    reasons = []
    micro = _read(os.path.join(d, "micro.json"))
    A = part_a(micro)
    proc = {}
    for p in ("S", "C"):
        proc[p] = {"verdict": _read(os.path.join(d, p, "verdict.json")), "probe": _read(os.path.join(d, p, "probe.json")),
                   "busy": _read(os.path.join(d, p, "busy.json")), "env": _env(os.path.join(d, p, "env.txt"))}
    # the knob as each process saw it: unset in S, 16 in C (the runner's dump of the process's environment)
    if proc["S"]["env"] is not None and proc["S"]["env"].get(CHUNK_ENV):
        reasons.append(f"process S ran with {CHUNK_ENV}={proc['S']['env'][CHUNK_ENV]}")
    if proc["C"]["env"] is not None and proc["C"]["env"].get(CHUNK_ENV) != CHUNK_C:
        reasons.append(f"process C ran with {CHUNK_ENV}={proc['C']['env'].get(CHUNK_ENV)!r}, registered {CHUNK_C}")
    for p in ("S", "C"):
        if proc[p]["verdict"] is not None and proc[p]["env"] is None:
            reasons.append(f"process {p} ran but its environment record (env.txt) is missing")
    smoke = A.get("status") == "SMOKE" or any(
        ((proc[p]["probe"] or {}).get("smoke")) for p in ("S", "C"))
    if smoke:
        reasons.append("a smoke rehearsal, never a reading")
    vc = proc["C"]["verdict"] or {}
    vs = proc["S"]["verdict"] or {}
    if A["A3"]["verdict"] == "FALSIFIED":
        q1 = {"verdict": "UNTESTED (mechanism)", "why": "A3 FALSIFIED: the copy engine did not let the upload in between pieces"}
    elif not vc:
        q1 = {"verdict": "UNTESTED (missing process)", "why": "no verdict from process C"}
    elif vc.get("verdict") != "VALID":
        q1 = {"verdict": f"UNTESTED (process C {vc.get('verdict')})", "reasons": vc.get("reasons")}
    else:
        q1 = dict(vc.get("Q1") or {"verdict": "UNTESTED"})
    out = {
        "lane": "BPC",
        "verdict": "VOID" if (reasons) else "READ",
        "reasons": reasons,
        "A": A,
        "Q1": q1,
        "P5": p5(proc["S"]["probe"], proc["C"]["probe"]),
        "reporting": {
            "Q4_C": vc.get("Q4"),
            "Q2_C": busy_delta(proc["C"]["busy"]),
            "replication_S": {k: vs.get(k) for k in ("verdict", "Q1", "Q4")},
            "process_verdicts": {"S": vs.get("verdict"), "C": vc.get("verdict")},
            "host_class": {p: ((proc[p]["verdict"] or {}).get("busy") or {}).get("class") for p in ("S", "C")},
            "a1_caveat": ("A1 FALSIFIED: the lane may not attribute Q1 to the copy engine"
                          if A["A1"]["verdict"] == "FALSIFIED" else None),
        },
    }
    return out


def self_test():
    import tempfile
    n = 0

    def micro(a1w, a3w, smoke=False):
        reps = []
        for r in range(20):
            reps += [{"arm": "A1", "remaining_ms": 5.0, "wait_ms": a1w, "span_ms": 30.0, "piece_ms": 6.0},
                     {"arm": "A2", "remaining_ms": 5.0, "wait_ms": 0.0, "span_ms": 25.5, "piece_ms": 6.0},
                     {"arm": "A3", "remaining_ms": 5.0, "wait_ms": a3w, "span_ms": 26.0, "piece_ms": 6 / 21}]
        return {"reps": reps, "compute": [25.0] * 20, "copy": [6.0] * 20, "k": 40, "smoke": smoke}

    def probe(h):
        return {"arms": {t: {"steps": [{"losses_hex": [h], "grad_sha": h + t}]} for t in P5_TAGS}}

    def write(d, mic, vS, vC, pS, pC, envS="", envC=f"{CHUNK_ENV}=16\n", bC=None):
        json.dump(mic, open(os.path.join(d, "micro.json"), "w"))
        for p, v, pr, e in (("S", vS, pS, envS), ("C", vC, pC, envC)):
            os.makedirs(os.path.join(d, p), exist_ok=True)
            if v is not None:
                json.dump(v, open(os.path.join(d, p, "verdict.json"), "w"))
            if pr is not None:
                json.dump(pr, open(os.path.join(d, p, "probe.json"), "w"))
            open(os.path.join(d, p, "env.txt"), "w").write(e)
        if bC is not None:
            json.dump(bC, open(os.path.join(d, "C", "busy.json"), "w"))

    valid = {"verdict": "VALID", "Q1": {"S": {"a": 1.08, "b": 1.07}, "verdict": "LICENSED"}, "Q4": {"verdict": "NO_GAIN"}}
    busy = {"arms": {"off1": {"busy_s": 1.46}, "on1": {"busy_s": 1.20}}}
    with tempfile.TemporaryDirectory() as d:
        write(d, micro(4.9, 0.3), {"verdict": "VALID", "Q1": {"verdict": "NO_GAIN"}}, valid, probe("x"), probe("x"), bC=busy)
        v = reduce(d)
        assert v["verdict"] == "READ" and v["Q1"]["verdict"] == "LICENSED" and v["P5"]["verdict"] == "HELD", v
        assert [v["A"][a]["verdict"] for a in M.ARMS] == ["HELD", "HELD", "HELD"]
        assert abs(v["reporting"]["Q2_C"]["delta_s"] + 0.26) < 1e-9 and v["reporting"]["Q2_C"]["direction_met"]
    n += 1
    with tempfile.TemporaryDirectory() as d:                         # the mechanism gate
        write(d, micro(4.9, 4.5), valid, valid, probe("x"), probe("x"))
        v = reduce(d)
        assert v["A"]["A3"]["verdict"] == "FALSIFIED" and v["Q1"]["verdict"] == "UNTESTED (mechanism)", v["Q1"]
    n += 1
    with tempfile.TemporaryDirectory() as d:                         # bytes differ across the processes
        write(d, micro(4.9, 0.3), valid, valid, probe("x"), probe("y"))
        assert reduce(d)["P5"]["verdict"] == "FALSIFIED"
    n += 1
    with tempfile.TemporaryDirectory() as d:                         # C missing; C not VALID
        write(d, micro(4.9, 0.3), valid, None, probe("x"), None)
        v = reduce(d)
        assert v["Q1"]["verdict"].startswith("UNTESTED (missing") and v["P5"]["verdict"] == "UNTESTED"
    with tempfile.TemporaryDirectory() as d:
        write(d, micro(4.9, 0.3), valid, {"verdict": "VOID", "reasons": ["x"]}, probe("x"), probe("x"))
        assert reduce(d)["Q1"]["verdict"] == "UNTESTED (process C VOID)"
    n += 1
    with tempfile.TemporaryDirectory() as d:                         # the knob wrong in either process: VOID
        write(d, micro(4.9, 0.3), valid, valid, probe("x"), probe("x"), envC=f"{CHUNK_ENV}=8\n")
        assert reduce(d)["verdict"] == "VOID"
    with tempfile.TemporaryDirectory() as d:
        write(d, micro(4.9, 0.3), valid, valid, probe("x"), probe("x"), envS=f"{CHUNK_ENV}=16\n")
        assert reduce(d)["verdict"] == "VOID"
    with tempfile.TemporaryDirectory() as d:                         # a smoke rehearsal is never a reading
        write(d, micro(4.9, 0.3, smoke=True), valid, valid, probe("x"), probe("x"))
        v = reduce(d)
        assert v["verdict"] == "VOID" and v["A"]["A1"]["verdict"] == "VOID"
    with tempfile.TemporaryDirectory() as d:
        write(d, micro(4.9, 0.3), valid, valid, probe("x"), probe("x"))
        os.remove(os.path.join(d, "C", "env.txt"))
        assert reduce(d)["verdict"] == "VOID"
    n += 1
    with tempfile.TemporaryDirectory() as d:                         # A1 FALSIFIED: Q1 read, attribution flagged
        write(d, micro(0.5, 0.3), valid, valid, probe("x"), probe("x"))
        v = reduce(d)
        assert v["A"]["A1"]["verdict"] == "FALSIFIED" and v["Q1"]["verdict"] == "LICENSED"
        assert v["reporting"]["a1_caveat"]
    n += 1
    print(f"bpc_reduce self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dir")
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    try:
        v = reduce(a.dir)
    except Exception as e:                                           # fail closed: a reader error is VOID, with its reason
        v = {"lane": "BPC", "verdict": "VOID", "reasons": [f"reducer error: {type(e).__name__}: {str(e)[:300]}"]}
    with open(a.out, "w") as f:
        json.dump(v, f, indent=1)
    show = {k: v.get(k) for k in ("verdict", "reasons")}
    show["A"] = {arm: (v.get("A") or {}).get(arm, {}).get("verdict") for arm in M.ARMS}
    show["Q1"] = (v.get("Q1") or {}).get("verdict")
    show["P5"] = (v.get("P5") or {}).get("verdict")
    print("BPC_VERDICT " + json.dumps(show), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
