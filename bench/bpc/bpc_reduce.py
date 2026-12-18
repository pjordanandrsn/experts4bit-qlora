#!/usr/bin/env python3
"""bpc_reduce.py -- lane BPC's reducer (bench/bpc/BPC-PREREG.md and BPC-PREREG-AMENDMENT-1.md, #2298).

Part A's verdicts recomputed from micro.json's repetitions and parsed traces (bpc_micro.analyse, the registered rule with
the trace cross-check), the copy-engine model they support and the Part B gate (A1 HELD and A3 HELD; Amendment 1, A1.1).
Part B, when the gate let it run: BPH's reducer's verdict of each process (S: the knob unset; C:
E4B_BACKWARD_PREFETCH_CHUNK_MB=16); Q1 from C, read only if C shows its pieces (n_device_records, A1.3); P5 (A1.2): BPH's
identity checks within each process, the flag-off probe arm as a cross-process control, and the flag-on arm's bytes equal
across the processes. Q2, Q4, the replication and the copy's implied GB/s are REPORTING.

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
P5_CONTROL, P5_ARM = "P1_off_1", "P1_on_1"   # BPH's deterministic probe at moe_group 1: flag off (knob unread), flag on
P5_TAGS = (P5_CONTROL, P5_ARM)
IDENTITY = ("P1", "P1x", "P4", "P1g_1", "P1g_4", "P1s_1", "P1s_4")   # BPH's own identity checks, per process
RECORDS_EXPECTED = 799                       # 47 prefetched layers x 17 extra copies at 16 MiB (Amendment 1, A1.3)
RECORDS_MIN = 400                            # the knob is effective iff the extra records are at least this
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
            "implied_gbps": M.implied_gbps(cop, micro.get("stack_bytes") or M.STACK_BYTES),
            **M.analyse(micro.get("reps") or [], comp, cop, micro.get("traces"))}


def probe_bytes(probe, tag):
    arm = ((probe or {}).get("arms") or {}).get(tag)
    if not arm or arm.get("error") or not arm.get("steps"):
        return None
    return [(s.get("losses_hex"), s.get("grad_sha")) for s in arm["steps"]]


def p5(verdict_s, verdict_c, probe_s, probe_c):
    """Amendment 1, A1.2. Within each process BPH's identity checks: any FALSIFIED, P5 FALSIFIED; any missing or not
    HELD, UNTESTED. Then the flag-off arm across processes (the control): missing or different, UNTESTED. Then the flag-on
    arm: different, FALSIFIED; equal, HELD."""
    within = {}
    for p, v in (("S", verdict_s), ("C", verdict_c)):
        for k in IDENTITY:
            within[f"{p}.{k}"] = (((v or {}).get(k) or {}).get("verdict")) or "MISSING"
    cross = {}
    for tag in P5_TAGS:
        a, b = probe_bytes(probe_s, tag), probe_bytes(probe_c, tag)
        cross[tag] = "MISSING" if a is None or b is None else ("SAME" if a == b else "DIFFERENT")
    out = {"within": within, "cross": cross}
    if "FALSIFIED" in within.values():
        out["verdict"] = "FALSIFIED"
        out["why"] = "a BPH identity check FALSIFIED: " + ", ".join(k for k, x in within.items() if x == "FALSIFIED")
    elif any(x != "HELD" for x in within.values()):
        out["verdict"] = "UNTESTED"
        out["why"] = "a BPH identity check not HELD: " + ", ".join(f"{k}={x}" for k, x in within.items() if x != "HELD")
    elif cross[P5_CONTROL] != "SAME":
        out["verdict"] = "UNTESTED (cross-process control)"
        out["why"] = f"{P5_CONTROL} (flag off, the knob unread) is {cross[P5_CONTROL]} across S and C"
    elif cross[P5_ARM] == "MISSING":
        out["verdict"] = "UNTESTED"
        out["why"] = f"{P5_ARM} missing in a process"
    else:
        out["verdict"] = "HELD" if cross[P5_ARM] == "SAME" else "FALSIFIED"
    return out


def records(busy, arm):
    return (((busy or {}).get("arms") or {}).get(arm) or {}).get("n_device_records")


def knob_effective(busy_s, busy_c):
    """Amendment 1, A1.3: (C.on1 - C.off1) - (S.on1 - S.off1) device records, at least RECORDS_MIN."""
    vals = {f"{p}.{a}": records(b, a) for p, b in (("S", busy_s), ("C", busy_c)) for a in ("off1", "on1")}
    if any(v is None for v in vals.values()):
        return {"effective": None, "delta": None, "records": vals, "expected": RECORDS_EXPECTED, "min": RECORDS_MIN}
    d = (vals["C.on1"] - vals["C.off1"]) - (vals["S.on1"] - vals["S.off1"])
    return {"effective": d >= RECORDS_MIN, "delta": d, "records": vals, "expected": RECORDS_EXPECTED, "min": RECORDS_MIN}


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
    if A["status"] == "READ":
        G = M.gate({a: A[a] for a in M.ARMS})
    else:
        G = {"run": False, "why": f"Part A gate closed: Part A {A['status']}", "model": None}
    proc = {}
    for p in ("S", "C"):
        proc[p] = {"verdict": _read(os.path.join(d, p, "verdict.json")), "probe": _read(os.path.join(d, p, "probe.json")),
                   "busy": _read(os.path.join(d, p, "busy.json")), "env": _env(os.path.join(d, p, "env.txt"))}
    ran = {p: any(proc[p][k] is not None for k in ("verdict", "probe", "busy", "env")) for p in ("S", "C")}
    # the knob as each process saw it: unset in S, 16 in C (the runner's dump of the process's environment)
    if proc["S"]["env"] is not None and proc["S"]["env"].get(CHUNK_ENV):
        reasons.append(f"process S ran with {CHUNK_ENV}={proc['S']['env'][CHUNK_ENV]}")
    if proc["C"]["env"] is not None and proc["C"]["env"].get(CHUNK_ENV) != CHUNK_C:
        reasons.append(f"process C ran with {CHUNK_ENV}={proc['C']['env'].get(CHUNK_ENV)!r}, registered {CHUNK_C}")
    for p in ("S", "C"):
        if proc[p]["verdict"] is not None and proc[p]["env"] is None:
            reasons.append(f"process {p} ran but its environment record (env.txt) is missing")
    if not G["run"] and (ran["S"] or ran["C"]) and A["status"] == "READ":
        reasons.append("Part B ran though the Part A gate was closed")
    smoke = A.get("status") == "SMOKE" or any(((proc[p]["probe"] or {}).get("smoke")) for p in ("S", "C"))
    if smoke:
        reasons.append("a smoke rehearsal, never a reading")
    vc = proc["C"]["verdict"] or {}
    vs = proc["S"]["verdict"] or {}
    K = knob_effective(proc["S"]["busy"], proc["C"]["busy"])
    if not G["run"]:
        q1 = {"verdict": "NOT RUN (Part A gate)", "why": G["why"]}
        P5 = {"verdict": "NOT RUN (Part A gate)", "why": G["why"]}
    else:
        if not vc:
            q1 = {"verdict": "UNTESTED (missing process)", "why": "no verdict from process C"}
        elif vc.get("verdict") != "VALID":
            q1 = {"verdict": f"UNTESTED (process C {vc.get('verdict')})", "reasons": vc.get("reasons")}
        elif K["effective"] is not True:
            q1 = {"verdict": "UNTESTED (knob not effective)",
                  "why": f"extra device records {K['delta']} (at least {RECORDS_MIN}; {RECORDS_EXPECTED} expected)"}
        else:
            q1 = dict(vc.get("Q1") or {"verdict": "UNTESTED"})
        P5 = p5(vs or None, vc or None, proc["S"]["probe"], proc["C"]["probe"])
    out = {
        "lane": "BPC",
        "verdict": "VOID" if reasons else "READ",
        "reasons": reasons,
        "A": A,
        "gate": G,
        "model": G["model"],
        "Q1": q1,
        "P5": P5,
        "reporting": {
            "pieces_shown": K,
            "implied_gbps": A.get("implied_gbps"),
            "e2_minus_s1_ms": {a: M._median([r["e2_minus_s1_ms"] for r in (micro or {}).get("reps") or []
                                              if r.get("arm") == a and r.get("e2_minus_s1_ms") is not None])
                               for a in M.ARMS},
            "Q4_C": vc.get("Q4"),
            "Q2_C": busy_delta(proc["C"]["busy"]),
            "replication_S": {k: vs.get(k) for k in ("verdict", "Q1", "Q4")},
            "process_verdicts": {"S": vs.get("verdict"), "C": vc.get("verdict")},
            "host_class": {p: ((proc[p]["verdict"] or {}).get("busy") or {}).get("class") for p in ("S", "C")},
            "a1_caveat": ("A1 FALSIFIED: the lane may not attribute anything to the copy engine"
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
            reps += [{"arm": "A1", "remaining_ms": 5.0, "wait_ms": a1w, "span_ms": 30.0, "piece_ms": 6.0,
                      "e2_minus_s1_ms": 0.02},
                     {"arm": "A2", "remaining_ms": 5.0, "wait_ms": 0.0, "span_ms": 25.5, "piece_ms": 6.0},
                     {"arm": "A3", "remaining_ms": 5.0, "wait_ms": a3w, "span_ms": 26.0, "piece_ms": 6 / 21}]
        return {"reps": reps, "compute": [25.0] * 20, "copy": [6.0] * 20, "k": 40, "smoke": smoke,
                "stack_bytes": M.STACK_BYTES}

    def probe(off="x", on="x"):
        return {"arms": {P5_CONTROL: {"steps": [{"losses_hex": [off], "grad_sha": off}]},
                         P5_ARM: {"steps": [{"losses_hex": [on], "grad_sha": on}]}}}

    def bv(q1="LICENSED", **over):
        v = {"verdict": "VALID", "Q1": {"verdict": q1}, "Q4": {"verdict": "NO_GAIN"},
             **{k: {"verdict": "HELD"} for k in IDENTITY}}
        for k, x in over.items():
            v[k] = None if x is None else {"verdict": x}
        return v

    def busy(off, on, b_off=1.46, b_on=1.20):
        return {"arms": {"off1": {"busy_s": b_off, "n_device_records": off},
                         "on1": {"busy_s": b_on, "n_device_records": on}}}

    BS, BC = busy(52549, 52549), busy(52549, 52549 + 799)

    def write(d, mic, vS, vC, pS, pC, envS="", envC=f"{CHUNK_ENV}=16\n", bS=BS, bC=BC, partb=True):
        json.dump(mic, open(os.path.join(d, "micro.json"), "w"))
        if not partb:
            return
        for p, v, pr, e, b in (("S", vS, pS, envS, bS), ("C", vC, pC, envC, bC)):
            os.makedirs(os.path.join(d, p), exist_ok=True)
            for name, obj in (("verdict", v), ("probe", pr), ("busy", b)):
                if obj is not None:
                    json.dump(obj, open(os.path.join(d, p, f"{name}.json"), "w"))
            open(os.path.join(d, p, "env.txt"), "w").write(e)

    def run(**kw):
        with tempfile.TemporaryDirectory() as d:
            args = dict(mic=micro(4.9, 0.3), vS=bv("NO_GAIN"), vC=bv(), pS=probe(), pC=probe())
            args.update(kw)
            write(d, **args)
            return reduce(d)

    v = run()                                                        # everything as registered
    assert v["verdict"] == "READ" and v["gate"]["run"] and v["model"] == "H1b", v
    assert v["Q1"]["verdict"] == "LICENSED" and v["P5"]["verdict"] == "HELD", (v["Q1"], v["P5"])
    assert [v["A"][a]["verdict"] for a in M.GATED] == ["HELD", "HELD", "HELD"]
    assert abs(v["reporting"]["Q2_C"]["delta_s"] + 0.26) < 1e-9 and v["reporting"]["Q2_C"]["direction_met"]
    assert v["reporting"]["pieces_shown"]["delta"] == 799 and v["reporting"]["e2_minus_s1_ms"]["A1"] == 0.02
    assert abs(v["reporting"]["implied_gbps"] - M.STACK_BYTES / 6e6) < 1e-9
    n += 1
    # the gate closed (A1 HELD, A3 FALSIFIED: the single FIFO): Part B not run, Q1 and P5 NOT RUN, a reading
    with tempfile.TemporaryDirectory() as d:
        write(d, micro(4.9, 4.5), None, None, None, None, partb=False)
        v = reduce(d)
        assert v["verdict"] == "READ" and not v["gate"]["run"] and v["model"] == "H1-FIFO", v
        assert v["Q1"]["verdict"] == v["P5"]["verdict"] == "NOT RUN (Part A gate)"
    n += 1
    v = run(mic=micro(4.9, 4.5))                                    # Part B ran though the gate was closed
    assert v["verdict"] == "VOID" and any("gate was closed" in r for r in v["reasons"])
    n += 1
    # P5: BPH's identity checks within each process (BLOCKER 1)
    v = run(vC=bv(P1g_4="FALSIFIED"))
    assert v["P5"]["verdict"] == "FALSIFIED" and "C.P1g_4" in v["P5"]["why"], v["P5"]
    n += 1
    v = run(vS=bv("NO_GAIN", P1s_1="UNTESTED"))
    assert v["P5"]["verdict"] == "UNTESTED" and "S.P1s_1=UNTESTED" in v["P5"]["why"], v["P5"]
    v = run(vS=bv("NO_GAIN", P4=None))
    assert v["P5"]["verdict"] == "UNTESTED" and "S.P4=MISSING" in v["P5"]["why"], v["P5"]
    n += 1
    # P5: the cross-process control (MAJOR 2), then the arm under test
    v = run(pC=probe(off="y", on="y"))
    assert v["P5"]["verdict"] == "UNTESTED (cross-process control)", v["P5"]
    v = run(pC=probe(off="x", on="y"))
    assert v["P5"]["verdict"] == "FALSIFIED" and v["P5"]["cross"] == {P5_CONTROL: "SAME", P5_ARM: "DIFFERENT"}
    v = run(pC={"arms": {P5_CONTROL: {"steps": [{"losses_hex": ["x"], "grad_sha": "x"}]}}})
    assert v["P5"]["verdict"] == "UNTESTED"
    n += 1
    # the knob shown by the records (MAJOR 3)
    v = run(bC=busy(52549, 52549))
    assert v["Q1"]["verdict"] == "UNTESTED (knob not effective)" and v["reporting"]["pieces_shown"]["delta"] == 0
    v = run(bC=busy(52549, 52549 + 399))
    assert v["Q1"]["verdict"] == "UNTESTED (knob not effective)"
    v = run(bC=busy(52549, 52549 + 400))
    assert v["Q1"]["verdict"] == "LICENSED"
    v = run(bC=None)
    assert v["Q1"]["verdict"] == "UNTESTED (knob not effective)" and v["reporting"]["pieces_shown"]["delta"] is None
    n += 1
    # C missing; C not VALID
    v = run(vC=None, pC=None, bC=None)
    assert v["Q1"]["verdict"].startswith("UNTESTED (missing") and v["P5"]["verdict"] == "UNTESTED"
    v = run(vC={"verdict": "VOID", "reasons": ["x"]})
    assert v["Q1"]["verdict"] == "UNTESTED (process C VOID)"
    n += 1
    # the knob wrong in either process, an environment record missing, a smoke rehearsal: VOID
    assert run(envC=f"{CHUNK_ENV}=8\n")["verdict"] == "VOID"
    assert run(envS=f"{CHUNK_ENV}=16\n")["verdict"] == "VOID"
    v = run(mic=micro(4.9, 0.3, smoke=True))
    assert v["verdict"] == "VOID" and v["A"]["A1"]["verdict"] == "VOID"
    with tempfile.TemporaryDirectory() as d:
        write(d, micro(4.9, 0.3), bv("NO_GAIN"), bv(), probe(), probe())
        os.remove(os.path.join(d, "C", "env.txt"))
        assert reduce(d)["verdict"] == "VOID"
    n += 1
    # A1 FALSIFIED: the gate closes, no model, the caveat recorded
    with tempfile.TemporaryDirectory() as d:
        write(d, micro(0.5, 0.3), None, None, None, None, partb=False)
        v = reduce(d)
        assert v["A"]["A1"]["verdict"] == "FALSIFIED" and v["model"] is None and not v["gate"]["run"]
        assert v["Q1"]["verdict"] == "NOT RUN (Part A gate)" and v["reporting"]["a1_caveat"]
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
