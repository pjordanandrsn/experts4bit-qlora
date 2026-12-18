#!/usr/bin/env python3
"""bpc_micro.py -- lane BPC, Part A (bench/bpc/BPC-PREREG.md, #2298): does a small pinned upload on the compute stream wait
for a large host-to-device copy issued earlier on a side stream, and do pieces bound that wait?

No model. One 339,738,624 B pinned host buffer (one layer's expert stack) and its device destination, a 512 B pinned
upload, and bf16 4096 x 4096 matmuls on the compute stream. Every repetition is timed by CUDA events on both streams:

  side stream:    s0, the big copy (whole, or in 16 MiB pieces through engines/offload.py's own _copy_in_pieces), s1
  compute stream: e0, one matmul, e1, [the tiny upload], e2, k - 1 matmuls, e3

Arms A1 (whole copy + upload), A2 (whole copy, no upload), A3 (pieces + upload), and (Amendment 1, REPORTING) A1k and
A3k, as A1 and A3 with a 64 KiB upload; baselines: the matmuls alone and the copy alone. Three warm-up rounds, then 20
rounds, each round's arm order rotated. Then three profiled repetitions per arm, whose memcpy records (told apart by byte
count) are the trace cross-check (Amendment 1, A1.4). ``analyse`` is the registered rule and ``gate`` the Part B gate
(A1.1), both pure; the reducer recomputes them from the repetitions and the parsed traces. Writes ``micro.json`` (and the
chrome traces ``trace_<arm>_<i>.json``).

    python bpc_micro.py --outdir DIR [--rounds 20] [--warm 3] [--smoke]
    python bpc_micro.py --gate DIR/micro.json     # exit 0: Part B runs; 1: it does not (the reason on stdout)
    python bpc_micro.py --self-test
"""
import argparse
import json
import math
import os
import statistics as st
import sys

STACK_BYTES = 339_738_624          # one layer's experts (P140's "Bytes"; BPF-PREREG.md)
TINY_INTS = 128                    # 512 B of int32
TINY_K_INTS = 16384                # 64 KiB of int32 (the k arms; Amendment 1, A1.4)
PIECE_MB = 16
MM = 4096
ROUNDS, WARM = 20, 3
MIN_REMAINING_MS = 1.0
ARMS = ("A1", "A2", "A3", "A1k", "A3k")
GATED = ("A1", "A2", "A3")         # the registered arms; A1k and A3k are REPORTING (Amendment 1, A1.4)
RULE = {"A1": "A1", "A2": "A2", "A3": "A3", "A1k": "A1", "A3k": "A3"}      # which arm's bars an arm is read by
PIECED = ("A3", "A3k")
UPLOAD_INTS = {"A1": TINY_INTS, "A2": 0, "A3": TINY_INTS, "A1k": TINY_K_INTS, "A3k": TINY_K_INTS}
REPORT_KEYS = ("remaining_ms", "wait_ms", "span_ms", "copy_ms", "piece_ms", "e2_minus_s1_ms")
TRACE_REPS = 3
TRACE_TOL_MS = 0.05                # A1: the upload may start this much before the whole copy's recorded end


def pieces_of(nbytes, piece_bytes):
    return max(1, math.ceil(nbytes / piece_bytes)) if piece_bytes else 1


def _median(xs):
    return st.median(xs) if xs else None


def trace_check(arm, parsed):
    """Amendment 1, A1.4: does one profiled repetition's trace agree with the arm's mechanism? ``parsed``: {"tiny": [start,
    end] or None, "big": [[start, end], ...]} in ms (the upload's record, and the whole copy's or the pieces' records).
    Returns "agree", "disagree", or None (nothing to read: an arm with no upload, or a record missing)."""
    if RULE.get(arm) not in ("A1", "A3") or not parsed or not parsed.get("tiny") or not parsed.get("big"):
        return None
    ts = parsed["tiny"][0]
    big = sorted(parsed["big"])
    if RULE[arm] == "A1":
        return "agree" if ts >= max(e for _, e in big) - TRACE_TOL_MS else "disagree"
    between = any(e <= ts for _, e in big) and any(s >= ts for s, _ in big)
    return "agree" if between else "disagree"


def analyse(reps, compute_ms, copy_ms, traces=None):
    """The registered rule (with Amendment 1). ``reps``: dicts with arm, remaining_ms, wait_ms, span_ms, piece_ms.
    ``compute_ms`` and ``copy_ms``: the baselines' medians. ``traces``: {arm: [parsed, ...]} (A1.4): an arm read HELD whose
    every profiled repetition (three) disagrees reads UNTESTED (instrument disagreement). Returns {arm: {...medians, "kept",
    "dropped", "verdict", "traces"}}."""
    traces = traces or {}
    out = {}
    for arm in ARMS:
        rs = [r for r in reps if r["arm"] == arm]
        kept = [r for r in rs if r["remaining_ms"] >= MIN_REMAINING_MS]
        m = {k: _median([r[k] for r in kept]) for k in ("remaining_ms", "wait_ms", "span_ms", "piece_ms")}
        rec = {"n": len(rs), "kept": len(kept), "dropped": len(rs) - len(kept), **m}
        if not rs or len(kept) * 2 < len(rs) or compute_ms is None or copy_ms is None:
            rec["verdict"] = "UNTESTED"
        elif RULE[arm] == "A1":
            w, rem = m["wait_ms"], m["remaining_ms"]
            rec["verdict"] = "HELD" if w >= 0.8 * rem else ("FALSIFIED" if w <= 0.2 * rem else "INCONCLUSIVE")
        elif RULE[arm] == "A2":
            extra = m["span_ms"] - compute_ms
            rec["extra_ms"] = extra
            rec["verdict"] = ("HELD" if extra <= 0.25 * copy_ms else
                              ("FALSIFIED" if extra >= 0.75 * copy_ms else "INCONCLUSIVE"))
        else:
            w, rem, piece = m["wait_ms"], m["remaining_ms"], m["piece_ms"]
            rec["verdict"] = ("HELD" if w <= piece + 0.5 else ("FALSIFIED" if w >= 0.8 * rem else "INCONCLUSIVE"))
        checks = [trace_check(arm, x) for x in (traces.get(arm) or [])]
        rec["traces"] = checks
        if rec["verdict"] == "HELD" and len(checks) == TRACE_REPS and all(c == "disagree" for c in checks):
            rec["verdict"] = "UNTESTED (instrument disagreement)"
        out[arm] = rec
    return out


def model_of(analysis):
    """Amendment 1, A1.1: the copy-engine model Part A supports, or None."""
    a1, a3 = analysis["A1"]["verdict"], analysis["A3"]["verdict"]
    if a1 != "HELD":
        return None
    return {"HELD": "H1b", "FALSIFIED": "H1-FIFO"}.get(a3)


def gate(analysis):
    """Amendment 1, A1.1: Part B runs only if A1 HELD and A3 HELD. Returns {"run": bool, "why": str, "model": ...}."""
    a1, a3 = analysis["A1"]["verdict"], analysis["A3"]["verdict"]
    run = a1 == "HELD" and a3 == "HELD"
    why = "A1 HELD and A3 HELD" if run else f"Part A gate closed: A1 {a1}, A3 {a3} (Part B runs only on A1 HELD and A3 HELD)"
    return {"run": run, "why": why, "model": model_of(analysis)}


def implied_gbps(copy_ms, nbytes=STACK_BYTES):
    """REPORTING (Amendment 1, A1.4): the copy's rate in GB/s (10^9 B/s)."""
    return nbytes / (copy_ms * 1e6) if copy_ms else None


def parse_trace(path, arm):
    """The memcpy records of one chrome trace (torch.profiler, CUDA activity), told apart by byte count: the upload, and
    the whole copy or the pieces. Times in ms. Returns {"tiny": [s, e] or None, "big": [[s, e], ...]} or None."""
    with open(path) as f:
        evs = json.load(f).get("traceEvents") or []
    tiny_b = UPLOAD_INTS[arm] * 4
    piece_b = PIECE_MB << 20
    big_sizes = {piece_b, STACK_BYTES - (pieces_of(STACK_BYTES, piece_b) - 1) * piece_b} if arm in PIECED else {STACK_BYTES}
    tiny, big = None, []
    for e in evs:
        args = e.get("args") or {}
        if e.get("ph") != "X" or "bytes" not in args or not str(e.get("name", "")).startswith("Memcpy"):
            continue
        s = float(e["ts"]) / 1000.0
        iv = [s, s + float(e.get("dur", 0)) / 1000.0]
        if int(args["bytes"]) == tiny_b and tiny is None:
            tiny = iv
        elif int(args["bytes"]) in big_sizes:
            big.append(iv)
    return {"tiny": tiny, "big": big} if big else None


def rotation(r):
    """The arms' order in round ``r``: ARMS rotated by r."""
    i = r % len(ARMS)
    return list(ARMS[i:] + ARMS[:i])


# --------------------------------------------------------------------------------------------------------- the device --
def _measure(outdir, rounds, warm):
    import torch

    from experts4bit_qlora.engines.offload import _copy_in_pieces

    dev = torch.device("cuda")
    src = torch.empty(STACK_BYTES, dtype=torch.uint8).pin_memory()
    src.copy_(torch.randint(0, 256, (STACK_BYTES,), dtype=torch.uint8))
    dst = torch.empty(STACK_BYTES, dtype=torch.uint8, device=dev)
    tinies = {n: torch.arange(n, dtype=torch.int32).pin_memory() for n in set(UPLOAD_INTS.values()) if n}
    a = torch.randn(MM, MM, device=dev, dtype=torch.bfloat16)
    b = torch.randn(MM, MM, device=dev, dtype=torch.bfloat16)
    c = torch.empty(MM, MM, device=dev, dtype=torch.bfloat16)
    side = torch.cuda.Stream()
    piece_bytes = PIECE_MB << 20

    def ev():
        return torch.cuda.Event(enable_timing=True)

    def copy(pieced):
        if pieced:
            _copy_in_pieces(dst, src, piece_bytes)
        else:
            dst.copy_(src, non_blocking=True)

    def matmuls(n):
        for _ in range(n):
            torch.matmul(a, b, out=c)

    def baseline_compute(k):
        torch.cuda.synchronize()
        e0, e3 = ev(), ev()
        e0.record()
        matmuls(k)
        e3.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e3)

    def baseline_copy():
        torch.cuda.synchronize()
        s0, s1 = ev(), ev()
        with torch.cuda.stream(side):
            s0.record(side)
            copy(False)
            s1.record(side)
        torch.cuda.synchronize()
        return s0.elapsed_time(s1)

    def rep(arm, k):
        pieced, upload = arm in PIECED, UPLOAD_INTS[arm]
        torch.cuda.synchronize()
        s0, s1, e0, e1, e2, e3 = ev(), ev(), ev(), ev(), ev(), ev()
        with torch.cuda.stream(side):
            s0.record(side)
            copy(pieced)
            s1.record(side)
        e0.record()
        matmuls(1)
        e1.record()
        if upload:
            tinies[upload].to(dev, non_blocking=True)
        e2.record()
        matmuls(k - 1)
        e3.record()
        torch.cuda.synchronize()
        copy_ms = s0.elapsed_time(s1)
        n_pieces = pieces_of(STACK_BYTES, piece_bytes) if pieced else 1
        return {"arm": arm, "remaining_ms": e1.elapsed_time(s1), "wait_ms": e1.elapsed_time(e2),
                "span_ms": e0.elapsed_time(e3), "copy_ms": copy_ms, "pieces": n_pieces, "piece_ms": copy_ms / n_pieces,
                "e2_minus_s1_ms": s1.elapsed_time(e2)}        # signed: the upload's completion against the copy's end

    # calibration: k so the matmuls alone take >= 2.5 x the copy and >= 10 ms
    for _ in range(3):
        baseline_copy()
        baseline_compute(10)
    per_mm = baseline_compute(10) / 10
    copy_cal = st.median([baseline_copy() for _ in range(3)])
    k = max(2, math.ceil(10.0 / per_mm), math.ceil(2.5 * copy_cal / per_mm))
    out = {"k": k, "per_mm_ms": per_mm, "copy_cal_ms": copy_cal, "rounds": [], "reps": [], "compute": [], "copy": [],
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "stack_bytes": STACK_BYTES,
           "piece_mb": PIECE_MB, "tiny_bytes": TINY_INTS * 4, "tiny_k_bytes": TINY_K_INTS * 4, "smoke": False}
    for r in range(warm + rounds):
        timed = r >= warm
        comp, cop = baseline_compute(k), baseline_copy()
        reps = [rep(arm, k) | {"round": r - warm} for arm in rotation(r)]
        if timed:
            out["compute"].append(comp)
            out["copy"].append(cop)
            out["reps"].extend(reps)
        print("BPC_MICRO " + json.dumps({"round": r - warm, "timed": timed, "compute_ms": round(comp, 3),
                                         "copy_ms": round(cop, 3),
                                         "reps": [{k2: (round(v, 3) if isinstance(v, float) else v)
                                                   for k2, v in x.items()} for x in reps]}), flush=True)
    # the trace cross-check (Amendment 1, A1.4): three profiled repetitions per arm, each trace parsed here
    out["traces"], out["trace_files"] = {a: [] for a in ARMS}, {a: [] for a in ARMS}
    for i in range(TRACE_REPS):
        for arm in ARMS:
            try:
                from torch.profiler import ProfilerActivity, profile
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    rep(arm, k)
                path = os.path.join(outdir, f"trace_{arm}_{i}.json")
                prof.export_chrome_trace(path)
                out["trace_files"][arm].append(os.path.basename(path))
                out["traces"][arm].append(parse_trace(path, arm))
            except Exception as e:                               # an unreadable trace counts neither way
                out["trace_files"][arm].append(f"error: {type(e).__name__}: {str(e)[:200]}")
                out["traces"][arm].append(None)
    return out


def _smoke(rounds):
    """The kit's CPU rehearsal: synthetic repetitions shaped like H1 (never a reading; the reducer VOIDs smoke)."""
    k, compute, copy = 40, 25.0, 6.0
    out = {"k": k, "per_mm_ms": compute / k, "copy_cal_ms": copy, "reps": [], "compute": [compute] * rounds,
           "copy": [copy] * rounds, "gpu": "cpu (smoke)", "torch": None, "stack_bytes": STACK_BYTES,
           "piece_mb": PIECE_MB, "tiny_bytes": TINY_INTS * 4, "tiny_k_bytes": TINY_K_INTS * 4, "smoke": True,
           "traces": {}}
    for r in range(rounds):
        for arm in rotation(r):
            n = pieces_of(STACK_BYTES, PIECE_MB << 20) if arm in PIECED else 1
            wait = 0.0 if arm == "A2" else (copy / n + 0.05 if arm in PIECED else 5.4)
            out["reps"].append({"arm": arm, "round": r, "remaining_ms": 5.4, "wait_ms": wait,
                                "span_ms": compute + (wait if arm != "A2" else 0.3), "copy_ms": copy, "pieces": n,
                                "piece_ms": copy / n, "e2_minus_s1_ms": 0.05 if arm != "A2" else -5.0})
    whole = {"tiny": [6.0, 6.01], "big": [[0.0, 6.0]]}
    pieces = {"tiny": [0.3, 0.31], "big": [[0.0, 0.29], [0.31, 0.6]]}
    out["traces"] = {a: [whole if a in ("A1", "A1k") else pieces if a in PIECED else None] * TRACE_REPS for a in ARMS}
    return out


def run(a):
    os.makedirs(a.outdir, exist_ok=True)
    rec = _smoke(a.rounds) if a.smoke else _measure(a.outdir, a.rounds, a.warm)
    comp, cop = _median(rec["compute"]), _median(rec["copy"])
    rec["compute_ms"], rec["copy_ms"] = comp, cop
    rec["implied_gbps"] = implied_gbps(cop)
    rec["analysis"] = analyse(rec["reps"], comp, cop, rec.get("traces"))
    rec["gate"] = gate(rec["analysis"])
    with open(os.path.join(a.outdir, "micro.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print("BPC_MICRO_VERDICT " + json.dumps({arm: v["verdict"] for arm, v in rec["analysis"].items()}), flush=True)
    print("BPC_MICRO_GATE " + json.dumps(rec["gate"]), flush=True)
    return 0


def read_gate(path):
    """The Part B gate recomputed from a micro.json (the registered rule, not the file's own ``gate``). A missing or
    unreadable record closes it (A reads UNTESTED)."""
    try:
        with open(path) as f:
            rec = json.load(f)
        an = analyse(rec.get("reps") or [], _median(rec.get("compute") or []), _median(rec.get("copy") or []),
                     rec.get("traces"))
    except (OSError, ValueError, TypeError, KeyError) as e:
        return {"run": False, "why": f"Part A gate closed: micro.json unreadable ({type(e).__name__})", "model": None}
    return gate(an)


def self_test():
    n = 0
    assert pieces_of(STACK_BYTES, PIECE_MB << 20) == 21 and pieces_of(10, 0) == 1 and pieces_of(16, 16) == 1
    n += 1
    assert rotation(0) == list(ARMS) and rotation(1) == ["A2", "A3", "A1k", "A3k", "A1"] and rotation(5) == rotation(0)
    n += 1

    def reps(arm, rem, wait, span, piece, count=20):
        return [{"arm": arm, "remaining_ms": rem, "wait_ms": wait, "span_ms": span, "piece_ms": piece}] * count

    good = reps("A1", 5.0, 4.9, 30.0, 6.0) + reps("A2", 5.0, 0.0, 25.5, 6.0) + reps("A3", 5.0, 0.3, 25.6, 6 / 21)
    v = analyse(good, 25.0, 6.0)
    assert (v["A1"]["verdict"], v["A2"]["verdict"], v["A3"]["verdict"]) == ("HELD", "HELD", "HELD"), v
    n += 1
    bad = reps("A1", 5.0, 0.5, 26.0, 6.0) + reps("A2", 5.0, 0.0, 30.0, 6.0) + reps("A3", 5.0, 4.5, 30.0, 6 / 21)
    v = analyse(bad, 25.0, 6.0)
    assert (v["A1"]["verdict"], v["A2"]["verdict"], v["A3"]["verdict"]) == ("FALSIFIED", "FALSIFIED", "FALSIFIED"), v
    n += 1
    mid = reps("A1", 5.0, 2.5, 27.0, 6.0) + reps("A2", 5.0, 0.0, 28.0, 6.0) + reps("A3", 5.0, 2.0, 27.0, 6 / 21)
    v = analyse(mid, 25.0, 6.0)
    assert (v["A1"]["verdict"], v["A2"]["verdict"], v["A3"]["verdict"]) == ("INCONCLUSIVE",) * 3, v
    n += 1
    # boundaries: A1 at exactly 0.8 x remaining holds; A2 at exactly 0.25 x copy holds; A3 at exactly piece + 0.5 holds
    edge = reps("A1", 5.0, 4.0, 0, 0) + reps("A2", 5.0, 0, 26.5, 0) + reps("A3", 5.0, 6 / 21 + 0.5, 0, 6 / 21)
    v = analyse(edge, 25.0, 6.0)
    assert (v["A1"]["verdict"], v["A2"]["verdict"], v["A3"]["verdict"]) == ("HELD", "HELD", "HELD"), v
    n += 1
    # repetitions whose copy had already ended leave the medians; more than half dropped is UNTESTED
    some = reps("A1", 0.5, 0.1, 25.0, 6.0, 9) + reps("A1", 5.0, 4.9, 30.0, 6.0, 11)
    v = analyse(some, 25.0, 6.0)
    assert v["A1"]["kept"] == 11 and v["A1"]["dropped"] == 9 and v["A1"]["verdict"] == "HELD", v["A1"]
    most = reps("A1", 0.5, 0.1, 25.0, 6.0, 11) + reps("A1", 5.0, 4.9, 30.0, 6.0, 9)
    assert analyse(most, 25.0, 6.0)["A1"]["verdict"] == "UNTESTED"
    assert analyse([], 25.0, 6.0)["A2"]["verdict"] == "UNTESTED"
    assert analyse(good, None, 6.0)["A1"]["verdict"] == "UNTESTED"
    n += 1
    sm = _smoke(4)
    assert sm["smoke"] and len(sm["reps"]) == 20
    assert {r["arm"] for r in sm["reps"]} == set(ARMS)
    v = analyse(sm["reps"], 25.0, 6.0, sm["traces"])
    assert all(v[a]["verdict"] == "HELD" for a in ARMS) and v["A1"]["traces"] == ["agree"] * 3, v
    n += 1
    # the trace cross-check: agree, disagree, unreadable
    assert trace_check("A1", {"tiny": [6.0, 6.01], "big": [[0.0, 6.0]]}) == "agree"
    assert trace_check("A1", {"tiny": [5.96, 5.97], "big": [[0.0, 6.0]]}) == "agree"        # inside the tolerance
    assert trace_check("A1", {"tiny": [1.0, 1.01], "big": [[0.0, 6.0]]}) == "disagree"
    assert trace_check("A3", {"tiny": [0.3, 0.31], "big": [[0.0, 0.29], [0.31, 0.6]]}) == "agree"
    assert trace_check("A3k", {"tiny": [0.7, 0.71], "big": [[0.0, 0.29], [0.31, 0.6]]}) == "disagree"   # after them all
    assert trace_check("A3", {"tiny": None, "big": [[0.0, 0.29]]}) is None and trace_check("A2", {"tiny": [0, 1]}) is None
    n += 1
    # A1 HELD by the events, every trace disagrees: UNTESTED; two of three disagree, or one unreadable: still HELD
    bad_t = {"tiny": [1.0, 1.01], "big": [[0.0, 6.0]]}
    v = analyse(good, 25.0, 6.0, {"A1": [bad_t] * 3})
    assert v["A1"]["verdict"] == "UNTESTED (instrument disagreement)", v["A1"]
    assert analyse(good, 25.0, 6.0, {"A1": [bad_t, bad_t, None]})["A1"]["verdict"] == "HELD"
    assert analyse(good, 25.0, 6.0, {"A1": [bad_t, bad_t, {"tiny": [6.0, 6.1], "big": [[0, 6.0]]}]})["A1"]["verdict"] == "HELD"
    n += 1
    # the gate and the two models (Amendment 1, A1.1)
    g = gate(analyse(good, 25.0, 6.0))
    assert g["run"] and g["model"] == "H1b"
    fifo = reps("A1", 5.0, 4.9, 30.0, 6.0) + reps("A2", 5.0, 0.0, 25.5, 6.0) + reps("A3", 5.0, 4.5, 30.0, 6 / 21)
    g = gate(analyse(fifo, 25.0, 6.0))
    assert not g["run"] and g["model"] == "H1-FIFO" and "A3 FALSIFIED" in g["why"]
    assert not gate(analyse(bad, 25.0, 6.0))["run"] and gate(analyse(bad, 25.0, 6.0))["model"] is None
    assert not gate(analyse([], 25.0, 6.0))["run"]
    n += 1
    assert abs(implied_gbps(6.0) - STACK_BYTES / 6e6) < 1e-9 and implied_gbps(None) is None
    n += 1
    print(f"bpc_micro self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--outdir")
    p.add_argument("--rounds", type=int, default=ROUNDS)
    p.add_argument("--warm", type=int, default=WARM)
    p.add_argument("--smoke", action="store_true", help="the kit's CPU rehearsal: synthetic, never a reading")
    p.add_argument("--gate", metavar="MICRO_JSON", help="exit 0 if Part B runs, 1 if not (Amendment 1, A1.1)")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.gate:
        g = read_gate(a.gate)
        print("BPC_GATE " + json.dumps(g), flush=True)
        return 0 if g["run"] else 1
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
