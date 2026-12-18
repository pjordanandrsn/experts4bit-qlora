#!/usr/bin/env python3
"""bpc_micro.py -- lane BPC, Part A (bench/bpc/BPC-PREREG.md, #2298): does a small pinned upload on the compute stream wait
for a large host-to-device copy issued earlier on a side stream, and do pieces bound that wait?

No model. One 339,738,624 B pinned host buffer (one layer's expert stack) and its device destination, a 512 B pinned
upload, and bf16 4096 x 4096 matmuls on the compute stream. Every repetition is timed by CUDA events on both streams:

  side stream:    s0, the big copy (whole, or in 16 MiB pieces through engines/offload.py's own _copy_in_pieces), s1
  compute stream: e0, one matmul, e1, [the tiny upload], e2, k - 1 matmuls, e3

Arms A1 (whole copy + upload), A2 (whole copy, no upload), A3 (pieces + upload); baselines: the matmuls alone and the copy
alone. Three warm-up rounds, then 20 rounds, each round's arm order rotated. ``analyse`` is the registered rule (pure; the
reducer recomputes it from the repetitions). Writes ``micro.json`` (and, REPORTING, ``trace_A1.json`` .. ``trace_A3.json``).

    python bpc_micro.py --outdir DIR [--rounds 20] [--warm 3] [--smoke]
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
PIECE_MB = 16
MM = 4096
ROUNDS, WARM = 20, 3
MIN_REMAINING_MS = 1.0
ARMS = ("A1", "A2", "A3")
REPORT_KEYS = ("remaining_ms", "wait_ms", "span_ms", "copy_ms", "piece_ms")


def pieces_of(nbytes, piece_bytes):
    return max(1, math.ceil(nbytes / piece_bytes)) if piece_bytes else 1


def _median(xs):
    return st.median(xs) if xs else None


def analyse(reps, compute_ms, copy_ms):
    """The registered rule. ``reps``: dicts with arm, remaining_ms, wait_ms, span_ms, piece_ms. ``compute_ms`` and
    ``copy_ms``: the baselines' medians. Returns {arm: {...medians, "kept", "dropped", "verdict"}}."""
    out = {}
    for arm in ARMS:
        rs = [r for r in reps if r["arm"] == arm]
        kept = [r for r in rs if r["remaining_ms"] >= MIN_REMAINING_MS]
        m = {k: _median([r[k] for r in kept]) for k in ("remaining_ms", "wait_ms", "span_ms", "piece_ms")}
        rec = {"n": len(rs), "kept": len(kept), "dropped": len(rs) - len(kept), **m}
        if not rs or len(kept) * 2 < len(rs) or compute_ms is None or copy_ms is None:
            rec["verdict"] = "UNTESTED"
        elif arm == "A1":
            w, rem = m["wait_ms"], m["remaining_ms"]
            rec["verdict"] = "HELD" if w >= 0.8 * rem else ("FALSIFIED" if w <= 0.2 * rem else "INCONCLUSIVE")
        elif arm == "A2":
            extra = m["span_ms"] - compute_ms
            rec["extra_ms"] = extra
            rec["verdict"] = ("HELD" if extra <= 0.25 * copy_ms else
                              ("FALSIFIED" if extra >= 0.75 * copy_ms else "INCONCLUSIVE"))
        else:
            w, rem, piece = m["wait_ms"], m["remaining_ms"], m["piece_ms"]
            rec["verdict"] = ("HELD" if w <= piece + 0.5 else ("FALSIFIED" if w >= 0.8 * rem else "INCONCLUSIVE"))
        out[arm] = rec
    return out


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
    tiny = torch.arange(TINY_INTS, dtype=torch.int32).pin_memory()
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
        pieced, upload = arm == "A3", arm in ("A1", "A3")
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
            tiny.to(dev, non_blocking=True)
        e2.record()
        matmuls(k - 1)
        e3.record()
        torch.cuda.synchronize()
        copy_ms = s0.elapsed_time(s1)
        n_pieces = pieces_of(STACK_BYTES, piece_bytes) if pieced else 1
        return {"arm": arm, "remaining_ms": e1.elapsed_time(s1), "wait_ms": e1.elapsed_time(e2),
                "span_ms": e0.elapsed_time(e3), "copy_ms": copy_ms, "pieces": n_pieces, "piece_ms": copy_ms / n_pieces}

    # calibration: k so the matmuls alone take >= 2.5 x the copy and >= 10 ms
    for _ in range(3):
        baseline_copy()
        baseline_compute(10)
    per_mm = baseline_compute(10) / 10
    copy_cal = st.median([baseline_copy() for _ in range(3)])
    k = max(2, math.ceil(10.0 / per_mm), math.ceil(2.5 * copy_cal / per_mm))
    out = {"k": k, "per_mm_ms": per_mm, "copy_cal_ms": copy_cal, "rounds": [], "reps": [], "compute": [], "copy": [],
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "stack_bytes": STACK_BYTES,
           "piece_mb": PIECE_MB, "tiny_bytes": TINY_INTS * 4, "smoke": False}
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
    # REPORTING: one profiled repetition per arm, a chrome trace each (gates nothing)
    out["traces"] = {}
    for arm in ARMS:
        try:
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                rep(arm, k)
            path = os.path.join(outdir, f"trace_{arm}.json")
            prof.export_chrome_trace(path)
            out["traces"][arm] = os.path.basename(path)
        except Exception as e:                                   # recorded; gates nothing
            out["traces"][arm] = f"error: {type(e).__name__}: {str(e)[:200]}"
    return out


def _smoke(rounds):
    """The kit's CPU rehearsal: synthetic repetitions shaped like H1 (never a reading; the reducer VOIDs smoke)."""
    k, compute, copy = 40, 25.0, 6.0
    out = {"k": k, "per_mm_ms": compute / k, "copy_cal_ms": copy, "reps": [], "compute": [compute] * rounds,
           "copy": [copy] * rounds, "gpu": "cpu (smoke)", "torch": None, "stack_bytes": STACK_BYTES,
           "piece_mb": PIECE_MB, "tiny_bytes": TINY_INTS * 4, "smoke": True, "traces": {}}
    for r in range(rounds):
        for arm in rotation(r):
            n = pieces_of(STACK_BYTES, PIECE_MB << 20) if arm == "A3" else 1
            wait = {"A1": 5.4, "A2": 0.0, "A3": copy / n + 0.05}[arm]
            out["reps"].append({"arm": arm, "round": r, "remaining_ms": 5.4, "wait_ms": wait,
                                "span_ms": compute + (wait if arm != "A2" else 0.3), "copy_ms": copy, "pieces": n,
                                "piece_ms": copy / n})
    return out


def run(a):
    os.makedirs(a.outdir, exist_ok=True)
    rec = _smoke(a.rounds) if a.smoke else _measure(a.outdir, a.rounds, a.warm)
    comp, cop = _median(rec["compute"]), _median(rec["copy"])
    rec["compute_ms"], rec["copy_ms"] = comp, cop
    rec["analysis"] = analyse(rec["reps"], comp, cop)
    with open(os.path.join(a.outdir, "micro.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print("BPC_MICRO_VERDICT " + json.dumps({arm: v["verdict"] for arm, v in rec["analysis"].items()}), flush=True)
    return 0


def self_test():
    n = 0
    assert pieces_of(STACK_BYTES, PIECE_MB << 20) == 21 and pieces_of(10, 0) == 1 and pieces_of(16, 16) == 1
    n += 1
    assert rotation(0) == ["A1", "A2", "A3"] and rotation(1) == ["A2", "A3", "A1"] and rotation(3) == rotation(0)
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
    assert sm["smoke"] and len(sm["reps"]) == 12
    assert {r["arm"] for r in sm["reps"]} == set(ARMS)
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
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
