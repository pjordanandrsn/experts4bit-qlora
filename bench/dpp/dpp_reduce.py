#!/usr/bin/env python3
"""dpp probe reducer (explore, never a reading). Stdlib only.

    python3 dpp_reduce.py OUT_DIR PRESTATED.json [--json RESULT.json]   -> the verdict by prestated.json's own rules
    python3 dpp_reduce.py --shake STEP_TRACE.jsonl                        -> decode-step ms min / p50 / p99 of a step trace

OUT_DIR holds one directory per arm (A0..A3), each with ``P1.json`` (pgx_drive's measured pass), ``marks.txt`` (the
pass's start and end epochs), ``counters.jsonl`` (bench/dpp/hook) and ``step_trace.jsonl``. The verdict is one of GO,
NO-GO, NEITHER, VOID, applied exactly as prestated.json states it; every prediction is marked hit, miss or unread.
"""
import argparse
import json
import math
import os
import statistics
import sys


def pct(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))] if s else None


def shake(path):
    ms = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("decode_rows"):
                ms.append(float(d["step_ms"]))
    return {"n": len(ms), "min": min(ms), "p50": statistics.median(ms), "p99": pct(ms, 0.99), "max": max(ms)}


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def counters_window(arm_dir):
    """Counter deltas over the measured pass: the last row at or before its start and the first at or after its end."""
    try:
        with open(os.path.join(arm_dir, "marks.txt"), encoding="utf-8") as f:
            t0, t1 = (float(x) for x in f.read().split()[:2])
        rows = []
        with open(os.path.join(arm_dir, "counters.jsonl"), encoding="utf-8") as f:
            for line in f:
                rows.append(json.loads(line))
    except (OSError, ValueError):
        return None
    before = [r for r in rows if r["t"] <= t0]
    after = [r for r in rows if r["t"] >= t1]
    if not before or not after:
        return None
    a, b = before[-1], after[0]
    return {k: b[k] - a[k] for k in b if k != "t" and isinstance(b[k], (int, float))}


def arm(out, name):
    d = os.path.join(out, name)
    p1 = _read(os.path.join(d, "P1.json"))
    rec = {"present": p1 is not None}
    if p1 is None:
        return rec
    rec.update(faults=p1.get("faults"), n=p1.get("n"), tpot_p50_ms=None, tpot_p99_ms=None)
    if p1.get("faults") == 0 and p1.get("tpot_p50") is not None:
        rec["tpot_p50_ms"] = round(1000 * p1["tpot_p50"], 3)
        rec["tpot_p99_ms"] = round(1000 * p1["tpot_p99"], 3)
    rec["text_sha"] = [r.get("text_sha") for r in p1.get("requests", [])]
    w = counters_window(d)
    if w:
        layer_calls = w.get("decode_calls") or 0
        tokens = (rec["n"] or 0) * 255                          # 256 tokens a request, the first from prefill
        rec["counters"] = w
        if tokens:
            rec["per_decode_token"] = {k: round(w.get(f"decode_{k}", 0) / tokens, 2)
                                       for k in ("calls", "routed", "nonvram", "dram_cpu_rows", "dram_gpu_rows",
                                                 "dram_gpu_unique")}
        rec["decode_layer_calls"] = layer_calls
    return rec


def verdict(out, pre):
    arms = {a: arm(out, a) for a in ("A0", "A1", "A2", "A3")}
    t = {a: arms[a].get("tpot_p50_ms") for a in arms}
    res = {"arms": arms, "why": []}
    lo, hi = pre["control"]["low_ms"], pre["control"]["high_ms"]
    if any(t[a] is None for a in ("A0", "A1", "A2")):
        res["verdict"] = "VOID"
        res["why"].append("no fault-free measured pass for " + ", ".join(a for a in ("A0", "A1", "A2") if t[a] is None))
    elif not lo <= t["A1"] <= hi:
        res["verdict"] = "VOID"
        res["why"].append(f"control: A1 TPOT p50 {t['A1']} ms is outside {lo}..{hi} ms")
    else:
        res["why"].append(f"control: A1 TPOT p50 {t['A1']} ms is inside {lo}..{hi} ms")
        if t["A0"] > 0.8 * t["A1"] or t["A2"] >= t["A1"]:
            res["verdict"] = "NO-GO"
        elif t["A2"] <= 0.5 * t["A1"] and t["A0"] <= 0.5 * t["A1"]:
            res["verdict"] = "GO"
        else:
            res["verdict"] = "NEITHER"
        res["why"].append(f"A0/A1 = {t['A0'] / t['A1']:.3f}, A2/A1 = {t['A2'] / t['A1']:.3f}")
    p = pre["predictions"]
    pr = {}
    if t["A0"] is not None and t["A2"] is not None:
        d2 = t["A2"] - t["A0"]
        pr["P1"] = {"value_ms": round(d2, 2), "hit": p["P1"]["lo_ms"] <= d2 <= p["P1"]["hi_ms"]}
        if t["A3"] is not None and d2 > 0:
            r = (t["A3"] - t["A0"]) / d2
            pr["P2"] = {"value_ratio": round(r, 3), "hit": p["P2"]["lo_ratio"] <= r <= p["P2"]["hi_ratio"]}
        else:
            pr["P2"] = {"hit": None, "why": "A3 unread" if t["A3"] is None else "A2 - A0 is not positive"}
    else:
        pr["P1"] = pr["P2"] = {"hit": None, "why": "A0 or A2 unread"}
    if t["A0"] is not None and t["A1"] is not None:
        d1 = t["A1"] - t["A0"]
        pr["P3"] = {"value_ms": round(d1, 2), "hit": d1 > p["P3"]["lo_ms"]}
    else:
        pr["P3"] = {"hit": None, "why": "A0 or A1 unread"}
    res["predictions"] = pr
    s0, s2 = arms["A0"].get("text_sha"), arms["A2"].get("text_sha")
    res["tokens_A0_vs_A2"] = None if not (s0 and s2) else sum(a == b for a, b in zip(s0, s2))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("prestated", nargs="?")
    ap.add_argument("--json")
    ap.add_argument("--shake")
    a = ap.parse_args(argv)
    if a.shake:
        print(json.dumps(shake(a.shake)))
        return 0
    if not (a.out and a.prestated):
        ap.error("OUT_DIR and PRESTATED.json are required")
    res = verdict(a.out, _read(a.prestated))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    print(f"DPP_VERDICT {res['verdict']}: " + "; ".join(res["why"]))
    for k, v in res["predictions"].items():
        print(f"DPP_PREDICTION {k} {v}")
    for k in ("A0", "A1", "A2", "A3"):
        r = res["arms"][k]
        print(f"DPP_ARM {k} tpot_p50_ms={r.get('tpot_p50_ms')} tpot_p99_ms={r.get('tpot_p99_ms')} faults={r.get('faults')} "
              f"per_decode_token={r.get('per_decode_token')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
