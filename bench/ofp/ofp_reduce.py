#!/usr/bin/env python3
"""ofp_reduce.py -- lane OFP's registered rules (bench/ofp/OFP-PREREG.md) over the scripts' records. Reads what is there:
a missing record makes its verdicts UNTESTED, never a pass. Writes ``verdict.json``.

    python ofp_reduce.py DIR
"""
import json
import os
import statistics as st
import sys

HOLDS, SLOWS = 1.02, 1.05               # Q1: late over early step time at equal content
SELF = (0.98, 1.02)                     # Q1: odd against even cycles of the middle third; outside, the host is too noisy
MIN_CYCLES = 12
CLOCK_DROP = 0.05                       # Q1: a median SM clock this much lower late in the run is the card's, not e4b's
LEAK_DEVICE, LEAK_HOST = 16 << 20, 256 << 20
P_ARMS, P_TOKENS = ("stock_full", "lm1", "lm4"), (512, 1024, 2048, 4096)        # Q2: the twelve registered cells
WARMUP_S = 0.10                         # Q3: a full expert cache must save at least this over the first eight tokens
FIRST_TOKENS = 8


def _by_pos(steps, cycles):
    out = {}
    for r in steps:
        if r["cycle"] in cycles:
            out.setdefault(r["pos"], []).append(r["wall_s"])
    return {k: st.median(v) for k, v in out.items()}


def ratio(steps, late, early):
    """The median, over cycle positions, of a position's late median wall over its early one."""
    a, b = _by_pos(steps, late), _by_pos(steps, early)
    return st.median(a[k] / b[k] for k in a if k in b)


def q1_sustained(rec):
    if not rec or rec.get("smoke") or not rec.get("long"):
        return {"verdict": "UNTESTED", "why": "no long run on a card"}
    if rec.get("binding"):
        return {"verdict": "VOID", "why": rec["binding"][:3]}
    steps = rec["long"]
    size = rec["cycle"]
    n = len(steps) // size
    if n < MIN_CYCLES or len(steps) % size:
        return {"verdict": "UNTESTED", "why": f"{len(steps)} steps, not {MIN_CYCLES} whole cycles"}
    third = (n - 1) // 3                                    # cycle 0 is the warm-up
    early, mid, late = range(1, 1 + third), range(1 + third, n - third), range(n - third, n)
    d = ratio(steps, late, early)
    own = ratio(steps, [c for c in mid if c % 2], [c for c in mid if not c % 2])
    clock = [st.median(r["gpu"]["sm_mhz"] for r in steps if r.get("gpu") and r["cycle"] in c) if any(
        r.get("gpu") and r["cycle"] in c for r in steps) else None for c in (early, late)]
    out = {"late_over_early": d, "self_ratio": own, "clock_mhz": clock, "cycles": n}
    dev = max(r["allocated_after"] for r in steps[-size:]) - max(r["allocated_after"] for r in steps[size:2 * size])
    host = [r.get("rss_anon_bytes") for r in (steps[2 * size - 1], steps[-1])]
    grow = None if None in host else host[1] - host[0]
    out["device_growth"], out["host_growth"] = dev, grow
    out["memory"] = "UNTESTED" if grow is None else "GROWS" if dev > LEAK_DEVICE or grow > LEAK_HOST else "FLAT"
    if not SELF[0] <= own <= SELF[1]:
        return {**out, "verdict": "UNTESTED", "why": "odd and even cycles disagree: the host is too noisy"}
    v = "HOLDS" if d <= HOLDS else "SLOWS" if d >= SLOWS else "UNCLEAR"
    if v == "SLOWS" and None not in clock and clock[1] < clock[0] * (1 - CLOCK_DROP):
        return {**out, "verdict": "UNTESTED", "why": "the card's clock fell with the step time"}
    return {**out, "verdict": v}


def q1_where(rec):
    """REPORTING: each arm's wall and its split, by shape; exact rows against whole layers in bytes and in seconds."""
    out = {}
    for r in (rec or {}).get("where") or []:
        out.setdefault(r["shape"], {}).setdefault(r["arm"], []).append(r)
    tab = {}
    for shape, arms in out.items():
        tab[shape] = {}
        for a, rs in arms.items():
            t, p = [r for r in rs if r["kind"] == "timed"], [r for r in rs if r["kind"] == "profiled"]
            tab[shape][a] = {"wall_s": st.median(r["wall_s"] for r in t), "staged_bytes": st.median(r["staged_bytes"] for r in t),
                             **{k: st.median(r[k] for r in p) if p else None for k in ("kernel_s", "copy_only_s", "idle_s")}}
        f, e = tab[shape].get("stock_full"), tab[shape].get("stock_exact")
        if f and e and f["staged_bytes"]:
            tab[shape]["exact_over_full"] = {k: e[k] / f[k] for k in ("wall_s", "staged_bytes")}
    return tab


def q2_peak(rec):
    """Over the twelve registered cells. COVERS: at every one the estimate is at least the requested peak. SHORT: at one it is
    not. UNTESTED: a cell is missing or unread and none is short. The exact-row cells are returned as REPORTING."""
    names = ("shipped", "terms", "group")
    if not rec or rec.get("smoke") or not rec.get("cells"):
        return {n: {"verdict": "UNTESTED"} for n in names}
    bad = [c["binding"] for c in rec["cells"] if c.get("binding")]
    if bad:
        return {n: {"verdict": "VOID", "why": bad[:3]} for n in names}
    cells = {(c["arm"], c["tokens"]): c for c in rec["cells"]}
    out = {}
    for n in names:
        margins, short, blind = {}, [], []
        for arm in P_ARMS:
            for tokens in P_TOKENS:
                k, c = f"{arm}@{tokens}", cells.get((arm, tokens), {})
                est, peak = (c.get("estimate") or {}).get(n), (c.get("measured") or {}).get("peak_requested")
                if est is not None and peak:
                    margins[k] = est - peak
                    if est < peak:
                        short.append(k)
                elif est is not None and "oom" in c and est < 0.9 * rec["device_total"]:
                    short.append(k + " (out of memory)")    # the estimate said it fits, with a tenth of the card to spare
                else:
                    blind.append(k)
        out[n] = {"verdict": "SHORT" if short else "UNTESTED" if blind else "COVERS", "short": short, "unread": blind,
                  "margin_bytes": margins}
    out["reporting"] = {f"{a}@{t}": c["estimate"]["shipped"] - c["measured"]["peak_requested"] for (a, t), c in cells.items()
                        if a not in P_ARMS and (c.get("measured") or {}).get("peak_requested")}
    return out


def q3_cold(rec):
    kids = [c for c in (rec or {}).get("children") or []]
    if not kids or rec.get("smoke"):
        return {"warmup": {"verdict": "UNTESTED"}}
    out = {}
    tr = [c for c in kids if c["kind"] == "train" and c["arm"] in ("cold", "warm")]
    for arm in ("cold", "warm"):
        ks = [c for c in tr if c["arm"] == arm]
        if ks:
            steady = [st.median(s["wall_s"] for s in c["steps"][3:]) for c in ks]
            out[f"train_{arm}"] = {"load_s": st.median(c["load_s"] for c in ks), "steady_s": st.median(steady),
                                   "first_step_s": st.median(c["steps"][0]["wall_s"] for c in ks),
                                   "excess_s": st.median(sum(s["wall_s"] - q for s in c["steps"][:3]) for c, q in zip(ks, steady)),
                                   "guard_s": st.median(c["guard_step"]["wall_s"] - q for c, q in zip(ks, steady))}
    saved = []
    for c in kids:
        if c["kind"] != "decode" or c["arm"] == "fill":
            continue
        r = {x["name"]: x for x in c["runs"]}
        if len({tuple(r[n]["tokens"]) for n in ("empty", "same_prompt", "other_prompt")}) != 1:
            return {**out, "warmup": {"verdict": "VOID", "why": "the cache's state changed the tokens"}}
        if not r["same_prompt"]["misses"] < r["empty"]["misses"]:
            return {**out, "warmup": {"verdict": "VOID", "why": "a filled cache missed as often as an empty one"}}
        first = {n: r[n]["prompt_s"] + sum(r[n]["token_s"][:FIRST_TOKENS]) for n in r}
        saved.append({"same": first["empty"] - first["same_prompt"], "other": first["empty"] - first["other_prompt"],
                      "first_use": first["first_use"] - first["empty"]})
    if not saved:
        return {**out, "warmup": {"verdict": "UNTESTED"}}
    best = st.median(s["same"] for s in saved)
    return {**out, "warmup": {"verdict": "WORTH_BUILDING" if best >= WARMUP_S else "NOT_WORTH_BUILDING", "best_saving_s": best,
                              "other_prompt_saving_s": st.median(s["other"] for s in saved),
                              "first_use_excess_s": st.median(s["first_use"] for s in saved)}}


def q4_gdn(rec):
    if not rec or rec.get("smoke") or not rec.get("cells"):
        return {"verdict": "UNTESTED"}
    return {"verdict": "NOTHING_TO_FUSE" if rec["quantized_in_mixer"] == 0 else "BOUNDARY_EXISTS",
            "shares": [{k: c[k] for k in ("rows", "prefill_share", "decode_share", "prefill_hook_cost", "decode_hook_cost")}
                       for c in rec["cells"]]}


def reduce(recs):
    return {"q1_sustained": q1_sustained(recs.get("sustain")), "q1_where": q1_where(recs.get("sustain")),
            "q2": q2_peak(recs.get("peak")), "q3": q3_cold(recs.get("cold")), "q4": q4_gdn(recs.get("gdn"))}


def main(argv=None):
    d = (argv or sys.argv[1:])[0]
    recs = {}
    for n in ("sustain", "peak", "cold", "gdn"):
        if os.path.exists(os.path.join(d, n + ".json")):
            with open(os.path.join(d, n + ".json")) as f:
                recs[n] = json.load(f)
    v = reduce(recs)
    with open(os.path.join(d, "verdict.json"), "w") as f:
        json.dump(v, f, indent=1)
    print(json.dumps({"q1": v["q1_sustained"]["verdict"], "q2": {k: x["verdict"] for k, x in v["q2"].items() if k != "reporting"},
                      "q3": v["q3"]["warmup"]["verdict"], "q4": v["q4"]["verdict"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
