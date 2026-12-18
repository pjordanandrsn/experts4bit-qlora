#!/usr/bin/env python3
"""bpf_reduce.py -- lane BPF's reducer (bench/bpf/BPF-PREREG.md, "The rule" and "Predictions"). Reads ``warmup.json``,
``census.json``, ``speed.json`` and ``probe.json`` from ``--dir`` (written by ``bpf_box.py``) and writes ``verdict.json``.
RPX's reducer (bench/rpx/rpx_reduce.py) by named substitution.

The reading's verdict, in the registered order: VOID (section 1), then the first raise (section 2: REFUSED_MEMORY after an
out-of-memory error in an ``on`` call, else VOID), then the completeness and binding terms (sections 3 and 4: VOID), else
VALID. P1, P1x and P4 (the probe) are scored under every verdict; P1g, P1s and P3 where the speed run exists; P2 only on a
VALID reading (UNTESTED (self-pairs) before LICENSED / NO_GAIN / SLOWER).

    python bpf_reduce.py --dir DIR --out verdict.json
    python bpf_reduce.py --self-test
"""
import argparse
import copy
import json
import os
import statistics
import sys

ARMS = ("off", "on")
ROWS = ((0, 1), (1, 0))
N_LAYERS = 48
ACCUM = 4
WARM, TIMED, STEPS = 2, 32, 34
PROBE_STEPS = 3
STAGE0, STEADY = 2 * N_LAYERS, 2 * N_LAYERS - 1        # 96 cold, 95 after
PREFETCHED = N_LAYERS - 1                               # 47: every layer of a backward but its first
STAGING_BYTES = 339_738_624                             # one Qwen3-30B-A3B layer's experts (P140's registration)
SELF_LO, SELF_HI = 0.98, 1.02
BAR, SLOWER = 1.05, 0.98                                # the bar borrowed from RPX Amendment 1, A1.3
BAND = (1.10, 1.40)
HIDDEN_BAND = (0.5, 1.0)
MEM_BAR = STAGING_BYTES + 16 * 2 ** 20                  # 356,515,840 B
RESERVED_REPORT = STAGING_BYTES + 64 * 2 ** 20
P140_STOCK_PEAK = 8.41e9
G_REL_FACTOR, G_REL_FLOOR, G_COS = 3.0, 1e-2, 0.999     # P1g
PINS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "gnf4": "0.51.0",
        "gnf4_commit": "30adb1bfa76f95f9ce4a4c29734b8f36de907eca",
        "model_revision": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", "cublas_workspace_config": ":4096:8"}
RECIPE = {"seq": 2048, "mb_rows": 2, "accum": 4, "warm": 2, "timed": 32, "seed": 3407, "lr": 2e-4, "r": 16, "alpha": 16,
          "arms": list(ARMS), "rows": [list(r) for r in ROWS], "probe_steps": PROBE_STEPS}
PROBE_TAGS = ("P4_off_1", "P4_on_1", "P4_off_2", "P4_on_2", "P1_off_1", "P1_on_1", "P1_off_2", "P1_on_2")
BPF_KEYS = ("linked", "issued", "consumed", "ready", "in_flight", "unused", "backward_sync")
OOM = "OutOfMemoryError"


def order(s):
    """The registered order of step ``s`` (bpf_box.py's, restated: the tests hold the two equal)."""
    row = ROWS[s % 2]
    first, second = ("a", "b") if (s // 2) % 2 == 0 else ("b", "a")
    return [(ARMS[i], first) for i in row] + [(ARMS[i], second) for i in reversed(row)]


def plan_counts(g, n=N_LAYERS):
    """Per step with RPR on (both arms): RPX's counts at moe_group g."""
    passes = n * -(-ACCUM // g)
    return {"built": passes, "recorded": passes, "reused": passes, "fresh": 0, "shape_fallback": 0, "checks": 1,
            "mismatches": 0}


def stagings(arm, cold, n=N_LAYERS):
    """Copies by policy in one layer-major step after a reset (cold) or after another step (steady)."""
    forward = n if cold else n - 1
    if arm == "off":
        return {"sync": forward + n}
    return {"sync": forward + 1, "prefetch": n - 1}


def bpf_ok(arm, d, n=N_LAYERS):
    """The BPF counters' change over one call after the learning one (BPF-PREREG.md, section 4): exact."""
    if d is None:
        return False
    if arm == "off":
        return all(d.get(k) == 0 for k in BPF_KEYS)
    return (d.get("issued") == d.get("consumed") == n - 1 and d.get("ready", 0) + d.get("in_flight", 0) == n - 1
            and d.get("backward_sync") == 1 and d.get("linked") == 0 and d.get("unused") == 0)


def learning_ok(d, n=N_LAYERS):
    """The process's first backward with the flag on: links learned, nothing issued."""
    return d is not None and d.get("linked") == n - 1 and d.get("backward_sync") == n and all(
        d.get(k) == 0 for k in ("issued", "consumed", "ready", "in_flight", "unused"))


def _load(d):
    def read(name):
        p = os.path.join(d, name)
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return json.load(f)
    return {k: read(f"{k}.json") for k in ("warmup", "census", "speed", "probe")}


def _stack(rec):
    v = rec.get("versions") or {}
    return {k: v.get(k) for k in ("torch", "transformers", "bitsandbytes", "gnf4", "gnf4_commit", "e4b", "e4b_commit",
                                  "e4b_sha_env", "model_revision", "gpu", "cc", "cublas_workspace_config")}


def _is_sha(x):
    return isinstance(x, str) and len(x) == 40 and all(c in "0123456789abcdef" for c in x)


def section1(recs):
    """VOID terms on what exists."""
    reasons = []
    present = [(k, r) for k, r in recs.items() if r is not None]
    stacks = {k: json.dumps(_stack(r), sort_keys=True) for k, r in present}
    if len(set(stacks.values())) > 1:
        reasons.append(f"mixed stacks across records: {sorted(set(stacks.values()))}")
    s0 = _stack(recs["warmup"])
    for k, want in PINS.items():
        if s0.get(k) != want:
            reasons.append(f"off-pin: {k} is {s0.get(k)!r}, registered {want!r}")
    if s0.get("cc") != [12, 0]:
        reasons.append(f"compute capability {s0.get('cc')!r}, registered [12, 0]")
    if not (_is_sha(s0.get("e4b_commit")) and s0.get("e4b_commit") == s0.get("e4b_sha_env")):
        reasons.append(f"installed e4b {s0.get('e4b_commit')!r} is not the run's E4B_SHA {s0.get('e4b_sha_env')!r}")
    for k, r in present:
        if r.get("recipe") != RECIPE:
            reasons.append(f"{k}: recipe {r.get('recipe')!r} is not the registered one")
        if r.get("n_fast") != N_LAYERS:
            reasons.append(f"{k}: enable_fast_train patched {r.get('n_fast')}, not {N_LAYERS}")
        if r.get("n_offloaded") != N_LAYERS:
            reasons.append(f"{k}: {r.get('n_offloaded')} offload handles, not {N_LAYERS}")
        ck = r.get("ckpt") or {}
        if ck.get("layers") != N_LAYERS or ck.get("mode") != "reentrant":
            reasons.append(f"{k}: e4b's checkpoint on {ck.get('layers')} layer(s), mode {ck.get('mode')!r}, not "
                           f"{N_LAYERS} reentrant")
    return reasons


def first_raise(recs):
    """(where, arm, type, message) of the first raise in the warm-up, the census or the speed run, or None."""
    for where in ("warmup", "census", "speed"):
        r = recs[where]
        if r is not None and r.get("error"):
            e = r["error"]
            return where, e.get("arm"), e.get("type"), e.get("message", "")
    return None


def section2(raised):
    where, arm, typ, msg = raised
    if typ == OOM and arm == "on":
        return "REFUSED_MEMORY", f"an out-of-memory error in the {where}'s on call"
    return "VOID", f"the {where}'s {arm} raised {typ}: {msg[:200]}"


def section3(warm, n=N_LAYERS):
    reasons = []
    calls = warm.get("calls", [])
    if [c.get("arm") for c in calls] != list(ARMS):
        return [f"the warm-up's calls are {[c.get('arm') for c in calls]}, not {list(ARMS)}"]
    off, on = calls
    bp = off.get("by_policy") or {}
    if not (off.get("stagings") or 0) > 2 * n or set(bp) != {"sync"} or not bpf_ok("off", off.get("bpf")):
        reasons.append(f"the warm-up's off call: stagings {off.get('stagings')} {bp}, BPF {off.get('bpf')}; registered "
                       f"more than {2 * n}, all sync, BPF all 0")
    if on.get("by_policy") != {"sync": 2 * n} or not learning_ok(on.get("bpf"), n):
        reasons.append(f"the warm-up's on call: {on.get('by_policy')}, BPF {on.get('bpf')}; registered "
                       f"{{'sync': {2 * n}}}, linked {n - 1}, backward_sync {n}, the rest 0")
    return reasons


def section4(census, speed, n=N_LAYERS):
    reasons = []
    arms = (census or {}).get("arms") or {}
    if census is None or set(arms) != set(ARMS):
        reasons.append("the census record is missing or incomplete")
    else:
        for arm in ARMS:
            a = arms[arm]
            if a.get("by_policy") != stagings(arm, True, n) or not bpf_ok(arm, a.get("bpf"), n) \
                    or a.get("rpr") != plan_counts(1, n):
                reasons.append(f"the census's {arm}: {a.get('by_policy')}, BPF {a.get('bpf')}, plans {a.get('rpr')} "
                               "(binding)")
    if speed is None:
        return reasons + ["the speed record is missing"]
    steps = speed.get("steps") or []
    if len(steps) != STEPS or any(len(s.get("presentations") or []) != 4 for s in steps):
        return reasons + [f"the speed run has {len(steps)} steps / {[len(s.get('presentations') or []) for s in steps]} "
                          f"presentations, not {STEPS} x 4"]
    if speed.get("adapter_sha_at_start") != speed.get("adapter_sha_snapshot"):
        reasons.append("the speed run did not start from the snapshot")
    first = True
    for s, st in enumerate(steps):
        want = order(s)
        got = [(p.get("arm"), p.get("draw")) for p in st["presentations"]]
        if got != want or [p.get("position") for p in st["presentations"]] != list(range(1, 5)):
            reasons.append(f"step {s}: order {got}, registered {want}")
            first = False
            continue
        for p in st["presentations"]:
            tag = f"step {s} {p['arm']}_{p['draw']}"
            stg = stagings(p["arm"], first, n)
            if p.get("by_policy") != stg:
                reasons.append(f"{tag}: stagings {p.get('by_policy')}, not {stg}")
            if p.get("rpr") != plan_counts(1, n):
                reasons.append(f"{tag}: plan counters {p.get('rpr')}, not {plan_counts(1, n)} (binding)")
            if not bpf_ok(p["arm"], p.get("bpf"), n):
                reasons.append(f"{tag}: BPF counters {p.get('bpf')} (binding)")
            if s == 0 and (p.get("grads_vs_ref") or {}).get("cosine") is None:
                reasons.append(f"step 0 {p['arm']}_{p['draw']}: no gradient comparison")
            first = False
    return reasons[:40]


def walls(speed):
    """{(arm, draw): [wall at each timed step]}."""
    out = {(a, d): [] for a in ARMS for d in "ab"}
    for st in speed["steps"][WARM:]:
        for p in st["presentations"]:
            out[(p["arm"], p["draw"])].append(p["wall_s"])
    return out


def med(xs):
    return statistics.median(xs)


def _timed(speed, arm, key):
    return [p.get(key) for st in speed["steps"][WARM:] for p in st["presentations"] if p["arm"] == arm]


def speed_read(speed):
    W = walls(speed)
    out = {"self_pairs": {arm: med([b / a for a, b in zip(W[(arm, "a")], W[(arm, "b")])]) for arm in ARMS},
           "per_draw": {}}
    taus = [m["sync"] / 1e3 for m in _timed(speed, "off", "mean_copy_ms") if m and "sync" in m]
    tau = med(taus) if taus else None
    D = PREFETCHED * tau if tau else None
    for x in "ab":
        o, n = W[("off", x)], W[("on", x)]
        d = med([p - q for p, q in zip(o, n)])
        out["per_draw"][x] = {"S": med([p / q for p, q in zip(o, n)]), "d_s": d, "h": d / D if D else None,
                              "medians": {"off": med(o), "on": med(n)}}
    pd = out["per_draw"]
    S = min(pd["a"]["S"], pd["b"]["S"])
    stall = [v for v in _timed(speed, "on", "stall_ms") if v is not None]
    slack = [v for v in _timed(speed, "on", "slack_ms") if v is not None]
    bpfs = [b for b in _timed(speed, "on", "bpf") if b]
    consumed = sum(b.get("consumed", 0) for b in bpfs)
    out["reporting"] = {
        "S_min": S, "band": BAND, "inside": BAND[0] <= S <= BAND[1],
        "tau_s": tau, "D_s": D, "D_bytes": PREFETCHED * STAGING_BYTES,
        "h": {x: pd[x]["h"] for x in "ab"}, "hidden_band": HIDDEN_BAND,
        "h_inside": all(pd[x]["h"] is not None and HIDDEN_BAND[0] <= pd[x]["h"] <= HIDDEN_BAND[1] for x in "ab"),
        "stall_ms_median": med(stall) if stall else None, "slack_ms_median": med(slack) if slack else None,
        "ready_share_host_time": sum(b.get("ready", 0) for b in bpfs) / consumed if consumed else None}
    if not all(SELF_LO <= v <= SELF_HI for v in out["self_pairs"].values()):
        out["P2"] = {"verdict": "UNTESTED", "why": "self-pairs", "detail": f"a self-pair outside [{SELF_LO}, {SELF_HI}]",
                     "self_pairs": out["self_pairs"]}
        return out
    smax = max(pd["a"]["S"], pd["b"]["S"])
    v = "LICENSED" if S >= BAR else ("SLOWER" if smax <= SLOWER else "NO_GAIN")
    out["P2"] = {"verdict": v, "S": {x: pd[x]["S"] for x in "ab"}, "bar": BAR}
    return out


def p1g(speed):
    """The speed run's step-0 gradients: each on draw against off_a, within 3x off_b's spread (floor 0.01), cosine 0.999."""
    try:
        p0 = {f"{p['arm']}_{p['draw']}": p["grads_vs_ref"] for p in speed["steps"][0]["presentations"]}
        r = p0["off_b"]["max_rel"]
        bar = max(G_REL_FACTOR * r, G_REL_FLOOR)
        on = {k: p0[k] for k in ("on_a", "on_b")}
        if any(v.get("max_rel") is None or v.get("cosine") is None for v in on.values()):
            raise KeyError("incomplete")
    except (KeyError, TypeError, IndexError, AttributeError):
        return {"verdict": "UNTESTED", "why": "the step-0 comparisons are missing"}
    ok = all(v["max_rel"] <= bar and v["cosine"] >= G_COS for v in on.values())
    return {"verdict": "HELD" if ok else "FALSIFIED", "bar_max_rel": bar, "off_b_max_rel": r,
            "on": {k: {"max_rel": v["max_rel"], "cosine": v["cosine"]} for k, v in on.items()}}


def p1s(speed):
    """Every step's four presentations' losses: off_a and off_b agree (control), and on_a, on_b equal off_a's bits."""
    if speed is None or not speed.get("steps"):
        return {"verdict": "UNTESTED", "why": "no speed record"}
    bad = []
    for st in speed["steps"]:
        h = {f"{p['arm']}_{p['draw']}": tuple(p.get("losses_hex") or ()) for p in st.get("presentations", [])
             if "error" not in p}
        if "off_a" in h and "off_b" in h and h["off_a"] != h["off_b"]:
            return {"verdict": "UNTESTED", "why": f"step {st['step']}: off_a and off_b differ (the forward does not "
                                                  "repeat itself)"}
        if "off_a" in h:
            bad += [f"step {st['step']} {k}" for k in ("on_a", "on_b") if k in h and h[k] != h["off_a"]]
    return {"verdict": "FALSIFIED", "where": bad[:8]} if bad else {"verdict": "HELD"}


def p3(speed):
    """Per draw: the largest timed-step allocated peak of on minus that of off (bar one staging + 16 MiB)."""
    steps = [st for st in (speed or {}).get("steps", [])[WARM:] if len(st.get("presentations") or []) == 4
             and all("peak_alloc" in p for p in st["presentations"])]
    if not steps:
        return {"verdict": "UNTESTED", "why": "no timed step with both"}
    peak, res = {}, {}
    for st in steps:
        for p in st["presentations"]:
            k = (p["arm"], p["draw"])
            peak[k] = max(peak.get(k, 0), p["peak_alloc"])
            res[k] = max(res.get(k, 0), p.get("peak_reserved") or 0)
    d = {x: peak[("on", x)] - peak[("off", x)] for x in "ab"}
    dr = {x: res[("on", x)] - res[("off", x)] for x in "ab"}
    return {"verdict": "HELD" if max(d.values()) <= MEM_BAR else "FALSIFIED", "delta_bytes": d, "bar_bytes": MEM_BAR,
            "delta_vs_one_staging": {x: v - STAGING_BYTES for x, v in d.items()}, "reserved_delta_bytes": dr,
            "reserved_inside_report": max(dr.values()) <= RESERVED_REPORT,
            "on_peak_vs_p140_stock": {x: peak[("on", x)] - P140_STOCK_PEAK for x in "ab"}}


def _probe_binding(tag, rec, n=N_LAYERS):
    g = int(tag[1])
    arm = "on" if "_on_" in tag else "off"
    bad = []
    for st in rec.get("steps", []):
        if st.get("guarded"):
            continue                                   # a library guard ran in this call (BPF-PREREG.md, P1 rule 1)
        cold = st.get("step") == 0
        if st.get("rpr") != plan_counts(g, n):
            bad.append(f"{tag} step {st.get('step')}: plans {st.get('rpr')} not {plan_counts(g, n)}")
        if st.get("by_policy") != stagings(arm, cold, n):
            bad.append(f"{tag} step {st.get('step')}: stagings {st.get('by_policy')} not {stagings(arm, cold, n)}")
        if not bpf_ok(arm, st.get("bpf"), n):
            bad.append(f"{tag} step {st.get('step')}: BPF {st.get('bpf')}")
    return bad


def _seq(rec):
    return [(tuple(s.get("losses_hex", ())), s.get("grad_sha")) for s in rec.get("steps", [])], rec.get("adapter_sha_end")


def _identity(arms, g, n=N_LAYERS):
    tags = [f"P{g}_{m}" for m in ("off_1", "on_1", "off_2", "on_2")]
    for t in tags:
        r = arms.get(t)
        if r is None:
            return {"verdict": "UNTESTED", "reason": f"{t} missing"}
        if r.get("error"):
            return {"verdict": "UNTESTED", "reason": f"{t} raised {r['error']}"}
        if len(r.get("steps", [])) != PROBE_STEPS or r.get("adapter_sha_end") is None:
            return {"verdict": "UNTESTED", "reason": f"{t}: {len(r.get('steps', []))} steps or no end fingerprint"}
        if r.get("adapter_sha_at_start") != arms[tags[0]].get("adapter_sha_at_start"):
            return {"verdict": "UNTESTED", "reason": f"{t} did not start from the snapshot"}
    bind = sum((_probe_binding(t, arms[t], n) for t in tags), [])
    if bind:
        return {"verdict": "UNTESTED", "reason": "the probe's binding failed", "binding": bind[:8]}
    off1, on1, off2, on2 = (arms[t] for t in tags)
    if _seq(off1) != _seq(off2):
        return {"verdict": "UNTESTED", "reason": "the control does not reproduce itself (off_1 != off_2)"}
    diff = [t for t, r in ((tags[1], on1), (tags[3], on2)) if _seq(r) != _seq(off1)]
    return {"verdict": "FALSIFIED", "reason": f"{diff} differ from off_1 in bytes"} if diff else {"verdict": "HELD"}


def probe_reads(probe, n=N_LAYERS):
    """P1 (moe_group 1), P1x (moe_group 4) and P4 (held-out after the moe_group 1 arms)."""
    if probe is None or probe.get("error"):
        why = "the probe record is missing" if probe is None else f"the probe did not run: {probe['error']}"
        u = {"verdict": "UNTESTED", "reason": why}
        return u, dict(u), dict(u)
    arms = probe.get("arms") or {}
    p1, p1x = _identity(arms, 1, n), _identity(arms, 4, n)
    tags = ("P1_off_1", "P1_on_1", "P1_off_2", "P1_on_2")
    hx = {t: (arms.get(t) or {}).get("heldout_hex") for t in tags}
    if any(arms.get(t) is None or arms[t].get("error") or hx[t] is None for t in tags):
        p4 = {"verdict": "UNTESTED", "reason": "a moe_group 1 arm or its held-out loss is missing"}
    elif hx["P1_off_1"] != hx["P1_off_2"]:
        p4 = {"verdict": "UNTESTED", "reason": "the control's held-out losses differ"}
    else:
        p4 = {"verdict": "HELD" if hx["P1_on_1"] == hx["P1_on_2"] == hx["P1_off_1"] else "FALSIFIED", "hex": hx}
    return p1, p1x, p4


def reduce(recs, n=N_LAYERS):
    out = {"reasons": []}
    out["P1"], out["P1x"], out["P4"] = probe_reads(recs["probe"], n)
    if recs["warmup"] is None:
        out.update(verdict="VOID", reasons=["the warm-up record is missing"])
        return out
    if recs["speed"] is not None:
        out["P1g"], out["P1s"], out["P3"] = p1g(recs["speed"]), p1s(recs["speed"]), p3(recs["speed"])
    r1 = section1(recs)
    if r1:
        out.update(verdict="VOID", reasons=r1)
        return out
    raised = first_raise(recs)
    if raised is not None:
        v, why = section2(raised)
        out.update(verdict=v, reasons=[why])
        return out
    r34 = section3(recs["warmup"], n) + section4(recs["census"], recs["speed"], n)
    if r34:
        out.update(verdict="VOID", reasons=r34)
        return out
    out["verdict"] = "VALID"
    c = recs["census"]["arms"]
    out["census"] = {"on-off": _sub(c["on"]["flagged_syncs"], c["off"]["flagged_syncs"]), "registered": 0, "arms": c}
    sr = speed_read(recs["speed"])
    out["P2"] = sr.pop("P2")
    out["speed"] = sr
    return out


def _sub(a, b):
    return None if a is None or b is None else a - b


# ------------------------------------------------------------------------------------------------------- self-test --

def _fake(walls=None, peak_extra=None, mean_copy_ms=15.0, cos_on=0.99992, rel_on=0.02, rel_offb=0.021):
    """A VALID reading: walls per arm (seconds), step-to-step jitter, the registered order and counters."""
    walls = walls or {"off": 2.24, "on": 1.70}
    peak_extra = STAGING_BYTES if peak_extra is None else peak_extra
    versions = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "gnf4": "0.51.0",
                "gnf4_commit": PINS["gnf4_commit"], "e4b": "0.59.0", "e4b_commit": "a" * 40, "e4b_sha_env": "a" * 40,
                "model_revision": PINS["model_revision"], "gpu": "NVIDIA GeForce RTX 5090", "cc": [12, 0],
                "cublas_workspace_config": ":4096:8"}
    common = {"versions": versions, "recipe": copy.deepcopy(RECIPE), "n_fast": 48, "n_offloaded": 48,
              "ckpt": {"layers": 48, "skipped": None, "mode": "reentrant"}, "adapter_sha_snapshot": "s"}
    zero = {k: 0 for k in BPF_KEYS}
    steady_on = {**zero, "issued": 47, "consumed": 47, "ready": 30, "in_flight": 17, "backward_sync": 1}
    learn = {**zero, "linked": 47, "backward_sync": 48}
    calls = [{"arm": "off", "stagings": 336, "by_policy": {"sync": 336}, "bpf": dict(zero)},
             {"arm": "on", "stagings": 96, "by_policy": {"sync": 96}, "bpf": dict(learn)}]
    warm = {**common, "calls": calls, "error": None}
    census = {**common, "arms": {
        "off": {"flagged_syncs": 209, "by_policy": {"sync": 96}, "bpf": dict(zero), "rpr": plan_counts(1)},
        "on": {"flagged_syncs": 209, "by_policy": {"sync": 49, "prefetch": 47}, "bpf": dict(steady_on),
               "rpr": plan_counts(1)}}, "error": None}
    steps = []
    first = True
    for s in range(STEPS):
        jit = 0.001 * (s % 3) + (0.2 if (s // 6) % 2 else 0.0)        # a slow level every other six steps (relative)
        pres = []
        for pos, (arm, draw) in enumerate(order(s)):
            p = {"position": pos + 1, "arm": arm, "draw": draw, "wall_s": walls[arm] * (1 + jit),
                 "losses_hex": [f"0x1.{s % 9}p+0"] * 4, "by_policy": stagings(arm, first),
                 "peak_alloc": 8 * 2 ** 30 + (peak_extra if arm == "on" else 0),
                 "peak_reserved": 9 * 2 ** 30 + (STAGING_BYTES if arm == "on" else 0),
                 "rpr": plan_counts(1), "bpf": dict(steady_on if arm == "on" else zero),
                 "mean_copy_ms": {"sync": mean_copy_ms} if arm == "off" else {"sync": mean_copy_ms, "prefetch": 16.0},
                 "stall_ms": 120.0 if arm == "on" else 0.0, "slack_ms": 300.0 if arm == "on" else 0.0}
            first = False
            if s == 0:
                p["grads_vs_ref"] = {"cosine": 1.0, "max_rel": 0.0} if (arm, draw) == ("off", "a") else (
                    {"cosine": 0.99992, "max_rel": rel_offb} if arm == "off" else {"cosine": cos_on, "max_rel": rel_on})
            pres.append(p)
        steps.append({"step": s, "presentations": pres})
    speed = {**common, "steps": steps, "error": None, "adapter_sha_at_start": "s"}
    parms = {}
    for t in PROBE_TAGS:
        g = int(t[1])
        arm = "on" if "_on_" in t else "off"
        parms[t] = {"tag": t, "adapter_sha_at_start": "h0", "adapter_sha_end": f"h1{g}",
                    "steps": [{"step": i, "losses_hex": [f"0x1.{g}p+0"] * 4, "grad_sha": f"g{g}{i}",
                               "rpr": plan_counts(g), "bpf": dict(steady_on if arm == "on" else zero),
                               "by_policy": stagings(arm, i == 0), "guarded": False} for i in range(PROBE_STEPS)]}
        if g == 1:
            parms[t]["heldout_hex"] = "0x1.1p+0"
    parms["P4_off_1"]["steps"][0].update(guarded=True, rpr={"built": 999}, by_policy={"sync": 400})
    probe = {**common, "error": None, "arms": parms}
    return {"warmup": warm, "census": census, "speed": speed, "probe": probe}


def self_test():
    cases = []

    def case(name, recs, want, **kv):
        got = reduce(copy.deepcopy(recs))
        ok = got["verdict"] == want and all(_dig(got, k) == v for k, v in kv.items())
        cases.append(name)
        assert ok, (name, want, kv, got["verdict"], got.get("reasons"), {k: _dig(got, k) for k in kv})
        return got

    assert order(0) == [("off", "a"), ("on", "a"), ("on", "b"), ("off", "b")]
    assert stagings("off", True) == {"sync": 96} and stagings("on", False) == {"sync": 48, "prefetch": 47}
    assert plan_counts(1)["reused"] == 192 and plan_counts(4)["reused"] == 48 and MEM_BAR == 356_515_840
    cases.append("counts")
    v = case("a PCIe 4.0-like gain: LICENSED", _fake(), "VALID", **{
        "P2.verdict": "LICENSED", "P1.verdict": "HELD", "P1x.verdict": "HELD", "P1g.verdict": "HELD",
        "P1s.verdict": "HELD", "P3.verdict": "HELD", "P4.verdict": "HELD"})
    assert abs(v["speed"]["per_draw"]["a"]["S"] - 2.24 / 1.70) < 1e-9 and v["census"]["on-off"] == 0
    assert abs(v["speed"]["reporting"]["D_s"] - 47 * 0.015) < 1e-9 and v["speed"]["reporting"]["inside"]
    case("1.04: NO_GAIN", _fake({"off": 1.56, "on": 1.50}), "VALID", **{"P2.verdict": "NO_GAIN"})
    case("1.05: LICENSED", _fake({"off": 1.576, "on": 1.50}), "VALID", **{"P2.verdict": "LICENSED"})
    case("slower: SLOWER", _fake({"off": 1.50, "on": 1.56}), "VALID", **{"P2.verdict": "SLOWER"})
    case("about even: NO_GAIN", _fake({"off": 1.50, "on": 1.505}), "VALID", **{"P2.verdict": "NO_GAIN"})
    r = _fake()
    for st in r["speed"]["steps"]:
        for p in st["presentations"]:
            if p["arm"] == "on" and p["draw"] == "b":
                p["wall_s"] *= 1.03
    case("a self-pair at 1.03", r, "VALID", **{"P2.verdict": "UNTESTED", "P2.why": "self-pairs"})
    r = _fake()
    r["speed"]["steps"][5]["presentations"][2]["wall_s"] *= 3
    case("one outlier presentation", r, "VALID", **{"P2.verdict": "LICENSED"})
    # section 1
    for k, bad in (("torch", "2.9.0+cu128"), ("gnf4_commit", "b" * 40), ("model_revision", "c" * 40),
                   ("cublas_workspace_config", None), ("e4b_sha_env", "b" * 40)):
        r = _fake()
        for rec in r.values():
            rec["versions"] = dict(rec["versions"], **{k: bad})
        case(f"off-pin {k}", r, "VOID")
    r = _fake()
    r["speed"]["versions"] = dict(r["speed"]["versions"], transformers="5.27.1")
    case("mixed stacks", r, "VOID")
    for key, val in (("n_fast", 47), ("n_offloaded", 0), ("ckpt", {"layers": 48, "mode": "offload"})):
        r = _fake()
        r["census"][key] = val
        case(f"{key} = {val}", r, "VOID")
    r = _fake()
    r["warmup"] = None
    case("the warm-up missing", r, "VOID", **{"P1.verdict": "HELD"})
    # section 2
    r = _fake()
    r["warmup"]["calls"][1] = {"arm": "on", "error": {"type": OOM, "message": "x"}}
    r["warmup"]["error"] = {"arm": "on", "type": OOM, "message": "x"}
    r["census"] = r["speed"] = None
    case("an on OOM in the warm-up", r, "REFUSED_MEMORY", **{"P1.verdict": "HELD"})
    r["warmup"]["error"]["arm"] = "off"
    case("an off OOM in the warm-up", r, "VOID")
    r["warmup"]["error"] = {"arm": "on", "type": "RoutePlanMismatchError", "message": "x"}
    case("a route-plan mismatch", r, "VOID")
    r = _fake()
    r["speed"]["steps"] = r["speed"]["steps"][:5]
    r["speed"]["error"] = {"arm": "on", "draw": "a", "step": 4, "type": OOM, "message": "x"}
    v = case("an on OOM in the speed run", r, "REFUSED_MEMORY")
    assert v["P3"]["verdict"] == "HELD" and v["P1s"]["verdict"] == "HELD"
    r["speed"]["error"]["type"] = "RuntimeError"
    case("another raise in the speed run", r, "VOID")
    # section 3
    r = _fake()
    r["warmup"]["calls"][1]["bpf"]["issued"] = 47
    case("the warm-up's on call issued (it should only learn)", r, "VOID")
    r = _fake()
    r["warmup"]["calls"][1]["by_policy"] = {"sync": 49, "prefetch": 47}
    case("the warm-up's on call prefetched", r, "VOID")
    r = _fake()
    r["warmup"]["calls"][0]["stagings"] = 96
    case("the warm-up's off call without its guard", r, "VOID")
    r = _fake()
    r["warmup"]["calls"].reverse()
    case("warm-up order", r, "VOID")
    # section 4
    r = _fake()
    r["census"]["arms"]["on"]["by_policy"] = {"sync": 96}
    case("the census's on did not prefetch", r, "VOID")
    r = _fake()
    r["census"] = None
    case("census missing", r, "VOID")
    r = _fake()
    r["speed"]["steps"].pop()
    case("33 steps", r, "VOID")
    r = _fake()
    p = r["speed"]["steps"][9]["presentations"]
    p[0], p[1] = p[1], p[0]
    case("a step out of order", r, "VOID")
    r = _fake()
    r["speed"]["steps"][0]["presentations"][0]["by_policy"] = {"sync": 95}
    case("first presentation warm", r, "VOID")
    r = _fake()
    next(p for p in r["speed"]["steps"][7]["presentations"] if p["arm"] == "on")["by_policy"] = {"sync": 95}
    case("an on presentation without prefetch", r, "VOID")
    r = _fake()
    next(p for p in r["speed"]["steps"][7]["presentations"] if p["arm"] == "on")["bpf"]["unused"] = 1
    case("binding: an unused prefetch", r, "VOID")
    r = _fake()
    next(p for p in r["speed"]["steps"][7]["presentations"] if p["arm"] == "on")["bpf"]["linked"] = 1
    case("binding: a relearned link", r, "VOID")
    r = _fake()
    next(p for p in r["speed"]["steps"][3]["presentations"] if p["arm"] == "off")["bpf"]["issued"] = 47
    case("binding: off issued", r, "VOID")
    r = _fake()
    pr = next(p for p in r["speed"]["steps"][11]["presentations"] if p["arm"] == "on")
    pr["rpr"] = dict(pr["rpr"], reused=191)
    case("binding: one plan not reused", r, "VOID")
    r = _fake()
    del r["speed"]["steps"][0]["presentations"][2]["grads_vs_ref"]
    case("a step-0 comparison missing", r, "VOID", **{"P1g.verdict": "UNTESTED"})
    # P1g
    case("P1g: a gross gradient difference", _fake(rel_on=0.2), "VALID", **{"P1g.verdict": "FALSIFIED"})
    case("P1g: a low cosine", _fake(cos_on=0.99), "VALID", **{"P1g.verdict": "FALSIFIED"})
    case("P1g: within 3x off_b", _fake(rel_on=0.06), "VALID", **{"P1g.verdict": "HELD"})
    case("P1g: the floor, then past it", _fake(rel_offb=0.0, rel_on=0.011), "VALID", **{"P1g.verdict": "FALSIFIED"})
    case("P1g: the floor when off_b repeats exactly", _fake(rel_offb=0.0, rel_on=0.009), "VALID",
         **{"P1g.verdict": "HELD"})
    # P1s
    r = _fake()
    next(p for p in r["speed"]["steps"][12]["presentations"] if (p["arm"], p["draw"]) == ("on", "b"))["losses_hex"] = ["x"] * 4
    case("P1s FALSIFIED", r, "VALID", **{"P1s.verdict": "FALSIFIED"})
    r = _fake()
    next(p for p in r["speed"]["steps"][12]["presentations"] if (p["arm"], p["draw"]) == ("off", "b"))["losses_hex"] = ["x"] * 4
    case("P1s control fails", r, "VALID", **{"P1s.verdict": "UNTESTED"})
    # P3
    case("P3 at one staging + 17 MiB", _fake(peak_extra=STAGING_BYTES + 17 * 2 ** 20), "VALID", **{"P3.verdict": "FALSIFIED"})
    case("P3 at one staging + 16 MiB", _fake(peak_extra=MEM_BAR), "VALID", **{"P3.verdict": "HELD"})
    # P1, P1x, P4
    r = _fake()
    r["probe"]["arms"]["P1_on_2"]["steps"][2]["grad_sha"] = "x"
    case("P1 FALSIFIED", r, "VALID", **{"P1.verdict": "FALSIFIED", "P1x.verdict": "HELD"})
    r = _fake()
    r["probe"]["arms"]["P4_on_1"]["adapter_sha_end"] = "x"
    case("P1x FALSIFIED", r, "VALID", **{"P1x.verdict": "FALSIFIED", "P1.verdict": "HELD"})
    r = _fake()
    r["probe"]["arms"]["P1_off_2"]["adapter_sha_end"] = "x"
    case("P1 control does not reproduce", r, "VALID", **{"P1.verdict": "UNTESTED"})
    r = _fake()
    r["probe"]["arms"]["P1_on_1"]["steps"][1]["bpf"]["issued"] = 0
    case("P1 binding: an on step that did not prefetch", r, "VALID", **{"P1.verdict": "UNTESTED"})
    r = _fake()
    r["probe"]["arms"]["P4_on_1"]["steps"][1]["rpr"] = plan_counts(1)
    case("P1x binding: g = 1 plan counts at g = 4", r, "VALID", **{"P1x.verdict": "UNTESTED"})
    r = _fake()
    r["probe"]["arms"]["P1_on_2"]["heldout_hex"] = "0x1.2p+0"
    case("P4 FALSIFIED", r, "VALID", **{"P4.verdict": "FALSIFIED"})
    r = _fake()
    r["probe"]["arms"]["P1_off_2"]["heldout_hex"] = "0x1.2p+0"
    case("P4 control differs", r, "VALID", **{"P4.verdict": "UNTESTED"})
    r = _fake()
    r["probe"] = {**{k: r["probe"][k] for k in r["probe"] if k != "arms"}, "error": {"type": "RuntimeError", "message": "det"}}
    case("the probe refused", r, "VALID", **{"P1.verdict": "UNTESTED", "P1x.verdict": "UNTESTED", "P4.verdict": "UNTESTED"})
    print(f"bpf_reduce self-test OK ({len(cases)} cases)")
    return 0


def _dig(d, path):
    for k in path.split("."):
        d = (d or {}).get(k)
    return d


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dir")
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    v = reduce(_load(a.dir))
    with open(a.out, "w") as f:
        json.dump(v, f, indent=1, sort_keys=True, default=str)
    show = {k: (v.get(k) or {}).get("verdict") if isinstance(v.get(k), dict) else v.get(k)
            for k in ("verdict", "P1", "P1x", "P1g", "P1s", "P2", "P3", "P4")}
    print("BPF_VERDICT " + json.dumps({**show, "reasons": v.get("reasons", [])[:6]}, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
