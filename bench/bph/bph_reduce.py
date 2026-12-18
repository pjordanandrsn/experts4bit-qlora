#!/usr/bin/env python3
"""bph_reduce.py -- lane BPH's reducer (bench/bph/BPH-PREREG.md, "The rule" and "Predictions"). Reads ``warmup.json``,
``census.json``, ``speed.json``, ``busy.json`` and ``probe.json`` from ``--dir`` (written by ``bph_box.py``) and writes
``verdict.json``. BPF's reducer (bench/bpf/bpf_reduce.py) per block: the moe_group 1 block (off1, on1) and the moe_group 4
block (off4, on4).

The reading's verdict, in the registered order: VOID (section 1), then the first raise (section 2: REFUSED_MEMORY after an
out-of-memory error in an ``on1`` or ``on4`` call, else VOID), then the completeness and binding terms (sections 3 and 4:
VOID), else VALID. P1, P1x and P4 (the probe) are scored under every verdict; P1g, P1s and P3 per block where the speed
run exists; Q1 (moe_group 1) and Q4 (moe_group 4) only on a VALID reading, each alone (UNTESTED (self-pairs) before
LICENSED / NO_GAIN / SLOWER). The busy shares and the host's class are REPORTING and gate nothing.

    python bph_reduce.py --dir DIR --out verdict.json
    python bph_reduce.py --self-test
"""
import argparse
import copy
import json
import os
import statistics
import sys

ARMS = ("off1", "on1", "off4", "on4")
BLOCKS = ((1, ("off1", "on1")), (4, ("off4", "on4")))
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
HIDDEN_BAND = (0.5, 1.0)
GPU_BOUND, HOST_BOUND = 0.90, 0.70                     # the host's class, from off1's busy share (REPORTING)
UNINFORMATIVE = {                                       # Amendment 2, A2.3: reported, and labelled as carrying nothing
    "reserved_delta_bytes": "the allocator's reserve only grows within a process: a later peak includes an earlier one",
    "reserved_inside_report": "the same",
    "on_peak_vs_p140_stock": "a moe_group 4 step against P140's stock moe_group 1 loop, for the g = 4 block"}
MEM_BAR = STAGING_BYTES + 16 * 2 ** 20                  # 356,515,840 B
RESERVED_REPORT = STAGING_BYTES + 64 * 2 ** 20
P140_STOCK_PEAK = 8.41e9
G_REL_FACTOR, G_REL_FLOOR, G_COS = 3.0, 1e-2, 0.999     # P1g
PINS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "gnf4": "0.51.0",
        "gnf4_commit": "30adb1bfa76f95f9ce4a4c29734b8f36de907eca",
        "model_revision": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", "cublas_workspace_config": ":4096:8"}
RECIPE = {"seq": 2048, "mb_rows": 2, "accum": 4, "warm": 2, "timed": 32, "seed": 3407, "lr": 2e-4, "r": 16, "alpha": 16,
          "arms": list(ARMS), "blocks": [[g, list(a)] for g, a in BLOCKS], "rows": [list(r) for r in ROWS],
          "probe_steps": PROBE_STEPS}
PROBE_TAGS = ("P4_off_1", "P4_on_1", "P4_off_2", "P4_on_2", "P1_off_1", "P1_on_1", "P1_off_2", "P1_on_2")
BPF_KEYS = ("linked", "issued", "consumed", "ready", "in_flight", "unused", "backward_sync")
OOM = "OutOfMemoryError"


def kind(arm):
    """``off`` or ``on``: BPF's arm, whose stagings and counters do not depend on moe_group."""
    return "on" if arm.startswith("on") else "off"


def group_of(arm):
    return int(arm[-1])


def block_order(s, arms):
    row = ROWS[s % 2]
    first, second = ("a", "b") if (s // 2) % 2 == 0 else ("b", "a")
    return [(arms[i], first) for i in row] + [(arms[i], second) for i in reversed(row)]


def order(s):
    """The registered order of step ``s`` (bph_box.py's, restated: the tests hold the two equal)."""
    blocks = [arms for _, arms in BLOCKS]
    if (s // 4) % 2:
        blocks = blocks[::-1]
    return [x for arms in blocks for x in block_order(s, arms)]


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
    return {k: read(f"{k}.json") for k in ("warmup", "census", "speed", "busy", "probe")}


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
    if typ == OOM and arm in ("on1", "on4"):
        return "REFUSED_MEMORY", f"an out-of-memory error in the {where}'s {arm} call"
    return "VOID", f"the {where}'s {arm} raised {typ}: {msg[:200]}"


def section3(warm, n=N_LAYERS):
    reasons = []
    calls = warm.get("calls", [])
    if [c.get("arm") for c in calls] != list(ARMS):
        return [f"the warm-up's calls are {[c.get('arm') for c in calls]}, not {list(ARMS)}"]
    off1, on1, off4, on4 = calls
    for c in (off1, off4):
        bp = c.get("by_policy") or {}
        if not (c.get("stagings") or 0) > 2 * n or set(bp) != {"sync"} or not bpf_ok("off", c.get("bpf")):
            reasons.append(f"the warm-up's {c['arm']} call: stagings {c.get('stagings')} {bp}, BPF {c.get('bpf')}; "
                           f"registered more than {2 * n}, all sync, BPF all 0")
    if on1.get("by_policy") != {"sync": 2 * n} or not learning_ok(on1.get("bpf"), n):
        reasons.append(f"the warm-up's on1 call: {on1.get('by_policy')}, BPF {on1.get('bpf')}; registered "
                       f"{{'sync': {2 * n}}}, linked {n - 1}, backward_sync {n}, the rest 0")
    if on4.get("by_policy") != stagings("on", True, n) or not bpf_ok("on", on4.get("bpf"), n):
        reasons.append(f"the warm-up's on4 call: {on4.get('by_policy')}, BPF {on4.get('bpf')}; registered "
                       f"{stagings('on', True, n)} with the steady counters")
    return reasons


def section4(census, speed, n=N_LAYERS):
    reasons = []
    arms = (census or {}).get("arms") or {}
    if census is None or set(arms) != set(ARMS):
        reasons.append("the census record is missing or incomplete")
    else:
        for arm in ARMS:
            a = arms[arm]
            if a.get("by_policy") != stagings(kind(arm), True, n) or not bpf_ok(kind(arm), a.get("bpf"), n) \
                    or a.get("rpr") != plan_counts(group_of(arm), n):
                reasons.append(f"the census's {arm}: {a.get('by_policy')}, BPF {a.get('bpf')}, plans {a.get('rpr')} "
                               "(binding)")
    if speed is None:
        return reasons + ["the speed record is missing"]
    steps = speed.get("steps") or []
    if len(steps) != STEPS or any(len(s.get("presentations") or []) != 8 for s in steps):
        return reasons + [f"the speed run has {len(steps)} steps / {[len(s.get('presentations') or []) for s in steps]} "
                          f"presentations, not {STEPS} x 8"]
    if speed.get("adapter_sha_at_start") != speed.get("adapter_sha_snapshot"):
        reasons.append("the speed run did not start from the snapshot")
    first = True
    for s, st in enumerate(steps):
        want = order(s)
        got = [(p.get("arm"), p.get("draw")) for p in st["presentations"]]
        if got != want or [p.get("position") for p in st["presentations"]] != list(range(1, 9)):
            reasons.append(f"step {s}: order {got}, registered {want}")
            first = False
            continue
        for p in st["presentations"]:
            tag = f"step {s} {p['arm']}_{p['draw']}"
            stg = stagings(kind(p["arm"]), first, n)
            if p.get("by_policy") != stg:
                reasons.append(f"{tag}: stagings {p.get('by_policy')}, not {stg}")
            if p.get("rpr") != plan_counts(group_of(p["arm"]), n):
                reasons.append(f"{tag}: plan counters {p.get('rpr')}, not {plan_counts(group_of(p['arm']), n)} "
                               "(binding)")
            if not bpf_ok(kind(p["arm"]), p.get("bpf"), n):
                reasons.append(f"{tag}: BPF counters {p.get('bpf')} (binding)")
            if s == 0 and (p.get("grads_vs_ref") or {}).get("cosine") is None:
                reasons.append(f"step 0 {p['arm']}_{p['draw']}: no gradient comparison")
            first = False
    return reasons[:40]


def walls(speed, block):
    """{(arm, draw): [wall at each timed step]} for one block's two arms."""
    out = {(a, d): [] for a in block for d in "ab"}
    for st in speed["steps"][WARM:]:
        for p in st["presentations"]:
            if p["arm"] in block:
                out[(p["arm"], p["draw"])].append(p["wall_s"])
    return out


def med(xs):
    return statistics.median(xs)


def _timed(speed, arm, key):
    return [p.get(key) for st in speed["steps"][WARM:] for p in st["presentations"] if p["arm"] == arm]


def speed_read(speed, g, block):
    """BPF's P2 on one block: the self-pairs first, then S per draw against the bar; REPORTING beside it."""
    off, on = block
    W = walls(speed, block)
    out = {"moe_group": g, "self_pairs": {arm: med([b / a for a, b in zip(W[(arm, "a")], W[(arm, "b")])])
                                          for arm in block}, "per_draw": {}}
    taus = [m["sync"] / 1e3 for m in _timed(speed, off, "mean_copy_ms") if m and "sync" in m]
    tau = med(taus) if taus else None
    D = PREFETCHED * tau if tau else None
    for x in "ab":
        o, n = W[(off, x)], W[(on, x)]
        d = med([p - q for p, q in zip(o, n)])
        out["per_draw"][x] = {"S": med([p / q for p, q in zip(o, n)]), "d_s": d, "h": d / D if D else None,
                              "medians": {off: med(o), on: med(n)}}
    pd = out["per_draw"]
    S = min(pd["a"]["S"], pd["b"]["S"])
    stall = [v for v in _timed(speed, on, "stall_ms") if v is not None]
    slack = [v for v in _timed(speed, on, "slack_ms") if v is not None]
    bpfs = [b for b in _timed(speed, on, "bpf") if b]
    consumed = sum(b.get("consumed", 0) for b in bpfs)
    out["reporting"] = {
        "S_min": S, "tau_s": tau, "D_s": D, "D_bytes": PREFETCHED * STAGING_BYTES,
        "h": {x: pd[x]["h"] for x in "ab"}, "hidden_band": HIDDEN_BAND,
        "stall_ms_median": med(stall) if stall else None, "slack_ms_median": med(slack) if slack else None,
        "ready_share_host_time": sum(b.get("ready", 0) for b in bpfs) / consumed if consumed else None}
    if not all(SELF_LO <= v <= SELF_HI for v in out["self_pairs"].values()):
        out["verdict"] = {"verdict": "UNTESTED", "why": "self-pairs",
                          "detail": f"a self-pair outside [{SELF_LO}, {SELF_HI}]", "self_pairs": out["self_pairs"]}
        return out
    smax = max(pd["a"]["S"], pd["b"]["S"])
    v = "LICENSED" if S >= BAR else ("SLOWER" if smax <= SLOWER else "NO_GAIN")
    out["verdict"] = {"verdict": v, "S": {x: pd[x]["S"] for x in "ab"}, "bar": BAR}
    return out


def p1g(speed, block):
    """One block's step-0 gradients: each on draw against the block's off_a, within 3x its off_b's spread (floor 0.01),
    cosine 0.999."""
    off, on = block
    try:
        p0 = {f"{p['arm']}_{p['draw']}": p.get("grads_vs_ref") for p in speed["steps"][0]["presentations"]
              if p.get("arm") in block}
        r = (p0[f"{off}_b"] or {}).get("max_rel")
        bar = max(G_REL_FACTOR * r, G_REL_FLOOR)
        ons = {k: p0[k] for k in (f"{on}_a", f"{on}_b")}
        if r is None or any(v is None or v.get("max_rel") is None or v.get("cosine") is None for v in ons.values()):
            raise KeyError("incomplete")
    except (KeyError, TypeError, IndexError, AttributeError):
        return {"verdict": "UNTESTED", "why": "the step-0 comparisons are missing"}
    ok = all(v["max_rel"] <= bar and v["cosine"] >= G_COS for v in ons.values())
    return {"verdict": "HELD" if ok else "FALSIFIED", "bar_max_rel": bar, "off_b_max_rel": r,
            "on": {k: {"max_rel": v["max_rel"], "cosine": v["cosine"]} for k, v in ons.items()}}


def p1s(speed, block):
    """One block, every step: off_a and off_b agree (control), and on_a, on_b equal off_a's bits."""
    off, on = block
    if speed is None or not speed.get("steps"):
        return {"verdict": "UNTESTED", "why": "no speed record"}
    bad, seen = [], 0
    for st in speed["steps"]:
        h = {f"{p['arm']}_{p['draw']}": tuple(p.get("losses_hex") or ()) for p in st.get("presentations", [])
             if "error" not in p and p.get("arm") in block}
        if f"{off}_a" in h and f"{off}_b" in h and h[f"{off}_a"] != h[f"{off}_b"]:
            return {"verdict": "UNTESTED", "why": f"step {st['step']}: {off}_a and {off}_b differ (the forward does not "
                                                  "repeat itself)"}
        if f"{off}_a" in h:
            seen += 1
            bad += [f"step {st['step']} {k}" for k in (f"{on}_a", f"{on}_b") if k in h and h[k] != h[f"{off}_a"]]
    if not seen:
        return {"verdict": "UNTESTED", "why": "no step of this block ran"}
    return {"verdict": "FALSIFIED", "where": bad[:8]} if bad else {"verdict": "HELD"}


def p3(speed, block):
    """One block, per draw: the largest timed-step allocated peak of on minus that of off (bar one staging + 16 MiB)."""
    off, on = block
    steps = [st for st in (speed or {}).get("steps", [])[WARM:] if len(st.get("presentations") or []) == 8
             and all("peak_alloc" in p for p in st["presentations"])]
    if not steps:
        return {"verdict": "UNTESTED", "why": "no timed step with both"}
    peak, res = {}, {}
    for st in steps:
        for p in st["presentations"]:
            if p["arm"] not in block:
                continue
            k = (p["arm"], p["draw"])
            peak[k] = max(peak.get(k, 0), p["peak_alloc"])
            res[k] = max(res.get(k, 0), p.get("peak_reserved") or 0)
    if any((a, x) not in peak for a in block for x in "ab"):
        return {"verdict": "UNTESTED", "why": "an arm-draw of this block has no timed peak"}
    d = {x: peak[(on, x)] - peak[(off, x)] for x in "ab"}
    dr = {x: res[(on, x)] - res[(off, x)] for x in "ab"}
    return {"verdict": "HELD" if max(d.values()) <= MEM_BAR else "FALSIFIED", "delta_bytes": d, "bar_bytes": MEM_BAR,
            "delta_vs_one_staging": {x: v - STAGING_BYTES for x, v in d.items()}, "reserved_delta_bytes": dr,
            "reserved_inside_report": max(dr.values()) <= RESERVED_REPORT,
            "on_peak_vs_p140_stock": {x: peak[(on, x)] - P140_STOCK_PEAK for x in "ab"},
            "uninformative": UNINFORMATIVE}


def busy_read(busy, speed):
    """REPORTING: each arm's busy and compute shares, the profiler's cost against the arm's timed median wall, and the
    host's class from off1's busy share (GPU-bound at 0.90 or more, host-bound at 0.70 or less, mixed between; no share,
    no class). Never a gate."""
    if busy is None:
        return {"class": None, "why": "no busy record"}
    arms = busy.get("arms") or {}
    out = {"arms": {}}
    for arm in ARMS:
        r = arms.get(arm) or {}
        timed = [p["wall_s"] for st in (speed or {}).get("steps", [])[WARM:] for p in st.get("presentations", [])
                 if p.get("arm") == arm and "wall_s" in p]
        tm = med(timed) if timed else None
        s0 = [p["wall_s"] for p in ((speed or {}).get("steps") or [{}])[0].get("presentations", [])
              if p.get("arm") == arm and p.get("draw") == "b" and "wall_s" in p]
        s0 = s0[0] if s0 else None                   # the arm's step-0 b draw: step 0's batches, not the cold a draw
        out["arms"][arm] = {k: r.get(k) for k in ("busy_share", "compute_share", "busy_s", "compute_s", "wall_s",
                                                    "n_device_records", "source", "error", "skipped")}
        out["arms"][arm]["timed_median_wall_s"] = tm
        out["arms"][arm]["profiled_over_timed"] = (r["wall_s"] / tm) if (tm and r.get("wall_s")) else None
        out["arms"][arm]["step0_b_wall_s"] = s0      # Amendment 2, A2.1: the profiler's cost against step 0
        out["arms"][arm]["profiled_over_step0_b"] = (r["wall_s"] / s0) if (s0 and r.get("wall_s")) else None
        out["arms"][arm]["busy_over_step0_b"] = (r["busy_s"] / s0) if (s0 and r.get("busy_s") is not None) else None
    b = out["arms"]["off1"].get("busy_share")
    out["class"] = None if b is None else ("GPU-bound" if b >= GPU_BOUND else "host-bound" if b <= HOST_BOUND
                                           else "mixed")
    out["thresholds"] = {"gpu_bound": GPU_BOUND, "host_bound": HOST_BOUND}
    out["warm_profiler"] = busy.get("warm_profiler")
    out["error"] = busy.get("error")
    return out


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
        for g, block in BLOCKS:
            out[f"P1g_{g}"], out[f"P1s_{g}"], out[f"P3_{g}"] = (p1g(recs["speed"], block), p1s(recs["speed"], block),
                                                               p3(recs["speed"], block))
    out["busy"] = busy_read(recs.get("busy"), recs["speed"])
    r1 = section1({k: v for k, v in recs.items() if k != "busy"})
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
    out["census"] = {f"on{g}-off{g}": _sub(c[f"on{g}"]["flagged_syncs"], c[f"off{g}"]["flagged_syncs"])
                     for g, _ in BLOCKS}
    out["census"].update(registered=0, arms=c)
    out["speed"] = {}
    for g, block in BLOCKS:
        sr = speed_read(recs["speed"], g, block)
        out[f"Q{g}"] = sr.pop("verdict")
        out["speed"][str(g)] = sr
    return out


def _sub(a, b):
    return None if a is None or b is None else a - b


# ------------------------------------------------------------------------------------------------------- self-test --

def _fake(walls=None, peak_extra=None, mean_copy_ms=15.0, cos_on=0.99992, rel_on=0.02, rel_offb=0.021, busy_off1=0.95):
    """A VALID reading: walls per arm (seconds), step-to-step jitter, the registered order and counters."""
    walls = walls or {"off1": 2.24, "on1": 1.70, "off4": 1.80, "on4": 1.30}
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
    calls = [{"arm": "off1", "stagings": 336, "by_policy": {"sync": 336}, "bpf": dict(zero)},
             {"arm": "on1", "stagings": 96, "by_policy": {"sync": 96}, "bpf": dict(learn)},
             {"arm": "off4", "stagings": 240, "by_policy": {"sync": 240}, "bpf": dict(zero)},
             {"arm": "on4", "stagings": 96, "by_policy": stagings("on", True), "bpf": dict(steady_on)}]
    warm = {**common, "calls": calls, "error": None}
    census = {**common, "arms": {
        arm: {"flagged_syncs": 209, "by_policy": stagings(kind(arm), True),
              "bpf": dict(steady_on if kind(arm) == "on" else zero), "rpr": plan_counts(group_of(arm))}
        for arm in ARMS}, "error": None}
    steps = []
    first = True
    for s in range(STEPS):
        jit = 0.001 * (s % 3) + (0.2 if (s // 6) % 2 else 0.0)        # a slow level every other six steps (relative)
        pres = []
        for pos, (arm, draw) in enumerate(order(s)):
            k = kind(arm)
            p = {"position": pos + 1, "arm": arm, "draw": draw, "moe_group": group_of(arm),
                 "wall_s": walls[arm] * (1 + jit), "losses_hex": [f"0x1.{s % 9}{group_of(arm)}p+0"] * 4,
                 "by_policy": stagings(k, first),
                 "peak_alloc": 8 * 2 ** 30 + (peak_extra if k == "on" else 0),
                 "peak_reserved": 9 * 2 ** 30 + (STAGING_BYTES if k == "on" else 0),
                 "rpr": plan_counts(group_of(arm)), "bpf": dict(steady_on if k == "on" else zero),
                 "mean_copy_ms": {"sync": mean_copy_ms} if k == "off" else {"sync": mean_copy_ms, "prefetch": 16.0},
                 "stall_ms": 120.0 if k == "on" else 0.0, "slack_ms": 300.0 if k == "on" else 0.0}
            first = False
            if s == 0:
                p["grads_vs_ref"] = {"cosine": 1.0, "max_rel": 0.0} if (k, draw) == ("off", "a") else (
                    {"cosine": 0.99992, "max_rel": rel_offb} if k == "off" else {"cosine": cos_on, "max_rel": rel_on})
            pres.append(p)
        steps.append({"step": s, "presentations": pres})
    speed = {**common, "steps": steps, "error": None, "adapter_sha_at_start": "s"}
    busy = {**common, "error": None, "arms": {
        arm: {"wall_s": walls[arm] * 1.05, "busy_share": busy_off1 if arm == "off1" else 0.8, "compute_share": 0.6,
              "busy_s": 1.0, "compute_s": 0.8, "n_device_records": 5000, "source": "kineto_results"} for arm in ARMS}}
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
    probe = {**common, "error": None, "arms": parms}
    return {"warmup": warm, "census": census, "speed": speed, "busy": busy, "probe": probe}


def _pres(r, s, arm, draw=None):
    return next(p for p in r["speed"]["steps"][s]["presentations"] if p["arm"] == arm and (draw is None or p["draw"] == draw))


def self_test():
    cases = []

    def case(name, recs, want, **kv):
        got = reduce(copy.deepcopy(recs))
        ok = got["verdict"] == want and all(_dig(got, k) == v for k, v in kv.items())
        cases.append(name)
        assert ok, (name, want, kv, got["verdict"], got.get("reasons"), {k: _dig(got, k) for k in kv})
        return got

    assert order(0)[:4] == [("off1", "a"), ("on1", "a"), ("on1", "b"), ("off1", "b")] and order(0)[4][0] == "off4"
    assert order(4)[0] == ("off4", "a") and stagings("off", True) == {"sync": 96}
    assert stagings("on", False) == {"sync": 48, "prefetch": 47} and kind("on4") == "on" and group_of("off4") == 4
    assert plan_counts(1)["reused"] == 192 and plan_counts(4)["reused"] == 48 and MEM_BAR == 356_515_840
    cases.append("counts")
    v = case("both blocks gain: LICENSED", _fake(), "VALID", **{
        "Q1.verdict": "LICENSED", "Q4.verdict": "LICENSED", "P1.verdict": "HELD", "P1x.verdict": "HELD",
        "P1g_1.verdict": "HELD", "P1g_4.verdict": "HELD", "P1s_1.verdict": "HELD", "P1s_4.verdict": "HELD",
        "P3_1.verdict": "HELD", "P3_4.verdict": "HELD", "P4.verdict": "HELD", "busy.class": "GPU-bound"})
    assert abs(v["speed"]["1"]["per_draw"]["a"]["S"] - 2.24 / 1.70) < 1e-9
    assert abs(v["speed"]["4"]["per_draw"]["a"]["S"] - 1.80 / 1.30) < 1e-9
    assert v["census"]["on1-off1"] == 0 and v["census"]["on4-off4"] == 0
    assert abs(v["speed"]["1"]["reporting"]["D_s"] - 47 * 0.015) < 1e-9
    b1 = v["busy"]["arms"]["off1"]
    assert abs(b1["profiled_over_step0_b"] - 1.05) < 1e-9 and abs(b1["busy_over_step0_b"] - 1.0 / 2.24) < 1e-9
    assert set(v["P3_1"]["uninformative"]) == {"reserved_delta_bytes", "reserved_inside_report", "on_peak_vs_p140_stock"}
    assert 0.8 < v["busy"]["arms"]["off1"]["profiled_over_timed"] < 1.1          # the fixture's timed walls carry jitter
    case("g = 1 even, g = 4 gains", _fake({"off1": 2.4, "on1": 2.41, "off4": 1.9, "on4": 1.6}), "VALID",
         **{"Q1.verdict": "NO_GAIN", "Q4.verdict": "LICENSED"})
    case("1.05 exactly at g = 4", _fake({"off1": 2.4, "on1": 2.4, "off4": 1.575, "on4": 1.50}), "VALID",
         **{"Q4.verdict": "LICENSED"})
    case("1.04 at g = 4", _fake({"off1": 2.4, "on1": 2.4, "off4": 1.56, "on4": 1.50}), "VALID",
         **{"Q4.verdict": "NO_GAIN"})
    case("slower at g = 1", _fake({"off1": 1.50, "on1": 1.56, "off4": 1.5, "on4": 1.5}), "VALID",
         **{"Q1.verdict": "SLOWER", "Q4.verdict": "NO_GAIN"})
    r = _fake()
    for st in r["speed"]["steps"]:
        for p in st["presentations"]:
            if p["arm"] == "on4" and p["draw"] == "b":
                p["wall_s"] *= 1.03
    case("a g = 4 self-pair at 1.03: Q4 alone UNTESTED", r, "VALID",
         **{"Q4.verdict": "UNTESTED", "Q4.why": "self-pairs", "Q1.verdict": "LICENSED"})
    r = _fake()
    r["speed"]["steps"][5]["presentations"][2]["wall_s"] *= 3
    case("one outlier presentation", r, "VALID", **{"Q1.verdict": "LICENSED", "Q4.verdict": "LICENSED"})
    # the busy share: REPORTING only
    case("busy 0.70: host-bound", _fake(busy_off1=0.70), "VALID", **{"busy.class": "host-bound"})
    case("busy 0.80: mixed", _fake(busy_off1=0.80), "VALID", **{"busy.class": "mixed"})
    case("busy 0.90: GPU-bound", _fake(busy_off1=0.90), "VALID", **{"busy.class": "GPU-bound"})
    r = _fake()
    r["busy"]["arms"]["off1"] = {"error": {"type": "RuntimeError", "message": "cupti"}}
    case("the profiler raised: no class, still VALID", r, "VALID", **{"busy.class": None, "Q1.verdict": "LICENSED"})
    r = _fake()
    r["busy"] = None
    case("no busy record: no class, still VALID", r, "VALID", **{"busy.class": None})
    r = _fake()
    r["busy"] = {**r["busy"], "arms": {}, "error": {"type": "RuntimeError", "message": "x"}}
    case("the busy shares raised: no class, still VALID", r, "VALID", **{"busy.class": None, "busy.error.type": "RuntimeError"})
    r = _fake()
    r["busy"]["warm_profiler"] = {"error": {"type": "RuntimeError", "message": "cupti"}}
    case("the warm-up profiler raised: reported, the class still read", r, "VALID",
         **{"busy.class": "GPU-bound", "busy.warm_profiler.error.type": "RuntimeError"})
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
    r = _fake()
    r["speed"]["recipe"] = dict(r["speed"]["recipe"], blocks=[[1, ["off1", "on1"]]])
    case("another recipe (one block)", r, "VOID")
    for key, val in (("n_fast", 47), ("n_offloaded", 0), ("ckpt", {"layers": 48, "mode": "offload"})):
        r = _fake()
        r["census"][key] = val
        case(f"{key} = {val}", r, "VOID")
    r = _fake()
    r["warmup"] = None
    case("the warm-up missing", r, "VOID", **{"P1.verdict": "HELD"})
    # section 2
    for arm, want in (("on1", "REFUSED_MEMORY"), ("on4", "REFUSED_MEMORY"), ("off4", "VOID")):
        r = _fake()
        r["warmup"]["error"] = {"arm": arm, "type": OOM, "message": "x"}
        r["census"] = r["speed"] = None
        case(f"an OOM in the warm-up's {arm}", r, want, **{"P1.verdict": "HELD"})
    r = _fake()
    r["warmup"]["error"] = {"arm": "on1", "type": "RoutePlanMismatchError", "message": "x"}
    case("a route-plan mismatch", r, "VOID")
    r = _fake()
    r["speed"]["steps"] = r["speed"]["steps"][:5]
    r["speed"]["error"] = {"arm": "on4", "draw": "a", "step": 4, "type": OOM, "message": "x"}
    v = case("an on4 OOM in the speed run", r, "REFUSED_MEMORY")
    assert v["P3_1"]["verdict"] == "HELD" and v["P1s_4"]["verdict"] == "HELD"
    r["speed"]["error"]["type"] = "RuntimeError"
    case("another raise in the speed run", r, "VOID")
    # section 3
    r = _fake()
    r["warmup"]["calls"][1]["bpf"]["issued"] = 47
    case("the warm-up's on1 issued (it should only learn)", r, "VOID")
    r = _fake()
    r["warmup"]["calls"][1]["by_policy"] = {"sync": 49, "prefetch": 47}
    case("the warm-up's on1 prefetched", r, "VOID")
    r = _fake()
    r["warmup"]["calls"][2]["stagings"] = 96
    case("the warm-up's off4 without XMB's guard", r, "VOID")
    r = _fake()
    r["warmup"]["calls"][3]["by_policy"] = {"sync": 96}
    case("the warm-up's on4 did not prefetch", r, "VOID")
    r = _fake()
    r["warmup"]["calls"] = r["warmup"]["calls"][:2]
    case("the warm-up without its moe_group 4 calls", r, "VOID")
    r = _fake()
    r["warmup"]["calls"].reverse()
    case("warm-up order", r, "VOID")
    # section 4
    r = _fake()
    r["census"]["arms"]["on4"]["by_policy"] = {"sync": 96}
    case("the census's on4 did not prefetch", r, "VOID")
    r = _fake()
    r["census"]["arms"]["off4"]["rpr"] = plan_counts(1)
    case("the census's off4 with moe_group 1 plan counts", r, "VOID")
    r = _fake()
    del r["census"]["arms"]["on1"]
    case("the census missing an arm", r, "VOID")
    r = _fake()
    r["census"] = None
    case("census missing", r, "VOID")
    r = _fake()
    r["speed"]["steps"].pop()
    case("33 steps", r, "VOID")
    r = _fake()
    r["speed"]["steps"][3]["presentations"].pop()
    case("a step of seven presentations", r, "VOID")
    r = _fake()
    p = r["speed"]["steps"][9]["presentations"]
    p[0], p[4] = p[4], p[0]
    case("a step with its blocks crossed", r, "VOID")
    r = _fake()
    r["speed"]["steps"][0]["presentations"][0]["by_policy"] = {"sync": 95}
    case("first presentation warm", r, "VOID")
    r = _fake()
    _pres(r, 7, "on4")["by_policy"] = {"sync": 95}
    case("an on4 presentation without prefetch", r, "VOID")
    r = _fake()
    _pres(r, 7, "on1")["bpf"]["unused"] = 1
    case("binding: an unused prefetch", r, "VOID")
    r = _fake()
    _pres(r, 3, "off4")["bpf"]["issued"] = 47
    case("binding: off4 issued", r, "VOID")
    r = _fake()
    _pres(r, 11, "on4")["rpr"] = plan_counts(1)
    case("binding: an on4 presentation at moe_group 1's plan counts", r, "VOID")
    r = _fake()
    del _pres(r, 0, "on4", "a")["grads_vs_ref"]
    case("a step-0 comparison missing", r, "VOID", **{"P1g_4.verdict": "UNTESTED", "P1g_1.verdict": "HELD"})
    # P1g per block
    case("P1g: a gross gradient difference", _fake(rel_on=0.2), "VALID",
         **{"P1g_1.verdict": "FALSIFIED", "P1g_4.verdict": "FALSIFIED"})
    r = _fake()
    _pres(r, 0, "on4", "b")["grads_vs_ref"] = {"cosine": 0.99, "max_rel": 0.02}
    case("P1g: a low cosine at g = 4 only", r, "VALID", **{"P1g_4.verdict": "FALSIFIED", "P1g_1.verdict": "HELD"})
    case("P1g: within 3x off_b", _fake(rel_on=0.06), "VALID", **{"P1g_1.verdict": "HELD"})
    case("P1g: the floor, then past it", _fake(rel_offb=0.0, rel_on=0.011), "VALID", **{"P1g_1.verdict": "FALSIFIED"})
    case("P1g: the floor when off_b repeats exactly", _fake(rel_offb=0.0, rel_on=0.009), "VALID",
         **{"P1g_1.verdict": "HELD"})
    # P1s per block
    r = _fake()
    _pres(r, 12, "on4", "b")["losses_hex"] = ["x"] * 4
    case("P1s FALSIFIED at g = 4", r, "VALID", **{"P1s_4.verdict": "FALSIFIED", "P1s_1.verdict": "HELD"})
    r = _fake()
    _pres(r, 12, "off1", "b")["losses_hex"] = ["x"] * 4
    case("P1s control fails at g = 1", r, "VALID", **{"P1s_1.verdict": "UNTESTED", "P1s_4.verdict": "HELD"})
    # P3 per block
    case("P3 at one staging + 17 MiB", _fake(peak_extra=STAGING_BYTES + 17 * 2 ** 20), "VALID",
         **{"P3_1.verdict": "FALSIFIED", "P3_4.verdict": "FALSIFIED"})
    case("P3 at one staging + 16 MiB", _fake(peak_extra=MEM_BAR), "VALID", **{"P3_1.verdict": "HELD"})
    # P1, P1x, P4: BPF's probe, unchanged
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
    r["probe"]["arms"]["P4_on_1"]["steps"][1]["rpr"] = plan_counts(1)
    case("P1x binding: g = 1 plan counts at g = 4", r, "VALID", **{"P1x.verdict": "UNTESTED"})
    r = _fake()
    r["probe"]["arms"]["P1_on_2"]["heldout_hex"] = "0x1.2p+0"
    case("P4 FALSIFIED", r, "VALID", **{"P4.verdict": "FALSIFIED"})
    r = _fake()
    r["probe"] = {**{k: r["probe"][k] for k in r["probe"] if k != "arms"}, "error": {"type": "RuntimeError", "message": "det"}}
    case("the probe refused", r, "VALID", **{"P1.verdict": "UNTESTED", "P1x.verdict": "UNTESTED", "P4.verdict": "UNTESTED"})
    print(f"bph_reduce self-test OK ({len(cases)} cases)")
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
            for k in ("verdict", "Q1", "Q4", "P1", "P1x", "P1g_1", "P1g_4", "P1s_1", "P1s_4", "P3_1", "P3_4", "P4")}
    show["host_class"] = (v.get("busy") or {}).get("class")
    print("BPH_VERDICT " + json.dumps({**show, "reasons": v.get("reasons", [])[:6]}, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
