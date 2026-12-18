#!/usr/bin/env python3
"""rpx_reduce.py -- lane RPX's reducer (bench/rpx/RPX-PREREG.md, "The rule" and "Predictions"). Reads ``warmup.json``,
``census.json``, ``speed.json`` and ``probe.json`` from ``--dir`` (written by ``rpx_box.py``) and writes ``verdict.json``.

The reading's verdict, in the registered order: VOID (section 1), then the first raise (section 2: SPEED_VOID after a
RoutePlanMismatchError, SPLIT_INEXACT, REFUSED_MEMORY, VOID), then the completeness terms (sections 3 and 4: VOID),
then the gross checks (NUMERICS_FALSIFIED), else VALID. P1 and P5 are scored under every verdict; P4 unless the reading
is VOID, SPLIT_INEXACT or REFUSED_MEMORY; P2 and P3 only on a VALID reading (UNTESTED (self-pairs), (gate) or (product)
before HELD / FALSIFIED / INCONCLUSIVE).

    python rpx_reduce.py --dir DIR --out verdict.json
    python rpx_reduce.py --self-test
"""
import argparse
import copy
import json
import os
import statistics
import sys

ARMS = ("1off", "1on", "4off", "4on")
ROWS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
N_LAYERS = 48
ACCUM = 4
WARM, TIMED, STEPS = 2, 32, 34
PROBE_STEPS = 3
STAGE0, STEADY = 2 * N_LAYERS, 2 * N_LAYERS - 1        # 96 cold, 95 after
SELF_LO, SELF_HI = 0.98, 1.02
GATE = 1.05                                         # RPX-PREREG-AMENDMENT-1.md A1.3 (registered 1.10)
PROD_MIN = 0.65
RHO_HELD, RHO_FALSIFIED = 0.45, 0.60
I_SUB, I_SUPER = 0.97, 1.03
G1_BAR, G2_BAR = 1e-2, 0.9                          # XMB's gross checks
MEM_BAR = 16 * 2 ** 20                              # RPR's P4 bar
SYNC_DIFF = {"1": 191, "4": 47}
BANDS = {"S_R1": (1.0029, 1.0120), "S_X4": (1.07, 1.55), "S_R4": (1.0008, 1.0045), "S_both": (1.0708, 1.5570)}
PINS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "gnf4": "0.51.0",
        "gnf4_commit": "30adb1bfa76f95f9ce4a4c29734b8f36de907eca",
        "model_revision": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", "cublas_workspace_config": ":4096:8"}
RECIPE = {"seq": 2048, "mb_rows": 2, "accum": 4, "warm": 2, "timed": 32, "seed": 3407, "lr": 2e-4, "r": 16, "alpha": 16,
          "arms": list(ARMS), "rows": [list(r) for r in ROWS], "probe_steps": PROBE_STEPS}
PROBE_TAGS = ("P4_off_1", "P4_on_1", "P4_off_2", "P4_on_2", "P1_off_1", "P1_on_1", "P1_off_2", "P1_on_2")
MISMATCH = "RoutePlanMismatchError"
OOM = "OutOfMemoryError"


def order(s):
    """The registered order of step ``s`` (rpx_box.py's, restated: the tests hold the two equal)."""
    row = ROWS[s % 4]
    first, second = ("a", "b") if (s // 4) % 2 == 0 else ("b", "a")
    return [(ARMS[i], first) for i in row] + [(ARMS[i], second) for i in reversed(row)]


def plan_counts(arm, n=N_LAYERS):
    """Per step: the plan counters the registration's table gives (RPX-PREREG.md, "The counts")."""
    g = int(arm[0])
    passes = n * -(-ACCUM // g)
    if arm.endswith("on"):
        return {"built": passes, "recorded": passes, "reused": passes, "fresh": 0, "shape_fallback": 0, "checks": 1,
                "mismatches": 0}
    return {"built": 2 * passes, "recorded": 0, "reused": 0, "fresh": 0, "shape_fallback": 0, "checks": 0,
            "mismatches": 0}


def xmb_counts(arm, n=N_LAYERS):
    g = int(arm[0])
    return {"dispatches": 0, "micro_batches": 0} if g == 1 else {"dispatches": 2 * n * -(-ACCUM // g),
                                                                 "micro_batches": 2 * n * ACCUM}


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
    w = recs["warmup"]
    if w.get("error"):
        e = w["error"]
        return "warmup", e.get("arm"), e.get("type"), e.get("message", "")
    c = recs["census"]
    if c is not None and c.get("error"):
        e = c["error"]
        return "census", e.get("arm"), e.get("type"), e.get("message", "")
    s = recs["speed"]
    if s is not None and s.get("error"):
        e = s["error"]
        return "speed", e.get("arm"), e.get("type"), e.get("message", "")
    return None


def section2(raised):
    where, arm, typ, msg = raised
    if typ == MISMATCH:
        return "SPEED_VOID", f"a RoutePlanMismatchError in the {where} ({arm}): P5 FALSIFIED"
    if where == "warmup" and arm == "4off" and typ == "LayerMajorDriftError":
        return "SPLIT_INEXACT", f"the warm-up's 4off call refused the split: {msg[:300]}"
    if typ == OOM and ((where == "warmup" and arm in ("4off", "4on")) or (where == "speed" and str(arm).startswith("4"))):
        return "REFUSED_MEMORY", f"an out-of-memory error in the {where}'s {arm}"
    return "VOID", f"the {where}'s {arm} raised {typ}: {msg[:200]}"


def section3(warm):
    reasons = []
    calls = {c.get("arm"): c for c in warm.get("calls", [])}
    if [c.get("arm") for c in warm.get("calls", [])] != list(ARMS):
        reasons.append(f"the warm-up's calls are {[c.get('arm') for c in warm.get('calls', [])]}, not {list(ARMS)}")
        return reasons
    for arm in ("1on", "4on"):
        if calls[arm].get("stagings") != STAGE0:
            reasons.append(f"the warm-up's {arm} call staged {calls[arm].get('stagings')}, not {STAGE0}")
    for arm in ("1off", "4off"):
        if not (calls[arm].get("stagings") or 0) > STAGE0:
            reasons.append(f"the warm-up's {arm} call staged {calls[arm].get('stagings')}, not above {STAGE0} (its guard)")
    g = calls["4off"].get("guard")
    if not isinstance(g, dict) or "max_rel_diff" not in g:
        reasons.append("the warm-up's g = 4 guard reading is missing")
    return reasons


def section4(census, speed):
    reasons = []
    if census is None or set((census.get("arms") or {})) != set(ARMS):
        reasons.append("the census record is missing or incomplete")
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
            continue
        for p in st["presentations"]:
            stg = STAGE0 if first else STEADY
            first = False
            if p.get("stagings") != stg:
                reasons.append(f"step {s} {p['arm']}_{p['draw']}: stagings {p.get('stagings')}, not {stg}")
            if p.get("rpr") != plan_counts(p["arm"]):
                reasons.append(f"step {s} {p['arm']}_{p['draw']}: plan counters {p.get('rpr')}, not "
                               f"{plan_counts(p['arm'])} (binding)")
            if p.get("xmb") != xmb_counts(p["arm"]):
                reasons.append(f"step {s} {p['arm']}_{p['draw']}: dispatch counters {p.get('xmb')}, not "
                               f"{xmb_counts(p['arm'])} (binding)")
            if s == 0 and (p.get("grads_vs_ref") or {}).get("cosine") is None:
                reasons.append(f"step 0 {p['arm']}_{p['draw']}: no gradient comparison")
    p0 = steps[0]["presentations"]
    for g in "14":
        hexes = {tuple(p.get("losses_hex") or ()) for p in p0 if p["arm"].startswith(g)}
        if len(hexes) != 1:
            reasons.append(f"step 0's losses differ across the g = {g} presentations: {sorted(hexes)}")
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


def speed_read(speed):
    W = walls(speed)
    out = {"self_pairs": {}, "per_draw": {}}
    for arm in ARMS:
        out["self_pairs"][arm] = med([b / a for a, b in zip(W[(arm, "a")], W[(arm, "b")])])
    for x in "ab":
        o1, n1, o4, n4 = (W[(arm, x)] for arm in ARMS)
        d1 = med([p - q for p, q in zip(o1, n1)])
        d4 = med([p - q for p, q in zip(o4, n4)])
        out["per_draw"][x] = {
            "d_1": d1, "d_4": d4, "rho": d4 / d1 if d1 else None,
            "S_R1": med([p / q for p, q in zip(o1, n1)]), "S_X4": med([p / q for p, q in zip(o1, o4)]),
            "S_R4": med([p / q for p, q in zip(o4, n4)]), "S_both": med([p / q for p, q in zip(o1, n4)]),
            "rho_prod": med([q / p for p, q in zip(o1, o4)]),
            "I": med([(b * c) / (a * d) for a, b, c, d in zip(o1, n1, o4, n4)]),
            "medians": {arm: med(W[(arm, x)]) for arm in ARMS},
            "slow_share_1off": sum(v > 1.1 * med(o1) for v in o1) / len(o1)}
    pd = out["per_draw"]
    out["reporting"] = {k: {"min": min(pd["a"][k], pd["b"][k]), "band": BANDS[k],
                            "inside": BANDS[k][0] <= min(pd["a"][k], pd["b"][k]) <= BANDS[k][1]} for k in BANDS}
    out["reporting"]["product_S_R1_x_S_X4"] = out["reporting"]["S_R1"]["min"] * out["reporting"]["S_X4"]["min"]
    # P2 and P3, in the registered order
    if not all(SELF_LO <= v <= SELF_HI for v in out["self_pairs"].values()):
        out["P2"] = out["P3"] = {"verdict": "UNTESTED", "why": "self-pairs",
                                 "detail": f"a self-pair outside [{SELF_LO}, {SELF_HI}]"}
        return out
    if min(pd["a"]["S_R1"], pd["b"]["S_R1"]) < GATE:
        out["P2"] = out["P3"] = {"verdict": "UNTESTED", "why": "gate",
                                 "detail": f"S_R1 {min(pd['a']['S_R1'], pd['b']['S_R1']):.4f} below {GATE}"}
        return out
    if min(pd["a"]["rho_prod"], pd["b"]["rho_prod"]) < PROD_MIN:
        out["P2"] = out["P3"] = {"verdict": "UNTESTED", "why": "product",
                                 "detail": f"rho_prod {min(pd['a']['rho_prod'], pd['b']['rho_prod']):.4f} below {PROD_MIN}"}
        return out
    rhos = [pd[x]["rho"] for x in "ab"]
    if all(r <= RHO_HELD for r in rhos):
        p2 = "HELD"
    elif all(r >= RHO_FALSIFIED for r in rhos):
        p2 = "FALSIFIED"
    else:
        p2 = "INCONCLUSIVE"
    out["P2"] = {"verdict": p2, "rho": {x: pd[x]["rho"] for x in "ab"},
                 "c4_over_c1": {x: pd[x]["rho"] * SYNC_DIFF["1"] / SYNC_DIFF["4"] for x in "ab"}}

    def form(i):
        return "SUB_MULTIPLICATIVE" if i <= I_SUB else ("SUPER_MULTIPLICATIVE" if i >= I_SUPER else "MULTIPLICATIVE")
    forms = {form(pd[x]["I"]) for x in "ab"}
    out["P3"] = {"verdict": forms.pop() if len(forms) == 1 else "MIXED", "I": {x: pd[x]["I"] for x in "ab"}}
    return out


def p4(speed):
    """Per draw: the largest timed-step peak of 4on minus that of 4off (bar 16 MiB); g = 1 REPORTING."""
    steps = [st for st in (speed or {}).get("steps", [])[WARM:] if len(st.get("presentations") or []) == 8
             and all("peak_alloc" in p for p in st["presentations"])]
    if not steps:
        return {"verdict": "UNTESTED", "why": "no timed step with both"}
    peak = {}
    for st in steps:
        for p in st["presentations"]:
            k = (p["arm"], p["draw"])
            peak[k] = max(peak.get(k, 0), p["peak_alloc"])
    d4 = {x: peak[("4on", x)] - peak[("4off", x)] for x in "ab"}
    d1 = {x: peak[("1on", x)] - peak[("1off", x)] for x in "ab"}
    return {"verdict": "HELD" if max(d4.values()) <= MEM_BAR else "FALSIFIED", "g4_delta_mib": {x: v / 2 ** 20 for x, v
            in d4.items()}, "g1_delta_mib": {x: v / 2 ** 20 for x, v in d1.items()}, "bar_mib": MEM_BAR / 2 ** 20}


def _probe_binding(tag, rec, n=N_LAYERS):
    g = int(tag[1])
    arm = f"{g}{'on' if '_on_' in tag else 'off'}"
    bad = []
    for st in rec.get("steps", []):
        if st.get("guarded"):
            continue                                   # a library guard ran in this call (RPX-PREREG.md, P1 rule 1)
        if st.get("rpr") != plan_counts(arm, n):
            bad.append(f"{tag} step {st.get('step')}: {st.get('rpr')} not {plan_counts(arm, n)}")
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


def p1(probe, n=N_LAYERS):
    if probe is None:
        return {"verdict": "UNTESTED", "reason": "the probe record is missing"}, None
    if probe.get("error"):
        return {"verdict": "UNTESTED", "reason": f"the probe did not run: {probe['error']}"}, None
    arms = probe.get("arms") or {}
    ctrl = _identity(arms, 1, n)
    if ctrl["verdict"] != "HELD":
        return {"verdict": "UNTESTED", "reason": f"the g = 1 control is {ctrl['verdict']}: {ctrl.get('reason')}"}, ctrl
    return _identity(arms, 4, n), ctrl


def p5(recs):
    hits = []
    w = recs["warmup"] or {}
    for c in w.get("calls", []):
        if (c.get("error") or {}).get("type") == MISMATCH:
            hits.append(f"warmup {c.get('arm')}")
    for k in ("census", "speed"):
        e = (recs[k] or {}).get("error") or {}
        if e.get("type") == MISMATCH:
            hits.append(f"{k} {e.get('arm')}")
    for t, r in ((recs["probe"] or {}).get("arms") or {}).items():
        if (r.get("error") or {}).get("type") == MISMATCH:
            hits.append(f"probe {t}")
    return {"verdict": "FALSIFIED" if hits else "HELD", "where": hits}


def reduce(recs):
    out = {"reasons": []}
    out["P1"], out["P1_g1_control"] = p1(recs["probe"])
    out["P5"] = p5(recs)
    if recs["warmup"] is None:
        out.update(verdict="VOID", reasons=["the warm-up record is missing"])
        return out
    r1 = section1(recs)
    if r1:
        out.update(verdict="VOID", reasons=r1)
        return out
    raised = first_raise(recs)
    if raised is not None:
        v, why = section2(raised)
        out.update(verdict=v, reasons=[why])
        if v == "SPEED_VOID":
            out["P4"] = p4(recs["speed"])
        return out
    r34 = section3(recs["warmup"]) + section4(recs["census"], recs["speed"])
    if r34:
        out.update(verdict="VOID", reasons=r34)
        return out
    speed = recs["speed"]
    g1 = recs["warmup"]["calls"][2]["guard"]["max_rel_diff"]
    cos = {f"{p['arm']}_{p['draw']}": p["grads_vs_ref"]["cosine"] for p in speed["steps"][0]["presentations"]}
    g2 = min(v for k, v in cos.items() if k.startswith("4"))
    out["gross"] = {"G1": {"max_rel_diff": g1, "held": g1 <= G1_BAR}, "G2": {"min_cosine_g4": g2, "held": g2 >= G2_BAR,
                                                                             "cosines": cos}}
    out["P4"] = p4(speed)
    c = recs["census"]["arms"]
    out["P6"] = {"1off-1on": _sub(c["1off"]["flagged_syncs"], c["1on"]["flagged_syncs"]),
                 "4off-4on": _sub(c["4off"]["flagged_syncs"], c["4on"]["flagged_syncs"]),
                 "1off-4off": _sub(c["1off"]["flagged_syncs"], c["4off"]["flagged_syncs"]),
                 "registered": {"1off-1on": 191, "4off-4on": 47, "1off-4off": 288}, "census": c}
    if not (out["gross"]["G1"]["held"] and out["gross"]["G2"]["held"]):
        out["verdict"] = "NUMERICS_FALSIFIED"
        out["P2"] = out["P3"] = {"verdict": "UNTESTED", "why": "numerics"}
        return out
    out["verdict"] = "VALID"
    sr = speed_read(speed)
    out["P2"], out["P3"] = sr.pop("P2"), sr.pop("P3")
    out["speed"] = sr
    hex_eq = []
    for st in speed["steps"]:
        for g in "14":
            hex_eq.append(len({tuple(p.get("losses_hex") or ()) for p in st["presentations"] if p["arm"].startswith(g)}) == 1)
    out["reporting"] = {"same_g_losses_equal_every_step": all(hex_eq),
                        "N1_step0_g4_equals_g1": speed["steps"][0]["presentations"][0].get("losses_hex") ==
                        next(p for p in speed["steps"][0]["presentations"] if p["arm"] == "4off").get("losses_hex")}
    return out


def _sub(a, b):
    return None if a is None or b is None else a - b


# ------------------------------------------------------------------------------------------------------- self-test --

def _fake(walls=None, cos=0.99, guard_rel=1e-4, peak_extra=0):
    """A VALID reading: walls per arm (seconds), step-to-step jitter, the registered order and counters."""
    walls = walls or {"1off": 2.82, "1on": 2.24, "4off": 2.15, "4on": 2.01}
    versions = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "gnf4": "0.51.0",
                "gnf4_commit": PINS["gnf4_commit"], "e4b": "0.58.1", "e4b_commit": "a" * 40, "e4b_sha_env": "a" * 40,
                "model_revision": PINS["model_revision"], "gpu": "NVIDIA GeForce RTX 5090", "cc": [12, 0],
                "cublas_workspace_config": ":4096:8"}
    common = {"versions": versions, "recipe": copy.deepcopy(RECIPE), "n_fast": 48, "n_offloaded": 48,
              "ckpt": {"layers": 48, "skipped": None, "mode": "reentrant"}, "adapter_sha_snapshot": "s"}
    calls = [{"arm": a, "stagings": STAGE0 + (240 if a.endswith("off") else 0),
              "guard": {"moe_group": 4, "max_rel_diff": guard_rel} if a == "4off" else None} for a in ARMS]
    warm = {**common, "calls": calls, "error": None}
    census = {**common, "arms": {"1off": {"flagged_syncs": 401}, "1on": {"flagged_syncs": 209},
                                 "4off": {"flagged_syncs": 113}, "4on": {"flagged_syncs": 65}}, "error": None}
    steps = []
    first = True
    for s in range(STEPS):
        jit = 0.002 * (s % 3) + (0.4 if (s // 6) % 2 else 0.0)        # a slow level every other six steps
        pres = []
        for pos, (arm, draw) in enumerate(order(s)):
            p = {"position": pos + 1, "arm": arm, "draw": draw, "wall_s": walls[arm] + jit,
                 "losses_hex": ["0x1p+0"] * 4 if arm[0] == "1" else ["0x1.1p+0"] * 4,
                 "stagings": STAGE0 if first else STEADY, "peak_alloc": 8 * 2 ** 30 + (peak_extra if arm == "4on" else 0),
                 "rpr": plan_counts(arm), "xmb": xmb_counts(arm)}
            first = False
            if s == 0:
                p["grads_vs_ref"] = {"cosine": 1.0 if arm[0] == "1" else cos}
            pres.append(p)
        steps.append({"step": s, "presentations": pres})
    speed = {**common, "steps": steps, "error": None, "adapter_sha_at_start": "s"}
    parms = {}
    for t in PROBE_TAGS:
        g = int(t[1])
        arm = f"{g}{'on' if '_on_' in t else 'off'}"
        parms[t] = {"tag": t, "adapter_sha_at_start": "h0", "adapter_sha_end": "h1",
                    "steps": [{"step": i, "losses_hex": [f"0x1.{g}p+0"] * 4, "grad_sha": f"g{g}{i}",
                               "rpr": plan_counts(arm), "guarded": False} for i in range(PROBE_STEPS)]}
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

    # the registered order and counts
    assert order(0)[0] == ("1off", "a") and plan_counts("1off") == {**plan_counts("1off"), "built": 384}
    assert plan_counts("1on")["reused"] == 192 and plan_counts("4off")["built"] == 96 and plan_counts("4on")["built"] == 48
    assert xmb_counts("4on") == {"dispatches": 96, "micro_batches": 384} and xmb_counts("1on")["dispatches"] == 0
    cases.append("counts")
    r = _fake()
    v = case("pilot-like walls, per-layer saving: rho 0.24 -> HELD", r, "VALID", **{"P2.verdict": "HELD",
             "P1.verdict": "HELD", "P5.verdict": "HELD", "P4.verdict": "HELD"})
    assert abs(v["speed"]["per_draw"]["a"]["rho"] - 0.14 / 0.58) < 1e-6 and v["P3"]["verdict"] == "SUB_MULTIPLICATIVE"
    assert v["P6"]["1off-1on"] == 192 and v["P6"]["4off-4on"] == 48
    case("rho 1: FALSIFIED, SUPER", _fake({"1off": 2.82, "1on": 2.24, "4off": 2.15, "4on": 1.57}), "VALID",
         **{"P2.verdict": "FALSIFIED", "P3.verdict": "SUPER_MULTIPLICATIVE"})
    case("rho 0.52: INCONCLUSIVE", _fake({"1off": 2.82, "1on": 2.24, "4off": 2.15, "4on": 1.85}), "VALID",
         **{"P2.verdict": "INCONCLUSIVE"})
    case("product-like: rho 0.76, MULTIPLICATIVE", _fake({"1off": 2.82, "1on": 2.24, "4off": 2.15, "4on": 1.71}),
         "VALID", **{"P2.verdict": "FALSIFIED", "P3.verdict": "MULTIPLICATIVE"})
    case("a negative rho is HELD", _fake({"1off": 2.82, "1on": 2.24, "4off": 2.15, "4on": 2.20}), "VALID",
         **{"P2.verdict": "HELD"})
    case("the gate: S_R1 1.007", _fake({"1off": 2.60, "1on": 2.582, "4off": 2.08, "4on": 2.075}), "VALID",
         **{"P2.verdict": "UNTESTED", "P2.why": "gate"})
    case("the gate: S_R1 1.04 (a fast host)", _fake({"1off": 1.69, "1on": 1.625, "4off": 1.30, "4on": 1.285}), "VALID",
         **{"P2.verdict": "UNTESTED", "P2.why": "gate"})
    case("a fast host past the gate: S_R1 1.081, rho 0.24", _fake({"1off": 1.69, "1on": 1.563, "4off": 1.30, "4on": 1.269}),
         "VALID", **{"P2.verdict": "HELD"})
    case("the product check: S_X4 1.8", _fake({"1off": 2.82, "1on": 2.24, "4off": 1.567, "4on": 1.45}), "VALID",
         **{"P2.verdict": "UNTESTED", "P2.why": "product"})
    r = _fake()
    for st in r["speed"]["steps"]:
        for p in st["presentations"]:
            if p["arm"] == "4on" and p["draw"] == "b":
                p["wall_s"] *= 1.03
    case("a self-pair at 1.03", r, "VALID", **{"P2.verdict": "UNTESTED", "P2.why": "self-pairs"})
    r = _fake()
    r["speed"]["steps"][5]["presentations"][2]["wall_s"] *= 3              # one outlier presentation moves nothing
    case("one outlier presentation", r, "VALID", **{"P2.verdict": "HELD"})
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
    r["warmup"]["calls"] = r["warmup"]["calls"][:3]
    r["warmup"]["calls"][2] = {"arm": "4off", "error": {"type": "LayerMajorDriftError", "message": "split"}, "guard": None}
    r["warmup"]["error"] = {"arm": "4off", "type": "LayerMajorDriftError", "message": "split"}
    r["census"] = r["speed"] = None
    case("the split refused", r, "SPLIT_INEXACT")
    r["warmup"]["error"]["type"] = r["warmup"]["calls"][2]["error"]["type"] = OOM
    case("the g = 4 warm-up OOM", r, "REFUSED_MEMORY")
    r["warmup"]["error"]["type"] = r["warmup"]["calls"][2]["error"]["type"] = MISMATCH
    case("a warm-up mismatch", r, "SPEED_VOID", **{"P5.verdict": "FALSIFIED", "P1.verdict": "HELD"})
    r["warmup"]["error"] = {"arm": "1on", "type": "RuntimeError", "message": "x"}
    case("a g = 1 warm-up raise", r, "VOID")
    r["warmup"]["error"] = {"arm": "1off", "type": "LayerMajorNotReproducibleError", "message": "x"}
    case("not reproducible", r, "VOID")
    r = _fake()
    r["census"]["error"] = {"arm": "4on", "type": MISMATCH, "message": "x"}
    r["speed"] = None
    case("a census mismatch", r, "SPEED_VOID", **{"P5.verdict": "FALSIFIED"})
    r = _fake()
    r["speed"]["steps"] = r["speed"]["steps"][:5]
    r["speed"]["error"] = {"arm": "4on", "draw": "a", "step": 4, "type": OOM, "message": "x"}
    case("a g = 4 OOM in the speed run", r, "REFUSED_MEMORY")
    r["speed"]["error"]["arm"] = "1off"
    case("a g = 1 OOM in the speed run", r, "VOID")
    r["speed"]["error"]["type"] = MISMATCH
    v = case("a speed-run mismatch", r, "SPEED_VOID", **{"P5.verdict": "FALSIFIED"})
    assert v["P4"]["verdict"] == "HELD"
    # section 3 and 4
    r = _fake()
    r["warmup"]["calls"][3]["stagings"] = 97
    case("warm-up 4on staged 97", r, "VOID")
    r = _fake()
    r["warmup"]["calls"][0]["stagings"] = 96
    case("warm-up 1off without its guard's stagings", r, "VOID")
    r = _fake()
    r["warmup"]["calls"][2]["guard"] = None
    case("the g = 4 guard reading missing", r, "VOID")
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
    r["speed"]["steps"][0]["presentations"][0]["stagings"] = 95
    case("first presentation warm", r, "VOID")
    r = _fake()
    r["speed"]["steps"][7]["presentations"][3]["stagings"] = 96
    case("a later presentation cold", r, "VOID")
    r = _fake()
    pr = next(p for p in r["speed"]["steps"][11]["presentations"] if p["arm"] == "4on")
    pr["rpr"] = dict(pr["rpr"], reused=47)
    case("binding: one plan not reused", r, "VOID")
    r = _fake()
    pr = next(p for p in r["speed"]["steps"][3]["presentations"] if p["arm"] == "1off")
    pr["xmb"] = {"dispatches": 96, "micro_batches": 384}
    case("binding: g = 1 grouped", r, "VOID")
    r = _fake()
    next(p for p in r["speed"]["steps"][0]["presentations"] if p["arm"] == "4on")["losses_hex"] = ["0x1.2p+0"] * 4
    case("step 0's g = 4 losses differ", r, "VOID")
    r = _fake()
    del r["speed"]["steps"][0]["presentations"][4]["grads_vs_ref"]
    case("a step-0 comparison missing", r, "VOID")
    # section 5
    case("G1 at 1.1 %", _fake(guard_rel=0.011), "NUMERICS_FALSIFIED", **{"P2.verdict": "UNTESTED", "P1.verdict": "HELD"})
    case("G2 at 0.89", _fake(cos=0.89), "NUMERICS_FALSIFIED")
    case("G1 at 0.0094 holds", _fake(guard_rel=0.0094), "VALID")
    # P4
    case("P4 at 17 MiB", _fake(peak_extra=17 * 2 ** 20), "VALID", **{"P4.verdict": "FALSIFIED"})
    # P1
    r = _fake()
    r["probe"]["arms"]["P4_on_2"]["steps"][2]["grad_sha"] = "x"
    case("P1 FALSIFIED", r, "VALID", **{"P1.verdict": "FALSIFIED"})
    r = _fake()
    r["probe"]["arms"]["P4_off_2"]["adapter_sha_end"] = "x"
    case("P1 control does not reproduce", r, "VALID", **{"P1.verdict": "UNTESTED"})
    r = _fake()
    r["probe"]["arms"]["P1_on_1"]["steps"][0]["grad_sha"] = "x"
    case("P1 g = 1 control fails", r, "VALID", **{"P1.verdict": "UNTESTED"})
    r = _fake()
    r["probe"]["arms"]["P4_on_1"]["steps"][1]["rpr"] = plan_counts("4off")
    case("P1 binding", r, "VALID", **{"P1.verdict": "UNTESTED"})
    r = _fake()
    r["probe"]["arms"]["P4_off_1"]["steps"][0].update(rpr={"built": 999}, guarded=True)
    case("a guarded probe step is left out of the binding", r, "VALID", **{"P1.verdict": "HELD"})
    r = _fake()
    r["probe"]["arms"]["P4_on_1"]["error"] = {"type": MISMATCH, "message": "x"}
    case("a probe mismatch", r, "VALID", **{"P1.verdict": "UNTESTED", "P5.verdict": "FALSIFIED"})
    r = _fake()
    r["probe"] = {**{k: r["probe"][k] for k in r["probe"] if k != "arms"}, "error": {"type": "RuntimeError", "message": "det"}}
    case("the probe refused", r, "VALID", **{"P1.verdict": "UNTESTED"})
    print(f"rpx_reduce self-test OK ({len(cases)} cases)")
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
            for k in ("verdict", "P1", "P2", "P3", "P4", "P5")}
    print("RPX_VERDICT " + json.dumps({**show, "reasons": v.get("reasons", [])[:6]}, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
