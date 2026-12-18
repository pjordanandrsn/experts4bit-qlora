#!/usr/bin/env python3
"""rpa_reduce.py -- lane RPA's reducer (bench/rpa/RPA-PREREG.md, "The rule" and "Predictions"). Reads ``warmup.json``,
``census.json``, ``speed.json``, ``micro.json`` and ``probe.json`` from ``--dir`` (written by ``rpa_box.py``) and writes
``verdict.json``. RPX's reducer (bench/rpx/rpx_reduce.py) by named substitution.

The reading's verdict, in the registered order: VOID (section 1), then the first raise (section 2: SPEED_VOID after a
RoutePlanMismatchError, else VOID), then the completeness and binding terms (sections 3 and 4: VOID), then the gross
check (NUMERICS_FALSIFIED), else VALID. P1 and P5 are scored under every verdict; P2, P3 and P4 only on a VALID reading
(UNTESTED (self-pairs) or (gate) before HELD / FALSIFIED / INCONCLUSIVE); P6 and P7 are REPORTING.

    python rpa_reduce.py --dir DIR --out verdict.json
    python rpa_reduce.py --self-test
"""
import argparse
import copy
import json
import os
import statistics
import sys

ARMS = ("off", "read_only", "build_only", "on")
ROWS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
N_LAYERS = 48
ACCUM = 4
WARM, TIMED, STEPS = 2, 32, 34
PROBE_STEPS = 3
STAGE0, STEADY = 2 * N_LAYERS, 2 * N_LAYERS - 1        # 96 cold, 95 after
SELF_LO, SELF_HI = 0.98, 1.02                       # RPX's band, on RPX's statistic
GATE = 1.05                                         # borrowed from RPX-PREREG-AMENDMENT-1.md A1.3
SHARE_HI, SHARE_LO = 0.50, 0.25                     # P2 and P3
ADD_LO, ADD_HI = 0.80, 1.20                         # P4
RESOLUTION = 0.10                                   # max |self-pair - 1| x median off wall, as a share of D, per draw
PLACES = 4                                          # sigma and A are rounded to this before the bars
G_BAR = 0.999                                       # the gross check: step-0 cosine to off_a
SYNC_ARITH = {"off-on": 191, "build_only-on": 192, "read_only-on": 0}
S_BAND = (1.0029, 1.0120)                           # RPR's registered band (REPORTING)
PINS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "gnf4": "0.51.0",
        "gnf4_commit": "30adb1bfa76f95f9ce4a4c29734b8f36de907eca",
        "model_revision": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", "cublas_workspace_config": ":4096:8"}
RECIPE = {"seq": 2048, "mb_rows": 2, "accum": 4, "warm": 2, "timed": 32, "seed": 3407, "lr": 2e-4, "r": 16, "alpha": 16,
          "moe_group": 1, "arms": list(ARMS), "rows": [list(r) for r in ROWS], "probe_steps": PROBE_STEPS}
PROBE_TAGS = tuple(f"P_{a}_{i}" for i in (1, 2) for a in ARMS)
MISMATCH = "RoutePlanMismatchError"


def order(s):
    """The registered order of step ``s`` (rpa_box.py's, restated: the tests hold the two equal)."""
    row = ROWS[s % 4]
    first, second = ("a", "b") if (s // 4) % 2 == 0 else ("b", "a")
    return [(ARMS[i], first) for i in row] + [(ARMS[i], second) for i in reversed(row)]


def plan_counts(arm, n=N_LAYERS, accum=ACCUM):
    """Per step: route_plan's counters by the registration's table (RPA-PREREG.md, "The counts")."""
    passes = n * accum
    if arm == "off":
        return {"built": 2 * passes, "recorded": 0, "reused": 0, "fresh": 0, "shape_fallback": 0, "checks": 0,
                "mismatches": 0}
    return {"built": passes, "recorded": passes, "reused": passes, "fresh": 0, "shape_fallback": 0, "checks": 1,
            "mismatches": 0}


def shadow_counts(arm, n=N_LAYERS, accum=ACCUM):
    """Per step: the variants' own counters by the table."""
    passes = n * accum
    if arm == "read_only":
        return {"device_builds": passes, "reads": 0, "sizes_equal": 0}
    if arm == "build_only":
        return {"device_builds": 0, "reads": passes, "sizes_equal": passes}
    return {"device_builds": 0, "reads": 0, "sizes_equal": 0}


def wrapped(arm):
    return arm in ("read_only", "build_only")


UNREADABLE = "__unreadable__"


def _load(d):
    """{record: its JSON, None when absent, or {UNREADABLE: why} when it exists but cannot be read (rule 1: VOID)}."""
    def read(name):
        p = os.path.join(d, name)
        if not os.path.exists(p):
            return None
        try:
            with open(p) as f:
                rec = json.load(f)
        except Exception as e:
            return {UNREADABLE: f"{name}: {type(e).__name__}: {str(e)[:200]}"}
        return rec if isinstance(rec, dict) else {UNREADABLE: f"{name}: not a JSON object"}
    return {k: read(f"{k}.json") for k in ("warmup", "census", "speed", "micro", "probe")}


def _stack(rec):
    v = rec.get("versions") or {}
    return {k: v.get(k) for k in ("torch", "transformers", "bitsandbytes", "gnf4", "gnf4_commit", "e4b", "e4b_commit",
                                  "e4b_sha_env", "model_revision", "gpu", "cc", "cublas_workspace_config")}


def _is_sha(x):
    return isinstance(x, str) and len(x) == 40 and all(c in "0123456789abcdef" for c in x)


def section1(recs):
    """VOID terms on what exists."""
    reasons = [r[UNREADABLE] for r in recs.values() if isinstance(r, dict) and UNREADABLE in r]
    if reasons:
        return reasons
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
    if typ == MISMATCH:
        return "SPEED_VOID", f"a RoutePlanMismatchError in the {where} ({arm}): P5 FALSIFIED"
    return "VOID", f"the {where}'s {arm} raised {typ}: {msg[:200]}"


def section3(warm):
    reasons = []
    calls = {c.get("arm"): c for c in warm.get("calls", [])}
    if [c.get("arm") for c in warm.get("calls", [])] != list(ARMS):
        return [f"the warm-up's calls are {[c.get('arm') for c in warm.get('calls', [])]}, not {list(ARMS)}"]
    for arm in ARMS[1:]:
        if calls[arm].get("stagings") != STAGE0:
            reasons.append(f"the warm-up's {arm} call staged {calls[arm].get('stagings')}, not {STAGE0}")
    if not (calls["off"].get("stagings") or 0) > STAGE0:
        reasons.append(f"the warm-up's off call staged {calls['off'].get('stagings')}, not above {STAGE0} (its guard)")
    return reasons


def _binding(where, arm, rec):
    bad = []
    if rec.get("rpr") != plan_counts(arm):
        bad.append(f"{where} {arm}: plan counters {rec.get('rpr')}, not {plan_counts(arm)} (binding)")
    if rec.get("shadow") != shadow_counts(arm):
        bad.append(f"{where} {arm}: shadow counters {rec.get('shadow')}, not {shadow_counts(arm)} (binding)")
    if rec.get("wrapped") is not wrapped(arm):
        bad.append(f"{where} {arm}: the wrapper bound {rec.get('wrapped')!r}, registered {wrapped(arm)} (binding)")
    if (rec.get("xmb") or {}).get("dispatches") != 0:
        bad.append(f"{where} {arm}: grouped dispatches {rec.get('xmb')}, not 0 (binding)")
    return bad


def section4(census, speed):
    reasons = []
    if census is None or set((census.get("arms") or {})) != set(ARMS):
        reasons.append("the census record is missing or incomplete")
    else:
        for arm in ARMS:
            reasons += _binding("census", arm, census["arms"][arm])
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
            reasons += [f"{x} (draw {p['draw']})" for x in _binding(f"step {s}", p["arm"], p)]
            if s == 0 and (p.get("grads_vs_ref") or {}).get("cosine") is None:
                reasons.append(f"step 0 {p['arm']}_{p['draw']}: no gradient comparison")
    p0 = steps[0]["presentations"]
    hexes = {tuple(p.get("losses_hex") or ()) for p in p0}
    if len(hexes) != 1:
        reasons.append(f"step 0's losses differ across its eight presentations: {sorted(hexes)}")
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


def _two_sided(values, held, falsified):
    """HELD when every value satisfies ``held``, FALSIFIED when every one satisfies ``falsified``, else INCONCLUSIVE."""
    if all(held(v) for v in values):
        return "HELD"
    if all(falsified(v) for v in values):
        return "FALSIFIED"
    return "INCONCLUSIVE"


def _r(v):
    return None if v is None else round(v, PLACES)


def speed_read(speed):
    W = walls(speed)
    out = {"self_pairs": {}, "per_draw": {}}
    for arm in ARMS:
        out["self_pairs"][arm] = med([b / a for a, b in zip(W[(arm, "a")], W[(arm, "b")])])
    for x in "ab":
        off, ro, bo, on = (W[(arm, x)] for arm in ARMS)
        D = med([p - q for p, q in zip(off, on)])
        DR = med([p - q for p, q in zip(off, ro)])
        DB = med([p - q for p, q in zip(off, bo)])
        out["per_draw"][x] = {
            "D": D, "D_R": DR, "D_B": DB,
            "sigma_R": _r(DR / D) if D > 0 else None, "sigma_B": _r(DB / D) if D > 0 else None,
            "A": _r((DR + DB) / D) if D > 0 else None,
            "S": med([p / q for p, q in zip(off, on)]), "S_read_only": med([p / q for p, q in zip(off, ro)]),
            "S_build_only": med([p / q for p, q in zip(off, bo)]),
            "J": med([r + b - o - n for o, r, b, n in zip(off, ro, bo, on)]),
            "medians": {arm: med(W[(arm, x)]) for arm in ARMS},
            "slow_share_off": sum(v > 1.1 * med(off) for v in off) / len(off)}
    pd = out["per_draw"]
    out["reporting"] = {"S_min": min(pd["a"]["S"], pd["b"]["S"]), "S_band_rpr": S_BAND}
    dev = max(abs(v - 1.0) for v in out["self_pairs"].values())
    out["resolution"] = {x: (dev * pd[x]["medians"]["off"] / pd[x]["D"] if pd[x]["D"] > 0 else None) for x in "ab"}
    untested = None
    if not all(SELF_LO <= v <= SELF_HI for v in out["self_pairs"].values()):
        untested = {"verdict": "UNTESTED", "why": "self-pairs", "detail": f"a self-pair outside [{SELF_LO}, {SELF_HI}]"}
        for x in "ab":                                 # withheld: the spare must not follow the shares
            pd[x] = {"slow_share_off": pd[x]["slow_share_off"]}
        out.pop("resolution")
        out.pop("reporting")
    elif min(pd["a"]["S"], pd["b"]["S"]) < GATE or min(pd["a"]["D"], pd["b"]["D"]) <= 0:
        untested = {"verdict": "UNTESTED", "why": "gate", "detail": f"S {min(pd['a']['S'], pd['b']['S']):.4f} below {GATE}"
                    f" or D {min(pd['a']['D'], pd['b']['D']):.4f} not above 0"}
    elif any(out["resolution"][x] > RESOLUTION for x in "ab"):
        untested = {"verdict": "UNTESTED", "why": "resolution",
                    "detail": f"draw bias {max(out['resolution'].values()):.3f} of D, above {RESOLUTION}"}
    if untested is not None:
        out["P2"], out["P3"], out["P4"] = (dict(untested) for _ in range(3))
        return out
    sb = [pd[x]["sigma_B"] for x in "ab"]
    sr = [pd[x]["sigma_R"] for x in "ab"]
    ad = [pd[x]["A"] for x in "ab"]
    out["P2"] = {"verdict": _two_sided(sb, lambda v: v >= SHARE_HI, lambda v: v <= SHARE_LO), "sigma_B": dict(zip("ab", sb))}
    out["P3"] = {"verdict": _two_sided(sr, lambda v: v <= SHARE_LO, lambda v: v >= SHARE_HI), "sigma_R": dict(zip("ab", sr))}
    p4 = _two_sided(ad, lambda v: ADD_LO <= v <= ADD_HI, lambda v: v < ADD_LO)
    if p4 == "FALSIFIED":
        p4, why = "FALSIFIED", "sub-additive"
    elif all(v > ADD_HI for v in ad):
        p4, why = "FALSIFIED", "super-additive"
    else:
        why = None
    out["P4"] = {"verdict": p4, "A": dict(zip("ab", ad)), **({"direction": why} if why else {})}
    return out


def p7(micro, per_draw):
    """REPORTING: the microbenchmark's medians beside the per-pass values the speed run implies."""
    if micro is None:
        return {"verdict": "REPORTING", "detail": "the microbenchmark record is missing"}
    out = {"verdict": "REPORTING", "micro": {k: micro.get(k) for k in ("E", "k", "T_step0", "T_max", "T_median", "cases",
                                                                        "error")}}
    if per_draw and all("D" in d for d in per_draw.values()):
        passes = N_LAYERS * ACCUM
        out["per_pass_ms"] = {x: {"D_B": d["D_B"] / passes * 1e3, "D_R": d["D_R"] / passes * 1e3,
                                  "residual": (d["D"] - d["D_R"] - d["D_B"]) / passes * 1e3} for x, d in per_draw.items()}
    return out


def _probe_binding(tag, rec, n=N_LAYERS):
    arm = tag[2:-2]
    bad = []
    if rec.get("wrapped") is not wrapped(arm):
        bad.append(f"{tag}: the wrapper bound {rec.get('wrapped')!r}")
    for st in rec.get("steps", []):
        if st.get("guarded"):
            continue                                   # a library guard ran in this call (RPA-PREREG.md, P1 rule 1)
        if st.get("rpr") != plan_counts(arm, n) or st.get("shadow") != shadow_counts(arm, n):
            bad.append(f"{tag} step {st.get('step')}: {st.get('rpr')} {st.get('shadow')} not "
                       f"{plan_counts(arm, n)} {shadow_counts(arm, n)}")
    return bad


def _seq(rec):
    return [(tuple(s.get("losses_hex", ())), s.get("grad_sha")) for s in rec.get("steps", [])], rec.get("adapter_sha_end")


def p1(probe, n=N_LAYERS):
    if probe is None:
        return {"verdict": "UNTESTED", "reason": "the probe record is missing"}
    if probe.get("error"):
        return {"verdict": "UNTESTED", "reason": f"the probe did not run: {probe['error']}"}
    arms = probe.get("arms") or {}
    for t in PROBE_TAGS:
        r = arms.get(t)
        if r is None:
            return {"verdict": "UNTESTED", "reason": f"{t} missing"}
        if r.get("error"):
            return {"verdict": "UNTESTED", "reason": f"{t} raised {r['error']}"}
        if len(r.get("steps", [])) != PROBE_STEPS or r.get("adapter_sha_end") is None:
            return {"verdict": "UNTESTED", "reason": f"{t}: {len(r.get('steps', []))} steps or no end fingerprint"}
        if r.get("adapter_sha_at_start") is None or r.get("adapter_sha_at_start") != probe.get("adapter_fp_snapshot"):
            return {"verdict": "UNTESTED", "reason": f"{t} did not start from the snapshot"}
    bind = sum((_probe_binding(t, arms[t], n) for t in PROBE_TAGS), [])
    if bind:
        return {"verdict": "UNTESTED", "reason": "the probe's binding failed", "binding": bind[:8]}
    ref = _seq(arms["P_off_1"])
    if _seq(arms["P_off_2"]) != ref:
        return {"verdict": "UNTESTED", "reason": "the control does not reproduce itself (P_off_1 != P_off_2)"}
    diff = [t for t in PROBE_TAGS if not t.startswith("P_off_") and _seq(arms[t]) != ref]
    return {"verdict": "FALSIFIED", "reason": f"{diff} differ from P_off_1 in bytes", "differ": diff} if diff else \
        {"verdict": "HELD"}


def p5(recs):
    hits = []
    for c in (recs["warmup"] or {}).get("calls", []):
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


def _sub(a, b):
    return None if a is None or b is None else a - b


def reduce(recs):
    out = {"reasons": []}
    out["P1"] = p1(recs["probe"])
    out["P5"] = p5(recs)
    out["P7"] = p7(recs.get("micro"), None)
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
        return out
    r34 = section3(recs["warmup"]) + section4(recs["census"], recs["speed"])
    if r34:
        out.update(verdict="VOID", reasons=r34)
        return out
    speed = recs["speed"]
    cos = {f"{p['arm']}_{p['draw']}": p["grads_vs_ref"]["cosine"] for p in speed["steps"][0]["presentations"]}
    gmin = min(cos.values())
    out["gross"] = {"G": {"min_cosine": gmin, "held": gmin >= G_BAR, "bar": G_BAR, "cosines": cos,
                          "max_rel": {f"{p['arm']}_{p['draw']}": p["grads_vs_ref"].get("max_rel")
                                      for p in speed["steps"][0]["presentations"]}}}
    c = recs["census"]["arms"]
    out["P6"] = {"verdict": "REPORTING",
                 "measured": {"off-on": _sub(c["off"]["flagged_syncs"], c["on"]["flagged_syncs"]),
                              "build_only-on": _sub(c["build_only"]["flagged_syncs"], c["on"]["flagged_syncs"]),
                              "read_only-on": _sub(c["read_only"]["flagged_syncs"], c["on"]["flagged_syncs"])},
                 "arithmetic": SYNC_ARITH, "census": c}
    if not out["gross"]["G"]["held"]:
        out["verdict"] = "NUMERICS_FALSIFIED"
        out["P2"] = out["P3"] = out["P4"] = {"verdict": "UNTESTED", "why": "numerics"}
        return out
    out["verdict"] = "VALID"
    sr = speed_read(speed)
    out["P2"], out["P3"], out["P4"] = sr.pop("P2"), sr.pop("P3"), sr.pop("P4")
    out["speed"] = sr
    out["P7"] = p7(recs.get("micro"), sr["per_draw"])
    peaks = {}
    for st in speed["steps"][WARM:]:
        for p in st["presentations"]:
            k = f"{p['arm']}_{p['draw']}"
            peaks[k] = max(peaks.get(k, 0), p.get("peak_alloc", 0))
    kern = {}
    for st in speed["steps"][WARM:]:
        for p in st["presentations"]:
            tot = kern.setdefault(f"{p['arm']}_{p['draw']}", {})
            for name, d in (p.get("kernel") or {}).items():
                for k, n in d.items():
                    tot.setdefault(name, {})[k] = tot.get(name, {}).get(k, 0) + n
    out["reporting"] = {"timed_peaks": peaks, "kernel_counters_timed": kern, "losses_equal_every_step":
                        all(len({tuple(p.get("losses_hex") or ()) for p in st["presentations"]}) == 1
                            for st in speed["steps"])}
    return out


# ------------------------------------------------------------------------------------------------------- self-test --

def _fake(walls=None, cos=0.99993, census=None, walls_b=None):
    """A VALID reading: walls per arm (seconds; ``walls_b`` overrides the b draws), a step-to-step jitter and a slow level,
    the registered order and counts."""
    walls = walls or {"off": 3.60, "read_only": 2.90, "build_only": 3.59, "on": 2.88}
    walls_b = {**walls, **(walls_b or {})}
    versions = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "gnf4": "0.51.0",
                "gnf4_commit": PINS["gnf4_commit"], "e4b": "0.58.1", "e4b_commit": "a" * 40, "e4b_sha_env": "a" * 40,
                "model_revision": PINS["model_revision"], "gpu": "NVIDIA GeForce RTX 5090", "cc": [12, 0],
                "cublas_workspace_config": ":4096:8"}
    common = {"versions": versions, "recipe": copy.deepcopy(RECIPE), "n_fast": 48, "n_offloaded": 48,
              "ckpt": {"layers": 48, "skipped": None, "mode": "reentrant"}, "adapter_sha_snapshot": "s"}

    def rec(arm):
        return {"rpr": plan_counts(arm), "shadow": shadow_counts(arm), "wrapped": wrapped(arm),
                "xmb": {"dispatches": 0, "micro_batches": 0}}

    calls = [{"arm": a, "stagings": STAGE0 + (240 if a == "off" else 0), **rec(a)} for a in ARMS]
    warm = {**common, "calls": calls, "error": None}
    flagged = census or {"off": 409, "read_only": 217, "build_only": 409, "on": 217}
    cen = {**common, "arms": {a: {"flagged_syncs": flagged[a], **rec(a)} for a in ARMS}, "error": None}
    steps = []
    first = True
    for s in range(STEPS):
        jit = 0.002 * (s % 3) + (0.4 if (s // 6) % 2 else 0.0)        # a slow level every other six steps
        pres = []
        for pos, (arm, draw) in enumerate(order(s)):
            p = {"position": pos + 1, "arm": arm, "draw": draw, "wall_s": (walls if draw == "a" else walls_b)[arm] + jit, "losses_hex": ["0x1p+0"] * 4,
                 "stagings": STAGE0 if first else STEADY, "peak_alloc": 8 * 2 ** 30, **rec(arm)}
            first = False
            if s == 0:
                p["grads_vs_ref"] = {"cosine": 1.0 if (arm, draw) == ("off", "a") else cos}
            pres.append(p)
        steps.append({"step": s, "presentations": pres})
    speed = {**common, "steps": steps, "error": None, "adapter_sha_at_start": "s"}
    micro = {**common, "E": 128, "k": 8, "T_step0": [600, 800, 500, 700], "T_max": 4096, "T_median": 700, "error": None,
             "cases": [{"T": 600, "slots": 4800, "argsort": {"host_us": 9.0, "device_us": 12.0}}]}
    parms = {}
    for t in PROBE_TAGS:
        arm = t[2:-2]
        parms[t] = {"tag": t, "arm": arm, "wrapped": wrapped(arm), "adapter_sha_at_start": "h0", "adapter_sha_end": "h1",
                    "steps": [{"step": i, "losses_hex": ["0x1.1p+0"] * 4, "grad_sha": f"g{i}", "rpr": plan_counts(arm),
                               "shadow": shadow_counts(arm), "guarded": False} for i in range(PROBE_STEPS)]}
    probe = {**common, "error": None, "arms": parms, "adapter_fp_snapshot": "h0"}
    return {"warmup": warm, "census": cen, "speed": speed, "micro": micro, "probe": probe}


def self_test():
    cases = []

    def case(name, recs, want, **kv):
        got = reduce(copy.deepcopy(recs))
        ok = got["verdict"] == want and all(_dig(got, k) == v for k, v in kv.items())
        cases.append(name)
        assert ok, (name, want, kv, got["verdict"], got.get("reasons"), {k: _dig(got, k) for k in kv})
        return got

    # the registered order and counts
    assert order(0)[0] == ("off", "a") and plan_counts("off")["built"] == 384 and plan_counts("on")["reused"] == 192
    assert shadow_counts("read_only") == {"device_builds": 192, "reads": 0, "sizes_equal": 0}
    assert shadow_counts("build_only") == {"device_builds": 0, "reads": 192, "sizes_equal": 192}
    assert shadow_counts("on") == shadow_counts("off") == {"device_builds": 0, "reads": 0, "sizes_equal": 0}
    assert [wrapped(a) for a in ARMS] == [False, True, True, False]
    cases.append("counts")
    v = case("H_stall: the read is the gain", _fake(), "VALID",
             **{"P2.verdict": "FALSIFIED", "P3.verdict": "FALSIFIED", "P4.verdict": "HELD", "P1.verdict": "HELD",
                "P5.verdict": "HELD"})
    pd = v["speed"]["per_draw"]["a"]
    assert abs(pd["D"] - 0.72) < 1e-9 and pd["sigma_R"] == round(0.70 / 0.72, 4) and pd["sigma_B"] == round(0.01 / 0.72, 4)
    assert v["P6"]["measured"] == {"off-on": 192, "build_only-on": 192, "read_only-on": 0}
    assert abs(v["P7"]["per_pass_ms"]["a"]["D_R"] - 0.70 / 192 * 1e3) < 1e-9
    case("H_build: the build is the gain", _fake({"off": 3.60, "read_only": 3.58, "build_only": 2.90, "on": 2.88}),
         "VALID", **{"P2.verdict": "HELD", "P3.verdict": "HELD", "P4.verdict": "HELD"})
    case("each single removal just over half", _fake({"off": 3.60, "read_only": 3.23, "build_only": 3.23, "on": 2.88}),
         "VALID", **{"P2.verdict": "HELD", "P3.verdict": "FALSIFIED", "P4.verdict": "HELD"})
    case("between the bars: sigma_R 0.45, sigma_B 0.40, A 0.85",
         _fake({"off": 3.60, "read_only": 3.276, "build_only": 3.312, "on": 2.88}), "VALID",
         **{"P2.verdict": "INCONCLUSIVE", "P3.verdict": "INCONCLUSIVE", "P4.verdict": "HELD"})
    case("A 1.19 on one draw and 1.21 on the other", _fake({"off": 3.60, "read_only": 2.88, "build_only": 3.463,
                                                           "on": 2.88}, walls_b={"build_only": 3.449}), "VALID",
         **{"P4.verdict": "INCONCLUSIVE", "P3.verdict": "FALSIFIED", "P2.verdict": "FALSIFIED"})
    case("neither alone: sub-additive", _fake({"off": 3.60, "read_only": 3.58, "build_only": 3.58, "on": 2.88}), "VALID",
         **{"P2.verdict": "FALSIFIED", "P3.verdict": "HELD", "P4.verdict": "FALSIFIED", "P4.direction": "sub-additive"})
    case("each alone all of it: super-additive", _fake({"off": 3.60, "read_only": 2.88, "build_only": 2.88, "on": 2.88}),
         "VALID", **{"P2.verdict": "HELD", "P3.verdict": "FALSIFIED", "P4.verdict": "FALSIFIED",
                     "P4.direction": "super-additive"})
    case("the gate: S 1.04", _fake({"off": 1.69, "read_only": 1.63, "build_only": 1.69, "on": 1.625}), "VALID",
         **{"P2.verdict": "UNTESTED", "P2.why": "gate", "P4.why": "gate"})
    case("a fast host past the gate: S 1.08", _fake({"off": 1.69, "read_only": 1.57, "build_only": 1.69, "on": 1.563}),
         "VALID", **{"P2.verdict": "FALSIFIED", "P3.verdict": "FALSIFIED"})
    r = _fake()
    for st in r["speed"]["steps"]:
        for p in st["presentations"]:
            if p["arm"] == "build_only" and p["draw"] == "b":
                p["wall_s"] *= 1.03
    case("a self-pair at 1.03", r, "VALID", **{"P2.verdict": "UNTESTED", "P3.why": "self-pairs"})
    v = case("withheld under failed self-pairs", r, "VALID", **{"P2.why": "self-pairs"})
    assert "sigma_B" not in v["speed"]["per_draw"]["a"] and "D" not in v["speed"]["per_draw"]["b"]
    r = _fake({"off": 1.69, "read_only": 1.57, "build_only": 1.69, "on": 1.563}, walls_b={"on": 1.5755})
    v = case("resolution: a 0.8 % draw bias on a 0.127 s saving", r, "VALID", **{"P2.verdict": "UNTESTED",
                                                                                "P2.why": "resolution"})
    assert v["speed"]["resolution"]["a"] > RESOLUTION
    case("resolution holds at a 0.1 % draw bias", _fake(walls_b={"on": 2.883}), "VALID", **{"P3.verdict": "FALSIFIED"})
    case("D not above 0 is the gate", _fake({"off": 3.60, "read_only": 2.90, "build_only": 3.59, "on": 3.60}), "VALID",
         **{"P2.why": "gate"})
    r = _fake()
    r["speed"]["steps"][5]["presentations"][2]["wall_s"] *= 3              # one outlier presentation moves nothing
    case("one outlier presentation", r, "VALID", **{"P3.verdict": "FALSIFIED"})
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
    r = _fake()
    r["census"] = {UNREADABLE: "census.json: JSONDecodeError"}
    case("an unreadable record", r, "VOID")
    r = _fake()
    r["probe"]["adapter_fp_snapshot"] = "other"
    case("P1: the probe did not start from the snapshot", r, "VALID", **{"P1.verdict": "UNTESTED"})
    # section 2
    r = _fake()
    r["warmup"]["calls"] = r["warmup"]["calls"][:2]
    r["warmup"]["calls"][1] = {"arm": "read_only", "error": {"type": MISMATCH, "message": "x"}}
    r["warmup"]["error"] = {"arm": "read_only", "type": MISMATCH, "message": "x"}
    r["census"] = r["speed"] = None
    case("a warm-up mismatch", r, "SPEED_VOID", **{"P5.verdict": "FALSIFIED", "P1.verdict": "HELD"})
    r["warmup"]["error"]["type"] = "OutOfMemoryError"
    case("a warm-up OOM", r, "VOID")
    r = _fake()
    r["census"]["error"] = {"arm": "build_only", "type": MISMATCH, "message": "x"}
    r["speed"] = None
    case("a census mismatch", r, "SPEED_VOID", **{"P5.verdict": "FALSIFIED"})
    r = _fake()
    r["speed"]["steps"] = r["speed"]["steps"][:5]
    r["speed"]["error"] = {"arm": "on", "draw": "a", "step": 4, "type": "RuntimeError", "message": "x"}
    case("a raise in the speed run", r, "VOID")
    r["speed"]["error"]["type"] = MISMATCH
    case("a speed-run mismatch", r, "SPEED_VOID", **{"P5.verdict": "FALSIFIED"})
    # sections 3 and 4
    r = _fake()
    r["warmup"]["calls"][3]["stagings"] = 97
    case("warm-up on staged 97", r, "VOID")
    r = _fake()
    r["warmup"]["calls"][0]["stagings"] = 96
    case("warm-up off without its guard's stagings", r, "VOID")
    r = _fake()
    r["census"] = None
    case("census missing", r, "VOID")
    r = _fake()
    r["census"]["arms"]["read_only"]["shadow"] = shadow_counts("on")
    case("census binding: read_only without its shadow builds", r, "VOID")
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
    pr = next(p for p in r["speed"]["steps"][11]["presentations"] if p["arm"] == "on")
    pr["rpr"] = dict(pr["rpr"], reused=191)
    case("binding: one plan not reused", r, "VOID")
    r = _fake()
    pr = next(p for p in r["speed"]["steps"][3]["presentations"] if p["arm"] == "build_only")
    pr["shadow"] = dict(pr["shadow"], sizes_equal=191)
    case("binding: a fresh read whose sizes differ", r, "VOID")
    r = _fake()
    pr = next(p for p in r["speed"]["steps"][3]["presentations"] if p["arm"] == "read_only")
    pr["shadow"] = dict(pr["shadow"], device_builds=384)
    case("binding: a shadow build in the forward too", r, "VOID")
    r = _fake()
    pr = next(p for p in r["speed"]["steps"][8]["presentations"] if p["arm"] == "on")
    pr["wrapped"] = True
    case("binding: the wrapper bound for on", r, "VOID")
    r = _fake()
    pr = next(p for p in r["speed"]["steps"][8]["presentations"] if p["arm"] == "off")
    pr["xmb"] = {"dispatches": 96, "micro_batches": 384}
    case("binding: grouped dispatch", r, "VOID")
    r = _fake()
    next(p for p in r["speed"]["steps"][0]["presentations"] if p["arm"] == "build_only")["losses_hex"] = ["0x1.2p+0"] * 4
    case("step 0's losses differ", r, "VOID")
    r = _fake()
    del r["speed"]["steps"][0]["presentations"][4]["grads_vs_ref"]
    case("a step-0 comparison missing", r, "VOID")
    # section 5
    case("G at 0.998", _fake(cos=0.998), "NUMERICS_FALSIFIED", **{"P2.verdict": "UNTESTED", "P1.verdict": "HELD"})
    case("G at 0.99992 holds", _fake(cos=0.99992), "VALID")
    # P1
    r = _fake()
    r["probe"]["arms"]["P_build_only_2"]["steps"][2]["grad_sha"] = "x"
    v = case("P1 FALSIFIED", r, "VALID", **{"P1.verdict": "FALSIFIED"})
    assert v["P1"]["differ"] == ["P_build_only_2"]
    r = _fake()
    r["probe"]["arms"]["P_on_1"]["adapter_sha_end"] = "x"
    case("P1 FALSIFIED on the reuse itself", r, "VALID", **{"P1.verdict": "FALSIFIED"})
    r = _fake()
    r["probe"]["arms"]["P_off_2"]["adapter_sha_end"] = "x"
    case("P1 control does not reproduce", r, "VALID", **{"P1.verdict": "UNTESTED"})
    r = _fake()
    r["probe"]["arms"]["P_read_only_1"]["steps"][1]["shadow"] = shadow_counts("on")
    case("P1 binding: no shadow builds", r, "VALID", **{"P1.verdict": "UNTESTED"})
    r = _fake()
    r["probe"]["arms"]["P_read_only_2"]["wrapped"] = False
    case("P1 binding: the wrapper not bound", r, "VALID", **{"P1.verdict": "UNTESTED"})
    r = _fake()
    r["probe"]["arms"]["P_off_1"]["steps"][0].update(rpr={"built": 999}, guarded=True)
    case("a guarded probe step is left out of the binding", r, "VALID", **{"P1.verdict": "HELD"})
    r = _fake()
    r["probe"]["arms"]["P_on_1"]["error"] = {"type": MISMATCH, "message": "x"}
    case("a probe mismatch", r, "VALID", **{"P1.verdict": "UNTESTED", "P5.verdict": "FALSIFIED"})
    r = _fake()
    r["probe"] = {**{k: r["probe"][k] for k in r["probe"] if k != "arms"}, "error": {"type": "RuntimeError", "message": "det"}}
    case("the probe refused", r, "VALID", **{"P1.verdict": "UNTESTED"})
    r = _fake()
    r["micro"] = None
    case("the microbenchmark missing reads nothing", r, "VALID", **{"P7.verdict": "REPORTING", "P3.verdict": "FALSIFIED"})
    print(f"rpa_reduce self-test OK ({len(cases)} cases)")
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
    print("RPA_VERDICT " + json.dumps({**show, "reasons": v.get("reasons", [])[:6]}, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
