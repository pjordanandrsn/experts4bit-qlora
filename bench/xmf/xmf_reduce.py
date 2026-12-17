#!/usr/bin/env python3
"""xmf_reduce.py -- lane XMF's reducer (bench/xmf/XMF-PREREG.md, "The rule"). Reads ``warmup.json``, ``speed.json``,
``heldout_stop.json`` and ``arm_<tag>.json`` from ``--dir`` (written by ``xmf_box.py``) and writes ``verdict.json``: for one
family, the speed reading of ``moe_group=4`` (interleaved inside each step, RPX's design) and the held-out reading of each
``g > 1`` against ``g = 1`` (XN3's contrast, at the rounds that ran).

    python xmf_reduce.py --family {olmoe,mixtral} --dir DIR --out verdict.json
    python xmf_reduce.py --self-test

The statistics block below is lane XN3's (``bench/xn3/xn3_reduce.py`` on ``registration/xn3`` at ``a1e2d486``), copied byte
for byte; ``tests/test_xmf_kit.py`` pins its sha256. Pure Python: no scipy on the box.
"""
import argparse
import copy
import functools
import json
import math
import os
import statistics
import sys

# ------------------------------------------------------------------------------------------------------- the lane --

K = 20                                      # rounds (draws per moe_group) registered (XMF-PREREG.md, "How K was chosen")
K_MIN = 12                                  # the fewest complete rounds a deadline stop may leave for a held-out reading
BAR = 0.02                                  # XMB's N3 bar, borrowed through XN3: the number and its units (held-out loss)
ALPHA = 0.05                                # each one-sided test; the two-sided SHIFT interval is 95 %
G1_BAR = 1e-2                               # XMB's gross checks, borrowed unchanged
G2_BAR = 0.9
S_MIN = 1.05                                # XMB's speed bar: the smallest gain worth an opt-in lever, borrowed
SELF_LO, SELF_HI = 0.98, 1.02               # RPX's within-step self-pair band, borrowed
MEM_BAR = 24 * 2 ** 30                      # XMB's M_g bar, borrowed
MEM_START_TOL = 16 * 2 ** 20
ACCUM, WARM, TIMED = 4, 2, 32
SPEED_ARMS = ("G1", "G4")
PINS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2",
        "gnf4_commit": "30adb1bfa76f95f9ce4a4c29734b8f36de907eca"}
#: The family table (XMF-PREREG.md, "The families"). ``bar_s`` is the speed licence's bar on the per-step saving, the
#: dispatch arithmetic's low end (xmf_census.py), and ``band_s`` that arithmetic's range, REPORTING. ``ref_step_s`` is RPF's
#: flag-off layer-major step on the RTX 5090 (orientation; the box's first-round estimate when the speed run has no walls).
FAMILIES = {
    "olmoe": {"cls": "OlmoeForCausalLM", "model": "allenai/OLMoE-1B-7B-0924-Instruct",
              "revision": "7f1c97f440f06ce36705e4f2b843edb5925f4498", "n": 16, "experts": 64, "top_k": 8,
              "hidden": 2048, "inter": 1024, "route": "fused", "groups": (1, 2, 4), "bar_s": 0.044,
              "band_s": (0.044, 0.237), "ref_step_s": 1.0242},
    "mixtral": {"cls": "MixtralForCausalLM", "model": "mistralai/Mixtral-8x7B-Instruct-v0.1",
                "revision": "eba92302a2861cdc0098cc54bc9f17cb2c47eb61", "n": 32, "experts": 8, "top_k": 2,
                "hidden": 4096, "inter": 14336, "route": "dense", "groups": (1, 4), "bar_s": 0.686,
                "band_s": (0.686, 1.738), "ref_step_s": 3.1814},
}


def round_order(r, groups):
    """The arms of held-out round ``r`` (1-based): odd rounds in ``groups`` order, even rounds reversed (XN3's)."""
    return tuple(groups) if r % 2 else tuple(reversed(groups))


def tags(family, k=K):
    """Every held-out arm's tag in run order: ``G<g>-<round>``, rounds 01 to ``k``."""
    gs = FAMILIES[family]["groups"]
    return tuple(f"G{g}-{r:02d}" for r in range(1, k + 1) for g in round_order(r, gs))


def round_of(tag):
    return int(tag.split("-")[1])


def group_of(tag):
    return int(tag[1])


def order(s):
    """The speed run's presentation order at step ``s``: [(arm, draw)] x 4. Row ``s mod 2`` of the 2 x 2 Williams square
    (G1 G4, then G4 G1), in order, then reversed; the first half is the ``a`` draws when floor(s / 2) is even, else ``b``.
    Over any four consecutive steps each (arm, draw) takes each of the four positions once."""
    row = SPEED_ARMS if s % 2 == 0 else tuple(reversed(SPEED_ARMS))
    first, second = ("a", "b") if (s // 2) % 2 == 0 else ("b", "a")
    return [(a, first) for a in row] + [(a, second) for a in reversed(row)]


def recipe(family):
    return {"family": family, "seq": 2048, "mb_rows": 2, "accum": ACCUM, "warm": WARM, "timed": TIMED, "seed": 3407,
            "lr": 2e-4, "r": 16, "alpha": 16, "held_rows": 16, "k": K, "k_min": K_MIN,
            "groups": list(FAMILIES[family]["groups"]), "speed_arms": list(SPEED_ARMS), "tags": list(tags(family))}


def expected_xmb(g, n):
    """Per step (or presentation): the forward and the reentrant checkpoint's one recompute, every layer, ceil(ACCUM / g)
    groups each (XMB's count, with the family's n)."""
    if g == 1:
        return {"dispatches": 0, "micro_batches": 0}
    return {"dispatches": 2 * n * -(-ACCUM // g), "micro_batches": 2 * n * ACCUM}


# --------------------------------------------------------------------------------------------------------- statistics --

def _betacf(a, b, x):
    """The continued fraction of the regularized incomplete beta (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def betainc(a, b, x):
    """The regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1.0 - x) / b


def gammainc(a, x):
    """The regularized lower incomplete gamma P(a, x): the series below a + 1, the continued fraction above."""
    if x <= 0.0:
        return 0.0
    lg = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1.0:
        term = total = 1.0 / a
        n = a
        for _ in range(1000):
            n += 1.0
            term *= x / n
            total += term
            if abs(term) < abs(total) * 1e-16:
                break
        return total * math.exp(lg)
    tiny = 1e-300
    b = x + 1.0 - a
    c, d = 1.0 / tiny, 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = b + an / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        if abs(d * c - 1.0) < 1e-16:
            break
    return 1.0 - math.exp(lg) * h


def t_cdf(t, df):
    p = 0.5 * betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - p if t > 0 else p


def _bisect(f, q, lo, hi):
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if f(mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


@functools.lru_cache(maxsize=None)
def t_ppf(q, df):
    """Student's t quantile, ``q`` in (0.5, 1)."""
    return _bisect(lambda t: t_cdf(t, df), q, 0.0, 1e3)


@functools.lru_cache(maxsize=None)
def chi2_ppf(q, df):
    return _bisect(lambda x: gammainc(df / 2.0, x / 2.0), q, 0.0, 1e4)


def contrast(mean_ref, sd_ref, mean_g, sd_g, k=K, bar=BAR, alpha=ALPHA):
    """One registered contrast: ``gap = mean_g - mean_ref`` of two arms of ``k`` draws each, ``se = sqrt((sd_ref^2 +
    sd_g^2) / k)`` on ``2 (k - 1)`` degrees of freedom (Student's two-sample interval; for equal ``k`` the same standard error
    as Welch's).

    - ``N3_K``: XMB's rule at ``k`` draws, HELD iff ``|gap| <= bar``.
    - ``EQUIV``: the 90 % interval inside ``(-bar, bar)`` (two one-sided tests at ``alpha``): ``|gap| + t_{1-alpha} se <= bar``.
    - ``BEYOND``: the true ``|gap|`` exceeds ``bar`` at ``alpha``, one-sided: ``|gap| - t_{1-alpha} se > bar``.
    - ``SHIFT``: the 95 % interval excludes 0: ``|gap| > t_{1-alpha/2} se``.
    """
    df = 2 * (k - 1)
    se = math.sqrt((sd_ref * sd_ref + sd_g * sd_g) / k)
    gap = mean_g - mean_ref
    t1, t2 = t_ppf(1.0 - alpha, df), t_ppf(1.0 - alpha / 2.0, df)
    equiv = abs(gap) + t1 * se <= bar
    beyond = abs(gap) - t1 * se > bar
    shift = abs(gap) > t2 * se
    if beyond:
        reading = "BEYOND_BAR"
    elif equiv:
        reading = "WITHIN_BAR_SHIFT" if shift else "NOISE"
    else:
        reading = "SHIFT_UNSIZED" if shift else "UNRESOLVED"
    return {"gap": gap, "se": se, "df": df, "ci90": [gap - t1 * se, gap + t1 * se], "ci95": [gap - t2 * se, gap + t2 * se],
            "N3_K": "HELD" if abs(gap) <= bar else "FALSIFIED", "EQUIV": equiv, "BEYOND": beyond, "SHIFT": shift,
            "reading": reading}


def sd_interval(pooled_var, df, conf=0.95):
    """The pooled same-arm standard deviation and its two-sided chi-square interval."""
    lo_q, hi_q = (1.0 - conf) / 2.0, 1.0 - (1.0 - conf) / 2.0
    return {"sd": math.sqrt(pooled_var), "df": df, "ci95": [math.sqrt(df * pooled_var / chi2_ppf(hi_q, df)),
                                                             math.sqrt(df * pooled_var / chi2_ppf(lo_q, df))]}


# ------------------------------------------------------------------------------------------------------------ records --

def _read(d, name):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return None
    try:
        with open(p) as f:
            r = json.load(f)
    except (OSError, ValueError) as e:
        return {"_unreadable": f"{type(e).__name__}: {e}"}
    return r if isinstance(r, dict) else {"_unreadable": f"not a JSON object ({type(r).__name__})"}


def _load(d, family):
    arms = {t: _read(d, f"arm_{t}.json") for t in tags(family)}
    return _read(d, "warmup.json"), _read(d, "speed.json"), _read(d, "heldout_stop.json"), arms


def _stack(rec):
    v = rec.get("versions") or {}
    return {k: v.get(k) for k in ("torch", "transformers", "bitsandbytes", "gnf4", "gnf4_commit", "e4b", "e4b_commit",
                                  "model_revision", "gpu", "cc")}


def _num(x, positive=False):
    """A finite real number (never a bool), and above 0 when ``positive``: anything else fails its gate."""
    ok = isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    return ok and (x > 0 if positive else True)


def _hex4(x):
    return isinstance(x, list) and len(x) == ACCUM and all(isinstance(h, str) and h for h in x)


def _common_checks(name, r, fam, family, reasons):
    n = fam["n"]
    if r.get("recipe") != recipe(family):
        reasons.append(f"{name}: recipe is not the registered one")
    if r.get("model_class") != fam["cls"]:
        reasons.append(f"{name}: the model loaded as {r.get('model_class')!r}, not {fam['cls']}")
    if r.get("n_fast") != n:
        reasons.append(f"{name}: enable_fast_train patched {r.get('n_fast')}, not {n}")
    if r.get("n_offloaded") != n:
        reasons.append(f"{name}: {r.get('n_offloaded')} offload handles, not {n}")
    ck = r.get("ckpt") or {}
    if ck.get("layers") != n or ck.get("mode") != "reentrant":
        reasons.append(f"{name}: e4b's checkpoint on {ck.get('layers')} layer(s), mode {ck.get('mode')!r}, not {n} reentrant")


def _start_checks(name, r, warm, reasons):
    if r.get("adapter_sha_at_start") != r.get("adapter_sha_snapshot") or r.get("adapter_sha_snapshot") != warm.get(
            "adapter_sha_snapshot"):
        reasons.append(f"{name} did not start from the snapshot")
    mb = warm.get("mem_baseline")
    if mb is None or not isinstance(r.get("mem_at_start"), int) or abs(r["mem_at_start"] - mb) > MEM_START_TOL:
        reasons.append(f"{name}: start memory {r.get('mem_at_start')} is more than 16 MiB off the baseline {mb}")


def _run_level(family, warm, speed, arms):
    """The whole run's terms: VOID, SPLIT_INEXACT or REFUSED_MEMORY, or None (go on)."""
    fam = FAMILIES[family]
    if warm is None or "_unreadable" in warm:
        return "VOID", ["the warm-up record is missing or unreadable"]
    reasons = []
    recs = [("warmup", warm)]
    if speed is not None and "_unreadable" not in speed:
        recs.append(("speed", speed))
    recs += [(t, a) for t, a in arms.items() if a is not None and "_unreadable" not in a]
    stacks = {name: _stack(r) for name, r in recs}
    if len({json.dumps(s, sort_keys=True) for s in stacks.values()}) != 1:
        reasons.append("mixed stacks across records")
    s0 = stacks["warmup"]
    for k, want in {**PINS, "model_revision": fam["revision"]}.items():
        if s0.get(k) != want:
            reasons.append(f"off-pin: {k} is {s0.get(k)!r}, registered {want!r}")
    if s0.get("cc") != [12, 0] or "5090" not in str(s0.get("gpu")):
        reasons.append(f"card {s0.get('gpu')!r} at compute capability {s0.get('cc')!r}, registered the RTX 5090 at [12, 0]")
    for name, r in recs:
        if r.get("cublas_workspace_config") is not None:
            reasons.append(f"{name}: CUBLAS_WORKSPACE_CONFIG={r.get('cublas_workspace_config')!r}, registered unset")
    for name, r in recs:
        _common_checks(name, r, fam, family, reasons)
    err = warm.get("error")
    calls = warm.get("calls") or []
    if err is not None:
        g, typ = err.get("moe_group"), err.get("type")
        if g in (2, 4) and typ == "LayerMajorDriftError" and not reasons:
            return "SPLIT_INEXACT", [f"the warm-up's g={g} call raised LayerMajorDriftError: {str(err.get('message'))[:200]}"]
        if g in (2, 4) and typ == "OutOfMemoryError" and not reasons:
            return "REFUSED_MEMORY", [f"the warm-up's g={g} call ran out of memory"]
        reasons.append(f"the warm-up's g={g} call raised {typ}: {str(err.get('message', ''))[:200]}")
    else:
        if [c.get("moe_group") for c in calls] != [1, 2, 4]:
            reasons.append(f"the warm-up's calls are {[c.get('moe_group') for c in calls]}, not [1, 2, 4]")
        for c in calls:
            if c.get("moe_group") in (2, 4) and not (isinstance(c.get("guard"), dict) and _num(c["guard"].get("max_rel_diff"))):
                reasons.append(f"the warm-up's g={c.get('moe_group')} guard reading is missing")
    if reasons:
        return "VOID", reasons
    return None, []


# -------------------------------------------------------------------------------------------------------- speed --

def _speed_reading(family, warm, speed):
    fam = FAMILIES[family]
    n = fam["n"]
    out = {"reading": None, "reasons": []}
    rs = out["reasons"]
    if speed is None or "_unreadable" in speed:
        out["reading"] = "VOID"
        rs.append("the speed record is missing or unreadable")
        return out
    err = speed.get("error")
    if err is not None:
        if err.get("type") == "OutOfMemoryError" and str(err.get("arm")) == "G4":
            out["reading"] = "REFUSED_MEMORY"
            rs.append(f"the speed run's G4 presentation at step {err.get('step')} ran out of memory")
        else:
            out["reading"] = "VOID"
            rs.append(f"the speed run raised {err.get('type')} at step {err.get('step')} ({err.get('arm')}_"
                      f"{err.get('draw')})")
        return out
    _start_checks("speed", speed, warm, rs)
    steps = speed.get("steps") or []
    if len(steps) != WARM + TIMED:
        rs.append(f"speed: {len(steps)} steps, not {WARM + TIMED}")
        out["reading"] = "VOID"
        return out
    for s, st in enumerate(steps):
        prs = (st.get("presentations") or []) if isinstance(st, dict) else []
        if not all(isinstance(p, dict) for p in prs):
            prs = []
        got = [(p.get("arm"), p.get("draw")) for p in prs]
        if not isinstance(st, dict) or st.get("step") != s or got != order(s) or [p.get("position") for p in prs] != [1, 2, 3, 4]:
            rs.append(f"speed: step {s} presented {got}, not the registered {order(s)}")
            continue
        for p in prs:
            first = s == 0 and p.get("position") == 1
            if p.get("stagings") != (2 * n if first else 2 * n - 1):
                rs.append(f"speed: step {s} {p['arm']}_{p['draw']} staged {p.get('stagings')}, not "
                          f"{2 * n if first else 2 * n - 1}")
            want = expected_xmb(group_of(p["arm"]), n)
            if p.get("xmb") != want:
                rs.append(f"speed: step {s} {p['arm']}_{p['draw']} counted {p.get('xmb')}, not {want} (engagement)")
            if not _num(p.get("wall_s"), positive=True) or not _num(p.get("peak_alloc")):
                rs.append(f"speed: step {s} {p['arm']}_{p['draw']} has no finite wall or peak")
            if s == 0 and (not _num((p.get("grads_vs_ref") or {}).get("cosine")) or not _hex4(p.get("losses_hex"))):
                rs.append(f"speed: step 0 {p['arm']}_{p['draw']} has no finite gradient comparison or no four losses")
    if not rs:
        p0 = steps[0]["presentations"]
        for arm in SPEED_ARMS:
            hx = {json.dumps(p.get("losses_hex")) for p in p0 if p["arm"] == arm}
            if len(hx) != 1:
                rs.append(f"speed: step 0's {arm} presentations do not have byte-equal losses")
    if rs:
        out["reading"] = "VOID"
        return out
    # ---- the readings
    timed = steps[WARM:]

    def wall(st, arm, draw):
        return next(p["wall_s"] for p in st["presentations"] if p["arm"] == arm and p["draw"] == draw)

    self_pair = {arm: statistics.median([wall(st, arm, "b") / wall(st, arm, "a") for st in timed]) for arm in SPEED_ARMS}
    S = {x: statistics.median([wall(st, "G1", x) / wall(st, "G4", x) for st in timed]) for x in ("a", "b")}
    D = {x: statistics.median([wall(st, "G1", x) - wall(st, "G4", x) for st in timed]) for x in ("a", "b")}
    med = {f"{arm}{x}": statistics.median([wall(st, arm, x) for st in timed]) for arm in SPEED_ARMS for x in ("a", "b")}
    peak = {arm: max(p["peak_alloc"] for st in timed for p in st["presentations"] if p["arm"] == arm) for arm in SPEED_ARMS}
    cos4 = [p["grads_vs_ref"]["cosine"] for p in steps[0]["presentations"] if p["arm"] == "G4"]
    route = _route_premise(family, [p for st in timed for p in st["presentations"]])
    g1_ref = (med["G1a"] + med["G1b"]) / 2.0
    lo, hi = fam["band_s"]
    out.update({"self_pairs": self_pair, "S_4": min(S.values()), "S_4_per_draw": S, "delta_s": min(D.values()),
                "delta_s_per_draw": D, "medians_s": med, "timed_peak": peak, "peak_g4_minus_g1": peak["G4"] - peak["G1"],
                "G2_speed": {"min_cosine": min(cos4), "held": min(cos4) >= G2_BAR}, "route": route,
                "bar_s": fam["bar_s"], "band_s": [lo, hi],
                "band_S": [g1_ref / (g1_ref - lo), (g1_ref / (g1_ref - hi)) if hi < g1_ref else None]})
    s4 = out["S_4"]
    out["vs_band"] = ("below" if s4 < out["band_S"][0] else "inside" if out["band_S"][1] is None or s4 <= out["band_S"][1]
                      else "above")
    if not out["G2_speed"]["held"]:
        out["reading"] = "GROSS_FAIL"
    elif peak["G4"] > MEM_BAR:
        out["reading"] = "REFUSED_MEMORY"
    elif not all(SELF_LO <= v <= SELF_HI for v in self_pair.values()):
        out["reading"] = "UNTESTED"
        rs.append(f"self-pairs {self_pair} outside [{SELF_LO}, {SELF_HI}]")
    elif not route["as_modelled"]:
        out["reading"] = "UNTESTED"
        rs.append(f"the arithmetic's route premise failed: {route}")
    elif s4 < S_MIN:
        out["reading"] = "NO_GAIN"
    elif out["delta_s"] >= fam["bar_s"]:
        out["reading"] = "LICENSED"
    else:
        out["reading"] = "SHORT"
    return out


def _route_premise(family, prs):
    """The arithmetic's premise, on every timed presentation: OLMoE's expert GEMMs take grouped-nf4-gemm's fused kernels (its
    prefill launches counted, no dense-route call), Mixtral's the dense route (dense calls counted, no fused prefill launch)."""
    fused = [sum((p.get("kernel") or {}).get("PREFILL_BM_STATS", {}).values()) for p in prs]
    dense = [((p.get("kernel") or {}).get("ROUTE_STATS") or {}).get("dense_fwd", 0) for p in prs]
    if FAMILIES[family]["route"] == "fused":
        ok = all(f > 0 for f in fused) and all(d == 0 for d in dense)
    else:
        ok = all(d > 0 for d in dense) and all(f == 0 for f in fused)
    return {"route": FAMILIES[family]["route"], "as_modelled": ok, "fused_launches": [min(fused), max(fused)] if fused
            else None, "dense_fwd_calls": [min(dense), max(dense)] if dense else None}


# ------------------------------------------------------------------------------------------------------ held-out --

def _arm_checks(t, a, warm, n, reasons):
    g = group_of(t)
    _start_checks(t, a, warm, reasons)
    steps = a.get("steps") or []
    if len(steps) != WARM + TIMED or not all(isinstance(s, dict) for s in steps):
        reasons.append(f"{t}: {len(steps)} steps (or a step that is not a record), not {WARM + TIMED}")
        return
    if any(s.get("step") != j for j, s in enumerate(steps)):
        reasons.append(f"{t}: its steps are not numbered 0 to {WARM + TIMED - 1}")
        return
    if not all(_num(s.get("wall_s"), positive=True) and _num(s.get("peak_alloc")) for s in steps):
        reasons.append(f"{t}: a step without a finite wall or peak")
    if not _hex4(a.get("step0_hex")):
        reasons.append(f"{t}: no step-0 losses")
    if steps[0].get("stagings") != 2 * n or any(s.get("stagings") != 2 * n - 1 for s in steps[1:]):
        reasons.append(f"{t}: stagings {steps[0].get('stagings')} then {sorted({s.get('stagings') for s in steps[1:]})}, "
                       f"not {2 * n} then {2 * n - 1}")
    want = expected_xmb(g, n)
    bad = [s.get("step") for s in steps if (s.get("xmb") or {}) != want]
    if bad:
        reasons.append(f"{t}: steps {bad[:5]} counted {steps[bad[0]].get('xmb')}, not {want} (engagement)")
    if not _num((steps[0].get("grads_vs_ref") or {}).get("cosine")):
        reasons.append(f"{t}: no finite step-0 gradient comparison")
    if not _num(a.get("heldout")):
        reasons.append(f"{t}: no finite held-out loss")


def _rounds(family, stop, arms):
    """The complete rounds, from round 1 on, and whether the rest is accounted for by a deadline stop."""
    gs = FAMILIES[family]["groups"]
    done = 0
    for r in range(1, K + 1):
        if all(arms.get(f"G{g}-{r:02d}") is not None for g in gs):
            done = r
        else:
            break
    later = [t for t, a in arms.items() if a is not None and round_of(t) > done]
    return done, later


def _heldout_reading(family, warm, stop, arms):
    fam = FAMILIES[family]
    n, gs = fam["n"], fam["groups"]
    out = {"reading": {}, "reasons": [], "k": None}
    rs = out["reasons"]
    done, later = _rounds(family, stop, arms)
    out["k"] = done
    present = {t: a for t, a in arms.items() if a is not None and round_of(t) <= done}
    for t, a in arms.items():
        if a is not None and "_unreadable" in a:
            rs.append(f"arm {t} is unreadable")
    ooms = sorted(t for t, a in arms.items() if a is not None and "_unreadable" not in a and a.get("oom"))
    errs = sorted(t for t, a in arms.items() if a is not None and "_unreadable" not in a and a.get("error"))
    if any(group_of(t) > 1 for t in ooms) and not any(group_of(t) == 1 for t in ooms) and not errs and not rs:
        for g in gs[1:]:
            out["reading"][str(g)] = "REFUSED_MEMORY" if any(group_of(t) == g for t in ooms) else "VOID"
        rs.append(f"held-out arm(s) {ooms} ran out of memory")
        return out
    if ooms or errs:
        rs.append(f"held-out arm(s) {ooms + errs} ended in an OOM or a raise")
    if later:
        rs.append(f"arm(s) {sorted(later)[:4]} exist after the last complete round {done}")
    if done < K:
        if stop is None or "_unreadable" in stop:
            rs.append(f"{done} of {K} rounds, and no stop record")
        elif not (stop.get("stopped") is True and stop.get("reason") == "deadline" and stop.get("rounds_done") == done):
            rs.append(f"{done} of {K} rounds, and the stop record does not say a deadline stopped them after round {done}: "
                      f"{ {k: stop.get(k) for k in ('stopped', 'reason', 'rounds_done')} }")
    elif stop is not None and "_unreadable" not in stop and stop.get("rounds_done") not in (None, K):
        rs.append(f"the stop record says {stop.get('rounds_done')} rounds, but {K} ran")
    for t, a in present.items():
        if "_unreadable" not in a and not a.get("oom") and not a.get("error"):
            _arm_checks(t, a, warm, n, rs)
    if rs:
        for g in gs[1:]:
            out["reading"][str(g)] = "VOID"
        return out
    if done < K_MIN:
        for g in gs[1:]:
            out["reading"][str(g)] = "UNREAD_DEADLINE"
        rs.append(f"a deadline stop after {done} rounds, fewer than {K_MIN}")
        return out
    main = [t for t in tags(family) if round_of(t) <= done]
    h = {g: [present[t]["heldout"] for t in main if group_of(t) == g] for g in gs}
    mean = {g: statistics.fmean(h[g]) for g in gs}
    sd = {g: statistics.stdev(h[g]) for g in gs}
    out["draws"] = {str(g): {"heldout": h[g], "mean": mean[g], "sd": sd[g]} for g in gs}
    out["sigma"] = sd_interval(statistics.fmean([sd[g] ** 2 for g in gs]), len(gs) * (done - 1))
    guards = {c.get("moe_group"): c.get("guard") for c in warm.get("calls", [])}
    out["contrasts"] = {}
    for g in gs[1:]:
        cos = [present[t]["steps"][0]["grads_vs_ref"]["cosine"] for t in main if group_of(t) == g]
        g1 = guards[g]["max_rel_diff"]
        gross = {"G1": {"max_rel_diff": g1, "held": g1 <= G1_BAR}, "G2": {"min_cosine": min(cos), "held": min(cos) >= G2_BAR}}
        row = {"gross": gross}
        if gross["G1"]["held"] and gross["G2"]["held"]:
            row.update(contrast(mean[1], sd[1], mean[g], sd[g], k=done))
            out["reading"][str(g)] = row["reading"]
        else:
            out["reading"][str(g)] = "GROSS_FAIL"
        out["contrasts"][str(g)] = row
    if 2 in gs and all(out["reading"][str(g)] != "GROSS_FAIL" for g in gs[1:]):
        c = contrast(mean[4], sd[4], mean[2], sd[2], k=done)
        out["g4_vs_g2"] = {"diff": c["gap"], "se": c["se"], "df": c["df"], "ci95": c["ci95"],
                           "reading": "DIFFER" if c["SHIFT"] else "NOT_DISTINGUISHED",
                           "g2_further_from_g1": abs(mean[2] - mean[1]) > abs(mean[4] - mean[1])}
    out["round_trend"] = {str(g): _spearman(list(range(1, done + 1)), h[g]) for g in gs}
    out["conditional_on_independence"] = any(v is not None and abs(v) >= 0.6 for v in out["round_trend"].values())
    med = {t: statistics.median([s["wall_s"] for s in present[t]["steps"][WARM:]]) for t in main}
    by_g = {g: [med[t] for t in main if group_of(t) == g] for g in gs}
    out["speed_reporting"] = {"median_of_medians_s": {str(g): statistics.median(by_g[g]) for g in gs},
                              "S": {str(g): statistics.median(by_g[1]) / statistics.median(by_g[g]) for g in gs[1:]}}
    out["step0_same_bytes"] = {str(g): len({json.dumps(present[t].get("step0_hex")) for t in main if group_of(t) == g}) == 1
                               for g in gs}
    out["timed_peak"] = {str(g): max(max(s["peak_alloc"] for s in present[t]["steps"][WARM:]) for t in main
                                     if group_of(t) == g) for g in gs}
    return out


def _spearman(x, y):
    def ranks(v):
        order_ = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order_[j + 1]] == v[order_[i]]:
                j += 1
            for m in range(i, j + 1):
                r[order_[m]] = (i + j) / 2.0 + 1.0
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None


# ------------------------------------------------------------------------------------------------------ the verdict --

LANE = {"NOISE": "LICENSED", "WITHIN_BAR_SHIFT": "LICENSED", "BEYOND_BAR": "HELDOUT_BEYOND",
        "SHIFT_UNSIZED": "LICENSED_SPEED_ONLY", "UNRESOLVED": "LICENSED_SPEED_ONLY", "UNREAD_DEADLINE": "LICENSED_SPEED_ONLY",
        "VOID": "LICENSED_SPEED_ONLY"}


def lane_verdict(speed_reading, heldout4, g1_held):
    """The family's verdict for moe_group=4, first row that applies (XMF-PREREG.md, "The verdict")."""
    if not g1_held or speed_reading == "GROSS_FAIL" or heldout4 == "GROSS_FAIL":
        return "NUMERICS_FALSIFIED"
    if "REFUSED_MEMORY" in (speed_reading, heldout4):
        return "REFUSED_MEMORY"
    if speed_reading in ("VOID", "UNTESTED", "NO_GAIN", "SHORT"):
        return speed_reading
    return LANE[heldout4]


def reduce(family, warm, speed, stop, arms):
    """The registered rule; any exception in reading the records reads VOID with its reason (rule 7: fail closed)."""
    try:
        return _reduce(family, warm, speed, stop, arms)
    except Exception as e:                                  # a record the gates did not foresee: never a pass
        return {"family": family, "speed": None, "heldout": None, "verdict": "VOID", "lane": "VOID",
                "reasons": [f"the reducer could not read the records: {type(e).__name__}: {str(e)[:300]}"]}


def _reduce(family, warm, speed, stop, arms):
    base = {"family": family, "speed": None, "heldout": None, "lane": None, "reasons": []}
    run, why = _run_level(family, warm, speed, arms)
    if run is not None:
        return {**base, "verdict": run, "lane": run, "reasons": why}
    sp = _speed_reading(family, warm, speed)
    ho = _heldout_reading(family, warm, stop, arms)
    guards = {c.get("moe_group"): c.get("guard") for c in warm.get("calls", [])}
    g1 = {str(g): {"max_rel_diff": guards[g]["max_rel_diff"], "held": guards[g]["max_rel_diff"] <= G1_BAR} for g in (2, 4)}
    lane = lane_verdict(sp["reading"], ho["reading"].get("4"), g1["4"]["held"])
    rep = {"heldout_untrained": warm.get("heldout_untrained"), "guards": guards, "G1": g1}
    return {**base, "verdict": "READ", "speed": sp, "heldout": ho, "lane": lane, "reporting": rep}


# ------------------------------------------------------------------------------------------------------- self-test --

_VERSIONS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "gnf4": "0.51.0",
             "gnf4_commit": PINS["gnf4_commit"], "e4b": "0.58.1", "e4b_commit": "a" * 40, "gpu": "NVIDIA GeForce RTX 5090",
             "cc": [12, 0]}


def _kernel(family):
    return ({"PREFILL_BM_STATS": {"32": 40}, "ROUTE_STATS": {"dense_fwd": 0}} if FAMILIES[family]["route"] == "fused" else
            {"PREFILL_BM_STATS": {"32": 0}, "ROUTE_STATS": {"dense_fwd": 256}})


def _fake(family, heldout=None, walls=None, cos=0.98, guard_rel=0.0094, rounds=K, k_stop=None):
    """A complete READ-able record set for ``family``. ``heldout`` maps g to its draws, ``walls`` (G1, G4) the speed walls."""
    fam = FAMILIES[family]
    n, gs = fam["n"], fam["groups"]
    heldout = heldout or {g: [1.030 + 0.001 * g + 0.012 * ((i % 4) - 1.5) / 1.5 for i in range(K)] for g in gs}
    w1, w4 = walls or ((1.02, 0.85) if family == "olmoe" else (3.18, 2.30))
    common = {"versions": {**_VERSIONS, "model_revision": fam["revision"]}, "recipe": recipe(family),
              "model_class": fam["cls"], "n_fast": n, "n_offloaded": n, "ckpt": {"layers": n, "skipped": None,
                                                                                   "mode": "reentrant"}}
    warm = {**common, "calls": [{"moe_group": 1, "guard": None},
                                {"moe_group": 2, "guard": {"moe_group": 2, "max_rel_diff": guard_rel}},
                                {"moe_group": 4, "guard": {"moe_group": 4, "max_rel_diff": guard_rel}}],
            "error": None, "mem_baseline": 1000, "adapter_sha_snapshot": "s", "heldout_untrained": 4.2}
    steps = []
    for s in range(WARM + TIMED):
        prs = []
        for pos, (arm, draw) in enumerate(order(s)):
            w = (w1 if arm == "G1" else w4) * (1.0 + 0.002 * ((s + pos) % 3 - 1))
            p = {"position": pos + 1, "arm": arm, "draw": draw, "wall_s": w, "stagings": 2 * n if s == 0 and pos == 0
                 else 2 * n - 1, "peak_alloc": (6 if arm == "G1" else 7) * 2 ** 30, "xmb": expected_xmb(group_of(arm), n),
                 "kernel": _kernel(family), "losses_hex": [f"0x1.{group_of(arm)}p+0"] * 4}
            if s == 0:
                p["grads_vs_ref"] = {"cosine": 1.0 if (arm, draw) == ("G1", "a") else (0.9999 if arm == "G1" else cos)}
            prs.append(p)
        steps.append({"step": s, "presentations": prs})
    speed = {**common, "steps": steps, "error": None, "adapter_sha_at_start": "s", "adapter_sha_snapshot": "s",
             "mem_at_start": 1000}
    arms, seen = {t: None for t in tags(family)}, {g: 0 for g in gs}
    for t in tags(family):
        r, g = round_of(t), group_of(t)
        if r > rounds:
            continue
        i = seen[g]
        seen[g] += 1
        st = [{"step": j, "wall_s": (w1 if g == 1 else w4) + 0.001 * (j % 3), "stagings": 2 * n if j == 0 else 2 * n - 1,
               "peak_alloc": 6 * 2 ** 30, "xmb": expected_xmb(g, n), "loss": 1.5,
               "losses_hex": [f"0x1.{g}p+0"] * 4 if j == 0 else [f"0x1.{g}{i:02x}p+0"] * 4} for j in range(WARM + TIMED)]
        st[0]["grads_vs_ref"] = {"cosine": 1.0 if t == "G1-01" else (0.99993 if g == 1 else cos)}
        arms[t] = {**common, "tag": t, "moe_group": g, "steps": st, "adapter_sha_at_start": "s", "adapter_sha_snapshot": "s",
                   "mem_at_start": 1000, "heldout": heldout[g][i], "step0_hex": [f"0x1.{g}p+0"] * 4}
    stop = {"rounds_done": rounds, "stopped": rounds < K, "reason": "deadline" if rounds < K else None}
    if k_stop is not None:
        stop["rounds_done"] = k_stop
    return warm, speed, stop, arms


def self_test():
    cases = []

    def case(name, family, recs, want_lane, want_verdict="READ"):
        got = reduce(family, *recs)
        cases.append(name)
        assert got["verdict"] == want_verdict and got["lane"] == want_lane, (name, want_verdict, want_lane, got["verdict"],
                                                                              got["lane"], got.get("reasons"),
                                                                              (got.get("speed") or {}).get("reasons"),
                                                                              (got.get("heldout") or {}).get("reasons"))
        return got

    # the statistics, against tabled values (XN3's checks), and the contrast at another K
    for q, df, want in ((0.975, 10, 2.2281), (0.95, 22, 1.7171), (0.975, 38, 2.0244), (0.95, 38, 1.6860)):
        assert abs(t_ppf(q, df) - want) < 5e-5, (q, df, t_ppf(q, df))
    for q, df, want in ((0.025, 57, 38.0267), (0.975, 57, 79.7522), (0.05, 33, 20.8665)):
        assert abs(chi2_ppf(q, df) - want) < 5e-4, (q, df, chi2_ppf(q, df))
    c = contrast(1.0, 0.01, 1.0, 0.01)
    assert c["df"] == 2 * (K - 1) and abs(c["se"] - 0.01 * math.sqrt(2 / K)) < 1e-15 and c["reading"] == "NOISE"
    assert contrast(1.0, 0.01, 1.0, 0.01, k=12)["df"] == 22
    cases.append("t and chi-square quantiles; contrast at K = 20")
    # the orders
    for s in range(4):
        assert order(s)[0][0] == ("G1" if s % 2 == 0 else "G4") and sorted(order(s)) == sorted(
            [("G1", "a"), ("G1", "b"), ("G4", "a"), ("G4", "b")])
    for arm in SPEED_ARMS:
        for draw in ("a", "b"):
            assert sorted(next(i for i, x in enumerate(order(s)) if x == (arm, draw)) for s in range(4)) == [0, 1, 2, 3]
    assert order(0) == [("G1", "a"), ("G4", "a"), ("G4", "b"), ("G1", "b")]
    assert tags("olmoe")[:6] == ("G1-01", "G2-01", "G4-01", "G4-02", "G2-02", "G1-02") and len(tags("olmoe")) == 3 * K
    assert tags("mixtral")[:4] == ("G1-01", "G4-01", "G4-02", "G1-02") and len(tags("mixtral")) == 2 * K
    cases.append("the presentation order and the round order")
    for fam in FAMILIES:
        w, s, st, a = _fake(fam)
        v = case(f"{fam}: a clean run with a 17 % gain reads LICENSED", fam, (w, s, st, a), "LICENSED")
        assert v["heldout"]["k"] == K and v["speed"]["reading"] == "LICENSED" and v["speed"]["route"]["as_modelled"]
        # VOID terms on the whole run
        case(f"{fam}: no warm-up", fam, (None, s, st, a), "VOID", "VOID")
        for k, bad in (("torch", "2.9.0"), ("gnf4_commit", "b" * 40), ("model_revision", "c" * 40)):
            w, s, st, a = _fake(fam)
            for r in [w, s] + [x for x in a.values() if x]:
                r["versions"] = dict(r["versions"], **{k: bad})
            case(f"{fam}: off-pin {k}", fam, (w, s, st, a), "VOID", "VOID")
        w, s, st, a = _fake(fam)
        a["G1-03"]["versions"] = dict(a["G1-03"]["versions"], transformers="5.27.1")
        case(f"{fam}: mixed stacks", fam, (w, s, st, a), "VOID", "VOID")
        w, s, st, a = _fake(fam)
        s["model_class"] = "Qwen3MoeForCausalLM"
        case(f"{fam}: another class", fam, (w, s, st, a), "VOID", "VOID")
        w, s, st, a = _fake(fam)
        w["n_fast"] = FAMILIES[fam]["n"] - 1
        case(f"{fam}: one layer unpatched", fam, (w, s, st, a), "VOID", "VOID")
        w, s, st, a = _fake(fam)
        w["error"] = {"moe_group": 4, "type": "LayerMajorDriftError", "message": "split drifted"}
        case(f"{fam}: the split guard refused", fam, (w, s, st, a), "SPLIT_INEXACT", "SPLIT_INEXACT")
        w, s, st, a = _fake(fam)
        w["error"] = {"moe_group": 4, "type": "OutOfMemoryError", "message": "oom"}
        case(f"{fam}: the g = 4 warm-up ran out of memory", fam, (w, s, st, a), "REFUSED_MEMORY", "REFUSED_MEMORY")
        w, s, st, a = _fake(fam)
        w["error"] = {"moe_group": 1, "type": "LayerMajorDriftError", "message": "preamble"}
        case(f"{fam}: the g = 1 warm-up raised", fam, (w, s, st, a), "VOID", "VOID")
        w, s, st, a = _fake(fam)
        w["calls"][2]["guard"] = None
        case(f"{fam}: the g = 4 guard missing", fam, (w, s, st, a), "VOID", "VOID")
        # gross checks
        w, s, st, a = _fake(fam, guard_rel=0.011)
        case(f"{fam}: G1 fails", fam, (w, s, st, a), "NUMERICS_FALSIFIED")
        w, s, st, a = _fake(fam)
        s["steps"][0]["presentations"][1]["grads_vs_ref"]["cosine"] = 0.85
        case(f"{fam}: a speed G4 cosine 0.85", fam, (w, s, st, a), "NUMERICS_FALSIFIED")
        w, s, st, a = _fake(fam)
        a["G4-07"]["steps"][0]["grads_vs_ref"]["cosine"] = 0.85
        v = case(f"{fam}: a held-out G4 cosine 0.85", fam, (w, s, st, a), "NUMERICS_FALSIFIED")
        assert v["heldout"]["reading"]["4"] == "GROSS_FAIL"
        # speed
        w1 = 1.02 if fam == "olmoe" else 3.18
        w, s, st, a = _fake(fam, walls=(w1, w1 / 1.04))
        case(f"{fam}: S 1.04 is NO_GAIN", fam, (w, s, st, a), "NO_GAIN")
        if fam == "mixtral":
            w, s, st, a = _fake(fam, walls=(3.18, 3.18 - 0.5))
            v = case("mixtral: S 1.19 but 0.5 s under the 0.686 s bar is SHORT", fam, (w, s, st, a), "SHORT")
            assert v["speed"]["vs_band"] == "below"
        w, s, st, a = _fake(fam)
        for stp in s["steps"]:
            for p in stp["presentations"]:
                if (p["arm"], p["draw"]) == ("G1", "b"):
                    p["wall_s"] *= 1.03
        case(f"{fam}: a G1 self-pair of 1.03 is UNTESTED", fam, (w, s, st, a), "UNTESTED")
        w, s, st, a = _fake(fam)
        for stp in s["steps"]:
            for p in stp["presentations"]:
                p["kernel"] = _kernel("mixtral" if fam == "olmoe" else "olmoe")
        v = case(f"{fam}: the other route is UNTESTED", fam, (w, s, st, a), "UNTESTED")
        assert not v["speed"]["route"]["as_modelled"]
        w, s, st, a = _fake(fam)
        assert s["steps"][9]["presentations"][0]["arm"] == "G4"
        s["steps"][9]["presentations"][0]["peak_alloc"] = MEM_BAR + 1
        case(f"{fam}: a G4 peak over 24 GiB", fam, (w, s, st, a), "REFUSED_MEMORY")
        w, s, st, a = _fake(fam)
        s["error"] = {"type": "OutOfMemoryError", "arm": "G4", "draw": "a", "step": 5}
        case(f"{fam}: a G4 speed presentation OOM", fam, (w, s, st, a), "REFUSED_MEMORY")
        w, s, st, a = _fake(fam)
        s["error"] = {"type": "RuntimeError", "arm": "G1", "draw": "b", "step": 5}
        case(f"{fam}: a speed raise is VOID", fam, (w, s, st, a), "VOID")
        for mut, name in ((lambda s_: s_["steps"].pop(), "33 steps"),
                          (lambda s_: s_["steps"][4]["presentations"].reverse(), "the order reversed"),
                          (lambda s_: s_["steps"][0]["presentations"][0].update(stagings=2), "a cold staging miscounted"),
                          (lambda s_: s_["steps"][7]["presentations"][3].update(stagings=99), "a steady staging miscounted"),
                          (lambda s_: s_["steps"][3]["presentations"][1].update(xmb={"dispatches": 1, "micro_batches": 4}),
                           "engagement"),
                          (lambda s_: s_["steps"][0]["presentations"][3].update(losses_hex=["0x1.9p+0"] * 4),
                           "step-0 losses not byte-equal"),
                          (lambda s_: s_["steps"][0]["presentations"][2].pop("grads_vs_ref"), "no step-0 comparison"),
                          (lambda s_: s_.update(adapter_sha_at_start="x"), "speed not from the snapshot"),
                          (lambda s_: s_.update(mem_at_start=1000 + MEM_START_TOL + 1), "speed start memory off")):
            w, s, st, a = _fake(fam)
            mut(s)
            case(f"{fam}: speed VOID: {name}", fam, (w, s, st, a), "VOID")
        w, s, st, a = _fake(fam)
        case(f"{fam}: the speed record missing", fam, (w, None, st, a), "VOID")
        # rule 7: missing, non-finite or malformed evidence never passes
        nan, inf = float("nan"), float("inf")
        for mut, name in ((lambda s_: [p.pop("losses_hex") for p in s_["steps"][0]["presentations"]], "no step-0 losses"),
                          (lambda s_: s_["steps"][0]["presentations"][2].update(grads_vs_ref={"cosine": nan}),
                           "a NaN G4 cosine second in the list"),
                          (lambda s_: s_["steps"][6]["presentations"][1].update(wall_s=inf), "an inf wall"),
                          (lambda s_: s_["steps"][6]["presentations"][1].pop("peak_alloc"), "no peak"),
                          (lambda s_: s_["steps"].__setitem__(5, None), "a step that is not a record"),
                          (lambda s_: s_["steps"][5]["presentations"].__setitem__(0, "x"), "a presentation not a record")):
            w, s, st, a = _fake(fam)
            mut(s)
            case(f"{fam}: speed VOID: {name}", fam, (w, s, st, a), "VOID")
        for mut, name in ((lambda a_: a_["G1-06"].update(heldout=True), "a held-out loss of True"),
                          (lambda a_: a_["G4-06"]["steps"][3].pop("wall_s"), "a step without a wall"),
                          (lambda a_: a_["G4-03"]["steps"][0].update(grads_vs_ref={"cosine": nan}), "a NaN cosine"),
                          (lambda a_: a_["G1-02"]["steps"][4].update(step=None), "a step numbered None"),
                          (lambda a_: a_["G4-02"].pop("step0_hex"), "no step-0 losses")):
            w, s, st, a = _fake(fam)
            mut(a)
            v = case(f"{fam}: held-out VOID: {name}", fam, (w, s, st, a), "LICENSED_SPEED_ONLY")
            assert v["heldout"]["reading"]["4"] == "VOID", name
        w, s, st, a = _fake(fam)
        w["calls"][2]["guard"]["max_rel_diff"] = "0.001"
        case(f"{fam}: a guard reading that is not a number", fam, (w, s, st, a), "VOID", "VOID")
        w, s, st, a = _fake(fam)
        s["cublas_workspace_config"] = ":4096:8"
        case(f"{fam}: CUBLAS_WORKSPACE_CONFIG set", fam, (w, s, st, a), "VOID", "VOID")
        w, s, st, a = _fake(fam)
        for r in [w, s] + [x for x in a.values() if x]:
            r["versions"] = dict(r["versions"], gpu="NVIDIA RTX PRO 6000")
        case(f"{fam}: another card at cc 12.0", fam, (w, s, st, a), "VOID", "VOID")
        w, s, st, a = _fake(fam)
        w["calls"] = "not a list"
        case(f"{fam}: a record the gates did not foresee reads VOID", fam, (w, s, st, a), "VOID", "VOID")
        # held-out readings
        gs = FAMILIES[fam]["groups"]
        hd = {g: [1.03 + (0.05 if g == 4 else 0.0) + 0.004 * ((i % 4) - 1.5) for i in range(K)] for g in gs}
        w, s, st, a = _fake(fam, heldout=hd)
        v = case(f"{fam}: g = 4 0.05 above is HELDOUT_BEYOND", fam, (w, s, st, a), "HELDOUT_BEYOND")
        assert v["heldout"]["reading"]["4"] == "BEYOND_BAR"
        hd = {g: [1.03 + (0.02 if g == 4 else 0.0) + 0.004 * ((i % 4) - 1.5) for i in range(K)] for g in gs}
        w, s, st, a = _fake(fam, heldout=hd)
        case(f"{fam}: g = 4 0.02 above, tight: SHIFT_UNSIZED", fam, (w, s, st, a), "LICENSED_SPEED_ONLY")
        hd = {g: [1.03 + 0.06 * ((i % 4) - 1.5) / 1.5 for i in range(K)] for g in gs}
        w, s, st, a = _fake(fam, heldout=hd)
        case(f"{fam}: wide draws: UNRESOLVED", fam, (w, s, st, a), "LICENSED_SPEED_ONLY")
        hd = {g: [1.03 + (0.012 if g == 4 else 0.0) + 0.004 * ((i % 4) - 1.5) for i in range(K)] for g in gs}
        w, s, st, a = _fake(fam, heldout=hd)
        v = case(f"{fam}: g = 4 0.012 above, tight: WITHIN_BAR_SHIFT", fam, (w, s, st, a), "LICENSED")
        assert v["heldout"]["reading"]["4"] == "WITHIN_BAR_SHIFT"
        # the deadline rule
        w, s, st, a = _fake(fam, rounds=14)
        v = case(f"{fam}: a deadline stop after 14 rounds reads at 14", fam, (w, s, st, a), "LICENSED")
        assert v["heldout"]["k"] == 14 and v["heldout"]["contrasts"]["4"]["df"] == 26
        w, s, st, a = _fake(fam, rounds=11)
        v = case(f"{fam}: a deadline stop after 11 rounds is UNREAD", fam, (w, s, st, a), "LICENSED_SPEED_ONLY")
        assert v["heldout"]["reading"]["4"] == "UNREAD_DEADLINE"
        w, s, st, a = _fake(fam, rounds=14)
        v = case(f"{fam}: 14 rounds with no stop record is VOID", fam, (w, s, None, a), "LICENSED_SPEED_ONLY")
        assert v["heldout"]["reading"]["4"] == "VOID"
        w, s, st, a = _fake(fam, rounds=14)
        st["reason"] = "error"
        v = case(f"{fam}: 14 rounds stopped for another reason is VOID", fam, (w, s, st, a), "LICENSED_SPEED_ONLY")
        assert v["heldout"]["reading"]["4"] == "VOID"
        w, s, st, a = _fake(fam, rounds=14, k_stop=15)
        case(f"{fam}: a stop record that miscounts the rounds is VOID", fam, (w, s, st, a), "LICENSED_SPEED_ONLY")
        w, s, st, a = _fake(fam)
        a["G1-09"] = None
        v = case(f"{fam}: a gap in round 9 is VOID", fam, (w, s, st, a), "LICENSED_SPEED_ONLY")
        assert v["heldout"]["reading"]["4"] == "VOID"
        w, s, st, a = _fake(fam)
        a[tags(fam)[-1]]["oom"] = "step 3: CUDA out of memory"
        v = case(f"{fam}: a held-out G1 OOM is VOID", fam, (w, s, st, a), "LICENSED_SPEED_ONLY")
        w, s, st, a = _fake(fam)
        a["G4-05"]["oom"] = "step 3: CUDA out of memory"
        case(f"{fam}: a held-out G4 OOM", fam, (w, s, st, a), "REFUSED_MEMORY")
        w, s, st, a = _fake(fam)
        a["G4-05"]["error"] = {"type": "RuntimeError", "message": "x", "step": 3}
        case(f"{fam}: a held-out raise is VOID", fam, (w, s, st, a), "LICENSED_SPEED_ONLY")
        for mut, name in ((lambda a_: a_["G1-04"]["steps"].pop(), "33 steps"),
                          (lambda a_: a_["G4-06"]["steps"][0].update(stagings=3), "stagings"),
                          (lambda a_: a_["G1-08"]["steps"][3].update(xmb=expected_xmb(4, FAMILIES[fam]["n"])), "a G1 that grouped"),
                          (lambda a_: a_["G4-02"]["steps"][0].pop("grads_vs_ref"), "no comparison"),
                          (lambda a_: a_["G1-12"].update(heldout=float("nan")), "a NaN held-out loss"),
                          (lambda a_: a_["G4-10"].update(adapter_sha_at_start="x"), "not from the snapshot"),
                          (lambda a_: a_.update({"G1-11": {"_unreadable": "ValueError"}}), "unreadable")):
            w, s, st, a = _fake(fam)
            mut(a)
            v = case(f"{fam}: held-out VOID: {name}", fam, (w, s, st, a), "LICENSED_SPEED_ONLY")
            assert v["heldout"]["reading"]["4"] == "VOID", name
    # OLMoE's g = 2 rides along: its own contrast, and g = 2 against g = 4
    hd = {1: [1.03 + 0.004 * ((i % 4) - 1.5) for i in range(K)], 2: [1.08 + 0.004 * ((i % 4) - 1.5) for i in range(K)],
          4: [1.031 + 0.004 * ((i % 4) - 1.5) for i in range(K)]}
    w, s, st, a = _fake("olmoe", heldout=hd)
    v = case("olmoe: g = 2 0.05 above does not move g = 4's verdict", "olmoe", (w, s, st, a), "LICENSED")
    assert v["heldout"]["reading"]["2"] == "BEYOND_BAR" and v["heldout"]["g4_vs_g2"]["reading"] == "DIFFER"
    assert "g4_vs_g2" not in reduce("mixtral", *_fake("mixtral"))["heldout"]
    print(f"xmf_reduce self-test OK ({len(cases)} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--family", choices=sorted(FAMILIES))
    p.add_argument("--dir")
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if not (a.family and a.dir and a.out):
        p.error("--family, --dir and --out are required")
    recs = _load(a.dir, a.family)
    v = reduce(a.family, *copy.deepcopy(recs))
    with open(a.out, "w") as f:
        json.dump(v, f, indent=1, sort_keys=True, default=str)
    sp, ho = v.get("speed") or {}, v.get("heldout") or {}
    print("XMF_VERDICT " + json.dumps({"family": a.family, "verdict": v["verdict"], "lane": v["lane"],
                                       "speed": {k: sp.get(k) for k in ("reading", "S_4", "delta_s", "self_pairs")},
                                       "heldout": {"k": ho.get("k"), "reading": ho.get("reading")},
                                       "reasons": (v.get("reasons") or [])[:6] + (sp.get("reasons") or [])[:4]
                                       + (ho.get("reasons") or [])[:4]}, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
