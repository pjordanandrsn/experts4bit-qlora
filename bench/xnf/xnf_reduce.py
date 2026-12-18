#!/usr/bin/env python3
"""xnf_reduce.py -- lane XNF's reducer (bench/xnf/XNF-PREREG.md, "The rule"). Reads what ``xnf_box.py`` wrote in ``--dir``:
the fp32-router process's ``warmup_fp32.json``, ``arm_F<g>-<round>.json`` and ``router_fp32.json``, and the bf16 control
process's ``warmup_bf16.json``, ``arm_B<g>-<round>.json`` and ``router_bf16.json``. Writes ``verdict.json``: VOID, or READ with
the held-out contrasts of ``moe_group`` 2 and 4 against 1 under the fp32 router, the bf16 control's contrast of 4 against 1,
the router-by-group interaction at ``g = 4``, and the REPORTING readings. No speed term decides anything here.

    python xnf_reduce.py --dir DIR --out verdict.json
    python xnf_reduce.py --self-test

Named substitution: lane XN3's reducer (``bench/xn3/xn3_reduce.py`` on ``registration/xn3`` at ``a1e2d486``). Its statistics
(``_betacf`` to ``sd_interval``) and ``_spearman`` are its bytes, unchanged (``tests/test_xnf_kit.py`` pins each function's
source); its record checks are re-typed here for two processes and the router switch's evidence, as XNF-PREREG.md says.
"""
import argparse
import copy
import functools
import json
import math
import os
import statistics
import sys

K = 12                                      # draws per moe_group under the fp32 router (XN3's K)
GROUPS = (1, 2, 4)
K_C = 12                                    # the bf16 control's planned draws per moe_group
C_GROUPS = (1, 4)
KC_MIN = 6                                  # fewer complete control rounds than this: the control is UNTESTED
ROUND_S = 420                               # the control starts a round only with this long left before its deadline
DEADLINE_MARGIN_S = 900                     # the control's deadline: the launcher's deadline less this
N_LAYERS = 48                               # Qwen3-30B-A3B: patched modules, offload handles, reentrant-checkpoint layers
ACCUM, MB_ROWS, HELD_ROWS = 4, 2, 16
STAGE0, STEADY = 96, 95                     # stagings: step 0 cold, every later step (P140's, XMB's)
WARM, TIMED = 2, 32
MEM_START_TOL = 16 * 2 ** 20
BAR = 0.02                                  # XMB's N3 bar, borrowed through XN3: the number and its units (held-out loss, nats)
ALPHA = 0.05                                # each one-sided test; the two-sided SHIFT interval is 95 %
G1_BAR = 1e-2                               # XMB's gross checks, borrowed unchanged
G2_BAR = 0.9
BF16_EXACT_MAX = 0.01                       # FRL's bar: under fp32, under 1 % of a layer's logits exactly bf16 values
TF32_OFF = {"allow_tf32": False, "float32_matmul_precision": "highest"}
PINS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2",
        "gnf4_commit": "30adb1bfa76f95f9ce4a4c29734b8f36de907eca", "model_revision": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"}
#: REPORTING only: the step-0 / warm-up g = 1 losses other boxes read on this configuration, to say whether this box's repeat.
XN3_BF16_STEP0_HEX = ["0x1.937a120000000p+0", "0x1.a2ae2a0000000p+0", "0x1.dccdda0000000p+0", "0x1.04d90a0000000p+1"]
XFR_FP32_STEP0_HEX = ["0x1.90ac480000000p+0", "0x1.a0e3ee0000000p+0", "0x1.e202b40000000p+0", "0x1.0503080000000p+1"]


def round_order(r, groups=GROUPS):
    """The arms of round ``r`` (1-based): odd rounds in ``groups``' order, even rounds reversed."""
    return tuple(groups) if r % 2 else tuple(reversed(groups))


def tags(k=K):
    """The fp32 process's arms in run order: ``F<g>-<round>``, rounds 01 to ``k``, g = 1, 2, 4 (even rounds 4, 2, 1)."""
    return tuple(f"F{g}-{r:02d}" for r in range(1, k + 1) for g in round_order(r))


def control_tags(k=K_C):
    """The bf16 control's arms in run order: ``B<g>-<round>``, g = 1, 4 (even rounds 4, 1)."""
    return tuple(f"B{g}-{r:02d}" for r in range(1, k + 1) for g in round_order(r, C_GROUPS))


def group_of(tag):
    return int(tag[1])


def round_of(tag):
    return int(tag[3:])


RECIPE = {"seq": 2048, "mb_rows": 2, "accum": 4, "warm": 2, "timed": 32, "seed": 3407, "lr": 2e-4, "r": 16, "alpha": 16,
          "held_rows": 16, "k": K, "tags": list(tags()), "k_control": K_C, "control_tags": list(control_tags())}


def expected_xmb(g):
    """Per step: the forward and the reentrant checkpoint's one recompute, every layer, ceil(ACCUM / g) groups each."""
    if g == 1:
        return {"dispatches": 0, "micro_batches": 0}
    return {"dispatches": 2 * N_LAYERS * -(-ACCUM // g), "micro_batches": 2 * N_LAYERS * ACCUM}


def expected_router_calls(g):
    """Per layer and arm under the fp32 router: every step's ceil(ACCUM / g) dispatches, each run once in the forward and once
    in the checkpoint's recompute, then the held-out loss's HELD_ROWS / MB_ROWS forwards."""
    return 2 * (WARM + TIMED) * -(-ACCUM // g) + HELD_ROWS // MB_ROWS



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




def welch_df(parts):
    """Welch-Satterthwaite degrees of freedom for a sum of independent ``sd^2 / k`` terms, ``parts`` = [(sd, k)]."""
    v = [(sd * sd) / k for sd, k in parts]
    den = sum(x * x / (k - 1) for x, (_, k) in zip(v, parts))
    return (sum(v) ** 2) / den if den > 0 else float(sum(k - 1 for _, k in parts))


def interaction(m, s, kf, kb, alpha=ALPHA):
    """The router-by-group interaction at g = 4: ``I = (mean_B4 - mean_B1) - (mean_F4 - mean_F1)``, how much the fp32
    router shrinks grouping's held-out gap. ``m`` and ``s`` map "F1", "F4", "B1", "B4" to an arm's mean and sd; ``kf`` and
    ``kb`` are the draws per arm of each process. ``se`` adds the four arms' ``sd^2 / k``, on ``2 (kf - 1) + 2 (kb - 1)``
    degrees of freedom (as ``contrast`` takes ``2 (k - 1)`` for two arms).

    - ``REDUCED``: the one-sided 95 % lower bound of ``I`` is above 0: ``I - t_{1-alpha, df} se > 0``.
    - ``INCREASED``: the one-sided 95 % upper bound is below 0: ``I + t_{1-alpha, df} se < 0``.
    - ``NOT_SHOWN``: neither.
    """
    parts = [(s["F1"], kf), (s["F4"], kf), (s["B1"], kb), (s["B4"], kb)]
    se = math.sqrt(sum(sd * sd / k for sd, k in parts))
    df = 2 * (kf - 1) + 2 * (kb - 1)
    i = (m["B4"] - m["B1"]) - (m["F4"] - m["F1"])
    t1 = t_ppf(1.0 - alpha, df)
    reading = "REDUCED" if i - t1 * se > 0 else ("INCREASED" if i + t1 * se < 0 else "NOT_SHOWN")
    gb = m["B4"] - m["B1"]
    return {"I": i, "se": se, "df": df, "t1": t1, "ci90": [i - t1 * se, i + t1 * se], "reading": reading,
            "gap_bf16": gb, "gap_fp32": m["F4"] - m["F1"], "ratio_fp32_over_bf16": (m["F4"] - m["F1"]) / gb if gb else None}


def welch(mean_a, sd_a, k_a, mean_b, sd_b, k_b, conf=0.95):
    """REPORTING: ``mean_b - mean_a`` with Welch's two-sided interval."""
    se = math.sqrt(sd_a * sd_a / k_a + sd_b * sd_b / k_b)
    df = welch_df([(sd_a, k_a), (sd_b, k_b)])
    t = t_ppf(1.0 - (1.0 - conf) / 2.0, df)
    d = mean_b - mean_a
    return {"diff": d, "se": se, "df": df, "ci95": [d - t * se, d + t * se], "shift": abs(d) > t * se}


# ------------------------------------------------------------------------------------------------------------ records --

def _load(d):
    def read(name):
        p = os.path.join(d, name)
        if not os.path.exists(p):
            return None
        try:
            with open(p) as f:
                return json.load(f)
        except (OSError, ValueError) as e:
            return {"_unreadable": f"{type(e).__name__}: {e}"}
    return {"warmup": {v: read(f"warmup_{v}.json") for v in ("fp32", "bf16")},
            "router": {v: read(f"router_{v}.json") for v in ("fp32", "bf16")},
            "arms": {t: read(f"arm_{t}.json") for t in tags() + control_tags()}}


def _stack(rec):
    v = rec.get("versions") or {}
    return {k: v.get(k) for k in ("torch", "transformers", "bitsandbytes", "gnf4", "gnf4_commit", "e4b", "e4b_commit",
                                  "model_revision", "gpu", "cc")}


def _ok(r):
    return r is not None and "_unreadable" not in r


def _common_checks(name, r, reasons, variant):
    if r.get("recipe") != RECIPE:
        reasons.append(f"{name}: recipe is not the registered one")
    if r.get("router") != variant:
        reasons.append(f"{name}: router {r.get('router')!r}, not {variant!r}")
    if r.get("n_fast") != N_LAYERS:
        reasons.append(f"{name}: enable_fast_train patched {r.get('n_fast')}, not {N_LAYERS}")
    if r.get("n_offloaded") != N_LAYERS:
        reasons.append(f"{name}: {r.get('n_offloaded')} offload handles, not {N_LAYERS}")
    ck = r.get("ckpt") or {}
    if ck.get("layers") != N_LAYERS or ck.get("mode") != "reentrant":
        reasons.append(f"{name}: e4b's checkpoint on {ck.get('layers')} layer(s), mode {ck.get('mode')!r}, not "
                       f"{N_LAYERS} reentrant")


def _stack_checks(stacks, reasons, what):
    if len({json.dumps(s, sort_keys=True) for s in stacks.values()}) != 1:
        reasons.append(f"mixed stacks across the {what} records")
    s0 = next(iter(stacks.values()))
    for k, want in PINS.items():
        if s0.get(k) != want:
            reasons.append(f"off-pin: {k} is {s0.get(k)!r}, registered {want!r}")
    if s0.get("cc") != [12, 0]:
        reasons.append(f"compute capability {s0.get('cc')!r}, registered [12, 0]")


def _warmup_checks(name, warm, reasons):
    err = warm.get("error")
    if err is not None:
        reasons.append(f"{name}: the warm-up's g={err.get('moe_group')} call raised {err.get('type')}: "
                       f"{str(err.get('message', ''))[:200]}")
        return
    calls = [c.get("moe_group") for c in warm.get("calls", [])]
    if calls != [1, 2, 4]:
        reasons.append(f"{name}: the warm-up's calls are {calls}, not [1, 2, 4]")
    guards = {c.get("moe_group"): c.get("guard") for c in warm.get("calls", [])}
    for g in (2, 4):
        if not isinstance(guards.get(g), dict) or "max_rel_diff" not in guards[g]:
            reasons.append(f"{name}: the warm-up's g={g} guard reading is missing")


def _router_checks(variant, rr, reasons):
    """The switch took (fp32) or did not (bf16): FRL's evidence, at the end of the process."""
    if not _ok(rr):
        reasons.append(f"router_{variant}.json is missing or unreadable")
        return
    rc = rr.get("receipt") or {}
    for when in ("tf32_at_start", "tf32_at_receipt"):
        if rc.get(when) != TF32_OFF:
            reasons.append(f"router_{variant}: {when} is {rc.get(when)!r}, not TF32 off at precision 'highest'")
    if rc.get("router") != variant or rc.get("probe_dtype") != "torch.bfloat16":
        reasons.append(f"router_{variant}: the switch recorded router {rc.get('router')!r}, probe dtype "
                       f"{rc.get('probe_dtype')!r}")
    ev = rc.get("evidence") or []
    if [e.get("layer") for e in ev] != list(range(N_LAYERS)):
        reasons.append(f"router_{variant}: evidence for {len(ev)} layer(s), not {N_LAYERS}")
        return
    if variant == "bf16":
        bad = [e["layer"] for e in ev if e.get("rebound") is not False]
        if bad:
            reasons.append(f"router_bf16: layers {bad[:5]} rebound")
        return
    bad = [e["layer"] for e in ev if not (
        e.get("rebound") is True and isinstance(e.get("calls"), int) and e["calls"] > 0
        and e.get("logits_dtypes") == ["torch.float32"] and e.get("weights_dtypes") == ["torch.bfloat16"]
        and e.get("copy_weight_dtype") == "torch.float32" and e.get("copy_weight_requires_grad") is False
        and e.get("weight_bits_equal") is True and e.get("copy_class") == e.get("router_class")
        and isinstance(e.get("logits"), int) and e["logits"] > 0 and isinstance(e.get("bf16_exact"), int)
        and e["bf16_exact"] < BF16_EXACT_MAX * e["logits"])]
    if bad:
        reasons.append(f"router_fp32: the switch's evidence fails at layers {bad[:5]}")


def _arm_checks(t, a, warm, reasons, variant):
    g = group_of(t)
    if a.get("adapter_sha_at_start") != a.get("adapter_sha_snapshot") or a.get("adapter_sha_snapshot") != warm.get(
            "adapter_sha_snapshot"):
        reasons.append(f"{t} did not start from the snapshot")
    mb = warm.get("mem_baseline")
    ms = a.get("mem_at_start")
    if not isinstance(mb, (int, float)) or not isinstance(ms, (int, float)) or abs(ms - mb) > MEM_START_TOL:
        reasons.append(f"{t}: arm-start memory {a.get('mem_at_start')} is more than 16 MiB off the baseline {mb}")
    if a.get("moe_group") != g:
        reasons.append(f"{t}: moe_group {a.get('moe_group')}, not {g}")
    calls = a.get("router_calls")
    want = [expected_router_calls(g)] * N_LAYERS if variant == "fp32" else [None] * N_LAYERS
    if calls != want:
        reasons.append(f"{t}: the routers' calls this arm {sorted({str(c) for c in calls or []})}, not "
                       f"{want[0]} at each of {N_LAYERS} layers")
    steps = a.get("steps") or []
    if len(steps) != WARM + TIMED:
        reasons.append(f"{t}: {len(steps)} steps, not {WARM + TIMED}")
        return
    if steps[0].get("stagings") != STAGE0 or any(s.get("stagings") != STEADY for s in steps[1:]):
        reasons.append(f"{t}: stagings {steps[0].get('stagings')} then {sorted({s.get('stagings') for s in steps[1:]})}, "
                       f"not {STAGE0} then {STEADY}")
    want = expected_xmb(g)
    bad = [s["step"] for s in steps if (s.get("xmb") or {}) != want]
    if bad:
        reasons.append(f"{t}: steps {bad[:5]} counted {steps[bad[0]].get('xmb')}, not {want} (engagement)")
    dg = [((s.get("kernel") or {}).get("FAST_TRAIN_STATS") or {}).get("det_gather") for s in steps]
    if any(not isinstance(x, int) or x != 0 for x in dg):
        reasons.append(f"{t}: deterministic-gather forwards {sorted({str(x) for x in dg})} a step, not 0")
    if (steps[0].get("grads_vs_ref") or {}).get("cosine") is None:
        reasons.append(f"{t}: no step-0 gradient comparison")
    if not isinstance(a.get("heldout"), (int, float)) or not math.isfinite(a["heldout"]):
        reasons.append(f"{t}: no finite held-out loss")


def _arm_problem(t, a):
    if a is None:
        return f"arm {t} is missing"
    if "_unreadable" in a:
        return f"arm {t} is unreadable"
    if a.get("oom"):
        return f"arm {t} hit OOM ({str(a['oom'])[:120]})"
    if a.get("error"):
        return f"arm {t} raised {str(a['error'])[:160]}"
    return None


def _gross(warm, arms, tg, g):
    """XMB's G1 and G2, borrowed: the warm-up guard's grouped losses within 1e-2 of the stock forward's, and every draw's
    step-0 gradient cosine against the process's first g = 1 draw at least 0.9."""
    guards = {c.get("moe_group"): c.get("guard") for c in warm.get("calls", [])}
    g1 = guards[g]["max_rel_diff"]
    cos = [arms[t]["steps"][0]["grads_vs_ref"]["cosine"] for t in tg if group_of(t) == g]
    return {"G1": {"max_rel_diff": g1, "held": g1 <= G1_BAR}, "G2": {"min_cosine": min(cos), "held": min(cos) >= G2_BAR}}


def _per_g(arms, tg, groups):
    h = {g: [arms[t]["heldout"] for t in tg if group_of(t) == g] for g in groups}
    return h, {g: statistics.fmean(h[g]) for g in groups}, {g: statistics.stdev(h[g]) for g in groups}


ANSWER = {"NOISE": "VANISHES", "WITHIN_BAR_SHIFT": "STAYS", "SHIFT_UNSIZED": "STAYS", "BEYOND_BAR": "STAYS",
          "UNRESOLVED": "UNRESOLVED", "GROSS_FAIL": "GROSS_FAIL"}


def _control(recs, main_stack, reasons_main):
    """The bf16 control, read at its leading complete rounds. A round is complete when both its arms exist without OOM or
    error; ``n`` is the number of leading complete rounds. Every control arm that exists without OOM or error is checked,
    and any failure, like any failure of the process's warm-up, receipt or stack, makes the control UNTESTED. Returns
    (status dict, arms read)."""
    warm, rr, arms = recs["warmup"]["bf16"], recs["router"]["bf16"], recs["arms"]
    out = {"status": "UNTESTED", "reasons": [], "rounds": 0}
    if reasons_main:
        out["reasons"].append("the fp32 process is VOID")
        return out, ()
    if not _ok(warm):
        out["reasons"].append("warmup_bf16.json is missing or unreadable")
        return out, ()
    rs = []
    _common_checks("warmup_bf16", warm, rs, "bf16")
    _warmup_checks("warmup_bf16", warm, rs)
    _router_checks("bf16", rr, rs)
    present = [t for t in control_tags() if not _arm_problem(t, arms.get(t))]
    for t in present:
        _common_checks(t, arms[t], rs, "bf16")
        _arm_checks(t, arms[t], warm, rs, "bf16")
    rounds = 0
    for r in range(1, K_C + 1):
        if any(_arm_problem(t, arms.get(t)) for t in control_tags() if round_of(t) == r):
            break
        rounds = r
    stacks = {"fp32": main_stack, "warmup_bf16": _stack(warm)}
    stacks.update({t: _stack(arms[t]) for t in present})
    if len({json.dumps(s, sort_keys=True) for s in stacks.values()}) != 1:
        rs.append("the control's stack differs from the fp32 process's")
    out["rounds"] = rounds
    out["stopped_by_deadline"] = rr.get("stopped_by_deadline") if _ok(rr) else None
    if rs:
        out["reasons"] = rs
        return out, ()
    if rounds < KC_MIN:
        out["reasons"].append(f"{rounds} complete control round(s), fewer than {KC_MIN}")
        return out, ()
    out["status"] = "READ"
    return out, tuple(t for t in control_tags() if round_of(t) <= rounds)


def reduce(recs):
    base = {"per_g": {}, "g4_vs_g2": None, "interaction": None, "answer": None, "attribution_4": "UNTESTED",
            "control": {"status": "UNTESTED", "reasons": ["the fp32 process is VOID"], "rounds": 0}, "reporting": {}}
    warm, arms = recs["warmup"]["fp32"], recs["arms"]
    if not _ok(warm):
        return {"verdict": "VOID", "reasons": ["the fp32 warm-up record is missing or unreadable"], **base}
    reasons = []
    main = tags()
    for t in main:
        p = _arm_problem(t, arms.get(t))
        if p:
            reasons.append(p)
    recs_main = [("warmup_fp32", warm)] + [(t, arms[t]) for t in main if _ok(arms.get(t))]
    stacks = {name: _stack(r) for name, r in recs_main}
    _stack_checks(stacks, reasons, "fp32")
    for name, r in recs_main:
        _common_checks(name, r, reasons, "fp32")
    _warmup_checks("warmup_fp32", warm, reasons)
    _router_checks("fp32", recs["router"]["fp32"], reasons)
    for t in main:
        if not _arm_problem(t, arms.get(t)):
            _arm_checks(t, arms[t], warm, reasons, "fp32")
    guards = {c.get("moe_group"): c.get("guard") for c in warm.get("calls", [])}
    base["reporting"]["guards_fp32"] = guards
    base["reporting"]["heldout_untrained_fp32"] = warm.get("heldout_untrained")
    if reasons:
        base["control"] = {"status": "UNTESTED", "reasons": ["the fp32 process is VOID"], "rounds": 0}
        base["attribution_4"] = "UNTESTED"
        return {"verdict": "VOID", "reasons": reasons, **base}

    # ---- the fp32 process: held-out losses per moe_group, the gross checks, the contrasts against g = 1
    h, mean, sd = _per_g(arms, main, GROUPS)
    base["heldout_fp32"] = {str(g): {"draws": h[g], "mean": mean[g], "sd": sd[g]} for g in GROUPS}
    base["sigma_fp32"] = sd_interval(statistics.fmean([sd[g] ** 2 for g in GROUPS]), len(GROUPS) * (K - 1))
    for g in (2, 4):
        row = {"gross": _gross(warm, arms, main, g)}
        if row["gross"]["G1"]["held"] and row["gross"]["G2"]["held"]:
            row.update(contrast(mean[1], sd[1], mean[g], sd[g]))
        else:
            row["reading"] = "GROSS_FAIL"
        base["per_g"][str(g)] = row
    if all(base["per_g"][str(g)]["reading"] != "GROSS_FAIL" for g in (2, 4)):
        c = contrast(mean[4], sd[4], mean[2], sd[2])
        base["g4_vs_g2"] = {"diff": c["gap"], "se": c["se"], "df": c["df"], "ci95": c["ci95"],
                            "reading": "DIFFER" if c["SHIFT"] else "NOT_DISTINGUISHED"}
    base["answer"] = {str(g): ANSWER[base["per_g"][str(g)]["reading"]] for g in (2, 4)}

    # ---- the bf16 control, at its complete rounds; the interaction at g = 4
    ctl, ctags = _control(recs, stacks["warmup_fp32"], reasons)
    base["control"] = ctl
    if ctl["status"] == "READ":
        n = ctl["rounds"]
        wb = recs["warmup"]["bf16"]
        base["reporting"]["guards_bf16"] = {c.get("moe_group"): c.get("guard") for c in wb.get("calls", [])}
        base["reporting"]["heldout_untrained_bf16"] = wb.get("heldout_untrained")
        hb, mb, sb = _per_g(arms, ctags, C_GROUPS)
        ctl["heldout_bf16"] = {str(g): {"draws": hb[g], "mean": mb[g], "sd": sb[g]} for g in C_GROUPS}
        ctl["sigma_bf16"] = sd_interval(statistics.fmean([sb[g] ** 2 for g in C_GROUPS]), len(C_GROUPS) * (n - 1))
        ctl["gross"] = _gross(wb, arms, ctags, 4)
        if ctl["gross"]["G1"]["held"] and ctl["gross"]["G2"]["held"]:
            ctl.update(contrast(mb[1], sb[1], mb[4], sb[4], k=n))
        else:
            ctl["reading"] = "GROSS_FAIL"
        if ctl["reading"] != "GROSS_FAIL" and base["per_g"]["4"]["reading"] != "GROSS_FAIL":
            base["interaction"] = interaction({"F1": mean[1], "F4": mean[4], "B1": mb[1], "B4": mb[4]},
                                              {"F1": sd[1], "F4": sd[4], "B1": sb[1], "B4": sb[4]}, K, n)
        base["reporting"]["fp32_g1_vs_bf16_g1"] = welch(mb[1], sb[1], n, mean[1], sd[1], K)
        base["reporting"].update(_reporting_control(arms, ctags, hb))
    a4 = base["answer"]["4"]
    if a4 == "GROSS_FAIL" or base["interaction"] is None:
        base["attribution_4"] = "UNTESTED"
    elif a4 == "VANISHES" and ctl.get("SHIFT") and base["interaction"]["reading"] == "REDUCED":
        base["attribution_4"] = "THE_ROUTER"
    else:
        base["attribution_4"] = "NOT_SHOWN"
    base["reporting"].update(_reporting(arms, main, h, warm))
    return {"verdict": "READ", "reasons": [], **base}


def _speed(arms, tg, groups):
    med = {t: statistics.median([s["wall_s"] for s in arms[t]["steps"][WARM:]]) for t in tg}
    by_g = {g: [med[t] for t in tg if group_of(t) == g] for g in groups}
    return {"median_of_medians_s": {str(g): statistics.median(by_g[g]) for g in groups},
            "S": {str(g): statistics.median(by_g[1]) / statistics.median(by_g[g]) for g in groups if g != 1}}


def _bytes(arms, tg, groups):
    first = {}
    for g in groups:
        runs = [[json.dumps(s.get("losses_hex")) for s in arms[t]["steps"]] for t in tg if group_of(t) == g]
        first[str(g)] = next((i for i in range(WARM + TIMED) if len({r[i] for r in runs}) > 1), None)
    return {"step0_same_bytes": {str(g): len({json.dumps(arms[t].get("step0_hex")) for t in tg if group_of(t) == g}) == 1
                                 for g in groups},
            "first_step_same_g_draws_differ": first}


def _reporting(arms, main, h, warm):
    rp = {"speed_fp32": _speed(arms, main, GROUPS), **{k + "_fp32": v for k, v in _bytes(arms, main, GROUPS).items()}}
    rp["step0_grads_vs_ref_fp32"] = {t: arms[t]["steps"][0]["grads_vs_ref"] for t in main}
    rp["train_loss_last_step_fp32"] = {str(g): [arms[t]["steps"][-1]["loss"] for t in main if group_of(t) == g]
                                       for g in GROUPS}
    rp["sd_ratio_max_min_fp32"] = max(statistics.stdev(h[g]) for g in GROUPS) / max(
        min(statistics.stdev(h[g]) for g in GROUPS), 1e-300)
    rp["round_trend_fp32"] = {str(g): _spearman(list(range(1, len(h[g]) + 1)), h[g]) for g in GROUPS}
    rp["drift_fp32"] = any(x is not None and abs(x) >= 0.6 for x in rp["round_trend_fp32"].values())
    g1 = next((c for c in warm.get("calls", []) if c.get("moe_group") == 1), {})
    rp["fp32_g1_repeats_xfr_step0"] = [float(x).hex() for x in g1.get("losses", [])] == XFR_FP32_STEP0_HEX
    return rp


def _reporting_control(arms, ctags, hb):
    rp = {"speed_bf16": _speed(arms, ctags, C_GROUPS), **{k + "_bf16": v for k, v in _bytes(arms, ctags, C_GROUPS).items()}}
    rp["step0_grads_vs_ref_bf16"] = {t: arms[t]["steps"][0]["grads_vs_ref"] for t in ctags}
    rp["round_trend_bf16"] = {str(g): _spearman(list(range(1, len(hb[g]) + 1)), hb[g]) for g in C_GROUPS}
    rp["drift_bf16"] = any(x is not None and abs(x) >= 0.6 for x in rp["round_trend_bf16"].values())
    rp["bf16_g1_repeats_xn3_step0"] = arms[ctags[0]].get("step0_hex") == XN3_BF16_STEP0_HEX
    return rp



def _spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for m in range(i, j + 1):
                r[order[m]] = (i + j) / 2.0 + 1.0
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None




# ------------------------------------------------------------------------------------------------------- self-test --

def _evidence(variant, calls=10_000):
    if variant == "bf16":
        return [{"layer": la, "rebound": False} for la in range(N_LAYERS)]
    cls = "transformers.models.qwen3_moe.modeling_qwen3_moe:Qwen3MoeTopKRouter"
    return [{"layer": la, "rebound": True, "calls": calls, "logits": calls * 1000, "bf16_exact": 3,
             "logits_dtypes": ["torch.float32"], "weights_dtypes": ["torch.bfloat16"], "copy_class": cls,
             "router_class": cls, "copy_weight_dtype": "torch.float32", "copy_weight_requires_grad": False,
             "weight_bits_equal": True} for la in range(N_LAYERS)]


def _fake(heldout=None, control=None, cos=0.98, guard_rel=0.0016, guard_rel_b=0.0094, rounds=K_C):
    """A complete READ-able record set. ``heldout`` maps g to the fp32 process's K draws, ``control`` maps g in (1, 4) to the
    bf16 control's draws (``rounds`` of them run)."""
    wob = [((i % 4) - 1.5) / 1.5 for i in range(max(K, K_C))]
    heldout = heldout or {1: [1.060 + 0.01 * w for w in wob], 2: [1.061 + 0.01 * w for w in wob],
                          4: [1.059 + 0.01 * w for w in wob]}
    control = control or {1: [1.0675 + 0.01 * w for w in wob], 4: [1.0820 + 0.01 * w for w in wob]}
    versions = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "gnf4": "0.51.0",
                "gnf4_commit": PINS["gnf4_commit"], "e4b": "0.58.1", "e4b_commit": "a" * 40, "model_revision":
                PINS["model_revision"], "gpu": "NVIDIA GeForce RTX 5090", "cc": [12, 0]}
    recs = {"warmup": {}, "router": {}, "arms": {}}
    for variant, tg, hd, rel in (("fp32", tags(), heldout, guard_rel), ("bf16", control_tags()[:2 * rounds], control,
                                                                         guard_rel_b)):
        common = {"versions": versions, "recipe": copy.deepcopy(RECIPE), "n_fast": 48, "n_offloaded": 48, "router": variant,
                  "ckpt": {"layers": 48, "skipped": None, "mode": "reentrant"}}
        g1 = XFR_FP32_STEP0_HEX if variant == "fp32" else XN3_BF16_STEP0_HEX
        recs["warmup"][variant] = {**common, "calls": [
            {"moe_group": 1, "guard": None, "losses": [float.fromhex(x) for x in g1]},
            {"moe_group": 2, "guard": {"moe_group": 2, "max_rel_diff": rel}},
            {"moe_group": 4, "guard": {"moe_group": 4, "max_rel_diff": rel}}],
            "error": None, "mem_baseline": 1000, "adapter_sha_snapshot": "s", "heldout_untrained": 4.25}
        recs["router"][variant] = {"variant": variant, "rounds_run": len(tg) // (3 if variant == "fp32" else 2),
                                   "stopped_by_deadline": variant == "bf16" and rounds < K_C,
                                   "receipt": {"router": variant, "probe_dtype": "torch.bfloat16", "tf32_at_start": TF32_OFF,
                                               "tf32_at_receipt": TF32_OFF, "evidence": _evidence(variant)}}
        seen = {}
        for t in tg:
            g = group_of(t)
            i = seen.get(g, 0)
            seen[g] = i + 1
            steps = [{"step": j, "wall_s": {1: 3.2, 2: 2.7, 4: 2.3}[g] + 0.001 * (j % 3), "stagings": STAGE0 if j == 0
                      else STEADY, "peak_alloc": 8 * 2 ** 30, "xmb": expected_xmb(g), "loss": 1.7,
                      "kernel": {"LORA_PATH_STATS": {"padded": 4}, "FAST_TRAIN_STATS": {"det_gather": 0}},
                      "losses_hex": [f"0x1.{g}p+0"] * 4 if j < 1 else [f"0x1.{g}{i:02x}p+0"] * 4}
                     for j in range(WARM + TIMED)]
            first = t == tg[0]
            steps[0]["grads_vs_ref"] = {"cosine": 1.0 if first else (0.99993 if g == 1 else cos)}
            s0 = g1 if g == 1 else [f"0x1.{g}p+0"] * 4
            recs["arms"][t] = {**common, "tag": t, "moe_group": g, "steps": steps, "adapter_sha_at_start": "s",
                               "adapter_sha_snapshot": "s", "mem_at_start": 1000, "heldout": hd[g][i], "step0_hex": s0,
                               "router_calls": [expected_router_calls(g) if variant == "fp32" else None] * N_LAYERS}
    return recs


def self_test():
    cases = []

    def case(name, recs, want, a4=None, a2=None, attr=None, ctl=None):
        got = reduce(recs)
        ok = got["verdict"] == want and (a4 is None or got["answer"]["4"] == a4) and (
            a2 is None or got["answer"]["2"] == a2) and (attr is None or got["attribution_4"] == attr) and (
            ctl is None or got["control"]["status"] == ctl)
        cases.append(name)
        assert ok, (name, want, got["verdict"], got.get("answer"), got.get("attribution_4"),
                    (got.get("control") or {}).get("status"), got.get("reasons"), (got.get("control") or {}).get("reasons"))
        return got

    # the statistics against tabled values (XN3's, unchanged), and Welch-Satterthwaite
    for q, df, want in ((0.975, 10, 2.2281), (0.95, 22, 1.7171), (0.975, 22, 2.0739), (0.95, 44, 1.6802), (0.95, 10, 1.8125)):
        assert abs(t_ppf(q, df) - want) < 5e-5, (q, df, t_ppf(q, df))
    for q, df, want in ((0.025, 33, 19.0467), (0.975, 33, 50.7251), (0.025, 22, 10.9823), (0.975, 22, 36.7807)):
        assert abs(chi2_ppf(q, df) - want) < 5e-4, (q, df, chi2_ppf(q, df))
    assert abs(welch_df([(0.01, 12)] * 4) - 44.0) < 1e-9 and abs(welch_df([(0.01, 12), (0.01, 12)]) - 22.0) < 1e-9
    assert abs(welch_df([(0.02, 12), (0.01, 12)]) - (0.0005 / 12) ** 2 / ((0.0004 / 12) ** 2 / 11 + (0.0001 / 12) ** 2 / 11)) < 1e-9
    cases.append("t and chi-square quantiles, Welch's df")
    c = interaction({"F1": 1.0, "F4": 1.0, "B1": 1.0, "B4": 1.0145}, {k: 0.0133 for k in ("F1", "F4", "B1", "B4")}, 12, 12)
    assert c["reading"] == "REDUCED" and abs(c["se"] - 0.0133 * math.sqrt(4 / 12)) < 1e-15 and c["df"] == 44
    assert c["ratio_fp32_over_bf16"] == 0.0
    assert interaction({"F1": 1.0, "F4": 1.0145, "B1": 1.0, "B4": 1.0145}, {k: 0.0133 for k in ("F1", "F4", "B1", "B4")},
                       12, 12)["reading"] == "NOT_SHOWN"
    assert interaction({"F1": 1.0, "F4": 1.03, "B1": 1.0, "B4": 1.0}, {k: 0.0133 for k in ("F1", "F4", "B1", "B4")},
                       12, 12)["reading"] == "INCREASED"
    # the one-sided bound sits at t_{0.95, 44} se: just above and just below it
    se = 0.01 * math.sqrt(4 / 12)
    thr = t_ppf(0.95, 44) * se
    assert interaction({"F1": 1.0, "F4": 1.0, "B1": 1.0, "B4": 1.0 + thr * 1.001}, {k: 0.01 for k in ("F1", "F4", "B1",
                                                                                                      "B4")}, 12, 12)[
        "reading"] == "REDUCED"
    assert interaction({"F1": 1.0, "F4": 1.0, "B1": 1.0, "B4": 1.0 + thr * 0.999}, {k: 0.01 for k in ("F1", "F4", "B1",
                                                                                                      "B4")}, 12, 12)[
        "reading"] == "NOT_SHOWN"
    cases.append("the interaction's three readings")
    assert tags()[:6] == ("F1-01", "F2-01", "F4-01", "F4-02", "F2-02", "F1-02") and len(tags()) == 3 * K
    assert control_tags()[:4] == ("B1-01", "B4-01", "B4-02", "B1-02") and len(control_tags()) == 2 * K_C
    assert sorted(tags() + control_tags()) == sorted(set(tags() + control_tags()))
    assert [expected_router_calls(g) for g in GROUPS] == [280, 144, 76]
    cases.append("the run order and the router's call counts")

    # READ outcomes
    v = case("ok: fp32 equal arms, the control shifted: VANISHES at both, the router", _fake(), "READ", a4="VANISHES",
             a2="VANISHES", attr="THE_ROUTER", ctl="READ")
    assert v["control"]["reading"] in ("SHIFT_UNSIZED", "WITHIN_BAR_SHIFT") and v["interaction"]["reading"] == "REDUCED"
    assert v["reporting"]["fp32_g1_repeats_xfr_step0"] is True and v["reporting"]["bf16_g1_repeats_xn3_step0"] is True
    assert v["g4_vs_g2"]["reading"] == "NOT_DISTINGUISHED" and v["sigma_fp32"]["df"] == 33
    assert v["control"]["sigma_bf16"]["df"] == 22 and v["reporting"]["fp32_g1_vs_bf16_g1"]["shift"] is True
    wob = [0.004 * ((i % 4) - 1.5) for i in range(K)]
    hd = {1: [1.06 + w for w in wob], 2: [1.076 + w for w in wob], 4: [1.074 + w for w in wob]}
    v = case("fp32 shifted as bf16 is: STAYS, the router not shown", _fake(heldout=hd), "READ", a4="STAYS", a2="STAYS",
             attr="NOT_SHOWN")
    assert v["per_g"]["4"]["reading"] == "WITHIN_BAR_SHIFT" and v["interaction"]["reading"] == "NOT_SHOWN"
    hd = {1: [1.06 + w for w in wob], 2: [1.06 + w for w in wob], 4: [1.06 + w for w in wob]}
    ctl = {1: [1.06 + w for w in wob], 4: [1.06 + w for w in wob]}
    v = case("no shift under either router: VANISHES, not attributed", _fake(heldout=hd, control=ctl), "READ",
             a4="VANISHES", attr="NOT_SHOWN")
    assert v["control"]["reading"] == "NOISE"
    hd = {g: [1.06 + (0.01 if g > 1 else 0.0) + 0.03 * ((i % 4) - 1.5) / 1.5 for i in range(K)] for g in GROUPS}
    case("fp32 draws too wide: UNRESOLVED", _fake(heldout=hd), "READ", a4="UNRESOLVED", a2="UNRESOLVED", attr="NOT_SHOWN")
    case("fp32 G2 gross check fails", _fake(cos=0.85), "READ", a4="GROSS_FAIL", a2="GROSS_FAIL", attr="UNTESTED")
    case("fp32 G1 gross check fails", _fake(guard_rel=0.011), "READ", a4="GROSS_FAIL", attr="UNTESTED")
    v = case("the control's G1 fails: control GROSS_FAIL, no interaction", _fake(guard_rel_b=0.011), "READ",
             a4="VANISHES", attr="UNTESTED", ctl="READ")
    assert v["control"]["reading"] == "GROSS_FAIL" and v["interaction"] is None
    v = case("the control stopped at 7 rounds: read at 7", _fake(rounds=7), "READ", attr="THE_ROUTER", ctl="READ")
    assert v["control"]["rounds"] == 7 and v["control"]["df"] == 12 and v["control"]["stopped_by_deadline"] is True
    assert v["interaction"]["df"] == 22 + 12
    v = case("the control stopped at 5 rounds: UNTESTED", _fake(rounds=5), "READ", a4="VANISHES", attr="UNTESTED",
             ctl="UNTESTED")
    assert v["interaction"] is None and "fewer than 6" in v["control"]["reasons"][0]
    r = _fake()
    r["arms"]["B4-08"]["oom"] = "step 3: CUDA out of memory"
    v = case("a control OOM in round 8: read at the 7 rounds before it", r, "READ", ctl="READ")
    assert v["control"]["rounds"] == 7
    r = _fake()
    r["arms"]["B1-03"]["steps"][4]["stagings"] = 97
    case("a control arm failing a check: the control UNTESTED", r, "READ", attr="UNTESTED", ctl="UNTESTED")
    r = _fake()
    r["arms"]["B1-09"]["steps"][4]["stagings"] = 97
    case("a failed check in round 9, its partner present: UNTESTED", r, "READ", ctl="UNTESTED")
    r = _fake()
    r["arms"]["B1-09"]["steps"][4]["stagings"] = 97
    r["arms"]["B4-09"] = None
    v = case("a failed check in round 9, its partner missing: still UNTESTED", r, "READ", ctl="UNTESTED")
    assert v["control"]["rounds"] == 8
    r = _fake()
    r["arms"]["B4-09"]["error"] = {"type": "RuntimeError", "message": "x", "step": 3}
    v = case("a control error in round 9: read at the 8 rounds before it", r, "READ", ctl="READ")
    assert v["control"]["rounds"] == 8
    r = _fake()
    r["router"]["bf16"] = None
    case("no control receipt: UNTESTED", r, "READ", ctl="UNTESTED")
    r = _fake()
    r["arms"]["F1-03"]["mem_at_start"] = None
    case("a null arm-start memory: VOID, not a crash", r, "VOID")
    r = _fake()
    r["router"]["bf16"]["receipt"]["evidence"][7]["rebound"] = True
    case("a rebound router in the bf16 process: the control UNTESTED", r, "READ", ctl="UNTESTED")
    r = _fake()
    r["warmup"]["bf16"] = None
    case("no control warm-up: the control UNTESTED", r, "READ", attr="UNTESTED", ctl="UNTESTED")
    r = _fake()
    r["warmup"]["bf16"]["error"] = {"moe_group": 4, "type": "RuntimeError", "message": "x"}
    case("the control's warm-up raised: UNTESTED", r, "READ", ctl="UNTESTED")
    r = _fake()
    for t in control_tags():
        r["arms"][t]["versions"] = dict(r["arms"][t]["versions"], transformers="5.27.1")
    r["warmup"]["bf16"]["versions"] = dict(r["warmup"]["bf16"]["versions"], transformers="5.27.1")
    case("the control on another stack: UNTESTED", r, "READ", ctl="UNTESTED")
    r = _fake()
    r["arms"]["B4-02"]["router_calls"] = [76] * N_LAYERS
    case("a control arm whose routers counted calls: UNTESTED", r, "READ", ctl="UNTESTED")

    # VOID terms (the fp32 process)
    r = _fake()
    r["warmup"]["fp32"] = None
    case("the fp32 warm-up record missing", r, "VOID")
    r = _fake()
    r["arms"]["F2-03"] = None
    v = case("a VOID run's control is UNTESTED", r, "VOID", attr="UNTESTED", ctl="UNTESTED")
    r = _fake()
    r["warmup"]["fp32"] = {"_unreadable": "ValueError"}
    case("an unreadable fp32 warm-up", r, "VOID")
    for t in ("F1-01", "F2-07", "F4-12"):
        r = _fake()
        r["arms"][t] = None
        case(f"{t} missing", r, "VOID")
        r = _fake()
        r["arms"][t]["oom"] = "step 3: CUDA out of memory"
        case(f"{t} OOM", r, "VOID")
    r = _fake()
    r["arms"]["F2-03"] = {"_unreadable": "ValueError"}
    case("an unreadable arm", r, "VOID")
    r = _fake()
    r["warmup"]["fp32"]["error"] = {"moe_group": 2, "type": "LayerMajorDriftError", "message": "the split has drifted"}
    case("the fp32 warm-up raised", r, "VOID")
    r = _fake()
    r["arms"]["F2-05"]["versions"] = dict(r["arms"]["F2-05"]["versions"], transformers="5.27.1")
    case("mixed stacks", r, "VOID")
    for k, bad in (("torch", "2.9.0+cu128"), ("gnf4_commit", "b" * 40), ("model_revision", "c" * 40)):
        r = _fake()
        for x in [r["warmup"]["fp32"]] + [r["arms"][t] for t in tags()]:
            x["versions"] = dict(x["versions"], **{k: bad})
        case(f"off-pin {k}", r, "VOID")
    r = _fake()
    for x in [r["warmup"]["fp32"]] + [r["arms"][t] for t in tags()]:
        x["versions"] = dict(x["versions"], cc=[8, 6])
    case("another card", r, "VOID")
    r = _fake()
    r["arms"]["F4-02"]["recipe"] = dict(r["arms"]["F4-02"]["recipe"], k=6)
    case("another recipe", r, "VOID")
    r = _fake()
    r["arms"]["F4-02"]["router"] = "bf16"
    case("an fp32 arm recorded under bf16", r, "VOID")
    for key, val in (("n_fast", 47), ("n_offloaded", 47), ("ckpt", {"layers": 47, "mode": "reentrant"})):
        r = _fake()
        r["arms"]["F2-02"][key] = val
        case(f"{key} = {val}", r, "VOID")
    r = _fake()
    r["arms"]["F4-09"]["adapter_sha_at_start"] = "x"
    case("an arm not from the snapshot", r, "VOID")
    r = _fake()
    r["arms"]["F1-04"]["mem_at_start"] = 1000 + MEM_START_TOL + 1
    case("arm-start memory off", r, "VOID")
    r = _fake()
    r["arms"]["F2-11"]["steps"] = r["arms"]["F2-11"]["steps"][:-1]
    case("33 steps", r, "VOID")
    r = _fake()
    r["arms"]["F4-06"]["steps"][0]["stagings"] = 97
    case("step 0 stagings 97", r, "VOID")
    r = _fake()
    r["arms"]["F4-07"]["steps"][5]["stagings"] = 96
    case("a steady step staging 96", r, "VOID")
    r = _fake()
    r["arms"]["F1-08"]["steps"][3]["xmb"] = {"dispatches": 96, "micro_batches": 384}
    case("an F1 step that grouped", r, "VOID")
    r = _fake()
    r["arms"]["F4-03"]["steps"][3]["xmb"] = {"dispatches": 95, "micro_batches": 384}
    case("an F4 step one dispatch short", r, "VOID")
    r = _fake()
    r["arms"]["F2-10"]["steps"][7]["kernel"]["FAST_TRAIN_STATS"]["det_gather"] = 1
    case("an arm on the deterministic gather", r, "VOID")
    r = _fake()
    del r["arms"]["F2-04"]["steps"][0]["grads_vs_ref"]
    case("no step-0 gradient comparison", r, "VOID")
    r = _fake()
    r["arms"]["F1-12"]["heldout"] = float("nan")
    case("a NaN held-out loss", r, "VOID")
    r = _fake()
    r["warmup"]["fp32"]["calls"][2]["guard"] = None
    case("the g = 4 guard reading missing", r, "VOID")
    r = _fake()
    c3 = r["warmup"]["fp32"]["calls"]
    r["warmup"]["fp32"]["calls"] = [c3[0], c3[2], c3[1]]
    case("the warm-up's calls out of order", r, "VOID")
    r = _fake()
    r["arms"]["F1-05"]["ckpt"] = {"layers": 48, "mode": "non-reentrant"}
    case("a non-reentrant checkpoint", r, "VOID")
    r = _fake()
    r["arms"]["F2-06"]["router_calls"] = [144] * 47 + [143]
    case("one layer's router one call short", r, "VOID")
    r = _fake()
    r["arms"]["F4-06"]["router_calls"] = [None] * N_LAYERS
    case("an fp32 arm whose routers served nothing", r, "VOID")
    # the switch's evidence
    r = _fake()
    r["router"]["fp32"] = None
    case("router_fp32.json missing", r, "VOID")
    for key, val in (("rebound", False), ("logits_dtypes", ["torch.bfloat16"]), ("logits_dtypes", ["torch.bfloat16",
                     "torch.float32"]), ("weights_dtypes", ["torch.float32"]), ("weight_bits_equal", False),
                     ("copy_weight_dtype", "torch.bfloat16"), ("copy_weight_requires_grad", True), ("calls", 0),
                     ("bf16_exact", 10_000 * 1000 // 100), ("copy_class", "x:Y")):
        r = _fake()
        r["router"]["fp32"]["receipt"]["evidence"][31][key] = val
        case(f"the switch's evidence: {key} = {val}", r, "VOID")
    r = _fake()
    r["router"]["fp32"]["receipt"]["evidence"][31]["bf16_exact"] = 10_000 * 1000 // 100 - 1
    case("bf16-exact logits just under 1 %: READ", r, "READ")
    r = _fake()
    r["router"]["fp32"]["receipt"]["evidence"] = r["router"]["fp32"]["receipt"]["evidence"][:47]
    case("evidence for 47 layers", r, "VOID")
    for when in ("tf32_at_start", "tf32_at_receipt"):
        r = _fake()
        r["router"]["fp32"]["receipt"][when] = {"allow_tf32": True, "float32_matmul_precision": "high"}
        case(f"TF32 on ({when})", r, "VOID")
    r = _fake()
    r["router"]["fp32"]["receipt"]["probe_dtype"] = "torch.float32"
    case("the probe read fp32 routing weights", r, "VOID")
    print(f"xnf_reduce self-test OK ({len(cases)} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dir")
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    v = reduce(copy.deepcopy(_load(a.dir)))
    with open(a.out, "w") as f:
        json.dump(v, f, indent=1, sort_keys=True, default=str)
    print("XNF_VERDICT " + json.dumps({
        "verdict": v["verdict"], "answer": v.get("answer"), "attribution_4": v.get("attribution_4"),
        "per_g": {g: {k: r.get(k) for k in ("reading", "gap", "se")} for g, r in v.get("per_g", {}).items()},
        "control": {k: (v.get("control") or {}).get(k) for k in ("status", "rounds", "reading", "gap", "se")},
        "interaction": {k: (v.get("interaction") or {}).get(k) for k in ("reading", "I", "se", "df")},
        "reasons": v.get("reasons")[:8]}, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
