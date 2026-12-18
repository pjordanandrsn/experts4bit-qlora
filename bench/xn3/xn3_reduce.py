#!/usr/bin/env python3
"""xn3_reduce.py -- lane XN3's reducer (bench/xn3/XN3-PREREG.md, "The rule"). Reads ``warmup.json`` and ``arm_<tag>.json``
from ``--dir`` (written by ``xn3_box.py``) and writes ``verdict.json``: VOID, or READ with the held-out contrasts of
``moe_group`` 2 and 4 against 1 and of 2 against 4, each with its interval, and the REPORTING readings. No speed term decides
anything here.

    python xn3_reduce.py --dir DIR --out verdict.json
    python xn3_reduce.py --self-test

The statistics are pure Python (no scipy on the box): Student's t and the chi-square through the regularized incomplete beta
and gamma functions, checked in the self-test against tabled values.
"""
import argparse
import copy
import functools
import json
import math
import os
import statistics
import sys

K = 12                                      # draws per moe_group (XN3-PREREG.md, "How K was chosen")
GROUPS = (1, 2, 4)
N_LAYERS = 48                               # Qwen3-30B-A3B: patched modules, offload handles, reentrant-checkpoint layers
ACCUM = 4
STAGE0, STEADY = 96, 95                     # stagings: step 0 cold, every later step (P140's, XMB's)
WARM, TIMED = 2, 32
MEM_START_TOL = 16 * 2 ** 20
BAR = 0.02                                  # XMB's N3 bar, borrowed: the number and its units (held-out loss, nats)
ALPHA = 0.05                                # each one-sided test; the two-sided SHIFT interval is 95 %
G1_BAR = 1e-2                               # XMB's gross checks, borrowed unchanged
G2_BAR = 0.9
DET_TAGS = ("D1a", "D1b")                   # REPORTING: two g = 1 draws with E4B_TRAIN_DET_GATHER=1, after the rounds
PINS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2",
        "gnf4_commit": "30adb1bfa76f95f9ce4a4c29734b8f36de907eca", "model_revision": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"}


def round_order(r):
    """The arms of round ``r`` (1-based): odd rounds g = 1, 2, 4; even rounds 4, 2, 1."""
    return GROUPS if r % 2 else tuple(reversed(GROUPS))


def tags(k=K):
    """Every arm's tag in run order: ``G<g>-<round>``, rounds 01 to ``k``."""
    return tuple(f"G{g}-{r:02d}" for r in range(1, k + 1) for g in round_order(r))


def group_of(tag):
    return int(tag[1])


RECIPE = {"seq": 2048, "mb_rows": 2, "accum": 4, "warm": 2, "timed": 32, "seed": 3407, "lr": 2e-4, "r": 16, "alpha": 16,
          "held_rows": 16, "k": K, "tags": list(tags())}


def expected_xmb(g):
    """Per step: the forward and the reentrant checkpoint's one recompute, every layer, ceil(ACCUM / g) groups each."""
    if g == 1:
        return {"dispatches": 0, "micro_batches": 0}
    return {"dispatches": 2 * N_LAYERS * -(-ACCUM // g), "micro_batches": 2 * N_LAYERS * ACCUM}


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
    return read("warmup.json"), {t: read(f"arm_{t}.json") for t in tags() + DET_TAGS}


def _stack(rec):
    v = rec.get("versions") or {}
    return {k: v.get(k) for k in ("torch", "transformers", "bitsandbytes", "gnf4", "gnf4_commit", "e4b", "e4b_commit",
                                  "model_revision", "gpu", "cc")}


def _void(reasons, base):
    return {"verdict": "VOID", "reasons": reasons, **base}


def _common_checks(name, r, reasons):
    if r.get("recipe") != RECIPE:
        reasons.append(f"{name}: recipe is not the registered one")
    if r.get("n_fast") != N_LAYERS:
        reasons.append(f"{name}: enable_fast_train patched {r.get('n_fast')}, not {N_LAYERS}")
    if r.get("n_offloaded") != N_LAYERS:
        reasons.append(f"{name}: {r.get('n_offloaded')} offload handles, not {N_LAYERS}")
    ck = r.get("ckpt") or {}
    if ck.get("layers") != N_LAYERS or ck.get("mode") != "reentrant":
        reasons.append(f"{name}: e4b's checkpoint on {ck.get('layers')} layer(s), mode {ck.get('mode')!r}, not "
                       f"{N_LAYERS} reentrant")


def _arm_checks(t, a, warm, reasons, det=False):
    g = group_of(t) if not det else 1
    if a.get("adapter_sha_at_start") != a.get("adapter_sha_snapshot") or a.get("adapter_sha_snapshot") != warm.get(
            "adapter_sha_snapshot"):
        reasons.append(f"{t} did not start from the snapshot")
    mb = warm.get("mem_baseline")
    if mb is None or abs(a.get("mem_at_start", 0) - mb) > MEM_START_TOL:
        reasons.append(f"{t}: arm-start memory {a.get('mem_at_start')} is more than 16 MiB off the baseline {mb}")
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
    if any(not isinstance(x, int) or (x <= 0 if det else x != 0) for x in dg):
        reasons.append(f"{t}: deterministic-gather forwards {sorted({str(x) for x in dg})} a step, not "
                       f"{'more than 0' if det else '0'}")
    if (steps[0].get("grads_vs_ref") or {}).get("cosine") is None:
        reasons.append(f"{t}: no step-0 gradient comparison")
    if not isinstance(a.get("heldout"), (int, float)) or not math.isfinite(a["heldout"]):
        reasons.append(f"{t}: no finite held-out loss")


def reduce(warm, arms):
    base = {"per_g": {}, "g4_vs_g2": None, "reporting": {}}
    if warm is None or "_unreadable" in warm:
        return _void(["the warm-up record is missing or unreadable"], base)
    reasons = []
    main = tags()
    recs = [("warmup", warm)] + [(t, arms.get(t)) for t in main if arms.get(t) is not None]
    for t in main:
        if arms.get(t) is None:
            reasons.append(f"arm {t} is missing")
        elif "_unreadable" in arms[t]:
            reasons.append(f"arm {t} is unreadable")
        elif arms[t].get("oom"):
            reasons.append(f"arm {t} hit OOM ({str(arms[t]['oom'])[:120]})")
    recs = [(n, r) for n, r in recs if "_unreadable" not in r]
    stacks = {name: _stack(r) for name, r in recs}
    if len({json.dumps(s, sort_keys=True) for s in stacks.values()}) != 1:
        reasons.append("mixed stacks across records")
    s0 = stacks["warmup"]
    for k, want in PINS.items():
        if s0.get(k) != want:
            reasons.append(f"off-pin: {k} is {s0.get(k)!r}, registered {want!r}")
    if s0.get("cc") != [12, 0]:
        reasons.append(f"compute capability {s0.get('cc')!r}, registered [12, 0]")
    for name, r in recs:
        _common_checks(name, r, reasons)
    err = warm.get("error")
    if err is not None:
        reasons.append(f"the warm-up's g={err.get('moe_group')} call raised {err.get('type')}: "
                       f"{str(err.get('message', ''))[:200]}")
    guards = {c.get("moe_group"): c.get("guard") for c in warm.get("calls", [])}
    base["reporting"]["guards"] = guards
    base["reporting"]["heldout_untrained"] = warm.get("heldout_untrained")
    if err is None and [c.get("moe_group") for c in warm.get("calls", [])] != [1, 2, 4]:
        reasons.append(f"the warm-up's calls are {[c.get('moe_group') for c in warm.get('calls', [])]}, not [1, 2, 4]")
    for g in (2, 4):
        if err is None and (not isinstance(guards.get(g), dict) or "max_rel_diff" not in guards[g]):
            reasons.append(f"the warm-up's g={g} guard reading is missing")
    for t in main:
        a = arms.get(t)
        if a is not None and "_unreadable" not in a and not a.get("oom"):
            _arm_checks(t, a, warm, reasons)
    if reasons:
        return _void(reasons, base)

    # ---- the held-out losses, per moe_group
    h = {g: [arms[t]["heldout"] for t in main if group_of(t) == g] for g in GROUPS}
    mean = {g: statistics.fmean(h[g]) for g in GROUPS}
    sd = {g: statistics.stdev(h[g]) for g in GROUPS}
    base["heldout"] = {str(g): {"draws": h[g], "mean": mean[g], "sd": sd[g]} for g in GROUPS}
    pooled = statistics.fmean([sd[g] ** 2 for g in GROUPS])
    base["sigma"] = sd_interval(pooled, len(GROUPS) * (K - 1))
    # ---- the gross checks (XMB's G1 and G2, borrowed), then the contrasts
    for g in (2, 4):
        g1 = guards[g]["max_rel_diff"]
        cos = [arms[t]["steps"][0]["grads_vs_ref"]["cosine"] for t in main if group_of(t) == g]
        gross = {"G1": {"max_rel_diff": g1, "held": g1 <= G1_BAR}, "G2": {"min_cosine": min(cos), "held": min(cos) >= G2_BAR}}
        row = {"gross": gross}
        if gross["G1"]["held"] and gross["G2"]["held"]:
            row.update(contrast(mean[1], sd[1], mean[g], sd[g]))
        else:
            row["reading"] = "GROSS_FAIL"
        base["per_g"][str(g)] = row
    if all(base["per_g"][str(g)]["reading"] != "GROSS_FAIL" for g in (2, 4)):
        c = contrast(mean[4], sd[4], mean[2], sd[2])
        base["g4_vs_g2"] = {"diff": c["gap"], "se": c["se"], "df": c["df"], "ci95": c["ci95"],
                            "reading": "DIFFER" if c["SHIFT"] else "NOT_DISTINGUISHED",
                            "g2_further_from_g1": abs(mean[2] - mean[1]) > abs(mean[4] - mean[1])}
    q = base["per_g"]["2"]["reading"]
    base["answer_2253"] = {"NOISE": "NOISE", "WITHIN_BAR_SHIFT": "NOISE_AGAINST_THE_BAR", "BEYOND_BAR": "REAL",
                           "SHIFT_UNSIZED": "REAL_UNSIZED", "UNRESOLVED": "UNRESOLVED", "GROSS_FAIL": "GROSS_FAIL"}[q]
    base["reporting"].update(_reporting(arms, main, warm, h))
    return {"verdict": "READ", "reasons": [], **base}


def _reporting(arms, main, warm, h):
    rp = {}
    med = {t: statistics.median([s["wall_s"] for s in arms[t]["steps"][WARM:]]) for t in main}
    by_g = {g: [med[t] for t in main if group_of(t) == g] for g in GROUPS}
    rp["speed"] = {"median_of_medians_s": {str(g): statistics.median(by_g[g]) for g in GROUPS},
                   "S": {str(g): statistics.median(by_g[1]) / statistics.median(by_g[g]) for g in (2, 4)}}
    # step 0: same-g draws byte-equal (the forward is deterministic), and where same-g draws first part
    rp["step0_same_bytes"] = {str(g): len({json.dumps(arms[t].get("step0_hex")) for t in main if group_of(t) == g}) == 1
                              for g in GROUPS}
    first = {}
    for g in GROUPS:
        runs = [[json.dumps(s.get("losses_hex")) for s in arms[t]["steps"]] for t in main if group_of(t) == g]
        first[str(g)] = next((i for i in range(WARM + TIMED) if len({r[i] for r in runs}) > 1), None)
    rp["first_step_same_g_draws_differ"] = first
    rp["step0_grads_vs_ref"] = {t: arms[t]["steps"][0]["grads_vs_ref"] for t in main}
    rp["train_loss_last_step"] = {str(g): [arms[t]["steps"][-1]["loss"] for t in main if group_of(t) == g] for g in GROUPS}
    rp["sd_ratio_max_min"] = max(statistics.stdev(h[g]) for g in GROUPS) / max(min(statistics.stdev(h[g]) for g in GROUPS),
                                                                               1e-300)
    rp["round_trend"] = {str(g): _spearman(list(range(1, len(h[g]) + 1)), h[g]) for g in GROUPS}
    # the two deterministic-gather draws, if they ran (REPORTING only; never VOID the reading)
    det = {}
    for t in DET_TAGS:
        a = arms.get(t)
        if a is None or "_unreadable" in a:
            det[t] = None
            continue
        rs = []
        if a.get("oom") or a.get("error"):
            det[t] = {"error": a.get("oom") or a.get("error")}
            continue
        _arm_checks(t, a, warm, rs, det=True)
        det[t] = {"heldout": a.get("heldout"), "heldout_hex": a.get("heldout_hex"), "checks": rs}
    if all(det.get(t) and "heldout" in det[t] and not det[t]["checks"] for t in DET_TAGS):
        a, b = (arms[t] for t in DET_TAGS)
        det["same_heldout_bytes"] = a.get("heldout_hex") == b.get("heldout_hex")
        det["same_step_losses"] = [s.get("losses_hex") for s in a["steps"]] == [s.get("losses_hex") for s in b["steps"]]
    rp["det_gather"] = det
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

def _fake(heldout=None, cos=0.98, guard_rel=0.0094):
    """A complete READ-able record set; ``heldout`` maps g to its K draws."""
    heldout = heldout or {1: [1.065 + 0.01 * ((i % 4) - 1.5) / 1.5 for i in range(K)],
                          2: [1.066 + 0.01 * ((i % 4) - 1.5) / 1.5 for i in range(K)],
                          4: [1.064 + 0.01 * ((i % 4) - 1.5) / 1.5 for i in range(K)]}
    versions = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "gnf4": "0.51.0",
                "gnf4_commit": PINS["gnf4_commit"], "e4b": "0.58.1", "e4b_commit": "a" * 40, "model_revision":
                PINS["model_revision"], "gpu": "NVIDIA GeForce RTX 5090", "cc": [12, 0]}
    common = {"versions": versions, "recipe": copy.deepcopy(RECIPE), "n_fast": 48, "n_offloaded": 48,
              "ckpt": {"layers": 48, "skipped": None, "mode": "reentrant"}}
    warm = {**common, "calls": [{"moe_group": 1, "guard": None},
                                {"moe_group": 2, "guard": {"moe_group": 2, "max_rel_diff": guard_rel}},
                                {"moe_group": 4, "guard": {"moe_group": 4, "max_rel_diff": guard_rel}}],
            "error": None, "mem_baseline": 1000, "adapter_sha_snapshot": "s", "heldout_untrained": 4.25}
    arms, seen = {}, {g: 0 for g in GROUPS}
    for t in tags():
        g = group_of(t)
        i = seen[g]
        seen[g] += 1
        steps = [{"step": j, "wall_s": {1: 1.53, 2: 1.26, 4: 1.15}[g] + 0.001 * (j % 3), "stagings": STAGE0 if j == 0
                  else STEADY, "peak_alloc": 8 * 2 ** 30, "xmb": expected_xmb(g), "loss": 1.7,
                  "kernel": {"LORA_PATH_STATS": {"padded": 4}, "FAST_TRAIN_STATS": {"det_gather": 0}},
                  "losses_hex": [f"0x1.{g}p+0"] * 4 if j < 1 else [f"0x1.{g}{i:02x}p+0"] * 4} for j in range(WARM + TIMED)]
        steps[0]["grads_vs_ref"] = {"cosine": 1.0 if t == "G1-01" else (0.99993 if g == 1 else cos)}
        arms[t] = {**common, "tag": t, "moe_group": g, "steps": steps, "adapter_sha_at_start": "s",
                   "adapter_sha_snapshot": "s", "mem_at_start": 1000, "heldout": heldout[g][i],
                   "step0_hex": [f"0x1.{g}p+0"] * 4}
    return warm, arms


def _with_det(arms, same=True):
    for n, t in enumerate(DET_TAGS):
        a = copy.deepcopy(arms["G1-01"])
        for s in a["steps"]:
            s["kernel"]["FAST_TRAIN_STATS"]["det_gather"] = 2 * N_LAYERS * ACCUM
            s["losses_hex"] = ["0x1.dp+0"] * 4 if same or n == 0 else ["0x1.ep+0"] * 4
        a.update(tag=t, heldout=1.06, heldout_hex=(1.06).hex() if same or n == 0 else (1.07).hex())
        arms[t] = a
    return arms


def self_test():
    cases = []

    def case(name, warm, arms, want, ans=None):
        got = reduce(warm, arms)
        ok = got["verdict"] == want and (ans is None or got.get("answer_2253") == ans)
        cases.append(name)
        assert ok, (name, want, ans, got["verdict"], got.get("answer_2253"), got.get("reasons"))
        return got

    # the statistics against tabled values
    for q, df, want in ((0.975, 10, 2.2281), (0.95, 22, 1.7171), (0.975, 22, 2.0739), (0.95, 1, 6.3138), (0.975, 2, 4.3027)):
        assert abs(t_ppf(q, df) - want) < 5e-5, (q, df, t_ppf(q, df))
    for q, df, want in ((0.025, 33, 19.0467), (0.975, 33, 50.7251), (0.2, 5, 2.3425), (0.95, 1, 3.8415)):
        assert abs(chi2_ppf(q, df) - want) < 5e-4, (q, df, chi2_ppf(q, df))
    cases.append("t and chi-square quantiles")
    c = contrast(1.0, 0.01, 1.0, 0.01)
    assert c["reading"] == "NOISE" and c["N3_K"] == "HELD" and abs(c["se"] - 0.01 * math.sqrt(2 / K)) < 1e-15
    assert contrast(1.0, 0.01, 1.05, 0.01)["reading"] == "BEYOND_BAR"
    assert contrast(1.0, 0.01, 1.011, 0.01)["reading"] == "WITHIN_BAR_SHIFT"
    assert contrast(1.0, 0.01, 1.02, 0.01)["reading"] == "SHIFT_UNSIZED"
    assert contrast(1.0, 0.02, 1.01, 0.02)["reading"] == "UNRESOLVED"
    assert contrast(1.0, 0.01, 0.95, 0.01)["reading"] == "BEYOND_BAR"      # the sign does not matter
    assert contrast(1.0, 0.01, 1.008, 0.01)["reading"] == "NOISE"          # SHIFT is two-sided at t2, not t1
    assert contrast(1.0, 0.01, 1.0125, 0.01)["reading"] == "WITHIN_BAR_SHIFT"   # EQUIV is at t1, not t2
    assert contrast(1.0, 0.01, 0.989, 0.01)["reading"] == "WITHIN_BAR_SHIFT"
    assert contrast(1.0, 0.01, 0.98, 0.01)["reading"] == "SHIFT_UNSIZED"
    assert contrast(1.0, 0.01, 1.0, 0.01)["df"] == 22
    cases.append("the contrast's five readings")
    assert tags()[:6] == ("G1-01", "G2-01", "G4-01", "G4-02", "G2-02", "G1-02") and len(tags()) == 3 * K
    assert sorted(tags()) == sorted(set(tags()))
    cases.append("the run order")

    w, a = _fake()
    v = case("ok: three equal arms read NOISE", w, a, "READ", ans="NOISE")
    assert v["g4_vs_g2"]["reading"] == "NOT_DISTINGUISHED" and v["reporting"]["first_step_same_g_draws_differ"] == {
        "1": 1, "2": 1, "4": 1} and v["reporting"]["det_gather"] == {"D1a": None, "D1b": None}
    hd = {1: [1.065 + 0.004 * ((i % 4) - 1.5) for i in range(K)], 2: [1.115 + 0.004 * ((i % 4) - 1.5) for i in range(K)],
          4: [1.066 + 0.004 * ((i % 4) - 1.5) for i in range(K)]}
    w, a = _fake(heldout=hd)
    v = case("g = 2 0.05 above: REAL, and g = 4 differs from it", w, a, "READ", ans="REAL")
    assert v["per_g"]["4"]["reading"] == "NOISE" and v["g4_vs_g2"]["reading"] == "DIFFER"
    assert v["g4_vs_g2"]["g2_further_from_g1"] is True
    hd[2] = [1.077 + 0.004 * ((i % 4) - 1.5) for i in range(K)]
    w, a = _fake(heldout=hd)
    case("g = 2 0.012 above, tight: inside the bar but shifted", w, a, "READ", ans="NOISE_AGAINST_THE_BAR")
    hd = {g: [1.065 + (0.01 if g == 2 else 0.0) + 0.03 * ((i % 4) - 1.5) / 1.5 for i in range(K)] for g in GROUPS}
    w, a = _fake(heldout=hd)
    case("draws too wide: UNRESOLVED", w, a, "READ", ans="UNRESOLVED")
    w, a = _fake(cos=0.85)
    v = case("G2's gross check fails: GROSS_FAIL, no g4-vs-g2", w, a, "READ", ans="GROSS_FAIL")
    assert v["g4_vs_g2"] is None
    w, a = _fake(guard_rel=0.011)
    case("G1's gross check fails", w, a, "READ", ans="GROSS_FAIL")
    w, a = _fake()
    a["G2-07"]["steps"][0]["grads_vs_ref"]["cosine"] = 0.85
    v = case("one g = 2 draw's cosine 0.85 is GROSS_FAIL", w, a, "READ", ans="GROSS_FAIL")
    assert v["per_g"]["4"]["reading"] == "NOISE" and v["sigma"]["df"] == 33
    hd = {g: [1.065 + 0.004 * ((i % 4) - 1.5) for i in range(K)] for g in GROUPS}
    hd[2] = [x + 0.02 for x in hd[2]]
    w, a = _fake(heldout=hd)
    case("g = 2 0.02 above, tight: a real gap not placed against the bar", w, a, "READ", ans="REAL_UNSIZED")
    w, a = _fake()
    v = case("the deterministic pair, equal", w, _with_det(a), "READ", ans="NOISE")
    assert v["reporting"]["det_gather"]["same_heldout_bytes"] is True
    w, a = _fake()
    v = case("the deterministic pair, different", w, _with_det(a, same=False), "READ", ans="NOISE")
    assert v["reporting"]["det_gather"]["same_heldout_bytes"] is False
    assert v["reporting"]["det_gather"]["same_step_losses"] is False
    w, a = _fake()
    a = _with_det(a)
    a["D1b"]["oom"] = "step 3: CUDA out of memory"
    v = case("a deterministic draw's OOM never VOIDs", w, a, "READ")
    assert "error" in v["reporting"]["det_gather"]["D1b"] and "same_heldout_bytes" not in v["reporting"]["det_gather"]
    w, a = _fake()
    a = _with_det(a)
    a["D1a"]["steps"][4]["kernel"]["FAST_TRAIN_STATS"]["det_gather"] = 0
    v = case("a deterministic draw that took the default gather is flagged, never VOID", w, a, "READ")
    assert v["reporting"]["det_gather"]["D1a"]["checks"] and "same_heldout_bytes" not in v["reporting"]["det_gather"]
    # VOID terms
    case("the warm-up record missing", None, _fake()[1], "VOID")
    w, a = _fake()
    case("an unreadable warm-up", {"_unreadable": "ValueError"}, a, "VOID")
    for t in ("G1-01", "G2-07", "G4-12"):
        w, a = _fake()
        a[t] = None
        case(f"{t} missing", w, a, "VOID")
        w, a = _fake()
        a[t]["oom"] = "step 3: CUDA out of memory"
        case(f"{t} OOM", w, a, "VOID")
    w, a = _fake()
    a["G2-03"] = {"_unreadable": "ValueError"}
    case("an unreadable arm", w, a, "VOID")
    w, a = _fake()
    w["error"] = {"moe_group": 2, "type": "LayerMajorDriftError", "message": "the split has drifted"}
    case("the warm-up raised", w, a, "VOID")
    w, a = _fake()
    a["G2-05"]["versions"] = dict(a["G2-05"]["versions"], transformers="5.27.1")
    case("mixed stacks", w, a, "VOID")
    for k, bad in (("torch", "2.9.0+cu128"), ("gnf4_commit", "b" * 40), ("model_revision", "c" * 40)):
        w, a = _fake()
        for r in [w] + list(a.values()):
            r["versions"] = dict(r["versions"], **{k: bad})
        case(f"off-pin {k}", w, a, "VOID")
    w, a = _fake()
    for r in [w] + list(a.values()):
        r["versions"] = dict(r["versions"], cc=[8, 6])
    case("another card", w, a, "VOID")
    w, a = _fake()
    a["G4-02"]["recipe"] = dict(a["G4-02"]["recipe"], k=6)
    case("another recipe", w, a, "VOID")
    for key, val in (("n_fast", 47), ("n_offloaded", 47), ("ckpt", {"layers": 47, "mode": "reentrant"})):
        w, a = _fake()
        a["G2-02"][key] = val
        case(f"{key} = {val}", w, a, "VOID")
    w, a = _fake()
    a["G4-09"]["adapter_sha_at_start"] = "x"
    case("an arm not from the snapshot", w, a, "VOID")
    w, a = _fake()
    a["G1-04"]["mem_at_start"] = 1000 + MEM_START_TOL + 1
    case("arm-start memory off", w, a, "VOID")
    w, a = _fake()
    a["G2-11"]["steps"] = a["G2-11"]["steps"][:-1]
    case("33 steps", w, a, "VOID")
    w, a = _fake()
    a["G4-06"]["steps"][0]["stagings"] = 97
    case("step 0 stagings 97", w, a, "VOID")
    w, a = _fake()
    a["G1-08"]["steps"][3]["xmb"] = {"dispatches": 96, "micro_batches": 384}
    case("a G1 step that grouped", w, a, "VOID")
    w, a = _fake()
    a["G4-03"]["steps"][3]["xmb"] = {"dispatches": 95, "micro_batches": 384}
    case("a G4 step one dispatch short", w, a, "VOID")
    w, a = _fake()
    a["G2-10"]["steps"][7]["kernel"]["FAST_TRAIN_STATS"]["det_gather"] = 1
    case("a main arm on the deterministic gather", w, a, "VOID")
    w, a = _fake()
    del a["G2-04"]["steps"][0]["grads_vs_ref"]
    case("no step-0 gradient comparison", w, a, "VOID")
    w, a = _fake()
    a["G1-12"]["heldout"] = float("nan")
    case("a NaN held-out loss", w, a, "VOID")
    w, a = _fake()
    w["calls"][2]["guard"] = None
    case("the g = 4 guard reading missing", w, a, "VOID")
    w, a = _fake()
    w["calls"] = [w["calls"][0], w["calls"][2], w["calls"][1]]
    case("the warm-up's calls out of order", w, a, "VOID")
    w, a = _fake()
    a["G1-05"]["ckpt"] = {"layers": 48, "mode": "non-reentrant"}
    case("a non-reentrant checkpoint", w, a, "VOID")
    w, a = _fake()
    a["G4-07"]["steps"][5]["stagings"] = 96
    case("a steady step staging 96", w, a, "VOID")
    print(f"xn3_reduce self-test OK ({len(cases)} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dir")
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    warm, arms = _load(a.dir)
    v = reduce(copy.deepcopy(warm), copy.deepcopy(arms))
    with open(a.out, "w") as f:
        json.dump(v, f, indent=1, sort_keys=True, default=str)
    print("XN3_VERDICT " + json.dumps({"verdict": v["verdict"], "answer_2253": v.get("answer_2253"),
                                       "per_g": {g: {k: r.get(k) for k in ("reading", "gap", "se")}
                                                 for g, r in v.get("per_g", {}).items()},
                                       "g4_vs_g2": v.get("g4_vs_g2"), "reasons": v.get("reasons")[:8]}, default=str),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
