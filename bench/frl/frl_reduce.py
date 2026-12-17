# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane FRL's reducer (bench/frl/FRL-PREREG.md, #2224): receipts -> P1 .. P8, the lane's answers and what they license.

Pure JSON in, JSON out: the standard library only (no torch, no numpy), so it runs anywhere and is self-tested on
synthetic receipts (tests/test_frl_reduce.py) before a real one exists. Verdict words: HELD, FALSIFIED, UNTESTED, VOID;
the descriptions (P2, P3, P4, P8) read REPORTED or VOID.

    python bench/frl/frl_reduce.py <run dir>              # one box: its receipts/ -> <run dir>/frl_verdict.json
    python bench/frl/frl_reduce.py --lane BOX=DIR ...     # the lane: every box by its registered name -> stdout or --out

Part (a), a routes box (``receipts/route_{R,C}_{1,2}_{b,f}.json``, frl_run_routes.sh): lane RFM's definitions within each
router variant (b: ``FRL_ROUTER=bf16``, f: ``fp32``), each compared with its own R1. Flips are top-k set differences
against R1's full pass; accumulated flips are C1's full pass against R1's; local flips are C1's local passes against R1's
full pass at layers 1 to N-1 (RFM's P2 count). With these differences (FRL-PREREG.md): the logits must be fp32 under
fp32 and bf16 under bf16; RFM's bf16-value check on l(k) and l(k+1) applies under bf16 only; the token count is per
family (Mixtral 16 x 256, the rest 8 x 256, so Mixtral's bottom decile is 410 decisions a layer); the token ids are equal
across all of a box's processes; C2 not repeating C1 makes P1 UNTESTED. A staged rfm_family.env names the family, read
with the copied rfm_family.py (beside this file on the box, under routes/ in the tree); without one, Qwen3-30B-A3B.

Part (b), a steps box (``receipts/step_{R,T}_{b,f}_<seed>_<draw>.json``, frl_run_steps.sh): lane HTG's step stage on
Mixtral-8x7B, seeds 1689, 2711 and 3733 as Rb Tb Rf Tf, then seed 1689's four again (draw 2). The staged
htg_family.env must name mixtral (the copied htg_family.py, beside this file or under steps/).

P1's interval is the exact (Clopper-Pearson) 95% interval of p = n_f / (n_f + n_b). Its verdict is decided exactly, in
integers: the upper bound is below 1/3 (r = p / (1 - p) below 0.5) exactly when P(X <= n_f) < 0.025 for X ~ Bin(n, 1/3),
and the lower bound is above 1/3 exactly when P(X >= n_f) < 0.025; both tails are sums of C(n, k) 2^(n-k) over 3^n. The
bounds themselves are reported, found by bisection on the regularized incomplete beta function.
"""
import importlib.util
import json
import math
import re
import struct
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERDICTS = ("HELD", "FALSIFIED", "UNTESTED", "VOID")
ORDER = ("FALSIFIED", "VOID", "UNTESTED", "HELD")       # the worst of several cells, as HTG's reducer reads them

# --------------------------------------------------------------------------- #
# the registration's constants
# --------------------------------------------------------------------------- #

VARIANT = {"b": "bf16", "f": "fp32"}
LOGITS_DTYPE = {"bf16": "torch.bfloat16", "fp32": "torch.float32"}
TF32_OFF = {"allow_tf32": False, "float32_matmul_precision": "highest"}
EXACT_BF16_BAR = Fraction(1, 100)          # under fp32, fewer than 1% of a layer's logits are exactly bf16 values
# the dtype the stock router hands the experts: bf16 for Qwen3, OLMoE and Qwen3.5, fp32 for Mixtral (FRL-PREREG.md)
STOCK_WEIGHTS = {None: "torch.bfloat16", "olmoe": "torch.bfloat16", "qwen36": "torch.bfloat16", "mixtral": "torch.float32"}

# part (a): RFM's registration (Qwen3-30B-A3B) and its fixture; the families come from the copied rfm_family.py
QWEN3 = {"model": "Qwen/Qwen3-30B-A3B", "revision": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", "layers": 48,
         "experts": 128, "top_k": 8, "router": "transformers.models.qwen3_moe.modeling_qwen3_moe:Qwen3MoeTopKRouter"}
SEQ = 256
FAMILY_BATCH = {"mixtral": 16}             # Mixtral 16 x 256, the rest 8 x 256
DEFAULT_BATCH = 8
DS_SHA256 = "5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb"   # tp4_alpaca.py's ds_alpaca.json
ARM_DTYPE = {"R": "torch.bfloat16", "C": "torch.float32"}
PASSES = ("full", "local0", "local1")
ROUTE_PROCS = [(arm, draw, v) for v in "bf" for arm, draw in (("R", 1), ("C", 1), ("R", 2), ("C", 2))]
P1_BAR = Fraction(1, 2)                    # n_f at most 0.5 of n_b: r = p / (1 - p) against 0.5, p against 1/3
P1_P_BAR = P1_BAR / (1 + P1_BAR)           # 1/3
P1_TAIL = Fraction(1, 40)                  # the exact 95% interval: 0.025 in each tail
P1_FLOOR = 200                             # n_b below it: UNTESTED (RFM's P2 floor)
ULP_BINS = ((0, "0"), (1, "(0,1]"), (2, "(1,2]"), (4, "(2,4]"), (8, "(4,8]"), (16, "(8,16]"), (math.inf, ">16"))

# part (b): HTG's step stage on Mixtral-8x7B
STEP_SEEDS = (1689, 2711, 3733)
REPEAT_SEED = 1689
N_STEPS = 8
STEP_BATCH, STEP_SEQ = 8, 128
STEP_ARMS = (("R", "rows"), ("T", "tokens"))
STEP_PROCS = ([(arm, v, s, 1) for s in STEP_SEEDS for v in "bf" for arm in "RT"]
              + [(arm, v, REPEAT_SEED, 2) for v in "bf" for arm in "RT"])
REPEAT_BAR = 0.01                          # an arm repeats its first draw within 0.01 at every step (HTG's P5 rule)
P5_BAR, P5_GATE = 0.01, 0.03               # G_f <= 0.01; tested only when G_b >= 3 x 0.01
P6_BAR, P6_GATE, P6_MIN_SEEDS = 0.05, 0.15, 2
P7_SPEED = 1.10
P7_MEMORY = 256 * 2 ** 20
STEP_FAMILY = "mixtral"

# the copied files' registered sha256 (bench/frl/SOURCES.md; tests/test_frl_sources.py pins the same): a process that
# ran another copy does not bind (FRL-PREREG.md, binding checks)
COPY_SHA256 = {
    "rfm_measure.py": "f3a3609aeebb651039d0aaf59056cbac1defda01c0e160dcf631acd8afb247cc",
    "rfm_family.py": "0be141e87016fe06500d998d76e7a72a656275b798ced104bcb1034f5cc20b67",
    "htg_measure.py": "b4d9f8c91f339b55db125dfc3e635a787519c5f3883164095d958d35eeb8e5ea",
    "htg_family.py": "6ca196afb6b884ecd070a25c71693fa565acc1969ec5310bd5e52880d134b003",
}
FAMILY_ENV_SHA256 = {
    ("rfm_family.env", "mixtral"): "54cba9df667e7dbd6c4f9a03788bd6d539660d44e1209345b149d0094fbebfaa",
    ("rfm_family.env", "olmoe"): "ad8e21cd5228b35ea8f88fb4db68bc7cd9fda85c22b119dea6ca06c6621b4527",
    ("rfm_family.env", "qwen36"): "23fe1519419482c160e8731ee2072c3b05c54d7243a40f9efc94df4e9526962a",
    ("htg_family.env", "mixtral"): "28a2c9fe90316d3d41bc21a5eab133bf81a4fee917633148af5411c3e43e4bfe",
}

# the boxes, exactly as registered
ROUTE_BOXES = {"frl-qwen3-5090-1": None, "frl-qwen3-l40s-1": None, "frl-olmoe-5090-1": "olmoe",
               "frl-qwen36-5090-1": "qwen36", "frl-mixtral-l40s-1": "mixtral"}
STEP_BOXES = ("frl-step-mixtral-l40s-1", "frl-step-mixtral-h100nvl-1")
QWEN3_BOXES = ("frl-qwen3-5090-1", "frl-qwen3-l40s-1")


def worst(verdicts):
    verdicts = list(verdicts)
    for v in ORDER:
        if v in verdicts:
            return v
    return "VOID"


def _table(name, sub):
    """The copied family table ``name``.py: beside this file (the box), else under ``sub``/ (the tree)."""
    path = HERE / f"{name}.py"
    if not path.is_file():
        path = HERE / sub / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


# --------------------------------------------------------------------------- #
# P1's interval
# --------------------------------------------------------------------------- #

def _tails_at_third(x, n):
    """(P(X <= x), P(X >= x)) for X ~ Bin(n, 1/3), exactly, as Fractions: sums of C(n, k) 2^(n-k) over 3^n."""
    term = 2 ** n                                          # C(n, 0) 2^n
    le = ge = 0
    for k in range(n + 1):
        if k <= x:
            le += term
        if k >= x:
            ge += term
        if k < n:
            term = term * (n - k) // (2 * (k + 1))         # C(n, k+1) 2^(n-k-1), exactly
    total = 3 ** n
    return Fraction(le, total), Fraction(ge, total)


def _betacf(a, b, x):
    """The continued fraction of the incomplete beta function (modified Lentz)."""
    tiny, eps = 1e-300, 1e-16
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 100000):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < eps:
            return h
    raise ArithmeticError(f"the incomplete beta's continued fraction did not converge at ({a}, {b}, {x})")


def betainc(a, b, x):
    """The regularized incomplete beta function I_x(a, b), a, b > 0."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _bisect(f, target):
    """p in [0, 1] with increasing f(p) = target."""
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-17:
            break
    return (lo + hi) / 2


def clopper_pearson(x, n, alpha=0.05):
    """The exact two-sided interval for a binomial proportion: (lower, upper)."""
    lo = 0.0 if x == 0 else _bisect(lambda p: betainc(x, n - x + 1, p), alpha / 2)
    hi = 1.0 if x == n else _bisect(lambda p: betainc(x + 1, n - x, p), 1 - alpha / 2)
    return lo, hi


def _odds(p):
    return None if p >= 1.0 else p / (1.0 - p)


def p1(n_f, n_b):
    """P1's verdict on counts that bind, and its numbers."""
    n = n_f + n_b
    nums = {"n_f": n_f, "n_b": n_b, "floor": P1_FLOOR, "ratio": (n_f / n_b) if n_b else None,
            "p": (n_f / n) if n else None}
    if n_b < P1_FLOOR:
        return "UNTESTED", nums
    lo, hi = clopper_pearson(n_f, n)
    le, ge = _tails_at_third(n_f, n)
    nums.update(p_interval=[lo, hi], r_interval=[_odds(lo), _odds(hi)], tail_le_at_bar=float(le),
                tail_ge_at_bar=float(ge))
    if le < P1_TAIL:                       # the upper bound of p is below 1/3: r's upper bound is below 0.5
        return "HELD", nums
    if ge < P1_TAIL:                       # the lower bound of p is above 1/3: r's lower bound is above 0.5
        return "FALSIFIED", nums
    return "UNTESTED", nums


# --------------------------------------------------------------------------- #
# part (a): decoding, binding, the counts
# --------------------------------------------------------------------------- #

def routes_shape(family=None, fam=None):
    """The constants a routes box is read with: Qwen3-30B-A3B, or family ``family`` of the copied rfm_family.py."""
    if family is None:
        row, block = QWEN3, None
    else:
        row, block = fam.FAMILIES[family], fam.expected_block(family)
    n = row["layers"]
    tokens = FAMILY_BATCH.get(family, DEFAULT_BATCH) * SEQ
    return {"family": family, "model": row["model"], "revision": row["revision"], "n_layers": n,
            "n_experts": row["experts"], "top_k": row["top_k"], "router": row["router"], "block": block,
            "batch": tokens // SEQ, "tokens": tokens, "decile_n": -(-tokens // 10),
            "injected": {"full": [], "local0": list(range(0, n, 2)), "local1": list(range(1, n, 2))},
            "stock_weights": STOCK_WEIGHTS[family]}


def local_pass(layer):
    """The pass whose router at ``layer`` (>= 1) reads one layer of the arm applied to R1's input."""
    return "local0" if layer % 2 == 1 else "local1"


def sets_of(hexstr, k, tokens):
    b = bytes.fromhex(hexstr)
    if len(b) != tokens * k:
        raise ValueError(f"{len(b)} bytes of sets, not {tokens * k}")
    return [b[i * k:(i + 1) * k] for i in range(tokens)]


def floats_of(hexstr, tokens):
    b = bytes.fromhex(hexstr)
    if len(b) != 4 * tokens:
        raise ValueError(f"{len(b)} bytes of float32, not {4 * tokens}")
    return list(struct.unpack(f"<{tokens}f", b))


def is_bf16(x):
    """Whether a float32 value is exactly a bfloat16 value (its low 16 bits are zero)."""
    return (struct.unpack("<I", struct.pack("<f", x))[0] & 0xFFFF) == 0


def spacing(v):
    """The bf16 spacing at ``v``: 2^(floor(log2 |v|) - 7)."""
    if v == 0:
        return 2.0 ** -133
    _m, e = math.frexp(abs(v))
    return 2.0 ** (e - 8)


def margin_ulps(lk, lk1):
    """(m, m in bf16 ulps): the exact gap of the k-th and (k+1)-th logits (fp64) over the larger of their bf16 spacings.
    The same bins read an fp32 router's margins, so its table stands beside RFM's."""
    m = float(lk) - float(lk1)
    return m, m / max(spacing(lk), spacing(lk1))


def _ulp_bin(u):
    for edge, label in ULP_BINS:
        if u <= edge:
            return label
    return ULP_BINS[-1][1]


def _rows(rec, name, n):
    rows = (rec.get("passes") or {}).get(name)
    if not isinstance(rows, list) or len(rows) != n:
        raise ValueError(f"pass {name}: not {n} layer rows")
    return rows


def _same_pass(a, b):
    return [la for la in range(len(b))
            if (a[la].get("sets_hex"), a[la].get("logits_sha256")) != (b[la].get("sets_hex"), b[la].get("logits_sha256"))]


def copies_binding(frl, part, family):
    """Reasons the copied files a process ran VOID it: each must hash to its registered sha256."""
    stage, table, env = (("rfm_measure.py", "rfm_family.py", "rfm_family.env") if part == "a"
                         else ("htg_measure.py", "htg_family.py", "htg_family.env"))
    want = {stage: COPY_SHA256[stage], table: COPY_SHA256[table]}
    if family is not None:
        want[env] = FAMILY_ENV_SHA256[(env, family)]
    got = (frl or {}).get("copies") or {}
    bad = sorted(k for k in set(want) | set(got) if got.get(k) != want.get(k))
    return [f"the copied files it ran are not the registered ones: {bad}"] if bad else []


def switch_binding(frl, S, variant, calls):
    """Reasons the switch's record VOIDs its process (FRL-PREREG.md, "The switch took"). ``calls[la]`` is how many times
    the process's own hooks saw layer la's router run; under fp32 the copy must have served every one of them."""
    if not isinstance(frl, dict):
        return ["no frl block"]
    why = []
    n = S["n_layers"]
    if frl.get("router") != variant or frl.get("FRL_ROUTER") != variant:
        why.append(f"the router variant is {frl.get('router')!r} (FRL_ROUTER={frl.get('FRL_ROUTER')!r}), not {variant}")
    if frl.get("tf32_at_start") != TF32_OFF or frl.get("tf32_at_receipt") != TF32_OFF:
        why.append("TF32 was not off at start and at the receipt")
    if frl.get("probe_dtype") != S["stock_weights"]:
        why.append(f"the probe's dtype is {frl.get('probe_dtype')!r}, not the stock router's {S['stock_weights']}")
    sw = frl.get("switch") or {}
    if (sw.get("router"), sw.get("gradient_checkpointing_at_switch"), sw.get("router_hooks_at_switch")) != (
            variant, False, 0):
        why.append("the switch was not applied before any hook and before gradient checkpointing")
    ev = frl.get("evidence")
    if not isinstance(ev, list) or len(ev) != n or [e.get("layer") for e in ev] != list(range(n)):
        return why + [f"the switch's evidence does not cover the {n} layers"]
    if variant == "bf16":
        bound = [e["layer"] for e in ev if e.get("rebound") is not False]
        if bound:
            why.append(f"under bf16 the routers of layers {bound[:4]} are rebound")
        return why
    for e in ev:
        la = e["layer"]
        bad = []
        if e.get("rebound") is not True:
            bad.append("not rebound")
        elif e.get("calls") != calls[la] or not calls[la]:
            bad.append(f"its copy served {e.get('calls')} of {calls[la]} calls")
        if e.get("logits_dtypes") != [LOGITS_DTYPE["fp32"]]:
            bad.append(f"logits {e.get('logits_dtypes')}")
        n_logits, exact = e.get("logits"), e.get("bf16_exact")
        if not isinstance(n_logits, int) or not isinstance(exact, int) or n_logits <= 0 or not (
                Fraction(exact, n_logits) < EXACT_BF16_BAR):
            bad.append(f"{exact} of {n_logits} logits exactly bf16 (the bar: fewer than 1%)")
        if e.get("weight_bits_equal") is not True or e.get("copy_weight_dtype") != "torch.float32" or e.get(
                "copy_weight_requires_grad") is not False:
            bad.append("the copy's weight is not the bf16 weight upcast, frozen")
        if e.get("weights_dtypes") != [frl.get("probe_dtype")]:
            bad.append(f"weights handed on as {e.get('weights_dtypes')}, not {frl.get('probe_dtype')}")
        if not (e.get("copy_class") == e.get("router_class") == S["router"]):
            bad.append(f"the copy's class {e.get('copy_class')!r} is not the router's {S['router']!r}")
        if bad:
            why.append(f"layer {la}: " + "; ".join(bad))
            break
    return why


def route_binding(rec, r1, S, variant):
    """Reasons this route receipt VOIDs what its own process measured: RFM's checks with FRL's differences, and the
    switch. ``r1`` is the same variant's R1 (R1 is checked against itself)."""
    why = []
    n, k, tokens = S["n_layers"], S["top_k"], S["tokens"]
    arm, draw = rec.get("arm"), rec.get("draw")
    if rec.get("schema") != "rfm-proc/1" or rec.get("stage") != "route" or arm not in ARM_DTYPE or draw not in (1, 2):
        return [f"not an rfm-proc/1 route receipt (arm {arm!r}, draw {draw!r})"]
    env = rec.get("env") or {}
    if env.get("E4B_INFER_GEMV") != "0":
        why.append(f"E4B_INFER_GEMV is {env.get('E4B_INFER_GEMV')!r}, not '0'")
    if env.get("E4B_REFERENCE_EXPERT_ORDER") not in (None, ""):
        why.append("E4B_REFERENCE_EXPERT_ORDER is set")
    if rec.get("reference_order_calls") != 0:
        why.append(f"the P67 order switch re-ordered {rec.get('reference_order_calls')} calls")
    if (env.get("allow_tf32"), env.get("float32_matmul_precision")) != (False, "highest") or (
            env.get("allow_tf32_at_receipt"), env.get("float32_matmul_precision_at_receipt")) != (False, "highest"):
        why.append("fp32 matmuls were allowed to run below full precision (TF32)")
    model = rec.get("model") or {}
    if (model.get("n_layers"), model.get("n_experts"), model.get("top_k")) != (n, S["n_experts"], k):
        why.append(f"model shape {model.get('n_layers')}/{model.get('n_experts')}/{model.get('top_k')}")
    if model.get("snapshot") != S["revision"]:
        why.append(f"snapshot {model.get('snapshot')!r} is not the pinned revision")
    if rec.get("family") != S["block"]:
        why.append(f"its family block is {rec.get('family')!r}, not {S['block']!r}")
    fx = rec.get("fixture") or {}
    if fx.get("ds_sha256") != DS_SHA256:
        why.append(f"dataset sha256 {fx.get('ds_sha256')!r} is not the registered one")
    if (fx.get("batch"), fx.get("seq")) != (S["batch"], SEQ):
        why.append(f"fixture {fx.get('batch')} x {fx.get('seq')}, not {S['batch']} x {SEQ}")
    ab = rec.get("arm_binding") or {}
    if ab.get("compute_dtypes") != [ARM_DTYPE[arm]] * n:
        why.append(f"not every expert base held arm {arm}'s {ARM_DTYPE[arm]}")
    if ab.get("switched") != (n if arm == "C" else 0):
        why.append(f"{ab.get('switched')} expert bases switched")
    try:
        rows = {name: _rows(rec, name, n) for name in PASSES}
        ref = _rows(r1, "full", n)
    except ValueError as exc:
        return why + [str(exc)]
    calls = rec.get("project_calls") or {}
    want_key = f"{ARM_DTYPE[arm]}|{ARM_DTYPE[arm]}"
    for name in PASSES:
        if (rec.get("injected") or {}).get(name) != S["injected"][name]:
            why.append(f"pass {name}: injected layers {(rec.get('injected') or {}).get(name)}")
        per_layer = calls.get(name)
        if not isinstance(per_layer, list) or len(per_layer) != n:
            why.append(f"pass {name}: no _project counts")
            continue
        for la, row in enumerate(rows[name]):
            if row.get("logits_dtype") != LOGITS_DTYPE[variant]:
                why.append(f"pass {name} L{la}: router logits are {row.get('logits_dtype')}, not {variant}")
                break
            try:
                n_hit = len(set(bytes.fromhex(row["sets_hex"])))
                sets_of(row["sets_hex"], k, tokens)
            except (KeyError, ValueError) as exc:
                why.append(f"pass {name} L{la}: {exc}")
                break
            if per_layer[la] != {want_key: 2 * n_hit}:
                why.append(f"pass {name} L{la}: _project calls {per_layer[la]}, not {{{want_key!r}: {2 * n_hit}}}")
                break
        if arm == "R":                    # arm R's comparisons are the repeat's (RFM's P3), never a binding failure
            continue
        for la in sorted(set(S["injected"][name]) | {0}):
            mine, theirs = rows[name][la], ref[la]
            if (mine.get("sets_hex"), mine.get("logits_sha256")) != (theirs.get("sets_hex"), theirs.get("logits_sha256")):
                why.append(f"pass {name} L{la}: an injected or layer-0 router differs from R1's full pass")
                break
    a, b = rows["local0"][1], rows["full"][1]
    if arm == "C" and (a.get("sets_hex"), a.get("logits_sha256")) != (b.get("sets_hex"), b.get("logits_sha256")):
        why.append("layer 1 of local pass 0 differs from layer 1 of the full pass (the same computation)")
    if rec is not r1:
        if rec.get("r1_files") != r1.get("r1_files"):
            why.append("R1's work files are not the ones R1 wrote")
    else:
        files = rec.get("r1_files") or {}
        if sorted(files) != ["inputs_R1.pt", "logits_R1.pt"] or not all(
                isinstance(v, str) and len(v) == 64 for v in files.values()):
            why.append("R1 records no hash for its two work files")
        why += _margin_binding(rec, S, variant)
    why += switch_binding(rec.get("frl"), S, variant, [len(PASSES)] * n)
    why += copies_binding(rec.get("frl"), "a", S["family"])
    return why


def _margin_binding(r1, S, variant):
    rows, n, tokens = r1.get("margins"), S["n_layers"], S["tokens"]
    if not isinstance(rows, list) or len(rows) != n:
        return [f"R1 carries no margins for {n} layers"]
    for la, row in enumerate(rows):
        try:
            lk, lk1 = floats_of(row["l8_hex"], tokens), floats_of(row["l9_hex"], tokens)
            pk, pk1, sm = (floats_of(row[f], tokens) for f in ("p8_hex", "p9_hex", "s_margin_hex"))
        except (KeyError, ValueError) as exc:
            return [f"R1 margins L{la}: {exc}"]
        if not all(math.isfinite(v) for v in lk + lk1 + pk + pk1 + sm):
            return [f"R1 margins L{la}: a value is not finite"]
        if variant == "bf16" and not all(is_bf16(v) for v in lk + lk1):     # under bf16 only (FRL-PREREG.md)
            return [f"R1 margins L{la}: l(k) or l(k+1) is not a bf16 value"]
        if any(x < y for x, y in zip(lk, lk1)) or any(x < y for x, y in zip(pk, pk1)):
            return [f"R1 margins L{la}: the k-th score is below the (k+1)-th"]
    return []


def _decile_of(keys, tokens):
    order = sorted(range(tokens), key=lambda t: (keys[t], t))
    dec = [0] * tokens
    for rank, t in enumerate(order):
        dec[t] = rank * 10 // tokens
    return dec


def _analysis(r1, c1, S):
    """RFM's counts for one variant: accumulated and local flips per layer, their deciles of R1's fp32-recomputed margin,
    their margin in bf16 ulps, the ties."""
    n, k, tokens = S["n_layers"], S["top_k"], S["tokens"]
    ref = [sets_of(row["sets_hex"], k, tokens) for row in _rows(r1, "full", n)]
    cfull = [sets_of(row["sets_hex"], k, tokens) for row in _rows(c1, "full", n)]
    cloc = {name: _rows(c1, name, n) for name in ("local0", "local1")}
    a = {"acc": [0] * n, "local": [0] * n, "ties": [0] * n, "local_by_decile": [], "acc_by_decile": [],
         "local_by_ulp_bin": [{label: 0 for _e, label in ULP_BINS} for _ in range(n)],
         "ulp_bins": {label: {"decisions": 0, "local": 0, "acc": 0} for _e, label in ULP_BINS},
         "pooled": {"local": {"d10": 0, "le4ulp": 0, "n": 0}, "acc": {"d10": 0, "le4ulp": 0, "n": 0}}}
    for la in range(n):
        mrow = r1["margins"][la]
        lk, lk1 = floats_of(mrow["l8_hex"], tokens), floats_of(mrow["l9_hex"], tokens)
        dec = _decile_of(floats_of(mrow["s_margin_hex"], tokens), tokens)
        mu = [margin_ulps(x, y) for x, y in zip(lk, lk1)]
        local = sets_of(cloc[local_pass(la)][la]["sets_hex"], k, tokens) if la >= 1 else None
        by_l, by_a = [0] * 10, [0] * 10
        for t in range(tokens):
            m, u = mu[t]
            a["ties"][la] += m == 0
            if la >= 1:
                a["ulp_bins"][_ulp_bin(u)]["decisions"] += 1
            for kind, got in (("acc", cfull[la][t]), ("local", local[t] if local is not None else None)):
                if got is None or got == ref[la][t]:
                    continue
                a[kind][la] += 1
                (by_l if kind == "local" else by_a)[dec[t]] += 1
                if la >= 1:
                    pool = a["pooled"][kind]
                    pool["n"] += 1
                    pool["d10"] += dec[t] == 0
                    pool["le4ulp"] += u <= 4
                    a["ulp_bins"][_ulp_bin(u)][kind] += 1
                    if kind == "local":
                        a["local_by_ulp_bin"][la][_ulp_bin(u)] += 1
        a["local_by_decile"].append(by_l)
        a["acc_by_decile"].append(by_a)
    a["local_flips"] = sum(a["local"][1:])                 # layers 1 to N-1: RFM's P2 count, P1's n
    a["acc_flips"] = sum(a["acc"][1:])
    a["tie_share"] = sum(a["ties"]) / (n * tokens)
    return a


def _paired(r1, c1, S):
    """P3's paired diagnostic, on the bf16 processes' own hidden states: each local decision (layers 1 to N-1) flipped by
    the bf16 decision, by the fp32 shadow's, by both. None when a row has no shadow sets."""
    n, k, tokens = S["n_layers"], S["top_k"], S["tokens"]
    try:
        ref = _rows(r1, "full", n)
        out = {"both": [0] * n, "bf16_only": [0] * n, "fp32_only": [0] * n}
        for la in range(1, n):
            loc = _rows(c1, local_pass(la), n)[la]
            rb, rs = sets_of(ref[la]["sets_hex"], k, tokens), sets_of(ref[la]["shadow_sets_hex"], k, tokens)
            lb, ls = sets_of(loc["sets_hex"], k, tokens), sets_of(loc["shadow_sets_hex"], k, tokens)
            for t in range(tokens):
                fb, fs = lb[t] != rb[t], ls[t] != rs[t]
                key = "both" if fb and fs else "bf16_only" if fb else "fp32_only" if fs else None
                if key:
                    out[key][la] += 1
    except (KeyError, ValueError):
        return None
    out["pooled"] = {key: sum(v) for key, v in out.items()}
    return out


def _route_variant(procs, S, v, extra):
    """One router variant of a routes box, read as RFM reads a run: binding, the repeats, the counts. ``extra`` holds
    the box-wide reasons (token ids, versions) a process does not bind."""
    variant = VARIANT[v]
    r1 = procs.get(("R", 1, v))
    res = {"variant": variant, "notes": [], "status": None, "analysis": None, "paired": None, "binds": {}}
    if r1 is None:
        res["notes"].append(f"R1{v}: the receipt is missing")
        res["status"] = "VOID"
        return res
    for arm, draw in (("R", 1), ("C", 1), ("R", 2), ("C", 2)):
        rec = procs.get((arm, draw, v))
        if rec is None:
            res["binds"][f"{arm}{draw}"] = ["the receipt is missing"]
        else:
            res["binds"][f"{arm}{draw}"] = route_binding(rec, r1, S, variant) + extra.get((arm, draw, v), [])
    for who, reasons in res["binds"].items():
        res["notes"] += [f"{who}{v}: {w}" for w in reasons]
    if res["binds"]["R1"]:
        res["status"] = "VOID"
        return res
    n = S["n_layers"]
    ref_full = _rows(r1, "full", n)
    diff = {f"R1/{p}": _same_pass(_rows(r1, p, n), ref_full) for p in ("local0", "local1")}
    r2_reads = not res["binds"]["R2"]
    if r2_reads:
        diff.update({f"R2/{p}": _same_pass(_rows(procs[("R", 2, v)], p, n), ref_full) for p in PASSES})
    res["repeat_layers_differing"] = {key: val for key, val in diff.items() if val}
    repeats = r2_reads and not any(diff.values())
    if not repeats:
        res["notes"].append(f"{variant}: R2 does not repeat R1 (sets and logit bytes)" if r2_reads
                            else f"{variant}: R2 does not bind, so the repeat is not read")
    c1_reads = not res["binds"]["C1"]
    if c1_reads and repeats:
        res["analysis"] = _analysis(r1, procs[("C", 1, v)], S)
        if variant == "bf16":
            res["paired"] = _paired(r1, procs[("C", 1, v)], S)
    if not repeats or not c1_reads or res["binds"]["C2"]:
        res["status"] = "VOID"
        return res
    c1, c2 = procs[("C", 1, v)], procs[("C", 2, v)]
    c_diff = {p: _same_pass(_rows(c2, p, n), _rows(c1, p, n)) for p in PASSES}
    res["c_layers_differing"] = {key: val for key, val in c_diff.items() if val}
    res["status"] = "C_NOT_REPEATING" if any(c_diff.values()) else "BINDS"
    if res["status"] == "C_NOT_REPEATING":
        res["notes"].append(f"{variant}: C2 does not repeat C1")
    return res


def _family_text_of(run_dir, env_name):
    path = Path(run_dir) / env_name
    if not path.is_file():
        return None
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return f"<{env_name} is not UTF-8>\n"


def load_routes(run_dir):
    """{(arm, draw, variant tag): receipt} from <run dir>/receipts/route_<arm>_<draw>_<b|f>.json."""
    procs = {}
    for path in sorted((Path(run_dir) / "receipts").glob("route_*.json")):
        m = re.fullmatch(r"route_([RC])_([12])_([bf])\.json", path.name)
        if m:
            procs[(m.group(1), int(m.group(2)), m.group(3))] = json.loads(path.read_text())
    return procs


def _gpu_of(procs):
    names = sorted({rec.get("gpu") for rec in procs.values() if isinstance(rec.get("gpu"), str)})
    return names[0] if len(names) == 1 else None


def reduce_routes(procs, family_text=None):
    """One routes box: {(arm, draw, variant tag): receipt} and its staged rfm_family.env (None: Qwen3-30B-A3B)."""
    doc = {"schema": "frl-routes-verdict/1", "part": "a", "family": None, "verdicts": {}, "numbers": {},
           "run_void": [], "variants": {}, "tables": {}, "licence": []}
    if family_text is not None:
        fam = _table("rfm_family", "routes")
        try:
            family = fam.parse(family_text)
        except ValueError as exc:
            doc["verdicts"] = {"P1": "VOID", "P2": "VOID", "P3": "VOID"}
            doc["run_void"].append(f"the staged rfm_family.env is refused: {exc}")
            doc["licence"] = [LICENCE["VOID"]]
            return doc
        S = routes_shape(family, fam)
    else:
        S = routes_shape()
    doc["family"], doc["model"], doc["gpu"] = S["family"], S["model"], _gpu_of(procs)
    # one box: the same token ids and the same versions in all eight processes (FRL-PREREG.md, the reducer's list),
    # read against R1b's (R1f's when R1b is missing); a process that differs does not bind
    extra = {}
    first = procs.get(("R", 1, "b")) or procs.get(("R", 1, "f"))
    for key, rec in sorted(procs.items()):
        if first is None:
            break
        if (rec.get("fixture") or {}).get("token_ids_sha256") != (first.get("fixture") or {}).get("token_ids_sha256"):
            extra.setdefault(key, []).append("its token ids are not the box's")
        if rec.get("versions") != first.get("versions"):
            extra.setdefault(key, []).append("its versions block is not the box's")
    res = {v: _route_variant(procs, S, v, extra) for v in "bf"}
    for v in "bf":
        r = res[v]
        doc["run_void"] += r["notes"]
        doc["variants"][VARIANT[v]] = {"status": r["status"], "repeat_layers_differing": r.get("repeat_layers_differing"),
                                       "c_layers_differing": r.get("c_layers_differing")}
    # P1
    statuses = {res[v]["status"] for v in "bf"}
    if "VOID" in statuses:
        p1v, p1n = "VOID", {}
    elif "C_NOT_REPEATING" in statuses:
        p1v, p1n = "UNTESTED", {"why": "C2 does not repeat C1"}
    else:
        p1v, p1n = p1(res["f"]["analysis"]["local_flips"], res["b"]["analysis"]["local_flips"])
    # P2: accumulated flips under each router, by layer and pooled
    p2 = {}
    for v in "bf":
        a = res[v]["analysis"]
        p2[VARIANT[v]] = ({"verdict": "VOID"} if a is None else
                          {"verdict": "REPORTED", "by_layer": a["acc"], "pooled_1_to_last": a["acc_flips"],
                           "pooled_all": sum(a["acc"])})
    # P3: the paired diagnostic (bf16 processes), the fp32 router's local flips by margin, layer and ulp bin, the ties
    p3 = {"paired": res["b"]["paired"], "margins": {}, "ties": {}}
    for v in "bf":
        a = res[v]["analysis"]
        if a is not None:
            p3["margins"][VARIANT[v]] = {"local_by_layer": a["local"], "local_by_decile": a["local_by_decile"],
                                         "local_by_ulp_bin": a["local_by_ulp_bin"], "ulp_bins": a["ulp_bins"],
                                         "pooled": a["pooled"]}
            p3["ties"][VARIANT[v]] = {"by_layer": a["ties"], "share": a["tie_share"]}
    p3_ok = p3["paired"] is not None and len(p3["margins"]) == 2
    doc["verdicts"] = {"P1": p1v, "P2": worst_reported(x["verdict"] for x in p2.values()),
                       "P3": "REPORTED" if p3_ok else "VOID"}
    doc["numbers"] = {"P1": p1n, "P2": p2, "local_flips": {VARIANT[v]: (res[v]["analysis"] or {}).get("local_flips")
                                                           for v in "bf"}}
    doc["tables"] = {"P3": p3, "decile_n": S["decile_n"], "tokens": S["tokens"]}
    doc["licence"] = [_p1_licence(p1v, S["model"], doc["gpu"])]
    return doc


def worst_reported(verdicts):
    return "REPORTED" if all(v == "REPORTED" for v in verdicts) else "VOID"


LICENCE = {
    "P1 HELD": "On {model} and {card}, at that fixture, fp32 router logits remove at least half of the local route flips "
               "that bf16 logits produce; a later pull request may cite it when proposing an fp32 router. Not licensed: "
               "any default change; other families, fixtures or cards; training quality; a claim about why.",
    "P1 FALSIFIED": "fp32 router logits do not remove most local flips on {model} and {card}. Not licensed: a claim about "
                    "which rounding drives them.",
    "(b) HELD": "On Mixtral-8x7B, with fp32 router logits, over 8 steps on random token ids, the two gather orders agree "
                "within HTG's bar on both cards; the two cards agree within 0.05, and both gaps shrink to at most a third. "
                "Not licensed: longer training, other families, placements or fixtures, a claim that it trains better, a "
                "claim about why.",
    "P5 HELD on one box": "On {card}, the two gather orders' gap shrinks at least three times to within HTG's bar with fp32 "
                          "router logits, over 8 steps on random token ids. Not licensed: the same on the other card; "
                          "anything P6 covers.",
    "(b) FALSIFIED": "fp32 router logits do not bring that divergence under the bars. No mechanism is licensed by this "
                     "alone; P8's route counts are descriptions. Not licensed: a defect claim; a claim that routing is or "
                     "is not the amplifier.",
    "P7": "The measured cost of the switch on {card} and that arm. Not licensed: any other path, placement or size.",
    "VOID": "Nothing is licensed by an UNTESTED or VOID verdict. One re-ask may be registered by amendment, naming the "
            "cause.",
}


def _p1_licence(verdict, model, card):
    key = f"P1 {verdict}"
    if key in LICENCE:
        return LICENCE[key].format(model=model, card=card or "this box's card")
    return LICENCE["VOID"]


# --------------------------------------------------------------------------- #
# part (b): the step stage
# --------------------------------------------------------------------------- #

def load_steps(run_dir):
    """{(arm, variant tag, seed, draw): receipt} from <run dir>/receipts/step_<arm>_<b|f>_<seed>_<draw>.json."""
    procs = {}
    for path in sorted((Path(run_dir) / "receipts").glob("step_*.json")):
        m = re.fullmatch(r"step_([RT])_([bf])_(\d+)_([12])\.json", path.name)
        if m:
            procs[(m.group(1), m.group(2), int(m.group(3)), int(m.group(4)))] = json.loads(path.read_text())
    return procs


def _finite(xs, n):
    return isinstance(xs, list) and len(xs) == n and all(isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


def step_binding(rec, key, block, n_modules):
    """Reasons a step receipt VOIDs what its own process measured: HTG's step binding (every module called, the arm's
    gather), the family, the fixture and seed its name says, the switch, and FRL's step records."""
    arm, v, seed, draw = key
    variant = VARIANT[v]
    flag = dict(STEP_ARMS)[arm]
    why = []
    if (rec.get("schema"), rec.get("stage"), rec.get("arm"), rec.get("placement"), rec.get("draw")) != (
            "htg-proc/1", "step", arm, "A", draw):
        return [f"not the htg-proc/1 step receipt its name says ({rec.get('stage')!r}, arm {rec.get('arm')!r}, "
                f"placement {rec.get('placement')!r}, draw {rec.get('draw')!r})"]
    if rec.get("flag_at_enable") != flag or rec.get("stats_gather") != [flag]:
        why.append(f"flag {rec.get('flag_at_enable')!r} is not arm {arm}'s")
    if rec.get("enable_count") != n_modules or rec.get("n_layers") != n_modules:
        why.append(f"enable count {rec.get('enable_count')} is not {n_modules}")
    counters = rec.get("counters") or []
    if len(counters) != n_modules:
        why.append(f"{len(counters)} counter rows, not {n_modules}")
    for i, pair in enumerate(counters):
        calls, tok = pair
        if arm == "T" and calls != tok:
            why.append(f"module {i}: {tok} composed-index calls of {calls}")
            break
        if arm == "R" and tok != 0:
            why.append(f"module {i}: arm R took the composed index {tok} times")
            break
        if calls == 0:
            why.append(f"module {i} was never called")
            break
    if rec.get("family") != block:
        why.append(f"its family block is {rec.get('family')!r}, not mixtral's")
    if rec.get("fixture") != {"batch": STEP_BATCH, "seq": STEP_SEQ, "seed": seed}:
        why.append(f"fixture {rec.get('fixture')}, not {STEP_BATCH} x {STEP_SEQ} at seed {seed}")
    if not _finite(rec.get("losses"), N_STEPS) or not _finite(rec.get("step_s"), N_STEPS):
        why.append(f"not {N_STEPS} finite losses and step times")
    if not isinstance(rec.get("peak_allocated_bytes"), int):
        why.append("no training-phase peak")
    frl = rec.get("frl") or {}
    if frl.get("seed") != seed:
        why.append(f"the step's seed is {frl.get('seed')!r}, not {seed}")
    env = frl.get("env") or {}
    if env.get("E4B_TRAIN_DETERMINISTIC") not in (None, "", "0") or env.get("E4B_HYBRID_TRAIN_GATHER") != flag:
        why.append("the environment is not HTG's (no deterministic mode, the arm's gather)")
    shas = frl.get("adapter_sha256")
    if not isinstance(shas, list) or len(shas) != 4 * n_modules or not all(
            isinstance(s, list) and len(s) == 2 and isinstance(s[1], str) and len(s[1]) == 64 for s in shas):
        why.append("no sha256 for every adapter tensor after the re-init")
    gc = frl.get("gate_calls")
    if not isinstance(gc, list) or len(gc) != n_modules or not all(isinstance(c, int) and c > 0 for c in gc):
        why.append("the gate hook saw no router call at some layer")
        gc = [0] * n_modules
    if frl.get("gate_logits_dtypes") != [[LOGITS_DTYPE[variant]]] * n_modules:
        why.append(f"the gate's logits are not {variant} at every layer")
    sets = frl.get("top_k_sets")
    k = (block or {}).get("top_k", 2)
    if not isinstance(sets, list) or len(sets) != N_STEPS or not all(
            isinstance(s, list) and len(s) == n_modules and all(
                isinstance(h, str) and len(h) == 2 * STEP_BATCH * STEP_SEQ * k for h in s) for s in sets):
        why.append(f"not {N_STEPS} steps of top-{k} sets at {n_modules} layers")
    S = {"n_layers": n_modules, "stock_weights": STOCK_WEIGHTS[STEP_FAMILY],
         "router": "transformers.models.mixtral.modeling_mixtral:MixtralTopKRouter"}
    why += switch_binding(frl, S, variant, gc)
    why += copies_binding(frl, "b", STEP_FAMILY)
    return why


def _gap(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def _set_diffs(a_hex, b_hex, k):
    """Decisions (token x layer) whose top-k set differs between two processes' records of one step."""
    n = 0
    for ha, hb in zip(a_hex, b_hex):
        ba, bb = bytes.fromhex(ha), bytes.fromhex(hb)
        n += sum(ba[i:i + k] != bb[i:i + k] for i in range(0, len(ba), k))
    return n


def reduce_steps(procs, family_text):
    """One steps box: {(arm, variant tag, seed, draw): receipt} and its staged htg_family.env."""
    doc = {"schema": "frl-steps-verdict/1", "part": "b", "verdicts": {}, "numbers": {}, "run_void": [], "licence": [],
           "binds": {}, "seeds": {}}
    fam = _table("htg_family", "steps")
    family = None
    if family_text is None:
        doc["run_void"].append("FRL's step stage reads Mixtral-8x7B: the run stages no htg_family.env")
    else:
        try:
            family = fam.parse(family_text)
        except ValueError as exc:
            doc["run_void"].append(f"the staged htg_family.env is refused: {exc}")
        if family not in (None, STEP_FAMILY):
            doc["run_void"].append(f"FRL's step stage reads Mixtral-8x7B: the run stages {family}")
    if family != STEP_FAMILY:
        doc["verdicts"] = {"P5": "VOID", "P7": "VOID", "P8": "VOID"}
        doc["licence"] = [LICENCE["VOID"]]
        return doc
    row = fam.FAMILIES[STEP_FAMILY]
    block, n_mod, k = fam.expected_block(STEP_FAMILY), row["layers"], row["top_k"]
    doc["gpu"] = _gpu_of(procs)
    binds = {}
    for key in STEP_PROCS:
        rec = procs.get(key)
        binds[key] = ["the receipt is missing"] if rec is None else step_binding(rec, key, block, n_mod)
    first = procs.get(STEP_PROCS[0])
    for key, rec in procs.items():
        if key in binds and first is not None and rec.get("versions") != first.get("versions"):
            binds[key].append("its versions block is not the box's")
    # the adapters after the re-init, and the token ids: one per seed, in every process of that seed
    seed_hash = {}
    for s in STEP_SEEDS:
        keys = [key for key in STEP_PROCS if key[2] == s and procs.get(key) is not None]
        hashes = {json.dumps((procs[key].get("frl") or {}).get("adapter_sha256")) for key in keys}
        tokens = {(procs[key].get("frl") or {}).get("token_ids_sha256") for key in keys}
        if len(hashes) > 1 or len(tokens) > 1:
            for key in keys:
                binds[key].append(f"seed {s}'s processes re-initialised different adapters or read different ids")
        seed_hash[s] = json.loads(hashes.pop()) if len(hashes) == 1 else None
    for key in STEP_PROCS:
        if binds[key]:
            doc["run_void"] += [f"step {key[0]}{key[1]} seed {key[2]} draw {key[3]}: {w}" for w in binds[key]]
    ok = {key for key in STEP_PROCS if not binds[key]}
    doc["binds"] = {f"{a}{v}_{s}_{d}": not binds[(a, v, s, d)] for (a, v, s, d) in STEP_PROCS}
    doc["seeds"] = {str(s): {"adapter_sha256": seed_hash[s]} for s in STEP_SEEDS}
    loss = {key: procs[key]["losses"] for key in ok}

    # the repeat: seed 1689's second draw against its first, per arm (R, T) and router
    repeat = {}
    for arm, _flag in STEP_ARMS:
        for v in "bf":
            k1, k2 = (arm, v, REPEAT_SEED, 1), (arm, v, REPEAT_SEED, 2)
            if k1 not in ok or k2 not in ok:
                repeat[(arm, v)] = "VOID"
            else:
                repeat[(arm, v)] = "REPEATS" if _gap(loss[k1], loss[k2]) <= REPEAT_BAR else "DOES_NOT_REPEAT"
    doc["numbers"]["repeat"] = {f"{a}{v}": r for (a, v), r in repeat.items()}
    doc["numbers"]["repeat_gap"] = {f"{a}{v}": _gap(loss[(a, v, REPEAT_SEED, 1)], loss[(a, v, REPEAT_SEED, 2)])
                                    for (a, v) in repeat if repeat[(a, v)] != "VOID"}

    # P5: gather order, per box
    need = [(arm, v, s, 1) for s in STEP_SEEDS for v in "bf" for arm in "RT"]
    g = {v: {s: _gap(loss[("T", v, s, 1)], loss[("R", v, s, 1)]) for s in STEP_SEEDS
             if ("T", v, s, 1) in ok and ("R", v, s, 1) in ok} for v in "bf"}
    p5n = {"g_b": {str(s): x for s, x in g["b"].items()}, "g_f": {str(s): x for s, x in g["f"].items()}}
    if any(key not in ok for key in need) or "VOID" in repeat.values():
        p5 = "VOID"
    else:
        p5n.update(G_b=_median(g["b"].values()), G_f=_median(g["f"].values()))
        p5n["tested"] = p5n["G_b"] >= P5_GATE
        if "DOES_NOT_REPEAT" in repeat.values():
            p5 = "UNTESTED"
            p5n["why"] = "an arm does not repeat its first draw"
        elif not p5n["tested"]:
            p5 = "UNTESTED"
        else:
            p5 = "HELD" if p5n["G_f"] <= P5_BAR else "FALSIFIED"

    # P7: cost, per arm, over every seed and draw
    p7n = {}
    if len(ok) != len(STEP_PROCS):
        p7 = "VOID"
    else:
        held = True
        for arm, _flag in STEP_ARMS:
            t = {v: [x for key in STEP_PROCS if key[0] == arm and key[1] == v for x in procs[key]["step_s"]] for v in "bf"}
            m = {v: max(procs[key]["peak_allocated_bytes"] for key in STEP_PROCS if key[0] == arm and key[1] == v)
                 for v in "bf"}
            speed = _median(t["f"]) <= P7_SPEED * _median(t["b"])
            memory = m["f"] - m["b"] <= P7_MEMORY
            p7n[arm] = {"median_step_s_bf16": _median(t["b"]), "median_step_s_fp32": _median(t["f"]),
                        "speed_ratio": _median(t["f"]) / _median(t["b"]), "speed_holds": speed,
                        "peak_bf16": m["b"], "peak_fp32": m["f"], "peak_over_bytes": m["f"] - m["b"],
                        "memory_holds": memory}
            held = held and speed and memory
        p7 = "HELD" if held else "FALSIFIED"

    # P8, this box: every process's losses; per seed, step and router, the decisions whose top-2 set differs T vs R
    p8 = {"losses": {f"{a}{v}_{s}_{d}": procs[(a, v, s, d)]["losses"] for (a, v, s, d) in STEP_PROCS
                     if (a, v, s, d) in ok},
          "t_vs_r": {}}
    for s in STEP_SEEDS:
        for v in "bf":
            kr, kt = ("R", v, s, 1), ("T", v, s, 1)
            if kr in ok and kt in ok:
                p8["t_vs_r"][f"{VARIANT[v]}_{s}"] = [
                    _set_diffs(procs[kt]["frl"]["top_k_sets"][i], procs[kr]["frl"]["top_k_sets"][i], k)
                    for i in range(N_STEPS)]
    doc["verdicts"] = {"P5": p5, "P7": p7, "P8": "REPORTED" if p8["losses"] else "VOID"}
    doc["numbers"].update(P5=p5n, P7=p7n, P8=p8)
    if p5 == "HELD":
        doc["licence"].append(LICENCE["P5 HELD on one box"].format(card=doc["gpu"] or "this box's card"))
    if p7 in ("HELD", "FALSIFIED"):
        doc["licence"].append(LICENCE["P7"].format(card=doc["gpu"] or "this box's card"))
    if p5 in ("UNTESTED", "VOID") or p7 == "VOID":
        doc["licence"].append(LICENCE["VOID"])
    return doc


# --------------------------------------------------------------------------- #
# the lane: P4, P6, P8 across the cards, and the answers
# --------------------------------------------------------------------------- #

def _p4(boxes):
    """The share of R1's full-pass top-k sets that agree across the two Qwen3-30B-A3B cards, under each router."""
    out = {}
    a, b = (boxes.get(name) for name in QWEN3_BOXES)
    if a is None or b is None:
        return "VOID", {"why": "a Qwen3-30B-A3B box is missing"}
    S = routes_shape()
    for v in "bf":
        r1a, r1b = a["procs"].get(("R", 1, v)), b["procs"].get(("R", 1, v))
        if r1a is None or r1b is None or route_binding(r1a, r1a, S, VARIANT[v]) or route_binding(r1b, r1b, S,
                                                                                                 VARIANT[v]):
            out[VARIANT[v]] = None
            continue
        if r1a["fixture"].get("token_ids_sha256") != r1b["fixture"].get("token_ids_sha256"):
            out[VARIANT[v]] = None
            continue
        agree = total = 0
        for ra, rb in zip(_rows(r1a, "full", S["n_layers"]), _rows(r1b, "full", S["n_layers"])):
            sa, sb = sets_of(ra["sets_hex"], S["top_k"], S["tokens"]), sets_of(rb["sets_hex"], S["top_k"], S["tokens"])
            agree += sum(x == y for x, y in zip(sa, sb))
            total += len(sa)
        out[VARIANT[v]] = {"agree": agree, "decisions": total, "share": agree / total}
    return ("REPORTED" if all(out.values()) else "VOID"), out


def _p6(steps):
    """Across the two cards: per arm, router and matching seed, the largest gap over the 8 steps between the cards'
    first draws; C its median over the seeds whose adapter hashes match across the boxes."""
    a, b = (steps.get(name) for name in STEP_BOXES)
    if a is None or b is None:
        return "VOID", {"why": "a steps box is missing"}, []
    da, db = a["doc"], b["doc"]
    if "binds" not in da or "binds" not in db or not da["binds"] or not db["binds"]:
        return "VOID", {"why": "a steps box did not read"}, []
    matching = [s for s in STEP_SEEDS if da["seeds"][str(s)]["adapter_sha256"] is not None
                and da["seeds"][str(s)]["adapter_sha256"] == db["seeds"][str(s)]["adapter_sha256"]]
    nums = {"matching_seeds": matching, "arms": {}}
    cells = []
    for arm, _flag in STEP_ARMS:
        cell = {"C": {}}
        reps = [d["numbers"]["repeat"][f"{arm}{v}"] for d in (da, db) for v in "bf"]
        need = [d["binds"][f"{arm}{v}_{s}_1"] for d in (da, db) for v in "bf" for s in matching]
        if not all(need) or "VOID" in reps:
            cell["verdict"] = "VOID"
        else:
            for v in "bf":
                cs = {s: _gap(a["procs"][(arm, v, s, 1)]["losses"], b["procs"][(arm, v, s, 1)]["losses"])
                      for s in matching}
                cell["C"][VARIANT[v]] = {"c": {str(s): x for s, x in cs.items()},
                                         "median": _median(cs.values()) if len(cs) >= P6_MIN_SEEDS else None}
            c_b, c_f = (cell["C"][VARIANT[v]]["median"] for v in "bf")
            repeats = all(r == "REPEATS" for r in reps)
            cell["tested"] = c_b is not None and c_b >= P6_GATE and repeats
            if not cell["tested"]:
                cell["verdict"] = "UNTESTED"
            else:
                cell["verdict"] = "HELD" if c_f <= P6_BAR else "FALSIFIED"
        nums["arms"][arm] = cell
        cells.append(cell["verdict"])
    if "FALSIFIED" in cells:
        verdict = "FALSIFIED"
    elif "VOID" in cells:
        verdict = "VOID"
    elif "HELD" in cells:
        verdict = "HELD"
    else:
        verdict = "UNTESTED"
    return verdict, nums, matching


def reduce_lane(boxes):
    """boxes: {registered box name: run dir}. Every box is reduced as its own box script reduces it; then P4, P6 and
    P8's cross-card counts, and the lane's answers, read separately per part."""
    unknown = sorted(set(boxes) - set(ROUTE_BOXES) - set(STEP_BOXES))
    if unknown:
        raise ValueError(f"not a registered box: {unknown}")
    routes, steps, out = {}, {}, {"schema": "frl-lane/1", "boxes": {}, "answers": {}}
    for name, run_dir in sorted(boxes.items()):
        if name in ROUTE_BOXES:
            text = _family_text_of(run_dir, "rfm_family.env")
            procs = load_routes(run_dir)
            doc = reduce_routes(procs, text)
            want = ROUTE_BOXES[name]
            if doc.get("family") != want or (want is None) != (text is None):
                doc["verdicts"] = {p: "VOID" for p in doc["verdicts"]}
                doc["run_void"].append(f"{name} is registered for {want or 'Qwen3-30B-A3B'}; its run reads "
                                       f"{doc.get('family') or 'no family file'}")
            routes[name] = {"procs": procs, "doc": doc}
        else:
            procs = load_steps(run_dir)
            doc = reduce_steps(procs, _family_text_of(run_dir, "htg_family.env"))
            steps[name] = {"procs": procs, "doc": doc}
        out["boxes"][name] = {"verdicts": doc["verdicts"], "run_void": doc["run_void"]}
    p4v, p4n = _p4(routes)
    p6v, p6n, matching = _p6(steps)
    p8x = {}
    if len(steps) == 2:
        a, b = (steps[n] for n in STEP_BOXES)
        for s in matching:
            for v in "bf":
                for arm, _flag in STEP_ARMS:
                    key = (arm, v, s, 1)
                    if a["doc"]["binds"].get(f"{arm}{v}_{s}_1") and b["doc"]["binds"].get(f"{arm}{v}_{s}_1"):
                        p8x[f"{VARIANT[v]}_{arm}_{s}"] = [
                            _set_diffs(a["procs"][key]["frl"]["top_k_sets"][i], b["procs"][key]["frl"]["top_k_sets"][i],
                                       2) for i in range(N_STEPS)]
    out["P4"], out["P6"] = {"verdict": p4v, "numbers": p4n}, {"verdict": p6v, "numbers": p6n}
    out["P8_cross_card"] = {"verdict": "REPORTED" if p8x else "VOID", "counts": p8x}
    # (a): per family, P1 on its box; Qwen3-30B-A3B: HELD on both cards, FALSIFIED on either, else UNTESTED
    ans = {}
    for name, fam in ROUTE_BOXES.items():
        if fam is not None:
            ans[fam] = routes[name]["doc"]["verdicts"]["P1"] if name in routes else "VOID"
    q = [routes[n]["doc"]["verdicts"]["P1"] if n in routes else "VOID" for n in QWEN3_BOXES]
    ans["qwen3"] = "HELD" if q == ["HELD", "HELD"] else "FALSIFIED" if "FALSIFIED" in q else "UNTESTED"
    out["answers"]["a"] = ans
    p5 = [steps[n]["doc"]["verdicts"]["P5"] if n in steps else "VOID" for n in STEP_BOXES]
    if p5 == ["HELD", "HELD"] and p6v == "HELD":
        b_ans = "HELD"
    elif "FALSIFIED" in p5 or p6v == "FALSIFIED":
        b_ans = "FALSIFIED"
    else:
        b_ans = "UNTESTED"
    out["answers"]["b"] = b_ans
    out["answers"]["cost"] = {n: steps[n]["doc"]["verdicts"]["P7"] if n in steps else "VOID" for n in STEP_BOXES}
    out["licence"] = [LICENCE["(b) HELD"]] if b_ans == "HELD" else [LICENCE["(b) FALSIFIED"]] if (
        b_ans == "FALSIFIED") else [LICENCE["VOID"]]
    return out


# --------------------------------------------------------------------------- #
# the command line
# --------------------------------------------------------------------------- #

def reduce_box(run_dir):
    """One box's run directory, as its box script leaves it: a routes box or a steps box, by its receipts."""
    routes, steps = load_routes(run_dir), load_steps(run_dir)
    if steps and not routes:
        return reduce_steps(steps, _family_text_of(run_dir, "htg_family.env"))
    return reduce_routes(routes, _family_text_of(run_dir, "rfm_family.env"))


def main(argv):
    if len(argv) >= 2 and argv[1] == "--lane":
        args, out = argv[2:], None
        if "--out" in args:
            i = args.index("--out")
            out, args = args[i + 1], args[:i] + args[i + 2:]
        boxes = dict(a.split("=", 1) for a in args)
        doc = reduce_lane(boxes)
        text = json.dumps(doc, indent=1) + "\n"
        if out:
            Path(out).write_text(text)
        print("FRL_LANE " + json.dumps({"answers": doc["answers"], "P4": doc["P4"]["verdict"],
                                        "P6": doc["P6"]["verdict"]}))
        return 0
    if len(argv) != 2:
        print(__doc__)
        return 2
    doc = reduce_box(argv[1])
    (Path(argv[1]) / "frl_verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("FRL_VERDICT " + json.dumps({"part": doc["part"], "verdicts": doc["verdicts"],
                                       "void": doc["run_void"][:6]}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
