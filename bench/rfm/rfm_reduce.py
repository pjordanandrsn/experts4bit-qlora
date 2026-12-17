# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RFM's reducer (bench/rfm/RFM-PREREG.md and its Amendments 1 and 4, #2199): rfm-proc/1 receipts -> P1 .. P4 and what
they license.

Pure JSON in, JSON out: the standard library only (no torch, no numpy), so it runs anywhere and is tested on synthetic
receipts (tests/test_rfm_reduce.py) before a real one exists. Verdict words: HELD, FALSIFIED, UNTESTED, VOID; P4 is a
description and reads REPORTED or VOID.

    python bench/rfm/rfm_reduce.py <run dir>     # reads <run dir>/receipts/route_*.json, writes <run dir>/rfm_verdict.json

A receipt carries, per pass and layer, the router's top-8 sets as hex (8 sorted expert ids per token, one byte each) and the
sha256 of the router's bf16 logits; R1's also carries, per decision, l(8), l(9), p(8), p(9) and the fp32-recomputed margin as
little-endian float32 hex.

A run directory that holds a staged rfm_family.env is one of Amendment 4's families: its layers, experts, top-k, revision,
injected layers and P1's layer bar come from rfm_family.py's table (beside this file), every receipt must record that
family, and a file the table refuses VOIDs the run. Without the file, the registration's Qwen3-30B-A3B constants below hold.
"""
import importlib.util
import json
import math
import struct
import sys
from fractions import Fraction
from pathlib import Path

N_LAYERS, N_EXPERTS, TOP_K = 48, 128, 8
BATCH, SEQ = 8, 256
TOKENS = BATCH * SEQ                                   # 2,048 decisions per layer and pass
DECILE_N = 205                                         # ceil(0.1 x 2048): the bottom decile D10(L)
# Amendment 5: a run that stages rfm_fixture.env reads the first 4,096 ids (16 x 256). reduce_run sets BATCH and TOKENS for
# that run and restores these defaults after it, so every function below reads the run's token count; D10 is then
# ceil(0.1 x 4096) = 410 by the same rank * 10 // TOKENS rule. Without the file nothing here changes.
FIXTURE_BATCHES = {"RFM_BATCH=16": 16}
PREFIX_TOKENS = 2048
P1_RATIO_BAR = Fraction(1, 2)                          # local <= 0.5 x accumulated, pooled over layers 2 .. 47
P1_LAYERS_BAR = 42                                     # local < accumulated at >= 42 of the 46 layers 2 .. 47
P1_LAYERS = range(2, N_LAYERS)
P2_DECILE_BAR = Fraction(1, 2)                         # >= 0.50 of the local flips in their layer's D10
P2_ULPS = 4                                            # m <= 4 bf16 ulps ...
P2_ULP_BAR = Fraction(9, 10)                           # ... for >= 0.90 of the local flips
P2_MIN_FLIPS = 200                                     # fewer local flips: P2 UNTESTED
P2_RATE_RATIO = 5                                      # Amendment 1: flip rate within 4 ulps >= 5 x the rate beyond them
DS_SHA256 = "5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb"   # tp4_alpaca.py's ds_alpaca.json
QWEN_REV = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
ARM_DTYPE = {"R": "torch.bfloat16", "C": "torch.float32"}
PASSES = ("full", "local0", "local1")
INJECTED = {"full": [], "local0": list(range(0, N_LAYERS, 2)), "local1": list(range(1, N_LAYERS, 2))}
ULP_BINS = ((0, "0"), (1, "(0,1]"), (2, "(1,2]"), (4, "(2,4]"), (8, "(4,8]"), (16, "(8,16]"), (math.inf, ">16"))


def local_pass(layer):
    """The pass whose router at ``layer`` reads one layer of the arm applied to R1's input (layer >= 1)."""
    return "local0" if layer % 2 == 1 else "local1"


def family_table():
    """rfm_family.py beside this file (Amendment 4's table and its parser), loaded only for a run that stages a family."""
    spec = importlib.util.spec_from_file_location("rfm_family", Path(__file__).resolve().parent / "rfm_family.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def shape(name=None, fam=None):
    """The constants a run is read with: the registration's Qwen3-30B-A3B, or family ``name`` of the table ``fam``
    (rfm_family.py; Amendment 4: the same split and ranges for its depth, P1(b)'s four layers of slack kept)."""
    if name is None:
        return {"n_layers": N_LAYERS, "n_experts": N_EXPERTS, "top_k": TOP_K, "revision": QWEN_REV, "injected": INJECTED,
                "p1_layers": P1_LAYERS, "p1_layers_bar": P1_LAYERS_BAR, "family": None, "block": None}
    row = fam.FAMILIES[name]
    n = row["layers"]
    return {"n_layers": n, "n_experts": row["experts"], "top_k": row["top_k"], "revision": row["revision"],
            "injected": fam.injected(n), "p1_layers": range(2, n), "p1_layers_bar": fam.p1_layers_bar(n),
            "family": name, "model": row["model"], "block": fam.expected_block(name)}


DEFAULT = shape()


# --------------------------------------------------------------------------- #
# decoding
# --------------------------------------------------------------------------- #

def sets_of(hexstr, k=TOP_K):
    """The 2,048 top-k sets of one layer, each as the k bytes of its sorted expert ids."""
    b = bytes.fromhex(hexstr)
    if len(b) != TOKENS * k:
        raise ValueError(f"{len(b)} bytes of sets, not {TOKENS * k}")
    return [b[i * k:(i + 1) * k] for i in range(TOKENS)]


def floats_of(hexstr):
    b = bytes.fromhex(hexstr)
    if len(b) != 4 * TOKENS:
        raise ValueError(f"{len(b)} bytes of float32, not {4 * TOKENS}")
    return list(struct.unpack(f"<{TOKENS}f", b))


def is_bf16(x):
    """Whether a float32 value is exactly a bfloat16 value (its low 16 bits are zero)."""
    return (struct.unpack("<I", struct.pack("<f", x))[0] & 0xFFFF) == 0


def spacing(v):
    """The bf16 spacing at ``v``: 2^(floor(log2 |v|) - 7), bf16 having 8 significant bits."""
    if v == 0:
        return 2.0 ** -133                               # the subnormal step; a zero logit is never a real boundary
    _m, e = math.frexp(abs(v))                         # |v| in [2^(e-1), 2^e)
    return 2.0 ** (e - 8)


def margin_ulps(l8, l9):
    """(m, m in ulps): the exact gap of two bf16 values (fp64) and that gap over the larger of their two spacings."""
    m = float(l8) - float(l9)
    return m, m / max(spacing(l8), spacing(l9))


# --------------------------------------------------------------------------- #
# binding
# --------------------------------------------------------------------------- #

def _rows(rec, name, n=N_LAYERS):
    rows = (rec.get("passes") or {}).get(name)
    if not isinstance(rows, list) or len(rows) != n:
        raise ValueError(f"pass {name}: not {n} layer rows")
    return rows


def _distinct(hexstr):
    return len(set(bytes.fromhex(hexstr)))


def binding(rec, r1, S=DEFAULT):
    """Reasons this process's receipt VOIDs what it measured; empty when it binds. ``r1`` is R1's receipt (the reference
    for the injection checks); R1 is checked against itself. ``S`` is the run's constants (``shape``): a family run's
    receipts must each carry the table's family block (Amendment 4), and a registration run's none."""
    why = []
    n, k = S["n_layers"], S["top_k"]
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
    if rec.get("family") != S["block"]:              # Amendment 4: the staged family, as the table has it, or none
        why.append(f"its family block is {rec.get('family')!r}, not {S['block']!r}")
    fx = rec.get("fixture") or {}
    if fx.get("ds_sha256") != DS_SHA256:
        why.append(f"dataset sha256 {fx.get('ds_sha256')!r} is not the registered one")
    if (fx.get("batch"), fx.get("seq")) != (BATCH, SEQ):
        why.append(f"fixture {fx.get('batch')} x {fx.get('seq')}, not {BATCH} x {SEQ}")
    if BATCH * SEQ != PREFIX_TOKENS and not isinstance(fx.get("token_ids_sha256_prefix_2048"), str):
        why.append("no hash of the fixture's first 2,048 ids (Amendment 5)")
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
            if row.get("logits_dtype") != "torch.bfloat16":
                why.append(f"pass {name} L{la}: router logits are {row.get('logits_dtype')}, not bf16")
                break
            try:
                n_hit = _distinct(row["sets_hex"])
                sets_of(row["sets_hex"], k)
            except (KeyError, ValueError) as exc:
                why.append(f"pass {name} L{la}: {exc}")
                break
            if per_layer[la] != {want_key: 2 * n_hit}:
                why.append(f"pass {name} L{la}: _project calls {per_layer[la]}, not {{{want_key!r}: {2 * n_hit}}}")
                break
        # the injection is faithful: an injected layer, and layer 0 in every pass, route exactly as R1's full pass. For arm R
        # the same comparisons are P3's (Amendment 1): a difference there is the reference not repeating itself.
        if arm == "R":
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
        why += _margin_binding(rec, n)
    return why


def _margin_binding(r1, n=N_LAYERS):
    rows = r1.get("margins")
    if not isinstance(rows, list) or len(rows) != n:
        return [f"R1 carries no margins for {n} layers"]
    for la, row in enumerate(rows):
        try:
            l8, l9 = floats_of(row["l8_hex"]), floats_of(row["l9_hex"])
            p8, p9, sm = floats_of(row["p8_hex"]), floats_of(row["p9_hex"]), floats_of(row["s_margin_hex"])
        except (KeyError, ValueError) as exc:
            return [f"R1 margins L{la}: {exc}"]
        vals = l8 + l9 + p8 + p9 + sm
        if not all(math.isfinite(v) for v in vals):
            return [f"R1 margins L{la}: a value is not finite"]
        if not all(is_bf16(v) for v in l8 + l9):
            return [f"R1 margins L{la}: l(8) or l(9) is not a bf16 value"]
        if any(x < y for x, y in zip(l8, l9)) or any(x < y for x, y in zip(p8, p9)):
            return [f"R1 margins L{la}: the 8th score is below the 9th"]
    return []


# --------------------------------------------------------------------------- #
# the run
# --------------------------------------------------------------------------- #

def _same_pass(a, b):
    """Layers at which two passes differ in sets or logit bytes."""
    return [la for la in range(len(b))
            if (a[la].get("sets_hex"), a[la].get("logits_sha256")) != (b[la].get("sets_hex"), b[la].get("logits_sha256"))]


def _decile_of(keys):
    """decile[t] for one layer: rank by (key, token index), decile = rank * 10 // TOKENS (decile 0 is D10, 205 decisions)."""
    order = sorted(range(TOKENS), key=lambda t: (keys[t], t))
    dec = [0] * TOKENS
    for rank, t in enumerate(order):
        dec[t] = rank * 10 // TOKENS
    return dec


def _tie_decile_of(keys):
    """Deciles of the bf16 margin with ties kept together: each decision takes the decile of the first rank its value
    reaches, so a bin's real size can differ from a tenth (P4 reports it)."""
    order = sorted(range(TOKENS), key=lambda t: (keys[t], t))
    dec, first = [0] * TOKENS, {}
    for rank, t in enumerate(order):
        first.setdefault(keys[t], rank * 10 // TOKENS)
        dec[t] = first[keys[t]]
    return dec


def _ulp_bin(u):
    for edge, label in ULP_BINS:
        if u <= edge:
            return label
    return ULP_BINS[-1][1]


def _analysis(r1, c1, S=DEFAULT):
    """Every count P1, P2 and P4 read, from R1's full pass and margins and C1's three passes."""
    n, k = S["n_layers"], S["top_k"]
    ref = [sets_of(row["sets_hex"], k) for row in _rows(r1, "full", n)]
    cfull = [sets_of(row["sets_hex"], k) for row in _rows(c1, "full", n)]
    cloc = {name: _rows(c1, name, n) for name in ("local0", "local1")}
    a = {"acc": [0] * n, "local": [0] * n, "ties": [0] * n,
         "local_by_decile": [], "acc_by_decile": [],
         "pooled": {"local": {"d10": 0, "le4ulp": 0, "n": 0}, "acc": {"d10": 0, "le4ulp": 0, "n": 0},
                    "decisions": {"le4ulp": 0, "n": 0}},
         "abs_l8_quantiles": None,
         "ulp_bins": {label: {"decisions": 0, "local": 0, "acc": 0} for _e, label in ULP_BINS},
         "prob_decile": {"local": [0] * 10, "acc": [0] * 10},
         "bf16_decile": {"decisions": [0] * 10, "local": [0] * 10, "acc": [0] * 10},
         "swapped": {"local": [0] * (k + 1), "acc": [0] * (k + 1)}}
    abs_l8 = []
    for la in range(n):
        mrow = r1["margins"][la]
        l8, l9 = floats_of(mrow["l8_hex"]), floats_of(mrow["l9_hex"])
        p8, p9 = floats_of(mrow["p8_hex"]), floats_of(mrow["p9_hex"])
        sm = floats_of(mrow["s_margin_hex"])
        mu = [margin_ulps(x, y) for x, y in zip(l8, l9)]
        if la >= 1:
            abs_l8 += [abs(x) for x in l8]
        dec = _decile_of(sm)
        pdec = _decile_of([x - y for x, y in zip(p8, p9)])
        bdec = _tie_decile_of([m for m, _u in mu])
        local = sets_of(cloc[local_pass(la)][la]["sets_hex"], k) if la >= 1 else None
        by_dec_l, by_dec_a = [0] * 10, [0] * 10
        for t in range(TOKENS):
            m, u = mu[t]
            a["ties"][la] += m == 0
            if la >= 1:
                label = _ulp_bin(u)
                a["ulp_bins"][label]["decisions"] += 1
                a["pooled"]["decisions"]["n"] += 1
                a["pooled"]["decisions"]["le4ulp"] += u <= P2_ULPS
                a["bf16_decile"]["decisions"][bdec[t]] += 1
            for kind, got in (("acc", cfull[la][t]), ("local", local[t] if local is not None else None)):
                if got is None or got == ref[la][t]:
                    continue
                a[kind][la] += 1
                (by_dec_l if kind == "local" else by_dec_a)[dec[t]] += 1
                if la >= 1:
                    pool = a["pooled"][kind]
                    pool["n"] += 1
                    pool["d10"] += dec[t] == 0
                    pool["le4ulp"] += u <= P2_ULPS
                    a["ulp_bins"][_ulp_bin(u)][kind] += 1
                    a["prob_decile"][kind][pdec[t]] += 1
                    a["bf16_decile"][kind][bdec[t]] += 1
                    a["swapped"][kind][len(set(ref[la][t]) - set(got))] += 1
        a["local_by_decile"].append(by_dec_l)
        a["acc_by_decile"].append(by_dec_a)
    abs_l8.sort()
    a["abs_l8_quantiles"] = {q: abs_l8[min(len(abs_l8) - 1, int(q * len(abs_l8)))] for q in (0.01, 0.1, 0.5, 0.9, 0.99)}
    return a


def _p1(a, S=DEFAULT):
    last = S["n_layers"] - 1
    acc = sum(a["acc"][la] for la in S["p1_layers"])
    loc = sum(a["local"][la] for la in S["p1_layers"])
    below = sum(1 for la in S["p1_layers"] if a["local"][la] < a["acc"][la])
    nums = {f"acc_flips_2_{last}": acc, f"local_flips_2_{last}": loc, "layers_local_below_acc": below,
            "ratio": (loc / acc) if acc else None, "failed": []}
    if S["family"] is not None:        # Amendment 4: the bar this depth reads, beside the count
        nums["layers_bar"] = S["p1_layers_bar"]
    if acc == 0:
        return "UNTESTED", nums
    nums["failed"] = [c for c, ok in (("a", Fraction(loc, acc) <= P1_RATIO_BAR), ("b", below >= S["p1_layers_bar"]))
                      if not ok]
    return ("FALSIFIED" if nums["failed"] else "HELD"), nums


def _p2(a, S=DEFAULT):
    """(a) the decile share; (b) the 4-ulp share and, by Amendment 1, the flip rate among the decisions within 4 ulps at least
    five times the rate among those beyond them (layers 1 to 47, or 1 to N - 1 for a family). With no decision beyond 4
    ulps, (b) cannot be read: P2 is UNTESTED unless (a) failed."""
    pool, dec = a["pooled"]["local"], a["pooled"]["decisions"]
    n = pool["n"]
    f_in, f_out = pool["le4ulp"], n - pool["le4ulp"]
    d_in, d_out = dec["le4ulp"], dec["n"] - dec["le4ulp"]
    nums = {f"local_flips_1_{S['n_layers'] - 1}": n, "share_d10": (pool["d10"] / n) if n else None,
            "share_le4ulp": (f_in / n) if n else None,
            "decisions_le4ulp_share": (d_in / dec["n"]) if dec["n"] else None,
            "rate_within": (f_in / d_in) if d_in else None, "rate_beyond": (f_out / d_out) if d_out else None,
            "rate_ratio": ((f_in / d_in) / (f_out / d_out)) if (d_in and d_out and f_out) else None,   # None: undefined
            "failed": []}
    if n < P2_MIN_FLIPS:
        return "UNTESTED", nums
    if Fraction(pool["d10"], n) < P2_DECILE_BAR:
        nums["failed"].append("a")
    if d_out == 0:
        return ("FALSIFIED" if nums["failed"] else "UNTESTED"), nums
    if Fraction(f_in, n) < P2_ULP_BAR:
        nums["failed"].append("b-share")
    if f_in * d_out < P2_RATE_RATIO * f_out * d_in:
        nums["failed"].append("b-ratio")
    return ("FALSIFIED" if nums["failed"] else "HELD"), nums


LICENCE = {
    ("P3", "HELD"): "the reference repeats itself exactly on this box: a repeat of it is a valid control for an end-to-end "
                    "comparison",
    ("P3", "FALSIFIED"): "the lane is VOID: the reference does not repeat itself on this box, and a parity gate against it must "
                         "first make it repeat",
    ("P1", "HELD"): "end-to-end route agreement is not a correctness gate; parity is compared with the routing locked to the "
                    "reference's sets",
    ("P1", "FALSIFIED", "a"): "a large share of flips arises within one layer's arithmetic; parity is still compared with "
                              "routing locked, and no bar on the local flip rate is licensed",
    ("P1", "FALSIFIED", "b"): "pooled, local flips stayed under half the accumulated ones, but at more than four layers the "
                              "local rate was not below the accumulated one; no per-layer statement is licensed, and parity is "
                              "still compared with routing locked",
    ("P2", "HELD"): "a local route check may accept a flip where the reference's margin is at most 4 bf16 ulps and treat a "
                    "local flip above it as a defect signal; such a gate passes the share of decisions within 4 ulps "
                    "(numbers.P2.decisions_le4ulp_share) without looking",
    ("P2", "FALSIFIED", "a"): "no margin threshold is licensed: valid flips are not concentrated in the bottom decile of the "
                              "recomputed margin",
    ("P2", "FALSIFIED", "b-share"): "no margin threshold is licensed: more than a tenth of valid flips lie beyond 4 bf16 ulps",
    ("P2", "FALSIFIED", "b-ratio"): "no margin threshold is licensed: flips within 4 bf16 ulps are not enriched over the "
                                    "decisions there, so the bound does not separate them",
}


def _family_of(family_text):
    """(name, table module, why) for a run's staged rfm_family.env text; (None, None, None) without one. ``why`` names a
    file the table refuses."""
    if family_text is None:
        return None, None, None
    fam = family_table()
    try:
        return fam.parse(family_text), fam, None
    except ValueError as exc:
        return None, fam, f"the staged rfm_family.env is refused: {exc}"


def fixture_batch_of(fixture_text):
    """(batch, why) for a run's staged rfm_fixture.env text (Amendment 5): (8, None) without one, (16, None) for exactly
    RFM_BATCH=16, and (None, why) for anything else."""
    if fixture_text is None:
        return 8, None
    text = fixture_text.strip()
    if text not in FIXTURE_BATCHES:
        return None, f"the staged rfm_fixture.env is refused: {text[:60]!r} is not RFM_BATCH=16"
    return FIXTURE_BATCHES[text], None


def reduce_run(procs, family_text=None, fixture_text=None):
    """procs: {(arm, draw): receipt}; family_text: the run's staged rfm_family.env, None when it has none; fixture_text: its
    staged rfm_fixture.env (Amendment 5), None when it has none. Returns the verdict document. A family or fixture file the
    kit refuses VOIDs every prediction; a receipt whose family block is not the table's for the staged family (or that
    carries one in a run without a family file) does not bind (Amendment 4); nor does one whose fixture is not the staged
    one's (Amendment 5)."""
    global BATCH, TOKENS
    family, fam, refused = _family_of(family_text)
    batch, fixture_refused = fixture_batch_of(fixture_text)
    if refused or fixture_refused:
        doc = _doc({p: "VOID" for p in ("P1", "P2", "P3", "P4")}, {}, [refused or fixture_refused], None)
    else:
        saved = BATCH, TOKENS
        BATCH, TOKENS = batch, batch * SEQ
        try:
            doc = _reduce(procs, shape(family, fam))
        finally:
            BATCH, TOKENS = saved
    if family_text is not None:
        doc["family"] = family
    if fixture_text is not None:
        doc["fixture"] = {"batch": batch, "seq": SEQ, "tokens": batch * SEQ if batch else None}
    return doc


def _reduce(procs, S):
    n_layers = S["n_layers"]
    notes, verdicts, numbers, tables = [], {}, {}, None
    r1 = procs.get(("R", 1))
    why_r1 = ["R1's receipt is missing"] if r1 is None else binding(r1, r1, S)
    if why_r1:
        notes += [f"R1: {w}" for w in why_r1]
        verdicts = {p: "VOID" for p in ("P1", "P2", "P3", "P4")}
        return _doc(verdicts, numbers, notes, tables, S)
    bind = {k: binding(v, r1, S) for k, v in procs.items() if k != ("R", 1)}
    for k, rec in procs.items():
        if k == ("R", 1):
            continue
        if (rec.get("fixture") or {}).get("token_ids_sha256") != r1["fixture"].get("token_ids_sha256"):
            bind[k].append("its token ids are not R1's")
        if rec.get("versions") != r1.get("versions"):
            bind[k].append("its versions block is not R1's")
    for k in sorted(bind):
        notes += [f"{k[0]}{k[1]}: {w}" for w in bind[k]]

    # P3: arm R repeats itself exactly (every R pass against R1's full pass, every layer). Amendment 1: R1's own local passes
    # are read even when R2 is missing, and a difference anywhere in an arm R pass is P3's, never a binding failure.
    r2 = procs.get(("R", 2))
    ref_full = _rows(r1, "full", n_layers)
    diff = {f"R1/{p}": _same_pass(_rows(r1, p, n_layers), ref_full) for p in ("local0", "local1")}
    r2_reads = r2 is not None and not bind.get(("R", 2))
    if r2_reads:
        diff.update({f"R2/{p}": _same_pass(_rows(r2, p, n_layers), ref_full) for p in PASSES})
    elif r2 is None:
        notes.append("R2: the receipt is missing")
    numbers["P3_layers_differing"] = {k: v for k, v in diff.items() if v}
    verdicts["P3"] = "FALSIFIED" if any(diff.values()) else ("HELD" if r2_reads else "VOID")

    c1, c2 = procs.get(("C", 1)), procs.get(("C", 2))
    c_void = [f"C{d}: the receipt is missing" for d, c in ((1, c1), (2, c2)) if c is None]
    c_void += [f"C{d} does not bind" for d in (1, 2) if bind.get(("C", d))]
    notes += [n for n in c_void if "missing" in n]
    if verdicts["P3"] != "HELD":
        verdicts.update(P1="VOID", P2="VOID", P4="VOID")
        notes.append(f"the lane is VOID: P3 is {verdicts['P3']}")
    elif c_void:
        verdicts.update(P1="VOID", P2="VOID")
        verdicts["P4"] = "VOID" if (c1 is None or bind.get(("C", 1))) else "REPORTED"
    else:
        c_diff = {p: _same_pass(_rows(c2, p, n_layers), _rows(c1, p, n_layers)) for p in PASSES}
        numbers["C_layers_differing"] = {k: v for k, v in c_diff.items() if v}
        a = _analysis(r1, c1, S)
        p1, numbers["P1"] = _p1(a, S)
        p2, numbers["P2"] = _p2(a, S)
        if any(c_diff.values()):
            p1 = p2 = "UNTESTED"
            notes.append("arm C does not repeat itself: P1 and P2 are UNTESTED")
        if TOKENS != PREFIX_TOKENS and p1 in ("HELD", "FALSIFIED"):
            # Amendment 5: at a staged fixture P1 is "reported, not a verdict" -- a second reading of a prediction the
            # 2,048-token box already read would be a re-run. numbers.P1 keeps its numbers; the verdict is a description.
            p1 = "REPORTED"
        verdicts.update(P1=p1, P2=p2, P4="REPORTED")
        tables = a
    if verdicts.get("P4") == "REPORTED" and tables is None:
        tables = _analysis(r1, c1, S)
    if tables is not None:
        acc = tables["pooled"]["acc"]
        numbers["accumulated_shares_no_bar"] = {"n": acc["n"], "share_d10": (acc["d10"] / acc["n"]) if acc["n"] else None,
                                                "share_le4ulp": (acc["le4ulp"] / acc["n"]) if acc["n"] else None}
        tables["logit_delta_C1"] = {p: [row.get("delta") for row in _rows(c1, p, n_layers)] for p in PASSES}
    return _doc(verdicts, numbers, notes, tables, S)


def _family_scope(verdicts, model):
    """Amendment 4's licence for a family's box, read alone and per prediction, as the registration licenses them: what
    the registration's rows above may say about this family."""
    if verdicts["P3"] == "FALSIFIED":
        return f"{model}'s run is VOID: its reference does not repeat itself on this box; Qwen3-30B-A3B's readings stand"
    if verdicts["P3"] != "HELD":
        return (f"{model}'s run is VOID: P3 is {verdicts['P3']}, so nothing is licensed for {model}; one re-ask may be "
                "registered by amendment, naming what made it so")
    by = {v: [p for p in ("P1", "P2") if verdicts[p] == v] for v in ("HELD", "FALSIFIED", "UNTESTED", "VOID")}
    parts = [f"P3{''.join(', ' + p for p in by['HELD'])} as above may say {'they hold' if by['HELD'] else 'it holds'} on "
             f"{model}, for {TOKENS:,} tokens of the Alpaca text on this box's card"]
    if verdicts["P1"] == "REPORTED":    # Amendment 5: a staged fixture's P1 is a description
        parts.append(f"P1 on {model} at {TOKENS:,} tokens is a description, not a verdict (RFM Amendment 5): it neither "
                     f"confirms nor replaces the {PREFIX_TOKENS:,}-token reading")
    if by["FALSIFIED"]:
        both = len(by["FALSIFIED"]) > 1
        parts.append(f"{' and '.join(by['FALSIFIED'])} on {model} {'are' if both else 'is'} published at full volume and "
                     f"{'their licences are' if both else 'its licence is'} narrowed to the families where "
                     f"{'they' if both else 'it'} held; Qwen3-30B-A3B's readings stand")
    rest = by["UNTESTED"] + by["VOID"]
    if rest:
        parts.append(f"nothing is licensed by {' or '.join(rest)} on {model}; one re-ask may be registered by amendment, "
                     "naming what made it so")
    return "; ".join(parts)


def _doc(verdicts, numbers, notes, tables, S=DEFAULT):
    order = ("P1", "P2", "P3", "P4")
    verdicts = {p: verdicts.get(p, "VOID") for p in order}
    licence = []
    for p in ("P3", "P1", "P2"):
        if (p, verdicts[p]) in LICENCE:
            licence.append(LICENCE[(p, verdicts[p])])
        elif verdicts[p] == "FALSIFIED" and p != "P3":       # by the clause that failed (Amendment 1), every one of them
            licence += [LICENCE[(p, "FALSIFIED", c)] for c in ((numbers.get(p) or {}).get("failed") or ())
                        if (p, "FALSIFIED", c) in LICENCE]
    if verdicts["P3"] != "HELD" or any(verdicts[p] in ("VOID", "UNTESTED") for p in ("P1", "P2")):
        licence.append("nothing is licensed by a prediction that is UNTESTED or VOID; one re-ask may be registered by "
                       "amendment, naming what made it so")
    if S["family"] is not None:        # Amendment 4: every row is about this family, and the last one scopes them
        licence = [f"{S['model']}: {x}" for x in licence] + [_family_scope(verdicts, S["model"])]
    return {"schema": "rfm-verdict/1", "verdicts": verdicts, "numbers": numbers, "run_void": notes, "licence": licence,
            "tables": tables}


def load_run(run_dir):
    """{(arm, draw): receipt}. Two receipts claiming one (arm, draw) leave a placeholder that binds nothing."""
    procs = {}
    for path in sorted((Path(run_dir) / "receipts").glob("route_*.json")):
        rec = json.loads(path.read_text())
        if rec.get("stage") == "route":
            key = (rec.get("arm"), rec.get("draw"))
            procs[key] = {"schema": "duplicate (arm, draw)"} if key in procs else rec
    return procs


def staged_family_text(run_dir):
    """The run's staged rfm_family.env as text, byte for byte (tc1_drive copies the box's directory back whole), read as
    the box script's reader reads it (rfm_family.read: bytes that are not UTF-8 read as a line the parser refuses), or
    None when the run has no such file."""
    path = Path(run_dir) / "rfm_family.env"
    return family_table().read(path) if path.is_file() else None


def staged_fixture_text(run_dir):
    """The run's staged rfm_fixture.env as text (Amendment 5), or None when the run has none."""
    path = Path(run_dir) / "rfm_fixture.env"
    return path.read_bytes().decode("utf-8", "replace") if path.is_file() else None


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    doc = reduce_run(load_run(argv[1]), family_text=staged_family_text(argv[1]),
                     fixture_text=staged_fixture_text(argv[1]))
    (Path(argv[1]) / "rfm_verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("RFM_VERDICT " + json.dumps({"verdicts": doc["verdicts"], "P1": doc["numbers"].get("P1"),
                                       "P2": doc["numbers"].get("P2"), "void": doc["run_void"][:6]}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
