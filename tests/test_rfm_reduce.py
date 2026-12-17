# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RFM's reducer, self-tested on synthetic receipts before a real one exists (bench/rfm/RFM-PREREG.md and its Amendments 1
and 4, stop rules). Each case below is one the registration or an amendment names, with the verdict it names.

The synthetic run: R1's top-8 set for token t at layer L is ``{(t + 7L + 16j) mod 128 : j < 8}``; a flip swaps its lowest id for
the id one above it, which is never in the set. R1's margin is ``l(8) = 2.0`` and ``l(9) = 2.0 - k * 2^-6``: exactly k bf16 ulps
(the spacing at 2.0). The fp32-recomputed margin is ``RANK[t] / 4096`` for a fixed shuffle RANK of the tokens, so every layer's
bottom decile D10 is the 205 tokens ``IN``, not the first 205; the probability margin is shuffled by another permutation, so
a reducer that ranked D10 by the token or by the probability margin fails here.

Amendment 4's families get the same run at their own shape (``F``): N layers, E experts, top-k sets
``{(t + 7L + (E/k)j) mod E : j < k}``, the family's revision and its family block."""
import ast
import copy
import functools
import hashlib
import importlib.util
import json
import random
import struct
from fractions import Fraction
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RFM = REPO / "bench" / "rfm"
_spec = importlib.util.spec_from_file_location("rfm_reduce", RFM / "rfm_reduce.py")
rr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rr)

L, T, K = rr.N_LAYERS, rr.TOKENS, rr.TOP_K
U = 2.0 ** -6                                          # one bf16 ulp at 2.0
BF16, FP32 = "torch.bfloat16", "torch.float32"
RANK = list(range(T))
random.Random(2199).shuffle(RANK)                      # RANK[t]: token t's rank by the fp32-recomputed margin
PRANK = list(range(T))
random.Random(7).shuffle(PRANK)                        # and by the probability margin, independently
IN = [t for t in range(T) if RANK[t] < rr.DECILE_N]   # D10, in token order
OUT = [t for t in range(T) if RANK[t] >= rr.DECILE_N]


# --------------------------------------------------------------------------- #
# the synthetic run
# --------------------------------------------------------------------------- #

# the registration's shape; Amendment 4's families get their own (``_family_shape``)
REG = {"n": L, "E": 128, "k": K, "revision": rr.QWEN_REV, "block": None, "injected": rr.INJECTED}


@functools.lru_cache(maxsize=None)
def _ref_set(la, t, E=128, k=K):
    a = (t + 7 * la) % E
    return bytes(sorted((a + (E // k) * j) % E for j in range(k)))


@functools.lru_cache(maxsize=None)
def _flip_set(la, t, E=128, k=K):
    s = _ref_set(la, t, E, k)
    return bytes(sorted(set(s[1:]) | {(s[0] + 1) % E}))


@functools.lru_cache(maxsize=None)
def _layer_hex(la, flipped, E=128, k=K):
    flipped = set(flipped)
    return b"".join(_flip_set(la, t, E, k) if t in flipped else _ref_set(la, t, E, k) for t in range(T)).hex()


def _f32(vals):
    return struct.pack(f"<{T}f", *vals).hex()


def _row(la, flipped, tag, F=REG):
    sha = f"r1-L{la}" if not flipped else f"{tag}-L{la}"
    return {"sets_hex": _layer_hex(la, tuple(sorted(flipped)), F["E"], F["k"]), "logits_sha256": sha, "logits_dtype": BF16,
            "delta": {"changed_share": 0.0 if not flipped else 0.01, "max_abs": 0.0, "mean_abs": 0.0}}


def _proc(arm, draw, passes, F=REG):
    """One receipt; ``passes`` maps a pass name to {layer: tokens flipped against R1}."""
    n = F["n"]
    rows = {p: [_row(la, passes.get(p, {}).get(la, ()), f"{arm}{draw}-{p}", F) for la in range(n)] for p in rr.PASSES}
    # C's local layer 1 is its full layer 1: the same computation, the same logits
    rows["local0"][1]["logits_sha256"] = rows["full"][1]["logits_sha256"]
    dt = rr.ARM_DTYPE[arm]
    calls = {p: [{f"{dt}|{dt}": 2 * len(set(bytes.fromhex(r["sets_hex"])))} for r in rows[p]] for p in rr.PASSES}
    rec = {"schema": "rfm-proc/1", "stage": "route", "arm": arm, "draw": draw,
           "env": {"E4B_INFER_GEMV": "0", "E4B_REFERENCE_EXPERT_ORDER": None, "allow_tf32": False,
                   "float32_matmul_precision": "highest", "allow_tf32_at_receipt": False,
                   "float32_matmul_precision_at_receipt": "highest"},
           "reference_order_calls": 0,
           "model": {"n_layers": n, "n_experts": F["E"], "top_k": F["k"], "snapshot": F["revision"]},
           "arm_binding": {"compute_dtypes": [dt] * n, "switched": n if arm == "C" else 0},
           "project_calls": calls, "injected": copy.deepcopy(F["injected"]),
           "fixture": {"ds_sha256": rr.DS_SHA256, "batch": rr.BATCH, "seq": rr.SEQ, "token_ids_sha256": "t" * 64},
           "r1_files": {"inputs_R1.pt": "i" * 64, "logits_R1.pt": "l" * 64},
           "passes": rows, "versions": {"torch": "x", "transformers": "5.18.0"}}
    if F["block"] is not None:
        rec["family"] = copy.deepcopy(F["block"])
    return rec


def _margins(ulps, n=L):
    l8 = [2.0] * T
    l9 = [2.0 - ulps.get(t, 20) * U for t in range(T)]
    return [{"l8_hex": _f32(l8), "l9_hex": _f32(l9), "p8_hex": _f32([0.2] * T),
             "p9_hex": _f32([0.2 - (PRANK[t] + 1) * 1e-5 for t in range(T)]),
             "s_margin_hex": _f32([RANK[t] / 4096 for t in range(T)])} for _ in range(n)]


def _run(local=None, acc=None, ulps=None, F=REG):
    """local[la] / acc[la]: the tokens C flips at layer la (la >= 1), locally and end to end. Defaults: 12 local flips per
    layer, ten of them in D10 and all at 1 ulp; 42 accumulated flips at layers 2 to 47 (the 12, plus 30 more)."""
    n = F["n"]
    base_local = tuple(IN[:10] + OUT[:2])
    local = {la: base_local for la in range(1, n)} if local is None else local
    acc = {la: base_local + tuple(OUT[100:130]) for la in range(2, n)} if acc is None else acc
    acc = dict(acc)
    acc[1] = local.get(1, ())                          # layer 1: local and end to end are the same computation
    if ulps is None:
        ulps = {t: 1 for la in range(1, n) for t in local.get(la, ())}
    c_passes = {"full": acc,
                "local0": {la: v for la, v in local.items() if la % 2 == 1},
                "local1": {la: v for la, v in local.items() if la % 2 == 0}}
    r1 = _proc("R", 1, {}, F)
    r1["margins"] = _margins(ulps, n)
    procs = {("R", 1): r1, ("R", 2): _proc("R", 2, {}, F), ("C", 1): _proc("C", 1, c_passes, F),
             ("C", 2): _proc("C", 1, c_passes, F)}
    procs[("C", 2)]["draw"] = 2
    return procs


@functools.lru_cache(maxsize=None)
def _clean_json():
    return json.dumps({f"{a}{d}": rec for (a, d), rec in _run().items()})


def _clean():
    return {(k[0], int(k[1])): v for k, v in json.loads(_clean_json()).items()}


def _reduce(mutate=None, procs=None):
    procs = _clean() if procs is None else procs
    if mutate:
        mutate(procs)
    return rr.reduce_run(procs)


def _swap_row(rec, p, la, flipped, sha, F=REG):
    rec["passes"][p][la] = _row(la, flipped, sha, F)
    rec["passes"][p][la]["logits_sha256"] = sha


# --------------------------------------------------------------------------- #
# the clean run
# --------------------------------------------------------------------------- #

def test_a_clean_run_holds_p1_to_p3_and_licenses_both_rules():
    doc = _reduce()
    assert doc["run_void"] == [], doc["run_void"]
    assert doc["verdicts"] == {"P1": "HELD", "P2": "HELD", "P3": "HELD", "P4": "REPORTED"}
    p1, p2 = doc["numbers"]["P1"], doc["numbers"]["P2"]
    assert (p1["acc_flips_2_47"], p1["local_flips_2_47"], p1["layers_local_below_acc"]) == (42 * 46, 12 * 46, 46)
    assert (p2["local_flips_1_47"], p2["share_le4ulp"]) == (12 * 47, 1.0) and p2["share_d10"] == pytest.approx(10 / 12)
    assert len(doc["licence"]) == 3 and doc["licence"][0].startswith("the reference repeats itself")
    assert doc["licence"][2].startswith("a local route check may accept")
    t = doc["tables"]
    assert t["local"][1] == t["acc"][1] == 12 and t["local"][0] == t["acc"][0] == 0
    want = [10] + [0] * 9
    for tok in OUT[:2]:
        want[RANK[tok] * 10 // T] += 1
    assert t["local_by_decile"][5] == want
    assert sum(t["prob_decile"]["local"]) == 12 * 47 and t["prob_decile"]["local"] != [12 * 47] + [0] * 9
    assert t["ulp_bins"]["(0,1]"]["local"] == 12 * 47 and t["swapped"]["local"][1] == 12 * 47
    assert doc["numbers"]["accumulated_shares_no_bar"]["n"] == 12 + 42 * 46


# --------------------------------------------------------------------------- #
# P3, and the lane VOID without it
# --------------------------------------------------------------------------- #

def test_r2_differing_at_one_decision_falsifies_p3_and_voids_the_lane():
    def m(procs):
        _swap_row(procs[("R", 2)], "full", 30, (5,), "r2-odd")
    doc = _reduce(m)
    assert doc["verdicts"] == {"P1": "VOID", "P2": "VOID", "P3": "FALSIFIED", "P4": "VOID"}
    assert doc["numbers"]["P3_layers_differing"] == {"R2/full": [30]}
    assert doc["licence"][-1].startswith("nothing is licensed")


def test_r2_differing_only_in_its_logit_bytes_falsifies_p3():
    def m(procs):
        procs[("R", 2)]["passes"]["full"][40]["logits_sha256"] = "other"
    assert _reduce(m)["verdicts"]["P3"] == "FALSIFIED"


def test_r1_s_own_local_pass_differing_at_a_local_layer_falsifies_p3():
    def m(procs):
        _swap_row(procs[("R", 1)], "local0", 3, (7,), "r1-local")
    doc = _reduce(m)
    assert doc["verdicts"]["P3"] == "FALSIFIED" and doc["numbers"]["P3_layers_differing"] == {"R1/local0": [3]}


def test_r2_missing_voids_p3_and_the_lane():
    def m(procs):
        del procs[("R", 2)]
    doc = _reduce(m)
    assert doc["verdicts"] == {"P1": "VOID", "P2": "VOID", "P3": "VOID", "P4": "VOID"}


def test_r1_missing_voids_everything():
    def m(procs):
        del procs[("R", 1)]
    assert _reduce(m)["verdicts"] == {p: "VOID" for p in ("P1", "P2", "P3", "P4")}


def test_disagreeing_versions_on_r2_void_the_lane():
    def m(procs):
        procs[("R", 2)]["versions"] = {"torch": "y", "transformers": "5.18.0"}
    doc = _reduce(m)
    assert doc["verdicts"]["P3"] == "VOID" and doc["verdicts"]["P1"] == "VOID"


# --------------------------------------------------------------------------- #
# arm C's own repeat and its binding
# --------------------------------------------------------------------------- #

def test_c2_differing_from_c1_leaves_p1_and_p2_untested():
    def m(procs):
        _swap_row(procs[("C", 2)], "local0", 5, (0, 1, 2, 3), "c2-odd")
    doc = _reduce(m)
    assert doc["verdicts"] == {"P1": "UNTESTED", "P2": "UNTESTED", "P3": "HELD", "P4": "REPORTED"}
    assert doc["numbers"]["C_layers_differing"] == {"local0": [5]}


def test_c2_missing_voids_p1_and_p2_and_still_reports_p4():
    def m(procs):
        del procs[("C", 2)]
    doc = _reduce(m)
    assert doc["verdicts"] == {"P1": "VOID", "P2": "VOID", "P3": "HELD", "P4": "REPORTED"}


def test_c1_missing_voids_p1_p2_and_p4():
    def m(procs):
        del procs[("C", 1)]
    assert _reduce(m)["verdicts"] == {"P1": "VOID", "P2": "VOID", "P3": "HELD", "P4": "VOID"}


@pytest.mark.parametrize("why", ("one base at bf16", "a bf16 _project call", "47 switched", "injected layer differs",
                                 "layer 0 differs", "local layer 1 differs", "ds sha", "token ids", "gemv", "order switch",
                                 "tf32", "fp32 router", "r1 files", "injection list"))
def test_a_binding_failure_in_c1_voids_p1_and_p2_only(why):
    def m(procs):
        c = procs[("C", 1)]
        if why == "one base at bf16":
            c["arm_binding"]["compute_dtypes"][17] = BF16
        elif why == "a bf16 _project call":
            c["project_calls"]["full"][9] = {f"{FP32}|{FP32}": 254, f"{BF16}|{BF16}": 2}
        elif why == "47 switched":
            c["arm_binding"]["switched"] = 47
        elif why == "injected layer differs":
            _swap_row(c, "local0", 2, (4,), "c1-injected")
        elif why == "layer 0 differs":
            _swap_row(c, "full", 0, (4,), "c1-l0")
        elif why == "local layer 1 differs":
            c["passes"]["local0"][1]["logits_sha256"] = "not the full pass's"
        elif why == "ds sha":
            c["fixture"]["ds_sha256"] = "0" * 64
        elif why == "token ids":
            c["fixture"]["token_ids_sha256"] = "u" * 64
        elif why == "gemv":
            c["env"]["E4B_INFER_GEMV"] = "1"
        elif why == "order switch":
            c["reference_order_calls"] = 3
        elif why == "tf32":
            c["env"]["allow_tf32"] = True
        elif why == "fp32 router":
            c["passes"]["local1"][6]["logits_dtype"] = FP32
        elif why == "r1 files":
            c["r1_files"]["inputs_R1.pt"] = "j" * 64
        else:
            c["injected"]["local1"] = c["injected"]["local1"][:-1]
    doc = _reduce(m)
    assert doc["verdicts"] == {"P1": "VOID", "P2": "VOID", "P3": "HELD", "P4": "VOID"}, (why, doc["run_void"])
    assert any(n.startswith("C1:") for n in doc["run_void"])


@pytest.mark.parametrize("why", ("margin not bf16", "no margins", "ds sha", "tf32", "8th below 9th"))
def test_a_binding_failure_in_r1_voids_everything(why):
    def m(procs):
        r1 = procs[("R", 1)]
        if why == "margin not bf16":
            vals = [2.0 - U] * T
            vals[3] = 1.99999
            r1["margins"][4]["l9_hex"] = _f32(vals)
        elif why == "no margins":
            del r1["margins"]
        elif why == "ds sha":
            r1["fixture"]["ds_sha256"] = "0" * 64
        elif why == "tf32":
            r1["env"]["float32_matmul_precision"] = "high"
        else:
            r1["margins"][2]["l9_hex"] = _f32([2.5] * T)
    assert _reduce(m)["verdicts"] == {p: "VOID" for p in ("P1", "P2", "P3", "P4")}


# --------------------------------------------------------------------------- #
# P1's bars
# --------------------------------------------------------------------------- #

def _p1_run(local_n, acc_n):
    local = {la: tuple(range(local_n)) for la in range(1, L)}
    local[1] = tuple(range(12))
    acc = {la: tuple(range(acc_n)) for la in range(2, L)}
    return _run(local=local, acc=acc, ulps={t: 1 for t in range(max(local_n, 12))})


def test_p1_at_a_pooled_ratio_of_0_51_is_falsified_and_0_50_holds():
    assert _reduce(procs=_p1_run(51, 100))["verdicts"]["P1"] == "FALSIFIED"
    doc = _reduce(procs=_p1_run(50, 100))
    assert doc["verdicts"]["P1"] == "HELD" and doc["numbers"]["P1"]["ratio"] == 0.5


def _p1_layers_run(n_equal):
    local = {la: tuple(range(10)) + (1000, 1001) for la in range(1, L)}
    acc = {la: local[la] + tuple(range(2000, 2030)) for la in range(2, L)}
    for la in range(2, 2 + n_equal):
        acc[la] = local[la]
    return _run(local=local, acc=acc)


def test_p1_below_at_41_of_46_layers_is_falsified_and_42_holds():
    doc = _reduce(procs=_p1_layers_run(5))
    assert doc["numbers"]["P1"]["layers_local_below_acc"] == 41 and doc["verdicts"]["P1"] == "FALSIFIED"
    doc = _reduce(procs=_p1_layers_run(4))
    assert doc["numbers"]["P1"]["layers_local_below_acc"] == 42 and doc["verdicts"]["P1"] == "HELD"


def test_p1_with_no_accumulated_flip_in_layers_2_to_47_is_untested():
    doc = _reduce(procs=_run(acc={}))
    assert doc["verdicts"]["P1"] == "UNTESTED" and doc["verdicts"]["P2"] == "HELD"
    assert doc["licence"][-1].startswith("nothing is licensed")


# --------------------------------------------------------------------------- #
# P2's bars
# --------------------------------------------------------------------------- #

def _p2_run(in_d10, outside, large=0):
    """Per layer: ``in_d10`` local flips in D10 and ``outside`` beyond it; ``large`` of them (the last ones) at 20 ulps."""
    toks = tuple(IN[:in_d10] + OUT[:outside])
    local = {la: toks for la in range(1, L)}
    acc = {la: toks + tuple(OUT[200:400]) for la in range(2, L)}
    ulps = {t: 1 for t in toks}
    for t in toks[len(toks) - large:] if large else ():
        ulps[t] = 20
    return _run(local=local, acc=acc, ulps=ulps)


def test_p2_at_a_decile_share_of_0_49_is_falsified_and_0_50_holds():
    doc = _reduce(procs=_p2_run(49, 51))
    assert doc["numbers"]["P2"]["share_d10"] == 0.49 and doc["verdicts"]["P2"] == "FALSIFIED"
    doc = _reduce(procs=_p2_run(50, 50))
    assert doc["numbers"]["P2"]["share_d10"] == 0.5 and doc["verdicts"]["P2"] == "HELD"


def test_p2_at_an_ulp_share_of_0_89_is_falsified_and_0_90_holds():
    doc = _reduce(procs=_p2_run(60, 40, large=11))
    assert doc["numbers"]["P2"]["share_le4ulp"] == pytest.approx(0.89) and doc["verdicts"]["P2"] == "FALSIFIED"
    assert "b-share" in doc["numbers"]["P2"]["failed"]
    doc = _reduce(procs=_p2_run(60, 40, large=10))
    assert doc["numbers"]["P2"]["share_le4ulp"] == pytest.approx(0.90) and doc["verdicts"]["P2"] == "HELD"


def test_four_ulps_is_inside_the_bar_and_a_tie_is_zero_ulps():
    assert rr.margin_ulps(2.0, 2.0 - 4 * U) == (4 * U, 4.0)
    assert rr.margin_ulps(2.0, 2.0) == (0.0, 0.0)
    doc = _reduce(procs=_run(ulps={t: 4 for t in IN[:10] + OUT[:2]}))
    assert doc["verdicts"]["P2"] == "HELD" and doc["tables"]["ulp_bins"]["(2,4]"]["local"] == 12 * 47


def test_p2_with_199_local_flips_is_untested_and_200_is_read():
    def run(n_last):
        local = {la: tuple(IN[:4]) for la in range(1, 47)}            # 46 layers x 4 = 184
        local[47] = tuple(IN[:n_last])
        acc = {la: tuple(IN[:40]) for la in range(2, L)}
        return _run(local=local, acc=acc, ulps={t: 1 for t in IN[:20]})
    doc = _reduce(procs=run(15))
    assert doc["numbers"]["P2"]["local_flips_1_47"] == 199 and doc["verdicts"]["P2"] == "UNTESTED"
    doc = _reduce(procs=run(16))
    assert doc["numbers"]["P2"]["local_flips_1_47"] == 200 and doc["verdicts"]["P2"] == "HELD"


# --------------------------------------------------------------------------- #
# Amendment 1
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("where", ("R2 full L0", "R2 local0 injected L2", "R2 local0 L1 logits", "R1 local0 injected L2",
                                   "R1 local1 L0"))
def test_an_arm_r_pass_that_does_not_repeat_r1_falsifies_p3_wherever_it_differs(where):
    """Amendment 1: for arm R, layer 0, the injected layers and layer 1 are P3's comparisons, not binding checks."""
    def m(procs):
        who, p, la = {"R2 full L0": ("R2", "full", 0), "R2 local0 injected L2": ("R2", "local0", 2),
                      "R2 local0 L1 logits": ("R2", "local0", 1), "R1 local0 injected L2": ("R1", "local0", 2),
                      "R1 local1 L0": ("R1", "local1", 0)}[where]
        rec = procs[("R", int(who[1]))]
        if where.endswith("logits"):
            rec["passes"][p][la]["logits_sha256"] = "moved"
        else:
            _swap_row(rec, p, la, (9,), "moved")
    doc = _reduce(m)
    assert doc["verdicts"] == {"P1": "VOID", "P2": "VOID", "P3": "FALSIFIED", "P4": "VOID"}, (where, doc["run_void"])
    assert sum(len(v) for v in doc["numbers"]["P3_layers_differing"].values()) == 1
    assert doc["licence"][0].startswith("the lane is VOID")


def test_r1_s_own_local_passes_falsify_p3_even_with_r2_missing():
    def m(procs):
        del procs[("R", 2)]
        _swap_row(procs[("R", 1)], "local0", 3, (7,), "r1-local")
    doc = _reduce(m)
    assert doc["verdicts"]["P3"] == "FALSIFIED" and doc["numbers"]["P3_layers_differing"] == {"R1/local0": [3]}


def test_a_project_count_two_short_with_the_right_dtype_voids_c1():
    """The count is the half of the check that catches an expert run by another kernel (the GEMV, a delegated engine)."""
    def m(procs):
        key = f"{FP32}|{FP32}"
        procs[("C", 1)]["project_calls"]["local1"][12] = {key: procs[("C", 1)]["project_calls"]["local1"][12][key] - 2}
    doc = _reduce(m)
    assert doc["verdicts"]["P1"] == "VOID" and any("_project calls" in n for n in doc["run_void"])


def test_tf32_switched_on_by_the_end_of_a_process_voids_it():
    def m(procs):
        procs[("C", 2)]["env"]["allow_tf32_at_receipt"] = True
    assert _reduce(m)["verdicts"]["P1"] == "VOID"


def _p2b_run(f_out):
    """Per layer 100 local flips (60 in D10), ``f_out`` of them beyond 4 ulps (20 ulps), the rest at 1 ulp; 1,310 more
    decisions sit within 4 ulps (3 ulps) and flip nowhere."""
    toks = tuple(IN[:60] + OUT[:40])
    ulps = {t: 1 for t in toks} | {t: 20 for t in toks[len(toks) - f_out:]} | {t: 3 for t in OUT[200:1510]}
    acc = {la: toks + tuple(OUT[1600:1800]) for la in range(2, L)}
    return _run(local={la: toks for la in range(1, L)}, acc=acc, ulps=ulps)


def test_p2_b_needs_the_flip_rate_within_4_ulps_five_times_the_rate_beyond():
    """Amendment 1: 0.90 of the flips within 4 ulps is not enough when most decisions sit there anyway."""
    doc = _reduce(procs=_p2b_run(10))                  # share 0.90; rates (90/1400) / (10/648) = 4.17
    p2 = doc["numbers"]["P2"]
    assert p2["share_le4ulp"] == pytest.approx(0.90) and p2["rate_ratio"] == pytest.approx(4.166, abs=1e-3)
    assert p2["failed"] == ["b-ratio"] and doc["verdicts"]["P2"] == "FALSIFIED"
    assert any("not enriched" in x for x in doc["licence"]) and not any("beyond 4 bf16 ulps" in x for x in doc["licence"])
    doc = _reduce(procs=_p2b_run(5))                   # share 0.95; rates (95/1405) / (5/643) = 8.70
    assert doc["numbers"]["P2"]["rate_ratio"] == pytest.approx(8.695, abs=1e-3) and doc["verdicts"]["P2"] == "HELD"


def test_p2_with_most_decisions_within_4_ulps_and_no_flip_beyond_them_holds():
    small = {t: 1 for t in IN[:10] + OUT[:2]}
    doc = _reduce(procs=_run(ulps=small | {t: 3 for t in OUT[500:1500]}))       # 1,012 of 2,048 within 4 ulps
    assert doc["numbers"]["P2"]["decisions_le4ulp_share"] == pytest.approx(1012 / 2048)
    assert doc["numbers"]["P2"]["rate_beyond"] == 0 and doc["numbers"]["P2"]["rate_ratio"] is None
    assert doc["verdicts"]["P2"] == "HELD"


def test_p2_with_no_decision_beyond_4_ulps_is_untested_and_a_failed_decile_share_still_falsifies():
    everything = {t: 2 for t in range(T)}
    doc = _reduce(procs=_run(ulps=everything))
    assert doc["numbers"]["P2"]["decisions_le4ulp_share"] == 1.0 and doc["verdicts"]["P2"] == "UNTESTED"
    toks = tuple(IN[:4] + OUT[:96])
    doc = _reduce(procs=_run(local={la: toks for la in range(1, L)}, ulps=everything,
                             acc={la: toks + tuple(OUT[1600:1700]) for la in range(2, L)}))
    assert doc["numbers"]["P2"]["failed"] == ["a"] and doc["verdicts"]["P2"] == "FALSIFIED"
    assert [x for x in doc["licence"] if x.startswith("no margin")] == [rr.LICENCE[("P2", "FALSIFIED", "a")]]


def test_p2_with_no_decision_within_4_ulps_is_falsified_on_the_share():
    doc = _reduce(procs=_run(ulps={t: 20 for t in range(T)}))
    p2 = doc["numbers"]["P2"]
    assert p2["decisions_le4ulp_share"] == 0 and p2["rate_within"] is None and p2["rate_ratio"] is None
    assert p2["failed"] == ["b-share"] and doc["verdicts"]["P2"] == "FALSIFIED"
    assert any("beyond 4 bf16 ulps" in x for x in doc["licence"])


def test_p1_s_licence_names_the_clause_that_failed():
    doc = _reduce(procs=_p1_run(51, 100))
    assert doc["numbers"]["P1"]["failed"] == ["a"] and any(x.startswith("a large share of flips") for x in doc["licence"])
    doc = _reduce(procs=_p1_layers_run(5))
    assert doc["numbers"]["P1"]["failed"] == ["b"] and any(x.startswith("pooled, local flips stayed") for x in doc["licence"])
    assert not any(x.startswith("a large share") for x in doc["licence"])


def test_two_receipts_claiming_one_arm_and_draw_bind_nothing(tmp_path):
    (tmp_path / "receipts").mkdir()
    for (arm, draw), rec in _clean().items():
        (tmp_path / "receipts" / f"route_{arm}_{draw}.json").write_text(json.dumps(rec))
    (tmp_path / "receipts" / "route_C_9.json").write_text(json.dumps(_clean()[("C", 2)]))
    procs = rr.load_run(tmp_path)
    assert procs[("C", 2)] == {"schema": "duplicate (arm, draw)"}
    assert rr.reduce_run(procs)["verdicts"]["P1"] == "VOID"


# --------------------------------------------------------------------------- #
# the helpers
# --------------------------------------------------------------------------- #

def test_the_bf16_spacing_and_the_representability_test():
    assert rr.spacing(2.0) == 2.0 ** -6 and rr.spacing(1.999) == 2.0 ** -7 and rr.spacing(-3.0) == 2.0 ** -6
    assert rr.spacing(0.75) == 2.0 ** -8
    assert rr.margin_ulps(2.0, 2.0 - 2.0 ** -7)[1] == 0.5              # across a power of two, the larger spacing is the unit
    assert rr.is_bf16(1.5) and rr.is_bf16(-2.0 + 2.0 ** -6) and not rr.is_bf16(1.0 + 2.0 ** -10)


def test_the_bottom_decile_is_205_decisions_ranked_by_the_recomputed_margin_then_the_token():
    keys = [1.0] * T
    keys[2047] = 0.0
    dec = rr._decile_of(keys)
    assert sum(1 for d in dec if d == 0) == rr.DECILE_N == 205 and dec[2047] == 0 and dec[203] == 0 and dec[204] == 1
    tie = rr._tie_decile_of([0.0] * 300 + [1.0] * (T - 300))
    assert set(tie[:300]) == {0} and tie[300] == 1


def test_load_run_and_main_read_a_run_directory(tmp_path):
    (tmp_path / "receipts").mkdir()
    for (arm, draw), rec in _clean().items():
        (tmp_path / "receipts" / f"route_{arm}_{draw}.json").write_text(json.dumps(rec))
    assert rr.main(["rfm_reduce.py", str(tmp_path)]) == 0
    doc = json.loads((tmp_path / "rfm_verdict.json").read_text())
    assert doc["verdicts"] == {"P1": "HELD", "P2": "HELD", "P3": "HELD", "P4": "REPORTED"}
    assert rr.main(["rfm_reduce.py"]) == 2


# --------------------------------------------------------------------------- #
# the constants against the registration and the measure script
# --------------------------------------------------------------------------- #

def _measure_constants():
    """rfm_measure.py's module-level literals, read without importing it (it needs torch only inside its functions)."""
    out = {}
    for node in ast.parse((RFM / "rfm_measure.py").read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], ast.literal_eval(node.value)
            if isinstance(target, ast.Tuple):
                out.update(zip((e.id for e in target.elts), value))
            else:
                out[target.id] = value
    return out


def _prompt_in(path, name="ALPACA_PROMPT"):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{path} has no {name}")


def test_the_reducer_the_measure_script_and_the_registration_agree():
    mc = _measure_constants()
    assert (mc["BATCH"], mc["SEQ"], mc["N_LAYERS"], mc["N_EXPERTS"], mc["TOP_K"]) == (rr.BATCH, rr.SEQ, L, 128, K)
    assert mc["ARM_DTYPE"] == rr.ARM_DTYPE and mc["PASSES"] == rr.PASSES and mc["QWEN_REV"] == rr.QWEN_REV
    assert {p: [la for la in range(L) if la % 2 == mc["PARITY"][p]] for p in ("local0", "local1")} == \
        {p: rr.INJECTED[p] for p in ("local0", "local1")}
    prereg = (RFM / "RFM-PREREG.md").read_text()
    for text in ("at most **0.5** times", "no fewer than **42 of the 46**", "at least **0.50** of them",
                 "at least **0.90** of them have `m <= 4u` (four bf16 ulps)", "UNTESTED below **200** local flips",
                 f"**`{rr.DS_SHA256}`**", rr.QWEN_REV, "the 205 decisions (`ceil(0.1 x 2048)`)"):
        assert text in prereg, text
    assert (rr.P1_RATIO_BAR, rr.P1_LAYERS_BAR, rr.P2_DECILE_BAR, rr.P2_ULP_BAR, rr.P2_ULPS, rr.P2_MIN_FLIPS) == (
        Fraction("0.5"), 42, Fraction("0.50"), Fraction("0.90"), 4, 200)
    assert len(rr.P1_LAYERS) == 46 and rr.DECILE_N == -(-T // 10)
    amendment = (RFM / "RFM-PREREG-AMENDMENT-1.md").read_text()
    assert rr.P2_RATE_RATIO == 5 and "at least **5 times** the rate among those beyond them" in amendment
    script = (RFM / "rfm_run.sh").read_text()
    assert f"DS_ALPACA_SHA={rr.DS_SHA256}" in script and f"QWEN_REV={rr.QWEN_REV}" in script
    tc1 = (REPO / "bench" / "tc1" / "tc1_run.sh").read_text()
    assert f"DS_ALPACA_SHA=${{TC1_DS_ALPACA_SHA:-{rr.DS_SHA256}}}" in tc1, "the registered fixture is TC1's"


def test_the_prompt_is_the_one_tp4_and_tc1_tokenise_with():
    mine = _prompt_in(RFM / "rfm_measure.py")
    assert mine == _prompt_in(REPO / "bench" / "tp4" / "tp4_arm.py") == _prompt_in(REPO / "bench" / "tc1" / "tc1_arm.py")


# --------------------------------------------------------------------------- #
# Amendment 4: without a family file the reducer is the one the four boxes ran
# --------------------------------------------------------------------------- #

def _golden_cases():
    """Registration runs covering every verdict path, each built by the helpers above."""
    def mutated(fn):
        procs = _clean()
        fn(procs)
        return procs

    return {
        "clean": _clean(),
        "p1-ratio-0.51": _p1_run(51, 100),
        "p1-41-of-46": _p1_layers_run(5),
        "p1-untested": _run(acc={}),
        "p2-decile-0.49": _p2_run(49, 51),
        "p2-ulp-0.89": _p2_run(60, 40, large=11),
        "p2b-ratio-4.17": _p2b_run(10),
        "p2-199": _run(local={**{la: tuple(IN[:4]) for la in range(1, 47)}, 47: tuple(IN[:15])},
                       acc={la: tuple(IN[:40]) for la in range(2, L)}, ulps={t: 1 for t in IN[:20]}),
        "r2-differs": mutated(lambda p: _swap_row(p[("R", 2)], "full", 30, (5,), "r2-odd")),
        "r2-missing": mutated(lambda p: p.pop(("R", 2))),
        "r1-missing": mutated(lambda p: p.pop(("R", 1))),
        "c2-differs": mutated(lambda p: _swap_row(p[("C", 2)], "local0", 5, (0, 1, 2, 3), "c2-odd")),
        "c2-missing": mutated(lambda p: p.pop(("C", 2))),
        "c1-base-bf16": mutated(lambda p: p[("C", 1)]["arm_binding"]["compute_dtypes"].__setitem__(17, BF16)),
    }


# sha256 of json.dumps(doc, indent=1) + "\n" -- the bytes rfm_reduce.main writes -- for each case above, computed with the
# reducer every box ran (experts4bit-qlora 98f72b2b, bench/rfm/rfm_reduce.py blob e1002ae4) before Amendment 4's change.
GOLDEN = {
    "clean": "2083e279b172abf538f2042af8a9e7a90e61c1f346b40cc107819e9f5d16a7c5",
    "p1-ratio-0.51": "51053766e3fc00555b3e34a2b231c6d3b80cd46b5daf6db3a5cacafb4a720e36",
    "p1-41-of-46": "1a10ca5aa5479d724cfd07753e745c9dde9a9d1c9cae044048a0a2ae5d1cc638",
    "p1-untested": "a704cdf4613f2686aeab9987aee1ffca2afd67154898647a052a96955fc20ad5",
    "p2-decile-0.49": "709e556f34db2c6160807fcfa9cd14a74cf3f332c628dc5e993af327c11ace4d",
    "p2-ulp-0.89": "8823f77f46b60daf23600d1c96952de043b805f39253139969d9198c7779d162",
    "p2b-ratio-4.17": "95be67ee391ef673d2b86a1b41399b13dba8560fcc508c0d4077b314829a36b3",
    "p2-199": "20daabda4005ffbb8da811a4eacd3d3e4af3e51e28d9d21bc940d0ae7348159c",
    "r2-differs": "2042aaec52b50eb1adba7388810226ee5c09d27c32ca3353e0adbc6f2140cc6c",
    "r2-missing": "cd5c5378b748f32ff4b08b65c53e03da86edeea7ff37a7a85f29f7cbdb875af7",
    "r1-missing": "9dab9b8391c396bc6460f5d5f186485da0028bb457ad517559f90a42772c6e5c",
    "c2-differs": "ca30d5770202c116feb150f2fc8d8f7d32a0ce0e30aa2e9ec06d22708faf8a1a",
    "c2-missing": "bdd070677f6ceeac6de2319a009379eabd56e200495894b0ec62b01f095522ef",
    "c1-base-bf16": "ad37ccc8ed41ce993d319c241a30504170c6a57b9b019b74f09f43f55e565901",
}


@pytest.mark.parametrize("case", sorted(GOLDEN))
def test_without_a_family_file_the_verdict_bytes_are_the_registration_kits(case):
    doc = rr.reduce_run(_golden_cases()[case])
    got = hashlib.sha256((json.dumps(doc, indent=1) + "\n").encode()).hexdigest()
    assert got == GOLDEN[case], case
    assert "family" not in doc


# --------------------------------------------------------------------------- #
# Amendment 4: OLMoE, Mixtral and Qwen3.6, each read with its own constants
# --------------------------------------------------------------------------- #

_fspec = importlib.util.spec_from_file_location("rfm_family", RFM / "rfm_family.py")
fam = importlib.util.module_from_spec(_fspec)
_fspec.loader.exec_module(fam)
FAMILIES = ("olmoe", "mixtral", "qwen36")
TOPOLOGY = REPO / "tests" / "fixtures" / "topology_controls"
FIXTURE = {"olmoe": "olmoe-1b-7b-0924-instruct", "mixtral": "mixtral-8x7b-instruct-v0.1", "qwen36": "qwen3.6-35b-a3b"}


def _family_shape(name):
    row = fam.FAMILIES[name]
    return {"n": row["layers"], "E": row["experts"], "k": row["top_k"], "revision": row["revision"],
            "block": fam.expected_block(name), "injected": fam.injected(row["layers"])}


def _env(name):
    return (RFM / f"family-{name}" / "rfm_family.env").read_text()


@functools.lru_cache(maxsize=None)
def _family_clean_json(name):
    """A clean family run: 20 local flips per layer (16 in D10, all at 1 ulp), so even OLMoE's 15 local layers give more
    than P2's 200; 50 accumulated flips per layer from layer 2 (the 20, plus 30 more)."""
    n = fam.FAMILIES[name]["layers"]
    local = tuple(IN[:16] + OUT[:4])
    procs = _run(local={la: local for la in range(1, n)}, acc={la: local + tuple(OUT[100:130]) for la in range(2, n)},
                 F=_family_shape(name))
    return json.dumps({f"{a}{d}": rec for (a, d), rec in procs.items()})


def _family_clean(name):
    return {(k[0], int(k[1])): v for k, v in json.loads(_family_clean_json(name)).items()}


def _freduce(name, mutate=None, procs=None, text=None):
    procs = _family_clean(name) if procs is None else procs
    if mutate:
        mutate(procs)
    return rr.reduce_run(procs, family_text=_env(name) if text is None else text)


@pytest.mark.parametrize("name", FAMILIES)
def test_a_clean_family_run_holds_and_licenses_that_family_only(name):
    row, n = fam.FAMILIES[name], fam.FAMILIES[name]["layers"]
    doc = _freduce(name)
    assert doc["run_void"] == [] and doc["family"] == name, doc["run_void"]
    assert doc["verdicts"] == {"P1": "HELD", "P2": "HELD", "P3": "HELD", "P4": "REPORTED"}
    p1, p2 = doc["numbers"]["P1"], doc["numbers"]["P2"]
    assert (p1[f"acc_flips_2_{n - 1}"], p1[f"local_flips_2_{n - 1}"]) == (50 * (n - 2), 20 * (n - 2))
    assert p1["layers_local_below_acc"] == n - 2 and p1["layers_bar"] == n - 6 and p1["ratio"] == 0.4
    assert p2[f"local_flips_1_{n - 1}"] == 20 * (n - 1) and p2["share_le4ulp"] == 1.0 and p2["share_d10"] == 0.8
    t = doc["tables"]
    assert len(t["acc"]) == n and len(t["swapped"]["local"]) == row["top_k"] + 1
    assert t["swapped"]["local"][1] == 20 * (n - 1), "one expert of the k swapped in every flip"
    assert [x.split(": ", 1)[0] for x in doc["licence"][:-1]] == [row["model"]] * 3
    assert doc["licence"][-1] == f"P3, P1, P2 as above may say they hold on {row['model']}, for 2,048 tokens of the Alpaca " \
                                 "text on this box's card"
    assert not any("Qwen3-30B" in x for x in doc["licence"][:-1])


@pytest.mark.parametrize("name", FAMILIES)
def test_p1_b_at_n_minus_7_layers_is_falsified_and_n_minus_6_holds(name):
    """Amendment 4: P1(b) keeps the registration's four layers of slack at every depth."""
    F, n = _family_shape(name), fam.FAMILIES[name]["layers"]

    def run(n_equal):
        local = {la: tuple(IN[:10] + OUT[:2]) for la in range(1, n)}
        acc = {la: local[la] + tuple(OUT[100:130]) for la in range(2, n)}
        for la in range(2, 2 + n_equal):
            acc[la] = local[la]
        return _run(local=local, acc=acc, F=F)
    doc = _freduce(name, procs=run(5))
    assert doc["numbers"]["P1"]["layers_local_below_acc"] == n - 7 and doc["verdicts"]["P1"] == "FALSIFIED"
    assert doc["numbers"]["P1"]["failed"] == ["b"] and any("pooled, local flips stayed" in x for x in doc["licence"])
    model = fam.FAMILIES[name]["model"]
    assert f"P1 on {model} is published at full volume and its licence is narrowed to the families where it held; " \
           "Qwen3-30B-A3B's readings stand" in doc["licence"][-1]
    assert "P1 as above" not in doc["licence"][-1] and doc["licence"][-1].startswith("P3")
    doc = _freduce(name, procs=run(4))
    assert doc["numbers"]["P1"]["layers_local_below_acc"] == n - 6 and doc["verdicts"]["P1"] == "HELD"


@pytest.mark.parametrize("name", FAMILIES)
def test_p1_at_a_pooled_ratio_of_0_51_is_falsified_and_0_50_holds_for_a_family(name):
    F, n = _family_shape(name), fam.FAMILIES[name]["layers"]

    def run(local_n, acc_n):
        local = {la: tuple(range(local_n)) for la in range(1, n)}
        local[1] = tuple(range(12))
        return _run(local=local, acc={la: tuple(range(acc_n)) for la in range(2, n)},
                    ulps={t: 1 for t in range(max(local_n, 12))}, F=F)
    assert _freduce(name, procs=run(51, 100))["numbers"]["P1"]["failed"] == ["a"]
    doc = _freduce(name, procs=run(50, 100))
    assert doc["verdicts"]["P1"] == "HELD" and doc["numbers"]["P1"]["ratio"] == 0.5


@pytest.mark.parametrize("name", FAMILIES)
def test_p2_with_199_local_flips_is_untested_and_200_is_read_for_a_family(name):
    """The floor is a count of flips over layers 1 to N - 1, the same 200 at every depth."""
    F, n = _family_shape(name), fam.FAMILIES[name]["layers"]

    def run(total):
        local = {la: tuple(IN[:4]) for la in range(1, n - 1)}
        local[n - 1] = tuple(IN[:total - 4 * (n - 2)])
        return _run(local=local, acc={la: tuple(IN[:150]) for la in range(2, n)}, ulps={t: 1 for t in IN[:150]}, F=F)
    doc = _freduce(name, procs=run(199))
    assert doc["numbers"]["P2"][f"local_flips_1_{n - 1}"] == 199 and doc["verdicts"]["P2"] == "UNTESTED"
    model = fam.FAMILIES[name]["model"]               # per prediction: P1's and P3's licences still hold for the family
    assert doc["verdicts"]["P1"] == "HELD" and doc["licence"][-1] == (
        f"P3, P1 as above may say they hold on {model}, for 2,048 tokens of the Alpaca text on this box's card; nothing "
        f"is licensed by P2 on {model}; one re-ask may be registered by amendment, naming what made it so")
    assert f"{model}: " + rr.LICENCE[("P1", "HELD")] in doc["licence"]
    doc = _freduce(name, procs=run(200))
    assert doc["numbers"]["P2"][f"local_flips_1_{n - 1}"] == 200 and doc["verdicts"]["P2"] == "HELD"


@pytest.mark.parametrize("name", FAMILIES)
@pytest.mark.parametrize("why", ("no block", "another family's block", "revision", "router class", "layers", "top-k",
                                 "hidden", "model shape", "snapshot", "injected as 48 layers", "a 49th row"))
def test_a_c1_receipt_that_is_not_the_staged_family_voids_what_it_measured(name, why):
    other = {"olmoe": "mixtral", "mixtral": "qwen36", "qwen36": "olmoe"}[name]

    def m(procs):
        c = procs[("C", 1)]
        if why == "no block":
            del c["family"]
        elif why == "another family's block":
            c["family"] = fam.expected_block(other)
        elif why == "revision":
            c["family"]["revision"] = rr.QWEN_REV
        elif why == "router class":
            c["family"]["router"] = "transformers.models.qwen3_moe.modeling_qwen3_moe:Qwen3MoeTopKRouter"
        elif why == "layers":
            c["family"]["layers"] -= 1
        elif why == "top-k":
            c["family"]["top_k"] += 1
        elif why == "hidden":
            c["family"]["hidden"] //= 2
        elif why == "model shape":
            c["model"]["n_experts"] = 128
        elif why == "snapshot":
            c["model"]["snapshot"] = fam.FAMILIES[other]["revision"]
        elif why == "injected as 48 layers":
            c["injected"] = copy.deepcopy(rr.INJECTED)
        else:
            for p in rr.PASSES:
                c["passes"][p].append(copy.deepcopy(c["passes"][p][-1]))
    doc = _freduce(name, m)
    assert doc["verdicts"] == {"P1": "VOID", "P2": "VOID", "P3": "HELD", "P4": "VOID"}, (why, doc["run_void"])
    assert any(x.startswith("C1:") for x in doc["run_void"])
    model = fam.FAMILIES[name]["model"]
    assert doc["licence"][-1] == f"P3 as above may say it holds on {model}, for 2,048 tokens of the Alpaca text on this " \
                                 f"box's card; nothing is licensed by P1 or P2 on {model}; one re-ask may be registered " \
                                 "by amendment, naming what made it so"


@pytest.mark.parametrize("name", FAMILIES)
def test_an_r1_receipt_that_is_not_the_staged_family_voids_everything(name):
    def m(procs):
        procs[("R", 1)]["family"]["revision"] = "0" * 40
    doc = _freduce(name, m)
    assert doc["verdicts"] == {p: "VOID" for p in ("P1", "P2", "P3", "P4")} and doc["run_void"][0].startswith("R1: its family")
    model = fam.FAMILIES[name]["model"]
    assert doc["licence"][-1] == f"{model}'s run is VOID: P3 is VOID, so nothing is licensed for {model}; one re-ask may " \
                                 "be registered by amendment, naming what made it so"


@pytest.mark.parametrize("name", FAMILIES)
def test_the_registrations_receipts_under_a_family_file_void_everything(name):
    doc = rr.reduce_run(_clean(), family_text=_env(name))
    assert doc["verdicts"] == {p: "VOID" for p in ("P1", "P2", "P3", "P4")} and doc["family"] == name


@pytest.mark.parametrize("name", FAMILIES)
def test_a_familys_receipts_without_a_family_file_void_everything(name):
    doc = rr.reduce_run(_family_clean(name))
    assert doc["verdicts"] == {p: "VOID" for p in ("P1", "P2", "P3", "P4")} and "family" not in doc


def test_a_family_block_on_a_registration_receipt_voids_its_process():
    def m(procs):
        procs[("C", 2)]["family"] = fam.expected_block("olmoe")
    doc = _reduce(m)
    assert doc["verdicts"] == {"P1": "VOID", "P2": "VOID", "P3": "HELD", "P4": "REPORTED"}
    assert any(x.startswith("C2: its family block is") for x in doc["run_void"])


@pytest.mark.parametrize("text", ["RFM_FAMILY=gptoss\n", "RFM_FAMILY=qwen3\n", "RFM_FAMILY=olmoe\nRFM_FAMILY=mixtral\n",
                                  "RFM_FAMILY=olmoe\r\n", "RFM_FAMILY=olmoe \n", "", "# only a comment\n",
                                  "HTG_FAMILY=olmoe\n", "<rfm_family.env is not UTF-8>\n"])
def test_a_staged_family_file_the_table_refuses_voids_the_run(text):
    doc = rr.reduce_run(_family_clean("olmoe"), family_text=text)
    assert doc["verdicts"] == {p: "VOID" for p in ("P1", "P2", "P3", "P4")} and doc["family"] is None
    assert doc["run_void"][0].startswith("the staged rfm_family.env is refused: ")


@pytest.mark.parametrize("name", FAMILIES)
def test_a_familys_p3_falsified_voids_its_run_and_a_falsified_p2_narrows_its_licence(name):
    model = fam.FAMILIES[name]["model"]

    def r2_moves(procs):
        _swap_row(procs[("R", 2)], "full", 3, (5,), "r2-odd", _family_shape(name))
    doc = _freduce(name, r2_moves)
    assert doc["verdicts"]["P3"] == "FALSIFIED" and doc["licence"][0] == f"{model}: " + rr.LICENCE[("P3", "FALSIFIED")]
    assert doc["licence"][-1] == f"{model}'s run is VOID: its reference does not repeat itself on this box; " \
                                 "Qwen3-30B-A3B's readings stand"
    n = fam.FAMILIES[name]["layers"]
    toks = tuple(IN[:49] + OUT[:51])
    procs = _run(local={la: toks for la in range(1, n)}, acc={la: toks + tuple(OUT[200:400]) for la in range(2, n)},
                 ulps={t: 1 for t in toks}, F=_family_shape(name))
    doc = _freduce(name, procs=procs)
    assert doc["verdicts"]["P2"] == "FALSIFIED" and doc["numbers"]["P2"]["failed"] == ["a"]
    assert doc["licence"][-1] == f"P3, P1 as above may say they hold on {model}, for 2,048 tokens of the Alpaca text on " \
                                 f"this box's card; P2 on {model} is published at full volume and its licence is narrowed " \
                                 "to the families where it held; Qwen3-30B-A3B's readings stand"


def test_a_family_with_p1_and_p2_both_falsified_and_one_untested_reads_per_prediction():
    """P1 and P2 both FALSIFIED: both published, both narrowed, P3's licence kept. P1 FALSIFIED with P2 UNTESTED: P3 kept,
    P1 narrowed, P2 withheld."""
    name, n = "olmoe", 16
    model = fam.FAMILIES[name]["model"]
    toks = tuple(IN[:49] + OUT[:51])                   # P2(a) fails (0.49); local = accumulated: P1 fails both clauses
    doc = _freduce(name, procs=_run(local={la: toks for la in range(1, n)}, acc={la: toks for la in range(2, n)},
                                    ulps={t: 1 for t in toks}, F=_family_shape(name)))
    assert (doc["verdicts"]["P1"], doc["verdicts"]["P2"], doc["verdicts"]["P3"]) == ("FALSIFIED", "FALSIFIED", "HELD")
    assert doc["licence"][-1] == f"P3 as above may say it holds on {model}, for 2,048 tokens of the Alpaca text on this " \
                                 f"box's card; P1 and P2 on {model} are published at full volume and their licences are " \
                                 "narrowed to the families where they held; Qwen3-30B-A3B's readings stand"
    toks = tuple(IN[:4])                               # 4 x 15 = 60 local flips: P2 UNTESTED; P1 fails both clauses
    doc = _freduce(name, procs=_run(local={la: toks for la in range(1, n)}, acc={la: toks for la in range(2, n)},
                                    ulps={t: 1 for t in toks}, F=_family_shape(name)))
    assert (doc["verdicts"]["P1"], doc["verdicts"]["P2"]) == ("FALSIFIED", "UNTESTED")
    assert doc["licence"][-1] == f"P3 as above may say it holds on {model}, for 2,048 tokens of the Alpaca text on this " \
                                 f"box's card; P1 on {model} is published at full volume and its licence is narrowed to " \
                                 "the families where it held; Qwen3-30B-A3B's readings stand; nothing is licensed by P2 " \
                                 f"on {model}; one re-ask may be registered by amendment, naming what made it so"

@pytest.mark.parametrize("name", FAMILIES)
def test_load_run_and_main_read_the_staged_family_file(tmp_path, name):
    (tmp_path / "receipts").mkdir()
    for (arm, draw), rec in _family_clean(name).items():
        (tmp_path / "receipts" / f"route_{arm}_{draw}.json").write_text(json.dumps(rec))
    (tmp_path / "rfm_family.env").write_bytes((RFM / f"family-{name}" / "rfm_family.env").read_bytes())
    assert rr.staged_family_text(tmp_path) == _env(name)
    assert rr.main(["rfm_reduce.py", str(tmp_path)]) == 0
    doc = json.loads((tmp_path / "rfm_verdict.json").read_text())
    assert doc["family"] == name and doc["verdicts"] == {"P1": "HELD", "P2": "HELD", "P3": "HELD", "P4": "REPORTED"}
    (tmp_path / "rfm_family.env").write_bytes(b"# caf\xe9\nRFM_FAMILY=olmoe\n")
    assert rr.reduce_run(rr.load_run(tmp_path), family_text=rr.staged_family_text(tmp_path))["family"] is None


@pytest.mark.parametrize("name", FAMILIES)
def test_the_family_table_is_the_pinned_configs_and_amendment_4(name):
    row = fam.FAMILIES[name]
    cfg = json.loads((TOPOLOGY / FIXTURE[name] / "config.json").read_text())
    text = cfg.get("text_config") or cfg
    assert (text["num_hidden_layers"], text.get("num_local_experts") or text["num_experts"], text["num_experts_per_tok"],
            text["hidden_size"]) == (row["layers"], row["experts"], row["top_k"], row["hidden"])
    src = json.loads((TOPOLOGY / "SOURCES.json").read_text())[FIXTURE[name]]
    assert (src["repo"], src["revision"]) == (row["model"], row["revision"])
    assert hashlib.sha256((TOPOLOGY / FIXTURE[name] / "config.json").read_bytes()).hexdigest() == src["sha256"]
    a4 = (RFM / "RFM-PREREG-AMENDMENT-4.md").read_text()
    n, k = row["layers"], row["top_k"]
    assert f"| `{name}` | `{row['model']}` at `{row['revision']}` | {n} / {row['experts']} / {k} |" in a4
    assert f"| `{name}` | {n} | 2-{n - 1}, **{n - 6} of {n - 2}** | 1-{n - 1} |" in a4
    assert f"{n // 2}); 1, 3, ..., {n - 1}" in a4
    box = {"olmoe": "rfm-olmoe-5090-1", "mixtral": "rfm-mixtral-l40s-1", "qwen36": "rfm-qwen36-5090-1"}[name]
    rows = [ln for ln in a4.splitlines() if ln.startswith(f"| `{box}` | `{name}` |")]
    assert len(rows) == 1 and rows[0].endswith(f"| {row['min_disk_gb']} GB | 160 GB |"), rows
    module, cls = row["router"].split(":")
    assert f"`{cls}.forward`" in a4 and module.startswith("transformers.models.")
    assert fam.p1_layers_bar(n) == n - 6 and fam.injected(n) == {"full": [], "local0": list(range(0, n, 2)),
                                                                  "local1": list(range(1, n, 2))}


def test_the_registrations_shape_is_its_own_constants():
    assert fam.p1_layers_bar(L) == rr.P1_LAYERS_BAR == 42 and fam.injected(L) == rr.INJECTED
    assert rr.shape() == rr.DEFAULT and rr.DEFAULT["block"] is None and rr.DEFAULT["family"] is None
    assert list(rr.DEFAULT["p1_layers"]) == list(range(2, 48))


def test_the_box_scripts_reader_prints_the_fields_it_reads(tmp_path, capsys):
    for name in FAMILIES:
        path = tmp_path / f"{name}.env"
        path.write_bytes((RFM / f"family-{name}" / "rfm_family.env").read_bytes())
        assert fam.main(["rfm_family.py", str(path)]) == 0
        row = fam.FAMILIES[name]
        want = [name, row["model"], row["revision"], name, str(row["min_disk_gb"]), str(row["layers"])]
        assert capsys.readouterr().out.splitlines() == want and len(want) == len(fam.FIELDS)
    bad = tmp_path / "bad.env"
    bad.write_text("RFM_FAMILY=olmoe\nRFM_FAMILY=olmoe\n")
    assert fam.main(["rfm_family.py", str(bad)]) == 2 and "rfm_family: " in capsys.readouterr().err
    assert fam.main(["rfm_family.py"]) == 2


# --------------------------------------------------------------------------- #
# Amendment 5: the 4,096-token fixture (a staged rfm_fixture.env)
# --------------------------------------------------------------------------- #

FIXTURE_16 = "RFM_BATCH=16\n"


def _doubled(procs):
    """The clean run at 4,096 tokens: every layer's sets and every margin column repeated, so each token t of the 2,048-token
    run appears again as t + 2048. Every rate and share is preserved, and D10 at 410 decisions holds exactly the doubles of
    the 205 (tied keys rank 2r and 2r + 1 by token index, and 2r + 1 < 410 iff r < 205)."""
    out = copy.deepcopy(procs)
    for rec in out.values():
        for rows in rec["passes"].values():
            for row in rows:
                row["sets_hex"] = row["sets_hex"] * 2
        for m in rec.get("margins") or []:
            for key in list(m):
                m[key] = m[key] * 2
        rec["fixture"].update(batch=16, token_ids_sha256="u" * 64, token_ids_sha256_prefix_2048="t" * 64)
    return out


def test_the_4096_token_fixture_reads_as_the_2048_token_run_twice():
    clean = rr.reduce_run(_clean())
    doc = rr.reduce_run(_doubled(_clean()), fixture_text=FIXTURE_16)
    # Amendment 5: at the staged fixture P1 is reported, not a verdict; every other prediction reads as the 2,048 run's
    assert clean["verdicts"]["P1"] == "HELD" and doc["verdicts"] == dict(clean["verdicts"], P1="REPORTED"), (
        doc["verdicts"], doc["run_void"])
    p1_2k, p1_4k = clean["numbers"]["P1"], doc["numbers"]["P1"]      # kept as a description: the counts double, rates hold
    assert p1_4k["ratio"] == pytest.approx(p1_2k["ratio"]) and p1_4k["local_flips_2_47"] == 2 * p1_2k["local_flips_2_47"]
    assert rr.LICENCE[("P1", "HELD")] not in doc["licence"] and rr.LICENCE[("P1", "HELD")] in clean["licence"]
    assert doc["fixture"] == {"batch": 16, "seq": 256, "tokens": 4096}
    n2, n4 = clean["numbers"]["P2"], doc["numbers"]["P2"]
    key = next(k for k in n2 if k.startswith("local_flips_1_"))
    assert n4[key] == 2 * n2[key] and n4["share_d10"] == pytest.approx(n2["share_d10"])
    assert (rr.BATCH, rr.TOKENS) == (8, 2048), "the run's fixture does not outlive the run"
    assert "fixture" not in clean, "without a fixture file the verdict document is Amendment 4's"


def test_a_family_run_at_the_staged_fixture_scopes_its_licence_to_4096_tokens_and_describes_p1():
    model = fam.FAMILIES["mixtral"]["model"]
    two_k = rr.reduce_run(_family_clean("mixtral"), family_text=_env("mixtral"))
    four_k = rr.reduce_run(_doubled(_family_clean("mixtral")), family_text=_env("mixtral"), fixture_text=FIXTURE_16)
    assert two_k["verdicts"]["P1"] == "HELD" and four_k["verdicts"]["P1"] == "REPORTED", four_k["run_void"]
    assert four_k["verdicts"]["P2"] == two_k["verdicts"]["P2"] and four_k["verdicts"]["P3"] == "HELD"
    assert "for 2,048 tokens of the Alpaca text" in two_k["licence"][-1] and "description" not in two_k["licence"][-1]
    scope = four_k["licence"][-1]
    assert "for 4,096 tokens of the Alpaca text" in scope and "2,048 tokens of the Alpaca" not in scope
    assert (f"P1 on {model} at 4,096 tokens is a description, not a verdict (RFM Amendment 5): it neither confirms nor "
            "replaces the 2,048-token reading") in scope
    assert f"{model}: " + rr.LICENCE[("P1", "HELD")] not in four_k["licence"]


def test_a_staged_fixture_leaves_an_untested_or_void_p1_as_it_is():
    """Only a reading becomes a description: with nothing read there is nothing to describe."""
    procs = _clean()
    _swap_row(procs[("C", 2)], "local0", 5, (0, 1, 2, 3), "c2-odd")         # arm C does not repeat itself
    doc = rr.reduce_run(_doubled(procs), fixture_text=FIXTURE_16)
    assert doc["verdicts"] == {"P1": "UNTESTED", "P2": "UNTESTED", "P3": "HELD", "P4": "REPORTED"}, doc["run_void"]
    bad = _doubled(_clean())
    del bad[("C", 2)]                                                      # and with arm C incomplete, VOID stays VOID
    assert rr.reduce_run(bad, fixture_text=FIXTURE_16)["verdicts"]["P1"] == "VOID"


def test_a_fixture_that_is_not_the_staged_one_does_not_bind():
    four_k_without_file = rr.reduce_run(_doubled(_clean()))
    assert set(four_k_without_file["verdicts"].values()) == {"VOID"}
    assert any("fixture 16 x 256, not 8 x 256" in w for w in four_k_without_file["run_void"])
    two_k_with_file = rr.reduce_run(_clean(), fixture_text=FIXTURE_16)
    assert set(two_k_with_file["verdicts"].values()) == {"VOID"}
    assert any("fixture 8 x 256, not 16 x 256" in w for w in two_k_with_file["run_void"])


@pytest.mark.parametrize("text", ["RFM_BATCH=32\n", "RFM_BATCH=8\n", "", "RFM_BATCH = 16\n"])
def test_a_fixture_file_the_kit_refuses_voids_every_prediction(text):
    doc = rr.reduce_run(_doubled(_clean()), fixture_text=text)
    assert set(doc["verdicts"].values()) == {"VOID"} and "rfm_fixture.env is refused" in doc["run_void"][0]


def test_a_4096_token_receipt_without_the_prefix_hash_does_not_bind():
    def drop(procs):
        del procs[("C", 1)]["fixture"]["token_ids_sha256_prefix_2048"]
        return procs
    doc = rr.reduce_run(drop(_doubled(_clean())), fixture_text=FIXTURE_16)
    assert doc["verdicts"]["P2"] != "HELD" and any("first 2,048 ids" in w for w in doc["run_void"])


def test_main_reads_the_staged_fixture_file(tmp_path):
    (tmp_path / "receipts").mkdir()
    for (arm, draw), rec in _doubled(_clean()).items():
        (tmp_path / "receipts" / f"route_{arm}_{draw}.json").write_text(json.dumps(rec))
    (tmp_path / "rfm_fixture.env").write_text(FIXTURE_16)
    assert rr.main(["rfm_reduce.py", str(tmp_path)]) == 0
    doc = json.loads((tmp_path / "rfm_verdict.json").read_text())
    assert doc["fixture"]["tokens"] == 4096 and doc["verdicts"]["P2"] == rr.reduce_run(_clean())["verdicts"]["P2"]
