# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RFM's reducer, self-tested on synthetic receipts before a real one exists (bench/rfm/RFM-PREREG.md and its Amendment 1,
stop rules). Each case below is one the registration or the amendment names, with the verdict it names.

The synthetic run: R1's top-8 set for token t at layer L is ``{(t + 7L + 16j) mod 128 : j < 8}``; a flip swaps its lowest id for
the id one above it, which is never in the set. R1's margin is ``l(8) = 2.0`` and ``l(9) = 2.0 - k * 2^-6``: exactly k bf16 ulps
(the spacing at 2.0). The fp32-recomputed margin is ``RANK[t] / 4096`` for a fixed shuffle RANK of the tokens, so every layer's
bottom decile D10 is the 205 tokens ``IN``, not the first 205; the probability margin is shuffled by another permutation, so
a reducer that ranked D10 by the token or by the probability margin fails here."""
import ast
import copy
import functools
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

@functools.lru_cache(maxsize=None)
def _ref_set(la, t):
    a = (t + 7 * la) % 128
    return bytes(sorted((a + 16 * j) % 128 for j in range(K)))


@functools.lru_cache(maxsize=None)
def _flip_set(la, t):
    s = _ref_set(la, t)
    return bytes(sorted(set(s[1:]) | {(s[0] + 1) % 128}))


@functools.lru_cache(maxsize=None)
def _layer_hex(la, flipped):
    flipped = set(flipped)
    return b"".join(_flip_set(la, t) if t in flipped else _ref_set(la, t) for t in range(T)).hex()


def _f32(vals):
    return struct.pack(f"<{T}f", *vals).hex()


def _row(la, flipped, tag):
    sha = f"r1-L{la}" if not flipped else f"{tag}-L{la}"
    return {"sets_hex": _layer_hex(la, tuple(sorted(flipped))), "logits_sha256": sha, "logits_dtype": BF16,
            "delta": {"changed_share": 0.0 if not flipped else 0.01, "max_abs": 0.0, "mean_abs": 0.0}}


def _proc(arm, draw, passes):
    """One receipt; ``passes`` maps a pass name to {layer: tokens flipped against R1}."""
    rows = {p: [_row(la, passes.get(p, {}).get(la, ()), f"{arm}{draw}-{p}") for la in range(L)] for p in rr.PASSES}
    # C's local layer 1 is its full layer 1: the same computation, the same logits
    rows["local0"][1]["logits_sha256"] = rows["full"][1]["logits_sha256"]
    dt = rr.ARM_DTYPE[arm]
    calls = {p: [{f"{dt}|{dt}": 2 * len(set(bytes.fromhex(r["sets_hex"])))} for r in rows[p]] for p in rr.PASSES}
    return {"schema": "rfm-proc/1", "stage": "route", "arm": arm, "draw": draw,
            "env": {"E4B_INFER_GEMV": "0", "E4B_REFERENCE_EXPERT_ORDER": None, "allow_tf32": False,
                    "float32_matmul_precision": "highest", "allow_tf32_at_receipt": False,
                    "float32_matmul_precision_at_receipt": "highest"},
            "reference_order_calls": 0,
            "model": {"n_layers": L, "n_experts": 128, "top_k": K, "snapshot": rr.QWEN_REV},
            "arm_binding": {"compute_dtypes": [dt] * L, "switched": L if arm == "C" else 0},
            "project_calls": calls, "injected": copy.deepcopy(rr.INJECTED),
            "fixture": {"ds_sha256": rr.DS_SHA256, "batch": rr.BATCH, "seq": rr.SEQ, "token_ids_sha256": "t" * 64},
            "r1_files": {"inputs_R1.pt": "i" * 64, "logits_R1.pt": "l" * 64},
            "passes": rows, "versions": {"torch": "x", "transformers": "5.18.0"}}


def _margins(ulps):
    l8 = [2.0] * T
    l9 = [2.0 - ulps.get(t, 20) * U for t in range(T)]
    return [{"l8_hex": _f32(l8), "l9_hex": _f32(l9), "p8_hex": _f32([0.2] * T),
             "p9_hex": _f32([0.2 - (PRANK[t] + 1) * 1e-5 for t in range(T)]),
             "s_margin_hex": _f32([RANK[t] / 4096 for t in range(T)])} for _ in range(L)]


def _run(local=None, acc=None, ulps=None):
    """local[la] / acc[la]: the tokens C flips at layer la (la >= 1), locally and end to end. Defaults: 12 local flips per
    layer, ten of them in D10 and all at 1 ulp; 42 accumulated flips at layers 2 to 47 (the 12, plus 30 more)."""
    base_local = tuple(IN[:10] + OUT[:2])
    local = {la: base_local for la in range(1, L)} if local is None else local
    acc = {la: base_local + tuple(OUT[100:130]) for la in range(2, L)} if acc is None else acc
    acc = dict(acc)
    acc[1] = local.get(1, ())                          # layer 1: local and end to end are the same computation
    if ulps is None:
        ulps = {t: 1 for la in range(1, L) for t in local.get(la, ())}
    c_passes = {"full": acc,
                "local0": {la: v for la, v in local.items() if la % 2 == 1},
                "local1": {la: v for la, v in local.items() if la % 2 == 0}}
    r1 = _proc("R", 1, {})
    r1["margins"] = _margins(ulps)
    procs = {("R", 1): r1, ("R", 2): _proc("R", 2, {}), ("C", 1): _proc("C", 1, c_passes), ("C", 2): _proc("C", 1, c_passes)}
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


def _swap_row(rec, p, la, flipped, sha):
    rec["passes"][p][la] = _row(la, flipped, sha)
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
