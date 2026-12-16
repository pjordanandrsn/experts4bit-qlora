# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RLG's reducer, self-tested on synthetic receipts before a real one exists (bench/rlg/RLG-PREREG.md, stop rules). Each
case below is one the registration names, with the verdict it names.

The synthetic run: every arm C statistic sits at the envelope E0 = 1e-2 of the reference R1 (its local replay at RE0 = 5e-3),
arm F at 0.9 of the envelope with rho 0.9 unless a case moves it, R2 repeating R1's hashes and C2 repeating C1's. Every
receipt carries the evidence a correct process leaves: the router ran twice per layer (the checkpoint's recompute), the
experts were handed the lock's bytes, the rows per expert were the forced bincount in every call that ran to the end (one for
the reference under Hugging Face's checkpoint, which stops its recompute early; two for the fused path under e4b's reentrant
one), each leaf got one gradient."""
import copy
import functools
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RLG = REPO / "bench" / "rlg"
_spec = importlib.util.spec_from_file_location("rlg_reduce", RLG / "rlg_reduce.py")
rr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rr)

L = rr.N_LAYERS
E0, RE0 = 1e-2, 5e-3
LOCK = {rr.LOCK_FILE: "1" * 64}
ADAPTERS = "a" * 64


# --------------------------------------------------------------------------- #
# the synthetic run
# --------------------------------------------------------------------------- #

def _dist(d, rho=None, e=E0, ref=1.0):
    out = {"ref_norm": ref, "x_norm": ref, "d_R": d, "diff_norm": d * ref, "maxabs_rel": d}
    if rho is not None:
        out["d_C"] = rho * e
    return out


def _stats(q, rho=None, e=E0):
    """Every statistic at q x e (rho: d(X, C) / e)."""
    return {"loss": _dist(q * e, rho, e), "emb_grad": _dist(q * e, rho, e),
            "layers": [{s: _dist(q * e, rho, e) for s in rr.LAYER_STATS} for _ in range(L)]}


def _replay_stats(q, rho=None, e=RE0):
    return [{s: _dist(q * e, rho, e) for s in rr.REPLAY_STATS} for _ in range(L)]


def _layer_ev(arm, mode="locked", site=None, la=0):
    a = arm if site is None or site == la else "R"
    fused = a in ("F", "FS")
    done = 2 if fused else 1
    dt = rr.ARM_DTYPE[a]
    fires = {n: 1 for n in rr.LORA_NAMES}
    fires.update({"in": 1, "out": 1, "w": 1 if mode == "locked" else 0})
    return {"router_calls": 2, "experts_calls": 2, "experts_done": done, "forced_seen": 2, "rows_ok": done,
            "rows_first_bad": None, "kernel_calls": 2 * done if fused else 0,
            "project_calls": {} if fused else {f"{dt}|{dt}": 40}, "router_recompute_equal": True,
            "out_recompute_equal": True, "router_logits_dtype": "torch.bfloat16", "fires": fires, "unrouted": 4,
            "unrouted_nonzero": 0, "moe_in_sha256": "m" * 64,
            "would_be": [{"tokens": 512, "flipped": 0 if a == "R" else 3, "outside": 0 if a == "R" else 4,
                          "rank_hist": [4096, 0, 0], "own_sets_sha256": f"own-{a}-{la}", "margins_flipped": []}] * 2}


def _evidence(arm, mode="locked", site=None):
    return {"layers": [_layer_ev(arm, mode, site, la) for la in range(L)], "emb_fires": 1, "emb_requires_grad": True}


def _replay_ev(arm):
    fused = arm in ("F", "FS")
    dt = rr.ARM_DTYPE[arm]
    return [{"experts_calls": 1, "experts_done": 1, "forced_seen": 1, "rows_ok": 1, "kernel_calls": 2 if fused else 0,
             "project_calls": {} if fused else {f"{dt}|{dt}": 40}} for _ in range(L)]


def _hashes(tag):
    return {"loss": f"{tag}-loss", "emb_grad": f"{tag}-emb",
            "layers": [{s: f"{tag}-L{la}-{s}" for s in rr.HASHED} for la in range(L)]}


def _receipt(stage, arm="R", variant="A", draw=1, knob=None):
    base_arm = arm if stage == "step" else "R"
    env_arm = arm if stage == "step" else ("F" if arm == "F" else "R")
    env = {"E4B_TRAIN_DETERMINISTIC": "1", "E4B_ABSMAX_DQ": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
           "E4B_TRAIN_DET_GATHER_after": "1", "allow_tf32": False, "float32_matmul_precision": "highest",
           "allow_tf32_at_receipt": False, "float32_matmul_precision_at_receipt": "highest"}
    for short, k in rr.KNOBS.items():
        if env_arm == "F" or (env_arm == "FS" and knob == short):
            env[k] = "0"
    fused = base_arm in ("F", "FS")
    rec = {"schema": "rlg-proc/1", "stage": stage, "arm": arm, "variant": variant if stage != "capture" else None,
           "draw": draw if stage == "step" else None, "knob_off": knob, "env": env, "reference_order_calls": 0,
           "model": {"n_layers": L, "n_experts": rr.N_EXPERTS, "top_k": rr.TOP_K, "snapshot": rr.QWEN_REV,
                     "norm_topk_prob": True, "output_router_logits": False, "router_weight_dtype": "torch.bfloat16",
                     "training": True, "gradient_checkpointing": True, "trainable": sorted(rr.LORA_NAMES)},
           "prep": {"adapters_sha256": ADAPTERS, "switched": L if base_arm == "C" else 0, "patched_now": L if fused else 0,
                    "fast_train_stats": {"patched": L if fused else 0, "skipped": {}, "absmax_dq": {"compressed": 0}},
                    "compute_dtypes": [rr.ARM_DTYPE[base_arm]] * L},
           "adapters_sha256_now": ADAPTERS, "ckpt_offload": {"layers": L if fused else 0, "mode": None},
           "fixture": {"ds_sha256": rr.DS_SHA256, "batch": rr.BATCH, "seq": rr.SEQ, "token_ids_sha256": "t" * 64},
           "versions": {"torch": "x", "transformers": "5.18.0"}, "lock_file": dict(LOCK)}
    if stage == "capture":
        rec.update(evidence=_evidence("R", mode="capture"), hashes=_hashes("R"), lock_sets_sha256=["s" * 64] * L, loss=1.0)
        return rec
    if stage == "swaps":
        rec["sites"] = [{"layer": la, "switched_on": 1, "switched_off": 1, "evidence": _evidence(arm, site=la),
                         "stats": _stats(1.0 if arm == "C" else 0.9)} for la in range(L)]
        rec["additivity"] = {"loss": {"residual": 0.1}, "emb_grad": {"residual": 0.2}}
        return rec
    rec.update(evidence=_evidence(arm), hashes=_hashes(arm if arm in ("R", "C") else f"{arm}{draw}{variant}"), loss=1.0)
    if (arm, variant, draw) in (("R", "A", 1), ("R", "B", 1)):
        rec["stats"] = None
    elif arm == "R":
        rec["stats"] = _stats(0.0)
    elif arm == "C":
        rec["stats"] = _stats(1.0)
    else:
        rec["stats"] = _stats(0.9 if arm == "F" else 1.2, rho=0.9)
    if variant == "A":
        if (arm, draw) == ("R", 1):
            rec["replay"] = {"equals_step": [], "evidence": _replay_ev("R")}
        else:
            q = {"R": 0.0, "C": 1.0, "F": 0.9, "FS": 0.95}[arm]
            rec["replay"] = {"stats": _replay_stats(q, rho=0.9 if arm in ("F", "FS") else None), "evidence": _replay_ev(arm)}
    rec["saved"] = {} if knob else {n: "f" * 64 for n in rr.SAVES.get((arm, variant, draw), [])}
    return rec


def _key(stage, arm="R", variant="A", draw=1, knob=None):
    if stage == "capture":
        return ("capture",)
    if stage == "swaps":
        return ("swaps", arm)
    return ("step", arm, variant, draw, knob)


@functools.lru_cache(maxsize=None)
def _clean_json():
    procs = {_key("capture"): _receipt("capture")}
    for _s, arm, variant, draw, knob in rr.MAIN:
        procs[_key("step", arm, variant, draw, knob)] = _receipt("step", arm, variant, draw, knob)
    return json.dumps([[list(k), v] for k, v in procs.items()])


def _clean():
    return {tuple(k): v for k, v in json.loads(_clean_json())}


def _reduce(mutate=None, procs=None):
    procs = _clean() if procs is None else procs
    if mutate:
        mutate(procs)
    return rr.reduce_run(procs)


F1, F2, C1, C2 = rr.MAIN[2], rr.MAIN[5], rr.MAIN[1], rr.MAIN[4]
R1, R2, RB, CB, FB, FS = rr.MAIN[0], rr.MAIN[3], rr.MAIN[6], rr.MAIN[7], rr.MAIN[8], rr.MAIN[9]


def _set(rec, stat, layer, **kw):
    """One statistic of a step's end-to-end table."""
    row = rec["stats"][stat] if layer == "model" else rec["stats"]["layers"][layer][stat]
    row.update(kw)


# --------------------------------------------------------------------------- #
# the clean run
# --------------------------------------------------------------------------- #

def test_a_clean_run_holds_the_gate_and_the_reference_repeats():
    doc = _reduce()
    assert doc["run_void"] == [], doc["run_void"]
    assert doc["verdicts"] == {"P1": "HELD", "P2": "HELD", "P3": "REPORTED", "P4": "REPORTED", "P5": "UNTESTED",
                               "P6": "REPORTED"}
    p1 = doc["numbers"]["P1"]
    assert set(p1["draws"]) == {"step_F_A_1", "step_F_A_2"}
    for d in p1["draws"].values():
        assert d["n_a"] == 1 + 7 * L and d["n_b"] == 7 * L and d["replay_read"] and not (d["a_failing"] or d["b_failing"])
        assert d["worst_a"][2] == pytest.approx(0.9) and d["worst_a"][3] == pytest.approx(0.9)
    assert p1["localisation"] == {"replay_layers": [], "unrouted_layers": [], "refused_layers": [], "e2e_layers": []}
    assert doc["licence"][0].startswith("the reference repeats itself") and doc["licence"][1].startswith("under the lock")
    assert rr.next_steps(doc) == {"swaps": 0, "knobs": 0}
    assert doc["numbers"]["P4"]["step_R_A_1"][0]["flipped"] == [0, 0] and doc["numbers"]["P4"]["step_F_A_1"][5]["flipped"] == [3, 3]


# --------------------------------------------------------------------------- #
# P1: the rule, its edges, rho, the zero cases
# --------------------------------------------------------------------------- #

def test_the_bar_is_twice_the_envelope_inclusive():
    doc = _reduce(lambda p: _set(p[F1], "moe_out", 17, d_R=2.0 * E0, d_C=1.5 * E0))
    assert doc["verdicts"]["P1"] == "HELD", doc["numbers"]["P1"]
    doc = _reduce(lambda p: _set(p[F1], "moe_out", 17, d_R=2.0001 * E0, d_C=1.5 * E0))
    assert doc["verdicts"]["P1"] == "FALSIFIED"
    row = doc["numbers"]["P1"]["draws"]["step_F_A_1"]["a_failing"][0]
    assert (row["where"], row["stat"]) == (17, "moe_out") and row["rho"] == pytest.approx(1.5)
    assert doc["numbers"]["P1"]["localisation"]["e2e_layers"] == [17]
    assert rr.next_steps(doc) == {"swaps": 1, "knobs": 0}
    assert any(x.startswith("the fused path is further from the reference") for x in doc["licence"])


def test_rho_above_one_inside_the_envelope_holds_and_beyond_it_is_falsified():
    """The registered reading: a candidate further from C than R is (rho > 1) passes when it stays within 2e, and fails
    beyond it whatever rho is; by the triangle inequality every failure has rho > 1."""
    doc = _reduce(lambda p: _set(p[F2], "down_lora_A", 40, d_R=1.9 * E0, d_C=1.8 * E0))
    assert doc["verdicts"]["P1"] == "HELD"
    assert doc["numbers"]["P1"]["draws"]["step_F_A_2"]["worst_a"][3] == pytest.approx(1.8)
    doc = _reduce(lambda p: _set(p[F2], "down_lora_A", 40, d_R=2.5 * E0, d_C=2.2 * E0))
    assert doc["verdicts"]["P1"] == "FALSIFIED"
    assert doc["numbers"]["P1"]["draws"]["step_F_A_2"]["a_failing"][0]["rho"] == pytest.approx(2.2)


def test_a_comparison_of_zeros_is_void_never_agreement():
    """dgrad-gate's 0-vs-0 gap: a statistic whose reference norm is zero cannot be read, and the gate cannot hold."""
    def zero(p):
        for k in (F1, C1):
            _set(p[k], "gate_up_lora_A", 3, ref_norm=0.0, x_norm=0.0, d_R=None, d_C=None)
    doc = _reduce(zero)
    assert doc["verdicts"]["P1"] == "VOID"
    void = doc["numbers"]["P1"]["draws"]["step_F_A_1"]["a_void"]
    assert void[0]["where"] == 3 and "never agreement" in void[0]["why"]
    assert rr.judge({"ref_norm": 0.0, "d_R": 0.0}, {"ref_norm": 0.0, "d_R": 0.0})["verdict"] == "void"


def test_an_empty_envelope_is_void_and_a_failure_elsewhere_still_falsifies():
    doc = _reduce(lambda p: _set(p[C1], "w_grad", 8, d_R=0.0))
    assert doc["verdicts"]["P1"] == "VOID" and "envelope is empty" in doc["numbers"]["P1"]["draws"]["step_F_A_1"]["a_void"][0]["why"]

    def both(p):
        _set(p[C1], "w_grad", 8, d_R=0.0)
        _set(p[F1], "emb_grad", "model", d_R=3 * E0, d_C=2.5 * E0)
    assert _reduce(both)["verdicts"]["P1"] == "FALSIFIED"


def test_the_loss_is_reported_beside_the_gate_and_never_gated():
    """RLG-PREREG.md, "the loss": one number, whose ratio to its envelope does not concentrate (Stage 0's correct code reads
    0.86 to 30 times it across adapter draws). It is reported with d / e and rho; it neither fails nor voids the gate."""
    doc = _reduce(lambda p: _set(p[F1], "loss", "model", d_R=30 * E0, d_C=29 * E0))
    assert doc["verdicts"]["P1"] == "HELD", doc["numbers"]["P1"]["draws"]["step_F_A_1"]
    row = doc["numbers"]["P1"]["draws"]["step_F_A_1"]["loss_reported"]
    assert row["verdict"] == "reported" and row["ratio"] == pytest.approx(30) and row["rho"] == pytest.approx(29)
    assert all(r["stat"] != "loss" for r in rr.gate_e2e(_clean()[F1]["stats"], _clean()[C1]["stats"]))
    doc = _reduce(lambda p: _set(p[F1], "loss", "model", ref_norm=0.0))
    assert doc["verdicts"]["P1"] == "HELD" and doc["numbers"]["P1"]["draws"]["step_F_A_1"]["loss_reported"]["verdict"] == "void"
    doc = _reduce(lambda p: _set(p[FS], "loss", "model", d_R=6 * E0, d_C=5 * E0))
    assert doc["numbers"]["P6"]["n_beyond"] == 0 and doc["numbers"]["P6"]["loss_reported"]["ratio"] == pytest.approx(6)
    assert rr.next_steps(doc) == {"swaps": 0, "knobs": 0}


def test_clause_b_alone_falsifies_and_names_the_layer():
    def m(p):
        p[F2]["replay"]["stats"][9]["gate_up_lora_B"].update(d_R=2.7 * RE0, d_C=2.6 * RE0)
    doc = _reduce(m)
    assert doc["verdicts"]["P1"] == "FALSIFIED"
    assert doc["numbers"]["P1"]["localisation"]["replay_layers"] == [9]
    assert doc["numbers"]["P1"]["draws"]["step_F_A_2"]["a_failing"] == []


def test_a_reference_replay_that_is_not_its_own_step_voids_clause_b_and_the_gate():
    doc = _reduce(lambda p: p[R1]["replay"].update(equals_step=[[4, "h_grad"]]))
    assert doc["verdicts"]["P1"] == "VOID" and any("clause (b) is VOID" in n for n in doc["run_void"])


def test_a_gradient_on_an_unrouted_expert_fails_the_candidate_and_voids_the_reference():
    doc = _reduce(lambda p: p[F1]["evidence"]["layers"][3].update(unrouted_nonzero=2))
    assert doc["verdicts"]["P1"] == "FALSIFIED" and doc["numbers"]["P1"]["localisation"]["unrouted_layers"] == [3]
    doc = _reduce(lambda p: p[C1]["evidence"]["layers"][3].update(unrouted_nonzero=2))
    assert doc["verdicts"]["P1"] == "VOID" and any("unrouted experts" in n for n in doc["run_void"])


def test_a_candidate_that_does_not_consume_the_forced_routes_is_refused_and_named():
    """The rows-per-expert check: a path that re-derives its own top-k is refused at its layer, not passed."""
    doc = _reduce(lambda p: p[F1]["evidence"]["layers"][21].update(rows_ok=1))
    assert doc["verdicts"]["P1"] == "VOID"
    assert doc["numbers"]["P1"]["localisation"]["refused_layers"] == [21]
    assert any("rows per expert are not bincount" in w for w in doc["numbers"]["P1"]["refused"])

    def also(p):
        p[F1]["evidence"]["layers"][21].update(rows_ok=1)
        _set(p[F2], "emb_grad", "model", d_R=4 * E0, d_C=3.5 * E0)
    assert _reduce(also)["verdicts"]["P1"] == "FALSIFIED", "a failure in the other draw is a failure"


def test_an_envelope_with_fewer_layers_than_the_model_cannot_hold_the_gate():
    """337 and 336 gated statistics are registered: a table that reads fewer is VOID, never a smaller HELD."""
    doc = _reduce(lambda p: p[C1]["stats"].update(layers=p[C1]["stats"]["layers"][:47]))
    assert doc["verdicts"]["P1"] == "VOID" and doc["numbers"]["P1"]["draws"]["step_F_A_1"]["n_a"] == 1 + 7 * 47
    doc = _reduce(lambda p: p[C1]["replay"].update(stats=p[C1]["replay"]["stats"][:10]))
    assert doc["verdicts"]["P1"] == "VOID"


def test_a_missing_candidate_draw_voids_the_gate():
    def m(p):
        del p[F2]
    doc = _reduce(m)
    assert doc["verdicts"]["P1"] == "VOID" and "step_F_A_2: the receipt is missing" in doc["run_void"]


def test_the_swaps_run_after_a_failure_and_never_after_a_void():
    """RLG-PREREG.md, processes: "the swaps, only after a gate FAIL (P1 FALSIFIED)". A VOID gate is not a failure: 96 more
    steps would localise nothing."""
    def void(p):
        del p[F2]
    assert _reduce(void)["verdicts"]["P1"] == "VOID" and rr.next_steps(_reduce(void))["swaps"] == 0
    failed = _reduce(lambda p: _set(p[F1], "moe_out", 9, d_R=3 * E0, d_C=2.5 * E0))
    assert failed["verdicts"]["P1"] == "FALSIFIED" and rr.next_steps(failed)["swaps"] == 1


# --------------------------------------------------------------------------- #
# P2 and the repeats
# --------------------------------------------------------------------------- #

def test_a_reference_that_does_not_repeat_itself_falsifies_p2_and_voids_the_lane():
    doc = _reduce(lambda p: p[R2]["hashes"]["layers"][30].update(down_lora_B="moved"))
    assert doc["verdicts"]["P2"] == "FALSIFIED" and doc["verdicts"]["P1"] == "VOID"
    assert doc["numbers"]["P2_differing"] == ["L30.down_lora_B"]
    assert doc["licence"][0].startswith("the lane is VOID") and doc["licence"][-1].startswith("nothing is licensed")
    assert _reduce(lambda p: p[R2]["hashes"].update(loss="other"))["verdicts"]["P2"] == "FALSIFIED"


def test_r2_missing_voids_p2_and_the_gate():
    def m(p):
        del p[R2]
    assert _reduce(m)["verdicts"]["P1"] == _reduce(m)["verdicts"]["P2"] == "VOID"


def test_a_tensor_missing_from_both_reference_draws_is_not_a_repeat():
    """Two absent hashes are not two equal tensors: P2 reads only what both draws recorded."""
    def m(p):
        p[R1]["hashes"]["layers"][7]["w_grad"] = None
        p[R2]["hashes"]["layers"][7]["w_grad"] = None
    doc = _reduce(m)
    assert doc["verdicts"]["P2"] != "HELD" and doc["verdicts"]["P1"] == "VOID"
    assert "L7.w_grad" in doc["numbers"]["P2_differing"]


@pytest.mark.parametrize("who", ["R0", "R1"])
def test_r0_or_r1_missing_voids_everything(who):
    def m(p):
        del p[("capture",) if who == "R0" else R1]
    assert set(_reduce(m)["verdicts"].values()) == {"VOID"}


def test_an_arm_c_that_does_not_repeat_itself_voids_the_gate():
    doc = _reduce(lambda p: p[C2]["hashes"]["layers"][2].update(w_grad="moved"))
    assert doc["verdicts"]["P1"] == "VOID" and doc["verdicts"]["P2"] == "HELD"
    assert any("envelope is not one function" in n for n in doc["run_void"])


def test_c1_missing_voids_the_gate_and_the_shipped_defaults():
    def m(p):
        del p[C1]
    doc = _reduce(m)
    assert doc["verdicts"]["P1"] == "VOID" and doc["verdicts"]["P6"] == "VOID" and doc["verdicts"]["P2"] == "HELD"


# --------------------------------------------------------------------------- #
# binding
# --------------------------------------------------------------------------- #

def _breaks(rec, why):
    env, ev = rec["env"], rec["evidence"]["layers"]
    if why == "absmax compressed in the env":
        env["E4B_ABSMAX_DQ"] = "1"
    elif why == "a fusion on in arm F":
        env.pop("E4B_FUSED_RMSNORM", None)
    elif why == "tf32":
        env["allow_tf32_at_receipt"] = True
    elif why == "cublas":
        env["CUBLAS_WORKSPACE_CONFIG"] = ":0:0"
    elif why == "no det gather":
        env["E4B_TRAIN_DET_GATHER_after"] = None
    elif why == "checkpoint offload set":
        env["E4B_CKPT_OFFLOAD"] = "1"
    elif why == "47 patched":
        rec["prep"]["patched_now"] = 47
    elif why == "a skip":
        rec["prep"]["fast_train_stats"]["skipped"] = {"blocksize 128 != 64": 1}
    elif why == "absmax compressed":
        rec["prep"]["fast_train_stats"]["absmax_dq"] = {"compressed": 48}
    elif why == "other adapters":
        rec["prep"]["adapters_sha256"] = rec["adapters_sha256_now"] = "b" * 64
    elif why == "adapters moved":
        rec["adapters_sha256_now"] = "c" * 64
    elif why == "another lock":
        rec["lock_file"] = {rr.LOCK_FILE: "2" * 64}
    elif why == "token ids":
        rec["fixture"]["token_ids_sha256"] = "u" * 64
    elif why == "versions":
        rec["versions"] = {"torch": "y", "transformers": "5.18.0"}
    elif why == "router trainable":
        rec["model"]["trainable"] = sorted(list(rr.LORA_NAMES) + ["weight"])
    elif why == "no checkpointing":
        rec["model"]["gradient_checkpointing"] = False
    elif why == "aux loss on":
        rec["model"]["output_router_logits"] = True
    elif why == "other bytes handed":
        ev[11]["forced_seen"] = 1
    elif why == "kernel calls short":
        ev[11]["kernel_calls"] = 3
    elif why == "a leaf accumulated twice":
        ev[11]["fires"]["w"] = 2
    elif why == "an adapter accumulated twice":
        ev[11]["fires"]["down_lora_A"] = 2
    elif why == "no embeddings gradient":
        rec["evidence"]["emb_fires"] = 0
    elif why == "fp32 router":
        ev[11]["router_logits_dtype"] = "torch.float32"
    elif why == "the experts never finished":
        ev[11]["experts_done"] = 0
    elif why == "dataset":
        rec["fixture"]["ds_sha256"] = "0" * 64
    elif why == "order switch":
        rec["reference_order_calls"] = 2
    elif why == "the router's recompute differs":
        ev[11]["router_recompute_equal"] = False
    elif why == "the MoE output's recompute differs":
        ev[11]["out_recompute_equal"] = False
    else:
        raise AssertionError(why)


F_BREAKS = ("absmax compressed in the env", "a fusion on in arm F", "tf32", "cublas", "no det gather", "checkpoint offload set",
            "47 patched", "a skip", "absmax compressed", "other adapters", "adapters moved", "another lock", "token ids",
            "versions", "router trainable", "no checkpointing", "aux loss on", "other bytes handed", "kernel calls short",
            "a leaf accumulated twice", "an adapter accumulated twice", "no embeddings gradient", "fp32 router",
            "the experts never finished", "dataset", "order switch")


@pytest.mark.parametrize("why", F_BREAKS)
def test_a_binding_failure_in_a_candidate_draw_refuses_it_and_voids_the_gate(why):
    doc = _reduce(lambda p: _breaks(p[F1], why))
    assert doc["verdicts"]["P1"] == "VOID" and doc["verdicts"]["P2"] == "HELD", (why, doc["run_void"])
    assert doc["numbers"]["P1"]["refused"] and any(n.startswith("step_F_A_1:") for n in doc["run_void"])


@pytest.mark.parametrize("why", ("tf32", "other adapters", "another lock", "a leaf accumulated twice", "fp32 router",
                                 "aux loss on", "no checkpointing", "the router's recompute differs",
                                 "the MoE output's recompute differs"))
def test_a_binding_failure_in_c1_voids_the_gate(why):
    doc = _reduce(lambda p: _breaks(p[C1], why))
    assert doc["verdicts"]["P1"] == "VOID", (why, doc["run_void"])
    assert any(n.startswith("step_C_A_1:") for n in doc["run_void"])


@pytest.mark.parametrize("why", ("the router's recompute differs", "the MoE output's recompute differs"))
def test_a_reference_whose_checkpoint_recompute_differs_from_its_forward_does_not_bind(why):
    """RLG-PREREG.md, binding checks: "The reference's recompute equals its forward (its own top-8 sets and its MoE
    outputs), for arms R and C". In R1 it voids everything; the fused arms are not held to it (e4b's reentrant checkpoint)."""
    doc = _reduce(lambda p: _breaks(p[R1], why))
    assert set(doc["verdicts"].values()) == {"VOID"}, (why, doc["verdicts"])
    assert any("recompute differs from the forward" in n for n in doc["run_void"])
    assert _reduce(lambda p: _breaks(p[F1], why))["verdicts"]["P1"] == "HELD"


def test_arm_c_with_a_base_left_at_bf16_or_a_bf16_projection_does_not_bind():
    def m(p):
        p[C1]["prep"]["compute_dtypes"][5] = "torch.bfloat16"
    assert _reduce(m)["verdicts"]["P1"] == "VOID"
    doc = _reduce(lambda p: p[C1]["evidence"]["layers"][6].update(
        project_calls={"torch.float32|torch.float32": 38, "torch.bfloat16|torch.bfloat16": 2}))
    assert doc["verdicts"]["P1"] == "VOID" and any("arm C's" in n for n in doc["run_void"])


def test_r1_whose_forward_is_not_r0_s_voids_everything():
    doc = _reduce(lambda p: p[R1]["hashes"]["layers"][12].update(moe_out="moved"))
    assert set(doc["verdicts"].values()) == {"VOID"}
    assert any("does not reproduce R0's forward bytes" in n for n in doc["run_void"])


# --------------------------------------------------------------------------- #
# P3 .. P6
# --------------------------------------------------------------------------- #

def test_variant_b_is_reported_against_its_own_envelope_without_a_bar():
    doc = _reduce(lambda p: _set(p[FB], "moe_in_grad", 44, d_R=5 * E0, d_C=4.5 * E0))
    assert doc["verdicts"]["P3"] == "REPORTED" and doc["verdicts"]["P1"] == "HELD"
    assert doc["numbers"]["P3"]["n_beyond"] == 1 and doc["numbers"]["P3"]["beyond"][0]["where"] == 44


def test_variant_b_whose_reference_is_not_r0_s_forward_is_void():
    doc = _reduce(lambda p: p[RB]["hashes"].update(loss="moved"))
    assert doc["verdicts"]["P3"] == "VOID" and doc["verdicts"]["P1"] == "HELD"


def test_the_swaps_are_reported_and_name_their_sites():
    def m(p):
        _set(p[F1], "moe_out", 30, d_R=3 * E0, d_C=2.8 * E0)
        p[("swaps", "C")] = _receipt("swaps", "C")
        p[("swaps", "F")] = _receipt("swaps", "F")
        p[("swaps", "F")]["sites"][30]["stats"]["layers"][30]["moe_out"].update(d_R=2.5 * E0)
        p[("swaps", "F")]["sites"][12]["stats"]["layers"][13]["moe_out"].update(d_R=9 * E0)   # another layer's: not judged
    doc = _reduce(m)
    assert doc["verdicts"]["P1"] == "FALSIFIED" and doc["verdicts"]["P5"] == "REPORTED"
    assert doc["numbers"]["P1"]["localisation"]["swap_sites"] == [30]
    assert doc["numbers"]["P5"]["F"]["emb_grad"]["residual"] == 0.2

    def half(p):
        p[("swaps", "F")] = _receipt("swaps", "F")
    assert _reduce(half)["verdicts"]["P5"] == "VOID"


def test_a_swap_site_that_runs_the_wrong_arm_does_not_bind():
    def m(p):
        p[("swaps", "C")] = _receipt("swaps", "C")
        p[("swaps", "F")] = _receipt("swaps", "F")
        p[("swaps", "F")]["sites"][4]["switched_on"] = 0
    doc = _reduce(m)
    assert doc["verdicts"]["P5"] == "VOID" and any(n.startswith("swaps_F: site L4") for n in doc["run_void"])


def test_the_shipped_defaults_beyond_the_envelope_send_the_box_to_the_knobs():
    doc = _reduce(lambda p: _set(p[FS], "emb_grad", "model", d_R=6 * E0, d_C=5 * E0))
    assert doc["verdicts"]["P6"] == "REPORTED" and doc["verdicts"]["P1"] == "HELD"
    assert rr.next_steps(doc) == {"swaps": 0, "knobs": 1}

    def knobs(p):
        _set(p[FS], "emb_grad", "model", d_R=6 * E0, d_C=5 * E0)
        for short in rr.KNOBS:
            p[("step", "FS", "A", 1, short)] = _receipt("step", "FS", "A", 1, short)
    doc = _reduce(knobs)
    assert set(doc["numbers"]["P6"]["knobs"]) == set(rr.KNOBS) and doc["run_void"] == []


def test_a_knob_toggle_with_the_wrong_knob_off_does_not_bind():
    def m(p):
        rec = _receipt("step", "FS", "A", 1, "QKV")
        rec["env"]["E4B_FUSED_ROPE"] = "0"
        p[("step", "FS", "A", 1, "QKV")] = rec
    doc = _reduce(m)
    assert "QKV" not in doc["numbers"]["P6"]["knobs"] and any("E4B_FUSED_ROPE" in n for n in doc["run_void"])


def test_the_would_be_log_is_void_without_its_receipts():
    def m(p):
        del p[F1]
    assert _reduce(m)["verdicts"]["P4"] == "VOID"


# --------------------------------------------------------------------------- #
# the files
# --------------------------------------------------------------------------- #

def _write_run(tmp_path, procs):
    (tmp_path / "receipts").mkdir()
    for k, rec in procs.items():
        (tmp_path / "receipts" / f"{rr.tag(k)}.json").write_text(json.dumps(rec))


def test_load_run_main_and_next_read_a_run_directory(tmp_path, capsys):
    _write_run(tmp_path, _clean())
    assert rr.main(["rlg_reduce.py", str(tmp_path)]) == 0
    doc = json.loads((tmp_path / "rlg_verdict.json").read_text())
    assert doc["verdicts"]["P1"] == "HELD"
    capsys.readouterr()
    assert rr.main(["rlg_reduce.py", str(tmp_path), "--next"]) == 0
    assert capsys.readouterr().out.strip() == "RLG_NEXT swaps=0 knobs=0 P1=HELD"
    assert rr.main(["rlg_reduce.py"]) == 2 and rr.main(["rlg_reduce.py", str(tmp_path), "--later"]) == 2


def test_two_receipts_claiming_one_process_bind_nothing(tmp_path):
    procs = _clean()
    _write_run(tmp_path, procs)
    (tmp_path / "receipts" / "step_F_A_9.json").write_text(json.dumps(procs[F2]))
    loaded = rr.load_run(tmp_path)
    assert loaded[F2]["schema"] == "duplicate"
    assert rr.reduce_run(loaded)["verdicts"]["P1"] == "VOID"


def test_tags_and_keys_agree_with_the_box_script():
    script = (RLG / "rlg_run.sh").read_text()
    for k in [("capture",)] + list(rr.MAIN):
        assert f"proc {rr.tag(k)} " in script, rr.tag(k)
    assert rr.tag(("step", "FS", "A", 1, "QKV")) == "step_FS_A_1_offQKV" and 'proc "step_FS_A_1_off$K"' in script
    assert "proc swaps_C swaps --arm C" in script and "proc swaps_F swaps --arm F" in script
    for k in [("capture",), ("swaps", "C")] + list(rr.MAIN):
        rec = _receipt(*((k[0],) if k[0] == "capture" else (k[0], k[1]) if k[0] == "swaps" else k))
        assert rr.key_of(rec) == k


# --------------------------------------------------------------------------- #
# the constants against the registration and the measure script
# --------------------------------------------------------------------------- #

def _measure_constants():
    """rlg_measure.py's module-level constants: it imports only the standard library at module level (torch inside its
    functions), so it loads here without torch."""
    spec = importlib.util.spec_from_file_location("rlg_measure_constants", RLG / "rlg_measure.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return vars(mod)


def test_the_reducer_the_measure_script_and_the_registration_agree():
    mc = _measure_constants()
    assert (mc["BATCH"], mc["SEQ"], mc["N_LAYERS"], mc["N_EXPERTS"], mc["TOP_K"]) == (rr.BATCH, rr.SEQ, L, rr.N_EXPERTS, rr.TOP_K)
    for name in ("ARM_DTYPE", "KNOBS", "FIXED_ENV", "CUBLAS", "LORA_NAMES", "LAYER_STATS", "GLOBAL_STATS", "REPLAY_STATS",
                 "QWEN_REV", "LOCK_FILE", "ARMS"):
        assert mc[name] == getattr(rr, name), name
    assert {k: [v] for k, v in mc["SAVED"].items()}.keys() <= rr.SAVES.keys()
    for key, names in rr.SAVES.items():
        want = [mc["SAVED"].get(key), mc["SMALL"].get(key), mc["REPLAY_SAVED"].get(key)]
        assert sorted(n for n in want if n) == sorted(names), key
    assert (mc["SEED_A"], mc["SEED_B"], mc["B_STD"], mc["LORA_R"], mc["LORA_ALPHA"]) == (2211, 77, 1e-2, 8, 16)
    prereg = (RLG / "RLG-PREREG.md").read_text()
    for text in ("d(F, R1) <= **2** x d(C1, R1)", f"**`{rr.DS_SHA256}`**", rr.QWEN_REV, "std **1e-2**",
                 "**FALSIFIED**, whatever rho is", "**3.60 USD**", "experts4bit-qlora#2211",
                 "**reported beside the gate, never gated**", f"**{len(rr.GATED_GLOBAL) + 7 * L} gated statistics",
                 f"**{len(rr.REPLAY_STATS) * L} in the local replay**"):
        assert text in prereg, text
    assert rr.ENVELOPE_K == 2 and rr.GATED_GLOBAL == ("emb_grad",) and "loss" in rr.GLOBAL_STATS
    script = (RLG / "rlg_run.sh").read_text()
    assert f"DS_ALPACA_SHA={rr.DS_SHA256}" in script and f"QWEN_REV={rr.QWEN_REV}" in script
    tc1 = (REPO / "bench" / "tc1" / "tc1_run.sh").read_text()
    assert f"DS_ALPACA_SHA=${{TC1_DS_ALPACA_SHA:-{rr.DS_SHA256}}}" in tc1, "the registered fixture is TC1's"
    rfm = (REPO / "bench" / "rfm" / "rfm_reduce.py").read_text()
    assert f'QWEN_REV = "{rr.QWEN_REV}"' in rfm and f'DS_SHA256 = "{rr.DS_SHA256}"' in rfm, "RFM's model pin and fixture"


def test_the_synthetic_receipts_bind():
    procs = _clean()
    r0 = procs[("capture",)]
    for k, rec in procs.items():
        assert rr.binding(rec, r0) == [], (k, rr.binding(rec, r0))
    for arm in ("C", "F"):
        assert rr.binding(_receipt("swaps", arm), r0) == [], arm
    assert copy.deepcopy(r0) == r0
