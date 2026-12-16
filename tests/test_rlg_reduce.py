# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RLG's reducer, self-tested on synthetic receipts before a real one exists (bench/rlg/RLG-PREREG.md, stop rules). Each
case below is one the registration names, with the verdict it names.

The synthetic run: every arm C statistic sits at the envelope E0 = 1e-2 of the reference R1 (its local replay at RE0 = 5e-3),
arm F at 0.9 of the envelope with rho 0.9 unless a case moves it, R2 repeating R1's hashes and C2 repeating C1's. Every
receipt carries the evidence a correct process leaves: the router ran twice per layer (the checkpoint's recompute), the
experts were handed the lock's bytes, the rows per expert were the forced bincount in every call that ran to the end (one for
the reference under Hugging Face's checkpoint, which stops its recompute early; two for the fused path under e4b's reentrant
one), each leaf got one gradient.

Amendment 4's families (OLMoE, Mixtral, Qwen3.6) run through the same builders with their own layer, expert and top-k
counts, revisions, router settings and family blocks (``fam=``); without a family the receipts are the registration's,
and the verdict bytes the reducer writes for them are pinned to the ones the reducer before Amendment 4 wrote
(``DEFAULT_VERDICT_SHA256``)."""
import copy
import functools
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RLG = REPO / "bench" / "rlg"
_spec = importlib.util.spec_from_file_location("rlg_reduce", RLG / "rlg_reduce.py")
rr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rr)

_fspec = importlib.util.spec_from_file_location("rlg_family", RLG / "rlg_family.py")
fam_table = importlib.util.module_from_spec(_fspec)
_fspec.loader.exec_module(fam_table)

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


def _layers(fam):
    return L if fam is None else fam_table.FAMILIES[fam]["layers"]


def _stats(q, rho=None, e=E0, n=L):
    """Every statistic at q x e (rho: d(X, C) / e)."""
    return {"loss": _dist(q * e, rho, e), "emb_grad": _dist(q * e, rho, e),
            "layers": [{s: _dist(q * e, rho, e) for s in rr.LAYER_STATS} for _ in range(n)]}


def _replay_stats(q, rho=None, e=RE0, n=L):
    return [{s: _dist(q * e, rho, e) for s in rr.REPLAY_STATS} for _ in range(n)]


def _family_ev(ev, fam, a):
    """Amendment 4's per-layer evidence: the weights' dtype the experts were handed; with a shared expert, the routed
    experts' two gradients (once each) and their output's recompute."""
    if fam is None:
        return ev
    row = fam_table.FAMILIES[fam]
    ev["weights_dtypes"] = [row["weights_dtype"]]
    if row["shared_expert"]:
        ev["fires"].update(xin=1, xout=1)
        ev["experts_out_recompute_equal"] = True
    return ev


def _layer_ev(arm, mode="locked", site=None, la=0, fam=None):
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


def _evidence(arm, mode="locked", site=None, fam=None):
    return {"layers": [_family_ev(_layer_ev(arm, mode, site, la), fam, arm if site is None or site == la else "R")
                       for la in range(_layers(fam))], "emb_fires": 1, "emb_requires_grad": True}


def _replay_ev(arm, n=L):
    fused = arm in ("F", "FS")
    dt = rr.ARM_DTYPE[arm]
    return [{"experts_calls": 1, "experts_done": 1, "forced_seen": 1, "rows_ok": 1, "kernel_calls": 2 if fused else 0,
             "project_calls": {} if fused else {f"{dt}|{dt}": 40}} for _ in range(n)]


def _hashes(tag, fam=None):
    hashed = rr.HASHED + (rr.SHARED_EXTRA if fam and fam_table.FAMILIES[fam]["shared_expert"] else ())
    return {"loss": f"{tag}-loss", "emb_grad": f"{tag}-emb",
            "layers": [{s: f"{tag}-L{la}-{s}" for s in hashed} for la in range(_layers(fam))]}


def _receipt(stage, arm="R", variant="A", draw=1, knob=None, fam=None):
    L = _layers(fam)                                     # noqa: N806 -- the family's depth shadows the registration's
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
    if fam is not None:                                  # Amendment 4: the family's model, router and block
        row = fam_table.FAMILIES[fam]
        rec["model"].update(id=row["model"], n_experts=row["experts"], top_k=row["top_k"], snapshot=row["revision"],
                            norm_topk_prob=row["norm_topk_prob"])
        rec["family"] = fam_table.expected_block(fam)
        rec["memory"] = {"max_reserved_bytes": None}
    if stage == "capture":
        rec.update(evidence=_evidence("R", mode="capture", fam=fam), hashes=_hashes("R", fam),
                   lock_sets_sha256=["s" * 64] * L, loss=1.0)
        if fam is not None:
            rec["lock_weights_dtypes"] = [fam_table.FAMILIES[fam]["weights_dtype"]] * L
        return rec
    if stage == "swaps":
        rec["sites"] = [{"layer": la, "switched_on": 1, "switched_off": 1, "evidence": _evidence(arm, site=la, fam=fam),
                         "stats": _stats(1.0 if arm == "C" else 0.9, n=L)} for la in range(L)]
        rec["additivity"] = {"loss": {"residual": 0.1}, "emb_grad": {"residual": 0.2}}
        return rec
    rec.update(evidence=_evidence(arm, fam=fam), hashes=_hashes(arm if arm in ("R", "C") else f"{arm}{draw}{variant}", fam),
               loss=1.0)
    if (arm, variant, draw) in (("R", "A", 1), ("R", "B", 1)):
        rec["stats"] = None
    elif arm == "R":
        rec["stats"] = _stats(0.0, n=L)
    elif arm == "C":
        rec["stats"] = _stats(1.0, n=L)
    else:
        rec["stats"] = _stats(0.9 if arm == "F" else 1.2, rho=0.9, n=L)
    if variant == "A":
        if (arm, draw) == ("R", 1):
            rec["replay"] = {"equals_step": [], "evidence": _replay_ev("R", L)}
        else:
            q = {"R": 0.0, "C": 1.0, "F": 0.9, "FS": 0.95}[arm]
            rec["replay"] = {"stats": _replay_stats(q, rho=0.9 if arm in ("F", "FS") else None, n=L),
                             "evidence": _replay_ev(arm, L)}
    rec["saved"] = {} if knob else {n: "f" * 64 for n in rr.SAVES.get((arm, variant, draw), [])}
    return rec


def _key(stage, arm="R", variant="A", draw=1, knob=None):
    if stage == "capture":
        return ("capture",)
    if stage == "swaps":
        return ("swaps", arm)
    return ("step", arm, variant, draw, knob)


@functools.lru_cache(maxsize=None)
def _clean_json(fam=None):
    procs = {_key("capture"): _receipt("capture", fam=fam)}
    for _s, arm, variant, draw, knob in rr.MAIN:
        procs[_key("step", arm, variant, draw, knob)] = _receipt("step", arm, variant, draw, knob, fam=fam)
    return json.dumps([[list(k), v] for k, v in procs.items()])


def _clean(fam=None):
    return {tuple(k): v for k, v in json.loads(_clean_json(fam))}


def _reduce(mutate=None, procs=None, fam=None, family=None):
    """A synthetic run through the reducer: receipts of ``fam``'s shape, read as the run of the staged ``family`` (by
    default the same one)."""
    procs = _clean(fam) if procs is None else procs
    if mutate:
        mutate(procs)
    return rr.reduce_run(procs, fam if family is None else family)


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


# --------------------------------------------------------------------------- #
# Amendment 4: the registration's verdict bytes do not move
# --------------------------------------------------------------------------- #

def _swaps_named(p):
    _set(p[F1], "moe_out", 30, d_R=3 * E0, d_C=2.8 * E0)
    p[("swaps", "C")] = _receipt("swaps", "C")
    p[("swaps", "F")] = _receipt("swaps", "F")
    p[("swaps", "F")]["sites"][30]["stats"]["layers"][30]["moe_out"].update(d_R=2.5 * E0)


def _knobs_run(p):
    _set(p[FS], "emb_grad", "model", d_R=6 * E0, d_C=5 * E0)
    for short in rr.KNOBS:
        p[("step", "FS", "A", 1, short)] = _receipt("step", "FS", "A", 1, short)


def _wrong_knob(p):
    rec = _receipt("step", "FS", "A", 1, "QKV")
    rec["env"]["E4B_FUSED_ROPE"] = "0"
    p[("step", "FS", "A", 1, "QKV")] = rec


def _wrong_arm_swap(p):
    p[("swaps", "C")] = _receipt("swaps", "C")
    p[("swaps", "F")] = _receipt("swaps", "F")
    p[("swaps", "F")]["sites"][4]["switched_on"] = 0


def _drop(*keys):
    def m(p):
        for k in keys:
            del p[k]
    return m


def _zeros(p):
    for k in (F1, C1):
        _set(p[k], "gate_up_lora_A", 3, ref_norm=0.0, x_norm=0.0, d_R=None, d_C=None)


def _empty_and_fail(p):
    _set(p[C1], "w_grad", 8, d_R=0.0)
    _set(p[F1], "emb_grad", "model", d_R=3 * E0, d_C=2.5 * E0)


def _refused_and_fail(p):
    p[F1]["evidence"]["layers"][21].update(rows_ok=1)
    _set(p[F2], "emb_grad", "model", d_R=4 * E0, d_C=3.5 * E0)


# Every verdict path the registration's tests walk, as mutations of the clean synthetic run.
DEFAULT_SCENARIOS = {
    "clean": None,
    "bar_inclusive": lambda p: _set(p[F1], "moe_out", 17, d_R=2.0 * E0, d_C=1.5 * E0),
    "bar_exceeded": lambda p: _set(p[F1], "moe_out", 17, d_R=2.0001 * E0, d_C=1.5 * E0),
    "rho_inside": lambda p: _set(p[F2], "down_lora_A", 40, d_R=1.9 * E0, d_C=1.8 * E0),
    "rho_beyond": lambda p: _set(p[F2], "down_lora_A", 40, d_R=2.5 * E0, d_C=2.2 * E0),
    "zeros": _zeros,
    "empty_envelope": lambda p: _set(p[C1], "w_grad", 8, d_R=0.0),
    "empty_and_fail": _empty_and_fail,
    "loss_30x": lambda p: _set(p[F1], "loss", "model", d_R=30 * E0, d_C=29 * E0),
    "clause_b_alone": lambda p: p[F2]["replay"]["stats"][9]["gate_up_lora_B"].update(d_R=2.7 * RE0, d_C=2.6 * RE0),
    "replay_not_step": lambda p: p[R1]["replay"].update(equals_step=[[4, "h_grad"]]),
    "unrouted_F": lambda p: p[F1]["evidence"]["layers"][3].update(unrouted_nonzero=2),
    "unrouted_C": lambda p: p[C1]["evidence"]["layers"][3].update(unrouted_nonzero=2),
    "rows_refused": lambda p: p[F1]["evidence"]["layers"][21].update(rows_ok=1),
    "rows_refused_and_fail": _refused_and_fail,
    "fewer_layers": lambda p: p[C1]["stats"].update(layers=p[C1]["stats"]["layers"][:47]),
    "F2_missing": _drop(F2),
    "R2_differs": lambda p: p[R2]["hashes"]["layers"][30].update(down_lora_B="moved"),
    "R2_missing": _drop(R2),
    "R0_missing": _drop(("capture",)),
    "R1_missing": _drop(R1),
    "C2_differs": lambda p: p[C2]["hashes"]["layers"][2].update(w_grad="moved"),
    "C1_missing": _drop(C1),
    "R1_not_R0": lambda p: p[R1]["hashes"]["layers"][12].update(moe_out="moved"),
    "R1_recompute": lambda p: _breaks(p[R1], "the router's recompute differs"),
    "variant_b_beyond": lambda p: _set(p[FB], "moe_in_grad", 44, d_R=5 * E0, d_C=4.5 * E0),
    "rb_not_r0": lambda p: p[RB]["hashes"].update(loss="moved"),
    "swaps_named": _swaps_named,
    "swaps_half": lambda p: p.update({("swaps", "F"): _receipt("swaps", "F")}),
    "swap_wrong_arm": _wrong_arm_swap,
    "fs_beyond": lambda p: _set(p[FS], "emb_grad", "model", d_R=6 * E0, d_C=5 * E0),
    "knobs_run": _knobs_run,
    "wrong_knob": _wrong_knob,
    "p4_void": _drop(F1),
    **{f"F1_{why}": (lambda w: lambda p: _breaks(p[F1], w))(why) for why in F_BREAKS},
    **{f"C1_{why}": (lambda w: lambda p: _breaks(p[C1], w))(why) for why in ("tf32", "other adapters", "fp32 router",
                                                                           "the MoE output's recompute differs")},
}


def _verdict_sha(reducer, mutate):
    procs = _clean()
    if mutate:
        mutate(procs)
    return hashlib.sha256((json.dumps(reducer.reduce_run(procs), indent=1) + "\n").encode()).hexdigest()


# sha256 of the verdict document the reducer of ad9b44b5 (Amendment 1's kit, before Amendment 4) writes for each scenario,
# computed before the change: the changed reducer must write the same bytes for the registration's model.
DEFAULT_VERDICT_SHA256 = {
    'clean': "45fa622c952fbc8220e0ba38fc77d2a0239fac2216dced250564ae71e7666fce",
    'bar_inclusive': "a76bb5f87406796fec9743b8d99d12deb4b7dfcb3da7154255725d201a67136a",
    'bar_exceeded': "1f7b87a8c6f3d11a69c716ef4f147997499853f7a9a738d7c22fb509404afe56",
    'rho_inside': "1e1bf4f31c5c178a92402425dca5124780fbc12a274ee143f0e8693536cf0134",
    'rho_beyond': "262aa2a44ca55e1edcc3d9266f0bc347542a077d60e874a50a62de866d1d1836",
    'zeros': "cde4c3b1ef94b564fa56eb107893e4df33d8d1d3dbe3df4a3b43965fc3670ab2",
    'empty_envelope': "acecc61dd12c0106bc1b25522ced1d232c692f056e7ba155974ccac5472dc6a9",
    'empty_and_fail': "6b7375cae00debb84c4992ccda5246abfadc0e0e901c69950f47c09da67bc66e",
    'loss_30x': "79c982cb8ccdcb85bb1ac8e08e8c36369485043f90175a10298cb2b754b91222",
    'clause_b_alone': "3f735c5cbc1cb0a8a86a9fff3daba4f8f99b45f41ca31b57f15c92ef78991496",
    'replay_not_step': "4a6ae4a1206d35cbd3d7198ae27c7866f7b3639ec2d84c0bfdb7bde9af63b57d",
    'unrouted_F': "f8ad5ba8a5548d7b57e7d2e30dac3b5543ba8b5b4786417ac4f3682cf16440f7",
    'unrouted_C': "db9401447a33cc599819957612eb78ec8a215cdbd4323fe647596cea2b69d974",
    'rows_refused': "e5bb5f6091e5e0d93e10fcaf805293d99f8e7745358380f63030da2d0fe1c0cb",
    'rows_refused_and_fail': "376d4fd80b86eebb0084a217d8022b707f7654aaa4b73b8f4ec603db3b53f011",
    'fewer_layers': "5f3d0f7786d61ba25e66bc3d7cdfebf78f5e7afaaa081e66c000a38ceca2abb1",
    'F2_missing': "cefb4815acec80d312a34ef454bd71cb5b971dcaa14a2432c98fa373d51621c5",
    'R2_differs': "dba5f47cc901cd7c420bc31ea3521da296ffd9e057f8f36e67c7eb03a2a7e949",
    'R2_missing': "2eee54126ba93719c216cd42176780ce5659e2ca0c323ad0af07a205d4c1da45",
    'R0_missing': "37f6e5ef410a52c44ecb524d8d716fc03473137ab25ddcd025d8c335b9c7fb99",
    'R1_missing': "e739d96d7d31c9c5a09ef263489714432c24a81957456b65937a22a2a18fa243",
    'C2_differs': "f3959657fc81b78d83bd40f8b49641c8eddea96776bb9e485cf6b3bbb93887e6",
    'C1_missing': "9f20d5f528071660b240196eef27497d49fb7e77b22474676349c3cee1990dae",
    'R1_not_R0': "4c48c0e326817ece63cb4956ac8ca21f8689a3cb92f2fea6a2fa199270caa2a2",
    'R1_recompute': "82332b719c1446b50af48ef30decdbf403e50c4a059752a630cb628bffcfd745",
    'variant_b_beyond': "2c60b583ee50a794f464626e68abc079a5a1041fdd238cf3c8904e500f44d578",
    'rb_not_r0': "cb312b2d1914d680dfd5e00fd8f35cd86689144b7a48573f40a8e0e097f6a005",
    'swaps_named': "b343f16c36f21bc197b7ffb4a6428c00ddbb86a48a8bc843ca40b92ad8383d8d",
    'swaps_half': "28c96a9900c75c0c7d2fd58ef74f48c887867d00bdfe4982006f6129d306b49e",
    'swap_wrong_arm': "bedd9c26a4f25e997797d10b548cde39441944ef610c066db1d77b356514828a",
    'fs_beyond': "e9d837d6a46aee7bc0fed6816497d9767ff5fecaa8af505d4ae1332d7d8a4e10",
    'knobs_run': "75c0584078ca7f3fece3ff888b6209c05d27c925f38b972a83167fd86ee3fc2e",
    'wrong_knob': "148ea97912602cddedfe185e164906d5374302a91fd9cfbe065679476b50f5d0",
    'p4_void': "4c384c51d8401354e8c2c40ac339c030c0433e3e0973a30f30e1222c4d2a86bd",
    'F1_absmax compressed in the env': "60b17978899dd1005f901b44620c5cc7608eda2bc0c1e2d6003003338e362a8c",
    'F1_a fusion on in arm F': "daf9d0c42d134099d691a119038a131f8ab6960f1ddefca18e33934d99507166",
    'F1_tf32': "ad44a14c1aad6803c2eb4cb794a8633304a0b530141a20f2780806257880f45f",
    'F1_cublas': "13a03340817651658ea22bf025d664c6eddceef42e87852e5e6079a3fb6dd85d",
    'F1_no det gather': "fae9f0f43dadc136cafe9b4d713ae5d2c0133530cd8d30a75d26a7a779c423d0",
    'F1_checkpoint offload set': "e77e97310577d4dc0b7ef52cf76a69ab9daa0abda78b7e20d05f48576ef9ddfd",
    'F1_47 patched': "ad9cfc8da11ccc97aaeb626dc994dda44b70cb52537a717cab13e331a45d8fa6",
    'F1_a skip': "91437d16afee0b2a75b9fc3624cf6acb542845bdf824477ca1d0b98df2a7e7bc",
    'F1_absmax compressed': "5c2024a58919c1de367038d46a7ada183cf8f7fb167023921cf0d546f1ee542d",
    'F1_other adapters': "e2ce880b7c22a710117450a1fea4b300b44ab68cfa7579c5d16f568f0be1b75c",
    'F1_adapters moved': "6d3e1aacf6aafb2f1ad7c3d45d2ed78e4e3e09971d5a6f888e8c9d78ab01d5d3",
    'F1_another lock': "9d50ce9164562922f239fec2df21ec92bfc127ce6dfc710d0fabd27d39b676eb",
    'F1_token ids': "99fab18b3bb17f812bff483c947d2069b6b17e7a0945eb44689347c3ca175c8e",
    'F1_versions': "d1fc36ac691acd57afc781aa4edcc935622535318b53905812ca18bf4aef4705",
    'F1_router trainable': "08a5d851311abd54e0804bc7dab775592c0aaf75fbc72fb399c880010ca2c941",
    'F1_no checkpointing': "2e0f6c0a02b0e736bb1e4486710ad1472d1c277a4c6d039e2c9d7d336fe3f4ba",
    'F1_aux loss on': "67254831d37c54d4562c64e47f4faee419502a03ee9650a8a33f54e4c4ffd987",
    'F1_other bytes handed': "9d47adc59585e3b1d74e08ea2833587e45fcd7bafef489d5e2c58a2eb94e1a03",
    'F1_kernel calls short': "25f7564ebd25d80293809ae2f4ae494a70a6e451d27a92514481c8589c1dae1f",
    'F1_a leaf accumulated twice': "2c69ce4a7dabecf04ef2a9121563e582c8b44c330a8126ac609a9f2b8f8ed6cb",
    'F1_an adapter accumulated twice': "5e973936ac3a33932aae456fa6674b7db247610b6ee8868a259b82aa8541e2f6",
    'F1_no embeddings gradient': "a33691a344d10dc4a77af7db7d89fa84c8f8cfae286c9d08afb4414645b861ac",
    'F1_fp32 router': "7eb0a3d4ec730317b319d21c4d6fbf17c0ad7555ef698be916e26466c0582033",
    'F1_the experts never finished': "7d54008e2aee9e87caa45568d03d15a4a5dbd2d9245bdcd140ec6621d2a4f2ff",
    'F1_dataset': "7e9c0b1f80d8198b7a740f02d8b83c154750b5f56a802fa09a3ad649a36c32b4",
    'F1_order switch': "cdd23335823b824ad9ecdd05a7ff06e34ca52699f5c5bca037e89862c35eef7d",
    'C1_tf32': "35493cbd911a58790ff309df277678f7b90a60b1c3dc3fa3ee02d7f32cbeed8e",
    'C1_other adapters': "b5b361504b1530c8c10faf474443a9286fffbf3d14561b463c6ce8ff5621a8fd",
    'C1_fp32 router': "f31ddde31552cba5d4d5bc765e383173a43f7e1f509301b8b811c897dffd731c",
    "C1_the MoE output's recompute differs": "c61650050105d1d4396db4dc961a1311020aab6c8927843e221f752fff2f7762",
}



def test_the_registration_s_verdict_bytes_do_not_move():
    """RLG Amendment 4: without a family file the reducer is the registration's, byte for byte, on every verdict path."""
    assert set(DEFAULT_VERDICT_SHA256) == set(DEFAULT_SCENARIOS)
    moved = [name for name, m in DEFAULT_SCENARIOS.items() if _verdict_sha(rr, m) != DEFAULT_VERDICT_SHA256[name]]
    assert moved == [], moved


def test_the_pinned_scenarios_walk_every_verdict():
    seen = {p: set() for p in ("P1", "P2", "P3", "P4", "P5", "P6")}
    for m in DEFAULT_SCENARIOS.values():
        for p, v in _reduce(m)["verdicts"].items():
            seen[p].add(v)
    assert seen["P1"] == {"HELD", "FALSIFIED", "VOID"} and seen["P2"] == {"HELD", "FALSIFIED", "VOID"}
    assert {"REPORTED", "VOID"} <= seen["P3"] and {"REPORTED", "VOID"} <= seen["P4"] and {"REPORTED", "VOID"} <= seen["P6"]
    assert seen["P5"] == {"REPORTED", "UNTESTED", "VOID"}


# --------------------------------------------------------------------------- #
# Amendment 4: the families
# --------------------------------------------------------------------------- #

FAMILIES = ("olmoe", "mixtral", "qwen36")
AMENDMENT = (RLG / "RLG-PREREG-AMENDMENT-4.md").read_text()


@pytest.mark.parametrize("fam", FAMILIES)
def test_a_family_s_clean_run_holds_at_its_own_counts(fam):
    n = _layers(fam)
    doc = _reduce(fam=fam)
    assert doc["run_void"] == [], doc["run_void"]
    assert doc["verdicts"] == {"P1": "HELD", "P2": "HELD", "P3": "REPORTED", "P4": "REPORTED", "P5": "UNTESTED",
                               "P6": "REPORTED"} and doc["family"] == fam
    a, b = fam_table.gated_counts(n)
    assert f"**{a} / {b}**" in AMENDMENT, "the amendment's table"
    for d in doc["numbers"]["P1"]["draws"].values():
        assert (d["n_a"], d["n_b"]) == (a, b) and d["replay_read"] and d["unrouted_check"]["of"] == n
    held = [x for x in doc["licence"] if x.startswith("under the lock")]
    assert len(held) == 1 and fam_table.FAMILIES[fam]["model"] in held[0] and "Qwen3-30B-A3B's readings stand" in held[0]
    assert set(doc["numbers"]["P6"]["fusions"]) == {"rope", "rmsnorm", "qkv", "chunked_loss", "experts"}
    assert any("fusions that engaged here" in x for x in doc["licence"])
    r0 = _clean(fam)[("capture",)]
    for k, rec in _clean(fam).items():
        assert rr.binding(rec, r0, rr.Spec(fam)) == [], (k, rr.binding(rec, r0, rr.Spec(fam)))
    for arm in ("C", "F"):
        assert rr.binding(_receipt("swaps", arm, fam=fam), r0, rr.Spec(fam)) == []


def test_the_registration_s_counts_are_the_table_s_rule():
    assert fam_table.gated_counts(48) == (337, 336) == (len(rr.GATED_GLOBAL) + 7 * L, len(rr.REPLAY_STATS) * L)
    assert {f: fam_table.gated_counts(fam_table.FAMILIES[f]["layers"]) for f in FAMILIES} == {
        "olmoe": (113, 112), "mixtral": (225, 224), "qwen36": (281, 280)}


def _family_breaks(rec, why, fam):
    ev = rec["evidence"]["layers"]
    if why == "block":
        rec["family"]["hidden"] = 64
    elif why == "probe order":
        rec["family"]["outputs"] = ["weights", "logits", "indices"]
    elif why == "probe dtype":
        rec["family"]["weights_dtype"] = "torch.float16"
    elif why == "handed dtype":
        ev[5]["weights_dtypes"] = ["torch.bfloat16", "torch.float32"]
    elif why == "layers":
        rec["model"]["n_layers"] = rec["family"]["layers"] = 12
    elif why == "revision":
        rec["model"]["snapshot"] = rec["family"]["revision"] = "0" * 40
    elif why == "router class":
        rec["family"]["router"] = "transformers.models.qwen3_moe.modeling_qwen3_moe:Qwen3MoeTopKRouter"
    elif why == "norm_topk_prob":
        rec["model"]["norm_topk_prob"] = True
    elif why == "jitter":
        rec["family"]["jitter_noise"] = 0.01
    elif why == "model id":
        rec["model"]["id"] = "Qwen/Qwen3-30B-A3B"
    elif why == "no family block":
        del rec["family"]
    elif why == "experts input gradient twice":
        ev[7]["fires"]["xin"] = 2
    elif why == "experts output gradient missing":
        ev[7]["fires"]["xout"] = 0
    elif why == "experts recompute differs":
        ev[7]["experts_out_recompute_equal"] = False
    else:
        raise AssertionError(why)


COMMON_BREAKS = ("block", "probe order", "probe dtype", "handed dtype", "layers", "revision", "router class",
                 "norm_topk_prob", "model id", "no family block")
FAMILY_BREAK_CASES = ([(f, w) for f in FAMILIES for w in COMMON_BREAKS] + [("mixtral", "jitter")]
                      + [("qwen36", w) for w in ("experts input gradient twice", "experts output gradient missing")])


@pytest.mark.parametrize("fam,why", FAMILY_BREAK_CASES)
def test_a_family_binding_failure_refuses_the_candidate_and_voids_the_gate(fam, why):
    doc = _reduce(lambda p: _family_breaks(p[F1], why, fam), fam=fam)
    assert doc["verdicts"]["P1"] == "VOID" and doc["verdicts"]["P2"] == "HELD", (fam, why, doc["run_void"])
    assert doc["numbers"]["P1"]["refused"] and any(n.startswith("step_F_A_1:") for n in doc["run_void"])


@pytest.mark.parametrize("fam,why", [("olmoe", "handed dtype"), ("mixtral", "probe dtype"), ("qwen36", "block"),
                                     ("qwen36", "experts output gradient missing")])
def test_a_family_binding_failure_in_c1_voids_the_gate(fam, why):
    doc = _reduce(lambda p: _family_breaks(p[C1], why, fam), fam=fam)
    assert doc["verdicts"]["P1"] == "VOID" and any(n.startswith("step_C_A_1:") for n in doc["run_void"])


def test_the_reference_s_recompute_of_qwen36_s_experts_must_equal_its_forward_and_the_fused_arm_is_not_held_to_it():
    doc = _reduce(lambda p: _family_breaks(p[R1], "experts recompute differs", "qwen36"), fam="qwen36")
    assert set(doc["verdicts"].values()) == {"VOID"}
    assert _reduce(lambda p: _family_breaks(p[F1], "experts recompute differs", "qwen36"),
                   fam="qwen36")["verdicts"]["P1"] == "HELD"


@pytest.mark.parametrize("fam", FAMILIES)
def test_r0_s_lock_must_hold_the_stock_router_s_dtype(fam):
    """Variant A's leaf is R0's capture: R0's lock in another dtype than the family's stock router hands its experts
    voids everything."""
    other = "torch.bfloat16" if fam_table.FAMILIES[fam]["weights_dtype"] == "torch.float32" else "torch.float32"
    doc = _reduce(lambda p: p[("capture",)].update(lock_weights_dtypes=[other] * _layers(fam)), fam=fam)
    assert set(doc["verdicts"].values()) == {"VOID"} and any("R0's lock holds weights" in n for n in doc["run_void"])
    assert fam_table.FAMILIES["mixtral"]["weights_dtype"] == "torch.float32"
    assert {fam_table.FAMILIES[f]["weights_dtype"] for f in ("olmoe", "qwen36")} == {"torch.bfloat16"}


def test_a_family_s_receipts_without_its_file_and_the_registration_s_under_one_are_void():
    doc = rr.reduce_run(_clean("olmoe"), None)
    assert set(doc["verdicts"].values()) == {"VOID"} and "family" not in doc
    assert any("a family block ('olmoe') in a run with no staged family file" in n for n in doc["run_void"])
    doc = rr.reduce_run(_clean(None), "mixtral")
    assert set(doc["verdicts"].values()) == {"VOID"} and doc["family"] == "mixtral"
    assert any("not the staged family's (mixtral)" in n for n in doc["run_void"])
    doc = rr.reduce_run(_clean("qwen36"), "olmoe")
    assert set(doc["verdicts"].values()) == {"VOID"}


@pytest.mark.parametrize("text", ["RLG_FAMILY=gptoss\n", "RLG_FAMILY=olmoe\nRLG_FAMILY=mixtral\n", "RLG_FAMILY=olmoe\r\n",
                                  "RLG_FAMILY = olmoe\n", "", b"RLG_FAMILY=olm\xffoe\n"])
def test_a_staged_family_file_the_table_refuses_voids_the_run(tmp_path, text):
    _write_run(tmp_path, _clean("olmoe"))
    (tmp_path / "rlg_family.env").write_bytes(text if isinstance(text, bytes) else text.encode())
    fam, err = rr.load_family(tmp_path)
    assert fam is None and err
    assert rr.main(["rlg_reduce.py", str(tmp_path)]) == 0
    doc = json.loads((tmp_path / "rlg_verdict.json").read_text())
    assert set(doc["verdicts"].values()) == {"VOID"} and doc["run_void"][0].startswith("rlg_family.env: ")


@pytest.mark.parametrize("fam", FAMILIES)
def test_a_family_run_directory_is_read_with_its_staged_file(tmp_path, capsys, fam):
    _write_run(tmp_path, _clean(fam))
    (tmp_path / "rlg_family.env").write_text((RLG / f"family-{fam}" / "rlg_family.env").read_text())
    assert rr.load_family(tmp_path) == (fam, None)
    assert rr.main(["rlg_reduce.py", str(tmp_path)]) == 0
    doc = json.loads((tmp_path / "rlg_verdict.json").read_text())
    assert doc["family"] == fam and doc["verdicts"]["P1"] == "HELD" and doc["run_void"] == []
    capsys.readouterr()
    assert rr.main(["rlg_reduce.py", str(tmp_path), "--next"]) == 0
    assert capsys.readouterr().out.strip() == "RLG_NEXT swaps=0 knobs=0 P1=HELD"


def _unrouted(p, keys, per_layer):
    for k in keys:
        for la, e in enumerate(p[k]["evidence"]["layers"]):
            e["unrouted"] = per_layer(la)


def test_mixtral_s_unrouted_check_is_reported_and_never_counted_as_evidence():
    """RLG Amendment 4: at 512 tokens every Mixtral expert is routed, so the check reads nothing; registered as vacuous and
    not evidence. It still runs: a gradient on an unrouted slice in arm F still fails P1."""
    doc = _reduce(lambda p: _unrouted(p, (F1, F2), lambda la: 0), fam="mixtral")
    assert doc["verdicts"]["P1"] == "HELD"
    for d in doc["numbers"]["P1"]["draws"].values():
        assert d["unrouted_check"] == {"layers_read": [], "n_read": 0, "of": 32, "unrouted_experts": 0, "vacuous": True}
    assert any(x.startswith("the unrouted-slice check is not part of this family's evidence") and "nothing at 32 of 32" in x
               for x in doc["licence"])
    doc = _reduce(fam="mixtral")                       # even when it read something, Mixtral's check is not evidence
    assert any(x.startswith("the unrouted-slice check is not part of this family's evidence") for x in doc["licence"])

    def fail(p):
        _unrouted(p, (F1, F2), lambda la: 0)
        p[F1]["evidence"]["layers"][3].update(unrouted=1, unrouted_nonzero=1)
    doc = _reduce(fail, fam="mixtral")
    assert doc["verdicts"]["P1"] == "FALSIFIED" and doc["numbers"]["P1"]["localisation"]["unrouted_layers"] == [3]


def test_a_family_s_layers_with_no_unrouted_expert_are_named_in_the_licence():
    doc = _reduce(lambda p: _unrouted(p, (F1, F2), lambda la: 0 if la < 10 else 3), fam="olmoe")
    assert doc["verdicts"]["P1"] == "HELD"
    assert doc["numbers"]["P1"]["draws"]["step_F_A_1"]["unrouted_check"]["layers_read"] == list(range(10, 16))
    assert any(x.startswith("the unrouted-slice check read nothing at 10 of 16 layers") for x in doc["licence"])
    assert not any("unrouted-slice" in x for x in _reduce(fam="olmoe")["licence"]), "read at every layer: no note"


@pytest.mark.parametrize("fam", FAMILIES)
def test_an_empty_envelope_in_a_family_is_void_and_a_failure_elsewhere_still_falsifies(fam):
    doc = _reduce(lambda p: _set(p[C1], "w_grad", 2, d_R=0.0), fam=fam)
    assert doc["verdicts"]["P1"] == "VOID" and "envelope is empty" in doc["numbers"]["P1"]["draws"]["step_F_A_1"]["a_void"][0]["why"]

    def both(p):
        _set(p[C1], "w_grad", 2, d_R=0.0)
        p[F2]["replay"]["stats"][5]["down_lora_B"].update(d_R=2.5 * RE0, d_C=2.4 * RE0)
    doc = _reduce(both, fam=fam)
    assert doc["verdicts"]["P1"] == "FALSIFIED" and doc["numbers"]["P1"]["localisation"]["replay_layers"] == [5]


def test_p2_and_arm_c_s_repeat_read_qwen36_s_experts_tensors():
    doc = _reduce(lambda p: p[R2]["hashes"]["layers"][5].update(experts_in_grad="moved"), fam="qwen36")
    assert doc["verdicts"]["P2"] == "FALSIFIED" and doc["numbers"]["P2_differing"] == ["L5.experts_in_grad"]
    doc = _reduce(lambda p: p[C2]["hashes"]["layers"][9].update(experts_out="moved"), fam="qwen36")
    assert doc["verdicts"]["P1"] == "VOID" and doc["numbers"]["C_differing"] == ["L9.experts_out"]
    doc = _reduce(lambda p: p[R2]["hashes"]["layers"][5].pop("experts_out_grad"), fam="qwen36")
    assert doc["verdicts"]["P2"] == "FALSIFIED", "a tensor one draw did not record is not a repeat"


def test_p6_lists_the_fusions_that_engaged_on_the_family():
    stats = {"ROPE_TRAIN_STATS": {"patched_modules": 0, "calls": 0}, "RMSNORM_TRAIN_STATS": {"patched": 81, "calls": 9},
             "TRAIN_QKV_STATS": {"fused": 0, "refused": {"gated q_proj": 10}, "calls": 0},
             "CHUNKED_LM_LOSS_STATS": {"patched": 1, "refused": {}},
             "FAST_TRAIN_STATS": {"patched": 40, "skipped": {}, "recurrent_fallbacks": ["torch_chunk_gated_delta_rule"]}}
    doc = _reduce(lambda p: p[FS].update(kernel_stats=stats), fam="qwen36")
    f = doc["numbers"]["P6"]["fusions"]
    assert f["rope"] == {"patched_modules": 0} and f["rmsnorm"] == {"patched": 81}
    assert f["qkv"] == {"fused": 0, "refused": {"gated q_proj": 10}} and f["experts"]["recurrent_fallbacks"]
    assert "fusions" not in _reduce(lambda p: p[FS].update(kernel_stats=stats))["numbers"]["P6"], "the registration's P6"


def test_the_family_table_s_parser():
    assert fam_table.parse("# a comment\n\nRLG_FAMILY=qwen36\n") == "qwen36"
    for bad in ("RLG_FAMILY=qwen3\n", "RLG_FAMILY=olmoe\r\n", "RFM_FAMILY=olmoe\n", "RLG_FAMILY=olmoe extra\n", ""):
        with pytest.raises(ValueError):
            fam_table.parse(bad)
    for f in FAMILIES:
        fields = dict(zip(fam_table.FIELDS, fam_table.shell_fields(f)))
        row = fam_table.FAMILIES[f]
        assert (fields["name"], fields["tag"], fields["model"], fields["revision"]) == (f, f, row["model"], row["revision"])
        assert (int(fields["layers"]), int(fields["min_disk_gb"]), int(fields["proc_alarm_s"])) == (
            row["layers"], row["min_disk_gb"], row["proc_alarm_s"])
        assert row["revision"] == json.loads((REPO / "tests" / "fixtures" / "topology_controls" / "SOURCES.json").read_text())[
            {"olmoe": "olmoe-1b-7b-0924-instruct", "mixtral": "mixtral-8x7b-instruct-v0.1",
             "qwen36": "qwen3.6-35b-a3b"}[f]]["revision"]
    assert {f: fam_table.FAMILIES[f]["min_disk_gb"] for f in FAMILIES} == {"olmoe": 100, "mixtral": 130, "qwen36": 120}
    assert {f: fam_table.FAMILIES[f]["proc_alarm_s"] for f in FAMILIES} == {"olmoe": 2400, "mixtral": 2400, "qwen36": 3600}
    for f in FAMILIES:                                 # the amendment states each floor and bound
        assert f"**{fam_table.FAMILIES[f]['min_disk_gb']}**" in AMENDMENT
