# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""THE STAGE 0 GATE of lane RLG (bench/rlg/RLG-PREREG.md, "Stage 0"; #2211): the routing-locked parity gate on a CPU, USD 0,
plain test code, run before the registered box and on every change to the fused training path's composition.

What runs is the box harness's own code, in one process, on a tiny model:
- transformers' own ``Qwen3MoeForCausalLM`` (``output_router_logits`` false, ``norm_topk_prob`` true, Qwen3-30B-A3B's 128
  experts and top-8, four layers, hidden 64), each layer's experts an ``Experts4bit.from_float`` NF4 base under an
  ``ExpertsLoRA`` with bf16 adapters, as the resident load builds them (loader.py 1878-1882);
- ``bench/rlg/rlg_measure.py``: ``prepare`` (only the expert adapters train; A and B seeded, B ~ N(0, 1e-2); arm C sets every
  base's ``compute_dtype`` to fp32; arm F calls ``enable_fast_train`` with E4B_FUSED_ROPE, E4B_FUSED_RMSNORM,
  E4B_TRAIN_FUSE_QKV and E4B_CHUNKED_LM_LOSS at 0; gradient checkpointing on), ``Instrument`` (the lock on each
  ``mlp.gate``, the binding counters), ``run_step`` under ``E4B_TRAIN_DETERMINISTIC=1``, ``local_replay``, ``set_site``;
- ``bench/rlg/rlg_reduce.py``'s rule: ``judge`` (d(F, R) <= 2 x d(C, R), VOID on a zero norm or an empty envelope),
  ``gate_e2e`` (clause a), ``gate_replay`` (clause b), ``evidence_problems`` (the binding checks).

THE ONE STAND-IN. ``enable_fast_train``'s kernel, grouped-nf4-gemm's ``nf4_qlora.fused_grouped_lora``, needs CUDA and Triton
(fast.py 870), and tests/test_fused_train_parity.py skips the fused path on a CPU (its line 177) rather than substituting
anything: it runs only the kernel-free batched lane there. So this file substitutes the kernel and nothing else, behind its
signature: per group, bitsandbytes' NF4 dequantize of that expert to fp32 (the stored fp32 absmax), an fp32 GEMM, the result
in the activation's dtype (the kernel's contract: NF4 decoded to fp32, fp32 accumulation, a bf16 epilogue), plus
grouped-nf4-gemm's own ``_lora_delta_grouped_loop`` for the low-rank delta, added as ``fused_grouped_lora`` adds it. Its
backward is autograd's through those operations (the kernel's is the dgrad kernel or its exact loop). Everything else on the
candidate's path is fast.py's real ``fused_experts_train_forward``: the deterministic token gather (E4B_TRAIN_DET_GATHER=1
under the deterministic mode), the grouping, ``_epilogue``, ``_PermGather``, ``_ScatterCombine``.

THE MUTANTS, each a monkeypatch active only while the fused forward runs for ONE layer's experts (``MUTANT_LAYER``), never an
edit to a package file. Each must make the gate fail, and the localisation (the layers whose local replay fails, the sites
whose single swap fails, the layers a binding refusal names) must name that layer and no other:
- a wrong expert id: the kernel reads the next expert's weights for one group;
- a routing weight dropped: the last slot's weight is zero, the row not renormalised;
- the weights not renormalised: each row carries the router's own top-k probabilities, before ``norm_topk_prob``;
- gate and up swapped in the epilogue;
- the LoRA scaling x 1.01 (the module-level floor, test_fused_train_parity.py 65-71) and the scaling applied twice;
- a wrong ``_PermGather`` backward (dL/d(weights) scattered to the wrong slots; the forward unchanged);
- a path that re-derives its own top-k (the router's own indices in place of the forced ones): the rows-per-expert check
  refuses it, which needs the candidate's own top-8 to differ from the forced one at that layer, asserted;
- a backward-only sign error (the kernel's dgrad negated).

Measured here when the registration was written (printed by ``-s``): the scaling x 1.01 mutant reads about 1.8 times the
envelope end to end (clause a), under the bar, and about 2.5 times it in its layer's local replay (clause b), over it; x 1.02
reads about 3.2 times end to end. So the end-to-end statistics alone do not resolve a 1 % one-layer scaling error on this model,
and the registration puts the local replay in the gate (RLG-PREREG.md, "Why clause (b)").
"""
import importlib.util
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")
nf4_qlora = pytest.importorskip("nf4_qlora", reason="enable_fast_train needs grouped-nf4-gemm's nf4_qlora (>= 0.2.4)")

REPO = Path(__file__).resolve().parents[1]
RLG = REPO / "bench" / "rlg"


def _module(name):
    spec = importlib.util.spec_from_file_location(name, RLG / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rm = _module("rlg_measure")
rr = _module("rlg_reduce")

from experts4bit_qlora import Experts4bit  # noqa: E402
from experts4bit_qlora import lora as lora_mod  # noqa: E402
from experts4bit_qlora.engines import fast  # noqa: E402
from experts4bit_qlora.engines import train_determinism as td  # noqa: E402
from experts4bit_qlora.lora import ExpertsLoRA  # noqa: E402

LAYERS, EXPERTS, TOP_K, HIDDEN, INTER, VOCAB = 4, 128, 8, 64, 64, 512
TOKENS = (2, 256)
MODEL_SEED, IDS_SEED = 20261216, 2211
MUTANT_LAYER = 2
MUTANTS = ("wrong_expert", "weight_dropped", "weights_not_renormalised", "gate_up_swapped", "scaling_1.01", "scaling_twice",
           "perm_gather_backward", "rederive_topk", "backward_sign")
MUT = {"name": None, "on": False, "rederived_differs": None}


# --------------------------------------------------------------------------- #
# the stand-in kernel
# --------------------------------------------------------------------------- #

def _decode(packed_e, absmax_e, n, k):
    import bitsandbytes.functional as F
    from bitsandbytes.functional import QuantState
    state = QuantState(absmax=absmax_e.reshape(-1).float(), shape=torch.Size((n, k)), blocksize=64, quant_type="nf4",
                       code=F.get_4bit_type("nf4", device=packed_e.device), dtype=torch.float32)
    return F.dequantize_4bit(packed_e.reshape(-1, 1), quant_state=state)


class _NegGrad(torch.autograd.Function):
    """Identity forward, negated backward: the backward-only sign error."""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -g


def stand_in_fused_grouped_lora(a_cat, packed, absmax, sizes, expert_ids, lora_A=None, lora_B=None, weights_fn=None,
                                scaling=1.0, dgrad_kernel=True):
    """``nf4_qlora.fused_grouped_lora``'s signature and contract on a CPU (see the module docstring)."""
    n_exp, n, half = packed.shape
    assert a_cat.is_contiguous() and len(sizes) == len(expert_ids) and sum(sizes) == a_cat.shape[0]
    outs, row = [], 0
    for g, (rows, e) in enumerate(zip(sizes, expert_ids)):
        if MUT["on"] and MUT["name"] == "wrong_expert" and g == 0:
            e = (e + 1) % n_exp
        w = _decode(packed[e], absmax[e], n, 2 * half)
        outs.append(a_cat[row:row + rows].float() @ w.t())
        row += rows
    out = torch.cat(outs).to(a_cat.dtype)
    if MUT["on"] and MUT["name"] == "backward_sign":
        out = _NegGrad.apply(out)
    if lora_A is None or lora_B is None:
        return out
    delta = nf4_qlora._lora_delta_grouped_loop(a_cat, lora_A, lora_B, sizes, expert_ids, scaling)
    return out + delta.to(out.dtype)


# --------------------------------------------------------------------------- #
# the mutants: the fused forward of ONE layer's experts, patched for the duration of its call
# --------------------------------------------------------------------------- #

class _BadPermGather(fast._PermGather):
    @staticmethod
    def backward(ctx, g):
        (perm,) = ctx.saved_tensors
        gs = g.new_zeros(perm.numel())
        gs.index_copy_(0, perm.flip(0), g)                 # each slot's gradient lands on another slot
        return gs.view(ctx.shape), None


def _own_route(module, hs, k):
    gate = module._rlg_gate
    probs = torch.nn.functional.softmax(torch.nn.functional.linear(hs.to(gate.weight.dtype), gate.weight), dtype=torch.float,
                                        dim=-1)
    top, idx = torch.topk(probs, k, dim=-1)
    return probs, top, idx


_REAL = {"fwd": fast.fused_experts_train_forward, "epi": lora_mod._epilogue, "pg": fast._PermGather}


def install_mutant(mp, name, models):
    """Patch the fused path once so that ``name`` is active only while one of ``models``' MUTANT_LAYER experts runs fused."""
    targets = []
    for model in models:
        target = model.model.layers[MUTANT_LAYER].mlp.experts
        target._rlg_gate = model.model.layers[MUTANT_LAYER].mlp.gate
        targets.append(target)
    real_fwd, real_epi, real_pg = _REAL["fwd"], _REAL["epi"], _REAL["pg"]

    def epilogue(base, proj):
        if MUT["on"] and MUT["name"] == "gate_up_swapped":
            gate, up = proj.chunk(2, dim=-1)
            proj = torch.cat([up, gate], dim=-1)
        return real_epi(base, proj)

    def fwd(module, hs, idx, w):
        if not any(module is t for t in targets):
            return real_fwd(module, hs, idx, w)
        MUT.update(name=name, on=True)
        scaling = module.scaling
        try:
            if name == "weight_dropped":
                keep = torch.ones_like(w)
                keep[:, -1] = 0
                w = w * keep
            elif name == "weights_not_renormalised":
                probs, _top, _i = _own_route(module, hs, idx.shape[1])
                mass = probs.gather(-1, idx).sum(dim=-1, keepdim=True).detach()
                w = (w.float() * mass).to(w.dtype)
            elif name == "scaling_1.01":
                module.scaling = scaling * 1.01
            elif name == "scaling_twice":
                module.scaling = scaling * scaling
            elif name == "perm_gather_backward":
                fast._PermGather = _BadPermGather
            elif name == "rederive_topk":
                _p, _top, own = _own_route(module, hs, idx.shape[1])
                n_exp = module.base.num_experts
                MUT["rederived_differs"] = bool(MUT["rederived_differs"]) or not torch.equal(
                    torch.bincount(own.reshape(-1), minlength=n_exp), torch.bincount(idx.reshape(-1), minlength=n_exp))
                idx = own
            return real_fwd(module, hs, idx, w)
        finally:
            module.scaling = scaling
            fast._PermGather = real_pg
            MUT.update(on=False)

    mp.setattr(fast, "fused_experts_train_forward", fwd)
    mp.setattr(lora_mod, "_epilogue", epilogue)


# --------------------------------------------------------------------------- #
# the model and the gate
# --------------------------------------------------------------------------- #

def build():
    """The tiny model, the same bytes every call."""
    rng = torch.get_rng_state()
    torch.manual_seed(MODEL_SEED)
    cfg = tr.Qwen3MoeConfig(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=INTER, moe_intermediate_size=INTER,
                            num_hidden_layers=LAYERS, num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=512,
                            num_experts=EXPERTS, num_experts_per_tok=TOP_K, decoder_sparse_step=1, mlp_only_layers=[],
                            norm_topk_prob=True, output_router_logits=False)
    model = tr.Qwen3MoeForCausalLM(cfg).to(torch.bfloat16)
    torch.set_rng_state(rng)
    for layer in model.model.layers:
        dense = layer.mlp.experts
        base = Experts4bit.from_float(dense.gate_up_proj.detach(), dense.down_proj.detach(), has_gate=True,
                                      activation=torch.nn.functional.silu, quant_type="nf4", compute_dtype=torch.bfloat16,
                                      blocksize=64)
        layer.mlp.experts = ExpertsLoRA(base, r=rm.LORA_R, alpha=rm.LORA_ALPHA, dtype=torch.bfloat16)
    return model


def armed(arm):
    """A prepared, instrumented model of one arm, and the FAST_TRAIN_STATS skips it added."""
    model = build()
    before = dict(fast.FAST_TRAIN_STATS["skipped"])
    prep = rm.prepare(model, arm)
    prep["skipped_added"] = {k: v - before.get(k, 0) for k, v in fast.FAST_TRAIN_STATS["skipped"].items()
                             if v != before.get(k, 0)}
    return model, rm.Instrument(model), prep


def _ids():
    g = torch.Generator().manual_seed(IDS_SEED)
    return torch.randint(3, VOCAB, TOKENS, generator=g)


def swaps(arm, lock, ref, ids):
    """Every single-site swap of ``arm`` under Variant A: the statistics against R and the step's evidence, per site."""
    model, inst, _prep = armed("R")
    out = []
    for la in range(LAYERS):
        assert rm.set_site(model, arm, la, True) == 1
        rec = rm.run_step(model, ids, inst, "locked", lock=lock, variant="A")
        assert rm.set_site(model, arm, la, False) == 1
        out.append({"stats": rm.step_stats(rec, ref), "evidence": rec["evidence"], "rec": rec})
    return out


def judge(base, f):
    """The gate on one candidate run: clause (a), clause (b), the binding checks, the unrouted experts; and the
    localisation from the replay, the swaps and the refusals."""
    a = rr.gate_e2e(f["stats"], base["c_stats"])
    b = rr.gate_replay(f["rep_stats"], base["c_rep_stats"])
    refused, unrouted = rr.evidence_problems(f["rec"]["evidence"], "F", n_layers=LAYERS)
    rep_refused = [f"L{la}: replay {k}" for la, r in enumerate(f["rep"])
                   for k in ("experts_calls", "experts_done", "forced_seen", "rows_ok") if r["evidence"][k] != 1]
    sites = []
    for la, (sc, sf) in enumerate(zip(base["c_swaps"], f["swaps"])):
        problems, uns = rr.evidence_problems(sf["evidence"], "F", n_layers=LAYERS, site=la)
        if problems or uns or rr._fails(rr.gate_site(sf["stats"], sc["stats"], la)):
            sites.append(la)
    fails_a, fails_b = rr._fails(a), rr._fails(b)
    return {"refused": refused + rep_refused, "refused_layers": rr.layers_named(refused + rep_refused),
            "a_fail": [(r["where"], r["stat"], round(r["d"] / r["e"], 3)) for r in fails_a],
            "b_fail": [(r["where"], r["stat"], round(r["d"] / r["e"], 3)) for r in fails_b],
            "void": [(r["where"], r["stat"], r["why"]) for r in rr._voids(a) + rr._voids(b)],
            "replay_layers": sorted({r["where"] for r in fails_b}), "unrouted": unrouted, "swap_sites": sites,
            "worst_a": rr._worst(a), "worst_b": rr._worst(b),
            "passed": not (refused or rep_refused or fails_a or fails_b or unrouted or sites or rr._voids(a) + rr._voids(b))}


def candidate(base, mp=None, mutant=None):
    """Arm F's locked step, its local replay and its swaps, with ``mutant`` installed on each model it builds."""
    model, inst, prep = armed("F")
    smodel, sinst, _p = armed("R")
    if mutant:
        install_mutant(mp, mutant, (model, smodel))
    rec = rm.run_step(model, base["ids"], inst, "locked", lock=base["lock"], variant="A")
    rep = rm.local_replay(model, inst, base["lock"], base["upstream"])
    sw = []
    for la in range(LAYERS):
        assert rm.set_site(smodel, "F", la, True) == 1
        srec = rm.run_step(smodel, base["ids"], sinst, "locked", lock=base["lock"], variant="A")
        assert rm.set_site(smodel, "F", la, False) == 1
        sw.append({"stats": rm.step_stats(srec, base["r"]), "evidence": srec["evidence"]})
    return {"prep": prep, "rec": rec, "rep": rep, "stats": rm.step_stats(rec, base["r"], base["c"]),
            "rep_stats": rm.replay_stats(rep, base["r"], base["c_rep"]), "swaps": sw}


@pytest.fixture(scope="module")
def base():
    """R0's capture, then arms R, C and F under the lock, their replays, arm C's swaps; the environment the box runs."""
    mp = pytest.MonkeyPatch()
    for k, v in {"E4B_TRAIN_DETERMINISTIC": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "E4B_ABSMAX_DQ": "0",
                 "E4B_TRAIN_DET_GATHER": "1", **{k: "0" for k in rm.KNOBS.values()}}.items():
        mp.setenv(k, v)
    for k in ("E4B_REFERENCE_EXPERT_ORDER", "E4B_CKPT_OFFLOAD", "E4B_MOE_KEEP_LAYERS", "E4B_GROUPING", "E4B_COMBINE_CHUNK"):
        mp.delenv(k, raising=False)
    mp.setitem(td.STATE, "enabled", td.STATE["enabled"])
    import torch.utils.deterministic as tud
    mp.setattr(tud, "fill_uninitialized_memory", tud.fill_uninitialized_memory)
    td.enable_training_determinism()
    mp.setattr(nf4_qlora, "fused_grouped_lora", stand_in_fused_grouped_lora)
    try:
        ids = _ids()
        m0, i0, p0 = armed("R")
        r0 = rm.run_step(m0, ids, i0, "capture")
        lock = r0["lock"]
        out = {"ids": ids, "r0": r0, "lock": lock, "prep": {"R0": p0}, "mp": mp}
        for arm in ("R", "C", "F"):
            model, inst, prep = armed(arm)
            out["prep"][arm] = prep
            out[arm.lower() + "_model"] = (model, inst)
            out[arm.lower()] = rm.run_step(model, ids, inst, "locked", lock=lock, variant="A")
        out["upstream"] = [row["moe_out_grad"] for row in out["r"]["layers"]]
        out["r_rep"] = rm.local_replay(*out["r_model"], lock, out["upstream"])
        out["c_rep"] = rm.local_replay(*out["c_model"], lock, out["upstream"])
        out["c_stats"] = rm.step_stats(out["c"], out["r"])
        out["c_rep_stats"] = rm.replay_stats(out["c_rep"], out["r"])
        out["c_swaps"] = swaps("C", lock, out["r"], ids)
        out["clean"] = candidate(out)
        yield out
    finally:
        mp.undo()


# --------------------------------------------------------------------------- #
# the correct code passes, and the harness measures what it says
# --------------------------------------------------------------------------- #

def test_the_correct_fused_path_passes_the_gate(base):
    v = judge(base, base["clean"])
    print(f"\nclean: worst (a) {v['worst_a']}, worst (b) {v['worst_b']}")
    assert v["passed"], {k: x for k, x in v.items() if x and k not in ("worst_a", "worst_b", "passed")}
    assert len(rr.gate_e2e(base["clean"]["stats"], base["c_stats"])) == 1 + 7 * LAYERS
    assert len(rr.gate_replay(base["clean"]["rep_stats"], base["c_rep_stats"])) == 7 * LAYERS


@pytest.mark.parametrize("seeds", [(5, 6), (11, 13)])
def test_the_gate_holds_under_other_adapter_draws_and_the_scalar_loss_would_not(base, seeds):
    """The gate is a property of the code, not of one adapter draw: under two other seeds for A and B the correct fused path
    passes clauses (a) and (b). The scalar loss, under the same rule, reads 2.9 and 30 times its envelope on these draws: the
    ratio of two scalar rounding errors does not concentrate, which is why the loss is reported and not gated
    (RLG-PREREG.md, "the loss")."""
    mp = pytest.MonkeyPatch()
    real = rm.seed_adapters
    mp.setattr(rm, "seed_adapters", lambda model: real(model, seed_a=seeds[0], seed_b=seeds[1]))
    try:
        m0, i0, _p = armed("R")
        lock = rm.run_step(m0, base["ids"], i0, "capture")["lock"]
        rec, rep = {}, {}
        for arm in ("R", "C", "F"):
            model, inst, _p = armed(arm)
            rec[arm] = rm.run_step(model, base["ids"], inst, "locked", lock=lock, variant="A")
            if arm != "R":
                rep[arm] = rm.local_replay(model, inst, lock, [row["moe_out_grad"] for row in rec["R"]["layers"]])
    finally:
        mp.undo()
    c_stats, f_stats = rm.step_stats(rec["C"], rec["R"]), rm.step_stats(rec["F"], rec["R"], rec["C"])
    a = rr.gate_e2e(f_stats, c_stats)
    b = rr.gate_replay(rm.replay_stats(rep["F"], rec["R"], rep["C"]), rm.replay_stats(rep["C"], rec["R"]))
    loss = rr.loss_reported(f_stats, c_stats)
    print(f"\nseeds {seeds}: worst (a) {rr._worst(a)}, worst (b) {rr._worst(b)}, loss {loss['ratio']:.2f} x e (rho {loss['rho']:.2f})")
    assert not (rr._fails(a) or rr._fails(b) or rr._voids(a) or rr._voids(b)), (rr._brief(rr._fails(a) + rr._fails(b)))
    assert len(a) == 1 + 7 * LAYERS and len(b) == 7 * LAYERS
    assert loss["verdict"] == "reported", loss         # its ratio is printed, never asserted: it is the unstable number


def test_the_lock_reproduces_r0_and_every_arm_binds(base):
    r0, r = base["r0"], base["r"]
    assert torch.equal(r["loss"], r0["loss"])
    assert all(torch.equal(a["moe_out"], b["moe_out"]) for a, b in zip(r["layers"], r0["layers"])), "R locked is R0's forward"
    assert rr.evidence_problems(r0["evidence"], "R", mode="capture", n_layers=LAYERS) == ([], [])
    for arm in ("R", "C", "F"):
        assert rr.evidence_problems(base[arm.lower()]["evidence"], arm, n_layers=LAYERS) == ([], []), arm
    ev = base["f"]["evidence"]["layers"]
    assert all(e["kernel_calls"] == 2 * e["experts_calls"] and not e["project_calls"] for e in ev), "F ran the kernel only"
    assert all(e["router_calls"] >= 2 and e["experts_calls"] >= 2 for e in ev), "checkpointing recomputed each layer"
    shas = {p["adapters_sha256"] for p in base["prep"].values()}
    assert len(shas) == 1, "the adapters are the same bytes in every arm"
    assert base["prep"]["C"]["switched"] == LAYERS and base["prep"]["F"]["patched_now"] == LAYERS
    assert base["prep"]["F"]["skipped_added"] == {} and base["prep"]["F"]["fast_train_stats"]["absmax_dq"]["compressed"] == 0
    assert os.environ["E4B_TRAIN_DET_GATHER"] == "1"


def test_lora_b_is_non_zero_so_every_a_gradient_is_non_zero(base):
    """At B = 0 every LoRA A gradient is exactly zero: dgrad-gate captured its gradients at step 0 with B at its zero
    initialisation (bench/dgrad-gate/dgrad_gate.py 104-109), and its rel() reads 0 against 0 as 0.0 (83-86)."""
    model, _inst = base["r_model"]
    for mod in rm.lora_modules(model):
        assert mod.gate_up_lora_B.abs().max() > 0 and mod.down_lora_B.abs().max() > 0
    for arm in ("r", "c", "f"):
        for row in base[arm]["layers"]:
            for name in rm.LORA_NAMES:
                assert row[name] is not None and float(row[name].float().norm()) > 0, (arm, name)


def test_the_reference_repeats_itself_and_replays_itself_byte_for_byte(base):
    model, inst = base["r_model"]
    again = rm.run_step(model, base["ids"], inst, "locked", lock=base["lock"], variant="A")
    assert rm.record_hashes(again) == rm.record_hashes(base["r"])
    assert rm.replay_equals_step(base["r_rep"], base["r"]) == []


def test_the_router_branch_is_cut_under_a_and_present_under_b(base):
    """Variant A's weights are a leaf: dL/d(MoE input) is the experts' alone, and R under A differs from R0's live step in
    its backward. Variant B reproduces R0's forward bytes and carries the router branch."""
    model, inst = base["r_model"]
    rb = rm.run_step(model, base["ids"], inst, "locked", lock=base["lock"], variant="B")
    assert torch.equal(rb["loss"], base["r0"]["loss"])
    assert all(torch.equal(a["moe_out"], b["moe_out"]) for a, b in zip(rb["layers"], base["r0"]["layers"]))
    assert rr.evidence_problems(rb["evidence"], "R", n_layers=LAYERS) == ([], [])
    assert not torch.equal(rb["emb_grad"], base["r"]["emb_grad"]), "the router branch of dL/dh is in B and not in A"


def test_a_zero_comparison_is_void_never_agreement(base):
    c = base["c_stats"]["layers"][0]["moe_out"]
    zero = rm.distance(torch.zeros(3, 4), torch.zeros(3, 4), torch.zeros(3, 4))
    assert zero["d_R"] is None and rr.judge(zero, zero)["verdict"] == "void"
    same = dict(c, d_R=0.0)
    assert rr.judge(c, same)["verdict"] == "void", "an empty envelope reads nothing"


def test_a_byte_equal_candidate_reads_zero(base):
    """enable_batched_train's forward is byte-equal to the reference's (test_fused_train_parity.py 301-308): under the lock
    its loss and every layer's MoE output read d = 0, and its gradients pass."""
    import importlib

    import experts4bit_qlora.engines.batched as batched
    from experts4bit_qlora import batched_fallback_stats, enable_batched_train
    mp = pytest.MonkeyPatch()
    # The pad-waste fallback is a speed guard (test_fused_train_parity.py, test_pad_waste_guard_...): raised, so that every call
    # takes the batched path and none falls back to the reference, which would read zero for nothing.
    mp.setenv("E4B_BATCHED_PAD_WASTE_LIMIT", "64")
    importlib.reload(batched)
    try:
        model, inst, _prep = armed("R")
        assert enable_batched_train(model) == LAYERS
        rec = rm.run_step(model, base["ids"], inst, "locked", lock=base["lock"], variant="A")
        st = batched_fallback_stats(model)
    finally:
        mp.undo()
        importlib.reload(batched)
    assert st["calls"] > 0 and st["fallback_calls"] == 0, st
    stats = rm.step_stats(rec, base["r"], base["c"])
    assert stats["loss"]["d_R"] == 0.0 and all(row["moe_out"]["d_R"] == 0.0 for row in stats["layers"])
    assert not rr._fails(rr.gate_e2e(stats, base["c_stats"]))


def test_the_would_be_log_records_drift_flips_without_acting_on_them(base):
    for arm, any_flip in (("r", False), ("f", True)):
        flips = [sum(c["flipped"] for c in e["would_be"]) for e in base[arm]["evidence"]["layers"]]
        assert flips[0] == 0, "layer 0's router reads the same input in every arm"
        assert (sum(flips) > 0) == any_flip, (arm, flips)


def test_the_swaps_name_no_site_on_correct_code_and_report_additivity(base):
    """Reported, no bar: with the routes locked, arm C's single-site swaps should add up to arm C at every layer."""
    assert judge(base, base["clean"])["swap_sites"] == []
    r, c = base["r"], base["c"]
    all_emb = c["emb_grad"].double() - r["emb_grad"].double()
    sum_emb = sum(s["rec"]["emb_grad"].double() - r["emb_grad"].double() for s in base["c_swaps"])
    residual = float((sum_emb - all_emb).norm() / all_emb.norm())
    print(f"\nadditivity, arm C, dL/d(embeddings): residual {residual:.3f}")
    assert residual == residual and residual >= 0


# --------------------------------------------------------------------------- #
# the mutants
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("mutant", MUTANTS)
def test_each_mutant_fails_the_gate_and_is_localised_to_its_layer(base, mutant):
    mp = pytest.MonkeyPatch()
    MUT.update(rederived_differs=None)
    try:
        f = candidate(base, mp, mutant)
    finally:
        mp.undo()
    v = judge(base, f)
    print(f"\n{mutant}: a {v['a_fail'][:4]} b {v['b_fail'][:4]} refused {v['refused'][:2]} swaps {v['swap_sites']} "
          f"worst (a) {v['worst_a']} worst (b) {v['worst_b']}")
    assert not v["passed"], f"{mutant} passed the gate: {v}"
    named = set(v["replay_layers"]) | set(v["swap_sites"]) | set(v["refused_layers"]) | set(v["unrouted"])
    assert named == {MUTANT_LAYER}, (mutant, v)
    if mutant == "rederive_topk":
        assert MUT["rederived_differs"], "precondition: the candidate's own top-8 differs from the forced one at this layer"
        assert v["refused_layers"] == [MUTANT_LAYER] and any("rows per expert" in w for w in v["refused"]), v
    else:
        assert not v["refused"], (mutant, v["refused"])
        assert v["replay_layers"] == [MUTANT_LAYER] or v["swap_sites"] == [MUTANT_LAYER], v


def test_the_scaling_floor_end_to_end_is_above_one_percent(base):
    """Registered as measured, not as a bar: clause (a) alone does not resolve a 1 % scaling error at one layer here, which is
    why clause (b) is in the gate. If this starts failing, the registration's floor statement is out of date."""
    mp = pytest.MonkeyPatch()
    try:
        f = candidate(base, mp, "scaling_1.01")
    finally:
        mp.undo()
    v = judge(base, f)
    assert v["a_fail"] == [] and v["replay_layers"] == [MUTANT_LAYER], v

