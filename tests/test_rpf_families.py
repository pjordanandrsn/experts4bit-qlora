# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Route-plan reuse (``E4B_ROUTE_PLAN_REUSE=1``, engines/route_plan.py) on OLMoE and Mixtral, the two families lane RPF
measures (bench/rpf/RPF-PREREG.md). tests/test_route_plan_reuse.py binds the change on Qwen3-MoE; this binds it on the
other two through the same shipped path: ``load_moe_4bit_streaming`` (NF4 experts offloaded, under ``ExpertsLoRA``, read
from each family's released on-disk layout) -> ``enable_fast_train`` -> ``fused_experts_train_forward`` ->
``ckpt_offload.reentrant_checkpoint``, under ``layer_major_step`` and the stock loop:

- a cache hit: every recompute reuses its forward's plan (n*M built, recorded and reused; the flag read once per backward;
  half the ``_group_by_expert`` reads), and every loss and adapter gradient is the same bytes as with the flag off;
- a recompute that routes differently raises ``RoutePlanMismatchError`` out of ``backward()``;
- the fixtures are what they claim: the family's class, its router, its on-disk expert layout, every layer offloaded,
  patched and reentrant-checkpointed.

THE ONE STAND-IN, as in tests/test_route_plan_reuse.py (whose stand-in this copies): grouped-nf4-gemm's
``nf4_qlora.fused_grouped_lora`` needs CUDA and Triton, so a CPU module of that name is put in ``sys.modules`` for each
test. Per expert group it dequantizes the NF4 expert with bitsandbytes and runs an fp32 GEMM; its backward re-reads the
weights through ``weights_fn`` and never holds them; the low-rank delta is added per group. Everything else is the
package's own code. No importorskip: a missing dependency fails here rather than skipping.
"""
import json
import os
import sys
import types

import pytest
import torch
import transformers as tr

from experts4bit_qlora.engines import ckpt_offload, fast, route_plan
from experts4bit_qlora.engines.layer_major import layer_major_step
from experts4bit_qlora.engines.offload import _ExpertOffload, offload_handles

N_LAYERS, E, VOCAB, M = 3, 8, 97, 3
TOP_K = {"olmoe": 4, "mixtral": 2}           # OLMoE routes top-8 of 64 at full size, Mixtral top-2 of 8
WIDTHS = (9, 14, 6)
WEIGHTS = [1.0 / M] * M
LOOPS = ("stock", "layer_major")
FAMILIES = ("olmoe", "mixtral")
CLASSES = {"olmoe": "OlmoeForCausalLM", "mixtral": "MixtralForCausalLM"}


# --------------------------------------------------------------------------- #
# the stand-in kernel (tests/test_route_plan_reuse.py's)
# --------------------------------------------------------------------------- #

def _decode(packed_e, absmax_e, n, k):
    import bitsandbytes.functional as F
    from bitsandbytes.functional import QuantState
    state = QuantState(absmax=absmax_e.reshape(-1).float(), shape=torch.Size((n, k)), blocksize=64, quant_type="nf4",
                       code=F.get_4bit_type("nf4", device=packed_e.device), dtype=torch.float32)
    return F.dequantize_4bit(packed_e.reshape(-1, 1), quant_state=state)


class _StandInProj(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a_cat, packed, absmax, sizes, expert_ids, weights_fn):
        n_exp, n, half = packed.shape
        assert a_cat.is_contiguous() and len(sizes) == len(expert_ids) and sum(sizes) == a_cat.shape[0]
        outs, row = [], 0
        for rows, e in zip(sizes, expert_ids):
            outs.append(a_cat[row:row + rows].float() @ _decode(packed[e], absmax[e], n, 2 * half).t())
            row += rows
        ctx.sizes, ctx.expert_ids, ctx.weights_fn = sizes, expert_ids, weights_fn
        ctx.held = None if weights_fn is not None else (packed, absmax)
        return torch.cat(outs).to(a_cat.dtype)

    @staticmethod
    def backward(ctx, g):
        packed, absmax = ctx.weights_fn() if ctx.weights_fn is not None else ctx.held
        n_exp, n, half = packed.shape
        outs, row = [], 0
        for rows, e in zip(ctx.sizes, ctx.expert_ids):
            outs.append(g[row:row + rows].float() @ _decode(packed[e], absmax[e], n, 2 * half))
            row += rows
        return torch.cat(outs).to(g.dtype), None, None, None, None, None


def stand_in_fused_grouped_lora(a_cat, packed, absmax, sizes, expert_ids, lora_A=None, lora_B=None, weights_fn=None,
                                scaling=1.0, dgrad_kernel=True):
    out = _StandInProj.apply(a_cat, packed, absmax, sizes, expert_ids, weights_fn)
    if lora_A is None or lora_B is None:
        return out
    parts, row = [], 0
    for rows, e in zip(sizes, expert_ids):
        x = a_cat[row:row + rows].to(lora_A.dtype)
        parts.append((x @ lora_A[e].t()) @ lora_B[e].t() * scaling)
        row += rows
    return out + torch.cat(parts).to(out.dtype)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    stub = types.ModuleType("nf4_qlora")
    stub.fused_grouped_lora = stand_in_fused_grouped_lora
    monkeypatch.setitem(sys.modules, "nf4_qlora", stub)
    for var in ("E4B_FUSED_ROPE", "E4B_FUSED_RMSNORM", "E4B_TRAIN_FUSE_QKV", "E4B_CHUNKED_LM_LOSS"):
        monkeypatch.setenv(var, "0")
    for var in ("E4B_ROUTE_PLAN_REUSE", "E4B_CKPT_OFFLOAD", "E4B_MOE_KEEP_LAYERS", "E4B_GROUPING", "E4B_TRAIN_DET_GATHER",
                "E4B_TRAIN_DETERMINISTIC", "E4B_ABSMAX_DQ"):
        monkeypatch.delenv(var, raising=False)
    route_plan.reset_route_plan_reuse()
    _ExpertOffload._resident = None
    yield
    route_plan.reset_route_plan_reuse()
    _ExpertOffload._resident = None


# --------------------------------------------------------------------------- #
# the models, in each family's released on-disk layout
# --------------------------------------------------------------------------- #

def _config(family):
    if family == "olmoe":
        return tr.OlmoeConfig(hidden_size=128, intermediate_size=128, num_hidden_layers=N_LAYERS, num_attention_heads=4,
                              num_key_value_heads=4, num_experts=E, num_experts_per_tok=TOP_K[family], vocab_size=VOCAB,
                              max_position_embeddings=64, pad_token_id=0, eos_token_id=1, bos_token_id=None)
    return tr.MixtralConfig(hidden_size=128, intermediate_size=128, num_hidden_layers=N_LAYERS, num_attention_heads=4,
                            num_key_value_heads=2, num_local_experts=E, num_experts_per_tok=TOP_K[family], vocab_size=VOCAB,
                            max_position_embeddings=64, router_jitter_noise=0.0)


def _on_disk(family, key, v):
    """OLMoE: per-expert ``mlp.experts.{e}.{gate,up,down}_proj``. Mixtral: ``block_sparse_moe.experts.{e}.{w1,w3,w2}`` with
    w1 = gate and w3 = up, and the router at ``block_sparse_moe.gate`` (tests/test_loader_architectures.py's writers)."""
    if key.endswith("mlp.experts.gate_up_proj"):
        base = key[: -len("mlp.experts.gate_up_proj")]
        names = (("block_sparse_moe.experts.{e}.w1.weight", "block_sparse_moe.experts.{e}.w3.weight") if family == "mixtral"
                 else ("mlp.experts.{e}.gate_proj.weight", "mlp.experts.{e}.up_proj.weight"))
        out = {}
        for e in range(v.shape[0]):
            g, u = v[e].chunk(2, dim=0)
            out[base + names[0].format(e=e)], out[base + names[1].format(e=e)] = g, u
        return out
    if key.endswith("mlp.experts.down_proj"):
        base = key[: -len("mlp.experts.down_proj")]
        name = "block_sparse_moe.experts.{e}.w2.weight" if family == "mixtral" else "mlp.experts.{e}.down_proj.weight"
        return {base + name.format(e=e): v[e] for e in range(v.shape[0])}
    if family == "mixtral" and key.endswith("mlp.gate.weight"):
        return {key[: -len("mlp.gate.weight")] + "block_sparse_moe.gate.weight": v}
    return {key: v}


def _checkpoint(family, d):
    from safetensors.torch import save_file

    torch.manual_seed(0)
    model = getattr(tr, CLASSES[family])(_config(family))
    new = {}
    for key, v in model.state_dict().items():
        new.update(_on_disk(family, key, v))
    new = {key: v.to(torch.bfloat16).contiguous().clone() for key, v in new.items()}
    save_file(new, os.path.join(d, "model.safetensors"))
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {key: "model.safetensors" for key in new}}, f)
    model.config.save_pretrained(d)
    return sorted(new)


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
    out = {}
    for family in FAMILIES:
        d = tmp_path_factory.mktemp(f"rpf-{family}")
        out[family] = (str(d), _checkpoint(family, str(d)))
    return out


def _load(path):
    """P140's configuration in miniature: NF4 experts offloaded under ExpertsLoRA, gradient checkpointing on, then
    ``enable_fast_train`` (the fused training forward and e4b's reentrant checkpoint on every layer)."""
    from quant_guard import load_or_skip

    torch.manual_seed(0)
    model, _ = load_or_skip(path, "cpu", torch.float32, r=4, alpha=8, offload=True, pin=False, quant_type="nf4")
    for n, p in model.named_parameters():
        if "lora_B" in n:                      # B = 0 at init would leave every A gradient zero
            torch.nn.init.normal_(p, std=0.02)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    assert fast.enable_fast_train(model) == N_LAYERS
    return model


def _batches(seed=3):
    g = torch.Generator().manual_seed(seed)
    out = []
    for w in WIDTHS:
        ids = torch.randint(1, VOCAB, (2, w), generator=g)
        att = torch.ones(2, w, dtype=torch.long)
        att[1, w - 2:] = 0
        out.append({"input_ids": ids, "labels": ids.masked_fill(att == 0, -100), "attention_mask": att})
    return out


def _run(model, loop):
    if loop == "layer_major":
        return layer_major_step(model, _batches(), WEIGHTS)
    losses = []
    for b, w in zip(_batches(), WEIGHTS):
        out = model(**b)
        (out.loss * w).backward()
        losses.append(out.loss.detach())
    return losses


def _step(model, loop):
    model.zero_grad(set_to_none=True)
    losses = _run(model, loop)
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    assert any("lora" in n for n in grads)
    return [x.clone() for x in losses], grads


def _same_bytes(a, b):
    (la, ga), (lb, gb) = a, b
    assert len(la) == len(lb) and all(torch.equal(x, y) for x, y in zip(la, lb))
    assert ga.keys() == gb.keys()
    for n in ga:
        assert ga[n].dtype == gb[n].dtype and torch.equal(ga[n], gb[n]), n


@pytest.fixture
def grouping_calls(monkeypatch):
    """Calls of ``_group_by_expert``: the plan's one device-to-host read."""
    log = []
    real = fast._group_by_expert

    def counted(flat, n):
        log.append(flat.numel())
        return real(flat, n)

    monkeypatch.setattr(fast, "_group_by_expert", counted)
    return log


# --------------------------------------------------------------------------- #
# the tests
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("family", FAMILIES)
def test_the_fixture_is_the_family_on_the_registered_path(ckpts, family):
    path, keys = ckpts[family]
    if family == "mixtral":
        assert any(".block_sparse_moe.experts.0.w1.weight" in k for k in keys) and \
            any(k.endswith("block_sparse_moe.gate.weight") for k in keys)
    else:
        assert any(".mlp.experts.0.gate_proj.weight" in k for k in keys) and any(k.endswith("mlp.gate.weight") for k in keys)
    model = _load(path)
    assert type(model).__name__ == CLASSES[family]
    assert len(offload_handles(model)) == N_LAYERS
    assert all(lay._gradient_checkpointing_func is ckpt_offload.reentrant_checkpoint for lay in model.model.layers)
    gate = model.model.layers[0].mlp.gate
    idx = gate(torch.randn(5, 128, dtype=gate.weight.dtype))[-1]
    assert tuple(idx.shape) == (5, TOP_K[family])                       # the router's top-k, as the fused forward reads it


@pytest.mark.parametrize("loop", LOOPS)
@pytest.mark.parametrize("family", FAMILIES)
def test_reuse_takes_every_recompute_plan_with_the_same_bytes(ckpts, monkeypatch, grouping_calls, family, loop):
    model = _load(ckpts[family][0])
    _step(model, loop)                                   # layer-major's first step runs its drift guard; untested here
    passes = N_LAYERS * M

    monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "0")
    route_plan.reset_route_plan_reuse()
    grouping_calls.clear()
    off = _step(model, loop)
    assert len(grouping_calls) == 2 * passes            # every forward and every recompute builds its plan
    assert route_plan.STATS["built"] == 2 * passes and route_plan.STATS["recorded"] == route_plan.STATS["reused"] == 0

    monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "1")
    route_plan.reset_route_plan_reuse()
    grouping_calls.clear()
    on = _step(model, loop)
    assert len(grouping_calls) == passes                # the recomputes build none
    s = route_plan.STATS
    assert (s["built"], s["recorded"], s["reused"], s["fresh"], s["shape_fallback"]) == (passes, passes, passes, 0, 0)
    assert (s["checks"], s["mismatches"], s["disabled"]) == ((M if loop == "stock" else 1), 0, None)
    _same_bytes(on, off)
    assert route_plan.live_plan_count() == 0


@pytest.mark.parametrize("loop", LOOPS)
@pytest.mark.parametrize("family", FAMILIES)
def test_a_recompute_that_routes_differently_raises(ckpts, monkeypatch, family, loop):
    """The routers choose otherwise when grad is enabled, which is the reentrant checkpoint's recompute (its first call
    runs under no_grad): the reused plan's check must catch it on these families' routers too."""
    model = _load(ckpts[family][0])
    _step(model, loop)
    n_exp = E

    def hook(mod, args, out):
        if not torch.is_grad_enabled():
            return out
        logits, scores, idx = out
        return logits, scores, (idx + 1) % n_exp

    hooks = [lay.mlp.gate.register_forward_hook(hook) for lay in model.model.layers]
    monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "1")
    route_plan.reset_route_plan_reuse()
    model.zero_grad(set_to_none=True)
    with pytest.raises(route_plan.RoutePlanMismatchError, match="Discard them"):
        _run(model, loop)
    s = route_plan.STATS
    assert s["mismatches"] == 1 and s["disabled"] and s["checks"] == 1
    assert not route_plan.reuse_requested() and route_plan.live_plan_count() == 0
    for h in hooks:
        h.remove()
