# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Kept MoE layers (``engines/moe_keep.py``) train attention, and checkpoint it, whichever way they are switched on.

A tiny Qwen3-MoE checkpoint goes through ``prepare_qlora_training`` on the CPU: NF4 experts with adapters, NF4 or bf16 attention with
adapters. One thing is stood in for: the expert kernel, which needs CUDA. A patched expert module runs its own reference forward,
so ``enable_fast_train`` installs everything else for real, the fused q/k/v projection included. What is read, for every way in:

- every trainable tensor has a gradient, the same bytes as without keeping;
- in the backward, attention runs once more per layer and a kept layer's experts do not run again;
- ``MOE_KEEP_STATS`` counts what is installed; ``disable_fast_train`` puts back every forward it found; a second enable is the first.
"""
from __future__ import annotations

import functools
import sys
import types

import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")
pytest.importorskip("accelerate")

from experts4bit_qlora import adapter_schema  # noqa: E402
from experts4bit_qlora.engines import fast, moe_keep, rmsnorm_train  # noqa: E402
from experts4bit_qlora.engines import train_qkv_fuse as tq  # noqa: E402
from experts4bit_qlora.lora import ExpertsLoRA  # noqa: E402
from experts4bit_qlora.recipe import QLoRASetup, prepare_qlora_training  # noqa: E402

LAYERS, VOCAB = 3, 97
#: attention store -> (QLoRASetup.attn_4bit, E4B_TRAIN_FUSE_QKV)
ATTENTION = {"nf4-fused": (True, "1"), "nf4": (True, "0"), "bf16": (False, "1")}
#: how the layers are kept, and the checkpoint their attention gets: (way in, use_reentrant of Hugging Face's, E4B_CKPT_OFFLOAD)
WAYS = {
    "environment, non-reentrant": ("env", False, None),
    "environment, reentrant": ("env", True, None),
    "recipe, reentrant default": ("recipe", False, None),
    "recipe, non-reentrant": ("recipe", False, "0"),
    "recipe, reentrant with inputs in host memory": ("recipe", False, "1"),
    "by hand after enable_fast_train, reentrant default": ("call", False, None),
    "by hand after enable_fast_train, non-reentrant": ("call", False, "0"),
}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    cfg = tr.Qwen3MoeConfig(hidden_size=64, intermediate_size=128, moe_intermediate_size=64, num_experts=4, num_experts_per_tok=2,
                            num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=VOCAB,
                            max_position_embeddings=64, decoder_sparse_step=1, norm_topk_prob=True, tie_word_embeddings=False)
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("kept")
    tr.Qwen3MoeForCausalLM(cfg).to(torch.bfloat16).save_pretrained(path)
    return path


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    kernels = types.ModuleType("nf4_qlora")
    kernels.fused_grouped_lora = lambda a_cat, packed, absmax, sizes, expert_ids, *, dgrad_kernel=False: None      # never called
    monkeypatch.setitem(sys.modules, "nf4_qlora", kernels)
    monkeypatch.setattr(fast, "fused_experts_train_forward", lambda mod, hs, idx, w: mod._e4b_train_ref(hs, idx, w))
    # the recipe's last step, a record for the adapter's manifest, refuses fused q/k/v beside an unfused o_proj; not read here
    monkeypatch.setattr(adapter_schema, "resolved_training_facts", lambda *_, **__: {})
    monkeypatch.setattr(moe_keep, "_experts_offloaded", lambda layer: False)   # "not on CUDA" reads as offloaded, and is not kept
    if rmsnorm_train.triton is None:                                           # so the norms are patched here too; on the CPU
        monkeypatch.setattr(rmsnorm_train, "triton", object())                 # the patched forward falls through to the module's own
    for var in ("E4B_MOE_KEEP_LAYERS", "E4B_CKPT_OFFLOAD", "E4B_TRAIN_FUSE_QKV", "E4B_FUSED_RMSNORM", "E4B_FUSED_ROPE", "E4B_ABSMAX_DQ",
                "E4B_CHUNKED_LM_LOSS", "E4B_ROUTE_PLAN_REUSE", "E4B_DOWN_SKIP"):
        monkeypatch.delenv(var, raising=False)
    moe_keep.MOE_KEEP_STATS.update(layers=0, checkpointed_children=0)


def _adapters(model):
    """Nonzero B, so every A has a gradient too; the same bytes for every model of one attention store."""
    g = torch.Generator().manual_seed(77)
    with torch.no_grad():
        for n, t in sorted(model.named_parameters()):
            if t.requires_grad and "lora_B" in n:
                t.copy_(torch.randn(t.shape, generator=g) * 1e-2)
    return model.train()


def _model(path, monkeypatch, attention, way, n, **also):
    """The tiny model with ``n`` layers (0: none) kept the given way."""
    attn_4bit, fuse = ATTENTION[attention]
    how, reentrant, offload = WAYS[way]
    monkeypatch.setenv("E4B_TRAIN_FUSE_QKV", fuse)
    monkeypatch.delenv("E4B_MOE_KEEP_LAYERS", raising=False)
    if offload is None:
        monkeypatch.delenv("E4B_CKPT_OFFLOAD", raising=False)
    else:
        monkeypatch.setenv("E4B_CKPT_OFFLOAD", offload)
    torch.manual_seed(1234)
    setup = dict(r=4, alpha=8, adapter_dtype="fp32", attn_4bit=attn_4bit, pin=False, **also)
    if how == "env":                          # the documented loop: checkpointing on the model, then enable_fast_train
        model = prepare_qlora_training(str(path), QLoRASetup(expert_kernel="reference", **setup), device="cpu").model
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
        if n:
            monkeypatch.setenv("E4B_MOE_KEEP_LAYERS", str(n))
        assert fast.enable_fast_train(model) == LAYERS
    else:
        model = prepare_qlora_training(str(path), QLoRASetup(keep_moe_layers=n if how == "recipe" else 0, **setup), device="cpu").model
        if how == "call" and n:
            assert moe_keep.keep_moe_activations(model, n) == n
    assert sum(isinstance(m, tq.FusedQKVLoRA) for m in model.modules()) == (LAYERS if attention == "nf4-fused" else 0)
    return _adapters(model)


def _step(model, **also):
    """One backward: ``(gradients, runs)``, ``runs[layer]`` the times attention and the experts ran during the backward."""
    runs, in_backward, hooks = [[0, 0] for _ in range(LAYERS)], [False], []
    for i, layer in enumerate(model.model.layers):
        # attention's last projection: each attention forward calls it once, fused or not
        for k, m in enumerate((layer.self_attn.o_proj, layer.mlp.experts)):
            hooks.append(m.register_forward_pre_hook(lambda *_, i=i, k=k: runs[i].__setitem__(k, runs[i][k] + in_backward[0])))
    ids = torch.randint(0, VOCAB, (2, 24), generator=torch.Generator().manual_seed(3))
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, labels=ids, **also).loss
    in_backward[0] = True
    loss.backward()
    for h in hooks:
        h.remove()
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}, [tuple(r) for r in runs]


def _same(got, want, what=""):
    assert got.keys() == want.keys(), (what, sorted(want.keys() - got.keys()))
    different = [n for n in want if not torch.equal(got[n], want[n])]
    assert not different, (what, different)


@pytest.mark.parametrize("n", [1, 2, LAYERS])
@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("way", WAYS)
def test_attention_trains_and_is_checkpointed_in_kept_layers(checkpoint, monkeypatch, way, attention, n):
    want, runs = _step(_model(checkpoint, monkeypatch, attention, way, 0))
    assert runs == [(1, 1)] * LAYERS                          # whole-layer checkpointing: each layer runs again, whole
    model = _model(checkpoint, monkeypatch, attention, way, n)
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert any("self_attn" in t for t in trainable) and any("experts" in t for t in trainable) and want.keys() == trainable
    got, runs = _step(model)
    _same(got, want)
    assert runs == [(1, 1)] * (LAYERS - n) + [(1, 0)] * n     # attention once, not twice; a kept layer's experts not at all
    installed = {"layers": n, "checkpointed_children": n}
    assert moe_keep.moe_keep_installed(model) == installed
    assert {k: moe_keep.MOE_KEEP_STATS[k] for k in installed} == installed


@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("way", ["environment, non-reentrant", "environment, reentrant", "recipe, reentrant default"])
def test_disable_puts_back_every_forward_and_a_second_enable_is_the_first(checkpoint, monkeypatch, way, attention):
    def patched(model):
        """The modules whose forward is not their class's own."""
        return {name for name, m in model.named_modules() if getattr(m.forward, "__func__", None) is not type(m).forward}
    want, _ = _step(_model(checkpoint, monkeypatch, attention, way, 0))
    model = _model(checkpoint, monkeypatch, attention, way, LAYERS)
    assert {name.rsplit(".", 1)[-1] for name in patched(model)} >= {"self_attn", "experts", "input_layernorm", "q_norm"}
    got, runs = _step(model)
    _same(got, want, "first enable")
    assert runs == [(1, 0)] * LAYERS

    norms, counted = sum(hasattr(m, "_e4b_rmsnorm_train") for m in model.modules()), rmsnorm_train.RMSNORM_TRAIN_STATS["patched"]
    assert fast.disable_fast_train(model) == LAYERS
    assert patched(model) == set()
    assert norms >= 4 * LAYERS and rmsnorm_train.RMSNORM_TRAIN_STATS["patched"] == counted - norms
    assert moe_keep.MOE_KEEP_STATS["layers"] == moe_keep.MOE_KEEP_STATS["checkpointed_children"] == 0
    monkeypatch.setenv("E4B_TRAIN_FUSE_QKV", "0")
    plain = _model(checkpoint, monkeypatch, "nf4" if attention == "nf4-fused" else attention, way, 0)
    fast.disable_fast_train(plain)
    reference, _ = _step(plain)
    got, runs = _step(model)
    _same(got, reference, "disabled")
    assert runs == [(1, 1)] * LAYERS                          # whole layers again, attention once in each

    monkeypatch.setenv("E4B_TRAIN_FUSE_QKV", ATTENTION[attention][1])
    monkeypatch.setenv("E4B_MOE_KEEP_LAYERS", "all")
    assert fast.enable_fast_train(model) == LAYERS
    got, runs = _step(model)
    _same(got, want, "second enable")
    assert runs == [(1, 0)] * LAYERS and moe_keep.MOE_KEEP_STATS["layers"] == LAYERS


def test_experts_alone_train_right_below_a_kept_layer(checkpoint, monkeypatch):
    """Without attention adapters nothing is missing, but the layers below a cut graph get wrong gradients all the same."""
    way = "recipe, reentrant default"
    want, _ = _step(_model(checkpoint, monkeypatch, "bf16", way, 0, train_attention=False))
    assert want and all("experts" in n for n in want)
    _same(_step(_model(checkpoint, monkeypatch, "bf16", way, 2, train_attention=False))[0], want)


@pytest.mark.parametrize("way", ["recipe, reentrant default", "recipe, non-reentrant"])
def test_a_cache_passed_in_training_is_dropped(checkpoint, monkeypatch, way):
    """The recompute would write to it again. Hugging Face clears it for the layers it checkpoints, and a kept layer is not one."""
    def step(n):
        cache, writes, update = tr.DynamicCache(), [], tr.DynamicCache.update
        monkeypatch.setattr(tr.DynamicCache, "update", lambda self, k, v, layer, *a, **kw: (writes.append(layer), update(self, k, v, layer, *a, **kw))[1])
        out = _step(_model(checkpoint, monkeypatch, "nf4", way, n), past_key_values=cache, use_cache=True)
        monkeypatch.setattr(tr.DynamicCache, "update", update)
        assert writes == [] and [cache.get_seq_length(i) for i in range(LAYERS)] == [0] * LAYERS     # in no layer, in neither pass
        return out
    (want, _), cache_like = step(0), object()
    with pytest.warns(UserWarning, match="cannot be used under gradient checkpointing; (past_key_values|cache) set to None"):
        got, runs = step(2)
    _same(got, want)
    assert runs == [(1, 1), (1, 0), (1, 0)]
    layer = torch.nn.Module()
    assert moe_keep._without_cache(layer, {"use_cache": True, "x": 1}) == {"use_cache": False, "x": 1}
    for name in ("past_key_value", "past_key_values", "layer_past", "cache"):                         # by version, and by layer
        with pytest.warns(UserWarning, match=f"; {name} set to None"):
            assert moe_keep._without_cache(layer, {name: cache_like, "x": 1}) == {name: None, "x": 1}
    with pytest.warns(UserWarning, match="; kv_store set to None"):                                  # a name of a later version
        assert moe_keep._without_cache(layer, {"kv_store": tr.DynamicCache(), "x": 1}) == {"kv_store": None, "x": 1}
    layer._can_checkpoint_with_cache = True                                                          # a layer that only reads it
    assert moe_keep._without_cache(layer, {"cache": cache_like}) == {"cache": cache_like}


@pytest.mark.parametrize("attention", ["nf4", "nf4-fused"])
def test_a_cached_forward_in_training_mode_is_the_one_without_kept_layers(checkpoint, monkeypatch, attention):
    """Sampling without ``model.eval()``: nothing is recomputed. Kept layers do with the cache what the installed version does in the others."""
    ids = torch.randint(0, VOCAB, (1, 8), generator=torch.Generator().manual_seed(3))

    def logits(n):
        model, cache = _model(checkpoint, monkeypatch, attention, "recipe, reentrant default", n), tr.DynamicCache()
        with torch.no_grad():
            out = [model(input_ids=part, past_key_values=cache, use_cache=True).logits for part in (ids[:, :6], ids[:, 6:])]
        return out, [cache.get_seq_length(i) for i in range(LAYERS)]
    (want, lengths), (got, same_lengths) = logits(0), logits(2)
    assert lengths == same_lengths and all(map(torch.equal, got, want))


def test_in_eval_nothing_is_checkpointed(checkpoint, monkeypatch):
    model = _model(checkpoint, monkeypatch, "nf4-fused", "recipe, reentrant default", 2)
    want, _ = _step(model)
    got, runs = _step(model.eval())
    _same(got, want)
    assert runs == [(0, 0)] * LAYERS


def test_a_kept_child_runs_under_its_layers_own_checkpoint_function(checkpoint, monkeypatch):
    model, calls = _model(checkpoint, monkeypatch, "nf4", "recipe, reentrant default", 0), []
    for i, layer in enumerate(model.model.layers):
        own = layer._gradient_checkpointing_func
        layer._gradient_checkpointing_func = lambda fn, *a, _own=own, _i=i, **kw: (calls.append((_i, len(a), kw)), _own(fn, *a, **kw))[1]
    assert moe_keep.keep_moe_activations(model, 2) == 2
    _step(model)
    assert calls[1:] == [(1, 1, {}), (2, 1, {})] and calls[0][0] == 0          # the hidden states by position, and nothing else asked


@pytest.mark.parametrize("reentrant", [True, False])
def test_every_input_that_needs_a_gradient_gets_its_own(reentrant):
    """Two positional and two keyword tensors, each with another effect on the output, and dropout: checkpointed is as called.
    They come from one tensor, as a layer's inputs do: a keyword tensor that is not passed on would send the recompute's own backward
    through that shared graph."""
    from torch.utils.checkpoint import checkpoint as ckpt
    torch.manual_seed(5)
    child = torch.nn.Linear(6, 6)
    start = torch.randn(4, 4, 6)

    def call(a, b, *, c, d, shift, scale):
        out = child(a) * torch.sigmoid(b) + 3 * torch.tanh(c) * d ** 2 + shift
        return torch.nn.functional.dropout(out * scale, 0.5, training=True), 2 * shift

    def run(through):
        leaf = start.clone().requires_grad_()
        x = dict(zip("abcd", torch.tanh(leaf).unbind()))
        for v in x.values():
            v.retain_grad()
        child.zero_grad(set_to_none=True)
        torch.manual_seed(9)
        out, shift = through((x["a"], x["b"]), {"c": x["c"], "d": x["d"], "shift": torch.ones(6), "scale": 0.7})
        if not reentrant:                                                            # (a reentrant checkpoint marks every output)
            assert not shift.requires_grad                                           # one output without a gradient is no fault
        torch.manual_seed(10)                                                        # another state when the backward runs
        out.square().sum().backward()
        return {"out": out.detach(), "leaf": leaf.grad, **{k: v.grad for k, v in x.items()}, "weight": child.weight.grad.clone()}
    want = run(lambda a, kw: call(*a, **kw))
    got = run(lambda a, kw: moe_keep._checkpoint_child(functools.partial(ckpt, use_reentrant=reentrant), child, call, a, kw))
    assert all(v is not None and v.any() for v in want.values()) and [k for k in want if got[k] is None or not torch.equal(got[k], want[k])] == []


def test_attention_that_would_not_train_raises(checkpoint, monkeypatch):
    """A reentrant checkpoint whose inputs need no gradient returns an output that needs none: torch warns, this raises."""
    model = _model(checkpoint, monkeypatch, "nf4", "environment, reentrant", LAYERS)
    model.get_input_embeddings()._forward_hooks.clear()                              # enable_input_require_grads' hooks
    ids = torch.randint(0, VOCAB, (1, 8))
    with pytest.raises(RuntimeError, match="would not train.*enable_input_require_grads"):
        model(input_ids=ids, labels=ids)
    with torch.no_grad():
        assert torch.isfinite(model(input_ids=ids, labels=ids).loss)                  # no gradient is asked for
    for name, p in model.named_parameters():
        if "self_attn" in name:
            p.requires_grad_(False)
    model(input_ids=ids, labels=ids).loss.backward()                                  # nothing in attention to train
    assert all(p.grad is not None for m in model.modules() if isinstance(m, ExpertsLoRA) for p in m.parameters() if p.requires_grad)


def test_attention_is_not_checkpointed_twice_when_a_trainer_switches_checkpointing_on_again(checkpoint, monkeypatch):
    model = _model(checkpoint, monkeypatch, "nf4-fused", "environment, non-reentrant", LAYERS)
    want, _ = _step(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    got, runs = _step(model)
    _same(got, want)
    assert runs == [(1, 1)] * LAYERS and moe_keep.moe_keep_installed(model)["layers"] == 0


def test_the_fusion_refuses_a_kept_layer(checkpoint, monkeypatch):
    """Fusing replaces attention's forward, and the checkpoint sits on it."""
    model = _model(checkpoint, monkeypatch, "nf4", "environment, non-reentrant", 1)
    with pytest.warns(UserWarning, match="1 attention module.* call enable_fast_train before keep_moe_activations"):
        assert tq.enable_train_fuse_qkv(model) == LAYERS - 1
    assert list(tq.TRAIN_QKV_STATS["refused"]) == [f"model.layers.{LAYERS - 1}.self_attn"]
    assert "fuse first" in next(iter(tq.TRAIN_QKV_STATS["refused"].values()))
    assert _step(model)[1][-1] == (1, 0)


def test_a_child_that_returns_no_tensor_is_let_through():
    """The check reads tensors, bare or in a tuple; any other output says nothing about gradients."""
    child = torch.nn.Linear(2, 2)
    run = lambda fn, *a: fn(*a)                                                       # noqa: E731
    assert moe_keep._checkpoint_child(run, child, lambda x: {"out": x}, (torch.ones(1, 2),), {}).keys() == {"out"}
    with pytest.raises(RuntimeError, match="Linear has trainable parameters"):
        moe_keep._checkpoint_child(run, child, lambda x: (x, None), (torch.ones(1, 2),), {})
