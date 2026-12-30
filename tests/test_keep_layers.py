# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Whole decoder layers kept by the micro-batch's length (``engines/keep_layers.py``), on a CPU.

A tiny Qwen3-MoE goes through ``prepare_qlora_training``. grouped-nf4-gemm's adapter code runs for real; stood in for are only the launches that
need a card: the frozen experts' product, the norm and the rotary embedding. Read here: the same bytes in every gradient, what runs again in the
backward, how many layers each length keeps, and that a kept layer holds no more than its price. Not read: time, and a card's peak."""
from __future__ import annotations

import collections
import gc
import os
import re
import types

import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")
pytest.importorskip("accelerate")
from torch.multiprocessing.reductions import StorageWeakRef  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402
from torch.utils._pytree import tree_leaves  # noqa: E402

kernel = pytest.importorskip("nf4_qlora", reason="needs grouped-nf4-gemm")
if not hasattr(kernel, "_compact_delta_enabled"):
    pytest.skip("this grouped-nf4-gemm has no compact adapter form", allow_module_level=True)

from test_backward_prefetch import _StandInProj  # noqa: E402

from experts4bit_qlora import adapter_schema, recipe  # noqa: E402
from experts4bit_qlora.arch.topology import describe_moe  # noqa: E402
from experts4bit_qlora.engines import fast, kept_tensors, layer_major, moe_keep, qkv_fuse  # noqa: E402
from experts4bit_qlora.engines import keep_layers as kl  # noqa: E402
from experts4bit_qlora.engines import rmsnorm_train as rn  # noqa: E402
from experts4bit_qlora.engines import rope_train as rp  # noqa: E402
from experts4bit_qlora.recipe import QLoRASetup, estimate_qlora_footprint, prepare_qlora_training  # noqa: E402

LAYERS, VOCAB = 3, 97
QWEN = os.path.join(os.path.dirname(__file__), "fixtures", "topology_controls", "qwen3-30b-a3b")
#: attention store -> (attn_4bit, E4B_TRAIN_FUSE_QKV)
ATTENTION = {"nf4-fused": (True, "1"), "nf4": (True, "0"), "bf16": (False, "1")}
#: the recomputed layers' checkpoint: E4B_CKPT_OFFLOAD
CHECKPOINT = {"reentrant": None, "reentrant, inputs in host memory": "1", "non-reentrant": "0"}


class _Launch:
    def __init__(self, f):
        self.f = f

    def __getitem__(self, grid):
        return self.f


def _rms_forward(x, w, y, r, stride, n, eps, **_):
    f = x.float()
    r.copy_(torch.rsqrt((f * f).sum(1) / n + eps))
    y.copy_((f * r[:, None]).to(y.dtype).float() * w.float())


def _rms_backward(dy, x, w, r, dx, stride, n, **_):
    f, g = x.float(), (dy.float() * w.float()).to(dx.dtype).float()
    dx.copy_(g * r[:, None] - f * (r ** 3 * ((g * f).sum(1) / n))[:, None])


def _rotate(x, cos, sin, backward):
    half, c, s = x.shape[-1] // 2, cos[:, None], sin[:, None] * (-1 if backward else 1)
    a, b, y = x[..., :half], x[..., half:], torch.empty_like(x)
    y[..., :half] = a * c[..., :half] - b * s[..., :half]
    y[..., half:] = b * c[..., half:] + a * s[..., half:]
    return y


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    for var in [v for v in os.environ if v.startswith(("E4B_", "NF4_QLORA_", "GNF4_"))]:
        monkeypatch.delenv(var)
    monkeypatch.setenv(kept_tensors.COMPACT, "")                              # so that it is gone after the test, whatever the test left on
    monkeypatch.delenv(kept_tensors.COMPACT)
    monkeypatch.setattr(kept_tensors, "_ASKED", set())
    monkeypatch.setattr(kernel.FusedGroupedNf4, "forward", staticmethod(lambda ctx, a, p, m, s, i, w=None, d=True: _StandInProj.forward(ctx, a, p, m, s, i, w)))
    monkeypatch.setattr(kernel.FusedGroupedNf4, "backward", staticmethod(lambda ctx, g: (_StandInProj.backward(ctx, g)[0],) + (None,) * 6))
    triton = types.SimpleNamespace(next_power_of_2=lambda n: n)
    monkeypatch.setattr(rn, "triton", triton)
    monkeypatch.setattr(rn, "_rms_fwd_launch", _Launch(_rms_forward))
    monkeypatch.setattr(rn, "_rms_bwd_launch", _Launch(_rms_backward))
    monkeypatch.setattr(rp, "triton", triton)
    monkeypatch.setattr(rp, "_launch", _rotate)
    monkeypatch.setattr(rp, "_eligible", lambda *_: True)
    monkeypatch.setattr(moe_keep, "_experts_offloaded", lambda layer: False)        # it asks for a card
    monkeypatch.setattr(adapter_schema, "resolved_training_facts", lambda *_, **__: {})     # a manifest's record, not read here


def _config(**kw):
    sizes = dict(hidden_size=128, intermediate_size=128, moe_intermediate_size=64, num_experts=4, num_experts_per_tok=2, num_hidden_layers=LAYERS,
                 num_attention_heads=4, num_key_value_heads=2, head_dim=64, vocab_size=VOCAB, max_position_embeddings=4096, decoder_sparse_step=1,
                 norm_topk_prob=True, tie_word_embeddings=False)
    return tr.Qwen3MoeConfig(**{**sizes, **kw})


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("kept")
    tr.Qwen3MoeForCausalLM(_config()).to(torch.bfloat16).save_pretrained(path)
    return str(path)


def _setup(attention="nf4-fused", **kw):
    return QLoRASetup(**{**dict(r=4, alpha=8, attention_adapter_dtype="fp32", attn_4bit=ATTENTION[attention][0], pin=False), **kw})


def _gradient_bytes(topology, setup):
    return next(i.bytes for i in estimate_qlora_footprint(topology, setup, tokens_per_microbatch=1).items if i.name == "adapter gradients")


def _limit(topology, setup, tokens, n, width=0, first=True):
    """The smallest limit, in GB, under which ``tokens`` positions keep ``n`` layers, in a step's ``first`` micro-batch or in a later one."""
    held = recipe.held_bytes(estimate_qlora_footprint(topology, setup, tokens_per_microbatch=1))
    new = _gradient_bytes(topology, setup) if first else 0
    low, high = 1e-3, 100.0
    for _ in range(60):
        gb = (low + high) / 2
        enough = recipe.kept_layers(topology, kl.replace(setup, keep_layers_under_gb=gb), tokens, held, width=width, new_gradients=new)[0] >= n
        low, high = (low, gb) if enough else (gb, high)
    return high


def _model(path, monkeypatch, *, attention="nf4-fused", checkpoint="reentrant", way="recipe", gb=None, **kw):
    monkeypatch.setenv("E4B_TRAIN_FUSE_QKV", ATTENTION[attention][1])
    if CHECKPOINT[checkpoint] is None:
        monkeypatch.delenv("E4B_CKPT_OFFLOAD", raising=False)
    else:
        monkeypatch.setenv("E4B_CKPT_OFFLOAD", CHECKPOINT[checkpoint])
    torch.manual_seed(1234)
    setup = _setup(attention, **kw)
    model = prepare_qlora_training(path, kl.replace(setup, keep_layers_under_gb=gb if way == "recipe" else None), device="cpu").model
    if way == "call" and gb is not None:
        kl.keep_layers_under(model, gb, setup)
    for norm in [m for m in model.modules() if getattr(m, "_e4b_rmsnorm_train", False)]:       # the patched forward asks for a card
        norm.forward = lambda x, m=norm: rn.rmsnorm_frozen(x, m.weight, m.variance_epsilon)
    g = torch.Generator().manual_seed(77)
    with torch.no_grad():                           # both halves of every adapter start non-zero, so every gradient says something
        for name, p in sorted(model.named_parameters()):
            if p.requires_grad and "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 1e-2)
    return model.train()


def _batch(rows=2, width=24, padded=True):
    ids = torch.randint(0, VOCAB, (rows, width), generator=torch.Generator().manual_seed(3))
    mask = torch.ones_like(ids)
    if padded:
        mask[-1, : width // 3] = 0
    return dict(input_ids=ids, labels=ids, attention_mask=mask)


def _step(model, *batches):
    """The gradients of one accumulation step, its losses, and for each micro-batch how often each layer's (attention, experts) ran in the backward."""
    counts, on, hooks = None, False, []

    def count(i, k):
        def hook(*_):
            if on:
                counts[i][k] += 1
        return hook
    for i, layer in enumerate(model.model.layers):
        for k, m in enumerate((layer.self_attn.o_proj, layer.mlp.experts)):
            hooks.append(m.register_forward_pre_hook(count(i, k)))
    model.zero_grad(set_to_none=True)
    runs, losses = [], []
    for batch in batches:
        counts = [[0, 0] for _ in range(LAYERS)]
        loss = model(**batch).loss
        on = True
        loss.backward()
        on = False
        runs.append([tuple(c) for c in counts])
        losses.append(loss.detach())
    for h in hooks:
        h.remove()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert grads.keys() == {n for n, p in model.named_parameters() if p.requires_grad} and all(g.abs().sum() > 0 for g in grads.values())
    return grads, losses, runs


def _same(got, want):
    assert got[0].keys() == want[0].keys()
    assert not [n for n in want[0] if not torch.equal(got[0][n], want[0][n])]
    assert all(torch.equal(a, b) for a, b in zip(got[1], want[1]))


AGAIN, NOT_AGAIN = (1, 1), (0, 0)


@pytest.mark.parametrize("padded", [True, False], ids=["mask", "no mask"])
@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("ckpt", CHECKPOINT)
@pytest.mark.parametrize("way", ["recipe", "call"])
def test_the_gradients_are_the_recomputed_layers_bytes(checkpoint, monkeypatch, way, ckpt, attention, padded):
    batch, topology = _batch(padded=padded), describe_moe(checkpoint)
    monkeypatch.setenv("E4B_TRAIN_FUSE_QKV", ATTENTION[attention][1])
    want = _step(_model(checkpoint, monkeypatch, attention=attention, checkpoint=ckpt), batch)
    assert want[2] == [[AGAIN] * LAYERS]
    for n in (1, LAYERS):
        gb = _limit(topology, _setup(attention), 48, n, 24)
        model = _model(checkpoint, monkeypatch, attention=attention, checkpoint=ckpt, way=way, gb=gb)
        got = _step(model, batch)
        assert got[2] == [[AGAIN] * (LAYERS - n) + [NOT_AGAIN] * n]
        _same(got, want)
        assert all(layer.gradient_checkpointing for layer in model.model.layers) and not kept_tensors.KEEPING
        assert os.environ[kept_tensors.COMPACT] == "1"


def test_keys_and_values_copied_for_each_query_group_are_made_again(checkpoint, monkeypatch):
    """What Transformers does with a mask on a card. On a Mac its attention may take the groups as they are, so the copy is forced here."""
    from transformers.integrations import sdpa_attention
    copies, real = [], sdpa_attention.repeat_kv
    monkeypatch.setattr(sdpa_attention, "use_gqa_in_sdpa", lambda attention_mask, key, value=None: False)
    monkeypatch.setattr(sdpa_attention, "repeat_kv", lambda x, n: copies.append(n) or real(x, n))
    want = _step(_model(checkpoint, monkeypatch), _batch())
    copies.clear()
    got = _step(_model(checkpoint, monkeypatch, gb=50.0), _batch())
    assert got[2] == [[NOT_AGAIN] * LAYERS]
    _same(got, want)
    assert copies.count(2) == 4 * LAYERS                    # k and v of each layer, in the forward and again in the backward
    held, _ = _held_by_a_layer(checkpoint, monkeypatch, _batch(2, 256))
    assert held <= recipe.kept_layer_bytes(describe_moe(checkpoint), _setup(), 512, 256)


@pytest.mark.parametrize("asks", [lambda attention_mask, key: False, lambda attention_mask, key, value: False], ids=["mask, key", "mask, key, value"])
def test_transformers_question_about_query_groups_is_asked_as_it_takes_it(monkeypatch, asks):
    from transformers.integrations import sdpa_attention
    monkeypatch.setattr(sdpa_attention, "use_gqa_in_sdpa", asks)
    module, k, v = types.SimpleNamespace(num_key_value_groups=2), torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4)
    got = qkv_fuse._kept_attention(lambda m, q, k, v, mask: (m.num_key_value_groups, k, v), module, None, k, v, None)
    assert got[0] == 1 and module.num_key_value_groups == 2
    assert torch.equal(got[1], k.repeat_interleave(2, 1)) and torch.equal(got[2], v.repeat_interleave(2, 1))


def _close(got, want):
    assert got[0].keys() == want[0].keys()
    both = [*((got[0][n], g) for n, g in want[0].items()), *zip(got[1], want[1], strict=True)]
    assert all((a - b).abs().max() <= 1e-6 * b.abs().max() for a, b in both)


def _nothing_kept(path, monkeypatch, *batches, adapter_dtype="bf16", **kw):
    """The step that all layers kept must give byte for byte. A kept layer uses the kernel's compact adapter form, and with fp32 expert adapters that
    form's product differs from the default's in the last bit on some processors: there this is the compact form, close to the default."""
    default = _step(_model(path, monkeypatch, adapter_dtype=adapter_dtype, **kw), *batches)
    if adapter_dtype != "fp32":
        return default
    with monkeypatch.context() as form:
        form.setenv(kept_tensors.COMPACT, "1")
        compact = _step(_model(path, monkeypatch, adapter_dtype=adapter_dtype, **kw), *batches)
    assert compact[2] == default[2]
    _close(compact, default)
    return compact


@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_long_rows_take_the_kernels_buckets(checkpoint, monkeypatch, dtype):
    batch = _batch(9, 1000, padded=False)                   # 18,000 routed rows: over the 16,384 where the kernel pads by buckets
    calls = []
    monkeypatch.setattr(kernel, "_lora_delta_bucketed", lambda *a, _f=kernel._lora_delta_bucketed, **k: calls.append(1) or _f(*a, **k))
    want = _nothing_kept(checkpoint, monkeypatch, batch, adapter_dtype=dtype)
    calls.clear()
    got = _step(_model(checkpoint, monkeypatch, adapter_dtype=dtype, gb=50.0), batch)
    assert calls and got[2] == [[NOT_AGAIN] * LAYERS]
    _same(got, want)


def test_each_micro_batch_of_a_step_keeps_what_its_own_length_allows(checkpoint, monkeypatch):
    batches = [_batch(width=w) for w in (96, 24, 48, 96)]
    want = _step(_model(checkpoint, monkeypatch), *batches)
    model = _model(checkpoint, monkeypatch, gb=_limit(describe_moe(checkpoint), _setup(), 192, 1, 96, first=False))
    got = _step(model, *batches)
    kept = [sum(r == NOT_AGAIN for r in runs) for runs in got[2]]
    assert kept[0] == kept[3] == 1 < kept[2] <= kept[1] == LAYERS
    _same(got, want)
    report = model._e4b_kept_layers.report()
    assert (report["forwards"], report["layer_passes"], report["layer_passes_kept"]) == (4, 12, sum(kept)) and report["last_positions_and_layers"] == (192, 1)


def test_a_steps_first_micro_batch_does_not_pay_for_gradients_that_do_not_exist(checkpoint, monkeypatch):
    kw = dict(r=32, alpha=32)                               # adapters large enough for a gradient to weigh as much as a kept layer
    topology, setup, batches = describe_moe(checkpoint), _setup(**kw), [_batch(width=48)] * 3
    want = _step(_model(checkpoint, monkeypatch, **kw), *batches)
    gb = _limit(topology, setup, 96, 3, 48)

    def kept(got):
        return [sum(r == NOT_AGAIN for r in runs) for runs in got[2]]
    model = _model(checkpoint, monkeypatch, gb=gb, **kw)
    got = _step(model, *batches)
    assert kept(got)[0] == 3 > kept(got)[1] == kept(got)[2]
    _same(got, want)
    model.zero_grad(set_to_none=False)                      # zeroed, and still in memory
    model(**batches[0])
    assert model._e4b_kept_layers.last == (96, kept(got)[1])
    next(p for p in model.parameters() if p.requires_grad).grad = None       # one is gone, the others are there
    model(**batches[0])
    assert model._e4b_kept_layers.last == (96, kept(got)[1])
    model.zero_grad()
    model(**batches[0])
    assert model._e4b_kept_layers.last == (96, 3)


def test_off_and_on_again(checkpoint, monkeypatch):
    batch, gb = _batch(), _limit(describe_moe(checkpoint), _setup(), 48, 2, 24)
    model = _model(checkpoint, monkeypatch)
    want, own = _step(model, batch), [dict(layer.__dict__).get("forward") for layer in model.model.layers]
    for _ in range(2):
        kl.keep_layers_under(model, gb, _setup())
        kl.keep_layers_under(model, gb, _setup())                  # twice is once
        got = _step(model, batch)
        assert got[2] == [[AGAIN, NOT_AGAIN, NOT_AGAIN]]
        _same(got, want)
        assert kl.release_kept_layers(model) == LAYERS and kl.release_kept_layers(model) == 0
        assert [layer.__dict__.get("forward") for layer in model.model.layers] == own
        got = _step(model, batch)
        assert got[2] == [[AGAIN] * LAYERS]
        _same(got, want)
    kl.keep_layers_under(model, gb, _setup())
    fast.disable_fast_train(model)
    assert not hasattr(model, "_e4b_kept_layers") and not model.model._forward_pre_hooks and not model.model._forward_hooks


def test_nothing_is_kept_where_nothing_would_be_recomputed(checkpoint, monkeypatch):
    model, batch = _model(checkpoint, monkeypatch, gb=50.0), _batch()
    seen, kept = [], model._e4b_kept_layers
    model.model.layers[0].mlp.register_forward_pre_hook(lambda *_: seen.append((kept_tensors.KEEPING, sum(kept.on))))
    with torch.no_grad():
        model(**batch)
    model.eval()
    model(**batch)
    model.train()
    model.gradient_checkpointing_disable()
    model(**batch)
    assert seen == [(False, 0)] * 3 and kept.forwards == 0 and not any(x.gradient_checkpointing for x in model.model.layers)
    model.gradient_checkpointing_enable()
    model(**batch)
    assert seen[3:] == [(True, LAYERS)] and kept.forwards == 1


def test_a_failed_forward_leaves_the_checkpointing_as_it_was(checkpoint, monkeypatch):
    model = _model(checkpoint, monkeypatch, gb=50.0)
    hook = model.model.layers[1].mlp.register_forward_pre_hook(lambda *_: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        model(**_batch())
    hook.remove()
    assert all(x.gradient_checkpointing for x in model.model.layers) and not any(model._e4b_kept_layers.on)
    assert not kept_tensors.KEEPING


def test_autocast_is_refused_before_the_forward(checkpoint, monkeypatch):
    model, ran = _model(checkpoint, monkeypatch, gb=50.0), []
    model.model.layers[0].register_forward_pre_hook(lambda *_: ran.append(1))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="autocast"):
            model(**_batch())
        assert not ran and all(x.gradient_checkpointing for x in model.model.layers) and model._e4b_kept_layers.forwards == 0
        kl.release_kept_layers(model)
        model(**_batch()).loss.backward()
    assert ran


def test_packed_rows_without_a_mask_are_priced_with_one(checkpoint, monkeypatch):
    batch = _batch(1, 256, padded=False)
    del batch["attention_mask"]
    batch["position_ids"] = torch.cat([torch.arange(100), torch.arange(156)])[None]
    want = _step(_model(checkpoint, monkeypatch), batch)
    model = _model(checkpoint, monkeypatch, gb=50.0)
    asked, choose = [], model._e4b_kept_layers.choose
    model._e4b_kept_layers.choose = lambda *a: asked.append(a) or choose(*a)
    got = _step(model, batch)
    assert asked == [(256, 256, True)] and got[2] == [[NOT_AGAIN] * LAYERS]
    _same(got, want)
    held, what = _held_by_a_layer(checkpoint, monkeypatch, batch)
    if any("softmax" in op and len(shape) == 4 for _, op, shape in what):
        pytest.skip("this torch's CPU attention holds its probabilities, which the kernels priced here do not")
    assert held <= recipe.kept_layer_bytes(describe_moe(checkpoint), _setup(), 256, 256)


def test_an_optimizer_step_before_the_backward_raises(checkpoint, monkeypatch):
    model = _model(checkpoint, monkeypatch, gb=50.0)
    loss = model(**_batch()).loss
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(1e-3)
    with pytest.raises(RuntimeError, match="in ?place"):
        loss.backward()


@pytest.fixture
def compact(monkeypatch):
    """(in a kept layer, the compact form) of every adapter call."""
    seen, real = [], kernel._compact_delta_enabled
    monkeypatch.setattr(kernel, "_compact_delta_enabled", lambda: seen.append((kept_tensors.KEEPING, real())) or seen[-1][1])
    return seen


@pytest.mark.parametrize("way", ["recipe", "call"])
@pytest.mark.parametrize("own", [None, "0", "", "1"])
def test_the_kernels_compact_form_is_on_for_the_whole_run_unless_you_say_otherwise(checkpoint, monkeypatch, compact, own, way):
    want = _step(_model(checkpoint, monkeypatch), _batch())
    assert set(compact) == {(False, False)} and kept_tensors.COMPACT not in os.environ               # nothing without the setting
    if own is not None:
        monkeypatch.setenv(kept_tensors.COMPACT, own)
    model = _model(checkpoint, monkeypatch, way=way, gb=_limit(describe_moe(checkpoint), _setup(), 48, 1, 24))
    for _ in range(2):
        compact.clear()
        _same(_step(model, _batch()), want)
        assert set(compact) == {(True, True), (False, own in (None, "1"))}
        assert os.environ[kept_tensors.COMPACT] == ("1" if own is None else own)
    assert kl.release_kept_layers(model) == LAYERS
    assert os.environ.get(kept_tensors.COMPACT) == own and not kept_tensors._ASKED
    compact.clear()
    _same(_step(model, _batch()), want)
    assert set(compact) == {(False, own == "1")}


@pytest.mark.parametrize("own", [None, "0", "1"])
def test_with_fp32_expert_adapters_the_recomputed_layers_keep_the_kernels_ladder(checkpoint, monkeypatch, compact, own):
    """The kernel puts an fp32 adapter's padded block on a ladder of a few sizes, and its compact form does not: the last bit may differ."""
    rungs, real = [], kernel._ladder_up
    monkeypatch.setattr(kernel, "_ladder_up", lambda n: rungs.append(kept_tensors.KEEPING) or real(n))
    want = _step(_model(checkpoint, monkeypatch, adapter_dtype="fp32"), _batch())
    plain = len(rungs)
    assert plain and plain % LAYERS == 0
    if own is not None:
        monkeypatch.setenv(kept_tensors.COMPACT, own)
    model = _model(checkpoint, monkeypatch, adapter_dtype="fp32", gb=_limit(describe_moe(checkpoint), _setup(adapter_dtype="fp32"), 48, 1, 24))
    compact.clear(), rungs.clear()
    _close(_step(model, _batch()), want)
    assert set(compact) == {(True, True), (False, own == "1")} and os.environ.get(kept_tensors.COMPACT) == own and not kept_tensors._ASKED
    assert rungs == ([] if own == "1" else [False] * (plain * (LAYERS - 1) // LAYERS))


def test_the_compact_form_is_taken_back_once(monkeypatch):
    """A model that is collected late, or taken back twice, does not clear what somebody else has set since."""
    monkeypatch.delenv(kept_tensors.COMPACT, raising=False)
    one, two = kept_tensors.compact_from_now(), kept_tensors.compact_from_now()
    one(), one()
    assert os.environ[kept_tensors.COMPACT] == "1" and len(kept_tensors._ASKED) == 1
    two()
    assert kept_tensors.COMPACT not in os.environ and not kept_tensors._ASKED
    monkeypatch.setenv(kept_tensors.COMPACT, "1")
    one(), two()
    assert os.environ[kept_tensors.COMPACT] == "1"


def test_the_compact_form_goes_with_the_last_model_that_has_kept_layers(checkpoint, monkeypatch):
    on = lambda: os.environ.get(kept_tensors.COMPACT)  # noqa: E731
    one, two = (_model(checkpoint, monkeypatch, gb=50.0) for _ in range(2))
    kl.keep_layers_under(one, 50.0, _setup())                                 # again, on the same model
    assert on() == "1" and len(kept_tensors._ASKED) == 2
    fast.disable_fast_train(one)
    assert on() == "1" and len(kept_tensors._ASKED) == 1 and kl.release_kept_layers(one) == 0
    with pytest.raises(ValueError, match="enable_fast_train first"):
        kl.keep_layers_under(one, 50.0, _setup())                             # a refusal asks for nothing
    assert len(kept_tensors._ASKED) == 1
    del two                                                                   # never released, only gone
    gc.collect()
    assert on() is None and not kept_tensors._ASKED
    three = _model(checkpoint, monkeypatch, gb=50.0)
    still = three._e4b_kept_layers                                            # released with somebody still holding it: that ends it too
    kl.release_kept_layers(three)
    assert on() is None and not kept_tensors._ASKED
    monkeypatch.setenv(kept_tensors.COMPACT, "1")                             # yours now, and a second release leaves it alone
    still.remove()
    assert on() == "1"
    monkeypatch.delenv(kept_tensors.COMPACT)
    kl.keep_layers_under(three, 50.0, _setup())
    monkeypatch.setenv(kept_tensors.COMPACT, "0")                             # your value, set later
    kl.release_kept_layers(three)
    assert on() == "0" and not kept_tensors._ASKED


# --- the price ------------------------------------------------------------------------------------------------------------------------------------

class _Live(TorchDispatchMode):
    """The storages made while it is on and still alive; ``cut`` ends a stretch: its name, the most bytes in it, and those left at its end."""

    def __init__(self):
        super().__init__()
        self.made, self.top, self.stretches = {}, 0, []

    def __torch_dispatch__(self, f, ty, args=(), kwargs=None):
        out = f(*args, **(kwargs or {}))
        old = {t.untyped_storage()._cdata for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)}
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.untyped_storage()._cdata not in old:
                self.made[t.untyped_storage()._cdata] = (StorageWeakRef(t.untyped_storage()), t.untyped_storage().nbytes(), str(f), tuple(t.shape))
        self.top = max(self.top, self.bytes())
        return out

    def alive(self):
        self.made = {k: entry for k, entry in self.made.items() if not entry[0].expired()}
        return list(self.made.values())

    def bytes(self):
        return sum(entry[1] for entry in self.alive())

    def cut(self, name):
        self.stretches.append((name, self.top, self.bytes()))
        self.top = self.bytes()


def _held_by_a_layer(path, monkeypatch, batch, **kw):
    """The storages that live between forward and backward with 3 layers kept, less those with 2, by size and maker."""
    def live(n):
        model = _model(path, monkeypatch, gb=50.0, **kw)
        kept = model._e4b_kept_layers
        kept.choose = lambda *_: n
        with _Live() as live_ones:
            out = model(**batch)
        assert kept.last[1] == n
        gc.collect()
        got = collections.Counter(entry[1:] for entry in live_ones.alive())
        del out
        return got
    three, two = live(3), live(2)
    more = {k: three[k] - two[k] for k in three | two if three[k] != two[k]}         # a recomputed layer holds its input, and so does a kept one
    return sum(k[0] * c for k, c in more.items()), more


@pytest.mark.parametrize("padded", [True, False], ids=["mask", "no mask"])
@pytest.mark.parametrize("kw", [dict(), dict(attention="nf4"), dict(attention="bf16"), dict(adapter_dtype="fp32")], ids=["fused q/k/v", "nf4", "bf16", "fp32 experts"])
def test_a_kept_layer_holds_no_more_than_its_price(checkpoint, monkeypatch, kw, padded):
    batch, width = _batch(2, 256, padded), 256 if padded else 0
    held, what = _held_by_a_layer(checkpoint, monkeypatch, batch, **kw)
    if not padded and any("softmax" in op and len(shape) == 4 for _, op, shape in what):
        pytest.skip("this torch's CPU attention without a mask holds its probabilities, which the kernels priced here do not")
    monkeypatch.setenv("E4B_TRAIN_FUSE_QKV", ATTENTION[kw.get("attention", "nf4-fused")][1])
    price = recipe.kept_layer_bytes(describe_moe(checkpoint), _setup(**kw), 512, width)
    assert 0.75 * price < held <= price, (held, price, sorted(what.items(), key=lambda x: -abs(x[0][0] * x[1]))[:20])


def _moments(path, monkeypatch, batch, n, first, **kw):
    """``[(name, most bytes, bytes at the end)]`` of one micro-batch with ``n`` layers kept: its forward, the loss's backward, each layer's from the
    last. Counted is what the micro-batch makes, so its gradients are in it when it is the step's ``first`` and not when they were there before."""
    model = _model(path, monkeypatch, gb=50.0, **kw)
    model._e4b_kept_layers.choose = lambda *_: n
    if not first:
        model(**batch).loss.backward()
    live = _Live()

    def ends(name):                                         # the gradient of what goes in is the last thing a backward makes
        def hook(m, args):
            args[0].register_hook(lambda g: live.cut(name))
        return hook
    hooks = [m.register_forward_pre_hook(ends(name)) for name, m in [("loss", model.model.norm), *enumerate(model.model.layers)]]
    with live:
        out = model(**batch)
        live.cut("forward")
        for h in hooks:                                     # a recomputed layer runs its forward again
            h.remove()
        out.loss.backward()
    return live.stretches


def test_the_gradients_come_layer_by_layer_and_every_moment_is_priced(checkpoint, monkeypatch):
    """What a card has beside this CPU's count, the kernels' own work, is taken from the count itself: a step that keeps nothing."""
    kw, topology, batch, T = dict(r=32, alpha=32), describe_moe(checkpoint), _batch(2, 64), 128
    setup = _setup(**kw)
    new, one = _gradient_bytes(topology, setup), recipe.kept_layer_bytes(topology, setup, T, 64)
    counted = {(n, first): _moments(checkpoint, monkeypatch, batch, n, first, **kw) for n in range(LAYERS + 1) for first in (True, False)}
    names = ["forward", "loss", *reversed(range(LAYERS))]
    assert all([m[0] for m in moments] == names for moments in counted.values()) and new % LAYERS == 0
    for n in range(LAYERS + 1):                             # to the byte: none before the first layer's backward, then one layer's after each
        left = [a[2] - b[2] for a, b in zip(counted[n, True], counted[n, False])]
        assert left == [0, 0] + [new // LAYERS * j for j in range(1, LAYERS + 1)]
    always = LAYERS * T * topology.hidden_size * 2 + T * VOCAB * 2           # the layers' inputs and the output's logits, as the price has them
    plain = counted[0, False]
    loss, work = plain[1][1] - always, max(plain[0][1], *(m[1] for m in plain[2:])) - always
    monkeypatch.setattr(recipe, "_loss_bytes", lambda *_: (loss, ""))
    monkeypatch.setattr(recipe, "_pass_bytes", lambda *_, **__: (work, "", 0))
    kept = collections.defaultdict(set)
    for limit in range(always + min(loss, work), always + work + new + 4 * one, one // 20):          # what is there before the micro-batch: 0 bytes
        for first in (True, False):
            n, above, _ = recipe.kept_layers(topology, kl.replace(setup, keep_layers_under_gb=limit * (1 + recipe.ALLOCATOR_ROUNDING) / 1e9), T, new, width=64,
                                             new_gradients=new if first else 0)
            peak = max(m[1] for m in counted[n, first]) + (0 if first else new)
            assert n == 0 or peak <= limit + 2, (n, first, peak, limit)
            assert n == 0 or peak <= new + always + max(loss, work) + above
            kept[limit].add(n)
    assert {n for ns in kept.values() for n in ns} == set(range(LAYERS + 1)) and any(len(ns) == 2 for ns in kept.values())


@pytest.mark.parametrize("loss_is", ["whole", "small"])
@pytest.mark.parametrize("tokens", [100, 322, 498, 828, 930, 1130, 1510])
def test_no_moment_between_the_three_is_dearer(tokens, loss_is, monkeypatch):
    """Every moment of a micro-batch written out, against the three that ``kept_layers`` looks at. Whole, the loss is nearly always the dearest; a
    small one leaves that to the last layer's backward."""
    monkeypatch.setattr(fast, "ABSMAX_DQ_DEFAULT", True)
    if loss_is == "small":
        monkeypatch.setattr(recipe, "_loss_bytes", lambda *_: (10 ** 6, ""))
    topology, card, L = describe_moe(QWEN), ((12, 0), "2.14.1"), 48
    for output_kept in (True, False):
        setup = QLoRASetup(attn_4bit=True, r=16, alpha=16, attention_adapter_dtype="fp32", keep_layers_under_gb=24.0, output_kept=output_kept)
        foot = estimate_qlora_footprint(topology, setup, tokens_per_microbatch=1, optimizer="adamw_8bit", compute_capability=card[0], torch_version=card[1])
        held, new = recipe.held_bytes(foot), next(i.bytes for i in foot.items if i.name == "adapter gradients")
        routes, how, _ = recipe._card_routes(topology, setup, card, tokens)
        loss, work = recipe._loss_bytes(topology, tokens, None)[0], recipe._pass_bytes(topology, setup, tokens, None, routes, how, loss=False)[0]
        one = recipe.kept_layer_bytes(topology, setup, tokens, tokens)
        always = L * tokens * 2048 * 2 + (tokens * topology.vocab_size * 2 if output_kept else 0)
        for made in (0, new):
            own = -(-made // L)

            def dearest(n):
                layers = [(j * own if made else 0) + work + (n - j) * one for j in range(1, n + 1)]
                again = [made + work] if n < L else []
                return held - made + always + max([n * one + loss] + layers + again)
            fits = [n for n in range(L + 1) if dearest(n) <= 24.0e9 / (1 + recipe.ALLOCATOR_ROUNDING)]
            n, above, _ = recipe.kept_layers(topology, setup, tokens, held, card=card, new_gradients=made)
            assert n == max(fits, default=0)                 # none: the step is over the limit with nothing kept
            assert above == pytest.approx(max(dearest(n), held + always + work) - (held + always + max(loss, work)), abs=L)


@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
@pytest.mark.parametrize("switch", [None, *kl.HOLDS_MORE])
def test_the_refused_kernel_switches_hold_more_than_the_price(checkpoint, monkeypatch, switch, dtype):
    monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS_MIN_ROWS", "1")                # the kernel's buckets, which two of the three switch
    batch, price = _batch(2, 256), recipe.kept_layer_bytes(describe_moe(checkpoint), _setup(adapter_dtype=dtype), 512, 256)
    if switch:
        monkeypatch.setenv(switch, kl.HOLDS_MORE[switch])
        monkeypatch.setattr(kl, "HOLDS_MORE", {})
    assert (_held_by_a_layer(checkpoint, monkeypatch, batch, adapter_dtype=dtype)[0] > price) == bool(switch)


@pytest.mark.parametrize("tokens, gb", [(322, 24.0), (498, 24.0), (1130, 24.0), (1510, 24.0), (2048, 24.0), (2048, 34.0), (2048, 48.0)])
def test_the_estimate_covers_every_shorter_micro_batch(tokens, gb, monkeypatch):
    """A shorter micro-batch keeps more layers, so with this setting the price does not rise with the tokens between the size rules either. Under
    34 GB the longest keeps every layer, and one just below a rule does not."""
    monkeypatch.setattr(fast, "ABSMAX_DQ_DEFAULT", True)
    topology, setup = describe_moe(QWEN), _setup(attention_adapter_dtype="fp32", keep_layers_under_gb=gb, output_kept=False, r=16, alpha=16)

    def price(t, **kw):
        return estimate_qlora_footprint(topology, setup, tokens_per_microbatch=t, optimizer="adamw_8bit", compute_capability=(12, 0), torch_version="2.14.1", **kw)
    named, longest = price(tokens), price(tokens, fixed_length=True)
    most = max(price(t, fixed_length=True).device_bytes for t in {*range(tokens, 99, -37), 460, 806, 914, 1766, 1926, 2047} if t <= tokens)
    assert most <= named.device_bytes <= most + recipe.kept_layer_bytes(topology, setup, 460, 460)
    assert recipe.held_bytes(named) == recipe.held_bytes(longest)
    fills = any("fills the limit" in i.detail for i in named.items)
    assert fills == ((tokens, gb) not in ((322, 24.0), (2048, 24.0), (2048, 48.0)))         # all kept; not even the plain step fits at 1,766; all kept
    if tokens == 322:
        assert named.device_bytes == longest.device_bytes


def test_the_estimate_and_the_run_keep_the_same_number(checkpoint, monkeypatch):
    topology, setup = describe_moe(checkpoint), _setup(keep_layers_under_gb=_limit(describe_moe(checkpoint), _setup(), 512, 2, 512, first=False))
    model = _model(checkpoint, monkeypatch, gb=setup.keep_layers_under_gb)
    for tokens in (16, 300, 512, 700, 900, 2000):
        foot = estimate_qlora_footprint(topology, setup, tokens_per_microbatch=tokens)
        item = next(i for i in foot.items if i.name == "kept decoder layers")
        n, first = (int(x) for x in re.match(r"(\d+) of 3 layers kept .*?, (\d+) in a step's first", item.detail).groups())
        assert (n, first) == (model._e4b_kept_layers.choose(tokens, tokens), model._e4b_kept_layers.choose(tokens, tokens, True)) and first >= n
        plain = estimate_qlora_footprint(topology, _setup(), tokens_per_microbatch=tokens)
        assert foot.device_bytes <= max(setup.keep_layers_under_gb * 1e9, plain.device_bytes)
        assert (item.bytes > 0) == (n > 0) or first >= 1 >= n
    assert model._e4b_kept_layers.choose(300, 300) >= model._e4b_kept_layers.choose(512, 512) == 2 >= model._e4b_kept_layers.choose(700, 700)


def test_the_price_of_a_kept_layer_at_qwen3_30b(monkeypatch):
    monkeypatch.setattr(fast, "ABSMAX_DQ_DEFAULT", True)                    # the package's default; the suite's conftest pins the other
    topology, setup = describe_moe(QWEN), QLoRASetup(attn_4bit=True, r=16, alpha=16, attention_adapter_dtype="fp32", keep_layers_under_gb=24.0)
    each = recipe.kept_layer_bytes(topology, setup, 1130, 565)
    # the parts, written out: two residuals' worth of norms and one of the block, attention, both expert products
    products = 2 * (3 * 2048 + 3 * 4096 + 3 * 512 + 8 * (1536 + 2048))
    assert 1130 * products < each < 1130 * products * 1.14
    card = dict(compute_capability=(12, 0), torch_version="2.14.1")
    foot = {t: estimate_qlora_footprint(topology, setup, tokens_per_microbatch=t, optimizer="adamw_8bit", **card) for t in (300, 609, 1130)}
    assert all(f.device_bytes <= 24.0e9 / (1 + recipe.ALLOCATOR_ROUNDING) for f in foot.values())
    held, new = recipe.held_bytes(foot[1130]), next(i.bytes for i in foot[1130].items if i.name == "adapter gradients")
    assert held == recipe.held_bytes(foot[300])
    peaks = {}                                              # the estimate names the dearer of the two micro-batches: the first one can be it
    for t in (662, 700, 930, 1130):
        items = estimate_qlora_footprint(topology, setup, tokens_per_microbatch=t, optimizer="adamw_8bit", **card).items
        later, first = (recipe.kept_layers(topology, setup, t, held, card=((12, 0), "2.14.1"), new_gradients=g)[1] for g in (0, new))
        assert next(i.bytes for i in items if i.name == "kept decoder layers") == max(later, first)
        peaks[t] = first > later
    assert set(peaks.values()) == {True, False}
    alone = kl.replace(setup, output_kept=False)            # one step's four micro-batches: with every gradient there, and as its first
    assert [tuple(recipe.kept_layers(topology, alone, t, held, card=((12, 0), "2.14.1"), new_gradients=g)[0] for g in (0, new))
            for t in (930, 828, 498, 322)] == [(12, 25), (16, 30), (39, 48), (48, 48)]
    for t, f in foot.items():                       # one more layer would not fit
        n, above, one = recipe.kept_layers(topology, setup, t, held, card=((12, 0), "2.14.1"))
        assert n == 48 or f.device_bytes + one > 24.0e9 / (1 + recipe.ALLOCATOR_ROUNDING)


# --- refusals --------------------------------------------------------------------------------------------------------------------------------------

def test_a_loop_that_drops_the_output_does_not_pay_for_its_logits(checkpoint, monkeypatch):
    topology, held, dropped = describe_moe(checkpoint), _setup(), _setup(output_kept=False)
    a, b = (estimate_qlora_footprint(topology, s, tokens_per_microbatch=512) for s in (held, dropped))
    assert a.device_bytes - b.device_bytes == 512 * VOCAB * 2 and not [i for i in b.items if i.name == "logits held by the caller"]
    gb = _limit(topology, dropped, 512, 2, 512)             # what the output's logits take is a layer less
    model = _model(checkpoint, monkeypatch)
    for setup, argument, n in ((dropped, None, 2), (held, False, 2), (held, None, 1), (dropped, True, 1)):
        assert kl.keep_layers_under(model, gb, setup, output_kept=argument).choose(512, 512, True) == n, (setup.output_kept, argument)
    model = _model(checkpoint, monkeypatch, gb=gb, output_kept=False)
    assert model._e4b_kept_layers.choose(512, 512, True) == 2


@pytest.mark.parametrize("change, says", [
    (dict(keep_layers_under_gb=0), "a peak in GB"), (dict(keep_layers_under_gb=True), "a peak in GB"), (dict(keep_layers_under_gb=float("inf")), "a peak in GB"),
    (dict(expert_residency="host"), "on the device"), (dict(expert_kernel="reference"), "grouped_nf4"), (dict(train_experts=False), "trained expert adapters"),
    (dict(keep_moe_layers=2), "use one of the two")])
def test_a_setup_it_cannot_price_is_refused(change, says):
    why = recipe.setup_refusals(describe_moe(QWEN), QLoRASetup(**{**dict(keep_layers_under_gb=24.0), **change}))
    assert any(says in w for w in why), why


def test_other_models_and_the_layer_major_step_are_refused():
    other = next(p for p in sorted(os.scandir(os.path.dirname(QWEN)), key=lambda p: p.name) if os.path.exists(os.path.join(p.path, "config.json")) and "qwen3-30b" not in p.name)
    assert any("has no price" in w for w in recipe.setup_refusals(describe_moe(other.path), QLoRASetup(keep_layers_under_gb=24.0)))
    foot = estimate_qlora_footprint(describe_moe(QWEN), QLoRASetup(keep_layers_under_gb=24.0), tokens_per_microbatch=512, layer_major_microbatches=4)
    assert any("add up" in w for w in foot.refusals)


def test_a_model_it_cannot_price_is_refused(checkpoint, monkeypatch):
    model = _model(checkpoint, monkeypatch)

    def refused(says, setup=_setup(), **kw):
        with pytest.raises(ValueError, match=says):
            kl.keep_layers_under(model, 50.0, setup, **kw)
        assert not hasattr(model, "_e4b_kept_layers") and not model.model._forward_pre_hooks
    refused("adapters are", _setup(r=8))
    refused("adapters are", _setup(attention_adapter_dtype="bf16"))
    monkeypatch.setattr(moe_keep, "_experts_offloaded", lambda layer: True)
    refused("not resident")
    monkeypatch.setattr(moe_keep, "_experts_offloaded", lambda layer: False)
    norm = next(m for m in model.modules() if getattr(m, "_e4b_rmsnorm_train", False))
    norm._e4b_rmsnorm_train = False
    refused("must run fused")
    norm._e4b_rmsnorm_train = True
    model.config._attn_implementation = "eager"
    refused("'eager'")
    model.config._attn_implementation = "sdpa"
    model.model.layers[1].gradient_checkpointing = False
    refused("no recompute to avoid")
    model.model.layers[1].gradient_checkpointing = True
    assert moe_keep.keep_moe_activations(model, 1) == 1
    refused("use one of the two")
    moe_keep.release_moe_activations(model)
    for name, value in kl.HOLDS_MORE.items():
        monkeypatch.setenv(name, value)
        refused(f"{name}={value}")
        monkeypatch.setenv(name, "")
    for name, value in (("NF4_QLORA_PAD_BUCKETS", "0"), ("NF4_QLORA_PAD_BUCKETS_MIN_ROWS", "16385")):
        monkeypatch.setenv(name, value)
        refused("buckets away that the price counts on")
        monkeypatch.setenv(name, "")
    monkeypatch.delattr(kernel, "_compact_delta_enabled")
    refused("compact adapter form")
    monkeypatch.undo()


def test_the_other_ways_of_holding_layers_refuse_this_one(checkpoint, monkeypatch):
    model = _model(checkpoint, monkeypatch, gb=50.0)
    with pytest.raises(ValueError, match="use one of the two"):
        moe_keep.keep_moe_activations(model, 1)
    with pytest.raises(NotImplementedError, match="alive at once"):
        layer_major.layer_major_step(model, [_batch(), _batch()], [0.5, 0.5])
    fast.disable_fast_train(model)
    with pytest.raises(ValueError, match="enable_fast_train first"):
        kl.keep_layers_under(model, 50.0, _setup())


def test_a_peak_over_the_limit_is_said_and_changes_nothing(checkpoint, monkeypatch):
    model = _model(checkpoint, monkeypatch, gb=50.0)
    kept = model._e4b_kept_layers
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: int(51.25e9))
    monkeypatch.setattr(kept, "layers", kept.layers[:-1] + [types.SimpleNamespace(parameters=lambda: iter([types.SimpleNamespace(device=torch.device("cuda"))]))])
    with pytest.warns(RuntimeWarning, match="51.25 GB, 1.25 over the 50 GB"):
        assert kept.report()["peak_bytes"] == int(51.25e9)
    assert kept.choose(48, 24) == LAYERS


# --- the helper ------------------------------------------------------------------------------------------------------------------------------------

def test_again_saves_the_operation_and_checks_what_comes_back():
    x, rows = torch.randn(4, 3, requires_grad=True), torch.tensor([2, 0, 2])
    picked = x.index_select(0, rows)
    with kept_tensors.again((picked, torch.index_select, x, 0, rows)):
        y = (picked * picked).sum()
    y.backward()
    assert torch.equal(x.grad, torch.autograd.grad((x.index_select(0, rows) ** 2).sum(), x)[0])
    same = x.to(x.dtype)                                # a cast that did nothing: saved as it is
    with kept_tensors.again((same, lambda *_: 1 / 0, x)):
        (same * same).sum().backward()
    for changed in (0, 1):                              # an input of the operation, and a tensor saved as it is
        a, b = torch.randn(4, 3, requires_grad=True), torch.randn(3, 3, requires_grad=True)
        picked2, c = a.index_select(0, rows), b * 1
        with kept_tensors.again((picked2, torch.index_select, a, 0, rows)):
            z = (picked2 * c).sum()
        (a, c)[changed].detach().add_(1)
        with pytest.raises(RuntimeError, match="changed in place after the forward"):
            z.backward()
    with kept_tensors.again((picked, lambda t: t[:1], x)):
        z = (x.index_select(0, rows) * picked.detach()).sum()
    with pytest.raises(RuntimeError, match="came back as"):
        z.backward()
