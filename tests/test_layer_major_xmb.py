"""Cross-micro-batch expert execution: ``layer_major_step(..., moe_group=g)`` (engines/layer_major.py, module docstring).

What is pinned here, on tiny random models (fp32, CPU or CUDA):
- ``moe_group=1`` is the existing path, call for call: the split's code is never entered, and losses and gradients are
  ``torch.equal`` to a call without the argument;
- the split with one micro-batch per group is ``torch.equal`` to the stock forward (the guard's own check), and a decoder
  layer that is not ``residual + block(norm(residual))`` is refused before any backward;
- with a row-independent stand-in MoE block (elementwise only, so a row's output cannot depend on the call's row count),
  ``g = 2`` and ``g = 3`` are ``torch.equal`` to the stock forward and their gradients are the same sum; under every
  checkpoint kind (reentrant, non-reentrant, none), with micro-batches of unequal widths and a short last group;
- the block is dispatched once per group per layer (twice under checkpointing: forward and recompute), on the group's rows
  concatenated in micro-batch order;
- under expert offload (NF4, the real module) a ``g > 1`` step stages exactly what a ``g = 1`` step stages, one layer at a
  time, and leaves the same layer resident;
- the refusals.
"""
import json
import os

import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")

from experts4bit_qlora.engines import layer_major as lm  # noqa: E402
from experts4bit_qlora.engines.layer_major import LayerMajorDriftError, layer_major_step  # noqa: E402
from experts4bit_qlora.engines.offload import _ExpertOffload  # noqa: E402


@pytest.fixture(autouse=True)
def _the_synchronous_staging_path(monkeypatch):
    """These tests count the synchronous path's stagings: backward prefetch and the backward index cache, on by default
    in layer_major_step since lanes BIX (#2303) and BXS (#2307), are set off here (tests/test_backward_prefetch.py and
    tests/test_backward_index_cache.py cover them)."""
    monkeypatch.setenv("E4B_BACKWARD_PREFETCH", "0")
    monkeypatch.setenv("E4B_BACKWARD_INDEX_CACHE", "0")

VOCAB, M = 97, 3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WIDTHS = (9, 14, 6)                   # unequal micro-batches, the second row of each right-padded
WEIGHTS = [1.0 / M] * M
KINDS = ["reentrant", "nonreentrant", "nockpt"]


@pytest.fixture(autouse=True)
def _reset():
    _ExpertOffload._resident = None
    lm.XMB_STATS.update(guard=None, dispatches=0, micro_batches=0)
    yield
    _ExpertOffload._resident = None


def _config(layers=3):
    return tr.Qwen3MoeConfig(hidden_size=64, intermediate_size=128, moe_intermediate_size=32, num_experts=8,
                             num_experts_per_tok=2, num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                             head_dim=16, vocab_size=VOCAB, max_position_embeddings=64, decoder_sparse_step=1,
                             norm_topk_prob=True)


def _train_mode(m, kind):
    if kind != "nockpt":
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": kind == "reentrant"})
        if kind == "reentrant":
            m.enable_input_require_grads()
    m.config.use_cache = False
    m.train()
    return m


class RowBlock(torch.nn.Module):
    """A stand-in MoE block whose every output row depends only on that row: elementwise ops, no reduction across rows or
    within a row. Its two rank-3 parameters with one leading dimension make it an expert stack to the structural match
    (``moe_keep._holds_experts``), as a real block is. Records the row count of every call."""

    def __init__(self, hidden, log):
        super().__init__()
        self.gate_up_proj = torch.nn.Parameter(torch.randn(4, 1, hidden) * 0.5)
        self.down_proj = torch.nn.Parameter(torch.randn(4, 1, hidden) * 0.5)
        self.log = log

    def forward(self, x):
        b, s, h = x.shape
        self.log.append(b * s)
        flat = x.view(-1, h)
        y = torch.tanh(flat * self.gate_up_proj[0, 0]) * self.down_proj[1, 0] + flat * self.down_proj[2, 0]
        return y.reshape(b, s, h)


def _tiny(kind="reentrant", seed=0, row_block=False, layers=3):
    torch.manual_seed(seed)
    m = tr.Qwen3MoeForCausalLM(_config(layers)).to(torch.float32)
    log = []
    if row_block:
        for layer in m.model.layers:
            layer.mlp = RowBlock(64, log)
    m.to(DEVICE)
    m._row_log = log
    return _train_mode(m, kind)


def _batches(seed=3, widths=WIDTHS, device=DEVICE):
    g = torch.Generator().manual_seed(seed)
    out = []
    for w in widths:
        ids = torch.randint(1, VOCAB, (2, w), generator=g)
        att = torch.ones(2, w, dtype=torch.long)
        att[1, w - 2:] = 0
        out.append({"input_ids": ids.to(device), "labels": ids.masked_fill(att == 0, -100).to(device),
                    "attention_mask": att.to(device)})
    return out


def _stock_losses(model, batches):
    with torch.enable_grad():
        return [model(**b, use_cache=False).loss.detach() for b in batches]


def _stock_step(model, batches, weights=WEIGHTS):
    losses = []
    for b, w in zip(batches, weights):
        out = model(**b)
        (out.loss * w).backward()
        losses.append(out.loss.detach())
    return losses


def _grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


# ------------------------------------------------------------------------------------------------ moe_group = 1 --

@pytest.mark.parametrize("kind", KINDS)
def test_group_one_is_the_existing_path_byte_for_byte(monkeypatch, kind):
    """``moe_group=1`` never enters the split, and is the call without the argument: losses bit for bit, and gradients bit
    for bit on CPU (on CUDA two backwards of one graph may differ in atomics' order, so there they are compared to
    rounding)."""
    def no_split(*a, **k):
        raise AssertionError("moe_group=1 entered the split")

    monkeypatch.setattr(lm, "_xmb_unit", no_split)
    monkeypatch.setattr(lm, "_moe_child", no_split)
    a, b = _tiny(kind), _tiny(kind)
    la = layer_major_step(a, _batches(), WEIGHTS, handles=[])
    lb = layer_major_step(b, _batches(), WEIGHTS, handles=[], moe_group=1)
    assert all(torch.equal(x, y) for x, y in zip(la, lb))
    ga, gb = _grads(a), _grads(b)
    assert ga.keys() == gb.keys() and len(ga) > 0
    for n in ga:
        if DEVICE == "cpu":
            assert torch.equal(ga[n], gb[n]), n
        else:
            torch.testing.assert_close(ga[n], gb[n], rtol=1e-5, atol=1e-7, msg=n)
    assert lm.XMB_STATS["dispatches"] == 0 and lm.XMB_STATS["guard"] is None


# -------------------------------------------------------------------------------------- the split's exactness --

@pytest.mark.parametrize("kind", KINDS)
def test_split_one_per_group_is_the_stock_forward(kind):
    """The guard's check, run directly: every micro-batch alone through the deferred block is ``torch.equal`` to the stock
    forward, on the real Qwen3-MoE block. And a ``g > 1`` step passes that guard and records the grouped losses."""
    model = _tiny(kind)
    batches = _batches()
    stock = _stock_losses(model, batches)
    with torch.enable_grad():
        split = lm._forward(model, model.model, model.model.config, batches, [], 1, True)
    assert all(torch.equal(s.detach(), t) for s, t in zip(split, stock))
    assert lm.XMB_STATS["micro_batches"] == M * 3 and lm.XMB_STATS["dispatches"] == M * 3   # one dispatch each, no recompute
    model.zero_grad(set_to_none=True)
    layer_major_step(model, batches, WEIGHTS, handles=[], moe_group=2)
    guard = lm.XMB_STATS["guard"]
    assert guard["moe_group"] == 2 and guard["stock"] == [float(x) for x in stock]
    assert model in lm._XMB_VERIFIED and model in lm._VERIFIED


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("g", [2, 3])
def test_row_independent_block_is_exact_and_grads_are_the_same_sum(kind, g):
    """With a block whose rows cannot see the call's row count, grouping changes no forward bit: each loss is
    ``torch.equal`` to the stock forward's, the guard records it as equal, and the gradients are the stock loop's sum (fp32,
    so summation order only). ``g = 2`` over three micro-batches leaves a last group of one."""
    model = _tiny(kind, row_block=True)
    ref_losses = _stock_step(model, _batches(), WEIGHTS)
    ref = _grads(model)
    model.zero_grad(set_to_none=True)
    losses = layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=g)
    assert all(torch.equal(x, y) for x, y in zip(losses, ref_losses))
    assert lm.XMB_STATS["guard"]["equal"] is True and lm.XMB_STATS["guard"]["max_abs_diff"] == 0.0
    got = _grads(model)
    assert got.keys() == ref.keys() and any("gate_up_proj" in n for n in got)
    for n in ref:
        torch.testing.assert_close(got[n], ref[n], rtol=1e-5, atol=1e-7, msg=n)
    assert len(model.model.layers) == 3 and all(isinstance(layer.mlp, RowBlock) for layer in model.model.layers)
    assert all("gradient_checkpointing" not in layer.__dict__ or layer.gradient_checkpointing == (kind != "nockpt")
               for layer in model.model.layers)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("g", [2, 3])
def test_the_block_runs_once_per_group_on_the_concatenated_rows(kind, g):
    """After the first call (which also runs the guard), a step dispatches each layer's block once per group in forward,
    and once more per group in the checkpoint recompute; each call carries the group's rows in micro-batch order."""
    model = _tiny(kind, row_block=True)
    layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=g)
    model._row_log.clear()
    lm.XMB_STATS.update(dispatches=0, micro_batches=0)
    layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=g)
    rows = [2 * w for w in WIDTHS]
    groups = [sum(rows[j:j + g]) for j in range(0, M, g)]
    passes = 1 if kind == "nockpt" else 2
    assert lm.XMB_STATS["dispatches"] == 3 * len(groups) * passes
    assert lm.XMB_STATS["micro_batches"] == 3 * M * passes
    assert sorted(model._row_log) == sorted(groups * 3 * passes)
    assert model._row_log[: len(groups)] == groups          # layer 0's forward, in group order


@pytest.mark.parametrize("kind", ["reentrant", "nonreentrant"])
def test_the_checkpoint_unit_is_the_group(monkeypatch, kind):
    """Each layer's checkpoint function is called once per GROUP (not per micro-batch) with the group's hidden states, and
    the layer does not also checkpoint itself inside the unit."""
    model = _tiny(kind, row_block=True)
    layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)
    seen = []
    for i, layer in enumerate(model.model.layers):
        real = layer._gradient_checkpointing_func

        def spy(fn, *hs, _real=real, _i=i, **kw):
            seen.append((_i, len(hs)))
            return _real(fn, *hs, **kw)
        layer._gradient_checkpointing_func = spy
    layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)
    assert seen == [(i, n) for i in range(3) for n in (2, 1)]


@pytest.mark.parametrize("g", [2, 3])
def test_real_block_grouped_stays_close_to_stock(g):
    """The real Qwen3-MoE block, grouped: its losses are the model's own to rounding (the router's linear runs at the
    group's row count, so no bytes are promised), and its gradients close to the stock loop's."""
    model = _tiny("reentrant")
    ref_losses = _stock_step(model, _batches(), WEIGHTS)
    ref = _grads(model)
    model.zero_grad(set_to_none=True)
    losses = layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=g)
    for x, y in zip(losses, ref_losses):
        torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)
    got = _grads(model)
    assert got.keys() == ref.keys()
    for n in ref:
        torch.testing.assert_close(got[n], ref[n], rtol=1e-4, atol=1e-6, msg=n)


# --------------------------------------------------------------------------------------------- guard and refusals --

def test_guard_refuses_a_layer_that_is_not_residual_plus_block(monkeypatch):
    """If the decoder layer does more with the block's output than add it to the residual (here it halves it), the split
    alone no longer reproduces the stock forward: the first ``g > 1`` step refuses before its backward."""
    model = _tiny()
    cls = type(model.model.layers[0])
    orig = cls.forward

    def halved(self, hidden_states, *a, **kw):
        real_mlp = self.mlp

        class Half(torch.nn.Module):
            def forward(self, x):
                return real_mlp(x) * 0.5
        self._modules["mlp"] = Half()
        try:
            return orig(self, hidden_states, *a, **kw)
        finally:
            self._modules["mlp"] = real_mlp

    monkeypatch.setattr(cls, "forward", halved)
    with pytest.raises(LayerMajorDriftError, match="the split"):
        layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)
    assert all(p.grad is None for p in model.parameters())
    assert model not in lm._XMB_VERIFIED


def test_a_block_called_twice_is_refused(monkeypatch):
    model = _tiny()
    cls = type(model.model.layers[0])
    orig = cls.forward

    def twice(self, hidden_states, *a, **kw):
        self.mlp(self.post_attention_layernorm(hidden_states))
        return orig(self, hidden_states, *a, **kw)

    monkeypatch.setattr(cls, "forward", twice)
    with pytest.raises(LayerMajorDriftError, match=r"called its MoE block 2 time\(s\) for 1 micro-batch"):
        layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)
    assert all(p.grad is None for p in model.parameters())


def test_the_layer_is_restored_after_a_failure(monkeypatch):
    """A failure inside the deferred pass puts the real block and the layer's checkpoint flag back."""
    model = _tiny()
    layer = model.model.layers[0]
    block = layer.mlp
    real = layer.self_attn.forward

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(layer.self_attn, "forward", boom)
    with pytest.raises(RuntimeError, match="boom"):
        layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)
    assert layer.mlp is block and layer.gradient_checkpointing is True
    assert all(p.grad is None for p in model.parameters())
    monkeypatch.setattr(layer.self_attn, "forward", real)
    layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)      # the restored layer runs, and verifies
    assert model in lm._XMB_VERIFIED


def test_refusals():
    model = _tiny()
    for bad in (0, 4, -1):
        with pytest.raises(ValueError, match="moe_group"):
            layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=bad)
    for bad in (True, 2.0, "2"):
        with pytest.raises(TypeError, match="moe_group"):
            layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=bad)
    model.model.layers[1]._dense_offload = object()
    with pytest.raises(NotImplementedError, match="dense offload"):
        layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)
    del model.model.layers[1]._dense_offload
    assert all(p.grad is None for p in model.parameters())


def test_a_g1_verified_model_still_checks_the_split(monkeypatch):
    """The split has its own guard: a model verified at ``g = 1`` whose decoder layer then stops being
    ``residual + block(...)`` is refused on its first ``g > 1`` step, not waved through by the ``g = 1`` verification."""
    model = _tiny()
    layer_major_step(model, _batches(), WEIGHTS, handles=[])
    assert model in lm._VERIFIED and model not in lm._XMB_VERIFIED
    model.zero_grad(set_to_none=True)
    cls = type(model.model.layers[0])
    orig = cls.forward

    def halved(self, hidden_states, *a, **kw):
        real_mlp = self.mlp

        class Half(torch.nn.Module):
            def forward(self, x):
                return real_mlp(x) * 0.5
        self._modules["mlp"] = Half()
        try:
            return orig(self, hidden_states, *a, **kw)
        finally:
            self._modules["mlp"] = real_mlp

    monkeypatch.setattr(cls, "forward", halved)
    with pytest.raises(LayerMajorDriftError, match="the split"):
        layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)
    assert all(p.grad is None for p in model.parameters())


def test_the_guard_runs_the_split_one_micro_batch_at_a_time(monkeypatch):
    """The split's check holds one micro-batch's graph at a time, before the step's own forward (its memory is one
    micro-batch, not M), and runs only on the first ``g > 1`` step: M stock forwards, one repeat and M one-micro-batch split
    forwards."""
    model = _tiny()
    sizes = []
    real = lm._forward

    def spy(model_, inner, cfg, batches, handles, group, split):
        sizes.append((len(batches), group, split))
        return real(model_, inner, cfg, batches, handles, group, split)

    monkeypatch.setattr(lm, "_forward", spy)
    calls = {"n": 0}
    model.register_forward_pre_hook(lambda m, a: calls.__setitem__("n", calls["n"] + 1))
    layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)
    assert sizes == [(1, 1, True)] * M + [(M, 2, True)]
    assert calls["n"] == (M + 1) + M + M            # the stock guard, the split's head calls, the step's head calls
    sizes.clear()
    layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)
    assert sizes == [(M, 2, True)]


def test_a_far_grouped_loss_warns(monkeypatch):
    """A block whose rows see each other (a mean over the call's rows) groups to other numbers: the first step records it
    and warns past ``XMB_WARN_REL``; nothing is refused, since the split alone is exact."""
    model = _tiny(row_block=True)
    for layer in model.model.layers:
        blk = layer.mlp
        real = blk.forward

        def mixing(x, _real=real):
            return _real(x) + 50.0 * x.mean(dim=(0, 1), keepdim=True)
        blk.forward = mixing
    with pytest.warns(RuntimeWarning, match="moe_group=3"):
        layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=3)
    guard = lm.XMB_STATS["guard"]
    assert guard["equal"] is False and guard["max_rel_diff"] > lm.XMB_WARN_REL


def test_the_stand_in_returns_negative_zeros_so_the_residual_keeps_its_bits():
    """``x + stand_in(x)`` is ``x`` bit for bit, signed zeros and infinities included (``torch.equal`` cannot see a zero's
    sign, so the bits are compared)."""
    special = [0.0, -0.0, 1.0, -1.0, float("inf"), float("-inf"), 1e-30, -1e-30, 3.0e38]
    for dtype, view in ((torch.float32, torch.int32), (torch.bfloat16, torch.int16), (torch.float16, torch.int16)):
        x = torch.cat([torch.tensor(special, dtype=torch.float32).to(dtype), torch.randn(64).to(dtype)])
        stub = lm._DeferredBlock()
        out = stub(x)
        assert torch.equal(out.view(view), torch.full_like(x, -0.0).view(view)) and stub.inputs == [x]
        assert torch.equal((x + out).view(view), x.view(view)), dtype


def test_hooks_on_a_layer_or_its_block_are_refused():
    model = _tiny()
    h = model.model.layers[1].register_forward_hook(lambda m, a, o: None)
    with pytest.raises(NotImplementedError, match=r"forward hooks on decoder layer\(s\) \[1\]"):
        layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)
    h.remove()
    h = model.model.layers[2].mlp.register_forward_pre_hook(lambda m, a: None)
    with pytest.raises(NotImplementedError, match=r"\[2\] or their MoE block"):
        layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)
    h.remove()
    model.model.layers[0].mlp.gate.register_forward_pre_hook(lambda m, a: None)     # inside the block: it runs whole
    layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)
    assert model in lm._XMB_VERIFIED


def test_two_expert_blocks_in_a_layer_and_none_at_all_are_refused():
    model = _tiny(row_block=True)
    model.model.layers[1].extra = RowBlock(64, [])
    with pytest.raises(NotImplementedError, match="found 2 expert blocks"):
        layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)
    del model.model.layers[1].extra
    for layer in model.model.layers:
        layer.mlp = torch.nn.Identity()
    with pytest.raises(NotImplementedError, match="no decoder layer holds an expert block"):
        layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)


@pytest.mark.parametrize("kind", ["reentrant", "nonreentrant"])
def test_dense_layers_run_per_micro_batch_beside_grouped_ones(kind):
    """A Qwen3-MoE with a dense layer (``mlp_only_layers``): that layer runs per micro-batch, the others grouped, and the
    split guard passes; gradients stay the stock loop's."""
    torch.manual_seed(0)
    cfg = _config()
    cfg.mlp_only_layers = [1]
    model = _train_mode(tr.Qwen3MoeForCausalLM(cfg).to(torch.float32).to(DEVICE), kind)
    assert lm._moe_child(model.model.layers[1]) is None and lm._moe_child(model.model.layers[0]) == "mlp"
    ref_losses = _stock_step(model, _batches(), WEIGHTS)
    ref = _grads(model)
    model.zero_grad(set_to_none=True)
    lm.XMB_STATS.update(dispatches=0, micro_batches=0)
    losses = layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)
    for x, y in zip(losses, ref_losses):
        torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)
    got = _grads(model)
    for n in ref:
        torch.testing.assert_close(got[n], ref[n], rtol=1e-4, atol=1e-6, msg=n)
    # forward: 2 MoE layers x 2 groups; the guard's split: 2 x 3 micro-batches; the recompute: 2 x 2
    assert lm.XMB_STATS["dispatches"] == 4 + 6 + 4


def test_no_checkpoint_without_a_backward(monkeypatch):
    """The group is checkpointed only where transformers' own layer would be: training mode with gradients on."""
    model = _tiny("reentrant")
    seen = []
    for layer in model.model.layers:
        real = layer._gradient_checkpointing_func
        layer._gradient_checkpointing_func = lambda fn, *hs, _r=real, **kw: (seen.append(len(hs)), _r(fn, *hs, **kw))[1]
    inner = model.model
    with torch.no_grad():
        lm._forward(model, inner, inner.config, _batches(), [], 2, True)
    assert seen == []
    model.eval()
    with torch.enable_grad():
        lm._forward(model, inner, inner.config, _batches(), [], 2, True)
    assert seen == []
    model.train()
    with torch.enable_grad():
        lm._forward(model, inner, inner.config, _batches(), [], 2, True)
    assert seen == [2, 1] * 3


def test_unsupported_class_is_refused(monkeypatch):
    model = _tiny()
    monkeypatch.setattr(lm, "XMB_SUPPORTED", ("MixtralForCausalLM",))
    with pytest.raises(NotImplementedError, match="moe_group > 1 does not support Qwen3MoeForCausalLM"):
        layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)
    assert "Gemma4ForCausalLM" in lm.SUPPORTED and "Gemma4ForCausalLM" not in lm.XMB_SUPPORTED


def _olmoe():
    return tr.OlmoeForCausalLM(tr.OlmoeConfig(
        hidden_size=64, intermediate_size=32, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4,
        num_experts=8, num_experts_per_tok=2, vocab_size=VOCAB, max_position_embeddings=64))


def _mixtral():
    return tr.MixtralForCausalLM(tr.MixtralConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
        num_local_experts=8, num_experts_per_tok=2, vocab_size=VOCAB, max_position_embeddings=64))


@pytest.mark.parametrize("family", ["olmoe", "mixtral"])
def test_other_families_split_is_the_stock_forward(family):
    """OLMoE's and Mixtral's layers have the same shape; their split alone is ``torch.equal`` to the stock forward too, and
    a grouped step passes the guard with gradients close to the stock loop's."""
    torch.manual_seed(0)
    model = _train_mode({"olmoe": _olmoe, "mixtral": _mixtral}[family]().to(torch.float32).to(DEVICE), "reentrant")
    batches = _batches()
    stock = _stock_losses(model, batches)
    with torch.enable_grad():
        split = lm._forward(model, model.model, model.model.config, batches, [], 1, True)
    assert all(torch.equal(s.detach(), t) for s, t in zip(split, stock))
    ref_losses = _stock_step(model, _batches(), WEIGHTS)
    ref = _grads(model)
    model.zero_grad(set_to_none=True)
    losses = layer_major_step(model, _batches(), WEIGHTS, handles=[], moe_group=2)
    assert model in lm._XMB_VERIFIED
    for x, y in zip(losses, ref_losses):
        torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)
    got = _grads(model)
    for n in ref:
        torch.testing.assert_close(got[n], ref[n], rtol=1e-4, atol=1e-6, msg=n)


# ---------------------------------------------------------------------------- the real path: NF4 experts, offloaded --

E, TOP_K, N_LAYERS = 8, 2, 3


def _qwen3_moe_checkpoint(d):
    from safetensors.torch import save_file

    torch.manual_seed(0)
    model = tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        hidden_size=128, intermediate_size=256, moe_intermediate_size=128, num_hidden_layers=N_LAYERS,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, num_experts=E, num_experts_per_tok=TOP_K,
        vocab_size=VOCAB, decoder_sparse_step=1, mlp_only_layers=[], max_position_embeddings=64))
    new = {}
    for k, v in model.state_dict().items():
        if k.endswith("experts.gate_up_proj"):
            base = k[: -len("gate_up_proj")]
            for e in range(v.shape[0]):
                g, u = v[e].chunk(2, dim=0)
                new[f"{base}{e}.gate_proj.weight"] = g
                new[f"{base}{e}.up_proj.weight"] = u
        elif k.endswith("experts.down_proj"):
            base = k[: -len("down_proj")]
            for e in range(v.shape[0]):
                new[f"{base}{e}.down_proj.weight"] = v[e]
        else:
            new[k] = v
    new = {k: v.to(torch.bfloat16).contiguous().clone() for k, v in new.items()}
    save_file(new, os.path.join(d, "model.safetensors"))
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {k: "model.safetensors" for k in new}}, f)
    model.config.save_pretrained(d)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    d = tmp_path_factory.mktemp("qwen3moe_xmb")
    _qwen3_moe_checkpoint(str(d))
    return str(d)


def _load(path, kind):
    from quant_guard import load_or_skip

    torch.manual_seed(0)
    model, _ = load_or_skip(path, DEVICE, torch.float32, r=4, alpha=8, offload=True, pin=False, quant_type="nf4")
    for n, p in model.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.02)
    return _train_mode(model, kind)


@pytest.fixture
def copies(monkeypatch):
    """Every host->device staging, with the single resident slot asserted at each one."""
    log = []
    real = _ExpertOffload._copy_home_to_device

    def counted(self, policy="sync"):
        resident = _ExpertOffload._resident
        assert resident is None or resident is self or not resident.staged, "two layers staged at once"
        log.append(self)
        return real(self, policy)

    monkeypatch.setattr(_ExpertOffload, "_copy_home_to_device", counted)
    return log


@pytest.mark.parametrize("kind", ["reentrant", "nonreentrant"])
@pytest.mark.parametrize("g", [1, 2, 3])
def test_offloaded_group_stages_what_group_one_stages(ckpt, copies, kind, g):
    """Under expert offload a ``g > 1`` step stages 2n layers from cold and 2n - 1 in steady state, as ``g = 1`` does,
    holds nothing after the step, leaves layer 0 resident (the last recompute), and its losses stay close to the stock
    forward's; the first step's split guard passes on the NF4 module."""
    from experts4bit_qlora.engines.offload import offload_handles

    model = _load(ckpt, kind)
    handles = offload_handles(model)
    assert len(handles) == N_LAYERS
    n = N_LAYERS
    stock = _stock_losses(model, _batches())
    layer_major_step(model, _batches(), WEIGHTS, moe_group=g)               # the first call: the guards run here
    assert (lm.XMB_STATS["guard"] is None) if g == 1 else (lm.XMB_STATS["guard"]["moe_group"] == g)
    assert (model in lm._XMB_VERIFIED) == (g > 1)
    for h in handles:
        h.evict()
    copies.clear()
    model.zero_grad(set_to_none=True)
    losses = layer_major_step(model, _batches(), WEIGHTS, moe_group=g)
    assert len(copies) == 2 * n
    assert not any(h._held for h in handles) and _ExpertOffload._resident is handles[0]
    # g = 1 is the stock path. At g > 1 the grouped dispatch is the model's own to rounding, not the stock forward's
    # bytes (layer_major's docstring, "Numerics"), so it is held to the module's gross check: on CUDA (an RTX A2000,
    # xmb-dry-2) g = 3 read 2.7e-5 relative, past a 1e-5 bound that the CPU happens to meet.
    rtol = 1e-5 if g == 1 else lm.XMB_WARN_REL
    for got, want in zip(losses, stock):
        torch.testing.assert_close(got, want, rtol=rtol, atol=1e-6)
    assert any(p.grad is not None for n_, p in model.named_parameters() if "lora_A" in n_)
    copies.clear()
    layer_major_step(model, _batches(), WEIGHTS, moe_group=g)
    assert len(copies) == 2 * n - 1
