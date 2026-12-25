# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The training loss as one autograd node (the default; ``E4B_ONE_NODE_LOSS=0``: off) against Hugging Face's own loss, byte for byte: zeros' signs
and nan too.

On a CPU. Whether a card's kernels give a position the same bytes in a block as in the whole tensor is read on a card, not here (the cases run
on one too, where there is one)."""
import warnings
import weakref

import pytest
import torch
from test_chunked_lm_loss import DEVICES, FAMILIES, V, _batch, _model, _step
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from experts4bit_qlora.engines import chunked_lm_loss as C
from experts4bit_qlora.engines import one_node_loss as O

pytest.importorskip("transformers")
from transformers.loss.loss_utils import ForCausalLMLoss  # noqa: E402


def _raw(t):
    return t.detach().cpu().contiguous().view(-1).view(torch.uint8)


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_raw(a), _raw(b))


def _run(loss_of, logits, labels, scale=0.25, **kw):
    z = logits.clone().requires_grad_()
    loss = loss_of(z, labels, logits.shape[-1], **kw)
    (loss * scale).backward()
    return loss.detach(), z.grad


def _logits(rows, seq, vocab=V, dtype=torch.bfloat16, dev="cpu", seed=0):
    g = torch.Generator().manual_seed(seed + rows * seq)
    return (torch.randn(rows, seq, vocab, generator=g) * 6).to(dtype).to(dev), torch.randint(0, vocab, (rows, seq), generator=g).to(dev)


# ------------------------------------------------------------------------------------------------------------------- the bytes --

@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("rows,seq", [(1, 1), (1, 7), (2, 64), (1, O.ROWS), (1, O.ROWS + 1), (3, O.ROWS), (2, 755)])
def test_loss_and_gradient_have_the_stock_bytes(dev, dtype, rows, seq):
    logits, labels = _logits(rows, seq, dtype=dtype, dev=dev)
    some, last = labels.clone(), labels.clone()
    some[:, ::3], last[:, :-1] = -100, -100
    for y in (labels, some, last, torch.full_like(labels, -100)):          # the last two: one position, and none, that counts
        for kw in ({}, {"num_items_in_batch": 37}, {"num_items_in_batch": torch.tensor(37)}):
            want, got = _run(ForCausalLMLoss, logits, y, **kw), _run(O.one_node_causal_lm_loss, logits, y, **kw)
            assert all(map(_same, want, got)), (rows, seq, dtype, kw)
    assert torch.isnan(_run(O.one_node_causal_lm_loss, logits, torch.full_like(labels, -100))[0])       # as the stock mean over nothing


def test_a_large_vocabulary_and_more_than_one_thread():
    logits, labels = _logits(1, 300, vocab=151936)
    labels[:, 250:] = -100
    before = torch.get_num_threads()
    try:
        for threads in (1, 2):
            torch.set_num_threads(threads)
            assert all(map(_same, _run(ForCausalLMLoss, logits, labels), _run(O.one_node_causal_lm_loss, logits, labels)))
    finally:
        torch.set_num_threads(before)


@pytest.mark.parametrize("ignore", [-100, 0, 5, -1, V + 3])
def test_any_label_can_be_the_ignored_one(ignore):
    logits, labels = _logits(2, 90)
    labels[:, 10:30] = ignore
    kw = {"ignore_index": ignore}
    want, got = _run(ForCausalLMLoss, logits, labels, **kw), _run(O.one_node_causal_lm_loss, logits, labels, **kw)
    assert all(map(_same, want, got)) and want[0].isfinite() and want[1].any()


def test_labels_already_shifted_and_unknown_arguments():
    logits, labels = _logits(2, 40)
    kw = {"shift_labels": torch.roll(labels, 3, 1), "something_new": 1}
    want = _run(ForCausalLMLoss, logits, labels, **kw)
    assert all(map(_same, want, _run(O.one_node_causal_lm_loss, logits, labels, **kw)))
    assert not _same(want[0], _run(O.one_node_causal_lm_loss, logits, labels)[0])                       # they were used


@pytest.mark.parametrize("wrong", [-1, V])
def test_a_label_outside_the_vocabulary_raises_as_it_does_today(wrong):
    logits, labels = _logits(1, 20)
    labels[0, 7] = wrong
    for loss_of in (ForCausalLMLoss, O.one_node_causal_lm_loss):
        with pytest.raises((IndexError, RuntimeError), match="out of bounds"):
            loss_of(logits.clone().requires_grad_(), labels, V)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("family", FAMILIES)
def test_every_model_of_the_table_gets_its_stock_loss_and_gradients(family, dtype):
    m = _model(family, dtype=dtype)
    kw = {} if family in ("lfm2_moe", "nemotron_h", "qwen3") else {"output_router_logits": True}
    ids, labels, att = _batch("cpu")
    want, grads = _step(m, ids, labels, att, **kw)
    calls = O.ONE_NODE_LOSS_STATS["calls"]
    assert O.enable_one_node_loss(m) == 1
    got, new = _step(m, ids, labels, att, **kw)
    assert O.ONE_NODE_LOSS_STATS["calls"] == calls + 1
    assert _same(want.loss, got.loss) and _same(want.logits, got.logits) and grads.keys() == new.keys()
    assert not [n for n in grads if not _same(grads[n], new[n])]


# ------------------------------------------------------------------------------------------------------------------ the memory --

class _Alive(TorchDispatchMode):
    """The most bytes alive at once, of the storages made inside."""

    def __init__(self):
        super().__init__()
        self.now = self.most = 0
        self.seen = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.untyped_storage()._cdata not in self.seen:
                s = t.untyped_storage()
                self.seen[s._cdata] = s.nbytes()
                self.now += s.nbytes()
                self.most = max(self.most, self.now)
                weakref.finalize(s, self._gone, s._cdata)
        return out

    def _gone(self, key):
        self.now -= self.seen.pop(key, 0)


@pytest.mark.parametrize("rows,seq", [(1, 758), (2, 755)])
def test_the_bytes_a_logit(rows, seq):
    vocab, most = 4000, {}
    hidden, head = torch.randn(rows, seq, 8).to(torch.bfloat16), torch.randn(vocab, 8).to(torch.bfloat16)
    labels = torch.randint(0, vocab, (rows, seq))
    for loss_of in (ForCausalLMLoss, O.one_node_causal_lm_loss):
        h = hidden.clone().requires_grad_()
        with _Alive() as alive:
            logits = torch.nn.functional.linear(h, head)
            loss = loss_of(logits, labels, vocab)
            del logits
            loss.backward()
        most[loss_of] = alive.most / (rows * seq * vocab)
    assert 12 <= most[ForCausalLMLoss] < 12.3
    assert most[O.one_node_causal_lm_loss] < 4.2 + 14 * O.ROWS / (rows * seq)


# ------------------------------------------------------------------------------------------------------- where it runs, and not --

def test_without_a_gradient_the_stock_function_runs(monkeypatch):
    logits, labels = _logits(1, 30)
    seen = []
    monkeypatch.setattr("transformers.loss.loss_utils.ForCausalLMLoss", lambda *a, **k: seen.append(1) or ForCausalLMLoss(*a, **k))
    with torch.no_grad():
        got = O.one_node_causal_lm_loss(logits.clone().requires_grad_(), labels, V)
    assert _same(got, ForCausalLMLoss(logits, labels, V)) and _same(O.one_node_causal_lm_loss(logits, labels, V), got) and len(seen) == 2
    O.one_node_causal_lm_loss(logits.clone().requires_grad_(), labels, V)
    assert len(seen) == 2


def test_a_second_gradient_is_refused_and_a_second_backward_is_not():
    logits, labels = _logits(1, 200)
    z = logits.clone().requires_grad_()
    loss = O.one_node_causal_lm_loss(z, labels, V)
    with pytest.raises(RuntimeError, match=r"one-node loss.*disable_fast_train\(model\).*E4B_ONE_NODE_LOSS=0.*disable_one_node_loss\(model\)"):
        torch.autograd.grad(loss, z, create_graph=True)
    first, = torch.autograd.grad(loss, z, retain_graph=True)
    assert _same(first, torch.autograd.grad(loss, z)[0])


def test_logits_changed_before_the_backward_are_an_error_not_a_wrong_gradient():
    logits, labels = _logits(1, 30)
    z = logits.clone().requires_grad_() * 1
    loss = O.one_node_causal_lm_loss(z, labels, V)
    with torch.no_grad():
        z.mul_(2)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


def test_the_switch(monkeypatch):
    for value, on, unasked in ((None, True, True), ("", True, True), ("0", False, False), ("off", False, False), ("1", True, False),
                               ("on", True, False)):
        monkeypatch.delenv("E4B_ONE_NODE_LOSS", raising=False)
        if value is not None:
            monkeypatch.setenv("E4B_ONE_NODE_LOSS", value)
        assert O.one_node_loss_requested() is on and O.one_node_loss_by_default() is unasked
    monkeypatch.setenv("E4B_ONE_NODE_LOSS", "128")
    with pytest.raises(ValueError, match="0 or 1"):
        O.one_node_loss_requested()


def test_on_and_off_again():
    m = _model("qwen3_moe")
    assert O.enable_one_node_loss(m) == 1 and m.loss_function is O.one_node_causal_lm_loss
    assert O.enable_one_node_loss(m) == 0 and m.loss_function is O.one_node_causal_lm_loss       # already there
    assert O.disable_one_node_loss(m) == 1 and m.loss_function is ForCausalLMLoss and "_loss_function" not in vars(m)
    assert O.disable_one_node_loss(m) == 0
    wrapped = torch.nn.ModuleDict({"base": m})                                                   # as PEFT holds it
    assert O.enable_one_node_loss(wrapped) == 1 and m.loss_function is O.one_node_causal_lm_loss
    assert O.disable_one_node_loss(wrapped) == 1


def test_what_it_refuses():
    m = _model("qwen3_moe")
    m.loss_function = lambda *a, **k: None
    with pytest.warns(RuntimeWarning, match="not ForCausalLMLoss"):
        assert O.enable_one_node_loss(m) == 0
    assert O.disable_one_node_loss(m) == 0 and "_loss_function" in vars(m)                       # another library's loss is left alone
    with pytest.warns(RuntimeWarning, match="Linear is not in"):
        assert O.enable_one_node_loss(torch.nn.Linear(2, 2)) == 0


def test_a_refusal_nobody_asked_for_is_recorded_and_silent():
    m, own = _model("qwen3_moe"), lambda *a, **k: None
    m.loss_function = own
    for target, name in ((m, "Qwen3MoeForCausalLM"), (torch.nn.Linear(2, 2), "Linear")):
        O.ONE_NODE_LOSS_STATS["refused"].pop(name, None)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert O.enable_one_node_loss(target, quiet_refusal=True) == 0
        assert O.ONE_NODE_LOSS_STATS["refused"].pop(name)
    assert m.loss_function is own


def test_a_transformers_without_the_stock_loss_is_a_refusal_not_an_error(monkeypatch):
    m = _model("qwen3_moe")
    monkeypatch.delattr("transformers.loss.loss_utils.ForCausalLMLoss")
    assert "not importable" in O._refusal(m)
    assert O.enable_one_node_loss(m, quiet_refusal=True) == 0
    O.ONE_NODE_LOSS_STATS["refused"].pop("Qwen3MoeForCausalLM")


@pytest.mark.parametrize("chunked_first", [True, False])
def test_the_chunked_loss_by_hand_before_the_node_or_after_it(chunked_first):
    ids, labels, att = _batch("cpu")
    m = _model("qwen3_moe")
    want, grads = _step(m, ids, labels, att)
    gate = labels.numel() * V * 4
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for chunk_now in (chunked_first, not chunked_first):
            assert (C.enable_chunked_lm_loss(m, 64, min_logits_bytes=gate) if chunk_now else O.enable_one_node_loss(m)) == 1
    before = C.CHUNKED_LM_LOSS_STATS["chunked_calls"], O.ONE_NODE_LOSS_STATS["calls"]
    _step(m, ids, labels, att)
    assert (C.CHUNKED_LM_LOSS_STATS["chunked_calls"], O.ONE_NODE_LOSS_STATS["calls"]) == (before[0] + 1, before[1])
    assert C.enable_chunked_lm_loss(m, 64, min_logits_bytes=gate + 1) == 0                       # the trainer's second call: only the gate moves
    got, new = _step(m, ids, labels, att)
    assert (C.CHUNKED_LM_LOSS_STATS["chunked_calls"], O.ONE_NODE_LOSS_STATS["calls"]) == (before[0] + 1, before[1] + 1)
    assert _same(want.loss, got.loss) and not [n for n in grads if not _same(grads[n], new[n])]
    assert C.disable_chunked_lm_loss(m) == 1 and m.loss_function is O.one_node_causal_lm_loss
    assert O.disable_one_node_loss(m) == 1 and m.loss_function is ForCausalLMLoss


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_under_autocast_and_with_deterministic_kernels(dtype):
    logits, labels = _logits(2, 200, dtype=dtype)
    was = torch.are_deterministic_algorithms_enabled()
    try:
        for deterministic in (False, True):
            torch.use_deterministic_algorithms(deterministic)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                want, got = _run(ForCausalLMLoss, logits, labels), _run(O.one_node_causal_lm_loss, logits, labels)
            assert all(map(_same, want, got))
    finally:
        torch.use_deterministic_algorithms(was)


def test_the_chunked_loss_keeps_the_large_forwards(monkeypatch):
    ids, labels, att = _batch("cpu")
    gate = labels.numel() * V * 4
    for min_bytes, chunked in ((gate + 1, 0), (gate, 1)):
        m = _model("qwen3_moe")
        assert C.enable_chunked_lm_loss(m, min_logits_bytes=min_bytes) == 1 and O.enable_one_node_loss(m) == 1
        before = C.CHUNKED_LM_LOSS_STATS["chunked_calls"], O.ONE_NODE_LOSS_STATS["calls"]
        _step(m, ids, labels, att)
        assert (C.CHUNKED_LM_LOSS_STATS["chunked_calls"] - before[0], O.ONE_NODE_LOSS_STATS["calls"] - before[1]) == (chunked, 1 - chunked)


def _patchable(monkeypatch):
    """A tiny model that ``enable_fast_train`` patches: its count must be > 0 to apply the switches."""
    pytest.importorskip("nf4_qlora", reason="enable_fast_train returns 0 before its loop without the kernel")
    pytest.importorskip("bitsandbytes")
    from quant_guard import require_quantize
    require_quantize("cpu")
    from experts4bit_qlora import Experts4bit, ExpertsLoRA

    for k in ("E4B_FUSED_ROPE", "E4B_FUSED_RMSNORM", "E4B_MOE_KEEP_LAYERS"):
        monkeypatch.setenv(k, "0")
    m = _model("qwen3_moe")
    g = torch.Generator().manual_seed(3)
    base = Experts4bit.from_float(torch.randn(2, 128, 64, generator=g) * 0.1, torch.randn(2, 64, 64, generator=g) * 0.1, has_gate=True,
                                  quant_type="nf4", compute_dtype=torch.float32)
    m.model.e4b_probe_stack = ExpertsLoRA(base, r=4, alpha=8)
    return m


def _env(monkeypatch, **values):
    for k, v in values.items():
        monkeypatch.delenv(k, raising=False)
        if v is not None:
            monkeypatch.setenv(k, v)


@pytest.mark.parametrize("chunked", [None, "0"])
@pytest.mark.parametrize("value", [None, "1", "0"])
def test_enable_fast_train_puts_it_on_unless_switched_off(monkeypatch, value, chunked):
    m = _patchable(monkeypatch)
    from experts4bit_qlora import disable_fast_train, enable_fast_train

    _env(monkeypatch, E4B_ONE_NODE_LOSS=value, E4B_CHUNKED_LM_LOSS=chunked)
    ids, labels, att = _batch("cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert enable_fast_train(m) >= 1 and enable_fast_train(m) >= 0                           # a second call changes nothing
        assert m.loss_function is (ForCausalLMLoss if value == "0" else O.one_node_causal_lm_loss)
        if chunked is None:
            assert m._e4b_chunked_lm_loss.min_bytes == C.AUTO_MIN_LOGITS_BYTES
        else:                                                                                    # the chunked loss by hand, after all
            assert not hasattr(m, "_e4b_chunked_lm_loss") and C.enable_chunked_lm_loss(m, 64) == 1
    calls = O.ONE_NODE_LOSS_STATS["calls"]
    assert m(input_ids=ids, labels=labels, attention_mask=att).loss.requires_grad
    assert O.ONE_NODE_LOSS_STATS["calls"] == calls + (value != "0" and chunked is None)
    disable_fast_train(m)
    assert m.loss_function is ForCausalLMLoss and not hasattr(m, "_e4b_chunked_lm_loss")


@pytest.mark.parametrize("value", [None, "1"])
def test_enable_fast_train_warns_of_a_refusal_only_where_it_was_asked_for(monkeypatch, value):
    m, own = _patchable(monkeypatch), lambda *a, **k: None
    from experts4bit_qlora import enable_fast_train

    _env(monkeypatch, E4B_ONE_NODE_LOSS=value, E4B_CHUNKED_LM_LOSS=None)
    m.loss_function = own
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert enable_fast_train(m) >= 1
    assert [str(w.message) for w in seen if "one_node_loss" in str(w.message)] == [] if value is None else len(seen) == 1
    assert m.loss_function is own
