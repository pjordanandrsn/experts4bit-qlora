"""Kept layers with hooks on the saved tensors themselves (kept_tensors.DIRECT) against hooks on all that is saved, and against the recompute."""
from __future__ import annotations

import collections
import gc
import weakref

import pytest
import torch

from experts4bit_qlora.arch.topology import describe_moe
from experts4bit_qlora.engines import kept_tensors as kt
from test_keep_layers import LAYERS, NOT_AGAIN, _batch, _cpu, _held_by_a_layer, _limit, _model, _same, _setup, _step, checkpoint  # noqa: F401


@pytest.fixture(autouse=True)
def _copies(monkeypatch):
    """Transformers copies k and v for each query group, as it does with a mask on a card."""
    from transformers.integrations import sdpa_attention
    monkeypatch.setattr(sdpa_attention, "use_gqa_in_sdpa", lambda attention_mask, key, value=None: False)
    monkeypatch.setattr(kt, "_WAYS", {})
    monkeypatch.setattr(kt, "CALLS", {1: 0})


@pytest.fixture
def seen(monkeypatch):
    """Counts the saved tensors that go through a hook in Python, and what is made again."""
    count = collections.Counter()
    pack, make, unpack, everywhere = kt._Made.__call__, kt._make, kt._unpack, torch.autograd.graph.saved_tensors_hooks

    def made(saved):
        count["unpacked"] += 1
        count[getattr(getattr(saved, "make", None), "__name__", "as it is")] += 1
        return make(saved)

    class Everywhere(everywhere):
        def __init__(self, p, u):
            super().__init__(lambda t: (count.update(["packed"]), p(t))[1], u)

    monkeypatch.setattr(kt._Made, "__call__", lambda self, t: (count.update(["packed"]), pack(self, t))[1])
    monkeypatch.setattr(kt, "_make", made)
    monkeypatch.setattr(kt, "_unpack", lambda s: (count.update(["unpacked"]), unpack(s))[1])
    monkeypatch.setattr(torch.autograd.graph, "saved_tensors_hooks", Everywhere)
    return count


@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
@pytest.mark.parametrize("attention", ["nf4-fused", "bf16"])
@pytest.mark.parametrize("padded", [True, False], ids=["mask", "no mask"])
def test_the_same_bytes_either_way_and_in_turn(checkpoint, monkeypatch, attention, dtype, padded):  # noqa: F811
    batches = [_batch(padded=padded), _batch(1, 40, padded=padded)]
    want = _step(_model(checkpoint, monkeypatch, attention=attention, adapter_dtype=dtype), *batches)
    model = _model(checkpoint, monkeypatch, attention=attention, adapter_dtype=dtype, gb=50.0)
    for on in (False, True, True, False, True):
        monkeypatch.setattr(kt, "DIRECT", on)
        got = _step(model, *batches)
        assert got[2] == [[NOT_AGAIN] * LAYERS] * 2
        _same(got, want)
    assert kt.CALLS == {1: 3 * 2 * LAYERS}


def test_some_layers_kept_and_the_switch_turned_between_forward_and_backward(checkpoint, monkeypatch):  # noqa: F811
    batch = _batch()
    want = _step(_model(checkpoint, monkeypatch), batch)
    model = _model(checkpoint, monkeypatch, gb=_limit(describe_moe(checkpoint), _setup(), 48, 1, 24))
    for on in (True, False):
        monkeypatch.setattr(kt, "DIRECT", on)
        model.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        monkeypatch.setattr(kt, "DIRECT", not on)
        loss.backward()
        assert all(torch.equal(p.grad, want[0][n]) for n, p in model.named_parameters() if p.requires_grad)
        assert not kt.KEEPING and not kt.NODES and model._e4b_kept_layers.kept_forward is None
    assert kt.CALLS == {1: 1}


def test_seven_tensors_through_python_and_the_activation_once(checkpoint, monkeypatch, seen):  # noqa: F811
    model, runs = _model(checkpoint, monkeypatch, gb=50.0), []
    for act in {id(m.act_fn): m.act_fn for m in model.modules() if hasattr(m, "act_fn")}.values():
        act.register_forward_pre_hook(lambda *_: runs.append(1))
    for on, saved, activations in ((False, 24, 3), (True, 7, 2), (True, 7, 2), (False, 24, 3)):
        monkeypatch.setattr(kt, "DIRECT", on)
        seen.clear(), runs.clear()
        model(**_batch()).loss.backward()
        assert (seen["packed"], seen["unpacked"], len(runs)) == (saved * LAYERS, saved * LAYERS, activations * LAYERS)
        if on:
            assert {k: v / LAYERS for k, v in seen.items()} == {"packed": 7, "unpacked": 7, "to": 2, "repeat_kv": 2, "index_select": 1,
                                                                "_gated_leaving": 1, "_activation": 1}


@pytest.mark.parametrize("padded", [True, False], ids=["mask", "no mask"])
def test_a_layer_holds_the_same_bytes(checkpoint, monkeypatch, padded):  # noqa: F811
    held = []
    for on in (False, True):
        monkeypatch.setattr(kt, "DIRECT", on)
        held.append(_held_by_a_layer(checkpoint, monkeypatch, _batch(padded=padded)))
    assert held[0] == held[1]


@pytest.mark.parametrize("backward", [True, False])
def test_nothing_outlives_its_micro_batch(checkpoint, monkeypatch, backward):  # noqa: F811
    monkeypatch.setattr(kt, "DIRECT", True)
    model, made = _model(checkpoint, monkeypatch, gb=50.0), []
    keep = lambda *_: made.append(weakref.ref(_[-1]))  # noqa: E731
    for act in {id(m.act_fn): m.act_fn for m in model.modules() if hasattr(m, "act_fn")}.values():
        act.register_forward_hook(keep)
    records = []
    monkeypatch.setattr(kt._Made, "__init__", lambda self: records.append(1), raising=False)
    model(**_batch()).loss.backward()
    gc.collect()
    gc.disable()                                                              # no reference cycle: nothing waits for the collector
    try:
        before = sum(isinstance(o, kt._Made) for o in gc.get_objects())
        made.clear()
        loss = model(**_batch()).loss
        assert sum(isinstance(o, kt._Made) for o in gc.get_objects()) == before + 7 * LAYERS
        if backward:
            loss.backward()
            assert len(made) == 2 * LAYERS and not any(r() is not None for r in made)       # while the loss is still held
        del loss
        assert sum(isinstance(o, kt._Made) for o in gc.get_objects()) == before and not any(r() is not None for r in made)
    finally:
        gc.enable()


def test_two_backwards_and_a_part_of_one(checkpoint, monkeypatch):  # noqa: F811
    want = _step(_model(checkpoint, monkeypatch), _batch())[0]
    monkeypatch.setattr(kt, "DIRECT", True)
    model = _model(checkpoint, monkeypatch, gb=50.0)
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    loss = model(**_batch()).loss
    down = {n: p for n, p in params.items() if n.endswith("down_lora_A")}
    part = torch.autograd.grad(loss, list(down.values()), retain_graph=True)  # the first layers' own activation is never asked for here
    assert all(torch.equal(g, want[n]) for n, g in zip(down, part))
    for _ in range(2):
        got = torch.autograd.grad(loss, list(params.values()), retain_graph=True)
        assert all(torch.equal(g, want[n]) for n, g in zip(params, got))


@pytest.mark.parametrize("wrong", ["name", "way", "attribute", "slot"])
def test_a_way_that_no_longer_leads_there_is_looked_for_again(checkpoint, monkeypatch, seen, wrong):  # noqa: F811
    want = _step(_model(checkpoint, monkeypatch), _batch())
    monkeypatch.setattr(kt, "DIRECT", True)
    model = _model(checkpoint, monkeypatch, gb=50.0)
    _same(_step(model, _batch()), want)
    right = dict(kt._WAYS)
    assert set(right) == {"cast_linear", "keys and values", "gate_up input", "activation", "down input"}

    def spoil(way):
        steps, name, raw, i = way
        if wrong == "name":
            return steps, "AnotherBackward0", raw, i
        if wrong == "way":
            return (*steps, 9), name, raw, i
        if wrong == "slot" and i is not None:
            return steps, name, raw, 99
        return (steps, name, {"_raw_saved_self": "_raw_saved_mat2" if "Mm" in name else "_raw_saved_other", "_raw_saved_key": "_raw_saved_query"}.get(raw, raw), i)
    kt._WAYS.update({k: [spoil(w) for w in v] for k, v in right.items()})
    _same(_step(model, _batch()), want)
    assert kt._WAYS == right
    seen.clear()
    _same(_step(model, _batch()), want)
    assert seen["packed"] == seen["unpacked"] == 7 * LAYERS and not seen["as it is"]


def test_the_cast_with_and_without_a_gradient_for_the_weight():
    x, w = torch.randn(3, 5, 4, dtype=torch.bfloat16, requires_grad=True), torch.randn(2, 4)
    for trained in (True, False, True):
        weight = w.clone().requires_grad_(trained)
        plain = torch.autograd.grad(kt.cast_linear(x, weight).sum(), [x, weight][:1 + trained])
        kt.NODES = kt.KEEPING = True
        try:
            y = kt.cast_linear(x, weight)
        finally:
            kt.NODES = kt.KEEPING = False
        assert all(torch.equal(a, b) for a, b in zip(torch.autograd.grad(y.sum(), [x, weight][:1 + trained]), plain, strict=True))


def _hooked(make, *args):
    x = torch.randn(4, 3, requires_grad=True)
    picked, other = x.index_select(0, torch.tensor([2, 0, 2])), torch.randn(3, 3, requires_grad=True) * 1
    y = picked * other
    kt.on_its_node("here", y, (picked, make, x, *args))
    return x, other, y.sum()


def test_changes_in_place_and_a_wrong_operation_are_noticed():
    rows = torch.tensor([2, 0, 2])
    x, _, z = _hooked(torch.index_select, 0, rows)
    x.detach().add_(1)
    with pytest.raises(RuntimeError, match="changed in place after the forward"):
        z.backward()
    _, other, z = _hooked(torch.index_select, 0, rows)
    other.detach().add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):       # autograd's own check: no hook stands in its way now
        z.backward()
    _, _, z = _hooked(lambda t: t[:1])
    with pytest.raises(RuntimeError, match="came back as"):
        z.backward()


def test_an_optimizer_step_before_the_backward_raises(checkpoint, monkeypatch):  # noqa: F811
    monkeypatch.setattr(kt, "DIRECT", True)
    model = _model(checkpoint, monkeypatch, gb=50.0)
    loss = model(**_batch()).loss
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(1e-3)
    with pytest.raises(RuntimeError, match="in ?place"):
        loss.backward()


def test_under_the_callers_own_hooks_the_other_way_is_taken(checkpoint, monkeypatch, seen):  # noqa: F811
    want = _step(_model(checkpoint, monkeypatch), _batch())[0]
    monkeypatch.setattr(kt, "DIRECT", True)
    model = _model(checkpoint, monkeypatch, gb=50.0)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        seen.clear()
        loss = model(**_batch()).loss
    loss.backward()
    assert all(torch.equal(p.grad, want[n]) for n, p in model.named_parameters() if p.requires_grad) and "_activation" not in seen


@pytest.mark.parametrize("error", [ZeroDivisionError, KeyboardInterrupt])
def test_a_forward_that_stops_halfway_leaves_nothing_on(checkpoint, monkeypatch, error):  # noqa: F811
    want = _step(_model(checkpoint, monkeypatch), _batch())
    monkeypatch.setattr(kt, "DIRECT", True)
    model = _model(checkpoint, monkeypatch, gb=50.0)

    def stop(*_):
        raise error
    hook = model.model.layers[1].mlp.register_forward_pre_hook(stop)
    with pytest.raises(error):
        model(**_batch())
    hook.remove()
    _same(_step(model, _batch()), want)
    assert not kt.KEEPING and not kt.NODES and all(x.gradient_checkpointing for x in model.model.layers)
