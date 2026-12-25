"""Kept layers with hooks on the saved tensors themselves (kept_tensors.on_its_node) against hooks on all that is saved, and against the recompute."""
from __future__ import annotations

import collections
import gc
import weakref

import pytest
import torch

from experts4bit_qlora.arch.topology import describe_moe
from experts4bit_qlora.engines import kept_tensors as kt
from test_keep_layers import LAYERS, NOT_AGAIN, _batch, _cpu, _held_by_a_layer, _limit, _model, _nothing_kept, _same, _setup, _step, checkpoint  # noqa: F401


PLACES = ["cast_linear", "keys and values", "gate_up input", "activation", "down input"]


@pytest.fixture(autouse=True)
def _copies(monkeypatch):
    """Transformers copies k and v for each query group, as it does with a mask on a card."""
    from transformers.integrations import sdpa_attention
    monkeypatch.setattr(sdpa_attention, "use_gqa_in_sdpa", lambda attention_mask, key, value=None: False)
    monkeypatch.setattr(kt, "_WAYS", {})
    monkeypatch.setattr(kt, "FELL_BACK", {})
    monkeypatch.setattr(kt, "_TOO_LARGE", {})
    monkeypatch.setattr(kt, "CALLS", {"direct": 0, "again": 0, "whole": 0})


def _calls(**want):
    return kt.CALLS == {"direct": 0, "again": 0, "whole": 0, **want}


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
    want = _nothing_kept(checkpoint, monkeypatch, *batches, attention=attention, adapter_dtype=dtype)
    model = _model(checkpoint, monkeypatch, attention=attention, adapter_dtype=dtype, gb=50.0)
    for on in (False, True, True, False, True):
        monkeypatch.setattr(kt, "DIRECT", on)
        got = _step(model, *batches)
        assert got[2] == [[NOT_AGAIN] * LAYERS] * 2
        _same(got, want)
    each = 7 if attention == "bf16" else 6                                    # q, k and v on their own, or as one; the output; keys and values; the experts' three
    assert _calls(direct=3 * 2 * LAYERS * each, again=2 * 2 * LAYERS * each) and not kt.FELL_BACK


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
    assert _calls(direct=6, again=6)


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
                                                                "_gated": 1, "_activation": 1}


def test_casts_that_do_nothing_get_no_hook(checkpoint, monkeypatch, seen):  # noqa: F811
    want = _step(_model(checkpoint, monkeypatch, attention_adapter_dtype="bf16"), _batch())
    model = _model(checkpoint, monkeypatch, attention_adapter_dtype="bf16", gb=50.0)
    seen.clear()
    _same(_step(model, _batch()), want)
    assert seen["packed"] == seen["unpacked"] == 5 * LAYERS and _calls(direct=4 * LAYERS, whole=2 * LAYERS)


@pytest.mark.parametrize("frozen", ["down_lora", "gate_up_lora", "self_attn"])
def test_adapters_that_are_not_trained(checkpoint, monkeypatch, frozen):  # noqa: F811
    grads = []
    for gb in (None, 50.0):
        model = _model(checkpoint, monkeypatch, gb=gb)
        for n, p in model.named_parameters():
            p.requires_grad_(p.requires_grad and frozen not in n)
        grads.append(_step(model, _batch()))
    _same(*grads)


def test_a_recomputed_layer_gets_no_hook(checkpoint, monkeypatch, seen):  # noqa: F811
    _step(_model(checkpoint, monkeypatch), _batch())
    model = _model(checkpoint, monkeypatch, gb=_limit(describe_moe(checkpoint), _setup(), 48, 1, 24))
    assert not seen and _calls()
    model(**_batch()).loss.backward()
    assert seen["packed"] == seen["unpacked"] == 7                            # one layer is kept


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
    model, made = _model(checkpoint, monkeypatch, gb=50.0), []
    for act in {id(m.act_fn): m.act_fn for m in model.modules() if hasattr(m, "act_fn")}.values():
        act.register_forward_hook(lambda *_: made.append(weakref.ref(_[-1])))
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    loss = model(**_batch()).loss
    down = {n: p for n, p in params.items() if n.endswith("down_lora_A")}
    part = torch.autograd.grad(loss, list(down.values()), retain_graph=True)  # the first layers' own activation is never asked for here
    assert all(torch.equal(g, want[n]) for n, g in zip(down, part))
    for _ in range(2):
        got = torch.autograd.grad(loss, list(params.values()), retain_graph=True)
        assert all(torch.equal(g, want[n]) for n, g in zip(params, got)) and made and not any(r() is not None for r in made)


def test_an_activation_that_nobody_asks_for_again_is_not_left(checkpoint, monkeypatch):  # noqa: F811
    model, made = _model(checkpoint, monkeypatch, gb=50.0), []
    for n, p in model.named_parameters():
        p.requires_grad_("down_lora" in n)
    model.get_input_embeddings()._forward_hooks.clear()                       # so the first layer's gate needs no gradient; the recipe asks for one
    for act in {id(m.act_fn): m.act_fn for m in model.modules() if hasattr(m, "act_fn")}.values():
        act.register_forward_hook(lambda *_: made.append(weakref.ref(_[-1])))
    loss = model(**_batch()).loss
    loss.backward(retain_graph=True)
    assert len(made) == 2 * LAYERS and not any(r() is not None for r in made)


@pytest.mark.parametrize("wrong", ["name", "way", "attribute", "slot", "one of two"])
def test_a_way_that_no_longer_leads_there_is_looked_for_again(checkpoint, monkeypatch, seen, wrong):  # noqa: F811
    want = _step(_model(checkpoint, monkeypatch), _batch())
    monkeypatch.setattr(kt, "DIRECT", True)
    model = _model(checkpoint, monkeypatch, gb=50.0)
    _same(_step(model, _batch()), want)
    right = {k: list(v) for k, v in kt._WAYS.items()}
    assert set(right) == set(PLACES)

    def spoil(way):
        steps, name, raw, i = way
        if wrong in ("name", "one of two"):
            return steps, "AnotherBackward0", raw, i
        if wrong == "way":
            return (*steps, 9), name, raw, i
        if wrong == "slot" and i is not None:
            return steps, name, raw, 99
        return (steps, name, {"_raw_saved_self": "_raw_saved_mat2" if "Mm" in name else "_raw_saved_other", "_raw_saved_key": "_raw_saved_query"}.get(raw, raw), i)
    kt._WAYS.update({k: [w if wrong == "one of two" and i == 0 else spoil(w) for i, w in enumerate(v)] for k, v in right.items()})
    _same(_step(model, _batch()), want)
    assert kt._WAYS == right
    seen.clear()
    _same(_step(model, _batch()), want)
    assert seen["packed"] == seen["unpacked"] == 7 * LAYERS and not seen["as it is"] and not kt.FELL_BACK


@pytest.mark.parametrize("when", ["at first", "later"])
@pytest.mark.parametrize("lost", [*([p] for p in PLACES), PLACES], ids=[*PLACES, "all"])
def test_a_tensor_that_is_not_found_is_made_again_the_other_way(checkpoint, monkeypatch, lost, when):  # noqa: F811
    batch, held = _batch(), []
    want = _step(_model(checkpoint, monkeypatch), batch)
    monkeypatch.setattr(kt, "DIRECT", False)
    held.append(_held_by_a_layer(checkpoint, monkeypatch, batch))
    monkeypatch.setattr(kt, "DIRECT", True)
    model, on_its_node = _model(checkpoint, monkeypatch, gb=50.0), kt.on_its_node
    if when == "later":
        _same(_step(model, batch), want)
    monkeypatch.setattr(kt, "on_its_node", lambda place, y, *more: place not in lost and on_its_node(place, y, *more))
    _same(_step(model, batch), want)
    first = dict(kt.FELL_BACK)
    assert first == {p: LAYERS * (2 if p == "cast_linear" else 1) for p in lost}
    _same(_step(model, batch), want)
    assert kt.FELL_BACK == {p: 2 * n for p, n in first.items()}
    held.append(_held_by_a_layer(checkpoint, monkeypatch, batch))
    assert held[0] == held[1]


@pytest.fixture
def kept(monkeypatch):
    monkeypatch.setattr(kt, "KEEPING", True)
    monkeypatch.setattr(kt, "NODES", True)


W = torch.randn(3, 3, requires_grad=True)
HOLDERS = {"none": lambda h: h * 2, "one": lambda h: h * W[:1], "the same twice": lambda h: h * h, "two": lambda h: h * W[:1] + h.exp() * h,
           "a slice for each": lambda h: torch.cat([h[i:i + 1] @ W for i in range(len(h))]), "one slice": lambda h: h[:1] @ W,
           "a detached copy far away": lambda h: ((((h.detach() @ W) * 2 + 1) * 2 + 1) * 2 + 1) * 2 + 1,
           "far away": lambda h: ((((h @ W) * 2 + 1) * 2 + 1) * 2 + 1) * 2 + 1}


@pytest.mark.parametrize("holders", HOLDERS)
def test_a_tensor_with_more_than_one_holder_goes_the_other_way(kept, monkeypatch, holders):
    runs, left, x, rows, f = [], [], torch.randn(4, 3, requires_grad=True), torch.tensor([2, 0, 2]), HOLDERS[holders]
    want = torch.autograd.grad(f(x.index_select(0, rows)).square().sum(), [x, W], allow_unused=True)
    for n in (3, 3, 2, 3, 2):
        h = x.index_select(0, rows[:n])
        one = kt._Made(h, torch.index_select, x, 0, rows[:n])
        y = kt.made_again("here", lambda h=h: (runs.append(n), f(h))[1], (h, torch.index_select, x, 0, rows[:n]))
        assert not one.held(h)                                                # nothing holds it any more, whichever way it went
        left.append(weakref.ref(h))
        del h, one
        assert left.pop()() is None
        if n == 3:
            got = torch.autograd.grad(y.square().sum(), [x, W], allow_unused=True)
            assert all(a is b is None or torch.equal(a, b) for a, b in zip(got, want, strict=True))
    if holders in ("none", "one", "one slice"):
        assert _calls(direct=5) and not kt.FELL_BACK and len(runs) == 5
    else:                                                                     # twice for each new size below those that did not fit, once after that
        assert _calls(again=5) and kt.FELL_BACK == {"here": 5} and kt._TOO_LARGE == {"here": 6} and runs == [3, 3, 3, 2, 2, 3, 2]
    before = dict(kt.CALLS)
    monkeypatch.setattr(kt, "KEEPING", False)                                 # outside a kept layer it is the call and nothing else
    h = x.index_select(0, rows)
    one = kt._Made(h, torch.index_select, x, 0, rows)
    y = kt.made_again("here", lambda: (runs.append(0), f(h))[1], (h, torch.index_select, x, 0, rows))
    assert runs.count(0) == 1 and kt.CALLS == before and one.held(h) == (holders != "none")
    assert all(a is b is None or torch.equal(a, b) for a, b in zip(torch.autograd.grad(y.square().sum(), [x, W], allow_unused=True), want, strict=True))


def test_a_large_tensor_that_does_not_fit_leaves_the_small_ones_alone(kept):
    x = torch.randn(40, 3, requires_grad=True)
    for n, direct in ((8, True), (20, False), (30, False), (8, True), (19, True), (20, False)):
        before, rows = kt.CALLS["direct"], torch.arange(n)
        h = x.index_select(0, rows)
        kt.made_again("here", lambda: HOLDERS["a slice for each" if n >= 20 else "one"](h), (h, torch.index_select, x, 0, rows))
        assert kt.CALLS["direct"] == before + direct
    assert kt.FELL_BACK == {"here": 3} and _calls(direct=3, again=3)


def test_only_a_look_up_that_took_is_remembered(monkeypatch):
    monkeypatch.setattr(kt, "_hook", lambda *_: False)
    x, rows = torch.randn(4, 3, requires_grad=True), torch.tensor([1, 1])
    h = x.index_select(0, rows)
    one = kt._Made(h, torch.index_select, x, 0, rows)
    assert kt.on_its_node("here", h.exp() * h, [one], [h]) is False and not kt._WAYS


@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_the_loop_over_experts_holds_no_more(checkpoint, monkeypatch, dtype):  # noqa: F811
    monkeypatch.setenv("NF4_QLORA_PAD_BYTES_LIMIT", "1")                      # the kernel's choice for blocks above 2 GiB
    monkeypatch.setenv("NF4_QLORA_BUCKET_ADMISSION", "0")
    held, batch = [], _batch()
    want = _nothing_kept(checkpoint, monkeypatch, batch, adapter_dtype=dtype)
    for on in (False, True):
        monkeypatch.setattr(kt, "DIRECT", on)
        held.append(_held_by_a_layer(checkpoint, monkeypatch, batch, adapter_dtype=dtype))
        model = _model(checkpoint, monkeypatch, gb=50.0, adapter_dtype=dtype)
        for _ in range(2):
            _same(_step(model, batch), want)
    assert held[1][0] <= held[0][0]


def _gone(*_, **__):
    raise AttributeError("not in this torch")


@pytest.mark.parametrize("missing", [(torch.Tensor, "_use_count"), (torch._C, "_storage_Use_Count"), (torch._C._autograd.SavedTensor, "register_hooks"),
                                     (torch._C._autograd, "_top_saved_tensors_default_hooks")], ids=lambda m: m[1])
def test_a_torch_without_a_private_name_trains_the_other_way(checkpoint, monkeypatch, missing):  # noqa: F811
    want = _step(_model(checkpoint, monkeypatch), _batch())
    monkeypatch.setattr(kt, "_ABLE", None)
    model = _model(checkpoint, monkeypatch, gb=50.0)
    with monkeypatch.context() as gone:
        if missing[0] is torch._C._autograd:
            gone.delattr(*missing)
        else:
            gone.setattr(*missing, _gone)
        _same(_step(model, _batch()), want)
        assert kt._ABLE is False and _calls(again=6 * LAYERS) and not kt.FELL_BACK
    _same(_step(model, _batch()), want)                                       # it is asked once
    assert kt._ABLE is False and _calls(again=12 * LAYERS)


def test_the_trial_is_made_once_and_leaves_nothing(checkpoint, monkeypatch):  # noqa: F811
    trial, runs = kt._trial, []
    monkeypatch.setattr(kt, "_trial", lambda: (runs.append(1), trial())[1])
    monkeypatch.setattr(kt, "_ABLE", None)
    model = _model(checkpoint, monkeypatch, gb=50.0)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        _step(model, _batch())
        assert kt._ABLE is None and not runs                                  # the caller's hooks say nothing about this torch
    for _ in range(2):
        _step(model, _batch())
    assert kt._ABLE is True and len(runs) == 1 and set(kt._WAYS) == set(PLACES) and _calls(again=6 * LAYERS, direct=12 * LAYERS)
    with torch.no_grad():
        assert trial()


def test_dropout_in_the_attention_is_drawn_once(monkeypatch):
    from types import SimpleNamespace

    from experts4bit_qlora.engines import qkv_fuse
    runs, module = [], SimpleNamespace(num_key_value_groups=2)
    q, k, v = (torch.randn(1, h, 5, 8, requires_grad=True) for h in (4, 2, 2))
    monkeypatch.setattr(kt, "KEEPING", True)
    monkeypatch.setattr(kt, "NODES", True)
    monkeypatch.setattr(kt, "on_its_node", lambda *_: False)
    for p, want in ((0.5, 1), (0.0, 2)):
        runs.clear()
        qkv_fuse._kept_attention(lambda m, q, k, v, mask, dropout: (runs.append(dropout), (q @ k.mT @ v, None))[1], module, q, k, v, None, dropout=p)
        assert runs == [p] * want and module.num_key_value_groups == 2
    assert _calls(again=2) and kt.FELL_BACK == {"keys and values": 1}         # by choice the first time


def test_second_gradients_are_those_of_plain_autograd(kept, monkeypatch):
    """For the operations of torch that the places are around. Written by hand, a backward has to see to that itself."""
    torch.manual_seed(0)
    x, w, rows = torch.randn(6, 8, dtype=torch.float64, requires_grad=True), torch.randn(5, 8, requires_grad=True), torch.tensor([4, 0, 4, 2])

    def run():
        h = x.index_select(0, rows)
        a = kt.made_again("rows", lambda: h @ w.double().mT, (h, torch.index_select, x, 0, rows))
        act = torch.nn.functional.silu(a)
        b = kt.made_again("act", lambda: act * a, (act, torch.nn.functional.silu, a))
        z = kt.cast_linear(x, w).square().sum() + b.square().sum()
        first = torch.autograd.grad(z, [x, w], create_graph=True)
        return [*first, *torch.autograd.grad(sum(g.square().sum() for g in first), [x, w])]
    got = [run()]
    assert _calls(direct=3)
    monkeypatch.setattr(kt, "NODES", False)
    got.append(run())
    assert _calls(direct=3, again=3)
    monkeypatch.setattr(kt, "KEEPING", False)
    want = run()
    assert all(torch.equal(a, b) for one in got for a, b in zip(one, want, strict=True))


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
    one = kt._Made(picked, make, x, *args)
    y = picked * other
    assert kt.on_its_node("here", y, [one], [picked])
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
    assert all(torch.equal(p.grad, want[n]) for n, p in model.named_parameters() if p.requires_grad)
    assert seen["unpacked"] == 24 * LAYERS and not kt.FELL_BACK and _calls(again=6 * LAYERS)


@pytest.mark.parametrize("where", ["in a kept layer", "between two"])
@pytest.mark.parametrize("error", [ZeroDivisionError, KeyboardInterrupt])
def test_a_forward_that_stops_halfway_leaves_nothing_on(checkpoint, monkeypatch, error, where):  # noqa: F811
    want = _step(_model(checkpoint, monkeypatch), _batch())
    monkeypatch.setattr(kt, "DIRECT", True)
    model = _model(checkpoint, monkeypatch, gb=50.0)

    def stop(*_):
        raise error
    layer, kept = model.model.layers[1], model._e4b_kept_layers
    hook = (layer.mlp if where == "in a kept layer" else layer).register_forward_pre_hook(stop)
    with pytest.raises(error):
        model(**_batch())
    if where == "in a kept layer" or error is ZeroDivisionError:              # at once, not at the next forward: another model may be next
        assert not kt.KEEPING
    hook.remove()
    choose, kept.choose = kept.choose, lambda *_: 0
    assert _step(model, _batch())[2] == [[(1, 1)] * LAYERS]                   # and the next forward chooses anew
    kept.choose = choose
    _same(_step(model, _batch()), want)
    assert not kt.KEEPING and not kt.NODES and all(x.gradient_checkpointing for x in model.model.layers)
