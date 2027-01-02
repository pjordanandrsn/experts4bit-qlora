# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The attention adapters in one autograd node a projection (``E4B_ONE_NODE_LORA=1``) against the graph they replace, byte for byte.

On a CPU: bitsandbytes' own NF4 projections and the package's own training path, with stand-ins only for the compiled kernels
(``tests/test_keep_layers.py``). Time, launches and a card's bytes are not read here."""
from __future__ import annotations

import collections
import copy
import gc
import threading
import time
import types
import warnings

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from experts4bit_qlora import disable_fast_train
from experts4bit_qlora.engines import one_node_lora as onl
from experts4bit_qlora.engines import train_qkv_fuse as tq
from experts4bit_qlora.lora import LoRALinear
from test_keep_layers import CHECKPOINT, LAYERS, _batch, _cpu, _held_by_a_layer, _limit, _Live, _model, _setup, _step, checkpoint  # noqa: F401

NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")


@pytest.fixture(autouse=True)
def _counts(monkeypatch):
    monkeypatch.delenv("E4B_ONE_NODE_LORA", raising=False)
    monkeypatch.setattr(onl, "ONE_NODE_LORA_STATS", dict.fromkeys(onl.ONE_NODE_LORA_STATS, 0))


def _raw(t):
    return t.detach().cpu().contiguous().view(-1).view(torch.uint8)


def _bytes(a, b):
    """The same tensor, signs of zeros and nan too."""
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_raw(a), _raw(b))


def _equal(got, want):
    assert got[0].keys() == want[0].keys() and not [n for n in want[0] if not _bytes(got[0][n], want[0][n])]
    assert all(map(_bytes, got[1], want[1])) and got[2] == want[2]           # the losses, and which layers ran again


def _on(path, monkeypatch, **kw):
    monkeypatch.setenv("E4B_ONE_NODE_LORA", "1")
    model = _model(path, monkeypatch, **kw)
    monkeypatch.delenv("E4B_ONE_NODE_LORA")
    assert onl.ONE_NODE_LORA_STATS["installed"] == LAYERS
    return model


def _attentions(model):
    return [layer.self_attn for layer in model.model.layers]


def _adapters(model):
    return {n: p for n, p in model.named_parameters() if "self_attn" in n and "lora" in n}


# ------------------------------------------------------------------------------------------------------------------- the bytes --

@pytest.mark.parametrize("kept", ["none", "some", "all"])
@pytest.mark.parametrize("ckpt", CHECKPOINT)
@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
@pytest.mark.parametrize("padded", [True, False], ids=["mask", "no mask"])
def test_a_step_has_the_graphs_bytes(checkpoint, monkeypatch, kept, ckpt, dtype, padded):  # noqa: F811
    from experts4bit_qlora.arch.topology import describe_moe
    batches = [_batch(padded=padded), _batch(1, 40, padded=padded), _batch(3, 7, padded=padded)]
    kw = dict(attention_adapter_dtype=dtype, checkpoint=ckpt)
    kw["gb"] = {"none": None, "all": 50.0}.get(kept) if kept != "some" else _limit(describe_moe(checkpoint), _setup(attention_adapter_dtype=dtype), 48, 1, 24)
    want = _step(_model(checkpoint, monkeypatch, **kw), *batches)
    assert onl.ONE_NODE_LORA_STATS["calls"] == 0                            # off by default
    model = _on(checkpoint, monkeypatch, **kw)
    for _ in range(2):
        _equal(_step(model, *batches), want)
    assert onl.ONE_NODE_LORA_STATS["graph_calls"] == 0 == onl.ONE_NODE_LORA_STATS["joined"]
    assert onl.ONE_NODE_LORA_STATS["autograd_added"] == 2 * 2 * LAYERS        # a step's first micro-batch finds no gradients
    assert onl.ONE_NODE_LORA_STATS["added"] == 2 * 2 * 2 * LAYERS


def test_kept_layers_on_both_ways_of_making_a_tensor_again(checkpoint, monkeypatch):  # noqa: F811
    from experts4bit_qlora.engines import kept_tensors as kt
    batches = [_batch(), _batch(1, 9)]
    want = _step(_model(checkpoint, monkeypatch, gb=50.0), *batches)
    model = _on(checkpoint, monkeypatch, gb=50.0)
    for direct in (False, True, False):
        monkeypatch.setattr(kt, "DIRECT", direct)
        _equal(_step(model, *batches), want)


@pytest.mark.parametrize("alpha", [4, 8, 6])
def test_every_scale(checkpoint, monkeypatch, alpha):  # noqa: F811
    want = _step(_model(checkpoint, monkeypatch, alpha=alpha), _batch(), _batch(1, 9))
    _equal(_step(_on(checkpoint, monkeypatch, alpha=alpha), _batch(), _batch(1, 9)), want)


@pytest.mark.parametrize("frozen", ["lora_A", "lora_B", "q_proj.lora_A", "k_proj.lora_B", "o_proj", "self_attn"])
@pytest.mark.parametrize("gb", [None, 50.0])
def test_adapters_that_are_not_trained(checkpoint, monkeypatch, frozen, gb):  # noqa: F811
    got = []
    for build in (_model, _on):
        model = build(checkpoint, monkeypatch, gb=gb)
        for n, p in _adapters(model).items():
            p.requires_grad_(frozen not in n)
        got.append(_step(model, _batch(), _batch(1, 9)))
    _equal(got[1], got[0])


def _site(n=3, dtype=torch.float32, seed=0, rows=(2, 5), scaling=2.0):
    """``x``, a base output and ``n`` adapters, alone; their graph; and the node on them."""
    g = torch.Generator().manual_seed(seed)
    outs, r = [24, 8, 8][:n], 4
    x = torch.randn(*rows, 16, generator=g).to(torch.bfloat16)
    base = torch.randn(*rows, sum(outs), generator=g).to(torch.bfloat16)
    As = [torch.nn.Parameter(torch.randn(r, 16, generator=g).to(dtype)) for _ in outs]
    Bs = [torch.nn.Parameter(torch.randn(o, r, generator=g).to(dtype)) for o in outs]
    parts = [collections.namedtuple("Adapter", "lora_A lora_B")(a, b) for a, b in zip(As, Bs)]

    def graph(x, base):
        h = torch.nn.functional.linear(x.to(dtype), torch.cat(As) if n > 1 else As[0])
        d = [torch.nn.functional.linear(t, b) for t, b in zip(h.split(r, -1) if n > 1 else [h], Bs)]
        d = torch.cat(d, -1) if n > 1 else d[0]
        return base + (d if scaling == 1 else scaling * d).to(x.dtype)
    block = onl._Block(As)
    return x, base, As + Bs, graph, lambda x, base: onl._add(x, base, block, scaling, parts)


@pytest.mark.parametrize("needs", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("n", [1, 3])
def test_inputs_with_and_without_a_gradient(n, needs):
    x, base, params, *ways = _site(n)
    got = []
    for f in ways:
        for p in params:
            p.grad = None
        inputs = [t.clone().requires_grad_(need) for t, need in zip((x, base), needs)]
        y = f(*inputs)
        y.backward(torch.linspace(-3, 3, y.numel()).view_as(y).to(y.dtype))
        assert [t.grad is not None for t in inputs] == list(needs)
        got.append([y.detach()] + [t.grad for t in inputs if t.grad is not None] + [p.grad for p in params])
    assert len(got[0]) == len(got[1]) and all(map(_bytes, *got))


def test_zeros_infinities_and_nan():
    x, base, params, *ways = _site()
    x[0, 0], x[0, 1, 0], base[1, 1], base[1, 2, :4] = -0.0, float("inf"), 0.0, float("nan")
    got = []
    for f in ways:
        for p in params:
            p.grad = torch.full_like(p, -0.0)
        a, b = x.clone().requires_grad_(), base.clone().requires_grad_()
        y = f(a, b)
        y.backward(torch.where(torch.arange(y.numel()).view_as(y) % 3 == 0, -0.0, 1.0).to(y.dtype))
        got.append([y.detach(), a.grad, b.grad] + [p.grad for p in params])
    same = [torch.equal(torch.isnan(a), torch.isnan(b)) and _bytes(a.nan_to_num(7.0), b.nan_to_num(7.0)) for a, b in zip(*got)]
    assert all(same) and any(t.isnan().any() for t in got[0])


# ---------------------------------------------------------------------------------------------------------------- fewer launches --

class _Ops(TorchDispatchMode):
    """What would launch a kernel on a card: every operation but views and allocations."""
    QUIET = {"view", "_unsafe_view", "t", "transpose", "detach", "split", "slice", "narrow", "expand", "select", "unsqueeze", "alias", "empty", "as_strided",
             "empty_like", "new_empty", "new_empty_strided", "split_with_sizes", "reshape"}

    def __init__(self):
        super().__init__()
        self.count, self.products = collections.Counter(), []

    def __torch_dispatch__(self, f, ty, args=(), kwargs=None):
        name = f.overloadpacket.__name__
        out = f(*args, **(kwargs or {}))
        cast_of_nothing = name in ("to", "_to_copy") and out is args[0]
        if name not in self.QUIET and not cast_of_nothing:
            self.count[name] += 1
        if name == "mm":                                                     # what BLAS is asked for, and with which bytes
            self.products.append([(tuple(a.shape), a.stride(), a.dtype) for a in args] + [_raw(a).tolist() for a in args])
        return out


@pytest.mark.parametrize("name,saved", [("qkv_proj", (1, 0, 5)), ("o_proj", (0, 0, 1))])
@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_the_same_products_and_fewer_launches(checkpoint, monkeypatch, name, saved, dtype):  # noqa: F811
    """7 operations of an attention's two projections fall away: the join of the A matrices, and 6 of the 8 additions into gradients. On a card
    the one call that adds may launch more than once."""
    model = _model(checkpoint, monkeypatch, alpha=6, attention_adapter_dtype=dtype)
    attn, runs = _attentions(model)[0], []
    mod, params = getattr(attn, name), [p for n, p in attn.named_parameters() if "lora" in n and ("o_proj" in n) == (name == "o_proj")]
    x = torch.randn(2, 5, 128 if name == "qkv_proj" else 256, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16).requires_grad_()
    for on in (False, True):
        if on:
            onl.enable_one_node_lora(model)
        for p in params:
            p.grad = torch.zeros_like(p)
        x.grad = None
        g = torch.ones_like(mod(x))
        with _Ops() as up:
            y = mod(x)
        with _Ops() as down:
            y.backward(g)
        assert down.count["_foreach_add_"] == on
        added = sum(down.count.pop(k, 0) for k in ("add_", "_foreach_add_"))
        runs.append(((sum(up.count.values()), sum(down.count.values()), added), up.products, sorted(down.products, key=str)))
    before, now = runs
    assert tuple(a - b for a, b in zip(before[0], now[0])) == saved
    assert before[1:] == now[1:] and len(now[1]) >= len(params) // 2 + (name == "o_proj") and len(now[2]) >= len(params)    # shapes, strides, dtypes, bytes


# ------------------------------------------------------------------------------------------------ gradients that autograd must add --

def _grads(f, x, base, params, first=1.0):
    y = f(x, base)
    y.backward(torch.full_like(y, first))
    return [None if p.grad is None else p.grad.clone() for p in params]


def test_a_gradient_asked_for_by_name_is_returned_and_not_added():
    x, base, params, *ways = _site()
    held = [torch.ones_like(p) for p in params]
    for p, h in zip(params, held):
        p.grad = h
    a = x.clone().requires_grad_()
    want, got = (torch.autograd.grad(f(a, base).float().sum(), [a, *params]) for f in ways)
    assert all(map(_bytes, got, want)) and all(p.grad is h and bool((h == 1).all()) for p, h in zip(params, held))
    ways[1](a, base).float().sum().backward(inputs=[params[0]])               # and the others stay as they are
    assert not torch.equal(params[0].grad, torch.ones_like(params[0])) and all(bool((h == 1).all()) for h in held[1:])
    assert onl.ONE_NODE_LORA_STATS["added"] == 0


@pytest.mark.parametrize("kind", ["before", "after"])
def test_hooks_on_a_parameter_run(kind):
    x, base, params, *ways = _site()
    got = []
    for f in ways:
        ran = []
        for p in params:
            p.grad = torch.ones_like(p)
        hook = (params[1].register_hook(lambda g: ran.append(1) or g * 2) if kind == "before" else
                params[1].register_post_accumulate_grad_hook(lambda p: (ran.append(1), p.grad.mul_(2)) and None))
        got.append(_grads(f, x, base, params))
        hook.remove()
        assert ran == [1]
    assert all(map(_bytes, *got)) and onl.ONE_NODE_LORA_STATS["added"] == 0
    _grads(ways[1], x, base, params)
    assert onl.ONE_NODE_LORA_STATS["added"] == 1                             # the hook is gone


def test_one_missing_gradient_leaves_them_all_to_autograd():
    x, base, params, *ways = _site()
    got = []
    for f in ways:
        for p in params:
            p.grad = torch.ones_like(p)
        params[4].grad = None
        got.append(_grads(f, x, base, params))
    assert all(map(_bytes, *got)) and onl.ONE_NODE_LORA_STATS["added"] == 0


def test_a_process_group_leaves_them_to_autograd(monkeypatch):
    x, base, params, _, node = _site()
    for p in params:
        p.grad = torch.ones_like(p)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True, raising=False)
    _grads(node, x, base, params)
    assert onl.ONE_NODE_LORA_STATS == {**onl.ONE_NODE_LORA_STATS, "added": 0, "autograd_added": 1}


@pytest.mark.parametrize("gb", [None, 50.0])
@pytest.mark.parametrize("ckpt", ["reentrant", "non-reentrant"])
@pytest.mark.parametrize("how", ["one loss", "one after the other", "one dropped"])
def test_several_forwards_before_a_backward(checkpoint, monkeypatch, gb, ckpt, how):  # noqa: F811
    """Autograd sums what the forwards of one backward bring, and adds the sum: added one by one the last bits are others."""
    got = []
    for build in (_model, _on):
        model = build(checkpoint, monkeypatch, gb=gb, checkpoint=ckpt)
        model(**_batch()).loss.backward()
        onl.ONE_NODE_LORA_STATS.update(added=0, autograd_added=0)
        a, b = model(**_batch(1, 9)).loss, model(**_batch(3, 7)).loss
        if how == "one loss":
            (a + b).backward()
        elif how == "one after the other":
            a.backward(), b.backward()
        else:
            del a
            b.backward()
        got.append({n: p.grad.clone() for n, p in _adapters(model).items()})
    assert not [n for n in got[0] if not _bytes(got[0][n], got[1][n])]
    seen = onl.ONE_NODE_LORA_STATS
    if gb or ckpt == "non-reentrant":
        assert (seen["added"], seen["autograd_added"]) == ((2 * LAYERS, 0) if how == "one dropped" else (0, 4 * LAYERS))


@pytest.mark.parametrize("gb", [None, 50.0])
@pytest.mark.parametrize("first", ["backward", "grad"])
@pytest.mark.parametrize("known", [True, False], ids=["", "a torch that does not say"])
def test_a_kept_graph_that_runs_again_with_another(checkpoint, monkeypatch, gb, first, known):  # noqa: F811
    if not known:
        monkeypatch.setattr(onl, "_KEPT", lambda: True)
    got = []
    for build in (_model, _on):
        model = build(checkpoint, monkeypatch, gb=gb, checkpoint="non-reentrant")
        model(**_batch()).loss.backward()
        a = model(**_batch(1, 9)).loss
        if first == "backward":
            a.backward(retain_graph=True)
        else:
            torch.autograd.grad(a, list(_adapters(model).values()), retain_graph=True)
        b = model(**_batch(3, 7)).loss
        (a + b).backward()
        got.append({n: p.grad.clone() for n, p in _adapters(model).items()})
    assert not [n for n in got[0] if not _bytes(got[0][n], got[1][n])]


def test_a_loss_that_is_still_held_costs_nothing(checkpoint, monkeypatch):  # noqa: F811
    model, held = _on(checkpoint, monkeypatch, checkpoint="non-reentrant"), []
    model(**_batch()).loss.backward()
    onl.ONE_NODE_LORA_STATS.update(added=0, autograd_added=0)
    for _ in range(3):
        held.append(model(**_batch(1, 9)).loss)
        held[-1].backward()
    assert (onl.ONE_NODE_LORA_STATS["added"], onl.ONE_NODE_LORA_STATS["autograd_added"]) == (3 * 2 * LAYERS, 0)


def test_the_layer_by_layer_engine(checkpoint, monkeypatch):  # noqa: F811
    from experts4bit_qlora.engines.layer_major import layer_major_step
    got = []
    for build in (_model, _on):
        model = build(checkpoint, monkeypatch, checkpoint="non-reentrant")
        for _ in range(2):
            layer_major_step(model, [_batch(), _batch(1, 9), _batch(3, 7)], [0.5, 0.3, 0.2])
        got.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    assert got[0].keys() == got[1].keys() and not [n for n in got[0] if not _bytes(got[0][n], got[1][n])]
    assert onl.ONE_NODE_LORA_STATS["calls"] > 0


def test_kept_experts(checkpoint, monkeypatch):  # noqa: F811
    monkeypatch.setenv("E4B_MOE_KEEP_LAYERS", "all")
    _equal(_step(_on(checkpoint, monkeypatch), _batch(), _batch(1, 9)), _step(_model(checkpoint, monkeypatch), _batch(), _batch(1, 9)))


@pytest.mark.parametrize("gb", [None, 50.0])
def test_a_parameter_frozen_after_the_forward_gets_nothing(checkpoint, monkeypatch, gb):  # noqa: F811
    got = []
    for build in (_model, _on):
        model = build(checkpoint, monkeypatch, gb=gb)
        model(**_batch()).loss.backward()
        loss, adapters = model(**_batch(1, 9)).loss, _adapters(model)
        for p in adapters.values():
            p.requires_grad_(False)
        before = {n: p.grad.clone() for n, p in adapters.items()}
        loss.backward()
        assert all(_bytes(p.grad, before[n]) for n, p in adapters.items())
        got.append(before)
    assert all(_bytes(got[0][n], got[1][n]) for n in got[0])


def test_anomaly_mode_sees_a_nan_in_an_adapters_gradient():
    x, base, params, *ways = _site()
    x[0, 1, 3] = float("inf")
    for f in ways:
        for p in params:
            p.grad = torch.ones_like(p)
        y = f(x, base)
        g = torch.zeros_like(y)
        g[0, 0] = 1.0                                                         # the loss does not touch the position with the inf
        with pytest.warns(UserWarning), pytest.raises(RuntimeError, match="returned nan values"), torch.autograd.detect_anomaly(check_nan=True):
            y.backward(g)


def test_two_threads_lose_no_gradient(monkeypatch):
    """With whole numbers, so that every order of adding has the same sum. An addition is made slow enough for another to meet it."""
    inside, real = [], torch._foreach_add_

    def slow(held, new):
        inside.append(1)
        time.sleep(1e-3)
        errors.extend([] if len(inside) == 1 else ["two at once"])
        real(held, new)
        inside.pop()
    monkeypatch.setattr(torch, "_foreach_add_", slow)
    outs, r, k, times = [2048, 512, 512], 32, 2048, 40
    g = torch.Generator().manual_seed(0)
    As = [torch.nn.Parameter(torch.randint(-2, 3, (r, k), generator=g).float()) for _ in outs]
    Bs = [torch.nn.Parameter(torch.randint(-2, 3, (o, r), generator=g).float()) for o in outs]
    parts = [collections.namedtuple("Adapter", "lora_A lora_B")(a, b) for a, b in zip(As, Bs)]
    x, base = torch.randint(-1, 2, (1, 2, k), generator=g).float(), torch.zeros(1, 2, sum(outs))
    block, errors = onl._Block(), []

    def work(at_once):
        try:
            for _ in range(times // at_once):                                 # one lets the node add, the other leaves it to autograd
                sum(onl._add(x, base, block, 1.0, parts).sum() for _ in range(at_once)).backward()
        except Exception as e:
            errors.append(e)
    onl._add(x, base, block, 1.0, parts).sum().backward()
    one = [p.grad.clone() for p in As + Bs]
    threads = [threading.Thread(target=work, args=(n,)) for n in (1, 2)]
    [t.start() for t in threads], [t.join() for t in threads]
    assert not errors and block.threads and onl.ONE_NODE_LORA_STATS["autograd_added"] > times
    assert all(torch.equal(p.grad, o * (1 + 2 * times)) for p, o in zip(As + Bs, one))


def test_after_a_second_thread_autograd_adds():
    x, base, _, _, node = _site()
    stats, seen = onl.ONE_NODE_LORA_STATS, []

    def one():
        before = stats["added"], stats["autograd_added"]
        node(x, base).sum().backward()
        seen.append((stats["added"] - before[0], stats["autograd_added"] - before[1]))
    one(), one()                                           # a parameter's first gradient is autograd's to place
    other = threading.Thread(target=node, args=(x, base))
    other.start(), other.join()
    one()
    assert seen == [(0, 1), (1, 0), (0, 1)]


def test_the_gradients_stay_the_tensors_they_were():
    x, base, params, _, node = _site()
    _grads(node, x, base, params)
    held = [p.grad for p in params]
    _grads(node, x, base, params)
    assert all(p.grad is h for p, h in zip(params, held)) and onl.ONE_NODE_LORA_STATS["added"] == 1


# ------------------------------------------------------------------------------------------------------------ errors it must raise --

@pytest.mark.parametrize("n", [1, 3])
def test_a_second_gradient_is_refused(n):
    x, base, params, graph, node = _site(n)
    a = x.clone().requires_grad_()
    torch.autograd.grad(graph(a, base).float().pow(2).sum(), [a], create_graph=True)
    with pytest.raises(RuntimeError, match="create_graph=True is not supported by the one-node attention adapters"):
        torch.autograd.grad(node(a, base).float().pow(2).sum(), [a], create_graph=True)


def test_a_backward_asks_for_grad_mode_once(monkeypatch):
    x, base, params, _, node = _site()
    y, asked, real = node(x, base), [], torch.is_grad_enabled
    monkeypatch.setattr(torch, "is_grad_enabled", lambda: asked.append(1) or real())
    y.backward(torch.ones_like(y))
    assert asked == [1]


@pytest.mark.parametrize("which", range(6))
def test_an_adapter_changed_before_the_backward_is_an_error(which):
    x, base, params, _, node = _site()
    y = node(x, base)
    with torch.no_grad():
        params[which].add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.backward(torch.ones_like(y))


# ------------------------------------------------------------------------------------------------------------------- the block --

def test_the_parameters_are_the_rows_of_the_block(checkpoint, monkeypatch):  # noqa: F811
    model = _model(checkpoint, monkeypatch)
    before = {n: (id(p), p.detach().clone()) for n, p in _adapters(model).items()}
    assert onl.enable_one_node_lora(model) == LAYERS
    where = [p.data_ptr() for p in model.parameters()]
    _step(model, _batch())
    assert where == [p.data_ptr() for p in model.parameters()]                # no step gives a parameter other memory
    for attn in _attentions(model):
        rows = attn.qkv_proj._e4b_one_node.rows
        assert torch.equal(rows, torch.cat([getattr(attn, n).lora_A for n in NAMES[:3]]))
        assert len({getattr(attn, n).lora_A.untyped_storage()._cdata for n in NAMES[:3]} | {rows.untyped_storage()._cdata}) == 1
    assert {n: id(p) for n, p in _adapters(model).items()} == {n: i for n, (i, _) in before.items()}
    assert all(torch.equal(p, before[n][1]) for n, p in _adapters(model).items())


@pytest.mark.parametrize("change", ["in place", "data", "bf16 and back", "one to bf16 and back", "copy"])
def test_a_parameter_that_changed_or_moved_is_read_as_it_is(checkpoint, monkeypatch, change):  # noqa: F811
    got = []
    for build in (_model, _on):
        model = build(checkpoint, monkeypatch)
        _step(model, _batch())
        k = _attentions(model)[0].k_proj
        with torch.no_grad():
            if change == "in place":
                k.lora_A.mul_(1.5)
            elif change == "data":
                k.lora_A.data = k.lora_A.data * 1.5
            elif change == "copy":
                first, model = model, copy.deepcopy(model)
                _attentions(model)[0].k_proj.lora_A.mul_(1.5)
            else:
                for m in _adapters(model).values() if change.startswith("bf16") else [k.lora_A]:
                    m.data = m.data.to(torch.bfloat16)
                    m.data = m.data.to(torch.float32)
        got.append(_step(model, _batch(), _batch(1, 9)))
    _equal(got[1], got[0])
    if change == "copy":
        before = onl.ONE_NODE_LORA_STATS["joined"]
        first(**_batch())
        assert onl.ONE_NODE_LORA_STATS["joined"] == before                    # the model that was copied keeps its blocks
    left = {"in place": 0, "data": 1, "one to bf16 and back": 1}.get(change, LAYERS)
    assert onl.ONE_NODE_LORA_STATS["joined"] == 2 * 2 * left                  # each of two forwards ran twice, and joined them each time
    assert sum(a.qkv_proj._e4b_one_node.rows is None for a in _attentions(model)) == (left if left == LAYERS else 0)      # one that left leaves two in it
    onl.disable_one_node_lora(model), onl.enable_one_node_lora(model)          # asked anew it makes them again
    _equal(_step(model, _batch(), _batch(1, 9)), got[0])
    assert onl.ONE_NODE_LORA_STATS["joined"] == 2 * 2 * left


def test_a_matrix_that_is_given_anothers_memory(checkpoint, monkeypatch):  # noqa: F811
    got = []
    for build in (_model, _on):
        model = build(checkpoint, monkeypatch)
        attn = _attentions(model)[0]
        attn.k_proj.lora_A.data = attn.q_proj.lora_A.data                      # in the block, at another's rows
        got.append(_step(model, _batch(), _batch(1, 9)))
    _equal(got[1], got[0])


@pytest.mark.parametrize("first", [True, False], ids=["cast, then on", "on, then cast"])
def test_one_matrix_in_another_dtype_stays_in_it(checkpoint, monkeypatch, first):  # noqa: F811
    got = []
    for on in (False, True):
        model = _model(checkpoint, monkeypatch)
        if on and not first:
            onl.enable_one_node_lora(model)
        A = _attentions(model)[0].k_proj.lora_A
        A.data = A.data.to(torch.bfloat16)
        if on and first:
            onl.enable_one_node_lora(model)
        got.append(_step(model, _batch(), _batch(1, 9)))
        assert A.dtype == A.grad.dtype == torch.bfloat16
    _equal(got[1], got[0])


@pytest.mark.parametrize("first", [True, False], ids=["flat, then on", "on, then flat"])
def test_a_flat_buffer_still_trains_every_adapter(checkpoint, monkeypatch, first):  # noqa: F811
    """An optimizer that steps one buffer, of which every parameter is a view."""
    ends = []
    for on in (False, True):
        model = _model(checkpoint, monkeypatch)
        if on and not first:
            onl.enable_one_node_lora(model)
        params, at = list(_adapters(model).values()), 0
        flat = torch.cat([p.detach().reshape(-1) for p in params])
        for p in params:
            p.data = flat[at:at + p.numel()].view(p.shape)
            at += p.numel()
        if on and first:
            onl.enable_one_node_lora(model)
        start = flat.clone()
        for _ in range(3):
            model.zero_grad()
            model(**_batch()).loss.backward()
            flat.sub_(0.5 * torch.cat([p.grad.reshape(-1) for p in params]))
        assert all(bool((p != s).any()) for p, s in zip(params, start.split([p.numel() for p in params])) for s in [s.view(p.shape)])
        ends.append(flat)
    assert _bytes(*ends) and onl.ONE_NODE_LORA_STATS["joined"] > 0


def test_a_matrix_that_is_part_of_a_larger_piece_of_memory_stays_there(checkpoint, monkeypatch):  # noqa: F811
    """One parameter to a buffer: no two of the model's share it, and yet it is not the parameter's own."""
    model = _model(checkpoint, monkeypatch)
    As = [p for n, p in _adapters(model).items() if "lora_A" in n]
    buffers = [torch.zeros(p.numel() + 1) for p in As]
    for p, buffer in zip(As, buffers):
        buffer[:-1] = p.detach().reshape(-1)
        p.data = buffer[:-1].view(p.shape)
    assert onl.enable_one_node_lora(model) > 0
    for p, buffer in zip(As, buffers):
        buffer.fill_(7.0)
        assert bool((p == 7.0).all())


def test_a_state_dict_follows_the_training(checkpoint, monkeypatch):  # noqa: F811
    model = _on(checkpoint, monkeypatch)
    held = {n: t for n, t in model.state_dict().items() if "self_attn" in n and "lora" in n}
    opt = torch.optim.AdamW(_adapters(model).values(), lr=1e-2)
    for _ in range(2):
        opt.zero_grad()
        model(**_batch()).loss.backward()
        opt.step()
    assert held.keys() == _adapters(model).keys() and all(torch.equal(held[n], p) for n, p in _adapters(model).items())


def test_matrices_tied_by_their_memory_stay_tied(checkpoint, monkeypatch):  # noqa: F811
    ends = []
    for on in (False, True):
        model = _model(checkpoint, monkeypatch)
        first, second = _attentions(model)[:2]
        second.q_proj.lora_A.data = first.q_proj.lora_A.data
        if on:
            onl.enable_one_node_lora(model)
        opt = torch.optim.SGD(_adapters(model).values(), lr=0.5)
        for _ in range(2):
            opt.zero_grad()
            model(**_batch()).loss.backward()
            opt.step()
        assert torch.equal(first.q_proj.lora_A, second.q_proj.lora_A)
        ends.append({n: p.detach().clone() for n, p in _adapters(model).items()})
    assert not [n for n in ends[0] if not _bytes(ends[0][n], ends[1][n])]


def test_which_memory_a_parameter_may_leave():
    p, buffer = torch.nn.Parameter(torch.ones(2, 3)), torch.ones(4, 3)
    assert onl._own_memory(p) and not onl._own_memory(buffer[:2]) and not onl._own_memory(torch.ones(3, 2).t())
    assert not onl._own_memory(torch.ones(2, 3).share_memory_())
    like = {n: getattr(p, n) for n in ("layout", "is_contiguous", "untyped_storage", "numel", "element_size")}
    assert onl._own_memory(types.SimpleNamespace(device=torch.device("cuda"), is_shared=lambda: True, **like))      # torch says so of every tensor on a card


def test_a_cache_that_knows_parameters_by_their_memory(checkpoint, monkeypatch):  # noqa: F811
    from experts4bit_qlora.engines.frozen_prefix import FrozenPrefix
    seen = []
    for build in (_model, _on):
        prefix, b = FrozenPrefix(build(checkpoint, monkeypatch), 1), _batch()
        for _ in range(3):
            prefix(b["input_ids"], labels=b["labels"], attention_mask=b["attention_mask"]).loss.backward()
        seen.append((prefix.hits, prefix.misses))
    assert seen[0] == seen[1] and seen[0][0] > 0


def test_a_forward_in_inference_mode_first(checkpoint, monkeypatch):  # noqa: F811
    want = _step(_model(checkpoint, monkeypatch), _batch())
    model = _on(checkpoint, monkeypatch)
    with torch.inference_mode():
        model(**_batch())
    assert not any(p.is_inference() for p in model.parameters()) and onl.ONE_NODE_LORA_STATS["joined"] == 0
    _equal(_step(model, _batch()), want)


def test_an_evaluation_has_the_graphs_bytes(checkpoint, monkeypatch):  # noqa: F811
    out = []
    for build in (_model, _on):
        with torch.no_grad():
            out.append(build(checkpoint, monkeypatch).eval()(**_batch()))
    assert _bytes(out[0].logits, out[1].logits) and _bytes(out[0].loss, out[1].loss)


def test_saved_files_hold_each_matrix_once(checkpoint, monkeypatch, tmp_path):  # noqa: F811
    from safetensors.torch import load_file, save_file
    model = _on(checkpoint, monkeypatch)
    _step(model, _batch())
    state = {n: p.detach() for n, p in _adapters(model).items()}
    size = sum(t.numel() * t.element_size() for t in state.values())
    torch.save(state, tmp_path / "a.pt")
    save_file(state, tmp_path / "a.safetensors")
    for back, path in ((torch.load(tmp_path / "a.pt"), tmp_path / "a.pt"), (load_file(tmp_path / "a.safetensors"), tmp_path / "a.safetensors")):
        assert back.keys() == state.keys() and all(torch.equal(back[n], state[n]) for n in state)
        assert path.stat().st_size < 1.5 * size + 20_000


# ---------------------------------------------------------------------------------------------------------- training and resuming --

def _train(model, opt, steps):
    losses = []
    for s in steps:
        opt.zero_grad(set_to_none=s % 2 == 0)                                # both ways a loop clears its gradients
        for rows, width in ((2, 24), (1, 11 + s)):
            loss = model(**_batch(rows, width)).loss
            loss.backward()
            losses.append(loss.detach())
        opt.step()
    return losses


def _optimizer(model):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)


@pytest.mark.parametrize("then", ["on", "off"])
@pytest.mark.parametrize("first", ["on", "off"])
def test_a_run_stopped_and_resumed_ends_as_the_whole_one(checkpoint, monkeypatch, tmp_path, first, then):  # noqa: F811
    build = {"on": _on, "off": _model}
    whole = _model(checkpoint, monkeypatch)
    want = _train(whole, _optimizer(whole), range(5))
    model = build[first](checkpoint, monkeypatch)
    opt = _optimizer(model)
    got = _train(model, opt, range(3))
    torch.save([{n: p for n, p in model.state_dict().items() if "lora" in n}, opt.state_dict()], tmp_path / "s.pt")
    state, opt_state = torch.load(tmp_path / "s.pt")
    model = build[then](checkpoint, monkeypatch, gb=50.0)                     # and with every layer kept from here on
    opt = _optimizer(model)
    assert not model.load_state_dict(state, strict=False).unexpected_keys
    opt.load_state_dict(opt_state)
    got += _train(model, opt, range(3, 5))
    assert all(map(_bytes, got, want))
    assert all(_bytes(p, q) for p, q in zip(model.parameters(), whole.parameters()) if p.requires_grad)


# ------------------------------------------------------------------------------------------------------------------------ memory --

@pytest.mark.parametrize("padded", [True, False], ids=["mask", "no mask"])
def test_a_kept_layer_holds_the_joined_matrices_no_longer_and_nothing_new(checkpoint, monkeypatch, padded):  # noqa: F811
    graph, _ = _held_by_a_layer(checkpoint, monkeypatch, _batch(padded=padded))
    monkeypatch.setenv("E4B_ONE_NODE_LORA", "1")
    model = _model(checkpoint, monkeypatch)
    size = sum(getattr(_attentions(model)[0], n).lora_A.numel() * 4 for n in NAMES[:3])
    node, _ = _held_by_a_layer(checkpoint, monkeypatch, _batch(padded=padded))
    assert node == graph - size


@pytest.mark.parametrize("gb", [None, 50.0])
def test_a_step_peaks_no_higher(checkpoint, monkeypatch, gb):  # noqa: F811
    tops = []
    for build in (_model, _on):
        model = build(checkpoint, monkeypatch, gb=gb)
        _step(model, _batch(), _batch(1, 40))
        gc.collect()
        with _Live() as live:
            _step(model, _batch(), _batch(1, 40))
        tops.append(live.top)
    assert tops[1] <= tops[0], tops


@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
@pytest.mark.parametrize("name,width", [("qkv_proj", 128), ("o_proj", 256)])
def test_a_projections_backward_holds_no_more_than_its_new_gradients(checkpoint, monkeypatch, name, width, dtype):  # noqa: F811
    tops, n = [], 4096
    for build in (_model, _on):
        attn = _attentions(build(checkpoint, monkeypatch, attention_adapter_dtype=dtype))[0]
        mod, params = getattr(attn, name), [p for k, p in attn.named_parameters() if "lora" in k and ("o_proj" in k) == (name == "o_proj")]
        x = torch.randn(1, n, width, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16).requires_grad_()
        g = torch.ones_like(mod(x))
        mod(x).backward(g)
        x.grad = None
        y = mod(x)
        gc.collect()
        with _Live() as live:
            y.backward(g)
        tops.append(live.top)
    assert tops[1] <= tops[0] + sum(p.numel() * p.element_size() for p in params), tops


# ------------------------------------------------------------------------------------------------------------------ on and off --

@pytest.mark.parametrize("value,on", [(None, False), ("", False), ("0", False), ("off", False), ("no", False), ("False", False), ("1", True), ("on", True),
                                      (" TRUE ", True), ("yes", True)])
def test_the_switch(monkeypatch, value, on):
    if value is not None:
        monkeypatch.setenv("E4B_ONE_NODE_LORA", value)
    assert onl.one_node_lora_requested() is on


def test_another_value_is_an_error(monkeypatch):
    monkeypatch.setenv("E4B_ONE_NODE_LORA", "2")
    with pytest.raises(ValueError, match="E4B_ONE_NODE_LORA must be 0 or 1"):
        onl.one_node_lora_requested()


def test_off_again(checkpoint, monkeypatch):  # noqa: F811
    want = _step(_model(checkpoint, monkeypatch), _batch())
    model = _on(checkpoint, monkeypatch)
    _step(model, _batch())
    assert onl.enable_one_node_lora(model) == LAYERS                          # a second time changes nothing
    assert onl.disable_one_node_lora(model) == LAYERS and onl.disable_one_node_lora(model) == 0
    for attn in _attentions(model):
        assert isinstance(attn.qkv_proj, tq.FusedQKVLoRA)
        assert not any("forward" in m.__dict__ or hasattr(m, "_e4b_one_node") for m in (attn.qkv_proj, attn.o_proj))
        assert len({getattr(attn, n).lora_A.untyped_storage()._cdata for n in NAMES}) == 4
    calls = onl.ONE_NODE_LORA_STATS["calls"]
    _equal(_step(model, _batch()), want)
    assert onl.ONE_NODE_LORA_STATS["calls"] == calls


def test_disable_fast_train_takes_it_along(checkpoint, monkeypatch):  # noqa: F811
    model = _on(checkpoint, monkeypatch)
    disable_fast_train(model)
    for attn in _attentions(model):
        assert not hasattr(attn, "qkv_proj") and type(attn.o_proj) is LoRALinear and "forward" not in attn.o_proj.__dict__


def test_the_fusion_undone_first_takes_it_along(checkpoint, monkeypatch):  # noqa: F811
    model = _on(checkpoint, monkeypatch)
    _step(model, _batch())
    assert tq.disable_train_fuse_qkv(model) == LAYERS and onl.disable_one_node_lora(model) == 0
    for attn in _attentions(model):
        assert "forward" not in attn.o_proj.__dict__ and len({getattr(attn, n).lora_A.untyped_storage()._cdata for n in NAMES}) == 4


def test_projections_that_are_not_fused_are_left_alone(checkpoint, monkeypatch):  # noqa: F811
    monkeypatch.setenv("E4B_ONE_NODE_LORA", "1")
    with pytest.warns(RuntimeWarning, match="found no attention module with fused q/k/v adapters"):
        model = _model(checkpoint, monkeypatch, attention="bf16")
    assert onl.ONE_NODE_LORA_STATS["installed"] == 0 and "forward" not in _attentions(model)[0].o_proj.__dict__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert onl.disable_one_node_lora(model) == 0


def test_autocast_runs_the_graph(checkpoint, monkeypatch):  # noqa: F811
    out = []
    for build in (_model, _on):
        attn = _attentions(build(checkpoint, monkeypatch))[0]
        x = torch.randn(1, 5, 128, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out.append((attn.qkv_proj(x), attn.o_proj(torch.cat([x, x], -1))))
    assert all(map(_bytes, *out)) and onl.ONE_NODE_LORA_STATS["graph_calls"] == 2 and onl.ONE_NODE_LORA_STATS["calls"] == 0
