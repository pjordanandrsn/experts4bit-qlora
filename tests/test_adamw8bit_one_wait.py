"""The 8-bit AdamW with one wait a step (engines/adamw8bit.py) against bitsandbytes' own: parameters, state, calls and errors are the same."""
from __future__ import annotations

import copy
import warnings

import pytest
import torch

bnb = pytest.importorskip("bitsandbytes")

from bitsandbytes import functional as F  # noqa: E402
from bitsandbytes.optim import GlobalOptimManager  # noqa: E402
from bitsandbytes.optim.optimizer import Optimizer8bit  # noqa: E402

from experts4bit_qlora.engines import adamw8bit  # noqa: E402

STEPS = 6
#: bf16 and fp32 tensors with 8-bit state, one under bitsandbytes' 4,096 elements (32-bit state), one whose size is no multiple of 256
SHAPES = [((64, 128), torch.bfloat16), ((64, 128), torch.float32), ((8, 8), torch.float32), ((67, 77), torch.bfloat16), ((5000,), torch.float32)]


def _params():
    make = torch.Generator().manual_seed(1)
    return [torch.nn.Parameter(torch.randn(shape, generator=make).to(dtype)) for shape, dtype in SHAPES]


def _groups(params):
    return [{"params": params[:2], "lr": 1e-2, "weight_decay": 0.1}, {"params": params[2:], "lr": 3e-3, "weight_decay": 0.0, "betas": (0.8, 0.95)}]


def _grads(params, step):
    """Gradients of a step; every step another tensor has none, and one is a transposed view."""
    make = torch.Generator().manual_seed(100 + step)
    for k, p in enumerate(params):
        g = torch.randn(p.shape, generator=make).to(p.dtype)
        p.grad = None if k == step % len(params) else g
    if params[1].grad is not None and step % 2:
        params[1].grad = params[1].grad.t().contiguous().t()


def _state(opt):
    return [{k: v.clone() if torch.is_tensor(v) else v for k, v in opt.state[p].items()} for g in opt.param_groups for p in g["params"]]


def _same(a, b):
    params = [[p for g in opt.param_groups for p in g["params"]] for opt in (a, b)]
    assert len(params[0]) == len(params[1]) and all(torch.equal(p, q) and p._version == q._version for p, q in zip(*params))
    for s, t in zip(_state(a), _state(b), strict=True):
        assert s.keys() == t.keys() and all(torch.equal(v, t[k]) if torch.is_tensor(v) else v == t[k] for k, v in s.items())


def _run(opt, params, steps=range(STEPS), switch=None):
    for step in steps:
        _grads(params, step)
        for group in opt.param_groups:
            group["lr"] *= 0.9
        if switch is not None:
            opt.one_wait = switch(step)
        opt.step()
        opt.zero_grad(set_to_none=True)
    return opt


def _pair(**kw):
    ours, theirs = _params(), _params()
    return (adamw8bit.AdamW8bit(_groups(ours), **kw), ours), (bnb.optim.AdamW8bit(_groups(theirs), **kw), theirs)


@pytest.fixture
def direct(monkeypatch):
    """Counts the tensors that go to the implementation directly."""
    real, calls = adamw8bit._kernel, []

    def kernel(device_type):
        found = real(device_type)
        assert found is not None, "this bitsandbytes has no implementation the step can call"
        return lambda *a: (calls.append(a), found(*a))[1]

    monkeypatch.setattr(adamw8bit, "_kernel", kernel)
    return calls


@pytest.mark.parametrize("switch", [None, lambda s: False, lambda s: s % 2 == 0, lambda s: s >= 3], ids=["on", "off", "in turn", "halfway"])
def test_same_bytes_as_bitsandbytes(direct, switch):
    (a, p), (b, q) = _pair()
    _same(_run(a, p, switch=switch), _run(b, q))
    assert bool(direct) == (switch is None or any(switch(s) for s in range(STEPS)))


def test_same_calls_in_the_same_order(direct, monkeypatch):
    (a, p), (b, q) = _pair()
    theirs, real = [], F.optimizer_update_8bit_blockwise
    monkeypatch.setattr(F, "optimizer_update_8bit_blockwise", lambda *args, **kw: (theirs.append((*args, *kw.values())), real(*args, **kw))[1])
    _run(b, q)
    outside = len(theirs)
    _run(a, p)
    of = {id(x): k for params in (p, q) for k, x in enumerate(params)}
    ours = [(of[id(c[2])], [x for x in c if not torch.is_tensor(x)]) for c in direct]
    contiguous = [(of[id(c[2])], [x for x in c if not torch.is_tensor(x)]) for c in theirs[:outside]]
    through = [(of[id(c[2])], [x for x in c if not torch.is_tensor(x)]) for c in theirs[outside:]]
    assert through and all(k == 1 for k, _ in through)                        # only the transposed gradient takes bitsandbytes' own way
    assert ours == [c for c in contiguous if c not in through] and len(ours) + len(through) == len(contiguous)


def test_one_wait_a_step_and_also_after_an_error(monkeypatch):
    waits = []
    monkeypatch.setattr(adamw8bit, "_wait", lambda devices: waits.append(set(devices)))
    (a, p), _ = _pair()
    _run(a, p)
    assert waits == [{torch.device("cpu")}] * STEPS
    _grads(p, 0)
    del a.state[p[3]]["absmax1"]
    with pytest.raises(KeyError):
        a.step()
    assert len(waits) == STEPS + 1


def test_the_wait_is_for_every_card_that_was_used(monkeypatch):
    seen = []
    monkeypatch.setattr(torch.cuda, "synchronize", seen.append)
    adamw8bit._wait([torch.device("cuda", 0), torch.device("cpu"), torch.device("cuda", 1)])
    assert seen == [torch.device("cuda", 0), torch.device("cuda", 1)]


def _lose(key):
    return lambda opt, p: opt.state[p].pop(key)


def _elsewhere(opt, p):
    opt.state[p]["absmax2"] = opt.state[p]["absmax2"].to("meta")


@pytest.mark.parametrize("harm", [_lose("absmax1"), _lose("state1"), _lose("state2"), _lose("step"), _elsewhere],
                         ids=["absmax1", "state1", "state2", "step", "device"])
def test_stops_at_the_same_tensor_with_the_same_error(harm):
    said = []
    pair = _pair()
    for opt, params in pair:
        _run(opt, params)
        _grads(params, 0)
        harm(opt, params[3])
        with pytest.raises((KeyError, RuntimeError)) as stop:
            opt.step()
        said.append((type(stop.value), str(stop.value)))
        opt.state[params[3]] = {k: v for k, v in opt.state[params[3]].items() if k == "step"}
    assert said[0] == said[1]
    _same(pair[0][0], pair[1][0])                                             # those before it are updated, those after it are not


@pytest.mark.parametrize("first,second", [("ours", "ours"), ("ours", "theirs"), ("theirs", "ours")])
def test_save_and_resume(first, second):
    make = {"ours": adamw8bit.AdamW8bit, "theirs": bnb.optim.AdamW8bit}
    whole = _params()
    straight = _run(bnb.optim.AdamW8bit(_groups(whole)), whole)
    params = _params()
    saved = copy.deepcopy(_run(make[first](_groups(params)), params, range(3)).state_dict())
    resumed = make[second](_groups(params))
    resumed.load_state_dict(saved)
    _same(_run(resumed, params, range(3, STEPS)), straight)


def test_a_parameters_own_settings_hold(direct):
    manager = GlobalOptimManager.get_instance()
    before = dict(manager.pid2config), dict(manager.index2config)
    try:
        (a, p), (b, q) = _pair()
        for params in (p, q):
            manager.pid2config[id(params[1])] = {"lr": 0.05, "weight_decay": 0.3}
        _same(_run(a, p), _run(b, q))
        assert {c[11] for c in direct if c[2] is p[1]} == {0.05} and 0.05 not in {c[11] for c in direct if c[2] is not p[1]}
    finally:
        manager.pid2config, manager.index2config = before


def test_settings_that_are_no_plain_numbers_go_bitsandbytes_way(direct):
    (a, p), (b, q) = _pair()
    for opt in (a, b):
        opt.param_groups[0]["lr"] = torch.tensor(1e-2)
    raised = []
    for opt, params in ((a, p), (b, q)):
        _grads(params, 2)
        try:
            opt.step()
            raised.append(None)
        except Exception as e:  # noqa: BLE001  (whatever bitsandbytes makes of it, both make the same)
            raised.append(type(e))
    assert raised[0] == raised[1] and not any(c[2] is p[0] or c[2] is p[1] for c in direct)
    _same(a, b)


def test_without_an_implementation_to_call_only_the_waits_change(monkeypatch):
    monkeypatch.setattr(adamw8bit, "_KERNELS", {})
    (a, p), (b, q) = _pair()
    _same(_run(a, p), _run(b, q))


def test_an_implementation_that_takes_something_else_is_not_called(monkeypatch):
    from bitsandbytes.backends.cpu import ops
    assert adamw8bit._kernel("cpu") is ops._optimizer_update_8bit_blockwise_cpu
    monkeypatch.setattr(ops, "_optimizer_update_8bit_blockwise_cpu", lambda optimizer_name, p, g: 1 / 0)
    assert adamw8bit._kernel("cpu") is None and adamw8bit._kernel("xpu") is None


def test_a_paged_optimizer_keeps_its_waits(monkeypatch):
    (a, p), _ = _pair()
    seen = []
    monkeypatch.setattr(Optimizer8bit, "step", lambda self, closure=None: seen.append(closure))
    a.is_paged = True
    a.step()
    a.is_paged, a.one_wait = False, False
    a.step("closure")
    assert seen == [None, "closure"]


@pytest.mark.parametrize("one_wait", [True, False])
def test_hooks_schedulers_and_closures_as_ever(one_wait):
    bnb.optim.AdamW8bit(_params())                                            # bitsandbytes' class has torch's hooks on its step by now
    (a, p), _ = _pair()
    a.one_wait, seen = one_wait, []
    a.register_step_pre_hook(lambda *_: seen.append("before"))
    a.register_step_post_hook(lambda *_: seen.append("after"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        schedule = torch.optim.lr_scheduler.LambdaLR(a, lambda s: 1 / (s + 1))
        _grads(p, 0)
        assert a.step(lambda: (seen.append("closure"), torch.is_grad_enabled())[1]) is True
        schedule.step()
    assert seen == ["before", "closure", "after"] and a.param_groups[0]["lr"] == pytest.approx(5e-3)
