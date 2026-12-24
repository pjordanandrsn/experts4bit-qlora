# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Shared route plans: ``layer_major_step(..., route_group=g)`` (engines/layer_major.py, module docstring).

The shipped path on a CPU: a tiny Qwen3-MoE with NF4 experts under ``ExpertsLoRA`` (nonzero ``lora_B``), through
``enable_fast_train`` -> ``fused_experts_train_forward`` -> ``ckpt_offload.reentrant_checkpoint``, offloaded and resident,
over the CPU stand-in kernel package of ``tests/test_down_skip.py`` (its frozen product rounds in bf16, and its route
depends on how many experts a call carries, so a merged dispatch would show). What is pinned:

- losses and every gradient are ``torch.equal`` to ``route_group=1``'s, alone and with ``E4B_ROUTE_PLAN_REUSE=1``,
  ``E4B_DOWN_SKIP=1``, the fp32 router, on a second accumulation into live gradients, and for a short last group;
- the kernels receive the same calls, in the same order, with the same bytes: same operands, sizes and expert ids;
- the host reads: ``ceil(M / g)`` a layer in the forward in place of ``M``, and the recompute's unchanged;
- a merged build is each micro-batch's own plan, value for value;
- the default never enters any of it;
- the refusals, the guard and the no-op warning;
- mutants go red: a plan cut at the wrong offset, a routing key that forgets the micro-batch, the graph built outside the
  checkpoint.
"""
import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")
pytest.importorskip("safetensors")

import test_down_skip as tds  # noqa: E402
from test_down_skip import _env, _the_synchronous_staging_path, ckpt  # noqa: E402,F401  (fixtures)
from test_layer_major_xmb import RowBlock, _tiny  # noqa: E402
from test_layer_major_xmb import _batches as _plain_batches  # noqa: E402

from experts4bit_qlora.engines import down_skip, fast, fp32_router, route_plan  # noqa: E402
from experts4bit_qlora.engines import layer_major as lm  # noqa: E402
from experts4bit_qlora.engines.layer_major import LayerMajorDriftError, layer_major_step  # noqa: E402

M, N_LAYERS, WEIGHTS = tds.M, tds.N_LAYERS, tds.WEIGHTS


def _step(model, zero=True, **kw):
    if zero:
        model.zero_grad(set_to_none=True)
    losses = layer_major_step(model, tds._batches(), WEIGHTS, **kw)
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    assert sum("lora_A" in n for n in grads) and all(g.abs().sum() > 0 for n, g in grads.items() if "experts" in n)
    return [x.clone() for x in losses], grads


@pytest.fixture
def reads(monkeypatch):
    """The rows of every ``_group_by_expert`` call: each is one device-to-host read on a card."""
    log, real = [], fast._group_by_expert

    def counted(flat, n):
        log.append((flat.numel(), n, torch.is_grad_enabled()))
        return real(flat, n)
    monkeypatch.setattr(fast, "_group_by_expert", counted)
    return log


@pytest.fixture
def kernel_calls(monkeypatch):
    """Every frozen-product and adapter-delta call the step makes: its operand's bytes, sizes and expert ids, in order."""
    import sys
    log, q = [], sys.modules["nf4_qlora"]
    for name in ("gemm_4bit_grouped_train", "lora_delta_grouped"):
        real = getattr(q, name)

        def spy(a_cat, x, y, sizes, ids, *a, _real=real, _name=name, **kw):
            log.append((_name, torch.is_grad_enabled(), a_cat.detach().clone(), list(sizes), list(ids)))
            return _real(a_cat, x, y, sizes, ids, *a, **kw)
        monkeypatch.setattr(q, name, spy)
        monkeypatch.setitem(q.fused_grouped_lora.__globals__, name, spy)
    return log


# ------------------------------------------------------------------------------------------------- the same bytes --

@pytest.mark.parametrize("offload", [True, False], ids=["offloaded", "resident"])
@pytest.mark.parametrize("g", [2, M])
@pytest.mark.parametrize("opts", [(), ("reuse",), ("reuse", "skip"), ("fp32",)], ids="+".join)
def test_losses_and_gradients_are_route_group_ones_bytes(ckpt, monkeypatch, reads, opts, g, offload):  # noqa: F811
    if "reuse" in opts:
        monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "1")
    if "skip" in opts:
        monkeypatch.setenv("E4B_DOWN_SKIP", "1")
    model = tds._load(ckpt, offload=offload)
    if "fp32" in opts:
        assert fp32_router.enable_fp32_router(model)
    _step(model), _step(model, route_group=g)                        # each path's first step runs its guard
    down_skip.reset_down_skip(probes=False)
    reads.clear()
    want = _step(model)
    recomputes = 0 if "reuse" in opts else N_LAYERS * M
    assert len(reads) == N_LAYERS * M + recomputes
    reads.clear()
    route_plan.reset_route_plan_reuse()
    down_skip.reset_down_skip(probes=False)
    got = _step(model, route_group=g)
    tds._same_bytes(got, want)
    groups = -(-M // g)
    assert len(reads) == N_LAYERS * groups + recomputes              # the forward's reads only: one a group
    alone = sum(1 for j in range(0, M, g) if min(g, M - j) == 1)     # a last group of one builds its own
    assert route_plan.SHARED_STATS == {"builds": N_LAYERS * (groups - alone), "plans": N_LAYERS * (M - alone)}
    if "reuse" in opts:
        assert route_plan.STATS["reused"] == N_LAYERS * M and route_plan.live_plan_count() == 0
    if "skip" in opts:
        assert down_skip.STATS["skipped"] == N_LAYERS * M


def test_the_kernels_get_the_same_calls(ckpt, kernel_calls):  # noqa: F811
    """Not only the same result: the same products. Every frozen and adapter call of the forward, and of the recompute,
    has the operand bytes, the row counts and the expert ids it has at ``route_group=1``, in that order."""
    model = tds._load(ckpt)
    _step(model), _step(model, route_group=M)
    kernel_calls.clear()
    _step(model)
    want = list(kernel_calls)
    kernel_calls.clear()
    _step(model, route_group=M)
    assert len(want) == len(kernel_calls) == 2 * 2 * 2 * N_LAYERS * M     # two projections, two kernels, forward and recompute
    for a, b in zip(kernel_calls, want):
        assert a[:2] == b[:2] and a[3:] == b[3:] and torch.equal(a[2], b[2])
    _step(model, moe_group=M)
    kernel_calls.clear()
    _step(model, moe_group=M)
    assert len(kernel_calls) == 2 * 2 * 2 * N_LAYERS                      # the control: moe_group merges them


def test_a_second_step_into_live_gradients_is_the_same_bytes(ckpt):  # noqa: F811
    """Each micro-batch keeps its own checkpoint, so gradients already in ``.grad`` are added to in ``route_group=1``'s
    order too (one checkpoint over the group would sum the group's partials first)."""
    model = tds._load(ckpt)
    _step(model), _step(model, route_group=M)
    _step(model)
    want = _step(model, zero=False)
    _step(model)
    tds._same_bytes(_step(model, zero=False, route_group=M), want)


@pytest.mark.parametrize("opts", [(), ("reuse",)], ids="+".join)
def test_backward_prefetch_at_its_default_copies_the_same_layers(ckpt, monkeypatch, opts):  # noqa: F811
    """Backward prefetch as it ships (on; this file's fixture sets it off elsewhere): the same host-to-device copies, of the
    same layers in the same order, forward and backward. The index cache's default: tests/test_route_group_index_cache.py."""
    from experts4bit_qlora.engines import offload
    monkeypatch.delenv("E4B_BACKWARD_PREFETCH")
    copies, real = [], offload._ExpertOffload._copy_home_to_device

    def copied(self, policy="sync"):
        copies.append((id(self), policy, torch.is_grad_enabled()))
        return real(self, policy)
    monkeypatch.setattr(offload._ExpertOffload, "_copy_home_to_device", copied)
    if opts:
        monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "1")
    model = tds._load(ckpt)
    _step(model), _step(model, route_group=M)
    offload.reset_backward_prefetch_stats(), copies.clear()
    want, one, plain = _step(model), dict(offload.BPF_STATS), list(copies)
    offload.reset_backward_prefetch_stats(), copies.clear()
    tds._same_bytes(_step(model, route_group=M), want)
    assert dict(offload.BPF_STATS) == one and one["consumed"] > 0
    assert copies == plain and {grad for *_, grad in plain} == {False, True}


@pytest.mark.parametrize("reuse", [False, True])
def test_a_backward_on_another_thread_is_the_same_bytes(ckpt, monkeypatch, reads, reuse):  # noqa: F811
    """On a card the engine runs the backward, and so every recompute, on the device's thread; a CPU's runs on the caller's.
    The share is the forward thread's own state, so the recompute must build or reuse its plans without it."""
    import threading
    if reuse:
        monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "1")
    model = tds._load(ckpt)
    _step(model), _step(model, route_group=M)
    want, real, ran = _step(model), torch.Tensor.backward, []

    def on_a_thread(self, *a, **kw):
        def run():
            try:
                ran.append(real(self, *a, **kw))
            except BaseException as e:                                # the thread's own; raised again below
                ran.append(e)
        t = threading.Thread(target=run)
        t.start()
        t.join()
        if isinstance(ran[-1], BaseException):
            raise ran[-1]
    monkeypatch.setattr(torch.Tensor, "backward", on_a_thread)
    reads.clear()
    route_plan.reset_route_plan_reuse()
    tds._same_bytes(_step(model, route_group=M), want)
    assert ran == [None] and len(reads) == N_LAYERS + (0 if reuse else N_LAYERS * M)
    assert route_plan.SHARED_STATS == {"builds": N_LAYERS, "plans": N_LAYERS * M} and route_plan.live_plan_count() == 0


@pytest.mark.parametrize("family", ["qwen3", "olmoe", "mixtral"])
@pytest.mark.parametrize("kind", ["reentrant", "nockpt"])
def test_other_families_and_no_checkpoint(family, kind):
    """The transformers blocks themselves (their own expert loop, so no plan to share: the warning), in bf16: the split is
    the model's bytes for every class it supports, under torch's reentrant checkpoint and without one."""
    import test_layer_major_xmb as xmb
    model = {"qwen3": lambda: tr.Qwen3MoeForCausalLM(xmb._config()), "olmoe": xmb._olmoe, "mixtral": xmb._mixtral}[family]()
    model = xmb._train_mode(model.to(torch.bfloat16), kind)
    batches = _plain_batches(device="cpu")
    want = layer_major_step(model, batches, WEIGHTS, handles=[])
    grads = xmb._grads(model)
    model.zero_grad(set_to_none=True)
    with pytest.warns(RuntimeWarning, match="shared no dispatch plan"):
        got = layer_major_step(model, batches, WEIGHTS, handles=[], route_group=M)
    tds._same_bytes((got, xmb._grads(model)), (want, grads))
    assert model in lm._ROUTE_VERIFIED


# ------------------------------------------------------------------------------------------------ the merged build --

@pytest.mark.parametrize("legacy", [False, True])
def test_a_merged_build_is_each_plan_value_for_value(monkeypatch, reads, legacy):
    if legacy:
        monkeypatch.setenv("E4B_GROUPING", "legacy")
    gen, n_exp, k = torch.Generator().manual_seed(1), 16, 4
    idx = [torch.randint(lo, hi, (t, k), generator=gen) for t, lo, hi in ((37, 0, 16), (5, 3, 4), (1, 15, 16), (64, 0, 9))]
    want = [fast._dispatch_plan(i, k, n_exp) for i in idx]
    reads.clear()
    with route_plan.shared_builds(idx):
        got = {m: route_plan.dispatch_plan(idx[m], n_exp, lambda m=m: fast._dispatch_plan(idx[m], k, n_exp)) for m in (2, 0, 3, 1)}
        assert len(reads) == 1
        again = route_plan.dispatch_plan(idx[0], n_exp, lambda: "own")            # taken once: a second ask builds its own
        other = route_plan.dispatch_plan(idx[0].clone(), n_exp, lambda: "own")    # equal values, another tensor
    assert again == other == "own" and route_plan.SHARED_STATS == {"builds": 1, "plans": 4}
    for m, (order, rows, sizes, ids) in enumerate(want):
        assert torch.equal(got[m][0], order) and torch.equal(got[m][1], rows) and got[m][0].dtype == order.dtype
        assert got[m][2:] == (sizes, ids)
    assert route_plan.dispatch_plan(idx[0], n_exp, lambda: "own") == "own"        # outside the block


def test_a_block_that_asks_for_nothing_reads_nothing(reads):
    a, b = torch.zeros(3, 2, dtype=torch.int64), torch.zeros(4, 2, dtype=torch.int64)
    with route_plan.shared_builds([a, b]):
        with pytest.raises(RuntimeError, match="already inside"):
            with route_plan.shared_builds([a, b]):
                pass
    for unlike in ([a], [a, torch.zeros(3, 4, dtype=torch.int64)]):
        with route_plan.shared_builds(unlike):
            assert route_plan.dispatch_plan(a, 8, lambda: "own") == "own"
    assert not reads and route_plan.SHARED_STATS == {"builds": 0, "plans": 0}


# --------------------------------------------------------------------------------------------- the default, refusals --

def test_the_default_never_enters_it(ckpt, monkeypatch):  # noqa: F811
    model = tds._load(ckpt)
    want = _step(model)

    def no(*a, **k):
        raise AssertionError("route_group=1 entered the shared pass")
    for owner, name in ((lm, "_shared_routes"), (lm, "shared_builds"), (lm, "_checkpoint_answered"), (route_plan, "_Shared")):
        monkeypatch.setattr(owner, name, no)
    tds._same_bytes(_step(model), want)
    tds._same_bytes(_step(model, route_group=1), want)
    _step(model, moe_group=2)
    assert route_plan.SHARED_STATS == {"builds": 0, "plans": 0} and model not in lm._ROUTE_VERIFIED


def test_refusals(monkeypatch):
    model, batches = _tiny(), _plain_batches()
    for bad, err in ((0, ValueError), (M + 1, ValueError), (True, TypeError), (2.0, TypeError)):
        with pytest.raises(err, match="route_group"):
            layer_major_step(model, batches, WEIGHTS, handles=[], route_group=bad)
    with pytest.raises(ValueError, match="set one of them"):
        layer_major_step(model, batches, WEIGHTS, handles=[], route_group=2, moe_group=2)
    whole = _tiny(row_block=True)
    assert isinstance(whole.model.layers[0].mlp, RowBlock)
    with pytest.raises(NotImplementedError, match="holds its expert stack itself"):
        layer_major_step(whole, batches, WEIGHTS, handles=[], route_group=2)
    handle = model.model.layers[1].mlp.register_forward_hook(lambda *a: None)
    with pytest.raises(NotImplementedError, match="route_group > 1 with forward hooks"):
        layer_major_step(model, batches, WEIGHTS, handles=[], route_group=2)
    handle.remove()
    hf = _tiny(kind="nonreentrant")
    layer = hf.model.layers[0]
    own = layer._gradient_checkpointing_func
    with pytest.raises(NotImplementedError, match="not reentrant"):
        layer_major_step(hf, batches, WEIGHTS, handles=[], route_group=2)
    assert layer.gradient_checkpointing is True and layer._gradient_checkpointing_func is own
    assert not isinstance(layer.mlp.experts, lm._DeferredExperts)
    assert getattr(route_plan._TLS, "shared", None) is None
    for m in (model, whole, hf):
        assert all(p.grad is None for p in m.parameters())


def test_a_verified_model_still_checks_the_split(monkeypatch):
    """A block that does more than hand its experts' output back is refused on the first ``route_group > 1`` step, before any
    backward, though the model passed ``route_group=1``'s guard."""
    model = _tiny()
    cls = type(model.model.layers[0].mlp)
    real = cls.forward
    monkeypatch.setattr(cls, "forward", lambda self, x: real(self, x) * 0.5)
    layer_major_step(model, _plain_batches(), WEIGHTS, handles=[])
    model.zero_grad(set_to_none=True)
    with pytest.raises(LayerMajorDriftError, match="route_group's split"):
        layer_major_step(model, _plain_batches(), WEIGHTS, handles=[], route_group=2)
    assert all(p.grad is None for p in model.parameters()) and model not in lm._ROUTE_VERIFIED


# --------------------------------------------------------------------------------------------------------- mutants --

def _mutant(monkeypatch, owner, name, old, new):
    """``owner.name`` with ``old`` replaced by ``new`` in its source, once."""
    import inspect
    import sys
    import textwrap
    src = textwrap.dedent(inspect.getsource(getattr(owner, name)))
    assert src.count(old) == 1, (name, old)
    mod = sys.modules[getattr(owner, "__module__", None) or owner.__name__]
    ns = {}
    exec("from __future__ import annotations\n" + src.replace(old, new), mod.__dict__, ns)
    monkeypatch.setattr(owner, name, ns[name])


@pytest.mark.parametrize("owner,name,old,new", [
    (route_plan._Shared, "_build", "idx.to(torch.int64) + m * experts", "idx.to(torch.int64)"),
    (route_plan._Shared, "_build", "- t0 * k, token_rows", ", token_rows"),
    (route_plan._Shared, "_build", "(t0 + t) * k] - t0,", "(t0 + t) * k],"),
    (route_plan._Shared, "take", "idx is top_k_index", "idx is not top_k_index"),
    (lm, "_shared_routes", "for m, s in enumerate(group)]", "for m, s in reversed(list(enumerate(group)))][::-1]"),
    (lm, "_shared_routes", "return mid + experts", "return mid + 0 * experts"),
    (lm, "_checkpoint_answered", "return run(*a, **k)", "return first()"),
], ids=["key-forgets-the-micro-batch", "order-offset", "token-offset", "plan-of-another", "reversed-backward", "no-experts",
        "recompute-answered"])
def test_mutants_go_red(ckpt, monkeypatch, owner, name, old, new):  # noqa: F811
    model = tds._load(ckpt)
    _step(model)
    want = _step(model)
    _mutant(monkeypatch, owner, name, old, new)
    with pytest.raises(Exception):  # noqa: B017  (a refusal, a crash or other bytes: anything but the same bytes)
        tds._same_bytes(_step(model, route_group=M), want)
