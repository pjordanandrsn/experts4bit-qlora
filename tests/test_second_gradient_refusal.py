# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Second gradients through e4b's hand-written backwards (#2392): refused exactly where they would be wrong.

Every part is run beside a plain autograd form of the same function, for every choice of the inputs that need a gradient and for an
incoming gradient that carries a graph (a curved loss) or none (a linear one). With the refusal switched off, the second gradients are
right or wrong; with it on, the part must raise in the wrong cases and only there, when every such input is asked for. The compiled kernels need CUDA, so functions that write
outside autograd, as those do, stand in for them; everything else is the shipped code."""
import itertools
import sys
import types

import pytest
import torch
from torch.utils.checkpoint import checkpoint, noop_context_fn

from experts4bit_qlora.engines import ckpt_offload, dense_lora_fuse, down_skip, fast, hybrid_train, rmsnorm_train, rope_train

ROWS, HID, RANK = 40, 16, 3


def _rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed + sum(shape)))


def _launch(write):
    """A stand-in for a Triton launch, ``kernel[grid](*args, **constants)``: ``write`` fills its output outside autograd."""
    class Kernel:
        def __getitem__(self, grid):
            def run(*args, **constants):
                with torch.no_grad():
                    write(*args, **constants)
            return run
    return Kernel()


# --------------------------------------------------------------------------- #
# the parts: (the shipped function, the same function in plain autograd, its inputs, the module that refuses, what counts as right)
# --------------------------------------------------------------------------- #

def _rmsnorm(monkeypatch):
    weight, eps = _rand(HID, seed=1) + 2, 1e-6

    def forward(x, w, y, r, stride, n, eps, **_):
        r.copy_(torch.rsqrt(x.pow(2).mean(-1) + eps))
        y.copy_(x * r[:, None] * w)

    def backward(dy, x, w, r, dx, stride, n, **_):
        gw = dy * w
        dx.copy_(gw * r[:, None] - x * r[:, None] ** 3 * (gw * x).mean(-1, keepdim=True))
    monkeypatch.setattr(rmsnorm_train, "triton", types.SimpleNamespace(next_power_of_2=lambda n: n))
    monkeypatch.setattr(rmsnorm_train, "_rms_fwd_launch", _launch(forward))
    monkeypatch.setattr(rmsnorm_train, "_rms_bwd_launch", _launch(backward))
    return (lambda x: rmsnorm_train.rmsnorm_frozen(x, weight, eps),
            lambda x: weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps), [_rand(2, 5, HID)], rmsnorm_train, 1e-5)


def _rope(monkeypatch):
    cos, sin = _rand(2, 5, 8, seed=1), _rand(2, 5, 8, seed=2)

    def half(x):
        return torch.cat((-x[..., 4:], x[..., :4]), -1)

    def write(x, c, s, y, *_, BWD, **__):
        c, s = c[:, None], s[:, None]
        y.copy_(x * c - half(x * s) if BWD else x * c + half(x) * s)
    monkeypatch.setattr(rope_train, "_rope_launch", _launch(write))
    return (lambda q, k: rope_train.rope_qk(q, k, cos, sin),
            lambda q, k: tuple(x * cos[:, None] + half(x) * sin[:, None] for x in (q, k)),
            [_rand(2, 3, 5, 8), _rand(2, 1, 5, 8)], rope_train, 1e-5)


def _hybrid(which):
    def part(monkeypatch):
        import test_hybrid_token_gather as tg
        nf4, cpu = tg._kernels()

        def outside(f):
            def run(*args, **kwargs):
                with torch.no_grad():
                    return f(*args, **kwargs)
            return run
        for module, name in ((nf4, "nf4_grouped"), (cpu, "cpu_grouped")):
            for f in [f for f in vars(module) if f.startswith(("gem", "dgrad"))]:
                setattr(module, f, outside(getattr(module, f)))
            monkeypatch.setitem(sys.modules, name, module)
        st, masks = tg._state(torch.float32)
        k = 2
        flat = tg._routing("three_bus", k, masks, torch.Generator().manual_seed(3)).reshape(-1)
        plan = hybrid_train._make_plan(st, flat)
        assert [b["bus"] for b in plan.buses] == ["hot", "cold", "dram"]
        first = "dn" if which == "dn" else "gu"
        w = torch.empty(tg.E, *((tg.HID, tg.INTER) if which == "dn" else (2 * tg.INTER, tg.HID)))
        for mask, tier in (("hot", "h"), ("dram", "d"), ("cold", "c")):
            w[masks[mask]] = getattr(st, f"{tier}_{first}_p")
        rows = torch.arange(flat.numel()) // k if which == "tokens" else torch.arange(flat.numel())
        x = _rand(tg.TOKENS if which == "tokens" else flat.numel(), w.shape[2])
        shipped = ((lambda x: hybrid_train._HybridProjTokFn.apply(x, plan, k)) if which == "tokens" else
                   (lambda x: hybrid_train._HybridProjFn.apply(x, plan, which)))
        return shipped, lambda x: torch.einsum("roi,ri->ro", w[flat], x[rows]), [x], hybrid_train, 3e-2      # two buses run in bf16
    return part


def _adapters(n):
    def part(monkeypatch):
        ranks, outs = [2, 3][:n], [6, 4][:n]
        given = [_rand(7, HID), *(_rand(r, HID) for r in ranks), *(_rand(o, r) for o, r in zip(outs, ranks)), *(_rand(7, o) for o in outs)]

        def plain(x, *rest):
            return tuple(base + 1.7 * (x @ a.T) @ b.T for a, b, base in zip(rest[:n], rest[n:2 * n], rest[2 * n:]))
        return lambda x, *rest: dense_lora_fuse._FusedLoRA.apply(x, 1.7, n, *rest), plain, given, dense_lora_fuse, 1e-5
    return part


def _down_skip(chunked):
    def part(monkeypatch):
        w_down, k, order = _rand(HID, 8, seed=1), 2, torch.randperm(ROWS, generator=torch.Generator().manual_seed(4))
        if chunked:
            monkeypatch.setattr(fast, "COMBINE_CHUNK_MIN_BYTES", 0)
            monkeypatch.setattr(fast, "COMBINE_CHUNK_BYTES", 1)
        kernels = types.ModuleType("nf4_qlora")

        class FusedGroupedNf4:
            @staticmethod
            def backward(ctx, g):
                with torch.no_grad():
                    return (g @ w_down,)
        kernels.FusedGroupedNf4 = FusedGroupedNf4
        monkeypatch.setitem(sys.modules, "nf4_qlora", kernels)
        info = dict.fromkeys(("dgrad_kernel", "route", "weights_fn", "wshape", "sizes", "expert_ids"))

        def plain(x, delta, w):
            return torch.zeros(ROWS // k, HID).index_add(0, order // k, (x @ w_down.T + delta) * w[:, None])
        return (lambda x, delta, w: down_skip._DownSkipCombine.apply(x, delta, w, order, ROWS // k, k, torch.float32, info),
                plain, [_rand(ROWS, 8), _rand(ROWS, HID), _rand(ROWS).abs() + 0.5], down_skip, 1e-5)
    return part


PARTS = {"rmsnorm": _rmsnorm, "rope": _rope, "hybrid gate_up, from tokens": _hybrid("tokens"), "hybrid gate_up": _hybrid("gu"),
         "hybrid down": _hybrid("dn"), "dense adapters, gate and up": _adapters(2), "dense adapters, down": _adapters(1),
         "down skip": _down_skip(False), "down skip, chunked": _down_skip(True)}


# --------------------------------------------------------------------------- #
# refused exactly where wrong
# --------------------------------------------------------------------------- #

def _second(f, inputs, needs, curved):
    """The first gradients g of ``f``, and the gradients of sum(g ** 2) for its inputs and its incoming gradients."""
    inputs = [t.clone().requires_grad_(need) for t, need in zip(inputs, needs)]
    out = f(*inputs)
    out = out if isinstance(out, tuple) else (out,)
    given = [_rand(*o.shape, seed=9 + i).requires_grad_(c) for i, (o, c) in enumerate(zip(out, curved))]
    asked = [t for t in inputs if t.requires_grad]
    used = [(o, c) for o, c in zip(out, given) if o.requires_grad]                 # plain autograd leaves out an output nobody asked about
    first = torch.autograd.grad([o for o, _ in used], asked, [c for _, c in used], create_graph=True)
    total = sum((g ** 2).sum() for g in first)
    leaves = asked + [c for c in given if c.requires_grad]
    if not total.requires_grad:
        return [g.detach() for g in first], [torch.zeros_like(t) for t in leaves]
    second = torch.autograd.grad(total, leaves, allow_unused=True)
    return [g.detach() for g in first], [torch.zeros_like(t) if g is None else g for g, t in zip(second, leaves)]


def _off(got, want):
    """The largest error of any tensor, relative to its largest value; infinite where something stands for nothing."""
    got, want = [g.detach() for g in got], [w.detach() for w in want]
    return max(float((g - w).abs().max()) / float(w.abs().max()) if w.any() else float("inf") if g.any() else 0.0 for g, w in zip(got, want))


@pytest.mark.parametrize("name", PARTS)
def test_a_second_gradient_is_refused_exactly_where_it_would_be_wrong(monkeypatch, name):
    shipped, plain, inputs, module, bar = PARTS[name](monkeypatch)
    refuse, seen = module.refuse_second_gradient, {"refused": 0, "right": 0}
    outputs = len(o) if isinstance(o := plain(*inputs), tuple) else 1
    for needs in itertools.product((False, True), repeat=len(inputs)):
        if not any(needs):
            continue
        for curved in itertools.product((False, True), repeat=outputs):
            want_first, want = _second(plain, inputs, needs, curved)
            monkeypatch.setattr(module, "refuse_second_gradient", lambda *_: None)
            try:
                first, got = _second(shipped, inputs, needs, curved)
                assert _off(first, want_first) <= bar, (needs, curved)
                off = _off(got, want)
            except RuntimeError as e:                              # torch's own words, which name no way out
                assert "inplace operation" in str(e) or "in-place operation" in str(e)
                off = float("inf")
            assert off <= bar or off > 10 * bar, (needs, curved, off)          # nothing in between
            monkeypatch.setattr(module, "refuse_second_gradient", refuse)
            if off > bar:
                with pytest.raises(RuntimeError, match=r"create_graph=True is not supported by .*its second gradients would be wrong\. .*"
                                                       r"(disable_\w+\(model\)|without enable_hybrid_train)"):
                    _second(shipped, inputs, needs, curved)
                seen["refused"] += 1
            else:
                _second(shipped, inputs, needs, curved)
                seen["right"] += 1
    assert seen["refused"] and (seen["right"] or name == "rmsnorm"), seen          # RMSNorm's input gradient always reads its input


@pytest.mark.parametrize("name", PARTS)
def test_ordinary_training_asks_for_grad_mode_once_a_backward_and_nothing_else(monkeypatch, name):
    shipped, plain, inputs, module, bar = PARTS[name](monkeypatch)
    leaves = [t.clone().requires_grad_() for t in inputs]
    out = shipped(*leaves)
    out = out if isinstance(out, tuple) else (out,)
    given = [_rand(*o.shape, seed=9 + i).requires_grad_() for i, o in enumerate(out)]           # it may carry a graph: none is asked for
    asked, real = [], torch.is_grad_enabled

    def is_grad_enabled():
        if sys._getframe(1).f_globals["__name__"].startswith("experts4bit_qlora."):           # not the stand-in kernels' own
            asked.append(1)
        return real()
    monkeypatch.setattr(torch, "is_grad_enabled", is_grad_enabled)
    monkeypatch.setattr(module, "refuse_second_gradient", lambda *_: pytest.fail("refused in ordinary training"))
    got = torch.autograd.grad(out, leaves, given)
    monkeypatch.setattr(torch, "is_grad_enabled", real)
    assert len(asked) == 1
    assert _off(got, _second(plain, inputs, [True] * len(inputs), [False] * len(out))[0]) <= bar


# --------------------------------------------------------------------------- #
# the reentrant checkpoint: PyTorch's own second gradients are wrong through it, and grad mode is off in the layer's backward
# --------------------------------------------------------------------------- #

MODES = {"reentrant": ckpt_offload.reentrant_checkpoint, "inputs in host memory": ckpt_offload.offloaded_checkpoint}


def _torch_checkpoint(fn, *args, **kwargs):
    return checkpoint(fn, *args, use_reentrant=True, **kwargs)


def _backward(run, create_graph=False, **kwargs):
    """Two layers under ``run`` beside another graph: the leaves after ``backward``."""
    x, a = _rand(3, 4).requires_grad_(), _rand(4, 4, seed=1).requires_grad_()

    def layer(h, a):
        return torch.tanh(h) * torch.nn.functional.dropout(h @ a, 0.5)                   # the recompute must draw the same mask
    torch.manual_seed(0)
    h = run(layer, run(layer, x, a, **kwargs), a, **kwargs)
    ((h ** 2).sum() + (x ** 4).sum()).backward(create_graph=create_graph)
    return x, a


def _again(leaves):
    first = [t.grad for t in leaves]
    for t in leaves:
        t.grad = None
    sum((g ** 2).sum() for g in first if g.requires_grad).backward()
    return [torch.zeros_like(t) if t.grad is None else t.grad for t in leaves]


@pytest.mark.parametrize("mode", MODES)
def test_the_reentrant_checkpoint_refuses_a_second_gradient(mode):
    want = _again(_backward(lambda f, *args: f(*args), create_graph=True))
    assert _off(_again(_backward(_torch_checkpoint, create_graph=True)), want) > 0.05                     # PyTorch's: wrong in silence
    assert _off(_again(_backward(lambda f, *args: checkpoint(f, *args, use_reentrant=False), create_graph=True)), want) <= 1e-5
    with pytest.raises(RuntimeError, match=r"create_graph=True is not supported by the reentrant checkpoint: .*disable_fast_train\(model\)"):
        _backward(MODES[mode], create_graph=True)


@pytest.mark.parametrize("mode", MODES)
def test_the_reentrant_checkpoint_is_pytorchs_in_ordinary_training(mode):
    kept, redrawn = ([t.grad for t in _backward(_torch_checkpoint, preserve_rng_state=p)] for p in (True, False))
    assert not torch.equal(kept[1], redrawn[1])                                     # without the state the recompute draws another mask
    for want, kwargs in ((kept, {}), (kept, {"preserve_rng_state": True}), (redrawn, {"preserve_rng_state": False})):
        assert all(torch.equal(t.grad, w) for t, w in zip(_backward(MODES[mode], **kwargs), want)), kwargs
    x = _rand(3, 4).requires_grad_()
    outs = MODES[mode](torch.sin, x), _torch_checkpoint(torch.sin, x)
    ours, theirs = (y.grad_fn for y in outs)
    assert vars(ours).keys() == vars(theirs).keys() and len(ours.saved_tensors) == len(theirs.saved_tensors) == 1      # it holds no more


@pytest.mark.parametrize("mode", MODES)
def test_the_reentrant_checkpoint_takes_the_arguments_pytorchs_takes(mode):
    x = _rand(3, 4).requires_grad_()
    given = [{"determinism_check": "none"}, {"debug": False}, {"context_fn": noop_context_fn}, {"early_stop": False}, {"debug": True},
             {"context_fn": lambda: noop_context_fn()}, {"other": 1}, {"respect_saved_tensors_hooks": None},
             {"respect_saved_tensors_hooks": True}]

    def answer(run, kwargs):
        try:
            return run(torch.sin, x, **kwargs).tolist()
        except ValueError as e:
            return str(e)
    want = [answer(_torch_checkpoint, kwargs) for kwargs in given]                       # some depend on the version: early_stop, the hooks
    assert want[:3] == [torch.sin(x).tolist()] * 3 and all(isinstance(w, str) for w in want[4:7])
    assert [answer(MODES[mode], kwargs) for kwargs in given] == want
    assert MODES[mode](torch.sin, x, use_reentrant=False).grad_fn.name() == MODES[mode](torch.sin, x).grad_fn.name()      # as before


@pytest.mark.parametrize("run", [*MODES.values(), _torch_checkpoint], ids=[*MODES, "PyTorch's"])
def test_a_compiled_caller_leaves_the_checkpointed_layer_outside_the_compiler(run):
    traced = []

    def layer(h, a):
        traced.append(torch.compiler.is_compiling())
        return torch.tanh(h @ a)
    x, a = _rand(3, 4).requires_grad_(), _rand(4, 4, seed=1).requires_grad_()
    torch.compile(lambda x, a: (run(layer, x, a) ** 2).sum(), backend="eager")(x, a).backward()
    assert traced == [False, False]                                                                         # the forward and the recompute


# --------------------------------------------------------------------------- #
# the ways out that the messages name
# --------------------------------------------------------------------------- #

def test_the_norm_and_the_rotary_go_back_to_a_forward_with_right_second_gradients(monkeypatch):
    import test_rmsnorm_train
    import test_rope_train
    _, plain, inputs, _, bar = _rmsnorm(monkeypatch)
    norm = test_rmsnorm_train.FakeRMSNorm(HID)
    norm.weight = torch.nn.Parameter((_rand(HID, seed=1) + 2).bfloat16(), requires_grad=False)
    assert rmsnorm_train.enable_fused_rmsnorm_train(norm) == 1 and "forward" in norm.__dict__
    assert rmsnorm_train.disable_fused_rmsnorm_train(norm) == 1 and "forward" not in norm.__dict__
    norm.weight.data = _rand(HID, seed=1) + 2
    assert _off(_second(norm, inputs, [True], [True])[1], _second(plain, inputs, [True], [True])[1]) <= bar

    _, plain, inputs, _, bar = _rope(monkeypatch)
    monkeypatch.setattr(rope_train, "triton", types.SimpleNamespace())
    model, modeling = test_rope_train._fake_model()
    try:
        assert rope_train.enable_fused_rope(model) == 1 and modeling.apply_rotary_pos_emb is not test_rope_train.hf_apply
        assert rope_train.disable_fused_rope(model) == 1
        own = modeling.apply_rotary_pos_emb
    finally:
        sys.modules.pop(modeling.__name__, None)
    cos, sin = _rand(2, 5, 8, seed=1), _rand(2, 5, 8, seed=2)
    got, want = (_second(f, inputs, [True, True], [True, True])[1] for f in (lambda q, k: own(q, k, cos, sin), plain))
    assert _off(got, want) <= bar


def test_the_dense_adapters_go_back_to_pefts_path():
    td = pytest.importorskip("test_dense_lora_fuse")
    never, model = td._model(), td._model()

    def second(m):
        x = td._x().requires_grad_()
        leaves = [x, *(p for p in m.parameters() if p.requires_grad)]
        first = torch.autograd.grad((m(x).float() ** 2).sum(), leaves, create_graph=True)
        return torch.autograd.grad(sum((g.float() ** 2).sum() for g in first), leaves)
    assert dense_lora_fuse.enable_dense_mlp_lora_fuse(model, base_ok=td.LINEAR) == 6
    with pytest.raises(RuntimeError, match=r"the fused dense MLP adapters.*disable_dense_mlp_lora_fuse\(model\)"):
        second(model)
    assert dense_lora_fuse.disable_dense_mlp_lora_fuse(model) == 2
    for got, want in zip(second(model), second(never)):
        assert got.any() and torch.equal(got, want)


@pytest.fixture
def moe(monkeypatch, tmp_path):
    """A tiny Qwen3-MoE with NF4 experts and adapters, trained through ``enable_fast_train`` (stand-in kernels, see test_down_skip.py)."""
    td = pytest.importorskip("test_down_skip")
    for name, module in zip(("nf4_qlora", "nf4_route"), td._stub_modules()):
        monkeypatch.setitem(sys.modules, name, module)
    for var in ("E4B_FUSED_ROPE", "E4B_FUSED_RMSNORM", "E4B_TRAIN_FUSE_QKV", "E4B_CHUNKED_LM_LOSS", "E4B_ONE_NODE_LOSS"):
        monkeypatch.setenv(var, "0")                       # each refuses by itself; the loss would before the checkpoint can
    monkeypatch.delenv("E4B_CKPT_OFFLOAD", raising=False)
    td._qwen3_moe_checkpoint(str(tmp_path))

    def load():
        model = td._load(str(tmp_path), offload=False)
        model.set_attn_implementation("eager")             # PyTorch's own fused attention has no second gradient, and says so
        return model
    return load, td._batches()[0]


def _model_second(model, batch):
    leaves = [p for p in model.parameters() if p.requires_grad]
    first = torch.autograd.grad(model(**batch).loss, leaves, create_graph=True)
    return torch.autograd.grad(sum((g ** 2).sum() for g in first), leaves)


def test_under_the_default_the_loss_refuses_first_and_names_the_same_way_out(monkeypatch, moe):
    load, batch = moe
    monkeypatch.delenv("E4B_ONE_NODE_LOSS")
    model = load()
    with pytest.raises(RuntimeError, match=r"the one-node loss: .*disable_fast_train\(model\)"):
        model(**batch).loss.backward(create_graph=True)
    assert fast.disable_fast_train(model) == len(model.model.layers)
    model.zero_grad()
    assert any(g.any() for g in _model_second(model, batch))


def test_the_experts_own_forward_has_the_second_gradients_autograd_has(monkeypatch, moe):
    """The way out of hybrid training and of everything ``enable_fast_train`` switches on. Its frozen projection has a hand-written
    backward too; here it is held against autograd's own through the decoded weights."""
    from experts4bit_qlora._vendor import experts
    load, batch = moe
    model = load()
    assert all(layer._gradient_checkpointing_func is ckpt_offload.reentrant_checkpoint for layer in model.model.layers)       # the default
    with pytest.raises(RuntimeError, match=r"the reentrant checkpoint: .*disable_fast_train\(model\)"):
        model(**batch).loss.backward(create_graph=True)
    assert fast.disable_fast_train(model) == len(model.model.layers)
    ckpt_offload.enable_checkpoint_offload(model, mode="reentrant")                                         # the checkpoint by itself
    assert fast.disable_fast_train(model) == 0
    with pytest.raises(RuntimeError, match=r"the reentrant checkpoint: .*disable_checkpoint_offload\(model\)"):
        model(**batch).loss.backward(create_graph=True)
    assert ckpt_offload.disable_checkpoint_offload(model) == len(model.model.layers)
    model.zero_grad()
    got = _model_second(model, batch)
    calls = []

    def by_autograd(x, dequant):
        calls.append(1)
        return torch.nn.functional.linear(x, dequant())
    monkeypatch.setattr(experts._FrozenLinearRecomputeBackward, "apply", by_autograd)
    want = _model_second(model, batch)
    assert calls and any(g.any() for g in want) and _off(got, want) <= 1e-4
