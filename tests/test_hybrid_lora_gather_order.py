# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The hybrid lane's expert LoRA picks out the routed rows first, then scales and casts them. CPU only.

``hybrid_train._lora_delta`` pads every routed expert to the busiest one. It used to scale and cast that whole
``[g, maxn, out]`` block and read the routed rows out of the result; now the rows leave the block first. Both steps are
elementwise, so nothing else may change: every comparison here is of bytes, signed zeros included, between the shipped
function and the body it replaced (:func:`_scale_then_gather`), for outputs and for every gradient.

The byte tests cannot see WHICH order ran, which is the point of them; the last test reads the operations.
"""
import pytest
import torch
from test_hybrid_token_gather import (E, HID, TOKENS, _adapters, _bytes_equal, _params, _routing, _state,  # noqa: F401
                                      kernels)
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint

from experts4bit_qlora.engines import hybrid_train as ht
from experts4bit_qlora.engines.batched import _GatherTokenRows

N, IN, OUT, R, K = 12, 40, 56, 4, 2
DTYPES = (torch.bfloat16, torch.float16, torch.float32)
SCALES = (1, 1.0, 2.0, 1.5, 32 / 3)
GATHERS = ("rows", "tokens")
ROUTES = ("balanced", "skewed", "one_expert", "one_row_each", "every_expert")


def _scale_then_gather(x_rows, flat, lora_A, lora_B, scaling, token_k=0):
    """The body ``_lora_delta`` replaced: the padded block scaled and cast whole, then indexed. The two products and the
    scale are written out here: through the shipped helpers, a fault inside one would change both sides alike."""
    order = torch.argsort(flat)
    sf = flat.index_select(0, order)
    uniq, counts = torch.unique_consecutive(sf, return_counts=True)
    maxn = int(counts.max())
    g = uniq.numel()
    xs = _GatherTokenRows.apply(x_rows, order, token_k) if token_k else x_rows.index_select(0, order)
    x_pad = x_rows.new_zeros(g, maxn, x_rows.shape[-1])
    starts = torch.cumsum(torch.tensor([0] + counts.tolist()[:-1]), 0)
    seg = torch.repeat_interleave(torch.arange(g), counts)
    off = torch.arange(sf.numel()) - starts.index_select(0, seg)
    x_pad[seg, off] = xs
    A, B = lora_A[uniq], lora_B[uniq]
    block = torch.bmm(torch.bmm(x_pad.to(A.dtype), A.transpose(1, 2)), B.transpose(1, 2))
    ds = (scaling * block).to(x_pad.dtype)[seg, off]
    d = torch.empty_like(ds)
    d.index_copy_(0, order, ds)
    return d


def _route(kind):
    """``[tokens, K]`` expert ids. All but the last leave experts with no row."""
    g = torch.Generator().manual_seed(4)
    if kind == "one_expert":
        return torch.full((9, K), 7)
    if kind == "one_row_each":
        return torch.randperm(N, generator=g)[:10].view(5, K)
    p = torch.ones(N)
    if kind == "skewed":                    # expert 3 is in every token: the block is mostly padding
        idx = torch.multinomial(p, 40, replacement=True, generator=g).view(40, 1) % 3
        return torch.cat([torch.full((40, 1), 3), idx + 8], 1)
    if kind == "balanced":
        p[[0, 5, 11]] = 0
    idx = torch.multinomial(p.expand(30, N), K, generator=g)
    if kind == "every_expert":
        idx[:N // K] = torch.arange(N).view(-1, K)
    return idx


def _delta(fn, cd, ad, scale, kind, gather, b_zero=False):
    """``[output, input gradient, A gradient, B gradient]`` of one delta."""
    g = torch.Generator().manual_seed(9)
    idx = _route(kind)
    A = torch.randn(N, R, IN, generator=g).to(ad).requires_grad_()
    B = (torch.zeros(N, OUT, R) if b_zero else torch.randn(N, OUT, R, generator=g)).to(ad).requires_grad_()
    n = idx.shape[0] if gather == "tokens" else idx.numel()
    x = torch.randn(n, IN, generator=g).to(cd).requires_grad_()
    d = fn(x, idx.reshape(-1), A, B, scale, token_k=K if gather == "tokens" else 0)
    d.backward(torch.randn(d.shape, generator=g).to(cd))
    return [d.detach(), x.grad, A.grad, B.grad]


def _check_same(cd, ad, scale, kind, gather, **kw):
    got, want = (_delta(f, cd, ad, scale, kind, gather, **kw) for f in (ht._lora_delta, _scale_then_gather))
    assert got[0].dtype == cd
    for name, a, b in zip(("output", "input grad", "A grad", "B grad"), got, want):
        assert a.isfinite().all() and (kw or a.count_nonzero()), f"{name}: a vacuous comparison"
        assert _bytes_equal(a, b), f"{name} differs"


@pytest.mark.parametrize("cd", DTYPES, ids=str)
@pytest.mark.parametrize("ad", DTYPES, ids=lambda d: f"adapter-{d}")
@pytest.mark.parametrize("scale", SCALES, ids=lambda s: f"{type(s).__name__}{s:.4g}")
def test_the_delta_and_its_gradients_are_the_same_bytes(cd, ad, scale):
    for kind in ROUTES:
        for gather in GATHERS:
            _check_same(cd, ad, scale, kind, gather)


@pytest.mark.parametrize("cd", DTYPES, ids=str)
def test_at_the_first_step_b_is_zero(cd):
    """A fresh adapter: the delta and A's gradient are zeros, and a zero has a sign."""
    for kind in ROUTES:
        for gather in GATHERS:
            _check_same(cd, torch.float32, 2.0, kind, gather, b_zero=True)


def _forward(st, masks, cd, kind, gather, scale, skew):
    """``_train_forward`` recomputed under a checkpoint, as training runs it: output and every gradient."""
    g = torch.Generator().manual_seed(11)
    lora = _adapters(g)
    lora.scaling = scale
    idx = _routing(kind, 2, masks, g)
    if skew:
        idx[:, 0] = idx[0, 0]
    x = torch.randn(TOKENS, HID, generator=g).to(cd).requires_grad_()
    w = torch.rand(TOKENS, 2, generator=g).to(cd).requires_grad_()
    out = checkpoint(ht._train_forward, st, lora, x, idx, w, gather, use_reentrant=False)
    out.backward(torch.randn(out.shape, generator=g).to(cd))
    return [out.detach(), x.grad, w.grad] + [p.grad for p in _params(lora)]


@pytest.mark.parametrize("gather", GATHERS)
@pytest.mark.parametrize("cd", DTYPES, ids=str)
def test_the_training_forward_is_the_same_bytes(kernels, monkeypatch, cd, gather):  # noqa: F811
    """The whole expert MLP over stand-in kernels: gate-and-up, the GLU, down, the routing weights."""
    st, masks = _state(cd)
    for kind, scale, skew in (("three_bus", 1.5, False), ("three_bus", 2.0, True), ("no_dram_rows", 1.5, True),
                              ("cold_only", 1, False)):
        got = _forward(st, masks, cd, kind, gather, scale, skew)
        with monkeypatch.context() as mp:
            mp.setattr(ht, "_lora_delta", _scale_then_gather)
            want = _forward(st, masks, cd, kind, gather, scale, skew)
        for i, (a, b) in enumerate(zip(got, want)):
            assert a.isfinite().all() and a.count_nonzero(), "a vacuous comparison"
            assert _bytes_equal(a, b), (kind, scale, skew, i)


class _Ops(TorchDispatchMode):
    """``(operation, elements)`` of every multiply and dtype cast, forward and backward."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func.overloadpacket.__name__
        if name in ("mul", "_to_copy") and torch.is_tensor(out) and out.is_floating_point() and out.shape[-1] == OUT:
            self.seen.append((name, out.shape[:-1].numel()))
        return out


@pytest.mark.parametrize("gather", GATHERS)
def test_the_scale_and_the_cast_run_on_the_routed_rows_only(gather):
    """One expert in every token and three others sharing the rest: 80 routed rows in a block of 160."""
    idx = _route("skewed")
    rows, padded = idx.numel(), idx.unique().numel() * int(idx.view(-1).bincount().max())
    assert (rows, padded) == (80, 160)

    def sizes(fn):
        with _Ops() as ops:
            _delta(fn, torch.bfloat16, torch.float32, 1.5, "skewed", gather)
        assert {n for n, _ in ops.seen} == {"mul", "_to_copy"}
        return [n for _, n in ops.seen]

    assert max(sizes(_scale_then_gather)) == padded         # the reader sees the padded block where it is still scaled
    assert max(sizes(ht._lora_delta)) == rows
