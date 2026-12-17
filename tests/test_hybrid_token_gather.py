# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane HTG, Level 1 (bench/htg/HTG-PREREG.md, #2191): ``E4B_HYBRID_TRAIN_GATHER=tokens`` against ``rows``.

The SHIPPED ``_make_plan``, ``_HybridProjFn``, ``_HybridProjTokFn``, ``_lora_delta`` and ``_train_forward`` run in both
arms on CPU. Only the kernels are stood in for: dense matrices behind ``nf4_grouped`` / ``cpu_grouped``'s signatures,
injected into ``sys.modules``. Nothing here skips: the imports below are plain, so a missing piece fails collection
(this file's tripwire). ``tests/test_hybrid_train.py`` is the real-kernel suite and skips without the kernels.
"""

import sys
import types

import pytest
import torch

from experts4bit_qlora.engines import batched
from experts4bit_qlora.engines import hybrid_train as ht

E, HID, INTER, RANK, TOKENS = 24, 64, 20, 4, 64
N_HOT, N_DRAM = 8, 8                      # 8 cold: every bus can serve a whole k = 8 token
DTYPES = (torch.bfloat16, torch.float16, torch.float32)
KS = (1, 2, 8)
ROUTINGS = ("three_bus", "hot_only", "dram_only", "cold_only", "no_dram_rows")
INPUT_GRAD_BAR = {torch.float32: 1e-5, torch.bfloat16: 1e-2, torch.float16: 1e-2}


# --------------------------------------------------------------------------- #
# stand-in kernels: the kernels' signatures over dense per-expert matrices
# --------------------------------------------------------------------------- #

def _dense(x, w, sizes, eids, out_dtype, transpose):
    eids = eids.tolist() if torch.is_tensor(eids) else list(eids)
    outs, r = [], 0
    for s, e in zip(sizes, eids):
        m = w[e].float()
        outs.append((x[r:r + s].float() @ (m if transpose else m.t())).to(out_dtype))
        r += s
    assert r == x.shape[0], "the plan's sizes must cover every row it hands the kernel"
    return torch.cat(outs)


def _kernels(zero_dgrad=False):
    def dgrad(dt):
        def f(g, p, a, sizes, eids, threads=None):
            out = _dense(g, p, sizes, eids, dt, transpose=True)
            return torch.zeros_like(out) if zero_dgrad else out
        return f

    nf4 = types.ModuleType("nf4_grouped")
    nf4.gemm_4bit_grouped = lambda x, p, a, sizes, eids: _dense(x, p, sizes, eids, torch.bfloat16, False)
    nf4.dgrad_4bit_grouped = dgrad(torch.bfloat16)
    cpu = types.ModuleType("cpu_grouped")
    cpu.gemv_nf4_grouped_cpu = lambda x, p, a, sizes, eids, threads=None: _dense(x, p, sizes, eids, torch.float32, False)
    cpu.dgrad_nf4_grouped_cpu = dgrad(torch.float32)
    return nf4, cpu


@pytest.fixture
def kernels(monkeypatch):
    def install(zero_dgrad=False):
        nf4, cpu = _kernels(zero_dgrad)
        monkeypatch.setitem(sys.modules, "nf4_grouped", nf4)
        monkeypatch.setitem(sys.modules, "cpu_grouped", cpu)
    install()
    return install


# --------------------------------------------------------------------------- #
# a tier state, a routing and adapters
# --------------------------------------------------------------------------- #

def _state(cd):
    g = torch.Generator().manual_seed(5)
    perm = torch.randperm(E, generator=g)
    is_hot = torch.zeros(E, dtype=torch.bool)
    is_dram = torch.zeros(E, dtype=torch.bool)
    is_hot[perm[:N_HOT]] = True
    is_dram[perm[N_HOT:N_HOT + N_DRAM]] = True
    cold = ~is_hot & ~is_dram

    def local(mask):
        m = torch.zeros(E, dtype=torch.long)
        m[mask] = torch.arange(int(mask.sum()))
        return m

    w_gu = torch.randn(E, 2 * INTER, HID, generator=g) * 0.05
    w_dn = torch.randn(E, HID, INTER, generator=g) * 0.05
    st = types.SimpleNamespace(
        is_hot=is_hot, is_dram=is_dram, g2h=local(is_hot), g2d_cpu=local(is_dram), g2c_cpu=local(cold),
        h_gu_p=w_gu[is_hot], h_dn_p=w_dn[is_hot], h_gu_a=None, h_dn_a=None,
        d_gu_p=w_gu[is_dram], d_dn_p=w_dn[is_dram], d_gu_a=None, d_dn_a=None,
        c_gu_p=w_gu[cold], c_dn_p=w_dn[cold],
        c_gu_a=torch.zeros(int(cold.sum()), 1), c_dn_a=torch.zeros(int(cold.sum()), 1),
        shapes=(2 * INTER, HID, HID, INTER), _threads=1, device=torch.device("cpu"),
        has_gate=True, clamp_limit=None, act_fn=torch.nn.functional.silu,
        mod=types.SimpleNamespace(compute_dtype=cd))
    return st, {"hot": is_hot, "dram": is_dram, "cold": cold}


def _routing(kind, k, masks, g):
    """[TOKENS, k] expert ids. ``three_bus`` puts all of token 0's experts on ONE bus where k allows it."""
    pools = {"three_bus": torch.arange(E), "hot_only": masks["hot"].nonzero().view(-1),
             "dram_only": masks["dram"].nonzero().view(-1), "cold_only": masks["cold"].nonzero().view(-1),
             "no_dram_rows": (~masks["dram"]).nonzero().view(-1)}
    pool = pools[kind]
    assert pool.numel() >= k
    idx = torch.stack([pool[torch.randperm(pool.numel(), generator=g)[:k]] for _ in range(TOKENS)])
    if kind == "three_bus":
        hot = masks["hot"].nonzero().view(-1)
        if hot.numel() >= k:
            idx[0] = hot[:k]
    return idx


def _adapters(g, scale=0.1):
    lora = types.SimpleNamespace(scaling=2.0)
    for name, shape in (("gate_up_lora_A", (E, RANK, HID)), ("gate_up_lora_B", (E, 2 * INTER, RANK)),
                        ("down_lora_A", (E, RANK, INTER)), ("down_lora_B", (E, HID, RANK))):
        setattr(lora, name, (torch.randn(*shape, generator=g) * scale).requires_grad_())
    return lora


def _params(lora):
    return (lora.gate_up_lora_A, lora.gate_up_lora_B, lora.down_lora_A, lora.down_lora_B)


def _bytes_equal(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    as_int = {2: torch.int16, 4: torch.int32}[a.element_size()]
    return bool((a.contiguous().view(as_int) == b.contiguous().view(as_int)).all())


def _run(cd, kind, k):
    """Both arms on the same inputs: forward under grad and no_grad, adapter gradients, input gradient."""
    st, masks = _state(cd)
    g = torch.Generator().manual_seed(11)
    lora = _adapters(g)
    hidden = torch.randn(TOKENS, HID, generator=g).to(cd)
    idx = _routing(kind, k, masks, g)
    weights = torch.rand(TOKENS, k, generator=g).to(cd)
    upstream = torch.randn(TOKENS, HID, generator=g).to(cd)
    res = {}
    for arm in ("rows", "tokens"):
        stats = {"train_forward_calls": 0, "token_gather_calls": 0}
        for p in _params(lora):
            p.grad = None
        x = hidden.clone().requires_grad_()
        out = ht._train_forward(st, lora, x, idx, weights, arm, stats)
        with torch.no_grad():
            out_ng = ht._train_forward(st, lora, hidden, idx, weights, arm, stats)
        out.backward(upstream)
        res[arm] = {"out": out.detach(), "out_ng": out_ng, "gin": x.grad.clone(),
                    "adapters": [p.grad.clone() for p in _params(lora)], "stats": stats}
    res["buses"] = [b["bus"] for b in ht._make_plan(st, idx.reshape(-1)).buses]
    return res


def _ratio(res):
    r, t = res["rows"]["gin"].double(), res["tokens"]["gin"].double()
    return float((t - r).norm() / r.norm())


def _check_arms_agree(cd, kind, k):
    """L1-a, L1-b and L1-d for one cell. Raises AssertionError on the first that fails."""
    res = _run(cd, kind, k)
    r, t = res["rows"], res["tokens"]
    assert _bytes_equal(r["out"], t["out"]), "L1-a: forward bytes differ under grad"
    assert _bytes_equal(r["out_ng"], t["out_ng"]), "L1-a: forward bytes differ under no_grad"
    for name, a, b in zip(("gu_A", "gu_B", "dn_A", "dn_B"), r["adapters"], t["adapters"]):
        assert _bytes_equal(a, b), f"L1-b: adapter gradient {name} differs"
    assert float(r["gin"].double().norm()) > 0
    assert _ratio(res) <= INPUT_GRAD_BAR[cd], f"L1-d: input-gradient ratio {_ratio(res):.3e}"
    return res


def _check_fold(k, dtype):
    """L1-c: the shipped fold against an fp64 fold, for one k and one compute dtype."""
    g = torch.Generator().manual_seed(23 + k)
    grad = torch.randn(TOKENS * k, HID, generator=g) * torch.exp2(torch.randint(-12, 12, (TOKENS * k, 1), generator=g))
    got = ht._fold_rows(grad, TOKENS, k).to(dtype)
    want = grad.double().view(TOKENS, k, HID).sum(1).to(dtype)
    finite = torch.isfinite(got) & torch.isfinite(want)
    assert bool(finite.any())
    mags = grad.double().abs().view(TOKENS, k, HID).sum(1)
    eps = torch.finfo(dtype).eps
    tiny = torch.finfo(dtype).tiny
    ulp = torch.maximum(torch.maximum(got.double().abs(), want.double().abs()) * eps, torch.full_like(mags, tiny))
    bound = k * 2.0 ** -24 * mags + ulp
    err = (got.double() - want.double()).abs()
    assert bool((err[finite] <= bound[finite]).all()), "L1-c: fold outside its bound"


def _check_delta_path_alone(kernels, cd=torch.float32, kind="three_bus", k=8):
    """L1-e: with the stand-in dgrad returning zeros, only the delta's path reaches the layer input."""
    kernels(zero_dgrad=True)
    try:
        res = _run(cd, kind, k)
    finally:
        kernels(zero_dgrad=False)
    assert float(res["rows"]["gin"].double().norm()) > 0, "L1-e: the delta's path must reach the input"
    assert _ratio(res) <= 1e-5, f"L1-e: delta-path ratio {_ratio(res):.3e}"


# --------------------------------------------------------------------------- #
# L1-a, L1-b, L1-d
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("cd", DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("k", KS)
@pytest.mark.parametrize("kind", ROUTINGS)
def test_arms_agree(kernels, cd, k, kind):
    res = _check_arms_agree(cd, kind, k)
    expected = {"three_bus": {"hot", "cold", "dram"}, "hot_only": {"hot"}, "dram_only": {"dram"},
                "cold_only": {"cold"}, "no_dram_rows": {"hot", "cold"}}[kind]
    assert set(res["buses"]) == expected          # the routing exercised the buses its name says
    assert res["rows"]["stats"] == {"train_forward_calls": 2, "token_gather_calls": 0}
    assert res["tokens"]["stats"] == {"train_forward_calls": 2, "token_gather_calls": 2}


def test_input_gradient_is_not_claimed_identical_and_k1_fp32_is(kernels):
    """The registration claims no byte identity for the input gradient; at k = 1 and fp32 the two folds are the
    same sum, so it happens to hold there."""
    res = _run(torch.float32, "three_bus", 1)
    assert _bytes_equal(res["rows"]["gin"], res["tokens"]["gin"])


# --------------------------------------------------------------------------- #
# L1-c, L1-e
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("k", KS)
def test_fold_rows_against_fp64(k, dtype):
    _check_fold(k, dtype)


def test_delta_path_alone(kernels):
    _check_delta_path_alone(kernels)


# --------------------------------------------------------------------------- #
# L1-f: each mutant, applied to the shipped code, must turn L1-a .. L1-e red
# --------------------------------------------------------------------------- #

def _gather_mutant(index_of=None, detach=False):
    real = batched._GatherTokenRows

    class _Mutant(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hs, order, k):
            ctx.save_for_backward(order)
            ctx.k, ctx.tokens = k, hs.shape[0]
            if index_of is not None:
                return hs.index_select(0, index_of(order, k))
            return real.forward(ctx, hs, order, k)

        @staticmethod
        def backward(ctx, grad):
            out = real.backward(ctx, grad)
            return (torch.zeros_like(out[0]) if detach else out[0]), None, None

    return _Mutant


MUTANTS = {
    "token_index_mod": lambda mp: mp.setattr(ht, "_token_index", lambda rr, order, k: (rr % k).index_select(0, order)),
    "token_index_no_reorder": lambda mp: mp.setattr(ht, "_token_index", lambda rr, order, k: rr // k),
    "token_index_no_rr": lambda mp: mp.setattr(ht, "_token_index", lambda rr, order, k: order // k),
    "fold_wrong_axis": lambda mp: mp.setattr(ht, "_fold_rows", lambda g, t, k: g.view(k, t, g.shape[-1]).sum(dim=0)),
    "fold_drops_last_slot": lambda mp: mp.setattr(
        ht, "_fold_rows", lambda g, t, k: g.view(t, k, g.shape[-1])[:, :k - 1].sum(dim=1)),
    "delta_detached": lambda mp: mp.setattr(batched, "_GatherTokenRows", _gather_mutant(detach=True)),
    "delta_gather_mod": lambda mp: mp.setattr(batched, "_GatherTokenRows", _gather_mutant(lambda order, k: order % k)),
}


def _level1(kernels):
    """L1-a .. L1-e on the cell every mutant is judged on: three buses, k = 8, every dtype."""
    for cd in DTYPES:
        _check_arms_agree(cd, "three_bus", 8)
        _check_fold(8, cd)
    _check_delta_path_alone(kernels)


def test_level1_cell_is_green_unmutated(kernels):
    _level1(kernels)


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_turns_level1_red(kernels, monkeypatch, name):
    MUTANTS[name](monkeypatch)
    with pytest.raises(Exception):            # a raise (an IndexError, a shape error) counts as red
        _level1(kernels)


# --------------------------------------------------------------------------- #
# the switch and the refusal
# --------------------------------------------------------------------------- #

def test_gather_mode_reads_the_flag(monkeypatch):
    monkeypatch.delenv("E4B_HYBRID_TRAIN_GATHER", raising=False)
    assert ht._gather_mode() == "tokens"                  # the default since lane HTG's reading (it was rows)
    monkeypatch.setenv("E4B_HYBRID_TRAIN_GATHER", "")
    assert ht._gather_mode() == "tokens"
    monkeypatch.setenv("E4B_HYBRID_TRAIN_GATHER", "rows")
    assert ht._gather_mode() == "rows"
    monkeypatch.setenv("E4B_HYBRID_TRAIN_GATHER", "tokens")
    assert ht._gather_mode() == "tokens"
    monkeypatch.setenv("E4B_HYBRID_TRAIN_GATHER", "1")
    with pytest.raises(ValueError, match="E4B_HYBRID_TRAIN_GATHER"):
        ht._gather_mode()


def test_tokens_refuses_another_compute_dtype_and_rows_does_not(kernels):
    st, masks = _state(None)                  # the module declares no compute dtype: refused at the first call
    g = torch.Generator().manual_seed(3)
    hidden = torch.randn(TOKENS, HID, generator=g, dtype=torch.float64)
    idx = _routing("hot_only", 2, masks, g)
    weights = torch.rand(TOKENS, 2, generator=g, dtype=torch.float64)
    with pytest.raises(TypeError, match="bf16, fp16 or fp32"):
        ht._train_forward(st, None, hidden, idx, weights, "tokens")
    out = ht._train_forward(st, None, hidden, idx, weights, "rows")
    assert out.dtype == torch.float64
