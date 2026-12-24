# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Hybrid training's CPU bus issues at most 512 groups per native call (#2203).

grouped-nf4-gemm's native CPU grouped kernels refuse ``G > 512`` (``gnf4_native/cpu_kernels.c``: ``G <= 0 || G > 512``
returns -1 at ``gnf4_gemv_nf4_grouped`` and ``gnf4_dgrad_nf4_grouped``), and the DRAM bus's 8-row split hands them at
least R / 8 groups for R rows. Box ``htg4k-h100nvl-1`` (lane HTG, #2191; 4,096 tokens, top-8) hit it in
``_HybridProjFn.forward``. ``hybrid_train._cpu_grouped`` now cuts the bus into calls of at most
``_CPU_MAX_GROUPS`` groups at group boundaries.

The SHIPPED ``_make_plan``, ``_HybridProjFn``, ``_HybridProjTokFn`` and ``_train_forward`` run here on CPU in both
``E4B_HYBRID_TRAIN_GATHER`` arms. Only the kernels are stood in for: dense matrices behind ``nf4_grouped`` /
``cpu_grouped``'s signatures, injected into ``sys.modules``, the CPU pair ENFORCING the native contract (``G`` in
1..512, every size >= 1, fp32 contiguous rows covering ``sum(sizes)``) the way the real wrapper raises it. None of
that skips. The last section runs grouped-nf4-gemm's real ``cpu_grouped`` kernels on CPU (no CUDA) and skips only where
they are not installed or did not build; ``tests/test_hybrid_train.py`` carries the CUDA case through
``enable_hybrid_train`` and skips without CUDA.
"""

import contextlib
import sys
import threading
import types

import pytest
import torch

from experts4bit_qlora.engines import hybrid_train as ht

E, HID, INTER, RANK = 24, 64, 20, 4
N_HOT, N_DRAM = 8, 8                      # 8 cold; `dram_only` at k = 8 puts every token on all 8 DRAM experts
NATIVE_MAX_GROUPS = 512                   # gnf4_native/cpu_kernels.c, every grouped CPU entry point
GATHERS = ("rows", "tokens")


# --------------------------------------------------------------------------- #
# stand-in kernels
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


def _cpu_module(cap, log):
    """``cpu_grouped`` with the native contract: refuses ``G > cap`` (None: no cap) and any size < 1, like rc=-1."""

    def contract(name, x, sizes):
        g = len(sizes)
        if g <= 0 or (cap is not None and g > cap) or any(int(s) <= 0 for s in sizes):
            raise ValueError(f"{name} rejected the call (rc=-1) — shape or group-size contract violated")
        assert x.dtype == torch.float32 and x.device.type == "cpu" and x.is_contiguous()
        assert sum(int(s) for s in sizes) == x.shape[0]
        log.append((name, g, x.shape[0]))

    def gemv(x, p, a, sizes, eids, threads=None):
        contract("gnf4_gemv_nf4_grouped", x, sizes)
        return _dense(x, p, sizes, eids, torch.float32, False)

    def dgrad(g, p, a, sizes, eids, threads=None):
        contract("gnf4_dgrad_nf4_grouped", g, sizes)
        return _dense(g, p, sizes, eids, torch.float32, True)

    cpu = types.ModuleType("cpu_grouped")
    cpu.gemv_nf4_grouped_cpu = gemv
    cpu.dgrad_nf4_grouped_cpu = dgrad
    return cpu


def _nf4_module():
    nf4 = types.ModuleType("nf4_grouped")
    nf4.gemm_4bit_grouped = lambda x, p, a, sizes, eids: _dense(x, p, sizes, eids, torch.bfloat16, False)
    nf4.dgrad_4bit_grouped = lambda g, p, a, sizes, eids: _dense(g, p, sizes, eids, torch.bfloat16, True)
    return nf4


@pytest.fixture
def kernels(monkeypatch):
    """``install(cap)`` puts a fresh stand-in pair in ``sys.modules`` and returns the CPU call log."""
    def install(cap=NATIVE_MAX_GROUPS):
        log = []
        monkeypatch.setitem(sys.modules, "nf4_grouped", _nf4_module())
        monkeypatch.setitem(sys.modules, "cpu_grouped", _cpu_module(cap, log))
        return log
    return install


def _one_call(fn, rows, packed, absmax, sizes, eids, threads):
    """The call before #2203: the whole bus in one native call."""
    return fn(rows, packed, absmax, sizes, eids, threads=threads)


# --------------------------------------------------------------------------- #
# a tier state, a routing and adapters
# --------------------------------------------------------------------------- #

def _state(cd=torch.float32):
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
    return st, is_dram


def _routing(kind, tokens, k, is_dram, g):
    pool = is_dram.nonzero().view(-1) if kind == "dram_only" else torch.arange(E)
    return torch.stack([pool[torch.randperm(pool.numel(), generator=g)[:k]] for _ in range(tokens)])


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


def _dram_groups(kind, tokens, k=8):
    st, is_dram = _state()
    idx = _routing(kind, tokens, k, is_dram, torch.Generator().manual_seed(11))
    plan = ht._make_plan(st, idx.reshape(-1))
    return next(len(b["sizes"]) for b in plan.buses if b["bus"] == "dram")


def _train(kind, tokens, gather, k=8, cd=torch.float32):
    """One training step's tensors: forward under grad and no_grad, input gradient, adapter gradients, weight grad."""
    st, is_dram = _state(cd)
    g = torch.Generator().manual_seed(11)
    idx = _routing(kind, tokens, k, is_dram, g)
    lora = _adapters(g)
    hidden = torch.randn(tokens, HID, generator=g).to(cd).requires_grad_()
    weights = torch.rand(tokens, k, generator=g).to(cd).requires_grad_()
    upstream = torch.randn(tokens, HID, generator=g).to(cd)
    out = ht._train_forward(st, lora, hidden, idx, weights, gather)
    with torch.no_grad():
        out_ng = ht._train_forward(st, lora, hidden, idx, weights, gather)
    out.backward(upstream)
    return {"out": out.detach(), "out_ng": out_ng, "gin": hidden.grad, "gw": weights.grad,
            **{n: p.grad for n, p in zip(("gu_A", "gu_B", "dn_A", "dn_B"), _params(lora))}}


def _assert_same_bytes(got, want):
    for name in want:
        assert _bytes_equal(got[name], want[name]), f"{name} differs from the reference"


# --------------------------------------------------------------------------- #
# the cases
# --------------------------------------------------------------------------- #

# dram_only at k = 8: each DRAM expert gets `tokens` rows, ceil(tokens / 8) groups -> 8 * ceil(tokens / 8) groups
UNDER = (("dram_only", 1), ("dram_only", 64), ("dram_only", 512), ("three_bus", 600))
OVER = (("dram_only", 513), ("dram_only", 1100), ("three_bus", 1700))


def test_the_cases_sit_where_their_names_say():
    assert [_dram_groups(kind, t) for kind, t in UNDER[:3]] == [8, 64, 512]
    assert all(_dram_groups(kind, t) <= NATIVE_MAX_GROUPS for kind, t in UNDER)
    assert [_dram_groups(kind, t) for kind, t in OVER[:2]] == [520, 1104]
    assert all(_dram_groups(kind, t) > NATIVE_MAX_GROUPS for kind, t in OVER)
    assert ht._CPU_MAX_GROUPS == NATIVE_MAX_GROUPS


@pytest.mark.parametrize("gather", GATHERS)
def test_one_call_over_the_cap_is_the_box_error(kernels, monkeypatch, gather):
    """The stand-in reproduces #2203: the whole bus in one call is refused, as on ``htg4k-h100nvl-1``."""
    kernels()
    monkeypatch.setattr(ht, "_cpu_grouped", _one_call)
    with pytest.raises(ValueError, match=r"gnf4_gemv_nf4_grouped rejected the call \(rc=-1\)"):
        _train("dram_only", 513, gather)


@pytest.mark.parametrize("gather", GATHERS)
@pytest.mark.parametrize("kind,tokens", OVER, ids=lambda v: str(v))
def test_over_the_cap_runs_forward_and_backward(kernels, gather, kind, tokens):
    log = kernels()
    res = _train(kind, tokens, gather)
    assert all(torch.isfinite(v).all() for v in res.values())
    assert float(res["gin"].double().norm()) > 0
    groups = _dram_groups(kind, tokens)
    want = [min(NATIVE_MAX_GROUPS, groups - g0) for g0 in range(0, groups, NATIVE_MAX_GROUPS)]
    gemv = [g for name, g, _ in log if name == "gnf4_gemv_nf4_grouped"]
    dgrad = [g for name, g, _ in log if name == "gnf4_dgrad_nf4_grouped"]
    assert gemv == want * 4               # gate_up and down, under grad and under no_grad
    assert dgrad == want * 2              # down's backward, then gate_up's


@pytest.mark.parametrize("gather", GATHERS)
@pytest.mark.parametrize("kind,tokens", UNDER, ids=lambda v: str(v))
def test_at_or_under_the_cap_is_byte_identical_to_one_call(kernels, monkeypatch, gather, kind, tokens):
    log = kernels()
    got = _train(kind, tokens, gather)
    calls = list(log)
    log.clear()
    with monkeypatch.context() as m:
        m.setattr(ht, "_cpu_grouped", _one_call)
        want = _train(kind, tokens, gather)
    _assert_same_bytes(got, want)
    assert calls == log, "at or under the cap the bus must be ONE native call per kernel use, the same call"
    assert len(calls) == 6


@pytest.mark.parametrize("gather", GATHERS)
@pytest.mark.parametrize("kind,tokens", OVER, ids=lambda v: str(v))
def test_over_the_cap_is_byte_identical_to_one_uncapped_call(kernels, monkeypatch, gather, kind, tokens):
    _check_over_cap(kernels, monkeypatch, gather, kind, tokens)


@pytest.mark.parametrize("cd", (torch.bfloat16, torch.float16), ids=lambda d: str(d).split(".")[-1])
def test_over_the_cap_is_byte_identical_in_half_dtypes(kernels, monkeypatch, cd):
    for gather in GATHERS:
        _check_over_cap(kernels, monkeypatch, gather, "three_bus", 1700, cd=cd)


def _check_over_cap(kernels, monkeypatch, gather, kind, tokens, cd=torch.float32):
    kernels()
    got = _train(kind, tokens, gather, cd=cd)
    with monkeypatch.context() as m:
        kernels(cap=None)                 # a kernel without the cap, called once for the whole bus
        m.setattr(ht, "_cpu_grouped", _one_call)
        want = _train(kind, tokens, gather, cd=cd)
    _assert_same_bytes(got, want)


# --------------------------------------------------------------------------- #
# the helper alone, against a reference built from the chunks by hand
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("groups", (1, 511, 512, 513, 1024, 1025, 1537))
@pytest.mark.parametrize("eid_kind", ("list", "int32_tensor"))
@pytest.mark.parametrize("kernel", ("gemv_nf4_grouped_cpu", "dgrad_nf4_grouped_cpu"))
def test_cpu_grouped_chunks_at_group_boundaries(groups, eid_kind, kernel):
    g = torch.Generator().manual_seed(groups)
    sizes = torch.randint(1, 9, (groups,), generator=g).tolist()
    eids = torch.randint(0, N_DRAM, (groups,), generator=g)
    eids = eids.tolist() if eid_kind == "list" else eids.to(torch.int32)
    w = torch.randn(N_DRAM, 2 * INTER, HID, generator=g)
    width = 2 * INTER if kernel.startswith("dgrad") else HID
    rows = torch.randn(sum(sizes), width, generator=g)

    log = []
    fn = getattr(_cpu_module(NATIVE_MAX_GROUPS, log), kernel)
    got = ht._cpu_grouped(fn, rows, w, None, sizes, eids, 1)

    chunks, r0 = [], 0
    for g0 in range(0, groups, NATIVE_MAX_GROUPS):
        sz = sizes[g0:g0 + NATIVE_MAX_GROUPS]
        chunks.append(fn(rows[r0:r0 + sum(sz)].contiguous(), w, None, sz, eids[g0:g0 + NATIVE_MAX_GROUPS]))
        r0 += sum(sz)
    by_hand = torch.cat(chunks)
    uncapped = getattr(_cpu_module(None, []), kernel)(rows, w, None, sizes, eids)

    assert _bytes_equal(got, by_hand)
    assert _bytes_equal(got, uncapped)
    n_calls = -(-groups // NATIVE_MAX_GROUPS)
    assert [c[1] for c in log[:n_calls]] == [min(NATIVE_MAX_GROUPS, groups - g0)
                                             for g0 in range(0, groups, NATIVE_MAX_GROUPS)]
    assert sum(c[2] for c in log[:n_calls]) == rows.shape[0]


# --------------------------------------------------------------------------- #
# mutants: each, applied to the shipped helper, must turn the over-the-cap checks red
# --------------------------------------------------------------------------- #

def _rows_not_advanced(fn, rows, packed, absmax, sizes, eids, threads):
    outs = []
    for g0 in range(0, len(sizes), ht._CPU_MAX_GROUPS):
        sz = sizes[g0:g0 + ht._CPU_MAX_GROUPS]
        outs.append(fn(rows[:sum(sz)], packed, absmax, sz, eids[g0:g0 + ht._CPU_MAX_GROUPS], threads=threads))
    return torch.cat(outs)


def _reversed_concat(fn, rows, packed, absmax, sizes, eids, threads):
    outs, r0 = [], 0
    for g0 in range(0, len(sizes), ht._CPU_MAX_GROUPS):
        sz = sizes[g0:g0 + ht._CPU_MAX_GROUPS]
        outs.append(fn(rows[r0:r0 + sum(sz)], packed, absmax, sz, eids[g0:g0 + ht._CPU_MAX_GROUPS], threads=threads))
        r0 += sum(sz)
    return torch.cat(outs[::-1])


MUTANTS = {
    "chunk_513": lambda mp: mp.setattr(ht, "_CPU_MAX_GROUPS", 513),
    "no_chunking": lambda mp: mp.setattr(ht, "_cpu_grouped", _one_call),
    "rows_not_advanced": lambda mp: mp.setattr(ht, "_cpu_grouped", _rows_not_advanced),
    "reversed_concat": lambda mp: mp.setattr(ht, "_cpu_grouped", _reversed_concat),
}


def _over_cap_checks(kernels, monkeypatch):
    for gather in GATHERS:
        for kind, tokens in OVER:
            _check_over_cap(kernels, monkeypatch, gather, kind, tokens)


def test_over_cap_checks_are_green_unmutated(kernels, monkeypatch):
    _over_cap_checks(kernels, monkeypatch)


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_turns_the_over_cap_checks_red(kernels, monkeypatch, name):
    MUTANTS[name](monkeypatch)
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        _over_cap_checks(kernels, monkeypatch)


# --------------------------------------------------------------------------- #
# the real CPU kernels (grouped-nf4-gemm's ``cpu_grouped``): this section alone skips without them
# --------------------------------------------------------------------------- #

R_HID, R_INTER = 64, 64                   # the real kernels need K % 64 == 0 on both projections


@contextlib.contextmanager
def _thread_count_kept():
    """A real kernel called with ``threads=n`` and no pool leaves the calling thread at ``n`` OpenMP threads. A thread
    started later does not inherit that, and an fp32 matmul can give other bytes at another count, so a count left at 1
    here failed a byte comparison in a later file of the same process."""
    before = torch.get_num_threads()
    try:
        yield
    finally:
        if torch.get_num_threads() != before:
            torch.set_num_threads(before)


@pytest.fixture(autouse=True)
def _every_test_keeps_the_thread_count():
    with _thread_count_kept():
        yield


def _real_cpu():
    cpu = pytest.importorskip("cpu_grouped", reason="grouped-nf4-gemm is not installed here")
    assert getattr(cpu, "__file__", None), "a stand-in cpu_grouped is in sys.modules: this section needs the real one"
    if not cpu.cpu_kernels_available():
        pytest.skip("the gnf4_native CPU kernels did not build here")
    return cpu


def _packed(g, experts, n, k):
    """Random NF4 stacks in the kernels' layout: ``[E, N, K/2]`` u8 codes, ``[E, N, K/64]`` fp32 absmax."""
    return (torch.randint(0, 256, (experts, n, k // 2), generator=g, dtype=torch.uint8),
            torch.rand(experts, n, k // 64, generator=g) * 0.1 + 0.01)


def _real_cut(cpu, name, rows, packed, absmax, sizes, eids, cap, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(ht, "_CPU_MAX_GROUPS", cap)
        return ht._cpu_grouped(getattr(cpu, name), rows, packed, absmax, sizes, eids, 1)


def test_real_kernels_take_the_cap_and_refuse_one_more():
    cpu = _real_cpu()
    g = torch.Generator().manual_seed(1)
    packed, absmax = _packed(g, 4, 32, 64)
    for groups in (ht._CPU_MAX_GROUPS, ht._CPU_MAX_GROUPS + 1):
        sizes, eids = [1] * groups, [i % 4 for i in range(groups)]
        a, gr = torch.randn(groups, 64, generator=g), torch.randn(groups, 32, generator=g)
        if groups <= ht._CPU_MAX_GROUPS:              # the constant never asks for more than the native cap
            cpu.gemv_nf4_grouped_cpu(a, packed, absmax, sizes, eids)
            cpu.dgrad_nf4_grouped_cpu(gr, packed, absmax, sizes, eids)
            continue
        # the box error; if a kernel release lifts the cap, _CPU_MAX_GROUPS may rise with it
        with pytest.raises(ValueError, match=r"gnf4_gemv_nf4_grouped rejected the call \(rc=-1\)"):
            cpu.gemv_nf4_grouped_cpu(a, packed, absmax, sizes, eids)
        with pytest.raises(ValueError, match=r"gnf4_dgrad_nf4_grouped rejected the call \(rc=-1\)"):
            cpu.dgrad_nf4_grouped_cpu(gr, packed, absmax, sizes, eids)


@pytest.mark.parametrize("groups", (300, 512, 1100))
@pytest.mark.parametrize("name", ("gemv_nf4_grouped_cpu", "dgrad_nf4_grouped_cpu"))
def test_real_kernels_cut_at_group_boundaries_are_byte_identical(monkeypatch, name, groups):
    """Rows are independent in the real kernels: any cut at group boundaries gives the same bytes, and at or under
    the cap the shipped helper's one call equals a direct call."""
    cpu = _real_cpu()
    g = torch.Generator().manual_seed(groups)
    n, k = 2 * R_INTER, R_HID
    packed, absmax = _packed(g, N_DRAM, n, k)
    sizes = torch.randint(1, 9, (groups,), generator=g).tolist()
    sizes[:3] = [1, 8, 1]                             # the 1-row cell and a full 8-row cell are both in every cut
    eids = torch.randint(0, N_DRAM, (groups,), generator=g).tolist()
    rows = torch.randn(sum(sizes), n if name.startswith("dgrad") else k, generator=g)
    shipped = ht._cpu_grouped(getattr(cpu, name), rows, packed, absmax, sizes, eids, 1)
    for cap in (1, 7, 64, 256):
        assert _bytes_equal(_real_cut(cpu, name, rows, packed, absmax, sizes, eids, cap, monkeypatch), shipped), cap
    if groups <= ht._CPU_MAX_GROUPS:
        assert _bytes_equal(getattr(cpu, name)(rows, packed, absmax, sizes, eids), shipped)


def _real_state(g):
    """``dram_only`` routing touches the DRAM stacks alone; the other buses' stacks are never read."""
    st, is_dram = _state()
    st.d_gu_p, st.d_gu_a = _packed(g, N_DRAM, 2 * R_INTER, R_HID)
    st.d_dn_p, st.d_dn_a = _packed(g, N_DRAM, R_HID, R_INTER)
    st.shapes = (2 * R_INTER, R_HID, R_HID, R_INTER)
    return st, is_dram


def _real_train(st, is_dram, gather, tokens, k=8):
    g = torch.Generator().manual_seed(17)
    idx = _routing("dram_only", tokens, k, is_dram, g)
    lora = types.SimpleNamespace(scaling=2.0)
    for name, shape in (("gate_up_lora_A", (E, RANK, R_HID)), ("gate_up_lora_B", (E, 2 * R_INTER, RANK)),
                        ("down_lora_A", (E, RANK, R_INTER)), ("down_lora_B", (E, R_HID, RANK))):
        setattr(lora, name, (torch.randn(*shape, generator=g) * 0.1).requires_grad_())
    hidden = torch.randn(tokens, R_HID, generator=g).requires_grad_()
    weights = torch.rand(tokens, k, generator=g).requires_grad_()
    out = ht._train_forward(st, lora, hidden, idx, weights, gather)
    out.backward(torch.randn(tokens, R_HID, generator=g))
    groups = len(ht._make_plan(st, idx.reshape(-1)).buses[0]["sizes"])
    return groups, {"out": out.detach(), "gin": hidden.grad, "gw": weights.grad,
                    **{n: p.grad for n, p in zip(("gu_A", "gu_B", "dn_A", "dn_B"), _params(lora))}}


@pytest.mark.parametrize("gather", GATHERS)
def test_real_kernels_train_a_dram_bus_over_the_cap(monkeypatch, gather):
    """The box's failure on the real kernels: a DRAM-bus plan over 512 groups trains, forward and backward, and its
    bytes do not depend on where the bus is cut."""
    _real_cpu()
    st, is_dram = _real_state(torch.Generator().manual_seed(29))
    groups, got = _real_train(st, is_dram, gather, tokens=513)
    assert groups == 520 > NATIVE_MAX_GROUPS
    assert all(torch.isfinite(v).all() for v in got.values()) and float(got["gin"].norm()) > 0
    with monkeypatch.context() as m:
        m.setattr(ht, "_CPU_MAX_GROUPS", 64)
        _, cut64 = _real_train(st, is_dram, gather, tokens=513)
    _assert_same_bytes(got, cut64)


def test_a_real_kernel_call_does_not_change_the_thread_count_for_later_tests():
    cpu = _real_cpu()
    before = torch.get_num_threads()
    g = torch.Generator().manual_seed(5)
    packed, absmax = _packed(g, 1, 32, 64)
    with _thread_count_kept():
        cpu.gemv_nf4_grouped_cpu(torch.randn(1, 64, generator=g), packed, absmax, [1], [0], threads=1 if before > 1 else 2)
    seen = []
    t = threading.Thread(target=lambda: seen.append(torch.get_num_threads()))
    t.start()
    t.join()
    assert (torch.get_num_threads(), seen) == (before, [before])
