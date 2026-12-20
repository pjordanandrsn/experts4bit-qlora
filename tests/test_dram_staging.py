# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""DRAM staging (engines/dram_staging.py) on the CPU: the staged route's output is bitwise the stock route's through
both forward bodies, every stand-down falls back to the stock route and counts why, one stage is reused across layers
and chunk sizes, an abandoned call leaves nothing behind, and the slot guards run in the order that keeps both slots
safe. The kernel is a stand-in that reads every weight byte it is handed (a wrong expert, slot or row moves its
output); the functions under test are the shipped ones."""
import contextlib
import types

import pytest
import torch

from experts4bit_qlora.engines import dram_staging as ds
from experts4bit_qlora.engines import hot_residency as hrm
from experts4bit_qlora.engines.hybrid import _HybridTier

H, GU, DN, BLK = 8, (4, 6), (5, 3), 3          # hidden, per-expert packed / absmax shapes


def _kernel(log=None):
    """Stand-in for ``_fused_over_stack``: each row's output is a function of its token row and every byte of its
    expert's four segments, with the absmax read in the dtype it arrives in."""
    def fused(xr, ids, gu_p, gu_a, dn_p, dn_a, shapes, has_gate, act_fn, gptoss=None, clamp_limit=None, **kw):
        if log is not None:
            log.append({"rows": xr.shape[0], "absmax_dtype": gu_a.dtype, "n_experts": gu_p.shape[0]})
        ids = ids.to(torch.long)
        g = (gu_p[ids].float().flatten(1) * torch.arange(1, gu_p[0].numel() + 1)).sum(1)
        a = (gu_a[ids].float().flatten(1) * torch.arange(1, gu_a[0].numel() + 1)).sum(1)
        d = (dn_p[ids].float().flatten(1) * torch.arange(1, dn_p[0].numel() + 1)).sum(1)
        b = (dn_a[ids].float().flatten(1) * torch.arange(1, dn_a[0].numel() + 1)).sum(1)
        s = (g + 3 * a + 5 * d + 7 * b)[:, None]
        return (xr.float() * (1 + s / 1000) + s).to(xr.dtype)
    return fused


def _tier(E=12, hot=(0, 2, 5, 7), nvme=(), seed=0, cd=torch.bfloat16, diet=True, swappable=False):
    """A CPU ``_HybridTier`` with every attribute the two forward bodies, the cold dispatcher and ``_dram_on_gpu``
    read; experts not in ``hot`` or ``nvme`` are the DRAM tier (controller mode, ``swappable``: every expert has a
    DRAM copy, the hot ones too)."""
    g = torch.Generator().manual_seed(seed)
    st = _HybridTier.__new__(_HybridTier)
    st.mod = types.SimpleNamespace(compute_dtype=cd)
    st.device = torch.device("cpu")
    hot_ids = torch.tensor(sorted(hot), dtype=torch.long)
    dram = list(range(E)) if swappable else [e for e in range(E) if e not in hot and e not in nvme]
    st.is_hot = torch.zeros(E, dtype=torch.bool)
    st.is_hot[hot_ids] = True
    st.is_dram = torch.zeros(E, dtype=torch.bool)
    st.is_dram[dram] = True
    st.g2h = torch.full((E,), -1, dtype=torch.long)
    st.g2h[hot_ids] = torch.arange(len(hot))
    st.g2d_cpu = torch.full((E,), -1, dtype=torch.long)
    st.g2d_cpu[dram] = torch.arange(len(dram))

    def stack(n, shape, dtype):
        if dtype == torch.uint8:
            return torch.randint(0, 256, (n,) + shape, generator=g, dtype=torch.uint8)
        return torch.rand((n,) + shape, generator=g, dtype=torch.float32).to(dtype) + 0.5
    st.h_gu_p, st.h_gu_a = stack(len(hot), GU, torch.uint8), stack(len(hot), (BLK,), cd)
    st.h_dn_p, st.h_dn_a = stack(len(hot), DN, torch.uint8), stack(len(hot), (BLK,), cd)
    st.d_gu_p, st.d_gu_a = stack(len(dram), GU, torch.uint8), stack(len(dram), (BLK,), torch.float32)
    st.d_dn_p, st.d_dn_a = stack(len(dram), DN, torch.uint8), stack(len(dram), (BLK,), torch.float32)
    st.shapes, st.has_gate, st.act_fn, st.clamp_limit = None, True, None, None
    st.gptoss = False
    st.dispatch_diet = diet
    st.collapse_resident = False
    st._cold_static = None
    st.amort = None
    st.pf_enabled, st.pf = False, None
    st._gpu_only = True
    return st


def _model(*tiers):
    mods = []
    for st in tiers:
        m = torch.nn.Module()
        m._hot_residency = st
        mods.append(m)
    return torch.nn.Sequential(*mods)


def _inputs(T, E=12, k=3, seed=1, cd=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, H, generator=g).to(cd)
    idx = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    w = torch.rand(T, k, generator=g)
    return x, idx, w


@pytest.fixture
def kernel(monkeypatch):
    log = []
    monkeypatch.setattr(hrm, "_fused_over_stack", _kernel(log))
    return log


def _run(st, T, seed=1, E=12):
    x, idx, w = _inputs(T, E=E, seed=seed)
    with torch.no_grad():
        return st.forward(x, idx, w)


@pytest.mark.parametrize("mode", ds.MODES)
@pytest.mark.parametrize("diet", [True, False])
@pytest.mark.parametrize("T", [1, 2, 5, 17])
def test_the_staged_route_is_bitwise_the_stock_route(kernel, mode, diet, T):
    stock, staged = _tier(diet=diet), _tier(diet=diet)
    info = ds.enable_dram_staging(_model(staged), mode)
    assert info["layers"] == 1 and info["stages"] == 1
    a, b = _run(stock, T), _run(staged, T)
    assert torch.equal(a, b)
    _, idx, _ = _inputs(T)
    cold = int((~staged.is_hot[idx.reshape(-1)]).sum())
    s = staged._dram_stage.stats
    assert cold or T == 1, "the case must route a cold expert"
    assert s["staged"] == s["gathered"] == (1 if cold else 0)
    assert s["copies"] == 4 * s["staged"] and sum(s["skipped"].values()) == 0
    assert s["early"] == (s["staged"] if mode == "early" else 0)
    # the staged call read compute-dtype absmax from the device slot, as the stock route does
    assert all(e["absmax_dtype"] == torch.bfloat16 for e in kernel)


def test_both_forward_bodies_call_the_hook_before_the_resident_experts_with_the_cold_rows(kernel):
    for diet in (True, False):
        st = _tier(diet=diet)
        seen = []

        def early(x, flat, cr, dev, _st=st):
            seen.append((cr.clone(), len(kernel)))
        st._cold_early = early
        x, idx, w = _inputs(9)
        kernel.clear()
        with torch.no_grad():
            st.forward(x, idx, w)
        flat = idx.reshape(-1)
        cold = (~st.is_hot[flat]).nonzero(as_tuple=False).view(-1)
        assert len(seen) == 1 and torch.equal(seen[0][0], cold)
        assert seen[0][1] == 0, "the hook ran after a kernel launch"


def test_an_all_resident_call_never_calls_the_hook(kernel):
    st = _tier(hot=tuple(range(12)))
    calls = []
    st._cold_early = lambda *a: calls.append(a)
    _run(st, 6)
    assert calls == []


@pytest.mark.parametrize("mode", ds.MODES)
def test_one_stage_serves_every_layer_and_chunk_size_in_turn(kernel, mode):
    stock = [_tier(seed=s) for s in (3, 4, 5)]
    staged = [_tier(seed=s) for s in (3, 4, 5)]
    m = _model(*staged)
    info = ds.enable_dram_staging(m, mode)
    assert info["layers"] == 3 and info["stages"] == 1
    assert len({id(st._dram_stage) for st in staged}) == 1
    calls = 0
    for T, seed in ((17, 1), (3, 2), (1, 3), (8, 4), (17, 5)):        # partial and full chunks, then decode-sized
        _, idx, _ = _inputs(T, seed=seed)
        cold = bool((~staged[0].is_hot[idx.reshape(-1)]).any())
        for a, b in zip(stock, staged):
            assert torch.equal(_run(a, T, seed), _run(b, T, seed)), (T, seed)
            calls += cold
    st = ds.dram_staging_stats(m)
    assert calls >= 12 and st["staged"] == calls and st["copies"] == 4 * calls


def test_the_slot_is_sized_for_the_largest_routable_set_and_capped_on_request(kernel):
    small, big = _tier(hot=tuple(range(8))), _tier(hot=(0,))
    info = ds.enable_dram_staging(_model(small, big))
    assert small._dram_stage is big._dram_stage and small._dram_stage.capacity == 11
    per = sum(t[0].numel() * t.element_size() for t in (big.d_gu_p, big.d_gu_a, big.d_dn_p, big.d_dn_a))
    assert info["host_bytes"] == info["device_bytes"] == 11 * per
    ds.enable_dram_staging(_model(small, big), max_experts=2)
    assert big._dram_stage.capacity == 2


def test_an_oversize_call_stands_down_to_the_stock_route(kernel):
    stock, staged = _tier(hot=(0,)), _tier(hot=(0,))
    ds.enable_dram_staging(_model(staged), max_experts=1)
    assert torch.equal(_run(stock, 9), _run(staged, 9))
    assert staged._dram_stage.stats["skipped"]["oversize"] == 1 and staged._dram_stage.stats["staged"] == 0


def test_layers_of_another_geometry_get_their_own_stage(kernel):
    a, b = _tier(), _tier()
    b.d_dn_p = torch.zeros((b.d_dn_p.shape[0], 2, 2), dtype=torch.uint8)
    info = ds.enable_dram_staging(_model(a, b))
    assert info["stages"] == 2 and a._dram_stage is not b._dram_stage


def test_a_placement_with_no_dram_expert_attaches_nothing(kernel):
    st = _tier(hot=tuple(range(12)))
    assert ds.enable_dram_staging(_model(st))["layers"] == 0
    assert "_cold_early" not in st.__dict__


def _early_only(st, T=9, idx=None):
    x, idx0, w = _inputs(T)
    idx = idx0 if idx is None else idx
    flat = idx.reshape(-1)
    cr = (~st.is_hot[flat]).nonzero(as_tuple=False).view(-1)
    st._stage_cold_early(x, flat, cr, st.device)


@pytest.mark.parametrize("why,setup", [
    ("not_gpu_route", lambda st: setattr(st, "_gpu_only", False)),
    ("gptoss", lambda st: setattr(st, "gptoss", True)),
    ("amort", lambda st: setattr(st, "amort", {})),
])
def test_each_stand_down_is_counted_and_stages_nothing(kernel, why, setup):
    st = _tier()
    ds.enable_dram_staging(_model(st))
    setup(st)
    with torch.no_grad():
        _early_only(st)
    assert st._dram_stage.stats["skipped"][why] == 1
    assert st._staged is None and not st._dram_stage.pending


def test_a_placement_with_nvme_experts_stands_down(kernel):
    st = _tier(nvme=(11,))
    ds.enable_dram_staging(_model(st))
    with torch.no_grad():
        _early_only(st)
    assert st._dram_stage.stats["skipped"]["nvme_rows"] == 1 and st._staged is None


def test_autograd_on_never_stages(kernel):
    """A kernel may save its weights for backward, and the next layer overwrites the slot: training never stages."""
    stock, staged = _tier(), _tier()
    ds.enable_dram_staging(_model(staged))
    x, idx, w = _inputs(7)
    with torch.enable_grad():
        a, b = stock.forward(x, idx, w), staged.forward(x, idx, w)
    assert torch.equal(a, b)
    assert staged._dram_stage.stats["skipped"]["grad"] == 1 and staged._dram_stage.stats["staged"] == 0


def test_an_abandoned_call_leaves_the_next_one_correct(kernel, monkeypatch):
    """A call that dies after its cold experts were gathered (here: its resident kernel raises) leaves the gathered
    slot behind; the next call re-gathers and is still bitwise the stock route."""
    stock, staged = _tier(), _tier()
    ds.enable_dram_staging(_model(staged))
    good = hrm._fused_over_stack

    def boom(*a, **kw):
        raise RuntimeError("injected")
    monkeypatch.setattr(hrm, "_fused_over_stack", boom)
    with pytest.raises(RuntimeError, match="injected"):
        _run(staged, 9, seed=7)
    assert staged._dram_stage.pending and staged._staged is not None
    monkeypatch.setattr(hrm, "_fused_over_stack", good)
    for seed in (8, 9):
        assert torch.equal(_run(stock, 6, seed), _run(staged, 6, seed))
    assert not staged._dram_stage.pending and staged._staged is None
    s = staged._dram_stage.stats
    assert s["skipped"]["stale"] == 1 and s["gathered"] == 3 and s["staged"] == 2


def _cold_part(st, T, seed, idx=None):
    """The cold dispatcher alone, for one call's tensors: what `_cold_contrib` adds to a zero landing."""
    x, idx0, w = _inputs(T, seed=seed)
    idx = idx0 if idx is None else idx
    flat = idx.reshape(-1)
    k = idx.shape[1]
    rt, rs = st._row_index(T, k, st.device)
    cr = (~st.is_hot[flat]).nonzero(as_tuple=False).view(-1)
    out = torch.zeros(T, k, H, dtype=torch.float32)
    with torch.no_grad():
        st._cold_contrib(x.to(torch.bfloat16), flat, rt, rs, cr, w, out, st.device)
    return out


def test_a_stale_staging_is_never_used_for_another_call(kernel):
    """`_dram_on_gpu` uses a staged set only for the very call that staged it: a staging left by call A, then call
    B's cold rows dispatched without B's own hook (a caller of the dispatcher alone), computes B by the stock route."""
    stock, staged = _tier(), _tier()
    ds.enable_dram_staging(_model(staged))
    a = torch.tensor([[0, 1, 2], [3, 5, 4], [7, 1, 0]])        # cold rows on experts 1, 3, 4, 1
    b = torch.tensor([[0, 9, 2], [10, 5, 11], [7, 9, 0]])      # as many cold rows, on experts 9, 10, 11, 9
    with torch.no_grad():
        _early_only(staged, T=3, idx=a)              # call A: staged, never dispatched
    assert staged._staged is not None
    assert torch.equal(_cold_part(stock, 3, seed=11, idx=b), _cold_part(staged, 3, seed=11, idx=b))
    assert staged._staged is None
    assert staged._dram_stage.stats["skipped"]["stale"] == 1 and staged._dram_stage.stats["staged"] == 0


def test_the_staged_call_copies_after_the_resident_work_and_releases_the_slot_after_its_kernel(kernel, monkeypatch):
    """Serial mode, in order: gather before any kernel; the copy after the resident kernel; the device slot read by
    the cold kernel and released (finish) only after it."""
    st = _tier()
    ds.enable_dram_staging(_model(st))
    stage = st._dram_stage
    order = []
    for name in ("gather", "issue", "use", "finish"):
        orig = getattr(stage, name)

        def rec(*a, _n=name, _o=orig, **kw):
            order.append((_n, len(kernel)))
            return _o(*a, **kw)
        monkeypatch.setattr(stage, name, rec)
    _run(st, 9)
    assert order == [("gather", 0), ("issue", 1), ("use", 1), ("finish", 2)], order


def test_disable_restores_the_stock_route(kernel):
    st = _tier()
    m = _model(st)
    ds.enable_dram_staging(m)
    assert ds.disable_dram_staging(m) == 1
    assert st._cold_early is None and "_dram_stage" not in st.__dict__ and not hasattr(m, "_e4b_dram_stages")
    assert ds.dram_staging_stats(m)["stages"] == 0
    ref = _tier()
    assert torch.equal(_run(ref, 5), _run(st, 5))


def test_unknown_modes_and_caps_are_refused():
    st = _tier()
    with pytest.raises(ValueError, match="mode"):
        ds.enable_dram_staging(_model(st), mode="after_tiles")
    with pytest.raises(ValueError, match="max_experts"):
        ds.enable_dram_staging(_model(st), max_experts=0)


class _Ev:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def record(self, stream=None):
        assert stream is not None, "an event recorded on whatever stream is current"
        self.log.append(("record", self.name, stream.name))

    def synchronize(self):
        self.log.append(("host_wait", self.name))


class _Stream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_event(self, ev):
        self.log.append(("stream_wait", self.name, ev.name))

    def wait_stream(self, other):
        self.log.append(("stream_wait_stream", self.name, other.name))


def _as_cuda(stage):
    """Allocate the slots as a CPU stage would, then run the stage's CUDA protocol against the recording CUDA."""
    stage._allocate()
    stage.cuda = True
    stage._make_guards()
    return stage


@pytest.fixture
def fake_cuda(monkeypatch):
    """A recording CUDA: events and streams log, `current_stream(device)` must be asked for the stage's device, and
    every gather and copy logs, so a guard placed after the data movement it guards is caught."""
    log = []
    compute = _Stream("compute", log)
    names = iter(("landed", "consumed"))
    monkeypatch.setattr(ds.DramStage, "_event", staticmethod(lambda: _Ev(next(names), log)))

    def current_stream(device=None):
        assert device is not None and torch.device(device) == torch.device("cpu"), device
        return compute
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    monkeypatch.setattr(ds.DramStage, "_new_stream", staticmethod(lambda device: _Stream("side", log)))

    @contextlib.contextmanager
    def on_stream(st):
        log.append(("on", st.name))
        try:
            yield
        finally:
            log.append(("off", st.name))
    monkeypatch.setattr(torch.cuda, "stream", on_stream)
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    real_index_select, real_copy = torch.index_select, torch.Tensor.copy_

    def index_select(*a, **kw):
        log.append(("gather_seg",))
        return real_index_select(*a, **kw)

    def copy_(self, *a, **kw):
        log.append(("copy_seg",))
        return real_copy(self, *a, **kw)
    monkeypatch.setattr(torch, "index_select", index_select)
    monkeypatch.setattr(torch.Tensor, "copy_", copy_)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, st: log.append(("record_stream", st.name)),
                        raising=False)
    return log


def test_the_slot_guards_run_in_the_order_that_keeps_both_slots_safe(fake_cuda):
    """The CUDA protocol, with recording events and streams: the host slot is refilled only after a host wait on the
    last copy; a copy into the device slot waits for the last kernel's reads; `landed` is recorded after the copies
    and the kernel waits for it; every record names the stage device's stream."""
    log = fake_cuda
    st = _tier()
    stage = _as_cuda(ds.DramStage(ds._geometry(st), 4, "cpu"))
    srcs = (st.d_gu_p, st.d_gu_a, st.d_dn_p, st.d_dn_a)
    for routed in (torch.tensor([0, 3]), torch.tensor([1, 2, 5])):
        stage.gather(srcs, routed)
        stage.issue()
        p, a, q, b = stage.use(torch.bfloat16)
        log.append(("kernel",))
        stage.finish()
        assert torch.equal(p, st.d_gu_p[routed]) and torch.equal(q, st.d_dn_p[routed])
        assert torch.equal(a, st.d_gu_a[routed].to(torch.bfloat16))
        assert torch.equal(b, st.d_dn_a[routed].to(torch.bfloat16))
    gather = [("gather_seg",)] * 4
    copy = [("on", "compute")] + [("copy_seg",)] * 4 + [("off", "compute")]
    assert log == (gather + copy + [("record", "landed", "compute"), ("stream_wait", "compute", "landed"),
                                     ("kernel",), ("record", "consumed", "compute"),
                                     ("host_wait", "landed")] + gather
                   + [("stream_wait", "compute", "consumed")] + copy
                   + [("record", "landed", "compute"), ("stream_wait", "compute", "landed"), ("kernel",),
                      ("record", "consumed", "compute")]), log


def test_a_copy_that_raises_still_records_its_landing(fake_cuda, monkeypatch):
    """Whatever a failed `issue` queued is covered by `landed`, so the next gather's host wait covers it."""
    log = fake_cuda
    st = _tier()
    stage = _as_cuda(ds.DramStage(ds._geometry(st), 4, "cpu"))
    stage.gather((st.d_gu_p, st.d_gu_a, st.d_dn_p, st.d_dn_a), torch.tensor([1, 2]))
    calls = []

    def bad_copy(self, *a, **kw):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("copy failed")
        return self
    monkeypatch.setattr(torch.Tensor, "copy_", bad_copy)
    with pytest.raises(RuntimeError, match="copy failed"):
        stage.issue()
    assert log[-1] == ("record", "landed", "compute")
    assert not stage.pending


def test_a_kernel_that_raises_still_releases_the_slot(kernel, fake_cuda, monkeypatch):
    """`consumed` is recorded after a staged kernel that raised, so the next copy into the slot waits for whatever
    the kernel queued."""
    st = _tier()
    ds.enable_dram_staging(_model(st))
    _as_cuda(st._dram_stage)
    real = hrm._fused_over_stack
    calls = []

    def second_raises(*a, **kw):
        calls.append(1)
        if len(calls) == 2:                          # the cold kernel, after the resident one
            raise RuntimeError("kernel failed")
        return real(*a, **kw)
    monkeypatch.setattr(hrm, "_fused_over_stack", second_raises)
    with pytest.raises(RuntimeError, match="kernel failed"):
        _run(st, 9)
    assert fake_cuda[-1] == ("record", "consumed", "compute")


def test_a_copy_without_a_gather_and_a_use_without_a_copy_are_refused():
    st = _tier()
    stage = ds.DramStage(ds._geometry(st), 4, "cpu")
    with pytest.raises(RuntimeError, match="nothing gathered"):
        stage.issue()
    stage.gather((st.d_gu_p, st.d_gu_a, st.d_dn_p, st.d_dn_a), torch.tensor([1]))
    with pytest.raises(RuntimeError, match="never copied"):
        stage.use(torch.bfloat16)
    with pytest.raises(ValueError, match="routed DRAM experts"):
        stage.gather((st.d_gu_p, st.d_gu_a, st.d_dn_p, st.d_dn_a), torch.arange(5))


def test_the_residual_path_stages_and_matches(kernel):
    """A residual handed to the layer runs the base forward and adds it: the hook rides that inner call."""
    stock, staged = _tier(), _tier()
    ds.enable_dram_staging(_model(staged))
    x, idx, w = _inputs(7)
    r = torch.randn(7, H).to(torch.bfloat16)
    with torch.no_grad():
        a, b = stock.forward(x, idx, w, residual=r), staged.forward(x, idx, w, residual=r)
    assert torch.equal(a, b) and staged._dram_stage.stats["staged"] == 1


def test_controller_mode_stages_only_the_non_hot_experts(kernel):
    """Controller mode keeps a DRAM copy of every expert, the hot ones too: the slot is sized for the non-hot ones
    (12 - 4 = 8), and the staged route matches the stock route bitwise."""
    stock, staged = _tier(swappable=True), _tier(swappable=True)
    ds.enable_dram_staging(_model(staged))
    assert staged._dram_stage.capacity == 8
    for T, seed in ((17, 1), (4, 2)):
        assert torch.equal(_run(stock, T, seed), _run(staged, T, seed))
    assert staged._dram_stage.stats["staged"] == 2


def test_the_slots_are_allocated_by_the_first_call_that_stages(kernel):
    st = _tier()
    m = _model(st)
    info = ds.enable_dram_staging(m)
    per = sum(t[0].numel() * t.element_size() for t in (st.d_gu_p, st.d_gu_a, st.d_dn_p, st.d_dn_a))
    assert info["host_bytes"] == info["device_bytes"] == 8 * per
    st._gpu_only = False
    with torch.no_grad():
        _early_only(st)
    assert ds.dram_staging_stats(m)["allocated"] == 0 and not st._dram_stage.allocated
    st._gpu_only = True
    _run(st, 9)
    assert ds.dram_staging_stats(m)["allocated"] == 1
    assert sum(h.numel() * h.element_size() for h in st._dram_stage.host) == 8 * per


def test_allocate_true_holds_the_slots_from_enable(kernel):
    """`allocate=True` allocates at enable (a shortage raises there), and the first call allocates nothing new."""
    stock, st = _tier(), _tier()
    m = _model(st)
    ds.enable_dram_staging(m, allocate=True)
    assert ds.dram_staging_stats(m)["allocated"] == 1
    host = [h.data_ptr() for h in st._dram_stage.host]
    assert torch.equal(_run(stock, 9), _run(st, 9))
    assert [h.data_ptr() for h in st._dram_stage.host] == host


def test_a_capturing_stream_stands_down(kernel, monkeypatch):
    st = _tier()
    ds.enable_dram_staging(_model(st))
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    x, idx, w = _inputs(9)
    flat = idx.reshape(-1)
    cr = (~st.is_hot[flat]).nonzero(as_tuple=False).view(-1)
    with torch.no_grad():
        st._stage_cold_early(x, flat, cr, torch.device("cuda"))
    assert st._dram_stage.stats["skipped"]["capture"] == 1 and st._staged is None


def test_cuda_and_cuda_0_share_one_stage(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert ds._norm_device("cuda") == ds._norm_device("cuda:0") == torch.device("cuda", 0)
    assert ds._norm_device("cpu") == torch.device("cpu")


def test_disabling_the_hybrid_tier_detaches_the_staging(monkeypatch):
    import sys
    from experts4bit_qlora.engines import hybrid
    monkeypatch.setitem(sys.modules, "cpu_grouped", types.SimpleNamespace(pool_stop=lambda: None))
    seen = []
    monkeypatch.setattr(ds, "disable_dram_staging", lambda model: seen.append(model) or 0)
    m = torch.nn.Sequential()
    hybrid.disable_hybrid_tier(m)
    assert seen == [m]


def test_early_copies_on_the_side_stream_before_the_resident_kernel(kernel, fake_cuda, monkeypatch):
    """Mode "early", through the real forward: the copy is issued on the side stream (after it waits for the last
    kernel's reads of the slot) BEFORE the resident kernel, the compute stream waits for it only at the cold kernel,
    and no kernel runs on the side stream (so a kernel package whose tile cache is not stream-aware is unaffected)."""
    log = fake_cuda
    st = _tier()
    ds.enable_dram_staging(_model(st), "early")
    _as_cuda(st._dram_stage)
    assert log == [("record_stream", "side")] * 4, "each device slot tensor is marked as the side stream's too"
    stub = hrm._fused_over_stack

    def kernel_marked(*a, **kw):
        log.append(("kernel",))
        return stub(*a, **kw)
    marks = []
    for seed in (1, 2):
        monkeypatch.setattr(hrm, "_fused_over_stack", stub)
        want = _run(_tier(), 9, seed)
        log.clear()
        monkeypatch.setattr(hrm, "_fused_over_stack", kernel_marked)
        assert torch.equal(want, _run(st, 9, seed))
        marks.append(list(log))
    gather = [("gather_seg",)] * 4
    side_copy = [("on", "side")] + [("copy_seg",)] * 4 + [("off", "side")]
    first, second = marks
    after = ("stream_wait_stream", "side", "compute")      # ordered after the compute stream as it stands
    assert first == gather + [after] + side_copy + [("record", "landed", "side"), ("kernel",),
                                                    ("stream_wait", "compute", "landed"), ("kernel",),
                                                    ("record", "consumed", "compute")], first
    assert second == [("host_wait", "landed")] + gather + [after, ("stream_wait", "side", "consumed")] + side_copy + [
        ("record", "landed", "side"), ("kernel",), ("stream_wait", "compute", "landed"), ("kernel",),
        ("record", "consumed", "compute")], second
    assert st._dram_stage.stats["early"] == 2


def test_early_leaves_the_resident_dispatch_unchanged_when_it_stands_down(kernel):
    """A stand-down in "early" issues nothing: the stock route runs, bitwise."""
    stock, staged = _tier(), _tier()
    ds.enable_dram_staging(_model(staged), "early", max_experts=1)
    assert torch.equal(_run(stock, 9), _run(staged, 9))
    s = staged._dram_stage.stats
    assert s["early"] == 0 and s["copies"] == 0 and s["skipped"]["oversize"] == 1
