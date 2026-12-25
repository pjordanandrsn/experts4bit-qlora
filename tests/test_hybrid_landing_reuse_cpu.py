# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The cold tier's landing buffers are REUSED: a slot that held one expert is refilled with another, by a demand read
or by a speculative one issued from another thread, while the CPU kernel reads rows of the same stacks. What a
reader must never observe is another expert's bytes under its own expert's name.

On the kernel side that rests on three invariants (the tier's demand window, its slot generations, and
publish-after-fill). This file pins the handoff on THIS side of it, on the CPU: the real hybrid tier with every
expert on NVMe and executed on the CPU, at a geometry whose arena takes the direct (preadv-scatter) landing, so each
fill is written straight into the kernel-shaped stacks the next GEMV indexes. ``tests/test_hybrid_cold_dest.py`` pins
the direct landing against the copy landing and DRAM on CUDA only, on one token and with no slot ever refilled.

Every comparison is BITWISE against the same step served with every expert resident in DRAM: one kernel, the same
packed bytes, so any difference is a slot read under the wrong name. Row counts are held fixed per step.
"""
import threading

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("bitsandbytes", reason="Experts4bit quantization needs bnb")
pytest.importorskip("nvme_arena", reason="needs the kernel package's N-series")
nvme_residency = pytest.importorskip("nvme_residency")
pytest.importorskip("cpu_grouped")
pytest.importorskip("cold_cpu_view", reason="needs a kernel package carrying the cold CPU destination")

import test_hybrid_cold_dest as tc  # noqa: E402

from experts4bit_qlora.engines import hot_residency as hr  # noqa: E402
from experts4bit_qlora.engines import hybrid as hy  # noqa: E402

E, K, H = tc.E, tc.K, tc.SCATTER_H
ALL = list(range(E))
LANDINGS = {"direct": True, "copy": False}


@pytest.fixture
def cpu_tier(tmp_path, monkeypatch):
    """``serve(dram, nvme, hot_rows, direct, protected_rows=None) -> model`` over one baked layer whose arena CAN
    scatter. The cold tier's landing buffer is unpinned (pinned host memory needs a driver) and the GPU kernel is
    replaced by a refusal: every row here runs the CPU arithmetic."""
    _mod, path, _index = tc._bake_one_layer(tmp_path, tc.SCATTER_INTER, tc.SCATTER_H)
    real = nvme_residency.ColdTier

    class CpuTier(real):
        def __init__(self, *a, **k):
            k["pinned"] = False
            super().__init__(*a, **k)

    def _no_gpu_kernel(*a, **k):
        raise AssertionError("a row reached the GPU kernel: this file exercises the CPU landing only")

    monkeypatch.setattr(nvme_residency, "ColdTier", CpuTier)
    monkeypatch.setattr(hr, "_fused_over_stack", _no_gpu_kernel)
    served = []

    def serve(dram, nvme, hot_rows, direct, protected_rows=None):
        model = torch.nn.ModuleList([tc._Block(tc._module(11, tc.SCATTER_INTER, tc.SCATTER_H), seed=21, h=H)])
        assert hy.enable_hybrid_tier(model, path, tc._manifest({"vram": [], "dram": dram, "nvme": nvme}),
                                     hot_rows=hot_rows, device="cpu", cold_dest="cpu", cold_direct=direct,
                                     protected_rows=protected_rows, verbose=False) == 1
        served.append(model)
        return model

    yield serve
    for model in served:
        hy.disable_hybrid_tier(model)


def _steps(seed, routings):
    g = torch.Generator().manual_seed(seed)
    out = []
    for ids in routings:
        idx = torch.tensor(ids)
        out.append(((torch.randn(idx.shape[0], H, generator=g) * 0.3).to(torch.bfloat16), idx,
                    torch.rand(idx.shape[0], K, generator=g).to(torch.bfloat16)))
    return out


def _run(model, step):
    with torch.no_grad():
        return model[0].experts(*step)


#: Two tokens, top-2: four cold rows a step. Consecutive steps share no expert, then earlier ones come back.
ROUTINGS = [[[0, 1], [2, 3]], [[4, 5], [6, 7]], [[0, 1], [2, 3]], [[5, 2], [7, 0]], [[6, 4], [1, 3]],
            [[3, 7], [0, 5]], [[0, 1], [2, 3]]]


def test_the_fixture_takes_each_landing_it_is_asked_for(cpu_tier):
    """Calibrates the file: if this arena stopped scattering, the direct arm below would be the copy arm twice."""
    assert hy.cold_stats(cpu_tier([], ALL, E, True))["cold_landing"] == "direct-scatter"
    assert hy.cold_stats(cpu_tier([], ALL, E, False))["cold_landing"] == "copy"


@pytest.mark.parametrize("landing", sorted(LANDINGS))
@pytest.mark.parametrize("hot_rows,protected_rows", [(4, None), (6, None), (6, 4)])
def test_a_refilled_landing_row_is_never_read_under_the_wrong_name(cpu_tier, landing, hot_rows, protected_rows):
    """Every expert on NVMe and a tier smaller than the layer: each step evicts the previous step's rows and its
    fills land in the stack rows those experts occupied. ``protected_rows`` below ``hot_rows`` adds the reclaimable
    state, where a row is logically evicted, keeps its bytes and is resurrected without a read."""
    steps = _steps(590, ROUTINGS)
    resident = cpu_tier(ALL, [], E, True)
    want = [_run(resident, s) for s in steps]
    paged = cpu_tier([], ALL, hot_rows, LANDINGS[landing], protected_rows)
    got = [_run(paged, s) for s in steps]
    st = hy.cold_stats(paged)
    assert st["cold_landing"] == ("direct-scatter" if LANDINGS[landing] else "copy")
    assert st["cold_rows_cpu"] == 4 * len(steps) and st["cold_rows_gpu"] == 0
    assert st["evictions"] >= 8, st                 # slots were refilled, more than once around
    if protected_rows is not None:
        assert st["logical_evictions"] > 0, st      # the reclaimable path did run
    for n, (a, b) in enumerate(zip(got, want)):
        assert torch.equal(a, b), f"step {n} ({landing}, hot_rows {hot_rows}): a cold row was read under another name"
    assert not torch.equal(got[0], got[1]), "the steps are different functions, so the equality is not vacuous"


@pytest.mark.parametrize("landing", sorted(LANDINGS))
def test_speculative_fills_from_another_thread_never_change_a_step(cpu_tier, landing):
    """The prefetch worker's call, ``tier.ensure(layer, ids, speculative=True)``, issued from a second thread for
    the whole run: right guesses (the next step's experts), wrong ones, and repeats, into a tier with two rows of
    headroom beyond a step's four. A speculative fill may take any slot outside the latest demand request, and
    under the direct landing it writes the stacks the CPU kernel is reading other rows of."""
    steps = _steps(60, ROUTINGS * 6)
    resident = cpu_tier(ALL, [], E, True)
    want = [_run(resident, s) for s in steps]
    paged = cpu_tier([], ALL, 6, LANDINGS[landing])
    tier = paged[0].experts._e4b_cold_tier
    layer = int(paged[0].experts._e4b_arena_layer)
    stop, errors, calls = threading.Event(), [], [0]

    def warm():
        g = torch.Generator().manual_seed(7)
        while not stop.is_set():
            ids = torch.randperm(E, generator=g)[:2].tolist()
            try:
                tier.ensure(layer, ids, speculative=True)
            except Exception as exc:                # noqa: BLE001 - reported by the assert below
                errors.append(repr(exc))
                return
            calls[0] += 1

    worker = threading.Thread(target=warm, daemon=True)
    worker.start()
    try:
        got = [_run(paged, s) for s in steps]
    finally:
        stop.set()
        worker.join(timeout=30)
    assert not worker.is_alive() and not errors, errors
    assert calls[0] > 0 and tier.stats()["spec_misses"] > 0, "the second thread did fill rows while the steps ran"
    for n, (a, b) in enumerate(zip(got, want)):
        assert torch.equal(a, b), f"step {n} ({landing}): a speculative fill reached a row a step was reading"
