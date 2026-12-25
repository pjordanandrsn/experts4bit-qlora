"""CUDA composition tests for the paired gnf4/e4b training changes."""
from contextlib import nullcontext

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from experts4bit_qlora import Experts4bit, enable_fast_train
from experts4bit_qlora.engines.offload import enable_expert_offload
from experts4bit_qlora.engines.resident_layers import resident_layers
from experts4bit_qlora.engines.row_staging import profiled_rows
from experts4bit_qlora.lora import ExpertsLoRA

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture
def layers(monkeypatch):
    pytest.importorskip("nf4_qlora")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA BF16")
    for k in ("E4B_BACKWARD_PREFETCH", "E4B_ROUTE_PLAN_REUSE", "E4B_ABSMAX_DQ", "E4B_CKPT_OFFLOAD"):
        monkeypatch.setenv(k, "0")
    monkeypatch.setenv("E4B_TRAIN_DET_GATHER", "1")
    torch.manual_seed(877)

    def layer():
        b = Experts4bit.from_float(torch.randn(8, 256, 256, device="cuda") * .01,
                                   torch.randn(8, 256, 128, device="cuda") * .01,
                                   compute_dtype=torch.bfloat16)
        m = ExpertsLoRA(b, r=4, dtype=torch.bfloat16).cuda()
        with torch.no_grad():
            m.gate_up_lora_B.normal_(std=.01)
            m.down_lora_B.normal_(std=.01)
        enable_expert_offload(m, "cuda", pin=True)
        assert enable_fast_train(m, dgrad=True, absmax_dq=False) == 1
        return m

    blocks = [layer(), layer()]
    yield blocks
    for m in blocks:
        m._offload.evict()


def test_resident_and_recompute_rows(layers, monkeypatch):
    if not hasattr(pytest.importorskip("nf4_qlora"), "ExpertRowOrder"):
        pytest.skip("requires ExpertRowOrder")
    a, b = layers
    x = torch.randn(16, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.rand(16, 2, device="cuda", requires_grad=True)
    routes = torch.tensor([[0, 2], [1, 3]] * 8, device="cuda")
    params = tuple(p for m in layers for p in m.parameters(recurse=False))
    dy = torch.randn_like(x)

    def step():
        y = x
        for m in layers:
            y = y + checkpoint(m, y, routes, w, use_reentrant=False)
        return (y.detach(),) + torch.autograd.grad(y, (x, w, *params), dy)

    with monkeypatch.context() as mp:
        mp.setenv("E4B_TRAIN_EXACT_ROWS", "0")
        ref = step()
    assert all(t.isfinite().all() and t.count_nonzero() for t in ref)
    for m in layers:
        m._offload.evict()
    with resident_layers(layers, [1], max_bytes=2 << 20):
        for miss in (None, 0, 2, 4):
            with profiled_rows(a, reversed(range(8)), spans=8, max_host_bytes=2 << 20) as p:
                context = (nullcontext() if miss is None else
                           p.prefetch_on_recompute(b, predict=lambda ids: [i + miss for i in ids]))
                with context:
                    assert all(torch.equal(u, v) for u, v in zip(step(), ref))
                    assert p.stats["used"] == int(miss is not None)
                    assert p.stats["missed_rows"] == (miss or 0)
                    assert b._offload.staged
                    for name, src in a._offload.home.items():
                        assert torch.equal(a.state_dict()["base." + name], src)
                a._offload.evict()
                assert p.prefetch([0, 1])
            assert p.pending is None and p.stats["unused"] == 1
            with pytest.raises(RuntimeError):
                p.require([3])
    assert all(not m._offload.staged for m in layers)
    assert all(torch.equal(u, v) for u, v in zip(step(), ref))


def test_budget_rollback_stream_and_source_guards(layers, monkeypatch):
    if not hasattr(pytest.importorskip("nf4_qlora"), "ExpertRowOrder"):
        pytest.skip("requires ExpertRowOrder")
    a, b = layers
    cap = a._offload._stage_nbytes
    with pytest.raises(MemoryError), resident_layers(layers, [0, 1], max_bytes=cap):
        pytest.fail()
    with pytest.raises(MemoryError), profiled_rows(a, reversed(range(8)), max_host_bytes=cap-1):
        pytest.fail()
    with pytest.raises(LookupError), resident_layers(layers, [0], max_bytes=cap):
        with pytest.raises(ValueError), profiled_rows(a, range(8), max_host_bytes=0):
            pytest.fail()
        raise LookupError
    assert not a._offload.staged
    with profiled_rows(a, range(8), max_host_bytes=0) as p:
        with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError):
            p.prefetch([0])
        with monkeypatch.context() as mp:
            mp.setenv("E4B_ROUTE_PLAN_REUSE", "1")
            with pytest.raises(RuntimeError):
                p.require([0])
        a._offload.home["gate_up_proj"].zero_()
        with pytest.raises(RuntimeError):
            p.require([0])


def test_exact_default_matches_bulk_and_repairs_changed_routes(layers, monkeypatch):
    a, _ = layers
    h = a._offload
    x = torch.randn(16, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.rand(16, 2, device="cuda", requires_grad=True)
    routes = torch.tensor([[0, 2], [1, 3]] * 8, device="cuda")
    args = (x, w, *a.parameters(recurse=False))
    dy = torch.randn_like(x)

    def step():
        y = checkpoint(a, x, routes, w, use_reentrant=False)
        return (y.detach(), *torch.autograd.grad(y, args, dy))

    monkeypatch.setenv("E4B_TRAIN_EXACT_ROWS", "0")
    ref = step()
    assert h._last_stage_nbytes == h._stage_nbytes
    h.evict()
    monkeypatch.delenv("E4B_TRAIN_EXACT_ROWS")
    assert all(torch.equal(u, v) for u, v in zip(step(), ref))
    assert h._last_stage_policy == "exact"
    assert h._last_stage_nbytes * 2 == h._stage_nbytes
    assert h._exact_rows == {0, 1, 2, 3}
    for name, src in h.home.items():
        assert torch.equal(a.state_dict()["base." + name], src)
    h._require_exact([4, 7])
    assert h._exact_rows == {4, 7}
    h._require_exact([1, 2, 3])
    for name, src in h.home.items():
        actual = getattr(h.base, name).view(8, -1)[1:4]
        assert torch.equal(actual.cpu(), src.view(8, -1)[1:4])
    h.stage()
    assert h._exact_rows is None and h._last_stage_nbytes == h._stage_nbytes
    h.evict()
    a.eval()
    with torch.no_grad():
        a(x, routes, w)
    assert h._last_stage_nbytes == h._stage_nbytes
    a.train()
    monkeypatch.setenv("E4B_BACKWARD_PREFETCH", "1")
    a(x, routes, w)
    assert h._last_stage_nbytes == h._stage_nbytes
