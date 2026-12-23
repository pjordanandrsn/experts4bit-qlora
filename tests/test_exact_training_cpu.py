# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
# ruff: noqa: F811  -- pytest fixtures imported below are used as arguments
"""Exact-row staging on the CPU stand-in. Keep the registered BPF test count unchanged."""
import json
from unittest.mock import patch

import pytest
import torch

from experts4bit_qlora.engines import expert_profile, fast, offload
from experts4bit_qlora.engines.offload import _ExpertOffload, offload_handles
from test_backward_prefetch import E, N_LAYERS, TOP_K, _env, _load, _same_bytes, _step, ckpt  # noqa: F401
from test_offload_stats_arena import _install_fake_events


def test_layer_major_recompute_cannot_replace_a_held_stack_with_partial_rows(ckpt, monkeypatch):
    """Non-reentrant backward reads the original graph's rows even when recompute routes elsewhere."""
    monkeypatch.setenv("E4B_OFFLOAD_ARENA", "0")
    model = _load(ckpt)
    assert fast.disable_fast_train(model) == N_LAYERS
    monkeypatch.setenv("E4B_CKPT_OFFLOAD", "0")
    monkeypatch.setenv("E4B_DOWN_SKIP", "0")
    assert fast.enable_fast_train(model, dgrad=True, absmax_dq=False) == N_LAYERS

    # Simulate only eligibility and stream identity. Keep the real row selection,
    # copies, checkpoint, and both frozen projections on the CPU stand-in.
    eligible = _ExpertOffload._can_defer_exact
    allocated = []

    def can_defer(handle, mod):
        with patch.object(handle, "device", torch.device("cuda")), patch.object(handle, "pinned", True):
            return eligible(handle, mod)

    def poisoned(handle):
        allocated.append(offload._in_backward())
        return {n: torch.full_like(t, float("nan") if t.is_floating_point() else 0) for n, t in handle.home.items()}

    def reroute(mod, args):
        x, ids, weights = args
        start = TOP_K if offload._in_backward() else 0
        return x, torch.arange(start, start + TOP_K, dtype=ids.dtype).expand_as(ids), weights

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    monkeypatch.setattr(_ExpertOffload, "_can_defer_exact", can_defer)
    monkeypatch.setattr(_ExpertOffload, "_alloc_dest", poisoned)
    for layer in model.model.layers:
        layer.mlp.experts.register_forward_pre_hook(reroute)
    monkeypatch.setenv("E4B_TRAIN_EXACT_ROWS", "0")
    stock = _step(model, "stock")
    ref = _step(model, "layer_major")
    assert all(torch.isfinite(g).all() for g in ref[1].values())
    monkeypatch.delenv("E4B_TRAIN_EXACT_ROWS")
    _same_bytes(ref, _step(model, "layer_major"))
    assert not allocated
    _same_bytes(stock, _step(model, "stock"))
    assert set(allocated) == {True, False}  # the same model can still stage exact rows outside layer-major


@pytest.mark.parametrize("stats", [False, True])
def test_expert_profile_counts_exact_transfers_once_per_miss(ckpt, monkeypatch, tmp_path, stats):
    """The layer profiler and the global counters should each see a miss exactly once."""
    model = _load(ckpt)
    handle, bulk = offload_handles(model)[:2]
    path = tmp_path / "profile.jsonl"
    monkeypatch.setenv("E4B_EXPERT_PROFILE", str(path))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _install_fake_events(monkeypatch)
    monkeypatch.setattr(expert_profile, "_STATE", None)
    monkeypatch.setattr(offload, "_STATS", None)
    if stats:
        monkeypatch.setenv("E4B_OFFLOAD_STATS", "1")
    assert expert_profile.attach(model)
    expert_profile._STATE["probes"][0].record_routing(torch.tensor([0, 1, 4, 1, 4, 2, 3]))
    handle._require_exact([0, 1, 4])
    handle._require_exact([1, 4])  # covered, no transfer
    handle._require_exact([2, 3])
    bulk.stage()  # a separate layer still reports a full transfer
    expert_profile.flush()
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    layers = [r for r in rows if r["row"] == "layer"]
    row_bytes = handle._stage_nbytes // E
    assert layers[0]["h2d_bytes"] == 5 * row_bytes
    assert layers[0]["stage_copies"] == 2
    counts = {r["expert_id"]: r["stage_copies"] for r in rows if r["row"] == "expert"}
    assert counts == {i: 1 for i in range(5)}
    assert layers[1]["h2d_bytes"] == bulk._stage_nbytes
    assert layers[1]["stage_copies"] == 1
    if stats:
        assert layers[0]["h2d_ms_by_policy"] == {"exact": 2.0}
        assert [(policy, size) for _, _, size, _, policy in offload._STATS.copies] == [
            ("routed", 3 * row_bytes), ("routed", 2 * row_bytes), ("sync", bulk._stage_nbytes)]
    else:
        assert offload._STATS is None
