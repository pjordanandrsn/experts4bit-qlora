# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
# ruff: noqa: F811  -- pytest fixtures imported below are used as arguments
"""Exact-row staging on the CPU stand-in. Keep the registered BPF test count unchanged."""
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from experts4bit_qlora import lora
from experts4bit_qlora.engines import expert_profile, fast, offload, row_staging
from experts4bit_qlora.engines.offload import _ExpertOffload, hold_forward_residency, offload_handles
from test_backward_prefetch import E, N_LAYERS, TOP_K, WEIGHTS, _batches, _env, _load, _same_bytes, _step, ckpt  # noqa: F401
from test_offload_stats_arena import _install_fake_events


@pytest.fixture
def exact(monkeypatch):
    """Let exact-row staging run on the CPU: only eligibility and stream identity are simulated. The row selection, the copies,
    the checkpoint and both frozen projections are the shipped code on the stand-in kernel, and a row nobody copied reads as
    nan. The list says for each exact copy whether a backward made it."""
    eligible, copies = _ExpertOffload._can_defer_exact, []

    def can_defer(handle, mod):
        with patch.object(handle, "device", torch.device("cuda")), patch.object(handle, "pinned", True):
            return eligible(handle, mod)

    def poisoned(handle):
        copies.append(offload._in_backward())
        return {n: torch.full_like(t, float("nan") if t.is_floating_point() else 0) for n, t in handle.home.items()}

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    monkeypatch.setattr(_ExpertOffload, "_can_defer_exact", can_defer)
    monkeypatch.setattr(_ExpertOffload, "_alloc_dest", poisoned)
    return copies


def _model(ckpt, monkeypatch, *, reentrant=True, reroute=False):
    """The tiny model on the fused training path; ``reroute``: a recompute asks for other experts than its forward did."""
    monkeypatch.setenv("E4B_OFFLOAD_ARENA", "0")
    monkeypatch.setenv("E4B_DOWN_SKIP", "0")
    model = _load(ckpt)
    assert fast.disable_fast_train(model) == N_LAYERS
    monkeypatch.setenv("E4B_CKPT_OFFLOAD", "1" if reentrant else "0")
    assert fast.enable_fast_train(model, dgrad=True, absmax_dq=False) == N_LAYERS

    def other_experts(mod, args):
        x, ids, weights = args
        start = TOP_K if offload._in_backward() else 0
        return x, torch.arange(start, start + TOP_K, dtype=ids.dtype).expand_as(ids), weights

    if reroute:
        for layer in model.model.layers:
            layer.mlp.experts.register_forward_pre_hook(other_experts)
    return model


def test_layer_major_recompute_cannot_replace_a_held_stack_with_partial_rows(ckpt, monkeypatch, exact):
    """Non-reentrant backward reads the original graph's rows even when recompute routes elsewhere."""
    model = _model(ckpt, monkeypatch, reentrant=False, reroute=True)
    monkeypatch.setenv("E4B_TRAIN_EXACT_ROWS", "0")
    stock = _step(model, "stock")
    ref = _step(model, "layer_major")
    assert all(torch.isfinite(g).all() for g in ref[1].values())
    monkeypatch.delenv("E4B_TRAIN_EXACT_ROWS")
    _same_bytes(ref, _step(model, "layer_major"))
    assert not exact
    _same_bytes(stock, _step(model, "stock"))
    assert set(exact) == {True, False}  # the same model can still stage exact rows outside layer-major


def _hold(model, monkeypatch):
    """A loop of one's own: every micro-batch's forward under one hold, the backward after it."""
    with hold_forward_residency(offload_handles(model)):
        losses = [model(**b).loss * w for b, w in zip(_batches(), WEIGHTS)]
    sum(losses).backward()
    return losses


def _prefetch_off_between(model, monkeypatch):
    """Backward prefetch on while the forward runs (it stages whole layers), off again before the backward."""
    monkeypatch.setenv("E4B_BACKWARD_PREFETCH", "1")
    loss = model(**_batches()[0]).loss
    monkeypatch.setenv("E4B_BACKWARD_PREFETCH", "0")
    loss.backward()
    return [loss]


def _switch_on_between(model, monkeypatch):
    """Whole layers asked for in the forward, exact rows again before the backward."""
    now = os.environ.get("E4B_TRAIN_EXACT_ROWS")
    monkeypatch.setenv("E4B_TRAIN_EXACT_ROWS", "0")
    loss = model(**_batches()[0]).loss
    monkeypatch.setenv("E4B_TRAIN_EXACT_ROWS", now or "1")
    loss.backward()
    return [loss]


@pytest.mark.parametrize("step", [_hold, _prefetch_off_between, _switch_on_between])
def test_a_forward_staged_whole_still_checks_its_rows_in_backward(ckpt, monkeypatch, exact, step):
    """The forward staged the whole layer, the recompute only its own rows, and it routed elsewhere. The first graph's backward
    must fetch its rows, not read what was never copied."""
    model, out = _model(ckpt, monkeypatch, reentrant=False, reroute=True), []
    for rows in ("0", "1"):
        monkeypatch.setenv("E4B_TRAIN_EXACT_ROWS", rows)
        model.zero_grad(set_to_none=True)
        losses = [x.detach() for x in step(model, monkeypatch)]
        out.append((losses, {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}))
        assert bool(exact) == (rows == "1")
    assert set(exact) == {True}          # exact rows in the backward alone
    assert all(torch.isfinite(g).all() for g in out[1][1].values())
    _same_bytes(*out)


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


def _is_whole(handle):
    """Every tensor on the device holds the complete host copy: nothing missing, nothing poisoned."""
    return handle.staged and all(torch.equal(getattr(handle.base, n), t) for n, t in handle.home.items())


def test_a_partial_buffer_is_never_taken_for_a_whole_layer(ckpt, monkeypatch, exact):
    """What an exact stage leaves behind: gone with an evict, replaced by a whole-layer stage, and never in a ``state_dict``."""
    model = _model(ckpt, monkeypatch)
    handle, mod = offload_handles(model)[0], model.model.layers[0].mlp.experts
    handle._require_exact([0, 1])
    assert handle.staged and not _is_whole(handle) and handle._exact_rows == {0, 1}
    saved = mod.state_dict()
    assert all(saved["base." + n] is t for n, t in handle.home.items())
    handle.stage()
    assert _is_whole(handle) and handle._exact_rows is None
    handle._require_exact([2])
    handle.evict()
    assert not handle.staged and handle._exact_rows is None
    handle._require_exact([2])                             # an evaluation right after a backward left its rows staged
    model.eval()
    seen = []
    hook = mod.register_forward_pre_hook(lambda m, args: seen.append(_is_whole(handle)))
    with torch.no_grad():
        model(**_batches()[0])
    hook.remove()
    assert seen == [True]


@pytest.mark.parametrize("before", ["exact", "whole"])
def test_an_exact_stage_frees_the_layer_before_it(ckpt, monkeypatch, exact, before):
    """One layer's experts on the device at a time, however the previous layer got there."""
    first, second = offload_handles(_model(ckpt, monkeypatch))[:2]
    first._require_exact([0]) if before == "exact" else first.stage()
    second._require_exact([1])
    assert not first.staged and second.staged and _ExpertOffload._resident is second


def test_a_held_layer_is_staged_whole(ckpt, monkeypatch, exact):
    """Micro-batches share a held layer and route differently, so a hold never defers to one micro-batch's rows."""
    model = _model(ckpt, monkeypatch)
    handles = offload_handles(model)
    with hold_forward_residency(handles):
        for b in _batches():
            model(**b)
            assert _is_whole(handles[-1])
    assert not exact


@pytest.mark.parametrize("reentrant", [True, False])
def test_each_projection_checks_its_rows_in_backward(ckpt, monkeypatch, exact, reentrant):
    """Every layer is dropped between the two reads of its backward, after down's and before gate and up's, as a stage of another
    model would: the second read must fetch the rows again."""
    model, drops, epilogue = _model(ckpt, monkeypatch, reentrant=reentrant), [], lora._epilogue
    ref, once = _step(model, "stock"), len(exact)

    def dropped_after_down(base, proj):
        h = epilogue(base, proj)
        if h.requires_grad:            # its gradient is complete once down's backward has run
            h.register_hook(lambda g: drops.append(_ExpertOffload._resident.evict()))
        return h

    monkeypatch.setattr(lora, "_epilogue", dropped_after_down)
    _same_bytes(ref, _step(model, "stock"))
    assert len(drops) == N_LAYERS * len(WEIGHTS) and len(exact) == 2 * once + len(drops)


def test_training_says_once_which_staging_it_took_and_why(ckpt, monkeypatch, exact, capsys):
    """One line for each mode and reason in a process, however many layers and steps run; none for an evaluation."""
    monkeypatch.setattr(offload, "_STAGING_SAID", set())
    model = _model(ckpt, monkeypatch)

    def said(run):
        capsys.readouterr()
        run()
        return [line.split("] ", 1)[1] for line in capsys.readouterr().out.splitlines() if "expert staging in training" in line]

    def evaluate():
        model.eval()
        with torch.no_grad():
            model(**_batches()[0])
        model.train()

    rows = "expert staging in training: only the rows of the routed experts"
    whole = "expert staging in training: whole layers, because "
    assert said(evaluate) == []
    assert said(lambda: _step(model, "stock")) == [rows]
    assert said(lambda: _step(model, "stock")) == []
    assert said(lambda: _step(model, "layer_major")) == [whole + "a layer-major step shares each layer between its micro-batches"]
    reasons = {"E4B_TRAIN_EXACT_ROWS": ("0", "E4B_TRAIN_EXACT_ROWS is off"),
               "E4B_BACKWARD_PREFETCH": ("1", "E4B_BACKWARD_PREFETCH copies the next layer ahead"),
               "E4B_ROUTE_PLAN_REUSE": ("1", "E4B_ROUTE_PLAN_REUSE is on"),
               "E4B_DOWN_SKIP": ("1", "E4B_DOWN_SKIP is on")}
    for name, (value, why) in reasons.items():
        with monkeypatch.context() as mp:
            mp.setenv(name, value)
            assert said(lambda: model(**_batches()[0])) == [whole + why], name
    assert said(lambda: _step(model, "stock")) == []
    assert fast.disable_fast_train(model) == N_LAYERS
    assert said(lambda: model(**_batches()[0])) == [whole + "only enable_fast_train(dgrad=True) knows the rows before it reads them"]


def _rows_for(monkeypatch, sizes, budget, *, order=range(8)):
    """A profiled-rows policy over one layer of host tensors ``{name: bytes per expert}``, with the CUDA checks stood in for."""
    home = {n: torch.arange(8 * b // 4, dtype=torch.float32).view(8, -1) for n, b in sizes.items()}
    handle = SimpleNamespace(home=home, base=SimpleNamespace(num_experts=8), device=torch.device("cpu"),
                             _stage_nbytes=8 * sum(sizes.values()))
    layout, plain, pinned = SimpleNamespace(order=tuple(order), plan=lambda ids, spans: []), torch.empty_like, []

    def pin(t, *, pin_memory=False, **kw):
        if pin_memory:
            pinned.append(t.numel() * t.element_size())
        return plain(t, **kw)

    monkeypatch.setattr(row_staging, "_check_plain", lambda module: handle)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    monkeypatch.setattr(torch, "empty_like", pin)
    return row_staging._Rows(None, layout, 4, budget), pinned


def test_the_host_budget_counts_the_pinned_blocks_not_the_payload(monkeypatch):
    """PyTorch pins in powers of two, tensor by tensor. Qwen3-30B-A3B's layer in KiB for MiB: 324 of rows take 432."""
    sizes = {"gate_up_proj": 192 << 7, "down_proj": 96 << 7, "gate_up_absmax": 24 << 7, "down_absmax": 12 << 7}
    payload, blocks = 324 << 10, 432 << 10
    for budget in (payload, blocks - 1):
        with pytest.raises(MemoryError, match=str(blocks)):
            _rows_for(monkeypatch, sizes, budget, order=reversed(range(8)))
    rows, pinned = _rows_for(monkeypatch, sizes, blocks, order=reversed(range(8)))
    assert sum(pinned) == payload and rows.stats["host_bytes"] == blocks
    assert all(torch.equal(rows.host[n], rows.h.home[n].flip(0)) for n in sizes)
    rows, pinned = _rows_for(monkeypatch, sizes, 0)                  # the stored order needs no second copy
    assert not pinned and rows.stats["host_bytes"] == 0


def test_the_base_fingerprint_does_not_read_a_partial_stack(ckpt, monkeypatch, exact):
    """A stock step leaves its first layer staged with the routed rows alone. The adapter's manifest is written right then, and it
    is about the whole base in host memory."""
    from experts4bit_qlora.adapter_schema import quant_fingerprint

    model = _model(ckpt, monkeypatch, reroute=True)            # a step that asks for some experts only
    before = quant_fingerprint(model, "experts", source="offload_homes")["sha256"]
    _step(model, "stock")
    left = [h for h in offload_handles(model) if h.staged]
    assert exact and [h._exact_rows is not None and len(h._exact_rows) < E for h in left] == [True]
    assert quant_fingerprint(model, "experts", source="offload_homes")["sha256"] == before
    with pytest.raises(ValueError, match="evicted to host memory"):
        quant_fingerprint(model, "experts", source="resident")
    left[0].home["down_proj"].view(-1)[0] ^= 1
    assert quant_fingerprint(model, "experts", source="offload_homes")["sha256"] != before
