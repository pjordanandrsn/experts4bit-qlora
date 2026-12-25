# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
# ruff: noqa: F811  -- pytest fixtures imported below are used as arguments
"""``release_staged_experts`` after a step that died in its backward, on the CPU stand-ins of tests/test_backward_prefetch.py. Not in that file:
lanes BPF, BIX and BXS registered how many tests it holds."""
import types

import pytest
from test_backward_prefetch import _env, _load, _reset_offload_state, _same_bytes, _step, ckpt  # noqa: F401

from experts4bit_qlora.engines import offload
from experts4bit_qlora.engines.offload import BPF_ENV, _ExpertOffload, offload_handles


@pytest.mark.parametrize("group", [1, 2])
@pytest.mark.parametrize("where", ["_bpf_copy_stream", "_bpf_copy", "Event"])
@pytest.mark.parametrize("nth", [1, 2])
def test_a_step_that_dies_in_its_backward_leaves_nothing_once_released(ckpt, monkeypatch, where, nth, group):
    """The driver's error where a prefetch is issued: after zero_grad and the release no gradient, staged layer or copy is left, and the
    same step gives a fresh model's bytes. ``Event`` fails after the copy was made and before it is marked pending."""
    monkeypatch.setenv(BPF_ENV, "1")
    clean = _load(ckpt)
    _step(clean, "layer_major", group)
    want = _step(clean, "layer_major", group)
    _reset_offload_state()
    model = _load(ckpt)
    hs = offload_handles(model)
    _step(model, "layer_major", group)                               # learns the order, so the next backward prefetches

    class Died(RuntimeError):
        pass

    calls = []

    def dies(real):
        def call(*a, **k):
            calls.append(1)
            if len(calls) == nth:
                raise Died("CUDA error: out of memory")
            return real(*a, **k)
        return call

    with monkeypatch.context() as m:
        if where == "Event":
            m.setattr(offload, "_bpf_copy_stream", lambda device: object())
            m.setattr(_ExpertOffload, "_bpf_copy", lambda self, stream, real=_ExpertOffload._bpf_copy: real(self, None))
            m.setattr(offload.torch.cuda, "Event", dies(lambda *a, **k: types.SimpleNamespace(
                record=lambda s: None, query=lambda: True)))
            m.setattr(_ExpertOffload, "_consume_ready_event", lambda self: None)
        elif where == "_bpf_copy":
            m.setattr(_ExpertOffload, where, dies(_ExpertOffload._bpf_copy))
        else:
            m.setattr(offload, where, dies(offload._bpf_copy_stream))
        with pytest.raises(Died):
            _step(model, "layer_major", group)
        assert sum(h.staged for h in hs) >= 1                         # what the failed step left behind
        assert (where == "Event") == any(h._bpf_dst is not None and not h._bpf_pending for h in hs)
        model.zero_grad(set_to_none=True)
        assert offload.release_staged_experts(model) >= 1
    assert not any(h.staged or h._bpf_pending or h._held or h._bpf_dst is not None or h.ready_event is not None for h in hs)
    assert _ExpertOffload._resident is None and not _ExpertOffload._staged_now
    assert all(getattr(h.base, n).numel() == 0 for h in hs for n in h._param_names + h._buffer_names)
    assert all(p.grad is None for p in model.parameters())
    assert offload.release_staged_experts(model) == 0
    _same_bytes(_step(model, "layer_major", group), want)
