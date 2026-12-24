# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
# ruff: noqa: F811  -- pytest fixtures imported from tests/test_backward_index_cache.py are used as arguments
"""``layer_major_step(..., route_group=g)`` with the backward index cache and backward prefetch at their defaults (on).

``route_group`` builds a group's plans in one read and cuts them apart, so the sizes and expert ids it hands the kernels must
be the values ``route_group=1`` hands them, or the cache misses and the backward uploads again. Over grouped-nf4-gemm's real
upload memo with its device layer stood in (tests/test_backward_index_cache.py). Apart from
tests/test_layer_major_route_group.py, whose collected count is a premise of lane RGP and whose stand-in has no memo.
"""
import pytest

pytest.importorskip("bitsandbytes")

import torch  # noqa: E402
from test_backward_index_cache import (  # noqa: E402,F401
    ENV, M, N_LAYERS, UPLOADS, WEIGHTS, _batches, _env, _load, ckpt, fake, ng)

from experts4bit_qlora.engines import index_cache  # noqa: E402
from experts4bit_qlora.engines.layer_major import layer_major_step  # noqa: E402
from experts4bit_qlora.engines.offload import BPF_ENV  # noqa: E402


def _run(model, **kw):
    model.zero_grad(set_to_none=True)
    UPLOADS.clear()
    index_cache.reset_index_cache_stats()
    losses = [x.clone() for x in layer_major_step(model, _batches(), WEIGHTS, **kw)]
    return losses, {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}, list(UPLOADS), dict(index_cache.STATS)


@pytest.mark.parametrize("reuse", [False, True])
def test_the_index_cache_serves_a_shared_groups_backward(ckpt, monkeypatch, fake, reuse):
    if reuse:
        monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "1")
    model = _load(ckpt)
    off = _run(model)
    assert any(back for back, _ in off[2])                            # the control: without the cache the backward uploads
    monkeypatch.delenv(ENV)
    monkeypatch.delenv(BPF_ENV)
    _run(model), _run(model, route_group=M), _run(model)              # the guards, and the prefetch's learning backward
    one, shared = _run(model), _run(model, route_group=M)
    assert one[3]["steps"] == shared[3]["steps"] == 1 and shared[3]["capacity"] == index_cache.capacity(N_LAYERS, M, 1)
    assert shared[3] == one[3] and shared[2] == one[2] and not any(back for back, _ in shared[2])
    assert all(torch.equal(a, b) for a, b in zip(shared[0], one[0])) and shared[1].keys() == one[1].keys()
    assert all(torch.equal(shared[1][n], g) for n, g in one[1].items())
