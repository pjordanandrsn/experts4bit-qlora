# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The error for a second gradient that a hand-written backward would lose (#2392).

A backward runs with grad mode on only under ``create_graph=True``, so ``torch.is_grad_enabled()`` is the whole cost in ordinary training:
each backward makes that one test, and comes here only where a part of the second gradient may be missing. It judges by the inputs that
need a gradient, not by those a caller asks for, so it can refuse a case that would have been right. The checkpoint always refuses."""
from __future__ import annotations

#: The way out for everything ``enable_fast_train`` switches on. One switch alone is not enough: the parts are on together. PyTorch's fused
#: attention kernels have no second gradient either, and PyTorch says so.
UNFUSED = "Call disable_fast_train(model) first: with eager attention, the forward it restores supports create_graph=True."


def refuse_second_gradient(part: str, way_out: str):
    raise RuntimeError(f"create_graph=True is not supported by {part}: its second gradients would be wrong. {way_out}")
