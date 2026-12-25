"""Budgeted whole-layer GPU residency for otherwise host-offloaded NF4 training."""
from contextlib import contextmanager

import torch

from .row_staging import _check_plain


@contextmanager
def resident_layers(model, indices, *, max_bytes, reserve_bytes=0):
    """Keep the specified decoder layers' complete expert stacks on one GPU.

    Both budgets are bytes. The caller supplies a workspace allowance in
    reserve_bytes, accounting for activations, gradients, temporary staging and
    other users. The check reserves no CUDA memory on behalf of other callers.
    Pass a causal LM or its sequence of decoder layers. Use a single CUDA
    stream and complete any backward inside the scope. Existing host homes
    are preserved. The scope releases all of its copies on exit or failure.
    """
    blocks = model.model.layers if hasattr(model, "model") else model
    ids = tuple(indices)
    if (not ids or len(set(ids)) != len(ids)
            or any(type(i) is not int or not 0 <= i < len(blocks) for i in ids)):
        raise ValueError("expected distinct, valid layer indices")
    if any(type(n) is not int or n < 0 for n in (max_bytes, reserve_bytes)):
        raise ValueError("expected non-negative byte budgets")
    selected = []
    for idx in ids:
        candidates = [m for m in blocks[idx].modules() if getattr(m, "_offload", None) is not None]
        if len(candidates) != 1:
            raise ValueError("expected one offloaded expert stack per chosen layer")
        selected.append(_check_plain(candidates[0]))
    dev = selected[0].device
    if len(set(selected)) != len(ids) or any(h.device != dev for h in selected):
        raise ValueError("expected distinct stacks on one device")
    required = sum(h._stage_nbytes for h in selected)
    if required > max_bytes:
        raise MemoryError(f"selected layers require {required} bytes, budget is {max_bytes}")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("resident_layers cannot be entered during graph capture")
    free, _ = torch.cuda.mem_get_info(dev)
    if required + reserve_bytes > free:
        raise MemoryError(f"insufficient free memory for layers plus workspace ({free} bytes free)")
    owner = torch.cuda.current_stream(dev)
    changed = []
    try:
        for h in selected:
            h.evict()
            changed.append(h)
            h._copy_home_to_device()
            h._keep_resident = owner
        yield dict(indices=ids, bytes=required, free_before=free, reserve=reserve_bytes)
    finally:
        for h in reversed(changed):
            h._keep_resident = None
            h.evict()
