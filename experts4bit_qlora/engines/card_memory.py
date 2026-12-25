# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""A nearly full card: the driver's own out-of-memory error, and room for the driver where it is asked for.

PyTorch's allocator keeps freed memory for its next requests. It gives that memory back when one of its OWN allocations fails, not when CUDA
itself needs some, for a stream, an event or a kernel's code. On a 12 GB card a training step can leave CUDA a few tens of MiB, and a failure
there is no ``torch.cuda.OutOfMemoryError`` (lane CC12, ``bench/cc12/RESULTS-cc12.md``).
"""
from __future__ import annotations

import os

import torch

#: MiB of the card the trainer keeps away from PyTorch, on any card. Unset or 0: none. Lane CC12 measured 256 on two 12 GB cards.
MARGIN_ENV = "E4B_DRIVER_MARGIN_MIB"

_CUDA_OUT_OF_MEMORY = 2                                               # cudaErrorMemoryAllocation


def is_out_of_memory(error: BaseException) -> bool:
    """Whether the card ran out of memory: PyTorch's own error, or CUDA's, which PyTorch raises as ``torch.AcceleratorError`` (from 2.8 on).

    That class carries every CUDA error, so it counts only with CUDA's text for this one and, where the error has a code, with its code."""
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    accelerator = getattr(torch, "AcceleratorError", None)
    if accelerator is None or type(error) is not accelerator:
        return False
    return str(error).startswith("CUDA error: out of memory") and getattr(error, "error_code", None) in (None, _CUDA_OUT_OF_MEMORY)


def margin_bytes() -> int:
    """The margin that :data:`MARGIN_ENV` asks for."""
    asked = os.environ.get(MARGIN_ENV, "").strip()
    if not asked:
        return 0
    if not asked.isdecimal():
        raise ValueError(f"{MARGIN_ENV}={asked!r}: MiB as a whole number, 0 for none")
    return int(asked) << 20


def leave_room_for_the_driver(device) -> "dict | None":
    """Cap what PyTorch may hold on ``device`` so that the margin is left free, and return the figures in bytes; ``None`` where nothing is capped.

    The cap is the card less the margin and less what is outside PyTorch now (CUDA's own memory, other programs). What they take later comes
    out of the margin. At the cap PyTorch first gives back what it only keeps, and raises its own out-of-memory error if that does not do. A
    lower cap that is already set stays.

    A cap alone frees nothing: PyTorch looks at it when it next asks for memory. So where it already holds more, it is made to give back what it
    only keeps, and the figures are those after that. ``free`` is what the card then has, which can still be less than the margin."""
    device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    if device.type != "cuda":
        return None
    card = torch.cuda.current_device() if device.index is None else device.index          # PyTorch reads and sets its limit by number only
    margin = margin_bytes()
    if not margin:
        return None
    fraction = getattr(torch.cuda.memory, "get_per_process_memory_fraction", None)          # an older PyTorch cannot say what it was set to
    for emptied in (False, True):
        free, total = torch.cuda.mem_get_info(card)
        reserved = torch.cuda.memory_reserved(card)
        outside = total - free - reserved
        cap = total - outside - margin
        if fraction is not None:
            cap = min(cap, int(fraction(card) * total))
        if reserved <= cap or emptied:
            break
        torch.cuda.empty_cache()
    if cap <= torch.cuda.memory_allocated(card):
        raise ValueError(f"{MARGIN_ENV}: a margin of {margin >> 20} MiB leaves PyTorch less than it already uses on this card")
    torch.cuda.set_per_process_memory_fraction(cap / total, card)
    return {"total": total, "outside": outside, "margin": margin, "cap": cap, "free": free}
