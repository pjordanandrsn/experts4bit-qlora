# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""What a kept decoder layer does not hold: tensors that a cheap operation made from something held anyway.

A layer that :mod:`~experts4bit_qlora.engines.keep_layers` keeps is not recomputed, so autograd holds what its backward reads until then. On
Qwen3-30B-A3B that is 196 kB a position. Eight of those tensors come from one cheap operation on a tensor that is held as well. Here autograd
gets that operation and its inputs in their place, and runs it in the backward: 108 kB a position, and the same bytes in every gradient, since
it is the same operation on the same inputs.

The places that make such a tensor name it themselves::

    with again((h, torch.index_select, x, 0, rows)):         # h is x.index_select(0, rows)
        y = f(h)                                            # whatever f saves of h is saved as "select these rows of x again"

Outside a kept layer's forward :data:`KEEPING` is False and those places run as they always did. A recomputed layer must not come here: these are
autograd's saved-tensor hooks, and inside a non-reentrant checkpoint the inner hooks would win over the checkpoint's own."""
from __future__ import annotations

import contextlib
import os

import torch
import torch.nn.functional as F

#: True while a kept layer's forward runs (:func:`kept_layer_forward`), and only then.
KEEPING = False

#: grouped-nf4-gemm's compact adapter form, read at each call: the padded copy of the routed rows is made again in the backward too.
COMPACT = "NF4_QLORA_COMPACT_DELTA"


@contextlib.contextmanager
def kept_layer_forward():
    """The forward of one kept layer: :data:`KEEPING`, and the kernel's compact adapter form."""
    global KEEPING
    before, KEEPING = KEEPING, True
    compact = os.environ.get(COMPACT)
    os.environ[COMPACT] = "1"
    try:
        yield
    finally:
        KEEPING = before
        if compact is None:
            os.environ.pop(COMPACT, None)
        else:
            os.environ[COMPACT] = compact


def _hold(t):
    """``t`` and how often it was written to. Autograd compares that number itself, but not under saved-tensor hooks."""
    return (t.detach(), t._version) if isinstance(t, torch.Tensor) else (t, None)


def _held(t, version):
    if version is not None and t._version != version:
        raise RuntimeError(f"a tensor of shape {tuple(t.shape)} that a kept layer needs for its backward was changed in place after the forward")
    return t


def _unpack(saved):
    how, view = saved
    if how is None:
        return _held(*view)
    make, args, layout = how
    out = make(*(_held(*a) for a in args))
    if (out.shape, out.stride()) != layout or out.storage_offset():
        raise RuntimeError(f"a kept layer's tensor came back as {tuple(out.shape)} with strides {out.stride()}, not {tuple(layout[0])} with {layout[1]}")
    return out.as_strided(*view)


def again(*made):
    """A context for the operations that read ``out``: what autograd saves of it there is saved as ``make(*args)``. ``made`` is one or more
    ``(out, make, *args)``. ``make`` must return the bytes of ``out`` and change nothing. An ``out`` that is one of its own ``args`` (a cast that
    did nothing) is saved as it is."""
    table = {}
    for out, make, *args in made:
        key = out.untyped_storage()._cdata
        if not any(isinstance(a, torch.Tensor) and a.untyped_storage()._cdata == key for a in args):
            table[key] = (make, [_hold(a) for a in args], (out.shape, out.stride()))

    def pack(t):
        how = table.get(t.untyped_storage()._cdata)
        return how, _hold(t) if how is None else (t.shape, t.stride(), t.storage_offset())
    return torch.autograd.graph.saved_tensors_hooks(pack, _unpack)


def cast_linear(x, weight):
    """``F.linear(x.to(weight.dtype), weight)``. In a kept layer the backward casts ``x`` again."""
    xa = x.to(weight.dtype)
    if not KEEPING:
        return F.linear(xa, weight)
    with again((xa, torch.Tensor.to, x, xa.dtype)):
        return F.linear(xa, weight)
