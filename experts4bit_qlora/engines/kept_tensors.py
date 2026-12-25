# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""What a kept decoder layer does not hold: tensors that a cheap operation made from something held anyway.

A layer that :mod:`~experts4bit_qlora.engines.keep_layers` keeps is not recomputed, so autograd holds what its backward reads until then. On
Qwen3-30B-A3B that is 196 kB a position. Eight of those tensors come from one cheap operation on a tensor that is held as well. Here autograd
gets that operation and its inputs in their place, and runs it in the backward: 108 kB a position, and the same bytes in every gradient, since
it is the same operation on the same inputs.

The places that make such a tensor name it themselves::

    with again((h, torch.index_select, x, 0, rows)):         # h is x.index_select(0, rows)
        y = f(h)                                            # whatever f saves of h is saved as "select these rows of x again"

That puts hooks on every tensor the operations inside save, and in a kept layer 17 of 24 are only passed through, twice. :func:`on_its_node` says the
same afterwards and puts hooks on the one saved tensor that is made again::

    y = f(h)
    on_its_node("a name for this place", y, (h, torch.index_select, x, 0, rows))

Outside a kept layer's forward :data:`KEEPING` is False and those places run as they always did. A recomputed layer must not come here: these are
autograd's saved-tensor hooks, and inside a non-reentrant checkpoint the inner hooks would win over the checkpoint's own."""
from __future__ import annotations

import contextlib
import os

import torch
import torch.nn.functional as F

#: True while a kept layer's forward runs (:func:`kept_layer_forward`), and only then.
KEEPING = False

#: Which of the two a kept layer uses: :func:`on_its_node` (True) or :func:`again`. The bytes are the same. It is read at every forward, and the
#: backward follows its forward, so it can change between steps. Private: it is there to time one against the other, and off until a card has.
DIRECT = False

#: :data:`DIRECT` as it holds for the kept forward that runs; False outside one.
NODES = False

#: Kept layer passes with :data:`DIRECT` on, since the import. With it off this does not move.
CALLS = {1: 0}

#: grouped-nf4-gemm's compact adapter form, read at each call: the padded copy of the routed rows is made again in the backward too.
COMPACT = "NF4_QLORA_COMPACT_DELTA"


@contextlib.contextmanager
def kept_layer_forward():
    """The forward of one kept layer: :data:`KEEPING`, and the kernel's compact adapter form."""
    global KEEPING, NODES
    before, KEEPING, NODES = (KEEPING, NODES), True, DIRECT and torch._C._autograd._top_saved_tensors_default_hooks(False) is None
    compact = os.environ.get(COMPACT)
    os.environ[COMPACT] = "1"
    try:
        yield
    finally:
        KEEPING, NODES = before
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


class _Made:
    """One saved tensor of :func:`on_its_node`: the operation in its place. It is its own pack hook."""
    __slots__ = ("make", "args", "versions", "shape", "stride", "storage", "view")

    def __call__(self, t):
        if t.untyped_storage()._cdata != self.storage:
            return _hold(t)                                                   # another tensor than was expected here: saved as it is
        view = t.shape, t.stride(), t.storage_offset()
        self.view = False if view == (self.shape, self.stride, 0) else view   # False: all of it, as it is made
        return self


def _make(saved):
    if type(saved) is tuple:
        return _held(*saved)
    args = saved.args
    for a, version in zip(args, saved.versions):
        if version is not None and a._version != version:
            _held(a, version)
    out = saved.make(*args)
    if out.shape != saved.shape or out.stride() != saved.stride or out.storage_offset():
        raise RuntimeError(f"a kept layer's tensor came back as {tuple(out.shape)} with strides {out.stride()}, not {tuple(saved.shape)} with "
                           f"{saved.stride}")
    return out.as_strided(*saved.view) if saved.view else out


#: Where a place's nodes hold its tensors, for each (steps back from the result's node, the holding node's name, its attribute, which of several).
_WAYS = {}


def _look(last, storages, before_them):
    """For each storage the way, as in :data:`_WAYS`, to the first node from ``last`` back that holds a tensor with it; None where none does. The walk
    ends at the nodes ``before_them``, which made those tensors."""
    found, todo = dict.fromkeys(storages), [((), last)]
    for way, node in todo:
        several = hasattr(node, "saved_tensors")                              # a Function written in Python has a tuple, torch's nodes a name for each
        for raw in ["_raw_saved_tensors"] if several else [a for a in dir(node) if a.startswith("_raw_saved_")]:
            held = getattr(node, raw.replace("_raw_", "", 1) if several else raw.replace("_raw", "", 1))
            for i, t in enumerate(held) if several else [(None, held)]:
                key = t.untyped_storage()._cdata if isinstance(t, torch.Tensor) else None
                if key in found and found[key] is None:
                    found[key] = way, node.name(), raw, i
        if None not in found.values():
            break
        if len(way) < 3:                                                      # the operations of a place are few
            todo += [((*way, i), before) for i, (before, _) in enumerate(node.next_functions)
                     if before is not None and before not in before_them]
    return [found[key] for key in storages]


def _hook(made, last, way):
    """Puts ``made`` where ``way`` leads. False if that is not where the tensor is this time."""
    steps, name, raw, i = way
    node = last
    for step in steps:
        before = node.next_functions
        node = before[step][0] if step < len(before) else None
        if node is None:
            return False
    if node.name() != name:
        return False
    held = getattr(node, raw)
    try:
        (held if i is None else held[i]).register_hooks(made, _make)
    except (RuntimeError, IndexError):                                        # nothing is saved there this time
        return False
    return made.view is not None


def on_its_node(place, y, *made):
    """After ``y`` was computed from ``out``: what autograd saved of ``out`` for that is saved as ``make(*args)``, as with :func:`again`; ``made`` is one
    or more ``(out, make, *args)``. ``place`` names the call, so that the way from ``y`` to the saved tensors is looked for once."""
    last = y.grad_fn
    if last is None:
        return
    todo = []
    for out, make, *args in made:
        one = _Made()
        one.make, one.args, one.versions, one.view = make, args, [], None
        for a in args:
            one.versions.append(a._version if isinstance(a, torch.Tensor) else None)
            if a is out:                                                      # a cast that did nothing
                break
        else:
            one.shape, one.stride, one.storage = out.shape, out.stride(), out.untyped_storage()._cdata
            todo.append(one)
    ways = _WAYS.get(place)
    if ways is not None and len(ways) == len(todo):
        for one, way in zip(todo, ways):
            if not _hook(one, last, way):
                break
        else:
            return
    todo = [one for one in todo if one.view is None]
    ways = _look(last, [one.storage for one in todo], {out.grad_fn for out, *_ in made})
    for one, way in zip(todo, ways):
        if way is not None:
            _hook(one, last, way)
    if len(todo) == len(made) and None not in ways:
        _WAYS[place] = ways


def cast_linear(x, weight):
    """``F.linear(x.to(weight.dtype), weight)``. In a kept layer the backward casts ``x`` again."""
    xa = x.to(weight.dtype)
    if NODES:
        y = F.linear(xa, weight)
        on_its_node("cast_linear", y, (xa, torch.Tensor.to, x, xa.dtype))
        return y
    if not KEEPING:
        return F.linear(xa, weight)
    with again((xa, torch.Tensor.to, x, xa.dtype)):
        return F.linear(xa, weight)
