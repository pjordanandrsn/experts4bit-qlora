# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""What a kept decoder layer does not hold: tensors that a cheap operation made from something held anyway.

A layer that :mod:`~experts4bit_qlora.engines.keep_layers` keeps is not recomputed, so autograd holds what its backward reads until then. On
Qwen3-30B-A3B that is 196 kB a position. Eight of those tensors come from one cheap operation on a tensor that is held as well. Here autograd
gets that operation and its inputs in their place, and runs it in the backward: 108 kB a position, and the same bytes in every gradient, since
it is the same operation on the same inputs.

The places that make such a tensor say so themselves::

    y = made_again("a name for this place", lambda: f(h), (h, torch.index_select, x, 0, rows))        # h is x.index_select(0, rows)

Whatever ``f`` saves of ``h`` is then saved as "select these rows of x again". :func:`on_its_node` does it with one hook on that saved tensor. Where
more than one operation holds the tensor, or Python cannot see who does, :func:`again` does it with hooks on all that ``f`` saves: the same bytes held
and the same gradients, but most saved tensors of the layer then go through Python twice only to be passed on. :data:`CALLS` counts both.

Outside a kept layer's forward :data:`KEEPING` is False and those places run as they always did. A recomputed layer must not come here: these are
autograd's saved-tensor hooks, and inside a non-reentrant checkpoint the inner hooks would win over the checkpoint's own."""
from __future__ import annotations

import contextlib
import os

import torch
import torch.nn.functional as F

#: True while a kept layer's forward runs (:func:`kept_layer_forward`), and only then.
KEEPING = False

#: False: a kept layer uses :func:`again` everywhere. The bytes are the same. It is read at every forward, and the backward follows its forward, so it
#: can change between steps. Private: it is there to time one way against the other.
DIRECT = True

#: :data:`DIRECT` as it holds for the kept forward that runs; False outside one.
NODES = False

#: What :func:`made_again` did in kept layers, since the import: "direct", by :func:`on_its_node`; "again", by :func:`again`, whatever the reason;
#: "whole", nothing, for a cast to the dtype its input has.
CALLS = {"direct": 0, "again": 0, "whole": 0}

#: The places among "again" that :func:`on_its_node` could not serve, and how often.
FELL_BACK = {}

#: For each of them the smallest tensor it happened with. The per-expert loop, which the kernel takes for large blocks, saves a slice for each expert:
#: one long micro-batch must not take the short ones off :func:`on_its_node`.
_TOO_LARGE = {}

#: Whether this torch has what :func:`on_its_node` needs (:func:`_trial`); None before the first kept layer.
_ABLE = None

#: grouped-nf4-gemm's compact adapter form, read at each call: the padded copy of the routed rows is made again in the backward too.
COMPACT = "NF4_QLORA_COMPACT_DELTA"

#: One entry for each model that has asked for that form (:func:`compact_from_now`) while this process's environment holds it.
_ASKED = set()


def compact_from_now():
    """The kernel's compact adapter form in every layer of this process, for a model with kept layers. A value that is set already stays as it is.
    Returns the call that takes it back, once; the last of several models to do so clears it, unless it was changed meanwhile."""
    if not _ASKED and COMPACT in os.environ:
        return lambda: None
    os.environ.setdefault(COMPACT, "1")
    one = object()
    _ASKED.add(one)

    def back():
        if one in _ASKED:                                                     # a second call, or one long after, must not take what others have set since
            _ASKED.remove(one)
            if not _ASKED and os.environ.get(COMPACT) == "1":
                del os.environ[COMPACT]
    return back


@contextlib.contextmanager
def kept_layer_forward():
    """The forward of one kept layer: :data:`KEEPING`, and the kernel's compact adapter form, which its price needs whatever the environment says."""
    global KEEPING, NODES
    before, KEEPING, NODES = (KEEPING, NODES), True, DIRECT and _able()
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
    __slots__ = ("make", "args", "versions", "shape", "stride", "storage", "users", "view")

    def __init__(self, out, make, *args):                                     # before `out` is used: it does not keep it
        self.make, self.args, self.versions = make, args, [a._version if isinstance(a, torch.Tensor) else None for a in args]
        self.shape, self.stride, self.storage, self.view = out.shape, out.stride(), out.untyped_storage()._cdata, None
        self.users = out._use_count(), torch._C._storage_Use_Count(self.storage)

    def held(self, out):
        """Whether anything holds ``out`` or its storage that did not before. A variable in Python does not count; a saved tensor does, and a slice."""
        return (out._use_count(), torch._C._storage_Use_Count(self.storage)) != self.users

    def __call__(self, t):
        if t.untyped_storage()._cdata != self.storage:
            return _hold(t)                                                   # another tensor than was expected here: saved as it is, and ours is held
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
        if len(way) < 3:                                                      # the operations of a place are few
            todo += [((*way, i), before) for i, (before, _) in enumerate(node.next_functions)
                     if before is not None and before not in before_them]
    return [found[key] for key in storages]


def _hook(made, last, way):
    """Puts ``made`` where ``way`` leads, if the tensor is there this time. :meth:`_Made.held` says whether that was all of it."""
    steps, name, raw, i = way
    node = last
    for step in steps:
        before = node.next_functions
        node = before[step][0] if step < len(before) else None
        if node is None:
            return
    if node.name() == name:
        held = getattr(node, raw)
        try:
            (held if i is None else held[i]).register_hooks(made, _make)
        except (RuntimeError, IndexError):                                    # nothing is saved there this time
            pass


def on_its_node(place, y, todo, outs):
    """After ``y`` was computed from the tensors ``outs``: what autograd saved of each for that is replaced by its :class:`_Made` in ``todo``. ``place``
    names the call, so that the way from ``y`` to the saved tensors is looked for once. False if something still holds one of them: a second
    operation, or one that Python cannot see."""
    last, ways = getattr(y, "grad_fn", None), _WAYS.get(place)
    if ways is not None and last is not None:
        for one, way in zip(todo, ways):
            if way is not None:
                _hook(one, last, way)
    held = [i for i, one in enumerate(todo) if one.held(outs[i])]
    if held:
        if last is None:
            return False
        ways = list(ways or [None] * len(todo))
        for i, way in zip(held, _look(last, [todo[i].storage for i in held], {out.grad_fn for out in outs})):
            if way is not None:
                _hook(todo[i], last, way)
            if todo[i].held(outs[i]):
                return False
            ways[i] = way
        _WAYS[place] = ways
    return True


class _Twice(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t):
        ctx.save_for_backward(t)
        return t * t

    @staticmethod
    def backward(ctx, g):
        return 2 * g * ctx.saved_tensors[0]


def _trial():
    """:func:`on_its_node` on two small tensors: it reads names that are private to torch, and a version without one of them must train as well."""
    try:
        with torch.enable_grad():
            x, rows = torch.ones(3, 2, device="cpu", requires_grad=True), torch.tensor([2, 0], device="cpu")
            for f in (lambda h: h.exp() * h, _Twice.apply):
                h = x.index_select(0, rows)
                one = _Made(h, torch.index_select, x, 0, rows)
                y = f(h)
                if not on_its_node(_trial, y, [one], [h]) or _trial not in _WAYS:
                    return False
                torch.autograd.grad(y.sum(), x)
                del _WAYS[_trial]
        return True
    except Exception:                                                         # whatever it is, the other way does not need it
        return False


def _able():
    """Whether a kept forward that starts now can use :func:`on_its_node`. Not under saved-tensor hooks of the caller's own, which it would not see."""
    global _ABLE
    if _ABLE is not False:
        top = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
        if top is None:
            _ABLE = False
        elif top(False) is not None:
            return False
        elif _ABLE is None:
            _ABLE = _trial()
    return _ABLE


def made_again(place, compute, *made, twice=True):
    """``compute()``, whose result or first result is ``y``. In a kept layer, what autograd saves of ``out`` in it is saved as ``make(*args)``; ``made`` is
    one or more ``(out, make, *args)``. ``place`` names the call. Where :func:`on_its_node` cannot serve it, ``compute`` runs a second time, and from
    then on only under :func:`again` for tensors of that size and larger. ``twice=False``, for a ``compute`` that draws random numbers, goes there at
    once."""
    if not KEEPING:
        return compute()
    if NODES and twice:
        limit = _TOO_LARGE.get(place)
        if limit is None or made[0][0].numel() < limit:
            todo = [_Made(*m) for m in made]
            y = compute()
            if on_its_node(place, y[0] if type(y) is tuple else y, todo, [m[0] for m in made]):
                CALLS["direct"] += 1
                return y
            del y                                                             # and what it saved
            _TOO_LARGE[place] = made[0][0].numel()
        FELL_BACK[place] = FELL_BACK.get(place, 0) + 1
    CALLS["again"] += 1
    with again(*made):
        return compute()


def cast_linear(x, weight):
    """``F.linear(x.to(weight.dtype), weight)``. In a kept layer the backward casts ``x`` again."""
    xa = x.to(weight.dtype)
    if not KEEPING:
        return F.linear(xa, weight)
    if xa is x:                                                               # autograd holds it anyway
        CALLS["whole"] += 1
        return F.linear(xa, weight)
    return made_again("cast_linear", lambda: F.linear(xa, weight), (xa, torch.Tensor.to, x, xa.dtype))
