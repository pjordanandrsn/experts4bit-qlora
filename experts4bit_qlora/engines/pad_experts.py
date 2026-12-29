# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Training whose experts leave the padding out (``E4B_TRAIN_PAD_EXPERTS=0``; off by default).

The trainer pads the rows of a micro-batch on the right to one width, and a mixture-of-experts block flattens rows and padding into one list. So every
padded place is routed and goes through its experts like a token. Nothing reads what comes out: the padding stands behind each row's tokens, and
attention, state-space and convolution mixers look back only (or have the padding mask). Its labels are -100, and a router's balancing loss counts by the
mask. So its gradient is zero.

With the switch the expert stacks are called with the real places alone, and a padded place gets zeros, so its state is what the rest of its layer makes
of it. For the tokens this is the same calculation. The kernels see fewer rows, though, and may round them differently or choose another way for them, so
losses are close and not equal. Attention, the router, the norms and the head still see every place. Evaluation has no padding and is not touched.

- :func:`leave_padding_out` puts a hook before and after every expert stack, and one around every checkpoint function. Nothing else is changed.
- :func:`computing` says which places are real, for the forward inside it. A backward recomputes checkpointed layers long after that, and in the
  layer-major step between those of other micro-batches. So the checkpoint takes the places along, and each recompute has its own again.
- A call with another number of places than was said is refused.
- The layer-major step compares its forward with the model's own again when the first micro-batch with padding to leave out comes, or the first without.
"""
from __future__ import annotations

import contextlib
import functools
import os
from typing import NamedTuple

import torch

ENV = "E4B_TRAIN_PAD_EXPERTS"

#: Calls of an expert stack that had padding to leave out, recomputes included, the places they were called with, and how many of those were left out.
#: From 0 since the last :func:`leave_padding_out`.
STATS = {"calls": 0, "places": 0, "left_out": 0}


class RealPlaces(NamedTuple):
    """Where the tokens are among the ``places`` of one micro-batch, its rows one behind the other."""
    index: torch.Tensor
    places: int


_NOW: "RealPlaces | None" = None                            # for all threads: a backward on a card recomputes in autograd's own


def experts_see_padding() -> bool:
    """Whether the experts compute the padding: yes, unless ``E4B_TRAIN_PAD_EXPERTS=0``."""
    raw = os.environ.get(ENV, "1")
    if raw not in ("0", "1"):
        raise ValueError(f"{ENV}={raw!r}: 1 lets the experts compute the padding, 0 leaves it out")
    return raw == "1"


def real_places(mask: torch.Tensor) -> "RealPlaces | None":
    """From a padding mask, ``[rows, width]`` with 1 for a token. ``None`` if nothing is padded. Reads the device once."""
    index = mask.reshape(-1).nonzero().view(-1)
    if not index.numel():
        raise ValueError("a micro-batch without a single token")
    return None if index.numel() == mask.numel() else RealPlaces(index, mask.numel())


@contextlib.contextmanager
def computing(places: "RealPlaces | None"):
    """Inside, the expert stacks compute ``places`` only, or every place for ``None``."""
    global _NOW
    before, _NOW = _NOW, places
    try:
        yield
    finally:
        _NOW = before


def _carried(checkpoint):
    """``checkpoint``, whose recompute has the places that its forward had."""
    @functools.wraps(checkpoint)
    def carrying(fn, *args, **kwargs):
        places = _NOW
        if places is None:
            return checkpoint(fn, *args, **kwargs)

        def with_its_places(*a, **k):
            with computing(places):
                return fn(*a, **k)
        return checkpoint(with_its_places, *args, **kwargs)
    return carrying


def _select(module, args, kwargs):
    places = _NOW
    if places is None:
        return None
    if kwargs or len(args) != 3 or not all(torch.is_tensor(a) for a in args):
        raise NotImplementedError(f"{ENV}=0: {type(module).__name__} was not called with (states, experts, weights) alone, so its padding can't be left out")
    if any(a.shape[0] != places.places for a in args):
        raise ValueError(f"{ENV}=0: {type(module).__name__} was called with {[a.shape[0] for a in args]} places, and the micro-batch has {places.places}")
    STATS["calls"] += 1
    STATS["places"] += places.places
    STATS["left_out"] += places.places - places.index.numel()
    return tuple(a.index_select(0, places.index) for a in args), kwargs


class _PutBack(torch.autograd.Function):
    """``out`` at its places among zeros. PyTorch's own ``index_copy`` holds ``out`` for the backward, which does not read it, and E4B_DOWN_SKIP=1 takes
    what is held there for a reader of the experts' output and refuses it. This holds the places alone."""

    @staticmethod
    def forward(ctx, out, places):
        ctx.places = places
        return out.new_zeros(places.places, *out.shape[1:]).index_copy_(0, places.index, out)

    @staticmethod
    def backward(ctx, g):
        return g.index_select(0, ctx.places.index), None


def _put_back(module, args, out):
    return None if _NOW is None else _PutBack.apply(out, _NOW)


def _stacks(model) -> list:
    """Every expert stack that a model's block calls: the adapters' wrapper where there is one, else the frozen stack itself."""
    from .._vendor.experts import ExpertsNbit
    from ..lora import ExpertsLoRA
    wrapped = {id(m.base) for m in model.modules() if isinstance(m, ExpertsLoRA)}
    return [m for m in model.modules() if isinstance(m, ExpertsLoRA) or isinstance(m, ExpertsNbit) and id(m) not in wrapped]


def padding_is_left_out(model) -> bool:
    return "_e4b_padding_left_out" in model.__dict__


def leave_padding_out(model) -> int:
    """From now on ``model``'s expert stacks compute what :func:`computing` says. Returns how many there are.

    Call it when gradient checkpointing is on for good: a later ``gradient_checkpointing_enable`` puts a function without the places in, and then the
    recompute computes the padding too (or PyTorch's own checkpoint refuses it). :func:`compute_padding_again` undoes it."""
    if padding_is_left_out(model):
        raise RuntimeError("this model's experts leave the padding out already")
    stacks = _stacks(model)
    if not stacks:
        raise NotImplementedError(f"{ENV}=0: no expert stack of e4b's was found in {type(model).__name__}")
    undo = []
    for m in stacks:                                        # first of all hooks: whatever stages, counts or caches a call's experts then sees the real ones
        undo.append(m.register_forward_pre_hook(_select, prepend=True, with_kwargs=True).remove)
        undo.append(m.register_forward_hook(_put_back).remove)
    for m in model.modules():
        was = m.__dict__.get("_gradient_checkpointing_func")
        if was is not None:
            m._gradient_checkpointing_func = now = _carried(was)
            undo.append(functools.partial(_restore, m, now, was))
    model.__dict__["_e4b_padding_left_out"] = undo
    STATS.update(dict.fromkeys(STATS, 0))
    return len(stacks)


def _restore(module, ours, was):
    if module.__dict__.get("_gradient_checkpointing_func") is ours:      # one that was set since stays
        module._gradient_checkpointing_func = was


def compute_padding_again(model) -> None:
    for u in model.__dict__.pop("_e4b_padding_left_out", ()):
        u()
