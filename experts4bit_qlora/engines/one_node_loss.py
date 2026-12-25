# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The causal-LM training loss as one autograd node (``E4B_ONE_NODE_LOSS=1``, off by default): the stock bytes, in less than half the memory.

Hugging Face's loss makes an fp32 copy of the bf16 logits and keeps its log-softmax; the backward makes two more fp32 tensors of that size. At
the backward's peak that is 12 bytes a logit, the dearest moment of a step with long rows. :class:`OneNodeLoss` saves the logits as the head
made them, 2 bytes each, and does the fp32 work :data:`ROWS` positions at a time, once in the forward and again in the backward: 4 bytes a
logit and 14 for each logit of one block, counted on a CPU.

A position's log-softmax and gradient do not depend on the other positions, and the sum over the positions is still one call of PyTorch's own
kernel. So loss and gradient are byte-equal to the stock loss on a CPU (``tests/test_one_node_loss.py``). On a card that is not shown yet.
:mod:`~experts4bit_qlora.engines.chunked_lm_loss` needs less memory still, but it runs the head twice and adds up in another order; under
``auto`` it keeps the forwards it takes today, those whose fp32 logits reach 1 GiB, and this loss gets the others.

It takes training forwards only; without gradients the stock loss runs. The memory estimate and ``keep_layers_under_gb`` go on pricing the
stock loss, so the same layers are kept with it and without.
"""
from __future__ import annotations

import os
import warnings

import torch
import torch.nn.functional as F

from .chunked_lm_loss import SUPPORTED, _target
from .second_gradient import UNFUSED, refuse_second_gradient

__all__ = ["ONE_NODE_LOSS_STATS", "ROWS", "OneNodeLoss", "disable_one_node_loss", "enable_one_node_loss", "one_node_causal_lm_loss",
           "one_node_loss_requested"]

#: positions a block. At Qwen3's vocabulary and 1,510 positions: 12 blocks, 5.2 bytes a logit.
ROWS = 128

#: models that have the loss / training losses it computed / losses left to the stock function (no gradient wanted) / refusals by class name
ONE_NODE_LOSS_STATS = {"installed": 0, "calls": 0, "stock_calls": 0, "refused": {}}

_IGNORED = -100
_nll_forward = torch.ops.aten.nll_loss_forward.default
_nll_backward = torch.ops.aten.nll_loss_backward.default
_softmax_backward = torch.ops.aten._log_softmax_backward_data.default


def one_node_loss_requested() -> bool:
    v = os.environ.get("E4B_ONE_NODE_LOSS", "").strip().lower()
    if v in ("", "0", "off", "false", "no"):
        return False
    if v in ("1", "on", "true", "yes"):
        return True
    raise ValueError(f"E4B_ONE_NODE_LOSS must be 0 or 1, got {v!r}")


class OneNodeLoss(torch.autograd.Function):
    """``F.cross_entropy(logits.float(), y, ignore_index=..., reduction=...)`` in blocks of ``rows``; ``reduction`` is ATen's: 1 mean, 2 sum."""

    @staticmethod
    def forward(ctx, logits, y, reduction, ignore_index, rows):
        n, off = y.shape[0], y == ignore_index
        own = y.masked_fill(off, 0)                        # an ignored label may lie outside the vocabulary; any other such label raises
        picked = logits.new_empty((n, 1), dtype=torch.float32)
        for s in range(0, n, rows):
            block = F.log_softmax(logits[s:s + rows].float(), -1)
            torch.gather(block, 1, own[s:s + rows, None], out=picked[s:s + rows])
            del block
        # the stock reduction, over the one class of each position that it would have read
        loss, total = _nll_forward(picked, torch.where(off, _IGNORED, 0), None, reduction, _IGNORED)
        ctx.save_for_backward(logits, y, total)
        ctx.how = reduction, ignore_index, rows
        return loss

    @staticmethod
    def backward(ctx, g):
        if torch.is_grad_enabled():
            refuse_second_gradient("the one-node loss", UNFUSED + " Switched on by itself: disable_one_node_loss(model).")
        logits, y, total = ctx.saved_tensors
        reduction, ignore_index, rows = ctx.how
        out = torch.empty_like(logits)
        for s in range(0, y.shape[0], rows):
            block = F.log_softmax(logits[s:s + rows].float(), -1)
            back = _nll_backward(g, block, y[s:s + rows], None, reduction, ignore_index, total)
            out[s:s + rows] = _softmax_backward(back, block, -1, torch.float32)
            del block, back
        return out, None, None, None, None


def one_node_causal_lm_loss(logits, labels, vocab_size, num_items_in_batch=None, ignore_index=-100, shift_labels=None, **kwargs):
    """Transformers' ``ForCausalLMLoss`` with :class:`OneNodeLoss` for its cross-entropy. Where no gradient is wanted, the function itself."""
    if not (torch.is_grad_enabled() and logits.requires_grad):
        from transformers.loss.loss_utils import ForCausalLMLoss

        ONE_NODE_LOSS_STATS["stock_calls"] += 1
        return ForCausalLMLoss(logits, labels, vocab_size, num_items_in_batch, ignore_index, shift_labels, **kwargs)
    if shift_labels is None:
        shift_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()
    y = shift_labels.view(-1).to(logits.device)
    loss = OneNodeLoss.apply(logits.view(-1, vocab_size), y, 1 if num_items_in_batch is None else 2, ignore_index, ROWS)
    ONE_NODE_LOSS_STATS["calls"] += 1
    if num_items_in_batch is None:
        return loss
    return loss / (num_items_in_batch.to(loss.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch)


def _refusal(target):
    """Why ``target`` keeps its own loss, or ``None``."""
    name = type(target).__name__
    if name not in SUPPORTED:
        return f"{name} is not in the chunked loss's table (how its forward calls the loss is not verified)"
    from transformers.loss.loss_utils import ForCausalLMLoss

    if target.loss_function is not ForCausalLMLoss:
        return f"{name}.loss_function is {getattr(target.loss_function, '__qualname__', target.loss_function)!r}, not ForCausalLMLoss"
    return None


def enable_one_node_loss(model, verbose: bool = False) -> int:
    """Give ``model`` the one-node loss: 1 when installed, 0 when it has it already or is refused, which a ``RuntimeWarning`` says. Call it after
    ``enable_chunked_lm_loss``, which takes only a model with its stock loss; ``enable_fast_train`` keeps that order."""
    target = _target(model)
    if getattr(target, "loss_function", None) is one_node_causal_lm_loss:
        return 0
    why = _refusal(target)
    if why is not None:
        ONE_NODE_LOSS_STATS["refused"][type(target).__name__] = why
        warnings.warn(f"[e4b.one_node_loss] refused: {why}; the stock loss runs", RuntimeWarning, stacklevel=2)
        return 0
    target.loss_function = one_node_causal_lm_loss
    ONE_NODE_LOSS_STATS["installed"] += 1
    if verbose:
        print(f"[e4b.one_node_loss] {type(target).__name__}: the training loss is one autograd node, its fp32 work in blocks of {ROWS} positions")
    return 1


def disable_one_node_loss(model) -> int:
    """Undo :func:`enable_one_node_loss`; returns how many models had it."""
    n = 0
    for m in model.modules():
        if m.__dict__.get("_loss_function") is one_node_causal_lm_loss:
            del m._loss_function
            n += 1
    return n
