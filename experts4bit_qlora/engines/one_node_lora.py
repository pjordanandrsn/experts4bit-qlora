# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The attention adapters as one autograd node a projection (``E4B_ONE_NODE_LORA=1``; off by default): the same products, fewer launches.

A training step with fused q/k/v (``engines/train_qkv_fuse.py``) runs two adapters in each attention: q, k and v together, and the output
projection. Autograd sees each as some ten operations. :class:`LoRADelta` makes the same matrix products, in the same shapes and of the same
rows, in one node:

- The three A matrices lie in one block of memory (each parameter is a view of its rows), so no forward has to join them first.
  :func:`enable_one_node_lora` makes the block, and nothing else ever gives a parameter other memory. So whatever holds a parameter's own memory (a
  state dict, a flat buffer) has to be made after that. A parameter that shares its memory already is left where it is, and where one has left the
  block (a move, a cast, an assignment to ``.data``) each forward joins the three, as the graph does.
- Where every adapter tensor of the projection has a gradient already, the new ones are added to them in one call. Autograd adds them one by one.

Outputs and gradients are byte-equal to the graph's on a CPU (``tests/test_one_node_lora.py``), but at rank 1 with a single position, where the last bits
of a gradient can differ. No run has read time or bytes on a card.

The addition is autograd's own in every case where it has more to do than add: a gradient that does not exist yet, ``torch.autograd.grad`` and
``backward(inputs=...)``, a parameter that no longer trains, hooks on a parameter, a process group (its reducer waits for autograd's own hooks),
anomaly mode, another dtype or shape, and several forwards that wait for their backward at once: autograd sums what one backward brings before it adds
that. It cannot be seen from here whether a parameter has another use in the same loss (its parts are then added one after the other, which can move
the last bit), nor whether there are hooks on autograd's accumulator nodes. A forward under autocast runs as before.

A second gradient (``create_graph=True``), forward-mode gradients, ``torch.func`` and ``torch.compile(fullgraph=True)`` do not work through the node, and
a module that has it cannot be pickled whole. Memory: a layer held for its backward needs no joined copy of the three A matrices; in the backward the
projection's own new gradients, as large as its adapters, live until the node ends.

:func:`~experts4bit_qlora.enable_fast_train` switches it on where asked, and ``disable_fast_train`` off. It takes the attention modules whose q/k/v are
fused: only there is a projection the one reader of its input, so that the order in which autograd adds up the input's gradient stays the same.
"""
from __future__ import annotations

import os
import threading
import types
import warnings
import weakref

import torch

from . import kept_tensors
from .second_gradient import UNFUSED, refuse_second_gradient

__all__ = ["ONE_NODE_LORA_STATS", "LoRADelta", "disable_one_node_lora", "enable_one_node_lora", "one_node_lora_requested"]

#: attention modules that have it / projections computed in one node / left to the graph / backwards whose gradients were added in one call /
#: left to autograd / forwards that had to join the A matrices, since they are in no block
ONE_NODE_LORA_STATS = {"installed": 0, "calls": 0, "graph_calls": 0, "added": 0, "autograd_added": 0, "joined": 0}


def one_node_lora_requested() -> bool:
    """``E4B_ONE_NODE_LORA``: ``1`` / ``on`` True, unset / ``0`` / ``off`` False."""
    v = os.environ.get("E4B_ONE_NODE_LORA", "").strip().lower()
    if v in ("", "0", "off", "false", "no"):
        return False
    if v in ("1", "on", "true", "yes"):
        return True
    raise ValueError(f"E4B_ONE_NODE_LORA must be 0 or 1, got {v!r}")


#: several threads may run a backward at once. Autograd adds to a leaf under a lock too
_LOCK = threading.Lock()


def _plain_leaf(p, g) -> bool:
    """Whether adding ``g`` to ``p.grad`` is all that autograd would do."""
    held = p.grad
    return (p.requires_grad and held is not None and held.dtype == g.dtype and held.shape == g.shape and held.device == g.device and held.layout == torch.strided
            and not p._backward_hooks and not getattr(p, "_post_accumulate_grad_hooks", None))


def _add_together(params, grads) -> bool:
    """Add each gradient to its parameter's in one call. False, with nothing done, where that is autograd's to do."""
    if not torch.autograd._is_checkpoint_valid():            # autograd.grad, or backward(inputs=...): the caller wants the gradients themselves
        return False
    if torch.is_anomaly_enabled() or (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return False
    with _LOCK:
        if not all(map(_plain_leaf, params, grads)):
            return False
        torch._foreach_add_([p.grad for p in params], list(grads))
    return True


class _Turn:
    """One forward of a projection until its backward begins, or until the graph is dropped. ``alone``: no other waited beside it when one of them ran."""
    __slots__ = ("alone", "__weakref__")

    def __init__(self):
        self.alone = True


class LoRADelta(torch.autograd.Function):
    """``base + scaling * cat([x A_i' B_i' for each i])``, computed in the adapters' dtype. ``params`` are the ``A_i`` and then the ``B_i``; ``block``
    is the projection's :class:`_Block`."""

    @staticmethod
    def forward(ctx, x, base, block, scaling, *params):
        n, r = len(params) // 2, params[0].shape[0]
        A = block.of(params[:n])
        xa = x.to(A.dtype)
        h = xa.reshape(-1, xa.shape[-1]).mm(A.t())
        d = [h[:, i * r:(i + 1) * r].mm(b.t()) for i, b in enumerate(params[n:])]
        d = torch.cat(d, -1) if n > 1 else d[0]
        if scaling != 1:                                      # as lora._scaled
            d = scaling * d
        ctx.save_for_backward(x if kept_tensors.KEEPING else xa, h, *params)          # a kept layer makes the cast again, as kept_tensors.cast_linear
        ctx.rows, ctx.scaling, ctx.dtype, ctx.leaves = None if n == 1 else A, scaling, x.dtype, params
        ctx.block, ctx.turn = block, block.waits()
        return base + d.view(base.shape).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        if torch.is_grad_enabled():
            refuse_second_gradient("the one-node attention adapters", UNFUSED + " These adapters alone: disable_one_node_lora(model).")
        ctx.block.begins(ctx.turn)
        x, h, *params = ctx.saved_tensors
        n, r = len(params) // 2, params[0].shape[0]
        A = params[0] if ctx.rows is None else ctx.rows
        need_x, need_base, _, _, *need = ctx.needs_input_grad
        d = g.to(A.dtype)
        if ctx.scaling != 1:
            d = d * ctx.scaling
        d = d.reshape(-1, d.shape[-1])
        below = need_x or any(need[:n])
        grads, back, at = [None] * (2 * n), [], 0
        for i, b in enumerate(params[n:]):
            di = d[:, at:at + b.shape[0]]
            at += b.shape[0]
            if need[n + i]:
                grads[n + i] = di.t().mm(h[:, i * r:(i + 1) * r])
            if below:
                back.append(di.mm(b))
        d = di = gx = None                                    # the graph is rid of them here too
        if below:
            back = torch.cat(back, -1) if n > 1 else back[0]
            if any(need[:n]):
                whole = back.t().mm(x.to(A.dtype).reshape(-1, x.shape[-1]))
                for i in range(n):
                    if need[i]:
                        grads[i] = whole[i * r:(i + 1) * r]
            if need_x:
                gx = back.mm(A).view(x.shape).to(ctx.dtype)
        mine = [i for i, new in enumerate(grads) if new is not None]
        if mine:
            if ctx.turn.alone and _add_together([ctx.leaves[i] for i in mine], [grads[i] for i in mine]):
                ONE_NODE_LORA_STATS["added"] += 1
                grads = [None] * (2 * n)
            else:
                ONE_NODE_LORA_STATS["autograd_added"] += 1
        return gx, g if need_base else None, None, None, *grads


def _own_memory(p) -> bool:
    """Whether ``p`` is all that its memory holds: no row of a larger buffer, and in no other process."""
    others = p.device.type == "cpu" and p.is_shared()          # torch calls every tensor on a card shared
    return p.layout == torch.strided and p.is_contiguous() and not others and p.untyped_storage().nbytes() == p.numel() * p.element_size()


class _Block:
    """The A matrices of one projection's adapters in one piece of memory, and the forwards that wait for their backward."""

    def __init__(self, As=()):
        self.rows, self.waiting = None, weakref.WeakSet()
        if len(As) > 1 and len({(p.shape, p.dtype, p.device) for p in As}) == 1 and all(map(_own_memory, As)):
            self.rows, r = torch.cat([p.detach() for p in As]), As[0].shape[0]
            for i, p in enumerate(As):
                p.data = self.rows[i * r:(i + 1) * r]

    def __deepcopy__(self, memo):
        return _Block()                                        # each copied parameter has memory of its own

    def _has(self, p) -> bool:
        return self.rows is not None and p.untyped_storage().data_ptr() == self.rows.untyped_storage().data_ptr()

    def of(self, As):
        """``torch.cat(As)``, without joining them where they are the block's rows. Whatever moves or casts a parameter gives it other memory, and
        the block is held here: so the pointers say it."""
        if len(As) == 1:
            return As[0]
        if self.rows is not None:
            first, size = self.rows.data_ptr(), As[0].numel() * As[0].element_size()
            if all(p.data_ptr() == first + i * size for i, p in enumerate(As)):
                return self.rows
            if not any(map(self._has, As)):
                self.rows = None
        ONE_NODE_LORA_STATS["joined"] += 1
        return torch.cat([p.detach() for p in As])

    def waits(self) -> _Turn:
        turn = _Turn()
        with _LOCK:
            self.waiting.add(turn)
        return turn

    def begins(self, turn):
        """``turn``'s backward. Whatever else waits may belong to the same one, whose parts autograd sums before it adds them."""
        with _LOCK:
            self.waiting.discard(turn)
            for other in self.waiting:
                other.alone = turn.alone = False

    def give_back(self, As):
        """Each parameter in memory of its own again."""
        for p in filter(self._has, As):
            p.data = p.data.clone()
        self.rows = None


def _add(x, base, block, scaling, parts):
    ONE_NODE_LORA_STATS["calls"] += 1
    return LoRADelta.apply(x, base, block, scaling, *[p.lora_A for p in parts], *[p.lora_B for p in parts])


def _graph(self, x):
    ONE_NODE_LORA_STATS["graph_calls"] += 1
    return type(self).forward(self, x)


def _qkv_forward(self, x):
    """``FusedQKVLoRA.forward`` with its adapters in one node."""
    if torch.is_autocast_enabled(x.device.type):
        return _graph(self, x)
    attn = self._attn[0]
    return _add(x, self.base_output(x), self._e4b_one_node, self.scaling, (attn.q_proj, attn.k_proj, attn.v_proj))


def _linear_forward(self, x):
    """``LoRALinear.forward`` with its adapter in one node."""
    if torch.is_autocast_enabled(x.device.type):
        return _graph(self, x)
    return _add(x, self.base(x), self._e4b_one_node, self.scaling, (self,))


def _projections(attn):
    """``(module, forward, adapters)`` for each projection of a fused attention module that the node can take."""
    from ..lora import LoRALinear
    from .train_qkv_fuse import FusedQKVLoRA
    qkv, o = getattr(attn, "qkv_proj", None), getattr(attn, "o_proj", None)
    if isinstance(qkv, FusedQKVLoRA):
        yield qkv, _qkv_forward, (attn.q_proj, attn.k_proj, attn.v_proj)
        if type(o) is LoRALinear and getattr(o, "lora_dropout", None) is None:
            yield o, _linear_forward, (o,)


def enable_one_node_lora(model, verbose: bool = False) -> int:
    """Compute the attention adapters of ``model`` in one node a projection, where q/k/v are fused. Returns the attention modules that have it."""
    n = 0
    for attn in model.modules():
        found = list(_projections(attn))
        for mod, forward, adapters in found:
            if "forward" not in mod.__dict__:
                mod._e4b_one_node = _Block([a.lora_A for a in adapters])
                mod.forward = types.MethodType(forward, mod)
        n += any(hasattr(mod, "_e4b_one_node") for mod, _, _ in found)
    ONE_NODE_LORA_STATS["installed"] = n
    if not n:
        warnings.warn("[e4b.one_node_lora] E4B_ONE_NODE_LORA found no attention module with fused q/k/v adapters: nothing changes", RuntimeWarning,
                      stacklevel=2)
    elif verbose:
        print(f"[e4b.one_node_lora] {n} attention modules compute their adapters in one node a projection")
    return n


def disable_one_node_lora(model) -> int:
    """Undo :func:`enable_one_node_lora`; returns how many attention modules had it. ``disable_train_fuse_qkv`` calls it, since it takes the modules away."""
    n = 0
    for attn in model.modules():
        had = [(mod, adapters) for mod, _, adapters in _projections(attn) if hasattr(mod, "_e4b_one_node")]
        for mod, adapters in had:
            mod._e4b_one_node.give_back([a.lora_A for a in adapters])
            del mod._e4b_one_node, mod.forward
        n += bool(had)
    if n:
        ONE_NODE_LORA_STATS["installed"] = 0
    return n
