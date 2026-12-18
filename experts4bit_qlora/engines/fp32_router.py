# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The MoE router in fp32 (opt-in; nothing changes unless :func:`enable_fp32_router` is called).

Every decoder layer's router ``g = layer.mlp.gate`` normally computes its logits in the model's dtype (bf16 for the
checkpoints e4b trains). With the option on, each router's forward is rebound to a frozen fp32 copy of itself:

1. the hidden state is upcast to fp32;
2. the copy (the same class, so the family's own router code; its weight the bf16 weight upcast, an exact conversion)
   computes the logits, the top-k routing weights and the indices;
3. the routing weights are cast back to the dtype the STOCK router returns for this family, read once when the option is
   enabled from a probe that draws from a local ``torch.Generator`` (the global RNG is not touched): bf16 for Qwen3,
   OLMoE and Qwen3.5, fp32 for Mixtral.

The fp32 logits and the indices are returned as the router returns them. The input's gradient flows through the upcast;
the copy's weight has no gradient and is not a parameter of the model: the copy is held outside the module tree, so
``named_parameters``, ``state_dict`` and the adapters are unchanged, and :func:`disable_fp32_router` restores the stock
forward exactly.

This is lane FRL's bench switch (``bench/frl/frl_router.py``, #2224) made a package option (#2296): the same computation,
call for call, without the bench switch's per-call evidence. Why it exists: with ``layer_major_step(..., moe_group=g)``
(g > 1) grouping changes the bf16 router's near-tie decisions; on OLMoE-1B-7B the fp32 router removed every route flip
grouping caused at step 0 (lane XFF) and grouped training passed the held-out check (lane XOF), where the bf16 router failed
it (lane XMF). It is not free everywhere: on Qwen3-30B-A3B the fp32 router's own held-out loss at ``moe_group=1`` was
+0.0119 above the bf16 router's (lane XNF), and on Mixtral-8x7B it removed few of grouping's flips (lane XFF). No default
uses it.

**Order.** Call it after the model is loaded and before any hook is registered on a router, and before
``gradient_checkpointing_enable()``, as the bench switch requires (a hook registered later still runs; a checkpoint's
recompute calls the rebound forward like the forward does). It refuses a second call on a rebound router, a router that
already carries a hook, and a router whose class forward has been replaced (a hub kernel installed through
``use_kernel_forward_from_hub``): the copy runs the class forward, which must be the family's own.

    enable_fp32_router(model)     # rebind every router; returns {"layers", "weights_dtype", "logits_dtype", ...}
    disable_fp32_router(model)    # restore every router's stock forward; returns the number restored
    fp32_router_calls(model)      # per layer, calls served by the fp32 forward (None where it is off)
"""
from __future__ import annotations

import copy

import torch

#: The attribute on each router holding the option's state, set with ``object.__setattr__`` so it is outside
#: ``_modules`` (a plain object: ``named_modules``, ``named_parameters`` and ``state_dict`` never see the fp32 copy).
STATE = "_e4b_fp32_router"
PROBE_SEED = 2296                       # the issue's number: a fixed local seed, nothing else draws from it
PROBE_TOKENS = 64


class Fp32RouterError(RuntimeError):
    """The fp32 router cannot be enabled as this module says."""


class _State:
    """One router's option state: the fp32 copy, the stock weights dtype, and the calls served (a host int)."""

    def __init__(self, layer, fp32_copy, stock_dtype):
        self.layer, self.copy, self.stock_dtype, self.calls = layer, fp32_copy, stock_dtype, 0


def routers(model):
    """[(layer index, router)] for every decoder layer: ``layer.mlp.gate``, the module the MoE block calls. Refuses a
    model whose decoder layers do not all carry one."""
    inner = getattr(model, "model", None)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise Fp32RouterError("no model.model.layers: the fp32 router covers decoder-only MoE models")
    out = []
    for la, layer in enumerate(layers):
        g = getattr(getattr(layer, "mlp", None), "gate", None)
        if g is None or not isinstance(getattr(g, "weight", None), torch.Tensor):
            raise Fp32RouterError(f"layer {la} has no mlp.gate router with a weight")
        out.append((la, g))
    return out


def _refuse_kernelized(la, g):
    """Refuse a router whose class forward is not the family's own (a hub kernel installed by ``kernelize`` through
    ``use_kernel_forward_from_hub`` replaces it): the fp32 copy runs the class forward, which would then not be the
    family's router code. Importing the ``kernels`` package alone changes nothing and is not refused."""
    fwd = getattr(type(g), "forward", None)
    if getattr(fwd, "__module__", None) != type(g).__module__:
        raise Fp32RouterError(f"layer {la}'s router class forward comes from {getattr(fwd, '__module__', None)!r}, "
                              f"not the family's module {type(g).__module__!r} (a replaced forward): refusing")


def _hooks(module):
    return sum(len(getattr(module, name, None) or {}) for name in (
        "_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"))


def _probe(rs):
    """The stock routers' output dtypes on one probe input from a LOCAL generator, under no_grad; every layer must agree."""
    seen = set()
    for _, g in rs:
        gen = torch.Generator(device="cpu").manual_seed(PROBE_SEED)
        x = torch.randn(PROBE_TOKENS, g.weight.shape[1], generator=gen).to(device=g.weight.device, dtype=g.weight.dtype)
        with torch.no_grad():
            logits, weights, idx = type(g).forward(g, x)
        seen.add((weights.dtype, logits.dtype, idx.dtype))
    if len(seen) != 1:
        raise Fp32RouterError(f"the routers' stock output dtypes differ across layers: {sorted(map(str, seen))}")
    return seen.pop()


def _rebound(state):
    def forward(hidden_states):
        logits, weights, idx = state.copy(hidden_states.float())
        state.calls += 1
        return logits, weights.to(state.stock_dtype), idx
    return forward


def enable_fp32_router(model):
    """Rebind every decoder layer's router to its fp32 copy. Returns a record of what was done."""
    rs = routers(model)
    for la, g in rs:
        _refuse_kernelized(la, g)
        if STATE in vars(g) or "forward" in vars(g):
            raise Fp32RouterError(f"layer {la}'s router is already rebound")
        if _hooks(g):
            raise Fp32RouterError(f"layer {la}'s router already carries a hook: enable the fp32 router before any hook")
    weights_dtype, logits_dtype, idx_dtype = _probe(rs)
    for la, g in rs:
        s = copy.deepcopy(g)
        s.float()
        s.requires_grad_(False)
        if s.weight.dtype != torch.float32 or type(s) is not type(g):
            raise Fp32RouterError(f"layer {la}: the copy is not an fp32 {type(g).__name__}")
        if not torch.equal(s.weight.detach().view(torch.int32), g.weight.detach().float().view(torch.int32)):
            raise Fp32RouterError(f"layer {la}: the copy's weight is not the router's weight upcast")
        state = _State(la, s, weights_dtype)
        object.__setattr__(g, STATE, state)
        object.__setattr__(g, "forward", _rebound(state))
    return {"layers": len(rs), "weights_dtype": str(weights_dtype), "stock_logits_dtype": str(logits_dtype),
            "indices_dtype": str(idx_dtype), "router_class": f"{type(rs[0][1]).__module__}:{type(rs[0][1]).__qualname__}",
            "probe_seed": PROBE_SEED, "probe_tokens": PROBE_TOKENS}


def disable_fp32_router(model):
    """Restore every router's stock forward (the class's own). Returns how many routers were restored."""
    n = 0
    for _, g in routers(model):
        if STATE in vars(g):
            object.__delattr__(g, STATE)
            if "forward" in vars(g):
                object.__delattr__(g, "forward")
            n += 1
    return n


def fp32_router_calls(model):
    """Per layer, the calls the fp32 forward has served so far; ``None`` where the option is off."""
    return [(vars(g)[STATE].calls if STATE in vars(g) else None) for _, g in routers(model)]
