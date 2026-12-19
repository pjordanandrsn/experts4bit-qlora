# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The MoE router in fp32 (opt-in; nothing changes unless :func:`enable_fp32_router` is called).

Every decoder layer's router ``g = layer.mlp.gate`` normally computes its logits in the model's dtype (bf16 for the
checkpoints e4b trains). With the option on, each router's forward is rebound to a frozen fp32 copy of itself:

1. the hidden state is upcast to fp32;
2. the copy (the same class, so the family's own router code; its weight the bf16 weight upcast, an exact conversion)
   computes the logits, the top-k routing weights and the indices;
3. the routing weights are cast back to the dtype the STOCK router returns for this family, read once when the option is
   enabled from a probe that draws from a local ``torch.Generator`` (the global RNG is not touched): bf16 for Qwen3-MoE
   and OLMoE, fp32 for Mixtral (the families the unit tests cover).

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

**On OLMoE, ``moe_group > 1`` wants this option** (lane FRP, ``bench/frp/RESULTS-frp.md``): with it on, ``moe_group=4``
passed XMF's held-out check against ``moe_group=1`` (20 draws an arm, gap +0.00127 against the 0.02 bar), and its step-0
losses equal the bench switch's byte for byte, so lane XOF's reading carries to it. Its step-time cost was not read (FRP's
speed question was UNTESTED: an arm kind drifted between the run's halves).

**Frozen routers only.** The copy is taken once, at enable. The option refuses a router whose weight requires a gradient
(``TRAIN_ROUTER=1`` training: the copy would give the weight none), and the rebound forward raises
:class:`Fp32RouterError` if the router's weight has changed since enable: its version counter (an in-place write such as
``load_state_dict``; a write through ``.data`` is not counted), its storage, its device or its dtype (``model.to(...)``). These are host values, read without a
device sync. To change the weights or the dtype, disable the option, change them, and enable it again.

**Order.** Call it after the model is loaded and before any hook is registered on a router, and before
``gradient_checkpointing_enable()``, as the bench switch requires (a hook registered later still runs; a checkpoint's
recompute calls the rebound forward like the forward does). It refuses a second call on a rebound router, a router that
already carries a hook, a router whose class forward has been replaced (a hub kernel installed through
``use_kernel_forward_from_hub``), and a router carrying an instance-level hub kernel (``kernel_layer_name`` on its class
or ``_kernel_funcs`` on the instance): the copy runs the class forward, which must be the family's own. Enable is atomic:
if it raises part-way, every router it had rebound is restored.

**Ownership.** :func:`disable_fp32_router` removes only the forward the option installed; if something has replaced it
since (a wrapper installed on ``module.forward`` after enable), disable raises and leaves it. :func:`fp32_router_calls`
raises on the same condition. ``copy.deepcopy`` of an enabled model copies the rebound forwards by reference, so the
copy's routers would run the ORIGINAL model's fp32 copies: disable the option before copying a model.
:func:`fp32_router_calls` and :func:`disable_fp32_router` raise on such a copy.

    enable_fp32_router(model)     # rebind every router; returns {"layers", "weights_dtype", "copy_bytes", ...}
    disable_fp32_router(model)    # restore every router's stock forward; returns the number restored
    fp32_router_calls(model)      # per layer, calls served by the fp32 forward (None where it is off)
"""
from __future__ import annotations

import copy
import weakref

import torch

#: The attribute on each router holding the option's state, set with ``object.__setattr__`` so it is outside
#: ``_modules`` (a plain object: ``named_modules``, ``named_parameters`` and ``state_dict`` never see the fp32 copy).
STATE = "_e4b_fp32_router"
PROBE_SEED = 2296                       # the issue's number: a fixed local seed, nothing else draws from it
PROBE_TOKENS = 64


class Fp32RouterError(RuntimeError):
    """The fp32 router cannot be enabled as this module says."""


class _State:
    """One router's option state: the fp32 copy, the stock weights dtype, the calls served (a host int), the router it
    belongs to (a weak reference), the router weight's signature at enable, and the forward the option installed."""

    def __init__(self, layer, router, fp32_copy, stock_dtype):
        self.layer, self.copy, self.stock_dtype, self.calls = layer, fp32_copy, stock_dtype, 0
        self.router = weakref.ref(router)
        self.sig = _signature(router.weight)
        self.fn = None


def _signature(w):
    """What changes when a weight is written in place, re-stored, moved or cast: host values only, no device sync."""
    return (w._version, w.data_ptr(), w.device, w.dtype)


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
    if hasattr(type(g), "kernel_layer_name") or "_kernel_funcs" in vars(g):
        raise Fp32RouterError(f"layer {la}'s router carries a hub kernel (kernel_layer_name on its class or _kernel_funcs "
                              f"on the instance: an instance override of the family's forward): refusing")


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
        g = state.router()
        if g is None or _signature(g.weight) != state.sig:
            raise Fp32RouterError(f"layer {state.layer}'s router weight changed after enable_fp32_router (written in "
                                  f"place, re-stored, moved or cast): the fp32 copy is stale; disable the option and "
                                  f"enable it again")
        logits, weights, idx = state.copy(hidden_states.float())
        state.calls += 1
        return logits, weights.to(state.stock_dtype), idx
    return forward


def _owned(la, g):
    """The router's option state, after checking that it is this router's and that its forward is the one installed."""
    state = vars(g)[STATE]
    if state.router() is not g:
        raise Fp32RouterError(f"layer {la}'s fp32-router state belongs to another module (a copy.deepcopy of an enabled "
                              f"model shares the original's forwards): disable the option before copying the model")
    if vars(g).get("forward") is not state.fn:
        raise Fp32RouterError(f"layer {la}'s router forward is no longer the one enable_fp32_router installed (something "
                              f"replaced or wrapped it after enable): refusing")
    return state


def enable_fp32_router(model):
    """Rebind every decoder layer's router to its fp32 copy. Returns a record of what was done."""
    rs = routers(model)
    for la, g in rs:
        _refuse_kernelized(la, g)
        if STATE in vars(g) or "forward" in vars(g):
            raise Fp32RouterError(f"layer {la}'s router is already rebound")
        if _hooks(g):
            raise Fp32RouterError(f"layer {la}'s router already carries a hook: enable the fp32 router before any hook")
        if g.weight.requires_grad:
            raise Fp32RouterError(f"layer {la}'s router weight requires a gradient (a trainable router): the fp32 copy is "
                                  f"frozen and would give it none; the option covers frozen routers only")
    weights_dtype, logits_dtype, idx_dtype = _probe(rs)
    states, copy_bytes = [], 0
    for la, g in rs:
        s = copy.deepcopy(g)
        s.float()
        s.requires_grad_(False)
        if s.weight.dtype != torch.float32 or type(s) is not type(g):
            raise Fp32RouterError(f"layer {la}: the copy is not an fp32 {type(g).__name__}")
        if not torch.equal(s.weight.detach().view(torch.int32), g.weight.detach().float().view(torch.int32)):
            raise Fp32RouterError(f"layer {la}: the copy's weight is not the router's weight upcast")
        copy_bytes += sum(t.numel() * t.element_size() for t in (*s.parameters(), *s.buffers()))
        states.append((g, _State(la, g, s, weights_dtype)))
    installed = []
    try:                                    # atomic: a raise part-way restores every router already rebound
        for g, state in states:
            state.fn = _rebound(state)
            object.__setattr__(g, STATE, state)
            installed.append(g)
            object.__setattr__(g, "forward", state.fn)
    except BaseException:
        for g in installed:
            vars(g).pop("forward", None)
            vars(g).pop(STATE, None)
        raise
    return {"layers": len(rs), "weights_dtype": str(weights_dtype), "stock_logits_dtype": str(logits_dtype),
            "indices_dtype": str(idx_dtype), "router_class": f"{type(rs[0][1]).__module__}:{type(rs[0][1]).__qualname__}",
            "probe_seed": PROBE_SEED, "probe_tokens": PROBE_TOKENS, "copy_bytes": copy_bytes}


def disable_fp32_router(model):
    """Restore every router's stock forward (the class's own). Returns how many routers were restored. Raises, changing
    nothing, if any router's forward is no longer the one the option installed, or its state is another module's."""
    rs = [(la, g) for la, g in routers(model) if STATE in vars(g)]
    for la, g in rs:
        _owned(la, g)
    for _, g in rs:
        object.__delattr__(g, "forward")
        object.__delattr__(g, STATE)
    return len(rs)


def fp32_router_calls(model):
    """Per layer, the calls the fp32 forward has served so far; ``None`` where the option is off. Raises where a router's
    forward is no longer the one the option installed, or its state is another module's."""
    return [(_owned(la, g).calls if STATE in vars(g) else None) for la, g in routers(model)]
