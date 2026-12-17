# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane FRL's switch (bench/frl/FRL-PREREG.md, #2224): every decoder layer's router computes its logits in fp32.

For each decoder layer's router ``g = layer.mlp.gate`` the switch makes a frozen copy ``s`` of ``g`` in fp32: the same
class and so the family's own router code, its weight the bf16 weight upcast (an exact conversion). The copy is held
OUTSIDE the module tree: in a plain object set on ``g`` with ``object.__setattr__``, which ``nn.Module.__setattr__`` would
otherwise register, so ``named_modules``, ``named_parameters``, ``state_dict`` and ``router_param_ids`` see only the
original. ``g.forward`` is rebound to:

1. upcast the hidden state to fp32;
2. call ``s``;
3. cast the routing weights to the dtype the STOCK router returns for this family, read at switch time from a probe built
   from a local ``torch.Generator`` (the global RNG is not drawn): bf16 for Qwen3, OLMoE and Qwen3.5, fp32 for Mixtral.

The fp32 logits and the indices are returned as the router returns them. The input's gradient flows through the upcast;
the copy's weight has no gradient. ``FRL_ROUTER=bf16`` leaves every router as loaded, and the probe runs the same way.

The switch refuses if the ``kernels`` package imports (it could replace Qwen3.5's router forward through
``use_kernel_forward_from_hub``), if gradient checkpointing is already on, or if a router already carries a hook: it goes
after the load and before any hook or ``gradient_checkpointing_enable()``.

Evidence, per layer, for the receipt (``router_evidence``): the calls the rebound forward served, the dtypes of the logits
it returned, how many of those logits are exactly bf16 values (low 16 bits zero), whether the copy's weight equals the
bf16 weight upcast bit for bit, and the dtypes of the routing weights it handed on.

    enable_fp32_router(model)          # the switch alone (probe, then rebind); returns the probe's record
    apply(model, "bf16" | "fp32")      # what a process calls: the checks and the probe in both variants, the rebind in fp32
    router_evidence(model)             # the per-layer evidence
    Kit(variant)                       # the hooks the copied stages call: .switch(model) and .receipt(ctx)
"""
import copy
import importlib
import os
import warnings
from pathlib import Path

import torch

VARIANTS = ("bf16", "fp32")
PROBE_SEED = 2224                       # the issue's number: a fixed local seed, nothing else draws from it
PROBE_TOKENS = 64
STATE = "_frl_switch"                   # the attribute on ``g`` holding the switch's state (outside ``_modules``)


class RouterSwitchError(RuntimeError):
    """The switch cannot be applied as the registration says."""


class _State:
    """The switch's state for one router: the fp32 copy and the evidence counters. A plain object, so the copy inside it
    is in no module tree."""

    def __init__(self, layer, fp32_copy, stock_dtype):
        self.layer, self.copy, self.stock_dtype = layer, fp32_copy, stock_dtype
        self.calls, self.logits, self.exact = 0, 0, None
        self.logits_dtypes, self.weights_dtypes = set(), set()


def refuse_kernels():
    """Refuse if the ``kernels`` package imports: ``Qwen3_5MoeTopKRouter`` is decorated ``use_kernel_forward_from_hub``,
    and with ``kernels`` present a kernelized model could run another forward than the family's own."""
    try:
        importlib.import_module("kernels")
    except ImportError:
        return
    raise RouterSwitchError("the kernels package imports: it could replace a router's forward "
                            "(use_kernel_forward_from_hub), so the kit refuses (FRL-PREREG.md)")


def routers(model):
    """[(layer index, router)] for every decoder layer: ``layer.mlp.gate``, the module the MoE block calls."""
    return [(la, layer.mlp.gate) for la, layer in enumerate(model.model.layers)]


def _hooks(module):
    return sum(len(getattr(module, name, None) or {}) for name in (
        "_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"))


def _checkpointing(model):
    """Whether gradient checkpointing is on: the model's flag under either of transformers' names, or any decoder layer's
    own flag (``GradientCheckpointingLayer.gradient_checkpointing``)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                  # newer transformers renames the property
        flags = [getattr(model, name, False) for name in ("is_gradient_checkpointing", "is_activation_checkpointing")]
    flags += [getattr(layer, "gradient_checkpointing", False) for layer in model.model.layers]
    return any(bool(f) for f in flags)


def _check_order(model):
    """After the load and before any hook or gradient checkpointing; and never twice."""
    if _checkpointing(model):
        raise RouterSwitchError("gradient checkpointing is already on: the switch goes before "
                                "gradient_checkpointing_enable()")
    for la, g in routers(model):
        if _hooks(g):
            raise RouterSwitchError(f"layer {la}'s router already carries a hook: the switch goes before any hook")
        if STATE in vars(g) or "forward" in vars(g):
            raise RouterSwitchError(f"layer {la}'s router is already rebound")


def probe(model):
    """The stock routers' output dtypes on one probe input from a LOCAL generator (the global RNG is not drawn): the
    class's own forward, under no_grad. Returns {"weights_dtype", "logits_dtype", "indices_dtype"}; every layer must
    agree."""
    seen = set()
    for la, g in routers(model):
        gen = torch.Generator(device="cpu").manual_seed(PROBE_SEED)
        x = torch.randn(PROBE_TOKENS, g.weight.shape[1], generator=gen)
        x = x.to(device=g.weight.device, dtype=g.weight.dtype)
        with torch.no_grad():
            logits, weights, idx = type(g).forward(g, x)
        seen.add((str(weights.dtype), str(logits.dtype), str(idx.dtype)))
    if len(seen) != 1:
        raise RouterSwitchError(f"the routers' stock output dtypes differ across layers: {sorted(seen)}")
    weights, logits, idx = seen.pop()
    return {"weights_dtype": weights, "logits_dtype": logits, "indices_dtype": idx, "tokens": PROBE_TOKENS,
            "seed": PROBE_SEED, "layers": len(routers(model))}


def _dtype(name):
    return getattr(torch, name.split(".", 1)[1])


def _fp32_copy(g):
    """A frozen fp32 copy of router ``g``: the same class (the family's own code), the weight upcast exactly."""
    s = copy.deepcopy(g)
    s.float()
    s.requires_grad_(False)
    return s


def _rebound(state):
    """The forward ``g`` runs under the switch."""
    def forward(hidden_states):
        logits, weights, idx = state.copy(hidden_states.float())
        d = logits.detach()
        low = (d.float().view(torch.int32) & 0xFFFF) == 0          # exactly a bf16 value: the low 16 bits are zero
        n = low.sum()
        state.exact = n if state.exact is None else state.exact + n   # stays on the device: no synchronisation
        state.calls += 1
        state.logits += d.numel()
        state.logits_dtypes.add(str(logits.dtype))
        weights = weights.to(state.stock_dtype)
        state.weights_dtypes.add(str(weights.dtype))
        return logits, weights, idx
    return forward


def enable_fp32_router(model, stock=None):
    """The switch: refuses as the module says, reads the stock dtypes from the probe (or takes ``stock``, the probe's
    record), and rebinds every router's forward to its fp32 copy. Returns the probe's record."""
    refuse_kernels()
    _check_order(model)
    stock = probe(model) if stock is None else stock
    want = _dtype(stock["weights_dtype"])
    for la, g in routers(model):
        s = _fp32_copy(g)
        if s.weight.dtype != torch.float32 or s.weight.requires_grad or type(s) is not type(g):
            raise RouterSwitchError(f"layer {la}: the copy is not a frozen fp32 {type(g).__name__}")
        if not torch.equal(s.weight.detach().view(torch.int32), g.weight.detach().float().view(torch.int32)):
            raise RouterSwitchError(f"layer {la}: the copy's weight is not the bf16 weight upcast")
        state = _State(la, s, want)
        object.__setattr__(g, STATE, state)          # outside _modules: named_modules and state_dict do not see it
        object.__setattr__(g, "forward", _rebound(state))
    return stock


def apply(model, variant):
    """What a measuring process calls once, after the load and before any hook or gradient checkpointing. The checks and
    the probe run in both variants; under ``fp32`` the routers are rebound. Returns the switch's record."""
    if variant not in VARIANTS:
        raise RouterSwitchError(f"FRL_ROUTER={variant!r}: the registered variants are {VARIANTS}")
    refuse_kernels()
    _check_order(model)
    stock = probe(model)
    if variant == "fp32":
        enable_fp32_router(model, stock)
    return {"router": variant, "probe": stock, "gradient_checkpointing_at_switch": False, "router_hooks_at_switch": 0}


def router_evidence(model):
    """Per layer: whether the router is rebound, and under the switch the calls it served, the logits' dtypes, how many
    logits it returned and how many were exactly bf16 values, the copy's class and weight (bit-equal to the bf16 weight
    upcast), and the dtypes of the routing weights it handed on."""
    out = []
    for la, g in routers(model):
        state = vars(g).get(STATE)
        if state is None:
            out.append({"layer": la, "rebound": "forward" in vars(g)})
            continue
        s = state.copy
        exact = int(state.exact) if state.exact is not None else 0
        out.append({"layer": la, "rebound": True, "calls": state.calls, "logits": state.logits, "bf16_exact": exact,
                    "logits_dtypes": sorted(state.logits_dtypes), "weights_dtypes": sorted(state.weights_dtypes),
                    "copy_class": f"{type(s).__module__}:{type(s).__qualname__}",
                    "router_class": f"{type(g).__module__}:{type(g).__qualname__}",
                    "copy_weight_dtype": str(s.weight.dtype), "copy_weight_requires_grad": bool(s.weight.requires_grad),
                    "weight_bits_equal": bool(torch.equal(s.weight.detach().view(torch.int32),
                                                          g.weight.detach().float().view(torch.int32)))})
    return out


def _tf32():
    return {"allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision()}


def set_tf32_off():
    """Every process: TF32 off and fp32 matmul precision ``highest``, at start. Returns what is in force after."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return _tf32()


class Kit:
    """The hooks a copied stage calls (``FRL`` in ``rfm_measure.py`` and ``htg_measure.py``): ``switch(model)`` once
    after the load, ``receipt(ctx)`` for the receipt's ``frl`` block. ``variant`` is ``FRL_ROUTER``."""

    def __init__(self, variant):
        if variant not in VARIANTS:
            raise SystemExit(f"FRL_ROUTER={variant!r}: the registered variants are {', '.join(VARIANTS)}")
        self.variant = variant
        self.tf32_at_start = _tf32()
        if self.tf32_at_start != {"allow_tf32": False, "float32_matmul_precision": "highest"}:
            raise SystemExit(f"TF32 is not off at start: {self.tf32_at_start}")
        self.record, self.model, self.copies = None, None, {}

    def hash_copies(self, paths):
        """The sha256 of each copied file this process runs, by file name (the reducer binds them to the pins)."""
        import hashlib
        self.copies = {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths
                       if Path(p).is_file()}
        return self.copies

    def switch(self, model):
        if self.record is not None:
            raise RouterSwitchError("the switch runs once per process")
        self.model = model
        self.record = apply(model, self.variant)
        return self.record

    def receipt(self, ctx):
        rec = {"router": self.variant, "FRL_ROUTER": os.environ.get("FRL_ROUTER"),
               "probe_dtype": self.record["probe"]["weights_dtype"] if self.record else None,
               "switch": self.record, "tf32_at_start": self.tf32_at_start, "tf32_at_receipt": _tf32(),
               "copies": dict(self.copies),
               "evidence": router_evidence(self.model) if self.model is not None else None}
        rec.update(ctx.get("frl_step") or {})
        return rec
