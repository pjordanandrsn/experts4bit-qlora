"""Keep MoE activations across a training step instead of recomputing them under gradient checkpointing (opt-in).

Hugging Face checkpoints each decoder layer whole, so its backward first re-runs the layer's forward: attention AND the MoE block.
Keeping the MoE block's activations skips the MoE half of that recompute: on one rented RTX 5090 at Qwen3-30B-A3B's field recipe,
keeping the last 32 of 48 layers steps at 0.835 [0.823, 0.849] x whole-layer checkpointing (TC1 amendment 21,
``e4b.train.moe-keep.qwen3.5090.2026-10-04``), every trainable gradient ``torch.equal`` with only attention checkpointed
(deterministic mode, on a 4-layer slice). Both sides ran the non-reentrant checkpoint, the default before 0.49.0. The reentrant
one is the default since, is faster by itself (``e4b.train.ckpt-flavour.field.5090.2026-10-07``) and does not reach a kept
layer, so the gain against today's default has not been measured. The price is memory: the MoE block's saved activations live from its
forward to its backward. With grouped-nf4-gemm's ``NF4_QLORA_COMPACT_DELTA=1`` (the padded LoRA delta saves its input, not its padded
block) that is ~55 MB per layer per 380-token micro-batch at fp32 adapters, against 229 MB without it -- so set that too.

``E4B_MOE_KEEP_LAYERS`` = ``all`` or a count ``n`` (the LAST n decoder layers; at the end of the forward every kept layer's
activations coexist whichever n are kept, and the last ones are released first in backward). Unset or 0: unchanged.
``enable_fast_train`` applies it; ``disable_fast_train`` unwinds it. Only checkpointed layers that hold an ``ExpertsLoRA`` are
touched: in each, whole-layer checkpointing is switched off and every OTHER weighted child (attention, a linear-attention or
state-space mixer, a dense MLP) is checkpointed on its own with the layer's own checkpoint function (the caller's
``gradient_checkpointing_kwargs``, e.g. ``use_reentrant=False``). Matched on structure -- the child holding the experts --
never on child names, so a family whose MoE block is ``block_sparse_moe`` / ``feed_forward`` / ``mixer`` gets it too. On a
Qwen3-MoE layer the result is exactly the earlier ``self_attn``-only form.

Hugging Face passes attention its hidden states BY KEYWORD, and a reentrant checkpoint follows gradients only through its
positional inputs. So the wrapper hands every tensor that needs a gradient to the checkpoint by position, whichever way it came
(:func:`_checkpoint_child`). A child with trainable parameters whose checkpointed output still needs no gradient raises: it
would not train, and torch only warns.

A KV cache passed to a training step is dropped, as Hugging Face drops it for a layer it checkpoints: the recompute would write to
it a second time.

The wrapper is the child's ``forward``. A step that replaces that forward (the fused q/k/v projection) has to run first, as
``enable_fast_train`` does. A layer kept before that keeps its three projections, with a warning.
"""
from __future__ import annotations

import functools
import os
import warnings

import torch

#: What is installed on the model this module last changed, read from its modules (:func:`moe_keep_installed`): the kept layers, and
#: their children that are checkpointed on their own. ``skipped_offloaded`` (once it happened) counts layers left alone.
MOE_KEEP_STATS = {"layers": 0, "checkpointed_children": 0}


def moe_keep_layers_requested():
    """``None`` (off), ``"all"``, or a positive layer count, from ``E4B_MOE_KEEP_LAYERS``."""
    v = os.environ.get("E4B_MOE_KEEP_LAYERS", "").strip().lower()
    if v in ("", "0", "off", "none"):
        return None
    if v == "all":
        return "all"
    n = int(v)
    if n < 0:
        raise ValueError(f"E4B_MOE_KEEP_LAYERS must be 'all' or a count >= 0, got {v!r}")
    return n or None


def _holds_experts(module) -> bool:
    """An expert stack lives somewhere below ``module``: an ``ExpertsLoRA`` (e4b's wrapper), or a Hugging Face fused stack --
    a module owning at least two rank-3 parameters with one shared leading ``num_experts`` dimension (``gate_up_proj`` and
    ``down_proj``). One rank-3 tensor is not enough: a depthwise conv (LFM2's short conv, a DeltaNet / Mamba ``conv1d``) owns
    exactly one."""
    from ..lora import ExpertsLoRA

    def _hf_stack(m):
        lead = [p.shape[0] for p in m.parameters(recurse=False) if p.dim() == 3]
        return len(lead) >= 2 and len(set(lead)) == 1 and lead[0] > 1
    return any(isinstance(m, ExpertsLoRA) or _hf_stack(m) for m in module.modules())


def _is_weighted(module) -> bool:
    """A child that does real work: it owns (directly or below) a parameter of rank >= 2. Norms (1-D weights) and
    parameter-free glue are left inside the layer's own forward -- recomputing them buys nothing."""
    return any(p.dim() >= 2 for p in module.parameters())


def _decoder_layers(model):
    """Hugging Face checkpointing units (anything carrying ``gradient_checkpointing``) that contain an ``ExpertsLoRA``.

    Matched on STRUCTURE, not on child names: the MoE block is the direct child that holds the experts (``mlp`` on
    Qwen3 / OLMoE / Mixtral / ERNIE, ``block_sparse_moe`` on Granite, ``feed_forward`` on LFM2 / Jamba, ``mixer`` on
    Nemotron-H, ``experts`` itself on Gemma-4). A layer without experts (a Mamba, Gated DeltaNet or dense layer of a hybrid)
    has no MoE activations to keep and is never touched."""
    return [m for m in model.modules()
            if hasattr(m, "gradient_checkpointing") and m is not model and _holds_experts(m)
            and not any(c is not m and hasattr(c, "gradient_checkpointing") and _holds_experts(c) for c in m.modules())]


def _experts_offloaded(layer) -> bool:
    """True if any ``ExpertsLoRA`` below ``layer`` has its frozen storage off the GPU (an offloaded or arena-backed home)."""
    from ..lora import ExpertsLoRA
    for m in layer.modules():
        if isinstance(m, ExpertsLoRA):
            w = getattr(m.base, "gate_up_proj", None)
            if w is None or not getattr(w, "is_cuda", False) or w.numel() == 0:
                return True
    return False


def _recompute_children(layer):
    """The direct children of ``layer`` to keep checkpointed: every weighted child that does not hold the experts (attention,
    a linear-attention / state-space / short-conv mixer, a parallel dense MLP, a router). On a Qwen3-MoE layer that is exactly
    ``self_attn`` -- the form this module had when it matched ``self_attn`` by name. Empty for a layer whose only weighted child
    is the MoE block (Nemotron-H's MoE layers): nothing is recomputed there."""
    return [(name, c) for name, c in layer.named_children() if _is_weighted(c) and not _holds_experts(c)]


#: What Hugging Face's layers have called the KV cache; ``cache`` in newer transformers. Under another name its ``get_seq_length`` tells.
_CACHE = ("past_key_value", "past_key_values", "layer_past", "cache")


@functools.lru_cache(maxsize=None)
def _cache_cleared_without_grad() -> bool:
    """Does the installed Hugging Face take the KV cache from a checkpointed layer in training mode under ``no_grad`` too? Older
    versions do and newer ones do not. A kept layer has to do as the others do, or a cached forward mixes the two; so a layer is asked."""
    from transformers.modeling_layers import GradientCheckpointingLayer

    class KeptMoELayer(GradientCheckpointingLayer):
        def forward(self, x, layer_past=None):
            return layer_past
    layer = KeptMoELayer()
    layer.gradient_checkpointing, layer._gradient_checkpointing_func = True, lambda fn, *args: fn(*args)
    with torch.no_grad():
        return layer(None, layer_past=0) is None


def _without_cache(layer, kwargs):
    """``kwargs`` without a KV cache, where Hugging Face's ``GradientCheckpointingLayer`` clears it: the recompute would write to it again."""
    if not torch.is_grad_enabled() and not _cache_cleared_without_grad():
        return kwargs
    drop = {} if getattr(layer, "_can_checkpoint_with_cache", False) else {
        k: None for k, v in kwargs.items() if v is not None and (k in _CACHE or hasattr(v, "get_seq_length"))}
    if drop:
        warnings.warn(f"kept MoE layers: a KV cache cannot be used under gradient checkpointing; {', '.join(drop)} set to None", stacklevel=2)
    if kwargs.get("use_cache"):
        drop["use_cache"] = False
    return {**kwargs, **drop}


def _checkpoint_child(ckpt, child, call, args, kwargs):
    """``call(*args, **kwargs)``, the forward of ``child``, under ``ckpt``. The keyword tensors that need a gradient go in by
    position: a reentrant checkpoint cuts the graph at anything else."""
    names = [k for k, v in kwargs.items() if torch.is_tensor(v) and v.requires_grad]
    rest = {k: v for k, v in kwargs.items() if k not in names}

    def run(*inputs):
        at = len(inputs) - len(names)
        return call(*inputs[:at], **rest, **dict(zip(names, inputs[at:])))
    out = ckpt(run, *args, *(kwargs[k] for k in names))
    if torch.is_grad_enabled():
        tensors = [o for o in (out if isinstance(out, (tuple, list)) else (out,)) if torch.is_tensor(o)]
        if tensors and not any(o.requires_grad for o in tensors) and any(p.requires_grad for p in child.parameters()):
            raise RuntimeError(
                f"kept MoE layers: {type(child).__name__} has trainable parameters, but its checkpointed output needs no gradient, "
                "so they would not train. Its input needs no gradient and the checkpoint is a reentrant one: call "
                "model.enable_input_require_grads(), or checkpoint with use_reentrant=False.")
    return out


def moe_keep_installed(model) -> dict:
    """What is in place on ``model`` now, read from its modules: ``layers`` with whole-layer checkpointing off for this setting,
    and ``checkpointed_children``, those of their children whose forward is this module's wrapper."""
    kept = [m for m in model.modules() if hasattr(m, "_e4b_keep_refs") and not m.gradient_checkpointing]
    return {"layers": len(kept),
            "checkpointed_children": sum(hasattr(c.__dict__.get("forward"), "_e4b_moe_keep") for m in kept for c, _ in m._e4b_keep_refs)}


def keep_moe_activations(model, n="all", verbose: bool = False) -> int:
    """Keep the MoE block's activations in the last ``n`` (or ``"all"``) checkpointed MoE-bearing layers of ``model``: the
    layer's whole-layer checkpointing is switched off and each of its other weighted children is checkpointed on its own
    (:func:`_recompute_children`). Returns the number of layers changed (0 when Hugging Face gradient checkpointing is off:
    there is no recompute to avoid).

    The order is ``enable_fast_train(model)`` first, then this. The other way round the kept layers' q/k/v are not fused (it
    warns): the gradients are right, only the fusion is lost. ``E4B_MOE_KEEP_LAYERS`` and ``QLoRASetup(keep_moe_layers=n)`` keep the order."""
    if getattr(model, "_e4b_kept_layers", None) is not None:
        raise ValueError("keep_moe_activations: this model keeps whole layers by length (keep_layers_under_gb); use one of the two")
    layers = [m for m in _decoder_layers(model) if m.gradient_checkpointing and not hasattr(m, "_e4b_keep_refs")]
    # Expert offload REQUIRES the layer's recompute: its backward re-dequantizes from whatever the recompute re-staged, and an
    # un-recomputed layer's experts are evicted by then (offload.py's invariant). A layer whose expert storage is not resident
    # on the GPU is therefore never kept; the count says how many were left on whole-layer checkpointing for that reason.
    offloaded = [m for m in layers if _experts_offloaded(m)]
    if offloaded:
        MOE_KEEP_STATS["skipped_offloaded"] = MOE_KEEP_STATS.get("skipped_offloaded", 0) + len(offloaded)
        layers = [m for m in layers if m not in offloaded]
    if n != "all":
        layers = layers[-int(n):] if int(n) > 0 else []
    n_children = 0
    for layer in layers:
        ckpt = getattr(layer, "_gradient_checkpointing_func", None)
        if ckpt is None:
            from torch.utils.checkpoint import checkpoint
            ckpt = functools.partial(checkpoint, use_reentrant=False)
        refs = []
        for _name, child in _recompute_children(layer):
            def forward(*args, _orig=child.forward, _child=child, _ckpt=ckpt, _layer=layer, **kwargs):
                # training mode, as Hugging Face's own layer checkpointing asks; and not inside it, when a trainer has switched
                # whole-layer checkpointing on again (gradient_checkpointing_enable), or the child would be recomputed twice
                if _layer.training and not _layer.gradient_checkpointing:
                    return _checkpoint_child(_ckpt, _child, _orig, args, _without_cache(_layer, kwargs))
                return _orig(*args, **kwargs)
            forward._e4b_moe_keep = True
            refs.append((child, child.__dict__.get("forward")))      # None: the class's forward
            child.forward = forward
        n_children += len(refs)
        layer._e4b_keep_refs = refs
        layer.gradient_checkpointing = False
    MOE_KEEP_STATS.update(moe_keep_installed(model))
    if verbose:
        print(f"[e4b.moe_keep] MoE activations kept in {len(layers)} layer(s); {n_children} non-MoE child(ren) still checkpointed"
              + (f"; {len(offloaded)} offloaded layer(s) left on whole-layer checkpointing" if offloaded else ""))
    return len(layers)


def release_moe_activations(model) -> int:
    """Undo ``keep_moe_activations``: whole-layer checkpointing back on, every wrapped child with the forward it had."""
    n = 0
    for layer in _decoder_layers(model):
        refs = getattr(layer, "_e4b_keep_refs", None)
        if refs is not None:
            for child, forward in refs:
                if forward is None:
                    child.__dict__.pop("forward", None)
                else:
                    child.forward = forward
            del layer._e4b_keep_refs
            layer.gradient_checkpointing = True
            n += 1
    if n:
        MOE_KEEP_STATS.update(moe_keep_installed(model))
    return n
