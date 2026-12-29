# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Layer-major gradient accumulation for expert-offloaded training (``LAYER_MAJOR=1``; opt-in, default off).

The stock accumulation loop runs each micro-batch's whole forward and backward before the next one. Under expert offload
(``OFFLOAD_EXPERTS=1``) every layer's experts then cross the host link twice per micro-batch, forward and recompute, so a
step of M micro-batches stages M x (2n - 1) layers. This step runs every micro-batch through layer L before layer L+1, with
the layer held resident across them (:func:`~experts4bit_qlora.engines.offload.hold_forward_residency`), then takes ONE
backward of the weighted sum of the micro-batch losses. Autograd's backward is then layer-major on its own (assumption A1,
``bench/q235/staged-bytes``, tested under both checkpoint kinds): each layer's M recomputes run back to back on one staging.
A step stages 2n - 1 layers in steady state (2n from cold): M times fewer bytes.

What is the same as the stock loop, and what is not:
- The forward of each micro-batch is the model's own, call for call: the embedding, the causal mask and the rotary
  embedding are built exactly as the model's forward builds them, each decoder layer is called with the same arguments
  (so its gradient checkpoint, reentrant or not, is the one the model installed), and the final norm, the head and the
  loss run through the model's OWN forward (``inputs_embeds`` = the last layer's output, with the decoder layers swapped
  out for that call), so a loss patch such as e4b's chunked loss applies unchanged. Losses are ``torch.equal`` to the
  stock forward's (``tests/test_layer_major.py``).
- The gradients are the same weighted sum in a different summation order: one backward of the sum, where the stock loop
  accumulates M backwards into ``.grad``. In bf16 that moves bits; the registered band is the parity test's, not equality.
- Memory: every micro-batch's checkpointed layer inputs and its loss's saved state are alive until the one backward. With
  e4b's chunked loss engaged (``E4B_CHUNKED_LM_LOSS``) the loss keeps no logits, and Q235's Shape B costs about +0.8 GB
  (``bench/q235/staged-bytes``). Without it (``0``, or ``auto`` under its gate), each micro-batch's stock loss keeps its
  full fp32 log-probabilities, tokens x vocab x 4 bytes, so M micro-batches hold M of them at once. ``auto`` therefore adds
  them up here and chunks the whole update where the sum would pass a fifth of the card
  (:func:`~experts4bit_qlora.engines.chunked_lm_loss.auto_chunks_update`). The per-layer working set is unchanged.
- Drift guard: the forward above reproduces the model's own preamble, so a transformers release that changes that
  forward would make it diverge silently. On its first call for a model, the step therefore also runs each micro-batch
  through the stock forward (gradients on, the same path the stock loop takes, its graph discarded) and refuses, before
  any backward, unless every loss is ``torch.equal``. It first checks that the stock forward is itself reproducible here
  (one micro-batch twice), so a nondeterministic device path refuses as that, not as drift. M + 1 extra forwards, and two
  for each changed copy (below). They run before the step's own forward, each graph dropped before the next, so they never
  sit on top of the step's saved state.
  Dropout is refused outright: it would make neither the guard nor the stock-loop equality hold.
- A passed guard speaks for the KIND of micro-batch it saw (:func:`_kinds`: is there a mask, are there positions, are the
  rows wider than the sliding window), not for others. A later step that brings a new kind runs the guard again, on those
  micro-batches alone. What only the values tell apart (a mask that hides a token, positions that start again within a row)
  is settled in the same guard, on a changed copy of a micro-batch where the real ones do not show it (:func:`_variants`):
  so a packed or padded row met first at step 1,000 needs no guard then, and no step reads the device to find out.
- What a micro-batch may hold is :data:`BATCH_KEYS`; any other key is refused by name. ``position_ids`` reach the mask, the
  rotary embedding and every layer as the model's forward passes them, so rows that pack several examples, each from
  position 0 and without an ``attention_mask``, keep them apart as the stock forward does. ``real_places`` is not for the
  model: it says which places the experts compute (:mod:`~experts4bit_qlora.engines.pad_experts`), in every forward of that
  micro-batch, the guard's too.

Supported: the classes in :data:`SUPPORTED`: Qwen3-MoE, Mixtral and OLMoE (one preamble: an embedding, one causal or
sliding-window mask, one rotary), and Gemma-4's text model (its own preamble: a full and a sliding mask chosen per layer by
``config.layer_types``, the rotary per layer type, and one ``shared_kv_states`` dict per micro-batch, since layer-major runs
every micro-batch through a layer before the next and a shared dict would hand a layer another micro-batch's keys;
bench/layer-major-families/DESIGN.md). Anything else is refused by name, as is a model that returns router logits (the
auxiliary loss would need the layers' router outputs, which the head-only call cannot see), Mixtral's training-time
``router_jitter_noise`` (a random draw the stock loop takes in another order) and Gemma-4's per-layer embeddings (built
from the input ids, which the head-only call does not have).

Cross-micro-batch expert execution (``moe_group``, "XMB"; opt-in, default 1 = off). With ``moe_group = g > 1``, each layer
that holds an MoE block runs every group of g consecutive micro-batches as one unit:
- the layer's own forward runs once per micro-batch with its MoE block deferred: a stand-in records the block's input and
  returns negative zeros, so the layer's ``residual + block(...)`` returns the residual bit for bit (``x + -0.0`` is ``x``);
- the block (router and experts) then runs ONCE over the group's tokens, concatenated in micro-batch order (micro-batches
  of different widths are fine: the block flattens its tokens), and its output is split back and added to each residual.
- The checkpoint unit is the group: the layer's own checkpoint function wraps it, so the saved inputs are the same g tensors
  as before, and the backward recomputes the group's g attention passes and one block dispatch. The working set of that
  recompute and backward is about g micro-batches' worth, where it was one.
- Residency is unchanged: the block's experts are staged once per group, inside the same hold, so a step still stages
  2n - 1 layers in steady state.
- Numerics. The split adds no arithmetic: run one micro-batch per group, it is ``torch.equal`` to the stock forward, and the
  first ``g > 1`` step of a model checks exactly that (:class:`LayerMajorDriftError` otherwise). The grouped dispatch is NOT
  promised the same bytes. The router's linear and the adapter delta's batched products run at the group's row count, and
  the kernels choose their algorithm by shape (cuBLAS; grouped-nf4-gemm's bucketed delta from 16,384 routed rows); a
  last-bit change in a router score near a top-k tie changes that token's experts. At ``g > 1`` the losses are therefore
  the model's own to rounding, not the stock forward's bytes, and the first-step guard records their difference in
  :data:`XMB_STATS` rather than refusing on it (it warns past :data:`XMB_WARN_REL`, a gross check).
- Router precision. On OLMoE-1B-7B, ``g > 1`` wants the fp32 router (:mod:`experts4bit_qlora.engines.fp32_router`, opt-in):
  under the option ``g = 4`` passed the held-out check (lane FRP), with its step-time cost not read; there is no valid reading
  of ``g > 1`` under the stock bf16 router there. On Qwen3-30B-A3B the fp32 router costs held-out loss of its own (lane XNF).
- Supported for the classes in :data:`XMB_SUPPORTED` (their decoder layers end ``residual + block(norm(residual))``); a layer
  with no expert block (a dense layer) runs per micro-batch as before. Refused: another class; dense offload (its per-layer
  hooks would close before the deferred block runs); a model with no expert block to defer; forward hooks on a decoder
  layer or its MoE block (a layer hook would see the output without the block's, a block hook one call per group).
"""
from __future__ import annotations

import contextlib
import functools
import operator
import warnings

import torch

import weakref

from . import index_cache, pad_experts
from .chunked_lm_loss import update_loss
from .offload import backward_prefetch_default_scope, hold_forward_residency, offload_handles

#: Causal-LM classes whose decoder forward this module reproduces (read in transformers' source, test-pinned).
SUPPORTED = ("Qwen3MoeForCausalLM", "MixtralForCausalLM", "OlmoeForCausalLM", "Gemma4ForCausalLM")

#: The classes ``moe_group > 1`` supports: decoder layers that end ``residual + block(norm(residual))`` (transformers 5.18
#: and 5.27 source). Not Gemma-4: its layer normalises the block's output and runs a dense MLP beside it.
XMB_SUPPORTED = ("Qwen3MoeForCausalLM", "MixtralForCausalLM", "OlmoeForCausalLM")

#: What a micro-batch may hold. Another key is refused: the stock forward might use it, and this step would drop it silently.
BATCH_KEYS = ("input_ids", "labels", "attention_mask", "position_ids", "real_places")

#: Models whose first layer-major step matched the stock forward (the drift guard); weak, so a freed model drops out.
_VERIFIED: "weakref.WeakSet" = weakref.WeakSet()

#: Per model, the kinds of micro-batch a passed guard has compared (:func:`_kinds`), each as ``(split, kind)``.
_VERIFIED_KINDS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()

#: Models whose first ``moe_group > 1`` step matched the stock forward with one micro-batch per group (the split's guard).
_XMB_VERIFIED: "weakref.WeakSet" = weakref.WeakSet()

#: ``moe_group > 1`` counters. ``guard``: what the last split guard read, ``{"moe_group", "equal", "max_abs_diff",
#: "grouped", "stock"}`` -- the grouped losses against the stock forward's, recorded, not required equal. ``dispatches``:
#: every call of a deferred block, a checkpoint recompute's included; ``micro_batches``: the micro-batches those calls carried.
XMB_STATS = {"guard": None, "dispatches": 0, "micro_batches": 0}

#: The first ``moe_group > 1`` step warns (does not refuse) when a grouped loss is further than this, relative, from the stock
#: forward's: a gross check for a split or a block that is wrong, not a bound on rounding. Rounding in the router is not
#: measured against it.
XMB_WARN_REL = 1e-2


class LayerMajorDriftError(RuntimeError):
    """The layer-major forward's losses differ from the model's stock forward: the reproduced preamble has drifted."""


class LayerMajorNotReproducibleError(RuntimeError):
    """The model's stock forward is not bit-reproducible here (two runs of one micro-batch differ), so the drift guard's
    ``torch.equal`` cannot decide anything on this device or kernel path."""


def _dropout_rates(model):
    """Every nonzero dropout probability the model can draw: ``nn.Dropout`` modules and the config's ``*dropout*``
    floats (Qwen3-MoE's attention dropout is a config float applied functionally, not a module)."""
    rates = {f"config.{k}": v for k, v in model.config.to_dict().items()
             if "dropout" in k and isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0}
    rates.update({n: m.p for n, m in model.named_modules() if isinstance(m, torch.nn.Dropout) and m.p > 0})
    return rates


def _refuse(model) -> None:
    name = type(model).__name__
    if name not in SUPPORTED:
        raise NotImplementedError(
            f"layer_major_step: {name} is not supported (v1: {', '.join(SUPPORTED)}); use the stock accumulation loop"
        )
    if getattr(model, "_e4b_kept_layers", None) is not None:
        raise NotImplementedError(
            "layer_major_step: this model keeps whole layers by length (keep_layers_under_gb). Every micro-batch's forward runs before the one "
            "backward here, so the kept layers of all of them would be alive at once; call release_kept_layers first"
        )
    if getattr(model.config, "output_router_logits", False):
        raise NotImplementedError(
            "layer_major_step: output_router_logits is on; the router auxiliary loss is not carried by the layer-major step"
        )
    if model.training and float(getattr(model.config, "router_jitter_noise", 0) or 0) > 0:
        raise NotImplementedError(
            f"layer_major_step: router_jitter_noise is {model.config.router_jitter_noise}; the router's training-time noise is a "
            "random draw layer-major takes in another order than the stock loop, so its losses would not be the stock loop's"
        )
    if name == "Gemma4ForCausalLM" and getattr(model.model.config, "hidden_size_per_layer_input", 0):
        raise NotImplementedError(
            "layer_major_step: Gemma-4's per-layer embeddings (hidden_size_per_layer_input) are on; they are built from the "
            "input ids, which the head-only call does not have, so this model is not supported yet"
        )
    rates = _dropout_rates(model) if model.training else {}
    if rates:
        raise NotImplementedError(
            f"layer_major_step: dropout is on ({rates}); layer-major draws the random stream in another order than the "
            "stock loop, so its losses would not be the stock loop's, and the drift guard's extra forward would shift "
            "training's random stream"
        )


def _refuse_batches(model, batches, moe_group) -> None:
    for k, b in enumerate(batches):
        unknown = sorted(set(b) - set(BATCH_KEYS))
        if unknown:
            raise ValueError(
                f"layer_major_step: micro-batch {k} holds {unknown}, which this step does not carry to the model (it takes "
                f"{', '.join(BATCH_KEYS)}); dropping it could train another loss than the stock loop's. Leave it out, or use "
                "the stock accumulation loop"
            )
    if any(b.get("real_places") is not None for b in batches):
        if not pad_experts.padding_is_left_out(model):
            raise ValueError("layer_major_step: a micro-batch says its real_places, but this model's experts compute every place; call "
                             "pad_experts.leave_padding_out(model) first")
        if moe_group != 1:
            raise NotImplementedError("layer_major_step: real_places with moe_group > 1: the experts are called once for several micro-batches there")


def _stock(model, b):
    """One micro-batch's loss by the model's own forward."""
    with pad_experts.computing(b.get("real_places")):
        return model(**{k: v for k, v in b.items() if k != "real_places"}, use_cache=False).loss.detach()


def _in_its_places(call, places):
    """``call`` of one micro-batch's layers, with its experts at its own places."""
    def calling(layer, i, h):
        with pad_experts.computing(places):
            return call(layer, i, h)
    return calling


def _kinds(cfg, batches) -> list:
    """What a micro-batch holds that decides its path through the preamble, one tuple each: is there a mask, are there
    positions, are the rows wider than the model's sliding window (narrower ones never meet it), does it leave padding out. Nothing is read from the
    device, since this runs in every step; what the values decide is :func:`_variants`' part."""
    window = getattr(cfg, "sliding_window", None)
    return [(b.get("attention_mask") is not None, b.get("position_ids") is not None,
             window is not None and b["input_ids"].shape[-1] > window, b.get("real_places") is not None) for b in batches]


def _variants(which, batches, kinds) -> list:
    """What a kind's values can bring later and none of its micro-batches in this guard shows: a mask that hides a token,
    positions that start again within a row. One ``(name, micro-batch)`` each, a changed copy of the kind's first. (The other
    way round needs no copy: a mask that hides nothing and positions 0..T-1 are what the model takes without them.) The
    change is at every row's second token, so that nearly every loss position depends on it; the last token's output is in no
    loss, so a change there would prove nothing. Reads the device, so it is for the guard's steps only."""
    out = []
    for kind in dict.fromkeys(kinds):
        same = [(k, b) for k, b, x in zip(which, batches, kinds) if x == kind]
        k, first = same[0]
        t = first["input_ids"].shape[-1]
        for key, plain, name in (
                ("attention_mask", torch.ones_like, "a mask that hides a token"),
                ("position_ids", lambda x: torch.arange(t, device=x.device).expand_as(x), "positions that start again")):
            if first.get(key) is None or first[key].dim() != 2 or t < 3:
                continue
            if torch.stack([(b[key] != plain(b[key])).any() for _, b in same]).any().item():
                continue                                     # a real one shows it
            changed = plain(first[key]).clone()
            if key == "attention_mask":
                changed[:, 1] = 0
            else:
                changed[:, 1:] -= 1
            out.append((f"a copy of {k} with {name}", {**first, key: changed}))
    return out


@contextlib.contextmanager
def _without_layers(inner):
    """For the head-only call: the decoder stack swapped for an empty one, restored on exit."""
    saved = inner.layers
    inner.layers = torch.nn.ModuleList()
    try:
        yield
    finally:
        inner.layers = saved


def _shared_kv_states():
    """A fresh per-forward store for Gemma-4's KV sharing, as its text model's forward starts each forward with one."""
    from collections import UserDict
    return UserDict()


def _preamble(model, inner, cfg, b):
    """What the model's own decoder forward builds before its layer loop, for one micro-batch (no cache in training).
    Returns ``(hidden, call)``: the embedding output and ``call(layer, i, h)``, which calls layer ``i`` with exactly the
    arguments that forward passes it."""
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    emb = inner.embed_tokens(b["input_ids"])
    pos = b.get("position_ids")
    if pos is None:
        pos = torch.arange(emb.shape[1], device=emb.device).unsqueeze(0)
    mk = dict(config=cfg, inputs_embeds=emb, attention_mask=b.get("attention_mask"), past_key_values=None, position_ids=pos)
    if type(model).__name__ == "Gemma4ForCausalLM":
        masks = {"full_attention": create_causal_mask(**mk), "sliding_attention": create_sliding_window_causal_mask(**mk)}
        pe = {t: inner.rotary_emb(emb, pos, t) for t in inner.unique_layer_types}
        shared = _shared_kv_states()

        def call(layer, i, h):
            t = cfg.layer_types[i]
            return layer(h, None, shared_kv_states=shared, position_embeddings=pe[t], attention_mask=masks[t],
                         position_ids=pos, past_key_values=None)
        return emb, call
    mask_function = create_causal_mask if getattr(cfg, "sliding_window", None) is None else create_sliding_window_causal_mask
    mask, pe = mask_function(**mk), inner.rotary_emb(emb, position_ids=pos)

    def call(layer, i, h):
        return layer(h, attention_mask=mask, position_ids=pos, past_key_values=None, use_cache=False, position_embeddings=pe)
    return emb, call


def _moe_group(moe_group, n):
    """``moe_group`` checked: an integer (not a bool) from 1 to the number of micro-batches; 1 is accepted as it is."""
    if isinstance(moe_group, bool):
        raise TypeError("layer_major_step: moe_group must be an int, got bool")
    try:
        g = operator.index(moe_group)
    except TypeError:
        raise TypeError(f"layer_major_step: moe_group must be an int, got {type(moe_group).__name__}") from None
    if g != 1 and not 1 <= g <= n:
        raise ValueError(f"layer_major_step: moe_group={g}, but it must be from 1 to the {n} micro-batches")
    return g


def _hooked(module) -> bool:
    return bool(module._forward_hooks or module._forward_pre_hooks)


def _refuse_xmb(model, layers) -> None:
    name = type(model).__name__
    if name not in XMB_SUPPORTED:
        raise NotImplementedError(
            f"layer_major_step: moe_group > 1 does not support {name} (supported: {', '.join(XMB_SUPPORTED)}); use moe_group=1"
        )
    if any(getattr(m, "_dense_offload", None) is not None for m in model.modules()):
        raise NotImplementedError(
            "layer_major_step: moe_group > 1 with dense offload: its per-layer hooks would close before the deferred MoE "
            "block runs; use moe_group=1"
        )
    blocks = [(i, layer, _moe_child(layer)) for i, layer in enumerate(layers)]
    blocks = [(i, layer, child) for i, layer, child in blocks if child is not None]
    if not blocks:
        raise NotImplementedError(
            "layer_major_step: moe_group > 1, but no decoder layer holds an expert block it can defer (an ExpertsLoRA or a "
            "fused expert stack); use moe_group=1"
        )
    hooked = [i for i, layer, child in blocks if _hooked(layer) or _hooked(layer._modules[child])]
    if hooked:
        raise NotImplementedError(
            f"layer_major_step: moe_group > 1 with forward hooks on decoder layer(s) {hooked} or their MoE block: under the "
            "split a layer hook sees the layer's output without the block's, and a block hook sees one call per group; "
            "use moe_group=1"
        )


def _moe_child(layer):
    """The name of the layer's direct child that holds its experts (matched on structure, as ``moe_keep`` does), or ``None``
    for a layer without one. More than one is refused: the split defers exactly one block."""
    from .moe_keep import _holds_experts
    names = [n for n, c in layer.named_children() if _holds_experts(c)]
    if len(names) > 1:
        raise NotImplementedError(f"layer_major_step: moe_group > 1 found {len(names)} expert blocks in one layer ({names})")
    return names[0] if names else None


class _DeferredBlock(torch.nn.Module):
    """Stands in for a layer's MoE block while the layer runs one micro-batch: records the block's input and returns negative
    zeros, so the layer's ``residual + block(...)`` returns the residual bit for bit."""

    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, x, *args, **kwargs):
        if args or kwargs:
            raise NotImplementedError("layer_major_step: moe_group > 1: the MoE block was called with more than its input")
        self.inputs.append(x)
        return torch.full_like(x, -0.0)


def _xmb_unit(layer, i, calls, child, *hs):
    """Layer ``i`` over one group of micro-batches (the checkpoint unit): each micro-batch's layer forward with the block
    deferred, then the block once over the group's tokens, its output split back onto each residual."""
    stub, block = _DeferredBlock(), layer._modules[child]
    had = "gradient_checkpointing" in layer.__dict__
    saved = layer.__dict__.get("gradient_checkpointing")
    layer._modules[child] = stub
    layer.gradient_checkpointing = False          # this function is the checkpoint unit: the layer must not nest its own
    try:
        mids = [call(layer, i, h) for call, h in zip(calls, hs)]
    finally:
        layer._modules[child] = block
        if had:
            layer.gradient_checkpointing = saved
        else:
            del layer.gradient_checkpointing
    xs = stub.inputs
    if len(xs) != len(hs):
        raise LayerMajorDriftError(
            f"layer_major_step: moe_group > 1: layer {i}'s forward called its MoE block {len(xs)} time(s) for {len(hs)} "
            "micro-batch(es), not once each; this transformers version's decoder layer is not the one the split reads"
        )
    width = xs[0].shape[-1]
    flat = xs[0].reshape(-1, width) if len(xs) == 1 else torch.cat([x.reshape(-1, width) for x in xs])
    XMB_STATS["dispatches"] += 1                  # counted before the call: a non-reentrant recompute may stop inside it
    XMB_STATS["micro_batches"] += len(hs)
    out = block(flat.unsqueeze(0)).reshape(-1, width)
    res, at = [], 0
    for mid, x in zip(mids, xs):
        n = x.numel() // width
        res.append(mid + out[at:at + n].view(x.shape))   # the layer's own `residual + block(...)`, the residual first
        at += n
    return tuple(res)


def _grouped(layer, i, group, child):
    """One group through layer ``i``: the unit under the layer's own checkpoint function when the layer checkpoints (the
    condition transformers' layers use), else as is. Returns the group's outputs."""
    fn = functools.partial(_xmb_unit, layer, i, [s[1] for s in group], child)
    hs = [s[0] for s in group]
    if getattr(layer, "gradient_checkpointing", False) and layer.training and torch.is_grad_enabled():
        outs = layer._gradient_checkpointing_func(fn, *hs)
    else:
        outs = fn(*hs)
    return (outs,) if torch.is_tensor(outs) else tuple(outs)


def _layers(inner, cfg, states, group, split):
    """Every micro-batch through every decoder layer, layer by layer. ``split`` False: each micro-batch's layer call, as the
    model's forward makes it. ``split`` True: a layer with an expert block runs groups of ``group`` micro-batches."""
    for i, layer in enumerate(inner.layers[: cfg.num_hidden_layers]):
        child = _moe_child(layer) if split else None
        if child is None:
            for s in states:
                s[0] = s[1](layer, i, s[0])
            continue
        for j in range(0, len(states), group):
            grp = states[j:j + group]
            for s, out in zip(grp, _grouped(layer, i, grp, child)):
                s[0] = out


def _forward(model, inner, cfg, batches, handles, group, split):
    """The layer-major forward: preambles, the layers under the residency hold, then the head-only call. Returns the
    micro-batch losses, with their graphs."""
    states = [list(_preamble(model, inner, cfg, b)) for b in batches]      # [hidden, call] per micro-batch
    for s, b in zip(states, batches):
        if b.get("real_places") is not None:
            s[1] = _in_its_places(s[1], b["real_places"])
    with hold_forward_residency(handles):
        _layers(inner, cfg, states, group, split)
    losses = []
    with _without_layers(inner):
        for s, b in zip(states, batches):
            out = model(inputs_embeds=s[0], attention_mask=b.get("attention_mask"), labels=b["labels"], use_cache=False)
            losses.append(out.loss)
    return losses


def layer_major_step(model, batches, weights, handles=None, moe_group=1):
    """One accumulation step, layer-major. Returns the micro-batch losses (detached), after the backward.

    ``batches``: one dict per micro-batch with ``input_ids``, ``labels`` and optionally ``attention_mask`` and
    ``position_ids`` (as the stock loop passes them to ``model(...)``; :data:`BATCH_KEYS`), and ``real_places`` for the experts. ``weights``: each micro-batch's weight in the step's loss (the stock loop's
    ``1 / GRAD_ACCUM``, or a token share). The backward is ``sum(w_k * loss_k)``. ``handles``: the offload handles to hold
    (default: :func:`offload_handles`); an empty list runs the same schedule with nothing held.

    ``moe_group``: micro-batches per MoE dispatch (cross-micro-batch expert execution; module docstring). ``1``, the
    default, is the path above, call for call. ``g > 1`` runs each layer's MoE block once per group of ``g`` consecutive
    micro-batches (the last group may be smaller); its losses are not promised the stock forward's bytes. The first
    ``g > 1`` step of a model also runs its guard: the stock forward of every micro-batch plus one repeat (as at ``g = 1``)
    and the split with each micro-batch alone, ``2M + 1`` extra forwards, once. Refused: not an integer from 1 to
    ``len(batches)``, a class outside :data:`XMB_SUPPORTED`, dense offload, no layer with an expert block to defer, and
    forward hooks on a decoder layer or its MoE block.

    Backward prefetch (``E4B_BACKWARD_PREFETCH``, ``engines/offload.py``) and the backward index cache
    (``E4B_BACKWARD_INDEX_CACHE``, read when the step starts; ``engines/index_cache.py``) are on by default for a step
    whose experts are offloaded (a resident step keeps the path above):
    the next layer's experts are copied while this layer's backward runs, and grouped-nf4-gemm's upload memo is widened
    so the backward reuses the forward's device index tensors instead of uploading them behind that copy. The same
    bytes, and in the backward about one layer's expert stack more peak memory (two layers resident instead of one).
    Either flag set off (``0`` / ``false`` / ``off`` / ``no``) is the path above, call for call; set on, prefetch runs
    everywhere and the cache refuses a missing upload memo. Measured: lanes BIX (#2303) and BXS (#2307).
    """
    _refuse(model)
    _refuse_batches(model, batches, moe_group)
    if len(batches) != len(weights):
        raise ValueError(f"layer_major_step: {len(batches)} micro-batches but {len(weights)} weights")
    g = _moe_group(moe_group, len(batches))
    inner = model.model
    cfg = inner.config
    if g > 1:
        _refuse_xmb(model, inner.layers[: cfg.num_hidden_layers])
    handles = offload_handles(model) if handles is None else list(handles)
    # Backward prefetch and the backward index cache are on by default for a step whose experts are offloaded (lanes
    # BIX #2303, BXS #2307); a resident step keeps its old path at the default, and each flag set off is the path as it
    # was, call for call (engines/offload.py, engines/index_cache.py).
    offloaded = bool(handles)
    with (backward_prefetch_default_scope() if offloaded else contextlib.nullcontext()), \
            index_cache.step_scope(cfg.num_hidden_layers, len(batches), g, default_on=offloaded):
        return _step(model, inner, cfg, batches, weights, handles, g)


def _guard_forwards(model, inner, cfg, batches, handles, split):
    """The guard's reference: each micro-batch's stock loss, after checking that the first one repeats bit for bit; and, for
    ``moe_group > 1``, its loss through the split alone (``None`` otherwise). One graph alive at a time."""
    with torch.enable_grad():
        stock = [_stock(model, b) for b in batches]
        again = _stock(model, batches[0])
        if not torch.equal(again, stock[0]):
            raise LayerMajorNotReproducibleError(
                f"layer_major_step: the stock forward is not bit-reproducible here ({float(stock[0])!r} then "
                f"{float(again)!r} for one micro-batch), so the drift check cannot run. No backward ran. Use the stock "
                "accumulation loop, or make the forward deterministic"
            )
        # The split's own check: one micro-batch per group adds no arithmetic, so it must equal the stock forward. The grouped
        # losses are compared too, and recorded, not required equal (module docstring, "Numerics").
        return stock, [_forward(model, inner, cfg, [b], handles, 1, True)[0].detach() for b in batches] if split else None


def _guard_copies(model, inner, cfg, due, batches, kinds, handles, split) -> None:
    """The guard on each of :func:`_variants`' copies; nothing of them outlives this call."""
    for name, b in _variants(due, [batches[k] for k in due], [kinds[k] for k in due]):
        with torch.enable_grad():
            stock = _stock(model, b)
        _compare([name], [stock], [_forward(model, inner, cfg, [b], handles, 1, split)[0].detach()], split)


def _compare(which, stock, ref, split) -> None:
    bad = [i for i, (got, want) in enumerate(zip(ref, stock)) if not torch.equal(got, want)]
    if bad:
        what = ("the split (each micro-batch alone through moe_group's deferred MoE block) has drifted from this "
                "transformers version's decoder layer, or its preamble has") if split else \
            "the reproduced decoder preamble has drifted from this transformers version"
        raise LayerMajorDriftError(
            f"layer_major_step: micro-batch(es) {[which[i] for i in bad]} lose torch.equal against the stock forward "
            f"(e.g. {float(ref[bad[0]])!r} vs {float(stock[bad[0]])!r}); {what}. No backward ran. Use the stock "
            "accumulation loop"
        )


def _record_grouped(grouped, stock, g) -> None:
    """``XMB_STATS["guard"]``: the grouped losses beside the stock forward's, with a warning past :data:`XMB_WARN_REL`."""
    pairs = [(float(a), float(b), float((a.double() - b.double()).abs())) for a, b in zip(grouped, stock)]
    rel = max(d / max(abs(b), 1e-12) for _, b, d in pairs)
    XMB_STATS["guard"] = {
        "moe_group": g, "equal": all(torch.equal(a, b) for a, b in zip(grouped, stock)),
        "max_abs_diff": max(d for _, _, d in pairs),
        "max_rel_diff": rel, "grouped": [a for a, _, _ in pairs], "stock": [b for _, b, _ in pairs]}
    if rel > XMB_WARN_REL:
        warnings.warn(
            f"layer_major_step: at moe_group={g} the first step's losses are {rel:.3g} (relative) from the stock "
            f"forward's, past the {XMB_WARN_REL:g} at which this warns; rounding in the router moves them far less "
            "than that on a healthy run. XMB_STATS['guard'] has both", RuntimeWarning, stacklevel=4)


def _step(model, inner, cfg, batches, weights, handles, g):
    """``layer_major_step`` after its refusals: the guard's stock forwards when one is due, the forward, the guard's
    comparison, the backward. The guard's changed copies are compared before the step's forward."""
    split = g > 1
    first = model not in _VERIFIED or (split and model not in _XMB_VERIFIED)
    seen, kinds = _VERIFIED_KINDS.setdefault(model, set()), [(split, k) for k in _kinds(cfg, batches)]
    due = [k for k in range(len(batches)) if first or kinds[k] not in seen]
    with update_loss(model, batches):                       # E4B_CHUNKED_LM_LOSS=auto: one choice for the guard and the step
        if due:
            stock, ref = _guard_forwards(model, inner, cfg, [batches[k] for k in due], handles, split)
            _guard_copies(model, inner, cfg, due, batches, kinds, handles, split)
        losses = _forward(model, inner, cfg, batches, handles, g, split)
    if due:
        _compare(due, stock, ref or [losses[k].detach() for k in due], split)
        if split:
            _record_grouped([losses[k].detach() for k in due], stock, g)
            _XMB_VERIFIED.add(model)
        _VERIFIED.add(model)
        seen.update((s, kinds[k][1]) for k in due for s in {split, False})
    from .train_determinism import deterministic_backward
    with deterministic_backward():                          # E4B_TRAIN_DETERMINISTIC=1: strict mode for the backward only
        sum(w * loss for w, loss in zip(weights, losses)).backward()
    return [loss.detach() for loss in losses]
