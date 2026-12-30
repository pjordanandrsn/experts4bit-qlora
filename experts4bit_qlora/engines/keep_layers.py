# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Keep whole decoder layers instead of recomputing them, as many as each micro-batch's length leaves room for under a memory limit.

Gradient checkpointing runs every decoder layer twice. A short micro-batch does not need that: its activations would fit. This setting takes one
number, the peak the run may reach, and decides for each micro-batch, from its padded size alone, how many of the last layers are kept. The rest
are recomputed as before.

Switch it on with ``QLoRASetup(keep_layers_under_gb=...)`` or, for a model built by hand after ``enable_fast_train``, with
:func:`keep_layers_under`. ``disable_fast_train`` takes it out. Off, nothing changes.

**The number is priced, not measured.** It comes from :func:`~experts4bit_qlora.recipe.kept_layers`, the estimate's own formula: weights,
adapters, the optimizer's state, from the first step on, whether it exists yet or not, and the allocator's rounding. Every gradient is priced as
there too, but for a micro-batch that finds none (a step's first, after ``zero_grad(set_to_none=True)``): its own backward makes them, layer by
layer, and it is priced so. The same rows give the same numbers in every run. The card's peak is compared with the limit and a warning says by
how much it is over; the choice does not follow it.

**It is not the card's size.** The limit counts what PyTorch allocates. What its cache keeps and what CUDA takes for itself come on top and are not
priced, so give a number well below the card's size.

One micro-batch is priced at a time. A loop that runs a second forward before the first one's backward holds the kept layers of both.

**The kernel's compact adapter form** (``NF4_QLORA_COMPACT_DELTA=1``): a kept layer always uses it, since its price needs it. With bf16 expert
adapters the setting turns it on in the recomputed layers too. With fp32 ones it does not: there the kernel rounds the padded block to a few sizes,
which can be worth more on a slow processor, and the compact form does not. The adapters' dtype is read when the setting is applied; after a change of
dtype, apply it again. The form saves the processor work and gives the card more. With bf16 adapters and no kept layers a step read 0.4 to 1.3 %
faster with it (``bench/kml``). An older version read 1.3 % slower with it on a fast processor, and 3 to 5 % faster on two slower ones. Whether it
lowers the peak depends on the run. A value of the variable that you set before the setting is applied holds in the recomputed layers: ``0`` leaves
the form off there. The variable belongs to the process: a second model in it, without kept layers, uses the form as well. A ``1`` that you set while
a model with this setting is alive goes when that model does.

**What a kept layer holds** is less than autograd would hold on its own: :mod:`~experts4bit_qlora.engines.kept_tensors` makes the cheap ones again.
Loss and gradients are the bytes of the recomputed layer, with two exceptions. With ``E4B_DOWN_SKIP=1`` the recompute itself rounds the routing
weights' gradient another way, and a kept layer does not. With fp32 expert adapters, gradients can differ slightly from the default on some processors.

**Measured on one card, in one recipe.** Qwen3-30B-A3B on an RTX 5090, lane KBL's recipe with ``NF4_QLORA_COMPACT_DELTA=1`` for the whole run and a limit
of 24.0 GB: a step took 0.82 to 0.84 of the defaults' time, at a peak of 23.79 GB allocated and 25.26 GB reserved (``bench/kbl/RESULTS-kbl.md``). That
run had the form switched on by hand; the setting now does it. Other models, limits and cards were not measured."""
from __future__ import annotations

import functools
import warnings
import weakref
from dataclasses import replace

import torch

from . import kept_tensors

#: Model classes whose kept layer has a price. Another class is refused.
SUPPORTED = ("Qwen3MoeForCausalLM",)

#: grouped-nf4-gemm's switches back to adapter bodies that hold more than the price says, and the setting of each that does.
HOLDS_MORE = {"NF4_QLORA_LEAN_DELTA": "0", "NF4_QLORA_COMPACT_BUCKETS": "0", "NF4_QLORA_PAD_BUCKETS_LADDER": "1"}

#: The card's peak is read once in this many training forwards (it only ever grows, so a later look sees the same).
PEAK_EVERY = 16


def refused_environment():
    """Why no kept layer has a price under this environment, whatever the model; ``None`` when one can have."""
    import os

    from ..recipe import GNF4_PAD_BUCKETS_MIN_ROWS
    more = [f"{name}={value}" for name, value in HOLDS_MORE.items() if os.environ.get(name, "").strip() == value]
    if more:
        return f"{' and '.join(more)}: with it a kept layer's adapters hold more than the price says"
    if os.environ.get("NF4_QLORA_PAD_BUCKETS", "").strip().lower() not in ("", "auto", "1") or int(os.environ.get("NF4_QLORA_PAD_BUCKETS_MIN_ROWS") or 0) > GNF4_PAD_BUCKETS_MIN_ROWS:
        return "NF4_QLORA_PAD_BUCKETS=0, or a higher NF4_QLORA_PAD_BUCKETS_MIN_ROWS than the default, takes buckets away that the price counts on"
    return None


def _refusal(model, layers):
    """Why this model, as it stands, can't keep whole layers; ``None`` when it can."""
    import sys

    from ..lora import ExpertsLoRA
    from . import moe_keep

    if type(model).__name__ not in SUPPORTED:
        return f"{type(model).__name__} is not supported ({', '.join(SUPPORTED)})"
    if getattr(model.config, "_attn_implementation", None) != "sdpa":
        return f"attention runs as {getattr(model.config, '_attn_implementation', None)!r}; a kept layer is priced for 'sdpa'"
    if not (torch.backends.cuda.flash_sdp_enabled() and torch.backends.cuda.mem_efficient_sdp_enabled()):
        return "torch's flash or memory-efficient attention is switched off; the third kernel holds every attention probability"
    experts = [[m for m in layer.modules() if isinstance(m, ExpertsLoRA)] for layer in layers]
    if not all(experts):
        return "a decoder layer holds no expert stack"
    if any(not hasattr(m, "_e4b_train_ref") for ms in experts for m in ms):
        return "the experts are not on the fused training path: call enable_fast_train first"
    if any(getattr(m.base, "_apply_gate", None) is not None for ms in experts for m in ms):
        return "an expert stack has its own gate function"
    if any(moe_keep._experts_offloaded(layer) for layer in layers):
        return "the experts are not resident on the card: their backward needs the recompute to stage them again"
    if moe_keep.moe_keep_installed(model)["layers"]:
        return "E4B_MOE_KEEP_LAYERS (keep_moe_layers) keeps the MoE half of some layers already; use one of the two"
    if not all(layer.gradient_checkpointing for layer in layers):
        return "gradient checkpointing is off in at least one layer: there is no recompute to avoid"
    norms = [m for layer in layers for m in layer.modules() if type(m).__name__.endswith("RMSNorm")]
    rotary = getattr(sys.modules[type(layers[0].self_attn).__module__], "apply_rotary_pos_emb", None)
    unfused = [what for what, on in (("the norms (E4B_FUSED_RMSNORM)", all(getattr(m, "_e4b_rmsnorm_train", False) for m in norms)),
                                     ("the rotary embedding (E4B_FUSED_ROPE)", getattr(rotary, "_e4b_fused_rope", False))) if not on]
    if unfused:
        return f"{' and '.join(unfused)} must run fused, which needs Triton: unfused they hold more than the price says"
    if more := refused_environment():
        return more
    import nf4_qlora
    if not hasattr(nf4_qlora, "_compact_delta_enabled"):
        return f"the installed grouped-nf4-gemm has no compact adapter form ({kept_tensors.COMPACT}); upgrade it"
    return None


class KeptLayers:
    """The setting as installed on one model. ``report()`` says what it did."""

    def __init__(self, model, limit_bytes, choose, adapters=(), compact=True):
        self.stack, self.layers, self.adapters = model.model, list(model.model.layers), list(adapters)
        self.limit_bytes, self.choose = int(limit_bytes), functools.lru_cache(maxsize=None)(choose)
        self.on = [False] * len(self.layers)            # which layers the forward that is running keeps
        self.forwards = self.kept = self.warned_at = 0
        self.last = None                                # (positions, layers kept) of the last training forward
        self.kept_forward = None                        # kept_tensors.kept_layer_forward() from the first kept layer of a forward to its end
        self._own = [layer.__dict__.get("forward") for layer in self.layers]
        for i, layer in enumerate(self.layers):
            layer.forward = self._wrap(i, layer.forward)
        self._hooks = (self.stack.register_forward_pre_hook(self._before, with_kwargs=True),
                       self.stack.register_forward_hook(self._after, always_call=True))
        # the kernel's compact form in the recomputed layers too: taken back once, by remove() or when the model is gone
        self._compact = weakref.finalize(self, kept_tensors.compact_from_now() if compact else lambda: None)
        self._compact.atexit = False

    def _wrap(self, i, forward):
        @functools.wraps(forward)
        def run(*args, **kwargs):
            if not self.on[i]:
                return forward(*args, **kwargs)
            if self.kept_forward is None:                        # the kept layers are the last ones: switched on once, and off in _after
                self.kept_forward = kept_tensors.kept_layer_forward()
                self.kept_forward.__enter__()
            try:
                return forward(*args, **kwargs)
            except BaseException:                                # an interrupt from the keyboard does not get to the hook
                self._after()
                raise
        return run

    def _before(self, stack, args, kwargs):
        self._after()                                            # a forward that was interrupted between two layers did not get there
        ids = kwargs.get("input_ids", args[0] if args else None)
        ids = kwargs.get("inputs_embeds") if ids is None else ids
        # Only where a recompute would follow: training, with gradients, and every layer still checkpointed by its owner.
        if ids is None or not (stack.training and torch.is_grad_enabled() and all(x.gradient_checkpointing for x in self.layers)):
            return
        if torch.is_autocast_enabled(ids.device.type):
            raise RuntimeError("keep_layers_under: autocast is on, and the copies it casts make a kept layer hold more than its price. Run the model in "
                               "its own dtypes (HF Trainer: bf16=False, fp16=False), or call release_kept_layers")
        rows, width = ids.shape[:2]
        first = bool(self.adapters) and all(p.grad is None for p in self.adapters)     # a gradient that was only zeroed is still there
        n = self.choose(rows * width, width, first)              # a mask is always priced: packed position ids make one without attention_mask
        for i in range(len(self.layers) - n, len(self.layers)):
            self.on[i], self.layers[i].gradient_checkpointing = True, False
        self.forwards, self.kept, self.last = self.forwards + 1, self.kept + n, (rows * width, n)
        if self.forwards % PEAK_EVERY == 0:
            self.peak()

    def _after(self, *_):
        entered, self.kept_forward = self.kept_forward, None
        if entered is not None:
            entered.__exit__(None, None, None)
        for i, on in enumerate(self.on):
            if on:
                self.on[i], self.layers[i].gradient_checkpointing = False, True

    def peak(self):
        """The card's allocated peak so far, or ``None`` off a card. Warns when it is above the limit, once per new gigabyte tenth."""
        device = next(self.layers[-1].parameters()).device
        if device.type != "cuda":
            return None
        peak = torch.cuda.max_memory_allocated(device)
        if peak > max(self.limit_bytes, self.warned_at + 10 ** 8):
            self.warned_at = peak
            warnings.warn(f"[e4b.keep_layers] the peak is {peak / 1e9:.2f} GB, {(peak - self.limit_bytes) / 1e9:.2f} over the {self.limit_bytes / 1e9:g} GB "
                          "asked for. The choice of layers does not change; set a lower limit. An evaluation or a generation counts too.", RuntimeWarning, stacklevel=2)
        return peak

    def report(self) -> dict:
        """Layer passes kept and recomputed since the setting was switched on, the last forward's, and the peak."""
        return {"limit_bytes": self.limit_bytes, "forwards": self.forwards, "layer_passes": self.forwards * len(self.layers),
                "layer_passes_kept": self.kept, "last_positions_and_layers": self.last, "peak_bytes": self.peak()}

    def remove(self) -> None:
        self._after()
        self._compact()
        for hook in self._hooks:
            hook.remove()
        for layer, own in zip(self.layers, self._own):
            if own is None:
                layer.__dict__.pop("forward", None)
            else:
                layer.forward = own


def keep_layers_under(model, gb: float, setup, *, topology=None, optimizer: str = "adamw", output_kept: bool | None = None) -> KeptLayers:
    """Keep as many whole decoder layers of ``model`` as fit under ``gb`` (1e9 bytes) of allocated memory, chosen for each micro-batch. PyTorch's
    cache and CUDA's own memory come on top of ``gb``.

    ``setup`` is the :class:`~experts4bit_qlora.recipe.QLoRASetup` the model was built to, which prices what is always there, and ``optimizer`` a
    key of ``recipe.OPTIMIZERS``. ``output_kept`` replaces the setup's own: False says that the training loop does not hold the model's output
    during the backward, which leaves its logits out of the price; True prices this micro-batch's own, not those of an earlier output that a
    loop still holds. Raises for a model, a setup or an environment it can't price. A second call
    replaces the first."""
    from .. import recipe
    from ..arch.topology import describe_moe
    from ..lora import ExpertsLoRA, LoRALinear

    topology = describe_moe(model.config) if topology is None else topology
    setup = replace(setup, keep_layers_under_gb=gb, output_kept=setup.output_kept if output_kept is None else output_kept)
    release_kept_layers(model)
    why = recipe.setup_refusals(topology, setup) or [w for w in [_refusal(model, list(getattr(getattr(model, "model", None), "layers", [])))] if w]
    if why:
        raise ValueError("keep_layers_under: " + "; ".join(why))
    experts = next(m for m in model.modules() if isinstance(m, ExpertsLoRA)).base.gate_up_proj
    card = dict(compute_capability=torch.cuda.get_device_capability(experts.device)) if experts.is_cuda else {}
    foot = recipe.estimate_qlora_footprint(topology, setup, tokens_per_microbatch=1, optimizer=optimizer, **card)
    if foot.refusals:
        raise ValueError("keep_layers_under: " + "; ".join(foot.refusals))
    priced = sum(i.bytes for i in foot.items if i.name in ("expert LoRA adapters", "attention LoRA adapters"))
    adapters = [p for m in model.modules() if isinstance(m, (ExpertsLoRA, LoRALinear)) for n, p in m.named_parameters(recurse=False) if "lora" in n]
    there = sum(p.numel() * p.element_size() for p in adapters)
    if priced != there:
        raise ValueError(f"keep_layers_under: the setup does not describe this model: its adapters are {there:,} bytes, the setup prices {priced:,}")
    held, new = recipe.held_bytes(foot), next(i.bytes for i in foot.items if i.name == "adapter gradients")
    card = recipe._card(card.get("compute_capability"), None)
    # A new length is priced inside the training step. The prices take the largest expert stack, so stacks of one shape are looked at once.
    shapes = replace(topology, expert_stacks=tuple(dict.fromkeys(replace(s, layer=0) for s in topology.expert_stacks)))

    def choose(tokens, width, first=False):
        return recipe.kept_layers(shapes, setup, tokens, held, card=card, width=width, new_gradients=new if first else 0)[0]
    model._e4b_kept_layers = KeptLayers(model, gb * 1e9, choose, adapters, compact=setup.adapter_dtype == "bf16")
    return model._e4b_kept_layers


def release_kept_layers(model) -> int:
    """Undo :func:`keep_layers_under`. Returns the number of layers given back (0: it was not on)."""
    kept = model.__dict__.pop("_e4b_kept_layers", None)
    if kept is None:
        return 0
    kept.remove()
    return len(kept.layers)
