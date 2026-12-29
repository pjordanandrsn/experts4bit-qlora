"""The QLoRA training recipe as one typed setup, its memory cost before loading, and the call that builds it.

Three things that used to live apart, which is how an estimate and a run drift:

* :class:`QLoRASetup` names every mechanism choice the recipe makes -- storage scheme, adapters, where the
  frozen experts live, which expert kernel trains, how many MoE layers keep their activations. The same
  choices were env vars read at import (``train.py``), keyword arguments spread over five calls (the
  documented fast path), or both.
* :func:`estimate_qlora_footprint` prices that setup for a :class:`~experts4bit_qlora.arch.topology.MoETopology`
  without loading a weight. Each line is a :class:`FootprintItem` that says what it is and how it was obtained:
  ``derived`` (sized by constructing this package's own storage and adapter modules on ``meta`` -- the same
  classes the load builds, so the arithmetic cannot drift from them) or ``heuristic`` (a stated formula,
  never presented as a measurement). What it does not model is listed in :attr:`Footprint.unmodelled`.
* :func:`prepare_qlora_training` builds exactly that setup: the documented fast path
  (``docs/solutions/qlora-fused-moe-experts.md``) as one call that asserts every accelerated path engaged.

The training LOOP stays the caller's: ``train.py`` keeps its own, benchmark harnesses theirs.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import asdict, dataclass, field, replace

import torch

#: Bytes per logit live at a training step's loss (three fp32 logits-sized tensors), whole or chunked: one value, defined and
#: measured in :mod:`~experts4bit_qlora.engines.chunked_lm_loss`.
from .engines.chunked_lm_loss import LOGITS_LOSS_BYTES  # noqa: E402
#: storage width per scheme, mirroring ``_vendor.experts._SCHEME_BITS`` without importing a private table
_ADAPTER_BYTES = {"bf16": 2, "fp32": 4}
_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
EXPERT_RESIDENCIES = ("device", "host")
EXPERT_KERNELS = ("grouped_nf4", "reference")


@dataclass(frozen=True)
class QLoRASetup:
    """Every mechanism choice the recipe makes. Defaults are the documented fast path on one GPU."""

    quant_type: str = "nf4"
    blocksize: int = 64
    r: int = 8
    alpha: int = 16
    #: dtype of every LoRA adapter, expert and attention ("bf16" is ``train.py``'s; TC1 trains "fp32")
    adapter_dtype: str = "bf16"
    #: dtype of the attention adapters when it differs from ``adapter_dtype``; None (the default) means ``adapter_dtype``.
    #: TC1's "native" arm is ``adapter_dtype="bf16", attention_adapter_dtype="fp32"``: bf16 expert adapters, fp32 attention.
    attention_adapter_dtype: str | None = None
    train_experts: bool = True
    train_attention: bool = True
    #: frozen attention q/k/v/o stored in bitsandbytes NF4 (``TRAIN_ATTN_4BIT``)
    attn_4bit: bool = False
    #: "device": every frozen expert stack resident on the GPU. "host": stacks live in (pinned) host RAM and
    #: stream to the GPU one layer at a time (``OFFLOAD_EXPERTS``; :mod:`~experts4bit_qlora.engines.offload`).
    expert_residency: str = "device"
    pin: bool = True
    #: "grouped_nf4": grouped-nf4-gemm's fused grouped kernel (:func:`~experts4bit_qlora.enable_fast_train`).
    #: "reference": the per-expert bitsandbytes loop -- what ``python -m experts4bit_qlora.train`` runs.
    expert_kernel: str = "grouped_nf4"
    #: route the backward through the single-launch dgrad kernel (``enable_fast_train(dgrad=True)``)
    dgrad: bool = True
    #: MoE layers (counted from the last) whose activations are kept instead of recomputed in backward
    #: (:func:`~experts4bit_qlora.engines.moe_keep.keep_moe_activations`); 0 recomputes every layer
    keep_moe_layers: int = 0
    #: keep whole decoder layers instead of recomputing them, for each micro-batch as many as its length leaves room for under this peak in GB
    #: (:mod:`~experts4bit_qlora.engines.keep_layers`, Qwen3-MoE); None recomputes every layer. It counts what PyTorch allocates: PyTorch's cache and
    #: CUDA's own memory come on top, so give a number well below the card's size. With bf16 expert adapters it also turns on the kernel's
    #: compact adapter form for the whole process (``NF4_QLORA_COMPACT_DELTA``); set that variable to 0 first to leave it off in the recomputed layers
    keep_layers_under_gb: float | None = None
    #: whether the training loop still holds the model's output during the backward (``out = model(...); out.loss.backward()``, as ``train.py`` does).
    #: False, for a loop that takes only the loss from it (HF Trainer), leaves the output's logits out of the estimate and of ``keep_layers_under_gb``.
    #: Priced are one output's logits. ``out`` of the micro-batch before lives until the next forward has returned: delete it, or it comes on top
    output_kept: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class FootprintItem:
    name: str
    #: "device" or "host" (memory held), or "link" (bytes moved host to device per micro-batch)
    where: str
    bytes: int
    #: "derived" (constructed from this package's own modules / exact arithmetic) or "heuristic" (a stated formula)
    basis: str
    detail: str = ""


@dataclass(frozen=True)
class Footprint:
    """An itemized memory estimate. Totals are sums of items; nothing outside :attr:`items` is counted."""

    items: tuple
    #: what this estimate leaves out, in words (each one a reason the real peak can be higher)
    unmodelled: tuple = ()
    #: setup choices this topology cannot take, in words; empty when the setup is valid for it
    refusals: tuple = ()

    def total(self, where: str, basis: str | None = None) -> int:
        return sum(i.bytes for i in self.items if i.where == where and (basis is None or i.basis == basis))

    @property
    def device_bytes(self) -> int:
        return self.total("device")

    @property
    def host_bytes(self) -> int:
        return self.total("host")

    def to_dict(self) -> dict:
        return {"items": [asdict(i) for i in self.items], "unmodelled": list(self.unmodelled),
                "refusals": list(self.refusals), "device_bytes": self.device_bytes, "host_bytes": self.host_bytes}


def setup_refusals(topology, setup: QLoRASetup) -> tuple:
    """Why ``setup`` cannot run on ``topology``, in words; ``()`` when it can. Decided from structure only."""
    out = []
    if topology.loader_refusal:
        out.append(f"the loader refuses this model: {topology.loader_refusal}")
        return tuple(out)
    if not topology.expert_stacks:
        out.append("no fused expert stack at the loader's expert path: nothing for this recipe to quantize")
    if setup.expert_residency not in EXPERT_RESIDENCIES:
        out.append(f"expert_residency must be one of {EXPERT_RESIDENCIES}, got {setup.expert_residency!r}")
    if setup.expert_kernel not in EXPERT_KERNELS:
        out.append(f"expert_kernel must be one of {EXPERT_KERNELS}, got {setup.expert_kernel!r}")
    if setup.adapter_dtype not in _ADAPTER_BYTES:
        out.append(f"adapter_dtype must be one of {tuple(_ADAPTER_BYTES)}, got {setup.adapter_dtype!r}")
    if setup.attention_adapter_dtype is not None and setup.attention_adapter_dtype not in _ADAPTER_BYTES:
        out.append(f"attention_adapter_dtype must be None or one of {tuple(_ADAPTER_BYTES)}, "
                   f"got {setup.attention_adapter_dtype!r}")
    if setup.train_experts and topology.expert_bias_tensors:
        out.append(f"train_experts: the expert stacks carry {list(topology.expert_bias_tensors)}; the loader "
                   "builds them bare (ExpertsLoRA applies such biases only on its unfused reference loop, "
                   "behind E4B_GPTOSS_EXPERT_LORA=1, which this recipe does not plan)")
    if setup.expert_kernel == "grouped_nf4" and setup.quant_type != "nf4":
        out.append(f"expert_kernel='grouped_nf4' reads NF4 stacks only; quant_type is {setup.quant_type!r}")
    if setup.expert_kernel == "grouped_nf4" and not setup.train_experts and topology.expert_bias_tensors:
        out.append("grouped_nf4 adapter-free training requires bias-free expert projections")
    if setup.train_attention or setup.attn_4bit:
        what = [n for n, on in (("train_attention", setup.train_attention), ("attn_4bit", setup.attn_4bit)) if on]
        if topology.attention is None:
            out.append(f"{'/'.join(what)}: this model's attention could not be described "
                       f"({topology.provenance.get('attention', 'detector refused it')}); add_attention_lora would refuse it too")
        elif topology.attention.count == 0:
            out.append(f"{'/'.join(what)}: no attention projection the adapter can wrap (q_proj/k_proj/o_proj as "
                       "linears); the setup would train or store nothing there")
    if setup.attn_4bit and topology.attention is not None and topology.attention.any_bias:
        out.append("attn_4bit: an attention projection carries a bias; the NF4 attention store is weight-only")
    if setup.keep_moe_layers and setup.expert_kernel != "grouped_nf4":
        out.append("keep_moe_layers applies through the fused training path only (enable_fast_train)")
    if setup.keep_layers_under_gb is not None:
        out += [f"keep_layers_under_gb: {why}" for why in _keep_layers_refusals(topology, setup)]
    if not (setup.train_experts or setup.train_attention):
        out.append("nothing trains: train_experts and train_attention are both off")
    return tuple(out)


def _keep_layers_refusals(topology, setup) -> list:
    gb, attn = setup.keep_layers_under_gb, topology.attention
    checks = ((isinstance(gb, bool) or not isinstance(gb, (int, float)) or not 0 < gb < math.inf, f"it must be a peak in GB, got {gb!r}"),
              (topology.model_type != "qwen3_moe", f"a kept layer of {topology.model_type!r} has no price; only 'qwen3_moe' does"),
              (setup.expert_kernel != "grouped_nf4" or not setup.train_experts, "it needs trained expert adapters on the grouped_nf4 kernel"),
              (setup.expert_residency != "device", "the experts must be on the device: their backward needs the recompute to stage them again"),
              (bool(setup.keep_moe_layers), "keep_moe_layers keeps the MoE half of the same layers; use one of the two"),
              (len(topology.expert_stacks) != topology.n_layers or attn is None or attn.count != 4 * topology.n_layers,
               "every layer must hold an expert stack and q, k, v and o projections"))
    return [why for wrong, why in checks if wrong]


def _module_bytes(mod) -> int:
    return sum(t.numel() * t.element_size() for t in list(mod.parameters()) + list(mod.buffers()) if t is not None)


def _stack_modules(stack, setup):
    """The base and adapter modules the loader builds for one stack, on meta (shapes only, no allocation)."""
    from . import Experts4bit, ExpertsNbit
    from .lora import ExpertsLoRA

    cls = Experts4bit if setup.quant_type in ("nf4", "fp4") else ExpertsNbit
    base = cls(stack.n_experts, stack.hidden, stack.intermediate, has_gate=stack.first_name == "gate_up_proj",
               quant_type=setup.quant_type, blocksize=setup.blocksize, device="meta")
    with torch.device("meta"):                     # ExpertsLoRA allocates on the default device: a price must not draw real weights
        lora = ExpertsLoRA(base, r=setup.r, alpha=setup.alpha, dtype=_DTYPES.get(setup.adapter_dtype, torch.bfloat16))
    return base, lora


def _first_out(stack) -> int:
    """Per-expert output width of the first projection (2I gated, I not), whatever the stack's orientation."""
    n = 1
    for d in stack.first_shape:
        n *= d
    return n // (stack.n_experts * stack.hidden)


# --- grouped_nf4 training: the MoE layer backward's working set (experts4bit-qlora#1526) ---------------------------------
# With grouped-nf4-gemm the training peak sits in one MoE layer's backward: the kernel's padded LoRA delta, its fused
# workspaces and that layer's recomputed tensors are live together on top of the saved layer inputs. The routing that sizes
# the padded delta is data-dependent, so it is priced as a BOUND in shape. grouped-nf4-gemm's rules are mirrored here from
# kernel/nf4_qlora.py; tests/test_grouped_nf4_backward_estimate.py pins them against the installed package.

#: ``_PAD_BYTES_LIMIT``: the ``auto`` route takes the per-expert loop (nothing padded) when the padded block,
#: ``G x widest x (K + N)`` at the activations' itemsize, would exceed this
GNF4_PAD_BYTES_LIMIT = 2 * 2 ** 30
#: ``_PAD_BUCKETS_AUTO_MIN_ROWS``: a call with at least this many routed rows (T x top_k) pads by buckets (0.42.0+)
GNF4_PAD_BUCKETS_MIN_ROWS = 16384
#: ``_PAD_BUCKET_RATIO``: within a bucket the widest group has at most this many times the narrowest's rows, so the
#: buckets hold at most this many times the routed rows
GNF4_PAD_BUCKET_RATIO = 2
#: ``T x top_k x first_out`` bf16 buffers live at the grouped kernel's backward peak (fused_experts_train_forward,
#: fused_grouped_lora, gemm_4bit_grouped, _scaled and nf4_qlora's forward; OLMoE on an RTX A2000)
GNF4_FUSED_WORKSPACES = 5

# --- the frozen projections' training GEMM route (GNF4_TRAIN_GEMM; priced only when the caller names the card) ------------
# grouped-nf4-gemm's FusedGroupedNf4 (kernel/nf4_qlora.py 237-251 and 340-351 at b4c44dbf) picks a route per call from the device
# and the call's present groups: kernel/nf4_route.py's ``route_for`` (56-116 at 30adb1bf, a pure function of the device's facts),
# which the card-aware estimate calls when the kernel package is installed and mirrors below when it is not.
#: ``ROUTES``: the values ``GNF4_TRAIN_GEMM`` takes (``auto`` by default)
GNF4_TRAIN_ROUTES = ("auto", "fused", "grouped_mm", "dense", "decoded")
#: ``GROUPED_MM_CAPABILITY``: the one compute capability ``torch._grouped_mm`` has a kernel for, where ``auto`` takes that route
GNF4_GROUPED_MM_CAPABILITY = (9, 0)
#: ``DENSE_AUTO_MAX_GROUPS``: off sm_90, ``auto`` takes the dense route for a call with 1 to this many present groups
GNF4_DENSE_AUTO_MAX_GROUPS = 16
#: ``MIN_CAPABILITY``: the fused NF4 kernels' documented floor; ``route_for`` answers no route below it
GNF4_MIN_CAPABILITY = (8, 0)
#: ``DECODED_MAX_BYTES_DEFAULT``: ``GNF4_DECODED_MAX_BYTES``'s default, the opt-in decoded route's decode transient per chunk
GNF4_DECODED_MAX_BYTES_DEFAULT = 256 * 2 ** 20
#: ``DECODED_FROM_ROWS``: what ``GNF4_DECODED_FROM_ROWS=on`` asks for, the mean rows per present group from which a call decodes its weights once
GNF4_DECODED_FROM_ROWS_ON = 128
#: torch._grouped_mm ships from torch 2.8 (aten/src/ATen/native/native_functions.yaml: line 7117 at v2.8.0, absent at v2.7.0)
TORCH_GROUPED_MM_SINCE = (2, 8)
#: The bf16 output of ``torch._grouped_mm`` keeps its last dimension padded to 16 bytes (aten/src/ATen/native/cuda/Blas.cpp
#: v2.8.0 1515-1525, ``create_grouped_gemm_output_tensor``)
TORCH_GROUPED_MM_OUT_ALIGN = 8


def grouped_nf4_bucketed(*, top_k: int, tokens: int) -> bool:
    """Whether grouped-nf4-gemm pads one MoE layer pass of ``tokens`` by buckets (``NF4_QLORA_PAD_BUCKETS=auto``, the
    default): at least ``GNF4_PAD_BUCKETS_MIN_ROWS`` routed rows. Below it every padded call takes the single block."""
    return tokens * top_k >= GNF4_PAD_BUCKETS_MIN_ROWS


def kept_moe_layer_bytes(*, hidden: int, first_out: int, intermediate: int, n_experts: int, top_k: int, tokens: int,
                         r: int, adapter_dtype: str) -> int:
    """What one layer whose MoE activations are kept (``keep_moe_layers``) holds from its forward to its backward, with
    ``NF4_QLORA_COMPACT_DELTA=1``. Tensor by tensor from lane TPEAK's list for ``keep8`` (bench/tpeak/RESULTS-tpeak.md), for the
    ``tokens x top_k`` routed rows:

    * bf16, per routed row: the gathered input (``hidden``), both projections' outputs (``first_out`` and ``hidden``), and the
      activation's own (``first_out``: for a gated expert the activated half and its product with the other half);
    * two of the layer's hidden states (``tokens x hidden``, bf16) and its router's fp32 probabilities (``tokens x n_experts``);
    * 40 B of indices and routing weights per routed row;
    * ``A x`` of both adapters over the padded rows, at the bound for the single block without its fp32 ladder, which the
      compact form does not take."""
    rows = tokens * top_k
    padded, _ = grouped_nf4_padded_rows_bound(n_experts=n_experts, top_k=top_k, tokens=tokens, hidden=hidden, first_out=first_out,
                                              intermediate=intermediate, adapter_dtype="bf16")
    return (rows * (2 * (2 * hidden + 2 * first_out) + 40) + tokens * (2 * hidden * 2 + n_experts * 4)
            + 2 * padded * r * _ADAPTER_BYTES[adapter_dtype])


def _compact_grad_released():
    """A kernel capability, plus the one release predating its marker."""
    from importlib import metadata
    from pathlib import Path

    try:
        import nf4_qlora as kernel
    except ImportError:
        return False
    if hasattr(kernel, "COMPACT_BUCKETS_RELEASES_OUTPUT_GRAD"):
        return kernel.COMPACT_BUCKETS_RELEASES_OUTPUT_GRAD is True
    # Version 0.52.0 shipped the lifetime change without the marker. Do not
    # take an unrelated installed wheel's version for a module on PYTHONPATH.
    source = getattr(kernel, "__file__", None)
    if not source:
        return False
    src = Path(source).resolve()
    try:
        dist = metadata.distribution("grouped-nf4-gemm")
        if Path(dist.locate_file("nf4_qlora.py")).resolve() == src:
            return dist.version == "0.52.0"
    except metadata.PackageNotFoundError:
        pass
    if src.parent.name == "kernel":
        try:
            import tomllib
            with (src.parent.parent / "pyproject.toml").open("rb") as f:
                project = tomllib.load(f)["project"]
            return project["name"] == "grouped-nf4-gemm" and project["version"] == "0.52.0"
        except (ImportError, OSError, KeyError, ValueError, TypeError):
            pass
    return False


def grouped_nf4_padded_width(*, hidden: int, first_out: int, intermediate: int, bucketed: bool) -> tuple:
    """``(columns, how)``: the padded LoRA-delta columns live together at the widest moment of one MoE layer's gate_up and
    down calls, recompute and backward, so that the bytes are ``P x columns x`` the adapters' itemsize at ``P`` padded rows.
    Read from kernel/nf4_qlora.py at grouped-nf4-gemm 0.51.0 with every ``NF4_QLORA_*`` switch at its default
    (gate_up: K = H, N = first_out; down: K = I, N = H):

    * the single block (``_lora_delta_padded`` and its fp32 ladder, an autograd body): each call's first ``bmm`` saves its
      zero-filled block ``[P, K]``, so gate_up's ``[P, H]`` is still held while the down call builds its ``[P, I]`` block
      and its ``[P, H]`` output, and the backward adds the down block's gradient ``[P, I]`` beside both blocks:
      ``H + max(first_out, H + I, 2 I)``. Lane TPEAK (#2213) read ``P x (H + I + H)`` live at its fp32 arm's peak and at
      its chunked-loss bf16 arm's, Qwen3-30B-A3B's widths.
    * the bucketed node (``_CompactBucketedDelta``, ``NF4_QLORA_COMPACT_BUCKETS`` on by default) holds nothing padded
      between the calls; its backward rebuilds a call's block ``[P, K]`` and its gradient ``[P, K]`` while the padded
      output gradient ``[P, N]`` is still pinned by a bucket view: ``max(first_out + 2 H, H + 2 I)``. TPEAK's 32 x 128 arm
      on this kernel read ``P x (H + 2 I)`` live at a down call's backward. grouped-nf4-gemm#594, after 0.51.0, frees
      that gradient first. When the installed kernel has that lifetime and the compact path
      is active, compare each call's forward (K + N) with its backward (2 K).

    tests/test_grouped_nf4_backward_estimate.py measures both against the installed package's live storages."""
    hid, fo, inter = int(hidden), int(first_out), int(intermediate)
    if bucketed:
        if (_compact_grad_released() and os.getenv("NF4_QLORA_COMPACT_BUCKETS", "").strip() != "0"
                and os.getenv("NF4_QLORA_PAD_BUCKETS_LADDER", "").strip() != "1"):
            return max(hid + fo, inter + hid, 2 * hid, 2 * inter), "compact bucket forward or rebuilt input and gradient"
        return max(fo + 2 * hid, hid + 2 * inter), "the bucketed node's backward: a block, its gradient and the output gradient"
    return hid + max(fo, hid + inter, 2 * inter), "the single block: gate_up's block held through the down call and its backward"


def _ladder_up(n: int) -> int:
    """grouped-nf4-gemm's ``_ladder_up``: the smallest rung >= ``n``, every integer up to 4 and then four rungs per
    octave (``{4, 5, 6, 7} x 2**k``), so a rung is under 1.25 x ``n``."""
    n = int(n)
    if n <= 4:
        return max(n, 0)
    step = 1 << (n.bit_length() - 3)
    return -(-n // step) * step


def grouped_nf4_padded_rows_bound(*, n_experts: int, top_k: int, tokens: int, hidden: int, first_out: int,
                                  intermediate: int, adapter_dtype: str) -> tuple:
    """``(rows, how)``: an upper bound on grouped-nf4-gemm's padded LoRA delta rows in one MoE layer pass of ``tokens``.

    The single padded block is ``G x widest`` rows: ``G`` routed-to experts, at most ``min(E, T x top_k)``, each padded to
    the hottest one's rows, at most ``T`` (an expert sees a token once). Then:

    * the ``auto`` route pads only while ``G x widest x (K + N) x 2`` stays under ``GNF4_PAD_BYTES_LIMIT``; the smaller
      ``K + N`` of the two projections (gate_up: H + first_out; down: I + H) gives the widest cap any padded call has;
    * fp32 adapters take the single-block ladder (grouped-nf4-gemm 0.44.0+): ``G`` and ``widest`` each rounded up to a
      rung, at most 1.5625 x the single block;
    * a call with at least ``GNF4_PAD_BUCKETS_MIN_ROWS`` routed rows pads by buckets instead, at most
      ``GNF4_PAD_BUCKET_RATIO x T x top_k`` rows.
    """
    routed = tokens * top_k
    if grouped_nf4_bucketed(top_k=top_k, tokens=tokens):
        return (GNF4_PAD_BUCKET_RATIO * routed,
                f"bucketed (T x top_k = {routed} >= {GNF4_PAD_BUCKETS_MIN_ROWS}): at most {GNF4_PAD_BUCKET_RATIO} x T x top_k")
    g, w = min(n_experts, routed), tokens
    cap = GNF4_PAD_BYTES_LIMIT // (min(hidden + first_out, intermediate + hidden) * 2)
    single = min(g * w, cap)
    how = f"single block: min(E, T x top_k) x T = {g} x {w}" + (f", capped at {cap} by the pad route" if cap < g * w else "")
    if adapter_dtype == "fp32":
        rows = min(_ladder_up(g) * _ladder_up(w), -(-single * 25 // 16))
        return rows, how + f", on the fp32 single-block ladder: {rows}"
    return single, how


def grouped_nf4_routed_cast_bytes(*, top_k: int, tokens: int, hidden: int, intermediate: int, adapter_dtype: str) -> int:
    """Bytes of the adapters'-dtype copies of one MoE layer's routed activations that the single block holds: each call's
    ``x.index_copy_(0, flat, a_cat.to(A.dtype))`` and ``index_copy_``'s backward keeps its source, so with fp32 adapters
    the fp32 copies of gate_up's ``[T x top_k, H]`` and down's ``[T x top_k, I]`` bf16 inputs stay live from the call to
    its backward. bf16 adapters take the activations themselves (``.to`` returns its input), and the bucketed node casts
    inside its own forward and backward and keeps nothing, so both are 0."""
    if adapter_dtype == "bf16" or grouped_nf4_bucketed(top_k=top_k, tokens=tokens):
        return 0
    return tokens * top_k * (int(hidden) + int(intermediate)) * _ADAPTER_BYTES[adapter_dtype]


def _grouped_nf4_backward(topology, setup, tokens: int, layer: int) -> tuple:
    """``(bytes, how)`` of the grouped kernel's MoE-backward branch above the saved layer inputs: the padded LoRA delta
    (bound, at :func:`grouped_nf4_padded_width`'s columns), the routed activations' adapter-dtype copies
    (:func:`grouped_nf4_routed_cast_bytes`), the fused workspaces and one layer's recompute set, for the stack that makes it
    largest. ``(0, None)`` when the setup does not train experts through the grouped kernel."""
    k = topology.top_k or 0
    if setup.expert_kernel != "grouped_nf4" or not setup.train_experts or not k or not topology.expert_stacks:
        return 0, None
    ab = _ADAPTER_BYTES[setup.adapter_dtype]
    bucketed = grouped_nf4_bucketed(top_k=k, tokens=tokens)
    best = None
    for st in topology.expert_stacks:
        first_out = _first_out(st)
        rows, how = grouped_nf4_padded_rows_bound(n_experts=st.n_experts, top_k=k, tokens=tokens, hidden=st.hidden,
                                                  first_out=first_out, intermediate=st.intermediate,
                                                  adapter_dtype=setup.adapter_dtype)
        width, width_how = grouped_nf4_padded_width(hidden=st.hidden, first_out=first_out, intermediate=st.intermediate,
                                                    bucketed=bucketed)
        padded = rows * width * ab
        cast = grouped_nf4_routed_cast_bytes(top_k=k, tokens=tokens, hidden=st.hidden, intermediate=st.intermediate,
                                             adapter_dtype=setup.adapter_dtype)
        ws = GNF4_FUSED_WORKSPACES * tokens * k * first_out * 2
        if best is None or padded + cast + ws > sum(best[:3]):
            best = (padded, cast, ws, rows, how, width, width_how, st, first_out)
    padded, cast, ws, rows, how, width, width_how, st, first_out = best
    cast_how = (f" + the routed activations' {setup.adapter_dtype} copies {cast / 1e9:.2f} GB (T x top_k x (H + I = "
                f"{st.hidden} + {st.intermediate}) x {ab} B)") if cast else ""
    return padded + cast + ws + layer, (
        f"the grouped_nf4 MoE backward = padded LoRA delta {padded / 1e9:.2f} GB ({rows} rows x {width} columns x {ab} B; "
        f"{how}; {width_how}, H = {st.hidden}, first_out = {first_out}, I = {st.intermediate})" + cast_how
        + f" + fused workspaces {ws / 1e9:.2f} GB ({GNF4_FUSED_WORKSPACES} x T x top_k x first_out bf16) + "
        f"one layer's recompute {layer / 1e9:.2f} GB")


def _torch_release(version) -> tuple:
    """``(major, minor)`` of a torch version string (``"2.8.0+cu128"`` -> ``(2, 8)``)."""
    m = re.match(r"\s*(\d+)\.(\d+)", str(version))
    if not m:
        raise ValueError(f"torch_version must start with MAJOR.MINOR, got {version!r}")
    return int(m.group(1)), int(m.group(2))


def _route_for_mirror(capability, *, has_grouped_mm: bool, requested: str = "auto", n_groups=None, vendor: str = "nvidia"):
    """grouped-nf4-gemm's ``nf4_route.route_for`` for an NVIDIA card, mirrored for when the kernel package is not installed:
    ``(route, reason)``, ``route`` ``None`` where no route of the package trains. tests/test_estimate_train_route.py pins it
    to the installed function over a table of cards, torch releases, requests and group counts."""
    requested = str(requested).strip().lower()
    if requested not in GNF4_TRAIN_ROUTES:
        raise ValueError(f"requested must be one of {GNF4_TRAIN_ROUTES}, got {requested!r}")
    if vendor != "nvidia":
        raise ValueError(f"the mirror answers for NVIDIA cards only, got vendor {vendor!r}")
    cap = (int(capability[0]), int(capability[1]))
    if cap < GNF4_MIN_CAPABILITY:
        return None, f"compute capability {cap[0]}.{cap[1]} is below the documented floor 8.0 of the fused NF4 kernels"
    if requested in ("fused", "dense", "decoded"):
        return requested, f"GNF4_TRAIN_GEMM={requested}"
    grouped_ok = has_grouped_mm and cap == GNF4_GROUPED_MM_CAPABILITY
    if requested == "grouped_mm":
        if not has_grouped_mm:
            return None, "GNF4_TRAIN_GEMM=grouped_mm needs torch._grouped_mm (torch >= 2.8); this torch has none"
        if not grouped_ok:
            return None, f"GNF4_TRAIN_GEMM=grouped_mm: torch._grouped_mm runs on compute capability 9.0 only; this is {cap[0]}.{cap[1]}"
        return "grouped_mm", "GNF4_TRAIN_GEMM=grouped_mm"
    if grouped_ok:
        return "grouped_mm", "auto: compute capability 9.0 with torch._grouped_mm"
    why = f"auto: compute capability {cap[0]}.{cap[1]} is not 9.0" if has_grouped_mm else "auto: this torch has no torch._grouped_mm"
    if n_groups is not None and 0 < int(n_groups) <= GNF4_DENSE_AUTO_MAX_GROUPS:
        return "dense", f"{why}; {int(n_groups)} present groups <= {GNF4_DENSE_AUTO_MAX_GROUPS} take the dense route"
    return "fused", f"{why}; {n_groups} present groups stay fused"


def _gnf4_route_for():
    """``(route_for, whose)``: the installed grouped-nf4-gemm's own ``nf4_route.route_for`` (it answers from the card's facts,
    without a device; asked for an NVIDIA card where it takes ``vendor``, which it does from 0.46.0), else
    :func:`_route_for_mirror`."""
    try:
        from nf4_route import route_for
    except ImportError:
        return _route_for_mirror, "the mirror of grouped-nf4-gemm's nf4_route.route_for (the package is not installed)"
    import inspect

    if "vendor" in inspect.signature(route_for).parameters:
        return (lambda cap, **kw: route_for(cap, vendor="nvidia", **kw)), "grouped-nf4-gemm's nf4_route.route_for"
    return route_for, "grouped-nf4-gemm's nf4_route.route_for"


def _decoded_from_rows_mirror() -> int:
    """grouped-nf4-gemm's ``nf4_route.decoded_from_rows``, mirrored for when the package is not installed: ``GNF4_DECODED_FROM_ROWS`` as
    ``off`` (0, the default), ``on`` (:data:`GNF4_DECODED_FROM_ROWS_ON`) or a whole number from 2; anything else raises."""
    v = os.environ.get("GNF4_DECODED_FROM_ROWS", "").strip().lower() or "off"
    if v in ("off", "0"):
        return 0
    if v == "on":
        return GNF4_DECODED_FROM_ROWS_ON
    if not (v.isascii() and v.isdigit() and int(v) > 1):
        raise ValueError(f"GNF4_DECODED_FROM_ROWS={v!r}: expected off | on | a whole number of rows from 2")
    return int(v)


def _decoded_from_rows() -> int:
    """The mean rows per present group from which the run's kernels decode a call's weights once, or 0 for never. An installed
    grouped-nf4-gemm without the switch ignores the variable, so this does too."""
    try:
        import nf4_route
    except ImportError:
        return _decoded_from_rows_mirror()
    return getattr(nf4_route, "decoded_from_rows", int)()


def grouped_nf4_train_routes(compute_capability, *, torch_version, n_experts: int, top_k: int, routed_rows: int,
                             requested=None) -> tuple:
    """``(routes, how, refusal)``: every training-GEMM route grouped-nf4-gemm takes for one MoE layer's calls on a card of
    ``compute_capability`` under torch ``torch_version``, each mapped to ``(present groups, reason)`` for the largest group count
    that takes it; ``refusal`` is ``None``, or why the run refuses (no route trains there, or a switch has a value it does not take).

    The route is decided per call (``FusedGroupedNf4.forward``, kernel/nf4_qlora.py 247-248), and ``auto`` reads the call's
    present groups off sm_90, so every count a call can have is asked: at least ``min(top_k, E)`` (a token's ``top_k`` experts
    are distinct) and at most ``min(E, T x top_k)``. ``requested`` defaults to ``GNF4_TRAIN_GEMM`` in this process, read when
    the estimate is made, as ``E4B_CHUNKED_LM_LOSS`` is. ``torch._grouped_mm`` exists from torch 2.8.

    ``GNF4_DECODED_FROM_ROWS`` sends a call that ``auto`` left to the fused kernels through the decoded route when it has at least that many
    rows per present group (``nf4_route.route_by_rows``). ``routed_rows`` are the call's own, so the fewer experts it reaches, the sooner."""
    requested = os.environ.get("GNF4_TRAIN_GEMM", "auto") if requested is None else requested
    has_grouped_mm = _torch_release(torch_version) >= TORCH_GROUPED_MM_SINCE
    ask, whose = _gnf4_route_for()
    cap = (int(compute_capability[0]), int(compute_capability[1]))
    lo, hi = max(1, min(int(top_k), int(n_experts))), max(1, min(int(n_experts), int(routed_rows)))
    try:
        least = _decoded_from_rows()                       # the kernels read it whatever the route, so a value they refuse is a refusal here
    except ValueError as e:
        return {}, f"{whose}: {e}", str(e)
    least = least if str(requested).strip().lower() == "auto" else 0
    routes = {}
    try:
        for n in range(lo, hi + 1):
            route, why = ask(cap, has_grouped_mm=has_grouped_mm, requested=requested, n_groups=n)
            if route is None:
                return {}, f"{whose}: {why}", why
            if least and route == "fused" and int(routed_rows) >= least * n:
                route, why = "decoded", f"GNF4_DECODED_FROM_ROWS: {routed_rows} rows for {n} present groups are at least {least} each"
            routes[route] = (n, why)
    except ValueError as e:
        return {}, f"{whose}: {e}", f"GNF4_TRAIN_GEMM={requested!r}: {e}"
    return routes, (f"{whose} on compute capability {cap[0]}.{cap[1]}, torch {torch_version}, GNF4_TRAIN_GEMM={requested}, "
                    + (f"GNF4_DECODED_FROM_ROWS={least}, " if least else "") + f"{lo} to {hi} present groups"), None


def _decoded_max_bytes():
    """grouped-nf4-gemm's ``decoded_max_bytes``: ``GNF4_DECODED_MAX_BYTES``, a positive integer, else the 256 MiB default."""
    v = os.environ.get("GNF4_DECODED_MAX_BYTES", "").strip()
    if not v:
        return GNF4_DECODED_MAX_BYTES_DEFAULT
    try:
        n = int(v)
    except ValueError:
        n = 0
    if n <= 0:
        raise ValueError(f"GNF4_DECODED_MAX_BYTES must be a positive integer number of bytes, got {v!r}")
    return n


def grouped_nf4_route_weight_bytes(route: str, *, n_groups: int, out_features: int, in_features: int) -> int:
    """Bytes of one projection's bf16 weights a route decodes and holds during one GEMM call (forward or dgrad) of
    ``n_groups`` present groups, read from kernel/nf4_route.py at 30adb1bf:

    * ``fused``: 0. The fused kernels decode NF4 inside their mainloop and allocate only their output
      (kernel/nf4_grouped.py 1944 and 2348 at b4c44dbf).
    * ``grouped_mm``: the whole present stack, ``dequant_groups``' ``[G, N, K]`` (211; ``grouped_mm_forward`` 248-257,
      ``grouped_mm_dgrad`` 260-269), live until ``torch._grouped_mm`` returns.
    * ``dense``: two experts, ``[N, K]`` each (286-331): ``W = dequant_groups(...)[0]`` allocates the next expert while the
      previous one is still bound to ``W``.
    * ``decoded``: one chunk of ``max(1, GNF4_DECODED_MAX_BYTES // (N x K x 2))`` groups (``_decoded`` 469-492 frees each
      chunk with ``del W`` before the next)."""
    one = int(out_features) * int(in_features) * 2
    g = max(int(n_groups), 0)
    if route == "grouped_mm":
        return g * one
    if route == "dense":
        return min(2, g) * one
    if route == "decoded":
        return min(g, max(1, _decoded_max_bytes() // one)) * one
    if route == "fused":
        return 0
    raise ValueError(f"route must be one of {GNF4_TRAIN_ROUTES[1:]}, got {route!r}")


def _pad_to(n: int, align: int) -> int:
    return -(-int(n) // align) * align


def _grouped_nf4_route_moments(topology, setup, tokens: int, layer: int, routes: dict) -> tuple:
    """``(bytes, how)``: the widest moment of one MoE layer's frozen-projection GEMMs above the saved layer inputs, on the
    routes :func:`grouped_nf4_train_routes` found, for the stack, projection and route that make it largest. Priced only when
    the caller names the card. Two moments per projection ``p`` (gate_up: K = H, N = first_out; down: K = I, N = H), at
    ``R = T x top_k`` routed rows:

    * the recompute's GEMM (``FusedGroupedNf4.forward``): 2 x one layer's recompute (the estimate's recompute branch) + the
      route's decoded weights (:func:`grouped_nf4_route_weight_bytes`, at the most present groups that take it, a bound) + the
      absmax this call expands + what the gate_up delta still holds during the down call;
    * the dgrad (``FusedGroupedNf4.backward``), which autograd runs after the same call's LoRA delta backward (the delta node
      is created later, so it runs first): one layer's recompute + the decoded weights + the expanded absmax + the gate_up
      delta's held state during the down call + the dgrad's operands in bf16: its incoming gradient ``[R, N]``, the LoRA delta's
      gradient of the same input ``[R, K]`` waiting in autograd's input buffer, and the dgrad's own output ``[R, K]``.

    The items, each derived from the code that allocates it:

    * the expanded absmax: ``E x N x K / 64`` fp32 where the run stores it double-quantized (``absmax_dq.expert_absmax_fp32``,
      called for the forward's argument and again by ``weights_fn`` in the backward); a view of the stored fp32 otherwise;
    * the gate_up delta's state held through the down call: the single block's saved padded block and its ``[P, r]`` product,
      ``P x (H + r)``, and with fp32 adapters its fp32 copy of the routed rows ``R x H``; the bucketed node saves only
      ``[P, r]`` (``_CompactBucketedDelta.forward``, nf4_qlora.py 803-824); ``P`` is :func:`grouped_nf4_padded_rows_bound`'s;
    * ``torch._grouped_mm``'s output pads its last dimension to a multiple of 8 (:data:`TORCH_GROUPED_MM_OUT_ALIGN`); its
      argument buffer (``aligned(G, 2) x 24 + G x 36`` B, derived: aten/src/ATen/native/cuda/GroupMM.cu v2.8.0 177-194) and
      CUTLASS's workspace (``Gemm::get_workspace_size``, 276-277, sized by the card's SM count: not derived here) are under
      1 MiB each and sit in the small-allocations item. Measured: 91,644 B for the two at 119 groups on an H100 NVL.

    Lane TPEAK's H100 NVL census (#2213; bench/tpeak/RESULTS-tpeak-a1.md, #2227) read the dgrad moment live at its 32 x 128
    peak, with no padded delta buffer: gate_up's dequantized stack at the call's 119 groups, its incoming gradient, the delta's
    input gradient, the dgrad's output and the expanded absmax, each at these bytes (tests/test_estimate_train_route.py)."""
    k = topology.top_k or 0
    if (setup.expert_kernel != "grouped_nf4" or not setup.train_experts or not k or not topology.expert_stacks
            or not routes):
        return 0, None
    ab = _ADAPTER_BYTES[setup.adapter_dtype]
    R = tokens * k
    bucketed = grouped_nf4_bucketed(top_k=k, tokens=tokens)
    dq = _absmax_dq_in_force(setup)
    best = None
    for st in topology.expert_stacks:
        fo, hid, inter, E = _first_out(st), st.hidden, st.intermediate, st.n_experts
        rows, _ = grouped_nf4_padded_rows_bound(n_experts=E, top_k=k, tokens=tokens, hidden=hid, first_out=fo,
                                                intermediate=inter, adapter_dtype=setup.adapter_dtype)
        if bucketed:
            held_down = rows * setup.r * ab
        else:
            held_down = rows * (hid + setup.r) * ab + (R * hid * ab if setup.adapter_dtype != "bf16" else 0)
        for proj, K, N, held in (("gate_up", hid, fo, 0), ("down", inter, hid, held_down)):
            absmax = E * N * (K // 64) * 4 if dq else 0
            for route, (most, _) in routes.items():
                g = min(E, R, most)
                w = grouped_nf4_route_weight_bytes(route, n_groups=g, out_features=N, in_features=K)
                pad_f = R * (_pad_to(N, TORCH_GROUPED_MM_OUT_ALIGN) - N) * 2 if route == "grouped_mm" else 0
                pad_d = R * (_pad_to(K, TORCH_GROUPED_MM_OUT_ALIGN) - K) * 2 if route == "grouped_mm" else 0
                operands = R * (N + 2 * K) * 2
                for moment, b in (("recompute GEMM", 2 * layer + w + absmax + held + pad_f),
                                  ("dgrad", layer + w + absmax + held + operands + pad_d)):
                    if best is None or b > best[0]:
                        best = (b, moment, proj, route, w, absmax, held, operands if moment == "dgrad" else 0, g)
    b, moment, proj, route, w, absmax, held, operands, g = best
    return b, (f"the {route} route's {proj} {moment} = {b / 1e9:.2f} GB (decoded weights {w / 1e9:.2f} GB at "
               f"{g} groups" + (f", expanded absmax {absmax / 1e9:.3f} GB" if absmax else "")
               + (f", the gate_up delta's held state {held / 1e9:.2f} GB" if held else "")
               + (f", the dgrad's bf16 operands {operands / 1e9:.2f} GB" if operands else "")
               + (", + one layer's recompute" if moment == "dgrad" else ", + 2 x one layer's recompute") + ")")


def _grouped_nf4_route_forward_bytes(topology, setup, tokens: int, routes: dict) -> int:
    """The largest transient one frozen-projection GEMM adds to a no-grad forward (the held-out evaluation) on ``routes``: its
    decoded weights, the absmax it expands and ``torch._grouped_mm``'s output padding (:func:`_grouped_nf4_route_moments`'
    items; no delta state is saved without grad). 0 without routes."""
    k = topology.top_k or 0
    if setup.expert_kernel != "grouped_nf4" or not k or not topology.expert_stacks or not routes:
        return 0
    R, dq, best = tokens * k, _absmax_dq_in_force(setup), 0
    for st in topology.expert_stacks:
        for K, N in ((st.hidden, _first_out(st)), (st.intermediate, st.hidden)):
            for route, (most, _) in routes.items():
                w = grouped_nf4_route_weight_bytes(route, n_groups=min(st.n_experts, R, most), out_features=N, in_features=K)
                pad = R * (_pad_to(N, TORCH_GROUPED_MM_OUT_ALIGN) - N) * 2 if route == "grouped_mm" else 0
                best = max(best, w + pad + (st.n_experts * N * (K // 64) * 4 if dq else 0))
    return best


def _absmax_dq_in_force(setup: QLoRASetup) -> bool:
    """Whether the run stores the expert absmax double-quantized (``absmax_dq.compress_expert_absmax_``): the
    ``enable_fast_train`` default (``engines.fast.absmax_dq_policy``, unset ``E4B_ABSMAX_DQ``), which compresses only
    resident ExpertsLoRA-wrapped NF4/FP4 stacks at blocksize 64 (``absmax_dq._why_not``). Expert offload keeps the fp32
    absmax by name, and the reference loop never calls ``enable_fast_train``, so both stay at fp32 here."""
    if setup.expert_kernel != "grouped_nf4" or setup.expert_residency != "device" or setup.quant_type not in ("nf4", "fp4"):
        return False
    if setup.blocksize != 64:
        return False
    from .engines.fast import absmax_dq_policy

    return absmax_dq_policy(None)[0]


def _compressed_absmax_bytes(n: int) -> int:
    """Bytes ``absmax_dq._compress_one`` stores for one projection's ``n`` fp32 absmax values: ``_q`` uint8 [n],
    ``_s`` fp32 one per 256 (bitsandbytes ``quantize_blockwise(blocksize=256)``), ``_off`` fp32 [1], ``_code`` fp32 [256]
    (bitsandbytes' dynamic map). Pinned against real stacks in tests/test_estimate_absmax_and_family.py."""
    from .absmax_dq import NESTED_BLOCKSIZE

    return n + 4 * (-(-n // NESTED_BLOCKSIZE)) + 4 + 4 * 256


def _stack_device_bytes(base, setup: QLoRASetup) -> int:
    """One stack's device bytes as the run stores them: packed weights + absmax, the absmax compressed where
    :func:`_absmax_dq_in_force` says the run compresses it."""
    total = _module_bytes(base)
    if not _absmax_dq_in_force(setup):
        return total
    for which in ("gate_up", "down"):
        t = getattr(base, f"{which}_absmax", None)
        if isinstance(t, torch.Tensor):
            total += _compressed_absmax_bytes(t.numel()) - t.numel() * t.element_size()
    return total


def _pinned_cost(n: int) -> int:
    """PyTorch's caching host allocator rounds each pinned request up to a power of two (grouped-nf4-gemm#71)."""
    return 1 << (int(n) - 1).bit_length() if n > 0 else 0


#: optimizer -> (bytes of state per trainable parameter as a function of the adapter's bytes, how it is known)
OPTIMIZERS = {
    "adamw": (lambda ab: 2 * ab, "exp_avg + exp_avg_sq per trainable parameter, in its dtype (torch.optim.AdamW)"),
    # bitsandbytes AdamW8bit: two uint8 states plus an fp32 absmax per 256-element block each (blockwise 8-bit);
    # tensors under min_8bit_size (4096) keep 32-bit state, which no LoRA tensor here is
    "adamw_8bit": (lambda ab: 2 + 8 / 256, "two uint8 states + an fp32 absmax per 256 values each "
                                            "(bitsandbytes.optim.AdamW8bit)"),
}


def build_optimizer(params, optimizer: str = "adamw", **settings):
    """The optimizer that the estimate prices under this name, a key of :data:`OPTIMIZERS`: pass the same name to
    :func:`estimate_qlora_footprint`, :func:`prepare_qlora_training` and here.

    ``params`` is what :func:`prepare_qlora_training` returned, or parameters, or parameter groups. ``settings`` go to the optimizer (``lr``,
    ``weight_decay``, ``betas``). ``"adamw"`` is ``torch.optim.AdamW``. ``"adamw_8bit"`` is :class:`~experts4bit_qlora.engines.adamw8bit.AdamW8bit`:
    bitsandbytes' 8-bit AdamW with one wait for the card a step instead of one a tensor. bitsandbytes' own class gives the same bytes.
    HF Trainer takes the result as ``optimizers=(optimizer, None)``.
    """
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"optimizer {optimizer!r} is not one of {sorted(OPTIMIZERS)}")
    params = params.trainable if isinstance(params, PreparedQLoRA) else params
    if optimizer == "adamw":
        return torch.optim.AdamW(params, **settings)
    from .engines.adamw8bit import AdamW8bit

    return AdamW8bit(params, **settings)


#: Optimizers whose step also holds a temporary the size of the parameter group it is at: torch's AdamW in its ``foreach`` form, the default
#: on a card (the square roots of the group's second moments). Lane TPEAK's trace on Qwen3-30B-A3B, one group: exactly the adapters' bytes in
#: each of 72 updates. bitsandbytes' 8-bit AdamW goes tensor by tensor and makes none.
FOREACH_COPY = ("adamw",)


def _attention_adapter_dtype(setup: QLoRASetup) -> str:
    return setup.attention_adapter_dtype or setup.adapter_dtype


#: Bytes per logit live at a stock held-out evaluation's loss: Hugging Face's ``ForCausalLMLoss`` under ``torch.no_grad`` holds
#: the bf16 logits (2), their fp32 upcast (4) and the log-softmax of that copy (4). Measured: TC1's tc1-5090-112 census at its
#: ``s20.eval`` peak (Qwen3-30B-A3B, one packed 4,096-token row, V = 151,936): 1.159 + 2 x 2.318 GiB.
EVAL_STOCK_BYTES_PER_LOGIT = 10
#: Bytes per (token, hidden unit) of the hidden-state-sized tensors live at that peak: the final norm's input and output and
#: the head's input (4 + 4 + 2; the same census: 0.031 + 0.031 + 0.016 GiB at T = 4,096, H = 2,048).
EVAL_HIDDEN_BYTES = 10
#: Bytes per chunk logit of the chunked held-out loss (``chunked_lm_loss_from_logits``): one chunk's fp32 upcast and its
#: log-softmax, the full bf16 logits being counted separately. TC1 amendment 60 read the evaluation peak 26.88 -> 22.50 GB on
#: Qwen3-30B-A3B's packed rows; stock minus chunked at these coefficients is 4.36 GB.
EVAL_CHUNK_BYTES_PER_LOGIT = 8
#: Allocations under 1 MiB live at a training or evaluation peak -- kernel scratch, lookup tables, index and staging buffers --
#: which no item prices one by one. Measured: 0.38 MB (9 allocations) and 2.0 MB (11) at the two TC1 census peaks
#: (tc1-5090-112, -114); the receipts round their peaks to 0.5 MB. Named so the estimate does not rest on rounding.
SMALL_ALLOCATIONS_BYTES = 4 << 20
#: The cuBLAS workspaces a training step holds, priced as a BOUND because their size depends on the card and the torch release
#: and the estimate touches no device. PyTorch keeps one cuBLAS handle per thread (aten/src/ATen/cuda/CublasHandlePool.cpp) and
#: draws each workspace from the caching allocator: through 2.12 one per (handle, stream), kept for the process's life; 2.15
#: draws it per call unless ``TORCH_CUBLAS_WORKSPACE_CACHE=1``. Its size is ``CUBLAS_WORKSPACE_CONFIG``'s, else torch's default
#: for the card: ``:4096:2:16:8`` (8,519,680 B) below sm_90, 32 MiB on sm_90 (and on sm_100 / sm_120 from 2.12). From 2.9
#: cuBLASLt keeps ``CUBLASLT_WORKSPACE_SIZE`` (1 MiB by default) per handle and stream where it runs. A training step runs
#: cuBLAS on two threads, the loop's (forward, held-out evaluation) and autograd's device thread (backward and the
#: checkpoint's recompute): lane TPEAK (#2213) found two 8,519,680 B blocks live at its 8 x 128 peak (torch 2.8, RTX 5090),
#: one allocated by the evaluation's forward and one in the loss backward. The bound is two handles at the larger default,
#: which ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` also sets, each with cuBLASLt's.
CUBLAS_HANDLES = 2
CUBLAS_WORKSPACE_BOUND_BYTES = 32 << 20
CUBLASLT_WORKSPACE_BYTES = 1 << 20
#: torch's default cuBLAS workspace off the cards below: ``:4096:2:16:8``, 4,096 KiB x 2 + 16 KiB x 8
CUBLAS_DEFAULT_WORKSPACE_BYTES = 4096 * 1024 * 2 + 16 * 1024 * 8
#: Where torch's default is 32 MiB instead, by release (aten/src/ATen/cuda/CublasHandlePool.cpp, ``parseChosenWorkspaceSize``,
#: read at each tag): from v2.2.0 through v2.11.0 sm_90 only (``major == 9 && minor == 0``: v2.8.0 lines 130-133, v2.11.0
#: 149-150); v2.12.0 and v2.13.0 every card of major 9, 10 or 12 (v2.12.0 174-175); v2.14.0 and v2.15.0 major 9, 10, 11 or 12
#: (v2.14.0 181-184, v2.15.0 328-331). Each entry is ``(first release, rule)``.
CUBLAS_32MIB_DEFAULT_RULES = (((2, 2), "sm_90"), ((2, 12), (9, 10, 12)), ((2, 14), (9, 10, 11, 12)))
#: The releases whose CublasHandlePool.cpp was read for the table above. Outside them the card-aware item keeps the bound.
CUBLAS_RULES_READ = ((2, 2), (2, 15))


def cublas_workspace_bytes(compute_capability, torch_version, env=None) -> tuple:
    """``(bytes, how)``: the cuBLAS workspace torch draws from the caching allocator for each (handle, stream) on a card of
    ``compute_capability`` under torch ``torch_version`` (``parseChosenWorkspaceSize``, CublasHandlePool.cpp v2.8.0 116-158;
    drawn by ``getNewWorkspace`` 165-167 and kept per (handle, stream), 211-215; v2.15.0 draws it per call unless
    ``TORCH_CUBLAS_WORKSPACE_CACHE=1``, 359-366 and 875-893, so at most one per thread is live either way).

    ``CUBLAS_WORKSPACE_CONFIG`` (read from ``env``, this process's environment by default) overrides the default as torch
    parses it: the sum of ``SIZE x 1024 x COUNT`` over every ``:SIZE:COUNT`` pair; a value with no pair keeps the default.
    The default is 32 MiB on the cards :data:`CUBLAS_32MIB_DEFAULT_RULES` names for that release and 8,519,680 B elsewhere;
    for a release outside :data:`CUBLAS_RULES_READ` it is :data:`CUBLAS_WORKSPACE_BOUND_BYTES`, the larger, as a bound."""
    env = os.environ if env is None else env
    cap = (int(compute_capability[0]), int(compute_capability[1]))
    rel = _torch_release(torch_version)
    lo, hi = CUBLAS_RULES_READ
    if not lo <= rel <= hi:
        default = CUBLAS_WORKSPACE_BOUND_BYTES
        how = (f"torch {rel[0]}.{rel[1]} is outside the releases read ({lo[0]}.{lo[1]} to {hi[0]}.{hi[1]}): "
               f"the larger default, {default:,} B, as a bound")
    else:
        rule = [r for since, r in CUBLAS_32MIB_DEFAULT_RULES if rel >= since][-1]
        big = cap == (9, 0) if rule == "sm_90" else cap[0] in rule
        default = CUBLAS_WORKSPACE_BOUND_BYTES if big else CUBLAS_DEFAULT_WORKSPACE_BYTES
        how = f"torch {rel[0]}.{rel[1]}'s default on compute capability {cap[0]}.{cap[1]}, {default:,} B"
    val = env.get("CUBLAS_WORKSPACE_CONFIG")
    if val is not None:
        pairs = re.findall(r":([0-9]+):([0-9]+)", val)
        if pairs:
            total = sum(int(size) * 1024 * int(count) for size, count in pairs)
            return total, f"CUBLAS_WORKSPACE_CONFIG={val}, {total:,} B"
        how += f" (CUBLAS_WORKSPACE_CONFIG={val!r} has no :SIZE:COUNT pair, so torch keeps its default)"
    return default, how


def cublaslt_workspace_bytes(env=None) -> int:
    """The cuBLASLt workspace per thread: ``CUBLASLT_WORKSPACE_SIZE`` KiB (``std::stoi`` of its leading integer), else 1,024 KiB
    (CUDABlas.cpp v2.8.0 191-221). torch 2.8 allocates it for each cuBLASLt call (``CublasLtWorkspace``, 238-266, so at most one
    per thread is live); from 2.9 it is kept per (handle, stream) where cuBLASLt runs (CublasHandlePool.cpp v2.9.0 169-195,
    232-256). A bound either way: the two are 0 where no cuBLASLt call runs, or under ``TORCH_CUBLASLT_UNIFIED_WORKSPACE=1``."""
    env = os.environ if env is None else env
    kib = 1024
    val = env.get("CUBLASLT_WORKSPACE_SIZE")
    if val is not None:
        m = re.match(r"\s*([+-]?\d+)", val)
        if m and int(m.group(1)) >= 0:
            kib = int(m.group(1))
    return kib * 1024


def _eval_loss_bytes(topology, setup: QLoRASetup, tokens: int, vocab: int, hidden: int) -> tuple:
    """``(bytes, how)`` of a held-out evaluation's loss for one ``tokens``-token micro-batch, as the run computes it: chunked
    from the logits when ``enable_fast_train`` patched the model (``grouped_nf4``, a supported architecture, the training switch
    not ``0``), ``E4B_CHUNKED_EVAL_LOSS`` is on and the stock fp32 logits reach the eval gate; otherwise stock."""
    hid = tokens * hidden * EVAL_HIDDEN_BYTES
    stock = tokens * vocab * EVAL_STOCK_BYTES_PER_LOGIT + hid
    stock_how = f"the stock loss, bf16 logits + their fp32 upcast + its log-softmax = {stock / 1e9:.2f} GB"
    if setup.expert_kernel != "grouped_nf4" or _loss_family(topology) is None:
        return stock, stock_how
    if _head_refusal(topology):
        return stock, stock_how + f" ({_head_refusal(topology)}: the model is not patched)"
    from .engines.chunked_lm_loss import EVAL_MIN_LOGITS_BYTES, chunked_eval_loss_requested, chunked_lm_loss_requested

    chunk = chunked_lm_loss_requested()
    if chunk is None:
        return stock, stock_how + " (E4B_CHUNKED_LM_LOSS=0: the model is not patched)"
    if not chunked_eval_loss_requested():
        return stock, stock_how + " (E4B_CHUNKED_EVAL_LOSS=0)"
    if tokens * vocab * 4 < EVAL_MIN_LOGITS_BYTES:
        return stock, stock_how + " (under the eval gate)"
    b = tokens * vocab * 2 + min(tokens, chunk) * vocab * EVAL_CHUNK_BYTES_PER_LOGIT + hid
    return b, f"the chunked loss: bf16 logits + {chunk}-token fp32 chunks = {b / 1e9:.2f} GB"


def estimate_env() -> dict:
    """The environment switches :func:`estimate_qlora_footprint` reads, keyed by name, each valued as the engine that reads
    it interprets it in this process: today ``E4B_CHUNKED_LM_LOSS``, as ``{"chunk": <tokens or None>, "auto_gate_bytes":
    <bytes or None>}`` from :mod:`~experts4bit_qlora.engines.chunked_lm_loss`'s own ``chunked_lm_loss_requested`` and
    ``chunked_lm_loss_min_bytes``. Unset, empty and ``auto`` therefore report the same value, as they behave the same.

    When to use it: a planner that prices in one process and runs in another records this beside the plan and compares it
    before the run, since the run builds what its own process's switches say. The names and the interpretation come from
    the modules that read them, so neither is kept twice. These are the switches every estimate reads; one made with the card
    named also reads ``GNF4_TRAIN_GEMM``, ``GNF4_DECODED_FROM_ROWS``, ``GNF4_DECODED_MAX_BYTES``, ``CUBLAS_WORKSPACE_CONFIG``
    and ``CUBLASLT_WORKSPACE_SIZE``, which this does not report: the items' details state what bore on them."""
    from .engines.chunked_lm_loss import _ENV as chunked_loss_switch
    from .engines.chunked_lm_loss import _EVAL_ENV as chunked_eval_switch
    from .engines.chunked_lm_loss import chunked_eval_loss_requested, chunked_lm_loss_min_bytes, chunked_lm_loss_requested
    from .engines.train_qkv_fuse import train_fuse_qkv_requested

    from .engines.fast import absmax_dq_policy

    return {chunked_loss_switch: {"chunk": chunked_lm_loss_requested(), "auto_gate_bytes": chunked_lm_loss_min_bytes()},
            "E4B_TRAIN_FUSE_QKV": train_fuse_qkv_requested(),
            "E4B_ABSMAX_DQ": absmax_dq_policy(None)[0],
            chunked_eval_switch: chunked_eval_loss_requested()}


def _fused_qkv_absmax_bytes(topology, setup: QLoRASetup) -> int:
    """The fused q/k/v training projection's extra device bytes (``engines.train_qkv_fuse``, on by default since P129): it keeps
    each fused projection's absmax in fp32, 4 bytes per 64 values where the nested statistics hold 1, so 3 more per 64 q/k/v values.
    Priced only where the run fuses: ``enable_fast_train``'s path, NF4 attention with trained adapters and no bias, the knob on."""
    attn = topology.attention
    if setup.expert_kernel != "grouped_nf4" or attn is None or attn.any_bias or not (setup.attn_4bit and setup.train_attention):
        return 0
    from .engines.train_qkv_fuse import train_fuse_qkv_requested

    return 3 * int(attn.fused_qkv_numel) // 64 if train_fuse_qkv_requested() else 0


def _loss_family(topology):
    """The ``chunked_lm_loss.SUPPORTED`` key the run's model class will have, or None. The run keys on the instantiated
    class's name, which transformers takes from ``config.architectures`` or, when a config carries none, from its
    ``model_type`` (the causal-LM auto mapping); each SUPPORTED entry names its ``model_type`` first, so both are read."""
    from .engines.chunked_lm_loss import SUPPORTED

    if topology.architecture:
        return topology.architecture if topology.architecture in SUPPORTED else None
    return next((name for name, entry in SUPPORTED.items() if entry[0] == topology.model_type), None)


def _head_refusal(topology):
    """Why the chunked loss refuses ``topology``'s LM head at enable time, or ``None``: ``chunked_lm_loss_refusal`` refuses a head
    whose width differs from the config's vocabulary (quietly under ``auto``), and the run then takes the stock loss."""
    head, cfg = int(topology.vocab_size or 0), int(getattr(topology, "config_vocab_size", 0) or 0)
    if head and cfg and head != cfg:
        return f"the chunked loss refuses a {head}-wide lm_head on a {cfg}-token vocabulary, so the run takes the stock loss"
    return None


def _loss_chunk(topology, setup: QLoRASetup, tokens: int, vocab: int):
    """The chunk size the run's training loss will use, or None for the stock loss: what ``enable_fast_train`` decides
    through :mod:`~experts4bit_qlora.engines.chunked_lm_loss` (its table of supported architectures, its switch and its
    ``auto`` size gate), read the same way here so the estimate prices the loss the run takes."""
    if setup.expert_kernel != "grouped_nf4":
        return None                                        # the reference loop never calls enable_fast_train
    from .engines.chunked_lm_loss import chunked_lm_loss_min_bytes, chunked_lm_loss_requested

    if _loss_family(topology) is None or _head_refusal(topology):
        return None                                        # not patched: the table refuses it, or the head is not the vocabulary's width
    chunk = chunked_lm_loss_requested()
    gate = chunked_lm_loss_min_bytes()
    if chunk is None or (gate is not None and tokens * vocab * 4 < gate):
        return None
    return chunk


def _card(compute_capability, torch_version):
    """``None`` (no card named), or ``((major, minor), torch version)``; refuses a malformed argument."""
    if compute_capability is None:
        if torch_version is not None:
            raise ValueError("torch_version prices a card's defaults: pass compute_capability with it")
        return None
    try:
        major, minor = compute_capability
        cap = (int(major), int(minor))
    except (TypeError, ValueError):
        raise ValueError(f"compute_capability must be a (major, minor) pair such as (9, 0), got {compute_capability!r}") from None
    version = torch.__version__ if torch_version is None else str(torch_version)
    _torch_release(version)
    return cap, version


def _card_routes(topology, setup, card, tokens) -> tuple:
    """``(routes, how, refusal)`` of :func:`grouped_nf4_train_routes` over every expert stack; ``({}, None, None)`` where no card is named."""
    routes, how, k = {}, None, int(topology.top_k or 0)
    if card and setup.expert_kernel == "grouped_nf4" and setup.train_experts and k:
        for st in topology.expert_stacks:
            got, how, why = grouped_nf4_train_routes(card[0], torch_version=card[1], n_experts=st.n_experts, top_k=k, routed_rows=tokens * k)
            if why:
                return {}, how, f"compute capability {card[0][0]}.{card[0][1]}: no grouped-nf4-gemm training route ({why})"
            routes.update({route: max(at, routes.get(route, at)) for route, at in got.items()})        # stacks can differ in their experts
    return routes, how, None


def _count(n) -> bool:
    return isinstance(n, int) and not isinstance(n, bool) and n >= 1


def _accumulation(microbatches, moe_group, tokens) -> tuple:
    """``(the tokens of each micro-batch of a layer-major step, moe_group)`` checked, the first empty for the stock loop."""
    if microbatches is None:
        if isinstance(moe_group, bool) or moe_group != 1:
            raise ValueError(f"moe_group={moe_group!r} is layer_major_step's argument: pass layer_major_microbatches with it")
        return [], 1
    sizes = [tokens] * microbatches if _count(microbatches) else list(microbatches) if isinstance(microbatches, (list, tuple)) else []
    if not sizes or not all(map(_count, sizes)) or max(sizes) != tokens:
        raise ValueError(f"layer_major_microbatches={microbatches!r}: it must be the number of micro-batches (an int of at least 1), a list of "
                         f"their token counts whose longest is tokens_per_microbatch ({tokens}), or None for the stock loop")
    from .engines.layer_major import _moe_group

    return sizes, _moe_group(moe_group, len(sizes))


def _chunked_for_their_sum(topology, setup, sizes, card_bytes) -> bool:
    """Whether ``E4B_CHUNKED_LM_LOSS=auto`` chunks every micro-batch of this layer-major step because of what they would hold together:
    :func:`~experts4bit_qlora.engines.chunked_lm_loss.auto_chunks_update`, the step's own rule. An explicit setting is never overruled, and a
    model the chunked loss does not patch takes the stock loss whatever the card."""
    from .engines.chunked_lm_loss import auto_chunks_update, chunked_lm_loss_min_bytes

    gate, vocab = chunked_lm_loss_min_bytes(), topology.vocab_size
    return (bool(sizes) and card_bytes is not None and gate is not None and _loss_chunk(topology, setup, math.inf, vocab) is not None
            and auto_chunks_update(sizes, vocab, card_bytes, gate))


def _layer_major_refusal(topology, moe_group):
    """Why ``layer_major_step`` refuses this model's class, or ``None``: its own two lists. The loader builds the text model of a wrapped one, so
    ``Gemma4ForConditionalGeneration`` trains as ``Gemma4ForCausalLM``; a config that names no class is read by its ``model_type``."""
    from .engines.layer_major import SUPPORTED, XMB_SUPPORTED

    def stem(name):
        return re.sub("ForCausalLM$|ForConditionalGeneration$|_text$", "", name).replace("_", "").lower()

    named = topology.architecture or topology.model_type or "a model of no named class"
    name = next((c for c in SUPPORTED if stem(c) == stem(named)), None)
    if name is None:
        return f"layer_major_step does not support {named} (supported: {', '.join(SUPPORTED)}); use the stock accumulation loop"
    if moe_group > 1 and name not in XMB_SUPPORTED:
        return f"layer_major_step: moe_group > 1 does not support {name} (supported: {', '.join(XMB_SUPPORTED)}); use moe_group=1"
    return None


def _loss_bytes(topology, T, chunk) -> tuple:
    """``(bytes, how)`` of the training loss over ``T`` tokens, whole or in chunks."""
    if chunk:
        from .engines.chunked_lm_loss import chunked_loss_bytes

        logits = chunked_loss_bytes(T, topology.vocab_size, hidden=topology.hidden_size, chunk=chunk)
        return logits, f"the chunked LM loss in {chunk}-token chunks = {logits / 1e9:.2f} GB"
    logits = T * topology.vocab_size * LOGITS_LOSS_BYTES
    return logits, f"logits and loss, three fp32 logits-sized tensors = {logits / 1e9:.2f} GB"


def _pass_bytes(topology, setup, T, chunk, routes, routes_how, loss=True) -> tuple:
    """``(bytes, how, one layer's recompute)``: the most that a pass over ``T`` tokens holds at once above the saved layer inputs, by the stated
    formula. ``chunk`` as :func:`_loss_chunk` gives it. ``loss=False`` leaves the loss out, for a group of micro-batches: each has its own."""
    H, attn, st0 = topology.hidden_size, topology.attention, topology.expert_stacks[0]
    logits, loss_how = _loss_bytes(topology, T, chunk) if loss else (0, "each micro-batch's loss on its own")
    kv = (attn.kv_elements_per_token // max(attn.layers, 1)) if attn else 0
    layer = T * ((H + kv + H) * 2 + (topology.top_k or 0) * (_first_out(st0) + st0.intermediate + st0.hidden) * 2
                 + st0.n_experts * 4)
    backward, backward_how = _grouped_nf4_backward(topology, setup, T, layer)
    branches = f"{loss_how}, 2 x one layer's recompute = {2 * layer / 1e9:.2f} GB" + (f", {backward_how}" if backward else "")
    route, route_how = _grouped_nf4_route_moments(topology, setup, T, layer, routes)
    if route:
        branches += f", {route_how} [{routes_how}]"
    return max(logits, 2 * layer, backward, route), branches, layer


#: The items that go with a micro-batch or with an update; the others are there all the time.
NOT_HELD = ("adapter gradients", "activations", "kept MoE activations", "kept decoder layers", "logits held by the caller",
            "held-out evaluation, above the training step", "layer-major accumulation, above one micro-batch", "optimizer step, above the rest",
            "a shorter micro-batch, above the longest")

#: What the allocated peak is over the requested bytes this file prices, at most, at lane TPEAK's nine peaks (0.43 to 0.59 %).
ALLOCATOR_ROUNDING = 0.006


def held_bytes(foot: Footprint) -> int:
    """Device bytes a training step holds whatever its micro-batch: ``foot``'s, without what goes with a length, and with every gradient."""
    return sum(i.bytes for i in foot.items if i.where == "device" and (i.name not in NOT_HELD or i.name == "adapter gradients"))


def kept_layer_bytes(topology, setup: QLoRASetup, tokens: int, width: int) -> int:
    """What one kept Qwen3-MoE decoder layer holds from its forward to its backward, beside its input (the estimate has that for every layer):
    ``tokens`` positions in rows of ``width``, or ``width=0`` without an attention mask. Counted from what the layer's autograd nodes save, with
    eight tensors made again in the backward (:mod:`~experts4bit_qlora.engines.kept_tensors`)."""
    H, k, attn, st = topology.hidden_size, topology.top_k, topology.attention, topology.expert_stacks[0]
    kv = attn.kv_elements_per_token // attn.layers                                    # keys and values
    q = (attn.in_plus_out // attn.layers - 4 * H - kv) // 2                           # queries, and the attention's output
    fused = _fused_qkv_absmax_bytes(topology, setup) > 0
    a, e = _ADAPTER_BYTES[_attention_adapter_dtype(setup)], _ADAPTER_BYTES[setup.adapter_dtype]
    # bf16: the second residual and both norms' outputs; queries before and after the rotary embedding and the attention's output; the same of
    # the keys and one copy of the values; unfused attention also Transformers' copies of k and v for each query group; both expert products.
    half = 3 * H + 3 * q + 3 * kv // 2 + (0 if fused else 2 * q) + k * (_first_out(st) + H)
    # the attention adapters' inner products; the router's fp32 probabilities; six index vectors and the routing weights a routed row; one fp32
    # number a norm's row and an attention head, for heads of 64 or wider
    rest = 4 * setup.r * a * bool(setup.train_attention) + 4 * st.n_experts + k * (6 * 8 + 3 * 4) + (2 * q + kv // 2) // 16 + 8
    # the expert adapters' inner products, in the kernel's compact form, at the bound of its padded rows
    rows, _ = grouped_nf4_padded_rows_bound(n_experts=st.n_experts, top_k=k, tokens=tokens, hidden=H, first_out=_first_out(st),
                                            intermediate=st.intermediate, adapter_dtype="bf16")
    whole = 3 * setup.r * H * a if fused else 0                                       # q, k and v's adapters as one matrix, whatever the length
    return tokens * (2 * half + rest) + 2 * rows * setup.r * e + whole + tokens * -(-width // 16) * 16 * 2


def kept_layers(topology, setup: QLoRASetup, tokens: int, held: int, *, card=None, width: int | None = None, new_gradients: int = 0) -> tuple:
    """``(layers, bytes above the step without them, bytes a layer)``: how many whole decoder layers a micro-batch of ``tokens`` keeps under
    ``setup.keep_layers_under_gb``, beside ``held`` bytes (:func:`held_bytes`), every adapter gradient among them.

    ``new_gradients`` is for a step's first micro-batch: the bytes of the gradients that do not exist until its own backward makes them, layer by
    layer from the last. Three moments can be the dearest: the loss, with every kept layer alive; the last layer's backward, with the others and
    its own gradients; and the first recomputed layer's, when the kept ones are gone and every gradient is counted. Between them the bytes go up
    or down by the same amount a layer (a gradient more, a kept layer less), so no moment between two of these is dearer than both."""
    T, L = int(tokens), topology.n_layers
    chunk = _loss_chunk(topology, setup, T, topology.vocab_size)
    routes, how, _ = _card_routes(topology, setup, card, T)
    loss, one = _loss_bytes(topology, T, chunk)[0], kept_layer_bytes(topology, setup, T, T if width is None else width)
    work = _pass_bytes(topology, setup, T, None, routes, how, loss=False)[0]
    caller = T * topology.vocab_size * 2 if setup.output_kept and not chunk else 0
    room = setup.keep_layers_under_gb * 1e9 / (1 + ALLOCATOR_ROUNDING) - held - L * T * topology.hidden_size * 2 - caller
    own = -(-new_gradients // L)                                                      # one layer's gradients
    loss, last = loss - new_gradients, work - new_gradients + own
    n = max(0, min(L, int((room - loss) // one), int((room - last) // one) + 1)) if room >= work else 0
    return n, max(loss + n * one, last + max(n - 1, 0) * one, work) - max(loss + new_gradients, work), one


def estimate_qlora_footprint(topology, setup: QLoRASetup, *, tokens_per_microbatch: int,
                             optimizer: str = "adamw", compute_capability=None, torch_version=None,
                             layer_major_microbatches=None, moe_group: int = 1, card_bytes: int | None = None,
                             optimizer_copy_bytes: int | None = None, fixed_length: bool = False) -> Footprint:
    """Price ``setup`` on ``topology`` for micro-batches of at most ``tokens_per_microbatch`` tokens (padding included),
    trained with ``optimizer`` (a key of :data:`OPTIMIZERS`).

    **The length.** A shorter micro-batch can need more than the longest one. Below 16,384 routed rows (``T x top_k``) the kernel pads
    every expert's rows to the widest expert's, and below a size limit a loss keeps whole logits: the training loss under
    ``E4B_CHUNKED_LM_LOSS=auto``, a held-out evaluation's always. So the stock loop's price is that of the most expensive length up to
    ``tokens_per_microbatch``, and the item "a shorter micro-batch, above the longest" names that length and what it adds. That is at the
    kernel's default bucket settings: ``NF4_QLORA_PAD_BUCKETS`` and ``NF4_QLORA_PAD_BUCKETS_MIN_ROWS`` are not read, and a run that sets them
    can need more. With ``keep_layers_under_gb`` a shorter micro-batch also keeps more layers, up to that limit: unless every length keeps them all, the
    price is at least the limit, less what is set aside for the allocator's rounding.
    ``fixed_length=True`` says that every micro-batch has exactly ``tokens_per_microbatch`` tokens, as packed rows do, and prices that
    length alone: on Qwen3-30B-A3B (experts offloaded, rank 16, fp32 adapters, 8-bit AdamW) 11.2 GB at 2,048 tokens and 15.9 at 2,047.
    It changes nothing for a layer-major step, whose lengths are given.

    **The loop.** By default the price is the stock accumulation loop's, one micro-batch's forward and backward at a time. A
    :func:`~experts4bit_qlora.engines.layer_major.layer_major_step` holds more, because its one backward comes after every
    micro-batch's forward. ``layer_major_microbatches`` says what such a step takes: how many micro-batches of ``tokens_per_microbatch``
    tokens, or a list of each one's tokens, the longest of them ``tokens_per_microbatch``. ``moe_group`` is the step's own argument. A model
    class the step does not support is a refusal, from the step's own lists. The item "layer-major accumulation, above one micro-batch" is what
    the largest of three bounds adds to the stock price:

    * one micro-batch's backward, beside every micro-batch's saved layer inputs, a second staged layer (backward prefetch), and the adapters'
      gradients or every micro-batch's waiting last-hidden gradient (``2 x H`` bytes a token), whichever is more;
    * the same for a group of ``moe_group`` micro-batches, whose MoE block runs once over all their tokens;
    * every loss at once, before the backward and before any adapter gradient: every micro-batch's layer inputs, its last hidden state with the
      final norm's fp32 copy, and what its loss keeps, ``T x V x 4`` bytes of fp32 log-probabilities unless it is chunked.

    **Give the lengths of a step that mixes them.** For such a step nothing asks the lengths below the longest by itself, so the first two bounds
    ask every length and every group it is given. On Qwen3-30B-A3B (experts offloaded, rank 16, 8-bit AdamW, a 12 GB card) four micro-batches
    of 2,048 tokens are priced at 10.2 GB, one of 2,048 with three of 1,400 at 11.6.

    Lane OFP read eight layer-major steps of equal lengths (Qwen3-30B-A3B, experts offloaded, four micro-batches of 512 to 4,096 tokens,
    ``moe_group`` 1 and 4, one RTX 5090). The default price is below the peak in five of them, this one above it in all eight, by 0.37 to
    2.76 GB, the most at ``moe_group`` 4 and 4,096 tokens. The bounds were revised after that read, so it is no independent check. **Mixed
    lengths, other models and resident experts have no reading on a card**: their prices are formulas and counts on a CPU.

    Which losses are chunked follows the step's own rules: under ``E4B_CHUNKED_LM_LOSS=auto`` a micro-batch of 1 GiB of logits or more, and
    every one of a step whose others would together hold more than a fifth of the card
    (:func:`~experts4bit_qlora.engines.chunked_lm_loss.auto_chunks_update`). The second rule needs ``card_bytes``, the card's
    ``total_memory``; without it the losses are priced whole, which is the larger. A model the chunked loss does not patch keeps whole losses on
    any card. ``card_bytes`` does nothing for the stock loop.

    **The optimizer's step** holds no activations, but the gradients and, with torch's ``adamw``, a temporary as large as the parameter group
    it is at (:data:`FOREACH_COPY`). ``optimizer_copy_bytes`` is that temporary: by default all adapters, one group; a caller who splits them
    gives its largest group. Where this step needs more than everything else, the item "optimizer step, above the rest" is the difference.
    Against the optimizer's own peak in lane TPEAK, nine configurations on each of three cards, this phase is at most 0.14 % short with the
    card named (2 to 28 MB of 21 to 25 GB, unexplained), and between 28 MB short and 48 MB over without.

    **The card** (optional; the estimate touches no device, so the caller names it). ``compute_capability`` is the NVIDIA
    card's ``(major, minor)``, e.g. ``torch.cuda.get_device_capability(device)``; ``torch_version`` is the torch release the
    run uses, by default this process's ``torch.__version__``. Without them (the default) the estimate is card-independent:
    the cuBLAS workspaces at their bound, and the frozen projections' GEMMs priced as the fused kernels run them. With them:

    * the cuBLAS workspaces are torch's own for that card and release (:func:`cublas_workspace_bytes`, which reads
      ``CUBLAS_WORKSPACE_CONFIG``; :func:`cublaslt_workspace_bytes`, ``CUBLASLT_WORKSPACE_SIZE``), two handles;
    * with ``expert_kernel="grouped_nf4"``, the activation item adds the GEMM routes grouped-nf4-gemm takes there
      (:func:`grouped_nf4_train_routes`, ``GNF4_TRAIN_GEMM`` and ``GNF4_DECODED_FROM_ROWS`` read here): their recompute and dgrad moments
      (:func:`_grouped_nf4_route_moments`), so on sm_90, where ``auto`` dequantizes the whole present stack for
      ``torch._grouped_mm``, the dequantized stack is priced at the moment it is live;
    * a card on which no route trains (below compute capability 8.0, ``GNF4_TRAIN_GEMM=grouped_mm`` off sm_90, an unknown
      ``GNF4_TRAIN_GEMM``) is a refusal, as the run would refuse it.

    Covers the bytes this process requests from the PyTorch allocator at the largest of three peaks, by item, plus the host RAM
    the setup pins: the training step's, the optimizer's, and a held-out evaluation's -- a no-grad forward of one micro-batch with labels after an
    optimizer step, priced as the item "held-out evaluation, above the training step" (zero when the step is larger). Under
    ``E4B_CHUNKED_EVAL_LOSS=0`` or ``E4B_CHUNKED_LM_LOSS=0`` that evaluation takes the stock loss, ``T x V x 10`` bytes,
    which on long rows at a large vocabulary is the run's peak. The cuBLAS workspaces are one item, priced at a bound
    (:data:`CUBLAS_WORKSPACE_BOUND_BYTES`) unless the card is named. It does not cover the CUDA context, the allocator's reserved-but-unallocated
    blocks, or anything another process holds -- those belong to whoever compares the estimate with a device. Nor does it
    add the caching allocator's block rounding, by which the allocated peak (``torch.cuda.max_memory_allocated``) exceeds the
    requested one: it follows the order of allocations and frees, not the setup, and no small bound holds (a reused block
    may keep up to 1 MiB unsplit). Lane TPEAK (#2213) read 112 to 137 MB of it, 0.43 to 0.59 % of the allocated peak, at nine
    binding peaks on Qwen3-30B-A3B; a caller that compares with the allocated peak adds it, as it adds the context.

    The loss branch of the activation item follows what the run will do. With ``expert_kernel="grouped_nf4"``,
    ``enable_fast_train`` routes a supported architecture's training forward through the chunked LM loss
    (:mod:`~experts4bit_qlora.engines.chunked_lm_loss`) under ``E4B_CHUNKED_LM_LOSS``: by default (``auto``) exactly when
    the stock fp32 logits, ``T x V x 4`` bytes, reach ``AUTO_MIN_LOGITS_BYTES`` (1 GiB -- e.g. ``T >= 1,767`` at
    Qwen3's 151,936-token vocabulary, ``T >= 5,462`` at granite's 49,155). Then the branch is
    :func:`~experts4bit_qlora.engines.chunked_lm_loss.chunked_loss_bytes` (one chunk's logits plus the gathered hidden
    rows); otherwise it is the whole logits at :data:`LOGITS_LOSS_BYTES` per logit, plus the item "logits held by the caller"
    (``T x V x 2``): the bf16 logits the stock loss returns on the model output, live through the backward when the caller
    keeps that output. A loop that keeps only the loss (HF Trainer) does not pay it.

    ``E4B_CHUNKED_LM_LOSS`` is read here, at estimate time, so a plan prices the loss the run takes only if both see the
    same environment. In one process (a plan followed by its run) they do. A plan written in one process and run in
    another prices the planning process's setting. The card-aware switches (``GNF4_TRAIN_GEMM``, ``GNF4_DECODED_FROM_ROWS``,
    ``GNF4_DECODED_MAX_BYTES``, ``CUBLAS_WORKSPACE_CONFIG``, ``CUBLASLT_WORKSPACE_SIZE``) are read the same way, and only when a card is named.
    """
    T = int(tokens_per_microbatch)
    sizes, g = _accumulation(layer_major_microbatches, moe_group, T)
    for name, value, least in (("card_bytes", card_bytes, 1 << 30), ("optimizer_copy_bytes", optimizer_copy_bytes, 0)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < least):
            raise ValueError(f"{name}={value!r}: it must be an int, in bytes, of at least {least:,}, or None")
    card = _card(compute_capability, torch_version)
    refusals = setup_refusals(topology, setup)
    if not refusals and sizes:
        why = _layer_major_refusal(topology, g) or (
            "layer_major_step runs every micro-batch's forward before one backward, so keep_layers_under_gb's layers would add up over them"
            if setup.keep_layers_under_gb is not None else None)
        refusals = (why,) if why else ()
    routes, routes_how, why = ({}, None, None) if refusals else _card_routes(topology, setup, card, T)
    refusals = (why,) if why else refusals
    if refusals:
        return Footprint(items=(), refusals=refusals)
    H, V = topology.hidden_size, topology.vocab_size
    ab = _ADAPTER_BYTES[setup.adapter_dtype]
    items, unmodelled = [], []

    # --- frozen expert storage and expert adapters (built on meta: the same classes the load builds) ------
    slab, slab_max_layer, host_pinned, lora_numel, keep_bytes_per_layer = 0, 0, 0, 0, 0
    for st in topology.expert_stacks:
        base, lora = _stack_modules(st, setup)
        b = _stack_device_bytes(base, setup)
        slab += b
        slab_max_layer = max(slab_max_layer, b)
        if setup.expert_residency == "host":
            host_pinned += sum((_pinned_cost if setup.pin else int)(t.numel() * t.element_size())
                               for t in (base.gate_up_proj, base.down_proj, base.gate_up_absmax, base.down_absmax)
                               if t is not None)
        if setup.train_experts:
            lora_numel += sum(p.numel() for n, p in lora.named_parameters() if "lora" in n)
        if topology.top_k:
            keep_bytes_per_layer = max(keep_bytes_per_layer, kept_moe_layer_bytes(
                hidden=st.hidden, first_out=_first_out(st), intermediate=st.intermediate, n_experts=st.n_experts,
                top_k=topology.top_k, tokens=T, r=setup.r if setup.train_experts else 0, adapter_dtype=setup.adapter_dtype))
    qdesc = f"{setup.quant_type}, blocksize {setup.blocksize}"
    if setup.expert_residency == "device":
        items.append(FootprintItem("frozen expert stacks", "device", slab, "derived",
                                   f"{len(topology.expert_stacks)} stacks in {qdesc} (packed + absmax"
                                   + (", absmax double-quantized: the enable_fast_train default, E4B_ABSMAX_DQ=0 keeps fp32)"
                                      if _absmax_dq_in_force(setup) else ", absmax fp32)")))
    else:
        items.append(FootprintItem("frozen expert stacks, one layer staged", "device", slab_max_layer, "derived",
                                   "offload streams one layer's stack to the GPU at a time"))
        items.append(FootprintItem("frozen expert stacks, host homes" + (" (pinned)" if setup.pin else ""), "host",
                                   host_pinned, "derived",
                                   f"{slab / 1e9:.2f} GB of {qdesc}"
                                   + (", each pinned tensor rounded up to a power of two" if setup.pin else "")))
        # A config alone cannot predict which rows the router will select.
        items.append(FootprintItem("expert staging, host to device per micro-batch", "link", 2 * slab, "derived",
                                   "whole stacks for one forward and one checkpoint recompute per layer "
                                   "(engines/offload.py), an upper bound for exact rows with stable routes. "
                                   "Changed routes can require extra transfers."))
        if setup.expert_kernel == "reference":
            # docs/OFFLOAD_MEMORY_FACTS.md: a constant ~0.64 GB over the shape model on OLMoE (reference loop,
            # every quantized scheme), ~79% of one layer's bf16 dequantized stack. Its mechanism is open.
            w = int(0.79 * 2 * max(s.numel for s in topology.expert_stacks))
            items.append(FootprintItem("offload staging transient", "device", w, "heuristic",
                                       "0.79 x one layer's bf16 dequantized experts (measured ratio on OLMoE, "
                                       "reference loop; mechanism unexplained)"))
        else:
            unmodelled.append("offload staging transient on the fused kernel path (unmeasured)")

    # --- dense (non-expert) weights ----------------------------------------------------------------------
    dense = topology.dense_numel
    attn = topology.attention
    if setup.attn_4bit and attn is not None:
        dense -= attn.numel
        # bitsandbytes Linear4bit, compress_statistics=True: 4-bit codes, an 8-bit absmax per 64 values and an
        # fp32 second-level scale per 256 absmax blocks
        q4 = attn.numel // 2 + attn.numel // 64 + (attn.numel // (64 * 256)) * 4
        items.append(FootprintItem("attention projections (NF4)", "device", q4, "derived",
                                   f"{attn.count} projections, bitsandbytes nested statistics"))
        fq = _fused_qkv_absmax_bytes(topology, setup)
        if fq:
            items.append(FootprintItem("fused q/k/v training projection (fp32 absmax)", "device", fq, "derived",
                                       f"{attn.fused_qkv_numel} q/k/v values, 3 B per 64 over the nested statistics "
                                       "(E4B_TRAIN_FUSE_QKV, on by default)"))
    items.append(FootprintItem("dense weights (bf16)", "device", 2 * dense, "derived",
                               "embeddings, attention, norms, routers, dense/shared MLPs; tied head counted once"))

    # --- adapters, gradients, optimizer ------------------------------------------------------------------
    attn_lora = setup.r * attn.in_plus_out if (setup.train_attention and attn is not None) else 0
    attn_dtype = _attention_adapter_dtype(setup)
    aab = _ADAPTER_BYTES[attn_dtype]
    if not setup.train_experts and setup.quant_type != "nf4" and not topology.expert_bias_tensors:
        frozen = sum(sum(p.numel() for p in _stack_modules(st, setup)[1].parameters(recurse=False))
                     for st in topology.expert_stacks)
        items.append(FootprintItem("frozen expert LoRA adapters", "device", 2 * frozen, "derived",
                                   "streaming reference loader retains BF16 expert adapters"))
    if lora_numel:
        items.append(FootprintItem("expert LoRA adapters", "device", lora_numel * ab, "derived",
                                   f"ExpertsLoRA r={setup.r}, {setup.adapter_dtype}"))
    if attn_lora:
        items.append(FootprintItem("attention LoRA adapters", "device", attn_lora * aab, "derived",
                                   f"{attn.count} projections, r={setup.r}, {attn_dtype}"))
    items.append(FootprintItem("adapter gradients", "device", lora_numel * ab + attn_lora * aab, "derived",
                               "one gradient per trainable parameter, in its dtype"))
    per_param, how = OPTIMIZERS[optimizer]
    items.append(FootprintItem(f"optimizer state ({optimizer})", "device",
                               int(per_param(ab) * lora_numel + per_param(aab) * attn_lora), "derived", how))
    items.append(FootprintItem("small allocations", "device", SMALL_ALLOCATIONS_BYTES, "heuristic",
                               "kernel scratch, lookup tables, index and staging buffers under 1 MiB each "
                               "(measured 0.4-2.0 MB at TC1's census peaks)"))
    if card is None:
        items.append(FootprintItem("cuBLAS workspaces", "device",
                                   CUBLAS_HANDLES * (CUBLAS_WORKSPACE_BOUND_BYTES + CUBLASLT_WORKSPACE_BYTES), "heuristic",
                                   f"a bound: {CUBLAS_HANDLES} cuBLAS handles (the training loop's thread and autograd's) x "
                                   f"({CUBLAS_WORKSPACE_BOUND_BYTES >> 20} MiB, torch's largest default workspace, + "
                                   f"{CUBLASLT_WORKSPACE_BYTES >> 20} MiB cuBLASLt); below sm_90 torch's default is 8,519,680 B"))
    else:
        ws, ws_how = cublas_workspace_bytes(card[0], card[1])
        lt = cublaslt_workspace_bytes()
        items.append(FootprintItem("cuBLAS workspaces", "device", CUBLAS_HANDLES * (ws + lt), "heuristic",
                                   f"{CUBLAS_HANDLES} cuBLAS handles (the training loop's thread and autograd's) x ({ws_how}, "
                                   f"+ {lt:,} B cuBLASLt, a bound: per call in torch 2.8, per handle and stream from 2.9)"))

    # --- activations (gradient checkpointing on; a stated formula, not a measurement) ---------------------
    n_layers = topology.n_layers
    boundaries = n_layers * T * H * 2
    in_chunks = _chunked_for_their_sum(topology, setup, sizes, card_bytes)

    def chunk_of(t):
        return _loss_chunk(topology, setup, math.inf if in_chunks else t, V)

    chunk = chunk_of(T)
    work, branches, layer = _pass_bytes(topology, setup, T, chunk, routes, routes_how)
    items.append(FootprintItem("activations", "device", boundaries + work, "heuristic",
                               f"{n_layers} saved layer inputs (T x H bf16) + max({branches}) at T={T}"))
    if not chunk and setup.output_kept:
        # The stock loss hands its bf16 logits back on the model output, and a loop that keeps the output across the backward
        # (`out = model(...); out.loss.backward()`) holds them through every branch above. LOGITS_LOSS_BYTES was measured
        # on the chunked loss, which returns no logits, so it does not include them (#1526: the native T=1024 probe row,
        # 296.75 MiB of a 304.5 MiB residual). HF Trainer's compute_loss drops the output, so there this over-counts by
        # exactly this item. The estimate is a capacity bound and cannot tell which loop it prices, so it keeps the term unless the setup says so.
        items.append(FootprintItem("logits held by the caller", "device", T * V * 2, "derived",
                                   f"the stock loss's bf16 logits, T x V x 2 = {T * V * 2 / 1e9:.2f} GB, live through the "
                                   "backward while the caller holds the model output (zero if it keeps only the loss)"))
    if setup.keep_moe_layers:
        n_keep = min(setup.keep_moe_layers, len(topology.expert_stacks))
        items.append(FootprintItem("kept MoE activations", "device", n_keep * keep_bytes_per_layer, "heuristic",
                                   f"{n_keep} layers x {keep_bytes_per_layer / 1e6:.1f} MB (kept_moe_layer_bytes), with "
                                   "NF4_QLORA_COMPACT_DELTA=1; without it a layer holds its padded LoRA blocks as well"))
    if setup.keep_layers_under_gb is not None:
        always = held_bytes(Footprint(tuple(items)))
        n_keep, above, one = kept_layers(topology, setup, T, always, card=card)
        n_first, first, _ = kept_layers(topology, setup, T, always, card=card, new_gradients=lora_numel * ab + attn_lora * aab)
        items.append(FootprintItem("kept decoder layers", "device", max(above, first), "heuristic",
                                   f"{n_keep} of {n_layers} layers kept at {T} tokens in one row, {n_first} in a step's first micro-batch, whose backward makes the "
                                   f"gradients; {one / 1e6:.0f} MB each, under {setup.keep_layers_under_gb:g} GB with {ALLOCATOR_ROUNDING:.1%} for the allocator's "
                                   "rounding. Only Qwen3-30B-A3B on an RTX 5090 was measured, with a 24.0 GB limit and a peak of 23.79 GB allocated (bench/kbl)"))
    # --- the held-out evaluation: a no-grad forward of one micro-batch with labels, after an optimizer step --------------
    # No gradients are live (zeroed to None after the step); everything else is. Its loss buffers can exceed the training
    # step's peak: on TC1's packed 4,096-token Qwen3-30B-A3B rows with stock evaluation they were the run peak.
    train_total = sum(i.bytes for i in items if i.where == "device")
    held = sum(i.bytes for i in items if i.where == "device" and i.name not in NOT_HELD)
    eval_loss, eval_how = _eval_loss_bytes(topology, setup, T, V, H)
    route_fwd = _grouped_nf4_route_forward_bytes(topology, setup, T, routes)
    eval_total = held + max(eval_loss, layer + route_fwd)
    items.append(FootprintItem("held-out evaluation, above the training step", "device", max(0, eval_total - train_total),
                               "heuristic",
                               f"a no-grad forward of one {T}-token micro-batch with labels: {held / 1e9:.2f} GB held "
                               f"(no gradients) + max({eval_how}, one layer's working set = {layer / 1e9:.2f} GB"
                               + (f" + its GEMM route's transient {route_fwd / 1e9:.2f} GB" if route_fwd else "") + ") = "
                               f"{eval_total / 1e9:.2f} GB against the training step's {train_total / 1e9:.2f} GB"))
    if attn is not None and attn.layers < n_layers:
        unmodelled.append(f"{n_layers - attn.layers} of {n_layers} layers mix tokens without q/k/v attention "
                          "(state-space, convolution or linear attention): their recompute working set")
    if setup.expert_kernel == "grouped_nf4" and not topology.architecture and _loss_family(topology) is None:
        unmodelled.append(f"the LM loss branch: the config names no architecture and its model_type {topology.model_type!r} "
                          "is not in chunked_lm_loss.SUPPORTED, so whether the run chunks its loss cannot be told; priced "
                          "the stock loss (the larger)")
    if card is None:
        unmodelled += ["CUDA context, Triton's scratch, cuBLAS workspaces past CUBLAS_WORKSPACE_CONFIG=:4096:8 or on more "
                       "threads or streams, and the caching allocator's block rounding and fragmentation (the caller's to add; "
                       "lane TPEAK read 0.43-0.59 % of the allocated peak as rounding)"]
    else:
        unmodelled += ["CUDA context, Triton's scratch, cuBLAS workspaces on more threads or streams than the two priced, "
                       + ("torch._grouped_mm's argument buffers and CUTLASS workspace past the small-allocations item, "
                          if "grouped_mm" in routes else "")
                       + "and the caching allocator's block rounding and fragmentation (the caller's to add; lane TPEAK read "
                       "0.43-0.59 % of the allocated peak as rounding)"]
    unmodelled += ["load-time transients (the streaming loader's per-tensor quantize; host page cache)"]
    grads = lora_numel * ab + attn_lora * aab
    if sizes:
        # What a micro-batch leaves on the device while the others run (by its tokens), and the layer that backward prefetch stages beside the
        # current one.
        m, tokens = len(sizes), sum(sizes)
        saved = tokens * (boundaries + min(setup.keep_moe_layers or 0, len(topology.expert_stacks)) * keep_bytes_per_layer) // T
        second = slab_max_layer if setup.expert_residency == "host" else 0
        stock = sum(i.bytes for i in items if i.where == "device")
        # In a layer's backward: every length and every group is asked, since a shorter one can need more than the longest. All losses go
        # backward first, so each micro-batch's last-hidden gradient waits beside the layer inputs. A layer frees the inputs it used and
        # leaves its adapters' gradients: the most is at the first layer or at the last.
        base = held + max(grads, 2 * H * tokens) + saved + second
        chunks = {t: chunk_of(t) for t in sizes}
        # Each at the routes of its own length: a group's calls are longer than any of its micro-batches', and may decode their weights once.
        alone = {t: _pass_bytes(topology, setup, t, c, *_card_routes(topology, setup, card, t)[:2])[0] for t, c in chunks.items()}
        pooled = {t: _pass_bytes(topology, setup, t, None, *_card_routes(topology, setup, card, t)[:2], loss=False)[0]
                  for t in {sum(sizes[i:i + g]) for i in range(0, m, g)}}
        # Before it, with no gradient yet: each micro-batch's last hidden state, the final norm's fp32 copy of it, and its loss's own: the
        # log-probabilities, or for a chunked loss the rows it gathered. The last loss's other buffers stand beside them.
        whole = sum(t for t in sizes if not chunks[t])
        kept = whole * (6 * H + 4 * V) + (tokens - whole) * 8 * H
        last = max(min(t, c) * V * LOGITS_LOSS_BYTES if c else t * V * (LOGITS_LOSS_BYTES - 4) for t, c in chunks.items())
        bounds = {"each alone": base + max(alone.values()), "every loss at once": held + saved + kept + last}
        if g > 1:
            bounds[f"{g} pooled"] = base + max(pooled.values())
        binds = max(bounds, key=bounds.get)
        items.append(FootprintItem("layer-major accumulation, above one micro-batch", "device", max(0, bounds[binds] - stock), "heuristic",
                                   f"{m} micro-batches a step, moe_group {g}: " + ", ".join(f"{k} {b / 1e9:.2f} GB" for k, b in bounds.items())
                                   + f" on the device; the largest is '{binds}'"
                                   + ("; every loss in chunks, for what they would hold together" if in_chunks else "")))
        # A step stages each layer at most twice, whatever the number of micro-batches (the link item is per micro-batch).
        items = [replace(i, bytes=-(-i.bytes // m), detail=i.detail + f" Layer-major: once per step, shared by its {m} micro-batches.")
                 if i.where == "link" else i for i in items]
    # Where a shorter micro-batch can need more than the priced one: said for the stock loop, and for a step given as a count.
    from .engines.chunked_lm_loss import chunked_lm_loss_min_bytes

    shorter = []
    if chunk and chunked_lm_loss_min_bytes() is not None:
        shorter.append("E4B_CHUNKED_LM_LOSS=auto may leave their losses whole, and those keep their log-probabilities")
    if _grouped_nf4_backward(topology, setup, T, 0)[0] and grouped_nf4_bucketed(top_k=topology.top_k, tokens=g * T):
        shorter.append(f"one of fewer than {GNF4_PAD_BUCKETS_MIN_ROWS:,} routed rows (tokens x top_k, a group's together) is padded to its widest expert")
    if shorter and (fixed_length and not sizes or len(sizes) > 1 and len(set(sizes)) == 1):
        what, how = ("a layer-major step with ", "it by its token counts (layer_major_microbatches=[...])") if sizes else ("", "each length a run will have")
        unmodelled.append(f"{what}micro-batches shorter than {T} tokens, which can need more: " + "; ".join(shorter) + f". Price {how}")
    copy = optimizer_copy_bytes
    if copy is None:
        copy = grads if optimizer in FOREACH_COPY else 0                            # a gradient is as large as its adapter
    # The optimizer's step: no activations, but the gradients, its copy, and the logits a stock loop still holds.
    caller = 0 if chunk or sizes or not setup.output_kept else T * V * 2
    above = held + grads + copy + caller - sum(i.bytes for i in items if i.where == "device")
    if above > 0:
        items.append(FootprintItem("optimizer step, above the rest", "device", above, "heuristic",
                                   f"{held / 1e9:.2f} GB held + gradients {grads / 1e9:.2f} GB + the temporary of {optimizer}'s largest parameter "
                                   f"group {copy / 1e9:.2f} GB" + (f" + the caller's logits {caller / 1e9:.2f} GB" if caller else "")))
    if not sizes and not fixed_length:
        own = sum(i.bytes for i in items if i.where == "device")
        rules = _lengths_below_a_rule(topology, setup, T, V)
        lengths = [(estimate_qlora_footprint(
            topology, setup, tokens_per_microbatch=t, optimizer=optimizer, compute_capability=compute_capability, torch_version=torch_version,
            card_bytes=card_bytes, optimizer_copy_bytes=optimizer_copy_bytes, fixed_length=True).device_bytes, f"at {t:,}", how)
            for t, how in rules]
        # Between two rules a longer micro-batch keeps fewer layers, so the ends of those stretches say whether any length has to leave some out.
        if setup.keep_layers_under_gb is not None and min(
                n_keep, *(kept_layers(topology, setup, t, always, card=card)[0] for t, _ in rules), n_layers) < n_layers:
            lengths.append((int(setup.keep_layers_under_gb * 1e9 / (1 + ALLOCATOR_ROUNDING)), "at a length that fills the limit",
                            "the kept layers take all that the limit leaves"))
        most, at, why = max(lengths, default=(0, "", ""))
        if most > own:
            items.append(FootprintItem("a shorter micro-batch, above the longest", "device", most - own, "heuristic",
                                       f"up to {T:,} tokens the most is {at}: {most / 1e9:.2f} GB, against {own / 1e9:.2f} at {T:,}. There "
                                       f"{why}. fixed_length=True prices {T:,} alone, for rows that all have that length"))
    return Footprint(items=tuple(items), unmodelled=tuple(unmodelled))


def _lengths_below_a_rule(topology, setup: QLoRASetup, tokens: int, vocab: int) -> list:
    """``[(length, what holds there)]``: the longest micro-batch below each size rule that ``tokens`` has passed. The price rises with the
    tokens except where such a rule sets in and lowers it, so the most expensive length up to ``tokens`` is ``tokens`` or one of these."""
    out, k = [], topology.top_k or 0
    if _grouped_nf4_backward(topology, setup, tokens, 0)[0] and grouped_nf4_bucketed(top_k=k, tokens=tokens):
        out.append(((GNF4_PAD_BUCKETS_MIN_ROWS - 1) // k,
                    f"a call has fewer than {GNF4_PAD_BUCKETS_MIN_ROWS:,} routed rows (tokens x top_k) and every expert is padded to the widest one"))
    if _loss_chunk(topology, setup, tokens, vocab):
        from .engines.chunked_lm_loss import chunked_lm_loss_min_bytes

        out.append((((chunked_lm_loss_min_bytes() or 0) - 1) // (vocab * 4), "E4B_CHUNKED_LM_LOSS=auto leaves the loss whole"))
    if _eval_loss_bytes(topology, setup, tokens, vocab, 0)[1].startswith("the chunked loss"):    # its own gate, whatever the training switch says
        from .engines.chunked_lm_loss import EVAL_MIN_LOGITS_BYTES

        out.append(((EVAL_MIN_LOGITS_BYTES - 1) // (vocab * 4), "a held-out evaluation leaves its loss whole"))
    return [(t, " and ".join(how for u, how in out if u == t)) for t in sorted({t for t, _ in out if t > 0})]


@dataclass
class PreparedQLoRA:
    model: object
    trainable: list
    #: what was actually engaged, for a receipt: counts the setup implies, and every accelerated path asserted
    report: dict = field(default_factory=dict)


def vocab_width_refusal(topology, model) -> str | None:
    """Why ``model``'s LM head is not the vocabulary width ``topology`` was priced at, or ``None`` when they agree.

    The plan's loss terms (:func:`_loss_chunk`, :func:`_eval_loss_bytes`) read ``topology.vocab_size``; the chunked loss's
    run-time gate reads ``lm_head.out_features``. A head resized after the topology was described (``resize_token_embeddings``)
    would let the two pick different loss branches near the gate, so a mismatch is refused by name, never picked silently."""
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    width = getattr(head, "out_features", None)
    if width is None:
        return None                                    # no linear head to read; the chunked loss refuses such a model itself
    if int(width) != int(topology.vocab_size):
        return (f"the plan priced a {topology.vocab_size}-wide vocabulary but the model's lm_head is {int(width)} wide (resized after "
                "the topology was described?); describe the model as it will train, so the plan and the chunked loss's gate read "
                "one width")
    return None


def prepare_qlora_training(model_id, setup: QLoRASetup, *, device="cuda", revision=None, optimizer: str = "adamw") -> PreparedQLoRA:
    """Load ``model_id`` and build ``setup`` on it: the documented fast path as one call.

    Order: :func:`~experts4bit_qlora.load_moe_4bit_streaming` (experts quantized on the way in; host-resident
    when ``expert_residency="host"``), the optional NF4 attention store, gradient checkpointing, attention LoRA,
    then :func:`~experts4bit_qlora.enable_fast_train` for ``expert_kernel="grouped_nf4"``. Every requested
    accelerated path must engage or this raises ``RuntimeError`` -- never a silent fallback. Returns the model,
    the trainable parameters (every LoRA tensor; nothing else requires grad) and a report of what engaged.
    Refuses (``ValueError``) a setup :func:`setup_refusals` rejects for this model, before loading anything, and a loaded
    model whose LM head is not the width the setup was priced at (:func:`vocab_width_refusal`), before any engine is enabled.
    ``optimizer`` (a key of :data:`OPTIMIZERS`) is read for ``keep_layers_under_gb`` only: its state takes part of the room.
    :func:`build_optimizer` builds it.
    """
    from .arch.topology import describe_moe
    from .loader import load_moe_4bit_streaming
    from .lora import (ExpertsLoRA, LoRALinear, add_attention_lora, quantize_attention_projections_4bit,
                       refuse_expert_adapter_design)

    refuse_expert_adapter_design("prepare_qlora_training")    # E4B_EXPERT_ADAPTER: the adapter manifest cannot say it
    topology = describe_moe(model_id, revision=revision)
    refusals = setup_refusals(topology, setup)
    if refusals:
        raise ValueError("QLoRASetup refused for this model: " + "; ".join(refusals))
    host = setup.expert_residency == "host"
    model, config = load_moe_4bit_streaming(model_id, device, torch.bfloat16, setup.r, setup.alpha, offload=host,
                                            pin=setup.pin, quant_type=setup.quant_type, revision=revision,
                                            blocksize=setup.blocksize,
                                            expert_adapters=setup.train_experts or setup.quant_type != "nf4")
    why = vocab_width_refusal(topology, model)
    if why:
        raise ValueError("QLoRASetup refused for this model: " + why)
    if not host:
        model.to(device)
    report = {"setup": setup.to_dict(), "commit": getattr(config, "_commit_hash", None)}
    if setup.attn_4bit:
        report["attn_4bit_projections"] = quantize_attention_projections_4bit(model)
        if not report["attn_4bit_projections"]:
            raise RuntimeError("attn_4bit: no attention projection was converted")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    dtype = _DTYPES[setup.adapter_dtype]
    if setup.train_attention:
        report["attention_lora_projections"] = add_attention_lora(model, setup.r, setup.alpha,
                                                                  _DTYPES[_attention_adapter_dtype(setup)])
    if setup.train_experts and dtype != torch.bfloat16:
        for mod in model.modules():
            if isinstance(mod, ExpertsLoRA):
                for n, p in mod.named_parameters(recurse=False):
                    if "lora" in n:
                        p.data = p.data.to(dtype)
    if setup.expert_kernel == "grouped_nf4":
        from .engines.fast import enable_fast_train
        from .engines.rope_train import fused_rope_modules

        from .engines.moe_keep import moe_keep_layers_requested

        # enable_fast_train also reads E4B_MOE_KEEP_LAYERS; say so if the environment set it behind the setup
        report["env_moe_keep_layers"] = moe_keep_layers_requested()
        n = enable_fast_train(model, dgrad=setup.dgrad)
        if n == 0:
            raise RuntimeError("expert_kernel='grouped_nf4': enable_fast_train patched 0 modules "
                               "(is grouped-nf4-gemm installed?)")
        report.update(fused_expert_modules=n, dgrad=setup.dgrad, fused_rope=fused_rope_modules(model),
                      fused_rmsnorm=sum(getattr(m, "_e4b_rmsnorm_train", False) for m in model.modules()))
        try:
            import nf4_route

            report["train_gemm_route"] = nf4_route.train_gemm_route(torch.device(device))
        except ImportError:
            report["train_gemm_route"] = "fused (grouped-nf4-gemm without nf4_route)"
        if setup.keep_moe_layers:
            from .engines.moe_keep import keep_moe_activations

            report["kept_moe_layers"] = keep_moe_activations(model, setup.keep_moe_layers)
    # backend-adapter/2's resolved facts, read AFTER enable_fast_train has resolved the absmax form and fused q/k/v
    # (adapter_schema.resolved_training_facts); without the grouped kernel neither ran, so no stale record is read
    from .adapter_schema import resolved_training_facts

    if setup.expert_kernel == "grouped_nf4":
        from .engines.fast import FAST_TRAIN_STATS
        from .engines.train_qkv_fuse import TRAIN_QKV_STATS

        report.update(resolved_training_facts(model, setup, fast_stats=FAST_TRAIN_STATS, qkv_stats=TRAIN_QKV_STATS))
    else:
        report.update(resolved_training_facts(model, setup, fast_stats=None, qkv_stats=None))
    trainable = []
    for mod in model.modules():
        if isinstance(mod, (ExpertsLoRA, LoRALinear)):
            for n, p in mod.named_parameters(recurse=False):
                if "lora" in n and (setup.train_attention if isinstance(mod, LoRALinear) else setup.train_experts):
                    trainable.append(p)
    keep = {id(p) for p in trainable}
    for p in model.parameters():
        p.requires_grad_(id(p) in keep)
    report["trainable_numel"] = sum(p.numel() for p in trainable)
    if setup.keep_layers_under_gb is not None:
        from .engines.keep_layers import keep_layers_under

        report["kept_layers"] = keep_layers_under(model, setup.keep_layers_under_gb, setup, topology=topology, optimizer=optimizer).report()
    return PreparedQLoRA(model=model, trainable=trainable, report=report)
