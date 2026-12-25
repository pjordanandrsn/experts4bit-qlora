"""Optional CPU-offloading of the frozen 4-bit expert weights.

When enabled (``OFFLOAD_EXPERTS=1``), each :class:`Experts4bit` base keeps its four big tensors —
the packed 4-bit ``gate_up_proj`` / ``down_proj`` weights and their ``gate_up_absmax`` /
``down_absmax`` scales — in **pinned CPU RAM** instead of on the GPU. A forward *pre*-hook on the
enclosing :class:`~experts4bit_qlora.lora.ExpertsLoRA` copies that layer's experts onto the GPU just
before its experts forward, and a forward *post*-hook drops the GPU copy right after. Because
training uses gradient checkpointing (``use_reentrant=False``), each decoder layer's forward is
recomputed in the backward pass — the *same* pre-hook re-stages the experts for the recompute.
The post-hook **does not evict during a backward** (see ``_evict_post_hook``); eviction there is
driven by a single-resident-slot policy — staging a layer first evicts the previously-staged one.
So only **one layer's** experts are GPU-resident at any instant, in forward and backward alike.

    This module previously asserted that PyTorch stops the recompute *early*, as soon as the saved
    tensors are regenerated, so the post-hook could never fire on a recompute. **That is false.**
    Whether the recompute reaches the post-hook depends on where the checkpointed region's last
    needed tensor is produced — an architecture detail. Measured on a 2-layer Gemma-4 under
    ``offload=True`` + ``use_reentrant=False``: forward 2 calls / 2 stage / 2 evict, backward
    1 call / 1 stage / **1 evict**, then the re-dequant read a 0-element placeholder. OLMoE,
    Qwen3-MoE and GraniteMoe stop early and never exposed it, which is why the assumption survived.
    ``tests/test_offload.py`` now pins the behaviour with a pure-torch region that uses the module's
    output twice, forcing the recompute past it, with no model architecture involved.

This lets a fused-MoE whose 4-bit experts exceed VRAM (Qwen3-30B-A3B ~15 GB, Gemma-4-26B-A4B
~13 GB) QLoRA-train on a 12 GB card, at the cost of one host->device expert transfer per layer per
pass (a memory-for-compute trade — see ``docs/METHODOLOGY.md`` §11).

Why this is correct (and why the hook goes on ``ExpertsLoRA``, not ``ExpertsNbit``):

* ``ExpertsLoRA.forward`` never calls ``base.forward()``; it reads ``base.gate_up_proj`` etc.
  directly and calls ``base._project(...)``. A pre-hook on the base would never fire in training,
  so the hook must sit on the module whose ``__call__`` actually runs — ``ExpertsLoRA``.
* ``ExpertsNbit._project`` runs its projection through :class:`_FrozenLinearRecomputeBackward`,
  which **re-dequantizes the packed weight in backward** (it saves only the tiny packed buffers,
  not the full dequantized expert — the training-memory win). So backward *does* read the packed
  weight, and eviction is safe only where the weight is guaranteed resident at backward time.

  **Invariant: offload requires gradient checkpointing (``use_reentrant=False``), which the trainer
  always enables.** Under checkpointing, each decoder layer's forward is recomputed in backward;
  the pre-hook re-stages that layer's experts for the recompute, and the recompute Function's
  backward (the re-dequant) runs *within that layer's backward segment* — while the layer is still
  the single GPU-resident one, because nothing evicts it in between: the next layer to recompute
  has not staged yet, and the post-hook is a no-op inside a backward. So the
  backward re-dequant always reads a staged weight. (Without checkpointing, the post-hook would
  evict a layer right after its initial forward and the plain backward's re-dequant would read the
  evicted placeholder — so **non-checkpointed offload training is unsupported**. It cannot corrupt
  gradients silently: the read hits a 0-element placeholder and
  :class:`~experts4bit_qlora._vendor.experts._FrozenLinearRecomputeBackward` raises a pointed
  error naming this invariant. The shipped trainer always enables checkpointing.) The
  initial-forward post-hook evict remains safe because the weight is re-staged on the recompute
  before it is next needed.

  The eviction hazard is purely a *backward* construct: under ``no_grad`` there is no autograd tape
  and nothing re-reads a packed weight after its projection ran, so the inference-only GEMV route
  (``ExpertsLoRA._use_infer_gemv``) is exempt and safe under offload.

The tiny NF4 ``code`` buffer and the trainable LoRA adapters stay GPU-resident throughout.

Choosing a staging policy for inference — read this before reaching for prefetch:

Two policies exist and they are **mutually exclusive**. Measured on Qwen3-235B-A22B
(E=128, top_k=8, 94 layers) over a 22.5 GB/s pinned link:

===========================  ==========  =========================================
policy                       s/token     what it does
===========================  ==========  =========================================
bulk (default)                    5.57    copies a layer's WHOLE expert stack
bulk + prefetch                   5.14    same bytes, overlapped with compute
``enable_routed_staging``         0.93    copies only the experts that routed
routed + ``enable_fast``          0.71    ...and fuses the per-expert loop
===========================  ==========  =========================================

**Routed staging is the recommended policy for streamed inference** and is worth
**5.95x**. The reason is that bulk staging moves ``E/top_k`` = **16x** the bytes the
routing actually needs, so overlapping that traffic (prefetch, worth 1.11x) is
optimizing the wrong term. Routed staging is **bit-identical** to bulk — verified
on the real 235B and at flagship per-layer shape — so it is a pure win where it
applies.

It is off by default because it changes what crosses the link, and because it
**cannot be combined with prefetch**: layer ``L+1``'s routing is decided by a router
reading layer ``L``'s output, so there is nothing to prefetch. That exclusion is
structural, not a tuning preference, and :func:`enable_routed_staging` raises
rather than silently degrading. Prefill falls back to bulk automatically. Training from
pinned host memory never takes this policy; it has its own (next paragraph).

Training: a training forward copies only the rows its tokens were routed to when
``enable_fast_train(dgrad=True)`` runs on pinned host memory with uncompressed scales
(:meth:`_ExpertOffload._require_exact`; ``E4B_TRAIN_EXACT_ROWS=0`` turns it off). The rows are
known from the fused dispatch, after the pre-hook, and every backward read checks them again.
Any other training forward copies the whole layer, ``layer_major_step``'s among them. The log
says once per process which of the two ran and why (:meth:`_ExpertOffload._whole_layer_reason`).

Inference (``no_grad``) prefetch — :func:`enable_inference_prefetch`:

At decode there is no backward and no gradient-checkpoint recompute, so the staging schedule is
fully deterministic: layers run in order, and a layer's *entire* expert stack moves together
(layer-granular staging means no expert-choice prediction is needed, unlike expert-granular
prefetch systems). That makes double-buffering trivial: when layer ``L``'s pre-hook runs, it kicks
off layer ``L+1``'s H2D copy on a dedicated side stream, so the transfer overlaps ``L``'s compute
instead of serializing in front of ``L+1``. The links are circular — the last MoE layer prefetches
the first, which is exactly the next token's first need at decode. Residency is bounded at **two**
layers (the computing one + the one in flight): the post-hook still evicts each layer right after
its forward. Training forwards keep the single-slot synchronous path (whole layers or exact
rows) — the pre-hook requires both ``no_grad`` *and* the module in eval mode before taking the prefetch policy (reentrant gradient
checkpointing runs the initial *training* forward under ``no_grad``, so grad mode alone would
misclassify it), and a training staging sweeps out any prefetch leftovers.

Backward prefetch in training (``E4B_BACKWARD_PREFETCH``; on by default in ``layer_major_step``, ``0`` turns it off) -- :meth:`_ExpertOffload._stage_bpf`:

With the flag on, training copies whole layers. Without it a training stage copies synchronously on the compute stream, so
in a checkpointed backward each layer's recompute first waits for its own copy. The layers' order in a backward is fixed (the reverse of
the forward's, for the stock loop and ``layer_major_step`` at any ``moe_group``), so the next layer's experts are known
without any router output. With the flag on, a backward learns that order (handle A staged, then B, in the same
backward: A's next is B), and from then on staging layer L in a backward also starts L's next layer's copy on the side
stream, overlapping L's recompute and backward. Its destinations are allocated on the compute stream (the pool every
synchronous stage uses) and the side stream waits for the compute stream's work so far before it copies, so residency is
two layers inside a backward (the computing one and the one in flight), one outside it, however far the host runs
ahead. The first backward of a process only learns. Values cannot change: the same bytes land in the same tensors, and a
copy is used only after the compute stream waits on its event. A link that does not hold costs one unused copy, evicted
when the layer actually staged is copied. :data:`BPF_STATS` counts what happened.

Stream-safety notes (why this is correct): a prefetched copy is *consumed* only after the compute
stream waits on the copy's recorded CUDA event, and the copied tensors are ``record_stream``-marked
for the compute stream so the caching allocator cannot recycle their memory under in-flight kernels
after the post-hook evict. Evicting a still-in-flight prefetch (e.g. a training step interrupting
generation) is safe because frees are stream-ordered on the tensor's *allocation* stream — the side
stream the copy runs on.
"""

from __future__ import annotations

import contextlib
import mmap
import os

import time
import warnings
import weakref

import torch

from ..util import log


def _stats_enabled() -> bool:
    """Per-copy transfer instrumentation (``E4B_OFFLOAD_STATS=1``, default off). Zero overhead and
    zero extra CUDA events on the hot path when off."""
    return os.environ.get("E4B_OFFLOAD_STATS", "0") == "1"


def _arena_enabled() -> bool:
    """Copy-consolidation (``E4B_OFFLOAD_ARENA=1``, default off): pack a layer's four homes into one
    contiguous pinned arena per dtype so staging is 1-2 ``copy_``s instead of 4. Correctness is
    identical (same bytes land in the same per-tensor views); only the number of H2D copies changes."""
    return os.environ.get("E4B_OFFLOAD_ARENA", "0") == "1"


class _OffloadStats:
    """Accumulates CUDA-event-bracketed copy timings, prefetch stall/slack, and cold-miss counts for
    :func:`offload_stats_report`. Events are recorded on the stream that carries each copy and are
    reduced with a single ``synchronize()`` at report time — never in the hot path (a sync there
    would perturb the very overlap being measured)."""

    def __init__(self):
        #: Wall-clock start of the measurement window. `reset_offload_stats()`
        #: drops the object, so the next stage recreates it and restarts the
        #: clock -- which is what makes a wall-based rate well defined.
        self.t0 = time.perf_counter()
        self.copies = []  # (start_evt, end_evt, nbytes, ncopies, policy)
        self.stalls = []  # (wait_marker_evt, copy_end_evt) — reduced to stall(+)/slack(-) at report
        self.cold_misses = 0

    def record_copy(self, start, end, nbytes, ncopies, policy):
        self.copies.append((start, end, nbytes, ncopies, policy))

    def record_stall(self, wait_marker, copy_end):
        self.stalls.append((wait_marker, copy_end))


_STATS: "_OffloadStats | None" = None


def _stats() -> _OffloadStats:
    global _STATS
    if _STATS is None:
        _STATS = _OffloadStats()
    return _STATS


def reset_offload_stats() -> None:
    """Drop accumulated stats (and their retained CUDA events). Called at the start of a timed
    region so a warmup pass doesn't pollute the measured numbers."""
    global _STATS
    _STATS = None


# 0-element GPU placeholders that an evicted base's parameters/buffers point at, shared across all
# offloaded layers (reads never mutate them, so sharing is safe) and cached per (device, dtype) —
# quantized schemes evict to uint8/float32, passthrough schemes to their storage dtype, so an
# evicted module's tensors keep honest dtypes. Keeping the real "home" data OFF the module — only
# these placeholders are registered while evicted — means ``model.to(device)`` never drags the big
# expert tensors to the GPU. ``state_dict()`` substitutes the CPU homes for the placeholders via a
# post-hook (see ``_install_state_dict_hook``) so a full-model save stays *correct* — a naive
# placeholder state_dict would silently serialize a model with no expert weights — while
# adapter-only saves (key-filtered) remain exactly as cheap.
_PLACEHOLDERS: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _slab_enabled() -> bool:
    """Exact-size pinning (``E4B_OFFLOAD_PIN_SLAB=1``, default off): a layer's homes share one exact-size, page-aligned pageable
    buffer, pinned in place with ``cudaHostRegister`` (:class:`_PinnedSlab`). torch's pinned allocator rounds every request up to a
    power of two, so pinning the four homes separately costs up to 1.33x their bytes (Qwen3, Mixtral 8x22B) and more on some
    families; the slab costs their bytes plus at most a page and the alignment. Staging is unchanged: the homes are views, copied
    as before. Not combinable with ``E4B_OFFLOAD_ARENA`` (whose per-dtype arenas round up to 1.78x on those families)."""
    return os.environ.get("E4B_OFFLOAD_PIN_SLAB", "0") == "1"


#: Offset alignment of each home inside a slab, in bytes: a multiple of every element size and of what the copy engines prefer.
_SLAB_ALIGN = 512

#: The slabs registered with ``cudaHostRegister`` and not yet unregistered: base address -> (bytes, whether the device reads them
#: at their host address). Read by :func:`_is_pinned`, :func:`_slab_of` and the leak tests. torch's ``Tensor.is_pinned`` answers
#: False for registered memory: it knows only its own allocator's blocks.
_REGISTERED: dict = {}


def _cudart():
    """The CUDA runtime bindings (``torch.cuda.cudart()``). One seam, so CPU tests can stand in for registration."""
    return torch.cuda.cudart()


def _rc(rc) -> int:
    return int(getattr(rc, "value", rc))


#: ``cudaHostRegisterPortable | cudaHostRegisterMapped``: the pages count as pinned in every CUDA context, and are mapped into the
#: device's address space, so a kernel may read them in place (the pipelined engine's gather does, at the host address).
_HOST_REGISTER_FLAGS = 3


def _host_device_pointer(ptr: int) -> "tuple[int | None, str | None]":
    """``(device address, which library answered)`` for registered host memory, or ``(None, None)``. The driver API first
    (``libcuda.so.1``'s ``cuMemHostGetDevicePointer_v2``: one soname across CUDA versions), then the runtime's
    ``cudaHostGetDevicePointer`` under any soname a torch build may load. One seam, so CPU tests can stand in for it."""
    import ctypes
    try:
        fn = ctypes.CDLL("libcuda.so.1").cuMemHostGetDevicePointer_v2
        d = ctypes.c_uint64()
        if fn(ctypes.byref(d), ctypes.c_void_p(ptr), ctypes.c_uint(0)) == 0 and d.value:
            return int(d.value), "libcuda.so.1:cuMemHostGetDevicePointer_v2"
    except (OSError, AttributeError):
        pass
    for name in (None, "libcudart.so.13", "libcudart.so.12", "libcudart.so"):
        try:
            fn = ctypes.CDLL(name).cudaHostGetDevicePointer
        except (OSError, AttributeError):
            continue
        dptr = ctypes.c_void_p()
        if fn(ctypes.byref(dptr), ctypes.c_void_p(ptr), ctypes.c_uint(0)) == 0 and dptr.value:
            return int(dptr.value), f"{name or 'process'}:cudaHostGetDevicePointer"
    return None, None


def _unregister_slab(ptr: int, backing: torch.Tensor) -> None:
    """Unregister a slab's pages, THEN drop its memory. ``backing`` is held by this call's own arguments until it returns, so the
    pages are never freed while still registered; every initialized device is synchronized first, so no non_blocking copy from
    the slab is still in flight. Idempotent: :class:`weakref.finalize` runs it at most once (and not at interpreter exit)."""
    if ptr in _REGISTERED:
        del _REGISTERED[ptr]
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            for d in range(torch.cuda.device_count()):
                torch.cuda.synchronize(d)
        _cudart().cudaHostUnregister(ptr)
    del backing


class _PinnedSlab:
    """One layer's homes in a single exact-size, page-aligned pageable buffer, pinned in place with one ``cudaHostRegister`` (so
    torch's power-of-two rounding of pinned requests never applies). The pages are unregistered before the buffer can be freed:
    on :meth:`release`, or when the slab is collected. Raises if registration fails; nothing stays registered then."""

    def __init__(self, nbytes: int):
        page = mmap.PAGESIZE
        size = max(page, -(-nbytes // page) * page)
        raw = torch.empty(size + page, dtype=torch.uint8)
        shift = (-raw.data_ptr()) % page
        self.tensor = raw[shift: shift + size]
        self.nbytes = size
        self.ptr = self.tensor.data_ptr()
        rc = _rc(_cudart().cudaHostRegister(self.ptr, size, _HOST_REGISTER_FLAGS))
        if rc != 0:
            raise RuntimeError(f"cudaHostRegister of a {size}-byte slab failed (cudaError {rc})")
        # Whether a kernel may dereference the host address itself (UVA with a mapped registration gives the same address). If the
        # runtime answers otherwise, or not at all, consumers that read in place must refuse rather than copy (see pipelined.py).
        dptr, self.device_pointer_via = _host_device_pointer(self.ptr)
        self.device_readable = dptr == self.ptr
        _REGISTERED[self.ptr] = (size, self.device_readable)
        self._finalizer = weakref.finalize(self, _unregister_slab, self.ptr, raw)
        self._finalizer.atexit = False     # at exit the runtime may already be gone; the OS takes the pages back

    def release(self) -> None:
        """Unregister now (idempotent); the memory goes when the last view of it does."""
        self._finalizer()


def _placeholder(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    ph = _PLACEHOLDERS.get((device, dtype))
    if ph is None:
        ph = torch.empty(0, dtype=dtype, device=device)
        _PLACEHOLDERS[(device, dtype)] = ph
    return ph


def _is_pinned(t: torch.Tensor) -> bool:
    """Whether ``t`` is in pinned memory (so ``non_blocking`` H2D is truly async). Robust on hosts
    where ``is_pinned`` is unavailable/raises without CUDA. A view into a live registered slab
    (``E4B_OFFLOAD_PIN_SLAB``) counts: its pages are page-locked, though torch's ``is_pinned``
    reports only its own allocator's blocks."""
    try:
        if t.is_pinned():
            return True
    except Exception:
        pass
    return _slab_of(t) is not None


def _slab_of(t: torch.Tensor) -> "tuple[int, int, bool] | None":
    """``(base, bytes, device_readable)`` of the live registered slab holding ``t``, or None."""
    if not _REGISTERED or t.device.type != "cpu" or not t.numel():
        return None
    ptr = t.data_ptr()
    for base, (n, readable) in _REGISTERED.items():
        if base <= ptr < base + n:
            return base, n, readable
    return None


def _device_readable_in_place(t: torch.Tensor) -> bool:
    """Whether a kernel may read ``t`` at its host address: torch-pinned memory (``cudaHostAlloc`` under unified addressing is
    mapped), or a live slab whose registration the device reads at the same address."""
    s = _slab_of(t)
    if s is not None:
        return s[2]
    try:
        return bool(t.is_pinned())
    except Exception:
        return False


# Probed once: ``-1`` outside a backward, a task id >= 0 inside one (including inside a
# gradient-checkpoint recompute, which the autograd engine drives). Private API, so it is probed
# rather than assumed; if a build lacks it, ``_in_backward`` reports False and eviction reverts to
# the unconditional pre-fix behaviour. Under a reentrant checkpoint (``enable_fast_train``'s default) the
# recompute always reaches the post-hook, so that build would evict every layer mid-backward and
# ``_FrozenLinearRecomputeBackward`` would raise its pointed error: loud, never a wrong gradient.
_GRAPH_TASK_ID = getattr(torch._C, "_current_graph_task_id", None)
if _GRAPH_TASK_ID is not None:
    try:
        _GRAPH_TASK_ID = None if _GRAPH_TASK_ID() != -1 else _GRAPH_TASK_ID
    except Exception:
        _GRAPH_TASK_ID = None


def _in_backward() -> bool:
    """Whether the caller is running inside a backward pass (or a recompute the engine drives)."""
    if _GRAPH_TASK_ID is None:
        return False
    try:
        return _GRAPH_TASK_ID() != -1
    except Exception:
        return False


# One side stream per device for prefetch H2D copies, so a transfer can overlap the compute
# stream's kernels instead of serializing in front of them. (With pageable homes — pin=False or a
# failed pin_memory — the copy still lands correctly via stream ordering; it just blocks the host
# thread, so the overlap benefit is lost.)
_PREFETCH_STREAMS: dict[torch.device, "torch.cuda.Stream"] = {}


def _prefetch_stream(device: torch.device) -> "torch.cuda.Stream":
    s = _PREFETCH_STREAMS.get(device)
    if s is None:
        s = torch.cuda.Stream(device=device)
        _PREFETCH_STREAMS[device] = s
    return s


# ------------------------------------------------------------------------------------------------ backward prefetch --
#: The switch for backward prefetch ("BPF"). Read at every training ``stage()``, so a process can turn it on and off
#: between steps (:func:`flag_state`): unset or empty is the default, on inside a ``layer_major_step`` whose experts are
#: offloaded and off elsewhere (since lanes BIX, #2303, and BXS, #2307); ``1`` / ``true`` / ``on`` / ``yes``: on
#: everywhere; ``0`` / ``false`` / ``off`` / ``no``: off, the path as it was, call for call.
BPF_ENV = "E4B_BACKWARD_PREFETCH"

#: Backward-prefetch counters, cumulative over the process (:func:`reset_backward_prefetch_stats` zeroes them).
#: ``linked``: links learned (a backward staged handle B right after handle A, so A's next is B);
#: ``issued``: next-layer copies started on the side stream; ``consumed``: issued copies a stage() then used, split by
#: ``Event.query()`` (never a host wait) into ``ready`` and ``in_flight``: whether the copy had finished when the HOST
#: staged its layer. That is a host-time snapshot, not the device's wait: with no host read in the backward the host runs
#: ahead, and a copy still in flight then may finish long before the device needs it. The device's wait is the prefetch
#: stall and slack that ``E4B_OFFLOAD_STATS=1`` records. ``unused``: issued copies evicted without being used (a link that
#: did not hold);
#: ``backward_sync``: synchronous copies made inside a backward with the flag on (the first layer of each backward,
#: and every layer of a backward that is still learning its links).
BPF_STATS = {"linked": 0, "issued": 0, "consumed": 0, "ready": 0, "in_flight": 0, "unused": 0, "backward_sync": 0}

#: The values a default-on flag reads, as the repo's other default-on flags do (``train_qkv_fuse.TRAIN_FUSE_QKV_OFF``):
#: compared stripped and lower-cased.
FLAG_OFF = frozenset({"0", "false", "off", "no"})
FLAG_ON = frozenset({"1", "true", "on", "yes"})
_FLAG_WARNED: set = set()

#: How many ``layer_major_step`` calls with offloaded experts are running (:func:`backward_prefetch_default_scope`);
#: while one is, an unset ``E4B_BACKWARD_PREFETCH`` reads as on. A plain process-global counter, not a context variable,
#: because the backward's stagings run on autograd's device thread; its ``+=`` is not atomic, which is acceptable
#: because ``layer_major_step`` is not run from two threads at once.
_BPF_DEFAULT_SCOPE = {"depth": 0}

#: What :meth:`_ExpertOffload._can_defer_exact` has logged in this process: each reason once, None for the routed rows.
_STAGING_SAID: set = set()


def flag_state(env: str) -> str:
    """A default-on flag as set in the environment: ``"on"`` (:data:`FLAG_ON`), ``"off"`` (:data:`FLAG_OFF`) or
    ``"default"`` (unset or empty). Any other value warns once per value, naming the flag and the value, and reads as
    the default."""
    v = os.environ.get(env)
    if v is None or not v.strip():
        return "default"
    s = v.strip().lower()
    if s in FLAG_ON:
        return "on"
    if s in FLAG_OFF:
        return "off"
    if (env, v) not in _FLAG_WARNED:
        _FLAG_WARNED.add((env, v))
        warnings.warn(f"{env}={v!r} is not one of {sorted(FLAG_ON)} or {sorted(FLAG_OFF)}: using the default",
                      RuntimeWarning, stacklevel=3)
    return "default"


def backward_prefetch_requested() -> bool:
    """Backward prefetch: while a backward stages a layer's experts, copy the layer that backward stages next on a side
    stream, so its copy overlaps this layer's compute. ``E4B_BACKWARD_PREFETCH`` on (:func:`flag_state`) turns it on
    everywhere; off is the path as it was, call for call (see :meth:`_ExpertOffload.stage`). The default (unset) is on
    while a :func:`backward_prefetch_default_scope` is open (``layer_major_step`` opens one when its experts are
    offloaded) and off otherwise."""
    state = flag_state(BPF_ENV)
    if state == "default":
        return _BPF_DEFAULT_SCOPE["depth"] > 0
    return state == "on"


@contextlib.contextmanager
def backward_prefetch_default_scope():
    """While open, an unset ``E4B_BACKWARD_PREFETCH`` reads as on. ``layer_major_step`` holds it for a step whose
    experts are offloaded (its forward, its first step's guards and its backward); a set value is read as before."""
    _BPF_DEFAULT_SCOPE["depth"] += 1
    try:
        yield
    finally:
        _BPF_DEFAULT_SCOPE["depth"] -= 1


def reset_backward_prefetch_stats() -> None:
    """Zero :data:`BPF_STATS` (for harnesses that measure several arms). The learned links are kept: they are the model's
    layer order, not a measurement."""
    for k in BPF_STATS:
        BPF_STATS[k] = 0


def _graph_task() -> int:
    """The running backward's graph-task id, or -1 outside a backward (or where the build cannot say)."""
    if _GRAPH_TASK_ID is None:
        return -1
    try:
        return _GRAPH_TASK_ID()
    except Exception:
        return -1


def _bpf_copy_stream(device: torch.device):
    """The stream a backward prefetch copies on: the device's prefetch side stream on CUDA. ``None`` elsewhere: the copy
    then runs inline, at the point the CUDA path would issue it (no overlap, the same bytes), which is what lets the
    linking, residency and identity tests run on a CPU-only runner."""
    return _prefetch_stream(device) if device.type == "cuda" else None


class _ExpertOffload:
    """Owns the pinned-CPU home copies of one :class:`ExpertsNbit` base's big tensors (the two
    packed projections plus, for quantized schemes, their two absmax scales — passthrough bf16/fp16
    bases have no absmax) and streams them to ``device`` for the duration of each forward /
    gradient-checkpoint recompute.

    The base's own ``gate_up_proj`` / ``down_proj`` parameters and ``gate_up_absmax`` /
    ``down_absmax`` buffers hold shared 0-element GPU placeholders while evicted, so nothing that
    walks the module tree (``.to()``, ``state_dict()``, checkpoint-save) touches the offloaded data.
    """

    _NAMES_PARAM = ("gate_up_proj", "down_proj")  # nn.Parameter (packed storage, frozen)
    _NAMES_BUFFER = ("gate_up_absmax", "down_absmax")  # float32 quantization scales (buffers);
    # registered as None on passthrough (bf16/fp16) bases — the instance tuples below skip those.

    # The single handle whose experts are currently GPU-staged. Under use_reentrant=False gradient
    # checkpointing the backward RECOMPUTE re-runs the layer forward but PyTorch stops it early (once
    # the saved tensors are regenerated), so the evict *post*-hook does NOT fire on the recompute.
    # Relying on the post-hook alone would leave every recomputed layer's experts staged through the
    # whole backward — accumulating to the full footprint offload exists to avoid. So staging a new
    # layer first evicts this previously-staged one: at most one layer is GPU-resident at any instant,
    # in forward AND backward, regardless of whether the post-hook fired.
    # Always read and written as ``_ExpertOffload._resident``, never ``type(self)._resident``:
    # assigning through a SUBCLASS would bind a second slot on that subclass, leaving the base
    # class still pointing at a handle nothing will ever evict. Two layers would then be resident
    # at once — the exact bound this single-slot policy exists to hold — and only for a model
    # mixing handle classes (host-RAM + arena-backed), which is the hardest case to notice.
    _resident = None

    # Handles staged by the *inference prefetch* policy (class-level, like _resident): at most the
    # computing layer + the prefetched next layer. A training stage() sweeps this set so leftovers
    # from a generate() (the circularly-prefetched first layer) never linger into a train step.
    _staged_now: set = set()

    # Forward hold (see hold_forward_residency): while a handle's ``_held`` is True, the evict post-hook keeps that layer
    # staged after its forward, so a layer-major driver can run every micro-batch through one staging. Per handle, set and
    # cleared by the context on exactly the handles it was given (and checked): a class-wide flag would also hold handles
    # nobody vetted, e.g. a second model's routed handle.
    _held = False

    # Whether routed-only staging may run on a GRAD-ENABLED forward. False here and for every
    # host-RAM home: their bulk path is a cheap whole-layer copy from pinned DRAM, so the
    # conservative choice costs little and needs no guard. Overridden by the NVMe-backed handle,
    # whose bulk path would read the entire layer off the device. See _stage_pre_hook.
    _routed_in_train = False

    # Only enable_fast_train can defer staging until the dispatch has the IDs.
    # The coverage belongs to this binding, not to a particular autograd graph.
    _exact_rows = None
    _defer_exact = False

    def _whole_layer_reason(self, module):
        """Why this forward must stage the whole layer, in words; None when it can wait for the routed rows."""
        from .route_plan import reuse_requested

        # A layer-major forward holds whole stacks. Its non-reentrant graph
        # reads those rows even if the recompute routes elsewhere. The hold
        # ends before backward, but this scope spans both, even with BPF off.
        if _BPF_DEFAULT_SCOPE["depth"]:
            return "a layer-major step shares each layer between its micro-batches"
        if type(self) is not _ExpertOffload or self._pool is not None or self._routed_only or self._routed_in_train:
            return "another staging policy is on"
        if not (module.training and getattr(module, "_e4b_dgrad", False)
                and getattr(module.forward, "__func__", None) is getattr(module, "_e4b_grouped_fn", False)):
            return "only enable_fast_train(dgrad=True) knows the rows before it reads them"
        if self.device.type != "cuda" or not self.pinned:
            return "it needs pinned host memory and a CUDA device"
        if self._arena_layout is not None:
            return "E4B_OFFLOAD_ARENA is on"
        if self._held:
            return "a forward hold keeps whole layers"
        if (self._bpf_pending or self._prefetch_next is not None or self.ready_event is not None or self._spec_dev is not None
                or getattr(self, "_superseded", False)):
            return "another staging policy is on"
        if not all(n in self.home and self.home[n].dtype == torch.float32 for n in ("gate_up_absmax", "down_absmax")):
            return "the scales are compressed (E4B_ABSMAX_DQ)"
        if flag_state("E4B_TRAIN_EXACT_ROWS") == "off":
            return "E4B_TRAIN_EXACT_ROWS is off"
        if backward_prefetch_requested():
            return "E4B_BACKWARD_PREFETCH copies the next layer ahead"
        if reuse_requested():
            return "E4B_ROUTE_PLAN_REUSE is on"
        if os.environ.get("E4B_DOWN_SKIP") == "1":
            return "E4B_DOWN_SKIP is on"
        if torch.cuda.is_current_stream_capturing():
            return "a CUDA graph is being captured"
        return None

    def _can_defer_exact(self, module):
        why = self._whole_layer_reason(module)
        if module.training and why not in _STAGING_SAID:
            _STAGING_SAID.add(why)
            log("expert staging in training: " + ("only the rows of the routed experts" if why is None else
                                                  f"whole layers, because {why}"))
        return why is None

    def _require_exact(self, ids):
        """Use actual grouped IDs for forward and again for every backward read."""
        if getattr(self, "_profiled_rows", None) is not None or getattr(self, "_keep_resident", None) is not None:
            raise RuntimeError("finish backward before changing expert residency")
        stream = torch.cuda.current_stream(self.device)
        if self.staged and self._exact_rows is not None and self._exact_stream == stream:
            if self._exact_rows.issuperset(ids):
                return
        if self.staged:
            self.evict()
        for other in list(_ExpertOffload._staged_now):
            other.evict()
        if _ExpertOffload._resident is not None:
            _ExpertOffload._resident.evict()
        # Merge adjacent IDs without bringing any gaps over the link. This is
        # the grouped dispatch's existing CPU list, with no second GPU sync.
        width = self.base.num_experts
        rows = frozenset(ids)
        spans = []
        for i in sorted(rows):
            if not 0 <= i < width:
                raise ValueError("expert row outside packed stack")
            if spans and i == spans[-1][1]:
                spans[-1] = (spans[-1][0], i + 1)
            else:
                spans.append((i, i + 1))
        # A coverage hit above is not a transfer. Give the layer probe and
        # the global stats the same event pair when both are enabled.
        probe = getattr(self, "_expert_probe", None)
        stats = _stats() if _stats_enabled() else None
        begin = end = None
        if stats is not None or (probe is not None and self.device.type == "cuda"):
            begin = torch.cuda.Event(enable_timing=True)
            begin.record(stream)
        dest = self._alloc_dest()
        for name, src in self.home.items():
            host, device = src.view(width, -1), dest[name].view(width, -1)
            for start, stop in spans:
                device[start:stop].copy_(host[start:stop], non_blocking=True)
        self._bind(dest)
        self._exact_rows, self._exact_stream = rows, stream
        self._last_stage_policy = "exact"
        self._last_stage_nbytes = self._stage_nbytes * len(rows) // width
        _ExpertOffload._resident = self
        if begin is not None:
            end = torch.cuda.Event(enable_timing=True)
            end.record(stream)
        if stats is not None:
            stats.record_copy(begin, end, self._last_stage_nbytes, len(spans) * len(dest), "routed")
        if probe is not None and rows:
            probe.record_copy(begin, end, self._last_stage_nbytes, "exact", rows=rows)

    def __init__(self, base, device, pin: bool = True):
        self.base = base
        self.device = torch.device(device)
        # Inference-prefetch state (see enable_inference_prefetch): the handle staged after this
        # one in forward order, and the CUDA event marking this handle's in-flight prefetch copy.
        self._prefetch_next = None
        self.ready_event = None
        # Routed-only staging (see enable_routed_staging): copy just the experts a
        # forward actually routes to instead of the layer's whole stack. Off by
        # default — it changes what crosses the link, so it is opt-in.
        self._routed_only = False
        self._routed_max = None      # above this many routed experts, bulk is cheaper
        # Which staging path last ran, and how many bytes it moved. The module's
        # own tensors cannot answer this after the fact — the post-hook evicts them
        # to 0-element placeholders as soon as the forward returns.
        self._last_stage_policy = None
        self._last_stage_nbytes = 0
        # Speculative prefetch state (see prefetch_speculative / enable_speculative_staging).
        self._spec_dev = None
        self._spec_ids = None
        self._spec_event = None
        self._spec_hits = self._spec_misses = self._spec_total = 0
        self._pool = None
        self._pool_layer = 0
        # Offload only the tensors this base actually carries: passthrough (bf16/fp16) schemes
        # register their absmax buffers as None — those stay None throughout (never swapped for a
        # placeholder), so `base.gate_up_absmax is None` remains a valid passthrough test while
        # offloaded, evicted, or staged.
        self._param_names = self._NAMES_PARAM
        self._buffer_names = tuple(n for n in self._NAMES_BUFFER if getattr(base, n, None) is not None)
        # Capture the homes as SEPARATE (pinned) CPU tensors BEFORE any placeholder swap. Capturing
        # the live Parameter object instead would alias the very tensor we later overwrite with a
        # placeholder — losing the weights. The source is on the GPU at load time, so ``.to("cpu")``
        # is a real device->host copy that decouples the home from the module.
        #
        # Arena mode (E4B_OFFLOAD_ARENA=1) packs the four homes into one contiguous pinned arena per
        # dtype; ``self.home[n]`` is then a correctly-shaped CPU *view* into its arena (so the
        # state_dict hook and any per-tensor reader see the same thing as the non-arena path), and
        # staging copies whole arenas (1-2 copies) instead of four separate tensors.
        # Slab mode (E4B_OFFLOAD_PIN_SLAB=1): the homes are views into one exact-size registered slab per layer instead of four
        # separately pinned tensors (see _slab_enabled). If registration fails, the homes are pinned per tensor as before and
        # ``slab_why`` says why. ``pin_mode`` names the path taken.
        names = self._param_names + self._buffer_names
        # Only where home building is this class's own: a subclass with other homes (the NVMe arena's meta homes) keeps its path.
        own_homes = type(self)._build_homes.__func__ is _ExpertOffload._build_homes.__func__
        self._slab, self.slab_why = None, None
        self.pin_mode = ("per-tensor" if pin else "pageable") if own_homes else None
        if pin and _slab_enabled() and own_homes:
            if _arena_enabled():
                raise ValueError("E4B_OFFLOAD_PIN_SLAB and E4B_OFFLOAD_ARENA are exclusive: set one")
            self.home, self._slab, self.slab_why = self._build_slab_homes(base, names)
            self._arena_cpu = self._arena_layout = None
            if self._slab is not None:
                self.pin_mode = "slab"
        if self._slab is None:
            self.home, self._arena_cpu, self._arena_layout = self._build_homes(base, names, pin, _arena_enabled())
        self._staged_dev = None  # arena mode: the device-side arena tensors kept alive while staged
        # True iff every home landed in pinned memory (so staging's non_blocking H2D is real); False
        # when pin=False or pin_memory fell back to pageable. Surfaced by the loader's summary log.
        self.pinned = all(_is_pinned(t) for t in self.home.values())
        # Precomputed for stats: total H2D bytes per stage, and how many copies a stage issues
        # (arena: one per dtype; non-arena: one per tensor).
        self._stage_nbytes = sum(t.numel() * t.element_size() for t in self.home.values())
        self._stage_ncopies = len(self._arena_cpu) if self._arena_layout is not None else len(self.home)
        self.staged = False
        self.evict()  # start evicted: base holds placeholders, ~0 GPU footprint (frees the load copy)
        self._install_state_dict_hook()

    def _install_state_dict_hook(self) -> None:
        """Keep full-model ``state_dict()`` correct while evicted. Between forwards the base's
        registered tensors are 0-element placeholders, so a naive ``state_dict()`` would silently
        serialize a model with **no expert weights**. This hook substitutes the (pinned) CPU home
        copies for any placeholder entries — as references, not copies, so adapter-only saves (which
        filter by key name and never match ``base.*``) stay exactly as cheap as before. While
        *staged* (mid-forward) the entries are normally the real GPU tensors. Partial
        and reordered layouts serialize the complete, logically ordered host copy.
        Note ``load_state_dict`` onto an evicted model still fails loudly on the placeholder shape
        mismatch — loading into an offloaded model was never supported and is unchanged here."""

        def hook(module, state_dict, prefix, local_metadata):
            for n in self._param_names + self._buffer_names:
                key = prefix + n
                t = state_dict.get(key)
                if t is not None and (t.numel() == 0 or self._exact_rows is not None
                                      or getattr(self, "_profiled_rows", None) is not None):
                    state_dict[key] = self.home[n]

        register = getattr(self.base, "register_state_dict_post_hook", None)
        if register is None:  # older torch: the private hook has the same (mod, sd, prefix, meta) shape
            register = self.base._register_state_dict_hook
        self._state_dict_hook_handle = register(hook)

    @classmethod
    def _names(cls):
        return cls._NAMES_PARAM + cls._NAMES_BUFFER

    @staticmethod
    def _to_home(t: torch.Tensor, pin: bool) -> torch.Tensor:
        cpu = t.to("cpu")
        if pin:
            try:
                return cpu.pin_memory()
            except (RuntimeError, AssertionError):
                pass  # pinning is best-effort; pageable fallback is correct, just no async H2D
        return cpu

    @classmethod
    def _build_homes(cls, base, names, pin: bool, arena: bool):
        """Return ``(home, arena_cpu, layout)`` for the given tensor ``names`` (the instance's
        param+buffer tuples — passthrough bases carry no absmax). Non-arena: ``home[n]`` is an
        independent (pinned) CPU tensor, ``arena_cpu``/``layout`` are ``None`` — byte-identical to
        the pre-arena path. Arena: one contiguous pinned CPU tensor per dtype (``arena_cpu[dtype]``),
        ``home[n]`` a shaped view into it, and ``layout[n] = (dtype, start, stop, shape)`` for
        device re-viewing."""
        srcs = {n: getattr(base, n).detach().to("cpu") for n in names}
        if not arena:
            return {n: cls._to_home(srcs[n], pin) for n in names}, None, None

        by_dtype: dict = {}
        for n in names:  # preserve _names() order within each dtype group
            by_dtype.setdefault(srcs[n].dtype, []).append(n)
        home, arena_cpu, layout = {}, {}, {}
        for dt, ns in by_dtype.items():
            total = sum(srcs[n].numel() for n in ns)
            buf = cls._to_home(torch.empty(total, dtype=dt), pin)  # pin the arena, then view it
            off = 0
            for n in ns:
                k = srcs[n].numel()
                buf[off : off + k].copy_(srcs[n].reshape(-1))
                home[n] = buf[off : off + k].view(srcs[n].shape)
                layout[n] = (dt, off, off + k, tuple(srcs[n].shape))
                off += k
            arena_cpu[dt] = buf
        return home, arena_cpu, layout

    @staticmethod
    def _build_slab_homes(base, names):
        """Return ``(home, slab, why)``: ``home[n]`` a correctly-shaped view at a ``_SLAB_ALIGN``-aligned offset of one registered
        :class:`_PinnedSlab`, holding the bytes of ``base``'s tensor ``n``. ``({}, None, why)`` when the slab could not be
        registered, so the caller pins per tensor instead; a failure after registration unregisters before it propagates."""
        srcs = {n: getattr(base, n).detach() for n in names}          # where they live (often the device): copied one at a time
        offsets, off = {}, 0
        for n in names:
            off = -(-off // _SLAB_ALIGN) * _SLAB_ALIGN
            offsets[n] = off
            off += srcs[n].numel() * srcs[n].element_size()
        try:
            slab = _PinnedSlab(off)
        except Exception as e:  # no CUDA, or the driver refused the registration
            return {}, None, f"{type(e).__name__}: {e}"
        try:
            home = {}
            for n in names:
                src = srcs[n]
                nb = src.numel() * src.element_size()
                view = slab.tensor[offsets[n]: offsets[n] + nb].view(src.dtype).view(src.shape)
                view.copy_(src)
                home[n] = view
        except BaseException:
            slab.release()
            raise
        return home, slab, None

    def _copy_home_to_device(self, policy: str = "sync") -> None:
        """Enqueue this layer's H2D copies on the *current* stream and mark the handle staged. The
        destination tensors are allocated on that stream, so a later free is stream-ordered against
        the copies automatically. Non-arena issues one copy per home tensor; arena issues one per
        dtype and re-views the params/buffers into the device arena. ``policy`` tags the copy for
        :func:`offload_stats_report` (``sync`` / ``cold_miss`` / ``prefetch``)."""
        stats = _stats() if _stats_enabled() else None
        if stats is not None:
            stream = torch.cuda.current_stream(self.device)
            start = torch.cuda.Event(enable_timing=True)
            start.record(stream)

        b = self.base
        if self._arena_layout is not None:
            dev = {dt: a.to(self.device, non_blocking=True) for dt, a in self._arena_cpu.items()}
            for n in self._param_names:
                dt, s, e, shape = self._arena_layout[n]
                b._parameters[n].data = dev[dt][s:e].view(shape)
            for n in self._buffer_names:
                dt, s, e, shape = self._arena_layout[n]
                b._buffers[n] = dev[dt][s:e].view(shape)
            self._staged_dev = dev  # keep the device arenas alive (the param views also reference them)
        else:
            for n in self._param_names:
                b._parameters[n].data = self.home[n].to(self.device, non_blocking=True)
            for n in self._buffer_names:
                b._buffers[n] = self.home[n].to(self.device, non_blocking=True)

        if stats is not None:
            end = torch.cuda.Event(enable_timing=True)
            end.record(stream)
            stats.record_copy(start, end, self._stage_nbytes, self._stage_ncopies, policy)
        self._last_stage_policy = policy
        self._last_stage_nbytes = self._stage_nbytes
        self.staged = True

    def _consume_ready_event(self) -> None:
        """Order the compute stream after this handle's in-flight prefetch copy (no-op if none).
        Also ``record_stream``-marks the copied tensors for the compute stream: they were allocated
        on the side stream, and without the mark the caching allocator could hand their memory to a
        new allocation as soon as the post-hook evict drops them — under kernels still in flight."""
        if self.ready_event is None:
            return
        s = torch.cuda.current_stream(self.device)
        if _stats_enabled():
            # Stall = time the compute stream waits for the copy. Marker on the compute stream at
            # wait-issue vs the copy's end event: positive elapsed = real stall (overlap too small),
            # negative = slack (copy already done — overlap succeeded).
            marker = torch.cuda.Event(enable_timing=True)
            marker.record(s)
            _stats().record_stall(marker, self.ready_event)
        s.wait_event(self.ready_event)
        self.ready_event = None
        b = self.base
        for n in self._param_names:
            b._parameters[n].data.record_stream(s)
        for n in self._buffer_names:
            b._buffers[n].record_stream(s)

    def stage(self) -> None:
        """Copy the home tensors onto ``device`` (idempotent), first evicting the previously
        staged layer so at most one layer's experts are GPU-resident (holds through the backward
        recompute, where the evict post-hook does not fire). The H2D copy is enqueued on the current
        stream, so the immediately-following dequant kernels are correctly ordered after it."""
        if self._exact_rows is not None:
            self.evict()
        if backward_prefetch_requested():
            self._stage_bpf()
            return
        if self.staged:
            self._consume_ready_event()  # a prefetched copy may still be in flight on the side stream
            return
        cls = type(self)
        for h in list(cls._staged_now):  # sweep prefetch leftovers (e.g. a train step right after generate)
            if h is not self:
                h.evict()
        if _ExpertOffload._resident is not None and _ExpertOffload._resident is not self:
            _ExpertOffload._resident.evict()  # single-slot: free the prior layer before staging this one
        self._release_speculation()
        self._copy_home_to_device("sync")
        _ExpertOffload._resident = self

    # Backward prefetch (E4B_BACKWARD_PREFETCH; backward_prefetch_requested). Class-level, like _resident: the handle the running backward staged
    # last, and that backward's graph-task id, so a link is learned only between two stagings of ONE backward.
    _bpf_tail = None
    _bpf_tail_task = -1
    # Per handle (class defaults, so every subclass's instances have them): the handle a backward stages after this
    # one, learned, and whether this handle's staged copy was issued by a backward prefetch and not yet used.
    _bpf_next = None
    _bpf_pending = False
    _bpf_dst = None

    def _stage_bpf(self) -> None:
        """:meth:`stage` while backward prefetch is on (:func:`backward_prefetch_requested`). Outside a backward it is :meth:`stage` as it was, plus one
        case: consuming a backward prefetch makes this handle the resident (evicting the previous one first, as a
        synchronous stage would). Inside a backward:

        - **Learn.** If the same backward staged handle A just before this one, A's next is this handle (``_bpf_next``).
          The order a backward stages its layers is what the next backward will do again (layer-major or the stock loop,
          any ``moe_group``: the reverse of the forward's layer order), so no router output is needed: a training stage
          is the layer's whole expert stack.
        - **Stage this layer.** A copy issued for it is bound to the layer's parameters only now (until then they are the
          0-element placeholders, so an early read fails loudly) and waited on (the compute stream waits on its event; no
          host wait); it becomes the resident, the previous resident evicted -- the point where the single-slot policy
          evicts anyway, after the previous layer's backward is enqueued. Otherwise it is copied synchronously, as
          before. Either way any issued copy that was not for it is evicted unused.
        - **Prefetch the next.** If this handle has a learned next that is not staged, start its whole-stack copy on the
          side stream now, so it runs while this layer recomputes and runs its backward. At most two layers' experts are
          then on the device: this one and the next.

        The copies are the same bytes into the same tensors' places, so values do not change; only when they cross the
        link does. Routed handles (routed or speculative staging, an NVMe arena) and inference policies are never
        prefetched."""
        cls = type(self)
        task = _graph_task()
        if task != -1:
            tail = _ExpertOffload._bpf_tail
            if tail is not None and tail is not self and _ExpertOffload._bpf_tail_task == task:
                if tail._bpf_next is not self:
                    tail._bpf_next = self
                    BPF_STATS["linked"] += 1
            _ExpertOffload._bpf_tail, _ExpertOffload._bpf_tail_task = self, task
        if self._bpf_pending:
            ev = self.ready_event
            BPF_STATS["consumed"] += 1
            BPF_STATS["ready" if ev is None or ev.query() else "in_flight"] += 1
            for h in list(cls._staged_now):  # any other issued copy is unused
                if h is not self:
                    h.evict()
            if _ExpertOffload._resident is not None and _ExpertOffload._resident is not self:
                _ExpertOffload._resident.evict()
            dst, self._bpf_dst, self._bpf_pending = self._bpf_dst, None, False
            cls._staged_now.discard(self)
            self._bpf_bind(dst)               # bound only now: before this, a read of the layer hits the placeholder
            self._consume_ready_event()       # the compute stream waits on the copy before anything reads it
            _ExpertOffload._resident = self
        elif self.staged:
            self._consume_ready_event()  # a prefetched copy may still be in flight on the side stream
        else:
            for h in list(cls._staged_now):  # an issued copy for another layer (unused), or inference leftovers
                if h is not self:
                    h.evict()
            if _ExpertOffload._resident is not None and _ExpertOffload._resident is not self:
                _ExpertOffload._resident.evict()
            self._release_speculation()
            self._copy_home_to_device("sync")
            _ExpertOffload._resident = self
            if task != -1:
                BPF_STATS["backward_sync"] += 1
        if task != -1:
            self._bpf_issue()

    def _bpf_issue(self) -> None:
        """Start the learned next layer's whole-stack copy (see :meth:`_stage_bpf` and :meth:`_bpf_copy`). The copy is
        held on the handle, not bound to its parameters, until the layer is staged."""
        nxt = self._bpf_next
        if nxt is None or nxt is self or nxt.staged or nxt._bpf_pending or nxt.device != self.device:
            return
        if (getattr(nxt, "_profiled_rows", None) is not None or getattr(nxt, "_keep_resident", None) is not None
                or nxt._routed_only or nxt._routed_in_train or nxt._prefetch_next is not None or nxt._spec_dev is not None
                or getattr(nxt, "_superseded", False)
                or type(nxt)._copy_home_to_device is not _ExpertOffload._copy_home_to_device):
            return                       # routed, inference-linked, speculative, taken over, or homes this class did not build
        stream = _bpf_copy_stream(nxt.device)
        nxt._bpf_dst = nxt._bpf_copy(stream)
        if stream is not None:
            evt = torch.cuda.Event(enable_timing=True) if _stats_enabled() else torch.cuda.Event()
            evt.record(stream)
            nxt.ready_event = evt
        nxt._bpf_pending = True
        type(nxt)._staged_now.add(nxt)
        BPF_STATS["issued"] += 1

    def _bpf_copy(self, stream) -> dict:
        """A backward prefetch's copy of this handle's whole stack; returns the destinations (per tensor name, or per
        dtype for arena homes). They are allocated on the CURRENT (compute) stream, the pool every synchronous stage uses,
        with each home's layout (``empty_like``), and the copies run on ``stream`` after it waits for the compute stream's
        work so far. So a destination can reuse, at once and in stream order, the block the previous layer just freed,
        and device memory stays at two layers however far the host runs ahead of the device. (A destination allocated on
        the side stream would be freed under the compute stream's ``record_stream``, and every prefetch issued before the
        device caught up would need a new block.) The compute stream waits on the copy's event before it reads the layer
        (:meth:`_consume_ready_event`), so the frees that follow are ordered after the copy; an unused prefetch is marked
        for the side stream when it is evicted (:meth:`evict`). ``stream=None`` (no CUDA): the same allocation and
        copies, inline."""
        stats = _stats() if (_stats_enabled() and stream is not None) else None
        if self._arena_layout is not None:
            src = dict(self._arena_cpu)
        else:
            src = {n: self.home[n] for n in self._param_names + self._buffer_names}
        dst = {k: torch.empty_like(h, device=self.device) for k, h in src.items()}
        ctx = contextlib.nullcontext()
        if stream is not None:
            stream.wait_stream(torch.cuda.current_stream(self.device))
            ctx = torch.cuda.stream(stream)
        with ctx:
            if stats is not None:
                start = torch.cuda.Event(enable_timing=True)
                start.record(stream)
            for k, h in src.items():
                dst[k].copy_(h, non_blocking=True)
            if stats is not None:
                end = torch.cuda.Event(enable_timing=True)
                end.record(stream)
                stats.record_copy(start, end, self._stage_nbytes, self._stage_ncopies, "prefetch")
        return dst

    def _bpf_bind(self, dst) -> None:
        """Point the base's tensors at a consumed prefetch's destinations (as :meth:`_copy_home_to_device` does)."""
        b = self.base
        if self._arena_layout is not None:
            for n in self._param_names:
                dt, s, e, shape = self._arena_layout[n]
                b._parameters[n].data = dst[dt][s:e].view(shape)
            for n in self._buffer_names:
                dt, s, e, shape = self._arena_layout[n]
                b._buffers[n] = dst[dt][s:e].view(shape)
            self._staged_dev = dst
        else:
            for n in self._param_names:
                b._parameters[n].data = dst[n]
            for n in self._buffer_names:
                b._buffers[n] = dst[n]
        self._last_stage_policy = "prefetch"
        self._last_stage_nbytes = self._stage_nbytes
        self.staged = True

    def _routed_cap(self) -> int:
        """Routed-expert count above which the pre-hook prefers one bulk copy.

        Reads ``_routed_max`` here, which is what ``enable_routed_staging`` and
        ``enable_speculative_staging`` set. It exists as a method so a subclass
        whose bulk path is not a cheap whole-layer DRAM copy can decline the cap
        entirely — those two helpers write ``_routed_max`` unconditionally, so an
        attribute alone cannot be defended.
        """
        return self._routed_max

    def _alloc_dest(self):
        """Full-shaped device tensors, only some rows of which will be written."""
        return {n: torch.empty(self.home[n].shape, dtype=self.home[n].dtype,
                               device=self.device)
                for n in self._param_names + self._buffer_names}

    def _copy_rows_into(self, dest, ids) -> int:
        """Copy rows ``ids`` into ``dest`` — from the device pool when cached,
        from the pinned home otherwise. Returns bytes that crossed the LINK
        (pool hits cost device-to-device bandwidth, which is ~50x cheaper and is
        not what the transfer-bound step is bound by)."""
        E = self.base.num_experts
        names = self._param_names + self._buffer_names
        pool = getattr(self, "_pool", None)
        views = {n: (self.home[n].view(E, -1), dest[n].view(E, -1)) for n in names}
        nbytes = 0
        for e in ids:
            e = int(e)
            slot = pool.get((self._pool_layer, e)) if pool is not None else None
            if slot is not None:
                for n in names:                       # device -> device
                    views[n][1][e].copy_(pool.buf[n][slot], non_blocking=True)
                continue
            for n in names:                           # host -> device, over the link
                hv, dv = views[n]
                dv[e].copy_(hv[e], non_blocking=True)
                nbytes += hv.shape[1] * self.home[n].element_size()
            if pool is not None:
                pool.put((self._pool_layer, e), {n: views[n][1][e] for n in names})
        return nbytes

    def _bind(self, dest) -> None:
        b = self.base
        for n in self._param_names:
            b._parameters[n].data = dest[n]
        for n in self._buffer_names:
            b._buffers[n] = dest[n]
        self._staged_dev = None
        self.staged = True

    def prefetch_speculative(self, pred_ids) -> None:
        """Stage PREDICTED experts on the side stream, before the true set exists.

        Correctness does not depend on the prediction: the destination keeps the
        full ``[E, ...]`` shape, and :meth:`stage_routed` copies whatever the
        router actually asked for and did not find here. A wrong guess costs
        bandwidth, never an answer.
        """
        if self.staged or self._spec_dev is not None:
            return
        dest = self._alloc_dest()
        stream = _prefetch_stream(self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            self._copy_rows_into(dest, pred_ids)
            for d in dest.values():
                d.record_stream(torch.cuda.current_stream(self.device))
        self._spec_event = torch.cuda.Event()
        self._spec_event.record(stream)
        self._spec_ids = set(int(e) for e in pred_ids)
        self._spec_dev = dest

    def _release_speculation(self) -> None:
        """Drop an unconsumed speculative buffer. Any staging path that does not
        go through the speculative branch must call this, or the evict guard
        pins the buffer for the rest of the run."""
        self._spec_dev = None
        self._spec_ids = None
        self._spec_event = None

    def _copy_routed_to_device(self, ids) -> None:
        """Copy ONLY the rows in ``ids`` into a full-shaped device tensor.

        The destination keeps the home's full ``[E, ...]`` shape even though only a
        few rows are filled, so **every consumer indexes by the original expert id
        and nothing downstream changes** — ``ExpertsLoRA.forward`` walks
        ``expert_hit``, and the grouped kernel is handed explicit ``expert_ids``;
        both touch exactly the routed rows. The unrouted rows hold uninitialized
        memory and are never read.

        Delegates the row copies to :meth:`_copy_rows_into` so the expert cache
        applies here too. It previously duplicated that loop inline, which made
        the pool dead code on this path — the routed path, i.e. the only one that
        matters — while the speculative path used it. Caught by
        ``test_cache_is_bit_identical_and_actually_hits``.
        """
        stats = _stats() if _stats_enabled() else None
        if stats is not None:
            stream = torch.cuda.current_stream(self.device)
            start_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record(stream)

        dest = self._alloc_dest()
        nbytes = self._copy_rows_into(dest, ids)
        self._bind(dest)

        if stats is not None:
            end_ev = torch.cuda.Event(enable_timing=True)
            end_ev.record(stream)
            stats.record_copy(start_ev, end_ev, nbytes,
                              len(ids) * (len(self._param_names) + len(self._buffer_names)),
                              "routed")
        self._last_stage_policy = "routed"
        self._last_stage_nbytes = nbytes

    def stage_routed(self, ids) -> None:
        """Single-slot stage of just the routed experts.

        Deliberately synchronous and **incompatible with next-layer prefetch**:
        which experts a layer needs is decided by the router from the *previous*
        layer's output, so it is not knowable early enough to prefetch. Routed-only
        trades that overlap (measured worth 1.11x) for 16x fewer bytes.
        """
        if self.staged:
            self._consume_ready_event()
            return
        cls = type(self)
        for h in list(cls._staged_now):
            if h is not self:
                h.evict()
        if _ExpertOffload._resident is not None and _ExpertOffload._resident is not self:
            _ExpertOffload._resident.evict()
        if self._spec_dev is not None:
            # A speculative prefetch is in flight or complete. Order the compute
            # stream after it, then fill only what the router asked for and the
            # guess missed. Every true row is present afterwards either way.
            torch.cuda.current_stream(self.device).wait_event(self._spec_event)
            missing = [e for e in ids if int(e) not in self._spec_ids]
            self._spec_hits += len(ids) - len(missing)
            self._spec_total += len(ids)
            if missing:
                self._spec_misses += len(missing)
                self._copy_rows_into(self._spec_dev, missing)
            self._bind(self._spec_dev)
            self._last_stage_policy = "speculative"
            self._spec_dev = None
            self._spec_ids = None
        else:
            self._release_speculation()
            self._copy_routed_to_device(ids)
        _ExpertOffload._resident = self

    def stage_for_inference(self) -> None:
        """Two-resident staging for ``no_grad`` forwards with prefetch links installed: make this
        layer's experts usable on the compute stream, then start the *next* layer's H2D copy on the
        side stream so it overlaps this layer's compute. Residency stays bounded at two — the
        post-hook evicts each layer right after its forward, and a cold start sweeps out stale
        residents (a training step's slot, or leftovers from an interrupted generation) first."""
        cls = type(self)
        if not self.staged:
            # Cold start / miss: nothing prefetched this layer — stage synchronously, like stage().
            if _stats_enabled():
                _stats().cold_misses += 1
            for h in list(cls._staged_now):
                if h is not self:
                    h.evict()
            if _ExpertOffload._resident is not None and _ExpertOffload._resident is not self:
                _ExpertOffload._resident.evict()
            self._copy_home_to_device("cold_miss")
        else:
            self._consume_ready_event()
        cls._staged_now.add(self)

        nxt = self._prefetch_next
        if nxt is not None and nxt is not self and not nxt.staged:
            # Key the side stream by the DESTINATION device: the stream context redirects only
            # that device's current stream, and the ready event must record on the stream that
            # actually carries the copy. (enable_inference_prefetch enforces a single device, so
            # today nxt.device == self.device; this keeps the invariant local.)
            stream = _prefetch_stream(nxt.device)
            with torch.cuda.stream(stream):
                nxt._copy_home_to_device("prefetch")
            # Timing-enabled only under stats (so _consume_ready_event can measure stall vs this
            # event); a plain non-timing event otherwise, exactly as before.
            evt = torch.cuda.Event(enable_timing=True) if _stats_enabled() else torch.cuda.Event()
            evt.record(stream)
            nxt.ready_event = evt
            cls._staged_now.add(nxt)

    def evict(self) -> None:
        """Point the big tensors back at shared 0-element placeholders (idempotent), dropping the
        GPU copies so the caching allocator can reuse the memory for the next layer. Placeholders
        keep each tensor's home dtype (uint8 packed / float32 absmax / bf16-fp16 passthrough). Safe
        even for a still-in-flight prefetch: the dropped tensors were allocated on the side stream,
        so their reuse is stream-ordered after the pending copy."""
        self._exact_rows = None
        if self._spec_dev is not None and not self.staged:
            # A speculative prefetch for THIS handle is in flight for a layer that
            # has not run yet. Evicting would silently discard it and the guess
            # would be paid for twice. The buffer is small (one layer) and bounded
            # by the lookahead distance.
            return
        if self._bpf_pending:
            # An unused backward prefetch: its copy may still run on the side stream into blocks allocated on the compute
            # stream. Mark them for the side stream, so the allocator reuses them only after that copy.
            if self.ready_event is not None:
                side = _bpf_copy_stream(self.device)
                for t in self._bpf_dst.values():
                    t.record_stream(side)
            self._bpf_dst, self._bpf_pending = None, False
            BPF_STATS["unused"] += 1
        b = self.base
        for n in self._param_names:
            b._parameters[n].data = _placeholder(self.device, self.home[n].dtype)
        for n in self._buffer_names:
            b._buffers[n] = _placeholder(self.device, self.home[n].dtype)
        self._staged_dev = None  # drop our reference to the device arena(s); the param views are now placeholders
        self.staged = False
        self.ready_event = None
        cls = type(self)
        cls._staged_now.discard(self)
        if _ExpertOffload._resident is self:
            _ExpertOffload._resident = None


def _refuse_disk_home(handle, who: str) -> None:
    """Refuse a DRAM-tuning knob on a handle whose home is a disk arena.

    Both callers set ``_routed_max`` to a fraction of ``E`` — a crossover that is
    only meaningful for a contiguous DRAM home, where one bulk copy can beat
    ``E`` strided ones. An arena handle reads one aligned row per expert either
    way, and its bulk path re-reads the whole layer off the device.

    ``_routed_cap`` already makes the clobber inert, so this refusal is about the
    caller rather than the bytes: silently ignoring a knob someone deliberately
    turned is how they conclude it did something. Note ``enable_speculative_staging``
    takes a MODEL and finds handles itself, so it reaches these without the caller
    ever naming them.
    """
    if getattr(handle, "_routed_in_train", False):
        raise RuntimeError(
            f"{who} is a DRAM-residency tuning knob and does not apply to a "
            f"{type(handle).__name__}, whose experts are served from an NVMe "
            "arena: it caps routed staging at a fraction of the expert count, "
            "and this handle's bulk path re-reads the entire layer from disk. "
            "Routed staging is already unconditional here.")


def enable_expert_offload(experts_lora, device, pin: bool = True,
                          handle_cls=None) -> _ExpertOffload:
    """Offload one :class:`ExpertsLoRA`'s frozen 4-bit base to (pinned) CPU RAM and install the
    stream-in/evict hooks.

    ``handle_cls`` selects the residency implementation, defaulting to
    :class:`_ExpertOffload` (pinned host homes). ``nvme_train`` passes
    ``_ArenaExpertOffload`` to source the same rows from a baked NVMe arena
    instead — same hooks, same single-resident-layer discipline, different
    storage underneath. Parameterised rather than duplicated because the hooks
    are where the subtle cases live (the backward-recompute eviction rule, the
    pipelined-engine takeover); a second copy of them would drift.

    Registers a forward pre-hook (stage the base onto ``device``) and a forward post-hook (evict it)
    on ``experts_lora`` — the module whose ``__call__`` runs on every forward *and* on the
    gradient-checkpoint recompute — and stashes the handle on ``experts_lora._offload`` so it stays
    alive with the module. Returns the handle.

    Idempotent: if ``experts_lora`` is already offloaded, the existing handle is returned unchanged
    (``device`` / ``pin`` are ignored). This is load-bearing, not a convenience — while evicted the
    base's registered tensors are 0-element placeholders, so a second handle would capture *those*
    as its CPU homes (losing the weights) and stack a second pair of stage/evict hooks.

    Refuses (``AbsmaxCompressedError``) a base whose absmax :func:`experts4bit_qlora.compress_expert_absmax_`
    stored double-quantized (``E4B_ABSMAX_DQ=1``): the handle stages the fp32 absmax by name, and that
    switch is resident-only. Refuses (``EpilogueContractError``) a WRAPPED base outside the stock-epilogue
    contract (:func:`experts4bit_qlora.assert_stock_epilogue`): a gpt-oss stack under an ``ExpertsLoRA``
    trains on the resident reference loop only, and offload is not measured with its biases. A bare
    ``GptOssExperts4bit`` (its own forward) offloads as before.
    """
    # Reads the fp32 expert absmax: a double-quantized one (E4B_ABSMAX_DQ=1) is refused by name.
    from ..absmax_dq import refuse_compressed_absmax
    refuse_compressed_absmax(experts_lora, "enable_expert_offload")
    existing = getattr(experts_lora, "_offload", None)
    if existing is not None:
        return existing
    base = getattr(experts_lora, "base", None)
    if base is None and all(hasattr(experts_lora, n) for n in _ExpertOffload._names()):
        # Bare experts module with no LoRA wrapper (e.g. GptOssExperts4bit on the
        # inference/probe/kernel path): it holds the packed tensors directly, so it is
        # its own offload base and the stage/evict hooks register on it.
        base = experts_lora
    if base is not None and base is not experts_lora:
        from ..lora import assert_stock_epilogue
        assert_stock_epilogue(base)  # a biased base under a wrapper: resident reference loop only
    if base is None or not all(hasattr(base, n) for n in _ExpertOffload._names()):
        raise TypeError(
            "enable_expert_offload expects an ExpertsLoRA wrapping an Experts4bit base, or a bare "
            "experts module holding the packed tensors "
            f"(gate_up_proj/down_proj/gate_up_absmax/down_absmax); got {type(experts_lora).__name__}"
        )
    handle = (handle_cls or _ExpertOffload)(base, device, pin=pin)
    if handle.device.type == "cuda":
        # Now, while the card has room. CUDA takes a stream's memory for itself and PyTorch does not free any for it, so a first
        # stream asked for in the middle of a backward can fail on a card its allocator has filled.
        _prefetch_stream(handle.device)
    experts_lora._offload = handle

    def _stage_pre_hook(module, args):
        # PIPELINED RESIDENCY TAKEOVER: when the engine owns this module it serves DECODE
        # from its own hot stack + pinned arena, so staging the whole layer per token would
        # re-introduce exactly the traffic it removes. But the engine refuses prefill (T>1),
        # grad-enabled and non-bf16/fp16 forwards and falls back to the reference forward,
        # which reads the module's tensors — 0-element placeholders while offloaded. So the
        # takeover is CONDITIONAL: skip staging only for the calls the engine will handle.
        handle._defer_exact = False
        if getattr(handle, "_exact_rows", None) is not None:
            handle.evict()
        owner = getattr(handle, "_keep_resident", None)
        if owner is not None:
            if (not handle.staged or torch.cuda.current_stream(handle.device) != owner
                    or handle._routed_only or handle._prefetch_next is not None or handle._held
                    or getattr(handle, "_superseded", False) or handle._spec_dev is not None):
                raise RuntimeError("resident expert layer was evicted or used on another stream")
            return
        if getattr(handle, "_profiled_rows", None) is not None:
            # The fused dispatch already reads the exact expert IDs from the device.
            # Defer the copy until that point so this hook adds no synchronization.
            handle._profiled_rows.check()
            return
        if type(handle) is _ExpertOffload and handle._can_defer_exact(module):
            handle._defer_exact = True
            return
        if getattr(handle, "_superseded", False):
            # Ask the ENGINE whether it will serve this exact call — never re-derive the
            # condition here. Bugbot caught the first cut skipping staging for any T=1 no-grad
            # forward while the engine additionally rejects a routed top-k != k_slots and
            # non-bf16/fp16 compute; those calls fell through to the reference forward and read
            # 0-element placeholders. Anything the engine will NOT serve still gets staged.
            try:
                base = handle.base
                st = getattr(base, "_pipelined", None)
                served = (st is not None and len(args) >= 2
                          and st.will_serve(base, args[0], args[1]))
            except Exception:
                served = False          # unsure -> stage; a redundant stage is merely slow
            if served:
                return
        # Prefetch policy only at inference (no autograd tape, deterministic layer order). Any
        # grad-enabled forward — training, checkpoint recompute — takes the single-slot sync path,
        # and so does a no_grad forward of a module still in train() mode: reentrant gradient
        # checkpointing (use_reentrant=True) runs the *initial* training forward under
        # torch.no_grad(), which the grad-mode test alone would misread as inference.
        inference = not torch.is_grad_enabled() and not module.training
        # Routed-only staging. args[1] is this layer's top_k_index — the router
        # already ran in the parent block, so the routing IS known here. Gated to
        # inference for the same reason prefetch is: a checkpoint recompute must
        # re-stage identically, and the conservative bulk path always does.
        #
        # `_routed_in_train` lifts that gate for a handle whose bulk path is not
        # actually conservative. An NVMe-backed home has no whole-layer copy worth
        # making: bulk means reading every expert row off the device, which is the
        # traffic the tier exists to avoid, and at 896-expert width it is not a
        # slower correct answer but an unrunnable one. Such a handle takes the
        # routed path in training too and pays for it with an explicit guard —
        # `_ArenaExpertOffload` records the ids it staged and
        # `nvme_train.assert_rows_staged` (called from fast.py's weights_fn, i.e.
        # AT BACKWARD) refuses to read a row the recompute did not re-stage.
        # Without that guard a recompute that routed differently — jitter noise,
        # or preserve_rng_state=False — would read uninitialized rows silently.
        routed_ok = inference or getattr(handle, "_routed_in_train", False)
        if handle._routed_only and routed_ok and len(args) > 1 and torch.is_tensor(args[1]):
            ids = torch.unique(args[1]).tolist()
            # Above the crossover essentially every expert routes (prefill), where
            # one bulk copy beats E strided ones. Fall through to the normal path.
            # Asked as a METHOD rather than read off `_routed_max`, because that
            # attribute is PUBLICLY WRITABLE (enable_routed_staging,
            # enable_speculative_staging) and the crossover it encodes is a
            # DRAM-home fact. See `_routed_cap`.
            if len(ids) <= handle._routed_cap():
                handle.stage_routed(ids)
                return
        if handle._prefetch_next is not None and inference:
            handle.stage_for_inference()
        else:
            handle.stage()

    def _evict_post_hook(module, args, output):
        # NOT during a backward. A gradient-checkpoint recompute re-runs this layer's forward, and
        # whether PyTorch stops that recompute *before* reaching this post-hook depends on where
        # the region's last saved tensor is produced -- an architecture detail, not a guarantee.
        # When the recompute runs past this module the post-hook fires and un-stages the layer
        # before its OWN backward segment re-dequantizes it, which is a 0-element placeholder read.
        # Measured on Gemma-4 (2 layers: forward 2 calls/2 stage/2 evict, backward 1/1/1 then the
        # placeholder read); OLMoE, Qwen3-MoE and GraniteMoe happen to stop early and never saw it.
        # Inside a backward the single-resident-slot policy already evicts -- staging the next
        # layer to recompute evicts this one -- so skipping here keeps one-layer residency intact.
        # Under hold_forward_residency the forward keeps a held layer too; the next layer's stage() evicts it.
        if getattr(handle, "_keep_resident", None) is not None or _in_backward() or handle._held:
            return
        handle.evict()

    experts_lora.register_forward_pre_hook(_stage_pre_hook)
    experts_lora.register_forward_hook(_evict_post_hook)
    return handle


@contextlib.contextmanager
def hold_forward_residency(handles):
    """Keep each layer's experts staged across repeated forwards of that layer (default off; opt-in per block).

    A layer-major driver runs every micro-batch through layer L before layer L+1. Without the hold, the evict post-hook
    drops L after each micro-batch's call and the next call stages it again: M copies per layer per forward instead of
    one (``bench/q235/staged-bytes``, assumption A1: 470 copies against 187 on the 94-layer toy). Inside the block the
    post-hook skips its evict, so a repeated forward of the resident layer finds it staged (``stage()`` is idempotent).

    What does NOT change: the single resident slot. Staging layer L+1 still evicts L first (``stage()``), so at most one
    layer's experts are on the device at any instant, held or not. On exit (normal or exceptional) the resident layer is
    evicted if it is one of the held handles, so nothing staged in the block outlives it.

    The hold is per handle: only the handles passed in (and checked below) are held. Any other offloaded module keeps
    today's evict-after-forward, so a second model in the process is never held without its handles being vetted.

    ``handles``: the model's offload handles (:func:`offload_handles`). Refused, by raising, before anything is held:
    - a routed handle (``enable_routed_staging`` / ``enable_speculative_staging``, or an NVMe arena handle that stages
      routed rows in training): a held routed stage carries micro-batch k's experts into micro-batch k+1, which routes
      differently;
    - an inference policy: prefetch links (``enable_inference_prefetch``) or a pipelined-engine takeover;
    - a call inside a backward, or a nested hold.
    """
    handles = list(handles)
    if any(h._held for h in handles):
        raise RuntimeError("hold_forward_residency: already holding (nested holds are not supported)")
    if _in_backward():
        raise RuntimeError("hold_forward_residency: called inside a backward; the hold is for the forward only")
    for h in handles:
        if (h._routed_only or h._routed_in_train or getattr(h, "_profiled_rows", None) is not None
                or getattr(h, "_keep_resident", None) is not None):
            raise RuntimeError(
                "hold_forward_residency: a routed offload handle stages only one forward's experts, so holding it "
                "would serve the next micro-batch's routes from the previous one's rows; use bulk staging"
            )
        if h._prefetch_next is not None or getattr(h, "_superseded", False):
            raise RuntimeError(
                "hold_forward_residency: inference prefetch or a pipelined takeover is active on this handle; "
                "the hold is a training-forward policy"
            )
    for h in handles:
        h._held = True
    try:
        yield
    finally:
        for h in handles:
            h._held = False
        resident = _ExpertOffload._resident
        if resident is not None and any(resident is h for h in handles):
            resident.evict()


class _ExpertPool:
    """A device-resident LRU cache of individual experts, shared across layers.

    Finding #32 measured **0.4513** overlap between the experts a layer routes to
    at token t and at token t-1. Re-staging those from pinned host costs the full
    link rate; keeping them on the device and copying **device-to-device** costs
    ~1 TB/s instead of ~22 GB/s, i.e. essentially nothing.

    The cache cannot be the per-layer destination itself: that keeps its full
    ``[E, ...]`` shape (1.36 GB/layer on a 235B), so holding one per layer would
    need ~128 GB. This is a flat pool of individual expert rows keyed by
    ``(layer, expert)``, sized independently of the layer count, from which the
    per-layer destination is filled.

    Bit-identity is preserved by construction: a pooled row is a byte copy of the
    same pinned home row, so a hit and a miss write identical bytes.
    """

    def __init__(self, slots, row_bytes, device):
        self.slots = slots
        self.device = device
        self.buf = {}
        self.row_bytes = row_bytes
        self._map = {}                     # (layer, expert) -> slot
        self._lru = []                     # slot order, oldest first
        self._free = list(range(slots))
        self.hits = self.misses = 0

    def _ensure(self, name, nelem, dtype):
        if name not in self.buf:
            self.buf[name] = torch.empty(self.slots, nelem, dtype=dtype, device=self.device)
        return self.buf[name]

    def get(self, key):
        slot = self._map.get(key)
        if slot is None:
            self.misses += 1
            return None
        self.hits += 1
        try:
            self._lru.remove(slot)
        except ValueError:
            pass
        self._lru.append(slot)
        return slot

    def put(self, key, rows):
        """rows: {name: 1-D device tensor}. Evicts LRU when full."""
        if key in self._map:
            return
        if self._free:
            slot = self._free.pop()
        else:
            slot = self._lru.pop(0)
            for k, v in list(self._map.items()):
                if v == slot:
                    del self._map[k]
                    break
        for name, row in rows.items():
            self._ensure(name, row.numel(), row.dtype)[slot].copy_(row, non_blocking=True)
        self._map[key] = slot
        self._lru.append(slot)

    def stats(self):
        tot = self.hits + self.misses
        return self.hits, self.misses, tot, (self.hits / tot if tot else float("nan"))


def enable_expert_cache(handles, slots=None, top_k=8):
    """Keep recently-used experts on the device so they are not re-streamed.

    ``slots`` defaults to ``len(handles) * top_k`` — enough to hold one full
    previous-token working set for every layer, which is what #32's 0.4513 reuse
    figure was measured against. Smaller pools trade reuse for VRAM.
    """
    if not handles:
        return None
    h0 = handles[0]

    # The pool allocates one row shape and reuses it for every layer, so a model
    # whose layers differ in expert geometry — different `num_experts`, different
    # projection widths, or a different set of offloaded tensors — would have
    # later layers writing into rows sized for the first. That corrupts silently,
    # which is the one failure mode this cache must not have. Check, do not
    # assume: `SUPPORTED_ARCHITECTURES` spans a growing set of model types and
    # nothing guarantees uniformity across them. This comment used to name a
    # count -- "six" -- which was wrong by three families within a few releases;
    # the count is not what the check below depends on, so it no longer states
    # one. The geometry comparison is the invariant, not the size of the list.
    def _shape_key(h):
        return (h.base.num_experts,
                tuple(sorted((n, h.home[n].numel() // h.base.num_experts,
                              str(h.home[n].dtype))
                             for n in h._param_names + h._buffer_names)))

    k0 = _shape_key(h0)
    odd = [i for i, h in enumerate(handles) if _shape_key(h) != k0]
    if odd:
        raise RuntimeError(
            f"enable_expert_cache requires every offloaded layer to have the same "
            f"per-expert geometry; layers {odd[:5]}"
            f"{'...' if len(odd) > 5 else ''} of {len(handles)} differ from layer 0. "
            f"A shared pool would size their rows from layer 0 and corrupt them. "
            f"Run without the cache, or pool per distinct geometry."
        )

    row_bytes = sum(h0.home[n].numel() // h0.base.num_experts * h0.home[n].element_size()
                    for n in h0._param_names + h0._buffer_names)

    # ONE POOL PER LAYER, not one shared pool.
    #
    # A single pool sized at `layers * top_k` is exactly one token's working set,
    # and a decode step touches every one of those rows in layer order. Global
    # LRU then evicts layer 0's entries to make room for layer 93's, one token
    # before layer 0 needs them again — a perfect thrash. Measured on the 235B:
    # **6 hits out of 34,719** (0.02%), while costing 7.98 GB and 1.11x the time.
    #
    # Partitioning per layer removes the interference entirely: layer L's rows
    # only ever compete with layer L's, so a `top_k`-sized partition holds
    # exactly the previous token's working set for that layer — which is what
    # finding #32's 0.4513 reuse figure was measured over.
    per_layer = slots if slots else top_k
    pools = []
    for i, h in enumerate(handles):
        pool = _ExpertPool(per_layer, row_bytes, h0.device)
        h._pool = pool
        h._pool_layer = i
        pools.append(pool)
    return _PoolGroup(pools, row_bytes)


class _PoolGroup:
    """The per-layer pools, with one aggregate view for reporting."""

    def __init__(self, pools, row_bytes):
        self.pools = pools
        self.row_bytes = row_bytes
        self.slots = sum(p.slots for p in pools)

    @property
    def resident(self) -> int:
        """How many (layer, expert) rows are currently held, across all pools.

        The aggregate counterpart to :attr:`slots`, so "did the pool stay inside its
        budget" is answerable without reaching into a pool's private ``_map``. A test
        that did exactly that broke silently when the group grew between the caller
        and the per-pool residency map, and reported an ``AttributeError`` rather than
        the budget violation it was written to catch.
        """
        return sum(len(p._map) for p in self.pools)

    def stats(self):
        h = sum(p.hits for p in self.pools)
        m = sum(p.misses for p in self.pools)
        return h, m, h + m, (h / (h + m) if (h + m) else float("nan"))


def enable_speculative_staging(model, distance: int = 2, k: int = 8,
                               max_fraction: float = 0.5):
    """Prefetch each MoE layer's experts using its routing PREDICTED `distance`
    layers early, correcting misses synchronously.

    Routed staging is synchronous because layer L+1's routing is produced by a
    router reading layer L's output. But that routing is *predictable*: applying
    layer i's own router to layer (i-d)'s output recovers, of the true top-8,
    0.909 at d=1 and **0.847 at d=2** on Qwen3-30B-A3B (finding #32) — because
    routing is set by what the experts wrote to the residual, and one or two
    intervening layers change it only slightly.

    So this predicts, prefetches on the side stream during the intervening
    layers' compute, and stages whatever the router actually asked for and the
    guess missed. **Correctness does not depend on the prediction**: the
    destination keeps its full ``[E, ...]`` shape and every truly-routed row is
    present before the forward runs, so the result is bit-identical to routed
    staging no matter how bad the guess is. A wrong guess costs bandwidth only.

    `k` is deliberately the model's own top_k rather than a superset. #32's
    arithmetic: staging K experts costs ``K/top_k x`` routed staging's bytes, and
    a streamed decode step is transfer-bound, so K=16 measured *slower* than not
    speculating at all. The win comes from hiding compute, not from covering more
    of the distribution.

    Inference only, and mutually exclusive with `enable_inference_prefetch` for
    the same reason routed staging is.
    """
    layers = model.model.layers
    handles, hooked = [], 0
    for i, ly in enumerate(layers):
        h = getattr(getattr(ly, "mlp", None), "_offload", None)
        if h is None:
            for m in ly.modules():
                h = getattr(m, "_offload", None)
                if h is not None:
                    break
        if h is None:
            continue
        _refuse_disk_home(h, "enable_speculative_staging")
        handles.append(h)
        h._routed_only = True
        h._routed_max = max(1, int(getattr(h.base, "num_experts", k * 2) * max_fraction))
        src = i - distance
        if src < 0:
            continue                      # first `distance` layers stay synchronous

        def make(target_layer, handle):
            def hook(mod, args, out):
                if torch.is_grad_enabled() or mod.training:
                    return
                o = out[0] if isinstance(out, tuple) else out
                if o.shape[1] > 1:
                    # Prefill: the target layer will route nearly every expert and
                    # take the bulk fallback, so a top-k guess is both useless and
                    # unconsumed. Prefetching here allocates a buffer nothing
                    # claims.
                    return
                hs = o[:, -1:, :]
                tl = layers[target_layer]
                gate = tl.mlp.gate
                x = tl.post_attention_layernorm(hs)
                logits = torch.nn.functional.linear(x.to(gate.weight.dtype), gate.weight)
                pred = logits.float().view(-1, logits.shape[-1]).topk(k, -1).indices
                handle.prefetch_speculative(pred.view(-1).unique().tolist())
            return hook

        layers[src].register_forward_hook(make(i, h))
        hooked += 1
    return handles, hooked


def speculative_stats(handles):
    """(hits, misses, total, hit_rate) over every speculatively-staged layer."""
    hi = sum(h._spec_hits for h in handles)
    mi = sum(h._spec_misses for h in handles)
    to = sum(h._spec_total for h in handles)
    return hi, mi, to, (hi / to if to else float("nan"))


def offload_handles(model):
    """The offload handles for ``model``, which the loader does not return.

    ``load_moe_4bit_streaming`` returns ``(model, config)``, but
    :func:`enable_routed_staging` needs the handles. They are stashed on each
    layer's MoE module as ``_offload``; before this existed, reproducing the
    published ladder required reaching into that private attribute by hand.
    """
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        layers = getattr(model, "layers", ())
    out = []
    for ly in layers:
        h = getattr(getattr(ly, "mlp", None), "_offload", None)
        if h is None:
            for m in ly.modules():
                h = getattr(m, "_offload", None)
                if h is not None:
                    break
        if h is not None:
            out.append(h)
    return out


#: Fidelity presets for :func:`enable_decode_stack`. The default is the one that
#: does not change your numbers.
FIDELITY = ("identical", "fast")


def release_staged_experts(model) -> int:
    """Take every offloaded layer's experts off the device after a training step that failed; returns how many layers still held some.

    A step that dies in its backward leaves the resident layer staged and possibly a prefetched one beside it. The next step would replace
    them, but until then they hold memory a retry on a full card needs. Waits for the device first, so no copy is still being written."""
    handles = [h for h in offload_handles(model) if h.staged or h._bpf_pending or h._bpf_dst is not None]
    for device in {h.device for h in handles if h.device.type == "cuda"}:
        torch.cuda.synchronize(device)
    for h in handles:
        h.evict()
        h._bpf_dst = None                    # a copy whose event was never made is not marked pending, and evict() leaves it
    return len(handles)


def enable_decode_stack(model, handles=None, fidelity: str = "identical", *,
                        distance: int = 2, k: int = 8,
                        expert_cache: bool = False, verbose: bool = False):
    """Turn on the offload decode stack at a chosen fidelity.

    **The choice this exists to make explicit:** some accelerations move *which*
    bytes are copied or *when*, and cannot change the arithmetic. One — the fused
    grouped-NF4 kernel — is a genuinely different computation. Mixing them behind
    one switch means a user who needs reproducible logits cannot tell which they
    are getting.

    ``fidelity="identical"`` (**default**)
        Routed staging + speculative staging (+ the expert cache if asked).
        Every one of these is **bit-identical** to the unaccelerated path —
        ``max|Δlogit| = 0`` across 94 layers on Qwen3-235B-A22B. They change
        which bytes cross the link and when, never what is computed.

    ``fidelity="fast"``
        The above **plus** :func:`~experts4bit_qlora.enable_fast`, the fused
        grouped-NF4 GEMM. **Not bit-identical**: a different computation, priced
        at **+0.023 % perplexity**, measured at ``max|Δlogit| = 3.75e-01`` on
        Qwen3-235B-A22B.

    Measured on Qwen3-235B-A22B, 2×A100-SXM (finding #49): bulk **5.7974 s/token**
    → routed **0.9223 (6.29×)** → +fast **0.6800 (8.53×)** → +speculative
    **0.5764 (10.06×)**.

    That ladder is **cumulative**, so it does not contain the ``"identical"``
    combination. Measured separately on the same model
    (``PREREG-identical-preset``, registered prediction 7.0-8.0x):

        routed + speculative, no kernel -> **0.8336 s/token = 7.24x**,
        speculation hit rate 0.901, and **every rung bit-identical**
        (``max|dlogit| = 0.000e+00`` against bulk *and* against the rung below).

    So the fidelity choice costs **roughly 1.3-1.4x** and buys exactly
    reproducible logits. That is deliberately a band: 7.24x and 10.06x come from
    **different runs** with different bulk baselines (6.037 vs 5.801 s/token
    implied), so their ratio is a cross-run figure and the note below applies to
    it as much as to anything else here. The two configurations have never been
    measured in one run, so no within-run number for this cost exists yet.

    .. note::
       Quote either figure as a **band**, not a point: the same ladder has
       measured 9.19x, 10.21x and 10.06x on three machines. Only within-run
       ratios transfer -- absolute step times do not.

    Returns a dict of what was actually enabled, so a caller can assert on it
    rather than trust that a flag took effect.
    """
    if fidelity not in FIDELITY:
        raise ValueError(
            f"fidelity={fidelity!r} is not one of {FIDELITY}. "
            "'identical' keeps the numbers bit-identical; 'fast' adds the fused "
            "kernel, which is a different computation (+0.023% perplexity)."
        )
    if handles is None:
        handles = offload_handles(model)
    if not handles:
        raise RuntimeError(
            "no offload handles found — was the model loaded with offload=True? "
            "Without offload there is nothing to stage, and this stack is a no-op."
        )

    enabled = {"fidelity": fidelity, "handles": len(handles)}
    enable_routed_staging(handles)
    enabled["routed_staging"] = True

    if expert_cache:
        enable_expert_cache(handles, top_k=k)
        enabled["expert_cache"] = True

    _, hooked = enable_speculative_staging(model, distance=distance, k=k)
    enabled["speculative_layers"] = hooked

    if fidelity == "fast":
        from .fast import enable_fast          # local: keeps offload import-light

        enabled["fast_modules"] = enable_fast(model, verbose=verbose)
    else:
        enabled["fast_modules"] = 0

    if verbose:
        print(f"[e4b] decode stack ({fidelity}): {enabled}")
    return enabled


def enable_routed_staging(handles, max_fraction: float = 0.5) -> list[_ExpertOffload]:
    """Stage only the experts a forward routes to, instead of the whole layer stack.

    The offload pre-hook copies a layer's entire expert tensor — all ``E`` of them —
    while a decode step routes to ``top_k``. On Qwen3-235B (E=128, top_k=8) that is
    **16x the bytes the routing needs**, which measured as a 5.14 s/token step where
    routed-only bytes imply 0.37 s at the same link. This makes the copy follow the
    router.

    **Mutually exclusive with inference prefetch, and not by preference.** Which
    experts layer L+1 needs is decided by a router reading layer L's output, so it
    cannot be known in time to prefetch. Routed-only gives up that overlap (measured
    1.11x) to move 16x less. Calling this on prefetch-linked handles raises.

    ``max_fraction`` is the crossover: when a forward routes to more than this share
    of the experts — prefill, where nearly all of them light up — the bulk copy is
    cheaper than ``E`` strided ones and the pre-hook falls back to it automatically.

    Inference only (``no_grad`` **and** ``eval``). Training and checkpoint recomputes
    keep the bulk single-slot path, so gradient semantics are untouched.
    """
    handles = list(handles)
    linked = [h for h in handles if h._prefetch_next is not None]
    if linked:
        raise RuntimeError(
            f"routed-only staging is incompatible with inference prefetch "
            f"({len(linked)} handles are prefetch-linked). The next layer's routing "
            f"is not known until this layer's output exists, so there is nothing to "
            f"prefetch. Load with prefetch=False, or call disable_inference_prefetch "
            f"first."
        )
    for h in handles:
        _refuse_disk_home(h, "enable_routed_staging")
        n_exp = getattr(h.base, "num_experts", None)
        if not n_exp:
            continue
        h._routed_only = True
        h._routed_max = max(1, int(n_exp * max_fraction))
    return handles


def enable_inference_prefetch(handles) -> list[_ExpertOffload]:
    """Enable deterministic next-layer expert prefetch across these offloaded layers at inference.

    ``handles`` must be the offload handles in **forward (layer) order** — as returned by the
    streaming loader or :func:`offload_model_experts`, both of which walk layers in order. Links
    them circularly (the last MoE layer prefetches the first — the next decode step's first need)
    and switches their pre-hooks to the two-resident policy for ``no_grad`` forwards **of modules
    in eval mode**; grad-enabled forwards — and no_grad forwards of a train()-mode module, e.g. a
    reentrant-checkpoint initial forward — are untouched (single-slot sync staging). Requires all
    offload handles on one CUDA device — the overlap comes from a per-device side stream.
    Idempotent; returns the handles.
    """
    handles = list(handles)
    if not handles:
        return handles
    if any(h.device.type != "cuda" for h in handles):
        raise RuntimeError("enable_inference_prefetch requires CUDA offload devices (got a non-CUDA handle)")
    if len({h.device for h in handles}) > 1:
        raise RuntimeError("enable_inference_prefetch requires all offload handles on a single CUDA device")
    if len(handles) == 1:
        return handles  # nothing to overlap with: a lone MoE layer keeps the sync staging path
    for h, nxt in zip(handles, handles[1:] + handles[:1]):
        h._prefetch_next = nxt
    return handles


def offload_stats_report(log=None) -> "dict | None":
    """Reduce the accumulated per-copy stats to a summary (``E4B_OFFLOAD_STATS=1``). Returns ``None``
    when stats are off or nothing was staged. Synchronizes once here (never in the hot path) to make
    the retained CUDA events readable, then reports, per policy: GB moved, copy count, mean per-copy
    ms, GB/s; plus total prefetch stall vs slack ms and the cold-miss count.

    Two rates are reported and they are not interchangeable:

    ``gbps``
        bytes over **wall** time across the measured region. This is the one to
        compare against :func:`report_offload_environment`'s pinned ceiling.

    ``gbps_copy_window``
        bytes over the summed per-stage staging window. Kept for diagnosis only.
        It does **not** bound the transfer: measured at 22.83 GB/s on a link
        independently probed at 12.65-18.46 GB/s (finding #52), i.e. faster than
        the hardware can move bytes. It was the reported ``gbps`` until that run
        caught it. Never quote it as transfer efficiency."""
    stats = _STATS
    if stats is None or not stats.copies:
        return None
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    by_policy: dict = {}
    for start, end, nbytes, ncopies, policy in stats.copies:
        ms = start.elapsed_time(end)
        agg = by_policy.setdefault(policy, {"ms": 0.0, "bytes": 0, "stages": 0, "copies": 0})
        agg["ms"] += ms
        agg["bytes"] += nbytes
        agg["stages"] += 1
        agg["copies"] += ncopies

    stall_ms = slack_ms = 0.0
    for marker, copy_end in stats.stalls:
        d = marker.elapsed_time(copy_end)  # +: compute waited (stall); -: copy already done (slack)
        if d >= 0:
            stall_ms += d
        else:
            slack_ms += -d

    wall_s = max(time.perf_counter() - stats.t0, 0.0)
    report = {"by_policy": {}, "stall_ms": stall_ms, "slack_ms": slack_ms,
              "cold_misses": stats.cold_misses, "wall_s": wall_s}
    for policy, a in sorted(by_policy.items()):
        gb = a["bytes"] / 1e9
        # `gbps` is bytes over WALL time -- the rate the link actually sustained
        # across the measured region. This is the number to compare against
        # `report_offload_environment`'s ceiling.
        gbps = gb / wall_s if wall_s > 0 else 0.0
        # The old definition, kept for diagnosis under an honest name: bytes over
        # the summed per-stage copy WINDOW. It does NOT bound the transfer --
        # observed at 22.83 GB/s on a link measured at 12.65-18.46 (finding #52),
        # i.e. faster than the machine can move bytes. Never quote it as transfer
        # efficiency; it exists to show how much of the step sits inside the
        # staging brackets.
        gbps_win = gb / (a["ms"] / 1e3) if a["ms"] > 0 else 0.0
        report["by_policy"][policy] = {
            "gb": gb,
            "stages": a["stages"],
            "copies": a["copies"],
            "mean_stage_ms": a["ms"] / a["stages"],
            "gbps": gbps,
            "gbps_copy_window": gbps_win,
        }

    if log is not None:
        log("offload transfer stats (E4B_OFFLOAD_STATS):")
        for policy, r in report["by_policy"].items():
            log(
                f"  {policy:<10} {r['gb']:.2f} GB in {r['stages']} stages / {r['copies']} copies "
                f"| {r['mean_stage_ms']:.2f} ms/stage | {r['gbps']:.2f} GB/s"
            )
        log(f"  prefetch stall {stall_ms:.1f} ms | slack {slack_ms:.1f} ms | cold misses {stats.cold_misses}")
    return report


def report_offload_environment(device, log, ceiling_mb: int = 256, iters: int = 20) -> "dict | None":
    """One-shot PCIe link + H2D-ceiling report (``E4B_OFFLOAD_STATS=1``). Names the bus every
    per-layer ``GB/s`` should be read against, and warns if the link negotiated below its max width
    (a chipset x4/x8 slot produces exactly the reduced bandwidth the offload figures reflect).
    Fail-soft: any probe that raises is skipped, never breaks a load."""
    dev = torch.device(device)
    out: dict = {}

    try:  # PCIe link status via nvidia-smi (fail-soft: absent in many containers)
        import subprocess

        q = "name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max"
        r = subprocess.run(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if r.returncode == 0 and r.stdout.strip():
            row = r.stdout.strip().splitlines()[0]
            out["pcie"] = row
            log(f"offload env: PCIe {row}")
            parts = [p.strip() for p in row.split(",")]
            if len(parts) == 5:
                gcur, gmax, wcur, wmax = parts[1:]
                if wcur.split("x")[-1] != wmax.split("x")[-1] or gcur != gmax:
                    log(
                        f"  WARNING: link negotiated below max (gen {gcur}/{gmax}, width {wcur}/{wmax}) "
                        "— reduced H2D bandwidth is expected; this bounds offload/prefetch throughput"
                    )
    except Exception as e:
        log(f"offload env: PCIe probe unavailable ({type(e).__name__})")

    if dev.type == "cuda" and torch.cuda.is_available():  # H2D ceiling micro-bench (pinned + pageable)
        try:
            n = ceiling_mb * 1024 * 1024
            dst = torch.empty(n, dtype=torch.uint8, device=dev)
            for kind, pin in (("pinned", True), ("pageable", False)):
                src = torch.empty(n, dtype=torch.uint8)
                if pin:
                    src = src.pin_memory()
                for _ in range(3):  # warm the path
                    dst.copy_(src, non_blocking=pin)
                torch.cuda.synchronize()
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(iters):
                    dst.copy_(src, non_blocking=pin)
                e.record()
                torch.cuda.synchronize()
                gbps = iters * n / 1e9 / (s.elapsed_time(e) / 1e3)
                out[f"ceiling_{kind}_gbps"] = gbps
                log(f"offload env: {kind} H2D ceiling {gbps:.2f} GB/s ({ceiling_mb} MB x {iters})")
        except Exception as e:
            log(f"offload env: ceiling micro-bench unavailable ({type(e).__name__})")
    return out or None


def offload_model_experts(model, device=None, pin: bool = True) -> list[_ExpertOffload]:
    """Offload every :class:`ExpertsLoRA` in ``model`` to (pinned) CPU RAM.

    Convenience for the already-loaded / test path. The streaming loader does **not** use this — it
    offloads each layer inside its per-layer loop so the experts never all sit on the GPU at once
    (a post-load pass would require every layer GPU-resident first, defeating the purpose). ``device``
    defaults to the device of the first offloadable base found. Already-offloaded modules keep their
    existing handle (see :func:`enable_expert_offload`), so calling this on a model the loader
    offloaded is a safe no-op.

    Raises:
        RuntimeError: If ``model`` contains no :class:`ExpertsLoRA` modules. Offload was requested
            and nothing would be offloaded — every expert would silently stay GPU-resident, which
            is the exact silent-skip failure this package exists to prevent.
    """
    from ..lora import ExpertsLoRA

    handles = []
    for module in model.modules():
        if isinstance(module, ExpertsLoRA):
            dev = device if device is not None else module.base.gate_up_proj.device
            handles.append(enable_expert_offload(module, dev, pin=pin))
    if not handles:
        raise RuntimeError(
            "offload_model_experts found no ExpertsLoRA modules — nothing would be offloaded and "
            "every expert would stay GPU-resident. Wrap the fused expert modules in ExpertsLoRA "
            "first, or load via load_moe_4bit_streaming(..., offload=True)."
        )
    return handles
