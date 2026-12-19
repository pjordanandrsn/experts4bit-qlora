# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Device-resident backward indices for the layer-major step (``E4B_BACKWARD_INDEX_CACHE``; on by default, ``0`` turns it off).

Each MoE layer's fused training call hands grouped-nf4-gemm its routing as host integer lists (the group sizes and
expert ids that size the launch grid; ``engines/fast.py``, ``fused_experts_train_forward``). grouped-nf4-gemm turns the
lists it needs on the device into int32 tensors with one pinned host-to-device copy per call site
(``nf4_grouped.to_device_i32``). On the route an RTX 5090 takes for a training call of more than 16 present groups
(``nf4_route.train_gemm_route``: ``fused`` on every CUDA device but compute capability 9.0, where it is ``grouped_mm``),
one dispatch uploads, in its forward: the expert ids (``gemm_4bit_grouped``, shared by the gate_up and down calls), the
M-tiles at the forward's tile height (``build_group_tiles`` at ``_prefill_block_m_cost``'s choice), and the LoRA delta's
bucket plan (``nf4_qlora``); and in its backward, besides the recompute's repeat of those: the dgrad's M-tiles at ITS
tile height (``dgrad_4bit_grouped``: ``build_group_tiles(sizes, _DGRAD_DEFAULT[0])``, 32 rows) and the expert ids again.
grouped-nf4-gemm already returns the device tensor an identical earlier upload produced, from a value-keyed memo
(``_UPLOAD_MEMO``, on by default since its TC1 amendment 20, ``GNF4_HOST_REUSE``), but it keeps 8 entries
(``_UPLOAD_MEMO_SIZE``), a window that covers one layer's gate_up-then-down twin and nothing more. By the time
``layer_major_step``'s single backward reaches a layer, every other layer's forward has gone through the memo, so the
recompute uploads its integers again; and the dgrad's 32-row tiles are never built in a forward at all.

Under backward prefetch (``E4B_BACKWARD_PREFETCH=1``, ``engines/offload.py``) those uploads are made on the compute
stream right after the next layer's expert copy (about 340 MB on P140) is issued on the side stream. Lane BPC
(``bench/bpc/RESULTS-bpc.md``) measured on one RTX 5090 that a 64 KiB pinned upload issued behind such a copy waits for
all of it, and a 512 B one does not. If the backward's uploads wait, every kernel after them waits too, and the copy
overlaps nothing; lane BPH measured the device's busy time the same with the prefetch on and off.

**What the flag does.** For one ``layer_major_step`` (its forward, its first-step guards and its backward) it widens
grouped-nf4-gemm's upload memo to :func:`capacity` entries, enough for every distinct upload the step makes, so the
forward's device index tensors stay alive through the backward. And in the forward (never in a recompute), after each
fused call's down projection, it builds the dgrad's tiles too (:func:`stage_dgrad_tiles`: ``build_group_tiles`` at
``_DGRAD_DEFAULT[0]``, the call the dgrad will make), so their key is in the memo before the backward starts. The
recompute and the backward then take every index tensor back and upload nothing. When the step ends (normally or by a
raise) the memo's size is put back and the memo is trimmed to it, oldest first: the next step starts, as with the flag
off, with at most 8 entries (the step's most recently used; not always the same 8 a flag-off step leaves, since the extra
tile builds and hits change the order the memo sees), and the step's other index tensors are freed. With the flag on the forward makes one more upload per dispatch (the
dgrad's tiles, moved out of the backward).

**Values do not change.** A memo hit returns a tensor holding the very integers the miss would have uploaded (the key is
those integers, their split and the device and current stream; ``nf4_grouped._to_device_i32``), and no caller writes
to it (grouped-nf4-gemm's contract). The tiles built ahead are the ones the dgrad builds from the same sizes. So every
kernel reads the same values; outputs and gradients are the bytes they were. A recompute that routes differently simply
misses and uploads, as with the flag off.

**Memory.** Every dispatch adds at most four entries (one under :data:`PER_DISPATCH`, which keeps a spare), each one
int32 device tensor holding one call's integers. With ``R`` routed rows and ``G <= 128`` present groups, a dispatch holds at most ``G`` ids, ``3 (R/16 +
G)`` forward tile integers (the cost rule's tile is at least 16 rows), ``3 G`` bucket-plan integers and ``3 (R/32 + G)``
dgrad tile integers. On P140 (``R`` = 32,768 per dispatch at ``moe_group=1``, 192 dispatches a step; 131,072 at 4, 48
dispatches) that is at most 8,060,928 B and 7,323,648 B a step, plus the allocator's rounding to 512 B per entry; at the
128-row forward tiles the cost rule picks there, at most 3,932,160 B and 3,194,880 B. A model's first step also holds
its guards' dispatches (at ``moe_group=4``, the stock forward's: up to 8,060,928 B more). Freed when the step ends.

**Where it applies.** ``layer_major_step`` only (``engines/layer_major.py``), and the tiles only on the ``fused`` route
(without the dgrad kernel, ``enable_fast_train(dgrad=False)``, the backward builds no tiles and the ones built ahead go
unused: one upload per dispatch). The flag is read when a step starts, so a process can turn it on
and off between steps. It needs grouped-nf4-gemm's upload memo and tile builder: a grouped-nf4-gemm without
``_UPLOAD_MEMO_SIZE``, ``_UPLOAD_MEMO``, ``build_group_tiles`` or ``_DGRAD_DEFAULT``, or ``GNF4_HOST_REUSE=0`` (the memo
off), refuses with :class:`IndexCacheUnavailableError` rather than running a step the flag cannot change.

**Measured** (lane BIX, ``bench/bix/RESULTS-bix.md``): on one GPU-bound RTX 5090 host, P140's layer-major step with
``E4B_BACKWARD_PREFETCH=1`` and this flag ran 1.16-1.17x faster than with neither at ``moe_group=1`` (about 1.12x at
``moe_group=4``), with the backward making no index upload and every identity check held; either flag alone changed
nothing. One host only: the flag stays opt-in and no default uses it.
"""
from __future__ import annotations

import collections
import contextlib
import os
import warnings

ENV = "E4B_BACKWARD_INDEX_CACHE"

#: Memo entries budgeted per MoE dispatch. One fused-route dispatch makes at most four distinct uploads, the flag on: the
#: expert ids, the forward's M-tiles, the LoRA bucket plan and the dgrad's M-tiles (the module docstring); the fifth is a
#: spare, so a model's first step at moe_group 4 (its guards' stock forwards as well as its grouped ones) is not filled
#: to the last entry. The grouped_mm route makes fewer (its route plan's sizes and ids, and the LoRA plan).
PER_DISPATCH = 5

#: Cumulative over the process. ``steps``: steps run with the flag on; ``capacity``: the last step's memo size;
#: ``trimmed``: entries dropped when steps ended; ``dgrad_tiles``: dgrad tile lists built ahead in a forward.
STATS = {"steps": 0, "capacity": 0, "trimmed": 0, "dgrad_tiles": 0}

#: The grouped-nf4-gemm module while a step holds the memo widened (``held``), else None.
HELD = {"ng": None}


class IndexCacheUnavailableError(RuntimeError):
    """``E4B_BACKWARD_INDEX_CACHE=1`` but grouped-nf4-gemm's upload memo is missing or turned off."""


def mode() -> str:
    """The flag as ``layer_major_step`` reads it when a step starts: ``"explicit"`` for ``E4B_BACKWARD_INDEX_CACHE=1``
    (on, and a missing memo is refused); ``"default"`` when it is unset or empty (on since lanes BIX, #2303, and BXS,
    #2307; a missing memo turns it off for the step with one warning); ``"off"`` for any other value (``0``)."""
    v = os.environ.get(ENV)
    if v is None or not v.strip():
        return "default"
    return "explicit" if v.strip() == "1" else "off"


def requested() -> bool:
    """On for a layer-major step: ``E4B_BACKWARD_INDEX_CACHE=1``, or unset (the default). ``0`` (any other value) is off."""
    return mode() != "off"


#: Set once a defaulted-on step found no usable memo and warned, so the warning is not repeated every step.
_WARNED = {"default_unavailable": False}


def capacity(n_layers: int, micro_batches: int, moe_group: int) -> int:
    """Memo entries for one layer-major step: :data:`PER_DISPATCH` per MoE dispatch, per layer.

    A layer dispatches ``ceil(M / g)`` times in the step's forward. A model's first step also runs layer-major's guards:
    the stock forward of every micro-batch (``M + 1`` calls whose routing repeats the forward's at ``g = 1``) and, at
    ``g > 1``, the split with each micro-batch alone (the stock forward's routing again). So ``M + ceil(M / g)`` per layer
    bounds the distinct dispatches either way."""
    per_layer = micro_batches + -(-micro_batches // moe_group)
    return PER_DISPATCH * n_layers * per_layer


def _memo():
    try:
        import nf4_grouped as ng
    except ImportError as e:
        raise IndexCacheUnavailableError(
            f"{ENV}=1 needs grouped-nf4-gemm (the [fast] extra): its upload memo is what holds the indices") from e
    if not isinstance(getattr(ng, "_UPLOAD_MEMO_SIZE", None), int) or \
            not isinstance(getattr(ng, "_UPLOAD_MEMO", None), collections.OrderedDict):
        raise IndexCacheUnavailableError(
            f"{ENV}=1: this grouped-nf4-gemm has no _UPLOAD_MEMO_SIZE / _UPLOAD_MEMO upload memo to widen")
    dg = getattr(ng, "_DGRAD_DEFAULT", None)
    if not callable(getattr(ng, "build_group_tiles", None)) or not (isinstance(dg, tuple) and dg and isinstance(dg[0], int)):
        raise IndexCacheUnavailableError(
            f"{ENV}=1: this grouped-nf4-gemm has no build_group_tiles / _DGRAD_DEFAULT to build the dgrad's tiles with")
    if not ng._host_reuse_enabled():
        raise IndexCacheUnavailableError(f"{ENV}=1 needs grouped-nf4-gemm's upload memo, which GNF4_HOST_REUSE=0 turns off")
    return ng


def _trim(memo, size: int) -> None:
    while len(memo) > size:
        memo.popitem(last=False)
        STATS["trimmed"] += 1


@contextlib.contextmanager
def held(entries: int):
    """Widen grouped-nf4-gemm's upload memo to ``entries`` (never below its own size) for the block, then put its size
    back and trim it to that size, oldest first."""
    ng = _memo()
    shipped = ng._UPLOAD_MEMO_SIZE
    ng._UPLOAD_MEMO_SIZE = max(shipped, int(entries))
    STATS["steps"] += 1
    STATS["capacity"] = ng._UPLOAD_MEMO_SIZE
    outer = HELD["ng"]
    HELD["ng"] = ng
    try:
        yield ng._UPLOAD_MEMO_SIZE
    finally:
        HELD["ng"] = outer
        ng._UPLOAD_MEMO_SIZE = shipped
        _trim(ng._UPLOAD_MEMO, shipped)


@contextlib.contextmanager
def step_scope(n_layers: int, micro_batches: int, moe_group: int):
    """The flag's decision for one layer-major step, its memo sized by :func:`capacity` (computed only when the cache is
    on). Off (``0``): nothing, not even the size. Explicit (``1``): :func:`held`, refusing a
    missing memo with :class:`IndexCacheUnavailableError`. Default (unset): :func:`held` when grouped-nf4-gemm's memo is
    there; when it is not (no [fast] extra, an older grouped-nf4-gemm, ``GNF4_HOST_REUSE=0``), the step runs without the
    cache after one warning: a default never fails a run the old default would have run. Yields the memo size, or
    None when the cache is off."""
    m = mode()
    if m == "default":
        try:
            _memo()
        except IndexCacheUnavailableError as e:
            if not _WARNED["default_unavailable"]:
                _WARNED["default_unavailable"] = True
                warnings.warn(f"the backward index cache (on by default) is off for this process: {e}. "
                              f"Set {ENV}=0 to silence this, or {ENV}=1 to make it an error.", RuntimeWarning,
                              stacklevel=3)
            m = "off"
    if m == "off":
        yield None
        return
    with held(capacity(n_layers, micro_batches, moe_group)) as n:
        yield n


def stage_dgrad_tiles(sizes, device) -> bool:
    """Inside ``held``, in a forward (not a checkpoint recompute), on the ``fused`` route: build the M-tiles the dgrad
    kernel will build from these ``sizes`` (``build_group_tiles(sizes, _DGRAD_DEFAULT[0], device)``, read now), so their
    upload lands in the widened memo before the backward. True when it built them. Called by ``engines/fast.py`` after a
    fused call's down projection (after it, so the gate_up-then-down twin in grouped-nf4-gemm's one-entry tile memo is
    left as it was)."""
    ng = HELD["ng"]
    if ng is None:
        return False
    from .offload import _in_backward
    if _in_backward():
        return False
    import nf4_route
    if nf4_route.train_gemm_route(device, len(sizes)) != "fused":
        return False
    dg = getattr(ng, "_DGRAD_DEFAULT", None)
    if not (isinstance(dg, tuple) and dg and isinstance(dg[0], int)):
        raise IndexCacheUnavailableError(f"{ENV}=1: this grouped-nf4-gemm has no _DGRAD_DEFAULT")
    ng.build_group_tiles(sizes, dg[0], device)
    STATS["dgrad_tiles"] += 1
    return True


def reset_index_cache_stats() -> None:
    """Zero :data:`STATS` (for tests and harnesses that measure several arms)."""
    for k in STATS:
        STATS[k] = 0
