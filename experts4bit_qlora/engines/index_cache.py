# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Device-resident backward indices for the layer-major step (``E4B_BACKWARD_INDEX_CACHE=1``; opt-in, default off).

Each MoE layer's fused training call hands grouped-nf4-gemm its routing as host integer lists (the group sizes and
expert ids that size the launch grid; ``engines/fast.py``, ``fused_experts_train_forward``). grouped-nf4-gemm turns the
lists it needs on the device into int32 tensors with one pinned host-to-device copy per call site
(``nf4_grouped.to_device_i32``): the route plan's sizes and ids, the LoRA delta's bucket plan, the M-tiles. Under
gradient checkpointing a layer's recompute and its backward ask for the same integers again, and grouped-nf4-gemm
already returns the device tensor an identical earlier upload produced: a value-keyed memo (``_UPLOAD_MEMO``, on by
default since its TC1 amendment 20, ``GNF4_HOST_REUSE``). The memo keeps 8 entries (``_UPLOAD_MEMO_SIZE``), a window
that covers one layer's gate_up-then-down twin and nothing more. By the time ``layer_major_step``'s single backward
reaches a layer, every other layer's forward has gone through the memo, so the recompute uploads its integers again.

Under backward prefetch (``E4B_BACKWARD_PREFETCH=1``, ``engines/offload.py``) those uploads are made on the compute
stream right after the next layer's expert copy (about 340 MB on P140) is issued on the side stream. Lane BPC
(``bench/bpc/RESULTS-bpc.md``) measured on one RTX 5090 that a 64 KiB pinned upload issued behind such a copy waits for
all of it, and a 512 B one does not. If the backward's uploads wait, every kernel after them waits too, and the copy
overlaps nothing; lane BPH measured the device's busy time the same with the prefetch on and off.

**What the flag does.** For one ``layer_major_step`` (its forward, its first-step guards and its backward) it widens
grouped-nf4-gemm's upload memo to :func:`capacity` entries, enough for every distinct upload the step makes, so the
forward's device index tensors stay alive through the backward and the recompute and the backward take them back
instead of uploading. When the step ends (normally or by a raise) the memo's size is put back and the memo is trimmed
to it, oldest first, so the next step starts where it would have with the flag off: the same 8 most recently used keys
(an LRU of 8 and an LRU of N trimmed to 8 hold the same keys), and the step's other index tensors are freed.

**Values do not change.** A memo hit returns a tensor holding the very integers the miss would have uploaded (the key is
those integers, their split and the device and current stream; ``nf4_grouped._to_device_i32``), and no caller writes
to it (grouped-nf4-gemm's contract). So every kernel reads the same values; outputs and gradients are the bytes they
were. A recompute that routes differently simply misses and uploads, as with the flag off.

**Memory.** At most :func:`capacity` entries, each one int32 device tensor holding one call's integers, so the bound
is ``capacity x 4 B x`` the largest call's integer count (plus the allocator's rounding to 512 B blocks). On P140 (128
experts, so at most 128 groups) the largest call is the bucket plan's three lists of at most 128 integers, 1,536 B, and
a 48-layer step of four micro-batches at ``moe_group=1`` has a capacity of 1,536 entries: at most 2,359,296 B
(2.25 MiB). Freed when the step ends.

**Where it applies.** ``layer_major_step`` only (``engines/layer_major.py``). The flag is read when a step starts, so a
process can turn it on and off between steps. It needs grouped-nf4-gemm's upload memo: a grouped-nf4-gemm without
``_UPLOAD_MEMO_SIZE`` and ``_UPLOAD_MEMO``, or ``GNF4_HOST_REUSE=0`` (the memo off), refuses with
:class:`IndexCacheUnavailableError` rather than running a step the flag cannot change.
"""
from __future__ import annotations

import collections
import contextlib
import os

ENV = "E4B_BACKWARD_INDEX_CACHE"

#: Distinct uploads one MoE dispatch may make, with room to spare. P140's default routes make two: the route plan's
#: ``(sizes, expert_ids)`` (the single-block LoRA plan uploads the same integers, so it is the same key) and the
#: bucketed LoRA plan's ``(rows, ids in bucket order, bucket starts)``; the M-tiles of the fused-kernel route a third.
PER_DISPATCH = 4

#: Cumulative over the process. ``steps``: steps run with the flag on; ``capacity``: the last step's memo size;
#: ``trimmed``: entries dropped when steps ended.
STATS = {"steps": 0, "capacity": 0, "trimmed": 0}


class IndexCacheUnavailableError(RuntimeError):
    """``E4B_BACKWARD_INDEX_CACHE=1`` but grouped-nf4-gemm's upload memo is missing or turned off."""


def requested() -> bool:
    """``E4B_BACKWARD_INDEX_CACHE=1``. Anything else is off."""
    return os.environ.get(ENV, "0").strip() == "1"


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
    try:
        yield ng._UPLOAD_MEMO_SIZE
    finally:
        ng._UPLOAD_MEMO_SIZE = shipped
        _trim(ng._UPLOAD_MEMO, shipped)


def reset_index_cache_stats() -> None:
    """Zero :data:`STATS` (for tests and harnesses that measure several arms)."""
    for k in STATS:
        STATS[k] = 0
