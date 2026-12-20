# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Reusable, bounded staging for the DRAM tier's prefill route on the GPU.

When a prefill chunk sends a layer's routed DRAM experts to the GPU
(``_HybridTier.prefill_gpu_only``), the stock route gathers them out of the
host stacks into fresh pageable tensors and copies those to fresh device
tensors, once per layer per chunk. The host stacks are pageable on purpose
(the CPU tier computes on them), so each of those copies is a synchronous
copy through the driver's own bounce buffer, and every layer allocates and
frees its copies again.

:func:`enable_dram_staging` gives every patched layer of one geometry ONE
pinned host slot and ONE device slot, sized for the most DRAM experts any of
those layers can route at once, and reused for every layer and chunk:

* the routed DRAM experts' indices are read and the experts gathered into
  the pinned slot BEFORE the layer's resident (VRAM) experts are dispatched,
  (early cold indexing);
* the copy to the device slot is one ``non_blocking`` copy per segment out of
  pinned memory; the absmax segments cross in fp32 and are cast to the
  compute dtype on the device; the stock route's ``.to(device, dtype)``
  rounds the same way, to nearest even, so the bits are the same;
* two events guard the two slots. The host slot is refilled only after the
  previous copy out of it has landed (a host wait on ``landed``); the device
  slot is overwritten only after the previous layer's kernel has read it (the
  copying stream waits on ``consumed``); and the kernel waits on ``landed`` at
  its first use of the slot.

Mode ``"serial"`` issues the copy on the compute stream, after the resident
experts' work: the staging changes and nothing overlaps. It is the control
for ``"early"``.

Mode ``"early"`` issues the same copy on a side stream (one per stage) right
after the gather, BEFORE the resident experts are dispatched, so the copy runs
while they compute; the compute stream waits on ``landed`` only at the cold
kernel, the first use of the slot. The side stream only copies: every kernel
stays on the compute stream. Whole-layer prefetch (``_submit_prefetch``) is
unchanged.

OFF by default; nothing changes unless :func:`enable_dram_staging` is called
after ``enable_hybrid_tier`` (no server switch reads it yet). Every GNF4 kernel
still runs on the compute stream, so this needs nothing from the kernel
package beyond what the hybrid tier already needs, at any supported version.

The route stands down to the stock one, and counts why
(:func:`dram_staging_stats`), whenever it cannot hold its guarantees:

* ``"not_gpu_route"``: the DRAM rows are not being computed on the GPU (decode
  on the CPU bus, or the thin / offload routes, which decide per step);
* ``"nvme_rows"``: the layer's placement has NVMe experts, so a cold row may
  have a second destination;
* ``"grad"``: autograd is on. A kernel can save its weights for backward and
  the slot is overwritten by the next layer, so training never stages;
* ``"capture"``: the current stream is capturing a CUDA graph (the host waits
  are illegal there);
* ``"gptoss"``: per-expert biases ride the stock route only;
* ``"amort"``: the amortization instrument is armed (it brackets the buses
  itself);
* ``"oversize"``: more routed DRAM experts than the slot holds (only under a
  ``max_experts`` cap);
* ``"stale"``: a call gathered its experts and never computed them (it raised
  in between), counted when the next call starts.

Memory: each stage holds ``capacity`` experts' NF4 and fp32 absmax twice, in
pinned host memory and on the device, from the first call that stages until
:func:`disable_dram_staging` (``enable_dram_staging`` returns the bytes). The
paged server's footprint estimate does not price these slots yet; a server
switch for this route must add them first.

Numerics: the staged route reads the same bytes, runs the same kernel on the
same rows in the same order, and casts the absmax with the same rounding, so
its output is bitwise equal to the stock route's (``tests/test_dram_staging.py``
pins it on the CPU, through both forward bodies, with a stand-in kernel).
"""
from __future__ import annotations

import contextlib

import torch

MODES = ("serial", "early")
REFUSALS = ("not_gpu_route", "nvme_rows", "grad", "capture", "gptoss", "amort", "oversize", "stale")
_SEGMENTS = ("d_gu_p", "d_gu_a", "d_dn_p", "d_dn_a")


def _norm_device(dev) -> torch.device:
    """``cuda`` and ``cuda:0`` are one device: a stage is keyed by the explicit index."""
    d = torch.device(dev)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return d


class DramStage:
    """One pinned host slot and one device slot, shared by every layer whose
    DRAM stacks have this geometry. ``capacity`` is in experts. Both slots are
    allocated at the first call that stages, not at enable: a server that never
    turns on the GPU prefill route never holds them."""

    _event = staticmethod(lambda: torch.cuda.Event())     # tests swap in a recording event
    _new_stream = staticmethod(lambda device: torch.cuda.Stream(device=device))   # and a recording stream

    def __init__(self, geometry, capacity: int, device, mode: str = "serial"):
        if mode not in MODES:
            raise ValueError(f"dram staging mode {mode!r}: one of {MODES}")
        self.device = torch.device(device)
        self.mode = mode
        self.capacity = int(capacity)
        self.cuda = self.device.type == "cuda"
        self.geometry = tuple((tuple(shape), dtype) for shape, dtype in geometry)
        self.host = self.slot = None
        self.landed = self.consumed = None
        self.side = None                # "early": the copy stream, made with the slots
        self._copied = False            # `landed` has been recorded at least once
        self._read = False              # `consumed` has been recorded at least once
        self.n = 0
        self.pending = False            # gathered on the host, not yet copied
        self.stats = {"gathered": 0, "staged": 0, "early": 0, "copies": 0, "bytes": 0, "experts": 0,
                      "skipped": {r: 0 for r in REFUSALS}}

    @property
    def slot_bytes(self) -> int:
        """Bytes of ONE slot (the host slot and the device slot are the same size)."""
        per = 0
        for shape, dtype in self.geometry:
            n = 1
            for d in shape:
                n *= int(d)
            per += n * torch.empty((), dtype=dtype).element_size()
        return self.capacity * per

    @property
    def allocated(self) -> bool:
        return self.host is not None

    def _on_device(self):
        return torch.cuda.device(self.device) if self.cuda else contextlib.nullcontext()

    def _stream(self):
        """This stage's device's current stream; never the thread's current device's."""
        return torch.cuda.current_stream(self.device)

    def _allocate(self) -> None:
        self.host = [torch.empty((self.capacity,) + shape, dtype=dtype, pin_memory=self.cuda)
                     for shape, dtype in self.geometry]
        self.slot = [torch.empty_like(h, device=self.device) for h in self.host]
        self._make_guards()

    def _make_guards(self) -> None:
        """The two events, and in ``"early"`` the side stream. The device slot
        came from the compute stream's pool and the side stream writes it, so
        each slot tensor is marked as used by the side stream: if the stage is
        ever freed with a side copy still queued (a call abandoned after its
        early issue), the allocator waits for that copy before reusing it."""
        if self.cuda:
            self.landed, self.consumed = self._event(), self._event()
            if self.mode == "early":
                self.side = self._new_stream(self.device)
                for t in self.slot:
                    t.record_stream(self.side)

    def skip(self, why: str) -> None:
        self.stats["skipped"][why] += 1

    def gather(self, sources, routed) -> None:
        """Gather the routed experts into the host slot (a host wait first,
        until the previous copy out of it has landed)."""
        n = int(routed.numel())
        if not 0 < n <= self.capacity:
            raise ValueError(f"{n} routed DRAM experts for a staging slot of {self.capacity}")
        if not self.allocated:
            self._allocate()
        if self._copied:
            self.landed.synchronize()
        self.pending = False
        for src, buf in zip(sources, self.host):
            torch.index_select(src, 0, routed, out=buf[:n])
        self.n = n
        self.pending = True
        self.stats["gathered"] += 1
        self.stats["experts"] += n

    def issue(self, stream=None) -> None:
        """Copy the gathered experts to the device slot, on ``stream`` (this
        stage's device's current stream when None), after the previous reader of
        the slot is done. ``landed`` is recorded even if a copy raises, so the
        next gather's host wait covers whatever was queued."""
        if not self.pending:
            raise RuntimeError("dram staging: nothing gathered to copy")
        n = self.n
        self.pending = False
        with self._on_device():
            cs = (stream if stream is not None else self._stream()) if self.cuda else None
            if self.cuda and self._read:
                cs.wait_event(self.consumed)
            ctx = torch.cuda.stream(cs) if self.cuda else contextlib.nullcontext()
            try:
                with ctx:
                    for h, d in zip(self.host, self.slot):
                        d[:n].copy_(h[:n], non_blocking=self.cuda)
                        self.stats["copies"] += 1
                        self.stats["bytes"] += n * h[0].numel() * h.element_size()
            finally:
                if self.cuda:
                    self.landed.record(cs)
                    self._copied = True

    def issue_early(self) -> None:
        """``"early"``: copy on the side stream now, before the resident experts
        are dispatched (on the CPU, where there are no streams, a plain copy).
        The side stream first waits for the compute stream as it stands, which
        holds no work of this layer yet: it orders the copy after everything
        that came before it (the slot's first allocation included) without
        waiting for the resident experts it is meant to overlap."""
        if self.cuda:
            with self._on_device():
                self.side.wait_stream(self._stream())
        self.issue(self.side if self.cuda else None)
        self.stats["early"] += 1

    def use(self, compute_dtype):
        """The four device segments of this call, absmax in the compute dtype;
        the stage's device's current stream waits for the copy first."""
        if self.pending:
            raise RuntimeError("dram staging: the gathered experts were never copied")
        if self.cuda:
            with self._on_device():
                self._stream().wait_event(self.landed)
        p, a, q, b = (s[:self.n] for s in self.slot)
        self.stats["staged"] += 1
        return p, a.to(compute_dtype), q, b.to(compute_dtype)

    def finish(self) -> None:
        """The current stream's reads of the device slot are queued: the next
        copy into it waits for them. Called even when the kernel raised."""
        if self.cuda:
            with self._on_device():
                self.consumed.record(self._stream())
            self._read = True

    def quiesce(self) -> None:
        """Wait for every queued use of the slots, before they are freed."""
        if self.cuda and self.allocated:
            torch.cuda.synchronize(self.device)


def _geometry(st) -> tuple:
    return tuple((tuple(getattr(st, a).shape[1:]), getattr(st, a).dtype) for a in _SEGMENTS)


def _routable(st) -> int:
    """The most DRAM experts this layer can route to the GPU in one call: its
    DRAM experts that are not hot (in controller mode every expert has a DRAM
    copy, so the hot ones must not count)."""
    return int((st.is_dram & ~st.is_hot).sum())


def _tiers(model) -> list:
    from .hybrid import _HybridTier
    return [m._hot_residency for m in model.modules()
            if isinstance(getattr(m, "_hot_residency", None), _HybridTier)]


def enable_dram_staging(model, mode: str = "serial", *, max_experts: int | None = None,
                        allocate: bool = False) -> dict:
    """Attach the staging route to every hybrid-tier layer with a DRAM tier.

    One stage per (device, stack geometry), sized for the largest routable
    DRAM set among its layers, capped by ``max_experts`` when given (a call
    that routes more stands down to the stock route as ``"oversize"``).
    Returns ``{"layers", "stages", "host_bytes", "device_bytes", "mode"}``:
    the bytes the slots hold, allocated at the first call that stages, or
    here with ``allocate=True`` (so a shortage of pinned or device memory
    raises now, and no call pays the allocation), and held until
    :func:`disable_dram_staging`. ``layers`` 0 means
    nothing was attached (no hybrid tier, or no DRAM experts anywhere):
    record it, never infer it from timings."""
    if mode not in MODES:
        raise ValueError(f"dram staging mode {mode!r}: one of {MODES}")
    if max_experts is not None and int(max_experts) < 1:
        raise ValueError(f"max_experts={max_experts!r}: at least 1")
    disable_dram_staging(model)
    groups: dict = {}
    for st in _tiers(model):
        n = _routable(st)
        if n == 0:
            continue
        groups.setdefault((_norm_device(st.device), _geometry(st)), []).append((st, n))
    stages = []
    layers = 0
    for (dev, geo), members in groups.items():
        cap = max(n for _, n in members)
        if max_experts is not None:
            cap = min(cap, int(max_experts))
        stage = DramStage(geo, cap, dev, mode)
        stages.append(stage)
        for st, _ in members:
            st._dram_stage = stage
            st._staged = None
            st._cold_early = st._stage_cold_early
            layers += 1
    model._e4b_dram_stages = stages
    if allocate:
        for stage in stages:
            stage._allocate()
    return {"layers": layers, "stages": len(stages), "mode": mode,
            "host_bytes": sum(s.slot_bytes for s in stages),
            "device_bytes": sum(s.slot_bytes for s in stages)}


def disable_dram_staging(model) -> int:
    """Detach the staging route and free its slots (after every queued use of
    them); returns the layers it was attached to. ``disable_hybrid_tier``
    calls it."""
    for s in getattr(model, "_e4b_dram_stages", ()):
        s.quiesce()
    n = 0
    for st in _tiers(model):
        if "_cold_early" in st.__dict__:
            n += 1
        for attr in ("_cold_early", "_dram_stage", "_staged"):
            st.__dict__.pop(attr, None)
    if hasattr(model, "_e4b_dram_stages"):
        del model._e4b_dram_stages
    return n


def dram_staging_stats(model) -> dict:
    """Cumulative counters over the model's stages: ``staged`` counts calls
    computed from the slot, ``gathered`` host gathers (a gather whose call
    never used it is also a ``"stale"`` stand-down), ``early`` copies issued
    on the side stream before the resident dispatch, then copies, bytes
    copied, experts gathered, and the stand-downs by reason."""
    out = {"stages": 0, "allocated": 0, "gathered": 0, "staged": 0, "early": 0, "copies": 0, "bytes": 0, "experts": 0,
           "skipped": {r: 0 for r in REFUSALS}}
    for s in getattr(model, "_e4b_dram_stages", ()):
        out["stages"] += 1
        out["allocated"] += int(s.allocated)
        for k in ("gathered", "staged", "early", "copies", "bytes", "experts"):
            out[k] += s.stats[k]
        for r, v in s.stats["skipped"].items():
            out["skipped"][r] += v
    return out
