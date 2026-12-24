# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Route-plan reuse across checkpoint recomputation (``E4B_ROUTE_PLAN_REUSE=1``; opt-in, default off).

Under gradient checkpointing each MoE layer's fused training forward (``engines/fast.py``,
``fused_experts_train_forward``) runs twice: in the checkpointed forward, and again in the recompute just before that
layer's backward. Both runs build the same dispatch plan from the router's top-k: a stable argsort of the flattened
slots, the source token of each sorted row, and the host-side group sizes and expert ids that size the grouped kernels'
launch grid. That last part is one device-to-host read per layer pass, the one TC1 amendment 10 left in place
(``bench/h2h-2026-10-02/tc1/RESULTS-tc1-syncab.md``); the per-group row offsets are derived from the sizes inside
grouped-nf4-gemm, which this module does not touch.

With the flag on, e4b's own checkpoint (``engines/ckpt_offload.py``: the reentrant checkpoint, with or without its
inputs in host memory) gives every checkpoint invocation a scope of its own. The invocation's first call records each
MoE call's plan, in call order; its second call, the recompute, takes them back in the same order instead of building
them again. Nothing else changes: the router still runs in the recompute (its scores are differentiable and feed the
combine), and every kernel downstream reads the same values, so the outputs and gradients are the bytes they were.

**The check.** The recompute's routes must equal the forward's, and a reused plan is only right when they do. A host
check would be a device-to-host read per recompute, the very read this removes. So the check stays on the device: each
reuse ORs ``(recomputed top-k != recorded top-k).any()`` into a flag (no host read), and the flag is read ONCE, when
the backward that ran the recomputes finishes (an autograd final callback): one host read per backward in place of one
per recomputed layer pass. A non-zero flag raises :class:`RoutePlanMismatchError` out of ``backward()``, turns reuse
off for the rest of the process, and says to discard this step's gradients and run the step again; the retry builds
every plan afresh, as with the flag off. A recompute whose top-k has another shape, or another expert count, never
reuses (that is known on the host for free) and is counted in :data:`STATS`.

**What a plan holds.** The argsort permutation and the token rows (the forward's own tensors), the host sizes and
expert ids, and a copy of the forward's top-k in the narrowest integer type that holds the expert ids (one byte per
slot at 128 experts), for the check. Never a staged expert weight: a tensor held past its layer's eviction keeps that
layer's device copy alive, which is how holding weights on the autograd context OOMed at 22.41 GB (``engines/fast.py``,
``weights_fn``). The scope drops its plans when the recompute returns, so nothing is held after the backward.

**Where it applies.** Only inside e4b's checkpoint, the default under ``enable_fast_train`` (``E4B_CKPT_OFFLOAD`` unset,
``reentrant`` or ``1``). Hugging Face's non-reentrant checkpoint (``E4B_CKPT_OFFLOAD=0``), layers that
``E4B_MOE_KEEP_LAYERS`` keeps out of checkpointing, and every non-training path build their plans as before. The flag is
read when a checkpoint is entered, so a process can turn it on and off between steps.

**Shared builds** (:func:`shared_builds`; used by ``layer_major_step(..., route_group=g)``, never on by itself). Several
micro-batches' top-k tensors for one layer, known before any of its expert calls, can have their plans built together:
one stable sort of the slots keyed by (micro-batch, expert), one host read of the counts, then each micro-batch's own
order, token rows, sizes and expert ids cut out of the result. Every value is the integer its own build would have
returned, so nothing downstream can tell; ``g`` host reads become one. The merged build runs on the first request, and a
call that never asks (a recompute that reuses its plan, an expert module that is not the fused one) costs nothing.
"""
from __future__ import annotations

import contextlib
import os
import threading
import weakref

import torch

ENV = "E4B_ROUTE_PLAN_REUSE"

#: Counters for a training census, cumulative over the process. ``built``: plans built (every path, flag on or off);
#: ``recorded``: built in a scope's first call; ``reused``: taken back in its recompute; ``fresh``: built inside a scope
#: with nothing to take back; ``shape_fallback``: a recompute whose top-k shape or expert count differed, built afresh;
#: ``checks``: end-of-backward flag reads; ``mismatches``: reads that found a reused plan's routes differed;
#: ``disabled``: why reuse is off for the process, or None.
STATS = {"built": 0, "recorded": 0, "reused": 0, "fresh": 0, "shape_fallback": 0, "checks": 0, "mismatches": 0,
         "disabled": None}


#: :func:`shared_builds` counters, cumulative over the process. ``builds``: merged builds, one host read each; ``plans``:
#: plans handed out of them, each a build (and a read) its own call did not make.
SHARED_STATS = {"builds": 0, "plans": 0}


class RoutePlanMismatchError(RuntimeError):
    """A checkpoint recompute routed differently from its forward while a recorded plan was reused: this backward's
    gradients are not valid. Discard them and run the step again; reuse is off for the rest of the process."""


def reuse_requested() -> bool:
    """``E4B_ROUTE_PLAN_REUSE=1`` and reuse not turned off by a mismatch in this process. Anything but ``1`` is off."""
    return os.environ.get(ENV, "0").strip() == "1" and STATS["disabled"] is None


def reset_route_plan_reuse() -> None:
    """Zero :data:`STATS` and clear a mismatch's turn-off (for tests and harnesses that measure several arms)."""
    for k in STATS:
        STATS[k] = None if k == "disabled" else 0
    for k in SHARED_STATS:
        SHARED_STATS[k] = 0
    for flag in _FLAGS.values():
        flag.zero_()
    _DIRTY.clear()
    _QUEUED.clear()


class _Plan:
    __slots__ = ("plan", "check", "shape", "experts")

    def __init__(self, plan, top_k_index, experts):
        self.plan = plan
        self.check = top_k_index.to(_check_dtype(experts), copy=True)
        self.shape = tuple(top_k_index.shape)
        self.experts = experts


class _Scope:
    """One checkpoint invocation's plans. ``calls`` counts the wrapped function's calls: 1 records, 2 reuses."""

    __slots__ = ("plans", "pos", "calls", "__weakref__")

    def __init__(self):
        self.plans = []
        self.pos = 0
        self.calls = 0


_TLS = threading.local()
_LIVE: "weakref.WeakSet" = weakref.WeakSet()
_FLAGS: dict = {}           # device -> 0-dim bool: some reused plan's routes differed since the last read
_DIRTY: set = set()         # devices whose flag a reuse touched since the last read
_QUEUED: set = set()        # graph tasks with an end-of-backward read queued


def _check_dtype(experts: int):
    if experts <= 256:
        return torch.uint8
    if experts <= 32768:
        return torch.int16
    return torch.int32


def live_plan_count() -> int:
    """Plans held by any live scope (0 after every backward has consumed its recomputes)."""
    return sum(sum(p is not None for p in s.plans) for s in list(_LIVE))


def scoped(fn):
    """``fn`` itself when reuse is off, so the checkpoint runs exactly as before. Otherwise a wrapper with a fresh scope:
    its first call records the MoE dispatch plans built inside it, its second call (the recompute) reuses them, and
    after the second call the scope holds nothing."""
    if not reuse_requested():
        return fn
    scope = _Scope()
    _LIVE.add(scope)

    def run(*args, **kwargs):
        scope.calls += 1
        scope.pos = 0
        stack = getattr(_TLS, "stack", None)
        if stack is None:
            stack = _TLS.stack = []
        stack.append(scope)
        try:
            return fn(*args, **kwargs)
        finally:
            stack.pop()
            if scope.calls >= 2:
                scope.plans.clear()
    return run


class _Shared:
    """The plans of several top-k tensors, built together on the first request and handed out once each."""

    __slots__ = ("indices", "plans", "experts")

    def __init__(self, indices):
        self.indices = list(indices)
        self.plans = None
        self.experts = None

    def _build(self, experts):
        from .fast import _dispatch_plan
        k = self.indices[0].shape[1]
        merged = torch.cat([idx.to(torch.int64) + m * experts for m, idx in enumerate(self.indices)])
        order, token_rows, sizes, ids = _dispatch_plan(merged, k, len(self.indices) * experts)
        SHARED_STATS["builds"] += 1
        # The sort is stable and its key orders by micro-batch first, so micro-batch m's slots are one run of the order, in
        # the order its own sort gives them; the ids are ascending, so its groups are one run of the lists too.
        self.plans, self.experts, at, t0 = [], experts, 0, 0
        for m, idx in enumerate(self.indices):
            t = idx.shape[0]
            mine = [(n, e - m * experts) for n, e in zip(sizes[at:], ids[at:]) if e < (m + 1) * experts]
            at += len(mine)
            self.plans.append((order[t0 * k:(t0 + t) * k] - t0 * k, token_rows[t0 * k:(t0 + t) * k] - t0,
                               [n for n, _ in mine], [e for _, e in mine]))
            t0 += t

    def take(self, top_k_index, experts):
        """The plan of ``top_k_index`` if it is one of these tensors (the object, not its values) and not yet taken."""
        m = next((m for m, idx in enumerate(self.indices) if idx is top_k_index), None)
        if m is None:
            return None
        if self.plans is None:
            self._build(experts)
        plan, self.plans[m] = self.plans[m], None
        if plan is None or self.experts != experts:
            return None
        SHARED_STATS["plans"] += 1
        return plan


@contextlib.contextmanager
def shared_builds(indices):
    """Inside the block, :func:`dispatch_plan` builds the plans of ``indices`` (the ``[tokens, k]`` top-k tensors of one
    layer's coming expert calls, matched by identity) together, with one host read (module docstring). One tensor, or
    tensors that differ in ``k``, dtype or device, are left to their own builds. Not nested."""
    indices = list(indices)
    if getattr(_TLS, "shared", None) is not None:
        raise RuntimeError("shared_builds: already inside one")
    alike = {(i.shape[1], i.dtype, i.device) for i in indices}
    _TLS.shared = _Shared(indices) if len(indices) > 1 and len(alike) == 1 else None
    try:
        yield
    finally:
        _TLS.shared = None


def dispatch_plan(top_k_index, experts: int, build):
    """The dispatch plan ``build()`` returns -- or, in a checkpoint recompute under ``E4B_ROUTE_PLAN_REUSE=1``, the plan
    the same call recorded in the checkpointed forward, its routes checked on the device (see the module docstring).
    Inside :func:`shared_builds`, ``build`` is a share of one merged build."""
    shared = getattr(_TLS, "shared", None)
    if shared is not None:
        own = build

        def build():
            plan = shared.take(top_k_index, experts)
            return own() if plan is None else plan
    stack = getattr(_TLS, "stack", None)
    if not stack:
        STATS["built"] += 1
        return build()
    scope = stack[-1]
    if scope.calls == 1:
        STATS["built"] += 1
        plan = build()
        scope.plans.append(_Plan(plan, top_k_index, experts))
        STATS["recorded"] += 1
        return plan
    if scope.calls == 2 and scope.pos < len(scope.plans) and STATS["disabled"] is None:
        rec = scope.plans[scope.pos]
        scope.plans[scope.pos] = None              # handed over: the recompute's autograd keeps what it needs
        scope.pos += 1
        if rec is not None and rec.shape == tuple(top_k_index.shape) and rec.experts == experts \
                and rec.check.device == top_k_index.device:
            _flag_if_routes_differ(top_k_index, rec.check)
            STATS["reused"] += 1
            return rec.plan
        STATS["shape_fallback"] += 1
    else:
        STATS["fresh"] += 1
    STATS["built"] += 1
    return build()


def _flag_if_routes_differ(top_k_index, check) -> None:
    dev = top_k_index.device
    flag = _FLAGS.get(dev)
    if flag is None:
        flag = _FLAGS[dev] = torch.zeros((), dtype=torch.bool, device=dev)
    flag.logical_or_(torch.ne(top_k_index, check).any())      # stays on the device: no host read here
    _DIRTY.add(dev)
    task_id = getattr(torch._C, "_current_graph_task_id", None)
    task = task_id() if task_id is not None else -1
    if task < 0:                                                 # not inside a backward (or no task ids): read it now
        check_route_plans()
        return
    if task in _QUEUED:
        return
    torch.autograd.Variable._execution_engine.queue_callback(lambda: _end_of_backward(task))
    _QUEUED.add(task)


def _end_of_backward(task) -> None:
    _QUEUED.discard(task)
    check_route_plans()


def check_route_plans() -> None:
    """Read the mismatch flag of every device a reuse touched since the last read (one host read each) and raise
    :class:`RoutePlanMismatchError` if any reused plan's routes differed. Runs on its own at the end of every backward
    that reused a plan; a harness may call it too."""
    if not _DIRTY:
        return
    bad = []
    for dev in list(_DIRTY):
        flag = _FLAGS[dev]
        if bool(flag.item()):                                     # the one host read per backward
            bad.append(str(dev))
            flag.zero_()
    _DIRTY.clear()
    STATS["checks"] += 1
    if bad:
        STATS["mismatches"] += 1
        STATS["disabled"] = f"a checkpoint recompute routed differently from its forward on {', '.join(bad)}"
        raise RoutePlanMismatchError(
            f"E4B_ROUTE_PLAN_REUSE: a checkpoint recompute on {', '.join(bad)} chose other experts than its forward "
            "did, and the forward's dispatch plan was reused for it, so this backward's gradients are not valid. "
            "Discard them (zero the gradients) and run the step again. Route-plan reuse is now off for this process; "
            "the retry builds every plan afresh, as with the flag off. A router that draws noise in training, or a "
            "checkpoint that does not restore the RNG state, routes differently in its recompute.")
