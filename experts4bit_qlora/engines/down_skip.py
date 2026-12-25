# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Skip the down projection's forward in the checkpoint recompute (``E4B_DOWN_SKIP=1``; opt-in, default off).

Under gradient checkpointing each MoE layer's fused training forward (``engines/fast.py``,
``fused_experts_train_forward``) runs twice: in the checkpointed forward, and again in the recompute just before that
layer's backward. The recompute's output is never read: the backward needs the layer's saved tensors, not its value.
Gate/up must be rebuilt (SwiGLU's backward reads its pre-activation, both adapters read their inputs), but the down
projection's output ``D`` has one backward consumer only, the routing-weight gradient ``gw_i = g_t . D_i``
(``_ScatterCombine``'s backward). So with the flag on, the recompute skips:
- the down projection's frozen grouped GEMM;
- the ``out + delta`` add;
- the combine's forward (its zero fill, scatter, sum and cast).
It still computes the down adapter's delta (its backward needs that node's saved state; the delta is rank r and cheap)
and returns a NaN placeholder in place of the layer's MoE output.

**The backward (:class:`_DownSkipCombine`).** It gives every input the bytes the full path would:
- the down gradient ``gdown`` is ``_ScatterCombine``'s, op for op (it reads the incoming gradient and the weights only);
- the down adapter's delta receives ``gdown``, as the add's backward gives it;
- the frozen projection's input gradient is grouped-nf4-gemm's own ``FusedGroupedNf4.backward`` run on ``gdown``, with
  the context its forward would have set (the same route, ``weights_fn``, sizes and ids), so the same kernel runs on the
  same operands.
Only the routing-weight gradient is rebuilt another way: ``g_t . D_i = (W_d^T g_t) . h_i + g_t . delta_i``, and the
frozen dgrad already holds ``W_d^T (w_i g_t)``, so ``gw_i = (dgrad_i . h_i) / w_i + g_t . delta_i`` in fp32. That is
mathematically the full path's value, not its bytes (the full path rounds ``D`` to bf16 first; this rounds
``w_i g_t`` and the dgrad to bf16). It flows through the router into ``dL/dx``, so every gradient upstream of a layer's
router moves at the bf16 level. What stays byte-identical: every loss of the step's forward (the first forward is
untouched), and, given the same incoming gradient, every gradient of a layer's expert adapters and of its expert-path
input. A routing weight that is exactly zero cannot be divided by: each recompute ORs ``(w == 0).any()`` into a device
flag, read once when the backward ends; a set flag raises :class:`DownSkipZeroWeightError` and turns the skip off for the
process (discard the step's gradients and run it again).

**The probe.** The skip is right only when nothing reads the MoE output's value in the backward: a residual add reads
nothing, a norm after the MoE block (Gemma-family) reads it. Eligibility is decided per module on structure, never by
model name. The first recompute of each module runs the skip under hooks:
- a saved-tensors hook looks at every tensor saved for the backward after the placeholder exists: a floating tensor
  holding NaN is a reader, and so is any non-floating one (a mask or indices, which can carry the placeholder's value
  without its NaN), so an op that saves one after the MoE block makes the layer ineligible, conservatively, whether or
  not it depends on the MoE output (a dropout mask or a second router's indices after the block refuse the layer too:
  the gradients stay right, the layer recomputes in full);
- gradient hooks look at the layer input's gradient: NaN there, with no NaN in the gradient reaching the layer's output,
  is a reader the saved-tensors hook could not see (an op that keeps its input on its context). With NaN already in the
  incoming gradient the probe proves nothing, and the module stays unprobed.
The findings are read when the backward ends, so every layer of one backward is judged in it. A reader marks those
modules ineligible for the process (they recompute in full from then on) and raises :class:`DownSkipProbeError`
(discard the step's gradients and run it again); a reader the gradient hook finds below another one is found in a later
step. A clean probe marks the module eligible, and its later recomputes run without hooks. The placeholder stays NaN.
The hooks are installed only for a recompute that would probe a module, so a refused module costs nothing.

**Where it applies.** Only inside e4b's checkpoint (``engines/ckpt_offload.py``: the reentrant checkpoint, with or
without its inputs in host memory), in its second call (the recompute), for an ``ExpertsLoRA`` patched by
``enable_fast_train``, and only when the installed grouped-nf4-gemm composes ``fused_grouped_lora`` as this module
reproduces it (:func:`gnf4_contract`; a mismatch is a refusal with its reason in :data:`STATS`, and the full path runs).
Hugging Face's checkpoint (``E4B_CKPT_OFFLOAD=0``), layers ``E4B_MOE_KEEP_LAYERS`` keeps, the first forward and every
non-training path run as before. It composes with ``E4B_ROUTE_PLAN_REUSE`` and with ``layer_major_step(moe_group=g)``.
With the flag off the checkpoint receives the function itself.

**Memory.** Between the recompute and the layer's backward the skip holds the bf16 delta in place of the bf16 down
output (the same bytes) and, in addition, the down projection's input ``[rows, intermediate]`` (a third of the down
output's size at Qwen3-30B-A3B's shapes); the full path's fp32 product of the frozen GEMM, the add and the combine's fp32
buffer are never made. The routing-weight dot runs over the combine's row chunks when the combine chunks.

**Residency.** Unchanged: the skip happens inside the patched forward, after the offload pre-hook has staged the layer,
and the dgrad re-reads the staged weights through the same ``weights_fn`` (the NVMe stage guard included).
"""
from __future__ import annotations

import inspect
import os
import re
import threading
import types
import weakref

import torch

from .second_gradient import UNFUSED, refuse_second_gradient

ENV = "E4B_DOWN_SKIP"

#: Counters for a training census, cumulative over the process. ``forwards``: MoE passes recorded in a scope's first call;
#: ``skipped``: recompute passes that skipped the down projection; ``full``: recompute passes that ran in full with the
#: flag on (an ineligible module, a refusal, nothing recorded); ``probes``: recompute passes run under the probe's hooks
#: (a module is probed until the end of the backward that proves it); ``probe_failures``: backwards whose probe found a
#: reader; ``checks``: end-of-backward flag reads; ``zero_weights``: reads that found a zero routing weight;
#: ``refused``: reason -> count for the full recomputes; ``disabled``: why the skip is off for the process, or None.
STATS = {"forwards": 0, "skipped": 0, "full": 0, "probes": 0, "probe_failures": 0, "checks": 0, "zero_weights": 0,
         "refused": {}, "disabled": None}


class DownSkipProbeError(RuntimeError):
    """A probed recompute found that something reads the MoE output's value in the backward: this backward's gradients
    are not valid. Discard them and run the step again; the module recomputes in full from now on."""


class DownSkipZeroWeightError(RuntimeError):
    """A routing weight was exactly zero in a skipped recompute, so its routing-weight gradient could not be rebuilt:
    this backward's gradients are not valid. Discard them and run the step again; the skip is off for the process."""


def requested() -> bool:
    """``E4B_DOWN_SKIP=1`` and the skip not turned off in this process. Anything but ``1`` is off."""
    return os.environ.get(ENV, "0").strip() == "1" and STATS["disabled"] is None


def reset_down_skip(probes: bool = True) -> None:
    """Zero :data:`STATS` and clear a turn-off; ``probes=True`` also forgets every module's probe result (for tests and
    harnesses that measure several arms; a harness keeps the probes with ``probes=False``)."""
    for k in STATS:
        STATS[k] = None if k == "disabled" else ({} if k == "refused" else 0)
    _FLAGS.clear()
    _DIRTY.clear()
    _QUEUED.clear()
    _PENDING.clear()
    if probes:
        _ELIGIBLE.clear()


def _refuse(reason: str) -> None:
    STATS["full"] += 1
    STATS["refused"][reason] = STATS["refused"].get(reason, 0) + 1


# --------------------------------------------------------------------------- #
# the scope: one checkpoint invocation; call 1 is the forward, call 2 the recompute
# --------------------------------------------------------------------------- #

class _Scope:
    __slots__ = ("calls", "pos", "records", "probing", "armed", "tainted", "incoming_nan", "__weakref__")

    def __init__(self):
        self.calls = 0
        self.pos = 0
        self.records = []        # per MoE call of the first call: (module, the down projection's output dtype)
        self.probing = []        # modules this recompute probes
        self.armed = False       # a probe placeholder exists: the saved-tensors hook looks from here on
        self.tainted = []        # what the probe found
        self.incoming_nan = False  # the gradient reaching this layer's output already held NaN (a layer above's reader)


_TLS = threading.local()
#: module -> True (eligible) / False (ineligible), decided by its first probed recompute in this process.
_ELIGIBLE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _top():
    stack = getattr(_TLS, "stack", None)
    return stack[-1] if stack else None


def scoped(fn):
    """``fn`` itself when the skip is off, so the checkpoint runs exactly as before. Otherwise a wrapper with a fresh
    scope: its first call records each MoE call's down output dtype, its second call (the recompute) skips each recorded
    call's down projection, probing every module not probed yet in this process."""
    if not requested():
        return fn
    scope = _Scope()

    def run(*args, **kwargs):
        scope.calls += 1
        scope.pos = 0
        stack = getattr(_TLS, "stack", None)
        if stack is None:
            stack = _TLS.stack = []
        probing = scope.calls == 2 and torch.is_grad_enabled() and any(_would_probe(m) for m, _ in scope.records)
        stack.append(scope)
        try:
            if not probing:
                return fn(*args, **kwargs)
            return _probed_call(scope, fn, args, kwargs)
        finally:
            stack.pop()
            if scope.calls >= 2:
                scope.records.clear()
    return run


def _would_probe(mod) -> bool:
    """A recompute of ``mod`` would run under the probe: not probed yet, and not refused for another reason."""
    return (mod not in _ELIGIBLE and STATS["disabled"] is None and gnf4_contract() is None
            and getattr(mod, "down_lora_A", None) is not None and getattr(mod, "down_lora_B", None) is not None
            and getattr(mod, "lora_groups", None) is None)


def _probed_call(scope, fn, args, kwargs):
    """The recompute with the probe's hooks (module docstring). Nothing raises here: the findings are read when the
    backward ends, after the graph has run, so a failed probe holds nothing past the backward."""
    def pack(t):
        if scope.armed and torch.is_tensor(t) and t.numel():
            if not (t.is_floating_point() or t.is_complex()):
                scope.tainted.append(f"an op after the MoE block saves a {t.dtype} tensor of shape {tuple(t.shape)} "
                                     "for its backward, which can carry the MoE output's value without its NaN")
            elif bool(torch.isnan(t).any()):
                scope.tainted.append(f"a tensor of shape {tuple(t.shape)} saved for the backward holds the "
                                     "placeholder's NaN")
        return t.detach()            # detached: no reference cycle through the node that saved it

    def unpack(t):
        return t

    for a in list(args) + list(kwargs.values()):
        if torch.is_tensor(a) and a.requires_grad:
            a.register_hook(lambda g, scope=scope: _check_grad(scope, g))
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        out = fn(*args, **kwargs)
    for o in (out if isinstance(out, (tuple, list)) else (out,)):
        if torch.is_tensor(o) and o.requires_grad:
            o.register_hook(lambda g, scope=scope: _check_incoming(scope, g))
    if scope.probing:
        STATS["probes"] += len(scope.probing)
        _PENDING.setdefault(_queue_end_of_backward(), []).append(scope)
    return out


def _nan(g) -> bool:
    return torch.is_tensor(g) and g.is_floating_point() and bool(torch.isnan(g).any())


def _check_incoming(scope, g):
    if _nan(g):
        scope.incoming_nan = True
    return g


def _check_grad(scope, g):
    if _nan(g) and not scope.incoming_nan:
        scope.tainted.append("a gradient of the checkpointed layer's input holds NaN")
    return g


def _probe_error(why) -> DownSkipProbeError:
    return DownSkipProbeError(
        f"E4B_DOWN_SKIP: the probe found a reader of the MoE output in the backward ({why}), so this backward's "
        "gradients are not valid. Discard them (zero the gradients) and run the step again: the module(s) probed now "
        "recompute in full for the rest of the process. A norm or any other op after the MoE block whose backward reads "
        "its output makes a layer ineligible.")


def note_forward(lora_mod, down) -> None:
    """The fused forward's hook after its down projection: in a scope's first call, record the call (the module and the
    down output's dtype, which the recompute's placeholder path needs). A no-op outside a scope."""
    scope = _top()
    if scope is None or scope.calls != 1:
        return
    STATS["forwards"] += 1
    scope.records.append((lora_mod, down.dtype))


def recompute_record(lora_mod):
    """In a scope's recompute: the record of this MoE call when its down projection may be skipped, else None (and a
    refusal is counted). Outside a recompute: None, for free."""
    scope = _top()
    if scope is None or scope.calls != 2 or not torch.is_grad_enabled():
        return None
    if scope.pos >= len(scope.records):
        _refuse("the recompute made more MoE calls than its forward recorded")
        return None
    mod, dtype = scope.records[scope.pos]
    scope.pos += 1
    if mod is not lora_mod:
        _refuse("the recompute's MoE calls came in another order than its forward's")
        return None
    if STATS["disabled"] is not None:
        _refuse("the skip is off for the process")
        return None
    if _ELIGIBLE.get(lora_mod) is False:
        _refuse("the module's probe found a reader of the MoE output")
        return None
    why = gnf4_contract()
    if why is not None:
        _refuse(why)
        return None
    if getattr(lora_mod, "down_lora_A", None) is None or getattr(lora_mod, "down_lora_B", None) is None:
        _refuse("the module has no down adapter")
        return None
    if getattr(lora_mod, "lora_groups", None) is not None:
        _refuse("the module's experts share adapters (E4B_EXPERT_ADAPTER groups=)")
        return None
    probe = lora_mod not in _ELIGIBLE
    if probe:
        scope.probing.append(lora_mod)
    return types.SimpleNamespace(scope=scope, dtype=dtype, probe=probe)


# --------------------------------------------------------------------------- #
# grouped-nf4-gemm: what this module reproduces of it
# --------------------------------------------------------------------------- #

#: Everything ``FusedGroupedNf4.forward`` sets on its context that its backward may read; the fake context holds each.
CTX_FIELDS = {"needs_input_grad", "dgrad_kernel", "route", "weights_fn", "packed", "absmax", "wshape", "sizes",
              "expert_ids"}
_FUSED_LINES = ("delta = lora_delta_grouped(a_cat, lora_A, lora_B, sizes, expert_ids, scaling)",
                "return out + delta.to(out.dtype)")
#: The frozen projection's call, on the adapters' own ids up to 0.52.0. Since 0.53.0 the frozen rows can have ids of their own
#: (``frozen_expert_ids``); a call without them must take the adapters' ids. The skip never runs with them (``engines/fast.py``).
_TRAIN_CALL = "gemm_4bit_grouped_train(a_cat, packed, absmax, sizes, expert_ids,"
_TRAIN_CALL_PHYSICAL = "gemm_4bit_grouped_train(a_cat, packed, absmax, sizes, physical,"
_PHYSICAL_IDS = "physical = expert_ids if frozen_expert_ids is None else frozen_expert_ids"
_CONTRACT = {}


def gnf4_contract():
    """None when the installed ``nf4_qlora`` composes ``fused_grouped_lora`` as this module reproduces it, else the
    reason. Checked on the source, once per module object: ``fused_grouped_lora`` is the frozen projection through
    ``gemm_4bit_grouped_train`` (``FusedGroupedNf4.apply``) on the adapters' expert ids, plus ``lora_delta_grouped`` on the same input, added after a
    cast to the projection's dtype; and ``FusedGroupedNf4.backward`` reads from its context only :data:`CTX_FIELDS`."""
    try:
        import nf4_qlora as q
    except ImportError:
        return "grouped-nf4-gemm's nf4_qlora is not importable"
    key = id(q)
    if key not in _CONTRACT:
        _CONTRACT.clear()
        why = _check_contract(q)
        fwd = (_src(q.FusedGroupedNf4.forward) or "") if why is None else ""
        _CONTRACT[key] = (why, "train_gemm_route(" in fwd,
                          inspect.signature(q.fused_grouped_lora).parameters["dgrad_kernel"].default if why is None else None)
    return _CONTRACT[key][0]


def _contract_facts():
    """``(uses a route, fused_grouped_lora's dgrad_kernel default)`` of the installed package, cached with the contract."""
    gnf4_contract()
    return next(iter(_CONTRACT.values()))[1:]


def _src(fn):
    try:
        return inspect.getsource(fn)
    except (OSError, TypeError):
        return None


def _check_contract(q):
    need = ("fused_grouped_lora", "gemm_4bit_grouped_train", "lora_delta_grouped", "FusedGroupedNf4")
    missing = [n for n in need if not hasattr(q, n)]
    if missing:
        return f"nf4_qlora has no {', '.join(missing)}"
    fused, train = _src(q.fused_grouped_lora), _src(q.gemm_4bit_grouped_train)
    fwd, bwd = _src(q.FusedGroupedNf4.forward), _src(q.FusedGroupedNf4.backward)
    if None in (fused, train, fwd, bwd):
        return "nf4_qlora's source cannot be read, so its composition cannot be checked"
    lines = _FUSED_LINES
    if _TRAIN_CALL not in fused:
        lines = (_TRAIN_CALL_PHYSICAL, _PHYSICAL_IDS, *lines)
        own = inspect.signature(q.fused_grouped_lora).parameters.get("frozen_expert_ids")
        if own is not None and own.default is not None:
            return "nf4_qlora.fused_grouped_lora gives the frozen projection ids of its own unasked"
    for line in lines:
        if line not in fused:
            return f"nf4_qlora.fused_grouped_lora no longer reads {line!r}"
    if "FusedGroupedNf4.apply(a_cat, packed, absmax, sizes, expert_ids," not in train:
        return "nf4_qlora.gemm_4bit_grouped_train is not FusedGroupedNf4.apply"
    if "dgrad_kernel" not in inspect.signature(q.fused_grouped_lora).parameters:
        return "nf4_qlora.fused_grouped_lora takes no dgrad_kernel"
    reads = set(re.findall(r"\bctx\.(\w+)", bwd)) | set(re.findall(r"getattr\(\s*ctx\s*,\s*[\"'](\w+)", bwd))
    extra = sorted(reads - CTX_FIELDS)
    if extra:
        return f"FusedGroupedNf4.backward reads {extra} from its context, which this module does not set"
    sets = set(re.findall(r"\bctx\.(\w+)\s*=", fwd))
    if sets - CTX_FIELDS:
        return f"FusedGroupedNf4.forward sets {sorted(sets - CTX_FIELDS)}, which this module does not set"
    if "train_gemm_route(" in fwd and "ctx.route = train_gemm_route(a_cat.device, len(sizes))" not in fwd:
        return "FusedGroupedNf4.forward chooses its route in a way this module does not reproduce"
    return None


def _route(x, sizes):
    """The route ``FusedGroupedNf4.forward`` would choose for this call, or None where it chooses none."""
    if not _contract_facts()[0]:
        return None
    from nf4_route import train_gemm_route
    return train_gemm_route(x.device, len(sizes))


def frozen_dgrad(info, gdown):
    """``FusedGroupedNf4.backward`` on ``gdown``, with the context its forward would have set for this call."""
    import nf4_qlora as q
    ctx = types.SimpleNamespace(needs_input_grad=(True,) + (False,) * 6, dgrad_kernel=info["dgrad_kernel"],
                                weights_fn=info["weights_fn"], packed=None, absmax=None, wshape=info["wshape"],
                                sizes=info["sizes"], expert_ids=info["expert_ids"])
    if info["route"] is not None:
        ctx.route = info["route"]
    return q.FusedGroupedNf4.backward(ctx, gdown)[0]


# --------------------------------------------------------------------------- #
# the skip itself
# --------------------------------------------------------------------------- #

def skip_down_combine(rec, lora_mod, h, compute_dtype, wshape, sizes, expert_ids, weights_fn, dgrad_kwarg, w, order,
                      tokens, k, out_dtype):
    """The recompute's down projection and combine, skipped: the down adapter's delta as the full path computes it, then
    :class:`_DownSkipCombine`, whose output is a NaN placeholder of the combine's shape and whose backward gives every
    input the full path's gradient (the routing weights the rebuilt one)."""
    import nf4_qlora as q
    x = h.to(compute_dtype).contiguous()                   # fused_grouped_lora's a_cat, as the full path passes it
    delta = q.lora_delta_grouped(x, lora_mod.down_lora_A, lora_mod.down_lora_B, sizes, expert_ids, lora_mod.scaling)
    if delta is None:                                      # no rows: nothing to skip (the full path has nothing to add)
        raise RuntimeError("E4B_DOWN_SKIP: lora_delta_grouped returned no delta for a call with rows")
    delta_c = delta.to(rec.dtype)                          # the add's other operand, `delta.to(out.dtype)`
    info = {"dgrad_kernel": dgrad_kwarg.get("dgrad_kernel", _contract_facts()[1]), "route": _route(x, sizes),
            "weights_fn": weights_fn, "wshape": wshape, "sizes": sizes, "expert_ids": expert_ids}
    if w.requires_grad:
        _flag_zero_weights(w)
    out = _DownSkipCombine.apply(x, delta_c, w, order, tokens, k, out_dtype, info)
    STATS["skipped"] += 1
    if rec.probe:
        rec.scope.armed = True
    return out


class _DownSkipCombine(torch.autograd.Function):
    """``_ScatterCombine(fused_grouped_lora(x, ...), w, ...)`` with no forward: a NaN placeholder of the combine's shape.

    Backward, for an incoming ``g``: ``gdown`` exactly as ``_ScatterCombine``'s backward makes it; the frozen projection's
    input gradient through grouped-nf4-gemm's own backward on ``gdown``; ``gdown`` to the delta (the add's backward); and
    ``gw = g_t . delta_i + (dgrad_i . x_i) / w_i`` in fp32, the routing-weight gradient rebuilt (module docstring)."""

    @staticmethod
    def forward(ctx, x, delta_c, w, order, tokens, k, out_dtype, info):
        ctx.save_for_backward(x, delta_c, w, order)
        ctx.k, ctx.info = k, info
        return torch.full((tokens, delta_c.shape[1]), float("nan"), dtype=out_dtype, device=delta_c.device)

    @staticmethod
    def backward(ctx, g):
        from .fast import COMBINE_STATS, _combine_chunk_rows, _row_chunks
        x, delta_c, w, order = ctx.saved_tensors
        k = ctx.k
        need_x, need_d, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        rows, hidden = delta_c.shape
        c = _combine_chunk_rows(rows, hidden)
        gw = None
        # gdown: _ScatterCombine's backward with `down.dtype` = delta_c.dtype (the add's dtype), op for op; the delta's half
        # of gw reads the same rows before the in-place scale.
        if c is None:
            gprod = g.to(torch.float32)[torch.div(order, k, rounding_mode="floor")]
            if need_w:
                gw = (gprod * delta_c.to(torch.float32)).sum(1, keepdim=True).squeeze(1)
            gdown = gprod.mul_(w[:, None]).to(delta_c.dtype)
            del gprod
        else:
            COMBINE_STATS["chunked_bwd"] += 1
            g32 = g.to(torch.float32)
            gw = torch.empty(rows, dtype=torch.float32, device=delta_c.device) if need_w else None
            gdown = torch.empty_like(delta_c)
            for s, e in _row_chunks(rows, c):
                gp = g32[torch.div(order[s:e], k, rounding_mode="floor")]
                if need_w:
                    gw[s:e] = (gp * delta_c[s:e].to(torch.float32)).sum(1, keepdim=True).squeeze(1)
                gdown[s:e] = gp.mul_(w[s:e, None]).to(delta_c.dtype)
            del g32
        if torch.is_grad_enabled() and gdown.requires_grad and (need_x or need_w):     # the compiled dgrad writes outside autograd
            refuse_second_gradient("the skipped down projection (E4B_DOWN_SKIP=1)", UNFUSED)
        gx = frozen_dgrad(ctx.info, gdown) if (need_x or need_w) else None
        if need_w:                                         # (dgrad . x) / w, over row chunks once [rows, K] fp32 is large
            cx = _combine_chunk_rows(rows, x.shape[1])
            for s, e in ([(0, rows)] if cx is None else _row_chunks(rows, cx)):
                gw[s:e] += (gx[s:e].to(torch.float32) * x[s:e].to(torch.float32)).sum(1) / w[s:e]
        return (gx if need_x else None, gdown if need_d else None, gw, None, None, None, None, None)


# --------------------------------------------------------------------------- #
# the end-of-backward reads: zero routing weights, and the probes' gradient hooks
# --------------------------------------------------------------------------- #

# Everything below is kept per graph task (the backward that runs the recompute; -1 outside any backward), so a nested
# backward -- one e4b checkpoint inside another -- reads its own entries and never the outer backward's. A backward that
# raised never runs its read: its entries stay unread and are dropped by reset_down_skip (they are a few bytes).
_FLAGS: dict = {}            # (task, device) -> 0-dim bool: a skipped recompute saw a zero routing weight
_DIRTY: set = set()          # (task, device) set since that task's read
_QUEUED: set = set()         # tasks with an end-of-backward read queued
_PENDING: dict = {}          # task -> probed scopes whose gradient hooks that task's end reads


def _flag_zero_weights(w) -> None:
    key = (_queue_end_of_backward(), w.device)
    flag = _FLAGS.get(key)
    if flag is None:
        flag = _FLAGS[key] = torch.zeros((), dtype=torch.bool, device=w.device)
    flag.logical_or_(torch.eq(w.detach(), 0).any())         # stays on the device: no host read here
    _DIRTY.add(key)


def _queue_end_of_backward() -> int:
    """Queue one read at the end of the backward that runs this recompute (the recompute runs inside it, before the
    nested backward of the layer, so the current graph task is the outer backward's) and return that task's id, or -1
    outside any backward (then :func:`check_down_skip` is read by the caller: a harness or a test)."""
    task_id = getattr(torch._C, "_current_graph_task_id", None)
    task = task_id() if task_id is not None else -1
    if task < 0 or task in _QUEUED:
        return task
    torch.autograd.Variable._execution_engine.queue_callback(lambda: _end_of_backward(task))
    _QUEUED.add(task)
    return task


def _end_of_backward(task) -> None:
    _QUEUED.discard(task)
    check_down_skip(task)


def check_down_skip(task: int = -1) -> None:
    """Read one graph task's zero-weight flags (one host read per device) and pending probes, and raise
    :class:`DownSkipZeroWeightError` / :class:`DownSkipProbeError` as they say. Runs on its own at the end of every
    backward that ran a skipped recompute; with no argument it reads what was flagged outside any backward."""
    pending = _PENDING.pop(task, [])
    bad = []
    mine = [key for key in _DIRTY if key[0] == task]
    if mine:
        for key in mine:
            flag = _FLAGS.pop(key)
            if bool(flag.item()):
                bad.append(str(key[1]))
            _DIRTY.discard(key)
        STATS["checks"] += 1
    failed = {m for sc in pending if sc.tainted for m in sc.probing}
    proven = {m for sc in pending if not sc.tainted and not sc.incoming_nan for m in sc.probing}
    why = "; ".join(dict.fromkeys(t for sc in pending for t in sc.tainted))
    for m in failed:
        _ELIGIBLE[m] = False
    for m in proven - failed:                     # a module seen only under an incoming NaN stays unprobed
        _ELIGIBLE[m] = True
    for sc in pending:
        sc.probing, sc.tainted = [], []
    if failed:
        STATS["probe_failures"] += 1
    if bad:
        STATS["zero_weights"] += 1
        STATS["disabled"] = f"a skipped recompute saw a routing weight of exactly zero on {', '.join(bad)}"
        raise DownSkipZeroWeightError(
            f"E4B_DOWN_SKIP: a routing weight was exactly zero in a skipped recompute on {', '.join(bad)}, so its "
            "routing-weight gradient could not be rebuilt and this backward's gradients are not valid. Discard them "
            "(zero the gradients) and run the step again. The skip is now off for this process.")
    if failed:
        raise _probe_error(why)
