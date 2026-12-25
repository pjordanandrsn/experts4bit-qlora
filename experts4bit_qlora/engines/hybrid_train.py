# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Hybrid backward (Phase 5): QLoRA training over the three-tier engine.

The frozen quantized base takes no weight gradients, so its backward is one
thing — ``grad_in = grad_out @ W`` per routed expert, on whatever bus holds
that expert's bytes. Everything else (GLU, LoRA deltas, routing weights,
token scatter) is ordinary differentiable torch, so autograd owns it.

Structure per MoE layer (mirrors the ``[fast]`` train lane's shape, with
hybrid storage under the frozen projections):

    x_rows  = hidden[token per assignment]           # autograd gather
    y_gu    = _HybridProjFn(x_rows, "gu")            # frozen, three buses
            + LoRA gate_up delta                     # BEFORE the GLU —
    h       = GLU(y_gu)                              # act(Wx+BAx) != act(Wx)+d
    y_dn    = _HybridProjFn(h, "dn") + LoRA down delta
    out     = scatter-add(router_weight * y_dn)

That is the ``rows`` form of the gate_up input. By default (``E4B_HYBRID_TRAIN_GATHER``
unset, or ``tokens``) ``x_rows`` is never built: each bus gathers its rows straight
from ``hidden`` through a composed index (``_HybridProjTokFn``). The output is the
same bytes either way.

Scope on Mixtral-8x7B (lane HTG, #2191): there a training run's loss under
``tokens`` departs from ``rows`` beyond the lane's registered P5 bar. The
largest gap between the two arms' losses at the same step, over eight steps,
was 0.0430 (L40S) and 0.3844 (H100 NVL) at 1,024 tokens and 0.0137 (H100 NVL)
at 4,096, against 0.01, each box read alone. Each arm repeated its own losses
exactly and the arms parted from step 3. The per-layer readings (P1 to P4)
held and still hold. Lane MNULL (#2238, ``mnull-step-mixtral-l40s-1``: one
L40S, 1,024 random token ids, 8 steps, three seeds) read that there the losses
under ``tokens`` part from those under ``rows`` by no more than three times
what a different valid rounding of the same gradient does (``G_B`` 0.0819,
``G_N`` 0.1151), and that such a rounding alone parts them by more than 0.01.
So in that regime the gap is no evidence of a token-gather defect; MNULL's
reading covers that regime only (not 4,096 tokens, other cards, text or longer
training). ``E4B_HYBRID_TRAIN_GATHER=rows`` keeps the old trajectory. The
default moves on Mixtral by the owner's decision; no mechanism is claimed.

``_HybridProjFn.forward`` routes each bus's rows through that bus's grouped
kernel — DRAM: ``cpu_grouped.gemv_nf4_grouped_cpu`` on the packed host
stacks; VRAM / NVMe(staged): ``nf4_grouped.gemm_4bit_grouped`` on the
device stacks. Its backward runs the matching dgrad — DRAM:
``cpu_grouped.dgrad_nf4_grouped_cpu`` (Phase 5's transposed-access kernel,
L1 tile scratch, no transposed copy ever exists); VRAM / NVMe:
``nf4_grouped.dgrad_4bit_grouped``. Only the projection INPUT is saved;
NVMe sub-stacks re-stage from the tier in backward (checkpoint semantics —
the tier is the recompute cache).

LoRA adapter math stays GPU-side by construction: deltas are plain torch on
the device, outside the Functions entirely. This seam patches
``ExpertsLoRA.forward`` (which deliberately never calls ``base.forward`` in
training — the delta must land before the nonlinearity, see
``lora._delegate_to_base``), and bare ``Experts4bit`` modules get the same
path with zero deltas.

Gradient checkpointing: default-on per the directive means the TRAINER
wraps decoder layers (HF ``gradient_checkpointing_enable`` composes — this
path is recompute-safe). The Functions themselves already save only their
projection inputs.

Known limits (v1): NF4 storage (the shipped hybrid arena format); the
gpt-oss biased epilogue is refused at enable time rather than shipped
unexercised. Gradient scatters share the serve path's batch-collision
atomics nondeterminism on CUDA (the open defect filed with G3 formal).
"""
from __future__ import annotations

import os

import torch

from .hot_residency import target_modules
from .second_gradient import refuse_second_gradient

_MARKER = "_e4b_hybrid_train"
_STATS = "_e4b_hybrid_train_stats"

#: How the gate_up projection and its LoRA delta read the layer input (lane HTG, #2191; bench/htg/HTG-PREREG.md).
#: ``tokens`` (the default, and unset): each bus gathers straight from the token rows through a composed index, and
#: the copy below is never built.
#: ``rows`` (the default before lane HTG's reading): the input is first copied to one fp32 row per (token, expert)
#: assignment.
#: Read once, by ``enable_hybrid_train``. The forward output is the same bytes; the gradient to the layer input is
#: not (its fold to token rows associates differently).
#: The token gather is value-neutral for bf16, fp16 and fp32 only. Unset, any other compute dtype keeps ``rows``, so
#: the default never refuses a model that trained before; an explicit ``tokens`` refuses that dtype by name.
_GATHER_ENV = "E4B_HYBRID_TRAIN_GATHER"
_GATHER_MODES = ("rows", "tokens")
_GATHER_DEFAULT = "tokens"
_TOKEN_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

#: The most groups one native CPU grouped-kernel call accepts. grouped-nf4-gemm's ``gnf4_native/cpu_kernels.c`` keeps
#: each call's row offsets in a stack array of 512 and returns -1 when ``G > 512`` at every grouped entry point
#: (``gnf4_gemv_nf4_grouped``, ``gnf4_dgrad_nf4_grouped``, their mxfp4 twins, the fused FFN), which ``cpu_grouped``
#: raises as "rejected the call (rc=-1)". The DRAM bus splits its groups to at most 8 rows, so a bus of R rows has at
#: least R / 8 groups: 4,096 tokens x top-8 with a quarter of the experts on DRAM is over 1,000 (#2203).
_CPU_MAX_GROUPS = 512


def _gather_setting():
    """``E4B_HYBRID_TRAIN_GATHER`` as it was set: ``rows``, ``tokens``, or ``None`` when unset or empty. Anything
    else raises."""
    v = os.environ.get(_GATHER_ENV, "").strip()
    if not v:
        return None
    if v not in _GATHER_MODES:
        raise ValueError(f"{_GATHER_ENV}={v!r}: use 'tokens' (the default) or 'rows'.")
    return v


def _gather_mode() -> str:
    """``E4B_HYBRID_TRAIN_GATHER`` as ``rows`` or ``tokens``; unset or empty is ``tokens``; anything else raises."""
    return _gather_setting() or _GATHER_DEFAULT


def _resolve_gather(setting, dtype) -> str:
    """The mode one call runs. An explicit setting is taken as it is. Unset (``None``) is ``tokens`` where the
    compute dtype allows it and ``rows`` where it does not."""
    if setting is None:
        return _GATHER_DEFAULT if dtype in _TOKEN_DTYPES else "rows"
    return setting


def _token_index(rr, order, k):
    """The token row of each of one bus's rows, in the bus's kernel order.

    ``rr`` holds the bus's flat (token, slot) positions and ``order`` sorts them by expert. Rows are token-major and
    slot-minor, so ``rr // k`` is the token of each position."""
    return (rr // k).index_select(0, order)


def _fold_rows(g, t, k):
    """``[t * k, K]`` per-assignment gradient -> ``[t, K]``: a token's k rows summed along a fixed axis."""
    return g.view(t, k, g.shape[-1]).sum(dim=1)


def _cpu_grouped(fn, rows, packed, absmax, sizes, eids, threads):
    """``fn`` (a ``cpu_grouped`` kernel) over one bus's ``rows``, at most ``_CPU_MAX_GROUPS`` groups per native call.

    The rows are cut into consecutive slices at group boundaries and the outputs concatenated in order. Each output
    row of these kernels is computed from its own input row, its group's expert and its group's size alone (one work
    item is one group and one column or K tile; the dgrad zeroes its output per call and accumulates within a group),
    and a cut at a group boundary keeps every group whole, so the result is byte-identical to one call whenever one
    call is allowed. With at most ``_CPU_MAX_GROUPS`` groups this IS the one call, with the same arguments."""
    outs, r0 = [], 0
    for g0 in range(0, len(sizes), _CPU_MAX_GROUPS):
        sz = sizes[g0:g0 + _CPU_MAX_GROUPS]
        n = sum(sz)
        outs.append(fn(rows[r0:r0 + n], packed, absmax, sz, eids[g0:g0 + _CPU_MAX_GROUPS], threads=threads))
        r0 += n
    return outs[0] if len(outs) == 1 else torch.cat(outs)


def _refuse_token_dtype(dtype, where: str) -> None:
    if dtype not in _TOKEN_DTYPES:
        raise TypeError(f"{_GATHER_ENV}=tokens {where}: compute dtype {dtype} is not bf16, fp16 or fp32 "
                        "(the token gather skips the fp32 copy, which is value-neutral for those three only). "
                        f"Unset {_GATHER_ENV}, or set it to rows, to train this model.")


# --------------------------------------------------------------------------- #
# routing plan: computed once per forward, shared by both projections
# --------------------------------------------------------------------------- #

class _Plan:
    __slots__ = ("st", "buses", "n_rows")

    def __init__(self, st, buses, n_rows):
        self.st = st
        self.buses = buses
        self.n_rows = n_rows


def _grouped(local):
    order = torch.argsort(local)
    sl = local.index_select(0, order)
    uniq, counts = torch.unique_consecutive(sl, return_counts=True)
    return order, sl, uniq, counts


def _make_plan(st, flat):
    buses = []
    hot_row = st.is_hot[flat]
    hr = hot_row.nonzero(as_tuple=False).view(-1)
    cr = (~hot_row).nonzero(as_tuple=False).view(-1)
    if hr.numel():
        local = st.g2h[flat.index_select(0, hr)]
        order, _sl, uniq, counts = _grouped(local)
        buses.append({"bus": "hot", "rr": hr, "order": order,
                      "sizes": counts.tolist(),
                      "eids": uniq.to(torch.int32)})
    if cr.numel():
        dmask = st.is_dram[flat.index_select(0, cr)]
        nr = cr[~dmask]
        dr = cr[dmask]
        if nr.numel():
            glob = flat.index_select(0, nr).cpu()
            local = st.g2c_cpu.index_select(0, glob)
            order, _sl, uniq, counts = _grouped(local)
            # staged sub-stack is exactly `uniq` in order, so kernel eids
            # are positions 0..G-1 into it
            buses.append({"bus": "cold", "rr": nr, "order": order.to(nr.device),
                          "sizes": counts.tolist(), "routed": uniq,
                          "eids": torch.arange(uniq.numel(),
                                               dtype=torch.int32,
                                               device=nr.device)})
        if dr.numel():
            from .hybrid import _split_oversize_groups
            glob = flat.index_select(0, dr).cpu()
            local = st.g2d_cpu.index_select(0, glob)
            order, _sl, uniq, counts = _grouped(local)
            # the CPU FORWARD gemv carries the decode contract (sizes 1..8),
            # so oversize groups split; the dgrad kernel has no SIZE cap and
            # the split is chain-identical for it (rows are independent).
            # Both kernels cap the group COUNT per call: `_cpu_grouped` cuts
            # the bus into calls of at most _CPU_MAX_GROUPS groups
            sizes, eids = _split_oversize_groups(counts.tolist(),
                                                 uniq.tolist())
            buses.append({"bus": "dram", "rr": dr, "order": order.to(dr.device),
                          "sizes": sizes, "eids": eids})
    return _Plan(st, buses, int(flat.numel()))


# --------------------------------------------------------------------------- #
# the frozen grouped projection over hybrid storage
# --------------------------------------------------------------------------- #

def _stacks(st, b, which, dev):
    """(packed, absmax) for one bus and one projection, staged if NVMe."""
    if b["bus"] == "hot":
        return ((st.h_gu_p, st.h_gu_a) if which == "gu"
                else (st.h_dn_p, st.h_dn_a))
    if b["bus"] == "cold":
        routed = b["routed"]
        if which == "gu":
            p = st.c_gu_p.index_select(0, routed)
            a = st.c_gu_a.index_select(0, routed)
        else:
            p = st.c_dn_p.index_select(0, routed)
            a = st.c_dn_a.index_select(0, routed)
        return p.to(dev, non_blocking=True), a.to(dev, non_blocking=True)
    return ((st.d_gu_p, st.d_gu_a) if which == "gu"
            else (st.d_dn_p, st.d_dn_a))


class _HybridProjFn(torch.autograd.Function):
    """``y[row] = W[e(row)] @ x[row]`` with frozen packed W, per bus."""

    @staticmethod
    def forward(ctx, x_rows, plan, which):
        st = plan.st
        dev = x_rows.device
        n_out = st.shapes[0] if which == "gu" else st.shapes[2]
        y = torch.zeros(x_rows.shape[0], n_out, dtype=torch.float32,
                        device=dev)
        for b in plan.buses:
            xb = x_rows.index_select(0, b["rr"]).index_select(0, b["order"])
            packed, absmax = _stacks(st, b, which, dev)
            if b["bus"] == "dram":
                import cpu_grouped
                ys = _cpu_grouped(
                    cpu_grouped.gemv_nf4_grouped_cpu,
                    xb.to("cpu", torch.float32).contiguous(), packed, absmax,
                    b["sizes"], b["eids"], st._threads).to(dev)
            else:
                from nf4_grouped import gemm_4bit_grouped
                ys = gemm_4bit_grouped(
                    xb.to(torch.bfloat16).contiguous(), packed, absmax,
                    b["sizes"], b["eids"]).to(torch.float32)
            yb = torch.empty_like(ys)
            yb.index_copy_(0, b["order"], ys)
            y.index_copy_(0, b["rr"], yb)
        ctx.plan = plan                # indices only; inputs are the caller's
        ctx.which = which
        return y

    @staticmethod
    def backward(ctx, grad_y):
        if torch.is_grad_enabled() and grad_y.requires_grad:       # the kernels write outside autograd
            refuse_second_gradient("hybrid training's frozen projection", "Load the model without enable_hybrid_train: the experts' "
                                   "own forward supports create_graph=True.")
        plan, which = ctx.plan, ctx.which
        st = plan.st
        dev = grad_y.device
        k_in = st.shapes[1] if which == "gu" else st.shapes[3]
        gx = torch.zeros(grad_y.shape[0], k_in, dtype=torch.float32,
                         device=dev)
        for b in plan.buses:
            gb = grad_y.index_select(0, b["rr"]).index_select(0, b["order"])
            packed, absmax = _stacks(st, b, which, dev)
            if b["bus"] == "dram":
                import cpu_grouped
                gs = _cpu_grouped(
                    cpu_grouped.dgrad_nf4_grouped_cpu,
                    gb.to("cpu", torch.float32).contiguous(), packed, absmax,
                    b["sizes"], b["eids"], st._threads).to(dev)
            else:
                from nf4_grouped import dgrad_4bit_grouped
                gs = dgrad_4bit_grouped(
                    gb.to(torch.bfloat16).contiguous(), packed, absmax,
                    b["sizes"], b["eids"]).to(torch.float32)
            gxb = torch.empty_like(gs)
            gxb.index_copy_(0, b["order"], gs)
            gx.index_copy_(0, b["rr"], gxb)
        return gx, None, None


class _HybridProjTokFn(torch.autograd.Function):
    """The gate_up projection of ``_HybridProjFn`` reading the TOKEN rows (``E4B_HYBRID_TRAIN_GATHER=tokens``).

    Forward: each bus gathers ``x[_token_index(rr, order, k)]``, the same rows in the same order as
    ``x_rows[rr][order]``, and applies the same per-bus cast, so ``y`` is the same bytes. Backward: the same per-bus
    fp32 ``[t * k, K]`` gradient, folded to ``[t, K]`` in fp32 along a fixed axis and cast once to ``x``'s dtype."""

    @staticmethod
    def forward(ctx, x, plan, k):
        st = plan.st
        dev = x.device
        y = torch.zeros(plan.n_rows, st.shapes[0], dtype=torch.float32,
                        device=dev)
        for b in plan.buses:
            xb = x.index_select(0, _token_index(b["rr"], b["order"], k))
            packed, absmax = _stacks(st, b, "gu", dev)
            if b["bus"] == "dram":
                import cpu_grouped
                ys = _cpu_grouped(
                    cpu_grouped.gemv_nf4_grouped_cpu,
                    xb.to("cpu", torch.float32).contiguous(), packed, absmax,
                    b["sizes"], b["eids"], st._threads).to(dev)
            else:
                from nf4_grouped import gemm_4bit_grouped
                ys = gemm_4bit_grouped(
                    xb.to(torch.bfloat16).contiguous(), packed, absmax,
                    b["sizes"], b["eids"]).to(torch.float32)
            yb = torch.empty_like(ys)
            yb.index_copy_(0, b["order"], ys)
            y.index_copy_(0, b["rr"], yb)
        ctx.plan = plan                # indices only; inputs are the caller's
        ctx.which = "gu"
        ctx.k = k
        ctx.tokens = x.shape[0]
        ctx.x_dtype = x.dtype
        return y

    @staticmethod
    def backward(ctx, grad_y):
        gx, _, _ = _HybridProjFn.backward(ctx, grad_y)     # the per-assignment gradient, exactly as `rows` builds it
        return _fold_rows(gx, ctx.tokens, ctx.k).to(ctx.x_dtype), None, None


# --------------------------------------------------------------------------- #
# the training forward (module seam)
# --------------------------------------------------------------------------- #

def _glu(st, gu):
    if st.has_gate:
        gate, up = gu.chunk(2, dim=-1)
        if st.clamp_limit is not None:
            gate = gate.clamp(max=st.clamp_limit)
            up = up.clamp(min=-st.clamp_limit, max=st.clamp_limit)
        return st.act_fn(gate) * up
    return st.act_fn(gu)


def _lora_delta(x_rows, flat, lora_A, lora_B, scaling, token_k: int = 0):
    """Per-assignment low-rank delta, grouped-padded like the fast lane
    (per-row adapter gathers at hidden width would cost [R, r, in]).

    ``token_k`` > 0: ``x_rows`` is the ``[t, K]`` TOKEN rows and each sorted row is gathered from its token
    (``_GatherTokenRows``, the gather with the fixed-axis backward) -- the same rows as the ``rows`` form.

    The routed rows leave the ``[g, maxn, out]`` product before the scale and the cast. Both are elementwise, so the
    values and the gradients are the same bytes, and they and their backwards run on the rows, never on the padding."""
    from ..lora import _scaled
    from .batched import _lora_product_padded
    order = torch.argsort(flat)
    sf = flat.index_select(0, order)
    uniq, counts = torch.unique_consecutive(sf, return_counts=True)
    maxn = int(counts.max())
    g = uniq.numel()
    if token_k:
        from .batched import _GatherTokenRows
        xs = _GatherTokenRows.apply(x_rows, order, token_k)
    else:
        xs = x_rows.index_select(0, order)
    x_pad = x_rows.new_zeros(g, maxn, x_rows.shape[-1])
    starts = torch.cumsum(torch.tensor([0] + counts.tolist()[:-1]), 0)
    pos = torch.arange(sf.numel(), device=x_rows.device)
    seg = torch.repeat_interleave(
        torch.arange(g, device=x_rows.device), counts.to(x_rows.device))
    off = pos - starts.to(x_rows.device).index_select(0, seg)
    x_pad[seg, off] = xs
    ds = _scaled(_lora_product_padded(x_pad, lora_A, lora_B, uniq)[seg, off], scaling).to(x_rows.dtype)
    d = torch.empty_like(ds)
    d.index_copy_(0, order, ds)
    return d


def _train_forward(st, lora, hidden, top_k_index, top_k_weights,
                   gather=None, stats=None):
    """``gather`` is ``rows``, ``tokens``, or ``None`` for the default: ``tokens`` where the compute dtype allows it,
    else ``rows`` (``_resolve_gather``)."""
    if stats is not None:
        stats["train_forward_calls"] += 1
    dev = st.device
    cd = (st.mod.compute_dtype if st.mod.compute_dtype is not None
          else hidden.dtype)
    t, k = top_k_index.shape
    x = hidden.to(device=dev, dtype=cd)
    wts = top_k_weights.to(dev)
    flat = top_k_index.reshape(-1).to(dev)
    plan = _make_plan(st, flat)

    mode = _resolve_gather(gather, x.dtype)
    if stats is not None and gather is None:
        stats["gather"] = mode               # the default, as this call resolved it
    if mode == "tokens":
        # no [t * k, K] copy of the input is built
        _refuse_token_dtype(x.dtype, "at the first training call")   # reachable only when tokens was asked for by name
        if stats is not None:
            stats["token_gather_calls"] += 1
        y_gu = _HybridProjTokFn.apply(x, plan, k)
        if lora is not None:
            y_gu = y_gu + _lora_delta(x, flat, lora.gate_up_lora_A,
                                      lora.gate_up_lora_B, lora.scaling,
                                      token_k=k).to(torch.float32)
    else:
        row_token = torch.arange(t * k, device=dev) // k
        x_rows = x.index_select(0, row_token).to(torch.float32)
        y_gu = _HybridProjFn.apply(x_rows, plan, "gu")
        if lora is not None:
            y_gu = y_gu + _lora_delta(x_rows.to(cd), flat, lora.gate_up_lora_A,
                                      lora.gate_up_lora_B, lora.scaling
                                      ).to(torch.float32)
    h = _glu(st, y_gu)
    y_dn = _HybridProjFn.apply(h, plan, "dn")
    if lora is not None:
        y_dn = y_dn + _lora_delta(h.to(cd), flat, lora.down_lora_A,
                                  lora.down_lora_B, lora.scaling
                                  ).to(torch.float32)

    w_rows = wts.reshape(-1).to(torch.float32)
    # rows are dense token-major/slot-minor by construction, so the weighted
    # combine is a reshape + fixed-order sum — no scatter, no atomics,
    # deterministic and differentiable (index_add with duplicate token rows
    # was the same nondeterminism the serve path carried)
    out = (y_dn * w_rows[:, None]).view(t, k, -1).sum(dim=1)
    return out.to(device=hidden.device, dtype=hidden.dtype)


# --------------------------------------------------------------------------- #
# enable / disable
# --------------------------------------------------------------------------- #

def enable_hybrid_train(model, arena_path: str, manifest, **kw) -> int:
    """``enable_hybrid_tier`` + the training seam. Modules wrapped in
    ``ExpertsLoRA`` get the seam on the WRAPPER (its inline forward is the
    only place the gate_up delta can land before the GLU); bare base
    modules get it with zero deltas. Inference calls (no grad, or nothing
    requiring grad) pass through untouched. Returns the tier patch count.

    It does not install the chunked LM loss: a direct caller also calls ``chunked_lm_loss.enable_chunked_lm_loss(model)``
    (the command-line trainer does it itself), or a large micro-batch builds Hugging Face's full fp32 logits.

    ``E4B_HYBRID_TRAIN_GATHER`` is read here, once: ``tokens`` (the default: the gate_up input is gathered from the
    token rows and its ``[t * k, K]`` fp32 copy is never built) or ``rows`` (the previous default, which builds the
    copy; same forward bytes, a different fold of the input gradient). Any other value raises before anything is
    patched. An explicit ``tokens`` refuses a compute dtype other than bf16, fp16 or fp32; unset, such a dtype keeps
    ``rows``. ``hybrid_train_stats(model)`` reads the mode each module ran, where it came from, and the call
    counters back.

    Mixtral-8x7B: a training run's loss under ``tokens`` departs from ``rows`` beyond lane HTG's P5 bar (the largest
    gap between the arms' losses at the same step over eight steps, each box read alone: 0.0430 on an L40S and
    0.3844 on an H100 NVL at 1,024 tokens, 0.0137 on an H100 NVL at 4,096; bar 0.01; each arm repeats itself exactly
    and the arms part from step 3), while the per-layer readings (P1 to P4) hold. Lane MNULL (#2238,
    ``mnull-step-mixtral-l40s-1``; one L40S, 1,024 random token ids, 8 steps, three seeds) read the losses under
    ``tokens`` parting from ``rows`` by no more than three times what a different valid rounding of the same
    gradient does (``G_B`` 0.0819, ``G_N`` 0.1151), and such a rounding alone by more than 0.01: in that regime only
    (not 4,096 tokens, other cards, text or longer training) the gap is no evidence of a token-gather defect.
    ``rows`` keeps the old trajectory. The default moves there by the owner's decision; no mechanism is claimed."""
    setting = _gather_setting()
    # Reads the fp32 expert absmax: a double-quantized one (E4B_ABSMAX_DQ=1) is refused by name.
    from ..absmax_dq import refuse_compressed_absmax
    refuse_compressed_absmax(model, "enable_hybrid_train")
    from .hybrid import enable_hybrid_tier
    from ..lora import EpilogueContractError, ExpertsLoRA, assert_stock_epilogue, refuse_expert_adapter_design

    for m in model.modules():
        if isinstance(m, ExpertsLoRA):
            refuse_expert_adapter_design("enable_hybrid_train", m, only_groups=True)
    n = enable_hybrid_tier(model, arena_path, manifest, **kw)
    targets = set(map(id, target_modules(model)))
    lora_of = {id(m.base): m for _, m in model.named_modules()
               if isinstance(m, ExpertsLoRA) and id(m.base) in targets}

    for i, mod in enumerate(target_modules(model)):
        st = mod._hot_residency
        # `_glu` above reproduces the stock epilogue plus the V4 clamp it reads off
        # the tier state; a module carrying anything else (per-expert biases, a GLU
        # scalar nothing here consumes) is refused BY STRUCTURE through the same
        # contract the adapter and every training enabler apply (#397). gpt-oss
        # lands here -- it used to be refused by the tier's `gptoss` flag alone.
        try:
            assert_stock_epilogue(mod)
        except EpilogueContractError as exc:
            from .hybrid import disable_hybrid_tier
            disable_hybrid_tier(model)
            raise EpilogueContractError(
                f"module {i}: hybrid train does not ship this epilogue -- refusing "
                f"rather than running it unexercised: {exc}") from exc
        if setting == "tokens" and mod.compute_dtype is not None:
            try:
                _refuse_token_dtype(mod.compute_dtype, f"at enable time (module {i})")
            except TypeError:
                from .hybrid import disable_hybrid_tier
                disable_hybrid_tier(model)
                raise
        lora = lora_of.get(id(mod))
        host = lora if lora is not None else mod
        serve = host.forward
        base_serve = mod.forward       # the tier-installed serve wrapper
        # Unset, a module that declares its compute dtype is resolved here; one that does not is resolved at each
        # call, from the dtype it is given, and the stats then record what that call ran.
        declared = mod.compute_dtype
        stats = {"gather": setting or (_GATHER_DEFAULT if declared is None else _resolve_gather(None, declared)),
                 "gather_source": _GATHER_ENV if setting else "default",
                 "train_forward_calls": 0, "token_gather_calls": 0}

        def _fwd(hidden, top_k_index, top_k_weights,
                 _st=st, _lora=lora, _serve=serve, _base_serve=base_serve,
                 _gather=setting, _stats=stats):
            if torch.is_grad_enabled() and (
                    hidden.requires_grad or top_k_weights.requires_grad
                    or (_lora is not None and any(
                        p.requires_grad for p in _lora.parameters()
                        if p is not None))):
                return _train_forward(_st, _lora, hidden, top_k_index,
                                      top_k_weights, _gather, _stats)
            # No-grad routing must not pass through ExpertsLoRA.forward:
            # its delegation predicate refuses under model.training, and
            # the inline fallback reads base storage the streaming loader
            # never materializes — reentrant checkpointing's no-grad outer
            # pass and any train()+no_grad validation forward would leave
            # the tier and crash at scale (Bugbot, HIGH). Route on the
            # adapter's own state instead:
            if _lora is not None:
                # FRESH zero test, never the cached _adapter_is_zero: an
                # optimizer step mutates B without invalidating that cache,
                # so a True cached during warm-up (B still zero) would
                # silently drop the trained deltas from every later no-grad
                # forward. Two device reductions per call — noise against a
                # validation forward.
                if not (bool(_lora.gate_up_lora_B.any())
                        or bool(_lora.down_lora_B.any())):
                    # delta identically zero: the fused tier serve path,
                    # immune to the training flag
                    return _base_serve(hidden, top_k_index, top_k_weights)
                # trained adapter under no-grad: deltas must still apply and
                # the fused serve path cannot inject them — run the train
                # forward's math grad-free (buses + deltas, no base-storage
                # reads); slower than fused serve, correct at any scale
                return _train_forward(_st, _lora, hidden, top_k_index,
                                      top_k_weights, _gather, _stats)
            return _serve(hidden, top_k_index, top_k_weights)

        host.forward = _fwd
        setattr(host, _MARKER, serve)
        setattr(host, _STATS, stats)
    return n


def hybrid_train_stats(model) -> list:
    """Per patched module, in module order: ``{"gather", "gather_source", "train_forward_calls",
    "token_gather_calls"}``. ``gather`` is the mode the module runs, and ``gather_source`` says whether
    ``E4B_HYBRID_TRAIN_GATHER`` named it or it is the default. Both counters are incremented at entry, so under
    ``tokens`` they are equal and under ``rows`` the second is zero."""
    return [dict(getattr(m, _STATS)) for _, m in model.named_modules() if hasattr(m, _STATS)]


def disable_hybrid_train(model) -> int:
    """Remove the seam (restoring the forward it wrapped), then tear down
    the tier."""
    from .hybrid import disable_hybrid_tier

    for _, m in model.named_modules():
        if hasattr(m, _MARKER):
            m.forward = getattr(m, _MARKER)
            delattr(m, _MARKER)
            if hasattr(m, _STATS):
                delattr(m, _STATS)
    return disable_hybrid_tier(model)
