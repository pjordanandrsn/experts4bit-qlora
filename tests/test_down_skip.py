# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Skipping the down projection's forward in the checkpoint recompute (``E4B_DOWN_SKIP=1``, engines/down_skip.py).

Checked on a CPU through the shipped ``enable_fast_train`` -> ``fused_experts_train_forward`` ->
``ckpt_offload.reentrant_checkpoint`` path, on a tiny transformers Qwen3-MoE loaded by ``load_moe_4bit_streaming``
(NF4 experts under ``ExpertsLoRA``), offloaded (P140's configuration) and resident, under the stock accumulation loop
and ``layer_major_step`` (``moe_group`` 1 and 2), alone and with ``E4B_ROUTE_PLAN_REUSE=1``:

- the identity that holds: every loss of the step is the same bytes, and the last decoder layer's expert adapters'
  gradients (the first the backward reaches, so their incoming gradient is the same) are the same bytes; every other
  gradient is close, not equal, because the routing-weight gradient is rebuilt and flows through the router;
- at one MoE module, with the routing weights a leaf: the input's and all four adapters' gradients are the same bytes,
  and the routing weights' gradient on both paths sits inside the same bar against a float64 oracle; with the routing
  weights frozen, every gradient is the same bytes;
- the counters: every recompute skips, every module is probed once per process;
- the probe: a reader of the MoE output in the backward (a norm after the block; an op that keeps it on its context)
  raises ``DownSkipProbeError``, marks the module ineligible, and the retried step is the flag-off step's bytes;
- a zero routing weight raises ``DownSkipZeroWeightError`` out of ``backward()`` and turns the skip off;
- flag off is the old behaviour: the checkpoint gets the function itself;
- the offload / NVMe residency contract: the same stagings and the same stage-guard calls in the backward;
- refusals: a grouped-nf4-gemm whose composition differs, and Hugging Face's checkpoint, run the full path;
- mutants go red: a skip in the first forward, a dropped routing-weight gradient, a skip of the whole MoE call, and a
  delta that misses its gradient.

THE ONE STAND-IN: grouped-nf4-gemm needs CUDA and Triton, so CPU modules named ``nf4_qlora`` and ``nf4_route`` are put in
``sys.modules`` for each test. They keep the real package's composition, which ``down_skip.gnf4_contract`` checks on the
source: ``fused_grouped_lora`` is ``gemm_4bit_grouped_train`` (``FusedGroupedNf4.apply``: per expert group the NF4 expert
dequantized by bitsandbytes and an fp32 GEMM, the result in bf16 as every real route returns it; its backward re-reads
the weights through ``weights_fn``) plus ``lora_delta_grouped`` added after ``delta.to(out.dtype)``. The CUDA case at the
end runs the real kernels where they are installed.
"""
import inspect
import json
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")
pytest.importorskip("safetensors")

from experts4bit_qlora.engines import ckpt_offload, down_skip, fast, route_plan  # noqa: E402
from experts4bit_qlora.engines.layer_major import layer_major_step  # noqa: E402
from experts4bit_qlora.engines.offload import _ExpertOffload, offload_handles  # noqa: E402


@pytest.fixture(autouse=True)
def _the_synchronous_staging_path(monkeypatch):
    """This lane's registered stagings are the synchronous path's: backward prefetch and the backward index cache, on by
    default in layer_major_step since lanes BIX (#2303) and BXS (#2307), are set off here."""
    monkeypatch.setenv("E4B_BACKWARD_PREFETCH", "0")
    monkeypatch.setenv("E4B_BACKWARD_INDEX_CACHE", "0")

N_LAYERS, E, TOP_K, VOCAB, M = 3, 8, 2, 97, 3
WIDTHS = (9, 14, 6)
WEIGHTS = [1.0 / M] * M
LAST = f"model.layers.{N_LAYERS - 1}.mlp.experts."
#: The routing-weight gradient's bar against the float64 oracle, per row, relative to sum_j |g_j| |D_j| (both paths).
GW_BAR = 2.0 ** -6


# --------------------------------------------------------------------------- #
# the stand-in kernel package
# --------------------------------------------------------------------------- #

def _decode(packed_e, absmax_e, n, k):
    import bitsandbytes.functional as F
    from bitsandbytes.functional import QuantState
    state = QuantState(absmax=absmax_e.reshape(-1).float(), shape=torch.Size((n, k)), blocksize=64, quant_type="nf4",
                       code=F.get_4bit_type("nf4", device=packed_e.device), dtype=torch.float32)
    return F.dequantize_4bit(packed_e.reshape(-1, 1), quant_state=state)


KERNEL = {"weights_fn_reads": 0, "routes": 0, "dgrads": 0}
#: The frozen projection's output dtype: bf16, as every real route returns it; float32 only for the accuracy reference.
OUT_DTYPE = [torch.bfloat16]
#: As the real package: a call with at most this many present groups takes the dense route under ``auto``.
DENSE_AUTO_MAX_GROUPS = 3


def train_gemm_route(dev=None, n_groups=None):
    """The real package's rule, in miniature: GNF4_TRAIN_GEMM = auto | fused | dense; auto is dense for 1 to 3 groups."""
    KERNEL["routes"] += 1
    v = os.environ.get("GNF4_TRAIN_GEMM", "auto")
    if v != "auto":
        return v
    return "dense" if n_groups is not None and 0 < int(n_groups) <= DENSE_AUTO_MAX_GROUPS else "fused"


def _gemm(a, w, route, exact=False):
    """Each route and each dgrad choice rounds its own way, so a context with the wrong route or dgrad flag changes
    the bytes: dense multiplies by bf16 weights, fused in fp32, the exact decode loop in float64."""
    if exact:
        return a.double() @ w.double()
    if route == "dense":
        return (a.to(torch.bfloat16) @ w.to(torch.bfloat16)).float()
    return a.float() @ w


class FusedGroupedNf4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a_cat, packed, absmax, sizes, expert_ids, weights_fn=None, dgrad_kernel=True):
        from nf4_route import train_gemm_route
        ctx.dgrad_kernel = dgrad_kernel
        ctx.route = train_gemm_route(a_cat.device, len(sizes))
        n_exp, n, half = packed.shape
        assert a_cat.is_contiguous() and len(sizes) == len(expert_ids) and sum(sizes) == a_cat.shape[0]
        outs, row = [], 0
        for rows, e in zip(sizes, expert_ids):
            outs.append(_gemm(a_cat[row:row + rows], _decode(packed[e], absmax[e], n, 2 * half).t(), ctx.route))
            row += rows
        ctx.weights_fn = weights_fn
        if weights_fn is None:
            ctx.packed, ctx.absmax = packed, absmax
        else:
            ctx.packed = ctx.absmax = None
            ctx.wshape = (packed.shape[0], packed.shape[1], packed.shape[2])
        ctx.sizes = sizes
        ctx.expert_ids = expert_ids
        return torch.cat(outs).to(OUT_DTYPE[0])

    @staticmethod
    def backward(ctx, grad_out):
        grad_a = None
        if ctx.needs_input_grad[0]:
            if ctx.weights_fn is not None:
                packed, absmax = ctx.weights_fn()
                KERNEL["weights_fn_reads"] += 1
            else:
                packed, absmax = ctx.packed, ctx.absmax
            route = getattr(ctx, "route", "fused")
            KERNEL["dgrads"] += 1
            n_exp, n, half = packed.shape
            outs, row = [], 0
            for rows, e in zip(ctx.sizes, ctx.expert_ids):
                w = _decode(packed[e], absmax[e], n, 2 * half)
                outs.append(_gemm(grad_out[row:row + rows], w, route, exact=not ctx.dgrad_kernel).float())
                row += rows
            grad_a = torch.cat(outs).to(OUT_DTYPE[0])
        return grad_a, None, None, None, None, None, None


def gemm_4bit_grouped_train(a_cat, packed, absmax, sizes, expert_ids, weights_fn=None, dgrad_kernel=True):
    return FusedGroupedNf4.apply(a_cat, packed, absmax, sizes, expert_ids, weights_fn, dgrad_kernel)


def lora_delta_grouped(a_cat, lora_A, lora_B, sizes, expert_ids, scaling=1.0):
    parts, row = [], 0
    for rows, e in zip(sizes, expert_ids):
        if rows:
            x = a_cat[row:row + rows].to(lora_A.dtype)
            parts.append((x @ lora_A[e].t()) @ lora_B[e].t() * scaling)
        row += rows
    return torch.cat(parts) if parts else None


def fused_grouped_lora(a_cat, packed, absmax, sizes, expert_ids, lora_A=None, lora_B=None, weights_fn=None, scaling=1.0,
                       dgrad_kernel=True):
    out = gemm_4bit_grouped_train(a_cat, packed, absmax, sizes, expert_ids,
                                  weights_fn=weights_fn, dgrad_kernel=dgrad_kernel)
    if lora_A is None or lora_B is None:
        return out
    delta = lora_delta_grouped(a_cat, lora_A, lora_B, sizes, expert_ids, scaling)
    return out + delta.to(out.dtype)


def fused_grouped_lora_exact_default(a_cat, packed, absmax, sizes, expert_ids, lora_A=None, lora_B=None,
                                     weights_fn=None, scaling=1.0, dgrad_kernel=False):
    """``fused_grouped_lora`` with the exact decode loop as its default backward: the default the skip must read."""
    out = gemm_4bit_grouped_train(a_cat, packed, absmax, sizes, expert_ids,
                                  weights_fn=weights_fn, dgrad_kernel=dgrad_kernel)
    if lora_A is None or lora_B is None:
        return out
    delta = lora_delta_grouped(a_cat, lora_A, lora_B, sizes, expert_ids, scaling)
    return out + delta.to(out.dtype)


def fused_grouped_lora_0_53(a_cat, packed, absmax, sizes, expert_ids, lora_A=None, lora_B=None, weights_fn=None, scaling=1.0,
                            dgrad_kernel=True, *, frozen_expert_ids=None):
    """``fused_grouped_lora`` as grouped-nf4-gemm composes it since 0.53.0: the frozen rows can have ids of their own."""
    physical = expert_ids if frozen_expert_ids is None else frozen_expert_ids
    out = gemm_4bit_grouped_train(a_cat, packed, absmax, sizes, physical,
                                  weights_fn=weights_fn, dgrad_kernel=dgrad_kernel)
    if lora_A is None or lora_B is None:
        return out
    delta = lora_delta_grouped(a_cat, lora_A, lora_B, sizes, expert_ids, scaling)
    return out + delta.to(out.dtype)


KERNELS = pytest.mark.parametrize("fused", [fused_grouped_lora, fused_grouped_lora_0_53], ids=["up to 0.52.0", "since 0.53.0"])


def _use(monkeypatch, fused):
    monkeypatch.setattr(sys.modules["nf4_qlora"], "fused_grouped_lora", fused)
    down_skip._CONTRACT.clear()


def _stub_modules():
    q = types.ModuleType("nf4_qlora")
    for name in ("FusedGroupedNf4", "gemm_4bit_grouped_train", "lora_delta_grouped", "fused_grouped_lora"):
        setattr(q, name, globals()[name])
    r = types.ModuleType("nf4_route")
    r.train_gemm_route = train_gemm_route
    return q, r


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    q, r = _stub_modules()
    monkeypatch.setitem(sys.modules, "nf4_qlora", q)
    monkeypatch.setitem(sys.modules, "nf4_route", r)
    for var in ("E4B_FUSED_ROPE", "E4B_FUSED_RMSNORM", "E4B_TRAIN_FUSE_QKV", "E4B_CHUNKED_LM_LOSS"):
        monkeypatch.setenv(var, "0")
    for var in ("E4B_DOWN_SKIP", "GNF4_TRAIN_GEMM", "E4B_ROUTE_PLAN_REUSE", "E4B_CKPT_OFFLOAD", "E4B_MOE_KEEP_LAYERS", "E4B_GROUPING",
                "E4B_TRAIN_DET_GATHER", "E4B_TRAIN_DETERMINISTIC", "E4B_ABSMAX_DQ", "E4B_COMBINE_CHUNK"):
        monkeypatch.delenv(var, raising=False)
    down_skip.reset_down_skip()
    route_plan.reset_route_plan_reuse()
    _ExpertOffload._resident = None
    for k in KERNEL:
        KERNEL[k] = 0
    OUT_DTYPE[0] = torch.bfloat16
    yield
    OUT_DTYPE[0] = torch.bfloat16
    down_skip.reset_down_skip()
    route_plan.reset_route_plan_reuse()
    _ExpertOffload._resident = None


# --------------------------------------------------------------------------- #
# the model
# --------------------------------------------------------------------------- #

def _qwen3_moe_checkpoint(d):
    """A random 3-layer Qwen3-MoE in its on-disk (per-expert) layout, at sizes the NF4 blocksize accepts."""
    from safetensors.torch import save_file

    torch.manual_seed(0)
    model = tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        hidden_size=128, intermediate_size=256, moe_intermediate_size=128, num_hidden_layers=N_LAYERS,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, num_experts=E, num_experts_per_tok=TOP_K,
        vocab_size=VOCAB, decoder_sparse_step=1, mlp_only_layers=[], max_position_embeddings=64))
    new = {}
    for key, v in model.state_dict().items():
        if key.endswith("experts.gate_up_proj"):
            base = key[: -len("gate_up_proj")]
            for e in range(v.shape[0]):
                g, u = v[e].chunk(2, dim=0)
                new[f"{base}{e}.gate_proj.weight"] = g
                new[f"{base}{e}.up_proj.weight"] = u
        elif key.endswith("experts.down_proj"):
            base = key[: -len("down_proj")]
            for e in range(v.shape[0]):
                new[f"{base}{e}.down_proj.weight"] = v[e]
        else:
            new[key] = v
    new = {key: v.to(torch.bfloat16).contiguous().clone() for key, v in new.items()}
    save_file(new, os.path.join(d, "model.safetensors"))
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {key: "model.safetensors" for key in new}}, f)
    model.config.save_pretrained(d)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    d = tmp_path_factory.mktemp("dsk-qwen3moe")
    _qwen3_moe_checkpoint(str(d))
    return str(d)


def _load(path, offload=True, device="cpu"):
    """P140's configuration in miniature: NF4 experts (offloaded or resident) under ExpertsLoRA, gradient checkpointing
    on, then ``enable_fast_train`` (the fused training forward and e4b's reentrant checkpoint on every layer)."""
    from quant_guard import load_or_skip

    torch.manual_seed(0)
    model, _ = load_or_skip(path, device, torch.float32, r=4, alpha=8, offload=offload, pin=False, quant_type="nf4")
    for n, p in model.named_parameters():
        if "lora_B" in n:                      # B = 0 at init would leave every A gradient zero
            torch.nn.init.normal_(p, std=0.02)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    assert fast.enable_fast_train(model) == N_LAYERS
    return model


def _batches(dev="cpu", seed=3):
    g = torch.Generator().manual_seed(seed)
    out = []
    for w in WIDTHS:
        ids = torch.randint(1, VOCAB, (2, w), generator=g)
        att = torch.ones(2, w, dtype=torch.long)
        att[1, w - 2:] = 0
        out.append({"input_ids": ids.to(dev), "labels": ids.masked_fill(att == 0, -100).to(dev), "attention_mask": att.to(dev)})
    return out


def _stock(model, batches, weights):
    losses = []
    for b, w in zip(batches, weights):
        out = model(**b)
        (out.loss * w).backward()
        losses.append(out.loss.detach())
    return losses


def _run(model, loop):
    batches = _batches(next(model.parameters()).device.type)
    if loop == "stock":
        return _stock(model, batches, WEIGHTS)
    return layer_major_step(model, batches, WEIGHTS, moe_group=2 if loop == "xmb" else 1)


def _step(model, loop):
    model.zero_grad(set_to_none=True)
    losses = _run(model, loop)
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    assert any("lora" in n for n in grads)
    return [x.clone() for x in losses], grads


def _flag(monkeypatch, on, keep_probes=True):
    monkeypatch.setenv("E4B_DOWN_SKIP", "1" if on else "0")
    down_skip.reset_down_skip(probes=not keep_probes)


def _same_bytes(a, b):
    (la, ga), (lb, gb) = a, b
    assert len(la) == len(lb) and all(torch.equal(x, y) for x, y in zip(la, lb))
    assert ga.keys() == gb.keys()
    for n in ga:
        assert ga[n].dtype == gb[n].dtype and torch.equal(ga[n], gb[n]), n


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def _identity_that_holds(on, off):
    """The step's losses are the same bytes; the last layer's expert adapters' gradients are the same bytes; the rest
    are close, normwise (the rebuilt routing-weight gradient moves them at rounding level: 0.2 to 0.6 % here)."""
    (lo, go), (lf, gf) = on, off
    assert all(torch.equal(x, y) for x, y in zip(lo, lf)), "the forward moved"
    assert go.keys() == gf.keys()
    last = [n for n in go if n.startswith(LAST) and "lora" in n]
    assert len(last) == 4, last
    for n in last:
        assert torch.equal(go[n], gf[n]), n
    for n in go:
        assert _rel(go[n], gf[n]) <= 2e-2, (n, _rel(go[n], gf[n]))


LOOPS = ("stock", "layer_major", "xmb")


def _backwards(loop):
    return M if loop == "stock" else 1


# --------------------------------------------------------------------------- #
# the identity that holds, the counters, the probe once per process
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("offload", [True, False], ids=["offloaded", "resident"])
@pytest.mark.parametrize("ckpt_mode", ["reentrant", "1"], ids=["reentrant", "inputs-on-host"])
@pytest.mark.parametrize("loop", LOOPS)
def test_every_recompute_skips_and_the_identity_holds(ckpt, monkeypatch, loop, ckpt_mode, offload):
    monkeypatch.setenv("E4B_CKPT_OFFLOAD", ckpt_mode)
    model = _load(ckpt, offload=offload)
    _step(model, loop)                                   # layer-major's first step runs its drift guard; untested here
    passes = N_LAYERS * (M if loop != "xmb" else 2)      # MoE calls per forward of the step (XMB: groups of 2 of 3)

    _flag(monkeypatch, False)
    off = _step(model, loop)
    assert down_skip.STATS["skipped"] == down_skip.STATS["forwards"] == 0

    _flag(monkeypatch, True)
    on = _step(model, loop)                              # the first step probes every module
    s = down_skip.STATS
    probed = N_LAYERS if loop == "stock" else passes    # a probe settles at the end of its backward: one backward, all probed
    assert (s["forwards"], s["skipped"], s["full"], s["probes"], s["probe_failures"]) == (passes, passes, 0, probed, 0)
    assert s["checks"] == _backwards(loop) and s["zero_weights"] == 0 and s["disabled"] is None
    _identity_that_holds(on, off)

    _flag(monkeypatch, True)
    again = _step(model, loop)                           # probed: no hooks, the same bytes as the probed step
    assert (down_skip.STATS["skipped"], down_skip.STATS["probes"]) == (passes, 0)
    _same_bytes(again, on)


@pytest.mark.parametrize("loop", ("stock", "layer_major"))
def test_the_skip_is_as_accurate_as_the_full_path(ckpt, monkeypatch, loop):
    """Against a reference that keeps the frozen projection's output in float32 (the full path, flag off), the gradients
    the skip moves are no further off than the full path's own: the full path rounds D to bf16, the skip rounds w g and
    the dgrad, and neither is the better answer."""
    model = _load(ckpt)
    _step(model, loop)
    _flag(monkeypatch, False)
    off = _step(model, loop)
    _flag(monkeypatch, True)
    on = _step(model, loop)
    _flag(monkeypatch, False)
    OUT_DTYPE[0] = torch.float32
    ref = _step(model, loop)
    moved = [n for n in off[1] if not torch.equal(on[1][n], off[1][n])]
    assert moved and not any(n.startswith(LAST) for n in moved)
    err_on = sum(_rel(on[1][n], ref[1][n]) for n in moved)
    err_off = sum(_rel(off[1][n], ref[1][n]) for n in moved)
    assert err_on <= 1.25 * err_off, (err_on, err_off)


@pytest.mark.parametrize("loop", ("stock", "layer_major"))
def test_it_composes_with_route_plan_reuse(ckpt, monkeypatch, loop):
    model = _load(ckpt)
    _step(model, loop)
    _flag(monkeypatch, True)
    alone = _step(model, loop)
    monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "1")
    route_plan.reset_route_plan_reuse()
    _flag(monkeypatch, True)
    both = _step(model, loop)
    passes = N_LAYERS * M
    assert route_plan.STATS["reused"] == passes and down_skip.STATS["skipped"] == passes
    _same_bytes(both, alone)


# --------------------------------------------------------------------------- #
# one MoE module: what is byte-equal, and the routing-weight gradient against float64
# --------------------------------------------------------------------------- #

def _module_case(seed=5, tokens=23):
    g = torch.Generator().manual_seed(seed)
    hs = torch.randn(tokens, 128, generator=g)
    idx = torch.stack([torch.randperm(E, generator=g)[:TOP_K] for _ in range(tokens)])
    wts = torch.softmax(torch.randn(tokens, TOP_K, generator=g), -1)
    up = torch.randn(tokens, 128, generator=g)
    return hs, idx, wts, up


def _module_grads(mod, hs, idx, wts, up, weights_grad=True):
    h = hs.clone().requires_grad_(True)
    w = wts.clone().requires_grad_(weights_grad)
    for p in mod.parameters():
        p.grad = None
    if weights_grad:
        out = ckpt_offload.reentrant_checkpoint(lambda a, b: mod(a, idx, b), h, w)
    else:
        out = ckpt_offload.reentrant_checkpoint(lambda a: mod(a, idx, w), h)
    out.backward(up)
    grads = {"hidden": h.grad.clone(), **{n: p.grad.clone() for n, p in mod.named_parameters() if p.grad is not None}}
    return out.detach(), grads, (w.grad.clone() if weights_grad else None)


def _oracle_gw(mod, hs, idx, up):
    """g_t . D_i in float64: every expert dequantized, the adapters applied, the base's own epilogue."""
    from experts4bit_qlora.absmax_dq import expert_absmax_fp32
    from experts4bit_qlora.lora import _epilogue
    base = mod.base
    (n1, k1), (n2, k2) = base._gate_up_shape, base._down_shape
    gu = base.gate_up_proj.view(E, n1, k1 // 2)
    dn = base.down_proj.view(E, n2, k2 // 2)
    agu, adn = expert_absmax_fp32(base, "gate_up"), expert_absmax_fp32(base, "down")
    s = float(mod.scaling)
    out = torch.zeros(idx.shape, dtype=torch.float64)
    scale = torch.zeros(idx.shape, dtype=torch.float64)
    for t in range(idx.shape[0]):
        for j in range(idx.shape[1]):
            e = int(idx[t, j])
            x = hs[t].double()
            p = _decode(gu[e], agu[e], n1, k1).double() @ x \
                + s * mod.gate_up_lora_B[e].double() @ (mod.gate_up_lora_A[e].double() @ x)
            h = _epilogue(base, p[None])[0]
            d = _decode(dn[e], adn[e], n2, k2).double() @ h \
                + s * mod.down_lora_B[e].double() @ (mod.down_lora_A[e].double() @ h)
            out[t, j] = up[t].double() @ d
            scale[t, j] = (up[t].double().abs() * d.abs()).sum()
    return out, scale


@pytest.mark.parametrize("chunk", ["whole", "chunked"])
def test_one_module_is_byte_equal_off_the_router_path_and_gw_is_inside_the_bar(ckpt, monkeypatch, chunk):
    if chunk == "chunked":                               # the combine's row chunks, as on packed rows (same bytes)
        monkeypatch.setattr(fast, "COMBINE_CHUNK_MIN_BYTES", 0)
        monkeypatch.setattr(fast, "COMBINE_CHUNK_BYTES", 16 * 128 * 4)
    model = _load(ckpt, offload=False)
    mod = model.model.layers[0].mlp.experts
    hs, idx, wts, up = _module_case()
    _flag(monkeypatch, False)
    out_off, g_off, gw_off = _module_grads(mod, hs, idx, wts, up)
    _flag(monkeypatch, True, keep_probes=False)
    out_on, g_on, gw_on = _module_grads(mod, hs, idx, wts, up)
    assert down_skip.STATS["skipped"] == 1 and down_skip.STATS["probes"] == 1 and down_skip.STATS["checks"] == 1
    if chunk == "chunked":
        assert fast.COMBINE_STATS["chunked_bwd"] >= 2
    assert torch.equal(out_on, out_off)                  # the checkpoint's output is the first forward's
    assert g_on.keys() == g_off.keys() and len(g_on) == 5
    for n in g_on:
        assert torch.equal(g_on[n], g_off[n]), n
    oracle, scale = _oracle_gw(mod, hs, idx, up)
    err_on = ((gw_on.double() - oracle).abs() / scale).max().item()
    err_off = ((gw_off.double() - oracle).abs() / scale).max().item()
    assert err_off <= GW_BAR and err_on <= GW_BAR, (err_on, err_off)


@KERNELS
def test_with_the_routing_weights_frozen_every_gradient_is_the_same_bytes(ckpt, monkeypatch, fused):
    _use(monkeypatch, fused)
    model = _load(ckpt, offload=False)
    mod = model.model.layers[1].mlp.experts
    hs, idx, wts, up = _module_case(seed=8)
    _flag(monkeypatch, False)
    _, g_off, _ = _module_grads(mod, hs, idx, wts, up, weights_grad=False)
    _flag(monkeypatch, True, keep_probes=False)
    _, g_on, _ = _module_grads(mod, hs, idx, wts, up, weights_grad=False)
    assert down_skip.STATS["skipped"] == 1 and down_skip.STATS["checks"] == 0      # no weight gradient: no flag to read
    for n in g_on:
        assert torch.equal(g_on[n], g_off[n]), n


@pytest.mark.parametrize("groups", ["many", "few"])
@pytest.mark.parametrize("route", ["auto", "fused", "dense"])
@pytest.mark.parametrize("dgrad", ["default_true", "default_false", "kwarg_true"])
def test_the_frozen_dgrad_takes_the_forwards_route_and_dgrad_choice(ckpt, monkeypatch, dgrad, route, groups):
    """The fake context must carry the route the forward would choose (by device and group count) and the dgrad choice
    (the call's kwarg, else ``fused_grouped_lora``'s default): each changes the stand-in's bytes."""
    monkeypatch.setenv("GNF4_TRAIN_GEMM", route)
    if dgrad == "default_false":
        monkeypatch.setattr(sys.modules["nf4_qlora"], "fused_grouped_lora", fused_grouped_lora_exact_default)
    down_skip._CONTRACT.clear()
    assert down_skip.gnf4_contract() is None
    model = _load(ckpt, offload=False)
    if dgrad == "kwarg_true":
        fast.disable_fast_train(model)
        assert fast.enable_fast_train(model, dgrad=True) == N_LAYERS
    mod = model.model.layers[0].mlp.experts
    hs, idx, wts, up = _module_case()
    if groups == "few":
        idx = idx % 2                                    # two present experts: auto takes the dense route
        idx[:, 1] = 1 - idx[:, 0]
    _flag(monkeypatch, False)
    _, g_off, gw_off = _module_grads(mod, hs, idx, wts, up)
    _flag(monkeypatch, True, keep_probes=False)
    _, g_on, gw_on = _module_grads(mod, hs, idx, wts, up)
    assert down_skip.STATS["skipped"] == 1
    for n in g_on:
        assert torch.equal(g_on[n], g_off[n]), n
    down_skip._CONTRACT.clear()


# --------------------------------------------------------------------------- #
# the probe
# --------------------------------------------------------------------------- #

class _NormAfter(torch.nn.Module):
    """A norm on the MoE block's output (as Gemma-family layers have): its backward reads the output."""

    def __init__(self, block, width):
        super().__init__()
        self.block = block
        self.norm = torch.nn.RMSNorm(width)

    def forward(self, x):
        return self.norm(self.block(x))


class _Stash(torch.autograd.Function):
    """An op that keeps its input on its context, not through save_for_backward: the saved-tensors hook cannot see it,
    the input-gradient hook can."""

    @staticmethod
    def forward(ctx, x):
        ctx.x = x.detach()
        return x * 1.0

    @staticmethod
    def backward(ctx, g):
        return g * torch.tanh(ctx.x) + g


class _StashAfter(torch.nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        return _Stash.apply(self.block(x))


@pytest.mark.parametrize("reader", ["norm", "stash"])
@pytest.mark.parametrize("loop", ("stock", "layer_major"))
def test_a_reader_of_the_moe_output_fails_the_probe_and_the_retry_runs_in_full(ckpt, monkeypatch, loop, reader):
    model = _load(ckpt)
    lay = model.model.layers[1]
    lay.mlp = _NormAfter(lay.mlp, 128) if reader == "norm" else _StashAfter(lay.mlp)
    _step(model, loop)
    _flag(monkeypatch, False)
    off = _step(model, loop)

    _flag(monkeypatch, True, keep_probes=False)
    model.zero_grad(set_to_none=True)
    with pytest.raises(down_skip.DownSkipProbeError, match="Discard them"):
        _run(model, loop)
    assert down_skip.STATS["probe_failures"] == 1
    target = lay.mlp.block.experts
    assert down_skip._ELIGIBLE.get(target) is False

    _flag(monkeypatch, True)                             # the probes are kept: the module recomputes in full now
    retry = _step(model, loop)
    s = down_skip.STATS
    assert s["refused"] == {"the module's probe found a reader of the MoE output": M}
    assert s["skipped"] == (N_LAYERS - 1) * M
    _identity_that_holds(retry, off)
    assert all(torch.equal(retry[1][n], off[1][n]) for n in off[1] if ".layers.2." in n and "experts" in n)


class _WhereAfter(torch.nn.Module):
    """A leaky ReLU written with ``torch.where``: its backward saves only a bool mask, which carries the MoE output's
    value (its sign) without its NaN."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        y = self.block(x)
        return torch.where(y > 0, y, 0.5 * y)


@pytest.mark.parametrize("loop", ("stock", "layer_major"))
def test_a_reader_through_a_mask_fails_the_probe(ckpt, monkeypatch, loop):
    model = _load(ckpt)
    lay = model.model.layers[1]
    lay.mlp = _WhereAfter(lay.mlp)
    _step(model, loop)
    _flag(monkeypatch, False)
    off = _step(model, loop)
    _flag(monkeypatch, True, keep_probes=False)
    model.zero_grad(set_to_none=True)
    with pytest.raises(down_skip.DownSkipProbeError, match="torch.bool"):
        _run(model, loop)
    assert down_skip._ELIGIBLE.get(lay.mlp.block.experts) is False
    _flag(monkeypatch, True)
    _identity_that_holds(_step(model, loop), off)


@pytest.mark.parametrize("reader", ["norm", "where"])
def test_readers_in_every_layer_are_all_found_in_one_backward(ckpt, monkeypatch, reader):
    model = _load(ckpt)
    for lay in model.model.layers:
        lay.mlp = _NormAfter(lay.mlp, 128) if reader == "norm" else _WhereAfter(lay.mlp)
    _step(model, "layer_major")
    _flag(monkeypatch, False)
    off = _step(model, "layer_major")
    _flag(monkeypatch, True, keep_probes=False)
    model.zero_grad(set_to_none=True)
    with pytest.raises(down_skip.DownSkipProbeError):
        _run(model, "layer_major")
    assert down_skip.STATS["probe_failures"] == 1
    assert all(down_skip._ELIGIBLE.get(lay.mlp.block.experts) is False for lay in model.model.layers)
    _flag(monkeypatch, True)
    retry = _step(model, "layer_major")                 # one discarded step, then the full path everywhere
    assert down_skip.STATS["skipped"] == 0
    _same_bytes(retry, off)


def test_hidden_readers_in_every_layer_never_give_a_silent_nan_step(ckpt, monkeypatch):
    """Readers only the gradient hook can see, in every layer: each backward finds the topmost unfound one, the layers
    below it (whose incoming gradient already held NaN) stay unprobed, and no step returns NaN gradients quietly."""
    model = _load(ckpt)
    for lay in model.model.layers:
        lay.mlp = _StashAfter(lay.mlp)
    _step(model, "stock")
    _flag(monkeypatch, False)
    off = _step(model, "stock")
    _flag(monkeypatch, True, keep_probes=False)
    raised = 0
    for _ in range(N_LAYERS + 1):
        model.zero_grad(set_to_none=True)
        try:
            _run(model, "stock")
        except down_skip.DownSkipProbeError:
            raised += 1
            continue
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert all(torch.isfinite(g).all() for g in grads)
        break
    assert raised == N_LAYERS
    assert all(down_skip._ELIGIBLE.get(lay.mlp.block.experts) is False for lay in model.model.layers)
    _same_bytes(_step(model, "stock"), off)


def test_a_refused_module_is_never_probed(ckpt, monkeypatch):
    model = _load(ckpt)
    _step(model, "stock")
    calls = []
    real = down_skip._probed_call
    monkeypatch.setattr(down_skip, "_probed_call", lambda *a: calls.append(1) or real(*a))
    _flag(monkeypatch, True, keep_probes=False)
    monkeypatch.setattr(down_skip, "gnf4_contract", lambda: "refused for the test")
    _step(model, "stock")
    assert calls == [] and down_skip.STATS["probes"] == 0 and down_skip.STATS["skipped"] == 0


def test_a_backward_that_raised_leaves_nothing_for_the_next(ckpt, monkeypatch):
    """A zero routing weight flagged in a backward that then raised (its end-of-backward read never ran) does not
    surface in the next, clean backward."""
    model = _load(ckpt)

    def zero_one(mod, args, out):
        logits, scores, idx = out
        scores = scores.clone()
        scores[0, -1] = 0.0
        return logits, scores, idx

    def abort(mod, args, out):
        def boom(g):
            raise RuntimeError("aborted for the test")
        out.register_hook(boom)
        return out

    _step(model, "stock")
    _flag(monkeypatch, True)
    hooks = [model.model.layers[1].mlp.gate.register_forward_hook(zero_one),
             model.model.embed_tokens.register_forward_hook(abort)]
    model.zero_grad(set_to_none=True)
    with pytest.raises(RuntimeError, match="aborted for the test"):
        _run(model, "stock")
    assert down_skip._DIRTY                             # flagged, never read
    for h in hooks:
        h.remove()
    _step(model, "stock")                                # no zero weight now: nothing raises, nothing turns off
    assert down_skip.STATS["zero_weights"] == 0 and down_skip.STATS["disabled"] is None


@pytest.mark.parametrize("reader", ["norm", "none"])
def test_a_probe_holds_nothing_after_its_backward(ckpt, monkeypatch, reader):
    """Every tensor the probe's hook packed is freed once the backward is over, a failed probe's included (its finding
    is raised at the end of the backward, after the graph has run, never from inside the recompute)."""
    import gc
    import weakref
    model = _load(ckpt)
    if reader == "norm":
        lay = model.model.layers[2]
        lay.mlp = _NormAfter(lay.mlp, 128)
    _step(model, "stock")
    refs = []
    real = torch.autograd.graph.saved_tensors_hooks

    class Recorded(real):
        def __init__(self, pack, unpack):
            def recorded(t):
                refs.append(weakref.ref(t))
                return pack(t)
            super().__init__(recorded, unpack)

    monkeypatch.setattr(torch.autograd.graph, "saved_tensors_hooks", Recorded)
    _flag(monkeypatch, True, keep_probes=False)
    model.zero_grad(set_to_none=True)
    if reader == "norm":
        with pytest.raises(down_skip.DownSkipProbeError):
            _run(model, "stock")
    else:
        _run(model, "stock")
    monkeypatch.setattr(torch.autograd.graph, "saved_tensors_hooks", real)
    gc.collect()
    alive = [r() for r in refs if r() is not None and not isinstance(r(), torch.nn.Parameter)]
    assert refs and not alive, (len(refs), len(alive))


def test_a_nested_checkpoint_reads_its_own_and_the_outer_reads_the_outers(ckpt, monkeypatch):
    """One e4b checkpoint inside another: the inner recompute runs in the outer checkpoint's own (nested) backward, a graph
    task of its own. A zero routing weight in the outer call is still read, at the end of the outer backward, and both
    modules are proven by a clean step."""
    model = _load(ckpt, offload=False)
    m0, m1 = model.model.layers[0].mlp.experts, model.model.layers[1].mlp.experts
    hs, idx, wts, up = _module_case()

    def go(w_outer):
        def outer(a, w0, w1):
            y = m0(a, idx, w0)
            z = ckpt_offload.reentrant_checkpoint(lambda b, v: m1(b, idx, v), a, w1)
            return y + z
        h = hs.clone().requires_grad_(True)
        w0 = w_outer.clone().requires_grad_(True)
        w1 = wts.clone().requires_grad_(True)
        ckpt_offload.reentrant_checkpoint(outer, h, w0, w1).backward(up)
        return w0.grad

    _flag(monkeypatch, True, keep_probes=False)
    assert torch.isfinite(go(wts)).all()
    assert down_skip._ELIGIBLE.get(m0) is True and down_skip._ELIGIBLE.get(m1) is True
    assert down_skip.STATS["skipped"] == 2 and down_skip.STATS["checks"] == 2         # one read per backward, nested too
    wz = wts.clone()
    wz[0, 0] = 0.0
    with pytest.raises(down_skip.DownSkipZeroWeightError):
        go(wz)


class _SharedAfter(torch.nn.Module):
    """A dense shared expert run after the routed block, with dropout on its input: CUDA's dropout saves a bool mask."""

    def __init__(self, block, width):
        super().__init__()
        self.block = block
        self.lin = torch.nn.Linear(width, width)

    def forward(self, x):
        y = self.block(x)
        return y + torch.nn.functional.linear(torch.native_dropout(x, 0.1, True)[0], self.lin.weight.to(x.dtype))


def test_a_mask_saved_after_the_block_refuses_the_layer_even_when_it_reads_no_moe_output(ckpt, monkeypatch):
    """Documented conservatism: the probe cannot tell a mask's source, so a dropout mask after the block (here on a shared
    expert's input) refuses the layer. One discarded step; the layer then recomputes in full."""
    model = _load(ckpt, offload=False)
    lay = model.model.layers[1]
    lay.mlp = _SharedAfter(lay.mlp, 128)
    _step(model, "stock")
    _flag(monkeypatch, True, keep_probes=False)
    model.zero_grad(set_to_none=True)
    with pytest.raises(down_skip.DownSkipProbeError, match="torch.bool"):
        _run(model, "stock")
    assert down_skip._ELIGIBLE.get(lay.mlp.block.experts) is False


def test_a_clean_probe_marks_every_module_eligible_once(ckpt, monkeypatch):
    model = _load(ckpt)
    _step(model, "stock")
    _flag(monkeypatch, True, keep_probes=False)
    _step(model, "stock")
    mods = [lay.mlp.experts for lay in model.model.layers]
    assert all(down_skip._ELIGIBLE.get(m) is True for m in mods) and down_skip.STATS["probes"] == N_LAYERS   # stock: one each


# --------------------------------------------------------------------------- #
# a zero routing weight
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("loop", ("stock", "layer_major"))
def test_a_zero_routing_weight_raises_and_turns_the_skip_off(ckpt, monkeypatch, loop):
    model = _load(ckpt)

    def zero_one(mod, args, out):
        logits, scores, idx = out
        scores = scores.clone()
        scores[0, -1] = 0.0
        return logits, scores, idx

    hooks = [model.model.layers[1].mlp.gate.register_forward_hook(zero_one)]
    _step(model, loop)
    _flag(monkeypatch, False)
    off = _step(model, loop)
    _flag(monkeypatch, True)
    model.zero_grad(set_to_none=True)
    with pytest.raises(down_skip.DownSkipZeroWeightError, match="Discard them"):
        _run(model, loop)
    assert down_skip.STATS["zero_weights"] == 1 and down_skip.STATS["disabled"] and not down_skip.requested()
    before = (down_skip.STATS["skipped"], down_skip.STATS["forwards"])
    retry = _step(model, loop)                           # off for the process: the full path, the flag-off bytes
    assert (down_skip.STATS["skipped"], down_skip.STATS["forwards"]) == before
    _same_bytes(retry, off)
    for h in hooks:
        h.remove()


# --------------------------------------------------------------------------- #
# flag off, refusals
# --------------------------------------------------------------------------- #

def test_flag_off_hands_the_checkpoint_the_function_itself(monkeypatch):
    seen = []
    import torch.utils.checkpoint as tuc

    monkeypatch.setattr(tuc, "checkpoint", lambda fn, *a, **kw: seen.append(fn))

    def f(x):
        return x

    for value in (None, "0", "true", "on", " 2"):
        if value is None:
            monkeypatch.delenv("E4B_DOWN_SKIP", raising=False)
        else:
            monkeypatch.setenv("E4B_DOWN_SKIP", value)
        seen.clear()
        ckpt_offload.reentrant_checkpoint(f, 1)
        ckpt_offload.offloaded_checkpoint(f, 1)
        assert seen == [f, f], value                           # only "1" turns it on
    monkeypatch.setenv("E4B_DOWN_SKIP", "1")
    seen.clear()
    ckpt_offload.reentrant_checkpoint(f, 1)
    assert seen and seen[0] is not f


@pytest.mark.parametrize("loop", ("stock", "layer_major"))
def test_flag_off_steps_are_the_bytes_of_a_build_without_the_change(ckpt, monkeypatch, loop):
    """With the flag off the two hooks in the fused forward are no-ops: the step equals one where they are removed."""
    model = _load(ckpt)
    _step(model, loop)
    _flag(monkeypatch, False)
    off = _step(model, loop)
    monkeypatch.setattr(down_skip, "recompute_record", lambda mod: None)
    monkeypatch.setattr(down_skip, "note_forward", lambda mod, down: None)
    plain = _step(model, loop)
    _same_bytes(off, plain)


def test_hugging_face_checkpoint_never_skips(ckpt, monkeypatch):
    monkeypatch.setenv("E4B_CKPT_OFFLOAD", "0")
    model = _load(ckpt)
    _step(model, "stock")
    _flag(monkeypatch, False)
    off = _step(model, "stock")
    _flag(monkeypatch, True)
    on = _step(model, "stock")
    assert down_skip.STATS["skipped"] == down_skip.STATS["forwards"] == 0
    _same_bytes(on, off)


@pytest.mark.parametrize("break_it", ["ctx_read", "composition", "route", "ids"])
def test_a_grouped_kernel_package_it_does_not_reproduce_is_refused(ckpt, monkeypatch, break_it):
    model = _load(ckpt)
    _step(model, "stock")
    _flag(monkeypatch, False)
    off = _step(model, "stock")
    q = sys.modules["nf4_qlora"]
    if break_it == "ctx_read":
        class Other(FusedGroupedNf4):
            @staticmethod
            def backward(ctx, grad_out):
                assert getattr(ctx, "extra_field", None) is None
                return FusedGroupedNf4.backward(ctx, grad_out)
        monkeypatch.setattr(q, "FusedGroupedNf4", Other)
    elif break_it == "composition":
        def fused_grouped_lora(a_cat, packed, absmax, sizes, expert_ids, lora_A=None, lora_B=None, weights_fn=None,
                               scaling=1.0, dgrad_kernel=True):
            out = gemm_4bit_grouped_train(a_cat, packed, absmax, sizes, expert_ids, weights_fn=weights_fn)
            return out + lora_delta_grouped(a_cat, lora_A, lora_B, sizes, expert_ids, scaling).to(out.dtype)
        monkeypatch.setattr(q, "fused_grouped_lora", fused_grouped_lora)
    elif break_it == "ids":                             # 0.53.0's call, but not the line that says whose ids it takes
        def fused_grouped_lora(a_cat, packed, absmax, sizes, expert_ids, lora_A=None, lora_B=None, weights_fn=None,
                               scaling=1.0, dgrad_kernel=True, *, frozen_expert_ids=None):
            physical = list(expert_ids)
            out = gemm_4bit_grouped_train(a_cat, packed, absmax, sizes, physical,
                                          weights_fn=weights_fn, dgrad_kernel=dgrad_kernel)
            delta = lora_delta_grouped(a_cat, lora_A, lora_B, sizes, expert_ids, scaling)
            return out + delta.to(out.dtype)
        monkeypatch.setattr(q, "fused_grouped_lora", fused_grouped_lora)
    else:
        class Other(FusedGroupedNf4):
            @staticmethod
            def forward(ctx, a_cat, packed, absmax, sizes, expert_ids, weights_fn=None, dgrad_kernel=True):
                from nf4_route import train_gemm_route
                ctx.route = train_gemm_route(None, len(sizes))
                return FusedGroupedNf4.forward(ctx, a_cat, packed, absmax, sizes, expert_ids, weights_fn, dgrad_kernel)
        monkeypatch.setattr(q, "FusedGroupedNf4", Other)
    down_skip._CONTRACT.clear()
    why = down_skip.gnf4_contract()
    assert why is not None
    _flag(monkeypatch, True)
    if break_it == "composition":
        off = _step(model, "stock")                      # this package's own full path is the reference
        _flag(monkeypatch, True)
    on = _step(model, "stock")
    assert down_skip.STATS["skipped"] == 0 and down_skip.STATS["refused"] == {why: N_LAYERS * M}
    _same_bytes(on, off)
    down_skip._CONTRACT.clear()


@KERNELS
def test_the_stand_ins_meet_the_contract(monkeypatch, fused):
    _use(monkeypatch, fused)
    assert down_skip.gnf4_contract() is None


def test_ids_of_its_own_by_default_are_refused(monkeypatch):
    def other(*a, **k):
        raise AssertionError("only its source and its signature are read")
    _use(monkeypatch, fused_grouped_lora_0_53)
    monkeypatch.setattr(down_skip, "_src", lambda fn, _src=down_skip._src: _src(fused_grouped_lora_0_53 if fn is other else fn))
    other.__signature__ = inspect.signature(fused_grouped_lora_0_53)
    monkeypatch.setattr(sys.modules["nf4_qlora"], "fused_grouped_lora", other)
    assert down_skip.gnf4_contract() is None
    own = other.__signature__.parameters["frozen_expert_ids"].replace(default=(0,))
    other.__signature__ = other.__signature__.replace(parameters=[own if n == own.name else p for n, p in other.__signature__.parameters.items()])
    down_skip._CONTRACT.clear()
    assert "unasked" in down_skip.gnf4_contract()


def test_the_installed_grouped_kernels_meet_the_contract(monkeypatch):
    """Its source is read and nothing runs, so this needs no card: a release that composes the call another way is found here."""
    real = _real_gnf4()
    if real is None:
        pytest.skip("grouped-nf4-gemm (nf4_qlora, nf4_route) is not installed")
    monkeypatch.setitem(sys.modules, "nf4_qlora", real[0])
    down_skip._CONTRACT.clear()
    assert down_skip.gnf4_contract() is None


@pytest.mark.parametrize("loop", LOOPS)
def test_a_step_on_the_kernels_since_0_53_skips_and_is_the_same_bytes_as_before(ckpt, monkeypatch, loop):
    model = _load(ckpt)
    _step(model, loop)                                  # layer-major's first step runs its drift guard
    got = {}
    for fused in (fused_grouped_lora, fused_grouped_lora_0_53):
        _use(monkeypatch, fused)
        for on in (False, True):
            _flag(monkeypatch, on)
            got[fused.__name__, on] = _step(model, loop)
        assert down_skip.STATS["skipped"] == down_skip.STATS["forwards"] > 0 and down_skip.STATS["full"] == 0
        _identity_that_holds(got[fused.__name__, True], got[fused.__name__, False])
    for on in (False, True):
        _same_bytes(got["fused_grouped_lora", on], got["fused_grouped_lora_0_53", on])


# --------------------------------------------------------------------------- #
# residency
# --------------------------------------------------------------------------- #

@pytest.fixture
def copies(monkeypatch):
    log = []
    real = _ExpertOffload._copy_home_to_device

    def counted(self, policy="sync"):
        log.append(self)
        return real(self, policy)

    monkeypatch.setattr(_ExpertOffload, "_copy_home_to_device", counted)
    return log


@pytest.mark.parametrize("loop", ("stock", "layer_major"))
def test_offload_stagings_and_the_stage_guard_are_unchanged(ckpt, monkeypatch, copies, loop):
    model = _load(ckpt)
    asked = {}
    for i, lay in enumerate(model.model.layers):
        lay.mlp.experts.base._e4b_stage_guard = (lambda i: lambda ids: asked.setdefault(i, []).append(
            (torch.is_grad_enabled(), list(ids))))(i)
    _step(model, loop)

    def run(flag):
        _flag(monkeypatch, flag == "1")
        for h in offload_handles(model):
            h.evict()
        copies.clear()
        asked.clear()
        for k in KERNEL:
            KERNEL[k] = 0
        _step(model, loop)
        return len(copies), {i: list(v) for i, v in asked.items()}, dict(KERNEL)

    n_off, asked_off, k_off = run("0")
    n_on, asked_on, k_on = run("1")
    n = N_LAYERS
    assert n_off == n_on == (M * (2 * n - 1) + 1 if loop == "stock" else 2 * n)
    assert asked_on == asked_off and all(not c[0] for v in asked_on.values() for c in v)   # asked in the backward only
    assert k_on["weights_fn_reads"] == k_off["weights_fn_reads"] == 2 * N_LAYERS * M    # gate_up and down, every pass
    assert k_on["dgrads"] == k_off["dgrads"]
    assert k_on["routes"] == k_off["routes"]             # the skipped GEMM's route is still chosen, for its dgrad


# --------------------------------------------------------------------------- #
# mutants go red
# --------------------------------------------------------------------------- #

def test_mutant_a_skip_in_the_first_forward_moves_the_loss(ckpt, monkeypatch):
    model = _load(ckpt)
    _step(model, "stock")
    _flag(monkeypatch, False)
    off = _step(model, "stock")

    def anywhere(mod):                                   # a skip wherever a scope is open, the first call included
        scope = down_skip._top()
        if scope is None:
            return None
        return types.SimpleNamespace(scope=scope, dtype=torch.bfloat16, probe=False)

    monkeypatch.setattr(down_skip, "recompute_record", anywhere)
    _flag(monkeypatch, True)
    model.zero_grad(set_to_none=True)
    losses = _run(model, "stock")
    assert not all(torch.equal(a, b) for a, b in zip(losses, off[0]))


def test_mutant_a_dropped_routing_weight_gradient_leaves_the_bar(ckpt, monkeypatch):
    model = _load(ckpt, offload=False)
    mod = model.model.layers[0].mlp.experts
    hs, idx, wts, up = _module_case()
    real = down_skip._DownSkipCombine.backward

    def dropped(ctx, g):
        out = list(real(ctx, g))
        out[2] = torch.zeros_like(out[2])
        return tuple(out)

    monkeypatch.setattr(down_skip._DownSkipCombine, "backward", staticmethod(dropped))
    _flag(monkeypatch, True, keep_probes=False)
    _, _, gw = _module_grads(mod, hs, idx, wts, up)
    oracle, scale = _oracle_gw(mod, hs, idx, up)
    assert ((gw.double() - oracle).abs() / scale).max().item() > GW_BAR


def test_mutant_the_frozen_half_of_gw_dropped_leaves_the_bar(ckpt, monkeypatch):
    """gw without the dgrad term (only g . delta): the identity's frozen half is what carries it."""
    model = _load(ckpt, offload=False)
    mod = model.model.layers[0].mlp.experts
    hs, idx, wts, up = _module_case()
    monkeypatch.setattr(down_skip, "frozen_dgrad", lambda info, gdown: torch.zeros(
        gdown.shape[0], info["wshape"][2] * 2, dtype=gdown.dtype))
    _flag(monkeypatch, True, keep_probes=False)
    _, _, gw = _module_grads(mod, hs, idx, wts, up)
    oracle, scale = _oracle_gw(mod, hs, idx, up)
    assert ((gw.double() - oracle).abs() / scale).max().item() > GW_BAR


def test_mutant_a_skip_of_the_whole_moe_call_fails_the_identity(ckpt, monkeypatch):
    """Returning the placeholder before gate/up (the whole call skipped) loses the expert adapters' gradients."""
    model = _load(ckpt)
    _step(model, "stock")
    _flag(monkeypatch, False)
    off = _step(model, "stock")
    real_forward = fast.fused_experts_train_forward

    def whole(lora_mod, hs, tki, tkw):
        scope = down_skip._top()
        if scope is not None and scope.calls == 2:
            down_skip.recompute_record(lora_mod)
            return torch.full((hs.shape[0], hs.shape[1]), float("nan"), dtype=hs.dtype) + 0 * hs + 0 * tkw.sum()
        return real_forward(lora_mod, hs, tki, tkw)

    monkeypatch.setattr(fast, "fused_experts_train_forward", whole)
    _flag(monkeypatch, True, keep_probes=False)
    model.zero_grad(set_to_none=True)
    losses = _run(model, "stock")
    mutant = (losses, {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None})
    with pytest.raises(AssertionError):
        _identity_that_holds(mutant, off)


def test_mutant_a_delta_without_its_gradient_moves_the_adapters(ckpt, monkeypatch):
    model = _load(ckpt, offload=False)
    mod = model.model.layers[0].mlp.experts
    hs, idx, wts, up = _module_case()
    _flag(monkeypatch, False)
    _, g_off, _ = _module_grads(mod, hs, idx, wts, up)
    real = down_skip._DownSkipCombine.backward

    def no_delta(ctx, g):
        out = list(real(ctx, g))
        out[1] = torch.zeros_like(out[1])
        return tuple(out)

    monkeypatch.setattr(down_skip._DownSkipCombine, "backward", staticmethod(no_delta))
    _flag(monkeypatch, True, keep_probes=False)
    _, g_on, _ = _module_grads(mod, hs, idx, wts, up)
    assert not torch.equal(g_on["down_lora_B"], g_off["down_lora_B"])


# --------------------------------------------------------------------------- #
# the real kernels (CUDA, grouped-nf4-gemm installed)
# --------------------------------------------------------------------------- #

def _real_gnf4():
    import importlib
    saved = {n: sys.modules.pop(n) for n in ("nf4_qlora", "nf4_route") if n in sys.modules}
    try:
        q = importlib.import_module("nf4_qlora")
        r = importlib.import_module("nf4_route")
        return q, r
    except ImportError:
        return None
    finally:
        for n, m in saved.items():
            sys.modules.setdefault(n, m)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the real grouped kernels need CUDA")
@pytest.mark.parametrize("route", ["auto", "fused", "dense", "decoded"])
def test_the_real_kernels_one_module(ckpt, monkeypatch, route):
    """grouped-nf4-gemm's own kernels on the card, on each training route it offers off compute capability 9.0: the
    input's and all four adapters' gradients the same bytes on and off, and the routing weights' gradient inside the bar
    against float64 on both."""
    real = _real_gnf4()
    if real is None:
        pytest.skip("grouped-nf4-gemm (nf4_qlora, nf4_route) is not installed")
    monkeypatch.setenv("GNF4_TRAIN_GEMM", route)
    monkeypatch.setitem(sys.modules, "nf4_qlora", real[0])
    monkeypatch.setitem(sys.modules, "nf4_route", real[1])
    down_skip._CONTRACT.clear()
    assert down_skip.gnf4_contract() is None
    from quant_guard import load_or_skip
    torch.manual_seed(0)
    model, _ = load_or_skip(ckpt, "cuda", torch.bfloat16, r=4, alpha=8, offload=False, pin=False, quant_type="nf4")
    for n, p in model.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.02)
    model.train()
    assert fast.enable_fast_train(model, dgrad=True, absmax_dq=False) == N_LAYERS
    mod = model.model.layers[0].mlp.experts
    hs, idx, wts, up = (t.cuda() for t in _module_case(tokens=64))
    hs, up = hs.bfloat16(), up.bfloat16()
    _flag(monkeypatch, False)
    out_off, g_off, gw_off = _module_grads(mod, hs, idx, wts, up)
    _flag(monkeypatch, True, keep_probes=False)
    out_on, g_on, gw_on = _module_grads(mod, hs, idx, wts, up)
    assert down_skip.STATS["skipped"] == 1 and down_skip.STATS["full"] == 0
    assert torch.equal(out_on, out_off) and g_on.keys() == g_off.keys() and len(g_on) == 5
    for n in g_on:
        assert torch.equal(g_on[n], g_off[n]), n
    oracle, scale = _oracle_gw(mod.cpu(), hs.cpu(), idx.cpu(), up.cpu())
    err_on = ((gw_on.cpu().double() - oracle).abs() / scale).max().item()
    err_off = ((gw_off.cpu().double() - oracle).abs() / scale).max().item()
    assert err_off <= GW_BAR and err_on <= GW_BAR, (err_on, err_off)
    down_skip._CONTRACT.clear()
