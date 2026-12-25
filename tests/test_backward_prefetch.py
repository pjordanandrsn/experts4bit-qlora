# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Backward prefetch of offloaded experts (``E4B_BACKWARD_PREFETCH=1``, ``engines/offload.py``, ``_stage_bpf``).

A checkpointed backward stages each layer's whole expert stack before that layer's recompute. With the flag on, a
backward learns the order it stages its layers in, and while it stages layer L it starts the next layer's copy (on the
CUDA side stream; inline on a CPU, at the same point). Checked here on a CPU through the shipped path: a tiny
transformers Qwen3-MoE loaded by ``load_moe_4bit_streaming`` with its NF4 experts OFFLOADED (P140's configuration in
miniature: the offload tier is the loader's own host homes), ``enable_fast_train`` (the fused training forward and e4b's
reentrant checkpoint), under the stock accumulation loop and ``layer_major_step`` (``moe_group`` 1 and M), with route-plan
reuse (``E4B_ROUTE_PLAN_REUSE``) off and on:

- identity: every loss and every adapter gradient is the same bytes with the flag on as off;
- the schedule: after one learning backward, every layer but the backward's first arrives by prefetch and is used, and
  no copy is wasted; the total number of copies is unchanged;
- residency: at most two layers' experts are staged inside a backward, one outside it (a mutant that keeps the previous
  layer when it takes a prefetched one fails this);
- a link that does not hold costs one unused copy and nothing else; a routed handle is never prefetched;
- flag off is the old path: ``_stage_bpf`` is never called, nothing is learned, every copy is synchronous.

THE ONE STAND-IN: grouped-nf4-gemm's ``nf4_qlora.fused_grouped_lora`` needs CUDA and Triton, so a CPU module of that name
is put in ``sys.modules`` for each test (``monkeypatch.setitem``), as ``tests/test_route_plan_reuse.py`` does: per expert
group, the NF4 expert dequantized by bitsandbytes and an fp32 GEMM; its backward re-reads the weights through
``weights_fn`` and never holds them on its context. Everything else is the package's own code.
"""
import json
import os
import sys
import types
import warnings

import pytest
import torch
import transformers as tr

from experts4bit_qlora.engines import ckpt_offload, fast, offload, route_plan
from experts4bit_qlora.engines.layer_major import layer_major_step
from experts4bit_qlora.engines.offload import BPF_ENV, BPF_STATS, _ExpertOffload, offload_handles

N_LAYERS, E, TOP_K, VOCAB, M = 3, 8, 2, 97, 3
WIDTHS = (9, 14, 6)
WEIGHTS = [1.0 / M] * M


# --------------------------------------------------------------------------- #
# the stand-in kernel (test_route_plan_reuse.py's)
# --------------------------------------------------------------------------- #

def _decode(packed_e, absmax_e, n, k):
    import bitsandbytes.functional as F
    from bitsandbytes.functional import QuantState
    state = QuantState(absmax=absmax_e.reshape(-1).float(), shape=torch.Size((n, k)), blocksize=64, quant_type="nf4",
                       code=F.get_4bit_type("nf4", device=packed_e.device), dtype=torch.float32)
    return F.dequantize_4bit(packed_e.reshape(-1, 1), quant_state=state)


HOLD = {"compute_cycles": 0}         # a CUDA sleep in the stand-in's backward, set by the stream-order tests


class _StandInProj(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a_cat, packed, absmax, sizes, expert_ids, weights_fn):
        n_exp, n, half = packed.shape
        outs, row = [], 0
        for rows, e in zip(sizes, expert_ids):
            outs.append(a_cat[row:row + rows].float() @ _decode(packed[e], absmax[e], n, 2 * half).t())
            row += rows
        ctx.sizes, ctx.expert_ids, ctx.weights_fn = sizes, expert_ids, weights_fn
        ctx.held = None if weights_fn is not None else (packed, absmax)
        return torch.cat(outs).to(a_cat.dtype)

    @staticmethod
    def backward(ctx, g):
        if HOLD["compute_cycles"] and g.is_cuda:
            torch.cuda._sleep(HOLD["compute_cycles"])          # holds the compute stream back before it reads the weights
        packed, absmax = ctx.weights_fn() if ctx.weights_fn is not None else ctx.held
        assert packed.numel() > 0, "the backward read an evicted (placeholder) expert stack"
        n_exp, n, half = packed.shape
        outs, row = [], 0
        for rows, e in zip(ctx.sizes, ctx.expert_ids):
            outs.append(g[row:row + rows].float() @ _decode(packed[e], absmax[e], n, 2 * half))
            row += rows
        return torch.cat(outs).to(g.dtype), None, None, None, None, None


def stand_in_fused_grouped_lora(a_cat, packed, absmax, sizes, expert_ids, lora_A=None, lora_B=None, weights_fn=None,
                                scaling=1.0, dgrad_kernel=True):
    out = _StandInProj.apply(a_cat, packed, absmax, sizes, expert_ids, weights_fn)
    if lora_A is None or lora_B is None:
        return out
    parts, row = [], 0
    for rows, e in zip(sizes, expert_ids):
        x = a_cat[row:row + rows].to(lora_A.dtype)
        parts.append((x @ lora_A[e].t()) @ lora_B[e].t() * scaling)
        row += rows
    return out + torch.cat(parts).to(out.dtype)


def _reset_offload_state():
    _ExpertOffload._resident = None
    _ExpertOffload._staged_now = set()
    _ExpertOffload._bpf_tail = None
    _ExpertOffload._bpf_tail_task = -1
    offload.reset_backward_prefetch_stats()


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    stub = types.ModuleType("nf4_qlora")
    stub.fused_grouped_lora = stand_in_fused_grouped_lora
    monkeypatch.setitem(sys.modules, "nf4_qlora", stub)
    for var in ("E4B_FUSED_ROPE", "E4B_FUSED_RMSNORM", "E4B_TRAIN_FUSE_QKV", "E4B_CHUNKED_LM_LOSS"):
        monkeypatch.setenv(var, "0")
    for var in (BPF_ENV, "E4B_ROUTE_PLAN_REUSE", "E4B_CKPT_OFFLOAD", "E4B_MOE_KEEP_LAYERS", "E4B_GROUPING",
                "E4B_TRAIN_DET_GATHER", "E4B_TRAIN_DETERMINISTIC", "E4B_ABSMAX_DQ", "E4B_OFFLOAD_STATS"):
        monkeypatch.delenv(var, raising=False)
    # both on by default inside layer_major_step since BIX/BXS: these tests set each one themselves, from off
    monkeypatch.setenv(BPF_ENV, "0")
    monkeypatch.setenv("E4B_BACKWARD_INDEX_CACHE", "0")
    route_plan.reset_route_plan_reuse()
    _reset_offload_state()
    HOLD["compute_cycles"] = 0
    yield
    HOLD["compute_cycles"] = 0
    route_plan.reset_route_plan_reuse()
    _reset_offload_state()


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
    d = tmp_path_factory.mktemp("bpf-qwen3moe")
    _qwen3_moe_checkpoint(str(d))
    return str(d)


def _load(path, device="cpu"):
    from quant_guard import load_or_skip

    torch.manual_seed(0)
    # Pinned homes on CUDA, as P140 loads them: a copy from pageable memory blocks the host until it lands, so no copy is
    # ever in flight there.
    model, _ = load_or_skip(path, device, torch.float32, r=4, alpha=8, offload=True, pin=device == "cuda",
                            quant_type="nf4")
    for n, p in model.named_parameters():
        if "lora_B" in n:                      # B = 0 at init would leave every A gradient zero
            torch.nn.init.normal_(p, std=0.02)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    assert fast.enable_fast_train(model) == N_LAYERS
    assert all(lay._gradient_checkpointing_func is ckpt_offload.reentrant_checkpoint for lay in model.model.layers)
    assert len(offload_handles(model)) == N_LAYERS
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


def _step(model, loop, group=1):
    model.zero_grad(set_to_none=True)
    batches = _batches(next(model.parameters()).device.type)
    if loop == "stock":
        losses = _stock(model, batches, WEIGHTS)
    else:
        losses = layer_major_step(model, batches, WEIGHTS, moe_group=group)
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    assert any("lora" in n for n in grads)
    return [x.clone() for x in losses], grads


def _same_bytes(a, b):
    (la, ga), (lb, gb) = a, b
    assert len(la) == len(lb) and all(torch.equal(x, y) for x, y in zip(la, lb))
    assert ga.keys() == gb.keys()
    for n in ga:
        assert ga[n].dtype == gb[n].dtype and torch.equal(ga[n], gb[n]), n


def _assert_grads(a, b, dev):
    if dev == "cpu":
        _same_bytes(a, b)
        return
    (la, ga), (lb, gb) = a, b           # CUDA: index_add_'s atomics move last bits run to run; the bytes are P1's business
    assert all(torch.equal(x, y) for x, y in zip(la, lb)) and ga.keys() == gb.keys()
    for n in ga:
        torch.testing.assert_close(ga[n], gb[n], rtol=1e-4, atol=1e-6, msg=n)


@pytest.fixture
def copies(monkeypatch):
    """Every copy onto the device: (handle, policy, inside a backward)."""
    log = []
    real = _ExpertOffload._copy_home_to_device

    real_bpf = _ExpertOffload._bpf_copy

    def counted(self, policy="sync"):
        log.append((self, policy, offload._in_backward()))
        return real(self, policy)

    def counted_bpf(self, stream):
        log.append((self, "prefetch", offload._in_backward()))
        return real_bpf(self, stream)

    monkeypatch.setattr(_ExpertOffload, "_copy_home_to_device", counted)
    monkeypatch.setattr(_ExpertOffload, "_bpf_copy", counted_bpf)
    return log


@pytest.fixture
def residency(monkeypatch):
    """After every stage(): how many offloaded layers hold device copies of their experts (staged, or a prefetch issued
    and not yet used), and whether the stage ran inside a backward."""
    log = []
    real = _ExpertOffload.stage
    handles = []

    def stage(self):
        real(self)
        log.append((sum(h.staged or h._bpf_pending for h in handles), offload._in_backward()))

    monkeypatch.setattr(_ExpertOffload, "stage", stage)
    return log, handles


CASES = [("stock", 1), ("layer_major", 1), ("layer_major", M)]
CASE_IDS = ["stock", "layer_major", f"layer_major-g{M}"]
CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA: the copies run "
                                                                                           "on the side stream there"))
DEVICES = ("cpu", CUDA)


def _backwards(loop):
    return M if loop == "stock" else 1


def _total_copies(loop):
    n = N_LAYERS                       # steady state: the previous backward left layer 0 resident
    return M * (2 * n - 1) if loop == "stock" else 2 * n - 1


# --------------------------------------------------------------------------- #
# identity and the schedule
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("rpr", ["0", "1"], ids=["rpr-off", "rpr-on"])
@pytest.mark.parametrize("loop,group", CASES, ids=CASE_IDS)
def test_prefetch_moves_every_backward_copy_but_the_first_and_changes_no_byte(ckpt, monkeypatch, copies, loop, group,
                                                                              rpr, dev):
    monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", rpr)
    model = _load(ckpt, device=dev)
    _step(model, loop, group)                            # layer-major's first step runs its guards; untested here
    monkeypatch.setenv(BPF_ENV, "1")
    _step(model, loop, group)                            # the learning backward(s)
    hs = offload_handles(model)
    assert [h._bpf_next for h in hs] == [None] + hs[:-1]          # a backward stages layer i-1 after layer i

    monkeypatch.setenv(BPF_ENV, "0")
    copies.clear()
    offload.reset_backward_prefetch_stats()
    off = _step(model, loop, group)
    assert len(copies) == _total_copies(loop) and {p for _, p, _ in copies} == {"sync"}
    assert all(v == 0 for v in BPF_STATS.values())

    monkeypatch.setenv(BPF_ENV, "1")
    copies.clear()
    on = _step(model, loop, group)
    nb = _backwards(loop)
    pre = [(h, bwd) for h, p, bwd in copies if p == "prefetch"]
    assert len(copies) == _total_copies(loop)                     # the same copies, some of them earlier
    assert len(pre) == nb * (N_LAYERS - 1) and all(bwd for _, bwd in pre)
    assert [h for h, _ in pre] == (hs[:-1][::-1]) * nb            # layer n-2 down to 0, in each backward
    s = BPF_STATS
    assert (s["issued"], s["consumed"], s["unused"], s["linked"]) == (nb * (N_LAYERS - 1), nb * (N_LAYERS - 1), 0, 0)
    assert s["ready"] + s["in_flight"] == s["consumed"]
    assert s["backward_sync"] == nb                               # the first layer of each backward, copied in place
    if dev == "cpu":
        assert s["ready"] == s["consumed"]                        # an inline copy is done before its layer is staged
    _assert_grads(on, off, dev)
    assert _ExpertOffload._resident is hs[0] and not any(h._bpf_pending for h in hs)


@pytest.mark.parametrize("loop,group", CASES, ids=CASE_IDS)
def test_the_first_backward_only_learns(ckpt, monkeypatch, copies, loop, group):
    model = _load(ckpt)
    _step(model, loop, group)
    hs = offload_handles(model)
    assert all(h._bpf_next is None for h in hs)                   # the flag-off step learned nothing
    monkeypatch.setenv(BPF_ENV, "1")
    model.zero_grad(set_to_none=True)
    batches = _batches()
    if loop == "stock":                  # one micro-batch: its backward is the process's first with the flag on
        _stock(model, batches[:1], WEIGHTS[:1])
    else:
        layer_major_step(model, batches, WEIGHTS, moe_group=group)
    s = BPF_STATS
    assert (s["linked"], s["issued"], s["backward_sync"]) == (N_LAYERS - 1, 0, N_LAYERS)
    assert [h._bpf_next for h in hs] == [None] + hs[:-1]


@pytest.mark.parametrize("loop,group", CASES, ids=CASE_IDS)
def test_two_layers_at_most_inside_a_backward_and_one_outside(ckpt, monkeypatch, residency, loop, group):
    log, handles = residency
    model = _load(ckpt)
    handles.extend(offload_handles(model))
    monkeypatch.setenv(BPF_ENV, "1")
    _step(model, loop, group)
    _step(model, loop, group)
    log.clear()
    _step(model, loop, group)
    inside = [n for n, bwd in log if bwd]
    outside = [n for n, bwd in log if not bwd]
    assert inside and outside and max(inside) == 2 and max(outside) == 1
    assert BPF_STATS["issued"] > 0


def test_a_mutant_that_keeps_the_previous_layer_breaks_the_bound(ckpt, monkeypatch, residency):
    """Taking a prefetched layer without evicting the resident one (the mutant) leaves three layers staged: the bound
    above is what catches it."""
    log, handles = residency
    model = _load(ckpt)
    handles.extend(offload_handles(model))
    monkeypatch.setenv(BPF_ENV, "1")
    _step(model, "layer_major")
    _step(model, "layer_major")
    real_evict = _ExpertOffload.evict

    def lazy_evict(self):
        if offload._in_backward() and _ExpertOffload._resident is self and not self._bpf_pending:
            return                                               # the resident survives the consume
        real_evict(self)

    monkeypatch.setattr(_ExpertOffload, "evict", lazy_evict)
    log.clear()
    _step(model, "layer_major")
    assert max(n for n, bwd in log if bwd) == 3


# --------------------------------------------------------------------------- #
# links that do not hold, handles it must not prefetch
# --------------------------------------------------------------------------- #

SIDE_SLEEP = 100_000_000             # about 50 ms of GPU clock on the side stream, before a prefetch's copy


def _slow_side(monkeypatch):
    """Every prefetch's side stream first sleeps, so its copy is still running when the host stages the layer."""
    real = _ExpertOffload._bpf_copy

    def slow(self, stream):
        if stream is not None:
            with torch.cuda.stream(stream):
                torch.cuda._sleep(SIDE_SLEEP)
        return real(self, stream)

    monkeypatch.setattr(_ExpertOffload, "_bpf_copy", slow)


def _gated_side(monkeypatch):
    """Each prefetch's copy is held back until the host stages its layer, by construction rather than by timing. At issue
    the destinations are allocated (on the compute stream, as ``_bpf_copy`` allocates them) and nothing is copied. When
    the host stages the layer, just before the compute stream's wait: the side stream waits for the compute stream's work
    so far, sleeps about 50 ms, then copies, and the copy's event replaces the handle's. So the compute stream reaches
    the layer before the copy has started, on every host, and only its wait on that event keeps the layer's kernels off
    the destinations. Returns the count of gated copies."""
    gated = {"copies": 0}
    pending = {}
    real_copy, real_consume = _ExpertOffload._bpf_copy, _ExpertOffload._consume_ready_event

    def deferred(self, stream):
        if stream is None:
            return real_copy(self, stream)
        src = dict(self._arena_cpu) if self._arena_layout is not None else {
            n: self.home[n] for n in self._param_names + self._buffer_names}
        dst = {k: torch.empty_like(h, device=self.device) for k, h in src.items()}
        pending[id(self)] = (stream, src, dst)
        return dst

    def consume(self):
        job = pending.pop(id(self), None)
        if job is not None:
            stream, src, dst = job
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                torch.cuda._sleep(SIDE_SLEEP)
                for k, h in src.items():
                    dst[k].copy_(h, non_blocking=True)
            ev = torch.cuda.Event(enable_timing=True)
            ev.record(stream)
            self.ready_event = ev
            gated["copies"] += 1
        return real_consume(self)

    monkeypatch.setattr(_ExpertOffload, "_bpf_copy", deferred)
    monkeypatch.setattr(_ExpertOffload, "_consume_ready_event", consume)
    return gated


def _poisoned_destinations(monkeypatch):
    """Every new CUDA tensor from ``torch.empty_like`` is filled with 0xFF bytes on the current stream, so a read of a
    prefetch destination before its copy lands reads NaN-like garbage, never stale bytes that happen to be right."""
    real = torch.empty_like

    def poisoned(t, *a, **kw):
        out = real(t, *a, **kw)
        if out.is_cuda and out.numel():
            out.view(-1).view(torch.uint8).fill_(0xFF)
        return out

    monkeypatch.setattr(torch, "empty_like", poisoned)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("loop,group", CASES, ids=CASE_IDS)
def test_a_link_that_does_not_hold_costs_one_unused_copy(ckpt, monkeypatch, copies, loop, group, dev):
    """On CUDA the unused copy is evicted while it is still in flight (its side stream sleeps first): the block must be
    marked for the side stream (``evict``), or the right layer's synchronous copy, reallocated into it on the compute
    stream, is overwritten by the late wrong one."""
    model = _load(ckpt, device=dev)
    hs = offload_handles(model)
    monkeypatch.setenv(BPF_ENV, "1")
    _step(model, loop, group)
    off = None
    monkeypatch.setenv(BPF_ENV, "0")
    off = _step(model, loop, group)
    monkeypatch.setenv(BPF_ENV, "1")
    hs[2]._bpf_next = hs[0]                                       # skips layer 1: wrong for every backward
    if dev == "cuda":
        _slow_side(monkeypatch)
    offload.reset_backward_prefetch_stats()
    copies.clear()
    on = _step(model, loop, group)
    s = BPF_STATS
    assert s["unused"] == 1 and s["linked"] == 1                  # the first backward relearns 2 -> 1
    assert hs[2]._bpf_next is hs[1]
    assert len(copies) == _total_copies(loop) + 1                 # the one wasted copy
    _assert_grads(on, off, dev)


def test_a_routed_handle_is_never_prefetched(ckpt, monkeypatch, copies):
    """The stock loop: ``hold_forward_residency`` (layer-major) refuses a routed handle outright."""
    model = _load(ckpt)
    hs = offload_handles(model)
    monkeypatch.setenv(BPF_ENV, "1")
    _step(model, "stock")
    hs[1]._routed_only = True            # in training the pre-hook still stages it whole; only the prefetch must skip it
    monkeypatch.setenv(BPF_ENV, "0")
    off = _step(model, "stock")
    monkeypatch.setenv(BPF_ENV, "1")
    offload.reset_backward_prefetch_stats()
    copies.clear()
    on = _step(model, "stock")
    assert [h for h, p, _ in copies if p == "prefetch"] == [hs[0]] * M
    assert BPF_STATS["issued"] == M and BPF_STATS["backward_sync"] == 2 * M
    _same_bytes(on, off)


def test_a_flag_turned_off_mid_run_leaves_nothing_in_flight(ckpt, monkeypatch):
    model = _load(ckpt)
    hs = offload_handles(model)
    monkeypatch.setenv(BPF_ENV, "1")
    _step(model, "layer_major")
    _step(model, "layer_major")
    monkeypatch.setenv(BPF_ENV, "0")
    off = _step(model, "layer_major")
    assert not any(h._bpf_pending for h in hs) and sum(h.staged for h in hs) == 1
    monkeypatch.setenv(BPF_ENV, "1")
    _same_bytes(_step(model, "layer_major"), off)


@pytest.mark.parametrize("group", [1, 2])
@pytest.mark.parametrize("where", ["_bpf_copy_stream", "_bpf_copy", "Event"])
@pytest.mark.parametrize("nth", [1, 2])
def test_a_step_that_dies_in_its_backward_leaves_nothing_once_released(ckpt, monkeypatch, where, nth, group):
    """The driver's error where a prefetch is issued: after zero_grad and the release no gradient, staged layer or copy is left, and the
    same step gives a fresh model's bytes. ``Event`` fails after the copy was made and before it is marked pending."""
    monkeypatch.setenv(BPF_ENV, "1")
    clean = _load(ckpt)
    _step(clean, "layer_major", group)
    want = _step(clean, "layer_major", group)
    _reset_offload_state()
    model = _load(ckpt)
    hs = offload_handles(model)
    _step(model, "layer_major", group)                               # learns the order, so the next backward prefetches

    class Died(RuntimeError):
        pass

    calls = []

    def dies(real):
        def call(*a, **k):
            calls.append(1)
            if len(calls) == nth:
                raise Died("CUDA error: out of memory")
            return real(*a, **k)
        return call

    with monkeypatch.context() as m:
        if where == "Event":
            m.setattr(offload, "_bpf_copy_stream", lambda device: object())
            m.setattr(_ExpertOffload, "_bpf_copy", lambda self, stream, real=_ExpertOffload._bpf_copy: real(self, None))
            m.setattr(offload.torch.cuda, "Event", dies(lambda *a, **k: types.SimpleNamespace(
                record=lambda s: None, query=lambda: True)))
            m.setattr(_ExpertOffload, "_consume_ready_event", lambda self: None)
        elif where == "_bpf_copy":
            m.setattr(_ExpertOffload, where, dies(_ExpertOffload._bpf_copy))
        else:
            m.setattr(offload, where, dies(offload._bpf_copy_stream))
        with pytest.raises(Died):
            _step(model, "layer_major", group)
        assert sum(h.staged for h in hs) >= 1                         # what the failed step left behind
        assert (where == "Event") == any(h._bpf_dst is not None and not h._bpf_pending for h in hs)
        model.zero_grad(set_to_none=True)
        assert offload.release_staged_experts(model) >= 1
    assert not any(h.staged or h._bpf_pending or h._held or h._bpf_dst is not None or h.ready_event is not None for h in hs)
    assert _ExpertOffload._resident is None and not _ExpertOffload._staged_now
    assert all(getattr(h.base, n).numel() == 0 for h in hs for n in h._param_names + h._buffer_names)
    assert all(p.grad is None for p in model.parameters())
    assert offload.release_staged_experts(model) == 0
    _same_bytes(_step(model, "layer_major", group), want)


# --------------------------------------------------------------------------- #
# flag off is the old path
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("value", [None, "0", "", "true", "yes", " 2"])
def test_only_one_turns_it_on(monkeypatch, value):
    """Outside a layer-major step: set on (1 / true / on / yes) is on; off, unset, empty or unrecognised is off (the
    default is on only inside an offloaded layer_major_step; tests/test_backward_defaults.py covers the classes)."""
    monkeypatch.setattr(offload, "_FLAG_WARNED", set())
    if value is None:
        monkeypatch.delenv(BPF_ENV, raising=False)
    else:
        monkeypatch.setenv(BPF_ENV, value)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # " 2" warns: an unrecognised value
        assert offload.backward_prefetch_requested() is (value in ("true", "yes"))
    monkeypatch.setenv(BPF_ENV, " 1 ")
    assert offload.backward_prefetch_requested()



@pytest.mark.parametrize("loop,group", CASES, ids=CASE_IDS)
def test_flag_off_never_reaches_the_new_path(ckpt, monkeypatch, copies, loop, group):
    def refuse(self):
        raise AssertionError("_stage_bpf ran with the flag off")

    monkeypatch.setattr(_ExpertOffload, "_stage_bpf", refuse)
    model = _load(ckpt)
    for _ in range(3):
        _step(model, loop, group)
    hs = offload_handles(model)
    assert all(h._bpf_next is None and not h._bpf_pending for h in hs)
    assert {p for _, p, _ in copies} == {"sync"} and all(v == 0 for v in BPF_STATS.values())
    assert _ExpertOffload._bpf_tail is None


@pytest.mark.parametrize("dev", DEVICES)
def test_arena_homes_prefetch_the_same_bytes(ckpt, monkeypatch, copies, dev):
    """``E4B_OFFLOAD_ARENA=1`` (a layer's homes packed per dtype): the prefetch copies the arenas and re-views the
    parameters into them, as a synchronous stage does."""
    monkeypatch.setenv("E4B_OFFLOAD_ARENA", "1")
    model = _load(ckpt, device=dev)
    hs = offload_handles(model)
    assert all(h._arena_layout is not None for h in hs)
    monkeypatch.setenv(BPF_ENV, "1")
    _step(model, "layer_major")
    monkeypatch.setenv(BPF_ENV, "0")
    off = _step(model, "layer_major")
    monkeypatch.setenv(BPF_ENV, "1")
    offload.reset_backward_prefetch_stats()
    copies.clear()
    on = _step(model, "layer_major")
    assert BPF_STATS["issued"] == BPF_STATS["consumed"] == N_LAYERS - 1 and BPF_STATS["unused"] == 0
    assert sum(p == "prefetch" for _, p, _ in copies) == N_LAYERS - 1
    _assert_grads(on, off, dev)


def test_an_issued_copy_is_not_bound_before_its_layer_is_staged(ckpt, monkeypatch):
    """Until its layer is staged, a prefetched layer's parameters stay the 0-element placeholders, so a read of the
    layer before its stage fails loudly instead of reading a copy that may be in flight."""
    model = _load(ckpt)
    hs = offload_handles(model)
    seen = []
    real = _ExpertOffload._bpf_issue

    def issue(self):
        before = BPF_STATS["issued"]
        real(self)
        nxt = self._bpf_next
        if BPF_STATS["issued"] > before:
            seen.append((nxt.base.gate_up_proj.numel(), nxt.base.down_proj.numel(), nxt.staged))

    monkeypatch.setattr(_ExpertOffload, "_bpf_issue", issue)
    monkeypatch.setenv(BPF_ENV, "1")
    _step(model, "layer_major")
    _step(model, "layer_major")
    assert seen == [(0, 0, False)] * (N_LAYERS - 1)
    assert all(h.base.gate_up_proj.numel() == 0 for h in hs[1:]) and hs[0].base.gate_up_proj.numel() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA: the side stream is a CUDA construct")
@pytest.mark.parametrize("held", ["side", "compute"])
@pytest.mark.parametrize("loop,group", CASES, ids=CASE_IDS)
def test_the_stream_order_is_what_keeps_the_bytes(ckpt, monkeypatch, loop, group, held):
    """The two waits the identity rests on, each made to matter, with ``E4B_OFFLOAD_STATS=1`` as the lane's box runs.
    Every prefetch destination is poisoned (0xFF) on the compute stream when it is allocated, and the bytes are checked in
    every case.

    - ``side``: each prefetch's copy is gated (``_gated_side``): it starts only after the host has staged its layer, and
      after a sleep, so on every host the compute stream reaches the layer before its copy lands. Only the compute
      stream's wait on the copy's event keeps the layer's kernels off the poisoned bytes; the device's recorded stall says
      it waited. (``bpf-5090-1``: a sleep alone was outrun by the host on layer-major, and no copy was in flight.)
    - ``compute``: the stand-in's backward sleeps on the compute stream before it reads the weights, so the previous
      layer's backward is still reading its block when the host evicts it and issues the next prefetch into the freed
      memory. Only the side stream's wait on the compute stream keeps that copy from overwriting a block still in use."""
    monkeypatch.setenv("E4B_OFFLOAD_STATS", "1")
    model = _load(ckpt, device="cuda")
    _step(model, loop, group)
    monkeypatch.setenv(BPF_ENV, "1")
    _step(model, loop, group)
    monkeypatch.setenv(BPF_ENV, "0")
    off = _step(model, loop, group)
    _poisoned_destinations(monkeypatch)
    gated = None
    if held == "side":
        gated = _gated_side(monkeypatch)
    else:
        HOLD["compute_cycles"] = SIDE_SLEEP // 4
    monkeypatch.setenv(BPF_ENV, "1")
    offload.reset_backward_prefetch_stats()
    offload.reset_offload_stats()
    on = _step(model, loop, group)
    nb = _backwards(loop)
    _assert_grads(on, off, "cuda")                                # the bytes, checked in every case
    assert BPF_STATS["consumed"] == nb * (N_LAYERS - 1) and BPF_STATS["unused"] == 0
    rep = offload.offload_stats_report()
    if held == "side":
        assert gated["copies"] == nb * (N_LAYERS - 1)             # every prefetch went through the gate
        assert rep["stall_ms"] > 0                                # the compute stream did wait on the copies
    else:
        assert rep["by_policy"]["prefetch"]["stages"] == nb * (N_LAYERS - 1)
