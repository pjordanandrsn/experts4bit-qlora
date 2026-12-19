# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Route-plan reuse across checkpoint recomputation (``E4B_ROUTE_PLAN_REUSE=1``, engines/route_plan.py).

Under e4b's reentrant checkpoint the fused training forward of every MoE layer runs twice, and with the flag on the
recompute takes back the dispatch plan its checkpointed forward built. Checked here on a CPU, through the shipped
``enable_fast_train`` -> ``fused_experts_train_forward`` -> ``ckpt_offload.reentrant_checkpoint`` path on a tiny
transformers Qwen3-MoE loaded by ``load_moe_4bit_streaming`` (NF4 experts under ``ExpertsLoRA``), both with its experts
offloaded (P140's configuration) and resident, under the stock accumulation loop and ``layer_major_step``:

- a cache hit: every recompute reuses its forward's plan (built plans halve), and every loss and every adapter gradient
  is the same bytes as with the flag off;
- the mismatch fallback: a recompute that routes differently raises ``RoutePlanMismatchError`` out of ``backward()``,
  turns reuse off, and the retried step builds every plan afresh and matches the flag-off run of the same step;
- nothing retained after the backward: no live plan, and the recorded tensors are freed;
- flag off is the old behaviour: the checkpoint gets the function itself, and every plan is built, forward and recompute;
- the offload / NVMe residency contract: the same stagings, and the NVMe stage guard is still asked, in the backward, for
  the expert ids the backward reads;
- the device-side check is read once per backward, and the check is what catches a mismatch (a mutant without it does
  not raise and trains on wrong gradients).

THE ONE STAND-IN: grouped-nf4-gemm's ``nf4_qlora.fused_grouped_lora`` needs CUDA and Triton, so a CPU module of that name
is put in ``sys.modules`` for each test (``monkeypatch.setitem``). It keeps the kernel's contract: per expert group, the
NF4 expert dequantized by bitsandbytes and an fp32 GEMM, the result in the activation's dtype; its backward re-reads the
weights through ``weights_fn`` (as the kernel does, so the NVMe guard runs at backward) and never holds them on its
context; the low-rank delta is added per group. Everything else is the package's own code.
"""
import gc
import json
import os
import sys
import types
import weakref

import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")
pytest.importorskip("safetensors")

from experts4bit_qlora.engines import ckpt_offload, fast, route_plan  # noqa: E402
from experts4bit_qlora.engines.layer_major import layer_major_step  # noqa: E402
from experts4bit_qlora.engines.offload import _ExpertOffload, offload_handles  # noqa: E402


@pytest.fixture(autouse=True)
def _the_synchronous_staging_path(monkeypatch):
    """These tests count the synchronous path's stagings: backward prefetch and the backward index cache, on by default
    in layer_major_step since lanes BIX (#2303) and BXS (#2307), are set off here (tests/test_backward_prefetch.py and
    tests/test_backward_index_cache.py cover them)."""
    monkeypatch.setenv("E4B_BACKWARD_PREFETCH", "0")
    monkeypatch.setenv("E4B_BACKWARD_INDEX_CACHE", "0")

N_LAYERS, E, TOP_K, VOCAB, M = 3, 8, 2, 97, 3
WIDTHS = (9, 14, 6)
WEIGHTS = [1.0 / M] * M


# --------------------------------------------------------------------------- #
# the stand-in kernel
# --------------------------------------------------------------------------- #

def _decode(packed_e, absmax_e, n, k):
    import bitsandbytes.functional as F
    from bitsandbytes.functional import QuantState
    state = QuantState(absmax=absmax_e.reshape(-1).float(), shape=torch.Size((n, k)), blocksize=64, quant_type="nf4",
                       code=F.get_4bit_type("nf4", device=packed_e.device), dtype=torch.float32)
    return F.dequantize_4bit(packed_e.reshape(-1, 1), quant_state=state)


KERNEL = {"weights_fn_reads": 0}


class _StandInProj(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a_cat, packed, absmax, sizes, expert_ids, weights_fn):
        n_exp, n, half = packed.shape
        assert a_cat.is_contiguous() and len(sizes) == len(expert_ids) and sum(sizes) == a_cat.shape[0]
        outs, row = [], 0
        for rows, e in zip(sizes, expert_ids):
            outs.append(a_cat[row:row + rows].float() @ _decode(packed[e], absmax[e], n, 2 * half).t())
            row += rows
        ctx.sizes, ctx.expert_ids, ctx.weights_fn = sizes, expert_ids, weights_fn
        ctx.held = None if weights_fn is not None else (packed, absmax)      # the kernel's contract: no weights on ctx
        return torch.cat(outs).to(a_cat.dtype)

    @staticmethod
    def backward(ctx, g):
        if ctx.weights_fn is not None:
            packed, absmax = ctx.weights_fn()
            KERNEL["weights_fn_reads"] += 1
        else:
            packed, absmax = ctx.held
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


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    stub = types.ModuleType("nf4_qlora")
    stub.fused_grouped_lora = stand_in_fused_grouped_lora
    monkeypatch.setitem(sys.modules, "nf4_qlora", stub)
    for var in ("E4B_FUSED_ROPE", "E4B_FUSED_RMSNORM", "E4B_TRAIN_FUSE_QKV", "E4B_CHUNKED_LM_LOSS"):
        monkeypatch.setenv(var, "0")
    # E4B_DOWN_SKIP too: ckpt_offload's checkpoints wrap the function in engines/down_skip.py's scope when it is on.
    for var in ("E4B_ROUTE_PLAN_REUSE", "E4B_CKPT_OFFLOAD", "E4B_MOE_KEEP_LAYERS", "E4B_GROUPING", "E4B_TRAIN_DET_GATHER",
                "E4B_TRAIN_DETERMINISTIC", "E4B_ABSMAX_DQ", "E4B_DOWN_SKIP"):
        monkeypatch.delenv(var, raising=False)
    route_plan.reset_route_plan_reuse()
    _ExpertOffload._resident = None
    yield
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
    d = tmp_path_factory.mktemp("rpr-qwen3moe")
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
    assert all(lay._gradient_checkpointing_func in (ckpt_offload.reentrant_checkpoint, ckpt_offload.offloaded_checkpoint)
               for lay in model.model.layers)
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


def _step(model, loop):
    model.zero_grad(set_to_none=True)
    batches = _batches(next(model.parameters()).device.type)
    losses = _stock(model, batches, WEIGHTS) if loop == "stock" else layer_major_step(model, batches, WEIGHTS)
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    assert any("lora" in n for n in grads)
    return [x.clone() for x in losses], grads


def _same_bytes(a, b):
    (la, ga), (lb, gb) = a, b
    assert len(la) == len(lb) and all(torch.equal(x, y) for x, y in zip(la, lb))
    assert ga.keys() == gb.keys()
    for n in ga:
        assert ga[n].dtype == gb[n].dtype and torch.equal(ga[n], gb[n]), n


@pytest.fixture
def grouping_calls(monkeypatch):
    """Calls of ``_group_by_expert``: the plan's one device-to-host read."""
    log = []
    real = fast._group_by_expert

    def counted(flat, n):
        log.append(flat.numel())
        return real(flat, n)

    monkeypatch.setattr(fast, "_group_by_expert", counted)
    return log


LOOPS = ("stock", "layer_major")


def _backwards(loop):
    return M if loop == "stock" else 1


# --------------------------------------------------------------------------- #
# cache hit: halves the plans built, same bytes
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("offload", [True, False], ids=["offloaded", "resident"])
@pytest.mark.parametrize("ckpt_mode", ["reentrant", "1"], ids=["reentrant", "inputs-on-host"])
@pytest.mark.parametrize("loop", LOOPS)
def test_cache_hit_reuses_every_recompute_plan_with_the_same_bytes(ckpt, monkeypatch, grouping_calls, loop, ckpt_mode,
                                                                   offload):
    monkeypatch.setenv("E4B_CKPT_OFFLOAD", ckpt_mode)
    model = _load(ckpt, offload=offload)
    _step(model, loop)                                   # layer-major's first step runs its drift guard; untested here
    passes = N_LAYERS * M                                # MoE layer passes per forward of the step

    monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "0")
    route_plan.reset_route_plan_reuse()
    grouping_calls.clear()
    off = _step(model, loop)
    assert len(grouping_calls) == 2 * passes            # every forward and every recompute builds its plan
    assert route_plan.STATS["built"] == 2 * passes and route_plan.STATS["recorded"] == route_plan.STATS["reused"] == 0

    monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "1")
    route_plan.reset_route_plan_reuse()
    grouping_calls.clear()
    on = _step(model, loop)
    assert len(grouping_calls) == passes                # the recomputes build none
    s = route_plan.STATS
    assert (s["built"], s["recorded"], s["reused"], s["fresh"], s["shape_fallback"]) == (passes, passes, passes, 0, 0)
    assert (s["checks"], s["mismatches"], s["disabled"]) == (_backwards(loop), 0, None)
    _same_bytes(on, off)
    assert route_plan.live_plan_count() == 0


# --------------------------------------------------------------------------- #
# the mismatch fallback
# --------------------------------------------------------------------------- #

CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA: the backward runs "
                                                                                           "on the device thread there"))
DEVICES = ("cpu", CUDA)


def _other_expert(row, n_exp):
    return next(e for e in range(n_exp) if e not in row.tolist())


def _reroute_in_recompute(model, case="all"):
    """The routers choose otherwise when grad is enabled -- that is, in the reentrant checkpoint's recompute (its first
    call runs under no_grad): the stand-in for a router that draws noise, or a checkpoint that does not restore it.
    ``all``: every slot of every layer; ``layer<i>``: every slot of layer i only (layer 0 is recomputed LAST in a
    backward, layer 2 first); ``swap``: layer 1, one token's two slots exchanged (the same experts, in another order);
    ``last_slot``: layer 1, one token's last slot only, to an expert it did not have."""
    def hook_for(i):
        def hook(mod, args, out):
            if not torch.is_grad_enabled():
                return out
            logits, scores, idx = out
            if case == "all" or case == f"layer{i}":
                return logits, scores, (idx + 1) % mod.num_experts
            if case in ("swap", "last_slot") and i == 1:
                idx = idx.clone()
                t = idx.shape[0] // 2
                if case == "swap":
                    idx[t] = idx[t].flip(0)
                else:
                    idx[t, -1] = _other_expert(idx[t], mod.num_experts)
                return logits, scores, idx
            return out
        return hook
    return [lay.mlp.gate.register_forward_hook(hook_for(i)) for i, lay in enumerate(model.model.layers)]


def _assert_grads(a, b, dev):
    if dev == "cpu":
        _same_bytes(a, b)
        return
    (la, ga), (lb, gb) = a, b           # CUDA: index_add_'s atomics move last bits run to run; the bytes are P1's business
    assert all(torch.equal(x, y) for x, y in zip(la, lb)) and ga.keys() == gb.keys()
    for n in ga:
        torch.testing.assert_close(ga[n], gb[n], rtol=1e-4, atol=1e-6, msg=n)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("case", ["all", "layer0", "layer2", "swap", "last_slot"])
@pytest.mark.parametrize("loop", LOOPS)
def test_a_recompute_that_routes_differently_raises_and_the_retry_takes_the_old_path(ckpt, monkeypatch, loop, case, dev):
    model = _load(ckpt, device=dev)
    _step(model, loop)
    hooks = _reroute_in_recompute(model, case)
    route_plan.reset_route_plan_reuse()
    off = _step(model, loop)                             # flag off: the recompute's own (different) routes, built afresh

    monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "1")
    route_plan.reset_route_plan_reuse()
    model.zero_grad(set_to_none=True)
    with pytest.raises(route_plan.RoutePlanMismatchError, match="Discard them"):
        _stock(model, _batches(dev), WEIGHTS) if loop == "stock" else layer_major_step(model, _batches(dev), WEIGHTS)
    s = route_plan.STATS
    assert s["mismatches"] == 1 and s["disabled"] and s["checks"] == 1   # raised by the first backward's one read
    assert s["reused"] == N_LAYERS * (1 if loop == "stock" else M)       # every recompute of that backward reused
    assert not route_plan.reuse_requested()               # off for the process, the variable notwithstanding
    assert route_plan.live_plan_count() == 0

    before = route_plan.STATS["reused"]
    retry = _step(model, loop)                           # the retry: every plan built afresh, as with the flag off
    assert route_plan.STATS["reused"] == before
    _assert_grads(retry, off, dev)
    for h in hooks:
        h.remove()


@pytest.mark.parametrize("loop", LOOPS)
def test_the_device_check_is_what_catches_it(ckpt, monkeypatch, loop):
    """A mutant without the check (the reuse taken on trust) raises nothing and trains on gradients that are not the
    recompute's: the check binds."""
    model = _load(ckpt)
    _step(model, loop)
    _reroute_in_recompute(model, "layer0")
    off = _step(model, loop)
    monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "1")
    monkeypatch.setattr(route_plan, "_flag_if_routes_differ", lambda top_k_index, check: None)
    route_plan.reset_route_plan_reuse()
    mutant = _step(model, loop)
    assert route_plan.STATS["reused"] == N_LAYERS * M and route_plan.STATS["mismatches"] == 0
    assert any(not torch.equal(mutant[1][n], off[1][n]) for n in off[1] if "lora" in n)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("loop", LOOPS)
def test_cache_hit_on_the_device(ckpt, monkeypatch, loop, dev):
    """The counters and the one read per backward on each device, with the backward on the device's own thread."""
    model = _load(ckpt, device=dev)
    _step(model, loop)
    route_plan.reset_route_plan_reuse()
    off = _step(model, loop)
    monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "1")
    route_plan.reset_route_plan_reuse()
    on = _step(model, loop)
    s = route_plan.STATS
    passes = N_LAYERS * M
    assert (s["built"], s["recorded"], s["reused"], s["checks"], s["mismatches"]) == (passes, passes, passes,
                                                                                       _backwards(loop), 0)
    assert route_plan.live_plan_count() == 0
    _assert_grads(on, off, dev)


def test_the_check_copies_the_routes_narrowly():
    assert [route_plan._check_dtype(n) for n in (8, 128, 256, 257, 32768, 32769)] == [
        torch.uint8, torch.uint8, torch.uint8, torch.int16, torch.int16, torch.int32]
    idx = torch.randint(0, 128, (5, 8))
    rec = route_plan._Plan((None,) * 4, idx, 128)
    assert rec.check.dtype == torch.uint8 and rec.check.numel() == 40 and torch.equal(rec.check.long(), idx)
    assert rec.check.untyped_storage().data_ptr() != idx.untyped_storage().data_ptr()   # a copy, not the router's tensor


def test_a_replay_outside_a_backward_reads_the_flag_at_once(monkeypatch):
    def body(idx):
        return route_plan.dispatch_plan(idx, 8, lambda: (torch.zeros(2), torch.zeros(2), [2], [0]))

    monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "1")
    fn = route_plan.scoped(body)
    fn(torch.zeros(3, 2, dtype=torch.long))
    with pytest.raises(route_plan.RoutePlanMismatchError):
        fn(torch.ones(3, 2, dtype=torch.long))           # same shape, other routes, no backward to wait for


def test_the_scope_stack_unwinds_when_the_function_raises(monkeypatch):
    def body(idx):
        route_plan.dispatch_plan(idx, 8, lambda: (torch.zeros(2), torch.zeros(2), [2], [0]))
        raise ValueError("boom")

    monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "1")
    fn = route_plan.scoped(body)
    for _ in range(2):
        with pytest.raises(ValueError):
            fn(torch.zeros(3, 2, dtype=torch.long))
    assert route_plan._TLS.stack == [] and route_plan.live_plan_count() == 0


def test_a_recompute_of_another_shape_builds_afresh_without_raising(monkeypatch):
    built = []

    def build():
        built.append(1)
        return (torch.zeros(2, dtype=torch.long),) * 2 + ([1], [0])

    def body(idx):
        return route_plan.dispatch_plan(idx, 8, build)

    monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "1")
    fn = route_plan.scoped(body)
    fn(torch.zeros(3, 2, dtype=torch.long))
    fn(torch.zeros(4, 2, dtype=torch.long))               # the recompute's top-k has another shape
    assert len(built) == 2 and route_plan.STATS["shape_fallback"] == 1 and route_plan.STATS["reused"] == 0
    fn(torch.zeros(3, 2, dtype=torch.long))               # a third call (a second backward): built, never reused
    assert len(built) == 3 and route_plan.STATS["fresh"] == 1 and route_plan.live_plan_count() == 0


def test_scope_order_record_then_reuse_in_call_order(monkeypatch):
    plans = {}

    def build_for(tag):
        def build():
            plans.setdefault(tag, 0)
            plans[tag] += 1
            return (torch.full((2,), tag), torch.full((2,), tag), [tag], [tag])
        return build

    def body(idx):
        return [route_plan.dispatch_plan(idx[i], 8, build_for(i))[2] for i in range(3)]

    monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "1")
    fn = route_plan.scoped(body)
    idx = torch.zeros(3, 4, 2, dtype=torch.long)
    assert fn(idx) == [[0], [1], [2]]
    assert route_plan.live_plan_count() == 3
    assert fn(idx) == [[0], [1], [2]] and plans == {0: 1, 1: 1, 2: 1}
    assert route_plan.STATS["reused"] == 3 and route_plan.live_plan_count() == 0
    route_plan.check_route_plans()                         # outside a backward the reuse read the flag already


# --------------------------------------------------------------------------- #
# nothing retained after the backward
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("loop", LOOPS)
def test_nothing_is_retained_after_the_backward(ckpt, monkeypatch, loop):
    model = _load(ckpt)
    _step(model, loop)
    monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "1")
    route_plan.reset_route_plan_reuse()
    recorded = []
    weight_storages = {t.untyped_storage().data_ptr() for t in list(model.parameters()) + list(model.buffers())}
    for h in offload_handles(model):
        weight_storages |= {t.untyped_storage().data_ptr() for t in h.home.values()}
    real_plan, real_init = fast._dispatch_plan, route_plan._Plan.__init__

    def plan_spy(top_k_index, k, n):
        p = real_plan(top_k_index, k, n)
        recorded.extend(weakref.ref(t) for t in p[:2])
        return p

    def init_spy(self, plan, top_k_index, experts):
        real_init(self, plan, top_k_index, experts)
        held = [t for t in (*plan, self.check) if torch.is_tensor(t)]
        assert len(held) == 3 and not {t.untyped_storage().data_ptr() for t in held} & weight_storages
        assert all(not torch.is_tensor(x) for x in plan[2:])       # the sizes and expert ids are host lists
        recorded.append(weakref.ref(self.check))

    monkeypatch.setattr(fast, "_dispatch_plan", plan_spy)
    monkeypatch.setattr(route_plan._Plan, "__init__", init_spy)
    _step(model, loop)
    assert route_plan.STATS["reused"] == N_LAYERS * M and route_plan.live_plan_count() == 0
    model.zero_grad(set_to_none=True)
    gc.collect()
    assert recorded and all(r() is None for r in recorded)         # the permutations, token rows and routes' copies


# --------------------------------------------------------------------------- #
# flag off is the old behaviour
# --------------------------------------------------------------------------- #

def test_flag_off_hands_the_checkpoint_the_function_itself(monkeypatch):
    seen = []
    import torch.utils.checkpoint as tuc

    monkeypatch.setattr(tuc, "checkpoint", lambda fn, *a, **kw: seen.append(fn))

    def f(x):
        return x

    for value in (None, "0", "true", "on", " 2"):
        if value is None:
            monkeypatch.delenv("E4B_ROUTE_PLAN_REUSE", raising=False)
        else:
            monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", value)
        seen.clear()
        ckpt_offload.reentrant_checkpoint(f, 1)
        ckpt_offload.offloaded_checkpoint(f, 1)
        assert seen == [f, f], value                           # only "1" turns it on
    monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", "1")
    seen.clear()
    ckpt_offload.reentrant_checkpoint(f, 1)
    assert seen and seen[0] is not f


def test_flag_off_plan_is_the_inline_plan(monkeypatch):
    """``_dispatch_plan`` is the four lines it replaced, value for value, and the flag-off path calls it once per MoE
    call outside any scope."""
    g = torch.Generator().manual_seed(1)
    idx = torch.randint(0, 16, (37, 4), generator=g)
    order, token_rows, sizes, expert_ids = route_plan.dispatch_plan(idx, 16, lambda: fast._dispatch_plan(idx, 4, 16))
    flat = idx.reshape(-1)
    want_order = torch.argsort(flat, stable=True)
    assert torch.equal(order, want_order) and torch.equal(token_rows, want_order // 4)
    assert (sizes, expert_ids) == fast._group_by_expert(flat, 16)
    assert route_plan.STATS["built"] == 1 and route_plan.STATS["recorded"] == 0


# --------------------------------------------------------------------------- #
# the offload / NVMe residency contract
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


@pytest.mark.parametrize("loop", LOOPS)
def test_offload_stagings_and_the_stage_guard_are_unchanged(ckpt, monkeypatch, copies, loop):
    model = _load(ckpt)
    asked = {}
    for i, lay in enumerate(model.model.layers):
        lay.mlp.experts.base._e4b_stage_guard = (lambda i: lambda ids: asked.setdefault(i, []).append(
            (torch.is_grad_enabled(), list(ids))))(i)
    _step(model, loop)

    def run(flag):
        monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", flag)
        route_plan.reset_route_plan_reuse()
        for h in offload_handles(model):
            h.evict()
        copies.clear()
        asked.clear()
        KERNEL["weights_fn_reads"] = 0
        _step(model, loop)
        return len(copies), {i: list(v) for i, v in asked.items()}, KERNEL["weights_fn_reads"]

    n_off, asked_off, reads_off = run("0")
    n_on, asked_on, reads_on = run("1")
    n = N_LAYERS
    assert n_off == n_on == (M * (2 * n - 1) + 1 if loop == "stock" else 2 * n)
    assert asked_on == asked_off and reads_on == reads_off == 2 * N_LAYERS * M     # gate_up and down, every pass
    assert all(len(v) == 2 * M for v in asked_on.values())                          # asked in the backward
