# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Device-resident backward indices (``E4B_BACKWARD_INDEX_CACHE=1``, ``engines/index_cache.py``).

With the flag on, ``layer_major_step`` widens grouped-nf4-gemm's value-keyed upload memo for the step, so the checkpoint
recompute and the backward take back the forward's device index tensors instead of uploading them again; when the step
ends the memo is put back to its own size. Checked here through the shipped path: a tiny transformers Qwen3-MoE loaded
by ``load_moe_4bit_streaming`` with its NF4 experts offloaded, ``enable_fast_train`` (the fused training forward and
e4b's reentrant checkpoint), ``layer_major_step`` at ``moe_group`` 1 and M, route-plan reuse and backward prefetch each
off and on:

- the backward makes NO pinned index upload with the flag on (it makes some with the flag off): the recompute takes the
  forward's index tensors back, and the dgrad's tiles were built ahead in the forward;
- every loss and every adapter gradient is the same bytes with the flag on as off;
- after the step the memo is its own size again (8 entries at most), so a flag-off step after a flag-on one uploads as a
  flag-off step does, within those 8 entries (a mutant that does not trim fails this; a mutant that does not widen, or
  does not build the dgrad's tiles ahead, fails the first check);
- flag off never reaches the new path; a grouped-nf4-gemm without the memo, or with it turned off, refuses.

THE STAND-INS. grouped-nf4-gemm's ``nf4_qlora.fused_grouped_lora`` needs CUDA and Triton, so a CPU module of that name is
put in ``sys.modules`` (as ``tests/test_backward_prefetch.py`` does): per expert group, the NF4 expert dequantized by
bitsandbytes and an fp32 GEMM. It makes the index uploads the real one makes on the ``fused`` route (the route an RTX
5090 takes; ``GNF4_TRAIN_GEMM=fused`` here, so a CUDA run with this model's 8 experts does not take ``dense``), built by
grouped-nf4-gemm's own functions at e4b's pinned commit and uploaded through its REAL ``to_device_i32``: in each forward
call ``gemm_4bit_grouped``'s ``(expert_ids,)`` and its M-tiles (``build_group_tiles`` at ``_prefill_block_m_cost``'s
height), and the bucketed LoRA plan's three lists; in its backward, with the dgrad kernel on, ``dgrad_4bit_grouped``'s
M-tiles at ``_DGRAD_DEFAULT[0]`` and ``(expert_ids,)``. The micro-batches are wide enough that groups pass 32 rows, so
the forward's and the dgrad's tile lists differ. On a CPU the upload's device layer is stood in for (``_FakeCuda``:
grouped-nf4-gemm sees a CUDA device, one stream, and a pinned ring that hands back host tensors and counts its stages);
the memo, its keys and eviction, and the tile builder are grouped-nf4-gemm's own code. On CUDA nothing is stood in but
``nf4_qlora``: the ring is the real ``_PinnedRing``.
"""
import collections
import contextlib
import json
import os
import sys
import types
from unittest import mock

import pytest
import torch
import transformers as tr

from experts4bit_qlora.engines import ckpt_offload, fast, index_cache, layer_major, offload, route_plan
from experts4bit_qlora.engines.layer_major import layer_major_step
from experts4bit_qlora.engines.offload import BPF_ENV, _ExpertOffload, offload_handles

N_LAYERS, E, TOP_K, VOCAB, M = 6, 8, 2, 97, 3     # 6 layers: even at moe_group=M a step has more keys than 8
WIDTHS = (40, 56, 24)                               # groups past 32 rows: 16/32/64/128-row tiles differ
WEIGHTS = [1.0 / M] * M
ENV = index_cache.ENV


# --------------------------------------------------------------------------- #
# grouped-nf4-gemm's upload, on a CPU (the device layer stood in) or on CUDA (real)
# --------------------------------------------------------------------------- #

UPLOADS = []          # (inside a backward, number of ints) per pinned-ring stage


class _FakeRing:
    def stage(self, flat, n):
        UPLOADS.append((offload._in_backward(), n))
        return torch.tensor(list(flat[:n]), dtype=torch.int32)


class _FakeCuda:
    """What ``nf4_grouped._to_device_i32`` asks of CUDA, on a CPU: a device it takes for CUDA, one stream, no capture, and
    a ring that counts. Patched only for the duration of one upload, so nothing else in the process sees CUDA."""
    DEV = torch.device("cuda", 0)

    def __init__(self, ng, monkeypatch):
        self.ng = ng
        self.ring = _FakeRing()
        monkeypatch.setattr(ng, "_arena", lambda dev: None)
        monkeypatch.setattr(ng, "_ring", lambda dev: self.ring)
        monkeypatch.setattr(ng, "_stream_key", lambda dev: ("cuda:0", 7))
        monkeypatch.setattr(ng, "_raw_stream_key", lambda dev: (self.DEV, 7))
        real_tiles = ng.build_group_tiles

        def tiles(sizes, block_m, device):           # the real builder, its upload sent to the stood-in device
            if torch.device(device).type == "cuda":
                return real_tiles(sizes, block_m, device)
            with self.cuda():
                return real_tiles(sizes, block_m, self.DEV)

        monkeypatch.setattr(ng, "build_group_tiles", tiles)

    @staticmethod
    def cuda():
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(torch.cuda, "is_available", lambda: True))
        stack.enter_context(mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False))
        return stack

    def upload(self, seqs):
        with self.cuda():
            return self.ng.to_device_i32(seqs, self.DEV)


UPLOAD = {"fn": None}


def _dev(dev):
    return dev if dev.type == "cuda" else torch.device("cpu")


def _upload(seqs, dev):
    if dev.type == "cuda":
        return UPLOAD["ng"].to_device_i32(seqs, dev)
    return UPLOAD["fn"](seqs)


DISPATCHES = []        # (the forward's tile height, the largest group) per forward call


def _plans(sizes, expert_ids, dev):
    """The uploads one fused-route forward call makes at the pin: ``gemm_4bit_grouped``'s ``(expert_ids,)`` (1938-1941)
    and its M-tiles at the cost rule's height (2063-2065; ``build_group_tiles``, 774-826), then the bucketed LoRA plan's
    (rows, ids in bucket order, starts) (``nf4_qlora._lora_delta_grouped_bucketed``, 689/692)."""
    ng = UPLOAD["ng"]
    sizes, ids = [int(s) for s in sizes], [int(e) for e in expert_ids]
    _upload((ids,), dev)
    bm = ng._prefill_block_m_cost(sizes)
    ng.build_group_tiles(sizes, bm, _dev(dev))
    DISPATCHES.append((bm, max(sizes)))
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i])
    starts, at = [], 0
    for i in order:
        starts.append(at)
        at += sizes[i]
    _upload(([sizes[i] for i in order], [ids[i] for i in order], starts), dev)


# --------------------------------------------------------------------------- #
# the stand-in kernel (test_backward_prefetch.py's, plus the uploads)
# --------------------------------------------------------------------------- #

def _decode(packed_e, absmax_e, n, k):
    import bitsandbytes.functional as F
    from bitsandbytes.functional import QuantState
    state = QuantState(absmax=absmax_e.reshape(-1).float(), shape=torch.Size((n, k)), blocksize=64, quant_type="nf4",
                       code=F.get_4bit_type("nf4", device=packed_e.device), dtype=torch.float32)
    return F.dequantize_4bit(packed_e.reshape(-1, 1), quant_state=state)


class _StandInProj(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a_cat, packed, absmax, sizes, expert_ids, weights_fn, dgrad_kernel):
        _plans(sizes, expert_ids, a_cat.device)
        n_exp, n, half = packed.shape
        outs, row = [], 0
        for rows, e in zip(sizes, expert_ids):
            outs.append(a_cat[row:row + rows].float() @ _decode(packed[e], absmax[e], n, 2 * half).t())
            row += rows
        ctx.sizes, ctx.expert_ids, ctx.weights_fn, ctx.dgrad = sizes, expert_ids, weights_fn, dgrad_kernel
        ctx.held = None if weights_fn is not None else (packed, absmax)
        return torch.cat(outs).to(a_cat.dtype)

    @staticmethod
    def backward(ctx, g):
        if ctx.dgrad:                       # dgrad_4bit_grouped at the pin: its tiles at _DGRAD_DEFAULT's height (2337), its ids
            ng = UPLOAD["ng"]
            ng.build_group_tiles([int(s) for s in ctx.sizes], ng._DGRAD_DEFAULT[0], _dev(g.device))
            _upload(([int(e) for e in ctx.expert_ids],), g.device)
        packed, absmax = ctx.weights_fn() if ctx.weights_fn is not None else ctx.held
        n_exp, n, half = packed.shape
        outs, row = [], 0
        for rows, e in zip(ctx.sizes, ctx.expert_ids):
            outs.append(g[row:row + rows].float() @ _decode(packed[e], absmax[e], n, 2 * half))
            row += rows
        return torch.cat(outs).to(g.dtype), None, None, None, None, None, None


def stand_in_fused_grouped_lora(a_cat, packed, absmax, sizes, expert_ids, lora_A=None, lora_B=None, weights_fn=None,
                                scaling=1.0, dgrad_kernel=True):
    out = _StandInProj.apply(a_cat, packed, absmax, sizes, expert_ids, weights_fn, dgrad_kernel)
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
    for var in (ENV, BPF_ENV, "E4B_ROUTE_PLAN_REUSE", "E4B_CKPT_OFFLOAD", "E4B_MOE_KEEP_LAYERS", "E4B_GROUPING",
                "E4B_TRAIN_DET_GATHER", "E4B_TRAIN_DETERMINISTIC", "E4B_ABSMAX_DQ", "E4B_OFFLOAD_STATS",
                "GNF4_HOST_REUSE", "GNF4_PINNED_RING"):
        monkeypatch.delenv(var, raising=False)
    # both on by default inside layer_major_step since BIX/BXS: these tests set each one themselves, from off
    monkeypatch.setenv(ENV, "0")
    monkeypatch.setenv(BPF_ENV, "0")
    monkeypatch.setitem(index_cache._WARNED, "default_unavailable", False)
    monkeypatch.setenv("GNF4_TRAIN_GEMM", "fused")      # the route the stand-in models (and an RTX 5090 takes)
    route_plan.reset_route_plan_reuse()
    index_cache.reset_index_cache_stats()
    DISPATCHES.clear()
    _reset_offload_state()
    UPLOADS.clear()
    yield
    route_plan.reset_route_plan_reuse()
    _reset_offload_state()


@pytest.fixture
def ng(monkeypatch):
    """The real grouped-nf4-gemm upload module with a fresh memo of its own size (8), its first-level value memo fresh."""
    ng = pytest.importorskip("nf4_grouped", reason="the memo under test is grouped-nf4-gemm's (the [fast] extra)")
    monkeypatch.setattr(ng, "_UPLOAD_MEMO", collections.OrderedDict())
    monkeypatch.setattr(ng, "_UPLOAD_MEMO_SIZE", 8)
    monkeypatch.setattr(ng, "_UPLOAD_FAST", ng._ValueMemo())
    UPLOAD["ng"] = ng
    UPLOAD["fn"] = None
    return ng


@pytest.fixture
def fake(monkeypatch, ng):
    """On a CPU: grouped-nf4-gemm's device layer stood in (``_FakeCuda``)."""
    UPLOAD["fn"] = _FakeCuda(ng, monkeypatch).upload
    return ng


@pytest.fixture
def cuda_ring(monkeypatch, ng):
    """On CUDA: log every real pinned-ring stage with whether it ran inside a backward."""
    real = ng._PinnedRing.stage

    def stage(self, flat, n):
        UPLOADS.append((offload._in_backward(), n))
        return real(self, flat, n)

    monkeypatch.setattr(ng._PinnedRing, "stage", stage)


# --------------------------------------------------------------------------- #
# the model (test_backward_prefetch.py's)
# --------------------------------------------------------------------------- #

def _qwen3_moe_checkpoint(d):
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
    d = tmp_path_factory.mktemp("bix-qwen3moe")
    _qwen3_moe_checkpoint(str(d))
    return str(d)


def _load(path, device="cpu"):
    from quant_guard import load_or_skip

    torch.manual_seed(0)
    model, _ = load_or_skip(path, device, torch.float32, r=4, alpha=8, offload=True, pin=device == "cuda",
                            quant_type="nf4")
    for n, p in model.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.02)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    assert fast.enable_fast_train(model, dgrad=True) == N_LAYERS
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


def _step(model, group):
    """One layer-major step (no optimizer step, so every step routes the same): its losses, its adapter gradients and
    its pinned uploads as (forward, backward) counts."""
    model.zero_grad(set_to_none=True)
    UPLOADS.clear()
    losses = layer_major_step(model, _batches(next(model.parameters()).device.type), WEIGHTS, moe_group=group)
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    assert any("lora" in n for n in grads)
    counts = (sum(1 for bwd, _ in UPLOADS if not bwd), sum(1 for bwd, _ in UPLOADS if bwd))
    return [x.clone() for x in losses], grads, counts


def _assert_grads(a, b, dev):
    (la, ga, _), (lb, gb, _) = a, b
    assert len(la) == len(lb) and all(torch.equal(x, y) for x, y in zip(la, lb))
    assert ga.keys() == gb.keys()
    for n in ga:
        if dev == "cpu":
            assert ga[n].dtype == gb[n].dtype and torch.equal(ga[n], gb[n]), n
        else:                            # CUDA: index_add_'s atomics move last bits run to run; the bytes are the lane's
            torch.testing.assert_close(ga[n], gb[n], rtol=1e-4, atol=1e-6, msg=n)


CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA: the real ring"))
DEVICES = ("cpu", CUDA)
GROUPS = pytest.mark.parametrize("group", [1, M], ids=["g1", f"g{M}"])


def _setup(request, ckpt, dev):
    request.getfixturevalue("cuda_ring" if dev == "cuda" else "fake")
    return _load(ckpt, device=dev)


# --------------------------------------------------------------------------- #
# the backward uploads nothing, and the bytes hold
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("bpf", ["0", "1"], ids=["bpf-off", "bpf-on"])
@pytest.mark.parametrize("rpr", ["0", "1"], ids=["rpr-off", "rpr-on"])
@GROUPS
def test_the_backward_makes_no_index_upload_and_no_byte_changes(request, ckpt, monkeypatch, ng, group, rpr, bpf, dev):
    monkeypatch.setenv("E4B_ROUTE_PLAN_REUSE", rpr)
    model = _setup(request, ckpt, dev)
    _step(model, group)                                  # the first step runs layer-major's guards
    monkeypatch.setenv(BPF_ENV, bpf)
    _step(model, group)                                  # BPF's learning backward, when it is on

    off_a = _step(model, group)
    assert off_a[2][1] > 0                               # flag off: the recompute uploads its indices again

    # the dgrad's tiles are not the forward's: some group passes 32 rows on a forward tile height other than 32
    assert any(bm != ng._DGRAD_DEFAULT[0] and mx > ng._DGRAD_DEFAULT[0] for bm, mx in DISPATCHES), DISPATCHES

    monkeypatch.setenv(ENV, "1")
    on = _step(model, group)
    assert on[2][1] == 0                                 # flag on: not one pinned index upload in the backward
    _assert_grads(on, off_a, dev)
    cap = index_cache.capacity(N_LAYERS, M, group)
    assert index_cache.STATS["steps"] == 1 and index_cache.STATS["capacity"] == cap
    assert index_cache.STATS["dgrad_tiles"] == N_LAYERS * -(-M // group)   # one per forward dispatch, none in a recompute
    assert 0 < index_cache.STATS["trimmed"] < cap        # it held more than 8, and never reached its capacity
    assert ng._UPLOAD_MEMO_SIZE == 8 and len(ng._UPLOAD_MEMO) <= 8

    monkeypatch.setenv(ENV, "0")
    off_b = _step(model, group)
    # a flag-off step after it uploads as a flag-off step does, within the 8 entries the memo kept (which 8 can differ)
    assert off_b[2][1] > 0 and all(abs(x - y) <= 8 for x, y in zip(off_b[2], off_a[2])), (off_b[2], off_a[2])
    _assert_grads(off_b, off_a, dev)


# --------------------------------------------------------------------------- #
# mutants the checks above catch
# --------------------------------------------------------------------------- #

@GROUPS
def test_a_mutant_that_does_not_widen_the_memo_uploads_in_the_backward(ckpt, monkeypatch, fake, group):
    model = _load(ckpt)
    _step(model, group)
    monkeypatch.setattr(index_cache, "capacity", lambda *a: 8)
    monkeypatch.setenv(ENV, "1")
    assert _step(model, group)[2][1] > 0


@GROUPS
def test_a_mutant_that_does_not_build_the_dgrad_tiles_ahead_uploads_in_the_backward(ckpt, monkeypatch, fake, group):
    model = _load(ckpt)
    _step(model, group)
    monkeypatch.setattr(index_cache, "stage_dgrad_tiles", lambda sizes, device: False)
    monkeypatch.setenv(ENV, "1")
    assert _step(model, group)[2][1] > 0                  # the dgrad's 32-row tiles: never built in the forward


@GROUPS
def test_a_mutant_that_does_not_trim_leaks_into_the_next_flag_off_step(ckpt, monkeypatch, fake, group):
    ng = fake
    model = _load(ckpt)
    _step(model, group)
    off_a = _step(model, group)
    monkeypatch.setattr(index_cache, "_trim", lambda memo, size: None)
    monkeypatch.setenv(ENV, "1")
    _step(model, group)
    assert len(ng._UPLOAD_MEMO) > 8
    monkeypatch.setenv(ENV, "0")
    assert _step(model, group)[2] != off_a[2]            # the flag-off arm would inherit the cache: what the trim stops


# --------------------------------------------------------------------------- #
# flag off, refusals, and the scope
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("value,mode", [(None, "default"), ("", "default"), ("  ", "default"), ("1", "explicit"),
                                        (" 1 ", "explicit"), ("0", "off"), ("true", "off"), ("yes", "off"), ("2", "off")])
def test_unset_is_the_default_one_is_explicit_anything_else_is_off(monkeypatch, value, mode):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    assert index_cache.mode() == mode
    assert index_cache.requested() is (mode != "off")


def test_flag_off_never_reaches_the_new_path(ckpt, monkeypatch, fake):
    ng = fake
    model = _load(ckpt)

    def boom(*a, **k):
        raise AssertionError("index_cache.held reached with the flag off")

    monkeypatch.setattr(index_cache, "held", boom)
    monkeypatch.setattr(index_cache, "capacity", boom)
    _step(model, 1)
    _step(model, M)
    assert index_cache.STATS == {"steps": 0, "capacity": 0, "trimmed": 0, "dgrad_tiles": 0}
    assert ng._UPLOAD_MEMO_SIZE == 8 and index_cache.HELD["ng"] is None


def test_a_raise_inside_the_step_puts_the_memo_back(ckpt, monkeypatch, fake):
    ng = fake
    model = _load(ckpt)
    monkeypatch.setenv(ENV, "1")
    real = layer_major._step
    seen = {}

    def raising(*a, **k):
        seen["size"] = ng._UPLOAD_MEMO_SIZE
        real(*a, **k)
        raise RuntimeError("after the backward")

    monkeypatch.setattr(layer_major, "_step", raising)
    with pytest.raises(RuntimeError, match="after the backward"):
        layer_major_step(model, _batches(), WEIGHTS, moe_group=1)
    assert seen["size"] == index_cache.capacity(N_LAYERS, M, 1)
    assert ng._UPLOAD_MEMO_SIZE == 8 and len(ng._UPLOAD_MEMO) <= 8


def test_the_memo_off_refuses_and_changes_nothing(ckpt, monkeypatch, fake):
    ng = fake
    model = _load(ckpt)
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setenv("GNF4_HOST_REUSE", "0")
    with pytest.raises(index_cache.IndexCacheUnavailableError, match="GNF4_HOST_REUSE"):
        layer_major_step(model, _batches(), WEIGHTS)
    assert ng._UPLOAD_MEMO_SIZE == 8 and index_cache.STATS["steps"] == 0


@pytest.mark.parametrize("what", ["absent", "no-memo"])
def test_a_grouped_nf4_gemm_without_the_memo_refuses(monkeypatch, what):
    if what == "absent":
        monkeypatch.setitem(sys.modules, "nf4_grouped", None)          # import raises ImportError
    else:
        monkeypatch.setitem(sys.modules, "nf4_grouped", types.ModuleType("nf4_grouped"))
    with pytest.raises(index_cache.IndexCacheUnavailableError):
        with index_cache.held(64):
            pass


def _stub_ng():
    stub = types.ModuleType("nf4_grouped")
    stub._UPLOAD_MEMO_SIZE, stub._UPLOAD_MEMO = 8, collections.OrderedDict()
    stub._host_reuse_enabled = lambda: True
    stub.build_group_tiles = lambda sizes, block_m, device: None
    stub._DGRAD_DEFAULT = (32, 64, 64, 2)
    return stub


@pytest.mark.parametrize("missing", ["build_group_tiles", "_DGRAD_DEFAULT"])
def test_a_grouped_nf4_gemm_without_the_tile_builder_refuses(monkeypatch, missing):
    stub = _stub_ng()
    delattr(stub, missing)
    monkeypatch.setitem(sys.modules, "nf4_grouped", stub)
    with pytest.raises(index_cache.IndexCacheUnavailableError, match=missing):
        with index_cache.held(64):
            pass
    assert index_cache.HELD["ng"] is None


def test_stage_dgrad_tiles_reads_the_dgrad_height_and_only_inside_held_and_a_forward(monkeypatch):
    stub, built = _stub_ng(), []
    stub.build_group_tiles = lambda sizes, block_m, device: built.append((list(sizes), block_m, device))
    stub._DGRAD_DEFAULT = (48, 64, 64, 2)                  # read at call time, not copied
    route = types.ModuleType("nf4_route")
    route.train_gemm_route = lambda dev, n: "fused"
    monkeypatch.setitem(sys.modules, "nf4_grouped", stub)
    monkeypatch.setitem(sys.modules, "nf4_route", route)
    assert index_cache.stage_dgrad_tiles([3, 1], "cuda") is False and built == []        # outside held: nothing
    with index_cache.held(64):
        assert index_cache.stage_dgrad_tiles([3, 1], "cuda") is True
        monkeypatch.setattr(offload, "_in_backward", lambda: True)
        assert index_cache.stage_dgrad_tiles([5], "cuda") is False                         # a recompute: nothing
        monkeypatch.setattr(offload, "_in_backward", lambda: False)
        route.train_gemm_route = lambda dev, n: "grouped_mm"
        assert index_cache.stage_dgrad_tiles([7], "cuda") is False                         # another route: nothing
    assert built == [([3, 1], 48, "cuda")] and index_cache.STATS["dgrad_tiles"] == 1


def test_held_widens_never_narrows_and_puts_back(monkeypatch):
    stub = _stub_ng()
    monkeypatch.setitem(sys.modules, "nf4_grouped", stub)
    with index_cache.held(3) as size:
        assert size == stub._UPLOAD_MEMO_SIZE == 8
    with index_cache.held(100) as size:
        assert size == stub._UPLOAD_MEMO_SIZE == 100
        for i in range(40):
            stub._UPLOAD_MEMO[i] = i
    assert stub._UPLOAD_MEMO_SIZE == 8 and list(stub._UPLOAD_MEMO) == list(range(32, 40))   # oldest dropped first
    assert index_cache.STATS == {"steps": 2, "capacity": 100, "trimmed": 32, "dgrad_tiles": 0}


@pytest.mark.parametrize("layers,mb,g,want", [(48, 4, 1, 1920), (48, 4, 4, 1200), (48, 4, 3, 1440), (3, 3, 1, 90)])
def test_capacity(layers, mb, g, want):
    assert index_cache.capacity(layers, mb, g) == want


def _per_dispatch_bytes(rows, groups, fwd_block_m):
    """The docstring's bound on one fused dispatch's entries: ids, forward tiles, bucket plan, dgrad tiles (int32)."""
    return 4 * (groups + 3 * (rows // fwd_block_m + groups) + 3 * groups + 3 * (rows // 32 + groups))


def test_p140_memory_bound():
    """The docstring's bound on P140 (128 groups at most): any forward tile height of at least 16 rows, and the 128-row
    tiles the cost rule picks there; 192 dispatches a step at moe_group=1 (32,768 rows each), 48 at 4 (131,072)."""
    assert index_cache.PER_DISPATCH == 5                     # four entries a dispatch and a spare (BIX Amendment 3)
    worst1, worst4 = 192 * _per_dispatch_bytes(32_768, 128, 16), 48 * _per_dispatch_bytes(131_072, 128, 16)
    at128 = 192 * _per_dispatch_bytes(32_768, 128, 128), 48 * _per_dispatch_bytes(131_072, 128, 128)
    assert (worst1, worst4, *at128) == (8_060_928, 7_323_648, 3_932_160, 3_194_880)
    for b in ("8,060,928 B", "7,323,648 B", "3,932,160 B", "3,194,880 B"):
        assert b in index_cache.__doc__, b
    assert max(worst1, worst4) < 16 * 2 ** 20                # under lane BIX's P3 bar
    # the steady step's entries fit the capacity at both moe_group values
    assert 192 * index_cache.PER_DISPATCH <= index_cache.capacity(48, 4, 1)
    assert (48 + 192) * 4 < index_cache.capacity(48, 4, 4)   # the first step's guards too, with room to spare



# --------------------------------------------------------------------------- #
# the default (lanes BIX #2303 and BXS #2307): unset is on in layer_major_step
# --------------------------------------------------------------------------- #

@GROUPS
def test_unset_flags_are_both_flags_on_and_zero_is_the_old_path(ckpt, monkeypatch, fake, group):
    """Unset: the step runs as with both flags at 1 (backward prefetch staged, the backward's indices reused); both at 0:
    the path as it was. The same losses and gradients either way."""
    ng = fake
    model = _load(ckpt)
    for _ in range(2):                                   # guards, then BPF's learning backward, every arm alike
        _step(model, group)
    off = _step(model, group)                            # the fixture's 0s
    assert off[2][1] > 0
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setenv(BPF_ENV, "1")
    _step(model, group)                                  # BPF learns its links
    explicit = _step(model, group)
    monkeypatch.delenv(ENV)
    monkeypatch.delenv(BPF_ENV)
    bpf_before = dict(offload.BPF_STATS)
    index_cache.reset_index_cache_stats()
    default = _step(model, group)
    assert default[2] == explicit[2] and default[2][1] == 0           # no backward index upload, as with 1
    assert index_cache.STATS["steps"] == 1 and index_cache.STATS["capacity"] == index_cache.capacity(N_LAYERS, M, group)
    assert offload.BPF_STATS["issued"] > bpf_before["issued"]          # backward prefetch ran
    assert not offload.backward_prefetch_requested()                   # and only inside the step
    _assert_grads(default, off, "cpu")
    _assert_grads(default, explicit, "cpu")
    monkeypatch.setenv(ENV, "0")
    monkeypatch.setenv(BPF_ENV, "0")
    index_cache.reset_index_cache_stats()
    bpf_before = dict(offload.BPF_STATS)
    zero = _step(model, group)
    assert zero[2][1] > 0 and index_cache.STATS["steps"] == 0 and offload.BPF_STATS == bpf_before
    assert ng._UPLOAD_MEMO_SIZE == 8


def test_unset_with_the_memo_off_warns_once_and_runs_without_it(ckpt, monkeypatch, fake):
    ng = fake
    model = _load(ckpt)
    monkeypatch.delenv(ENV)
    monkeypatch.setenv("GNF4_HOST_REUSE", "0")
    with pytest.warns(RuntimeWarning, match="on by default.*GNF4_HOST_REUSE"):
        layer_major_step(model, _batches(), WEIGHTS)
    assert index_cache.STATS["steps"] == 0 and ng._UPLOAD_MEMO_SIZE == 8
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("error", RuntimeWarning)          # not repeated every step
        layer_major_step(model, _batches(), WEIGHTS)
    assert index_cache.STATS["steps"] == 0


@pytest.mark.parametrize("what", ["absent", "no-memo"])
def test_unset_without_grouped_nf4_gemms_memo_is_off_not_an_error(monkeypatch, what):
    monkeypatch.delenv(ENV)
    monkeypatch.setitem(sys.modules, "nf4_grouped", None if what == "absent" else types.ModuleType("nf4_grouped"))
    with pytest.warns(RuntimeWarning, match="on by default"):
        with index_cache.step_scope(4, 4, 1) as n:
            assert n is None and index_cache.HELD["ng"] is None
    monkeypatch.setenv(ENV, "1")                          # explicit: still refused
    with pytest.raises(index_cache.IndexCacheUnavailableError):
        with index_cache.step_scope(4, 4, 1):
            pass
    monkeypatch.setenv(ENV, "0")                          # off: nothing is imported or checked
    with index_cache.step_scope(4, 4, 1) as n:
        assert n is None


def test_the_step_scope_holds_the_memo_only_for_the_step(monkeypatch, ng):
    monkeypatch.delenv(ENV)
    with index_cache.step_scope(4, 4, 1) as n:
        cap = index_cache.capacity(4, 4, 1)
        assert n == cap and ng._UPLOAD_MEMO_SIZE == cap and index_cache.HELD["ng"] is ng
    assert ng._UPLOAD_MEMO_SIZE == 8 and index_cache.HELD["ng"] is None
