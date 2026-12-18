# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Device-resident backward indices (``E4B_BACKWARD_INDEX_CACHE=1``, ``engines/index_cache.py``).

With the flag on, ``layer_major_step`` widens grouped-nf4-gemm's value-keyed upload memo for the step, so the checkpoint
recompute and the backward take back the forward's device index tensors instead of uploading them again; when the step
ends the memo is put back to its own size. Checked here through the shipped path: a tiny transformers Qwen3-MoE loaded
by ``load_moe_4bit_streaming`` with its NF4 experts offloaded, ``enable_fast_train`` (the fused training forward and
e4b's reentrant checkpoint), ``layer_major_step`` at ``moe_group`` 1 and M, route-plan reuse and backward prefetch each
off and on:

- the backward makes NO pinned index upload with the flag on (it makes some with the flag off), and the forward makes
  the same uploads as with the flag off;
- every loss and every adapter gradient is the same bytes with the flag on as off;
- after the step the memo is its own size again and holds the keys it would have held with the flag off, so a flag-off
  step after a flag-on one makes the flag-off step's uploads (a mutant that does not trim fails this; a mutant that does
  not widen fails the first check);
- flag off never reaches the new path; a grouped-nf4-gemm without the memo, or with it turned off, refuses.

THE STAND-INS. grouped-nf4-gemm's ``nf4_qlora.fused_grouped_lora`` needs CUDA and Triton, so a CPU module of that name is
put in ``sys.modules`` (as ``tests/test_backward_prefetch.py`` does): per expert group, the NF4 expert dequantized by
bitsandbytes and an fp32 GEMM. It makes the index uploads the real one makes, through the REAL
``nf4_grouped.to_device_i32`` (grouped-nf4-gemm at e4b's pinned commit): in each forward call the route plan's
``(sizes, expert_ids)`` and the bucketed LoRA plan's three lists, and in its backward the dgrad's ``(sizes, expert_ids)``.
On a CPU the upload's device layer is stood in for (``_FakeCuda``: grouped-nf4-gemm sees a CUDA device, one stream, and a
pinned ring that hands back host tensors and counts its stages); the memo, its keys and its eviction are
grouped-nf4-gemm's own code. On CUDA nothing is stood in but ``nf4_qlora``: the ring is the real ``_PinnedRing``.
"""
import collections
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
WIDTHS = (9, 14, 6)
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

    def upload(self, seqs):
        with mock.patch.object(torch.cuda, "is_available", lambda: True), \
                mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False):
            return self.ng.to_device_i32(seqs, self.DEV)


UPLOAD = {"fn": None}


def _upload(seqs, dev):
    if dev.type == "cuda":
        return UPLOAD["ng"].to_device_i32(seqs, dev)
    return UPLOAD["fn"](seqs)


def _plans(sizes, expert_ids, dev):
    """The uploads grouped-nf4-gemm's forward call makes: the route plan's (sizes, ids) (``nf4_route._build_plan``; the
    single-block LoRA plan uploads the same integers) and the bucketed LoRA plan's (rows, ids in bucket order, starts)
    (``nf4_qlora._lora_delta_grouped_bucketed``)."""
    sizes, ids = [int(s) for s in sizes], [int(e) for e in expert_ids]
    _upload((sizes, ids), dev)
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
    def forward(ctx, a_cat, packed, absmax, sizes, expert_ids, weights_fn):
        _plans(sizes, expert_ids, a_cat.device)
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
        _upload(([int(s) for s in ctx.sizes], [int(e) for e in ctx.expert_ids]), g.device)     # the dgrad's plan
        packed, absmax = ctx.weights_fn() if ctx.weights_fn is not None else ctx.held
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
    for var in (ENV, BPF_ENV, "E4B_ROUTE_PLAN_REUSE", "E4B_CKPT_OFFLOAD", "E4B_MOE_KEEP_LAYERS", "E4B_GROUPING",
                "E4B_TRAIN_DET_GATHER", "E4B_TRAIN_DETERMINISTIC", "E4B_ABSMAX_DQ", "E4B_OFFLOAD_STATS",
                "GNF4_HOST_REUSE", "GNF4_PINNED_RING"):
        monkeypatch.delenv(var, raising=False)
    route_plan.reset_route_plan_reuse()
    index_cache.reset_index_cache_stats()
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


def _memo_keys(ng):
    return [k[:2] for k in ng._UPLOAD_MEMO]          # (lens, ints); the stream key is the same in every entry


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
    keys_off = _memo_keys(ng)
    assert off_a[2][1] > 0                               # flag off: the recompute uploads its indices again

    monkeypatch.setenv(ENV, "1")
    on = _step(model, group)
    assert on[2][1] == 0                                 # flag on: not one pinned index upload in the backward
    assert on[2][0] == off_a[2][0]                       # and the forward's uploads are the flag-off forward's
    _assert_grads(on, off_a, dev)
    cap = index_cache.capacity(N_LAYERS, M, group)
    assert index_cache.STATS["steps"] == 1 and index_cache.STATS["capacity"] == cap
    assert 0 < index_cache.STATS["trimmed"] < cap        # it held more than 8, and never reached its capacity
    assert ng._UPLOAD_MEMO_SIZE == 8 and len(ng._UPLOAD_MEMO) <= 8
    assert _memo_keys(ng) == keys_off                    # the keys a flag-off step leaves, in the same order

    monkeypatch.setenv(ENV, "0")
    off_b = _step(model, group)
    assert off_b[2] == off_a[2]                          # a flag-off step after it uploads as before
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

@pytest.mark.parametrize("value", ["0", "", "true", "yes", "2"])
def test_only_one_turns_it_on(monkeypatch, value):
    monkeypatch.setenv(ENV, value)
    assert not index_cache.requested()
    monkeypatch.setenv(ENV, " 1 ")
    assert index_cache.requested()


def test_flag_off_never_reaches_the_new_path(ckpt, monkeypatch, fake):
    ng = fake
    model = _load(ckpt)

    def boom(*a, **k):
        raise AssertionError("index_cache.held reached with the flag off")

    monkeypatch.setattr(index_cache, "held", boom)
    monkeypatch.setattr(index_cache, "capacity", boom)
    _step(model, 1)
    _step(model, M)
    assert index_cache.STATS == {"steps": 0, "capacity": 0, "trimmed": 0} and ng._UPLOAD_MEMO_SIZE == 8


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


def test_held_widens_never_narrows_and_puts_back(monkeypatch):
    stub = types.ModuleType("nf4_grouped")
    stub._UPLOAD_MEMO_SIZE, stub._UPLOAD_MEMO = 8, collections.OrderedDict()
    stub._host_reuse_enabled = lambda: True
    monkeypatch.setitem(sys.modules, "nf4_grouped", stub)
    with index_cache.held(3) as size:
        assert size == stub._UPLOAD_MEMO_SIZE == 8
    with index_cache.held(100) as size:
        assert size == stub._UPLOAD_MEMO_SIZE == 100
        for i in range(40):
            stub._UPLOAD_MEMO[i] = i
    assert stub._UPLOAD_MEMO_SIZE == 8 and list(stub._UPLOAD_MEMO) == list(range(32, 40))   # oldest dropped first
    assert index_cache.STATS == {"steps": 2, "capacity": 100, "trimmed": 32}


@pytest.mark.parametrize("layers,mb,g,want", [(48, 4, 1, 1536), (48, 4, 4, 960), (48, 4, 3, 1152), (3, 3, 1, 72)])
def test_capacity(layers, mb, g, want):
    assert index_cache.capacity(layers, mb, g) == want


def test_p140_memory_bound():
    """The docstring's bound: 1,536 entries of at most 3 x 128 int32 on P140's step at moe_group=1."""
    assert index_cache.capacity(48, 4, 1) * 3 * 128 * 4 == 2_359_296
    assert "2,359,296 B" in index_cache.__doc__

