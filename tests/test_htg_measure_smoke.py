# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane HTG's Level 2 harness, rehearsed on a CPU before its one paid run (bench/htg/, HTG-PREREG.md, #2191).

The rehearsal runs ``bench/htg/htg_run.sh`` ITSELF in a sandbox: the files the manifest template stages, copied flat
as ``tc1_drive.sh`` copies them, started with the environment ``tc1_drive.sh`` passes and nothing else. The script's
ten ``python htg_measure.py ...`` processes are real separate processes running the real ``main()``: its parser, the
real ``_load``, ``stage_capture`` / ``stage_standalone`` / ``stage_step``, and the real ``htg_reduce.py`` after them.
The shipped ``enable_hybrid_train``, ``_train_forward``, ``hybrid_train_stats``, ``ExpertsLoRA``, ``Experts4bit``,
``target_modules`` and ``placement_manifest`` run under them, on transformers' own ``Qwen3MoeForCausalLM`` (a tiny
configuration with the real model's layer, expert and top-k counts: 48, 128, 8), so the experts module is called by
the code that calls it on the box and gradient checkpointing is Hugging Face's. The arguments each process got are
the ones bash expanded from the script's ``proc`` lines, and the tests read the receipts those processes wrote.

Short rehearsals after it walk the script's other exits: placement B's capture dying (the finished rehearsal's
receipts replayed for the processes that live), placement A's capture dying, the bake or the fetch failing, a box
under the disk floor, and a grouped-nf4-gemm commit that is not the pin. Amendment 13's download is walked too: the
decoder check failing, a fetch that fails once and is retried, and the default box unchanged outside the download.

Stood in for, because a Mac has none of them (each stand-in checks its caller against the real signature it replaces):

- ``load_moe_4bit_streaming``: builds that tiny model and wraps each layer's experts as the loader's
  ``arena_train=True`` branch does (a ``meta`` ``Experts4bit`` under an ``ExpertsLoRA``, adapters in the load dtype).
  For Amendment 7's families the fetch stand-in writes the pinned ``config.json`` into the snapshot, and the loader
  stand-in builds transformers' own class for it (``OlmoeForCausalLM``, ``MixtralForCausalLM``,
  ``Qwen3_5MoeForCausalLM``) with the real layer, expert and top-k counts at tiny widths, and returns the checkpoint's
  own config beside it, as the loader returns it.
- ``enable_hybrid_tier``: attaches a tier state with the attributes ``hybrid_train`` reads, split by the manifest
  it is handed, over the tiny model's own dense expert weights.
- the kernels: dense matrices behind ``nf4_grouped`` / ``cpu_grouped``'s signatures, as
  ``tests/test_hybrid_token_gather.py`` does it (padded and batched for the DRAM bus's many groups).
- ``AutoTokenizer.from_pretrained``, ``.to("cuda")``, ``torch.cuda.*``, and ``importlib.metadata.version`` for the two
  distributions not installed here. ``torch.cuda``'s memory figures come from a table keyed by the ``gather`` and the
  grad mode of the last ``_train_forward`` call, so P4's path through the reducer is exercised and P4's verdict here
  says nothing about memory.
- on the box's side of the script: ``pip``, the model fetch, the bake, ``nproc``, ``nvidia-smi`` and GNU ``df``. The
  tripwire's own Python runs, with CUDA, the installed commits and the native kernels answered for. The fetch's own
  retry loop runs, around the ``snapshot_download`` stand-in, with ``time.sleep`` recorded instead of slept.
- for Amendment 13's decoder check: ``brotli`` and ``httpx2``. The ``httpx2`` stand-in decodes ``br`` with the call
  httpx2 2.18.1's ``BrotliDecoder.decode`` makes (``process(data, output_buffer_limit=...)``); the ``brotli`` stand-in
  takes that argument as brotli 1.2 does, or refuses it as the image's older Brotli does (``HTG_SMOKE_FAIL=brotli``).
  Against the real libraries the check is proven outside this file (#2191: the image's versions on a Mac).

Not reached from here: the real loader, tier, arena and kernels; CUDA's allocator and its run-to-run differences (the
self-pairs are exactly zero on a CPU); the 40-minute bound on a process; ``tc1_drive.sh`` itself.

This file is also the sandbox's ``python``: ``python test_htg_measure_smoke.py --box-python <arguments>``.
"""
import functools
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import time
import types
import zlib
from pathlib import Path

import pytest

if __name__ == "__main__":
    torch = None                               # the sandbox's python imports it for the calls that need it
else:
    torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
HTG = REPO / "bench" / "htg"
if __name__ == "__main__":                     # the sandbox's python starts in the run directory, not in the checkout
    sys.path.insert(0, str(REPO))

LAYERS, EXPERTS, TOP_K = 48, 128, 8            # Qwen3-30B-A3B's counts: the reducer's 48 and placement_b.json's 128
HIDDEN, INTER, HEADS, VOCAB = 16, 16, 2, 512   # the tiny part
ROUTED_EVERY = 5                               # the snapshot's routers score every fifth expert (the loader stand-in)
SNAPSHOT_SEED = 20261216
NOT_INSTALLED = ("experts4bit-qlora", "grouped-nf4-gemm")
MIB = 1 << 20
MEM_LEVEL = 20 * 1024 * MIB                    # torch.cuda.memory_allocated()
MEM_PEAK = {("rows", True): 300 * MIB, ("tokens", True): 236 * MIB,      # above the level, by (gather, grad enabled)
            ("rows", False): 200 * MIB, ("tokens", False): 136 * MIB}
MEM_JITTER, MEM_PERIOD = 4096, 7               # + MEM_JITTER * (resets so far % MEM_PERIOD): the median has work to do
E4B_SHA, RUN_NONCE = "e4b0" * 10, "5m0ke" * 8
QWEN_REV = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"                      # the script's pin of the checkpoint
BASH = shutil.which("bash") or "/bin/bash"


# --------------------------------------------------------------------------- #
# stand-in kernels: the kernels' signatures over dense per-expert matrices
# --------------------------------------------------------------------------- #

def _grouped(x, w, sizes, eids, out_dtype, transpose):
    """``y[row] = x[row] @ W[e(row)].T`` (``@ W[e(row)]`` when ``transpose``), rows sorted by group."""
    eids = eids.tolist() if torch.is_tensor(eids) else list(eids)
    sizes = [int(s) for s in sizes]
    assert len(sizes) == len(eids) and min(sizes) >= 1, "one expert id per group, no empty group"
    assert sum(sizes) == x.shape[0], "the plan's sizes must cover every row it hands the kernel"
    if len(sizes) <= 48:                       # few groups: one matmul each, as tests/test_hybrid_token_gather.py
        outs, r = [], 0
        for s, e in zip(sizes, eids):
            m = w[e].float()
            outs.append(x[r:r + s].float() @ (m if transpose else m.t()))
            r += s
        return torch.cat(outs).to(out_dtype)
    counts = torch.tensor(sizes)               # many groups (the DRAM bus's 8-row chunks): padded, one bmm
    seg = torch.repeat_interleave(torch.arange(len(sizes)), counts)
    off = torch.arange(x.shape[0]) - torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
    pad = torch.zeros(len(sizes), max(sizes), x.shape[1])
    pad[seg, off] = x.float()
    m = w.index_select(0, torch.tensor(eids, dtype=torch.long)).float()
    return torch.bmm(pad, m if transpose else m.transpose(1, 2))[seg, off].to(out_dtype)


def _kernel_modules():
    nf4 = types.ModuleType("nf4_grouped")
    cpu = types.ModuleType("cpu_grouped")

    def gemm_4bit_grouped(a_cat, B, absmax, sizes, expert_ids):
        assert a_cat.dtype == torch.bfloat16 and a_cat.is_contiguous()
        return _grouped(a_cat, B, sizes, expert_ids, torch.bfloat16, False)

    def dgrad_4bit_grouped(grad_out, B, absmax, sizes, expert_ids, config=None):
        assert grad_out.dtype == torch.bfloat16 and grad_out.is_contiguous()
        return _grouped(grad_out, B, sizes, expert_ids, torch.bfloat16, True)

    def gemv_nf4_grouped_cpu(a, packed, absmax, sizes, expert_ids, *, threads=0):
        assert a.dtype == torch.float32 and a.is_contiguous()
        assert max(sizes) <= 8, "the forward gemv takes groups of 1..8 rows"
        return _grouped(a, packed, sizes, expert_ids, torch.float32, False)

    def dgrad_nf4_grouped_cpu(g, packed, absmax, sizes, expert_ids, *, threads=0):
        assert g.dtype == torch.float32 and g.is_contiguous()
        return _grouped(g, packed, sizes, expert_ids, torch.float32, True)

    nf4.gemm_4bit_grouped, nf4.dgrad_4bit_grouped = gemm_4bit_grouped, dgrad_4bit_grouped
    cpu.gemv_nf4_grouped_cpu, cpu.dgrad_nf4_grouped_cpu = gemv_nf4_grouped_cpu, dgrad_nf4_grouped_cpu
    cpu.cpu_kernels_available = lambda: True
    return nf4, cpu


# --------------------------------------------------------------------------- #
# the tier: what hybrid_train reads off ``mod._hot_residency``
# --------------------------------------------------------------------------- #

_ARENAS = {}          # arena path -> one (gate_up, down) pair of dense stacks per layer; the loader stand-in fills it


class _SmokeTier:
    """``hot_residency._HotResidency`` + ``hybrid._HybridTier`` as far as ``hybrid_train`` reads them, with dense
    stacks where they hold packed bytes. As there, the cold stacks cover every expert that is not hot."""

    def __init__(self, mod, gate_up, down, hot_ids, dram_ids, threads):
        e = mod.num_experts
        hot = torch.as_tensor(hot_ids, dtype=torch.long).unique()
        dram = torch.as_tensor(dram_ids, dtype=torch.long).unique()
        for ids in (hot, dram):
            if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= e):
                raise ValueError(f"ids outside [0, {e})")
        if set(hot.tolist()) & set(dram.tolist()):
            raise ValueError("experts placed in BOTH vram and dram")
        cold = torch.tensor([i for i in range(e) if i not in set(hot.tolist())], dtype=torch.long)

        def local(ids):
            m = torch.full((e,), -1, dtype=torch.long)
            m[ids] = torch.arange(ids.numel())
            return m

        def mask(ids):
            m = torch.zeros(e, dtype=torch.bool)
            m[ids] = True
            return m

        self.mod, self.device, self._threads = mod, torch.device("cpu"), int(threads)
        self.shapes = tuple(mod._gate_up_shape) + tuple(mod._down_shape)
        self.has_gate, self.act_fn, self.clamp_limit = mod.has_gate, mod.act_fn, None
        self.is_hot, self.g2h = mask(hot), local(hot)
        self.is_dram, self.g2d_cpu, self.g2c_cpu = mask(dram), local(dram), local(cold)
        for tag, ids in (("h", hot), ("d", dram), ("c", cold)):
            setattr(self, f"{tag}_gu_p", gate_up.index_select(0, ids))
            setattr(self, f"{tag}_dn_p", down.index_select(0, ids))
            setattr(self, f"{tag}_gu_a", torch.zeros(ids.numel(), 1))      # absmax: the dense stand-ins ignore it
            setattr(self, f"{tag}_dn_a", torch.zeros(ids.numel(), 1))


def _real(module_name, attr):
    """The shipped object a stand-in replaces, read before anything is patched."""
    return getattr(importlib.import_module(module_name), attr)


def _fake_enable_hybrid_tier(model, arena_path, manifest, **kw):
    from experts4bit_qlora.engines import hybrid_train as ht
    from experts4bit_qlora.engines.hot_residency import target_modules
    from experts4bit_qlora.engines.placement import load_manifest
    bound = inspect.signature(_REAL["enable_hybrid_tier"]).bind(model, arena_path, manifest, **kw)
    bound.apply_defaults()
    assert Path(arena_path).is_file(), f"no arena at {arena_path!r}"
    bank = _ARENAS[str(Path(arena_path).resolve())]        # the arena the model was loaded on, or a KeyError
    m = manifest if isinstance(manifest, dict) else load_manifest(manifest)
    per_layer = {}
    for tier_name, pairs in m["tiers"].items():
        for layer, e in pairs:
            per_layer.setdefault(int(layer), {"vram": [], "dram": [], "nvme": []})[tier_name].append(int(e))
    mods = target_modules(model)
    for i, mod in enumerate(mods):
        place = per_layer.get(i, {"vram": [], "dram": [], "nvme": []})
        st = _SmokeTier(mod, *bank[i], place["vram"], place["dram"], bound.arguments["threads"])
        mod._e4b_hot_ref = mod.forward
        mod._hot_residency = st

        def _serve(hidden, top_k_index, top_k_weights, residual=None, _st=st):
            # the tier's serve path: the frozen experts, no adapter, never the training counters
            with torch.no_grad():
                out = _REAL["_train_forward"](_st, None, hidden, top_k_index, top_k_weights)
            return out if residual is None else out + residual

        mod.forward = _serve
    assert ht._gather_mode() in ("rows", "tokens")
    float(m["masses"]["vram_frac"]), float(m["masses"]["dram_frac"]), float(m["masses"]["nvme_frac"])   # its log line
    return len(mods)


# --------------------------------------------------------------------------- #
# the loader: transformers' own Qwen3-MoE, tiny, wrapped as ``arena_train=True`` wraps it
# --------------------------------------------------------------------------- #

def _fake_load_moe_4bit_streaming(*args, **kwargs):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from experts4bit_qlora import Experts4bit
    from experts4bit_qlora.lora import ExpertsLoRA
    bound = inspect.signature(_REAL["load_moe_4bit_streaming"]).bind(*args, **kwargs)
    bound.apply_defaults()
    a = bound.arguments
    assert Path(a["model_id"]).is_dir(), f"no snapshot at {a['model_id']!r}"
    assert a["device"] == "cuda" and a["quant_type"] == "nf4" and not a["offload"]
    assert a["arena"] and Path(a["arena"]).is_file(), f"this stand-in is the arena load; no arena at {a['arena']!r}"
    rng = torch.get_rng_state()                # the snapshot's bytes are not a draw from the caller's generator
    torch.manual_seed(SNAPSHOT_SEED)
    if (Path(a["model_id"]) / "config.json").is_file():   # Amendment 7: a family's snapshot holds its pinned config
        cfg, model, returned = _tiny_family_model(Path(a["model_id"]), a["dtype"])
    else:
        cfg = Qwen3MoeConfig(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=INTER, moe_intermediate_size=INTER,
                             num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=HEADS,
                             max_position_embeddings=256, num_experts=EXPERTS, num_experts_per_tok=TOP_K,
                             decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True)
        model = Qwen3MoeForCausalLM(cfg).to(a["dtype"])
        returned = cfg
    torch.set_rng_state(rng)
    n_exp = getattr(cfg, "num_local_experts", None) or cfg.num_experts
    # This snapshot's routers score every expert zero but each ROUTED_EVERY-th, so a layer routes its 8,192 rows to
    # about 26 experts in place of 128. The shipped LoRA delta is one padded bmm over the routed experts, bf16 on a
    # CPU, and its cost here is per expert: with 128 the rehearsal took five minutes. Every fifth index still puts
    # rows on each of placement B's three buses (it splits by index), which the reducer checks.
    quiet = torch.ones(n_exp, dtype=torch.bool)
    quiet[::ROUTED_EVERY] = False
    if n_exp <= 16:                            # Mixtral's 8: every expert routable, two per DRAM and NVMe bus
        quiet[:] = False
    bank = []
    for layer in model.model.layers:
        with torch.no_grad():
            layer.mlp.gate.weight[quiet] = 0
        dense = layer.mlp.experts
        bank.append((dense.gate_up_proj.detach().clone(), dense.down_proj.detach().clone()))
        experts = Experts4bit(num_experts=n_exp, hidden_dim=HIDDEN, intermediate_dim=INTER, has_gate=True,
                              activation=torch.nn.functional.silu, compute_dtype=a["dtype"],
                              quant_type=a["quant_type"], blocksize=min(a["blocksize"], HIDDEN), device="meta")
        if a["arena_train"]:
            experts = ExpertsLoRA(experts, r=a["r"], alpha=a["alpha"], dtype=a["dtype"])
        layer.mlp.experts = experts
    for name, p in model.named_parameters():
        if "lora" not in name:
            p.requires_grad_(False)            # the loader assigns every checkpoint tensor frozen
    _ARENAS[str(Path(a["arena"]).resolve())] = bank
    return model, returned


# Amendment 7's families: the box fetches the pinned revision, whose config.json is byte-identical to the fixture's
FAMILY_FIXTURES = {"allenai/OLMoE-1B-7B-0924-Instruct": "olmoe-1b-7b-0924-instruct",
                   "mistralai/Mixtral-8x7B-Instruct-v0.1": "mixtral-8x7b-instruct-v0.1",
                   "Qwen/Qwen3.6-35B-A3B": "qwen3.6-35b-a3b"}
TOPOLOGY = REPO / "tests" / "fixtures" / "topology_controls"


def _tiny_family_model(snapshot, dtype):
    """transformers' own class for the snapshot's pinned config (OLMoE, Mixtral, Qwen3.6's text tower, the class the
    loader builds), with the real layer, expert and top-k counts and the tiny widths above. Returns the tiny config,
    the model and the checkpoint's own config, which is what the loader returns beside the model."""
    from transformers import AutoConfig, AutoModelForCausalLM
    full = AutoConfig.from_pretrained(str(snapshot))           # returned untouched, as the loader returns it
    fresh = AutoConfig.from_pretrained(str(snapshot))          # a second copy, shrunk below
    cfg = getattr(fresh, "text_config", None) or fresh
    small = {"vocab_size": VOCAB, "hidden_size": HIDDEN, "num_attention_heads": HEADS, "num_key_value_heads": HEADS,
             "intermediate_size": INTER, "moe_intermediate_size": INTER, "shared_expert_intermediate_size": INTER,
             "max_position_embeddings": 256, "linear_key_head_dim": 8, "linear_value_head_dim": 8,
             "linear_num_key_heads": 2, "linear_num_value_heads": 2}
    for key, value in small.items():
        if getattr(cfg, key, None) is not None:
            setattr(cfg, key, value)
    return cfg, AutoModelForCausalLM.from_config(cfg).to(dtype), full


# --------------------------------------------------------------------------- #
# CUDA, the tokenizer, the distributions
# --------------------------------------------------------------------------- #

class _Meter:
    """``torch.cuda``'s allocator figures, from a table: the peak is that of the last ``_train_forward`` call."""

    def __init__(self):
        self.resets, self.last = 0, None

    def reset_peak_memory_stats(self, *a):
        self.resets += 1
        self.last = None

    def memory_allocated(self, *a):
        return MEM_LEVEL

    def max_memory_allocated(self, *a):
        if self.last is None:
            return MEM_LEVEL
        return MEM_LEVEL + MEM_PEAK[self.last] + MEM_JITTER * ((self.resets - 1) % MEM_PERIOD)


def _cpu_for_cuda(x):
    return "cpu" if isinstance(x, str) and x.startswith("cuda") else x


_REAL = {}


def install_fakes(mp, *, tripwire=False):
    """Everything this file stands in for, installed through one ``pytest.MonkeyPatch``. Returns the memory meter."""
    import experts4bit_qlora
    import transformers
    from experts4bit_qlora.engines import hybrid as hy
    from experts4bit_qlora.engines import hybrid_train as ht
    if not _REAL:
        _REAL.update(enable_hybrid_tier=hy.enable_hybrid_tier, _train_forward=ht._train_forward,
                     load_moe_4bit_streaming=_real("experts4bit_qlora.loader", "load_moe_4bit_streaming"),
                     version=importlib.metadata.version, to=torch.Tensor.to)
    nf4, cpu = _kernel_modules()
    mp.setitem(sys.modules, "nf4_grouped", nf4)
    mp.setitem(sys.modules, "cpu_grouped", cpu)
    mp.setattr(hy, "enable_hybrid_tier", _fake_enable_hybrid_tier)
    mp.setattr(experts4bit_qlora, "load_moe_4bit_streaming", _fake_load_moe_4bit_streaming, raising=False)
    mp.setattr(transformers.AutoTokenizer, "from_pretrained",
               lambda path, *a, **k: types.SimpleNamespace(vocab_size=VOCAB, name_or_path=str(path)))

    meter = _Meter()
    train_forward = _REAL["_train_forward"]

    @functools.wraps(train_forward)
    def metered(*args, **kwargs):              # the caller's arguments go to the shipped function untouched
        out = train_forward(*args, **kwargs)
        bound = inspect.signature(train_forward).bind(*args, **kwargs)
        bound.apply_defaults()
        meter.last = (bound.arguments["gather"], torch.is_grad_enabled())
        return out

    mp.setattr(ht, "_train_forward", metered)
    for name in ("reset_peak_memory_stats", "memory_allocated", "max_memory_allocated"):
        mp.setattr(torch.cuda, name, getattr(meter, name))
    mp.setattr(torch.cuda, "synchronize", lambda *a: None)
    mp.setattr(torch.cuda, "get_device_name", lambda *a: "a CPU standing in for cuda:0")

    def to(self, *args, **kwargs):
        if "device" in kwargs:
            kwargs["device"] = _cpu_for_cuda(kwargs["device"])
        return _REAL["to"](self, *[_cpu_for_cuda(x) for x in args], **kwargs)

    mp.setattr(torch.Tensor, "to", to)
    mp.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)

    def version(name):
        try:
            return _REAL["version"](name)
        except importlib.metadata.PackageNotFoundError:
            if name in NOT_INSTALLED:
                return "0+not.installed.here"
            raise

    mp.setattr(importlib.metadata, "version", version)

    if tripwire:                               # what only the box can answer: CUDA, the installed commits, the kernels
        pins = {"experts4bit-qlora": os.environ["E4B_SHA"], "grouped-nf4-gemm": os.environ["GNF4_SHA"]}
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 0))
        distribution = importlib.metadata.distribution

        def pinned(name):                      # pip's record of the commit it installed; another name is the real one
            if name not in pins:
                return distribution(name)
            try:
                installed = distribution(name).version
            except importlib.metadata.PackageNotFoundError:
                installed = "0+not.installed.here"
            return types.SimpleNamespace(version=installed, read_text=lambda fn: json.dumps(
                {"vcs_info": {"commit_id": pins[name]}}) if fn == "direct_url.json" else None)

        mp.setattr(importlib.metadata, "distribution", pinned)
        bake = types.ModuleType("nvme_bake_nf4")
        bake.bake_nf4 = lambda snapshot, out, **kw: None
        mp.setitem(sys.modules, "nvme_bake_nf4", bake)
    return meter


# --------------------------------------------------------------------------- #
# Amendment 13: ``brotli`` and ``httpx2`` for the download's decoder check
# --------------------------------------------------------------------------- #

BROTLI_NEW, BROTLI_OLD = "1.2.1", "1.1.0"      # what brotli>=1.2.0 installs today; the image's build is older than 1.2
HTTPX2_VERSION = "2.18.1"                      # the image's
DECODE_CHUNK = 2**20                           # httpx2 2.18.1's MAX_DECODE_CHUNK_SIZE (_decoders.py:53)


def _decoder_modules(old):
    """A ``brotli`` (1.2's ``process`` signature, or the older one that takes no keyword arguments) and an ``httpx2``
    whose ``Response.read()`` decodes ``br`` as httpx2 2.18.1's ``BrotliDecoder.decode`` does (_decoders.py:185-197).
    The compressed form is zlib behind a marker: what these stand for is the call, not the codec."""
    brotli = types.ModuleType("brotli")
    brotli.error = type("error", (Exception,), {})
    brotli.compress = lambda data, **kw: b"BR\0" + zlib.compress(bytes(data))

    class Decompressor:
        def __init__(self):
            self._z, self._out, self._seen = zlib.decompressobj(), b"", False

        def _feed(self, data):
            if data:
                if not self._seen:
                    if not data.startswith(b"BR\0"):
                        raise brotli.error("not a br stream")
                    data, self._seen = data[3:], True
                self._out += self._z.decompress(data)

        def process(self, *args, **kwargs):
            if old:                                # Brotli before 1.2: positional only, as its C method is
                if kwargs:
                    raise TypeError("process() takes no keyword arguments")
                self._feed(*args)
                out, self._out = self._out, b""
                return out
            (data,) = args                         # 1.2: process(data, output_buffer_limit=...)
            limit = kwargs.pop("output_buffer_limit", None)
            assert not kwargs, kwargs
            self._feed(data)
            n = len(self._out) if limit is None else limit
            out, self._out = self._out[:n], self._out[n:]
            return out

    brotli.Decompressor = Decompressor
    httpx2 = types.ModuleType("httpx2")

    class Response:
        def __init__(self, status_code, *, headers=None, content=b""):
            self.status_code, self.headers, self._raw = status_code, dict(headers or {}), bytes(content)

        def read(self):
            if self.headers.get("Content-Encoding") != "br":
                return self._raw
            d, limit, pieces = brotli.Decompressor(), DECODE_CHUNK // 2, []
            piece = d.process(self._raw, output_buffer_limit=limit)            # _decoders.py:192
            while piece:
                pieces.append(piece)
                piece = d.process(b"", output_buffer_limit=limit)              # _decoders.py:195
            return b"".join(pieces)

    httpx2.Response = Response
    return brotli, httpx2


def _fetch_events(run):
    """What the fetch's own Python did, in order: each ``snapshot_download`` attempt and each ``time.sleep``."""
    path = run.root / "fetch_events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


# --------------------------------------------------------------------------- #
# the sandbox's ``python``
# --------------------------------------------------------------------------- #

def _box_python(argv):
    """One ``python ...`` call of htg_run.sh. Every call is logged; a call this file has not seen exits 97."""
    with open(os.environ["HTG_SMOKE_LOG"], "a") as f:
        f.write(json.dumps({"argv": argv, "gather": os.environ.get("E4B_HYBRID_TRAIN_GATHER"),
                            "cwd": os.getcwd(), "seen_e4b_sha": os.environ.get("E4B_SHA")}) + "\n")
    mp = pytest.MonkeyPatch()
    if argv[:3] == ["-m", "pip", "install"]:
        return 0
    if argv[0] == "htg_measure.py" and os.environ.get("HTG_SMOKE_REPLAY"):
        # the failure rehearsal: a finished rehearsal's receipts stand for the processes, but for the one that dies
        out = argv[argv.index("--out") + 1]
        if Path(out).stem == os.environ.get("HTG_SMOKE_FAIL"):
            print("RuntimeError: the smoke test's injected failure", file=sys.stderr)
            return 1
        shutil.copy(Path(os.environ["HTG_SMOKE_REPLAY"]) / out, out)
        print("HTG_RECEIPT replayed " + out)
        return 0
    if argv == ["-"] or argv[0] == "htg_measure.py":
        globals()["torch"] = importlib.import_module("torch")
    if argv == ["-"]:                          # the tripwire, from the script's here-document
        install_fakes(mp, tripwire=True)
        exec(compile(sys.stdin.read(), "<htg_run.sh tripwire>", "exec"), {"__name__": "__main__"})
        return 0
    if argv[0] == "-c" and "httpx2" in argv[1]:   # Amendment 13's decoder check, between the tripwire and the fetch
        old = os.environ.get("HTG_SMOKE_FAIL") == "brotli"
        brotli, httpx2 = _decoder_modules(old)
        mp.setitem(sys.modules, "brotli", brotli)
        mp.setitem(sys.modules, "httpx2", httpx2)
        stand = {"brotli": BROTLI_OLD if old else BROTLI_NEW, "httpx2": HTTPX2_VERSION}
        real_version = importlib.metadata.version

        def version(name):
            if name.lower() in stand:
                return stand[name.lower()]
            try:
                return real_version(name)
            except importlib.metadata.PackageNotFoundError:
                return "0+not.installed.here"

        mp.setattr(importlib.metadata, "version", version)
        exec(compile(argv[1], "<htg_run.sh decoder check>", "exec"), {"__name__": "__main__"})
        return 0
    if argv[0] == "-c" and "snapshot_download" in argv[1]:
        real = _real("huggingface_hub", "snapshot_download")
        attempts = []

        def note(**event):                     # the fetch's own retry loop runs: its attempts and pauses are recorded
            with open(Path(os.environ["HTG_SMOKE_LOG"]).with_name("fetch_events.jsonl"), "a") as f:
                f.write(json.dumps({"pid": os.getpid(), **event}) + "\n")

        def snapshot_download(*a, **k):
            inspect.signature(real).bind(*a, **k)
            attempts.append(len(attempts) + 1)
            note(attempt=attempts[-1])
            fails = int(os.environ.get("HTG_SMOKE_FETCH_FAILS", 0))          # the first `fails` attempts fail
            if os.environ.get("HTG_SMOKE_FAIL") == "fetch" or attempts[-1] <= fails:
                raise RuntimeError("the smoke test's injected failure")
            assert k.get("revision") and k.get("allow_patterns"), "the fetch is pinned and filtered"
            snap = Path(os.environ["HTG_SMOKE_SNAP"]) / a[0].replace("/", "--") / "snapshots" / k["revision"]
            snap.mkdir(parents=True)
            if a[0] in FAMILY_FIXTURES:            # Amendment 7: the revision the fixture's config was read at
                pin = json.loads((TOPOLOGY / "SOURCES.json").read_text())[FAMILY_FIXTURES[a[0]]]
                assert (pin["repo"], pin["revision"]) == (a[0], k["revision"]), "the fetch is not the pinned revision"
                shutil.copy(TOPOLOGY / FAMILY_FIXTURES[a[0]] / "config.json", snap / "config.json")
            return str(snap)

        mp.setattr(sys.modules["huggingface_hub"], "snapshot_download", snapshot_download)
        mp.setattr(time, "sleep", lambda seconds: note(sleep=seconds))
        exec(compile(argv[1], "<htg_run.sh fetch>", "exec"), {"__name__": "__main__"})
        return 0
    if argv[0] == "-c" and "bake_nf4" in argv[1]:
        def bake_nf4(snapshot, out, **kw):
            assert Path(snapshot).is_dir(), f"bake: no snapshot at {snapshot!r}"
            if os.environ.get("HTG_SMOKE_FAIL") == "bake":
                raise RuntimeError("the smoke test's injected failure")
            Path(out).write_bytes(b"not an arena: the smoke test's expert weights live in the loader stand-in\n")
            Path(out + ".index.json").write_text("{}\n")
            print(f"bake_nf4 stand-in wrote {out}")

        bake = types.ModuleType("nvme_bake_nf4")
        bake.bake_nf4 = bake_nf4
        mp.setitem(sys.modules, "nvme_bake_nf4", bake)
        exec(compile(argv[1], "<htg_run.sh bake>", "exec"), {"__name__": "__main__"})
        return 0
    if argv[0] == "htg_family.py":            # Amendment 7's reader, before the install: pure Python, run as it is
        sys.argv = list(argv)
        try:
            runpy.run_path(argv[0], run_name="__main__")
        except SystemExit as exc:
            return exc.code if isinstance(exc.code, int) else 1
        return 0
    if argv[0] in ("htg_measure.py", "htg_reduce.py"):
        if argv[0] == "htg_measure.py":
            install_fakes(mp)
        sys.argv = list(argv)
        try:
            runpy.run_path(argv[0], run_name="__main__")           # as `python htg_measure.py ...` runs it
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
        return 0
    print(f"smoke: htg_run.sh called python in a way this test has not seen: {argv!r}", file=sys.stderr)
    return 97


# --------------------------------------------------------------------------- #
# the sandbox: what tc1_drive.sh stages, where it stages it, started as it starts it
# --------------------------------------------------------------------------- #

def _template_command(template=None):
    """The launch command of bench/htg/htg_manifest_template.json (or another template) as {NAME: value} plus the
    driver it runs."""
    words = shlex.split(json.loads(Path(template or HTG / "htg_manifest_template.json").read_text())["command"])
    env = dict(w.split("=", 1) for w in words if re.match(r"^[A-Z0-9_]+=", w))
    return env, [w for w in words if not re.match(r"^[A-Z0-9_]+=", w)]


def _stage(root, template=None, **more_env):
    """<root>/tc1 as tc1_drive.sh leaves /root/tc1 before it starts the runner, and the shims on the sandbox's PATH."""
    env, driver = _template_command(template)
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"], driver
    w = root / "tc1"
    for d in (w / "logs", w / "data", root / "bin", root / "hub"):         # tc1_drive: mkdir -p $W/logs $W/data
        d.mkdir(parents=True)
    staged = env["TC1_EXTRA_STAGE"].split()
    assert f"bench/htg/{env['TC1_RUNNER']}" in staged, "tc1_drive refuses a runner that is not a staged file"
    for rel in staged:
        shutil.copy(REPO / rel, w / Path(rel).name)                        # scp $STAGE root@box:$W/ is flat
    runner = w / env["TC1_RUNNER"]
    text = runner.read_text()
    assert text.count("W=/root/tc1;") == 1, "the script works in tc1_drive's /root/tc1"
    assert " " not in str(root)
    runner.write_text(text.replace("/root/", f"{root}/"))                  # the box's /root is the sandbox
    me = shlex.quote(str(Path(__file__).resolve()))
    shims = {"python": f'exec {shlex.quote(sys.executable)} {me} --box-python "$@"',
             "nproc": "echo 32", "pip": "exit 0", "git": "exit 0", "lscpu": "echo 'Model name: a Mac'",
             "df": 'case "$*" in *--output=avail*) echo Avail; echo "${HTG_SMOKE_FREE_GB:-500}G";; '
                   '*) echo "sandbox 500G 100G 400G 20% /root";; esac',
             "nvidia-smi": "echo 'a CPU standing in for cuda:0, 0 MiB, 0, 0, 0'"}
    for name, body in shims.items():
        (root / "bin" / name).write_text(f"#!/bin/sh\n{body}\n")
        (root / "bin" / name).chmod(0o755)
    box_env = {"PATH": f"{root / 'bin'}:/usr/bin:/bin", "HOME": str(root),
               "TC1_BOX": env["TC1_BOX"], "TC1_RUN_ID": "htg-smoke", "TC1_RUN_NONCE": RUN_NONCE,
               "TC1_DEADLINE_EPOCH": "0", "TC1_INSTANCE_ID": "0",
               "E4B_SHA": E4B_SHA, "GNF4_SHA": env["GNF4_SHA"],                # tc1_drive's $PASS, and no more
               "HTG_SMOKE_LOG": str(root / "python_calls.jsonl"), "HTG_SMOKE_SNAP": str(root / "hub"), **more_env}
    return w, runner, box_env


def _large_files(root):
    return [str(p.relative_to(root)) for p in root.rglob("*") if p.suffix in (".pt", ".nf4") or "arena" in p.name]


def _calls(root):
    log = root / "python_calls.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _measured(run):
    """The tags of the htg_measure.py processes a rehearsal started, in order."""
    return [Path(c["argv"][c["argv"].index("--out") + 1]).stem for c in run.calls if c["argv"][0] == "htg_measure.py"]


def _exit_files(run, code):
    w = run.w
    assert run.rc == code, f"htg_run.sh exited {run.rc}, not {code}{_evidence(w)}"
    assert (w / f"TC1_EXIT_CODE.{RUN_NONCE}").read_text().strip() == str(code)
    assert (w / f"TC1_SUCCESS.{RUN_NONCE}").exists() == (code == 0) and (w / f"TP_DONE.{RUN_NONCE}").exists()
    return (w / "summary.txt").read_text()


def _evidence(w):
    logs = "".join(f"\n--- logs/{p.name} (tail)\n" + "\n".join(p.read_text(errors="replace").splitlines()[-12:])
                   for p in sorted((w / "logs").glob("*.log")))
    summary = (w / "summary.txt").read_text() if (w / "summary.txt").exists() else "(no summary.txt)"
    outer = (w / "outer.log").read_text()[-3000:] if (w / "outer.log").exists() else ""
    return f"\n--- summary.txt\n{summary}\n--- outer.log (tail)\n{outer}{logs}"


def _rehearse(root, template=None, **more_env):
    w, runner, env = _stage(root, template, **more_env)
    with open(w / "outer.log", "w") as outer:                              # nohup env $PASS bash $RUNNER > outer.log
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=900)
    return types.SimpleNamespace(root=root, w=w, rc=done.returncode, calls=_calls(root), env=env)


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    """One rehearsal of the whole box side, shared by the tests that read what it left."""
    pytest.importorskip("transformers")
    return _rehearse(tmp_path_factory.mktemp("htg_box"))


def _measure_module(name="htg_measure"):
    spec = importlib.util.spec_from_file_location(name, HTG / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- #
# the script
# --------------------------------------------------------------------------- #

def test_the_box_script_is_valid_bash():
    done = subprocess.run([BASH, "-n", str(HTG / "htg_run.sh")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_rehearsal_finishes_as_a_finished_box_does(box):
    w = box.w
    summary = _exit_files(box, 0)
    assert (w / "TC1_RUN_NONCE").read_text().strip() == RUN_NONCE
    assert "htg tripwire OK" in summary and "HTG done: 8 of 8 measurement receipts" in summary, summary
    for line in summary.splitlines():
        if re.match(r"^(capture|standalone|step)_\S+ rc=", line) or line.startswith(("bake rc=", "reduce rc=")):
            assert " rc=0 " in line + " ", line
    assert not _large_files(box.root), f"left for tc1_drive's final copy, or on the box: {_large_files(box.root)}"
    for log in sorted((w / "logs").glob("*.log")):
        assert "Traceback" not in log.read_text(errors="replace"), f"{log.name}{_evidence(w)}"
    assert sorted(p.name for p in (w / "receipts").glob("*.json")) == sorted(
        [f"capture_{pl}.json" for pl in "AB"] + [f"standalone_{pl}_{arm}.json" for pl in "AB" for arm in "RT"]
        + [f"step_{arm}_{d}.json" for arm in "RT" for d in (1, 2)])
    unseen = [c["argv"] for c in box.calls if c["argv"][0] not in ("-m", "-", "-c", "htg_measure.py", "htg_reduce.py")]
    assert not unseen, unseen


def test_every_measure_call_parses_and_they_come_in_the_registered_order(box):
    """Each `proc ...` line of htg_run.sh, as bash expanded it, through htg_measure's own argument parser."""
    hm = _measure_module()
    calls = [c for c in box.calls if c["argv"][0] == "htg_measure.py"]
    got = []
    for c in calls:
        args = hm._parser().parse_args(c["argv"][1:])                      # argparse exits on what it cannot read
        assert c["gather"] == hm.ARM_FLAG[args.arm], f"the process's flag {c['gather']!r} is not arm {args.arm}'s"
        assert c["cwd"] == str(box.w.resolve()) or Path(c["cwd"]).resolve() == box.w.resolve()
        assert args.captures == "captures" and args.threads == 16 and Path(args.snap).name == QWEN_REV
        want_out = {"capture": f"captures/capture_{args.placement}.json",
                    "standalone": f"receipts/standalone_{args.placement}_{args.arm}.json",
                    "step": f"receipts/step_{args.arm}_{args.draw}.json"}[args.stage]
        assert args.out == want_out
        got.append((args.stage, args.placement, args.arm, args.draw if args.stage == "step" else 0))
    assert got == [("capture", "A", "R", 0), ("standalone", "A", "R", 0), ("standalone", "A", "T", 0),
                   ("capture", "B", "R", 0), ("standalone", "B", "R", 0), ("standalone", "B", "T", 0),
                   ("step", "A", "R", 1), ("step", "A", "T", 1), ("step", "A", "R", 2), ("step", "A", "T", 2)]
    for c in calls:            # tc1_drive copies /root/tc1 back at every new summary line, not only at the end
        arena = (Path(c["cwd"]) / hm._parser().parse_args(c["argv"][1:]).arena).resolve()
        assert box.w.resolve() not in arena.parents, f"the arena {arena} is inside the directory the driver copies"
    pip = next(c["argv"] for c in box.calls if c["argv"][:3] == ["-m", "pip", "install"])
    assert f"git+https://github.com/pjordanandrsn/experts4bit-qlora.git@{E4B_SHA}" in pip
    assert f"git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@{box.env['GNF4_SHA']}" in pip


# --------------------------------------------------------------------------- #
# the receipts and the reducer
# --------------------------------------------------------------------------- #

def _receipt(box, name):
    path = box.w / "receipts" / name
    assert path.exists(), f"no {name}{_evidence(box.w)}"
    return json.loads(path.read_text())


def test_every_receipt_binds_and_says_what_ran(box):
    hm = _measure_module()
    for name in sorted(p.name for p in (box.w / "receipts").glob("*.json")):
        rec = _receipt(box, name)
        arm = rec["arm"]
        assert rec["schema"] == "htg-proc/1" and rec["flag_at_enable"] == hm.ARM_FLAG[arm], name
        assert rec["stats_gather"] == [hm.ARM_FLAG[arm]] and rec["enable_count"] == rec["n_layers"] == LAYERS, name
        assert len(rec["counters"]) == LAYERS and len(rec["manifest_sha256"]) == 64, name
        assert rec["versions"]["e4b_sha"] == E4B_SHA and rec["versions"]["gnf4_sha"] == box.env["GNF4_SHA"], name
        assert rec["fixture"] == {"batch": 8, "seq": 128, "seed": 1689}, name
        calls = [c for c, _tok in rec["counters"]]
        tokens = [t for _c, t in rec["counters"]]
        assert tokens == (calls if arm == "T" else [0] * LAYERS), name
        if rec["stage"] == "capture":
            assert calls == [0] * LAYERS, "the capture's forward is the serve path: B is zero and no grad"
            assert sorted(rec["captures"]) == ["0", str(LAYERS - 1)]
            for cap in rec["captures"].values():
                shape = (cap["tokens"], cap["k"], cap["hidden"], cap["dtype"])
                assert shape == (8 * 128, TOP_K, HIDDEN, "torch.bfloat16")
        elif rec["stage"] == "standalone":
            assert [i for i, c in enumerate(calls) if c] == [0, LAYERS - 1] == rec["measured_layers"], name
            assert rec["captures_ok"] is True
        else:
            assert min(calls) > 0 and len(rec["losses"]) == len(rec["step_s"]) == hm.STEPS, name
            assert rec["peak_allocated_bytes"] == MEM_LEVEL + MEM_PEAK[(hm.ARM_FLAG[arm], True)]
            ts = sorted(rec["step_s"])
            assert rec["median_step_s"] == (ts[len(ts) // 2 - 1] + ts[len(ts) // 2]) / 2, name
        assert ("gradient_checkpointing" in rec) == (rec["stage"] == "step"), name


def test_the_standalone_cells_hold_what_the_stand_ins_gave_them(box):
    hm = _measure_module()
    n = hm.M3_CALLS + hm.M3_DISCARD

    def median(loop, key):                     # the meter's jitter, through the harness's discard and its median
        kept = sorted(MEM_PEAK[key] + MEM_JITTER * ((loop * n + i) % MEM_PERIOD) for i in range(hm.M3_DISCARD, n))
        return (kept[len(kept) // 2 - 1] + kept[len(kept) // 2]) // 2

    for pl in "AB":
        r, t = _receipt(box, f"standalone_{pl}_R.json"), _receipt(box, f"standalone_{pl}_T.json")
        assert r["scale"] == t["scale"] and r["scale"]["reached"] and r["scale"]["scale"] in hm.SCALES
        assert all(v >= hm.SHARE_MIN for v in r["scale"]["tried"][-1]["shares"].values())
        for j, la in enumerate(("0", str(LAYERS - 1))):
            cr, ct = r["cells"][la], t["cells"][la]
            assert sum(cr["bus_rows"].values()) == 8 * 128 * TOP_K
            assert len(cr["a_sha256"]) == 64 and cr["a_sha256"] == ct["a_sha256"], "both arms held the same A"
            assert cr["b_base_sha256"] == ct["b_base_sha256"] != cr["a_sha256"]
            assert set(cr["bus_rows"]) == ({"hot", "cold", "dram"} if pl == "B" else {"hot"})
            assert len(cr["m1"]) == 2 and len(ct["m1"]) == 1
            assert len(cr["m2_adapter_sha256"]) == 3 and len(ct["m2_adapter_sha256"]) == 2
            assert cr["m2_self_pair"] == 0.0 == ct["m2_self_pair"], "a CPU repeats itself"
            assert cr["m2_input_grad_norm"] > 0 and 0 < ct["m2_ratio"] < 1
            for arm, cell in (("R", cr), ("T", ct)):
                for loop, (key, grad) in enumerate((("m3_grad_bytes", True), ("m3_no_grad_bytes", False))):
                    got = cell[key]
                    assert got["calls"] == hm.M3_CALLS
                    assert got["median"] == median(2 * j + loop, (hm.ARM_FLAG[arm], grad))
                    assert got["min"] < got["median"] < got["max"]


def test_the_reducer_reads_the_receipts_and_the_verdicts_are_the_expected_ones(box):
    hr = _measure_module("htg_reduce")
    standalone, steps = hr.load_run(box.w)
    assert sorted(standalone) == [(pl, arm) for pl in "AB" for arm in "RT"]
    assert sorted(steps) == [(arm, d) for arm in "RT" for d in (1, 2)]
    doc = hr.reduce_run(standalone, steps)
    assert doc["run_void"] == [], doc["run_void"]
    assert len(doc["cells"]["P1"]) == 8 and len(doc["cells"]["P2"]) == 16 and len(doc["cells"]["P3"]) == 4
    assert set(doc["cells"]["P4"]) == {"A/L0"} and set(doc["cells"]["P5"]) == {"A"}
    # P1, P2: the shipped forward and adapter gradients are byte-equal between the arms (Level 1's claim, here through
    # the harness's own hashing). P3: the same input gradient but for its fold, far inside 1e-2 on this model.
    # P4: HELD because the meter's table says 64 MiB. P5: two arms a rounding apart for eight steps at lr 1e-4.
    assert doc["verdicts"] == {p: "HELD" for p in ("P1", "P2", "P3", "P4", "P5")}, doc
    assert doc["licence"].startswith("tokens may be proposed")
    assert json.loads((box.w / "htg_verdict.json").read_text()) == doc      # what the script's own reducer call wrote
    assert hr.N_STEPS == _measure_module().STEPS, "the reducer asks each draw for the losses the harness writes"
    assert standalone[("A", "R")]["versions"] == steps[("T", 2)]["versions"], "one versions block, ten processes"
    r1, r2 = steps[("R", 1)]["losses"], steps[("R", 2)]["losses"]
    assert max(abs(a - b) for a, b in zip(r1, r2)) < 1e-4 and r1[0] > r1[-1] > 0, "the draws agree and the loss falls"


def test_a_failed_placement_b_does_not_stop_placement_a_or_m4_and_voids_only_what_it_measured(box, tmp_path):
    """Amendment 1: placement B's capture dies. Placement A and M4 still run and the box says 11 (fewer than eight
    receipts). The reducer VOIDs what placement B would have measured: its cells of P1, P2 and P3 are missing, and a
    prediction takes its worst cell, so those three are VOID. P4 is placement A's alone and P5 is M4's, and their
    processes bind, so they keep the verdicts the finished rehearsal gave them."""
    assert box.rc == 0, "needs the finished rehearsal's receipts"
    bad = _rehearse(tmp_path, HTG_SMOKE_REPLAY=str(box.w), HTG_SMOKE_FAIL="capture_B")
    summary = _exit_files(bad, 11)
    assert "capture_B rc=1 " in summary and "HTG done: 6 of 8 measurement receipts" in summary, summary
    assert _measured(bad) == ["capture_A", "standalone_A_R", "standalone_A_T", "capture_B",
                              "step_R_1", "step_T_1", "step_R_2", "step_T_2"]
    doc = json.loads((bad.w / "htg_verdict.json").read_text())
    assert doc["run_void"] == ["standalone B: a receipt is missing"]
    assert doc["verdicts"] == {"P1": "VOID", "P2": "VOID", "P3": "VOID", "P4": "HELD", "P5": "HELD"}
    for p in ("P1", "P2", "P3"):
        assert doc["cells"][p].pop("B/missing") == "VOID" and set(doc["cells"][p].values()) == {"HELD"}
        assert all(key.startswith("A/") for key in doc["cells"][p])
    assert doc["licence"].startswith("nothing is licensed")
    assert not _large_files(bad.root)


def test_a_failed_first_capture_stops_the_box(tmp_path):
    """Amendment 1: placement A's capture is the first real load; nothing after it runs, and the box says 32."""
    bad = _rehearse(tmp_path, HTG_SMOKE_REPLAY=str(tmp_path / "nothing-is-replayed"), HTG_SMOKE_FAIL="capture_A")
    summary = _exit_files(bad, 32)
    assert "capture_A rc=1 " in summary and "CAPTURE A FAILED: stopping" in summary, summary
    assert _measured(bad) == ["capture_A"] and not (bad.w / "htg_verdict.json").exists()
    assert not any(c["argv"][0] == "htg_reduce.py" for c in bad.calls)
    assert not _large_files(bad.root)


def test_a_failed_bake_is_not_a_host_code(tmp_path):
    """31, which the driver reports as 26: 13 would tell the launcher the machine's disk is at fault."""
    bad = _rehearse(tmp_path, HTG_SMOKE_FAIL="bake")
    summary = _exit_files(bad, 31)
    assert "bake rc=1 " in summary and _measured(bad) == [], summary
    assert not _large_files(bad.root)


def test_a_grouped_nf4_gemm_commit_other_than_the_pin_is_refused_before_anything_is_installed(tmp_path):
    """Amendment 2. tc1_drive.sh fills an unset GNF4_SHA with its own default; the tripwire alone would let it by."""
    script = (HTG / "htg_run.sh").read_text()
    pin = re.search(r"^GNF4_PIN=([0-9a-f]{40})$", script, re.M).group(1)
    assert _template_command()[0]["GNF4_SHA"] == pin
    for amendment in ("HTG-PREREG-AMENDMENT-1.md", "HTG-PREREG-AMENDMENT-2.md"):
        assert pin in (HTG / amendment).read_text(), amendment
    drive_default = re.search(r"^GNF4_SHA=\$\{GNF4_SHA:-([0-9a-f]{40})\}$",
                              (REPO / "bench" / "tc1" / "tc1_drive.sh").read_text(), re.M).group(1)
    assert drive_default != pin
    bad = _rehearse(tmp_path, GNF4_SHA=drive_default)
    summary = _exit_files(bad, 9)
    assert f"PIN REFUSED: GNF4_SHA={drive_default}" in summary and bad.calls == [], summary
    assert not _large_files(bad.root)


def test_a_box_under_the_disk_floor_is_refused_before_anything_is_installed(tmp_path):
    template = json.loads((HTG / "htg_manifest_template.json").read_text())
    floor = int(re.search(r"^MIN_DISK_GB=(\d+)$", (HTG / "htg_run.sh").read_text(), re.M).group(1))
    assert template["lane_record"]["min_disk_gb"] == floor
    bad = _rehearse(tmp_path, HTG_SMOKE_FREE_GB=str(floor - 1))
    summary = _exit_files(bad, 13)
    assert f"BOX REFUSED: {floor - 1} GB free" in summary and bad.calls == [], summary
    assert not _large_files(bad.root)


def test_a_failed_fetch_leaves_nothing_behind(tmp_path):
    bad = _rehearse(tmp_path, HTG_SMOKE_FAIL="fetch")
    summary = _exit_files(bad, 10)
    assert "qwen3: FETCH FAILED" in summary and _measured(bad) == [], summary
    assert not _large_files(bad.root), "finish removes the arena's directory on every exit"


# --------------------------------------------------------------------------- #
# Amendment 13: the download's decoder, its check, and the fetch's retry
# --------------------------------------------------------------------------- #

DOWNLOAD_START = "# ---- the model download (Amendment 13, #2191)"
DOWNLOAD_END = "# ---- end of the model download ----\n"
# sha256 of Amendment 7's htg_run.sh (d7e68dce, unchanged through f45dace4) without its lines 93-100, the download
A7_OUTSIDE_THE_DOWNLOAD = "e8478cca2dc82297240ef4da5ffd355484d185576095f83cea76920179dfa328"
BROTLI_INSTALL = ["-m", "pip", "install", "-q", "--no-input", "--prefer-binary", "brotli>=1.2.0"]


def _kind(argv):
    """A name for each ``python ...`` call of htg_run.sh."""
    if argv[:3] == ["-m", "pip", "install"]:
        return "brotli install" if argv == BROTLI_INSTALL else "install"
    if argv == ["-"]:
        return "tripwire"
    if argv[0] == "-c":
        for token, kind in (("httpx2", "decoder check"), ("snapshot_download", "fetch"), ("bake_nf4", "bake")):
            if token in argv[1]:
                return kind
    return {"htg_measure.py": "measure", "htg_reduce.py": "reduce", "htg_family.py": "family"}.get(argv[0], repr(argv))


def test_amendment_13_changes_the_script_only_between_its_markers():
    """Outside the marked download, htg_run.sh is Amendment 7's kit byte for byte; inside, nothing is measured."""
    text = (HTG / "htg_run.sh").read_text()
    assert text.count(DOWNLOAD_START) == 1 and text.count(DOWNLOAD_END) == 1
    head, rest = text.split(DOWNLOAD_START, 1)
    region, tail = rest.split(DOWNLOAD_END, 1)
    assert hashlib.sha256((head + tail).encode()).hexdigest() == A7_OUTSIDE_THE_DOWNLOAD
    assert " ".join(f'"{a}"' if ">" in a else a for a in BROTLI_INSTALL) in region
    assert "for attempt in (1, 2, 3):" in region and "time.sleep(30)" in region and "alarm 3600" in region
    for word in ("htg_measure", "htg_reduce", "bake_nf4", "E4B_HYBRID_TRAIN_GATHER", "HTG_BATCH", "placement"):
        assert word not in region, word


def test_the_default_box_makes_the_same_calls_with_the_fix_installed_and_checked_before_the_fetch(box):
    """Qwen3-30B-A3B, no family file: Amendment 7's install line and calls, plus the brotli install and the decoder
    check after the tripwire and before the fetch; the fetch is one attempt; the summary names the versions."""
    argv = [c["argv"] for c in box.calls]
    kinds = [_kind(a) for a in argv]
    assert kinds[:6] == ["install", "tripwire", "brotli install", "decoder check", "fetch", "bake"], kinds
    assert [k for k in kinds if k not in ("brotli install", "decoder check", "fetch")] == \
        ["install", "tripwire", "bake"] + ["measure"] * 10 + ["reduce"], "outside the download, Amendment 7's calls"
    assert argv[0] == ["-m", "pip", "install", "-q", "--no-input", "--prefer-binary",
                       f"git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@{box.env['GNF4_SHA']}",
                       f"git+https://github.com/pjordanandrsn/experts4bit-qlora.git@{E4B_SHA}",
                       "transformers==5.18.0", "bitsandbytes==0.50.2", "accelerate", "safetensors",
                       "huggingface_hub>=0.23", "sentencepiece"], "Amendment 7's install line, unchanged"
    assert argv[2] == BROTLI_INSTALL
    assert "snapshot_download('Qwen/Qwen3-30B-A3B', revision='ad44e777bcd18fa416d9da3bd8f70d33ebb85d39'" in argv[4][1]
    lines = (box.w / "summary.txt").read_text().splitlines()
    check = [i for i, line in enumerate(lines) if line.startswith("fetch decoder OK: ")]
    fetched = [i for i, line in enumerate(lines) if re.fullmatch(r"qwen3: fetched .+ on attempt 1 of 3", line)]
    assert len(check) == 1 and len(fetched) == 1 and check[0] < fetched[0], lines
    assert lines[check[0]].startswith(f"fetch decoder OK: brotli {BROTLI_NEW} httpx2 {HTTPX2_VERSION} huggingface_hub ")
    assert [e.get("attempt") for e in _fetch_events(box)] == [1], "one attempt, no pause"
    assert "htg fetch: attempt" not in (box.w / "logs" / "fetch_qwen3.log").read_text()


def test_a_fetch_that_fails_once_is_retried_in_the_same_process_and_the_box_goes_on(tmp_path):
    """The first attempt fails; the second, 30 s later in the same process under the same alarm, fetches, and the
    bake runs on its snapshot (made to fail here, 31, so the rehearsal stops before the ten processes)."""
    run = _rehearse(tmp_path, HTG_SMOKE_FETCH_FAILS="1", HTG_SMOKE_FAIL="bake")
    summary = _exit_files(run, 31)
    assert re.search(r"^qwen3: fetched .+ on attempt 2 of 3$", summary, re.M) and "bake rc=1 " in summary, summary
    log = (run.w / "logs" / "fetch_qwen3.log").read_text()
    assert log.count("htg fetch: attempt 1 of 3 failed: RuntimeError: the smoke test's injected failure\n") == 1
    assert "attempt 2 of 3 failed" not in log and "Traceback" not in log, log
    events = _fetch_events(run)
    assert [e.get("attempt", ("sleep", e.get("sleep"))) for e in events] == [1, ("sleep", 30), 2]
    assert len({e["pid"] for e in events}) == 1, "one process, so one 3,600 s alarm"
    assert [_kind(c["argv"]) for c in run.calls] == ["install", "tripwire", "brotli install", "decoder check", "fetch",
                                                     "bake"]
    assert _measured(run) == [] and not _large_files(run.root)


def test_a_fetch_that_fails_three_times_stops_the_box_with_10(tmp_path):
    bad = _rehearse(tmp_path, HTG_SMOKE_FAIL="fetch")
    summary = _exit_files(bad, 10)
    assert "qwen3: FETCH FAILED" in summary and "qwen3: fetched" not in summary, summary
    events = _fetch_events(bad)
    assert [e.get("attempt", ("sleep", e.get("sleep"))) for e in events] == [1, ("sleep", 30), 2, ("sleep", 30), 3]
    assert len({e["pid"] for e in events}) == 1
    log = (bad.w / "logs" / "fetch_qwen3.log").read_text()
    assert [n for n in (1, 2, 3) if f"htg fetch: attempt {n} of 3 failed: RuntimeError" in log] == [1, 2, 3]
    assert log.rstrip().endswith("RuntimeError: the smoke test's injected failure"), "the last attempt's error"
    assert "bake" not in [_kind(c["argv"]) for c in bad.calls] and _measured(bad) == []


def test_the_images_old_brotli_stops_the_box_at_the_decoder_check_before_the_fetch(tmp_path):
    """A decoder that refuses ``output_buffer_limit`` (what the image's Brotli did on the two Mixtral boxes) fails
    the check: the box ends 10 with FETCH DEPS FAILED, before anything is fetched, baked or measured."""
    bad = _rehearse(tmp_path, HTG_SMOKE_FAIL="brotli")
    summary = _exit_files(bad, 10)
    assert "qwen3: FETCH DEPS FAILED" in summary and "fetch decoder OK" not in summary, summary
    assert "TypeError: process() takes no keyword arguments" in (bad.w / "logs" / "fetch_deps.log").read_text()
    assert [_kind(c["argv"]) for c in bad.calls] == ["install", "tripwire", "brotli install", "decoder check"]
    assert _fetch_events(bad) == [] and _measured(bad) == [] and not _large_files(bad.root)


def test_the_decoder_stand_ins_take_and_refuse_the_argument_as_the_libraries_do():
    body = bytes(range(256)) * 8192                                     # the check's body: 2 MiB
    brotli, httpx2 = _decoder_modules(old=False)
    d = brotli.Decompressor()
    pieces = [d.process(brotli.compress(body), output_buffer_limit=DECODE_CHUNK // 2)]
    while pieces[-1]:
        pieces.append(d.process(b"", output_buffer_limit=DECODE_CHUNK // 2))
    assert b"".join(pieces) == body and len(pieces) == 5 and max(map(len, pieces)) == DECODE_CHUNK // 2
    assert httpx2.Response(200, headers={"Content-Encoding": "br"}, content=brotli.compress(body)).read() == body
    old_brotli, old_httpx2 = _decoder_modules(old=True)
    assert old_brotli.Decompressor().process(old_brotli.compress(body)) == body      # positional: both versions
    with pytest.raises(TypeError, match=r"^process\(\) takes no keyword arguments$"):
        old_httpx2.Response(200, headers={"Content-Encoding": "br"}, content=old_brotli.compress(body)).read()


# --------------------------------------------------------------------------- #
# refusals, in this process
# --------------------------------------------------------------------------- #

@pytest.fixture
def here(monkeypatch, tmp_path):
    pytest.importorskip("transformers")
    install_fakes(monkeypatch)
    monkeypatch.chdir(tmp_path)
    for d in ("snap", "captures", "arenas"):
        (tmp_path / d).mkdir()
    (tmp_path / "arenas" / "x.nf4").write_bytes(b"x")
    hm = _measure_module()

    def run(flag, *argv):
        if flag is None:
            monkeypatch.delenv("E4B_HYBRID_TRAIN_GATHER", raising=False)
        else:
            monkeypatch.setenv("E4B_HYBRID_TRAIN_GATHER", flag)
        monkeypatch.setattr(sys, "argv", ["htg_measure.py", *argv, "--snap", "snap", "--arena", "arenas/x.nf4",
                                          "--captures", "captures", "--out", "out.json"])
        hm.main()

    return run


# Unset is tokens, the default since lane HTG's reading: it is arm R's flag that an unset environment does not match.
@pytest.mark.parametrize("flag,arm", [("rows", "T"), ("tokens", "R"), (None, "R"), ("", "R")])
def test_a_flag_that_is_not_the_arms_refuses_before_the_model_loads(here, flag, arm):
    stage = ("standalone", "--placement", "A") if arm == "T" else ("capture",)
    with pytest.raises(SystemExit, match="E4B_HYBRID_TRAIN_GATHER"):
        here(flag, *stage, "--arm", arm)
    assert not Path("out.json").exists() and not _ARENAS.get(str(Path("arenas/x.nf4").resolve()))


def test_the_parser_refuses_what_the_script_must_not_pass():
    parser = _measure_module()._parser()
    need = ["--snap", "s", "--arena", "a", "--captures", "c", "--out", "o"]
    assert parser.parse_args(["step", *need, "--draw", "2"]).draw == 2
    for argv in (["step"], ["warm", *need], ["step", *need, "--arm", "tokens"], ["step", *need, "--arena"]):
        with pytest.raises(SystemExit):
            parser.parse_args(argv)


def test_main_refuses_a_capture_in_arm_t_and_a_step_on_placement_b(here):
    with pytest.raises(SystemExit, match="capture runs in arm R"):
        here("tokens", "capture", "--arm", "T")
    with pytest.raises(SystemExit, match="placement A only"):
        here("rows", "step", "--arm", "R", "--placement", "B", "--draw", "1")


# --------------------------------------------------------------------------- #
# the stand-ins against the source they stand in for
# --------------------------------------------------------------------------- #

def test_the_tier_stand_in_has_what_hybrid_train_reads_and_the_shipped_tier_sets():
    from experts4bit_qlora import Experts4bit
    from experts4bit_qlora.engines import hot_residency, hybrid, hybrid_train
    reads = set(re.findall(r"\bst\.(\w+)", inspect.getsource(hybrid_train)))
    assert {"is_hot", "is_dram", "g2h", "g2c_cpu", "g2d_cpu", "shapes", "device", "mod", "_threads"} <= reads
    base = Experts4bit(num_experts=4, hidden_dim=64, intermediate_dim=64, compute_dtype=torch.bfloat16, device="meta")
    st = _SmokeTier(base, torch.zeros(4, 128, 64), torch.zeros(4, 64, 64), [0, 1], [2], threads=3)
    shipped = inspect.getsource(hot_residency) + inspect.getsource(hybrid)
    for name in sorted(reads):
        assert hasattr(st, name), f"hybrid_train reads st.{name}; the stand-in has none"
        sets = re.search(rf"self\.{name}\b\s*(=|,)", shipped) or f'"{name}"' in shipped
        assert sets, f"the shipped tier sets no {name}"
    assert st.g2c_cpu.tolist() == [-1, -1, 0, 1], "the cold stacks hold every expert that is not hot, DRAM's too"
    assert st.g2d_cpu.tolist() == [-1, -1, 0, -1] and st.is_hot.tolist() == [True, True, False, False]


def test_the_experts_module_is_called_as_the_capture_assumes():
    """stage_capture replaces ``host.forward`` on the instance. That intercepts the model's call only because the
    block calls the module (``nn.Module.__call__`` looks ``forward`` up on the instance), with these three arguments
    in this order, and because the loader puts the ExpertsLoRA wrapper where the block looks."""
    transformers = pytest.importorskip("transformers")
    from transformers.models.qwen3_moe import modeling_qwen3_moe as q
    pin = re.search(r'"transformers==([0-9.]+)"', (HTG / "htg_run.sh").read_text()).group(1)
    if transformers.__version__ != pin:
        pytest.skip(f"the box installs transformers {pin}; this is {transformers.__version__}")
    src = inspect.getsource(q.Qwen3MoeSparseMoeBlock.forward)
    assert "self.experts(hidden_states_reshaped, selected_experts, routing_weights)" in src
    loader = (REPO / "experts4bit_qlora" / "loader.py").read_text()
    assert "experts = ExpertsLoRA(experts, r=r, alpha=alpha, dtype=dtype)" in loader
    assert "setattr(model.get_submodule(parent), leaf, experts)" in loader


def test_the_kernel_stand_ins_take_the_shipped_kernels_arguments():
    nf4_real = pytest.importorskip("nf4_grouped", reason="grouped-nf4-gemm is not installed here")
    cpu_real = pytest.importorskip("cpu_grouped")
    nf4, cpu = _kernel_modules()
    for fake_mod, real_mod, names in ((nf4, nf4_real, ("gemm_4bit_grouped", "dgrad_4bit_grouped")),
                                      (cpu, cpu_real, ("gemv_nf4_grouped_cpu", "dgrad_nf4_grouped_cpu"))):
        for name in names:
            fake = list(inspect.signature(getattr(fake_mod, name)).parameters)
            real = list(inspect.signature(getattr(real_mod, name)).parameters)
            assert real[:len(fake)] == fake, f"{name}: {real} against the stand-in's {fake}"


def test_the_placement_b_the_box_would_refuse_is_not_this_one():
    hr = _measure_module("htg_reduce")
    assert hashlib.sha256((HTG / "placement_b.json").read_bytes()).hexdigest() == hr.PLACEMENT_B_SHA256
    assert hr.PLACEMENT_B_SHA256 in (HTG / "htg_run.sh").read_text()
    assert hr.N_MODULES == LAYERS


def test_the_manifest_templates_guards_hold_on_this_tree():
    """The launcher refuses a tree in which a guard's pattern is missing."""
    guards = json.loads((HTG / "htg_manifest_template.json").read_text())["guards"]
    assert {g["path"] for g in guards} >= {"bench/htg/htg_run.sh", "bench/htg/htg_reduce.py", "bench/tc1/tc1_drive.sh"}
    for g in guards:
        path = REPO / g["path"]
        assert g["pattern"] in path.read_text(), f"{g['path']} no longer holds {g['pattern']!r}"


if __name__ == "__main__":
    if sys.argv[1:2] != ["--box-python"]:
        sys.exit("this file is a pytest module; `--box-python ...` is the sandbox's interpreter")
    sys.exit(_box_python(sys.argv[2:]))


def _rehearse_with_fixture(root, fixture_text, **more_env):
    """As _rehearse, with a staged htg_fixture.env (Amendment 5: the manifest stages it beside the runner)."""
    w, runner, env = _stage(root, **more_env)
    (w / "htg_fixture.env").write_text(fixture_text)
    with open(w / "outer.log", "w") as outer:
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=900)
    return types.SimpleNamespace(root=root, w=w, rc=done.returncode, calls=_calls(root), env=env)


@pytest.mark.parametrize("text", ["HTG_BATCH=16\n", "HTG_BATCH=32; rm -rf /\n", "HTG_BATCH=32\nHTG_BATCH=8\n", "SEQ=512\n"])
def test_a_fixture_file_that_is_not_registered_is_refused_before_anything_is_installed(tmp_path, text):
    bad = _rehearse_with_fixture(tmp_path, text)
    summary = _exit_files(bad, 9)
    assert "FIXTURE REFUSED" in summary and bad.calls == [], summary
    assert not _large_files(bad.root)


def test_amendment_5s_fixture_reaches_the_box_and_the_default_stays_the_registrations(tmp_path):
    """The 4,096-token fixture is read from the staged file (comments allowed); without the file, batch 8."""
    big = _rehearse_with_fixture(tmp_path / "big", "# Amendment 5\nHTG_BATCH=32\n", HTG_SMOKE_FAIL="fetch")
    assert "fixture: batch 32 x 128" in (big.w / "summary.txt").read_text()
    plain = _rehearse(tmp_path / "plain", HTG_SMOKE_FAIL="fetch")
    assert "fixture: batch 8 x 128" in (plain.w / "summary.txt").read_text()
    assert "HTG_BATCH" in (HTG / "htg_run.sh").read_text() and "export HTG_BATCH" in (HTG / "htg_run.sh").read_text()


# --------------------------------------------------------------------------- #
# Amendment 7: the same kit on OLMoE, Mixtral and Qwen3.6, from a staged htg_family.env
# --------------------------------------------------------------------------- #

FAMILIES = ("olmoe", "mixtral", "qwen36")
CARD_RATE = {"RTX 5090": 1.0, "L40S": 1.0, "H100 NVL": 3.5}       # Amendment 7's rates, USD/h
A7_CARDS = {("olmoe", "1k"): "RTX 5090", ("qwen36", "1k"): "RTX 5090", ("mixtral", "1k"): "L40S",
            ("olmoe", "4k"): "RTX 5090", ("qwen36", "4k"): "L40S", ("mixtral", "4k"): "H100 NVL"}


def _family_module():
    return _measure_module("htg_family")


def _family_template(name, tokens="1k"):
    return HTG / f"family-{name}" / f"htg_manifest_{tokens}.json"


@pytest.fixture(scope="module", params=FAMILIES)
def family_box(request, tmp_path_factory):
    """One whole rehearsal per family, from its 1,024-token manifest template: the family's own staged files, its
    tiny transformers model with the real layer, expert and top-k counts, and the same ten processes and reducer."""
    pytest.importorskip("transformers")
    run = _rehearse(tmp_path_factory.mktemp(f"htg_{request.param}"), template=_family_template(request.param))
    run.family = request.param
    return run


def test_a_family_box_finishes_and_every_receipt_binds_to_the_table(family_box):
    fam = _family_module()
    name, row = family_box.family, fam.FAMILIES[family_box.family]
    w = family_box.w
    summary = _exit_files(family_box, 0)
    assert f"family: {name} ({row['model']} @{row['revision']}, {row['layers']} x {row['experts']} experts), disk floor " \
           f"{row['min_disk_gb']} GB" in summary, summary
    assert "htg tripwire OK" in summary and "HTG done: 8 of 8 measurement receipts" in summary, summary
    assert f"{name}: fetched" in summary and (w / "logs" / f"fetch_{name}.log").exists()
    assert summary.index("fetch decoder OK: brotli ") < summary.index(f"{name}: fetched "), "Amendment 13's check first"
    assert [_kind(c["argv"]) for c in family_box.calls][:7] == ["family", "install", "tripwire", "brotli install",
                                                                "decoder check", "fetch", "bake"]
    for log in sorted((w / "logs").glob("*.log")):
        assert "Traceback" not in log.read_text(errors="replace"), f"{log.name}{_evidence(w)}"
    assert not _large_files(family_box.root)
    # what the box script handed the fetch, the bake and the processes
    fetch = next(c["argv"][1] for c in family_box.calls if c["argv"][0] == "-c" and "snapshot_download" in c["argv"][1])
    assert f"snapshot_download('{row['model']}', revision='{row['revision']}'" in fetch
    bake = next(c["argv"][1] for c in family_box.calls if c["argv"][0] == "-c" and "bake_nf4" in c["argv"][1])
    assert bake.endswith(f"/htg-arena/{name}.nf4'{fam.bake_kwargs(name)})"), bake
    reader = [c["argv"] for c in family_box.calls if c["argv"][0] == "htg_family.py"]
    assert reader == [["htg_family.py", "htg_family.env"]]
    hm = _measure_module()
    for c in family_box.calls:
        if c["argv"][0] == "htg_measure.py":
            args = hm._parser().parse_args(c["argv"][1:])
            assert Path(args.snap).name == row["revision"] and Path(args.arena).name == f"{name}.nf4"
    # the receipts: the family's block, its module count, its measured layers, its placement B
    want = fam.expected_block(name)
    last = row["layers"] - 1
    for path in sorted((w / "receipts").glob("*.json")):
        rec = json.loads(path.read_text())
        assert rec["family"] == want, path.name
        assert rec["enable_count"] == rec["n_layers"] == len(rec["counters"]) == row["layers"], path.name
        if rec["stage"] == "standalone":
            assert rec["measured_layers"] == [0, last]
            for cell in rec["cells"].values():
                assert sum(cell["bus_rows"].values()) == 8 * 128 * row["top_k"]
            if rec["placement"] == "B":
                assert rec["manifest_sha256"] == row["placement_b_sha256"]
                assert all(rec["cells"][la]["bus_rows"].get(b, 0) > 0 for la in ("0", str(last))
                           for b in ("hot", "cold", "dram")), rec["cells"]
        if rec["stage"] == "capture":
            for cap in rec["captures"].values():
                assert (cap["k"], cap["hidden"]) == (row["top_k"], HIDDEN)
    # the reducer, as the script ran it, read the staged family
    doc = json.loads((w / "htg_verdict.json").read_text())
    assert doc["run_void"] == [] and doc["family"] == name, doc["run_void"]
    assert doc["verdicts"] == {p: "HELD" for p in ("P1", "P2", "P3", "P4", "P5")}, doc
    assert doc["licence"] == f"the default flip may say the reading holds on {row['model']} at 1024 tokens"
    assert len(doc["cells"]["P1"]) == 8 and len(doc["cells"]["P2"]) == 16 and len(doc["cells"]["P3"]) == 4
    assert {k.split("/")[1] for k in doc["cells"]["P3"]} == {"L0", f"L{last}"}
    hr = _measure_module("htg_reduce")
    assert hr.reduce_run(*hr.load_run(w), family_text=hr.staged_family_text(w)) == doc
    # the same receipts read as the registration's Qwen3-30B-A3B run (the family file dropped) VOID everything
    plain = hr.reduce_run(*hr.load_run(w))
    assert set(plain["verdicts"].values()) == {"VOID"}


@pytest.mark.parametrize("name,tokens", sorted(A7_CARDS))
def test_each_family_template_stages_its_own_files_and_declares_its_floor_and_cost(name, tokens):
    fam = _family_module()
    row = fam.FAMILIES[name]
    m = json.loads(_family_template(name, tokens).read_text())
    env, driver = _template_command(_family_template(name, tokens))
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"] and env["GNF4_SHA"] == _template_command()[0]["GNF4_SHA"]
    want = ["bench/htg/htg_run.sh", "bench/htg/htg_measure.py", "bench/htg/htg_reduce.py", "bench/htg/htg_family.py",
            f"bench/htg/family-{name}/placement_b.json", f"bench/htg/family-{name}/htg_family.env"]
    want += ["bench/htg/fixture-4k/htg_fixture.env"] if tokens == "4k" else []
    assert env["TC1_EXTRA_STAGE"].split() == want, "the registration's placement_b.json must not be staged beside it"
    assert len({Path(f).name for f in want}) == len(want), "tc1_drive copies flat"
    assert fam.parse((REPO / want[5]).read_text()) == name
    assert m["gpu"] == A7_CARDS[(name, tokens)] and m["usd_per_hour"] == CARD_RATE[m["gpu"]]
    assert m["lane_record"]["min_disk_gb"] == row["min_disk_gb"] <= m["vast_disk_gb"] - 20
    worst = round(m["usd_per_hour"] * m["wallclock_h"] + m["download_gb"] * m["max_download_usd_per_gb"], 2)
    assert m["lane_record"]["worst_usd"] == worst and m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"]
    batch = 32 if tokens == "4k" else 8
    bar = fam.p4_bar(batch * 128, row["top_k"], row["hidden"])
    assert f"at least {bar:,} B ({bar >> 20} MiB) less" in m["hypothesis"] and row["model"] in m["hypothesis"]
    for g in m["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(), f"{g['path']} no longer holds {g['pattern']!r}"
    assert any(g["path"] == "bench/htg/HTG-PREREG-AMENDMENT-7.md" and row["placement_b_sha256"] in g["pattern"]
               for g in m["guards"])


@pytest.mark.parametrize("text", ["HTG_FAMILY=gptoss\n", "HTG_FAMILY=qwen3\n", "HTG_FAMILY=olmoe\nHTG_FAMILY=mixtral\n",
                                  "HTG_FAMILY=olmoe; rm -rf /\n", "HTG_FAMILY=olmoe\r\n", "HTG_FAMILY=olmoe \n",
                                  "HTG_FAMILY=olmoe\nHTG_BATCH=32\n", "MODEL=allenai/OLMoE-1B-7B-0924-Instruct\n", ""])
def test_a_family_file_the_table_refuses_stops_the_box_before_the_install(tmp_path, text):
    w, runner, env = _stage(tmp_path, _family_template("olmoe"))
    (w / "htg_family.env").write_text(text, newline="")
    with open(w / "outer.log", "w") as outer:
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=300)
    bad = types.SimpleNamespace(root=tmp_path, w=w, rc=done.returncode, calls=_calls(tmp_path), env=env)
    summary = _exit_files(bad, 9)
    assert "FAMILY REFUSED: htg_family: " in summary, summary
    assert [c["argv"] for c in bad.calls] == [["htg_family.py", "htg_family.env"]], "nothing installed or fetched"
    assert not _large_files(bad.root)


def test_a_family_box_under_its_own_disk_floor_is_refused_before_the_install(tmp_path):
    floor = _family_module().FAMILIES["mixtral"]["min_disk_gb"]
    bad = _rehearse(tmp_path, _family_template("mixtral"), HTG_SMOKE_FREE_GB=str(floor - 1))
    summary = _exit_files(bad, 13)
    assert f"BOX REFUSED: {floor - 1} GB free" in summary and f"< {floor} GB" in summary, summary
    assert [c["argv"][0] for c in bad.calls] == ["htg_family.py"]


def test_the_registrations_placement_b_beside_a_family_file_fails_the_tripwire(tmp_path):
    """A family file staged with Amendment 1's placement_b.json in place of the family's: refused before the fetch."""
    w, runner, env = _stage(tmp_path, _family_template("olmoe"))
    shutil.copy(HTG / "placement_b.json", w / "placement_b.json")
    with open(w / "outer.log", "w") as outer:
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=300)
    bad = types.SimpleNamespace(root=tmp_path, w=w, rc=done.returncode, calls=_calls(tmp_path), env=env)
    summary = _exit_files(bad, 9)
    assert "TRIPWIRE FAIL" in summary and "placement_b.json is c2209d13" in (w / "logs" / "tripwire.log").read_text()
    assert not any(c["argv"][0] == "-c" for c in bad.calls), "nothing fetched"


def test_a_4k_family_box_reads_both_staged_files(tmp_path):
    run = _rehearse(tmp_path, _family_template("olmoe", "4k"), HTG_SMOKE_FAIL="fetch")
    summary = _exit_files(run, 10)
    assert "fixture: batch 32 x 128" in summary and "family: olmoe (" in summary and "olmoe: FETCH FAILED" in summary


def test_the_family_bake_arguments_find_the_experts_in_the_pinned_spelling(tmp_path):
    """bake_nf4 at the installed grouped-nf4-gemm, a mock quantizer, and a tiny checkpoint per family spelled as its
    pinned revision's model.safetensors.index.json spells it (layer 0 shown):

      OLMoE    model.layers.0.mlp.experts.0.gate_proj.weight            [I, H] (up_proj, down_proj [H, I] beside it)
      Mixtral  model.layers.0.block_sparse_moe.experts.0.w1.weight      [I, H] (w3 the up, w2 [H, I] the down)
      Qwen3.6  model.language_model.layers.0.mlp.experts.gate_up_proj   [E, 2I, H] (experts.down_proj [E, H, I]),
               besides mlp.shared_expert.* and an mtp.layers.0 block

    With the table's arguments the bake finds every expert of the layers written and nothing else; without them it
    finds none (Mixtral, Qwen3.6), so the arguments are what the bake needs."""
    bake_mod = pytest.importorskip("nvme_bake_nf4", reason="grouped-nf4-gemm is not installed here")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    fam = _family_module()
    hid, inter, layers = 64, 64, (0, 1, 7)

    def quantize(w):
        n, k = w.shape
        return torch.zeros(n, k // 2, dtype=torch.uint8), torch.ones(n, k // 64, dtype=torch.float32)

    def bf16(*shape):
        return torch.zeros(*shape, dtype=torch.bfloat16)

    for name in FAMILIES:
        e = fam.FAMILIES[name]["experts"]
        t = {}
        for la in layers:
            if name == "olmoe":
                for x in range(e):
                    p = f"model.layers.{la}.mlp.experts.{x}."
                    t |= {p + "gate_proj.weight": bf16(inter, hid), p + "up_proj.weight": bf16(inter, hid),
                          p + "down_proj.weight": bf16(hid, inter)}
            elif name == "mixtral":
                for x in range(e):
                    p = f"model.layers.{la}.block_sparse_moe.experts.{x}."
                    t |= {p + "w1.weight": bf16(inter, hid), p + "w3.weight": bf16(inter, hid), p + "w2.weight": bf16(hid, inter)}
            else:
                p = f"model.language_model.layers.{la}.mlp."
                t |= {p + "experts.gate_up_proj": bf16(e, 2 * inter, hid), p + "experts.down_proj": bf16(e, hid, inter),
                      p + "shared_expert.gate_proj.weight": bf16(inter, hid), p + "shared_expert.up_proj.weight": bf16(inter, hid),
                      p + "shared_expert.down_proj.weight": bf16(hid, inter)}
        if name == "qwen36":
            t |= {"mtp.layers.0.mlp.experts.gate_up_proj": bf16(e, 2 * inter, hid), "mtp.layers.0.mlp.experts.down_proj":
                  bf16(e, hid, inter)}
        snap = tmp_path / name
        snap.mkdir()
        safetensors_torch.save_file(t, str(snap / "model.safetensors"))
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in fam.FAMILIES[name]["bake"].items()}
        index = bake_mod.bake_nf4(str(snap), str(tmp_path / f"{name}.nf4"), quantize_fn=quantize, log=lambda *a: None,
                                  **kw)
        assert (index["n_layers"], index["n_experts_per_layer"]) == (len(layers), e), name
        assert index["model_dims"] == {"I": inter, "H": hid, "E": e} and len(index["rows"]) == len(layers) * e
        assert sorted({r[0] for r in index["rows"]}) == list(layers), "the mtp block is not a layer"
        if kw:
            with pytest.raises(ValueError):
                bake_mod.bake_nf4(str(snap), str(tmp_path / f"{name}-default.nf4"), quantize_fn=quantize,
                                  log=lambda *a: None)


@pytest.mark.parametrize("text", ["HTG_FAMILY=gptoss\n", "HTG_FAMILY=olmoe\nHTG_FAMILY=mixtral\n", "HTG_FAMILY=olmoe\r\n"])
def test_htg_measure_refuses_a_family_file_the_table_refuses_before_the_model_loads(here, text):
    Path("htg_family.env").write_bytes(text.encode())
    with pytest.raises(SystemExit, match="htg_family.env: "):
        here("rows", "capture")
    assert not Path("out.json").exists() and not _ARENAS.get(str(Path("arenas/x.nf4").resolve()))


def test_the_family_block_records_what_the_process_loaded_not_the_table(here):
    """The snapshot's own revision (its directory name), the experts per module, and the top-k and hidden width of the
    config the loader returns: a checkpoint that is not the table's reaches the receipt, and the reducer VOIDs it."""
    cfg = json.loads((TOPOLOGY / FAMILY_FIXTURES["allenai/OLMoE-1B-7B-0924-Instruct"] / "config.json").read_text())
    cfg.update(num_experts_per_tok=4, hidden_size=1024)                 # not the table's 8 and 2,048
    Path("snap/config.json").write_text(json.dumps(cfg))
    Path("htg_family.env").write_text("HTG_FAMILY=olmoe\n")
    here("rows", "capture")
    rec = json.loads(Path("out.json").read_text())
    assert rec["family"] == {"name": "olmoe", "model": "allenai/OLMoE-1B-7B-0924-Instruct", "revision": "snap",
                             "experts": 64, "top_k": 4, "hidden": 1024}
    assert rec["n_layers"] == rec["enable_count"] == 16
    fam = _family_module()
    assert rec["family"] != fam.expected_block("olmoe")
