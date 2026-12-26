# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane TPEAK's box kit, rehearsed on a CPU before its one paid run (bench/tpeak/, TPEAK-PREREG.md, #2213).

The rehearsal runs ``bench/tpeak/tpeak_run.sh`` ITSELF in a sandbox: the files the manifest template stages and the ones
``tc1_drive.sh`` always stages, copied flat as it copies them, started with the environment it passes and nothing else. Every
``python tpeak_census.py ...`` the script starts is a real separate process running the real ``main()``: ``prepare`` runs the
shipped ``train.encode_alpaca`` on the pinned-format rows, and each ``arm`` runs the shipped ``experts4bit_qlora.train.main()``
-- its loop, ``enable_fast_train``, the reentrant checkpoint, the chunked-loss gate, ``E4B_MOE_KEEP_LAYERS``, the reference loop
under ``FAST_TRAIN=0`` -- on transformers' own ``Qwen3MoeForCausalLM`` (a tiny configuration with Qwen3-30B-A3B's expert and top-k
counts, 128 and 8, and 4 of its 48 layers) whose experts are real ``Experts4bit`` NF4 stacks under real ``ExpertsLoRA``
adapters. The LoRA delta
is grouped-nf4-gemm's own ``nf4_qlora.py`` at the two registered commits (the post-#594 build "installed" in the sandbox's
site, the pre-#594 build in the --target directory the script puts first on PYTHONPATH). Then the real ``tpeak_reduce.py``.

Short rehearsals after it walk the script's other exits: a grouped-nf4-gemm commit that is not the pin, a box under the disk
floor, the dataset, the fetch and the packing failing, a first arm that leaves no receipt, and a later arm that dies.

Stood in for, because a Mac has none of them (each checks its caller against the signature it replaces):
- ``load_moe_4bit_streaming``: builds the tiny model and wraps its experts as the loader does;
- grouped-nf4-gemm's kernels (``nf4_grouped``, ``nf4_route``): the grouped GEMMs over bitsandbytes' own NF4 dequantize;
- CUDA's caching allocator and its history (``torch.cuda.memory_stats`` and friends, ``_record_memory_history``,
  ``_snapshot``): a ``TorchDispatchMode`` that follows each storage an op allocates, so the brackets' peaks, the sentinels and the
  live sets come from the run's real tensors, freed when their storage dies (polled; old storages less often);
- ``AutoTokenizer``, ``torch.tensor(device="cuda")`` and ``.to("cuda")``; on the box's side, pip, the fetch, ``tp4_alpaca.py``
  (a synthetic file in its format: the staged script's and census's dataset pin are set to its sha256), ``nproc``,
  ``nvidia-smi``, ``sha256sum`` and GNU ``df``.

Two edits are made to the staged copies besides the paths: that dataset pin, and the staged reducer's layer count, set from
Qwen3-30B-A3B's 48 to the tiny model's 4 (48 layers on a CPU take most of an hour, bf16 at 32 x 128 being the cost). The
reducer's 48-layer rules are tested on their own in tests/test_tpeak_reduce.py.

Not reached from here: the real loader, kernels and allocator; Qwen3's 48 layers and its vocabulary (the 32 x 128 loss stays under the chunked
loss's gate on this model, and the reducer reads the gate from the receipt's vocabulary); the 40-minute alarm; tc1_drive.sh.

The rehearsal needs this environment's transformers and bitsandbytes to be the box's pins (``tpeak_run.sh``'s pip line), as the RFM,
HTG and RLG rehearsals do, and skips otherwise: the brackets it asserts are how transformers' Qwen3-MoE decoder layers run under
train.py's checkpointing, read at the versions the box installs. Under CI's transformers 5.27.1 (torch 2.16.0) the rehearsal's arms
recorded no layer recompute at all (#2219's CI run on e98ec88f), which is not the box's configuration.

This file is also the sandbox's ``python``: ``python test_tpeak_census_smoke.py --box-python <arguments>``.
"""
import collections
import functools
import hashlib
import importlib
import importlib.abc
import importlib.machinery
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
import types
from pathlib import Path

import pytest

if __name__ == "__main__":
    torch = None                               # the sandbox's python imports it for the calls that need it
else:
    torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
TPEAK = REPO / "bench" / "tpeak"
LAYERS, EXPERTS, TOP_K = 4, 128, 8             # Qwen3-30B-A3B's expert and top-k counts; 4 of its 48 layers (see _stage)
HIDDEN, INTER, HEADS, VOCAB = 64, 64, 2, 512   # the tiny part (64: Experts4bit's NF4 blocksize divides both widths)
ROUTED_EVERY = 16                              # the routers score every 16th expert (the loader stand-in; HTG's smoke: every 5th)
SNAPSHOT_SEED = 20261216
E4B_SHA, RUN_NONCE = "e4b0" * 10, "5m0ke" * 8
QWEN_REV = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
BASH = shutil.which("bash") or "/bin/bash"
DRIVE_STAGE = ("bench/tc1/tc1_run.sh", "bench/tc1/tc1_arm.py", "bench/tc1/tc1_reduce.py", "bench/tp4/tp4_alpaca.py",
               "bench/flagship-matrix/drivers/n9_datasets.py", "bench/flagship-matrix/ds_manifest.json")
HUNKS = (("        # The loop variable is a view of `gd` and pins its storage: drop both, or the padded [P, N] grad stays live while the\n"
          "        # block `x` and its grad `gx` are built below (`del gd` alone frees nothing).\n"
          "        del gd, gdb, B\n", "        del gd, B\n"),
         ("        del x, gh, ghb, A                                                  # `ghb` is a view of `gh`: the same pin\n",
          "        del x, gh, A\n"))
FAKE_RING = 150_000


# --------------------------------------------------------------------------- #
# the two grouped-nf4-gemm builds, as pip would leave them
# --------------------------------------------------------------------------- #

def _nf4_qlora(side):
    src = (TPEAK / "gnf4" / "nf4_qlora.b4c44dbf.py.txt").read_text()
    if side == "pre":
        for new, old in HUNKS:
            src = src.replace(new, old)
    return src


def _dist_info(site, name, version, commit):
    d = Path(site) / f"{name.replace('-', '_')}-{version}.dist-info"
    d.mkdir(parents=True, exist_ok=True)
    (d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    (d / "direct_url.json").write_text(json.dumps({"url": f"https://github.com/x/{name}.git",
                                                   "vcs_info": {"vcs": "git", "commit_id": commit}}))


def _install_build(site, side):
    spec = importlib.util.spec_from_file_location("tpeak_census_pins", TPEAK / "tpeak_census.py")
    tc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tc)
    Path(site).mkdir(parents=True, exist_ok=True)
    (Path(site) / "nf4_qlora.py").write_text(_nf4_qlora(side))
    _dist_info(site, "grouped-nf4-gemm", "0.51.0", tc.GNF4[side][0])


# --------------------------------------------------------------------------- #
# stand-in kernels: grouped-nf4-gemm's signatures over bitsandbytes' NF4 dequantize
# --------------------------------------------------------------------------- #

def _dequant(packed_e, absmax_e, N, K, dtype):
    from bitsandbytes import functional as F
    qs = F.QuantState(absmax=absmax_e.reshape(-1).float(), shape=torch.Size((N, K)), code=F.get_4bit_type("nf4", device="cpu"),
                      blocksize=64, quant_type="nf4", dtype=dtype)
    return F.dequantize_4bit(packed_e.reshape(-1, 1), quant_state=qs)


_DENSE = {}


def _dense(packed, absmax):
    """The stack's experts dequantized once (bitsandbytes' own NF4 dequantize), outside the allocator stand-in's view: a kernel
    holds no such copy."""
    from torch.utils._python_dispatch import _disable_current_modes
    key = (packed.data_ptr(), tuple(packed.shape))
    if key not in _DENSE:
        with _disable_current_modes():
            E, N, half = packed.shape
            _DENSE[key] = [_dequant(packed[e], absmax[e], N, half * 2, torch.bfloat16).float() for e in range(E)]
    return _DENSE[key]


def _grouped(x, packed, absmax, sizes, eids, transpose):
    E, N, half = packed.shape
    K = half * 2
    ws = _dense(packed, absmax)
    outs, r = [], 0
    for s, e in zip([int(v) for v in sizes], [int(v) for v in (eids.tolist() if torch.is_tensor(eids) else eids)]):
        outs.append((x[r:r + s].float() @ (ws[e] if transpose else ws[e].t())).to(torch.bfloat16))   # fp32: a CPU's bf16 GEMM is slow
        r += s
    assert r == x.shape[0], "the sizes cover every row"
    return torch.cat(outs) if outs else x.new_zeros(0, K if transpose else N)


def _kernel_modules():
    nf4 = types.ModuleType("nf4_grouped")
    route = types.ModuleType("nf4_route")

    def gemm_4bit_grouped(a_cat, B, absmax, sizes, expert_ids):
        assert a_cat.dtype == torch.bfloat16 and a_cat.is_contiguous() and B.dtype == torch.uint8
        return _grouped(a_cat, B, absmax, sizes, expert_ids, False)

    def dgrad_4bit_grouped(grad_out, B, absmax, sizes, expert_ids, config=None):
        assert grad_out.is_contiguous()
        return _grouped(grad_out, B, absmax, sizes, expert_ids, True).to(grad_out.dtype)

    nf4.gemm_4bit_grouped, nf4.dgrad_4bit_grouped = gemm_4bit_grouped, dgrad_4bit_grouped
    nf4.dgrad_eligible = lambda grad_out, B, absmax: None
    nf4.dequant_ref = lambda packed_row_major, absmax, N, K: _dequant(packed_row_major, absmax, N, K, torch.bfloat16)
    nf4.to_device_i32 = lambda seqs, device: tuple(torch.tensor([int(v) for v in x], dtype=torch.int32, device=device)
                                                   for x in seqs)
    nf4._host_reuse_enabled = lambda: True
    nf4._stream_key = lambda dev: 0
    nf4.HOST_REUSE_STATS = {"plan_hits": 0, "plan_misses": 0}
    route.train_gemm_route = lambda dev=None, n_groups=None: "fused"
    return nf4, route


# --------------------------------------------------------------------------- #
# CUDA's allocator and its history, from the run's own storages
# --------------------------------------------------------------------------- #

class _Fr:
    """One frame of a snapshot, read as torch's frame dicts are read (``.get``)."""
    __slots__ = ("filename", "line", "name")

    def __init__(self, filename, line, name):
        self.filename, self.line, self.name = filename, line, name

    def get(self, key, default=None):
        return getattr(self, key, default)


_ME = str(Path(__file__).resolve())


def _frames(skip=2, limit=12):
    """The Python stack at an allocation, innermost first, from the op's caller (this file's allocator and torch's dispatch
    wrappers are not frames CUDA's allocator would see)."""
    f, out = sys._getframe(skip), []
    while f is not None and (f.f_code.co_filename == _ME or "/torch/_dynamo/" in f.f_code.co_filename
                             or "/torch/utils/_python_dispatch.py" in f.f_code.co_filename):
        f = f.f_back
    while f is not None and len(out) < limit:
        out.append(_Fr(f.f_code.co_filename, f.f_lineno, f.f_code.co_name))
        f = f.f_back
    return out


_ALIAS = {}


def _aliases(func):
    """Whether an op's outputs alias its inputs (a view, an in-place or an out= op), from its schema; cached per op."""
    v = _ALIAS.get(func)
    if v is None:
        try:
            v = any(r.alias_info is not None for r in func._schema.returns)
        except Exception:
            v = False
        _ALIAS[func] = v
    return v


def _leaves(x, out):
    if isinstance(x, torch.Tensor):
        out.append(x)
    elif isinstance(x, (list, tuple)):
        for y in x:
            _leaves(y, out)
    elif isinstance(x, dict):
        for y in x.values():
            _leaves(y, out)
    return out


class _Allocator:
    """The caching allocator's statistics and history, kept over CPU storages: every storage an op allocates (an output whose
    storage none of its inputs holds) is an ``alloc`` event with the Python frames of the call; a storage that has died is a
    ``free_requested`` event, found by polling (recent storages every 8 ops, older ones every 256, the rest at a snapshot), so two
    runs of the same ops free at the same points. A storage keeps its own address unless malloc has handed it out again before the
    previous holder was seen dead; then it gets a fresh one, so a free is never forced early by where malloc puts things (which
    differs from run to run) and the static census's address map still labels the model's own tensors."""

    def __init__(self):
        from torch.multiprocessing.reductions import StorageWeakRef
        from torch.utils._python_dispatch import TorchDispatchMode
        self.ref = StorageWeakRef
        self.young, self.old, self.frozen, self.by_addr, self.live_fake, self.next_addr = [], [], [], {}, set(), 1 << 62
        self.cur = self.peak = 0
        self.ring = collections.deque(maxlen=FAKE_RING)
        self.ops = 0
        self.recording = False
        alloc = self

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                alloc.after(func, out)
                return out
        self.mode = Mode()

    def _free(self, e):
        e[5] = False
        self.cur -= e[2]
        if self.by_addr.get(e[1]) is e:
            del self.by_addr[e[1]]
        self.live_fake.discard(e[6])
        self.ring.append(("free_requested", e[6], e[2], e[3]))

    def after(self, func, out):
        self.ops += 1
        if not _aliases(func):                         # a view or an in-place / out= op allocates nothing
            for t in _leaves(out, []):
                if t.device.type != "cpu":
                    continue
                st = t.untyped_storage()
                n = st.nbytes()
                if not n:
                    continue
                a = st.data_ptr()
                prev = self.by_addr.get(a)
                if prev is not None and not prev[0].expired():
                    continue                                  # the same storage, seen again (an unannotated alias)
                fake = a                                      # its own address, unless a storage not yet seen dead still holds it
                if fake in self.live_fake:
                    self.next_addr += 1
                    fake = self.next_addr
                self.live_fake.add(fake)
                e = [self.ref(st), a, n, _frames(3), self.ops, True, fake]
                self.young.append(e)
                self.by_addr[a] = e
                self.cur += n
                self.peak = max(self.peak, self.cur)
                self.ring.append(("alloc", e[6], n, e[3]))
        if self.ops % 8 == 0:
            self.poll(full=False)

    def _sweep(self, lst):
        keep = []
        for e in lst:
            if not e[5]:
                continue
            if e[0].expired():
                self._free(e)
            else:
                keep.append(e)
        return keep

    def poll(self, full=True, frozen=False):
        self.young = self._sweep(self.young)
        if full or self.ops % 256 == 0:
            self.old = self._sweep(self.old)
        if frozen:
            self.frozen = self._sweep(self.frozen)
        aged = [e for e in self.young if self.ops - e[4] > 64]
        if aged:
            self.young = [e for e in self.young if self.ops - e[4] <= 64]
            self.old += aged
        if len(self.old) > 2048:                      # the model's weights and the like: polled at snapshots only
            self.old.sort(key=lambda e: e[4])
            self.frozen += self.old[:1024]
            self.old = self.old[1024:]

    # torch.cuda's surface
    def record(self, enabled="all", context="all", stacks="all", max_entries=FAKE_RING, device=None, clear_history=False):
        if enabled and not self.recording:
            self.mode.__enter__()
            self.recording = True
        elif not enabled and self.recording:
            self.mode.__exit__(None, None, None)
            self.recording = False

    def snapshot(self):
        self.poll(frozen=True)
        blocks = [{"address": e[6], "size": e[2], "requested_size": e[2], "state": "active_allocated", "frames": e[3]}
                  for e in self.young + self.old + self.frozen if e[5]]
        trace = [{"action": a, "addr": b, "size": c, "frames": d} for a, b, c, d in self.ring]
        return {"segments": [{"device": 0, "blocks": blocks}], "device_traces": [trace]}

    def memory_stats(self, *a, **k):
        self.poll()
        return {f"{s}_bytes.all.{w}": (self.cur if w == "current" else self.peak)
                for s in ("allocated", "requested", "reserved") for w in ("current", "peak")}

    def memory_allocated(self, *a, **k):
        self.poll()
        return self.cur

    def max_memory_allocated(self, *a, **k):
        return self.peak

    def reset_peak_memory_stats(self, *a, **k):
        self.poll()
        self.peak = self.cur


# --------------------------------------------------------------------------- #
# the loader: transformers' own Qwen3-MoE, tiny, its experts wrapped as the loader wraps them
# --------------------------------------------------------------------------- #

_REAL = {}


def _tiny_config():
    from transformers import Qwen3MoeConfig
    return Qwen3MoeConfig(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=INTER, moe_intermediate_size=INTER,
                          num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=HEADS, head_dim=HIDDEN // HEADS,
                          max_position_embeddings=256, num_experts=EXPERTS, num_experts_per_tok=TOP_K, decoder_sparse_step=1,
                          mlp_only_layers=[], norm_topk_prob=True, tie_word_embeddings=False,
                          architectures=["Qwen3MoeForCausalLM"])


def _fake_load_moe_4bit_streaming(*args, **kwargs):
    from transformers import Qwen3MoeForCausalLM

    from experts4bit_qlora import Experts4bit
    from experts4bit_qlora.lora import ExpertsLoRA
    bound = inspect.signature(_REAL["load"]).bind(*args, **kwargs)
    bound.apply_defaults()
    a = bound.arguments
    assert Path(a["model_id"]).is_dir() and Path(a["model_id"]).name == QWEN_REV, f"no pinned snapshot at {a['model_id']!r}"
    assert a["device"] == "cuda" and a["quant_type"] == "nf4" and not a["offload"] and a["dtype"] == torch.bfloat16
    rng = torch.get_rng_state()
    torch.manual_seed(SNAPSHOT_SEED)
    cfg = _tiny_config()
    model = Qwen3MoeForCausalLM(cfg).to(a["dtype"])
    quiet = torch.ones(EXPERTS, dtype=torch.bool)
    quiet[::ROUTED_EVERY] = False
    for layer in model.model.layers:
        with torch.no_grad():
            layer.mlp.gate.weight[quiet] = 0
        dense = layer.mlp.experts
        experts = Experts4bit.from_float(dense.gate_up_proj.detach().float(), dense.down_proj.detach().float(), has_gate=True,
                                         compute_dtype=a["dtype"], quant_type="nf4", blocksize=a["blocksize"])
        layer.mlp.experts = ExpertsLoRA(experts, r=a["r"], alpha=a["alpha"], dtype=a["dtype"])
    torch.set_rng_state(rng)
    for name, p in model.named_parameters():
        if "lora" not in name:
            p.requires_grad_(False)
    return model, cfg


def _experts_resident(layer):
    """moe_keep._experts_offloaded with "on the GPU" read as "not on meta": the CPU's experts are the resident ones here."""
    from experts4bit_qlora.lora import ExpertsLoRA
    for m in layer.modules():
        if isinstance(m, ExpertsLoRA):
            w = getattr(m.base, "gate_up_proj", None)
            if w is None or w.device.type == "meta" or w.numel() == 0:
                return True
    return False


class _PostImport(importlib.abc.MetaPathFinder):
    """After ``experts4bit_qlora.loader`` executes, its loader is the stand-in: train.py binds it when IT is imported, which the
    census does only after it has set the arm's environment (as on the box). After ``engines.moe_keep`` executes, its residency
    test reads the CPU's experts as resident. ``engines.one_node_loss`` stays off: the lane's arms ran the stock loss, the default of
    their commit, and the census clears ``E4B_ONE_NODE_LOSS``. The losses are the same bytes with it, but fewer ops run, and the
    allocator stand-in looks for dead storages by op count, so it would see other peaks in the expert brackets."""

    def find_spec(self, name, path=None, target=None):
        if name not in ("experts4bit_qlora.loader", "experts4bit_qlora.engines.moe_keep", "experts4bit_qlora.engines.one_node_loss"):
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        real_exec = spec.loader.exec_module

        def exec_module(module):
            real_exec(module)
            if name.endswith("loader"):
                _REAL["load"] = module.load_moe_4bit_streaming
                module.load_moe_4bit_streaming = _fake_load_moe_4bit_streaming
            elif name.endswith("one_node_loss"):
                assert not inspect.signature(module.one_node_loss_requested).parameters
                module.one_node_loss_requested = lambda: False
            else:
                assert list(inspect.signature(module._experts_offloaded).parameters) == ["layer"]
                module._experts_offloaded = _experts_resident
        spec.loader.exec_module = exec_module
        return spec


class _Tokenizer:
    eos_token, eos_token_id, pad_token_id, vocab_size = "</s>", 1, None, VOCAB

    def __init__(self, path):
        self.name_or_path = str(path)

    def __call__(self, text, add_special_tokens=True, **kw):
        return {"input_ids": [2 + (ord(c) * 7 + i) % (VOCAB - 2) for i, c in enumerate(text)]}


def install_fakes(*, tripwire=False):
    """Everything this file stands in for. Returns the allocator."""
    import transformers
    if tripwire:
        import bitsandbytes  # noqa: F401  (imported while CUDA still reads as absent: it picks its backend at import)
    alloc = _Allocator()
    nf4, route = _kernel_modules()
    sys.modules["nf4_grouped"], sys.modules["nf4_route"] = nf4, route
    sys.meta_path.insert(0, _PostImport())
    transformers.AutoTokenizer.from_pretrained = staticmethod(lambda path, *a, **k: _Tokenizer(path))
    cuda = torch.cuda
    for name in ("memory_stats", "memory_allocated", "max_memory_allocated", "reset_peak_memory_stats"):
        setattr(cuda, name, getattr(alloc, name))
    cuda.max_memory_reserved = alloc.max_memory_allocated
    cuda.memory_reserved = alloc.memory_allocated
    cuda.synchronize = lambda *a, **k: None
    cuda.current_device = lambda: 0
    cuda.empty_cache = lambda: None
    cuda.get_device_name = lambda *a: "a CPU standing in for cuda:0"
    cuda.get_device_capability = lambda *a: (12, 0)
    cuda.is_available = (lambda: True) if tripwire else (lambda: False)
    cuda.memory._record_memory_history = alloc.record
    cuda.memory._record_memory_history_impl = alloc.record
    cuda.memory._snapshot = alloc.snapshot
    real_tensor, real_to, real_mto = torch.tensor, torch.Tensor.to, torch.nn.Module.to

    def cpu(x):
        return "cpu" if (isinstance(x, str) and x.startswith("cuda")) or (isinstance(x, torch.device) and x.type == "cuda") else x

    @functools.wraps(real_tensor)
    def tensor(*a, **k):
        if "device" in k:
            k["device"] = cpu(k["device"])
        return real_tensor(*a, **k)

    def to(self, *a, **k):
        if "device" in k:
            k["device"] = cpu(k["device"])
        return real_to(self, *[cpu(x) for x in a], **k)

    def mto(self, *a, **k):
        if "device" in k:
            k["device"] = cpu(k["device"])
        return real_mto(self, *[cpu(x) for x in a], **k)
    torch.tensor, torch.Tensor.to, torch.nn.Module.to = tensor, to, mto
    torch.Tensor.cuda = lambda self, *a, **k: self
    return alloc


# --------------------------------------------------------------------------- #
# the sandbox's ``python``
# --------------------------------------------------------------------------- #

def _synthetic_ds():
    words = ["red", "fox", "jumps", "over", "a", "lazy", "dog", "while", "the", "sun", "sets", "and", "birds", "sing", "softly"]
    rows = []
    for i in range(1248):
        w = [words[(i * 7 + j * 3) % len(words)] for j in range(6 + i % 5)]
        rows.append({"instruction": f"Write about {' '.join(w[:3])}.", "input": " ".join(w[3:]) if i % 3 else "",
                     "output": " ".join(w * 2) + f" ({i})."})
    ds = {"source": {"smoke": True}, "seed": 3407, "n_train": 1200, "n_eval": 48, "train": rows[:1200], "eval": rows[1200:]}
    return json.dumps(ds, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _paths():
    """sys.path as the box's interpreter would order it: the script's directory, PYTHONPATH (the pre-#594 build when set), the
    sandbox's site (the post-#594 build and pip's records), the checkout (experts4bit_qlora), then everything else."""
    pp = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    rest = [p for p in sys.path if p not in pp and p != str(REPO)]
    sys.path[:] = [os.getcwd()] + pp + [os.environ["TPEAK_SMOKE_SITE"], str(REPO)] + rest[1:]


def _box_python(argv):
    """One ``python ...`` call of tpeak_run.sh. Every call is logged; a call this file has not seen exits 97."""
    with open(os.environ["TPEAK_SMOKE_LOG"], "a") as f:
        f.write(json.dumps({"argv": argv, "pythonpath": os.environ.get("PYTHONPATH", ""), "cwd": os.getcwd()}) + "\n")
    fail = os.environ.get("TPEAK_SMOKE_FAIL", "")
    if argv[:3] == ["-m", "pip", "install"]:
        if "--target" in argv:
            _install_build(argv[argv.index("--target") + 1], "pre")
        else:
            site = os.environ["TPEAK_SMOKE_SITE"]
            _install_build(site, "post")
            _dist_info(site, "experts4bit-qlora", "0.0.0+smoke", os.environ["E4B_SHA"])
        return 0
    if argv and argv[0].endswith("tp4_alpaca.py"):
        if fail == "dataset":
            print("the smoke test's injected failure", file=sys.stderr)
            return 1
        Path(argv[argv.index("--out") + 1]).write_bytes(_synthetic_ds())
        return 0
    if argv[:1] == ["-c"] and "snapshot_download" in argv[1]:
        if fail == "fetch":
            print("the smoke test's injected failure", file=sys.stderr)
            return 1
        snap = Path(os.environ["TPEAK_SMOKE_SNAP"]) / "models--Qwen--Qwen3-30B-A3B" / "snapshots" / QWEN_REV
        snap.mkdir(parents=True, exist_ok=True)
        globals()["torch"] = importlib.import_module("torch")
        _tiny_config().save_pretrained(snap)
        assert "revision='" + QWEN_REV in argv[1] and "allow_patterns" in argv[1], "the fetch is pinned and filtered"
        print(snap)
        return 0
    _paths()
    globals()["torch"] = importlib.import_module("torch")
    torch.set_num_threads(1)                                # the tiny model's ops are far too small to share out
    if argv[:1] == ["-"]:                                   # the tripwire, from the script's here-document
        install_fakes(tripwire=True)
        sys.argv = list(argv)
        exec(compile(sys.stdin.read(), "<tpeak_run.sh tripwire>", "exec"), {"__name__": "__main__"})
        return 0
    if argv[:1] == ["tpeak_census.py"]:
        stage = argv[1]
        if stage == "prepare" and fail == "prepare":
            print("the smoke test's injected failure", file=sys.stderr)
            return 1
        if stage == "arm":
            name = argv[argv.index("--arm") + 1]
            out = argv[argv.index("--out") + 1]
            if os.environ.get("TPEAK_SMOKE_REPLAY"):
                if name == fail:
                    print(f"the smoke test's injected failure in {name}", file=sys.stderr)
                    return 1
                shutil.copy(Path(os.environ["TPEAK_SMOKE_REPLAY"]) / out, out)
                print("TPEAK_RECEIPT replayed " + out)
                return 0
        install_fakes()
        sys.argv = list(argv)
        try:
            runpy.run_path(argv[0], run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (None, 0):
                return exc.code if isinstance(exc.code, int) else 1
        return 0
    if argv[:1] == ["tpeak_reduce.py"]:
        sys.argv = list(argv)
        runpy.run_path(argv[0], run_name="__main__")
        return 0
    print(f"smoke: tpeak_run.sh called python in a way this test has not seen: {argv!r}", file=sys.stderr)
    return 97


# --------------------------------------------------------------------------- #
# the sandbox: what tc1_drive.sh stages, where it stages it, started as it starts it
# --------------------------------------------------------------------------- #

def _template():
    return json.loads((TPEAK / "tpeak_manifest_template.json").read_text())


def _template_command():
    words = shlex.split(_template()["command"])
    env = dict(w.split("=", 1) for w in words if re.match(r"^[A-Z0-9_]+=", w))
    return env, [w for w in words if not re.match(r"^[A-Z0-9_]+=", w)]


def _stage(root, **more_env):
    env, driver = _template_command()
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"], driver
    w = root / "tc1"
    for d in (w / "logs", w / "data", root / "bin", root / "hub", root / "site"):
        d.mkdir(parents=True)
    staged = list(DRIVE_STAGE) + env["TC1_EXTRA_STAGE"].split()
    assert f"bench/tpeak/{env['TC1_RUNNER']}" in staged, "tc1_drive refuses a runner that is not a staged file"
    for rel in staged:
        shutil.copy(REPO / rel, w / Path(rel).name)                       # scp $STAGE root@box:$W/ is flat
    sha = hashlib.sha256(_synthetic_ds()).hexdigest()
    runner = w / env["TC1_RUNNER"]
    text = runner.read_text()
    assert text.count("W=/root/tc1;") == 1 and " " not in str(root)
    pin = re.search(r"^DS_ALPACA_SHA=([0-9a-f]{64})", text, re.M).group(1)
    runner.write_text(text.replace("/root/", f"{root}/").replace(pin, sha))
    census = w / "tpeak_census.py"
    src = census.read_text()
    assert src.count(pin) == 1
    census.write_text(src.replace(pin, sha))
    reducer = w / "tpeak_reduce.py"                                         # the registered layer count, set to the tiny model's
    src = reducer.read_text()
    assert src.count("N_LAYERS, STEPS, ACCUM, SEQ = 48, 8, 2, 128") == 1
    reducer.write_text(src.replace("N_LAYERS, STEPS, ACCUM, SEQ = 48, 8, 2, 128", f"N_LAYERS, STEPS, ACCUM, SEQ = {LAYERS}, 8, 2, 128"))
    me = shlex.quote(str(Path(__file__).resolve()))
    shims = {"python": f'exec {shlex.quote(sys.executable)} {me} --box-python "$@"',
             "nproc": "echo 32", "pip": "exit 0", "git": "exit 0", "lscpu": "echo 'Model name: a Mac'",
             "df": 'case "$*" in *--output=avail*) echo Avail; echo "${TPEAK_SMOKE_FREE_GB:-500}G";; '
                   '*) echo "sandbox 500G 100G 400G 20% /root";; esac',
             "nvidia-smi": "echo 'a CPU standing in for cuda:0, 0 MiB, 0, 0, 0'",
             "sha256sum": f'exec {shlex.quote(sys.executable)} -c "import hashlib,sys; '
                          f'[print(hashlib.sha256(open(p,\'rb\').read()).hexdigest() + \'  \' + p) for p in sys.argv[1:]]" "$@"'}
    for name, body in shims.items():
        (root / "bin" / name).write_text(f"#!/bin/sh\n{body}\n")
        (root / "bin" / name).chmod(0o755)
    box_env = {"PATH": f"{root / 'bin'}:/usr/bin:/bin", "HOME": str(root),
               "TC1_BOX": env["TC1_BOX"], "TC1_RUN_ID": "tpeak-smoke", "TC1_RUN_NONCE": RUN_NONCE,
               "TC1_DEADLINE_EPOCH": "0", "TC1_INSTANCE_ID": "0", "E4B_SHA": E4B_SHA, "GNF4_SHA": env["GNF4_SHA"],
               "TPEAK_SMOKE_LOG": str(root / "python_calls.jsonl"), "TPEAK_SMOKE_SNAP": str(root / "hub"),
               "TPEAK_SMOKE_SITE": str(root / "site"), **more_env}
    return w, runner, box_env


def _calls(root):
    log = root / "python_calls.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _rehearse(root, **more_env):
    w, runner, env = _stage(root, **more_env)
    with open(w / "outer.log", "w") as outer:                             # nohup env $PASS bash $RUNNER > outer.log
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=3600)
    return types.SimpleNamespace(root=root, w=w, rc=done.returncode, calls=_calls(root), env=env)


def _evidence(w):
    logs = "".join(f"\n--- logs/{p.name} (tail)\n" + "\n".join(p.read_text(errors="replace").splitlines()[-15:])
                   for p in sorted((w / "logs").glob("*.log")))
    summary = (w / "summary.txt").read_text() if (w / "summary.txt").exists() else "(no summary.txt)"
    outer = (w / "outer.log").read_text()[-3000:] if (w / "outer.log").exists() else ""
    return f"\n--- summary.txt\n{summary}\n--- outer.log (tail)\n{outer}{logs}"


def _exit_files(run, code):
    w = run.w
    assert run.rc == code, f"tpeak_run.sh exited {run.rc}, not {code}{_evidence(w)}"
    assert (w / f"TC1_EXIT_CODE.{RUN_NONCE}").read_text().strip() == str(code)
    assert (w / f"TC1_SUCCESS.{RUN_NONCE}").exists() == (code == 0) and (w / f"TP_DONE.{RUN_NONCE}").exists()
    assert not (run.root / "tpeak-work").exists(), "finish removes the work directory on every exit"
    return (w / "summary.txt").read_text()


def _arms(run):
    return [c["argv"][c["argv"].index("--arm") + 1] for c in run.calls if c["argv"][:2] == ["tpeak_census.py", "arm"]]


def box_pins():
    """{package: version} that tpeak_run.sh installs on the box, read from its pip line."""
    run = (TPEAK / "tpeak_run.sh").read_text()
    return {name: re.search(rf'"{name}==([0-9][0-9.]*)"', run).group(1) for name in ("transformers", "bitsandbytes")}


def _need_box_versions():
    pins = box_pins()
    got = {}
    for name in pins:
        try:
            got[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            got[name] = None
    if got != pins:
        pytest.skip(f"the box installs {pins}; this environment has {got}, and the rehearsal runs the box's configuration")


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    """One rehearsal of the whole box side, shared by the tests that read what it left."""
    pytest.importorskip("transformers")
    pytest.importorskip("bitsandbytes")
    _need_box_versions()
    return _rehearse(tmp_path_factory.mktemp("tpeak_box"))


def _module(name):
    spec = importlib.util.spec_from_file_location(name, TPEAK / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _staged(box, name):
    """The staged copy of a kit module, as the box ran it (the reducer's layer count is the tiny model's)."""
    spec = importlib.util.spec_from_file_location(f"{name}_staged", box.w / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _receipt(box, name):
    p = box.w / "receipts" / f"{name}.json"
    assert p.exists(), f"no receipt for {name}{_evidence(box.w)}"
    return json.loads(p.read_text())


# --------------------------------------------------------------------------- #
# the script and its processes
# --------------------------------------------------------------------------- #

def test_the_box_script_is_valid_bash():
    done = subprocess.run([BASH, "-n", str(TPEAK / "tpeak_run.sh")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_rehearsal_finishes_as_a_finished_box_does(box):
    summary = _exit_files(box, 0)
    assert (box.w / "TC1_RUN_NONCE").read_text().strip() == RUN_NONCE
    for want in ("tpeak tripwire OK (post)", "tpeak tripwire OK (pre)", "prepare rc=0 ", "reduce rc=0 ", "TPEAK done: 9 of 9"):
        assert want in summary, f"{want!r} missing{_evidence(box.w)}"
    tc = _module("tpeak_census")
    for name in tc.ORDER:
        assert re.search(rf"^{name} rc=0 TPEAK_RECEIPT .*\"status\": \"ok\"", summary, re.M), f"{name}{_evidence(box.w)}"
    for log in sorted((box.w / "logs").glob("*.log")):
        assert "Traceback" not in log.read_text(errors="replace"), f"{log.name}{_evidence(box.w)}"
    unseen = [c["argv"] for c in box.calls if not (c["argv"][:3] == ["-m", "pip", "install"] or c["argv"][:1] in (["-"], ["-c"])
                                                  or c["argv"][0].endswith("tp4_alpaca.py")
                                                  or c["argv"][0] in ("tpeak_census.py", "tpeak_reduce.py"))]
    assert not unseen, unseen


def test_the_arms_run_in_the_registered_order_on_their_own_builds(box):
    tc = _module("tpeak_census")
    assert _arms(box) == list(tc.ORDER)
    pre = Path(box.root / "tpeak-work" / "gnf4-pre")
    for c in box.calls:
        if c["argv"][:2] == ["tpeak_census.py", "arm"]:
            name = c["argv"][c["argv"].index("--arm") + 1]
            assert c["pythonpath"] == (str(pre) if tc.ARMS[name]["side"] == "pre" else ""), name
            args = tc._parser().parse_args(c["argv"][1:])
            assert args.tokens == "tokens.json" and args.out == f"receipts/{name}.json" and Path(args.snap).name == QWEN_REV
            assert Path(args.work).parent == box.root / "tpeak-work" / "out", "the adapters stay outside the copied directory"
    pip = [c["argv"] for c in box.calls if c["argv"][:3] == ["-m", "pip", "install"]]
    assert f"git+https://github.com/pjordanandrsn/experts4bit-qlora.git@{E4B_SHA}" in pip[0]
    assert f"git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@{tc.GNF4['post'][0]}" in pip[0]
    assert pip[1][-1] == f"git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@{tc.GNF4['pre'][0]}" and "--no-deps" in pip[1]


# --------------------------------------------------------------------------- #
# the receipts and the reducer
# --------------------------------------------------------------------------- #

def test_every_arm_ran_its_registered_configuration_and_binds(box):
    tc, tr = _module("tpeak_census"), _staged(box, "tpeak_reduce")
    assert tr.N_LAYERS == LAYERS
    recs = tr.load_run(box.w)
    first = recs["fd8"]
    for name in tc.ORDER:
        rec = recs[name]
        assert rec["status"] == "ok", (name, rec.get("why"), rec.get("traceback_tail"))
        why = tr.void_reasons(name, rec, first["tokens_sha256"], first["code"]["experts4bit-qlora"]["commit"])
        assert why == [], (name, why)
        side = tc.ARMS[name]["side"]
        assert rec["code"]["nf4_qlora"]["git_blob"] == tc.GNF4[side][1], name
        assert rec["env"]["TOKEN_BUDGET"] == str(tc.ARMS[name]["rows"] * 128) and rec["env"]["FAST_TRAIN"] == tc.ARMS[name].get("fast", "1")
        for k, v in tc.ARMS[name]["env"].items():
            assert rec["env_final"][k] == v, (name, k)
        assert not set(rec["env_final"]) - set(rec["env"]), f"{name}: variables the arm did not set reached train.py"
        assert rec["census"]["requested_peak_resets"] is True and rec["census"]["errors"] == []
        assert len(rec["census"]["reductions"]) == 8 * 3                  # each micro-batch's backward and each optimizer step
        assert "error" not in rec["estimate"], rec["estimate"]
    assert recs["f32a8"]["facts"]["trainable_by_dtype"].keys() == {"float32"}
    assert {c[3] for c in recs["fd32"]["calls"]} == {"compact_bucketed"} and {c[3] for c in recs["fd8"]["calls"]} == {"padded"}


def test_the_brackets_split_each_backward_layer_by_layer(box):
    """The kinds of one micro-batch's backward, in order: the loss backward, then per layer from the last -- under the reentrant
    checkpoint its recompute, the glue, its MoE backward, its attention backward; with every MoE layer kept, no recompute; under
    Hugging Face's non-reentrant checkpoint (the reference loop) the recompute opens inside the MoE backward and, its forward hook
    never firing (the checkpoint stops the recompute early), runs on to the MoE input's grad."""
    tr = _module("tpeak_reduce")
    recs = tr.load_run(box.w)
    shapes = {"fd8": ("rc", "gl", "moe", "attn"), "fd32": ("rc", "gl", "moe", "attn"), "keep8": ("moe", "attn"),
              "ref8": ("moe", "rc", "attn")}
    for name, per_layer in shapes.items():
        rows = [r for r in recs[name]["rows"] if r["step"] == 3 and r["mb"] == 2]
        kinds = [(r["kind"], r["layer"]) for r in rows]
        i = kinds.index(("loss_bwd", None))
        assert kinds[:i] == [("data", None), ("gap", None), ("fwd", None), ("loss_fwd", None), ("gap", None)], name
        body = kinds[i + 1:i + 1 + len(per_layer) * LAYERS]
        assert body == [(k, la) for la in range(LAYERS - 1, -1, -1) for k in per_layer], name
        assert kinds[i + 1 + len(per_layer) * LAYERS:] == [("gap", None), ("loss_sync", None), ("gap", None), ("optimizer", None),
                                                           ("gap", None)], name


def test_the_live_sets_name_the_delta_and_594_shows_in_the_moe_backward(box):
    tr = _staged(box, "tpeak_reduce")
    recs = tr.load_run(box.w)
    post = [r for r in recs["fd32"]["rows"] if r["step"] == 2 and r["kind"] == "moe"]
    pre = [r for r in recs["pre32"]["rows"] if r["step"] == 2 and r["kind"] == "moe"]
    drops = [b["peak_req"] - a["peak_req"] for a, b in zip(post, pre)]
    assert min(drops) >= 0 and sum(d > 0 for d in drops) >= LAYERS, drops[:8]
    for rec in recs.values():                       # the trace's per-bracket peak is the allocator's own, bracket for bracket
        reduced = [r for r in rec["rows"] if "trace_peak_req" in r and "peak_req" in r]
        assert reduced and all(r["trace_peak_req"] == r["peak_req"] for r in reduced), rec["arm"]
    assert any(r.get("delta", {}).get("PN", 0) > 0 for r in post), "the census never saw a [P, N] delta tensor"
    assert recs["fd32"]["targets"], "no live set was grouped"
    groups = [g["group"] for top in recs["fd32"]["targets"].values() for g in top]
    assert any(g.startswith("delta:") for g in groups) and any(g.startswith("static:") for g in groups)


def test_the_reducer_reads_the_receipts_and_every_verdict_is_computed(box):
    doc = json.loads((box.w / "tpeak_verdict.json").read_text())
    tr = _staged(box, "tpeak_reduce")
    assert doc == json.loads(json.dumps(tr.reduce_run(tr.load_run(box.w)), sort_keys=True))
    assert doc["arms_void"] == {}
    assert doc["verdicts"]["P4"] == "HELD", doc["P4"]           # a CPU repeats itself: the two builds' 8 x 128 step is the same
    assert doc["verdicts"]["P5"] == "HELD" and doc["verdicts"]["P6"] == "HELD", (doc["P5"], doc["P6"])
    assert doc["P5"]["moe_lowered"] >= LAYERS
    assert doc["verdicts"]["P0"] == "HELD"                      # the tiny model is far under Qwen3-30B-A3B's estimate
    assert all(doc["verdicts"][p] in ("HELD", "FALSIFIED") for p in ("P1", "P2", "P3"))
    assert doc["R1"]["rule"] in ("REOPEN", "KEEP") and doc["R2"]["rule"] in ("PROPOSE", "NO CHANGE")
    assert set(doc["R3"]) == {"fd8", "fd32"}


# --------------------------------------------------------------------------- #
# the other exits
# --------------------------------------------------------------------------- #

def test_a_grouped_nf4_gemm_commit_other_than_the_pin_is_refused_before_anything_is_installed(tmp_path):
    drive_default = re.search(r"^GNF4_SHA=\$\{GNF4_SHA:-([0-9a-f]{40})\}$",
                              (REPO / "bench" / "tc1" / "tc1_drive.sh").read_text(), re.M).group(1)
    pin = re.search(r"^GNF4_PIN=([0-9a-f]{40})$", (TPEAK / "tpeak_run.sh").read_text(), re.M).group(1)
    assert drive_default != pin == _template_command()[0]["GNF4_SHA"]
    bad = _rehearse(tmp_path, GNF4_SHA=drive_default)
    summary = _exit_files(bad, 9)
    assert f"PIN REFUSED: GNF4_SHA={drive_default}" in summary and bad.calls == [], summary


def test_a_box_under_the_disk_floor_is_refused_before_anything_is_installed(tmp_path):
    floor = int(re.search(r"^MIN_DISK_GB=(\d+)$", (TPEAK / "tpeak_run.sh").read_text(), re.M).group(1))
    assert _template()["lane_record"]["min_disk_gb"] == floor
    bad = _rehearse(tmp_path, TPEAK_SMOKE_FREE_GB=str(floor - 1))
    summary = _exit_files(bad, 13)
    assert f"BOX REFUSED: {floor - 1} GB free" in summary and bad.calls == [], summary


@pytest.mark.parametrize("fail,code,line", [("dataset", 30, "DATASET FAIL"), ("fetch", 10, "qwen3: FETCH FAILED"),
                                            ("prepare", 31, "prepare rc=1 ")])
def test_a_failed_setup_step_stops_the_box_before_any_arm(tmp_path, fail, code, line):
    bad = _rehearse(tmp_path, TPEAK_SMOKE_FAIL=fail)
    summary = _exit_files(bad, code)
    assert line in summary and _arms(bad) == [], summary


def test_a_first_arm_that_leaves_no_receipt_stops_the_box(tmp_path):
    bad = _rehearse(tmp_path, TPEAK_SMOKE_REPLAY=str(tmp_path / "nothing"), TPEAK_SMOKE_FAIL="fd8")
    summary = _exit_files(bad, 32)
    assert "FIRST ARM LEFT NO RECEIPT: stopping" in summary and _arms(bad) == ["fd8"], summary
    assert not any(c["argv"][:1] == ["tpeak_reduce.py"] for c in bad.calls)


def test_a_later_arm_that_dies_leaves_the_others_and_voids_only_its_cells(box, tmp_path):
    assert box.rc == 0, "needs the finished rehearsal's receipts"
    bad = _rehearse(tmp_path, TPEAK_SMOKE_REPLAY=str(box.w), TPEAK_SMOKE_FAIL="pre32")
    summary = _exit_files(bad, 11)
    assert "pre32 rc=1 " in summary and "TPEAK done: 8 of 9" in summary, summary
    assert _arms(bad) == list(_module("tpeak_census").ORDER)
    doc = json.loads((bad.w / "tpeak_verdict.json").read_text())
    assert doc["arms_void"] == {"pre32": ["no receipt"]}
    assert doc["verdicts"]["P5"] == doc["verdicts"]["P6"] == "VOID" and doc["verdicts"]["P4"] == "HELD"


# --------------------------------------------------------------------------- #
# the stand-ins and the hook point, against the source they stand in for
# --------------------------------------------------------------------------- #

def test_train_py_still_calls_the_census_hook_the_kit_attaches_to():
    """The census attaches to the trainer by replacing census.PhaseClock; it works only while train.py builds its clock from the
    module attribute under TR1_CENSUS=1 and brackets the loop with start/stop/step_start/step_end/write, and builds its loss
    batches through _token_budget_batches from encode_alpaca's rows."""
    src = (REPO / "experts4bit_qlora" / "train.py").read_text()
    for s in ("from . import census as _census", "_clock = _census.PhaseClock() if _census.enabled() else None",
              '_clock.start("optim")', '_clock.start("data")', '_clock.start("forward")', '_clock.start("backward")',
              '_clock.start("loss_sync")', "_clock.step_start()", "_clock.step_end(extra=", "_clock.write(out_path,",
              'data = encode_alpaca(tok, f"train[:{N_TRAIN}]")', 'eval_data = encode_alpaca(tok, f"train[{N_TRAIN}:{N_TRAIN + 64}]")',
              "torch.optim.AdamW(groups, lr=LR)", "torch.nn.utils.clip_grad_norm_(trainable, 1.0)",
              '"token_budget_effective": budget'):
        assert s in src, s
    from experts4bit_qlora import census
    tc = _module("tpeak_census")
    assert {"start", "stop", "step_start", "step_end", "write"} <= set(vars(census.PhaseClock))
    assert set(tc.CLOCK_KIND) >= {"data", "forward", "backward", "loss_sync"}


def test_the_kernel_stand_ins_take_the_shipped_kernels_arguments():
    nf4_real = pytest.importorskip("nf4_grouped", reason="grouped-nf4-gemm is not installed here")
    route_real = pytest.importorskip("nf4_route")
    nf4, route = _kernel_modules()
    for fake_mod, real_mod, names in ((nf4, nf4_real, ("gemm_4bit_grouped", "dgrad_4bit_grouped", "dgrad_eligible", "dequant_ref",
                                                       "to_device_i32")),
                                      (route, route_real, ("train_gemm_route",))):
        for name in names:
            fake = list(inspect.signature(getattr(fake_mod, name)).parameters)
            real = list(inspect.signature(getattr(real_mod, name)).parameters)
            assert real[:len(fake)] == fake, f"{name}: {real} against the stand-in's {fake}"


def test_the_pins_agree_across_the_kit():
    tc = _module("tpeak_census")
    run = (TPEAK / "tpeak_run.sh").read_text()
    tc1 = (REPO / "bench" / "tc1" / "tc1_run.sh").read_text()
    ds = re.search(r"^DS_ALPACA_SHA=([0-9a-f]{64})", run, re.M).group(1)
    assert ds == tc.DS_SHA256 and f"DS_ALPACA_SHA=${{TC1_DS_ALPACA_SHA:-{ds}}}" in tc1
    assert re.search(r"^GNF4_PIN=([0-9a-f]{40})$", run, re.M).group(1) == tc.GNF4["post"][0]
    assert re.search(r"^GNF4_PRE=([0-9a-f]{40})$", run, re.M).group(1) == tc.GNF4["pre"][0]
    assert f"QWEN_REV={QWEN_REV}" in run
    assert box_pins() == {"transformers": "5.18.0", "bitsandbytes": "0.50.2"}


def test_the_manifest_templates_guards_hold_on_this_tree():
    """The launcher refuses a tree in which a guard's pattern is missing."""
    t = _template()
    assert {g["path"] for g in t["guards"]} >= {"bench/tpeak/tpeak_run.sh", "bench/tpeak/tpeak_reduce.py", "bench/tc1/tc1_drive.sh",
                                                "bench/tpeak/TPEAK-PREREG.md", "experts4bit_qlora/train.py"}
    for g in t["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(), f"{g['path']} no longer holds {g['pattern']!r}"
    assert t["work_id"] == "experts4bit-qlora#2213" and t["lane_record"]["status"] == "TEMPLATE_NO_PAID_GO"
    env, _ = _template_command()
    assert env["TC1_RUNNER"] == "tpeak_run.sh" and env["TC1_BOX"] == "A"
    assert sorted(env["TC1_EXTRA_STAGE"].split()) == ["bench/tpeak/tpeak_census.py", "bench/tpeak/tpeak_reduce.py",
                                                       "bench/tpeak/tpeak_run.sh"]
    assert t["lane_record"]["worst_usd"] == round(t["wallclock_h"] * t["usd_per_hour"] + t["download_gb"] * t["max_download_usd_per_gb"], 2)


if __name__ == "__main__":
    if sys.argv[1:2] != ["--box-python"]:
        sys.exit("this file is a pytest module; `--box-python ...` is the sandbox's interpreter")
    sys.exit(_box_python(sys.argv[2:]))
