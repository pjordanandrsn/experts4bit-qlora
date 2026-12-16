# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane FRL's part (b) box kit, rehearsed on a CPU before any paid run (bench/frl/frl_run_steps.sh, FRL-PREREG.md).

The rehearsal runs ``bench/frl/frl_run_steps.sh`` ITSELF in a sandbox: the files the box's manifest stages, copied flat as
``tc1_drive.sh`` copies them, started with the environment ``tc1_drive.sh`` passes and nothing else. Its sixteen
``python frl_measure_steps.py step ...`` processes are real separate processes: the entry point sets TF32 off, hands the
copied ``htg_measure.py`` (HTG Amendment 13's, changed only as FRL-PREREG.md lists) the switch, and runs its real
``main()``: the parser, ``_load`` with the switch at its end, the gate hook, the warm step, the CPU-generator re-init, the
eight steps under Hugging Face's gradient checkpointing and the receipt; then the real ``frl_reduce.py``. The shipped
``enable_hybrid_train``, ``_train_forward``, ``ExpertsLoRA``, ``Experts4bit``, ``target_modules`` and
``placement_manifest`` run under them, in transformers' own ``MixtralForCausalLM`` (a tiny configuration with the real
layer, expert and top-k counts: 32, 8, 2), and ``frl_router``'s switch rebinds its routers.

Stood in for, as HTG's own rehearsal (tests/test_htg_measure_smoke.py at ac6ad7b2) does it: the arena load (a ``meta``
``Experts4bit`` under an ``ExpertsLoRA``), ``enable_hybrid_tier`` (a tier over the tiny model's dense expert weights),
the kernels (dense matrices behind ``nf4_grouped`` / ``cpu_grouped``'s signatures), the tokenizer, ``.to("cuda")`` and
``torch.cuda.*`` (the memory figures from a table), and on the box's side ``pip``, the fetch, the bake, ``nproc``,
``nvidia-smi`` and GNU ``df``; ``brotli`` and ``httpx2`` for the download's decoder check. The ``kernels`` package is
made unimportable in every sandbox process, as on the box (transformers 5.18.0 does not install it).

Also here: the CPU-generator re-init gives the same adapter hashes whatever device the adapters live on (a card is
emulated by a fill that depends on its SM count, as PyTorch's CUDA generator's does), and HTG's own re-init does not.

This file is also the sandbox's ``python``: ``python test_frl_steps_smoke.py --box-python <arguments>``.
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
FRL = REPO / "bench" / "frl"
STEPS = FRL / "steps"
MANIFESTS = FRL / "manifests"
if __name__ == "__main__":
    sys.path.insert(0, str(REPO))

HIDDEN, INTER, HEADS, VOCAB = 16, 16, 2, 512   # the tiny part; Mixtral's 32 layers, 8 experts, top-2 are the real ones
SNAPSHOT_SEED = 20261216
NOT_INSTALLED = ("experts4bit-qlora", "grouped-nf4-gemm")
MIB = 1 << 20
MEM_LEVEL = 20 * 1024 * MIB
MEM_PEAK = {("rows", True): 300 * MIB, ("tokens", True): 236 * MIB, ("rows", False): 200 * MIB,
            ("tokens", False): 136 * MIB}
E4B_SHA, RUN_NONCE = "e4b0" * 10, "5m0ke" * 8
GNF4_PIN = "30adb1bfa76f95f9ce4a4c29734b8f36de907eca"
BASH = shutil.which("bash") or "/bin/bash"
BOXES = ("frl-step-mixtral-l40s-1", "frl-step-mixtral-h100nvl-1")
SEEDS = (1689, 2711, 3733)
ORDER = ([(arm, v, s, 1) for s in SEEDS for v in "bf" for arm in "RT"] + [(arm, v, 1689, 2) for v in "bf" for arm in "RT"])


# --------------------------------------------------------------------------- #
# stand-in kernels and tier (HTG's rehearsal's)
# --------------------------------------------------------------------------- #

def _grouped(x, w, sizes, eids, out_dtype, transpose):
    eids = eids.tolist() if torch.is_tensor(eids) else list(eids)
    sizes = [int(s) for s in sizes]
    assert len(sizes) == len(eids) and min(sizes) >= 1, "one expert id per group, no empty group"
    assert sum(sizes) == x.shape[0], "the plan's sizes must cover every row it hands the kernel"
    outs, r = [], 0
    for s, e in zip(sizes, eids):
        m = w[e].float()
        outs.append(x[r:r + s].float() @ (m if transpose else m.t()))
        r += s
    return torch.cat(outs).to(out_dtype)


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
        return _grouped(a, packed, sizes, expert_ids, torch.float32, False)

    def dgrad_nf4_grouped_cpu(g, packed, absmax, sizes, expert_ids, *, threads=0):
        return _grouped(g, packed, sizes, expert_ids, torch.float32, True)

    nf4.gemm_4bit_grouped, nf4.dgrad_4bit_grouped = gemm_4bit_grouped, dgrad_4bit_grouped
    cpu.gemv_nf4_grouped_cpu, cpu.dgrad_nf4_grouped_cpu = gemv_nf4_grouped_cpu, dgrad_nf4_grouped_cpu
    cpu.cpu_kernels_available = lambda: True
    return nf4, cpu


_ARENAS = {}


class _SmokeTier:
    """What hybrid_train reads off ``mod._hot_residency`` (HTG's rehearsal's stand-in), dense stacks for packed bytes."""

    def __init__(self, mod, gate_up, down, hot_ids, dram_ids, threads):
        e = mod.num_experts
        hot = torch.as_tensor(hot_ids, dtype=torch.long).unique()
        dram = torch.as_tensor(dram_ids, dtype=torch.long).unique()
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
            setattr(self, f"{tag}_gu_a", torch.zeros(ids.numel(), 1))
            setattr(self, f"{tag}_dn_a", torch.zeros(ids.numel(), 1))


def _real(module_name, attr):
    return getattr(importlib.import_module(module_name), attr)


def _fake_enable_hybrid_tier(model, arena_path, manifest, **kw):
    from experts4bit_qlora.engines import hybrid_train as ht
    from experts4bit_qlora.engines.hot_residency import target_modules
    from experts4bit_qlora.engines.placement import load_manifest
    bound = inspect.signature(_REAL["enable_hybrid_tier"]).bind(model, arena_path, manifest, **kw)
    bound.apply_defaults()
    assert Path(arena_path).is_file(), f"no arena at {arena_path!r}"
    bank = _ARENAS[str(Path(arena_path).resolve())]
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
            with torch.no_grad():
                out = _REAL["_train_forward"](_st, None, hidden, top_k_index, top_k_weights)
            return out if residual is None else out + residual

        mod.forward = _serve
    assert ht._gather_mode() in ("rows", "tokens")
    return len(mods)


FAMILY_FIXTURE = "mixtral-8x7b-instruct-v0.1"
TOPOLOGY = REPO / "tests" / "fixtures" / "topology_controls"


def _fake_load_moe_4bit_streaming(*args, **kwargs):
    from transformers import AutoConfig, AutoModelForCausalLM

    from experts4bit_qlora import Experts4bit
    from experts4bit_qlora.lora import ExpertsLoRA
    bound = inspect.signature(_REAL["load_moe_4bit_streaming"]).bind(*args, **kwargs)
    bound.apply_defaults()
    a = bound.arguments
    assert Path(a["model_id"]).is_dir() and (Path(a["model_id"]) / "config.json").is_file(), "the pinned snapshot"
    assert a["device"] == "cuda" and a["quant_type"] == "nf4" and not a["offload"]
    assert a["arena"] and Path(a["arena"]).is_file() and a["arena_train"], "HTG's arena load, for training"
    rng = torch.get_rng_state()
    torch.manual_seed(SNAPSHOT_SEED)
    full = AutoConfig.from_pretrained(a["model_id"])
    cfg = AutoConfig.from_pretrained(a["model_id"])
    for key, value in {"vocab_size": VOCAB, "hidden_size": HIDDEN, "num_attention_heads": HEADS,
                       "num_key_value_heads": HEADS, "intermediate_size": INTER, "max_position_embeddings": 256}.items():
        setattr(cfg, key, value)
    model = AutoModelForCausalLM.from_config(cfg).to(a["dtype"])
    torch.set_rng_state(rng)
    bank = []
    for layer in model.model.layers:
        dense = layer.mlp.experts
        bank.append((dense.gate_up_proj.detach().clone(), dense.down_proj.detach().clone()))
        experts = Experts4bit(num_experts=cfg.num_local_experts, hidden_dim=HIDDEN, intermediate_dim=INTER,
                              has_gate=True, activation=torch.nn.functional.silu, compute_dtype=a["dtype"],
                              quant_type=a["quant_type"], blocksize=min(a["blocksize"], HIDDEN), device="meta")
        layer.mlp.experts = ExpertsLoRA(experts, r=a["r"], alpha=a["alpha"], dtype=a["dtype"])
    for name, p in model.named_parameters():
        if "lora" not in name:
            p.requires_grad_(False)
    _ARENAS[str(Path(a["arena"]).resolve())] = bank
    return model, full


class _Meter:
    def __init__(self):
        self.resets, self.last = 0, None

    def reset_peak_memory_stats(self, *a):
        self.resets += 1
        self.last = None

    def memory_allocated(self, *a):
        return MEM_LEVEL

    def max_memory_allocated(self, *a):
        return MEM_LEVEL if self.last is None else MEM_LEVEL + MEM_PEAK[self.last]


def _cpu_for_cuda(x):
    return "cpu" if isinstance(x, str) and x.startswith("cuda") else x


_REAL = {}


def install_fakes(mp, *, tripwire=False):
    """Everything this file stands in for, through one ``pytest.MonkeyPatch``."""
    import experts4bit_qlora
    import transformers
    from experts4bit_qlora.engines import hybrid as hy
    from experts4bit_qlora.engines import hybrid_train as ht
    if not _REAL:
        _REAL.update(enable_hybrid_tier=hy.enable_hybrid_tier, _train_forward=ht._train_forward,
                     load_moe_4bit_streaming=_real("experts4bit_qlora.loader", "load_moe_4bit_streaming"),
                     version=importlib.metadata.version, to=torch.Tensor.to)
    mp.setitem(sys.modules, "kernels", None)               # the box installs no kernels package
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
    def metered(*args, **kwargs):
        out = train_forward(*args, **kwargs)
        bound = inspect.signature(train_forward).bind(*args, **kwargs)
        bound.apply_defaults()
        meter.last = (bound.arguments["gather"], torch.is_grad_enabled())
        return out

    mp.setattr(ht, "_train_forward", metered)
    for name in ("reset_peak_memory_stats", "memory_allocated", "max_memory_allocated"):
        mp.setattr(torch.cuda, name, getattr(meter, name))
    mp.setattr(torch.cuda, "synchronize", lambda *a: None)
    mp.setattr(torch.cuda, "get_device_name", lambda *a: os.environ.get("FRL_SMOKE_CARD", "a CPU standing in"))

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
    if tripwire:                               # what only the box can answer: CUDA, the installed commits, the pins
        pins = {"experts4bit-qlora": os.environ.get("FRL_SMOKE_INSTALLED_E4B", os.environ["E4B_SHA"]),
                "grouped-nf4-gemm": os.environ["GNF4_SHA"]}
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 9))
        distribution = importlib.metadata.distribution

        def pinned(name):
            if name not in pins:
                return distribution(name)
            return types.SimpleNamespace(version="0+not.installed.here", read_text=lambda fn: json.dumps(
                {"vcs_info": {"commit_id": pins[name]}}) if fn == "direct_url.json" else None)

        def box_version(name):
            return {"transformers": "5.18.0", "bitsandbytes": "0.50.2"}.get(name) or version(name)

        mp.setattr(importlib.metadata, "distribution", pinned)
        mp.setattr(importlib.metadata, "version", box_version)
        bake = types.ModuleType("nvme_bake_nf4")
        bake.bake_nf4 = lambda snapshot, out, **kw: None
        mp.setitem(sys.modules, "nvme_bake_nf4", bake)
        if os.environ.get("FRL_SMOKE_FAIL") == "kernels":
            mp.setitem(sys.modules, "kernels", types.ModuleType("kernels"))
    return meter


# --------------------------------------------------------------------------- #
# the download's decoder check (RLG Amendment 1's block): brotli and httpx2
# --------------------------------------------------------------------------- #

BROTLI_NEW, BROTLI_OLD, HTTPX2_VERSION = "1.2.1", "1.1.0", "2.18.1"
DECODE_CHUNK = 2 ** 20
BROTLI_INSTALL = ["-m", "pip", "install", "-q", "--no-input", "--prefer-binary", "brotli>=1.2.0"]


def _decoder_modules(old):
    brotli = types.ModuleType("brotli")
    brotli.error = type("error", (Exception,), {})
    brotli.compress = lambda data, **kw: b"BR\0" + zlib.compress(bytes(data))

    class Decompressor:
        def __init__(self):
            self._z, self._out, self._seen = zlib.decompressobj(), b"", False

        def _feed(self, data):
            if data:
                if not self._seen:
                    data, self._seen = data[3:], True
                self._out += self._z.decompress(data)

        def process(self, *args, **kwargs):
            if old:
                if kwargs:
                    raise TypeError("process() takes no keyword arguments")
                self._feed(*args)
                out, self._out = self._out, b""
                return out
            (data,) = args
            limit = kwargs.pop("output_buffer_limit", None)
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
            piece = d.process(self._raw, output_buffer_limit=limit)
            while piece:
                pieces.append(piece)
                piece = d.process(b"", output_buffer_limit=limit)
            return b"".join(pieces)

    httpx2.Response = Response
    return brotli, httpx2


# --------------------------------------------------------------------------- #
# the sandbox's ``python``
# --------------------------------------------------------------------------- #

def _kind(argv):
    if argv[:3] == ["-m", "pip", "install"]:
        return "brotli install" if argv == BROTLI_INSTALL else "install"
    if argv == ["-"]:
        return "tripwire"
    if argv[0] == "-c":
        for token, kind in (("httpx2", "decoder check"), ("snapshot_download", "fetch"), ("bake_nf4", "bake")):
            if token in argv[1]:
                return kind
    return {"frl_measure_steps.py": "measure", "frl_reduce.py": "reduce", "htg_family.py": "family"}.get(argv[0],
                                                                                                     repr(argv))


def _box_python(argv):
    """One ``python ...`` call of frl_run_steps.sh. Every call is logged; a call this file has not seen exits 97."""
    with open(os.environ["FRL_SMOKE_LOG"], "a") as f:
        f.write(json.dumps({"argv": argv, "gather": os.environ.get("E4B_HYBRID_TRAIN_GATHER"),
                            "router": os.environ.get("FRL_ROUTER"), "cwd": os.getcwd()}) + "\n")
    mp = pytest.MonkeyPatch()
    fail = os.environ.get("FRL_SMOKE_FAIL")
    if argv[:3] == ["-m", "pip", "install"]:
        return 0
    if argv[0] == "frl_measure_steps.py" and os.environ.get("FRL_SMOKE_REPLAY"):
        out = argv[argv.index("--out") + 1]
        if Path(out).stem == fail:
            print("RuntimeError: the smoke test's injected failure", file=sys.stderr)
            return 1
        shutil.copy(Path(os.environ["FRL_SMOKE_REPLAY"]) / out, out)
        print("HTG_RECEIPT replayed " + out)
        return 0
    if argv == ["-"] or argv[0] == "frl_measure_steps.py":
        globals()["torch"] = importlib.import_module("torch")
    if argv == ["-"]:
        install_fakes(mp, tripwire=True)
        sys.path.insert(0, os.getcwd())                    # `python -` reads the working directory first
        exec(compile(sys.stdin.read(), "<frl_run_steps.sh tripwire>", "exec"), {"__name__": "__main__"})
        return 0
    if argv[0] == "-c" and "httpx2" in argv[1]:
        old = fail == "brotli"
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
        exec(compile(argv[1], "<frl_run_steps.sh decoder check>", "exec"), {"__name__": "__main__"})
        return 0
    if argv[0] == "-c" and "snapshot_download" in argv[1]:
        real = _real("huggingface_hub", "snapshot_download")
        attempts = []

        def note(**event):
            with open(Path(os.environ["FRL_SMOKE_LOG"]).with_name("fetch_events.jsonl"), "a") as f:
                f.write(json.dumps({"pid": os.getpid(), **event}) + "\n")

        def snapshot_download(*a, **k):
            inspect.signature(real).bind(*a, **k)
            attempts.append(len(attempts) + 1)
            note(attempt=attempts[-1])
            if fail == "fetch" or attempts[-1] <= int(os.environ.get("FRL_SMOKE_FETCH_FAILS", 0)):
                raise RuntimeError("the smoke test's injected failure")
            pin = json.loads((TOPOLOGY / "SOURCES.json").read_text())[FAMILY_FIXTURE]
            assert (pin["repo"], pin["revision"]) == (a[0], k["revision"]), "the fetch is not the pinned revision"
            snap = Path(os.environ["FRL_SMOKE_SNAP"]) / a[0].replace("/", "--") / "snapshots" / k["revision"]
            snap.mkdir(parents=True)
            shutil.copy(TOPOLOGY / FAMILY_FIXTURE / "config.json", snap / "config.json")
            return str(snap)

        mp.setattr(sys.modules["huggingface_hub"], "snapshot_download", snapshot_download)
        mp.setattr(time, "sleep", lambda seconds: note(sleep=seconds))
        exec(compile(argv[1], "<frl_run_steps.sh fetch>", "exec"), {"__name__": "__main__"})
        return 0
    if argv[0] == "-c" and "bake_nf4" in argv[1]:
        def bake_nf4(snapshot, out, **kw):
            assert Path(snapshot).is_dir(), f"bake: no snapshot at {snapshot!r}"
            assert kw == {"moe": "block_sparse_moe", "proj": ("w1", "w3", "w2")}, kw
            if fail == "bake":
                raise RuntimeError("the smoke test's injected failure")
            Path(out).write_bytes(b"not an arena: the smoke test's expert weights live in the loader stand-in\n")
            print(f"bake_nf4 stand-in wrote {out}")

        bake = types.ModuleType("nvme_bake_nf4")
        bake.bake_nf4 = bake_nf4
        mp.setitem(sys.modules, "nvme_bake_nf4", bake)
        exec(compile(argv[1], "<frl_run_steps.sh bake>", "exec"), {"__name__": "__main__"})
        return 0
    if argv[0] == "htg_family.py":
        sys.argv = list(argv)
        try:
            runpy.run_path(argv[0], run_name="__main__")
        except SystemExit as exc:
            return exc.code if isinstance(exc.code, int) else 1
        return 0
    if argv[0] in ("frl_measure_steps.py", "frl_reduce.py"):
        if argv[0] == "frl_measure_steps.py":
            install_fakes(mp)
        sys.argv = list(argv)
        try:
            runpy.run_path(argv[0], run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
        return 0
    print(f"smoke: frl_run_steps.sh called python in a way this test has not seen: {argv!r}", file=sys.stderr)
    return 97


# --------------------------------------------------------------------------- #
# the sandbox: what tc1_drive.sh stages, where it stages it, started as it starts it
# --------------------------------------------------------------------------- #

def _manifest(box=BOXES[0]):
    return json.loads((MANIFESTS / f"{box}.json").read_text())


def _command(box=BOXES[0]):
    words = shlex.split(_manifest(box)["command"])
    env = dict(w.split("=", 1) for w in words if re.match(r"^[A-Z0-9_]+=", w))
    return env, [w for w in words if not re.match(r"^[A-Z0-9_]+=", w)]


def _stage(root, box=BOXES[0], **more_env):
    env, driver = _command(box)
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"], driver
    w = root / "tc1"
    for d in (w / "logs", w / "data", root / "bin", root / "hub"):
        d.mkdir(parents=True)
    staged = env["TC1_EXTRA_STAGE"].split()
    assert f"bench/frl/{env['TC1_RUNNER']}" in staged, "tc1_drive refuses a runner that is not a staged file"
    for rel in staged:
        shutil.copy(REPO / rel, w / Path(rel).name)
    runner = w / env["TC1_RUNNER"]
    text = runner.read_text()
    assert text.count("W=/root/tc1;") == 1 and " " not in str(root)
    runner.write_text(text.replace("/root/", f"{root}/"))
    me = shlex.quote(str(Path(__file__).resolve()))
    shims = {"python": f'exec {shlex.quote(sys.executable)} {me} --box-python "$@"',
             "nproc": "echo 32", "pip": "exit 0", "git": "exit 0", "lscpu": "echo 'Model name: a CPU'",
             "df": 'case "$*" in *--output=avail*) echo Avail; echo "${FRL_SMOKE_FREE_GB:-500}G";; '
                   '*) echo "sandbox 500G 100G 400G 20% /root";; esac',
             "nvidia-smi": "echo 'a CPU standing in for cuda:0, 0 MiB, 0, 0, 0'"}
    for name, body in shims.items():
        (root / "bin" / name).write_text(f"#!/bin/sh\n{body}\n")
        (root / "bin" / name).chmod(0o755)
    box_env = {"PATH": f"{root / 'bin'}:/usr/bin:/bin", "HOME": str(root),
               "TC1_BOX": env["TC1_BOX"], "TC1_RUN_ID": "frl-smoke", "TC1_RUN_NONCE": RUN_NONCE,
               "TC1_DEADLINE_EPOCH": "0", "TC1_INSTANCE_ID": "0", "E4B_SHA": E4B_SHA, "GNF4_SHA": env["GNF4_SHA"],
               "FRL_SMOKE_LOG": str(root / "python_calls.jsonl"), "FRL_SMOKE_SNAP": str(root / "hub"),
               **{k: os.environ[k] for k in ("OMP_NUM_THREADS",) if k in os.environ}, **more_env}   # a busy CPU's threads
    return w, runner, box_env


def _calls(root):
    log = root / "python_calls.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _run(root, w, runner, env):
    with open(w / "outer.log", "w") as outer:
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=1500)
    return types.SimpleNamespace(root=root, w=w, rc=done.returncode, calls=_calls(root), env=env)


def _rehearse(root, box=BOXES[0], **more_env):
    return _run(root, *_stage(root, box, **more_env))


def _measured(run):
    return [Path(c["argv"][c["argv"].index("--out") + 1]).stem for c in run.calls if c["argv"][0] == "frl_measure_steps.py"]


def _evidence(w):
    logs = "".join(f"\n--- logs/{p.name} (tail)\n" + "\n".join(p.read_text(errors="replace").splitlines()[-12:])
                   for p in sorted((w / "logs").glob("*.log")))
    summary = (w / "summary.txt").read_text() if (w / "summary.txt").exists() else "(no summary.txt)"
    outer = (w / "outer.log").read_text()[-3000:] if (w / "outer.log").exists() else ""
    return f"\n--- summary.txt\n{summary}\n--- outer.log (tail)\n{outer}{logs}"


def _exit_files(run, code):
    w = run.w
    assert run.rc == code, f"frl_run_steps.sh exited {run.rc}, not {code}{_evidence(w)}"
    assert (w / f"TC1_EXIT_CODE.{RUN_NONCE}").read_text().strip() == str(code)
    assert (w / f"TC1_SUCCESS.{RUN_NONCE}").exists() == (code == 0) and (w / f"TP_DONE.{RUN_NONCE}").exists()
    assert (w / "TC1_RUN_NONCE").read_text().strip() == RUN_NONCE
    return (w / "summary.txt").read_text()


def _large_files(root):
    return [str(p.relative_to(root)) for p in root.rglob("*") if p.suffix in (".pt", ".nf4") or "arena" in p.name]


def _tag(key):
    return f"step_{key[0]}_{key[1]}_{key[2]}_{key[3]}"


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    """One rehearsal of the L40S box's whole side, shared by the tests that read what it left."""
    pytest.importorskip("transformers")
    return _rehearse(tmp_path_factory.mktemp("frl_steps"), FRL_SMOKE_CARD="NVIDIA L40S")


# --------------------------------------------------------------------------- #
# the script, rehearsed
# --------------------------------------------------------------------------- #

def test_the_box_script_is_valid_bash():
    done = subprocess.run([BASH, "-n", str(FRL / "frl_run_steps.sh")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_rehearsal_finishes_as_a_finished_box_does(box):
    summary = _exit_files(box, 0)
    assert "frl tripwire OK" in summary and "FRL steps done: 16 of 16 receipts" in summary, summary
    assert "family: mixtral (mistralai/Mixtral-8x7B-Instruct-v0.1 @eba92302a2861cdc0098cc54bc9f17cb2c47eb61, 32 x 8 " \
           "experts), disk floor 160 GB" in summary
    for line in summary.splitlines():
        if re.match(r"^step_\S+ rc=", line) or line.startswith(("bake rc=", "reduce rc=")):
            assert " rc=0 " in line + " ", line
    assert not _large_files(box.root), _large_files(box.root)
    for log in sorted((box.w / "logs").glob("*.log")):
        assert "Traceback" not in log.read_text(errors="replace"), f"{log.name}{_evidence(box.w)}"
    assert sorted(p.name for p in (box.w / "receipts").glob("*.json")) == sorted(f"{_tag(k)}.json" for k in ORDER)
    assert [_kind(c["argv"]) for c in box.calls] == ["family", "install", "tripwire", "brotli install", "decoder check",
                                                     "fetch", "bake"] + ["measure"] * 16 + ["reduce"]


def test_every_process_runs_in_the_registered_order_with_its_gather_router_and_seed(box):
    hm = _module("htg_measure", STEPS / "htg_measure.py")
    got = []
    for c in box.calls:
        if c["argv"][0] != "frl_measure_steps.py":
            continue
        args = hm._parser().parse_args(c["argv"][1:])
        v = "b" if c["router"] == "bf16" else "f" if c["router"] == "fp32" else None
        assert c["gather"] == hm.ARM_FLAG[args.arm] and v is not None, c
        assert (args.stage, args.placement, args.captures, args.threads) == ("step", "A", "captures", 16)
        assert args.out == f"receipts/{_tag((args.arm, v, args.seed, args.draw))}.json"
        arena = (Path(c["cwd"]) / args.arena).resolve()
        assert box.w.resolve() not in arena.parents and arena.name == "mixtral.nf4"
        got.append((args.arm, v, args.seed, args.draw))
    assert got == ORDER
    pip = next(c["argv"] for c in box.calls if c["argv"][:3] == ["-m", "pip", "install"])
    assert f"git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@{GNF4_PIN}" in pip
    assert f"git+https://github.com/pjordanandrsn/experts4bit-qlora.git@{E4B_SHA}" in pip
    assert "transformers==5.18.0" in pip and "bitsandbytes==0.50.2" in pip


def _receipt(run, key):
    path = run.w / "receipts" / f"{_tag(key)}.json"
    assert path.exists(), f"no {path.name}{_evidence(run.w)}"
    return json.loads(path.read_text())


def test_every_receipt_binds_and_carries_the_switch_and_the_steps_records(box):
    fr = _module("frl_reduce", box.w / "frl_reduce.py")
    fam = _module("htg_family", STEPS / "htg_family.py")
    block = fam.expected_block("mixtral")
    hashes = {}
    for key in ORDER:
        rec = _receipt(box, key)
        assert fr.step_binding(rec, key, block, 32) == [], (key, fr.step_binding(rec, key, block, 32))
        frl = rec["frl"]
        variant = "bf16" if key[1] == "b" else "fp32"
        assert frl["router"] == frl["FRL_ROUTER"] == variant and frl["probe_dtype"] == "torch.float32"
        assert frl["tf32_at_start"] == frl["tf32_at_receipt"] == {"allow_tf32": False,
                                                                   "float32_matmul_precision": "highest"}
        assert frl["switch"]["gradient_checkpointing_at_switch"] is False and frl["switch"]["router_hooks_at_switch"] == 0
        assert rec["fixture"] == {"batch": 8, "seq": 128, "seed": key[2]} and frl["seed"] == key[2]
        assert frl["env"]["E4B_TRAIN_DETERMINISTIC"] is None and frl["env"]["E4B_HYBRID_TRAIN_GATHER"] == rec["flag_at_enable"]
        assert len(frl["top_k_sets"]) == 8 and all(len(s) == 32 for s in frl["top_k_sets"])
        assert frl["gate_logits_dtypes"] == [["torch.float32" if variant == "fp32" else "torch.bfloat16"]] * 32
        if variant == "fp32":
            ev = frl["evidence"]
            assert [e["calls"] for e in ev] == frl["gate_calls"], "the copy served every call the gate hook saw"
            assert all(e["bf16_exact"] / e["logits"] < 0.01 and e["weight_bits_equal"] for e in ev)
            assert all(e["weights_dtypes"] == ["torch.float32"] for e in ev), "Mixtral's stock router hands on fp32"
        else:
            assert all(e["rebound"] is False for e in frl["evidence"])
        assert len(frl["adapter_sha256"]) == 4 * 32
        hashes.setdefault(key[2], set()).add(json.dumps(frl["adapter_sha256"]))
        assert rec["peak_allocated_bytes"] == MEM_LEVEL + MEM_PEAK[(rec["flag_at_enable"], True)]
    assert all(len(h) == 1 for h in hashes.values()), "one set of adapters per seed, in every process"
    assert len({h.pop() for h in hashes.values()}) == 3, "and the three seeds re-initialise differently"


def test_the_reducer_reads_the_box_and_a_cpu_repeats_itself(box):
    fr = _module("frl_reduce", box.w / "frl_reduce.py")
    doc = json.loads((box.w / "frl_verdict.json").read_text())
    assert doc == json.loads(json.dumps(fr.reduce_box(box.w))), "the box's own reducer call"
    assert doc["run_void"] == [], doc["run_void"][:5]
    assert all(doc["binds"].values()) and set(doc["numbers"]["repeat"].values()) == {"REPEATS"}
    assert max(doc["numbers"]["repeat_gap"].values()) < 1e-4, "a CPU repeats itself"
    assert doc["verdicts"]["P8"] == "REPORTED" and doc["verdicts"]["P5"] in ("UNTESTED", "HELD", "FALSIFIED")
    assert doc["verdicts"]["P7"] in ("HELD", "FALSIFIED")
    losses = doc["numbers"]["P8"]["losses"]
    assert len(losses) == 16 and losses["Rb_1689_1"][0] > losses["Rb_1689_1"][-1] > 0, "the loss falls"
    assert losses["Rb_1689_1"] != losses["Rb_2711_1"], "the seed sets the token ids and the adapters"
    print("\nfrl steps smoke (tiny Mixtral):", json.dumps({"verdicts": doc["verdicts"], "P5": doc["numbers"]["P5"]}))


def test_the_lane_reads_two_boxes_and_binds_the_seeds_whose_adapters_match(box, tmp_path):
    fr = _module("frl_reduce", box.w / "frl_reduce.py")
    other = tmp_path / "h100"
    shutil.copytree(box.w, other)
    doc = fr.reduce_lane({BOXES[0]: box.w, BOXES[1]: other})
    assert doc["P6"]["numbers"]["matching_seeds"] == list(SEEDS)
    assert doc["P6"]["verdict"] == "UNTESTED", "one CPU's two copies: no cross-card gap to shrink"
    assert all(c == [0] * 8 for c in doc["P8_cross_card"]["counts"].values()) and len(doc["P8_cross_card"]["counts"]) == 12


def test_the_switch_goes_after_the_load_and_before_the_gate_hook_and_gradient_checkpointing():
    """In the copied step stage: ``_load`` ends with the switch, and ``stage_step`` registers the gate hook and then
    enables gradient checkpointing; the switch refuses a router with a hook or a model already checkpointed."""
    src = (STEPS / "htg_measure.py").read_text()
    load = src.split("def _load(", 1)[1].split("\ndef ", 1)[0].rstrip().splitlines()
    assert load[-1].strip() == "return ctx" and load[-2].strip().startswith("FRL.switch(model)"), load[-3:]
    assert "\n".join(load).index("ht.enable_hybrid_train(") < "\n".join(load).index("FRL.switch(model)")
    step = src.split("def stage_step(", 1)[1].split("\ndef ", 1)[0]
    assert step.index("_load(args)") < step.index("_gate_hook(ctx)") < step.index("gradient_checkpointing_enable()")
    hook = src.split("def _gate_hook(", 1)[1].split("    def hook(", 1)[1].split("    for la, layer in", 1)[0]
    assert "idx.detach().clone()" in hook
    for word in (".cpu(", ".item(", ".tolist(", "synchronize(", "float(", "int(", ".numpy("):
        assert word not in hook, f"the gate hook would synchronise: {word}"


@pytest.mark.filterwarnings("ignore:Converting a tensor with requires_grad=True to a scalar")
def test_the_steps_sets_are_copied_after_each_steps_synchronize(monkeypatch, tmp_path):
    """The order inside the loop, recorded: each step's synchronize at its start and at its end, and only then its
    top-2 sets copied to the CPU."""
    hm = _module("htg_measure", STEPS / "htg_measure.py")
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: events.append("sync"))
    real_sets = hm._gate_sets
    monkeypatch.setattr(hm, "_gate_sets", lambda ctx: events.append("sets") or real_sets(ctx))

    from transformers import MixtralConfig
    from transformers.models.mixtral.modeling_mixtral import MixtralTopKRouter
    cfg = MixtralConfig(hidden_size=8, num_local_experts=4, num_experts_per_tok=2)
    gates = torch.nn.ModuleList(MixtralTopKRouter(cfg) for _ in range(2))
    for g in gates:
        torch.nn.init.normal_(g.weight)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gates = gates
            self.lora_w = torch.nn.Parameter(torch.ones(1))
            self.model = types.SimpleNamespace(layers=[types.SimpleNamespace(mlp=types.SimpleNamespace(gate=g))
                                                       for g in gates])

        def forward(self, input_ids, labels):
            h = torch.randn(4, 8) * self.lora_w
            for g in gates:
                g(h)
            return types.SimpleNamespace(loss=(h ** 2).sum())

    ctx = {"torch": torch, "model": Tiny(), "ids": None}
    hm._gate_hook(ctx)
    hm._train_loop(ctx, 3)
    assert events == ["sync", "sync", "sets"] * 3, events
    assert len(ctx["gates"]["steps"]) == 3 and ctx["gates"]["calls"] == [3, 3]


# --------------------------------------------------------------------------- #
# the adapters: a CPU generator, the same hashes whatever the device
# --------------------------------------------------------------------------- #

def _adapter_model():
    """A stack of the loader's adapters (ExpertsLoRA over a meta Experts4bit) at Mixtral's 8 experts, r = 8."""
    from experts4bit_qlora import Experts4bit
    from experts4bit_qlora.lora import ExpertsLoRA
    mods = torch.nn.ModuleList()
    for _ in range(3):
        base = Experts4bit(num_experts=8, hidden_dim=64, intermediate_dim=128, has_gate=True,
                           activation=torch.nn.functional.silu, compute_dtype=torch.bfloat16, quant_type="nf4",
                           blocksize=64, device="meta")
        mods.append(ExpertsLoRA(base, r=8, alpha=16, dtype=torch.bfloat16))
    return mods


class _Card:
    """A card's generator, emulated: a draw INTO a tensor living on the card fills it according to the card's SM count
    (PyTorch's CUDA generator lays a fill out by the number of streaming multiprocessors), here as a roll by it. A draw
    into a CPU tensor from a CPU generator is the real one."""

    def __init__(self, monkeypatch, params, sm):
        self.on_card = {p.data_ptr() for p in params}
        real = torch.Tensor.normal_
        card = self

        def normal_(t, *a, **k):
            out = real(t, *a, **k)
            if t.data_ptr() in card.on_card:
                with torch.no_grad():
                    t.copy_(t.flatten().roll(sm).view_as(t))
            return out

        monkeypatch.setattr(torch.Tensor, "normal_", normal_)


def _hashes_on(monkeypatch, reinit, sm):
    mods = _adapter_model()
    params = [p for m in mods for p in (m.gate_up_lora_A, m.down_lora_A, m.gate_up_lora_B, m.down_lora_B)]
    with monkeypatch.context() as mp:
        if sm is not None:
            _Card(mp, params, sm)
        ctx = {"torch": torch, "model": mods, "seed": 2711}
        reinit(ctx)
    return ctx.get("adapter_sha256") or [[str(i), hashlib.sha256(p.detach().float().numpy().tobytes()).hexdigest()]
                                         for i, p in enumerate(params)]


def test_the_cpu_generator_reinit_gives_the_same_adapter_hashes_on_any_device(monkeypatch):
    hm = _module("htg_measure", STEPS / "htg_measure.py")
    cpu, l40s, h100 = (_hashes_on(monkeypatch, hm._reinit_adapters, sm) for sm in (None, 142, 132))
    assert cpu == l40s == h100 and len(cpu) == 3 * 4
    names = [n for n, _ in cpu]
    assert names[:4] == ["0.gate_up_lora_A", "0.gate_up_lora_B", "0.down_lora_A", "0.down_lora_B"]
    again = _hashes_on(monkeypatch, hm._reinit_adapters, None)
    assert again == cpu, "the same seed, the same adapters"


def test_htgs_own_reinit_draws_on_the_device_and_the_emulated_cards_tell_it(monkeypatch):
    """The emulation has teeth: HTG's re-init (the global generator, drawn into the adapters where they live) gives
    different adapters on the two emulated cards."""
    src = _module("htg_measure_main", REPO / "bench" / "htg" / "htg_measure.py")    # HTG's kit, as main holds it

    def htg_reinit(ctx):
        torch.manual_seed(ctx["seed"])
        for mod in ctx["model"]:
            torch.nn.init.normal_(mod.gate_up_lora_A, std=1.0 / mod.r)
            torch.nn.init.normal_(mod.down_lora_A, std=1.0 / mod.r)
            torch.nn.init.zeros_(mod.gate_up_lora_B)
            torch.nn.init.zeros_(mod.down_lora_B)

    body = inspect.getsource(src._reinit_adapters)
    assert "torch.nn.init.normal_(mod.gate_up_lora_A, std=1.0 / mod.r)" in body, "the stand-in is HTG's draw"
    assert _hashes_on(monkeypatch, htg_reinit, 142) != _hashes_on(monkeypatch, htg_reinit, 132)


# --------------------------------------------------------------------------- #
# the script's other exits
# --------------------------------------------------------------------------- #

def test_a_failed_first_step_stops_the_box(tmp_path):
    bad = _rehearse(tmp_path, FRL_SMOKE_REPLAY=str(tmp_path / "nothing"), FRL_SMOKE_FAIL="step_R_b_1689_1")
    summary = _exit_files(bad, 32)
    assert "FIRST STEP FAILED: stopping" in summary and _measured(bad) == ["step_R_b_1689_1"], summary
    assert not any(c["argv"][0] == "frl_reduce.py" for c in bad.calls) and not _large_files(bad.root)


def test_a_failed_later_step_does_not_stop_the_box_and_voids_what_it_measured(box, tmp_path):
    assert box.rc == 0
    bad = _rehearse(tmp_path, FRL_SMOKE_REPLAY=str(box.w), FRL_SMOKE_FAIL="step_T_f_2711_1")
    summary = _exit_files(bad, 11)
    assert "FRL steps done: 15 of 16 receipts" in summary and _measured(bad) == [_tag(k) for k in ORDER], summary
    doc = json.loads((bad.w / "frl_verdict.json").read_text())
    assert doc["verdicts"]["P5"] == "VOID" and doc["verdicts"]["P7"] == "VOID" and doc["binds"]["Tf_2711_1"] is False
    assert doc["verdicts"]["P8"] == "REPORTED"


def test_a_failed_bake_is_31(tmp_path):
    bad = _rehearse(tmp_path, FRL_SMOKE_FAIL="bake")
    summary = _exit_files(bad, 31)
    assert "bake rc=1 " in summary and _measured(bad) == [] and not _large_files(bad.root), summary


def test_a_grouped_nf4_gemm_commit_other_than_the_pin_is_refused_before_anything_is_installed(tmp_path):
    assert re.search(r"^GNF4_PIN=([0-9a-f]{40})$", (FRL / "frl_run_steps.sh").read_text(), re.M).group(1) == GNF4_PIN
    assert _command()[0]["GNF4_SHA"] == GNF4_PIN == _command(BOXES[1])[0]["GNF4_SHA"]
    assert f"`{GNF4_PIN}`" in (FRL / "FRL-PREREG.md").read_text()
    drive_default = re.search(r"^GNF4_SHA=\$\{GNF4_SHA:-([0-9a-f]{40})\}$",
                              (REPO / "bench" / "tc1" / "tc1_drive.sh").read_text(), re.M).group(1)
    bad = _rehearse(tmp_path, GNF4_SHA=drive_default)
    summary = _exit_files(bad, 9)
    assert f"PIN REFUSED: GNF4_SHA={drive_default}" in summary and bad.calls == [], summary


@pytest.mark.parametrize("staged", [None, "HTG_FAMILY=olmoe\n", "HTG_FAMILY=gptoss\n", "HTG_FAMILY=mixtral\nX=1\n"])
def test_a_box_without_mixtrals_family_file_is_refused_before_the_install(tmp_path, staged):
    w, runner, env = _stage(tmp_path)
    if staged is None:
        (w / "htg_family.env").unlink()
    else:
        (w / "htg_family.env").write_text(staged)
    bad = _run(tmp_path, w, runner, env)
    summary = _exit_files(bad, 9)
    assert "FAMILY REFUSED: " in summary, summary
    assert all(c["argv"][0] == "htg_family.py" for c in bad.calls), "nothing installed or fetched"


def test_a_box_under_the_disk_floor_is_refused_before_anything_is_installed(tmp_path):
    floor = _manifest()["lane_record"]["min_disk_gb"]
    assert floor == _module("htg_family", STEPS / "htg_family.py").FAMILIES["mixtral"]["min_disk_gb"] == 160
    bad = _rehearse(tmp_path, FRL_SMOKE_FREE_GB=str(floor - 1))
    summary = _exit_files(bad, 13)
    assert f"BOX REFUSED: {floor - 1} GB free" in summary and f"< {floor} GB" in summary
    assert [c["argv"][0] for c in bad.calls] == ["htg_family.py"]


def test_an_e4b_commit_other_than_the_launch_commit_or_the_kernels_package_fails_the_tripwire(tmp_path):
    bad = _rehearse(tmp_path / "e4b", FRL_SMOKE_INSTALLED_E4B="f" * 40)
    assert "TRIPWIRE FAIL" in _exit_files(bad, 9) and "installed " + "f" * 40 in (bad.w / "logs" / "tripwire.log").read_text()
    bad = _rehearse(tmp_path / "kernels", FRL_SMOKE_FAIL="kernels")
    assert "TRIPWIRE FAIL" in _exit_files(bad, 9)
    assert "the kernels package imports" in (bad.w / "logs" / "tripwire.log").read_text()
    assert not any(_kind(c["argv"]) == "fetch" for c in bad.calls)


def test_a_fetch_that_fails_once_is_retried_and_three_failures_are_10(tmp_path):
    run = _rehearse(tmp_path / "once", FRL_SMOKE_FETCH_FAILS="1", FRL_SMOKE_FAIL="bake")
    summary = _exit_files(run, 31)
    assert re.search(r"^mixtral: fetched .+ on attempt 2 of 3$", summary, re.M), summary
    bad = _rehearse(tmp_path / "thrice", FRL_SMOKE_FAIL="fetch")
    assert "mixtral: FETCH FAILED" in _exit_files(bad, 10) and _measured(bad) == []
    old = _rehearse(tmp_path / "brotli", FRL_SMOKE_FAIL="brotli")
    assert "mixtral: FETCH DEPS FAILED" in _exit_files(old, 10)
    assert [_kind(c["argv"]) for c in old.calls] == ["family", "install", "tripwire", "brotli install", "decoder check"]


def test_the_box_codes_are_the_source_kits_and_borrow_no_host_code():
    script = (FRL / "frl_run_steps.sh").read_text()
    codes = sorted({int(c) for c in re.findall(r"finish (\d+)", script)})
    assert codes == [0, 9, 10, 11, 13, 31, 32], codes
    assert script.count("finish 13") == 1


# --------------------------------------------------------------------------- #
# the two steps manifests
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name,card,rate,worst", [(BOXES[0], "L40S", 1.0, 5.5), (BOXES[1], "H100 NVL", 3.5, 14.25)])
def test_each_steps_manifest_is_the_registrations_box(name, card, rate, worst):
    m = _manifest(name)
    env, driver = _command(name)
    assert m["run_id"] == name and m["work_id"] == "experts4bit-qlora#2224" and name in m["preregistration"]
    assert f"| {name} | {card} |" in (FRL / "FRL-PREREG.md").read_text()
    assert (m["gpu"], m["usd_per_hour"], m["wallclock_h"], m["download_gb"]) == (card, rate, 3.5, 100)
    assert m["lane_record"]["worst_usd"] == worst == round(m["wallclock_h"] * m["usd_per_hour"]
                                                           + m["download_gb"] * m["max_download_usd_per_gb"], 2)
    assert m["lane_record"]["status"] == "TEMPLATE_NO_PAID_GO" and m["lane_record"]["min_disk_gb"] == 160
    assert m["lane_record"]["min_disk_gb"] <= m["vast_disk_gb"] - 20 and m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"]
    assert m["image"] == "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel" and "E4B_SHA" not in env
    staged = env["TC1_EXTRA_STAGE"].split()
    assert staged == ["bench/frl/frl_run_steps.sh", "bench/frl/frl_measure_steps.py", "bench/frl/frl_router.py",
                      "bench/frl/frl_reduce.py", "bench/frl/steps/htg_measure.py", "bench/frl/steps/htg_family.py",
                      "bench/frl/steps/family-mixtral/htg_family.env"]
    assert len({Path(f).name for f in staged}) == len(staged), "tc1_drive copies flat"
    for g in m["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(), f"{g['path']} no longer holds {g['pattern']!r}"


if __name__ == "__main__":
    if sys.argv[1:2] != ["--box-python"]:
        sys.exit("this file is a pytest module; `--box-python ...` is the sandbox's interpreter")
    sys.exit(_box_python(sys.argv[2:]))
