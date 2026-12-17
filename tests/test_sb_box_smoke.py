# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane SB's Qwen box (Amendment 2), rehearsed on a CPU before any paid run (bench/shared-basis/).

The rehearsal runs ``bench/shared-basis/sb_run.sh`` ITSELF in a sandbox: the files ``tc1_drive.sh`` stages (its own
STAGE line and the manifest template's TC1_EXTRA_STAGE), copied flat as it copies them, started with the environment
``tc1_drive.sh`` passes and nothing else. Every ``python ...`` the script runs is a real separate process:
``tp4_alpaca.py`` builds the dataset with its real code, ``sb_train.py`` trains two runs with real optimizer steps on
transformers' own ``Qwen3MoeForCausalLM`` (a tiny configuration with the real model's 48 layers, 128 experts and top-8)
and writes real safetensors snapshots, and ``sb_analyze.py`` reads them in 24 real background processes, merges the
fragments and reduces them. The shipped ``enable_hybrid_train``, ``_train_forward``, ``ExpertsLoRA``, ``Experts4bit``,
``target_modules`` and ``placement_manifest`` run under the trainer.

Short rehearsals after it walk every exit the script has: 13 (the disk floor), 9 (a grouped-nf4-gemm commit that is
not the pin; a staged file that is not its pinned bytes), 10 (the fetch), 31 (the bake), 33 (the dataset), 34 (run Q1
failing), 11 (run Q2 failing; an analysis process failing) and 35 (no verdict). The ones after Q1 replay the finished
rehearsal's training instead of training again.

Changed in the staged copy of the box script, each asserted to occur exactly once: ``/root/`` becomes the sandbox;
the registered steps (1,000, snapshots after 100, 300 and 1,000) become 6 (after 2, 4 and 6); the registered sha256 of
tp4_alpaca.py's output becomes that of the stand-in source's. So the rehearsal's verdict is not a reading (its steps are
not the registered ones), and a test shows that the steps are the only reason.

Stood in for, because a Mac has none of them: the loader (the tiny model, wrapped as ``arena_train=True`` wraps it),
``enable_hybrid_tier`` (a tier over that model's own dense expert weights), the kernels (dense matrices behind
``nf4_grouped`` / ``cpu_grouped``'s signatures), the tokenizer (bytes), ``torch.cuda`` and the two distributions not
installed here; on the box's side, ``pip``, the model fetch, the bake, the dataset download (a 51,760-row stand-in that
tp4_alpaca.py's real build accepts once its pinned sha256 is set to the stand-in's), ``nproc``, ``nvidia-smi`` and GNU
``df``. Not reached from here: the real loader, tier, arena, kernels and tokenizer; CUDA; ``tc1_drive.sh`` itself.

This file is also the sandbox's ``python``: ``python test_sb_box_smoke.py --box-python <arguments>``.
"""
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
import types
from pathlib import Path

import pytest

if __name__ == "__main__":
    torch = None
else:
    torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
SB = REPO / "bench" / "shared-basis"
if __name__ == "__main__":
    sys.path.insert(0, str(REPO))

LAYERS, EXPERTS, TOP_K = 48, 128, 8            # Qwen3-30B-A3B's counts
HIDDEN, INTER, HEADS, VOCAB = 64, 32, 2, 512   # the tiny part
ROUTED_EVERY = 5                               # the routers score every fifth expert (as HTG's rehearsal)
SNAPSHOT_SEED = 20261216
NOT_INSTALLED = ("experts4bit-qlora", "grouped-nf4-gemm")
E4B_SHA, RUN_NONCE = "e4b0" * 10, "5b5m0ke0" * 8
QWEN_REV = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
BASH = shutil.which("bash") or "/bin/bash"
SMOKE_STEPS = {"STEPS": 6, "SNAPS_Q1": "0 2 4 6", "SNAPS_Q2": "0 6", "EARLY": 2, "MID": 4}
REGISTERED_STEPS_LINE = 'STEPS=1000; SNAPS_Q1="0 100 300 1000"; SNAPS_Q2="0 1000"; EARLY=100; MID=300'
SMOKE_STEPS_LINE = 'STEPS=6; SNAPS_Q1="0 2 4 6"; SNAPS_Q2="0 6"; EARLY=2; MID=4'
DS_LINE = re.compile(r"^DS_ALPACA_SHA=([0-9a-f]{64})", re.MULTILINE)


# --------------------------------------------------------------------------- #
# stand-in kernels and tier (HTG's rehearsal's, tests/test_hybrid_token_gather.py's method)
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
    """What hybrid_train reads off ``mod._hot_residency``, over dense stacks (HTG's rehearsal's stand-in)."""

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


_REAL = {}


def _fake_enable_hybrid_tier(model, arena_path, manifest, **kw):
    from experts4bit_qlora.engines.hot_residency import target_modules
    bound = inspect.signature(_REAL["enable_hybrid_tier"]).bind(model, arena_path, manifest, **kw)
    bound.apply_defaults()
    assert Path(arena_path).is_file(), f"no arena at {arena_path!r}"
    bank = _ARENAS[str(Path(arena_path).resolve())]
    per_layer = {}
    for tier_name, pairs in manifest["tiers"].items():
        for layer, e in pairs:
            per_layer.setdefault(int(layer), {"vram": [], "dram": [], "nvme": []})[tier_name].append(int(e))
    mods = target_modules(model)
    for i, mod in enumerate(mods):
        place = per_layer.get(i, {"vram": [], "dram": [], "nvme": []})
        assert not place["dram"] and not place["nvme"], "Amendment 2 places every expert on the GPU"
        st = _SmokeTier(mod, *bank[i], place["vram"], place["dram"], bound.arguments["threads"])
        mod._e4b_hot_ref = mod.forward
        mod._hot_residency = st

        def _serve(hidden, top_k_index, top_k_weights, residual=None, _st=st):
            with torch.no_grad():
                out = _REAL["_train_forward"](_st, None, hidden, top_k_index, top_k_weights)
            return out if residual is None else out + residual

        mod.forward = _serve
    return len(mods)


def _fake_load_moe_4bit_streaming(*args, **kwargs):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from experts4bit_qlora import Experts4bit
    from experts4bit_qlora.lora import ExpertsLoRA
    bound = inspect.signature(_REAL["load_moe_4bit_streaming"]).bind(*args, **kwargs)
    bound.apply_defaults()
    a = bound.arguments
    assert Path(a["model_id"]).is_dir(), f"no snapshot at {a['model_id']!r}"
    assert a["device"] == "cuda" and a["quant_type"] == "nf4" and not a["offload"]
    assert a["arena"] and Path(a["arena"]).is_file() and a["arena_train"]
    assert a["dtype"] == torch.bfloat16 and a["r"] == 8 and a["alpha"] == 16
    rng = torch.get_rng_state()
    torch.manual_seed(SNAPSHOT_SEED)
    cfg = Qwen3MoeConfig(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=INTER, moe_intermediate_size=INTER,
                         num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=HEADS,
                         max_position_embeddings=256, num_experts=EXPERTS, num_experts_per_tok=TOP_K,
                         decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True)
    model = Qwen3MoeForCausalLM(cfg).to(a["dtype"])
    torch.set_rng_state(rng)
    quiet = torch.ones(EXPERTS, dtype=torch.bool)
    quiet[::ROUTED_EVERY] = False
    bank = []
    for layer in model.model.layers:
        with torch.no_grad():
            layer.mlp.gate.weight[quiet] = 0
        dense = layer.mlp.experts
        bank.append((dense.gate_up_proj.detach().clone(), dense.down_proj.detach().clone()))
        experts = Experts4bit(num_experts=EXPERTS, hidden_dim=HIDDEN, intermediate_dim=INTER, has_gate=True,
                              activation=torch.nn.functional.silu, compute_dtype=a["dtype"],
                              quant_type=a["quant_type"], blocksize=min(a["blocksize"], HIDDEN, INTER), device="meta")
        layer.mlp.experts = ExpertsLoRA(experts, r=a["r"], alpha=a["alpha"], dtype=a["dtype"])
    for name, p in model.named_parameters():
        if "lora" not in name:
            p.requires_grad_(False)
    _ARENAS[str(Path(a["arena"]).resolve())] = bank
    return model, cfg


class _Tok:
    """Bytes as tokens, below the vocabulary's last id, which is EOS."""
    vocab_size, eos_token_id = VOCAB, VOCAB - 1

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False, "the trainer adds EOS itself"
        return [b % (VOCAB - 1) for b in text.encode("utf-8")]


def _cpu_for_cuda(x):
    return "cpu" if isinstance(x, str) and x.startswith("cuda") else x


def install_fakes(mp, *, tripwire=False):
    import transformers

    import experts4bit_qlora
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
    # The box installs its pinned E4B_SHA, from before the default gather became tokens (#2205); there the default
    # was rows, which the registered tripwire asserts and the registered training ran. This tree stands in for it.
    mp.setattr(ht, "_GATHER_DEFAULT", "rows")
    mp.setattr(transformers.AutoTokenizer, "from_pretrained", lambda path, *a, **k: _Tok())
    for name, value in (("reset_peak_memory_stats", lambda *a: None), ("memory_allocated", lambda *a: 0),
                        ("max_memory_allocated", lambda *a: 22 << 30), ("synchronize", lambda *a: None),
                        ("get_device_name", lambda *a: "a CPU standing in for cuda:0")):
        mp.setattr(torch.cuda, name, value)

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
    if tripwire:
        pins = {"experts4bit-qlora": os.environ["E4B_SHA"], "grouped-nf4-gemm": os.environ["GNF4_SHA"]}
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 0))
        mp.setattr(torch, "__version__", "2.8.0+cu128")        # the image's torch
        distribution = importlib.metadata.distribution

        def pinned(name):
            if name not in pins:
                return distribution(name)
            return types.SimpleNamespace(version="0+not.installed.here", read_text=lambda fn: json.dumps(
                {"vcs_info": {"commit_id": pins[name]}}) if fn == "direct_url.json" else None)

        mp.setattr(importlib.metadata, "distribution", pinned)
        bake = types.ModuleType("nvme_bake_nf4")
        bake.bake_nf4 = lambda snapshot, out, **kw: None
        mp.setitem(sys.modules, "nvme_bake_nf4", bake)


# --------------------------------------------------------------------------- #
# the dataset stand-in: tp4_alpaca.py's real build over 51,760 short rows
# --------------------------------------------------------------------------- #

def _source_rows():
    return [{"instruction": f"Count to {i % 97}.", "input": "" if i % 3 else f"from {i % 5}",
             "output": " ".join(str(j) for j in range(i % 97 % 11 + 3))} for i in range(51760)]


def _tp4(path, source_sha):
    """tp4_alpaca.py, loaded from the staged file, with its pin set to the stand-in source's and fetch writing it."""
    spec = importlib.util.spec_from_file_location("tp4_alpaca", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.FILE_SHA256 = source_sha

    def fetch(dst):
        if os.environ.get("SB_SMOKE_FAIL") == "dataset":
            Path(dst).write_text("[]")
            return dst
        shutil.copy(os.environ["SB_SMOKE_SOURCE"], dst)
        return dst

    mod.fetch = fetch
    return mod


# --------------------------------------------------------------------------- #
# the sandbox's ``python``
# --------------------------------------------------------------------------- #

def _box_python(argv):
    with open(os.environ["SB_SMOKE_LOG"], "a") as f:
        f.write(json.dumps({"argv": argv, "cwd": os.getcwd(), "seen_e4b_sha": os.environ.get("E4B_SHA"),
                            "omp": os.environ.get("OMP_NUM_THREADS")}) + "\n")
    mp = pytest.MonkeyPatch()
    fail = os.environ.get("SB_SMOKE_FAIL", "")
    globals()["torch"] = importlib.import_module("torch")
    sys.path.insert(0, os.getcwd())            # `python x.py` puts the script's directory first; the scripts sit in $W
    if argv[:3] == ["-m", "pip", "install"]:
        return 0
    if argv == ["-"]:
        install_fakes(mp, tripwire=True)
        exec(compile(sys.stdin.read(), "<sb_run.sh tripwire>", "exec"), {"__name__": "__main__"})  # noqa: S102
        return 0
    if argv[0] == "-c" and "snapshot_download" in argv[1]:
        real = _real("huggingface_hub", "snapshot_download")

        def snapshot_download(*a, **k):
            inspect.signature(real).bind(*a, **k)
            if fail == "fetch":
                raise RuntimeError("the smoke test's injected failure")
            assert k.get("revision") == QWEN_REV and k.get("allow_patterns"), "the fetch is pinned and filtered"
            snap = Path(os.environ["SB_SMOKE_SNAP"]) / a[0].replace("/", "--") / "snapshots" / k["revision"]
            snap.mkdir(parents=True)
            return str(snap)

        mp.setattr(sys.modules["huggingface_hub"], "snapshot_download", snapshot_download)
        exec(compile(argv[1], "<sb_run.sh fetch>", "exec"), {"__name__": "__main__"})  # noqa: S102
        return 0
    if argv[0] == "-c" and "bake_nf4" in argv[1]:
        def bake_nf4(snapshot, out, **kw):
            assert Path(snapshot).is_dir(), f"bake: no snapshot at {snapshot!r}"
            if fail == "bake":
                raise RuntimeError("the smoke test's injected failure")
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_bytes(b"not an arena: the smoke test's expert weights live in the loader stand-in\n")

        bake = types.ModuleType("nvme_bake_nf4")
        bake.bake_nf4 = bake_nf4
        mp.setitem(sys.modules, "nvme_bake_nf4", bake)
        exec(compile(argv[1], "<sb_run.sh bake>", "exec"), {"__name__": "__main__"})  # noqa: S102
        return 0
    if Path(argv[0]).name == "tp4_alpaca.py":
        mod = _tp4(argv[0], os.environ["SB_SMOKE_SOURCE_SHA"])
        sys.argv = list(argv)
        try:
            mod.main()
        except SystemExit as exc:
            return exc.code if isinstance(exc.code, int) else 1
        return 0
    if argv[0] == "sb_train.py":
        run = argv[argv.index("--run") + 1]
        if fail == f"train_{run}":
            print("RuntimeError: the smoke test's injected failure", file=sys.stderr)
            return 1
        replay = os.environ.get("SB_SMOKE_REPLAY")
        if replay:                             # the finished rehearsal's run, moved into this sandbox
            return _replay_train(Path(replay), run, argv)
        install_fakes(mp)
        sys.modules["tp4_alpaca"] = _tp4("tp4_alpaca.py", os.environ["SB_SMOKE_SOURCE_SHA"])
        return _run_script(argv)
    if argv[0] == "sb_analyze.py":
        out = argv[argv.index("--out") + 1] if "--out" in argv else ""
        if (argv[1] == "run" and fail and Path(out).name == fail) or (argv[1] == "reduce" and fail == "reduce"):
            print("RuntimeError: the smoke test's injected failure", file=sys.stderr)
            return 1
        return _run_script(argv)
    print(f"smoke: sb_run.sh called python in a way this test has not seen: {argv!r}", file=sys.stderr)
    return 97


def _run_script(argv):
    sys.argv = list(argv)
    try:
        runpy.run_path(argv[0], run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            return exc.code if isinstance(exc.code, int) else 1
    return 0


def _replay_train(replay_root, run, argv):
    """Copy run `run`'s receipt and snapshots from the finished rehearsal, its snapshot paths moved to this sandbox."""
    snapdir = Path(argv[argv.index("--snapdir") + 1])
    snapdir.mkdir(parents=True, exist_ok=True)
    src = replay_root / "tc1" / "receipts"
    shutil.copy(src / f"train_{run}.json", f"receipts/train_{run}.json")
    lines = []
    for line in (src / f"train_{run}.snaps.tsv").read_text().splitlines():
        step, path, sha = line.split("\t")
        shutil.copy(Path(os.environ["SB_SMOKE_KEEP"]) / Path(path).name, snapdir / Path(path).name)
        lines.append(f"{step}\t{snapdir / Path(path).name}\t{sha}\n")
    Path(f"receipts/train_{run}.snaps.tsv").write_text("".join(lines))
    print(f"SB_TRAIN replayed {run}")
    return 0


# --------------------------------------------------------------------------- #
# the sandbox: what tc1_drive.sh stages, where it stages it, started as it starts it
# --------------------------------------------------------------------------- #

def _template():
    return json.loads((SB / "sb_manifest_template.json").read_text())


def _template_command():
    words = shlex.split(_template()["command"])
    env = dict(w.split("=", 1) for w in words if re.match(r"^[A-Z0-9_]+=", w))
    return env, [w for w in words if not re.match(r"^[A-Z0-9_]+=", w)]


def _driver_stage():
    """tc1_drive.sh's own STAGE line, its $HERE and $REPO resolved."""
    text = (REPO / "bench" / "tc1" / "tc1_drive.sh").read_text()
    line = re.search(r'^STAGE="(\$HERE/tc1_run\.sh [^"]+)"$', text, re.MULTILINE).group(1)
    return [line_word.replace("$HERE", "bench/tc1").replace("$REPO/", "") for line_word in line.split()]


@pytest.fixture(scope="session")
def source(tmp_path_factory):
    d = tmp_path_factory.mktemp("sb_source")
    path = d / "alpaca_data_cleaned.json"
    path.write_text(json.dumps(_source_rows()))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    built = d / "ds_alpaca.json"                 # tp4_alpaca.py's own build over it, for the staged script's pin
    mod = _tp4(REPO / "bench" / "tp4" / "tp4_alpaca.py", sha)
    mod.build(str(path), str(built))
    return {"path": path, "sha": sha, "ds_sha": hashlib.sha256(built.read_bytes()).hexdigest()}


def _stage(root, source, **more_env):
    env, driver = _template_command()
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"], driver
    w = root / "tc1"
    for d in (w / "logs", w / "data", root / "bin", root / "hub"):
        d.mkdir(parents=True)
    staged = _driver_stage() + env["TC1_EXTRA_STAGE"].split()
    assert f"bench/shared-basis/{env['TC1_RUNNER']}" in staged
    for rel in staged:
        shutil.copy(REPO / rel, w / Path(rel).name)
    runner = w / env["TC1_RUNNER"]
    text = runner.read_text()
    assert text.count("W=/root/tc1;") == 1 and text.count(REGISTERED_STEPS_LINE) == 1
    assert len(DS_LINE.findall(text)) == 1
    text = text.replace("/root/", f"{root}/").replace(REGISTERED_STEPS_LINE, SMOKE_STEPS_LINE)
    text = DS_LINE.sub(f"DS_ALPACA_SHA={source['ds_sha']}", text)
    runner.write_text(text)
    me = shlex.quote(str(Path(__file__).resolve()))
    shims = {"python": f'exec {shlex.quote(sys.executable)} {me} --box-python "$@"',
             "nproc": 'echo "${SB_SMOKE_NPROC:-32}"', "pip": "exit 0", "git": "exit 0", "lscpu": "echo 'Model name: a Mac'",
             "df": 'case "$*" in *--output=avail*) echo Avail; echo "${SB_SMOKE_FREE_GB:-500}G";; '
                   '*) echo "sandbox 500G 100G 400G 20% /root";; esac',
             "nvidia-smi": "echo 'a CPU standing in for cuda:0, 0 MiB, 0, 0, 0'"}
    for name, body in shims.items():
        (root / "bin" / name).write_text(f"#!/bin/sh\n{body}\n")
        (root / "bin" / name).chmod(0o755)
    box_env = {"PATH": f"{root / 'bin'}:/usr/bin:/bin", "HOME": str(root),
               "TC1_BOX": env["TC1_BOX"], "TC1_RUN_ID": "sb-smoke", "TC1_RUN_NONCE": RUN_NONCE,
               "TC1_DEADLINE_EPOCH": "0", "TC1_INSTANCE_ID": "0",
               "E4B_SHA": E4B_SHA, "GNF4_SHA": env["GNF4_SHA"],
               "SB_SMOKE_LOG": str(root / "python_calls.jsonl"), "SB_SMOKE_SNAP": str(root / "hub"),
               "SB_SMOKE_SOURCE": str(source["path"]), "SB_SMOKE_SOURCE_SHA": source["sha"], **more_env}
    return w, runner, box_env


def _rehearse(root, source, **more_env):
    w, runner, env = _stage(root, source, **more_env)
    if env.pop("SB_SMOKE_TAMPER", None):
        (w / "sb_analyze.py").write_text((w / "sb_analyze.py").read_text() + "\n# not the pinned bytes\n")
    with open(w / "outer.log", "w") as outer:
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=1800, check=False)
    calls = [json.loads(x) for x in (root / "python_calls.jsonl").read_text().splitlines()] \
        if (root / "python_calls.jsonl").exists() else []
    return types.SimpleNamespace(root=root, w=w, rc=done.returncode, calls=calls, env=env)


def _evidence(w):
    logs = "".join(f"\n--- logs/{p.name} (tail)\n" + "\n".join(p.read_text(errors="replace").splitlines()[-12:])
                   for p in sorted((w / "logs").glob("*.log")))
    summary = (w / "summary.txt").read_text() if (w / "summary.txt").exists() else "(no summary.txt)"
    outer = (w / "outer.log").read_text()[-3000:] if (w / "outer.log").exists() else ""
    return f"\n--- summary.txt\n{summary}\n--- outer.log (tail)\n{outer}{logs}"


def _exit_files(run, code):
    w = run.w
    assert run.rc == code, f"sb_run.sh exited {run.rc}, not {code}{_evidence(w)}"
    assert (w / f"TC1_EXIT_CODE.{RUN_NONCE}").read_text().strip() == str(code)
    assert (w / f"TC1_SUCCESS.{RUN_NONCE}").exists() == (code == 0) and (w / f"TP_DONE.{RUN_NONCE}").exists()
    assert not (run.root / "sb-big").exists(), "finish removes the arena and the snapshots on every exit"
    assert not list(w.rglob("*.safetensors")) and not list(w.rglob("*.nf4")), "a large file inside the driver's copy"
    return (w / "summary.txt").read_text()


def _sb_module(name="sb_analyze"):
    spec = importlib.util.spec_from_file_location(name, SB / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def box(tmp_path_factory, source):
    """One rehearsal of the whole box side; its snapshots are kept beside it for the replays."""
    pytest.importorskip("transformers")
    root = tmp_path_factory.mktemp("sb_box")
    keep = tmp_path_factory.mktemp("sb_keep")
    w, runner, env = _stage(root, source)
    text = runner.read_text()                  # keep the snapshots for the replays: copy them before finish removes them
    hook = 'finish(){ local rc=$1; rm -rf "$BIG";'
    assert text.count(hook) == 1
    runner.write_text(text.replace(hook, f'finish(){{ local rc=$1; cp "$SNAPDIR"/*.safetensors {keep}/ 2>/dev/null; '
                                         f'rm -rf "$BIG";'))
    with open(w / "outer.log", "w") as outer:
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=1800, check=False)
    calls = [json.loads(x) for x in (root / "python_calls.jsonl").read_text().splitlines()]
    return types.SimpleNamespace(root=root, w=w, rc=done.returncode, calls=calls, env=env, keep=keep)


# --------------------------------------------------------------------------- #
# the finished rehearsal
# --------------------------------------------------------------------------- #

def test_the_box_script_is_valid_bash():
    done = subprocess.run([BASH, "-n", str(SB / "sb_run.sh")], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


def test_the_rehearsal_finishes_as_a_finished_box_does(box):
    summary = _exit_files(box, 0)
    assert "sb tripwire OK" in summary and "SB done: 4 of 4 readings, 0 failed processes" in summary, summary
    # the bake, two runs, 24 analysis processes, four merges and the reducer
    assert summary.count(" rc=0 ") == 1 + 2 + 24 + 4 + 1, summary
    assert "dataset OK" in summary and "bake rc=0" in summary
    unseen = [c["argv"] for c in box.calls
              if c["argv"][0] not in ("-m", "-", "-c", "sb_train.py", "sb_analyze.py", "../tp4_alpaca.py",
                                      "tp4_alpaca.py")]
    assert not unseen, unseen
    for log in sorted((box.w / "logs").glob("*.log")):
        assert "Traceback" not in log.read_text(errors="replace"), f"{log.name}{_evidence(box.w)}"


def test_the_training_receipts(box):
    tr = _sb_module("sb_train")
    for run, at in (("Q1", [0, 2, 4, 6]), ("Q2", [0, 6])):
        rec = json.loads((box.w / "receipts" / f"train_{run}.json").read_text())
        assert rec["schema"] == "sb-train/1" and rec["steps"] == 6 and rec["seed"] == tr.RUNS[run]["seed"]
        assert [s["step"] for s in rec["snapshots"]] == at and len(rec["losses"]) == 6
        assert rec["enable_count"] == rec["n_layers"] == LAYERS and rec["n_experts"] == EXPERTS
        assert min(rec["train_forward_calls"]) > 0 and rec["gather"] == ["rows"]
        assert rec["adapter_dtype"] == "torch.float32", "Amendment 2: fp32 adapters over bf16 compute"
        assert rec["trainable_numel"] == LAYERS * EXPERTS * 8 * (HIDDEN + 2 * INTER + INTER + HIDDEN)
        assert rec["data"]["rows"] == [tr.RUNS[run]["rows"][0], tr.RUNS[run]["rows"][0] + 6 * tr.BATCH]
        assert rec["lrs"] == [tr.lr_at(s, 6) for s in range(1, 7)]
        assert all(s["numel"] == rec["trainable_numel"] for s in rec["snapshots"])
        assert rec["versions"]["e4b_sha"] == E4B_SHA and rec["versions"]["gnf4_sha"] == box.env["GNF4_SHA"]
        for s in rec["snapshots"]:                       # the kept bytes are the bytes the receipt names
            assert hashlib.sha256((box.keep / s["file"]).read_bytes()).hexdigest() == s["sha256"]
    a = json.loads((box.w / "receipts" / "train_Q1.json").read_text())["data"]
    b = json.loads((box.w / "receipts" / "train_Q2.json").read_text())["data"]
    assert a["token_stream_sha256"] != b["token_stream_sha256"], "the two runs read different text"


def test_the_step0_snapshot_is_the_init_and_nothing_trained_before_it(box):
    sb = _sb_module()
    s0 = sb.read_state(box.keep / "Q1_s0000.safetensors")
    layers = sb.expert_layers(s0)
    assert sorted(layers) == list(range(LAYERS))
    for d in layers.values():
        assert d["gate_up_A"].dtype == torch.float32 and not d["gate_up_B"].any() and not d["down_B"].any()
        assert 0.08 < float(d["gate_up_A"].std()) < 0.17, "normal(0, std 1/r) with r = 8"
    s6 = sb.expert_layers(sb.read_state(box.keep / "Q1_s0006.safetensors"))
    assert any(d["down_B"].any() for d in s6.values()), "six steps moved B"


def test_the_analysis_processes_ran_as_registered(box):
    sb = _sb_module()
    an = [c for c in box.calls if c["argv"][:2] == ["sb_analyze.py", "run"]]
    assert len(an) == 24 and all(c["omp"] == "1" for c in an)
    seen = {}
    for c in an:
        argv = c["argv"]
        name = argv[argv.index("--fixture") + 1].split("=", 1)[0]
        seen.setdefault(name, []).extend(int(x) for x in argv[argv.index("--layers") + 1].split(","))
        assert "--lane" in argv and argv[argv.index("--lane") + 1] == "qwen" and "--draws" not in argv
        path = Path(argv[argv.index("--fixture") + 1].split("=", 1)[1])
        assert box.w.resolve() not in path.resolve().parents, "a snapshot inside the directory the driver copies"
    assert {k: sorted(v) for k, v in seen.items()} == {n: list(sb.QWEN_LAYERS) for n in sb.QWEN_NAMES}
    for name in sb.QWEN_NAMES:
        fx = json.loads((box.w / "reading" / f"{name}.json").read_text())
        assert sorted(int(x) for x in fx["layers"]) == list(sb.QWEN_LAYERS) and fx["init"]["accepted"] == "file"
        assert fx["sha256"] == fx["expected_sha256"] and fx["draws"] == sb.N_NULL and fx["lane"] == "qwen"
        assert all(set(c) >= set(sb.QWEN_SIDES[name]) for c in fx["layers"].values())
        assert fx["step"] == {"Q1_early": 2, "Q1_mid": 4, "Q1": 6, "Q2": 6}[name]


def test_the_verdict_is_not_a_reading_only_because_the_steps_are_the_rehearsals(box, monkeypatch):
    sb = _sb_module()
    v = json.loads((box.w / "reading" / "verdicts.json").read_text())
    assert v["lane"] == "qwen" and v["reading"] is False and set(v["predictions"]) == {f"P{i}" for i in range(1, 7)}
    assert v["trajectory"]["Q1_early"]["step"] == 2 and set(v["outcomes"]) == {"dn_out", "gu_in_delta"}
    fixtures = {n: json.loads((box.w / "reading" / f"{n}.json").read_text()) for n in sb.QWEN_NAMES}
    own = sb.sha256_file(box.w / "sb_analyze.py")
    assert not sb.is_reading_qwen(fixtures, own)
    monkeypatch.setattr(sb, "QWEN_STEPS", {"Q1_early": 2, "Q1_mid": 4, "Q1": 6, "Q2": 6})
    assert sb.is_reading_qwen(fixtures, own), "with the rehearsal's steps every other condition binds"
    assert sb.reduce_qwen(fixtures, own)["predictions"] == v["predictions"]


# --------------------------------------------------------------------------- #
# every exit
# --------------------------------------------------------------------------- #

def test_a_box_under_the_disk_floor_is_refused_before_anything_is_installed(tmp_path, source):
    floor = int(re.search(r"^MIN_DISK_GB=(\d+)$", (SB / "sb_run.sh").read_text(), re.MULTILINE).group(1))
    assert _template()["lane_record"]["min_disk_gb"] == floor
    bad = _rehearse(tmp_path, source, SB_SMOKE_FREE_GB=str(floor - 1))
    summary = _exit_files(bad, 13)
    assert f"BOX REFUSED: {floor - 1} GB free" in summary and bad.calls == [], summary


def test_a_box_under_the_cpu_floor_is_refused_before_anything_is_installed(tmp_path, source):
    floor = int(re.search(r"^MIN_CPUS=(\d+)$", (SB / "sb_run.sh").read_text(), re.MULTILINE).group(1))
    bad = _rehearse(tmp_path, source, SB_SMOKE_NPROC=str(floor - 1))
    summary = _exit_files(bad, 18)
    assert f"BOX REFUSED: {floor - 1} usable CPUs" in summary and bad.calls == [], summary


def test_every_alarm_leaves_the_end_of_the_box_its_time():
    """budget(): the deadline the driver passes, less 15 minutes, never above the process's own cap; none passed: the cap."""
    fn = re.search(r"^budget\(\)\{.*\}$", (SB / "sb_run.sh").read_text(), re.MULTILINE).group(0)

    def run(deadline, cap):
        env = {"PATH": "/usr/bin:/bin", "TC1_DEADLINE_EPOCH": str(deadline)}
        out = subprocess.run([BASH, "-c", f'{fn}; budget {cap}'], env=env, capture_output=True, text=True, check=False)
        return int(out.stdout.strip())

    now = int(__import__("time").time())
    assert run(0, 3600) == 3600 and run(now + 100_000, 3600) == 3600
    assert 2000 - 900 - 30 <= run(now + 2000, 10800) <= 2000 - 900
    assert run(now + 60, 10800) == 60, "a process past the deadline still gets a minute, never a negative alarm"


def test_a_grouped_nf4_gemm_commit_other_than_the_pin_is_refused(tmp_path, source):
    script = (SB / "sb_run.sh").read_text()
    pin = re.search(r"^GNF4_PIN=([0-9a-f]{40})$", script, re.MULTILINE).group(1)
    assert _template_command()[0]["GNF4_SHA"] == pin
    drive_default = re.search(r"^GNF4_SHA=\$\{GNF4_SHA:-([0-9a-f]{40})\}$",
                              (REPO / "bench" / "tc1" / "tc1_drive.sh").read_text(), re.MULTILINE).group(1)
    assert drive_default != pin
    bad = _rehearse(tmp_path, source, GNF4_SHA=drive_default)
    assert f"PIN REFUSED: GNF4_SHA={drive_default}" in _exit_files(bad, 9) and bad.calls == []


def test_a_staged_file_that_is_not_its_pinned_bytes_is_refused_by_the_tripwire(tmp_path, source):
    bad = _rehearse(tmp_path, source, SB_SMOKE_TAMPER="1")
    summary = _exit_files(bad, 9)
    assert "TRIPWIRE FAIL" in summary and "sb_analyze.py is" in (bad.w / "logs" / "tripwire.log").read_text()
    assert not any(c["argv"][0] in ("sb_train.py", "sb_analyze.py") for c in bad.calls)


@pytest.mark.parametrize("fail,code,line", [("fetch", 10, "qwen3: FETCH FAILED"), ("bake", 31, "bake rc=1"),
                                            ("dataset", 33, "DATASET FAIL"),
                                            ("train_Q1", 34, "TRAIN Q1 FAILED: nothing to read")])
def test_an_early_failure_stops_the_box_with_its_own_code(tmp_path, source, fail, code, line):
    bad = _rehearse(tmp_path, source, SB_SMOKE_FAIL=fail)
    summary = _exit_files(bad, code)
    assert line in summary, summary
    assert not any(c["argv"][:2] == ["sb_analyze.py", "run"] for c in bad.calls)


def test_a_failed_second_run_still_reads_the_first(box, tmp_path, source):
    assert box.rc == 0, "needs the finished rehearsal's snapshots"
    bad = _rehearse(tmp_path, source, SB_SMOKE_REPLAY=str(box.root), SB_SMOKE_KEEP=str(box.keep),
                    SB_SMOKE_FAIL="train_Q2")
    summary = _exit_files(bad, 11)
    assert "TRAIN Q2 FAILED: Q1 is still read" in summary and "SB done: 3 of 4 readings, 2 failed processes" in summary, summary
    assert "train_Q2 rc=1" in summary and "merge_Q2 rc=1 no fragments" in summary
    v = json.loads((bad.w / "reading" / "verdicts.json").read_text())
    assert v["predictions"]["P5"]["verdict"] == "VOID" and v["predictions"]["P6"]["verdict"] == "VOID"
    assert len([c for c in bad.calls if c["argv"][:2] == ["sb_analyze.py", "run"]]) == 16


def test_a_failed_analysis_process_leaves_an_incomplete_reading(box, tmp_path, source):
    bad = _rehearse(tmp_path, source, SB_SMOKE_REPLAY=str(box.root), SB_SMOKE_KEEP=str(box.keep),
                    SB_SMOKE_FAIL="Q1_0_3")
    summary = _exit_files(bad, 11)
    assert "an_Q1_0_3 rc=1" in summary and "SB done: 4 of 4 readings, 1 failed processes" in summary, summary
    q1 = json.loads((bad.w / "reading" / "Q1.json").read_text())
    assert sorted(int(x) for x in q1["layers"]) == [x for x in _sb_module().QWEN_LAYERS if x not in (0, 3)]


def test_no_verdict_is_its_own_code(box, tmp_path, source):
    bad = _rehearse(tmp_path, source, SB_SMOKE_REPLAY=str(box.root), SB_SMOKE_KEEP=str(box.keep),
                    SB_SMOKE_FAIL="reduce")
    summary = _exit_files(bad, 35)
    assert "reduce rc=1" in summary, summary


# --------------------------------------------------------------------------- #
# the kit against itself and the tree
# --------------------------------------------------------------------------- #

def test_the_box_pins_are_the_files_bytes_and_amendment_2_names_them():
    script = (SB / "sb_run.sh").read_text()
    for name, var in (("sb_analyze.py", "SB_ANALYZE_SHA256"), ("sb_train.py", "SB_TRAIN_SHA256")):
        pin = re.search(rf"^{var}=([0-9a-f]{{64}})$", script, re.MULTILINE).group(1)
        assert hashlib.sha256((SB / name).read_bytes()).hexdigest() == pin, f"{name} is not the bytes sb_run.sh pins"
        assert pin in (SB / "SHARED-BASIS-PREREG-AMENDMENT-2.md").read_text(), f"Amendment 2 does not name {name}'s pin"


def test_the_manifest_template_and_its_guards_hold_on_this_tree():
    t = _template()
    assert "E4B_SHA" not in t["command"], "the driver derives the e4b commit from the launch checkout"
    assert t["lane_record"]["worst_usd"] == pytest.approx(t["wallclock_h"] * t["usd_per_hour"]
                                                          + t["download_gb"] * t["max_download_usd_per_gb"])
    for g in t["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(), f"{g['path']} no longer holds {g['pattern']!r}"
    assert "tp4_alpaca.py" in " ".join(_driver_stage()), "the driver stages the Alpaca builder"
    reg = re.search(r"DS_ALPACA_SHA=\$\{TC1_DS_ALPACA_SHA:-([0-9a-f]{64})\}",
                    (REPO / "bench" / "tc1" / "tc1_run.sh").read_text()).group(1)
    assert DS_LINE.search((SB / "sb_run.sh").read_text()).group(1) == reg, "the dataset pin is TC1's registered one"


def test_the_runs_text_never_overlaps_and_fits_the_steps():
    tr = _sb_module("sb_train")
    (a0, a1), (b0, b1) = tr.RUNS["Q1"]["rows"], tr.RUNS["Q2"]["rows"]
    assert a1 <= b0 and a1 - a0 >= 1000 * tr.BATCH and b1 - b0 >= 1000 * tr.BATCH
    assert tr.lr_at(1, 1000) == pytest.approx(tr.LR / tr.WARMUP) and tr.lr_at(1000, 1000) == pytest.approx(tr.LR_MIN)
    assert tr.lr_at(tr.WARMUP, 1000) == pytest.approx(tr.LR)


def test_the_qwen_snapshot_size_is_amendment_2s():
    """48 layers x 128 experts x r 8 x (2048 + 1536 + 768 + 2048) = 314,572,800 numbers, 4 bytes each in fp32."""
    numel = 48 * 128 * 8 * (2048 + 1536 + 768 + 2048)
    assert numel == 314_572_800 and numel * 4 == 1_258_291_200
    assert "1,258,291,200" in (SB / "SHARED-BASIS-PREREG-AMENDMENT-2.md").read_text()


if __name__ == "__main__":
    if sys.argv[1:2] != ["--box-python"]:
        sys.exit("this file is a pytest module; `--box-python ...` is the sandbox's interpreter")
    sys.exit(_box_python(sys.argv[2:]))
