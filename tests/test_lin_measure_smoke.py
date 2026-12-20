# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane LIN's kit, rehearsed on a CPU before any paid run (bench/lin/LIN-PREREG.md and its Amendments 1 to 3, #2242).

Two rehearsals, both through the REAL package trainer: ``experts4bit_qlora/train.py``'s ``main()``, unchanged, with
``bench/lin/lin_measure.py``'s recorders around it, on a tiny Qwen3.5-MoE (transformers' ``Qwen3_5MoeForCausalLM``: two
layers, one Gated DeltaNet and one full attention, 8 experts, top-2, hidden and expert intermediate 64) loaded by the real
``load_moe_4bit_streaming`` (bitsandbytes' CPU NF4) into real ``ExpertsLoRA`` and ``LoRALinear`` adapters:

* one arm at the registration's ``STEPS`` 200: it confirms which optimizer step is the first with a non-zero learning rate
  under the trainer's cosine warmup (the registration says the second);
* ``bench/lin/lin_run.sh`` ITSELF in a sandbox: the files the manifest stages, copied flat as ``tc1_drive.sh`` copies
  them, started with the environment ``tc1_drive.sh`` passes. Its twelve ``lin_measure.py`` processes are real separate
  processes in the registered rotated order, then the real reducer. They run as a rehearsal (``LIN_REHEARSAL=1``:
  ``STEPS`` 4, ``EVAL_EVERY`` 2, ``N_TRAIN`` 64, ``TOKEN_BUDGET`` 256), which the receipts and the verdict say. The
  reducer reads every arm; a later failed process leaves a VOID row, and a NaN loss a DIVERGED one. The same script
  also runs as Amendment 1's pre-flight (``lin-pre-<n>``, Amendment 3's ``lin-pre-2``: one process, then lin_plan.py's plan) and as a split box
  (``lin-s<seed>-r816-...``: ranks 8 and 16 only).

Every process runs Amendment 3's fused expert path: ``lin_run.sh`` sets ``FAST_TRAIN=1`` and ``lin_measure.py`` carries
it, so the real trainer calls the real ``enable_fast_train(model, dgrad=True, absmax_dq=False)``, every ``ExpertsLoRA``
forward is fast.py's real ``fused_experts_train_forward``, and its adapters go through grouped-nf4-gemm's real
``nf4_qlora.fused_grouped_lora`` and ``lora_delta_grouped``. THE ONE KERNEL STAND-IN is the frozen projection those call,
``nf4_qlora.gemm_4bit_grouped_train`` (Triton on CUDA), behind its own signature: per group, bitsandbytes' NF4
dequantize of that expert to fp32, an fp32 GEMM, the result in the activation's dtype, and the backward's dL/dx through
the same weights (tests/test_rlg_stage0.py's decode). The trainer cannot run on a CPU unchanged otherwise either
(``DEVICE = "cuda"``, ``torch.cuda.synchronize()`` and the peak-memory calls), so these are stood in for, in the
measuring processes only: the trainer's ``DEVICE`` (``cpu``), ``torch.cuda``'s synchronize, memory and device calls
(fixed figures), and the ``datasets`` package (Alpaca-shaped rows made here). On the
box's side: ``pip``, ``git`` (the lane head's checkout is a copy of this tree's package), ``nvidia-smi``, ``lscpu``,
``df`` and ``/proc/meminfo``, the CUDA probe, the installed packages' metadata in the tripwire, the fetch (the tiny
checkpoint in a snapshot directory named for the pinned revision, with a byte-level tokenizer), the Alpaca fetch, and
``brotli`` and ``httpx2`` for the download's decoder check (FRL's stand-ins, tests/test_frl_steps_smoke.py).

This file is also the sandbox's ``python``: ``python test_lin_measure_smoke.py --box-python <arguments>``.
"""
import importlib.util
import json
import math
import os
import random
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LIN = REPO / "bench" / "lin"
TEMPLATE = LIN / "lin_manifest_template.json"
PREFLIGHT_MANIFEST = LIN / "lin_preflight_manifest.json"
BASH = shutil.which("bash") or "/bin/bash"
REV = "995ad96eacd98c81ed38be0c5b274b04031597b0"
E4B_SHA, RUN_NONCE = "e4b0" * 10, "11n5m0ke" * 5
TREE, MAIN = "7ee0" * 10, "3a11" * 10
KERNELS = ("causal_conv1d", "fla", "mamba_ssm")          # CUDA-only packages transformers would bind; masked, as in CI
REHEARSAL_ENV = {"LIN_REHEARSAL": "1", "LIN_REHEARSAL_STEPS": "4", "LIN_REHEARSAL_EVAL_EVERY": "2",
                 "LIN_REHEARSAL_N_TRAIN": "64", "LIN_REHEARSAL_TOKEN_BUDGET": "256"}
ROT = ("normal", "fanin_uniform", "fanin_normal")
MEM = 21_474_836_480                                     # the stood-in peak: the same for every arm
WORDS = "alpha beta gamma delta red green blue cat dog fish one two three sun moon star river stone".split()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _inherited_env():
    """This test process's environment, less every trainer variable and lever the kit refuses (lin_measure.py's
    TRAINER_VARS and LEVER_PREFIXES; the launcher's two pins are kept). Another file in the same pytest process can leave
    one behind -- the interpreter suites set TRITON_INTERPRET=1 in os.environ -- and the kit would then refuse a box it
    should run. The kit is not touched: a box's environment carries none of these, and the refusal stays tested."""
    lm = _load("lin_measure_vars", LIN / "lin_measure.py")
    return {k: v for k, v in os.environ.items()
            if k in lm.PASSED_THROUGH or not (k in lm.TRAINER_VARS or k.startswith(lm.LEVER_PREFIXES))}


def order(seed):
    """The registration's order for one box: ranks 2, 4, 8, 16; within each the draws rotated by the seed."""
    return [(r, ROT[(i + seed) % 3]) for r in (2, 4, 8, 16) for i in range(3)]


# --------------------------------------------------------------------------- #
# the tiny checkpoint and the stood-in data
# --------------------------------------------------------------------------- #

def build_tiny(root):
    """A tiny Qwen3.5-MoE text checkpoint with a byte-level tokenizer, in ``root/snapshots/<the pinned revision>``."""
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    sys.path.insert(0, str(REPO / "tests"))
    from hybrid_reference import reference_modeling
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    snap = Path(root) / "snapshots" / REV
    snap.mkdir(parents=True)
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab["<|endoftext|>"] = len(vocab)
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tk.decoder = decoders.ByteLevel()
    PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>").save_pretrained(snap)
    eos = len(vocab) - 1
    cfg = Qwen3_5MoeTextConfig(vocab_size=len(vocab), hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                               num_key_value_heads=2, head_dim=16, num_experts=8, num_experts_per_tok=2,
                               moe_intermediate_size=64, shared_expert_intermediate_size=64, linear_num_value_heads=4,
                               linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
                               layer_types=["linear_attention", "full_attention"], max_position_embeddings=512,
                               eos_token_id=eos, bos_token_id=eos, pad_token_id=None)
    torch.manual_seed(20261217)
    model = reference_modeling("qwen3_5_moe").Qwen3_5MoeForCausalLM(cfg).to(torch.bfloat16)
    sd = {k: v.contiguous().clone() for k, v in model.state_dict().items()}
    save_file(sd, str(snap / "model.safetensors"))
    (snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in sd}}))
    cfg.save_pretrained(snap)
    return snap


def alpaca_rows(n=2064):
    r = random.Random(1217)
    return [{"instruction": f"List {r.choice(WORDS)} things.", "input": "" if i % 3 else "now",
             "output": " ".join(r.choice(WORDS) for _ in range(r.randint(4, 12)))} for i in range(n)]


class _Rows:
    """What ``encode_alpaca`` uses of a ``datasets.Dataset``: ``column_names``, ``map``, ``filter``, iteration."""

    def __init__(self, rows):
        self.rows = rows
        self.column_names = sorted(rows[0]) if rows else []

    def map(self, fn, remove_columns=None):
        return _Rows([fn(x) for x in self.rows])

    def filter(self, fn):
        return _Rows([x for x in self.rows if fn(x)])

    def __iter__(self):
        return iter(self.rows)

    def __len__(self):
        return len(self.rows)


def _datasets_module():
    mod = types.ModuleType("datasets")

    def load_dataset(name, split):
        assert name == "tatsu-lab/alpaca", name
        m = re.fullmatch(r"train(?:\[(\d*):(\d*)\])?", split)
        assert m, split
        rows = alpaca_rows()
        return _Rows(rows[int(m.group(1) or 0):int(m.group(2) or len(rows))])

    mod.load_dataset = load_dataset
    return mod


# --------------------------------------------------------------------------- #
# the stand-ins, in a process that runs lin_measure.py or the tripwire
# --------------------------------------------------------------------------- #

def install_standins(mp, *, tripwire=False):
    import importlib.metadata as md

    import torch

    import experts4bit_qlora  # noqa: F401  (bitsandbytes reads torch.cuda.is_available at import: before the stand-in)
    mp.setitem(sys.modules, "datasets", _datasets_module())
    for name in ("synchronize", "reset_peak_memory_stats", "empty_cache"):
        mp.setattr(torch.cuda, name, lambda *a, **k: None)
    for name in ("memory_allocated", "max_memory_allocated", "max_memory_reserved"):
        mp.setattr(torch.cuda, name, lambda *a, **k: MEM)
    mp.setattr(torch.cuda, "get_device_name", lambda *a: os.environ.get("LIN_SMOKE_CARD", "NVIDIA GeForce RTX 5090"))
    mp.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 0))
    pins = {"experts4bit-qlora": os.environ.get("LIN_SMOKE_INSTALLED_E4B", os.environ.get("E4B_SHA")),
            "grouped-nf4-gemm": os.environ.get("GNF4_SHA")}
    distribution, version = md.distribution, md.version

    def pinned(name):
        if name not in pins:
            return distribution(name)
        return types.SimpleNamespace(version="0+not.installed.here", read_text=lambda fn: json.dumps(
            {"vcs_info": {"commit_id": pins[name]}}) if fn == "direct_url.json" else None)

    def box_version(name):
        box = {"transformers": "5.18.0", "bitsandbytes": "0.50.2", "datasets": "0+stood.in"}
        if name in box:
            return box[name]
        try:
            return version(name)
        except md.PackageNotFoundError:
            return "0+not.installed.here"

    mp.setattr(md, "distribution", pinned)
    mp.setattr(md, "version", box_version)
    if tripwire:                                  # what only the box can answer
        import transformers
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch, "__version__", "2.8.0+cu128")
        mp.setattr(transformers, "__version__", "5.18.0")


def _decode(packed_e, absmax_e, n, k):
    """One expert's NF4 bytes to fp32 [n, k], with bitsandbytes' own dequantize (tests/test_rlg_stage0.py's)."""
    import bitsandbytes.functional as F
    import torch
    from bitsandbytes.functional import QuantState
    state = QuantState(absmax=absmax_e.reshape(-1).float(), shape=torch.Size((n, k)), blocksize=64, quant_type="nf4",
                       code=F.get_4bit_type("nf4", device=packed_e.device), dtype=torch.float32)
    return F.dequantize_4bit(packed_e.reshape(-1, 1), quant_state=state)


def install_fused_standin(mp):
    """The frozen grouped GEMM on the CPU, behind ``nf4_qlora.gemm_4bit_grouped_train``'s signature; the fused LoRA
    entry (``fused_grouped_lora``) and its delta (``lora_delta_grouped``) stay grouped-nf4-gemm's own. With
    ``LIN_SMOKE_EVIDENCE`` set, also records which adapter tensors the fused path was handed, written at exit."""
    import atexit
    import inspect

    import nf4_qlora
    import torch

    from experts4bit_qlora.engines import fast

    class FrozenGrouped(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a_cat, packed, absmax, sizes, expert_ids, weights_fn, dgrad_kernel):
            n, half = packed.shape[1], packed.shape[2]
            ws, outs, row = [], [], 0
            for rows, e in zip(sizes, expert_ids):
                w = _decode(packed[int(e)], absmax[int(e)], n, 2 * half)
                ws.append(w)
                outs.append(a_cat[row:row + rows].float() @ w.t())
                row += rows
            assert row == a_cat.shape[0], (row, a_cat.shape)
            ctx.ws, ctx.sizes, ctx.dtype = ws, [int(s) for s in sizes], a_cat.dtype
            return torch.cat(outs).to(a_cat.dtype)

        @staticmethod
        def backward(ctx, g):
            outs, row = [], 0
            for rows, w in zip(ctx.sizes, ctx.ws):
                outs.append(g[row:row + rows].float() @ w)
                row += rows
            return torch.cat(outs).to(ctx.dtype), None, None, None, None, None, None

    ev = {"frozen_calls": 0, "dgrad_kernel": set(), "lora_calls": 0, "lora_grad": 0, "lora_nograd": 0, "a_ids": set(),
          "b_ids": set(), "module_a_ids": set(), "module_b_ids": set(), "modules": set(), "lora_init": set()}

    def gemm_4bit_grouped_train(a_cat, packed, absmax, sizes, expert_ids, weights_fn=None, dgrad_kernel=True):
        ev["frozen_calls"] += 1
        ev["dgrad_kernel"].add(bool(dgrad_kernel))
        return FrozenGrouped.apply(a_cat, packed, absmax, sizes, expert_ids, weights_fn, dgrad_kernel)

    real = inspect.signature(nf4_qlora.gemm_4bit_grouped_train)
    assert inspect.signature(gemm_4bit_grouped_train) == real, (inspect.signature(gemm_4bit_grouped_train), real)
    mp.setattr(nf4_qlora, "gemm_4bit_grouped_train", gemm_4bit_grouped_train)
    out = os.environ.get("LIN_SMOKE_EVIDENCE")
    if not out:
        return
    real_lora, real_fwd = nf4_qlora.fused_grouped_lora, fast.fused_experts_train_forward

    def fused_grouped_lora(a_cat, packed, absmax, sizes, expert_ids, lora_A=None, lora_B=None, weights_fn=None,
                           scaling=1.0, dgrad_kernel=True):
        ev["lora_calls"] += 1
        ev["lora_grad" if torch.is_grad_enabled() else "lora_nograd"] += 1
        ev["a_ids"].add(id(lora_A))
        ev["b_ids"].add(id(lora_B))
        return real_lora(a_cat, packed, absmax, sizes, expert_ids, lora_A, lora_B, weights_fn, scaling, dgrad_kernel)

    def fused_experts_train_forward(mod, hs, idx, w):
        ev["modules"].add(id(mod))
        ev["lora_init"].add(mod.lora_init)
        ev["module_a_ids"].update({id(mod.gate_up_lora_A), id(mod.down_lora_A)})
        ev["module_b_ids"].update({id(mod.gate_up_lora_B), id(mod.down_lora_B)})
        return real_fwd(mod, hs, idx, w)

    assert inspect.signature(fused_grouped_lora) == inspect.signature(real_lora)
    mp.setattr(nf4_qlora, "fused_grouped_lora", fused_grouped_lora)
    mp.setattr(fast, "fused_experts_train_forward", fused_experts_train_forward)

    def write():
        doc = {k: (len(v) if k.endswith("_ids") or k == "modules" else sorted(v)) if isinstance(v, set) else v
               for k, v in ev.items()}
        doc.update(a_ids_are_the_modules=ev["a_ids"] == ev["module_a_ids"] and bool(ev["a_ids"]),
                   b_ids_are_the_modules=ev["b_ids"] == ev["module_b_ids"] and bool(ev["b_ids"]))
        Path(out).write_text(json.dumps(doc, sort_keys=True))

    atexit.register(write)


def run_measure(argv):
    """One ``python lin_measure.py ...`` call: the trainer's environment as lin_measure sets it, the trainer imported and
    its DEVICE set to the CPU, the stand-ins, then lin_measure.py itself as ``__main__``."""
    mp = pytest.MonkeyPatch()
    for k in KERNELS:
        mp.setitem(sys.modules, k, None)
    lm = _load("lin_measure_env", Path(argv[0]).resolve())
    args = lm._parser().parse_args(argv[1:])
    os.environ.update(lm.trainer_env(args.draw, args.rank, args.seed, args.model, args.adapters, args.preflight))
    install_standins(mp)
    install_fused_standin(mp)
    import experts4bit_qlora.train as train
    mp.setattr(train, "DEVICE", "cpu")
    sys.argv = list(argv)
    try:
        runpy.run_path(argv[0], run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            print(exc.code, file=sys.stderr)
            return 1
    return 0


# --------------------------------------------------------------------------- #
# the sandbox's ``python``
# --------------------------------------------------------------------------- #

def _kind(argv, stdin=""):
    if argv[:3] == ["-m", "pip", "install"]:
        return "brotli install" if "brotli>=1.2.0" in argv else "install"
    if argv == ["-"]:
        return "cuda probe" if "# lin: cuda probe" in stdin else "tripwire" if "# lin: tripwire" in stdin else "stdin?"
    if argv[0] == "-c":
        for token, kind in (("httpx2", "decoder check"), ("snapshot_download", "fetch"), ("alpaca offline", "dataset offline"),
                            ("load_dataset", "dataset"), ("launch.json", "launch read")):
            if token in argv[1]:
                return kind
    return {"lin_measure.py": "measure", "lin_reduce.py": "reduce", "lin_plan.py": "plan"}.get(Path(argv[0]).name,
                                                                                             repr(argv))


def _log(event):
    with open(os.environ["LIN_SMOKE_LOG"], "a") as f:
        f.write(json.dumps(event) + "\n")


def _box_python(argv):
    """One ``python ...`` call of lin_run.sh. Every call is logged; a call this file has not seen exits 97."""
    stdin = sys.stdin.read() if argv == ["-"] else ""
    kind = _kind(argv, stdin)
    _log({"argv": argv, "kind": kind, "cwd": os.getcwd()})
    fail = os.environ.get("LIN_SMOKE_FAIL", "")
    mp = pytest.MonkeyPatch()
    if kind in ("install", "brotli install"):
        return 0
    if kind == "cuda probe":
        print(os.environ.get("LIN_SMOKE_PROBE", "ok torch=2.8.0+cu128 cc=12.0 name=NVIDIA_GeForce_RTX_5090"))
        return 0
    if kind == "tripwire":
        install_standins(mp, tripwire=True)
        if os.environ.get("LIN_SMOKE_NO_DGRAD") == "1":        # a kernel package whose fused LoRA entry has no dgrad argument
            import nf4_qlora
            mp.setattr(nf4_qlora, "fused_grouped_lora",
                       lambda a_cat, packed, absmax, sizes, expert_ids, lora_A=None, lora_B=None, weights_fn=None,
                       scaling=1.0: None)
        sys.path.insert(0, os.getcwd())                     # `python -` reads the working directory first
        exec(compile(stdin, "<lin_run.sh tripwire>", "exec"), {"__name__": "__main__"})
        return 0
    if kind == "decoder check":
        import importlib.metadata as md
        fs = _load("test_frl_steps_smoke_for_lin", REPO / "tests" / "test_frl_steps_smoke.py")
        brotli, httpx2 = fs._decoder_modules(False)
        mp.setitem(sys.modules, "brotli", brotli)
        mp.setitem(sys.modules, "httpx2", httpx2)
        real = md.version
        stand = {"brotli": fs.BROTLI_NEW, "httpx2": fs.HTTPX2_VERSION}
        mp.setattr(md, "version", lambda name: stand.get(name.lower()) or real(name))
        exec(compile(argv[1], "<lin_run.sh decoder check>", "exec"), {"__name__": "__main__"})
        return 0
    if kind == "fetch":
        import huggingface_hub

        def snapshot_download(repo_id, revision=None, allow_patterns=None, **kw):
            assert (repo_id, revision) == ("Qwen/Qwen3.6-35B-A3B", REV), (repo_id, revision)
            if fail == "fetch":
                raise RuntimeError("the smoke test's injected failure")
            snap = Path(os.environ["LIN_SMOKE_HUB"]) / "models--Qwen--Qwen3.6-35B-A3B" / "snapshots" / revision
            if not snap.is_dir():
                shutil.copytree(Path(os.environ["LIN_SMOKE_TINY"]), snap)
            return str(snap)

        import time
        mp.setattr(huggingface_hub, "snapshot_download", snapshot_download)
        mp.setattr(time, "sleep", lambda seconds: _log({"kind": "sleep", "argv": [], "seconds": seconds}))
        exec(compile(argv[1], "<lin_run.sh fetch>", "exec"), {"__name__": "__main__"})
        return 0
    if kind in ("dataset", "dataset offline"):
        mp.setitem(sys.modules, "datasets", _datasets_module())
        exec(compile(argv[1], f"<lin_run.sh {kind}>", "exec"), {"__name__": "__main__"})
        return 0
    if kind == "launch read":
        exec(compile(argv[1], "<lin_run.sh launch read>", "exec"), {"__name__": "__main__"})
        return 0
    if kind == "measure":
        out = argv[argv.index("--out") + 1]
        if Path(out).stem == fail:
            print("RuntimeError: the smoke test's injected failure", file=sys.stderr)
            return 1
        replay = os.environ.get("LIN_SMOKE_REPLAY")
        if replay:
            shutil.copy(Path(replay) / out, out)
            print("LIN_RECEIPT replayed " + out)
            return 0
        return run_measure(argv)
    if kind in ("reduce", "plan"):
        sys.argv = list(argv)
        try:
            runpy.run_path(argv[0], run_name="__main__")
        except SystemExit as exc:
            if isinstance(exc.code, int):
                return exc.code
            print(exc.code, file=sys.stderr)
            return 1
        return 0
    print(f"smoke: lin_run.sh called python in a way this test has not seen: {argv!r}", file=sys.stderr)
    return 97


# --------------------------------------------------------------------------- #
# the sandbox: what tc1_drive.sh stages, where it stages it, started as it starts it
# --------------------------------------------------------------------------- #

def _manifest(path=TEMPLATE):
    return json.loads(path.read_text(encoding="utf-8"))


def _command(path=TEMPLATE):
    words = shlex.split(_manifest(path)["command"])
    env = dict(w.split("=", 1) for w in words if re.match(r"^[A-Z0-9_]+=", w))
    return env, [w for w in words if not re.match(r"^[A-Z0-9_]+=", w)]


GIT = r'''#!/bin/sh
# the sandbox's git: the lane head's checkout is a copy of this tree's package
if [ "$1" = clone ]; then dest=$(eval echo "\${$#}"); mkdir -p "$dest" && cp -r "$LIN_SMOKE_REPO/experts4bit_qlora" "$dest/"
  [ -z "${LIN_SMOKE_EDIT:-}" ] || printf '\n# an edit the lane head does not have\n' >> "$dest/experts4bit_qlora/$LIN_SMOKE_EDIT"
  exit 0; fi
[ "$1" = -C ] && shift 2
case "$1" in
  ls-remote) printf '%s\trefs/heads/main\n' "$LIN_SMOKE_MAIN";;
  merge-base) exit "${LIN_SMOKE_MERGED_RC:-0}";;
  rev-parse) echo "$LIN_SMOKE_TREE";;
esac
exit 0
'''


def _stage(root, manifest=TEMPLATE, *, runner_edit=None, measure_edit=None, **more_env):
    env, driver = _command(manifest)
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"], driver
    w = root / "tc1"
    for d in (w / "logs", root / "bin", root / "hub"):
        d.mkdir(parents=True)
    staged = env["TC1_EXTRA_STAGE"].split()
    assert f"bench/lin/{env['TC1_RUNNER']}" in staged, "tc1_drive refuses a runner that is not a staged file"
    for rel in staged:
        shutil.copy(REPO / rel, w / Path(rel).name)
    runner = w / env["TC1_RUNNER"]
    text = runner.read_text()
    assert text.count("W=/root/tc1;") == 1 and text.count("/proc/meminfo") == 2 and " " not in str(root)
    text = text.replace("/root/", f"{root}/").replace("/proc/meminfo", f"{root}/meminfo")
    runner.write_text(runner_edit(text) if runner_edit else text)
    if measure_edit:                                    # a mutant of the staged lin_measure.py (the box's own copy)
        staged = w / "lin_measure.py"
        staged.write_text(measure_edit(staged.read_text()))
    (root / "meminfo").write_text(f"MemTotal: {int(more_env.get('LIN_SMOKE_RAM_GB', '128')) * 1048576} kB\n")
    me = shlex.quote(str(Path(__file__).resolve()))
    shims = {"python": f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {me} --box-python "$@"\n',
             "pip": "#!/bin/sh\nexit 0\n", "git": GIT, "lscpu": "#!/bin/sh\necho 'Model name: a CPU'\n",
             "df": '#!/bin/sh\ncase "$*" in *--output=avail*) echo Avail; echo "${LIN_SMOKE_FREE_GB:-500}G";; '
                   '*) echo "sandbox 500G 100G 400G 20% /root";; esac\n',
             "nvidia-smi": "#!/bin/sh\necho 'a CPU standing in for cuda:0, 0 MiB, 0, 0, 0'\n"}
    for name, body in shims.items():
        (root / "bin" / name).write_text(body)
        (root / "bin" / name).chmod(0o755)
    import time
    box_env = {"PATH": f"{root / 'bin'}:/usr/bin:/bin", "HOME": str(root), "PYTHONPATH": str(REPO),
               "TC1_BOX": env["TC1_BOX"], "TC1_RUN_ID": "lin-s0-cpu-1", "TC1_RUN_NONCE": RUN_NONCE,
               "TC1_DEADLINE_EPOCH": str(int(time.time()) + 36000), "TC1_INSTANCE_ID": "0", "E4B_SHA": E4B_SHA,
               "GNF4_SHA": env["GNF4_SHA"], **REHEARSAL_ENV,
               "LIN_SMOKE_LOG": str(root / "python_calls.jsonl"), "LIN_SMOKE_HUB": str(root / "hub"),
               "LIN_SMOKE_TINY": os.environ["LIN_SMOKE_TINY"], "LIN_SMOKE_REPO": str(REPO), "LIN_SMOKE_TREE": TREE,
               "LIN_SMOKE_MAIN": MAIN,
               **{k: os.environ[k] for k in ("OMP_NUM_THREADS",) if k in os.environ}, **more_env}
    return w, runner, box_env


def _calls(root):
    log = root / "python_calls.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _run(root, w, runner, env):
    with open(w / "outer.log", "w") as outer:
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=1800)
    return types.SimpleNamespace(root=root, w=w, rc=done.returncode, calls=_calls(root), env=env)


def _rehearse(root, manifest=TEMPLATE, **more_env):
    return _run(root, *_stage(root, manifest, **more_env))


def _without(text, line):
    """``text`` with ``line`` (a whole line, asserted present once) removed: a mutant of a staged file."""
    assert text.count(line + "\n") == 1, line
    return text.replace(line + "\n", "")


def _evidence(w):
    logs = "".join(f"\n--- logs/{p.name} (tail)\n" + "\n".join(p.read_text(errors="replace").splitlines()[-15:])
                   for p in sorted((w / "logs").glob("*.log")))
    summary = (w / "summary.txt").read_text() if (w / "summary.txt").exists() else "(no summary.txt)"
    outer = (w / "outer.log").read_text(errors="replace")[-3000:] if (w / "outer.log").exists() else ""
    return f"\n--- summary.txt\n{summary}\n--- outer.log (tail)\n{outer}{logs}"


def _exit_files(run, code):
    w = run.w
    assert run.rc == code, f"lin_run.sh exited {run.rc}, not {code}{_evidence(w)}"
    assert (w / f"TC1_EXIT_CODE.{RUN_NONCE}").read_text().strip() == str(code)
    assert (w / f"TC1_SUCCESS.{RUN_NONCE}").exists() == (code == 0) and (w / f"TP_DONE.{RUN_NONCE}").exists()
    assert (w / "TC1_RUN_NONCE").read_text().strip() == RUN_NONCE
    return (w / "summary.txt").read_text()


def _measured(run):
    return [Path(c["argv"][c["argv"].index("--out") + 1]).stem for c in run.calls if c["kind"] == "measure"]


def _large_files(root):
    return [str(p.relative_to(root)) for p in root.rglob("*") if p.suffix == ".pt"]


def _tag(seed, rank, draw):
    return f"lin_s{seed}_r{rank}_{draw}"


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    pytest.importorskip("transformers.models.qwen3_5_moe", reason="needs transformers with Qwen3.5-MoE")
    pytest.importorskip("bitsandbytes")
    pytest.importorskip("tokenizers")
    pytest.importorskip("nf4_qlora", reason="Amendment 3's fused path runs grouped-nf4-gemm's nf4_qlora (its GEMM stood in)")
    snap = build_tiny(tmp_path_factory.mktemp("lin_tiny"))
    os.environ["LIN_SMOKE_TINY"] = str(snap)
    return snap


@pytest.fixture(scope="module")
def box(tiny, tmp_path_factory):
    """One rehearsal of the box's whole side (seed 0), shared by the tests that read what it left."""
    return _rehearse(tmp_path_factory.mktemp("lin_box"))


def _receipt(run, rank, draw, seed=0):
    path = run.w / "receipts" / f"{_tag(seed, rank, draw)}.json"
    assert path.exists(), f"no {path.name}{_evidence(run.w)}"
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- #
# one arm at the registration's 200 steps: the first step with a non-zero learning rate
# --------------------------------------------------------------------------- #

def test_the_first_step_with_a_nonzero_learning_rate_is_the_second(tiny, tmp_path):
    """The registration measures B's update and ||dW|| at the first optimizer step with a non-zero learning rate and says
    that is the second under train.py's schedule. Read from the step hook's own record of one arm run through the real
    trainer at STEPS 200 (warmup max(5, 200 // 10) = 20): step 1 at 0, step 2 at LR / 20, the hook's update record at
    step 2, every evaluation the registration names, and the end-of-run drift."""
    out = tmp_path / "receipts" / "lin_s0_r2_fanin_normal.json"
    env = {**_inherited_env(), "PYTHONPATH": str(REPO), "LIN_REHEARSAL": "1", "LIN_REHEARSAL_TOKEN_BUDGET": "256",
           "LIN_SMOKE_LOG": str(tmp_path / "calls.jsonl"), "E4B_SHA": E4B_SHA}
    for k in list(env):
        if k.startswith(("E4B_", "GNF4_")) and k != "E4B_SHA" or k in ("MODEL", "SEED", "R", "ALPHA", "STEPS", "OUT"):
            env.pop(k)
    done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--box-python", str(LIN / "lin_measure.py"),
                           "--draw", "fanin_normal", "--rank", "2", "--seed", "0", "--model", str(tiny), "--revision", REV,
                           "--adapters", str(tmp_path / "adapters"), "--out", str(out)],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=1500)
    assert done.returncode == 0 and out.exists(), done.stdout[-3000:] + done.stderr[-3000:]
    rec = json.loads(out.read_text())
    assert rec["env"]["STEPS"] == "200" and rec["env"]["TOKEN_BUDGET"] == "256" and rec["rehearsal"]
    steps = rec["steps"]
    assert len(steps) == 200 and [s["step"] for s in steps] == list(range(1, 201))
    assert steps[0]["lr"] == 0.0 and steps[1]["lr"] > 0, (steps[0]["lr"], steps[1]["lr"])
    assert math.isclose(steps[1]["lr"], 2e-4 / 20, rel_tol=1e-12)
    assert all(math.isclose(steps[k]["lr"], 2e-4 * k / 20, rel_tol=1e-12) for k in range(20))   # the warmup, step k + 1
    assert rec["first_nonzero_lr"]["step"] == 2 == rec["summary"]["first_nonzero_lr_step"]
    assert sorted(rec["eval"]["at"], key=int) == ["0", "50", "100", "150", "200"] and rec["eval"]["after"] is not None
    assert all(s["micro_count"] == 4 and len(s["micro_losses"]) == 4 and s["max_norm"] == 1.0 for s in steps)
    assert all(rec["a_drift"][p]["rel"] > 0 for p in ("gate_up", "down"))
    assert rec["memory"]["peak_alloc_bytes"] == MEM and rec["oom_backoffs"] == []
    assert not list(tmp_path.rglob("*.partial.json"))
    print(f"\nlin: first non-zero learning rate at optimizer step {rec['first_nonzero_lr']['step']} "
          f"(lr {steps[1]['lr']}); LR {steps[20]['lr']} first reached at step 21")
    assert steps[20]["lr"] == 2e-4


# --------------------------------------------------------------------------- #
# the box script, rehearsed
# --------------------------------------------------------------------------- #

def test_the_box_script_is_valid_bash():
    done = subprocess.run([BASH, "-n", str(LIN / "lin_run.sh")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_rehearsal_finishes_as_a_finished_box_does(box):
    summary = _exit_files(box, 0)
    assert "lin tripwire OK" in summary and "LIN seed 0 done: 12 of 12 receipts" in summary, summary
    assert "REHEARSAL -- NOT a reading (LIN_REHEARSAL=1)" in summary and (box.w / "REHEARSAL").exists()
    assert f"lane head {E4B_SHA}: package tree {TREE}; main at launch {MAIN}; main merged 1" in summary
    for line in summary.splitlines():
        if re.match(r"^lin_s\S+ rc=", line) or line.startswith("reduce rc="):
            assert " rc=0 " in line + " ", line
    assert not _large_files(box.root), _large_files(box.root)
    assert not (box.root / "lin-e4bsrc").exists() and not (box.root / "lin-adapters").exists()
    for log in sorted((box.w / "logs").glob("*.log")):
        assert "Traceback" not in log.read_text(errors="replace"), f"{log.name}{_evidence(box.w)}"
    assert sorted(p.name for p in (box.w / "receipts").iterdir()) == sorted(f"{_tag(0, r, d)}.json" for r, d in order(0))
    assert [c["kind"] for c in box.calls] == ["cuda probe", "install", "tripwire", "launch read", "reduce",
                                             "brotli install", "decoder check", "fetch", "dataset", "dataset offline"] \
        + ["measure"] * 12 + ["reduce"]


def test_the_processes_run_in_the_registered_rotated_order(box, tmp_path):
    def got(run):
        out = []
        for c in run.calls:
            if c["kind"] == "measure":
                a = c["argv"]
                out.append((int(a[a.index("--seed") + 1]), int(a[a.index("--rank") + 1]), a[a.index("--draw") + 1]))
        return out

    assert got(box) == [(0, r, d) for r, d in order(0)]
    for seed in (1, 2):                    # the other boxes, their processes replayed from nothing (order only)
        empty = tmp_path / f"replay{seed}"
        (empty / "receipts").mkdir(parents=True)
        for r, d in order(seed):
            (empty / "receipts" / f"{_tag(seed, r, d)}.json").write_text("{}\n")
        run = _rehearse(tmp_path / f"s{seed}", TC1_RUN_ID=f"lin-s{seed}-cpu-1", LIN_SMOKE_REPLAY=str(empty))
        _exit_files(run, 0)
        assert got(run) == [(seed, r, d) for r, d in order(seed)]
    assert order(1)[:3] == [(2, "fanin_uniform"), (2, "fanin_normal"), (2, "normal")]
    assert order(2)[:3] == [(2, "fanin_normal"), (2, "normal"), (2, "fanin_uniform")]


def test_every_receipt_binds_and_the_step_hook_finds_the_second_step(box):
    red = _load("lin_reduce_staged", box.w / "lin_reduce.py")
    launch = json.loads((box.w / "launch.json").read_text())
    assert launch["main_merged"] is True and launch["package_tree"] == TREE and launch["lane_head"] == E4B_SHA
    assert launch["seed"] == 0 and launch["run_id"] == "lin-s0-cpu-1"
    receipts, launches, origin, notes = red.load([box.w])
    assert launch["ranks"] == [2, 4, 8, 16] and launch["preflight"] is False and notes == []
    for r, d in order(0):
        rec = receipts[(0, r, d)]
        own = launches[origin[(0, r, d)]]
        assert red.void_reasons((0, r, d), rec, own, E4B_SHA, TREE, rehearsal=True) == [], (r, d)
        assert red.void_reasons((0, r, d), rec, own, E4B_SHA, TREE)                  # a rehearsal is never a reading
        assert rec["schema"] == "lin-receipt/3" and rec["preflight"] is False
        assert set(rec["clip"]) == {"1", "2", "k"} and rec["clip"]["1"]["norm"] == rec["steps"][0]["grad_norm"]
        assert rec["clip"]["2"]["a"] == min(1.0, 1.0 / rec["steps"][1]["grad_norm"])
        timing = rec["timing"]
        assert timing["evals"] == 4 and timing["load_s"] > 0 and timing["box_setup_s"] > 0
        assert math.isclose(timing["load_s"] + timing["steps_s"] + timing["evals_s"], timing["process_s"])
        assert rec["first_nonzero_lr"]["step"] == 2 and rec["steps"][0]["lr"] == 0.0 < rec["steps"][1]["lr"]
        assert rec["draw_check"]["lora_init"] == [d] and rec["draw_check"]["rank"] == r
        assert rec["path"]["fast_train"] is True and rec["path"]["offload_experts"] is False
        assert rec["path"]["layer_major"] is False and rec["env"]["FAST_TRAIN"] == "1" == rec["path"]["fast_train_env"]
        assert rec["path"]["fused"] == {"patched": 2, "rebound": 2, "skipped": {}, "dgrad": [True],
                                        "recurrent_fallbacks": rec["path"]["fused"]["recurrent_fallbacks"]}
        for flag in ("backward_prefetch", "backward_index_cache"):
            blk = rec["path"][flag]
            assert blk["engaged"] is False and blk["env"] is None and blk["state"] == "default", (flag, blk)
            assert blk["on_at_first_forward"] is False and blk["on_at_first_backward"] is False, (flag, blk)
            assert set(blk["stats"].values()) == {0}, (flag, blk)
        assert red.fused_path_problems(rec["path"]) == []
        assert rec["kernels"]["lora_path"]["padded"] + rec["kernels"]["lora_path"]["padded_bucketed"] > 0
        assert rec["draw_check"]["attention_lora_init"] == [d]
        assert rec["path"]["attention_adapters"] == 4 and rec["path"]["expert_modules"] == 2
        assert rec["package"]["package_tree"] == TREE and rec["package"]["e4b_commit"] == E4B_SHA
        assert rec["model"]["revision"] == rec["model"]["snapshot"] == REV
    s = {d: _receipt(box, 2, d)["draw_check"]["a0_rms"]["gate_up"] for d in ROT}
    assert math.isclose(s["normal"], 1 / 2, rel_tol=0.1)                 # N(0, (1/r)^2)
    assert math.isclose(s["fanin_normal"], (3 * 64) ** -0.5, rel_tol=0.1)  # N(0, 1/(3 d_in)), d_in 64 here
    assert math.isclose(s["fanin_uniform"], (3 * 64) ** -0.5, rel_tol=0.1)


def test_the_mechanism_holds_through_the_real_trainer(box):
    """P1, P2 and P3 against fanin_normal, on the tiny model's d_in (64), read by the reducer from the box's receipts:
    the trainer does with the draw what the registration's mechanism says (and the CPU clips nothing at these losses)."""
    red = _load("lin_reduce_staged", box.w / "lin_reduce.py")
    receipts, launches, origin, _ = red.load([box.w])
    status = red.statuses(receipts, launches, E4B_SHA, TREE, rehearsal=True, origin=origin)
    assert {v[0] for k, v in status.items() if k[0] == 0} == {"OK"}
    for name in ("P1", "P2", "P3"):
        _, numbers = red.scale_prediction(name, receipts, status, {"gate_up": 64, "down": 64})
        cells = numbers["cells"]
        assert len(cells) == 8 and all(c["ok"] for c in cells), (name, [c for c in cells if not c["ok"]])
        if name != "P1":                                   # nothing clips at steps 1 and 2 here: every k is 1, every cell graded
            assert numbers["graded_cells"] == 8 and {c["k_normal"] for c in cells} == {1.0}


def test_the_box_wrote_the_verdict_its_own_reducer_writes(box):
    red = _load("lin_reduce_staged", box.w / "lin_reduce.py")
    doc = red.reduce_dirs([box.w], E4B_SHA, TREE, rehearsal=True)
    assert (box.w / "lin_verdict.json").read_text() == red.canonical(doc), "byte for byte"
    assert doc["rehearsal"] is True and set(doc["verdicts"].values()) == {"UNTESTED"}, "one box is one seed of three"
    assert {k for k, v in doc["runs"].items() if v["status"] == "OK"} == {_tag(0, r, d) for r, d in order(0)}
    assert doc["reported"]["path_identical"] and doc["reported"]["data_identical"], doc["reported"]["path"]
    assert [len(v) for v in doc["reported"]["trainable_params_by_rank"].values()] == [1, 1, 1, 1]
    print("\nlin smoke (tiny Qwen3.5-MoE, seed 0): P1 cells", json.dumps(doc["numbers"]["P1"]["cells"][:2]))


def test_a_nan_loss_is_a_diverged_row(box, tmp_path):
    red = _load("lin_reduce_staged", box.w / "lin_reduce.py")
    copy = tmp_path / "box"
    shutil.copytree(box.w, copy)
    p = copy / "receipts" / f"{_tag(0, 2, 'fanin_uniform')}.json"
    rec = json.loads(p.read_text())
    rec["steps"][-1]["loss"] = "nan"
    p.write_text(json.dumps(rec))
    doc = red.reduce_dirs([copy], E4B_SHA, TREE, rehearsal=True)
    assert doc["runs"][_tag(0, 2, "fanin_uniform")]["status"] == "DIVERGED"
    assert doc["runs"][_tag(0, 2, "normal")]["status"] == "OK"


# --------------------------------------------------------------------------- #
# the script's other exits
# --------------------------------------------------------------------------- #

def test_a_failed_first_process_stops_the_box(box, tmp_path):
    bad = _rehearse(tmp_path, LIN_SMOKE_REPLAY=str(box.w), LIN_SMOKE_FAIL=_tag(0, 2, "normal"))
    summary = _exit_files(bad, 32)
    assert "FIRST PROCESS FAILED: stopping" in summary and _measured(bad) == [_tag(0, 2, "normal")], summary
    assert not any(c["kind"] == "reduce" and "--self-test" not in c["argv"] for c in bad.calls)


def test_a_failed_later_process_does_not_stop_the_box_and_leaves_a_void_row(box, tmp_path):
    bad = _rehearse(tmp_path, LIN_SMOKE_REPLAY=str(box.w), LIN_SMOKE_FAIL=_tag(0, 8, "fanin_uniform"))
    summary = _exit_files(bad, 11)
    assert "LIN seed 0 done: 11 of 12 receipts" in summary and _measured(bad) == [_tag(0, r, d) for r, d in order(0)]
    doc = json.loads((bad.w / "lin_verdict.json").read_text())
    assert doc["runs"][_tag(0, 8, "fanin_uniform")] == {"status": "VOID", "why": ["receipt missing"]}


@pytest.mark.parametrize("env,code,needle", [
    ({"GNF4_SHA": "846b512b905468c08f5748943d08769b572affa2"}, 9, "PIN REFUSED: GNF4_SHA="),
    ({"TC1_RUN_ID": "lin-cpu-1"}, 78, "RUN ID REFUSED: lin-cpu-1"),
    ({"TC1_RUN_ID": "lin-s0-r48-cpu-1"}, 78, "RUN ID REFUSED: lin-s0-r48-cpu-1 names a rank set other than r24, r816, r2, "
                                             "r4, r8 or r16"),
    ({"FAST_TRAIN": "1"}, 9, "ENV REFUSED: lever or trainer variable(s) set: FAST_TRAIN"),
    ({"FAST_TRAIN": "0"}, 9, "ENV REFUSED: lever or trainer variable(s) set: FAST_TRAIN"),
    ({"E4B_BACKWARD_PREFETCH": "1"}, 9, "ENV REFUSED: lever or trainer variable(s) set: E4B_BACKWARD_PREFETCH"),
    ({"E4B_BACKWARD_INDEX_CACHE": "0"}, 9, "ENV REFUSED: lever or trainer variable(s) set: E4B_BACKWARD_INDEX_CACHE"),
    ({"E4B_LORA_INIT": "fanin_normal"}, 9, "ENV REFUSED: lever or trainer variable(s) set: E4B_LORA_INIT"),
    ({"LIN_SMOKE_PROBE": "ok torch=2.8.0+cu128 cc=8.9 name=NVIDIA_L40S"}, 15, "refused: card"),
    ({"LIN_SMOKE_PROBE": "ok torch=2.9.0+cu128 cc=12.0 name=NVIDIA_GeForce_RTX_5090"}, 28, "refused: torch"),
    ({"LIN_SMOKE_PROBE": "no-cuda torch 2.8.0+cu128"}, 18, "BOX_REFUSED cuda=unusable"),
    ({"LIN_SMOKE_FREE_GB": "119"}, 13, "BOX REFUSED: 119 GB free"),
    ({"LIN_SMOKE_RAM_GB": "63"}, 16, "BOX REFUSED: 63 GiB host RAM"),
], ids=["gnf4-pin", "run-id", "rank-set", "lever", "fast-train-off", "prefetch", "index-cache", "draw-from-outside", "card",
        "torch", "cuda", "disk", "ram"])
def test_a_refusal_before_the_install_costs_nothing(tiny, tmp_path, env, code, needle):
    bad = _rehearse(tmp_path, **env)
    summary = _exit_files(bad, code)
    assert needle in summary, summary
    assert not any(c["kind"] in ("install", "tripwire", "fetch", "measure") for c in bad.calls)


def test_a_guard_that_cannot_fit_is_refused_before_the_install(tiny, tmp_path):
    import time
    bad = _rehearse(tmp_path, TC1_DEADLINE_EPOCH=str(int(time.time()) + 6000))       # the fit needs 6,375 s
    summary = _exit_files(bad, 41)
    assert "REFUSED: needs 6375s (fit 5100s x 125%)" in summary and not any(c["kind"] == "install" for c in bad.calls)


def test_a_lane_head_without_current_main_is_refused_with_its_launch_record(tiny, tmp_path):
    bad = _rehearse(tmp_path, LIN_SMOKE_MERGED_RC="1")
    summary = _exit_files(bad, 9)
    assert "main merged 0" in summary and "TRIPWIRE FAIL" in summary
    assert "does not hold current main" in (bad.w / "logs" / "tripwire.log").read_text()
    assert json.loads((bad.w / "launch.json").read_text())["main_merged"] is False
    assert not any(c["kind"] in ("fetch", "measure") for c in bad.calls)


def test_an_installed_package_that_is_not_the_lane_heads_fails_the_tripwire(tiny, tmp_path):
    bad = _rehearse(tmp_path / "files", LIN_SMOKE_EDIT="train.py")
    assert "TRIPWIRE FAIL" in _exit_files(bad, 9)
    assert "is not the lane head's" in (bad.w / "logs" / "tripwire.log").read_text()
    bad = _rehearse(tmp_path / "commit", LIN_SMOKE_INSTALLED_E4B="f" * 40)
    assert "TRIPWIRE FAIL" in _exit_files(bad, 9)
    assert not any(c["kind"] in ("fetch", "measure") for c in bad.calls)


# --------------------------------------------------------------------------- #
# Amendment 3: the fused expert path, and its mutants
# --------------------------------------------------------------------------- #

def _measure_alone(tiny, tmp_path, draw, rank, *, lin_measure=LIN / "lin_measure.py", **env_more):
    """One lin_measure.py process through the sandbox's python (the stand-ins and the frozen-GEMM stand-in), as a rehearsal
    of 4 steps; returns (CompletedProcess, receipt path)."""
    out = tmp_path / "receipts" / f"lin_s0_r{rank}_{draw}.json"
    env = {**_inherited_env(), "PYTHONPATH": str(REPO), **REHEARSAL_ENV, "LIN_SMOKE_LOG": str(tmp_path / "calls.jsonl"),
           "E4B_SHA": E4B_SHA, **env_more}
    for k in list(env):
        if k.startswith(("E4B_", "GNF4_")) and k != "E4B_SHA" or k in ("MODEL", "SEED", "R", "ALPHA", "STEPS", "OUT",
                                                                         "FAST_TRAIN"):
            env.pop(k)
    env.update({k: v for k, v in env_more.items()})
    done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--box-python", str(lin_measure),
                           "--draw", draw, "--rank", str(rank), "--seed", "0", "--model", str(tiny), "--revision", REV,
                           "--adapters", str(tmp_path / "adapters"), "--out", str(out)],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=900)
    return done, out


@pytest.mark.parametrize("draw", ["normal", "fanin_normal"])
def test_the_fused_path_trains_the_arms_own_adapters(tiny, tmp_path, draw):
    """Amendment 3, section 3: on the fused path every call into grouped-nf4-gemm's fused LoRA entry is handed the
    ExpertsLoRA modules' own A and B (the arm's draw), in training forwards (the checkpoint's recompute) and in no-grad
    ones (the first checkpointed forward, the evaluations, the generations), with the dgrad backward requested; the
    receipt says the trainer took the path, every module patched and rebound, none skipped."""
    evidence = tmp_path / "evidence.json"
    done, out = _measure_alone(tiny, tmp_path, draw, 2, LIN_SMOKE_EVIDENCE=str(evidence))
    assert done.returncode == 0 and out.exists(), done.stdout[-3000:] + done.stderr[-3000:]
    ev = json.loads(evidence.read_text())
    assert ev["a_ids_are_the_modules"] and ev["b_ids_are_the_modules"], ev
    assert ev["modules"] == 2 and ev["a_ids"] == 4 and ev["b_ids"] == 4 and ev["lora_init"] == [draw], ev
    assert ev["lora_grad"] > 0 and ev["lora_nograd"] > 0 and ev["lora_calls"] == ev["lora_grad"] + ev["lora_nograd"]
    assert ev["frozen_calls"] == ev["lora_calls"] and ev["dgrad_kernel"] == [True], ev
    rec = json.loads(out.read_text())
    assert rec["path"]["fast_train"] is True and rec["summary"]["fast_train"] is True
    assert rec["path"]["fused"]["patched"] == rec["path"]["fused"]["rebound"] == rec["path"]["expert_modules"] == 2
    assert rec["draw_check"]["lora_init"] == [draw] == rec["draw_check"]["attention_lora_init"]
    assert "[fast-train] 2 ExpertsLoRA wrapper(s) on the fused path (dgrad=True)" in done.stdout + done.stderr


def test_a_process_whose_trainer_would_not_take_the_fused_path_refuses(tiny, tmp_path):
    """lin_measure.py's own guard (Amendment 3, section 7): its trainer environment without FAST_TRAIN (the mutant copy
    below) leaves the trainer on the reference loop, and the process refuses before the model load."""
    mutant = tmp_path / "lin_measure.py"
    text = (LIN / "lin_measure.py").read_text()
    line = 'PATH_ENV = {"FAST_TRAIN": "1"}'
    assert text.count(line) == 1
    mutant.write_text(text.replace(line, "PATH_ENV = {}"))
    done, out = _measure_alone(tiny, tmp_path, "normal", 2, lin_measure=mutant)
    assert done.returncode != 0 and not out.exists()
    assert "LIN REFUSED: the trainer would not take the fused expert path (FAST_TRAIN=False" in done.stdout + done.stderr
    assert "loading " not in done.stdout, "refused before the model load"


def test_a_box_that_does_not_set_fast_train_fails_the_tripwire(tiny, tmp_path):
    """The mutant runner without ``export FAST_TRAIN=1``: the tripwire refuses (9) before the download."""
    bad = _rehearse(tmp_path, runner_edit=lambda text: _without(text, "export FAST_TRAIN=1"))
    assert "TRIPWIRE FAIL" in _exit_files(bad, 9)
    assert "FAST_TRAIN=None: the box sets 1" in (bad.w / "logs" / "tripwire.log").read_text()
    assert not any(c["kind"] in ("fetch", "measure") for c in bad.calls)


def test_a_kernel_package_without_the_dgrad_argument_fails_the_tripwire(tiny, tmp_path):
    bad = _rehearse(tmp_path, LIN_SMOKE_NO_DGRAD="1")
    assert "TRIPWIRE FAIL" in _exit_files(bad, 9)
    assert "no dgrad argument" in (bad.w / "logs" / "tripwire.log").read_text()
    assert not any(c["kind"] in ("fetch", "measure") for c in bad.calls)


def test_a_box_whose_processes_drop_the_fused_path_stops_at_its_first(tiny, tmp_path):
    """The mutant lin_measure.py staged without FAST_TRAIN in its trainer environment: the box exports 1, the process
    refuses the variable as set from outside, and the box stops at its first process (32), with no receipt."""
    bad = _rehearse(tmp_path, measure_edit=lambda text: text.replace('PATH_ENV = {"FAST_TRAIN": "1"}', "PATH_ENV = {}"))
    summary = _exit_files(bad, 32)
    assert "FIRST PROCESS FAILED: stopping" in summary and _measured(bad) == [_tag(0, 2, "normal")]
    assert "trainer variables or levers set from outside: FAST_TRAIN" in (bad.w / "logs" /
                                                                        f"{_tag(0, 2, 'normal')}.log").read_text()
    assert list((bad.w / "receipts").iterdir()) == []


def test_a_failed_fetch_is_10(tiny, tmp_path):
    bad = _rehearse(tmp_path, LIN_SMOKE_FAIL="fetch")
    assert "qwen36: FETCH FAILED" in _exit_files(bad, 10) and _measured(bad) == []


def test_the_box_codes_are_the_documented_ones():
    script = (LIN / "lin_run.sh").read_text()
    codes = sorted({int(c) for c in re.findall(r"finish (\d+)", script)})
    assert codes == [0, 9, 10, 11, 13, 15, 16, 18, 21, 22, 28, 32, 41, 78, 130], codes
    head = script.split("set -uo pipefail", 1)[0]
    for c in codes[1:-1]:
        assert re.search(rf"\b{c}\b", head), f"exit code {c} is not documented in the header"


# --------------------------------------------------------------------------- #
# Amendment 1, section 5: the pre-flight and a split box
# --------------------------------------------------------------------------- #

def test_the_pre_flight_box_runs_one_process_and_writes_the_plan(tiny, tmp_path):
    run = _rehearse(tmp_path, PREFLIGHT_MANIFEST, TC1_RUN_ID="lin-pre-2", LIN_REHEARSAL_STEPS="6",
                    LIN_REHEARSAL_EVAL_EVERY="3")
    summary = _exit_files(run, 0)
    assert "LIN pre-flight done: its receipt and lin_plan.json" in summary and "plan rc=0 LIN_PLAN {" in summary
    measured = [c for c in run.calls if c["kind"] == "measure"]
    assert len(measured) == 1 and measured[0]["argv"][:2] == ["lin_measure.py", "--preflight"]
    a = measured[0]["argv"]
    assert (a[a.index("--rank") + 1], a[a.index("--draw") + 1], a[a.index("--seed") + 1]) == ("16", "normal", "0")
    assert [c["kind"] for c in run.calls][-2:] == ["measure", "plan"]
    assert not any(c["kind"] == "reduce" and "--self-test" not in c["argv"] for c in run.calls), "no reducer reads it"
    assert os.listdir(run.w / "receipts") == ["lin_pre_s0_r16_normal.json"]
    rec = json.loads((run.w / "receipts" / "lin_pre_s0_r16_normal.json").read_text())
    assert rec["schema"] == "lin-preflight/2" and rec["preflight"] is True and rec["env"]["R"] == "16"
    assert rec["path"]["fast_train"] is True and rec["env"]["FAST_TRAIN"] == "1" and "fast_train=1" in summary
    assert json.loads((run.w / "launch.json").read_text())["fused_path"]["fast_train"] is True
    assert len(rec["steps"]) == 6 and rec["timing"]["evals"] == 4 and rec["timing"]["box_setup_s"] > 0
    launch = json.loads((run.w / "launch.json").read_text())
    assert launch["preflight"] is True and launch["ranks"] == [16] and launch["seed"] == 0
    plan = json.loads((run.w / "lin_plan.json").read_text())
    assert plan["rehearsal"] is True and plan["outcome"] in ("THREE", "SIX", "STOP")
    assert math.isclose(plan["T_s"], rec["timing"]["load_s"] + 200 * rec["timing"]["step_mean_s"]
                        + 6 * rec["timing"]["eval_mean_s"])                  # the trainer's six evaluations
    assert "LIN_PLAN TOTAL: the lane's worst case is" in summary
    red = _load("lin_reduce_preflight", run.w / "lin_reduce.py")
    doc = red.reduce_dirs([run.w], E4B_SHA, TREE, rehearsal=True)
    assert {v["why"][0] for v in doc["runs"].values()} == {"receipt missing"}, "the reducer never reads the pre-flight"
    # Amendment 3, section 7: the plan refuses this receipt off the fused path, or partly on it
    lp = _load("lin_plan_preflight", run.w / "lin_plan.py")
    assert lp.refusals(rec, rehearsal=True) == []
    for edit in (lambda r: r["path"].update(fast_train=False), lambda r: r["env"].pop("FAST_TRAIN"),
                 lambda r: r["path"]["fused"].update(skipped={"K not divisible by 64": 1}, patched=1),
                 lambda r: r["path"]["backward_prefetch"].update(engaged=True)):
        bad = json.loads(json.dumps(rec))
        edit(bad)
        assert lp.refusals(bad, rehearsal=True), bad["path"]


def test_a_split_box_runs_its_two_ranks_in_the_registered_order(tiny, tmp_path):
    stub = tmp_path / "stubs"
    (stub / "receipts").mkdir(parents=True)
    for r, d in order(1):
        (stub / "receipts" / f"{_tag(1, r, d)}.json").write_text("{}\n")
    run = _rehearse(tmp_path / "box", TC1_RUN_ID="lin-s1-r816-cpu-1", LIN_SMOKE_REPLAY=str(stub))
    summary = _exit_files(run, 0)
    assert "LIN seed 1 done: 6 of 6 receipts" in summary and "ranks=8,16" in summary
    assert _measured(run) == [_tag(1, r, d) for r, d in order(1) if r in (8, 16)]
    assert json.loads((run.w / "launch.json").read_text())["ranks"] == [8, 16]


@pytest.mark.parametrize("seed,rank", [(2, 4), (0, 16)])
def test_a_one_rank_box_runs_its_three_draws_in_the_registered_order(tiny, tmp_path, seed, rank):
    """Amendment 2, section 2's third tier: run id lin-s<seed>-r<rank>-..., the rank's three draws rotated by the seed."""
    stub = tmp_path / "stubs"
    (stub / "receipts").mkdir(parents=True)
    for r, d in order(seed):
        (stub / "receipts" / f"{_tag(seed, r, d)}.json").write_text("{}\n")
    run = _rehearse(tmp_path / "box", TC1_RUN_ID=f"lin-s{seed}-r{rank}-cpu-1", LIN_SMOKE_REPLAY=str(stub))
    summary = _exit_files(run, 0)
    assert f"LIN seed {seed} done: 3 of 3 receipts" in summary and f"ranks={rank} " in summary
    assert _measured(run) == [_tag(seed, r, d) for r, d in order(seed) if r == rank]
    assert json.loads((run.w / "launch.json").read_text())["ranks"] == [rank]


if __name__ == "__main__":
    if sys.argv[1:2] != ["--box-python"]:
        sys.exit("this file is a pytest module; `--box-python ...` is the sandbox's interpreter")
    sys.path.insert(0, str(REPO))
    sys.exit(_box_python(sys.argv[2:]))
