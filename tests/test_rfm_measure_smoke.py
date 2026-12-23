# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RFM's box kit, rehearsed on a CPU before its one paid run (bench/rfm/, RFM-PREREG.md, #2199).

The rehearsal runs ``bench/rfm/rfm_run.sh`` ITSELF in a sandbox: the files the manifest template stages plus the driver's own
``tp4_alpaca.py``, copied flat as ``tc1_drive.sh`` copies them, started with the environment ``tc1_drive.sh`` passes and nothing
else. The script's four ``python rfm_measure.py route ...`` processes are real separate processes running the real ``main()``:
its parser, ``build_fixture``, ``_load``, the arm switch, the ``_project`` counters, the layer and router hooks, the three
passes and the receipt; then the real ``rfm_reduce.py``. Under them run the SHIPPED ``ExpertsLoRA.forward`` and the vendored
``Experts4bit`` (``_project``, ``_dequantize_expert``: bitsandbytes' NF4 dequantize, on the CPU), inside transformers' own
``Qwen3MoeForCausalLM`` (a tiny configuration with the real model's layer, expert and top-k counts: 48, 128, 8), so the router
and the decoder stack are the code the hooks are written against, and arm C's fp32 compute is real fp32 compute.

Short rehearsals after it walk the script's other exits: a box under the disk floor, a tripwire refusal, the fetch, the
dataset (its builder failing, and its hash not the registered one), R1 failing, and a later process failing (the finished
rehearsal's receipts replayed for the processes that live).

Stood in for, because a Mac has none of them (each stand-in checks its caller against the real signature it replaces):

- ``load_moe_4bit_streaming``: builds that tiny model and puts each layer's experts in an ``Experts4bit.from_float`` NF4 base
  under an ``ExpertsLoRA``, as ``loader.py`` lines 1878-1882 do on a resident load. For Amendment 4's families the fetch
  stand-in writes the pinned ``config.json`` into the snapshot, and the loader stand-in builds transformers' own class for
  it (``OlmoeForCausalLM``, ``MixtralForCausalLM``, ``Qwen3_5MoeForCausalLM``) with the real layer, expert and top-k counts
  at tiny widths, and returns the checkpoint's own config beside it, as the loader returns it.
- ``AutoTokenizer.from_pretrained``: a word-hashing tokenizer with an eos id.
- ``tp4_alpaca.py``'s download: a stand-in ``ds_alpaca.json`` of Alpaca-shaped rows. The registered sha256 of the real file is
  replaced by the stand-in's in the staged copies of the box script and the reducer (one occurrence each, asserted), and
  nowhere else.
- ``.to("cuda")``, ``torch.cuda.*``; on the box's side of the script: ``pip``, the model fetch, ``nvidia-smi``, ``lscpu``, GNU
  ``df``. The tripwire's own Python runs, with CUDA, the installed e4b commit and the box's pinned versions answered for.
  A family box's fetch runs its own retry loop around the ``snapshot_download`` stand-in, with ``time.sleep`` recorded
  instead of slept.
- for a family box's decoder check (Amendment 4's download): ``brotli`` and ``httpx2``. The ``httpx2`` stand-in decodes
  ``br`` with the call httpx2 2.18.1's ``BrotliDecoder.decode`` makes (``process(data, output_buffer_limit=...)``); the
  ``brotli`` stand-in takes that argument as brotli 1.2 does, or refuses it as the image's older Brotli does
  (``RFM_SMOKE_FAIL=brotli``).

Not reached from here: the real loader and checkpoint, CUDA's GEMMs and their run-to-run behaviour (a CPU repeats itself, so P3
holds here by construction), the 40-minute bound on a process, ``tc1_drive.sh`` itself. The rehearsal needs this environment's
transformers and bitsandbytes to be the box's pins (5.18.0, 0.50.2): the hooks and the tripwire read their source.

This file is also the sandbox's ``python``: ``python test_rfm_measure_smoke.py --box-python <arguments>``.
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
import struct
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
RFM = REPO / "bench" / "rfm"
if __name__ == "__main__":                     # the sandbox's python starts in the run directory, not in the checkout
    sys.path.insert(0, str(REPO))

LAYERS, EXPERTS, TOP_K = 48, 128, 8            # Qwen3-30B-A3B's counts, which the reducer requires
HIDDEN, INTER, HEADS, KV_HEADS, VOCAB = 64, 64, 2, 1, 512   # tiny; NF4's blocksize of 64 divides both widths; GQA as the real 32/4
SNAPSHOT_SEED = 20261216
BOX_PINS = {"transformers": "5.18.0", "bitsandbytes": "0.50.2"}
E4B_SHA, RUN_NONCE = "e4b0" * 10, "5m0ke" * 8
REGISTERED_DS = "5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb"
QWEN_REV = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
BASH = shutil.which("bash") or "/bin/bash"


# --------------------------------------------------------------------------- #
# the stand-in dataset and tokenizer
# --------------------------------------------------------------------------- #

def _stand_in_ds() -> bytes:
    """Alpaca-shaped rows, deterministic: what the smoke test's tp4_alpaca.py writes in place of the real build."""
    words = ("route", "expert", "token", "margin", "layer", "gate", "sum", "flip", "set", "score", "the", "a", "of")
    rows = []
    for i in range(400):
        pick = [words[(i * 7 + j * 3) % len(words)] for j in range(12 + i % 9)]
        rows.append({"instruction": f"Explain item {i}: " + " ".join(pick[:6]),
                     "input": "" if i % 3 else " ".join(pick[3:9]), "output": " ".join(pick) + f" ({i})"})
    ds = {"source": {"repo_id": "a stand-in"}, "seed": 3407, "n_train": len(rows), "n_eval": 0, "train": rows, "eval": []}
    return json.dumps(ds, sort_keys=True, separators=(",", ":")).encode()


STAND_IN_DS_SHA = hashlib.sha256(_stand_in_ds()).hexdigest()


class _Tokenizer:
    """``AutoTokenizer``'s call as build_fixture uses it: ``tok(text, add_special_tokens=False).input_ids``, ``eos_token_id``."""
    eos_token_id = 2

    def __init__(self, path):
        self.name_or_path = str(path)

    def __call__(self, text, add_special_tokens=True):
        assert add_special_tokens is False, "the fixture tokenizes with no special tokens added"
        ids = [3 + int(hashlib.sha256(w.encode()).hexdigest()[:6], 16) % (VOCAB - 3) for w in text.split()]
        return types.SimpleNamespace(input_ids=ids)


# --------------------------------------------------------------------------- #
# the loader: transformers' own Qwen3-MoE, tiny, with the loader's resident NF4 experts
# --------------------------------------------------------------------------- #

_REAL = {}
# What the in-process tests ask the loader stand-in for: routers of another class than the checkpoint's, and every
# router's logits as it produces them. The box's processes never set these.
_STAND_IN = {"router_subclass": False, "logits": None}


def _real(module_name, attr):
    """The shipped object a stand-in replaces, read before anything is patched."""
    return getattr(importlib.import_module(module_name), attr)


def _fake_load_moe_4bit_streaming(*args, **kwargs):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from experts4bit_qlora import Experts4bit
    from experts4bit_qlora.lora import ExpertsLoRA
    bound = inspect.signature(_REAL["load_moe_4bit_streaming"]).bind(*args, **kwargs)
    bound.apply_defaults()
    a = bound.arguments
    assert Path(a["model_id"]).is_dir(), f"no snapshot at {a['model_id']!r}"
    assert a["device"] == "cuda" and a["quant_type"] == "nf4" and a["dtype"] == torch.bfloat16
    assert not a["offload"] and a["arena"] is None and not a["arena_train"], "RFM's load is the resident one"
    rng = torch.get_rng_state()                # the snapshot's bytes are not a draw from the caller's generator
    torch.manual_seed(SNAPSHOT_SEED)
    if (Path(a["model_id"]) / "config.json").is_file():   # Amendment 4: a family's snapshot holds its pinned config
        cfg, model, returned = _tiny_family_model(Path(a["model_id"]), a["dtype"])
    else:
        cfg = Qwen3MoeConfig(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=INTER, moe_intermediate_size=INTER,
                             num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=KV_HEADS,
                             max_position_embeddings=512, num_experts=EXPERTS, num_experts_per_tok=TOP_K,
                             decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True)
        model = Qwen3MoeForCausalLM(cfg).to(a["dtype"])
        returned = cfg
    torch.set_rng_state(rng)
    for la, layer in enumerate(model.model.layers):
        if _STAND_IN["router_subclass"]:       # a router the table does not name, with its own class name
            gate = layer.mlp.gate
            gate.__class__ = type("_StandInRouter", (type(gate),), {"__module__": __name__})
        if _STAND_IN["logits"] is not None:
            layer.mlp.gate.register_forward_hook(
                lambda m, i, o, _la=la: _STAND_IN["logits"].append((_la, o[0].detach().clone())))
        dense = layer.mlp.experts
        base = Experts4bit.from_float(dense.gate_up_proj.detach(), dense.down_proj.detach(), has_gate=True,
                                      activation=torch.nn.functional.silu, quant_type=a["quant_type"],
                                      compute_dtype=a["dtype"], blocksize=a["blocksize"])          # loader.py 1878-1881
        layer.mlp.experts = ExpertsLoRA(base, r=a["r"], alpha=a["alpha"], dtype=a["dtype"])          # loader.py 1882
    for name, p in model.named_parameters():
        if "lora" not in name:
            p.requires_grad_(False)
    return model, returned


# Amendment 4's families: the box fetches the pinned revision, whose config.json is byte-identical to the fixture's
FAMILY_FIXTURES = {"allenai/OLMoE-1B-7B-0924-Instruct": "olmoe-1b-7b-0924-instruct",
                   "mistralai/Mixtral-8x7B-Instruct-v0.1": "mixtral-8x7b-instruct-v0.1",
                   "Qwen/Qwen3.6-35B-A3B": "qwen3.6-35b-a3b"}
TOPOLOGY = REPO / "tests" / "fixtures" / "topology_controls"


def _tiny_family_model(snapshot, dtype):
    """transformers' own class for the snapshot's pinned config (OLMoE, Mixtral, Qwen3.6's text tower: the class the
    loader builds from ``text_config``), with the real layer, expert and top-k counts and the tiny widths above. Returns the
    tiny config, the model and the checkpoint's own config, which is what the loader returns beside the model."""
    from transformers import AutoConfig, AutoModelForCausalLM
    full = AutoConfig.from_pretrained(str(snapshot))           # returned untouched, as the loader returns it
    fresh = AutoConfig.from_pretrained(str(snapshot))          # a second copy, shrunk below
    cfg = getattr(fresh, "text_config", None) or fresh
    small = {"vocab_size": VOCAB, "hidden_size": HIDDEN, "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS,
             "intermediate_size": INTER, "moe_intermediate_size": INTER, "shared_expert_intermediate_size": INTER,
             "max_position_embeddings": 512, "linear_key_head_dim": 8, "linear_value_head_dim": 8,
             "linear_num_key_heads": 2, "linear_num_value_heads": 2}
    for key, value in small.items():
        if getattr(cfg, key, None) is not None:
            setattr(cfg, key, value)
    return cfg, AutoModelForCausalLM.from_config(cfg).to(dtype), full


def _cpu_for_cuda(x):
    return "cpu" if isinstance(x, str) and x.startswith("cuda") else x


def install_fakes(mp, *, tripwire=False):
    """Everything this file stands in for, installed through one ``pytest.MonkeyPatch``."""
    import experts4bit_qlora
    import transformers
    if not _REAL:
        _REAL.update(load_moe_4bit_streaming=_real("experts4bit_qlora.loader", "load_moe_4bit_streaming"),
                     version=importlib.metadata.version, distribution=importlib.metadata.distribution, to=torch.Tensor.to)
    mp.setattr(experts4bit_qlora, "load_moe_4bit_streaming", _fake_load_moe_4bit_streaming, raising=False)
    mp.setattr(transformers.AutoTokenizer, "from_pretrained", lambda path, *a, **k: _Tokenizer(path))
    mp.setattr(torch.cuda, "synchronize", lambda *a: None)
    mp.setattr(torch.cuda, "get_device_name", lambda *a: "a CPU standing in for cuda:0")
    mp.setattr(torch.cuda, "max_memory_allocated", lambda *a: 0)       # a family receipt's peak (a description)
    mp.setattr(torch.cuda, "max_memory_reserved", lambda *a: 0)

    def to(self, *args, **kwargs):
        if "device" in kwargs:
            kwargs["device"] = _cpu_for_cuda(kwargs["device"])
        return _REAL["to"](self, *[_cpu_for_cuda(x) for x in args], **kwargs)

    mp.setattr(torch.Tensor, "to", to)
    if tripwire:                               # what only the box can answer: CUDA, the installed commit, the pinned versions
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 0))
        installed = os.environ.get("RFM_SMOKE_INSTALLED_E4B", os.environ["E4B_SHA"])

        def distribution(name):
            if name != "experts4bit-qlora":
                return _REAL["distribution"](name)
            return types.SimpleNamespace(version="0+not.installed.here", read_text=lambda fn: json.dumps(
                {"vcs_info": {"commit_id": installed}}) if fn == "direct_url.json" else None)

        def version(name):
            if name == "experts4bit-qlora":
                return "0+not.installed.here"
            return BOX_PINS.get(name) or _REAL["version"](name)

        mp.setattr(importlib.metadata, "distribution", distribution)
        mp.setattr(importlib.metadata, "version", version)


# --------------------------------------------------------------------------- #
# Amendment 4's download: ``brotli`` and ``httpx2`` for a family box's decoder check
# --------------------------------------------------------------------------- #

BROTLI_NEW, BROTLI_OLD = "1.2.1", "1.1.0"      # what brotli>=1.2.0 installs today; the image's build is older than 1.2
HTTPX2_VERSION = "2.18.1"                      # the image's
DECODE_CHUNK = 2**20                           # httpx2 2.18.1's MAX_DECODE_CHUNK_SIZE (_decoders.py:53)
BROTLI_INSTALL = ["-m", "pip", "install", "-q", "--no-input", "--prefer-binary", "brotli>=1.2.0"]


def _decoder_modules(old):
    """A ``brotli`` (1.2's ``process`` signature, or the older one that takes no keyword arguments) and an ``httpx2`` whose
    ``Response.read()`` decodes ``br`` as httpx2 2.18.1's ``BrotliDecoder.decode`` does (_decoders.py:185-197). The
    compressed form is zlib behind a marker: what these stand for is the call, not the codec."""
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


def _kind(argv):
    """A name for each ``python ...`` call of rfm_run.sh."""
    if argv[:3] == ["-m", "pip", "install"]:
        return "brotli install" if argv == BROTLI_INSTALL else "install"
    if argv == ["-"]:
        return "tripwire"
    if argv[0] == "-c":
        for token, kind in (("httpx2", "decoder check"), ("snapshot_download", "fetch")):
            if token in argv[1]:
                return kind
    if Path(argv[0]).name == "tp4_alpaca.py":
        return "dataset"
    return {"rfm_measure.py": "measure", "rfm_reduce.py": "reduce", "rfm_family.py": "family"}.get(argv[0], repr(argv))


# --------------------------------------------------------------------------- #
# the sandbox's ``python``
# --------------------------------------------------------------------------- #

def _box_python(argv):
    """One ``python ...`` call of rfm_run.sh. Every call is logged; a call this file has not seen exits 97."""
    with open(os.environ["RFM_SMOKE_LOG"], "a") as f:
        f.write(json.dumps({"argv": argv, "cwd": os.getcwd(), "seen_e4b_sha": os.environ.get("E4B_SHA"),
                            "gemv": os.environ.get("E4B_INFER_GEMV"),
                            "order": os.environ.get("E4B_REFERENCE_EXPERT_ORDER", "<unset>")}) + "\n")
    mp = pytest.MonkeyPatch()
    if argv[:3] == ["-m", "pip", "install"]:
        return 0
    fail = os.environ.get("RFM_SMOKE_FAIL")
    if argv[0] == "rfm_measure.py" and os.environ.get("RFM_SMOKE_REPLAY"):
        # the failure rehearsal: a finished rehearsal's receipts stand for the processes, but for the one that dies
        out = argv[argv.index("--out") + 1]
        if Path(out).stem == fail:
            print("RuntimeError: the smoke test's injected failure", file=sys.stderr)
            return 1
        shutil.copy(Path(os.environ["RFM_SMOKE_REPLAY"]) / out, out)
        print("RFM_RECEIPT replayed " + out)
        return 0
    if argv == ["-"] or argv[0] == "rfm_measure.py":
        globals()["torch"] = importlib.import_module("torch")
    if argv == ["-"]:                          # the tripwire, from the script's here-document
        install_fakes(mp, tripwire=True)
        exec(compile(sys.stdin.read(), "<rfm_run.sh tripwire>", "exec"), {"__name__": "__main__"})
        return 0
    if argv[0] == "-c" and "httpx2" in argv[1]:   # a family box's decoder check, between the tripwire and the fetch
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
        exec(compile(argv[1], "<rfm_run.sh decoder check>", "exec"), {"__name__": "__main__"})
        return 0
    if argv[0] == "-c" and "snapshot_download" in argv[1]:
        real = _real("huggingface_hub", "snapshot_download")
        attempts = []

        def note(**event):                     # the fetch's own retry loop runs: its attempts and pauses are recorded
            with open(Path(os.environ["RFM_SMOKE_LOG"]).with_name("fetch_events.jsonl"), "a") as f:
                f.write(json.dumps({"pid": os.getpid(), **event}) + "\n")

        def snapshot_download(*a, **k):
            inspect.signature(real).bind(*a, **k)
            attempts.append(len(attempts) + 1)
            note(attempt=attempts[-1])
            fails = int(os.environ.get("RFM_SMOKE_FETCH_FAILS", 0))          # the first `fails` attempts fail
            if fail == "fetch" or attempts[-1] <= fails:
                raise RuntimeError("the smoke test's injected failure")
            pin = QWEN_REV
            if a[0] in FAMILY_FIXTURES:            # Amendment 4: the revision the fixture's config was read at
                pin = json.loads((TOPOLOGY / "SOURCES.json").read_text())[FAMILY_FIXTURES[a[0]]]["revision"]
            assert k.get("revision") == pin and k.get("allow_patterns"), "the fetch is pinned and filtered"
            snap = Path(os.environ["RFM_SMOKE_SNAP"]) / a[0].replace("/", "--") / "snapshots" / k["revision"]
            snap.mkdir(parents=True)
            if a[0] in FAMILY_FIXTURES:
                shutil.copy(TOPOLOGY / FAMILY_FIXTURES[a[0]] / "config.json", snap / "config.json")
            return str(snap)

        mp.setattr(sys.modules["huggingface_hub"], "snapshot_download", snapshot_download)
        mp.setattr(time, "sleep", lambda seconds: note(sleep=seconds))
        exec(compile(argv[1], "<rfm_run.sh fetch>", "exec"), {"__name__": "__main__"})
        return 0
    if Path(argv[0]).name == "tp4_alpaca.py":
        assert argv[1:2] == ["--out"] and len(argv) == 3, argv
        assert Path(argv[0]).is_file(), "the driver stages tp4_alpaca.py beside the runner"
        if fail == "dataset":
            print("SOURCE MISMATCH: the smoke test's injected failure")
            return 13
        body = _stand_in_ds() + (b" " if fail == "dataset-sha" else b"")
        Path(argv[2]).write_bytes(body)
        print(f"DS alpaca (stand-in) sha256={hashlib.sha256(body).hexdigest()} -> {argv[2]}")
        return 0
    if argv[0] == "rfm_family.py":            # Amendment 4's reader, before the install: pure Python, run as it is
        sys.argv = list(argv)
        try:
            runpy.run_path(argv[0], run_name="__main__")
        except SystemExit as exc:
            return exc.code if isinstance(exc.code, int) else 1
        return 0
    if argv[0] in ("rfm_measure.py", "rfm_reduce.py"):
        if argv[0] == "rfm_measure.py":
            install_fakes(mp)
        sys.argv = list(argv)
        try:
            runpy.run_path(argv[0], run_name="__main__")           # as `python rfm_measure.py ...` runs it
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
        return 0
    print(f"smoke: rfm_run.sh called python in a way this test has not seen: {argv!r}", file=sys.stderr)
    return 97


# --------------------------------------------------------------------------- #
# the sandbox: what tc1_drive.sh stages, where it stages it, started as it starts it
# --------------------------------------------------------------------------- #

def _template(template=None):
    return json.loads(Path(template or RFM / "rfm_manifest_template.json").read_text())


def _template_command(template=None):
    """The launch command of bench/rfm/rfm_manifest_template.json (or another template) as {NAME: value} plus the driver
    it runs."""
    words = shlex.split(_template(template)["command"])
    env = dict(w.split("=", 1) for w in words if re.match(r"^[A-Z0-9_]+=", w))
    return env, [w for w in words if not re.match(r"^[A-Z0-9_]+=", w)]


def _driver_stage():
    """The pieces tc1_drive.sh stages for every lane, before TC1_EXTRA_STAGE (its STAGE= line)."""
    line = re.search(r'^STAGE="(\$HERE/tc1_run\.sh [^"]+)"$', (REPO / "bench" / "tc1" / "tc1_drive.sh").read_text(), re.M)
    return [w.replace("$HERE", "bench/tc1").replace("$REPO/", "") for w in line.group(1).split()]


def _stage(root, template=None, **more_env):
    """<root>/tc1 as tc1_drive.sh leaves /root/tc1 before it starts the runner, and the shims on the sandbox's PATH."""
    env, driver = _template_command(template)
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"], driver
    w = root / "tc1"
    for d in (w / "logs", w / "data", root / "bin", root / "hub"):         # tc1_drive: mkdir -p $W/logs $W/data
        d.mkdir(parents=True)
    staged = env["TC1_EXTRA_STAGE"].split()
    assert f"bench/rfm/{env['TC1_RUNNER']}" in staged, "tc1_drive refuses a runner that is not a staged file"
    for rel in staged + ["bench/tp4/tp4_alpaca.py"]:
        shutil.copy(REPO / rel, w / Path(rel).name)                        # scp $STAGE root@box:$W/ is flat
    runner, reducer = w / env["TC1_RUNNER"], w / "rfm_reduce.py"
    text = runner.read_text()
    assert text.count("W=/root/tc1;") == 1, "the script works in tc1_drive's /root/tc1"
    assert " " not in str(root)
    for f in (runner, reducer):                # the stand-in dataset's hash where the registered one stands, once in each
        assert f.read_text().count(REGISTERED_DS) == 1, f.name
        f.write_text(f.read_text().replace(REGISTERED_DS, STAND_IN_DS_SHA))
    runner.write_text(runner.read_text().replace("/root/", f"{root}/"))  # the box's /root is the sandbox
    me = shlex.quote(str(Path(__file__).resolve()))
    shims = {"python": f'exec {shlex.quote(sys.executable)} {me} --box-python "$@"',
             "pip": "exit 0", "git": "exit 0", "lscpu": "echo 'Model name: a Mac'",
             "df": 'case "$*" in *--output=avail*) echo Avail; echo "${RFM_SMOKE_FREE_GB:-500}G";; '
                   '*) echo "sandbox 500G 100G 400G 20% /root";; esac',
             "nvidia-smi": "echo 'a CPU standing in for cuda:0, 0 MiB, 0, 0, 0'",
             "sha256sum": 'for x in /usr/bin/sha256sum /bin/sha256sum /sbin/sha256sum; do [ -x "$x" ] && exec "$x" "$@"; done; '
                          'exec shasum -a 256 "$@"'}
    for name, body in shims.items():
        (root / "bin" / name).write_text(f"#!/bin/sh\n{body}\n")
        (root / "bin" / name).chmod(0o755)
    box_env = {"PATH": f"{root / 'bin'}:/usr/bin:/bin", "HOME": str(root),
               "TC1_BOX": env["TC1_BOX"], "TC1_RUN_ID": "rfm-smoke", "TC1_RUN_NONCE": RUN_NONCE,
               "TC1_DEADLINE_EPOCH": "0", "TC1_INSTANCE_ID": "0",
               "E4B_SHA": E4B_SHA, "GNF4_SHA": "846b512b905468c08f5748943d08769b572affa2",   # tc1_drive's $PASS, and no more
               "RFM_SMOKE_LOG": str(root / "python_calls.jsonl"), "RFM_SMOKE_SNAP": str(root / "hub"), **more_env}
    return w, runner, box_env


def _large_files(root):
    return [str(p.relative_to(root)) for p in root.rglob("*") if p.suffix == ".pt" or p.name == "rfm-work"]


def _calls(root):
    log = root / "python_calls.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _measured(run):
    """The tags of the rfm_measure.py processes a rehearsal started, in order."""
    return [Path(c["argv"][c["argv"].index("--out") + 1]).stem for c in run.calls if c["argv"][0] == "rfm_measure.py"]


def _evidence(w):
    logs = "".join(f"\n--- logs/{p.name} (tail)\n" + "\n".join(p.read_text(errors="replace").splitlines()[-15:])
                   for p in sorted((w / "logs").glob("*.log")))
    summary = (w / "summary.txt").read_text() if (w / "summary.txt").exists() else "(no summary.txt)"
    outer = (w / "outer.log").read_text()[-3000:] if (w / "outer.log").exists() else ""
    return f"\n--- summary.txt\n{summary}\n--- outer.log (tail)\n{outer}{logs}"


def _exit_files(run, code):
    w = run.w
    assert run.rc == code, f"rfm_run.sh exited {run.rc}, not {code}{_evidence(w)}"
    assert (w / f"TC1_EXIT_CODE.{RUN_NONCE}").read_text().strip() == str(code)
    assert (w / f"TC1_SUCCESS.{RUN_NONCE}").exists() == (code == 0) and (w / f"TP_DONE.{RUN_NONCE}").exists()
    assert (w / "TC1_RUN_NONCE").read_text().strip() == RUN_NONCE
    return (w / "summary.txt").read_text()


def _rehearse(root, template=None, **more_env):
    w, runner, env = _stage(root, template, **more_env)
    with open(w / "outer.log", "w") as outer:                              # nohup env $PASS bash $RUNNER > outer.log
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=1500)
    return types.SimpleNamespace(root=root, w=w, rc=done.returncode, calls=_calls(root), env=env)


def _need_box_versions():
    transformers = pytest.importorskip("transformers")
    bnb = pytest.importorskip("bitsandbytes")
    got = {"transformers": transformers.__version__, "bitsandbytes": bnb.__version__}
    if got != BOX_PINS:
        pytest.skip(f"the box installs {BOX_PINS}; this environment has {got}, and the rehearsal reads their source")


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    """One rehearsal of the whole box side, shared by the tests that read what it left."""
    _need_box_versions()
    return _rehearse(tmp_path_factory.mktemp("rfm_box"))


def _module(name, where=RFM):
    spec = importlib.util.spec_from_file_location(name, where / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- #
# the script
# --------------------------------------------------------------------------- #

def test_the_box_script_is_valid_bash():
    done = subprocess.run([BASH, "-n", str(RFM / "rfm_run.sh")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_rehearsal_finishes_as_a_finished_box_does(box):
    w = box.w
    summary = _exit_files(box, 0)
    assert "rfm tripwire OK" in summary and "RFM done: 4 of 4 receipts" in summary, summary
    assert f"dataset alpaca sha256={STAND_IN_DS_SHA}" in summary
    for line in summary.splitlines():
        if re.match(r"^route_[RC]_[12] rc=", line) or line.startswith("reduce rc="):
            assert " rc=0 " in line + " ", line
    assert not _large_files(box.root), f"left for tc1_drive's final copy, or on the box: {_large_files(box.root)}"
    for log in sorted((w / "logs").glob("*.log")):
        assert "Traceback" not in log.read_text(errors="replace"), f"{log.name}{_evidence(w)}"
    assert sorted(p.name for p in (w / "receipts").glob("*.json")) == [f"route_{a}_{d}.json" for a in "CR" for d in (1, 2)]
    unseen = [c["argv"] for c in box.calls
              if c["argv"][0] not in ("-m", "-", "-c", "rfm_measure.py", "rfm_reduce.py")
              and Path(c["argv"][0]).name != "tp4_alpaca.py"]
    assert not unseen, unseen


def test_every_measure_call_parses_and_they_come_in_the_registered_order(box):
    """Each `proc ...` line of rfm_run.sh, as bash expanded it, through rfm_measure's own argument parser."""
    hm = _module("rfm_measure")
    calls = [c for c in box.calls if c["argv"][0] == "rfm_measure.py"]
    got = []
    for c in calls:
        args = hm._parser().parse_args(c["argv"][1:])                      # argparse exits on what it cannot read
        assert c["gemv"] == "0" and c["order"] == "<unset>", "the registration's environment, in every process"
        assert Path(c["cwd"]).resolve() == box.w.resolve()
        assert Path(args.snap).name == QWEN_REV and args.ds == "data/ds_alpaca.json"
        assert args.r1 == "receipts/route_R_1.json" and args.out == f"receipts/route_{args.arm}_{args.draw}.json"
        work = Path(args.work).resolve()
        assert box.w.resolve() not in work.parents and work != box.w.resolve(), "R1's files sit inside the driver's copy"
        got.append((args.arm, args.draw))
    assert got == [("R", 1), ("C", 1), ("R", 2), ("C", 2)]
    pip = next(c["argv"] for c in box.calls if c["argv"][:3] == ["-m", "pip", "install"])
    assert f"git+https://github.com/pjordanandrsn/experts4bit-qlora.git@{E4B_SHA}" in pip
    assert "transformers==5.18.0" in pip and "bitsandbytes==0.50.2" in pip
    assert not any("grouped-nf4-gemm" in a for a in pip), "nothing RFM measures uses the kernel package"
    ds = next(c for c in box.calls if Path(c["argv"][0]).name == "tp4_alpaca.py")
    assert Path(ds["cwd"]).resolve() == (box.w / "data").resolve() and ds["argv"][1:] == ["--out", str(box.w / "data" / "ds_alpaca.json")]


# --------------------------------------------------------------------------- #
# the receipts and the reducer
# --------------------------------------------------------------------------- #

def _receipt(box, arm, draw):
    path = box.w / "receipts" / f"route_{arm}_{draw}.json"
    assert path.exists(), f"no {path.name}{_evidence(box.w)}"
    return json.loads(path.read_text())


def _staged_reducer(box):
    """The reducer as the box ran it: the staged copy, whose registered dataset hash is the stand-in's."""
    hr = _module("rfm_reduce", box.w)
    assert hr.DS_SHA256 == STAND_IN_DS_SHA and _module("rfm_reduce").DS_SHA256 == REGISTERED_DS
    return hr


def test_every_receipt_binds_and_says_what_ran(box):
    hr = _staged_reducer(box)
    r1 = _receipt(box, "R", 1)
    for arm in "RC":
        for draw in (1, 2):
            rec = _receipt(box, arm, draw)
            assert hr.binding(rec, r1) == [], (arm, draw, hr.binding(rec, r1))
            assert rec["arm_binding"]["compute_dtypes"] == [hr.ARM_DTYPE[arm]] * LAYERS
            assert rec["arm_binding"]["switched"] == (LAYERS if arm == "C" else 0)
            key = f"{hr.ARM_DTYPE[arm]}|{hr.ARM_DTYPE[arm]}"
            assert all(set(d) == {key} for p in hr.PASSES for d in rec["project_calls"][p]), "every expert ran in the arm's dtype"
            assert rec["env"]["E4B_INFER_GEMV"] == "0" and rec["env"]["allow_tf32"] is False
            assert rec["env"]["float32_matmul_precision"] == "highest" and rec["reference_order_calls"] == 0
            assert rec["env"]["allow_tf32_at_receipt"] is False and rec["env"]["float32_matmul_precision_at_receipt"] == "highest"
            assert rec["fixture"]["ds_sha256"] == STAND_IN_DS_SHA and rec["fixture"]["token_ids_sha256"] == r1["fixture"]["token_ids_sha256"]
            assert rec["model"]["router_weight_dtype"] == "torch.bfloat16" and rec["model"]["snapshot"] == QWEN_REV
            assert rec["versions"]["e4b_sha"] == E4B_SHA and rec["versions"] == r1["versions"]
            assert ("margins" in rec) == ((arm, draw) == ("R", 1))
            assert rec["injected"] == hr.INJECTED and rec["r1_files"] == r1["r1_files"]


def test_the_reducer_reads_the_receipts_and_what_holds_on_any_model_holds(box):
    hr = _staged_reducer(box)
    procs = hr.load_run(box.w)
    assert sorted(procs) == [("C", 1), ("C", 2), ("R", 1), ("R", 2)]
    doc = hr.reduce_run(procs)
    assert json.loads((box.w / "rfm_verdict.json").read_text()) == json.loads(json.dumps(doc)), "the box's reducer call"
    assert doc["run_void"] == [], doc["run_void"]
    # P3: a CPU repeats itself, and arm C repeats itself; P4 is reported. P1 and P2 are this tiny model's, and read.
    assert doc["verdicts"]["P3"] == "HELD" and doc["verdicts"]["P4"] == "REPORTED"
    assert doc["numbers"]["C_layers_differing"] == {} and doc["numbers"]["P3_layers_differing"] == {}
    assert doc["verdicts"]["P1"] in ("HELD", "FALSIFIED") and doc["verdicts"]["P2"] in ("HELD", "FALSIFIED"), doc["numbers"]
    t = doc["tables"]
    assert t["acc"][0] == 0 and t["local"][0] == 0, "layer 0 reads the embeddings in every arm"
    assert t["local"][1] == t["acc"][1], "layer 1's local decision is its end-to-end one"
    assert sum(t["acc"]) > 0 and sum(t["local"][1:]) > 0, "arm C's fp32 experts moved some routing on this model"
    assert sum(sum(row) for row in t["local_by_decile"]) == sum(t["local"])
    assert doc["numbers"]["P2"]["local_flips_1_47"] == sum(t["local"][1:])
    print("\nrfm smoke (tiny model):", json.dumps({"verdicts": doc["verdicts"], "P1": doc["numbers"]["P1"],
                                                    "P2": doc["numbers"]["P2"]}))


def test_the_local_passes_inject_r1_s_input_and_nothing_else(box):
    """In arm C, an injected layer routes as R1 does; a local layer does not have to; layer 1's local pass is its full pass."""
    hr = _module("rfm_reduce")
    r1, c1 = _receipt(box, "R", 1), _receipt(box, "C", 1)
    for p in ("local0", "local1"):
        for la in hr.INJECTED[p]:
            assert c1["passes"][p][la]["logits_sha256"] == r1["passes"]["full"][la]["logits_sha256"], (p, la)
    differing = [la for la in range(1, LAYERS)
                 if c1["passes"][hr.local_pass(la)][la]["logits_sha256"] != r1["passes"]["full"][la]["logits_sha256"]]
    assert differing == list(range(1, LAYERS)), "every local router read logits arm C moved"
    assert c1["passes"]["local0"][1] == c1["passes"]["full"][1]
    assert all(r["delta"]["changed_share"] > 0 for r in c1["passes"]["full"][1:])


def test_a_failed_c2_does_not_stop_the_box_and_voids_only_what_it_measured(box, tmp_path):
    assert box.rc == 0, "needs the finished rehearsal's receipts"
    bad = _rehearse(tmp_path, RFM_SMOKE_REPLAY=str(box.w), RFM_SMOKE_FAIL="route_C_2")
    summary = _exit_files(bad, 11)
    assert "route_C_2 rc=1 " in summary and "RFM done: 3 of 4 receipts" in summary, summary
    assert _measured(bad) == ["route_R_1", "route_C_1", "route_R_2", "route_C_2"]
    doc = json.loads((bad.w / "rfm_verdict.json").read_text())
    assert doc["verdicts"] == {"P1": "VOID", "P2": "VOID", "P3": "HELD", "P4": "REPORTED"}
    assert "C2: the receipt is missing" in doc["run_void"]
    assert not _large_files(bad.root)


def test_a_failed_r1_stops_the_box(tmp_path):
    _need_box_versions()
    bad = _rehearse(tmp_path, RFM_SMOKE_REPLAY=str(tmp_path / "nothing-is-replayed"), RFM_SMOKE_FAIL="route_R_1")
    summary = _exit_files(bad, 32)
    assert "route_R_1 rc=1 " in summary and "R1 FAILED: stopping" in summary, summary
    assert _measured(bad) == ["route_R_1"] and not (bad.w / "rfm_verdict.json").exists()
    assert not any(c["argv"][0] == "rfm_reduce.py" for c in bad.calls) and not _large_files(bad.root)


@pytest.mark.parametrize("fail", ["dataset", "dataset-sha"])
def test_a_dataset_that_fails_or_is_not_the_registered_text_is_30(tmp_path, fail):
    """30: not a host code, and not TC1's registered 29."""
    _need_box_versions()
    bad = _rehearse(tmp_path, RFM_SMOKE_FAIL=fail)
    summary = _exit_files(bad, 30)
    assert ("DATASET FAIL" if fail == "dataset" else "DATASET MISMATCH") in summary, summary
    assert _measured(bad) == [] and not _large_files(bad.root)


def test_a_failed_fetch_is_10_and_leaves_nothing_behind(tmp_path):
    _need_box_versions()
    bad = _rehearse(tmp_path, RFM_SMOKE_FAIL="fetch")
    summary = _exit_files(bad, 10)
    assert "qwen3: FETCH FAILED" in summary and _measured(bad) == [] and not _large_files(bad.root), summary


def test_an_e4b_commit_other_than_the_launch_commit_is_refused_by_the_tripwire(tmp_path):
    _need_box_versions()
    bad = _rehearse(tmp_path, RFM_SMOKE_INSTALLED_E4B="f" * 40)
    summary = _exit_files(bad, 9)
    assert "TRIPWIRE FAIL" in summary and _measured(bad) == [], summary
    assert "installed " + "f" * 40 in (bad.w / "logs" / "tripwire.log").read_text()
    assert not any("snapshot_download" in " ".join(c["argv"]) for c in bad.calls), "refused before the model is fetched"


def test_a_box_under_the_disk_floor_is_refused_before_anything_is_installed(tmp_path):
    floor = int(re.search(r"^MIN_DISK_GB=(\d+)$", (RFM / "rfm_run.sh").read_text(), re.M).group(1))
    assert _template()["lane_record"]["min_disk_gb"] == floor
    bad = _rehearse(tmp_path, RFM_SMOKE_FREE_GB=str(floor - 1))
    summary = _exit_files(bad, 13)
    assert f"BOX REFUSED: {floor - 1} GB free" in summary and bad.calls == [], summary
    assert not _large_files(bad.root)


def test_the_box_codes_are_the_registered_ones_and_borrow_no_host_code():
    """13 only for the disk floor; 9 for refusals (TC1's tripwire code); 10, 11, 30, 32 pass to the launcher as 26."""
    script = (RFM / "rfm_run.sh").read_text()
    codes = sorted({int(c) for c in re.findall(r"finish (\d+)", script)})
    assert codes == [0, 9, 10, 11, 13, 30, 32], codes
    assert script.count("finish 13") == 1 and "BOX REFUSED" in script.split("finish 13")[0].splitlines()[-1]
    tc1_codes = re.search(r'drive_finish "\$RUN_DIR/tc1" "\$NONCE" TC1 "([0-9 ]+)"',
                          (REPO / "bench" / "tc1" / "tc1_drive.sh").read_text()).group(1).split()
    assert not {"10", "11", "30", "32"} & set(tc1_codes) and "9" in tc1_codes
    assert not {"14", "17", "18"} & {str(c) for c in codes}


# --------------------------------------------------------------------------- #
# refusals, in this process
# --------------------------------------------------------------------------- #

@pytest.fixture
def here(monkeypatch, tmp_path):
    _need_box_versions()
    install_fakes(monkeypatch)
    monkeypatch.chdir(tmp_path)
    for d in ("snap", "work", "receipts"):
        (tmp_path / d).mkdir()
    (tmp_path / "ds.json").write_bytes(_stand_in_ds())
    hm = _module("rfm_measure")

    def run(env, *argv):
        for k in ("E4B_INFER_GEMV", "E4B_REFERENCE_EXPERT_ORDER"):
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        monkeypatch.setattr(sys, "argv", ["rfm_measure.py", "route", *argv, "--snap", "snap", "--ds", "ds.json",
                                          "--work", "work", "--r1", "receipts/route_R_1.json", "--out", "out.json"])
        hm.main()

    return run


@pytest.mark.parametrize("env,match", [({}, "E4B_INFER_GEMV=0"), ({"E4B_INFER_GEMV": "1"}, "E4B_INFER_GEMV=0"),
                                       ({"E4B_INFER_GEMV": "0", "E4B_REFERENCE_EXPERT_ORDER": "descending"},
                                        "E4B_REFERENCE_EXPERT_ORDER unset")])
def test_an_environment_that_is_not_the_registration_s_refuses_before_the_model_loads(here, env, match):
    with pytest.raises(SystemExit, match=match):
        here(env, "--arm", "C", "--draw", "1")
    assert not Path("out.json").exists()


def test_a_process_refuses_r1_files_that_are_not_the_ones_r1_recorded(here):
    Path("receipts/route_R_1.json").write_text(json.dumps({"r1_files": {"inputs_R1.pt": "0" * 64, "logits_R1.pt": "0" * 64}}))
    torch.save(torch.zeros(1), "work/inputs_R1.pt")
    torch.save(torch.zeros(1), "work/logits_R1.pt")
    with pytest.raises(SystemExit, match="R1's work files hash to"):
        here({"E4B_INFER_GEMV": "0"}, "--arm", "C", "--draw", "1")
    assert not Path("out.json").exists()


def test_the_parser_refuses_what_the_script_must_not_pass():
    parser = _module("rfm_measure")._parser()
    need = ["--snap", "s", "--ds", "d", "--work", "w", "--r1", "r", "--out", "o"]
    assert parser.parse_args(["route", "--arm", "C", "--draw", "2", *need]).draw == 2
    for argv in (["route", *need], ["route", "--arm", "T", "--draw", "1", *need], ["route", "--arm", "R", "--draw", "3", *need],
                 ["capture", "--arm", "R", "--draw", "1", *need], ["route", "--arm", "R", "--draw", "1"]):
        with pytest.raises(SystemExit):
            parser.parse_args(argv)


def test_the_fixture_is_the_first_2048_ids_of_the_rendered_rows_with_eos_after_each(tmp_path):
    hm = _module("rfm_measure")
    tok = _Tokenizer("x")
    (tmp_path / "ds.json").write_bytes(_stand_in_ds())
    ids, rec = hm.build_fixture(tok, tmp_path / "ds.json")
    want, rows = [], 0
    for r in json.loads(_stand_in_ds())["train"]:
        want += tok(hm.ALPACA_PROMPT.format(r["instruction"], r["input"] or "", r["output"]), add_special_tokens=False).input_ids
        want.append(tok.eos_token_id)
        rows += 1
        if len(want) >= 2048:
            break
    assert ids == want[:2048] and len(ids) == 8 * 256 and rec["rows_used"] == rows
    assert rec["ds_sha256"] == STAND_IN_DS_SHA and rec["eos_token_id"] == 2 and (rec["batch"], rec["seq"]) == (8, 256)
    packed = b"".join(i.to_bytes(8, "little", signed=True) for i in ids)
    assert rec["token_ids_sha256"] == hashlib.sha256(packed).hexdigest()
    short = tmp_path / "short.json"
    short.write_text(json.dumps({"train": json.loads(_stand_in_ds())["train"][:3]}))
    with pytest.raises(SystemExit, match="fewer than 2048"):
        hm.build_fixture(tok, short)


# --------------------------------------------------------------------------- #
# the stand-ins and the hooks against the source they stand in for
# --------------------------------------------------------------------------- #

def test_the_loader_stand_in_builds_the_experts_as_the_resident_load_does():
    from rlg_registered import training_source
    loader = training_source("loader.py")
    assert "base = base_cls.from_float(" in loader[1877] and "compute_dtype=dtype, blocksize=layer_blocksize," in loader[1879]
    assert "experts = ExpertsLoRA(base, r=r, alpha=alpha, dtype=dtype).to(device)" in loader[1881]
    assert "setattr(model.get_submodule(parent), leaf, experts)" in "\n".join(loader[1880:1900])


def test_the_router_and_the_stack_are_called_as_the_hooks_assume():
    """The router hook reads (logits, scores, indices) and its first input; the layer pre-hook replaces the first positional
    argument; the arm is read on every call. The cited lines, in the box's transformers and its preserved training sources."""
    transformers = pytest.importorskip("transformers")
    if transformers.__version__ != BOX_PINS["transformers"]:
        pytest.skip(f"the box installs transformers {BOX_PINS['transformers']}; this is {transformers.__version__}")
    from transformers.models.qwen3_moe import modeling_qwen3_moe as q
    src = Path(q.__file__).read_text().splitlines()
    assert src[259].strip() == "router_logits = F.linear(hidden_states, self.weight)  # (seq_len, num_experts)"
    assert "softmax(router_logits, dtype=torch.float, dim=-1)" in src[260] and "torch.topk(router_probs" in src[261]
    assert src[266].strip() == "return router_logits, router_scores, router_indices"
    assert "self.gate(hidden_states_reshaped)" in src[278] and "self.experts(hidden_states_reshaped" in src[279]
    assert src[494].strip().startswith("for decoder_layer in self.layers") and src[495].strip() == "hidden_states = decoder_layer("
    assert src[496].strip() == "hidden_states,"
    from rlg_registered import training_source
    lora = training_source("lora.py")
    assert "compute_dtype = base.compute_dtype if base.compute_dtype is not None" in lora[678]
    assert "return self.base._project(packed, absmax, shape, expert_idx, x, compute_dtype)" in lora[668]
    assert 'os.environ.get("E4B_INFER_GEMV", "1") != "0"' in lora[104]


def test_the_tripwire_reads_the_lines_the_registration_cites():
    script = (RFM / "rfm_run.sh").read_text()
    prereg = (RFM / "RFM-PREREG.md").read_text()
    for line in ("router_logits = F.linear(hidden_states, self.weight)",
                 "compute_dtype = base.compute_dtype if base.compute_dtype is not None"):
        assert line in script, line
    assert "(260)" in prereg and "(679-680)" in prereg and "1878-1882" in prereg


def test_the_driver_stages_the_dataset_builder_the_script_runs():
    assert "bench/tp4/tp4_alpaca.py" in _driver_stage()
    assert '"$W/tp4_alpaca.py"' in (RFM / "rfm_run.sh").read_text()


def test_the_manifest_template_launches_the_kit_and_its_guards_hold_on_this_tree():
    """The launcher refuses a tree in which a guard's pattern is missing. The command carries no E4B_SHA: the driver derives
    it from the launch tree."""
    t = _template()
    env, driver = _template_command()
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"] and "E4B_SHA" not in env and env["TC1_BOX"] == "A"
    assert env["TC1_EXTRA_STAGE"].split() == ["bench/rfm/rfm_run.sh", "bench/rfm/rfm_measure.py", "bench/rfm/rfm_reduce.py"]
    assert t["work_id"] == "experts4bit-qlora#2199" and t["gpu"] == "RTX 5090" and t["lane_record"]["worst_usd"] == 3.6
    assert t["lane_record"]["worst_usd"] == pytest.approx(t["wallclock_h"] * t["usd_per_hour"]
                                                         + t["download_gb"] * t["max_download_usd_per_gb"])
    assert {g["path"] for g in t["guards"]} >= {"bench/rfm/rfm_run.sh", "bench/rfm/rfm_reduce.py", "bench/tc1/tc1_drive.sh"}
    for g in t["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(), f"{g['path']} no longer holds {g['pattern']!r}"



# --------------------------------------------------------------------------- #
# Amendment 4: the same kit on OLMoE, Mixtral and Qwen3.6, from a staged rfm_family.env
# --------------------------------------------------------------------------- #

FAMILIES = ("olmoe", "mixtral", "qwen36")
CARD_RATE = {"RTX 5090": 1.0, "L40S": 1.0, "H100 NVL": 3.5}       # Amendment 4's rates, USD/h
A4_BOXES = {"olmoe": ("rfm-olmoe-5090-1", "RTX 5090", 100, 3.6), "qwen36": ("rfm-qwen36-5090-1", "RTX 5090", 110, 3.6),
            "mixtral": ("rfm-mixtral-l40s-1", "L40S", 130, 4.0)}


def _family_module():
    return _module("rfm_family")


def _family_template(name):
    return RFM / f"family-{name}" / "rfm_manifest.json"


@pytest.fixture(scope="module", params=FAMILIES)
def family_box(request, tmp_path_factory):
    """One whole rehearsal per family, from its manifest template: the family's staged files, its tiny transformers model
    with the real layer, expert and top-k counts, and the same four processes and reducer."""
    _need_box_versions()
    run = _rehearse(tmp_path_factory.mktemp(f"rfm_{request.param}"), template=_family_template(request.param))
    run.family = request.param
    return run


def test_a_family_box_finishes_and_every_receipt_binds_to_the_table(family_box):
    fam = _family_module()
    name, row = family_box.family, fam.FAMILIES[family_box.family]
    w, n = family_box.w, row["layers"]
    summary = _exit_files(family_box, 0)
    assert f"family: {name} ({row['model']} @{row['revision']}, {n} layers), disk floor {row['min_disk_gb']} GB" in summary
    assert "rfm tripwire OK" in summary and f"rfm family {name} {row['router']} importable:" in summary, summary
    assert f"{name}: fetched" in summary and (w / "logs" / f"fetch_{name}.log").exists() and "RFM done: 4 of 4" in summary
    assert [_kind(c["argv"]) for c in family_box.calls] == ["family", "install", "tripwire", "brotli install",
                                                            "decoder check", "fetch", "dataset"] + ["measure"] * 4 + ["reduce"]
    lines = summary.splitlines()
    check = [i for i, ln in enumerate(lines) if ln.startswith(f"fetch decoder OK: brotli {BROTLI_NEW} httpx2 {HTTPX2_VERSION} ")]
    fetched = [i for i, ln in enumerate(lines) if re.fullmatch(rf"{name}: fetched .+ on attempt 1 of 3", ln)]
    assert len(check) == 1 and len(fetched) == 1 and check[0] < fetched[0], lines
    assert [e.get("attempt") for e in _fetch_events(family_box)] == [1], "one attempt, no pause"
    for log in sorted((w / "logs").glob("*.log")):
        assert "Traceback" not in log.read_text(errors="replace"), f"{log.name}{_evidence(w)}"
    assert not _large_files(family_box.root)
    fetch = next(c["argv"][1] for c in family_box.calls if c["argv"][0] == "-c" and "snapshot_download" in c["argv"][1])
    assert f"snapshot_download('{row['model']}', revision='{row['revision']}'" in fetch
    assert [c["argv"] for c in family_box.calls if c["argv"][0] == "rfm_family.py"] == [["rfm_family.py", "rfm_family.env"]]
    hm = _module("rfm_measure")
    tags = []
    for c in family_box.calls:
        if c["argv"][0] == "rfm_measure.py":
            args = hm._parser().parse_args(c["argv"][1:])
            assert Path(args.snap).name == row["revision"] and c["gemv"] == "0"
            tags.append((args.arm, args.draw))
    assert tags == [("R", 1), ("C", 1), ("R", 2), ("C", 2)]
    # the receipts: the family block, the family's counts, its split, its margins
    hr = _module("rfm_reduce", w)
    want = fam.expected_block(name)
    r1 = _receipt(family_box, "R", 1)
    for arm in "RC":
        for draw in (1, 2):
            rec = _receipt(family_box, arm, draw)
            assert rec["family"] == want and rec["model"]["id"] == row["model"], (arm, draw)
            assert (rec["model"]["n_layers"], rec["model"]["n_experts"], rec["model"]["top_k"]) == (n, row["experts"],
                                                                                                    row["top_k"])
            assert rec["arm_binding"] == {"compute_dtypes": [hr.ARM_DTYPE[arm]] * n, "switched": n if arm == "C" else 0}
            assert rec["injected"] == fam.injected(n) and len(rec["injected"]["local0"]) == n // 2
            assert all(len(bytes.fromhex(r["sets_hex"])) == 2048 * row["top_k"] for p in hr.PASSES for r in rec["passes"][p])
            assert rec["memory"] == {"max_allocated_bytes": 0, "max_reserved_bytes": 0}
            assert hr.binding(rec, r1, hr.shape(name, fam)) == [], (arm, draw)
    assert len(r1["margins"]) == n
    # the reducer, as the script ran it, read the staged family
    doc = json.loads((w / "rfm_verdict.json").read_text())
    assert doc["run_void"] == [] and doc["family"] == name, doc["run_void"]
    assert doc["verdicts"]["P3"] == "HELD" and doc["verdicts"]["P4"] == "REPORTED", doc["verdicts"]
    assert doc["verdicts"]["P1"] != "VOID" and doc["verdicts"]["P2"] != "VOID"
    assert set(doc["numbers"]["P1"]) >= {f"acc_flips_2_{n - 1}", f"local_flips_2_{n - 1}"}
    assert doc["numbers"]["P1"]["layers_bar"] == n - 6 and f"local_flips_1_{n - 1}" in doc["numbers"]["P2"]
    t = doc["tables"]
    assert len(t["acc"]) == n and t["acc"][0] == t["local"][0] == 0 and t["local"][1] == t["acc"][1]
    assert len(t["swapped"]["local"]) == row["top_k"] + 1 and sum(t["acc"]) > 0
    assert all(x.startswith(f"{row['model']}: ") for x in doc["licence"][:-1]) and row["model"] in doc["licence"][-1]
    assert json.loads(json.dumps(hr.reduce_run(hr.load_run(w), family_text=hr.staged_family_text(w)))) == doc
    # the same receipts read as the registration's Qwen3-30B-A3B run (the family file dropped) VOID everything
    assert set(hr.reduce_run(hr.load_run(w))["verdicts"].values()) == {"VOID"}
    print(f"\nrfm smoke ({name}, tiny):", json.dumps({"verdicts": doc["verdicts"], "P1": doc["numbers"]["P1"],
                                                     "P2": doc["numbers"]["P2"]}))


@pytest.mark.parametrize("name", FAMILIES)
def test_each_family_template_stages_its_own_files_and_declares_its_floor_and_cost(name):
    fam = _family_module()
    row = fam.FAMILIES[name]
    box, gpu, floor, worst = A4_BOXES[name]
    m = _template(_family_template(name))
    env, driver = _template_command(_family_template(name))
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"] and "E4B_SHA" not in env and env["TC1_BOX"] == "A"
    want = ["bench/rfm/rfm_run.sh", "bench/rfm/rfm_measure.py", "bench/rfm/rfm_reduce.py", "bench/rfm/rfm_family.py",
            f"bench/rfm/family-{name}/rfm_family.env"]
    assert env["TC1_EXTRA_STAGE"].split() == want and env["TC1_RUNNER"] == "rfm_run.sh"
    assert len({Path(f).name for f in want}) == len(want), "tc1_drive copies flat"
    assert fam.parse((REPO / want[-1]).read_text()) == name
    assert m["run_id"] == box and m["work_id"] == "experts4bit-qlora#2199" and box in m["preregistration"]
    assert m["gpu"] == gpu and m["usd_per_hour"] == CARD_RATE[gpu]
    assert m["lane_record"]["min_disk_gb"] == row["min_disk_gb"] == floor <= m["vast_disk_gb"] - 20
    assert m["lane_record"]["worst_usd"] == worst == round(m["usd_per_hour"] * m["wallclock_h"]
                                                           + m["download_gb"] * m["max_download_usd_per_gb"], 2)
    assert m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"]
    n = row["layers"]
    assert f"layers 2-{n - 1} and below them at >= {n - 6} of {n - 2} layers" in m["hypothesis"] and row["model"] in m["hypothesis"]
    for g in m["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(), f"{g['path']} no longer holds {g['pattern']!r}"
    base = _template()
    assert m["guards"][:len(base["guards"])] == base["guards"]
    assert {k: v for k, v in m.items() if k not in ("run_id", "preregistration", "hypothesis", "expected_result",
                                                    "failure_criteria", "gpu", "usd_per_hour", "est_usd", "download_gb",
                                                    "command", "guards", "lane_record")} == \
        {k: v for k, v in base.items() if k not in ("run_id", "preregistration", "hypothesis", "expected_result",
                                                    "failure_criteria", "gpu", "usd_per_hour", "est_usd", "download_gb",
                                                    "command", "guards", "lane_record")}


def test_every_family_download_covers_its_checkpoint():
    """Amendment 4's fetched sizes (the Hub's listing at each revision, under the fetch's patterns) fit each download_gb."""
    fetched = {"olmoe": 13.84, "qwen36": 71.93, "mixtral": 93.41}
    for name, gb in fetched.items():
        assert _template(_family_template(name))["download_gb"] >= gb
        assert f"{gb:,.2f} GB" in (RFM / "RFM-PREREG-AMENDMENT-4.md").read_text()


@pytest.mark.parametrize("text", ["RFM_FAMILY=gptoss\n", "RFM_FAMILY=qwen3\n", "RFM_FAMILY=olmoe\nRFM_FAMILY=mixtral\n",
                                  "RFM_FAMILY=olmoe; rm -rf /\n", "RFM_FAMILY=olmoe\r\n", "RFM_FAMILY=olmoe \n",
                                  "RFM_FAMILY=olmoe\nRFM_LAYERS=48\n", "MODEL=allenai/OLMoE-1B-7B-0924-Instruct\n", "",
                                  "HTG_FAMILY=olmoe\n"])
def test_a_family_file_the_table_refuses_stops_the_box_before_the_install(tmp_path, text):
    w, runner, env = _stage(tmp_path, _family_template("olmoe"))
    (w / "rfm_family.env").write_text(text, newline="")
    with open(w / "outer.log", "w") as outer:
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=300)
    bad = types.SimpleNamespace(root=tmp_path, w=w, rc=done.returncode, calls=_calls(tmp_path), env=env)
    summary = _exit_files(bad, 9)
    assert "FAMILY REFUSED: rfm_family: " in summary, summary
    assert [c["argv"] for c in bad.calls] == [["rfm_family.py", "rfm_family.env"]], "nothing installed or fetched"
    assert not _large_files(bad.root)


def test_a_family_file_that_is_not_utf8_stops_the_box_before_the_install(tmp_path):
    w, runner, env = _stage(tmp_path, _family_template("olmoe"))
    (w / "rfm_family.env").write_bytes(b"# caf\xe9\nRFM_FAMILY=olmoe\n")
    with open(w / "outer.log", "w") as outer:
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=300)
    bad = types.SimpleNamespace(root=tmp_path, w=w, rc=done.returncode, calls=_calls(tmp_path), env=env)
    assert "FAMILY REFUSED: rfm_family: " in _exit_files(bad, 9)


@pytest.mark.parametrize("name", ["mixtral", "qwen36"])
def test_a_family_box_under_its_own_disk_floor_is_refused_before_the_install(tmp_path, name):
    floor = _family_module().FAMILIES[name]["min_disk_gb"]
    assert floor > 100, "a floor above the registration's, so the registration's would have let this box through"
    bad = _rehearse(tmp_path, _family_template(name), RFM_SMOKE_FREE_GB=str(floor - 1))
    summary = _exit_files(bad, 13)
    assert f"BOX REFUSED: {floor - 1} GB free" in summary and f"< {floor} GB" in summary, summary
    assert [c["argv"][0] for c in bad.calls] == ["rfm_family.py"]


def test_a_family_box_fetch_failure_names_the_family(tmp_path):
    _need_box_versions()
    bad = _rehearse(tmp_path, _family_template("qwen36"), RFM_SMOKE_FAIL="fetch")
    summary = _exit_files(bad, 10)
    assert "family: qwen36 (" in summary and "qwen36: FETCH FAILED" in summary and _measured(bad) == [], summary
    assert (bad.w / "logs" / "fetch_qwen36.log").exists() and not (bad.w / "logs" / "fetch_qwen3.log").exists()


@pytest.mark.parametrize("name", FAMILIES)
def test_the_tripwire_refuses_a_family_router_that_is_not_the_tables(tmp_path, monkeypatch, name):
    """The family table's router lines, checked against the installed transformers: a line that is not in the forward
    fails the tripwire before the fetch."""
    _need_box_versions()
    w, runner, env = _stage(tmp_path, _family_template(name))
    fam = w / "rfm_family.py"
    text = fam.read_text()
    assert text.count('_TOPK = "router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)"') == 1
    fam.write_text(text.replace('torch.topk(router_probs, self.top_k, dim=-1)"', 'torch.topk(router_logits, self.top_k, dim=-1)"'))
    with open(w / "outer.log", "w") as outer:
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=300)
    bad = types.SimpleNamespace(root=tmp_path, w=w, rc=done.returncode, calls=_calls(tmp_path), env=env)
    summary = _exit_files(bad, 9)
    assert "TRIPWIRE FAIL" in summary and "the router is not the registration's" in (w / "logs" / "tripwire.log").read_text()
    assert not any(c["argv"][0] == "-c" for c in bad.calls), "nothing fetched"


@pytest.mark.parametrize("name", FAMILIES)
def test_each_family_router_is_the_lines_amendment_4_cites(name):
    """In the box's transformers: the class the table names, its forward holding the three cited lines and no bias or
    score correction, the logits it returns first, the indices last, and its MoE block handing them to the experts."""
    transformers = pytest.importorskip("transformers")
    if transformers.__version__ != BOX_PINS["transformers"]:
        pytest.skip(f"the box installs transformers {BOX_PINS['transformers']}; this is {transformers.__version__}")
    row = _family_module().FAMILIES[name]
    mod, cls = row["router"].split(":")
    module = importlib.import_module(mod)
    src = inspect.getsource(getattr(module, cls).forward)
    for line in row["router_lines"]:
        assert line in src, line
    assert "bias" not in src and "correction" not in src and "sigmoid" not in src
    assert src.rstrip().endswith("return router_logits, router_scores, router_indices")
    assert src.index(row["router_lines"][2]) > src.index(row["router_lines"][1]) > src.index(row["router_lines"][0])
    assert "self.gate(" in Path(module.__file__).read_text() and "self.experts(" in Path(module.__file__).read_text()


@pytest.mark.parametrize("text", ["RFM_FAMILY=gptoss\n", "RFM_FAMILY=olmoe\nRFM_FAMILY=mixtral\n", "RFM_FAMILY=olmoe\r\n"])
def test_rfm_measure_refuses_a_family_file_the_table_refuses_before_the_model_loads(here, monkeypatch, text):
    import experts4bit_qlora
    import transformers

    def reached(*a, **k):
        raise AssertionError("the model or its tokenizer was reached before the family file was read")
    monkeypatch.setattr(experts4bit_qlora, "load_moe_4bit_streaming", reached)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", reached)
    Path("rfm_family.env").write_bytes(text.encode())
    with pytest.raises(SystemExit, match="rfm_family.env: "):
        here({"E4B_INFER_GEMV": "0"}, "--arm", "R", "--draw", "1")
    assert not Path("out.json").exists() and not any(Path("work").iterdir())


def test_the_family_block_records_what_the_process_loaded_not_the_table(here, monkeypatch):
    """The snapshot's own revision (its directory name), the layers, experts and top-k of the model it built, the router's
    class, and the hidden width of the config the loader returns: a checkpoint that is not the table's reaches the
    receipt, and the reducer VOIDs it."""
    cfg = json.loads((TOPOLOGY / FAMILY_FIXTURES["allenai/OLMoE-1B-7B-0924-Instruct"] / "config.json").read_text())
    cfg.update(num_experts=32, num_experts_per_tok=4, hidden_size=1024)  # not the table's 64, 8 and 2,048
    Path("snap/config.json").write_text(json.dumps(cfg))
    Path("rfm_family.env").write_text("RFM_FAMILY=olmoe\n")
    monkeypatch.setitem(_STAND_IN, "router_subclass", True)
    here({"E4B_INFER_GEMV": "0"}, "--arm", "R", "--draw", "1")
    rec = json.loads(Path("out.json").read_text())
    assert rec["family"] == {"name": "olmoe", "model": "allenai/OLMoE-1B-7B-0924-Instruct", "revision": "snap",
                             "layers": 16, "experts": 32, "top_k": 4, "hidden": 1024,
                             "router": f"{__name__}:_StandInRouter"}
    assert (rec["model"]["n_experts"], rec["model"]["top_k"]) == (32, 4)
    assert rec["model"]["id"] == "allenai/OLMoE-1B-7B-0924-Instruct" and rec["model"]["n_layers"] == 16
    fam = _family_module()
    hr = _module("rfm_reduce")
    assert rec["family"] != fam.expected_block("olmoe")
    assert any(w.startswith("its family block is") for w in hr.binding(rec, rec, hr.shape("olmoe", fam)))


def test_without_a_family_file_the_receipt_is_the_registrations(box):
    """No family block, no memory block, the registration's model id: the kit the four boxes ran."""
    for arm in "RC":
        for draw in (1, 2):
            rec = _receipt(box, arm, draw)
            assert "family" not in rec and "memory" not in rec and rec["model"]["id"] == "Qwen/Qwen3-30B-A3B"
    assert "family" not in json.loads((box.w / "rfm_verdict.json").read_text())
    assert not (box.w / "family.vars").exists() and not (box.w / "logs" / "family.log").exists()
    summary = (box.w / "summary.txt").read_text()
    assert "family:" not in summary and "rfm family" not in summary and "qwen3: fetched" in summary


# --------------------------------------------------------------------------- #
# Amendment 4: the router a family's tripwire checks, and the margin at the family's k
# --------------------------------------------------------------------------- #

def test_the_tripwire_refuses_a_family_router_with_a_bias_in_its_choice(tmp_path):
    """A table row naming gpt-oss's router, whose cited lines are all in its forward but whose logits carry a bias:
    the tripwire's own bias check fails it before the fetch."""
    _need_box_versions()
    w, runner, env = _stage(tmp_path, _family_template("olmoe"))
    table = w / "rfm_family.py"
    text = table.read_text()
    row = ('        "router": "transformers.models.olmoe.modeling_olmoe:OlmoeTopKRouter",\n'
           '        "router_lines": (_LOGITS, _SOFTMAX, _TOPK),\n')
    assert text.count(row) == 1
    table.write_text(text.replace(row, (
        '        "router": "transformers.models.gpt_oss.modeling_gpt_oss:GptOssTopKRouter",\n'
        '        "router_lines": ("router_logits = F.linear(hidden_states, self.weight, self.bias)",\n'
        '                         "router_top_value, router_indices = torch.topk(router_logits, self.top_k, dim=-1)"),\n')))
    with open(w / "outer.log", "w") as outer:
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=300)
    bad = types.SimpleNamespace(root=tmp_path, w=w, rc=done.returncode, calls=_calls(tmp_path), env=env)
    summary = _exit_files(bad, 9)
    log = (w / "logs" / "tripwire.log").read_text()
    assert "TRIPWIRE FAIL" in summary and "GptOssTopKRouter: a bias or a score correction in the choice" in log, log
    assert not any(c["argv"][0] == "-c" for c in bad.calls), "nothing fetched"


@pytest.mark.parametrize("name", ["mixtral", "olmoe"])
def test_r1s_margins_are_the_kth_and_next_logits_and_bound_the_chosen_set(here, monkeypatch, name):
    """R1's l8_hex and l9_hex hold l(k) and l(k+1) at the family's own k (2 for Mixtral, 8 for OLMoE): the k-th and
    (k+1)-th largest bf16 logits of each decision, which are the smallest logit inside the router's chosen set and the
    largest outside it. Read against the logits the routers produced in R1's full pass."""
    row = _family_module().FAMILIES[name]
    model_id = row["model"]
    shutil.copy(TOPOLOGY / FAMILY_FIXTURES[model_id] / "config.json", "snap/config.json")
    Path("rfm_family.env").write_text(f"RFM_FAMILY={name}\n")
    seen = []
    monkeypatch.setitem(_STAND_IN, "logits", seen)
    here({"E4B_INFER_GEMV": "0"}, "--arm", "R", "--draw", "1")
    rec = json.loads(Path("out.json").read_text())
    n, k = row["layers"], row["top_k"]
    assert [la for la, _ in seen[:n]] == list(range(n)), "the full pass comes first, one router call a layer"
    hr = _module("rfm_reduce")
    for la, logits in seen[:n]:
        m = rec["margins"][la]
        l8, l9 = (torch.tensor(struct.unpack(f"<{2048}f", bytes.fromhex(m[f])))
                  for f in ("l8_hex", "l9_hex"))
        srt = logits.float().sort(dim=-1, descending=True).values
        assert torch.equal(l8, srt[:, k - 1]) and torch.equal(l9, srt[:, k]), la
        sets = torch.tensor(list(bytes.fromhex(rec["passes"]["full"][la]["sets_hex"]))).view(2048, k)
        inside = logits.float().gather(1, sets)
        outside = logits.float().scatter(1, sets, float("-inf"))
        assert torch.equal(inside.min(dim=1).values, l8) and torch.equal(outside.max(dim=1).values, l9), la
        assert len(hr.sets_of(rec["passes"]["full"][la]["sets_hex"], k)) == 2048


# --------------------------------------------------------------------------- #
# Amendment 4: a family box's download, and the registration's left as it was
# --------------------------------------------------------------------------- #

def test_a_family_fetch_that_fails_once_is_retried_in_the_same_process_and_the_box_goes_on(tmp_path):
    """The first attempt fails; the second, 30 s later in the same process under the same alarm, fetches, and the box
    goes on to the dataset (made to fail here, 30, so the rehearsal stops before the four processes)."""
    _need_box_versions()
    run = _rehearse(tmp_path, _family_template("mixtral"), RFM_SMOKE_FETCH_FAILS="1", RFM_SMOKE_FAIL="dataset")
    summary = _exit_files(run, 30)
    assert re.search(r"^mixtral: fetched .+ on attempt 2 of 3$", summary, re.M) and "DATASET FAIL" in summary, summary
    log = (run.w / "logs" / "fetch_mixtral.log").read_text()
    assert log.count("rfm fetch: attempt 1 of 3 failed: RuntimeError: the smoke test's injected failure\n") == 1
    assert "attempt 2 of 3 failed" not in log and "Traceback" not in log, log
    events = _fetch_events(run)
    assert [e.get("attempt", ("sleep", e.get("sleep"))) for e in events] == [1, ("sleep", 30), 2]
    assert len({e["pid"] for e in events}) == 1, "one process, so one 3,600 s alarm"
    assert [_kind(c["argv"]) for c in run.calls] == ["family", "install", "tripwire", "brotli install", "decoder check",
                                                     "fetch", "dataset"]
    assert _measured(run) == [] and not _large_files(run.root)


def test_a_family_fetch_that_fails_three_times_stops_the_box_with_10(tmp_path):
    _need_box_versions()
    bad = _rehearse(tmp_path, _family_template("mixtral"), RFM_SMOKE_FAIL="fetch")
    summary = _exit_files(bad, 10)
    assert "mixtral: FETCH FAILED" in summary and "mixtral: fetched" not in summary, summary
    events = _fetch_events(bad)
    assert [e.get("attempt", ("sleep", e.get("sleep"))) for e in events] == [1, ("sleep", 30), 2, ("sleep", 30), 3]
    assert len({e["pid"] for e in events}) == 1
    log = (bad.w / "logs" / "fetch_mixtral.log").read_text()
    assert [n for n in (1, 2, 3) if f"rfm fetch: attempt {n} of 3 failed: RuntimeError" in log] == [1, 2, 3]
    assert log.rstrip().endswith("RuntimeError: the smoke test's injected failure"), "the last attempt's error"
    assert _measured(bad) == [] and not _large_files(bad.root)


def test_the_images_old_brotli_stops_a_family_box_at_the_decoder_check_before_the_fetch(tmp_path):
    """A decoder that refuses ``output_buffer_limit`` (what the image's Brotli did on HTG's two Mixtral boxes) fails the
    check: the box ends 10 with FETCH DEPS FAILED, before anything is fetched or measured."""
    _need_box_versions()
    bad = _rehearse(tmp_path, _family_template("mixtral"), RFM_SMOKE_FAIL="brotli")
    summary = _exit_files(bad, 10)
    assert "mixtral: FETCH DEPS FAILED" in summary and "fetch decoder OK" not in summary, summary
    assert "TypeError: process() takes no keyword arguments" in (bad.w / "logs" / "fetch_deps.log").read_text()
    assert [_kind(c["argv"]) for c in bad.calls] == ["family", "install", "tripwire", "brotli install", "decoder check"]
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


def test_the_registrations_box_installs_no_decoder_and_fetches_once(box, tmp_path):
    """Without a family file the download is the registration's: no brotli install, no decoder check, one attempt, and
    the summary line of the four boxes; a failed fetch is not retried."""
    assert [_kind(c["argv"]) for c in box.calls] == ["install", "tripwire", "fetch", "dataset"] + ["measure"] * 4 + ["reduce"]
    assert [e.get("attempt") for e in _fetch_events(box)] == [1]
    summary = (box.w / "summary.txt").read_text()
    assert re.search(r"^qwen3: fetched .+$", summary, re.M) and "on attempt" not in summary and "fetch decoder" not in summary
    assert not (box.w / "logs" / "fetch_deps.log").exists()
    bad = _rehearse(tmp_path, RFM_SMOKE_FAIL="fetch")
    assert _exit_files(bad, 10) and [e.get("attempt") for e in _fetch_events(bad)] == [1]


DOWNLOAD_START = "# ---- a family box's model download (Amendment 4)"
DOWNLOAD_END = "# ---- end of the model download ----\n"
# sha256 of the registration's pip-freeze and fetch lines: bench/rfm/rfm_run.sh at 98f72b2b, lines 61-68, the script all
# four boxes ran
REGISTRATION_FETCH = "adc9f01f153403b155f4f57daabef44a37256b809d495fe56d383c4ae343c4c3"


def test_without_a_family_file_the_download_is_the_registrations_lines_verbatim():
    """The marked download has two branches: a family box's, and, after ``else``, the registration's lines unchanged."""
    text = (RFM / "rfm_run.sh").read_text()
    assert text.count(DOWNLOAD_START) == 1 and text.count(DOWNLOAD_END) == 1
    region = text.split(DOWNLOAD_START, 1)[1].split(DOWNLOAD_END, 1)[0]
    family, registration = region.split("\nelse\n", 1)
    assert family.splitlines()[-1] != "fi" and "if [ -f rfm_family.env ]; then" in family
    assert registration.endswith("\nfi\n")
    registration = registration[:-len("fi\n")]
    assert hashlib.sha256(registration.encode()).hexdigest() == REGISTRATION_FETCH
    assert "brotli" not in registration and "attempt" not in registration
    assert " ".join(f'"{a}"' if ">" in a else a for a in BROTLI_INSTALL) in family
    assert "for attempt in (1, 2, 3):" in family and "time.sleep(30)" in family and "alarm 3600" in family
    for word in ("rfm_measure", "rfm_reduce", "E4B_INFER_GEMV", "compute_dtype"):
        assert word not in region, word

# the receipt fields, in order, of the four boxes' receipts (rfm-5090-1's route_R_1.json and route_C_1.json)
REGISTRATION_KEYS = ["schema", "stage", "arm", "draw", "env", "reference_order_calls", "model", "arm_binding",
                     "project_calls", "injected", "fixture", "r1_files", "passes", "versions", "gpu", "timings"]
REGISTRATION_BLOCKS = {
    "env": ["E4B_INFER_GEMV", "E4B_REFERENCE_EXPERT_ORDER", "allow_tf32", "float32_matmul_precision",
            "allow_bf16_reduced_precision_reduction", "CUBLAS_WORKSPACE_CONFIG", "allow_tf32_at_receipt",
            "float32_matmul_precision_at_receipt"],
    "model": ["id", "snapshot", "n_layers", "n_experts", "top_k", "router_weight_dtype", "attn_implementation"],
    "versions": ["torch", "transformers", "bitsandbytes", "experts4bit-qlora", "grouped-nf4-gemm", "e4b_sha"],
    "fixture": ["ds_sha256", "rows_used", "eos_token_id", "batch", "seq", "token_ids_sha256", "tokenizer_class"],
}


def test_without_a_family_file_the_receipts_carry_the_four_boxes_fields_in_their_order(box):
    for arm in "RC":
        for draw in (1, 2):
            rec = _receipt(box, arm, draw)
            assert list(rec) == REGISTRATION_KEYS + (["margins"] if (arm, draw) == ("R", 1) else []), (arm, draw)
            for block, keys in REGISTRATION_BLOCKS.items():
                assert list(rec[block]) == keys, (arm, draw, block)
            assert list(rec["passes"]) == ["full", "local0", "local1"]

if __name__ == "__main__":
    if sys.argv[1:2] != ["--box-python"]:
        sys.exit("this file is a pytest module; `--box-python ...` is the sandbox's interpreter")
    sys.exit(_box_python(sys.argv[2:]))


def test_the_4096_token_fixture_box_rehearses_end_to_end(tmp_path):
    """RFM Amendment 5: the box from bench/rfm/fixture-4k/rfm_manifest.json stages Mixtral's family file and the fixture
    file; every process reads the first 4,096 ids and records their 2,048-id prefix's hash; the reducer binds to 16 x 256."""
    _need_box_versions()
    run = _rehearse(tmp_path / "rfm_fixture_4k", template=RFM / "fixture-4k" / "rfm_manifest.json")
    summary = _exit_files(run, 0)
    assert "fixture: 16 x 256 (Amendment 5)" in summary and "RFM done: 4 of 4" in summary, summary
    for f in sorted((run.w / "receipts").glob("route_*.json")):
        fx = json.loads(f.read_text())["fixture"]
        assert (fx["batch"], fx["seq"]) == (16, 256) and len(fx["token_ids_sha256_prefix_2048"]) == 64, f.name
    doc = json.loads((run.w / "rfm_verdict.json").read_text())
    assert doc["fixture"] == {"batch": 16, "seq": 256, "tokens": 4096} and doc["family"] == "mixtral", doc.get("run_void")
