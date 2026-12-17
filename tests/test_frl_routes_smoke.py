# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane FRL's part (a) box kit, rehearsed on a CPU before any paid run (bench/frl/frl_run_routes.sh, FRL-PREREG.md).

The rehearsal runs ``bench/frl/frl_run_routes.sh`` ITSELF in a sandbox: the files a box's manifest stages plus the
driver's own ``tp4_alpaca.py``, copied flat as ``tc1_drive.sh`` copies them, started with the environment
``tc1_drive.sh`` passes and nothing else. Its eight ``python frl_measure_routes.py route ...`` processes are real separate
processes: the entry point sets TF32 off, hands the copied ``rfm_measure.py`` (RFM Amendment 4's, changed only as
FRL-PREREG.md lists) the switch for its ``FRL_ROUTER``, and runs its real ``main()``: the parser, ``build_fixture`` at
the family's batch, ``_load`` with the switch after the load, the arm, the ``_project`` counters, the layer and router
hooks, the three passes and the receipt; then the real ``frl_reduce.py``. Under them run the SHIPPED
``ExpertsLoRA.forward`` and the vendored ``Experts4bit`` (bitsandbytes' NF4 dequantize, on the CPU) inside transformers'
own model classes (tiny, with each family's real layer, expert and top-k counts), and ``frl_router``'s switch rebinds
their routers under fp32.

Stood in for, as RFM's own rehearsal (tests/test_rfm_measure_smoke.py at 5ee72469) does it: ``load_moe_4bit_streaming``
(the resident NF4 load, ``loader.py`` 1878-1882), ``AutoTokenizer.from_pretrained``, ``tp4_alpaca.py``'s download (a
stand-in ``ds_alpaca.json``; the registered sha256 is replaced by the stand-in's in the staged runner and reducer, once
each), ``.to("cuda")`` and ``torch.cuda.*``, and on the box's side ``pip``, the fetch, ``nvidia-smi``, ``lscpu`` and GNU
``df``; ``brotli`` and ``httpx2`` for the download's decoder check. The ``kernels`` package is made unimportable in every
sandbox process, as on the box.

The rehearsals need bitsandbytes 0.50.2, the box's pin, as RFM's do (the NF4 experts are bitsandbytes'); elsewhere they
skip, and the static checks below still run.

This file is also the sandbox's ``python``: ``python test_frl_routes_smoke.py --box-python <arguments>``.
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
import time
import types
import zlib
from pathlib import Path

import pytest

if __name__ == "__main__":
    torch = None
else:
    torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
FRL = REPO / "bench" / "frl"
ROUTES = FRL / "routes"
MANIFESTS = FRL / "manifests"
if __name__ == "__main__":
    sys.path.insert(0, str(REPO))

LAYERS, EXPERTS, TOP_K = 48, 128, 8            # Qwen3-30B-A3B's counts
HIDDEN, INTER, HEADS, KV_HEADS, VOCAB = 64, 64, 2, 1, 512
SNAPSHOT_SEED = 20261216
BNB_PIN = "0.50.2"
E4B_SHA, RUN_NONCE = "e4b0" * 10, "5m0ke" * 8
REGISTERED_DS = "5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb"
QWEN_REV = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
BASH = shutil.which("bash") or "/bin/bash"
BOXES = {"frl-qwen3-5090-1": (None, "RTX 5090", 80, 3.6), "frl-qwen3-l40s-1": (None, "L40S", 80, 3.6),
         "frl-olmoe-5090-1": ("olmoe", "RTX 5090", 80, 3.6), "frl-qwen36-5090-1": ("qwen36", "RTX 5090", 80, 3.6),
         "frl-mixtral-l40s-1": ("mixtral", "L40S", 100, 4.0)}
FAMILY_BOX = {fam: name for name, (fam, *_rest) in BOXES.items() if fam}
ORDER = [(arm, draw, v) for v in "bf" for arm, draw in (("R", 1), ("C", 1), ("R", 2), ("C", 2))]


def _stand_in_ds() -> bytes:
    words = ("route", "expert", "token", "margin", "layer", "gate", "sum", "flip", "set", "score", "the", "a", "of")
    rows = []
    for i in range(900):
        pick = [words[(i * 7 + j * 3) % len(words)] for j in range(12 + i % 9)]
        rows.append({"instruction": f"Explain item {i}: " + " ".join(pick[:6]),
                     "input": "" if i % 3 else " ".join(pick[3:9]), "output": " ".join(pick) + f" ({i})"})
    ds = {"source": {"repo_id": "a stand-in"}, "seed": 3407, "n_train": len(rows), "n_eval": 0, "train": rows, "eval": []}
    return json.dumps(ds, sort_keys=True, separators=(",", ":")).encode()


STAND_IN_DS_SHA = hashlib.sha256(_stand_in_ds()).hexdigest()


class _Tokenizer:
    eos_token_id = 2

    def __init__(self, path):
        self.name_or_path = str(path)

    def __call__(self, text, add_special_tokens=True):
        assert add_special_tokens is False, "the fixture tokenizes with no special tokens added"
        ids = [3 + int(hashlib.sha256(w.encode()).hexdigest()[:6], 16) % (VOCAB - 3) for w in text.split()]
        return types.SimpleNamespace(input_ids=ids)


_REAL = {}
FAMILY_FIXTURES = {"allenai/OLMoE-1B-7B-0924-Instruct": "olmoe-1b-7b-0924-instruct",
                   "mistralai/Mixtral-8x7B-Instruct-v0.1": "mixtral-8x7b-instruct-v0.1",
                   "Qwen/Qwen3.6-35B-A3B": "qwen3.6-35b-a3b"}
TOPOLOGY = REPO / "tests" / "fixtures" / "topology_controls"


def _tiny_family_model(snapshot, dtype):
    from transformers import AutoConfig, AutoModelForCausalLM
    full = AutoConfig.from_pretrained(str(snapshot))
    fresh = AutoConfig.from_pretrained(str(snapshot))
    cfg = getattr(fresh, "text_config", None) or fresh
    small = {"vocab_size": VOCAB, "hidden_size": HIDDEN, "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS,
             "intermediate_size": INTER, "moe_intermediate_size": INTER, "shared_expert_intermediate_size": INTER,
             "max_position_embeddings": 512, "linear_key_head_dim": 8, "linear_value_head_dim": 8,
             "linear_num_key_heads": 2, "linear_num_value_heads": 2}
    for key, value in small.items():
        if getattr(cfg, key, None) is not None:
            setattr(cfg, key, value)
    return cfg, AutoModelForCausalLM.from_config(cfg).to(dtype), full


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
    rng = torch.get_rng_state()
    torch.manual_seed(SNAPSHOT_SEED)
    if (Path(a["model_id"]) / "config.json").is_file():
        _cfg, model, returned = _tiny_family_model(Path(a["model_id"]), a["dtype"])
    else:
        cfg = Qwen3MoeConfig(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=INTER, moe_intermediate_size=INTER,
                             num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=KV_HEADS,
                             max_position_embeddings=512, num_experts=EXPERTS, num_experts_per_tok=TOP_K,
                             decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True)
        model = Qwen3MoeForCausalLM(cfg).to(a["dtype"])
        returned = cfg
    torch.set_rng_state(rng)
    for layer in model.model.layers:
        dense = layer.mlp.experts
        base = Experts4bit.from_float(dense.gate_up_proj.detach(), dense.down_proj.detach(), has_gate=True,
                                      activation=torch.nn.functional.silu, quant_type=a["quant_type"],
                                      compute_dtype=a["dtype"], blocksize=a["blocksize"])
        layer.mlp.experts = ExpertsLoRA(base, r=a["r"], alpha=a["alpha"], dtype=a["dtype"])
    for name, p in model.named_parameters():
        if "lora" not in name:
            p.requires_grad_(False)
    return model, returned


def _cpu_for_cuda(x):
    return "cpu" if isinstance(x, str) and x.startswith("cuda") else x


def install_fakes(mp, *, tripwire=False):
    import experts4bit_qlora
    import transformers
    if not _REAL:
        _REAL.update(load_moe_4bit_streaming=_real("experts4bit_qlora.loader", "load_moe_4bit_streaming"),
                     version=importlib.metadata.version, distribution=importlib.metadata.distribution, to=torch.Tensor.to)
    mp.setitem(sys.modules, "kernels", None)               # the box installs no kernels package
    mp.setattr(experts4bit_qlora, "load_moe_4bit_streaming", _fake_load_moe_4bit_streaming, raising=False)
    mp.setattr(transformers.AutoTokenizer, "from_pretrained", lambda path, *a, **k: _Tokenizer(path))
    mp.setattr(torch.cuda, "synchronize", lambda *a: None)
    mp.setattr(torch.cuda, "get_device_name", lambda *a: os.environ.get("FRL_SMOKE_CARD", "a CPU standing in"))
    mp.setattr(torch.cuda, "max_memory_allocated", lambda *a: 0)
    mp.setattr(torch.cuda, "max_memory_reserved", lambda *a: 0)

    def to(self, *args, **kwargs):
        if "device" in kwargs:
            kwargs["device"] = _cpu_for_cuda(kwargs["device"])
        return _REAL["to"](self, *[_cpu_for_cuda(x) for x in args], **kwargs)

    mp.setattr(torch.Tensor, "to", to)
    if tripwire:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 0))
        installed = os.environ.get("FRL_SMOKE_INSTALLED_E4B", os.environ["E4B_SHA"])

        def distribution(name):
            if name != "experts4bit-qlora":
                return _REAL["distribution"](name)
            return types.SimpleNamespace(version="0+not.installed.here", read_text=lambda fn: json.dumps(
                {"vcs_info": {"commit_id": installed}}) if fn == "direct_url.json" else None)

        def version(name):
            if name == "experts4bit-qlora":
                return "0+not.installed.here"
            return {"transformers": "5.18.0", "bitsandbytes": BNB_PIN}.get(name) or _REAL["version"](name)

        mp.setattr(importlib.metadata, "distribution", distribution)
        mp.setattr(importlib.metadata, "version", version)
        if os.environ.get("FRL_SMOKE_FAIL") == "kernels":
            mp.setitem(sys.modules, "kernels", types.ModuleType("kernels"))


def _real(module_name, attr):
    return getattr(importlib.import_module(module_name), attr)


BROTLI_NEW, BROTLI_OLD, HTTPX2_VERSION = "1.2.1", "1.1.0", "2.18.1"
DECODE_CHUNK = 2 ** 20
BROTLI_INSTALL = ["-m", "pip", "install", "-q", "--no-input", "--prefer-binary", "brotli>=1.2.0"]


def _decoder_modules(old):
    brotli = types.ModuleType("brotli")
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


def _kind(argv):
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
    return {"frl_measure_routes.py": "measure", "frl_reduce.py": "reduce", "rfm_family.py": "family"}.get(argv[0],
                                                                                                      repr(argv))


def _box_python(argv):
    """One ``python ...`` call of frl_run_routes.sh. Every call is logged; a call this file has not seen exits 97."""
    with open(os.environ["FRL_SMOKE_LOG"], "a") as f:
        f.write(json.dumps({"argv": argv, "cwd": os.getcwd(), "router": os.environ.get("FRL_ROUTER"),
                            "gemv": os.environ.get("E4B_INFER_GEMV"),
                            "order": os.environ.get("E4B_REFERENCE_EXPERT_ORDER", "<unset>")}) + "\n")
    mp = pytest.MonkeyPatch()
    if argv[:3] == ["-m", "pip", "install"]:
        return 0
    fail = os.environ.get("FRL_SMOKE_FAIL")
    if argv[0] == "frl_measure_routes.py" and os.environ.get("FRL_SMOKE_REPLAY"):
        out = argv[argv.index("--out") + 1]
        if Path(out).stem == fail:
            print("RuntimeError: the smoke test's injected failure", file=sys.stderr)
            return 1
        shutil.copy(Path(os.environ["FRL_SMOKE_REPLAY"]) / out, out)
        print("RFM_RECEIPT replayed " + out)
        return 0
    if argv == ["-"] or argv[0] == "frl_measure_routes.py":
        globals()["torch"] = importlib.import_module("torch")
    if argv == ["-"]:
        install_fakes(mp, tripwire=True)
        sys.path.insert(0, os.getcwd())                    # `python -` reads the working directory first
        exec(compile(sys.stdin.read(), "<frl_run_routes.sh tripwire>", "exec"), {"__name__": "__main__"})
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
        exec(compile(argv[1], "<frl_run_routes.sh decoder check>", "exec"), {"__name__": "__main__"})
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
            pin = QWEN_REV
            if a[0] in FAMILY_FIXTURES:
                pin = json.loads((TOPOLOGY / "SOURCES.json").read_text())[FAMILY_FIXTURES[a[0]]]["revision"]
            assert k.get("revision") == pin and k.get("allow_patterns"), "the fetch is pinned and filtered"
            snap = Path(os.environ["FRL_SMOKE_SNAP"]) / a[0].replace("/", "--") / "snapshots" / k["revision"]
            snap.mkdir(parents=True)
            if a[0] in FAMILY_FIXTURES:
                shutil.copy(TOPOLOGY / FAMILY_FIXTURES[a[0]] / "config.json", snap / "config.json")
            return str(snap)

        mp.setattr(sys.modules["huggingface_hub"], "snapshot_download", snapshot_download)
        mp.setattr(time, "sleep", lambda seconds: note(sleep=seconds))
        exec(compile(argv[1], "<frl_run_routes.sh fetch>", "exec"), {"__name__": "__main__"})
        return 0
    if Path(argv[0]).name == "tp4_alpaca.py":
        assert argv[1:2] == ["--out"] and len(argv) == 3, argv
        if fail == "dataset":
            print("SOURCE MISMATCH: the smoke test's injected failure")
            return 13
        body = _stand_in_ds() + (b" " if fail == "dataset-sha" else b"")
        Path(argv[2]).write_bytes(body)
        return 0
    if argv[0] == "rfm_family.py":
        sys.argv = list(argv)
        try:
            runpy.run_path(argv[0], run_name="__main__")
        except SystemExit as exc:
            return exc.code if isinstance(exc.code, int) else 1
        return 0
    if argv[0] in ("frl_measure_routes.py", "frl_reduce.py"):
        if argv[0] == "frl_measure_routes.py":
            install_fakes(mp)
        sys.argv = list(argv)
        try:
            runpy.run_path(argv[0], run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
        return 0
    print(f"smoke: frl_run_routes.sh called python in a way this test has not seen: {argv!r}", file=sys.stderr)
    return 97


# --------------------------------------------------------------------------- #
# the sandbox
# --------------------------------------------------------------------------- #

def _manifest(box):
    return json.loads((MANIFESTS / f"{box}.json").read_text())


def _command(box):
    words = shlex.split(_manifest(box)["command"])
    env = dict(w.split("=", 1) for w in words if re.match(r"^[A-Z0-9_]+=", w))
    return env, [w for w in words if not re.match(r"^[A-Z0-9_]+=", w)]


def _driver_stage():
    line = re.search(r'^STAGE="(\$HERE/tc1_run\.sh [^"]+)"$', (REPO / "bench" / "tc1" / "tc1_drive.sh").read_text(), re.M)
    return [w.replace("$HERE", "bench/tc1").replace("$REPO/", "") for w in line.group(1).split()]


def _stage(root, box="frl-qwen3-5090-1", **more_env):
    env, driver = _command(box)
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"], driver
    w = root / "tc1"
    for d in (w / "logs", w / "data", root / "bin", root / "hub"):
        d.mkdir(parents=True)
    staged = env["TC1_EXTRA_STAGE"].split()
    assert f"bench/frl/{env['TC1_RUNNER']}" in staged
    for rel in staged + ["bench/tp4/tp4_alpaca.py"]:
        shutil.copy(REPO / rel, w / Path(rel).name)
    runner, reducer = w / env["TC1_RUNNER"], w / "frl_reduce.py"
    assert runner.read_text().count("W=/root/tc1;") == 1 and " " not in str(root)
    for f in (runner, reducer):
        assert f.read_text().count(REGISTERED_DS) == 1, f.name
        f.write_text(f.read_text().replace(REGISTERED_DS, STAND_IN_DS_SHA))
    runner.write_text(runner.read_text().replace("/root/", f"{root}/"))
    me = shlex.quote(str(Path(__file__).resolve()))
    shims = {"python": f'exec {shlex.quote(sys.executable)} {me} --box-python "$@"',
             "pip": "exit 0", "git": "exit 0", "lscpu": "echo 'Model name: a CPU'",
             "df": 'case "$*" in *--output=avail*) echo Avail; echo "${FRL_SMOKE_FREE_GB:-500}G";; '
                   '*) echo "sandbox 500G 100G 400G 20% /root";; esac',
             "nvidia-smi": "echo 'a CPU standing in for cuda:0, 0 MiB, 0, 0, 0'",
             "sha256sum": 'for x in /usr/bin/sha256sum /bin/sha256sum; do [ -x "$x" ] && exec "$x" "$@"; done; '
                          'exec shasum -a 256 "$@"'}
    for name, body in shims.items():
        (root / "bin" / name).write_text(f"#!/bin/sh\n{body}\n")
        (root / "bin" / name).chmod(0o755)
    box_env = {"PATH": f"{root / 'bin'}:/usr/bin:/bin", "HOME": str(root), "TC1_BOX": env["TC1_BOX"],
               "TC1_RUN_ID": "frl-smoke", "TC1_RUN_NONCE": RUN_NONCE, "TC1_DEADLINE_EPOCH": "0", "TC1_INSTANCE_ID": "0",
               "E4B_SHA": E4B_SHA, "GNF4_SHA": "846b512b905468c08f5748943d08769b572affa2",
               "FRL_SMOKE_LOG": str(root / "python_calls.jsonl"), "FRL_SMOKE_SNAP": str(root / "hub"),
               **{k: os.environ[k] for k in ("OMP_NUM_THREADS",) if k in os.environ}, **more_env}   # a busy CPU's threads
    return w, runner, box_env


def _calls(root):
    log = root / "python_calls.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _run(root, w, runner, env):
    with open(w / "outer.log", "w") as outer:
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=2400)
    return types.SimpleNamespace(root=root, w=w, rc=done.returncode, calls=_calls(root), env=env)


def _rehearse(root, box="frl-qwen3-5090-1", **more_env):
    return _run(root, *_stage(root, box, **more_env))


def _measured(run):
    return [Path(c["argv"][c["argv"].index("--out") + 1]).stem for c in run.calls
            if c["argv"][0] == "frl_measure_routes.py"]


def _large_files(root):
    return [str(p.relative_to(root)) for p in root.rglob("*") if p.suffix == ".pt" or p.name == "frl-work"]


def _evidence(w):
    logs = "".join(f"\n--- logs/{p.name} (tail)\n" + "\n".join(p.read_text(errors="replace").splitlines()[-15:])
                   for p in sorted((w / "logs").glob("*.log")))
    summary = (w / "summary.txt").read_text() if (w / "summary.txt").exists() else "(no summary.txt)"
    outer = (w / "outer.log").read_text()[-3000:] if (w / "outer.log").exists() else ""
    return f"\n--- summary.txt\n{summary}\n--- outer.log (tail)\n{outer}{logs}"


def _exit_files(run, code):
    w = run.w
    assert run.rc == code, f"frl_run_routes.sh exited {run.rc}, not {code}{_evidence(w)}"
    assert (w / f"TC1_EXIT_CODE.{RUN_NONCE}").read_text().strip() == str(code)
    assert (w / f"TC1_SUCCESS.{RUN_NONCE}").exists() == (code == 0) and (w / f"TP_DONE.{RUN_NONCE}").exists()
    assert (w / "TC1_RUN_NONCE").read_text().strip() == RUN_NONCE
    return (w / "summary.txt").read_text()


def _need_box_bitsandbytes():
    bnb = pytest.importorskip("bitsandbytes")
    pytest.importorskip("transformers")
    if bnb.__version__ != BNB_PIN:
        pytest.skip(f"the box installs bitsandbytes {BNB_PIN}; this environment has {bnb.__version__}, and the resident "
                    "NF4 experts are bitsandbytes'")


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tag(key):
    return f"route_{key[0]}_{key[1]}_{key[2]}"


def _receipt(run, key):
    path = run.w / "receipts" / f"{_tag(key)}.json"
    assert path.exists(), f"no {path.name}{_evidence(run.w)}"
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    """One rehearsal of a Qwen3-30B-A3B box (no family file), shared by the tests that read what it left."""
    _need_box_bitsandbytes()
    return _rehearse(tmp_path_factory.mktemp("frl_routes"), FRL_SMOKE_CARD="NVIDIA GeForce RTX 5090")


@pytest.fixture(scope="module", params=("olmoe", "mixtral", "qwen36"))
def family_box(request, tmp_path_factory):
    _need_box_bitsandbytes()
    run = _rehearse(tmp_path_factory.mktemp(f"frl_{request.param}"), FAMILY_BOX[request.param])
    run.family = request.param
    return run


# --------------------------------------------------------------------------- #
# the script, rehearsed
# --------------------------------------------------------------------------- #

def test_the_box_script_is_valid_bash():
    done = subprocess.run([BASH, "-n", str(FRL / "frl_run_routes.sh")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_rehearsal_finishes_as_a_finished_box_does(box):
    summary = _exit_files(box, 0)
    assert "frl tripwire OK" in summary and "FRL routes done: 8 of 8 receipts" in summary, summary
    assert f"dataset alpaca sha256={STAND_IN_DS_SHA}" in summary and "qwen3: fetched" in summary
    for line in summary.splitlines():
        if re.match(r"^route_[RC]_[12]_[bf] rc=", line) or line.startswith("reduce rc="):
            assert " rc=0 " in line + " ", line
    assert not _large_files(box.root), _large_files(box.root)
    for log in sorted((box.w / "logs").glob("*.log")):
        assert "Traceback" not in log.read_text(errors="replace"), f"{log.name}{_evidence(box.w)}"
    assert sorted(p.name for p in (box.w / "receipts").glob("*.json")) == sorted(f"{_tag(k)}.json" for k in ORDER)
    assert [_kind(c["argv"]) for c in box.calls] == ["install", "tripwire", "brotli install", "decoder check", "fetch",
                                                     "dataset"] + ["measure"] * 8 + ["reduce"]


def test_every_measure_call_parses_and_they_come_in_the_registered_order(box):
    hm = _module("rfm_measure", ROUTES / "rfm_measure.py")
    got = []
    for c in box.calls:
        if c["argv"][0] != "frl_measure_routes.py":
            continue
        args = hm._parser().parse_args(c["argv"][1:])
        v = {"bf16": "b", "fp32": "f"}[c["router"]]
        assert c["gemv"] == "0" and c["order"] == "<unset>"
        assert Path(args.snap).name == QWEN_REV and args.ds == "data/ds_alpaca.json"
        assert args.r1 == f"receipts/route_R_1_{v}.json" and args.out == f"receipts/{_tag((args.arm, args.draw, v))}.json"
        work = Path(c["cwd"], args.work).resolve()
        assert box.w.resolve() not in work.parents and work != box.w.resolve()
        got.append((args.arm, args.draw, v))
    assert got == ORDER
    pip = next(c["argv"] for c in box.calls if c["argv"][:3] == ["-m", "pip", "install"])
    assert f"git+https://github.com/pjordanandrsn/experts4bit-qlora.git@{E4B_SHA}" in pip
    assert "transformers==5.18.0" in pip and "bitsandbytes==0.50.2" in pip
    assert not any("grouped-nf4-gemm" in a for a in pip)


def test_every_receipt_binds_and_the_switch_took_under_fp32(box):
    fr = _module("frl_reduce", box.w / "frl_reduce.py")
    assert fr.DS_SHA256 == STAND_IN_DS_SHA
    S = fr.routes_shape()
    for v in "bf":
        variant = fr.VARIANT[v]
        r1 = _receipt(box, ("R", 1, v))
        for arm, draw in (("R", 1), ("C", 1), ("R", 2), ("C", 2)):
            rec = _receipt(box, (arm, draw, v))
            assert fr.route_binding(rec, r1, S, variant) == [], (arm, draw, v, fr.route_binding(rec, r1, S, variant))
            frl = rec["frl"]
            assert frl["router"] == variant and frl["probe_dtype"] == "torch.bfloat16"
            assert frl["tf32_at_start"] == frl["tf32_at_receipt"] == fr.TF32_OFF
            rows = [row for p in fr.PASSES for row in rec["passes"][p]]
            assert {row["logits_dtype"] for row in rows} == {fr.LOGITS_DTYPE[variant]}
            assert all(("shadow_sets_hex" in row) == (variant == "bf16") for row in rows), "the shadow in every bf16 pass"
            assert rec["fixture"]["batch"] == 8 and rec["fixture"]["token_ids_sha256"] == _receipt(
                box, ("R", 1, "b"))["fixture"]["token_ids_sha256"]
            if variant == "fp32":
                assert [e["calls"] for e in frl["evidence"]] == [3] * LAYERS
                assert all(e["bf16_exact"] / e["logits"] < 0.01 for e in frl["evidence"])
                assert all(e["weights_dtypes"] == ["torch.bfloat16"] for e in frl["evidence"])
            else:
                assert all(e["rebound"] is False for e in frl["evidence"])
    assert _receipt(box, ("R", 1, "b"))["r1_files"] != _receipt(box, ("R", 1, "f"))["r1_files"], \
        "R1f's work files replace R1b's"


def test_the_reducer_reads_the_box(box):
    fr = _module("frl_reduce", box.w / "frl_reduce.py")
    doc = json.loads((box.w / "frl_verdict.json").read_text())
    assert doc == json.loads(json.dumps(fr.reduce_box(box.w))), "the box's own reducer call"
    assert doc["run_void"] == [], doc["run_void"][:5]
    assert doc["variants"]["bf16"]["status"] == doc["variants"]["fp32"]["status"] == "BINDS"
    assert doc["verdicts"]["P2"] == "REPORTED" and doc["verdicts"]["P3"] == "REPORTED"
    assert doc["verdicts"]["P1"] in ("HELD", "FALSIFIED", "UNTESTED")
    assert doc["numbers"]["local_flips"]["bf16"] is not None and doc["tables"]["decile_n"] == 205
    print("\nfrl routes smoke (tiny Qwen3):", json.dumps({"verdicts": doc["verdicts"], "P1": doc["numbers"]["P1"]}))


def test_a_family_box_finishes_and_binds_to_the_table(family_box):
    name = family_box.family
    fam = _module("rfm_family", ROUTES / "rfm_family.py")
    row = fam.FAMILIES[name]
    summary = _exit_files(family_box, 0)
    assert f"family: {name} ({row['model']} @{row['revision']}, {row['layers']} layers)" in summary
    assert f"{name}: fetched" in summary and "FRL routes done: 8 of 8 receipts" in summary
    fr = _module("frl_reduce", family_box.w / "frl_reduce.py")
    S = fr.routes_shape(name, fam)
    tokens = 4096 if name == "mixtral" else 2048
    assert S["tokens"] == tokens
    for v in "bf":
        r1 = _receipt(family_box, ("R", 1, v))
        for arm, draw in (("R", 1), ("C", 1), ("R", 2), ("C", 2)):
            rec = _receipt(family_box, (arm, draw, v))
            assert rec["family"] == fam.expected_block(name)
            assert rec["fixture"]["batch"] * rec["fixture"]["seq"] == tokens
            assert fr.route_binding(rec, r1, S, fr.VARIANT[v]) == [], (arm, draw, v)
            stock = "torch.float32" if name == "mixtral" else "torch.bfloat16"
            assert rec["frl"]["probe_dtype"] == stock
    doc = json.loads((family_box.w / "frl_verdict.json").read_text())
    assert doc["run_void"] == [] and doc["family"] == name and doc["tables"]["decile_n"] == -(-tokens // 10)
    assert doc["verdicts"]["P2"] == doc["verdicts"]["P3"] == "REPORTED"


# --------------------------------------------------------------------------- #
# the script's other exits
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("tag", ["route_R_1_b", "route_R_1_f"])
def test_a_failed_r1_stops_the_box(box, tmp_path, tag):
    bad = _rehearse(tmp_path, FRL_SMOKE_REPLAY=str(box.w), FRL_SMOKE_FAIL=tag)
    summary = _exit_files(bad, 32)
    assert f"{tag} rc=1 " in summary and f"R1{tag[-1]} FAILED: stopping" in summary, summary
    want = ["route_R_1_b"] if tag.endswith("b") else [_tag(k) for k in ORDER[:5]]
    assert _measured(bad) == want and not _large_files(bad.root)


def test_a_failed_c2f_does_not_stop_the_box_and_voids_only_its_variant(box, tmp_path):
    bad = _rehearse(tmp_path, FRL_SMOKE_REPLAY=str(box.w), FRL_SMOKE_FAIL="route_C_2_f")
    summary = _exit_files(bad, 11)
    assert "FRL routes done: 7 of 8 receipts" in summary and _measured(bad) == [_tag(k) for k in ORDER]
    doc = json.loads((bad.w / "frl_verdict.json").read_text())
    assert doc["verdicts"]["P1"] == "VOID" and doc["variants"]["fp32"]["status"] == "VOID"
    assert doc["variants"]["bf16"]["status"] == "BINDS" and doc["verdicts"]["P2"] == "REPORTED"


@pytest.mark.parametrize("fail", ["dataset", "dataset-sha"])
def test_a_dataset_that_fails_or_is_not_the_registered_text_is_30(tmp_path, fail):
    _need_box_bitsandbytes()
    bad = _rehearse(tmp_path, FRL_SMOKE_FAIL=fail)
    summary = _exit_files(bad, 30)
    assert ("DATASET FAIL" if fail == "dataset" else "DATASET MISMATCH") in summary and _measured(bad) == []


def test_the_fetch_retries_and_its_failures_are_10(tmp_path):
    _need_box_bitsandbytes()
    run = _rehearse(tmp_path / "once", "frl-mixtral-l40s-1", FRL_SMOKE_FETCH_FAILS="1", FRL_SMOKE_FAIL="dataset")
    summary = _exit_files(run, 30)
    assert re.search(r"^mixtral: fetched .+ on attempt 2 of 3$", summary, re.M), summary
    bad = _rehearse(tmp_path / "thrice", FRL_SMOKE_FAIL="fetch")
    assert "qwen3: FETCH FAILED" in _exit_files(bad, 10) and _measured(bad) == []
    old = _rehearse(tmp_path / "brotli", FRL_SMOKE_FAIL="brotli")
    assert "qwen3: FETCH DEPS FAILED" in _exit_files(old, 10)
    assert [_kind(c["argv"]) for c in old.calls] == ["install", "tripwire", "brotli install", "decoder check"]


def test_the_tripwire_refuses_another_e4b_commit_and_the_kernels_package(tmp_path):
    _need_box_bitsandbytes()
    bad = _rehearse(tmp_path / "e4b", FRL_SMOKE_INSTALLED_E4B="f" * 40)
    assert "TRIPWIRE FAIL" in _exit_files(bad, 9)
    assert "installed " + "f" * 40 in (bad.w / "logs" / "tripwire.log").read_text()
    bad = _rehearse(tmp_path / "kernels", FRL_SMOKE_FAIL="kernels")
    assert "TRIPWIRE FAIL" in _exit_files(bad, 9)
    assert "the kernels package imports" in (bad.w / "logs" / "tripwire.log").read_text()
    assert not any(_kind(c["argv"]) == "fetch" for c in bad.calls)


@pytest.mark.parametrize("name", ["mixtral", "qwen36"])
def test_a_family_box_under_its_own_disk_floor_is_refused_before_the_install(tmp_path, name):
    floor = _module("rfm_family", ROUTES / "rfm_family.py").FAMILIES[name]["min_disk_gb"]
    bad = _rehearse(tmp_path, FAMILY_BOX[name], FRL_SMOKE_FREE_GB=str(floor - 1))
    summary = _exit_files(bad, 13)
    assert f"BOX REFUSED: {floor - 1} GB free" in summary and f"< {floor} GB" in summary, summary
    assert [c["argv"][0] for c in bad.calls] == ["rfm_family.py"]


@pytest.mark.parametrize("staged", ["RFM_FAMILY=gptoss\n", "RFM_FAMILY=olmoe\r\n", "RFM_FAMILY=olmoe\nX=1\n"])
def test_a_family_file_the_table_refuses_stops_the_box_before_the_install(tmp_path, staged):
    w, runner, env = _stage(tmp_path, "frl-olmoe-5090-1")
    (w / "rfm_family.env").write_bytes(staged.encode())
    bad = _run(tmp_path, w, runner, env)
    assert "FAMILY REFUSED: rfm_family: " in _exit_files(bad, 9)
    assert [c["argv"] for c in bad.calls] == [["rfm_family.py", "rfm_family.env"]]


def test_the_box_codes_are_the_source_kits_and_borrow_no_host_code():
    script = (FRL / "frl_run_routes.sh").read_text()
    codes = sorted({int(c) for c in re.findall(r"finish (\d+)", script)})
    assert codes == [0, 9, 10, 11, 13, 30, 32], codes
    assert script.count("finish 13") == 1
    tc1_codes = re.search(r'drive_finish "\$RUN_DIR/tc1" "\$NONCE" TC1 "([0-9 ]+)"',
                          (REPO / "bench" / "tc1" / "tc1_drive.sh").read_text()).group(1).split()
    assert not {"10", "11", "30", "32"} & set(tc1_codes) and "9" in tc1_codes


def test_the_driver_stages_the_dataset_builder_the_script_runs():
    assert "bench/tp4/tp4_alpaca.py" in _driver_stage()
    assert '"$W/tp4_alpaca.py"' in (FRL / "frl_run_routes.sh").read_text()


# --------------------------------------------------------------------------- #
# in this process: the entry point and the copy
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("router", [None, "", "fp16", "BF16"])
def test_the_entry_point_refuses_a_router_variant_that_is_not_registered(monkeypatch, router):
    if router is None:
        monkeypatch.delenv("FRL_ROUTER", raising=False)
    else:
        monkeypatch.setenv("FRL_ROUTER", router)
    entry = _module("frl_measure_routes", FRL / "frl_measure_routes.py")
    monkeypatch.setattr(sys, "argv", ["frl_measure_routes.py", "route", "--arm", "R", "--draw", "1"])
    with pytest.raises(SystemExit, match="registered variants"):
        entry.main()


def test_the_copy_refuses_to_run_without_the_switch(monkeypatch):
    hm = _module("rfm_measure", ROUTES / "rfm_measure.py")
    monkeypatch.setattr(sys, "argv", ["rfm_measure.py", "route", "--arm", "R", "--draw", "1"])
    with pytest.raises(SystemExit, match="frl_measure_routes.py"):
        hm.main()


def test_the_batch_is_per_family():
    hm = _module("rfm_measure", ROUTES / "rfm_measure.py")
    assert (hm.BATCH, hm.SEQ) == (8, 256) and hm.FRL_BATCH == {"mixtral": 16}
    src = inspect.getsource(hm._load)
    assert src.index("BATCH = FRL_BATCH.get(family, BATCH)") < src.index("build_fixture(tok, args.ds)")
    assert src.index("FRL.switch(model)") < src.index('if args.arm == "C"')


# --------------------------------------------------------------------------- #
# the five routes manifests
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name", sorted(BOXES))
def test_each_routes_manifest_is_the_registrations_box(name):
    fam, card, gb, worst = BOXES[name]
    m = _manifest(name)
    env, driver = _command(name)
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"] and "E4B_SHA" not in env and env["TC1_BOX"] == "A"
    want = ["bench/frl/frl_run_routes.sh", "bench/frl/frl_measure_routes.py", "bench/frl/frl_router.py",
            "bench/frl/frl_reduce.py", "bench/frl/routes/rfm_measure.py", "bench/frl/routes/rfm_family.py"]
    want += [f"bench/frl/routes/family-{fam}/rfm_family.env"] if fam else []
    assert env["TC1_EXTRA_STAGE"].split() == want and env["TC1_RUNNER"] == "frl_run_routes.sh"
    assert len({Path(f).name for f in want}) == len(want), "tc1_drive copies flat"
    assert m["run_id"] == name and m["work_id"] == "experts4bit-qlora#2224" and name in m["preregistration"]
    assert f"| {name} |" in (FRL / "FRL-PREREG.md").read_text()
    assert (m["gpu"], m["usd_per_hour"], m["wallclock_h"], m["download_gb"]) == (card, 1.0, 2.0, gb)
    assert m["lane_record"]["worst_usd"] == worst == round(m["wallclock_h"] * m["usd_per_hour"]
                                                           + m["download_gb"] * m["max_download_usd_per_gb"], 2)
    floor = _module("rfm_family", ROUTES / "rfm_family.py").FAMILIES[fam]["min_disk_gb"] if fam else 100
    assert m["lane_record"]["min_disk_gb"] == floor <= m["vast_disk_gb"] - 20
    assert m["lane_record"]["status"] == "TEMPLATE_NO_PAID_GO" and m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"]
    assert m["image"] == "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel"
    for g in m["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(), f"{g['path']} no longer holds {g['pattern']!r}"


def test_the_spend_table_sums_to_the_registrations_total():
    names = sorted(BOXES) + ["frl-step-mixtral-h100nvl-1", "frl-step-mixtral-l40s-1"]
    total = round(sum(_manifest(n)["lane_record"]["worst_usd"] for n in names), 2)
    assert total == 38.15 and "**38.15**" in (FRL / "FRL-PREREG.md").read_text()
    assert sorted(p.stem for p in MANIFESTS.glob("*.json")) == sorted(names)


if __name__ == "__main__":
    if sys.argv[1:2] != ["--box-python"]:
        sys.exit("this file is a pytest module; `--box-python ...` is the sandbox's interpreter")
    sys.exit(_box_python(sys.argv[2:]))
