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
  under an ``ExpertsLoRA``, as ``loader.py`` lines 1878-1882 do on a resident load.
- ``AutoTokenizer.from_pretrained``: a word-hashing tokenizer with an eos id.
- ``tp4_alpaca.py``'s download: a stand-in ``ds_alpaca.json`` of Alpaca-shaped rows. The registered sha256 of the real file is
  replaced by the stand-in's in the staged copies of the box script and the reducer (one occurrence each, asserted), and
  nowhere else.
- ``.to("cuda")``, ``torch.cuda.*``; on the box's side of the script: ``pip``, the model fetch, ``nvidia-smi``, ``lscpu``, GNU
  ``df``. The tripwire's own Python runs, with CUDA, the installed e4b commit and the box's pinned versions answered for.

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
    cfg = Qwen3MoeConfig(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=INTER, moe_intermediate_size=INTER,
                         num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=KV_HEADS,
                         max_position_embeddings=512, num_experts=EXPERTS, num_experts_per_tok=TOP_K,
                         decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True)
    model = Qwen3MoeForCausalLM(cfg).to(a["dtype"])
    torch.set_rng_state(rng)
    for layer in model.model.layers:
        dense = layer.mlp.experts
        base = Experts4bit.from_float(dense.gate_up_proj.detach(), dense.down_proj.detach(), has_gate=True,
                                      activation=torch.nn.functional.silu, quant_type=a["quant_type"],
                                      compute_dtype=a["dtype"], blocksize=a["blocksize"])          # loader.py 1878-1881
        layer.mlp.experts = ExpertsLoRA(base, r=a["r"], alpha=a["alpha"], dtype=a["dtype"])          # loader.py 1882
    for name, p in model.named_parameters():
        if "lora" not in name:
            p.requires_grad_(False)
    return model, cfg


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
    if argv[0] == "-c" and "snapshot_download" in argv[1]:
        real = _real("huggingface_hub", "snapshot_download")

        def snapshot_download(*a, **k):
            inspect.signature(real).bind(*a, **k)
            if fail == "fetch":
                raise RuntimeError("the smoke test's injected failure")
            assert k.get("revision") == QWEN_REV and k.get("allow_patterns"), "the fetch is pinned and filtered"
            snap = Path(os.environ["RFM_SMOKE_SNAP"]) / a[0].replace("/", "--") / "snapshots" / k["revision"]
            snap.mkdir(parents=True)
            return str(snap)

        mp.setattr(sys.modules["huggingface_hub"], "snapshot_download", snapshot_download)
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

def _template():
    return json.loads((RFM / "rfm_manifest_template.json").read_text())


def _template_command():
    """The launch command of bench/rfm/rfm_manifest_template.json as {NAME: value} plus the driver it runs."""
    words = shlex.split(_template()["command"])
    env = dict(w.split("=", 1) for w in words if re.match(r"^[A-Z0-9_]+=", w))
    return env, [w for w in words if not re.match(r"^[A-Z0-9_]+=", w)]


def _driver_stage():
    """The pieces tc1_drive.sh stages for every lane, before TC1_EXTRA_STAGE (its STAGE= line)."""
    line = re.search(r'^STAGE="(\$HERE/tc1_run\.sh [^"]+)"$', (REPO / "bench" / "tc1" / "tc1_drive.sh").read_text(), re.M)
    return [w.replace("$HERE", "bench/tc1").replace("$REPO/", "") for w in line.group(1).split()]


def _stage(root, **more_env):
    """<root>/tc1 as tc1_drive.sh leaves /root/tc1 before it starts the runner, and the shims on the sandbox's PATH."""
    env, driver = _template_command()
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


def _rehearse(root, **more_env):
    w, runner, env = _stage(root, **more_env)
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
    loader = (REPO / "experts4bit_qlora" / "loader.py").read_text().splitlines()
    assert "base = base_cls.from_float(" in loader[1877] and "compute_dtype=dtype, blocksize=layer_blocksize," in loader[1879]
    assert "experts = ExpertsLoRA(base, r=r, alpha=alpha, dtype=dtype).to(device)" in loader[1881]
    assert "setattr(model.get_submodule(parent), leaf, experts)" in "\n".join(loader[1880:1900])


def test_the_router_and_the_stack_are_called_as_the_hooks_assume():
    """The router hook reads (logits, scores, indices) and its first input; the layer pre-hook replaces the first positional
    argument; the arm is read on every call. The cited lines, in the box's transformers and in this tree."""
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
    lora = (REPO / "experts4bit_qlora" / "lora.py").read_text().splitlines()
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


if __name__ == "__main__":
    if sys.argv[1:2] != ["--box-python"]:
        sys.exit("this file is a pytest module; `--box-python ...` is the sandbox's interpreter")
    sys.exit(_box_python(sys.argv[2:]))
