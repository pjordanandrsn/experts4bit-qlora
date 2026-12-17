# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane FRL's GPU pre-flight kit (bench/frl/preflight/, FRL-PREREG.md Stage 0; a shake, never a reading), on a CPU.

- ``frl_checkpoint_keys.json``: each family's checkpoint tensor names at its pin, as patterns whose expansion is pinned by
  count and sha256, and consistent with the copied family table.
- ``build_tiny.py``: for each family (one per test) the stand-in it builds from the pinned config
  (tests/fixtures/topology_controls/) and those names carries exactly the names, keeps the counts, and loads through the
  REAL loader (``load_moe_4bit_streaming`` on the CPU) with every decoder layer's experts under an ``ExpertsLoRA``; an
  index that is not the pinned names is refused; tiny Mixtral's experts take HTG's arena bake.
- ``frl_run_preflight.sh``: valid bash, tc1_drive's contract, and, rehearsed in a sandbox whose ``python`` only records
  each call (no model runs here: the processes themselves are rehearsed by tests/test_frl_routes_smoke.py and
  tests/test_frl_steps_smoke.py), every process in the registered order with its own environment, a failure counted while
  the rest still run, and the exit codes.
- ``check_preflight.py``: the reducer's binding read at the stand-in's hidden width, OK and FAIL as it should be.
- ``frl_preflight_manifest.json``: the box, its pins, staging and guards, and the launcher's worst case.

Nothing here stands for CUDA: on a GPU the same kit is what the pre-flight runs.

This file is also the dry sandbox's ``python``: ``python test_frl_preflight.py --box-python <arguments>``.
"""
import hashlib
import importlib.util
import itertools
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

REPO = Path(__file__).resolve().parents[1]
FRL = REPO / "bench" / "frl"
PRE = FRL / "preflight"
KEYS = json.loads((PRE / "frl_checkpoint_keys.json").read_text())
FAMILIES = ("qwen3", "olmoe", "qwen36", "mixtral")
TOPOLOGY = REPO / "tests" / "fixtures" / "topology_controls"
FIXTURE = {"qwen3": "qwen3-30b-a3b", "olmoe": "olmoe-1b-7b-0924-instruct", "qwen36": "qwen3.6-35b-a3b",
           "mixtral": "mixtral-8x7b-instruct-v0.1"}
QWEN3 = {"model": "Qwen/Qwen3-30B-A3B", "revision": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", "layers": 48,
         "experts": 128, "top_k": 8, "router": "transformers.models.qwen3_moe.modeling_qwen3_moe:Qwen3MoeTopKRouter"}
GNF4_PIN = "30adb1bfa76f95f9ce4a4c29734b8f36de907eca"
E4B_SHA, RUN_NONCE = "e4b0" * 10, "5m0ke" * 8
REGISTERED_DS = "5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb"
STAND_IN_DS = b'{"train": []}\n'
BASH = shutil.which("bash") or "/bin/bash"
ROUTE_ORDER = [(arm, draw, v) for v in "bf" for arm, draw in (("R", 1), ("C", 1), ("R", 2), ("C", 2))]
STEP_ORDER = ([(arm, v, s, 1) for s in (1689, 2711, 3733) for v in "bf" for arm in "RT"]
              + [(arm, v, 1689, 2) for v in "bf" for arm in "RT"])


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _table():
    return _module("rfm_family", FRL / "routes" / "rfm_family.py")


def _row(family):
    return QWEN3 if family == "qwen3" else _table().FAMILIES[family]


def expand(entry):
    out = []
    for pattern, positions in entry["patterns"]:
        values = [range(*p["range"]) if "range" in p else p["values"] for p in positions]
        out += [pattern.format(*combo) for combo in itertools.product(*values)]
    return sorted(out)


# --------------------------------------------------------------------------- #
# the key sets
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("family", FAMILIES)
def test_the_key_fixture_expands_to_the_checkpoints_names_at_its_pin(family):
    entry = KEYS[family]
    keys = expand(entry)
    assert len(keys) == entry["count"] == len(set(keys))
    assert hashlib.sha256("\n".join(keys).encode()).hexdigest() == entry["sha256"]
    row = _row(family)
    assert (entry["model"], entry["revision"]) == (row["model"], row["revision"])
    experts = [k for k in keys if ".experts." in k and not k.startswith("mtp.")]
    if family == "qwen36":                              # fused on disk: two stacks per layer, beside a vision tower
        assert len(experts) == 2 * row["layers"] and any(k.startswith("model.visual.") for k in keys)
    else:                                               # one by one: three matrices per expert
        assert len(experts) == 3 * row["layers"] * row["experts"]
    assert _module("bt_keys", PRE / "build_tiny.py").pinned_keys(family) == keys


# --------------------------------------------------------------------------- #
# build_tiny.py: one family per test
# --------------------------------------------------------------------------- #

def _src(family, root):
    """What build_tiny.py fetches at the pin, from the repository: the pinned config.json and an index of the real names."""
    src = root / f"src-{family}"
    src.mkdir(parents=True)
    shutil.copy(TOPOLOGY / FIXTURE[family] / "config.json", src / "config.json")
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "x" for k in expand(KEYS[family])}}))
    return src


@pytest.mark.parametrize("family", FAMILIES)
def test_the_stand_in_carries_the_real_names_and_loads_through_the_real_loader(tmp_path, family):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    pytest.importorskip("bitsandbytes")
    from safetensors import safe_open

    from experts4bit_qlora import load_moe_4bit_streaming
    from experts4bit_qlora.lora import ExpertsLoRA
    bt = _module("bt_build", PRE / "build_tiny.py")
    rec = bt.build(family, tmp_path / "snap", _src(family, tmp_path))
    snap, row, want = Path(rec["snapshot"]), _row(family), expand(KEYS[family])
    assert snap.name == row["revision"], "named after the revision, as Hugging Face's cache names it"
    assert sorted(json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]) == want
    with safe_open(str(snap / bt.SHARD), framework="pt") as f:
        assert sorted(f.keys()) == want
    cfg = json.loads((snap / "config.json").read_text())
    text = cfg.get("text_config") or cfg
    experts = text.get("num_experts") or text.get("num_local_experts")
    assert (text["num_hidden_layers"], experts, text["num_experts_per_tok"]) == (row["layers"], row["experts"],
                                                                                 row["top_k"])
    assert text["hidden_size"] == bt.HIDDEN == 128 and bt.HIDDEN % 64 == 0 == bt.EXPERT_I % 64
    model, _cfg = load_moe_4bit_streaming(str(snap), "cpu", torch.bfloat16, r=8, alpha=16, quant_type="nf4")
    layers = list(model.model.layers)
    assert len(layers) == row["layers"] and all(isinstance(la.mlp.experts, ExpertsLoRA) for la in layers)
    gate = layers[0].mlp.gate
    assert (gate.num_experts, gate.top_k) == (row["experts"], row["top_k"])
    assert f"{type(gate).__module__}:{type(gate).__qualname__}" == row["router"]
    ids = torch.randint(0, 1000, (1, 12))
    for n, p in model.named_parameters():
        p.requires_grad_("lora" in n)
    out = model(input_ids=ids, labels=ids)
    out.loss.backward()
    assert torch.isfinite(out.loss) and layers[-1].mlp.experts.down_lora_A.grad is not None


def test_build_tiny_refuses_an_index_that_is_not_the_pinned_names(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    src = _src("mixtral", tmp_path)
    index = json.loads((src / "model.safetensors.index.json").read_text())
    index["weight_map"]["model.layers.0.block_sparse_moe.router_bias"] = "x"
    (src / "model.safetensors.index.json").write_text(json.dumps(index))
    bt = _module("bt_refuse", PRE / "build_tiny.py")
    with pytest.raises(SystemExit, match="holds 996 names, not the pinned 995"):
        bt.build("mixtral", tmp_path / "snap", src)
    assert not (tmp_path / "snap").exists(), "nothing is written for an index it refuses"


def test_tiny_mixtral_takes_htgs_arena_bake(tmp_path):
    """bake_nf4 at the installed grouped-nf4-gemm, with the table's arguments and bitsandbytes' own NF4 quantizer on the
    CPU: it finds every expert of the stand-in (32 layers of 8), at its widths, which are whole 64-element blocks."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("bitsandbytes")
    bake_mod = pytest.importorskip("nvme_bake_nf4", reason="grouped-nf4-gemm is not installed here")
    bt = _module("bt_bake", PRE / "build_tiny.py")
    rec = bt.build("mixtral", tmp_path / "snap", _src("mixtral", tmp_path))
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in
          _module("htg_family", FRL / "steps" / "htg_family.py").FAMILIES["mixtral"]["bake"].items()}
    index = bake_mod.bake_nf4(rec["snapshot"], str(tmp_path / "mixtral.nf4"),
                              quantize_fn=bake_mod.default_quantize_expert("cpu"), log=lambda *a: None, **kw)
    assert (index["n_layers"], index["n_experts_per_layer"]) == (32, 8)
    assert index["model_dims"] == {"I": bt.EXPERT_I, "H": bt.HIDDEN, "E": 8} and len(index["rows"]) == 32 * 8
    assert (tmp_path / "mixtral.nf4").stat().st_size > 0 and torch.cuda.device_count() >= 0


# --------------------------------------------------------------------------- #
# frl_run_preflight.sh, rehearsed dry
# --------------------------------------------------------------------------- #

def _manifest():
    return json.loads((PRE / "frl_preflight_manifest.json").read_text())


def _command():
    words = shlex.split(_manifest()["command"])
    env = dict(w.split("=", 1) for w in words if re.match(r"^[A-Z0-9_]+=", w))
    return env, [w for w in words if not re.match(r"^[A-Z0-9_]+=", w)]


def _box_python(argv):
    """One ``python ...`` call of frl_run_preflight.sh, recorded with its working directory and environment. Nothing
    runs a model: a measuring process exits 0 (or 1 when FRL_SMOKE_FAIL names its tag and directory)."""
    keys = ("FRL_ROUTER", "E4B_HYBRID_TRAIN_GATHER", "E4B_INFER_GEMV", "HTG_BATCH", "E4B_TRAIN_DETERMINISTIC")
    with open(os.environ["FRL_SMOKE_LOG"], "a") as f:
        f.write(json.dumps({"argv": argv, "cwd": os.getcwd(), **{k: os.environ.get(k) for k in keys}}) + "\n")
    fail = os.environ.get("FRL_SMOKE_FAIL", "")
    if argv[:3] == ["-m", "pip", "install"]:
        return 0
    if argv == ["-"]:
        sys.stdin.read()
        print("frl preflight tripwire OK (the dry sandbox's)")
        return 1 if fail == "tripwire" else 0
    if argv[0] == "-c" and "httpx2" in argv[1]:
        print("fetch decoder OK: brotli 1.2.1 httpx2 2.18.1 huggingface_hub 2.7.0")
        return 0
    if argv[0] == "-c" and "bake_nf4" in argv[1]:
        print("bake_nf4 (dry): " + argv[1][-120:])
        return 1 if fail == "bake" else 0
    if argv[0] == "-c":                                 # the runner's own parse of build_tiny's JSON line: run it
        sys.argv = ["-c", *argv[2:]]
        exec(compile(argv[1], "<frl_run_preflight.sh -c>", "exec"), {"__name__": "__main__"})
        return 0
    name = Path(argv[0]).name
    if name == "tp4_alpaca.py":
        Path(argv[2]).write_bytes(STAND_IN_DS)
        return 0
    if name == "build_tiny.py":
        family, out = argv[1], Path(argv[2])
        if fail == f"build_{family}":
            print("RuntimeError: the dry sandbox's injected failure")
            return 1
        snap = out / KEYS[family]["revision"]
        snap.mkdir(parents=True)
        print(json.dumps({"family": family, "snapshot": str(snap), "keys": KEYS[family]["count"]}))
        return 0
    if name == "htg_family.py":
        sys.argv = list(argv)
        try:
            runpy.run_path(argv[0], run_name="__main__")
        except SystemExit as exc:
            return exc.code if isinstance(exc.code, int) else 1
        return 0
    if name in ("frl_measure_routes.py", "frl_measure_steps.py"):
        out = argv[argv.index("--out") + 1]
        tag = f"{Path(os.getcwd()).name}/{Path(out).stem}"
        print(("RuntimeError: the dry sandbox's injected failure" if tag == fail else f"(dry) {tag}"))
        return 1 if tag == fail else 0
    if name == "frl_reduce.py":
        print('FRL_VERDICT {"dry": true}')
        return 0
    if name == "check_preflight.py":
        ok = os.environ.get("FRL_SMOKE_CHECK", "OK")
        print(f"PREFLIGHT routes-qwen3 {ok} {{}}\nPREFLIGHT ALL {ok}")
        return 0 if ok == "OK" else 1
    print(f"dry sandbox: a python call this test has not seen: {argv!r}", file=sys.stderr)
    return 97


def _stage(root, **more_env):
    env, driver = _command()
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"]
    w = root / "tc1"
    for d in (w / "logs", w / "data", root / "bin"):
        d.mkdir(parents=True)
    staged = env["TC1_EXTRA_STAGE"].split()
    for rel in staged + ["bench/tp4/tp4_alpaca.py"]:
        shutil.copy(REPO / rel, w / Path(rel).name)
    runner = w / env["TC1_RUNNER"]
    text = runner.read_text()
    assert text.count("W=/root/tc1;") == 1 and text.count(REGISTERED_DS) == 1 and " " not in str(root)
    runner.write_text(text.replace(REGISTERED_DS, hashlib.sha256(STAND_IN_DS).hexdigest()).replace("/root/", f"{root}/"))
    me = shlex.quote(str(Path(__file__).resolve()))
    shims = {"python": f'exec {shlex.quote(sys.executable)} {me} --box-python "$@"',
             "pip": "exit 0", "git": "exit 0", "nproc": "echo 32", "lscpu": "echo 'Model name: a CPU'",
             "df": 'case "$*" in *--output=avail*) echo Avail; echo "${FRL_SMOKE_FREE_GB:-500}G";; '
                   '*) echo "sandbox 500G 100G 400G 20% /root";; esac',
             "nvidia-smi": 'case "$*" in *-lms*) echo 2048; echo 4096; echo 1024;; *) echo "a CPU, 0 MiB, 0, 0, 0";; esac'}
    for name, body in shims.items():
        (root / "bin" / name).write_text(f"#!/bin/sh\n{body}\n")
        (root / "bin" / name).chmod(0o755)
    box_env = {"PATH": f"{root / 'bin'}:/usr/bin:/bin", "HOME": str(root), "TC1_BOX": env["TC1_BOX"],
               "TC1_RUN_ID": "frl-preflight-dry", "TC1_RUN_NONCE": RUN_NONCE, "TC1_DEADLINE_EPOCH": "0",
               "TC1_INSTANCE_ID": "0", "E4B_SHA": E4B_SHA, "GNF4_SHA": env["GNF4_SHA"],
               "FRL_SMOKE_LOG": str(root / "python_calls.jsonl"), **more_env}
    return w, runner, box_env


def _rehearse(root, **more_env):
    w, runner, env = _stage(root, **more_env)
    with open(w / "outer.log", "w") as outer:
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=600)
    log = root / "python_calls.jsonl"
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return types.SimpleNamespace(root=root, w=w, rc=done.returncode, calls=calls)


def _exit(run, code):
    summary = (run.w / "summary.txt").read_text() if (run.w / "summary.txt").exists() else ""
    assert run.rc == code, f"rc {run.rc}, not {code}\n{summary}\n{(run.w / 'outer.log').read_text()[-2000:]}"
    assert (run.w / f"TC1_EXIT_CODE.{RUN_NONCE}").read_text().strip() == str(code)
    assert (run.w / f"TC1_SUCCESS.{RUN_NONCE}").exists() == (code == 0) and (run.w / f"TP_DONE.{RUN_NONCE}").exists()
    assert (run.w / "TC1_RUN_NONCE").read_text().strip() == RUN_NONCE
    return summary


def test_the_box_script_is_valid_bash():
    done = subprocess.run([BASH, "-n", str(PRE / "frl_run_preflight.sh")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.fixture(scope="module")
def dry(tmp_path_factory):
    if not shutil.which("perl"):
        pytest.skip("the box script runs each process under perl's alarm")
    return _rehearse(tmp_path_factory.mktemp("frl_preflight_dry"))


def test_every_process_runs_in_the_registered_order_with_its_own_environment(dry):
    summary = _exit(dry, 0)
    routes = [c for c in dry.calls if Path(c["argv"][0]).name == "frl_measure_routes.py"]
    steps = [c for c in dry.calls if Path(c["argv"][0]).name == "frl_measure_steps.py"]
    hm = _module("rfm_measure", FRL / "routes" / "rfm_measure.py")
    got = []
    for c in routes:
        args = hm._parser().parse_args(c["argv"][1:])
        family = Path(c["cwd"]).name.removeprefix("routes-")
        v = {"bf16": "b", "fp32": "f"}[c["FRL_ROUTER"]]
        assert c["E4B_INFER_GEMV"] == "0" and c["E4B_HYBRID_TRAIN_GATHER"] is None and c["HTG_BATCH"] is None
        assert Path(args.snap).name == KEYS[family]["revision"] and Path(args.snap).parent.name == f"snap-{family}"
        assert args.out == f"receipts/route_{args.arm}_{args.draw}_{v}.json" and args.r1 == f"receipts/route_R_1_{v}.json"
        assert dry.w.resolve() not in Path(args.work).resolve().parents, "R1's work files stay outside $W"
        assert (Path(c["cwd"]) / "rfm_family.env").exists() == (family != "qwen3")
        got.append((family, args.arm, args.draw, v))
    assert got == [(f, *p) for f in FAMILIES for p in ROUTE_ORDER]
    hs = _module("htg_measure", FRL / "steps" / "htg_measure.py")
    got = []
    for c in steps:
        args = hs._parser().parse_args(c["argv"][1:])
        v = {"bf16": "b", "fp32": "f"}[c["FRL_ROUTER"]]
        assert c["E4B_HYBRID_TRAIN_GATHER"] == hs.ARM_FLAG[args.arm] and c["HTG_BATCH"] == "8"
        assert c["E4B_INFER_GEMV"] is None and c["E4B_TRAIN_DETERMINISTIC"] is None, "HTG's environment"
        assert Path(c["cwd"]).name == "steps-mixtral" and (Path(c["cwd"]) / "htg_family.env").exists()
        assert Path(args.snap).name == KEYS["mixtral"]["revision"] and Path(args.arena).name == "mixtral.nf4"
        assert (args.stage, args.placement, args.captures) == ("step", "A", "captures")
        assert args.out == f"receipts/step_{args.arm}_{v}_{args.seed}_{args.draw}.json"
        got.append((args.arm, v, args.seed, args.draw))
    assert got == STEP_ORDER
    names = [Path(c["argv"][0]).name if not c["argv"][0].startswith("-") else c["argv"][0] for c in dry.calls]
    first_step = names.index("frl_measure_steps.py")
    bake = next(i for i, c in enumerate(dry.calls) if c["argv"][0] == "-c" and "bake_nf4" in c["argv"][1])
    assert names.index("frl_measure_routes.py") < bake < first_step < names.index("frl_reduce.py") < \
        names.index("check_preflight.py"), names
    assert "moe='block_sparse_moe', proj=('w1', 'w3', 'w2')" in dry.calls[bake]["argv"][1]
    assert names.count("frl_reduce.py") == 5 and names.count("build_tiny.py") == 4
    for line in [f"routes-{f}: 10 of 10 exited 0" for f in FAMILIES] + ["steps-mixtral: 18 of 18 exited 0",
                                                                      "PREFLIGHT ALL OK", "box peak GPU memory used: 4096 MiB"]:
        assert line in summary, (line, summary)
    assert "routes-qwen3 seconds: build_tiny " in summary and "FRL preflight done: 0 step(s) failed" in summary
    pip = next(c["argv"] for c in dry.calls if c["argv"][:3] == ["-m", "pip", "install"])
    assert f"git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@{GNF4_PIN}" in pip
    assert f"git+https://github.com/pjordanandrsn/experts4bit-qlora.git@{E4B_SHA}" in pip
    assert "transformers==5.18.0" in pip and "bitsandbytes==0.50.2" in pip


def test_the_family_files_it_writes_are_the_kits_own_bytes(dry):
    fr = _module("frl_reduce", FRL / "frl_reduce.py")
    for f in ("olmoe", "qwen36", "mixtral"):
        data = (dry.w / "pf" / f"routes-{f}" / "rfm_family.env").read_bytes()
        assert data == (FRL / "routes" / f"family-{f}" / "rfm_family.env").read_bytes()
        assert hashlib.sha256(data).hexdigest() == fr.FAMILY_ENV_SHA256[("rfm_family.env", f)]
    data = (dry.w / "pf" / "steps-mixtral" / "htg_family.env").read_bytes()
    assert data == (FRL / "steps" / "family-mixtral" / "htg_family.env").read_bytes()


def test_a_failure_is_counted_and_the_rest_still_run(tmp_path):
    if not shutil.which("perl"):
        pytest.skip("the box script runs each process under perl's alarm")
    bad = _rehearse(tmp_path, FRL_SMOKE_FAIL="routes-olmoe/route_C_1_f", FRL_SMOKE_CHECK="FAIL")
    summary = _exit(bad, 11)
    assert "routes-olmoe: 9 of 10 exited 0; not 0: route_C_1_f" in summary, summary
    assert "steps-mixtral: 18 of 18 exited 0" in summary and "FRL preflight done: 1 step(s) failed" in summary
    assert sum(Path(c["argv"][0]).name == "frl_measure_routes.py" for c in bad.calls) == 32
    assert sum(Path(c["argv"][0]).name == "frl_measure_steps.py" for c in bad.calls) == 16
    assert "route_C_1_f rc=1" in (bad.w / "logs" / "faults.log").read_text()


def test_a_build_that_fails_is_counted_and_its_familys_processes_still_report(tmp_path):
    if not shutil.which("perl"):
        pytest.skip("the box script runs each process under perl's alarm")
    bad = _rehearse(tmp_path, FRL_SMOKE_FAIL="build_qwen36")
    summary = _exit(bad, 11)
    assert "routes-qwen36: 9 of 10 exited 0; not 0: build_tiny" in summary, summary
    assert sum(Path(c["argv"][0]).name == "frl_measure_routes.py" for c in bad.calls) == 32


def test_the_pin_and_the_disk_floor_refuse_before_anything_is_installed(tmp_path):
    drive_default = re.search(r"^GNF4_SHA=\$\{GNF4_SHA:-([0-9a-f]{40})\}$",
                              (REPO / "bench" / "tc1" / "tc1_drive.sh").read_text(), re.M).group(1)
    w, runner, env = _stage(tmp_path / "pin")
    env["GNF4_SHA"] = drive_default
    done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
    assert done.returncode == 9 and "PIN REFUSED" in (w / "summary.txt").read_text()
    bad = _rehearse(tmp_path / "disk", FRL_SMOKE_FREE_GB="59")
    assert "BOX REFUSED: 59 GB free on" in _exit(bad, 13) and bad.calls == []


def test_the_codes_are_the_kits_and_the_tripwire_holds_the_pins():
    script = (PRE / "frl_run_preflight.sh").read_text()
    assert sorted({int(c) for c in re.findall(r"finish (\d+)", script)}) == [0, 9, 10, 11, 13, 30]
    trip = script.split("python - <<'PYT'", 1)[1].split("\nPYT\n", 1)[0]
    for line in ('md.version("transformers") == "5.18.0"', 'md.version("bitsandbytes") == "0.50.2"',
                 '("grouped-nf4-gemm", os.environ["GNF4_SHA"])', "import kernels", "import frl_router",
                 "torch.cuda.is_available()", "hy.hybrid_available()", "placement_manifest(32, 8, 1.0)"):
        assert line in trip, line
    assert f"GNF4_PIN={GNF4_PIN}" in script and "MIN_DISK_GB=60" in script and '"brotli>=1.2.0"' in script


# --------------------------------------------------------------------------- #
# check_preflight.py, on synthetic receipts at the stand-in's width
# --------------------------------------------------------------------------- #

def _write_routes(d, procs, family):
    (d / "receipts").mkdir(parents=True)
    for (arm, draw, v), rec in procs.items():
        (d / "receipts" / f"route_{arm}_{draw}_{v}.json").write_text(json.dumps(rec))
    if family != "qwen3":
        shutil.copy(FRL / "routes" / f"family-{family}" / "rfm_family.env", d / "rfm_family.env")
    tags = ["build_tiny"] + [f"route_{a}_{dr}_{v}" for a, dr, v in ROUTE_ORDER]
    (d / "rcs.txt").write_text("".join(f"{t} 0\n" for t in tags))
    (d / "times.txt").write_text("".join(f"{t} 3\n" for t in tags))


def test_check_preflight_binds_each_box_at_the_stand_ins_width(tmp_path):
    reduce_tests = _module("test_frl_reduce_for_preflight", REPO / "tests" / "test_frl_reduce.py")
    cp = _module("check_preflight", PRE / "check_preflight.py")
    fr, hidden = cp.standin_reducer()
    procs = reduce_tests.box("olmoe", n_b=300, n_f=30)
    d = tmp_path / "as-the-table"
    _write_routes(d, procs, "olmoe")
    got, _report, _doc = cp.check_routes(fr, d, "olmoe")
    assert got["every receipt binds"] is False, "the checkpoint's hidden width is not the stand-in's"
    for rec in procs.values():
        rec["family"]["hidden"] = hidden
    pf = tmp_path / "pf"
    d = pf / "routes-olmoe"
    _write_routes(d, procs, "olmoe")
    got, report, _doc = cp.check_routes(fr, d, "olmoe")
    assert all(got.values()), got
    assert report["variants"] == {"bf16": "BINDS", "fp32": "BINDS"} and report["verdicts"]["P1"] == "HELD"
    steps = reduce_tests.steps_box()
    for rec in steps.values():
        rec["family"]["hidden"] = hidden
    s = pf / "steps-mixtral"
    (s / "receipts").mkdir(parents=True)
    for (arm, v, seed, draw), rec in steps.items():
        (s / "receipts" / f"step_{arm}_{v}_{seed}_{draw}.json").write_text(json.dumps(rec))
    shutil.copy(FRL / "steps" / "family-mixtral" / "htg_family.env", s / "htg_family.env")
    (s / "rcs.txt").write_text("bake 0\n" + "".join(f"step_{a}_{v}_{sd}_{dr} 0\n" for a, v, sd, dr in STEP_ORDER))
    got, report, _doc = cp.check_steps(fr, s)
    assert all(got.values()) and report["verdicts"]["P5"] == "HELD", (got, report)
    lines = list(cp.check(pf))
    assert lines[-1] == "PREFLIGHT ALL FAIL", "three families' directories are not there"
    boxes = json.loads((pf / "preflight.json").read_text())["boxes"]
    assert {k: v["ok"] for k, v in boxes.items()} == {"routes-qwen3": False, "routes-olmoe": True, "routes-qwen36": False,
                                                      "routes-mixtral": False, "steps-mixtral": True}
    (d / "rcs.txt").write_text((d / "rcs.txt").read_text().replace("route_C_2_f 0", "route_C_2_f 1"))
    assert cp.check_routes(fr, d, "olmoe")[0]["every step exited 0"] is False
    rec = json.loads((s / "receipts" / "step_T_f_2711_1.json").read_text())
    rec["frl"]["gate_logits_dtypes"][3] = ["torch.bfloat16"]           # the switch did not take at one layer
    (s / "receipts" / "step_T_f_2711_1.json").write_text(json.dumps(rec))
    assert cp.check_steps(fr, s)[0]["every receipt binds"] is False


# --------------------------------------------------------------------------- #
# the manifest
# --------------------------------------------------------------------------- #

def test_the_manifest_is_the_preflight_box_and_its_worst_case_follows_the_formula():
    m = _manifest()
    env, driver = _command()
    assert m["run_id"] == "frl-preflight-5090-1" and m["work_id"] == "experts4bit-qlora#2224"
    assert m["preregistration"] == ("experts4bit-qlora bench/frl/FRL-PREREG.md with bench/frl/FRL-PREREG-AMENDMENT-1.md, "
                                    "at the launch commit: a GPU pre-flight shake under its Stage 0, not a reading")
    assert (m["gpu"], m["usd_per_hour"], m["download_gb"], m["lane_record"]["min_disk_gb"]) == ("RTX 5090", 1.0, 15, 60)
    assert m["image"] == "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel" and m["lane_record"]["status"] == "TEMPLATE_NO_PAID_GO"
    assert m["lane_record"]["worst_usd"] == round(m["wallclock_h"] * m["usd_per_hour"]
                                                  + m["download_gb"] * m["max_download_usd_per_gb"], 2) == 2.3
    assert m["lane_record"]["min_disk_gb"] <= m["vast_disk_gb"] - 20 and m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"]
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"] and "E4B_SHA" not in env and env["GNF4_SHA"] == GNF4_PIN
    staged = env["TC1_EXTRA_STAGE"].split()
    assert f"bench/frl/preflight/{env['TC1_RUNNER']}" in staged and len({Path(f).name for f in staged}) == len(staged)
    assert all((REPO / f).is_file() for f in staged)
    for g in m["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(), f"{g['path']} no longer holds {g['pattern']!r}"
    assert any(g["path"].startswith("bench/frl/preflight/") for g in m["guards"])
    assert m["lane_record"]["min_disk_gb"] == int(re.search(r"^MIN_DISK_GB=(\d+)$",
                                                            (PRE / "frl_run_preflight.sh").read_text(), re.M).group(1))


if __name__ == "__main__":
    if sys.argv[1:2] != ["--box-python"]:
        sys.exit("this file is a pytest module; `--box-python ...` is the sandbox's interpreter")
    sys.exit(_box_python(sys.argv[2:]))
