# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RLG's GPU pre-flight kit (bench/rlg/preflight/, RLG-PREREG-AMENDMENT-4.md, #2211), rehearsed on a CPU.

- ``build_tiny.py``: for each family, the stand-in it builds from the pinned config and the real checkpoint's tensor names
  (tests/fixtures/rlg_checkpoint_keys.json: the Hub's index at each pin, names only, as patterns whose expansion is pinned by
  sha256) carries exactly those names, keeps the config's counts, and loads through the REAL loader
  (``load_moe_4bit_streaming`` on the CPU) with every decoder layer's experts under an ``ExpertsLoRA``.
- ``run_box.sh``: valid bash; the processes, environment, knobs and pins of ``rlg_run.sh``; and, rehearsed whole on a CPU in
  tests/test_rlg_measure_smoke.py's sandbox for OLMoE (its stand-ins for CUDA, the kernel, the install and the archive), every
  process of the family, both swaps and the knob toggle, the real reducer and ``check_family.py``'s PREFLIGHT line.
- ``check_family.py``: what the family's run must show, OK on a correct run and FAIL on each thing it requires missing.

On a GPU the same kit is what the pre-flight runs; nothing here stands for CUDA's numbers.
"""
import hashlib
import importlib.util
import json
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RLG = REPO / "bench" / "rlg"
PRE = RLG / "preflight"
KEYS = json.loads((REPO / "tests" / "fixtures" / "rlg_checkpoint_keys.json").read_text())
FAMILY_NAMES = ("olmoe", "mixtral", "qwen36")


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _smoke():
    return _module("rlg_smoke_for_preflight", REPO / "tests" / "test_rlg_measure_smoke.py")


def _table():
    return _module("rlg_family", RLG / "rlg_family.py")


# --------------------------------------------------------------------------- #
# the key sets
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name", FAMILY_NAMES)
def test_the_key_fixture_expands_to_the_checkpoint_s_names_at_its_pin(name):
    entry = KEYS[name]
    keys = _smoke().expand_keys(entry)
    assert len(keys) == entry["count"] == len(set(keys))
    assert hashlib.sha256("\n".join(keys).encode()).hexdigest() == entry["sha256"]
    row = _table().FAMILIES[name]
    assert (entry["model"], entry["revision"]) == (row["model"], row["revision"])
    experts = [k for k in keys if ".experts." in k and not k.startswith("mtp.")]
    if name == "qwen36":                                # fused on disk: two stacks per layer
        assert len(experts) == 2 * row["layers"] and any(k.startswith("model.visual.") for k in keys)
    else:                                               # one by one: three matrices per expert
        assert len(experts) == 3 * row["layers"] * row["experts"]


# --------------------------------------------------------------------------- #
# build_tiny.py
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def stand_ins(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("transformers")
    smoke = _smoke()
    root = tmp_path_factory.mktemp("rlg_preflight_tiny")
    bt = _module("rlg_build_tiny", PRE / "build_tiny.py")
    out = {}
    for name in FAMILY_NAMES:
        src = smoke._preflight_src(name, root)
        out[name] = bt.build(name, root / f"snap-{name}", src)
    return out


@pytest.mark.parametrize("name", FAMILY_NAMES)
def test_build_tiny_carries_exactly_the_real_names_and_the_pinned_counts(stand_ins, name):
    from safetensors import safe_open
    rec = stand_ins[name]
    snap = Path(rec["snapshot"])
    row = _table().FAMILIES[name]
    assert snap.name == row["revision"], "named after the revision, as Hugging Face's cache names it"
    want = _smoke().expand_keys(KEYS[name])
    index = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
    assert sorted(index) == want
    with safe_open(str(snap / "model-00001-of-00001.safetensors"), framework="pt") as f:
        assert sorted(f.keys()) == want
    cfg = json.loads((snap / "config.json").read_text())
    text = cfg.get("text_config") or cfg
    experts = text.get("num_experts") or text.get("num_local_experts")
    assert (text["num_hidden_layers"], experts, text["num_experts_per_tok"]) == (row["layers"], row["experts"], row["top_k"])
    assert text["hidden_size"] == 128 and (name != "olmoe" or text["norm_topk_prob"] is False)
    if name == "qwen36":
        assert text["layer_types"].count("linear_attention") == 30 and text["head_dim"] == 256


@pytest.mark.parametrize("name", FAMILY_NAMES)
def test_the_stand_in_loads_through_the_real_loader(stand_ins, name):
    """``load_moe_4bit_streaming`` itself, on the CPU, on the stand-in: every layer's experts an NF4 base under an
    ``ExpertsLoRA``, the router's counts the family's, and a forward and backward that run."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("bitsandbytes")
    from experts4bit_qlora import load_moe_4bit_streaming
    from experts4bit_qlora.lora import ExpertsLoRA
    row = _table().FAMILIES[name]
    model, _cfg = load_moe_4bit_streaming(stand_ins[name]["snapshot"], "cpu", torch.bfloat16, r=8, alpha=16, quant_type="nf4")
    layers = list(model.model.layers)
    assert len(layers) == row["layers"] and all(isinstance(la.mlp.experts, ExpertsLoRA) for la in layers)
    gate = layers[0].mlp.gate
    assert (gate.num_experts, gate.top_k) == (row["experts"], row["top_k"])
    assert f"{type(gate).__module__}:{type(gate).__qualname__}" == row["router"]
    assert hasattr(layers[0].mlp, "shared_expert") == row["shared_expert"]
    ids = torch.randint(0, 1000, (1, 12))
    for n, p in model.named_parameters():
        p.requires_grad_("lora" in n)
    out = model(input_ids=ids, labels=ids)
    out.loss.backward()
    assert torch.isfinite(out.loss) and layers[-1].mlp.experts.down_lora_A.grad is not None


def test_build_tiny_refuses_a_name_it_has_no_rule_for(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    smoke = _smoke()
    src = smoke._preflight_src("mixtral", tmp_path)
    index = json.loads((src / "model.safetensors.index.json").read_text())
    index["weight_map"]["model.layers.0.block_sparse_moe.router_bias"] = "x.safetensors"
    (src / "model.safetensors.index.json").write_text(json.dumps(index))
    bt = _module("rlg_build_tiny2", PRE / "build_tiny.py")
    with pytest.raises(SystemExit, match="no tiny shape for 1 of 996 names"):
        bt.build("mixtral", tmp_path / "snap", src)


# --------------------------------------------------------------------------- #
# run_box.sh against rlg_run.sh
# --------------------------------------------------------------------------- #

def _procs(text):
    return re.findall(r"\bproc (\S+) ((?:capture|step|swaps)[^;\n|]*?)(?=\s*(?:;|\|\||\n))", text)


def test_run_box_is_valid_bash_and_runs_the_box_s_processes():
    bash = shutil.which("bash") or "/bin/bash"
    assert subprocess.run([bash, "-n", str(PRE / "run_box.sh")], capture_output=True).returncode == 0
    box, pre = (RLG / "rlg_run.sh").read_text(), (PRE / "run_box.sh").read_text()
    main = [p for p in _procs(box) if not p[0].startswith("swaps")]
    got = _procs(pre)
    assert got[:11] == main[:11], "rlg_run.sh's eleven processes, in its order, with its arguments"
    assert [p[0] for p in got[11:]] == ["swaps_C", "swaps_F", "step_FS_A_1_offROPE"]
    for line in ("export E4B_TRAIN_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 E4B_ABSMAX_DQ=0",
                 "unset E4B_REFERENCE_EXPERT_ORDER E4B_TRAIN_DET_GATHER E4B_CKPT_OFFLOAD E4B_MOE_KEEP_LAYERS E4B_GROUPING "
                 "E4B_COMBINE_CHUNK \\\n      E4B_FUSED_ROPE E4B_FUSED_RMSNORM E4B_TRAIN_FUSE_QKV E4B_CHUNKED_LM_LOSS",
                 'case " $* " in *" --arm F "*) knobs=(E4B_FUSED_ROPE=0 E4B_FUSED_RMSNORM=0 E4B_TRAIN_FUSE_QKV=0 '
                 'E4B_CHUNKED_LM_LOSS=0);; esac', '"transformers==5.18.0" "bitsandbytes==0.50.2"'):
        assert line in box and line in pre, line
    pin = re.search(r"GNF4_PIN=([0-9a-f]{40})", box).group(1)
    assert f"GNF4_SHA={pin}" in pre and re.search(r"DS_ALPACA_SHA=([0-9a-f]{64})", box).group(1) in pre
    assert "perl -e 'alarm shift; exec @ARGV' \"$PROC_ALARM_S\" python rlg_measure.py" in pre


# --------------------------------------------------------------------------- #
# check_family.py
# --------------------------------------------------------------------------- #

def _family_run(tmp_path, name, mutate=None):
    """A correct family run directory from tests/test_rlg_reduce.py's synthetic receipts, with the swaps and the toggle."""
    tr = _module("rlg_reduce_tests_for_preflight", REPO / "tests" / "test_rlg_reduce.py")
    procs = tr._clean(name)
    procs[("swaps", "C")] = tr._receipt("swaps", "C", fam=name)
    procs[("swaps", "F")] = tr._receipt("swaps", "F", fam=name)
    procs[("step", "FS", "A", 1, "ROPE")] = tr._receipt("step", "FS", "A", 1, "ROPE", fam=name)
    if mutate:
        mutate(procs, tr)
    d = tmp_path / f"fam-{name}"
    (d / "receipts").mkdir(parents=True)
    for k, rec in procs.items():
        (d / "receipts" / f"{tr.rr.tag(k)}.json").write_text(json.dumps(rec))
    for f in ("rlg_family.py", "rlg_reduce.py"):
        shutil.copy(RLG / f, d / f)
    shutil.copy(RLG / f"family-{name}" / "rlg_family.env", d / "rlg_family.env")
    (d / "rcs.txt").write_text("".join(f"{tr.rr.tag(k)} 0\n" for k in procs))
    rr = _module("rlg_reduce_for_preflight", d / "rlg_reduce.py")
    fam, err = rr.load_family(d)
    (d / "rlg_verdict.json").write_text(json.dumps(rr.reduce_run(rr.load_run(d), fam, err), indent=1))
    return d


@pytest.mark.parametrize("name", FAMILY_NAMES)
def test_check_family_passes_a_correct_run(tmp_path, name):
    cf = _module("rlg_check_family", PRE / "check_family.py")
    ok, got, report = cf.check(_family_run(tmp_path, name), name)
    assert ok, got
    assert report["P1"] == "HELD" and report["weights_dtype"] == _table().FAMILIES[name]["weights_dtype"]


BREAKS = {
    "a process failed": lambda p, tr: None,
    "R2 differs": lambda p, tr: p[tr.R2]["hashes"]["layers"][1].update(w_grad="moved"),
    "C2 differs": lambda p, tr: p[tr.C2]["hashes"]["layers"][1].update(w_grad="moved"),
    "R1's replay differs": lambda p, tr: p[tr.R1]["replay"].update(equals_step=[[0, "out"]]),
    "the probe read another dtype": lambda p, tr: p[tr.F1]["family"].update(weights_dtype="torch.float16"),
    "a swap missing": lambda p, tr: p[("swaps", "F")].update(sites=p[("swaps", "F")]["sites"][:-1]),
}


def test_check_family_holds_a_stand_in_to_its_own_width_and_to_nothing_else(tmp_path):
    """The stand-in's receipts record its small hidden width; read with its snapshot they bind, and every other field of
    the family block is still the table's."""
    cf = _module("rlg_check_family", PRE / "check_family.py")

    def narrow(p, tr):
        for rec in p.values():
            rec["family"]["hidden"] = 128
    d = _family_run(tmp_path, "qwen36", narrow)
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text(json.dumps({"text_config": {"hidden_size": 128}}))
    ok, got, _r = cf.check(d, "qwen36", snap)
    assert ok, got
    assert not cf.check(d, "qwen36")[0], "without the snapshot the table's width is required"
    for rec_path in (d / "receipts").glob("*.json"):
        rec = json.loads(rec_path.read_text())
        rec["family"]["top_k"] = 4
        rec_path.write_text(json.dumps(rec))
    assert not cf.check(d, "qwen36", snap)[0], "any other field of the block still binds"


@pytest.mark.parametrize("why", sorted(BREAKS))
def test_check_family_fails_a_run_missing_what_it_requires(tmp_path, why):
    cf = _module("rlg_check_family", PRE / "check_family.py")
    d = _family_run(tmp_path, "olmoe", BREAKS[why])
    if why == "a process failed":
        (d / "rcs.txt").write_text((d / "rcs.txt").read_text().replace("step_C_A_2 0", "step_C_A_2 1"))
    ok, got, _report = cf.check(d, "olmoe")
    assert not ok, (why, got)
    assert cf.main(["check_family.py", str(d), "olmoe"]) == 1


# --------------------------------------------------------------------------- #
# run_box.sh rehearsed on a CPU (OLMoE)
# --------------------------------------------------------------------------- #

def _archive(root, sha, smoke):
    """What `curl .../archive/<sha>.tar.gz` gives: the repository's bench/rlg and tp4_alpaca.py under its top directory,
    the reducer's registered dataset hash replaced by the sandbox's stand-in's (as the box rehearsal's staging does)."""
    top = f"experts4bit-qlora-{sha}"
    stage = root / "archive-src" / top
    shutil.copytree(RLG, stage / "bench" / "rlg", ignore=shutil.ignore_patterns("__pycache__", "receipts"))
    (stage / "bench" / "tp4").mkdir(parents=True)
    shutil.copy(REPO / "bench" / "tp4" / "tp4_alpaca.py", stage / "bench" / "tp4" / "tp4_alpaca.py")
    red = stage / "bench" / "rlg" / "rlg_reduce.py"
    assert red.read_text().count(smoke.REGISTERED_DS) == 1
    red.write_text(red.read_text().replace(smoke.REGISTERED_DS, smoke.STAND_IN_DS_SHA))
    path = root / "e4b-archive.tar.gz"
    with tarfile.open(path, "w:gz") as t:
        t.add(stage, arcname=top)
    return path


def test_run_box_rehearsed_on_a_cpu_runs_every_process_and_passes_its_own_check(tmp_path):
    smoke = _smoke()
    smoke._need_box_versions()
    root, bw = tmp_path, tmp_path / "box"
    for d in (bw, root / "bin", root / "hub"):
        d.mkdir(parents=True)
    sha = "e4b1" * 10
    (bw / "E4B_SHA").write_text(sha + "\n")
    (bw / "FAMILIES").write_text("olmoe\n")
    runner = bw / "run_box.sh"
    text = (PRE / "run_box.sh").read_text()
    assert text.count(smoke.REGISTERED_DS) == 1
    runner.write_text(text.replace(smoke.REGISTERED_DS, smoke.STAND_IN_DS_SHA))
    arch = _archive(root, sha, smoke)
    me = shlex.quote(str(REPO / "tests" / "test_rlg_measure_smoke.py"))
    shims = {"python": f'exec {shlex.quote(sys.executable)} {me} --box-python "$@"', "git": "exit 0",
             "nvidia-smi": "echo 'a CPU standing in for cuda:0, 0, 0 MiB'",
             "curl": f'while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; shift; done; cp {shlex.quote(str(arch))} "$out"',
             "sha256sum": 'for x in /usr/bin/sha256sum /bin/sha256sum; do [ -x "$x" ] && exec "$x" "$@"; done; '
                          'exec shasum -a 256 "$@"'}
    for name, body in shims.items():
        (root / "bin" / name).write_text(f"#!/bin/sh\n{body}\n")
        (root / "bin" / name).chmod(0o755)
    env = {"PATH": f"{root / 'bin'}:/usr/bin:/bin", "HOME": str(root), "RLG_SMOKE_LOG": str(root / "python_calls.jsonl"),
           "RLG_SMOKE_SNAP": str(root / "hub")}
    done = subprocess.run([shutil.which("bash") or "/bin/bash", str(runner), str(bw)], cwd=bw, env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=3000)
    log = (bw / "out" / "box.log").read_text()
    assert done.returncode == 0 and log.rstrip().endswith("BOX-DONE rc=0"), log[-4000:] + done.stderr[-2000:]
    line = [ln for ln in log.splitlines() if ln.startswith("PREFLIGHT olmoe ")]
    assert len(line) == 1 and line[0].startswith("PREFLIGHT olmoe OK "), line
    report = json.loads(line[0].split(" ", 3)[3])
    assert report["failed"] == [] and report["P1"] == "HELD" and report["weights_dtype"] == "torch.bfloat16"
    calls = [json.loads(x)["argv"] for x in (root / "python_calls.jsonl").read_text().splitlines()]
    tags = [Path(c[c.index("--out") + 1]).stem for c in calls if c[0] == "rlg_measure.py"]
    assert tags == smoke.MAIN_TAGS + ["swaps_C", "swaps_F", "step_FS_A_1_offROPE"]
    out = bw / "out" / "olmoe"
    assert {p.name for p in out.glob("*.json")} >= {f"{t}.json" for t in tags} | {"rlg_verdict.json",
                                                                                 "rlg_verdict_standin.json"}
    standin = json.loads((out / "rlg_verdict_standin.json").read_text())
    assert standin["run_void"] == [] and standin["family"] == "olmoe"
    box_reducer = json.loads((out / "rlg_verdict.json").read_text())
    assert box_reducer["run_void"] and all("family block is not the staged family's (olmoe): hidden" in n
                                           for n in box_reducer["run_void"]), "only the stand-in's width differs"
    assert (out / "rcs.txt").read_text().split() == [w for t in tags for w in (t, "0")]
    assert not (bw / "fam-olmoe" / "work").exists(), "the work files are removed"
