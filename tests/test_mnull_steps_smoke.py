# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane MNULL's box kit, rehearsed on a CPU before any paid run (bench/mnull/mnull_run_steps.sh, MNULL-PREREG.md).

The rehearsal runs ``bench/mnull/mnull_run_steps.sh`` ITSELF in a sandbox: the files the manifest stages, copied flat as
``tc1_drive.sh`` copies them, started with the environment ``tc1_drive.sh`` passes and nothing else. Its twelve
``python mnull_measure_steps.py step ...`` processes are real separate processes running the real entry point, arm N's
real installer, FRL's copied step stage and the real reducer at the end, in transformers' own ``MixtralForCausalLM`` (a
tiny configuration with the real layer, expert and top-k counts: 32, 8, 2) under ``enable_hybrid_train`` and
``_train_forward`` as registered: the sandbox's package is the shipped one with ``engines/hybrid_train.py`` at the
registration's bytes, as the box installed its launch commit (the shipped file moved after; see mnull_registered.py).

Stood in for, exactly as FRL's rehearsal stands in for them (tests/test_frl_steps_smoke.py, whose stand-ins this file
imports and does not copy): the arena load, the tier, the kernels (dense matrices behind ``nf4_grouped`` /
``cpu_grouped``'s signatures; the hot bus's dgrad returns bf16), the tokenizer, ``.to("cuda")`` and ``torch.cuda.*``, and
on the box's side ``pip``, the fetch, the bake, ``nproc``, ``nvidia-smi`` and GNU ``df``; ``brotli`` and ``httpx2`` for
the download's decoder check.

This file is also the sandbox's ``python``: ``python test_mnull_steps_smoke.py --box-python <arguments>``.
"""
import importlib.util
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

import mnull_registered as reg
import pytest

REPO = Path(__file__).resolve().parents[1]
MNULL = REPO / "bench" / "mnull"
TEMPLATE = MNULL / "mnull_manifest_template.json"
if __name__ == "__main__":
    sys.path.insert(0, str(REPO))
    if os.environ.get("MNULL_SMOKE_PKG"):        # the box's package, with the registered gather code, ahead of the repo
        sys.path.insert(0, os.environ["MNULL_SMOKE_PKG"])
BASH = shutil.which("bash") or "/bin/bash"
SEEDS = (1689, 2711, 3733)
ORDER = [(arm, s, 1) for s in SEEDS for arm in "ABN"] + [(arm, 1689, 2) for arm in "ABN"]
TINY_ELEMENTS = 8 * 128 * 16                              # the tiny model's [t, K]: 1,024 tokens x hidden 16


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fs = _load("test_frl_steps_smoke_for_mnull", REPO / "tests" / "test_frl_steps_smoke.py")


# --------------------------------------------------------------------------- #
# the sandbox's ``python``
# --------------------------------------------------------------------------- #

def _kind(argv):
    if argv and argv[0] == "mnull_measure_steps.py":
        return "measure"
    if argv and argv[0] == "mnull_reduce.py":
        return "reduce"
    return fs._kind(argv)


def _box_python(argv):
    """One ``python ...`` call of mnull_run_steps.sh. MNULL's own two entry points here; everything else (the family
    reader, pip, the tripwire, the decoder check, the fetch, the bake) by FRL's sandbox, which logs those calls."""
    if argv[0] not in ("mnull_measure_steps.py", "mnull_reduce.py"):
        return fs._box_python(argv)
    with open(os.environ["FRL_SMOKE_LOG"], "a") as f:
        f.write(json.dumps({"argv": argv, "gather": os.environ.get("E4B_HYBRID_TRAIN_GATHER"),
                            "router": os.environ.get("FRL_ROUTER"), "arm": os.environ.get("MNULL_ARM"),
                            "cwd": os.getcwd()}) + "\n")
    fail = os.environ.get("FRL_SMOKE_FAIL")
    if argv[0] == "mnull_measure_steps.py" and os.environ.get("MNULL_SMOKE_REPLAY"):
        out = argv[argv.index("--out") + 1]
        if Path(out).stem == fail:
            print("RuntimeError: the smoke test's injected failure", file=sys.stderr)
            return 1
        shutil.copy(Path(os.environ["MNULL_SMOKE_REPLAY"]) / out, out)
        print("HTG_RECEIPT replayed " + out)
        return 0
    mp = pytest.MonkeyPatch()
    if argv[0] == "mnull_measure_steps.py":
        fs.torch = __import__("torch")
        fs.install_fakes(mp)
    sys.argv = list(argv)
    try:
        runpy.run_path(argv[0], run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise
    return 0


# --------------------------------------------------------------------------- #
# the sandbox: what tc1_drive.sh stages, where it stages it, started as it starts it
# --------------------------------------------------------------------------- #

def _manifest():
    return json.loads(TEMPLATE.read_text())


def _command():
    words = shlex.split(_manifest()["command"])
    env = dict(w.split("=", 1) for w in words if re.match(r"^[A-Z0-9_]+=", w))
    return env, [w for w in words if not re.match(r"^[A-Z0-9_]+=", w)]


def _stage(root, **more_env):
    env, driver = _command()
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"], driver
    w = root / "tc1"
    for d in (w / "logs", w / "data", root / "bin", root / "hub"):
        d.mkdir(parents=True)
    staged = env["TC1_EXTRA_STAGE"].split()
    assert f"bench/mnull/{env['TC1_RUNNER']}" in staged, "tc1_drive refuses a runner that is not a staged file"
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
    # The box installs its package outside /root, so the copy sits beside the sandbox, not in it (the rehearsal
    # checks the box leaves no arena file behind, and the package has a merged_arena.py).
    pkg = reg.package_copy(root.parent / f"{root.name}.pkg")
    box_env = {"PATH": f"{root / 'bin'}:/usr/bin:/bin", "HOME": str(root), "PYTHONPATH": f"{pkg}:{REPO}",
               "MNULL_SMOKE_PKG": str(pkg),
               "TC1_BOX": env["TC1_BOX"], "TC1_RUN_ID": "mnull-smoke", "TC1_RUN_NONCE": fs.RUN_NONCE,
               "TC1_DEADLINE_EPOCH": "0", "TC1_INSTANCE_ID": "0", "E4B_SHA": fs.E4B_SHA, "GNF4_SHA": env["GNF4_SHA"],
               "FRL_SMOKE_LOG": str(root / "python_calls.jsonl"), "FRL_SMOKE_SNAP": str(root / "hub"),
               **{k: os.environ[k] for k in ("OMP_NUM_THREADS",) if k in os.environ}, **more_env}
    return w, runner, box_env


def _calls(root):
    log = root / "python_calls.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _run(root, w, runner, env):
    with open(w / "outer.log", "w") as outer:
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=1500)
    return types.SimpleNamespace(root=root, w=w, rc=done.returncode, calls=_calls(root), env=env)


def _rehearse(root, **more_env):
    return _run(root, *_stage(root, **more_env))


def _tag(key):
    return f"step_{key[0]}_{key[1]}_{key[2]}"


def _measured(run):
    return [Path(c["argv"][c["argv"].index("--out") + 1]).stem for c in run.calls
            if c["argv"][0] == "mnull_measure_steps.py"]


def _exit_files(run, code):
    w = run.w
    assert run.rc == code, f"mnull_run_steps.sh exited {run.rc}, not {code}{fs._evidence(w)}"
    assert (w / f"TC1_EXIT_CODE.{fs.RUN_NONCE}").read_text().strip() == str(code)
    assert (w / f"TC1_SUCCESS.{fs.RUN_NONCE}").exists() == (code == 0) and (w / f"TP_DONE.{fs.RUN_NONCE}").exists()
    return (w / "summary.txt").read_text()


def _receipt(run, key):
    path = run.w / "receipts" / f"{_tag(key)}.json"
    assert path.exists(), f"no {path.name}{fs._evidence(run.w)}"
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    """One rehearsal of the box's whole side, shared by the tests that read what it left."""
    pytest.importorskip("transformers")
    return _rehearse(tmp_path_factory.mktemp("mnull_steps"), FRL_SMOKE_CARD="NVIDIA L40S")


@pytest.fixture
def mr(box, monkeypatch):
    """The box's own staged reducer, at the tiny model's width (the registration's 4,194,304 is Mixtral's)."""
    mod = _load("mnull_reduce_staged", box.w / "mnull_reduce.py")
    monkeypatch.setattr(mod, "ELEMENTS", TINY_ELEMENTS)
    return mod


# --------------------------------------------------------------------------- #
# the script, rehearsed
# --------------------------------------------------------------------------- #

def test_the_box_script_is_valid_bash():
    done = subprocess.run([BASH, "-n", str(MNULL / "mnull_run_steps.sh")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_rehearsal_finishes_as_a_finished_box_does(box):
    summary = _exit_files(box, 0)
    assert "mnull tripwire OK" in summary and "MNULL steps done: 12 of 12 receipts" in summary, summary
    for line in summary.splitlines():
        if re.match(r"^step_\S+ rc=", line) or line.startswith(("bake rc=", "reduce rc=")):
            assert " rc=0 " in line + " ", line
    assert not fs._large_files(box.root), fs._large_files(box.root)
    for log in sorted((box.w / "logs").glob("*.log")):
        assert "Traceback" not in log.read_text(errors="replace"), f"{log.name}{fs._evidence(box.w)}"
    assert sorted(p.name for p in (box.w / "receipts").glob("*.json")) == sorted(f"{_tag(k)}.json" for k in ORDER)
    assert [_kind(c["argv"]) for c in box.calls] == ["family", "install", "tripwire", "brotli install", "decoder check",
                                                     "fetch", "bake"] + ["measure"] * 12 + ["reduce"]


def test_every_process_runs_in_the_registered_order_with_its_arm_gather_and_router(box):
    hm = _load("htg_measure_for_mnull", REPO / "bench" / "frl" / "steps" / "htg_measure.py")
    got = []
    for c in box.calls:
        if c["argv"][0] != "mnull_measure_steps.py":
            continue
        args = hm._parser().parse_args(c["argv"][1:])
        arm = c["arm"]
        assert (c["gather"], args.arm) == {"A": ("rows", "R"), "B": ("tokens", "T"), "N": ("rows", "R")}[arm], c
        assert c["router"] == "bf16" and (args.stage, args.placement, args.threads) == ("step", "A", 16)
        assert args.out == f"receipts/{_tag((arm, args.seed, args.draw))}.json"
        got.append((arm, args.seed, args.draw))
    assert got == ORDER


def test_every_receipt_binds_and_n_alone_runs_the_null(box, mr):
    procs = mr.load(box.w)
    binds, run_void, _ = mr.bind_all(procs, mr.family_text(box.w))
    assert run_void == [] and all(v == [] for v in binds.values()), {k: v for k, v in binds.items() if v}
    for key in ORDER:
        null = _receipt(box, key)["frl"]["mnull"]["null"]
        if key[0] == "N":
            assert null["installed"] and null["backward_calls"] == 288 and null["shadow_skipped"] == 0
            calls = sum(c[0] for c in _receipt(box, key)["counters"])
            assert null["forward_calls"] == {"grad": calls, "no_grad": 0} and calls == 576, \
                "non-reentrant checkpointing: each module's forward and recompute, nine steps"
        else:
            assert not null["installed"] and null["shadow"] == []


def test_the_step_1_identity_holds_end_to_end(box):
    """With every B zero at step 1, the three arms' adapter gradients are the same bytes, and so are the adapters
    after the step; at step 2 the arms differ, except the last layer's gradients (nothing rounds above it)."""
    for s in SEEDS:
        h = {arm: _receipt(box, (arm, s, 1))["frl"]["mnull"]["step_hashes"]["steps"] for arm in "ABN"}
        for kind in ("grad", "param"):
            assert h["A"]["1"][kind] == h["B"]["1"][kind] == h["N"]["1"][kind], (s, kind)
        for arm in "BN":
            same = [a == b for a, b in zip(h["A"]["2"]["grad"], h[arm]["2"]["grad"])]
            assert not all(same) and all(same[-4:]), (s, arm, same[-8:])
        losses = {arm: _receipt(box, (arm, s, 1))["losses"] for arm in "ABN"}
        assert losses["A"][:2] == losses["B"][:2] == losses["N"][:2]


def test_the_reducer_reads_the_box(box, mr):
    procs = mr.load(box.w)
    own = {s: procs[("A", s, 1)]["losses"] for s in SEEDS}
    doc = mr.reduce(procs, mr.family_text(box.w), frl_r=own)
    assert doc["run_void"] == [] and doc["gates"]["G1"]["passes"]
    assert doc["gates"]["G2"]["passes"] and doc["gates"]["G3"]["passes"], doc["gates"]
    assert doc["gates"]["G4"]["detail"]["zero_rows_0_63"] is True
    assert doc["gates"]["G4"]["detail"]["counts_rows_64_287"]["diff_A_B"] > 0
    assert doc["verdicts"]["P3"] == "REPORTED" and doc["verdicts"]["P1"] in ("HELD", "FALSIFIED", "UNTESTED")
    print("\nmnull smoke (tiny Mixtral):", json.dumps({"verdicts": doc["verdicts"], "G4": doc["gates"]["G4"]["detail"],
                                                       "G_B": doc["numbers"]["P1"]["G_B"],
                                                       "G_N": doc["numbers"]["P1"]["G_N"]}))
    real = mr.reduce(procs, mr.family_text(box.w))
    assert real["gates"]["G1"]["passes"] is False, "a CPU is not FRL's L40S"


def test_the_box_wrote_the_verdict_its_own_reducer_writes(box):
    doc = json.loads((box.w / "mnull_verdict.json").read_text())
    staged = _load("mnull_reduce_box", box.w / "mnull_reduce.py")
    assert doc == json.loads(json.dumps(staged.reduce_box(box.w)))
    assert doc["verdicts"]["P1"] == "VOID", "at the registration's width the tiny model's shadow rows do not bind"


# --------------------------------------------------------------------------- #
# the script's other exits
# --------------------------------------------------------------------------- #

def test_a_failed_first_step_stops_the_box(tmp_path):
    bad = _rehearse(tmp_path, MNULL_SMOKE_REPLAY=str(tmp_path / "nothing"), FRL_SMOKE_FAIL="step_A_1689_1")
    summary = _exit_files(bad, 32)
    assert "FIRST STEP FAILED: stopping" in summary and _measured(bad) == ["step_A_1689_1"], summary
    assert not any(c["argv"][0] == "mnull_reduce.py" for c in bad.calls) and not fs._large_files(bad.root)


def test_a_failed_later_step_does_not_stop_the_box_and_voids(box, tmp_path):
    assert box.rc == 0
    bad = _rehearse(tmp_path, MNULL_SMOKE_REPLAY=str(box.w), FRL_SMOKE_FAIL="step_N_2711_1")
    summary = _exit_files(bad, 11)
    assert "MNULL steps done: 11 of 12 receipts" in summary and _measured(bad) == [_tag(k) for k in ORDER], summary
    doc = json.loads((bad.w / "mnull_verdict.json").read_text())
    assert doc["verdicts"]["P1"] == doc["verdicts"]["P2"] == "VOID" and doc["binds"]["N_2711_1"] is False


def test_a_failed_bake_is_31(tmp_path):
    bad = _rehearse(tmp_path, FRL_SMOKE_FAIL="bake")
    summary = _exit_files(bad, 31)
    assert "bake rc=1 " in summary and _measured(bad) == [] and not fs._large_files(bad.root), summary


def test_a_grouped_nf4_gemm_commit_other_than_the_pin_is_refused_before_anything_is_installed(tmp_path):
    drive_default = re.search(r"^GNF4_SHA=\$\{GNF4_SHA:-([0-9a-f]{40})\}$",
                              (REPO / "bench" / "tc1" / "tc1_drive.sh").read_text(), re.M).group(1)
    bad = _rehearse(tmp_path, GNF4_SHA=drive_default)
    summary = _exit_files(bad, 9)
    assert f"PIN REFUSED: GNF4_SHA={drive_default}" in summary and bad.calls == [], summary


def test_a_box_under_the_disk_floor_is_refused_before_anything_is_installed(tmp_path):
    floor = _manifest()["lane_record"]["min_disk_gb"]
    bad = _rehearse(tmp_path, FRL_SMOKE_FREE_GB=str(floor - 1))
    summary = _exit_files(bad, 13)
    assert f"BOX REFUSED: {floor - 1} GB free" in summary and [c["argv"][0] for c in bad.calls] == ["htg_family.py"]


@pytest.mark.parametrize("staged", [None, "HTG_FAMILY=olmoe\n"])
def test_a_box_without_mixtrals_family_file_is_refused_before_the_install(tmp_path, staged):
    w, runner, env = _stage(tmp_path)
    if staged is None:
        (w / "htg_family.env").unlink()
    else:
        (w / "htg_family.env").write_text(staged)
    bad = _run(tmp_path, w, runner, env)
    assert "FAMILY REFUSED: " in _exit_files(bad, 9)
    assert all(c["argv"][0] == "htg_family.py" for c in bad.calls)


def _tripwire_refuses(tmp_path, edit, needle):
    w, runner, env = _stage(tmp_path)
    edit(w, runner)
    bad = _run(tmp_path, w, runner, env)
    assert "TRIPWIRE FAIL" in _exit_files(bad, 9)
    assert needle in (bad.w / "logs" / "tripwire.log").read_text()
    assert not any(_kind(c["argv"]) == "fetch" for c in bad.calls)


def test_the_tripwire_refuses_another_train_forward(tmp_path):
    def edit(w, runner):
        p = w / "mnull_null.py"
        p.write_text(p.read_text().replace('SHIPPED_SHA256 = "4f08', 'SHIPPED_SHA256 = "0f08'))
    _tripwire_refuses(tmp_path, edit, "is not the registered source")


def test_the_tripwire_refuses_gather_code_other_than_the_registrations(tmp_path):
    def edit(w, runner):
        runner.write_text(runner.read_text().replace('"bbef01de', '"0bef01de'))
    _tripwire_refuses(tmp_path, edit, "engines/hybrid_train.py is not the registration's bytes")


def test_an_e4b_commit_other_than_the_launch_commit_or_the_kernels_package_fails_the_tripwire(tmp_path):
    bad = _rehearse(tmp_path / "e4b", FRL_SMOKE_INSTALLED_E4B="f" * 40)
    assert "TRIPWIRE FAIL" in _exit_files(bad, 9)
    bad = _rehearse(tmp_path / "kernels", FRL_SMOKE_FAIL="kernels")
    assert "the kernels package imports" in (bad.w / "logs" / "tripwire.log").read_text()


def test_a_fetch_that_fails_once_is_retried_and_three_failures_are_10(tmp_path):
    run = _rehearse(tmp_path / "once", FRL_SMOKE_FETCH_FAILS="1", FRL_SMOKE_FAIL="bake")
    assert re.search(r"^mixtral: fetched .+ on attempt 2 of 3$", _exit_files(run, 31), re.M)
    bad = _rehearse(tmp_path / "thrice", FRL_SMOKE_FAIL="fetch")
    assert "mixtral: FETCH FAILED" in _exit_files(bad, 10) and _measured(bad) == []
    old = _rehearse(tmp_path / "brotli", FRL_SMOKE_FAIL="brotli")
    assert "mixtral: FETCH DEPS FAILED" in _exit_files(old, 10)


def test_the_box_codes_are_frls():
    script = (MNULL / "mnull_run_steps.sh").read_text()
    assert sorted({int(c) for c in re.findall(r"finish (\d+)", script)}) == [0, 9, 10, 11, 13, 31, 32]


def test_the_box_script_is_frls_but_for_the_listed_changes():
    """From ``set -uo pipefail`` to the process section, with FRL's names read as MNULL's, the script is FRL's but for
    the unset line and the tripwire's MNULL block (MNULL-PREREG.md, the box)."""
    import difflib

    def body(text):
        lines = text.splitlines()
        i = next(n for n, line in enumerate(lines) if line.startswith("set -uo pipefail"))
        j = next(n for n, line in enumerate(lines) if line.startswith("# proc <arm"))
        return lines[i:j]

    names = (("frl-arena", "mnull-arena"), ("frl fetch", "mnull fetch"), ("frl tripwire", "mnull tripwire"),
             ("] frl: ", "] mnull: "), ("FRL's step stage", "MNULL's step stage"))

    def norm(line):
        for a, b in names:
            line = line.replace(a, b)
        return line

    frl = [norm(line) for line in body((REPO / "bench" / "frl" / "frl_run_steps.sh").read_text())]
    ours = body((MNULL / "mnull_run_steps.sh").read_text())
    diff = [line for line in difflib.ndiff(frl, ours) if line[:1] in "+-"]
    removed = [line[2:] for line in diff if line.startswith("- ")]
    added = [line[2:] for line in diff if line.startswith("+ ")]
    assert removed == ["unset FRL_ROUTER E4B_HYBRID_TRAIN_GATHER"], removed
    assert added[0] == "unset FRL_ROUTER E4B_HYBRID_TRAIN_GATHER MNULL_ARM"
    assert added[1:4] == ["import mnull_null  # arm N, staged beside this script",
                          "import torch.optim.optimizer as opt_mod", "from pathlib import Path"]
    assert added[4].startswith("# MNULL: ") and added[-1].startswith("assert callable(getattr(opt_mod")
    assert len(added) == 12, added


# --------------------------------------------------------------------------- #
# the manifest
# --------------------------------------------------------------------------- #

def test_the_manifest_template_is_the_registrations_box():
    m = _manifest()
    env, _driver = _command()
    text = (MNULL / "MNULL-PREREG.md").read_text()
    assert m["run_id"] == "mnull-step-mixtral-l40s-1" and f"`{m['run_id']}` | L40S | 1.00 | 3.0 | 100 | **5.00**" in text
    assert m["preregistration"] == "experts4bit-qlora bench/mnull/MNULL-PREREG.md, at the launch commit"
    assert (m["gpu"], m["usd_per_hour"], m["wallclock_h"], m["download_gb"]) == ("L40S", 1.0, 3.0, 100)
    lr = m["lane_record"]
    assert lr["worst_usd"] == 5.0 == round(m["wallclock_h"] * m["usd_per_hour"]
                                           + m["download_gb"] * m["max_download_usd_per_gb"], 2)
    assert m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"]
    assert lr["min_disk_gb"] == 160 and lr["min_disk_gb"] <= m["vast_disk_gb"] - 20
    assert "heads" not in m and lr["launcher_head"] == "9c918090918e02c5eb20c43a65efb9006274568a"
    assert "heads" in lr["filled_at_launch"]
    assert m["image"] == "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel" and "E4B_SHA" not in env
    staged = env["TC1_EXTRA_STAGE"].split()
    assert len({Path(f).name for f in staged}) == len(staged), "tc1_drive copies flat"
    assert env["GNF4_SHA"] == fs.GNF4_PIN and env["TC1_RUNNER"] == "mnull_run_steps.sh"
    for g in m["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(), f"{g['path']} no longer holds {g['pattern']!r}"


if __name__ == "__main__":
    if sys.argv[1:2] != ["--box-python"]:
        sys.exit("this file is a pytest module; `--box-python ...` is the sandbox's interpreter")
    sys.exit(_box_python(sys.argv[2:]))
