# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane LIN's kit, statically (bench/lin/LIN-PREREG.md, #2242): the manifest template, how tc1_drive.sh stages and starts
the box script, the house guards every new runner carries (tests/test_lane_guard_fit.py's pre-install fit check,
tests/test_fetch_no_links.py's rule 8, tests/test_drive_tail_codes.py's driver tail through tc1_drive.sh), and
lin_measure.py's pieces that need no model: the trainer variables it refuses, the package digest, the ``dW`` trace.

The box script itself runs, end to end in a sandbox, in tests/test_lin_measure_smoke.py.
"""
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LIN = REPO / "bench" / "lin"
RUNNER = LIN / "lin_run.sh"
BASH = shutil.which("bash") or "/bin/bash"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _manifest():
    return json.loads((LIN / "lin_manifest_template.json").read_text(encoding="utf-8"))


def _command():
    words = shlex.split(_manifest()["command"])
    env = dict(w.split("=", 1) for w in words if re.match(r"^[A-Z0-9_]+=", w))
    return env, [w for w in words if not re.match(r"^[A-Z0-9_]+=", w)]


def _const(name):
    m = re.search(rf"(?:^|;\s*){name}=([^;\s]+)", RUNNER.read_text(), re.M)
    assert m, name
    return m.group(1)


# --------------------------------------------------------------------------- #
# the manifest template
# --------------------------------------------------------------------------- #

def test_the_template_is_one_box_per_seed_with_the_card_left_open():
    m = _manifest()
    assert m["run_id"] == "__LIN_RUN_ID__" and m["gpu"] == "__LIN_CARD__"
    assert m["lane_record"]["card"].startswith("PLACEHOLDER: __LIN_CARD__ is fixed by an amendment")
    assert m["lane_record"]["status"] == "TEMPLATE_NO_PAID_GO" and "run_id" in m["lane_record"]["filled_at_launch"]
    assert "lin-s0-<card>-<n>, lin-s1-<card>-<n>, lin-s2-<card>-<n>" in m["lane_record"]["boxes"]
    assert m["work_id"] == "experts4bit-qlora#2242" and "bench/lin/LIN-PREREG.md" in m["preregistration"]
    for seed in (0, 1, 2):          # the box script reads every seed from a run id of that form
        assert re.fullmatch(r"lin-s[012]-.*", f"lin-s{seed}-5090-1")


def test_the_worst_case_is_the_rail_and_the_formula_other_templates_use():
    m, lr = _manifest(), _manifest()["lane_record"]
    worst = round(m["wallclock_h"] * m["usd_per_hour"] + m["download_gb"] * m["max_download_usd_per_gb"], 2)
    assert lr["worst_usd"] == worst <= lr["worst_usd_rail"] == 15, (worst, lr)
    assert f"{m['wallclock_h']} h x {m['usd_per_hour']:.2f} USD/h" in lr["worst_basis"]
    assert f"{m['download_gb']} GB x {m['max_download_usd_per_gb']} USD/GB download" in lr["worst_basis"]
    assert m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"]
    assert lr["min_disk_gb"] == int(_const("MIN_DISK_GB")) <= m["vast_disk_gb"] - 20
    assert m["ram"] == int(re.search(r"MIN_RAM_GB=(\d+)", RUNNER.read_text()).group(1))
    assert m["image"] == "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel" and _const("TORCH_WANT") == "2.8.0+cu128"
    assert lr["launcher_head"] == "9c918090918e02c5eb20c43a65efb9006274568a"


def test_machine_34917_is_excluded_as_rpx_and_rpf_exclude_it():
    excl = _manifest()["exclude_vast_machines"]
    assert [e["machine_id"] for e in excl] == ["34917"] and "xmb-5090-1" in excl[0]["reason"]
    assert "rpr-5090-2" in excl[0]["reason"]


def test_the_command_stages_the_kit_flat_and_starts_the_runner():
    env, driver = _command()
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"] and env["TC1_BOX"] == "A"
    staged = env["TC1_EXTRA_STAGE"].split()
    assert staged == ["bench/lin/lin_run.sh", "bench/lin/lin_measure.py", "bench/lin/lin_reduce.py"]
    assert len({Path(f).name for f in staged}) == len(staged), "tc1_drive copies flat"
    assert f"bench/lin/{env['TC1_RUNNER']}" in staged and env["TC1_RUNNER"] == "lin_run.sh"
    assert env["GNF4_SHA"] == _const("GNF4_PIN") == "30adb1bfa76f95f9ce4a4c29734b8f36de907eca"
    assert "E4B_SHA" not in env, "the driver derives the lane head from the launch tree"


def test_every_guard_pattern_is_in_its_file():
    for g in _manifest()["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(encoding="utf-8"), f"{g['path']}: {g['pattern']!r}"


def test_tc1_drive_stages_the_kit_and_starts_lin_run_with_the_run_id_and_no_lin_variable(tmp_path):
    if shutil.which("python3") is None:
        pytest.skip("tc1_drive.sh draws its nonce with python3")
    env, _ = _command()
    run_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path), **env,
               "E4B_RENT_SSH_HOST": "box.invalid", "E4B_RENT_SSH_PORT": "22", "E4B_RENT_SSH_OPTS": "-o x=y",
               "E4B_RENT_RUN_DIR": str(tmp_path / "run"), "E4B_RENT_RUN_ID": "lin-s1-5090-1",
               "E4B_RENT_DEADLINE_EPOCH": "2000000000", "E4B_RENT_INSTANCE_ID": "1", "E4B_SHA": "e4b0" * 10,
               "TC1_DRIVE_DRYRUN": "1", "LIN_REHEARSAL": "1", "LIN_REHEARSAL_STEPS": "4"}
    done = subprocess.run([BASH, "bench/tc1/tc1_drive.sh"], cwd=REPO, env=run_env, capture_output=True, text=True,
                          timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    line = done.stdout.strip().splitlines()[-1]
    stage = re.search(r"DRYRUN stage \[([^\]]*)\]", line).group(1).split()
    assert {"lin_run.sh", "lin_measure.py", "lin_reduce.py"} <= set(stage), stage
    start = line.split(" ; start: ", 1)[1].split(" ; poll ", 1)[0]
    assert start.endswith(" bash lin_run.sh") and "TC1_RUN_ID=lin-s1-5090-1" in start
    assert "TC1_DEADLINE_EPOCH=2000000000" in start and f"E4B_SHA={'e4b0' * 10}" in start
    assert f"GNF4_SHA={env['GNF4_SHA']}" in start and "LIN_" not in start, "a rented box never sees a LIN_* knob"


# --------------------------------------------------------------------------- #
# the house guards
# --------------------------------------------------------------------------- #

def test_the_runner_carries_the_pre_install_fit_check_and_reads_as_a_closed_script():
    sys.path.insert(0, str(REPO / "tests"))
    import test_lane_guard_fit as g
    text = RUNNER.read_text()
    assert re.search(r"^\s*can_run\(\)", text, re.M), "a runner that gates on time left"
    assert g._name(RUNNER) == "lin/lin" and g._name(RUNNER) not in g.LEGACY_UNFITTED
    assert RUNNER in g._gated_runners()
    assert g.fit_problems(text) == []
    assert (g._block_depth(text), g._brace_depth(text)) == (0, 0)
    fit = int(_const("INSTALL_TO_GATE_S")) + int(_const("NEED_PROC")) + int(_const("RESERVE"))
    assert fit * int(_const("FIT_HEADROOM_PCT")) // 100 <= _manifest()["wallclock_h"] * 3600
    assert int(_const("FIT_HEADROOM_PCT")) >= 125


def test_the_runner_fetches_no_links_and_reads_no_box_over_ssh():
    sys.path.insert(0, str(REPO / "tests"))
    import test_fetch_no_links as f
    assert f.offending(RUNNER.read_text()) == []
    assert not re.search(r"^\s*(?:rsync|scp|ssh)\s", RUNNER.read_text(), re.M)


def test_the_driver_tail_hands_the_box_codes_to_the_launcher():
    """The box runs under tc1_drive.sh, whose tail (bench/common/drive_tail.sh) passes 9 12 15 19 29 78 130 and the host
    codes, and maps every other non-zero to 26; rc 0 needs the nonce's TC1_SUCCESS marker, which lin_run.sh writes only on
    0. The host codes lin_run.sh emits are its genuine host refusals: 13 (disk) and 18 (CUDA unusable)."""
    tail = (REPO / "bench" / "tc1" / "tc1_drive.sh").read_text().rstrip().splitlines()[-1]
    assert tail == 'drive_finish "$RUN_DIR/tc1" "$NONCE" TC1 "9 12 15 19 29 78 130"'
    text = RUNNER.read_text()
    assert 'finish(){ local rc=$1; rm -rf "$SRC" "$OUTD"; printf \'%s\\n\' "$rc" > "TC1_EXIT_CODE.$NONCE"; ' \
           '[ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }' in text
    host = {int(c) for c in re.findall(r"finish (\d+)", text)} & {13, 14, 17, 18}
    assert host == {13, 18}
    for line in text.splitlines():
        if re.search(r"finish 13\b", line):
            assert "free on /root" in line
        if re.search(r"finish 18\b", line):
            assert "cuda=unusable" in line


def test_the_runner_never_runs_a_staged_script_before_the_fit_check():
    text = RUNNER.read_text()
    fit = text.index('[ "$LEFT" -ge "$FIT_NEED" ]')
    before = text[:fit]
    assert not re.search(r"\bpython3?\s+(?!-)\S+\.py\b", before) and "pip install" not in before


# --------------------------------------------------------------------------- #
# lin_measure.py's pieces that need no model
# --------------------------------------------------------------------------- #

@pytest.fixture
def lm():
    return _load("lin_measure_under_test", LIN / "lin_measure.py")


def test_the_registered_environment_and_arms(lm):
    assert lm.REGISTERED == {"LR": "2e-4", "STEPS": "200", "GRAD_ACCUM": "4", "SEQ": "192", "N_TRAIN": "2000",
                             "EVAL_EVERY": "50"}
    assert lm.DRAWS == ("normal", "fanin_uniform", "fanin_normal") and lm.RANKS == (2, 4, 8, 16) and lm.SEEDS == (0, 1, 2)
    assert lm.REVISION == "995ad96eacd98c81ed38be0c5b274b04031597b0" == _const("QWEN_REV")
    import experts4bit_qlora.lora as lora
    assert lora.LORA_INITS == lm.DRAWS
    env = lm.trainer_env("fanin_uniform", 4, 1, "/m/" + lm.REVISION, "/root/lin-adapters")
    assert env == {**lm.REGISTERED, "MODEL": "/m/" + lm.REVISION, "E4B_LORA_INIT": "fanin_uniform", "R": "4", "ALPHA": "8",
                   "SEED": "1", "OUT": "/root/lin-adapters"}


def test_every_variable_the_trainer_reads_is_set_by_the_arm_or_refused(lm):
    src = (REPO / "experts4bit_qlora" / "train.py").read_text()
    read = set(re.findall(r'os\.environ\.get\("([A-Z0-9_]+)"', src))
    assert len(read) >= 25
    uncovered = [v for v in sorted(read) if v not in lm.TRAINER_VARS and not v.startswith(lm.LEVER_PREFIXES)]
    assert not uncovered, uncovered
    bad = re.search(r"\^\((?:[A-Z0-9_]+\|)+[A-Z0-9_]+\)\$", RUNNER.read_text()).group(0)
    runner_vars = set(bad[2:-2].split("|"))
    assert set(lm.TRAINER_VARS) == runner_vars, set(lm.TRAINER_VARS) ^ runner_vars


def test_foreign_variables_are_refused_and_the_arms_own_are_not(lm):
    want = lm.trainer_env("normal", 2, 0, "/m/x", "/o")
    assert lm.foreign_env(want, {**want, "E4B_SHA": "a", "GNF4_SHA": "b", "HF_HUB_OFFLINE": "1"}) == []
    assert lm.foreign_env(want, {**want, "FAST_TRAIN": "1"}) == ["FAST_TRAIN"]
    assert lm.foreign_env(want, {**want, "E4B_LORA_INIT": "fanin_normal"}) == ["E4B_LORA_INIT"]
    assert lm.foreign_env(want, {**want, "E4B_CHUNKED_LM_LOSS": "0", "GNF4_TRAIN_GEMM": "x"}) == \
        ["E4B_CHUNKED_LM_LOSS", "GNF4_TRAIN_GEMM"]
    assert lm.foreign_env(want, {**want, "STEPS": "20"}) == ["STEPS"]


def test_the_arguments_must_name_a_registered_arm(lm, monkeypatch):
    monkeypatch.delenv("LIN_REHEARSAL", raising=False)
    ok = lm._parser().parse_args(["--draw", "normal", "--rank", "2", "--seed", "0", "--model", f"/h/{lm.REVISION}",
                                  "--revision", lm.REVISION, "--adapters", "/o", "--out", "receipts/lin_s0_r2_normal.json"])
    assert lm.check_args(ok) == []
    for change, why in ((("--draw", "kaiming"), "draw"), (("--rank", "32"), "rank"), (("--seed", "3"), "seed"),
                        (("--revision", "f" * 40), "revision"), (("--out", "receipts/x.json"), "must be named")):
        argv = ["--draw", "normal", "--rank", "2", "--seed", "0", "--model", f"/h/{lm.REVISION}", "--revision", lm.REVISION,
                "--adapters", "/o", "--out", "receipts/lin_s0_r2_normal.json"]
        argv[argv.index(change[0]) + 1] = change[1]
        assert any(why in w for w in lm.check_args(lm._parser().parse_args(argv))), change


def test_the_package_digest_reads_python_files_only_and_sees_one_changed_byte(lm, tmp_path):
    root = tmp_path / "pkg"
    (root / "sub" / "__pycache__").mkdir(parents=True)
    (root / "a.py").write_text("x = 1\n")
    (root / "sub" / "b.py").write_text("y = 2\n")
    (root / "sub" / "__pycache__" / "b.cpython-311.pyc").write_bytes(b"\0")
    (root / "notes.txt").write_text("not code\n")
    d1 = lm.files_digest(root)
    (root / "notes.txt").write_text("other\n")
    assert lm.files_digest(root) == d1 and d1[1] == 2
    (root / "sub" / "b.py").write_text("y = 3\n")
    assert lm.files_digest(root)[0] != d1[0]


def test_the_dw_trace_is_the_frobenius_norm_of_s_b_a(lm):
    """``trace((B^T B)(A A^T))`` per expert, pooled, is ``||s B A||_F^2`` summed over experts; the update record reads B's
    change against the copy taken before the step."""
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    E, r, d_in, d_out = 5, 3, 11, 7

    class Mod:
        scaling = 2.0
        gate_up_lora_A = torch.randn(E, r, d_in, generator=g, dtype=torch.float64)
        gate_up_lora_B = torch.randn(E, d_out, r, generator=g, dtype=torch.float64)
        down_lora_A = torch.randn(E, r, d_out, generator=g, dtype=torch.float64)
        down_lora_B = torch.randn(E, d_in, r, generator=g, dtype=torch.float64)

    rec = lm.Recorder.__new__(lm.Recorder)
    rec.torch, rec.experts = torch, [("layer0", Mod)]
    before = {p: [torch.zeros_like(getattr(Mod, f"{p}_lora_B"))] for p in lm.PROJ}
    rec.b_before = before
    out = rec._update(2, 1e-5)
    for p in lm.PROJ:
        A, B = getattr(Mod, f"{p}_lora_A"), getattr(Mod, f"{p}_lora_B")
        want = sum(float(torch.linalg.matrix_norm(2.0 * B[e] @ A[e]) ** 2) for e in range(E))
        assert math.isclose(out["delta_w"][p]["sum_sq"], want, rel_tol=1e-12)
        assert math.isclose(out["b_update"][p]["rms"], float(B.square().mean().sqrt()), rel_tol=1e-12)
        assert out["b_update"][p]["n"] == B.numel()
    assert out["step"] == 2 and rec.b_before is None


def test_the_trainers_evaluations_are_keyed_by_the_step_they_follow(lm):
    calls = [[0, 3.0], [50, 2.5], [100, 2.4], [150, 2.3], [200, 2.2], [200, 2.2]]
    at, after = lm.split_evals(calls, True)
    assert at == {"0": 3.0, "50": 2.5, "100": 2.4, "150": 2.3, "200": 2.2} and after == 2.2
    at, after = lm.split_evals(calls[:3], False)
    assert at == {"0": 3.0, "50": 2.5, "100": 2.4} and after is None


def test_non_finite_numbers_are_written_as_strings(lm):
    doc = lm.clean({"a": float("nan"), "b": [float("inf"), -float("inf"), 1.5], "c": {"d": None}})
    assert json.dumps(doc, allow_nan=False) == '{"a": "nan", "b": ["inf", "-inf", 1.5], "c": {"d": null}}'
