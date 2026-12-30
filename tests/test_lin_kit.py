# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane LIN's kit, statically (bench/lin/LIN-PREREG.md and its Amendments 1 to 3, #2242): the manifest template and the
pre-flight's manifest, how tc1_drive.sh stages and starts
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


MANIFESTS = {"main": "lin_manifest_template.json", "pre": "lin_preflight_manifest.json"}


def _manifest(which="main"):
    return json.loads((LIN / MANIFESTS[which]).read_text(encoding="utf-8"))


def _command(which="main"):
    words = shlex.split(_manifest(which)["command"])
    env = dict(w.split("=", 1) for w in words if re.match(r"^[A-Z0-9_]+=", w))
    return env, [w for w in words if not re.match(r"^[A-Z0-9_]+=", w)]


def _const(name):
    m = re.search(rf"(?:^|;\s*){name}=([^;\s]+)", RUNNER.read_text(), re.M)
    assert m, name
    return m.group(1)


# --------------------------------------------------------------------------- #
# the manifest template
# --------------------------------------------------------------------------- #

def test_the_template_is_an_h100_nvl_box_named_by_the_plan():
    m = _manifest()
    assert m["run_id"] == "__LIN_RUN_ID__" and m["gpu"] == "H100 NVL" and "section 1" in m["lane_record"]["card"]
    assert m["lane_record"]["status"] == "TEMPLATE_NO_PAID_GO"
    assert {"run_id (lin_plan.py)", "wallclock_h (lin_plan.py's deadline for the box, at most 3.8 h)"} <= \
        set(m["lane_record"]["filled_at_launch"])
    for form in ("lin-s<seed>-h100nvl-<n>", "lin-s<seed>-r24-h100nvl-<n>", "lin-s<seed>-r816-h100nvl-<n>",
                 "lin-s<seed>-r2-h100nvl-<n>, -r4-, -r8- and -r16-", "TWELVE", "STOP", "total worst case"):
        assert form in m["lane_record"]["plan"]
    assert m["work_id"] == "experts4bit-qlora#2242" and "LIN-PREREG-AMENDMENT-{1,2,3}.md" in m["preregistration"]
    assert "FAST_TRAIN=1" in m["hypothesis"] and "fused expert path" in m["hypothesis"]


def test_the_pre_flight_manifest_is_one_process_on_the_same_card():
    m, main = _manifest("pre"), _manifest()
    assert m["run_id"] == "lin-pre-2" and m["gpu"] == "H100 NVL" == main["gpu"]
    assert "LIN-PREREG-AMENDMENT-{1,2,3}.md" in m["preregistration"] and "LIN-PREREG-AMENDMENT-3.md, section 8" in m["hypothesis"]
    assert "FAST_TRAIN=1" in m["hypothesis"] and "fused expert path" in m["hypothesis"]
    assert m["exclude_vast_machines"] == main["exclude_vast_machines"] and m["image"] == main["image"]
    env, driver = _command("pre")
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"] and env["TC1_RUNNER"] == "lin_run.sh"
    assert env["TC1_EXTRA_STAGE"].split() == ["bench/lin/lin_run.sh", "bench/lin/lin_measure.py",
                                              "bench/lin/lin_reduce.py", "bench/lin/lin_plan.py"]
    assert "STEPS 20, EVAL_EVERY 10" in m["hypothesis"] and "read for no prediction" in m["hypothesis"]


@pytest.mark.parametrize("which", sorted(MANIFESTS))
def test_the_worst_case_follows_the_formula_other_templates_use(which):
    m = _manifest(which)
    lr = m["lane_record"]
    worst = round(m["wallclock_h"] * m["usd_per_hour"] + m["download_gb"] * m["max_download_usd_per_gb"], 2)
    assert lr["worst_usd"] == worst <= lr["worst_usd_rail"] == 15, (worst, lr)
    assert m["usd_per_hour"] == 3.5, "the house H100 NVL rate (bench/frl/manifests/frl-step-mixtral-h100nvl-1.json)"
    assert f"{m['wallclock_h']} h x {m['usd_per_hour']:.2f} USD/h" in lr["worst_basis"]
    assert f"{m['download_gb']} GB x {m['max_download_usd_per_gb']} USD/GB download" in lr["worst_basis"]
    assert m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"]
    assert lr["min_disk_gb"] == int(_const("MIN_DISK_GB")) <= m["vast_disk_gb"] - 20
    assert m["ram"] == int(re.search(r"MIN_RAM_GB=(\d+)", RUNNER.read_text()).group(1))
    assert m["image"] == "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel" and _const("TORCH_WANT") == "2.8.0+cu128"
    assert lr["launcher_head"] == "9c918090918e02c5eb20c43a65efb9006274568a"


def test_the_main_box_wallclock_is_the_most_the_rail_allows():
    m = _manifest()
    rail = (15 - m["download_gb"] * m["max_download_usd_per_gb"]) / m["usd_per_hour"]
    assert m["wallclock_h"] <= rail < m["wallclock_h"] + 0.1 and m["wallclock_h"] < 6


def test_the_pre_flight_is_within_amendment_3s_eight_dollars():
    m = _manifest("pre")
    lr = m["lane_record"]
    assert lr["amendment_worst_usd_cap"] == 8 and lr["within_amendment_cap"] is (lr["worst_usd"] <= 8) is True
    assert lr["amendment_worst_usd_cap_source"] == "LIN-PREREG-AMENDMENT-3.md, section 8" and lr["worst_usd"] == 7.9
    assert "8 USD in total" in (LIN / "LIN-PREREG-AMENDMENT-3.md").read_text()
    fit_h = (int(_const("INSTALL_TO_GATE_S")) + int(_const("NEED_PROC")) + int(_const("RESERVE"))) \
        * int(_const("FIT_HEADROOM_PCT")) / 100 / 3600
    assert fit_h <= m["wallclock_h"] < fit_h + 0.1, "the shortest deadline the box's own guard fit accepts"
    assert m["download_gb"] * m["max_download_usd_per_gb"] + fit_h * m["usd_per_hour"] > 3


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
    for g in _manifest()["guards"] + _manifest("pre")["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(encoding="utf-8"), f"{g['path']}: {g['pattern']!r}"
        assert "\n" not in g["pattern"] and g["pattern"].strip(), "the launcher greps each pattern with grep -F, one line"
    for which in MANIFESTS:                              # Amendment 3: each manifest guards the fused path's pieces
        pats = {g["pattern"] for g in _manifest(which)["guards"]}
        assert {"export FAST_TRAIN=1", 'PATH_ENV = {"FAST_TRAIN": "1"}', "def fused_path_problems(path):",
                "n_fast = enable_fast_train(model, dgrad=True, absmax_dq=False)"} <= pats, which


@pytest.mark.parametrize("which,run_id", [("main", "lin-s1-r816-h100nvl-1"), ("pre", "lin-pre-1")])
def test_tc1_drive_stages_the_kit_and_starts_lin_run_with_the_run_id_and_no_lin_variable(tmp_path, which, run_id):
    if shutil.which("python3") is None:
        pytest.skip("tc1_drive.sh draws its nonce with python3")
    env, _ = _command(which)
    run_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path), **env,
               "E4B_RENT_SSH_HOST": "box.invalid", "E4B_RENT_SSH_PORT": "22", "E4B_RENT_SSH_OPTS": "-o x=y",
               "E4B_RENT_RUN_DIR": str(tmp_path / "run"), "E4B_RENT_RUN_ID": run_id,
               "E4B_RENT_DEADLINE_EPOCH": "2000000000", "E4B_RENT_INSTANCE_ID": "1", "E4B_SHA": "e4b0" * 10,
               "TC1_DRIVE_DRYRUN": "1", "LIN_REHEARSAL": "1", "LIN_REHEARSAL_STEPS": "4"}
    done = subprocess.run([BASH, "bench/tc1/tc1_drive.sh"], cwd=REPO, env=run_env, capture_output=True, text=True,
                          timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    line = done.stdout.strip().splitlines()[-1]
    stage = re.search(r"DRYRUN stage \[([^\]]*)\]", line).group(1).split()
    assert {"lin_run.sh", "lin_measure.py", "lin_reduce.py"} <= set(stage), stage
    assert ("lin_plan.py" in stage) is (which == "pre")
    start = line.split(" ; start: ", 1)[1].split(" ; poll ", 1)[0]
    assert start.endswith(" bash lin_run.sh") and f"TC1_RUN_ID={run_id}" in start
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
    assert lm.PATH_ENV == {"FAST_TRAIN": "1"}, "Amendment 3, section 2: every arm on the fused expert path"
    assert env == {**lm.REGISTERED, "FAST_TRAIN": "1", "MODEL": "/m/" + lm.REVISION, "E4B_LORA_INIT": "fanin_uniform",
                   "R": "4", "ALPHA": "8", "SEED": "1", "OUT": "/root/lin-adapters"}
    red = _load("lin_reduce_for_env", LIN / "lin_reduce.py")
    assert red.PATH_ENV == lm.PATH_ENV and red.SCHEMA == lm.SCHEMA and red.PREFLIGHT_SCHEMA == lm.PREFLIGHT_SCHEMA


# Trainer variables newer than lane LIN. Its boxes ran before these existed, and its kit is pinned by their receipts, so the
# kit neither sets nor refuses them. A new run of this kit on a later package needs an amendment that does.
AFTER_LIN = {"SAVE_EVERY", "RESUME_FROM", "SORT_ROWS", "EVAL_TOKENS"}


def test_every_variable_the_trainer_reads_is_set_by_the_arm_or_refused(lm):
    src = (REPO / "experts4bit_qlora" / "train.py").read_text()
    read = set(re.findall(r'os\.environ\.get\("([A-Z0-9_]+)"', src))
    assert len(read) >= 25
    assert AFTER_LIN <= read and not AFTER_LIN & set(lm.TRAINER_VARS), "a name the trainer no longer reads, or the kit covers"
    uncovered = [v for v in sorted(read - AFTER_LIN) if v not in lm.TRAINER_VARS and not v.startswith(lm.LEVER_PREFIXES)]
    assert not uncovered, uncovered
    bad = re.search(r"\^\((?:[A-Z0-9_]+\|)+[A-Z0-9_]+\)\$", RUNNER.read_text()).group(0)
    runner_vars = set(bad[2:-2].split("|"))
    assert set(lm.TRAINER_VARS) == runner_vars, set(lm.TRAINER_VARS) ^ runner_vars


def test_foreign_variables_are_refused_and_the_arms_own_are_not(lm):
    want = lm.trainer_env("normal", 2, 0, "/m/x", "/o")
    assert lm.foreign_env(want, {**want, "E4B_SHA": "a", "GNF4_SHA": "b", "HF_HUB_OFFLINE": "1"}) == []
    assert lm.foreign_env(want, {**want, "FAST_TRAIN": "1"}) == [], "the box's own FAST_TRAIN=1 (Amendment 3)"
    assert lm.foreign_env(want, {**want, "FAST_TRAIN": "0"}) == ["FAST_TRAIN"]
    assert lm.foreign_env(want, {k: v for k, v in want.items() if k != "FAST_TRAIN"}) == [], "lin_measure sets it"
    assert lm.foreign_env(want, {**want, "E4B_BACKWARD_PREFETCH": "0", "E4B_BACKWARD_INDEX_CACHE": "1"}) == \
        ["E4B_BACKWARD_INDEX_CACHE", "E4B_BACKWARD_PREFETCH"]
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


def test_the_runner_sets_fast_train_after_the_lever_check_and_before_the_tripwire():
    """Amendment 3, section 7: ``export FAST_TRAIN=1`` once, after the check that refuses it set from outside and before
    the tripwire, which asserts the trainer reads it, the fused block, the kernel's dgrad entry and the 0.60.0 defaults off."""
    text = RUNNER.read_text()
    assert text.count("\nexport FAST_TRAIN=1\n") == 1 and len(re.findall(r"\bFAST_TRAIN=[^$1]", text.split("PYT")[0])) == 0
    assert text.index('[ -z "$BAD" ] || {') < text.index("export FAST_TRAIN=1") < text.index("# lin: tripwire")
    trip = text[text.index("# lin: tripwire"):text.index("\nPYT\n")]
    for needle in ('assert os.environ.get("FAST_TRAIN") == "1"',
                   "assert (train.FAST_TRAIN, train.LAYER_MAJOR, train.OFFLOAD_EXPERTS) == (True, False, False)",
                   "'n_fast = enable_fast_train(model, dgrad=True, absmax_dq=False)'",
                   'assert "dgrad_kernel" in inspect.signature(nf4_qlora.fused_grouped_lora).parameters',
                   "assert fast._dgrad_supported()", "assert fast.fast_available()",
                   "assert offload.backward_prefetch_requested() is False",
                   'assert index_cache.mode() == "default" and index_cache.HELD["ng"] is None', '"fused_path": fused_path'):
        assert needle in trip, needle
    assert trip.index("assert (train.FAST_TRAIN") < trip.index('Path("launch.json").write_text(')
    src = (REPO / "experts4bit_qlora" / "train.py").read_text()
    assert src.count("n_fast = enable_fast_train(model, dgrad=True, absmax_dq=False)") == 1


def test_the_run_id_names_the_box():
    """Amendment 2, section 2: three boxes (every rank), six (ranks {2, 4} and {8, 16}), twelve (one rank each), or the
    pre-flight; tc1_drive forwards no LIN_* variable, so the run id carries the rank set."""
    text = RUNNER.read_text()
    block = text[text.index('case "$RUN_ID" in'):text.index("esac", text.index('case "$RUN_ID" in'))]
    for line in ('lin-pre-[0-9]*) PREFLIGHT=1; SEED=0; RANKS=16;;', 'lin-s[012]-r24-*)', 'RANKS="2 4";;',
                 'lin-s[012]-r816-*)', 'RANKS="8 16";;',
                 'lin-s[012]-r2-*|lin-s[012]-r4-*|lin-s[012]-r8-*|lin-s[012]-r16-*)', 'RANKS=${RUN_ID#lin-s?-r}'):
        assert line in block, line
    for token in ("r24-*)", "r816-*)", "r16-*)", "r[0-9]*)"):
        assert block.index(token) < block.index("lin-s[012]-*)"), token
    assert block.index("r16-*)") < block.index("lin-s[012]-r[0-9]*)"), "the one-rank ids before the refusal"


def test_the_pre_flight_arm_and_its_receipt(lm, monkeypatch):
    monkeypatch.delenv("LIN_REHEARSAL", raising=False)
    env = lm.trainer_env("normal", 16, 0, "/m/" + lm.REVISION, "/o", preflight=True)
    assert env["STEPS"] == "20" and env["EVAL_EVERY"] == "10" and env["R"] == "16" and env["LR"] == "2e-4"
    base = ["--preflight", "--model", f"/h/{lm.REVISION}", "--revision", lm.REVISION, "--adapters", "/o"]
    ok = lm._parser().parse_args(base + ["--draw", "normal", "--rank", "16", "--seed", "0",
                                         "--out", "receipts/lin_pre_s0_r16_normal.json"])
    assert lm.check_args(ok) == []
    bad = lm._parser().parse_args(base + ["--draw", "normal", "--rank", "2", "--seed", "0",
                                          "--out", "receipts/lin_pre_s0_r2_normal.json"])
    assert any("pre-flight is the arm" in w for w in lm.check_args(bad))
    plain = lm._parser().parse_args(base[1:] + ["--draw", "normal", "--rank", "16", "--seed", "0",
                                                "--out", "receipts/lin_pre_s0_r16_normal.json"])
    assert any("must be named lin_s0_r16_normal.json" in w for w in lm.check_args(plain))


def test_the_clip_factors_at_steps_1_and_2(lm):
    assert lm.clip_factor(0.5, 1.0) == 1.0 and lm.clip_factor(1.0, 1.0) == 1.0 and lm.clip_factor(4.0, 1.0) == 0.25
    assert lm.clip_factor(None, 1.0) is None and math.isnan(lm.clip_factor(float("nan"), 1.0))
    blk = lm.clip_record({"1": {"norm": 2.0, "max_norm": 1.0, "a": 0.5}, "2": {"norm": 2.5, "max_norm": 1.0, "a": 0.4}})
    assert math.isclose(blk["k"], 1.25) and blk["1"]["a"] == 0.5
    assert lm.clip_record({})["k"] is None
    red = _load("lin_reduce_for_kit", LIN / "lin_reduce.py")
    assert math.isclose(red.clip_k({"clip": blk}), blk["k"]), "the reducer reads the k lin_measure writes"


def test_the_time_split_partitions_the_process(lm, monkeypatch):
    rec = lm.Recorder.__new__(lm.Recorder)
    rec.steps = [{"wall_s": 2.0}, {"wall_s": 3.0}, {"wall_s": None}]
    rec.eval_walls = [1.0, 1.5]
    monkeypatch.setenv("LIN_BOX_STARTED", "1000")
    t = lm.timing(rec, 20.0, 1600.0)
    assert (t["steps_s"], t["step_mean_s"], t["evals_s"], t["eval_mean_s"], t["load_s"]) == (5.0, 2.5, 2.5, 1.25, 12.5)
    assert t["box_setup_s"] == 600.0 and t["evals"] == 2
