# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RPR's kit (bench/rpr/, RPR-PREREG.md): the reducer's and the box script's self-tests, the staged pin, the driver's
refusals, the manifest template, and the registered constants the kit and the registration must agree on."""
import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RPR = REPO / "bench" / "rpr"


def _module(name):
    spec = importlib.util.spec_from_file_location(name, RPR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_reducer_self_test_passes():
    assert _module("rpr_reduce").self_test() == 0


def test_the_box_self_test_passes():
    pytest.importorskip("torch")
    assert _module("rpr_box").self_test() == 0


def test_staged_sha256_names_the_kit_files_byte_for_byte():
    seen = {}
    for line in (RPR / "staged.sha256").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        want, name = line.split()
        seen[name] = want
        assert hashlib.sha256((RPR / name).read_bytes()).hexdigest() == want, name
    assert set(seen) == {"rpr_run.sh", "rpr_box.py", "rpr_reduce.py", "rpr_tiny.py"}


def test_the_registration_and_the_kit_carry_the_same_bars():
    pre = (RPR / "RPR-PREREG.md").read_text()
    red = _module("rpr_reduce")
    assert "S_L ≥ **1.0029**" in pre and red.S_MIN == 1.0029
    assert "**[0.997, 1.003]**" in pre and (red.SELF_LO, red.SELF_HI) == (0.997, 1.003)
    assert "**[1.0029, 1.0120]**" in pre and (red.BAND_LO, red.BAND_HI) == (1.0029, 1.012)
    assert "**[1.0012, 1.0050]**" in pre and (red.A_BAND_LO, red.A_BAND_HI) == (1.0012, 1.005)
    assert "(**92**)" in pre and "PREMISE_PASSED=92 " in (RPR / "rpr_run.sh").read_text()
    assert "**≤ 16 MiB**" in pre and red.MEM_BAR_MIB == 16
    assert "**191**" in pre and "**188**" in pre and red.SYNC_DIFF == {"L": 191, "A": 188}
    run = (RPR / "rpr_run.sh").read_text()
    assert "GNF4_SHA=30adb1bfa76f95f9ce4a4c29734b8f36de907eca" in run and "30adb1bfa76f95f9ce4a4c29734b8f36de907eca" in pre
    assert "export CUBLAS_WORKSPACE_CONFIG=:4096:8" in run and "DISK_DEF=120" in run
    assert "68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5" in run
    assert "68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5" in pre
    box = _module("rpr_box") if importlib.util.find_spec("torch") else None
    if box is not None:
        assert box.SPEED_TAGS == red.SPEED and box.PROBE_TAGS == red.PROBE and box.PROBE_STEPS == red.PROBE_STEPS
        assert (box.WARM, box.TIMED) == (red.WARM, red.TIMED_REG)


def test_the_manifest_template():
    m = json.loads((RPR / "rpr_manifest_template.json").read_text())
    assert m["preregistration"] == "experts4bit-qlora bench/rpr/RPR-PREREG.md, at the launch commit"
    assert "heads" not in m and m["lane_record"]["launcher_head"] == "9c918090918e02c5eb20c43a65efb9006274568a"
    assert m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"]
    worst = m["usd_per_hour"] * m["wallclock_h"] + m["download_gb"] * m["max_download_usd_per_gb"]
    assert worst <= 4.0 and abs(worst - m["lane_record"]["worst_usd"]) < 0.005
    assert m["usd_per_hour"] <= 1.0 and m["gpu"] == "RTX 5090"
    assert m["lane_record"]["min_disk_gb"] == 120
    # host choices are private: the template names no provider, pin or exclusion (the launch manifest does)
    assert m["exclude_vast_machines"] == [] and m["provider"].startswith("__FILLED_AT_LAUNCH__")
    for g in m["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(), g


def _drive(env_extra, tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_RENT_", "RPR_", "E4B_SHA"))}
    env.update({"E4B_RENT_SSH_HOST": "h", "E4B_RENT_SSH_PORT": "1", "E4B_RENT_SSH_OPTS": "-o x=y",
                "E4B_RENT_RUN_DIR": str(tmp_path), "E4B_RENT_DEADLINE_EPOCH": "9999999999",
                "E4B_RENT_INSTANCE_ID": "i", "RPR_DRIVE_DRYRUN": "1"})
    env.update(env_extra)
    return subprocess.run(["bash", str(RPR / "rpr_drive.sh")], env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("run_id", ["rpr-5090-4", "p140-5090-1", "rpr-dry-1", "rpr-5090-1x"])
def test_the_driver_refuses_an_undeclared_run_id(tmp_path, run_id):
    r = _drive({"E4B_RENT_RUN_ID": run_id}, tmp_path)
    assert r.returncode == 78, (r.stdout, r.stderr)


def test_the_driver_refuses_a_caller_e4b_sha(tmp_path):
    data = tmp_path / "data.json"
    data.write_text("[]")
    r = _drive({"E4B_RENT_RUN_ID": "rpr-5090-1", "E4B_SHA": "a" * 40, "RPR_DATA": str(data)}, tmp_path)
    assert r.returncode == 78 and "derived from the launch tree" in r.stdout, (r.stdout, r.stderr)
