# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RPF's kit (bench/rpf/, RPF-PREREG.md): the reducer's and the box script's self-tests, the staged pin, the family
table the runner and the reducer must share, the driver's refusals, the manifest templates, and the registered constants
the kit and the registration must agree on."""
import hashlib
import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RPF = REPO / "bench" / "rpf"
FAMILIES = ("olmoe", "mixtral")


def _module(name):
    spec = importlib.util.spec_from_file_location(name, RPF / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_reducer_self_test_passes():
    assert _module("rpf_reduce").self_test() == 0


def test_the_box_self_test_passes():
    pytest.importorskip("torch")
    assert _module("rpf_box").self_test() == 0


def test_staged_sha256_names_the_kit_files_byte_for_byte():
    seen = {}
    for line in (RPF / "staged.sha256").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        want, name = line.split()
        seen[name] = want
        assert hashlib.sha256((RPF / name).read_bytes()).hexdigest() == want, name
    assert set(seen) == {"rpf_run.sh", "rpf_box.py", "rpf_reduce.py", "rpf_tiny.py"}


def test_the_runner_the_reducer_and_the_fixture_share_one_family_table():
    run = (RPF / "rpf_run.sh").read_text()
    red = _module("rpf_reduce")
    tiny = (RPF / "rpf_tiny.py").read_text()
    assert set(red.FAMILIES) == set(FAMILIES)
    for fam, row in red.FAMILIES.items():
        hit = re.search(rf"^\s*{fam}\)\s+HF_MODEL=(\S+); HF_REV=(\S+); N_LAYERS=(\d+)$", run, re.M)
        assert hit, fam
        assert (hit.group(1), hit.group(2), int(hit.group(3))) == (row["model"], row["revision"], row["n"]), fam
        assert f'"{fam}": ("{row["model"]}", "{row["revision"]}")' in tiny, fam


def test_the_bars_are_the_registered_arithmetic():
    pre = (RPF / "RPF-PREREG.md").read_text()
    red = _module("rpf_reduce")
    amend2 = (RPF / "RPF-PREREG-AMENDMENT-2.md").read_text()
    assert "**[0.997, 1.003]**" in pre                                     # the registration's band, replaced by
    assert "**Self-pair band: [0.97, 1.03]**" in amend2 and (red.SELF_LO, red.SELF_HI) == (0.97, 1.03)   # Amendment 2's
    assert "≥ **2.50 ms** (OLMoE)" in pre and red.FAMILIES["olmoe"]["bar_ms"] == 2.50
    assert "≥ **5.06 ms**" in pre and red.FAMILIES["mixtral"]["bar_ms"] == 5.06
    assert "OLMoE [2.50, 10.12] ms" in pre and red.FAMILIES["olmoe"]["band_ms"] == (2.50, 10.12)
    assert "Mixtral [5.06, 20.43] ms" in pre and red.FAMILIES["mixtral"]["band_ms"] == (5.06, 20.43)
    for fam, removed in (("olmoe", 63), ("mixtral", 127)):
        n = red.FAMILIES[fam]["n"]
        assert n * red.ACCUM - 1 == removed and f"**{removed}**" in pre
        lo, pt, hi = (red.saved_ms(n, us) for us in red.US_PER_READ)
        assert f"{lo:.2f} ms" in pre and f"{pt:.2f} ms" in pre and f"{hi:.2f} ms" in pre, (fam, lo, pt, hi)
    assert "**≤ 16 MiB**" in pre and red.MEM_BAR_MIB == 16
    assert "**102**" in pre and "PREMISE_PASSED=102 " in (RPF / "rpf_run.sh").read_text()


def test_the_premise_count_is_rprs_92_plus_this_lanes_tests():
    src = (REPO / "tests" / "test_rpf_families.py").read_text()
    families, loops = 2, 2
    assert src.count("\ndef test_") == 3
    assert families + 2 * families * loops == 102 - 92


def test_the_registered_pins():
    pre = (RPF / "RPF-PREREG.md").read_text()
    run = (RPF / "rpf_run.sh").read_text()
    drive = (RPF / "rpf_drive.sh").read_text()
    gnf4 = "30adb1bfa76f95f9ce4a4c29734b8f36de907eca"
    data = "68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5"
    assert f"GNF4_SHA={gnf4}" in run and gnf4 in pre
    assert f"DATA_SHA={data}" in run and f"DATA_SHA={data}" in drive and data in pre
    assert "export CUBLAS_WORKSPACE_CONFIG=:4096:8" in run and "TORCH_WANT=2.8.0+cu128" in run
    for fam, row in _module("rpf_reduce").FAMILIES.items():
        assert f"`{row['model']}` @ `{row['revision']}`" in pre, fam
    box = _module("rpf_box") if importlib.util.find_spec("torch") else None
    if box is not None:
        red = _module("rpf_reduce")
        assert box.SPEED_TAGS == red.SPEED and box.PROBE_TAGS == red.PROBE and box.PROBE_STEPS == red.PROBE_STEPS
        assert (box.WARM, box.TIMED) == (red.WARM, red.TIMED_REG) and set(box.FAMILIES) == set(red.FAMILIES)


@pytest.mark.parametrize("family", FAMILIES)
def test_the_manifest_templates(family):
    m = json.loads((RPF / f"rpf_manifest_template_{family}.json").read_text())
    lr = m["lane_record"]
    assert m["preregistration"] == ("experts4bit-qlora bench/rpf/RPF-PREREG.md with Amendments 1 and 2 "
                                    "(bench/rpf/RPF-PREREG-AMENDMENT-{1,2}.md), at the launch commit")
    assert lr["started_box_cap"] == 3
    assert "heads" not in m and re.fullmatch(r"[0-9a-f]{40}", lr["launcher_head"])
    assert lr["family"] == family and lr["run_ids"] == [f"rpf-{family}-5090-{i}" for i in (1, 2, 3)]
    assert m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"]
    worst = m["usd_per_hour"] * m["wallclock_h"] + m["download_gb"] * m["max_download_usd_per_gb"]
    assert worst <= 6.0 and abs(worst - lr["worst_usd"]) < 0.005 and lr["lane_ceiling_usd"] == 10
    assert m["usd_per_hour"] <= 1.0 and m["gpu"] == "RTX 5090"
    assert [x["machine_id"] for x in m["exclude_vast_machines"]] == ["56838", "34917"]
    run = (RPF / "rpf_run.sh").read_text()
    hit = re.search(rf"^\s*{family}\).*\n\s*NEED_FETCH=\d+;\s*NEED_RUN=\d+; DISK_REG=(\d+);\s*RAM_REG=(\d+);", run, re.M)
    disk, ram = int(hit.group(1)), int(hit.group(2))
    assert lr["min_disk_gb"] == disk <= m["storage"] == m["vast_disk_gb"]
    assert m["ram"] > ram                      # the offer filter (GB) above the box's floor (GiB)
    for g in m["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(), g
    pre = (RPF / "RPF-PREREG.md").read_text()
    assert f"**{lr['worst_usd']:.2f} USD**" in pre
    amend = (RPF / "RPF-PREREG-AMENDMENT-1.md").read_text()
    assert f"`rpf-{family}-5090-1` to `-3`" in amend and f"`rpf-{family}-5090-r1` to `-r8`" not in pre


def test_the_two_readings_fit_the_lane_ceiling():
    worst = sum(json.loads((RPF / f"rpf_manifest_template_{f}.json").read_text())["lane_record"]["worst_usd"]
                for f in FAMILIES)
    assert worst <= 10 and abs(worst - 7.40) < 0.005


def _drive(env_extra, tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_RENT_", "RPF_", "E4B_SHA"))}
    env.update({"E4B_RENT_SSH_HOST": "h", "E4B_RENT_SSH_PORT": "1", "E4B_RENT_SSH_OPTS": "-o x=y",
                "E4B_RENT_RUN_DIR": str(tmp_path), "E4B_RENT_DEADLINE_EPOCH": "9999999999",
                "E4B_RENT_INSTANCE_ID": "i", "RPF_DRIVE_DRYRUN": "1"})
    env.update(env_extra)
    return subprocess.run(["bash", str(RPF / "rpf_drive.sh")], env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("run_id", ["rpf-olmoe-5090-4", "rpf-5090-1", "rpr-5090-1", "rpf-qwen3-5090-1",
                                    "rpf-olmoe-dry-1", "rpf-mixtral-5090-1x", "rpf-mixtral-l40s-1", "rpf-olmoe-5090-r9",
                                    "rpf-mixtral-5090-r0", "rpf-olmoe-5090-r1x"])
def test_the_driver_refuses_an_undeclared_run_id(tmp_path, run_id):
    r = _drive({"E4B_RENT_RUN_ID": run_id}, tmp_path)
    assert r.returncode == 78, (r.stdout, r.stderr)


def test_the_driver_refuses_a_family_that_is_not_the_run_ids(tmp_path):
    r = _drive({"E4B_RENT_RUN_ID": "rpf-olmoe-5090-1", "RPF_FAMILY": "mixtral"}, tmp_path)
    assert r.returncode == 78 and "is a olmoe run" in r.stdout, (r.stdout, r.stderr)


def test_the_driver_refuses_a_caller_e4b_sha(tmp_path):
    data = tmp_path / "data.json"
    data.write_text("[]")
    r = _drive({"E4B_RENT_RUN_ID": "rpf-mixtral-5090-1", "E4B_SHA": "a" * 40, "RPF_DATA": str(data)}, tmp_path)
    assert r.returncode == 78 and "derived from the launch tree" in r.stdout, (r.stdout, r.stderr)


@pytest.mark.parametrize("run_id", ["rpf-olmoe-5090-2", "rpf-mixtral-5090-1", "rpf-olmoe-5090-r1", "rpf-mixtral-5090-r8"])
def test_the_driver_passes_the_run_ids_family_to_the_box(tmp_path, run_id):
    family = run_id.split("-")[1]
    data = tmp_path / "data.json"
    data.write_text("[]")
    r = _drive({"E4B_RENT_RUN_ID": run_id, "RPF_DATA": str(data)}, tmp_path)
    if r.returncode == 78 and ("dirty" in r.stdout or "cannot read HEAD" in r.stdout):
        pytest.skip("no clean git checkout here: the driver refuses before it prints the plan (as designed)")
    assert r.returncode == 0 and f"RPF_FAMILY={family} " in r.stdout, (r.stdout, r.stderr)


@pytest.mark.parametrize("family", FAMILIES)
def test_the_guard_fits_with_the_boot_term(family):
    """bench/common/README.md, Guard fit and rule 5: (boot + fit) x 1.25 <= the registered guard, and the guard keeps at
    least 540 s (Vast's 420 s ssh wait plus 120 s of staging) beyond the fit's need."""
    run = (RPF / "rpf_run.sh").read_text()
    hit = re.search(rf"^\s*{family}\).*\n\s*NEED_FETCH=\d+;\s*NEED_RUN=(\d+);.*INSTALL_TO_GATE_S=(\d+);;", run, re.M)
    need_run, install = int(hit.group(1)), int(hit.group(2))
    assert "RESERVE=600\n" in run and "FIT_HEADROOM_PCT=125 " in run and "finish 41" in run
    fit = install + need_run + 600
    guard = json.loads((RPF / f"rpf_manifest_template_{family}.json").read_text())["wallclock_h"] * 3600
    boot = 420 + 120
    assert (boot + fit) * 125 / 100 <= guard and guard - fit * 125 // 100 >= boot, (family, fit, guard)
