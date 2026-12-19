# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RDH's kit (bench/rdh/, RDH-PREREG.md, #2278): the reducer's and the box script's self-tests, the staged pin, the
borrowed pieces (P235's release proof byte-identical, its provenance check by named substitution), the driver's
refusals, the manifest template, and the registered constants the kit and the registration must agree on."""
import hashlib
import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RDH = REPO / "bench" / "rdh"
PRE = (RDH / "RDH-PREREG.md").read_text()


def _module(name):
    spec = importlib.util.spec_from_file_location(f"rdh_{name}", RDH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_reducer_self_test_passes():
    assert _module("rdh_reduce").self_test() == 0


def test_the_box_self_test_passes():
    assert _module("rdh_box").self_test() == 0


def test_staged_sha256_names_the_kit_files_byte_for_byte():
    seen = {}
    for line in (RDH / "staged.sha256").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        want, name = line.split()
        seen[name] = want
        src = REPO / "bench" / "p140" / name if name == "p140_box.py" else RDH / name
        assert hashlib.sha256(src.read_bytes()).hexdigest() == want, name
    assert set(seen) == {"rdh_run.sh", "rdh_venv.sh", "rdh_box.py", "rdh_reduce.py", "provenance.py", "release_proof.py",
                         "p140_box.py"}


def test_the_release_proof_is_p235s_byte_for_byte():
    a, b = (RDH / "release_proof.py").read_bytes(), (REPO / "bench" / "p235" / "release_proof.py").read_bytes()
    assert a == b and hashlib.sha256(a).hexdigest() == "aff3fc80db8d35bbf94a9aaeed125c9d424cfe93bf16eb0e6868b6f9d03f13e0"
    assert "aff3fc80db8d35bbf94a9aaeed125c9d424cfe93bf16eb0e6868b6f9d03f13e0" in PRE


def test_provenance_keeps_p235s_checks_with_rdhs_pins(monkeypatch):
    mine, theirs = (RDH / "provenance.py").read_text(), (REPO / "bench" / "p235" / "provenance.py").read_text()
    body = lambda t: t[t.index("def _find"):]                                     # noqa: E731
    assert body(mine) == body(theirs)                                             # the checks, unchanged
    prov = _module("provenance")
    monkeypatch.delenv("RDH_NEW_VERSION", raising=False)
    assert prov.registered("experts4bit-qlora", "0.58.1") and not prov.registered("experts4bit-qlora", "0.59.0")
    monkeypatch.setenv("RDH_NEW_VERSION", "0.59.0")
    assert prov.registered("experts4bit-qlora", "0.59.0") and prov.registered("grouped-nf4-gemm", "0.51.0")
    assert not prov.registered("grouped-nf4-gemm", "0.50.0") and not prov.registered("vllm", "0.32.0")
    assert prov.check([("experts4bit-qlora", "0.57.0")])[1] == ["experts4bit-qlora==0.57.0 is not a registered pin"]


def test_the_registration_and_the_kit_carry_the_same_constants():
    red, box = _module("rdh_reduce"), _module("rdh_box")
    run, venv = (RDH / "rdh_run.sh").read_text(), (RDH / "rdh_venv.sh").read_text()
    drive = (RDH / "rdh_drive.sh").read_text()
    assert "All ten inside **[0.97, 1.03]**" in PRE and (red.SELF_LO, red.SELF_HI) == (0.97, 1.03)
    assert "**SAME** iff both `S_X,h` are in [0.97, 1.03]" in PRE and (red.SAME_LO, red.SAME_HI) == (0.97, 1.03)
    for arm, (lo, hi) in red.BANDS.items():
        if arm != "B":
            assert f"**[{lo:.3f}, {hi:.3f}]**" in PRE, arm
    assert "B's band is [0.97, 1.03]" in PRE and red.BANDS["B"] == (0.97, 1.03)
    assert "`A N N A N A A N`" in PRE and box.SEGMENTS == red.SEGMENTS == tuple("ANNANAAN")
    assert 'SEGMENTS="A N N A N A A N"' in run
    assert "segment 4 over segment\n   1 and segment 7 over segment 6" in PRE and red.SELF_PAIRS[:2] == [("A", 4, 1), ("A", 7, 6)]
    assert "segment 3 over segment 2 and segment 8 over segment 5" in PRE
    assert {(a, b) for x, a, b in red.SELF_PAIRS if x != "A"} == {(3, 2), (8, 5)}
    assert "**14 training steps** (steps 0-1\n  warm, 2-13 timed)" in PRE and (box.STEPS, box.WARM, box.TIMED) == (14, 2, 12)
    assert (red.STEPS, red.WARM, red.TIMED, red.PRES) == (14, 2, 12, 4) and box.PRES == 4
    assert box.ROWS == red.ROWS and "rows `0 1 3 2`, `1 2 0 3`, `2 3 1 0`, `3 0 2 1`" in PRE
    assert box.CONFIG == {"A": (None, None), "B": (1, False), "C": (4, False), "D": (4, True), "E": (1, True)}
    assert red.N_LAYERS == 48 and "B `built` 384" in PRE and "E 192, 192, 192, 1; C 96, 0, 0, 0; D 48, 48, 48, 1" in PRE
    for sha in ("325fd8727b8191c8e53e45d0bc322720a090d2c5a780fa2f34e7681a9760000a",
                "1bf4906dea6e577e60afb434a9431f9750a8ed47e920c9f0e48471b732586d8d",
                "605d21e67958fa94d5e73fc3a95ffcb5c8eae02d", "68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5"):
        assert sha in PRE, sha
    assert f"OLD_WHEEL_SHA256={red.OLD_WHEEL_SHA256}" in run and "OLD_TAG_COMMIT=605d21e67958fa94d5e73fc3a95ffcb5c8eae02d" in run
    assert f"GNF4_WHEEL_SHA256={red.GNF4_WHEEL_SHA256}" in venv and red.GNF4_VERSION == "0.51.0"
    assert "DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5" in run
    assert "DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5" in drive
    assert "TORCH_WANT=2.8.0+cu128" in run and red.PINS == {"torch": "2.8.0+cu128", "transformers": "5.18.0",
                                                             "bitsandbytes": "0.50.2"}
    assert '"transformers==5.18.0"' in venv and '"bitsandbytes==0.50.2"' in venv and "--no-compile" in venv
    assert "MIN_DISK_GB=120; MIN_RAM_GB=64" in run
    assert '[ "$RDH_NEW_VERSION" = 0.59.0 ]' in drive and "must be `0.59.0` for a reading" in PRE


def test_the_guard_fit_matches_the_registration():
    run = (RDH / "rdh_run.sh").read_text()
    get = lambda k: int(re.search(rf"^{k}=(\d+)", run, re.M).group(1))           # noqa: E731
    fit = get("INSTALL_TO_GATE_S") + get("NEED_RUN") + get("RESERVE")
    assert (get("INSTALL_TO_GATE_S"), get("NEED_RUN"), get("RESERVE"), get("FIT_HEADROOM_PCT")) == (3000, 3000, 600, 125)
    assert fit == 6600 and "FIT = 6,600 s, x 1.25 = 8,250 s" in PRE
    assert (300 + fit) * 1.25 <= 2.5 * 3600 and "(300 + 6,600) x 1.25 = 8,625 s" in PRE
    assert "NEED_SEG=450" in run and "`can_run 450`" in PRE


def test_the_manifest_template():
    m = json.loads((RDH / "rdh_manifest_template.json").read_text())
    assert m["preregistration"] == "experts4bit-qlora bench/rdh/RDH-PREREG.md, at the launch commit"
    assert m["work_id"] == "experts4bit-qlora#2278" and "#2278" in PRE
    assert "heads" not in m and re.fullmatch(r"[0-9a-f]{40}", m["lane_record"]["launcher_head"])
    assert m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"]
    worst = m["usd_per_hour"] * m["wallclock_h"] + m["download_gb"] * m["max_download_usd_per_gb"]
    assert worst <= 6.0 and abs(worst - m["lane_record"]["worst_usd"]) < 0.005
    assert f"**Worst case: {worst:.2f} USD**" in PRE
    assert m["usd_per_hour"] <= 1.0 and m["gpu"] == "RTX 5090" and m["wallclock_h"] == 2.5
    assert m["lane_record"]["min_disk_gb"] == 120
    # host choices are private: the template names no provider, pin or exclusion (the launch manifest does)
    assert m["exclude_vast_machines"] == [] and m["provider"].startswith("__FILLED_AT_LAUNCH__")
    assert "machines **56838** and **34917** excluded" in PRE
    assert m["command"].startswith("RDH_NEW_VERSION=0.59.0 ") and m["command"].endswith("bash bench/rdh/rdh_drive.sh")
    for g in m["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(), g


def _drive(env_extra, tmp_path):
    data = tmp_path / "data.json"
    data.write_text("[]")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_RENT_", "RDH_", "E4B_SHA"))}
    env["RDH_DATA"] = str(data)
    env.update({"E4B_RENT_SSH_HOST": "h", "E4B_RENT_SSH_PORT": "1", "E4B_RENT_SSH_OPTS": "-o x=y",
                "E4B_RENT_RUN_DIR": str(tmp_path), "E4B_RENT_DEADLINE_EPOCH": "9999999999",
                "E4B_RENT_INSTANCE_ID": "i", "RDH_DRIVE_DRYRUN": "1", "E4B_RENT_RUN_ID": "rdh-5090-1",
                "RDH_NEW_VERSION": "0.59.0", "RDH_NEW_WHEEL_SHA256": "a" * 64, "RDH_NEW_TAG_COMMIT": "b" * 40})
    env.update(env_extra)
    return subprocess.run(["bash", str(RDH / "rdh_drive.sh")], env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("run_id", ["rdh-5090-4", "rpx-5090-1", "p140-5090-1", "rdh-dry-1", "rdh-5090-1x"])
def test_the_driver_refuses_an_undeclared_run_id(tmp_path, run_id):
    r = _drive({"E4B_RENT_RUN_ID": run_id}, tmp_path)
    assert r.returncode == 78 and "not declared" in r.stdout, (r.stdout, r.stderr)


@pytest.mark.parametrize("extra,why", [
    ({"RDH_NEW_VERSION": "0.58.0"}, "a reading of RDH reads 0.59.0"),
    ({"RDH_NEW_VERSION": ""}, "a reading of RDH reads 0.59.0"),
    ({"RDH_NEW_WHEEL_SHA256": "A" * 64}, "not lowercase hex"),
    ({"RDH_NEW_WHEEL_SHA256": "a" * 63}, "not 64 characters"),
    ({"RDH_NEW_TAG_COMMIT": "b" * 39}, "not 40 characters"),
    ({"RDH_NEW_TAG_COMMIT": "__FILLED_AT_LAUNCH_FROM_THE_V0.59.0_TAG__"}, "not lowercase hex"),
])
def test_the_driver_refuses_a_bad_launch_parameter(tmp_path, extra, why):
    r = _drive(extra, tmp_path)
    assert r.returncode == 78 and why in r.stdout, (r.stdout, r.stderr)


def test_the_driver_refuses_a_caller_e4b_sha(tmp_path):
    r = _drive({"E4B_SHA": "a" * 40}, tmp_path)
    assert r.returncode == 78 and "derived from the launch tree" in r.stdout, (r.stdout, r.stderr)


def test_the_driver_forwards_the_launch_parameters(tmp_path):
    st = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True, check=False)
    if st.returncode != 0 or st.stdout.strip():
        pytest.skip("the driver refuses a dirty or unreadable tree; this case runs on a clean checkout (CI)")
    r = _drive({}, tmp_path)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "RDH_NEW_VERSION=0.59.0" in r.stdout and f"RDH_NEW_WHEEL_SHA256={'a' * 64}" in r.stdout
    assert f"RDH_NEW_TAG_COMMIT={'b' * 40}" in r.stdout and "bash rdh_run.sh" in r.stdout


def test_the_runner_refuses_a_set_lever_before_anything_else(tmp_path):
    """The runner's own refusals that need no GPU: a missing launch parameter and a lever variable."""
    base = {"PATH": os.environ["PATH"], "RDH_HOME": str(tmp_path), "RDH_RUN_NONCE": "n" * 8, "RDH_RUN_ID": "rdh-5090-1",
            "RDH_DEADLINE_EPOCH": "9999999999", "RDH_INSTANCE_ID": "i", "E4B_SHA": "c" * 40, "RDH_NEW_VERSION": "0.59.0",
            "RDH_NEW_WHEEL_SHA256": "a" * 64, "RDH_NEW_TAG_COMMIT": "b" * 40}
    r = subprocess.run(["bash", str(RDH / "rdh_run.sh")], env={**base, "E4B_ROUTE_PLAN_REUSE": "1"}, capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 78 and "E4B_ROUTE_PLAN_REUSE" in r.stdout, (r.stdout, r.stderr)
    assert (tmp_path / "RDH_EXIT_CODE.nnnnnnnn").read_text().strip() == "78" and (tmp_path / "TP_DONE.nnnnnnnn").exists()
    env = dict(base)
    env.pop("RDH_NEW_TAG_COMMIT")
    r = subprocess.run(["bash", str(RDH / "rdh_run.sh")], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 78 and "RDH_NEW_TAG_COMMIT unset" in r.stdout, (r.stdout, r.stderr)


# ---- Amendment 1: the controller reads a lightweight or an annotated release tag ----------------------------------------

_TAG_FN = re.compile(r"^tag_commit\(\)\{.*?; \}$", re.M | re.S)
_C = "40fe40169f7f5a3dd93bbef988fd74c5e4de6bfd"
_T = "1111111111111111111111111111111111111111"


@pytest.mark.parametrize("listing,want", [
    (f"{_C}\trefs/tags/v0.59.0\n", _C),                                                # lightweight (a GitHub release)
    (f"{_T}\trefs/tags/v0.59.0\n{_C}\trefs/tags/v0.59.0^{{}}\n", _C),                   # annotated: the peeled commit
    (f"{_T}\trefs/tags/v0.59.01\n", ""),                                                # a longer name is not the tag
    ("", ""),                                                                           # no such tag
])
@pytest.mark.parametrize("driver", ["rdh/rdh_drive.sh", "rdf/rdf_drive.sh"])      # lane RDF's driver carries the same function
def test_the_driver_reads_the_release_tag_lightweight_or_annotated(tmp_path, listing, want, driver):
    """The function is run as the driver holds it, with a stand-in git that prints what ls-remote would."""
    fn = _TAG_FN.search((REPO / "bench" / driver).read_text())
    assert fn, f"{driver} no longer defines tag_commit(){{ ...; }} on its own lines"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (tmp_path / "listing").write_text(listing)
    (bindir / "git").write_text(f'#!/bin/sh\n[ "$1" = ls-remote ] || exit 9\ncat "{tmp_path / "listing"}"\n')
    (bindir / "git").chmod(0o755)
    env = {**os.environ, "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}"}
    out = subprocess.run(["bash", "-c", fn.group(0) + '\ntag_commit "0.59.0"'], env=env, capture_output=True, text=True,
                         timeout=30)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == want


@pytest.mark.parametrize("driver", ["rdh/rdh_drive.sh", "rdf/rdf_drive.sh"])
def test_the_driver_compares_the_tag_through_that_function(driver):
    drive = (REPO / "bench" / driver).read_text()
    assert 'got=$(tag_commit "$RDH_NEW_VERSION")' in drive
    assert 'refs/tags/v$RDH_NEW_VERSION^{}" 2>/dev/null | cut -f1' not in drive
