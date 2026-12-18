# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RDF's kit (bench/rdf/, RDF-PREREG.md, #2302): RDH's pieces staged byte for byte, RDF's reducer (its bands, its
CPU-floor VOID term and Q5) on its own self-test and on RDH's committed receipts, the runner's CPU floor (the real
snippet against the real bench/common/host_facts.py, and the runner's refusal and pass with a stand-in python), and the
driver's run ids and pass-through codes."""
import hashlib
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RDF = REPO / "bench" / "rdf"
RDH = REPO / "bench" / "rdh"
PRE = (RDF / "RDF-PREREG.md").read_text()
RDH_READING = RDH / "receipts" / "rdh-5090-2"
SOURCES = {"rdf_run.sh": RDF, "rdf_reduce.py": RDF, "rdf_seg.py": RDF, "rdh_venv.sh": RDH, "rdh_box.py": RDH, "rdh_reduce.py": RDH,
           "provenance.py": RDH, "release_proof.py": RDH, "p140_box.py": REPO / "bench" / "p140",
           "host_facts.py": REPO / "bench" / "common"}


def _reducer():
    spec = importlib.util.spec_from_file_location("rdf_reduce_under_test", RDF / "rdf_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _staged():
    out = {}
    for line in (RDF / "staged.sha256").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            want, name = line.split()
            out[name] = want
    return out


def test_both_reducers_self_tests_pass():
    for f in (RDF / "rdf_reduce.py", RDH / "rdh_reduce.py"):
        r = subprocess.run([sys.executable, str(f), "--self-test"], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0 and "self-test OK" in r.stdout, (f, r.stdout, r.stderr)


def test_staged_sha256_names_every_staged_file_byte_for_byte():
    staged = _staged()
    assert set(staged) == set(SOURCES)
    for name, want in staged.items():
        assert _sha(SOURCES[name] / name) == want, name


def test_rdhs_pieces_are_rdhs_bytes():
    """RDH's box, venv builder, provenance, release proof and reducer: the same digests RDH's own checksums pin."""
    rdh = {}
    for line in (RDH / "staged.sha256").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            want, name = line.split()
            rdh[name] = want
    staged = _staged()
    for name in ("rdh_venv.sh", "rdh_box.py", "rdh_reduce.py", "provenance.py", "release_proof.py", "p140_box.py"):
        assert staged[name] == rdh[name], name


def test_the_reducer_carries_rdhs_committed_reading_and_the_registrations_bands():
    red = _reducer()
    v = json.loads((RDH_READING / "verdict.json").read_text())
    for i, arm in enumerate("BCDE", 1):
        assert tuple(v["Q"][f"Q{i}"]["S"]) == red.RDH_S[arm], arm
        assert repr(red.RDH_S[arm][0]) in PRE and repr(red.RDH_S[arm][1]) in PRE, arm
    for arm, m in v["speed"]["M"].items():
        assert (m["1"], m["2"]) == red.RDH_M[arm], arm
    assert red.BANDS["B"] == (0.97, 1.03) and "| B (Q1) | **[0.97, 1.03]** |" in PRE
    for arm, q in (("C", "Q2"), ("D", "Q3"), ("E", "Q4")):
        lo, hi = red.BANDS[arm]
        assert f"| {arm} ({q}) | **[{lo:.3f}, {hi:.3f}]** |" in PRE, arm
    # each end is the borrowed reading x 0.97 / x 1.03, rounded outward to three places
    for arm, point in (("C", 1.3211), ("D", 1.4168), ("E", 1.0809)):
        lo, hi = red.BANDS[arm]
        assert lo <= point * 0.97 < lo + 0.001 and hi - 0.001 < point * 1.03 <= hi, arm
    assert (red.MOPS_FLOOR, red.MOPS_PYTHON) == (30.0, 311) and "at least **30.00**" in PRE
    assert red.Q5_LO == 0.97 / 1.03 and red.Q5_HI == 1.03 / 0.97 and "[0.94175, 1.06186]" in PRE


def test_rdfs_reducer_on_rdhs_own_receipts_reads_every_q5_same(tmp_path):
    """RDH's records, through RDF's rule: the same S values (R = 1 exactly, so Q5 SAME for every lever), RDF's bands
    (C, D and E ABOVE them), and the CPU term (VOID without cpu_loop.json, as RDH never wrote one)."""
    d = tmp_path / "rdh-5090-2"
    shutil.copytree(RDH_READING, d)
    red = _reducer()
    out = tmp_path / "v.json"
    args = ["--dir", str(d), "--out", str(out), "--new-version", "0.59.0", "--new-wheel-sha256",
            "5f5ecf8fd9d7f172188a21881ae871ecbc90a5d4415ff2ba820482e2359b6dba"]
    assert red.main(args) == 0
    v = json.loads(out.read_text())
    assert v["verdict"] == "VOID" and v["reasons"] == ["cpu_loop.json missing or unreadable"], v["reasons"]
    (d / "cpu_loop.json").write_text(json.dumps({"python": 311, "mops": 31.0, "reads": [31.0, 30.2, 29.9], "floor": 30.0}))
    assert red.main(args) == 0
    v = json.loads(out.read_text())
    assert v["verdict"] == "VALID" and v["lane"] == "RDF", v["reasons"]
    for arm in "BCDE":
        assert v["Q5"][arm]["R"] == [1.0, 1.0] and v["Q5"][arm]["verdict"] == "SAME", arm
    assert [v["Q"][q]["band"] for q in ("Q1", "Q2", "Q3", "Q4")] == ["IN_BAND", "ABOVE", "ABOVE", "ABOVE"]
    assert v["cpu_loop_post"] is None


def _cpu_snippet():
    run = (RDF / "rdf_run.sh").read_text()
    m = re.search(r"<<'PYC' 2>/dev/null \| tail -1\n(import json, sys\nimport host_facts\n.*?)\nPYC\n", run, re.S)
    assert m, "the CPU loop's python is not where the test expects it"
    return m.group(1)


def test_the_cpu_snippet_calls_host_facts_three_times_and_keeps_the_largest(tmp_path):
    shutil.copy(REPO / "bench" / "common" / "host_facts.py", tmp_path / "host_facts.py")
    rec_path = tmp_path / "cpu_loop.json"
    r = subprocess.run([sys.executable, "-", str(rec_path), "30.00"], input=_cpu_snippet(), cwd=tmp_path,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    rec = json.loads(rec_path.read_text())
    assert rec["python"] == sys.version_info[0] * 100 + sys.version_info[1] and rec["floor"] == 30.0
    assert len(rec["reads"]) == 3 and rec["mops"] == max(rec["reads"]) > 0
    assert r.stdout.split() == [str(rec["python"]), f"{rec['mops']:.2f}"]


def _stand_in_python(bin_dir, py, mops):
    """`python` for the runner: the CPU snippet runs for real with host_facts' loop stood in (a fixed reading, a fixed
    python), the CUDA probe reports no torch (the runner then exits 10, after the floor), `python -c` is the real one."""
    real = sys.executable
    f = bin_dir / "python"
    f.write_text(f"""#!/bin/bash
if [ "$1" = "-" ]; then
  code=$(cat)
  if printf '%s' "$code" | grep -q '^import host_facts$'; then
    code=$(printf '%s' "$code" | sed -e 's/^import host_facts$/import host_facts; host_facts.cpu_loop_mops = lambda: {mops}/' \\
      -e 's/sys.version_info\\[0\\] \\* 100 + sys.version_info\\[1\\]/{py}/')
    exec "{real}" "$@" <<< "$code"
  fi
  echo "no-torch ImportError"; exit 0
fi
exec "{real}" "$@"
""")
    f.chmod(f.stat().st_mode | stat.S_IEXEC)


def _run_runner(tmp_path, py, mops):
    w = tmp_path / "w"
    w.mkdir()
    for name, src in SOURCES.items():
        shutil.copy(src / name, w / name)
    shutil.copy(RDF / "staged.sha256", w / "staged.sha256")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _stand_in_python(bin_dir, py, mops)
    env = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "RDF_HOME": str(w), "RDF_RUN_NONCE": "n" * 8,
           "RDF_RUN_ID": "rdf-5090-1", "RDF_DEADLINE_EPOCH": "9999999999", "RDF_INSTANCE_ID": "i", "E4B_SHA": "c" * 40,
           "RDH_NEW_VERSION": "0.59.0", "RDH_NEW_WHEEL_SHA256": "a" * 64, "RDH_NEW_TAG_COMMIT": "b" * 40}
    r = subprocess.run(["bash", str(RDF / "rdf_run.sh")], env=env, capture_output=True, text=True, timeout=120)
    return r, w


@pytest.mark.skipif(shutil.which("sha256sum") is None, reason="the runner checks its staged files with sha256sum")
@pytest.mark.parametrize("py,mops,rc", [(311, 29.99, 33), (310, 45.0, 33), (312, 45.0, 33), (311, 30.0, 10),
                                         (311, 38.86, 10)])
def test_the_runner_refuses_under_the_cpu_floor_before_the_cuda_probe(tmp_path, py, mops, rc):
    r, w = _run_runner(tmp_path, py, mops)
    assert r.returncode == rc, (r.stdout, r.stderr)
    assert (w / "RDF_EXIT_CODE.nnnnnnnn").read_text().strip() == str(rc) and (w / "TP_DONE.nnnnnnnn").exists()
    summary = (w / "summary.txt").read_text()
    assert f"CPU_LOOP python={py} mops={mops:.2f} floor=30.00" in summary
    rec = json.loads((w / "cpu_loop.json").read_text())
    assert rec["python"] == py and rec["mops"] == mops and rec["reads"] == [mops] * 3
    if rc == 33:
        assert "CUDA_PROBE" not in summary and "cpu loop" in (w / "REFUSAL").read_text()
        assert not (w / "venv-A").exists() and not (w / "venv-N").exists()
    else:
        assert summary.index("CPU_LOOP") < summary.index("CUDA_PROBE no-torch")


def test_the_runner_refuses_a_set_lever_before_anything_else(tmp_path):
    w = tmp_path / "w"
    w.mkdir()
    base = {"PATH": os.environ["PATH"], "RDF_HOME": str(w), "RDF_RUN_NONCE": "n" * 8, "RDF_RUN_ID": "rdf-5090-1",
            "RDF_DEADLINE_EPOCH": "9999999999", "RDF_INSTANCE_ID": "i", "E4B_SHA": "c" * 40, "RDH_NEW_VERSION": "0.59.0",
            "RDH_NEW_WHEEL_SHA256": "a" * 64, "RDH_NEW_TAG_COMMIT": "b" * 40}
    r = subprocess.run(["bash", str(RDF / "rdf_run.sh")], env={**base, "E4B_ROUTE_PLAN_REUSE": "1"}, capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 78 and "E4B_ROUTE_PLAN_REUSE" in r.stdout, (r.stdout, r.stderr)
    assert (w / "RDF_EXIT_CODE.nnnnnnnn").read_text().strip() == "78" and not (w / "cpu_loop.json").exists()


def test_the_runner_is_rdhs_with_the_registered_changes():
    run, rdh = (RDF / "rdf_run.sh").read_text(), (RDH / "rdh_run.sh").read_text()
    for line in ("OLD_VERSION=0.58.1", "TORCH_WANT=2.8.0+cu128", 'SEGMENTS="A N N A N A A N"', "INSTALL_TO_GATE_S=3000",
                 "NEED_RUN=3000", "NEED_SEG=450", "RESERVE=600", "FIT_HEADROOM_PCT=125",
                 "DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5"):
        assert line in run and line in rdh, line
    assert "MIN_DISK_GB=120; MIN_RAM_GB=96" in run and "MOPS_FLOOR=30.00; MOPS_PYTHON=311" in run
    assert "Host RAM floor: 96 GiB" in (RDF / "RDF-PREREG-AMENDMENT-1.md").read_text()
    # every segment runs through the wrapper; the box's own self-test still runs RDH's script directly
    assert "$W/venv-$rel/bin/python $W/rdf_seg.py \\" in run and "$W/rdh_box.py --self-test" in run
    assert "$W/venv-$rel/bin/python $W/rdh_box.py" not in run
    assert "finish 33" in run and "$W/rdf_reduce.py --dir $W --out $W/verdict.json" in run
    assert "$W/rdh_reduce.py --self-test" in run and "$W/rdf_reduce.py --self-test" in run
    assert 'cpu_loop "$W/cpu_loop_post.json"' in run
    # the floor sits after the staged files are checked and before the CUDA probe
    assert run.index("sha256sum -c staged.sha256") < run.index('cpu_loop "$W/cpu_loop.json"') < run.index("CUDA_PROBE=$(")


def _drive(env_extra, tmp_path):
    data = tmp_path / "data.json"
    data.write_text("[]")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_RENT_", "RDH_", "RDF_", "E4B_SHA"))}
    env["RDF_DATA"] = str(data)
    env.update({"E4B_RENT_SSH_HOST": "h", "E4B_RENT_SSH_PORT": "1", "E4B_RENT_SSH_OPTS": "-o x=y",
                "E4B_RENT_RUN_DIR": str(tmp_path), "E4B_RENT_DEADLINE_EPOCH": "9999999999",
                "E4B_RENT_INSTANCE_ID": "i", "RDF_DRIVE_DRYRUN": "1", "E4B_RENT_RUN_ID": "rdf-5090-1",
                "RDH_NEW_VERSION": "0.59.0", "RDH_NEW_WHEEL_SHA256": "a" * 64, "RDH_NEW_TAG_COMMIT": "b" * 40})
    env.update(env_extra)
    return subprocess.run(["bash", str(RDF / "rdf_drive.sh")], env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("run_id", ["rdf-5090-4", "rdf-5090-r9", "rdf-5090-r0", "rdh-5090-1", "rdf-5090-1x",
                                    "rdf-dry-1", "rdf-5090-r10"])
def test_the_driver_refuses_an_undeclared_run_id(tmp_path, run_id):
    r = _drive({"E4B_RENT_RUN_ID": run_id}, tmp_path)
    assert r.returncode == 78 and "not declared" in r.stdout, (r.stdout, r.stderr)


@pytest.mark.parametrize("extra,why", [
    ({"RDH_NEW_VERSION": "0.58.0"}, "a reading of RDF reads 0.59.0"),
    ({"RDH_NEW_WHEEL_SHA256": "a" * 63}, "not 64 characters"),
    ({"RDH_NEW_TAG_COMMIT": "b" * 39}, "not 40 characters"),
    ({"E4B_SHA": "a" * 40}, "derived from the launch tree"),
])
def test_the_driver_refuses_a_bad_launch_parameter(tmp_path, extra, why):
    r = _drive(extra, tmp_path)
    assert r.returncode == 78 and why in r.stdout, (r.stdout, r.stderr)


@pytest.mark.parametrize("run_id", ["rdf-5090-1", "rdf-5090-3", "rdf-5090-r1", "rdf-5090-r8"])
def test_the_driver_accepts_the_declared_ids_and_forwards_the_parameters(tmp_path, run_id):
    st = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True, check=False)
    if st.returncode != 0 or st.stdout.strip():
        pytest.skip("the driver refuses a dirty or unreadable tree; this case runs on a clean checkout (CI)")
    r = _drive({"E4B_RENT_RUN_ID": run_id}, tmp_path)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert f"RDF_RUN_ID={run_id}" in r.stdout and "RDH_NEW_VERSION=0.59.0" in r.stdout
    assert "bash rdf_run.sh" in r.stdout and "/root/rdf" in r.stdout


def test_the_driver_stages_every_checked_file_and_passes_33_through():
    drive = (RDF / "rdf_drive.sh").read_text()
    stage = re.search(r'^STAGE="([^"]+)"', drive, re.M).group(1).split()
    assert {os.path.basename(s) for s in stage if not s.startswith("$RDF_DATA")} == set(SOURCES) | {"staged.sha256"}
    assert 'drive_finish "$OUT" "$NONCE" RDF "9 10 11 15 16 19 21 22 28 33 40 41 78 130"' in drive
    assert "DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5" in drive
    assert "tag_commit(){" in drive and '[ "$RDH_NEW_VERSION" = 0.59.0 ]' in drive


# ---- Amendment 1: the segment wrapper ---------------------------------------------------------------------------------

_STATUS = "Name:\tpython\nVmHWM:\t  2048 kB\nVmRSS:\t  1024 kB\nRssAnon:\t   600 kB\nRssFile:\t   400 kB\nRssShmem:\t    24 kB\n"


def _wrapped(tmp_path, body):
    """rdf_seg.py beside a stand-in rdh_box.py whose main() does ``body``; returns (rc, stdout, the record or None)."""
    shutil.copy(RDF / "rdf_seg.py", tmp_path / "rdf_seg.py")
    (tmp_path / "rdh_box.py").write_text("import sys\ndef main(argv=None):\n    assert argv[:2] == ['--release', 'N'], argv\n"
                                         f"    {body}\n")
    out = tmp_path / "out"
    out.mkdir()
    r = subprocess.run([sys.executable, str(tmp_path / "rdf_seg.py"), "--release", "N", "--segment", "3", "--model", "m",
                        "--data", "d", "--outdir", str(out)], capture_output=True, text=True, timeout=60)
    rec = out / "seg3_rss.json"
    return r.returncode, r.stdout + r.stderr, json.loads(rec.read_text()) if rec.exists() else None


@pytest.mark.parametrize("body,rc,outcome", [
    ("return 0", 0, "returned 0"),
    ("return 3", 3, "returned 3"),
    ("raise SystemExit('RDH REFUSED: x')", 1, "SystemExit 'RDH REFUSED: x'"),
    ("raise ValueError('boom')", 1, "ValueError"),
])
def test_the_wrapper_keeps_the_segments_outcome_and_writes_its_memory(tmp_path, body, rc, outcome):
    got, log, rec = _wrapped(tmp_path, body)
    assert got == rc, log
    assert rec is not None and rec["segment"] == 3 and rec["release"] == "N" and rec["outcome"] == outcome, rec
    assert set(rec["status"]) >= {"VmHWM", "VmRSS", "RssAnon", "RssFile", "RssShmem"}
    if sys.platform.startswith("linux"):
        assert rec["status"]["VmHWM"] > 0 and rec["status"]["RssAnon"] > 0 and rec["ru_maxrss_kib"] > 0
    if "ValueError" in outcome:
        assert "ValueError: boom" in log
    if "SystemExit" in outcome:
        assert "RDH REFUSED: x" in log


def test_the_wrapper_parses_status_in_bytes(tmp_path):
    spec = importlib.util.spec_from_file_location("rdf_seg_under_test", RDF / "rdf_seg.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    st = tmp_path / "status"
    st.write_text(_STATUS)
    assert mod.read_status(str(st)) == {"VmHWM": 2048 * 1024, "VmRSS": 1024 * 1024, "RssAnon": 600 * 1024,
                                        "RssFile": 400 * 1024, "RssShmem": 24 * 1024}
    missing = mod.read_status(str(tmp_path / "nope"))
    assert missing["VmHWM"] is None and "FileNotFoundError" in missing["error"]


def test_the_wrapper_does_not_change_an_unwritable_segment(tmp_path):
    """A record that cannot be written is reported on stdout; the segment's own exit code stands."""
    shutil.copy(RDF / "rdf_seg.py", tmp_path / "rdf_seg.py")
    (tmp_path / "rdh_box.py").write_text("def main(argv=None):\n    return 0\n")
    r = subprocess.run([sys.executable, str(tmp_path / "rdf_seg.py"), "--segment", "2", "--outdir",
                        str(tmp_path / "no-such-dir")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "RDF_RSS unavailable" in r.stdout, (r.stdout, r.stderr)


def test_the_wrapper_runs_rdhs_real_box_laid_out_as_on_the_box(tmp_path):
    """The staged layout (flat in $W): rdf_seg.py imports RDH's real rdh_box.py, which finds p140_box.py beside it; its
    self-test runs through the wrapper as it runs directly."""
    for name in ("rdf_seg.py", "rdh_box.py", "p140_box.py"):
        shutil.copy(SOURCES[name] / name, tmp_path / name)
    r = subprocess.run([sys.executable, str(tmp_path / "rdf_seg.py"), "--self-test"], cwd=tmp_path, capture_output=True,
                       text=True, timeout=120, env={**os.environ, "PYTHONPATH": ""})
    assert r.returncode == 0 and "self-test OK" in r.stdout, (r.stdout[-2000:], r.stderr[-2000:])
