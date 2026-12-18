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
SOURCES = {"rdf_run.sh": RDF, "rdf_reduce.py": RDF, "rdf_seg.py": RDF, "rdf_rss_sampler.py": RDF, "rdh_venv.sh": RDH, "rdh_box.py": RDH, "rdh_reduce.py": RDH,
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
    m = re.search(r"<<'PYC' 2>>\"\$2\" \| tail -1\n(import json, sys\nimport host_facts\n.*?)\nPYC\n", run, re.S)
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


def _stand_in_python(bin_dir, py, mops, cuda="no-torch ImportError"):
    """`python` for the runner. `python -c` asking for the version prints ``py``; the CPU snippet runs for real with
    host_facts' loop replaced by ``lambda: <mops>`` (``mops`` is an expression: a number, or one that raises) and the
    version by ``py``; the CUDA probe prints ``cuda``; the tag check (it reads api.github.com) fails, so a run that passes
    every floor stops there (exit 9) and never reaches an install; any other `python -c` is the real one."""
    real = sys.executable
    f = bin_dir / "python"
    f.write_text(f"""#!/bin/bash
if [ "$1" = "-c" ] && [ "$2" = 'import sys; print(sys.version_info[0] * 100 + sys.version_info[1])' ]; then echo {py}; exit 0; fi
if [ "$1" = "-" ]; then
  code=$(cat)
  if printf '%s' "$code" | grep -q '^import host_facts$'; then
    code=$(printf '%s' "$code" | sed -e 's/^import host_facts$/import host_facts; host_facts.cpu_loop_mops = lambda: {mops}/' \\
      -e 's/sys.version_info\\[0\\] \\* 100 + sys.version_info\\[1\\]/{py}/')
    exec "{real}" "$@" <<< "$code"
  fi
  if printf '%s' "$code" | grep -q 'api.github.com'; then echo "tag check: no network in the test" >&2; exit 7; fi
  echo "{cuda}"; exit 0
fi
exec "{real}" "$@"
""")
    f.chmod(f.stat().st_mode | stat.S_IEXEC)


def _shim(bin_dir, name, body):
    f = bin_dir / name
    f.write_text("#!/bin/bash\n" + body)
    f.chmod(f.stat().st_mode | stat.S_IEXEC)


def _run_runner(tmp_path, py, mops, cuda="no-torch ImportError", mem_kib=None):
    w = tmp_path / "w"
    w.mkdir()
    for name, src in SOURCES.items():
        shutil.copy(src / name, w / name)
    shutil.copy(RDF / "staged.sha256", w / "staged.sha256")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _stand_in_python(bin_dir, py, mops, cuda)
    if mem_kib is not None:                     # past the CUDA probe: a card, a disk and a host RAM of our choosing
        _shim(bin_dir, "nvidia-smi", 'case "$*" in *name,memory*) echo "NVIDIA GeForce RTX 5090, 32607 MiB, 595, 12.0, 5, 16";;'
                                     ' *) echo "NVIDIA GeForce RTX 5090";; esac\n')
        _shim(bin_dir, "lscpu", 'echo "Model name: test"\n')
        _shim(bin_dir, "free", 'echo "Mem: 1 1 1"\n')
        _shim(bin_dir, "df", 'case "$*" in *--output=avail*) printf "Avail\\n500G\\n";; *) echo "fs 500G 1G 499G 1% /w";; esac\n')
        meminfo = tmp_path / "meminfo"
        meminfo.write_text(f"MemTotal:       {mem_kib} kB\nMemFree:        1 kB\n")
        real_awk = shutil.which("awk")
        _shim(bin_dir, "awk", f'args=(); for a in "$@"; do [ "$a" = /proc/meminfo ] && a="{meminfo}"; args+=("$a"); done\n'
                              f'exec "{real_awk}" "${{args[@]}}"\n')
    env = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "RDF_HOME": str(w), "RDF_RUN_NONCE": "n" * 8,
           "RDF_RUN_ID": "rdf-5090-1", "RDF_DEADLINE_EPOCH": "9999999999", "RDF_INSTANCE_ID": "i", "E4B_SHA": "c" * 40,
           "RDH_NEW_VERSION": "0.59.0", "RDH_NEW_WHEEL_SHA256": "a" * 64, "RDH_NEW_TAG_COMMIT": "b" * 40}
    r = subprocess.run(["bash", str(RDF / "rdf_run.sh")], env=env, capture_output=True, text=True, timeout=120)
    return r, w


_NEED_SHA = pytest.mark.skipif(shutil.which("sha256sum") is None, reason="the runner checks its staged files with sha256sum")


@_NEED_SHA
@pytest.mark.parametrize("py,mops,rc", [(311, 29.99, 33), (311, 30.0, 10), (311, 38.86, 10)])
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


@_NEED_SHA
@pytest.mark.parametrize("py", [310, 312])
def test_another_python_is_a_host_refusal_read_before_the_loop(tmp_path, py):
    r, w = _run_runner(tmp_path, py, 45.0)
    assert r.returncode == 33, (r.stdout, r.stderr)
    assert f"CPU_LOOP python={py} mops=none" in (w / "summary.txt").read_text()
    assert not (w / "cpu_loop.json").exists() and "floor read at 311" in (w / "REFUSAL").read_text()


@_NEED_SHA
def test_the_loops_own_failure_is_the_kits_not_the_hosts(tmp_path):
    """Amendment 2, 3: a loop that raises (here host_facts' function raises) is exit 9 with its error logged, never 33."""
    r, w = _run_runner(tmp_path, 311, "[][0]")
    assert r.returncode == 9, (r.stdout, r.stderr)
    assert "IndexError" in (w / "logs" / "cpu_loop.log").read_text()
    assert "CPU LOOP FAILED" in r.stdout and not (w / "REFUSAL").exists()
    assert "CUDA_PROBE" not in (w / "summary.txt").read_text()


@_NEED_SHA
@pytest.mark.parametrize("gib,rc", [(95, 16), (96, 9), (128, 9)])
def test_the_host_ram_floor_is_96_gib_and_runs(tmp_path, gib, rc):
    """Amendment 1: past the CPU floor and a stand-in card and disk, MemTotal 95 GiB refuses (16); 96 passes on to the
    guard fit and the tag check, which the stand-in fails (9) so nothing is installed."""
    r, w = _run_runner(tmp_path, 311, 40.0, cuda="ok torch=2.8.0+cu128 cc=12.0 sms=170", mem_kib=gib * 1048576)
    assert r.returncode == rc, (r.stdout[-3000:], r.stderr[-2000:])
    summary = (w / "summary.txt").read_text()
    if rc == 16:
        assert f"ram {gib} GiB" in (w / "REFUSAL").read_text() and "GUARD_FIT" not in summary
    else:
        assert "GUARD_FIT" in summary and "TAG CHECK FAILED" in r.stdout and not (w / "REFUSAL").exists()
        assert not (w / "venv-A").exists()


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
    assert 'cpu_loop "$W/cpu_loop_post.json" "$W/logs/cpu_loop_post.log"' in run
    # the second reading sits after the segments and before the closing proofs (the registration's order)
    assert run.index("for rel in $SEGMENTS") < run.index('cpu_loop "$W/cpu_loop_post.json"') < run.index(
        "# ---- the closing proofs")
    # each segment runs from $W (RDH's box and p140_box are imported from there) and the sampler watches it from outside
    seg = run[run.index("for rel in $SEGMENTS"):run.index("\ndone\n", run.index("for rel in $SEGMENTS"))]
    assert "(cd $W && exec env -u PYTHONPATH E4B_SHA=$E4B_SHA perl" in seg and "> logs/seg$k.log 2>&1 &" in seg
    assert "rdf_rss_sampler.py --pid $SEG_PID" in seg and "wait $SEG_PID\n  rc=$?" in seg
    assert "RSS_INTERVAL_S=5" in run
    # the floor sits after the staged files are checked and before the CUDA probe
    assert run.index("sha256sum -c staged.sha256") < run.index('cpu_loop "$W/cpu_loop.json"') < run.index("CUDA_PROBE=$(")


def _drive(env_extra, tmp_path, drop=()):
    data = tmp_path / "data.json"
    data.write_text("[]")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_RENT_", "RDH_", "RDF_", "E4B_SHA"))}
    env["RDF_DATA"] = str(data)
    env["HF_TOKEN_FILE"] = "/dev/null"
    env.update({"E4B_RENT_SSH_HOST": "h", "E4B_RENT_SSH_PORT": "1", "E4B_RENT_SSH_OPTS": "-o x=y",
                "E4B_RENT_RUN_DIR": str(tmp_path), "E4B_RENT_DEADLINE_EPOCH": "9999999999",
                "E4B_RENT_INSTANCE_ID": "i", "RDF_DRIVE_DRYRUN": "1", "E4B_RENT_RUN_ID": "rdf-5090-1",
                "RDH_NEW_VERSION": "0.59.0", "RDH_NEW_WHEEL_SHA256": "a" * 64, "RDH_NEW_TAG_COMMIT": "b" * 40})
    env.update(env_extra)
    for k in drop:
        env.pop(k, None)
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


@pytest.mark.parametrize("token", [None, "", "/root/.config/hf/token", "/dev/null2"])
def test_the_driver_refuses_any_token_file_but_dev_null(tmp_path, token):
    """Amendment 2, 2: no token is staged; the driver refuses unless HF_TOKEN_FILE is exactly /dev/null."""
    tok = tmp_path / "token"
    tok.write_text("hf_xxx")
    extra = {"HF_TOKEN_FILE": str(tok) if token == "/root/.config/hf/token" else token}
    if token is None:
        r = _drive({}, tmp_path, drop=("HF_TOKEN_FILE",))
    else:
        r = _drive(extra, tmp_path)
    assert r.returncode == 78 and "RDF stages no token" in r.stdout, (r.stdout, r.stderr)


def test_the_driver_has_no_token_staging_branch():
    drive = (RDF / "rdf_drive.sh").read_text()
    assert "huggingface/token" not in drive and "$HOME/.config/hf/token" not in drive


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


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc/self/status is Linux's")
def test_the_wrapper_reads_after_the_segment_not_before(tmp_path):
    """A stand-in main that touches 64 MiB: the record's peak covers it, so it was read after main() ran."""
    got, log, rec = _wrapped(tmp_path, "b = bytearray(64 << 20); b[::4096] = b'x' * len(b[::4096]); return 0")
    assert got == 0, log
    assert rec["status"]["VmHWM"] >= 64 << 20, rec


def test_a_failed_import_of_the_box_still_leaves_a_record(tmp_path):
    shutil.copy(RDF / "rdf_seg.py", tmp_path / "rdf_seg.py")
    (tmp_path / "rdh_box.py").write_text("raise ImportError('no p140_box')\n")
    out = tmp_path / "out"
    out.mkdir()
    r = subprocess.run([sys.executable, str(tmp_path / "rdf_seg.py"), "--segment", "4", "--release", "A", "--outdir",
                        str(out)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "no p140_box" in r.stderr, (r.stdout, r.stderr)
    assert json.loads((out / "seg4_rss.json").read_text())["outcome"] == "ImportError"


def test_the_boxs_own_argument_errors_name_rdh_box(tmp_path):
    for name in ("rdf_seg.py", "rdh_box.py", "p140_box.py"):
        shutil.copy(SOURCES[name] / name, tmp_path / name)
    r = subprocess.run([sys.executable, str(tmp_path / "rdf_seg.py"), "--release", "X"], capture_output=True, text=True,
                       timeout=120, env={**os.environ, "PYTHONPATH": ""})
    assert r.returncode == 2 and r.stderr.startswith("usage: rdh_box.py"), r.stderr[-500:]


# ---- Amendment 2: the out-of-process sampler ----------------------------------------------------------------------------

def _sampler():
    spec = importlib.util.spec_from_file_location("rdf_rss_sampler_under_test", RDF / "rdf_rss_sampler.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_proc(root, pid, rss_kib_seq, start="777", reuse_at=None, zombie_at=None, state_z="Z"):
    """A /proc of one process whose VmRSS walks ``rss_kib_seq``, one value per read; the process is gone after it.
    From read ``zombie_at`` on it has exited and is not reaped: its files stay, in state ``state_z``, with no memory
    lines, for ever."""
    d = root / str(pid)
    d.mkdir(parents=True)
    state = {"i": 0}

    def tick():
        i = state["i"]
        if zombie_at is not None and i >= zombie_at:
            (d / "stat").write_text(f"{pid} (python x) {state_z} " + " ".join(["0"] * 18) + f" {start} 0 0\n")
            (d / "status").write_text(f"Name:\tpython\nState:\t{state_z} (zombie)\n")
            state["i"] += 1
            return
        if i >= len(rss_kib_seq):
            shutil.rmtree(d, ignore_errors=True)
            return
        st = start if reuse_at is None or i < reuse_at else "999"
        (d / "stat").write_text(f"{pid} (python x) S " + " ".join(["0"] * 18) + f" {st} 0 0\n")
        rss = rss_kib_seq[i]
        (d / "status").write_text(f"Name:\tpython\nVmHWM:\t{max(rss_kib_seq[:i + 1])} kB\nVmRSS:\t{rss} kB\n"
                                  f"RssAnon:\t{rss // 2} kB\nRssFile:\t{rss - rss // 2 - 1} kB\nRssShmem:\t1 kB\n")
        state["i"] += 1
    tick()
    return tick


def test_the_sampler_keeps_the_largest_sample_with_its_split(tmp_path):
    mod = _sampler()
    tick = _fake_proc(tmp_path, 42, [100, 900, 400, 300])
    rec = mod.sample(42, 5.0, str(tmp_path), clock=lambda: 0.0, sleep=lambda s: tick())
    assert rec["samples"] == 4 and rec["ended"] == "process gone"
    assert rec["peak"]["VmRSS"] == 900 * 1024 and rec["peak"]["RssAnon"] == 450 * 1024
    assert rec["peak"]["RssFile"] == 449 * 1024 and rec["peak"]["RssShmem"] == 1024 and rec["last_vmhwm"] == 900 * 1024


def test_the_sampler_stops_when_the_pid_names_another_process(tmp_path):
    mod = _sampler()
    tick = _fake_proc(tmp_path, 43, [100, 200, 5000, 6000], reuse_at=2)
    rec = mod.sample(43, 5.0, str(tmp_path), clock=lambda: 0.0, sleep=lambda s: tick())
    assert rec["ended"] == "pid reused" and rec["samples"] == 2 and rec["peak"]["VmRSS"] == 200 * 1024


def test_the_sampler_on_a_process_that_is_already_gone(tmp_path):
    rec = _sampler().sample(44, 5.0, str(tmp_path), sleep=lambda s: None)
    assert rec["samples"] == 0 and rec["peak"] is None and rec["ended"] == "process gone"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc is Linux's")
def test_the_sampler_watches_a_real_process_from_outside(tmp_path):
    child = subprocess.Popen([sys.executable, "-c", "import time; b = bytearray(96 << 20); b[::4096] = b'x' * "
                              "len(b[::4096]); time.sleep(1.5)"])
    out = tmp_path / "seg5_rss_peak.json"
    r = subprocess.run([sys.executable, str(RDF / "rdf_rss_sampler.py"), "--pid", str(child.pid), "--segment", "5",
                        "--out", str(out), "--interval", "0.2"], capture_output=True, text=True, timeout=60)
    child.wait()
    assert r.returncode == 0, r.stderr
    rec = json.loads(out.read_text())
    assert rec["segment"] == 5 and rec["samples"] >= 2 and rec["peak"]["VmRSS"] >= 96 << 20
    assert rec["peak"]["RssAnon"] >= 96 << 20 and rec["ended"] == "process exited"     # seen before the reap


def test_q5_needs_both_halves():
    red = _reducer()
    assert red.cross([0.93, 1.0], [1.0, 1.0])["verdict"] == "INCONCLUSIVE"
    assert red.cross([1.07, 1.0], [1.0, 1.0])["verdict"] == "INCONCLUSIVE"
    assert red.cross([0.93, 0.93], [1.0, 1.0])["verdict"] == "SMALLER"


@pytest.mark.parametrize("state_z", ["Z", "X"])
def test_the_sampler_stops_on_an_unreaped_process(tmp_path, state_z):
    """After exit and before its parent reaps it, a process keeps its /proc files (state Z, no memory lines). The
    sampler ends there; it must never wait for the reap (the runner reaps after it, and a test may too)."""
    mod = _sampler()
    tick = _fake_proc(tmp_path, 45, [100, 700, 300], zombie_at=3, state_z=state_z)
    calls = {"n": 0}

    def sleep(s):
        calls["n"] += 1
        assert calls["n"] < 50, "the sampler did not stop on the unreaped process"
        tick()
    rec = mod.sample(45, 5.0, str(tmp_path), clock=lambda: 0.0, sleep=sleep)
    assert rec["ended"] == "process exited" and rec["samples"] == 3 and rec["peak"]["VmRSS"] == 700 * 1024


def test_the_sampler_ends_on_a_status_without_vmrss(tmp_path):
    mod = _sampler()
    d = tmp_path / "46"
    d.mkdir()
    (d / "stat").write_text("46 (python) S " + " ".join(["0"] * 18) + " 5 0 0\n")
    (d / "status").write_text("Name:\tpython\nState:\tS (sleeping)\n")
    rec = mod.sample(46, 5.0, str(tmp_path), sleep=lambda s: pytest.fail("slept after a status with no VmRSS"))
    assert rec["ended"] == "process exited" and rec["samples"] == 0 and rec["peak"] is None


def test_the_sampler_writes_what_it_has_on_sigterm(tmp_path):
    """The runner's bound: a SIGTERM makes the sampler write its record and exit 0."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the sampler reads /proc")
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    out = tmp_path / "seg6_rss_peak.json"
    smp = subprocess.Popen([sys.executable, str(RDF / "rdf_rss_sampler.py"), "--pid", str(child.pid), "--segment", "6",
                            "--out", str(out), "--interval", "0.2"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    import time
    time.sleep(1.0)
    smp.terminate()
    assert smp.wait(timeout=10) == 0
    child.kill()
    child.wait()
    rec = json.loads(out.read_text())
    assert rec["segment"] == 6 and rec["ended"] == "terminated by the runner" and rec["samples"] >= 2


def test_the_runner_bounds_the_sampler():
    run = (RDF / "rdf_run.sh").read_text()
    seg = run[run.index("for rel in $SEGMENTS"):run.index("\ndone\n", run.index("for rel in $SEGMENTS"))]
    assert seg.index("wait $SEG_PID") < seg.index("kill $SMP_PID 2>/dev/null") < seg.index("wait $SMP_PID")
    assert "seq 1 $((RSS_INTERVAL_S + 5))" in seg
