"""Lane BXS's kit (bench/bxs/, BXS-PREREG.md, #2307): BIX's runner and driver by named substitution, BIX's box script and
reducer unchanged and hash-pinned, the CPU band and the RAM floor before anything is installed, the default gate G's
rule, and a CPU rehearsal through BXS's own path: the staged files flat as the box sees them, checked against
staged.sha256, then BIX's real box script, BIX's real reducer and BXS's gate, each a real process (never a reading: BIX's
reducer VOIDs it and the gate reads UNTESTED).
"""
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BXS = os.path.join(ROOT, "bench", "bxs")
BIX = os.path.join(ROOT, "bench", "bix")
sys.path.insert(0, BXS)

import bxs_gate  # noqa: E402

# the files the runner reads flat in its work dir, and where each comes from in this tree
STAGED = {"bix_box.py": ("bench", "bix", "bix_box.py"), "bix_reduce.py": ("bench", "bix", "bix_reduce.py"),
          "bxs_gate.py": ("bench", "bxs", "bxs_gate.py"), "p140_box.py": ("bench", "p140", "p140_box.py"),
          "host_facts.py": ("bench", "common", "host_facts.py")}


def _read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


def _sha(*p):
    with open(os.path.join(ROOT, *p), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def test_gate_self_test():
    r = subprocess.run([sys.executable, os.path.join(BXS, "bxs_gate.py"), "--self-test"], capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout + r.stderr


def test_the_gate_holds_the_registered_bar_and_checks():
    reg = _read("bench", "bxs", "BXS-PREREG.md")
    assert bxs_gate.GATE_BAR == 1.00 and (bxs_gate.SELF_LO, bxs_gate.SELF_HI) == (0.98, 1.02)
    assert "min(S1) >= 1.00 and min(S4) >= 1.00" in reg and "[0.98, 1.02]" in reg
    named = "P2, P1, P1x, P1g_1, P1g_4, P1s_1, P1s_4, P3_1, P3_4 and P4"
    assert named in reg and ", ".join(bxs_gate.CHECKS[:-1]) + " and " + bxs_gate.CHECKS[-1] == named


def test_the_gate_reads_bix_s_own_verdict_as_default_on():
    """BIX's committed reading (the fast host) passes the gate: min(S1) 1.164, min(S4) 1.115, every check HELD."""
    path = os.path.join(BIX, "receipts", "bix-5090-1", "verdict.json")
    with open(path) as f:
        g = bxs_gate.gate(json.load(f))
    assert g["G"] == "DEFAULT_ON", g
    assert min(g["S1"]) == pytest.approx(1.1636, abs=1e-4) and min(g["S4"]) == pytest.approx(1.1145, abs=1e-4)


def test_staged_sha256_is_this_tree_s_bytes():
    lines = [ln.split() for ln in _read("bench", "bxs", "staged.sha256").splitlines() if ln.strip()]
    got = {name: sha for sha, name in lines}
    assert set(got) == set(STAGED), sorted(got)
    for name, src in STAGED.items():
        assert got[name] == _sha(*src), name


def test_the_runner_stages_and_checks_what_staged_sha256_names():
    run = _read("bench", "bxs", "bxs_run.sh")
    m = re.search(r"^for f in ([^;]+); do \[ -s \"\$W/\$f\" \]", run, re.M)
    assert m and set(m.group(1).split()) == set(STAGED) | {"staged.sha256", "data.json"}, m and m.group(1)
    assert 'sha256sum -c --quiet staged.sha256' in run and "finish 9" in run[run.index("sha256sum -c"):][:400]


BIX_ONLY = ("BIX", "bix:", "bix tripwire", "MOPS", "MIN_RAM_GB=", "floor", "bix-e4bsrc", "bix_run.sh",
            "for f in bix_box.py", "BIX_DATA", "Amendment 2, A2.3", "Amendment 2, A2.4", "Amendment 1",
            "# bench/tc1/tc1_drive.sh as its TC1_RUNNER", "the reducer.", "data slice 19")


def test_the_runner_is_bix_s_by_named_substitution():
    """Every code line of BIX's runner that names nothing BXS substitutes is in BXS's runner unchanged (the header's
    comment prose names the lane and is not compared); the substituted ones are the registered ones."""
    bix = [ln for ln in _read("bench", "bix", "bix_run.sh").splitlines() if not ln.startswith("#")]
    bxs = set(_read("bench", "bxs", "bxs_run.sh").splitlines())
    missing = [ln for ln in bix if ln not in bxs and not any(t in ln for t in BIX_ONLY)]
    assert not missing, missing[:5]
    run = _read("bench", "bxs", "bxs_run.sh")
    assert "MIN_DISK_GB=120; MIN_RAM_GB=60 " in run and "MOPS_LO=12.00; MOPS_HI=22.00; MOPS_PYTHON=311 " in run
    assert "python bix_reduce.py --dir" in run and "python bxs_gate.py --verdict" in run
    assert run.index("python bix_reduce.py --dir") < run.index("python bxs_gate.py --verdict")
    assert "python bxs_gate.py --self-test" in run


def test_the_driver_is_bix_s_by_named_substitution():
    bix = [ln for ln in _read("bench", "bix", "bix_drive.sh").splitlines() if not ln.startswith("#")]
    bxs = set(_read("bench", "bxs", "bxs_drive.sh").splitlines())
    missing = [ln for ln in bix if ln not in bxs and not re.search(r"bix|BIX", ln)]
    assert not missing, missing[:5]


def _band_check():
    run = _read("bench", "bxs", "bxs_run.sh")
    m = re.search(r'^(python -c "import sys; sys.exit\(0 if .*?\" 2>/dev/null) \\$', run, re.M)
    assert m, "the band check line"
    return m.group(1)


@pytest.mark.parametrize("py,mops,ok", [("311", "11.99", False), ("311", "12.00", True), ("311", "18.41", True),
                                        ("311", "22.00", True), ("311", "22.01", False), ("312", "18.41", False),
                                        ("none", "0", False)])
def test_the_cpu_band(py, mops, ok):
    code = (f"MOPS_LO=12.00; MOPS_HI=22.00; MOPS_PYTHON=311; CPU_PY={py}; CPU_MOPS={mops}; "
            + _band_check().replace("python -c", f"{sys.executable} -c", 1))
    r = subprocess.run(["bash", "-c", code], capture_output=True, text=True, timeout=60)
    assert (r.returncode == 0) == ok, (py, mops, r.returncode, r.stderr)


def test_the_band_and_the_ram_floor_run_before_anything_is_installed():
    run = _read("bench", "bxs", "bxs_run.sh")
    first_install = run.index("python -m pip install")
    for k in ("finish 33", "finish 16", "sha256sum -c --quiet staged.sha256",
              "CREDENTIAL REFUSED", "ENV REFUSED"):
        assert run.index(k) < first_install, k


def test_the_ram_floor_reads_what_bix_s_reads():
    """BIX's host_ram_gib, unchanged; only the floor differs (60 GiB, BXS-PREREG.md, "The host")."""
    fn = re.compile(r"^host_ram_gib\(\)\{.*?^\}$", re.S | re.M)
    assert fn.search(_read("bench", "bxs", "bxs_run.sh")).group(0) == fn.search(_read("bench", "bix", "bix_run.sh")).group(0)
    assert "**60 GiB**" in _read("bench", "bxs", "BXS-PREREG.md")


def test_the_driver_registers_every_code_the_runner_returns():
    run = _read("bench", "bxs", "bxs_run.sh")
    finish = {int(c) for c in re.findall(r"\bfinish (\d+)", run)} - {0, 13, 14, 17, 18}
    drive = _read("bench", "bxs", "bxs_drive.sh")
    call = re.search(r'^drive_finish "\$RUN_DIR/tc1" "\$NONCE" TC1 "([0-9 ]+)"$', drive, re.M)
    assert call and {int(c) for c in call.group(1).split()} == finish and 33 in finish, (call and call.group(1),
                                                                                         sorted(finish))


@pytest.mark.parametrize("token_file", [None, "", "/root/.config/hf/token"])
def test_the_driver_refuses_unless_no_token_is_staged(tmp_path, token_file):
    repo = tmp_path / "repo"
    for d in ("bxs", "tc1", "common"):
        (repo / "bench" / d).mkdir(parents=True)
    shutil.copy(os.path.join(BXS, "bxs_drive.sh"), repo / "bench" / "bxs" / "bxs_drive.sh")
    (repo / "bench" / "tc1" / "tc1_drive.sh").write_text("touch \"$0.ran\"; exit 0\n")
    env = {"PATH": os.environ.get("PATH", ""), "E4B_RENT_RUN_DIR": str(tmp_path)}
    if token_file is not None:
        env["HF_TOKEN_FILE"] = token_file
    r = subprocess.run(["bash", str(repo / "bench" / "bxs" / "bxs_drive.sh")], capture_output=True, text=True, timeout=60,
                       env=env)
    assert r.returncode == 78 and "HF_TOKEN_FILE" in r.stderr and not (repo / "bench" / "tc1" / "tc1_drive.sh.ran").exists()


def test_the_premise_count_is_the_collected_one():
    """BXS's runner keeps BIX's premise files; its count is what they collect at this tree."""
    run = _read("bench", "bxs", "bxs_run.sh")
    files = re.search(r"python -m pytest (tests/test_route_plan_reuse\.py.*?) \\\n\s+-q -rs", run, re.S)
    assert files
    names = [f for f in re.split(r"\s+\\?\s*", files.group(1)) if f.startswith("tests/")]
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *names],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    m = re.search(r"(\d+) tests? collected", r.stdout)
    assert m, r.stdout[-2000:]
    assert int(re.search(r"^PREMISE_PASSED=(\d+) ", run, re.M).group(1)) == int(m.group(1))


def _bix_kit():
    spec = importlib.util.spec_from_file_location("bxs_test_bix_kit", os.path.join(ROOT, "tests", "test_bix_kit.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cpu_rehearsal_through_bxs_s_path(tmp_path):
    """The staged files flat in a work dir as the box sees them, checked against staged.sha256 by sha256sum; then BIX's
    box script (``--smoke``, 16 steps), BIX's reducer and BXS's gate, each a real process run from that dir. BIX's
    reducer VOIDs a rehearsal; the gate must then read UNTESTED and say so."""
    pytest.importorskip("nf4_grouped", reason="the cache arms widen grouped-nf4-gemm's memo (the [fast] extra)")
    if shutil.which("sha256sum") is None:
        pytest.skip("sha256sum (coreutils) is the runner's check")
    import torch
    W = tmp_path / "W"
    W.mkdir()
    for name, src in STAGED.items():
        shutil.copy(os.path.join(ROOT, *src), W / name)
    shutil.copy(os.path.join(BXS, "staged.sha256"), W / "staged.sha256")
    c = subprocess.run(["sha256sum", "-c", "--quiet", "staged.sha256"], cwd=W, capture_output=True, text=True, timeout=60)
    assert c.returncode == 0, c.stdout + c.stderr
    kit = _bix_kit()
    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        kit._tiny_checkpoint(str(model_dir))
    finally:
        torch.set_num_threads(threads)
    rows = [{"instruction": f"say {i % 7} things", "input": "", "output": f"ok {i}"} for i in range(400)]
    (W / "data.json").write_text(json.dumps(rows))
    out = W / "out"
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_"))}
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = "2"
    r = subprocess.run([sys.executable, "bix_box.py", "--smoke", "--smoke-steps", "16", "--model", str(model_dir),
                        "--data", "data.json", "--outdir", str(out), "--revision", "tiny"],
                       cwd=W, capture_output=True, text=True, timeout=3000, env=env)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    v = subprocess.run([sys.executable, "bix_reduce.py", "--dir", str(out), "--out", str(out / "verdict.json")], cwd=W,
                       capture_output=True, text=True, timeout=300, env=env)
    assert v.returncode == 0, v.stderr
    assert json.loads((out / "verdict.json").read_text())["verdict"] == "VOID"
    g = subprocess.run([sys.executable, "bxs_gate.py", "--verdict", str(out / "verdict.json"), "--out",
                        str(out / "gate.json")], cwd=W, capture_output=True, text=True, timeout=60, env=env)
    assert g.returncode == 0 and g.stdout.startswith("BXS_GATE "), g.stdout + g.stderr
    gate = json.loads((out / "gate.json").read_text())
    assert gate["G"] == "UNTESTED" and "VOID" in gate["why"][0]
