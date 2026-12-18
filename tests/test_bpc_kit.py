"""Lane BPC's kit (bench/bpc, BPC-PREREG.md, #2298): the vendored BPH box and reducer are the registered bytes, the
self-tests pass, the runner sets the piece size for process C alone and its premise count is the test files' own, the
driver hands back every code the runner finishes with, the template's guards hold and no public kit text names
infrastructure, and a CPU rehearsal of Part A and the reducer runs end to end (never a reading).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BPC = ROOT / "bench" / "bpc"
sys.path.insert(0, str(BPC))
import bpc_micro as M  # noqa: E402
import bpc_reduce as R  # noqa: E402

PREREG = (BPC / "BPC-PREREG.md").read_text()
RUN = (BPC / "bpc_run.sh").read_text()
DRIVE = (BPC / "bpc_drive.sh").read_text()


@pytest.mark.parametrize("name", ["bph_box.py", "bph_reduce.py"])
def test_the_vendored_bph_files_are_the_registered_bytes(name):
    want = re.search(rf"`bench/bpc/{re.escape(name)}` \(sha256\s+`([0-9a-f]{{64}})`\)", PREREG)
    assert want, f"BPC-PREREG.md registers no sha256 for {name}"
    assert hashlib.sha256((BPC / name).read_bytes()).hexdigest() == want.group(1)


@pytest.mark.parametrize("script", ["bpc_micro.py", "bpc_reduce.py", "bph_box.py", "bph_reduce.py"])
def test_the_self_tests_pass(script):
    out = subprocess.run([sys.executable, str(BPC / script), "--self-test"], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stdout + out.stderr


def test_the_premise_count_is_bphs_plus_the_change_tests():
    n = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                        str(ROOT / "tests" / "test_bpf_chunked.py")], capture_output=True, text=True, cwd=ROOT, timeout=300)
    collected = [ln for ln in n.stdout.splitlines() if "::" in ln]
    assert re.search(r"PREMISE_PASSED=(\d+)", RUN).group(1) == str(181 + len(collected)), len(collected)
    assert "tests/test_backward_prefetch.py tests/test_bpf_chunked.py" in RUN


def test_the_piece_size_is_set_for_process_c_alone():
    assert re.search(r"^run_box S \"\"$", RUN, re.M) and re.search(r"^run_box C 16$", RUN, re.M)
    assert RUN.count('export E4B_BACKWARD_PREFETCH_CHUNK_MB="$chunk"') == 1
    assert RUN.count("unset E4B_BACKWARD_PREFETCH_CHUNK_MB") == 1
    assert RUN.count("env | grep -E '^E4B_' > \"$W/$p/env.txt\"") == 2
    # a lever in the starting environment (the knob included) refuses before anything runs
    assert "grep -E '^(E4B_|GNF4_|NF4_QLORA_)" in RUN and 'assert not os.environ.get("E4B_BACKWARD_PREFETCH_CHUNK_MB")' in RUN
    assert R.CHUNK_C == "16"


def test_the_runner_runs_part_a_before_the_fetch_and_both_processes_after():
    a, fetch = RUN.index("python bpc_micro.py --outdir"), RUN.index('say "fetch $QWEN @$QWEN_REV"')
    s, c, red = RUN.index('run_box S ""\n'), RUN.index("run_box C 16\n"), RUN.index("python bpc_reduce.py --dir")
    assert a < fetch < s < c < red


def test_the_driver_hands_back_every_code_the_runner_finishes_with():
    """As BPH's: the launcher's host codes 13, 14, 17 and 18 pass through drive_tail on their own; every other finish code
    is registered with the driver, the floor's 33 among them."""
    finished = {int(x) for x in re.findall(r"\bfinish (\d+)", RUN)} - {0, 13, 14, 17, 18}
    driven = {int(x) for x in re.search(r'drive_finish "\$RUN_DIR/tc1" "\$NONCE" TC1 "([0-9 ]+)"', DRIVE).group(1).split()}
    assert finished == driven and 33 in finished, (sorted(finished), sorted(driven))


def test_the_templates_guards_hold_and_nothing_names_infrastructure():
    m = json.loads((BPC / "bpc_manifest_template.json").read_text())
    for g in m["guards"]:
        assert g["pattern"] in (ROOT / g["path"]).read_text(), g
    assert m["provider"] == "__FILLED_AT_LAUNCH__" and m["run_id"] == "__BPC_RUN_ID__"
    assert "HF_TOKEN_FILE=/dev/null " in m["command"]
    for k in m:
        assert not k.startswith(("vast_", "exclude_", "arrakis_", "runpod_")), k
    words = re.compile(r"(?i)\b(vast|arrakis|runpod|latitude|vultr|digitalocean)\b|\bmachine \d{3,}|\bnd_[0-9a-f]{6,}")
    own = ["BPC-PREREG.md", "bpc_micro.py", "bpc_reduce.py", "bpc_run.sh", "bpc_drive.sh", "bpc_manifest_template.json"]
    for name in own:
        hit = words.search((BPC / name).read_text())
        assert hit is None, (name, hit.group(0) if hit else None)


def _bph_like(d, smoke=False, hexval="x"):
    os.makedirs(d, exist_ok=True)
    json.dump({"verdict": "VALID", "Q1": {"S": {"a": 1.07, "b": 1.06}, "verdict": "LICENSED"},
               "Q4": {"verdict": "NO_GAIN"}, "busy": {"class": "GPU-bound"}}, open(os.path.join(d, "verdict.json"), "w"))
    json.dump({"smoke": smoke, "arms": {t: {"steps": [{"losses_hex": [hexval], "grad_sha": t}]} for t in R.P5_TAGS}},
              open(os.path.join(d, "probe.json"), "w"))
    json.dump({"arms": {"off1": {"busy_s": 1.46}, "on1": {"busy_s": 1.30}}}, open(os.path.join(d, "busy.json"), "w"))


def test_a_cpu_rehearsal_of_part_a_and_the_reducer_runs_and_is_never_a_reading(tmp_path):
    w = tmp_path / "tc1"
    out = subprocess.run([sys.executable, str(BPC / "bpc_micro.py"), "--outdir", str(w), "--smoke", "--rounds", "6"],
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0 and "BPC_MICRO_VERDICT" in out.stdout, out.stdout + out.stderr
    mic = json.loads((w / "micro.json").read_text())
    assert mic["smoke"] and len(mic["reps"]) == 18
    _bph_like(w / "S")
    _bph_like(w / "C")
    (w / "S" / "env.txt").write_text("E4B_SHA=" + "a" * 40 + "\n")
    (w / "C" / "env.txt").write_text("E4B_SHA=" + "a" * 40 + "\nE4B_BACKWARD_PREFETCH_CHUNK_MB=16\n")
    out = subprocess.run([sys.executable, str(BPC / "bpc_reduce.py"), "--dir", str(w), "--out", str(w / "verdict.json")],
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0 and "BPC_VERDICT" in out.stdout, out.stdout + out.stderr
    v = json.loads((w / "verdict.json").read_text())
    assert v["verdict"] == "VOID" and any("smoke" in r for r in v["reasons"])
    assert [v["A"][a]["verdict"] for a in M.ARMS] == ["VOID"] * 3 and v["P5"]["verdict"] == "HELD"
    # the same records with a measured (non-smoke) Part A read; the reducer recomputes A from the repetitions
    mic["smoke"] = False
    (w / "micro.json").write_text(json.dumps(mic))
    v = R.reduce(str(w))
    assert v["verdict"] == "READ" and [v["A"][a]["verdict"] for a in M.ARMS] == ["HELD", "HELD", "HELD"]
    assert v["Q1"]["verdict"] == "LICENSED" and v["reporting"]["Q2_C"]["direction_met"]
