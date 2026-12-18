"""Lane BPC's kit (bench/bpc, BPC-PREREG.md and Amendment 1, #2298): the vendored BPH box and reducer are the registered
bytes, the self-tests pass, the runner sets the piece size for process C alone, gates Part B on Part A and its premise
count is the test files' own, the driver hands back every code the runner finishes with, the template's guards hold, and
a CPU rehearsal of Part A, the gate and the reducer runs end to end (never a reading).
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
    # BPH's 181 plus the change's 37 tests (tests/test_bpf_chunked.py at the launch commit 04973cd1). The change left this
    # pull request with the reading (RESULTS-bpc.md), so the count is checked against the box's premise log, not the tree.
    assert re.search(r"PREMISE_PASSED=(\d+)", RUN).group(1) == str(181 + 37)
    assert "tests/test_backward_prefetch.py tests/test_bpf_chunked.py" in RUN
    log = (BPC / "receipts" / "bpc-5090-1" / "logs" / "premise.log").read_text()
    assert "218 passed" in log and "skipped" not in log.split("218 passed")[1].split("\n")[0]


def test_the_piece_size_is_set_for_process_c_alone():
    assert re.search(r"^run_box S \"\"$", RUN, re.M) and re.search(r"^run_box C 16$", RUN, re.M)
    assert RUN.count('export E4B_BACKWARD_PREFETCH_CHUNK_MB="$chunk"') == 1
    assert RUN.count("unset E4B_BACKWARD_PREFETCH_CHUNK_MB") == 1
    assert RUN.count("env | grep -E '^E4B_' > \"$W/$p/env.txt\"") == 2
    # a lever in the starting environment (the knob included) refuses before anything runs
    assert "grep -E '^(E4B_|GNF4_|NF4_QLORA_)" in RUN and 'assert not os.environ.get("E4B_BACKWARD_PREFETCH_CHUNK_MB")' in RUN
    assert R.CHUNK_C == "16"


def test_the_runner_runs_part_a_then_the_gate_before_the_fetch_and_both_processes_after():
    a, gate = RUN.index("python bpc_micro.py --outdir"), RUN.index('python bpc_micro.py --gate "$W/micro.json"')
    closed = RUN.index('echo "PART B NOT RUN (Part A gate)')
    fetch = RUN.index('say "fetch $QWEN @$QWEN_REV"')
    s, c = RUN.index('run_box S ""\n'), RUN.index("run_box C 16\n")
    red = RUN.rindex("python bpc_reduce.py --dir")
    assert a < gate < closed < fetch < s < c < red
    # a closed gate reduces and finishes 0 before the fetch
    block = RUN[closed:fetch]
    assert "python bpc_reduce.py --dir" in block and "finish 0" in block and "snapshot_download" not in block


@pytest.mark.parametrize("a3_wait,want", [(0.3, 0), (4.5, 1)])
def test_the_gate_cli_opens_only_on_a1_and_a3_held(tmp_path, a3_wait, want):
    reps = []
    for _ in range(20):
        reps += [{"arm": "A1", "remaining_ms": 5.0, "wait_ms": 4.9, "span_ms": 30.0, "piece_ms": 6.0},
                 {"arm": "A2", "remaining_ms": 5.0, "wait_ms": 0.0, "span_ms": 25.5, "piece_ms": 6.0},
                 {"arm": "A3", "remaining_ms": 5.0, "wait_ms": a3_wait, "span_ms": 26.0, "piece_ms": 6 / 21}]
    f = tmp_path / "micro.json"
    f.write_text(json.dumps({"reps": reps, "compute": [25.0] * 20, "copy": [6.0] * 20, "gate": {"run": True}}))
    out = subprocess.run([sys.executable, str(BPC / "bpc_micro.py"), "--gate", str(f)], capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == want and "BPC_GATE" in out.stdout, out.stdout + out.stderr


def test_the_gate_cli_closes_on_a_missing_record(tmp_path):
    out = subprocess.run([sys.executable, str(BPC / "bpc_micro.py"), "--gate", str(tmp_path / "none.json")],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 1


def test_the_driver_hands_back_every_code_the_runner_finishes_with():
    """As BPH's: the launcher's host codes 13, 14, 17 and 18 pass through drive_tail on their own; every other finish code
    is registered with the driver, the floor's 33 among them."""
    finished = {int(x) for x in re.findall(r"\bfinish (\d+)", RUN)} - {0, 13, 14, 17, 18}
    driven = {int(x) for x in re.search(r'drive_finish "\$RUN_DIR/tc1" "\$NONCE" TC1 "([0-9 ]+)"', DRIVE).group(1).split()}
    assert finished == driven and 33 in finished, (sorted(finished), sorted(driven))


TEMPLATE_KEYS = {"agent_env", "command", "command_cwd", "download_gb", "est_usd", "expected_result", "failure_criteria",
                 "gpu", "guards", "hypothesis", "image", "lane_record", "max_download_usd_per_gb", "preregistration",
                 "provider", "ram", "role", "role_daily_ceiling", "run_id", "ssh_ready_s", "storage", "success_criteria",
                 "usd_per_hour", "wallclock_h", "work_id"}


def test_the_templates_guards_hold_and_host_choices_are_left_to_launch():
    m = json.loads((BPC / "bpc_manifest_template.json").read_text())
    knob = 'BPF_CHUNK_ENV = "E4B_BACKWARD_PREFETCH_CHUNK_MB"'
    for g in m["guards"]:
        if g["pattern"] == knob:
            # the change left this pull request with the reading (RESULTS-bpc.md): a launch from this tree must refuse
            assert g["path"] == "experts4bit_qlora/engines/offload.py" and knob not in (ROOT / g["path"]).read_text()
        else:
            assert g["pattern"] in (ROOT / g["path"]).read_text(), g
    assert any(g["pattern"] == knob for g in m["guards"])
    assert m["provider"] == "__FILLED_AT_LAUNCH__" and m["run_id"] == "__BPC_RUN_ID__"
    assert "HF_TOKEN_FILE=/dev/null " in m["command"]
    assert set(m) == TEMPLATE_KEYS, sorted(set(m) ^ TEMPLATE_KEYS)      # no host-specific key in the public template


def _bph_like(d, smoke=False, hexval="x", extra_records=0):
    os.makedirs(d, exist_ok=True)
    json.dump({"verdict": "VALID", "Q1": {"S": {"a": 1.07, "b": 1.06}, "verdict": "LICENSED"},
               "Q4": {"verdict": "NO_GAIN"}, "busy": {"class": "GPU-bound"},
               **{k: {"verdict": "HELD"} for k in R.IDENTITY}}, open(os.path.join(d, "verdict.json"), "w"))
    json.dump({"smoke": smoke, "arms": {t: {"steps": [{"losses_hex": [hexval], "grad_sha": t}]} for t in R.P5_TAGS}},
              open(os.path.join(d, "probe.json"), "w"))
    json.dump({"arms": {"off1": {"busy_s": 1.46, "n_device_records": 52549},
                        "on1": {"busy_s": 1.30, "n_device_records": 52549 + extra_records}}},
              open(os.path.join(d, "busy.json"), "w"))


def test_a_cpu_rehearsal_of_part_a_and_the_reducer_runs_and_is_never_a_reading(tmp_path):
    w = tmp_path / "tc1"
    out = subprocess.run([sys.executable, str(BPC / "bpc_micro.py"), "--outdir", str(w), "--smoke", "--rounds", "6"],
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0 and "BPC_MICRO_VERDICT" in out.stdout, out.stdout + out.stderr
    mic = json.loads((w / "micro.json").read_text())
    assert mic["smoke"] and len(mic["reps"]) == 30 and mic["gate"]["run"]
    _bph_like(w / "S")
    _bph_like(w / "C", extra_records=R.RECORDS_EXPECTED)
    (w / "S" / "env.txt").write_text("E4B_SHA=" + "a" * 40 + "\n")
    (w / "C" / "env.txt").write_text("E4B_SHA=" + "a" * 40 + "\nE4B_BACKWARD_PREFETCH_CHUNK_MB=16\n")
    out = subprocess.run([sys.executable, str(BPC / "bpc_reduce.py"), "--dir", str(w), "--out", str(w / "verdict.json")],
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0 and "BPC_VERDICT" in out.stdout, out.stdout + out.stderr
    v = json.loads((w / "verdict.json").read_text())
    assert v["verdict"] == "VOID" and any("smoke" in r for r in v["reasons"])
    assert [v["A"][a]["verdict"] for a in M.ARMS] == ["VOID"] * 5 and v["Q1"]["verdict"] == "NOT RUN (Part A gate)"
    # the same records with a measured (non-smoke) Part A read; the reducer recomputes A from the repetitions
    mic["smoke"] = False
    (w / "micro.json").write_text(json.dumps(mic))
    v = R.reduce(str(w))
    assert v["verdict"] == "READ" and [v["A"][a]["verdict"] for a in M.ARMS] == ["HELD"] * 5 and v["model"] == "H1b"
    assert v["Q1"]["verdict"] == "LICENSED" and v["P5"]["verdict"] == "HELD" and v["reporting"]["Q2_C"]["direction_met"]
    assert v["reporting"]["pieces_shown"]["delta"] == R.RECORDS_EXPECTED
