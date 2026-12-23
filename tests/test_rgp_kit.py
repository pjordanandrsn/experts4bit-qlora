"""Lane RGP's kit (bench/rgp/, #2333), kept as the record of the run: the reducer's and the box's self-tests; the box, the
reducer, the runner and the registration agree; the staged files are the ones the runner checks. The option the lane measured,
``route_group``, is no longer in the package, so the box script itself runs only at the commit it ran at (``RESULTS-rgp.md``).
"""
import hashlib
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RGP = os.path.join(ROOT, "bench", "rgp")
sys.path[:0] = [RGP, os.path.join(ROOT, "bench", "rpx"), os.path.join(ROOT, "bench", "p140")]

import rgp_reduce  # noqa: E402

STAGED = {"rgp_box.py": "rgp", "rgp_reduce.py": "rgp", "mechanism_cpu.py": "rgp", "rpx_box.py": "rpx", "p140_box.py": "p140",
          "host_facts.py": "common"}


def _read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


def _env():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_"))}
    return env | {"PYTHONPATH": ROOT + os.pathsep + env.get("PYTHONPATH", ""), "CUDA_VISIBLE_DEVICES": "",
                  "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}


def test_self_tests():
    assert rgp_reduce.self_test() == 0
    pytest.importorskip("torch")
    r = subprocess.run([sys.executable, os.path.join(RGP, "rgp_box.py"), "--self-test"], capture_output=True, text=True, timeout=300,
                       env=_env())
    assert r.returncode == 0 and "rgp_box self-test OK" in r.stdout, (r.stdout, r.stderr)


def test_a_box_script_that_left_nothing_reads_void(tmp_path):
    assert rgp_reduce.main(["--dir", str(tmp_path), "--out", str(tmp_path / "verdict.json")]) == 0
    out = json.loads((tmp_path / "verdict.json").read_text())
    assert out["verdict"] == "VOID" and out["claim"] is None and "no reading.json" in out["reasons"][0]
    assert all(out[f"P{i}"]["verdict"] == "VOID" for i in range(1, 7))


def test_the_box_and_the_reducer_agree():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import rgp_box as box
    assert box.ARMS == rgp_reduce.ARMS and all(box.order(s) == rgp_reduce.order(s) for s in range(18))
    assert (box.WARM, box.TIMED, box.PROBE_STEPS) == (rgp_reduce.WARM, rgp_reduce.TIMED, rgp_reduce.PROBE_STEPS)
    assert tuple(t for t, _, _ in box.PROBE) == rgp_reduce.PROBE
    assert json.loads(json.dumps(box.recipe())) == rgp_reduce.RECIPE
    assert box.KW == {"1off": {}, "1on": {}, "Ron": {"route_group": 4}, "4on": {"moe_group": 4}}


def test_the_runner_stages_and_pins_what_is_registered():
    run = _read("bench", "rgp", "rgp_run.sh")
    listed = dict(reversed(line.split()) for line in _read("bench", "rgp", "staged.sha256").splitlines())
    assert set(listed) == set(STAGED)
    for name, lane in STAGED.items():
        with open(os.path.join(ROOT, "bench", lane, name), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == listed[name], f"{name}: staged.sha256 is stale"
        assert f" {name} " in re.search(r"^for f in (staged.sha256 .*); do", run, re.M).group(0), name
    pins = rgp_reduce.PINS
    assert f"GNF4_PIN={pins['gnf4_commit']}" in run and f"QWEN_REV={pins['model_revision']}" in run
    assert f"TORCH_WANT={pins['torch']}" in run and f'"transformers=={pins["transformers"]}"' in run
    assert "export CUBLAS_WORKSPACE_CONFIG=:4096:8" in run
    drive = _read("bench", "rgp", "rgp_drive.sh")
    codes = {int(c) for c in re.findall(r"finish (\d+)", run)}
    registered = {int(c) for c in re.search(r'TC1 "([\d ]+)"', drive).group(1).split()}
    assert codes - {0} == registered | {13, 18}                  # the driver passes the two host codes through itself
    for f in ("rgp_run.sh", "rgp_drive.sh"):
        assert subprocess.run(["bash", "-n", os.path.join(RGP, f)]).returncode == 0
    good = {"HF_TOKEN_FILE": "/dev/null", "GNF4_SHA": pins["gnf4_commit"], "TC1_RUNNER": "rgp_run.sh"}
    for k, v in (("HF_TOKEN_FILE", "/some/token"), ("GNF4_SHA", "1" * 40), ("GNF4_SHA", None), ("TC1_RUNNER", "tc1_run.sh"),
                 ("TC1_RUNNER", None)):                                              # refused here, before anything reaches a box
        env = {a: b for a, b in {**good, k: v}.items() if b is not None}
        r = subprocess.run(["bash", os.path.join(RGP, "rgp_drive.sh")], capture_output=True, text=True, env={"PATH": os.environ["PATH"], **env})
        assert r.returncode == 78 and f"[rgp_drive] refusing: {k}" in r.stderr, (env, r.stderr)
