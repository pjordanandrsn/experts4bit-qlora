"""Lane XOF's kit (bench/xof/, XOF-PREREG.md, #2292): the reducer's and the box's self-tests; the sources the kit imports,
pinned to the bytes the registration cites; the reducer's statistics are XNF's own objects; the registered counts and the
power table; the runner as XNF's by named substitution; the manifest template; and a CPU rehearsal of the real box script
(both processes) on a tiny OLMoE and of the real reducer."""
import hashlib
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XOF = os.path.join(ROOT, "bench", "xof")
XNF = os.path.join(ROOT, "bench", "xnf")
for _p in (XOF, XNF, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import xnf_reduce  # noqa: E402
import xof_power  # noqa: E402
import xof_reduce  # noqa: E402
from manifest_guard import holds  # noqa: E402


def _read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


PREREG = _read("bench", "xof", "XOF-PREREG.md")
AMEND1 = _read("bench", "xof", "XOF-PREREG-AMENDMENT-1.md")
RUNNER = _read("bench", "xof", "xof_run.sh")


def test_reducer_self_test():
    r = subprocess.run([sys.executable, os.path.join(XOF, "xof_reduce.py"), "--self-test"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and "xof_reduce self-test OK" in r.stdout, r.stdout + r.stderr


def test_box_self_test():
    pytest.importorskip("torch")
    r = subprocess.run([sys.executable, os.path.join(XOF, "xof_box.py"), "--self-test"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and "xof_box self-test OK" in r.stdout, r.stdout + r.stderr


# The sources the kit imports unchanged, at the bytes XOF-PREREG.md cites (main at 5074728f).
SOURCES = {
    ("bench", "xnf", "xnf_box.py"): "5e0f89ae56f384504db50f4f3426fd31164b16d5ed65435a508e0048b1acfcfd",
    ("bench", "xnf", "xnf_reduce.py"): "219302d3e5dbc5be63494533054c0181e0c76d881c38e97705977fbdd6ea4e4d",
    ("bench", "xfr", "xfr_box.py"): "eda30bfff5c4a56a0bd5d7bddce50483f9b9b74dd209cdd67223abc3d538b64e",
    ("bench", "frl", "frl_router.py"): "d7626f7760fd7a8fdf17f2a14120f930ddf80514c97b68bede4062f6738b8d7d",
    ("bench", "xmb", "xmb_box.py"): "ca889a865a149f7175f6a127320bea49a9fa84ea5a6c7868d9efde6de975dfd2",
    ("bench", "p140", "p140_box.py"): "47e887de17a3827e503199a4fba18464f7012290d23e81d0a5ed2b82cde7368a",
}


def test_the_imported_sources_are_the_registered_bytes():
    for parts, want in SOURCES.items():
        with open(os.path.join(ROOT, *parts), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == want, parts
        assert want in PREREG, parts


def test_the_statistics_are_xnfs_own_objects():
    for name in ("contrast", "sd_interval", "welch", "t_ppf", "_spearman"):
        assert getattr(xof_reduce, name) is getattr(xnf_reduce, name), name
    assert "def contrast" not in _read("bench", "xof", "xof_reduce.py")


def test_the_reducer_holds_the_registered_counts():
    R = xof_reduce
    assert (R.K, R.N_LAYERS, R.STAGE0, R.STEADY, R.BAR, R.G1_BAR, R.G2_BAR) == (20, 16, 32, 31, 0.02, 1e-2, 0.9)
    assert R.CLS == "OlmoeForCausalLM" and R.GROUPS == (1, 2, 4) and R.B_GROUPS == (1,) and R.ROUND_S_B == 60
    assert [R.expected_router_calls(g) for g in (1, 2, 4)] == [280, 144, 76]
    assert R.expected_xmb(2) == {"dispatches": 64, "micro_batches": 128}
    assert R.expected_xmb(4) == {"dispatches": 32, "micro_batches": 128}
    for frag in ("**K = 20**", "32 at step 0 and 31 after", "(280, 144 and 76 at `g` = 1, 2,", "16 patched modules",
                 "`t1 = 1.6860` and `t2 = 2.0244` on 38 df", "`ROUND_S_B` = 60 s", "at least 1,800 s away"):
        assert frag in PREREG, frag
    assert R.PINS["model_revision"] in PREREG and f"MODEL_REV={R.PINS['model_revision']}" in RUNNER
    assert {R.ANSWER[k] for k in ("NOISE", "WITHIN_BAR_SHIFT")} == {"PASSES"}
    assert R.ANSWER["SHIFT_UNSIZED"] == R.ANSWER["UNRESOLVED"] == "NOT_PLACED" and R.ANSWER["BEYOND_BAR"] == "BEYOND_BAR"


def test_the_power_table_is_the_scripts():
    got = xof_power.table()
    for line in got.splitlines()[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        sigma = cells[0]
        row = next(ln for ln in PREREG.splitlines() if ln.startswith(f"| {sigma} |"))
        assert [c.strip() for c in row.strip("|").split("|")] == cells, sigma


def test_the_runner_is_xnfs_by_named_substitution():
    xnf = _read("bench", "xnf", "xnf_run.sh")
    for line in ("GNF4_PIN=30adb1bfa76f95f9ce4a4c29734b8f36de907eca", "TORCH_WANT=2.8.0+cu128",
                 "DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5", "FR.refuse_kernels()",
                 'assert FR.VARIANTS == ("bf16", "fp32"), FR.VARIANTS'):
        assert line in xnf and line in RUNNER, line
    # Amendment 1, A1.5: XMF's OLMoE premise (82: XNF's three files, 72, plus test_rpf_families.py)
    assert re.search(r"^PREMISE_PASSED=72 ", xnf, re.M) and re.search(r"^PREMISE_PASSED=82 ", RUNNER, re.M)
    assert "tests/test_rpf_families.py -q -rs -p no:cacheprovider" in RUNNER and "82 must pass" in AMEND1
    assert re.search(r"^MIN_DISK_GB=60$", RUNNER, re.M) and re.search(r"^MIN_RAM_GB=64 ", RUNNER, re.M) and "MODEL=allenai/OLMoE-1B-7B-0924-Instruct;" in RUNNER
    for f in ("xof_box.py", "xof_reduce.py", "xnf_box.py", "xnf_reduce.py", "xfr_box.py", "frl_router.py", "xmb_box.py",
              "p140_box.py", "data.json"):
        assert f in RUNNER.split("for f in ", 1)[1].split(";", 1)[0], f
    assert "box fp32" in RUNNER and 'box bf16 "$B_ALARM" "$B_DEADLINE"' in RUNNER and "-ge 1800 ]" in RUNNER
    assert "python xof_reduce.py --dir" in RUNNER and "xnf_box.py --router" not in RUNNER
    assert "Qwen/Qwen3-30B-A3B" not in RUNNER


def test_the_runner_carries_amendment_1():
    """A1.4 and A1.6: the registered run ids and a numeric deadline (9), CUBLAS_WORKSPACE_CONFIG unset, the fetch alarm
    3,600 s, the fp32 window of at least 3,000 s (40), and the class refusal (box 4) finished as 9 without the reducer."""
    assert "xof-olmoe-5090-[1-3]) ;;" in RUNNER and 'RUN ID REFUSED' in RUNNER and "DEADLINE REFUSED" in RUNNER
    assert re.search(r"^unset CUBLAS_WORKSPACE_CONFIG$", RUNNER, re.M)
    assert "alarm 3600; exec @ARGV' python -c" in RUNNER and "alarm 1800; exec @ARGV' python -c" not in RUNNER
    assert '[ "$F_WINDOW" -ge 3000 ] ||' in RUNNER and "finish 40" in RUNNER
    cls = RUNNER.split('if [ "$frc" = 4 ]; then', 1)[1].split("\nfi\n", 1)[0]
    assert "finish 9" in cls and "REFUSAL" in cls
    assert RUNNER.index('if [ "$frc" = 4 ]; then') < RUNNER.index("python xof_reduce.py --dir")
    for frag in ("**3,000 s**", "exit **4**", "finishes with **9**", "**3,600 s**", "**UNTESTED**", "A1.1", "A1.3"):
        assert frag in AMEND1, frag


def test_manifest_template():
    m = json.loads(_read("bench", "xof", "xof_manifest_template.json"))
    assert m["work_id"] == "experts4bit-qlora#2292" and m["gpu"] == "RTX 5090" and m["usd_per_hour"] == 1.0
    assert m["wallclock_h"] == 2.5 and m["download_gb"] == 20 and m["lane_record"]["worst_usd"] == 2.9
    assert abs(m["wallclock_h"] * m["usd_per_hour"] + m["download_gb"] * m["max_download_usd_per_gb"] - 2.9) < 1e-9
    assert m["lane_record"]["min_disk_gb"] == 60 and m["lane_record"]["lane_ceiling_usd"] == 8.0
    assert {e["machine_id"] for e in m["exclude_vast_machines"]} == {"56838", "34917", "140737", "19317"}
    for g in m["guards"]:
        assert holds(g["pattern"], _read(*g["path"].split("/"))), g
    names = m["command"].split('TC1_EXTRA_STAGE="', 1)[1].split('"', 1)[0].split()
    for f in ("bench/xof/xof_run.sh", "bench/xof/xof_box.py", "bench/xof/xof_reduce.py", "bench/xnf/xnf_box.py",
              "bench/xnf/xnf_reduce.py", "bench/xfr/xfr_box.py", "bench/frl/frl_router.py", "bench/xmb/xmb_box.py",
              "bench/p140/p140_box.py", "$HOME/p140-data/data.json"):
        assert f in names, f
    assert "TC1_RUNNER=xof_run.sh" in m["command"] and "GNF4_SHA=" + xof_reduce.PINS["gnf4_commit"] in m["command"]


# ------------------------------------------------------------------------------------------------- the rehearsal --

def test_cpu_rehearsal_of_both_processes_and_the_reducer(tmp_path):
    """The real box script on CPU (``--smoke``: fp32, nothing pinned, no fused path; one round) on a tiny OLMoE, under the
    fp32 router and then the bf16 router, then the real reducer. Each process writes its warm-up, its arms and its receipt;
    the fp32 arms count each layer's router calls as registered; the reducer VOIDs the rehearsal and names why."""
    pytest.importorskip("bitsandbytes")
    from test_xff_kit import TINY_LAYERS, _tiny_checkpoint

    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    _tiny_checkpoint("olmoe", str(model_dir))
    rows = [{"instruction": f"say {i % 7} things", "input": "", "output": f"ok {i}"} for i in range(400)]
    (tmp_path / "data.json").write_text(json.dumps(rows))
    out = tmp_path / "out"
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_", "FRL_"))}
    nok = tmp_path / "nokernels"                         # the box installs no kernels package (FRL's switch refuses one)
    nok.mkdir()
    (nok / "sitecustomize.py").write_text('import sys\nsys.modules["kernels"] = None\n')
    env["PYTHONPATH"] = os.pathsep.join([str(nok), ROOT, env.get("PYTHONPATH", "")])
    env["CUDA_VISIBLE_DEVICES"] = ""
    layers = TINY_LAYERS
    shas = None
    for router, tags in (("fp32", ("F1-01", "F2-01", "F4-01")), ("bf16", ("B1-01",))):
        r = subprocess.run([sys.executable, os.path.join(XOF, "xof_box.py"), "--smoke", "--smoke-rounds", "1", "--router",
                            router, "--model", str(model_dir), "--data", str(tmp_path / "data.json"), "--outdir", str(out),
                            "--revision", "tiny"], capture_output=True, text=True, timeout=1800, env=env)
        assert r.returncode == 0, (router, r.stdout[-3000:], r.stderr[-3000:])
        assert "XOF_LOAD" in r.stdout and '"class": "OlmoeForCausalLM"' in r.stdout
        warm = json.loads((out / f"warmup_{router}.json").read_text())
        assert warm["error"] is None and [c["moe_group"] for c in warm["calls"]] == [1, 2, 4] and warm["router"] == router
        assert warm["recipe"] == json.loads(json.dumps(xof_reduce.RECIPE)) and warm["model_class"] == "OlmoeForCausalLM"
        assert re.fullmatch(r"[0-9a-f]{64}", warm["plan_sha256"]) and re.fullmatch(r"[0-9a-f]{64}", warm["held_sha256"])
        shas = shas if router == "bf16" else (warm["plan_sha256"], warm["held_sha256"])
        assert (warm["plan_sha256"], warm["held_sha256"]) == shas          # A1.1: the two processes agree
        for tag in tags:
            a = json.loads((out / f"arm_{tag}.json").read_text())
            g = int(tag[1])
            assert a["adapter_sha_at_start"] == a["adapter_sha_snapshot"] == warm["adapter_sha_snapshot"]
            assert len(a["steps"]) == 34 and "oom" not in a and "error" not in a, tag
            assert a["heldout_hex"] == float(a["heldout"]).hex() and a["moe_group"] == g and a["router"] == router
            assert a["model_class"] == "OlmoeForCausalLM"
            assert all(s["kernel"]["FAST_TRAIN_STATS"] == {"det_gather": 0} for s in a["steps"])
            want = {"dispatches": 0, "micro_batches": 0} if g == 1 else {"dispatches": 2 * layers * -(-4 // g),
                                                                           "micro_batches": 2 * layers * 4}
            assert all(s["xmb"] == want for s in a["steps"]), (tag, a["steps"][0]["xmb"])
            calls = [xof_reduce.expected_router_calls(g)] * layers if router == "fp32" else [None] * layers
            assert a["router_calls"] == calls, (tag, a["router_calls"])
            assert a["steps"][0]["grads_vs_ref"]["n_tensors"] > 0
        assert not (out / f"arm_{tags[0][0]}1-02.json").exists()
        rr = json.loads((out / f"router_{router}.json").read_text())
        assert rr["variant"] == router and rr["rounds_run"] == 1 and rr["stopped_by_deadline"] is False
        ev = rr["receipt"]["evidence"]
        assert len(ev) == layers and all(e["rebound"] == (router == "fp32") for e in ev)
        if router == "fp32":
            assert all(e["weight_bits_equal"] and e["logits_dtypes"] == ["torch.float32"] for e in ev)
    v = subprocess.run([sys.executable, os.path.join(XOF, "xof_reduce.py"), "--dir", str(out), "--out",
                        str(out / "verdict.json")], capture_output=True, text=True, timeout=300)
    assert v.returncode == 0, v.stderr
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["verdict"] == "VOID" and verdict["bf16"]["status"] == "UNTESTED"
    rs = verdict["reasons"]
    assert any("patched 0, not 16" in x for x in rs) and any("off-pin" in x for x in rs)
    assert any("arm F1-02 is missing" in x for x in rs)


def test_the_class_check_refuses_another_model(tmp_path):
    """A checkpoint of another class is refused after the load, exit 3, before the warm-up writes anything."""
    pytest.importorskip("bitsandbytes")
    from test_xff_kit import _tiny_checkpoint

    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    _tiny_checkpoint("mixtral", str(model_dir))
    (tmp_path / "data.json").write_text(json.dumps([{"instruction": "x", "input": "", "output": "y"}] * 400))
    out = tmp_path / "out"
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_", "FRL_"))}
    nok = tmp_path / "nokernels"
    nok.mkdir()
    (nok / "sitecustomize.py").write_text('import sys\nsys.modules["kernels"] = None\n')
    env["PYTHONPATH"] = os.pathsep.join([str(nok), ROOT, env.get("PYTHONPATH", "")])
    env["CUDA_VISIBLE_DEVICES"] = ""
    r = subprocess.run([sys.executable, os.path.join(XOF, "xof_box.py"), "--smoke", "--smoke-rounds", "1", "--router", "fp32",
                        "--model", str(model_dir), "--data", str(tmp_path / "data.json"), "--outdir", str(out),
                        "--revision", "tiny"], capture_output=True, text=True, timeout=900, env=env)
    assert r.returncode == 4 and "XOF_REFUSED" in r.stdout and "MixtralForCausalLM" in r.stdout, r.stdout[-2000:]
    assert not (out / "warmup_fp32.json").exists()


def _bf16_rehearsal(tmp_path, deadline, clock_after=None):
    """The bf16 process on CPU with ``--deadline-epoch``; with ``clock_after`` (a file name), a test-only clock that jumps
    a million seconds once that arm record exists, so 'one arm's room' is exact rather than timed."""
    pytest.importorskip("bitsandbytes")
    from test_xff_kit import _tiny_checkpoint

    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    _tiny_checkpoint("olmoe", str(model_dir))
    rows = [{"instruction": f"say {i % 7} things", "input": "", "output": f"ok {i}"} for i in range(400)]
    (tmp_path / "data.json").write_text(json.dumps(rows))
    out = tmp_path / "out"
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_", "FRL_"))}
    site = tmp_path / "site"
    site.mkdir()
    lines = ['import sys\nsys.modules["kernels"] = None\n']
    if clock_after:
        lines.append("import os, time\n_real = time.time\n"
                     f"time.time = lambda: _real() + (1e6 if os.path.exists({str(out / clock_after)!r}) else 0.0)\n")
    (site / "sitecustomize.py").write_text("".join(lines))
    env["PYTHONPATH"] = os.pathsep.join([str(site), ROOT, env.get("PYTHONPATH", "")])
    env["CUDA_VISIBLE_DEVICES"] = ""
    r = subprocess.run([sys.executable, os.path.join(XOF, "xof_box.py"), "--smoke", "--smoke-rounds", "3", "--router", "bf16",
                        "--model", str(model_dir), "--data", str(tmp_path / "data.json"), "--outdir", str(out),
                        "--revision", "tiny", "--deadline-epoch", str(deadline)], capture_output=True, text=True,
                       timeout=1800, env=env)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    return out, r.stdout


def test_cpu_rehearsal_bf16_deadline_in_the_past(tmp_path):
    """Amendment 1's m4: a deadline already past stops the bf16 process before its first arm, and its receipt says so."""
    import time
    out, stdout = _bf16_rehearsal(tmp_path, time.time() - 10)
    assert "XOF_DEADLINE the bf16 process stops before B1-01" in stdout
    assert not list(out.glob("arm_B1-*.json"))
    rr = json.loads((out / "router_bf16.json").read_text())
    assert rr["stopped_by_deadline"] is True and rr["rounds_run"] == 0


def test_cpu_rehearsal_bf16_one_arms_room(tmp_path):
    """Amendment 1's m4: room for one arm runs B1-01 and stops before B1-02, and the receipt records the deadline stop
    (the reducer's reading of fewer than 20 draws, UNTESTED, is its self-test's)."""
    import time
    out, stdout = _bf16_rehearsal(tmp_path, time.time() + 1e5, clock_after="arm_B1-01.json")
    assert (out / "arm_B1-01.json").exists() and not (out / "arm_B1-02.json").exists()
    assert "XOF_DEADLINE the bf16 process stops before B1-02" in stdout
    rr = json.loads((out / "router_bf16.json").read_text())
    assert rr["stopped_by_deadline"] is True and rr["rounds_run"] == 1
