"""Lane FRP's kit (bench/frp/, FRP-PREREG.md, #2297): the reducer's and the box's self-tests; the runner as XOF's by named
substitution with FRP's premise, floors and processes; the premise count against the real collection; the manifest template
(its guards hold, no host terms); and a CPU rehearsal of the real box script (both processes) on a tiny OLMoE and of the real
reducer."""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRP = os.path.join(ROOT, "bench", "frp")
XNF = os.path.join(ROOT, "bench", "xnf")
for _p in (FRP, XNF, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import frp_reduce  # noqa: E402
import xnf_reduce  # noqa: E402
from manifest_guard import holds  # noqa: E402


def _read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


PREREG = _read("bench", "frp", "FRP-PREREG.md")
AMEND1 = _read("bench", "frp", "FRP-PREREG-AMENDMENT-1.md")
RUNNER = _read("bench", "frp", "frp_run.sh")
TEMPLATE = json.loads(_read("bench", "frp", "frp_manifest_template.json"))


def test_reducer_self_test():
    r = subprocess.run([sys.executable, os.path.join(FRP, "frp_reduce.py"), "--self-test"], capture_output=True, text=True)
    assert r.returncode == 0 and "frp_reduce self-test OK" in r.stdout, r.stdout + r.stderr


def test_box_self_test():
    pytest.importorskip("torch")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([ROOT, os.environ.get("PYTHONPATH", "")])}
    r = subprocess.run([sys.executable, os.path.join(FRP, "frp_box.py"), "--self-test"], capture_output=True, text=True,
                       env=env)
    assert r.returncode == 0 and "frp_box self-test OK" in r.stdout, r.stdout + r.stderr


def test_the_statistics_are_xnfs_own_objects():
    assert frp_reduce.contrast is xnf_reduce.contrast and frp_reduce.sd_interval is xnf_reduce.sd_interval


def test_the_reducer_holds_the_registered_numbers():
    R = frp_reduce
    assert (R.K, R.BAR, R.COST_BAR, R.S4_BAR, R.N_LAYERS, R.G1_BAR, R.G2_BAR) == (20, 0.02, 1.03, 1.20, 16, 1e-2, 0.9)
    assert (R.expected_router_calls(1), R.expected_router_calls(4)) == (280, 76)
    assert [list(v) for v in R.HALVES.values()] == [list(range(1, 11)), list(range(11, 21))]
    for text in ("**PASSES** on NOISE or WITHIN_BAR_SHIFT", "**BYTE_EQUAL** iff", "**NO_COST** iff `c_a <= 1.03`",
                 "**FASTER** iff `s_a >= 1.20`", "280 at `g = 1`, 76 at `g = 4`", "56 GiB host RAM",
                 "Odd rounds run `P1 P4 B1`, even rounds `B1 P4 P1`"):
        assert text in PREREG, text


def test_the_reducer_holds_amendment_1():
    R = frp_reduce
    assert R.SELF_PAIR == (0.98, 1.02) and R.COPIES == ("frp_box.py", "fp32_router.py")
    for hexes in R.XOF_STEP0.values():
        assert f"`{' '.join(hexes)}`" in AMEND1, hexes
    for text in ("lie in **[0.98, 1.02]**, inclusive", "question 2 is **UNTESTED**", "**Questions 1 and 3 still read**",
                 "must differ from `P1`'s", "less `copy_bytes`", "**The host RAM floor returns to 64 GiB,**",
                 "**26.2-35.7 s** per arm", "`copies`", "requires_grad"):
        assert text in AMEND1, text


def test_public_texts_carry_no_host_terms():
    """Jordan, 2026-12-18: no provider names, machine ids, pin lists or provider prices in the lane's public text."""
    texts = {"FRP-PREREG-AMENDMENT-1.md": AMEND1, "frp_run.sh": RUNNER, "frp_box.py": _read("bench", "frp", "frp_box.py"),
             "frp_reduce.py": _read("bench", "frp", "frp_reduce.py")}
    for name, text in texts.items():
        low = text.lower()
        for word in ("vast", "runpod", "arrakis", "machine id", "exclude_"):
            assert word not in low, (name, word)


def test_the_runner_is_xofs_by_named_substitution():
    for want in ("lane FRP, BOX side", "frp-olmoe-5090-[1-3]) ;;", "PREMISE_PASSED=109 ", "MIN_RAM_GB=64 ", "MIN_DISK_GB=60",
                 "tests/test_fp32_router.py tests/test_layer_major_xmb.py", "python frp_box.py --process \"$1\"",
                 "box pkg \"$P_ALARM\"", "box frl \"$F_ALARM\" \"$F_DEADLINE\"", "fp32_router as F",
                 "python frp_reduce.py --dir \"$W\"", "finish 40", "unset CUBLAS_WORKSPACE_CONFIG"):
        assert want in RUNNER, want
    assert not re.search(r"xof_box|xof_reduce|--router ", RUNNER)


def test_the_premise_count_is_the_collection():
    """XOF's 82 plus every test this lane's premise adds (tests/test_fp32_router.py), counted as pytest collects them."""
    pytest.importorskip("transformers")
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                        os.path.join(ROOT, "tests", "test_fp32_router.py")], capture_output=True, text=True, cwd=ROOT)
    m = re.search(r"(\d+) tests? collected", r.stdout)
    assert m, r.stdout[-2000:]
    assert 82 + int(m.group(1)) == 109


def test_manifest_template():
    m = TEMPLATE
    assert m["run_id"] == "__FRP_RUN_ID__" and m["work_id"] == "experts4bit-qlora#2297"
    assert m["command"].startswith("HF_TOKEN_FILE=/dev/null ") and "TC1_RUNNER=frp_run.sh" in m["command"]
    assert m["ram"] == 64 and m["lane_record"]["min_disk_gb"] == 60 and m["usd_per_hour"] == 1.0
    assert m["lane_record"]["worst_usd"] == 2.9 and m["lane_record"]["lane_ceiling_usd"] == 8.0
    assert m["lane_record"]["run_ids"] == ["frp-olmoe-5090-1", "frp-olmoe-5090-2", "frp-olmoe-5090-3"]
    for g in m["guards"]:
        assert holds(g["pattern"], _read(*g["path"].split("/"))), g
    text = json.dumps(m).lower()
    for word in ("vast", "runpod", "arrakis", "machine", "exclude", "pin_"):
        assert word not in text, word          # host terms live only in the private manifest


def test_cpu_rehearsal_of_both_processes_and_the_reducer(tmp_path):
    """The real box script on CPU (``--smoke``: fp32, nothing pinned, no fused path; one round) on a tiny OLMoE: the
    package process (P1, P4, B1, toggling the option) and the bench-switch process (F1-01, F4-01); then the real reducer,
    which VOIDs the rehearsal and names why."""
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
    for process, tags in (("pkg", ("P1-01", "P4-01", "B1-01")), ("frl", ("F1-01", "F4-01"))):
        r = subprocess.run([sys.executable, os.path.join(FRP, "frp_box.py"), "--smoke", "--smoke-rounds", "1",
                            "--process", process, "--model", str(model_dir), "--data", str(tmp_path / "data.json"),
                            "--outdir", str(out), "--revision", "tiny"], capture_output=True, text=True, timeout=1800,
                           env=env)
        assert r.returncode == 0, (process, r.stdout[-3000:], r.stderr[-3000:])
        assert "FRP_LOAD" in r.stdout and '"class": "OlmoeForCausalLM"' in r.stdout
        warm = json.loads((out / f"warmup_{process}.json").read_text())
        assert warm["error"] is None and [c["moe_group"] for c in warm["calls"]] == [1, 2, 4] and warm["process"] == process
        assert warm["recipe"] == json.loads(json.dumps(frp_reduce.RECIPE)) and warm["model_class"] == "OlmoeForCausalLM"
        shas = shas or (warm["plan_sha256"], warm["held_sha256"])
        assert (warm["plan_sha256"], warm["held_sha256"]) == shas
        for tag in tags:
            a = json.loads((out / f"arm_{tag}.json").read_text())
            g = int(tag[1])
            assert a["adapter_sha_at_start"] == a["adapter_sha_snapshot"] == warm["adapter_sha_snapshot"]
            assert len(a["steps"]) == 34 and "oom" not in a and "error" not in a, tag
            assert a["moe_group"] == g and a["option"] == frp_reduce.option_on(tag)
            want = {"dispatches": 0, "micro_batches": 0} if g == 1 else {"dispatches": 2 * layers * -(-4 // g),
                                                                           "micro_batches": 2 * layers * 4}
            assert all(s["xmb"] == want for s in a["steps"]), (tag, a["steps"][0]["xmb"])
            calls = [frp_reduce.expected_router_calls(g)] * layers if frp_reduce.option_on(tag) else [None] * layers
            assert a["router_calls"] == calls, (tag, a["router_calls"])
            assert all(isinstance(s["wall_s"], float) for s in a["steps"])
        if process == "pkg":
            rr = json.loads((out / "router_pkg.json").read_text())
            assert rr["rounds_run"] == 1 and rr["toggles"] == ["off"] and rr["enable"]["layers"] == layers
            assert rr["enable"]["copy_bytes"] > 0 and all(len(rr["copies"][n]) == 64 for n in frp_reduce.COPIES)
            p1 = json.loads((out / "arm_P1-01.json").read_text())
            assert p1["steps"][0]["grads_vs_ref"]["cosine"] == pytest.approx(1.0)   # the reference arm
        else:
            rr = json.loads((out / "router_frl.json").read_text())
            assert rr["rounds_run"] == 2 and rr["stopped_by_deadline"] is False
            assert all(e["rebound"] for e in rr["receipt"]["evidence"])
    # on CPU in fp32 the option and the switch compute the same thing: step 0 matches byte for byte
    for p, f in (("P1-01", "F1-01"), ("P4-01", "F4-01")):
        hp = json.loads((out / f"arm_{p}.json").read_text())["step0_hex"]
        hf = json.loads((out / f"arm_{f}.json").read_text())["step0_hex"]
        assert hp == hf, (p, hp, hf)
    v = subprocess.run([sys.executable, os.path.join(FRP, "frp_reduce.py"), "--dir", str(out), "--out",
                        str(out / "verdict.json")], capture_output=True, text=True, timeout=300)
    assert v.returncode == 0, v.stderr
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["verdict"] == "VOID"
    rs = verdict["reasons"]
    assert any("patched 0, not 16" in x for x in rs) and any("arm P1-02 is missing" in x for x in rs)


def test_the_class_check_refuses_another_model(tmp_path):
    pytest.importorskip("bitsandbytes")
    from test_xff_kit import _tiny_checkpoint

    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    _tiny_checkpoint("mixtral", str(model_dir))
    (tmp_path / "data.json").write_text(json.dumps([{"instruction": "x", "input": "", "output": "y"}] * 400))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_", "FRL_"))}
    nok = tmp_path / "nokernels"
    nok.mkdir()
    (nok / "sitecustomize.py").write_text('import sys\nsys.modules["kernels"] = None\n')
    env["PYTHONPATH"] = os.pathsep.join([str(nok), ROOT, env.get("PYTHONPATH", "")])
    env["CUDA_VISIBLE_DEVICES"] = ""
    r = subprocess.run([sys.executable, os.path.join(FRP, "frp_box.py"), "--smoke", "--smoke-rounds", "1", "--process",
                        "pkg", "--model", str(model_dir), "--data", str(tmp_path / "data.json"), "--outdir", str(tmp_path),
                        "--revision", "tiny"], capture_output=True, text=True, timeout=900, env=env)
    assert r.returncode == 4 and "FRP_REFUSED" in r.stdout, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
