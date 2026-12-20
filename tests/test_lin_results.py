# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane LIN's committed reading (bench/lin/RESULTS-lin.md): the verdict over the six study boxes, and each box's own,
re-derive from the committed receipts with the committed reducer, byte for byte; every receipt directory accounts for
every file; the staged kit copies are the launch commit's files; the study boxes ran the lane head on the fused path;
the reading is the one RESULTS states; and the two claim rows the registration grants land with its numbers."""
import contextlib
import hashlib
import importlib.util
import io
import json
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LIN = REPO / "bench" / "lin"
R = LIN / "receipts"
HEAD = "075528334c9935ea9b22d648ce0d9a690c0af6ed"          # registration/lin at the launch: main 2d22a5ba merged in
TREE = "7d4379a916d31797d58f73e5c00b138d503358a3"          # its package tree (the feature's lora.py on main's 0.60.0)
PRE1_HEAD = "93b611c7b40a3ff0563c830ecb579c571ae44cec"     # lin-pre-1's launch commit (Amendments 1 and 2's kit)
VERDICT_SHA = "eab75bf73909c114ed5995c4a84f8743cf4e8cee7fd8418b39cfd9066208fb38"
STUDY = [f"lin-s{s}-{r}-h100nvl-1" for s in (0, 1, 2) for r in ("r24", "r816")]
RUNS = ["lin-pre-1", "lin-pre-2"] + STUDY
COUNTS = {"lin-pre-1": (32, 20), "lin-pre-2": (33, 20), **{b: (41, 18) for b in STUDY}}
STAGED = {"lin_measure.py": "bench/lin/lin_measure.py", "lin_reduce.py": "bench/lin/lin_reduce.py",
          "lin_run.sh": "bench/lin/lin_run.sh", "lin_plan.py": "bench/lin/lin_plan.py",
          "tc1_arm.py": "bench/tc1/tc1_arm.py", "tc1_reduce.py": "bench/tc1/tc1_reduce.py",
          "tc1_run.sh": "bench/tc1/tc1_run.sh", "tp4_alpaca.py": "bench/tp4/tp4_alpaca.py",
          "n9_datasets.py": "bench/h2h-20260906/tp2/n9_datasets.py"}
COST = {"lin-pre-1": "3.386", "lin-pre-2": "0.797", "lin-s0-r24-h100nvl-1": "4.581", "lin-s0-r816-h100nvl-1": "5.446",
        "lin-s1-r24-h100nvl-1": "5.555", "lin-s1-r816-h100nvl-1": "5.489", "lin-s2-r24-h100nvl-1": "5.547",
        "lin-s2-r816-h100nvl-1": "5.378"}
CLAIMS = ("e4b.train.lin.init-scale.qwen36.h100nvl.2026-12-20", "e4b.train.lin.init-heldout.qwen36.h100nvl.2026-12-20")


def _sums(path):
    out = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            digest, name = line.split("  ", 1)
            out[name] = digest
    return out


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(path):
    return json.loads(path.read_text())


def _results():
    return (LIN / "RESULTS-lin.md").read_text()


def _reducer():
    spec = importlib.util.spec_from_file_location("lin_reduce_lin_results", LIN / "lin_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reduce(dirs, out):
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert _reducer().main([*map(str, dirs), "--lane-head", HEAD, "--lane-tree", TREE, "--out", str(out)]) == 0
    return stdout.getvalue().splitlines()


@pytest.mark.parametrize("run", RUNS)
def test_every_file_is_accounted_for_and_the_committed_ones_are_the_stores(run):
    d = R / run
    sums, store_only = _sums(d / "SHA256SUMS"), _sums(d / "STORE-ONLY.sha256")
    committed = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()}
    committed -= {"README.md", "SHA256SUMS", "STORE-ONLY.sha256"}
    assert (len(sums), len(store_only)) == COUNTS[run]
    assert not committed & store_only.keys()
    assert committed | store_only.keys() == sums.keys()
    for path in committed:
        assert _sha((d / path).read_bytes()) == sums[path], path
    for path, digest in store_only.items():
        assert sums[path] == digest, path
    for name in ["versions.txt", "ds_manifest.json", "TC1_RUN_NONCE"] + [n for n in STAGED if n in sums]:
        assert name in store_only, name
    assert ("registration.json" in store_only) == (run == "lin-pre-1")


@pytest.mark.parametrize("run", RUNS)
def test_no_committed_receipt_carries_a_carriage_return_a_gpu_uuid_or_a_home_path(run):
    for path in (R / run).rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert b"\r" not in data, path
            assert not re.search(rb"GPU-[0-9a-f]{8}-", data), path
            assert not re.search(rb"/(?:home|Users)/", data), path


@pytest.mark.parametrize("run", RUNS)
def test_the_staged_kit_copies_are_the_launch_commits_files(run):
    store_only = _sums(R / run / "STORE-ONLY.sha256")
    commit = PRE1_HEAD if run == "lin-pre-1" else HEAD
    try:
        blobs = {name: subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:{path}"], capture_output=True,
                                      check=True).stdout for name, path in STAGED.items() if name in store_only}
    except subprocess.CalledProcessError:
        pytest.skip(f"{commit[:8]} is not in this checkout's history")
    assert blobs
    for name, data in blobs.items():
        assert _sha(data) == store_only[name], name
    if run != "lin-pre-1":                       # the lane head's kit is the kit this tree carries
        for name in blobs:
            assert _sha((REPO / STAGED[name]).read_bytes()) == store_only[name], name


def test_the_reading_re_derives_byte_for_byte(tmp_path):
    out = tmp_path / "lin_verdict.json"
    lines = _reduce([R / b for b in STUDY], out)
    assert _sha(out.read_bytes()) == VERDICT_SHA == _sha((R / "lin_verdict.json").read_bytes())
    assert len(lines) == 1 and lines[0].startswith("LIN_VERDICT ")


@pytest.mark.parametrize("run", STUDY)
def test_each_box_own_verdict_re_derives_byte_for_byte(run, tmp_path):
    out = tmp_path / "lin_verdict.json"
    lines = _reduce([R / run], out)
    assert out.read_bytes() == (R / run / "lin_verdict.json").read_bytes()
    logged = [ln for ln in (R / run / "logs" / "reduce.log").read_text().splitlines() if ln.startswith("LIN_VERDICT ")]
    assert lines == logged


@pytest.mark.parametrize("run", ["lin-pre-2"] + STUDY)
def test_the_box_ran_the_lane_head_on_the_fused_path(run):
    reg = _json(R / run / "registration.json")
    assert (reg["commit"], reg["package_tree"], reg["state"]) == (HEAD, TREE, "pushed")
    assert reg["ref"] == "refs/heads/registration/lin" and reg["path"] == "bench/lin/LIN-PREREG.md"
    assert reg["blob_sha256"] == _sha((LIN / "LIN-PREREG.md").read_bytes())
    launch = _json(R / run / "launch.json")
    assert (launch["lane_head"], launch["package_tree"], launch["main_merged"]) == (HEAD, TREE, True)
    fused = launch["fused_path"]
    assert fused["fast_train"] is True and fused["layer_major"] is False and fused["offload_experts"] is False
    assert fused["train_gemm_route"] == "grouped_mm"
    for rec in (R / run / "receipts").glob("*.json"):
        r = _json(rec)
        assert r["package"]["e4b_commit"] == HEAD and r["package"]["package_tree"] == TREE, rec.name
        path = r["path"]
        assert path["fast_train"] is True and path["fused"]["patched"] == 40 and path["fused"]["skipped"] == {}, rec.name
        assert path["backward_prefetch"]["engaged"] is False and path["backward_index_cache"]["engaged"] is False, rec.name


def test_the_first_preflight_ran_the_reference_loop_and_planned_stop():
    reg = _json(R / "lin-pre-1" / "launch.json")
    assert reg["lane_head"] == PRE1_HEAD and reg["package_tree"] != TREE
    rec = _json(R / "lin-pre-1" / "receipts" / "lin_pre_s0_r16_normal.json")
    assert rec["path"]["fast_train"] is False
    assert _json(R / "lin-pre-1" / "lin_plan.json")["outcome"] == "STOP"
    plan = _json(R / "lin-pre-2" / "lin_plan.json")
    assert plan["outcome"] == "SIX" and [b["run_id"] for b in plan["boxes"]] == STUDY


def test_the_reading_is_the_one_results_states():
    v = _json(R / "lin_verdict.json")
    text = _results()
    assert v["verdicts"] == {"P1": "HELD", "P1u": "FALSIFIED", "P2": "UNTESTED", "P2u": "HELD", "P3": "UNTESTED",
                             "P3u": "REPORTED", "P4": "REPORTED", "P5": "FALSIFIED", "P6": "HELD", "P7": "REPORTED"}
    assert {s: sum(1 for r in v["runs"].values() if r["status"] == s) for s in ("OK", "VOID", "DIVERGED")} == {
        "OK": 36, "VOID": 0, "DIVERGED": 0}
    n = v["numbers"]
    assert max(abs(c["deviation"]) for c in n["P1"]["cells"]) < 0.000635
    assert sorted(round(c["deviation"] * 100, 2) for c in n["P1u"]["cells"] if not c["ok"]) == [-8.3, -5.32, 5.1]
    assert n["P2"]["graded_cells"] == 0 and n["P3"]["graded_cells"] == 0
    p5 = n["P5"]
    assert p5["first_half"] is False and p5["second_half"] is True and p5["data_equal"] is True
    for key, delta, bar, reading in (
            ("r2 fanin_normal", "−0.3168", "0.0871", "DIFFERENT"), ("r2 fanin_uniform", "−0.3222", "0.0992", "DIFFERENT"),
            ("r4 fanin_normal", "−0.0484", "0.1546", "NO DIFFERENCE DETECTED"),
            ("r4 fanin_uniform", "−0.0556", "0.1560", "NO DIFFERENCE DETECTED"),
            ("r8 fanin_normal", "+0.1075", "0.0747", "DIFFERENT"), ("r8 fanin_uniform", "+0.1075", "0.0336", "DIFFERENT"),
            ("r16 fanin_normal", "+0.1120", "0.0790", "DIFFERENT"), ("r16 fanin_uniform", "+0.1165", "0.0854", "DIFFERENT")):
        cell = p5["cells"][key]
        assert f"{cell['delta']:+.4f}".replace("-", "−") == delta and f"{cell['bar']:.4f}" == bar, key
        assert cell["reading"] == reading, key
        assert delta in text and bar in text, key
    p4 = n["P4"]["mean_share"]
    assert [round(p4[d] * 100, 1) for d in ("normal", "fanin_uniform", "fanin_normal")] == [71.8, 2.2, 2.3]
    p6 = n["P6"]["cells"]
    assert len(p6) == 12 and all(c["ok"] for c in p6)
    assert max(c["memory_spread"] for c in p6) < 0.0018 and max(c["time_spread"] for c in p6) < 0.009
    for number in ("0.063", "5.32", "5.10", "8.30", "0.9937", "1.0067", "0.9932", "1.0061", "0.68", "1.42", "71.8",
                   "0.18", "0.90", "1.5552", "32.00", "36.18", HEAD, TREE):
        assert number in text, number
    for run, usd in COST.items():
        assert usd in text, run


def test_the_curves_table_is_the_verdicts_reported_evaluations():
    e = _json(R / "lin_verdict.json")["reported"]["eval"]
    text = _results()
    for r in (2, 4, 8, 16):
        for d in ("normal", "fanin_uniform", "fanin_normal"):
            means = [sum(e[f"lin_s{s}_r{r}_{d}"]["at"][step] for s in (0, 1, 2)) / 3 for step in ("0", "50", "100", "150", "200")]
            assert f"| {r} | `{d}` | " + " | ".join(f"{m:.3f}" for m in means) + " |" in text, (r, d)
    assert all(min(v["at"], key=lambda k: v["at"][k]) == "50" for v in e.values())


def test_the_two_claim_rows_land_with_the_readings_numbers():
    claims = {c["id"]: c for c in _json(REPO / "docs" / "claims.json")["claims"]}
    scale, heldout = (claims[i] for i in CLAIMS)
    for row in (scale, heldout):
        assert row["status"] == "measured" and row["measured_on"] == "2026-12-20"
        assert row["evidence"][0].startswith("bench/lin/RESULTS-lin.md")
        assert "bench/lin/receipts/lin_verdict.json" in row["evidence"]
        assert "licensed" not in (row["claim"] + row["notes"]).replace("not licensed", "")
    assert scale["value"] == 0.0634 and "P1 HELD" in scale["claim"] and "P1u FALSIFIED" in scale["claim"]
    assert heldout["value"] == -0.3168 and "FALSIFIED" in heldout["claim"]
    v = _json(R / "lin_verdict.json")["numbers"]["P5"]["cells"]
    assert round(v["r2 fanin_normal"]["delta"], 4) == heldout["value"]
