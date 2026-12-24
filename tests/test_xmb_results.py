# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane XMB's committed reading (bench/xmb/RESULTS-xmb.md): each box's verdict re-derives from its committed receipts
with the committed reducer, byte for byte; the licence quotes are the registration's text; and the kit, and each box's
staged copies of it, are registration/xmb's bytes at fe2f67f5.

The reducer adds no list of floats with ``sum()`` (its arithmetic on readings is ``statistics.median``, ratios and
two-term means), so the Python 3.12 ``sum()`` caveat lane MNULL met cannot move its bytes: they are required on any
Python, and a test pins that the reducer still calls no ``sum()``.
"""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import re
from pathlib import Path

import pytest
from manifest_guard import sha_as_registered

REPO = Path(__file__).resolve().parents[1]
XMB = REPO / "bench" / "xmb"
RECEIPTS = XMB / "receipts"
SPARE, VOID_BOX = "xmb-5090-2", "xmb-5090-1"
LAUNCH = {SPARE: "fe2f67f55ed4c7081b412f942dabc758e6b0c946", VOID_BOX: "379d375580bbe897435602c5ad01f7b7e88323ab"}
VERDICT_SHA256 = {SPARE: "0fa33c138e1235a18c95d0333e71a492929951821436196b86e58255b2798088",
                  VOID_BOX: "4915409f4cd2ae6738b3daa2190086037abb42233b8556f3a9f0c8699e168948"}
# (files in SHA256SUMS, store-only, committed besides README.md, SHA256SUMS and STORE-ONLY.sha256)
COUNTS = {SPARE: (36, 18, 18), VOID_BOX: (36, 19, 17)}
# registration/xmb at fe2f67f5: the kit as both boxes ran it (the kit files did not change between 379d3755 and fe2f67f5)
KIT_SHA256 = {
    "bench/xmb/XMB-PREREG.md": "7c2aac79188ee86b8f5622a0a68605bd6bc02e733b94b0c8741bdeb8a37b9383",
    "bench/xmb/xmb_box.py": "ca889a865a149f7175f6a127320bea49a9fa84ea5a6c7868d9efde6de975dfd2",
    "bench/xmb/xmb_census.py": "21ae54d0bbcca953a8a3615e928725c2fb549934296dd3365c6fff8f76d84d30",
    "bench/xmb/xmb_manifest_template.json": "0c71e3a2e9578256f21bde9adcbcf6a63fa1ac3f3c27f23a96bad8f517c87f40",
    "bench/xmb/xmb_reduce.py": "2ebd6a1efb5834e7faf5f78f0d09279f8dd6b0d2e515e6feffc5f16ae987f786",
    "bench/xmb/xmb_run.sh": "d4f4f8f672e5d1183c6ff4c3ec535a03d6950f75a73a9cee7c4226303f7cf05d",
    "tests/test_xmb_kit.py": "a20ef918c39dcc3414d74e23e392385d9218e7e0a314d5a39a0087aab7123adc",
}
# staged copies of committed code outside the kit, by the tree path whose bytes they hold
STAGED_CODE = {
    "n9_datasets.py": "bench/flagship-matrix/drivers/n9_datasets.py",
    "p140_box.py": "bench/p140/p140_box.py",
    "tc1_arm.py": "bench/tc1/tc1_arm.py",
    "tc1_reduce.py": "bench/tc1/tc1_reduce.py",
    "tc1_run.sh": "bench/tc1/tc1_run.sh",
    "tp4_alpaca.py": "bench/tp4/tp4_alpaca.py",
}
# bench/tc1's reducer and box script are shared, and TC1 amendment 84 changed both after this lane had been read. Its boxes' copies are held to
# the bytes they were launched with (4d58d3ee's, bench/common/README.md rule 6), never to the tree's later ones.
AT_LAUNCH = {"tc1_reduce.py": "81d4f25c117016a8f205f52718bc34fd249559b95c7724bd6ebc216d517259ea",
             "tc1_run.sh": "7f00c93dbc74953fa7ae105945705947efaa77ba782943d9f4f3c486f4de86ba"}
TAGS = ("G1a", "G2a", "G4a", "G4b", "G2b", "G1b")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sums(run, name):
    out = {}
    for line in (RECEIPTS / run / name).read_text().splitlines():
        if line and not line.startswith("#"):
            digest, path = line.split("  ", 1)
            out[path] = digest
    return out


def _reducer():
    spec = importlib.util.spec_from_file_location("xmb_reduce_results", XMB / "xmb_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _verdict(run):
    return json.loads((RECEIPTS / run / "verdict.json").read_text())


def _flat(text):
    return " ".join(text.split())


@pytest.mark.parametrize("run", [SPARE, VOID_BOX])
def test_the_committed_files_are_the_stores_and_every_file_is_accounted_for(run):
    d = RECEIPTS / run
    sums, store_only = _sums(run, "SHA256SUMS"), _sums(run, "STORE-ONLY.sha256")
    committed = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()}
    committed -= {"README.md", "SHA256SUMS", "STORE-ONLY.sha256"}
    assert (len(sums), len(store_only), len(committed)) == COUNTS[run]
    assert not committed & store_only.keys()
    assert committed | store_only.keys() == sums.keys()
    for path in committed:
        assert _sha(d / path) == sums[path], path
    for path, digest in store_only.items():
        assert sums[path] == digest, path
    assert sums["verdict.json"] == VERDICT_SHA256[run]


def test_the_reducer_calls_no_sum():
    tree = ast.parse((XMB / "xmb_reduce.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sum"]
    assert calls == []


@pytest.mark.parametrize("run", [SPARE, VOID_BOX])
def test_the_verdict_re_derives_byte_for_byte(tmp_path, run):
    out = tmp_path / "verdict.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert _reducer().main(["--dir", str(RECEIPTS / run), "--out", str(out)]) == 0
    assert hashlib.sha256(out.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == VERDICT_SHA256[run]
    lines = [ln for ln in (RECEIPTS / run / "summary.txt").read_text().splitlines() if ln.startswith("XMB_VERDICT ")]
    assert stdout.getvalue().splitlines() == lines


def test_the_spares_reading_is_the_one_results_states():
    v = _verdict(SPARE)
    assert v["verdict"] == "LICENSED" and v["reasons"] == []
    assert {k: round(x, 4) for k, x in v["self_pairs"].items()} == {"G1b/G1a": 0.9903, "G2b/G2a": 0.9997,
                                                                    "G4b/G4a": 1.0020}
    assert {k: round(x, 4) for k, x in v["reporting"]["medians_s"].items()} == {
        "G1a": 1.5319, "G2a": 1.2567, "G4a": 1.1460, "G4b": 1.1482, "G2b": 1.2562, "G1b": 1.5170}
    g4, g2 = v["per_g"]["4"], v["per_g"]["2"]
    assert g4["verdict"] == "LICENSED" and round(g4["S"], 4) == 1.3211 and g4["band"]["inside"]
    assert sorted(round(x, 4) for x in g4["pairs"].values()) == [1.3211, 1.3367]
    assert g4["G1"]["held"] and round(g4["G1"]["max_rel_diff"], 5) == 0.00942
    assert g4["G2"]["held"] and [round(c, 4) for c in g4["G2"]["cosines"]] == [0.9827, 0.9827]
    assert g4["N3"]["verdict"] == "HELD" and round(g4["N3"]["gap"], 4) == 0.0028
    assert round(g4["N3"]["G1_spread"], 4) == 0.0101 and g4["peak_alloc"] == 8503014400
    assert g2["verdict"] == "NUMERICS_FALSIFIED" and round(g2["S"], 4) == 1.2075 and g2["band"]["inside"]
    assert g2["G1"]["held"] and g2["G2"]["held"] and g2["peak_alloc"] == 8231709184
    assert g2["N3"]["verdict"] == "FALSIFIED" and round(g2["N3"]["gap"], 4) == 0.0216
    # the only check that failed at g = 2 is N3; the rest passed
    assert g2["S"] >= 1.05 and g2["peak_alloc"] <= 24 * 2 ** 30
    held = {t: round(x, 4) for t, x in v["reporting"]["heldout"].items()}
    assert held == {"G1a": 1.0701, "G1b": 1.0600, "G2a": 1.0844, "G2b": 1.0888, "G4a": 1.0476, "G4b": 1.0769}
    assert v["reporting"]["S4_ge_S2"] is True
    text = (XMB / "RESULTS-xmb.md").read_text()
    for number in ("1.3211", "1.3367", "1.2075", "1.2190", "0.9903", "0.9997", "1.0020", "0.00942", "0.9827", "0.0028",
                   "0.0216", "0.0101", "8,503,014,400", "8,231,709,184", "1.5319", "1.2567", "1.1460", "1.1482",
                   "1.2562", "1.5170", "1.0701", "1.0844", "1.0476", "1.0769", "1.0888", "1.0600", "#2253"):
        assert number in text, number


def test_the_void_boxs_reading_is_the_one_results_states():
    v = _verdict(VOID_BOX)
    assert v["verdict"] == "VOID" and v["per_g"] == {}
    assert v["reasons"] == ["self-pair G1b/G1a = 1.0456 outside [0.97, 1.03]",
                            "self-pair G2b/G2a = 0.9065 outside [0.97, 1.03]"]
    assert round(v["self_pairs"]["G4b/G4a"], 4) == 0.9860
    text = (XMB / "RESULTS-xmb.md").read_text()
    for t, x in v["reporting"]["medians_s"].items():
        assert f"{x:.4f}" in text, t


def test_every_licence_quote_is_the_registrations_text():
    text = (XMB / "RESULTS-xmb.md").read_text()
    section = text.split("## What it licenses", 1)[1].split("\n## ", 1)[0]
    source = _flat((XMB / "XMB-PREREG.md").read_text())
    quotes = re.findall(r'"([^"]+)"', _flat(section))
    assert len(quotes) >= 5
    for q in quotes:
        assert q in source, q
    # the two consequence rows this reading uses, whole
    for row in ("a claim row for that `moe_group` on `layer_major_step` at this recipe on the RTX 5090 class, a STATUS "
                "clause, and a sentence in the layer-major docs naming it as an opt-in lever. No default changes: a "
                "default needs its own lane, on more than one card and recipe.",
                "the RESULTS file records which check failed and by how much; an issue asks why before any further run."):
        assert row in quotes, row
        assert f"**LICENSED:** {row}" in source or f"**NUMERICS_FALSIFIED:** {row}" in source, row


def test_the_kit_is_registration_branchs_bytes():
    # The kit test reads its guards with manifest_guard.holds since #2326; it is hashed with those two lines put back.
    for path, digest in KIT_SHA256.items():
        assert sha_as_registered(REPO / path) == digest, path


@pytest.mark.parametrize("run", [SPARE, VOID_BOX])
def test_the_staged_copies_are_this_trees_files(run):
    store_only = _sums(run, "STORE-ONLY.sha256")
    for name in ("xmb_box.py", "xmb_reduce.py", "xmb_run.sh"):
        assert _sha(XMB / name) == store_only[name], name
    for name, path in STAGED_CODE.items():
        assert (AT_LAUNCH.get(name) or _sha(REPO / path)) == store_only[name], name


def test_the_spares_registration_is_the_bytes_the_box_read_and_mains_package():
    reg = json.loads((RECEIPTS / SPARE / "registration.json").read_text())
    assert reg["path"] == "bench/xmb/XMB-PREREG.md" and reg["state"] == "pushed"
    assert reg["commit"] == LAUNCH[SPARE] and reg["ref"] == "refs/heads/registration/xmb"
    assert reg["package_tree"] == "47e45d012629bdf001bd272866391ec408603b16"
    assert _sha(XMB / "XMB-PREREG.md") == reg["blob_sha256"]


def test_the_void_boxs_registration_record_is_store_only():
    assert not (RECEIPTS / VOID_BOX / "registration.json").exists()
    assert "registration.json" in _sums(VOID_BOX, "STORE-ONLY.sha256")


@pytest.mark.parametrize("run", [SPARE, VOID_BOX])
def test_every_record_names_the_launch_commit_and_the_registered_stack(run):
    for name in ["warmup.json"] + [f"arm_{t}.json" for t in TAGS]:
        ver = json.loads((RECEIPTS / run / name).read_text())["versions"]
        assert ver["e4b_commit"] == LAUNCH[run], name
        assert (ver["torch"], ver["transformers"], ver["bitsandbytes"], ver["gnf4_commit"]) == (
            "2.8.0+cu128", "5.18.0", "0.50.2", "30adb1bfa76f95f9ce4a4c29734b8f36de907eca"), name
        assert (ver["gpu"], ver["cc"]) == ("NVIDIA GeForce RTX 5090", [12, 0]), name
