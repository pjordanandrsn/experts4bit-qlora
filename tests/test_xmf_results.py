# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane XMF's committed reading (bench/xmf/RESULTS-xmf.md): each read box's verdict re-derives from its committed
receipts with the committed reducer, byte for byte; every file of each box is accounted for; the licence quotes are the
registration's text; the kit, and each box's staged copies of it, are registration/xmf's bytes at d90d4abc; and the
numbers RESULTS, the claim row and STATUS state are the verdicts'.

The reducer's arithmetic on readings is ``statistics.median``, ``statistics.fmean`` and ``statistics.stdev`` (all
correctly rounded or exact) and one ``sum()`` over integer kernel counters, so its bytes do not depend on the Python
build: they are required on any Python.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
XMF = REPO / "bench" / "xmf"
RECEIPTS = XMF / "receipts"
OLMOE, MIXTRAL = "xmf-olmoe-5090-1", "xmf-mixtral-5090-r1"
FAMILY = {OLMOE: "olmoe", MIXTRAL: "mixtral"}
LAUNCH = {OLMOE: "93e2dfaa65ccec2c4156b5b7232bd9f4ae532cfc", MIXTRAL: "d90d4abcfa528c2db4f7b79c697f2d5fb678f0d1"}
PACKAGE_TREE = "c21188d671c957f6619012384234d92f5826b0fb"
VERDICT_SHA256 = {OLMOE: "ac087f77ff2eda84", MIXTRAL: "fdc94fa44fa7662f"}   # prefixes; the full digests are in SHA256SUMS
# (files in SHA256SUMS, store-only, committed besides README.md, SHA256SUMS and STORE-ONLY.sha256)
COUNTS = {OLMOE: (95, 21, 74), MIXTRAL: (75, 21, 54)}
# registration/xmf at d90d4abc: the kit as both boxes ran it (no kit file changed between 93e2dfaa and d90d4abc)
KIT_SHA256 = {
    "bench/xmf/XMF-PREREG.md": "b3056f2420e76d3f08cf035d70a266f0a1b5134dc0ec2cb0827f6f09fec534e6",
    "bench/xmf/XMF-PREREG-AMENDMENT-1.md": "0ecd448df339c5fa94dd82c845958b9ccf051439bd8780c0eac345309191c235",
    "bench/xmf/xmf_box.py": "d9aa27fe67f789c4bc5fe08637da2397c69e7ad84e3a39fb031ebb92fd6cc83f",
    "bench/xmf/xmf_census.py": "0b4b5876173be155b069d7fe13c595c9c14918af00a004e10263f1cf3d7ef0a4",
    "bench/xmf/xmf_manifest_template_mixtral.json": "abb4667e94ccf90c7b60a5c50144d5d438b33a975e6c1983b9c86f5bdc888ffe",
    "bench/xmf/xmf_manifest_template_olmoe.json": "af90119396bfb0b15d77aed0bf9496c6a1047c6f30462e8af378473eb233df2c",
    "bench/xmf/xmf_positions.json": "810f85fc2e7f553ff0f28c511f405fe415ce6f1388a7728e334d22b04b34d417",
    "bench/xmf/xmf_power.py": "f3a22f86dc11305d792fa6f848e92bee9336299fa6f68f2e17cdc246fb0650eb",
    "bench/xmf/xmf_reduce.py": "fa1a0c4ed8476f7e4eb1335bd185c5a0029e2d10a43ca1e31282bd0a04938ee2",
    "bench/xmf/xmf_run.sh": "6a45b90fa2afc35817362aa5f0bcaf9d62a15a14582577718853fc46725f335e",
    "tests/test_xmf_kit.py": "6cab92752999939c589f7ddabeb62d3beac49eaff034b091185ba40ec3ba6cc1",
}
# staged copies of committed code outside the kit, by the tree path whose bytes they hold
STAGED_CODE = {
    "n9_datasets.py": "bench/flagship-matrix/drivers/n9_datasets.py",
    "p140_box.py": "bench/p140/p140_box.py",
    "tc1_arm.py": "bench/tc1/tc1_arm.py",
    "tc1_reduce.py": "bench/tc1/tc1_reduce.py",
    "tc1_run.sh": "bench/tc1/tc1_run.sh",
    "tp4_alpaca.py": "bench/tp4/tp4_alpaca.py",
    "xmb_box.py": "bench/xmb/xmb_box.py",
}
# bench/tc1's reducer and box script are shared, and TC1 amendment 84 changed both after this lane had been read. Its boxes' copies are held to
# the bytes they were launched with (4d58d3ee's, bench/common/README.md rule 6), never to the tree's later ones.
AT_LAUNCH = {"tc1_reduce.py": "81d4f25c117016a8f205f52718bc34fd249559b95c7724bd6ebc216d517259ea",
             "tc1_run.sh": "7f00c93dbc74953fa7ae105945705947efaa77ba782943d9f4f3c486f4de86ba"}
CLAIM = "e4b.train.xmf.moe-group-4.layer-major-offload.mixtral.5090.2026-12-18"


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
    spec = importlib.util.spec_from_file_location("xmf_reduce_results", XMF / "xmf_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _verdict(run):
    return json.loads((RECEIPTS / run / "verdict.json").read_text())


def _flat(text):
    return " ".join(text.split())


@pytest.mark.parametrize("run", [OLMOE, MIXTRAL])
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
    assert sums["verdict.json"].startswith(VERDICT_SHA256[run])


@pytest.mark.parametrize("run", [OLMOE, MIXTRAL])
def test_the_verdict_re_derives_byte_for_byte(tmp_path, run):
    out = tmp_path / "verdict.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        rc = _reducer().main(["--family", FAMILY[run], "--dir", str(RECEIPTS / run), "--out", str(out)])
    assert rc in (None, 0)
    assert out.read_bytes() == (RECEIPTS / run / "verdict.json").read_bytes()
    lines = [ln for ln in (RECEIPTS / run / "summary.txt").read_text().splitlines() if ln.startswith("XMF_VERDICT ")]
    assert stdout.getvalue().splitlines() == lines


def test_mixtrals_reading_is_the_one_results_states():
    v = _verdict(MIXTRAL)
    assert (v["verdict"], v["lane"], v["reasons"]) == ("READ", "LICENSED", [])
    s = v["speed"]
    assert s["reading"] == "LICENSED" and s["vs_band"] == "inside"
    assert round(s["S_4"], 4) == 1.5128 and {k: round(x, 4) for k, x in s["S_4_per_draw"].items()} == {"a": 1.5140,
                                                                                                         "b": 1.5128}
    assert round(s["delta_s"], 4) == 1.3500 and s["bar_s"] == 0.686
    assert {k: round(x, 4) for k, x in s["self_pairs"].items()} == {"G1": 0.9998, "G4": 1.0000}
    assert {k: round(x, 4) for k, x in s["medians_s"].items()} == {"G1a": 4.0103, "G1b": 4.0121, "G4a": 2.6558,
                                                                   "G4b": 2.6558}
    assert s["peak_g4_minus_g1"] == 475309568 and s["route"]["route"] == "dense"
    h = v["heldout"]
    assert h["k"] == 20 and h["reading"] == {"4": "WITHIN_BAR_SHIFT"} and h["conditional_on_independence"] is False
    c = h["contrasts"]["4"]
    assert round(c["gap"], 5) == -0.00901 and [round(x, 5) for x in c["ci95"]] == [-0.01231, -0.00571]
    assert c["gross"]["G1"]["held"] and round(c["gross"]["G1"]["max_rel_diff"], 5) == 0.00687
    assert c["gross"]["G2"]["held"] and round(c["gross"]["G2"]["min_cosine"], 5) == 0.99806
    text = (XMF / "RESULTS-xmf.md").read_text()
    for number in ("1.5128", "1.5140", "1.3500", "0.686", "0.9998", "1.0000", "4.0103", "2.6558", "4.0121",
                   "-0.00901", "-0.01231", "-0.00571", "0.00687", "0.99806", "475,309,568", "WITHIN_BAR_SHIFT"):
        assert number in text, number


def test_olmoes_reading_is_the_one_results_states():
    v = _verdict(OLMOE)
    assert (v["verdict"], v["lane"], v["reasons"]) == ("READ", "NUMERICS_FALSIFIED", [])
    s = v["speed"]
    assert s["reading"] == "LICENSED" and s["vs_band"] == "above" and round(s["S_4"], 4) == 1.3947
    assert s["route"]["route"] == "fused" and s["peak_g4_minus_g1"] == 458464256
    h = v["heldout"]
    assert h["reading"] == {"2": "NOISE", "4": "GROSS_FAIL"}
    g4 = h["contrasts"]["4"]["gross"]
    assert not g4["G1"]["held"] and round(g4["G1"]["max_rel_diff"], 5) == 0.02096 and g4["G2"]["held"]
    assert round(h["contrasts"]["2"]["gap"], 6) == -0.000575
    text = (XMF / "RESULTS-xmf.md").read_text()
    for number in ("1.3947", "1.4068", "0.02096", "0.00752", "-0.000575", "458,464,256", "GROSS_FAIL", "#2286"):
        assert number in text, number


def test_every_licence_quote_is_the_registrations_text():
    text = (XMF / "RESULTS-xmf.md").read_text()
    section = text.split("## What it licenses", 1)[1].split("\n## ", 1)[0]
    source = _flat((XMF / "XMF-PREREG.md").read_text())
    quotes = re.findall(r'"([^"]+)"', _flat(section))
    assert len(quotes) >= 4
    for q in quotes:
        assert q in source, q


def test_the_claim_row_is_the_mixtral_reading_and_is_retired():
    """The registration voids both boxes (#2340): the row keeps the reading it recorded, and nothing quotes it as current."""
    rows = json.loads((REPO / "docs" / "claims.json").read_text())
    rows = rows["claims"] if isinstance(rows, dict) else rows
    row = next(r for r in rows if r["id"] == CLAIM)
    assert row["value"] == _verdict(MIXTRAL)["speed"]["S_4"]
    assert f"bench/xmf/receipts/{MIXTRAL}/verdict.json" in row["evidence"]
    assert row["status"] == "retired" and "#2340" in row["retired_reason"]
    status, readme = (REPO / "docs" / "STATUS.md").read_text(), (REPO / "README.md").read_text()
    assert [ln.startswith("Retired: ") for ln in status.splitlines() if CLAIM in ln] == [True]
    assert CLAIM not in readme and "RESULTS-xmf.md" not in readme
    assert not any("xmf" in r["id"] and "olmoe" in r["id"] for r in rows)


def test_results_says_the_runs_are_void_and_names_both_trees():
    text = (XMF / "RESULTS-xmf.md").read_text()
    assert text.startswith("# XMF, void for citation: ")
    note = _flat(text.split("**Both boxes' readings are void for citation", 1)[1].split("**The question.**", 1)[0])
    trees = {json.loads((RECEIPTS / run / "registration.json").read_text())["package_tree"][:8] for run in (OLMOE, MIXTRAL)}
    assert trees == {"c21188d6"} and "`c21188d6`" in note and "`7105ac5b`" in note
    assert _flat(re.findall(r'"([^"]+)"', note)[0]) in _flat((XMF / "XMF-PREREG.md").read_text())


def test_the_kit_is_registration_branchs_bytes():
    for path, digest in KIT_SHA256.items():
        assert _sha(REPO / path) == digest, path


@pytest.mark.parametrize("run", [OLMOE, MIXTRAL])
def test_the_staged_copies_are_this_trees_files(run):
    store_only = _sums(run, "STORE-ONLY.sha256")
    for name in ("xmf_box.py", "xmf_reduce.py", "xmf_run.sh"):
        assert _sha(XMF / name) == store_only[name], name
    for name, path in STAGED_CODE.items():
        assert (AT_LAUNCH.get(name) or _sha(REPO / path)) == store_only[name], name


@pytest.mark.parametrize("run", [OLMOE, MIXTRAL])
def test_each_registration_record_is_the_bytes_the_box_read_and_mains_package(run):
    reg = json.loads((RECEIPTS / run / "registration.json").read_text())
    assert reg["path"] == "bench/xmf/XMF-PREREG.md" and reg["state"] == "pushed"
    assert reg["commit"] == LAUNCH[run] and reg["ref"] == "refs/heads/registration/xmf"
    assert reg["package_tree"] == PACKAGE_TREE
    assert _sha(XMF / "XMF-PREREG.md") == reg["blob_sha256"]


@pytest.mark.parametrize("run", [OLMOE, MIXTRAL])
def test_every_record_names_the_launch_commit_and_the_registered_stack(run):
    names = ["warmup.json", "speed.json"] + sorted(p.name for p in (RECEIPTS / run).glob("arm_*.json"))
    assert len(names) == {OLMOE: 62, MIXTRAL: 42}[run]
    for name in names:
        ver = json.loads((RECEIPTS / run / name).read_text())["versions"]
        assert ver["e4b_commit"] == LAUNCH[run], name
        assert (ver["torch"], ver["transformers"], ver["bitsandbytes"], ver["gnf4_commit"]) == (
            "2.8.0+cu128", "5.18.0", "0.50.2", "30adb1bfa76f95f9ce4a4c29734b8f36de907eca"), name
        assert (ver["gpu"], ver["cc"]) == ("NVIDIA GeForce RTX 5090", [12, 0]), name
