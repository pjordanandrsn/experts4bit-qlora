# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RDH's committed reading (bench/rdh/RESULTS-rdh.md): the box's verdict re-derives from its committed receipts
with the committed reducer, as the runner invokes it; every file of the box is accounted for; the staged copies are this
tree's files; and every number RESULTS-rdh.md and docs/REPRODUCE.md quote is the verdict's.

Byte for byte on Linux, the box's platform and CI's. The reducer takes medians and ratios of the records' walls, so off
Linux every value must still equal the box's within 1e-12.
"""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RDH = REPO / "bench" / "rdh"
RUN = "rdh-5090-2"
BOX = RDH / "receipts" / RUN
LAUNCH = "958f803b3f866842fe308888cfeebd39a71a2371"
PACKAGE_TREE = "c21188d671c957f6619012384234d92f5826b0fb"  # the launch commit's: main's at the 0.59.0 release
NEW_WHEEL = "5f5ecf8fd9d7f172188a21881ae871ecbc90a5d4415ff2ba820482e2359b6dba"
VERDICT_SHA256 = "73e710c2f316856d05b8c411c2bf47db9202c444e70fd947ecaf6742a13de218"
# files in SHA256SUMS, store-only, committed besides README.md, SHA256SUMS and STORE-ONLY.sha256
COUNTS = (62, 16, 46)
STAGED_CODE = {
    "p140_box.py": "bench/p140/p140_box.py",
    "provenance.py": "bench/rdh/provenance.py",
    "rdh_box.py": "bench/rdh/rdh_box.py",
    "rdh_reduce.py": "bench/rdh/rdh_reduce.py",
    "rdh_run.sh": "bench/rdh/rdh_run.sh",
    "rdh_venv.sh": "bench/rdh/rdh_venv.sh",
    "release_proof.py": "bench/rdh/release_proof.py",
    "staged.sha256": "bench/rdh/staged.sha256",
}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sums(name):
    out = {}
    for line in (BOX / name).read_text().splitlines():
        if line and not line.startswith("#"):
            digest, path = line.split("  ", 1)
            out[path] = digest
    return out


def _verdict():
    return json.loads((BOX / "verdict.json").read_text())


def _flat(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _flat(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _flat(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def _rederive(tmp_path):
    out = tmp_path / "verdict.json"
    proc = subprocess.run([sys.executable, str(RDH / "rdh_reduce.py"), "--dir", str(BOX), "--out", str(out),
                           "--new-version", "0.59.0", "--new-wheel-sha256", NEW_WHEEL],
                          capture_output=True, text=True, timeout=300, check=True)
    return out.read_bytes(), proc.stdout


def test_the_runner_invokes_the_reducer_as_the_re_derivation_does():
    run = (RDH / "rdh_run.sh").read_text()
    assert '$PYN $W/rdh_reduce.py --dir $W --out $W/verdict.json --new-version "$RDH_NEW_VERSION"' in run


def test_the_committed_files_are_the_stores_and_every_file_is_accounted_for():
    sums, store_only = _sums("SHA256SUMS"), _sums("STORE-ONLY.sha256")
    committed = {p.relative_to(BOX).as_posix() for p in BOX.rglob("*") if p.is_file()}
    committed -= {"README.md", "SHA256SUMS", "STORE-ONLY.sha256"}
    assert (len(sums), len(store_only), len(committed)) == COUNTS
    assert not committed & store_only.keys()
    assert committed | store_only.keys() == sums.keys()
    for path in committed:
        assert _sha(BOX / path) == sums[path], path
    for path, digest in store_only.items():
        assert sums[path] == digest, path
    assert sums["verdict.json"] == VERDICT_SHA256 == _sha(BOX / "verdict.json")
    assert {f"seg{k}.json" for k in range(1, 9)} <= committed
    assert {f"release_proof_{r}_{w}.jsonl" for r in "AN" for w in ("pre", "post")} <= committed
    for kept in ("INSTANCE_ID", "versions.txt", "logs/fetch.log", "data.json", "RDH_RUN_NONCE", *STAGED_CODE):
        assert kept in store_only, kept
    for path in committed:  # no carriage return in a committed file
        assert b"\r" not in (BOX / path).read_bytes(), path


def test_the_verdict_re_derives(tmp_path):
    got, stdout = _rederive(tmp_path)
    lines = [ln for ln in (BOX / "summary.txt").read_text().splitlines() if ln.startswith("RDH_VERDICT ")]
    assert len(lines) == 2  # the reducer's self-test fixture first, then the reading
    assert json.loads(stdout.strip().split(" ", 1)[1]) == json.loads(lines[-1].split(" ", 1)[1])
    if sys.platform.startswith("linux"):
        assert hashlib.sha256(got).hexdigest() == VERDICT_SHA256, "Linux, the box's platform: byte for byte"
        return
    box, ours = dict(_flat(_verdict())), dict(_flat(json.loads(got)))
    assert box.keys() == ours.keys()
    for k in box:
        if box[k] != ours[k]:
            assert math.isclose(box[k], ours[k], rel_tol=1e-12), (k, box[k], ours[k])


def test_the_reading_is_the_one_results_and_reproduce_state():
    v = _verdict()
    assert (v["verdict"], v["reasons"], v["rehearsal"], v["new_version"]) == ("VALID", [], False, "0.59.0")
    assert v["speed"]["self_pairs_inside"] is True and len(v["speed"]["self_pairs"]) == 10
    want = {"Q1": ("B", "SAME", "IN_BAND", ("0.9932", "0.9970")), "Q2": ("C", "FASTER", "IN_BAND", ("1.3945", "1.3945")),
            "Q3": ("D", "FASTER", "IN_BAND", ("1.5578", "1.5535")), "Q4": ("E", "FASTER", "IN_BAND", ("1.2341", "1.2376"))}
    results = (RDH / "RESULTS-rdh.md").read_text()
    reproduce = (REPO / "docs" / "REPRODUCE.md").read_text()
    for q, (arm, direction, band, s) in want.items():
        got = v["Q"][q]
        assert (got["arm"], got["direction"], got["band"]) == (arm, direction, band), q
        assert tuple(f"{x:.4f}" for x in got["S"]) == s, q
        for text in (results, reproduce):
            for x in s:
                assert x in text, (q, x)
    for p in v["speed"]["self_pairs"]:
        assert f"{p['ratio']:.4f}" in results, p
    first = v["reporting"]["S_B_position1"]
    assert (f"{first['1']:.4f}", f"{first['2']:.4f}", f"{first['both']:.4f}") == ("0.9974", "1.0013", "1.0036")
    within = v["reporting"]["within_release"]["both"]
    assert [f"{within[k]:.4f}" for k in ("B/C", "B/D", "B/E", "C/D")] == ["1.3977", "1.5633", "1.2403", "1.1125"]
    peak = v["reporting"]["peak"]
    assert round(peak["B_minus_A_without_stash_MiB"], 1) == -188.9 and round(peak["B_minus_A_MiB"], 1) == -1388.9
    for arm in "ABCDE":
        assert f"{peak[arm]['max_without_stash']:,}" in results, arm
    for k, h in v["reporting"]["heldout"].items():
        assert f"{h:.5f}" in results, k
    assert v["reporting"]["step0"] == {"A_equals_B": True, "C_equals_B": False}
    assert v["reporting"]["snapshot_equal_across_releases"] is True


def test_every_segment_is_its_release_with_the_registered_stack():
    for k, rel in zip(range(1, 9), "ANNANAAN"):
        rec = json.loads((BOX / f"seg{k}.json").read_text())
        ver = rec["versions"]
        assert (rec["segment"], rec["release"], rec["error"]) == (k, rel, None)
        assert ver["e4b"] == ver["e4b_dist"] == ("0.58.1" if rel == "A" else "0.59.0")
        assert (ver["gnf4"], ver["torch"], ver["transformers"], ver["bitsandbytes"]) == (
            "0.51.0", "2.8.0+cu128", "5.18.0", "0.50.2")
        assert ver["kit_sha"] == LAUNCH and ver["cc"] == [12, 0]
        assert (rec["n_fast"], rec["n_offloaded"], rec["ckpt"]["layers"], rec["qkv"]["fused"]) == (48, 48, 48, 0)
        assert rec["hybrid_train_imported"] is False


def test_the_staged_copies_are_this_trees_files():
    store_only = _sums("STORE-ONLY.sha256")
    for name, path in STAGED_CODE.items():
        assert _sha(REPO / path) == store_only[name], name


def test_the_registration_is_the_bytes_the_box_read_and_mains_package():
    reg = json.loads((BOX / "registration.json").read_text())
    assert reg["path"] == "bench/rdh/RDH-PREREG.md" and reg["state"] == "pushed"
    assert reg["commit"] == LAUNCH and reg["ref"] == "refs/heads/registration/rdh"
    assert reg["package_tree"] == PACKAGE_TREE
    assert _sha(RDH / "RDH-PREREG.md") == reg["blob_sha256"]


def test_no_claim_row_from_rdh():
    claims = json.loads((REPO / "docs" / "claims.json").read_text())["claims"]
    assert not [c for c in claims if ".rdh." in c["id"]]
    assert "No claim row, no default change." in " ".join((RDH / "RESULTS-rdh.md").read_text().split())
