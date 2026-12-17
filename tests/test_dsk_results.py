# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DSK's committed reading (bench/dsk/RESULTS-dsk.md): the box's verdict re-derives from its committed receipts
with the committed reducer, byte for byte; the receipt directory accounts for every file; the staged kit copies are this
tree's kit, or the ran-as copies committed in the receipt; and the lane reads P1, P4 and P5 HELD and P2 NO_GAIN.

The reducer's one float ``sum()`` (P7) adds two held-out losses. Python 3.12's compensated ``sum()`` rounds two terms as
3.11's left-to-right one does, so the bytes are required both ways on any Python.
"""
import builtins
import contextlib
import hashlib
import importlib.util
import io
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DSK = REPO / "bench" / "dsk"
RECEIPTS = DSK / "receipts"
RUN = "dsk-5090-1"
HEAD = "c6c68bb6444c06bd2fa0b285f097c7551e61034d"          # the lane head: main with #2261 merged into registration/dsk
TREE = "5a782e95eb54ed30fdaaf6e0cc631fbc27aefe31"          # its package tree, main's at #2261's merge
VERDICT_SHA = "964732666b8363e24795ef58fa28e8618300a74af9b58080ac787e1b209ad969"
KIT_UNCHANGED = ("dsk_box.py", "dsk_reduce.py", "dsk_tiny.py")  # still the tree's bytes: store-only, checked against it
KIT_RAN_AS = ("dsk_run.sh", "staged.sha256")                    # the tree took the cross-lane rules after the box ran
RAN_AS_SHA = {"dsk_run.sh": "de8ea18aa16f4b4d757b48f51b1a0c33ee3deeed5883243698f04ebba07058d7",
              "staged.sha256": "f9290456d1f8532663ab100f18d970e3bdecc6e1a624fc1131aec19adac1470b"}
D = RECEIPTS / RUN


def _sums(path):
    out = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            digest, name = line.split("  ", 1)
            out[name] = digest
    return out


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verdict():
    return json.loads((D / "verdict.json").read_text())


def _reducer():
    spec = importlib.util.spec_from_file_location("dsk_reduce_results", DSK / "dsk_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _left_to_right(iterable, start=0):
    """Python 3.11's ``sum()`` over floats: one add at a time, no compensation."""
    acc = start
    for x in iterable:
        acc = acc + x
    return acc


def test_the_committed_files_are_the_stores_and_every_file_is_accounted_for():
    sums, store_only = _sums(D / "SHA256SUMS"), _sums(D / "STORE-ONLY.sha256")
    committed = {p.relative_to(D).as_posix() for p in D.rglob("*") if p.is_file()}
    committed -= {"README.md", "SHA256SUMS", "STORE-ONLY.sha256"}
    assert len(sums) == 41 and len(store_only) == 12
    assert not committed & store_only.keys()
    assert committed | store_only.keys() == sums.keys()
    for path in committed:
        assert _sha(D / path) == sums[path], path
    for path, digest in store_only.items():
        assert sums[path] == digest, path
    assert sums["verdict.json"] == VERDICT_SHA
    assert "registration.json" in committed
    for name in KIT_UNCHANGED + ("INSTANCE_ID", "forensics.txt", "outer.log", "data.json", "logs/fetch.log"):
        assert name in store_only, name
    for name in KIT_RAN_AS:
        assert name in committed and sums[name] == RAN_AS_SHA[name], name
    assert not [p for p in D.rglob("*") if p.is_symlink()]


def test_no_committed_receipt_carries_a_carriage_return_or_a_gpu_uuid():
    for path in D.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert b"\r" not in data, path.name
            assert not re.search(rb"GPU-[0-9a-f]{8}-", data), path.name


@pytest.mark.parametrize("naive", [True, False], ids=["left-to-right-sum", "this-pythons-sum"])
def test_the_verdict_re_derives_byte_for_byte(tmp_path, naive):
    mod = _reducer()
    if naive:
        mod.sum = _left_to_right
    out = tmp_path / "verdict.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert mod.main(["--dir", str(D), "--out", str(out), "--e4b-sha", HEAD]) == 0
    assert hashlib.sha256(out.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == VERDICT_SHA
    lines = [ln for ln in (D / "summary.txt").read_text().splitlines() if ln.startswith("DSK_VERDICT ")]
    assert len(lines) == 1 and stdout.getvalue().splitlines() == lines


def test_the_reading_is_the_one_results_states():
    v = _verdict()
    text = (DSK / "RESULTS-dsk.md").read_text()
    assert v["verdict"] == "VALID" and v["e4b_sha"] == HEAD and v["n_layers"] == 48 and v["dry"] is False
    for loop in ("L", "A"):
        p1 = v["P1"][loop]
        assert p1["verdict"] == "HELD", loop
        assert p1["report"]["step0_identity_set_equal"] is True and p1["report"]["step0_byte_equal"] == 4, loop
        assert p1["report"]["step0_tensors"] == 192 and p1["report"]["step0_rel_diff_rest"]["n"] == 188, loop
        assert p1["report"]["step0_rel_diff_rest"]["max"] < 0.0216, loop
    p2 = v["P2"]
    assert p2["verdict"] == "NO_GAIN" and p2["band"] == [1.0256, 1.087] and p2["in_band"] is False
    assert (round(p2["S"], 4), round(p2["self_off"], 4), round(p2["self_on"], 4)) == (0.9959, 0.9971, 1.0008)
    assert 0.99 <= p2["self_off"] <= 1.01 and 0.99 <= p2["self_on"] <= 1.01 and p2["S"] < 1.0204
    assert [round(p2["medians"][k], 4) for k in ("off_a", "on_a", "on_b", "off_b")] == [2.6656, 2.6765, 2.6744, 2.6733]
    p3 = v["P3"]
    assert p3["verdict"] == "REPORTING" and round(p3["S"], 4) == 0.9979 and p3["self_pairs_inside"] is True
    p4 = v["P4"]["delta_mib"]
    assert v["P4"]["verdict"] == "HELD" and v["P4"]["bar_mib"] == 16
    assert round(p4["L_on_a-L_off_a"], 2) == round(p4["L_on_b-L_off_b"], 2) == -15.81
    assert p4["A_on_a-A_off_a"] == p4["A_on_b-A_off_b"] == 0.0
    assert v["P5"] == {"arms": [], "verdict": "HELD"}
    assert (v["P6"]["L"]["flagged_off_minus_on"], v["P6"]["L"]["registered"]) == (0, -1)
    assert (v["P6"]["A"]["flagged_off_minus_on"], v["P6"]["A"]["registered"]) == (-4, -4)
    assert (round(v["P7"]["L"]["delta"], 4), round(v["P7"]["A"]["delta"], 4)) == (0.0109, 0.0064)
    assert all(r["after"]["cuda:0"]["waits"] == 0 and r["after"]["cuda:0"]["overflow"] == 0
               for r in v["reporting"]["ring"].values())
    for number in ("0.9959", "0.9971", "1.0008", "0.9979", "15.81", "0.0109", "0.0064",
                   "2.6656", "2.6765", "2.6744", "2.6733"):
        assert number in text, number
    assert "P1 HELD, P4 HELD, P5 HELD, and P2 NO_GAIN" in text


def test_the_skip_engaged_on_every_recompute_of_every_flag_on_step():
    for path in sorted(D.glob("arm_*.json")) + sorted(D.glob("probe_*.json")):
        rec = json.loads(path.read_text())
        checks = {"layer_major": 1, "stock": 4}[rec["loop"]]  # one end-of-backward read per backward
        for step in rec["steps"]:
            c = step["dsk"]
            if rec["skip"]:
                assert c == {"forwards": 192, "skipped": 192, "full": 0, "probes": 0, "probe_failures": 0,
                             "checks": checks, "zero_weights": 0}, (path.name, step["step"])
            else:
                assert not any(c.values()), (path.name, step["step"])


def test_the_box_ran_mains_package_tree():
    reg = json.loads((D / "registration.json").read_text())
    assert reg["package_tree"] == TREE and reg["commit"] == HEAD and reg["state"] == "pushed"
    assert reg["ref"] == "refs/heads/registration/dsk" and reg["path"] == "bench/dsk/DSK-PREREG.md"
    assert reg["blob_sha256"] == _sha(DSK / "DSK-PREREG.md")


def _registration_text():
    return " ".join((DSK / "DSK-PREREG.md").read_text().split())


def test_every_licence_quote_is_the_registrations_text():
    text = (DSK / "RESULTS-dsk.md").read_text()
    section = text.split("## What it licenses", 1)[1].split("\n## ", 1)[0]
    source = _registration_text()
    quotes = re.findall(r'"([^"]+)"', " ".join(section.split()))
    assert len(quotes) >= 12
    for q in quotes:
        assert q.rstrip(".;") in source, q


def test_the_other_quotes_are_the_registrations_text():
    text = (DSK / "RESULTS-dsk.md").read_text()
    head, licences = text.split("## What it licenses", 1)
    rest = head + licences.split("\n## ", 1)[1]
    source = _registration_text()
    quotes = re.findall(r'"([^"]+)"', " ".join(rest.split()))
    quotes = [q for q in quotes if q != "warn"]  # torch.cuda.set_sync_debug_mode("warn"): code, not a quote
    assert quotes == ["a layer-major 0 here would repeat that, not be new"]
    for q in quotes:
        assert q in source, q


def test_no_claim_row_cites_this_lane():
    claims = json.loads((REPO / "docs" / "claims.json").read_text())["claims"]
    assert not [c["id"] for c in claims if ".dsk." in c["id"] or "bench/dsk/" in json.dumps(c)]


def test_the_staged_kit_copies_are_the_ones_the_receipt_records():
    """The reducer, the box and the fixture are still this tree's bytes. The runner and the staged pin are the ran-as
    copies committed in the receipt (at SHA256SUMS's sha256): the tree's runner has since taken the guard fit."""
    sums, store_only = _sums(D / "SHA256SUMS"), _sums(D / "STORE-ONLY.sha256")
    for name in KIT_UNCHANGED:
        assert _sha(DSK / name) == store_only[name] == sums[name], name
    for name in KIT_RAN_AS:
        assert _sha(D / name) == sums[name] == RAN_AS_SHA[name], name
    ran_pin = _sums(D / "staged.sha256")
    assert ran_pin["dsk_run.sh"] == RAN_AS_SHA["dsk_run.sh"]
    for name in KIT_UNCHANGED:
        assert ran_pin[name] == sums[name], name


def test_the_tree_s_runner_differs_from_the_ran_one_only_by_the_guard_fit():
    """bench/dsk/staged.sha256 pins the tree's runner, and only its dsk_run.sh line moved; the runner's edit adds the
    guard fit and changes no arm, count or bar (no box, reducer, premise or flag line differs)."""
    ran = _sums(D / "staged.sha256")
    now = _sums(DSK / "staged.sha256")
    assert now["dsk_run.sh"] == _sha(DSK / "dsk_run.sh") != ran["dsk_run.sh"]
    assert {k: v for k, v in now.items() if k != "dsk_run.sh"} == {k: v for k, v in ran.items() if k != "dsk_run.sh"}
    old = (D / "dsk_run.sh").read_text().splitlines()
    new = (DSK / "dsk_run.sh").read_text().splitlines()
    removed = [ln for ln in old if ln not in new]
    added = [ln for ln in new if ln not in old]
    assert all(re.search(r"disk 13, host RAM 16|NEED_FETCH=|can_run\(\)", ln) for ln in removed), removed
    assert "FIT_HEADROOM_PCT=125   # the guard keeps 25 % headroom over the fit (cross-lane rule)" in added
    assert not [ln for ln in added if re.search(r"dsk_box\.py|dsk_reduce\.py|PREMISE_PASSED|E4B_DOWN_SKIP", ln)]


def test_every_record_names_its_lane_head_and_the_registered_stack():
    for path in sorted(D.glob("arm_*.json")) + sorted(D.glob("probe_*.json")):
        rec = json.loads(path.read_text())
        v = rec["versions"]
        assert v["e4b_sha"] == HEAD, path.name
        assert (v["torch"], v["transformers"], v["gnf4"], v["gpu"]) == (
            "2.8.0+cu128", "5.18.0", "0.51.0", "NVIDIA GeForce RTX 5090"), path.name


def test_builtins_sum_is_untouched():
    assert sum is builtins.sum
