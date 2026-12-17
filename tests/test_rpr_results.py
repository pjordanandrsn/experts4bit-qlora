# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RPR's committed reading (bench/rpr/RESULTS-rpr.md): each of the three boxes' verdicts re-derives from its
committed receipts with the committed reducer, byte for byte; the receipt directories account for every file; the
staged kit copies are this tree's kit; and the lane reads P1, P4 and P5 HELD and P2 UNTESTED (Amendment 1).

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
RPR = REPO / "bench" / "rpr"
RECEIPTS = RPR / "receipts"
# run: (lane head, package tree, verdict.json sha256, registration.json committed)
RUNS = {
    "rpr-5090-1": ("ead28488816c3e570108c85ffcd69314f189cdfb", "2a2dc6fa95f7469607a4c4310db30dfe054ba4c4",
                   "a6d97bd4054592118bb3923fe562631f66abf1e2bec8c84876a1f4dfb4d50471", False),
    "rpr-5090-2": ("cd190679379dcc4d489856085854ce30663e4a5f", "c3fb22dd5ed6d19abdcec5b11d830167ae800f71",
                   "20fcc7d62594ecacc479dace5aa158c4e46827a3675b9f6561e75dfd8b0f8e14", True),
    "rpr-5090-3": ("a791c4447bf2006ad5c8e6186a568932e714d80c", "c3fb22dd5ed6d19abdcec5b11d830167ae800f71",
                   "0cb086ccbf5b482d5a5b55128d2a84134185d01828339dcb1d7ed4d60619ac15", True),
}
KIT_UNCHANGED = ("rpr_box.py", "rpr_reduce.py", "rpr_tiny.py")    # still the tree's bytes: store-only, checked against the tree
KIT_RAN_AS = ("rpr_run.sh", "staged.sha256")                       # the tree took the cross-lane rules after the boxes ran
RAN_AS_SHA = {"rpr_run.sh": "7ccd9511a951670416624989dd3687fe25f44c97e9c0c93e28caf8962db74da1",
              "staged.sha256": "fc3148b12faf7678b8f22c5919c0d2318c7a8f4b6922eed26d4ac823b6314785"}


def _sums(run, name):
    out = {}
    for line in (RECEIPTS / run / name).read_text().splitlines():
        if line and not line.startswith("#"):
            digest, path = line.split("  ", 1)
            out[path] = digest
    return out


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verdict(run):
    return json.loads((RECEIPTS / run / "verdict.json").read_text())


def _reducer():
    spec = importlib.util.spec_from_file_location("rpr_reduce_results", RPR / "rpr_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _left_to_right(iterable, start=0):
    """Python 3.11's ``sum()`` over floats: one add at a time, no compensation."""
    acc = start
    for x in iterable:
        acc = acc + x
    return acc


@pytest.mark.parametrize("run", sorted(RUNS))
def test_the_committed_files_are_the_stores_and_every_file_is_accounted_for(run):
    head, tree, verdict_sha, reg_committed = RUNS[run]
    d = RECEIPTS / run
    sums, store_only = _sums(run, "SHA256SUMS"), _sums(run, "STORE-ONLY.sha256")
    committed = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()}
    committed -= {"README.md", "SHA256SUMS", "STORE-ONLY.sha256"}
    assert len(sums) == 41
    assert not committed & store_only.keys()
    assert committed | store_only.keys() == sums.keys()
    for path in committed:
        assert _sha(d / path) == sums[path], path
    for path, digest in store_only.items():
        assert sums[path] == digest, path
    assert sums["verdict.json"] == verdict_sha
    assert ("registration.json" in committed) is reg_committed
    for name in KIT_UNCHANGED + ("INSTANCE_ID", "forensics.txt", "outer.log", "data.json", "logs/fetch.log"):
        assert name in store_only, name
    for name in KIT_RAN_AS:
        assert name in committed and sums[name] == RAN_AS_SHA[name], name


@pytest.mark.parametrize("naive", [True, False], ids=["left-to-right-sum", "this-pythons-sum"])
@pytest.mark.parametrize("run", sorted(RUNS))
def test_each_verdict_re_derives_byte_for_byte(tmp_path, run, naive):
    head, _, verdict_sha, _ = RUNS[run]
    mod = _reducer()
    if naive:
        mod.sum = _left_to_right
    out = tmp_path / "verdict.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert mod.main(["--dir", str(RECEIPTS / run), "--out", str(out), "--e4b-sha", head]) == 0
    assert hashlib.sha256(out.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == verdict_sha
    lines = [ln for ln in (RECEIPTS / run / "summary.txt").read_text().splitlines() if ln.startswith("RPR_VERDICT ")]
    assert stdout.getvalue().splitlines() == lines


def test_the_three_readings_are_the_ones_results_states():
    want = {  # run: P2 verdict, S_L, self-pairs (off, on), S_A
        "rpr-5090-1": ("LICENSED", 1.2590, (0.9984, 1.0012), 1.0948),
        "rpr-5090-2": ("UNTESTED", 1.2327, (0.9517, 0.9419), 1.0981),
        "rpr-5090-3": ("UNTESTED", 1.0809, (1.0030, 1.0089), 1.0337),
    }
    text = (RPR / "RESULTS-rpr.md").read_text()
    for run, (p2, s, (so, sn), sa) in want.items():
        v = _verdict(run)
        assert v["verdict"] == "VALID" and v["e4b_sha"] == RUNS[run][0] and v["n_layers"] == 48 and v["dry"] is False
        assert v["P1"] == {"A": {"verdict": "HELD"}, "L": {"verdict": "HELD"}}, run
        assert v["P2"]["verdict"] == p2 and v["P2"]["band"] == [1.0029, 1.012] and v["P2"]["in_band"] is False, run
        assert (round(v["P2"]["S"], 4), round(v["P2"]["self_off"], 4), round(v["P2"]["self_on"], 4)) == (s, so, sn), run
        assert v["P3"]["verdict"] == "REPORTING" and round(v["P3"]["S"], 4) == sa, run
        assert v["P4"]["verdict"] == "HELD" and max(v["P4"]["delta_mib"].values()) < 8.46, run
        assert v["P5"] == {"arms": [], "verdict": "HELD"}, run
        assert (v["P6"]["L"]["flagged_off_minus_on"], v["P6"]["A"]["flagged_off_minus_on"]) == (192, 188), run
        assert all(r["after"]["cuda:0"]["waits"] == 0 and r["after"]["cuda:0"]["overflow"] == 0
                   for r in v["reporting"]["ring"].values()), run
        for number in (f"{s:.4f}", f"{so:.4f}", f"{sn:.4f}", f"{sa:.4f}"):
            assert number in text, (run, number)
    # the citable spares hold P2 UNTESTED: one self-pair outside [0.997, 1.003] on each
    for run in ("rpr-5090-2", "rpr-5090-3"):
        p2 = _verdict(run)["P2"]
        assert not (0.997 <= p2["self_off"] <= 1.003 and 0.997 <= p2["self_on"] <= 1.003), run
    assert "P1 HELD, P4 HELD, P5 HELD, and P2 UNTESTED" in text


def test_the_spares_ran_mains_package_and_the_reading_did_not():
    for run, (_, tree, _, reg_committed) in RUNS.items():
        if reg_committed:
            reg = json.loads((RECEIPTS / run / "registration.json").read_text())
            assert reg["package_tree"] == tree and reg["commit"] == RUNS[run][0] and reg["state"] == "pushed"
            assert reg["ref"] == "refs/heads/registration/rpr" and reg["path"] == "bench/rpr/RPR-PREREG.md"
            assert reg["blob_sha256"] == _sha(RPR / "RPR-PREREG.md")
    assert RUNS["rpr-5090-1"][1] != RUNS["rpr-5090-2"][1] == RUNS["rpr-5090-3"][1]


def test_the_probe_is_the_same_bytes_on_every_box():
    for loop in ("PL", "PA"):
        ends = {json.loads((RECEIPTS / run / f"probe_{loop}_{m}.json").read_text())["adapter_sha_end"]
                for run in RUNS for m in ("off_1", "on_1", "off_2", "on_2")}
        assert len(ends) == 1, loop


def _registration_text():
    names = ("RPR-PREREG.md", "RPR-PREREG-AMENDMENT-1.md")
    return " ".join(" ".join((RPR / n).read_text().split()) for n in names)


def test_every_licence_quote_is_the_registrations_text():
    text = (RPR / "RESULTS-rpr.md").read_text()
    section = text.split("## What it licenses", 1)[1].split("\n## ", 1)[0]
    source = _registration_text()
    quotes = re.findall(r'"([^"]+)"', " ".join(section.split()))
    assert len(quotes) >= 11
    for q in quotes:
        assert q.rstrip(".;") in source, q


def test_the_other_quotes_are_the_registrations_text():
    text = " ".join((RPR / "RESULTS-rpr.md").read_text().split())
    source = _registration_text()
    for quote in ("a reading outside the band is recorded as outside it and not attributed",
                  "If it also reads VOID or P2 UNTESTED, the lane reports P2 UNTESTED, with all three readings side by "
                  "side, and stops."):
        assert f'"{quote}"' in text and quote in source, quote


def test_no_claim_row_cites_this_lane():
    claims = json.loads((REPO / "docs" / "claims.json").read_text())["claims"]
    assert not [c["id"] for c in claims if ".rpr." in c["id"] or "bench/rpr/" in json.dumps(c)]


@pytest.mark.parametrize("run", sorted(RUNS))
def test_the_staged_kit_copies_are_the_ones_the_receipts_record(run):
    """The reducer, the box and the fixture are still this tree's bytes. The runner and the staged pin are the ran-as
    copies committed in the receipt (at SHA256SUMS's sha256): the tree's runner has since taken the guard fit."""
    sums, store_only = _sums(run, "SHA256SUMS"), _sums(run, "STORE-ONLY.sha256")
    for name in KIT_UNCHANGED:
        assert _sha(RPR / name) == store_only[name] == sums[name], (run, name)
    for name in KIT_RAN_AS:
        assert _sha(RECEIPTS / run / name) == sums[name] == RAN_AS_SHA[name], (run, name)
    ran_pin = _sums(run, "staged.sha256")
    assert ran_pin["rpr_run.sh"] == RAN_AS_SHA["rpr_run.sh"]
    for name in KIT_UNCHANGED:
        assert ran_pin[name] == sums[name], (run, name)


def test_the_tree_s_runner_differs_from_the_ran_one_only_by_the_guard_fit():
    """bench/rpr/staged.sha256 pins the tree's runner, and only its rpr_run.sh line moved; the runner's edit adds the
    guard fit and changes no arm, count or bar (no RPR_ARM, census, reducer or box line differs)."""
    ran = _sums("rpr-5090-3", "staged.sha256")
    now = {path: digest for path, digest in ((ln.split("  ", 1)[1], ln.split("  ", 1)[0]) for ln in
           (RPR / "staged.sha256").read_text().splitlines() if ln and not ln.startswith("#"))}
    assert now["rpr_run.sh"] == _sha(RPR / "rpr_run.sh") != ran["rpr_run.sh"]
    assert {k: v for k, v in now.items() if k != "rpr_run.sh"} == {k: v for k, v in ran.items() if k != "rpr_run.sh"}
    old = (RECEIPTS / "rpr-5090-3" / "rpr_run.sh").read_text().splitlines()
    new = (RPR / "rpr_run.sh").read_text().splitlines()
    removed = [ln for ln in old if ln not in new]
    added = [ln for ln in new if ln not in old]
    assert all(re.search(r"disk 13, host RAM 16|NEED_FETCH=|can_run\(\)", ln) for ln in removed), removed
    assert "FIT_HEADROOM_PCT=125   # the guard keeps 25 % headroom over the fit (cross-lane rule)" in added
    assert not [ln for ln in added if re.search(r"rpr_box\.py|rpr_reduce\.py|PREMISE_PASSED|E4B_ROUTE_PLAN_REUSE", ln)]


@pytest.mark.parametrize("run", sorted(RUNS))
def test_every_record_names_its_lane_head_and_the_registered_stack(run):
    d = RECEIPTS / run
    for path in sorted(d.glob("arm_*.json")) + sorted(d.glob("probe_*.json")):
        rec = json.loads(path.read_text())
        v = rec["versions"]
        assert v["e4b_sha"] == RUNS[run][0], path.name
        assert (v["torch"], v["transformers"], v["gnf4"], v["gpu"]) == (
            "2.8.0+cu128", "5.18.0", "0.51.0", "NVIDIA GeForce RTX 5090"), path.name


def test_builtins_sum_is_untouched():
    assert sum is builtins.sum
