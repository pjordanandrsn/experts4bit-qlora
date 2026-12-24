# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane XN3's committed reading (bench/xn3/RESULTS-xn3.md): each box's verdict re-derives from its committed receipts
with the committed reducer; the licence quotes are the registration's and Amendment 1's text; and the kit, and the boxes'
staged copies of it and of the code it imports, are this tree's files at registration/xn3's c0e92fee.

Byte for byte on Linux, the boxes' platform, on any Python: the reducer's means and standard deviations go through
``statistics.fmean`` and ``statistics.stdev`` (correctly rounded everywhere), and its one plain ``sum()`` adds exact
rank products (a test swaps in a left-to-right ``sum()`` and requires the same output). What could move is the
platform's maths library: the t and chi-square quantiles run through ``math.lgamma``, ``math.exp``, ``math.log`` and
``math.log1p``, so off Linux every value must be the box's except the interval ends, which must agree within 1e-12. No
reading is decided by an interval end's last digit here: the nearest, `g = 2`'s 95% lower end, is 3.6e-4 from zero.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import re
import sys
from pathlib import Path

import pytest
from manifest_guard import sha_as_registered

REPO = Path(__file__).resolve().parents[1]
XN3 = REPO / "bench" / "xn3"
RECEIPTS = XN3 / "receipts"
SPARE, VOID = "xn3-5090-2", "xn3-5090-1"
LAUNCH = {SPARE: "c0e92feee78eb290364b4f034c39881c1336694f", VOID: "a1e2d486c798b9b558c228b72d3451366a8091b5"}
PACKAGE_TREE = "5a782e95eb54ed30fdaaf6e0cc631fbc27aefe31"  # the spare's, pinned by Amendment 1; main's since #2261
VERDICT_SHA256 = {SPARE: "b1e67f713bcc9bec20644ca936ed2cef6ebbfa72d05e2376f0c30d85ba129d68",
                  VOID: "4fb3408d7a2178dac1e42a37c538497f150218eb2d83495e462b4fe96f9762dc"}
# (files in SHA256SUMS, store-only, committed besides README.md, SHA256SUMS and STORE-ONLY.sha256); the void box keeps
# its registration.json store-only
COUNTS = {SPARE: (71, 21, 50), VOID: (71, 22, 49)}
# registration/xn3 at c0e92fee: the registration (alone at 84ed3f66), Amendment 1 (alone at 079a315e) and the kit
KIT_SHA256 = {
    "bench/xn3/XN3-PREREG.md": "9484448c6f65286dc0f52a56210c859440f41a8f64a7b9a1609711c1a5e29358",
    "bench/xn3/XN3-PREREG-AMENDMENT-1.md": "6c617313d458d6495e0a2cab372d21227b92859279e67b32df9b8e7094112f03",
    "bench/xn3/xn3_box.py": "971ef27fa252b854366fc9b163a4d273c031e60ec2b3bc294d70f3dde293af0c",
    "bench/xn3/xn3_manifest_template.json": "ac314e8c6d5ad35017d00fafa4a36c195255f298d611153d42ce8fb7c952a4a1",
    "bench/xn3/xn3_power.py": "97691c352cf5e01f97749673396f1d30a90a6c46610c94a4cedbe58b872a07f1",
    "bench/xn3/xn3_reduce.py": "d83d05f0fa75e7f6df31aeb2728605a4182d8e4581f331cc2a31316bb13613f9",
    "bench/xn3/xn3_run.sh": "787b8222c494cbed119bc56102c39271bb66c39fb560a2e70bb713a545b30361",
    "tests/test_xn3_kit.py": "ac1d9fd0ff1345df2022509643da96e59d855aa4d830e0607ee893b555a6def3",
    # "changelog.d/xn3-registered-2253.md" was folded into CHANGELOG.md by release 0.59.0 (no longer a file).
}
# staged copies of committed code, by the tree path whose bytes they hold
STAGED_CODE = {
    "n9_datasets.py": "bench/flagship-matrix/drivers/n9_datasets.py",
    "p140_box.py": "bench/p140/p140_box.py",
    "tc1_arm.py": "bench/tc1/tc1_arm.py",
    "tc1_reduce.py": "bench/tc1/tc1_reduce.py",
    "tc1_run.sh": "bench/tc1/tc1_run.sh",
    "tp4_alpaca.py": "bench/tp4/tp4_alpaca.py",
    "xmb_box.py": "bench/xmb/xmb_box.py",
    "xn3_box.py": "bench/xn3/xn3_box.py",
    "xn3_reduce.py": "bench/xn3/xn3_reduce.py",
    "xn3_run.sh": "bench/xn3/xn3_run.sh",
}
# bench/tc1's reducer and box script are shared, and TC1 amendment 84 changed both after this lane had been read. Its boxes' copies are held to
# the bytes they were launched with (4d58d3ee's, bench/common/README.md rule 6), never to the tree's later ones.
AT_LAUNCH = {"tc1_reduce.py": "81d4f25c117016a8f205f52718bc34fd249559b95c7724bd6ebc216d517259ea",
             "tc1_run.sh": "7f00c93dbc74953fa7ae105945705947efaa77ba782943d9f4f3c486f4de86ba"}
TAGS = [f"G{g}-{r:02d}" for r in range(1, 13) for g in ((1, 2, 4) if r % 2 else (4, 2, 1))]


def _libm(path):
    """The reported floats the platform's maths library may move: interval ends built on the t and chi-square quantiles."""
    return any(k in ("ci90", "ci95") for k in path if isinstance(k, str))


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
    spec = importlib.util.spec_from_file_location("xn3_reduce_results", XN3 / "xn3_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _left_to_right(iterable, start=0):
    """Python 3.11's ``sum()`` over floats: one add at a time, no compensation."""
    acc = start
    for x in iterable:
        acc = acc + x
    return acc


def _rederive(run, tmp_path, monkeypatch=None):
    mod = _reducer()
    if monkeypatch is not None:
        monkeypatch.setattr(mod, "sum", _left_to_right, raising=False)
    out = tmp_path / "verdict.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert mod.main(["--dir", str(RECEIPTS / run), "--out", str(out)]) == 0
    return out.read_bytes(), stdout.getvalue()


def _flat(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _flat(v, path + (k,))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _flat(v, path + (i,))
    else:
        yield path, x


def _verdict(run):
    return json.loads((RECEIPTS / run / "verdict.json").read_text())


def _ws(text):
    return " ".join(text.split())


@pytest.mark.parametrize("run", [SPARE, VOID])
def test_the_committed_files_are_the_stores_and_every_file_is_accounted_for(run):
    sums, store_only = _sums(run, "SHA256SUMS"), _sums(run, "STORE-ONLY.sha256")
    root = RECEIPTS / run
    committed = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    committed -= {"README.md", "SHA256SUMS", "STORE-ONLY.sha256"}
    assert (len(sums), len(store_only), len(committed)) == COUNTS[run]
    assert not committed & store_only.keys()
    assert committed | store_only.keys() == sums.keys()
    for path in committed:
        assert _sha(root / path) == sums[path], path
    for path, digest in store_only.items():
        assert sums[path] == digest, path
    assert sums["verdict.json"] == VERDICT_SHA256[run] == _sha(root / "verdict.json")
    assert {f"arm_{t}.json" for t in TAGS + ["D1a", "D1b"]} <= committed
    for kept in ("versions.txt", "logs/fetch.log", "data.json", "ds_manifest.json"):
        assert kept in store_only, kept
    assert ("registration.json" in committed) is (run == SPARE)


@pytest.mark.parametrize("run", [SPARE, VOID])
def test_the_verdict_re_derives_and_only_the_interval_ends_may_move_off_linux(run, tmp_path):
    got, stdout = _rederive(run, tmp_path)
    lines = [ln for ln in (RECEIPTS / run / "summary.txt").read_text().splitlines() if ln.startswith("XN3_VERDICT ")]
    if sys.platform.startswith("linux"):
        assert stdout.splitlines() == lines
        assert hashlib.sha256(got).hexdigest() == VERDICT_SHA256[run], "Linux, the boxes' platform: byte for byte"
        return
    box, ours = dict(_flat(_verdict(run))), dict(_flat(json.loads(got)))
    assert box.keys() == ours.keys()
    for k in box:
        if box[k] != ours[k]:
            assert _libm(k), k
            assert math.isclose(box[k], ours[k], rel_tol=1e-12), (k, box[k], ours[k])


@pytest.mark.parametrize("run", [SPARE, VOID])
def test_pythons_float_sum_cannot_move_the_bytes(run, tmp_path, monkeypatch):
    (tmp_path / "plain").mkdir()
    (tmp_path / "naive").mkdir()
    plain, _ = _rederive(run, tmp_path / "plain")
    naive, _ = _rederive(run, tmp_path / "naive", monkeypatch)
    assert naive == plain


def test_the_spares_reading_is_the_one_results_states():
    v = _verdict(SPARE)
    assert (v["verdict"], v["answer_2253"], v["reasons"]) == ("READ", "REAL_UNSIZED", [])
    p2, p4, q3 = v["per_g"]["2"], v["per_g"]["4"], v["g4_vs_g2"]
    assert (p2["reading"], p2["EQUIV"], p2["BEYOND"], p2["SHIFT"], p2["N3_K"]) == ("SHIFT_UNSIZED", False, False, True,
                                                                                   "HELD")
    assert (p4["reading"], p4["EQUIV"], p4["BEYOND"], p4["SHIFT"], p4["N3_K"]) == ("UNRESOLVED", False, False, False,
                                                                                   "HELD")
    assert (q3["reading"], q3["g2_further_from_g1"], q3["df"]) == ("NOT_DISTINGUISHED", True, 22)
    assert (round(p2["gap"], 4), round(p2["se"], 4)) == (0.0142, 0.0067)
    assert [round(x, 4) for x in p2["ci90"] + p2["ci95"]] == [0.0027, 0.0256, 0.0004, 0.028]
    assert (round(p4["gap"], 4), round(p4["se"], 4)) == (0.0109, 0.0074)
    assert [round(x, 4) for x in p4["ci90"] + p4["ci95"]] == [-0.0017, 0.0236, -0.0044, 0.0262]
    assert round(q3["diff"], 4) == 0.0033 and [round(x, 4) for x in q3["ci95"]] == [-0.0101, 0.0166]
    for g in ("2", "4"):
        assert v["per_g"][g]["gross"]["G1"]["held"] and v["per_g"][g]["gross"]["G2"]["held"], g
    h = v["heldout"]
    assert [(round(h[g]["mean"], 5), round(h[g]["sd"], 5)) for g in "124"] == [(1.07128, 0.01853), (1.08547, 0.0138),
                                                                              (1.08221, 0.01756)]
    assert all(len(h[g]["draws"]) == 12 for g in "124")
    s = v["sigma"]
    assert (round(s["sd"], 5), s["df"], [round(x, 5) for x in s["ci95"]]) == (0.01676, 33, [0.01352, 0.02206])
    r = v["reporting"]
    assert max(abs(x) for x in r["round_trend"].values()) < 0.6
    assert r["step0_same_bytes"] == {"1": True, "2": True, "4": True}
    assert r["first_step_same_g_draws_differ"] == {"1": 1, "2": 1, "4": 1}
    det = r["det_gather"]
    assert det["D1a"]["checks"] == [] and det["D1b"]["checks"] == []
    assert det["same_heldout_bytes"] is False and det["same_step_losses"] is False
    assert (round(r["speed"]["S"]["2"], 4), round(r["speed"]["S"]["4"], 4)) == (1.2022, 1.3599)
    assert round(r["sd_ratio_max_min"], 3) == 1.342
    text = (XN3 / "RESULTS-xn3.md").read_text()
    for number in ("REAL_UNSIZED", "+0.0142", "0.0067", "0.0004 to 0.0280", "0.0027 to 0.0256", "+0.0109", "0.0074",
                   "-0.0044 to 0.0262", "-0.0017 to 0.0236", "-0.0101 to 0.0166", "1.07128", "1.08547", "1.08221",
                   "0.01853", "0.01380", "0.01756", "0.01676", "0.01352 to 0.02206", "1.342", "-0.182", "-0.280",
                   "-0.035", "1.05401", "1.07708", "1.3599", "1.2022", "2.139", "2.118", "4.257", "34351"):
        assert number in text, number
    for g in "124":
        row = f"| `g = {g}` | " + " | ".join(f"{x:.4f}" for x in h[g]["draws"])
        assert row in text, g


def test_the_void_boxs_numbers_are_the_ones_results_reports_beside_the_spares():
    v = _verdict(VOID)
    assert (v["verdict"], v["answer_2253"], v["reasons"]) == ("READ", "REAL_UNSIZED", [])
    assert (v["per_g"]["2"]["reading"], v["per_g"]["4"]["reading"], v["g4_vs_g2"]["reading"]) == (
        "SHIFT_UNSIZED", "SHIFT_UNSIZED", "NOT_DISTINGUISHED")
    h = v["heldout"]
    assert [round(h[g]["mean"], 5) for g in "124"] == [1.0675, 1.08521, 1.08204]
    det = v["reporting"]["det_gather"]
    assert (round(det["D1a"]["heldout"], 5), round(det["D1b"]["heldout"], 5)) == (1.08098, 1.07312)
    text = (XN3 / "RESULTS-xn3.md").read_text()
    section = text.split("## The void box", 1)[1].split("\n## ", 1)[0]
    for number in ("1.06750, 1.08521, 1.08204", "0.00872, 0.01731, 0.01254", "0.01333 (0.01075 to 0.01754)",
                   "+0.0177, 0.0056, 0.0061 to 0.0293", "+0.0145, 0.0044, 0.0054 to 0.0237", "1.08098, 1.07312"):
        assert number in section, number
    assert "VOID" in section and "not in\nplace of them" in section


def test_every_licence_quote_is_the_registrations_text():
    text = (XN3 / "RESULTS-xn3.md").read_text()
    section = text.split("## What it licenses", 1)[1].split("\n## ", 1)[0]
    source = _ws((XN3 / "XN3-PREREG.md").read_text())
    amendment = _ws((XN3 / "XN3-PREREG-AMENDMENT-1.md").read_text())
    quotes = re.findall(r'"([^"]+)"', _ws(section))
    assert len(quotes) >= 7
    for q in quotes:
        assert q in source or q in amendment, q
    # the consequence rows this reading uses, whole, as the registration has them
    for row in (
        "**SHIFT_UNSIZED:** RESULTS records a real gap that cannot be placed against the bar; #2253 stays open with that "
        "reading.",
        "UNRESOLVED: recorded.",
        "**Question 3:** RESULTS records DIFFER or NOT_DISTINGUISHED. The non-monotonic pattern #2253 named (`g = 2` further "
        "from `g = 1` than `g = 4` is) is supported only by DIFFER together with `|mean_2 - mean_1| > |mean_4 - mean_1|` "
        "(the reducer reports that comparison beside DIFFER); otherwise RESULTS says it is not.",
        "**No reading** moves a default, a gate or a registered claim.",
    ):
        assert row in source, row
    for q in ("RESULTS records a real gap that cannot be placed against the bar; #2253 stays open with that reading.",
              "UNRESOLVED: recorded.", "**No reading** moves a default, a gate or a registered claim."):
        assert q in quotes, q
    assert "Its numbers are reported beside the spare's, never in their place, and they are not read." in quotes
    assert "No claim row and no STATUS clause from XN3." in section
    # the attribution XN3 does not license, quoted where RESULTS says what it does not show
    shows = _ws(text.split("## What it does not show", 1)[1].split("\n## ", 1)[0])
    for q in re.findall(r'"([^"]+)"', shows):
        assert q in source, q


def test_xmbs_claim_row_is_untouched_and_status_cites_the_ruling():
    claims = json.loads((REPO / "docs" / "claims.json").read_text())["claims"]
    row = next(c for c in claims if c["id"] == "e4b.train.xmb.moe-group-4.layer-major-offload.qwen3.5090.2026-12-17")
    assert row["status"] == "measured" and row["value"] == 1.321122912067803
    assert "within 0.0028 of moe_group=1's" in row["claim"] and "XN3" not in json.dumps(row)
    assert not [c for c in claims if ".xn3." in c["id"]]
    status = _ws((REPO / "docs" / "STATUS.md").read_text())
    assert "with the held-out loss within 0.0028" not in status
    assert "within XMB's 0.02 bar on its two draws an arm" in status
    assert "[XN3](../bench/xn3/RESULTS-xn3.md); #2272" in status


def test_the_kit_is_registration_branchs_bytes():
    # The kit test reads its guards with manifest_guard.holds since #2326; it is hashed with those two lines put back.
    for path, digest in KIT_SHA256.items():
        assert sha_as_registered(REPO / path) == digest, path


@pytest.mark.parametrize("run", [SPARE, VOID])
def test_the_staged_copies_are_this_trees_files(run):
    store_only = _sums(run, "STORE-ONLY.sha256")
    for name, path in STAGED_CODE.items():
        assert (AT_LAUNCH.get(name) or _sha(REPO / path)) == store_only[name], (run, name)


def test_the_spares_registration_is_the_bytes_the_box_read_and_mains_package():
    reg = json.loads((RECEIPTS / SPARE / "registration.json").read_text())
    assert reg["path"] == "bench/xn3/XN3-PREREG.md" and reg["state"] == "pushed"
    assert reg["commit"] == LAUNCH[SPARE] and reg["ref"] == "refs/heads/registration/xn3"
    assert reg["package_tree"] == PACKAGE_TREE
    assert _sha(XN3 / "XN3-PREREG.md") == reg["blob_sha256"]
    assert PACKAGE_TREE[:8] in (XN3 / "XN3-PREREG-AMENDMENT-1.md").read_text()


@pytest.mark.parametrize("run", [SPARE, VOID])
def test_each_record_names_the_launch_commit_and_the_registered_stack(run):
    root = RECEIPTS / run
    for name in ["warmup.json"] + [f"arm_{t}.json" for t in TAGS + ["D1a", "D1b"]]:
        rec = json.loads((root / name).read_text())
        ver = rec["versions"]
        assert ver["e4b_commit"] == ver["e4b_sha_env"] == LAUNCH[run], name
        assert (ver["torch"], ver["transformers"], ver["bitsandbytes"], ver["gnf4_commit"], ver["model_revision"]) == (
            "2.8.0+cu128", "5.18.0", "0.50.2", "30adb1bfa76f95f9ce4a4c29734b8f36de907eca",
            "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"), name
        assert (ver["gpu"], ver["cc"]) == ("NVIDIA GeForce RTX 5090", [12, 0]), name
        assert rec["smoke"] is False and (rec["n_fast"], rec["n_offloaded"]) == (48, 48), name
        assert rec["recipe"]["k"] == 12 and rec["recipe"]["tags"] == TAGS, name
    for t in ("D1a", "D1b"):
        rec = json.loads((root / f"arm_{t}.json").read_text())
        assert rec["det_gather_env"] == "1" and all(s["kernel"]["FAST_TRAIN_STATS"]["det_gather"] > 0 for s in rec["steps"])
