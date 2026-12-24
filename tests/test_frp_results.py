# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane FRP's committed reading (bench/frp/RESULTS-frp.md): the box's verdict re-derives from its committed receipts with
the committed reducer, byte for byte; every file of the box is accounted for; the licence quotes are the registration's
text; the kit, and the box's staged copies of it, are registration/frp's bytes at 5da94d99; the option the box installed
is the launch commit's module; and the numbers RESULTS and the changelog state are the verdict's.

The reducer's arithmetic on readings is ``statistics.median``, ``statistics.fmean`` and ``statistics.stdev`` and ratios of
medians, so its bytes do not depend on the Python build: they are required on any Python.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import re
from pathlib import Path

from manifest_guard import sha_as_registered

REPO = Path(__file__).resolve().parents[1]
FRP = REPO / "bench" / "frp"
RUN = "frp-olmoe-5090-2"
BOX = FRP / "receipts" / RUN
LAUNCH = "5da94d9917e026baeb411fa3025584a771f94e36"
PACKAGE_TREE = "85278f28cd1a3e99111aae926af775b40231b60f"   # main's at 3599af93 plus experts4bit_qlora/engines/fp32_router.py
VERDICT_SHA256 = "83a6dca0e319ca9876b6ef7fba5490d197ca7fa5e0686e1ad85f34e6f55bc2e0"
# (files in SHA256SUMS, store-only, committed besides README.md, SHA256SUMS and STORE-ONLY.sha256)
COUNTS = (107, 29, 78)
# registration/frp at 5da94d99: the kit as the box ran it
KIT_SHA256 = {
    "bench/frp/FRP-PREREG.md": "21ee186025f1fa457358a6a230a768046bc1c58527499eec6afcf9875e5d042a",
    "bench/frp/FRP-PREREG-AMENDMENT-1.md": "672fb104aea9826613183b99cfbd1b9a629e8e3a7b198d23f4f431cbfeb37e81",
    "bench/frp/frp_box.py": "48e66d3d73260f474ae203f58e90392d716bfc1266b6636205e29b8f28df0a96",
    "bench/frp/frp_reduce.py": "48b3c78fd9a03733adc8b5cd9a002bf1cf22b2e924bf43418cc1e2c577418085",
    "bench/frp/frp_run.sh": "38c7071a98c4aa9f2464d6b12040263cd05ffbe0bb26d23cda47ad54715ded11",
    "bench/frp/frp_manifest_template.json": "fe820f31f07be0de3cec70be347412e4e689d4fe9b465c0e4935ec969d6ce898",
    "tests/test_frp_kit.py": "57b737904d2c227e0a2734fa5222a6da4f365b0cad526bd0e8a0f4a69e0556c9",
}
# the option's module as the launch commit shipped it (the box hashed what it installed; this pull request merges those
# bytes unchanged, and the consequence's docstring lines follow in their own pull request)
FP32_ROUTER_AT_LAUNCH = "1f3b19d1a7fd7d033b0748352c5a472a718a3a06df3db0f67c8712f0bebff942"
# staged copies of committed code outside the kit, by the tree path whose bytes they hold
STAGED_CODE = {
    "frl_router.py": "bench/frl/frl_router.py",
    "n9_datasets.py": "bench/flagship-matrix/drivers/n9_datasets.py",
    "p140_box.py": "bench/p140/p140_box.py",
    "tc1_arm.py": "bench/tc1/tc1_arm.py",
    "tc1_reduce.py": "bench/tc1/tc1_reduce.py",
    "tc1_run.sh": "bench/tc1/tc1_run.sh",
    "tp4_alpaca.py": "bench/tp4/tp4_alpaca.py",
    "xfr_box.py": "bench/xfr/xfr_box.py",
    "xmb_box.py": "bench/xmb/xmb_box.py",
    "xnf_box.py": "bench/xnf/xnf_box.py",
    "xnf_reduce.py": "bench/xnf/xnf_reduce.py",
}
# bench/tc1's reducer and box script are shared, and TC1 amendment 84 changed both after this lane had been read. Its boxes' copies are held to
# the bytes they were launched with (4d58d3ee's, bench/common/README.md rule 6), never to the tree's later ones.
AT_LAUNCH = {"tc1_reduce.py": "81d4f25c117016a8f205f52718bc34fd249559b95c7724bd6ebc216d517259ea",
             "tc1_run.sh": "7f00c93dbc74953fa7ae105945705947efaa77ba782943d9f4f3c486f4de86ba"}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sums(name):
    out = {}
    for line in (BOX / name).read_text().splitlines():
        if line and not line.startswith("#"):
            digest, path = line.split("  ", 1)
            out[path] = digest
    return out


def _reducer():
    spec = importlib.util.spec_from_file_location("frp_reduce_results", FRP / "frp_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _verdict():
    return json.loads((BOX / "verdict.json").read_text())


def _flat(text):
    return " ".join(text.split())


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
    assert sums["verdict.json"] == VERDICT_SHA256


def test_the_runner_invokes_the_reducer_as_the_re_derivation_does():
    assert 'python frp_reduce.py --dir "$W" --out "$W/verdict.json"' in (FRP / "frp_run.sh").read_text()


def test_the_verdict_re_derives_byte_for_byte(tmp_path):
    out = tmp_path / "verdict.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        rc = _reducer().main(["--dir", str(BOX), "--out", str(out)])
    assert rc in (None, 0)
    assert out.read_bytes() == (BOX / "verdict.json").read_bytes()
    lines = [ln for ln in (BOX / "summary.txt").read_text().splitlines() if ln.startswith("FRP_VERDICT ")]
    assert stdout.getvalue().splitlines() == lines


def test_the_reading_is_the_one_results_states():
    v = _verdict()
    assert (v["verdict"], v["reasons"]) == ("READ", [])
    q1 = v["q1"]
    assert q1["answer"] == "PASSES" and q1["contrast"]["reading"] == "NOISE" and q1["contrast"]["df"] == 38
    assert round(q1["contrast"]["gap"], 5) == 0.00127
    assert [round(x, 5) for x in q1["contrast"]["ci90"]] == [-0.00127, 0.0038]
    assert [round(x, 5) for x in q1["contrast"]["ci95"]] == [-0.00178, 0.00431]
    assert {k: round(x, 5) for k, x in q1["means"].items()} == {"B1": 1.01941, "P1": 1.02136, "P4": 1.02263}
    assert q1["gross"]["G1"] == {"held": True, "max_rel_diff": 0.0}
    assert q1["gross"]["G2"]["held"] and q1["gross"]["G2"]["min_cosine"] >= 0.99996
    q2 = v["q2"]
    assert q2["reading"] == "BYTE_EQUAL"
    assert all(p["equal"] and p["max_abs"] == 0.0 for p in q2["pairs"].values()) and len(q2["pairs"]) == 2
    q3 = v["q3"]
    assert (q3["cost"]["reading"], q3["cost"]["computed"]) == ("UNTESTED", "NO_COST")
    assert (q3["g4"]["reading"], q3["g4"]["computed"]) == ("UNTESTED", "FASTER")
    assert [round(q3["cost"]["halves"][h], 4) for h in "ab"] == [1.0077, 0.9975]
    assert [round(q3["g4"]["halves"][h], 4) for h in "ab"] == [1.3389, 1.3389]
    ratios = {k: round(x, 4) for k, x in q3["self_pairs"]["ratios"].items()}
    assert ratios == {"B1": 0.9953, "P1": 1.0339, "P4": 1.0181} and list(q3["self_pairs"]["drifting"]) == ["P1"]
    r = v["reporting"]
    assert r["router_cost_heldout"]["reading"] == "NOISE" and round(r["router_cost_heldout"]["gap"], 5) == 0.00195
    assert [round(x, 5) for x in r["router_cost_heldout"]["ci95"]] == [-0.00092, 0.00481]
    assert round(r["sd_pooled"]["value"], 5) == 0.00438 and r["sd_pooled"]["interval95"]["df"] == 57
    assert r["peak_alloc_max"] == {"B1": 2451841024, "P1": 2465610752, "P4": 2915604992}
    assert all(r["step0_bytes_repeat"].values())
    assert all(val for key, val in r["xof_step0"].items() if key != "xof")
    text = (FRP / "RESULTS-frp.md").read_text()
    for number in ("+0.00127", "-0.00127", "0.00380", "-0.00178", "0.00431", "1.02263", "1.02136", "1.01941", "0.99996",
                   "1.0077", "0.9975", "1.3389", "0.9953", "1.0339", "1.0181", "+0.00195", "-0.00092", "0.00481",
                   "0.00438", "2,451,841,024", "2,465,610,752", "2,915,604,992", "0.4366", "0.4223", "0.4337", "0.4358",
                   "0.4438", "0.3274", VERDICT_SHA256):
        assert number in text, number


def test_the_quoted_half_walls_and_arm_walls_are_the_verdicts():
    walls = _verdict()["reporting"]["arm_walls"]
    import statistics
    half = {(k, h): statistics.median(walls[f"{k}-{r:02d}"] for r in rs)
            for k in ("P1", "B1") for h, rs in (("a", range(1, 11)), ("b", range(11, 21)))}
    assert {key: round(x, 4) for key, x in half.items()} == {("P1", "a"): 0.4366, ("P1", "b"): 0.4223,
                                                             ("B1", "a"): 0.4337, ("B1", "b"): 0.4358}
    assert (round(walls["F1-01"], 4), round(walls["F4-01"], 4)) == (0.4438, 0.3274)


def test_every_licence_quote_is_the_registrations_text():
    text = (FRP / "RESULTS-frp.md").read_text()
    section = text.split("## What it licenses", 1)[1].split("\n## ", 1)[0]
    source = _flat((FRP / "FRP-PREREG.md").read_text() + "\n" + (FRP / "FRP-PREREG-AMENDMENT-1.md").read_text())
    quotes = re.findall(r'"([^"]+)"', _flat(section))
    assert len(quotes) == 3
    for q in quotes:
        assert q in source, q


def test_no_claim_row_as_registered():
    rows = json.loads((REPO / "docs" / "claims.json").read_text())
    rows = rows["claims"] if isinstance(rows, dict) else rows
    assert not any(".frp." in r["id"] for r in rows)


def test_the_kit_is_registration_branchs_bytes():
    # The kit test reads its guards with manifest_guard.holds since #2326; it is hashed with those two lines put back.
    for path, digest in KIT_SHA256.items():
        assert sha_as_registered(REPO / path) == digest, path


def test_the_staged_copies_are_this_trees_files():
    store_only = _sums("STORE-ONLY.sha256")
    for name in ("frp_box.py", "frp_reduce.py", "frp_run.sh"):
        assert _sha(FRP / name) == store_only[name], name
    for name, path in STAGED_CODE.items():
        assert (AT_LAUNCH.get(name) or _sha(REPO / path)) == store_only[name], name


def test_the_box_ran_the_launch_commits_option_and_kit():
    copies = json.loads((BOX / "router_pkg.json").read_text())["copies"]
    assert copies["fp32_router.py"] == FP32_ROUTER_AT_LAUNCH
    assert copies["frp_box.py"] == KIT_SHA256["bench/frp/frp_box.py"]
    for name in ("p140_box.py", "xmb_box.py", "xnf_box.py", "xfr_box.py"):
        assert copies[name] == _sha(REPO / STAGED_CODE[name]), name


def test_the_registration_record_is_the_bytes_the_box_read():
    reg = json.loads((BOX / "registration.json").read_text())
    assert reg["path"] == "bench/frp/FRP-PREREG.md" and reg["state"] == "pushed"
    assert reg["commit"] == LAUNCH and reg["ref"] == "refs/heads/registration/frp"
    assert reg["package_tree"] == PACKAGE_TREE
    assert _sha(FRP / "FRP-PREREG.md") == reg["blob_sha256"]


def test_every_record_names_the_launch_commit_and_the_registered_stack():
    names = ["warmup_pkg.json", "warmup_frl.json"] + sorted(p.name for p in BOX.glob("arm_*.json"))
    assert len(names) == 64
    for name in names:
        ver = json.loads((BOX / name).read_text())["versions"]
        assert ver["e4b_commit"] == LAUNCH, name
        assert (ver["torch"], ver["transformers"], ver["bitsandbytes"], ver["gnf4_commit"]) == (
            "2.8.0+cu128", "5.18.0", "0.50.2", "30adb1bfa76f95f9ce4a4c29734b8f36de907eca"), name
        assert (ver["gpu"], ver["cc"]) == ("NVIDIA GeForce RTX 5090", [12, 0]), name


# Merge before citation (AGENTS.md): that FRP's pull request merged the package the box installed is checked on main by
# scripts/check_premerge_receipts.py (the box's package tree on main's first-parent history) and above by the staged
# copies' bytes. The live package files move on after the merge (lane BIX changes layer_major.py), so nothing pins them.
