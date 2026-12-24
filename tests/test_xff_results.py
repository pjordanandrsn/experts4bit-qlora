# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane XFF's committed reading (bench/xff/RESULTS-xff.md): each box's verdict re-derives from its committed receipts
with the committed reducer; the licence quotes are the registration's text; and the kit, and each box's staged copies of
it and of the shared code, are this tree's files at registration/xff's 3b0458bd.

Byte for byte on Linux, the boxes' platform. FRL's exact interval runs through ``math.lgamma``, ``math.exp`` and
``math.log1p``, so off Linux the reported interval ends may differ in their last digits; every other value must be the
box's and those within 1e-12. No verdict reads them (P2's rule decides on exact rational tails).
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
XFF = REPO / "bench" / "xff"
PACKAGE_TREE = "c21188d671c957f6619012384234d92f5826b0fb"
BOXES = {
    "xff-olmoe-5090-1": {"family": "olmoe", "launch": "b257d237f3d855695816f3b51f2b5f2fbd6757c7",
                         "verdict": "71e357e5b45e038c7bd528bd1bfc0f7796782e4e95ecfe5da54c018337b1551b",
                         "layers": 16, "top_k": 8, "revision": "7f1c97f440f06ce36705e4f2b843edb5925f4498",
                         "positions": [128, 192, 350, 508], "real_tokens": 811, "weights": "torch.bfloat16"},
    "xff-mixtral-5090-2": {"family": "mixtral", "launch": "3b0458bdf76aef2869a44b0763013878b7518ede",
                           "verdict": "528a810e1f781e6dd2ffb474e884940b8a5c17fb84597a09a46437ca70987f2b",
                           "layers": 32, "top_k": 2, "revision": "eba92302a2861cdc0098cc54bc9f17cb2c47eb61",
                           "positions": [136, 206, 358, 532], "real_tokens": 861, "weights": "torch.float32"},
}
# (files in SHA256SUMS, store-only, committed besides README.md, SHA256SUMS and STORE-ONLY.sha256), per box
COUNTS = (42, 27, 15)
# registration/xff at 3b0458bd: the registration (alone at 27ad5ee4), the amendments and the kit as the boxes ran it
KIT_SHA256 = {
    "bench/xff/XFF-PREREG.md": "70069d4d4c77b2e9455c3481b34c0565d42c4f636e5618272b0dd0ed9484f078",
    "bench/xff/XFF-PREREG-AMENDMENT-1.md": "0194f35045491df403abf478a18a3b701577c6810790e446e6a496f10800e442",
    "bench/xff/XFF-PREREG-AMENDMENT-2.md": "374765eaf53a2aab0d39bfc7ef0e595cae69e6542e18716ccead3c34732b070c",
    "bench/xff/xff_box.py": "3af7d11d67657f73028ed12dca64b0ea7a3ddb50c82f4ac0866f5c81ea90d741",
    "bench/xff/xff_family.py": "912ed6a9b0a3a53673db753cdecc48d144989591ef0349f471086157221cc93b",
    "bench/xff/xff_reduce.py": "c30c04165cf769aa5dd4f391348539535df6b6daec707433c210c80e3fc4482a",
    "bench/xff/xff_run.sh": "36bb2ce4beb7506cd31d9f60ec7c9e3ca5da84aff00e43be3389bb7ca3e103bb",
    "bench/xff/family-olmoe/xff_family.env": "c4c59944fa53c1d82bed4a3e43e73518decdbe5a3b9170dfd6830d26e7d9d727",
    "bench/xff/family-mixtral/xff_family.env": "bc9c77228b211173b0214ac6df79dcb0d0dfe859de724dab1da8304e89eb988b",
    "tests/test_xff_kit.py": "a041a0c9ac033956440c6f44ef435a753d078363e21f4d2b61dd345de09799d9",
}
# staged copies of committed code, by the tree path whose bytes they hold ({family} is the box's)
STAGED_CODE = {
    "n9_datasets.py": "bench/flagship-matrix/drivers/n9_datasets.py",
    "frl_reduce.py": "bench/frl/frl_reduce.py",
    "frl_router.py": "bench/frl/frl_router.py",
    "p140_box.py": "bench/p140/p140_box.py",
    "tc1_arm.py": "bench/tc1/tc1_arm.py",
    "tc1_reduce.py": "bench/tc1/tc1_reduce.py",
    "tc1_run.sh": "bench/tc1/tc1_run.sh",
    "tp4_alpaca.py": "bench/tp4/tp4_alpaca.py",
    "xfr_box.py": "bench/xfr/xfr_box.py",
    "xff_box.py": "bench/xff/xff_box.py",
    "xff_family.py": "bench/xff/xff_family.py",
    "xff_reduce.py": "bench/xff/xff_reduce.py",
    "xff_run.sh": "bench/xff/xff_run.sh",
    "xff_family.env": "bench/xff/family-{family}/xff_family.env",
}
# bench/tc1's reducer and box script are shared, and TC1 amendment 84 changed both after this lane had been read. Its boxes' copies are held to
# the bytes they were launched with (4d58d3ee's, bench/common/README.md rule 6), never to the tree's later ones.
AT_LAUNCH = {"tc1_reduce.py": "81d4f25c117016a8f205f52718bc34fd249559b95c7724bd6ebc216d517259ea",
             "tc1_run.sh": "7f00c93dbc74953fa7ae105945705947efaa77ba782943d9f4f3c486f4de86ba"}
# the reported floats the platform's maths library may move (FRL's Clopper-Pearson interval), and nothing else
LIBM = {("numbers", p, k, i) for p in ("P2", "P2_g2") for k in ("p_interval", "r_interval") for i in (0, 1)}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sums(run, name):
    out = {}
    for line in (XFF / "receipts" / run / name).read_text().splitlines():
        if line and not line.startswith("#"):
            digest, path = line.split("  ", 1)
            out[path] = digest
    return out


def _reducer():
    spec = importlib.util.spec_from_file_location("xff_reduce_results", XFF / "xff_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
    return json.loads((XFF / "receipts" / run / "verdict.json").read_text())


def _ws(text):
    return " ".join(text.split())


@pytest.mark.parametrize("run", sorted(BOXES))
def test_the_committed_files_are_the_stores_and_every_file_is_accounted_for(run):
    box = XFF / "receipts" / run
    sums, store_only = _sums(run, "SHA256SUMS"), _sums(run, "STORE-ONLY.sha256")
    committed = {p.relative_to(box).as_posix() for p in box.rglob("*") if p.is_file()}
    committed -= {"README.md", "SHA256SUMS", "STORE-ONLY.sha256"}
    assert (len(sums), len(store_only), len(committed)) == COUNTS
    assert not committed & store_only.keys()
    assert committed | store_only.keys() == sums.keys()
    for path in committed:
        assert _sha(box / path) == sums[path], path
    for path, digest in store_only.items():
        assert sums[path] == digest, path
    assert sums["verdict.json"] == BOXES[run]["verdict"] == _sha(box / "verdict.json")


@pytest.mark.parametrize("run", sorted(BOXES))
def test_the_verdict_re_derives_and_only_the_interval_ends_may_move_off_linux(tmp_path, run):
    mod = _reducer()
    out = tmp_path / "verdict.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert mod.main(["--family", BOXES[run]["family"], "--dir", str(XFF / "receipts" / run), "--out", str(out)]) == 0
    lines = [ln for ln in (XFF / "receipts" / run / "summary.txt").read_text().splitlines()
             if ln.startswith("XFF_VERDICT ")]
    assert stdout.getvalue().splitlines() == lines
    got = out.read_bytes()
    if sys.platform.startswith("linux"):
        assert hashlib.sha256(got).hexdigest() == BOXES[run]["verdict"], "Linux, the box's platform: byte for byte"
        return
    box, ours = dict(_flat(_verdict(run))), dict(_flat(json.loads(got)))
    assert box.keys() == ours.keys()
    for k in box:
        if box[k] != ours[k]:
            assert k in LIBM, k
            assert math.isclose(box[k], ours[k], rel_tol=1e-12), (k, box[k], ours[k])


def test_the_olmoe_reading_is_the_one_results_states():
    v = _verdict("xff-olmoe-5090-1")
    assert v["verdicts"] == {"P0_bf16": "HELD", "P0_fp32": "HELD", "P1": "REPORTED", "P2": "HELD", "P3": "REPORTED",
                             "P4": "HELD", "P5": "HELD"}
    assert v["answer"] == {"family": "olmoe", "P2": "HELD", "P5": "HELD", "P4": "HELD"} and v["reasons"] == {}
    for r in ("bf16", "fp32"):
        assert v["binding"][r] == {"void": [], "repeats": [], "replay": [], "P0": "HELD"}, r
    nb, nf = v["numbers"]["bf16"], v["numbers"]["fp32"]
    assert nb["decisions"] == nf["decisions"] == 12_976 == 811 * 16 and nb["real_tokens"] == 811
    assert (nb["G2"]["A"], nb["G4"]["A"], nb["R2"]["L"], nb["R4"]["L"]) == (618, 603, 146, 141)
    assert (nf["G2"]["A"], nf["G4"]["A"], nf["R2"]["L"], nf["R4"]["L"]) == (0, 0, 0, 0)
    assert nb["G1b"]["A"] == nf["G1b"]["A"] == 0
    assert nb["ties"]["n"] == 223 and round(nb["ties"]["share"], 4) == 0.0172 and nf["ties"]["n"] == 0
    assert v["numbers"]["P2"]["n_f"] == 0 and v["numbers"]["P2"]["n_b"] == 603
    assert round(v["numbers"]["P2"]["r_interval"][1], 4) == 0.0061
    assert v["numbers"]["P4"]["gap_f4"] == 0.0 and v["numbers"]["P4"]["gap_b4"] == 0.02095688974049355
    assert v["numbers"]["P5"] == {"A_f2": 0, "A_f4": 0, "L_f2": 0, "L_f4": 0}
    assert v["numbers"]["P2_by_sequence"]["bf16"] == {"0": 37, "1": 40, "2": 41, "3": 79, "4": 143, "5": 25, "6": 59,
                                                      "7": 179}
    assert nb["G4"]["by_margin"] == {"0": 89, "(0,1]": 144, "(1,2]": 74, "(2,4]": 90, "(4,8]": 78, "(8,16]": 51,
                                     ">16": 77}
    assert nb["G4_vs_G2_by_micro_batch"] == [61, 139, 167, 238] and nf["G4_vs_G2_by_micro_batch"] == [0, 0, 0, 0]
    assert (sum(nb["R4"]["changed_rows"]["weights"]), sum(nf["R4"]["changed_rows"]["weights"])) == (10_837, 0)
    assert set(nf["R2"]["changed_rows"]["logits"]) == {328} and set(nf["R4"]["changed_rows"]["logits"]) == {483}


def test_the_mixtral_reading_is_the_one_results_states():
    v = _verdict("xff-mixtral-5090-2")
    assert v["verdicts"] == {"P0_bf16": "HELD", "P0_fp32": "HELD", "P1": "REPORTED", "P2": "FALSIFIED",
                             "P3": "REPORTED", "P4": "HELD", "P5": "FALSIFIED"}
    assert v["answer"] == {"family": "mixtral", "P2": "FALSIFIED", "P5": "FALSIFIED", "P4": "HELD"}
    assert v["reasons"] == {}
    for r in ("bf16", "fp32"):
        assert v["binding"][r] == {"void": [], "repeats": [], "replay": [], "P0": "HELD"}, r
    nb, nf = v["numbers"]["bf16"], v["numbers"]["fp32"]
    assert nb["decisions"] == nf["decisions"] == 27_552 == 861 * 32 and nb["real_tokens"] == 861
    assert (nb["G2"]["A"], nb["G4"]["A"], nb["R2"]["L"], nb["R4"]["L"]) == (224, 257, 28, 37)
    assert (nf["G2"]["A"], nf["G4"]["A"], nf["R2"]["L"], nf["R4"]["L"]) == (230, 232, 0, 0)
    assert nb["ties"]["n"] == 51 and round(nb["ties"]["share"], 4) == 0.0019 and nf["ties"]["n"] == 0
    p2, p2g2 = v["numbers"]["P2"], v["numbers"]["P2_g2"]
    assert (p2["n_f"], p2["n_b"], round(p2["ratio"], 4)) == (232, 257, 0.9027)
    assert [round(x, 4) for x in p2["r_interval"]] == [0.7526, 1.0823]
    assert (p2g2["reading"], p2g2["n_f"], p2g2["n_b"], round(p2g2["ratio"], 4)) == ("FALSIFIED", 230, 224, 1.0268)
    assert [round(x, 4) for x in p2g2["r_interval"]] == [0.8505, 1.2398]
    p4 = v["numbers"]["P4"]
    assert (p4["gap_b4"], p4["gap_f4"]) == (0.0068719000109949725, 0.0032813865060157764)
    assert p4["gap_f4"] <= 0.8 * p4["gap_b4"] and round(p4["ratio_f_b"], 3) == 0.478
    assert v["numbers"]["P5"] == {"A_f2": 230, "A_f4": 232, "L_f2": 0, "L_f4": 0}
    assert v["numbers"]["P2_by_sequence"] == {
        "bf16": {"0": 35, "1": 22, "2": 27, "3": 17, "4": 37, "5": 23, "6": 18, "7": 78},
        "fp32": {"0": 37, "1": 5, "2": 33, "3": 23, "4": 32, "5": 5, "6": 34, "7": 63}}
    assert nf["G4"]["by_margin"] == {"0": 0, "(0,1]": 44, "(1,2]": 31, "(2,4]": 43, "(4,8]": 35, "(8,16]": 32,
                                     ">16": 47}
    assert {s: (x["kind"], x["first_layer"]) for s, x in nf["G4"]["seeds"].items()} == {
        **{str(s): ("router", 1) for s in range(6)}, "6": ("expert", 1), "7": ("expert", 1)}
    assert all(x["kind"] == "router" for x in nf["G2"]["seeds"].values())
    assert nb["G4_vs_G2_by_micro_batch"] == [42, 54, 49, 94] and nf["G4_vs_G2_by_micro_batch"] == [37, 66, 36, 90]
    assert (sum(nb["R4"]["changed_rows"]["weights"]), sum(nf["R4"]["changed_rows"]["weights"])) == (22_324, 13_420)
    assert set(nf["R2"]["changed_rows"]["logits"]) == {861} and set(nf["R4"]["changed_rows"]["logits"]) == {511}


def test_results_quotes_the_numbers_it_states():
    text = (XFF / "RESULTS-xff.md").read_text()
    for number in ("12,976", "27,552", "618", "603 (4.65% of `D`)", "257 (0.93% of `D`)", "146 / 141", "28 / 37",
                   "223 (1.72%)", "51 (0.19%)", "0 to 0.0061", "0.7526 to 1.0823", "0.8505 to 1.2398", "0.9027",
                   "1.0268", "0.02095688974049355", "0.007520786904390598", "0.0068719000109949725",
                   "0.0032813865060157764", "0.005713192566928648", "0.004913797777455131", "0.478", "0.860",
                   "| 37 | 40 | 41 | 79 | 143 | 25 | 59 | 179 |", "| 37 | 5 | 33 | 23 | 32 | 5 | 34 | 63 |",
                   "| 89 | 144 | 74 | 90 | 78 | 51 | 77 |", "| 0 | 44 | 31 | 43 | 35 | 32 | 47 |", "10,837", "22,324",
                   "13,420", "61, 139, 167, 238", "37, 66, 36, 90", "0.233", "1.219", "0.022", "1.474", "71e357e5",
                   "528a810e"):
        assert number in text, number


def test_every_licence_quote_is_the_registrations_text():
    text = (XFF / "RESULTS-xff.md").read_text()
    section = text.split("## What it licenses", 1)[1].split("\n## ", 1)[0]
    source = _ws((XFF / "XFF-PREREG.md").read_text())
    quotes = re.findall(r'"([^"]+)"', _ws(section))
    assert len(quotes) >= 14
    for q in quotes:
        assert q in source, q
    rows = {
        "P2 HELD": ("On that family, an RTX 5090, P140's step-0 fixture, the fp32 router removes at least half of the route "
                    "flips that grouping micro-batches into one MoE dispatch causes: XFR's reading carries there.",
                    "Any default; other models, cards, fixtures or steps; training quality; which channel the flips "
                    "came from."),
        "P2 FALSIFIED": ("The fp32 router does not remove most of grouping's route flips on that family: XFR's reading "
                         "does not carry there.", "A claim that routing is or is not what moves the loss."),
        "P5 HELD / FALSIFIED": ("On that box and fixture, grouping changed no routing decision under the fp32 router / "
                                "still changes some.",
                                "Batch invariance of the losses or the gradients; a rate beyond the counts."),
        "P4 HELD / FALSIFIED": ("The measured step-0 loss gap at `g = 4` under the fp32 router on that box, against 0.8 "
                                "of the bf16 router's.",
                                "A bound on any other step or box; a claim that the router causes the gap (it mixes "
                                "channels 3 and 4)."),
        "P0 HELD": ("Under that router, layer-major at `g = 1` and XMB's split were byte-exact on the card at step 0 for "
                    "that family.", "Any claim about grouped routing."),
        "P1, P3 REPORTED": ("Descriptions, with the counts.", "A mechanism."),
    }
    for outcome, (licence, not_licensed) in rows.items():
        assert licence in quotes and not_licensed in quotes, outcome
        assert f"| {outcome} | {licence} | {not_licensed} |" in source, outcome
    assert "No claim is added to `docs/claims.json` by this document." in quotes
    assert "No result is cited until the lane's pull request is on `main` with green CI." in quotes
    assert "No claim row and no STATUS clause." in section


def test_no_claim_row_or_status_clause_names_xff():
    claims = (REPO / "docs" / "claims.json").read_text()
    assert "xff" not in claims.lower()
    assert "XFF" not in (REPO / "docs" / "STATUS.md").read_text()


def test_the_kit_is_registration_branchs_bytes():
    # The kit test reads its guards with manifest_guard.holds since #2326; it is hashed with those two lines put back.
    for path, digest in KIT_SHA256.items():
        assert sha_as_registered(REPO / path) == digest, path


@pytest.mark.parametrize("run", sorted(BOXES))
def test_the_staged_copies_are_this_trees_files(run):
    store_only = _sums(run, "STORE-ONLY.sha256")
    for name, path in STAGED_CODE.items():
        assert (AT_LAUNCH.get(name) or _sha(REPO / path.format(family=BOXES[run]["family"]))) == store_only[name], (run, name)


@pytest.mark.parametrize("run", sorted(BOXES))
def test_the_registration_is_the_bytes_the_box_read_and_mains_package(run):
    reg = json.loads((XFF / "receipts" / run / "registration.json").read_text())
    assert reg["path"] == "bench/xff/XFF-PREREG.md" and reg["state"] == "pushed"
    assert reg["commit"] == BOXES[run]["launch"] and reg["ref"] == "refs/heads/registration/xff"
    assert reg["package_tree"] == PACKAGE_TREE
    assert _sha(XFF / "XFF-PREREG.md") == reg["blob_sha256"]


@pytest.mark.parametrize("run", sorted(BOXES))
@pytest.mark.parametrize("router", ["bf16", "fp32"])
def test_each_record_names_the_launch_commit_and_the_registered_stack(run, router):
    b = BOXES[run]
    rec = json.loads((XFF / "receipts" / run / f"xff_{router}.json").read_text())
    ver = rec["versions"]
    assert rec["family"] == b["family"] and rec["router"] == router and rec["smoke"] is False
    assert rec["top_k"] == b["top_k"] and rec["n_layers"] == b["layers"]
    assert ver["e4b_commit"] == ver["e4b_sha_env"] == b["launch"] and ver["e4b"] == "0.59.0"
    assert (ver["torch"], ver["transformers"], ver["bitsandbytes"], ver["gnf4_commit"], ver["model_revision"]) == (
        "2.8.0+cu128", "5.18.0", "0.50.2", "30adb1bfa76f95f9ce4a4c29734b8f36de907eca", b["revision"])
    assert (ver["gpu"], ver["cc"]) == ("NVIDIA GeForce RTX 5090", [12, 0])
    assert rec["fixture"]["positions"] == b["positions"] and rec["fixture"]["real_tokens"] == b["real_tokens"]
    off = {"allow_tf32": False, "float32_matmul_precision": "highest"}
    assert rec["receipt"]["tf32_at_start"] == rec["receipt"]["tf32_at_receipt"] == off
    ev = rec["receipt"]["evidence"]
    assert len(ev) == b["layers"] and all(bool(e.get("rebound")) is (router == "fp32") for e in ev)
    if router == "fp32":
        assert all(e["weight_bits_equal"] and e["logits_dtypes"] == ["torch.float32"] for e in ev)
        assert all(e["weights_dtypes"] == [b["weights"]] and e["bf16_exact"] < 0.01 * e["logits"] for e in ev)
