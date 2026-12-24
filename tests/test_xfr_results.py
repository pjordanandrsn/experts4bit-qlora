# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane XFR's committed reading (bench/xfr/RESULTS-xfr.md): the box's verdict re-derives from its committed receipts
with the committed reducer; the licence quotes are the registration's text; and the kit, and the box's staged copies of
it and of FRL's switch, are this tree's files at registration/xfr's 5d740b5c.

Byte for byte on Linux, the box's platform, on any Python: every ``sum()`` in the reducer adds integers, so Python 3.12's
compensated float ``sum()`` cannot move a byte (a test swaps in a left-to-right ``sum()`` and requires the same output).
What can move is the platform's maths library: FRL's exact interval runs through ``math.lgamma``, ``math.exp`` and
``math.log1p``, and on macOS four reported interval ends differ in their last digits. Off Linux every other value must be
the box's and those four within 1e-12; no verdict reads them (P2's rule decides on exact rational tails).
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
XFR = REPO / "bench" / "xfr"
RUN = XFR / "receipts" / "xfr-5090-1"
LAUNCH = "5d740b5c5f9adf3f6c6e5ebeda37c91758b02707"
PACKAGE_TREE = "47e45d012629bdf001bd272866391ec408603b16"
VERDICT_SHA256 = "1f330af0e6391c8c937dfe4fe0b4bb085e4c86af5ccc2c7a124b94aa1d830267"
# (files in SHA256SUMS, store-only, committed besides README.md, SHA256SUMS and STORE-ONLY.sha256)
COUNTS = (36, 22, 14)
# registration/xfr at 5d740b5c: the registration (alone at fbd28faa) and the kit as the box ran it
KIT_SHA256 = {
    "bench/xfr/XFR-PREREG.md": "916a64914905f4bcf09ecd600dd1a5fa1e09ebfab3a322efe9fecf2b5e198ad2",
    "bench/xfr/xfr_box.py": "eda30bfff5c4a56a0bd5d7bddce50483f9b9b74dd209cdd67223abc3d538b64e",
    "bench/xfr/xfr_manifest_template.json": "ee2717b3bf99f550f98fab2dda829aa9795341e33c0ac715d97be83687da6650",
    "bench/xfr/xfr_reduce.py": "9c17f177d511ebe36556c9e773472c668460f16a19ba7ed13390b362ba2bdeec",
    "bench/xfr/xfr_run.sh": "ed5bd95f002e18723e29a8d1be4cdb5722a307e912c4e31423d2ee1bd999ef48",
    "tests/test_xfr_kit.py": "740c5f1580952e1309c6876d4f272b887d7a68127e122f787c2c3448edf49dbe",
    # "changelog.d/xfr-registered-2255.md" was folded into CHANGELOG.md by release 0.59.0 (no longer a file).
}
# staged copies of committed code, by the tree path whose bytes they hold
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
    "xfr_reduce.py": "bench/xfr/xfr_reduce.py",
    "xfr_run.sh": "bench/xfr/xfr_run.sh",
}
# bench/tc1's reducer and box script are shared, and TC1 amendment 84 changed both after this lane had been read. Its boxes' copies are held to
# the bytes they were launched with (4d58d3ee's, bench/common/README.md rule 6), never to the tree's later ones.
AT_LAUNCH = {"tc1_reduce.py": "81d4f25c117016a8f205f52718bc34fd249559b95c7724bd6ebc216d517259ea",
             "tc1_run.sh": "7f00c93dbc74953fa7ae105945705947efaa77ba782943d9f4f3c486f4de86ba"}
# the reported floats the platform's maths library may move (FRL's Clopper-Pearson interval), and nothing else
LIBM = {("numbers", "P2", "p_interval", 0), ("numbers", "P2", "p_interval", 1), ("numbers", "P2", "r_interval", 0),
        ("numbers", "P2", "r_interval", 1), ("numbers", "P2_g2", "p_interval", 0), ("numbers", "P2_g2", "p_interval", 1),
        ("numbers", "P2_g2", "r_interval", 0), ("numbers", "P2_g2", "r_interval", 1)}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sums(name):
    out = {}
    for line in (RUN / name).read_text().splitlines():
        if line and not line.startswith("#"):
            digest, path = line.split("  ", 1)
            out[path] = digest
    return out


def _reducer():
    spec = importlib.util.spec_from_file_location("xfr_reduce_results", XFR / "xfr_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _left_to_right(iterable, start=0):
    """Python 3.11's ``sum()`` over floats: one add at a time, no compensation."""
    acc = start
    for x in iterable:
        acc = acc + x
    return acc


def _rederive(tmp_path, monkeypatch=None):
    mod = _reducer()
    if monkeypatch is not None:
        monkeypatch.setattr(mod, "sum", _left_to_right, raising=False)
        monkeypatch.setattr(mod.FRL, "sum", _left_to_right, raising=False)
    out = tmp_path / "verdict.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert mod.main(["--dir", str(RUN), "--out", str(out)]) == 0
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


def _verdict():
    return json.loads((RUN / "verdict.json").read_text())


def _ws(text):
    return " ".join(text.split())


def test_the_committed_files_are_the_stores_and_every_file_is_accounted_for():
    sums, store_only = _sums("SHA256SUMS"), _sums("STORE-ONLY.sha256")
    committed = {p.relative_to(RUN).as_posix() for p in RUN.rglob("*") if p.is_file()}
    committed -= {"README.md", "SHA256SUMS", "STORE-ONLY.sha256"}
    assert (len(sums), len(store_only), len(committed)) == COUNTS
    assert not committed & store_only.keys()
    assert committed | store_only.keys() == sums.keys()
    for path in committed:
        assert _sha(RUN / path) == sums[path], path
    for path, digest in store_only.items():
        assert sums[path] == digest, path
    assert sums["verdict.json"] == VERDICT_SHA256 == _sha(RUN / "verdict.json")


def test_the_verdict_re_derives_and_only_the_interval_ends_may_move_off_linux(tmp_path):
    got, stdout = _rederive(tmp_path)
    lines = [ln for ln in (RUN / "summary.txt").read_text().splitlines() if ln.startswith("XFR_VERDICT ")]
    assert stdout.splitlines() == lines
    if sys.platform.startswith("linux"):
        assert hashlib.sha256(got).hexdigest() == VERDICT_SHA256, "Linux, the box's platform: byte for byte"
        return
    box, ours = dict(_flat(_verdict())), dict(_flat(json.loads(got)))
    assert box.keys() == ours.keys()
    for k in box:
        if box[k] != ours[k]:
            assert k in LIBM, k
            assert math.isclose(box[k], ours[k], rel_tol=1e-12), (k, box[k], ours[k])


def test_pythons_float_sum_cannot_move_the_bytes(tmp_path, monkeypatch):
    (tmp_path / "plain").mkdir()
    (tmp_path / "naive").mkdir()
    plain, _ = _rederive(tmp_path / "plain")
    naive, _ = _rederive(tmp_path / "naive", monkeypatch)
    assert naive == plain


def test_the_reading_is_the_one_results_states():
    v = _verdict()
    assert v["verdicts"] == {"P0_bf16": "HELD", "P0_fp32": "HELD", "P1": "REPORTED", "P2": "HELD", "P3": "REPORTED",
                             "P4": "HELD", "P5": "FALSIFIED"}
    assert v["answer"] == {"P2": "HELD", "P5": "FALSIFIED"} and v["reasons"] == {}
    for r in ("bf16", "fp32"):
        assert v["binding"][r] == {"void": [], "repeats": [], "replay": [], "P0": "HELD"}, r
    nb, nf = v["numbers"]["bf16"], v["numbers"]["fp32"]
    assert nb["decisions"] == nf["decisions"] == 36_768 and nb["real_tokens"] == 766
    assert (nb["G2"]["A"], nb["G4"]["A"], nb["R2"]["L"], nb["R4"]["L"]) == (3379, 3387, 438, 439)
    assert (nf["G2"]["A"], nf["G4"]["A"], nf["R2"]["L"], nf["R4"]["L"]) == (627, 168, 0, 0)
    assert nb["G1b"]["A"] == nf["G1b"]["A"] == 0
    assert nb["ties"]["n"] == 3485 and round(nb["ties"]["share"], 4) == 0.0948 and nf["ties"]["n"] == 0
    assert all(v["numbers"][r][p]["topk_only"] == 0 for r in ("bf16", "fp32") for p in ("G2", "G4", "R2", "R4"))
    p2, p2g2 = v["numbers"]["P2"], v["numbers"]["P2_g2"]
    assert (p2["n_f"], p2["n_b"], round(p2["ratio"], 4)) == (168, 3387, 0.0496)
    assert [round(x, 4) for x in p2["r_interval"]] == [0.0422, 0.0579]
    assert p2["tail_le_at_bar"] == 0.0 and p2["tail_ge_at_bar"] == 1.0
    assert (p2g2["reading"], p2g2["n_f"], p2g2["n_b"], round(p2g2["ratio"], 4)) == ("HELD", 627, 3379, 0.1856)
    assert [round(x, 4) for x in p2g2["r_interval"]] == [0.1701, 0.2021]
    assert v["numbers"]["P2_by_sequence"] == {
        "bf16": {"0": 319, "1": 208, "2": 488, "3": 444, "4": 598, "5": 136, "6": 286, "7": 908},
        "fp32": {"0": 160, "1": 0, "2": 0, "3": 0, "4": 5, "5": 3, "6": 0, "7": 0}}
    assert nf["G2"]["by_sequence"] == {"0": 0, "1": 0, "2": 0, "3": 0, "4": 0, "5": 0, "6": 14, "7": 613}
    p4 = v["numbers"]["P4"]
    assert p4["bar"] == 7.5e-3 and p4["gap_f4"] <= p4["bar"]
    assert (round(p4["gap_f4"], 5), round(p4["gap_f2"], 5), round(p4["ratio_f_b"], 3)) == (0.00164, 0.0007, 0.174)
    assert v["numbers"]["P1"]["xmb_bytes_reproduce"] is True and v["numbers"]["P1"]["xmb_g2_bytes_reproduce"] is True
    assert nb["gap"] == {"2": 0.009420458309198486, "4": 0.009420458309198486}
    assert v["numbers"]["P5"] == {"A_f2": 627, "A_f4": 168, "L_f2": 0, "L_f4": 0}
    assert nb["G4"]["by_margin"] == {"0": 1190, "(0,1]": 1344, "(1,2]": 477, "(2,4]": 289, "(4,8]": 82, "(8,16]": 5,
                                     ">16": 0}
    assert nf["G4"]["by_margin"] == {"0": 0, "(0,1]": 107, "(1,2]": 40, "(2,4]": 17, "(4,8]": 4, "(8,16]": 0, ">16": 0}
    assert nb["G4_vs_G2_by_micro_batch"] == [110, 603, 0, 0] and nf["G4_vs_G2_by_micro_batch"] == [160, 0, 8, 627]
    assert {s: x["kind"] for s, x in nf["G4"]["seeds"].items() if x["kind"]} == {"0": "router", "4": "router",
                                                                                  "5": "router"}
    assert all(x["kind"] in ("router", None) for r in ("bf16", "fp32") for p in ("G2", "G4")
               for x in v["numbers"][r][p]["seeds"].values())
    assert set(nf["R2"]["changed_rows"]["logits"]) == {493} and set(nf["R4"]["changed_rows"]["logits"]) == {448}
    assert (sum(nf["R2"]["changed_rows"]["weights"]), sum(nf["R4"]["changed_rows"]["weights"])) == (7, 4)
    text = (XFR / "RESULTS-xfr.md").read_text()
    for number in ("3,379", "3,387", "36,768", "627", "168", "438 / 439", "3,485 (9.48%)", "0.0496", "0.0422 to 0.0579",
                   "0.1856", "0.1701 to 0.2021", "0.00164", "0.00070", "0.174", "0.009420458309198486",
                   "0.0016370315688966897", "0.0007007032521142695", "1,190", "1,344", "| 0 | 107 | 40 | 17 | 4 |",
                   "110, 603, 0, 0", "160, 0, 8, 627", "| 160 | 0 | 0 | 0 | 5 | 3 | 0 | 0 |",
                   "| 0 | 0 | 0 | 0 | 0 | 0 | 14 | 613 |", "493", "448", "0.708", "34917", "about 20%", "about 60%"):
        assert number in text, number


def test_every_licence_quote_is_the_registrations_text():
    text = (XFR / "RESULTS-xfr.md").read_text()
    section = text.split("## What it licenses", 1)[1].split("\n## ", 1)[0]
    source = _ws((XFR / "XFR-PREREG.md").read_text())
    quotes = re.findall(r'"([^"]+)"', _ws(section))
    assert len(quotes) >= 12
    for q in quotes:
        assert q in source, q
    # the licence rows this reading uses, whole, as the registration's table has them
    rows = {
        "P2 HELD": ("On Qwen3-30B-A3B, an RTX 5090, P140's step-0 fixture, the fp32 router removes at least half of the "
                    "route flips that grouping micro-batches into one MoE dispatch causes. A later pull request may cite "
                    "it when proposing an fp32 router for `moe_group > 1`.",
                    "Any default; other models, cards, fixtures or steps; training quality; which channel the flips "
                    "came from."),
        "P5 FALSIFIED": ("Under the fp32 router, grouping still changes some decisions there.",
                         "A rate beyond the counts."),
        "P4 HELD / FALSIFIED": ("The measured step-0 loss gap at `g = 4` under the fp32 router on that box, against "
                                "7.5e-3.",
                                "A bound on any other step or box; a claim that the router causes the gap (it mixes "
                                "channels 3 and 4)."),
        "P0 HELD": ("Under that router, layer-major at `g = 1` and XMB's split were byte-exact on the card at step 0.",
                    "Any claim about grouped routing."),
        "P1, P3 REPORTED": ("Descriptions, with the counts.", "A mechanism."),
    }
    for outcome, (licence, not_licensed) in rows.items():
        assert licence in quotes and not_licensed in quotes, outcome
        assert f"| {outcome} | {licence} | {not_licensed} |" in source, outcome
    # the registration adds no claim, and so does this reading
    assert "No claim is added to `docs/claims.json` by this document." in quotes
    assert "No claim row and no STATUS clause." in section


def test_the_kit_is_registration_branchs_bytes():
    # The kit test reads its guards with manifest_guard.holds since #2326; it is hashed with those two lines put back.
    for path, digest in KIT_SHA256.items():
        assert sha_as_registered(REPO / path) == digest, path


def test_the_staged_copies_are_this_trees_files():
    store_only = _sums("STORE-ONLY.sha256")
    for name, path in STAGED_CODE.items():
        assert (AT_LAUNCH.get(name) or _sha(REPO / path)) == store_only[name], name


def test_the_registration_is_the_bytes_the_box_read_and_mains_package():
    reg = json.loads((RUN / "registration.json").read_text())
    assert reg["path"] == "bench/xfr/XFR-PREREG.md" and reg["state"] == "pushed"
    assert reg["commit"] == LAUNCH and reg["ref"] == "refs/heads/registration/xfr"
    assert reg["package_tree"] == PACKAGE_TREE
    assert _sha(XFR / "XFR-PREREG.md") == reg["blob_sha256"]


@pytest.mark.parametrize("router", ["bf16", "fp32"])
def test_each_record_names_the_launch_commit_and_the_registered_stack(router):
    rec = json.loads((RUN / f"xfr_{router}.json").read_text())
    ver = rec["versions"]
    assert rec["router"] == router and rec["smoke"] is False and rec["top_k"] == 8
    assert ver["e4b_commit"] == ver["e4b_sha_env"] == LAUNCH
    assert (ver["torch"], ver["transformers"], ver["bitsandbytes"], ver["gnf4_commit"], ver["model_revision"]) == (
        "2.8.0+cu128", "5.18.0", "0.50.2", "30adb1bfa76f95f9ce4a4c29734b8f36de907eca",
        "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39")
    assert (ver["gpu"], ver["cc"]) == ("NVIDIA GeForce RTX 5090", [12, 0])
    assert rec["fixture"]["positions"] == [114, 184, 332, 486] and rec["fixture"]["real_tokens"] == 766
    off = {"allow_tf32": False, "float32_matmul_precision": "highest"}
    assert rec["receipt"]["tf32_at_start"] == rec["receipt"]["tf32_at_receipt"] == off
    ev = rec["receipt"]["evidence"]
    assert len(ev) == 48 and all(e["rebound"] is (router == "fp32") for e in ev)
    if router == "fp32":
        assert all(e["weight_bits_equal"] and e["logits_dtypes"] == ["torch.float32"] for e in ev)
        assert all(e["weights_dtypes"] == ["torch.bfloat16"] and e["bf16_exact"] < 0.01 * e["logits"] for e in ev)
