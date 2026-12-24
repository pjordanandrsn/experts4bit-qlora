# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RPX's committed reading (bench/rpx/RESULTS-rpx.md): the box's verdict re-derives from its committed receipts with
the committed reducer, byte for byte; the receipt directory accounts for every file; the licence quotes are the
registration's text; the kit, and the box's staged copies of it, are registration/rpx's bytes at 6f2d3a66; and nothing
reaches the claim register, STATUS or the README (RESULTS-rpx.md, "What it licenses", says why the one row the
registration allows is withheld).

The reducer's two ``sum()`` calls add booleans and lists, never floats, so the Python 3.12 ``sum()`` change lane MNULL
met cannot move its bytes. The test still requires them with the interpreter's ``sum()`` and with a left-to-right one,
and pins that the reducer has no other ``sum()``.
"""
import ast
import builtins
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
RPX = REPO / "bench" / "rpx"
RUN = "rpx-5090-1"
BOX = RPX / "receipts" / RUN
LAUNCH = "6f2d3a66cea007d73e1a62783fa9472fed88d2f9"
PACKAGE_TREE = "47e45d012629bdf001bd272866391ec408603b16"
VERDICT_SHA256 = "1738e2d49f5411675fdf2bd70cdd4d5719aadedc8a66030ddb3ec0e66c6c9952"
COUNTS = (33, 18, 15)  # files in SHA256SUMS, store-only, committed besides README.md, SHA256SUMS and STORE-ONLY.sha256
XMB_ROW = "e4b.train.xmb.moe-group-4.layer-major-offload.qwen3.5090.2026-12-17"
# registration/rpx at 6f2d3a66, the launch commit: the registration (8529a660), Amendment 1 (6aa8d4fc) and the kit
KIT_SHA256 = {
    "bench/rpx/RPX-PREREG.md": "a058e08f7ce2385c8a905d915696b171156e56b3a143b226d1ed04e1b6b61a48",
    "bench/rpx/RPX-PREREG-AMENDMENT-1.md": "112560c139a204f3e98dd95388acceadf9b2129485daf2005bf44c68fd125ecc",
    "bench/rpx/rpx_box.py": "220c3ae0e25657744480f9846f2aa2bff87838ff3798782a5ff98a75d2462f9b",
    "bench/rpx/rpx_manifest_template.json": "06c991aadb0b6eff4122367897ba0e38cc3af130ea4da5259535dd63d71e0f89",
    "bench/rpx/rpx_reduce.py": "32b57cad082dfd29c17af1ef982da4a4f9d1173b00ac63712e9194b26dcd04f3",
    "bench/rpx/rpx_run.sh": "136aee14225b8dfc75f4afc6430806dee27291b1bcf64e49901bd93966cd2885",
    "tests/test_rpx_kit.py": "e1e1fcf1df92a815860c1a05266860c6f2ca21dd359c65418ed16e018eb90082",
    # "changelog.d/rpx-registered-2252.md" was folded into CHANGELOG.md by release 0.59.0 (no longer a file).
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
RECORDS = ("warmup.json", "census.json", "speed.json", "probe.json")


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
    spec = importlib.util.spec_from_file_location("rpx_reduce_results", RPX / "rpx_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _left_to_right(iterable, start=0):
    """Python 3.11's ``sum()``: one add at a time, no compensation."""
    acc = start
    for x in iterable:
        acc = acc + x
    return acc


def _verdict():
    return json.loads((BOX / "verdict.json").read_text())


def _flat(text):
    return " ".join(text.split())


def _registration_text():
    return " ".join(_flat((RPX / n).read_text()) for n in ("RPX-PREREG.md", "RPX-PREREG-AMENDMENT-1.md"))


def _results():
    return (RPX / "RESULTS-rpx.md").read_text()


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
    for name in RECORDS + ("verdict.json", "summary.txt", "registration.json"):
        assert name in committed, name
    for name in ("versions.txt", "logs/fetch.log", "data.json", "ds_manifest.json"):
        assert name in store_only, name


def test_the_reducer_sums_no_floats():
    """Its only ``sum()`` calls are the slow level's share (booleans) and the probe's binding (lists)."""
    source = (RPX / "rpx_reduce.py").read_text()
    calls = [ast.get_source_segment(source, n) for n in ast.walk(ast.parse(source))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sum"]
    assert sorted(calls) == sorted(["sum(v > 1.1 * med(o1) for v in o1)",
                                    "sum((_probe_binding(t, arms[t], n) for t in tags), [])"])


@pytest.mark.parametrize("naive", [True, False], ids=["left-to-right-sum", "this-pythons-sum"])
def test_the_verdict_re_derives_byte_for_byte(tmp_path, naive):
    mod = _reducer()
    if naive:
        mod.sum = _left_to_right
    out = tmp_path / "verdict.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert mod.main(["--dir", str(BOX), "--out", str(out)]) == 0
    assert hashlib.sha256(out.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == VERDICT_SHA256
    lines = [ln for ln in (BOX / "summary.txt").read_text().splitlines() if ln.startswith("RPX_VERDICT ")]
    assert stdout.getvalue().splitlines() == lines


def test_the_runner_calls_the_reducer_as_the_results_say():
    text = (RPX / "rpx_run.sh").read_text()
    assert 'python rpx_reduce.py --dir "$W" --out "$W/verdict.json"' in text
    assert "python bench/rpx/rpx_reduce.py --dir bench/rpx/receipts/rpx-5090-1 --out verdict.json" in _results()


def test_the_reading_is_the_one_results_states():
    v = _verdict()
    assert v["verdict"] == "VALID" and v["reasons"] == []
    assert v["P1"] == {"verdict": "HELD"} and v["P1_g1_control"] == {"verdict": "HELD"}
    assert v["P2"]["verdict"] == "FALSIFIED" and v["P3"]["verdict"] == "MULTIPLICATIVE"
    assert v["P4"]["verdict"] == "HELD" and v["P5"] == {"verdict": "HELD", "where": []}
    rho, i = v["P2"]["rho"], v["P3"]["I"]
    assert (round(rho["a"], 4), round(rho["b"], 4)) == (0.6833, 0.6894) and min(rho.values()) >= 0.60
    assert (round(i["a"], 4), round(i["b"], 4)) == (0.9832, 0.9999) and all(0.97 < x < 1.03 for x in i.values())
    assert [round(x, 3) for x in v["P2"]["c4_over_c1"].values()] == [2.777, 2.802]
    want = {  # per draw: S_R1, S_R4, S_X4, S_both, d_1, d_4, rho_prod; medians 1off 1on 4off 4on
        "a": ((1.2473, 1.2383, 1.4252, 1.7708, 0.7145, 0.4882, 0.7016), (3.5977, 2.8827, 2.5144, 2.0814)),
        "b": ((1.2399, 1.2414, 1.4261, 1.7825, 0.7086, 0.4885, 0.7012), (3.5780, 2.8800, 2.5156, 2.0748)),
    }
    text = _results()
    for draw, (ratios, medians) in want.items():
        d = v["speed"]["per_draw"][draw]
        got = tuple(round(d[k], 4) for k in ("S_R1", "S_R4", "S_X4", "S_both", "d_1", "d_4", "rho_prod"))
        assert got == ratios, draw
        assert tuple(round(d["medians"][a], 4) for a in ("1off", "1on", "4off", "4on")) == medians, draw
        for x in ratios + medians:
            assert f"{x:.4f}" in text, (draw, x)
    # the order of reading: self-pairs inside [0.98, 1.02], the gate (Amendment 1: 1.05), the product check (0.65)
    sp = v["speed"]["self_pairs"]
    assert all(0.98 <= x <= 1.02 for x in sp.values())
    assert {k: round(x, 4) for k, x in sp.items()} == {"1off": 0.998, "1on": 1.0021, "4off": 1.0, "4on": 0.999}
    assert min(v["speed"]["per_draw"][x]["S_R1"] for x in "ab") >= 1.05
    assert min(v["speed"]["per_draw"][x]["rho_prod"] for x in "ab") >= 0.65
    assert v["gross"]["G1"]["held"] and round(v["gross"]["G1"]["max_rel_diff"], 5) == 0.00942
    assert v["gross"]["G2"]["held"] and round(v["gross"]["G2"]["min_cosine_g4"], 5) == 0.98246
    assert v["P4"]["g4_delta_mib"] == {"a": 0.4345703125, "b": 0.4345703125} and v["P4"]["bar_mib"] == 16.0
    assert v["P4"]["g1_delta_mib"] == {"a": 0.0, "b": 0.0}
    assert (v["P6"]["1off-1on"], v["P6"]["4off-4on"], v["P6"]["1off-4off"]) == (192, 47, 289)
    assert [v["P6"]["census"][a]["flagged_syncs"] for a in ("1off", "1on", "4off", "4on")] == [409, 217, 120, 73]
    assert v["reporting"] == {"N1_step0_g4_equals_g1": False, "same_g_losses_equal_every_step": True}
    assert round(v["speed"]["reporting"]["product_S_R1_x_S_X4"], 4) == 1.7672
    for number in ("0.4346", "455,680", "7,962,888,192", "8,551,946,752", "8,552,402,432", "1.7672", "0.00942",
                   "0.98246", "2.777", "2.802", "136 of 136", "1.086", "3.80"):
        assert number in _flat(text), number


def test_the_probe_is_one_set_of_bytes_per_g():
    arms = json.loads((BOX / "probe.json").read_text())["arms"]
    for g, built in (("P4", (96, 48)), ("P1", (384, 192))):
        tags = [f"{g}_{m}" for m in ("off_1", "on_1", "off_2", "on_2")]
        assert len({arms[t]["adapter_sha_end"] for t in tags}) == 1, g
        assert len({arms[t]["adapter_sha_at_start"] for t in arms}) == 1
        for s in range(3):
            assert len({(tuple(arms[t]["steps"][s]["losses_hex"]), arms[t]["steps"][s]["grad_sha"]) for t in tags}) == 1
            for t in tags:
                st = arms[t]["steps"][s]
                assert st["guarded"] is False and st["rpr"]["mismatches"] == 0, (t, s)
                on = "_on_" in t
                assert st["rpr"]["built"] == built[on] and st["rpr"]["reused"] == (built[1] if on else 0), (t, s)
    assert arms["P4_off_1"]["adapter_sha_end"] != arms["P1_off_1"]["adapter_sha_end"]


def test_every_licence_quote_is_the_registrations_text():
    section = _results().split("## What it licenses", 1)[1].split("\n## ", 1)[0]
    source = _registration_text()
    quotes = re.findall(r'"([^"]+)"', _flat(section))
    assert len(quotes) >= 10
    for q in quotes:
        assert q in source, q
    # the rows this reading uses, whole, from the registration's verdict table
    table = (RPX / "RPX-PREREG.md").read_text()
    for verdict, licensed, not_licensed in (
            ("P1 HELD", ("RPR leaves `moe_group=4`'s losses and adapter gradients unchanged byte for byte under the "
                         "deterministic mode, on this card and stack"),
             "identity without the deterministic mode; other `g`, models or cards"),
            ("P2 FALSIFIED", ("RPR's saving shrinks far less than the reads it removes (rho and I as measured); RPR's "
                              "per-read model is wrong on this box in that respect"), "a mechanism; any default"),
            ("P3 (any form)", "the stack's measured form, beside P2", "a form on another recipe or card"),
            ("P5 HELD", "no `g = 4` recompute in these presentations routed differently from its forward",
             "that none ever does")):
        assert f"| {verdict} | {licensed} | {not_licensed} |" in table, verdict
        assert licensed in quotes and not_licensed in quotes, verdict
    assert "| P4 HELD / FALSIFIED | the plan memory at `g = 4`, stated as measured, under / over the 16 MiB bound | |" \
        in table
    assert "the plan memory at `g = 4`, stated as measured, under / over the 16 MiB bound" in quotes
    # the consequence: one claim row; docstrings wait for both lanes' own verdicts
    assert ("a RESULTS file and one claim row for the stack on this configuration (S_both with S_R1, S_X4, rho and I "
            "beside it), citing RPR's and XMB's own rows if they exist then") in quotes
    assert ("No default changes; turning both on together is documented in `layer_major_step`'s and the flag's "
            "docstrings only after both lanes' own verdicts allow each lever.") in quotes


def test_the_rpr_quote_is_rprs_registration_text():
    section = _results().split("## Beside RPR's own reading", 1)[1].split("\n## ", 1)[0]
    quotes = re.findall(r'"([^"]+)"', _flat(section))
    assert quotes == ["nothing about speed; a spare id may be used"]
    assert "| P2 UNTESTED / VOID | nothing about speed; a spare id may be used | |" in \
        (REPO / "bench" / "rpr" / "RPR-PREREG.md").read_text()


def test_the_kit_is_registration_branchs_bytes():
    # The kit test reads its guards with manifest_guard.holds since #2326; it is hashed with those two lines put back.
    for path, digest in KIT_SHA256.items():
        assert sha_as_registered(REPO / path) == digest, path


def test_the_staged_copies_are_this_trees_files():
    store_only = _sums("STORE-ONLY.sha256")
    for name in ("rpx_box.py", "rpx_reduce.py", "rpx_run.sh"):
        assert _sha(RPX / name) == store_only[name], name
    for name, path in STAGED_CODE.items():
        assert (AT_LAUNCH.get(name) or _sha(REPO / path)) == store_only[name], name


def test_the_registration_is_the_bytes_the_box_read_and_mains_package():
    reg = json.loads((BOX / "registration.json").read_text())
    assert reg["path"] == "bench/rpx/RPX-PREREG.md" and reg["state"] == "pushed"
    assert reg["commit"] == LAUNCH and reg["ref"] == "refs/heads/registration/rpx"
    assert reg["package_tree"] == PACKAGE_TREE
    assert _sha(RPX / "RPX-PREREG.md") == reg["blob_sha256"]


def test_every_record_names_the_launch_commit_and_the_registered_stack():
    for name in RECORDS:
        ver = json.loads((BOX / name).read_text())["versions"]
        assert ver["e4b_commit"] == ver["e4b_sha_env"] == LAUNCH, name
        assert (ver["torch"], ver["transformers"], ver["bitsandbytes"], ver["gnf4_commit"]) == (
            "2.8.0+cu128", "5.18.0", "0.50.2", "30adb1bfa76f95f9ce4a4c29734b8f36de907eca"), name
        assert (ver["gpu"], ver["cc"], ver["cublas_workspace_config"]) == ("NVIDIA GeForce RTX 5090", [12, 0],
                                                                         ":4096:8"), name
        assert ver["model_revision"] == "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", name


def test_no_claim_row_status_clause_or_readme_sentence():
    claims = json.loads((REPO / "docs" / "claims.json").read_text())["claims"]
    assert not [c["id"] for c in claims if ".rpx." in c["id"] or "bench/rpx/" in json.dumps(c)]
    assert XMB_ROW in {c["id"] for c in claims}
    for doc in ("docs/STATUS.md", "README.md"):
        text = (REPO / doc).read_text()
        assert "bench/rpx/" not in text and ".rpx." not in text, doc
    section = _flat(_results().split("## What it licenses", 1)[1].split("\n## ", 1)[0])
    assert "The claim row is withheld, not refused." in section and XMB_ROW in section
    assert "class `measured-result`" in section
    contract = json.loads((REPO / "docs" / "change-impact.json").read_text())["classes"]["measured-result"]
    assert contract["must_change"] == ["docs/STATUS.md"]


def test_builtins_sum_is_untouched():
    assert sum is builtins.sum
