# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane XNF's committed reading (bench/xnf/RESULTS-xnf.md): the box's verdict re-derives from its committed receipts with
the committed reducer, as the runner invokes it; the licence rows and every quotation in RESULTS are the registration's
text; and the kit, and the box's staged copies of it and of the code it imports, are this tree's files at
registration/xnf's 9f125fb5.

Byte for byte on Linux, the box's platform and CI's, on any Python: means and standard deviations go through
``statistics.fmean`` and ``statistics.stdev`` (correctly rounded everywhere), and a test swaps in a left-to-right
``sum()`` for the few plain ones and requires the same output. What can move is the platform's maths library: the t and
chi-square quantiles run through ``math.lgamma``, ``math.exp``, ``math.log`` and ``math.log1p``, so off Linux every value
must be the box's except the interval ends, which must agree within 1e-12. On macOS the two ends of the REPORTING Welch
interval (``reporting.fp32_g1_vs_bf16_g1.ci95``, fractional degrees of freedom) move in their last digits; no verdict,
answer, interaction or attribution reads an interval end.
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

from manifest_guard import sha_as_registered

REPO = Path(__file__).resolve().parents[1]
XNF = REPO / "bench" / "xnf"
RUN = "xnf-5090-1"
BOX = XNF / "receipts" / RUN
LAUNCH = "9f125fb5088b2e4eaa2fcd22a39bf6570b0ffc88"
PACKAGE_TREE = "5a782e95eb54ed30fdaaf6e0cc631fbc27aefe31"  # the launch commit's, main's since #2261
VERDICT_SHA256 = "b70e89ab00b9f3d08e7bde566d6c3218c9e61de69fdeefad8bf0a1525d9e7c52"
# files in SHA256SUMS, store-only, committed besides README.md, SHA256SUMS and STORE-ONLY.sha256
COUNTS = (101, 25, 76)
# registration/xnf at 9f125fb5: the registration (alone at 564dc34f) and the kit
KIT_SHA256 = {
    "bench/xnf/XNF-PREREG.md": "c860d23c57b2f240026fcf188ee461d421de8a54550594190912ba4156d4975d",
    "bench/xnf/xnf_box.py": "5e0f89ae56f384504db50f4f3426fd31164b16d5ed65435a508e0048b1acfcfd",
    "bench/xnf/xnf_manifest_template.json": "228c5abcd550ea13ad362e3d6493ab563a163b2f2a719a5978dd8feef0b7e768",
    "bench/xnf/xnf_power.py": "ff406ca0b8e55deef0d1eaab9801c492a77bdd883534df1ba45a44a99f83fcd3",
    "bench/xnf/xnf_reduce.py": "219302d3e5dbc5be63494533054c0181e0c76d881c38e97705977fbdd6ea4e4d",
    "bench/xnf/xnf_run.sh": "877d38127567984d2fafd95b0c9d87fa94df81fc0d8b09bda2d044892424b7a4",
    "tests/test_xnf_kit.py": "cbf4d09aee76513fd896704677153397467449cdcbf1c9e40ad4174076be426a",
    # "changelog.d/xnf-registered-2269.md" was folded into CHANGELOG.md by release 0.59.0 (no longer a file).
}
# staged copies of committed code, by the tree path whose bytes they hold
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
    "xnf_run.sh": "bench/xnf/xnf_run.sh",
}
# bench/tc1's reducer and box script are shared, and TC1 amendment 84 changed both after this lane had been read. Its boxes' copies are held to
# the bytes they were launched with (4d58d3ee's, bench/common/README.md rule 6), never to the tree's later ones.
AT_LAUNCH = {"tc1_reduce.py": "81d4f25c117016a8f205f52718bc34fd249559b95c7724bd6ebc216d517259ea",
             "tc1_run.sh": "7f00c93dbc74953fa7ae105945705947efaa77ba782943d9f4f3c486f4de86ba"}
F_TAGS = [f"F{g}-{r:02d}" for r in range(1, 13) for g in ((1, 2, 4) if r % 2 else (4, 2, 1))]
B_TAGS = [f"B{g}-{r:02d}" for r in range(1, 13) for g in ((1, 4) if r % 2 else (4, 1))]
# the rows of the registration's licence table this reading meets, verbatim
LICENCE_ROWS = (
    "| `g = 4` VANISHES, attribution NOT_SHOWN or UNTESTED | Under the fp32 router no `g = 4` shift is found there, and the "
    "gap is inside 0.02. | That the router removed it (the control did not show the bf16 shift on this host, or the "
    "interaction did not reach its bound). |",
    "| `g = 2` VANISHES or STAYS | The same as `g = 4`'s first clause, at `g = 2`, without a same-host control. | Anything "
    "the `g = 4` rows do not license. |",
)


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
    spec = importlib.util.spec_from_file_location("xnf_reduce_results", XNF / "xnf_reduce.py")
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
    """The runner's invocation (bench/xnf/xnf_run.sh): ``xnf_reduce.py --dir <the box's directory> --out verdict.json``."""
    mod = _reducer()
    if monkeypatch is not None:
        monkeypatch.setattr(mod, "sum", _left_to_right, raising=False)
    out = tmp_path / "verdict.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert mod.main(["--dir", str(BOX), "--out", str(out)]) == 0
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


def _libm(path):
    """The reported floats the platform's maths library may move: interval ends built on the t and chi-square quantiles."""
    return any(k in ("ci90", "ci95") for k in path if isinstance(k, str))


def _verdict():
    return json.loads((BOX / "verdict.json").read_text())


def _ws(text):
    return " ".join(text.split())


def _results():
    return (XNF / "RESULTS-xnf.md").read_text()


def test_the_runner_invokes_the_reducer_as_the_re_derivation_does():
    run = (XNF / "xnf_run.sh").read_text()
    assert 'python xnf_reduce.py --dir "$W" --out "$W/verdict.json"' in run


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
    assert {f"arm_{t}.json" for t in F_TAGS + B_TAGS} <= committed
    assert {"warmup_fp32.json", "warmup_bf16.json", "router_fp32.json", "router_bf16.json", "registration.json"} <= committed
    for kept in ("versions.txt", "logs/fetch.log", "data.json", "ds_manifest.json", *STAGED_CODE):
        assert kept in store_only, kept
    assert sum(p.startswith("__pycache__/") for p in store_only) == 5
    for path in committed:  # no carriage return in a committed file
        assert b"\r" not in (BOX / path).read_bytes(), path


def test_the_verdict_re_derives_and_only_the_interval_ends_may_move_off_linux(tmp_path):
    got, stdout = _rederive(tmp_path)
    lines = [ln for ln in (BOX / "summary.txt").read_text().splitlines() if ln.startswith("XNF_VERDICT ")]
    assert len(lines) == 1
    if sys.platform.startswith("linux"):
        assert stdout.splitlines() == lines
        assert hashlib.sha256(got).hexdigest() == VERDICT_SHA256, "Linux, the box's platform: byte for byte"
        return
    box, ours = dict(_flat(_verdict())), dict(_flat(json.loads(got)))
    assert box.keys() == ours.keys()
    for k in box:
        if box[k] != ours[k]:
            assert _libm(k), k
            assert math.isclose(box[k], ours[k], rel_tol=1e-12), (k, box[k], ours[k])
    summary = json.loads(lines[0].split(" ", 1)[1])
    assert json.loads(stdout.strip().split(" ", 1)[1]) == summary


def test_pythons_float_sum_cannot_move_the_bytes(tmp_path, monkeypatch):
    (tmp_path / "plain").mkdir()
    (tmp_path / "naive").mkdir()
    plain, _ = _rederive(tmp_path / "plain")
    naive, _ = _rederive(tmp_path / "naive", monkeypatch)
    assert naive == plain


def test_the_reading_is_the_one_results_states():
    v = _verdict()
    assert (v["verdict"], v["reasons"], v["answer"], v["attribution_4"]) == (
        "READ", [], {"2": "VANISHES", "4": "VANISHES"}, "NOT_SHOWN")
    p2, p4, c, i = v["per_g"]["2"], v["per_g"]["4"], v["control"], v["interaction"]
    for p in (p2, p4):
        assert (p["reading"], p["EQUIV"], p["BEYOND"], p["SHIFT"], p["df"]) == ("NOISE", True, False, False, 22)
        assert p["gross"]["G1"]["held"] and p["gross"]["G2"]["held"]
    assert (round(p2["gap"], 6), round(p2["se"], 6)) == (-0.001356, 0.00459)
    assert (round(p4["gap"], 6), round(p4["se"], 6)) == (-0.003459, 0.004487)
    assert [round(x, 4) for x in p2["ci90"] + p2["ci95"]] == [-0.0092, 0.0065, -0.0109, 0.0082]
    assert [round(x, 4) for x in p4["ci90"] + p4["ci95"]] == [-0.0112, 0.0042, -0.0128, 0.0058]
    assert (c["status"], c["rounds"], c["reading"], c["SHIFT"], c["EQUIV"], c["stopped_by_deadline"]) == (
        "READ", 12, "NOISE", False, True, False)
    assert (round(c["gap"], 6), round(c["se"], 6), c["df"]) == (0.00738, 0.004259, 22)
    assert [round(x, 4) for x in c["ci90"] + c["ci95"]] == [0.0001, 0.0147, -0.0015, 0.0162]
    assert c["gross"]["G1"]["max_rel_diff"] == 0.009420458309198486 and c["gross"]["G2"]["held"]
    assert (i["reading"], i["df"], round(i["I"], 6), round(i["se"], 6)) == ("REDUCED", 44, 0.010839, 0.006187)
    assert [round(x, 4) for x in i["ci90"]] == [0.0004, 0.0212] and round(i["t1"], 4) == 1.6802
    q = v["g4_vs_g2"]
    assert (q["reading"], round(q["diff"], 4), [round(x, 4) for x in q["ci95"]]) == (
        "NOT_DISTINGUISHED", 0.0021, [-0.0088, 0.013])
    hf, hb = v["heldout_fp32"], c["heldout_bf16"]
    assert [(round(hf[g]["mean"], 5), round(hf[g]["sd"], 5)) for g in "124"] == [
        (1.07793, 0.00906), (1.07657, 0.01307), (1.07447, 0.01263)]
    assert [(round(hb[g]["mean"], 5), round(hb[g]["sd"], 5)) for g in "14"] == [(1.06598, 0.00823), (1.07336, 0.01225)]
    s, sb = v["sigma_fp32"], c["sigma_bf16"]
    assert (round(s["sd"], 5), s["df"], [round(x, 5) for x in s["ci95"]]) == (0.01172, 33, [0.00946, 0.01543])
    assert (round(sb["sd"], 5), sb["df"], [round(x, 5) for x in sb["ci95"]]) == (0.01043, 22, [0.00807, 0.01477])
    r = v["reporting"]
    assert r["drift_fp32"] is False and r["drift_bf16"] is False
    assert max(abs(x) for x in list(r["round_trend_fp32"].values()) + list(r["round_trend_bf16"].values())) < 0.6
    assert r["step0_same_bytes_fp32"] == {"1": True, "2": True, "4": True} and r["step0_same_bytes_bf16"] == {
        "1": True, "4": True}
    assert r["fp32_g1_repeats_xfr_step0"] is True and r["bf16_g1_repeats_xn3_step0"] is True
    w = r["fp32_g1_vs_bf16_g1"]
    assert w["shift"] is True and round(w["diff"], 4) == 0.0119 and [round(x, 4) for x in w["ci95"]] == [0.0046, 0.0193]
    assert (round(r["speed_fp32"]["S"]["4"], 4), round(r["speed_fp32"]["S"]["2"], 4)) == (1.3676, 1.206)
    assert round(r["speed_bf16"]["S"]["4"], 4) == 1.3792
    text = _results()
    for number in ("-0.0035", "0.0045", "-0.0112 to 0.0042", "-0.0128 to 0.0058", "-0.0014", "0.0046",
                   "-0.0092 to 0.0065", "-0.0109 to 0.0082", "+0.0074", "0.0043", "0.0001 to 0.0147",
                   "-0.0015 to 0.0162", "0.0108", "0.0062", "0.0004 to 0.0212", "1.6802", "+0.0021",
                   "-0.0088 to 0.0130", "1.07793", "1.07657", "1.07447", "1.06598", "1.07336", "0.01172",
                   "0.00946 to 0.01543", "0.01043", "0.00807 to 0.01477", "1.443", "-0.524", "-0.259", "-0.112",
                   "0.084", "-0.392", "0.0119", "0.0046 to 0.0193", "1.3676", "1.2060", "1.3792", "2.817", "34351",
                   "NOISE", "VANISHES", "REDUCED", "NOT_SHOWN"):
        assert number in text, number
    for arm, h in [(f"F{g}", hf[g]) for g in "124"] + [(f"B{g}", hb[g]) for g in "14"]:
        row = f"| `{arm}` | " + " | ".join(f"{x:.4f}" for x in h["draws"])
        assert row in text, arm


def test_every_licence_quote_is_the_registrations_text():
    text, prereg = _results(), (XNF / "XNF-PREREG.md").read_text()
    source = _ws(prereg)
    # the licence rows this reading meets, verbatim in both files, and in the registration's licence table
    table = prereg.split("## What a result licenses", 1)[1].split("\n## ", 1)[0]
    licenses = text.split("## What it licenses", 1)[1].split("\n## ", 1)[0]
    for row in LICENCE_ROWS:
        assert row in table.splitlines(), row
        assert row in licenses.splitlines(), row
    # every quotation in RESULTS is the registration's text
    quotes = re.findall(r'"([^"]+)"', _ws(text))
    assert len(quotes) >= 15
    for q in quotes:
        assert q in source, q
    lic = re.findall(r'"([^"]+)"', _ws(licenses))
    for q in ("Under the fp32 router no `g = 4` shift is found there, and the gap is inside 0.02.",
              "That the router removed it (the control did not show the bf16 shift on this host, or the interaction did "
              "not reach its bound).",
              "The same as `g = 4`'s first clause, at `g = 2`, without a same-host control.",
              "Anything the `g = 4` rows do not license.",
              "RESULTS records it with the power caveat above; no follow-up is opened on it alone.",
              "NOT_SHOWN is therefore not evidence against the router.",
              "VANISHES does not mean zero.",
              "No claim is added to `docs/claims.json` by this document. No reading moves a default, a gate or a "
              "registered claim."):
        assert q in lic, q
    # the attribution rule and the registration's note on NOT_SHOWN, quoted in the reading's summary
    head = _ws(text.split("## The reading (", 1)[0])
    assert ('"iff the `g = 4` answer is VANISHES, the control\'s `SHIFT` holds and the interaction is REDUCED"' in head)
    assert '"NOT_SHOWN is therefore not evidence against the router."' in head
    # the headline is read beside the REPORTING comparison of the two routers' g = 1 means, quoted as REPORTING
    assert ('which the registration names "a different model numerically: REPORTING only": under the fp32 router, '
            "`g = 1`'s own held-out loss is 0.0119 above the bf16 router's `g = 1` (Welch's 95% interval 0.0046 to "
            "0.0193)") in head
    assert "The gaps close against a higher `g = 1`, not because the grouped arms are lower." in head
    # nothing claims the fp32 router should be used with moe_group
    assert "makes no claim that the fp32 router should be used with `moe_group`" in _ws(licenses)


def test_no_claim_row_and_no_status_clause_from_xnf():
    claims = json.loads((REPO / "docs" / "claims.json").read_text())["claims"]
    assert not [c for c in claims if ".xnf." in c["id"] or "XNF" in json.dumps(c)]
    assert "XNF" not in (REPO / "docs" / "STATUS.md").read_text()
    assert "No claim row and no STATUS clause." in _results()


def test_the_kit_is_registration_branchs_bytes():
    # The kit test reads its guards with manifest_guard.holds since #2326; it is hashed with those two lines put back.
    for path, digest in KIT_SHA256.items():
        assert sha_as_registered(REPO / path) == digest, path


def test_the_staged_copies_are_this_trees_files():
    store_only = _sums("STORE-ONLY.sha256")
    for name, path in STAGED_CODE.items():
        assert (AT_LAUNCH.get(name) or _sha(REPO / path)) == store_only[name], name
    # and the staged copies FRL's receipt records are the ones staged
    rec = json.loads((BOX / "router_fp32.json").read_text())["receipt"]["copies"]
    for name, digest in rec.items():
        assert store_only[name] == digest, name


def test_the_registration_is_the_bytes_the_box_read_and_mains_package():
    reg = json.loads((BOX / "registration.json").read_text())
    assert reg["path"] == "bench/xnf/XNF-PREREG.md" and reg["state"] == "pushed"
    assert reg["commit"] == LAUNCH and reg["ref"] == "refs/heads/registration/xnf"
    assert reg["package_tree"] == PACKAGE_TREE
    assert _sha(XNF / "XNF-PREREG.md") == reg["blob_sha256"]
    assert PACKAGE_TREE in (XNF / "XNF-PREREG.md").read_text()


def test_each_record_names_the_launch_commit_the_registered_stack_and_its_router():
    for name, router in ([("warmup_fp32.json", "fp32"), ("warmup_bf16.json", "bf16")]
                         + [(f"arm_{t}.json", "fp32") for t in F_TAGS] + [(f"arm_{t}.json", "bf16") for t in B_TAGS]):
        rec = json.loads((BOX / name).read_text())
        ver = rec["versions"]
        assert ver["e4b_commit"] == ver["e4b_sha_env"] == LAUNCH, name
        assert (ver["torch"], ver["transformers"], ver["bitsandbytes"], ver["gnf4_commit"], ver["model_revision"]) == (
            "2.8.0+cu128", "5.18.0", "0.50.2", "30adb1bfa76f95f9ce4a4c29734b8f36de907eca",
            "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"), name
        assert (ver["gpu"], ver["cc"]) == ("NVIDIA GeForce RTX 5090", [12, 0]), name
        assert rec["smoke"] is False and (rec["n_fast"], rec["n_offloaded"]) == (48, 48), name
        assert rec["router"] == router, name
        assert rec["recipe"]["k"] == 12 and rec["recipe"]["tags"] == F_TAGS and rec["recipe"]["control_tags"] == B_TAGS
    want = {1: 280, 2: 144, 4: 76}
    for t in F_TAGS:
        rec = json.loads((BOX / f"arm_{t}.json").read_text())
        assert rec["router_calls"] == [want[rec["moe_group"]]] * 48, t
    for t in B_TAGS:
        rec = json.loads((BOX / f"arm_{t}.json").read_text())
        assert rec["router_calls"] == [None] * 48, t
