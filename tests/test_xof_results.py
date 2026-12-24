# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane XOF's committed reading (bench/xof/RESULTS-xof.md): the box's verdict re-derives from its committed receipts with
the committed reducer, as the runner invokes it; the licence rows and every quotation in RESULTS are the registration's or
Amendment 1's text; and the kit, and the box's staged copies of it and of the code it imports, are this tree's files at
registration/xof's 121d5536.

The verdict re-derives byte for byte on Linux, the box's platform and CI's. Off Linux every value must be the box's except
interval ends built on the t quantile, which go through the platform's maths library and must agree within 1e-12.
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

REPO = Path(__file__).resolve().parents[1]
XOF = REPO / "bench" / "xof"
RUN = "xof-olmoe-5090-1"
BOX = XOF / "receipts" / RUN
LAUNCH = "121d5536cf6425affe2b8bc29da520a8a6e5b963"
PACKAGE_TREE = "7105ac5b0e6b8b018879e207627d736bd61899cd"  # the launch commit's, main's at db20b0ca
MODEL_REVISION = "7f1c97f440f06ce36705e4f2b843edb5925f4498"
VERDICT_SHA256 = "0f9eb27d83220d4f0cef76101f24ed2c31ff503c0db6806a2e3ff97a4d6eb8bf"
# files in SHA256SUMS, store-only, committed besides README.md, SHA256SUMS and STORE-ONLY.sha256
COUNTS = (125, 29, 96)
# registration/xof at 121d5536: the registration (alone at ae7448d5), Amendment 1 (alone at 97ea8081) and the kit
KIT_SHA256 = {
    "bench/xof/XOF-PREREG.md": "0b33a1b7d96d837c25d3ff9cab075d7ea162e99231bc5998502d7ea207901b59",
    "bench/xof/XOF-PREREG-AMENDMENT-1.md": "1f11e087964219f74967203d6b087943e79035be66bb29ad1e92ea49ce7973ed",
    "bench/xof/xof_box.py": "2e041d319517724a90b2c5c603f5802efebc360bea61786de634e44b87e05077",
    "bench/xof/xof_reduce.py": "33f083e494ad49f78e469f39dac7a1fcc82df468f970097d843647a71bf4306c",
    "bench/xof/xof_run.sh": "80f4dcd862e5b3f417c9129eec1632e938b9d82f320a2f84d93d078654a744bf",
    "bench/xof/xof_power.py": "a2511f0b48cabb674decc67ba721af5c27a012425161f4736a20912c454cc595",
    "bench/xof/xof_manifest_template.json": "7ce6d102a03c80019b293b104413d755f95a40231e6bea293acf48a247a6a8e1",
    "tests/test_xof_kit.py": "d0191da6b4f707180a12c585b7ac3684a041f16eae75a3603a755170cd9b0204",
    # "changelog.d/xof-registered-2292.md" was folded into CHANGELOG.md by release 0.60.0 (no longer a file).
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
    "xof_box.py": "bench/xof/xof_box.py",
    "xof_reduce.py": "bench/xof/xof_reduce.py",
    "xof_run.sh": "bench/xof/xof_run.sh",
}
# bench/tc1's reducer and box script are shared, and TC1 amendment 84 changed both after this lane had been read. Its boxes' copies are held to
# the bytes they were launched with (4d58d3ee's, bench/common/README.md rule 6), never to the tree's later ones.
AT_LAUNCH = {"tc1_reduce.py": "81d4f25c117016a8f205f52718bc34fd249559b95c7724bd6ebc216d517259ea",
             "tc1_run.sh": "7f00c93dbc74953fa7ae105945705947efaa77ba782943d9f4f3c486f4de86ba"}
F_TAGS = [f"F{g}-{r:02d}" for r in range(1, 21) for g in ((1, 2, 4) if r % 2 else (4, 2, 1))]
B_TAGS = [f"B1-{r:02d}" for r in range(1, 21)]
ROWS = ("| Q1 PASSES |", "| Q2 (any) |", "| Q3 NOISE |")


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
    spec = importlib.util.spec_from_file_location("xof_reduce_results", XOF / "xof_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rederive(tmp_path):
    """The runner's invocation (bench/xof/xof_run.sh): ``xof_reduce.py --dir <the box's directory> --out verdict.json``."""
    mod = _reducer()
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


def _verdict():
    return json.loads((BOX / "verdict.json").read_text())


def _ws(text):
    return " ".join(text.split())


def _results():
    return (XOF / "RESULTS-xof.md").read_text()


def test_the_runner_invokes_the_reducer_as_the_re_derivation_does():
    assert 'python xof_reduce.py --dir "$W" --out "$W/verdict.json"' in (XOF / "xof_run.sh").read_text()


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
    for path in committed:  # no carriage return in a committed file
        assert b"\r" not in (BOX / path).read_bytes(), path


def test_the_verdict_re_derives(tmp_path):
    got, stdout = _rederive(tmp_path)
    lines = [ln for ln in (BOX / "summary.txt").read_text().splitlines() if ln.startswith("XOF_VERDICT ")]
    assert len(lines) == 1
    if sys.platform.startswith("linux"):
        assert stdout.splitlines() == lines
        assert hashlib.sha256(got).hexdigest() == VERDICT_SHA256, "Linux, the box's platform: byte for byte"
        return
    box, ours = dict(_flat(_verdict())), dict(_flat(json.loads(got)))
    assert box.keys() == ours.keys()
    for k in box:
        if box[k] != ours[k]:
            assert any(p in ("ci90", "ci95") for p in k if isinstance(p, str)), k
            assert math.isclose(box[k], ours[k], rel_tol=1e-12), (k, box[k], ours[k])


def test_the_reading_is_the_one_results_states():
    v = _verdict()
    assert (v["verdict"], v["reasons"], v["answer"]) == ("READ", [], {"2": "PASSES", "4": "PASSES"})
    for g, gap, se in (("2", 0.000229, 0.00169), ("4", 0.000147, 0.001739)):
        p = v["per_g"][g]
        assert (p["reading"], p["EQUIV"], p["BEYOND"], p["SHIFT"], p["df"]) == ("NOISE", True, False, False, 38)
        assert (round(p["gap"], 6), round(p["se"], 6)) == (gap, se)
        assert p["gross"]["G1"] == {"held": True, "max_rel_diff": 0.0}
        assert p["gross"]["G2"]["held"] and p["gross"]["G2"]["min_cosine"] > 0.99996
    assert [round(x, 4) for x in v["per_g"]["4"]["ci90"] + v["per_g"]["4"]["ci95"]] == [-0.0028, 0.0031, -0.0034, 0.0037]
    assert [round(x, 4) for x in v["per_g"]["2"]["ci90"] + v["per_g"]["2"]["ci95"]] == [-0.0026, 0.0031, -0.0032, 0.0036]
    q = v["q3"]
    assert (q["reading"], q["sign"], q["SHIFT"], q["EQUIV"], q["df"]) == ("NOISE", "cost", False, True, 38)
    assert (round(q["gap"], 6), round(q["se"], 6)) == (0.002066, 0.001752)
    assert [round(x, 4) for x in q["ci90"] + q["ci95"]] == [-0.0009, 0.005, -0.0015, 0.0056]
    assert (v["bf16"]["status"], v["bf16"]["draws"], v["bf16"]["stopped_by_deadline"]) == ("READ", 20, False)
    hf, hb = v["heldout_fp32"], v["bf16"]["heldout_bf16"]["1"]
    assert [(round(hf[g]["mean"], 5), round(hf[g]["sd"], 5)) for g in "124"] == [
        (1.02205, 0.00531), (1.02228, 0.00537), (1.0222, 0.00568)]
    assert (round(hb["mean"], 5), round(hb["sd"], 5)) == (1.01999, 0.00576)
    s = v["sigma_fp32"]
    assert (round(s["sd"], 5), s["df"], [round(x, 5) for x in s["ci95"]]) == (0.00546, 57, [0.00461, 0.00668])
    r = v["reporting"]
    assert r["drift_fp32"] is False and r["drift_bf16"] is False
    assert r["step0_same_bytes_fp32"] == {"1": True, "2": True, "4": True} and r["b1_step0_same_bytes"] is True
    assert r["b1_repeats_xmf_step0"] is True and r["fp32_guards_zero_as_xff"] is True
    assert r["guards_bf16"]["4"]["max_rel_diff"] == 0.02095688974049355
    assert {g: round(x, 4) for g, x in r["speed_fp32"]["S"].items()} == {"2": 1.1819, "4": 1.3199}
    assert round(r["router_time_g1"]["bf16_over_fp32"], 4) == 0.9879
    text = _results()
    for number in ("+0.00015", "+0.00023", "+0.0021", "0.0017", "0.0018", "-0.0028 to 0.0031", "-0.0034 to 0.0037",
                   "-0.0026 to 0.0031", "-0.0032 to 0.0036", "-0.0009 to 0.0050", "-0.0015 to 0.0056", "1.02205",
                   "1.02228", "1.02220", "1.01999", "0.00546", "0.00461 to 0.00668", "1.3199", "1.1819", "0.9879",
                   "0.02096", "0.781", "0.0119", "NOISE", "PASSES"):
        assert number in text, number
    for arm, h in [(f"F{g}", hf[g]) for g in "124"] + [("B1", hb)]:
        row = f"| `{arm}` | " + " | ".join(f"{x:.4f}" for x in h["draws"])
        assert row in text, arm


def test_every_licence_quote_is_the_registrations_text():
    text = _results()
    prereg = (XOF / "XOF-PREREG.md").read_text()
    source = _ws(prereg + "\n" + (XOF / "XOF-PREREG-AMENDMENT-1.md").read_text())
    table = prereg.split("## What a result licenses", 1)[1].split("\n## ", 1)[0]
    licenses = text.split("## What it licenses", 1)[1].split("\n## ", 1)[0]
    for start in ROWS:
        row = next(ln for ln in table.splitlines() if ln.startswith(start))
        assert row in licenses.splitlines(), start
    quotes = re.findall(r'"([^"]+)"', _ws(text))
    assert len(quotes) >= 6
    for q in quotes:
        assert q.replace("`", "") in source.replace("`", ""), q
    assert '"a process or order effect is not separated from the router\'s."' in _ws(licenses)


def _folded_entry(title: str) -> str:
    """A changelog entry release 0.60.0 folded into CHANGELOG.md: from its ``### `` title to the next heading."""
    text = (REPO / "CHANGELOG.md").read_text()
    start = text.index(title)
    return text[start:min(i for i in (text.find("\n### ", start), text.find("\n## ", start), len(text)) if i != -1)]


def test_no_infrastructure_detail_in_the_public_text():
    """Which provider or machine ran the box is the private record's, not this tree's. The changelog entry is read where
    release 0.60.0 folded the lane's results fragment, in CHANGELOG.md."""
    bodies = {p.name: p.read_text() for p in (XOF / "RESULTS-xof.md", BOX / "README.md")}
    bodies["CHANGELOG.md"] = _folded_entry("### XOF results (#2292):")
    assert "Question 3 reads NOISE" in bodies["CHANGELOG.md"]
    for name, body in bodies.items():
        body = body.lower()
        for word in ("vast", "runpod", "arrakis", "machine 5", "instance"):
            assert word not in body, (name, word)


def test_results_says_the_run_is_void_and_names_both_trees():
    """The registration voids the run (#2340). The note's quote is checked with every other quote, above."""
    text = _results()
    assert text.startswith("# XOF, void for citation: ")
    note = _ws(text.split("**The box's reading is void for citation", 1)[1].split("**The question.**", 1)[0])
    tree = json.loads((BOX / "registration.json").read_text())["package_tree"][:8]
    assert tree == "7105ac5b" and f"`{tree}`" in note and "`201cba75`" in note
    assert "XOF" not in (REPO / "README.md").read_text()


def test_no_claim_row_and_no_status_clause_from_xof():
    claims = json.loads((REPO / "docs" / "claims.json").read_text())["claims"]
    assert not [c for c in claims if ".xof." in c["id"]]
    assert "XOF" not in (REPO / "docs" / "STATUS.md").read_text()
    assert "No claim row and no STATUS clause." in _results()


def test_the_kit_is_registration_branchs_bytes():
    for path, digest in KIT_SHA256.items():
        assert _sha(REPO / path) == digest, path


def test_the_staged_copies_are_this_trees_files():
    store_only = _sums("STORE-ONLY.sha256")
    for name, path in STAGED_CODE.items():
        assert (AT_LAUNCH.get(name) or _sha(REPO / path)) == store_only[name], name
    rec = json.loads((BOX / "router_fp32.json").read_text())["receipt"]["copies"]
    for name, digest in rec.items():
        assert store_only[name] == digest, name


def test_the_registration_is_the_bytes_the_box_read_and_mains_package():
    reg = json.loads((BOX / "registration.json").read_text())
    assert reg["path"] == "bench/xof/XOF-PREREG.md" and reg["state"] == "pushed"
    assert reg["commit"] == LAUNCH and reg["ref"] == "refs/heads/registration/xof"
    assert reg["package_tree"] == PACKAGE_TREE
    assert _sha(XOF / "XOF-PREREG.md") == reg["blob_sha256"]


def test_each_record_names_the_launch_commit_the_registered_stack_and_its_router():
    for name, router in ([("warmup_fp32.json", "fp32"), ("warmup_bf16.json", "bf16")]
                         + [(f"arm_{t}.json", "fp32") for t in F_TAGS] + [(f"arm_{t}.json", "bf16") for t in B_TAGS]):
        rec = json.loads((BOX / name).read_text())
        ver = rec["versions"]
        assert ver["e4b_commit"] == ver["e4b_sha_env"] == LAUNCH, name
        assert (ver["torch"], ver["transformers"], ver["gnf4_commit"], ver["model_revision"]) == (
            "2.8.0+cu128", "5.18.0", "30adb1bfa76f95f9ce4a4c29734b8f36de907eca", MODEL_REVISION), name
        assert (ver["gpu"], ver["cc"]) == ("NVIDIA GeForce RTX 5090", [12, 0]), name
        assert rec["smoke"] is False and (rec["n_fast"], rec["n_offloaded"]) == (16, 16), name
        assert rec["router"] == router and rec["model_class"] == "OlmoeForCausalLM", name
    want = {1: 280, 2: 144, 4: 76}
    for t in F_TAGS:
        rec = json.loads((BOX / f"arm_{t}.json").read_text())
        assert rec["router_calls"] == [want[rec["moe_group"]]] * 16, t
    for t in B_TAGS:
        rec = json.loads((BOX / f"arm_{t}.json").read_text())
        assert rec["router_calls"] == [None] * 16, t
