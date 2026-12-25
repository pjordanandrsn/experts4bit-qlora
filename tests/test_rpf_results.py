# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RPF's committed reading (bench/rpf/RESULTS-rpf.md): each of the three boxes' verdicts re-derives from its
committed receipts with the committed reducer, byte for byte; the receipt directories account for every file; the
licence quotes are the registration's text; the kit, and the boxes' staged copies of it, are registration/rpf's bytes at
d46bf20c; its literal pins are read at that frozen commit (Amendment 1, rule 6); and nothing reaches the claim register,
STATUS or the README (RESULTS-rpf.md says at its top that the runs are void for citation, #2340).

The reducer's only ``sum()`` calls are P7's two, each over two held-out losses. Python 3.12's compensated ``sum()`` rounds
two terms as 3.11's left-to-right one does, so the bytes are required both ways on any Python.
"""
import ast
import builtins
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RPF = REPO / "bench" / "rpf"
RECEIPTS = RPF / "receipts"
LAUNCH = "d46bf20c9ce402f7a6caefb00ca66e244ff840ab"
PACKAGE_TREE = "47e45d012629bdf001bd272866391ec408603b16"
GNF4 = "30adb1bfa76f95f9ce4a4c29734b8f36de907eca"
# run: (family, verdict.json sha256)
RUNS = {
    "rpf-olmoe-5090-1": ("olmoe", "0c1afdaf18f1418a665e1241be330277c001a09e8dfb391255f948cec5867077"),
    "rpf-olmoe-5090-2": ("olmoe", "a8c6701b33c79b6f4e2687ef5bda8c6f18977601495383b8a562838e0b26c7a9"),
    "rpf-mixtral-5090-r1": ("mixtral", "3db548857b5d94f32fd3080629da89c36ed637dae270f6b4981d588acbd21007"),
}
COUNTS = (33, 14, 19)  # files in SHA256SUMS, store-only, committed besides README.md, SHA256SUMS and STORE-ONLY.sha256
KIT_STAGED = ("rpf_box.py", "rpf_reduce.py", "rpf_run.sh", "rpf_tiny.py", "staged.sha256")
# registration/rpf at d46bf20c, the launch commit of every box: the registration (af39f314), Amendment 1 (c510db9f),
# Amendment 2 (ecc9f8a4) and the kit
KIT_SHA256 = {
    "bench/rpf/RPF-PREREG.md": "025f255922ccf2458ca1cd38f121337bbb4ccee020419a697ef58dc6c13dd156",
    "bench/rpf/RPF-PREREG-AMENDMENT-1.md": "2d8d041d4257d608185eaa1eab01d9ba341e95bd5e6764d852694e36861b642a",
    "bench/rpf/RPF-PREREG-AMENDMENT-2.md": "a59d813b7240fe8322e7a63c79ce9005c31ffe8bce3baa48e717fa608c2815f8",
    "bench/rpf/rpf_box.py": "060dfa7a817b3cce51a9e0ad0e4246bec37f1ee34758338807f5506b8c046f71",
    "bench/rpf/rpf_drive.sh": "7111a3803e861ffbc521adc27a020c0532f4822d794a3048b1f8ae2db778f5af",
    "bench/rpf/rpf_manifest_template_mixtral.json": "ae841baa824e32a3f1ffbb4b445c73c43d830f79964432e6e6a49339478d17e5",
    "bench/rpf/rpf_manifest_template_olmoe.json": "31ab9fd2e27583a9ade8579e83262c50e70788b1793366fa15c2657a642feeea",
    "bench/rpf/rpf_reduce.py": "7dc0576c95fcdfd298ed2246a99447a19d238ad65934c1214b8ebaf3a08a661c",
    "bench/rpf/rpf_run.sh": "1b2770968b01bb00b58cc24266b6bb2e3b92a64c798b514cc274b022c06cff23",
    "bench/rpf/rpf_tiny.py": "940de6b1f12940f6ee79d5b748ff278f68cb04eb621c10fbee59430342ea3487",
    "bench/rpf/staged.sha256": "bb7d054d32d22a633238a595a618c2c408a32bf42d58c8ddd02e9d9ec393fbe8",
    "tests/test_rpf_families.py": "438dfd04ce4caa16e7c7aca8b40dd6b22bdd09b90b987aa91ae364c5c4294c3b",
    "tests/test_rpf_kit.py": "3d8846899cbf51e8bf20fd22338c3ecc5a391fb8c047c496ab282c6af7380f2a",
    # "changelog.d/rpf-registered-2258.md" was folded into CHANGELOG.md by release 0.59.0 (no longer a file).
}

#: RPF is CLOSED (this file and RESULTS-rpf.md): its kit is frozen at d46bf20c, the head of registration/rpf, the launch
#: commit of all three boxes and the last commit at which CI asserted the kit's literal pins equal. The branch is
#: protected and kept, and CI checks out full history with every branch (fetch-depth: 0). A closed lane asserts its own
#: literal pins against that commit, never the live tree (bench/common rule 6, RPF Amendment 1 rule 6).
RPF_FROZEN = LAUNCH


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sums(run, name):
    out = {}
    for line in (RECEIPTS / run / name).read_text().splitlines():
        if line and not line.startswith("#"):
            digest, path = line.split("  ", 1)
            out[path] = digest
    return out


def _verdict(run):
    return json.loads((RECEIPTS / run / "verdict.json").read_text())


def _reducer():
    spec = importlib.util.spec_from_file_location("rpf_reduce_results", RPF / "rpf_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _left_to_right(iterable, start=0):
    """Python 3.11's ``sum()`` over floats: one add at a time, no compensation."""
    acc = start
    for x in iterable:
        acc = acc + x
    return acc


def _flat(text):
    return " ".join(text.split())


def _results():
    return (RPF / "RESULTS-rpf.md").read_text()


def _registration_text():
    names = ("RPF-PREREG.md", "RPF-PREREG-AMENDMENT-1.md", "RPF-PREREG-AMENDMENT-2.md")
    return " ".join(_flat((RPF / n).read_text()) for n in names)


def _at_frozen(rel):
    r = subprocess.run(["git", "-C", str(REPO), "show", f"{RPF_FROZEN}:{rel}"], capture_output=True)
    if r.returncode != 0:
        # CI checks out full history (fetch-depth: 0), so a miss there is a failure, never a skip
        if os.environ.get("CI") == "true":
            pytest.fail(f"RPF's frozen commit {RPF_FROZEN[:12]} is not readable: {r.stderr.decode()[:200]}")
        pytest.skip("RPF's frozen commit is not in this checkout's history (a shallow clone)")
    return r.stdout


@pytest.mark.parametrize("run", sorted(RUNS))
def test_the_committed_files_are_the_stores_and_every_file_is_accounted_for(run):
    d = RECEIPTS / run
    sums, store_only = _sums(run, "SHA256SUMS"), _sums(run, "STORE-ONLY.sha256")
    committed = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()}
    committed -= {"README.md", "SHA256SUMS", "STORE-ONLY.sha256"}
    assert (len(sums), len(store_only), len(committed)) == COUNTS
    assert not committed & store_only.keys()
    assert committed | store_only.keys() == sums.keys()
    for path in committed:
        assert _sha(d / path) == sums[path], path
    for path, digest in store_only.items():
        assert sums[path] == digest, path
    assert sums["verdict.json"] == RUNS[run][1]
    for name in ("verdict.json", "summary.txt", "census.json", "registration.json", "logs/run.log"):
        assert name in committed, name
    for name in KIT_STAGED + ("INSTANCE_ID", "forensics.txt", "outer.log", "data.json", "logs/fetch.log"):
        assert name in store_only, name
    assert not [p for p in d.rglob("*") if p.is_symlink()]


def test_only_the_three_started_boxes_have_receipts():
    """The refused-at-create attempt and the NOT_RUN box wrote no box file: RESULTS-rpf.md reports them, nothing here."""
    assert sorted(p.name for p in RECEIPTS.iterdir()) == sorted(RUNS)
    text = _flat(_results())
    assert "`rpf-mixtral-5090-1` | created; NOT_RUN" in text and "refused at create | no rental" in text
    assert "12.5 MB/s, below its 20 MB/s floor" in text and "USD 0.077" in text


def test_the_reducer_sums_no_other_floats():
    source = (RPF / "rpf_reduce.py").read_text()
    calls = [ast.get_source_segment(source, n) for n in ast.walk(ast.parse(source))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sum"]
    assert sorted(calls) == ["sum(off)", "sum(on)"]


@pytest.mark.parametrize("naive", [True, False], ids=["left-to-right-sum", "this-pythons-sum"])
@pytest.mark.parametrize("run", sorted(RUNS))
def test_each_verdict_re_derives_byte_for_byte(tmp_path, run, naive):
    family, verdict_sha = RUNS[run]
    mod = _reducer()
    if naive:
        mod.sum = _left_to_right
    out = tmp_path / "verdict.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert mod.main(["--family", family, "--dir", str(RECEIPTS / run), "--out", str(out), "--e4b-sha", LAUNCH]) == 0
    assert hashlib.sha256(out.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == verdict_sha
    lines = [ln for ln in (RECEIPTS / run / "summary.txt").read_text().splitlines() if ln.startswith("RPF_VERDICT ")]
    assert stdout.getvalue().splitlines() == lines


def test_the_runner_calls_the_reducer_as_the_results_say():
    run = (RPF / "rpf_run.sh").read_text()
    assert "python $W/rpf_reduce.py --family $FAMILY --dir $W --out $W/verdict.json --e4b-sha $E4B_SHA $DF" in run
    assert ("python bench/rpf/rpf_reduce.py --family <olmoe|mixtral> --dir <the box's directory> --out verdict.json "
            f"--e4b-sha {LAUNCH}") in _flat(_results())


def test_the_readings_are_the_ones_results_states():
    want = {  # run: P2, S, delta_ms, self-pairs (off, on), d, medians (off_a, on_a, on_b, off_b), band, S vs band
        "rpf-olmoe-5090-1": ("UNTESTED", 1.1863, 152.38, (1.0573, 1.0058), 0.0573, (1.0258, 0.8226, 0.8178, 0.9702),
                             (1.0025, 1.0102), "above"),
        "rpf-olmoe-5090-2": ("LICENSED", 1.1713, 149.61, (0.9978, 1.0170), 0.0170, (1.0230, 0.8734, 0.8588, 1.0253),
                             (1.0024, 1.0100), "above"),
        "rpf-mixtral-5090-r1": ("LICENSED", 1.0038, 12.11, (1.0028, 1.0003), 0.0028, (3.1858, 3.1658, 3.1648, 3.1770),
                                (1.0016, 1.0065), "inside"),
    }
    text = _flat(_results())
    for run, (p2, s, delta, (so, sn), d, med, band, where) in want.items():
        v = _verdict(run)
        family = RUNS[run][0]
        assert v["verdict"] == "VALID" and "reasons" not in v and v["dry"] is False, run
        assert v["e4b_sha"] == LAUNCH and v["family"] == family and v["n_layers"] == {"olmoe": 16, "mixtral": 32}[family]
        assert v["P1"] == {"verdict": "HELD"} and v["P5"] == {"arms": [], "verdict": "HELD"}, run
        assert v["P4"]["verdict"] == "HELD" and max(v["P4"]["delta_mib"].values()) < 5.54, run
        p = v["P2"]
        assert p["verdict"] == p2 and p["S_vs_band"] == where, run
        assert p["bar_ms"] == {"olmoe": 2.5, "mixtral": 5.06}[family], run
        got = (round(p["S"], 4), round(p["delta_ms"], 2), (round(p["self_off"], 4), round(p["self_on"], 4)),
               round(p["drift"], 4), tuple(round(p["medians"][k], 4) for k in ("off_a", "on_a", "on_b", "off_b")),
               tuple(round(x, 4) for x in p["band_S"]))
        assert got == (s, delta, (so, sn), d, med, band), run
        # Amendment 2's rule, by hand: the band, then the bar and the box's own drift
        inside = all(0.97 <= x <= 1.03 for x in (p["self_off"], p["self_on"]))
        assert p["drift"] == max(abs(1 - p["self_off"]), abs(1 - p["self_on"]))
        licensed = inside and p["delta_ms"] >= p["bar_ms"] and p["S"] - 1 >= p["drift"]
        assert (p2 == "LICENSED") is licensed and (p2 == "UNTESTED") is (not inside), run
        for number in (f"{s:.4f}", f"{delta:.2f}", f"{so:.4f}", f"{sn:.4f}", f"{d:.4f}", *(f"{x:.4f}" for x in med),
                       f"[{band[0]:.4f}, {band[1]:.4f}]"):
            assert number in text, (run, number)
        assert (v["P6"]["flagged_off_minus_on"], v["P6"]["registered"]) == {"olmoe": (64, 63), "mixtral": (128, 127)}[family]
        assert all(r["after"]["cuda:0"]["waits"] == 0 and r["after"]["cuda:0"]["overflow"] == 0
                   for r in v["reporting"]["ring"].values()), run
    assert "**OLMoE: P2 LICENSED** (`rpf-olmoe-5090-2`)" in text and "**Mixtral: P2 LICENSED** (`rpf-mixtral-5090-r1`)" in text
    assert "numbers are reported beside the spare's below, not in their place" in text


def test_the_observation_gives_the_step_times_and_attributes_nothing():
    text = _flat(_results())
    section = _flat(_results().split("## An observation", 1)[1].split("\n## ", 1)[0])
    assert "on a step of about 1.0 s" in section and "on a step of about 3.2 s" in section
    assert "about 15 times the arithmetic's high end" in section and "inside its band" in section
    assert "It is not attributed, and it licenses nothing." in section
    olmoe, mixtral = _verdict("rpf-olmoe-5090-2")["P2"], _verdict("rpf-mixtral-5090-r1")["P2"]
    assert olmoe["delta_ms"] > olmoe["band_ms"][1] * 14 and mixtral["band_ms"][0] <= mixtral["delta_ms"] <= mixtral["band_ms"][1]
    assert round(sum(olmoe["medians"][k] for k in ("off_a", "off_b")) / 2, 1) == 1.0
    assert round(sum(mixtral["medians"][k] for k in ("off_a", "off_b")) / 2, 1) == 3.2
    assert "Three RPF boxes on three hosts, two families and two step lengths are not a measurement" in text


def test_the_probe_is_one_set_of_bytes_per_box_and_per_family():
    ends = {}
    for run, (family, _) in RUNS.items():
        n = {"olmoe": 16, "mixtral": 32}[family]
        arms = {t: json.loads((RECEIPTS / run / f"probe_{t}.json").read_text())
                for t in ("PL_off_1", "PL_on_1", "PL_off_2", "PL_on_2")}
        assert len({a["adapter_sha_end"] for a in arms.values()}) == 1, run
        ends.setdefault(family, set()).add(arms["PL_off_1"]["adapter_sha_end"])
        for s in range(3):
            assert len({(tuple(a["steps"][s]["losses_hex"]), a["steps"][s]["grad_sha"]) for a in arms.values()}) == 1
            for t, a in arms.items():
                rpr = a["steps"][s]["rpr"]
                on = "_on_" in t
                assert rpr["built"] == (4 * n if on else 8 * n) and rpr["reused"] == (4 * n if on else 0), (run, t, s)
                assert rpr["mismatches"] == 0 and rpr["checks"] == (1 if on else 0), (run, t, s)
    assert {k: len(v) for k, v in ends.items()} == {"olmoe": 1, "mixtral": 1}


@pytest.mark.parametrize("run", sorted(RUNS))
def test_every_arm_reads_the_registered_stagings_and_step_0_losses(run):
    n = {"olmoe": 16, "mixtral": 32}[RUNS[run][0]]
    losses = set()
    for t in ("L_off_a", "L_on_a", "L_on_b", "L_off_b"):
        rec = json.loads((RECEIPTS / run / f"arm_{t}.json").read_text())
        s = rec["summary"]
        assert s["stagings_step0"] == 2 * n and set(s["stagings_steady"]) == {2 * n - 1}, t
        assert len(s["timed_walls"]) == 32, t
        losses.add(tuple(rec["steps"][0]["losses_hex"]))
    assert len(losses) == 1


def test_every_licence_quote_is_the_registrations_text():
    section = _results().split("## What it licenses", 1)[1].split("\n## ", 1)[0]
    source = _registration_text()
    quotes = re.findall(r'"([^"]+)"', _flat(section))
    assert len(quotes) >= 13
    for q in quotes:
        assert q in source, q
    # the rows this reading uses, whole, from the registration's verdict table
    table = (RPF / "RPF-PREREG.md").read_text()
    for verdict, licensed, not_licensed in (
            ("P1 HELD", ("the reuse leaves this family's layer-major losses and adapter gradients unchanged byte for "
                         "byte under the deterministic mode, on this card and stack"),
             "identity without the deterministic mode, other cards, the stock loop"),
            ("P2 LICENSED", "the family's S for this configuration on the RTX 5090 class, at or above the arithmetic's "
                            "low end",
             "a default change, other loops, cards, models or recipes; any attribution of S beyond the band"),
            ("P5 HELD", "no recompute of this family routed differently from its forward in these arms",
             "that none ever does")):
        assert f"| {verdict} | {licensed} | {not_licensed} |" in table, verdict
        assert licensed in quotes and not_licensed in quotes, verdict
    for verdict, licensed in (("P2 UNTESTED / VOID", "nothing about speed; a spare id may be used"),
                              ("P4 HELD", "the plan memory as measured, under the 16 MiB bound")):
        assert f"| {verdict} | {licensed} | |" in table and licensed in quotes, verdict
    # the consequence for each family's reading, and for the earlier OLMoE reading
    consequence = _flat(table.split("## Consequence, registered now", 1)[1].split("\n## ", 1)[0])
    assert ("**P2 LICENSED, with P1 HELD and P5 HELD:** a claim row for that family beside RPR's, citing S and the "
            "band.") in consequence
    for q in ("a claim row for that family beside RPR's, citing S and the band", "The flag stays opt-in.",
              "a spare id. The earlier reading's numbers are reported beside the spare's, never in place.",
              "No pooled verdict is formed across families or with RPR."):
        assert q in quotes and q in consequence, q


def test_the_other_quotes_are_the_registrations_text():
    text = _flat(_results())
    source = _registration_text()
    for quote in ("Whether the gain grows on slower, host-bound machines is stated as seen, across RPF's boxes and RPR's, "
                  "with no verdict.",
                  "RPR records a reading outside its band as outside it, not attributed."):
        assert f'"{quote}"' in text and quote in source, quote


def test_results_says_the_runs_are_void_and_names_both_trees():
    """AGENTS.md section 10 reaches all three boxes (#2340)."""
    text = _results()
    assert text.startswith("# RPF, void for citation: ")
    note = _flat(text.split("**All three boxes' readings are void for citation", 1)[1].split("**The question.**", 1)[0])
    trees = {json.loads((RPF / "receipts" / run / "registration.json").read_text())["package_tree"][:8] for run in RUNS}
    assert trees == {"47e45d01"} and "`47e45d01`" in note and "`5a782e95`" in note
    assert "RPF" not in (REPO / "README.md").read_text()


def test_no_claim_row_status_clause_or_readme_sentence():
    claims = json.loads((REPO / "docs" / "claims.json").read_text())["claims"]
    assert not [c["id"] for c in claims if ".rpf." in c["id"] or "bench/rpf/" in json.dumps(c)]
    for doc in ("docs/STATUS.md", "README.md"):
        text = (REPO / doc).read_text()
        assert "bench/rpf/" not in text and ".rpf." not in text, doc
    section = _flat(_results().split("## What it licenses", 1)[1].split("\n## ", 1)[0])
    assert "The two claim rows are withheld, not refused." in section and "class `measured-result`" in section
    contract = json.loads((REPO / "docs" / "change-impact.json").read_text())["classes"]["measured-result"]
    assert contract["must_change"] == ["docs/STATUS.md"]
    # the registration grants a claim row and names no STATUS clause
    pre = (RPF / "RPF-PREREG.md").read_text()
    assert "STATUS" not in pre and "STATUS" not in (RPF / "RPF-PREREG-AMENDMENT-1.md").read_text()
    assert "STATUS" not in (RPF / "RPF-PREREG-AMENDMENT-2.md").read_text()


def test_the_kit_is_registration_branchs_bytes():
    for path, digest in KIT_SHA256.items():
        assert _sha(REPO / path) == digest, path


@pytest.mark.parametrize("run", sorted(RUNS))
def test_the_staged_copies_are_this_trees_kit(run):
    sums, store_only = _sums(run, "SHA256SUMS"), _sums(run, "STORE-ONLY.sha256")
    for name in KIT_STAGED:
        assert _sha(RPF / name) == store_only[name] == sums[name] == KIT_SHA256[f"bench/rpf/{name}"], (run, name)


def test_the_staged_pins_at_the_frozen_commit_are_the_ones_the_boxes_staged():
    staged = _at_frozen("bench/rpf/staged.sha256")
    assert hashlib.sha256(staged).hexdigest() == KIT_SHA256["bench/rpf/staged.sha256"]
    lines = [ln.split() for ln in staged.decode("ascii").splitlines() if ln.strip() and not ln.startswith("#")]
    assert sorted(name for _, name in lines) == ["rpf_box.py", "rpf_reduce.py", "rpf_run.sh", "rpf_tiny.py"]
    for want, name in lines:
        assert hashlib.sha256(_at_frozen(f"bench/rpf/{name}")).hexdigest() == want, name
        for run in RUNS:
            assert _sums(run, "SHA256SUMS")[name] == want, (run, name)
    run_sh = _at_frozen("bench/rpf/rpf_run.sh").decode("utf-8")
    assert f"GNF4_SHA={GNF4}" in run_sh and "TORCH_WANT=2.8.0+cu128" in run_sh
    assert "DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5" in run_sh


def _outcome(rel):
    """What ``_at_frozen`` raises, caught whole: a skip must never escape as this test's own skip."""
    try:
        _at_frozen(rel)
    except BaseException as e:  # noqa: BLE001 -- pytest's outcomes are BaseExceptions
        return e
    return None


def test_an_unreadable_frozen_commit_fails_under_ci_and_skips_only_outside_it(monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "RPF_FROZEN", "0" * 40)
    monkeypatch.setenv("CI", "true")
    got = _outcome("bench/rpf/staged.sha256")
    assert type(got) is pytest.fail.Exception and "not readable" in str(got), repr(got)
    monkeypatch.delenv("CI")
    got = _outcome("bench/rpf/staged.sha256")
    assert type(got) is pytest.skip.Exception and "shallow clone" in str(got), repr(got)


@pytest.mark.parametrize("run", sorted(RUNS))
def test_the_registration_is_the_bytes_the_box_read_and_mains_package(run):
    reg = json.loads((RECEIPTS / run / "registration.json").read_text())
    assert reg["path"] == "bench/rpf/RPF-PREREG.md" and reg["state"] == "pushed"
    assert reg["commit"] == LAUNCH and reg["ref"] == "refs/heads/registration/rpf"
    assert reg["package_tree"] == PACKAGE_TREE
    assert _sha(RPF / "RPF-PREREG.md") == reg["blob_sha256"]


@pytest.mark.parametrize("run", sorted(RUNS))
def test_every_record_names_the_launch_commit_and_the_registered_stack(run):
    d = RECEIPTS / run
    family = RUNS[run][0]
    revision = {"olmoe": "7f1c97f440f06ce36705e4f2b843edb5925f4498",
                "mixtral": "eba92302a2861cdc0098cc54bc9f17cb2c47eb61"}[family]
    for path in sorted(d.glob("arm_*.json")) + sorted(d.glob("probe_*.json")) + [d / "census.json"]:
        rec = json.loads(path.read_text())
        v = rec["versions"]
        assert v["e4b_sha"] == LAUNCH and rec["family"] == family, path.name
        assert (v["torch"], v["transformers"], v["bitsandbytes"], v["gnf4"], v["gpu"], v["cublas_workspace_config"]) == (
            "2.8.0+cu128", "5.18.0", "0.50.2", "0.51.0", "NVIDIA GeForce RTX 5090", ":4096:8"), path.name
        if "model" in rec:
            assert rec["model"].endswith(f"/snapshots/{revision}"), path.name
    summary = (d / "summary.txt").read_text()
    assert f"e4b={LAUNCH} gnf4={GNF4}" in summary and "premise ok (102 passed, none skipped)" in summary


def test_builtins_sum_is_untouched():
    assert sum is builtins.sum
