# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane BXS's committed reading (bench/bxs/RESULTS-bxs.md): BIX's verdict and BXS's gate re-derive from the committed
receipts with the committed reducer and gate, byte for byte; the receipt directory accounts for every file; the staged
kit copies are this tree's files (the box's copies, never the live package); the box ran the lane head; and the lane
reads G DEFAULT_ON with Q1 NO_GAIN, Q2 FALSIFIED, P2 and every identity check HELD, and no claim row."""
import contextlib
import hashlib
import importlib.util
import io
import json
import re
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BXS = REPO / "bench" / "bxs"
BIX = REPO / "bench" / "bix"
RUN = "bxs-5090-1"
HEAD = "07e61ce1cde937c73d41364df5d4cd530b3fd510"          # registration/bxs at the launch: main fb7240b12 merged in
TREE = "201cba75ce1f892a97bad7f88e67a093d5a682c0"          # its package tree (main's at fb7240b12; BXS changes no package)
VERDICT_SHA = "8af7feb6700a6bac98b75a11b87c522d43b6c3d38ffac60f6d214b9536e249f2"
GATE_SHA = "7ad59e4539df4e6e62b9e17d4719cf7e0a84097c9d203569b7ef0de47c1c0b4b"
D = BXS / "receipts" / RUN
STAGED = {"bix_box.py": "bench/bix/bix_box.py", "bix_reduce.py": "bench/bix/bix_reduce.py",
          "bxs_gate.py": "bench/bxs/bxs_gate.py", "bxs_run.sh": "bench/bxs/bxs_run.sh",
          "staged.sha256": "bench/bxs/staged.sha256", "p140_box.py": "bench/p140/p140_box.py",
          "host_facts.py": "bench/common/host_facts.py", "tc1_arm.py": "bench/tc1/tc1_arm.py",
          "tc1_reduce.py": "bench/tc1/tc1_reduce.py", "tc1_run.sh": "bench/tc1/tc1_run.sh",
          "tp4_alpaca.py": "bench/tp4/tp4_alpaca.py", "n9_datasets.py": "bench/h2h-20260906/tp2/n9_datasets.py"}
# bench/tc1's reducer and box script are shared, and TC1 amendment 84 changed both after this lane had been read. Its boxes' copies are held to
# the bytes they were launched with (4d58d3ee's, bench/common/README.md rule 6), never to the tree's later ones.
AT_LAUNCH = {"tc1_reduce.py": "81d4f25c117016a8f205f52718bc34fd249559b95c7724bd6ebc216d517259ea",
             "tc1_run.sh": "7f00c93dbc74953fa7ae105945705947efaa77ba782943d9f4f3c486f4de86ba"}
KINDS = ("off", "bpf", "bpfx", "idx")


def _sums(path):
    out = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            digest, name = line.split("  ", 1)
            out[name] = digest
    return out


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(name):
    return json.loads((D / name).read_text())


def _results():
    return (BXS / "RESULTS-bxs.md").read_text()


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_committed_files_are_the_stores_and_every_file_is_accounted_for():
    sums, store_only = _sums(D / "SHA256SUMS"), _sums(D / "STORE-ONLY.sha256")
    committed = {p.relative_to(D).as_posix() for p in D.rglob("*") if p.is_file()}
    committed -= {"README.md", "SHA256SUMS", "STORE-ONLY.sha256"}
    assert len(sums) == 43 and len(store_only) == 22 and len(committed) == 21
    assert not committed & store_only.keys()
    assert committed | store_only.keys() == sums.keys()
    for path in committed:
        assert _sha(D / path) == sums[path], path
    for path, digest in store_only.items():
        assert sums[path] == digest, path
    assert sums["verdict.json"] == VERDICT_SHA and sums["gate.json"] == GATE_SHA
    for name in list(STAGED) + ["versions.txt", "data.json", "logs/fetch.log"]:
        assert name in store_only, name


def test_no_committed_receipt_carries_a_carriage_return_a_gpu_uuid_or_a_home_path():
    for path in D.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert b"\r" not in data, path.name
            assert not re.search(rb"GPU-[0-9a-f]{8}-", data), path.name
            assert not re.search(rb"/(?:home|Users)/", data), path.name


def test_the_verdict_and_the_gate_re_derive_byte_for_byte(tmp_path):
    reducer = _load(BIX / "bix_reduce.py", "bix_reduce_bxs_results")
    out = tmp_path / "verdict.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert reducer.main(["--dir", str(D), "--out", str(out)]) in (0, None)
    assert hashlib.sha256(out.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == VERDICT_SHA
    lines = [ln for ln in (D / "summary.txt").read_text().splitlines() if ln.startswith("BIX_VERDICT ")]
    assert len(lines) == 1 and stdout.getvalue().splitlines() == lines
    gate = _load(BXS / "bxs_gate.py", "bxs_gate_bxs_results")
    gout = tmp_path / "gate.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert gate.main(["--verdict", str(out), "--forensics", str(D / "mem_forensics.json"), "--out", str(gout)]) in (0, None)
    assert hashlib.sha256(gout.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == GATE_SHA
    glines = [ln for ln in (D / "summary.txt").read_text().splitlines() if ln.startswith("BXS_GATE ")]
    assert len(glines) == 1 and [ln for ln in stdout.getvalue().splitlines() if ln.startswith("BXS_GATE ")] == glines


def test_the_box_ran_the_lane_head():
    reg = _json("registration.json")
    assert reg["package_tree"] == TREE and reg["commit"] == HEAD and reg["state"] == "pushed"
    assert reg["ref"] == "refs/heads/registration/bxs" and reg["path"] == "bench/bxs/BXS-PREREG.md"
    assert reg["blob_sha256"] == _sha(BXS / "BXS-PREREG.md")
    for name in ("speed.json", "probe.json", "census.json", "warmup.json", "busy.json"):
        ver = _json(name)["versions"]
        assert ver["e4b_commit"] == ver["e4b_sha_env"] == HEAD, name
        assert (ver["torch"], ver["transformers"], ver["gnf4"], ver["gpu"]) == (
            "2.8.0+cu128", "5.18.0", "0.51.0", "NVIDIA GeForce RTX 5090"), name


def test_the_staged_kit_copies_are_this_trees_files():
    store_only = _sums(D / "STORE-ONLY.sha256")
    for name, path in STAGED.items():
        assert (AT_LAUNCH.get(name) or _sha(REPO / path)) == store_only[name], name


def test_the_host_was_in_the_band_and_no_memory_kill():
    summary = (D / "summary.txt").read_text()
    assert "CPU_LOOP python=311 mops=17.44 band=12.00-22.00" in summary and "CPU_LOOP_POST 311 17.31" in summary
    assert "STAGED ok (5 files)" in summary
    mf = _json("mem_forensics.json")
    assert mf["oom_kill_delta"] == 0 and mf["pgmajfault_delta"] == 5


def test_the_reading_is_the_one_results_states():
    v, g = _json("verdict.json"), _json("gate.json")
    text = _results()
    assert v["verdict"] == "VALID" and v["reasons"] == []
    assert g["G"] == "DEFAULT_ON" and g["reading"] == "VALID" and g["oom_kill_delta"] == 0 and g["bar"] == 1.0
    assert [round(x, 4) for x in g["S1"]] == [1.0075, 1.0085] and [round(x, 4) for x in g["S4"]] == [1.0661, 1.0672]
    assert v["Q1"]["verdict"] == "NO_GAIN" and v["Q2"]["verdict"] == "FALSIFIED" and v["P2"]["verdict"] == "HELD"
    q2 = v["Q2"]
    assert [round(x, 4) for x in (q2["B_s"]["off1"], q2["B_s"]["bpfx1"], q2["drop_s"], q2["bar_s"], q2["P_s"])] == [
        2.0766, 1.7889, 0.2878, 0.2929, 0.5859]
    for p in ("P1", "P1x", "P4", "P1g_1", "P1g_4", "P1s_1", "P1s_4", "P3_1", "P3_4"):
        assert v[p]["verdict"] == "HELD", p
    assert set(v["P4"]["hex"].values()) == {"0x1.0d3adf2000000p+1"}
    assert v["busy"]["class"] == "mixed"
    for number in ("1.0075", "1.0085", "1.0661", "1.0672", "1.0004", "1.0009", "0.9997", "0.9984", "2.0766", "1.7889",
                   "0.2878", "0.2929", "0.5859", "17.44", "17.31", "0.9913", "1,215.5", "635.5", "778,752", "480,768",
                   "0.0239", "0.0654", "0.0567", "0x1.0d3adf2000000p+1", "1.583", "07e61ce1cde937c73d41364df5d4cd530b3fd510"):
        assert number in text, number


def test_the_speed_and_busy_tables_are_the_receipts():
    v = _json("verdict.json")
    text = _results()
    steps = _json("speed.json")["steps"]
    assert len(steps) == 34
    for gr in (1, 4):
        rep = v["speed"][str(gr)]
        for k in KINDS:
            arm = f"{k}{gr}"
            ps = [p for e in steps[2:] for p in e["presentations"] if p["arm"] == arm]
            assert len(ps) == 64
            for d in "ab":
                assert f"{statistics.median(p['wall_s'] for p in ps if p['draw'] == d):.4f}" in text, (arm, d)
            if k != "off":
                S = rep["pairs"][f"off/{k}"]["S"]
                assert f"{S['a']:.4f} / {S['b']:.4f}" in text, arm
            b = v["busy"]["arms"][arm]
            assert f"| `{arm}` | {b['B_s']:.4f} | {b['B_over_timed']:.3f} |" in text, arm


def test_r_against_bix_is_the_two_verdicts():
    bix = json.loads((BIX / "receipts" / "bix-5090-1" / "verdict.json").read_text())
    v = _json("verdict.json")
    text = _results()
    for gr, pk in (("1", "off/bpfx"), ("4", "off/bpfx"), ("1", "off/bpf"), ("1", "off/idx")):
        a, b = bix["speed"][gr]["pairs"][pk]["S"], v["speed"][gr]["pairs"][pk]["S"]
        assert f"{b['a'] / a['a']:.4f} / {b['b'] / a['b']:.4f}" in text, (gr, pk)


def test_every_licence_quote_is_the_registrations_text():
    source = " ".join(((BXS / "BXS-PREREG.md").read_text() + (BXS / "BXS-PREREG-AMENDMENT-1.md").read_text()).split())
    section = _results().split("## What it licenses", 1)[1].split("\n## ", 1)[0]
    consequence = _results().split("## Consequence, as registered", 1)[1].split("\n## ", 1)[0]
    quotes = re.findall(r'"([^"]+)"', " ".join((section + consequence).split()))
    assert len(quotes) >= 5
    for q in quotes:
        assert q in source, q


def test_no_claim_row_cites_this_lane():
    """Q1 is NO_GAIN, so the registration's claim row (Q1 LICENSED with G DEFAULT_ON) does not land."""
    claims = json.loads((REPO / "docs" / "claims.json").read_text())["claims"]
    assert not [c["id"] for c in claims if ".bxs." in c["id"] or "bench/bxs/" in json.dumps(c)]
