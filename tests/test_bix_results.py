# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane BIX's committed reading (bench/bix/RESULTS-bix.md): the box's verdict re-derives from its committed receipts with
the committed reducer, byte for byte; the receipt directory accounts for every file; the staged kit copies are this
tree's kit; the box ran the lane head and its package tree; the flags ran as registered in every timed presentation; and
the lane reads Q1 LICENSED, Q2 and P2 HELD and every identity check HELD, with no claim row."""
import contextlib
import hashlib
import importlib.util
import io
import json
import re
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BIX = REPO / "bench" / "bix"
RUN = "bix-5090-1"
HEAD = "429807bfdf68b3e613b864fa58385309fdb2ff1f"          # registration/bix at the launch: main 7e688387b merged in
TREE = "8c21b781d6a9f79674f96bb3ca5ed9337eda94d6"          # its package tree: main's at 7e688387b plus the change
VERDICT_SHA = "014eb3dc735209eae1b5d789d8b839f65af4d639e2ec71ce5dfe4bd2723b47d3"
D = BIX / "receipts" / RUN
STAGED = {"bix_box.py": "bench/bix/bix_box.py", "bix_reduce.py": "bench/bix/bix_reduce.py",
          "bix_run.sh": "bench/bix/bix_run.sh", "p140_box.py": "bench/p140/p140_box.py",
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


def _verdict():
    return json.loads((D / "verdict.json").read_text())


def _results():
    return (BIX / "RESULTS-bix.md").read_text()


def _reducer():
    spec = importlib.util.spec_from_file_location("bix_reduce_results", BIX / "bix_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_committed_files_are_the_stores_and_every_file_is_accounted_for():
    sums, store_only = _sums(D / "SHA256SUMS"), _sums(D / "STORE-ONLY.sha256")
    committed = {p.relative_to(D).as_posix() for p in D.rglob("*") if p.is_file()}
    committed -= {"README.md", "SHA256SUMS", "STORE-ONLY.sha256"}
    assert len(sums) == 36 and len(store_only) == 20 and len(committed) == 16
    assert not committed & store_only.keys()
    assert committed | store_only.keys() == sums.keys()
    for path in committed:
        assert _sha(D / path) == sums[path], path
    for path, digest in store_only.items():
        assert sums[path] == digest, path
    assert sums["verdict.json"] == VERDICT_SHA
    assert "registration.json" in committed
    for name in list(STAGED) + ["versions.txt", "data.json", "logs/fetch.log"]:
        assert name in store_only, name


def test_no_committed_receipt_carries_a_carriage_return_a_gpu_uuid_or_a_home_path():
    for path in D.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert b"\r" not in data, path.name
            assert not re.search(rb"GPU-[0-9a-f]{8}-", data), path.name
            assert not re.search(rb"/(?:home|Users)/", data), path.name


def test_the_verdict_re_derives_byte_for_byte(tmp_path):
    mod = _reducer()
    out = tmp_path / "verdict.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert mod.main(["--dir", str(D), "--out", str(out)]) in (0, None)
    assert hashlib.sha256(out.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == VERDICT_SHA
    lines = [ln for ln in (D / "summary.txt").read_text().splitlines() if ln.startswith("BIX_VERDICT ")]
    assert len(lines) == 1 and stdout.getvalue().splitlines() == lines


def test_the_box_ran_the_lane_head_and_its_package_tree():
    reg = json.loads((D / "registration.json").read_text())
    assert reg["package_tree"] == TREE and reg["commit"] == HEAD and reg["state"] == "pushed"
    assert reg["ref"] == "refs/heads/registration/bix" and reg["path"] == "bench/bix/BIX-PREREG.md"
    assert reg["blob_sha256"] == _sha(BIX / "BIX-PREREG.md")
    for name in ("speed.json", "probe.json", "census.json", "warmup.json", "busy.json"):
        ver = json.loads((D / name).read_text())["versions"]
        assert ver["e4b_commit"] == ver["e4b_sha_env"] == HEAD, name
        assert (ver["torch"], ver["transformers"], ver["gnf4"], ver["gpu"]) == (
            "2.8.0+cu128", "5.18.0", "0.51.0", "NVIDIA GeForce RTX 5090"), name


def test_the_staged_kit_copies_are_this_trees_files():
    store_only = _sums(D / "STORE-ONLY.sha256")
    for name, path in STAGED.items():
        assert (AT_LAUNCH.get(name) or _sha(REPO / path)) == store_only[name], name


def test_the_reading_is_the_one_results_states():
    v = _verdict()
    text = _results()
    assert v["verdict"] == "VALID" and v["reasons"] == []
    assert v["Q1"]["verdict"] == "LICENSED" and v["Q1"]["bar"] == 1.05
    assert (round(v["Q1"]["S"]["a"], 4), round(v["Q1"]["S"]["b"], 4)) == (1.1636, 1.174)
    assert (round(v["Q1"]["self_pairs"]["off1"], 4), round(v["Q1"]["self_pairs"]["bpfx1"], 4)) == (1.0029, 0.9982)
    q2 = v["Q2"]
    assert q2["verdict"] == "HELD"
    assert [round(x, 4) for x in (q2["B_s"]["off1"], q2["B_s"]["bpfx1"], q2["drop_s"], q2["bar_s"], q2["P_s"])] == [
        3.1684, 2.5779, 0.5905, 0.5626, 1.1253]
    assert v["P2"]["verdict"] == "HELD"
    for p in ("P1", "P1x", "P4", "P1g_1", "P1g_4", "P1s_1", "P1s_4", "P3_1", "P3_4"):
        assert v[p]["verdict"] == "HELD", p
    assert set(v["P4"]["hex"].values()) == {"0x1.0d3adf2000000p+1"}
    assert v["P3_1"]["delta_bytes"] == {"bpfx-bpf": {"a": 789_504, "b": 789_504}, "idx-off": {"a": 790_016, "b": 790_016}}
    assert max(x for d in v["P3_4"]["delta_bytes"].values() for x in d.values()) == 480_768
    g1, g4 = v["P1g_1"], v["P1g_4"]
    assert (round(g1["bar_max_rel"], 4), round(g4["bar_max_rel"], 4)) == (0.0649, 0.0638)
    assert round(max(x["max_rel"] for g in (g1, g4) for x in g["arms"].values()), 4) == 0.0228
    assert min(x["cosine"] for g in (g1, g4) for x in g["arms"].values()) >= 0.99992
    assert v["busy"]["class"] == "GPU-bound" and round(v["busy"]["arms"]["off1"]["B_over_timed"], 3) == 0.992
    for number in ("1.1636", "1.1740", "1.0029", "0.9982", "3.1684", "2.5779", "0.5905", "0.5626", "1.1253", "636.5",
                   "789,504", "790,016", "480,768", "0.0649", "0.0638", "0.0228", "0x1.0d3adf2000000p+1", "29.96",
                   "8c21b781d6a9f79674f96bb3ca5ed9337eda94d6", "1.256"):
        assert number in text, number


def test_the_speed_and_busy_tables_are_the_receipts():
    """RESULTS' tables, recomputed: timed median walls per draw, the pairs' S, stall and slack, B and its drops."""
    v = _verdict()
    text = _results()
    steps = json.loads((D / "speed.json").read_text())["steps"]
    assert len(steps) == 34
    for g in (1, 4):
        rep = v["speed"][str(g)]
        for k in KINDS:
            arm = f"{k}{g}"
            ps = [p for e in steps[2:] for p in e["presentations"] if p["arm"] == arm]
            assert len(ps) == 64
            for d in "ab":
                w = statistics.median(p["wall_s"] for p in ps if p["draw"] == d)
                assert f"{w:.4f}" in text, (arm, d)
            if k in ("bpf", "bpfx"):
                assert f"{rep[f'{k}_stall_ms_median']:.1f} / {rep[f'{k}_slack_ms_median']:.1f}" in text, arm
            if k != "off":
                S = rep["pairs"][f"off/{k}"]["S"]
                assert f"{S['a']:.4f} / {S['b']:.4f}" in text, arm
        b = v["busy"]["arms"]
        for k in KINDS:
            assert f"| `{k}{g}` | {b[f'{k}{g}']['B_s']:.4f} | {b[f'{k}{g}']['B_over_timed']:.3f} |" in text, (k, g)
    assert f"{v['speed']['1']['D_s']:.4f}" == "1.1221" and "1.1221 s" in text


def test_the_flags_ran_as_registered_in_every_timed_presentation():
    """P2's evidence from speed.json itself: every cache presentation's backward staged nothing and widened the memo once;
    every flag-off one uploaded; every prefetch arm prefetched 47 layers; every arm's losses are its block's off_a bits."""
    steps = json.loads((D / "speed.json").read_text())["steps"]
    cap = {1: 1920, 4: 1200}
    for e in steps[2:]:
        by = {p["arm"] + "_" + p["draw"]: p for p in e["presentations"]}
        assert len(by) == 16
        for key, p in by.items():
            k, g = p["arm"][:-1], int(p["arm"][-1])
            up = p["uploads"]["backward"]
            if k in ("bpfx", "idx"):
                assert up["staged"] == up["overflow"] == 0 and p["cache"]["steps"] == 1 and p["cache"]["capacity"] == cap[g]
            else:
                assert up["staged"] > 0 and p["cache"]["steps"] == 0, (e["step"], key)
            if k in ("bpf", "bpfx"):
                assert p["by_policy"] == {"sync": 48, "prefetch": 47} and p["bpf"]["consumed"] == 47
            else:
                assert p["by_policy"] == {"sync": 95} and not any(p["bpf"].values())
            assert p["losses_hex"] == by[f"off{g}_a"]["losses_hex"], (e["step"], key)


def _registration_text():
    return " ".join((BIX / "BIX-PREREG.md").read_text().split())


def test_every_licence_quote_is_the_registrations_text():
    section = _results().split("## What it licenses", 1)[1].split("\n## ", 1)[0]
    consequence = _results().split("## Consequence, as registered", 1)[1].split("\n## ", 1)[0]
    source = _registration_text()
    quotes = re.findall(r'"([^"]+)"', " ".join((section + consequence).split()))
    assert len(quotes) >= 7
    for q in quotes:
        assert q in source, q


def test_no_claim_row_cites_this_lane():
    """The registration grants none from one host (a claim row needs a second host's reading, by amendment)."""
    claims = json.loads((REPO / "docs" / "claims.json").read_text())["claims"]
    assert not [c["id"] for c in claims if ".bix." in c["id"] or "bench/bix/" in json.dumps(c)]
    assert "**No claim row and no default change** from one host" in _registration_text()
