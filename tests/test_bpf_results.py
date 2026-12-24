# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane BPF's committed reading (bench/bpf/RESULTS-bpf.md): the box's verdict re-derives from its committed receipts
with the committed reducer, byte for byte; the receipt directory accounts for every file; the staged kit copies are this
tree's kit; the prefetch ran in every timed flag-on presentation; and the lane reads P1, P1x, P1g, P1s, P3 and P4 HELD
and P2 NO_GAIN, with no claim row."""
import contextlib
import hashlib
import importlib.util
import io
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BPF = REPO / "bench" / "bpf"
RUN = "bpf-5090-4"
HEAD = "6dea8d552f681759097e1e2655a05ca2735c336a"          # registration/bpf at the launch: main 40fe4016 merged in
TREE = "7105ac5b0e6b8b018879e207627d736bd61899cd"          # its package tree: main's at 40fe4016 plus the change
VERDICT_SHA = "a0a422a81c8e7f4638f18a82d02972289196c8819460b200615d587093e9fdc5"
D = BPF / "receipts" / RUN
STAGED = {"bpf_box.py": "bench/bpf/bpf_box.py", "bpf_reduce.py": "bench/bpf/bpf_reduce.py",
          "bpf_run.sh": "bench/bpf/bpf_run.sh", "p140_box.py": "bench/p140/p140_box.py",
          "tc1_arm.py": "bench/tc1/tc1_arm.py", "tc1_reduce.py": "bench/tc1/tc1_reduce.py",
          "tc1_run.sh": "bench/tc1/tc1_run.sh", "tp4_alpaca.py": "bench/tp4/tp4_alpaca.py",
          "n9_datasets.py": "bench/h2h-20260906/tp2/n9_datasets.py"}
# bench/tc1's reducer and box script are shared, and TC1 amendment 84 changed both after this lane had been read. Its boxes' copies are held to
# the bytes they were launched with (4d58d3ee's, bench/common/README.md rule 6), never to the tree's later ones.
AT_LAUNCH = {"tc1_reduce.py": "81d4f25c117016a8f205f52718bc34fd249559b95c7724bd6ebc216d517259ea",
             "tc1_run.sh": "7f00c93dbc74953fa7ae105945705947efaa77ba782943d9f4f3c486f4de86ba"}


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


def _reducer():
    spec = importlib.util.spec_from_file_location("bpf_reduce_results", BPF / "bpf_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_committed_files_are_the_stores_and_every_file_is_accounted_for():
    sums, store_only = _sums(D / "SHA256SUMS"), _sums(D / "STORE-ONLY.sha256")
    committed = {p.relative_to(D).as_posix() for p in D.rglob("*") if p.is_file()}
    committed -= {"README.md", "SHA256SUMS", "STORE-ONLY.sha256"}
    assert len(sums) == 33 and len(store_only) == 18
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
    lines = [ln for ln in (D / "summary.txt").read_text().splitlines() if ln.startswith("BPF_VERDICT ")]
    assert len(lines) == 1 and stdout.getvalue().splitlines() == lines


def test_the_reading_is_the_one_results_states():
    v = _verdict()
    text = (BPF / "RESULTS-bpf.md").read_text()
    assert v["verdict"] == "VALID" and v["reasons"] == []
    for p in ("P1", "P1x", "P1g", "P1s", "P3", "P4"):
        assert v[p]["verdict"] == "HELD", p
    assert v["P2"]["verdict"] == "NO_GAIN" and v["P2"]["bar"] == 1.05
    s = v["speed"]
    assert (round(s["per_draw"]["a"]["S"], 4), round(s["per_draw"]["b"]["S"], 4)) == (0.9946, 0.9959)
    assert (round(s["self_pairs"]["off"], 4), round(s["self_pairs"]["on"], 4)) == (1.0012, 1.0019)
    assert all(0.98 <= x <= 1.02 for x in s["self_pairs"].values())
    assert [round(s["per_draw"][d]["medians"][a], 4) for d, a in (("a", "off"), ("a", "on"), ("b", "on"), ("b", "off"))] \
        == [2.4473, 2.4559, 2.4704, 2.4524]
    r = s["reporting"]
    assert r["band"] == [1.1, 1.4] and r["hidden_band"] == [0.5, 1.0]
    assert (round(r["h"]["a"], 4), round(r["h"]["b"], 4), round(r["D_s"], 4)) == (-0.0231, -0.0176, 0.5755)
    assert r["D_bytes"] == 47 * 339_738_624 and r["stall_ms_median"] == 0.0
    assert (round(r["slack_ms_median"], 1), round(r["ready_share_host_time"], 3)) == (608.3, 0.894)
    p3 = v["P3"]
    assert p3["bar_bytes"] == 356_515_840 and p3["delta_bytes"] == {"a": 274_143_232, "b": 274_143_232}
    assert p3["reserved_delta_bytes"] == {"a": 0, "b": 0}
    g = v["P1g"]
    assert round(g["bar_max_rel"], 4) == 0.0617 and round(g["off_b_max_rel"], 4) == 0.0206
    assert all(round(x["max_rel"], 4) == 0.0211 and x["cosine"] >= 0.999 for x in g["on"].values())
    assert set(v["P4"]["hex"].values()) == {"0x1.0d3adf2000000p+1"}
    c = v["census"]["arms"]
    assert (c["off"]["flagged_syncs"], c["on"]["flagged_syncs"]) == (218, 217)
    assert c["on"]["by_policy"] == {"sync": 49, "prefetch": 47}
    for number in ("0.9946", "0.9959", "1.0012", "1.0019", "2.4473", "2.4559", "2.4704", "2.4524", "-0.0231",
                   "-0.0176", "0.5755", "608.3", "0.894", "274,143,232", "356,515,840", "0.0211", "0.0617"):
        assert number in text, number
    assert "P1, P1x, P1g, P1s, P3 and P4 HELD, and P2 NO_GAIN" in text


def test_the_prefetch_ran_in_every_timed_flag_on_presentation():
    steps = json.loads((D / "speed.json").read_text())["steps"]
    assert len(steps) == 34
    seen = 0
    for e in steps[2:]:
        by = {p["arm"] + "_" + p["draw"]: p for p in e["presentations"]}
        for arm in ("on_a", "on_b"):
            b = by[arm]["bpf"]
            assert (b["issued"], b["consumed"], b["backward_sync"], b["unused"], b["linked"]) == (47, 47, 1, 0, 0)
            assert b["ready"] + b["in_flight"] == 47
            assert by[arm]["losses_hex"] == by["off_a"]["losses_hex"], (e["step"], arm)
            seen += 1
        for arm in ("off_a", "off_b"):
            assert not any(by[arm]["bpf"].values()), (e["step"], arm)
    assert seen == 64


def test_the_box_ran_the_lane_head_and_its_package_tree():
    reg = json.loads((D / "registration.json").read_text())
    assert reg["package_tree"] == TREE and reg["commit"] == HEAD and reg["state"] == "pushed"
    assert reg["ref"] == "refs/heads/registration/bpf" and reg["path"] == "bench/bpf/BPF-PREREG.md"
    assert reg["blob_sha256"] == _sha(BPF / "BPF-PREREG.md")
    for name in ("speed.json", "probe.json", "census.json", "warmup.json"):
        ver = json.loads((D / name).read_text())["versions"]
        assert ver["e4b_commit"] == ver["e4b_sha_env"] == HEAD, name
        assert (ver["torch"], ver["transformers"], ver["gnf4"], ver["gpu"]) == (
            "2.8.0+cu128", "5.18.0", "0.51.0", "NVIDIA GeForce RTX 5090"), name


def test_the_staged_kit_copies_are_this_trees_files():
    store_only = _sums(D / "STORE-ONLY.sha256")
    for name, path in STAGED.items():
        assert (AT_LAUNCH.get(name) or _sha(REPO / path)) == store_only[name], name


def _registration_text():
    return " ".join((BPF / "BPF-PREREG.md").read_text().split())


def test_every_licence_quote_is_the_registrations_text():
    text = (BPF / "RESULTS-bpf.md").read_text()
    section = text.split("## What it licenses", 1)[1].split("\n## ", 1)[0]
    source = _registration_text()
    quotes = re.findall(r'"([^"]+)"', " ".join(section.split()))
    assert len(quotes) >= 10
    for q in quotes:
        assert q in source, q


def test_no_claim_row_cites_this_lane():
    claims = json.loads((REPO / "docs" / "claims.json").read_text())["claims"]
    assert not [c["id"] for c in claims if ".bpf." in c["id"] or "bench/bpf/" in json.dumps(c)]


def test_the_copy_time_reporting_is_the_receipts():
    """RESULTS' REPORTING table, recomputed from speed.json's timed presentations (medians)."""
    import statistics
    steps = json.loads((D / "speed.json").read_text())["steps"][2:]
    text = (BPF / "RESULTS-bpf.md").read_text()
    got = {}
    for arm in ("off", "on"):
        ps = [p for e in steps for p in e["presentations"] if p["arm"] == arm]
        assert len(ps) == 64 and {p["stagings"] for p in ps} == {95}
        got[arm] = {"wall": statistics.median(p["wall_s"] for p in ps),
                    "stall": statistics.median(p["stall_ms"] for p in ps),
                    "slack": statistics.median(p["slack_ms"] for p in ps)}
        for pol in ("sync", "prefetch"):
            c = [p["copy_ms"][pol] for p in ps if pol in p["copy_ms"]]
            m = [p["mean_copy_ms"][pol] for p in ps if pol in p["mean_copy_ms"]]
            if c:
                got[arm][pol] = (statistics.median(c), statistics.median(m))
    assert {json.dumps(p["by_policy"], sort_keys=True) for e in steps for p in e["presentations"] if p["arm"] == "on"} \
        == {'{"prefetch": 47, "sync": 48}'}
    assert "prefetch" not in got["off"]
    assert (f"{got['off']['wall']:.4f}", f"{got['on']['wall']:.4f}") == ("2.4478", "2.4629")
    assert f"{got['off']['sync'][0]:,.1f}" == "1,163.3" and f"{got['on']['sync'][0]:.1f}" == "587.7"
    assert f"{got['on']['prefetch'][0]:.1f}" == "576.6"
    assert [f"{x:.2f}" for x in (got["off"]["sync"][1], got["on"]["sync"][1], got["on"]["prefetch"][1])] \
        == ["12.25", "12.24", "12.27"]
    assert (got["off"]["stall"], got["on"]["stall"], f"{got['on']['slack']:.1f}") == (0.0, 0.0, "608.3")
    for number in ("2.4478", "2.4629", "1,163.3", "587.7", "576.6", "12.25", "12.24", "12.27", "608.3"):
        assert number in text, number
    src = " ".join((BPF / "BPF-PREREG.md").read_text().split())
    for q in ("Where the backward is host-bound it is less, down to nothing.",
              "a host-bound backward, where the copies already hide behind host work"):
        assert q in src and q in " ".join(text.split()), q
