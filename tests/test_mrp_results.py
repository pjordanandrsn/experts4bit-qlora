# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane MRP's committed reading (bench/mrp/RESULTS-mrp.md): each box's verdict re-derives from its committed receipts with
the committed reducer, byte for byte; each receipt directory accounts for every file; the staged kit copies are this
tree's kit; both boxes ran the lane head and its package tree; the arms ran as registered in every timed request; and the
lane reads mrp-5090-2's Q1, Q2, Q1d and Q2d LICENSED with P1 and P3 HELD (mrp-5090-1's speed questions UNTESTED,
self-pairs), with no claim row. Every pin here is a staged copy or a receipt, never a live package file."""
import contextlib
import hashlib
import importlib.util
import io
import json
import re
import statistics
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MRP = REPO / "bench" / "mrp"
READING, FIRST = "mrp-5090-2", "mrp-5090-1"
RUNS = (READING, FIRST)
HEAD = "af48aa9e2ddbc6bdd2f773726b964f0a749a2296"          # registration/mrp at both launches (main 88e2d6267 unmoved)
TREE = "38b158a972dcd2d2c6982ec18da8c70c769a6b50"          # its package tree: the change's on main at 88e2d6267
GNF4 = "5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d"
VERDICT_SHA = {READING: "8d9b543feb3f016ad7a81a5226f62dcad17a1cec0c24ece203f417b86b1c924b",
               FIRST: "9eaa8f284ad15c4660bc5e4fd5089d192dcdb961b0a3e1f74d6ca12ff01714d9"}
STAGED = {"mrp_box.py": "bench/mrp/mrp_box.py", "mrp_reduce.py": "bench/mrp/mrp_reduce.py",
          "mrp_run.sh": "bench/mrp/mrp_run.sh", "host_facts.py": "bench/common/host_facts.py",
          "phases.sh": "bench/common/phases.sh", "tc1_arm.py": "bench/tc1/tc1_arm.py",
          "tc1_reduce.py": "bench/tc1/tc1_reduce.py", "tc1_run.sh": "bench/tc1/tc1_run.sh",
          "tp4_alpaca.py": "bench/tp4/tp4_alpaca.py", "n9_datasets.py": "bench/h2h-20260906/tp2/n9_datasets.py"}
# bench/tc1's reducer and box script are shared, and TC1 amendment 84 changed both after this lane had been read. Its boxes' copies are held to
# the bytes they were launched with (4d58d3ee's, bench/common/README.md rule 6), never to the tree's later ones.
AT_LAUNCH = {"tc1_reduce.py": "81d4f25c117016a8f205f52718bc34fd249559b95c7724bd6ebc216d517259ea",
             "tc1_run.sh": "7f00c93dbc74953fa7ae105945705947efaa77ba782943d9f4f3c486f4de86ba"}
CASES, BLOCKS, ARMS, STAGES = "ABCDE", ("D0", "D1"), ("stock", "serial", "early"), ("serial", "early")
PAIRS = ("stock/serial", "serial/early", "stock/early")
CHUNKS = {"A": 1, "B": 1, "C": 1, "D": 1, "E": 2}
LAYERS = 48


def _dir(run):
    return MRP / "receipts" / run


def _sums(path):
    out = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            digest, name = line.split("  ", 1)
            out[name] = digest
    return out


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(run, name):
    return json.loads((_dir(run) / name).read_text())


def _results():
    return (MRP / "RESULTS-mrp.md").read_text()


def _flat(text):
    return " ".join(text.split())


def _reducer():
    spec = importlib.util.spec_from_file_location("mrp_reduce_results", MRP / "mrp_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _timed(run):
    return _json(run, "timed.json")["requests"]


@pytest.mark.parametrize("run", RUNS)
def test_the_committed_files_are_the_stores_and_every_file_is_accounted_for(run):
    d = _dir(run)
    sums, store_only = _sums(d / "SHA256SUMS"), _sums(d / "STORE-ONLY.sha256")
    committed = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()}
    committed -= {"README.md", "SHA256SUMS", "STORE-ONLY.sha256"}
    assert len(sums) == 44 and len(store_only) == 18 and len(committed) == 26
    assert not committed & store_only.keys()
    assert committed | store_only.keys() == sums.keys()
    for path in committed:
        assert _sha(d / path) == sums[path], path
    for path, digest in store_only.items():
        assert sums[path] == digest, path
    assert sums["verdict.json"] == VERDICT_SHA[run]
    assert "registration.json" in committed
    for name in list(STAGED) + ["versions.txt", "ds_manifest.json", "logs/fetch.log",
                                "__pycache__/host_facts.cpython-311.pyc", "TC1_RUN_NONCE"]:
        assert name in store_only, name
    assert sum(1 for n in store_only if n.startswith(("TC1_EXIT_CODE.", "TC1_SUCCESS.", "TP_DONE."))) == 3


@pytest.mark.parametrize("run", RUNS)
def test_no_committed_receipt_carries_a_carriage_return_a_gpu_uuid_or_a_home_path(run):
    for path in _dir(run).rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert b"\r" not in data, path.name
            assert not re.search(rb"(?i)(?:GPU|MIG)-[0-9a-f]{6}", data), path.name
            assert not re.search(rb"(?i)uuid[\"']?\s*[:=]", data), path.name
            assert not re.search(rb"/(?:home|Users)/", data), path.name


@pytest.mark.parametrize("run", RUNS)
def test_the_verdict_re_derives_byte_for_byte(run, tmp_path):
    mod = _reducer()
    out = tmp_path / "verdict.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert mod.main(["--dir", str(_dir(run)), "--out", str(out)]) in (0, None)
    assert hashlib.sha256(out.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == VERDICT_SHA[run]
    lines = [ln for ln in (_dir(run) / "summary.txt").read_text().splitlines() if ln.startswith("MRP_VERDICT ")]
    assert len(lines) == 1 and stdout.getvalue().splitlines() == lines


@pytest.mark.parametrize("run", RUNS)
def test_the_box_ran_the_lane_head_and_its_package_tree(run):
    reg = _json(run, "registration.json")
    assert reg["package_tree"] == TREE and reg["commit"] == HEAD and reg["state"] == "pushed"
    assert reg["ref"] == "refs/heads/registration/mrp" and reg["path"] == "bench/mrp/MRP-PREREG.md"
    assert reg["blob_sha256"] == _sha(MRP / "MRP-PREREG.md")
    vers = [_json(run, "versions.json"), _json(run, "setup.json")["versions"], _json(run, "host.json")["versions"]]
    for ver in vers:
        assert ver["e4b_commit"] == ver["e4b_sha_env"] == HEAD
        assert ver["gnf4_commit"] == ver["gnf4_sha_env"] == GNF4
        assert (ver["e4b"], ver["gnf4"], ver["torch"], ver["transformers"], ver["bitsandbytes"], ver["gpu"]) == (
            "0.60.0", "0.52.0", "2.8.0+cu128", "5.18.0", "0.50.2", "NVIDIA GeForce RTX 5090")
    assert _json(run, "premise.json") == {"passed": 58, "skipped": 0, "rc": 0, "required": 58, "tests": (
        "tests/test_dram_staging.py tests/test_dispatch_diet.py tests/test_serve_hybrid_compose.py")}
    setup = _json(run, "setup.json")
    assert setup["placement"]["manifest_sha256"] == "6cded4d856f801c674f025e8bea88c96a2d923a35bd93e2355f08a44ffe01547"
    assert setup["placement"]["seed"] == 12192026 and setup["placement"]["enabled"] == LAYERS
    assert setup["env"] == {"HF_HUB_DISABLE_XET": "1", "TOKENIZERS_PARALLELISM": "false",
                            "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTORCH_CUDA_ALLOC_CONF": None,
                            "OMP_NUM_THREADS": None, "MKL_NUM_THREADS": None}


def test_the_staged_kit_copies_are_this_trees_files():
    for run in RUNS:
        store_only = _sums(_dir(run) / "STORE-ONLY.sha256")
        for name, path in STAGED.items():
            assert (AT_LAUNCH.get(name) or _sha(REPO / path)) == store_only[name], (run, name)


def test_the_reading_is_the_one_results_states():
    v = _json(READING, "verdict.json")
    text = _results()
    assert v["verdict"] == "VALID" and v["reasons"] == [] and v["scored_under_p1"] == []
    for q, block, pair, bar, band, rs, sp in (
            ("Q1", "D0", "serial/early", 1.05, [0.98, 1.02], (1.2197, 1.2176),
             {"A:serial": 1.0112, "B:serial": 0.9966, "A:early": 1.0041, "B:early": 0.9903}),
            ("Q2", "D0", "stock/serial", 1.1, [0.95, 1.05], (1.9955, 2.0042),
             {"A:stock": 1.0195, "B:stock": 1.0002, "A:serial": 1.0112, "B:serial": 0.9966}),
            ("Q1d", "D1", "serial/early", 1.05, [0.98, 1.02], (1.2268, 1.2286),
             {"A:serial": 1.0124, "B:serial": 0.9882, "A:early": 1.0154, "B:early": 0.9841}),
            ("Q2d", "D1", "stock/serial", 1.1, [0.95, 1.05], (2.0323, 2.0005),
             {"A:stock": 0.9884, "B:stock": 1.0003, "A:serial": 1.0124, "B:serial": 0.9882})):
        r = v[q]
        assert (r["verdict"], r["block"], r["pair"], r["bar"], r["band"]) == ("LICENSED", block, pair, bar, band), q
        assert (round(r["R"]["A"], 4), round(r["R"]["B"], 4)) == rs, q
        assert {k: round(x, 4) for k, x in r["self_pairs"].items()} == sp, q
        assert min(r["R"].values()) >= bar and all(band[0] <= x <= band[1] for x in r["self_pairs"].values()), q
        for number in rs:
            assert f"{number:.4f}" in text, (q, number)
    assert v["P1"] == {"fails": [], "n_fail": 0, "staged_timed": 240, "staged_validations": 20, "verdict": "HELD"}
    p3 = v["P3"]
    assert p3["verdict"] == "HELD" and len(p3["cells"]) == 20 and all(c["held"] for c in p3["cells"].values())
    assert max(c["over_stock"] for c in p3["cells"].values()) == 86_040_576
    assert {c["device_bytes"] for c in p3["cells"].values()} == {84_934_656}
    assert all(c["bound"] == c["stock_peak"] + c["device_bytes"] + 16_777_216 for c in p3["cells"].values())
    assert min(c["bound"] - c["peak"] for c in p3["cells"].values()) == 15_671_296
    rep = v["reporting"]
    assert rep["P1d"]["identical"] is True
    assert rep["host"]["cpu_loop_mops"] == 23.24 and rep["host"]["os_cpu_count"] == 48
    assert rep["host"]["nvidia_smi"]["lines"] == ["NVIDIA GeForce RTX 5090, 615.71.09, 4, 4, 16, 16, 32607 MiB"]
    assert rep["slots"] == {a: {"device_bytes": [84_934_656], "host_bytes": [84_934_656]} for a in STAGES}
    for a in STAGES:
        s = rep["staging"][a]
        assert (s["staged"], s["gathered"], s["copies"], s["bytes"], s["experts"]) == (
            6912, 6912, 27648, 444_632_924_160, 167_520)
        assert s["early"] == (6912 if a == "early" else 0)
    assert not any(rep["staging"]["stock"].values())
    for number in ("1.2197", "1.2176", "1.9955", "2.0042", "1.2268", "1.2286", "2.0323", "2.0005", "1.0112", "0.9966",
                   "1.0041", "0.9903", "1.0195", "1.0002", "86,040,576", "84,934,656", "16,777,216", "15,671,296",
                   "240", "6,912", "27,648", "444,632,924,160", "167,520", "23.24", "gen 4 x16",
                   "AMD Ryzen Threadripper 3960X", TREE, "0.454", "0.857", "1.311", "8d9b543feb3f016a",
                   "9eaa8f284ad15c46"):
        assert number in text, number


def test_the_first_box_is_untested_on_self_pairs_and_results_shows_its_numbers():
    v = _json(FIRST, "verdict.json")
    text = _results()
    assert v["verdict"] == "VALID" and v["reasons"] == []
    for q in ("Q1", "Q2", "Q1d", "Q2d"):
        r = v[q]
        assert r["verdict"] == "UNTESTED" and r["reason"] == "self-pairs", q
        lo, hi = r["band"]
        assert any(not lo <= x <= hi for x in r["self_pairs"].values()), q
    assert v["P1"]["verdict"] == "HELD" and v["P1"]["staged_timed"] == 240 and v["P1"]["staged_validations"] == 20
    assert v["P3"]["verdict"] == "HELD"
    assert max(c["over_stock"] for c in v["P3"]["cells"].values()) == 86_348_800 and "86,348,800" in text
    walls = v["reporting"]["walls"]
    for c in "AB":
        for b in BLOCKS:
            pairs, arms = walls[f"{c}/{b}"]["pairs"], walls[f"{c}/{b}"]["arms"]
            sp = ", ".join(f"{arms[a]['self_pair']:.4f}" for a in ARMS)
            row = (f"| `{c}` / {b} | {pairs['stock/serial']['R']:.4f} | {pairs['serial/early']['R']:.4f} | {sp} |")
            assert row in text, row
    assert "Intel Core Ultra 9 285K" in text and "gen 5 x16" in text and v["reporting"]["host"]["cpu_loop_mops"] == 45.65


def _walls(run):
    out = {}
    for q in _timed(run):
        out.setdefault((q["case"], q["block"], q["arm"]), {})[q["round"]] = q["wall_ms"]
    return out


def test_the_walls_tables_are_the_receipts():
    """RESULTS' two tables, recomputed from timed.json alone: each arm's median, range and self-pair; each pair's R (the
    median over rounds of the paired ratio) and the medians' ratio."""
    text = _results().replace("**", "")
    w = _walls(READING)
    for c in CASES:
        for b in BLOCKS:
            cells = []
            for a in ARMS:
                x = w[(c, b, a)]
                assert sorted(x) == list(range(12)), (c, b, a)
                vals = list(x.values())
                sp = statistics.median([x[r] for r in range(6, 12)]) / statistics.median([x[r] for r in range(6)])
                cells.append(f"{statistics.median(vals):.1f} ({min(vals):.1f} to {max(vals):.1f}), {sp:.4f}")
            row = f"| `{c}` / {b} | " + " | ".join(cells) + " |"
            assert row in text, row
            prs = []
            for p in PAIRS:
                num, den = p.split("/")
                r = statistics.median(w[(c, b, num)][k] / w[(c, b, den)][k] for k in range(12))
                m = statistics.median(w[(c, b, num)].values()) / statistics.median(w[(c, b, den)].values())
                prs.append(f"{r:.4f}" + f" ({m:.4f})")
            assert all(pr in text for pr in prs), (c, b, prs)


def test_the_arms_ran_as_registered_in_every_timed_request():
    """From timed.json and validation.json themselves: 360 timed requests, each arm switched in as registered and its
    binding checks passed; every stock request staged nothing; every staged request staged and gathered each layer of
    each chunk, made four copies a call and stood down nowhere, early only in `early`; every request's first token and
    last-logits sha256 equal its case's and block's stock validation."""
    val = {(q["case"], q["block"], q["arm"]): q for q in _json(READING, "validation.json")["requests"]}
    assert len(val) == 30
    timed = _timed(READING)
    assert len(timed) == 360
    for q in timed:
        c, b, a = q["case"], q["block"], q["arm"]
        s = q["staging"]
        before = q["before"]
        assert (before["tiers"], before["diet"], before["gpu_only"], before["hooks"]) == (LAYERS, LAYERS, LAYERS, 0)
        if b == "D1":                       # the diet ran: every tier's row-index cache holds this chunk's key
            assert q["after"]["held"] == LAYERS, (c, b, a, q["round"])
        else:                               # the baseline body ran: no tier's cache gained a key
            assert q["after"]["gained"] == 0, (c, b, a, q["round"])
        assert q["switch"]["arm"] == a
        assert not any(s["skipped"].values()), (c, b, a, q["round"])
        if a == "stock":
            assert before["stages"] == before["cold_early"] == 0
            assert (s["gathered"], s["staged"], s["early"], s["copies"]) == (0, 0, 0, 0)
        else:
            calls = LAYERS * CHUNKS[c]
            assert before["stages"] == before["allocated"] == 1
            assert s["staged"] == s["gathered"] == calls and s["copies"] == 4 * calls, (c, b, a, q["round"])
            assert s["early"] == (calls if a == "early" else 0)
        ref = val[(c, b, "stock")]
        assert q["first_token"] == ref["first_token"] and q["logits_sha256"] == ref["logits_sha256"], (c, b, a)
    for (c, b, a), q in val.items():
        ref = val[(c, b, "stock")]
        assert q["routing"]["sha256"] == ref["routing"]["sha256"] and q["logits"] == ref["logits"]
        assert q["tokens"] == ref["tokens"] == val[(c, "D0", "stock")]["tokens"]


def test_the_profiled_pass_is_the_one_results_describes():
    text = _results()
    reqs = {q["arm"]: q for q in _json(READING, "profile.json")["requests"]}
    assert set(reqs) == set(ARMS)
    for a, q in reqs.items():
        t = q["trace"]
        big = [x for x in t["h2d"] if x["bytes"] >= 1 << 20]
        assert len(big) == 192 and sum(x["bytes"] for x in big) == 3_240_787_968, a
        assert f"| `{a}` | {q['wall_ms']:.1f} |" in text, a
        on_compute = [x for x in big if x["stream"] == t["compute_stream"]]
        assert len(on_compute) == (0 if a == "early" else 192), a
        assert {x["name"] for x in big} == {"Memcpy HtoD (Pageable -> Device)" if a == "stock"
                                            else "Memcpy HtoD (Pinned -> Device)"}, a
        assert f"{sum(x['us'] for x in big) / 1000:.1f} ms" in text, a
        assert t["small_waits_us"]["n"] == t["small_waits_us"]["matched"] == 144
        if a != "stock":
            assert len(q["gather_ns"]) == LAYERS
            assert f"{statistics.median(q['gather_ns']) / 1e6:.2f}" in text, a
    side = reqs["early"]["trace"]["side"]
    assert side["n"] == 192 and f"{side['overlap_us'] / 1000:.1f} ms" in text
    assert max(x["trace"]["small_waits_us"]["max"] for x in reqs.values()) < 20.0 and "17.18" in text


def _quotes(*headings):
    text = _results()
    out = []
    for h in headings:
        section = text.split(h, 1)[1].split("\n## ", 1)[0]
        out += re.findall(r'"([^"]+)"', _flat(section))
    return out


def test_every_licence_quote_is_the_registrations_text():
    source = _flat((MRP / "MRP-PREREG.md").read_text())
    quotes = _quotes("## What it licenses", "## Consequence, as registered", "## The first box, `mrp-5090-1`")
    assert len(quotes) >= 14
    for q in quotes:
        assert q in source, q


def test_every_licensed_row_names_this_hosts_cpu_and_link():
    section = _flat(_results().split("## What it licenses", 1)[1].split("\n## ", 1)[0])
    rows = [r for r in section.split("- ") if "LICENSED" in r]
    assert len(rows) == 3
    for row in rows:
        assert "AMD Ryzen Threadripper 3960X" in row and "PCIe gen 4 x16" in row, row


def test_no_claim_row_cites_this_lane():
    """The registration grants none from one host and one placement (a claim row needs a second host's reading)."""
    claims = json.loads((REPO / "docs" / "claims.json").read_text())["claims"]
    assert not [c["id"] for c in claims if ".mrp." in c["id"] or "bench/mrp/" in json.dumps(c)]
    assert "**No claim row and no default change** from one host and one placement" in _flat(
        (MRP / "MRP-PREREG.md").read_text())
