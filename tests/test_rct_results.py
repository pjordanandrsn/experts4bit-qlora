# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""RCT's published reading recomputes from its receipts (bench/rct/receipts/rct-h100-1)."""

import gzip
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.rct import rct_reduce as R
from bench.sapi import sapi_run

RCT = Path(R.__file__).parent
BOX = RCT / "receipts" / "rct-h100-1"
load = lambda name: json.loads((BOX / name).read_text())  # noqa: E731


@pytest.fixture
def evidence(tmp_path):
    (tmp_path / "passes").mkdir()
    for name in ("launch.json", "train-sql.json"):
        (tmp_path / name).write_bytes((BOX / name).read_bytes())
    (tmp_path / "passes" / "cut-raw-sql.json").write_bytes(gzip.decompress((BOX / "passes" / "cut-raw-sql.json.gz").read_bytes()))
    return tmp_path


def left_to_right(xs):
    """``sum`` as the box's Python 3.11 did it. From 3.12 it also carries the rounding error, which moves last digits."""
    total = 0
    for x in xs:
        total += x
    return total


def page():
    return " ".join((RCT / "RESULTS-rct.md").read_text().split())


def test_the_digests_are_the_files():
    read = lambda name: dict(reversed(x.split("  ")) for x in (BOX / name).read_text().splitlines())  # noqa: E731
    sums, store = read("SHA256SUMS"), read("STORE-ONLY.sha256")
    here = {p.relative_to(BOX).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in BOX.rglob("*") if p.is_file()}
    for name in ("README.md", "SHA256SUMS", "STORE-ONLY.sha256"):
        here.pop(name)
    assert {"launch.json", "verdict.json", "registration.json", "train-sql.json"} <= here.keys() and sums == {**here, **store}
    answers = gzip.decompress((BOX / "passes" / "cut-raw-sql.json.gz").read_bytes())
    assert store == {"passes/cut-raw-sql.json": hashlib.sha256(answers).hexdigest()}


def test_the_box_ran_the_registered_commit():
    launch, told, files = load("launch.json"), load("registration.json"), load("snapshot_hashes_cut.json")
    assert launch["head"] == told["commit"] and told["package_tree"] == launch["tree"] == R.PINS["tree"]
    assert told["path"] == "bench/rct/RCT-PREREG.md" and files["revision"] == R.PINS["revision"]
    assert hashlib.sha256((RCT / "RCT-PREREG.md").read_bytes()).hexdigest() == told["blob_sha256"]      # as the box read it
    weights = [n for n in files["files"] if n.endswith(".safetensors")]
    assert f"All {len(files['files'])} files the box downloaded, the {len(weights)} weight files included" in page()


def test_the_verdict_recomputes_byte_for_byte(evidence, monkeypatch):
    for module in (R, R.base, R.nmoe):
        monkeypatch.setattr(module, "sum", left_to_right, raising=False)
    sapi_run.write(evidence / "verdict.json", R.reduce_dir(evidence))
    assert (evidence / "verdict.json").read_bytes() == (BOX / "verdict.json").read_bytes()


def test_the_page_states_what_the_receipts_say(evidence):
    text, doc = page(), load("verdict.json")
    d, full = doc["tasks"]["sql"], R.reference("sql")[0]
    whole = R.fall(full)
    assert (RCT / "RESULTS-rct.md").read_text().splitlines()[0].endswith(f"({doc['verdict']})") and f"**Verdict: {doc['verdict']}.**" in text
    assert f"| right of 800 | {d['full_right']} ({d['full_right'] / 8:.1f}%) | {d['right']} ({d['right'] / 8:.1f}%) | at least {d['full_right'] - R.LOST} | met |" in text
    assert d["lost"] <= R.LOST and d["learned"] < R.LEARNED and not d["ok"]
    assert (f"| {whole:.3f} | {R.fall(load('train-sql.json')):.3f} ({d['learned']:.0%}) | at least {R.LEARNED * whole:.3f} ({R.LEARNED:.0%}) | **missed** |") in text
    assert f"the cut has {d['lost']} fewer right, {100 * d['loss']:.1f} points, paired standard error {100 * d['se']:.1f}" in text
    rows = {r["id"]: r["ok"] for r in json.loads((evidence / "passes" / "cut-raw-sql.json").read_text())["rows"]}
    diff = [rows[r["id"]] - r["ok"] for r in R.reference("sql")[1]["rows"]]
    assert f"{diff.count(1)} items were won and {diff.count(-1)} lost" in text
    m = d["memory"]
    assert f"peaked at {m['allocated'] / 1e9:.2f} GB allocated and {m['reserved'] / 1e9:.2f} GB reserved" in text
    assert f"The limit was {m['cap'] / 1e9:.2f} GB ({m['cap'] / 2**30} GiB)" in text


def test_the_page_states_the_curves():
    text, cut, full = page(), load("train-sql.json"), R.reference("sql")[0]
    for name, doc in (("whole model", full), ("cut", cut)):
        cells = [doc["untrained_validation"], *(doc["validation"][str(k)] for k in (50, 100, 150, 200))]
        assert f"| {name} | " + " | ".join(f"{x:.3f}" for x in cells) + " |" in text
    end = min(full["validation"].values())
    assert f"had to end at {cut['untrained_validation'] - R.LEARNED * R.fall(full):.3f} or lower. The whole model itself ended at {end:.3f}" in text
    assert f"would have been read as {(cut['untrained_validation'] - end) / R.fall(full):.0%}" in text
    a, b = full["steps"], cut["steps"]
    assert all(x["lr"] == y["lr"] and x["micro_count"] == y["micro_count"] and x["clipped"] and y["clipped"] for x, y in zip(a, b, strict=True))
    norm = [s["grad_norm"] for s in b]
    assert (f"From step 21 to 93 the median gradient norm was {statistics.median(s['grad_norm'] for s in a[20:93]):.1f} for the whole model and {statistics.median(norm[20:93]):.1f} for the cut, "
            f"the largest {max(s['grad_norm'] for s in a[20:93]):.1f} and {max(norm[20:93]):.1f}") in text
    assert f"At step 94 the cut's norm rose from {norm[92]:.1f} to {norm[93]:.0f}" in text
    assert f"Its training loss reached {b[99]['loss']:.2f} at step 100" in text and b[99]["loss"] == max(s["loss"] for s in b)
    assert f"its norm peaked at {max(norm):,.0f} at step {norm.index(max(norm)) + 1}" in text
    assert f"stayed at or below {max(s['grad_norm'] for s in a[20:])} after step 20" in text
    late = [statistics.mean(s["loss"] for s in x[140:]) for x in (b, a)]
    assert f"In the last 60 steps the cut's mean training loss was {late[0]:.3f}, against {late[1]:.3f}" in text


def test_the_loader_reported_nothing_left_out():
    log = (BOX / "sql.log").read_text()
    assert f"quantized experts on 40/40 MoE layers ({R.EXPERTS} experts each)" in log
    assert not re.search(r"skipped \d+ checkpoint|narrowed \d+|unmaterialized|deferred", log)          # the loader's own words for it


def test_the_page_names_the_installed_package():
    """Both trees are named, and they are one. What ``main`` holds later is not this page's business, so it is not read here."""
    text = page()
    assert f"The box installed package tree `{R.PINS['tree']}`" in text and "`main`'s tree at the merge is the same one" in text
    assert set(re.findall(r"`([0-9a-f]{40})`", text)) == {load("registration.json")["package_tree"]} == {R.PINS["tree"]}
