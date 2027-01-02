# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The published reading of the fp32 box (bench/fullpass/RESULTS-wholeruns-fp32.md) comes out of its receipts again."""
import gzip
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLANS = ROOT / "bench" / "fullpass"
BOX = PLANS / "receipts" / "whole-exact-5090-1-r1"
RUNS = ("again", "other", "planted")
STOOD_OUT, EXPERT = "model.layers.4.mlp.experts.gate_up_lora_A", 16


@pytest.fixture(scope="module")
def tables():
    return {what: json.loads(gzip.decompress((BOX / f"exact-{what}.json.gz").read_bytes())) for what in RUNS}


@pytest.fixture(scope="module")
def box():
    return json.loads((BOX / "exact.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def page():
    return (PLANS / "RESULTS-wholeruns-fp32.md").read_text(encoding="utf-8")


def rows(page, head):
    """The cells of the table whose first line starts with ``head``."""
    lines = page.splitlines()
    at = next(n for n, x in enumerate(lines) if x.startswith(f"| {head}"))
    end = next(n for n in range(at, len(lines)) if not lines[n].startswith("|"))
    return [[c.strip() for c in x.strip("|").split("|")] for x in lines[at + 2:end]]


def near(a, b):
    """The same, but for the last digits of a mean, which differ between Python versions."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(near(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(near, a, b))
    return a == pytest.approx(b, rel=1e-12) if isinstance(a, float) else a == b


def test_the_receipts_give_the_box_s_verdict_again(tables, box, tmp_path):
    spec = importlib.util.spec_from_file_location("whole_exact_of_the_results", ROOT / "bench" / "wholeruns" / "whole_exact.py")
    exact = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exact)
    for what, doc in tables.items():
        (tmp_path / f"exact-{what}.json").write_text(json.dumps(doc), encoding="utf-8")
    assert box["verdict"] == "ROUNDING" and box["why"] == [] and near(json.loads(json.dumps(exact.read(tmp_path))), box)


def test_the_page_s_distances_are_the_box_s(box, page):
    cells = rows(page, "distance from fp32, fast path / plain loop")
    assert len(cells) == 6
    for n, what in enumerate(RUNS):
        run = box["runs"][what]
        for cell, got in zip(cells, run["judged"].values(), strict=False):
            assert cell[2 + n] == f"{got['fast']:.4f} / {got['plain']:.4f}" and cell[1] == f"{got['most']:g} times" and got["fast"] < got["plain"]
        assert cells[5][2 + n] == f"{run['adapters']:,}"
    assert ", ".join(str(box["runs"][w]["without a token"]) for w in RUNS[:2]) + f" and {box['runs']['planted']['without a token']} adapters" in page
    assert box["planted"]["seen"] and f"at {box['planted']['reads']:.4f}" in page


def test_the_one_that_stood_out_has_the_same_error_and_a_smaller_gradient(tables, page):
    sizes = []
    for cell, what in zip(rows(page, "the same rows"), ("again", "planted"), strict=True):
        got, tokens = {k: v[EXPERT] for k, v in tables[what]["table"][STOOD_OUT].items()}, tables[what]["tokens"]["4"][EXPERT]
        assert cell[1:] == [str(tokens), f"{got['size']:.5f}", f"{got['plain']:.4f}", f"{got['plain'] * got['size']:.5f}", f"{got['apart']:.4f}"]
        assert f"{got['fast'] * got['size']:.5f}" in ("0.00004", "0.00005")
        sizes.append(got["size"])
    assert 6.5 < sizes[1] / sizes[0] < 7.5


def test_of_the_predictions_only_the_first_held(tables, box):
    beyond = [f"{name}[{i}]" for doc in tables.values() for name, t in doc["table"].items() for i, x in enumerate(t["apart"]) if x and x > .03]
    assert beyond == [box["planted"]["at"]]


def test_the_box_read_the_registered_plan_and_these_commits(page):
    said, proof = (json.loads((BOX / n).read_text(encoding="utf-8")) for n in ("registration.json", "proof.json"))
    assert said["blob_sha256"] == hashlib.sha256((PLANS / "WHOLERUNS-PREREG.md").read_bytes()).hexdigest() and said["commit"] in (BOX / "README.md").read_text(encoding="utf-8")
    assert said["package_tree"] in page
    for name, p in proof.items():
        assert f"{name} {p['version']} at `{p['commit'][:12]}`" in page


def test_the_digests_are_the_files():
    said = dict(reversed(x.split("  ")) for x in (BOX / "SHA256SUMS").read_text(encoding="utf-8").splitlines())
    assert said == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in BOX.iterdir() if p.name not in ("README.md", "SHA256SUMS")}
    assert not re.search(r"ssh|vast|/root|/Users|instance", "".join(p.read_text(encoding="utf-8") for p in BOX.glob("*.json")))
