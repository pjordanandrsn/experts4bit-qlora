# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""KML's published reading recomputes from its receipts (bench/kml/receipts/kml-5090-1)."""
import gzip
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

KML = Path(__file__).resolve().parents[1] / "bench" / "kml"
BOX = KML / "receipts" / "kml-5090-1"


@pytest.fixture(scope="module")
def red():
    spec = importlib.util.spec_from_file_location("kml_reduce_of_the_results", KML / "kml_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(KML))                           # it loads the gate's file, which lies beside it
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(KML))
    return mod


@pytest.fixture(scope="module")
def draws(tmp_path_factory):
    out = tmp_path_factory.mktemp("draws")
    for f in (BOX / "draws").iterdir():
        (out / f.name.removesuffix(".gz")).write_bytes(gzip.decompress(f.read_bytes()) if f.suffix == ".gz" else f.read_bytes())
    (out / "kml_verdict.json").unlink()
    return out


@pytest.fixture(scope="module")
def verdict():
    return json.loads((BOX / "draws" / "kml_verdict.json").read_text(encoding="utf-8"))


def test_the_receipts_give_the_box_s_verdict_again(red, draws, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["kml_reduce.py", "score", str(draws)])
    red.main()
    assert (draws / "kml_verdict.json").read_bytes() == (BOX / "draws" / "kml_verdict.json").read_bytes()


def test_the_digests_are_the_files():
    lines = {n: dict(reversed(x.split("  ")) for x in (BOX / n).read_text().splitlines()) for n in ("SHA256SUMS", "STORE-ONLY.sha256")}
    here = {p.relative_to(BOX).as_posix(): p.read_bytes() for p in BOX.rglob("*") if p.is_file()}
    for name in ("README.md", *lines):
        here.pop(name)
    assert lines["SHA256SUMS"] == {n: hashlib.sha256(b).hexdigest() for n, b in here.items()}
    # what is only packed is the box's own bytes; the ten draws are not, for their machine is taken out
    same = {n for n, sha in lines["STORE-ONLY.sha256"].items() if hashlib.sha256(gzip.decompress(here[n + ".gz"])).hexdigest() == sha}
    changed = lines["STORE-ONLY.sha256"].keys() - same
    assert len(same) == 21 and changed == {f"draws/{t}.json" for t in ("D-1", "D-2", "C-1", "C-2", "M24-1", "M24-2", "M48-1", "W16-1", "W16-2", "W32-1")}
    for n in changed:
        assert not {"uuid", "vast_instance_id", "container_host"} & json.loads(gzip.decompress(here[n + ".gz"]))["env"]["host"].keys()


def test_the_box_ran_the_registered_plan(verdict):
    box = json.loads((BOX / "draws" / "box.json").read_text())
    assert box["plan_sha256"] == hashlib.sha256((KML / "KML-PREREG.md").read_bytes()).hexdigest() and verdict["repeated"] == {}
    told = json.loads((BOX / "registration.json").read_text())
    assert (told["path"], told["blob_sha256"]) == ("bench/kml/KML-PREREG.md", box["plan_sha256"]) and told["commit"] in (BOX / "README.md").read_text(encoding="utf-8")


def test_the_page_says_what_was_read(verdict):
    page = " ".join((KML / "RESULTS-kml.md").read_text(encoding="utf-8").split())
    arms, price, memory = verdict["arms"], verdict["price"], verdict["memory"]

    def span(xs, form):
        return f"{min(xs):{form}} to {max(xs):{form}}"
    for a in ("D", "C", "M24", "W16"):
        assert f"{arms[a + '-1']['s_per_step']:.4f}, {arms[a + '-2']['s_per_step']:.4f} |" in page
    for a, sizes in (("M24", "0.918 to 0.925"), ("W16", "0.889 to 0.894")):
        assert span(verdict["speed"][a]["over_D"], ".3f") == sizes and f"| {sizes} | {arms[a + '-1']['peak_allocated_gb']:.2f} GB | {verdict['speed'][a]['verdict']}" in page
        assert f"{span(price[a]['ms_a_layer_pass'], '.2f')} |" in page and f"| {memory[a]['kb_a_position_a_layer']} |" in page
        assert f"{span(price[a]['ms_a_step_for_a_gb'], '.0f')} |" in page and verdict["held_out"][a]["ok"]
    assert span(verdict["speed"]["C over D"], ".3f") == "0.987 to 0.996" and "0.987 to 0.996" in page
    for a, free in (("M48", "595.69 MiB (M48)"), ("W32", "539.69 MiB (W32)")):
        said = arms[a + "-1"]["longest_out_of_memory"]
        assert f"{arms[a + '-1']['s_per_step']:.4f}, one draw | not read | {arms[a + '-1']['peak_allocated_gb']:.2f} GB | DOES NOT FIT" in page
        assert "allocate 876.00 MiB" in said and f"of which {free.split(' (')[0]} is free" in said and free in page and verdict["speed"][a]["over_D"] is None
    short, long = (price["W16"]["by_length"][k] for k in ("short", "long"))
    assert f"({span(short, '.1f')} ms) as in a long one ({span(long, '.1f')} ms)" in page
    assert len(verdict["gradients"]) == 6 and all((g["expected"], g["same_bytes"], g["verdict"]) == (576, 576, "PASS") for g in verdict["gradients"].values())
    seen = {(g["slices"]["compared"], g["slices"]["not_exercised"]) for g in verdict["gradients"].values()}
    assert seen == {(24576, 2732)} and "21,844 of the 24,576" in page and "the other 2,732" in page
    assert not any(c["meets_the_goal"] for c in verdict["curve"]) and verdict["budgets"]["smaller"]["better"] == "whole layers" and not verdict["budgets"]["larger"]["read"]


def test_where_the_two_large_arms_ended(draws):
    for a in ("M48-1", "W32-1"):
        h = json.loads((draws / f"{a}.json").read_text())["arm_hook"]["record"]
        assert max(p for b in h["micro_batches"] for p in b["positions"]) == 1130
        assert h["longest_micro_batch"]["slots"] == 1510 and len(h["longest_micro_batch"]["passes"]) == 1       # the second one, with gradients held, failed
