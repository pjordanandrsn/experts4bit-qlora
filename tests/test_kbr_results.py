# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""KBR's published reading recomputes from its receipts (bench/kbr/receipts/kbr-5090-1-r2)."""
import gzip
import hashlib
import importlib.util
import json
import re
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KBR = ROOT / "bench" / "kbr"
BOX = KBR / "receipts" / "kbr-5090-1-r2"
DRAWS = ("D-1", "F-1", "F-2", "D-2")
HOST = {"pci.bus_id", "pcie.link.gen.current", "pcie.link.gen.max", "pcie.link.width.current", "pcie.link.width.max", "power.limit", "clocks.max.sm", "clocks.max.mem", "vbios_version",
        "driver_version", "cpu", "cpu_threads", "host_mem_gib"}


@pytest.fixture(scope="module")
def red():
    spec = importlib.util.spec_from_file_location("kbr_reduce_of_the_results", KBR / "kbr_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def draws(tmp_path_factory):
    out = tmp_path_factory.mktemp("draws")
    for f in (BOX / "draws").iterdir():
        (out / f.name.removesuffix(".gz")).write_bytes(gzip.decompress(f.read_bytes()) if f.suffix == ".gz" else f.read_bytes())
    (out / "kbr_verdict.json").unlink()
    return out


@pytest.fixture(scope="module")
def verdict():
    return json.loads((BOX / "draws" / "kbr_verdict.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def page():
    return " ".join((KBR / "RESULTS-kbr.md").read_text(encoding="utf-8").split())


def test_the_receipts_give_the_box_s_verdict_again(red, draws, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["kbr_reduce.py", "score", str(draws)])
    red.main()
    assert (draws / "kbr_verdict.json").read_bytes() == (BOX / "draws" / "kbr_verdict.json").read_bytes()


def test_the_digests_are_the_files():
    lines = {n: dict(reversed(x.split("  ")) for x in (BOX / n).read_text().splitlines()) for n in ("SHA256SUMS", "STORE-ONLY.sha256")}
    here = {p.relative_to(BOX).as_posix(): p.read_bytes() for p in BOX.rglob("*") if p.is_file()}
    for name in ("README.md", *lines):
        here.pop(name)
    assert lines["SHA256SUMS"] == {n: hashlib.sha256(b).hexdigest() for n, b in here.items()}
    # what is only packed is the box's own bytes; the four draws are not, for their machine is taken out
    store = lines["STORE-ONLY.sha256"]
    logs = {f"draws/{t}.log" for t in (*DRAWS, "gate-D", "gate-D-again", "gate-F")}
    assert logs <= store.keys() and not logs & here.keys() and (len(here), len(store)) == (42, 20)
    same = {n for n, sha in store.items() if n not in logs and hashlib.sha256(gzip.decompress(here[n + ".gz"])).hexdigest() == sha}
    changed = store.keys() - same - logs
    assert len(same) == 9 and changed == {f"draws/{t}.json" for t in DRAWS}
    for n in changed:
        assert json.loads(gzip.decompress(here[n + ".gz"]))["env"]["host"].keys() == HOST


def test_the_box_ran_the_registered_plan_on_the_pins_of_the_page(red, verdict, draws, page):
    box, said = json.loads((BOX / "draws" / "box.json").read_text()), json.loads((BOX / "registration.json").read_text())
    assert box["plan_sha256"] == said["blob_sha256"] == hashlib.sha256((KBR / "KBR-PREREG.md").read_bytes()).hexdigest() and said["package_tree"] in page
    assert not list(KBR.glob("*AMENDMENT*")) and "with no amendment" in page
    pins = {json.dumps(json.loads((draws / f"{t}.json").read_text())["env"]["commits"], sort_keys=True) for t in DRAWS}
    named = set(re.findall(r"\b[0-9a-f]{40}\b", page)) - {said["package_tree"]}
    assert len(pins) == 1 and len(named) == 2 and all(sha in next(iter(pins)) for sha in named)
    runs = [json.loads((draws / f"{t}.json").read_text()) for t in DRAWS]
    assert {(x["profile_warm"], x["profile_steps"], len(x["step_ms"])) for x in runs} == {(57, 3, 60)} and "median of steps 11 to 60, with the profiler on in steps 58 to 60" in page
    assert all(x["arm_hook"]["record"]["own"]["asked"] == dict.fromkeys(red.VARIABLES) for x in runs) and len(red.VARIABLES) == 3 and "The three registered overrides were absent." in page
    assert (BOX / "draws" / "draws-started.txt").read_text().split() == list(DRAWS) and verdict["repeated"] == verdict["void"] == verdict["did_not_fit"] == {}
    versions = (BOX / "versions.txt").read_text()
    assert "torch==2.14.1" in versions and "triton==3.7.1" in versions and "torch 2.14.1 with Triton 3.7.1" in page
    assert box["single_thread_mops"] == 18.56 and 15 <= box["single_thread_mops"] <= 19 and "18.56 at the door" in page


def test_the_answer_is_the_scorer_s_and_the_table_its_figures(verdict, page):
    assert verdict["verdict"] == "THE REGISTERED REQUIREMENT IS MET ON THIS CONFIGURATION" and verdict["established"] == [] and "the registered requirement is met" in page
    d = verdict["draws"]
    for arm in "DF":
        two = [d[f"{arm}-{i}"] for i in (1, 2)]
        def high(what, peak=None):
            return max((x[what] if peak is None else max(x[what][p] for p in peak) / 1e9) for x in two)
        steps = high("peaks_allocated_bytes", ["the 60 steps"])
        longest = high("peaks_allocated_bytes", ["the longest text, first in its step", "the longest text, later in its step"])
        assert f"| {two[0]['ms_a_step']:.1f}, {two[1]['ms_a_step']:.1f} |" in page
        assert f"| {steps:.2f} GB | {longest:.2f} GB | {high('peak_reserved_gb'):.2f} GB | {high('whole_card_estimate_gb'):.2f} GB |" in page
    f, g = d["F-1"]["ms_a_step"], d["F-2"]["ms_a_step"]
    assert f < g < 1925 and f"F's slower draw is {1925 - g:.0f} ms under the bar" in page and f"by {g - f:.0f} ms in F, the later one slower" in page
    assert f"by {d['D-1']['ms_a_step'] - d['D-2']['ms_a_step']:.0f} ms in D, the later one faster" in page
    assert len(verdict["F_over_D"]) == 4 and f"| {', '.join(f'{x:.3f}' for x in verdict['F_over_D'])} |" in page
    assert all(max(x["peaks_allocated_bytes"].values()) < 24e9 for x in d.values())
    assert all(x["launches_left_to_triton_from_step_11"] == {"experts4bit-qlora": 580, "grouped-nf4-gemm": 0} for x in d.values()) and "580 of the trainer's launches" in page and round(580 / 50) == 12


def test_the_page_says_what_it_is_not(page):
    first = page.split("| arm |")[0]
    for words in ("**One machine**", "**Not for a 24 GB card.**", "installed separately, outside the range that torch declares", "**No part's own share.**", "18.49 Mops at the start"):
        assert words in first, words
    assert "**A fast processor was not tested.**" in page


def test_gradients_loss_and_the_kept_layers(verdict, page):
    assert {x for g in verdict["gradients"].values() for x in g["gradients_sha256"].values()} == {"1e09edbe985b7e1f883adbe843b778dca422c8ffbbb16a1b9843df98cadc42ec"}
    for g in verdict["gradients"].values():
        assert (g["verdict"], g["expected"], g["same_bytes"], g["byte_for_byte"], g["slices"]) == ("PASS", 576, 576, True, {"compared": 24576, "not_exercised": 2904})
    assert 24576 - 2904 == 21672 and "Of the 24,576 expert slices compared, 2,904 were zero in both arms" in page and "the other 21,672" in page
    assert f"moved by {verdict['held_out_F_minus_D']:+.4f}" in page and abs(verdict["held_out_F_minus_D"]) <= 0.005
    for half in ("short", "long"):
        x = verdict["by_length"][half]
        batch, layer = x["ms_saved_a_micro_batch"], x["ms_saved_a_kept_pass"]
        assert f"| {x['positions']} | {x['layers_kept']} | {min(batch):.0f} to {max(batch):.0f} ms | {min(layer):.1f} to {max(layer):.1f} ms |" in page
    assert f"{verdict['by_length']['share_of_passes_kept']:.0%}" == "73%" and "73 % of the layer passes" in page


def test_every_count_of_the_plan_held_and_the_medians_are_the_steps(red, draws, verdict, page):
    steps = 0
    for tag in DRAWS:
        doc = json.loads((draws / f"{tag}.json").read_text())
        own = red.own(doc)
        for i, (got, rows) in enumerate(zip(own["counts"], own["rows"], strict=True)):
            want = red.expected(tag[0], rows, True)
            served = got["one upload"]["built"] + got["one upload"]["found"]
            assert served == want["one upload"]["served"] == got["one upload"]["auto"] and got["one upload"]["not_served"] == 0 and got["one upload"]["backward"] == 384
            assert all(got[k] == want[k] for k in ("one write", "kept tensors", "optimizer")) and got["fell back"] == {}
            assert i < 10 or all(p["prebound"] > 0 for p in got["bound"].values())
            steps += 1
        assert statistics.median(own["step_ms"][10:]) == verdict["draws"][tag]["ms_a_step"]
    assert steps == 240 and "In each of the 240 steps every count that the plan names was exact" in page
