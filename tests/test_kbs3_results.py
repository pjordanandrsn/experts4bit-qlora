# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The repeat of KBS on the commits that go out: its published readings recompute from its receipts (bench/kbs3/receipts, bench/kbs/KBS-PREREG-AMENDMENT-3.md)."""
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
KBS, KBS3 = ROOT / "bench" / "kbs", ROOT / "bench" / "kbs3"
PLAN = KBS / "KBS-PREREG-AMENDMENT-3.md"
BOXES = sorted(p for p in (KBS3 / "receipts").iterdir() if p.is_dir())
DRAWS = ("D-1", "F-1", "F-2", "D-2")
DIGEST = "1e09edbe985b7e1f883adbe843b778dca422c8ffbbb16a1b9843df98cadc42ec"
HOST = {"pci.bus_id", "pcie.link.gen.current", "pcie.link.gen.max", "pcie.link.width.current", "pcie.link.width.max", "power.limit", "clocks.max.sm", "clocks.max.mem", "vbios_version",
        "driver_version", "cpu", "cpu_threads", "host_mem_gib"}
OF_A_DRAW = re.compile(r"draws/[DF]-[12](\.first)?\.json")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module", params=BOXES, ids=lambda p: p.name)
def box(request):
    return request.param


@pytest.fixture(scope="module")
def red(box):
    """The scorer that this box held."""
    pins, _ = _load("kbs3_of_the_results", KBS3 / "kbs3.py").repeat()
    return pins.load("kbs3_reduce_of_the_results", pins.SCORER_2 if box.name.startswith("kbs-5090-4") else pins.SCORER)


@pytest.fixture(scope="module")
def draws(box, tmp_path_factory):
    out = tmp_path_factory.mktemp("draws")
    for f in (box / "draws").iterdir():
        (out / f.name.removesuffix(".gz")).write_bytes(gzip.decompress(f.read_bytes()) if f.suffix == ".gz" else f.read_bytes())
    (out / "kbr_verdict.json").unlink()
    return out


@pytest.fixture(scope="module")
def verdict(box):
    return json.loads((box / "draws" / "kbr_verdict.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def page():
    return " ".join((KBS / "RESULTS-kbs.md").read_text(encoding="utf-8").split())


def test_the_receipts_give_the_box_s_verdict_again(red, box, draws, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["kbr_reduce.py", "score", str(draws), f"--plan={PLAN}"])
    red.main()
    assert (draws / "kbr_verdict.json").read_bytes() == (box / "draws" / "kbr_verdict.json").read_bytes()


def test_the_digests_are_the_files(box):
    lines = {n: dict(reversed(x.split("  ")) for x in (box / n).read_text().splitlines()) for n in ("SHA256SUMS", "STORE-ONLY.sha256")}
    here = {p.relative_to(box).as_posix(): p.read_bytes() for p in box.rglob("*") if p.is_file()}
    for name in ("README.md", *lines):
        here.pop(name)
    assert lines["SHA256SUMS"] == {n: hashlib.sha256(b).hexdigest() for n, b in here.items()}
    store = lines["STORE-ONLY.sha256"]
    logs = {n for n in store if n.endswith(".log")}
    assert logs and not logs & here.keys()
    changed = {n for n, sha in store.items() if n not in logs and hashlib.sha256(gzip.decompress(here[n + ".gz"])).hexdigest() != sha}
    assert changed == {n for n in store if OF_A_DRAW.fullmatch(n)}          # what is only packed is the box's own bytes
    for n in changed:
        assert json.loads(gzip.decompress(here[n + ".gz"]))["env"]["host"].keys() == HOST


def test_the_box_ran_this_plan_and_the_commits_that_go_out(red, box, draws, verdict):
    host, said = json.loads((box / "draws" / "box.json").read_text()), json.loads((box / "plan.json").read_text())
    assert host["plan_sha256"] == said["blob_sha256"] == hashlib.sha256(PLAN.read_bytes()).hexdigest()
    for tag in verdict["draws"]:
        doc = json.loads((draws / f"{tag}.json").read_text())
        assert {k: v for k, v in doc["env"]["commits"].items() if v} == {"experts4bit-qlora": red.E4B_SHA, "grouped-nf4-gemm": red.GNF4_SHA}
        assert doc["arm_hook"]["record"]["own"]["asked"] == dict.fromkeys(red.VARIABLES)
    assert (box / "draws" / "draws-started.txt").read_text().split() == list(DRAWS)
    versions = (box / "versions.txt").read_text()
    assert "torch==2.14.1" in versions and "triton==3.7.1" in versions


def test_every_count_of_the_plan_held_and_the_medians_are_the_steps(red, draws, verdict):
    for tag, said in verdict["draws"].items():
        own = red.own(json.loads((draws / f"{tag}.json").read_text()))
        assert len(own["counts"]) == 60
        for i, (got, rows) in enumerate(zip(own["counts"], own["rows"], strict=True)):
            want = red.expected(tag[0], rows, True)
            served = got["one upload"]["built"] + got["one upload"]["found"]
            assert served == want["one upload"]["served"] == got["one upload"]["auto"] and got["one upload"]["not_served"] == 0 and got["one upload"]["backward"] == 384
            assert all(got[k] == want[k] for k in ("one write", "kept tensors", "optimizer")) and got["fell back"] == {}
            assert i < 10 or all(p["prebound"] > 0 for p in got["bound"].values())
        assert statistics.median(own["step_ms"][10:]) == said["ms_a_step"]


def test_both_sides_are_here_and_the_page_says_what_they_say_together(page):
    assert [p.name for p in BOXES] == ["kbs-5090-3", "kbs-5090-4-r5"]
    three = json.loads((BOXES[1] / "kbs_three.json").read_text(encoding="utf-8"))
    assert three["says"] == "THE RELEASE'S CODE MET THE REQUIREMENT ON TWO MACHINES, ONE OF THE CLASS AND ONE WITH A FASTER PROCESSOR"
    assert three["by_the_plan_alone"] == "THE RELEASE IS NOT CLEARED: ITS CODE HAS NOT MET THE REQUIREMENT ON TWO MACHINES OF THE CLASS"
    part = page.split("## The repeat on the commits that go out")[1].split("## Limits")[0]
    assert "**The code that goes out met the requirement on two machines, one of the class and one with a faster processor.** By the first plan alone it is not established" in part
    f, d = ([three[k]["second"][n] for k in ("one", "two")] for n in ("F_ms", "D_ms"))
    assert "**Every written prediction held:**" in part and all(1700 < x < 1880 for x in f[0]) and max(f[1]) < 1880 and all(0.77 < a / b < 0.83 for a in f[0] for b in d[0])
    assert all(abs(three[k]["second"]["peak_bytes"] - three[k]["first"]["peak_bytes"]) < 1e6 and three[k]["one_gradient_digest_on_both"] for k in ("one", "two"))
    for pin in three["one"]["second"]["commits"].values():
        assert pin in part
    for words in ("**No gain or loss between the two codes is read from the times.**", "not for a 24 GB card either", "Five attempts at the second machine were no start."):
        assert words in part, words


def test_the_verdict_and_what_the_page_says_of_it(box, verdict, page):
    """The table's row, the checks and the digest are this box's."""
    d, core = verdict["draws"], json.loads((box / "kbs_host.json").read_text())
    f, base = ([d[f"{a}-{i}"]["ms_a_step"] for i in (1, 2)] for a in "FD")
    ratio = verdict["F_over_D"]
    assert core["run"] == box.name and core["core_at_the_door_mops"] == verdict["host"]["single_thread_mops"]
    assert core["of_the_class"] or box.name.startswith("kbs-5090-4")
    assert (f"| {core['core_at_the_start_mops']:.2f} / {core['core_at_the_door_mops']:.2f} Mops | {f[0]:.1f}, {f[1]:.1f} | {base[0]:.1f}, {base[1]:.1f} | {min(ratio):.3f} to {max(ratio):.3f} |") in page
    assert verdict["void"] == verdict["did_not_fit"] == {} and list(verdict["repeated"]) == []
    met = max(f) < 1925 and all(max(x["peaks_allocated_bytes"].values()) < 24e9 for x in d.values()) and abs(verdict["held_out_F_minus_D"]) <= 0.005
    assert met == (verdict["verdict"] == "THE REGISTERED REQUIREMENT IS MET ON THIS CONFIGURATION") == (verdict["established"] == [])
    peak = max(n for x in d.values() for n in x["peaks_allocated_bytes"].values())
    assert f"{peak:,} bytes" in page and f"{verdict['held_out_F_minus_D']:+.4f}" in page
    for g in verdict["gradients"].values():
        assert (g["verdict"], g["expected"], g["same_bytes"], g["byte_for_byte"]) == ("PASS", 576, 576, True) and set(g["gradients_sha256"].values()) == {DIGEST}
