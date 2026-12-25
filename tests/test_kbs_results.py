# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""KBS's published readings recompute from their receipts (bench/kbs/receipts)."""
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
KBS = ROOT / "bench" / "kbs"
BOXES = sorted(p for p in (KBS / "receipts").iterdir() if p.is_dir())
DRAWS = ("D-1", "F-1", "F-2", "D-2")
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
    """The scorer that this box held: the second side's lets a faster core in (KBS-PREREG-AMENDMENT-2.md)."""
    kit = _load("kbs_kit_of_the_results", KBS / "kbs_kit.py")
    return kit.load("kbs_reduce_of_the_results", kit.SCORER_2 if box.name.startswith("kbs-5090-2") else kit.SCORER)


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
    monkeypatch.setattr(sys, "argv", ["kbr_reduce.py", "score", str(draws), f"--plan={KBS / 'KBS-PREREG.md'}"])
    red.main()
    assert (draws / "kbr_verdict.json").read_bytes() == (box / "draws" / "kbr_verdict.json").read_bytes()


def test_the_digests_are_the_files(box):
    lines = {n: dict(reversed(x.split("  ")) for x in (box / n).read_text().splitlines()) for n in ("SHA256SUMS", "STORE-ONLY.sha256")}
    here = {p.relative_to(box).as_posix(): p.read_bytes() for p in box.rglob("*") if p.is_file()}
    for name in ("README.md", *lines):
        here.pop(name)
    assert lines["SHA256SUMS"] == {n: hashlib.sha256(b).hexdigest() for n, b in here.items()}
    # what is only packed is the box's own bytes; the draws are not, for their machine is taken out
    store = lines["STORE-ONLY.sha256"]
    logs = {n for n in store if n.endswith(".log")}
    assert logs and not logs & here.keys()
    changed = {n for n, sha in store.items() if n not in logs and hashlib.sha256(gzip.decompress(here[n + ".gz"])).hexdigest() != sha}
    assert changed == {n for n in store if OF_A_DRAW.fullmatch(n)}
    for n in changed:
        assert json.loads(gzip.decompress(here[n + ".gz"]))["env"]["host"].keys() == HOST


def test_the_box_ran_the_registered_plan_and_the_release_s_commits(red, box, draws, verdict):
    host, said = json.loads((box / "draws" / "box.json").read_text()), json.loads((box / "registration.json").read_text())
    assert host["plan_sha256"] == said["blob_sha256"] == hashlib.sha256((KBS / "KBS-PREREG.md").read_bytes()).hexdigest()
    for tag in verdict["draws"]:
        doc = json.loads((draws / f"{tag}.json").read_text())
        assert {k: v for k, v in doc["env"]["commits"].items() if v} == {"experts4bit-qlora": red.E4B_SHA, "grouped-nf4-gemm": red.GNF4_SHA}
        assert doc["arm_hook"]["record"]["own"]["asked"] == dict.fromkeys(red.VARIABLES)
    versions = (box / "versions.txt").read_text()
    assert "torch==2.14.1" in versions and "triton==3.7.1" in versions


def test_every_count_of_the_plan_held_and_the_medians_are_the_steps(red, draws, verdict):
    for tag, said in verdict["draws"].items():
        doc = json.loads((draws / f"{tag}.json").read_text())
        own = red.own(doc)
        assert len(own["counts"]) == 60
        for i, (got, rows) in enumerate(zip(own["counts"], own["rows"], strict=True)):
            want = red.expected(tag[0], rows, True)
            served = got["one upload"]["built"] + got["one upload"]["found"]
            assert served == want["one upload"]["served"] == got["one upload"]["auto"] and got["one upload"]["not_served"] == 0 and got["one upload"]["backward"] == 384
            assert all(got[k] == want[k] for k in ("one write", "kept tensors", "optimizer")) and got["fell back"] == {}
            assert i < 10 or all(p["prebound"] > 0 for p in got["bound"].values())
        assert statistics.median(own["step_ms"][10:]) == said["ms_a_step"]
