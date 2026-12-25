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


# -- the page
def _of(run):
    root = ROOT / "bench" / ("kbr" if run.startswith("kbr") else "kbs") / "receipts" / run
    return json.loads((root / "draws" / "kbr_verdict.json").read_text(encoding="utf-8")), root


ONE, TWO, FIRST = "kbs-5090-1-r1", "kbs-5090-2-r4", "kbr-5090-1-r2"
CORE = {FIRST: (18.49, 18.56), ONE: (18.30, 18.22), TWO: (30.53, 32.66)}


def test_both_sides_are_here_and_the_verdict_line_says_both_sentences(page):
    assert [p.name for p in BOXES] == [ONE, TWO]
    three = json.loads((KBS / "receipts" / TWO / "kbs_three.json").read_text(encoding="utf-8"))
    assert three["says"] == "THE RELEASE'S CODE MET THE REQUIREMENT ON TWO MACHINES, ONE OF THE CLASS AND ONE WITH A FASTER PROCESSOR"
    assert three["by_the_plan_alone"] == "THE RELEASE IS NOT CLEARED: ITS CODE HAS NOT MET THE REQUIREMENT ON TWO MACHINES OF THE CLASS"
    top = page.split("| machine |")[0]
    assert "**Answer. The release's code met the requirement on two machines, one of the class and one with a faster processor.**" in top
    assert "**By the registered plan alone it is not established**" in top
    assert {three[k]["another_card"] for k in ("one", "two")} == {"shown by the cards' own ids"} and "All three machines and cards are different ones, by their own ids." in page
    told = {three[k][m]["run"]: three[k][m] for k in ("one", "two") for m in ("first", "second")}
    assert {r: (x["core_at_the_start_mops"], x["core_at_the_door_mops"]) for r, x in told.items()} == CORE and [told[r]["of_the_class"] for r in (FIRST, ONE, TWO)] == [True, True, False]
    for run, x in told.items():                                             # the comparison on file is the receipts'
        v = _of(run)[0]
        assert [v["draws"][f"{a}-{i}"]["ms_a_step"] for a in "FD" for i in (1, 2)] == x["F_ms"] + x["D_ms"] and v["F_over_D"] == x["F_over_D"]


@pytest.mark.parametrize("run", (FIRST, ONE, TWO))
def test_the_table_is_the_receipts_(page, run):
    v = _of(run)[0]
    d = v["draws"]
    assert v["verdict"] == "THE REGISTERED REQUIREMENT IS MET ON THIS CONFIGURATION" and v["established"] == [] and list(v["repeated"]) == [] and v["void"] == v["did_not_fit"] == {}
    f, base = [d[f"F-{i}"]["ms_a_step"] for i in (1, 2)], [d[f"D-{i}"]["ms_a_step"] for i in (1, 2)]
    ratio = v["F_over_D"]
    assert (f"| {CORE[run][0]:.2f} / {CORE[run][1]:.2f} Mops | {f[0]:.1f}, {f[1]:.1f} | {base[0]:.1f}, {base[1]:.1f} | {min(ratio):.3f} to {max(ratio):.3f} |") in page
    assert max(f) < 1925 and all(max(x["peaks_allocated_bytes"].values()) < 24e9 for x in d.values()) and abs(v["held_out_F_minus_D"]) <= 0.005
    assert v["host"]["single_thread_mops"] == CORE[run][1] and v["host"]["cpu"].replace("AMD ", "").split("-Core")[0].rsplit(" ", 1)[0].removesuffix(" 16") in page


def test_the_checks_and_the_memory_of_both_boxes(page):
    rows = {n: page.split(n)[1].split(" | ")[1:3] for n in ("| held-out loss, F minus D (within 0.005)", "| highest allocated peak", "| D minus F over the kept layer passes, shorter / longer micro-batches")}
    peaks, digests = [], set()
    for i, run in enumerate((ONE, TWO)):
        v = _of(run)[0]
        peak = max(n for x in v["draws"].values() for n in x["peaks_allocated_bytes"].values())
        peaks.append(peak)
        assert rows["| held-out loss, F minus D (within 0.005)"][i].split(" |")[0] == f"{v['held_out_F_minus_D']:+.4f}"
        assert rows["| highest allocated peak"][i].split(" |")[0] == f"{peak:,} bytes"
        half = [v["by_length"][h]["ms_saved_a_kept_pass"] for h in ("short", "long")]
        text = " / ".join(f"{min(x):.1f} ms" if f"{min(x):.1f}" == f"{max(x):.1f}" else f"{min(x):.1f} to {max(x):.1f} ms" for x in half)
        assert rows["| D minus F over the kept layer passes, shorter / longer micro-batches"][i].split(" |")[0] == text
        two = [v["draws"][f"F-{k}"] for k in (1, 2)]
        assert "allocated 23.79 GB, reserved 25.29 GB, and the whole card is estimated at 25.97 GB" in page
        assert (f"{peak / 1e9:.2f}", f"{max(x['peak_reserved_gb'] for x in two):.2f}", f"{max(x['whole_card_estimate_gb'] for x in two):.2f}") in {("23.79", "25.29", "25.97"), ("23.79", "25.28", "25.97")}
        for g in v["gradients"].values():
            assert (g["verdict"], g["expected"], g["same_bytes"], g["byte_for_byte"]) == ("PASS", 576, 576, True)
            digests |= set(g["gradients_sha256"].values())
    first = _of(FIRST)[0]
    digests |= {x for g in first["gradients"].values() for x in g["gradients_sha256"].values()}
    assert digests == {"1e09edbe985b7e1f883adbe843b778dca422c8ffbbb16a1b9843df98cadc42ec"}
    # the written predictions, which the page says held
    top = max(n for x in first["draws"].values() for n in x["peaks_allocated_bytes"].values())
    assert "**Every written prediction held**" in page and all(abs(p - top) < 1e6 for p in peaks)
    f = {run: [_of(run)[0]["draws"][f"F-{k}"]["ms_a_step"] for k in (1, 2)] for run in (ONE, TWO)}
    assert all(1700 < x < 1880 for x in f[ONE]) and max(f[TWO]) < 1880 and all(0.77 < x < 0.83 for x in _of(ONE)[0]["F_over_D"])


def test_the_page_names_the_pins_the_plan_s_rules_and_its_own_limits(red, page):
    assert {red.E4B_SHA, red.GNF4_SHA} <= set(re.findall(r"[0-9a-f]{40}", page))
    for name in ("KBS-PREREG.md", "KBS-PREREG-AMENDMENT-1.md", "KBS-PREREG-AMENDMENT-2.md"):
        assert (KBS / name).is_file()
    assert (KBS / "receipts" / ONE / "draws" / "draws-started.txt").read_text().split() == (KBS / "receipts" / TWO / "draws" / "draws-started.txt").read_text().split() == list(DRAWS)
    for words in ("**The rule was made easier after the first box had run.**", "**Not for a 24 GB card.**", "**The 1.15 s result was measured on the faster host.**", "**No error bar.**", "A second machine of the class is still wanted.",
                  "a search in unrelated work showed four step times of the first box", "the maintainer printed the times of day", "read no step time, median or score until both boxes had ended", "It is no measurement of a single layer.", "outside the range that torch declares", "compared by git and not run again"):
        assert words in page, words
    assert "on two machines of the class" not in page.replace("not on two machines of the class", "")
    for attempt in ("`kbs-5090-1`", "`kbs-5090-2`", "`kbs-5090-2-r1`", "`kbs-5090-2-r2`", "`kbs-5090-2-r3`"):
        assert f"| {attempt} |" in page
