# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""KBL's published reading recomputes from its receipts (bench/kbl/receipts/kbl-5090-2)."""
import gzip
import hashlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KBL = ROOT / "bench" / "kbl"
BOX = KBL / "receipts" / "kbl-5090-2"
DRAWS = ("D-1", "D-2", "F-1", "F-2")
MACHINE = {"uuid", "vast_instance_id", "container_host"}


@pytest.fixture(scope="module")
def red():
    """The registered scorer, with the lane files that it loads beside it on the box."""
    paths = [str(KBL), str(ROOT / "bench" / "kml")]
    spec = importlib.util.spec_from_file_location("kbl_reduce_of_the_results", KBL / "kbl_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path[:0] = paths
    try:
        spec.loader.exec_module(mod)
    finally:
        for p in paths:
            sys.path.remove(p)
    return mod


@pytest.fixture(scope="module")
def draws(tmp_path_factory):
    out = tmp_path_factory.mktemp("draws")
    for f in (BOX / "draws").iterdir():
        (out / f.name.removesuffix(".gz")).write_bytes(gzip.decompress(f.read_bytes()) if f.suffix == ".gz" else f.read_bytes())
    (out / "kbl_verdict.json").unlink()
    return out


@pytest.fixture(scope="module")
def verdict():
    return json.loads((BOX / "draws" / "kbl_verdict.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def page():
    return " ".join((KBL / "RESULTS-kbl.md").read_text(encoding="utf-8").split())


def test_the_receipts_give_the_box_s_verdict_again(red, draws, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["kbl_reduce.py", "score", str(draws)])
    red.main()
    assert (draws / "kbl_verdict.json").read_bytes() == (BOX / "draws" / "kbl_verdict.json").read_bytes()


def test_the_digests_are_the_files():
    lines = {n: dict(reversed(x.split("  ")) for x in (BOX / n).read_text().splitlines()) for n in ("SHA256SUMS", "STORE-ONLY.sha256")}
    here = {p.relative_to(BOX).as_posix(): p.read_bytes() for p in BOX.rglob("*") if p.is_file()}
    for name in ("README.md", *lines):
        here.pop(name)
    assert lines["SHA256SUMS"] == {n: hashlib.sha256(b).hexdigest() for n, b in here.items()}
    # what is only packed is the box's own bytes; the four draws are not, for their machine is taken out
    logs = {f"draws/{t}.log" for t in (*DRAWS, "gate-D", "gate-D-again", "gate-F")}
    assert logs <= lines["STORE-ONLY.sha256"].keys() and not logs & here.keys() and (len(here), len(lines["STORE-ONLY.sha256"])) == (34, 20)
    same = {n for n, sha in lines["STORE-ONLY.sha256"].items() if n not in logs and hashlib.sha256(gzip.decompress(here[n + ".gz"])).hexdigest() == sha}
    changed = lines["STORE-ONLY.sha256"].keys() - same - logs
    assert len(same) == 9 and changed == {f"draws/{t}.json" for t in DRAWS}
    for n in changed:
        assert not MACHINE & json.loads(gzip.decompress(here[n + ".gz"]))["env"]["host"].keys()


def test_the_box_ran_the_registered_plan_on_one_package_tree(verdict, draws, page):
    box, plan = json.loads((BOX / "draws" / "box.json").read_text()), hashlib.sha256((KBL / "KBL-PREREG-AMENDMENT-2.md").read_bytes()).hexdigest()
    said = json.loads((BOX / "registration.json").read_text())
    assert box["plan_sha256"] == said["blob_sha256"] == plan and said["package_tree"] in page and verdict["repeated"] == verdict["void"] == {}
    assert not (KBL / "receipts" / "kbl-5090-1").exists() and "`kbl-5090-1`, is not cited" in page
    pins = {json.dumps(json.loads((draws / f"{t}.json").read_text())["env"]["commits"], sort_keys=True) for t in DRAWS}
    assert len(pins) == 1 and "3853852221d415bd6d110062f1872e07eedec969" in pins.pop()


def test_the_page_says_what_was_read(verdict, page):
    d, f = verdict["draws"], verdict["reading"]["F"]
    for arm in "DF":
        one, two = d[f"{arm}-1"], d[f"{arm}-2"]
        memory = [{x["peak_allocated_gb"], x["peak_reserved_gb"], x["whole_card_estimate_gb"], *x["longest_micro_batch_peaks_gb"]} for x in (one, two)]
        assert memory[0] == memory[1]
        assert f"| {one['s_per_step']:.4f}, {two['s_per_step']:.4f} |" in page
        assert (f"| {one['peak_allocated_gb']:.2f} GB | {max(one['longest_micro_batch_peaks_gb']):.2f} GB | {one['peak_reserved_gb']:.2f} GB | {one['whole_card_estimate_gb']:.2f} GB |"
                in page)
        gap = two["s_per_step"] - one["s_per_step"]
        assert gap > 0.013 and f"{gap:.3f} s in {arm}" in page
    assert len(f["over_D"]) == 4 and f"| {', '.join(f'{x:.4f}' for x in f['over_D'])} |" in page
    assert 0.16 < 1 - max(f["over_D"]) and round(1 - min(f["over_D"]), 2) == 0.18 and "takes 16 to 18 % off a step" in page
    assert f["a_gain_over_D"] and not f["both_medians_at_or_below_1.975_s"] and verdict["goal"].startswith("NOT MET") and "**it stays not met**" in page
    gains = [d[a]["s_per_step"] - d[b]["s_per_step"] for a in ("D-1", "D-2") for b in ("F-1", "F-2")]
    assert f"{min(gains):.2f} to {max(gains):.2f} s" in page and f"moved by {verdict['held_out_minus_D']['F']:.4f}" in page
    for g in verdict["gradients"].values():
        assert (g["verdict"], g["expected"], g["same_bytes"], g["slices"]) == ("PASS", 576, 576, {"compared": 24576, "not_exercised": 2904})
    assert 24576 - 2904 == 21672 and "Of the 24,576 expert slices compared, 2,904 were zero in both arms" in page and "the other 21,672" in page
    for half in ("short", "long"):
        x = verdict["by_length"]["F"][half]
        batch, layer = x["ms_saved_a_micro_batch"], x["ms_saved_a_kept_pass"]
        assert f"| {x['positions']} | {x['layers_kept']} | {min(batch):.0f} to {max(batch):.0f} ms | {min(layer):.1f} to {max(layer):.1f} ms |" in page
    assert f"{verdict['by_length']['F']['share_of_passes_kept']:.0%}" == "73%" and "73 % of the layer passes" in page


def test_the_page_names_the_second_setting_of_the_arm(draws, page):
    asked = {t: json.loads((draws / f"{t}.json").read_text(encoding="utf-8"))["arm_hook"]["record"]["asked"]["NF4_QLORA_COMPACT_DELTA"] for t in DRAWS}
    assert asked == {"D-1": None, "D-2": None, "F-1": "1", "F-2": "1"}
    assert "| F: `keep_layers_under_gb=24.0` and `NF4_QLORA_COMPACT_DELTA=1` |" in page and "Every process of F ran with `NF4_QLORA_COMPACT_DELTA=1`" in page
    assert "- Not tested: `keep_layers_under_gb` without `NF4_QLORA_COMPACT_DELTA=1`" in page


def test_the_later_draws_and_the_pauses(draws, page):
    def of(tag):
        h = json.loads((draws / f"{tag}.json").read_text())["arm_hook"]["record"]
        return h, [m["card_ms"][:4] for m in h["micro_batches"]]
    pauses, apart = {}, {}
    for arm in "DF":
        (h1, one), (h2, two) = of(f"{arm}-1"), of(f"{arm}-2")
        apart[arm] = (h2["edges"][10]["t"] - h1["edges"][10]["t"]) / 60
        shift = statistics.median(b - a for x, y in zip(one[10:57], two[10:57]) for a, b in zip(x, y))
        first = statistics.median(b - a for x, y in zip(one[:10], two[:10]) for a, b in zip(x, y))
        assert 4.5 < shift < 5.5 and first > 2                                                        # "about 5 ms in a typical micro-batch, from the first steps on"
        for mine, other, sign, tag in ((one, two, 1, f"{arm}-1"), (two, one, -1, f"{arm}-2")):
            pauses[tag] = [(i + 1, a - b + sign * shift) for i in range(1, 57) for a, b in zip(mine[i], other[i]) if a - b + sign * shift > 60]
    assert round(apart["F"]) == 6 and round(apart["D"]) == 18
    for tag in ("F-1", "F-2"):
        at = [s for s, _ in pauses[tag]]
        assert len(at) == 6 and sum(s > 10 for s in at) == 5 and {b - a for a, b in zip(at, at[1:])} <= {7, 8, 9, 10} and all(170 < ms < 220 for _, ms in pauses[tag])
    assert "about 5 ms in a typical micro-batch" in page and "some 0.2 s every 7 to 10 steps" in page
    assert [s for s, _ in pauses["D-1"]] == [17] and 500 < pauses["D-1"][0][1] < 580 and pauses["D-2"] == [] and "D-1 has one pause of about 0.5 s and D-2 none" in page
    assert "five in each F draw and D-1's lie in the steps that are read, 11 to 60" in page
    longest = of("F-1")[0]["longest_micro_batch"]
    assert longest["kept"] == [[1510, 8], [1510, 0]] and longest["longest_in_the_timed_steps"]["slots"] == 1130 and "8 layers as the first of a step and none later" in page


def test_what_was_the_same_in_the_later_draws(verdict, draws, page):
    d, warm = verdict["draws"], {}
    for tag in DRAWS:
        edges = json.loads((draws / f"{tag}.json").read_text())["arm_hook"]["record"]["edges"]
        rows = [x.split(" | ")[0].replace(",", " ").split() for x in (draws / f"gpuclk-{tag}.txt").read_text().splitlines()]
        warm[tag] = statistics.median(int(x[3]) for x in rows if edges[10]["t"] <= int(x[0]) <= edges[57]["t"])
    assert set(warm.values()) == {60} and {x["clock_mhz"] for x in d.values()} == {2902} and "(2,902 MHz)" in page and "median temperature over steps 11 to 57 (60 °C)" in page
    assert all(d[f"{a}-2"]["host_load_median"] <= d[f"{a}-1"]["host_load_median"] for a in "DF")
