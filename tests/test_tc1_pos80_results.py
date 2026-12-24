# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""TC1 amendment 80's reading (bench/h2h-2026-10-02/tc1/RESULTS-tc1-pos80.md): the verdict, the predictions and every figure on the page are
recomputed from the committed receipt copy with the registered rule, and the box ran the launch commit's own kit files. The page is not finished,
and this file fails, while a blank is left in it. tests/test_tc1_public.py rebuilds the whole report and checks that no file names the host."""
import importlib.util
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TC1 = REPO / "bench" / "h2h-2026-10-02" / "tc1"
PAGE = TC1 / "RESULTS-tc1-pos80.md"
NEWS = REPO / "changelog.d" / "tc1-amendment-80-read.md"
RUN = "UNFILLED"                                                # tc1-5090-pos80, or its one retry id
LAUNCH = "UNFILLED"                                             # amendment 84's merge, which the box launched from
RECEIPT = TC1 / "receipts" / RUN
STAGED = {"tc1_run.sh": "bench/tc1", "tc1_arm.py": "bench/tc1", "tc1_reduce.py": "bench/tc1", "release_proof.py": "bench/tc1", "f15v2.py": "bench/tc1",
          "card_clock.py": "bench/common"}


def reading(receipt):
    """(verdict, evidence, quote, predictions, [(framework, arm, s/step, GPU ms, peak, held-out)]) from a public receipt copy."""
    spec = importlib.util.spec_from_file_location("tc1_reduce_pos80_results", REPO / "bench" / "tc1" / "tc1_reduce.py")
    red = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(red)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "tc1"
        shutil.copytree(receipt / "tc1", d)
        for f in (receipt / "public").iterdir():
            if f.suffix == ".json" or f.name == "summary.txt":
                shutil.copy(f, d / f.name)
        F = red.reduce_dir(str(d))
        rows = [(x["fw"], x["tag"], r.get("s_per_step_median_11plus"), red._pos80_dev(r), r.get("peak_vram_gb"), r.get("eval_loss_final"))
                for x in F[red.POS80_FAM]["rows"] for r in [x.get("r") or {}]]
        return *red.score_pos80(F, str(d)), red.score_pos80_predictions(F, str(d)), rows


def test_no_blank_is_left():
    assert re.fullmatch(r"tc1-5090-pos80(-r1)?", RUN) and re.fullmatch(r"[0-9a-f]{40}", LAUNCH)
    for f in (PAGE, NEWS):
        assert "UNFILLED" not in f.read_text(), f.name


@pytest.mark.skipif(RUN == "UNFILLED", reason="the box has not been read; test_no_blank_is_left fails until it is")
def test_the_page_says_what_the_receipts_say():
    v, ev, q, preds, rows = reading(RECEIPT)
    page, news = PAGE.read_text(), NEWS.read_text()
    assert page.splitlines()[0].endswith(f", {v}") and f"> **Amendment 80 rule: {v}**\n" + "".join(f"> - {x}\n" for x in ev) in page
    assert news.splitlines()[0].startswith(f"### TC1 amendment 80 read: {v} ")
    assert [(m[0], m[1], m[2]) for m in re.findall(r"^\| (P22[56]) \| \*\*(\w+)\*\* \| (.*) \|$", page, re.M)] == [(p, s, e) for p, _, s, e in preds]
    table = [f"| {fw} `{tag}` | {s:.3f} | {dev:.1f} | {peak:.3f} | {held:.5f} |" for fw, tag, s, dev, peak, held in rows] if v != "NOT_READ" else []
    assert re.findall(r"^\| (?:e4b|unsloth) `.*$", page, re.M) == table
    ratios = re.findall(r"\*\*([\d.]+)x\*\*", page)                                      # a ratio is on the page only when the rule quotes one
    assert ratios == ([f"{q['device']:.3f}", f"{q['wall']:.3f}"] if v == "QUOTED" else []) and re.findall(r"([\d.]+)x\b", news) == ratios
    assert v != "QUOTED" or ("Unsloth is ahead" in page) == ("Unsloth is ahead" in news) == (q["device"] < 1) != ("e4b is ahead" in page)
    assert json.loads((RECEIPT / "public" / "box.json").read_text())["cpu"] in page
    assert re.search(r"Total spend:\nUSD \d+\.\d{3}\.\n", page) and re.findall(r"USD|\$|hour", page + news) == ["USD"]              # one total, and no rate


@pytest.mark.skipif(RUN == "UNFILLED", reason="the box has not been read; test_no_blank_is_left fails until it is")
def test_the_box_ran_the_launch_commits_kit():
    """Its staged copies, by the sha256 its receipt lists, are the launch commit's files; that commit carries amendment 84."""
    import hashlib
    sums = dict(reversed(ln.split("  ", 1)) for ln in (RECEIPT / "SHA256SUMS").read_text().splitlines())
    for name, where in {**STAGED, "TC1-PREREG.md": "bench/tc1"}.items():
        got = subprocess.run(["git", "-C", str(REPO), "show", f"{LAUNCH}:{where}/{name}"], capture_output=True)
        assert got.returncode == 0, f"{LAUNCH[:12]} is not readable here (a shallow clone?): {got.stderr.decode()[:200]}"
        if name in STAGED:
            assert sums[f"tc1/{name}"] == hashlib.sha256(got.stdout).hexdigest(), name
        else:
            assert "### Amendment 84 (" in got.stdout.decode()
