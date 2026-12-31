# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""TC1 amendment 80's reading (bench/h2h-2026-10-02/tc1/RESULTS-tc1-pos80.md): the verdict, the predictions and every figure on the page are
recomputed from the committed receipt copy with the registered rule, and the box ran the launch commit's own kit files. The page is not finished,
and this file fails, while a blank is left in it. tests/test_tc1_public.py rebuilds the whole report and checks that no file names the host."""
import importlib.util
import json
import re
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TC1 = REPO / "bench" / "h2h-2026-10-02" / "tc1"
PAGE = TC1 / "RESULTS-tc1-pos80.md"
RUN = "tc1-5090-pos80"                                                # tc1-5090-pos80, or its one retry id
LAUNCH = "0804ea22ad709b06f5ed0a2066cf3f10ea7b0f33"                                             # amendment 84's merge, which the box launched from
RECEIPT = TC1 / "receipts" / RUN
STAGED = {"tc1_run.sh": "bench/tc1", "tc1_arm.py": "bench/tc1", "tc1_reduce.py": "bench/tc1", "release_proof.py": "bench/tc1", "f15v2.py": "bench/tc1",
          "card_clock.py": "bench/common"}


def news():
    """The lane's change note, which release 0.61.0 folded into CHANGELOG.md: from its title to the next heading."""
    text = (REPO / "CHANGELOG.md").read_text()
    start = text.index("### TC1 amendment 80 read: ")
    return text[start:min(i for i in (text.find("\n### ", start), text.find("\n## ", start), len(text)) if i != -1)]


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


def loaded(receipt, fw, tag):
    """(seconds with the SM clock above 1000 MHz, the rule's own median over them; seconds of those with GPU use at 50 % or more, their median clock;
    the other seconds' median clock and median watts), from the arm's two per-second logs."""
    clk, use = ({int(m[1]): m for m in (re.match(p, ln) for ln in (receipt / "tc1" / f"{k}_qwen3pos80_{fw}_{tag}.txt").read_text().splitlines()) if m}
                for k, p in (("gpuclk", r"(\d+) (\d+),"), ("vram", r"(\d+) [\d.]+, ([\d.]+), ([\d.]+)")))
    busy = [t for t in clk if int(clk[t][2]) > 1000]
    on = [t for t in busy if t in use and float(use[t][2]) >= 50]
    off = [t for t in busy if t in use and float(use[t][2]) < 50]

    def mhz(ts):
        return statistics.median(int(clk[t][2]) for t in ts)

    return len(busy), mhz(busy), len(on), mhz(on), mhz(off), statistics.median(float(use[t][3]) for t in off)


def void_table(receipt, rows):
    out, seen = [], {}
    for fw, tag, s, dev, peak, _ in rows:
        seen[fw] = seen.get(fw, 0) + 1
        n, rule, on, clock, idle, _ = loaded(receipt, fw, tag)
        out.append(f"| {fw}, draw {seen[fw]} | {'VALID' if rule >= 2700 else 'VOID'} | {s:.3f} | {dev:.1f} | {peak:.3f} | {rule:.1f} over {n} s "
                   f"| {clock:.0f} over {on} s | {idle:.0f} |")
    return out


def test_no_blank_is_left():
    assert re.fullmatch(r"tc1-5090-pos80(-r1)?", RUN) and re.fullmatch(r"[0-9a-f]{40}", LAUNCH)
    for text in (PAGE.read_text(), news()):
        assert "UNFILLED" not in text, text[:60]


@pytest.mark.skipif(RUN == "UNFILLED", reason="the box has not been read; test_no_blank_is_left fails until it is")
def test_the_page_says_what_the_receipts_say():
    v, ev, q, preds, rows = reading(RECEIPT)
    page, note = PAGE.read_text(), news()
    assert page.splitlines()[0].endswith(f", {v}") and f"> **Amendment 80 rule: {v}**\n" + "".join(f"> - {x}\n" for x in ev) in page
    assert note.splitlines()[0].startswith(f"### TC1 amendment 80 read: {v} ")
    assert [(m[0], m[1], m[2]) for m in re.findall(r"^\| (P22[56]) \| \*\*(\w+)\*\* \| (.*) \|$", page, re.M)] == [(p, s, e) for p, _, s, e in preds]
    table = [f"| {fw} `{tag}` | {s:.3f} | {dev:.1f} | {peak:.3f} | {held:.5f} |" for fw, tag, s, dev, peak, held in rows] if v != "NOT_READ" else []
    assert re.findall(r"^\| (?:e4b|unsloth) `.*$", page, re.M) == table
    ratios = re.findall(r"\*\*([\d.]+)x\*\*", page)                                      # a ratio is on the page only when the rule quotes one
    assert ratios == ([f"{q['device']:.3f}", f"{q['wall']:.3f}"] if v == "QUOTED" else []) and re.findall(r"([\d.]+)x\b", note) == ratios
    assert v != "QUOTED" or ("Unsloth is ahead" in page) == ("Unsloth is ahead" in note) == (q["device"] < 1) != ("e4b is ahead" in page)
    assert json.loads((RECEIPT / "public" / "box.json").read_text())["cpu"] in page
    assert re.search(r"Total spend:\nUSD \d+\.\d{3}\.\n", page) and re.findall(r"USD|\$|hour", page + note) == ["USD"]              # one total, and no rate


@pytest.mark.skipif(RUN == "UNFILLED", reason="the box has not been read; test_no_blank_is_left fails until it is")
def test_the_unregistered_part_is_labelled_and_true():
    """The void draws are shown, never scored: every figure recomputes, the label stands beside them, and no ratio, percentage or "times" is made of them."""
    v, _, _, _, rows = reading(RECEIPT)
    page, note = (" ".join(text.split()) for text in (PAGE.read_text(), news()))
    assert v == "NOT_READ"
    assert re.findall(r"^\| (?:e4b|unsloth), draw .*$", PAGE.read_text(), re.M) == void_table(RECEIPT, rows)
    e4b, uns = ([r for r in rows if r[0] == fw] for fw in ("e4b", "unsloth"))
    said = (f"Unsloth's took {uns[0][2]:.3f} and {uns[1][2]:.3f} s a step and peaked at {uns[0][4]:.3f} GB; "
            f"e4b's took {e4b[0][2]:.3f} and {e4b[1][2]:.3f} s and peaked at {e4b[0][4]:.3f} GB")
    assert uns[0][4] == uns[1][4] and e4b[0][4] == e4b[1][4]
    label = ("This comparison is unregistered, and its Unsloth draws are void: ", "What the box recorded, unregistered and from void draws:** ")
    for text, before in zip((page, note), label):
        assert before + said in text                                                    # the label stands right before the figures
        assert not re.search(r"\d\s*(x|\u00d7|times|percent|%) (e4b|unsloth|faster|slower|smaller|less|more)", text, re.I)
    assert max(r[2] for r in uns) < min(r[2] for r in e4b) and max(r[4] for r in uns) < min(r[4] for r in e4b)          # "faster" and "smaller"
    for fw, tag, *_ in rows:                                    # the cause: every arm is above the floor under load and at 2400 MHz, about 61 W, otherwise
        n, rule, on, clock, idle, watts = loaded(RECEIPT, fw, tag)
        assert clock >= 2700 and idle == 2400 and 60 < watts < 63 and (rule >= 2700) == (2 * on > n) == (fw == "e4b"), tag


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
