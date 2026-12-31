# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""TC1 amendment 85's reading (bench/h2h-2026-10-02/tc1/RESULTS-tc1-pos85.md). The verdict, the claim, the table, the conditions and the predictions on
the page are what the registered rule prints from the committed receipts, word for word, and the box ran the launch commit's own kit. The page also
names the package that ran and what changed in it since. It is not finished, and this file fails, while a blank is left in it.
tests/test_tc1_public.py rebuilds the whole report and checks that no file names the host."""
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TC1, KIT = REPO / "bench" / "h2h-2026-10-02" / "tc1", REPO / "bench" / "tc1"
PAGE = TC1 / "RESULTS-tc1-pos85.md"
RUN = "tc1-5090-pos85"
LAUNCH = "cd619a8426a15e264a2a921666ddc556e409bdf8"         # the head of registration/tc1-am85, which the box launched from
RECEIPT = TC1 / "receipts" / RUN
STAGED = {"bench/tc1": ("tc1_run.sh", "tc1_arm.py", "tc1_trainer_arm.py", "tc1_reduce.py", "pos85.py", "source_proof.py", "release_proof.py"), "bench/common": ("card_clock.py", "card_clock_timed.py")}
#: written into the kit folder before any receipt was opened: which parts of a run the two judged figures leave out
LEFT_OUT = ("Both judged figures leave out starting the process, imports, loading and the first ten steps. The wall time is the median of steps 11 to 60 of the timed draws, "
            "and the GPU time is the kernels' time in steps 28 to 30.")
unread = pytest.mark.skipif(RUN == "UNFILLED", reason="the box has not been read; test_no_blank_is_left fails until it is")


def news():
    """The lane's change note, which release 0.61.0 folded into CHANGELOG.md: from its title to the next heading."""
    text = (REPO / "CHANGELOG.md").read_text()
    start = text.index("### TC1 amendment 85 read: ")
    return text[start:min(i for i in (text.find("\n### ", start), text.find("\n## ", start), len(text)) if i != -1)]


def _flat(text):
    return " ".join(text.split())


@pytest.fixture(scope="module")
def read(tmp_path_factory):
    """(the rule's module, its reading, its whole report) from the committed copy."""
    sys.path.insert(0, str(KIT))
    try:
        spec = importlib.util.spec_from_file_location("pos85_results", KIT / "pos85.py")
        K = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(K)
        d = tmp_path_factory.mktemp("read") / "tc1"
        shutil.copytree(RECEIPT / "tc1", d)
        for f in (RECEIPT / "public").iterdir():
            if f.suffix == ".json" or f.name == "summary.txt":
                shutil.copy(f, d / f.name)
        T = K._reducer()
        res = K.score(T, str(d))
        return K, res, K.predictions(T, str(d), res), K.render(T, str(d))
    finally:
        sys.path.remove(str(KIT))


def test_no_blank_is_left():
    assert re.fullmatch(r"tc1-5090-pos85(-r[123])?", RUN)
    for text in (PAGE.read_text(), news()):
        assert "UNFILLED" not in text, text[:60]


@unread
def test_the_page_says_what_the_rule_prints(read):
    K, res, preds, report = read
    page, flat = PAGE.read_text(), _flat(PAGE.read_text())
    assert page.splitlines()[0].endswith(f", {res['verdict']}") and news().splitlines()[0].startswith(f"### TC1 amendment 85 read: {res['verdict']}")
    for said in (*K.sentences(res), *res["why"], *K.conditions(res), LEFT_OUT):
        assert _flat(said) in flat, said
    table = re.search(r"^\| measure \(.*?(?=\n\n)", report, re.M | re.S)
    assert re.findall(r"^\| (?:measure|GPU ms|wall s).*$", page, re.M) == ([x for x in table[0].splitlines() if not x.startswith("|---")] if table else [])
    assert [m.split(" | ")[:2] for m in re.findall(r"^\| (P2(?:39|4[01]) \| .*) \|$", page, re.M)] == [[p, f"**{v}**"] for p, v, _ in preds]


@unread
def test_a_ratio_is_on_the_page_only_where_the_rule_gives_one(read):
    K, res, _, _ = read
    ratios = re.findall(r"[\d.]+x\b", " ".join(K.sentences(res)))
    assert bool(ratios) == bool(res["headline"])
    for text in (PAGE.read_text(), news()):
        assert set(re.findall(r"\b\d+\.\d+x\b", text)) <= set(ratios), text[:60]
        assert not re.search(r"USD|\$\d|\bhour", text), text[:60]


@unread
def test_the_page_says_that_unsloths_step_probably_held_the_routers_loss():
    """TRL adds the router's loss by default, no arm asked for anything else, and Unsloth's trainer logs no sign of it. So the page infers the term from the
    code and from the loss gap, says that it was not recorded, and gives it no cost."""
    arms = {f.stem: json.loads(f.read_text()) for f in sorted((RECEIPT / "public").glob("qwen3pos85_*.json"))}
    own = {n: r for n, r in arms.items() if "_unsloth_" in n and not n.endswith("_oldloop")}
    assert len(own) == 6 and all("router_aux_loss_coef" not in r["loop"]["asked"] for r in own.values())
    logs = [t for n in own if "'loss'" in (t := (RECEIPT / "tc1" / "logs" / f"run_{n}.log").read_text(errors="replace"))]
    assert not any("aux_loss" in t for t in logs)

    def mean(r):
        return sum(r["losses"][10:60]) / 50
    e4b = [mean(r) for n, r in arms.items() if "_e4b_" in n]
    lo, hi = min(map(mean, own.values())) - max(e4b), max(map(mean, own.values())) - min(e4b)
    page = _flat(PAGE.read_text())
    for said in ("**Unsloth's step probably held work that e4b's did not.** As we read the code,", "The box did not record the term.", f"was {lo:.3f} to {hi:.3f} above e4b's in all six arms",
                 "it says nothing about speed", "Its cost was not measured."):
        assert said in page, said


@unread
def test_the_page_gives_both_peaks_with_their_reason_and_ranks_neither():
    peak = {side: {round(json.loads(f.read_text())["peak_vram_gb"], 1) for f in (RECEIPT / "public").glob(f"qwen3pos85_{side}_*.json") if not f.stem.endswith(("_oldloop", "_keep0"))} for side in ("e4b", "unsloth")}
    (e,), (u,) = peak["e4b"], peak["unsloth"]
    page = _flat(PAGE.read_text())
    assert f"**Peak memory is reported and not ranked:** e4b {e} GB allocated, Unsloth {u} GB. Unsloth measures the card's free memory and spends it on speed" in page


@unread
def test_the_box_ran_the_launch_commits_kit():
    sums = dict(reversed(ln.split("  ", 1)) for ln in (RECEIPT / "SHA256SUMS").read_text().splitlines())
    for folder, names in STAGED.items():
        for name in names:
            got = subprocess.run(["git", "-C", str(REPO), "show", f"{LAUNCH}:{folder}/{name}"], capture_output=True)
            assert got.returncode == 0, f"{LAUNCH[:12]} is not readable here (a shallow clone?): {got.stderr.decode()[:200]}"
            assert sums[f"tc1/{name}"] == hashlib.sha256(got.stdout).hexdigest(), name
    state = json.loads((RECEIPT / "registration.json").read_text())
    assert state["commit"] == LAUNCH and state["path"] == "bench/tc1/TC1-PREREG.md"


@unread
def test_the_page_names_the_package_that_ran_and_every_change_since(read):
    """The installed tree, main's tree at the commit the page names, and one row for each commit between them that touches the package."""
    K, page = read[0], PAGE.read_text()

    def git(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, check=True).stdout.strip()
    ran, now = K.SOURCE["experts4bit-qlora"][1], re.search(r"`main` at `([0-9a-f]{40})`", page)[1]
    for commit in (ran, now):
        assert git("rev-parse", f"{commit}:experts4bit_qlora") in page
    want = git("log", "--reverse", "--format=%h", "--abbrev=9", "--first-parent", f"{ran}..{now}", "--", "experts4bit_qlora").split()
    assert want and re.findall(r"^\| `([0-9a-f]{9})` \|", page, re.M) == want
