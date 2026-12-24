# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""A speed or memory ratio against Unsloth names the Unsloth release it was read on, in the same table row or the same sentence.

The README's first results row gave 1.95x without one. The figure was read on Unsloth 2026.9.14 and stayed on the front page through forty later
releases, where a reader could only take it as today's. The rule covers every current document. It leaves out the frozen narrative
(docs/STATUS-RECORD.md), dated audits, the changelog, and llms-full.txt, which is built from the documents checked here."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FROZEN = {"docs/STATUS-RECORD.md"}
RATIO = re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s?[×x](?![\w×])|(?<!\w)[×x]\s?\d+\.\d+|Unsloth\s?/\s?e4b[^;|]{0,60}?\d\.\d+")
VERSION = re.compile(r"Unsloth[\s`*(]*20\d\d\.\d+\.\d+")
CODE = re.compile(r"`[^`]*`|\]\([^)]*\)")                         # a claim id or a link names neither a figure nor a release


def units(text):
    """Table rows whole; other prose by sentence, joined over line breaks. Fenced code is skipped."""
    text = re.sub(r"^\s*```.*?^\s*```", "", text, flags=re.M | re.S)
    for block in re.split(r"\n\s*\n|\n(?=\s*(?:[-*]|\d+\.)\s)|(?<=\|)\n|\n(?=\|)|\n(?=#)", text):
        if block.lstrip().startswith("|"):
            yield block
        else:
            yield from re.split(r"(?<=[.!?])[*)]*\s+(?=[A-Z*`\[(])", " ".join(block.split()))


def unnamed(text):
    return [u for u in units(text) for bare in [CODE.sub(" ", u)] if "Unsloth" in bare and RATIO.search(bare) and not VERSION.search(bare)]


def documents():
    return sorted({"README.md", *(str(p.relative_to(ROOT)) for d in ("docs", "docs/solutions") for p in (ROOT / d).glob("*.md"))} - FROZEN)


@pytest.mark.parametrize("name", documents())
def test_every_ratio_against_unsloth_names_its_release(name):
    assert unnamed((ROOT / name).read_text()) == []


def strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, (dict, list)):
        for child in node.values() if isinstance(node, dict) else node:
            yield from strings(child)


def test_the_capability_file_names_it_too():
    """Its entries are long single strings that quote a comparison without a sentence break, so the whole entry must name the release."""
    entries = [s for s in strings(json.loads((ROOT / "docs" / "capabilities.json").read_text())) if "Unsloth" in s and re.search(r"faster|lower in peak", s)]
    assert entries and [s[:120] for s in entries if not VERSION.search(s)] == []


def test_the_front_page_says_the_figure_is_not_about_newer_releases():
    row = next(u for u in units((ROOT / "README.md").read_text()) if "field-device-ratio" in u and u.startswith("|"))
    assert "This does not describe newer Unsloth releases" in row and "our own rules voided" in row


LOOP = "Both libraries ran in"
IDS = ("field-device-ratio.am81", "packed-4k-device-ratio.am81")
CARRIERS = {"README.md": IDS, "docs/STATUS.md": IDS, "docs/CHOOSING.md": IDS[:1], "docs/REPRODUCE.md": IDS}


def passages(text, claim):
    """Each table row, bullet or paragraph that carries the claim id."""
    return [b for b in re.split(r"\n\s*\n|(?<=\|)\n|\n(?=\||- )", text) if claim in b]


@pytest.mark.parametrize("name, claim", [(n, c) for n, cs in CARRIERS.items() for c in cs])
def test_the_rows_say_whose_training_loop_it_was(name, claim):
    """Neither library ran under the Trainer, and Unsloth's own defaults include one the loop did not use."""
    rows = [p for p in passages((ROOT / name).read_text(), claim) if RATIO.search(CODE.sub(" ", p)) and not p.startswith("The speed rows")]   # README's note below the table that says it
    assert rows
    for row in rows:
        flat = " ".join(row.split())
        assert f"{LOOP} one training loop of ours, not under the Trainer" in flat, flat[:160]
        if claim == IDS[0]:
            assert "Unsloth was not at its full defaults" in flat, flat[:160]
    if name in ("README.md", "docs/STATUS.md") and claim == IDS[0]:
        assert any("The effect was not measured; it probably favours e4b" in " ".join(r.split()) for r in rows)


def test_every_page_that_carries_the_rows_is_checked():
    found = {n: tuple(c for c in IDS if any(RATIO.search(CODE.sub(" ", p)) for p in passages((ROOT / n).read_text(), c))) for n in documents()}
    assert {n: c for n, c in found.items() if c} == CARRIERS


BENCH_PAGES = ["bench/tp4/README.md", "bench/h2h-20260905/p38/README.md", "bench/h2h-20260906/tp2/README.md",
               *(f"bench/h2h-2026-10-02/{d}/README.md" for d in ("tc1", "tc1c", "tc2"))]


def test_every_page_that_compares_training_says_it():
    """Any current document that gives a ratio against Unsloth, and the front page of each comparison's own folder."""
    pages = [n for n in documents() if any("Unsloth" in u and RATIO.search(CODE.sub(" ", u)) for u in units((ROOT / n).read_text()))]
    assert {"docs/STATUS.md", "docs/ARCHITECTURE_SUPPORT.md", "docs/solutions/qlora-fused-moe-experts.md"} <= set(pages)
    for name in [*pages, *BENCH_PAGES, "docs/capabilities.json"]:
        assert "training loop of ours, not under" in " ".join((ROOT / name).read_text().split()), name


def test_the_register_says_it_too():
    rows = {c["id"]: c["conditions"] for c in json.loads((ROOT / "docs" / "claims.json").read_text())["claims"] if c["id"].endswith(IDS)}
    assert len(rows) == 2 and all("not under the Trainer" in v for v in rows.values())
    assert "not at its full defaults" in next(v for k, v in rows.items() if k.endswith(IDS[0]))


@pytest.mark.parametrize("text, caught", [
    ("| Qwen3 | Unsloth spends **1.95×** e4b's GPU time per step | measured |", True),
    ("| Qwen3 | Unsloth 2026.9.14 spent **1.95×** e4b's GPU time per step | measured |", False),
    ("| Qwen3 (`e4b.x.unsloth.2026.9.14`) | Unsloth spends 1.95x e4b's GPU time | measured |", True),          # an id is not a name
    ("Unsloth 2026.9.14 was read in October.\nUnsloth/e4b reads 1.144 on one stack.", True),                    # the sentence before does not count
    ("On one stack Unsloth/e4b is **1.144** with\nUnsloth 2026.9.14, on one host.", False),                      # a line break does
    ("- Unsloth 2026.9.14 on one stack.\n- Unsloth runs 14× e4b's CPU ops.", True),
    ("e4b's fused path is ×5.59 its reference.", False),
    ("Unsloth trains it at 24.22 GB.", False),
])
def test_the_check_itself(text, caught):
    assert bool(unnamed(text)) is caught
