# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Our RTX 5090 readings of Unsloth 2026.9.14 say which route it ran. We selected its grouped_mm backend, and PyTorch 2.12.1 has no grouped kernel for that
card: it multiplied one expert at a time (aten/src/ATen/native/cuda/GroupedBlas.cpp at v2.12.1). Every current row that gives one of those times carries
the sentence in its notes, and each page that quotes one carries it once. A row that gives none is named below with its reason."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SENTENCE = ("On the RTX 5090 we selected grouped_mm, also Unsloth 2026.9.14's first choice when its probe succeeds. PyTorch 2.12.1 ran a separate multiplication "
            "for each expert on that card, so these times describe that version and route only.")
PAGES = ("README.md", "docs/STATUS.md", "docs/CHOOSING.md", "docs/REPRODUCE.md", "docs/solutions/qlora-fused-moe-experts.md", "bench/h2h-2026-10-02/tc1/README.md")
Q = "h2h.unsloth.qwen3.5090.2026-10-02."
NO_SUCH_TIME = {                                                          # without e4b.train.
    "it compares held-out loss": [Q + "quality-n20"],
    "it times e4b only, or it gives no time": [Q + "e4b-internal-parity", Q + "shipped-vs-matched", Q + "e4b-t212", Q + "hf-oom", Q + "plateau-shipped-n200"],
    "Unsloth ran its own loop there, on torch 2.8": [Q + "loop-fallback-t28"],
    "Unsloth trains no expert of this model, so it has no time": ["h2h.unsloth.granite.5090.2026-10-02.coverage"],
    "it times another framework; Unsloth is only in the list of what was installed": [
        "h2h.hf.granite.5090.2026-10-02", "h2h.axolotl.granite.5090.2026-10-02", "h2h.hf.olmoe.5090.2026-10-02", "h2h.hf.granite.5090.2026-10-04",
        "h2h.axolotl.granite.5090.2026-10-04"],
    "it compares memory, and any time in it is e4b's": [
        "memory-census.qwen3.5090.2026-10-04", "memory-census.packed-4k.qwen3.5090.2026-10-06", "memory.packed-4k-census.5090.2026-10-06",
        "absmax-dq.packed-4k.5090.2026-10-07", "memory.packed-4k-train-census.5090.2026-10-07", "ckpt-offload.packed-4k.5090.2026-10-07",
        "chunked-eval-loss.packed-4k.5090.2026-10-07", "combine-row-chunks.packed-4k.5090.2026-10-07",
        "memory.packed-4k-train-census-defaults.5090.2026-10-07", "compact-buckets.packed-4k.5090.2026-10-07", "memory-census.field.5090.2026-10-22"],
}
EXCUSED = ["e4b.train." + r for rows in NO_SUCH_TIME.values() for r in rows]


@pytest.fixture(scope="module")
def current():
    """Every row that stands, names that release and ran on that card."""
    rows = json.loads((ROOT / "docs" / "claims.json").read_text())["claims"]
    return {r["id"]: r for r in rows if r["status"] not in ("superseded", "retired") and "2026.9.14" in json.dumps(r) and "5090" in r["hardware"]}


def test_every_current_row_with_such_a_time_says_the_route(current):
    missing = [i for i, r in current.items() if i not in EXCUSED and (r.get("notes") or "").count(SENTENCE) != 1]
    assert missing == [], "add the sentence to the row's notes, or name the row in NO_SUCH_TIME with its reason"
    assert len(current) - len(EXCUSED) == 30


def test_an_excuse_is_for_a_row_that_stands_and_does_not_carry_it(current):
    assert len(set(EXCUSED)) == len(EXCUSED) and [i for i in EXCUSED if i not in current or SENTENCE in (current[i].get("notes") or "")] == []


@pytest.mark.parametrize("name", PAGES)
def test_each_page_that_quotes_one_says_it_once(name):
    assert " ".join((ROOT / name).read_text().split()).count(SENTENCE) == 1


def test_the_kernel_row_says_what_torch_ran():
    row = next(x for x in (ROOT / "docs" / "REPRODUCE.md").read_text().splitlines() if "`gnf4.kernel.sm120-census-vs-grouped-mm`" in x)
    assert "On that card it was torch's loop over the experts, not a grouped kernel." in row
