# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Our RTX 5090 readings of Unsloth 2026.9.14 say which route it ran. We selected its grouped_mm backend, and PyTorch 2.12.1 has no grouped kernel for that
card: it multiplied one expert at a time (aten/src/ATen/native/cuda/GroupedBlas.cpp at v2.12.1). Every current row that gives one of those times carries
the sentence in its notes, and each page that quotes one carries it once. A row that gives none is named below with its reason. The RTX 4090 took the same path. The rows also
count how often that backend and torch's function ran, and each count is its own receipt's."""
import json
import re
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
ON_4090 = ("On the RTX 4090, too, we selected grouped_mm. By its source, PyTorch 2.12.1 has a grouped kernel for compute capability 9.x and 10.x only, so on this card "
           "(8.9) it ran a separate multiplication for each expert. That is read in the source, not on the box, and the time describes that version and route only.")
RECEIPTS = ROOT / "bench" / "h2h-2026-10-02"
FIELD, H100 = "tc1/receipts/tc1-5090-16/qwen3_unsloth_ckpt_unsloth_", "tc1c/receipts/tc1c-h100-2/qwen3_unsloth_ckpt_unsloth_"
COUNTED = {                                                               # row: field, a receipt of the draw it counts
    Q[:-1]: ("conditions", FIELD + "m.json"), Q + "quality-n20": ("conditions", FIELD + "m_d2.json"), Q + "secondary-mb1": ("conditions", FIELD + "m_mb1.json"),
    Q + "native-best": ("conditions", "tc1/receipts/tc1-5090-14/qwen3native_unsloth_ckpt_unsloth_best.json"),
    Q + "curve-n200": ("conditions", "tc1/receipts/tc1-5090-15/qwen3curve_unsloth_ckpt_unsloth_m_200.json"),
    Q + "anchor-p38-fixture": ("conditions", "tc1/receipts/tc1-5090-15/qwen3curve_unsloth_ckpt_unsloth_p38.json"),
    Q + "scaling-points": ("conditions", "tc1/receipts/tc1-5090-15/qwen3curve_unsloth_ckpt_unsloth_m_t1.json"),
    "h2h.unsloth.qwen3.h100.2026-10-02": ("conditions", H100 + "m.json"), "h2h.unsloth.qwen3.h100.2026-10-02.dispatch-profile.am81": ("conditions", H100 + "prof.json"),
    "h2h.unsloth.qwen3_5.5090.2026-10-02": ("claim", "tc2/receipts/tc1-5090-27/qwen3_5_unsloth_ckpt_unsloth_m_experts.json"),
    "frontier.qwen3.4090-24gb.2026-10-02.unsloth-resident": ("notes", "tc3/receipts/tc3-4090-8/qwen3frontier_unsloth_ckpt_unsloth_m.json"),
}
LOOPED = {Q + "loop-fallback-t28": "tc1/receipts/tc1-5090-14/qwen3native_unsloth_ckpt_unsloth_t28.json",
          Q + "anchor-p38-fixture": "tc1/receipts/tc1-5090-15/qwen3curve_unsloth_ckpt_unsloth_p38_t28.json"}
EXCUSED = ["e4b.train." + r for rows in NO_SUCH_TIME.values() for r in rows]


@pytest.fixture(scope="module")
def rows():
    return {r["id"]: r for r in json.loads((ROOT / "docs" / "claims.json").read_text())["claims"]}


@pytest.fixture(scope="module")
def current(rows):
    """Every row that stands, names that release and ran on that card."""
    return {r["id"]: r for r in rows.values() if r["status"] not in ("superseded", "retired") and "2026.9.14" in json.dumps(r) and "5090" in r["hardware"]}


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


def per_step(name):
    """Entries into Unsloth's grouped_mm backend, calls of torch._grouped_mm and calls of its own loop in one step, the same in every step."""
    text = (RECEIPTS / name).read_text()
    found = [set(re.findall(rf'"{key}": (\d+)', text)) for key in ("unsloth_grouped_mm", "unsloth_grouped_mm_calls_per_step_m(?:in|ax)", "unsloth_loop")]
    assert all(len(f) == 1 for f in found), (name, found)
    return [int(f.pop()) for f in found]


@pytest.mark.parametrize("row", COUNTED)
def test_the_two_counts_are_the_receipts_own(row, rows):
    field, receipt = COUNTED[row]
    entries, calls, loop = per_step(receipt)
    said = re.findall(r"([\d,]+) entries into (?:that|Unsloth's grouped_mm) backend and ([\d,]+) torch\._grouped_mm calls per step", rows["e4b.train." + row][field])
    assert said == [(f"{entries:,}", f"{calls:,}")] and loop == 0


@pytest.mark.parametrize("row", LOOPED)
def test_the_loops_count_is_the_receipts_own(row, rows):
    entries, calls, loop = per_step(LOOPED[row])
    r = rows["e4b.train." + row]
    assert entries == calls == 0 and f"{loop} loop calls per step" in r["conditions"] and set(re.findall(r"(\d+) loop calls per step", r["claim"])) <= {str(loop)}


def test_entries_are_nowhere_called_torch_calls(rows):
    """384 a step is the backend's count. The matched draws called torch._grouped_mm 2,688 times."""
    assert per_step(FIELD + "m.json") == per_step(H100 + "m_d2.json") == [384, 2688, 0]
    assert [i for i, r in rows.items() if "384 torch._grouped_mm calls" in json.dumps(r)] == [] and sum("2,688" in r.get("conditions", "") for r in rows.values()) == 21


def test_the_rtx_4090_rows_and_pages_say_the_same_of_that_card(rows):
    timed = [i for i, r in rows.items() if "4090" in r.get("hardware", "") and "nsloth" in r["claim"] and "10.032 s/step" in r["claim"]]
    assert len(timed) == 2 and all(rows[i]["notes"].count(ON_4090) == 1 for i in timed)
    assert all(" ".join((ROOT / page).read_text().split()).count(ON_4090) == 1 for page in ("docs/STATUS.md", "docs/REPRODUCE.md"))
