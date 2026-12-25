# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The numbers that the plan of the whole runs takes from this repository, made again from the files that hold them."""

import json
import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = " ".join((ROOT / "bench/fullpass/WHOLERUNS-PREREG.md").read_text(encoding="utf-8").split())
SET = json.loads((ROOT / "bench/fullpass/fullpass_set.json").read_text(encoding="utf-8"))


def test_the_development_items_are_in_no_other_part():
    development = json.loads((ROOT / "bench/sapi/sapi_ids.json").read_text(encoding="utf-8"))["items"]["api"]["test"]["ids"]
    assert len(development) == len(set(development)) == 800 and "SAPI's 800 tool-call test items" in PLAN
    for part, n in (("train", 3000), ("calibration", 64), ("held", 821)):
        assert len(SET[part]["ids"]) == n and not set(development) & set(SET[part]["ids"]), part


def test_most_of_the_learning_came_early():
    for task, share in (("api", "96%"), ("sql", "94%")):
        got = json.loads((ROOT / f"bench/sapi/receipts/sapi-h100-1/train-{task}.json").read_text(encoding="utf-8"))
        start, after = got["untrained_validation"], got["validation"]
        assert f"{int(100 * (start - after['50']) / (start - min(after.values())))}%" == share and share in PLAN, task
        if task == "api":
            assert "0.270, then 0.046, 0.041, 0.037 and 0.038" in PLAN
            assert [f"{x:.3f}" for x in (start, *(after[k] for k in ("50", "100", "150", "200")))] == ["0.270", "0.046", "0.041", "0.037", "0.038"]


def ratio(box, token):
    """(e4b's step, Unsloth's step over it) on one box: the mean over the draws of the median from step 11 to 60."""
    def step(arm):
        draws = [ROOT / f"bench/h2h-2026-10-02/tc1/receipts/tc1-5090-{box}/{token}_{arm}{d}.json" for d in ("", "_d2")]
        return statistics.mean(statistics.median(json.loads(f.read_text(encoding="utf-8"))["step_ms"][10:60]) for f in draws if f.is_file())
    ours = step("e4b_fused_attn4_m")
    return ours, step("unsloth_ckpt_unsloth_m") / ours


def scatter(ratios):
    return f"{100 * statistics.stdev(map(math.log, ratios)):.0f}%"


def test_boxes_differed_more_in_the_step_than_in_the_ratio():
    five = [ratio(box, "qwen3samestack" + ("h2" if box == 94 else "")) for box in (67, 68, 72, 76, 94)]
    steps, ratios = zip(*five, strict=True)
    assert f"{max(steps) / min(steps):.2f}" == "1.86" and [f"{x:.2f}" for x in (min(ratios), max(ratios))] == ["2.31", "2.47"] and scatter(ratios) == "3%"
    assert "up to 1.86 times as long on one as on another" in PLAN and "between 2.31 and 2.47, a scatter of 3%" in PLAN


def test_repeats_on_one_box_differ_by_more_than_a_percent():
    gaps = []
    for second in sorted((ROOT / "bench/h2h-2026-10-02/tc1/receipts").glob("tc1-5090-*/*_d2.json")):
        box, first = re.fullmatch(r"tc1-5090-(\d+)", second.parent.name), second.with_name(second.name.replace("_d2.json", ".json"))
        if not box or int(box[1]) > 152 or not first.is_file():
            continue
        steps = [json.loads(f.read_text(encoding="utf-8")).get("step_ms") for f in (first, second)]
        if all(isinstance(s, list) and len(s) >= 20 for s in steps):
            low, high = sorted(statistics.median(s[10:60]) for s in steps)
            gaps.append(high / low - 1)
    share = [round(100 * sum(g > bar for g in gaps) / len(gaps)) for bar in (0.01, 0.02)]
    assert (len(gaps), share) == (209, [46, 28])
    assert "209 arms ran twice" in PLAN and "more than 1% in 46% of them and by more than 2% in 28%" in PLAN


def test_a_packing_trainer_makes_fewer_updates():
    assert round(SET["train"]["tokens"] / 2048 / 8) == 84 and SET["updates"]["steps"] == 375 and "about 84 updates of eight 2,048-token rows, instead of 375" in PLAN
