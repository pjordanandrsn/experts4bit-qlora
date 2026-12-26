# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The numbers that the plan of the whole runs takes from this repository, made again from the files that hold them."""

import importlib.util
import inspect
import json
import math
import random
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = " ".join((ROOT / "bench/fullpass/WHOLERUNS-PREREG.md").read_text(encoding="utf-8").split())
SECOND = " ".join((ROOT / "bench/fullpass/WHOLERUNS-AMENDMENT-2.md").read_text(encoding="utf-8").split())
THIRD = " ".join((ROOT / "bench/fullpass/WHOLERUNS-AMENDMENT-3.md").read_text(encoding="utf-8").split())
FOURTH = " ".join((ROOT / "bench/fullpass/WHOLERUNS-AMENDMENT-4.md").read_text(encoding="utf-8").split())
FIFTH = " ".join((ROOT / "bench/fullpass/WHOLERUNS-AMENDMENT-5.md").read_text(encoding="utf-8").split())
SET = json.loads((ROOT / "bench/fullpass/fullpass_set.json").read_text(encoding="utf-8"))


def test_the_development_items_are_in_no_other_part():
    development = json.loads((ROOT / "bench/sapi/sapi_ids.json").read_text(encoding="utf-8"))["items"]["api"]["test"]["ids"]
    assert len(development) == len(set(development)) == 800 and "SAPI's 800 tool-call test items" in PLAN
    for part, n in (("train", 3000), ("calibration", 64), ("held", 821)):
        assert len(SET[part]["ids"]) == n and not set(development) & set(SET[part]["ids"]), part


def test_what_a_commit_costs_in_the_predicted_time():
    """240 MB is what one install of both commits fetched on a Linux laptop, less the two packages of 1.3 MB."""
    spec = importlib.util.spec_from_file_location("whole_sides_of_the_plan", ROOT / "bench/wholeruns/whole_sides.py")
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    assert round(240e6 / W.GBIT) == 2 and "about 240 MB more than the two packages, which is 2 seconds at 1 Gbit/s" in PLAN
    for sentence in ("runs published packages only, and its program refuses a commit", "not byte for byte those of the commits, e4b's development box is void and is repeated before any race"):
        assert sentence in PLAN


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


def test_the_updates_in_3000_examples():
    tokens = SET["train"]["tokens"]
    unpacked = math.ceil(3000 / 16)
    packed = next(n for n in range(1, unpacked + 1) if unpacked <= 1.25 * n)          # Unsloth's own limit on what packing may cost an epoch
    assert (math.ceil(tokens / 8192), unpacked, packed, math.ceil(tokens / 2048)) == (168, 188, 151, 669)
    assert "| 168 or more | 188, or 151 and more when it packs | 669 or more |" in PLAN
    assert packed < unpacked < math.ceil(tokens / 2048) and "fewer than 188 updates over the 3,000, the number that 16 rows an update make" in PLAN


def kits(name):
    """A program of the whole runs under a name of its own, so that no other test's copy is changed."""
    spec = importlib.util.spec_from_file_location(f"{name}_of_the_plan", ROOT / f"bench/wholeruns/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_orders_and_seeds_in_the_plan_are_the_kits():
    sides, names = kits("whole_sides"), {"e4b": "e4b", "unsloth": "Unsloth", "axolotl": "Axolotl"}
    three, two = sides.boxes(sides.SIDES), sides.boxes(("e4b", "unsloth"))
    assert [b["seed"] for b in three] == [b["seed"] for b in two] == [1, 2, 3, 4, 5, 6] and "| box and seed | 1 | 2 | 3 | 4 | 5 | 6 |" in PLAN
    assert "| three sides | " + " | ".join(", ".join(names[s] for s in b["order"]) for b in three) + " |" in PLAN
    assert "| two sides (X: the other one) | " + " | ".join(", ".join("X" if s == "unsloth" else s for s in b["order"]) for b in two) + " |" in PLAN
    for a in sides.SIDES:
        for b in set(sides.SIDES) - {a}:
            assert sum(x["order"].index(a) < x["order"].index(b) for x in three) == 3
    assert sum(b["order"][0] == "e4b" for b in two) == 3


def test_what_the_plan_says_of_the_machine_and_the_installs():
    sides, read, box = kits("whole_sides"), kits("whole_read"), kits("whole_box")
    assert (sides.DRIVERS, box.CARD, box.NET, box.DISK, box.fullpass_files.FLOOR) == ((580, 615), "NVIDIA GeForce RTX 5090", 125e6, 300e9, 100e9)
    assert "a driver from 580 to 614, a network of 1 Gbit/s, 100 GB of usable memory and 300 GB of free disk" in PLAN and "not the laptop's and not the D" in PLAN
    assert sides.START["e4b"]["attn_4bit"] is True and "(`attn_4bit=True`)" in PLAN
    assert "--torch-backend=cu130" in sides.INSTALL["unsloth"][1] and "UV_TORCH_BACKEND=cu130" in sides.INSTALL["axolotl"][1] and "so we name it there (`cu130`)" in PLAN
    named = {"e4b": "torch==2.14.1", "unsloth": "cu130", "axolotl": "cu130"}          # no side is left to whatever torch is the newest that day
    assert all(any(named[s] in line for line in lines) for s, lines in (*sides.INSTALL.items(), ("e4b", sides.AT_COMMITS))) and named["e4b"] in sides.OURS["e4b"] and f"`{named['e4b']}`" in SECOND
    assert (read.SAME_WORK, read.SLACK, read.SAME_LOSS, sides.BOX_S) == (0.10, 2.0, 0.001, 21600) and "rows and updates within 10% of the development run's" in PLAN and "for six hours at most" in PLAN
    clock = kits("whole_clock")
    assert "read every five seconds while a side trains" in PLAN and clock.Card.every == 5.0 and "clocks.sm,power.draw,temperature.gpu" in clock.Card.ASK[1]
    assert "eight items answered by what it trained" in PLAN and "FEW = 400, 8" in (ROOT / "bench/wholeruns/whole_score.py").read_text(encoding="utf-8")
    assert sides.VOID == ("machine", "network", "box", "kit") and "If the machine, the network, the box's hours or our kit is the cause, that box is run again." in PLAN


def test_the_limits_that_amendment_3_names_are_the_kits():
    sides = kits("whole_sides")
    s = sides.LIMIT_S
    assert (s["development"], s["untrained development"], s["after"], s["held"], s["untrained held"]) == (780, 2400, 400, 1200, 2100)
    assert "our own time limit of 780 seconds" in THIRD and "a limit of its own, 2,400 seconds" in THIRD and "gets 400 seconds instead of 120" in THIRD and "1,200 seconds and 2,100 for the untrained model" in THIRD
    room = sides.BOX_S - sides.START_S - sides.END_S
    assert all(sides.seconds(sides.schedule(side)) <= room for side in sides.SIDES) and "880 seconds of the six hours are left" in THIRD                  # the first part's limits left Unsloth's box no room
    assert (s["untrained loss"], s["trial axolotl"], s["1000 axolotl"], s["3000 axolotl"], s["few axolotl"], s["few"], s["after, not scored"]) == (400, 1200, 1600, 3000, 900, 300, 120) and (s["trial"], s[1000], s[3000]) == (480, 780, 1800)
    assert "Axolotl's trials get 1,200 instead of 480, its run on 1,000 examples 1,600 instead of 780 and its run on 3,000 examples 3,000 instead of 1,800" in THIRD and "That shorter score gets 600 seconds" in THIRD and "gets 400 seconds instead of 600" in FIFTH and "first eight items gets 900 seconds instead of 300" in THIRD and "the step gets 120 seconds then" in THIRD and "agrees to 0.001" in THIRD


def test_the_changes_in_the_plan_are_the_ones_the_kit_tries():
    sides = kits("whole_sides")
    assert sides.CHANGES["e4b"] == ({"keep_layers_under_gb": 30}, {"micro_tokens": 4096, "accum": 2}, {"micro_tokens": 8192, "accum": 1})
    assert [list(c)[0] for c in sides.CHANGES["unsloth"]] == ["backend", "router_aux", "micro"] and [list(c)[0] for c in sides.CHANGES["axolotl"]] == ["kernel", "fused_attn"]
    assert "**Unsloth's fourth change is taken off the list.**" in THIRD and "**So is Axolotl's first.**" in THIRD                             # the plan's rows below still name them
    for row in ("| change 1 | whole layers kept by length | its other kernel backend | SonicMoE's `dequant` backend", "| change 2 | 2 micro-batches of 4,096 tokens | the router's loss term off | ScatterMoE |",
                "| change 3 | one micro-batch of 8,192 tokens | 2 micro-batches of 8 rows | its fused attention kernel |", "as a fourth change for that side", "the documented start twice"):
        assert row in PLAN, row
    for side, start in sides.START.items():
        per = start["micro_tokens"] * start["accum"] if side == "e4b" else start["micro"] * start["accum"] if side == "unsloth" else None
        assert all(per == c.get("micro_tokens", start.get("micro_tokens", 0)) * c["accum"] if side == "e4b" else per == c["micro"] * c["accum"] for c in sides.CHANGES[side] if "accum" in c)          # no trial changes the size of an update


def test_what_six_boxes_can_see():
    """The plan's table, by simulation: the 97.5% interval leaves out 1 on the right side, and the gap is at least 5%."""
    rng, races, t = random.Random(1), 40000, 3.1634                                   # Student's t, 5 degrees of freedom, 98.75%
    draws = [[rng.gauss(0, 1) for _ in range(6)] for _ in range(races)]
    shape = [(statistics.fmean(d), statistics.stdev(d) / math.sqrt(6)) for d in draws]
    for sd, row in ((0.03, (99, 99, 99, 99)), (0.05, (94, 88, 99, 99)), (0.08, (57, 48, 92, 82)), (0.12, (27, 22, 60, 46))):
        for true, said in zip((0.90, 1.10, 0.85, 1.15), row, strict=True):
            side, seen = math.copysign(1, math.log(true)), 0
            for m, e in shape:
                mean = math.log(true) + sd * m
                seen += side * mean > t * sd * e and abs(math.exp(mean) - 1) >= 0.05
            got = 100 * seen / races
            assert got > 99 if said == 99 else abs(got - said) < 1.2, (sd, true, got)
        assert f"| {sd:.0%} | " + " | ".join(("over 99% of the time" if k == 0 and x == 99 else "over 99%" if x == 99 else f"{x}%") for k, x in enumerate(row)) + " |" in PLAN
    assert round(100 * 0.98 ** 12) == 78 and "only 78% of such races" in PLAN


def test_the_fourth_amendment_says_what_its_program_does():
    X, bar = kits("whole_exact"), (ROOT / "bench/fullpass/fullpass_bar.py").read_text(encoding="utf-8")
    judged, sides = X.judge([("", 1, 1, 1, 1, 1)] * 100), X.W
    assert [r["most"] for r in judged.values()] == [1.5, 1.5, 1.5, 2.0, 2.0] and FOURTH.count("| 1.5 times") == 3 and FOURTH.count("| 2 times | `CANNOT_TELL`") == 2 and X.RUNS == ("again", "other", "planted")
    assert sides.seconds(sides.EXACT) == 6660 and "6,660 seconds for all steps, 1,200 of them for each process" in FOURTH and sides.LIMIT_S["exact"] == 1200
    times = inspect.signature(X.simulate).parameters["times"].default
    assert f"in {8 * times:,} made-up runs" in FOURTH and "whole_exact.py simulate" in FOURTH
    assert 'SIZES = {"experts": 0.10' in bar and "one expert's gradient 10% too large" in FOURTH and X.BAR == 0.03


def test_the_fifth_amendment_says_what_the_rehearsal_does():
    sides, small = kits("whole_sides"), (ROOT / "bench/wholeruns/whole_small.py").read_text(encoding="utf-8")
    assert sides.LIMIT_S["small"] == 900 and "The rehearsal gets 900 seconds in all" in FIFTH and sides.SMALL == 160 and "On 160 examples" in FIFTH
    assert '"--layers", type=int, default=2' in small and "the first two layers of the side's own model, copied byte for byte" in FIFTH
    steps = {side: sides.schedule(side) for side in sides.SIDES}
    assert [steps[s].count("small") for s in ("e4b", "unsloth", "axolotl")] == [0, 1, 1] and "after" not in steps["axolotl"] and "that gets 120 seconds instead of 400" in FIFTH
    hours = {s: f"{sides.seconds(steps[s]) / 3600:.2f}" for s in ("axolotl", "unsloth")}
    assert f"{hours['axolotl']} hours on Axolotl's box and {hours['unsloth']} on Unsloth's" in FIFTH
    assert "**So our prediction W1, that it would not train with its documented start, was wrong, in Axolotl's favour.**" in FIFTH and "Axolotl not with its documented start but with a change" in PLAN
    receipts = (ROOT / "bench/wholeruns/whole_box.py").read_text(encoding="utf-8")
    assert "In the race the receipt names the library it stopped in" in FIFTH and 'run["whose"] = "e4b" if run["how"] == "common" else side' in receipts and "| a finished adapter gets no score | by the cause that the reader names" in PLAN
    unordered = (ROOT / "experts4bit_qlora/engines/train_determinism.py").read_text(encoding="utf-8")
    assert "Eager training on the fused path is not run-to-run deterministic on CUDA" in unordered and "in no fixed order, as the package's own documentation says" in FIFTH
