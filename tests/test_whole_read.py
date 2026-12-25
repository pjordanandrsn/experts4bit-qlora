# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The whole runs' settings, trials and two decisions (bench/wholeruns/whole_sides.py, whole_read.py)."""

import copy
import itertools
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "wholeruns"))
import whole_read as R  # noqa: E402
import whole_sides as S  # noqa: E402

PLAN = " ".join((ROOT / "bench/fullpass/WHOLERUNS-PREREG.md").read_text(encoding="utf-8").split())


# ---- trials ---------------------------------------------------------------------------------------------------------------
def series(side, seconds):
    """Runs the trials with these results, as a box does: it asks for the next setting after each."""
    done = []
    for s in seconds:
        kept, settings, _ = S.replay(side, done)
        assert settings is not None, "asked for fewer trials"
        done.append({"settings": settings, "predicted_s": s})
    return (*S.replay(side, done), done)


def test_a_change_is_kept_only_when_it_is_faster_by_more_than_a_tie():
    kept, more, notes, done = series("e4b", [1000, 1010, 990, 992, 900])
    assert more is None and len(notes) == 4
    assert kept["settings"] == {**S.START["e4b"], "micro_tokens": 8192, "accum": 1} and kept["predicted_s"] == 900        # 990 and 992 are ties with 1005
    assert [d["settings"] for d in done[:2]] == [S.START["e4b"]] * 2


def test_the_gap_between_two_runs_of_the_start_widens_the_tie():
    assert series("e4b", [1000, 1100, 960, 1500, 1500])[0]["settings"] == S.START["e4b"]                                  # 960 is 8.6% under 1050, and the start's own gap is 9.5%
    assert series("e4b", [1050, 1050, 960, 1500, 1500])[0]["settings"]["keep_layers_under_gb"] == 30


def test_later_changes_stand_on_the_ones_that_were_kept():
    _, _, _, done = series("axolotl", [1000, 1000, 800, 700, 600])
    assert done[2]["settings"]["backend"] == "dequant" and done[4]["settings"] == {"kernel": "scattermoe", "backend": None, "fused_attn": True, "packing": True}


def test_the_first_change_that_runs_takes_the_place_of_a_start_that_does_not():
    kept, more, notes, done = series("axolotl", [None, 900, 910, 1000, None])
    assert more is None and kept["settings"]["backend"] == "dequant" and kept["predicted_s"] == 905
    assert notes[0] == "the documented start: did not run to its end, not kept" and notes[-1].endswith("not kept")
    assert series("axolotl", [None, None, None, None])[0] is None


def test_trials_in_another_order_are_refused():
    with pytest.raises(S.Refused):
        S.replay("e4b", [{"settings": {**S.START["e4b"], "accum": 2}, "predicted_s": 1}])
    with pytest.raises(S.Refused):
        S.replay("e4b", [*series("e4b", [1000, 1000, 1000, 1000, 1000])[3], {"settings": {}, "predicted_s": 1}])


def test_the_predicted_time_counts_bytes_at_one_gigabit_and_the_pace_of_the_second_half():
    trial = {"seconds": 400, "loss_at": [100, 160, 170, 180, 190, 200], "examples": 480}                                 # a slow first update is not the pace
    assert S.predicted(125e6 * 10, 30, 125e6 * 5, trial, examples=480) == 30 + 15 + 400
    assert S.predicted(0, 0, 0, trial, examples=960) == 400 + 6 * 10


# ---- what is run --------------------------------------------------------------------------------------------------------------
def test_axolotl_is_given_its_example_and_our_rows():
    c = S.axolotl_config(S.START["axolotl"], rows="r.jsonl", out="o", seed=7)
    assert c["use_sonicmoe"] and c["nvfp4_merge_aware"] and c["micro_batch_size"] == c["gradient_accumulation_steps"] == 1 and c["sample_packing"] is True
    assert (c["lora_r"], c["lora_alpha"], c["learning_rate"], c["warmup_ratio"], c["sequence_len"], c["seed"]) == (16, 32, 2e-4, 0.1, 2048, 7) and "fused_attn_kernel" not in c
    other = S.axolotl_config({**S.START["axolotl"], "kernel": "scattermoe", "fused_attn": True}, rows="r", out="o", seed=7)
    assert other["use_scattermoe"] and other["fused_attn_kernel"] and "nvfp4_merge_aware" not in other and "use_sonicmoe" not in other


def test_the_merge_belongs_to_a_merge_aware_run_alone():
    for kernel, names, end in (("sonicmoe", ["train", "merge"], "o/merged"), ("scattermoe", ["train"], "o/adapter_model.safetensors")):
        settings = {**S.START["axolotl"], "kernel": kernel}
        assert [n for n, _ in S.commands("axolotl", settings, env="v", kit="k", rows="r", out="o", seed=1)] == names and S.result("axolotl", settings, "o") == end


def test_every_side_reports_its_use_to_nobody_and_gets_its_own_backend():
    for side in S.SIDES:
        assert S.environment(side, S.START[side])["AXOLOTL_DO_NOT_TRACK"] == "1"
    assert S.environment("unsloth", {**S.START["unsloth"], "backend": "unsloth_triton"})["UNSLOTH_MOE_BACKEND"] == "unsloth_triton"
    assert S.environment("axolotl", {**S.START["axolotl"], "backend": "dequant"})["AXOLOTL_SONICMOE_NVFP4_BACKEND"] == "dequant"
    assert "UNSLOTH_MOE_BACKEND" not in S.environment("unsloth", S.START["unsloth"])


def test_packing_off_is_tried_only_where_packing_took_updates_away():
    assert S.packs_less(151) and S.packs_less(187) and not S.packs_less(188) and not S.packs_less(673)


# ---- after the development boxes -------------------------------------------------------------------------------------------------
def dev():
    def run(n, loss, right, s, **k):
        return {"examples": n, "loss": loss, "right": right, "predicted_s": s, "settings": k}
    base = {"digest": "d", "loss": 1.0, "right": 20}
    return {"e4b": {"base": base, "pace_s": 100, "runs": [run(3000, 0.10, 300, 2000), run(1000, 0.12, 280, 1200)]},
            "unsloth": {"base": base, "pace_s": 200, "runs": [run(3000, 0.20, 200, 1800, packing=None), run(3000, 0.10, 300, 1900, packing=False), run(1000, 0.40, 200, 900)]},
            "axolotl": {"base": base, "pace_s": 100, "runs": [run(3000, 0.12, 290, 1000), run(1000, 0.13, 280, 700)]}}


def test_the_worse_competitor_sets_the_target_and_our_adapter_does_not():
    d = dev()
    got = R.decide(d)
    assert got["race"] and got["set_by"] == "axolotl" and got["target"] == pytest.approx(1 - 0.9 * 0.88)                  # Unsloth's better run is at 0.10
    d["e4b"]["runs"][0]["loss"] = 0.19
    assert R.decide(d)["target"] == got["target"]


def test_the_shortest_passing_run_is_raced_and_1000_examples_need_95_percent():
    got = R.decide(dev())["sides"]
    assert {s: v["examples"] for s, v in got.items()} == {"e4b": 1000, "unsloth": 3000, "axolotl": 1000} and got["unsloth"]["predicted_s"] == 1800
    d = dev()
    d["e4b"]["runs"][1]["loss"] = 0.17                                                                                     # under the target of 0.208, over 0.164
    assert R.decide(d)["sides"]["e4b"]["examples"] == 3000


def test_the_limit_is_twice_the_prediction_on_the_slowest_box():
    got = R.decide(dev())["sides"]
    assert (got["e4b"]["limit_s"], got["unsloth"]["limit_s"]) == (2 * 1200 * 2, 2 * 1800)


def test_no_race_without_one_base_a_target_or_the_room():
    d = dev()
    d["axolotl"]["base"] = {"digest": "d", "loss": 1.0011, "right": 20}
    assert R.decide(d)["race"] is None and "not the same" in R.decide(d)["why"]
    d = dev()
    for s in ("unsloth", "axolotl"):
        for r in d[s]["runs"]:
            r["right"] = 39                                                                                                # 19 of 400 is under five points
    assert "nothing sets a target" in R.decide(d)["why"]
    d["unsloth"]["runs"][1]["right"] = 40
    assert R.decide(d)["set_by"] == "unsloth" and R.decide(d)["not_raced"] == {"axolotl": "no run of its own passed"}
    d = dev()
    for r in d["unsloth"]["runs"]:
        r["predicted_s"] = 8000
    assert R.decide(d)["race"] is None and "and a box has 5.8" in R.decide(d)["why"]


# ---- the race ----------------------------------------------------------------------------------------------------------------------
RACE = {"target": 0.2, "sides": {s: {"examples": 1000} for s in S.SIDES}}


def boxes(e4b=1000.0, unsloth=1200.0, axolotl=900.0, wobble=(0.99, 1.0, 1.01, 1.0, 0.99, 1.01)):
    out = []
    for i, order in enumerate(itertools.permutations(S.SIDES)):
        def run(s, w=wobble[i]):
            s = s * w
            return {"stop": None, "whole_s": s, "install_s": 100, "first_update_s": 0.4 * s, "training_s": s / 2, "downloading_s": 100, "bytes": 125e6 * 100, "loss": 0.1, "right": 500}
        out.append({"id": f"b{i}", "order": list(order), "seed": i, "untrained": {"raw": 40, "chat": 100}, "sides": {"e4b": run(e4b, 1), "unsloth": run(unsloth), "axolotl": run(axolotl)}})
    return out


def by(got):
    return {p["other"]: p for p in got["pairs"]}


def test_a_loss_is_said_first_and_a_win_in_the_same_words():
    got = R.read(RACE, boxes(), {})
    assert by(got)["unsloth"]["faster"] == "e4b" and by(got)["axolotl"]["faster"] == "axolotl"
    line, = got["headline"]
    assert line.index("Axolotl took 10% less time than e4b") < line.index("e4b took 17% less time than Unsloth") and "held-out loss of 0.200" in line
    assert "97.5% interval" in line and len(by(got)["unsloth"]["times"]["measured"]["each"]) == 6 and got["may_say_trains_faster"]


def test_close_or_scattered_times_name_nobody():
    assert by(R.read(RACE, boxes(unsloth=1040, wobble=(0.999, 1, 1.001, 1, 0.999, 1.001)), {}))["unsloth"]["verdict"] == "undecided"                       # clear, but under 5%
    got = R.read(RACE, boxes(unsloth=1150, axolotl=1000, wobble=(0.7, 1.3, 0.8, 1.2, 0.9, 1.1)), {})
    assert [p["verdict"] for p in got["pairs"]] == ["undecided"] * 2 and "neither e4b nor Unsloth was faster" in got["headline"][0]


def test_measured_and_computed_time_have_to_agree():
    b = boxes(unsloth=1200)
    for x in b:
        x["sides"]["e4b"]["bytes"] = 125e6 * 500                                                                          # at 1 Gbit/s e4b would take 1400
    assert by(R.read(RACE, b, {}))["unsloth"]["verdict"] == "undecided"


def test_one_miss_leaves_counts_and_no_word_on_speed():
    b = boxes()
    b[3]["sides"]["unsloth"]["loss"] = 0.21
    got = R.read(RACE, b, {})
    assert by(got)["unsloth"]["times"] is None and "e4b reached the level in 6 of 6 runs and Unsloth in 5, so their times are not compared" in got["headline"][0]
    assert by(got)["axolotl"]["faster"] == "axolotl"                                                                       # each side is judged for itself
    b = boxes()
    b[3]["sides"]["unsloth"]["right"] = 81                                                                                 # 41 of 821 is just under five points
    assert by(R.read(RACE, b, {}))["unsloth"]["verdict"] == "not compared"


def test_a_stop_needs_a_named_cause_and_the_cause_decides():
    b = boxes()
    b[0]["sides"]["e4b"].update(stop="train", loss=None, right=None)
    with pytest.raises(S.Refused, match="nobody has named the cause"):
        R.read(RACE, b, {})
    miss = R.read(RACE, b, {"b0": {"e4b": {"cause": "library", "why": "a crash"}}})
    assert [p["reached"]["e4b"] for p in miss["pairs"]] == [5, 5]                                                          # a crash in e4b is a miss like any other
    kit = {"b0": {"e4b": {"cause": "kit", "why": "a wrong path"}}}
    assert R.read(RACE, b, kit)["pairs"][0]["boxes"] == 5 and R.read(RACE, b, kit)["pairs"][0]["verdict"] == "not compared"
    again = {**copy.deepcopy(boxes()[0]), "id": "b0-again"}
    assert R.read(RACE, [*b, again], kit)["pairs"][0]["verdict"] == "faster"
    with pytest.raises(S.Refused, match="must not be run again"):
        R.read(RACE, [*boxes(), again], {})


def test_the_time_limit_is_neither_a_miss_nor_a_time():
    b = boxes()
    b[0]["sides"]["axolotl"].update(stop="limit", loss=None, right=None)
    got = R.read(RACE, b, {})
    assert got["runs"][0]["outcomes"]["axolotl"][0] == "incomplete" and by(got)["axolotl"]["verdict"] == "not compared"


def test_a_run_that_the_box_cut_short_did_not_miss_its_limit():
    b = boxes()
    b[0]["sides"]["axolotl"].update(stop="limit", cut_short=True, loss=None, right=None)
    with pytest.raises(S.Refused, match="nobody has named the cause"):
        R.outcome("axolotl", b[0], {}, 1.0)
    assert R.outcome("axolotl", b[0], {b[0]["id"]: {"axolotl": {"cause": "machine", "why": "the box ran out"}}}, 1.0)[0] == "void"


def test_what_a_box_needs_counts_the_untrained_model_among_the_scores():
    got = R.decide(dev())
    assert got["box_needs_s"] == 480 + sum(s["limit_s"] for s in got["sides"].values()) + 780 * (len(got["sides"]) + 1) and R.BOX_S - R.START_S == 5.8 * 3600


def test_form_comes_first_when_it_is_most_of_the_gain():
    b = boxes()
    for x in b:
        x["untrained"]["chat"] = 300                                                                                       # 260 of 460
    got = R.read(RACE, b, {})
    assert got["headline"][0].startswith("More than half of the gain") and "less time to the raw-prompt output than" in got["headline"][1]


def test_other_lengths_and_a_slow_start_are_said():
    race = copy.deepcopy(RACE)
    race["sides"]["unsloth"]["examples"] = 3000
    b = boxes()
    for x in b:
        x["sides"]["axolotl"]["first_update_s"] = 0.6 * x["sides"]["axolotl"]["whole_s"]
    got = R.read(race, b, {})
    assert "Unsloth 3,000" in got["headline"][-1] and "not the speed of the same work" in got["headline"][-1] and not got["may_say_trains_faster"]


def test_the_commands_read_and_write_files(tmp_path):
    for side, d in dev().items():
        (tmp_path / f"{side}.json").write_text(json.dumps({"side": side, **d}))
    assert R.main(["decide", *(str(tmp_path / f"{s}.json") for s in S.SIDES), "--out", str(tmp_path / "race.json")]) == 0
    for x in boxes():
        (tmp_path / f"{x['id']}.json").write_text(json.dumps(x))
    assert R.main(["read", str(tmp_path / "race.json"), *(str(tmp_path / f"b{i}.json") for i in range(6)), "--out", str(tmp_path / "r.json")]) == 0
    assert json.loads((tmp_path / "r.json").read_text())["pairs"][0]["verdict"] == "faster"


def test_the_numbers_are_the_plans():
    for text in ("lies 90% of the way down", "with 95% of the way", "at least 5 points more", "to 0.001 in the loss", "no less than twice what its development box predicts", "six hours at most",
                 "the gap is at least 5%", "Its interval is 97.5%", "under 2%"):
        assert text in PLAN, text
    assert (R.WAY, R.SHORT_WAY, R.POINTS, R.SAME_LOSS, R.SLACK, R.BOX_S, R.GAP, S.TIE) == (0.90, 0.95, 5, 0.001, 2.0, 21600, 0.05, 0.02)
