# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The whole runs' settings, trials and two decisions (bench/wholeruns/whole_sides.py, whole_read.py)."""

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "wholeruns"))
import whole_read as R  # noqa: E402
import whole_sides as S  # noqa: E402

PLAN = " ".join((ROOT / "bench/fullpass/WHOLERUNS-PREREG.md").read_text(encoding="utf-8").split())
THIRD = " ".join((ROOT / "bench/fullpass/WHOLERUNS-AMENDMENT-3.md").read_text(encoding="utf-8").split())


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
    _, _, _, done = series("axolotl", [1000, 1000, 800, 700])
    assert done[2]["settings"]["fused_attn"] is False and done[3]["settings"] == {"kernel": "scattermoe", "backend": None, "fused_attn": True, "packing": True}


def test_the_first_change_that_runs_takes_the_place_of_a_start_that_does_not():
    kept, more, notes, done = series("axolotl", [None, 900, 910, None])
    assert more is None and kept["settings"]["kernel"] == "scattermoe" and kept["predicted_s"] == 905
    assert notes[0] == "the documented start: did not run to its end, not kept" and notes[-1].endswith("not kept")
    assert series("axolotl", [None, None, None])[0] is None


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
def test_e4b_answers_by_the_common_program_or_not_at_all():
    """The others have their own library to fall back on. e4b's would be another ruler for our own side."""
    same, other = {"common": "c", "base": {"digest": "a"}}, {"common": "c", "base": {"digest": "b"}}
    for side, without in (("e4b", None), ("unsloth", "own"), ("axolotl", "own")):
        assert S.scorer({"side": side, "facts": same}, "a") == "common"
        assert {S.scorer({"side": side, "facts": f}, "a") for f in (other, {"no_common_form": "x"}, {"base": same["base"]}, None)} == {without}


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
VERSIONS, TORCH = {"e4b": "1", "unsloth": "2", "axolotl": "3"}, {"torch": "2.14.1", "cuda": "13.0", "commit": "t"}


def dev():
    def run(n, loss, right, s, **k):
        return {"name": str(n) + ("-unpacked" if k.get("packing") is False else ""), "examples": n, "loss": loss, "right": right, "predicted_s": s, "settings": k, "stop": None, "why": None, "whose": None, "limit": False, "updates": n // 16, "facts": {"rows": n}}

    def box(side, pace, *runs):
        trials = [{"name": f"trial-{i}", "stop": None, "settings": {}, "predicted_s": 1} for i in (1, 2)]
        return {"side": side, "versions": VERSIONS, "torch": TORCH, "base": {"digest": "d", "loss": 1.0, "right": 20 if side == "e4b" else None}, "pace_s": pace, "trials": trials, "runs": list(runs), "gradients": {}, "snapshots": ["m@c0", "copy@c0"], "done": True}
    return {"e4b": box("e4b", 100, run(3000, 0.10, 300, 2000), run(1000, 0.12, 280, 1200)),
            "unsloth": box("unsloth", 200, run(3000, 0.20, 200, 1800, packing=None), run(3000, 0.10, 300, 1900, packing=False), run(1000, 0.40, 200, 900)),
            "axolotl": box("axolotl", 100, run(3000, 0.12, 290, 1000), run(1000, 0.13, 280, 700))}


def test_the_worse_competitor_sets_the_target_and_our_adapter_does_not():
    d = dev()
    got = R.decide(d, {})
    assert got["race"] and got["set_by"] == "axolotl" and got["target"] == pytest.approx(1 - 0.9 * 0.88)                  # Unsloth's better run is at 0.10
    d["e4b"]["runs"][0]["loss"] = 0.19
    assert R.decide(d, {})["target"] == got["target"]


def test_no_race_until_the_published_packages_are_the_files_that_ran():
    ran = {p: {"version": "1", "commit": p[0] * 40, "from": "git", "files": 3, "sha256": "s"} for p in ("experts4bit-qlora", "grouped-nf4-gemm")}
    d = {s: {**b, "commits": {p: v["commit"] for p, v in ran.items()}, "proof": ran if s == "e4b" else None} for s, b in dev().items()}
    out = {p: {**v, "from": "the index"} for p, v in ran.items()}
    assert R.decide(d, {}, out)["race"] and R.decide(d, {}, out)["commits"] == d["e4b"]["commits"]
    got = R.decide(d, {})
    assert got["race"] is None and "have not been held against them" in got["why"]
    for wrong in (ran, {**out, "grouped-nf4-gemm": {**out["grouped-nf4-gemm"], "sha256": "t"}}, {"experts4bit-qlora": out["experts4bit-qlora"]}):
        got = R.decide(d, {}, wrong)
        assert got["race"] is None and "other files. That box is void and is repeated" in got["why"]
    d["axolotl"]["commits"] = None
    with pytest.raises(S.Refused, match="did not run the same commits"):
        R.decide(d, {}, out)


def test_a_trial_on_a_busier_machine_is_named_and_decides_nothing():
    def notes(*busy, s=(1000, 1000, 900, 900, 700)):
        settings = [S.START["e4b"]] * 2
        for change, better in zip(S.CHANGES["e4b"], (True, False, True), strict=True):
            settings.append({**(settings[-1] if better or len(settings) < 4 else settings[-2]), **change})
        settings[4] = {**settings[2], **S.CHANGES["e4b"][2]}                                                               # the second change was not kept
        done = [{"settings": a, "predicted_s": b, "card": {"busy": c}} for a, b, c in zip(settings, s, busy, strict=True)]
        kept, _, said = S.replay("e4b", done)
        return kept, said[1:]
    quiet, plain = notes(2, 4, 7, 7, 7)
    assert not any("busy" in n for n in plain)             # exactly 4 above the mean of 3 is not busier
    kept, said = notes(2, 4, 7.1, 20, 3)
    assert kept == quiet and [("ON A BUSIER MACHINE" in n) for n in said] == [True, True, False] and "7.1 busy threads against 3.0" in said[0] and "not kept (ON A BUSIER" in said[1]
    assert all("how busy the machine was is not known" in n for n in notes(None, 4, 7, 7, 7)[1])
    assert f"if more than {S.BUSIER} threads above the mean of the documented start's two runs were busy" in PLAN


def test_the_shortest_passing_run_is_raced_and_1000_examples_need_95_percent():
    got = R.decide(dev(), {})["sides"]
    assert {s: v["examples"] for s, v in got.items()} == {"e4b": 1000, "unsloth": 3000, "axolotl": 1000} and got["unsloth"]["predicted_s"] == 1800
    d = dev()
    d["e4b"]["runs"][1]["loss"] = 0.17                                                                                     # under the target of 0.208, over 0.164
    assert R.decide(d, {})["sides"]["e4b"]["examples"] == 3000


def test_the_limit_is_twice_the_prediction_on_the_slowest_box():
    got = R.decide(dev(), {})["sides"]
    assert (got["e4b"]["limit_s"], got["unsloth"]["limit_s"]) == (2 * 1200 * 2, 2 * 1800)


def test_no_race_without_one_base_a_target_or_the_room():
    d = dev()
    d["axolotl"]["base"] = {"digest": "d", "loss": 1.0011, "right": 20}
    assert R.decide(d, {})["race"] is None and "not the same" in R.decide(d, {})["why"]
    d = dev()
    for s in ("unsloth", "axolotl"):
        for r in d[s]["runs"]:
            r["right"] = 39                                                                                                # 19 of 400 is under five points
    assert "nothing sets a target" in R.decide(d, {})["why"]
    d["unsloth"]["runs"][1]["right"] = 40
    assert R.decide(d, {})["set_by"] == "unsloth" and R.decide(d, {})["not_raced"] == {"axolotl": "no run of its own passed"}
    d = dev()
    for r in d["unsloth"]["runs"]:
        r["predicted_s"] = 8000
    assert R.decide(d, {})["race"] is None and "and a box has 5.7" in R.decide(d, {})["why"]


def blank(d, side, *names, **k):
    for r in d[side]["trials"] + d[side]["runs"]:
        if r["name"] in names:
            r.update({"whose": side, **(k or {"loss": None, "right": None, "why": "exit code 1"})})
    return d


def cause(kind, side="axolotl", *what):
    return {side: {w: {"cause": kind, "why": "read in the log"} for w in what}}


@pytest.mark.parametrize("side, name, change, what", [("axolotl", "3000", {}, "score 3000"), ("unsloth", "1000", {}, "score 1000"), ("e4b", "3000", {"stop": "train", "loss": None, "right": None}, "3000"),
                                                      ("unsloth", "trial-2", {"stop": "fetch"}, "trial-2"), ("axolotl", "3000", {"loss": float("nan")}, "score 3000")])
def test_nothing_is_decided_while_something_is_missing_without_a_cause(side, name, change, what):
    """One blank score moved the target from 0.208 to 0.190, and nothing refused."""
    d = blank(dev(), side, name, **change)
    with pytest.raises(S.Refused, match=f"{side}, {what}: .*nobody has named the cause"):
        R.decide(d, {})
    for kind in S.VOID:                                                                                                    # not the library's doing: measured again, and nothing decided from what is left
        with pytest.raises(S.Refused, match="that box is run again before anything is decided"):
            R.decide(d, cause(kind, side, what))
    got = R.decide(d, cause("library", side, what))
    assert got["race"] and got["causes"][side][what]["cause"] == "library"


@pytest.mark.parametrize("facts", [None, {"rows": None}])
def test_a_count_that_we_lost_is_no_librarys_doing(facts):
    with pytest.raises(S.Refused, match="axolotl, rows 1000: .*our kit's, so that box is run again"):
        R.decide(blank(dev(), "axolotl", "1000", facts=facts), cause("library", "axolotl", "rows 1000"))


def test_a_loss_that_is_no_number_moves_no_target():
    """It counted as a score, and the target went from 0.208 to 0.190."""
    d = blank(dev(), "axolotl", "3000", loss=float("nan"))
    got = R.decide(d, cause("library", "axolotl", "score 3000"))
    assert got["set_by"] == "unsloth" and got["target"] == pytest.approx(0.19) and got["sides"]["axolotl"]["examples"] == 1000       # only once somebody has said that it was the library
    d = dev()
    d["unsloth"]["base"] = {"digest": "d", "loss": float("nan"), "right": 20}
    assert R.decide(d, {})["race"] is None


def test_a_failure_of_another_sides_library_never_removes_this_side():
    """Unsloth's scores were all home, e4b's run for the pace crashed on that box, and the race was held without Unsloth."""
    d = dev()
    d["unsloth"] = {**d["unsloth"], "done": False, "stopped": {"why": "pace: e4b's documented start stopped at first update", "whose": "e4b", "limit": False, "code": 1}}
    for kind in S.MISS:
        with pytest.raises(S.Refused, match="it was not Unsloth's program but e4b's, so that box is run again"):
            R.decide(d, cause(kind, "unsloth", "box"))
    d["unsloth"]["stopped"]["whose"] = "unsloth"
    assert R.decide(d, cause("library", "unsloth", "box"))["not_raced"] == {"unsloth": "its box stopped: read in the log"}
    d = blank(dev(), "unsloth", "1000", loss=None, right=None, why="exit code 1", whose="e4b")                              # the common program is e4b's
    with pytest.raises(S.Refused, match="unsloth, score 1000: .*not Unsloth's program but e4b's"):
        R.decide(d, cause("library", "unsloth", "score 1000"))


@pytest.mark.parametrize("name, change, what", [("trial-1", {"stop": "limit"}, "trial-1"), ("3000", {"loss": None, "right": None, "why": "score-3000: time limit"}, "score 3000")])
def test_what_our_own_time_limit_stopped_is_run_again(name, change, what):
    d = blank(dev(), "axolotl", name, limit=True, **change)
    for kind in S.MISS:
        with pytest.raises(S.Refused, match="our own time limit stopped it, so that box is run again"):
            R.decide(d, cause(kind, "axolotl", what))


def test_a_competitor_that_lost_every_score_is_not_dropped_in_silence():
    d = blank(dev(), "axolotl", "3000", "1000")
    with pytest.raises(S.Refused, match="nobody has named the cause"):
        R.decide(d, cause("library", "axolotl", "score 3000"))
    got = R.decide(d, cause("instructions", "axolotl", "score 3000", "score 1000"))
    assert got["not_raced"] == {"axolotl": "no run of its own passed"} and [b["order"] for b in got["boxes"]] == [["e4b", "unsloth"], ["unsloth", "e4b"]] * 3


def test_a_check_without_an_answer_does_not_cost_e4b_its_settings_in_silence():
    d = dev()
    d["e4b"]["gradients"] = {"start": {"answer": "hold", "why": None}, "chosen": {"answer": None, "why": "the box could not run it"}}
    with pytest.raises(S.Refused, match="e4b, check: no answer from the gradient check"):
        R.decide(d, {})
    d["e4b"]["gradients"]["chosen"].update(answer="too far", why="check-2: the output of a is 0.3 away")
    got = R.decide(d, {})
    assert got["race"] is None and "no bar has been fixed" in got["why"] and "the output of a is 0.3 away" in got["why"]              # the box went on, and no race rests on it
    d["e4b"]["gradients"]["chosen"]["answer"] = "differ"
    assert R.decide(d, {})["race"]
    d["unsloth"]["snapshots"] = []
    with pytest.raises(S.Refused, match="unsloth, models: no record"):
        R.decide(d, {})


def test_a_box_that_stopped_needs_its_cause_too():
    d = dev()
    d["axolotl"] = {"side": "axolotl", "stopped": {"why": "install-axolotl: exit code 1", "whose": "axolotl", "limit": False, "code": 11}}
    with pytest.raises(S.Refused, match="axolotl, box: install-axolotl: exit code 1, and nobody"):
        R.decide(d, {})
    with pytest.raises(S.Refused, match="run again"):
        R.decide(d, cause("box", "axolotl", "box"))
    got = R.decide(d, cause("library", "axolotl", "box"))
    assert got["race"] and set(got["sides"]) == {"e4b", "unsloth"} and got["not_raced"] == {"axolotl": "its box stopped: read in the log"}
    del d["unsloth"]["done"]
    with pytest.raises(S.Refused, match="unsloth, box: it did not finish"):
        R.decide(d, cause("library", "axolotl", "box"))
    d = dev()
    d["e4b"]["stopped"] = {"why": "x", "whose": "e4b"}
    assert R.decide(d, cause("library", "e4b", "box"))["race"] is None


def test_boxes_of_other_releases_or_builds_are_not_put_together():
    for what, other in (("versions", {**VERSIONS, "axolotl": "4"}), ("torch", {**TORCH, "cuda": "12.8"})):
        d = dev()
        d["unsloth"][what] = other
        with pytest.raises(S.Refused, match=f"the same {what}"):
            R.decide(d, {})


def test_the_race_is_written_down_whole():
    got = R.decide(dev(), {})
    assert got["versions"] == VERSIONS and got["torch"] == TORCH and got["untrained"] == {"loss": 1.0, "digest": "d"} and got["boxes"] == S.boxes(S.SIDES)
    assert got["sides"]["unsloth"] == {"settings": {"packing": None}, "examples": 3000, "updates": 187, "rows": 3000, "predicted_s": 1800, "limit_s": 3600, "snapshots": ["m@c0", "copy@c0"]}


@pytest.mark.parametrize("sides", [S.SIDES, ("e4b", "unsloth"), ("e4b", "axolotl")])
def test_six_boxes_are_balanced_with_two_sides_as_with_three(sides):
    got = S.boxes(sides)
    assert [b["seed"] for b in got] == [1, 2, 3, 4, 5, 6] and all(sorted(b["order"]) == sorted(sides) for b in got)
    for a in sides:
        for b in set(sides) - {a}:
            assert sum(x["order"].index(a) < x["order"].index(b) for x in got) == 3


# ---- the limits of a development box -------------------------------------------------------------------------------------------------
def test_every_step_of_a_development_box_fits_into_its_hours():
    """Unsloth's limits alone allowed nine hours in a box of 5.8."""
    for side in S.SIDES:
        assert S.seconds(S.schedule(side)) + S.START_S + S.END_S <= S.BOX_S, side
    left = S.BOX_S - S.seconds(S.schedule("unsloth")) - S.START_S - S.END_S
    assert f"with every step at its limit, {left} seconds of the six hours are left" in THIRD                              # how far a limit can be raised there
    assert max(S.schedule("unsloth").count(n) for n in (3000, 1000)) == 2 and S.schedule("axolotl").count("3000 axolotl") == 1
    assert S.schedule("unsloth").count("fetch 61 GB") == 2 and "fetch 18 GB" not in S.schedule("unsloth") and "untrained loss" in S.schedule("unsloth") and "untrained development" in S.schedule("e4b")


def test_the_untrained_models_answers_are_counted_once_and_only_for_the_same_model():
    d = dev()
    assert d["unsloth"]["base"]["right"] is None and R.decide(d, {})["race"]
    d["e4b"]["base"]["right"] = 390                        # then no adapter gains five points on any side
    assert R.decide(d, {})["why"] == "neither competitor's adapter gained five points, so nothing sets a target"
    d = dev()
    d["unsloth"]["base"]["digest"] = "another"
    assert "not the same on the development boxes" in R.decide(d, {})["why"] and R.decide(d, {})["race"] is None


# ---- the race ----------------------------------------------------------------------------------------------------------------------
def plan(sides=S.SIDES, **examples):
    one = {"settings": {"a": 1}, "examples": 1000, "updates": 62, "rows": 1000, "limit_s": 5000, "snapshots": ["m@c0"]}
    return {"race": True, "target": 0.2, "versions": VERSIONS, "torch": TORCH, "untrained": {"loss": 1.0, "digest": "d"}, "boxes": S.boxes(sides), "sides": {s: {**one, "examples": examples.get(s, 1000)} for s in sides}}


RACE = plan()


def boxes(e4b=1000.0, unsloth=1200.0, axolotl=900.0, wobble=(0.99, 1.0, 1.01, 1.0, 0.99, 1.01), race=RACE):
    out = []
    for i, b in enumerate(race["boxes"]):
        now, sides = 0.0, {}
        for side in b["order"]:
            s = {"e4b": e4b, "unsloth": unsloth * wobble[i], "axolotl": axolotl * wobble[i]}[side]
            sides[side] = {"stop": None, "began_s": now, "whole_s": s, "install_s": 100, "first_update_s": 0.4 * s, "training_s": s / 2, "downloading_s": 100, "bytes": 125e6 * 100, "loss": 0.1, "right": 500, "parsed": 800, "why": None, "whose": None, "limit": False, "cut_short": False, "card": {"mhz": 2800.0, "watts": 500.0, "celsius": 60.0},
                           "version": VERSIONS[side], "torch": TORCH, "seed": b["seed"], "settings": {"a": 1}, "examples": race["sides"][side]["examples"], "updates": 62, "limit_s": 5000, "snapshots": ["m@c0"], "facts": {"rows": 1000, "packed": True}}
            now += s + 5
        out.append({"id": f"b{i}", "mark": f"m{i}", **b, "versions": VERSIONS, "done": True, "untrained": {"raw": 40, "chat": 100, "raw_parsed": 700, "chat_parsed": 750, "loss": 1.0, "digest": "d"}, "sides": sides})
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
    b[0]["sides"]["e4b"].update(stop="train", loss=None, right=None, whose="e4b")
    with pytest.raises(S.Refused, match="nobody has named the cause"):
        R.read(RACE, b, {})
    miss = R.read(RACE, b, {"b0": {"e4b": {"cause": "library", "why": "a crash"}}})
    assert [p["reached"]["e4b"] for p in miss["pairs"]] == [5, 5]                                                          # a crash in e4b is a miss like any other
    kit = {"b0": {"e4b": {"cause": "kit", "why": "a wrong path"}}}
    assert R.read(RACE, b, kit)["pairs"][0]["boxes"] == 5 and R.read(RACE, b, kit)["pairs"][0]["verdict"] == "not compared"
    again = {**copy.deepcopy(boxes()[0]), "id": "b0-again", "mark": "another"}
    assert R.read(RACE, [*b, again], kit)["pairs"][0]["verdict"] == "faster"
    with pytest.raises(S.Refused, match="must not be run again"):
        R.read(RACE, [*boxes(), again], {})


def test_a_finished_run_without_a_score_needs_a_cause_too():
    """It raised a TypeError, with a cause named or without."""
    b = boxes()
    b[2]["sides"]["axolotl"].update(loss=None, right=None, why="exit code 1", whose="axolotl")
    with pytest.raises(S.Refused, match="b2, axolotl: no score: exit code 1, and nobody"):
        R.read(RACE, b, {})
    assert by(R.read(RACE, b, cause("library", "b2", "axolotl")))["axolotl"]["reached"] == {"e4b": 6, "axolotl": 5}
    assert by(R.read(RACE, b, cause("machine", "b2", "axolotl")))["axolotl"]["boxes"] == 5
    for change in ({"whose": "e4b"}, {"limit": True}):     # another side's program, or our own limit: no miss of Axolotl's
        c = copy.deepcopy(b)
        c[2]["sides"]["axolotl"].update(change)
        got = R.read(RACE, c, cause("library", "b2", "axolotl"))
        assert by(got)["axolotl"]["boxes"] == 5 and got["runs"][-1]["void"] and by(got)["axolotl"]["reached"]["axolotl"] == 5
    b[2]["sides"]["axolotl"].update(loss=float("nan"), right=500, why=None)
    with pytest.raises(S.Refused, match="b2, axolotl: no score: nan, and nobody"):
        R.read(RACE, b, {})


def test_without_a_count_of_rows_nobody_is_called_faster():
    """The missing count was skipped, and e4b was still named the faster one."""
    for facts in (None, {"rows": None}):
        b = boxes()
        b[4]["sides"]["unsloth"]["facts"] = facts
        got = R.read(RACE, b, {})
        assert (by(got)["unsloth"]["verdict"], by(got)["unsloth"]["faster"], by(got)["unsloth"]["times"]) == ("not compared", None, None) and by(got)["axolotl"]["faster"] == "axolotl"
        assert "the rows that Unsloth trained on are not known for each, so their times are not compared" in got["headline"][0]


def test_the_answers_that_are_calls_stand_beside_the_right_ones():
    got = R.read(RACE, boxes(), {})["runs"][0]["answers"]
    assert got == {"untrained, raw": [700, 40], "untrained, chat": [750, 100], "e4b": [800, 500], "unsloth": [800, 500], "axolotl": [800, 500]}


def test_a_slow_card_is_named_and_nothing_hangs_on_it():
    b = boxes()
    before = R.read(RACE, b, {})
    b[3]["sides"]["axolotl"]["card"] = {"mhz": 2699.0, "watts": 400.0, "celsius": 80.0}
    b[4]["sides"]["axolotl"]["card"] = None
    got = R.read(RACE, b, {})
    assert before["slow_cards"] == {} and got["slow_cards"] == {"b3": {"unsloth": 2800.0, "axolotl": 2699.0, "e4b": 2800.0}} and [got["pairs"], got["headline"]] == [before["pairs"], before["headline"]]


@pytest.mark.parametrize("change", [{"untrained": None, "untrained_why": "exit code 1"}, {"done": False, "untrained": None, "sides": {}}, {"lost": True}, {"untrained": {"raw": 40, "chat": 100, "loss": 1.0, "digest": "x"}},
                                    {"untrained": {"raw": 40, "chat": 100, "loss": 1.1, "digest": "d"}}, {"untrained": {"raw": 40, "chat": 100, "loss": float("nan"), "digest": "d"}}])
def test_a_box_that_is_lost_or_has_another_base_is_void_and_never_a_result(change):
    b = boxes()
    b[4].update(change)
    if change.get("lost"):
        b[4] = {k: b[4][k] for k in ("id", "order", "seed", "lost")}                                                       # nothing came home from it
    with pytest.raises(S.Refused, match="b4, box: .*nobody has named the cause"):
        R.read(RACE, b, {})
    with pytest.raises(S.Refused, match="no library's doing"):
        R.read(RACE, b, cause("library", "b4", "box"))
    got = R.read(RACE, b, cause("machine", "b4", "box"))
    assert [p["verdict"] for p in got["pairs"]] == ["not compared"] * 2 and got["runs"][-1]["void"] and got["runs"][-1]["outcomes"]["box"][0] == "void"
    again = {**boxes()[4], "id": "b4-again", "mark": "another"}
    assert R.read(RACE, [*b, again], cause("machine", "b4", "box"))["pairs"][0]["verdict"] == "faster"


@pytest.mark.parametrize("side, change, said", [
    ("e4b", {"version": "0"}, "another release"), ("e4b", {"settings": {"a": 2}}, "other settings"), ("e4b", {"examples": 480}, "another length"), ("e4b", {"updates": 3}, "another number of updates"),
    ("unsloth", {"torch": {**TORCH, "cuda": "12.8"}}, "another build of torch"), ("unsloth", {"seed": 9}, "another seed"), ("axolotl", {"limit_s": 9000}, "another time limit"),
    ("axolotl", {"facts": {"rows": 480}}, "another number of rows"), ("axolotl", {"snapshots": ["m@c1"]}, "another model on the server"), ("axolotl", {"snapshots": []}, "another model on the server")])
def test_a_receipt_of_another_race_is_refused(side, change, said):
    """e4b's receipts of another version, with other settings, 480 examples and 3 updates still named a faster side."""
    b = boxes()
    b[1]["sides"][side].update(change)
    with pytest.raises(S.Refused, match=f"b1 is not of this race: {side}: {said}"):
        R.read(RACE, b, {})


def test_one_boxs_result_is_not_another_boxs():
    """A copy under another order and seed was taken for a second box."""
    b = boxes()
    b[1] = {**copy.deepcopy(b[0]), "id": "b1", **RACE["boxes"][1]}
    with pytest.raises(S.Refused, match="b1 is not of this race: the sides did not run in its order"):
        R.read(RACE, b, {})
    b = boxes()
    b[1]["mark"] = "m0"
    with pytest.raises(S.Refused, match="handed in twice"):
        R.read(RACE, b, {})
    b = boxes()
    b[1]["versions"] = {**VERSIONS, "e4b": "0"}
    with pytest.raises(S.Refused, match="other releases"):
        R.read(RACE, b, {})
    b = boxes()
    b[1]["seed"] = 7
    with pytest.raises(S.Refused, match="no box with this order and seed"):
        R.read(RACE, b, {})
    with pytest.raises(S.Refused, match="no box for"):
        R.read(RACE, boxes()[:5], {})


def test_a_race_of_two_sides_can_be_read():
    """Two sides have two orders, and six were asked for."""
    two = plan(("e4b", "unsloth"))
    got = R.read(two, boxes(race=two), {})
    assert [(p["other"], p["verdict"], p["boxes"]) for p in got["pairs"]] == [("unsloth", "faster", 6)] and got["runs"][0]["rows"] == {"e4b": 1000, "unsloth": 1000}


def test_the_time_limit_is_neither_a_miss_nor_a_time():
    b = boxes()
    b[0]["sides"]["axolotl"].update(stop="limit", loss=None, right=None, whose="axolotl")
    with pytest.raises(S.Refused, match="b0, axolotl: stopped at limit, and nobody has named the cause"):
        R.read(RACE, b, {})
    got = R.read(RACE, b, cause("library", "b0", "axolotl"))
    assert got["runs"][0]["outcomes"]["axolotl"][0] == "incomplete" and by(got)["axolotl"]["verdict"] == "not compared"


@pytest.mark.parametrize("kind", S.VOID)
def test_a_side_held_up_by_the_network_voids_the_box(kind):
    """The plan said so, and the program called it incomplete without asking."""
    b = boxes()
    b[0]["sides"]["axolotl"].update(stop="limit", loss=None, right=None, whose="axolotl")
    got = R.read(RACE, b, cause(kind, "b0", "axolotl"))
    assert got["runs"][-1]["void"] and [p["boxes"] for p in got["pairs"]] == [5, 5]
    assert by(R.read(RACE, [*b, {**copy.deepcopy(boxes()[0]), "id": "b0-again", "mark": "another"}], cause(kind, "b0", "axolotl")))["axolotl"]["faster"] == "axolotl"


def test_a_run_that_the_box_cut_short_did_not_miss_its_limit():
    b = boxes()
    b[0]["sides"]["axolotl"].update(stop="limit", cut_short=True, loss=None, right=None)
    with pytest.raises(S.Refused, match="nobody has named the cause"):
        R.outcome("axolotl", b[0], {}, 1.0)
    assert {R.outcome("axolotl", b[0], cause(kind, b[0]["id"], "axolotl"), 1.0)[0] for kind in ("machine", "library")} == {"void"}


def test_what_a_box_needs_counts_the_untrained_model_among_the_scores():
    got = R.decide(dev(), {})
    assert got["box_needs_s"] == S.seconds(S.race_schedule(S.SIDES)) + sum(s["limit_s"] for s in got["sides"].values()) and S.race_schedule(S.SIDES).count("held") == 3 and "untrained held" in S.race_schedule(S.SIDES)


def test_form_comes_first_when_it_is_most_of_the_gain():
    b = boxes()
    for x in b:
        x["untrained"]["chat"] = 300                                                                                       # 260 of 460
    got = R.read(RACE, b, {})
    assert got["headline"][0].startswith("More than half of the gain") and "less time to the raw-prompt output than" in got["headline"][1]


def test_other_lengths_and_a_slow_start_are_said():
    race = plan(unsloth=3000)
    b = boxes(race=race)
    for x in b:
        x["sides"]["axolotl"]["first_update_s"] = 0.6 * x["sides"]["axolotl"]["whole_s"]
    got = R.read(race, b, {})
    assert "Unsloth 3,000" in got["headline"][-1] and "not the speed of the same work" in got["headline"][-1] and not got["may_say_trains_faster"]


def test_the_commands_read_and_write_files(tmp_path):
    (tmp_path / "causes.json").write_text(json.dumps(cause("library", "axolotl", "trial-1")))
    for side, d in blank(dev(), "axolotl", "trial-1", stop="first update").items():
        (tmp_path / f"{side}.json").write_text(json.dumps(d))
    files = [str(tmp_path / f"{s}.json") for s in S.SIDES]
    assert R.main(["decide", *files, "--causes", str(tmp_path / "causes.json"), "--out", str(tmp_path / "race.json")]) == 0
    race = json.loads((tmp_path / "race.json").read_text())
    for x in boxes(race=race):
        for side, r in x["sides"].items():
            r.update({k: race["sides"][side][k] for k in ("settings", "updates", "limit_s")}, facts={"rows": race["sides"][side]["rows"]})
        (tmp_path / f"{x['id']}.json").write_text(json.dumps(x))
    assert R.main(["read", str(tmp_path / "race.json"), *(str(tmp_path / f"b{i}.json") for i in range(6)), "--out", str(tmp_path / "r.json")]) == 0
    assert json.loads((tmp_path / "r.json").read_text())["pairs"][0]["verdict"] == "faster"


def test_the_numbers_are_the_plans():
    assert "below 2,700 MHz under load is named" in PLAN and R.SLOW_MHZ == 2700
    for text in ("lies 90% of the way down", "with 95% of the way", "at least 5 points more", "to 0.001 in the loss", "no less than twice what its development box predicts", "six hours at most",
                 "the gap is at least 5%", "Its interval is 97.5%", "under 2%"):
        assert text in PLAN, text
    assert (R.WAY, R.SHORT_WAY, R.POINTS, R.SAME_LOSS, R.SLACK, S.BOX_S, R.GAP, S.TIE) == (0.90, 0.95, 5, 0.001, 2.0, 21600, 0.05, 0.02)
