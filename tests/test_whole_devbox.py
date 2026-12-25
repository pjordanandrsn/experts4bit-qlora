# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The development boxes of the whole runs (bench/wholeruns/whole_box.py, ``dev``), with test_whole_box.py's stand-ins for the three libraries."""

import json
import os
import time

import pytest
import test_whole_box as stand
from test_whole_box import BUILD, QWEN, READY, TORCH, B, C, R, W, log, new

box = stand.box


# ---- a development box: first what everything rests on --------------------------------------------------------------------------------
def test_everything_is_installed_before_anything_is_fetched(box):
    """The first box shows that all three can be installed at all, on one build of torch, with the full lists of what they brought."""
    d = B.dev(box, "e4b")
    assert box.installed() == ["e4b", "unsloth", "axolotl"] and d["torch"] == BUILD and d["done"]
    assert box.steps[:8] == ["install-e4b", "packages-e4b", "uv", "deepspeed", "install-unsloth", "packages-unsloth", "install-axolotl", "packages-axolotl"] and box.steps[8:11] == ["data", "rows", "load-e4b-1"]
    assert all(json.loads((box.receipts / f"packages-{s}.json").read_text(encoding="utf-8")) for s in W.SIDES)


def test_the_other_boxes_install_their_own_side_and_the_kits(box, monkeypatch):
    step = box.step
    monkeypatch.setattr(box, "step", lambda name, *a, **k: B.W.require((box.receipts / "begun.json").is_file() is name.startswith(("load", "score", "check")), name) or step(name, *a, **k))
    B.dev(box, "axolotl")                                  # begun.json is there from the first model on, which our own code loads, and not a step sooner
    assert box.installed() == ["e4b", "axolotl"] and "deepspeed" not in box.steps


@pytest.mark.parametrize("other", [TORCH.replace("13.0", "12.8"), TORCH.replace("abc", "abd"), ""])
def test_another_build_of_torch_ends_the_box_before_a_model_is_fetched(box, other):
    box.torch("unsloth", other)
    with pytest.raises(B.Stop, match="not the same build") as e:
        B.dev(box, "e4b")
    assert e.value.code == B.NOT_INSTALLED and "data" not in box.steps and not (box.receipts / "begun.json").exists() and set(json.loads((box.receipts / "torch.json").read_text(encoding="utf-8"))) == set(W.SIDES)


def test_an_install_that_fails_ends_the_box_and_says_whose(box, monkeypatch):
    monkeypatch.setitem(W.INSTALL, "axolotl", ("exit 7",))
    with pytest.raises(B.Stop, match="install-axolotl: exit code 7") as e:
        B.dev(box, "e4b")
    assert e.value.code == B.NOT_INSTALLED and "data" not in box.steps
    monkeypatch.setitem(W.LIMIT_S, "install axolotl", 0.3)
    monkeypatch.setitem(W.INSTALL, "axolotl", ("sleep 0.2", "sleep 0.2", "sleep 20"))
    with pytest.raises(B.Stop, match="install-axolotl: time limit") as e:
        B.dev(new(box.work.parent / "again", box.kit), "e4b")
    assert e.value.code == B.NOT_INSTALLED


def test_the_untrained_model_is_scored_before_the_first_trial_and_the_first_trained_one_after_it(box):
    """Scoring first ran after every training, so a fault in it cost them all."""
    B.dev(box, "axolotl")
    order = [s for s in box.steps if s.startswith(("load", "score"))]
    assert order[:4] == ["load-axolotl-1", "load-e4b-2", "score-untrained", "score-few-trial-1"] and [x[2] for x in log("score")][:3] == [None, "trial-1", "3000"]
    assert [x[1] for x in log("score")] == ["untrained", "own", "own", "own"] and log("score")[1][3:5] == ["few", str(box.work / "axolotl/env")]


@pytest.mark.parametrize("which, trained", [("development None", 0), ("few trial-1", 1)])
def test_a_score_that_cannot_be_read_stops_the_box_before_more_is_paid_for(box, monkeypatch, which, trained):
    monkeypatch.setenv("FAKE_SCORE", which)
    with pytest.raises(B.Stop, match="score-") as e:
        B.dev(box, "unsloth")
    assert e.value.code == B.NOT_READ and len([x for x in log("unsloth") if x[3] == "train"]) == trained


def test_e4bs_start_passes_the_gradient_check_before_anything_is_trained(box, monkeypatch):
    monkeypatch.setenv("FAKE_CHECK", json.dumps(W.START["e4b"]))
    monkeypatch.setenv("FAKE_SAYS", "VOID")
    with pytest.raises(B.Stop, match="e4b's documented start") as e:
        B.dev(box, "e4b")
    assert e.value.code == B.NOT_READ and [x[3] for x in log("e4b")] == ["load", "check"]
    kept = json.loads((box.receipts / "dev-e4b.json").read_text(encoding="utf-8"))
    assert kept["gradients"]["start"]["answer"] is None and json.loads((box.receipts / "check-1.json").read_text(encoding="utf-8"))["wrong"] == ["w"]


def test_a_step_that_the_box_itself_cuts_off_is_nobodys_failure(box):
    box.until = time.monotonic() + 0.4
    with pytest.raises(B.Stop, match="the box's hours ran out") as e:
        box.step("slow", "sleep 20", dict(os.environ), "trial")
    assert e.value.code == B.OUT_OF_TIME
    box.until = time.monotonic() + 1000
    W_LIMIT = {**W.LIMIT_S, "trial": 0.3}
    with pytest.MonkeyPatch.context() as m, pytest.raises(B.Stop, match="slow: time limit") as e:
        m.setattr(W, "LIMIT_S", W_LIMIT)
        box.step("slow", "sleep 20", dict(os.environ), "trial")
    assert e.value.code == B.STOPPED


def test_a_trial_that_the_box_cuts_off_does_not_count_as_a_setting_that_lost(box, monkeypatch):
    real = C.train

    def train(side, settings, **k):
        run = real(side, settings, **k)
        if k["examples"] == 480 and len([x for x in log("unsloth") if x[3] == "train"]) == 3:
            box.until = time.monotonic()                   # the third trial met the end of the box
            return {**run, "stop": "limit"}
        return run
    monkeypatch.setattr(C, "train", train)
    with pytest.raises(B.Stop, match="trial-3: the box's hours ran out") as e:
        B.dev(box, "unsloth")
    assert e.value.code == B.OUT_OF_TIME and len(json.loads((box.receipts / "dev-unsloth.json").read_text(encoding="utf-8"))["trials"]) == 2


def test_a_model_that_did_not_come_is_asked_for_once_and_named(box, monkeypatch):
    step = B.Box.step

    def fails(self, name, argv, env, what, cwd=None, code=B.STOPPED, began=None):
        if what == "fetch 18 GB":
            box.steps.append(name)
            raise B.Stop(f"{name}: exit code 1")
        return step(self, name, argv, env, what, cwd, code, began)
    monkeypatch.setattr(B.Box, "step", fails)
    with pytest.raises(B.Stop, match="no setting of axolotl ran"):
        B.dev(box, "axolotl")
    d = json.loads((box.receipts / "dev-axolotl.json").read_text(encoding="utf-8"))
    assert [t["stop"] for t in d["trials"]] == ["fetch"] * 4 and "load-axolotl-1: exit code 1" in d["trials"][0]["why"] and sum(s.startswith("load-axolotl") for s in box.steps) == 1


# ---- a development box: trials, trainings and scores ---------------------------------------------------------------------------------
def test_unsloths_box(box):
    d = B.dev(box, "unsloth")
    trials = [x for x in log("unsloth") if x[2:4] == [480, "train"]]
    assert len(trials) == len(d["trials"]) == 6 and [x[1] for x in trials[:2]] == [W.START["unsloth"]] * 2 and trials[2][1]["backend"] == "unsloth_triton"
    assert [x[1]["model"] for x in log("unsloth") if x[3] == "load"] == [QWEN, READY] and d["snapshots"] == [f"{QWEN}@c0", f"{READY}@c0"]
    assert len({x[4] for x in trials}) == 6 and {x[5] for x in log("unsloth")} == {str(box.work / "unsloth/home/.cache/huggingface")}                    # empty homes, one set of model files
    assert {x[6] for x in log("unsloth")} == {str(box.work / "unsloth/env")} and {x[7] for x in log("unsloth") if x[3] == "train"} == {"1"}
    chosen = {**W.START["unsloth"], "backend": "unsloth_triton"}
    # six updates are fewer than 188, so both lengths once more without packing
    assert [(r["examples"], r["settings"]) for r in d["runs"]] == [(3000, chosen), (1000, chosen), (3000, {**chosen, "packing": False}), (1000, {**chosen, "packing": False})]
    assert [(x[1], x[3]) for x in log("score")] == [("untrained", "development"), ("common", "few")] + [("common", "development")] * 4 and all((r["how"], r["loss"], r["right"]) == ("common", 0.1, 300) for r in d["runs"])
    assert d["base"] == {"digest": "base", "loss": 1.0, "right": 20} and [r["facts"]["rows"] for r in d["runs"]] == [3000, 1000, 3000, 1000]
    # how fast the machine is: e4b's start, last of all, from the kit's environment and the files that are here already
    assert [x[1:4] for x in log("e4b")] == [[W.START["e4b"], 480, "load"], [W.START["e4b"], 480, "train"]] and log()[-1][0] == "e4b" and d["pace_s"] > 0
    assert {(x[5], x[6]) for x in log("e4b")} == {(str(box.work / "unsloth/home/.cache/huggingface"), str(box.work / "e4b/env"))}


@pytest.mark.parametrize("side", W.SIDES)
def test_no_box_takes_more_steps_than_its_hours_were_counted_for(box, monkeypatch, side):
    """Every step that the box really took, by the limit it had, against the list that the hours are made from."""
    took, one, step, train = [], [], B.Box.step, C.train
    monkeypatch.setattr(B.Box, "step", lambda self, name, argv, env, what, *a, began=None, **k: (took.append(what) if (name, began) not in one or began is None else None, one.append((name, began)), step(self, name, argv, env, what, *a, began=began, **k))[2])
    monkeypatch.setattr(C, "train", lambda *a, **k: (took.append({480: "trial"}.get(k["examples"], k["examples"])), train(*a, **k))[1])
    B.dev(box, side)
    counted = W.schedule(side)
    assert set(took) <= set(counted) and {n: took.count(n) for n in took if took.count(n) > counted.count(n)} == {}
    assert took.count("trial") >= 5


def test_e4bs_box_checks_the_gradients_of_what_it_chose(box):
    d = B.dev(box, "e4b")
    assert {k: g["answer"] for k, g in d["gradients"].items()} == {"start": "hold", "chosen": "hold"} and [(r["examples"], r["settings"]["micro_tokens"], r["how"]) for r in d["runs"]] == [(3000, 8192, "own"), (1000, 8192, "own")]
    assert [x[3] for x in log("e4b")] == ["load", "check"] + ["train"] * 5 + ["check"] + ["train"] * 2                      # no run of its own for the pace: the two starts are that
    assert d["pace_s"] == pytest.approx(sum(t["seconds"] for t in d["trials"][:2]) / 2) and [x[1] for x in log("score")] == ["untrained", "own", "own", "own"]
    assert {x[4] for x in log("score")} == {str(box.work / "e4b/env")}


@pytest.mark.parametrize("says, answer", [("DIFFER", "differ"), ("PASS", "differ"), ("VOID", None), ("nothing", None)])
def test_settings_that_fail_the_check_give_way_to_the_start_and_no_answer_is_no_failure(box, monkeypatch, says, answer):
    """A check that could not compare anything took e4b's settings away without a word. Now its cause has to be named."""
    monkeypatch.setenv("FAKE_CHECK", json.dumps({**W.START["e4b"], "micro_tokens": 8192, "accum": 1}))
    monkeypatch.setenv("FAKE_SAYS", says)
    d = B.dev(box, "e4b")
    assert d["gradients"]["chosen"]["answer"] == answer and all(r["settings"] == W.START["e4b"] for r in d["runs"]) and any("gradient check" in n for n in d["notes"])
    assert [w for w, _ in R.missing(d)] == ([] if answer else ["check"])


def test_a_check_or_score_with_the_checkouts_own_e4b_does_not_count(box, monkeypatch, tmp_path):
    for what in ("check", "untrained"):
        monkeypatch.setenv("FAKE_KIT", what)
        with pytest.raises(B.Stop, match="not from its release"):
            B.dev(new(tmp_path / what, box.kit), "e4b")


def test_axolotls_start_may_fail_and_what_it_merges_is_scored(box, monkeypatch):
    real = C.train

    def train(side, settings, **k):
        run = real(side, settings, **k)
        return {**run, "stop": "first update", "loss_at": [], "updates": 0} if side == "axolotl" and settings == W.START["axolotl"] else run
    monkeypatch.setattr(C, "train", train)
    d = B.dev(box, "axolotl")
    assert [t["stop"] for t in d["trials"]] == ["first update", None, None, None, None] and any(n == "the documented start: did not run to its end, not kept" for n in d["notes"])
    assert [(r["settings"]["backend"], r["settings"]["packing"]) for r in d["runs"]] == [("dequant", True)] * 2                                          # its packed row is an update of its own, so nothing is unpacked
    first = json.loads((box.receipts / "run-3000.json").read_text(encoding="utf-8"))
    assert first["result"].endswith("/merged") and set(first["parts_s"]) == {"train", "merge"} and [x[1:3] for x in log("score")] == [["untrained", None], ["own", "trial-2"], ["own", "3000"], ["own", "1000"]]
    assert first["facts"] == {"rows": 3000, "updates": 6, "packed": True, "packing_setting": True}


def test_a_pace_run_that_fails_loses_no_score(box, monkeypatch):
    monkeypatch.setenv("FAKE_FAILS", json.dumps(W.START["e4b"]))
    with pytest.raises(B.Stop, match="pace"):
        B.dev(box, "unsloth")
    d = json.loads((box.receipts / "dev-unsloth.json").read_text(encoding="utf-8"))
    assert "pace_s" not in d and not d["done"] and [r["loss"] for r in d["runs"]] == [0.1] * 4
