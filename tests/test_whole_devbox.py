# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The development boxes of the whole runs (bench/wholeruns/whole_box.py, ``dev``), with test_whole_box.py's stand-ins for the three libraries."""

import json
import os
import subprocess
import time

import pytest
import test_whole_box as stand
from test_whole_box import BUILD, COMMITS, QWEN, ROOT, TORCH, B, C, R, W, log, new

box = stand.box


# ---- a development box: first what everything rests on --------------------------------------------------------------------------------
def test_everything_is_installed_before_anything_is_fetched(box):
    """The first box shows that all three can be installed at all, on one build of torch, with the full lists of what they brought."""
    d = B.dev(box, "e4b")
    assert box.installed() == ["e4b", "unsloth", "axolotl"] and d["torch"] == BUILD and d["done"]
    assert box.steps[:9] == ["install-e4b", "packages-e4b", "proof", "uv", "install-unsloth", "packages-unsloth", "deepspeed", "install-axolotl", "packages-axolotl"] and box.steps[9:15] == ["data", "rows", "load-e4b-1", "check-1", "score-untrained", "score-few-trial-1"]
    assert [x[3] for x in log("e4b")][:3] == ["load", "train", "check"]                                                     # the short run of the start, before all that takes long
    assert all(json.loads((box.receipts / f"packages-{s}.json").read_text(encoding="utf-8")) for s in W.SIDES)


def test_a_development_box_installs_the_releases_commits_and_proves_them(box, tmp_path, monkeypatch):
    monkeypatch.setattr(W, "AT_COMMITS", (*W.INSTALL["e4b"], f"echo {{experts4bit-qlora}} {{grouped-nf4-gemm}} >> {tmp_path}/pip"))
    d = B.dev(new(tmp_path / "work2", box.kit, COMMITS), "e4b")
    assert (tmp_path / "pip").read_text(encoding="utf-8").split() == list(COMMITS.values()) and d["commits"] == COMMITS
    assert [json.loads(x) for x in d["proof"]["experts4bit-qlora"]["asked"]] == [COMMITS] and B.dev(box, "e4b")["proof"]["experts4bit-qlora"]["asked"] == []


def test_a_git_server_that_stands_still_is_asked_three_times(tmp_path):
    """One such install hung on a rented machine for its whole limit, twice."""
    commits = json.loads((ROOT / "bench/wholeruns/whole_commits.json").read_text(encoding="utf-8"))
    venv, line = W.install("e4b", tmp_path / "env", "0.61.0", commits)
    asked = [f"'{p}{extra} @ git+https://github.com/pjordanandrsn/{p}@{commits[p]}'" for p, extra in (("experts4bit-qlora", "[train,fast]"), ("grouped-nf4-gemm", ""))]
    assert venv.startswith("python3 -m venv") and f"/bin/pip install torch==2.14.1 {' '.join(asked)} && exit 0" in line                  # both in one command
    (tmp_path / "env/bin").mkdir(parents=True)
    (tmp_path / "sleep").write_text("#!/bin/sh\n", encoding="utf-8")
    (tmp_path / "sleep").chmod(0o755)
    for good, tried, rc in ((1, 1, 0), (3, 3, 0), (9, 3, 1)):
        (tmp_path / "n").write_text("", encoding="utf-8")
        (tmp_path / "env/bin/pip").write_text(f'#!/bin/sh\n[ "$GIT_HTTP_LOW_SPEED_TIME" = 20 ] || exit 7\necho x >> {tmp_path}/n\n[ $(wc -l < {tmp_path}/n) -ge {good} ]\n', encoding="utf-8")
        (tmp_path / "env/bin/pip").chmod(0o755)
        got = subprocess.run(line, shell=True, env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"})
        assert (got.returncode, len((tmp_path / "n").read_text(encoding="utf-8").split())) == (rc, tried)


def test_the_other_boxes_install_their_own_side_and_the_kits(box, monkeypatch):
    step = box.step
    monkeypatch.setattr(box, "step", lambda name, *a, **k: B.W.require((box.receipts / "begun.json").is_file() is name.startswith(("load", "small", "score", "check")), name) or step(name, *a, **k))
    B.dev(box, "axolotl")                                  # begun.json is there from the first model on, which our own code loads, and not a step sooner
    assert box.installed() == ["e4b", "axolotl"] and not {"deepspeed", "proof"} & set(box.steps)


@pytest.mark.parametrize("other", [TORCH.replace("13.0", "12.8"), TORCH.replace("abc", "abd"), ""])
def test_another_build_of_torch_ends_the_box_before_a_model_is_fetched(box, other):
    box.torch("unsloth", other)
    with pytest.raises(B.Stop, match="not the same build") as e:
        B.dev(box, "e4b")
    assert e.value.code == B.NOT_INSTALLED and "data" not in box.steps and not (box.receipts / "begun.json").exists() and set(json.loads((box.receipts / "torch.json").read_text(encoding="utf-8"))) == set(W.SIDES)


def test_an_install_that_fails_ends_its_own_sides_box_and_says_whose(box, monkeypatch):
    monkeypatch.setitem(W.INSTALL, "axolotl", ("exit 7",))
    with pytest.raises(B.Stop, match="install-axolotl: exit code 7") as e:
        B.dev(box, "axolotl")
    assert e.value.code == B.NOT_INSTALLED and "data" not in box.steps and e.value.said == {"why": "install-axolotl: exit code 7", "whose": "axolotl", "limit": False}
    monkeypatch.setitem(W.LIMIT_S, "install axolotl", 0.3)
    monkeypatch.setitem(W.INSTALL, "axolotl", ("sleep 0.2", "sleep 0.2", "sleep 20"))
    with pytest.raises(B.Stop, match="install-axolotl: time limit") as e:
        B.dev(new(box.work.parent / "again", box.kit), "axolotl")
    assert e.value.code == B.NOT_INSTALLED and e.value.said["limit"]


def test_e4bs_box_goes_on_without_a_side_that_cannot_be_installed(box, monkeypatch, tmp_path):
    """A failed install of Axolotl on e4b's box ended that box, and with the cause "library" e4b was not raced."""
    monkeypatch.setitem(W.INSTALL, "axolotl", ("exit 7",))
    d = B.dev(box, "e4b")
    assert d["done"] and d["not_installed_here"] == {"axolotl": {"why": "install-axolotl: exit code 7", "whose": "axolotl", "limit": False}} and "axolotl could not be installed here: install-axolotl: exit code 7" in d["notes"]
    assert R.missing(d) == [] and box.installed() == ["e4b", "unsloth"]
    other = new(tmp_path / "late", box.kit)
    monkeypatch.setitem(W.INSTALL, "axolotl", ("sleep 20",))
    real = other.install
    monkeypatch.setattr(other, "install", lambda side, folder: (setattr(other, "until", time.monotonic() + 0.3) if side == "axolotl" else None, real(side, folder))[1])
    with pytest.raises(B.Stop, match="the box's hours ran out"):                                                           # but a box at its end does not go on
        B.dev(other, "e4b")


def test_the_packages_are_held_against_the_index_before_the_card_is_touched(box, monkeypatch):
    monkeypatch.setenv("FAKE_PROOF", "no")
    with pytest.raises(B.Stop, match="proof: exit code 1") as e:
        B.dev(box, "e4b")
    assert e.value.code == B.NOT_INSTALLED and e.value.said["whose"] == "kit" and "uv" not in box.steps and not (box.receipts / "begun.json").exists()


def test_one_short_run_comes_before_the_untrained_models_score_and_all_others_after_it(box):
    """Scoring first ran after every training, so a fault in it cost them all. Then it ran before every one, and a box ended without having trained."""
    B.dev(box, "axolotl")
    order = [s for s in box.steps if s.startswith(("load", "small", "score"))]
    assert order[:6] == ["load-axolotl-1", "small", "score-small-own", "load-e4b-2", "score-untrained", "score-few-trial-1"] and [x[2] for x in log("score")][:3] == [None, "trial-1", "trial-3"]
    assert [x[1] for x in log("score")] == ["untrained", "own", "own", "own", "own"] and log("score")[1][3:5] == ["few", str(box.work / "axolotl/env")]


def test_an_untrained_model_that_cannot_be_read_stops_the_box_before_more_is_paid_for(box, monkeypatch):
    monkeypatch.setenv("FAKE_SCORE", "loss None")
    with pytest.raises(B.Stop, match="score-untrained") as e:
        B.dev(box, "unsloth")
    assert e.value.code == B.NOT_READ and len([x for x in log("unsloth") if x[3] == "train"]) == 1 and e.value.said["whose"] == "kit"                       # the program that reads is ours


@pytest.mark.parametrize("side, form", [("axolotl", "sonicmoe"), ("axolotl", "scattermoe"), ("unsloth", "trial-1")])
def test_a_fault_in_our_reading_costs_no_setting_its_trial(box, monkeypatch, side, form):
    """On Axolotl's first box our reader refused its own config. The box then named Axolotl for it, and wrote the same failure down for a setting that had never run."""
    monkeypatch.setenv("FAKE_SCORE", f"few {form}")
    d = B.dev(box, side)
    trials = [x for x in log(side) if x[2] == 480 and x[3:4] in ([], ["train"])]
    assert len(d["trials"]) == len(trials) == 2 + len(W.CHANGES[side]) and all(t["stop"] is None and t["predicted_s"] and t["whose"] == side for t in d["trials"])
    unread = next(g for g in d["few"].values() if g["loss"] is None)
    assert unread["whose"] == "kit" and "exit code 1" in unread["why"] and len([n for n in d["notes"] if "could not read it" in n]) == 1
    assert d["done"] and all(r["loss"] == 0.1 for r in d["runs"]) and R.missing(d) == []                                      # the runs at the end are read again


def test_a_score_that_our_reader_loses_at_the_end_is_ours_as_well(box, monkeypatch):
    monkeypatch.setenv("FAKE_SCORE", "development sonicmoe")
    d = B.dev(box, "axolotl")
    assert d["done"] and [(m[0], m[2]["whose"]) for m in R.missing(d)] == [("score 3000", "kit"), ("score 1000", "kit")] and all(r["stop"] is None and r["predicted_s"] for r in d["runs"])


def test_each_form_that_axolotl_delivers_is_scored_before_more_is_paid_for(box, monkeypatch):
    """Only the first form was, and ScatterMoE's adapter met its first score after both trainings."""
    monkeypatch.setattr(W, "predicted", lambda model, s, b, trial, examples: 50.0 if trial["settings"].get("kernel") == "scattermoe" else 100.0)
    d = B.dev(box, "axolotl")
    assert [x[2] for x in log("score")] == [None, "trial-1", "trial-3", "3000", "1000"] and set(d["few"]) == W.forms("axolotl") == {"merged checkpoint", "adapter"} and d["runs"][0]["settings"]["kernel"] == "scattermoe"


def test_a_loss_that_is_no_number_is_no_score_and_a_trial_that_ends_with_one_loses(box, monkeypatch, tmp_path):
    fast = {**W.START["unsloth"], "backend": "unsloth_triton"}
    monkeypatch.setenv("FAKE_NAN", json.dumps(fast))
    d = B.dev(box, "unsloth")
    assert d["trials"][2]["stop"] == "a loss that is no number" and d["trials"][2]["predicted_s"] is None and all(r["settings"]["backend"] is None for r in d["runs"])
    monkeypatch.setenv("FAKE_NAN", "development 3000")
    d = B.dev(new(tmp_path / "score", box.kit), "unsloth")
    assert d["runs"][0]["loss"] is None and "its loss is nan" in d["runs"][0]["why"] and [m[0] for m in R.missing(d)] == ["score 3000"] and d["runs"][0]["whose"] == "unsloth"
    monkeypatch.setenv("FAKE_NAN", "few trial-1")          # it was read, by the program that had just given the untrained model a loss: so its own training had lost it
    d = B.dev(new(tmp_path / "few", box.kit), "unsloth")
    assert [t["stop"] for t in d["trials"]] == ["score", None, None, None, None] and d["trials"][0]["whose"] == "unsloth" and "its loss is nan" in d["trials"][0]["why"]
    assert d["done"] and {r["settings"]["backend"] for r in d["runs"]} == {"unsloth_triton"}                                   # that trial loses, and no other does with it
    monkeypatch.setenv("FAKE_NAN", "loss None")
    with pytest.raises(B.Stop, match="score-untrained: its loss is nan") as e:
        B.dev(new(tmp_path / "base", box.kit), "unsloth")
    assert e.value.code == B.NOT_READ


def test_what_our_own_limits_stop_is_marked_as_ours(box, monkeypatch):
    real = C.train
    monkeypatch.setattr(C, "train", lambda side, settings, **k: {**real(side, settings, **k), **({"stop": "limit"} if k["examples"] == 1000 else {})})
    step = B.Box.step

    def slow(self, name, *a, whose="kit", **k):
        if name == "score-3000":
            raise B.Stop(f"{name}: time limit", whose=whose, limit=True)
        return step(self, name, *a, whose=whose, **k)
    monkeypatch.setattr(B.Box, "step", slow)
    monkeypatch.setattr(W, "packs_less", lambda n: False)
    box.until = time.monotonic() + 10000
    d = B.dev(box, "unsloth")
    assert [(m[0], bool(m[2]["limit"])) for m in R.missing(d)] == [("1000", True), ("score 3000", True)]


def test_e4bs_start_passes_the_gradient_check_before_anything_is_trained(box, monkeypatch):
    monkeypatch.setenv("FAKE_CHECK", json.dumps(W.START["e4b"]))
    monkeypatch.setenv("FAKE_SAYS", "VOID")
    with pytest.raises(B.Stop, match="e4b's documented start") as e:
        B.dev(box, "e4b")
    assert e.value.code == B.NOT_READ and [x[3] for x in log("e4b")] == ["load", "train", "check"] and not [x for x in log("score")]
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

    def fails(self, name, argv, env, what, cwd=None, code=B.STOPPED, began=None, whose="kit"):
        if what == "fetch 18 GB":
            box.steps.append(name)
            raise B.Stop(f"{name}: exit code 1", whose=whose)
        return step(self, name, argv, env, what, cwd, code, began, whose)
    monkeypatch.setattr(B.Box, "step", fails)
    with pytest.raises(B.Stop, match="no setting of axolotl trained to its end"):
        B.dev(box, "axolotl")
    d = json.loads((box.receipts / "dev-axolotl.json").read_text(encoding="utf-8"))
    assert [(t["stop"], t["whose"]) for t in d["trials"]] == [("fetch", "axolotl")] * 3 and "load-axolotl-1: exit code 1" in d["trials"][0]["why"] and sum(s.startswith("load-axolotl") for s in box.steps) == 1 and "small" not in box.steps


# ---- the rehearsal on two layers -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("side", ["unsloth", "axolotl"])
def test_the_whole_way_runs_once_on_two_layers_before_the_large_model_is_fetched(box, side):
    d, small, made = B.dev(box, side), log(side, small=True), str(box.data / "small")
    before = box.steps[:box.steps.index(f"load-{side}-1" if side == "unsloth" else "load-e4b-2")]
    assert before[-(3 if side == "unsloth" else 2):] == ["small", "score-small-own", *(["score-small-common"] if side == "unsloth" else [])] and "rows" in before
    (cut,) = log("cut", small=True)
    assert cut[1] == W.MODEL[side] and cut[3] == str(box.work / side / "env")
    assert (cut[4], cut[5]) == ((None, str(box.work / "small/home")) if side == "unsloth" else (str(box.work / "axolotl" / "home" / ".cache/huggingface"), str(box.work / "axolotl/home")))      # a download of its own, so the full one is counted whole
    given = [x[1] for x in small]
    assert len(small) == 1 + len(W.CHANGES[side]) and {g.get("model") or g["base_model"] for g in given} == {made}
    if side == "unsloth":
        assert given == [{**W.START[side], **c, "model": made} for c in ({}, *W.CHANGES[side])] and len({x[4] for x in small}) == 4
    else:
        assert ["use_sonicmoe" in g for g in given] == [True, False, True] and [g.get("fused_attn_kernel") for g in given] == [None, None, True]
    reads = log("score", small=True)
    assert [(x[1], x[3], x[4], x[8]) for x in reads] == [("own", "few", str(box.work / side / "env"), made), ("common", "few", str(box.work / "e4b/env"), made)][:2 if side == "unsloth" else 1]
    assert all(x[8] is None for x in log("score")) and all(0 < x[6] <= W.LIMIT_S["small"] for x in reads)
    got = d["small"]
    assert got["faults"] == [] and [t["change"] for t in got["trials"]] == [{}, *W.CHANGES[side]] and all(t["updates"] == 6 for t in got["trials"]) and got["read"]["own"] == {"loss": 0.1, "right": 300, "parsed": 700}
    assert got["same_base"] is (True if side == "unsloth" else None) and json.loads((box.receipts / "small.json").read_text(encoding="utf-8")) == got
    runs = {f.name: json.loads(f.read_text(encoding="utf-8")) for f in box.receipts.glob("run-small-*.json")}
    assert set(runs) == {"run-small-1.json"} and runs["run-small-1.json"]["facts"]["rows"] == W.SMALL and not any("small" in str(t["name"]) for t in d["trials"] + d["runs"])
    assert not (box.data / "small").exists() and not (box.work / "small").exists() and not list(box.work.glob("runs/small-*/run/merged")) and (box.work / "runs/small-1/run/log.txt").is_file()


@pytest.mark.parametrize("side, env, value, says", [
    ("unsloth", "FAKE_SMALL", "cut", "small: exit code 1"),
    ("unsloth", "FAKE_SMALL", '"backend": null', "small-1, the documented start: stopped at first update (KeyError: planted)"),
    ("unsloth", "FAKE_SMALL", "unsloth_triton", 'small-2, {"backend": "unsloth_triton"}: stopped at first update (KeyError: planted)'),
    ("axolotl", "FAKE_SMALL", "use_scattermoe", 'small-2, {"kernel": "scattermoe"}: stopped at first update (ValueError: planted)'),
    ("axolotl", "FAKE_SCORE", "few small-1", "small-own: score-small-own: exit code 1 (ValidationError: planted)"),
    ("unsloth", "FAKE_SCORE", "few small-1", "small-common: score-small-common: exit code 1 (ValidationError: planted)"),
    ("axolotl", "FAKE_NAN", "few small-1", "small-own: score-small-own: its loss is nan")])
def test_a_fault_on_the_small_model_ends_the_box_as_the_kits(box, monkeypatch, side, env, value, says):
    """What cost Axolotl's first box is the fifth of these. It would have ended the box here, with its error in one line."""
    monkeypatch.setenv(env, value)
    with pytest.raises(B.Stop) as e:
        B.dev(box, side)
    assert says in str(e.value) and e.value.said["whose"] == "kit" and e.value.code == B.STOPPED and (box.receipts / "begun.json").is_file() is (value != "cut")       # nothing had been on the card then
    assert not any(s.startswith(("load-e4b", "load-unsloth", "score-untrained")) for s in box.steps) and log(side) == []         # the 61 GB were not fetched, and no trial ran
    if value != "cut":
        got = json.loads((box.receipts / "small.json").read_text(encoding="utf-8"))
        assert len(got["trials"]) == 1 + len(W.CHANGES[side]) and any(says in f for f in got["faults"])                           # all of it was tried, so one box shows every fault


# ---- a development box: trials, trainings and scores ---------------------------------------------------------------------------------
def test_unsloths_box(box):
    d = B.dev(box, "unsloth")
    trials = [x for x in log("unsloth") if x[2:4] == [480, "train"]]
    assert len(trials) == len(d["trials"]) == 5 and [x[1] for x in trials[:2]] == [W.START["unsloth"]] * 2 and trials[2][1]["backend"] == "unsloth_triton"
    assert [x[1]["model"] for x in log("unsloth") if x[3] == "load"] == [QWEN] and d["snapshots"] == [f"{QWEN}@c0"]
    assert len({x[4] for x in trials}) == 5 and {x[5] for x in log("unsloth")} == {str(box.work / "unsloth/home" / ".cache/huggingface")}                    # empty homes, one set of model files
    assert {x[6] for x in log("unsloth")} == {str(box.work / "unsloth/env")} and {x[7] for x in log("unsloth") if x[3] == "train"} == {"1"}
    chosen = {**W.START["unsloth"], "backend": "unsloth_triton"}
    # six updates are fewer than 188, so both lengths once more without packing
    assert [(r["examples"], r["settings"]) for r in d["runs"]] == [(3000, chosen), (1000, chosen), (3000, {**chosen, "packing": False}), (1000, {**chosen, "packing": False})]
    assert [(x[1], x[3]) for x in log("score")] == [("untrained", "loss"), ("common", "few")] + [("common", "development")] * 4 and all((r["how"], r["loss"], r["right"]) == ("common", 0.1, 300) for r in d["runs"])
    assert d["base"] == {"digest": "base", "loss": 1.0, "right": None} and [r["facts"]["rows"] for r in d["runs"]] == [3000, 1000, 3000, 1000]
    # how fast the machine is: e4b's start, last of all, from the kit's environment and the files that are here already
    assert [x[1:4] for x in log("e4b")] == [[W.START["e4b"], 480, "load"], [W.START["e4b"], 480, "train"]] and log()[-1][0] == "e4b" and d["pace_s"] > 0
    assert {(x[5], x[6]) for x in log("e4b")} == {(str(box.work / "unsloth/home" / ".cache/huggingface"), str(box.work / "e4b/env"))}


@pytest.mark.parametrize("side", W.SIDES)
def test_no_box_takes_more_steps_than_its_hours_were_counted_for(box, monkeypatch, side):
    """Every step that the box really took, by the limit it had, against the list that the hours are made from."""
    took, one, step, train = [], [], B.Box.step, C.train
    monkeypatch.setattr(B.Box, "step", lambda self, name, argv, env, what, *a, began=None, **k: (took.append(what) if (what, began) not in one or began is None else None, one.append((what, began)), step(self, name, argv, env, what, *a, began=began, **k))[2])
    monkeypatch.setattr(C, "train", lambda *a, **k: (None if k["examples"] == W.SMALL else took.append(W.limit_of(a[0], k["examples"])), train(*a, **k))[1])         # the rehearsal shares one limit
    B.dev(box, side)
    counted = W.schedule(side)
    assert set(took) <= set(counted) and {n: took.count(n) for n in took if took.count(n) > counted.count(n)} == {}
    assert took.count("trial") >= 5 if side != "axolotl" else took.count("trial axolotl") == 4 and took.count("trial") == 1


def test_e4bs_box_checks_the_gradients_of_what_it_chose(box):
    d = B.dev(box, "e4b")
    assert {k: g["answer"] for k, g in d["gradients"].items()} == {"start": "hold", "chosen": "hold"} and [(r["examples"], r["settings"]["micro_tokens"], r["how"]) for r in d["runs"]] == [(3000, 8192, "common"), (1000, 8192, "common")]
    assert [x[3] for x in log("e4b")] == ["load", "train", "check"] + ["train"] * 4 + ["check"] + ["train"] * 2                      # no run of its own for the pace: the two starts are that
    assert d["pace_s"] == pytest.approx(sum(t["seconds"] for t in d["trials"][:2]) / 2) and [x[1] for x in log("score")] == ["untrained", "common", "common", "common"]
    assert {x[4] for x in log("score")} == {str(box.work / "e4b/env")}


def test_the_digest_after_a_clock_is_left_out_only_where_nobody_scores(box, tmp_path):
    for side, scored in (("e4b", ["1000", "3000", "trial-1"]), ("unsloth", ["1000", "1000-unpacked", "3000", "3000-unpacked", "small-1", "trial-1"])):
        d = new(tmp_path / side, box.kit)
        B.dev(d, side)
        runs = [json.loads(f.read_text(encoding="utf-8")) for f in d.receipts.glob("run-*.json")]
        assert sorted(r["name"] for r in runs if "base" in r["facts"]) == scored and len(runs) == {"e4b": 7, "unsloth": 11}[side]


def test_distances_beyond_uncalibrated_bars_are_written_down_and_stop_nothing(box, monkeypatch):
    monkeypatch.setenv("FAKE_CHECK", json.dumps(W.START["e4b"]))
    monkeypatch.setenv("FAKE_SAYS", "FAR")
    monkeypatch.setattr(W, "predicted", lambda *a: 100.0)      # so the start is kept
    d = B.dev(box, "e4b")
    assert d["done"] and d["gradients"] == {"start": {"answer": "too far", "why": "check-1: w", "limit": False, "settings": W.START["e4b"]}} and R.missing(d) == []


def test_a_score_that_cannot_end_in_its_time_says_so_and_stops(box, monkeypatch):
    monkeypatch.setenv("FAKE_LONG", "None")
    with pytest.raises(B.Stop, match="^score-untrained: forecast: the other 12 batches take 9000 s$") as e:
        B.dev(box, "e4b")
    assert e.value.code == B.NOT_READ and e.value.said["limit"] and len([x for x in log("e4b") if x[3] == "train"]) == 1


def test_a_trained_models_score_may_take_half_as_long_again_as_the_untrained_ones(box, monkeypatch):
    real = C.watched
    monkeypatch.setattr(C, "watched", lambda *a, **k: (lambda got: {**got, "ended": got["began"] + 1000} if k["log"].name == "score-untrained.txt" else got)(real(*a, **k)))
    box.until = time.monotonic() + 20000
    B.dev(box, "e4b")
    assert [(x[3], x[6]) for x in log("score")] == [("development", 2400), ("few", 300), ("development", 1500), ("development", 1500)] and {x[7] for x in log("score")} == {str(W.processors())}
    assert box.limit("held") == W.LIMIT_S["held"]


def test_the_first_look_at_a_trained_model_says_how_long_its_whole_score_may_take(box, monkeypatch):
    """A side's own library may decode more slowly than the common program, and only the first eight items show it."""
    monkeypatch.setenv("FAKE_WHOLE", "1000")
    box.until = time.monotonic() + 20000
    B.dev(box, "axolotl")
    said = [x[6] for x in log("score") if x[3] == "development"]
    assert len(said) == 2 and all(1500 <= s < 1700 for s in said) and {x[6] for x in log("score") if x[3] == "loss"} == {W.LIMIT_S["untrained loss"]} and {x[6] for x in log("score") if x[3] == "few"} == {900}


def test_no_score_takes_the_hours_of_the_next_one_or_of_the_pace_run(box, monkeypatch):
    """The first look can meet a library that is still warming up. Its pace then allows far more than there is."""
    monkeypatch.setenv("FAKE_WHOLE", "50000")
    box.until = time.monotonic() + 5000
    B.dev(box, "axolotl")
    first, second = (x[6] for x in log("score") if x[3] == "development")
    assert 2000 < first <= (5000 - 600) / 2 and 4000 < second <= 5000 - 600                # the first score here took no time, so the second gets nearly all


def test_e4bs_box_stops_early_if_its_base_is_not_the_common_programs(box, monkeypatch):
    monkeypatch.setenv("FAKE_BASE", "other")
    with pytest.raises(B.Stop, match="not those of the common program") as e:
        B.dev(box, "e4b")
    assert e.value.code == B.NOT_READ and len([x for x in log("e4b") if x[3] == "train"]) == 1 and [x[1] for x in log("score")] == ["untrained"]


@pytest.mark.parametrize("says, answer", [("DIFFER", "differ"), ("PASS", "differ"), ("VOID", None), ("nothing", None)])
def test_settings_that_fail_the_check_give_way_to_the_start_and_no_answer_is_no_failure(box, monkeypatch, says, answer):
    """A check that could not compare anything took e4b's settings away without a word. Now its cause has to be named."""
    monkeypatch.setenv("FAKE_CHECK", json.dumps({**W.START["e4b"], "micro_tokens": 8192, "accum": 1}))
    monkeypatch.setenv("FAKE_SAYS", says)
    d = B.dev(box, "e4b")
    assert d["gradients"]["chosen"]["answer"] == answer and all(r["settings"] == W.START["e4b"] for r in d["runs"]) and any("gradient check" in n for n in d["notes"])
    assert [m[0] for m in R.missing(d)] == ([] if answer else ["check"])


def test_a_check_or_score_with_the_checkouts_own_e4b_does_not_count(box, monkeypatch, tmp_path):
    for what in ("check", "untrained"):
        monkeypatch.setenv("FAKE_KIT", what)
        with pytest.raises(B.Stop, match="not from its release"):
            B.dev(new(tmp_path / what, box.kit), "e4b")


def test_what_axolotl_merges_is_scored_and_no_trials_checkpoint_stays(box):
    d = B.dev(box, "axolotl")
    assert [t["stop"] for t in d["trials"]] == [None] * 4 and [(r["settings"]["kernel"], r["settings"]["fused_attn"], r["settings"]["packing"]) for r in d["runs"]] == [("sonicmoe", True, True)] * 2          # its packed row is an update of its own, so nothing is unpacked
    first = json.loads((box.receipts / "run-3000.json").read_text(encoding="utf-8"))
    assert first["result"].endswith("/merged") and set(first["parts_s"]) == {"train", "merge"} and [x[1:3] for x in log("score")] == [["untrained", None], ["own", "trial-1"], ["own", "trial-3"], ["own", "3000"], ["own", "1000"]]
    assert first["facts"] == {"rows": 3000, "limit": False, "updates": 6, "packed": True, "packing_setting": True}
    assert sorted(m.parent.parent.name for m in box.work.glob("runs/*/run/merged")) == ["1000", "3000"]                                                 # 18 GB each on the real box
    assert sorted(m.parent.parent.name for m in box.work.glob("runs/*/run/checkpoint-*")) == ["1000", "3000"]


def test_axolotls_start_may_fail(box, monkeypatch):
    real = C.train

    def train(side, settings, **k):
        run = real(side, settings, **k)
        return {**run, "stop": "first update", "loss_at": [], "updates": 0} if side == "axolotl" and settings == W.START["axolotl"] else run
    monkeypatch.setattr(C, "train", train)
    d = B.dev(box, "axolotl")
    assert [t["stop"] for t in d["trials"]] == ["first update", None, None, None] and any(n == "the documented start: did not run to its end, not kept" for n in d["notes"])
    assert [(r["settings"]["kernel"], r["settings"]["fused_attn"]) for r in d["runs"]] == [("scattermoe", True)] * 2


def test_a_pace_run_that_fails_loses_no_score(box, monkeypatch):
    monkeypatch.setenv("FAKE_FAILS", json.dumps(W.START["e4b"]))
    with pytest.raises(B.Stop, match="pace") as e:
        B.dev(box, "unsloth")
    assert e.value.said["whose"] == "e4b"
    d = json.loads((box.receipts / "dev-unsloth.json").read_text(encoding="utf-8"))
    assert "pace_s" not in d and not d["done"] and [r["loss"] for r in d["runs"]] == [0.1] * 4
