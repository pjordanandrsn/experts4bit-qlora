# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The runs that bench/cc12's amendments registered, each rehearsed whole on a CPU. The sandbox, and what it stands in for, is that of
tests/test_cc12_box.py."""
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from test_cc12_box import _peaks_are_the_allocators, refused, rehearse, tiny  # noqa: F401

UPDATED = {"env": {"TC1_RUN_ID": "cc12-5070u-1"}, "card": "NVIDIA GeForce RTX 5070", "gib": 11.5}
SET = {**UPDATED, "env": {"TC1_RUN_ID": "cc12-5070c-1"}}
ROOM = {**UPDATED, "env": {"TC1_RUN_ID": "cc12-5070m-1"}}
SET_3060 = {"env": {"TC1_RUN_ID": "cc12-3060c-1"}, "card": "NVIDIA GeForce RTX 3060", "gib": 11.63}
ROOM_3060 = {**SET_3060, "env": {"TC1_RUN_ID": "cc12-3060m-1"}}


@pytest.fixture(scope="module")
def rehearsals(tiny, tmp_path_factory):  # noqa: F811
    """Two at the same time: each has its own folder and processes, and shares only what it reads."""
    with ThreadPoolExecutor(2) as pool:
        yield {**{f"updated {f}": pool.submit(rehearse, tmp_path_factory.mktemp("updated"), tiny, fault={"long_auto": f}, **UPDATED)
                  for f in ("", "by_size", "old_rule", "optimizer_3")},
               **{f"set {f}": pool.submit(rehearse, tmp_path_factory.mktemp("set"), tiny, fault={"long_set": f}, **SET) for f in ("", "old_rule")},
               "set 3060": pool.submit(rehearse, tmp_path_factory.mktemp("set"), tiny, **SET_3060),
               "set room": pool.submit(rehearse, tmp_path_factory.mktemp("room"), tiny, **ROOM),
               "set driver": pool.submit(rehearse, tmp_path_factory.mktemp("room"), tiny, fault={"long_set": "driver"}, free_mib=100, **ROOM_3060)}


def _updated(rehearsals, fault):
    rc, w, said = rehearsals[f"updated {fault}"].result()
    v = json.loads((w / "verdict.json").read_text())
    assert rc == 0 and v["verdict"] == "READ" and list(v["arms"]) == ["long_auto"], (said, v)
    assert [json.loads(x)["name"] for x in (w / "processes.jsonl").read_text().splitlines()] == ["long_auto"]
    return v["arms"]["long_auto"], w


def test_amendment_1_reads_the_step_that_ran_out_and_the_recipe(rehearsals):
    a, w = _updated(rehearsals, "")
    got, more = a["the_step_that_ran_out"], json.loads((w / "cc12_steps_update.json").read_text())["more"]
    assert (a["verdict"], got["reading"], got["counts_match_after_the_first_step"]) == ("FITS", "CURED", True), a
    assert got["steps"][2]["step"] == got["step"] and got["steps"][2]["chunked"] == 4 > sum(
        r * c >= 1767 for r, c in got["micro_batches"])                                            # by size alone fewer would be in chunks
    assert more and [s["step"] for s in got["steps"][-len(more):]] == [x["step"] for x in more]
    assert all(s["the_same_ones"] for s in got["steps"])              # the self-checking first step too: its own four calls come last
    assert len(got["steps"]) == a["steps_taken"] and {s["chunked"] for s in got["steps"]} - {4}     # and not every step is chunked
    _peaks_are_the_allocators(w, "long_auto", 5.0)


def test_amendment_1_names_a_pass_that_was_not_the_new_rules(rehearsals):
    a, _ = _updated(rehearsals, "by_size")
    got = a["the_step_that_ran_out"]
    assert (a["verdict"], got["reading"], got["counts_match_after_the_first_step"]) == ("FITS", "PASSED_WITH_WHOLE_LOGITS", False), a


def test_amendment_1_reads_a_step_that_still_runs_out(rehearsals):
    a, _ = _updated(rehearsals, "old_rule")
    assert (a["verdict"], a["the_step_that_ran_out"]["reading"], a["token_budget"]["settled"]) == ("DOES_NOT_FIT", "RAN_OUT", 1024), a
    assert a["ran_out"]["of"] == a["the_step_that_ran_out"]["step"] and a["ran_out"]["after_steps"] == 2
    assert a["the_step_that_ran_out"]["to_be_all_in_chunks"] is False                              # that package judges each loss by its own size


def test_amendment_1_reads_a_step_that_dies_after_its_losses(rehearsals):
    """In the optimizer the trainer has no answer to an out-of-memory, and its stream has already counted the step."""
    a, _ = _updated(rehearsals, "optimizer_3")
    got = a["the_step_that_ran_out"]
    assert (a["verdict"], a["how"], got["reading"]) == ("DOES_NOT_FIT", "ran out of memory and died", "RAN_OUT"), a
    assert got["step"] not in (2, 3)                                  # nor could a count of steps pass for its number
    assert got["to_be_all_in_chunks"] is True and a["ran_out"]["of"] == got["step"] and a["ran_out"]["micro_batches"] == got["micro_batches"]


def _set(rehearsals, fault):
    rc, w, said = rehearsals[f"set {fault}"].result()
    v = json.loads((w / "verdict.json").read_text())
    assert rc == 0 and v["verdict"] == "READ" and list(v["arms"]) == ["long_set"], (said, v)
    assert [json.loads(x)["name"] for x in (w / "processes.jsonl").read_text().splitlines()] == ["long_set"]
    return v["arms"]["long_set"], [e for e in map(json.loads, (w / "events" / "long_set.jsonl").read_text().splitlines()) if e["kind"] == "step"]


def test_amendment_2_runs_the_same_steps_with_every_loss_in_chunks(rehearsals):
    a, steps = _set(rehearsals, "")
    _, w = _updated(rehearsals, "")
    before = [e for e in map(json.loads, (w / "events" / "long_auto.jsonl").read_text().splitlines()) if e["kind"] == "step"]
    last = max(k for k, s in enumerate(before) if s["of"] is None) - 6                               # of the worst steps: six follow it, then the added ones
    numbers = [s["of"] if s["of"] is not None else before[last]["of"] + k - last for k, s in enumerate(before)]
    assert a["verdict"] == "FITS" and [(s["of"], s["micro_batches"], s["budget"]) for s in steps] == [
        (n, s["micro_batches"], 2048) for n, s in zip(numbers, before)]
    assert all(s["losses"]["small_calls"] == s["losses"]["stock_calls"] == 0 for s in steps) and {s["losses"]["chunked_calls"] for s in steps[1:]} == {4}
    assert {s["logits_limit"] for s in steps} == {None}               # the setting decides, not the rule


def test_amendment_3_runs_the_same_on_the_other_card(rehearsals):
    a, steps = _set(rehearsals, "3060")
    b, before = _set(rehearsals, "")
    assert a["verdict"] == b["verdict"] == "FITS" and json.loads((rehearsals["set 3060"].result()[1] / "pins.json").read_text())["card"] == "NVIDIA GeForce RTX 3060"
    same = ("of", "micro_batches", "budget", "losses", "calls", "loss")
    assert [[s[k] for k in same] for s in steps] == [[s[k] for k in same] for s in before]


def test_amendment_2_names_the_step_that_ran_out_with_the_setting(rehearsals):
    a, steps = _set(rehearsals, "old_rule")                           # the stand-in card runs out at the step that did before
    b, _ = _updated(rehearsals, "old_rule")
    assert (a["verdict"], a["ran_out"]["of"], a["ran_out"]["after_steps"], a["ran_out"]["where"]) == (
        "DOES_NOT_FIT", b["ran_out"]["of"], 2, "in this step"), a
    assert [s["budget"] for s in steps[:3]] == [2048, 2048, 1024]


def test_amendment_4_runs_the_same_steps_and_watches_what_stays_free(rehearsals):
    a, steps = _set(rehearsals, "room")
    b, before = _set(rehearsals, "")
    same = ("of", "micro_batches", "budget", "losses", "calls", "loss")
    assert a["verdict"] == "FITS" and [[s[k] for k in same] for s in steps] == [[s[k] for k in same] for s in before]         # the watch changes nothing
    r, w = a["room"], rehearsals["set room"].result()[1]
    assert (r["reading"], r["least_free"], r["package"]["margin"]) == ("KEPT", 300 << 20, 256 << 20) and r["longest_gap_s"] < 5, r
    assert r["package"]["cap"] == r["package"]["total"] - r["package"]["outside"] - (256 << 20) and r["samples"] > 5
    assert r["package"]["free"] == 300 << 20
    assert set(r["around"]) == {"stream", "margin", "backward"} and "room" not in b
    rows = [json.loads(x) for x in (w / "room_long_set.jsonl").read_text().splitlines()]
    assert [x["kind"] for x in rows if "kind" in x] == ["stream", "margin", "kept", "backward"]        # each once, over all the steps
    end = next(json.loads(x)["t"] for x in (w / "events" / "long_set.jsonl").read_text().splitlines() if json.loads(x)["kind"] == "end")
    assert max(x["t"] for x in rows if "kind" not in x) <= end                                         # no look at a card the process has left


def test_amendment_4_reads_cudas_own_out_of_memory_as_running_out(rehearsals):
    a, steps = _set(rehearsals, "driver")
    assert (a["verdict"], a["how"]) == ("DOES_NOT_FIT", "backed off to a smaller token budget"), a
    assert (a["ran_out"]["of"], a["ran_out"]["after_steps"], a["ran_out"]["where"]) == (steps_named(rehearsals)[2], 2, "in this step")
    assert a["ran_out"]["message"].startswith("CUDA error: out of memory") and [s["budget"] for s in steps[:3]] == [2048, 2048, 512]
    assert (a["ran_out"]["whose_error"], a["ran_out"]["every_error"], a["ran_out"]["times"]) == ("CUDA", ["CUDA", "PyTorch"], 2)
    assert len(a["ran_out"]["micro_batches"]) == 1                    # it ran out while the second was made
    assert (a["room"]["reading"], a["room"]["least_free"], a["room"]["package"]["free"]) == ("NOT_KEPT", 100 << 20, 100 << 20)


def steps_named(rehearsals):
    return [s["of"] for s in _set(rehearsals, "")[1]]


@pytest.mark.parametrize("more,code,why", [
    ({**UPDATED, "card": "NVIDIA GeForce RTX 3060"}, 12, "the pins"),
    ({**UPDATED, "gib": 11.0}, 12, "the pins"),                       # its limit would be another one
    ({**UPDATED, "added_steps": ""}, 9, "was not staged"),
    ({**SET, "added_steps": ""}, 9, "was not staged"),
    ({**SET, "card": "NVIDIA GeForce RTX 3060"}, 12, "the pins"),
    ({**SET_3060, "card": "NVIDIA GeForce RTX 5070"}, 12, "the pins"),
    ({**SET_3060, "added_steps": ""}, 9, "was not staged"),
    ({**ROOM, "added_steps": ""}, 9, "was not staged"),
    ({**ROOM_3060, "added_steps": ""}, 9, "was not staged"),
    ({**ROOM_3060, "card": "NVIDIA GeForce RTX 5070"}, 12, "the pins"),
    ({**UPDATED, "added_steps": '{"more": [], "spare": []}'}, 19, "not the registered ones")])
def test_a_box_of_an_amendment_that_cannot_give_a_reading_says_why(tiny, tmp_path, more, code, why):  # noqa: F811
    refused(tiny, tmp_path, more, code, why)
