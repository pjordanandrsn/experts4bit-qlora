# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Kit KBH (bench/kbh): what it says about draws whose answer is known, which cores it binds to, and what it runs next. The whole run in miniature is
tests/test_kbh_box.py."""
import collections
import copy
import importlib.util
import itertools
import json
import random
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KBH = ROOT / "bench" / "kbh"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(Path(path).parent))
    return mod


kbl = _load("kbh_kbl_tests", ROOT / "tests" / "test_kbl.py")
red, host = _load("kbh_reduce", KBH / "kbh_reduce.py"), _load("kbh_host", KBH / "kbh_host.py")
PINS = {"experts4bit-qlora": red.E4B_SHA, "grouped-nf4-gemm": red.GNF4_SHA}
STEP, PLAN = kbl.STEP, "p" * 64
BOX = {"cpu": "c", "single_thread_mops": 16.5, "plan_sha256": PLAN, "complex": {"cpus": "8-15", "cores": 8, "node": 0, "nodes": 2, "allowed": "0-63"}}
MARK = {"kernel": -40.0, "package": -25.0}                # what the edits save in these draws, in ms a step
TENSORS = 576


def _counts(name, on):
    """What a switch counts in a step."""
    return {"one write": {"1": 0, "2": 188 * on}, "one upload": {"built": 384 * on, "found": 384 * on, "not_served": 0}, "optimizer": {"waits": 2 if on else TENSORS + 1, "tensors": TENSORS},
            "saved state": {"1": 161 * on, "kept": 161}}[name]


LAYOUT = {"random_addresses": "2", "hash_seed": None, "a_hash": 7, "starts": {"heap": "0x55"}, "driver": [], "held": {"ring cuda:0": ["0x7f0000200040", 64, "/dev/nvidiactl"]}, "huge_pages": "madvise",
          "kb": {"Rss": 10 ** 7, "AnonHugePages": 0}}


def _look(tag, own):
    arm, plan = red.arm_of(tag), red.plan_of(red.arm_of(tag))
    levels = [red.levels(on) for on in plan]
    group = BOX["complex"]["cpus" if "bound" in own else "allowed"]
    full = [] if "freeze" in own else [{"step": s, "micro_batch": 3, "into_it_ms": 50.0, "ms": 200.0, "collected": 0, "thread": "backward"} for s in (15, 23, 31, 39, 47, 55)]
    ran = {s["step"] for s in full}
    names = list(host.COUNTS[:-1])
    return {"arm": arm, "parts": list(own), "levels": levels, "counts": {name: [_counts(name, at[name] == x["on"]) for at in levels] for name, x in red.EDITS.items()},
        "collections": {"thresholds": [700, 10, 10], "frozen_before": 0, "edges": [{"on": True, "frozen": 5 * 10 ** 5 * ("freeze" in own)}] * 61, "between": {"times": [0] * 3, "ms": [0.0] * 3},
                        "steps": [{"times": [27, 2, int(i + 1 in ran)], "ms": [2.0, 1.0, 200.0 * (i + 1 in ran)]} for i in range(60)], "full": full},
        "compiled": [40] * 4 + [0] * 56, "uploads": [96 if "kernel" in on else 480 for on in plan], "allocated": [19 * 10 ** 9] + [20 * 10 ** 9] * 60, "layout": [LAYOUT] * 2, "ran_first_on": {"main": [3, 0], "backward": [40, 1]},
        "objects": [{"after_step": i, "tracked": 5 * 10 ** 5, "frozen": 0, "ms": 30.0} for i in range(0, 61, 10)],
        "host": {"names": names, "counts": {who: [[10 ** 9, 10 ** 6, 3, 40, 2, 7, 0]] * 60 for who in ("main", "backward")}, "masks": [{"main": group, "backward": group}] * 60,
                 "mhz": [{"main": 2300, "backward": 2400}] * 60, "process_names": list(host.PROCESS), "process": [[2500.0, 0, 9, 4, 0, 1, 500]] * 60, "pinned_names": ["pinned_bytes", "pinned_anew", "pinned_anew_us"],
                 "pinned": [[2 ** 24, 0, 0.0]] * 60, "cpus": [{"main": 3 + i % 2, "backward": 40} for i in range(60)], "memory_by_node": {"0": 60.0}, "drain_ms": [1.0] * 61, "waited_ms": [10.0] * 60},
        **({"samples": {"taken": 9000}} if arm == "P" else {})}


def _steps(r, ms):
    r["step_ms"] = [round(x, 1) for x in ms]
    r["s_per_step_median_11plus"] = round(statistics.median(r["step_ms"][10:]) / 1e3, 4)


def _receipt(tag, own=None, change=0.0, seed=None):
    """A draw of arm F by lane KBL's own tests, with the look; its parts scatter as on a card, a full collection stalls the micro-batch that it ran in, and the
    edits save what ``MARK`` says. ``change``: ms a step that this process is slower by."""
    r = copy.deepcopy(kbl._receipt("F-1"))
    own, rng = red.parts(tag) if own is None else own, random.Random(seed or tag)
    k = _look(tag, own)
    r["env"]["commits"], r["tag"] = dict(PINS), tag
    r["arm_hook"]["record"]["look"] = k
    stalled = {(x["step"], x["micro_batch"]): x["ms"] for x in k["collections"]["full"]}
    marks = []
    for i, on in enumerate(red.plan_of(red.arm_of(tag))):
        saved = change + sum(MARK[f] for f in on)
        base = r["arm_hook"]["record"]["micro_batches"][i]
        ms = [x + saved / 4 + rng.gauss(0, 6) + stalled.get((i + 1, j + 1), 0) for j, x in enumerate(base["card_ms"][:4])] + [base["card_ms"][4]]
        marks.append({**base, "card_ms": ms})
    r["arm_hook"]["record"]["micro_batches"] = marks
    _steps(r, [sum(m["card_ms"]) + 340 for m in marks])
    r.update(start={"cpus": "x"}, host_load=3.0, chosen=None)
    return r


PLACED = {"passes": 142, "named": 994, "again": 994, "other": 0, "ways": list(red.PLACES),
          "places": {"activation": [142, 142], "cast_linear": [284, 284], "down input": [142, 142], "gate_up input": [142, 142], "keys and values": [284, 284]}}
SAID = {a: {"verdict": "PASS", "why": [], "first_step": STEP, "placed": PLACED if a in ("package", "A") else None, "peak_allocated": 21 * 10 ** 9} for a in ("F", "kernel", "package", "A")}


def _all():
    box = {t: _receipt(t) for t in red.ORDER if t != "A-1"}
    chosen = red.compose(box, BOX)
    box["A-1"] = {**_receipt("A-1", own=tuple(chosen["parts"])), "chosen": chosen}
    return box


def judged(change=None, said=SAID, box=BOX, plan=PLAN):
    found = _all()
    if change:
        change(found)
    return red.score(found, said, box, plan)


# -- arm X's order ---------------------------------------------------------------------------------------------------------------------------------
def test_the_patterns_balance():
    for p, q in itertools.combinations(red.PATTERNS, 2):
        assert collections.Counter(zip(p, q)) == dict.fromkeys(itertools.product((1, -1), repeat=2), 2)      # each of the four ways twice in eight blocks
    for p in red.PATTERNS:
        assert sum(p) == 0 and sum(i * x for i, x in enumerate(p)) == 0          # an even drift adds nothing
    assert all(len(red.others(p)) == 6 and all(sum(a * b for a, b in zip(p, q)) == 0 for q in red.others(p)) for p in red.SIGNED)


@pytest.mark.parametrize("seed", [red.SEED, 1, 2, 3])
def test_every_order_runs_the_four_ways_equally_often(seed, monkeypatch):
    monkeypatch.setattr(red, "SEED", seed)
    monkeypatch.setattr(red.drawn, "__defaults__", (seed,))
    plan = red.plan_of("X")
    assert len(plan) == 60 and set(collections.Counter(plan[s - 1] for s in red.window()).values()) == {12} and len(set(plan[s - 1] for s in red.window())) == 4
    assert plan[9::2][:24] == plan[10::2][:24] and set(plan[:9]) == set(plan[9:57]) and plan[57:] == [()] * 3


def test_the_order_is_the_registered_one():
    """It may not move after a run: another Python or another library must draw the same."""
    names = {(): "0", ("kernel",): "k", ("package",): "p", ("kernel", "package"): "b"}
    assert "".join(names[x] for x in red.plan_of("X")) == "0kpb0kpb0bbkkpp0000ppkkbbkk00bbppppbb00kkkk00bbppppbb00kk000"


# -- what the draws say ----------------------------------------------------------------------------------------------------------------------------
def test_a_good_look():
    d = judged()
    assert d["void"] == {}, d["void"]
    for f, x in d["edits"].items():
        assert x["says"] == "FASTER" and abs(x["ms_a_step"] - MARK[f]) < x["within_95"] < 12 and x["orders"] == 216 and x["by_chance"] < 0.05, d["edits"]
    assert d["draws"]["G-1"]["collector"]["full"] == [] and [x[0] for x in d["draws"]["F-1"]["collector"]["full"]] == [15, 23, 31, 39, 47, 55]
    assert [x[:2] for x in d["draws"]["G-1"]["stalls"]] == [] and [x[:2] for x in judged(_no_collections("F-2"))["draws"]["F-1"]["stalls"]] == [[s, 3] for s in (15, 23, 31, 39, 47, 55)]
    ways = d["draws"]["X-1"]["by_way"]
    assert {w: (x["steps"], x["uploads"], x["waits"]) for w, x in ways.items()} == {"neither": (12, 480, 577), "kernel": (12, 96, 577), "package": (12, 480, 2), "kernel and package": (12, 96, 2)}
    assert d["draws"]["F-1"]["uploads_a_step"] == 480 and d["draws"]["F-1"]["compiled_in_steps"] == [] and not any("COMPILE" in x or "VOID" in x for x in d["says"])
    assert ways["neither"]["collector_ms"] > 0 and "PEAKS OF THE GRADIENT CHECKS, GB ALLOCATED: F 21.000, kernel 21.000, package 21.000, A 21.000" in d["says"] and not any("EVERYWHERE" in x for x in d["says"])
    h = d["draws"]["F-1"]["host"]
    assert h["process"] == {"cpu_ms": 2500.0, "major_faults": 0, "gave_up": 432, "was_taken": 192, "read_bytes": 0, "throttled": 48, "throttled_us": 24000, "pinned_bytes": 2 ** 24, "pinned_anew": 0, "pinned_anew_us": 0.0}
    assert h["cpus_it_ran_on"] == {"main": 2, "backward": 1} and h["main"]["major_faults"] == 0 and d["draws"]["F-1"]["this_process"]["first_ran_on"] == {"main": [3, 0], "backward": [40, 1]}
    assert d["draws"]["F-1"]["this_process"]["held"] == LAYOUT["held"] and d["draws"]["F-1"]["this_process"]["kb"]["Rss"] == 10 ** 7
    assert "s_per_step" not in d["draws"]["X-1"] and "s_per_step" not in d["draws"]["P-1"] and "against" not in d["draws"]["P-1"]
    assert len(d["draws"]["F-2"]["steps_ms_by_ten"]) == 6 and len(d["draws"]["F-2"]["against"]["F-1"]["by_ten"]) == 6 and list(d["draws"]["F-2"]["against"]) == ["F-1"]
    ships = max(d["draws"][t]["s_per_step"] for t in ("F-1", "F-2")) + sum(x["ms_a_step"] for x in d["edits"].values()) / 1e3
    assert abs(d["parts_that_ship_s"] - ships) < 6e-4 and any(x.startswith("THE PARTS THAT SHIP, ADDED UP") for x in d["says"])


def _no_collections(tag):
    def change(box):
        box[tag] = {**_receipt(tag, own=("freeze",), seed="other")}
        box[tag]["arm_hook"]["record"]["look"].update(parts=[])
        box[tag]["arm_hook"]["record"]["look"]["collections"]["edges"] = [{"on": True, "frozen": 0}] * 61
    return change


@pytest.mark.parametrize("seconds,peak,worth", [(1.80, 23.8, True), (1.80, 24.0, False), (2.10, 23.8, False)])
def test_worth_a_test_only_by_what_ships_from_the_slower_base_draw(seconds, peak, worth):
    def change(box):
        for t, s in (("F-1", seconds - 0.04), ("F-2", seconds)):
            _steps(box[t], [s * 1e3] * 60)
        box["A-1"]["peak_vram_gb"] = peak
        _steps(box["A-1"], [1700.0] * 60)                    # what runs with parts that no package ships decides nothing
    d = judged(change)
    assert d["worth_a_registered_test"] is worth and abs(d["parts_that_ship_s"] - (seconds - 0.065)) < 0.012, d["says"]


def test_a_drift_does_not_look_like_an_edit(monkeypatch):
    def change(box):
        for i, m in enumerate(box["X-1"]["arm_hook"]["record"]["micro_batches"]):
            m["card_ms"] = [x + 0.5 * i for x in m["card_ms"][:4]] + m["card_ms"][4:]
    monkeypatch.setattr(sys.modules[__name__], "MARK", {"kernel": 0.0, "package": 0.0})
    d = judged(change)["edits"]
    assert all(abs(x["ms_a_step"]) < 12 for x in d.values()), d


def _set(tag, *path):
    *keys, last, value = path

    def change(box):
        at = box[tag]
        for k in keys:
            at = at[k]
        at[last] = value
    return change


K = ("arm_hook", "record", "look")


@pytest.mark.parametrize("tag,change,why", [
    ("X-1", _set("X-1", *K, "levels", 20, "one write", "1"), "the switches in step 21 are"),
    ("X-1", _set("X-1", *K, "counts", "one write", 10, {"2": 300, "1": 20}), "switch one write in step 11"),
    ("X-1", _set("X-1", *K, "counts", "one upload", None), "switch one upload: no count of what it did"),
    ("A-1", _set("A-1", *K, "counts", "optimizer", 30, {"waits": 577, "tensors": 576}), "switch optimizer in step 31"),
    ("F-2", _set("F-2", *K, "counts", "optimizer", 30, {"waits": 2, "tensors": 576}), "switch optimizer in step 31"),
    ("F-2", _set("F-2", *K, "counts", "optimizer", 30, {"waits": 1, "tensors": 0}), "switch optimizer in step 31"),
    ("A-1", _set("A-1", *K, "counts", "one upload", 30, {"built": 384, "found": 0, "not_served": 0}), "switch one upload in step 31"),
    ("A-1", _set("A-1", *K, "counts", "one upload", 30, {"built": 384, "found": 384, "not_served": 8}), "switch one upload in step 31"),
    ("A-1", _set("A-1", *K, "counts", "one upload", 30, None), "switch one upload in step 31"),
    ("F-1", _set("F-1", *K, "counts", "one write", 30, {"1": 0, "2": 1}), "switch one write in step 31"),
    ("F-1", _set("F-1", *K, "counts", "saved state", 30, {"1": 1, "kept": 161}), "switch saved state in step 31"),
    ("A-1", _set("A-1", *K, "counts", "saved state", 30, {"1": 160, "kept": 161}), "switch saved state in step 31"),
    ("G-1", _set("G-1", *K, "host", "process", []), "no reading of the host at every step's edge"),
    ("F-1", _set("F-1", *K, "counts", "one upload", 59, {"built": 0, "found": 0, "not_served": 1}), "switch one upload in step 60"),
    ("G-1", _set("G-1", *K, "collections", "edges", [{"on": True, "frozen": 0}] * 61), "objects set aside from the collector: [0]"),
    ("F-2", _set("F-2", *K, "collections", "edges", [{"on": True, "frozen": 9}] * 61), "objects set aside from the collector: [9]"),
    ("G-1", _set("G-1", *K, "collections", "edges", [{"on": False, "frozen": 9}] * 61), "automatic collection was off"),
    ("G-1", _set("G-1", *K, "collections", "steps", []), "no record of the collector"),
    ("B-1", _set("B-1", *K, "host", "masks", [{"main": "8-15", "backward": "0-63"}] * 60), "the backward thread was allowed on ['0-63'], not on 8-15"),
    ("B-1", _set("B-1", *K, "host", "masks", [{"main": "8-15"}] * 60), "the backward thread was allowed on ['None']"),
    ("F-1", _set("F-1", *K, "host", "masks", [{"main": "8-15", "backward": "8-15"}] * 60), "the main thread was allowed on ['8-15'], not on 0-63"),
    ("G-1", _set("G-1", *K, "uploads", []), "no count of the compiles and uploads"),
    ("G-1", _set("G-1", *K, "arm", "F"), "the hook ran arm F"), ("G-1", _set("G-1", *K, "parts", []), "the hook ran arm G with []"),
    ("P-1", _set("P-1", *K, "samples", {"taken": 0}), "no samples"), ("B-1", _set("B-1", "status", "oom"), "status oom"),
    ("B-1", _set("B-1", "tag", "G-1"), "the receipt calls itself G-1"), ("B-1", _set("B-1", "clock", {"verdict": "REFUSE", "why": "slow"}), "card clock REFUSE"),
    ("B-1", _set("B-1", "kernel_calls_per_step", 9, 768), "step 10 has [768]"),
    ("B-1", _set("B-1", "env", "commits", "grouped-nf4-gemm", "0" * 40), "not the pinned"),
    ("X-1", _set("X-1", "arm_hook", "record", "first_step", {**STEP, "batch_sha256": "0" * 64}), "whose gradients were checked")])
def test_a_draw_that_did_not_do_what_its_name_says_is_void(tag, change, why):
    d = judged(change)
    assert list(d["void"]) == [tag] and any(why in x for x in d["void"][tag]), d["void"]
    assert tag not in d["draws"] and any(x.startswith(f"VOID {tag}: ") for x in d["says"])


def test_a_late_compile_is_named_and_stays():
    d = judged(_set("X-1", *K, "compiled", 22, 3))
    assert d["draws"]["X-1"]["compiled_in_steps"] == [[23, 3]] and "A COMPILE IN COMPARED STEPS OF X-1: 23; they stay in the score" in d["says"] and d["edits"] == judged()["edits"]


def test_a_step_that_keeps_no_layer_says_nothing_against_the_saved_state_s_edit():
    d = judged(_set("A-1", *K, "counts", "saved state", 30, {"1": 0, "kept": 0}))
    assert d["void"] == {}, d["void"]


@pytest.mark.parametrize("wrong,why", [({}, None), ({"again": 993}, "993 of 994 tensors were made again in 142 kept passes, 7.0 a pass"), ({"other": 1}, "1 held another tensor"),
    ({"named": 852, "again": 852}, "6.0 a pass and not 7"), ({"places": {**PLACED["places"], "activation": [142, 141]}}, "'activation': [142, 141]"),
    ({"ways": [x for x in red.PLACES if x != "keys and values"]}, "no way known to keys and values")])
def test_a_tensor_that_was_held_whole_is_told_and_stops_nothing(wrong, why):
    d = judged(said={**SAID, "package": {**SAID["package"], "placed": {**PLACED, **wrong}}})
    told = [x for x in d["says"] if "DID NOT TAKE EVERYWHERE in the check of package" in x]
    assert d["void"] == {} and "worth_a_registered_test" in d and (told == [] if why is None else why in told[0]), d["says"]


def test_the_profiler_s_own_waits_are_not_the_optimizer_s():
    d = judged(_set("F-1", *K, "counts", "optimizer", 57, {"waits": 579, "tensors": 576}))
    assert d["void"] == {}, d["void"]


ALIKE = {"tensors": 576, "of_8_bits": 570, "steps": 3, "groups": 48, "direct": 1710, "waits": 144, "waits_off": 1728, "different": []}


@pytest.mark.parametrize("wrong,why", [({}, None), ({"different": [7]}, "other bytes: [7]"), ({"direct": 1709}, "itself 1709 times for 570"), ({"direct": 0, "of_8_bits": 0}, "itself 0 times"),
                                       ({"waits": 145}, "waited 145 times"), ({"waits_off": 144}, "and 144 without"), ({"tensors": 0}, "was not compared"), ({"steps": 0}, "was not compared"),
                                       (None, "was not compared")])
def test_the_optimizer_s_proof(wrong, why):
    said = red.optimizer_as_named(None if wrong is None else {**ALIKE, **wrong})
    assert said == [] if why is None else any(why in x for x in said), said


def test_wrong_gradients_take_the_edits_speed_and_nothing_else():
    d = judged(said={**SAID, "package": {"verdict": "DIFFER", "why": ["1"], "first_step": STEP}})
    assert list(d["void"]) == ["X-1", "A-1"] and "edits" not in d and "worth_a_registered_test" not in d and "B-1" in d["draws"]


def test_draws_of_two_machines_or_of_another_plan_are_not_compared():
    assert judged(_set("B-1", "env", "host", "uuid", "v"))["says"] == ["NOTHING CAN BE COMPARED: more than one host"]
    assert "another plan" in judged(plan="q" * 64)["says"][0]


# -- arm A's parts ---------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bound,parts", [(-30.0, ["freeze", "bound"]), (30.0, ["freeze"])])
def test_a_part_that_showed_harm_is_left_out(bound, parts):
    box = {"F-1": _receipt("F-1"), "G-1": _receipt("G-1"), "B-1": _receipt("B-1", change=bound)}
    d = red.compose(box, BOX)
    assert d["parts"] == parts and set(d["why"]) == {"freeze", "bound"} and "ms a step" in d["why"]["bound"], d


def test_a_part_whose_draw_says_nothing_is_left_out():
    box = {"F-1": _receipt("F-1"), "G-1": _receipt("G-1", change=80.0), "B-1": _receipt("B-1", change=-90.0)}
    assert red.compose(box, BOX)["parts"] == ["freeze", "bound"]              # the collector's own time judges G: another process may be slower for other reasons
    more = copy.deepcopy(box)
    more["G-1"]["arm_hook"]["record"]["look"]["allocated"][57] += 2 * 10 ** 7
    assert red.compose(more, BOX)["parts"] == ["bound"]                       # a cycle that holds memory would show there
    for tag, left in (("G-1", ["bound"]), ("B-1", ["freeze"]), ("F-1", [])):
        assert red.compose({**box, tag: {**box[tag], "clock": {"verdict": "REFUSE", "why": "x"}}}, BOX)["parts"] == left
    assert red.compose({"F-1": box["F-1"]}, BOX) == {"parts": [], "why": {"freeze": "not run", "bound": "not run"}}
    stalls = copy.deepcopy(box)
    for m in stalls["B-1"]["arm_hook"]["record"]["micro_batches"][12:22]:
        m["card_ms"][0] += 800
    assert red.compose(stalls, BOX)["parts"] == ["freeze"]                    # the mean counts beside the middle


# -- what runs next --------------------------------------------------------------------------------------------------------------------------------
def _order(left=None, said=SAID, box=BOX, change=None):
    found, draws = {}, []
    while (tag := red.next_one(red.GATES, draws, said, found, box, left and left - red.DRAW_S * len(draws))) not in ("DONE", "STOP"):
        draws.append(tag)
        found[tag] = _receipt(tag, own=() if tag == "A-1" else None)
        if change:
            change(found)
    return draws, tag


@pytest.mark.parametrize("draws,without", [(7, ()), (6, ("P-1",)), (5, ("P-1", "B-1")), (4, ("P-1", "B-1", "G-1")), (3, ("P-1", "B-1", "G-1", "X-1"))])
def test_what_goes_when_the_time_is_short(draws, without):
    assert _order(left=draws * red.DRAW_S + 5) == ([t for t in red.ORDER if t not in without], "DONE")


def test_the_order_and_its_ends():
    assert _order() == (list(red.ORDER), "DONE")
    assert _order(box={"complex": {**BOX["complex"], "cpus": None}}) == ([t for t in red.ORDER if t != "B-1"], "DONE")
    wrong = {**SAID, "A": {"verdict": "DIFFER", "why": [], "first_step": STEP}}
    assert _order(said=wrong) == (["F-1", "B-1", "G-1", "F-2", "P-1"], "DONE")

    def slow(found):
        for r in found.values():
            r["clock"] = {"verdict": "REFUSE"}
    assert _order(change=slow) == (["F-1", "B-1"], "STOP")
    assert _order(change=lambda found: found["F-1"].update(status="oom")) == (["F-1"], "STOP")
    assert red.next_one(red.GATES[:2], [], {**SAID, "F": {"verdict": "DIFFER"}}, {}, BOX) == "STOP"
    assert [red.next_one(red.GATES[:n], [], SAID, {}, BOX) for n in range(5)] == list(red.GATES)


def test_arm_a_is_written_down_before_it_starts(tmp_path, monkeypatch):
    for f in ("gates-started.txt", "draws-started.txt"):
        (tmp_path / f).write_text("".join(f"{t}\n" for t in (red.GATES if f[0] == "g" else red.ORDER[:4])))
    (tmp_path / "box.json").write_text(json.dumps(BOX))
    found = {t: _receipt(t) for t in red.ORDER[:4]}
    monkeypatch.setattr(red, "receipts", lambda folder: found)
    monkeypatch.setattr(red, "gradients", lambda folder: SAID)
    assert red.hand_out(tmp_path) == "A-1" and "freeze" in json.loads((tmp_path / "arm-A.json").read_text())["parts"]
    assert (tmp_path / "draws-started.txt").read_text().split()[-1] == "A-1"


# -- the switches ----------------------------------------------------------------------------------------------------------------------------------
def test_each_arm_states_every_switch():
    for tag in (*red.GATES, *red.ORDER):
        env = red.switches(tag, {"parts": ["freeze"]})
        assert set(env) == {*red.BASE, *(x["env"] for x in red.EDITS.values()), "KBH_ARM", "KBH_PARTS"} and all(isinstance(v, str) for v in env.values())
    on = {tag: {name for name, x in red.EDITS.items() if red.switches(tag)[x["env"]] == x["on"]} for tag in (*red.GATES, *red.ORDER)}
    assert on["gate-kernel"] == {"one write", "one upload"} and on["gate-package"] == {"optimizer", "saved state"} and on["gate-A"] == on["A-1"] == set(red.EDITS)
    assert all(on[t] == set() for t in ("gate-F", "gate-F-again", "F-1", "F-2", "B-1", "G-1", "P-1", "X-1"))
    assert [red.parts(t, {"parts": ["bound"]}) for t in ("F-1", "G-1", "B-1", "A-1", "gate-A")] == [(), ("freeze",), ("bound",), ("bound",), ()]


# -- the host --------------------------------------------------------------------------------------------------------------------------------------
def _machine(at, nodes=2, groups=4, cores=8, card=1, threads=2):
    """``groups`` L3 groups of ``cores`` cores, the second threads numbered after all first ones, spread over ``nodes`` nodes."""
    n, base = groups * cores, at / "sys/devices/system"
    pci = at / "sys/bus/pci/devices/0000:82:00.0"
    pci.mkdir(parents=True)
    (pci / "numa_node").write_text(f"{card}\n")
    for c in range(n * threads):
        first = c % n // cores * cores
        d = base / f"cpu/cpu{c}"
        for i, (level, cpus) in enumerate(((1, [c]), (3, [first + k + t * n for t in range(threads) for k in range(cores)]))):
            (d / f"cache/index{i}").mkdir(parents=True)
            (d / f"cache/index{i}/level").write_text(f"{level}\n")
            (d / f"cache/index{i}/shared_cpu_list").write_text(host.shown(cpus) + "\n")
        (d / "topology").mkdir()
        (d / "topology/thread_siblings_list").write_text(host.shown([c % n + t * n for t in range(threads)]) + "\n")
    for k in range(nodes):
        (base / f"node/node{k}").mkdir(parents=True)
        (base / f"node/node{k}/cpulist").write_text(host.shown([c for c in range(n * threads) if c % n * nodes // n == k]) + "\n")
    return at


def test_the_group_is_on_the_card_s_node_and_the_least_busy_there(tmp_path):
    m = _machine(tmp_path)
    load = {**{c: 0.0 for c in range(16)}, **{c: 0.5 for c in range(16, 24)}, **{c: 0.1 for c in range(24, 32)}}
    g = host.choose("00000000:82:00.0", range(64), m, load)
    assert (g["cpus"], g["cores"], g["node"], g["nodes"], g["groups"], g["node_is_the_whole_machine"]) == ("24-31,56-63", 8, 1, 2, 2, False)
    assert host.choose("0000:82:00.0", range(64), m, dict.fromkeys(range(64), 0.2))["cpus"] == "16-23,48-55"           # equals: the first
    few = host.choose("0000:82:00.0", [*range(16, 19), *range(48, 51), *range(24, 29)], m, load)
    assert few["cpus"] == "24-28" and few["cores"] == 5 and few["groups"] == 1                                         # three cores with both threads are three


@pytest.mark.parametrize("make,allowed,why", [
    (lambda at: _machine(at, card=-1), range(64), "which NUMA node the card is on"), (lambda at: at, range(8), "which NUMA node the card is on"),
    (lambda at: _machine(at), range(16), "no L3 cache"), (lambda at: _machine(at, cores=2), range(16), "no group of 4 cores")])
def test_no_group_is_named_with_its_reason(tmp_path, make, allowed, why):
    g = host.choose("0000:82:00.0", allowed, make(tmp_path), {})
    assert g["cpus"] is None and why in g["why"], g


def test_one_node_needs_no_word_about_the_card(tmp_path):
    g = host.choose("0000:82:00.0", range(64), _machine(tmp_path, nodes=1, card=-1), {})
    assert g["cpus"] == "0-7,32-39" and g["node_is_the_whole_machine"] is True and host.bind_memory(g["node"], g["nodes"]) == "one node"


def test_lists_of_cpus():
    assert host.cpulist("0-3,8,10-11\n") == (0, 1, 2, 3, 8, 10, 11) and host.shown((11, 0, 1, 2, 3, 8, 10)) == "0-3,8,10-11" and host.cpulist("") == ()


def test_what_the_kernel_counts_of_a_thread(tmp_path):
    d = tmp_path / "7"
    d.mkdir()
    (d / "schedstat").write_text("5000 70 9\n")
    (d / "sched").write_text("x (7, #threads: 3)\n---\nse.nr_migrations                    :                   12\n")
    (d / "status").write_text("Name:\tx\nCpus_allowed_list:\t0-3,8\nvoluntary_ctxt_switches:\t150\nnonvoluntary_ctxt_switches:\t3\n")
    fields = [str(i) for i in range(1, 53)]
    fields[1], fields[2] = "(a) b)", "S"                    # field 10: faults without a disk, 12: with one, 39: the CPU
    (d / "stat").write_text(" ".join(fields) + "\n")
    got = dict(zip(host.COUNTS, host.thread(7, tmp_path)))
    assert got == {"run_ns": 5000, "wait_ns": 70, "migrations": 12, "gave_up": 150, "was_taken": 3, "minor_faults": 10, "major_faults": 12, "last_cpu": 39}
    assert host.allowed(7, tmp_path) == "0-3,8" and host.state(7, tmp_path) == "S" and host.thread(8, tmp_path) == [None] * 8 and host.state(8, tmp_path) == "?"
    assert host.less([5, 5, None, 5, 5, 5, 5, 3], [1, 2, 3, 4, 5, None, 5, 9]) == [4, 3, None, 1, 0, None, 0, 3] and host.less([1] * 8, None) == [None] * 8


def test_what_two_processes_do_not_share(tmp_path):
    for f, s in {"proc/self/maps": "55d0-55d9 r-xp 0 08:01 7    /usr/bin/python3.11\n55e0-55f0 rw-p 0 00:00 0     [heap]\n7f0000000000-7f0000400000 rw-s 0 00:05 9   /dev/nvidiactl\n"
                                   "7f1000000000-7f1000001000 rw-s 0 00:05 9   /dev/nvidia0\n7f2000000000-7f2000400000 rw-p 0 00:00 0 \n7f30-7f40 r-xp 0 08:01 8  /lib/x86_64-linux-gnu/libc.so.6\n7ffd-7ffe rw-p 0 00:00 0   [stack]\n",
                 "proc/self/smaps_rollup": "55d0-7ffe ---p 0 00:00 0 [rollup]\nRss:     1000 kB\nAnonHugePages:   2048 kB\n", "proc/sys/kernel/randomize_va_space": "2\n",
                 "sys/kernel/mm/transparent_hugepage/enabled": "always [madvise] never\n"}.items():
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text(s)
    got = host.layout({"ring": 0x7f0000200040, "other": 0x7f2000000000, "gone": 5}, tmp_path)
    assert got["starts"] == {"program": "0x55d0", "heap": "0x55e0", "stack": "0x7ffd", "libc": "0x7f30", "libtorch": None, "driver": None}
    assert got["driver"] == [["0x7f0000000000", 4 << 20, "/dev/nvidiactl"]]      # the small one is no buffer
    assert got["held"] == {"ring": ["0x7f0000200040", 64, "/dev/nvidiactl"], "other": ["0x7f2000000000", 0, "no name"], "gone": ["0x5", 5, None]}
    assert (got["random_addresses"], got["huge_pages"], got["kb"]["Rss"], got["kb"]["AnonHugePages"], got["kb"]["Swap"]) == ("2", "madvise", 1000, 2048, None) and got["a_hash"] == hash("kbh")
    assert host.layout(root=tmp_path / "none")["starts"]["heap"] is None and len(host.process(tmp_path)) == len(host.PROCESS)


def test_the_load_and_the_memory(tmp_path):
    (tmp_path / "proc").mkdir()
    stat = tmp_path / "proc/stat"
    stat.write_text("cpu  1 1 1 1\ncpu0 100 0 0 100 0 0 0 0 0 0\ncpu1 0 0 0 200 0 0 0 0 0 0\n")

    def sleep(s):
        stat.write_text("cpu  1 1 1 1\ncpu0 150 0 0 150 0 0 0 0 0 0\ncpu1 0 0 0 250 50 0 0 0 0 0\n")
    assert host.busy(2, tmp_path, sleep) == {0: 0.5, 1: 0.0}
    maps = tmp_path / "numa_maps"
    maps.write_text("7f0 default anon=3 N0=1000 N1=500 kernelpagesize_kB=4\n7f1 default huge N1=2 kernelpagesize_kB=2048\n")
    assert host.memory_by_node(maps) == {"0": 0.004, "1": 0.006} and host.memory_by_node(tmp_path / "none") is None
    (tmp_path / "sys/fs/cgroup").mkdir(parents=True)
    (tmp_path / "sys/fs/cgroup/cpu.stat").write_text("usage_usec 5\nnr_periods 4\nnr_throttled 3\nthrottled_usec 99\n")
    assert host.throttled(tmp_path) == [3, 99] and host.throttled(tmp_path / "x") == [None, None] and host.process(tmp_path)[-2:] == [3, 99]
    (tmp_path / "old/sys/fs/cgroup/cpu").mkdir(parents=True)
    (tmp_path / "old/sys/fs/cgroup/cpu/cpu.stat").write_text("nr_periods 4\nnr_throttled 3\nthrottled_time 99500\n")
    assert host.throttled(tmp_path / "old") == [3, 99]
