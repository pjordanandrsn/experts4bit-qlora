# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBL (bench/kbl): the scoring on receipts whose answer is known. The whole run in miniature is tests/test_kbl_box.py."""
import copy
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KBL = ROOT / "bench" / "kbl"
CONFIG = ROOT / "tests" / "fixtures" / "topology_controls" / "qwen3-30b-a3b"


def _module(name):
    spec = importlib.util.spec_from_file_location(name, KBL / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


red = _module("kbl_reduce")
red.use("kbl-5090-1")                                      # the lane's first box, with both arms; the second one is at the end
TIME = {"D": 2.40, "K": 1.99, "F": 1.95}
PEAK = {"D": 23.002, "K": 23.8, "F": 23.9}
HOST = {"uuid": "u", "container_host": "c", "driver_version": "1", "cpu": "p", "pcie.link.gen.current": "5"}
SIZES, LONG, THIRD = (930, 828, 498, 322), 1510, 502
STEP = {"base": {"model": "m"}, "batch_sha256": "b" * 64, "objective": "o"}


def _pair(arm, slots, peak=23.77):
    kept = red.step_layers(arm, [slots] * 2)
    return {"slots": slots, "attention_ran": red.attention(kept), "kept": [[slots, n] for n in kept] if arm != "D" else [],
            "gradients": {"tensors": 576, "missing": [], "zero": [], "not finite": []},
            "passes": [{"before": 19e9, "forward": {"peak": 22e9, "after": 20e9}, "loss_backward": {"peak": (peak - 1) * 1e9, "after": 19e9}, "loss": 1.0},
                       {"before": 20e9, "forward": {"peak": 22e9, "after": 21e9}, "loss_backward": {"peak": peak * 1e9, "after": 20e9}, "loss": 1.0}]}


def _identity(arm):
    return {"compact_delta": arm != "D", "layers_kept": {"layers": 0, "checkpointed_children": 0}, "whole_layers": 0, "kept_at": {"MoE half": [], "whole": []},
            "kept_layers": {"limit_bytes": 24_000_000_000, "layers": 48, "arm": arm} if arm != "D" else None,
            "attention_fused": {"fused": 48, "refused": {}}, "checkpoints": {"layer reentrant": 48}, "launches": {"triton": red.TRITON}}


def _steps(s, draw=1):
    """60 step times whose median from step 11 on is ``s`` seconds, and that median. The first ten are slow, as they are on a card."""
    return {"step_ms": [s * 1e3 + 900.0 + draw] * 10 + [s * 1e3 + d for d in (-3.0, 0.0, 0.0, 3.0, 40.0)] * 10, "s_per_step_median_11plus": s}


def _receipt(tag):
    arm, draw = tag.rsplit("-", 1)
    n = red.step_layers(arm, SIZES)
    marks = [{"positions": list(SIZES), "card_ms": [p * 0.6 - 2.5 * k for p, k in zip(SIZES, n)] + [55.0], "host_ms": [0.0] * 5} for _ in range(60)]
    record = {**_identity(arm), "first_step": STEP, "edges": [{"i": i, "outside_the_allocator": 8 * 10 ** 8} for i in range(61)], "trainable": {"experts": {}},
              "no_gradient_in_the_first_step": [], "peak_reserved": 236 * 10 ** 8, "peak_whole_card": 243 * 10 ** 8, "micro_batches": marks,
              "kept_by_micro_batch": [[p, k] for _ in range(60) for p, k in zip(SIZES, n)] if arm != "D" else [],
              "third_micro_batch": _pair(arm, THIRD, 21.8), "longest_micro_batch": _pair(arm, LONG)}
    if arm == "K":
        record["rebuild_cost"] = {"micro_batches": [{"positions": 536, "layers": 35, "with": [400.0, 402.0], "without": [390.0, 391.5]}] * 12}
    return {"tag": tag, "status": "ok", **_steps(TIME[arm] + 0.004 * (int(draw) - 1), int(draw)), "losses": [1.5] * 60, "n_wrong_batches": 0, "lora_path_present": True, "lora_path_loop_steps": [],
            "kernel_calls_per_step": [2 * sum(96 - k for k in n)] * 60, "init_sha": "a", "matched_init_sha": "b", "start_sha_as_bf16": "c", "eval_loss_step0": 1.7,
            "eval_loss_final": 1.2, "trainable_params": 5, "peak_vram_gb": PEAK[arm], "tokens": {"sha256": red.TOKENS_SHA256}, "arm_file": {"sha256": red.ARM_FILE_SHA256},
            "env": {"host": dict(HOST), "gpu": "g", "torch": red.TORCH, "commits": {"experts4bit-qlora": red.E4B_SHA, "grouped-nf4-gemm": red.GNF4_SHA}},
            "clock": {"verdict": "PASS", "sm_median": 2902}, "arm_hook": {"record": record}}


SAID = {a: {"verdict": "PASS", "why": [], "first_step": STEP} for a in red.ARMS}


def judged(change=None, said=SAID, **kw):
    """The verdict on a good box after ``change(receipts)``."""
    box = {t: _receipt(t) for t in red.ORDER}
    if change:
        change(box)
    return red.verdict(box, said, **kw)


def _times(**s):
    def change(box):
        for arm, pair in s.items():
            for t, x in zip(red.DRAWS[arm], pair):
                box[t].update(_steps(x, 10 + int(t[-1])))             # no two draws take the same times
    return change


def _out_of_memory(box, *tags):
    for t in tags:
        r = box[t]
        h = r["arm_hook"]["record"]
        box[t] = {"status": "oom", "phase": "train", "env": r["env"], "arm_file": r["arm_file"], "where": {
            "step": 7, "micro_batch": 3, "positions": 1130, "after_the_last_backward": False, "outside_the_allocator": 9 * 10 ** 8,
            "record": {k: h[k] for k in (*_identity("K"), "first_step")}}}


def test_a_good_box():
    d = judged()
    assert d["void"] == {} and d["verdict"] == "GOAL, READ ON F: MET. BESIDE IT, K: A GAIN AND NOT THE GOAL. THE SETTING WORKS AS F", d["verdict"]
    f = d["goal"]["F"]
    assert f["s_per_step"] == [1.95, 1.954] and f["to_the_goal"] == {"ms_a_step": [-25.0, -21.0], "gb": [-0.1, -0.1]} and f["longest_micro_batch_peaks_gb"] == [[22.77, 23.77]] * 2
    assert f["over_D"] == [round(x / y, 4) for x in (1.95, 1.954) for y in (2.40, 2.404)]
    assert d["rebuild_ms_a_kept_pass"] == [round((401.0 - 390.75) / 35, 3)] * 2
    kept = [sum(red.step_layers(a, SIZES)) for a in ("K", "F")]
    assert kept[0] < kept[1] and [d["by_length"][a]["share_of_passes_kept"] for a in ("K", "F")] == [round(n / 192, 4) for n in kept]
    # 2.5 ms a kept pass were put in, at every length
    assert all(d["by_length"][a][h]["ms_saved_a_kept_pass"] == [2.5] * 4 for a in ("K", "F") for h in ("short", "long"))
    assert d["draws"]["F-1"]["peak_reserved_gb"] == 23.6 and d["draws"]["F-1"]["whole_card_estimate_gb"] == 24.3


@pytest.mark.parametrize("pair,says", [
    ((1.975, 1.975), "MET"), ((1.9751, 1.96), "AT THE GOAL WITHIN THE SPREAD, NOT MET"), ((1.988, 1.988), "AT THE GOAL WITHIN THE SPREAD, NOT MET"),
    ((1.9885, 1.989), "A GAIN AND NOT THE GOAL"), ((1.90, 1.98), "NOT MET: ONE DRAW ON EACH SIDE OF 1.975 S"), ((2.39, 2.401), "NOT MET, AND NO GAIN OVER D")])
def test_both_draws_must_be_at_the_goal_and_near_it_is_not_met(pair, says):
    assert judged(_times(F=pair))["goal"]["F"]["says"] == says


def test_the_other_arm_never_stands_in_for_the_named_one():
    d = judged(_times(F=(2.0, 2.0), K=(1.90, 1.90)))
    assert d["verdict"].startswith("GOAL, READ ON F: A GAIN AND NOT THE GOAL. BESIDE IT, K: MET.")


@pytest.mark.parametrize("where,value", [("run", 24.0), ("longest, first in its step", 24.0), ("longest, later", 24.001)])
def test_memory_counts_in_the_run_and_in_the_longest_text(where, value):
    def change(box):
        r = box["F-2"]
        passes = r["arm_hook"]["record"]["longest_micro_batch"]["passes"]
        if where == "run":
            r["peak_vram_gb"] = value
        else:
            passes[where.endswith("later")]["forward"]["peak"] = value * 1e9
    d = judged(change)
    assert d["goal"]["F"]["says"] == "NOT MET: ITS MEMORY IS NOT UNDER 24.0 GB" and d["goal"]["K"]["says"] == "A GAIN AND NOT THE GOAL"


def test_an_arm_that_runs_out_of_memory_does_not_meet_the_goal():
    d = judged(lambda box: _out_of_memory(box, "F-1"))
    assert d["goal"]["F"]["says"] == "NOT MET: IT DOES NOT FIT" and "step 7, micro-batch 3 of 1130 positions" in d["goal"]["F"]["why"][0]

    def later(box):
        box["F-1"]["arm_hook"]["record"]["longest_micro_batch"] = {"out_of_memory": "no", "outside_the_allocator": 9 * 10 ** 8, "slots": LONG, "passes": []}
    assert judged(later)["goal"]["F"]["says"] == "NOT MET: IT DOES NOT FIT"


@pytest.mark.parametrize("bad,form,says", [("F", "K", "NOT READ: ITS GRADIENTS ARE NOT D'S"), ("K", "F", "MET")])
def test_an_arm_whose_gradients_differ_is_not_read_and_the_setting_takes_the_other(bad, form, says):
    said = {**SAID, bad: {"verdict": "DIFFER", "why": ["1 of 576 gradients is another"], "first_step": STEP}}
    d = judged(said=said)
    assert d["the_setting_works_as"] == form and d["goal"]["F"]["says"] == says and {t for t in d["void"]} == set(red.DRAWS[bad])


def _set(tag, *path):
    *keys, last, value = path

    def change(box):
        at = box[tag]
        for k in keys:
            at = at[k]
        at[last] = value
    return change


H = ("arm_hook", "record")


@pytest.mark.parametrize("change,why", [
    (_set("F-1", *H, "kept_by_micro_batch", 4, 1, 12), "layers kept: 240 forwards of 240, and forward 5 is [[930, 12]], not the table's [[930, "),
    (_set("F-1", *H, "kept_by_micro_batch", []), "layers kept: 0 forwards of 240"),
    (_set("F-1", "kernel_calls_per_step", 9, 768), "step 10 has [768]"),
    (_set("F-1", *H, "kept_layers", None), "the setting is None"),
    (_set("F-1", *H, "kept_layers", "arm", "K"), "the setting is"),
    (_set("F-1", *H, "kept_layers", "limit_bytes", 25_000_000_000), "the setting is"),
    (_set("F-1", *H, "compact_delta", False), "compact form"),
    (_set("F-1", *H, "layers_kept", {"layers": 48, "checkpointed_children": 48}), "some other way"),
    (_set("F-1", *H, "checkpoints", {"layer non-reentrant": 48}), "not the reentrant one"),
    (_set("F-1", *H, "attention_fused", {"fused": 47}), "attention's fused products"),
    (_set("F-1", *H, "longest_micro_batch", "attention_ran", [2] * 48), "longest_micro_batch: attention's runs"),
    (_set("F-1", *H, "longest_micro_batch", "kept", 1, 1, 5), "longest_micro_batch: layers kept"),
    (_set("F-1", *H, "third_micro_batch", "gradients", "zero", ["x"]), "without a usable gradient"),
    (_set("F-1", *H, "no_gradient_in_the_first_step", ["x"]), "without a gradient in the first step"),
    (_set("F-1", *H, "first_step", {**STEP, "batch_sha256": "0" * 64}), "whose gradients were checked"),
    (_set("F-1", *H, "launches", "triton", "3.8.0"), "Triton 3.8.0"),
    (_set("F-1", "lora_path_loop_steps", [3]), "one by one"),
    (_set("F-1", "n_wrong_batches", 1), "not the registered one"),
    (_set("F-1", "env", "commits", "experts4bit-qlora", "0" * 40), "not the pinned"),
    (_set("F-1", "clock", {"verdict": "REFUSE", "why": "slow"}), "card clock REFUSE")])
def test_a_draw_that_did_not_do_what_its_name_says_is_void(change, why):
    d = judged(change)
    assert list(d["void"]) == ["F-1"] and any(why in x for x in d["void"]["F-1"]), d["void"]
    assert d["goal"]["F"]["says"].startswith("NOT READ")


def test_d_with_the_setting_on_is_not_d():
    d = judged(_set("D-1", *H, "kept_layers", {"limit_bytes": 24_000_000_000, "layers": 48, "arm": "K"}))
    assert "the setting is" in d["void"]["D-1"][0] and d["goal"]["F"]["over_D"] is None
    assert d["goal"]["K"]["says"] == "NOT MET; a gain over D is not read"


@pytest.mark.parametrize("change,why", [
    (_set("K-1", "eval_loss_step0", 1.8), "eval_loss_step0 is not one value"), (_set("K-1", "env", "host", "uuid", "other"), "more than one host")])
def test_draws_that_cannot_be_compared_void_the_box(change, why):
    d = judged(change)
    assert d["verdict"] == "VOID" and why in d["void"]["the box"][0]


def test_another_plan_on_the_box_voids_it():
    assert judged(box={"plan_sha256": "a" * 64}, plan="b" * 64)["verdict"] == "VOID"
    assert judged(box={"plan_sha256": "a" * 64}, plan="a" * 64)["verdict"].startswith("GOAL")


def test_a_moved_held_out_loss_stops_everything():
    d = judged(lambda box: [_set(t, "eval_loss_final", 1.206)(box) for t in red.DRAWS["F"]])
    assert d["held_out_minus_D"] == {"K": 0.0, "F": 0.006} and d["verdict"].startswith("STOP: the held-out loss moved in F")


# -- Amendment 1: a number that is missing or not finite -------------------------------------------------------------------------------------------
def test_without_a_held_out_loss_to_compare_with_the_goal_is_not_met():
    for d in (judged(lambda box: box.pop("D-2")), judged(_set("D-2", "clock", {"verdict": "REFUSE", "why": "slow"}))):
        assert d["held_out_minus_D"] == {"K": None, "F": None} and d["goal"]["F"]["says"] == "NOT READ: THE HELD-OUT LOSS IS NOT COMPARED WITH D'S"
        assert "MET" not in d["verdict"].split(". BESIDE")[0] and d["goal"]["K"]["says"] == "NOT MET; a gain over D is not read"

    def slow_too(box):
        _times(F=(1.99, 1.98))(box)
        del box["D-2"]
    assert judged(slow_too)["goal"]["F"]["says"] == "AT THE GOAL WITHIN THE SPREAD, NOT MET"


LONGEST = (*H, "longest_micro_batch")


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), float("-inf"), "1.9", True])
@pytest.mark.parametrize("path,why", [
    (("s_per_step_median_11plus",), "median step"), (("step_ms", 0), "step times"), (("step_ms", 59), "step times"), (("peak_vram_gb",), "memory peaks"),
    ((*H, "peak_reserved"), "memory peaks"), ((*H, "peak_whole_card"), "memory peaks"), ((*H, "micro_batches", 30, "card_ms", 4), "card's times"),
    (("losses", 7), "training losses"), (("eval_loss_final",), "held-out losses"), (("eval_loss_step0",), "held-out losses"),
    ((*LONGEST, "passes", 0, "forward", "peak"), "in the longest text"), ((*LONGEST, "passes", 1, "loss_backward", "peak"), "in the longest text"),
    ((*LONGEST, "passes", 1, "loss"), "in the longest text")])
def test_a_number_that_is_missing_or_not_finite_voids_the_draw(path, why, bad):
    for tag in ("F-1", "D-2"):
        d = judged(_set(tag, *path, bad))
        assert list(d["void"]) == [tag] and [x for x in d["void"][tag] if why in x], d["void"]
        assert d["goal"]["F"]["says"].startswith("NOT READ") and json.dumps(d, allow_nan=False)


@pytest.mark.parametrize("path,value,why", [
    (("step_ms",), [1950.0] * 59, "step times"), (("losses",), [1.5] * 59, "training losses"), ((*LONGEST, "passes"), [], "in the longest text"),
    (("tag",), "K-1", "calls itself K-1"), (("tag",), None, "calls itself None"), (("s_per_step_median_11plus",), 1.9498, "its own steps say 1.9500")])
def test_a_receipt_that_is_short_or_another_draw_s_is_void(path, value, why):
    d = judged(_set("F-1", *path, value))
    assert list(d["void"]) == ["F-1"] and any(why in x for x in d["void"]["F-1"]) and d["goal"]["F"]["says"].startswith("NOT READ"), d["void"]


def test_the_longest_text_is_the_registered_one_also_when_it_does_not_fit():
    def other(box):
        for part, value in (("slots", 1508), ("kept", [[1508, n] for n in red.step_layers("F", [1508] * 2)])):
            box["F-1"]["arm_hook"]["record"]["longest_micro_batch"][part] = value
    d = judged(other)
    assert d["void"]["F-1"] == ["the longest text it ran has 1508 positions, not 1510"] and d["goal"]["F"]["says"].startswith("NOT READ")

    def no_room(box):
        box["F-1"]["arm_hook"]["record"]["longest_micro_batch"] = {"out_of_memory": "no", "outside_the_allocator": 9 * 10 ** 8, "slots": 1600, "passes": []}
    d = judged(no_room)
    assert d["did_not_fit"] == {} and d["goal"]["F"]["says"].startswith("NOT READ")


def test_one_draw_on_each_side_is_not_met_and_its_gain_is_said_beside_it():
    says = {pair: judged(_times(F=pair))["goal"]["F"] for pair in ((1.90, 1.98), (1.98, 1.90), (1.90, 2.45))}
    assert {x["says"] for x in says.values()} == {"NOT MET: ONE DRAW ON EACH SIDE OF 1.975 S"} and [x["a_gain_over_D"] for x in says.values()] == [True, True, False]


# -- the gradient checks and the order -------------------------------------------------------------------------------------------------------------
def _checks(folder, change=lambda docs: None):
    """The files of all four checks, as the box leaves them, after ``change``."""
    pins = {"experts4bit-qlora": red.E4B_SHA, "grouped-nf4-gemm": red.GNF4_SHA}
    gg, docs = red.kml.grad_gate, {}
    for gate in red.GATES:
        arm = red.arm_of(gate)
        n = red.step_layers(arm, SIZES)
        docs[f"{gate}.json"] = {**_identity(arm), "commits": pins, "positions": list(SIZES), "attention_ran": red.attention(n), "for_inference": 0, "first_step": STEP,
                                "kept_by_micro_batch": [[p, k] for p, k in zip(SIZES, n)] if arm != "D" else [],
                                "adapters": {"installed": 576, "trained": 576, "in_one_only": []}}
    for arm in red.ARMS:
        docs[f"grad_gate-{arm}.json"] = {
            "schema": gg.SCHEMA, "reference": "D", "arm": arm, "kind": "repeat" if arm == "D" else "arms", "commits": {"reference": pins, "arm": pins}, **STEP,
            "expected": 576, "same_bytes": 576, "tolerance": None, "control": None if arm == "D" else {"verdict": "PASS"}}
    change(docs)
    for name, doc in docs.items():
        if doc is not None:
            (folder / name).write_text(json.dumps(doc))
    return docs


@pytest.fixture
def passing(monkeypatch):
    """The shared gate's own reading of a record is tested with the gate; here it says what the record's ``says`` does."""
    monkeypatch.setattr(red.kml.grad_gate, "verdict", lambda made: ((made or {}).get("says", "PASS") if made else "VOID", []))


def test_the_checks_of_a_good_box_pass(tmp_path, passing):
    _checks(tmp_path)
    assert {a: x["verdict"] for a, x in red.gradients(tmp_path).items()} == {"D": "PASS", "K": "PASS", "F": "PASS"}, red.gradients(tmp_path)


@pytest.mark.parametrize("name,key,value,why", [
    ("gate-F.json", "kept_by_micro_batch", [[930, 12], [828, 16], [498, 39], [322, 48]], "layers kept"),
    ("gate-F.json", "attention_ran", [2] * 48, "attention's runs"), ("gate-F.json", "kept_layers", None, "the setting is"),
    ("gate-F.json", "for_inference", 3, "training mode"), ("gate-F.json", "first_step", {}, "another step"),
    ("gate-F.json", "adapters", {"installed": 576, "trained": 575, "in_one_only": ["x"]}, "adapters that train"),
    ("grad_gate-F.json", "tolerance", {"relative": 0.01}, "the plan has none"), ("grad_gate-F.json", "reference", "K", "against K"),
    ("grad_gate-F.json", "control", None, "second reading"), ("grad_gate-F.json", "expected", 575, "575 gradients were compared")])
def test_a_check_that_shows_something_else_is_void(tmp_path, passing, name, key, value, why):
    _checks(tmp_path, lambda docs: docs[name].__setitem__(key, value))
    said = red.gradients(tmp_path)
    assert said["F"]["verdict"] == "VOID" and any(why in x for x in said["F"]["why"]), said["F"]
    assert said["K"]["verdict"] == said["D"]["verdict"] == "PASS"


def _run(folder, tries=None, said=None):
    """Hand out the whole run; every draw leaves the receipt of ``tries``, else a good one. Returns what was started."""
    ran = []
    while (tag := red.kml.hand_out(folder)) not in ("DONE", "STOP"):
        ran.append(tag)
        if tag in red.GATES:
            continue
        r = (tries or {}).get(tag, _receipt)(tag)
        clock = r.pop("clock", None)
        (folder / f"{tag}.json").write_text(json.dumps(r))
        (folder / f"clock-{tag}.json").write_text(json.dumps(clock))
        assert len(ran) < 30
    return ran, tag


def test_the_order(tmp_path, passing):
    _checks(tmp_path)
    assert _run(tmp_path) == ([*red.GATES, *red.ORDER], "DONE") and red.ORDER == ("D-1", "K-1", "F-1", "F-2", "K-2", "D-2")


@pytest.mark.parametrize("arm", ["K", "F"])
def test_a_failed_check_stops_that_arm_alone(tmp_path, passing, arm):
    _checks(tmp_path, lambda docs: docs[f"grad_gate-{arm}.json"].__setitem__("says", "DIFFER"))
    assert _run(tmp_path) == ([*red.GATES, *(t for t in red.ORDER if t[0] != arm)], "DONE")


def test_a_reference_that_does_not_repeat_itself_ends_the_run(tmp_path, passing):
    _checks(tmp_path, lambda docs: docs["grad_gate-D.json"].__setitem__("says", "DIFFER"))
    assert _run(tmp_path) == ([*red.GATES[:2]], "STOP")


def test_a_failed_clock_is_repeated_once_at_the_end(tmp_path, passing):
    _checks(tmp_path)
    seen = []

    def slow(tag):
        r = _receipt(tag)
        if not seen:
            r["clock"] = {"verdict": "REFUSE", "why": "slow", "sm_median": 2400}
        seen.append(tag)
        return r
    assert _run(tmp_path, {"K-1": slow})[0] == [*red.GATES, *red.ORDER, "K-1"]
    d = red.verdict(red.kml._receipts(tmp_path), red.gradients(tmp_path), red.kml._receipts(tmp_path, ".first"))
    assert d["void"] == {} and d["repeated"] == {"K-1": {"first_clock_mhz": 2400, "first_s_per_step": 1.99}}


def test_the_command_scores_a_folder(tmp_path, passing, monkeypatch, capsys):
    _checks(tmp_path)
    _run(tmp_path)
    (tmp_path / "box.json").write_text(json.dumps({"plan_sha256": hashlib.sha256((KBL / "KBL-PREREG.md").read_bytes()).hexdigest(), "cpu": "a CPU"}))
    monkeypatch.setattr("sys.argv", ["kbl_reduce.py", "score", str(tmp_path), "--run", "kbl-5090-1"])
    red.main()
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("VERDICT GOAL, READ ON F: MET.")
    assert json.loads((tmp_path / "kbl_verdict.json").read_text())["host"]["cpu"] == "a CPU"


# -- the table -------------------------------------------------------------------------------------------------------------------------------------
def test_the_table_reads_as_the_plan_says():
    assert [red.layers("K", p, first) for p in (2, 432, 434, 1130, 1510) for first in (True, False)] == [48, 48, 48, 48, 47, 47, 6, 6, 0, 0]
    assert all(red.layers("F", p, False) == red.layers("K", p, False) <= red.layers("F", p, True) for p in range(2, 1767, 2)) and red.layers("D", 2, True) == 0
    with pytest.raises(ValueError, match="the table ends at 1766"):
        red.layers("K", 1768, False)
    assert red.attention([48, 0]) == [3] * 48 and red.attention([1, 0]) == [4] * 47 + [3]


def test_the_checked_step_tells_the_arms_apart():
    k, f = red.step_layers("K", SIZES), red.step_layers("F", SIZES)
    assert k[0] < f[0] < 48 and k[1:] == f[1:] and len(set(k)) == 4 and red.step_layers("K", [134, 266, 662, 158]) == red.step_layers("F", [134, 266, 662, 158])


# -- Amendment 2: the second box, D and F on the code that ships -----------------------------------------------------------------------------------
@pytest.fixture
def second():
    red.use(red.LAST)
    yield red
    red.use("kbl-5090-1")


def test_the_box_runs_the_second_plan():
    fresh = _module("kbl_reduce")
    assert fresh.ORDER == ("D-1", "F-1", "F-2", "D-2") and fresh.GATES == fresh.kml.GATES == ("gate-D", "gate-D-again", "gate-F") and fresh.kml.ORDER == fresh.ORDER
    assert fresh.PLAN == "KBL-PREREG-AMENDMENT-2.md" and fresh.SWITCHES == {"D": {}, "F": {"NF4_QLORA_COMPACT_DELTA": "1", "KBL_KEEP": "F"}} and fresh.KEEP == ("F",)
    assert fresh.kml.E4B_SHA == fresh.E4B_SHA == fresh.RUNS["kbl-5090-2"][0]


MET = re.compile(r"(?<!NOT )\bMET\b")
STAYS = ". THE GOAL STAYS NOT MET"
MEDIANS = ". BOTH MEDIANS AT OR BELOW 1.975 S, AS A DESCRIPTION ONLY: "


def _loss(x):
    return lambda box: [_set(t, "eval_loss_final", x)(box) for t in red.DRAWS["F"]]


def test_the_second_box_reads_the_gain_and_never_the_goal(second):
    good = judged()
    assert good["void"] == {} and good["verdict"] == f"READ ON F: A GAIN OVER D{MEDIANS}YES{STAYS}" and list(good["reading"]) == ["F"] and good["held_out_minus_D"] == {"F": 0.0}
    assert good["goal"] == "NOT MET on kbl-5090-1; this box does not ask again" and "to_the_goal" not in good["reading"]["F"]
    assert "rebuild_ms_a_kept_pass" not in good and "the_setting_works_as" not in good and good["rules"] == "KBL-PREREG.md with Amendments 1 and 2"
    for pair, says in (((1.975, 1.975), "A GAIN OVER D" + MEDIANS + "YES"), ((1.9751, 1.96), "A GAIN OVER D" + MEDIANS + "NO"), ((1.9885, 1.989), "A GAIN OVER D" + MEDIANS + "NO"),
                       ((1.90, 1.98), "A GAIN OVER D" + MEDIANS + "NO"), ((2.39, 2.401), "NO GAIN OVER D" + MEDIANS + "NO")):
        now = judged(_times(F=pair))
        assert now["verdict"] == f"READ ON F: {says}{STAYS}"
        red.use("kbl-5090-1")
        then = judged(_times(F=pair))["goal"]["F"]
        assert all(now["reading"]["F"][k] == then[k] for k in ("s_per_step", "over_D", "a_gain_over_D", "peak_allocated_gb", "longest_micro_batch_peaks_gb"))
        red.use(red.LAST)
    d = judged(_loss(1.206))
    assert d["verdict"] == f"STOP: the held-out loss moved in F; nothing is recommended until that is explained{STAYS}" and d["reading"]["F"]["says"] == "NOT READ: THE HELD-OUT LOSS MOVED"


OVER = "ITS MEMORY IS NOT UNDER 24.0 GB"


def _together(*changes):
    return lambda box: [c(box) for c in changes]


@pytest.mark.parametrize("over", [("peak_vram_gb",), (*LONGEST, "passes", 0, "forward", "peak"), (*LONGEST, "passes", 1, "loss_backward", "peak")])
@pytest.mark.parametrize("high,lost", [("F-1", "F-2"), ("F-2", "F-1")])
def test_one_draw_over_the_limit_shows_when_the_other_is_lost(second, over, high, lost):
    """At the limit is over it. The other draw never ran, or is void: either way its loss hides nothing."""
    change = _set(high, *over, 24.0 if over == ("peak_vram_gb",) else 24.0e9)
    for gone in (lambda box: box.__setitem__(lost, None), _set(lost, "n_wrong_batches", 1)):
        d = judged(_together(change, gone))
        assert list(d["void"]) == [lost] and d["reading"]["F"]["read_from"] == [high] and d["verdict"] == f"READ ON F: {OVER}{STAYS}", d["verdict"]
        assert judged(gone)["reading"]["F"] == {"says": "NOT READ: a draw or its gradient check is missing or void"}
    both = judged(_together(change, _set(high, "n_wrong_batches", 1)))                 # a draw that is void itself shows nothing
    assert both["reading"]["F"]["says"].startswith("NOT READ: a draw")
    red.use("kbl-5090-1")                                  # the first box is judged by the rule it was read with
    assert judged(_together(change, lambda box: box.__setitem__(lost, None)))["goal"]["F"] == {"says": "NOT READ: a draw or its gradient check is missing or void"}


def test_a_moved_loss_hides_no_memory_over_the_limit(second):
    d = judged(_together(_loss(1.206), _set("F-2", "peak_vram_gb", 24.2)))
    assert d["verdict"] == f"STOP: the held-out loss moved in F; nothing is recommended until that is explained. {OVER}{STAYS}"


def test_a_moved_loss_hides_no_text_that_did_not_fit(second):
    """A draw can finish its steps and have a held-out loss, and run out of memory only in the longest text after them."""
    def no_room(box):
        box["F-2"]["arm_hook"]["record"]["longest_micro_batch"] = {"out_of_memory": "no", "outside_the_allocator": 8 * 10 ** 8, "slots": LONG, "passes": []}
    d = judged(_together(_loss(1.206), no_room))
    assert list(d["did_not_fit"]) == ["F-2"] and d["void"] == {} and d["held_out_minus_D"] == {"F": 0.006}, (d["did_not_fit"], d["void"])
    assert d["verdict"] == f"STOP: the held-out loss moved in F; nothing is recommended until that is explained. IT DOES NOT FIT{STAYS}"
    assert judged(no_room)["verdict"] == f"READ ON F: IT DOES NOT FIT{STAYS}"


def test_a_missing_draw_of_d_leaves_no_word_on_the_medians(second):
    d = judged(lambda box: box.__setitem__("D-2", None))
    assert d["verdict"] == f"READ ON F: NOT READ: a draw of D is missing or void{STAYS}" and "both_medians_at_or_below_1.975_s" not in d["reading"]["F"]


def test_a_void_box_says_that_the_goal_stays_not_met(second):
    d = judged(plan="b" * 64, box={"plan_sha256": "c" * 64})
    assert d["verdict"] == f"VOID{STAYS}" and d["goal"] == "NOT MET on kbl-5090-1; this box does not ask again"
    red.use("kbl-5090-1")
    first = judged(plan="b" * 64, box={"plan_sha256": "c" * 64})
    assert first["verdict"] == "VOID" and "goal" not in first


@pytest.mark.parametrize("change,said,says", [
    (None, SAID, "A GAIN OVER D"), (_times(F=(1.0, 1.1)), SAID, "A GAIN OVER D"), (_times(F=(1.99, 1.96)), SAID, "A GAIN OVER D"), (_times(F=(2.5, 2.6)), SAID, "NO GAIN OVER D"),
    (_times(F=(1.9, 1.9), D=(1.8, 2.4)), SAID, "NO GAIN OVER D"), (lambda box: _out_of_memory(box, "F-1"), SAID, "IT DOES NOT FIT"),
    (_set("F-1", "peak_vram_gb", 24.0), SAID, "ITS MEMORY IS NOT UNDER 24.0 GB"), (_set("F-1", "eval_loss_final", float("nan")), SAID, "NOT READ: a draw or its gradient check"),
    (_set("D-1", "eval_loss_final", float("nan")), SAID, "NOT READ: a draw of D is missing or void"), (_loss(1.206), SAID, "NOT READ: THE HELD-OUT LOSS MOVED"),
    (_loss(1.19), SAID, "NOT READ: THE HELD-OUT LOSS MOVED"), (None, {**SAID, "F": {"verdict": "DIFFER", "why": ["1 of 576"], "first_step": STEP}}, "NOT READ: ITS GRADIENTS ARE NOT D'S")])
def test_whatever_the_second_box_reads_the_goal_is_not_met(second, change, said, says):
    d = judged(change, said)
    assert d["reading"]["F"]["says"].startswith(says), d["reading"]["F"]
    assert not MET.search(json.dumps(d)) and d["verdict"].startswith(("STOP: ", "READ ON F: " + says)) and d["verdict"].endswith(STAYS), d["verdict"]
    assert MET.search("GOAL, READ ON F: MET") and MET.search("NOT READ. MET") and not MET.search(STAYS)


@pytest.mark.parametrize("path,why", [
    (("peak_vram_gb",), "memory peaks: not above zero"), ((*H, "peak_reserved"), "memory peaks: not above zero"),
    ((*LONGEST, "passes", 1, "forward", "peak"), "peaks and losses in the longest text: not above zero")])
def test_a_peak_of_zero_voids_the_draw(second, path, why):
    for value in (0, 0.0, -1.0):
        d = judged(_set("F-2", *path, value))
        assert d["void"] == {"F-2": [why]} and d["reading"]["F"]["says"].startswith("NOT READ")


def test_a_copied_draw_counts_for_neither(second):
    def copied(box):
        box["F-2"] = {**copy.deepcopy(box["F-1"]), "tag": "F-2"}
    d = judged(copied)
    assert d["void"] == {"F-1": ["its step times are those of F-2, all of them"], "F-2": ["its step times are those of F-1, all of them"]}
    assert d["reading"]["F"]["says"].startswith("NOT READ") and judged(_times(F=(1.95, 1.95)))["reading"]["F"]["says"] == "A GAIN OVER D"


def _hook(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(KBL))
    monkeypatch.syspath_prepend(str(ROOT / "bench" / "kml"))
    return _module("kbl_hook")


def test_the_allocator_is_read_between_the_steps_and_can_end_none(monkeypatch):
    hook, order = _hook(monkeypatch), []
    stats = {"reserved_bytes.all.current": 9, "segment.all.current": 3, "inactive_split_bytes.all.current": 2, "other": 1}

    class Card:
        def memory_stats(self):
            order.append("read")
            return stats
    monkeypatch.setattr(hook.kml.Observer, "step_edge", lambda self, i: order.append("lane KML's edge"))
    seen = hook.Observer(Card())
    seen.allocator = []
    seen.step_edge(0)
    assert order == ["lane KML's edge", "read"] and seen.allocator == [{"reserved_bytes": 9, "segments": 3, "split_and_unused_bytes": 2}]
    for broken in (object(), type("Card", (), {"memory_stats": lambda self: {}})(), type("Card", (), {"memory_stats": lambda self: 1 / 0})()):
        seen.cuda = broken
        seen.step_edge(1)
    assert seen.allocator[1:] == [None, None, None]


def test_the_arm_s_clock_is_closed_before_that_read_and_opened_after_it():
    body = (ROOT / "bench" / "tc1" / "tc1_trainer_arm.py").read_text(encoding="utf-8").split("    def _edge(self, last=False):")[1].split("\n\n\n")[0]
    where = [body.index(x) for x in ("now = time.perf_counter()", "dt = now - self.t_step", 'T.arm_hook_call(self.hook, "step_edge", i)', "self.t_step = time.perf_counter()")]
    assert where == sorted(where) and body.count("perf_counter()") == 2


@pytest.mark.parametrize("held", [None, [], [None] * 61, "nonsense", [{"reserved_bytes": float("nan")}] * 61, [{"reserved_bytes": 0, "segments": -1}]])
def test_what_the_allocator_holds_is_judged_by_nothing(second, held):
    plain = judged()
    assert judged(lambda box: [box[t]["arm_hook"]["record"].__setitem__("allocator_after_each_step", held) for t in red.ORDER]) == plain and plain["void"] == {}


def test_the_order_of_the_second_box(second, tmp_path, passing):
    _checks(tmp_path)
    assert {a: x["verdict"] for a, x in red.gradients(tmp_path).items()} == {"D": "PASS", "F": "PASS"}
    assert _run(tmp_path) == (["gate-D", "gate-D-again", "gate-F", "D-1", "F-1", "F-2", "D-2"], "DONE")


def test_a_box_s_receipts_do_not_pass_for_the_other_s(second):
    theirs = {t: _receipt(t) for t in red.ORDER}
    if red.E4B_SHA != red.RUNS["kbl-5090-1"][0]:
        red.use("kbl-5090-1")
        d = red.verdict({**{t: _receipt(t) for t in red.ORDER}, **theirs}, SAID)
        assert set(d["void"]) == set(theirs) and all("not the pinned" in x[0] for x in d["void"].values())


def test_the_command_scores_either_box(tmp_path, passing, monkeypatch, capsys):
    for run in red.RUNS:
        red.use(run)
        folder = tmp_path / run
        folder.mkdir()
        _checks(folder)
        _run(folder)
        (folder / "box.json").write_text(json.dumps({"plan_sha256": hashlib.sha256((KBL / red.PLAN).read_bytes()).hexdigest()}))
        monkeypatch.setattr("sys.argv", ["kbl_reduce.py", "score", str(folder), *(["--run", run] if run != red.LAST else [])])
        red.main()
        said = capsys.readouterr().out.strip().splitlines()[-1]
        assert said.startswith("VERDICT GOAL, READ ON F: MET. BESIDE IT, K") if run != red.LAST else said == f"VERDICT READ ON F: A GAIN OVER D{MEDIANS}YES{STAYS}"
    red.use("kbl-5090-1")


def test_the_second_plan_names_its_pin_and_leaves_nothing_open():
    text = (KBL / "KBL-PREREG-AMENDMENT-2.md").read_text(encoding="utf-8")
    pin, first = red.RUNS[red.LAST][0], red.RUNS["kbl-5090-1"][0]
    assert "OPEN" not in text and pin != first and re.search(rf"experts4bit-qlora `{pin}`, package tree `experts4bit_qlora/` `[0-9a-f]{{40}}`", text)


def test_lane_kml_s_own_module_is_left_alone():
    spec = importlib.util.spec_from_file_location("kml_reduce_alone", ROOT / "bench" / "kml" / "kml_reduce.py")
    alone = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(alone)
    assert alone.GATES[0] == "gate-C" and red.kml.GATES == red.GATES and red.kml is not alone
    assert copy.copy(alone.ORDER)[0] == "D-1" and len(alone.ORDER) == 12
