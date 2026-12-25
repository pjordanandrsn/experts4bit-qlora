"""Lane KML (bench/kml): the memory observer on a real tiny model, and the scoring on receipts whose answer is known."""
import contextlib
import copy
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "bench" / "kml" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hook, red = _module("kml_hook"), _module("kml_reduce")
TIME = {"D": 1.60, "C": 1.62, "M24": 1.52, "M48": 1.42, "W16": 1.48, "W32": 1.36}
HOST = {"uuid": "u", "container_host": "c", "driver_version": "1", "cpu": "p", "pcie.link.gen.current": "5"}
SLOTS = 1130                                               # padded positions of the longest micro-batch
LIVE = {a: 3.0e9 + red.KEPT[a] * SLOTS * {"M": 130e3, "W": 196e3}.get(a[0], 0) for a in TIME}
SIZES = (300, 500, 700, 900)                               # and of a step's four micro-batches


STEP = {"base": {"model": "m"}, "batch_sha256": "b" * 64, "objective": "o"}      # the step that every process of a box ran first


def judged(receipts, firsts=None, box=None, said=None):
    return red.verdict(receipts, {a: {"verdict": "PASS", "why": [], "first_step": STEP} for a in TIME} if said is None else said, firsts, box)


def _long(arm, live=None, slots=SLOTS):
    live = live or LIVE[arm]
    passes = [{"before": 20, "forward": {"peak": 1, "after": 20 + 2 * live}, "loss_backward": {"peak": 1, "after": 30}, "loss": 1.0},
              {"before": 30, "forward": {"peak": 1, "after": 30 + live}, "loss_backward": {"peak": 1, "after": 30}, "loss": 1.0}]
    return {"passes": passes, "slots": slots, "the_timed_steps_held_it": True, "attention_ran": dict(red.ATTENTION[arm]),
            "gradients": {"tensors": 576, "missing": [], "zero": [], "not finite": []}}


def _receipt(tag, **kw):
    arm, draw = tag.rsplit("-", 1)
    s = TIME[arm] * (1 + 0.004 * (int(draw) - 1))
    # every kept layer saves 2 ms of a micro-batch, whatever its length
    marks = [{"positions": list(SIZES), "card_ms": [n * 0.5 - 2.0 * red.KEPT[arm] for n in SIZES] + [9.0], "host_ms": [0.0] * 5} for _ in range(red.STEPS)]
    r = {"status": "ok", "s_per_step_median_11plus": s, "kernel_calls_per_step": [red.calls_per_step(arm)] * red.STEPS, "n_wrong_batches": 0,
         "lora_path_present": True, "lora_path_loop_steps": [], "init_sha": "a", "matched_init_sha": "b", "start_sha_as_bf16": "c", "eval_loss_step0": 1.7, "eval_loss_final": 1.2, "trainable_params": 5,
         "peak_vram_gb": 23.3 + (LIVE[arm] - LIVE["C"]) / 1e9, "tokens": {"sha256": red.TOKENS_SHA256}, "arm_file": {"sha256": red.ARM_FILE_SHA256},
         "env": {"host": dict(HOST), "gpu": "g", "torch": red.TORCH, "commits": {"experts4bit-qlora": red.E4B_SHA, "grouped-nf4-gemm": red.GNF4_SHA}},
         "profile": {"device_ms": 4000.0, "profiled_steps": 4, "wall_ms_per_step": 1700.0, "device_ms_method": "kernels_only_at_source"},
         "clock": {"verdict": "PASS", "sm_median": 2850},
         "arm_hook": {"record": {"compact_delta": arm != "D", "layers_kept": dict.fromkeys(("layers", "checkpointed_children"), red.KEPT[arm] if arm[0] == "M" else 0), "whole_layers": red.KEPT[arm] if arm[0] == "W" else 0,
                                 "attention_fused": {"fused": red.LAYERS, "refused": {}}, "checkpoints": dict(red.FORMS[arm]), "kept_at": copy.deepcopy(red.KEPT_AT[arm]),
                                 "edges": [{"i": i, "outside_the_allocator": 800_000_000 + i} for i in range(red.STEPS + 1)], "trainable": {"experts": {}}, "no_gradient_in_the_first_step": [], "micro_batches": marks, "first_step": STEP,
                                 "peak_reserved": 24_000_000_000, "peak_whole_card": 25_000_000_000, "card_bytes": 34_000_000_000, "longest_micro_batch": _long(arm),
                                 # a third of the length: a third of what grows, and 2 MB a kept layer that is there at any length
                                 "third_micro_batch": _long(arm, 3.0e9 + (LIVE[arm] - 3.0e9) / 2 + red.KEPT[arm] * 1e6, SLOTS // 2),
                                 "launches": {"triton": red.TRITON, "torch_asks_for": ["triton~=3.8.0"], "experts4bit-qlora": {"prebound": 9, "triton": 1}}}}}
    r.update(kw)
    return r


def _changed(tag, change):
    r = _receipt(tag)
    change(r["arm_hook"]["record"])
    return r


def _box(**changes):
    box = {t: _receipt(t) for t in red.ORDER}
    for tag, change in changes.items():
        tag = tag.replace("_", "-")
        box[tag] = change(copy.deepcopy(box[tag])) if callable(change) else change
    return box


def _slow(s):
    def change(r):
        r["s_per_step_median_11plus"] = s
        return r
    return change


# --- the scoring ------------------------------------------------------------------------------------------------------------------------------

AT = {"step": 7, "micro_batch": 3, "positions": 1130, "after_the_last_backward": False, "outside_the_allocator": 900_000_000}


def OOM(r, change=None):
    """A good draw as it would be had it ended in its seventh step: the arm's stub, and what the observer leaves beside it."""
    h = r["arm_hook"]["record"]
    out = {"status": "oom", "phase": "train", "env": r["env"], "arm_file": r["arm_file"],
           "where": {**AT, "record": {k: h[k] for k in ("compact_delta", "layers_kept", "whole_layers", "kept_at", "attention_fused", "checkpoints", "first_step", "launches")}}}
    (change or (lambda r: None))(out)
    return out


def _full(r, outside=900_000_000):
    """A draw that ran its steps and then had no room for the longest micro-batch."""
    r["arm_hook"]["record"]["longest_micro_batch"] = {"out_of_memory": "no room", "outside_the_allocator": outside, "slots": SLOTS, "passes": []}
    return r


def _arms(arms, change):
    return {t.replace("-", "_"): change for a in arms for t in red.DRAWS[a]}


def test_a_box_where_both_kinds_pay():
    d = judged(_box())
    assert not d["void"] and d["verdict"] == "RECOMMEND M48. A CHOICE FOR EACH MICRO-BATCH: whole layers, short ones first"
    assert len(d["speed"]["M48"]["over_D"]) == 4 and max(d["speed"]["M48"]["over_D"]) == round(1.42 * 1.004 / 1.60, 4)
    assert d["memory"]["M48"] == {"kb_a_position_a_layer": 130.0, "ok": True, "positions": SLOTS, "held_gb": 7.051, "run_peak_minus_C_gb": 7.051,
                                  "two_lengths": {"positions": [565, 1130], "held_gb": [3.574, 7.051], "kb_a_position_a_layer": 128.2, "mb_a_layer_at_any_length": 2.0}}
    assert (d["memory"]["W32"]["kb_a_position_a_layer"], d["memory"]["W32"]["held_gb"], d["memory"]["W32"]["ok"]) == (196.0, 7.087, True)
    # C's draws are 1.62 and 1.62648, W32's 1.36 and 1.36544: 254.56 to 266.48 ms over 128 layer passes
    assert d["price"]["W32"]["ms_a_layer_pass"] == [2.031, 1.989, 2.082, 2.039] and d["price"]["W32"]["ms_a_step_for_a_gb"][0] == round(260 / 7.08736, 2)
    assert d["speed"]["W16"]["verdict"] == "INCONCLUSIVE" and d["speed"]["M48"]["over_C"] and d["speed"]["C over D"]
    assert d["budgets"]["smaller"]["held_gb_over_C"] == {"M24": 3.526, "W16": 3.544} and d["budgets"]["larger"]["held_gb_over_C"] == {"M48": 7.051, "W32": 7.087}
    assert {b["better"] for b in d["budgets"].values()} == {"whole layers"} and d["arms"]["D-1"]["launches"]["triton"] == "3.7.1"
    assert (d["arms"]["D-1"]["peak_reserved_gb"], d["arms"]["D-1"]["whole_card_estimate_gb"], d["arms"]["D-1"]["clock_mhz"]) == (24.0, 25.0, 2850)
    assert d["arms"]["D-1"]["kernels_ms_a_profiled_step_over_its_wall"] == round(1000 / 1700, 4)
    assert d["arms"]["D-1"]["kernels_ms_a_profiled_step_over_the_steady_step"] == round(1000 / 1600, 4)


@pytest.mark.parametrize("a,b,want", [(1.43, 1.44, "PASS"), (1.43, 1.46, "INCONCLUSIVE"), (1.54, 1.58, "FAIL"), (1.51, 1.58, "INCONCLUSIVE")])
def test_pass_takes_the_worst_ratio_and_fail_the_best(a, b, want):
    d = judged(_box(M48_1=_slow(a), M48_2=_slow(b)))
    assert d["speed"]["M48"]["verdict"] == want
    assert d["verdict"].startswith({"PASS": "RECOMMEND M48.", "INCONCLUSIVE": "OPT-IN: M48", "FAIL": "NO RECOMMENDATION: M48"}[want])


@pytest.mark.parametrize("m48,w32,want", [((1.42, 1.42), (1.36, 1.36), "whole layers, "),
                                          ((1.30, 1.30), (1.36, 1.36), "no general winner (at the smaller budget whole layers; at the larger budget MoE halves), "),
                                          ((1.40, 1.37), (1.39, 1.38), "no general winner (at the smaller budget whole layers; at the larger budget no difference seen), "),
                                          ((1.42, 1.63), (1.36, 1.36), "no general winner (at the smaller budget whole layers; at the larger budget a saving is not above nothing), "),
                                          ((1.58, 1.58), (1.58, 1.59), "not built, for keeping does not pay"), ((1.58, 1.58), (1.36, 1.36), "whole layers, ")])
def test_a_kind_is_better_only_if_it_saves_more_at_both_budgets(m48, w32, want):
    d = judged(_box(**{f"{a}_{i}": _slow(s) for a, ss in (("M48", m48), ("W32", w32)) for i, s in enumerate(ss, 1)}))
    assert d["verdict"].split("MICRO-BATCH: ")[1].startswith(want), d["budgets"]


def _marks(saves):
    """Every draw of the box, with ``saves(positions)`` ms saved by a kept layer in a micro-batch."""
    box = _box()
    for tag, r in box.items():
        for step in r["arm_hook"]["record"]["micro_batches"]:
            step["card_ms"] = [n * 0.5 - saves(n) * red.KEPT[tag.rsplit("-", 1)[0]] for n in SIZES] + [9.0]
    return box


@pytest.mark.parametrize("saves,want,grows", [(lambda n: 2.0, "short ones first", 0.0), (lambda n: n * n * 1e-5, "long ones first", None),
                                              (lambda n: n * 0.004, "in no order", 1.0), (lambda n: 1.2 + n * 0.002, "short ones first", 0.5)])
def test_the_price_of_a_pass_is_read_in_short_and_in_long_micro_batches(saves, want, grows):
    d = judged(_marks(saves))
    p = d["price"]["M24"]["by_length"]
    assert p["positions"] == {"short": 400, "long": 800} and p["short"] == [pytest.approx((saves(300) + saves(500)) / 2, abs=1e-3)] * 4
    assert p["long"] == [pytest.approx((saves(700) + saves(900)) / 2, abs=1e-3)] * 4 and d["verdict"].endswith(want), p
    assert grows is None or p["share_that_grows"] == [pytest.approx(grows, abs=2e-3)] * 4


def test_the_steps_before_the_eleventh_and_the_profiled_ones_do_not_price_a_pass():
    box = _box()
    for i in (*range(10), *range(57, 60)):
        box["W32-1"]["arm_hook"]["record"]["micro_batches"][i]["card_ms"] = [1e6] * 5
    assert judged(box)["price"] == judged(_box())["price"]
    # each step saves a little more than the one before it: the median says which steps were read, 11 to 57
    for tag, r in box.items():
        for i, step in enumerate(r["arm_hook"]["record"]["micro_batches"]):
            step["card_ms"] = [n * 0.5 - (2.0 + 0.1 * i) * red.KEPT[tag.rsplit("-", 1)[0]] for n in SIZES] + [9.0]
    assert judged(box)["price"]["W32"]["by_length"]["short"] == [pytest.approx(2.0 + 0.1 * (10 + 56) / 2)] * 4


def test_an_arm_that_does_not_fit_is_a_reading_and_the_others_go_on():
    d = judged(_box(M48_1=OOM, M48_2=OOM))
    assert d["verdict"].startswith("NO RECOMMENDATION ON 32 GB: M48 did not fit, out of memory in the 60 steps, in step 7, micro-batch 3 of 1130 positions. ")
    assert d["verdict"].endswith("kind not decided (at the smaller budget whole layers; at the larger budget not read: M48 DID NOT FIT), short ones first")
    assert d["speed"]["M24"]["verdict"] == "INCONCLUSIVE" and d["budgets"]["smaller"]["better"] == "whole layers"      # information; M48 alone decides the setting
    d = judged(_box(M48_2=OOM))                           # one draw that did not fit is enough
    assert d["speed"]["M48"]["verdict"] == "DID NOT FIT" and d["verdict"].startswith("NO RECOMMENDATION ON 32 GB")
    d = judged(_box(**_arms(red.BUDGETS["larger"], OOM)))                    # both kinds are then judged by their smaller count
    assert "kind not decided" in d["verdict"] and d["verdict"].endswith("short ones first")
    d = judged(_box(**_arms(red.BUDGETS["larger"], OOM), **_arms(red.BUDGETS["smaller"], _slow(1.58))))
    assert d["verdict"].endswith("not built, for keeping does not pay")
    d = judged(_box(**_arms(red.KEEPING, OOM)))           # nothing was timed, so nothing says that keeping does not pay
    assert "kind not decided" in d["verdict"] and d["verdict"].endswith("order not decided (no arm of one kind fits)") and set(d["did_not_fit"]) == {t for a in red.KEEPING for t in red.DRAWS[a]}


@pytest.mark.parametrize("arm", list(TIME))
@pytest.mark.parametrize("says", ["DIFFER", "VOID", "NOT RUN", "DID NOT FIT"])
def test_an_arm_without_a_passed_gradient_check_is_not_read_for_speed(arm, says):
    said = {a: {"verdict": says if a == arm else "PASS", "why": ["24 of 576 gradients missing"] if a == arm else [], "first_step": STEP} for a in TIME}
    d = judged(_box(), said=said)
    assert sorted(d["void"]) == sorted(red.DRAWS[arm]) and all(f"gradients {says}: 24 of 576" in x for t in red.DRAWS[arm] for x in d["void"][t]) and d["gradients"] == said
    if arm == "M48":
        assert d["verdict"].startswith("NO RECOMMENDATION: M48's gradients are not" if says == "DIFFER" else "NOT DECIDED")
    if arm == "D":
        assert all(d["speed"][a]["over_D"] is None for a in red.KEEPING) and d["verdict"].startswith("NOT DECIDED")


def test_wrong_gradients_or_a_missing_draw_are_no_word_on_speed_or_order():
    said = {a: {"verdict": "DIFFER" if a in red.KEEPING else "PASS", "why": [], "first_step": STEP} for a in TIME}
    end = judged(_box(), said=said)["verdict"].split("MICRO-BATCH: ")[1]
    assert end.startswith("kind not decided (") and end.endswith("order not decided (no reading by length of M24, M48, W16, W32)")
    end = judged(_box(W16_2=None))["verdict"]             # M48's own answer stands
    assert end.startswith("RECOMMEND M48. ") and end.endswith("at the larger budget whole layers), order not decided (no reading by length of W16)")


@pytest.mark.parametrize("gone", [red.KEEPING, ("M48", "M24"), ("M48", "W32"), ("W32",)])
def test_only_times_that_were_read_say_that_keeping_does_not_pay(gone):
    slow = _arms(red.KEEPING, _slow(1.58))
    assert judged(_box(**slow))["verdict"].endswith("not built, for keeping does not pay")
    end = judged(_box(**{**slow, **{f"{a}_1": None for a in gone}}))["verdict"]
    assert "does not pay" not in end.split("MICRO-BATCH: ")[1] and "kind not decided" in end


def test_three_of_four_values_are_not_better():
    """W32's four: 260.0, 266.5, 205.0 and 211.5 ms over 7.087 GB; M48's: 200.0 and 206.5, twice, over 7.051 GB."""
    d = judged(_box(M48_2=_slow(1.42), W32_1=_slow(1.36), W32_2=_slow(1.415)))["budgets"]["larger"]
    whole, halves = d["ms_a_step_for_a_gb"]["whole layers"], d["ms_a_step_for_a_gb"]["MoE halves"]
    assert sum(x > max(halves) for x in whole) == 3 and min(whole) > min(halves) and (d["better"], d["why"]) == (None, "no difference seen")
    assert judged(_box(M48_2=_slow(1.42), W32_1=_slow(1.36), W32_2=_slow(1.41)))["budgets"]["larger"]["better"] == "whole layers"


@pytest.mark.parametrize("arm,kb,ok", [("M48", 103.0, False), ("M48", 105.0, True), ("M48", 155.0, True), ("M48", 157.0, False),
                                       ("W32", 156.0, False), ("W32", 158.0, True), ("W32", 234.0, True), ("W32", 236.0, False)])
def test_each_kind_has_its_own_bar_for_memory(arm, kb, ok):
    def holds(r):
        r["arm_hook"]["record"]["longest_micro_batch"] = _long(arm, 3.0e9 + red.KEPT[arm] * SLOTS * kb * 1e3)
        return r
    d = judged(_box(**{f"{arm}_{i}": holds for i in (1, 2)}))
    assert d["memory"][arm]["kb_a_position_a_layer"] == kb and d["memory"][arm]["ok"] is ok and (f"OUTSIDE ITS BAR: {arm}" in d["verdict"]) is not ok


def test_no_room_for_the_shorter_untimed_micro_batch_takes_only_the_slope():
    def full(r):
        r["arm_hook"]["record"]["third_micro_batch"] = {"out_of_memory": "no room", "slots": SLOTS // 2, "passes": []}
        return r
    d = judged(_box(M48_1=full, M48_2=full))
    assert not d["void"] and not d["did_not_fit"] and d["memory"]["M48"]["two_lengths"] is None and d["memory"]["M48"]["ok"]


def test_the_longest_micro_batch_afterwards_counts_as_not_fitting_too():
    d = judged(_box(M48_2=_full))
    assert not d["void"] and d["did_not_fit"] == {"M48-2": "ran the timed steps, but not the longest micro-batch that the text can form"}
    assert d["speed"]["M48"]["verdict"] == "DID NOT FIT" and d["speed"]["M48"]["over_D"] and next(c for c in d["curve"] if c["arm"] == "M48")["does_not_fit"]


@pytest.mark.parametrize("says,change", [
    ("experts4bit-qlora 0000", lambda r: r["env"]["commits"].__setitem__("experts4bit-qlora", "0" * 40)), ("grouped-nf4-gemm None", lambda r: r["env"]["commits"].pop("grouped-nf4-gemm")),
    ("torch 2.13.0", lambda r: r["env"].__setitem__("torch", "2.13.0")), ("the arm file f", lambda r: r["arm_file"].__setitem__("sha256", "f")),
    ("host and the card", lambda r: r["env"]["host"].__setitem__("uuid", "v")), ("host and the card", lambda r: r["env"].__setitem__("gpu", "h")),
    ("layers with their MoE half kept", lambda r: r.pop("where")), ("layers with their MoE half kept", lambda r: r["where"].pop("record")),
    ("compact form False", lambda r: r["where"]["record"].__setitem__("compact_delta", False)), ("the kept layers are", lambda r: r["where"]["record"]["kept_at"]["MoE half"].pop()),
    ("Triton 3.8.0", lambda r: r["where"]["record"]["launches"].__setitem__("triton", "3.8.0")), ("first step is not the one", lambda r: r["where"]["record"].__setitem__("first_step", {**STEP, "batch_sha256": "c" * 64})),
    ("outside the allocator: None", lambda r: r["where"].pop("outside_the_allocator")), ("outside the allocator: 1800000061", lambda r: r["where"].__setitem__("outside_the_allocator", 1_800_000_061)),
    ("still loading", lambda r: r.__setitem__("phase", "load"))])
def test_out_of_memory_is_a_word_about_an_arm_only_from_a_draw_that_shows_what_it_was(tmp_path, says, change):
    d = judged(_box(M48_1=lambda r: OOM(r, change)))
    assert not d["did_not_fit"] and list(d["void"]) == ["M48-1"] and says in d["void"]["M48-1"][-1] and "no reading of its arm" in d["void"]["M48-1"][-1], d["void"]
    assert d["speed"]["M48"]["verdict"] == "NOT READ" and d["verdict"].startswith("NOT DECIDED") and "kind not decided" in d["verdict"]
    ran, end = _drive(tmp_path, lambda t, n: "PASS", changed={"M48-1": lambda r: OOM(r, change)})
    assert (ran, end) == (list(red.ORDER), "DONE")         # a void draw doesn't spare the arm its second one


def test_the_most_that_may_lie_outside_the_allocator_and_who_says_so():
    assert judged(_box(M48_1=lambda r: OOM(r, lambda x: x["where"].__setitem__("outside_the_allocator", 1_800_000_060))))["did_not_fit"]      # the others had 800,000,060
    for more, fits in ((900_000_000, False), (1_900_000_000, None)):      # afterwards too; None: it is no reading
        d = judged(_box(M48_2=lambda r, m=more: _full(r, m)))
        assert (list(d["did_not_fit"]), "M48-2" in d["void"]) == ((["M48-2"], False) if fits is False else ([], True))
    alone = judged({"M48-1": OOM(_receipt("M48-1"))})      # no draw finished: nothing says what this card holds
    assert not alone["did_not_fit"] and "no other draw finished" in alone["void"]["M48-1"][-1]


def test_a_smaller_count_does_not_decide_when_the_larger_one_ran():
    d = judged(_box(M48_1=_slow(1.58), M48_2=_slow(1.58), M24_1=_slow(1.40), M24_2=_slow(1.40)))
    assert d["speed"]["M24"]["verdict"] == "PASS" and d["verdict"].startswith("NO RECOMMENDATION: M48")


@pytest.mark.parametrize("tag", red.ORDER)
def test_a_draw_that_did_not_do_what_its_name_says_is_void(tag):
    arm = tag.rsplit("-", 1)[0]
    d = judged(_box(**{tag.replace("-", "_"): _receipt(tag, kernel_calls_per_step=[red.calls_per_step(arm) + 2] * red.STEPS)}))
    assert list(d["void"]) == [tag] and tag not in d["arms"]
    if arm in ("M48", "D"):
        assert d["speed"]["M48"]["over_D"] is None and d["verdict"].startswith("NOT DECIDED")
    if arm in ("C", "W32"):
        assert d["price"]["W32"] == {"ms_a_layer_pass": None, "by_length": None, "ms_a_step_for_a_gb": None} and "at the larger budget not read" in d["verdict"]

    def lost(what):
        return lambda h: h["longest_micro_batch"]["gradients"].__setitem__(what, ["layers.47.self_attn.q_proj.lora_A"])
    wrong = {"compact form": lambda h: h.__setitem__("compact_delta", tag[0] == "D"), "MoE half kept": lambda h: h["layers_kept"].__setitem__("layers", 7),
             "third_micro_batch: attention ran": lambda h: h["third_micro_batch"].__setitem__("attention_ran", {"1": 48}),
             "third_micro_batch: trainable": lambda h: h["third_micro_batch"]["gradients"].__setitem__("missing", ["x"]), "third_micro_batch: attention ran None": lambda h: h.pop("third_micro_batch"),
             "kept layers are {'MoE half': [0]": lambda h: h["kept_at"].__setitem__("MoE half", [0]), "kept layers are None": lambda h: h.pop("kept_at"),
             "kept whole": lambda h: h.__setitem__("whole_layers", 7), "fused products": lambda h: h["attention_fused"].__setitem__("fused", 47),
             "attention checkpointed": lambda h: h["layers_kept"].__setitem__("checkpointed_children", 7), "Triton 3.8.0": lambda h: h["launches"].__setitem__("triton", "3.8.0"),
             "every micro-batch": lambda h: h["micro_batches"][5]["card_ms"].pop(), "attention ran": lambda h: h["longest_micro_batch"].__setitem__("attention_ran", {"1": 48}), "not read": lambda h: h["longest_micro_batch"].pop("gradients"),
             "'missing': [1": lost("missing"), "'zero': [1": lost("zero"), "'not finite': [1": lost("not finite"), "was timed": lambda h: h["micro_batches"].pop(),
             "trainable side": lambda h: h.pop("trainable"),
             "in the first step: [1": lambda h: h.__setitem__("no_gradient_in_the_first_step", ["layers.47.self_attn.q_proj.lora_B"]),
             "in the first step: None": lambda h: h.pop("no_gradient_in_the_first_step")}
    for says, change in wrong.items():
        void = judged(_box(**{tag.replace("-", "_"): _changed(tag, change)}))["void"]
        assert list(void) == [tag] and any(says in x for x in void[tag]), (says, void)
    for steps, says in (([3, 4], "went one by one in steps [3, 4]"), (None, "no count of the way")):
        void = judged(_box(**{tag.replace("-", "_"): _receipt(tag, lora_path_loop_steps=steps)}))["void"]
        assert list(void) == [tag] and says in void[tag][0]
    assert list(judged(_box(**{tag.replace("-", "_"): _receipt(tag, lora_path_present=False)}))["void"]) == [tag]
    for broken in (_receipt(tag, n_wrong_batches=1), _receipt(tag, n_wrong_batches=None), _receipt(tag, kernel_calls_per_step=None), None):
        assert list(judged(_box(**{tag.replace("-", "_"): broken}))["void"]) == [tag]
    for clock in (None, {"verdict": "UNREAD", "why": "w"}, {"verdict": "REFUSE", "why": "w"}):
        assert tag in judged(_box(**{tag.replace("-", "_"): _receipt(tag, clock=clock)}))["void"]


@pytest.mark.parametrize("change", [lambda r: r["env"]["commits"].__setitem__("experts4bit-qlora", "0" * 40), lambda r: r["env"]["commits"].pop("grouped-nf4-gemm"),
                                    lambda r: r["env"].__setitem__("torch", "2.13.0"), lambda r: r["arm_file"].__setitem__("sha256", "f"), lambda r: r["tokens"].__setitem__("sha256", "t")])
def test_a_draw_off_its_pins_is_void(change):
    r = _receipt("W16-1")
    change(r)
    void = judged(_box(W16_1=r))["void"]
    assert list(void) == ["W16-1"] and "not the pinned" in void["W16-1"][0]


def test_the_plan_s_table_of_arms():
    assert [red.calls_per_step(a) for a in ("D", "C", "M24", "M48", "W16", "W32")] == [768, 768, 576, 384, 640, 512]
    assert red.SWITCHES["M24"] == {"NF4_QLORA_COMPACT_DELTA": "1", "E4B_MOE_KEEP_LAYERS": "24"} and red.SWITCHES["W32"] == {"NF4_QLORA_COMPACT_DELTA": "1", "KML_WHOLE_LAYERS": "32"}
    assert red.FORMS["M24"] == {"layer reentrant": 24, "attention non-reentrant": 24} and red.FORMS["W16"] == {"layer reentrant": 32, "nothing": 16}
    assert red.KEPT_AT["M24"] == {"MoE half": list(range(24, 48)), "whole": []} and red.KEPT_AT["W16"] == {"MoE half": [], "whole": list(range(32, 48))} and red.KEPT_AT["D"] == {"MoE half": [], "whole": []}
    assert red.ATTENTION["M48"] == {"2": 48} and red.ATTENTION["W32"] == {"1": 32, "2": 16} and red.ORDER[:6] == tuple(t[:-1] + "1" for t in reversed(red.ORDER[6:]))
    assert sorted(red.ORDER) == sorted(t for d in red.DRAWS.values() for t in d)


def test_the_goal_and_the_host_are_reported_and_decide_nothing():
    d = judged({**_box(), "D-1": _receipt("D-1", host_load=3.5)}, box={"cpu": "p", "physical_cores": 8, "card": "g", "note": "x"})
    assert d["arms"]["D-1"]["over_the_goal"] == {"s_per_step": round(1.60 - 1.975, 4), "peak_allocated_gb": -0.7} and d["arms"]["D-1"]["host_load_median"] == 3.5
    assert d["host"] == {"card": "g", "driver": None, "cpu": "p", "physical_cores": 8, "memory_gib": None, "single_thread_mops": None}
    assert {c["arm"]: c["meets_the_goal"] for c in d["curve"]} == {"D": True, "C": True, "M24": False, "M48": False, "W16": False, "W32": False}
    assert [c["layers_kept"] for c in d["curve"]] == [0, 0, 24, 48, 16, 32] and d["curve"][3]["peak_allocated_gb"] == pytest.approx(30.351, abs=1e-3)


def test_memory_outside_its_bar_is_said_in_the_verdict():
    def more(r):
        r["arm_hook"]["record"]["longest_micro_batch"]["passes"][1]["forward"]["after"] += 32 * SLOTS * 60e3
        return r
    d = judged(_box(W32_1=more, W32_2=more))
    assert d["memory"]["W32"]["ok"] is False and d["verdict"].endswith("MEMORY OUTSIDE ITS BAR: W32")


def test_draws_that_read_other_micro_batches_void_the_box():
    def swapped(h):
        h["micro_batches"][30]["positions"] = list(reversed(SIZES))
    d = judged(_box(W16_1=_changed("W16-1", swapped)))
    assert d["verdict"] == "VOID" and "more than one order of micro-batches" in d["void"]["the box"]


@pytest.mark.parametrize("key,other", [("eval_loss_step0", 1.70001), ("init_sha", "z"), ("host", {"uuid": "v"}), ("host", {"container_host": "d"}), ("host", {"cpu": "q"}), ("host", {"driver_version": "2"}), ("gpu", "h")])
def test_arms_with_another_start_or_host_void_the_box(key, other):
    r = _receipt("W16-1")
    if key in ("host", "gpu"):
        r["env"][key] = {**r["env"]["host"], **other} if key == "host" else other
    else:
        r[key] = other
    assert judged(_box(W16_1=r))["verdict"] == "VOID"


def test_a_start_that_no_arm_recorded_voids_the_box():
    assert judged({t: _receipt(t, matched_init_sha=None) for t in red.ORDER})["verdict"] == "VOID"


def test_kernel_time_is_given_only_when_the_profile_counted_kernels_alone():
    p = {"device_ms": 4000.0, "profiled_steps": 4, "wall_ms_per_step": 1700.0, "device_ms_method": "all_cuda"}
    assert judged(_box(D_1=_receipt("D-1", profile=p)))["arms"]["D-1"]["kernels_ms_a_profiled_step_over_its_wall"] is None


# --- repeats: for a failed clock only, once a draw, at the end ----------------------------------------------------------------------------------

def _reading(gate, change=None):
    """grad_gate's own reading of three small tensors, as an arm's process would save it."""
    grads = {n: torch.arange(1.0, 7.0) for n in ("a.lora_A", "a.lora_B", "b.lora_A")}
    if change:
        change(grads)
    return {"schema": red.grad_gate.SCHEMA, "reading": gate, "arm": red.arm_of(gate), "mode": "train", "loss": 1.5, **STEP, "seed": 0, "adapters_sha256": "a" * 64,
            "expected_from": "installed adapters", "left_out": [], "frozen": [],
            "commits": {"experts4bit-qlora": red.E4B_SHA, "grouped-nf4-gemm": red.GNF4_SHA}, "grads": grads}


def _checked(folder, changes=None, docs=None, only=red.GATES):
    """What the seven checks leave in ``folder``: every one good, but for ``changes`` {gate: change of its gradients} and ``docs`` {gate: change of its record}."""
    got = {g: _reading(g, (changes or {}).get(g)) for g in red.GATES}
    (folder / "box.json").write_text(json.dumps({"plan_sha256": hashlib.sha256((ROOT / "bench" / "kml" / "KML-PREREG.md").read_bytes()).hexdigest()}))
    for g in only:
        arm = red.arm_of(g)
        doc = {**{k: v for k, v in _receipt(f"{arm}-1")["arm_hook"]["record"].items() if k in ("compact_delta", "layers_kept", "whole_layers", "attention_fused", "checkpoints", "kept_at")},
               "commits": {"experts4bit-qlora": red.E4B_SHA, "grouped-nf4-gemm": red.GNF4_SHA}, "attention_ran": red.ATTENTION[arm], "adapters": {"installed": 3, "trained": 3, "in_one_only": []}, "for_inference": 0, "first_step": STEP, "positions": [300, 1130]}
        ((docs or {}).get(g) or (lambda d: None))(doc)
        (folder / f"{g}.json").write_text(json.dumps(doc))
        if g != "gate-C" and not doc.get("out_of_memory"):
            c, again = got["gate-C"], got["gate-C-again"]
            red.grad_gate.write(red.grad_gate.repeat(c, again) if arm == "C" else red.grad_gate.compare(c, got[g], red.TOLERANCE.get(arm), control=again), folder / f"grad_gate-{arm}.json")
    (folder / "gates-started.txt").write_text("\n".join(only))


NO_ROOM = {"out_of_memory": "no room", "outside_the_allocator": 900_000_000, "attention_ran": None}


def _off(by):
    return lambda grads: grads.__setitem__("a.lora_A", grads["a.lora_A"] * (1 + by))


def test_the_checks_come_first_and_the_reference_twice(tmp_path):
    for i, g in enumerate(red.GATES):
        assert red.hand_out(tmp_path) == g and (tmp_path / "gates-started.txt").read_text().split() == list(red.GATES[:i + 1])
        _checked(tmp_path, only=red.GATES[:i + 1])
    assert {a: x["verdict"] for a, x in red.gradients(tmp_path).items()} == dict.fromkeys(TIME, "PASS")
    assert red.hand_out(tmp_path) == "D-1" and (tmp_path / "draws-started.txt").read_text() == "D-1\n"


@pytest.mark.parametrize("gate,change,doc,says,why", [
    ("gate-M48", lambda g: g.__setitem__("b.lora_A", None), None, "DIFFER", "1 of 3 gradients missing"),                         # the fault of 0.49.0 to 0.60.0
    ("gate-W32", _off(1e-7), None, "DIFFER", "different"), ("gate-M24", lambda g: g["a.lora_B"].zero_(), None, "DIFFER", "all zero"),
    ("gate-D", _off(0.005), None, "PASS", None), ("gate-D", _off(0.02), None, "DIFFER", "different"), ("gate-D", lambda g: g.pop("b.lora_A"), None, "DIFFER", "missing"),
    ("gate-C-again", _off(1e-7), None, "DIFFER", "different"), ("gate-C", lambda g: g["a.lora_B"].zero_(), None, "VOID", "all zero"),
    ("gate-M48", None, lambda d: d.__setitem__("checkpoints", {"attention unknown": 48}), "VOID", "checkpoints"),
    ("gate-M48", None, lambda d: d.__setitem__("attention_ran", {"1": 48}), "VOID", "attention ran"), ("gate-C", None, lambda d: d.__setitem__("compact_delta", False), "VOID", "compact form"),
    ("gate-W16", None, lambda d: d.__setitem__("first_step", {**STEP, "batch_sha256": "c" * 64}), "VOID", "of another step"), ("gate-C", None, lambda d: d.pop("first_step"), "VOID", "of another step"),
    ("gate-M24", None, lambda d: d.__setitem__("refused", "1 parameter(s) train but are not expected"), "VOID", "refused: 1 parameter"),
    ("gate-W16", None, lambda d: d["adapters"].__setitem__("in_one_only", ["x"]), "VOID", "not the ones that are installed"),
    ("gate-M48", None, lambda d: d.__setitem__("for_inference", 1), "VOID", "not in training mode"), ("gate-C", None, lambda d: d.pop("for_inference"), "VOID", "not in training mode"),
    ("gate-C", None, lambda d: d.__setitem__("attention_ran", {"1": 48}), "VOID", "attention ran"), ("gate-C", None, lambda d: d["adapters"].__setitem__("in_one_only", ["x"]), "VOID", "not the ones"),
    ("gate-C", None, lambda d: d["adapters"].update(installed=2, trained=2), "VOID", "3 gradients were compared, 2 adapters"),
    ("gate-M24", None, lambda d: d["adapters"].update(installed=4, trained=4), "VOID", "3 gradients were compared, 4 adapters"),
    ("gate-M24", None, lambda d: d["commits"].__setitem__("experts4bit-qlora", "0" * 40), "VOID", "the installed packages are"), ("gate-C", None, lambda d: d.pop("commits"), "VOID", "the installed packages are"),
    ("gate-M24", None, lambda d: d["kept_at"].__setitem__("MoE half", list(range(24))), "VOID", "the kept layers are [0"[:20]),
    ("gate-D", None, lambda d: d.update(NO_ROOM), "DID NOT FIT", "in micro-batch 2, of 1130 positions"), ("gate-W32", None, lambda d: d.update(NO_ROOM), "DID NOT FIT", "in micro-batch 2, of 1130 positions"),
    ("gate-W32", None, lambda d: d.update(NO_ROOM, positions=[]), "DID NOT FIT", "before its first micro-batch"),
    ("gate-W32", None, lambda d: d.update(NO_ROOM, outside_the_allocator=None), "VOID", "nobody read what else"), ("gate-W32", None, lambda d: d.update(NO_ROOM, whole_layers=0), "VOID", "layers kept whole: 0"),
    ("gate-W32", None, lambda d: d.update(NO_ROOM, commits=None), "VOID", "the installed packages are None"), ("gate-W32", None, lambda d: d.update(NO_ROOM, for_inference=3), "VOID", "not in training mode")])
def test_what_a_gradient_check_says(tmp_path, gate, change, doc, says, why):
    _checked(tmp_path, {gate: change}, {gate: doc})
    said = red.gradients(tmp_path)[red.arm_of(gate)]
    assert said["verdict"] == says and (why is None and not said["why"] or any(why in x for x in said["why"])), said
    if red.arm_of(gate) in ("C", "D") and says != "PASS":
        assert red.hand_out(tmp_path) == "STOP" and not (tmp_path / "draws-started.txt").exists()                  # no bar could be read
        return
    ran, end = _drive(tmp_path, lambda t, n: "PASS")       # an arm with wrong gradients is not timed; one that had no room for the check is, to see whether it fits
    left_out = red.DRAWS[red.arm_of(gate)] if says in ("DIFFER", "VOID") else ()
    assert end == "DONE" and ran == [t for t in red.ORDER if t not in left_out]


def test_a_record_that_somebody_edited_or_made_elsewhere_is_no_pass(tmp_path):
    gone = {"gate-M48": lambda g: g.__setitem__("b.lora_A", None)}
    for grads, change in ((gone, lambda x: x.update(verdict="PASS")), (gone, lambda x: x.update(verdict="PASS", missing=0)), ({}, lambda x: x["commits"]["arm"].__setitem__("grouped-nf4-gemm", "0" * 40)),
                          ({}, lambda x: x.update(arm="M24")), ({}, lambda x: x.update(tolerance={"relative": 0.5, "reason": "r", "registered": "p"})),
                          ({}, lambda x: x.update(control=False)), ({}, lambda x: x.update(control=None)), ({}, lambda x: x["control"].update(verdict="DIFFER")),
                          ({}, lambda x: x.update(kind="repeat")), ({}, lambda x: x.update(reference="D"))):
        _checked(tmp_path, grads)
        f = tmp_path / "grad_gate-M48.json"
        doc = json.loads(f.read_text())
        change(doc)
        f.write_text(json.dumps(doc))
        assert red.gradients(tmp_path)["M48"]["verdict"] != "PASS"
    f.unlink()
    assert red.gradients(tmp_path)["M48"]["verdict"] == "VOID"
    (tmp_path / "gate-M48.json").unlink()
    assert red.gradients(tmp_path)["M48"]["verdict"] == "NOT RUN"


def test_the_repeat_of_the_reference_and_the_check_of_an_arm_cannot_stand_for_each_other(tmp_path):
    _checked(tmp_path)
    repeat, arm = ((tmp_path / f"grad_gate-{a}.json").read_text() for a in ("C", "M48"))
    assert json.loads(repeat)["kind"] == "repeat" and json.loads(repeat)["tolerance"] is None
    (tmp_path / "grad_gate-M48.json").write_text(repeat)
    (tmp_path / "grad_gate-C.json").write_text(arm)
    said = red.gradients(tmp_path)
    assert {a: x["verdict"] for a, x in said.items()} == {a: "VOID" if a in ("C", "M48") else "PASS" for a in TIME}
    assert "a record of C against C, kind repeat" in said["M48"]["why"] and "a record of M48 against C, kind arms" in said["C"]["why"]


def test_the_tolerance_of_d_is_bound_to_the_plan_that_the_box_holds(tmp_path):
    _checked(tmp_path)
    (tmp_path / "box.json").write_text(json.dumps({"plan_sha256": "0" * 64}))
    said = red.gradients(tmp_path)
    assert said["D"]["verdict"] == "VOID" and "not the plan's" in said["D"]["why"][0] and said["M48"]["verdict"] == "PASS"


def test_a_draw_that_began_with_another_step_than_the_checked_one_is_void():
    for change in (lambda h: h.pop("first_step"), lambda h: h.__setitem__("first_step", {**STEP, "objective": "another"})):
        void = judged(_box(M48_1=_changed("M48-1", change)))["void"]
        assert list(void) == ["M48-1"] and void["M48-1"] == ["its first step is not the one whose gradients were checked"]


def _drive(folder, clock_of, full=(), changed=None):
    """The box script's loop; ``clock_of(tag, try)`` is the clock check's verdict, None for a draw that left no files; the draws in ``full`` ran their
    steps and then had no room for the longest micro-batch; ``changed``: {tag: what else happened to its receipt}."""
    ran = []
    if not (folder / "gates-started.txt").exists():
        _checked(folder)
    while (tag := red.hand_out(folder)) not in ("DONE", "STOP"):
        ran.append(tag)
        assert len(ran) < 30
        v = clock_of(tag, ran.count(tag))
        if v:
            r = _receipt(tag)
            r.pop("clock")
            if tag in full:
                _full(r)
            r["s_per_step_median_11plus"] += 0.0 if v == "PASS" else 1.0            # a slow card's draw; it must never be scored
            r = (changed or {}).get(tag, lambda r: r)(r)
            (folder / f"where-{tag}.json").write_text(json.dumps(r.pop("where", None)))
            (folder / f"{tag}.json").write_text(json.dumps(r))
            if r["status"] != "ok":
                continue
            (folder / f"clock-{tag}.json").write_text(json.dumps({"verdict": v, "sm_median": 2850 if v == "PASS" else 2400}))
    return ran, tag


def test_a_good_card_runs_the_order_once(tmp_path):
    assert _drive(tmp_path, lambda t, n: "PASS") == (list(red.ORDER), "DONE")
    assert judged(red._receipts(tmp_path), red._receipts(tmp_path, ".first"))["repeated"] == {}


def test_a_failed_clock_is_repeated_once_at_the_end_and_its_first_try_is_kept_and_not_scored(tmp_path):
    ran, end = _drive(tmp_path, lambda t, n: "REFUSE" if t in ("M48-1", "C-2") and n == 1 else "PASS")
    assert (ran, end) == ([*red.ORDER, "M48-1", "C-2"], "DONE")
    d = judged(red._receipts(tmp_path), red._receipts(tmp_path, ".first"))
    assert d["verdict"].startswith("RECOMMEND M48") and not d["void"] and d["arms"]["M48-1"]["s_per_step"] == 1.42
    assert d["repeated"]["M48-1"] == {"first_clock": "REFUSE", "first_clock_mhz": 2400, "first_s_per_step": pytest.approx(2.42)} and list(d["repeated"]) == ["M48-1", "C-2"]


def test_a_draw_that_fails_twice_is_void_and_not_run_a_third_time(tmp_path):
    ran, _ = _drive(tmp_path, lambda t, n: "UNREAD" if t == "M48-2" else "PASS")
    assert ran == [*red.ORDER, "M48-2"]
    d = judged(red._receipts(tmp_path), red._receipts(tmp_path, ".first"))
    assert list(d["void"]) == ["M48-2"] and d["verdict"].startswith("NOT DECIDED")


def test_no_more_than_four_repeats(tmp_path):
    ran, end = _drive(tmp_path, lambda t, n: "PASS" if t == "D-1" or n == 2 else "REFUSE")
    assert (ran, end) == ([*red.ORDER, *red.ORDER[1:5]], "DONE")


def test_no_more_than_four_repeats_when_an_arm_is_left_out(tmp_path):
    _checked(tmp_path, {"gate-W32": lambda g: g.__setitem__("b.lora_A", None)})
    ran, end = _drive(tmp_path, lambda t, n: "PASS" if t == "D-1" or n == 2 else "REFUSE")
    order = [t for t in red.ORDER if t not in red.DRAWS["W32"]]
    assert len(order) == 10 and (ran, end) == ([*order, *order[1:5]], "DONE")


@pytest.mark.parametrize("clock", ["PASS", "REFUSE"])
def test_an_arm_without_room_for_the_longest_micro_batch_is_not_run_again(tmp_path, clock):
    """It finished its steps, so its time is printed; neither its second draw nor a repeat for its clock is paid for."""
    ran, end = _drive(tmp_path, lambda t, n: clock if t == "M48-1" else "PASS", full=("M48-1",))
    assert (ran, end) == ([t for t in red.ORDER if t != "M48-2"], "DONE")
    d = judged(red._receipts(tmp_path))
    assert d["speed"]["M48"]["verdict"] == "DID NOT FIT" and d["verdict"].startswith("NO RECOMMENDATION ON 32 GB: M48 did not fit")
    assert next(c for c in d["curve"] if c["arm"] == "M48")["s_per_step"] == (1.42 if clock == "PASS" else None)


def test_an_arm_that_ran_out_of_memory_gets_no_second_draw(tmp_path):
    ran, end = _drive(tmp_path, lambda t, n: "PASS", changed={"W32-1": OOM})
    assert (ran, end) == ([t for t in red.ORDER if t != "W32-2"], "DONE") and list(judged(red._receipts(tmp_path))["did_not_fit"]) == ["W32-1"]


@pytest.mark.parametrize("tag,runs", [("D-1", ["D-1"]), ("M48-1", list(red.ORDER))])
def test_a_first_step_that_nobody_checked_counts_at_once_and_not_only_in_the_score(tmp_path, tag, runs):
    def other(r):
        r["arm_hook"]["record"]["first_step"] = {**STEP, "batch_sha256": "c" * 64}
        return r
    assert _drive(tmp_path, lambda t, n: "REFUSE" if t == "M48-1" else "PASS", changed={tag: other}) == (runs, "STOP" if tag == "D-1" else "DONE")      # and no repeat for its clock


def test_two_failures_at_the_start_end_the_run(tmp_path):
    assert _drive(tmp_path, lambda t, n: "REFUSE") == (["D-1", "C-1"], "STOP")


def test_a_draw_that_left_nothing_is_not_repeated(tmp_path):
    assert _drive(tmp_path, lambda t, n: None if t == "M48-1" else "PASS") == (list(red.ORDER), "DONE")


@pytest.mark.parametrize("started,tries,want", [
    (["D-1"], {"D-1": {"broken": True}}, "STOP"),                                 # every bar needs the first arm
    (["D-1"], {"D-1": {"clock": "REFUSE", "broken": False}}, "C-1"),
    (list(red.ORDER[:6]), {t: {"clock": "PASS", "oom": t == "W32-1"} for t in red.ORDER[:6]}, "M48-2"),       # no second draw of what ran out of memory
    (list(red.ORDER), {t: {"clock": "UNREAD" if t in ("M48-1", "C-2") else "PASS", "broken": t == "M48-1"} for t in red.ORDER}, "C-2"),      # broken: no repeat
    ([*red.ORDER, "C-2"], {t: {"clock": "UNREAD" if t == "C-2" else "PASS"} for t in red.ORDER}, None)])
def test_the_next_draw(started, tries, want):
    assert red.next_draw(started, tries) == want


def test_a_repeat_of_a_draw_whose_clock_was_good_is_void():
    d = judged(_box(), {"M48-1": _receipt("M48-1", s_per_step_median_11plus=1.9)})
    assert list(d["void"]) == ["M48-1"] and d["verdict"].startswith("NOT DECIDED")


def test_a_link_that_slows_down_while_idle_is_not_another_host():
    idle = _receipt("W16-1")
    idle["env"]["host"]["pcie.link.gen.current"] = "1"
    assert judged(_box(W16_1=idle))["verdict"].startswith("RECOMMEND")


@pytest.mark.parametrize("s,says,shown", [(2.2501, "INCONCLUSIVE", 0.9), (2.2500, "PASS", 0.9), (2.3751, "FAIL", 0.95), (2.3750, "INCONCLUSIVE", 0.95)])
def test_a_bar_is_held_against_the_number_and_not_against_what_is_printed(s, says, shown):
    rs = _box()
    for t, x in (("D", 2.5), ("M48", s)):
        for tag in red.DRAWS[t]:
            rs[tag]["s_per_step_median_11plus"] = x
    d = judged(rs)["speed"]["M48"]
    assert d["verdict"] == says and d["over_D"] == [shown] * 4


def test_one_draw_is_no_mean_of_two(tmp_path):
    rs = _box()
    rs["W16-1"]["eval_loss_final"] += 0.02
    assert judged(rs)["verdict"].startswith("STOP")        # 0.01 in the mean
    rs["W16-2"] = None
    d = judged(rs)
    assert "W16" not in d["held_out"] and d["verdict"].startswith("RECOMMEND M48")


def test_a_moved_held_out_loss_stops_everything():
    ok = {t: _receipt(t, eval_loss_final=1.2049) for t in red.DRAWS["M48"]}
    assert judged({**_box(), **ok})["verdict"].startswith("RECOMMEND")
    bad = {t: _receipt(t, eval_loss_final=1.1949 if t[-1] == "1" else 1.1950) for t in red.DRAWS["M48"]}
    assert judged({**_box(), **bad})["verdict"].startswith("STOP")


def test_the_command_reads_a_folder_and_writes_the_verdict(tmp_path, monkeypatch, capsys):
    _checked(tmp_path)
    for t, r in _box().items():
        (tmp_path / f"clock-{t}.json").write_text(json.dumps(r.pop("clock")))
        (tmp_path / f"{t}.json").write_text(json.dumps(r))
    monkeypatch.setattr("sys.argv", ["kml_reduce.py", "score", str(tmp_path)])
    red.main()
    assert json.loads((tmp_path / "kml_verdict.json").read_text())["verdict"].startswith("RECOMMEND M48")
    assert "RECOMMEND M48" in capsys.readouterr().out
    other = tmp_path / "PLAN.md"                           # another plan than the one that lay on the box
    other.write_text((ROOT / "bench" / "kml" / "KML-PREREG.md").read_text() + "\n")
    monkeypatch.setattr("sys.argv", ["kml_reduce.py", "score", str(tmp_path), "--plan", str(other)])
    red.main()
    d = json.loads((tmp_path / "kml_verdict.json").read_text())
    assert d["verdict"] == "VOID" and "not the registered" in d["void"]["the box"][0]
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["kml_reduce.py", "next", str(tmp_path)])
    (tmp_path / "draws-started.txt").write_text("")
    red.main()
    assert capsys.readouterr().out == "D-1\n"


# --- the observer -----------------------------------------------------------------------------------------------------------------------------

class Card:
    """The few allocator calls the observer makes; counts what it is asked, holds no memory."""

    def __init__(self):
        self.asked, self.reserved = [], 50

    class Event:
        """A mark in time; every one is 5 ms after the one before."""
        made = 0

        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            Card.Event.made += 1
            self.at = Card.Event.made

        def elapsed_time(self, other):
            return 5.0 * (other.at - self.at)

    def __getattr__(self, name):
        def call(*a):
            self.asked.append(name)
            if name == "max_memory_reserved":
                self.reserved += 1
            return {"mem_get_info": (40, 100), "max_memory_allocated": 7, "max_memory_reserved": self.reserved, "memory_reserved": 50,
                    "memory_allocated": 100}.get(name)
        return call


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(11, 4)
        self.experts = torch.nn.ModuleDict({"experts": torch.nn.Linear(4, 4, bias=False).to(torch.float32)})
        self.self_attn = torch.nn.Linear(4, 11, bias=False)
        self.embed.requires_grad_(False)
        self.seen = []

    def forward(self, input_ids, attention_mask, labels, num_items_in_batch=None):
        self.seen.append((tuple(input_ids.shape), self.training, torch.is_grad_enabled(), int(attention_mask.sum()), [p.grad is None for p in self.parameters()][1]))
        x = self.self_attn(self.experts["experts"](self.embed(input_ids)))
        return types.SimpleNamespace(loss=torch.nn.functional.cross_entropy(x[:, :-1].reshape(-1, 11), labels[:, 1:].reshape(-1)))


def _run(tmp_path, rows, steps=2, accum=2):
    (tmp_path / "tokens.json").write_text(json.dumps({"train": rows}))
    args = types.SimpleNamespace(tokens=str(tmp_path / "tokens.json"), model="m", revision="r", micro_batch=2, steps=steps, accum=accum, autocast=False)
    card, model = Card(), Tiny()
    obs = hook.Observer(card)
    obs.post_load(args, model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for i in range(steps):
        obs.step_edge(i)
        model(torch.ones(1, 5, dtype=torch.long), torch.ones(1, 5), torch.ones(1, 5, dtype=torch.long)).loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    obs.step_edge(steps)
    model.eval()
    model.seen.clear()
    return obs, model, card


def test_the_observer_counts_the_trainable_side_once_and_after_the_first_step(tmp_path):
    obs, model, _ = _run(tmp_path, [[1, 2, 3]] * 8)
    t = obs.trainable
    assert set(t) == {"experts", "attention"}                                     # the frozen embedding is not in it
    e = t["experts"]
    # 16 fp32 weights: 64 B each of parameters and gradients; AdamW holds two moments and a step counter
    assert (e["numel"], e["parameters"], e["gradients"], e["optimizer state"]) == (16, 64, 64, 2 * 64 + 4)
    assert t["attention"]["gradients"] == 44 * 4 and e["dtypes"] == {"parameter float32": 1, "gradient float32": 1, "state float32": 3}


def test_the_first_step_is_written_down_as_the_shared_gate_reads_it(tmp_path):
    rows = [[1, 2, 3], [4, 5], [6, 7, 8, 9], [2, 3]] * 2
    obs, _, _ = _run(tmp_path, rows)
    batches, items, tensors, step = hook.first_step(obs.args)
    assert obs.record()["first_step"] == step and [b["input_ids"].shape for b in batches] == [(2, 3), (2, 4)] and int(items) == 2 + 1 + 3 + 1
    assert step == {"base": {"model": "m@r", "quantization": "nf4", "attention": "nf4"}, "batch_sha256": red.grad_gate.batch_sha256(tensors),
                    "objective": "cross entropy summed over the trained tokens of 2 micro-batches, over their number, 7"}
    rows[0] = [1, 2, 4]
    assert _run(tmp_path, rows)[0].record()["first_step"]["batch_sha256"] != step["batch_sha256"]


def test_the_step_hook_leaves_beside_the_arms_own(tmp_path):
    """The training arm registers its hook after the observer's. Leaving from inside the step would end every draw at its first one."""
    from torch.optim import optimizer as O
    before, seen = len(O._global_optimizer_post_hooks), []
    (tmp_path / "tokens.json").write_text(json.dumps({"train": [[1, 2, 3]] * 8}))
    model, obs = Tiny(), hook.Observer(Card())
    obs.post_load(types.SimpleNamespace(tokens=str(tmp_path / "tokens.json"), model="m", revision="r", micro_batch=2, steps=2, accum=2), model)
    arms = O.register_optimizer_step_post_hook(lambda *a: seen.append(1))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    for i in range(3):
        obs.step_edge(i)
        assert len(O._global_optimizer_post_hooks) == before + (1 if i else 2)      # gone at the edge after the first step, before the second
        model(torch.ones(1, 5, dtype=torch.long), torch.ones(1, 5), torch.ones(1, 5, dtype=torch.long)).loss.backward()
        opt.step()
    arms.remove()
    assert len(seen) == 3 and obs.trainable["experts"]["gradients"] == 64


def test_every_micro_batch_is_marked_and_nothing_else(tmp_path):
    (tmp_path / "tokens.json").write_text(json.dumps({"train": [[1, 2, 3]] * 8}))
    model, obs = Tiny(), hook.Observer(Card())
    real = torch.nn.utils.clip_grad_norm_
    obs.post_load(types.SimpleNamespace(tokens=str(tmp_path / "tokens.json"), model="m", revision="r", micro_batch=2, steps=2, accum=2), model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])

    def forward(rows, width):
        x = torch.ones(rows, width, dtype=torch.long)
        return model(input_ids=x, attention_mask=x, labels=x).loss
    with torch.no_grad():
        forward(1, 9)                                      # held-out rows, before the first step
    for i in range(2):
        obs.step_edge(i)
        for width in (5 + i, 7):
            forward(2, width).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)                   # its mark ends the last micro-batch: clipping is not in it
        assert len(obs.steps[-1]) == 3
        opt.step()
    obs.step_edge(2)
    with torch.no_grad():
        forward(1, 9)
    got = obs.record()["micro_batches"]                    # its own two passes over the longest micro-batch are not in it either
    assert [(b["positions"], b["card_ms"]) for b in got] == [([10, 14], [5.0] * 3), ([12, 14], [5.0] * 3)] and all(len(b["host_ms"]) == 3 and min(b["host_ms"]) > 0 for b in got)
    assert not model._forward_pre_hooks and torch.nn.utils.clip_grad_norm_ is real


def test_a_tensor_that_the_first_step_leaves_without_a_gradient_is_named(tmp_path):
    (tmp_path / "tokens.json").write_text(json.dumps({"train": [[1, 2, 3]] * 8}))
    model, obs = Tiny(), hook.Observer(Card())
    model.left_out = torch.nn.Parameter(torch.ones(2))
    obs.post_load(types.SimpleNamespace(tokens=str(tmp_path / "tokens.json"), model="m", revision="r", micro_batch=2, steps=1, accum=2), model)
    obs.step_edge(0)
    x = torch.ones(1, 5, dtype=torch.long)
    model(x, x, x).loss.backward()
    torch.optim.AdamW([p for p in model.parameters() if p.requires_grad]).step()
    obs.step_edge(1)
    out = obs.record()
    assert out["no_gradient_in_the_first_step"] == ["left_out"] and out["longest_micro_batch"]["gradients"]["missing"] == ["left_out"]


def test_a_tensor_without_a_usable_gradient_is_named():
    named = {k: torch.nn.Parameter(torch.ones(2)) for k in ("good", "missing", "zero", "nan", "inf", "frozen")}
    named["frozen"].requires_grad_(False)
    for k, v in {"good": 1.0, "zero": 0.0, "nan": float("nan"), "inf": float("inf")}.items():
        named[k].grad = torch.tensor([v, 0.0])
    assert hook.gradients(named.items()) == {"tensors": 5, "missing": ["missing"], "zero": ["zero"], "not finite": ["nan", "inf"]}


def test_shared_storage_is_counted_once():
    p = torch.nn.Parameter(torch.zeros(8))
    assert hook._storages([p.data, p.data[:2], torch.zeros(0)], set()) == 32


def test_two_lengths_are_run_untimed_with_gradients_held(tmp_path):
    rows = [[1] * n for n in (3, 4, 5, 2, 9, 3, 2, 2, 3, 10)]                     # five micro-batches; the timed steps see the first four
    obs, model, card = _run(tmp_path, rows)
    out = obs.record()
    long, third = out["longest_micro_batch"], out["third_micro_batch"]
    assert long["slots"] == 20 and long["micro_batch_index"] == 4 and long["the_timed_steps_held_it"] is False
    assert (third["slots"], third["micro_batch_index"]) == (8, 0)                 # 8, 10, 18, 4 and 20: the nearest to 20 / 3
    assert long["longest_in_the_timed_steps"] == {"slots": 18, "step": 2, "micro_batch": 1}
    # the short one first; two passes each, in training mode with gradients on, the second with the first one's gradients
    assert [s[:4] for s in model.seen] == [((2, 4), True, True, 7)] * 2 + [((2, 10), True, True, 13)] * 2 and [s[4] for s in model.seen] == [True, False] * 2
    for got in (long, third):
        assert len(got["passes"]) == 2 and got["passes"][0]["loss"] == got["passes"][1]["loss"] and set(got["passes"][0]["forward"]) == {"peak", "after"}
    assert not model.training and all(p.grad is None for p in model.parameters())   # left as it was found
    # the card holds 60, the allocator 50 of them: 10 are outside it, and the card's peak is the allocator's highest peak and those 10
    assert [(e["i"], e["peak_reserved"], e["outside_the_allocator"]) for e in out["edges"]] == [(0, 51, 10), (1, 52, 10), (2, 53, 10)]
    assert (out["peak_reserved"], out["peak_whole_card"]) == (53, 63)
    json.dumps(out)
    assert _run(tmp_path, rows[:8])[0].record()["longest_micro_batch"]["the_timed_steps_held_it"] is True


def test_a_run_that_ends_inside_a_step_says_where(tmp_path):
    (tmp_path / "tokens.json").write_text(json.dumps({"train": [[1, 2, 3]] * 8}))
    model, obs, where = Tiny(), hook.Observer(Card()), tmp_path / "where.json"
    obs.post_load(types.SimpleNamespace(tokens=str(tmp_path / "tokens.json"), model="m", revision="r", micro_batch=2, steps=2, accum=2), model)
    obs._ended_early(where)
    assert not where.exists()                              # before the first step, and after the last one, there is nothing to say
    obs.step_edge(0)
    for width in (5, 7):
        x = torch.ones(2, width, dtype=torch.long)
        model(input_ids=x, attention_mask=x, labels=x).loss.backward()
    obs._ended_early(where)
    got = json.loads(where.read_text())
    ran = got.pop("record")                                # the same reading as a finished draw's, by which the scoring knows the arm
    assert got == {"step": 1, "micro_batch": 2, "positions": 14, "after_the_last_backward": False, "outside_the_allocator": 10}
    assert ran == json.loads(json.dumps(obs.identity())) and {"compact_delta", "layers_kept", "whole_layers", "kept_at", "attention_fused", "checkpoints", "first_step", "launches"} <= set(ran)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    obs._ended_early(where)
    assert json.loads(where.read_text())["after_the_last_backward"] is True
    where.unlink()
    obs.step_edge(1)
    obs.step_edge(2)
    obs._ended_early(where)
    assert not where.exists()


def test_the_peaks_are_never_reset_while_the_arm_still_needs_them(tmp_path):
    obs, _, card = _run(tmp_path, [[1, 2, 3]] * 8)
    assert "reset_peak_memory_stats" not in card.asked and "empty_cache" not in card.asked
    assert card.asked.count("memory_allocated") == 2      # after the load and after the first step; no later step is touched
    obs.record()
    assert card.asked.count("reset_peak_memory_stats") == 8


NO_MEMORY = [torch.cuda.OutOfMemoryError("no room"), RuntimeError("CUDA error: out of memory"), RuntimeError("CUBLAS: Out Of Memory")]


@pytest.mark.parametrize("error", [*NO_MEMORY, RuntimeError("a size does not match")])
def test_out_of_memory_in_the_untimed_pass_is_a_fact_not_a_crash(tmp_path, monkeypatch, error):
    monkeypatch.syspath_prepend(str(ROOT / "bench" / "tc1"))
    import tc1_arm
    assert hook.is_oom(error) == tc1_arm.is_oom(error) == (error in NO_MEMORY)     # one question, one answer in both files
    obs, model, _ = _run(tmp_path, [[1, 2, 3]] * 8)

    def full(**k):
        raise error
    monkeypatch.setattr(model, "forward", full)
    if error not in NO_MEMORY:
        with pytest.raises(RuntimeError, match="does not match"):
            obs.record()
        return
    out = obs.record()
    assert out["longest_micro_batch"]["out_of_memory"] == out["third_micro_batch"]["out_of_memory"] == str(error)
    assert out["longest_micro_batch"]["outside_the_allocator"] == 10


@pytest.mark.parametrize("error,key", [*((e, "out_of_memory") for e in NO_MEMORY), (ValueError("1 parameter trains but is not expected"), "refused"), (RuntimeError("a size does not match"), None)])
def test_a_gradient_check_that_ends_early_still_says_what_it_was(tmp_path, monkeypatch, error, key):
    def read(model, backward, **k):
        backward()
        raise error
    gate = types.SimpleNamespace(read=read, installed_adapters=lambda m: [("experts.experts.weight", 0), ("self_attn.weight", 0)], batch_sha256=red.grad_gate.batch_sha256)
    monkeypatch.setitem(sys.modules, "kml_grad_gate", gate)
    monkeypatch.setitem(sys.modules, "experts4bit_qlora.engines.train_determinism", types.SimpleNamespace(enable_training_determinism=lambda: None, deterministic_backward=contextlib.nullcontext))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (40, 100))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 50)
    (tmp_path / "tokens.json").write_text(json.dumps({"train": [[1, 2, 3], [1, 2]] * 8}))
    args = types.SimpleNamespace(tokens=str(tmp_path / "tokens.json"), model="m", revision="r", micro_batch=2, steps=2, accum=2, autocast=False, tag="gate-M48")
    if key is None:
        with pytest.raises(RuntimeError, match="does not match"):
            hook.Gate().read(args, Tiny())
        return
    doc, reading = hook.Gate().read(args, Tiny())
    assert reading is None and doc[key] == str(error) and doc["positions"] == [6, 6] and doc["for_inference"] == 0 and doc["adapters"]["in_one_only"] == []
    assert set(doc["commits"]) == {"experts4bit-qlora", "grouped-nf4-gemm"} and doc["kept_at"] == {"MoE half": [], "whole": []} and doc["first_step"]["batch_sha256"]
    assert doc.get("outside_the_allocator") == (10 if key == "out_of_memory" else None)


def test_the_versions_and_counters_of_the_launches_are_read_from_what_is_installed(monkeypatch):
    import importlib.metadata as md
    versions = {"triton": "3.7.1"}
    monkeypatch.setattr(md, "version", lambda n: versions[n])
    monkeypatch.setattr(md, "requires", lambda n: ["filelock", 'triton~=3.8.0; platform_system == "Linux"', "triton-extra"])
    monkeypatch.setitem(sys.modules, "_triton_shim", types.SimpleNamespace(PREBIND_STATS={"prebound": 5, "triton": 2}))
    monkeypatch.setitem(sys.modules, "experts4bit_qlora.engines.triton_prebind", types.ModuleType("empty"))
    monkeypatch.setitem(sys.modules, "experts4bit_qlora.engines.rope_train", types.SimpleNamespace(ROPE_TRAIN_STATS={"patched_modules": 1, "calls": 96}))
    monkeypatch.setattr(md, "distributions", lambda name: iter([name] if name == "kernels" else []))
    assert hook.launches() == {"triton": "3.7.1", "torch_asks_for": ["triton~=3.8.0"], "experts4bit-qlora": None, "grouped-nf4-gemm": {"prebound": 5, "triton": 2},
                               "fused_rotary": {"patched_modules": 1, "calls": 96}, "kernels_installed": True}


def test_the_stamps_are_the_ones_the_clock_check_reads(tmp_path):
    spec = importlib.util.spec_from_file_location("card_clock_timed", ROOT / "bench" / "common" / "card_clock_timed.py")
    cct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cct)
    edges = json.loads(json.dumps(_run(tmp_path, [[1, 2, 3]] * 8)[0].record()["edges"]))
    ms = [(b["t"] - a["t"]) * 1e3 for a, b in zip(edges, edges[1:])]
    windows, why = cct.step_windows(edges, ms)
    assert why == "" and windows[0][0] == edges[0]["t"] and abs(windows[-1][1] - edges[-1]["t"]) < 1e-3


@pytest.mark.parametrize("tag", red.ORDER)
def test_a_draw_on_another_checkpoint_is_void(tag):
    """PyTorch's two checkpoints differ in speed by themselves: a layer on the other one would put that difference into the gain of keeping."""
    r = _receipt(tag)
    r["arm_hook"]["record"]["checkpoints"] = {k.replace("layer reentrant", "layer non-reentrant") if tag[:3] != "M48" else "attention reentrant": n
                                              for k, n in red.FORMS[tag.rsplit("-", 1)[0]].items()}
    assert any(x.startswith("checkpoints") for x in judged(_box(**{tag.replace("-", "_"): r}))["void"][tag])
    r["arm_hook"]["record"].pop("checkpoints")
    assert tag in judged(_box(**{tag.replace("-", "_"): r}))["void"]


def test_every_arm_runs_the_checkpoints_the_plan_says(tmp_path, monkeypatch):
    """The plan's column, read from real models set up by the library in ``enable_fast_train``'s own order; three layers stand for 48. Attention is
    not NF4 here, so its products are not fused; the rehearsal in test_kml_box.py has them."""
    small = types.ModuleType("small")
    small.__file__ = str(ROOT / "bench/kml/kml_reduce.py")
    exec((ROOT / "bench/kml/kml_reduce.py").read_text().replace("LAYERS = 48", "LAYERS = 3"), small.__dict__)
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from experts4bit_qlora import load_moe_4bit_streaming
    from experts4bit_qlora.engines import fast, moe_keep
    monkeypatch.setattr(moe_keep, "_experts_offloaded", lambda layer: False)              # they are on no GPU here, and not offloaded either
    kernel = types.ModuleType("nf4_qlora")                                                # the setup alone is read; no forward runs
    kernel.fused_grouped_lora = None
    monkeypatch.setitem(sys.modules, "nf4_qlora", kernel)
    for k in ("E4B_FUSED_ROPE", "E4B_FUSED_RMSNORM", "E4B_TRAIN_FUSE_QKV", "E4B_CHUNKED_LM_LOSS"):
        monkeypatch.setenv(k, "0")
    for k in ("E4B_MOE_KEEP_LAYERS", "E4B_CKPT_OFFLOAD"):
        monkeypatch.delenv(k, raising=False)
    Qwen3MoeForCausalLM(Qwen3MoeConfig(hidden_size=128, intermediate_size=256, moe_intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
                                       head_dim=32, num_hidden_layers=3, num_experts=4, num_experts_per_tok=2, vocab_size=64, use_cache=False,
                                       tie_word_embeddings=False)).save_pretrained(tmp_path)
    for arm, env in small.SWITCHES.items():
        model, _ = load_moe_4bit_streaming(str(tmp_path), "cpu", torch.float32, 4, 8)
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})        # as the training arm does
        with monkeypatch.context() as mp:
            for k, v in env.items():
                mp.setenv(k, v)
            assert fast.enable_fast_train(model, dgrad=True, absmax_dq=False) == 3
            if "KML_WHOLE_LAYERS" in env:
                hook.keep_whole_layers(model, int(env["KML_WHOLE_LAYERS"]))
        assert hook.checkpoint_forms(model) == small.FORMS[arm], arm
        assert hook.kept_at(model) == small.KEPT_AT[arm] and small.KEPT_AT["M24"]["MoE half"] == [2] and small.KEPT_AT["W32"]["whole"] == [1, 2], arm      # the last ones
    with pytest.raises(ValueError, match="3 decoder layers, 1 of them checkpointed whole"):
        hook.keep_whole_layers(model, 1)                   # never on layers that something has already kept


def test_the_arms_own_loader_takes_the_hook(monkeypatch):
    import hashlib
    monkeypatch.syspath_prepend(str(ROOT / "bench" / "tc1"))
    monkeypatch.syspath_prepend(str(ROOT / "bench" / "kml"))
    import tc1_arm
    monkeypatch.setenv("TC1_ARM_HOOK", "kml_hook:make")
    monkeypatch.setenv("TC1_ARM_HOOK_SHA256", hashlib.sha256((ROOT / "bench" / "kml" / "kml_hook.py").read_bytes()).hexdigest())
    assert tc1_arm.load_arm_hook(types.SimpleNamespace())["phases"] == ["post_load", "step_edge", "record"]
