# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM without a card: the reading of made-up receipts with one fault at a time (bench/dnm/dnm_reduce.py), the box program with test_whole_box.py's stand-ins, and
the way to a rented box and back with a folder in its place."""
from __future__ import annotations

import collections
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench" / "dnm"), str(ROOT / "bench" / "wholeruns")]
import dnm_box as B  # noqa: E402
import dnm_reduce as red  # noqa: E402
import test_whole_box as whole  # noqa: E402

box = whole.box
EXPERTS = 128
MS = {"A": 2600.0, "B": 2100.0, "C": 1900.0, "E": 2400.0}  # an update, of two micro-batches


def wave(i, by=0.02):
    """Small, and the same on every machine."""
    return 1 + by * ((i * 37 % 11) - 5) / 5


def gradients(**worse):
    """{arm: factor on its distance from fp32}."""
    names = {red.GROUPS[0]: [f"model.layers.{i}.mlp.experts.{p}" for i in range(48) for p in ("gate_up_lora_A", "gate_up_lora_B", "down_lora_A", "down_lora_B")],
             red.GROUPS[1]: [f"model.layers.{i}.self_attn.{p}_proj.lora_{x}" for i in range(48) for p in "qkvo" for x in "AB"],
             **{g: [f"{i}.{'self_attn' if 'attention' in g else 'mlp.experts'} {n}.{t}" for i in range(48) for n in range(2) for t in (int("routing" in g),)] for g in red.GROUPS[2:]}}
    table = {}
    for g, ns in names.items():
        table[g] = {}
        for k, n in enumerate(ns):
            far = {arm: [0.005 * worse.get(arm, 1.0) * wave(k + e + 3 * j) for e in range(EXPERTS)] for j, arm in enumerate(red.ARMS)}
            table[g][n] = {"size": [1.0] * EXPERTS, **far} if g == red.GROUPS[0] else {"size": 1.0, **{arm: v[0] for arm, v in far.items()}}
    return {"e4b": {"of_the_kit": False}, "batches": [{"rows": 9, "positions": 4000, "padding": 300}] * 2, "tokens": {str(i): [50] * EXPERTS for i in range(48)}, "table": table, "layer_passes": 96,
            "counts": {arm: counts(arm, 96) for arm in red.ARMS}, "planted": {"expert": {"at": "x[3]", "reads": 0.1}, "attention": {"at": "y", "reads": 0.1}}, "e_unlike_a": 0}


def counts(arm, passes):
    env, mask = red.ARMS[arm]
    once = bool(env)
    return {"decoded_fwd": 2 * passes + 60 if once else 0, "decoded_dgrad": 2 * passes if once else 0, "kernel": 0 if once else 2 * passes, "dense": 0, "loop": 0,
            "chunks": 6 * passes if once else 0, "masked": (passes + 30) * mask, "unmasked": (passes + 30) * (not mask)}


def cycle(number, ms=MS, busy=1.0):
    block, order = red.order_of(number)
    return {"number": number, "block": block, "span": [100.0 * number, 100.0 * number + 90],
            "arms": {arm: {"ms": [ms[arm] * wave(number + u) for u in range(4)], "foreign": [busy] * 4, "loss": [1.0 + 0.1 * u for u in range(4)], "kept": [20] * 8, "counts": counts(arm, 384), "peak": 29e9 + 1e8 * (arm != "A"), "alloc_retries": 0} for arm in order}}


KERNELS = {"A": [("_gemm_nf4_grouped_m64", 500.0), ("_dgrad_nf4_grouped", 270.0), ("fmha_cutlassF_bf16(PyTorchMemEffAttention::AttentionKernel", 50.0), ("fmha_cutlassB_bf16(PyTorchMemEffAttention::AttentionBackward", 96.0), ("Memcpy", 9.0)],
           "C": [("_dequant_groups_kernel", 200.0), ("_grouped_bf16_gemm_kernel", 170.0), ("void pytorch_flash::flash_fwd_kernel<", 8.0), ("void pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk", 12.0), ("cutlass::Kernel2<gemm>", 200.0)]}
KERNELS["E"] = KERNELS["A"][:2] + KERNELS["C"][2:4]


def times():
    profile = lambda arm: {"card_ms": 1200.0, "wall_ms": 1500.0, "launches": 9000, "places": 3774, "kernels": [{"name": n, "ms": ms, "count": 80.0} for n, ms in KERNELS["A" if arm == "B" else arm]]}  # noqa: E731
    return {"warm": [cycle(i) for i in range(red.WARM)], "cycles": [cycle(i) for i in range(red.CYCLES)], "ended": "the plan's cycles are done", "training_positions": [4000] * 6 + [1500] * 3 + [300], "positions": [[3700, 3800] * 4] * 8, "padding": [[90, 200] * 4] * 8,
            "sizes": {str(s): {"positions": [s - 4, s - 2, s, s - 9], "padding": [10, 30, 40, 50], "a_ms": 500.0, "saved": [x * wave(i) for i in range(red.PAIRS)], "counts": {arm: counts(arm, 48 * 4) for arm in "AE"}} for s, x in ((512, -20.0), (1024, 5.0), (2048, 80.0))}, "profiles": {arm: profile(arm) for arm in red.ARMS}}


def exact(off=0.001):
    """The losses of cycle() in fp32, each arm's as far away as wave() makes it."""
    return {"ended": "all are done", "updates": [{"block": b, "update": u, "loss": (1.0 + 0.1 * u) - off * (wave(b + 3 * u, 1.0) - 1), "positions": [3700, 3800]} for u in range(4) for b in range(8)]}


def expert():
    """Four draws of one pair and eight others. At the odd expert B is twice as far off, and that is the weights' rounding."""
    slot = red.ODD[1]

    def far(i):
        usual = lambda x: [0.005 * wave(i + e) * x for e in range(EXPERTS)]  # noqa: E731
        odd = lambda v, at: [at * wave(i) if e == slot else x for e, x in enumerate(v)]  # noqa: E731
        return {"A": odd(usual(1), 0.015), "A again": odd(usual(1), 0.015), "B": odd(usual(1.1), 0.030), "A from A again": usual(0), "the rounded weights alone": odd(usual(1), 0.026), "B from the rounded weights": odd(usual(1), 0.015),
                "slope of A": [0.02 * wave(i)] * EXPERTS, "slope of B": [1.0 * wave(i)] * EXPERTS}
    draws = [{"pair": max(0, i - 3), "tokens": [50] * EXPERTS, "size": {h: [1.0] * EXPERTS for h in red.HALVES}, "far": {h: far(i) for h in red.HALVES}, "heaviest": [[0.6, 0, 1, 0, 0.9]], **({"moved": {h: [0.02] * EXPERTS for h in red.HALVES}} if 0 < i < 4 else {})}
             for i in range(red.AGAIN + red.OTHERS)]
    return {"e4b": {"of_the_kit": False}, "expert": list(red.ODD), "passes": 24, "draws": draws, "counts": {"A": {"kernel": 96, "decoded_fwd": 0, "decoded_dgrad": 0}, "B": {"kernel": 0, "decoded_fwd": 48, "decoded_dgrad": 48}}}


LOG = "\n".join(f"{t:.2f} 2850, 60, 500.0" for t in range(1600))


@pytest.fixture()
def read(tmp_path):
    def go(g=None, t=None, log=LOG, x=None, one=None):
        for name, doc in (("dnm-gradients.json", g or gradients()), ("dnm-times.json", t or times()), ("dnm-losses.json", x or exact()), ("dnm-expert.json", one or expert())):
            (tmp_path / name).write_text(json.dumps(doc), encoding="utf-8")
        (tmp_path / "gpuclk.txt").write_text(log, encoding="utf-8")
        return red.reading(tmp_path)
    return go


def verdicts(got):
    return {k: v["verdict"] for k, v in got["times"]["changes"].items()}


# -- the reading ----------------------------------------------------------------------------------------------------------------------------------------------
def test_a_clean_box_gives_every_answer_that_the_plan_asks_for(read):
    got = read()
    t = got["times"]
    assert {k: v["verdict"] for k, v in got["gradients"]["arms"].items()} == dict.fromkeys("BCE", red.NEAR_ENOUGH), got["gradients"]
    assert verdicts(got) == dict.fromkeys(red.CHANGES, red.PAYS) and [k for k, r in t["changes"].items() if r["decides"]] == ["no mask"]
    assert t["changes"]["no mask"]["saves_ms"][0] == pytest.approx(100, abs=5)
    assert t["changes"]["decoding once"]["saves_ms"][0] == pytest.approx(250, abs=5) and t["ms"]["A"] == pytest.approx(1300, abs=15) and t["read"] == 16
    assert t["peak_gb"] == {"A": 29.0, "B": 29.1, "C": 29.1, "E": 29.1} and set(t["kept_layers"].values()) == {20}
    assert t["card"]["A"]["frozen"] == 770 and t["card"]["C"]["frozen, decoding once"] == 200 and t["card"]["C"]["attention, flash"] == 20 and t["card"]["E"]["attention, memory-efficient"] == 0
    assert {k: v["measured"] for k, v in t["beside what was expected"].items()}["frozen products, today and decoded once"] == [770, 770]        # B's profile is A's here
    assert t["beside what was expected"]["attention, with the mask and without"] == {"expected": (112, 29), "measured": [146, 20]}
    assert t["beside what was expected"]["a micro-batch, today and without the mask"]["measured"] == pytest.approx([1300, 1200], abs=15)
    assert {s: r["verdict"] for s, r in t["sizes"].items()} == {"512": red.COSTS, "1024": red.LITTLE, "2048": red.PAYS} and t["it pays from"] == {"positions": 1024, "below": "512: COSTS TIME"}
    assert not any(t["allocation retries"].values()) and t["share from a size on"] == {"512": [0.9, 0.99], "1024": [0.9, 0.99], "2048": [0.6, 0.833]}
    assert "; no mask: 100 ms a micro-batch" in got["verdict"] and "decoding once (reported only): 250 ms a micro-batch" in got["verdict"] and "the losses: B AS NEAR AS A; C AS NEAR AS A; E AS NEAR AS A" in got["verdict"]


@pytest.mark.parametrize(("arm", "gone"), [("B", {"decoding once", "no mask after decoding once"}), ("C", {"no mask after decoding once", "both"}), ("E", {"no mask"})])
def test_an_arm_clearly_further_from_fp32_gets_no_speed(read, arm, gone):
    got = read(gradients(**{arm: 1.7}))
    assert got["gradients"]["arms"][arm]["verdict"] == red.WORSE
    for change, r in got["times"]["changes"].items():
        assert ("saves_ms" not in r and r["verdict"].startswith("NOT READ")) == (change in gone), (change, r)
        assert (f"; {change}{'' if change == 'no mask' else ' (reported only)'}: NOT READ" in got["verdict"]) == (change in gone)
    assert all(("saves_ms" in s) == (arm != "E") for s in got["times"]["sizes"].values()) and (got["times"]["it pays from"] is None) == (arm == "E")
    assert arm not in got["times"]["ms"] and arm not in got["times"]["card"] and "A" in got["times"]["ms"]


def test_one_expert_far_off_is_seen_and_a_missing_gradient_is_the_arms_fault(read):
    far = gradients()
    name = "model.layers.7.mlp.experts.down_lora_A"
    far["table"][red.GROUPS[0]][name]["B"][5] = 0.05
    got = read(far)
    assert got["gradients"]["arms"]["B"]["verdict"] == red.UNCLEAR and f"{red.GROUPS[0]}: the furthest" in got["gradients"]["arms"]["B"]["why"][0]
    assert verdicts(got)["decoding once"].startswith("NO YES") and "saves_ms" in got["times"]["changes"]["decoding once"]
    gone = gradients()
    gone["table"][red.GROUPS[0]][name]["B"][5] = None
    arms = read(gone)["gradients"]["arms"]
    assert arms["B"]["verdict"] == red.WORSE and arms["C"]["verdict"] == red.NEAR_ENOUGH


def test_among_a_few_hundred_two_far_off_are_no_verdict_on_all(read):
    """The attention has 384 adapters: the 1 in 100 furthest are four of them, and the plan judges only the middle and the furthest there."""
    def says(factor, many):
        doc = gradients()
        for c in list(doc["table"][red.GROUPS[3]].values())[:many]:
            c["B"] *= factor
        return read(doc)["gradients"]["arms"]["B"]["verdict"]
    assert says(1.8, 2) == red.NEAR_ENOUGH and says(9, 2) == red.UNCLEAR and says(1.8, 47) == red.WORSE


def test_a_fault_in_the_decoded_gradient_is_not_hidden_by_the_routing_weights(read):
    """Nothing but the gradient to the experts' tokens shows an error of the first product's backward, and the routing weights' own may lie further from fp32."""
    doc = gradients()
    for g, by in ((red.GROUPS[4], {"B": 3}), (red.GROUPS[5], dict.fromkeys("ABCE", 4))):
        for c in doc["table"][g].values():
            c.update({arm: k * c[arm] for arm, k in by.items()})
    got = read(doc)["gradients"]["arms"]
    assert got["B"]["verdict"] == red.WORSE and all(red.GROUPS[4] in w for w in got["B"]["why"]) and got["C"]["verdict"] == red.NEAR_ENOUGH


def test_a_fault_of_the_attention_alone_is_not_hidden_by_the_experts_distances(read):
    doc = gradients()
    for g in red.GROUPS[2:]:
        for c in doc["table"][g].values():
            c.update({arm: d * (4 if "attention" not in g else 3 if arm == "C" else 1) for arm, d in c.items() if arm in red.ARMS})
    got = read(doc)["gradients"]["arms"]
    assert got["C"]["verdict"] == red.WORSE and all("attention" in w for w in got["C"]["why"]) and got["B"]["verdict"] == red.NEAR_ENOUGH


def test_a_whole_stack_without_a_gradient_is_the_arms_fault(read):
    doc = gradients()
    doc["table"][red.GROUPS[0]]["model.layers.7.mlp.experts.down_lora_A"]["B"] = [None] * EXPERTS
    assert {k: v["verdict"] for k, v in read(doc)["gradients"]["arms"].items()} == {"B": red.WORSE, "C": red.NEAR_ENOUGH, "E": red.NEAR_ENOUGH}


def change(path, value):
    def do(doc):
        for k in path[:-1]:
            doc = doc[k]
        doc[path[-1]] = value(doc[path[-1]]) if callable(value) else value
    return do


FAULTS = {"another e4b": (("e4b", "of_the_kit"), True, "another e4b"), "no padding": (("batches", 0), {"rows": 9, "positions": 4000, "padding": 0}, "need padding"),
          "a layer is missing": (("table", red.GROUPS[0]), lambda t: dict(list(t.items())[4:]), "192 expected"),
          "a gradient without a token": (("tokens", "3"), [0] + [50] * 127, "got no token"), "A has none": (("table", red.GROUPS[1], "model.layers.0.self_attn.q_proj.lora_A", "A"), None, "none in A or in fp32"),
          "A is far from fp32": (("table", red.GROUPS[2]), lambda t: {n: {**c, "A": 0.05} for n, c in t.items()}, "from fp32"),
          "A decoded once": (("counts", "A"), counts("B", 96), "do not show its route"), "B did not": (("counts", "B"), counts("A", 96), "do not show its route"),
          "C got a mask": (("counts", "C"), {**counts("C", 96), "masked": 1}, "was to get no mask"), "E decoded once": (("counts", "E"), counts("C", 96), "do not show its route"), "E got a mask": (("counts", "E"), counts("A", 96), "was to get no mask"), "no chunks": (("counts", "C", "chunks"), 0, "one at the least"),
          "a backward went another way": (("counts", "C", "decoded_dgrad"), 191, "do not show its route"), "no counts": (("counts",), {}, "do not show its route")}


@pytest.mark.parametrize("fault", FAULTS)
def test_gradients_that_are_no_reading_take_every_speed_away(read, fault):
    path, value, why = FAULTS[fault]
    doc = gradients()
    change(path, value)(doc)
    got = read(doc)
    assert got["gradients"]["verdict"] == red.UNREAD and why in " ".join(got["gradients"]["why"]), got["gradients"]
    assert not any("saves_ms" in r for r in [*got["times"]["changes"].values(), *got["times"]["sizes"].values()]) and got["times"]["it pays from"] is None
    assert list(got["times"]["ms"]) == list(got["times"]["card"]) == ["A"]


@pytest.mark.parametrize("which", ["expert", "attention"])
def test_a_planted_fault_that_is_not_seen_leaves_no_yes(read, which):
    doc = gradients()
    doc["planted"][which]["reads"] = 0.0101
    got = read(doc)
    assert {v["verdict"] for v in got["gradients"]["arms"].values()} == {red.UNCLEAR} and all(v.startswith("NO YES") for v in verdicts(got).values())


def test_the_order_of_the_turns_is_counterbalanced():
    plan = [red.order_of(i) for i in range(red.CYCLES)]
    assert collections.Counter(b for b, _ in plan) == dict.fromkeys(range(red.BLOCKS), 2) and len(set(plan)) == red.CYCLES
    assert collections.Counter((i, arm) for _, o in plan for i, arm in enumerate(o)) == {(i, arm): 4 for i in range(4) for arm in red.ARMS}
    assert collections.Counter(o[i:i + 2] for _, o in plan for i in range(3)) == {a + b: 4 for a in red.ARMS for b in red.ARMS if a != b}


def test_a_cycle_with_a_busy_host_is_made_again_and_no_time_decides_it(read):
    done, busy = [], {3, 9}
    while (n := red.next_cycle(done)) is not None:
        done.append(cycle(n, busy=20.0 if n in busy and len(done) < red.CYCLES else 1.0))
    assert [c["number"] for c in done] == [*range(16), 3, 9]
    doc = times()
    doc["cycles"] = done
    assert read(t=doc)["times"]["read"] == 16
    slow = times()
    slow["cycles"][2] = cycle(2, {k: 9 * v for k, v in MS.items()})
    assert red.next_cycle(slow["cycles"]) is None and read(t=slow)["times"]["read"] == 16
    always = [cycle(i, busy=20.0) for i in range(16)]
    while (n := red.next_cycle(always)) is not None:
        always.append(cycle(n, busy=20.0))
    assert len(always) == red.CYCLES + red.MORE


def spoil(doc, arm, key, value, cycles=range(16)):
    for i in cycles:
        doc["cycles"][i]["arms"][arm][key] = value


OTHER_WORK = [("loss", [1.11, 1.1, 1.2, 1.3], "had the losses"), ("loss", [float("nan")] * 4, "had the losses"), ("kept", [None] * 8, "how many layers"), ("kept", [20] * 7 + [21], "kept other layers")]


@pytest.mark.parametrize(("arm", "key", "value", "why"), [*[(arm, *x) for arm in "BE" for x in OTHER_WORK], ("B", "counts", counts("A", 384), "do not show its route"), ("B", "counts", {**counts("B", 384), "unmasked": 48}, "was to get the mask"),
                                                          ("E", "counts", counts("C", 384), "do not show its route"), ("E", "counts", counts("A", 384), "was to get no mask")])
def test_an_arm_that_did_other_work_is_not_read(read, arm, key, value, why):
    doc = times()
    spoil(doc, arm, key, value, [5])
    t = read(t=doc)["times"]
    for name, pair in red.CHANGES.items():
        r = t["changes"][name]
        assert (r["verdict"].startswith("NOT READ") and why in r["verdict"] and "saves_ms" not in r) if arm in pair else r["verdict"] == red.PAYS, name
    assert arm not in t["ms"] and all((why in s["verdict"] and "saves_ms" not in s and "a_ms" not in s) if arm == "E" else "saves_ms" in s for s in t["sizes"].values())           # nor on the short lengths


def spread(doc, arm, by):
    """Every loss of an arm times ``by(block, update)``, the same in every cycle, as on a card."""
    for c in doc["warm"] + doc["cycles"]:
        c["arms"][arm]["loss"] = [x * by(c["block"], u) for u, x in enumerate(c["arms"][arm]["loss"])]


def test_one_update_may_lie_further_from_a_than_the_mean_of_all(read):
    doc = times()
    spread(doc, "B", lambda b, u: 1.09 if (b, u) == (3, 2) else 1 + 0.02 * (-1) ** (b + u))
    assert not red.unsound(doc["cycles"], doc["padding"]) and verdicts(read(t=doc))["decoding once"].startswith("NO YES: B's loss: FURTHER")
    doc = times()
    spread(doc, "B", lambda b, u: 1.04)
    got = verdicts(read(t=doc))
    assert got["decoding once"].startswith("NOT READ") and "in the mean where A had" in got["decoding once"] and got["both"] == red.PAYS


# -- the losses against fp32 (Amendment 1) -------------------------------------------------------------------------------------------------------------------------------
def test_a_loss_further_from_fp32_or_higher_than_it_leaves_no_yes(read):
    def says(by, away=0.004):
        doc = times()
        spread(doc, "C", by)
        got = read(t=doc, x=exact(away))
        return got["losses"]["arms"]["C"]["verdict"], got
    noise = lambda b, u: wave(5 * b + u, 0.004)  # noqa: E731
    assert says(noise)[0] == red.NEAR_ENOUGH
    said, got = says(lambda b, u: noise(b, u) + 0.004)
    assert red.HIGHER in said and got["losses"]["arms"]["C"]["signed"][1] > 0 and {k for k, v in verdicts(got).items() if v.startswith("NO YES")} == {"no mask after decoding once", "both"}
    assert "C's loss: " + said in verdicts(got)["both"] and "the time alone says PAYS" in verdicts(got)["both"] and "saves_ms" in got["times"]["changes"]["both"] and "C" in got["times"]["ms"]
    assert red.HIGHER not in says(lambda b, u: noise(b, u) - 0.004)[0]                                   # lower is not higher
    assert says(lambda b, u: wave(5 * b + u, 0.03))[0] == red.FURTHER
    doc = times()
    for arm in red.ARMS:                                   # all are higher, A too: then that is no fault of the change
        spread(doc, arm, lambda b, u: 1.004)
    assert set(v["verdict"] for k, v in read(t=doc, x=exact(0.001))["losses"]["arms"].items() if k != "A") == {red.NEAR_ENOUGH}


def test_the_losses_numbers_are_the_plain_ones(read):
    doc = times()
    spread(doc, "B", lambda b, u: 1.01)
    got = read(t=doc, x=exact(0.0))["losses"]
    assert got["updates"] == 32 and got["fp32"] == 1.15 and got["arms"]["A"]["distance"] == [0, 0, 0] and got["arms"]["B"]["signed"][0] == got["arms"]["B"]["against A"][0] == got["arms"]["B"]["distance"][0] == 0.0115
    low, high = got["arms"]["B"]["signed"][1:]
    half = 2.0395 * 0.01 * 0.1 * (1.25 * 32 / 31) ** 0.5 / 32 ** 0.5
    assert low == pytest.approx(0.0115 - half, abs=2e-5) and high == pytest.approx(0.0115 + half, abs=2e-5)


UNJUDGED = {"no receipt": (lambda x: x.clear(), "no receipt"), "it failed": (lambda x: x.update(failed="OutOfMemoryError"), "OutOfMemoryError"), "too few": (lambda x: x.update(updates=x["updates"][:15]), "15 updates have a loss"),
            "other rows": (lambda x: x["updates"][9].update(positions=[3700, 3801]), "other rows in fp32"), "no number": (lambda x: x["updates"][9].update(loss=float("nan")), "is no number"),
            "another calculation": (lambda x: [u.update(loss=1.05 * u["loss"]) for u in x["updates"]], "from fp32 in the mean")}


@pytest.mark.parametrize("fault", UNJUDGED)
def test_without_losses_in_fp32_there_are_times_and_no_yes(read, fault, tmp_path):
    do, why = UNJUDGED[fault]
    x = exact()
    do(x)
    if not x:
        read()
        (tmp_path / "dnm-losses.json").unlink()
        got = red.reading(tmp_path)
    else:
        got = read(x=x)
    assert got["losses"]["verdict"] == red.UNREAD and why in got["losses"]["why"][0] and "the losses: NOT READ: " in got["verdict"]
    assert all(r["verdict"].startswith("NO YES") and "'s loss: NOT READ" in r["verdict"] and "saves_ms" in r for r in got["times"]["changes"].values())
    assert all(r["verdict"].startswith("NO YES") for r in got["times"]["sizes"].values()) and got["times"]["it pays from"] is None


def test_sixteen_updates_are_enough_and_come_from_every_block(read):
    x = exact()
    x["updates"] = x["updates"][:16]
    got = read(x=x)
    assert got["losses"]["updates"] == 16 and {u["block"] for u in x["updates"]} == set(range(8)) and verdicts(got)["both"] == red.PAYS


def test_a_mask_that_came_back_is_no_answer(read):
    doc = times()
    spoil(doc, "C", "counts", {**counts("C", 384), "masked": 414, "unmasked": 0}, [5])
    got = verdicts(read(t=doc))
    assert "was to get no mask" in got["no mask after decoding once"] and got["both"].startswith("NOT READ") and got["decoding once"] == got["no mask"] == red.PAYS


# -- the one expert (Amendment 2) -------------------------------------------------------------------------------------------------------------------------------------
def every(doc, column, by):
    for i, d in enumerate(doc["draws"]):
        for half in red.HALVES:
            d["far"][half][column][red.ODD[1]] = by(i, d["far"][half][column][red.ODD[1]])


def test_what_the_one_expert_can_say(read):
    def says(*changes):
        doc = expert()
        for column, by in changes:
            every(doc, column, by)
        got = read(one=doc)
        assert verdicts(got) == dict.fromkeys(red.CHANGES, red.PAYS)               # whatever it says, no verdict moves
        (said,) = {h["verdict"] for h in got["one expert"]["halves"].values()}
        return said
    assert says() == red.ROUNDING
    assert says(("slope of B", lambda i, x: 0.4)) == red.ELSEWHERE and says(("B from the rounded weights", lambda i, x: 0.027)) == red.ELSEWHERE
    assert says(("B", lambda i, x: 0.021)) == red.NO_MATTER
    noisy = ("slope of A", lambda i, x: 0.4)               # the control can only stand in the way of the rounding's name
    assert says(noisy).startswith("NOT READ: A, the control") and says(noisy, ("B", lambda i, x: 0.021)) == red.NO_MATTER and says(noisy, ("slope of B", lambda i, x: 0.4)) == red.ELSEWHERE
    # one pair is one answer, however often it was taken: four draws of twelve do not make B far off, and five other pairs of nine do
    assert says(("B", lambda i, x: 0.09 if i < 4 else 0.016)) == red.NO_MATTER and says(("B", lambda i, x: 0.09 if i > 6 else 0.016)) == red.ROUNDING
    got = read()["one expert"]
    assert got["pairs"] == 9 and got["halves"]["gate_up_lora_A"]["times A"] == 2 and got["halves"]["gate_up_lora_A"]["moved by a repeat"] == [0.02] * 3 and "expert 103 of layer 18: gate_up_lora_A THE WEIGHTS' ROUNDING, 2 times A" in read()["verdict"]


UNSEEN = {"it failed": (lambda d: d.update(failed="OutOfMemoryError"), "OutOfMemoryError"), "another e4b": (lambda d: d["e4b"].update(of_the_kit=True), "another e4b"), "B was A": (lambda d: d["counts"].update(B=d["counts"]["A"]), "do not show the two routes"),
          "no tokens": (lambda d: [x["tokens"].__setitem__(red.ODD[1], 0) for x in d["draws"][:7]], "in 5 pairs"), "a distance is missing": (lambda d: d["draws"][3]["far"]["gate_up_lora_B"]["B"].__setitem__(red.ODD[1], None), "a distance is missing")}


@pytest.mark.parametrize("fault", UNSEEN)
def test_one_expert_that_is_no_reading_changes_nothing_else(read, fault):
    doc = expert()
    do, why = UNSEEN[fault]
    do(doc)
    got = read(one=doc)
    assert got["one expert"]["verdict"] == red.UNREAD and why in got["one expert"]["why"][0] and verdicts(got) == dict.fromkeys(red.CHANGES, red.PAYS) and "expert 103 of layer 18: NOT READ" in got["verdict"]


def test_a_micro_batch_without_padding_has_no_mask_in_any_arm(read):
    doc = times()
    doc["padding"][5] = [0, 200] * 4
    some = {**counts("A", 384), "masked": 192, "unmasked": 192}
    spoil(doc, "A", "counts", some, [5, 13])
    assert verdicts(read(t=doc))["decoding once"] == red.PAYS
    spoil(doc, "A", "counts", {**some, "masked": 191}, [5])
    assert "was to get the mask" in " ".join(read(t=doc)["times"]["why"])


def test_two_cycles_on_the_same_rows_are_one_answer():
    cycles = [{"block": i % 8, "x": i % 8} for i in range(16)]
    assert red.by_block(cycles, lambda c: c["x"]) == list(range(8)) and red.interval(red.by_block(cycles, lambda c: c["x"])) == [3.5, 1.45, 5.55]


def test_when_there_are_no_times(read):
    def says(do):
        doc = times()
        do(doc)
        got = read(t=doc)["times"]
        return got["verdict"] == red.UNREAD and "changes" not in got and " ".join(got["why"])
    assert "11 cycles count" in says(lambda d: d.update(cycles=d["cycles"][:11]))
    assert "busy with others' work" in says(lambda d: d.update(cycles=[], warm=[cycle(i, busy=20.0) for i in range(2)]))
    assert "had the losses" in says(lambda d: spoil(d, "A", "loss", [float("nan")] * 4, [0]))
    assert "do not show its route" in says(lambda d: spoil(d, "A", "counts", counts("B", 384), [0]))
    assert "in their order" in says(lambda d: d["cycles"].__setitem__(4, {**d["cycles"][4], "arms": dict(reversed(d["cycles"][4]["arms"].items()))}))
    assert "in their order" in says(lambda d: d["cycles"][4].update(block=5))


def test_what_the_times_can_say(read):
    def says(**ms):
        doc = times()
        doc["cycles"] = [cycle(i, {**MS, **ms}) for i in range(16)]
        return verdicts(read(t=doc))
    assert says(B=2700.0)["decoding once"] == red.COSTS and says(B=2580.0)["decoding once"] == red.LITTLE
    doc = times()
    for i, c in enumerate(doc["cycles"]):
        c["arms"]["B"]["ms"] = [2600.0 + 200 * (-1) ** i] * 4
    assert verdicts(read(t=doc))["decoding once"] == red.NOTHING


def test_from_where_it_pays(read):
    def says(main, *v):
        return red.from_where({str(s): {"verdict": x, "positions": [s - 30, s - 9]} for s, x in zip((512, 1024, 2048), v, strict=True)}, main, 3750)
    assert says(red.PAYS, red.PAYS, red.NOTHING, red.PAYS) == {"positions": 2039, "below": "1024: NOTHING SHOWN"} and says(red.PAYS, red.PAYS, red.LITTLE, red.PAYS) == {"positions": 503, "below": "not tried"}          # the positions that were timed, not the budget
    assert says(red.PAYS, red.COSTS, red.COSTS, red.COSTS)["positions"] == 3750 and says(red.NOTHING, red.PAYS, red.PAYS, red.PAYS) is None
    doc = times()
    doc["sizes"]["1024"] = {"failed": "OutOfMemoryError"}
    got = read(t=doc)["times"]
    assert got["it pays from"] == {"positions": 2048, "below": "1024: NOT READ: OutOfMemoryError"}
    doc["sizes"]["2048"]["counts"]["E"] = counts("C", 192)
    got = read(t=doc)["times"]
    assert "do not show its route" in got["sizes"]["2048"]["verdict"] and got["it pays from"]["positions"] == 3750 and "NOT READ" in got["it pays from"]["below"]


def test_short_micro_batches_without_padding_are_no_answer(read):
    doc = times()
    doc["sizes"]["512"]["padding"][2] = 0
    got = read(t=doc)["times"]
    assert "no mask to leave out" in got["sizes"]["512"]["verdict"] and "saves_ms" not in got["sizes"]["512"] and got["it pays from"] == {"positions": 1024, "below": "512: " + got["sizes"]["512"]["verdict"]}


def test_nothing_is_set_beside_the_forecast_on_a_slow_card_or_without_a_profile(read):
    assert "clock was 2400" in read(log=LOG.replace("2850", "2400"))["times"]["beside what was expected"]
    assert "clock was None" in read(log="no log")["times"]["beside what was expected"]
    doc = times()
    doc["profiles"]["A"] = {"failed": "no time was left for it"}
    assert read(t=doc)["times"]["beside what was expected"]["frozen products, today and decoded once"]["measured"] == [None, 770]


def test_the_plan_says_what_the_program_does():
    flat, changed, second = (re.sub(r"\s+", " ", (ROOT / "bench/dnm" / name).read_text(encoding="utf-8")) for name in (red.PLAN, red.AMENDED, red.SECOND))
    percent = lambda x: f"{x:.0%}".replace("%", " %")  # noqa: E731
    for value in (f"the loss of one update, against A's | within 3 % | within {percent(red.ALIKE)}", f"against A's | no bar | within {percent(red.ALIKE_MEAN)}", f"fewer than {red.JUDGED} updates", f"more than {percent(red.NEAR)} of the loss away",
                  f"{B.W.LIMIT_S['dnm gradients']:,} s for the gradients", f"{B.W.LIMIT_S['dnm times']:,} s for the times", f"less than {B.NEEDS_S:,} s", f"same {red.UPDATES * red.BLOCKS} updates"):
        assert value in changed, value
    assert red.AS_FAR == 2 and "more than twice A's" in changed
    for value in (f"{red.CYCLES} cycles", f"{red.WARM} cycles", f"at least {red.ENOUGH}", f"Up to {red.MORE} more", f"{red.FOREIGN:g} cores", f"{red.SHARE:.0%}".replace("%", " %"), f"{red.X.WHOLE}", f"{red.X.FEW:g} times", f"{red.NEAR}", f"{red.CLOCK_MHZ:,} MHz",
                  *(f"`{o}`" for o in ("ABDC", "BCAD", "CDBA", "DACB")), *(f"{s:,}" for s in red.SIZES), B.TORCH):
        assert value in flat, value
    for value in (*(f"`{o}`" for o in red.ORDERS), f"expert {red.ODD[1]} of layer {red.ODD[0]}", f"taken {red.AGAIN} times", f"{red.OTHERS} other pairs", f"at least {red.PAIRS_READ} pairs", f"{red.FAR_OFF} times as far", f"between {red.SAME[0]} and {red.SAME[1]}",
                  f"more than {red.NONE}", f"{B.W.LIMIT_S['dnm expert']} s", *(f"`{v}`" for v in (red.ROUNDING, red.ELSEWHERE, red.NO_MATTER)), *(f"{x:,}" for pair in red.EXPECTED.values() for x in pair)):
        assert value in second, value
    for name, commit in json.loads((ROOT / "bench/wholeruns/whole_commits.json").read_text(encoding="utf-8")).items():
        assert commit in flat, name
    assert red.SETTINGS == json.loads((ROOT / "bench/wholeruns/whole_exact.json").read_text(encoding="utf-8"))["settings"]


# -- the box --------------------------------------------------------------------------------------------------------------------------------------------------------
CARD = """
import json, os, sys, shutil, time
a = sys.argv[1:]
get = lambda k: a[a.index(k) + 1]
with open(os.environ["FAKE_LOG"], "a") as fh:
    fh.write(json.dumps(["dnm", a[0], get("--rows")[-14:], os.environ.get("CUBLAS_WORKSPACE_CONFIG"), os.environ.get("OMP_NUM_THREADS"), os.environ["HF_HOME"], float(get("--until")) - time.time()]) + "\\n")
if os.environ.get("FAKE_FAILS") == a[0]:
    sys.exit(1)
for name in {"gradients": ("gradients", "losses")}.get(a[0], (a[0],)):
    shutil.copy(os.environ["FAKE_CHECK"] + f"/dnm-{name}.json", get("--out"))
sys.exit(os.environ.get("FAKE_FAILS") == a[0] + " late")
"""


@pytest.fixture()
def ours(box, tmp_path, monkeypatch):
    """The box program's own process, with this lane's two in the place of the card's."""
    (box.kit / "bench/dnm").mkdir()
    (box.kit / "bench/dnm/dnm_card.py").write_text(CARD, encoding="utf-8")
    made = tmp_path / "made"
    made.mkdir()
    (made / "dnm-gradients.json").write_text(json.dumps(gradients()), encoding="utf-8")
    (made / "dnm-times.json").write_text(json.dumps(times()), encoding="utf-8")
    (made / "dnm-losses.json").write_text(json.dumps(exact()), encoding="utf-8")
    (made / "dnm-expert.json").write_text(json.dumps(expert()), encoding="utf-8")
    monkeypatch.setenv("FAKE_CHECK", str(made))
    monkeypatch.setattr(B, "WATCH", [sys.executable, "-c", "print('2850, 60, 500.0')"])
    return box


def logged():
    return [json.loads(line) for line in Path(os.environ["FAKE_LOG"]).read_text(encoding="utf-8").splitlines() if line.startswith('["dnm"')]


def test_the_box_takes_the_gradients_the_times_and_last_the_one_expert(ours, capsys):
    ours.until = time.monotonic() + 3600
    assert B.run(ours) == 0
    assert ours.steps == ["install-e4b", "packages-e4b", "proof", "data", "rows", "load-e4b", "gradients", "times", "expert"] and ours.installed() == ["e4b"]
    gate, clock, one = logged()
    assert one[1:4] == ["expert", "rows-480.jsonl", ":4096:8"] and 300 < one[6] < 420
    assert gate[1:4] == ["gradients", "rows-480.jsonl", ":4096:8"] and clock[1:3] == ["times", "rows-480.jsonl"] and clock[3] is None and gate[5] == clock[5]
    assert 1100 < gate[6] < 1200 and 1400 < clock[6] < 1500
    assert clock[4] is None                                # the training script's own threads, as in the whole runs' trials
    assert (ours.receipts / "begun.json").is_file() and json.loads((ours.receipts / "dnm_reading.json").read_text(encoding="utf-8"))["times"]["read"] == 16
    assert "VERDICT the gradients: B AS NEAR AS A" in capsys.readouterr().out and "2850" in (ours.receipts / "gpuclk.txt").read_text(encoding="utf-8")


def test_the_losses_in_fp32_leave_the_times_their_time(ours):
    ours.until = time.monotonic() + 2000
    assert B.run(ours) == 0 and 300 < logged()[0][6] < 500


@pytest.mark.parametrize("which", ["gradients", "times", "expert"])
def test_what_one_process_loses_the_other_keeps(ours, monkeypatch, which):
    monkeypatch.setenv("FAKE_FAILS", which)
    assert B.run(ours) == B.B.STOPPED and [x[1] for x in logged()] == ["gradients", "times", "expert"]
    got = json.loads((ours.receipts / "dnm_reading.json").read_text(encoding="utf-8"))
    assert list(json.loads((ours.receipts / "failed.json").read_text(encoding="utf-8"))) == [which]
    if which == "gradients":
        assert got["gradients"]["verdict"] == red.UNREAD and not any("saves_ms" in r for r in got["times"]["changes"].values())
    elif which == "times":
        assert got["times"]["verdict"] == red.UNREAD and got["gradients"]["verdict"] == "READ"
    else:
        assert got["one expert"]["verdict"] == red.UNREAD and "expert" in got["one expert"]["why"][0] and verdicts(got) == dict.fromkeys(red.CHANGES, red.PAYS)


def test_a_finished_receipt_outlives_a_late_failure(ours, monkeypatch):
    monkeypatch.setenv("FAKE_FAILS", "gradients late")
    assert B.run(ours) == B.B.STOPPED and list(json.loads((ours.receipts / "failed.json").read_text(encoding="utf-8"))) == ["gradients"]
    got = json.loads((ours.receipts / "dnm_reading.json").read_text(encoding="utf-8"))
    assert got["gradients"]["verdict"] == "READ" and got["times"]["changes"]["decoding once"]["verdict"] == red.PAYS


def test_a_reading_that_fails_leaves_the_receipts_and_says_so(ours, monkeypatch, capsys):
    monkeypatch.setattr(red, "reading", lambda folder: {}["a fault of the reader"])
    assert B.run(ours) == B.B.STOPPED and "the reading itself failed, KeyError" in capsys.readouterr().out
    assert (ours.receipts / "dnm-times.json").is_file() and list(json.loads((ours.receipts / "failed.json").read_text(encoding="utf-8"))) == ["reading"]


def test_another_torch_is_refused_before_anything_is_begun(ours):
    ours.torch("e4b", whole.TORCH.replace("2.14.1", "2.13.0"))
    with pytest.raises(B.B.Stop, match="2.13.0") as e:
        B.run(ours)
    assert e.value.code == B.B.NOT_INSTALLED and not (ours.receipts / "begun.json").exists()


def test_what_the_box_refuses(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(red, "OPEN", ("the issue",))
    assert B.main(["--work", str(tmp_path / "a")]) == B.B.REFUSED and "not finished: the issue" in capsys.readouterr().out and not (tmp_path / "a").exists()
    monkeypatch.setattr(red, "OPEN", ())
    assert B.main(["--work", str(tmp_path / "a"), "--hours", "0.9"]) == B.B.REFUSED and "1.00 are the least" in capsys.readouterr().out
    monkeypatch.setattr(B.C, "Net", lambda: type("N", (), {"__enter__": lambda s: whole.Net(), "__exit__": lambda *a: None})())

    def low(*a, **k):
        raise B.B.Refusal("disk")
    monkeypatch.setattr(B.B, "floors", low)
    assert B.main(["--work", str(tmp_path / "b")]) == B.B.REFUSED and "BOX REFUSED: disk" in capsys.readouterr().out and not (tmp_path / "b/receipts/begun.json").exists()
    monkeypatch.setattr(B.B, "floors", lambda *a, **k: {})
    monkeypatch.setattr(B, "run", lambda box: (_ for _ in ()).throw(B.B.Stop("no more time", B.B.OUT_OF_TIME)))
    assert B.main(["--work", str(tmp_path / "c")]) == 12 and json.loads((tmp_path / "c/receipts/stopped.json").read_text(encoding="utf-8"))["code"] == 12


# -- there and back -------------------------------------------------------------------------------------------------------------------------------------------------
DRIVE = (ROOT / "bench/dnm/dnm_drive.sh").read_text(encoding="utf-8")
KIT = re.search(r'^KIT="([^"]+)"', DRIVE, re.M)[1].split()
FAKE_BOX = """import sys
from pathlib import Path
a = sys.argv[1:]; w = Path(a[a.index("--work") + 1])
for name in ("receipts/begun.json", "receipts/dnm_reading.json", "receipts/dnm-profile-A.json", "receipts/gpuclk.txt", "env/lib/pip.json", "data/items.json"):
    (w / name).parent.mkdir(parents=True, exist_ok=True); (w / name).write_text("{}")
print("hours", a[a.index("--hours") + 1])
sys.exit(DO)
"""


@pytest.fixture()
def drive(tmp_path):
    if not (shutil.which("bash") and shutil.which("git")):
        pytest.skip("needs bash and git")
    repo, bin = tmp_path / "repo", tmp_path / "bin"
    for name in KIT:
        src = ROOT / name
        assert src.exists(), name
        if src.is_file():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text("", encoding="utf-8")
    for name in ("bench/fullpass/fullpass_files.py", "bench/common/drive_tail.sh", "bench/dnm/dnm_drive.sh", "bench/dnm/dnm_start.sh", "bench/wholeruns/whole_sides.py"):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, repo / name)
    bin.mkdir()
    (bin / "ssh").write_text('#!/bin/bash\nfor last; do :; done\n[ -z "${SSH_FAILS:-}" ] || [[ "$last" != *$SSH_FAILS* ]] || exit 255\nexec bash -c "$last"\n', encoding="utf-8")
    (bin / "ssh").chmod(0o755)

    def go(*args, do=0, left=3600, fails=""):
        (repo / "bench/dnm/dnm_box.py").write_text(FAKE_BOX.replace("DO", repr(do)), encoding="utf-8")
        for argv in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", "commit", "-q", "--allow-empty", "-m", "x"]):
            subprocess.run(["git", *argv], cwd=repo, check=True)
        env = {**{k: v for k, v in os.environ.items() if not k.startswith(("E4B_RENT_", "GIT_"))}, "PATH": f"{bin}{os.pathsep}{os.environ['PATH']}", "E4B_RENT_SSH_HOST": "box", "E4B_RENT_SSH_PORT": "22", "E4B_RENT_SSH_OPTS": "-o Batch=yes",
               "E4B_RENT_RUN_DIR": str(tmp_path / "home"), "E4B_RENT_RUN_ID": "dnm-1", "E4B_RENT_DEADLINE_EPOCH": str(int(time.time()) + 300 + left), "DNM_BOX_FOLDER": str(tmp_path / "box"), "DNM_POLL_S": "1", "SSH_FAILS": fails}
        got = subprocess.run(["bash", str(repo / "bench/dnm/dnm_drive.sh"), *args], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=60)
        return got.returncode, got.stdout + got.stderr, tmp_path / "home/dnm"
    return go


def test_the_receipts_come_home_and_nothing_else(drive):
    rc, said, home = drive()
    assert rc == 0 and 0.98 < float(re.search(r"hours ([\d.]+)", said)[1]) <= 1.0, said
    files = {str(p.relative_to(home)) for p in home.rglob("*") if p.is_file()}
    nonce = next(home.glob("DNM_EXIT_CODE.*")).suffix
    assert files == {"KIT_COMMIT", "box.txt", "start.txt", f"DNM_EXIT_CODE{nonce}", f"DNM_SUCCESS{nonce}", f"DNM_DONE{nonce}", *(f"box/receipts/{n}" for n in ("begun.json", "dnm_reading.json", "dnm-profile-A.json", "gpuclk.txt"))}


@pytest.mark.parametrize(("do", "code"), [(10, 10), (11, 11), (12, 12), (1, 1), (9, 26)])
def test_the_boxs_own_code_comes_through(drive, do, code):
    rc, said, home = drive(do=do)
    assert rc == code and not list(home.glob("DNM_SUCCESS.*")), said


@pytest.mark.parametrize(("part", "code"), [("mkdir", 20), ("nohup", 21), ("find .", 22)])
def test_a_box_that_cannot_be_reached_has_a_code_of_its_own(drive, part, code):
    rc, said, _ = drive(fails=part)
    assert rc == code, said


def test_an_argument_is_refused(drive):
    assert drive("exact")[0] == 78


def test_the_kit_has_everything_that_its_programs_import(tmp_path):
    pytest.importorskip("torch")
    for name in KIT:
        (shutil.copytree if (ROOT / name).is_dir() else lambda a, b: (b.parent.mkdir(parents=True, exist_ok=True), shutil.copy(a, b)))(ROOT / name, tmp_path / name)
    code = f"import sys; sys.path[:] = [{str(tmp_path / 'bench/dnm')!r}] + [p for p in sys.path if p not in ('', {str(ROOT)!r})]; import dnm_box, dnm_card; dnm_card.T.harness(); import grad_gate; print([m for m, x in sys.modules.items() if m.startswith('bench') and {str(ROOT)!r} in str(getattr(x, '__file__', ''))])"
    got = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"}, capture_output=True, text=True, timeout=120)
    assert got.returncode == 0 and got.stdout.strip().endswith("[]"), got.stdout + got.stderr


def test_a_copy_of_the_made_up_receipts_is_clean():
    assert copy.deepcopy(gradients()) == gradients() and red.gradients(gradients())["verdict"] == "READ"
