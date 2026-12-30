# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 10, without a card: dnm_pad_card.py's turns and pairs with this plan's arms on test_dnm_card.py's tiny model, the reading of made-up receipts, and the box program.
What test_dnm_pad.py shows of the shared parts is not shown again. What buckets save on a card, no test shows."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench" / "dnm"), str(ROOT / "bench" / "wholeruns")]
import dnm_bucket_box as B  # noqa: E402
import dnm_bucket_reduce as red  # noqa: E402
import dnm_pad_reduce as earlier  # noqa: E402
import test_dnm_kit as kit  # noqa: E402

box, drive = kit.box, kit.drive
LANE, pad = red.red, red.pad
torch = pytest.importorskip("torch")
small = pytest.importorskip("test_dnm_card")
padded = pytest.importorskip("test_dnm_pad")
import dnm_bucket_card as N  # noqa: E402

C = N.C
_cpu, checkpoint, card, rows = small._cpu, small.checkpoint, small.card, padded.rows
CLEAN = {"P": LANE.NEAR_ENOUGH, "C": LANE.NEAR_ENOUGH}


@pytest.fixture()
def tiny(card, checkpoint, monkeypatch):
    for key, value in (("MODEL", str(checkpoint)), ("R", "4"), ("ALPHA", "8")):
        monkeypatch.setitem(red.loop.COMMON, key, value)
    monkeypatch.setattr(red, "BUDGET", {red.FULL: 96, red.USUAL: 72})
    for name, value in (("GROUPS", {red.USUAL: 6, red.FULL: 6}), ("LEAST", 6), ("PROFILED", {red.USUAL: "", red.FULL: ""}), ("LAYERS", 2)):
        monkeypatch.setattr(pad, name, value)
    for name in (*padded.STARTED, "NF4_QLORA_PAD_BUCKETS"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    return card


def through(argv, T, monkeypatch):
    """The card's program from its own door, with this trainer."""
    with mock.patch.dict(sys.modules, {"experts4bit_qlora.train": T}), mock.patch.object(C.signal, "signal"), mock.patch.object(C.W, "kit_last"):
        import experts4bit_qlora
        monkeypatch.setattr(experts4bit_qlora, "train", T, raising=False)
        assert N.main(argv) == 0


@pytest.mark.parametrize("short", list(pad.SHORT))
def test_the_steps_take_turns_and_only_the_arms_with_buckets_have_them(tiny, rows, monkeypatch, short):
    name = pad.SHORT[short]
    with monkeypatch.context() as mine:
        for k, v in red.environment(name, tiny / "out" / short).items():
            mine.setenv(k, v)
        mine.setattr(sys, "argv", ["dnm_bucket_card.py"])
        spec = importlib.util.spec_from_file_location("experts4bit_qlora._train_by_buckets", ROOT / "experts4bit_qlora/train.py")
        T = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(T)
        T.DEVICE, T.encode_alpaca = "cpu", lambda tok, split: rows[:300] if split.startswith("train[:") else rows[300:]
        through([f"turns-{short}", "--out", str(tiny)], T, mine)
    doc = padded.receipt(tiny, f"turns-{short}.json")
    got = pad.times(name, doc, CLEAN)
    assert got["verdict"] == "READ" and got["groups"] == 6 and got["cycles"] == 12 and not got["not counted"], got
    assert all(v["verdict"] != LANE.UNREAD for v in got["changes"].values()), got["changes"]
    way = got["adapters' way"]
    assert all(way[a]["padded"] and not way[a]["padded_bucketed"] for a in "AQ") and all(way[a]["padded_bucketed"] and not way[a]["padded"] for a in "PC") and len({sum(w.values()) for w in way.values()}) == 1
    assert max(r * w for g in doc["groups"] for r, w, _ in g) <= red.BUDGET[name] and got["losses beside A's"]["P"]["furthest"] < 1e-3
    assert C.red is earlier and set(earlier.ARMS) == set("ACPQ") and "NF4_QLORA_PAD_BUCKETS" not in {k for env, *_ in earlier.ARMS.values() for k in env}          # Amendment 5's own plan is as it was


def test_the_experts_with_buckets_are_as_near_to_fp32(tiny, rows, monkeypatch):
    import experts4bit_qlora.train as T
    monkeypatch.setattr(T, "encode_alpaca", lambda tok, split: rows)
    usual = C.R.SETTINGS["micro_tokens"]
    through(["pairs", "--out", str(tiny)], T, monkeypatch)
    doc = padded.receipt(tiny, "dnm-pad-pairs.json")
    got = pad.gradients(doc)
    assert got["verdict"] == "READ" and {a: r["verdict"] for a, r in got["arms"].items()} == CLEAN, got
    assert max(b["positions"] for p in doc["pairs"] for b in p["batches"]) <= 72 and len(doc["pairs"]) == pad.PAIRS and set(doc["counts"]) == {"A", "P", "C"}
    for arm, ways in (("P", {"adapters padded": 1}), ("C", {"adapters padded_bucketed": 0, "adapters padded": 2 * doc["layer_passes"]}), ("A", {"adapters padded_bucketed": 2 * doc["layer_passes"], "adapters padded": 0}), ("A", {"adapters loop": 1})):
        other = json.loads(json.dumps(doc))
        other["counts"][arm].update(ways)
        assert pad.gradients(other)["verdict"] == LANE.UNREAD and f"{arm}: its adapters went" in pad.pairs_unread(other)[0]          # an arm that went another way says nothing of its own
    assert C.R.SETTINGS["micro_tokens"] == usual != 72 and "NF4_QLORA_PAD_BUCKETS" not in C.os.environ


# -- the reading ------------------------------------------------------------------------------------------------------------------------------------------------
MS = {"A": 1000.0, "C": 600.0, "P": 850.0, "Q": 700.0}


def made(name=red.USUAL, **ms_):
    by, passes, plan, groups, steps = {**MS, **ms_}, LANE.LAYERS * pad.ACCUM, pad.plan(name), [], []
    for g in range(pad.WARM + pad.GROUPS[name]):
        groups.append([[20, 95, 1400 + g], [16, 120, 1300 - g]] if name == red.USUAL else [[25, 152, 1900 + 20 * g], [20, 190, 1800 - 10 * g]])
    for i, what in enumerate(plan[:-1]):
        a, g = what["arm"], groups[what["group"] or 0]
        (env, once, mask), out, each = pad.ARMS[a], pad.left_out(a), 4 * LANE.LAYERS
        long = each * sum((n if out else r * w) >= 2048 for r, w, n in g)
        single = 0 if "NF4_QLORA_PAD_BUCKETS" in env else each * 2 - long
        steps.append({"arm": a, "norm": 2.0, "alloc_retries": 0, "foreign": 1.0, "peak": 24e9 + 1e9 * bool(single), "loss": 1.5, "step_wall_ms": pad.ACCUM * (by[a] + 3 * (what["group"] or 0) + i % 3),
                      "path": {"loop": 0, "grouped_mm": 0, "padded": single, "padded_bucketed": each * 2 - single},
                      "counts": {"kernel": 2 * passes * (not once), "decoded_dgrad": 2 * passes * once, "decoded_fwd": 4 * passes * once, "dense": 0, "loop": 0, "masked": 2 * passes * mask, "unmasked": 2 * passes * (not mask),
                                 "padded calls": 2 * passes * out, "left out": 2 * LANE.LAYERS * (pad.places(g) - pad.tokens(g)) * out}})
    return {"loop": name, "e4b": {"of_the_kit": False}, "plan": plan, "empty": [], "steps": steps, "groups": groups, "span": [100.0, 200.0]}


def says(doc, near=CLEAN, name=red.USUAL):
    got = pad.times(name, doc, near)
    return {k: v["verdict"] for k, v in got["changes"].items()} or got["why"][0]


def test_a_clean_run_says_what_buckets_save():
    for name in (red.USUAL, red.FULL):
        got = pad.times(name, made(name), CLEAN)
        assert {k: v["verdict"] for k, v in got["changes"].items()} == dict.fromkeys(pad.CHANGES, LANE.PAYS), got
        assert [round(v["share"], 2) for v in got["changes"].values()] == pytest.approx([0.14, 0.15, 0.39, 0.29], abs=0.011) and got["peak_gb"]["C"] == 24.0 and got["peak_gb"]["Q"] == 25.0
    assert says(made(C=700.0))["buckets beside the three switches"] == LANE.NOTHING and says(made(C=730.0))["buckets beside the three switches"] == LANE.COSTS
    assert says(made(), {**CLEAN, "C": LANE.WORSE}) == {"buckets beside the three switches": "NO YES", "buckets with today's settings": LANE.PAYS, "all four": "NO YES", "the three switches": LANE.PAYS}


#: {what is wrong: (the arm, what its step then counts)}
FAULTS = {"no buckets where they were asked for": ("C", lambda p: p.update(padded=1, padded_bucketed=p["padded_bucketed"] - 1)), "buckets where none were asked for": ("Q", lambda p: p.update(padded=p["padded"] - 1, padded_bucketed=p["padded_bucketed"] + 1)),
          "a call too few": ("P", lambda p: p.update(padded_bucketed=p["padded_bucketed"] - 1))}


@pytest.mark.parametrize("fault", FAULTS)
def test_one_step_whose_adapters_went_another_way_takes_its_arms_answers(fault):
    arm, do = FAULTS[fault]
    for name in (red.USUAL, red.FULL):
        doc = made(name)
        do(padded.timed(doc, arm)[31]["path"])
        assert says(doc, name=name) == {k: LANE.UNREAD if arm in v else LANE.PAYS for k, v in pad.CHANGES.items()}
    doc = made()
    padded.timed(doc, "P")[3]["path"].update(loop=7, padded_bucketed=2 * 4 * LANE.LAYERS - 7)
    assert set(says(doc).values()) == {LANE.PAYS}          # a block of more than 2 GiB goes expert by expert in every arm


def test_the_runs_are_the_trainers_own_variables():
    for short, name in pad.SHORT.items():
        env = red.environment(name, "/x")
        assert env["TOKEN_BUDGET"] == short and env["LR"] == "0" and env["STEPS"] == str(len(pad.plan(name))) and env["E4B_TRAIN_PAD_EXPERTS"] == "0" and "NF4_QLORA_PAD_BUCKETS" not in env and "OFFLOAD_EXPERTS" not in env
    assert '("TOKEN_BUDGET", "2048"' in (ROOT / "experts4bit_qlora/train.py").read_text(encoding="utf-8")          # the trainer's own default
    source = Path(importlib.util.find_spec("nf4_qlora").origin).read_text(encoding="utf-8")
    assert f"_PAD_BUCKETS_AUTO_MIN_ROWS = {8 * red.loop.LONG}\n" in source and 'os.environ.get("NF4_QLORA_PAD_BUCKETS", "")' in source


def test_the_plan_says_what_the_program_does():
    text = " ".join((ROOT / "bench/dnm" / red.PLAN).read_text(encoding="utf-8").split())
    for said in (*(f"`{k}={v}`" for env, *_ in pad.ARMS.values() for k, v in env.items()), *(f"{p:,} places" for p in red.BUDGET.values()), f"{pad.GROUPS[red.USUAL]} groups", f"at least {pad.LEAST} groups", f"{pad.PAIRS} pairs", f"at least {LANE.PAIRS_LEAST}",
                 f"at {LANE.SHARE:.0%} of the time".replace("%", " %"), f"less than {B.NEEDS_S:,} s", f"less than {B.P.LEAST_S} s", *(f"{most:,} s" for _, most in B.PARTS.values()), *(f"`{v}`" for v in (LANE.PAYS, LANE.LITTLE, LANE.NOTHING, LANE.COSTS, LANE.UNREAD, "NO YES", LANE.NEAR_ENOUGH))):
        assert said in text, said
    for name, commit in json.loads(B.COMMITS.read_text(encoding="utf-8")).items():
        assert f"{name} `{commit}`" in text
    assert not red.OPEN and red.PLAN == pad.PLAN
    again = " ".join((ROOT / "bench/dnm/DNM-AMENDMENT-11.md").read_text(encoding="utf-8").split())
    assert f"may take {B.INSTALL_S} s" in again and f"keeps its {B.NEEDS_S:,}" in again


# -- the box ----------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture()
def ours(box, tmp_path, monkeypatch):
    monkeypatch.setattr(B.P.L, "ALPACA", "print(52002)")
    (box.kit / "bench/dnm").mkdir()
    (box.kit / "bench/dnm/dnm_bucket_card.py").write_text(padded.PROGRAM, encoding="utf-8")
    (made_ := tmp_path / "made").mkdir()
    for name, doc in (("turns-2048", made()), ("turns-4096", made(red.FULL)), ("dnm-pad-pairs", {"failed": "made up"})):
        (made_ / f"{name}.json").write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setenv("FAKE_CHECK", str(made_))
    monkeypatch.setattr(B.K, "WATCH", [sys.executable, "-c", "print('2850, 60, 500.0')"])
    monkeypatch.setitem(B.P.W.LIMIT_S, "dnm pad", 1500)
    box.until = time.monotonic() + 3600
    return box


def test_the_box_runs_its_three_parts(ours, capsys):
    assert B.run(ours) == 0 and B.door is B.P.door
    seen = padded.logged()
    assert list(seen) == list(B.PARTS) == ["turns-2048", "pairs", "turns-4096"] and [seen[n]["TOKEN_BUDGET"] for n in ("turns-2048", "turns-4096")] == ["2048", "4096"] and seen["turns-2048"]["LAYER_MAJOR"] is None
    assert re.search(r"VERDICT gradients: NOT READ \(made up\); 2,048 places: buckets beside the three switches NO YES \(100", capsys.readouterr().out) and (ours.receipts / "dnm_bucket_reading.json").is_file()


def test_the_way_there_and_back_takes_this_program(drive, tmp_path):
    drive("bucket")
    assert "dnm_bucket_box.py" in (tmp_path / "home/dnm/box.txt").read_text(encoding="utf-8")
