# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 8, without a card: trainings by e4b's own trainer with one or two micro-batches a step, with test_dnm_card.py's tiny model and stand-ins, the reading of made-up
receipts with one fault at a time, and the box program. What a card learns or needs for it, no test shows."""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench" / "dnm"), str(ROOT / "bench" / "wholeruns")]
import dnm_full_box as B  # noqa: E402
import dnm_full_reduce as red  # noqa: E402
import test_dnm_kit as kit  # noqa: E402
import test_dnm_whole as whole  # noqa: E402

box, drive, LANE = kit.box, kit.drive, red.red
torch = pytest.importorskip("torch")
small = pytest.importorskip("test_dnm_card")
_cpu, checkpoint, card, rows = small._cpu, small.checkpoint, small.card, small.rows
SIDE = red.SIDES


@pytest.fixture()
def trained(card, checkpoint, rows, monkeypatch):
    for key, value in (("MODEL", str(checkpoint)), ("R", "4"), ("ALPHA", "8"), ("LR", "0.002")):
        monkeypatch.setitem(red.loop.COMMON, key, value)
    for name, value in (("ROWS", 300), ("HELD_ROWS", 20), ("ALMOST", 0.1), ("SIDES", {"today": red.Side("A", 64, 96, 2, 8, 4), "two": red.Side("Q", 256, 96, 2, 7, 4), "one": red.Side("Q", 512, 192, 1, 7, 4)})):
        monkeypatch.setattr(red, name, value)
    monkeypatch.setattr(red.whole, "ROWS", 300)

    def go(name):
        with monkeypatch.context() as mine:
            for k, v in red.environment(name, card / "out" / name).items():
                mine.setenv(k, v)
            mine.setattr(sys, "argv", ["dnm_full_card.py", name])
            spec = whole.importlib.util.spec_from_file_location("experts4bit_qlora._full_train", ROOT / "experts4bit_qlora/train.py")
            T = whole.importlib.util.module_from_spec(spec)
            spec.loader.exec_module(T)

            def encode(tok, split):
                first, last = (int(x or 0) for x in re.fullmatch(r"train\[(\d*):(\d+)\]", split).groups())
                return (rows * (1 + last // len(rows)))[first:last]
            T.DEVICE, T.encode_alpaca = "cpu", encode
            whole.C.run(name, card, T, red)
        doc = json.loads((card / f"loop-{name}.json").read_text(encoding="utf-8"))
        assert doc["e4b"]["of_the_kit"] is True
        return {**doc, "e4b": {"of_the_kit": False}}
    return go


def test_the_three_sides_train_as_their_names_say(trained):
    docs = {side: trained(f"{side}-0") for side in SIDE}
    assert {side: red.wrong(d, f"{side}-0") for side, d in docs.items()} == dict.fromkeys(SIDE, [])
    assert [len(d["batches"]) for d in docs.values()] == [16, 14, 7] and [len(d["held_out"]) for d in docs.values()] == [4, 3, 3] and len({d["held_out"][0] for d in docs.values()}) == 1
    assert max(map(red.loop.positions, docs["one"]["batches"])) > 96 >= max(map(red.loop.positions, docs["two"]["batches"])) and docs["one"]["budget"] == 192
    assert docs["today"]["switches"] == {"SORT_ROWS": "64"} and docs["one"]["switches"] == {**red.pad.ARMS["Q"][0], "SORT_ROWS": "512"}
    assert all(red.wrong(docs[a], f"{b}-0") for a in SIDE for b in SIDE if a != b)
    assert all(set(d["adapter_calls"]) >= {"loop", "padded"} and "loop" in d["routes"] for d in docs.values())


# -- the reading ------------------------------------------------------------------------------------------------------------------------------------------------
SHAPE = {"today": ([25, 152, 1900], 3800), "two": ([39, 101, 3000], 2100), "one": ([78, 105, 6200], 1800)}


def made(name, by=0.0):
    """The receipt of a clean run: 4,000 rows but for a last micro-batch."""
    seed, side = red.RUNS[name]
    s, (shape, ms) = SIDE[side], SHAPE[side]
    batches, passes = [shape] * (s.steps * s.accum), LANE.LAYERS * s.steps * s.accum
    away, new = 2 * LANE.LAYERS * sum(r * w - t for r, w, t in batches), s.arm == "Q"
    long, pads = 2 * passes * new, 2 * passes * (not new)
    return {"e4b": {"of_the_kit": False}, "switches": {**red.pad.ARMS[s.arm][0], "SORT_ROWS": str(s.sort_rows)}, "steps": [{"loss": 1.5 - 0.005 * i, "step_wall_ms": ms + seed} for i in range(s.steps)], "budget": s.budget,
            "held_out": [2.4, *[1.05] * (len(red.looks(s)) - 2), (1.0 + 0.001 * seed) * (1 + by)], "held_out_rows": red.HELD_ROWS, "held_out_split": "train[4000:4192]", "batches": batches, "adapter": {"tensors": 576, "not finite": 0, "never trained": 0}, "peak": 25e9, "reserved": 30e9, "alloc_retries": seed, "adapter_calls": {"loop": 20 if side == "one" else 0, "padded": 80},
            "calls": {"masked": pads, "unmasked": 2 * passes - pads}, "routes": {"decoded_fwd": long, "decoded_dgrad": long, "kernel": 2 * passes - long, "dense": 0, "loop": 0, "calls": 2 * passes, "left_out": away if new else 0}}


def clean(*by):
    by = by or (0.003, -0.003, 0.002, 0.0, -0.002)
    return {name: made(name, by[seed] if side == "one" else 0.0) for name, (seed, side) in red.RUNS.items()}


def test_clean_runs_say_what_is_learned_and_how_much_sooner():
    got = red.judge(clean())
    assert got["verdict"] == red.GOOD and not got["why"] and {k: (p["seeds"], p["time"]) for k, p in got["pairs"].items()} == dict.fromkeys(red.PAIRS, (5, LANE.PAYS))
    assert got["pairs"]["one against today"]["share"][0] == pytest.approx(1 - 51 * 1.802 / 3978 * 4000 / (80 * 3.802), abs=0.001) and got["pairs"]["one against two"]["share"][0] == pytest.approx(1 / 7, abs=0.001)
    assert got["sides"]["one"]["tokens a micro-batch"] == 6200 and {k: v["rows"] for k, v in got["sides"].items()} == {"today": 4000, "two": 3978, "one": 3978}
    assert {k: (v["adapter calls one by one"], v["allocation retries"], v["reserved_gb"]) for k, v in got["sides"].items()} == {"today": (0, 4, 30), "two": (0, 4, 30), "one": (0.2, 4, 30)}
    for by, verdict in (((0.009,) * 4 + (0.0091,), red.GOOD), ((0.012,) * 4 + (0.0121,), red.HIGHER), ((0.02, -0.02) * 2 + (0,), red.UNCLEAR), ((-0.02,) * 4 + (-0.021,), red.GOOD)):
        assert red.judge(clean(*by))["verdict"] == verdict, by


def test_a_bigger_micro_batch_that_is_no_faster_is_said_to_be_none():
    docs = clean()
    for name, d in docs.items():
        if red.RUNS[name][1] == "one":
            d["steps"] = [{**s, "step_wall_ms": 2095 + i % 5} for i, s in enumerate(d["steps"])]
    got = red.judge(docs)
    assert got["pairs"]["one against today"]["time"] == LANE.PAYS and got["pairs"]["one against two"]["time"] != LANE.PAYS and got["verdict"] == red.GOOD


FAULTS = {"no receipt": lambda d: d.clear(), "it stopped": lambda d: d.update(failed="exit code 1"), "the other sorting": lambda d: d["switches"].update(SORT_ROWS="128"), "a step too few": lambda d: d["steps"].pop(), "a loss that is none": lambda d: d["steps"][3].update(loss=float("nan")),
          "a held-out loss too few": lambda d: d["held_out"].pop(1), "a smaller budget": lambda d: d.update(budget=2048), "a micro-batch too few": lambda d: d["batches"].pop()}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_run_with_a_fault_is_named_and_counts_in_no_pair(fault):
    for name in ("today-3", "one-3", "two-3"):
        docs = clean()
        FAULTS[fault](docs[name])
        got = red.judge(docs)
        breaks = name == "one-3" and fault in ("it stopped", "a loss that is none")
        assert got["verdict"] == (red.BREAKS if breaks else red.GOOD) and got["why"][0].startswith(f"{name}: "), got
        assert {k: p["seeds"] for k, p in got["pairs"].items()} == {k: 5 - (red.RUNS[name][1] in p) for k, p in red.PAIRS.items()}
        FAULTS[fault](docs["today-0"])
        assert red.judge(docs)["verdict"] == (red.BREAKS if breaks else red.UNREAD if name != "two-3" else red.GOOD)


def test_a_run_that_ends_before_its_first_micro_batch_says_nothing_about_its_settings():
    docs = clean()
    docs["one-2"].update(failed="HTTPError: 503", steps=[], held_out=[], batches=[])
    assert red.judge(docs)["verdict"] == red.GOOD and red.judge(docs)["why"] == ["one-2: HTTPError: 503"]


def test_a_budget_that_does_not_fit_is_said_first(tmp_path):
    docs = clean()
    docs["two-0"].clear()
    for seed in (2, 4):
        docs[f"one-{seed}"].update(budget=4096)
    got = red.judge(docs)
    assert got["verdict"] == red.UNREAD and got["why"][0].startswith("one-2: it ended with 4096 tokens a micro-batch") and len(got["why"]) == 3
    assert got["pairs"]["one against today"] == {"seeds": 3, "time": red.UNREAD}


def test_a_training_that_learns_nothing_shows_nothing():
    docs = clean()
    docs["today-2"]["held_out"][0] = docs["today-2"]["held_out"][-1]
    assert red.judge(docs)["verdict"] == red.UNCLEAR


def test_the_runs_take_turns_and_are_the_trainers_own_variables():
    assert len(red.RUNS) == 15 and [n.split("-")[0] for n in list(red.RUNS)[::3]] == ["today", "two", "one", "today", "two"]
    a, b, c = (red.environment(f"{side}-4", "/x") for side in ("today", "two", "one"))
    assert {k for k in c if b[k] != c[k]} == {"TOKEN_BUDGET", "GRAD_ACCUM", "SORT_ROWS"} and {k for k in b if a.get(k) != b[k]} == {*red.pad.ARMS["Q"][0], "SORT_ROWS", "STEPS", "EVAL_EVERY"} and a["SEED"] == "4"
    assert (a["TOKEN_BUDGET"], a["GRAD_ACCUM"], a["SORT_ROWS"]) == ("4096", "2", "64") and [red.looks(s) for s in SIDE.values()] == [[0, 40, 80, 80], [0, 26, 51], [0, 26, 51]]
    assert SIDE["one"].budget * SIDE["one"].accum == SIDE["two"].budget * SIDE["two"].accum and SIDE["one"].sort_rows / SIDE["one"].budget == SIDE["two"].sort_rows / SIDE["two"].budget


def test_a_reading_without_any_receipt_is_a_reading(tmp_path, capsys):
    assert red.main(["score", str(tmp_path)]) == 0 and capsys.readouterr().out.startswith("VERDICT held-out loss NOT READ (today-0: no receipt); time of one against today NOT READ;")


def test_the_plan_says_what_the_program_does():
    text = " ".join((ROOT / "bench/dnm" / red.PLAN).read_text(encoding="utf-8").split())
    percent = lambda x: f"{x:.0%}".replace("%", " %")  # noqa: E731
    row = lambda what, f: f"| {what} | " + " | ".join(f"{f(s):,}" for s in SIDE.values()) + " |"  # noqa: E731
    for said in (row("`TOKEN_BUDGET`", lambda s: s.budget), row("`GRAD_ACCUM`", lambda s: s.accum), row("`SORT_ROWS`", lambda s: s.sort_rows), row("steps", lambda s: s.steps), "Five seeds, 0 to 4", f"`N_TRAIN={red.ROWS}`", f"on the {red.HELD_ROWS} rows behind",
                 f"step {SIDE['today'].every} of {SIDE['today'].steps}, or {SIDE['one'].every} of {SIDE['one'].steps}", f"at {percent(red.WORSE_BY)} or below", f"fewer than {red.LEAST} seeds", f"on {percent(red.ALMOST)} of the rows", f"by {percent(LANE.ALIKE_MEAN)} or less",
                 f"at {percent(LANE.SHARE)} of the time", f"At most {B.MOST_S} s a run", f"less than {B.LEAST_S} s left", f"less than {B.NEEDS_S:,} s left", *(f"`{v}`" for v in (red.GOOD, red.HIGHER, red.BREAKS, red.UNCLEAR, red.UNREAD, LANE.PAYS)), *(f"`{k}={v}`" for k, v in red.pad.ARMS["Q"][0].items())):
        assert said in text, said
    for name, commit in json.loads(B.COMMITS.read_text(encoding="utf-8")).items():
        assert f"{name} `{commit}`" in text
    assert not red.OPEN


# -- the box ----------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture()
def ours(box, tmp_path, monkeypatch):
    monkeypatch.setattr(B.L, "ALPACA", "print(52002)")
    (box.kit / "bench/dnm").mkdir()
    (box.kit / "bench/dnm/dnm_full_card.py").write_text(whole.PROGRAM.replace('"E4B_TRAIN_PAD_EXPERTS"', '"TOKEN_BUDGET"'), encoding="utf-8")
    (made_ := tmp_path / "made").mkdir()
    for name, doc in clean().items():
        (made_ / f"loop-{name}.json").write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setenv("FAKE_CHECK", str(made_))
    monkeypatch.setattr(B.K, "WATCH", [sys.executable, "-c", "print('2850, 60, 500.0')"])
    monkeypatch.setitem(B.L.W.LIMIT_S, "dnm loop", B.MOST_S)
    box.until = time.monotonic() + 9000
    return box


def test_the_box_trains_every_seed_with_every_side(ours, capsys):
    assert B.run(ours) == 0 and B.door is B.P.door
    seen = whole.logged()
    assert list(seen) == list(red.RUNS) and [x["TOKEN_BUDGET"] for x in seen.values()][:4] == ["4096", "4096", "8192", "4096"] and seen["one-3"]["STEPS"] == "51" and B.L.W.LIMIT_S["dnm loop"] == B.MOST_S
    assert "VERDICT held-out loss AS GOOD (-0.00%" in capsys.readouterr().out and (ours.receipts / "dnm_full_reading.json").is_file()


def test_the_way_there_and_back_takes_this_program(drive, tmp_path):
    drive("full")
    assert "dnm_full_box.py" in (tmp_path / "home/dnm/box.txt").read_text(encoding="utf-8")
