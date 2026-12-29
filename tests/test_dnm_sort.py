# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 7, without a card: trainings by e4b's own trainer that sort more rows at a time, with test_dnm_card.py's tiny model and stand-ins, the reading of made-up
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
import dnm_sort_box as B  # noqa: E402
import dnm_sort_reduce as red  # noqa: E402
import test_dnm_kit as kit  # noqa: E402
import test_dnm_whole as whole  # noqa: E402

box, drive, LANE = kit.box, kit.drive, red.red
torch = pytest.importorskip("torch")
small = pytest.importorskip("test_dnm_card")
_cpu, checkpoint, card, rows = small._cpu, small.checkpoint, small.card, small.rows


@pytest.fixture()
def trained(card, checkpoint, rows, monkeypatch):
    for key, value in (("MODEL", str(checkpoint)), ("TOKEN_BUDGET", "96"), ("R", "4"), ("ALPHA", "8"), ("LR", "0.002")):
        monkeypatch.setitem(red.loop.COMMON, key, value)
    for name, value in (("ROWS", 300), ("STEPS", {64: 12, 256: 8}), ("EVERY", {64: 6, 256: 3}), ("HELD_ROWS", 20), ("ALMOST", 0.1)):
        monkeypatch.setattr(red, name, value)
        if name == "ROWS":
            monkeypatch.setattr(red.whole, name, value)
    monkeypatch.setattr(red.loop, "BUDGET", 96)

    def go(name):
        with monkeypatch.context() as mine:
            for k, v in red.environment(name, card / "out" / name).items():
                mine.setenv(k, v)
            mine.setattr(sys, "argv", ["dnm_sort_card.py", name])
            spec = whole.importlib.util.spec_from_file_location("experts4bit_qlora._sort_train", ROOT / "experts4bit_qlora/train.py")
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


def test_a_training_sorts_as_its_name_says(trained):
    usual, more = trained("64-0"), trained("256-0")
    assert red.wrong(usual, "64-0") == [] == red.wrong(more, "256-0") and (len(usual["held_out"]), len(more["held_out"])) == (4, 4) == (len(red.looks(64)), len(red.looks(256)))
    assert usual["switches"] == {**red.pad.ARMS["Q"][0], "SORT_ROWS": "64"} and more["switches"]["SORT_ROWS"] == "256" and usual["held_out"][0] == more["held_out"][0]
    padding = [1 - sum(b[2] for b in d["batches"]) / sum(map(red.loop.positions, d["batches"])) for d in (usual, more)]
    assert padding[1] < padding[0] and usual["batches"] != more["batches"] and red.trained_on(usual) > 100
    assert red.wrong(usual, "256-0") and red.wrong(more, "64-0")


# -- the reading ------------------------------------------------------------------------------------------------------------------------------------------------
def made(name, by=0.0):
    """The receipt of a clean run: 4,000 rows but for a last micro-batch, by the usual sorting in more and by the other one in fewer micro-batches."""
    seed, n = red.RUNS[name]
    count = red.STEPS[n] * red.loop.ACCUM
    batches = [[25, 152, 1900]] * count if n == red.USUAL else [[39, 101, 3000]] * count
    passes, away = LANE.LAYERS * count, 2 * LANE.LAYERS * sum(r * w - t for r, w, t in batches)
    long = 2 * passes * (n == red.NEW)
    return {"e4b": {"of_the_kit": False}, "switches": {**red.pad.ARMS["Q"][0], "SORT_ROWS": str(n)}, "steps": [{"loss": 1.5 - 0.005 * i, "step_wall_ms": (1680 if n == red.USUAL else 2100) + seed} for i in range(red.STEPS[n])], "budget": red.loop.BUDGET,
            "held_out": [2.4, 1.3 if n == red.USUAL else 1.4, *[1.005] * (len(red.looks(n)) - 3), (1.0 + 0.001 * seed) * (1 + by)], "held_out_rows": red.HELD_ROWS, "held_out_split": "train[4000:4192]", "batches": batches, "adapter": {"tensors": 576, "not finite": 0, "never trained": 0}, "peak": 25e9,
            "calls": {"masked": 0, "unmasked": 2 * passes}, "routes": {"decoded_fwd": long, "decoded_dgrad": long, "kernel": 2 * passes - long, "dense": 0, "loop": 0, "calls": 2 * passes, "left_out": away}}


def clean(*by):
    by = by or (0.003, -0.003, 0.002, 0.0, 0.001, -0.002)
    return {name: made(name, by[seed] if n == red.NEW else 0.0) for name, (seed, n) in red.RUNS.items()}


def test_clean_runs_say_what_is_learned_and_how_much_sooner():
    got = red.judge(clean())
    assert got["verdict"] == red.GOOD and got["time"] == LANE.PAYS and got["seeds"] == 6 and not got["why"] and got["rows"] == {64: 4000, 256: 3978}
    assert got["share"] == pytest.approx(1 - 51 * 2.1 / 3978 * 4000 / (80 * 1.68), abs=0.001) and got["padding"] == {64: 0.5, 256: 0.238} and got["higher by, at the first look"][0] == pytest.approx(1.4 / 1.3 - 1, abs=1e-3)
    assert got["at its end from"] == {64: 1000, 256: 936} and got["after so many rows"][64][:3] == [[0, 2.4], [500, 1.3], [1000, 1.005]] and [len(x) for x in got["after so many rows"].values()] == [10, 10]
    for by, verdict in (((0.009,) * 5 + (0.0091,), red.GOOD), ((0.012,) * 5 + (0.0121,), red.HIGHER), ((0.02, -0.02) * 3, red.UNCLEAR), ((-0.02,) * 5 + (-0.021,), red.GOOD)):
        assert red.judge(clean(*by))["verdict"] == verdict, by


FAULTS = {"no receipt": lambda d: d.clear(), "it stopped": lambda d: d.update(failed="exit code 1"), "the other sorting": lambda d: d["switches"].update(SORT_ROWS="128"), "a step too few": lambda d: d["steps"].pop(), "a loss that is none": lambda d: d["steps"][3].update(loss=float("nan")),
          "a held-out loss too few": lambda d: d["held_out"].pop(1), "a smaller budget": lambda d: d.update(budget=2048), "rows left out": lambda d: d.update(batches=[[r - 3, w, n] for r, w, n in d["batches"]], routes={**d["routes"], "left_out": 2 * LANE.LAYERS * sum((r - 3) * w - n for r, w, n in d["batches"])})}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_run_with_a_fault_is_named_and_two_seeds_without_both_runs_are_too_many(fault):
    for name in ("64-3", "256-3"):
        docs = clean()
        FAULTS[fault](docs[name])
        got = red.judge(docs)
        breaks = name == "256-3" and fault in ("it stopped", "a loss that is none")
        assert got["verdict"] == (red.BREAKS if breaks else red.GOOD) and got["seeds"] == 5 and got["why"][0].startswith(f"{name}: "), got
        FAULTS[fault](docs["64-0"])
        assert red.judge(docs)["verdict"] == (red.BREAKS if breaks else red.UNREAD)


def test_a_run_that_ends_before_its_first_micro_batch_says_nothing_about_the_sorting():
    docs = clean()
    docs["256-2"].update(failed="HTTPError: 503", steps=[], held_out=[], batches=[])
    got = red.judge(docs)
    assert got["verdict"] == red.GOOD and got["seeds"] == 5 and got["why"] == ["256-2: HTTPError: 503"]


def test_a_training_that_learns_nothing_shows_nothing():
    docs = clean()
    docs["64-2"]["held_out"][0] = docs["64-2"]["held_out"][-1]
    assert red.judge(docs)["verdict"] == red.UNCLEAR


def test_the_runs_take_turns_and_are_the_trainers_own_variables():
    text = "".join((ROOT / "experts4bit_qlora" / f).read_text(encoding="utf-8") for f in ("train.py", "census.py", "engines/pad_experts.py"))
    assert len(red.RUNS) == 12 and [n.split("-")[0] for n in list(red.RUNS)[::2]] == ["64", "256"] * 3
    a, b = red.environment("64-4", "/x"), red.environment("256-4", "/x")
    assert {k for k in b if a[k] != b[k]} == {"STEPS", "EVAL_EVERY", "SORT_ROWS"} and a["SEED"] == "4" and set(red.pad.ARMS["Q"][0]) <= set(a)
    assert all(f'"{k}"' in text for k in a if k != "GNF4_DECODED_FROM_ROWS") and red.looks(64) == [*range(0, 81, 10), 80] and red.looks(256) == [*range(0, 49, 6), 51]


def test_the_plan_says_what_the_program_does():
    text = " ".join((ROOT / "bench/dnm" / red.PLAN).read_text(encoding="utf-8").split())
    percent = lambda x: f"{x:.0%}".replace("%", " %")  # noqa: E731
    for said in ("Six seeds, 0 to 5", f"`N_TRAIN={red.ROWS}`", f"| {red.STEPS[64]} | {red.STEPS[256]} |", f"every {red.EVERY[64]} steps with 64 and every {red.EVERY[256]} with 256", f"on the {red.HELD_ROWS} rows behind", f"at {percent(red.WORSE_BY)} or below", f"fewer than {red.LEAST} seeds", f"on {percent(red.ALMOST)} of the rows",
                 f"by {percent(LANE.ALIKE_MEAN)} or less", f"at {percent(LANE.SHARE)} of the time", f"At most {B.MOST_S} s a run", f"less than {B.LEAST_S} s left", f"less than {B.NEEDS_S:,} s left", *(f"`{v}`" for v in (red.GOOD, red.HIGHER, red.BREAKS, red.UNCLEAR, red.UNREAD, LANE.PAYS)),
                 *(f"`{k}={v}`" for k, v in red.pad.ARMS[red.ARM][0].items()), *(f"`{k}={v}`" for k, v in red.environment("256-0", "x").items() if k in ("TOKEN_BUDGET", "GRAD_ACCUM", "LR", "SORT_ROWS"))):
        assert said in text, said
    for name, commit in json.loads(B.COMMITS.read_text(encoding="utf-8")).items():
        assert f"{name} `{commit}`" in text
    assert not red.OPEN


def test_a_reading_without_any_receipt_is_a_reading(tmp_path, capsys):
    assert red.main(["score", str(tmp_path)]) == 0 and capsys.readouterr().out.startswith("VERDICT held-out loss NOT READ (64-0: no receipt); time NOT READ")


# -- the box ----------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture()
def ours(box, tmp_path, monkeypatch):
    monkeypatch.setattr(B.L, "ALPACA", "print(52002)")
    (box.kit / "bench/dnm").mkdir()
    (box.kit / "bench/dnm/dnm_sort_card.py").write_text(whole.PROGRAM.replace('"E4B_TRAIN_PAD_EXPERTS"', '"SORT_ROWS"'), encoding="utf-8")
    (made_ := tmp_path / "made").mkdir()
    for name, doc in clean().items():
        (made_ / f"loop-{name}.json").write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setenv("FAKE_CHECK", str(made_))
    monkeypatch.setattr(B.K, "WATCH", [sys.executable, "-c", "print('2850, 60, 500.0')"])
    monkeypatch.setitem(B.L.W.LIMIT_S, "dnm loop", B.MOST_S)
    box.until = time.monotonic() + 7200
    return box


def test_the_box_trains_every_seed_with_both_ways_of_sorting(ours, capsys, monkeypatch):
    assert B.run(ours) == 0 and B.door is B.P.door
    seen = whole.logged()
    assert list(seen) == list(red.RUNS) and [x["SORT_ROWS"] for x in seen.values()][:4] == ["64", "256", "256", "64"] and seen["256-3"]["STEPS"] == "51" and B.L.W.LIMIT_S["dnm loop"] == B.MOST_S
    assert "VERDICT held-out loss AS GOOD (+0.02%" in capsys.readouterr().out and (ours.receipts / "dnm_sort_reading.json").is_file()


def test_the_way_there_and_back_takes_this_program(drive, tmp_path):
    drive("sort")
    assert "dnm_sort_box.py" in (tmp_path / "home/dnm/box.txt").read_text(encoding="utf-8")
