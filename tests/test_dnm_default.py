# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 12, without a card: trainings by e4b's own trainer with today's settings and with all four new ones on test_dnm_card.py's tiny model, what is new in the reading, and
the box program. What test_dnm_whole.py shows of the shared parts is not shown again."""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench" / "dnm"), str(ROOT / "bench" / "wholeruns")]
import dnm_default_box as B  # noqa: E402
import dnm_default_reduce as mine_  # noqa: E402
import dnm_whole_reduce as earlier  # noqa: E402
import test_dnm_kit as kit  # noqa: E402
import test_dnm_whole as whole  # noqa: E402

box, drive, red = kit.box, kit.drive, mine_.own
LANE = red.red
torch = pytest.importorskip("torch")
small = pytest.importorskip("test_dnm_card")
_cpu, checkpoint, card, rows = small._cpu, small.checkpoint, small.card, small.rows


def test_a_training_with_all_four_settings_ends_like_todays(card, checkpoint, rows, monkeypatch):
    for key, value in (("MODEL", str(checkpoint)), ("R", "4"), ("ALPHA", "8"), ("LR", "0.002")):
        monkeypatch.setitem(red.loop.COMMON, key, value)
    for name, value in (("ROWS", 100), ("STEPS", 8), ("HELD_ROWS", 20), ("BUDGET", 72)):
        monkeypatch.setattr(red, name, value)
    docs = {}
    for name in ("A-1", "C-1"):
        with monkeypatch.context() as mine:
            for k, v in red.environment(name, card / "out" / name).items():
                mine.setenv(k, v)
            mine.setattr(sys, "argv", ["dnm_default_card.py", name])
            spec = whole.importlib.util.spec_from_file_location("experts4bit_qlora._default_train", ROOT / "experts4bit_qlora/train.py")
            T = whole.importlib.util.module_from_spec(spec)
            spec.loader.exec_module(T)
            T.DEVICE, T.encode_alpaca = "cpu", lambda tok, split: rows[slice(*(int(x or 0) for x in re.fullmatch(r"train\[(\d*):(\d+)\]", split).groups()))]
            import nf4_qlora
            for k in nf4_qlora.LORA_PATH_STATS:                    # a process of its own begins at zero
                mine.setitem(nf4_qlora.LORA_PATH_STATS, k, 0)
            whole.C.run(name, card, T, red)
        doc = json.loads((card / f"loop-{name}.json").read_text(encoding="utf-8"))
        docs[name] = {**doc, "e4b": {"of_the_kit": False}}
    assert {n: red.wrong(d, n) for n, d in docs.items()} == {"A-1": [], "C-1": []}
    a, c = docs.values()
    assert a["batches"] == c["batches"] and max(map(red.loop.positions, a["batches"])) <= 72 and c["held_out"][1] == pytest.approx(a["held_out"][1], rel=0.01) and c["switches"]["NF4_QLORA_PAD_BUCKETS"] == "1"
    assert a["adapter_calls"]["padded"] == c["adapter_calls"]["padded_bucketed"] > 0 == a["adapter_calls"]["padded_bucketed"] == c["adapter_calls"]["padded"]
    assert red.wrong(a, "C-1") and red.wrong(c, "A-1") and earlier.NEW == "Q" and earlier.STEPS == 80 and "NF4_QLORA_PAD_BUCKETS" not in earlier.SWITCHES          # Amendment 6's own plan is as it was


# -- the reading ------------------------------------------------------------------------------------------------------------------------------------------------
def made(name, by=0.0):
    """The receipt of a clean run."""
    seed, arm = red.RUNS[name]
    env, once, mask = red.pad.ARMS[arm]
    batches = [[17, 111, 1300], [15, 120, 1250]] * red.STEPS
    passes, away = LANE.LAYERS * len(batches), 2 * LANE.LAYERS * sum(r * w - n for r, w, n in batches)
    ways = dict(zip(("padded", "padded_bucketed") if arm == "A" else ("padded_bucketed", "padded"), (4 * passes + 4 * LANE.LAYERS * red.HELD_ROWS, 0)))
    return {"e4b": {"of_the_kit": False}, "switches": dict(env), "steps": [{"loss": (1.5 - 0.004 * i) * (1 + by), "step_wall_ms": (1900 if arm == "A" else 1200) + seed} for i in range(red.STEPS)], "budget": 2048, "held_out": [3.3, (1.0 + 0.001 * seed) * (1 + by)],
            "held_out_rows": red.HELD_ROWS, "held_out_split": f"train[4000:{4000 + red.HELD_ROWS + 64}]", "batches": batches, "adapter": {"tensors": 576, "not finite": 0, "never trained": 0}, "peak": 22e9, "adapter_calls": {"loop": 0, "grouped_mm": 0, **ways},
            "calls": {"masked": 2 * passes * mask, "unmasked": 2 * passes * (not mask)}, "routes": {"decoded_fwd": 0, "decoded_dgrad": 0, "kernel": 2 * passes, "dense": 0, "loop": 0, "calls": 2 * passes if arm != "A" else 0, "left_out": away if arm != "A" else 0}}


def clean(*by):
    by = by or (0.001, -0.001, 0.002, 0.0, -0.002)
    return {name: made(name, by[seed] if arm != "A" else 0.0) for name, (seed, arm) in red.RUNS.items()}


def test_ten_clean_runs_say_what_is_learned_and_how_much_sooner():
    got = red.judge(clean())
    assert got["verdict"] == red.GOOD and got["time"] == LANE.PAYS and got["seeds"] == 5 and not got["why"] and got["share"] == pytest.approx(7 / 19, abs=0.001) and got["with"] == red.pad.ARMS["C"][0]
    for by, verdict in (((0.004,) * 4 + (0.0041,), red.GOOD), ((0.012,) * 4 + (0.0121,), red.HIGHER), ((0.02, -0.02) * 2 + (0,), red.UNCLEAR)):
        assert red.judge(clean(*by))["verdict"] == verdict, by


FAULTS = {"one block where buckets were asked for": ("C-2", lambda d: d["adapter_calls"].update(padded=1, padded_bucketed=d["adapter_calls"]["padded_bucketed"] - 1)), "no buckets": ("C-2", lambda d: d["adapter_calls"].update(padded_bucketed=0)), "buckets in today's run": ("A-2", lambda d: d["adapter_calls"].update(padded_bucketed=1, padded=d["adapter_calls"]["padded"] - 1)), "the held-out rows' calls alone": ("C-2", lambda d: d["adapter_calls"].update(padded_bucketed=4 * LANE.LAYERS * red.HELD_ROWS)),
          "the lane's budget": ("C-2", lambda d: d.update(budget=4096)), "no switch": ("C-2", lambda d: d["switches"].pop("NF4_QLORA_PAD_BUCKETS")), "a step too few": ("A-2", lambda d: d["steps"].pop())}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_run_with_a_fault_is_named_and_its_seed_is_none(fault):
    name, do = FAULTS[fault]
    docs = clean()
    do(docs[name])
    got = red.judge(docs)
    assert got["verdict"] == red.GOOD and got["seeds"] == 4 and got["why"][0].startswith(f"{name}: "), got
    do(docs[name.replace("2", "3")])
    assert red.judge(docs)["verdict"] == red.UNREAD


def test_a_long_micro_batch_of_todays_run_may_have_buckets():
    docs = clean()
    docs["A-0"]["batches"][7] = [16, 128, 1300]
    b = docs["A-0"]["batches"]
    docs["C-0"].update(batches=b, routes={**docs["C-0"]["routes"], "left_out": 2 * LANE.LAYERS * sum(r * w - n for r, w, n in b)})
    ways = docs["A-0"]["adapter_calls"]
    ways.update(padded_bucketed=4 * LANE.LAYERS, padded=ways["padded"] - 4 * LANE.LAYERS)
    assert red.judge(docs)["seeds"] == 5
    ways = docs["C-1"]["adapter_calls"]                     # a block of more than 2 GiB goes expert by expert both ways, and the reading says how many did
    ways.update(loop=4 * LANE.LAYERS, padded_bucketed=ways["padded_bucketed"] - 4 * LANE.LAYERS)
    got = red.judge(docs)
    assert got["seeds"] == 5 and got["of the training's calls"]["C"]["expert by expert"] == {**{f"C-{s}": 0 for s in range(5)}, "C-1": round(1 / 248, 4)} and got["of the training's calls"]["C"]["decoded once"] == {f"C-{s}": 0 for s in range(5)}


def test_the_runs_take_turns_and_are_the_trainers_own_variables():
    assert list(red.RUNS)[:5] == ["A-0", "C-0", "C-1", "A-1", "A-2"] and len(red.RUNS) == 10
    a, c = red.environment("A-3", "/x"), red.environment("C-3", "/x")
    assert {k for k in c if a.get(k) != c[k]} == {"GNF4_DECODED_FROM_ROWS", "E4B_TRAIN_PAD_MASK", "E4B_TRAIN_PAD_EXPERTS", "NF4_QLORA_PAD_BUCKETS"} and a["TOKEN_BUDGET"] == c["TOKEN_BUDGET"] == "2048" and a["STEPS"] == "124" and a["GRAD_ACCUM"] == "2" and a["SEED"] == "3"
    assert '("TOKEN_BUDGET", "2048"' in (ROOT / "experts4bit_qlora/train.py").read_text(encoding="utf-8")


def test_the_plan_says_what_the_program_does():
    text = " ".join((ROOT / "bench/dnm" / red.PLAN).read_text(encoding="utf-8").split())
    assert "@@" not in text
    percent = lambda x: f"{x:.1%}".replace(".0%", "%").replace("%", " %")  # noqa: E731
    for said in (*(f"`{k}={v}`" for k, v in red.pad.ARMS["C"][0].items()), "`TOKEN_BUDGET=2048`", f"{red.STEPS} steps", "Five seeds, 0 to 4", f"`N_TRAIN={red.ROWS}`", f"the {red.HELD_ROWS} rows behind", f"steps {red.EARLY + 1} to {red.STEPS}", f"at {percent(red.WORSE_BY)} or below",
                 f"fewer than {red.LEAST} seeds", f"at {percent(LANE.SHARE)} of", f"At most {B.MOST_S} s a run", f"less than {B.LEAST_S} s left", f"less than {B.NEEDS_S:,} s left", *(f"`{v}`" for v in (red.GOOD, red.HIGHER, red.BREAKS, red.UNCLEAR, red.UNREAD, LANE.PAYS))):
        assert said in text, said
    for name, commit in json.loads(B.COMMITS.read_text(encoding="utf-8")).items():
        assert f"{name} `{commit}`" in text
    assert not red.OPEN


# -- the box ----------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_box_trains_every_seed_both_ways(box, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(B.L, "ALPACA", "print(52002)")
    (box.kit / "bench/dnm").mkdir()
    (box.kit / "bench/dnm/dnm_default_card.py").write_text(whole.PROGRAM.replace('"E4B_TRAIN_PAD_EXPERTS"', '"NF4_QLORA_PAD_BUCKETS"'), encoding="utf-8")
    (made_ := tmp_path / "made").mkdir()
    for name, doc in clean().items():
        (made_ / f"loop-{name}.json").write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setenv("FAKE_CHECK", str(made_))
    monkeypatch.setattr(B.K, "WATCH", [sys.executable, "-c", "print('2850, 60, 500.0')"])
    monkeypatch.setitem(B.L.W.LIMIT_S, "dnm loop", B.MOST_S)
    box.until = time.monotonic() + 9000
    assert B.run(box) == 0 and B.door is B.P.door
    seen = whole.logged()
    assert list(seen) == list(red.RUNS) and seen["C-3"]["NF4_QLORA_PAD_BUCKETS"] == "1" and not seen["A-3"]["NF4_QLORA_PAD_BUCKETS"] and seen["A-3"]["STEPS"] == "124"
    assert "VERDICT training AS GOOD (" in capsys.readouterr().out and (box.receipts / "dnm_default_reading.json").is_file()


def test_the_way_there_and_back_takes_this_program(drive, tmp_path):
    drive("default")
    assert "dnm_default_box.py" in (tmp_path / "home/dnm/box.txt").read_text(encoding="utf-8")
