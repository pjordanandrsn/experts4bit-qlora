# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 6, without a card: whole trainings by e4b's own trainer with test_dnm_card.py's tiny model and stand-ins under the box's watcher (bench/dnm/dnm_whole_card.py),
the reading of made-up receipts with one fault at a time, and the box program. What a card learns or needs for it, no test shows."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench" / "dnm"), str(ROOT / "bench" / "wholeruns")]
import dnm_whole_box as B  # noqa: E402
import dnm_whole_reduce as red  # noqa: E402
import test_dnm_kit as kit  # noqa: E402

box, drive = kit.box, kit.drive
LANE = red.red

# -- the trainer itself, on the CPU ----------------------------------------------------------------------------------------------------------------------------
torch = pytest.importorskip("torch")
small = pytest.importorskip("test_dnm_card")
import dnm_whole_card as C  # noqa: E402
from experts4bit_qlora.engines import pad_experts  # noqa: E402

_cpu, checkpoint, card, rows = small._cpu, small.checkpoint, small.card, small.rows


@pytest.fixture()
def trained(card, checkpoint, rows, monkeypatch):
    for key, value in (("MODEL", str(checkpoint)), ("TOKEN_BUDGET", "96"), ("R", "4"), ("ALPHA", "8"), ("LR", "0.002")):
        monkeypatch.setitem(red.loop.COMMON, key, value)
    for name, value in (("ROWS", 100), ("STEPS", 8), ("HELD_ROWS", 20)):
        monkeypatch.setattr(red, name, value)
    monkeypatch.setattr(red.loop, "BUDGET", 96)

    def go(name, change=lambda T: None):
        with monkeypatch.context() as mine:
            for k, v in red.environment(name, card / "out" / name).items():
                mine.setenv(k, v)
            mine.setattr(sys, "argv", ["dnm_whole_card.py", name])
            spec = importlib.util.spec_from_file_location("experts4bit_qlora._whole_train", ROOT / "experts4bit_qlora/train.py")
            T = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(T)

            def encode(tok, split):
                first, last = (int(x or 0) for x in re.fullmatch(r"train\[(\d*):(\d+)\]", split).groups())
                return rows[first:last]
            T.DEVICE, T.encode_alpaca = "cpu", encode
            change(T)
            pad_experts.STATS.update(dict.fromkeys(pad_experts.STATS, 0))          # a run is a process of its own; here an earlier test's counts would be taken off
            said = C.run(name, card, T)
        doc = json.loads((card / f"loop-{name}.json").read_text(encoding="utf-8"))
        assert doc["e4b"]["of_the_kit"] is True and json.loads(json.dumps(said)) == doc
        return {**doc, "e4b": {"of_the_kit": False}}
    return go


def test_a_whole_training_follows_its_switches_and_is_held_against_more_rows(trained):
    docs = {name: trained(name) for name in ("A-0", "Q-0", "A-2")}
    assert {name: red.wrong(doc, name) for name, doc in docs.items()} == {name: [] for name in docs}
    a, q, other = docs.values()
    assert a["held_out_rows"] == 20 and a["batches"] == q["batches"] == other["batches"] and len(a["held_out"]) == 2 and a["held_out"][0] == pytest.approx(q["held_out"][0], abs=1e-9)
    assert q["routes"]["left_out"] == 2 * LANE.LAYERS * sum(red.loop.positions(b) - b[2] for b in q["batches"]) > 0 == a["routes"]["left_out"]
    assert q["held_out"][1] == pytest.approx(a["held_out"][1], rel=0.01) and other["held_out"][1] != a["held_out"][1]
    assert a["evaluation"]["unmasked"] == 2 * 20 * LANE.LAYERS and not q["evaluation"]["calls"]          # an evaluation has no padding
    assert red.wrong(q, "A-0") and red.wrong(a, "Q-0")


def test_a_training_that_stops_leaves_what_it_did(trained, card):
    def stops(T):
        real, n = T._pad_batch, [0]

        def pad(*a):
            n[0] += 1
            if n[0] == 6:
                raise SystemExit("stopped from outside")
            return real(*a)
        T._pad_batch = pad
    with pytest.raises(SystemExit):
        trained("Q-0", stops)
    doc = json.loads((card / "loop-Q-0.json").read_text(encoding="utf-8"))
    assert doc["failed"].endswith("stopped from outside") and doc["held_out_rows"] == 20 and len(doc["held_out"]) == 1 and red.wrong(doc, "Q-0") == [doc["failed"]]


# -- the reading ------------------------------------------------------------------------------------------------------------------------------------------------
def made(name, by=0.0, ms=None):
    """The receipt of a clean run. ``by``: how much higher its held-out loss is than today's of the same seed, as a share."""
    seed, arm = red.RUNS[name]
    env, once, mask = red.pad.ARMS[arm]
    batches = [[25, 152, 1900], [20, 190, 1700]] * red.STEPS
    passes, away = LANE.LAYERS * len(batches), 2 * LANE.LAYERS * sum(r * w - n for r, w, n in batches)
    ms = ms or (3200 if arm == "A" else 2000)
    return {"e4b": {"of_the_kit": False}, "switches": dict(env), "steps": [{"loss": (1.5 - 0.005 * i) * (1 + by), "step_wall_ms": ms + seed} for i in range(red.STEPS)], "budget": red.loop.BUDGET, "held_out": [2.4, (1.0 + 0.001 * seed) * (1 + by)], "held_out_rows": red.HELD_ROWS, "held_out_split": "train[4000:4320]",
            "batches": batches, "adapter": {"tensors": 576, "not finite": 0, "never trained": 0}, "peak": 25e9, "calls": {"masked": 2 * passes * mask, "unmasked": 2 * passes * (not mask)},
            "routes": {"decoded_fwd": 0, "decoded_dgrad": 0, "kernel": 2 * passes, "dense": 0, "loop": 0, "calls": 2 * passes if env else 0, "left_out": away if env else 0}}


def clean(*by):
    by = by or (0.001, -0.001, 0.002, 0.0, 0.001, -0.002)
    return {name: made(name, by[seed] if arm != "A" else 0.0) for name, (seed, arm) in red.RUNS.items()}


def test_twelve_clean_runs_say_what_is_learned_and_how_much_sooner():
    got = red.judge(clean())
    assert got["verdict"] == red.GOOD and got["time"] == LANE.PAYS and got["seeds"] == 6 and not got["why"]
    assert got["saves_s"][0] == pytest.approx(96, abs=0.1) and got["share"] == pytest.approx(0.375, abs=0.001) and all(abs(x[0]) < 0.001 for x in got["higher by"].values()) and got["held-out loss"]["today"][5] == 1.005
    for by, verdict in (((0.004,) * 5 + (0.0041,), red.GOOD), ((0.012,) * 5 + (0.0121,), red.HIGHER), ((0.02, -0.02) * 3, red.UNCLEAR), ((-0.02,) * 5 + (-0.021,), red.GOOD)):
        assert red.judge(clean(*by))["verdict"] == verdict, by
    for part, change in (("held-out", lambda d: d["held_out"].__setitem__(1, d["held_out"][1] * 1.02)), ("training", lambda d: [s.update(loss=s["loss"] * 1.02) for s in d["steps"][red.EARLY:]])):
        docs = clean()                                     # one of the two losses is enough
        for name in docs:
            change(docs[name]) if name[0] == "Q" else None
        assert red.judge(docs)["verdict"] == red.HIGHER and red.judge(docs)["each"] == {**dict.fromkeys(("held-out", "training"), red.GOOD), part: red.HIGHER}
    slow = clean()
    for name, d in slow.items():
        slow[name] = {**d, "steps": made(name, ms=3200)["steps"]}
    assert red.judge(slow)["verdict"] == red.GOOD and red.judge(slow)["time"] == LANE.NOTHING


FAULTS = {"no receipt": lambda d: d.clear(), "it stopped": lambda d: d.update(failed="exit code 1"), "no switch": lambda d: d.update(switches={"x": "1"}), "a step too few": lambda d: d["steps"].pop(), "a loss that is none": lambda d: d["steps"][3].update(loss=float("nan")),
          "fewer held-out rows": lambda d: d.update(held_out_rows=64), "a smaller budget": lambda d: d.update(budget=2048), "an adapter that never trained": lambda d: d["adapter"].update({"never trained": 2}), "the plain loop": lambda d: d["routes"].update(loop=1),
          "the other mask": lambda d: d["calls"].update(masked=d["calls"]["unmasked"], unmasked=d["calls"]["masked"]), "other padding": lambda d: d["routes"].update(left_out=d["routes"]["left_out"] + 1), "the kit's own copy": lambda d: d["e4b"].update(of_the_kit=True)}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_run_with_a_fault_is_named_and_a_seed_without_both_runs_is_none(fault):
    for name in ("A-3", "Q-3"):
        docs = clean()
        FAULTS[fault](docs[name])
        got = red.judge(docs)
        breaks = name == "Q-3" and fault in ("it stopped", "a loss that is none")
        assert got["verdict"] == (red.BREAKS if breaks else red.GOOD) and got["seeds"] == 5 and got["why"][0].startswith(f"{name}: "), got
        FAULTS[fault](docs["A-0"])
        assert red.judge(docs)["verdict"] == (red.BREAKS if breaks else red.UNREAD) and red.judge(docs)["seeds"] == 4


def test_the_new_setting_breaks_only_by_itself():
    for change, verdict in (({"failed": "RuntimeError: x"}, red.BREAKS), ({"failed": "stopped from outside", "cut off": True}, red.GOOD), ({"held_out": [2.4, float("nan")]}, red.BREAKS), ({"adapter": {"tensors": 576, "not finite": 1, "never trained": 0}}, red.BREAKS), ({"held_out": [2.4, 0.0]}, red.GOOD)):
        docs = clean()
        docs["Q-1"].update(change)
        assert red.judge(docs)["verdict"] == verdict and red.judge(docs)["seeds"] == 5, change
        docs["A-1"]["steps"].pop()                         # today's run of that seed is no better, so it may be the machine
        assert red.judge(docs)["verdict"] == red.GOOD


def test_long_micro_batches_have_to_be_decoded_once():
    docs = clean()
    for d in docs.values():
        d["batches"] = [[20, 190, 2100], [20, 190, 1700]] * red.STEPS
    away = 2 * LANE.LAYERS * sum(r * w - n for r, w, n in docs["Q-0"]["batches"])
    for name, d in docs.items():
        if name[0] == "Q":
            d["routes"].update(left_out=away, decoded_dgrad=2 * LANE.LAYERS * red.STEPS, decoded_fwd=4 * LANE.LAYERS * red.STEPS, kernel=2 * LANE.LAYERS * red.STEPS)
    assert red.judge(docs)["verdict"] == red.GOOD
    docs["Q-4"]["routes"].update(decoded_dgrad=2 * LANE.LAYERS * red.STEPS - 1, kernel=2 * LANE.LAYERS * red.STEPS + 1)
    assert red.judge(docs)["seeds"] == 5 and "were to be decoded once" in red.judge(docs)["why"][0]
    assert B.door is B.P.door


def test_other_rows_and_a_training_that_learns_nothing():
    docs = clean()
    docs["Q-1"]["batches"] = docs["Q-1"]["batches"][::-1]
    assert red.judge(docs)["why"] == ["seed 1: the two runs had other micro-batches"]
    docs = clean()
    docs["A-2"]["held_out"][0] = docs["A-2"]["held_out"][1]
    assert red.judge(docs)["verdict"] == red.UNCLEAR


def test_the_runs_take_turns_and_are_the_trainers_own_variables():
    text = "".join((ROOT / "experts4bit_qlora" / f).read_text(encoding="utf-8") for f in ("train.py", "census.py", "engines/pad_experts.py"))
    names = list(red.RUNS)
    assert len(names) == 2 * red.SEEDS and [n[0] for n in names[::2]] == ["A", "Q"] * 3 and {red.SEEDS - 1, red.LEAST - 1} <= set(LANE.T95) and red.EARLY < red.STEPS
    a, q = red.environment("A-4", "/x"), red.environment("Q-4", "/x")
    assert {k: v for k, v in q.items() if k not in a} == red.pad.ARMS["Q"][0] and {k: q[k] for k in a} == a and a["SEED"] == "4"
    assert all(f'"{k}"' in text for k in q if k != "GNF4_DECODED_FROM_ROWS")


def test_the_plan_says_what_the_program_does():
    text = " ".join((ROOT / "bench/dnm" / red.PLAN).read_text(encoding="utf-8").split())
    for said in ("Six seeds, 0 to 5", f"{red.STEPS} steps of two micro-batches on `N_TRAIN={red.ROWS}` rows", f"on the {red.HELD_ROWS} rows behind", f"at {100 * red.WORSE_BY:g} % or below", f"fewer than {red.LEAST} seeds", f"by {LANE.ALIKE_MEAN:.0%} or less".replace("%", " %"),
                 f"At most {B.MOST_S} s a run", f"less than {B.LEAST_S} s left", f"steps {red.EARLY + 1} to {red.STEPS}", f"`{red.BREAKS}`", f"less than {B.NEEDS_S:,} s", *(f"`{v}`" for v in (red.GOOD, red.HIGHER, red.UNCLEAR, red.UNREAD, LANE.PAYS)), *(f"`{k}={v}`" for k, v in red.pad.ARMS[red.NEW][0].items()),
                 *(f"`{k}={v}`" for k, v in red.environment("A-0", "x").items() if k in ("TOKEN_BUDGET", "GRAD_ACCUM", "SEQ", "R", "ALPHA", "LR", "TRAIN_ATTN_4BIT", "FAST_TRAIN"))):
        assert said in text, said
    assert not red.OPEN and not re.search(r"RESULT-OF-BOX-SIX|EXPECTED", text)


def test_a_reading_without_any_receipt_is_a_reading(tmp_path, capsys):
    assert red.main(["score", str(tmp_path)]) == 0 and capsys.readouterr().out.startswith("VERDICT training NOT READ (A-0: no receipt); time NOT READ")


# -- the box ----------------------------------------------------------------------------------------------------------------------------------------------------
PROGRAM = """
import json, os, sys, shutil
a = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as fh:
    fh.write(json.dumps(["whole", a[0], {k: os.environ.get(k) for k in ("STEPS", "SEED", "E4B_TRAIN_PAD_EXPERTS", "OUT")}]) + "\\n")
if os.environ.get("FAKE_FAILS") == a[0]:
    sys.exit("it stopped")
shutil.copy(os.environ["FAKE_CHECK"] + f"/loop-{a[0]}.json", a[2])
"""


@pytest.fixture()
def ours(box, tmp_path, monkeypatch):
    monkeypatch.setattr(B.L, "ALPACA", "print(52002)")
    (box.kit / "bench/dnm").mkdir()
    (box.kit / "bench/dnm/dnm_whole_card.py").write_text(PROGRAM, encoding="utf-8")
    (made_ := tmp_path / "made").mkdir()
    for name, doc in clean().items():
        (made_ / f"loop-{name}.json").write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setenv("FAKE_CHECK", str(made_))
    monkeypatch.setattr(B.K, "WATCH", [sys.executable, "-c", "print('2850, 60, 500.0')"])
    monkeypatch.setitem(B.L.W.LIMIT_S, "dnm loop", B.MOST_S)
    box.until = time.monotonic() + 7200
    return box


def logged():
    return {x[1]: x[2] for x in map(json.loads, Path(kit.os.environ["FAKE_LOG"]).read_text(encoding="utf-8").splitlines()) if x[0] == "whole"}


def receipt(box, name):
    return json.loads((box.receipts / f"loop-{name}.json").read_text(encoding="utf-8"))


def test_the_box_trains_every_seed_with_both_settings(ours, capsys):
    assert B.run(ours) == 0 and ours.steps[-12:] == [f"loop-{n}-log" for n in red.RUNS]
    seen = logged()
    assert list(seen) == list(red.RUNS) and len({x["OUT"] for x in seen.values()}) == 12 and [x["SEED"] for x in seen.values()] == [str(i // 2) for i in range(12)]
    assert seen["Q-0"]["E4B_TRAIN_PAD_EXPERTS"] == "0" and seen["A-0"]["E4B_TRAIN_PAD_EXPERTS"] is None
    assert "VERDICT training AS GOOD (held-out loss +0.02%" in capsys.readouterr().out and B.L.W.LIMIT_S["dnm loop"] == B.MOST_S and (ours.receipts / "dnm_whole_reading.json").is_file()


def test_what_one_run_loses_the_others_keep(ours, monkeypatch):
    monkeypatch.setenv("FAKE_FAILS", "Q-2")
    assert B.run(ours) == B.L.B.STOPPED and list(logged()) == list(red.RUNS)
    got = json.loads((ours.receipts / "dnm_whole_reading.json").read_text(encoding="utf-8"))
    assert got["says"] == red.BREAKS and got["seeds"] == 5 and got["why"][0].startswith("Q-2: ") and receipt(ours, "Q-2")["cut off"] is False


def test_a_run_that_is_not_begun_did_not_break(ours, monkeypatch):
    real, seen = B.L.time.monotonic, Path(kit.os.environ["FAKE_LOG"])
    runs = lambda: len(logged()) if seen.exists() else 0  # noqa: E731
    monkeypatch.setattr(B.L, "time", type("T", (), {"monotonic": staticmethod(lambda: real() if runs() < 11 else ours.until - B.LEAST_S + 1)}))          # the last run finds too little time
    assert B.run(ours) == B.L.B.STOPPED and list(logged()) == list(red.RUNS)[:11] and receipt(ours, "A-5")["cut off"] is True
    got = json.loads((ours.receipts / "dnm_whole_reading.json").read_text(encoding="utf-8"))
    assert got["says"] == red.GOOD and got["seeds"] == 5 and "was not begun" in got["why"][0]


def test_the_way_there_and_back_takes_this_program(drive, tmp_path):
    drive("whole")                                         # the made-up repository has only the other program
    assert "dnm_whole_box.py" in (tmp_path / "home/dnm/box.txt").read_text(encoding="utf-8")
