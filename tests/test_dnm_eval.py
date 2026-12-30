# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 9, without a card: short trainings by e4b's own trainer with its evaluation six times behind them, with test_dnm_card.py's tiny model and stand-ins, the reading of
made-up receipts with one fault at a time, and the box program. What it saves on a card, no test shows."""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench" / "dnm"), str(ROOT / "bench" / "wholeruns")]
import dnm_eval_box as B  # noqa: E402
import dnm_eval_reduce as red  # noqa: E402
import test_dnm_kit as kit  # noqa: E402
import test_dnm_whole as whole  # noqa: E402

box, drive, LANE, T0 = kit.box, kit.drive, red.red, red.TOKENS
torch = pytest.importorskip("torch")
small = pytest.importorskip("test_dnm_card")
_cpu, checkpoint, card, rows = small._cpu, small.checkpoint, small.card, small.rows
import dnm_eval_card as C  # noqa: E402


@pytest.fixture()
def trained(card, checkpoint, rows, monkeypatch):
    for key, value in (("MODEL", str(checkpoint)), ("TOKEN_BUDGET", "96"), ("R", "4"), ("ALPHA", "8"), ("LR", "0.002")):
        monkeypatch.setitem(red.loop.COMMON, key, value)
    monkeypatch.setitem(red.loop.LOOPS, red.loop.MAJOR, {**red.loop.LOOPS[red.loop.MAJOR], "OFFLOAD_PIN": "0"})
    for name, value in (("ROWS", 100), ("STEPS", 4), ("HELD", {"card": 40, "host": 20}), ("TOKENS", 96), ("LOOKS", (0, 96, 96, 0, 0, 96))):
        monkeypatch.setattr(red, name, value)
    monkeypatch.setattr(LANE, "LAYERS", small.layers.LAYERS)

    def go(name, change=lambda T: None):
        with monkeypatch.context() as mine:
            for k, v in red.environment(name, card / "out" / name).items():
                mine.setenv(k, v)
            mine.setattr(sys, "argv", ["dnm_eval_card.py", name])
            spec = whole.importlib.util.spec_from_file_location("experts4bit_qlora._eval_train", ROOT / "experts4bit_qlora/train.py")
            T = whole.importlib.util.module_from_spec(spec)
            spec.loader.exec_module(T)

            def encode(tok, split):
                first, last = (int(x or 0) for x in re.fullmatch(r"train\[(\d*):(\d+)\]", split).groups())
                return rows[first:last] if split.startswith("train[:") else (rows * 2)[first:last]
            T.DEVICE, T.encode_alpaca = "cpu", encode
            change(T)
            real = T.eval_loss
            said = C.run(name, card, T)
            assert T.eval_loss is real and T.EVAL_TOKENS == 96
        doc = json.loads((card / f"loop-{name}.json").read_text(encoding="utf-8"))
        assert doc["e4b"]["of_the_kit"] is True and json.loads(json.dumps(said)) == doc
        return {**doc, "e4b": {"of_the_kit": False}}
    return go


def test_every_run_looks_both_ways_at_the_same_weights(trained):
    docs = {name: trained(name) for name in red.RUNS}
    assert {name: red.wrong(d, name) for name, d in docs.items()} == {name: [] for name in red.RUNS}
    for name, d in docs.items():
        looks, held = d["looks"], red.HELD[red.RUNS[name][0]]
        assert [x["tokens"] for x in looks] == [96, 0, 96, 96, 0, 0, 96] and len(d["held_out"]) == 2 and d["held_out"][-1] == looks[-1]["loss"]
        assert {x["loss"] for x in looks[1:] if x["tokens"] == 0} == {looks[1]["loss"]} and looks[1]["loss"] == pytest.approx(looks[2]["loss"], rel=2e-3) and looks[0]["loss"] != looks[2]["loss"]
        assert looks[1]["rows"] == pytest.approx(looks[2]["rows"], rel=2e-2) and looks[1]["rows"] != pytest.approx(looks[1]["rows"][::-1], rel=2e-2)     # row by row the same ones
        assert 1 < len(looks[2]["forwards"]) < held / 2 and not looks[1]["forwards"] and len(d["batches"]) == 8
    got = red.judge(docs)
    assert {p: v["number"] for p, v in got["places"].items()} == {"card": red.SAME, "host": red.SAME} and not got["why"]


def test_what_did_not_fit_together_is_seen(trained):
    def once(T):
        load = T.load_moe_4bit_streaming

        def loaded(*a, **k):
            model, more = load(*a, **k)
            real, n = model.forward, [0]

            def forward(*a, input_ids=None, **k):
                if not model.training and input_ids.shape[0] > 1:
                    n[0] += 1
                    if n[0] == 9:
                        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.20 GiB")
                return real(*a, input_ids=input_ids, **k)
            model.forward = forward
            return model, more
        T.load_moe_4bit_streaming = loaded
    why = red.wrong(trained("card-today", once), "card-today")
    assert len(why) == 1 and re.match(r"look \d: its attention was called \d+ times for \d+ forwards", why[0]), why


# -- the reading ------------------------------------------------------------------------------------------------------------------------------------------------
def look(tokens, held, by=0.0, seconds=None, mask=True):
    many = held // 32
    own = [1.0 + 0.01 * i for i in range(held)] if not tokens else [(1.0 + 0.01 * i) * (1 + by) + 0.001 * (-1) ** i for i in range(held)]
    return {"tokens": tokens, "seconds": seconds or (0.4 * many if tokens else 0.2 * held), "loss": sum(own) / held, "rows": own, "forwards": [[32, 120, 3300]] * many if tokens else [],
            "calls": {"masked": LANE.LAYERS * many * (bool(tokens) and mask), "unmasked": LANE.LAYERS * (many if tokens else held) * (not tokens or not mask)}, "peak": 19.5e9 if tokens else 18.5e9, "peak before": 24e9}


def made(name, by=0.0):
    place, arm = red.RUNS[name]
    return {"e4b": {"of_the_kit": False}, "switches": {**red.pad.ARMS[arm][0], "EVAL_TOKENS": "4096"}, "steps": [{"loss": 1.5, "step_wall_ms": 9000 if i < 3 else 4000} for i in range(10)],
            "adapter": {"tensors": 576, "not finite": 0, "never trained": 0}, "looks": [look(t, red.HELD[place], by, mask=arm == "A") for t in (T0, *red.LOOKS)]}


def clean(by=0.0):
    return {name: made(name, by) for name in red.RUNS}


def test_clean_runs_say_how_far_apart_and_how_much_sooner():
    got = red.judge(clean())
    assert got["places"] == {p: {"number": red.SAME, "time": red.FASTER} for p in ("card", "host")} and not got["why"]
    a, b = got["runs"]["card-today"], got["runs"]["host-new"]
    assert (a["times as fast"], a["seconds"], a["forwards"], a["padding"]) == (16.0, {"alone": [51.2] * 3, "together": [3.2] * 3}, {"alone": 256, "together": 8}, 0.141)
    assert b["share of a training that looks every 50 steps"] == {"alone": 0.06, "together": 0.004} and "share of a training that looks every 50 steps" not in a and b["step_s"] == 4.0
    assert a["a row's own, the furthest"] == pytest.approx(0.001) and abs(a["apart"]) < 1e-9 and a["peak_gb"] == {"training": 24.0, "alone": 18.5, "together": 19.5}
    for by, said in ((0.0029, red.SAME), (0.0031, red.OTHER), (-0.0029, red.SAME), (-0.0031, red.OTHER)):
        assert red.judge(clean(by))["places"]["card"]["number"] == said, by


def test_looks_of_the_same_way_that_differ_say_nothing_of_the_other_way():
    docs = clean()
    x = docs["card-new"]["looks"][4]
    x.update(rows=[1.002 * r for r in x["rows"]], loss=1.002 * x["loss"])
    got = red.judge(docs)
    assert got["places"]["card"]["number"] == red.UNCLEAR and got["places"]["host"]["number"] == red.SAME and got["runs"]["card-new"]["looks of the same way"] == pytest.approx(0.002) and not got["why"]


def test_one_run_that_is_apart_or_slow_is_enough():
    docs = clean()
    docs["host-new"] = made("host-new", 0.01)
    docs["card-today"]["looks"][3]["seconds"] = 60.0
    got = red.judge(docs)
    assert got["places"] == {"card": {"number": red.SAME, "time": red.NOT_FASTER}, "host": {"number": red.OTHER, "time": red.FASTER}} and got["runs"]["host-new"]["apart"] == pytest.approx(0.01)


FAULTS = {"no receipt": lambda d: d.clear(), "it stopped": lambda d: d.update(failed="exit code 1"), "another switch": lambda d: d["switches"].update(EVAL_TOKENS="0"), "a step too few": lambda d: d["steps"].pop(),
          "a loss that is none": lambda d: d["steps"][3].update(loss=float("nan")), "of the checkout": lambda d: d.update(e4b={"of_the_kit": True}), "an adapter that never trained": lambda d: d["adapter"].update({"never trained": 3}),
          "a look too few": lambda d: d["looks"].pop(), "the looks in another order": lambda d: d["looks"].insert(1, d["looks"].pop(2)), "a row lost": lambda d: d["looks"][2]["rows"].pop(),
          "a row's loss that is none": lambda d: d["looks"][1]["rows"].__setitem__(5, float("nan")), "another mean": lambda d: d["looks"][2].update(loss=9.0), "a forward again": lambda d: d["looks"][2]["calls"].update(unmasked=d["looks"][2]["calls"]["unmasked"] + 1), "the other mask": lambda d: d["looks"][2].update(calls=dict(zip(("unmasked", "masked"), d["looks"][2]["calls"].values()))),
          "a mask for a row alone": lambda d: d["looks"][1].update(calls={"masked": d["looks"][1]["calls"]["unmasked"], "unmasked": 0}),
          "a forward too wide": lambda d: d["looks"][2]["forwards"].__setitem__(0, [32, 129, 3300]), "rows that no forward had": lambda d: d["looks"][2]["forwards"].__setitem__(0, [31, 120, 3300]),
          "one by one all the same": lambda d: d["looks"][1].update(calls={"masked": 0, "unmasked": LANE.LAYERS})}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_run_with_a_fault_is_named_and_its_place_is_not_read(fault):
    for name in ("card-new", "host-today"):
        docs, place = clean(), red.RUNS[name][0]
        FAULTS[fault](docs[name])
        got = red.judge(docs)
        assert got["places"][place] == {"number": red.UNREAD, "time": red.UNREAD} and got["why"] and all(w.startswith(f"{name}: ") for w in got["why"]), got["why"]
        assert got["places"]["host" if place == "card" else "card"]["number"] == red.SAME and set(got["runs"]) == set(red.RUNS) - {name}


def test_a_reading_without_any_receipt_is_a_reading(tmp_path, capsys):
    assert red.main(["score", str(tmp_path)]) == 0
    assert capsys.readouterr().out == "VERDICT experts on the card: number NOT READ, time NOT READ; experts on the host: number NOT READ, time NOT READ (card-today: no receipt)\n"


def test_the_runs_are_the_trainers_own_variables():
    assert list(red.RUNS) == ["card-today", "card-new", "host-today", "host-new"]
    a, b, c = (red.environment(name, "/x") for name in ("card-today", "card-new", "host-today"))
    assert {k: v for k, v in b.items() if a.get(k) != v} == red.pad.ARMS["Q"][0] and a["EVAL_TOKENS"] == c["EVAL_TOKENS"] == "4096" and a["STEPS"] == c["STEPS"] == "10"
    assert {k for k in c if a.get(k) != c[k]} == {"OFFLOAD_EXPERTS", "LAYER_MAJOR"} and all(isinstance(v, str) for v in a.values())
    assert red.LOOKS.count(0) == red.LOOKS.count(T0) == 3 and sum(i for i, t in enumerate(red.LOOKS) if t) - sum(i for i, t in enumerate(red.LOOKS) if not t) == 1          # neither way is always the later one


def test_the_plan_says_what_the_program_does():
    text, again = (" ".join((ROOT / "bench/dnm" / name).read_text(encoding="utf-8").split()) for name in (red.PLAN, "DNM-AMENDMENT-11.md"))
    assert f"may take {B.INSTALL_S} s" in again and f"with less than {B.NEEDS_S:,} s left at the door" in again and "It was 2,100" in again and "less than 2,100 s left" in text
    for said in (f"`EVAL_TOKENS={T0}`", f"{red.HELD['card']} rows", f"{red.HELD['host']} rows", f"{red.STEPS} steps", f"`N_TRAIN={red.ROWS}`", *(f"{x:.1%}".replace("%", " %") for x in (red.APART, red.ALIKE)), f"At most {B.MOST_S} s a run", f"less than {B.LEAST_S} s left",
                 *(f"`{v}`" for v in (red.SAME, red.OTHER, red.UNCLEAR, red.UNREAD, red.FASTER, red.NOT_FASTER))):
        assert said in text, said
    for name, commit in json.loads(B.COMMITS.read_text(encoding="utf-8")).items():
        assert f"{name} `{commit}`" in text
    assert not red.OPEN


# -- the box ----------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture()
def ours(box, tmp_path, monkeypatch):
    monkeypatch.setattr(B.L, "ALPACA", "print(52002)")
    (box.kit / "bench/dnm").mkdir()
    (box.kit / "bench/dnm/dnm_eval_card.py").write_text(whole.PROGRAM.replace('"SEED"', '"EVAL_TOKENS"'), encoding="utf-8")
    (made_ := tmp_path / "made").mkdir()
    for name, doc in clean().items():
        (made_ / f"loop-{name}.json").write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setenv("FAKE_CHECK", str(made_))
    monkeypatch.setattr(B.K, "WATCH", [sys.executable, "-c", "print('2850, 60, 500.0')"])
    monkeypatch.setitem(B.L.W.LIMIT_S, "dnm loop", B.MOST_S)
    box.until = time.monotonic() + 3600
    return box


def test_the_box_runs_the_trainer_four_times(ours, capsys):
    assert B.run(ours) == 0 and B.door is B.P.door
    seen = whole.logged()
    assert list(seen) == list(red.RUNS) and {x["EVAL_TOKENS"] for x in seen.values()} == {"4096"} and seen["host-new"]["E4B_TRAIN_PAD_EXPERTS"] == "0" and B.L.W.LIMIT_S["dnm loop"] == B.MOST_S
    assert "VERDICT experts on the card: number SAME, time FASTER, today" in capsys.readouterr().out and (ours.receipts / "dnm_eval_reading.json").is_file()


def test_the_way_there_and_back_takes_this_program(drive, tmp_path):
    drive("eval")
    assert "dnm_eval_box.py" in (tmp_path / "home/dnm/box.txt").read_text(encoding="utf-8")
