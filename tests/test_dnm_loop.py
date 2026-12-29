# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 4, without a card: e4b's own trainer with test_dnm_card.py's tiny model and stand-ins under the box's own watcher (bench/dnm/dnm_loop.py), the reading of
made-up receipts with one fault at a time, and the box program with test_dnm_kit.py's stand-ins. How the switches round, what they cost and what a card holds, no test shows."""
from __future__ import annotations

import copy
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench" / "dnm"), str(ROOT / "bench" / "wholeruns")]
import dnm_loop_box as B  # noqa: E402
import dnm_loop_reduce as red  # noqa: E402
import test_dnm_kit as kit  # noqa: E402

box, drive = kit.box, kit.drive


# -- the trainer itself, on the CPU -----------------------------------------------------------------------------------------------------------------------------
torch = pytest.importorskip("torch")
small = pytest.importorskip("test_dnm_card")
import dnm_loop as L  # noqa: E402

_cpu, checkpoint, card, rows = small._cpu, small.checkpoint, small.card, small.rows


@pytest.fixture()
def trained(card, checkpoint, rows, monkeypatch):
    """One run as the box starts it: a copy of the trainer that reads that run's variables, and only the card, the data and the size of the model are others."""
    for key, value in (("MODEL", str(checkpoint)), ("TOKEN_BUDGET", "96"), ("R", "4"), ("ALPHA", "8")):
        monkeypatch.setitem(red.COMMON, key, value)
    monkeypatch.setitem(red.LOOPS, red.ONE, {**red.LOOPS[red.ONE], "STEPS": "6", "EVAL_EVERY": "3", "LR": "0.002"})
    monkeypatch.setitem(red.LOOPS, red.MAJOR, {**red.LOOPS[red.MAJOR], "STEPS": "4", "OFFLOAD_PIN": "0"})
    for name, value in (("BUDGET", 96), ("LONG", 40), ("WARM", 1)):
        monkeypatch.setattr(red, name, value)
    monkeypatch.setattr(red.red, "LAYERS", small.layers.LAYERS)

    def go(name, change=lambda T: None):
        with monkeypatch.context() as mine:
            for k, v in red.environment(name, card / "out" / name).items():
                mine.setenv(k, v)
            mine.setattr(sys, "argv", ["dnm_loop.py", name])
            spec = importlib.util.spec_from_file_location("experts4bit_qlora._train_of_this_run", ROOT / "experts4bit_qlora/train.py")
            T = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(T)
            T.DEVICE, T.encode_alpaca = "cpu", lambda tok, split: rows[:140] if split.startswith("train[:") else rows[140:]
            change(T)
            L.run(name, card, T)
        doc = json.loads((card / f"loop-{name}.json").read_text(encoding="utf-8"))
        assert doc["e4b"]["of_the_kit"] is True            # these tests run the checkout; the reading asks for the installed package
        return {**doc, "e4b": {"of_the_kit": False}}
    return go


def test_the_trainer_runs_all_five_and_each_did_what_its_name_says(trained):
    docs = {name: trained(name) for name in red.RUNS}
    assert {name: red.wrong(doc, name) for name, doc in docs.items()} == {name: [] for name in red.RUNS}
    got = {loop: red.judge(loop, docs) for loop in red.PAIRS}
    assert {loop: r["verdict"] for loop, r in got.items()} == {red.ONE: red.RUNS_, red.MAJOR: red.RUNS_}, got
    a, b, m = docs["today"], docs["both"], docs["major-both"]
    assert len(a["steps"]) == 6 and len(a["held_out"]) == 4 and len(m["steps"]) == 4 and len(m["held_out"]) == 2
    assert a["calls"]["masked"] and b["calls"] == {"masked": 0, "unmasked": a["calls"]["masked"]} and m["calls"]["unmasked"] and not m["calls"]["masked"]
    assert a["routes"]["kernel"] and not a["routes"]["decoded_fwd"] and b["routes"]["decoded_dgrad"] and m["routes"]["decoded_dgrad"]
    assert a["evaluation"]["unmasked"] == b["evaluation"]["unmasked"] == 4 * 10 * small.layers.LAYERS and not a["evaluation"]["masked"]      # the trainer evaluates without a mask, in every arm
    assert docs["today-again"]["steps"][-1]["loss"] == a["steps"][-1]["loss"] and got[red.ONE]["losses"]["the furthest step"] < 0.02
    assert a["adapter"]["tensors"] > 4 * small.layers.LAYERS and a["batches"] == b["batches"] and any("training done" in x for x in a["log"])


def test_a_switch_that_the_loop_does_not_follow_is_seen(trained):
    def always(T):
        T._wants_pad_mask = lambda config: True
    assert any("was to get no mask" in w for w in red.wrong(trained("both", always), "both"))


def test_a_run_that_ran_out_of_memory_and_went_on_is_not_the_planned_one(trained):
    def once(T):
        pad, n = T._pad_batch, [0]

        def fails(*a):
            n[0] += 1
            if n[0] == 5:
                raise torch.cuda.OutOfMemoryError("stand-in")
            return pad(*a)
        T._pad_batch, T._MIN_TOKEN_BUDGET = fails, 16
    doc = trained("today", once)
    assert any("it ended with 48 tokens a micro-batch" in w for w in red.wrong(doc, "today")) and any("[oom]" in x for x in doc["log"])


def test_a_trainer_that_stops_leaves_what_it_did(trained, card):
    def stops(T):
        clip = T.eval_loss
        seen = []

        def held(*a):
            seen.append(1)
            if len(seen) == 2:
                raise SystemExit("refused in the middle")
            return clip(*a)
        T.eval_loss = held
    with pytest.raises(SystemExit):
        trained("today", stops)
    doc = json.loads((card / "loop-today.json").read_text(encoding="utf-8"))
    assert doc["failed"] == "SystemExit: refused in the middle" and doc["calls"]["masked"] and len(doc["batches"]) == 6 and red.wrong(doc, "today") == [doc["failed"]]


# -- the reading ------------------------------------------------------------------------------------------------------------------------------------------------
def made(name, off=0.0, peak=20e9, ms=5000.0):
    """The receipt of a clean run. ``off``: how far its losses lie from today's, as a share, by turns up and down."""
    loop, arm = red.RUNS[name]
    steps, (_, once, mask) = int(red.LOOPS[loop]["STEPS"]), red.red.ARMS[arm]
    passes, held = red.red.LAYERS * steps * red.ACCUM, 2 + steps // int(red.LOOPS[loop]["EVAL_EVERY"])
    return {"e4b": {"of_the_kit": False}, "switches": dict(red.red.ARMS[arm][0]), "steps": [{"loss": (1.5 - 0.01 * i) * (1 + off * (-1) ** i), "step_wall_ms": ms * (3 if i < red.WARM else 1)} for i in range(steps)], "budget": red.BUDGET,
            "held_out": [1.6 - 0.2 * i * (1 + off / 10) for i in range(held)], "batches": [[25, 152, 1900]] * (steps * red.ACCUM), "adapter": {"tensors": 960, "not finite": 0, "never trained": 0}, "peak": peak,
            "calls": {"masked": 2 * passes * mask, "unmasked": 2 * passes * (not mask)},
            "routes": {"decoded_fwd": 4 * passes * once, "decoded_dgrad": 2 * passes * once, "kernel": 2 * passes * (not once), "dense": 0, "loop": 0}}


def clean():
    return {"today": made("today"), "both": made("both", 0.01, 20.1e9, 4000.0), "today-again": made("today-again", 0.01), "major-today": made("major-today"), "major-both": made("major-both", 0.01)}


def says(docs):
    return {loop: red.judge(loop, docs)["verdict"] for loop in red.PAIRS}


def test_five_clean_runs_say_that_both_loops_run():
    got = red.judge(red.ONE, clean())
    assert says(clean()) == {red.ONE: "RUNS", red.MAJOR: "RUNS"} and got["why"] == []
    assert got["ms a micro-batch"] == [2500.0, 2000.0] and got["peak_gb"] == [20.0, 20.1] and got["positions"] == 3800 and got["today twice"]["the furthest step"] == pytest.approx(0.01)


FAULTS = {"no receipt": lambda d: d.clear(), "it stopped": lambda d: d.update(failed="exit code 1"), "the kit's own copy": lambda d: d["e4b"].update(of_the_kit=True), "no switch": lambda d: d.update(switches={"E4B_TRAIN_PAD_MASK": "1"}),
          "a step too few": lambda d: d["steps"].pop(), "a loss that is no number": lambda d: d["steps"][3].update(loss=float("nan")), "a held-out loss that is none": lambda d: d["held_out"].append(float("nan")),
          "a smaller budget": lambda d: d.update(budget=2048), "a step made twice": lambda d: d["batches"].append([25, 152, 1900]), "an empty adapter": lambda d: d["adapter"].update(tensors=0), "an adapter that is no number": lambda d: d["adapter"].update({"not finite": 1}),
          "an adapter that never trained": lambda d: d["adapter"].update({"never trained": 2}), "the plain loop": lambda d: d["routes"].update(loop=1), "a product too few": lambda d: d["routes"].update({k: max(0, v - 1) for k, v in d["routes"].items()}),
          "the other mask": lambda d: d["calls"].update(masked=d["calls"]["unmasked"], unmasked=d["calls"]["masked"]), "one call with the other mask": lambda d: d["calls"].update({k: v + 1 for k, v in d["calls"].items()}),
          "the other route": lambda d: d["routes"].update(kernel=d["routes"]["decoded_dgrad"], decoded_dgrad=d["routes"]["kernel"], decoded_fwd=2 * d["routes"]["kernel"]), "no padding at all": lambda d: d.update(batches=[[25, 152, 3800]] * len(d["batches"]))}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_run_with_a_fault_is_named_and_today_is_asked_first(fault):
    for loop, (today, both, _) in red.PAIRS.items():
        for name, verdict in ((today, red.UNREAD), (both, red.UNREAD if fault == "no receipt" else red.FAILS)):
            docs = clean()
            FAULTS[fault](docs[name])
            got = red.judge(loop, docs)
            assert got["verdict"] == verdict and got["why"][0].startswith(f"{name}: "), (name, got)
            assert red.judge(red.MAJOR if loop == red.ONE else red.ONE, docs)["verdict"] == red.RUNS_


def test_a_run_that_was_cut_off_did_not_fail():
    for loop, (today, both, _) in red.PAIRS.items():
        for doc in ({"failed": "loop: time limit", "cut off": True}, {**clean()[both], "failed": "SystemExit: stopped from outside", "cut off": True}):
            assert red.judge(loop, {**clean(), both: doc})["verdict"] == red.judge(loop, {**clean(), today: doc})["verdict"] == red.UNREAD
            assert red.judge(loop, {**clean(), both: {**doc, "cut off": False}})["verdict"] == red.FAILS


def test_short_micro_batches_may_stay_on_todays_route_and_long_ones_may_not():
    doc, one = made("both"), red.red.LAYERS
    doc["batches"][-1] = [40, 50, 1800]                    # 2,000 positions
    doc["routes"].update(kernel=2 * one, decoded_dgrad=doc["routes"]["decoded_dgrad"] - 2 * one)
    assert red.wrong(doc, "both") == []
    doc["batches"][-1] = [40, 52, 1800]                    # 2,080
    assert any("do not show its route" in w for w in red.wrong(doc, "both"))


def test_the_losses_are_held_to_the_lanes_own_bars():
    def of(both, again=0.01):
        docs = clean()
        docs["both"] = both
        docs["today-again"] = made("today-again", again) if again is not None else None
        return red.judge(red.ONE, docs)
    step, mean, held = made("both"), made("both"), made("both")
    step["steps"][7]["loss"] *= 1.11
    for s in mean["steps"]:
        s["loss"] *= 1.04
    held["held_out"][-1] *= 1.012
    for doc, what in ((step, "the furthest step"), (mean, "the mean"), (held, "held out")):
        got = of(doc)
        assert got["verdict"] == red.OTHER and len(got["why"]) == 1 and got["why"][0].startswith(what), got
        assert of(doc, 0.2)["verdict"] == of(doc, None)["verdict"] == red.UNCLEAR          # today's loop is as far from itself, or nobody knows
    assert of(made("both", 0.09))["verdict"] == red.RUNS_ and of(made("both", 0.01), None)["verdict"] == red.RUNS_
    docs = clean()
    docs["major-both"]["steps"][2]["loss"] *= 1.2          # that loop runs once each
    assert says(docs) == {red.ONE: red.RUNS_, red.MAJOR: red.OTHER}


def test_other_rows_more_memory_and_a_loop_that_learns_nothing():
    docs = clean()
    docs["both"]["batches"][5] = [26, 152, 1900]
    assert red.judge(red.ONE, docs) == {"verdict": red.UNREAD, "why": ["the two runs had other micro-batches"]}
    docs = clean()
    docs["both"]["peak"] = 20.31e9
    assert red.judge(red.ONE, docs)["verdict"] == red.MEMORY
    docs["both"]["peak"] = 20.29e9
    assert red.judge(red.ONE, docs)["verdict"] == red.RUNS_
    for d in (docs := clean()).values():
        d["held_out"] = [1.6] * len(d["held_out"])
    assert says(docs) == {red.ONE: red.UNCLEAR, red.MAJOR: red.RUNS_}


def test_a_reading_without_any_receipt_is_a_reading(tmp_path, capsys):
    assert red.main(["score", str(tmp_path)]) == 0 and capsys.readouterr().out.startswith("VERDICT one by one: NOT READ (today: no receipt); layer-major: NOT READ")


def test_the_runs_are_the_trainers_own_variables():
    text = (ROOT / "experts4bit_qlora/train.py").read_text(encoding="utf-8") + (ROOT / "experts4bit_qlora/census.py").read_text(encoding="utf-8")
    for name in red.RUNS:
        env = red.environment(name, "/x")
        assert all(f'"{k}"' in text for k in env if k != "GNF4_DECODED_FROM_ROWS") and all(isinstance(v, str) for v in env.values())
    a, c = red.environment("today", "/x"), red.environment("both", "/x")
    assert {k: v for k, v in c.items() if k not in a} == {"GNF4_DECODED_FROM_ROWS": "on", "E4B_TRAIN_PAD_MASK": "0"} and {k: c[k] for k in a} == a == red.environment("today-again", "/x")
    assert red.LONG * 8 == 128 * 128                       # eight experts a token, and 128 rows for each of 128: the kernels' own number


def test_the_plan_says_what_the_program_does():
    text = re.sub(r"\s+", " ", (ROOT / "bench/dnm" / red.PLAN).read_text(encoding="utf-8"))
    percent = lambda x: f"{x:.0%}".replace("%", " %")  # noqa: E731
    for value in (*(f"`{k}={v}`" for loop in red.LOOPS.values() for k, v in {**red.COMMON, **loop}.items() if k not in ("MODEL", "DO_GEN", "SEED")), percent(red.red.ALIKE), percent(red.red.ALIKE_MEAN), percent(red.HELD), f"{red.MORE / 1e9:.1f} GB",
                  f"{red.LONG:,} positions", f"{B.MOST_S} s", f"less than {B.LEAST_S} s", f"less than {B.NEEDS_S:,} s", *(f"`{v}`" for v in (red.RUNS_, red.FAILS, red.OTHER, red.MEMORY, red.UNCLEAR, red.UNREAD))):
        assert value in text, value
    for name, commit in json.loads(B.COMMITS.read_text(encoding="utf-8")).items():
        assert f"{name} `{commit}`" in text


# -- the box ----------------------------------------------------------------------------------------------------------------------------------------------------
TRAINER = """
import json, os, signal, sys, shutil, time
a = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as fh:
    fh.write(json.dumps(["loop", a[0], {k: os.environ.get(k) for k in ("STEPS", "GNF4_DECODED_FROM_ROWS", "E4B_TRAIN_PAD_MASK", "LAYER_MAJOR", "OUT", "HF_HOME", "OMP_NUM_THREADS")}]) + "\\n")
if os.environ.get("FAKE_FAILS") == a[0]:
    sys.exit("the trainer stopped")
if os.environ.get("FAKE_FAILS") == a[0] + " hangs":
    time.sleep(60)
if os.environ.get("FAKE_FAILS") == a[0] + " killed":
    os.kill(os.getpid(), signal.SIGKILL)
shutil.copy(os.environ["FAKE_CHECK"] + f"/loop-{a[0]}.json", a[2])
"""


@pytest.fixture()
def ours(box, tmp_path, monkeypatch):
    monkeypatch.setattr(B, "ALPACA", "print(52002)")
    (box.kit / "bench/dnm").mkdir()
    (box.kit / "bench/dnm/dnm_loop.py").write_text(TRAINER, encoding="utf-8")
    (made_ := tmp_path / "made").mkdir()
    for name, doc in clean().items():
        (made_ / f"loop-{name}.json").write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setenv("FAKE_CHECK", str(made_))
    monkeypatch.setattr(B.K, "WATCH", [sys.executable, "-c", "print('2850, 60, 500.0')"])
    monkeypatch.setitem(B.W.LIMIT_S, "dnm loop", B.MOST_S)
    box.until = time.monotonic() + 3600
    return box


def logged():
    return [json.loads(line)[1:] for line in Path(kit.os.environ["FAKE_LOG"]).read_text(encoding="utf-8").splitlines() if line.startswith('["loop"')]


def test_the_box_runs_the_trainer_five_times(ours, capsys):
    assert B.run(ours) == 0
    assert ours.steps == ["install-e4b", "packages-e4b", "proof", "data", "rows", "load-e4b", "alpaca", *(f"loop-{n}-log" for n in red.RUNS)]
    seen = dict(logged())
    assert list(seen) == list(red.RUNS) and seen["both"]["GNF4_DECODED_FROM_ROWS"] == "on" and seen["both"]["E4B_TRAIN_PAD_MASK"] == "0" and seen["today"]["GNF4_DECODED_FROM_ROWS"] is None and seen["major-both"]["LAYER_MAJOR"] == "1"
    assert len({x["OUT"] for x in seen.values()}) == 5 and len({x["HF_HOME"] for x in seen.values()}) == 1 and all(x["OMP_NUM_THREADS"] is None for x in seen.values())
    assert "VERDICT one by one: RUNS; layer-major: RUNS" in capsys.readouterr().out and (ours.receipts / "begun.json").is_file() and "2850" in (ours.receipts / "gpuclk.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize("which", list(red.RUNS))
def test_what_one_run_loses_the_others_keep(ours, monkeypatch, which):
    monkeypatch.setenv("FAKE_FAILS", which)
    assert B.run(ours) == B.B.STOPPED and [n for n, _ in logged()] == list(red.RUNS)
    got = {loop: r["verdict"] for loop, r in json.loads((ours.receipts / "dnm_loop_reading.json").read_text(encoding="utf-8"))["loops"].items()}
    lost = {"today": (red.UNREAD, red.RUNS_), "both": (red.FAILS, red.RUNS_), "today-again": (red.RUNS_, red.RUNS_), "major-today": (red.RUNS_, red.UNREAD), "major-both": (red.RUNS_, red.FAILS)}[which]
    assert (got[red.ONE], got[red.MAJOR]) == lost and list(json.loads((ours.receipts / "failed.json").read_text(encoding="utf-8"))) == [which]


@pytest.mark.parametrize(("how", "why"), [("hangs", "time limit"), ("killed", "exit code -9")])
def test_what_our_time_or_a_kill_ended_is_not_the_switches_fault(ours, monkeypatch, how, why):
    monkeypatch.setenv("FAKE_FAILS", f"both {how}")
    monkeypatch.setattr(B, "MOST_S", 6)
    assert B.run(ours) == B.B.STOPPED and [n for n, _ in logged()] == list(red.RUNS)
    got = json.loads((ours.receipts / "dnm_loop_reading.json").read_text(encoding="utf-8"))["loops"]
    assert got[red.ONE]["verdict"] == red.UNREAD and why in got[red.ONE]["why"][0] and got[red.MAJOR]["verdict"] == red.RUNS_


def test_a_stopped_trainer_still_writes_down_what_it_saw(tmp_path):
    """The real program, stopped while it imports or loads: the box's own signal must end it by an exit that Python can clean up after."""
    text = (ROOT / "bench/dnm/dnm_loop.py").read_text(encoding="utf-8")
    assert text.index("signal.signal(signal.SIGTERM") < text.index("import experts4bit_qlora.train as T")
    code = "import signal, sys, time\n" + next(x.strip().split("         #")[0] for x in text.splitlines() if "signal.signal(" in x) + "\ntry:\n    print('up', flush=True); time.sleep(30)\nfinally:\n    print('written', flush=True)"
    p = kit.subprocess.Popen([sys.executable, "-c", code], stdout=kit.subprocess.PIPE, stderr=kit.subprocess.DEVNULL, text=True)
    assert p.stdout.readline() == "up\n"
    p.terminate()
    assert p.stdout.read() == "written\n" and p.wait(10) == 1


def test_without_the_rows_beforehand_each_run_asks_for_them(ours, monkeypatch):
    monkeypatch.setattr(B, "ALPACA", "raise SystemExit(1)")
    assert B.run(ours) == B.B.STOPPED and [n for n, _ in logged()] == list(red.RUNS)
    assert list(json.loads((ours.receipts / "failed.json").read_text(encoding="utf-8"))) == ["alpaca"] and "one by one: RUNS; layer-major: RUNS" in (ours.receipts / "dnm_loop_reading.json").read_text(encoding="utf-8")


def test_when_time_is_short_the_first_runs_have_it(ours, monkeypatch):
    limits, step = [], ours.step

    def noted(name, *a, **k):
        if name.startswith("loop-"):
            limits.append(B.W.LIMIT_S["dnm loop"])
        return step(name, *a, **k)
    monkeypatch.setattr(ours, "step", noted)
    ours.until = time.monotonic() + B.LEAST_S + 200
    assert B.run(ours) == 0 and len(limits) == 5 and all(B.LEAST_S < x <= B.LEAST_S + 200 for x in limits)


def test_a_run_without_its_time_is_not_begun_and_that_is_nobodys_fault(ours, monkeypatch):
    monkeypatch.setattr(B, "LEAST_S", 10_000)
    assert B.run(ours) == B.B.STOPPED and not any(s.startswith("loop-") for s in ours.steps)
    assert {r["verdict"] for r in json.loads((ours.receipts / "dnm_loop_reading.json").read_text(encoding="utf-8"))["loops"].values()} == {red.UNREAD}


def test_the_box_refuses_by_this_plan(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(red, "OPEN", ("the issue",))
    assert B.K.main(["--work", str(tmp_path / "a")], lane=B) == B.B.REFUSED and "not finished: the issue" in capsys.readouterr().out
    monkeypatch.setattr(red, "OPEN", ())
    assert B.K.main(["--work", str(tmp_path / "a"), "--hours", "0.9"], lane=B) == B.B.REFUSED and "1.00 are the least" in capsys.readouterr().out
    monkeypatch.setattr(B.B, "floors", lambda *a, **k: {})
    monkeypatch.setattr(B.K.C, "Net", lambda: type("N", (), {"__enter__": lambda s: kit.whole.Net(), "__exit__": lambda *a: None})())
    given = []
    monkeypatch.setattr(B, "run", lambda b: given.append(b.commits) or 0)
    assert B.K.main(["--work", str(tmp_path / "b")], lane=B) == 0 and given == [json.loads(B.COMMITS.read_text(encoding="utf-8"))]


def test_the_way_there_and_back_takes_this_program(drive, tmp_path):
    drive("loop")                                          # the made-up repository has only the other program
    assert "dnm_loop_box.py" in (tmp_path / "home/dnm/box.txt").read_text(encoding="utf-8")
    assert drive("loop", "twice")[0] == 78


def test_a_copy_of_the_made_up_receipts_is_clean():
    assert copy.deepcopy(clean()) == clean()
