# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 5, without a card: e4b's own trainer taking turns between the arms and the experts against fp32 (bench/dnm/dnm_pad_card.py) on test_dnm_card.py's tiny
model and stand-ins, the reading of made-up receipts with one fault at a time, and the box program. What a card needs for it, no test shows."""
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
import dnm_pad_box as B  # noqa: E402
import dnm_pad_reduce as red  # noqa: E402
import test_dnm_kit as kit  # noqa: E402

box, drive = kit.box, kit.drive
LANE = red.red

# -- on the CPU -----------------------------------------------------------------------------------------------------------------------------------------------
torch = pytest.importorskip("torch")
small = pytest.importorskip("test_dnm_card")
import dnm_pad_card as C  # noqa: E402
from experts4bit_qlora.engines import pad_experts  # noqa: E402

_cpu, checkpoint, card = small._cpu, small.checkpoint, small.card
STARTED = ("E4B_TRAIN_PAD_EXPERTS", "E4B_TRAIN_PAD_MASK", "GNF4_DECODED_FROM_ROWS")


@pytest.fixture()
def rows():
    """Rows whose lengths jump, so that a micro-batch has padding also when its rows are sorted; and here and there four of one length, a micro-batch without any."""
    n = [24 if i % 64 > 59 else 5 + (7 * i) % 13 + 11 * (i % 5 == 0) for i in range(330)]
    ids = [[1 + (7 * i + 3 * j) % (small.layers.VOCAB - 1) for j in range(k)] for i, k in enumerate(n)]
    return [{"input_ids": x, "labels": [-100] * 2 + x[2:]} for x in ids]


@pytest.fixture()
def tiny(card, checkpoint, monkeypatch):
    for key, value in (("MODEL", str(checkpoint)), ("TOKEN_BUDGET", "96"), ("R", "4"), ("ALPHA", "8")):
        monkeypatch.setitem(red.loop.COMMON, key, value)
    monkeypatch.setitem(red.loop.LOOPS, red.MAJOR, {**red.loop.LOOPS[red.MAJOR], "OFFLOAD_PIN": "0"})
    monkeypatch.setattr(red, "GROUPS", {red.ONE: 6, red.MAJOR: 6})
    monkeypatch.setattr(red, "LEAST", 6)
    monkeypatch.setattr(red, "PROFILED", {red.ONE: "", red.MAJOR: ""})
    monkeypatch.setattr(red, "LAYERS", 2)                  # the first and the last of three
    for name in STARTED:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    return card


@pytest.fixture()
def turned(tiny, rows, monkeypatch):
    def go(short, change=lambda T: None):
        with monkeypatch.context() as mine:
            for k, v in red.environment(red.SHORT[short], tiny / "out" / short).items():
                mine.setenv(k, v)
            mine.setattr(sys, "argv", ["dnm_pad_card.py"])
            spec = importlib.util.spec_from_file_location("experts4bit_qlora._train_by_turns", ROOT / "experts4bit_qlora/train.py")
            T = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(T)
            T.DEVICE, T.encode_alpaca = "cpu", lambda tok, split: rows[:300] if split.startswith("train[:") else rows[300:]
            change(T)
            C.turns(short, tiny, T)
        return receipt(tiny, f"turns-{short}.json")
    return go


def receipt(folder, name):
    doc = json.loads((folder / name).read_text(encoding="utf-8"))
    assert doc["e4b"]["of_the_kit"] is True                # these tests run the checkout; the reading asks for the installed package
    return {**doc, "e4b": {"of_the_kit": False}}


CLEAN = {"P": LANE.NEAR_ENOUGH, "Q": LANE.NEAR_ENOUGH}


@pytest.mark.parametrize("short", list(red.SHORT))
def test_the_trainers_own_steps_take_turns_and_each_is_what_its_arm_says(turned, short):
    doc, name = turned(short), red.SHORT[short]
    assert "failed" not in doc and doc["plan"] == red.plan(name) and len(doc["steps"]) == len(doc["plan"]) - 1 and doc["started with"]["LR"] == "0"
    got = red.times(name, doc, CLEAN)
    assert got["verdict"] == "READ" and not got["not counted"] and got["groups"] == 6 and got["cycles"] == 6 * red.PASSES[name], got
    assert not [w for what, s in zip(doc["plan"], doc["steps"]) if what["phase"] == "timed" for w in red.unsound(name, s, doc["groups"][what["group"]])]
    batches = [b for g in doc["groups"] for b in g]
    assert any(r * w == n for r, w, n in batches) and sum(r * w > n for r, w, n in batches) > len(batches) // 2 and all(r * w <= 96 for r, w, _ in batches)
    by = {}
    for what, s in zip(doc["plan"], doc["steps"]):
        by.setdefault((what["group"], what["arm"]), set()).add(round(s["loss"], 9))
    assert all(len(v) == 1 for v in by.values())           # the learning rate is 0, so a group's second pass is its first
    assert len({next(iter(by[g, "A"])) for g in range(8)}) == 8 and got["losses beside A's"]["P"]["furthest"] < 1e-3 and not got["losses beside A's"]["A"]["furthest"]
    norms = {(what["group"], what["arm"]): s["norm"] for what, s in zip(doc["plan"], doc["steps"])}
    assert doc["empty"] == [] and len({norms[g, "A"] for g in range(8)}) > 4 and min(norms.values()) > 0 and max(x["gradient"] for x in got["losses beside A's"].values()) < 0.01          # without a card they may be the same to the last bit
    assert all(v == 0 for v in doc["steps"][0]["path"].values()) is False and got["decoded once"]["A"] == got["decoded once"]["P"] == 0 < got["decoded once"]["Q"] <= got["decoded once"]["C"]
    assert pad_experts.real_places.__module__ == pad_experts.__name__ and pad_experts._NOW is None


def test_a_step_is_seen_that_does_not_follow_its_arm(turned, monkeypatch):
    real = pad_experts._select

    def lazy(module, args, kwargs):
        lazy.n += 1
        return None if lazy.n % 40 == 0 else real(module, args, kwargs)
    lazy.n = 0
    monkeypatch.setattr(pad_experts, "_select", lazy)
    monkeypatch.setattr(pad_experts, "_put_back", lambda m, a, out, put=pad_experts._put_back: None if pad_experts._NOW is None or len(out) == pad_experts._NOW.places else put(m, a, out))
    doc = turned("one")
    got = red.times(red.ONE, doc, CLEAN)
    assert got["changes"][red.DECIDES[0]]["verdict"] == LANE.UNREAD and "were to leave out" in got["changes"][red.DECIDES[0]]["why"][0]


def test_the_trainer_runs_out_of_memory_or_time_and_what_was_done_stays(turned, tiny, monkeypatch):
    real, n = pad_experts._select, [0]

    def fails(module, args, kwargs):
        n[0] += 1
        if n[0] == 250:
            raise torch.cuda.OutOfMemoryError("stand-in")
        return real(module, args, kwargs)
    monkeypatch.setattr(pad_experts, "_select", fails)
    with pytest.raises(SystemExit, match="smaller micro-batches"):
        turned("one", lambda T: setattr(T, "_MIN_TOKEN_BUDGET", 16))
    doc = receipt(tiny, "turns-one.json")
    assert doc["failed"].startswith("SystemExit") and 5 < len(doc["steps"]) < len(doc["plan"]) and all("step_wall_ms" in s for s in doc["steps"])
    assert red.times(red.ONE, doc, CLEAN)["verdict"] == LANE.UNREAD


def test_the_profiles_are_of_their_own_arm(turned, monkeypatch, tiny):
    monkeypatch.setattr(red, "PROFILED", {red.ONE: "PQ", red.MAJOR: ""})
    doc = turned("one")
    assert list(doc["profiles"]) == ["P", "Q"] and all((tiny / f"dnm-pad-profile-{a}.json").is_file() for a in "PQ") and red.times(red.ONE, doc, CLEAN)["verdict"] == "READ"
    assert doc["usual"] in range(red.WARM, red.WARM + 6) and [w["arm"] for w in doc["plan"][-7:]] == list("PPPQQQA")


@pytest.fixture()
def paired(tiny, rows, monkeypatch):
    import experts4bit_qlora.train as T
    monkeypatch.setattr(T, "encode_alpaca", lambda tok, split: rows)

    def go(**k):
        C.pairs(tiny, T, **k)
        return receipt(tiny, "dnm-pad-pairs.json")
    return go


def test_the_experts_without_the_padding_are_as_near_to_fp32(paired):
    doc = paired()
    got = red.gradients(doc)
    assert got["verdict"] == "READ", got["why"]
    assert {a: r["verdict"] for a, r in got["arms"].items()} == CLEAN, got["arms"]
    assert doc["layers"] == [0, 2] and doc["layer_passes"] == 2 * 2 * red.PAIRS and len(doc["pairs"]) == red.PAIRS and got["planted"]["reads"] == pytest.approx(0.1, abs=0.03)
    assert doc["counts"]["P"]["left out"] == doc["counts"]["Q"]["left out"] == 2 * sum(b["padding"] for p in doc["pairs"] for b in p["batches"]) > 0 == doc["counts"]["A"]["left out"]
    assert doc["counts"]["Q"]["decoded_dgrad"] and not doc["counts"]["P"]["decoded_fwd"]
    doc["counts"]["Q"].update(kernel=2 * doc["layer_passes"], decoded_dgrad=0, decoded_fwd=0)
    assert not red.pairs_unread(doc)                       # these micro-batches are short, and may stay on today's route
    for b in doc["pairs"][0]["batches"]:
        b.update(positions=2048 + b["padding"])
    assert "were to be decoded once" in red.pairs_unread(doc)[0]
    assert len({n for p in doc["pairs"] for n in p["places in the stream"]}) == 2 * red.PAIRS
    doc["pairs"][1]["places in the stream"][0] = red.ACCUM * (red.WARM + red.GROUPS[red.ONE]) - 1
    assert red.pairs_unread(doc)[0] == "pair 2: the times have one of its micro-batches"
    assert {g: len(v) for g, v in doc["others"].items()} == dict.fromkeys(red.PASSED, 4) and all(c["P"] < 0.05 for g in doc["others"].values() for c in g.values())
    assert "E4B_TRAIN_PAD_EXPERTS" not in C.os.environ and set(LANE.ARMS) == {"A", "B", "C", "E"} and pad_experts._NOW is None


def test_an_arm_that_leaves_a_token_out_is_seen(paired, monkeypatch):
    real = pad_experts.real_places
    monkeypatch.setattr(pad_experts, "real_places", lambda mask: pad_experts.RealPlaces(real(mask).index[:-1], mask.numel()))
    doc = paired()
    assert any("places were left out" in w for w in red.pairs_unread(doc))          # the count names it, and without the count the distances do
    for arm in "PQ":
        doc["counts"][arm]["left out"] = 2 * sum(b["padding"] for p in doc["pairs"] for b in p["batches"])
    assert {r["verdict"] for r in red.gradients(doc)["arms"].values()} == {LANE.WORSE}


def test_a_deadline_keeps_the_pairs_that_are_done(paired, monkeypatch):
    doc = paired(until=0)
    assert doc["ended"] == "the deadline" and not doc["pairs"] and "0 pairs are done" in red.pairs_unread(doc)[0] and red.gradients(doc)["verdict"] == LANE.UNREAD


# -- the reading -------------------------------------------------------------------------------------------------------------------------------------------------
MS = {"A": 1600.0, "C": 1450.0, "P": 1200.0, "Q": 1100.0}


def made(name=red.ONE, **ms_):
    """The receipt of a clean run: micro-batches of 25 rows and 152 places, with more and less padding."""
    plan, passes, by = red.plan(name), LANE.LAYERS * red.ACCUM, {**MS, **ms_}
    groups = [[[25, 152, 1900 + 20 * g], [20, 190, 1800 - 10 * g]] for g in range(red.WARM + red.GROUPS[name])]
    steps = []
    for i, what in enumerate(plan[:-1]):
        a, g = what["arm"], what["group"] or 0
        _, once, mask = red.ARMS[a]
        out = red.left_out(a)
        steps.append({"arm": a, "norm": 2.0 + 0.1 * g + 0.001 * "ACPQ".index(a), "alloc_retries": 0, "foreign": 1.0, "peak": 25e9 - 1e9 * out, "loss": 1.5 + 0.01 * g + 0.001 * "ACPQ".index(a), "step_wall_ms": red.ACCUM * (by[a] + 3 * g + i % 3), "path": {"loop": 5 * (not out), "padded": 9},
                      "counts": {"kernel": 2 * passes * (not once), "decoded_dgrad": 2 * passes * once, "decoded_fwd": 4 * passes * once, "dense": 0, "loop": 0, "masked": 2 * passes * mask, "unmasked": 2 * passes * (not mask),
                                 "padded calls": 2 * passes * out, "left out": 2 * LANE.LAYERS * (red.places(groups[g]) - red.tokens(groups[g])) * out}})
    return {"loop": name, "e4b": {"of_the_kit": False}, "plan": plan, "empty": [], "steps": steps, "groups": groups, "span": [100.0, 200.0]}


def says(doc, near=CLEAN, name=red.ONE):
    got = red.times(name, doc, near)
    return {k: v["verdict"] for k, v in got["changes"].items()} or got["why"][0]


def timed(doc, arm, some=slice(None)):
    return [s for what, s in zip(doc["plan"], doc["steps"]) if what["phase"] == "timed" and what["arm"] == arm][some]


def test_a_clean_run_answers_every_question():
    for name in red.SHORT.values():
        got = red.times(name, made(name), CLEAN)
        assert {k: v["verdict"] for k, v in got["changes"].items()} == dict.fromkeys(red.CHANGES, LANE.PAYS) and got["groups"] == red.GROUPS[name] and got["cycles"] == red.GROUPS[name] * red.PASSES[name]
        first = got["changes"][red.DECIDES[0]]
        assert first["saves_ms"][0] == pytest.approx(400, abs=2) and first["share"] == pytest.approx(0.25, abs=0.01) and got["peak_gb"] == {"A": 25.0, "C": 25.0, "P": 24.0, "Q": 24.0}
        assert got["tokens a second"]["P"] > got["tokens a second"]["A"] and got["adapters' way"]["A"]["loop"] and not got["adapters' way"]["P"]["loop"] and got["positions"] == 3800
    assert says(made(P=1580.0))[red.DECIDES[0]] == LANE.LITTLE and says(made(P=1600.0))[red.DECIDES[0]] == LANE.NOTHING and says(made(P=1700.0))[red.DECIDES[0]] == LANE.COSTS


def test_without_a_clean_gradient_there_is_a_time_and_no_yes():
    for near, first, second in (({}, "NO YES", "NO YES"), ({**CLEAN, "P": LANE.WORSE}, "NO YES", LANE.PAYS), ({**CLEAN, "Q": LANE.UNCLEAR}, LANE.PAYS, "NO YES")):
        got = red.times(red.ONE, made(), near)["changes"]
        assert (got[red.DECIDES[0]]["verdict"], got[red.DECIDES[1]]["verdict"], got["the two earlier switches"]["verdict"]) == (first, second, LANE.PAYS) and got[red.DECIDES[0]]["saves_ms"][0] > 300


FAULTS = {"the mask came back": ("Q", lambda s: s["counts"].update(masked=s["counts"]["unmasked"], unmasked=0)), "the other route": ("P", lambda s: s["counts"].update(kernel=0, decoded_dgrad=s["counts"]["kernel"], decoded_fwd=2 * s["counts"]["kernel"])),
          "the plain loop": ("P", lambda s: s["counts"].update(loop=1)), "padding computed": ("P", lambda s: s["counts"].update({"left out": s["counts"]["left out"] - 1})), "padding left out": ("C", lambda s: s["counts"].update({"padded calls": 1})),
          "a loss that is none": ("P", lambda s: s.update(loss=float("nan"))), "another loss": ("Q", lambda s: s.update(loss=1.2 * s["loss"])),
          "nothing decoded once": ("C", lambda s: s["counts"].update(kernel=s["counts"]["decoded_dgrad"], decoded_dgrad=0, decoded_fwd=0)), "nothing decoded once without the padding": ("Q", lambda s: s["counts"].update(kernel=s["counts"]["decoded_dgrad"], decoded_dgrad=0, decoded_fwd=0)),
          "decoded in the backward only": ("Q", lambda s: s["counts"].update(decoded_fwd=0)), "another gradient": ("P", lambda s: s.update(norm=1.2 * s["norm"])), "no gradient": ("Q", lambda s: s.update(norm=0.0))}


@pytest.mark.parametrize("fault", FAULTS)
def test_one_step_with_a_fault_takes_its_arms_answers_and_no_others(fault):
    arm, do = FAULTS[fault]
    doc = made()
    do(timed(doc, arm)[31])                                # a step of group 9, whose first micro-batch has 2,080 tokens
    assert says(doc) == {k: LANE.UNREAD if arm in v else LANE.PAYS for k, v in red.CHANGES.items()}
    doc = made()
    timed(doc, "A")[7]["counts"]["kernel"] -= 1
    assert "do not show its route" in says(doc)


def test_a_short_micro_batch_may_stay_on_todays_route():
    group = [[25, 152, 1900], [20, 190, 1800]]
    step = {**timed(made(), "Q")[0]}
    step["counts"] = {**step["counts"], "kernel": step["counts"]["decoded_dgrad"], "decoded_dgrad": 0, "decoded_fwd": 0}
    assert red.unsound(red.ONE, step, made()["groups"][red.WARM]) == [] and red.must_decode(48, [1900, 1800]) == 0 and red.must_decode(48, [2048, 1800]) == 96
    step = {**timed(made(), "C")[0]}                       # with its padding the same one is long
    step["counts"] = {**step["counts"], "kernel": step["counts"]["decoded_dgrad"], "decoded_dgrad": 0, "decoded_fwd": 0}
    assert ["decoded once" in w for w in red.unsound(red.ONE, step, group)] == [True]


def test_the_mean_loss_has_a_bar_of_its_own():
    doc = made()
    for s in timed(doc, "P"):
        s["loss"] *= 1.04
    assert says(doc)[red.DECIDES[0]] == LANE.UNREAD and says(doc)[red.DECIDES[1]] == LANE.PAYS


def test_a_cycle_that_does_not_count_is_left_out_and_too_few_are_none():
    def counted(do, groups):
        doc = made(red.MAJOR)
        for what, s in zip(doc["plan"], doc["steps"]):
            if what["phase"] == "timed" and what["group"] - red.WARM < groups:
                do(s)
        return red.times(red.MAJOR, doc, CLEAN)
    guard = lambda s: s["counts"].update({k: 2 * v for k, v in s["counts"].items() if k in ("masked", "unmasked")})  # noqa: E731
    busy = lambda s: s.update(foreign=20.0)  # noqa: E731
    for do in (guard, busy):
        assert len(counted(do, 4)["not counted"]) == 4 and counted(do, 4)["verdict"] == "READ"
        got = counted(do, 5)
        assert got["verdict"] == LANE.UNREAD and got["why"][0].startswith("15 groups of rows count") and len(got["not counted"]) == 5
    doc = made()                                           # one pass of a group is lost, and its other one is there
    for s in doc["steps"][8:12]:
        guard(s)
    got = red.times(red.ONE, doc, CLEAN)
    assert not got["allocation retries"]["A"] and got["groups"] == 24 and got["cycles"] == 47 and got["changes"][red.DECIDES[0]]["verdict"] == LANE.PAYS


def test_when_there_are_no_times():
    doc = made()
    for change, why in (({"steps": []}, "no step"), ({"steps": [], "failed": "x"}, "x"), ({"e4b": {"of_the_kit": True}}, "another e4b"), ({"plan": doc["plan"][1:]}, "not the plan's"), ({"empty": None}, "to begin with values"), ({"empty": ["x.lora_B"]}, "x.lora_B"), ({"steps": doc["steps"][:8 + 4 * 15]}, "15 groups")):
        assert why in says({**doc, **change})
    assert says(None) == "no receipt"
    assert set(says({**doc, "steps": doc["steps"][:8 + 4 * 16 + 2], "failed": "the time was over"}).values()) == {LANE.PAYS}          # sixteen groups are enough, whatever came later


def test_every_arm_has_every_place_and_every_neighbour_equally_often():
    for name in red.SHORT.values():
        orders = [red.plan(name)[8 + i:12 + i] for i in range(0, 4 * red.GROUPS[name] * red.PASSES[name], 4)]
        assert all(len({s["group"] for s in o}) == 1 for o in orders)
        places = [[s["arm"] for s in o].index(a) for o in orders for a in red.ARMS]
        assert {places[i::4].count(k) for i in range(4) for k in range(4)} == {len(orders) // 4}
        behind = [(x["arm"], y["arm"]) for o in orders for x, y in zip(o, o[1:])]
        assert {behind.count(b) for b in behind} == {len(orders) // 4} and len(set(behind)) == 12
    assert LANE.interval([1.0] * 24)[0] == LANE.interval([1.0] * 16)[0] == 1.0 and all(n - 1 in LANE.T95 for n in range(red.LEAST, 25))


def test_the_runs_are_the_trainers_own_variables():
    text = (ROOT / "experts4bit_qlora/train.py").read_text(encoding="utf-8") + (ROOT / "experts4bit_qlora/census.py").read_text(encoding="utf-8") + (ROOT / "experts4bit_qlora/engines/pad_experts.py").read_text(encoding="utf-8")
    for name in red.SHORT.values():
        env = red.environment(name, "/x")
        assert all(f'"{k}"' in text for k in env) and env["LR"] == "0" and env["STEPS"] == str(len(red.plan(name))) and not {"GNF4_DECODED_FROM_ROWS", "E4B_TRAIN_PAD_MASK"} & set(env)


def test_the_plan_says_what_the_program_does():
    text = re.sub(r"\s+", " ", (ROOT / "bench/dnm" / red.PLAN).read_text(encoding="utf-8"))
    percent = lambda x: f"{x:.0%}".replace("%", " %")  # noqa: E731
    for value in (*(f"`{k}={v}`" for k, v in (*red.OUT.items(), *LANE.LONG.items(), *LANE.BARE.items())), f"{red.GROUPS[red.ONE]} groups", f"{red.GROUPS[red.MAJOR]} groups", f"at least {red.LEAST} groups", percent(LANE.SHARE), percent(LANE.ALIKE), percent(LANE.ALIKE_MEAN),
                  f"{red.PAIRS} pairs", f"at least {LANE.PAIRS_LEAST}", f"{LANE.FOREIGN:.0f} cores", f"less than {B.NEEDS_S:,} s", f"less than {B.LEAST_S} s", *(f"{most:,} s" for _, most in B.PARTS.values()),
                  *(f"`{v}`" for v in (LANE.PAYS, LANE.LITTLE, LANE.NOTHING, LANE.COSTS, LANE.UNREAD, "NO YES", LANE.NEAR_ENOUGH, LANE.WORSE, LANE.UNCLEAR))):
        assert value in text, value
    for name, commit in json.loads(B.COMMITS.read_text(encoding="utf-8")).items():
        assert f"{name} `{commit}`" in text


# -- the box ----------------------------------------------------------------------------------------------------------------------------------------------------
PROGRAM = """
import json, os, sys, shutil
a = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as fh:
    fh.write(json.dumps(["pad", a[0], {k: os.environ.get(k) for k in ("STEPS", "LR", "E4B_TRAIN_PAD_EXPERTS", "LAYER_MAJOR", "OUT", "OMP_NUM_THREADS", "CUBLAS_WORKSPACE_CONFIG", "TOKEN_BUDGET")}]) + "\\n")
if os.environ.get("FAKE_FAILS") == a[0]:
    sys.exit("it stopped")
name = {"pairs": "dnm-pad-pairs"}.get(a[0], a[0])
shutil.copy(os.environ["FAKE_CHECK"] + f"/{name}.json", a[2])
"""


@pytest.fixture()
def ours(box, tmp_path, monkeypatch):
    monkeypatch.setattr(B.L, "ALPACA", "print(52002)")
    (box.kit / "bench/dnm").mkdir()
    (box.kit / "bench/dnm/dnm_pad_card.py").write_text(PROGRAM, encoding="utf-8")
    (made_ := tmp_path / "made").mkdir()
    for name, doc in (("turns-one", made()), ("turns-major", made(red.MAJOR)), ("dnm-pad-pairs", {"failed": "made up"})):
        (made_ / f"{name}.json").write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setenv("FAKE_CHECK", str(made_))
    monkeypatch.setattr(B.K, "WATCH", [sys.executable, "-c", "print('2850, 60, 500.0')"])
    monkeypatch.setitem(B.W.LIMIT_S, "dnm pad", 1500)
    box.until = time.monotonic() + 3600
    return box


def test_a_busy_host_is_refused_at_the_door(tmp_path, monkeypatch):
    (stat := tmp_path / "stat").write_text("cpu  100 0 50 900 5 0 0 0 0 0\ncpu0 1 1 1 1\n", encoding="utf-8")
    monkeypatch.setattr(B.time, "sleep", lambda s: stat.write_text("cpu  400 0 150 990 5 0 0 0 0 0\n", encoding="utf-8"))
    monkeypatch.setattr(B.os, "sysconf", lambda what: 100, raising=False)
    monkeypatch.setattr(B.time, "monotonic", iter((10.0, 12.0)).__next__)
    assert B.busy(stat) == 2.0
    for cores, fits in ((LANE.FOREIGN, True), (LANE.FOREIGN + 0.1, False)):
        monkeypatch.setattr(B, "busy", lambda c=cores: c)
        if fits:
            assert B.door() == {"others_cores": cores}
        else:
            with pytest.raises(B.B.Refusal, match="cores busy"):
                B.door()


def logged():
    return {x[1]: x[2] for x in map(json.loads, Path(kit.os.environ["FAKE_LOG"]).read_text(encoding="utf-8").splitlines()) if x[0] == "pad"}


def test_the_box_runs_its_three_parts(ours, capsys):
    assert B.run(ours) == 0
    assert ours.steps == ["install-e4b", "packages-e4b", "proof", "data", "rows", "load-e4b", "alpaca", *(f"{n}-log" for n in B.PARTS)]
    seen = logged()
    assert list(seen) == list(B.PARTS) and seen["turns-one"]["STEPS"] == str(len(red.plan(red.ONE))) and seen["turns-major"]["LAYER_MAJOR"] == "1" and seen["turns-one"]["LAYER_MAJOR"] is None
    assert all(seen[n]["E4B_TRAIN_PAD_EXPERTS"] == "0" and seen[n]["LR"] == "0" and seen[n]["OMP_NUM_THREADS"] is None for n in ("turns-one", "turns-major"))
    assert seen["pairs"]["E4B_TRAIN_PAD_EXPERTS"] is None and seen["pairs"]["OMP_NUM_THREADS"] and seen["pairs"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8" and seen["pairs"]["TOKEN_BUDGET"] == "4096"
    assert "VERDICT gradients: NOT READ (made up); one by one: leaving the padding out NO YES (400" in capsys.readouterr().out and (ours.receipts / "begun.json").is_file()


@pytest.mark.parametrize("which", list(B.PARTS))
def test_what_one_part_loses_the_others_keep(ours, monkeypatch, which):
    monkeypatch.setenv("FAKE_FAILS", which)
    assert B.run(ours) == B.B.STOPPED and list(logged()) == list(B.PARTS) and list(json.loads((ours.receipts / "failed.json").read_text(encoding="utf-8"))) == [which]
    got = json.loads((ours.receipts / "dnm_pad_reading.json").read_text(encoding="utf-8"))["times"]
    assert {n: t["verdict"] for n, t in got.items()} == {n: LANE.UNREAD if which == f"turns-{short}" else "READ" for short, n in red.SHORT.items()}


def test_a_part_without_its_time_is_not_begun(ours, monkeypatch):
    monkeypatch.setattr(B, "LEAST_S", 10_000)
    assert B.run(ours) == B.B.STOPPED and not any(s.startswith(("turns", "pairs")) for s in ours.steps)


def test_the_box_refuses_by_this_plan(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(red, "OPEN", ("the issue",))
    assert B.K.main(["--work", str(tmp_path / "a")], lane=B) == B.B.REFUSED and "not finished: the issue" in capsys.readouterr().out
    monkeypatch.setattr(red, "OPEN", ())
    assert B.K.main(["--work", str(tmp_path / "a"), "--hours", "0.9"], lane=B) == B.B.REFUSED and "1.00 are the least" in capsys.readouterr().out


def test_the_way_there_and_back_takes_this_program(drive, tmp_path):
    drive("pad")                                           # the made-up repository has only the other program
    assert "dnm_pad_box.py" in (tmp_path / "home/dnm/box.txt").read_text(encoding="utf-8")


def test_a_copy_of_the_made_up_receipt_is_clean():
    assert copy.deepcopy(made()) == made()
