# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 13, without a card: dnm_keep_card.py's turns on test_dnm_card.py's tiny model by e4b's own trainer, the reading of made-up receipts, and the box program. What
test_dnm_pad.py and test_dnm_bucket.py show of the shared parts is not shown again. What a kept layer saves on a card, no test shows."""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench" / "dnm"), str(ROOT / "bench" / "wholeruns")]
import dnm_bucket_reduce as before  # noqa: E402
import dnm_keep_box as B  # noqa: E402
import dnm_keep_reduce as red  # noqa: E402
import dnm_pad_reduce as earlier  # noqa: E402
import test_dnm_kit as kit  # noqa: E402

box, drive, own, LANE = kit.box, kit.drive, red.own, red.red
torch = pytest.importorskip("torch")
small = pytest.importorskip("test_dnm_card")
padded = pytest.importorskip("test_dnm_pad")
import dnm_keep_card as N  # noqa: E402

layers, C = small.layers, N.C
_cpu, checkpoint, card, rows = small._cpu, small.checkpoint, small.card, padded.rows
CLEAN = dict.fromkeys("CPQ", red.SAME)
SHORT, LONG = red.BYTES[red.USUAL], red.BYTES[red.FULL]
SWITCHES = (*padded.STARTED, "NF4_QLORA_PAD_BUCKETS", red.KEEP, "NF4_QLORA_COMPACT_DELTA", "E4B_TRAIN_DETERMINISTIC", "E4B_TRAIN_DET_GATHER", "CUBLAS_WORKSPACE_CONFIG")


@pytest.fixture()
def tiny(card, checkpoint, monkeypatch):
    from experts4bit_qlora.engines import train_determinism
    from torch.utils import deterministic
    for key, value in (("MODEL", str(checkpoint)), ("R", "4"), ("ALPHA", "8")):
        monkeypatch.setitem(red.loop.COMMON, key, value)
    monkeypatch.setattr(red, "BUDGET", {red.FULL: 96, red.USUAL: 72, LONG: 96, SHORT: 72})
    monkeypatch.setattr(red, "GB", {"P": layers._limit(layers.describe_moe(checkpoint), layers._setup(), 72, 1, first=False), "C": 50.0})
    monkeypatch.setattr(red, "ADAPTERS", 12 * layers.LAYERS)
    for name, value in (("GROUPS", {red.USUAL: 6, red.FULL: 6, LONG: 2, SHORT: 2}), ("LEAST", 6)):
        monkeypatch.setattr(own, name, value)
    for name in SWITCHES:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setitem(train_determinism.STATE, "enabled", False)
    monkeypatch.setattr(deterministic, "fill_uninitialized_memory", deterministic.fill_uninitialized_memory)
    return card


def ran(short, tiny, rows, monkeypatch, change=lambda T: None):
    """The card's program from its own door, with the trainer that such a process has."""
    with monkeypatch.context() as mine:
        for k, v in red.environment(own.SHORT[short], tiny / "out" / short).items():
            mine.setenv(k, v)
        mine.setattr(sys, "argv", ["dnm_keep_card.py"])
        spec = importlib.util.spec_from_file_location("experts4bit_qlora._train_with_kept_layers", ROOT / "experts4bit_qlora/train.py")
        T = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(T)
        T.DEVICE, T.encode_alpaca = "cpu", lambda tok, split: rows[:300] if split.startswith("train[:") else rows[300:]
        change(T)
        import experts4bit_qlora
        mine.setattr(experts4bit_qlora, "train", T, raising=False)
        with mock.patch.dict(sys.modules, {"experts4bit_qlora.train": T}), mock.patch.object(C.signal, "signal"), mock.patch.object(C.W, "kit_last"):
            assert N.main([f"turns-{short}", "--out", str(tiny)]) == 0
    return padded.receipt(tiny, f"turns-{short}.json")


@pytest.mark.parametrize("short", ["2048", "4096"])
def test_the_steps_take_turns_and_only_two_arms_keep_layers(tiny, rows, monkeypatch, short):
    name = own.SHORT[short]
    doc = ran(short, tiny, rows, monkeypatch)
    got = red.times(name, doc, CLEAN)
    assert got["verdict"] == "READ" and got["groups"] == 6 and got["cycles"] == 12 and not got["not counted"], got
    assert all(v["verdict"] not in (LANE.UNREAD, "NO YES", red.OVER) for v in got["changes"].values()), got["changes"]
    timed = [(w["arm"], w["group"], s) for w, s in zip(doc["plan"], doc["steps"]) if w["phase"] == "timed"]
    assert all(s["kept"] == ([layers.LAYERS] * 2 if a == "C" else [0, 0]) for a, _, s in timed if a != "P") and {n for a, _, s in timed for n in s["kept"] if a == "P"} > {1} and got["layers kept"]["C"] == layers.LAYERS
    assert max(r * w for g in doc["groups"] for r, w, _ in g) <= red.BUDGET[name] and all(x["furthest"] < 1e-6 and x["gradient"] < 1e-6 for x in got["losses beside A's"].values())
    assert C.red is earlier and set(earlier.ARMS) == set("ACPQ") and red.KEEP not in {k for m in (earlier, before.pad) for env, *_ in m.ARMS.values() for k in env} and earlier.plan is not own.plan and earlier.ORDERS != own.ORDERS          # the earlier plans are as they were


@pytest.mark.parametrize("short", ["bytes2048", "bytes4096"])
def test_the_gradients_are_the_same_bytes_and_a_changed_one_is_seen(tiny, rows, monkeypatch, short):
    doc = ran(short, tiny, rows, monkeypatch)
    got = red.same(own.SHORT[short], doc)
    assert got["verdict"] == "READ" and got["arms"] == CLEAN and got["groups"] == 4 and all(any(map(sum, ns)) for ns in got["layers kept"].values()), got

    def off(T):
        keep = T._keep_layers

        def wrong(model, gb):
            kept = keep(model, gb)
            p = next(p for n, p in model.named_parameters() if n.endswith("gate_up_lora_A"))
            p.register_hook(lambda g: g * (1.01 if any(kept.on) or getattr(wrong, "on", False) else 1))
            model.model.register_forward_hook(lambda *a: setattr(wrong, "on", model._e4b_kept_layers.last[1] > 0) if model.training else None)
            return kept
        T._keep_layers = wrong
    other = red.same(own.SHORT[short], ran(short, tiny, rows, monkeypatch, off))
    assert other["arms"] == {"C": red.OTHER, "P": red.OTHER, "Q": red.SAME}, other


# -- the reading ------------------------------------------------------------------------------------------------------------------------------------------------
MS = {"A": 660.0, "C": 590.0, "P": 625.0, "Q": 660.0}
KEPT = {"C": [17, 15], "P": [7, 5]}


def made(name=red.USUAL, **ms_):
    by, plan, steps, groups, L = {**MS, **ms_}, red.plan(name), [], [], LANE.LAYERS
    for g in range(own.WARM + own.GROUPS[name]):
        groups.append([[20, 95, 1400 + g], [10, 100, 1000]] if red.BUDGET[name] == 2048 else [[25, 152, 2100 + 20 * g], [20, 190, 1800 - 10 * g]])
    for i, what in enumerate(plan[:-1]):
        a, g = what["arm"], groups[what["group"] or 0]
        kept = KEPT.get(a, [0, 0])
        runs, away = [2 * L - n for n in kept], [r * w - n for r, w, n in g]
        steps.append({"arm": a, "norm": 2.0, "alloc_retries": 0, "foreign": 1.0, "peak": 24e9 + 3e9 * (a == "C"), "reserved": 29e9, "loss": 1.5, "step_wall_ms": own.ACCUM * (by[a] + 3 * (what["group"] or 0) + i % 3), "kept": kept,
                      "gradients": {"sha256": f"{what['group']}", "adapters": red.ADAPTERS, "without": 0} if what["phase"] == "bytes" else None,
                      "path": {"loop": 0, "grouped_mm": 0, "padded": 0, "padded_bucketed": 2 * sum(runs)},
                      "counts": {"kernel": 0, "decoded_dgrad": 4 * L, "decoded_fwd": 2 * sum(runs), "dense": 0, "loop": 0, "masked": 0, "unmasked": sum(runs), "padded calls": sum(r for r, x in zip(runs, away) if x), "left out": sum(r * x for r, x in zip(runs, away))}})
    return {"loop": name, "e4b": {"of_the_kit": False}, "plan": plan, "empty": [], "steps": steps, "groups": groups, "span": [100.0, 200.0]}


def says(doc, bytes_=CLEAN, name=red.USUAL):
    got = red.times(name, doc, bytes_)
    return {k: v["verdict"] for k, v in got["changes"].items()} or got["why"][0]


def of(doc, arm, phase="timed"):
    return [s for w, s in zip(doc["plan"], doc["steps"]) if w["arm"] == arm and w["phase"] == phase]


def test_a_clean_run_says_what_kept_layers_save():
    for name in (red.USUAL, red.FULL):
        got = red.times(name, made(name), CLEAN)
        assert {k: v["verdict"] for k, v in got["changes"].items()} == {"layers kept under 28 GB": LANE.PAYS, "layers kept under 26 GB": LANE.PAYS, "A once more": LANE.NOTHING}, got
        assert got["layers kept"] == {"P": 6.0, "C": 16.0} and got["peak_gb"]["C"] == 27.0 and got["reserved_gb"] == 29.0 and got["changes"]["layers kept under 28 GB"]["share"] == pytest.approx(0.1, abs=0.006)
    assert says(made(C=660.0))["layers kept under 28 GB"] == LANE.NOTHING and says(made(C=700.0))["layers kept under 28 GB"] == LANE.COSTS
    assert says(made(Q=640.0))["layers kept under 26 GB"] == LANE.LITTLE and says(made(Q=680.0))["layers kept under 26 GB"] == LANE.LITTLE and says(made(Q=640.0))["layers kept under 28 GB"] == LANE.PAYS          # the clock is not finer than what A once more says
    got = says(made(), {**CLEAN, "C": red.OTHER})
    assert got["layers kept under 28 GB"] == "NO YES" and got["layers kept under 26 GB"] == LANE.PAYS and set(says(made(), {}).values()) == {"NO YES"}          # and without the gradients' part there is no yes at all


@pytest.mark.parametrize("bad", [red.USUAL, red.FULL])
def test_each_budgets_times_need_that_budgets_gradients(tmp_path, bad):
    docs = {short: made(name) for short, name in own.SHORT.items()}
    turns = docs[next(s for s, n in own.SHORT.items() if n == red.BYTES[bad])]
    next(s for w, s in zip(turns["plan"], turns["steps"]) if w["arm"] == "C")["gradients"]["sha256"] = "another"
    for short, doc in docs.items():
        (tmp_path / f"turns-{short}.json").write_text(json.dumps(doc))
    times = red.reading(tmp_path)["times"]
    for name in (red.USUAL, red.FULL):
        said = {k: v["verdict"] for k, v in times[name]["changes"].items()}
        assert said["layers kept under 28 GB"] == ("NO YES" if name == bad else LANE.PAYS) and said["layers kept under 26 GB"] == LANE.PAYS, (name, said)


def test_over_its_limit_an_arm_gets_no_yes():
    usual = says(made())
    for phase, n in (("timed", 5), ("warm", 0)):
        doc = made()
        of(doc, "C", phase)[n]["peak"] = 28.01e9
        assert says(doc) == {**usual, "layers kept under 28 GB": red.OVER}
    doc = made()
    of(doc, "C")[5].update(peak=31e9)
    for s in doc["steps"][own.WARM * 4 + 20:own.WARM * 4 + 24]:
        s["foreign"] = 40.0                                            # the group doesn't count, and its memory does
    assert red.times(red.USUAL, doc, CLEAN)["cycles"] == 47 and says(doc) == {**usual, "layers kept under 28 GB": red.OVER}


@pytest.mark.parametrize("at", [41, 190])
def test_a_step_that_ran_out_of_memory_says_whose_it_was(at):
    usual = says(made()) if at == 190 else dict.fromkeys(own.CHANGES, LANE.UNREAD)
    for arm in own.ARMS:
        doc = {**made(), "failed": "SystemExit: a step ran out of memory, and the trainer would go on with smaller micro-batches"}
        i = next(i for i in range(at, len(doc["steps"])) if doc["plan"][i]["arm"] == arm)
        doc["steps"] = doc["steps"][:i]
        want = {k: red.OVER if v[1] == arm else LANE.UNREAD if arm in "AQ" else usual[k] for k, v in own.CHANGES.items()}
        assert says(doc) == want, arm
    assert says({**made(), "failed": "SystemExit: stopped from outside"}) == says(made())


def test_what_a_step_behind_kept_layers_takes_more_is_said():
    doc = made()
    for i, s in enumerate(doc["steps"]):
        if doc["plan"][i]["arm"] in "AQ" and doc["plan"][i - 1]["arm"] in "CP":
            s["step_wall_ms"] += 2 * 9.0
    got = red.times(red.USUAL, doc, CLEAN)["follows kept layers_ms"]
    assert got["cycles"] == 36 and got["ms"] == pytest.approx(9.0, abs=0.6), got


#: {what is wrong: (the arm, what its step then says)}
FAULTS = {"a layer kept where none was asked for": ("Q", lambda s: s.update(kept=[1, 0])), "a kept layer that ran twice": ("C", lambda s: s["counts"].update(unmasked=s["counts"]["unmasked"] + 1)), "a mask": ("P", lambda s: s["counts"].update(masked=1)),
          "padding in the experts": ("C", lambda s: s["counts"].update({"left out": s["counts"]["left out"] - 1})), "one block": ("P", lambda s: s["path"].update(padded=1, padded_bucketed=s["path"]["padded_bucketed"] - 1)),
          "a backward too few": ("Q", lambda s: s["counts"].update(decoded_dgrad=s["counts"]["decoded_dgrad"] - 1)), "a call too few": ("C", lambda s: s["path"].update(padded_bucketed=s["path"]["padded_bucketed"] - 1)),
          "one micro-batch without a word": ("P", lambda s: s.update(kept=[7])), "a loss that is none": ("C", lambda s: s.update(loss=None))}


@pytest.mark.parametrize("fault", FAULTS)
def test_one_step_with_a_fault_takes_its_arms_answers(fault):
    arm, do = FAULTS[fault]
    if fault != "a loss that is none":
        doc = made()
        do(of(doc, arm)[31])
        got = says(doc)
        assert {k for k, v in got.items() if v == LANE.UNREAD} == {k for k, v in own.CHANGES.items() if arm in v or arm == "Q"}, got
    doc = made(LONG)
    do(of(doc, arm, "bytes")[3])
    assert red.same(LONG, doc)["verdict"] == LANE.UNREAD and red.same(LONG, doc)["why"][0].startswith(f"{arm}: "), red.same(LONG, doc)


def test_a_long_micro_batchs_products_have_to_be_decoded_once():
    doc = made(red.FULL)
    of(doc, "C")[0]["counts"].update(kernel=2 * LANE.LAYERS + 1, decoded_dgrad=2 * LANE.LAYERS - 1)
    assert says(doc, name=red.FULL)["layers kept under 28 GB"] == LANE.UNREAD
    of(doc, "C")[0]["counts"].update(kernel=2 * LANE.LAYERS, decoded_dgrad=2 * LANE.LAYERS)
    assert says(doc, name=red.FULL)["layers kept under 28 GB"] == LANE.PAYS


def test_the_bytes_are_read_only_if_a_step_repeats_itself():
    assert red.same(LONG, made(LONG))["arms"] == CLEAN == red.same(SHORT, made(SHORT))["arms"] and red.same(LONG, None)["verdict"] == LANE.UNREAD == red.same(LONG, made(SHORT))["verdict"]
    doc = made(LONG)
    of(doc, "P", "bytes")[2]["gradients"]["sha256"] = "x"
    got = red.same(LONG, doc)
    assert got["arms"] == {**CLEAN, "P": red.OTHER} and "26 GB: other bytes in the groups [2]" in got["why"][0]
    for do, why in ((lambda d: of(d, "A", "bytes")[1]["gradients"].update(sha256="x"), "group 0: the same step gave other bytes"), (lambda d: of(d, "A", "bytes")[1].update(loss=1.6), "group 0: the same step gave other bytes"),
                    (lambda d: of(d, "Q", "bytes")[1]["gradients"].update(adapters=575), "Q, group 1: 575 adapters"), (lambda d: of(d, "Q", "bytes")[1].update(gradients=None), "Q, group 1: None adapters"),
                    (lambda d: of(d, "C", "bytes")[1]["gradients"].update(without=400), "400 of them all zero"), (lambda d: d["steps"].pop(), "19 steps were made"), (lambda d: d.update(failed="x"), "x"),
                    (lambda d: d.update(e4b={"of_the_kit": True}), "another e4b"), (lambda d: d.update(empty=["a"]), "were to begin with values")):
        doc = made(LONG)
        do(doc)
        assert red.same(LONG, doc)["verdict"] == LANE.UNREAD and why in red.same(LONG, doc)["why"][0], (why, red.same(LONG, doc))
    doc = made(LONG)
    for s in of(doc, "P", "bytes"):
        q = json.loads(json.dumps(of(doc, "Q", "bytes")[0]))
        s.update(kept=[0, 0], counts=q["counts"], path=q["path"])
    assert red.same(LONG, doc)["why"][-1] == "P: it kept no layer" or "its experts were to leave out" in red.same(LONG, doc)["why"][0]


def test_the_runs_are_the_trainers_own_variables():
    for short, name in own.SHORT.items():
        env = red.environment(name, "/x")
        assert env["TOKEN_BUDGET"] == short.removeprefix("bytes") and env["LR"] == "0" and env["STEPS"] == str(len(red.plan(name))) and env[red.KEEP] == "28" and "OFFLOAD_EXPERTS" not in env
        assert (env.get("E4B_TRAIN_DETERMINISTIC") == "1") == short.startswith("bytes")
    assert all({w["arm"] for w in red.plan(b) if w["group"] == g and w["phase"] == "bytes"} == set("ACPQ") for b in (LONG, SHORT) for g in range(4)) and f'"{red.KEEP}"' in (ROOT / "experts4bit_qlora/train.py").read_text(encoding="utf-8")
    assert {a: float(env[red.KEEP]) for a, (env, *_) in own.ARMS.items() if red.KEEP in env} == red.GB


def test_the_plan_says_what_the_program_does():
    text = " ".join((ROOT / "bench/dnm" / red.PLAN).read_text(encoding="utf-8").split())
    assert "@@" not in text and not red.OPEN and red.PLAN == own.PLAN
    for said in (*(f"`{k}={v}`" for env, *_ in own.ARMS.values() for k, v in env.items()), "2,048 places", "4,096 places", f"{own.GROUPS[red.USUAL]} groups", f"at least {own.LEAST} groups", "four groups of rows",
                 f"{red.ADAPTERS} adapters", f"at {LANE.SHARE:.0%} of the time".replace("%", " %"), f"less than {B.NEEDS_S:,} s", f"less than {B.P.LEAST_S} s", *(f"{most} s" for _, most in B.PARTS.values()), *(f"`{o}`" for o in own.ORDERS), f"{B.INSTALL_S} s for the install",
                 *(f"`{v}`" for v in (LANE.PAYS, LANE.LITTLE, LANE.NOTHING, LANE.COSTS, LANE.UNREAD, "NO YES", red.SAME, red.OTHER, red.OVER)), "`E4B_TRAIN_DETERMINISTIC=1`"):
        assert said in text, said
    for name, commit in json.loads(B.COMMITS.read_text(encoding="utf-8")).items():
        assert f"{name} `{commit}`" in text


# -- the box ----------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_box_runs_its_four_parts(box, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(B.P.L, "ALPACA", "print(52002)")
    (box.kit / "bench/dnm").mkdir()
    (box.kit / "bench/dnm/dnm_keep_card.py").write_text(padded.PROGRAM, encoding="utf-8")
    (made_ := tmp_path / "made").mkdir()
    for name, doc in ((f"turns-{short}", made(name)) for short, name in own.SHORT.items()):
        (made_ / f"{name}.json").write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setenv("FAKE_CHECK", str(made_))
    monkeypatch.setattr(B.K, "WATCH", [sys.executable, "-c", "print('2850, 60, 500.0')"])
    monkeypatch.setitem(B.P.W.LIMIT_S, "dnm pad", 1500)
    box.until = time.monotonic() + 3600
    assert B.run(box) == 0 and B.door is B.P.door
    seen = padded.logged()
    assert list(seen) == list(B.PARTS) == [f"turns-{s}" for s in own.SHORT] and [seen[n]["TOKEN_BUDGET"] for n in seen] == ["2048", "2048", "4096", "4096"]
    out = capsys.readouterr().out
    assert "VERDICT the gradients at 2,048 places: layers kept under 28 GB SAME BYTES" in out and "; 2,048 places: layers kept under 28 GB PAYS (" in out and (box.receipts / "dnm_keep_reading.json").is_file()


def test_the_way_there_and_back_takes_this_program(drive, tmp_path):
    drive("keep")
    assert "dnm_keep_box.py" in (tmp_path / "home/dnm/box.txt").read_text(encoding="utf-8")
