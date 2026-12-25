# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""HSR's verdict (bench/hsr), on made-up evidence in the shape of SAPI's committed receipts. No model and no network."""

import copy
import functools
import json
import math
import os
import statistics
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.hsr import hsr_reduce as R
from bench.hsr import hsr_select

IDS = R.frozen()["test"]["ids"]
TOLD = json.loads((Path(R.__file__).parents[1] / "sapi/receipts/sapi-h100-1/train-sql.json").read_text())
MEMORY = {"whole": {"cap": None, "allocated": 27 * 10**9, "reserved": 28 * 10**9, "outside": 5 * 10**8, "card": 33_670_758_400},
          "cut": {"cap": R.CAP_BYTES, "allocated": 17 * 10**9, "reserved": 18 * 10**9, "outside": 5 * 10**8, "card": 33_670_758_400}}
CALM = [2.0] * 200


def norms(at=(), of=100.0):
    return [of if k + 1 in at else x for k, x in enumerate(CALM)]


def launch(first=11):
    return dict(R.PINS, sqlite="3.40.1", schema=R.SCHEMA, head="a" * 40, main="b" * 40, gpu=R.CARD, gpu_bytes=33_670_758_400, snapshots=R.SNAPSHOTS, first=first,
                ids_sha256=R.ids_sha(), rows={str(s): R.rows_of(s) for s in R.SEEDS},
                cap={"bytes": R.CAP_BYTES, "allowed_below": True, "refused_above": True, "lifted": True})


def train(model, seed, step_s, grad, memory=None):
    n, best = R.EXPERTS[model], TOLD["validation"]["200"]
    steps = [dict(s, tokens=6000 + 7 * k + seed, probe_s=0.01, wall_s=step_s + 0.01, grad_norm=g) for k, (s, g) in enumerate(zip(TOLD["steps"], grad))]
    path = dict(TOLD["path"], trainable_params=R.TRAINABLE[model])
    return dict(schema=R.SCHEMA, who=f"{model}-{seed}", settings=R.settings(seed), rows=R.rows_of(seed), path=path, steps=steps, experts=[n] * 40,
                router_rows=[n] * 40, expert_bytes=R.nmoe.expert_bytes(n), validation=TOLD["validation"], untrained_validation=0.58, selected_step=200,
                reload_validation=best, adapter_sha256=f"{seed}{R.MODELS.index(model)}".ljust(64, "0"), train_s=200 * step_s, load={"seconds": 60.0, "allocated": 2 * 10**10, "reserved": 2 * 10**10},
                memory=memory or MEMORY[model])


def answered(who, right):
    rows = [{"id": i, "ok": int(k in right), "why": R.base.GOOD["sql"] if k in right else "differs", "tokens": 20, "text": f"SELECT {int(k in right)}"} for k, i in enumerate(IDS)]
    return {"schema": R.SCHEMA, "model": who, "task": "sql", "form": "raw", "batch": R.BATCH, "cap": 320, "wall_s": 700.0, "steps": 3000, "rows": rows}


def loss(who, level):
    return {"schema": R.SCHEMA, "who": who, "ids_sha256": R.ids_sha(), "rows": [level + 0.1 * (k % 2) for k in range(R.N_TEST)]}


def pair(seed, points=2.0, whole_s=5.0, cut_s=4.0, lost=0.004, grad=None, grad_whole=None, level=0.15, memory=None):
    """One seed's files. The whole model has 1,700 items right; the cut has ``points`` of 100 fewer, and at least 40 change each way."""
    fewer = round(points / 100 * R.N_TEST)
    gone, won = 40 + max(fewer, 0), 40 + max(-fewer, 0)
    runs = {"whole": (set(range(1700)), level, whole_s, grad_whole), "cut": (set(range(gone, 1700 + won)), level + lost, cut_s, grad)}
    out = {f"pair-{seed}.json": {"schema": R.SCHEMA, "seed": seed, "order": list(R.order(seed)), "wall_s": 4000.0, "untrained_s": 600.0 * (seed == 11)}}
    for m, (ok, at, step_s, g) in runs.items():
        who = f"{m}-{seed}"
        out.update({f"train-{who}.json": train(m, seed, step_s, g or CALM, (memory or {}).get(m)), f"loss-{who}.json": loss(who, at),
                    f"passes/{who}.json": answered(who, ok)})
        if seed == 11:
            free = f"{m}-untrained"
            few = answered(free, set(range(500 if m == "whole" else 480)))
            out.update({f"loss-{free}.json": loss(free, 0.55), f"passes/{free}.json": dict(few, rows=few["rows"][:R.UNTRAINED], steps=2000)})
    return out


def evidence(seeds=R.SEEDS, first=None, **each):
    """``each`` maps a knob of ``pair`` to one value for every seed, or to a list with one per seed."""
    out = {"launch.json": launch(first or seeds[0] if seeds else 11)}
    for k, s in enumerate(seeds):
        out.update(pair(s, **{n: v[k] if isinstance(v, list) else v for n, v in each.items()}))
    return out


def put(folder, files):
    for name, doc in files.items():
        p = folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(doc if isinstance(doc, str) else json.dumps(doc))
    return folder


def verdict(folder, *boxes):
    return R.reduce_dirs([put(folder / str(k), b) for k, b in enumerate(boxes)])


def test_the_pins_and_the_plan():
    assert R.TRAINABLE["whole"] - 256 * 40 * 11264 == R.TRAINABLE["cut"] - 128 * 40 * 11264 == TOLD["path"]["trainable_params"] - 256 * 40 * 11264 == 430080
    assert R.CAP_BYTES == 22.5 * 2**30 and R.PINS["tree"] != R.base.PINS["tree"] and R.PINS["kernel"] == R.base.PINS["kernel"]
    assert R.settings(12) == dict(R.base.settings("sql"), SEED="12") and "3" not in map(str, R.SEEDS)
    assert (R.MARGIN, R.LOSS_MARGIN, R.LEARNED, R.MAX_BROKEN, R.MIN_SPEED, R.SAVED, R.SAVED_RESERVED) == (0.045, 0.015, 0.25, 1, 1.10, 8.3e9, 7e9)
    assert (R.WARM, R.WINDOW, R.FACTOR, R.IN_A_ROW, R.RESERVE, R.FIRST_S, R.SLOWER) == (20, 50, 10, 5, 300, 5400, 1.05)
    assert [R.order(s)[0] for s in R.SEEDS] == ["whole", "cut", "whole", "cut", "whole"]
    plan = " ".join((Path(R.__file__).parent / "HSR-PREREG.md").read_text().split())
    assert plan.count(R.PINS["tree"]) == 1 and all(s[k] in plan for s in R.SNAPSHOTS.values() for k in s) and f"{R.CAP_BYTES:,} bytes" in plan
    changed = (Path(R.__file__).parent / "HSR-PREREG-AMENDMENT-1.md").read_text()
    assert f"SQLite {R.SQLITE} with" in changed and all(f"`{k}`" in changed for k in R.BUILT_WITH)
    frozen = R.frozen()
    assert len(IDS) == len(set(IDS)) == R.N_TEST == hsr_select.N_TEST and hsr_select.SEEDS == R.SEEDS
    old = {i for part in json.loads(hsr_select.S.IDS.read_text())["items"]["sql"].values() for i in part["ids"]}
    assert not old & set(IDS) and frozen["test"]["sha256"] in plan and hsr_select.VAL == 64
    want = frozen["rows"]
    assert want["val"] == TOLD["rows"]["train[8000:8064]"]["sha256"] and len({*want["train"].values(), TOLD["rows"]["train[:8000]"]["sha256"]}) == 6


def test_the_tables_of_the_plan():
    """The registered odds are what the script gives: the counted line exactly, a few simulated cells within their error."""
    from bench.hsr import hsr_power as P

    plan = (Path(R.__file__).parent / "HSR-PREREG.md").read_text()
    assert "| " + " | ".join(f"{P.stays(p):.0%}" for p in (0.05, 0.1, 0.2, 0.3, 0.5)) + " |" in plan and P.stays(0) == 1 and P.stays(1) == 0
    for gap, spread, within in ((2, 1, 0.86), (2, 1.5, 0.66), (4.5, 1, 0.03)):
        assert P.share(gap, spread)["WITHIN"] == pytest.approx(within, abs=0.04)
    for gap, spread, want in ((0.0166, 0.006, (0.97, 0.02)), (0.0084, 0.006, (0.54, 0.40)), (0, 0.006, (0.04, 0.93))):
        assert P.loss(gap, spread) == pytest.approx(want, abs=0.04)


def test_students_t():
    """The two quantiles, against the density integrated from 0."""
    for t, df in ((R.T8, 8), (R.T4, 4)):
        c = math.gamma((df + 1) / 2) / math.sqrt(df * math.pi) / math.gamma(df / 2)
        n = 20_000
        area = sum(c * (1 + ((k + 0.5) * t / n) ** 2 / df) ** (-(df + 1) / 2) for k in range(n)) * t / n
        assert 0.5 + area == pytest.approx(0.95, abs=1e-4)
        if df == 4:                                                             # the plan's two cases: one model's seeds spread, or both opposed
            for at, error in ((R.T8, 0.068), (R.T8 / math.sqrt(2), 0.129)):
                inside = sum(c * (1 + ((k + 0.5) * at / n) ** 2 / 4) ** (-5 / 2) for k in range(n)) * at / n
                assert 0.5 - inside == pytest.approx(error, abs=5e-4)


def test_a_pass_and_its_sentence(tmp_path):
    doc = verdict(tmp_path, evidence())
    assert doc["verdict"] == "PASS", doc
    s, n = doc["lines"]["score"], R.N_TEST
    lost, gained = round(0.02 * n) + 40, 40
    mean = (lost - gained) / n
    assert s["gap"] == pytest.approx(mean) and s["se"] == pytest.approx(math.sqrt(((lost + gained) / n - mean**2) / (n - 1)))   # no spread between seeds
    assert s["high"] == pytest.approx(mean + 1.8595 * s["se"]) and doc["lines"]["loss"]["gap"] == pytest.approx(0.004)
    assert doc["sentence"] == ("The cut scored 2.0 points below the whole model (one-sided 95 % bounds: 1.1 points below and 2.9 points below), "
                               "within the margin of 4.5 points, and the gradients of 0 of 5 cut runs and 0 of 5 whole-model runs broke down in training. Its loss on the test answers was 0.0040 nats higher, "
                               "more than chance explains.")
    better = verdict(tmp_path / "better", evidence(points=-3.0, lost=-0.01))["sentence"]
    assert better.startswith("The cut scored 3.0 points above the whole model (one-sided 95 % bounds: 4.0 points above and 2.0 points above), within the") and better.endswith("0.0100 nats lower, more than chance explains.")
    assert doc["lines"]["speed"]["ratio"] == pytest.approx(1.25) and doc["lines"]["memory"]["saved"] == 10 * 10**9
    assert doc["untrained"]["whole"] == {"right": 500, "of": 800, "loss": pytest.approx(0.6)} and doc["spread"] == {m: {"points": 0, "nats": 0} for m in R.MODELS}
    unsure = verdict(tmp_path / "unsure", evidence(lost=[0.05, -0.04, 0.0, 0.03, -0.02]))
    assert unsure["sentence"].endswith("0.0040 nats higher, which chance could explain.") and not unsure["lines"]["loss"]["higher"]
    assert unsure["spread"]["cut"]["nats"] == pytest.approx(statistics.stdev([0.05, -0.04, 0.0, 0.03, -0.02])) and unsure["spread"]["whole"]["nats"] < 1e-9


@pytest.mark.parametrize("each, want, line", [
    (dict(points=[2.0, 3.0, 2.0, 3.0, 2.5]), "PASS", None),
    (dict(points=[0.0, 7.0, 2.0, 6.0, 5.0]), "UNRESOLVED", None),               # 4 points on average, but the seeds disagree
    (dict(points=4.4), "UNRESOLVED", None), (dict(points=6.0), "WORSE", None), (dict(points=-3.0), "PASS", None),
    (dict(lost=0.03), "PASS", None),                                            # the loss is published and does not decide
    (dict(level=[0.15, 0.15, 0.36, 0.15, 0.15]), "WITHIN_BUT", "learning"),
    (dict(grad=[norms(range(94, 99))] + [CALM] * 4), "PASS", None),             # one run may break down
    (dict(grad=[norms(range(94, 99))] * 2 + [CALM] * 3), "WITHIN_BUT", "stability"),
    (dict(grad_whole=[norms(range(94, 120))] * 5), "PASS", None),                     # the whole model's are told, not judged
    (dict(cut_s=[4.2, 4.8, 4.2, 4.8, 4.2]), "WITHIN_BUT", "speed"),             # 1.13 on average, not shown to be above 1.10
    (dict(cut_s=4.7), "WITHIN_BUT", "speed"), (dict(cut_s=[3.9, 3.9, 5.01, 3.9, 3.9]), "WITHIN_BUT", "speed"),
    (dict(memory={"cut": dict(MEMORY["cut"], reserved=20 * 10**9, outside=45 * 10**8)}), "WITHIN_BUT", "memory"),                         # reserved and outside together
    (dict(memory=[None] * 4 + [{"whole": dict(MEMORY["whole"], allocated=25 * 10**9)}]), "WITHIN_BUT", "memory"),   # the worst seed counts
    (dict(memory={"whole": dict(MEMORY["whole"], reserved=24_900_000_000, allocated=24_800_000_000), "cut": dict(MEMORY["cut"], allocated=16 * 10**9)}),
     "WITHIN_BUT", "memory"),
])
def test_every_line(tmp_path, each, want, line):
    doc = verdict(tmp_path, evidence(**each))
    assert doc["verdict"] == want, doc
    assert [k for k in ("learning", "stability", "speed", "memory") if not doc["lines"][k]["ok"]] == ([line] if line else [])
    assert doc["lines"]["loss"]["within"] == (not {"lost", "level"} & set(each))         # a spread between seeds widens the loss bound too
    for m, k in (("cut", "grad"), ("whole", "grad_whole")):
        gone = [s for s, g in zip(R.SEEDS, each.get(k, [])) if g != CALM]
        assert ("failed on " + str(line) in doc["sentence"]) == bool(line) == ("failed" in doc["sentence"]) and R.score_line(doc["lines"]["score"])["read"] in ("WITHIN", want)
        assert doc["lines"]["stability"]["broke_down"][m] == gone and f"{len(gone)} of 5 {'cut' if m == 'cut' else 'whole-model'} runs" in doc["sentence"]


def test_the_edges_of_the_score():
    """The margin itself belongs to the bound that reaches it."""
    def read(low, high):
        return R.score_line({"low": low, "high": high})["read"]
    assert [read(0, 0.045), read(0, 0.0451), read(0.0449, 0.06), read(0.045, 0.06), read(0.045, 0.045)] == ["WITHIN", "UNRESOLVED", "UNRESOLVED", "WORSE", "WITHIN"]


def test_what_goes_into_a_line(tmp_path):
    """The warm-up is left out of the speed, each model is measured against its own untrained loss, and a loss that is not a number is a breakdown."""
    slow = evidence()
    for s in R.SEEDS:
        for step in slow[f"train-whole-{s}.json"]["steps"][:20]:
            step["wall_s"] = 100.0
    assert verdict(tmp_path / "slow", slow)["lines"]["speed"]["ratio"] == pytest.approx(1.25)
    doc = verdict(tmp_path / "learning", dict(evidence(), **{"loss-cut-untrained.json": loss("cut-untrained", 0.35)}))
    assert doc["verdict"] == "WITHIN_BUT" and doc["lines"]["learning"] == {"fell": {"whole": [pytest.approx(0.4)] * 5, "cut": [pytest.approx(0.196)] * 5}, "ok": False}
    files = evidence()
    for s, bad in ((12, "nan"), (14, "inf")):
        files[f"train-cut-{s}.json"]["steps"][60]["loss"] = bad
    doc = verdict(tmp_path / "nan", files)
    assert doc["verdict"] == "WITHIN_BUT" and doc["lines"]["stability"] == {"broke_down": {"whole": [], "cut": [12, 14]}, "ok": False}
    both = verdict(tmp_path / "two", evidence(cut_s=4.7, grad=[norms(range(94, 99))] * 2 + [CALM] * 3))["sentence"]
    assert "within the margin of 4.5 points, failed on stability and speed, and the gradients of 2 of 5 cut runs" in both
    worse = verdict(tmp_path / "worse", evidence(points=6.0))["sentence"]
    assert "bounds: 4.8 points below and 7.2 points below), worse than the margin of 4.5 points, and" in worse
    assert "not settled against the margin" in verdict(tmp_path / "open", evidence(points=4.4))["sentence"]


def test_a_breakdown():
    away = R.runs_away
    assert away(CALM) == [] and away(norms([30, 60, 61, 62, 63])) == [] and away(norms([30], 1e9)) == []        # spikes, four in a row
    assert away(norms(range(60, 65))) == [60] and away(norms(range(60, 90))) == [60] and away(norms([*range(60, 65), *range(150, 156)])) == [60, 150]
    assert away(norms(range(1, 21))) == [] and away(norms(range(21, 26))) == [21]                               # the warm-up is not judged
    assert away(norms(range(60, 65), 20.0)) == [] and away(norms(range(60, 65), 20.1)) == [60]                  # above ten times the median
    assert away(norms(range(60, 65), float("nan"))) == [60] == away([("nan" if 59 <= k < 64 else x) for k, x in enumerate(CALM)])
    real = json.loads((Path(R.__file__).parents[1] / "rct/receipts/rct-h100-1/train-sql.json").read_text())
    assert away([s["grad_norm"] for s in real["steps"]]) == [95, 105] and away([s["grad_norm"] for s in TOLD["steps"]]) == []  # what it was made for


def test_a_run_that_ends_in_nonsense_counts(tmp_path):
    """Numbers that are not numbers are a breakdown to publish, not a file to refuse."""
    files = evidence()
    for name in ("train-cut-13.json",):
        for s in files[name]["steps"][100:]:
            s.update(loss="nan", grad_norm="nan")
        files[name].update(validation={"50": 0.3, "100": 0.2, "150": 0.0, "200": 0.0}, selected_step=150, reload_validation=0.0)
    files["loss-cut-13.json"]["rows"] = ["nan"] * R.N_TEST
    files["passes/cut-13.json"] = answered("cut-13", set())
    doc = verdict(tmp_path, files)
    assert doc["verdict"] == "UNRESOLVED" and doc["lines"]["stability"] == {"broke_down": {"whole": [], "cut": [13]}, "ok": True}, doc
    assert doc["lines"]["loss"]["gap"] is None and not doc["lines"]["learning"]["ok"] and "is not a number" in doc["sentence"]
    assert not doc["lines"]["loss"]["higher"] and doc["spread"]["cut"]["nats"] is None


def test_what_did_not_fit(tmp_path):
    stop = {"schema": R.SCHEMA, "reason": "nofit", "seed": 11, "model": "whole", "during": "training", "said": "NoFit: [oom] step 3", "memory": MEMORY["whole"]}
    doc = verdict(tmp_path / "a", {"launch.json": launch(), "stop.json": stop})
    assert doc["verdict"] == "NO_FIT" and doc["boxes"][0]["stop"]["model"] == "whole"
    half = {n: d for n, d in pair(11).items() if "whole-11" in n}
    late = dict(stop, model="cut", memory=MEMORY["cut"])
    doc = verdict(tmp_path / "b", {"launch.json": launch(), "stop.json": late, **half})
    assert doc["verdict"] == "NO_FIT" and doc["boxes"][0]["void_pair"] == 11 and not doc["pairs"]
    # In the test the cut has no limit any more: its peak may be above it, and that is still no fit.
    full = dict(MEMORY["whole"], allocated=31 * 10**9, reserved=32 * 10**9)
    got = {n: d for n, d in pair(11).items() if n != "pair-11.json"}
    doc = verdict(tmp_path / "test", {"launch.json": launch(), "stop.json": dict(late, during="test", memory=full), **got})
    assert doc["verdict"] == "NO_FIT" and doc["boxes"][0]["stop"]["during"] == "test" and doc["boxes"][0]["void_pair"] == 11
    assert verdict(tmp_path / "test3", {"launch.json": launch(), "stop.json": dict(late, during="training", memory=full), **got})["verdict"] == "VOID"
    for k, bad in enumerate((dict(stop, seed=12), dict(stop, during="loading"), dict(stop, said=""), dict(stop, model="x"), dict(stop, memory=None), dict(stop, reason="other"))):
        assert verdict(tmp_path / f"bad{k}", {"launch.json": launch(), "stop.json": bad})["verdict"] == "VOID", bad
    assert verdict(tmp_path / "again", {"launch.json": launch(), "stop.json": stop}, evidence())["verdict"] == "VOID"       # nothing runs after it


def test_time_and_a_second_box(tmp_path):
    stop, walls = {"schema": R.SCHEMA, "reason": "time", "seed": 11, "left_s": R.FIRST_S - 1}, 3400.0
    assert R.need_s([], 5) == 5400 and R.need_s([walls], 4) == 4 * 1.05 * walls and R.need_s([walls, 3600.0], 3) == 1.05 * 3600
    doc = verdict(tmp_path / "a", {"launch.json": launch(), "stop.json": stop})
    assert doc["verdict"] == "INCOMPLETE" and doc["pairs"] == {}
    one = evidence(R.SEEDS[:1])
    slow = dict(stop, seed=12, left_s=4 * 1.05 * walls - 1)                     # the first pair's clock without the untrained readings
    doc = verdict(tmp_path / "b", dict(one, **{"stop.json": slow}))
    assert doc["verdict"] == "INCOMPLETE" and list(doc["pairs"]) == ["11"] and "lines" not in doc
    for k, bad in enumerate((dict(slow, left_s=4 * 1.05 * walls), dict(slow, seed=13), dict(slow, left_s=None))):
        assert verdict(tmp_path / f"bad{k}", dict(one, **{"stop.json": bad}))["verdict"] == "VOID", bad
    # A box is lost in its third pair: that pair is not read, and the next box begins with it.
    lost = {**evidence(R.SEEDS[:2]), **{n: d for n, d in pair(13, points=50.0).items() if "whole" in n}}
    doc = verdict(tmp_path / "c", lost)
    assert doc["verdict"] == "INCOMPLETE" and doc["boxes"][0]["void_pair"] == 13 and list(doc["pairs"]) == ["11", "12"]
    rest = evidence(R.SEEDS[2:])
    doc = verdict(tmp_path / "d", lost, rest)
    assert doc["verdict"] == "PASS" and [b["launch"]["first"] for b in doc["boxes"]] == [11, 13] and list(doc["pairs"]) == [str(s) for s in R.SEEDS]
    assert verdict(tmp_path / "e", lost, evidence(R.SEEDS[3:]))["verdict"] == "VOID"                    # one was skipped
    assert verdict(tmp_path / "f", lost, evidence(R.SEEDS[1:]))["verdict"] == "VOID"                    # one was run twice
    assert verdict(tmp_path / "g", evidence(), evidence(R.SEEDS[4:]))["verdict"] == "VOID"              # nothing was missing
    assert verdict(tmp_path / "h", rest)["verdict"] == "INCOMPLETE"
    assert verdict(tmp_path / "i", lost, dict(rest, **{"launch.json": dict(launch(13), head="c" * 40)}))["verdict"] == "VOID"      # another commit
    # A process that failed on a live box: the lane ends there, and no box may follow.
    died = dict(lost, **{"stop.json": {"schema": R.SCHEMA, "reason": "failed", "seed": 13, "model": "cut", "code": 1}})
    doc = verdict(tmp_path / "j", died)
    assert doc["verdict"] == "INCOMPLETE" and doc["boxes"][0]["stop"]["code"] == 1 and list(doc["pairs"]) == ["11", "12"]
    assert verdict(tmp_path / "k", died, rest)["verdict"] == "VOID"
    for k, bad in enumerate((dict(code=0), dict(code=None), dict(model="x"), dict(seed=14))):
        assert verdict(tmp_path / f"died{k}", dict(died, **{"stop.json": dict(died["stop.json"], **bad)}))["verdict"] == "VOID", bad


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    files = evidence()
    return files, put(tmp_path_factory.mktemp("good"), files)


def changed(good, folder, name, doc):
    """The good evidence with one file replaced, or taken away (``None``)."""
    files, where = good
    for n in files:
        if n != name:
            (folder / n).parent.mkdir(parents=True, exist_ok=True)
            os.link(where / n, folder / n)
    if doc is not None:
        put(folder, {name: doc})
    return R.reduce_dirs([folder])


def test_missing_and_junk_files(good, tmp_path):
    files, where = good
    assert R.reduce_dirs([where])["verdict"] == "PASS"
    late = {n for n in files if "-15" in n}
    for k, name in enumerate(files):
        got = changed(good, tmp_path / f"gone{k}", name, None)["verdict"]
        assert got == ("INCOMPLETE" if name in late else "VOID"), name          # the last pair unfinished; elsewhere something follows it
        for j, junk in enumerate(("", "[]", "{}", "null")):
            assert changed(good, tmp_path / f"junk{k}-{j}", name, junk)["verdict"] == "VOID", (name, junk)
    for k, extra in enumerate(("passes/cut-16.json", "train-other.json", "stop.json")):
        assert changed(good, tmp_path / f"extra{k}", extra, files["passes/cut-15.json"])["verdict"] == "VOID", extra
    twin = dict(files["train-cut-15.json"], adapter_sha256=files["train-cut-14.json"]["adapter_sha256"])
    assert "same adapter" in changed(good, tmp_path / "twin", "train-cut-15.json", twin)["why"]


@pytest.mark.parametrize("kept", [{"file": "last-cut-11.pt", "bytes": 1, "sha256": "f" * 64}, {"failed": "OSError: no room"}])
def test_the_kept_adapter_is_read_by_no_line(good, tmp_path, kept):
    files, where = good
    put(tmp_path / "adapters", {"last-cut-11.pt": "x"})                          # beside the evidence, where the runner puts it
    assert changed(good, tmp_path / "out", "train-cut-11.json", dict(files["train-cut-11.json"], last_adapter=kept)) == R.reduce_dirs([where])


def broken():
    """(file, path, value): a field the verdict reads, broken."""
    yield from (("launch.json", (k,), "0") for k in (*R.PINS, "head", "gpu", "rows", "snapshots", "ids_sha256", "first"))
    yield from (("launch.json", ("rows", "14", split, "sha256"), "0" * 64) for split in R.rows_of(14))
    yield from (("launch.json", ("cap", k), v) for k, v in (("bytes", 1), ("allowed_below", False), ("refused_above", False), ("lifted", False)))
    yield from (("launch.json", ("gpu_bytes",), v) for v in (-1, None, 24 * 10**9, "33670758400"))
    yield from (("pair-12.json", (k,), v) for k, v in (("seed", 13), ("order", ["whole", "cut"]), ("wall_s", None), ("untrained_s", 4000.0)))
    f = "train-cut-13.json"
    yield from ((f, ("memory", k), v) for k, v in (("cap", None), ("reserved", R.CAP_BYTES + R.SEGMENT + 1), ("allocated", 0), ("allocated", 19 * 10**9),
                                                   ("outside", -1), ("card", R.CAP_BYTES + R.ROOM)))
    yield ("train-whole-13.json", ("memory", "cap"), R.CAP_BYTES)
    yield from ((f, p, v) for p, v in (
        (("who",), "cut-12"), (("settings", "SEED"), "3"), (("settings", "LR"), "1e-4"), (("rows",), R.rows_of(12)), (("path", "oom_backoffs"), 1),
        (("path", "fast_train"), False), (("path", "trainable_params"), R.TRAINABLE["whole"]), (("experts",), [256] * 40), (("router_rows",), [128] * 39),
        (("expert_bytes",), 1), (("steps",), []), (("steps", 7, "tokens"), 0), (("steps", 7, "tokens"), 6000), (("steps", 7, "wall_s"), None),
        (("steps", 7, "probe_s"), 9.0), (("steps", 7, "max_norm"), 5.0), (("steps", 30, "grad_norm"), None), (("steps", 30, "grad_norm"), -1.0), (("steps", 60, "loss"), None), (("steps", 60, "loss"), "x"), (("validation", "200"), None),
        (("validation",), {}), (("untrained_validation",), None), (("selected_step",), 50), (("reload_validation",), 9.0), (("adapter_sha256",), "x"),
        (("train_s",), None), (("load",), None), (("load", "seconds"), None), (("load", "allocated"), "x")))
    yield from (("loss-cut-13.json", p, v) for p, v in ((("who",), "x"), (("ids_sha256",), "0"), (("rows",), []), (("rows", 5), None), (("rows", 5), -1.0)))
    yield from ((f"loss-{m}-untrained.json", ("rows", 3), v) for m in R.MODELS for v in ("inf", "nan"))
    g = "passes/cut-13.json"
    yield from ((g, (k,), v) for k, v in (("model", "cut"), ("task", "api"), ("form", "chat"), ("batch", 32), ("cap", 1), ("rows", []), ("steps", 1), ("wall_s", 0)))
    yield from ((g, ("rows", 0, k), v) for k, v in (("id", "x"), ("ok", 2), ("ok", True), ("why", None), ("tokens", 999), ("text", None)))
    yield ("passes/whole-untrained.json", ("rows",), answered("whole-untrained", set())["rows"])


@pytest.mark.parametrize("name, path, value", list(broken()))
def test_a_broken_field_is_void(good, tmp_path, name, path, value):
    doc = copy.deepcopy(good[0][name])
    at = functools.reduce(lambda d, k: d[k], path[:-1], doc)
    assert at[path[-1]] != value
    at[path[-1]] = value
    got = changed(good, tmp_path, name, doc)
    assert got["verdict"] == "VOID" and "why" in got, got


# ---- the runner, without a card ----------------------------------------------------------------------------------------
def test_the_runner_stops_as_the_reducer_expects(tmp_path, monkeypatch):
    """``pairs`` over a stand-in clock and processes that write good files: a box that is fast enough does all five, a slow one stops after
    its first pair with a record the reducer accepts, and one that starts later does only the rest."""
    from bench.hsr import hsr_run

    now, asked = [0.0], []
    monkeypatch.setattr(hsr_run.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(hsr_run.time, "time", lambda: now[0])

    def go(folder, deadline, seconds, first=11):
        put(folder, {"launch.json": launch(first)})
        now[0], left = 0.0, []
        asked.clear()

        def call(who, more, limit):
            asked.append((who, more))
            left.append(limit)
            now[0] += seconds + 500 * (who[-2:] == "11")
            files = pair(int(who[-2:]))
            put(folder, {n: d for n, d in files.items() if f"{who}." in n or (who[-2:] == "11" and n.endswith(f"{who[:-3]}-untrained.json"))})
            return "text\nUNTRAINED 500.0\n" if who[-2:] == "11" else ""
        hsr_run.pairs(types.SimpleNamespace(out=folder, deadline=deadline, first=first, whole="W", cut="C"), call)
        assert all(0 < x <= deadline - R.RESERVE for x in left)
        return R.reduce_dirs([folder])
    doc = go(tmp_path / "fast", 30_000, 2000)
    assert doc["verdict"] == "PASS" and [w for w, _ in asked] == [f"{m}-{s}" for s in R.SEEDS for m in R.order(s)]
    assert asked[0][1] == ["--model", "whole", "--seed", 11, "--snapshot", "W"] and asked[2][1][-1] == "C"
    assert go(tmp_path / "just", 23_000, 2000)["verdict"] == "PASS" and len(asked) == 10       # only without the untrained readings do four more fit
    doc = go(tmp_path / "slow", 20_000, 2000)
    assert doc["verdict"] == "INCOMPLETE" and doc["boxes"][0]["stop"]["need_s"] == pytest.approx(4 * 1.05 * 4000) and len(asked) == 2
    assert go(tmp_path / "late", 20_000, 2000, first=13)["verdict"] == "INCOMPLETE" and len(asked) == 6
    assert go(tmp_path / "none", R.RESERVE + R.FIRST_S - 1, 2000)["boxes"][0]["stop"]["left_s"] == R.FIRST_S - 1 and not asked


def test_the_runner_reads_the_launch_check_and_records_a_failure(tmp_path, monkeypatch):
    """No pair starts on a launch record that is not the registered one, and a process that fails ends the lane on file."""
    from bench.hsr import hsr_run

    def go(out, record, breaks=None):
        ran = []

        def process(cmd, stdout, **k):
            who = Path(stdout.name).stem
            ran.append(who)
            if who == "launch":
                put(out, {"launch.json": record})
            elif who == breaks:
                raise subprocess.CalledProcessError(7, cmd)
            else:
                put(out, {n: d for n, d in pair(int(who[-2:])).items() if f"{who}." in n or n.endswith(f"{who[:-3]}-untrained.json")})
        monkeypatch.setattr(hsr_run.subprocess, "run", process)
        args = types.SimpleNamespace(items="i", out=out, first=11, whole="w", cut="c", deadline=time.time() + 1e5)
        with pytest.raises(R.base.Void if breaks is None else subprocess.CalledProcessError):
            hsr_run.run(args)
        return ran, json.loads((out / "verdict.json").read_text())
    ran, doc = go(tmp_path / "pin", dict(launch(), tree="0" * 40))
    assert ran == ["launch"] and doc["verdict"] == "VOID"
    ran, doc = go(tmp_path / "died", launch(), "cut-11")
    assert ran == ["launch", "whole-11", "cut-11"] and doc["verdict"] == "INCOMPLETE" and not doc["pairs"]
    assert doc["boxes"][0]["stop"] == {"schema": R.SCHEMA, "reason": "failed", "seed": 11, "model": "cut", "code": 7}


def test_the_command_line(tmp_path):
    from bench.hsr import hsr_run

    a = hsr_run.parser().parse_args(["--items", "i", "--out", "o", "--whole", "w", "--cut", "c", "--deadline", str(int(time.time()))])
    assert a.first == 11 and not a.launch and a.model is None
    root = Path(__file__).resolve().parents[1]
    for m in ("hsr_run", "hsr_reduce", "hsr_select", "hsr_power"):
        subprocess.run([sys.executable, "-m", f"bench.hsr.{m}", "--help"], cwd=root, check=True, capture_output=True, timeout=120)


def test_the_answers_scored_again(tmp_path, monkeypatch):
    items = {i: {"id": i, "context": "CREATE TABLE t (a INT)", "reference": "SELECT 1"} for i in IDS}
    box = evidence()
    first = box["passes/whole-11.json"]["rows"]
    wrong = next(r for r in first if not r["ok"])
    before = verdict(tmp_path / "a", box)
    again = R.reduce_dirs([tmp_path / "a" / "0"], items)
    if not R.frozen_sqlite():
        assert again["verdict"] == "VOID" and "3.54.1" in again["why"]                      # any other SQLite is refused
        monkeypatch.setattr(R, "frozen_sqlite", lambda: True)
        again = R.reduce_dirs([tmp_path / "a" / "0"], items)
    assert before["scored_by"] == "the boxes" and again["scored_by"] == {"sqlite": "3.54.1", "moved": 0}
    assert {k: v for k, v in again.items() if k != "scored_by"} == {k: v for k, v in before.items() if k != "scored_by"}
    wrong["text"] = "SELECT 1"                                                                 # the box said wrong, the frozen SQLite says right
    verdict(tmp_path / "b", box)
    new = R.reduce_dirs([tmp_path / "b" / "0"], items)
    assert new["scored_by"]["moved"] == 1 and new["pairs"]["11"]["whole"]["right"] == before["pairs"]["11"]["whole"]["right"] + 1
    assert R.reduce_dirs([tmp_path / "b" / "0"], dict(list(items.items())[1:]))["verdict"] == "VOID"


def test_a_reference_that_does_not_run_is_named(tmp_path):
    good = {"id": "g", "context": "CREATE TABLE t (a INT); INSERT INTO t VALUES (1), (4)", "reference": "SELECT MEDIAN(a) FROM t"}
    assert hsr_select.holds(good) and not hsr_select.holds(dict(good, reference="SELECT nope(a) FROM t"))


def test_the_order_of_the_rows():
    items = [{"id": f"sql-{k}"} for k in range(100)]
    a, b = (hsr_select.ordered(items, s) for s in (11, 12))
    assert a != b and a != items and sorted(a, key=str) == sorted(b, key=str) == sorted(items, key=str) and a == hsr_select.ordered(items[::-1], 11)


def test_new_items_share_nothing():
    def it(k, q, table="a"):
        return {"task": "sql", "id": k, "question": q, "context": f"CREATE TABLE {table} (x INT)"}
    used = {"train": [it("1", "How many rows does the first table hold?", "t1")], "val": [it("2", "Name the largest value.", "t2")],
            "test": [it("3", "What is the mean of all values?", "t3")]}
    fine = it("10", "List every customer with an order.", "t9")
    pool = [*used["train"], fine, it("11", "Another thing entirely, please", "t1"), it("12", "Other words again here", "t2"), it("13", "What is the mean of all values?", "t8"),
            it("14", "How many rows does the first table hold now?", "t7"), it("15", "List every customer with an order", "t6"), it("16", "Shares the tables of an old test item", "t3")]
    got = {i["id"] for i in hsr_select.fresh(pool, used)}
    assert "16" in got and len(got & {"10", "15"}) == 1 and len(got) == 2
    # The tables of an item are compared as one set, so a single one can be in both: that is counted, and the plan says how often.
    two = dict(it("20", "Two tables.", "t1"), context="CREATE TABLE t1 (x INT); create  table t9 (x INT)")
    assert {i["id"] for i in hsr_select.fresh([two], used)} == {"20"}
    assert hsr_select.shared(dict(used, test=[two, it("21", "One.", "t1"), it("22", "None.", "t8")])) == {"train": [2, 1], "val": [0, 0]}
