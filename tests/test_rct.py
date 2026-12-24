# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""RCT's verdict (bench/rct), on evidence built from SAPI's committed receipts. No model and no network."""

import copy
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.rct import rct_reduce as R
from bench.sapi import sapi_reduce as base

MEMORY = {"cap": R.CAP_BYTES, "allocated": 18 * 10**9, "reserved": 20 * 10**9, "outside": 5 * 10**8, "card": 85 * 10**9}


def launch():
    return dict(R.PINS, schema=R.SCHEMA, head="a" * 40, main="b" * 40, gpu="NVIDIA H100 PCIe", gpu_bytes=85 * 10**9,
                cap={"bytes": R.CAP_BYTES, "allowed_below": True, "refused_above": True, "lifted": True})


def task(name, lost, gained=30, learned=1.0):
    """The two files of a task whose model misses ``lost + gained`` items the full model has right and has ``gained`` others right."""
    told, theirs = copy.deepcopy(R.reference(name))
    told.update(experts=[128] * 40, router_rows=[128] * 40, expert_bytes=R.nmoe.expert_bytes(128), adapter_sha256=name[0].encode().hex() * 32,
                peak_bytes=MEMORY["allocated"], memory=dict(MEMORY), train_s=1100.0)
    told["path"]["trainable_params"] = R.TRAINABLE
    best = min(told["validation"].values())
    told["untrained_validation"] = best + learned * (told["untrained_validation"] - best)
    rows = theirs["rows"]
    right, wrong = ([r for r in rows if r["ok"] == k] for k in (1, 0))
    for r in right[:lost + gained]:
        r.update(ok=0, why="differs")
    for r in wrong[:gained]:
        r.update(ok=1, why=base.GOOD[name])
    return {f"train-{name}.json": told, f"passes/cut-raw-{name}.json": dict(theirs, model="cut", rows=rows)}


def evidence(sql=(10,), api=(15,)):
    return {"launch.json": launch(), **task("sql", *sql), **(task("api", *api) if api else {})}


def verdict(tmp_path, files):
    for name, doc in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(doc if isinstance(doc, str) else json.dumps(doc))
    return R.reduce_dir(tmp_path)


def test_the_reference_is_sapis_reading():
    full = {t: sum(r["ok"] for r in R.reference(t)[1]["rows"]) for t in R.TASKS}
    assert full == {"sql": 588, "api": 567}
    assert {t: round(R.fall(R.reference(t)[0]), 3) for t in R.TASKS} == {"sql": 0.438, "api": 0.233}
    assert R.TRAINABLE - 128 * 40 * 11264 == R.reference("sql")[0]["path"]["trainable_params"] - 256 * 40 * 11264 == 430080
    assert all(R.PINS[k] != base.PINS[k] for k in ("tree", "package_sha256", "revision", "config_sha256"))      # not SAPI's by mistake
    assert R.PINS["kernel"] == base.PINS["kernel"] and R.CAP_BYTES == 22.5 * 2**30 and R.LOST == R.MARGIN * base.N_TEST


@pytest.mark.parametrize("sql, api, want", [
    ((10,), (15,), "WITHIN"), ((0,), (0,), "WITHIN"), ((-10,), (5,), "WITHIN"),
    ((36, 60), (36, 60), "UNRESOLVED"),                     # both tasks inside, but two standard errors reach past the margin
    ((0,), (37,), "UNRESOLVED"),                            # one task over its own bar
    ((0,), (0, 30, 0.89), "UNRESOLVED"),                    # as many right answers, but the loss did not fall as far
    ((36, 60), (50, 60), "UNRESOLVED"), ((36,), (120,), "OUTSIDE"),
])
def test_both_tasks(tmp_path, sql, api, want):
    doc = verdict(tmp_path, evidence(sql, api))
    assert doc["verdict"] == want, doc
    assert doc["both"]["loss"] == pytest.approx((sql[0] + api[0]) / 1600) and doc["tasks"]["sql"]["lost"] == sql[0]
    assert doc["both"]["se"] == pytest.approx(((doc["tasks"]["sql"]["se"] ** 2 + doc["tasks"]["api"]["se"] ** 2) ** .5) / 2)


@pytest.mark.parametrize("sql", [(37,), (0, 30, 0.89), (200,)])
def test_sql_alone_can_end_the_run(tmp_path, sql):
    doc = verdict(tmp_path / "alone", evidence(sql, None))
    assert doc["verdict"] == "STOP_SQL" and "both" not in doc
    assert verdict(tmp_path / "went-on", evidence(sql))["verdict"] == "VOID"                    # the API task had no business running
    assert verdict(tmp_path / "missing", evidence((36,), None))["verdict"] == "VOID"            # and here it had


def test_no_fit(tmp_path):
    said = {"schema": R.SCHEMA, "task": "sql", "said": "NoFit: [oom] step 3", "memory": dict(MEMORY, reserved=R.CAP_BYTES)}
    assert verdict(tmp_path / "a", {"launch.json": launch(), "nofit.json": said})["verdict"] == "NO_FIT"
    first = evidence(api=None)
    doc = verdict(tmp_path / "b", dict(first, **{"nofit.json": dict(said, task="api")}))
    assert doc["verdict"] == "NO_FIT" and doc["tasks"]["sql"]["lost"] == 10
    for k, bad in enumerate((dict(said, task="api"), dict(said, said=""), dict(said, memory=dict(MEMORY, card=R.CAP_BYTES + R.ROOM)),
                             dict(said, memory=dict(MEMORY, cap=R.CAP_BYTES + 1)), dict(said, memory=None))):
        assert verdict(tmp_path / f"bad{k}", {"launch.json": launch(), "nofit.json": bad})["verdict"] == "VOID", bad
    assert verdict(tmp_path / "c", dict(evidence(), **{"nofit.json": said}))["verdict"] == "VOID"


def test_a_stop_for_time(tmp_path):
    stop = {"schema": R.SCHEMA, "next": "sql", "left_s": R.FIRST_S - 1}
    assert verdict(tmp_path / "a", {"launch.json": launch(), "price.json": stop})["verdict"] == "REPRICE"
    first = evidence(api=None)
    need = R.need_s({"train_s": 1100.0, "score_s": first["passes/cut-raw-sql.json"]["wall_s"]})
    assert 1700 < need < 2100
    assert verdict(tmp_path / "b", dict(first, **{"price.json": dict(stop, next="api", left_s=need - 1)}))["verdict"] == "REPRICE"
    for k, bad in enumerate((dict(stop, next="api", left_s=need), dict(stop, next="sql"), dict(stop, next="api", left_s=None))):
        assert verdict(tmp_path / f"bad{k}", dict(first, **{"price.json": bad}))["verdict"] == "VOID", bad


def test_missing_and_junk_files_are_void(tmp_path):
    good = evidence()
    for k, name in enumerate(good):
        assert verdict(tmp_path / f"gone{k}", {n: d for n, d in good.items() if n != name})["verdict"] == "VOID", name
        for j, junk in enumerate(("", "[]", "{}", "null", json.dumps(dict(good[name], schema="nmoe/1")))):
            assert verdict(tmp_path / f"junk{k}-{j}", dict(good, **{name: junk}))["verdict"] == "VOID", (name, junk)
    for k, extra in enumerate(("passes/cut-raw-other.json", "train-other.json", "passes/base-raw-sql.json")):
        assert verdict(tmp_path / f"extra{k}", dict(good, **{extra: good["passes/cut-raw-sql.json"]}))["verdict"] == "VOID", extra


def broken():
    """(file, path, value): one field the verdict reads, broken."""
    yield from (("launch.json", (k,), "0") for k in (*R.PINS, "head", "gpu"))
    yield from (("launch.json", ("cap", k), v) for k, v in (("bytes", R.CAP_BYTES * 2), ("allowed_below", False), ("refused_above", False), ("lifted", False)))
    for t in R.TASKS:
        f = f"train-{t}.json"
        yield from ((f, ("memory", k), v) for k, v in (("cap", R.CAP_BYTES * 4), ("reserved", R.CAP_BYTES + 1), ("reserved", 1), ("allocated", 0),
                                                       ("allocated", 17 * 10**9), ("outside", -1), ("outside", 6 * 10**10), ("card", 0)))
        yield from ((f, p, v) for p, v in ((("experts",), [256] * 40), (("router_rows",), [256] * 40), (("experts",), [128] * 39), (("expert_bytes",), 1),
                                           (("path", "trainable_params"), 115773440), (("path", "oom_backoffs"), 1), (("path", "fast_train"), False),
                                           (("settings", "LR"), "1e-4"), (("settings", "TOKEN_BUDGET"), "1024"), (("task",), "other"), (("rows",), {}),
                                           (("untrained_validation",), None), (("validation", "200"), None), (("selected_step",), 1),
                                           (("reload_validation",), 9.0), (("adapter_sha256",), "x"), (("steps",), []), (("train_s",), None)))
        g = f"passes/cut-raw-{t}.json"
        yield from ((g, (k,), v) for k, v in (("model", "sql"), ("task", "x"), ("form", "chat"), ("batch", 32), ("cap", 1), ("rows", []), ("steps", 1), ("wall_s", 0)))
        yield from ((g, ("rows", 0, k), v) for k, v in (("id", "x"), ("ok", 2), ("ok", True), ("why", None), ("tokens", 999), ("text", None)))


@pytest.mark.parametrize("name, path, value", list(broken()))
def test_a_broken_field_is_void(tmp_path, name, path, value):
    files = evidence()
    at = files[name]
    for k in path[:-1]:
        at = at[k]
    assert at[path[-1]] != value or type(at[path[-1]]) is not type(value)
    at[path[-1]] = value
    assert verdict(tmp_path, files)["verdict"] == "VOID"


def test_the_two_tasks_need_two_adapters_and_an_intact_reference(tmp_path, monkeypatch):
    files = evidence()
    assert verdict(tmp_path / "good", files)["verdict"] == "WITHIN"
    files["train-api.json"]["adapter_sha256"] = files["train-sql.json"]["adapter_sha256"]
    assert verdict(tmp_path / "same", files)["verdict"] == "VOID"
    monkeypatch.setitem(R.REFERENCE_SHA, "train-sql.json", "0" * 64)
    assert R.reduce_dir(tmp_path / "good")["verdict"] == "VOID"


def test_the_plans_table_is_the_rules():
    from bench.rct import rct_power

    plan = (Path(R.__file__).parent / "RCT-PREREG.md").read_text()
    for points, cell in ((2, "| 2 | 88 / 73 / 61% |"), (3, "| 3 | 46 / 31 / 23% |")):
        assert cell in plan
        got = [100 * rct_power.share(points / 100, f, runs=4000)["WITHIN"] for f in (0.10, 0.15, 0.20)]
        assert got == pytest.approx([float(x) for x in cell.split("|")[2].strip(" %").split("/")], abs=3)


# ---- the runner's order and stops, without a model --------------------------------------------------------------------
def play(tmp_path, files, left=1e5):
    """``rct_run.tasks`` with a stand-in that drops the ready files of the process it is asked to run."""
    from bench.rct import rct_run

    (tmp_path / "passes").mkdir(parents=True)
    (tmp_path / "launch.json").write_text(json.dumps(files["launch.json"]))
    ran = []

    def call(process, seconds):
        ran.append(process)
        mine = [n for n in files if process in n] or ["nofit.json"]
        for n in mine:
            (tmp_path / n).write_text(json.dumps(files[n]))
    rct_run.tasks(types.SimpleNamespace(out=tmp_path, deadline=time.time() + left), call)
    return ran, R.reduce_dir(tmp_path)["verdict"]


def test_the_runner_follows_the_plan(tmp_path):
    assert play(tmp_path / "a", evidence()) == (["sql", "api"], "WITHIN")
    assert play(tmp_path / "b", evidence((37,))) == (["sql"], "STOP_SQL")
    said = {"schema": R.SCHEMA, "task": "sql", "said": "OutOfMemoryError: x", "memory": dict(MEMORY)}
    assert play(tmp_path / "c", {"launch.json": launch(), "nofit.json": said}) == (["sql"], "NO_FIT")
    assert play(tmp_path / "d", evidence(), R.RESERVE + R.FIRST_S - 5) == ([], "REPRICE")
    slow = evidence()
    slow["train-sql.json"]["train_s"] = 9e4
    assert play(tmp_path / "e", slow) == (["sql"], "REPRICE")


def test_a_failed_process_leaves_a_void_verdict(tmp_path, monkeypatch):
    from bench.rct import rct_run

    def fail(cmd, **k):
        raise subprocess.CalledProcessError(1, cmd)
    monkeypatch.setattr(rct_run.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        rct_run.run(types.SimpleNamespace(out=tmp_path / "out", snapshot=tmp_path, items=tmp_path, deadline=time.time() + 1e5))
    assert json.loads((tmp_path / "out" / "verdict.json").read_text())["verdict"] == "VOID"
