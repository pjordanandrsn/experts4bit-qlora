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
                rows={t: R.reference(t)[0]["rows"] for t in R.TASKS},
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
    plan = " ".join((Path(R.__file__).parent / "RCT-PREREG.md").read_text().split())
    assert f"It reads one package tree, `{R.PINS['tree']}`, `main`'s own when this registration is pushed." in plan
    assert plan.count(R.PINS["tree"]) == 2 and R.PINS["revision"] in plan and R.PINS["config_sha256"] in plan and f"{R.CAP_BYTES:,} bytes" in plan
    assert (R.MARGIN, R.WIDTH, R.LEARNED, R.FIRST_S, R.RESERVE, R.SLOWER, R.ROOM, R.SEGMENT) == (0.045, 2, 0.9, 2000, 300, 1.25, 2**33, 20 * 2**20)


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
    for k, top in enumerate((R.CAP_BYTES, R.CAP_BYTES + 18 * 2**20)):               # the last segment may reach past the cap
        assert verdict(tmp_path / f"a{k}", {"launch.json": launch(), "nofit.json": dict(said, memory=dict(MEMORY, reserved=top))})["verdict"] == "NO_FIT"
    first = evidence(api=None)
    doc = verdict(tmp_path / "b", dict(first, **{"nofit.json": dict(said, task="api")}))
    assert doc["verdict"] == "NO_FIT" and doc["tasks"]["sql"]["lost"] == 10
    for k, bad in enumerate((dict(said, task="api"), dict(said, said=""), dict(said, memory=dict(MEMORY, card=R.CAP_BYTES + R.ROOM)),
                             dict(said, memory=dict(MEMORY, cap=R.CAP_BYTES + 1)), dict(said, memory=None),
                             dict(said, memory=dict(MEMORY, reserved=R.CAP_BYTES + R.SEGMENT + 1)),
                             dict(said, memory=dict(MEMORY, allocated=2 * 10**9, reserved=2 * 10**9)))):          # refused with the cap nearly empty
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
    yield from (("launch.json", (k,), "0") for k in (*R.PINS, "head", "gpu", "rows"))
    yield from (("launch.json", ("rows", t, split, "sha256"), "0" * 64) for t in R.TASKS for split in R.reference(t)[0]["rows"])
    yield from (("launch.json", ("cap", k), v) for k, v in (("bytes", R.CAP_BYTES * 2), ("allowed_below", False), ("refused_above", False), ("lifted", False)))
    for t in R.TASKS:
        f = f"train-{t}.json"
        yield from ((f, ("memory", k), v) for k, v in (("cap", R.CAP_BYTES * 4), ("reserved", R.CAP_BYTES + R.SEGMENT + 1), ("reserved", 1), ("allocated", 0),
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

    plan = " ".join((Path(R.__file__).parent / "RCT-PREREG.md").read_text().split())
    for sql, api, cell in ((2, 2, "| 2 | 88 / 74 / 60% |"), (3, 3, "| 3 | 45 / 31 / 22% |"), (1.4, 2.1, "WITHIN in 94 / 82 / 70% of cases")):
        assert cell in plan
        got = [100 * rct_power.share((sql / 100, api / 100), f, runs=4000)["WITHIN"] for f in (0.10, 0.15, 0.20)]
        assert got == pytest.approx([float(x) for x in cell.split("%")[0].split("|")[-1].removeprefix("WITHIN in").split("/")], abs=3)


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


@pytest.fixture
def restored(monkeypatch):
    """``main`` sets these for the process it is in: here they are put back."""
    for k in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "PYTORCH_CUDA_ALLOC_CONF"):
        monkeypatch.setenv(k, "")


@pytest.fixture
def started(tmp_path, monkeypatch, restored):
    """``rct_run.main`` with the processes it starts recorded instead of run; each drops its ready files."""
    from bench.rct import rct_run

    calls, files = [], evidence()

    def fake(cmd, **k):
        calls.append((cmd, k))
        out, process = Path(cmd[cmd.index("--out") + 1]), cmd[cmd.index("--process") + 1]
        for n in files:
            if process in n:
                (out / n).write_text(json.dumps(files[n]))
    monkeypatch.setattr(rct_run.subprocess, "run", fake)

    def go(left=5000):
        rct_run.main(["--snapshot", str(tmp_path / "s"), "--items", str(tmp_path / "i"), "--out", str(tmp_path / "out"), "--deadline", str(int(time.time()) + left)])
        return calls, json.loads((tmp_path / "out" / "verdict.json").read_text())["verdict"]
    return go, files, calls, rct_run


def test_the_processes_it_starts(started, tmp_path):
    go, _, _, rct_run = started
    calls, said = go()
    assert said == "WITHIN" and rct_run.os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert rct_run.os.environ["HF_HUB_OFFLINE"] == rct_run.os.environ["HF_DATASETS_OFFLINE"] == "1"
    for (cmd, k), process in zip(calls, ("launch", "sql", "api"), strict=True):
        assert cmd == [sys.executable, "-m", "bench.rct.rct_run", "--process", process, "--snapshot", str(tmp_path / "s"), "--items", str(tmp_path / "i"),
                       "--out", str(tmp_path / "out")]
        assert k["check"] is True and k["cwd"] == rct_run.ROOT
        assert k["timeout"] == 300 if process == "launch" else 4600 < k["timeout"] <= 5000 - R.RESERVE           # ended at the reserve


def test_nothing_trains_after_a_bad_launch_check(started, tmp_path):
    go, files, calls, _ = started
    files["launch.json"]["cap"]["refused_above"] = False
    with pytest.raises(base.Void, match="the memory cap"):
        go()
    assert len(calls) == 1 and json.loads((tmp_path / "out" / "verdict.json").read_text())["verdict"] == "VOID"


def test_a_process_gets_sapis_generation_limit_and_the_card(monkeypatch, restored, tmp_path):
    from bench.rct import rct_run

    seen = []
    monkeypatch.setattr(rct_run, "worker", seen.append)
    rct_run.main(["--snapshot", "s", "--items", "i", "--out", str(tmp_path), "--process", "sql"])
    assert (seen[0].cap, seen[0].device, seen[0].process) == (320, "cuda", "sql") and seen[0].snapshot.is_absolute()


def test_a_failed_process_leaves_a_void_verdict(tmp_path, monkeypatch):
    from bench.rct import rct_run

    def fail(cmd, **k):
        raise subprocess.CalledProcessError(1, cmd)
    monkeypatch.setattr(rct_run.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        rct_run.run(types.SimpleNamespace(out=tmp_path / "out", snapshot=tmp_path, items=tmp_path, deadline=time.time() + 1e5))
    assert json.loads((tmp_path / "out" / "verdict.json").read_text())["verdict"] == "VOID"
