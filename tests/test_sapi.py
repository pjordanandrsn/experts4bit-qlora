# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""SAPI's scorers, frozen split and verdict (bench/sapi). No model, network or torch."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.sapi import sapi_data as D
from bench.sapi import sapi_reduce as R

SQL = dict(task="sql", id="s", question="q", context="CREATE TABLE t (a INT, b TEXT); INSERT INTO t VALUES (2,'x;y'),(1,'z');",
           reference="SELECT a FROM t")
ORDERED = dict(SQL, reference="SELECT a FROM t ORDER BY a")
API = dict(task="api", id="a", question="q", tools="[]", reference="[get(x=1, y='a'), put(z=[True, 2.0])]")


MADE = "CREATE TABLE m (g INT, x); INSERT INTO m VALUES (1,3),(1,1),(1,NULL),(2,1),(2,2.5),(2,7),(2,-4),(3,NULL),(4,9007199254740993),(4,2)"
FRAMES = {"SELECT median(g) OVER (ORDER BY rowid ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) FROM m WHERE g < 3": [[None], [1], [1], [1], [1], [2], [2]],
          "SELECT median(g) FILTER (WHERE g > 1) OVER (ORDER BY rowid) FROM m WHERE g < 3": [[None]] * 3 + [[2]] * 4}


@pytest.mark.parametrize("own", [False, True] if D.HAS_MEDIAN else [False])
def test_median_with_and_without_the_built_in_one(monkeypatch, own):
    """median() is a build option of SQLite. A build without it gets the scorer's, which says the same."""
    monkeypatch.setattr(D, "HAS_MEDIAN", own)
    for ask, want in {"SELECT g, median(x) FROM m GROUP BY g ORDER BY g": [(1, 2), (2, 1.75), (3, None), (4, 4503599627370497)],
                      "SELECT MEDIAN(x) FROM m WHERE g > 9": [(None,)], "SELECT median(DISTINCT g) FROM m": [(2.5,)],
                      "SELECT median(x) FILTER (WHERE g = 2) FROM m": [(1.75,)], "SELECT median('a') FROM m": None, "SELECT median(9e999) FROM m": None}.items():
        assert D.run_sql(MADE, ask) == (want, "query: OperationalError" if want is None else None), ask


@pytest.mark.parametrize("own", [False, True] if D.HAS_MEDIAN else [False])
@pytest.mark.parametrize("ask", FRAMES)
def test_an_empty_frame_does_not_end_the_process(own, ask):
    """In a child process, so that a crash is a failure here: Python's own window functions end it. The scorer's median() is refused as one."""
    code = f"import json; from bench.sapi import sapi_data as D; D.HAS_MEDIAN = {own}; print(json.dumps(D.run_sql({MADE!r}, {ask!r})))"
    r = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.returncode
    assert json.loads(r.stdout) == ([FRAMES[ask], None] if own else [None, "query: OperationalError"])


@pytest.mark.parametrize("item,text,ok", [
    (SQL, "SELECT a FROM t;", 1), (SQL, "```sql\nSELECT a FROM t\n```\nDone.", 1), (SQL, "SELECT a FROM t ORDER BY a DESC", 1),
    (SQL, "SELECT a FROM t WHERE b = 'x;y'", 0), (SQL, "SELECT b FROM t", 0), (SQL, "The answer is 2", 0), (SQL, "", 0),
    (ORDERED, "SELECT a FROM t ORDER BY a DESC", 0), (ORDERED, "SELECT a FROM t ORDER BY 1", 1),
    (SQL, "DELETE FROM t", 0), (SQL, "PRAGMA table_info(t)", 0), (SQL, "ATTACH DATABASE '/tmp/x' AS y", 0),
    (SQL, "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) SELECT count(*) FROM n", 0),
    (SQL, "```sqlite\nSELECT a FROM t\n```", 1), (SQL, "```SQLite\nSELECT a FROM t;", 1), (SQL, "```SELECT a FROM t```", 1), (SQL, "```SELECT\na FROM t```", 1),
    (SQL, "With the data above:\n```sql\nSELECT a FROM t\n```", 1), (SQL, "Select the rows like this:\n```\nSELECT a FROM t\n```", 1),
    (SQL, "Here.\n### Query\n```sql\nSELECT a FROM t;\n```", 1), (SQL, "--\n```sql\nSELECT a FROM t\n```", 1), (SQL, "-- a\nSELECT a FROM t", 1),
    (SQL, "WITH c AS (SELECT a FROM t) SELECT a FROM c;", 1), (SQL, "SELECT a FROM t;\nwhich reads:\n```sql\nSELECT b FROM t```", 1),
    (SQL, "Here you go; it works:\n```sqlite\nSELECT a FROM t;\n```\nBye.", 1), (SQL, "SELECT a FROM t\n```sql\nSELECT b FROM t```", 1),
    (API, "Sure.\n```python\n[get(x=1, y='a'), put(z=[True, 2])]\n```", 1),
    (API, "[put(z=[true, 2]), get(y='a', x=1.0)]", 1), (API, "[get(x=1, y='a')]", 0), (API, "[get(x='1', y='a'), put(z=[True, 2])]", 0),
    (API, "get(x=1)", 0), (API, "[get(1, y='a'), put(z=[True, 2])]", 0), (API, "[get(x=__import__('os')), put(z=[True, 2])]", 0),
    (API, "```python\n[get(x=1, y='a'), put(z=[True, 2])]\n```", 1), (API, "", 0),
])
def test_scores(item, text, ok):
    assert D.SCORE[item["task"]](item, text)[0] == ok


def test_a_name_with_spaces_and_brackets_in_a_string_parse():
    assert D.parse_calls("[Market Trends API(a='x)], (', b={'k': null})]") == [["Market Trends API", {"a": "x)], (", "b": {"k": None}}]]


@pytest.mark.parametrize("item,text", [
    (SQL, "SELECT a FROM t WHERE b = 'x;y'; SELECT 1"), (SQL, "```sql\nSELECT a FROM t\n```\nbecause"), (SQL, "SELECT a FROM t\n### Next"),
    (SQL, "With the data:\n```sql\nSELECT a FROM t\n```\nDone"), (SQL, "Select it:\n```\nSELECT a FROM t;\n```\n"),
    (SQL, "Here.\n### Query\n```sql\nSELECT a FROM t;\n```\n"), (SQL, "SELECT a FROM t;\nThat is:\n```sql\nSELECT b FROM t```"),
    (SQL, "Well; here:\n```sqlite\nSELECT a FROM t\n```\nDone"), (SQL, "```sqlite\nSELECT a FROM t;\n```"),
    (API, "Calls:\n```\n[get(x=1, y='a'), put(z=[True, 2])]\n```\nDone"),
    (API, "[get(x=1, y='a'), put(z=[True, 2])] and more"), (API, "I would call get")])
def test_stopping_early_never_changes_the_score(item, text):
    full = D.SCORE[item["task"]](item, text)
    cut = next((text[:n] for n in range(1, len(text) + 1) if D.finished(item["task"], text[:n])), text)
    assert D.SCORE[item["task"]](item, cut) == full
    assert (cut != text) == ("I would" not in text)


@pytest.mark.parametrize("query,some", [
    ("SELECT a FROM t WHERE a > 1 AND b = 'x and y' ORDER BY a DESC", ["SELECT a FROM t  ORDER BY a DESC", "SELECT a FROM t WHERE a < 1 "
     "AND b = 'x and y' ORDER BY a DESC", "SELECT a FROM t WHERE a > 1  ORDER BY a DESC", "SELECT a FROM t WHERE a > 1 AND b = 'x and y' ORDER BY a asc",
     "SELECT a FROM t WHERE a > 1 AND b != 'x and y' ORDER BY a DESC", "SELECT a FROM t WHERE a > 1 AND b = 'x and y'"]),
    ("SELECT SUM(a) FROM t WHERE a BETWEEN 1 AND 2", ["SELECT avg(a) FROM t WHERE a BETWEEN 1 AND 2", "SELECT SUM(a) FROM t  "]),
    ("SELECT DISTINCT a FROM t WHERE a IN (SELECT a FROM t WHERE a > 1) LIMIT 1", ["SELECT  a FROM t WHERE a IN (SELECT a FROM t WHERE a > 1) "
     "LIMIT 1", "SELECT DISTINCT a FROM t WHERE a IN (SELECT a FROM t  ) LIMIT 1"])])
def test_mutants_are_single_mistakes(query, some):
    flat = {re.sub(r"\s+", " ", m).strip() for m in D.mutants(query)}
    assert {re.sub(r"\s+", " ", m).strip() for m in some} <= flat and query not in flat
    assert not any("BETWEEN 1 2" in m or re.search(r"BETWEEN 1\s*$", m) for m in flat)


def test_an_item_that_cannot_see_a_mistake_is_left_out():
    assert D.telling(dict(SQL, reference="SELECT a FROM t WHERE b = 'x;y'"))
    assert not D.telling(dict(SQL, reference="SELECT a FROM t WHERE a > 0"))            # the WHERE changes nothing here
    assert not D.telling(dict(SQL, reference="SELECT a FROM t"))                        # nothing to get wrong
    assert not D.telling(dict(SQL, reference="SELECT a FROM t WHERE b = 'z'", context=SQL["context"].replace("(2,", "(1,")))
    assert not D.telling(dict(SQL, reference="SELECT a FROM t WHERE b = 'z'"))          # SELECT 1 is right
    assert not D.telling(dict(SQL, reference="SELECT SUM(a) FROM t WHERE b = 'z'"))     # one row: SUM is AVG


def test_look_alikes_share_a_key_or_count_as_alike():
    f = lambda name: D.keys(dict(task="api", question=name, tools=json.dumps([{"name": name}])))  # noqa: E731
    assert f("Get Market-Trends (v2)") & f("getMarket_trends v2")
    other_rows = dict(SQL, question="r", context=SQL["context"].replace("(2,", "(3,"))
    assert D.keys(SQL) & D.keys(other_rows)
    a, b, c = map(D._grams, ("What is the total revenue in 2021?", "What is the total revenue in 2022?", "List every tree species."))
    assert D.alike(a, [c, b]) and not D.alike(a, [c])


def test_an_unrunnable_reference_is_an_error_not_a_zero():
    with pytest.raises(ValueError, match="reference"):
        D.score_sql(dict(SQL, reference="SELECT nope FROM t"), "SELECT a FROM t")


def test_the_frozen_split_is_disjoint_in_its_ids():
    doc = json.loads((Path(D.__file__).with_name("sapi_ids.json")).read_text())
    for task, parts in doc["items"].items():
        assert {p: len(v["ids"]) for p, v in parts.items()} == D.SIZES[task]
        if task == "api":                                           # one source file, so ids are comparable
            ids = [i for v in parts.values() for i in v["ids"]]
            assert len(set(ids)) == len(ids)


def test_split_keeps_shared_schemas_functions_and_questions_out_of_training():
    def item(i, tool):
        return dict(task="api", id=str(i), question=f"ask {i}", reference="[f()]", tools=json.dumps([{"name": tool}]))
    pool = [item(i, f"f{i % 30}") for i in range(300)]
    out = D.split(pool, pool, {"test": 5, "val": 3, "train": 40})
    held = set().union(*(D.keys(it) for p in ("test", "val") for it in out[p]))
    assert not any(D.keys(it) & held for it in out["train"])
    assert not set().union(*map(D.keys, out["test"])) & set().union(*map(D.keys, out["val"]))
    with pytest.raises(ValueError, match="train"):
        D.split(pool, pool, {"test": 5, "val": 3, "train": 4000})


# ---- the verdict ----------------------------------------------------------------------------------------------------
def path_block():
    fused = dict(patched=40, rebound=40, skipped={}, dgrad=[True])
    return dict(fast_train=True, expert_modules=40, fused=fused, layer_major=False, offload_experts=False, oom_backoffs=0,
                backward_prefetch={"engaged": False}, backward_index_cache={"engaged": False})


IDS = R.frozen_ids()


def put(out, name, **doc):
    (out / "passes").mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(dict(schema=R.SCHEMA, **doc)))


def put_pass(out, name, model, task, form, batch, right, wall=200.0, flip=0, steps=1000):
    ids = IDS[task][:64 if batch == R.REPEAT_BATCH else 800]
    rows = [{"id": k, "ok": int((i * 7919 % 800 < right * 800) != (i < flip)), "tokens": 5, "why": R.GOOD[task], "text": ""} for i, k in enumerate(ids)]
    put(out, f"passes/{name}", model=model, task=task, form=form, batch=batch, cap=R.CAP, wall_s=wall, steps=steps, rows=rows)


def put_launch(out):
    ids = D.hashlib.sha256(Path(D.__file__).with_name("sapi_ids.json").read_bytes()).hexdigest()
    put(out, "launch", head="c" * 40, gpu="NVIDIA H100 PCIe", ids_sha256=ids, **R.PINS)


def evidence(out, base=0.5, own=0.7, wall=200.0, flips=0, stack=None, chat=None):
    put_launch(out)
    for t in R.TASKS:
        put_pass(out, f"base-raw-{t}", "base", t, "raw", 128, base)
        put_pass(out, f"base-chat-{t}", "base", t, "chat", 128, base if chat is None else chat)
        put_pass(out, f"repeat-raw-{t}", "base", t, "raw", 32, base, flip=flips, steps=300)
        for who in R.TASKS:
            put_pass(out, f"{who}-raw-{t}", who, t, "raw", 128, own if who == t else base, wall)
        put(out, f"train-{t}", task=t, settings=R.settings(t), path=path_block(), selected_step=150, reload_validation=.8,
            peak_bytes=1, train_s=900.0, adapter_sha256=("a" if t == "sql" else "b") * 64,
            steps=[{"step": k, "loss": 1.0} for k in range(1, 201)], validation={"50": 1, "100": .9, "150": .8, "200": .8})
    s = dict(probes=8, modules=40, sql_half_vs_single=.01, api_half_vs_single=.01, fused_vs_reference=.02,
             control_drop_sql=.3, control_drop_api=.3)
    put(out, "stack", **dict(s, **(stack or {})))
    return out


STACK = ("sql_half_vs_single", "api_half_vs_single", "fused_vs_reference", "control_drop_sql", "control_drop_api")


@pytest.mark.parametrize("kw,verdict", [
    ({}, "PROCEED"), (dict(base=.86, own=.95), "STOP_NO_HEADROOM"), (dict(chat=.86, own=.95), "STOP_NO_HEADROOM"),
    (dict(own=.54), "STOP_NO_GAIN"), (dict(chat=.68), "STOP_NO_GAIN"), (dict(wall=321.0), "REPRICE"), (dict(flips=4), "UNSTEADY"),
    (dict(stack=dict(fused_vs_reference=.06)), "STACK_FAIL"), (dict(stack=dict(fused_vs_reference=.2)), "STACK_FAIL"),
    (dict(stack={k: 0 for k in STACK}), "STACK_UNTESTED"), (dict(stack=dict(control_drop_sql=-1)), "VOID"),
    (dict(stack=dict(control_drop_sql=True)), "VOID"), (dict(stack=dict(modules=0)), "VOID"), (dict(stack=dict(probes=4)), "VOID"), (dict(stack=dict(control_drop_api=.05)), "STACK_UNTESTED"),
    (dict(stack=dict(fused_vs_reference=float("nan"))), "VOID"), (dict(stack=dict(fused_vs_reference=None)), "VOID")])
def test_verdicts(tmp_path, kw, verdict):
    doc = R.reduce_dir(evidence(tmp_path / "e", **kw))
    assert doc["verdict"] == verdict, doc


def test_every_missing_file_fails_closed(tmp_path):
    out = evidence(tmp_path / "e")
    for f in sorted(out.rglob("*.json")):
        text = f.read_text()
        f.unlink()
        assert R.reduce_dir(out)["verdict"] == ("STACK_UNRUN" if f.name == "stack.json" else "VOID"), f.name
        for junk in ("{}", "[]", "null", "", "3"):
            f.write_text(junk)
            assert R.reduce_dir(out)["verdict"] == "VOID", (f.name, junk)
        f.write_text(text)
    assert R.reduce_dir(out)["verdict"] == "PROCEED"


def test_no_headroom_needs_no_later_evidence(tmp_path):
    out = evidence(tmp_path / "e", base=.9)
    for f in [*out.glob("train-*"), out / "stack.json", *(out / "passes").glob("sql-*"), *(out / "passes").glob("api-*")]:
        f.unlink()
    assert R.reduce_dir(out)["verdict"] == "STOP_NO_HEADROOM"


def edited(out, name, edit):
    f = out / f"{name}.json"
    doc = json.loads(f.read_text())
    edit(doc)
    f.write_text(json.dumps(doc))
    return R.reduce_dir(out)["verdict"]


@pytest.mark.parametrize("edit", [
    lambda d: d["steps"].pop(), lambda d: d["steps"][3].update(loss="nan"), lambda d: d["path"].update(oom_backoffs=1),
    lambda d: d["path"].update(fast_train=False), lambda d: d["settings"].update(R="8"), lambda d: d["validation"].pop("50"),
    lambda d: d["validation"].update({"50": None}), lambda d: d["validation"].update({"50": "nan"}), lambda d: d.update(selected_step=None),
    lambda d: d.update(selected_step=200), lambda d: d.update(adapter_sha256="a" * 64), lambda d: d.update(adapter_sha256=None),
    lambda d: d.update(reload_validation=.9), lambda d: d["path"].update(expert_modules=39), lambda d: d.update(peak_bytes=None),
    lambda d: d.update(path=None), lambda d: d.update(validation=[1, 2]), lambda d: d.update(steps=None)])
def test_a_wrong_training_receipt_is_void(tmp_path, edit):
    assert edited(evidence(tmp_path / "e"), "train-api", edit) == "VOID"


@pytest.mark.parametrize("edit", [
    lambda d: d["rows"].reverse(), lambda d: d["rows"][0].update(id="sql-made-up"), lambda d: d["rows"].pop(), lambda d: d["rows"][0].update(ok=True),
    lambda d: d["rows"][0].update(ok=2), lambda d: d["rows"][0].pop("why"), lambda d: d["rows"][0].update(tokens=321), lambda d: d.update(batch=64),
    lambda d: d.update(wall_s=0), lambda d: d.update(wall_s=True), lambda d: d.update(steps=0), lambda d: d.update(steps=1e3), lambda d: d.update(form="chat"),
    lambda d: d["rows"][0].update(ok=1, why="query: x"), lambda d: d["rows"][0].pop("text"), lambda d: d.update(wall_s=1e-9),
    lambda d: [d.update(steps=7), d["rows"][0].update(tokens=320)], lambda d: d.update(rows=[1] * 800), lambda d: d.update(cap=64)])
@pytest.mark.parametrize("name", ["base-raw-sql", "sql-raw-sql"])
def test_a_wrong_pass_is_void(tmp_path, name, edit):
    assert edited(evidence(tmp_path / "e"), f"passes/{name}", edit) == "VOID"


@pytest.mark.parametrize("key", [*R.PINS, "head", "gpu", "ids_sha256"])
def test_a_launch_off_the_pins_is_void(tmp_path, key):
    out = evidence(tmp_path / "e")
    assert edited(out, "launch", lambda d: d.update({key: "x"})) == "VOID"
    assert edited(out, "launch", lambda d: d.pop(key)) == "VOID"


def test_the_registration_names_every_pin():
    text = Path(R.__file__).with_name("SAPI-PREREG.md").read_text()
    pins = dict(R.PINS)
    for v in [*pins.pop("versions").values(), *pins.values()]:
        assert v in text, v


def only(out, names, wall=400.0):
    put_launch(out)
    for n in names:
        f, t = n.split("-")
        put_pass(out, f"base-{n}", "base", t, f, 128, .5, wall)
    return out


def passes(out, pattern="base-*"):
    return [json.loads(p.read_text()) for p in sorted((out / "passes").glob(pattern))]


def test_a_stop_for_time_is_a_price_and_must_follow_from_the_passes(tmp_path):
    out = only(tmp_path / "e", ["raw-sql"])                         # 0.4 s per decode step, 1,000 steps in 7 batches
    assert R.reduce_dir(out)["verdict"] == "VOID"                    # stopped without a reason on file
    need = R.need_s(3, passes(out))
    assert need == pytest.approx(2 * (950 + 960) + 150 + 300 + 25 * 1000 / 7 * .4)
    put(out, "price", stage=3, left_s=need - 1)
    doc = R.reduce_dir(out)
    assert doc["verdict"] == "REPRICE" and doc["price"]["need_s"] == need
    for bad in (dict(stage=2), dict(left_s=need + 1), dict(left_s=None), dict(stage="trained"), dict(stage=True)):
        put(out, "price", **dict(dict(stage=3, left_s=need - 1), **bad))
        assert R.reduce_dir(out)["verdict"] == "VOID", bad
    put(out, "price", stage=3, left_s=need - 1)
    put(out, "stack")
    assert R.reduce_dir(out)["verdict"] == "VOID"                    # evidence from after the stop


def upto(out, stage):
    gone = ["api-raw-*"] + (["sql-raw-*"] if stage == "trained" else [])
    for f in [out / "stack.json", out / "train-api.json", *(p for g in gone for p in (out / "passes").glob(g))]:
        f.unlink()
    if stage == "trained":
        (out / "train-sql.json").unlink()
    put(out, "price", stage=stage, left_s=100.0)
    return out


@pytest.mark.parametrize("stage", ["trained", "api"])
@pytest.mark.parametrize("base,flips,verdict", [(.5, 0, "REPRICE"), (.9, 0, "STOP_NO_HEADROOM"), (.5, 4, "UNSTEADY")])
def test_a_later_stop_for_time_never_hides_an_earlier_verdict(tmp_path, stage, base, flips, verdict):
    assert R.reduce_dir(upto(evidence(tmp_path / "e", base=base, flips=flips), stage))["verdict"] == verdict


def test_a_stop_cannot_stand_beside_a_finished_run_or_without_what_came_before(tmp_path):
    out = evidence(tmp_path / "e")
    for stage in ("trained", "api"):
        put(out, "price", stage=stage, left_s=1.0)
        assert R.reduce_dir(out)["verdict"] == "VOID"
    out = upto(evidence(tmp_path / "f"), "api")
    assert R.reduce_dir(out)["verdict"] == "REPRICE"
    (out / "train-sql.json").unlink()
    assert R.reduce_dir(out)["verdict"] == "VOID"


def test_a_slow_first_specialist_raises_the_price_of_the_second():
    base = [dict(wall_s=200.0, steps=1000)]
    assert R.need_s("api", base, (900, 100)) == R.need_s("api", base) == 150 + 950 + 480 + 300
    assert R.need_s("api", base, (1200, 3000)) == 150 + 1200 + 600 + 300


def test_the_runner_writes_a_stop_the_reducer_accepts(tmp_path):
    import time

    from bench.sapi import sapi_run as run
    out = only(tmp_path / "e", ["raw-sql", "raw-api"])
    assert run.affordable(out, 2, passes(out), time.time() + R.RESERVE + 1e5) and not (out / "price.json").exists()
    assert not run.affordable(out, 2, passes(out), time.time() + R.RESERVE + 4000)
    assert R.reduce_dir(out)["verdict"] == "REPRICE"


def test_the_registration_states_the_reducers_numbers():
    text = (Path(R.__file__).with_name("SAPI-PREREG.md")).read_text()
    flat = re.sub(r"\s+", " ", text)
    for s in ("above 85%", "at least 5 points", "640 s", "more than 5%", "0.05", "three times", "batches of 128", "batches of 32", "320 new tokens",
              "STEPS 200", "SEQ 1024", "9,600 s", "950 s", "2,400 decode steps"):
        assert s in flat, s
    assert D.hashlib.sha256(Path(D.__file__).with_name("sapi_ids.json").read_bytes()).hexdigest() in flat
    order = [v for v in re.findall(r"^\| ([A-Z_]+) \|", text, re.M)]
    assert order == ["STOP_NO_HEADROOM", "UNSTEADY", "REPRICE", "STOP_NO_GAIN", "STACK_FAIL", "STACK_UNTESTED", "STACK_UNRUN", "REPRICE",
                     "PROCEED"]
    assert (540 + 3000 + max(R.NEED.values()) + R.RESERVE) * 1.25 <= 9600
