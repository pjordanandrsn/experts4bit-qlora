# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""MCR without a model: the prompts, the early stop, the scorers and their sandbox, the frozen items, and every verdict."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.mcr import mcr_data as D  # noqa: E402
from bench.mcr import mcr_reduce as R  # noqa: E402

HE = {"entry_point": "add", "prompt": 'from typing import List\n\n\ndef add(a: int, b: int) -> int:\n    """Add."""\n',
      "test": "def check(candidate):\n    assert candidate(1, 2) == 3\n", "canonical_solution": "    return a + b\n"}
MB = {"task_id": 11, "text": "Write a function to add.", "test_list": ["assert add(1, 2) == 3"], "test_setup_code": "",
      "code": "def add(a, b):\n    return a + b\n"}


# ---- the tasks ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text, want", [("so\n**Answer:** 42\n", "42"), ("Answer: 1\nmore\nFinal answer: 2", "2"),
                                        ("> answer = 7 apples", "7 apples"), ("The answer is 18", None), ("answers: 3", None)])
def test_the_answer_is_the_last_answer_line(text, want):
    assert D.answer_line(text) == want


@pytest.mark.parametrize("text, want", [("18 (in 2 days)", 18), ("5 + 3 = 8", 8), ("$1,234.50 per month", D.Fraction("1234.5")),
                                        ("3/4 of it", D.Fraction(3, 4)), ("-.5", D.Fraction(-1, 2)), ("none", None)])
def test_a_number_is_read_where_a_person_would_read_it(text, want):
    assert D.number(text) == want


def test_gsm8k_scores_the_number_on_the_answer_line_only():
    item = D.gsm8k_item(3, {"question": " q ", "answer": "work 2 + 2\n#### 1,234"})
    assert item == {"id": "gsm8k-3", "task": "gsm8k", "question": "q", "reference": "1234"}
    assert D.score_gsm8k(item, "x\nAnswer: $1,234") == (1, "number") and D.score_gsm8k(item, "x\nAnswer: 1235") == (0, "number")
    assert D.score_gsm8k(item, "It is 1234.") == (0, "no answer line") and D.score_gsm8k(item, "Answer: many") == (0, "no number")


@pytest.mark.parametrize("said, reference", [(r"\boxed{\dfrac{1}{2}}", "0.5"), (r"\frac12", "1/2"), ("$x = 5$", "5"),
                                             (r"\text{even}", "even"), ("1,000", "1000"), (r"5\text{ cm}", "5"), (r"\sqrt3", r"\sqrt{3}"),
                                             (r"\left(1,2\right)", "(1,2)"), ("-.5", "-0.5"), (r"90^\circ", "90"), ("7.", "7")])
def test_math_answers_that_differ_only_in_writing_are_the_same(said, reference):
    assert D.score_math500({"reference": reference}, "Answer: " + said) == (1, "form")


def test_math_answers_that_differ_are_different_and_a_boxed_answer_counts_without_a_line():
    assert D.score_math500({"reference": "3"}, "Answer: 4") == (0, "form")
    assert D.score_math500({"reference": r"\frac{2}{3}"}, r"So it is $\boxed{\frac23}$.") == (1, "form")
    assert D.score_math500({"reference": "3"}, "three") == (0, "no answer line")


def test_the_early_stop_waits_for_a_whole_answer():
    assert not D.finished("gsm8k", "a\nAnswer: 4") and D.finished("gsm8k", "a\nAnswer: 4\n") and not D.finished("math500", "a\n")
    assert not D.finished("mbpp", "```python\nx = 1\n") and D.finished("humaneval", "```python\nx = 1\n```")
    assert D.finished("sql", "SELECT 1;") is D.S.finished("sql", "SELECT 1;")             # SAPI's own rule, untouched


def test_the_code_is_the_first_block_or_what_there_is():
    assert D.code_of("text\n```python\ndef f():\n    return 1\n```\nmore\n```\nx\n```") == "def f():\n    return 1\n"
    assert D.code_of("```py\nx = 1\n") == "x = 1\n" and D.code_of("x = 1") == "x = 1"


def test_prompts_carry_the_task_and_sapi_keeps_its_own():
    he, mb = D.humaneval_item(0, HE), D.mbpp_item(0, MB)
    assert HE["prompt"].rstrip("\n") in D.prompt(he) and "assert add(1, 2) == 3" in D.prompt(mb) and mb["id"] == "mbpp-11"
    assert he["head"] == "from typing import List\n\n\n" and D.prompt({"task": "gsm8k", "question": "Q?"}).endswith("Problem:\nQ?")
    sql = {"task": "sql", "context": "CREATE TABLE t (a)", "question": "how many?"}
    assert D.BOTH.prompt(sql) == D.S.prompt(sql) and D.BOTH.SCORE["sql"] is D.S.SCORE["sql"] and set(D.SCORE) == set(D.GOOD) == set(D.CAPS)


def test_programs_run_alone_with_limits():
    assert D.run_python("assert 1 + 1 == 2\n") == (1, "ran") and D.run_python("assert 1 + 1 == 3\n") == (0, "AssertionError")
    assert D.run_python("def f(:\n") == (0, "SyntaxError") and D.run_python("while True: pass\n", wall=1.0) == (0, "timeout")
    assert D.run_python("import os\nassert not [k for k in os.environ if k not in ('PATH', 'HOME', 'TMPDIR', 'PYTHONHASHSEED', "
                        "'__CF_USER_TEXT_ENCODING', 'LC_CTYPE')], sorted(os.environ)\n") == (1, "ran")
    assert D.run_python("import os, time\nif os.fork() == 0:\n    time.sleep(60)\n", wall=1.0)[0] == 1     # and its child is gone


def test_a_whole_function_or_only_its_body_is_run_with_the_tasks_tests(monkeypatch):
    monkeypatch.setattr(D, "secrets_visible", lambda: [])
    he, mb = D.humaneval_item(0, HE), D.mbpp_item(0, MB)
    assert D.score_code(he, "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```") == (1, "ran")
    assert D.score_code(he, "```python\n    return a + b\n```") == (1, "ran") and D.score_code(he, "```python\n    return a - b\n```")[0] == 0
    assert D.score_code(mb, "```python\ndef add(a, b):\n    return a + b\n```") == (1, "ran") and D.score_code(mb, "```python\n```") == (0, "no code")
    assert all(D.telling(it) for it in (he, mb)) and not D.telling(dict(mb, reference="def add(a, b):\n    return 0\n"))


def test_no_models_code_is_run_within_reach_of_a_secret(monkeypatch, tmp_path):
    env = {"HF_TOKEN": "x", "TOKEN_BUDGET": "2048", "TOKENIZERS_PARALLELISM": "false", "OPENAI_API_KEY": "k", "PATH": "/bin"}
    (tmp_path / ".ssh").mkdir()
    for name in ("id_ed25519", "id_ed25519.pub", "known_hosts"):
        (tmp_path / ".ssh" / name).write_text("x")
    assert D.secrets_visible(env, tmp_path) == sorted(["HF_TOKEN", "OPENAI_API_KEY", str(tmp_path / ".ssh" / "id_ed25519")])
    assert D.secrets_visible({"TOKEN_BUDGET": "1", "PATH": "/bin"}, tmp_path / "nobody") == []
    monkeypatch.setattr(D, "secrets_visible", lambda: ["HF_TOKEN"])
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        D.score_code(D.mbpp_item(0, MB), "```python\npass\n```")


# ---- the frozen items -----------------------------------------------------------------------------------------------
def test_items_are_frozen_by_id_and_a_changed_file_is_refused(tmp_path, monkeypatch):
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    from bench.mcr import mcr_items as I

    for t in D.TASKS:
        (tmp_path / t).mkdir()
    pq.write_table(pa.Table.from_pylist([{"question": f"What is {i} + 1?", "answer": f"{i} + 1\n#### {i + 1}"} for i in range(12)]),
                   I.place(tmp_path, "gsm8k"))
    I.place(tmp_path, "math500").write_text("\n".join(json.dumps({"problem": f"p{i}", "answer": r"\frac{%d}{7}" % i, "level": 1 + i % 2})
                                                      for i in range(1, 6)))
    pq.write_table(pa.Table.from_pylist([dict(HE, canonical_solution="    return a + b\n" if i else "    return a - b\n") for i in range(3)]),
                   I.place(tmp_path, "humaneval"))
    pq.write_table(pa.Table.from_pylist([dict(MB, task_id=11 + i) for i in range(4)]), I.place(tmp_path, "mbpp"))
    monkeypatch.setattr(I, "IDS", tmp_path / "ids.json")
    monkeypatch.setattr(I, "TAKE", {"gsm8k": 8})
    doc = I.freeze(tmp_path)
    assert doc["items"]["humaneval"]["left_out"] == ["humaneval-0"] and doc["items"]["gsm8k"]["rows"] == 12
    made = I.rebuild(tmp_path, I.IDS)
    assert [len(made[t]) for t in D.TASKS] == [8, 2, 2, 4] and made["gsm8k"] == I.drawn("gsm8k", I.every(tmp_path, "gsm8k"))
    assert sorted(it["level"] for it in made["math500"]) == [1, 2]                          # of five items two, one of each level
    assert I.freeze(tmp_path) == doc                                                        # the draw is the same every time
    I.place(tmp_path, "math500").write_text(I.place(tmp_path, "math500").read_text().replace("p1", "p9"))
    with pytest.raises(R.base.Void, match="math500: the file differs"):
        I.rebuild(tmp_path, I.IDS)


def test_half_of_each_level_is_drawn_and_one_odd_level_gives_the_larger_half():
    from bench.mcr import mcr_items as I

    made = [{"id": i, "level": level} for i, level in enumerate([3] * 5 + [1] * 3 + [2] * 4 + [4] * 2)]     # 14 items: 7 are drawn
    took = I.halved(made, "level")
    assert [sum(it["level"] == level for it in took) for level in (1, 2, 3, 4)] == [2, 2, 2, 1]
    assert took == I.halved(made, "level") and [it["id"] for it in took] == sorted(it["id"] for it in took)


# ---- the verdict ----------------------------------------------------------------------------------------------------
N_NEW = 300                                                     # items of each new test in the made-up evidence


def a_pass(out, name, model, task, ids, right, batch, tokens=5):
    rows = [{"id": i, "ok": int(ok), "why": D.GOOD[task] if ok else "wrong", "tokens": tokens, "text": "x"} for i, ok in zip(ids, right)]
    doc = {"schema": R.SCHEMA, "model": model, "task": task, "form": R.FORM, "batch": batch, "cap": D.CAPS[task], "wall_s": 1.0,
           "steps": tokens * R.base.batches(len(ids), batch), "rows": rows}
    (out / "passes" / f"{name}.json").write_text(json.dumps(doc))


def arm_file(out, arm, prompts, batches, **more):
    n = R.EXPERTS[arm]
    cut = {"experts": n, "keep_sha256": R.KEEP, "source_config_sha256": R.ORIGINAL["config_sha256"], "compared": R.nmoe.COMPARED,
           "layers": R.nmoe.MODULES, "routed": 3 * R.nmoe.MODULES} if arm == R.ARMS[1] else None
    doc = {"schema": R.SCHEMA, "arm": arm, "experts": [n] * R.nmoe.MODULES, "router_rows": [n] * R.nmoe.MODULES, "config_experts": n,
           "fused": True, "expert_bytes": R.nmoe.expert_bytes(n), "cut": cut, "config_sha256": None if cut else R.ORIGINAL["config_sha256"],
           "prompts_sha256": prompts, "batches": batches, "allocated": 1, "peak": 2, "wall_s": 100.0}
    (out / f"arm-{arm}.json").write_text(json.dumps(dict(doc, **more)))


@pytest.fixture()
def evidence(tmp_path, monkeypatch):
    """A directory that reads NOTHING_TO_RECOVER: the cut answers exactly as the original, and both as NMOE on SAPI's items."""
    ids_file = tmp_path / "mcr_ids.json"
    ids_file.write_text(json.dumps({"items": {t: {"ids": [f"{t}-{i}" for i in range(N_NEW)]} for t in D.TASKS}}))
    monkeypatch.setattr(R, "IDS", ids_file)
    out = tmp_path / "out"
    (out / "passes").mkdir(parents=True)
    launch = dict(R.PINS, schema=R.SCHEMA, original=R.ORIGINAL, keep=R.KEEP, ids_sha256=R.nmoe.ids_sha(), more_sha256=R.more_sha(),
                  head="a" * 40, main="b" * 40, gpu="a card", gpu_bytes=32e9, prompts="c" * 64, secrets=[])
    (out / "launch.json").write_text(json.dumps(launch))
    ids, batches = R.frozen_ids(), dict.fromkeys(R.ALL, 32)
    right = {t: [i % 10 < 7 for i in range(N_NEW)] for t in D.TASKS}                        # the original: 70 % on each new test
    for arm in R.ARMS:
        arm_file(out, arm, launch["prompts"], batches)
        for t in R.ALL:
            a_pass(out, f"{arm}-{R.FORM}-{t}", arm, t, ids[t], R.earlier(arm, t, ids[t]) if t in R.CONTROL else right[t], 32)
    for t in D.TASKS:
        a_pass(out, f"repeat-{R.FORM}-{t}", R.ARMS[0], t, ids[t][:R.REPEAT], right[t][:R.REPEAT], 16)

    def again(arm, task, lose=0, win=0, **kw):
        """The arm's answers to one test written anew, with its first right answers made wrong and first wrong ones right."""
        now, lose, win = list(right[task]), [lose], [win]
        for i, ok in enumerate(now):
            for left, was in ((lose, True), (win, False)):
                if ok == was and left[0]:
                    now[i], left[0] = not was, left[0] - 1
                    break
        a_pass(out, f"{arm}-{R.FORM}-{task}", arm, task, ids[task], now, 32, **kw)
    return out, again, launch


def test_a_cut_that_answers_as_the_original_has_nothing_to_recover(evidence):
    out, _, _ = evidence
    doc = R.reduce_dir(out)
    assert doc["verdict"] == "NOTHING_TO_RECOVER" and doc["control"]["ok"] and doc["readable"] == {"floor": 0.7, "flips": 0.0, "capped": 0.0, "ok": True}
    assert {f: p["state"] for f, p in doc["families"].items()} == {"math": "NO_GAP", "code": "NO_GAP"}
    assert doc["families"]["code"]["items"] == 2 * N_NEW and doc["arms"]["razor128"]["tasks"]["mbpp"]["right"] == 210
    assert {c["changed"] for c in doc["control"]["cells"].values()} == {0}


def test_a_shown_loss_of_four_points_in_one_family_is_a_gap(evidence):
    out, again, _ = evidence
    again("razor128", "humaneval", lose=40)                     # 40 of 600 code items: 6.7 points
    doc = R.reduce_dir(out)
    code = doc["families"]["code"]
    assert doc["verdict"] == "RECOVER" and code["state"] == "GAP" and code["only_original"] == 40 and code["only_cut"] == 0
    assert code["lower"] > R.SHOWN and doc["families"]["math"]["state"] == "NO_GAP" and doc["tasks"]["humaneval"]["loss"] == pytest.approx(40 / 300)


def test_a_loss_that_is_neither_shown_nor_excluded_is_unclear(evidence):
    out, again, _ = evidence
    again("razor128", "gsm8k", lose=40, win=22)                 # 3 points of 600, with many items changing sides
    doc = R.reduce_dir(out)
    math = doc["families"]["math"]
    assert doc["verdict"] == "UNCLEAR" and math["state"] == "UNCLEAR" and math["loss"] == pytest.approx(0.03) and math["upper"] > R.MARGIN


def test_a_cut_that_is_ahead_has_nothing_to_recover(evidence):
    out, again, _ = evidence
    again("razor128", "math500", win=30)
    assert R.reduce_dir(out)["verdict"] == "NOTHING_TO_RECOVER"


@pytest.mark.parametrize("how", ["floor", "flips", "capped"])
def test_an_original_that_cannot_carry_a_comparison_leaves_the_cut_untested(evidence, how):
    out, again, _ = evidence
    (out / "arm-razor128.json").unlink()
    if how == "floor":
        again("orig256", "mbpp", lose=70)                       # 140 of 300
    elif how == "capped":
        again("orig256", "mbpp", tokens=D.CAPS["mbpp"])
    else:
        ids = R.frozen_ids()["gsm8k"][:R.REPEAT]
        a_pass(out, "repeat-chat-gsm8k", "orig256", "gsm8k", ids, [i % 10 >= 7 for i in range(R.REPEAT)], 16)
    doc = R.reduce_dir(out)
    assert doc["verdict"] == "UNTESTED" and not doc["readable"]["ok"] and "families" not in doc
    (out / "price.json").write_text(json.dumps({"schema": R.SCHEMA, "next": "razor128", "left_s": 1.0}))
    assert R.reduce_dir(out)["verdict"] == "VOID"


def test_a_stop_for_time_before_the_cut_has_to_follow_from_the_first_arm(evidence):
    out, _, _ = evidence
    (out / "arm-razor128.json").unlink()
    (out / "price.json").write_text(json.dumps({"schema": R.SCHEMA, "next": "razor128", "left_s": 500.0}))
    doc = R.reduce_dir(out)
    assert doc["verdict"] == "REPRICE" and doc["price"]["need_s"] == R.CUT_S + R.SLOWER * 100.0
    (out / "price.json").write_text(json.dumps({"schema": R.SCHEMA, "next": "razor128", "left_s": 600.0}))
    assert R.reduce_dir(out)["verdict"] == "VOID"


def test_a_harness_that_does_not_read_sapis_items_as_nmoe_did_decides_nothing(evidence):
    out, _, _ = evidence
    ids = R.frozen_ids()["sql"]
    then = R.earlier("orig256", "sql", ids)
    flip = [i for i, ok in enumerate(then) if ok][:R.CONTROL_SLACK + 1]
    a_pass(out, "orig256-chat-sql", "orig256", "sql", ids, [ok and i not in flip for i, ok in enumerate(then)], 32)
    doc = R.reduce_dir(out)
    assert doc["verdict"] == "UNMATCHED" and doc["control"]["cells"]["orig256-sql"]["changed"] == R.CONTROL_SLACK + 1 and "families" in doc
    a_pass(out, "orig256-chat-sql", "orig256", "sql", ids, [ok and i not in flip[1:] for i, ok in enumerate(then)], 32)
    assert R.reduce_dir(out)["verdict"] == "NOTHING_TO_RECOVER"


@pytest.mark.parametrize("what", ["secret", "pin", "ids", "missing", "tokens", "batches", "second arm", "expert count", "prompts"])
def test_broken_evidence_is_void(evidence, what, monkeypatch):
    out, again, launch = evidence
    if what == "secret":
        (out / "launch.json").write_text(json.dumps(dict(launch, secrets=["HF_TOKEN"])))
    elif what == "pin":
        (out / "launch.json").write_text(json.dumps(dict(launch, tree="0" * 40)))
    elif what == "ids":
        a_pass(out, "razor128-chat-mbpp", "razor128", "mbpp", R.frozen_ids()["mbpp"][::-1], [True] * N_NEW, 32)
    elif what == "missing":
        (out / "passes" / "repeat-chat-math500.json").unlink()
    elif what == "tokens":
        again("razor128", "gsm8k", tokens=D.CAPS["gsm8k"] + 1)
    elif what == "batches":
        arm_file(out, "razor128", launch["prompts"], dict(dict.fromkeys(R.ALL, 32), mbpp=16))
    elif what == "second arm":
        again("orig256", "mbpp", lose=70)
    elif what == "expert count":
        arm_file(out, "razor128", launch["prompts"], dict.fromkeys(R.ALL, 32), experts=[127] * 40)
    else:
        arm_file(out, "razor128", launch["prompts"], dict.fromkeys(R.ALL, 32), prompts_sha256="d" * 64)
    assert R.reduce_dir(out)["verdict"] == "VOID"


def test_the_frozen_ids_are_whole():
    from bench.mcr import mcr_items as I

    doc = json.loads(R.IDS.read_text())
    ids = {t: doc["items"][t]["ids"] for t in D.TASKS}
    assert {t: len(v) for t, v in ids.items()} == {"gsm8k": 800, "math500": 250, "humaneval": 164, "mbpp": 498}
    assert all(len(set(v)) == len(v) and all(i.startswith(t + "-") for i in v) for t, v in ids.items())
    assert {t: doc["items"][t]["left_out"] for t in D.TASKS} == {"gsm8k": [], "math500": [], "humaneval": [], "mbpp": ["mbpp-180", "mbpp-493"]}
    assert {t: [s["repository"], s["revision"], s["file"]] for t, s in doc["sources"].items()} == {t: list(I.SOURCES[t]) for t in D.TASKS}
    assert all(len(doc[k][t]["sha256"]) == 64 for k in ("items", "sources") for t in D.TASKS) and doc["seed"] == I.SEED
    assert R.frozen_ids()["mbpp"] == ids["mbpp"] and len(R.frozen_ids()["sql"]) == len(R.frozen_ids()["api"]) == R.CONTROL_N
    assert sum(len(ids[t]) for t in R.FAMILIES["math"]) == 1050 and sum(len(ids[t]) for t in R.FAMILIES["code"]) == 662
    # Amendment 1 halved MATH-500 and left the other three as they were registered.
    assert doc["items"]["math500"]["rows"] == 500 and all(0 <= int(i.split("-")[1]) < 500 for i in ids["math500"])
    assert {t: doc["items"][t]["sha256"] for t in ("gsm8k", "humaneval", "mbpp")} == {
        "gsm8k": "d98c72a1676d406ec5f044486475599fab65a5e7a918594b592a6dff3cb7c6cb",
        "humaneval": "65679e4b6cc36f0dd4e1adda1349cbe212b84965f2d083f542dc714e56f19743",
        "mbpp": "1b63e4df04501e613355fc7c5ff3c559bee6b82c1c6761410db7e2e8e3938a4b"}


def test_importing_the_run_changes_nothing_for_sapi():
    from bench.mcr import mcr_run
    from bench.sapi import sapi_run

    assert sapi_run.D is D.S and callable(mcr_run.six_tests)


def test_the_pins_are_whole_and_the_numbers_are_the_plans():
    assert all(R.PINS.values()) and R.ARMS == ("orig256", "razor128") and R.EXPERTS == {"orig256": 256, "razor128": 128}
    assert (R.MARGIN, R.SHOWN, R.MIN_BASE, R.MAX_FLIPS, R.MAX_CAPPED, R.CONTROL_N, R.CONTROL_SLACK, R.REPEAT) == (0.04, 0.02, 0.5, 0.08, 0.1, 400, 12, 64)
    assert R.ALL == ("sql", "api", "gsm8k", "math500", "humaneval", "mbpp") and R.need_s([]) == R.FIRST_S and R.need_s([1000]) == 1650
    assert D.CAPS == {"gsm8k": 512, "math500": 2048, "humaneval": 768, "mbpp": 512, "leetcode": 1024, "mbpp2": 512, "sql": 320, "api": 320}
