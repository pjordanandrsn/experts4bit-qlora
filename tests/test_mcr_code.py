# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""MCR's Amendment 2: a reading of two code tests that the first reading did not have (bench/mcr/MCR-PREREG-AMENDMENT-2.md)."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.mcr import mcr_data as D
from bench.mcr import mcr_reduce as R

ROOT = Path(__file__).resolve().parents[1]
LC = {"question_id": 1, "difficulty": "Easy", "problem_description": "Add two numbers.\n",
      "starter_code": "class Solution:\n    def add(self, a: int, b: int) -> int:\n        ", "prompt": "from typing import *\n",
      "entry_point": "Solution().add", "test": "def check(candidate):\n    assert candidate(a = 1, b = 2) == 3\n",
      "completion": "class Solution:\n    def add(self, a: int, b: int) -> int:\n        return a + b\n"}
MB = {"task_id": 601, "text": "Write a function to add.", "test_list": ["assert add(1, 2) == 3"], "test_setup_code": "",
      "code": "def add(a, b):\n    return a + b\n"}
N = 1200                                                        # items of each new test in the made-up evidence
FROZEN = {"leetcode": (2869, 2077, 82), "mbpp2": (474, 474, 0)}  # rows of the files, items kept, items left out
AMENDMENT = "7872a68995c953d2b9c62ad305c1e1b7accd0c4e9d6b7bfbc5fc9310688685f7"               # the text as registered


def helper(name):
    spec = importlib.util.spec_from_file_location("mcr_" + name, ROOT / "tests" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def code(monkeypatch):
    """This process speaks of the code reading for one test, and of the first again after it."""
    for k in ("READING", "ALL", "FAMILIES", "IDS", "FIRST_S"):
        monkeypatch.setattr(R, k, getattr(R, k))
    monkeypatch.setattr(D, "TASKS", D.TASKS)
    R.use("code")


def test_the_reading_names_its_tests_its_ids_and_its_time(code):
    assert D.TASKS == ("leetcode", "mbpp2") and R.ALL == ("sql", "api", "leetcode", "mbpp2") and R.FAMILIES == {"code": D.TASKS}
    assert R.IDS.name == "mcr_ids_code.json" and R.need_s([]) == 17500 and R.need_s([1000]) == 1650
    R.use("first")
    assert D.TASKS == D.READINGS["first"] and set(R.FAMILIES) == {"math", "code"} and R.IDS.name == "mcr_ids.json" and R.need_s([]) == 9000
    with pytest.raises(R.base.Void, match="reading"):
        R.use("another")


def test_a_class_is_run_after_the_data_sets_imports_and_before_its_tests(monkeypatch):
    item = D.leetcode_item(0, LC)
    assert (item["id"], item["task"], item["level"]) == ("leetcode-1", "leetcode", "Easy") and D.CAPS["leetcode"] == 1024
    text = D.prompt(item)
    assert "Add two numbers." in text and "def add(self, a: int, b: int) -> int:" in text and "the whole class" in text
    assert D.telling(item) and D.run_python(D.program(item, LC["completion"])) == (1, "ran")
    assert D.run_python(D.program(item, LC["completion"].replace("a + b", "a - b"))) == (0, "AssertionError")
    assert D.run_python(D.program(item, "def add(a, b):\n    return a + b\n")) == (0, "NameError")     # the entry point is a class's
    assert D.run_python(D.program(item, "class Solution:\n    def add(self, a, b) -> List[int]:\n        return a + b\n")) == (1, "ran")
    assert D.finished("leetcode", "```python\nx\n```") and not D.finished("leetcode", "```python\nx\n")
    assert D.SCORE["leetcode"] is D.score_code is D.SCORE["mbpp2"] and D.BARE == ("leetcode",)
    # These programs see the standard library alone, so that an answer scores the same on every machine. MBPP's run as before.
    assert D.run_python("import pytest\n")[0] == 1 and D.run_python("import pytest\n", bare=True) == (0, "ModuleNotFoundError")
    monkeypatch.setattr(D, "secrets_visible", lambda *a, **k: [])
    plain, third = "```python\n%s```", "```python\nimport pytest\n%s```"
    assert D.score_code(item, plain % LC["completion"]) == (1, "ran") and D.score_code(item, third % LC["completion"]) == (0, "ModuleNotFoundError")
    assert D.score_code(D.mbpp2_item(0, MB), third % MB["code"]) == (1, "ran")


def test_mbpps_other_splits_are_a_test_of_their_own_with_mbpps_prompt_and_limit():
    item = D.mbpp2_item(0, MB)
    assert (item["id"], item["task"]) == ("mbpp-601", "mbpp2") and D.CAPS["mbpp2"] == D.CAPS["mbpp"] and D.telling(item)
    assert D.prompt(item) == D.prompt(dict(item, task="mbpp")) and D.program(item, "x = 1") == D.program(dict(item, task="mbpp"), "x = 1")


def test_the_reading_freezes_several_files_and_only_the_easier_problems(tmp_path, code):
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    from bench.mcr import mcr_items as I

    for t in D.TASKS:
        (tmp_path / t).mkdir()
    wrong = LC["completion"].replace("a + b", "a - b")
    rows = [dict(LC, question_id=i + 1, difficulty=level, completion=wrong if i == 2 else LC["completion"])
            for i, level in enumerate(["Easy", "Hard", "Medium", "Medium"])]
    rows[3]["problem_description"] = "A line\u2028inside one string."                  # a line end for str.splitlines, not for JSON lines
    train, test = (I.place(tmp_path, "leetcode", name) for name in I.names("leetcode"))
    train.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[:3]), encoding="utf-8")
    test.write_text(json.dumps(rows[3], ensure_ascii=False) + "\n", encoding="utf-8")
    for k, name in enumerate(I.names("mbpp2")):
        pq.write_table(pa.Table.from_pylist([dict(MB, task_id=601 + 10 * k + i) for i in range(2)]), I.place(tmp_path, "mbpp2", name))
    ids = tmp_path / "ids.json"
    doc = I.freeze(tmp_path, ids)
    assert set(doc["items"]) == set(D.TASKS) and doc["items"]["leetcode"]["rows"] == 4
    assert doc["items"]["leetcode"]["ids"] == ["leetcode-1", "leetcode-4"] and doc["items"]["leetcode"]["left_out"] == ["leetcode-3"]
    assert doc["items"]["mbpp2"]["ids"] == [f"mbpp-{n}" for n in (601, 602, 611, 612, 621, 622)]
    assert doc["sources"]["leetcode"]["file"] == list(I.names("leetcode")) and len(doc["sources"]["mbpp2"]["sha256"]) == 3
    made = I.rebuild(tmp_path, ids)
    assert [len(made[t]) for t in D.TASKS] == [2, 6] and made["leetcode"][1]["question"] == "A line\u2028inside one string."
    assert I.freeze(tmp_path, ids) == doc
    test.write_text(test.read_text(encoding="utf-8").replace("A line", "Another line"), encoding="utf-8")
    with pytest.raises(R.base.Void, match="leetcode: the file differs"):
        I.rebuild(tmp_path, ids)


def test_the_frozen_items_of_the_reading_are_whole(code):
    from bench.mcr import mcr_items as I

    doc = json.loads(R.IDS.read_text(encoding="utf-8"))
    ids = {t: doc["items"][t]["ids"] for t in D.TASKS}
    assert doc["schema"] == I.SCHEMA and set(doc["items"]) == set(doc["sources"]) == set(D.TASKS)
    assert {t: (doc["items"][t]["rows"], len(ids[t]), len(doc["items"][t]["left_out"])) for t in D.TASKS} == FROZEN
    assert all(len(set(v)) == len(v) and not set(v) & set(doc["items"][t]["left_out"]) for t, v in ids.items())
    assert {t: [s["repository"], s["revision"], s["file"]] for t, s in doc["sources"].items()} == {
        t: [I.SOURCES[t][0], I.SOURCES[t][1], list(I.SOURCES[t][2])] for t in D.TASKS}
    assert all(len(doc["items"][t]["sha256"]) == 64 and all(len(x) == 64 for x in doc["sources"][t]["sha256"]) for t in D.TASKS)
    first = json.loads(R.IDS_OF["first"].read_text(encoding="utf-8"))["items"]["mbpp"]
    assert not set(ids["mbpp2"]) & (set(first["ids"]) | set(first["left_out"]))             # no item of the test split the plan read
    assert I.SOURCES["mbpp2"][:2] == I.SOURCES["mbpp"][:2] and R.frozen_ids()["leetcode"] == ids["leetcode"]


def test_the_amendment_reads_as_it_was_registered_and_counts_the_frozen_items():
    text = (ROOT / "bench" / "mcr" / "MCR-PREREG-AMENDMENT-2.md").read_bytes()
    assert hashlib.sha256(text).hexdigest() == AMENDMENT
    page, (lc, mb) = text.decode(), (FROZEN[t][1] for t in ("leetcode", "mbpp2"))
    assert f"| `leetcode` | {lc:,} |" in page and f"| `mbpp2` | {mb} |" in page and f"`leetcode` and `mbpp2`, {lc + mb:,} items" in page
    assert f"({FROZEN['leetcode'][2]}: 60 import a module" in page and f"together, {662 + lc + mb:,} items" in page
    assert "needs 17,500 s left" in page and R.FIRST_OF["code"] == 17500 and "longer than 2,600 characters" in page


@pytest.fixture()
def evidence(tmp_path, code, monkeypatch):
    """A directory of the code reading that reads NOTHING_TO_RECOVER: the cut answers exactly as the original."""
    T = helper("test_mcr")
    ids_file = tmp_path / "mcr_ids_code.json"
    ids_file.write_text(json.dumps({"items": {t: {"ids": [f"{t}-{i}" for i in range(N)]} for t in D.TASKS}}))
    monkeypatch.setattr(R, "IDS", ids_file)
    out = tmp_path / "out"
    (out / "passes").mkdir(parents=True)
    launch = dict(R.PINS, schema=R.SCHEMA, reading="code", original=R.ORIGINAL, keep=R.KEEP, ids_sha256=R.nmoe.ids_sha(),
                  more_sha256=R.more_sha(), head="a" * 40, main="b" * 40, gpu="a card", gpu_bytes=32e9, prompts="c" * 64, secrets=[])
    (out / "launch.json").write_text(json.dumps(launch))
    ids, batches = R.frozen_ids(), dict.fromkeys(R.ALL, 32)
    right = {t: [i % 10 < 7 for i in range(N)] for t in D.TASKS}                            # the original: 70 % on each new test

    def write(arm, task, lose=0, share=None):
        """The arm's answers to one test: the original's, with its first ``lose`` right answers made wrong."""
        now = [i % 10 < share for i in range(N)] if share is not None else list(right[task])
        for i, ok in enumerate(now):
            if ok and lose:
                now[i], lose = False, lose - 1
        T.a_pass(out, f"{arm}-{R.FORM}-{task}", arm, task, ids[task], now, 32)
    for arm in R.ARMS:
        T.arm_file(out, arm, launch["prompts"], batches)
        for t in R.CONTROL:
            T.a_pass(out, f"{arm}-{R.FORM}-{t}", arm, t, ids[t], R.earlier(arm, t, ids[t]), 32)
        for t in D.TASKS:
            write(arm, t)
    for t in D.TASKS:
        T.a_pass(out, f"repeat-{R.FORM}-{t}", R.ARMS[0], t, ids[t][:R.REPEAT], right[t][:R.REPEAT], 16)
    return out, write, launch


def test_the_reading_decides_on_its_own_code_family(evidence):
    out, write, _ = evidence
    doc = R.reduce_dir(out)
    assert doc["verdict"] == "NOTHING_TO_RECOVER" and doc["reading"] == "code" and set(doc["families"]) == {"code"}, doc
    assert doc["families"]["code"]["items"] == 2 * N and set(doc["tasks"]) == set(R.ALL) and doc["readable"]["ok"] and doc["control"]["ok"]
    for lose, want in ((60, "NOTHING_TO_RECOVER"), (84, "UNCLEAR"), (144, "RECOVER")):       # 2.5, 3.5 and 6 points of 2,400 items
        write("razor128", "leetcode", lose=lose)
        doc = R.reduce_dir(out)
        assert doc["verdict"] == want and doc["families"]["code"]["only_original"] == lose, (lose, doc["families"])


def test_the_conditions_are_read_on_the_two_new_tests(evidence):
    out, write, _ = evidence
    write("orig256", "mbpp2", share=4)                          # the original at 40 % on one of the two
    (out / "arm-razor128.json").unlink()
    doc = R.reduce_dir(out)
    assert doc["verdict"] == "UNTESTED" and doc["readable"]["floor"] == 0.4 and "families" not in doc, doc


def test_evidence_names_its_reading_and_the_process_keeps_its_own(evidence, monkeypatch):
    out, _, launch = evidence
    monkeypatch.setitem(R.IDS_OF, "code", R.IDS)                # the made-up ids, for a process that speaks of the first reading
    R.use("first")
    own = (R.READING, D.TASKS, R.ALL, R.FAMILIES, R.IDS, R.FIRST_S)
    assert R.reduce_dir(out)["verdict"] == "NOTHING_TO_RECOVER" and (R.READING, D.TASKS, R.ALL, R.FAMILIES, R.IDS, R.FIRST_S) == own
    (out / "launch.json").write_text(json.dumps({k: v for k, v in launch.items() if k != "reading"}))
    assert R.reduce_dir(out)["verdict"] == "VOID"               # one reading's evidence under the other's name
    (out / "launch.json").write_text(json.dumps(dict(launch, reading="another")))
    assert R.reduce_dir(out)["verdict"] == "VOID" and (R.READING, D.TASKS, R.IDS) == (own[0], own[1], own[4])
