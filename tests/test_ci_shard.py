"""scripts/ci_shard.py splits CI's full suite by test file: every file in exactly one shard, whatever the durations
file says, deterministically, and the two DQ11 science files never (they run in their own step)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import ci_shard  # noqa: E402

FILES = [f"tests/test_{c}.py" for c in "abcdefghij"]


def _placed(shards):
    return [f for s in shards for f in s]


def test_every_file_lands_in_exactly_one_shard_and_each_shard_is_in_name_order():
    shards = ci_shard.plan(FILES, {"tests/test_a.py": 100.0, "tests/test_b.py": 1.0}, 4)
    assert sorted(_placed(shards)) == FILES and len(_placed(shards)) == len(FILES)
    assert all(s == sorted(s) for s in shards)


def test_the_split_is_deterministic_and_balances_by_time():
    d = {"tests/test_a.py": 60.0, "tests/test_b.py": 30.0, "tests/test_c.py": 30.0}
    one = ci_shard.plan(FILES[:3], d, 2)
    assert one == ci_shard.plan(list(reversed(FILES[:3])), d, 2)
    assert one == [["tests/test_a.py"], ["tests/test_b.py", "tests/test_c.py"]]


def test_shard_1_starts_with_the_time_of_its_jobs_other_steps():
    d = dict.fromkeys(FILES, 10.0)
    shards = ci_shard.plan(FILES, d, 3, 20.0)
    assert [len(s) for s in shards] == [2, 4, 4] and sorted(_placed(shards)) == FILES


def test_missing_or_stale_durations_cost_time_never_coverage():
    """A new file has no entry (it costs the median); an entry for a deleted file is ignored."""
    stale = {"tests/test_gone.py": 500.0, "tests/test_a.py": 5.0}
    shards = ci_shard.plan(FILES, stale, 3)
    assert sorted(_placed(shards)) == FILES
    assert ci_shard.plan(FILES, {}, 3) and sorted(_placed(ci_shard.plan(FILES, {}, 3))) == FILES


def test_the_real_suite_splits_cleanly_and_leaves_out_only_the_dq11_science_files():
    files = ci_shard.test_files()
    assert files and not set(files) & set(ci_shard.IGNORED)
    assert set(ci_shard.IGNORED) <= {p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").glob("test_*.py")}
    assert Path(__file__).relative_to(ROOT).as_posix() in files
    shards = ci_shard.plan(files, ci_shard.load_durations(), 16, ci_shard.FIRST_SHARD_SECONDS)
    assert sorted(_placed(shards)) == files and all(shards)
    assert ci_shard.main(["--shards", "16", "--check"]) == 0


def test_durations_come_from_a_junit_report_by_file(tmp_path):
    xml = tmp_path / "j.xml"
    xml.write_text(
        '<testsuites><testsuite>'
        '<testcase classname="tests.test_a" name="t1" time="1.5"/>'
        '<testcase classname="tests.test_a.TestThing" name="t2" time="2.0"/>'
        '<testcase classname="tests.test_b" name="t3" time="0.25"/>'
        '<testcase classname="bench.p1.test_registration" name="t4" time="9"/>'
        '</testsuite></testsuites>', encoding="utf-8")
    assert ci_shard.durations_from_junit(xml) == {"tests/test_a.py": 3.5, "tests/test_b.py": 0.25}


def test_the_times_of_several_runs_are_their_median(tmp_path, monkeypatch):
    reports = []
    for i, seconds in enumerate((4.0, 5.0, 60.0)):
        reports.append(tmp_path / f"{i}.xml")
        reports[-1].write_text(f'<testsuite><testcase classname="tests.test_a" name="t" time="{seconds}"/></testsuite>', encoding="utf-8")
    monkeypatch.setattr(ci_shard, "ROOT", tmp_path)
    monkeypatch.setattr(ci_shard, "test_files", lambda: FILES)
    (tmp_path / "scripts").mkdir()
    assert ci_shard.main(["--write-durations", *map(str, reports)]) == 0
    assert ci_shard.load_durations(tmp_path) == {"tests/test_a.py": 5.0}


def test_a_shard_is_written_one_file_per_line(tmp_path):
    out = tmp_path / "s.txt"
    assert ci_shard.main(["--shards", "4", "--index", "2", "--out", str(out)]) == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines and all(ln.startswith("tests/") and ln.endswith(".py") for ln in lines)
