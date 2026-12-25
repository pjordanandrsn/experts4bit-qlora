#!/usr/bin/env python3
"""Split the full CI test suite into shards by test FILE, so CI's full path runs in parallel jobs.

    python scripts/ci_shard.py --shards 16 --index 2 [--out FILE]  # the test files shard 2 of 16 runs, one per line
    python scripts/ci_shard.py --shards 16 --check                 # every file in exactly one shard; print the plan

Why files, not tests. Some tests still read state an earlier file left behind (#2283 fixed the leaks found so far),
so a split that interleaves tests from one file across workers, or runs files in parallel inside one process, can turn a
passing suite red or, worse, green for the wrong reason. A shard runs whole files, in the alphabetical order pytest
would have run them in, in one process.

The split is deterministic: the largest files first, each to the shard with the least time so far (ties to the lowest
shard), using the per-file seconds in ``scripts/ci_test_durations.json``. Shard 1 starts with ``FIRST_SHARD_SECONDS``
already on it, because lint-and-test runs it after that job's other steps. A file that has no entry there (a new test
file) costs the median of the known files; an entry for a file that no longer exists is ignored. So the durations file
only balances the shards: it can never drop a file, and a stale one costs time, not coverage. Refresh it with
``--write-durations JUNIT_XML...`` from the ``junit-shard-*`` artifacts of one or more full CI runs (each shard uploads
its ``--junitxml`` report). A file runs in one shard of a run, and its time is the median over the reports that have it:
runners differ by half or more in speed, so several runs give steadier times than one.

The files CI's full path skips here (``IGNORED``) are the same two that the "Test" step has always passed to
``--ignore``: the DQ11 science instrument runs in its own registered torch in an earlier step.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = "tests"
DURATIONS = "scripts/ci_test_durations.json"
IGNORED = ("tests/test_dq11_science.py", "tests/test_dq11_a2000_initial_quality.py")
FIRST_SHARD_SECONDS = 130.0   # what lint-and-test, which runs shard 1, takes beyond a test-shard job's steps (2026-12-24)
DEFAULT_SECONDS = 10.0   # a file's cost when no file has a recorded duration at all


def test_files(root: Path = ROOT) -> list[str]:
    """Every file pytest collects under tests/ (``test_*.py``, at any depth), less IGNORED, as sorted posix paths."""
    found = sorted(p.relative_to(root).as_posix() for p in (root / TESTS).glob("**/test_*.py") if p.is_file())
    return [f for f in found if f not in IGNORED and "__pycache__" not in f]


def load_durations(root: Path = ROOT) -> dict[str, float]:
    path = root / DURATIONS
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): float(v) for k, v in data.get("seconds", {}).items()}


def plan(files: list[str], durations: dict[str, float], shards: int, first: float = 0.0) -> list[list[str]]:
    """``shards`` lists of files: longest-first onto the least-loaded shard, each list then sorted by name. Shard 1
    counts as already loaded with ``first`` seconds."""
    if shards < 1:
        raise ValueError("--shards must be at least 1")
    known = [durations[f] for f in files if f in durations]
    fallback = statistics.median(known) if known else DEFAULT_SECONDS
    cost = {f: durations.get(f, fallback) for f in files}
    loads = [first] + [0.0] * (shards - 1)
    out: list[list[str]] = [[] for _ in range(shards)]
    for f in sorted(files, key=lambda f: (-cost[f], f)):
        i = min(range(shards), key=lambda k: (loads[k], k))
        out[i].append(f)
        loads[i] += cost[f]
    return [sorted(s) for s in out]


def durations_from_junit(xml_path: Path) -> dict[str, float]:
    """Per-file seconds from a pytest ``--junitxml`` report: the sum of its test cases' times, by file."""
    seconds: dict[str, float] = {}
    for case in ET.parse(xml_path).getroot().iter("testcase"):
        cls = case.get("classname", "")
        if not cls.startswith(f"{TESTS}."):
            continue
        parts = cls.split(".")
        # classname is "tests.test_x" or "tests.test_x.TestClass": the module is the first part that starts with test_
        mod = next((i for i, p in enumerate(parts) if p.startswith("test_")), None)
        if mod is None:
            continue
        f = "/".join(parts[: mod + 1]) + ".py"
        seconds[f] = seconds.get(f, 0.0) + float(case.get("time", 0) or 0)
    return seconds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--index", type=int, help="1-based shard to print")
    ap.add_argument("--out", type=Path, help="write the shard's files here instead of stdout")
    ap.add_argument("--check", action="store_true", help="every test file lands in exactly one shard; print the plan")
    ap.add_argument("--write-durations", type=Path, nargs="+", metavar="JUNIT_XML",
                    help=f"rewrite {DURATIONS} from the --junitxml reports of one or more full runs (one per shard)")
    a = ap.parse_args(argv)

    files = test_files()
    if a.write_durations:
        seen: dict[str, list[float]] = {}
        for report in a.write_durations:
            for f, s in durations_from_junit(report).items():
                seen.setdefault(f, []).append(s)
        secs = {f: statistics.median(times) for f, times in seen.items()}
        keep = {f: round(secs[f], 1) for f in files if f in secs}
        missing = [f for f in files if f not in secs]
        (ROOT / DURATIONS).write_text(json.dumps(
            {"note": "per-file seconds of the full CI suite, only to balance scripts/ci_shard.py's shards; "
                     "refresh with --write-durations from full runs' --junitxml",
             "seconds": dict(sorted(keep.items()))}, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {DURATIONS}: {len(keep)} file(s), {sum(keep.values()):.0f} s; "
              f"{len(missing)} file(s) with no time in the report")
        return 0

    shards = plan(files, load_durations(), a.shards, FIRST_SHARD_SECONDS)
    if a.check:
        placed = [f for s in shards for f in s]
        ok = sorted(placed) == files and len(placed) == len(set(placed))
        durations = load_durations()
        for i, s in enumerate(shards, 1):
            est = sum(durations.get(f, 0.0) for f in s)
            print(f"shard {i}/{a.shards}: {len(s)} file(s), ~{est:.0f} s recorded")
        if not ok:
            print(f"FAIL: {len(files)} test file(s), {len(placed)} placed ({len(set(placed))} distinct)")
            return 1
        print(f"OK: {len(files)} test file(s), each in exactly one of {a.shards} shard(s)")
        return 0

    if a.index is None or not 1 <= a.index <= a.shards:
        ap.error(f"--index must be 1..{a.shards}")
    chosen = shards[a.index - 1]
    text = "".join(f + "\n" for f in chosen)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    print(f"shard {a.index}/{a.shards}: {len(chosen)} test file(s)", file=sys.stderr)
    return 0 if chosen else 1


if __name__ == "__main__":
    sys.exit(main())
