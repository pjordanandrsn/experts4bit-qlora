#!/usr/bin/env python3
"""Which CI path a change takes: ``fast`` or ``full``.

A pull request that only adds a registration document or a bench harness cannot
change the package, so ``lint-and-test`` does not need the whole suite for it.
This script reads the files changed between the pull request's merge base and
its head (``git diff --name-status -M <base>...HEAD``) and prints one word.

``fast`` only when EVERY changed path -- both sides of a rename, and deletions --
is one of:

* under ``bench/`` (except the paths in ``FULL_BENCH``, below);
* under ``changelog.d/``;
* a ``tests/test_*.py`` file, directly in ``tests/``.

Anything else is ``full``: the package, ``scripts/``, ``tools/``, ``.github/``,
``docs/``, ``pyproject.toml``, the root documents, ``tests/conftest.py``, test
fixtures and helpers. It fails closed: an empty diff, a diff that cannot be read,
a git error, an unknown change type or any exception prints ``full``. A push to
``main`` and a manual run are always ``full``; only a pull request can be fast,
and only one whose base branch is ``main``. A diff against another base says
nothing about ``main``: that base may already hold a package change, and a
check earned against it stays on the head commit when the pull request is
pointed at ``main`` afterwards.

Only ``lint-and-test`` has a fast path. ``wheel-smoke`` and ``discoverability``
run whole on every change (``FULL_ONLY_JOBS`` says why), and so does every step
of ``lint-and-test`` except the suite itself. Each job prints one line, on
stderr, that says which path it took and why. On the fast path the suite step
runs the files ``select_tests`` names instead of ``pytest tests/``:

1. every changed ``tests/test_*.py`` that still exists;
2. every ``tests/test_*.py`` that mentions a changed file, directly or through
   a bench script, pin file or test that mentions it;
3. ``ALWAYS``: the tests that walk the whole tree rather than name a file.

Rule 2 is a plain text search, not an import graph. A test mentions a changed
bench file when it holds the file's lane directory as a whole word (``p149``
for ``bench/p149/...``), the file's name (``p149k_reduce.py``) or an import of
its module (``import p149k_reduce``). It mentions another test by that test's
file name, by an import, or by its bare name as a whole word (``test_x``):
tests here load each other by a path built from the name. A bench script, pin
file or JSON manifest mentions a file by name or import, comment lines aside.
A data file counts there only when the lane is named too, except in a pin file
(``*.sha256``), which lists what it pins by base name alone. Whatever mentions
a changed file is treated as changed in turn, until nothing new is reached, so
a hub lane selects many tests and a new lane almost none. A test that builds a
path from pieces no search can see is missed; ``main`` always runs the full
suite, so such a miss shows there. ``tests/test_ci_scope.py`` keeps rule 3's
list honest.

A fast change that picks too many tests is ``full`` after all. The fast path runs
its tests in one process and the full path runs the suite in ``FULL_SHARDS``
jobs at once, so past one shard's time the "fast" path is the slow one. The
seconds are ``scripts/ci_test_durations.json``'s, counted as ``ci_shard.plan``
counts them, and a durations file that cannot be read is ``full``. The full path
does not lint bench files, so the list of changed Python files is written for
every change that touches only the paths above, whichever path it then takes.

Usage::

    python scripts/ci_scope.py --base origin/main --base-ref main      # prints fast or full
    python scripts/ci_scope.py --base origin/main --base-ref main --tests-out /tmp/t.txt --lint-out /tmp/l.txt
"""
from __future__ import annotations

import argparse
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path, PurePosixPath

FAST = "fast"
FULL = "full"

#: The only base branch a fast pull request may have (the workflow's push trigger names the same branch).
DEFAULT_BRANCH = "main"

#: How many jobs share the full suite (ci.yml's ``--shards``; tests/test_ci_scope.py holds the two equal).
FULL_SHARDS = 16

#: Paths under ``bench/`` that are never fast. A prefix ends with ``/``.
#: * ``bench/common/``: shared lane tooling. Many lanes stage these files and pin
#:   their sha256, so one edit moves many lanes' tests.
#: * ``bench/support/``: the census cross-check CI runs (AGENTS.md section 6), its
#:   baseline, and the support rows the capability documents are checked against.
#: * ``bench/routing/``: ``MANIFEST.in`` ships its Python files in the sdist, so
#:   they are part of the released artifact.
FULL_BENCH: tuple[str, ...] = ("bench/common/", "bench/support/", "bench/routing/")

#: Tests that scan the tree instead of naming the files they read, so a text
#: search cannot tie them to a changed file. They run on every fast path.
ALWAYS: tuple[str, ...] = (
    "tests/test_changelog_fragments.py",       # the real changelog.d/ passes --check
    "tests/test_check_claims_register.py",     # every evidence path the register names exists
    "tests/test_ci_scope.py",                  # this file's own rules
    "tests/test_ci_shard.py",                  # every test file lands in exactly one full-path shard
    "tests/test_ci_workflow_shape.py",         # no required job can skip
    "tests/test_drive_ssh_known_hosts.py",     # every bench/**/*_drive.sh
    "tests/test_drive_tail_codes.py",          # every bench/**/*_drive.sh and *.sh
    "tests/test_fetch_no_links.py",            # every *.sh in the tree
    "tests/test_g3_gpu_check.py",              # every bench/**/*.sh
    "tests/test_hybrid_reference.py",          # every tests/*.py
    "tests/test_lane_guard_fit.py",            # every bench/*/*_run.sh
    "tests/test_lane_liveness.py",             # every bench/*/*_drive.sh
    "tests/test_p147.py",                      # the other lanes' staged*.sha256, for the pieces p147 reuses
    "tests/test_public_rederivation.py",       # every Re-derive line under bench/
    "tests/test_receipt_sums.py",              # every SHA256SUMS and STORE-ONLY.sha256
    "tests/test_receipts_redaction.py",        # every tracked file
    "tests/test_sc5_box_m_static.py",          # every bench/**/*.py module name
)

#: Tests the workflow runs in a step of their own on both paths (the DQ11
#: instrument, in its registered torch). ``pytest tests/`` ignores them and the
#: fast selection leaves them out for the same reason.
RUN_ELSEWHERE: tuple[str, ...] = (
    "tests/test_dq11_science.py",
    "tests/test_dq11_a2000_initial_quality.py",
)

#: Jobs with no fast path, and why a bench-only change can still move them.
FULL_ONLY_JOBS: dict[str, str] = {
    "wheel-smoke": "the sdist it builds ships bench/routing, and its README link check reads the tree",
    "discoverability": "the claims register and the document links name files under bench/, "
                       "and it builds the sdist",
}

#: Bench files whose text can name another file in a way a test enforces:
#: scripts that import, source, run or stage it, and pin files and JSON
#: manifests that list it.
_CORPUS_SUFFIXES = (".py", ".sh", ".sha256", ".json")
_PIN_SUFFIX = ".sha256"
#: Not a pin file: a receipt's STORE-ONLY.sha256 lists files that are NOT in the tree, and its "same bytes" lines name
#: a file at a past commit. Nothing it names depends on a file as it is now. The tests that read it always run.
_NOT_A_PIN = "STORE-ONLY.sha256"
_COMMENT_LINE = re.compile(rb"^[ \t]*#.*$", re.M)
_CODE_SUFFIXES = (".py", ".sh")
_WORD = re.compile(rb"[A-Za-z0-9_-]+")
_NAME = re.compile(rb"(?<![A-Za-z0-9_.-])[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)+")   # anchored at a word start: linear
_IMPORT = re.compile(rb"(?<![\w.])(?:import|from)[ \t]+([A-Za-z0-9_., \t]+)")
_STATUS = re.compile(r"^(A|M|D|R\d{0,3}|C\d{0,3})$")


class ScopeError(Exception):
    """The diff could not be read or understood; the caller prints ``full``."""


def parse_name_status(raw: bytes) -> list[tuple[str, tuple[str, ...]]]:
    """``git diff --name-status -M -z`` output as ``(status, paths)`` entries.

    A rename or copy carries two paths (old, new); everything else one. Raises
    ``ScopeError`` on anything it does not recognise.
    """
    fields = raw.split(b"\0")
    if fields and fields[-1] == b"":
        fields.pop()
    out: list[tuple[str, tuple[str, ...]]] = []
    i = 0
    while i < len(fields):
        try:
            status = fields[i].decode("ascii")
        except UnicodeDecodeError as error:
            raise ScopeError("unreadable change type") from error
        if not _STATUS.match(status):
            raise ScopeError(f"unknown change type {status!r}")
        n = 2 if status[0] in "RC" else 1
        chunk = fields[i + 1:i + 1 + n]
        if len(chunk) != n or any(not p for p in chunk):
            raise ScopeError(f"truncated entry after {status!r}")
        try:
            paths = tuple(p.decode("utf-8") for p in chunk)
        except UnicodeDecodeError as error:
            raise ScopeError("a path is not UTF-8") from error
        out.append((status, paths))
        i += 1 + n
    return out


def _is_test_file(path: str) -> bool:
    parts = PurePosixPath(path).parts
    return len(parts) == 2 and parts[0] == "tests" and parts[1].startswith("test_") and parts[1].endswith(".py")


def why_not_fast(path: str) -> str | None:
    """``None`` when ``path`` may ride the fast path, else the reason it may not."""
    if not path or path != path.strip() or any(ord(c) < 32 or ord(c) == 127 for c in path) or "\\" in path:
        return f"a path the classifier will not judge: {path!r}"
    parts = PurePosixPath(path).parts
    if path.startswith("/") or ".." in parts or "." in parts or "/".join(parts) != path:
        return f"a path the classifier will not judge: {path!r}"
    if len(parts) >= 2 and parts[0] == "bench":
        for prefix in FULL_BENCH:
            if path.startswith(prefix):
                return f"{path} is under {prefix}, which the full suite depends on"
        return None
    if len(parts) >= 2 and parts[0] == "changelog.d":
        return None
    if _is_test_file(path):
        return None
    return f"{path} is outside bench/, changelog.d/ and tests/test_*.py"


def classify(entries: list[tuple[str, tuple[str, ...]]]) -> tuple[str, str]:
    """``(scope, reason)`` for a parsed diff. The reason names the first offending path."""
    if not entries:
        return FULL, "the diff is empty"
    count = 0
    for status, paths in entries:
        if not _STATUS.match(status):
            return FULL, f"unknown change type {status!r}"
        for path in paths:
            count += 1
            why = why_not_fast(path)
            if why:
                return FULL, why
    return FAST, f"all {count} changed path(s) are under bench/ or changelog.d/, or are tests/test_*.py files"


class _Facts:
    """What one file's text names: whole words, file names, and imported modules."""

    __slots__ = ("words", "names", "imports")

    def __init__(self, data: bytes, code: bool = True) -> None:
        self.words = frozenset(_WORD.findall(data))
        names = set(_NAME.findall(data))
        names.update(b".".join(n.split(b".")[-2:]) for n in list(names) if n.count(b".") > 1)   # pkg.mod.py -> mod.py
        self.names = frozenset(names)
        imports: set[bytes] = set()
        for found in _IMPORT.findall(data) if code else ():
            for module in re.split(rb"[, \t]+", found):
                imports.add(module)
                imports.update(module.split(b"."))
        self.imports = frozenset(imports)


class _Needles:
    """The ways a changed file can be mentioned (see the module docstring).

    ``names`` and ``imports`` are matched everywhere. ``lanes``, ``test_words`` and ``test_names`` are matched in tests
    only: a test reaches a lane's files through the lane directory, whatever their names, and loads another test by
    its file name or by a path built from its bare name. ``in_lane`` holds (lane, file name) for a data file: a bench
    script mentions it only when it also names the lane or lives in it. ``pinned`` holds a changed data file's name
    alone, for pin files.
    """

    def __init__(self) -> None:
        self.lanes: set[bytes] = set()
        self.names: set[bytes] = set()
        self.imports: set[bytes] = set()
        self.test_words: set[bytes] = set()
        self.test_names: set[bytes] = set()
        self.in_lane: set[tuple[bytes, bytes]] = set()
        self.pinned: set[bytes] = set()

    def size(self) -> int:
        return (len(self.lanes) + len(self.names) + len(self.imports) + len(self.test_words) + len(self.test_names)
                + len(self.in_lane) + len(self.pinned))

    def add(self, path: str, changed: bool) -> None:
        parts = PurePosixPath(path).parts
        name = parts[-1]
        stem = name.split(".")[0]
        python = name.endswith(".py")
        if parts[0] == "tests":
            # Whatever loads a reached test may now behave differently, and tests load each other by file name
            # (spec_from_file_location) and by a path built from the bare name, as well as by import. Only a CHANGED
            # test's file name is searched for in bench files too: lanes stage tests and pin their bytes, and a test
            # that was only reached has the bytes it had. (Searching bench for reached tests as well was measured:
            # most lanes stage some test, so it selects about 500 of 737 files for one change in four.)
            (self.names if changed else self.test_names).add(name.encode())
            self.imports.add(stem.encode())
            self.test_words.add(stem.encode())
            return
        if len(parts) == 2:                            # a file directly in bench/
            self.names.add(name.encode())
            if python:
                self.imports.add(stem.encode())
            return
        lane = parts[1]
        self.lanes.add(lane.encode())
        if name == "__init__.py":                      # imported under its directory's name
            self.imports.add(parts[-2].encode())
        elif name.endswith(_CODE_SUFFIXES):
            self.names.add(name.encode())
            if python:
                self.imports.add(stem.encode())
        elif changed:                                  # a data or pin file: its bytes matter only when they changed
            self.in_lane.add((lane.encode(), name.encode()))
            self.pinned.add(name.encode())

    def mentioned_by(self, rel: str, facts: _Facts) -> bool:
        if not facts.names.isdisjoint(self.names) or not facts.imports.isdisjoint(self.imports):
            return True
        if _is_test_file(rel):
            return (not facts.words.isdisjoint(self.lanes) or not facts.words.isdisjoint(self.test_words)
                    or not facts.names.isdisjoint(self.test_names))
        if rel.endswith(_PIN_SUFFIX) and not facts.names.isdisjoint(self.pinned):
            return True                                # a pin file lists a file of another lane without naming the lane
        own = PurePosixPath(rel).parts[1].encode()
        return any(name in facts.names and (lane == own or lane in facts.words) for lane, name in self.in_lane)


def _corpus(root: Path) -> dict[str, _Facts]:
    """Every file a mention can live in: the tests, and bench scripts, pin files and manifests."""
    files: list[str] = sorted(f"tests/{p.name}" for p in (root / "tests").glob("test_*.py") if p.is_file())
    for base, dirs, names in os.walk(root / "bench"):
        dirs.sort()
        rel = Path(base).relative_to(root).as_posix()
        files.extend(f"{rel}/{n}" for n in sorted(names) if n.endswith(_CORPUS_SUFFIXES) and n != _NOT_A_PIN)
    out = {}
    for rel in files:
        p = root / rel
        if p.is_symlink() or not p.is_file():
            continue
        data = p.read_bytes()
        code = rel.endswith(_CODE_SUFFIXES)
        if not _is_test_file(rel) and not rel.endswith(".json"):
            data = _COMMENT_LINE.sub(b"", data)       # a name in a comment is not a dependency
        out[rel] = _Facts(data, code)
    return out


def select_tests(root: Path, entries: list[tuple[str, tuple[str, ...]]],
                 corpus: dict[str, _Facts] | None = None) -> list[str]:
    """The test files the fast path runs for this change, sorted."""
    missing = [p for p in ALWAYS if not (root / p).is_file()]
    if missing:
        raise ScopeError(f"an always-run test is missing: {missing[0]}")
    changed = sorted({p for _status, paths in entries for p in paths})
    if corpus is None:
        corpus = _corpus(root)
    needles = _Needles()
    for path in changed:
        needles.add(path, changed=True)
    reached = set(changed)
    grew = True
    while grew:                                    # a plain text search, repeated until nothing new is reached
        grew = False
        for rel, facts in corpus.items():
            if rel in reached or not needles.mentioned_by(rel, facts):
                continue
            reached.add(rel)
            before = needles.size()
            needles.add(rel, changed=False)
            grew = grew or needles.size() != before
    chosen = {p for p in reached if _is_test_file(p)} | set(ALWAYS)
    chosen -= set(RUN_ELSEWHERE)
    return sorted(p for p in chosen if (root / p).is_file())


def suite_seconds(root: Path, tests: list[str]) -> tuple[float, float]:
    """``(the seconds these test files take, the seconds of one shard of the full suite)``, both from the recorded
    durations. As in ``ci_shard.plan``, a file with no record costs the median of the recorded ones."""
    import ci_shard   # beside this file; imported here so that a failure is caught by decide() and says full

    durations = ci_shard.load_durations(root)
    files = ci_shard.test_files(root)
    known = [durations[f] for f in files if f in durations]
    if not known:
        raise ScopeError("no recorded test durations")
    if any(not math.isfinite(s) or s < 0 for s in durations.values()):
        raise ScopeError("a recorded test duration is not a number of seconds")
    usual = statistics.median(known)
    cost = {f: durations.get(f, usual) for f in files}
    return sum(cost[f] for f in tests), sum(cost.values()) / FULL_SHARDS


def changed_python(root: Path, entries: list[tuple[str, tuple[str, ...]]]) -> list[str]:
    """The changed ``.py`` files that still exist, for ruff."""
    changed = {p for _status, paths in entries for p in paths if p.endswith(".py")}
    return sorted(p for p in changed if (root / p).is_file() and not (root / p).is_symlink())


def read_diff(root: Path, base: str) -> list[tuple[str, tuple[str, ...]]]:
    if not base or not re.fullmatch(r"[A-Za-z0-9._/^~-]+", base) or base.startswith("-") or set(base) == {"0"}:
        raise ScopeError(f"no usable base ({base!r})")
    try:
        raw = subprocess.run(["git", "-C", str(root), "diff", "--name-status", "-M", "-z", f"{base}...HEAD", "--"],
                             capture_output=True, check=True, timeout=300).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise ScopeError(f"git diff failed: {type(error).__name__}") from error
    return parse_name_status(raw)


def decide(root: Path, base: str, event: str, base_ref: str, tests_out: Path | None = None,
           lint_out: Path | None = None) -> tuple[str, str]:
    """``(scope, reason)``. ``tests_out`` is written only when the answer is ``fast``; ``lint_out`` also when only the
    size of the selection made it ``full``, because the full path does not lint bench files."""
    try:
        if event != "pull_request":
            return FULL, f"a {event or 'run with no event name'} always runs the full suite; only a pull request can be fast"
        if base_ref != DEFAULT_BRANCH:
            named = f"is {base_ref!r}" if base_ref else "was not given"
            return FULL, f"the base branch {named}: only a pull request into {DEFAULT_BRANCH} can be fast"
        entries = read_diff(root, base)
        scope, reason = classify(entries)
        if scope != FAST:
            return FULL, reason
        tests = select_tests(root, entries)
        lint = changed_python(root, entries)
        if not tests:
            return FULL, "no test was selected"
        if any("\n" in p or "\r" in p for p in tests + lint):
            return FULL, "a selected path holds a line break"
        if lint_out is not None:
            lint_out.write_text("".join(p + "\n" for p in lint), encoding="utf-8")
        picked, shard = suite_seconds(root, tests)
        size = f"{len(tests)} test file(s) selected, {picked:.1f} s in one process against {shard:.1f} s for a full-suite shard"
        if picked > shard:
            return FULL, f"{reason}, but the full path is quicker: {size}"
        if tests_out is not None:
            tests_out.write_text("".join(p + "\n" for p in tests), encoding="utf-8")
        return FAST, f"{reason}; {size}"
    except Exception as error:   # noqa: BLE001 -- fail closed: whatever went wrong, the full suite runs
        detail = (str(error).splitlines() or [""])[0][:200]
        return FULL, f"could not classify the change ({type(error).__name__}: {detail})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", default="", help="the pull request's base commit (or origin/main)")
    parser.add_argument("--base-ref", default="", help="the pull request's base branch; anything but main is full")
    parser.add_argument("--event", default="pull_request", help="the workflow event name; anything but pull_request is full")
    parser.add_argument("--job", default="lint-and-test", help="the CI job asking; a job with no fast path is always full")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--tests-out", type=Path, help="write the selected test files here, one per line (fast only)")
    parser.add_argument("--lint-out", type=Path, help="write the changed Python files here, one per line (bench-only changes, on either path)")
    job = "ci"
    try:
        args = parser.parse_args(argv)
        job = args.job
        if job in FULL_ONLY_JOBS:
            scope, reason = FULL, f"this job has no fast path: {FULL_ONLY_JOBS[job]}"
        else:
            scope, reason = decide(args.root, args.base, args.event, args.base_ref, args.tests_out, args.lint_out)
    except BaseException as error:   # noqa: BLE001 -- a bad argument exits argparse; still say full
        scope, reason = FULL, f"could not classify the change ({type(error).__name__})"
    print(f"ci-scope: {job} takes the {scope} path: {reason}", file=sys.stderr)
    print(FAST if scope == FAST else FULL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
