#!/usr/bin/env python3
"""Merge before citation: a run launched from a pushed registration is cited only once it merged unchanged.

A lane may run from a registration commit that is pushed but not yet merged
(AGENTS.md section 10). The launcher writes ``registration.json`` into the
run's receipt directory::

    {"schema": "registration-state/1", "repo": "experts4bit-qlora",
     "path": "bench/<lane>/<LANE>-PREREG.md",
     "commit": "<40 hex: the lane commit the box installed>",
     "blob_sha256": "<sha256 of the registration file's bytes at that commit>",
     "state": "merged" | "pushed",
     "ref": "refs/heads/main" | "refs/heads/registration/<lane>",
     "package_tree": "<git tree id of experts4bit_qlora/ at that commit>",
     "checked_at": "<UTC ISO time>"}

This check finds every file named ``registration.json`` in the repository
(tracked, or new and not ignored). For each one with ``"state": "pushed"`` it
requires both of:

* **registration**: the file at ``path`` exists in the checked-out tree and its
  sha256 equals ``blob_sha256``. The registration merged, unchanged; an
  amendment is a sibling file, so the original never changes.
* **package**: one of the last 2,000 commits on this branch's first-parent
  history has an ``experts4bit_qlora/`` tree id equal to ``package_tree``. The
  package the box installed is one that was on ``main``. On a pull request the
  first of those commits is the merge commit, the tree ``main`` would get.

It fails otherwise, naming the receipt and which of the two did not hold.
``"state": "merged"`` passes. A ``registration.json`` that is not JSON, is not
this schema, lacks a field or holds a value of the wrong shape fails. No such
files at all passes.

Usage::

    python scripts/check_premerge_receipts.py            # the repository in the current directory
    python scripts/check_premerge_receipts.py --root /path/to/checkout
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath

SCHEMA = "registration-state/1"
NAME = "registration.json"
REPO = "experts4bit-qlora"
PACKAGE_DIR = "experts4bit_qlora"
HISTORY = 2000
FIELDS = ("schema", "repo", "path", "commit", "blob_sha256", "state", "ref", "package_tree", "checked_at")
MAIN_REF = "refs/heads/main"
PUSHED_REF = re.compile(r"refs/heads/registration/[A-Za-z0-9][A-Za-z0-9._-]*")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_TREE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def git(root: Path, *args: str, stdin: bytes | None = None) -> bytes:
    return subprocess.run(["git", "-C", str(root), *args], input=stdin, capture_output=True, check=True).stdout


def find_receipts(root: Path) -> list[str]:
    """Every ``registration.json`` git knows about or would add, as repository-relative paths."""
    out = git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    paths = {p.decode("utf-8", "surrogateescape") for p in out.split(b"\0") if p}
    return sorted(p for p in paths if PurePosixPath(p).name == NAME and (root / p).is_file())


def _utc_time(value: str) -> bool:
    try:
        when = datetime.fromisoformat(value.replace("Z", "+00:00") if value.endswith("Z") else value)
    except ValueError:
        return False
    return "T" in value and when.tzinfo is not None and when.utcoffset() == timedelta(0)


def malformed(record: object) -> str | None:
    """``None`` for a well-formed registration-state/1 record, else what is wrong with it."""
    if not isinstance(record, dict):
        return "not a JSON object"
    if record.get("schema") != SCHEMA:
        return f"schema is {record.get('schema')!r}, not {SCHEMA!r}"
    for field in FIELDS:
        if not isinstance(record.get(field), str) or not record[field]:
            return f"field {field!r} is missing or is not a non-empty string"
    path = PurePosixPath(record["path"])
    if (record["path"].startswith("/") or "\\" in record["path"] or ".." in path.parts or "." in path.parts
            or path.as_posix() != record["path"] or len(path.parts) < 2 or path.parts[0] != "bench"):
        return f"path {record['path']!r} is not a repository-relative path under bench/"
    if not _HEX40.fullmatch(record["commit"]):
        return "commit is not 40 lowercase hex characters"
    if not _HEX64.fullmatch(record["blob_sha256"]):
        return "blob_sha256 is not 64 lowercase hex characters"
    if not _TREE.fullmatch(record["package_tree"]):
        return "package_tree is not a git tree id"
    if record["state"] not in ("merged", "pushed"):
        return f"state is {record['state']!r}, not 'merged' or 'pushed'"
    if record["state"] == "merged" and record["ref"] != MAIN_REF:
        return f"state is 'merged' but ref is {record['ref']!r}, not {MAIN_REF!r}"
    if record["state"] == "pushed" and not PUSHED_REF.fullmatch(record["ref"]):
        return f"state is 'pushed' but ref is {record['ref']!r}, not refs/heads/registration/<lane>"
    if not _utc_time(record["checked_at"]):
        return f"checked_at {record['checked_at']!r} is not a UTC ISO time"
    return None


def package_trees(root: Path) -> set[str]:
    """The ``experts4bit_qlora/`` tree id at each of the last ``HISTORY`` first-parent commits of HEAD."""
    commits = git(root, "rev-list", "--first-parent", "-n", str(HISTORY), "HEAD").split()
    if not commits:
        return set()
    asked = b"".join(c + b":" + PACKAGE_DIR.encode() + b"\n" for c in commits)
    trees = set()
    for line in git(root, "cat-file", "--batch-check", stdin=asked).decode().splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1] == "tree":      # "<id> tree <size>"; a commit without the package says "missing"
            trees.add(fields[0])
    return trees


def check(root: Path) -> tuple[list[str], list[str]]:
    """``(notes, failures)`` for every ``registration.json`` under ``root``."""
    notes: list[str] = []
    failures: list[str] = []
    trees: set[str] | None = None
    for rel in find_receipts(root):
        try:
            record = json.loads((root / rel).read_bytes().decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            failures.append(f"{rel}: malformed: not JSON ({type(error).__name__})")
            continue
        why = malformed(record)
        if why:
            failures.append(f"{rel}: malformed: {why}")
            continue
        if record["state"] == "merged":
            notes.append(f"{rel}: merged ({record['path']})")
            continue
        if record["repo"] != REPO:
            failures.append(f"{rel}: pushed, and it names repository {record['repo']!r}: only a registration of "
                            f"{REPO} can be checked here")
            continue
        broken = []
        target = root / record["path"]
        if target.is_symlink() or not target.is_file():
            broken.append(f"registration: {record['path']} is not in this tree (the registration has not merged)")
        else:
            got = hashlib.sha256(target.read_bytes()).hexdigest()
            if got != record["blob_sha256"]:
                broken.append(f"registration: {record['path']} is sha256 {got[:12]}..., the run registered "
                              f"{record['blob_sha256'][:12]}... (it changed after the run; an amendment is a sibling file)")
        if trees is None:
            trees = package_trees(root)
        if record["package_tree"] not in trees:
            shallow = git(root, "rev-parse", "--is-shallow-repository").strip() == b"true"
            broken.append(f"package: no commit among the last {HISTORY} on this branch has {PACKAGE_DIR}/ at tree "
                          f"{record['package_tree'][:12]}... (the package the box installed was never on main; the run is void)"
                          + (" -- this checkout is shallow: fetch the full history and run again" if shallow else ""))
        if broken:
            failures.extend(f"{rel}: pushed, {b}" for b in broken)
        else:
            notes.append(f"{rel}: pushed, merged unchanged ({record['path']}), package tree on this branch")
    return notes, failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    try:
        notes, failures = check(args.root)
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"ERROR: cannot check registration receipts: {error}", file=sys.stderr)
        return 2
    for note in notes:
        print(f"ok: {note}")
    for failure in failures:
        print(f"FAIL: {failure}", file=sys.stderr)
    if failures:
        return 1
    print(f"OK: {len(notes)} {NAME} file(s) checked; a pushed registration is cited only after it merged unchanged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
