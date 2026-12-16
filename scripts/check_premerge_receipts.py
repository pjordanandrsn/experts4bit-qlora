#!/usr/bin/env python3
"""Merge before citation: a run is cited only once its registration and the package it installed were on main.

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
(tracked, or new and not ignored). For each one, ``pushed`` or ``merged``, it
requires both of these on the branch's first-parent history, which on ``main``
is ``main``'s own history and on a pull request starts at the merge commit, the
tree ``main`` would get:

* **registration**: some commit has the file at ``path`` with a sha256 equal to
  ``blob_sha256``. The registration as the box read it merged. A registration
  amended in place afterwards still passes: the commit that held the box's
  bytes is still in the history.
* **package**: some commit has an ``experts4bit_qlora/`` tree id equal to
  ``package_tree``. The package tree the box installed was on ``main``. This
  does not prove that tree held the lane's change; the lane's own binding
  checks do that.

The whole history is read, with no cap on its length: a receipt is never
edited, so a check that passed once must pass for good. A shallow checkout
cannot answer and fails, saying so.

It fails otherwise, naming the receipt and which of the two did not hold. A
``merged`` record is checked the same way as a ``pushed`` one, not taken on its
word. A ``registration.json`` that is not JSON, is not this schema, lacks a
field, holds a value of the wrong shape or names another repository fails. No
such files at all passes.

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
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in record["path"]):
        # a line break would split git's batch question and name any object in the store (review of #2195)
        return f"path {record['path']!r} holds a control character"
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


class History:
    """This branch's first-parent history, read once: which package trees and which registration bytes it has held."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.shallow = git(root, "rev-parse", "--is-shallow-repository").strip() == b"true"
        self.commits = git(root, "rev-list", "--first-parent", "HEAD").split()
        self._trees: set[str] | None = None
        self._blobs: dict[str, set[str]] = {}

    def _objects(self, path: str, kind: str) -> set[str]:
        """The distinct ids of ``<commit>:<path>`` over every commit, for objects of one kind (tree or blob)."""
        if not self.commits:
            return set()
        asked = b"".join(c + b":" + path.encode("utf-8") + b"\n" for c in self.commits)
        found = set()
        for line in git(self.root, "cat-file", "--batch-check", stdin=asked).decode("utf-8", "replace").splitlines():
            fields = line.split()
            # "<id> <type> <size>"; a commit without the path answers "<what was asked> missing"
            if len(fields) == 3 and fields[1] == kind and _TREE.fullmatch(fields[0]) and fields[2].isdigit():
                found.add(fields[0])
        return found

    def package_trees(self) -> set[str]:
        if self._trees is None:
            self._trees = self._objects(PACKAGE_DIR, "tree")
        return self._trees

    def registration_sha256s(self, path: str) -> set[str]:
        """The sha256 of every version of ``path`` the history has held."""
        if path not in self._blobs:
            self._blobs[path] = {hashlib.sha256(git(self.root, "cat-file", "blob", blob)).hexdigest()
                                 for blob in self._objects(path, "blob")}
        return self._blobs[path]


def check(root: Path) -> tuple[list[str], list[str]]:
    """``(notes, failures)`` for every ``registration.json`` under ``root``."""
    notes: list[str] = []
    failures: list[str] = []
    history: History | None = None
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
        state = record["state"]
        if record["repo"] != REPO:
            failures.append(f"{rel}: {state}, and it names repository {record['repo']!r}: only a registration of "
                            f"{REPO} can be checked here")
            continue
        if history is None:
            history = History(root)
        if history.shallow:
            failures.append(f"{rel}: {state}, and this checkout is shallow: the registration and the package cannot be "
                            "looked up in a history that is not here. Fetch the full history and run again")
            continue
        broken = []
        if record["blob_sha256"] not in history.registration_sha256s(record["path"]):
            versions = len(history.registration_sha256s(record["path"]))
            broken.append(f"registration: no commit on this branch's first-parent history has {record['path']} with "
                          f"sha256 {record['blob_sha256'][:12]}... ({versions} version(s) of the file were on it): the "
                          "registration the box read never merged")
        if record["package_tree"] not in history.package_trees():
            broken.append(f"package: no commit on this branch's first-parent history has {PACKAGE_DIR}/ at tree "
                          f"{record['package_tree'][:12]}...: the package the box installed was never on main, so the "
                          "run is void")
        if broken:
            failures.extend(f"{rel}: {state}, {b}" for b in broken)
        else:
            notes.append(f"{rel}: {state}; the registration the box read ({record['path']}) and the package tree it "
                         f"installed were both on this branch's first-parent history ({len(history.commits)} commits)")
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
    print(f"OK: {len(notes)} {NAME} file(s) checked; a run is cited only once its registration and its package were on main")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
