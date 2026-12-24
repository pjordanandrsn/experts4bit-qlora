"""bench/fullpass/fullpass_files.py: which files count, what is resident, and what it does when that is too little."""
from __future__ import annotations

import json
import os
import sys

import pytest

from bench.fullpass import fullpass_files as F


@pytest.fixture()
def tree(tmp_path):
    blobs, snap = tmp_path / "blobs", tmp_path / "snap"
    blobs.mkdir()
    snap.mkdir()
    (blobs / "a").write_bytes(os.urandom(300_000))
    (blobs / "b").write_bytes(os.urandom(100_000))
    (blobs / "empty").write_bytes(b"")
    for n in ("a", "b", "empty"):
        (snap / n).symlink_to(blobs / n)
    (snap / "a-again").symlink_to(blobs / "a")
    return tmp_path


def test_links_are_followed_and_a_file_counts_once(tree):
    assert F.files([tree / "snap"]) == {str((tree / "blobs" / n).resolve()): s for n, s in (("a", 300_000), ("b", 100_000))}
    assert len(F.files([tree / "snap", tree / "blobs"])) == 2


def test_a_missing_or_empty_folder_is_an_error(tree):
    (tree / "none").mkdir()
    for folder in ("nowhere", "none"):
        with pytest.raises(FileNotFoundError):
            F.files([tree / folder])


def test_a_file_just_read_is_resident(tree):
    got = F.check([tree / "snap"], warm=True)
    assert got["share"] == got["share_at_first"] == 1.0 and got["holds"] and (got["files"], got["bytes"]) == (2, 400_000)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="posix_fadvise")
def test_a_file_dropped_from_the_cache_is_seen_as_gone(tree):
    p = tree / "blobs" / "a"
    with open(p, "rb") as fh:
        os.fsync(fh.fileno())
        os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    if F.resident(p):
        pytest.skip("this file system keeps its pages")    # tmpfs
    assert F.check([tree / "blobs"])["share_at_first"] < 0.5 and F.resident(p) == 300_000


def test_too_little_in_memory_is_read_once_more_and_then_refused(tree, monkeypatch):
    reads, shares = [], [0.5, 1.0]
    monkeypatch.setattr(F, "read", lambda found: reads.append(len(found)))
    monkeypatch.setattr(F, "share", lambda found: shares.pop(0))
    got = F.check([tree / "snap"])
    assert reads == [2] and got["holds"] and (got["share_at_first"], got["share"]) == (0.5, 1.0)
    shares[:] = [0.5, 0.98]
    got = F.check([tree / "snap"])
    assert reads == [2, 2] and not got["holds"]
    shares[:] = [0.99]
    assert F.check([tree / "snap"])["holds"] and len(reads) == 2                              # nothing is read when they are there


@pytest.mark.parametrize("limit,total,holds", [("max", 128, True), ("137438953472", 128, True), ("64000000000", 128, False), (None, 128, True), (None, 80, False)])
def test_the_memory_is_the_smaller_of_the_machine_and_the_limit(tmp_path, limit, total, holds):
    (tmp_path / "meminfo").write_text(f"MemFree: 1 kB\nMemTotal: {total * 1024 * 1024} kB\n")
    if limit:
        (tmp_path / "max").write_text(limit + "\n")
    got = F.memory([str(tmp_path / "nothing"), str(tmp_path / "max")], str(tmp_path / "meminfo"))
    assert got["holds"] is holds and got["bytes"] == min(total * 1024**3, int(limit) if limit and limit != "max" else 1 << 60)


def test_the_exit_code_says_whether_it_holds(tree, monkeypatch, capsys):
    assert F.main(["warm", str(tree / "snap")]) == 0 and json.loads(capsys.readouterr().out)["holds"]
    monkeypatch.setattr(F, "share", lambda found: 0.2)
    assert F.main(["check", str(tree / "snap")]) == 18
    for wrong in (["memory", "x"], ["check"]):
        with pytest.raises(SystemExit):
            F.main(wrong)
