"""bench/fullpass/fullpass_files.py: which files count, what is resident, and what it does when that is too little."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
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


@pytest.fixture()
def package(tmp_path, monkeypatch):
    """A folder of Python files, one of them of another Python, compiled by the program the box uses."""
    monkeypatch.setattr(sys, "pycache_prefix", None)
    top = tmp_path / "site-packages"
    (top / "pkg").mkdir(parents=True)
    (top / "a.py").write_text("x = 1\n")
    (top / "pkg/b.py").write_text("y = 2\n")
    (top / "pkg/old.py").write_text("print 'two'\n")
    (top / "pkg/zero.py").write_bytes(b"x = 1\0\n")
    (top / "pkg/latin.py").write_bytes(b"x = '\xe9'\n")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPYCACHEPREFIX"}
    assert subprocess.run([sys.executable, "-m", "compileall", "-q", str(top)], capture_output=True, env=env).returncode == 1
    return top


def test_every_file_is_compiled_but_for_those_this_python_cannot_read(package):
    assert F.compiled([package]) == {"files": 5, "not_this_python": 3, "missing": 0, "first_missing": [], "holds": True}


def test_a_file_that_could_have_been_compiled_and_was_not_is_named(package, capsys):
    """compileall ends 1 here too: its exit code can't tell a full disk from a file of another Python."""
    os.unlink(importlib.util.cache_from_source(str(package / "pkg/b.py")))
    assert F.main(["compiled", str(package)]) == 18
    got = json.loads(capsys.readouterr().out)
    assert got["missing"] == 1 and got["first_missing"] == [str(package / "pkg/b.py")] and not got["holds"]


def test_compiled_files_are_looked_for_where_this_python_keeps_them(package, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "pycache_prefix", str(tmp_path / "elsewhere"))
    assert F.compiled([package])["missing"] == 2


def test_a_folder_without_python_files_is_an_error(package, tmp_path):
    (tmp_path / "none").mkdir()
    for folder in ("nowhere", "none"):                                                           # compileall ends 0 for both
        with pytest.raises(FileNotFoundError):
            F.compiled([package, tmp_path / folder])


def test_the_exit_code_says_whether_it_holds(tree, monkeypatch, capsys):
    assert F.main(["warm", str(tree / "snap")]) == 0 and json.loads(capsys.readouterr().out)["holds"]
    monkeypatch.setattr(F, "share", lambda found: 0.2)
    assert F.main(["check", str(tree / "snap")]) == 18
    for wrong in (["memory", "x"], ["check"], ["compiled"]):
        with pytest.raises(SystemExit):
            F.main(wrong)
