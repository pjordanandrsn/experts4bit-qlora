"""scripts/check_premerge_receipts.py: a run launched from a pushed registration is cited only once the registration
merged unchanged and the package the box installed was on main. Each case builds a small git repository."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_premerge_receipts.py"
sys.path.insert(0, str(ROOT / "scripts"))

import check_premerge_receipts as cpr  # noqa: E402

PREREG = "bench/lane/LANE-PREREG.md"
RECEIPT = "bench/lane/receipts/lane-run-1/registration.json"
ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
       "GIT_COMMITTER_EMAIL": "t@t", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], env=ENV, capture_output=True, text=True, check=True).stdout.strip()


def _write(repo: Path, rel: str, text: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def lane(tmp_path):
    """A repository whose main holds a package, and a registration branch one commit ahead that a box installed.

    Returns ``(repo, record)``: ``record`` is the registration.json the launcher would have written for that box, with
    ``state`` pushed. main is checked out, without the registration: each test merges what it needs.
    """
    if shutil.which("git") is None:
        pytest.skip("needs git")
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _write(repo, "experts4bit_qlora/__init__.py", "VERSION = 1\n")
    _commit(repo, "the package")
    _git(repo, "checkout", "-q", "-b", "registration/lane")
    _write(repo, PREREG, "# LANE registration\n\nThe gate is 1.0.\n")
    commit = _commit(repo, "LANE: registration")
    record = {"schema": "registration-state/1", "repo": "experts4bit-qlora", "path": PREREG, "commit": commit,
              "blob_sha256": hashlib.sha256((repo / PREREG).read_bytes()).hexdigest(), "state": "pushed",
              "ref": "refs/heads/registration/lane",
              "package_tree": _git(repo, "rev-parse", f"{commit}:experts4bit_qlora"),
              "checked_at": "2026-01-02T03:04:05Z"}
    _git(repo, "checkout", "-q", "main")
    return repo, record


def _merge_registration(repo: Path) -> None:
    """What a squash merge of the lane's pull request leaves on main: the registration file, as registered."""
    _git(repo, "checkout", "-q", "registration/lane", "--", PREREG)
    _commit(repo, "LANE: registration (squashed)")


def _run(repo: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), "--root", str(repo)], env=ENV, capture_output=True, text=True)


def test_no_registration_files_passes(lane):
    repo, _record = lane
    out = _run(repo)
    assert out.returncode == 0 and "0 registration.json file(s)" in out.stdout, out.stdout + out.stderr


def test_pushed_and_merged_unchanged_passes(lane):
    repo, record = lane
    _merge_registration(repo)
    _write(repo, RECEIPT, json.dumps(record))
    out = _run(repo)                                   # the receipt is new and untracked: checked before it is committed
    assert out.returncode == 0, out.stdout + out.stderr
    assert f"ok: {RECEIPT}: pushed, merged unchanged" in out.stdout
    _commit(repo, "LANE: receipts")
    assert _run(repo).returncode == 0


def test_a_registration_edited_after_the_run_fails(lane):
    repo, record = lane
    _merge_registration(repo)
    _write(repo, PREREG, "# LANE registration\n\nThe gate is 2.0.\n")
    _write(repo, RECEIPT, json.dumps(record))
    _commit(repo, "LANE: receipts, and a quiet edit to the gate")
    out = _run(repo)
    assert out.returncode == 1
    assert f"FAIL: {RECEIPT}: pushed, registration: {PREREG} is sha256" in out.stderr
    assert "package:" not in out.stderr                # only the half that did not hold is named


def test_a_registration_that_never_merged_fails(lane):
    repo, record = lane
    _write(repo, RECEIPT, json.dumps(record))
    _commit(repo, "LANE: receipts without the registration")
    out = _run(repo)
    assert out.returncode == 1 and f"registration: {PREREG} is not in this tree" in out.stderr


def test_a_package_tree_never_on_the_branch_fails(lane):
    repo, record = lane
    _merge_registration(repo)
    _git(repo, "checkout", "-q", "registration/lane")
    _write(repo, "experts4bit_qlora/__init__.py", "VERSION = 2  # the box installed this; review changed it\n")
    box = _commit(repo, "LANE: the change the box ran")
    record = {**record, "commit": box, "package_tree": _git(repo, "rev-parse", f"{box}:experts4bit_qlora")}
    _git(repo, "checkout", "-q", "main")
    _write(repo, RECEIPT, json.dumps(record))
    _commit(repo, "LANE: receipts for a package main never held")
    out = _run(repo)
    assert out.returncode == 1
    assert f"FAIL: {RECEIPT}: pushed, package: no commit among the last 2000" in out.stderr
    assert "registration:" not in out.stderr


def test_the_package_may_have_moved_on_since_the_run(lane):
    """The tree the box installed has to be somewhere in the branch's history, not at its tip."""
    repo, record = lane
    _merge_registration(repo)
    _write(repo, "experts4bit_qlora/__init__.py", "VERSION = 3\n")
    _write(repo, RECEIPT, json.dumps(record))
    _commit(repo, "a later package change, and the receipts")
    assert _run(repo).returncode == 0


def test_a_side_branch_of_a_merge_does_not_count_as_main(lane):
    """Only first-parent history counts: a package tree that reached main inside a merged side branch, and was not
    the result of the merge, was never the package on main."""
    repo, record = lane
    _merge_registration(repo)
    _git(repo, "checkout", "-q", "-b", "side")
    _write(repo, "experts4bit_qlora/__init__.py", "VERSION = 2\n")
    box = _commit(repo, "side: the package the box ran")
    _write(repo, "experts4bit_qlora/__init__.py", "VERSION = 4\n")
    _commit(repo, "side: review changed it")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge side", "side")
    _write(repo, RECEIPT, json.dumps({**record, "commit": box,
                                       "package_tree": _git(repo, "rev-parse", f"{box}:experts4bit_qlora")}))
    _commit(repo, "LANE: receipts")
    out = _run(repo)
    assert out.returncode == 1 and "package: no commit among the last 2000" in out.stderr


def test_state_merged_passes(lane):
    repo, record = lane
    _write(repo, RECEIPT, json.dumps({**record, "state": "merged", "ref": "refs/heads/main"}))
    _commit(repo, "LANE: receipts of a run launched from main")
    out = _run(repo)
    assert out.returncode == 0 and f"ok: {RECEIPT}: merged" in out.stdout, out.stdout + out.stderr


@pytest.mark.parametrize("text,why", [
    ("{not json", "not JSON"),
    ("[1, 2]", "not a JSON object"),
    (json.dumps({"schema": "registration-state/2"}), "schema is 'registration-state/2'"),
    (json.dumps({"state": "pushed"}), "schema is None"),
])
def test_a_file_that_is_not_a_registration_record_fails(lane, text, why):
    repo, _record = lane
    _write(repo, RECEIPT, text)
    _commit(repo, "a broken record")
    out = _run(repo)
    assert out.returncode == 1 and f"FAIL: {RECEIPT}: malformed: {why}" in out.stderr, out.stderr


@pytest.mark.parametrize("change,why", [
    ({"commit": None}, "field 'commit' is missing"),
    ({"commit": "abc123"}, "commit is not 40 lowercase hex"),
    ({"blob_sha256": "A" * 64}, "blob_sha256 is not 64 lowercase hex"),
    ({"package_tree": "tree"}, "package_tree is not a git tree id"),
    ({"state": "queued"}, "state is 'queued'"),
    ({"state": "merged"}, "state is 'merged' but ref is 'refs/heads/registration/lane'"),
    ({"ref": "refs/heads/main"}, "state is 'pushed' but ref is 'refs/heads/main'"),
    ({"path": "../outside/PREREG.md"}, "is not a repository-relative path under bench/"),
    ({"path": "docs/PREREG.md"}, "is not a repository-relative path under bench/"),
    ({"checked_at": "yesterday"}, "is not a UTC ISO time"),
    ({"checked_at": "2026-01-02T03:04:05+02:00"}, "is not a UTC ISO time"),
    ({"checked_at": 5}, "field 'checked_at' is missing"),
])
def test_a_malformed_record_fails(lane, change, why):
    repo, record = lane
    _merge_registration(repo)
    record = {k: v for k, v in {**record, **change}.items() if v is not None}
    _write(repo, RECEIPT, json.dumps(record))
    _commit(repo, "LANE: a malformed record")
    out = _run(repo)
    assert out.returncode == 1 and f"FAIL: {RECEIPT}: malformed: " in out.stderr and why in out.stderr, out.stderr


def test_a_pushed_record_for_another_repository_fails(lane):
    repo, record = lane
    _merge_registration(repo)
    _write(repo, RECEIPT, json.dumps({**record, "repo": "some-other-repository"}))
    _commit(repo, "LANE: another repository's record")
    out = _run(repo)
    assert out.returncode == 1 and "names repository 'some-other-repository'" in out.stderr


def test_every_record_is_judged_and_each_failure_names_its_receipt(lane):
    repo, record = lane
    _merge_registration(repo)
    other = "bench/lane/receipts/lane-run-2/registration.json"
    _write(repo, RECEIPT, json.dumps(record))
    _write(repo, other, json.dumps({**record, "blob_sha256": "0" * 64, "package_tree": "0" * 40}))
    _commit(repo, "LANE: two runs")
    out = _run(repo)
    assert out.returncode == 1 and f"ok: {RECEIPT}" in out.stdout
    assert f"FAIL: {other}: pushed, registration:" in out.stderr and f"FAIL: {other}: pushed, package:" in out.stderr


def test_this_repository_passes():
    notes, failures = cpr.check(ROOT)
    assert failures == [], failures


def test_the_workflow_and_the_command_list_run_it():
    assert "python scripts/check_premerge_receipts.py" in (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "python scripts/check_premerge_receipts.py" in (ROOT / "AGENTS.md").read_text(encoding="utf-8")
