"""scripts/ci_scope.py: which CI path a change takes, and which tests the fast path runs.

The classifier is pure: most cases hand it a parsed diff. A few build a small git repository to read a real diff, and
the last group holds the workflow and the always-run list to what the classifier assumes about them.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml  # a hard import: a skipped module would pass every workflow assertion below by never running it

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "ci_scope.py"
WF = ROOT / ".github" / "workflows"
sys.path.insert(0, str(ROOT / "scripts"))

import ci_scope as cs  # noqa: E402
import ci_shard  # noqa: E402

# The six checks branch protection requires, by the workflow file that reports each.
REQUIRED = {"ci.yml": ("lint-and-test", "wheel-smoke", "discoverability"), "maintainer-hold.yml": ("maintainer-hold",),
            "private-marker-guard.yml": ("private-marker-guard",), "conflict-marker-guard.yml": ("conflict-marker-guard",)}
ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
       "GIT_COMMITTER_EMAIL": "t@t", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def A(*paths):
    return [("A", (p,)) for p in paths]


# ---- the classifier --------------------------------------------------------------------------------------------------

def test_bench_only_is_fast():
    scope, reason = cs.classify(A("bench/p999/P999-PREREG.md", "bench/p999/p999_box.py", "bench/p999/receipts/r1/out.json",
                                  "bench/K9-PREREG.md", "changelog.d/p999.md"))
    assert scope == "fast" and "all 5 changed path(s)" in reason


def test_bench_plus_one_package_file_is_full():
    scope, reason = cs.classify(A("bench/p999/p999_box.py", "experts4bit_qlora/loader.py", "bench/p999/p999_run.sh"))
    assert scope == "full" and "experts4bit_qlora/loader.py" in reason      # the first offending path is named


def test_a_rename_out_of_bench_is_full():
    scope, reason = cs.classify([("R100", ("bench/p999/tool.py", "scripts/tool.py"))])
    assert scope == "full" and "scripts/tool.py" in reason


def test_a_rename_into_bench_is_full():
    scope, reason = cs.classify([("R087", ("tools/tool.py", "bench/p999/tool.py"))])
    assert scope == "full" and "tools/tool.py" in reason                    # both sides of a rename are judged


def test_a_rename_inside_bench_is_fast():
    assert cs.classify([("R100", ("bench/p999/a.py", "bench/p999/b.py"))])[0] == "fast"


def test_a_deletion_in_the_package_is_full():
    scope, reason = cs.classify([("M", ("bench/p999/p999_box.py",)), ("D", ("experts4bit_qlora/engines/old.py",))])
    assert scope == "full" and "experts4bit_qlora/engines/old.py" in reason


def test_a_deletion_in_bench_is_fast():
    assert cs.classify([("D", ("bench/p999/p999_box.py",))])[0] == "fast"


def test_a_changed_github_file_is_full():
    scope, reason = cs.classify(A("bench/p999/p999_box.py", ".github/workflows/ci.yml"))
    assert scope == "full" and ".github/workflows/ci.yml" in reason


def test_an_empty_diff_is_full():
    assert cs.classify([]) == ("full", "the diff is empty")


@pytest.mark.parametrize("path", ["bench/common/phases.sh", "bench/support/census_cross_check.py",
                                  "bench/support/rows/x.json", "bench/routing/distinct_experts.py"])
def test_a_bench_path_the_full_suite_depends_on_is_full(path):
    scope, reason = cs.classify(A("bench/p999/p999_box.py", path))
    assert scope == "full" and path in reason and "which the full suite depends on" in reason


def test_a_new_test_file_alone_is_fast():
    assert cs.classify(A("tests/test_x.py"))[0] == "fast"


@pytest.mark.parametrize("path", [
    "scripts/ci_scope.py", "tools/family_matrix.py", "docs/STATUS.md", "pyproject.toml", "README.md", "AGENTS.md",
    "CONTRIBUTING.md", "llms.txt", "llms-full.txt", "CHANGELOG.md", "MANIFEST.in", "LICENSE", "new-root-file",
    "tests/conftest.py", "tests/quant_guard.py", "tests/fixtures/a/b.json", "tests/sub/test_x.py", "tests/test_x.txt",
    "tests/test_x.py/inner", "bench", "changelog.d", "benchmarks/x.py", "bench2/x.py", "audits/a.md", "runs/r.json",
    "experts4bit_qlora/__init__.py", ".gitignore",
    "bench/../experts4bit_qlora/x.py", "/bench/x.py", "./bench/x.py", "bench//x.py", "bench\\x.py", "bench/a\nb.py",
    " bench/x.py", "",
])
def test_everything_else_is_full(path):
    assert cs.classify(A("bench/p999/p999_box.py", path))[0] == "full", path


@pytest.mark.parametrize("status", ["T", "U", "X", "B", "", "A100x", "a"])
def test_a_change_type_it_does_not_know_is_full(status):
    assert cs.classify([(status, ("bench/p999/p999_box.py",))])[0] == "full"


def test_parse_name_status_reads_renames_and_refuses_what_it_cannot_read():
    raw = b"A\0bench/a.py\0R100\0bench/old.py\0scripts/new.py\0D\0tests/test_gone.py\0"
    assert cs.parse_name_status(raw) == [("A", ("bench/a.py",)), ("R100", ("bench/old.py", "scripts/new.py")),
                                         ("D", ("tests/test_gone.py",))]
    assert cs.parse_name_status(b"") == []
    for bad in (b"R100\0bench/old.py\0", b"A\0", b"T\0bench/a.py\0", b"A\0bench/\xff.py\0", b"garbage"):
        with pytest.raises(cs.ScopeError):
            cs.parse_name_status(bad)


# ---- reading a real diff, and failing closed -----------------------------------------------------------------------

def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], env=ENV, capture_output=True, text=True, check=True).stdout.strip()


def _write(repo: Path, rel: str, text: str = "x\n") -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


TREE = {
    "experts4bit_qlora/__init__.py": "VERSION = 1\n",
    "bench/alpha/alpha_box.py": "print('alpha')\n",
    "bench/alpha/kit.json": "{}\n",
    "bench/alpha/ALPHA-PREREG.md": "# alpha\n",
    # delta runs alpha's box; eps pins it; zeta only names it in a comment
    "bench/delta/delta_run.sh": 'python "$W/alpha_box.py" --self-test\n',
    "bench/eps/staged.sha256": "# Names as the box sees them.\n0000  alpha_box.py\n",
    "bench/zeta/zeta_run.sh": "# the same shape as alpha_box.py\necho zeta\n",
    # theta reads alpha's kit; iota reads a kit of its own with the same name
    "bench/theta/theta_run.sh": 'cat "$BENCH/alpha/kit.json"\n',
    "bench/iota/iota_run.sh": 'cat "$HERE/kit.json"\n',
    "bench/iota/kit.json": "{}\n",
    # kappa imports delta's module, two steps from alpha
    "bench/delta/delta_lib.py": "import alpha_box\n",
    "bench/kappa/kappa_box.py": "from delta_lib import thing\n",
    "tests/test_alpha.py": 'LANE = ROOT / "bench" / "alpha"\n',
    "tests/test_beta.py": 'SOURCES = {"alpha_box.py": HERE}\n',
    "tests/test_gamma.py": "import os, alpha_box\n",
    "tests/test_delta.py": 'RUN = "bench/delta/delta_run.sh"\n',
    "tests/test_eps.py": 'PIN = ROOT / "bench" / "eps" / "staged.sha256"\n',
    "tests/test_zeta.py": 'RUN = "bench/zeta/zeta_run.sh"\n',
    "tests/test_eta.py": "from test_alpha import LANE\n",
    "tests/test_theta.py": 'RUN = "bench/theta/theta_run.sh"\n',
    "tests/test_iota.py": 'RUN = "bench/iota/iota_run.sh"\n',
    "tests/test_kappa.py": 'BOX = ROOT / "bench" / "kappa" / "kappa_box.py"\n',
    "tests/test_unrelated.py": "assert True\n",
    "tests/test_alphabet.py": 'WORD = "alphabet", "alpha_box", "alpha-2"\n',      # longer words are not the lane
    "tests/test_dq11_science.py": 'LANE = "alpha"\n',
    # tests that load each other by a path built from the name (tests/test_ra_server_handoff.py does this)
    "tests/test_ra_capacity.py": "def server_wrapper():\n    return 1\n",
    "tests/test_ra_server_handoff.py": 'def fixture(name):\n    return load(ROOT / "tests" / (name + ".py"))\n\n\n'
                                       'c = fixture("test_ra_capacity")\n',
    "tests/test_ra_second.py": 'm = load(ROOT / "tests/test_ra_server_handoff.py")\n',
    "tests/test_ra_capacity_more.py": "assert True\n",                      # a longer name is not a mention
    # lane tau stages test_ra_server_handoff.py and pins its bytes
    "bench/tau/staged.sha256": "0000  test_ra_server_handoff.py\n",
    "tests/test_tau.py": 'PIN = ROOT / "bench" / "tau" / "staged.sha256"\n',
    # lane nu pins a data file of lane mu by base name alone, as bench/dq9/instrument.sha256 pins dq7's configs
    "bench/mu/configs/model_a.json": "{}\n",
    "bench/nu/instrument.sha256": "0000  model_a.json\n0000  nu_arm.py\n",
    "tests/test_nu_stage.py": 'PIN = ROOT / "bench/nu/instrument.sha256"\n',
    # a receipt's STORE-ONLY list names files that are not in the tree: it is not a pin on anything here
    "bench/sigma/receipts/r1/STORE-ONLY.sha256": "0000  model_a.json\n0000  alpha_box.py\n0000  kit.json\n",
    "tests/test_sigma.py": 'RECEIPT = ROOT / "bench" / "sigma" / "receipts" / "r1"\n',
    # one long test, so that what these small changes select is well under a quarter of the suite; the median is 1 s
    ci_shard.DURATIONS: '{"seconds": {"tests/test_unrelated.py": 1000, "tests/test_alpha.py": 1, "tests/test_beta.py": 1}}\n',
}


@pytest.fixture
def repo(tmp_path):
    """A small repository with the layout the classifier reads, the always-run tests as stubs, and one commit."""
    if shutil.which("git") is None:
        pytest.skip("needs git")
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    for rel, text in TREE.items():
        _write(root, rel, text)
    for rel in cs.ALWAYS:
        _write(root, rel, "assert True\n")
    _commit(root, "base")
    _git(root, "checkout", "-q", "-b", "work")
    return root


def _selected(root: Path, entries) -> set[str]:
    return set(cs.select_tests(root, entries)) - set(cs.ALWAYS)


def test_a_changed_bench_script_selects_what_mentions_it(repo):
    got = _selected(repo, [("M", ("bench/alpha/alpha_box.py",))])
    assert got == {
        "tests/test_alpha.py",     # names the lane directory
        "tests/test_beta.py",      # names the file
        "tests/test_gamma.py",     # imports the module
        "tests/test_delta.py",     # its lane's script runs the file
        "tests/test_eps.py",       # its lane's pin file lists the file
        "tests/test_eta.py",       # imports a selected test
        "tests/test_kappa.py",     # its lane imports a module that imports the file
    }
    # not test_zeta (a comment), not test_alphabet (a longer word), not test_dq11_science (it runs in its own step)


def test_a_changed_data_file_selects_its_lane_and_the_scripts_that_read_it(repo):
    got = _selected(repo, [("M", ("bench/alpha/kit.json",))])
    assert got == {"tests/test_alpha.py", "tests/test_eta.py", "tests/test_theta.py"}     # not iota: its kit.json is its own


def test_a_new_lane_selects_only_its_own_tests(repo):
    _write(repo, "bench/omega/OMEGA-PREREG.md")
    _write(repo, "bench/omega/omega_box.py", "import alpha_box\n")       # what the new lane uses is not what uses it
    _write(repo, "tests/test_omega.py", 'LANE = "bench/omega"\n')
    entries = A("bench/omega/OMEGA-PREREG.md", "bench/omega/omega_box.py", "tests/test_omega.py")
    assert _selected(repo, entries) == {"tests/test_omega.py"}


def test_a_changed_test_selects_itself_what_loads_it_and_what_pins_it(repo):
    _write(repo, "bench/eps/staged.sha256", "0000  alpha_box.py\n1111  test_unrelated.py\n")
    assert _selected(repo, [("M", ("tests/test_alpha.py",))]) == {"tests/test_alpha.py", "tests/test_eta.py"}
    assert _selected(repo, [("M", ("tests/test_unrelated.py",))]) == {"tests/test_unrelated.py", "tests/test_eps.py"}


def test_a_test_that_loads_another_by_a_built_path_is_selected(repo):
    """The reviewed miss: tests/test_ra_server_handoff.py loads tests/test_ra_capacity.py through
    fixture("test_ra_capacity"), so it holds neither the file name nor an import. Renaming a function in the one
    failed nine tests of the other, and the fast path had not selected it."""
    got = _selected(repo, [("M", ("tests/test_ra_capacity.py",))])
    assert got == {
        "tests/test_ra_capacity.py",
        "tests/test_ra_server_handoff.py",     # names it by its bare name, as a whole word
        "tests/test_ra_second.py",             # loads a test that was only reached, by file name
    }
    # the other direction is not a mention: what a test loads does not depend on it
    assert _selected(repo, [("M", ("tests/test_ra_second.py",))]) == {"tests/test_ra_second.py"}
    # A pin is on bytes. Lane tau pins test_ra_server_handoff.py: its test is selected when that file CHANGES, and
    # not above, where the file was only reached and has the bytes it had.
    assert _selected(repo, [("M", ("tests/test_ra_server_handoff.py",))]) == {
        "tests/test_ra_server_handoff.py", "tests/test_ra_second.py", "tests/test_tau.py"}


def test_a_pin_file_selects_its_lane_when_it_pins_another_lanes_data_file(repo):
    """The reviewed miss: bench/dq9/instrument.sha256 pins bench/dq7/configs/llama31_8b.json and never names dq7."""
    assert _selected(repo, [("M", ("bench/mu/configs/model_a.json",))]) == {"tests/test_nu_stage.py"}
    # a script is not a pin file: one that names kit.json without naming the lane still does not count (iota's own kit)
    assert "tests/test_iota.py" not in _selected(repo, [("M", ("bench/alpha/kit.json",))])


def test_a_store_only_list_is_not_a_pin(repo):
    for path in ("bench/mu/configs/model_a.json", "bench/alpha/alpha_box.py", "bench/alpha/kit.json"):
        assert "tests/test_sigma.py" not in _selected(repo, [("M", (path,))]), path
    # the list itself is a file of its lane like any other
    assert _selected(repo, [("M", ("bench/sigma/receipts/r1/STORE-ONLY.sha256",))]) == {"tests/test_sigma.py"}


def test_a_deleted_file_still_selects_what_mentioned_it(repo):
    (repo / "bench/alpha/alpha_box.py").unlink()
    (repo / "tests/test_alpha.py").unlink()
    got = _selected(repo, [("D", ("bench/alpha/alpha_box.py",)), ("D", ("tests/test_alpha.py",))])
    assert "tests/test_gamma.py" in got and "tests/test_eta.py" in got and "tests/test_alpha.py" not in got


def test_the_selection_always_holds_the_tree_scanning_tests_and_never_the_dq11_pair(repo):
    chosen = cs.select_tests(repo, [("M", ("bench/alpha/alpha_box.py",))])
    assert set(cs.ALWAYS) <= set(chosen) and not set(cs.RUN_ELSEWHERE) & set(chosen)
    (repo / cs.ALWAYS[0]).unlink()
    with pytest.raises(cs.ScopeError):                     # a missing always-run test is not quietly dropped
        cs.select_tests(repo, [("M", ("bench/alpha/alpha_box.py",))])


def _cli(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), "--root", str(repo), *args], env=ENV, capture_output=True, text=True)


MAIN = ("--base", "main", "--base-ref", "main")        # a pull request into main, as the workflow passes it


def test_the_command_reads_the_diff_from_the_merge_base(repo, tmp_path):
    _write(repo, "bench/alpha/alpha_box.py", "print('alpha 2')\n")
    _write(repo, "changelog.d/alpha.md", "### alpha\n")
    _commit(repo, "alpha: bench only")
    _git(repo, "checkout", "-q", "main")
    _write(repo, "experts4bit_qlora/__init__.py", "VERSION = 2\n")      # main moves on; the branch did not touch the package
    _commit(repo, "main: a package change")
    _git(repo, "checkout", "-q", "work")
    tests_out, lint_out = tmp_path / "tests.txt", tmp_path / "lint.txt"
    out = _cli(repo, *MAIN, "--tests-out", str(tests_out), "--lint-out", str(lint_out))
    assert out.returncode == 0 and out.stdout == "fast\n", out.stdout + out.stderr
    assert out.stderr.startswith("ci-scope: lint-and-test takes the fast path: all 2 changed path(s)")
    assert out.stderr.count("\n") == 1                                  # one line says which path and why
    assert "tests/test_alpha.py" in tests_out.read_text().splitlines() and lint_out.read_text() == "bench/alpha/alpha_box.py\n"

    _git(repo, "mv", "bench/alpha/alpha_box.py", "experts4bit_qlora/alpha_box.py")
    _commit(repo, "alpha: move the box into the package")
    tests_out.unlink()
    out = _cli(repo, *MAIN, "--tests-out", str(tests_out))
    assert out.stdout == "full\n" and "experts4bit_qlora/alpha_box.py is outside bench/" in out.stderr
    assert not tests_out.exists()                                       # the lists are written on the fast path only


@pytest.mark.parametrize("args,why", [
    (("--base", "work", "--base-ref", "main"), "the diff is empty"),
    (("--base", "", "--base-ref", "main"), "no usable base"),
    (("--base", "0000000000000000000000000000000000000000", "--base-ref", "main"), "no usable base"),
    (("--base", "no-such-ref", "--base-ref", "main"), "git diff failed"),
    (("--base=--output=x", "--base-ref", "main"), "no usable base"),
    (MAIN + ("--event", "push"), "a push always runs the full suite"),
    (MAIN + ("--event", "workflow_dispatch"), "a workflow_dispatch always runs the full suite"),
    (MAIN + ("--event", ""), "always runs the full suite"),
    (MAIN + ("--no-such-flag",), "could not classify the change"),
    (MAIN + ("--job", "wheel-smoke"), "this job has no fast path"),
    (MAIN + ("--job", "discoverability"), "this job has no fast path"),
    # the base branch: a diff against anything but main says nothing about main
    (("--base", "main"), "the base branch was not given: only a pull request into main can be fast"),
    (("--base", "main", "--base-ref", ""), "the base branch was not given"),
    (("--base", "main", "--base-ref", "work"), "the base branch is 'work': only a pull request into main can be fast"),
    (("--base", "main", "--base-ref", "release/1.0"), "the base branch is 'release/1.0'"),
    (("--base", "main", "--base-ref", "refs/heads/main"), "the base branch is 'refs/heads/main'"),
    (("--base", "main", "--base-ref", "Main"), "the base branch is 'Main'"),
])
def test_it_fails_closed(repo, args, why):
    _write(repo, "bench/alpha/alpha_box.py", "print('alpha 2')\n")
    _commit(repo, "alpha: bench only")
    assert _cli(repo, *MAIN).stdout == "fast\n"                         # the same change is fast when asked properly
    out = _cli(repo, *args)
    assert out.returncode == 0 and out.stdout == "full\n" and why in out.stderr, out.stdout + out.stderr


def test_a_package_change_cannot_ride_in_on_another_base(repo):
    """The reviewed hole: a branch that already holds a package change is the base, the pull request adds only bench
    files to it, and its diff against THAT base is bench-only. The green check would stay on the head commit when the
    pull request is pointed at main, where no label event re-runs CI. So only a base of main can be fast."""
    _git(repo, "checkout", "-q", "-b", "stack", "main")
    _write(repo, "experts4bit_qlora/__init__.py", "VERSION = 2  # untested\n")
    _commit(repo, "stack: a package change")
    _git(repo, "checkout", "-q", "-b", "on-stack")
    _write(repo, "bench/alpha/alpha_box.py", "print('alpha 2')\n")
    _commit(repo, "on-stack: bench only")
    out = _cli(repo, "--base", "stack", "--base-ref", "stack")
    assert out.stdout == "full\n" and "the base branch is 'stack'" in out.stderr
    out = _cli(repo, *MAIN)                             # against main the same head shows its package change
    assert out.stdout == "full\n" and "experts4bit_qlora/__init__.py is outside bench/" in out.stderr


def test_outside_a_repository_is_full(tmp_path):
    out = _cli(tmp_path, *MAIN)
    assert out.stdout == "full\n" and "git diff failed" in out.stderr


def test_any_exception_is_full(repo, monkeypatch):
    _write(repo, "bench/alpha/alpha_box.py", "print('alpha 2')\n")
    _commit(repo, "alpha: bench only")
    assert cs.decide(repo, "main", "pull_request", "main")[0] == "fast"

    def boom(*_a, **_k):
        raise RuntimeError("anything at all")
    monkeypatch.setattr(cs, "select_tests", boom)
    assert cs.decide(repo, "main", "pull_request", "main") == ("full", "could not classify the change (RuntimeError: anything at all)")


# ---- the size limit: past one shard's time the full path is the quicker one ----------------------------------------

def _record(root: Path, **seconds: float) -> None:
    """Record these seconds, by the test's bare name, and 0 for every other test file of the repository."""
    every = {f: 0.0 for f in ci_shard.test_files(root)}
    every.update({f"tests/{name}.py": s for name, s in seconds.items()})
    _write(root, ci_shard.DURATIONS, json.dumps({"seconds": every}))


def _change_alpha(repo: Path) -> None:
    _write(repo, "bench/alpha/alpha_box.py", "print('alpha 2')\n")
    _git(repo, "add", "bench")
    _git(repo, "commit", "-q", "-m", "alpha: bench only")


def test_the_seconds_are_the_picked_files_against_one_shard_of_the_suite(tmp_path):
    for name in "abcd":
        _write(tmp_path, f"tests/test_{name}.py")
    _write(tmp_path, cs.RUN_ELSEWHERE[0])                            # no shard runs it, so it costs nothing here
    seconds = {"tests/test_a.py": 10, "tests/test_b.py": 20, "tests/test_c.py": 60, "tests/test_gone.py": 9000,
               cs.RUN_ELSEWHERE[0]: 9000}
    _write(tmp_path, ci_shard.DURATIONS, json.dumps({"seconds": seconds}))
    # test_d has no record: the median of the recorded files that exist, 20. The suite is 110 s.
    assert cs.suite_seconds(tmp_path, ["tests/test_a.py", "tests/test_d.py"]) == (30.0, 110 / cs.FULL_SHARDS)


@pytest.mark.parametrize("alpha,scope", [(10.0, "fast"), (10.5, "full")])
def test_a_selection_longer_than_one_shard_is_full(repo, tmp_path, alpha, scope):
    """At exactly one shard's time (10 s) it is still fast; half a second more is full."""
    _change_alpha(repo)
    rest = 10.0 * (cs.FULL_SHARDS - 1)
    _record(repo, test_alpha=alpha, test_unrelated=rest)
    tests_out, lint_out = tmp_path / "tests.txt", tmp_path / "lint.txt"
    out = _cli(repo, *MAIN, "--tests-out", str(tests_out), "--lint-out", str(lint_out))
    assert out.stdout == scope + "\n", out.stderr
    assert f"{alpha:.1f} s in one process against {(alpha + rest) / cs.FULL_SHARDS:.1f} s for a full-suite shard" in out.stderr
    assert ("but the full path is quicker" in out.stderr) == (scope == "full") and out.stderr.count("\n") == 1
    assert tests_out.exists() == (scope == "fast")
    # The full path does not lint bench files, so the size of the selection must not take the lint away.
    assert lint_out.read_text() == "bench/alpha/alpha_box.py\n"


@pytest.mark.parametrize("text", [
    None, "", "{", "[]", "{}", '{"seconds": {}}', '{"seconds": []}', '{"seconds": {"tests/test_gone.py": 5}}',
    '{"seconds": {"tests/test_unrelated.py": "long"}}', '{"seconds": {"tests/test_unrelated.py": null}}',
    '{"seconds": {"tests/test_unrelated.py": 1000, "tests/test_alpha.py": NaN}}',
    '{"seconds": {"tests/test_unrelated.py": Infinity, "tests/test_alpha.py": 1}}',
    '{"seconds": {"tests/test_unrelated.py": 1000, "tests/test_alpha.py": -5000}}',
])
def test_durations_that_cannot_be_read_are_full(repo, text):
    _change_alpha(repo)
    assert _cli(repo, *MAIN).stdout == "fast\n"
    if text is None:
        (repo / ci_shard.DURATIONS).unlink()
    else:
        _write(repo, ci_shard.DURATIONS, text)
    out = _cli(repo, *MAIN)
    assert out.returncode == 0 and out.stdout == "full\n" and "could not classify the change" in out.stderr, out.stderr


@pytest.mark.parametrize("alpha,scope", [(1.0, "fast"), (500.0, "full")])
def test_both_jobs_reach_the_same_answer(repo, tmp_path, alpha, scope):
    """lint-and-test and test-shard decide on their own. If only one said full, its shards would be waited for in vain or
    run for nothing. This runs each job's own step text on one change."""
    for name in ("ci_scope.py", "ci_shard.py"):
        _write(repo, f"scripts/{name}", (ROOT / "scripts" / name).read_text(encoding="utf-8"))
    _commit(repo, "the scripts")
    _git(repo, "branch", "-f", "main")
    _change_alpha(repo)
    _record(repo, test_alpha=alpha, test_unrelated=1000.0)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "python").symlink_to(sys.executable)
    outputs = {}
    for job in ("lint-and-test", "test-shard"):
        step = next(st for st in _steps(job) if st.get("id") == "scope")
        temp = tmp_path / job
        temp.mkdir()
        env = {**ENV, "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}", "RUNNER_TEMP": str(temp),
               "GITHUB_OUTPUT": str(temp / "out"), "BASE": "main", "BASE_REF": "main", "EVENT": "pull_request"}
        done = subprocess.run(["bash", "-e", "-c", step["run"]], cwd=repo, env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        outputs[job] = (temp / "out").read_text().splitlines()
    assert outputs == {"lint-and-test": [f"scope={scope}", "lint=yes"], "test-shard": [f"scope={scope}"]}


# ---- this repository: the workflow and the lists the classifier leans on -------------------------------------------

def _load(name: str) -> dict:
    return yaml.safe_load((WF / name).read_text(encoding="utf-8"))


def _steps(job: str) -> list[dict]:
    return _load("ci.yml")["jobs"][job]["steps"]


@pytest.mark.parametrize("workflow,jobs", sorted(REQUIRED.items()))
def test_the_required_job_names_are_still_present(workflow, jobs):
    """Branch protection requires these six names; the fast path must not rename or drop one."""
    have = _load(workflow)["jobs"]
    for job in jobs:
        assert job in have, f"{workflow} no longer has the job {job}"
        name = have[job].get("name", job)
        assert job in name, f"{workflow}: {job} reports under another name ({name})"
    if workflow == "ci.yml":
        # test-shard (2026-12-18) is not required: lint-and-test's last step fails unless its shards passed.
        assert set(have) == set(jobs) | {"test-shard"}, \
            "a job was added to or removed from ci.yml: review which checks are required"


@pytest.mark.parametrize("job", REQUIRED["ci.yml"])
def test_every_ci_job_says_which_path_it_took(job):
    runs = [st["run"] for st in _steps(job) if "scripts/ci_scope.py" in st.get("run", "")]
    assert len(runs) == 1 and f"--job {job}" in runs[0]
    assert job == "lint-and-test" or job in cs.FULL_ONLY_JOBS


def test_only_lint_and_test_has_a_fast_path():
    """wheel-smoke and discoverability run whole on every change: no step of theirs reads the scope."""
    for job in ("wheel-smoke", "discoverability"):
        assert "steps.scope" not in yaml.safe_dump(_load("ci.yml")["jobs"][job])
        assert not any(st.get("id") == "scope" for st in _steps(job))


def test_exactly_one_suite_step_runs_and_the_default_is_the_full_one():
    steps = _steps("lint-and-test")
    scope = next(st for st in steps if st.get("id") == "scope")
    assert "if" not in scope and '[ "$SCOPE" = fast ] || SCOPE=full' in scope["run"] and "|| SCOPE=full" in scope["run"]
    assert scope["env"] == {"BASE": "${{ github.event.pull_request.base.sha }}", "EVENT": "${{ github.event_name }}",
                            "BASE_REF": "${{ github.event.pull_request.base.ref }}"}
    # the base branch decides fast or full, and it reaches the script through the environment, never as script text
    assert '--base-ref "$BASE_REF"' in scope["run"] and '--base "$BASE"' in scope["run"] and "${{" not in scope["run"]
    assert _load("ci.yml")[True]["push"] == {"branches": [cs.DEFAULT_BRANCH]}      # PyYAML reads the key `on` as True
    full = next(st for st in steps if st.get("name") == "Test")
    fast = next(st for st in steps if st.get("name", "").startswith("Test (fast path"))
    # An empty or missing output is not 'fast', so anything but an explicit fast runs the whole suite.
    assert full["if"] == "steps.scope.outputs.scope != 'fast'" and fast["if"] == "steps.scope.outputs.scope == 'fast'"
    assert f"scripts/ci_shard.py --shards {cs.FULL_SHARDS} --index 1" in full["run"] and "ci-scope-tests.txt" in fast["run"]
    assert 'pytest "${TESTS[@]}" -q' in full["run"]
    assert steps.index(scope) < steps.index(full) < steps.index(fast)
    shards = next(st for st in steps if st.get("name", "").startswith("the other test shards passed"))
    timings = next(st for st in steps if st.get("name", "").startswith("keep shard 1's timings"))
    assert timings["if"] == "always() && " + full["if"] and "continue-on-error" not in timings
    lint = next(st for st in steps if st.get("name", "").startswith("Lint the changed Python files"))
    assert lint["if"] == fast["if"] + " || steps.scope.outputs.lint == 'yes'"      # every bench-only change, on either path
    conditional = [st.get("name") for st in steps[1:] if "if" in st]
    assert conditional == [lint["name"], full["name"], timings["name"], fast["name"],
                           shards["name"]], \
        "another step became conditional: on the fast path only the suite is narrowed (and its shards not awaited)"
    assert shards["if"] == full["if"]


def test_the_full_suite_ignores_exactly_the_tests_the_selection_leaves_out():
    # the full suite's file list is ci_shard's split (2026-12-18)
    assert sorted(ci_shard.IGNORED) == sorted(cs.RUN_ELSEWHERE)
    assert not set(ci_shard.IGNORED) & set(ci_shard.test_files())
    own_step = "\n".join(st.get("run", "") for st in _steps("lint-and-test") if "if" not in st)
    for path in cs.RUN_ELSEWHERE:
        assert path in own_step, f"{path} is left out of both suite steps and no unconditional step runs it"


def test_the_always_run_tests_exist():
    assert len(set(cs.ALWAYS)) == len(cs.ALWAYS)
    for path in cs.ALWAYS + cs.RUN_ELSEWHERE:
        assert cs._is_test_file(path) and (ROOT / path).is_file(), path


# A test that walks the tree (every script under bench/, every tracked file) reads files it never names, so the text
# search cannot select it: it has to be in ALWAYS. These are the ways the suite's tree-walking tests do it today.
_ALIAS = re.compile(r'^(\w+)\s*=\s*(?:ROOT|REPO)\s*/\s*"(?:bench|tests)"\s*$', re.M)
# reviewed: runs `git ls-files` in a repository it builds under tmp_path, not in this one
NOT_THIS_TREE = {"tests/test_ra_source_binding.py"}


def _walks_the_tree(text: str) -> bool:
    receivers = "|".join(sorted({"ROOT", "REPO", "TESTS"} | set(_ALIAS.findall(text))))
    return bool(re.search(r'(?:\b(?:%s)|\(\s*(?:ROOT|REPO)\s*/\s*"(?:bench|tests)"\s*\))\.r?glob\(|"ls-files"|'
                          r'os\.walk\(\s*(?:str\()?(?:ROOT|REPO)' % receivers, text))


def test_every_test_that_walks_the_tree_is_always_run():
    walkers = {f"tests/{p.name}" for p in (ROOT / "tests").glob("test_*.py")
               if _walks_the_tree(p.read_text(encoding="utf-8", errors="replace"))}
    assert len(walkers) >= 10, "the detector found too little: did the idiom change?"
    unlisted = sorted(walkers - set(cs.ALWAYS) - NOT_THIS_TREE)
    assert not unlisted, (f"{unlisted} walk the tree, so the fast path cannot tell when a change moves them: add them to "
                          "ALWAYS in scripts/ci_scope.py (or to NOT_THIS_TREE here, with the reason)")


def test_what_the_sdist_ships_from_bench_is_never_fast():
    shipped = re.findall(r"^(?:recursive-include|include|graft)\s+(bench\S*)", (ROOT / "MANIFEST.in").read_text(), re.M)
    assert shipped, "MANIFEST.in no longer ships anything from bench/: review FULL_BENCH"
    for path in shipped:
        probe = path.rstrip("/") + "/x.py"
        assert cs.classify(A(probe))[0] == "full", f"MANIFEST.in ships {path}, so a change there reaches the sdist"


def test_the_bench_exceptions_exist_and_are_directories():
    for prefix in cs.FULL_BENCH:
        assert prefix.startswith("bench/") and prefix.endswith("/") and (ROOT / prefix).is_dir(), prefix


@pytest.fixture(scope="module")
def corpus():
    return cs._corpus(ROOT)


def _decide_here(monkeypatch, corpus, entries):
    """``decide`` on this repository's real tests and durations, for a pull request with these changes."""
    monkeypatch.setattr(cs, "_corpus", lambda root: corpus)
    monkeypatch.setattr(cs, "read_diff", lambda root, base: entries)
    return cs.decide(ROOT, "main", "pull_request", "main")


def test_a_new_lane_in_this_repository_runs_only_the_always_run_tests(monkeypatch, corpus):
    """Against the real tree: nothing mentions a lane that does not exist yet, so its pull request stays small."""
    entries = A("bench/zz-not-a-lane/ZZ-PREREG.md", "bench/zz-not-a-lane/zz_not_a_lane_box.py", "changelog.d/zz.md")
    assert cs.classify(entries)[0] == "fast"
    assert cs.select_tests(ROOT, entries, corpus) == sorted(cs.ALWAYS)
    scope, reason = _decide_here(monkeypatch, corpus, entries)
    assert scope == "fast" and f"; {len(cs.ALWAYS)} test file(s) selected" in reason, reason


def test_a_change_to_a_hub_lane_in_this_repository_is_full(monkeypatch, corpus):
    """The diff that showed the need, #2335: seven files, 590 of 827 test files picked, 4,862 s of tests in one process
    against 1,280 s for a shard, one of four at the time."""
    entries = [("M", (p,)) for p in ("bench/tc1/TC1-PREREG.md", "bench/tc1/pos80_manifest_template.json",
                                     "bench/tc1/tc1_reduce.py", "bench/tc1/tc1_run.sh", "tests/test_tc1_pos80.py")]
    entries += A("changelog.d/tc1-amendment-84-pos80-launchable.md", "tests/test_tc1_am84.py")
    assert cs.classify(entries)[0] == "fast"
    assert set(cs.select_tests(ROOT, entries, corpus)) <= set(ci_shard.test_files())     # full runs all of them too
    scope, reason = _decide_here(monkeypatch, corpus, entries)
    assert scope == "full" and "but the full path is quicker" in reason, reason
