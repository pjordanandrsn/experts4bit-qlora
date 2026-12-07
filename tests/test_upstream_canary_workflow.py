"""The weekly upstream canary also runs CI's own suite on CI's own dependency resolution (`released-suite`).

Why: the canary's three probes cover the fused-expert surface only, and CI runs only on a labelled pull request. When
transformers 5.24.0 and 5.24.1 moved 42 tests, the 2026-11-25 canary went green and nothing ran the suite until the next
pull request. These tests hold the job to what makes it worth having: it takes its kernel pin and its pytest command from
ci.yml (one of each, so the two workflows cannot drift), it leaves transformers unpinned as CI does, and the probe job
keeps its own 10-minute budget."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CANARY = (ROOT / ".github" / "workflows" / "upstream-canary.yml").read_text(encoding="utf-8")
CI = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")


def _job(text, name):
    """One job's text: from its two-space key to the next two-space key or the end."""
    m = re.search(rf"^  {re.escape(name)}:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)", text, re.M | re.S)
    assert m, f"no job {name}"
    return m.group(1)


def test_the_canary_has_both_jobs_on_the_weekly_schedule():
    assert re.findall(r"^  ([A-Za-z0-9_-]+):\n    (?:#[^\n]*\n    )*runs-on:", CANARY, re.M) == ["canary", "released-suite"]
    assert 'cron: "0 5 * * 3"' in CANARY and "workflow_dispatch:" in CANARY


def test_ci_states_one_kernel_pin_and_one_suite_command():
    pins = sorted(set(re.findall(r'grouped-nf4-gemm @ git\+https://[^"]+', CI)))
    assert len(pins) == 1 and re.fullmatch(r"grouped-nf4-gemm @ git\+https://github\.com/\S+\.git@[0-9a-f]{40}", pins[0]), pins
    suites = re.findall(r"^ +run: (pytest tests/ [^\n]*)$", CI, re.M)
    assert len(suites) == 1 and suites[0].startswith("pytest tests/ -q"), suites


def test_the_released_suite_job_resolves_dependencies_as_ci_does():
    job = _job(CANARY, "released-suite")
    ci_job = _job(CI, "lint-and-test")
    for line in ("pip install torch --index-url https://download.pytorch.org/whl/cpu", 'pip install -e ".[test]"'):
        assert line in job and line in ci_job, line
    # transformers is whatever .[test] resolves, as in CI: never a version, a branch or the tip
    assert not re.search(r"transformers\s*(==|>=|~=|@)|huggingface/transformers", job)
    # the kernel pin and the pytest line are READ from ci.yml, not restated
    assert "30adb1bf" not in job and not re.search(r"@[0-9a-f]{40}", job)
    assert "pytest tests/" not in job.replace("'^ +run: pytest tests/ '", "")
    assert job.count(".github/workflows/ci.yml") == 2
    assert "timeout-minutes: 90" in job and "set -euo pipefail" in job and "tee suite.log" in job
    assert "if: failure()" in job and "--label upstream-canary" in job


def test_the_probe_job_keeps_its_ten_minute_budget_and_the_suite_stays_out_of_it():
    probe = _job(CANARY, "canary")
    assert 'test "$ELAPSED" -le 600' in probe and "python scripts/upstream_canary.py" in probe
    assert "git+https://github.com/huggingface/transformers" in probe            # the probes still run on the tip
    assert "pytest" not in probe
    assert "ELAPSED" not in _job(CANARY, "released-suite")


@pytest.mark.skipif(shutil.which("bash") is None, reason="the job's own shell lines need bash")
def test_the_jobs_own_shell_lines_read_ci_yml_to_exactly_those_two_strings():
    """Run the job's two extraction lines as written, against this tree's ci.yml."""
    job = _job(CANARY, "released-suite")
    kernel_line = re.search(r"KERNEL=\$\((.*)\)\n", job).group(1)
    suite_line = re.search(r"SUITE=\$\((.*)\)\n", job).group(1)

    def run(cmd):
        r = subprocess.run(["bash", "-c", cmd], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return r.stdout.strip().splitlines()

    assert run(kernel_line) == sorted(set(re.findall(r'grouped-nf4-gemm @ git\+https://[^"]+', CI)))
    assert run(suite_line) == re.findall(r"^ +run: (pytest tests/ [^\n]*)$", CI, re.M)
