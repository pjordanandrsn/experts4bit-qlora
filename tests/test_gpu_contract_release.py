# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""bench/gpu-contract as a release's check: every test file that can use a card (GC_E4B_TESTS=@card), the kernel files by name
(GC_GNF4_TESTS), and each failure run again on the last release and the kernel it was released with (GC_BASE_SHA, GC_BASE_GNF4_SHA).

The part of ``gc_run.sh`` that runs the suites is run here for real, in bash, on two small git repositories that stand in for the
checkouts. Only the installs, the refusals before them and the card are left out.
"""
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GC = REPO / "bench" / "gpu-contract"
sys.path.insert(0, str(GC))
import gc_box  # noqa: E402

BASH = shutil.which("bash")
NEW_BASH = bool(BASH) and subprocess.run([BASH, "-c", "[ ${BASH_VERSINFO[0]} -ge 4 ]"]).returncode == 0
ASKS = "import torch_free as t\nCARD = t.is_available()\n"


def _files(root, files):
    for name, text in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text))


def test_a_file_can_use_a_card_when_it_asks_for_one_or_imports_from_one_that_does(tmp_path):
    _files(tmp_path, {
        "tests/test_a.py": "import torch\npytestmark = skipif(not torch.cuda.is_available())\n",
        "tests/test_b.py": "from experts4bit_qlora.engines import hybrid as hy\nok = hy.hybrid_available()\n",
        "tests/test_c.py": "from test_a import DEVICE\n",
        "tests/test_d.py": "from tests.test_c import x\n",
        "tests/test_e.py": "import json\n",
        "tests/helper.py": "is_available()\n"})
    assert gc_box.card_tests(str(tmp_path)) == [f"tests/test_{c}.py" for c in "abcd"]


def test_the_repository_s_own_card_tests_are_all_in_the_list():
    """Files known to need a card, one for each way of asking."""
    picked = gc_box.card_tests(str(REPO))
    for name in ("profiled_training", "hybrid_train", "layer_major_positions", "hot_residency", "merged_arena_gpu"):
        if (REPO / "tests" / f"test_{name}.py").exists():
            assert f"tests/test_{name}.py" in picked, name


def test_a_required_file_runs_alone_and_no_file_is_lost():
    files = [f"tests/test_{i:03}.py" for i in range(95)]
    got = gc_box.groups(files, ["tests.test_007::a", "tests.test_007::b", "tests.test_090.TestC::d[1]", "kernel.test_x::y"])
    assert got[:2] == [["tests/test_007.py"], ["tests/test_090.py"]]
    assert sorted(sum(got, [])) == files and max(map(len, got)) == gc_box.GROUP


def test_the_ids_pytest_gets_name_the_file_the_class_and_the_case(tmp_path):
    _files(tmp_path, {"tests/test_a.py": ""})
    ids = [gc_box.pytest_id(t, str(tmp_path)) for t in
           (("tests.test_a", "test_x[a b-1]"), ("tests.test_a.TestB", "test_y"), ("", "tests.test_a"))]
    assert ids == ["tests/test_a.py::test_x[a b-1]", "tests/test_a.py::TestB::test_y", "tests/test_a.py"]
    with pytest.raises(ValueError):
        gc_box.pytest_id(("tests.test_gone", "test_x"), str(tmp_path))


# -- the suites' part of gc_run.sh, run on stand-in repositories ----------------------------------------------------------------------
OK = ASKS + "def test_ok(): pass\n"
FAILS = ASKS + "def test_ok(): pass\ndef test_bad(): assert False\n"
PINNED = {"torch_free.py": "def is_available(): return True\n", "experts4bit_qlora/__init__.py": "__version__ = 'pin'\n"}


def _repo(root, files, version):
    _files(root, {**PINNED, "experts4bit_qlora/__init__.py": f"__version__ = '{version}'\n", **files})
    env = {**os.environ, **{f"GIT_{w}_{k}": "t@t" for w in ("AUTHOR", "COMMITTER") for k in ("NAME", "EMAIL")}}
    for cmd in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", version]):
        subprocess.run(["git", "-C", str(root), *cmd], check=True, env=env, capture_output=True)


NEW, OLD = "d" * 40, "e" * 40                                  # the kernel under test and the base's
KERNEL = "def decode(): return 'right'\n"


def _kernels(tmp_path, new, old):
    """Two stand-in kernels, and ``install.sh <commit>``, which puts one in place as pip records it."""
    for sha, text in ((NEW, new), (OLD, old)):
        _files(tmp_path / "kernels" / sha, {"nf4_grouped.py": text, "grouped_nf4_gemm-0.1.dist-info/METADATA": f"Name: grouped-nf4-gemm\nVersion: 0.{sha[0]}\n",
                                            "grouped_nf4_gemm-0.1.dist-info/direct_url.json": json.dumps({"vcs_info": {"commit_id": sha}})})
    _files(tmp_path, {"install.sh": f"rm -rf {tmp_path}/site; cp -R {tmp_path}/kernels/$1 {tmp_path}/site\n"})
    subprocess.run([BASH, str(tmp_path / "install.sh"), NEW], check=True)


def _run(tmp_path, pin, base=None, require="", tests="@card", new=KERNEL, old=KERNEL, kernel_tests="def test_k(): pass\n", pip="url=${{@: -1}}; bash {0}/install.sh ${{url##*@}}"):
    w = tmp_path / "gc"
    (w / "logs").mkdir(parents=True)
    shutil.copy(GC / "gc_box.py", w)
    _repo(w / "e4bsrc", pin, "pin")
    _files(w / "gnf4src" / "kernel", {"test_tile.py": kernel_tests})
    _kernels(tmp_path, new, old)
    if base is not None:
        _repo(tmp_path / "base", base, "base")
    text = (GC / "gc_run.sh").read_text()
    part = text[text.index("# ---- the time left"):].replace("/root/gc", str(w))
    start = f"""
        set -uo pipefail
        W={w}; cd $W
        say(){{ echo "$*"; }}; finish(){{ echo "FINISH $1"; exit "$1"; }}
        checkout(){{ case "$1" in *grouped-nf4-gemm*) mkdir -p "$3/kernel" && cp {tmp_path}/kernels/$2/nf4_grouped.py "$3/kernel/";;
                                 *) git clone -q {tmp_path / 'base'} "$3";; esac; }}
        pipx(){{ {pip.format(tmp_path)}; }}
        GNF4_TESTS=test_tile.py; E4B_TESTS="{tests}"; GC_REQUIRE="{require}"
        GC_BASE_SHA={'c' * 40 if base is not None else ''}; GC_BASE_GNF4_SHA={OLD if base is not None else ''}
        GC_DEADLINE_EPOCH={int(time.time()) + 3600}
        date(){{ cat $W/clock 2>/dev/null || command date "$@"; }}     # a test sets the time by writing this file
    """
    # `python` is this one, with the stand-in kernel before the installed packages; a link to it would leave its virtual environment
    (tmp_path / "bin").mkdir(exist_ok=True)
    (tmp_path / "bin" / "python").write_text(textwrap.dedent(f"""\
        #!/bin/bash
        case "$*" in *'device="cuda"'*) [ ! -e {w}/card-lost ]; exit;; esac      # the card, asked after the tests
        PYTHONPATH={tmp_path}/site exec "{sys.executable}" "$@"
    """))
    (tmp_path / "bin" / "python").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GC_", "PYTEST"))}
    env["PATH"] = f"{tmp_path / 'bin'}{os.pathsep}{env['PATH']}"
    r = subprocess.run([BASH, "-c", textwrap.dedent(start) + part], capture_output=True, text=True, timeout=300, env=env)
    out = (w / "summary.txt").read_text()
    lines = {k: [json.loads(m) for m in re.findall(rf"^{k} (.*)$", out, re.M)] for k in ("GC_SUITE", "GC_BASE", "GC_REQUIRE")}
    return r.returncode, out, lines, r.stdout + r.stderr


run_for_real = pytest.mark.skipif(not NEW_BASH or not shutil.which("perl"), reason="the box's script needs bash 4 and perl")


@run_for_real
def test_every_card_file_runs_and_the_required_ones_by_themselves(tmp_path):
    rc, out, got, log = _run(tmp_path, {**{f"tests/test_{c}.py": OK for c in "abc"}, "tests/test_no_card.py": "def test_x(): assert 0\n"},
                             base={}, require="tests.test_b::test_ok tests.test_c::test_ok")
    assert rc == 0 and "GC CONTRACT PASSED\n" in out, log
    assert [(s["suite"], s["passed"]) for s in got["GC_SUITE"]] == [("gnf4", 1), ("e4b", 1), ("e4b2", 1), ("e4b3", 1)]
    assert got["GC_REQUIRE"][0]["required"] == {f"tests.test_{c}::test_ok": "PASSED" for c in "bc"} and not got["GC_BASE"]


@run_for_real
def test_a_failure_the_base_has_too_is_named_and_does_not_fail_the_contract(tmp_path):
    rc, out, got, log = _run(tmp_path, {"tests/test_a.py": FAILS}, base={"tests/test_a.py": FAILS})
    assert rc == 0 and "GC CONTRACT PASSED, but for tests that fail at the base too (GC_BASE)" in out, log
    assert got["GC_BASE"] == [{"failed": 1, "also_at_base": 1, "new": 0, "ok": True,
                               "tests": [{"id": "tests.test_a::test_bad", "again": "FAILED", "base": "FAILED"}]}]
    assert f"base: e4b base @{'c' * 40}" in out and re.search(rf"^base: gnf4 0.e @{OLD} nf4_grouped.py [0-9a-f]{{12}} torch \d", out, re.M), out


@run_for_real
def test_the_base_run_uses_the_base_s_own_package(tmp_path):
    """The same test in both checkouts passes only on the base's package: were the pin's used, the failure would read as an old one."""
    asks = ASKS + "import experts4bit_qlora as e\ndef test_bad(): assert e.__version__ == 'base'\n"
    rc, out, got, log = _run(tmp_path, {"tests/test_a.py": asks}, base={"tests/test_a.py": asks})
    assert rc == 30 and got["GC_BASE"][0]["tests"][0]["base"] == "PASSED", log


ON_THE_KERNEL = ASKS + "import nf4_grouped\ndef test_bad(): assert nf4_grouped.decode() == 'right'\n"


@run_for_real
@pytest.mark.parametrize("new, old, rc, at_base", [
    ("def decode(): return 'wrong'\n", KERNEL, 30, "PASSED"),              # the new kernel's fault: it must not read as an old one
    ("def decode(): return 'wrong'\n", "def decode(): return 'other'\n", 0, "FAILED")])
def test_a_fault_of_the_new_kernel_is_new_though_the_test_is_old(tmp_path, new, old, rc, at_base):
    got_rc, out, got, log = _run(tmp_path, {"tests/test_a.py": ON_THE_KERNEL}, base={"tests/test_a.py": ON_THE_KERNEL}, new=new, old=old)
    assert got_rc == rc and got["GC_BASE"][0]["tests"][0]["base"] == at_base, log


@run_for_real
@pytest.mark.parametrize("pip, says", [("true", "is not " + OLD), ("false", "PIP FAIL (base gnf4)"),
                                       ("bash {0}/install.sh " + OLD + "; echo >> {0}/site/nf4_grouped.py", "is not the checkout's")])
def test_a_base_that_could_not_be_set_up_excuses_nothing(tmp_path, pip, says):
    """pip said yes and left the new kernel in place, pip failed, or the file is another one than the commit's."""
    rc, out, got, log = _run(tmp_path, {"tests/test_a.py": FAILS}, base={"tests/test_a.py": FAILS}, pip=pip)
    assert rc == 30 and says in out and "NO BASE: every failure counts as new" in out, log
    assert got["GC_BASE"][0]["tests"][0]["base"] == "ABSENT", log


SOMETIMES = ASKS + """
import os
def test_bad():
    first = not os.path.exists("ran")
    open("ran", "w").close()
    assert not first
"""


@run_for_real
@pytest.mark.parametrize("pin, base, again, at_base", [
    (FAILS, OK, "FAILED", "ABSENT"),
    (FAILS, FAILS.replace("assert False", "pass"), "FAILED", "PASSED"),
    (FAILS, FAILS.replace("assert False", "import pytest; pytest.skip('no')"), "FAILED", "SKIPPED"),
    (FAILS, None, "FAILED", "ABSENT"),                        # the file is new
    (SOMETIMES, FAILS.replace("assert False", "pass"), "PASSED", "PASSED")])
def test_a_failure_the_base_does_not_have_fails_the_contract(tmp_path, pin, base, again, at_base):
    rc, out, got, log = _run(tmp_path, {"tests/test_a.py": pin}, base={"tests/test_a.py": base} if base else {"tests/test_z.py": OK})
    assert rc == 30 and "GC CONTRACT FAILED" in out, log
    assert got["GC_BASE"][0]["tests"] == [{"id": "tests.test_a::test_bad", "again": again, "base": at_base}]


@run_for_real
def test_without_a_base_a_failure_fails_the_contract_as_before(tmp_path):
    rc, out, got, log = _run(tmp_path, {"tests/test_a.py": FAILS})
    assert rc == 30 and not got["GC_BASE"], log


@run_for_real
def test_a_required_test_must_pass_though_the_base_fails_it_too(tmp_path):
    rc, out, got, log = _run(tmp_path, {"tests/test_a.py": FAILS}, base={"tests/test_a.py": FAILS}, require="tests.test_a::test_bad")
    assert rc == 30 and got["GC_BASE"][0]["ok"], log


@run_for_real
def test_a_process_that_dies_loses_only_its_own_files(tmp_path):
    dies = ASKS + "import os\ndef test_x(): os._exit(3)\n"
    rc, out, got, log = _run(tmp_path, {"tests/test_a.py": dies, "tests/test_b.py": OK}, base={"tests/test_a.py": dies},
                             require="tests.test_b::test_ok")
    assert rc == 30 and [(s["suite"], s["ok"]) for s in got["GC_SUITE"]] == [("gnf4", True), ("e4b", True), ("e4b2", False)], log


@run_for_real
@pytest.mark.parametrize("ends", ["raise KeyboardInterrupt", "import pytest; pytest.exit('enough', returncode=3)", "import pytest; pytest.exit('enough')"])
@pytest.mark.parametrize("kernel", [False, True])
def test_a_run_that_stopped_half_way_has_not_passed(tmp_path, ends, kernel):
    """Its report has no failure, and the test it stopped in may even read as passed. The base cannot excuse it."""
    stops = f"def test_1(): pass\ndef test_2(): {ends}\ndef test_3(): assert 0\n"
    files = {"tests/test_a.py": ASKS + (OK if kernel else stops), "tests/test_b.py": OK}
    rc, out, got, log = _run(tmp_path, files, base=files, kernel_tests=stops if kernel else "def test_k(): pass\n")
    assert rc == 30 and re.search(rf"^STOPPED before the last test: {'gnf4' if kernel else 'e4b'}\(rc=[2-9]\)$", out, re.M), log
    assert not any(s.get("failed") for s in got["GC_SUITE"]), log


@run_for_real
def test_a_card_that_is_lost_on_the_way_has_not_passed(tmp_path):
    """The tests after it skip and the ones that need no card pass, so no report shows it."""
    loses = ASKS + "def test_x(): open('../card-lost', 'w').close()\n"
    skips = ASKS + "import os, pytest\ndef test_x(): pytest.skip('needs CUDA')\ndef test_y(): pass\n"
    rc, out, got, log = _run(tmp_path, {"tests/test_a.py": loses, "tests/test_b.py": skips}, base={}, require="tests.test_a::test_x")
    assert rc == 30 and all(s["ok"] for s in got["GC_SUITE"]) and re.search("^CARD LOST: ", out, re.M) and "GC CONTRACT FAILED" in out, log


@run_for_real
@pytest.mark.parametrize("tests, most", [("@card", "900"), ("tests/test_a.py", "1800")])
def test_a_test_that_hangs_leaves_time_for_the_others(tmp_path, tests, most):
    """The alarm each process gets, read by a stand-in for perl."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "perl").write_text('#!/bin/bash\necho "$2" >> "${0%/bin/perl}/alarms"; shift 2; exec "$@"\n')
    (tmp_path / "bin" / "perl").chmod(0o755)
    rc, out, got, log = _run(tmp_path, {"tests/test_a.py": OK}, tests=tests)
    assert rc == 0, log
    assert (tmp_path / "alarms").read_text().splitlines() == [*[f"alarm {most}; exec @ARGV"] * 2, "alarm 120; exec @ARGV"]


def test_the_box_gets_what_the_card_tests_import():
    """A package of the test extra that a card test imports without a guard is on the box's install line. fastapi was not, and its
    test would have failed at the base too, which reads as an old failure."""
    text = (REPO / "pyproject.toml").read_text()
    extra = {re.split(r"[<>=\[]", x)[0] for x in re.findall(r'"([^"]+)"', re.search(r"^test = \[(.*?)\]$", text, re.M | re.S)[1])}
    used = set()
    for name in gc_box.card_tests(str(REPO)):
        for node in ast.walk(ast.parse((REPO / name).read_text())):
            used |= {a.name.split(".")[0] for a in node.names} if isinstance(node, ast.Import) else set()
            used |= {node.module.split(".")[0]} if isinstance(node, ast.ImportFrom) and node.module and not node.level else set()
    install = re.search(r"^pipx logs/pip_e4b.log .*?\|\|", (GC / "gc_run.sh").read_text(), re.M | re.S)[0]
    asked = {p for p in extra if p.replace("-", "_") in used} | {"httpx"}      # fastapi's test client imports it
    assert "fastapi" in asked
    assert not [p for p in asked if not re.search(rf"[\s\"]{p}[\s\">=]", install)]


@pytest.mark.parametrize("asked, gets", [("", "5.18.0"), ("5.27.1", "5.27.1")])
def test_the_box_installs_the_transformers_asked_for(asked, gets):
    text = (GC / "gc_run.sh").read_text()
    install = re.search(r"^pipx logs/pip_e4b.log .*?(?=\|\|)", text, re.M | re.S)[0]
    env = {"PATH": os.environ["PATH"], "GC_E4B_SHA": "b" * 40, "GC_TRANSFORMERS": asked}
    out = subprocess.run(["bash", "-c", "pipx(){ printf '%s\\n' \"$@\"; }\n" + install], env=env, capture_output=True, text=True, check=True).stdout
    assert [x for x in out.splitlines() if x.startswith("transformers")] == [f"transformers=={gets}"]
    assert re.search(r"kernels==\d+\.\d+\.\d+ > \$W/constraints\.txt", text)


@run_for_real
def test_a_file_that_cannot_be_collected_does_not_stop_the_others(tmp_path):
    rc, out, got, log = _run(tmp_path, {"tests/test_a.py": ASKS + "import no_such_module\n", "tests/test_b.py": OK}, base={"tests/test_b.py": OK})
    suite = got["GC_SUITE"][1]
    assert rc == 30 and (suite["passed"], suite["errors"]) == (1, 1), log
    assert got["GC_BASE"][0]["tests"][0]["id"] == "tests.test_a", log


@run_for_real
def test_the_suites_run_with_eight_threads_whatever_the_host_shows(tmp_path):
    rc, out, got, log = _run(tmp_path, {"tests/test_a.py": ASKS + "import os\ndef test_x(): assert os.environ['OMP_NUM_THREADS'] == '8'\n"})
    assert rc == 0 and "threads 8, CPUs shown" in out, log


@run_for_real
def test_what_a_test_records_reaches_the_summary(tmp_path):
    rc, out, got, log = _run(tmp_path, {"tests/test_a.py": ASKS + "def test_x(record_property): record_property('peak', '9.1 GiB')\n"}, base={})
    assert rc == 0 and got["GC_SUITE"][1]["notes"] == {"tests.test_a::test_x": {"peak": "9.1 GiB"}}, log


@run_for_real
def test_a_group_whose_tests_were_all_skipped_has_not_passed(tmp_path):
    rc, out, got, log = _run(tmp_path, {"tests/test_a.py": ASKS + "import pytest\ndef test_x(): pytest.skip('no card')\n"}, base={"tests/test_a.py": OK})
    assert rc == 30 and not got["GC_BASE"], log


@run_for_real
def test_a_group_with_no_time_left_fails_the_contract_and_is_named(tmp_path):
    """The first group uses the time up: the next one is not started, and says so."""
    slow = ASKS + "import time\ndef test_x():\n    with open('../clock', 'w') as f: f.write(str(int(time.time()) + 3300))\n"
    rc, out, got, log = _run(tmp_path, {"tests/test_a.py": slow, "tests/test_b.py": OK}, require="tests.test_a::test_x")
    assert rc == 30 and "SKIPPED e4b2 tests host-limited deadline" in out, log
    assert [(s["suite"], s["ok"]) for s in got["GC_SUITE"]] == [("gnf4", True), ("e4b", True), ("e4b2", False)], log
