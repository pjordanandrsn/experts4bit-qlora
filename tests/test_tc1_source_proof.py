"""bench/tc1/source_proof.py: an installed package is one commit of its repository, by its files.

A tiny package of our own stands in: laid out by hand for each fault, and once installed by pip from a local git repository. No network.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import pytest

TC1 = Path(__file__).resolve().parents[1] / "bench" / "tc1"
spec = importlib.util.spec_from_file_location("source_proof", TC1 / "source_proof.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

URL, SHA = "https://example.invalid/tiny", "ab" * 20
COMMIT = {"tiny/__init__.py": b"x = 1\n", "tiny/deep/__init__.py": b"", "tiny/deep/kernel.py": b"y = 2\n", "tiny/data.json": b"{}\n", "tiny/tests/test_a.py": b"assert 1\n",
          "kernel/tiny_ops.py": b"z = 3\n", "setup.py": b"raise SystemExit\n", "README.md": b"tiny\n"}
INSTALLED = {"tiny/__init__.py": b"x = 1\n", "tiny/deep/__init__.py": b"", "tiny/deep/kernel.py": b"y = 2\n", "tiny/data.json": b"{}\n", "tiny_ops.py": b"z = 3\n"}
ORIGIN = {"url": URL, "vcs_info": {"vcs": "git", "commit_id": SHA}}


def lay_out(root, files, *, origin=ORIGIN, unrecorded=()):
    info = root / "tiny-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: tiny\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text("[console_scripts]\ntiny = tiny:main\n")
    if origin is not None:
        (info / "direct_url.json").write_text(json.dumps(origin))
    for p, data in files.items():
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_bytes(data)
    rows = [p for p in files if p not in unrecorded] + ["../../../bin/tiny", "tiny/__pycache__/__init__.cpython-311.pyc", "tiny-1.0.dist-info/METADATA", "tiny-1.0.dist-info/RECORD"]
    (info / "RECORD").write_text("".join(f"{p},,\n" for p in rows))
    return metadata.PathDistribution(info)


def prove(root, files=INSTALLED, commit=COMMIT, **kw):
    dist = lay_out(root, files, **kw)

    def find(name):
        d, f = root / name, root / f"{name}.py"
        return SimpleNamespace(origin=str(d / "__init__.py") if d.is_dir() else str(f), submodule_search_locations=[str(d)] if d.is_dir() else None)
    return S.prove("tiny", URL, SHA, files_of=lambda url, sha: {p: S.blob_id(b) for p, b in commit.items()}, distribution=lambda _: dist, find_spec=find)


def test_a_true_install_is_proven_and_the_record_says_what_was_left_out(tmp_path):
    r = prove(tmp_path)
    assert (r["source"], r["source_equal"], r["first_diff"], r["files"]) == ("SOURCE equal", True, None, 5)
    assert (r["dist"], r["version"], r["url"], r["commit"]) == ("tiny", "1.0", URL, SHA) and sorted(r["imports"]) == ["tiny", "tiny_ops"]
    assert r["left_out"] == ["tiny/tests/test_a.py"]


def test_the_name_of_a_file_is_gits_own(tmp_path):
    (tmp_path / "f").write_bytes(b"hello\n")
    assert S.blob_id(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a" and S.is_blob(tmp_path / "f", S.blob_id(b"hello\n"))
    (tmp_path / "f").write_bytes(b"hello\r\n")
    assert S.is_blob(tmp_path / "f", S.blob_id(b"hello\n")) and not S.is_blob(tmp_path / "f", S.blob_id(b"hallo\n"))


def _without(files, *names):
    return {p: b for p, b in files.items() if p not in names}


@pytest.mark.parametrize("files, commit, kw, want, first", [
    ({**INSTALLED, "tiny/deep/kernel.py": b"y = 3\n"}, COMMIT, {}, "tiny/deep/kernel.py differs from the commit's", "tiny/deep/kernel.py"),
    ({**INSTALLED, "tiny/data.json": b"[]\n"}, COMMIT, {}, "tiny/data.json differs from the commit's", "tiny/data.json"),
    ({**INSTALLED, "tiny_ops.py": b"z = 4\n"}, COMMIT, {}, "tiny_ops.py differs from the commit's", "tiny_ops.py"),
    ({**INSTALLED, "tiny/extra.py": b""}, COMMIT, {}, "tiny/extra.py is installed but not in the commit", "tiny/extra.py"),
    ({**INSTALLED, "tiny/_c.cpython-311-x86_64-linux-gnu.so": b"\0"}, COMMIT, {}, "is installed but not in the commit", "tiny/_c.cpython-311-x86_64-linux-gnu.so"),
    ({**INSTALLED, "tiny.pth": b"import os\n"}, COMMIT, {}, "tiny.pth is installed but not in the commit", "tiny.pth"),
    ({**INSTALLED, "tiny/web/page.js": b"//"}, COMMIT, {}, "tiny/web/page.js is installed but not in the commit", "tiny/web/page.js"),
    (_without(INSTALLED, "tiny/deep/kernel.py"), COMMIT, {}, "the commit's tiny/deep/kernel.py is not installed (1 such files)", "tiny/deep/kernel.py"),
    ({"tiny/data.json": b"{}\n"}, COMMIT, {}, "installed no python file", None),
    (INSTALLED, COMMIT, {"origin": None}, "was installed from None at None", None),
    (INSTALLED, COMMIT, {"origin": {**ORIGIN, "vcs_info": {"vcs": "git", "commit_id": "cd" * 20}}}, "at " + "cd" * 20 + ", not from", None),
    (INSTALLED, COMMIT, {"origin": {**ORIGIN, "url": URL + "-fork"}}, "installed from " + URL + "-fork", None),
    (INSTALLED, COMMIT, {"origin": {"url": URL, "dir_info": {"editable": True}}}, "at None, not from", None)])
def test_every_other_install_is_refused(tmp_path, files, commit, kw, want, first):
    with pytest.raises(S.SourceProofError) as e:
        prove(tmp_path, files, commit, **kw)
    assert want in str(e.value) and e.value.first_diff == first


def test_a_recorded_file_that_is_gone_and_a_package_from_elsewhere_are_refused(tmp_path):
    dist = lay_out(tmp_path / "a", INSTALLED)
    (tmp_path / "a" / "tiny" / "data.json").unlink()
    tree = {p: S.blob_id(b) for p, b in COMMIT.items()}
    with pytest.raises(S.SourceProofError, match="recorded but not on disk"):
        S.prove("tiny", URL, SHA, files_of=lambda *a: tree, distribution=lambda _: dist)
    dist = lay_out(tmp_path / "b", INSTALLED)
    with pytest.raises(S.SourceProofError, match="imports from .*elsewhere"):
        S.prove("tiny", URL, SHA, files_of=lambda *a: tree, distribution=lambda _: dist,
                find_spec=lambda name: SimpleNamespace(origin=str(tmp_path / "elsewhere.py"), submodule_search_locations=None))


def test_a_file_on_disk_that_pip_did_not_record_is_refused_and_bytecode_is_not(tmp_path):
    (tmp_path / "tiny" / "deep" / "__pycache__").mkdir(parents=True)
    (tmp_path / "tiny" / "deep" / "__pycache__" / "kernel.cpython-311.pyc").write_bytes(b"\0")
    assert prove(tmp_path)["files"] == 5
    for i, name in enumerate(("tiny/late.py", "tiny/deep/_fast.so", "tiny/new/__init__.py")):
        with pytest.raises(S.SourceProofError) as e:
            prove(tmp_path / str(i), {**INSTALLED, name: b""}, unrecorded=(name,))
        assert e.value.first_diff == name and "is on disk but pip did not install it (1 such files)" in str(e.value)


def test_a_fetch_that_fails_is_tried_again_and_no_more_than_that(tmp_path, monkeypatch):
    calls, waits, real = [], [], subprocess.run

    def run(cmd, **kw):
        if "fetch" not in cmd:
            return real(cmd, **kw)
        calls.append(cmd)
        if len(calls) == 2:
            raise subprocess.TimeoutExpired(cmd, 1)
        return SimpleNamespace(returncode=128, stdout=b"", stderr=b"fatal: unable to access")
    monkeypatch.setattr(S.subprocess, "run", run)
    monkeypatch.setattr(S.time, "sleep", waits.append)
    with pytest.raises(S.SourceProofError, match="git fetch of .* failed: fatal: unable to access"):
        S.commit_files(URL, SHA)
    assert len(calls) == 3 and waits == list(S.RETRY_AFTER_S)
    assert 4 * (2 * S.TIMEOUT_S + sum(S.RETRY_AFTER_S)) < 1200 and 3 * S.TIMEOUT_S + sum(S.RETRY_AFTER_S) < 1200       # the runner's own limit for all four commits


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    """A real repository of two commits, and pip's own install of the first."""
    pytest.importorskip("setuptools")
    root = tmp_path_factory.mktemp("git")
    repo, site = root / "repo", root / "site"
    for p, data in COMMIT.items():
        (repo / p).parent.mkdir(parents=True, exist_ok=True)
        (repo / p).write_bytes(data)
    (repo / "setup.py").unlink()
    (repo / "pyproject.toml").write_text('[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n[project]\nname = "tiny"\nversion = "1.0"\n'
                                         '[tool.setuptools]\npackages = ["tiny", "tiny.deep"]\npy-modules = ["tiny_ops"]\n'
                                         '[tool.setuptools.package-data]\ntiny = ["data.json"]\n')
    (repo / "kernel" / "tiny_ops.py").rename(repo / "tiny_ops.py")            # setuptools takes a top-level module from the root
    _git(repo, "init", "-q")
    _git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    _git(repo, "config", "uploadpack.allowFilter", "true")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "one")
    first = _git(repo, "rev-parse", "HEAD")
    (repo / "tiny" / "deep" / "kernel.py").write_text("y = 5\n")
    _git(repo, "commit", "-q", "-am", "two")
    url = f"file://{repo}"
    p = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--no-build-isolation", "--target", str(site), f"tiny@git+{url}@{first}"],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    return SimpleNamespace(repo=repo, site=site, url=url, first=first, second=_git(repo, "rev-parse", "HEAD"))


def _run(i, *pins):
    return subprocess.run([sys.executable, str(TC1 / "source_proof.py"), *pins], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(i.site)})


def test_pips_own_install_of_a_commit_is_proven_against_the_repository(installed):
    p = _run(installed, f"tiny@git+{installed.url}@{installed.first}")
    assert p.returncode == 0, p.stderr
    r = json.loads(p.stdout)
    assert (r["source"], r["commit"], r["files"], r["left_out"]) == ("SOURCE equal", installed.first, 5, ["tiny/tests/test_a.py"])


def test_the_command_refuses_the_next_commit_a_commit_that_is_not_there_and_a_changed_file(installed):
    p = _run(installed, f"tiny@git+{installed.url}@{installed.second}")
    assert p.returncode == 1 and p.stderr.startswith("refused: tiny was installed from") and p.stdout == ""
    with pytest.raises(S.SourceProofError, match="git fetch of .* failed"):
        S.commit_files(installed.url, "cd" * 20)
    assert S.commit_files(installed.url, installed.second)["tiny/deep/kernel.py"] == S.blob_id(b"y = 5\n")
    kernel = installed.site / "tiny" / "deep" / "kernel.py"
    kernel.write_text("y = 5\n")
    try:
        p = _run(installed, f"tiny@git+{installed.url}@{installed.first}")
        assert p.returncode == 1 and "tiny/deep/kernel.py differs from the commit's" in p.stderr
    finally:
        kernel.write_text("y = 2\n")


@pytest.mark.parametrize("args", [[], ["tiny==1.0"], ["tiny@git+https://x/y@main"], ["tiny@git+https://x/y@" + "ab" * 19], [f"tiny[extra]@git+{URL}@{SHA}"]])
def test_a_pin_that_is_not_a_whole_commit_is_a_usage_error(args):
    p = subprocess.run([sys.executable, str(TC1 / "source_proof.py"), *args], capture_output=True, text=True)
    assert p.returncode == 2 and p.stderr.startswith("usage:")
