# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Both of e4b's packages, held file for file against what they are said to be.

    python whole_proof.py PROOF.json                       against the wheels that the package index publishes (bench/tc1/release_proof.py)
    python whole_proof.py PROOF.json '{"PACKAGE": "COMMIT", ...}'          against git's own record of these commits, for a development box

Run with the environment's own Python, right after the install. The gradient check names its packages by this file (whole_train.py). Asked here and
not there, because a server can fail to answer for a while, and a check on the card must not be lost over that. Standard library and git only.

The second form also takes the published packages. So it shows, once they are out, whether they are the commits' own files."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "tc1"))
import release_proof  # noqa: E402

PACKAGES, WAITS = ("experts4bit-qlora", "grouped-nf4-gemm"), (5, 15, 30, 60)
REPOSITORY = "https://github.com/pjordanandrsn/{}"
KERNEL = "kernel/"                                         # where the kernels' flat modules lie in their repository, beside tests and benches that no wheel ships


class Another(Exception):
    """What is installed is not what it should be. That doesn't change by asking again."""


def git(folder, *args):
    return subprocess.run(["git", "-C", str(folder), *args], check=True, capture_output=True, timeout=60, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}).stdout


def recorded(package, commit, repository=REPOSITORY):
    """({path: blob} of a whole commit, its pyproject.toml). Git checks the names down to the commit's own, so the server can't hand out another list."""
    with tempfile.TemporaryDirectory() as folder:
        git(folder, "init", "-q")
        git(folder, "remote", "add", "origin", repository.format(package))
        git(folder, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit)
        rows = [r.split("\t", 1) for r in git(folder, "ls-tree", "-r", "-z", commit).decode().split("\0") if r]
        return {path: head.split()[2] for head, path in rows}, git(folder, "show", f"{commit}:pyproject.toml").decode()


def at_commit(package, commit, recorded=recorded):
    """Every file that this package installed is the commit's own, and no module of the commit is missing."""
    import tomllib
    dist, held = metadata.distribution(package), {}
    tree, project = recorded(package, commit)
    project = tomllib.loads(project)
    url = json.loads(dist.read_text("direct_url.json") or "{}")                                                            # pip writes none for a package from the index
    said = url.get("vcs_info", {}).get("commit_id")
    if said not in (None, commit) or dist.version != project["project"]["version"]:
        raise Another(f"{package}: {dist.version} from {said or 'elsewhere'} is installed, and not {project['project']['version']} at {commit}")
    for name in map(str, dist.files or ()):
        if ".dist-info/" in name or name.startswith("..") or "__pycache__" in name:                                        # written by pip, not by us
            continue
        path, data = KERNEL + name if KERNEL + name in tree else name, Path(dist.locate_file(name)).read_bytes()
        if tree.get(path) != hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest():
            raise Another(f"{package}: the installed {name} is not the file of {commit}")
        held[path] = tree[path]
    folders = {p.split("/")[0] for p in held if "/" in p} - {KERNEL.strip("/")}
    modules = [f"{KERNEL}{m}.py" for m in project["tool"]["setuptools"].get("py-modules", [])] + [p for p in tree if p.endswith(".py") and p.split("/")[0] in folders]
    if not held or (lacking := [p for p in modules if p not in held]):
        raise Another(f"{package}: not installed: {', '.join(lacking) if held else 'any file'}")
    return {"version": dist.version, "commit": commit, "from": "git" if said else "a file or an address" if url else "the index", "files": len(held), "sha256": hashlib.sha256("".join(f"{b} {p}\n" for p, b in sorted(held.items())).encode()).hexdigest()}


def published(package, prove=release_proof.prove):
    """What the index publishes under this version."""
    got = prove(package, metadata.version(package))
    return {k: got[k] for k in ("version", "wheel", "sha256", "files")}


def proven(package, prove, sleep=time.sleep):
    """``prove``'s answer. A server that doesn't answer is asked again; its last word stands."""
    metadata.version(package)                              # not installed: no question for a server
    for wait in (*WAITS, None):
        try:
            return prove(package)
        except Exception as e:                             # also a wheel cut short, which reads as another one
            if wait is None or isinstance(e, Another):
                raise
            print(f"{package}: {type(e).__name__}: {e}. Asked again in {wait} s", flush=True)
            sleep(wait)


if __name__ == "__main__":
    commits = json.loads(sys.argv[2]) if len(sys.argv) > 2 else None
    got = {p: proven(p, (lambda p: at_commit(p, commits[p])) if commits else published) for p in PACKAGES}
    Path(sys.argv[1]).write_text(json.dumps(got, indent=1), encoding="utf-8")
