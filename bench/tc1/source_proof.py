#!/usr/bin/env python3
"""Prove that an installed distribution IS one commit of a git repository, by its files, not by its version.

    python source_proof.py DIST@git+URL@COMMIT [...]        # the pins as pip takes them, without extras

A commit between two releases carries the last release's version, so the version proves nothing. For each pin:

(a) pip's own record (``direct_url.json``) names this url and this commit;
(b) the commit's file list comes from the repository: the 40-hex commit is fetched without its file contents, and git refuses an object
    whose content does not hash to its name, so the list cannot be another commit's. Every file that pip recorded, bar its own (the
    ``.dist-info`` folder, launchers, bytecode), must be in that list under the same path, and its bytes on disk must hash to the blob it
    names. The folders of the installed packages may hold no other file but bytecode. Line endings are not compared, since a checkout
    may change them;
(c) the reverse: each python file the commit holds in an installed package is installed, bar test folders. Both libraries fall back
    quietly when a module of theirs is missing, so a missing one refuses. ``left_out`` lists what (c) allows. Not seen: a whole package, a
    module outside a package or a data file that the project's own packaging leaves out;
(d) every top-level name imports from the proven install, in this interpreter as it stands (``release_proof.check_imports``).

``release_proof.py`` proves a published wheel; its reading of ``RECORD``, of imports and of the bytecode prefix is used from there. One JSON
object per pin, exit 1 with the reason on the first refusal. Needs ``git`` and the network; no package code runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from importlib import metadata

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import release_proof as R  # noqa: E402

#: for one git command. Two fetches that hang for each of four commits, and their waits, still end before the runner's 1,200 s
TIMEOUT_S = 120
#: seconds to wait before each new try of the one step that needs the network. A commit's file list cannot change between two tries
RETRY_AFTER_S = (5, 30)
#: where a repository keeps a module that installs at the top level: at its root, or (grouped-nf4-gemm) in ``kernel/``
MODULE_DIRS = ("", "kernel/")
PIN = re.compile(r"([A-Za-z0-9._-]+)@git\+(\S+)@([0-9a-f]{40})")


class SourceProofError(Exception):
    def __init__(self, message, first_diff=None):
        super().__init__(message)
        self.first_diff = first_diff


def blob_id(data):
    """git's name for a file of these bytes."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def is_blob(path, want):
    with open(path, "rb") as fh:
        data = fh.read()
    return blob_id(data) == want or b"\r\n" in data and blob_id(data.replace(b"\r\n", b"\n")) == want


def commit_files(url, commit):
    """{path: blob id} of one commit. Only its file list is fetched."""
    with tempfile.TemporaryDirectory(prefix="source-proof-") as tmp:
        def git(*args):
            p = subprocess.run(["git", "-C", tmp, *args], capture_output=True, timeout=TIMEOUT_S, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
            if p.returncode:
                raise SourceProofError(f"git {args[0]} of {url} at {commit} failed: {p.stderr.decode(errors='replace').strip()[-200:]}")
            return p.stdout
        git("init", "-q", "--bare")
        for wait in (*RETRY_AFTER_S, None):
            try:
                git("fetch", "-q", "--depth", "1", "--filter=blob:none", url, commit)
                break
            except (SourceProofError, subprocess.TimeoutExpired):
                if wait is None:
                    raise
                time.sleep(wait)
        if git("rev-parse", commit + "^{commit}").decode().strip() != commit:
            raise SourceProofError(f"{commit} is not a commit of {url}")
        out = {}
        for row in git("ls-tree", "-r", "-z", commit).decode("utf-8", "surrogateescape").split("\0"):
            if row:
                head, path = row.split("\t", 1)
                if head.split()[1] == "blob":
                    out[path] = head.split()[2]
    return out


def strays(folder, package, known):
    """Files below ``folder/package`` that are not in ``known``, bar bytecode: python would import one that pip never recorded."""
    out = []
    for at, dirs, files in os.walk(os.path.join(folder, package)):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        out += [p for f in files for p in [os.path.relpath(os.path.join(at, f), folder).replace(os.sep, "/")] if p not in known]
    return sorted(out)


def in_tests(path):
    parts = path.split("/")
    return "tests" in parts[:-1] or parts[-1].startswith("test_") or parts[-1] == "conftest.py"


def prove(dist_name, url, commit, files_of=commit_files, distribution=metadata.distribution, find_spec=None):
    """The proof that the installed ``dist_name`` is ``commit`` of ``url``, or :class:`SourceProofError`."""
    try:
        dist = distribution(dist_name)
    except metadata.PackageNotFoundError:
        raise SourceProofError(f"{dist_name} is not installed") from None
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    vcs = origin.get("vcs_info") or {}
    if (origin.get("url"), vcs.get("vcs"), vcs.get("commit_id")) != (url, "git", commit):
        raise SourceProofError(f"{dist_name} was installed from {origin.get('url')} at {vcs.get('commit_id')}, not from {url} at {commit}")
    tree, record = files_of(url, commit), dist.read_text("RECORD")
    if record is None:
        raise SourceProofError(f"{dist_name} has no installed RECORD")
    launchers, proven, sources = R.launcher_names(dist), {}, set()
    for p in R._record_paths(record):
        if R.generated_by_pip(p, launchers) or p.split("/")[0].endswith(".dist-info"):
            continue
        source = next((d + p for d in MODULE_DIRS if d + p in tree and (not d or "/" not in p)), None)
        if source is None:
            raise SourceProofError(f"{dist_name}: {p} is installed but not in the commit", p)
        f = dist.locate_file(p)
        if not os.path.isfile(f):
            raise SourceProofError(f"{dist_name}: {p} is recorded but not on disk", p)
        if not is_blob(f, tree[source]):
            raise SourceProofError(f"{dist_name}: {p} differs from the commit's", p)
        proven[p] = tree[source]
        sources.add(source)
    if not any(p.endswith(".py") for p in proven):
        raise SourceProofError(f"{dist_name} installed no python file")
    packages = {p.split("/")[0] for p in proven if p.count("/") and p.endswith(".py")}
    extra = [p for name in sorted(packages) for p in strays(str(dist.locate_file("")), name, proven)]
    if extra:
        raise SourceProofError(f"{dist_name}: {extra[0]} is on disk but pip did not install it ({len(extra)} such files)", extra[0])
    absent = sorted(p for p in tree if p.endswith(".py") and p.split("/")[0] in packages and p.count("/") and p not in sources)
    missing = [p for p in absent if not in_tests(p)]
    if missing:
        raise SourceProofError(f"{dist_name}: the commit's {missing[0]} is not installed ({len(missing)} such files)", missing[0])
    try:
        imports = R.check_imports(dist_name, dist, proven, **({"find_spec": find_spec} if find_spec else {}))
    except R.ReleaseProofError as e:
        raise SourceProofError(str(e), e.first_diff) from None
    return {"dist": dist_name, "version": dist.version, "url": url, "commit": commit, "files": len(proven), "source": "SOURCE equal", "source_equal": True,
            "first_diff": None, "left_out": absent, "imports": imports, "pycache_prefix": sys.pycache_prefix,
            "pycache_fresh": bool(sys.pycache_prefix) and os.environ.get(R.FRESH_MARK) == sys.pycache_prefix}


def main(argv):
    pins = [PIN.fullmatch(a) for a in argv]
    if not pins or None in pins:
        print("usage: python source_proof.py DIST@git+URL@COMMIT [...]", file=sys.stderr)
        return 2
    for m in pins:
        try:
            print(json.dumps(prove(*m.groups()), sort_keys=True))
        except (SourceProofError, OSError, ValueError, subprocess.TimeoutExpired) as e:
            print(f"refused: {e}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
