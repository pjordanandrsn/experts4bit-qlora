# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane FRL's copied files (bench/frl/routes/, bench/frl/steps/, FRL-PREREG.md "The kit: copied, changed only as
listed"): each copy's sha256 is pinned here and in bench/frl/SOURCES.md, beside its source commit and the source's git
blob id. An unchanged copy hashes to its source blob; a changed one differs from its source only in hunks whose first
line carries ``# FRL change:``, which this file checks where git holds the source commits. Both box scripts' model
download is RLG Amendment 1's block (bench/rlg/rlg_run.sh), its code lines with FRL's names and nothing else."""
import difflib
import hashlib
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FRL = REPO / "bench" / "frl"

RFM_A4, HTG_A13 = "5ee72469f5f94e7d59104c691a608c377beed833", "ac6ad7b2a3a1bb66c74de1539e3097e4b7876c1e"
# copy (under bench/frl/) -> (source path, source commit, source blob, copy sha256, changed)
COPIES = {
    "routes/rfm_measure.py": ("bench/rfm/rfm_measure.py", RFM_A4, "a710958716b0780d0870cf70e915bfec1df8226a",
                              "f3a3609aeebb651039d0aaf59056cbac1defda01c0e160dcf631acd8afb247cc", True),
    "routes/rfm_family.py": ("bench/rfm/rfm_family.py", RFM_A4, "14e08d49aa774af0a126f47f3f02de456706fdf7",
                             "0be141e87016fe06500d998d76e7a72a656275b798ced104bcb1034f5cc20b67", False),
    "routes/family-mixtral/rfm_family.env": ("bench/rfm/family-mixtral/rfm_family.env", RFM_A4,
                                             "d64aa26d168019d2bef01075ef35426c96ffb999",
                                             "54cba9df667e7dbd6c4f9a03788bd6d539660d44e1209345b149d0094fbebfaa", False),
    "routes/family-olmoe/rfm_family.env": ("bench/rfm/family-olmoe/rfm_family.env", RFM_A4,
                                           "5239e113275c3bbd6123804f9fd56ce89dd3d65b",
                                           "ad8e21cd5228b35ea8f88fb4db68bc7cd9fda85c22b119dea6ca06c6621b4527", False),
    "routes/family-qwen36/rfm_family.env": ("bench/rfm/family-qwen36/rfm_family.env", RFM_A4,
                                            "aec9e7f5a7bd4e01ce3c603d118c641cbde28293",
                                            "23fe1519419482c160e8731ee2072c3b05c54d7243a40f9efc94df4e9526962a", False),
    "steps/htg_measure.py": ("bench/htg/htg_measure.py", HTG_A13, "02e3dbc2235a36e1597d7abe347644d4e4cfa5bd",
                             "b4d9f8c91f339b55db125dfc3e635a787519c5f3883164095d958d35eeb8e5ea", True),
    "steps/htg_family.py": ("bench/htg/htg_family.py", HTG_A13, "8ef74f19c0926250bd07867bb5ab6aa073f75a77",
                            "6ca196afb6b884ecd070a25c71693fa565acc1969ec5310bd5e52880d134b003", False),
    "steps/family-mixtral/htg_family.env": ("bench/htg/family-mixtral/htg_family.env", HTG_A13,
                                            "58fd6a89a8c54c49ffd38824d77651537cf9da5f",
                                            "28a2c9fe90316d3d41bc21a5eab133bf81a4fee917633148af5411c3e43e4bfe", False),
}
MARK = "# FRL change:"
RUNNERS = ("frl_run_routes.sh", "frl_run_steps.sh")
RLG_START = "# ---- the model download (RLG Amendment 1, #2211)"
FRL_START = "# ---- the model download: RLG Amendment 1's block (bench/rlg/rlg_run.sh, #2211) with FRL's names"
END = "# ---- end of the model download ----"


def _blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _git_source(path, commit):
    """The source file at its commit, or None where this clone does not hold the commit."""
    try:
        done = subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:{path}"], capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def test_the_copies_are_exactly_the_listed_files():
    found = sorted(str(p.relative_to(FRL)).replace("\\", "/") for sub in ("routes", "steps")
                   for p in (FRL / sub).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    assert found == sorted(COPIES)


@pytest.mark.parametrize("copy", sorted(COPIES))
def test_each_copy_is_pinned(copy):
    data = (FRL / copy).read_bytes()
    _src, _commit, blob, sha, changed = COPIES[copy]
    assert hashlib.sha256(data).hexdigest() == sha, f"{copy} is not the pinned copy"
    assert b"\r" not in data
    if not changed:
        assert _blob(data) == blob, f"{copy} is unchanged from its source, so it is the source's blob"
    else:
        assert _blob(data) != blob


def test_the_reducer_binds_each_process_to_these_pins():
    """A process records the sha256 of the copies it ran; the reducer VOIDs one that is not the pinned copy."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("frl_reduce", FRL / "frl_reduce.py")
    fr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fr)
    pinned = {Path(copy).name: row[3] for copy, row in COPIES.items() if not copy.endswith(".env")}
    assert fr.COPY_SHA256 == pinned
    envs = {(Path(copy).name, Path(copy).parent.name.removeprefix("family-")): row[3]
            for copy, row in COPIES.items() if copy.endswith(".env")}
    assert fr.FAMILY_ENV_SHA256 == envs


@pytest.mark.parametrize("copy", sorted(COPIES))
def test_sources_md_lists_each_copy_with_its_commit_blob_and_sha256(copy):
    text = (FRL / "SOURCES.md").read_text()
    src, commit, blob, sha, changed = COPIES[copy]
    rows = [line for line in text.splitlines() if line.startswith(f"| `bench/frl/{copy}` |")]
    assert len(rows) == 1, copy
    for word in (f"`{src}`", f"`{commit[:8]}`", f"`{blob}`", f"`{sha}`", "changed" if changed else "unchanged"):
        assert word in rows[0], (copy, word)


@pytest.mark.parametrize("copy", sorted(COPIES))
def test_a_copy_differs_from_its_source_only_in_marked_hunks(copy):
    src, commit, blob, _sha, changed = COPIES[copy]
    source = _git_source(src, commit)
    if source is None:
        pytest.skip(f"this clone does not hold {commit[:8]} (fetch registration/rfm-a4 and registration/htg-a13)")
    assert _blob(source) == blob, "the source blob SOURCES.md names"
    old, new = source.decode().splitlines(), (FRL / copy).read_text().splitlines()
    hunks = [op for op in difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes() if op[0] != "equal"]
    assert bool(hunks) == changed
    for tag, i1, i2, j1, j2 in hunks:
        assert tag in ("replace", "insert"), f"{copy}: lines {i1 + 1}-{i2} removed without a marked replacement"
        assert MARK in new[j1], f"{copy}: the change at line {j1 + 1} is not marked: {new[j1]!r}"


def _download_code(text, start):
    assert text.count(start) == 1 and text.count(END) == 1, start
    region = text.split(start, 1)[1].split("\n", 1)[1].split(END, 1)[0]
    return [line for line in region.splitlines() if not line.startswith("#")]


@pytest.mark.parametrize("runner", RUNNERS)
def test_the_download_is_rlg_amendment_1s_block_with_frls_names(runner):
    rlg = _download_code((REPO / "bench" / "rlg" / "rlg_run.sh").read_text(), RLG_START)
    want = [re.sub(r"rlg fetch:", "frl fetch:",
                   re.sub(r"qwen3:", "$TAG:", re.sub(r"logs/fetch_qwen3\.log", '"logs/fetch_$TAG.log"', line)))
            for line in rlg]
    got = _download_code((FRL / runner).read_text(), FRL_START)
    assert got == want
    assert any('"brotli>=1.2.0"' in line for line in got) and any("for attempt in (1, 2, 3):" in line for line in got)
    assert any("time.sleep(30)" in line for line in got) and any("alarm 3600" in line for line in got)


@pytest.mark.parametrize("runner", RUNNERS)
def test_the_runners_are_executable_and_lf_only(runner):
    data = (FRL / runner).read_bytes()
    assert b"\r" not in data and data.startswith(b"#!/bin/bash\n")
    done = subprocess.run(["git", "-C", str(REPO), "ls-tree", "HEAD", f"bench/frl/{runner}"], capture_output=True,
                          text=True)
    if done.returncode != 0 or not done.stdout:
        pytest.skip("not a git checkout of this tree")
    assert done.stdout.startswith("100755 "), done.stdout
