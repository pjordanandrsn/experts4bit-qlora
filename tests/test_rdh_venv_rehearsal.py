# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RDH's venv builder rehearsed against PUBLISHED wheels (bench/rdh/rdh_venv.sh; RDH-PREREG.md, "Before any box").

It installs experts4bit-qlora 0.58.1 and grouped-nf4-gemm 0.51.0 from PyPI into a fresh ``--system-site-packages`` venv
over the running python, exactly as the box does, and requires the provenance check, the release proof at the
registered digests and the tripwire to pass; then it requires the builder to refuse a wrong digest and a venv that
already holds experts4bit-qlora. It needs the network and Linux, so it runs only with ``RDH_VENV_REHEARSAL=1`` (the kit's
author ran it in a Linux Python 3.11 container before the box); everywhere else it reports SKIPPED."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RDH = REPO / "bench" / "rdh"
OLD_SHA = "325fd8727b8191c8e53e45d0bc322720a090d2c5a780fa2f34e7681a9760000a"

pytestmark = pytest.mark.skipif(os.environ.get("RDH_VENV_REHEARSAL") != "1" or not sys.platform.startswith("linux"),
                                reason="needs the network and Linux: set RDH_VENV_REHEARSAL=1")


def _env(w):
    torch = pytest.importorskip("torch")
    pc = w / "pycache-rehearsal"
    pc.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "RDH_", "PYTHONPATH"))}
    env.update({"W": str(w), "RDH_TORCH_PIN": torch.__version__.split("+")[0], "RDH_TORCH_WANT": torch.__version__,
                "PYTHONPYCACHEPREFIX": str(pc), "RELEASE_PROOF_FRESH_PYCACHE": str(pc)})
    return env


def _venv(w, tag):
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(w / f"venv-{tag}")], check=True)


def _build(w, env, tag, ver, sha):
    return subprocess.run(["bash", str(RDH / "rdh_venv.sh"), tag, ver, sha], env=env, capture_output=True, text=True,
                          timeout=1800, check=False)


def test_the_old_release_installs_and_proves_and_the_builder_refuses_what_it_should(tmp_path):
    for f in ("provenance.py", "release_proof.py"):
        shutil.copy(RDH / f, tmp_path / f)
    env = _env(tmp_path)
    r = _build(tmp_path, env, "A", "0.58.1", OLD_SHA)
    assert r.returncode == 9 and "is not a venv" in r.stdout, (r.stdout, r.stderr)     # the caller creates the venv
    _venv(tmp_path, "A")
    r = _build(tmp_path, env, "A", "0.58.1", OLD_SHA)
    assert r.returncode == 0, (r.stdout, r.stderr)
    rows = [json.loads(x) for x in (tmp_path / "release_proof_A_pre.jsonl").read_text().splitlines() if x.strip()]
    assert {x["dist"]: x["sha256"] for x in rows}["experts4bit-qlora"] == OLD_SHA
    assert all(x["record_equal"] is True and x["pycache_fresh"] is True for x in rows)
    assert '"moe_group": false' in r.stdout and "RDH_TRIPWIRE" in r.stdout
    r = _build(tmp_path, env, "A", "0.58.1", OLD_SHA)
    assert r.returncode == 9 and "already holds" in r.stdout, (r.stdout, r.stderr)
    _venv(tmp_path, "N")
    r = _build(tmp_path, env, "N", "0.58.1", "0" * 64)
    assert r.returncode == 9 and "the digests or the bytecode" in r.stdout, (r.stdout, r.stderr)
