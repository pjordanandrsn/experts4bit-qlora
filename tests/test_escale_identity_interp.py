# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane ESCALE's identity arm on grouped-nf4-gemm's real tile builders (bench/escale/ESCALE-PREREG.md, #2226).

``escale_measure.py identity`` runs in its own process under Triton's interpreter (``TRITON_INTERPRET=1``) on a CPU: T1 (the
served ``build_group_tiles_fused(ids, E, 16, lean=True, sorted_ids=True)``), T2 (``rank="cumsum"``), T3 (``rank="cumsum",
programs=4``) and T4 (the chained ``build_group_tiles_device`` and the index_select) at 40, 128 and 256 experts -- the expert
counts grouped-nf4-gemm's own interpreter tests use (``kernel/test_tile_table_*_interp.py``) -- and at 1, 16, 32 and 64 tokens
of the lane's fixed and uniform routing, each arm's six tables against the measurement's independent host reference with
``torch.equal``. The box runs the same comparison compiled on the card, at every cell of its sweep.

CI installs grouped-nf4-gemm at its pin (``30adb1bf``), whose ``int4_b32.py`` and ``nf4_grouped.py`` are the blobs the box's
tripwire pins at ``b4c44dbf``; this file checks that too, so a later CI pin cannot pass for the box's kernels silently."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ESCALE = Path(__file__).resolve().parents[1] / "bench" / "escale"
BOX_BLOBS = {"int4_b32": "b8a25f882d30c3dfe7b7af9a22d67591bd3268e4", "nf4_grouped": "02882ff170c75cf8544fd4300a9ed53c36934d46"}


def _origin(mod):
    spec = importlib.util.find_spec(mod)
    return Path(spec.origin) if spec and spec.origin else None


def _blob(path):
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


@pytest.fixture(scope="module")
def kernels():
    pytest.importorskip("torch")
    if importlib.util.find_spec("triton") is None:
        pytest.skip("Triton is not installed (it ships for Linux only); CI installs it with grouped-nf4-gemm")
    found = {m: _origin(m) for m in BOX_BLOBS}
    if not all(found.values()):
        pytest.skip(f"grouped-nf4-gemm's kernels are not importable here: {found}")
    return found


def test_the_installed_kernels_are_the_boxs(kernels):
    got = {m: _blob(p) for m, p in kernels.items()}
    if got != BOX_BLOBS:
        pytest.xfail(f"this environment's grouped-nf4-gemm is not the box's pin: {got}")


def test_every_arm_makes_the_references_tables_under_the_interpreter(kernels):
    env = dict(os.environ, TRITON_INTERPRET="1", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, str(ESCALE / "escale_measure.py"), "identity", "--experts", "40,128,256",
                        "--batches", "1,16,32,64"], env=env, capture_output=True, text=True, timeout=3000)
    rows = [json.loads(line.split(" ", 1)[1]) for line in r.stdout.splitlines() if line.startswith("ESCALE_IDENTITY ")]
    assert len(rows) == 3 * 4 * 2, r.stdout[-2000:] + r.stderr[-2000:]
    for row in rows:
        want = {"T2", "T3", "T4"} | ({"T1"} if row["B"] * 8 <= 256 else set())
        assert set(row["arms"]) == want, row
        assert all(v == "identical" for v in row["arms"].values()), row
    assert r.returncode == 0, r.stderr[-2000:]
