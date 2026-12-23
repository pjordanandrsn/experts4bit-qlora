# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""SAPI's published reading recomputes from its receipts (bench/sapi/receipts/sapi-h100-1)."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.sapi import sapi_reduce as R

SAPI = Path(R.__file__).parent
BOX = SAPI / "receipts" / "sapi-h100-1"


@pytest.fixture
def evidence(tmp_path):
    (tmp_path / "passes").mkdir()
    for p in [*BOX.glob("*.json"), *BOX.glob("passes/*.json.gz")]:
        data = p.read_bytes()
        name = p.relative_to(BOX).as_posix()
        (tmp_path / name.removesuffix(".gz")).write_bytes(gzip.decompress(data) if name.endswith(".gz") else data)
    return tmp_path


def test_the_digests_are_the_files():
    sums = dict(reversed(x.split("  ")) for x in (BOX / "SHA256SUMS").read_text().splitlines())
    store = dict(reversed(x.split("  ")) for x in (BOX / "STORE-ONLY.sha256").read_text().splitlines())
    here = {p.relative_to(BOX).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in BOX.rglob("*") if p.is_file()}
    for name in ("README.md", "SHA256SUMS", "STORE-ONLY.sha256"):
        here.pop(name)
    assert len(here) == 15 and sums == {**here, **store}


def _close(got, want):
    if isinstance(want, dict):
        assert got.keys() == want.keys()
        for k in want:
            _close(got[k], want[k])
    else:
        assert got == (pytest.approx(want, abs=1e-12) if isinstance(want, float) else want)


def test_the_verdict_recomputes(evidence):
    want = json.loads((evidence / "verdict.json").read_text())
    assert want["verdict"] == "STOP_NO_GAIN"
    (evidence / "verdict.json").unlink()
    _close(json.loads(json.dumps(R.reduce_dir(evidence))), want)


def test_the_page_states_the_counts(evidence):
    page = (SAPI / "RESULTS-sapi.md").read_text()
    for p in (evidence / "passes").glob("*.json"):
        n = sum(r["ok"] for r in json.loads(p.read_text())["rows"])
        assert p.name.startswith("repeat") or f"{n} (" in page, p.name
    won = {}
    for t in ("sql", "api"):
        a, b = (json.loads((evidence / "passes" / f"{f}-{t}.json").read_text())["rows"] for f in (f"{t}-raw", "base-chat"))
        d = [x["ok"] - y["ok"] for x, y in zip(a, b)]
        won[t] = (d.count(1), d.count(-1))
    assert won == {"sql": (62, 42), "api": (67, 56)}
