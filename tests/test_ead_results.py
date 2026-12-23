# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""EAD's published reading recomputes from its receipts (bench/ead/receipts/), and the page states no other numbers."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.ead import ead_reduce as R

EAD = Path(R.__file__).parent
BOX = EAD / "receipts" / "ead-h100-1-r1"
PAGE = EAD / "RESULTS-ead.md"


def difference_rows(doc):
    """One row for each comparison with one adapter per expert: each replicate, the mean, its standard error."""
    out = []
    for q in R.QUESTIONS:
        for d in ("none", q):
            v = doc["answers"][q].get(f"{d}_minus_own")
            if v:
                each = [f"{x:+.4f}" for x in v["each"]] + ["not run"] * (len(R.SEEDS) - len(v["each"]))
                row = f"| {d} | {doc['answers'][q][d]['size']} | {' | '.join(each)} | {v['mean']:+.4f} | {v['se']:.4f} |"
                out += [row] if row not in out else []
    return out


def run_rows(doc):
    """One row for each run: its losses, its best step, and what it cost."""
    order = {d: i for i, d in enumerate(R.DESIGNS)}
    out = []
    for job in sorted(doc["runs"], key=lambda j: (order[R.parse(j)[0]], R.parse(j)[2], R.parse(j)[1])):
        r, (design, size, rep) = doc["runs"][job], R.parse(job)
        test = "not scored" if r["test"] is None else f"{r['test']:.4f}"
        out.append(f"| {design} | {size} | {rep} | {r['choose']:.4f} | {test} | {r['step']} | {r['peak_gb']:.1f} | {r['adapter_mb']:.1f} | {r['wall_s']:.0f} |")
    return out


def _close(got, want):
    if isinstance(want, dict):
        assert got.keys() == want.keys()
        for k in want:
            _close(got[k], want[k])
    elif isinstance(want, list):
        assert len(got) == len(want)
        for g, w in zip(got, want, strict=True):
            _close(g, w)
    else:
        assert got == (pytest.approx(want, abs=1e-12) if isinstance(want, float) else want)


def test_the_digests_are_the_files():
    sums = dict(reversed(x.split("  ")) for x in (BOX / "SHA256SUMS").read_text().splitlines())
    here = {p.relative_to(BOX).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in BOX.rglob("*") if p.is_file()}
    for name in ("README.md", "SHA256SUMS"):
        here.pop(name)
    assert here and sums == here


def test_the_verdict_recomputes():
    want = json.loads((BOX / "verdict.json").read_text())
    _close(json.loads(json.dumps(R.reduce_dir(BOX))), want)


def test_the_box_ran_the_registered_commit():
    launch, record = (json.loads((BOX / n).read_text()) for n in ("launch.json", "registration.json"))
    prereg = EAD / "EAD-PREREG.md"
    assert launch["head"] == record["commit"] and launch["tree"] == record["package_tree"] == R.PINS["tree"]
    assert record["blob_sha256"] == hashlib.sha256(prereg.read_bytes()).hexdigest()


def test_the_page_states_the_receipts():
    doc, page = json.loads((BOX / "verdict.json").read_text()), PAGE.read_text()
    rows = difference_rows(doc) + run_rows(doc)
    assert rows and [r for r in rows if r not in page] == []
    assert page.count("\n| own |") + page.count("\n| small |") + page.count("\n| fixed |") + page.count("\n| none |") == len(rows)
    for q, a in doc["answers"].items():
        assert f"**{q}: {a['verdict']}**" in page
    control, stop = doc["answers"]["small"]["none_minus_own"], doc["stop"]
    assert f"\n{control['mean'] - R.SES * control['se']:.4f}. So" in page and f"{stop['need_s']:,.0f} s and {stop['left_s']:,.0f} s" in page
