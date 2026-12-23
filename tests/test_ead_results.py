# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""EAD's published reading recomputes from its receipts (bench/ead/receipts/), and the page states no other numbers."""

import hashlib
import json
import sys
from pathlib import Path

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


def size_rows(doc):
    """One row for each design: what it trains, stores and holds in memory, at the first step size."""
    runs = [(d, doc["runs"].get(R.name(d, R.GRID[0], 1))) for d in ("own", "small", "none")]
    return [f"| {d} | {R.trained_parameters(d):,} | {r['adapter_mb']:.1f} | {r['peak_gb']:.1f} |" for d, r in runs]


def test_the_digests_are_the_files():
    sums = dict(reversed(x.split("  ")) for x in (BOX / "SHA256SUMS").read_text().splitlines())
    here = {p.relative_to(BOX).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in BOX.rglob("*") if p.is_file()}
    for name in ("README.md", "SHA256SUMS"):
        here.pop(name)
    assert here and sums == here


def test_the_verdict_recomputes_byte_for_byte():
    again = json.dumps(R.reduce_dir(BOX), sort_keys=True, indent=1, allow_nan=False) + "\n"     # as ead_run.write does
    assert again.encode() == (BOX / "verdict.json").read_bytes()


def test_the_box_ran_the_registered_commit():
    launch, record = (json.loads((BOX / n).read_text()) for n in ("launch.json", "registration.json"))
    prereg = EAD / "EAD-PREREG.md"
    assert launch["head"] == record["commit"] and launch["tree"] == record["package_tree"] == R.PINS["tree"]
    assert record["blob_sha256"] == hashlib.sha256(prereg.read_bytes()).hexdigest()


def test_the_page_states_the_receipts():
    doc, page = json.loads((BOX / "verdict.json").read_text()), PAGE.read_text()
    rows = difference_rows(doc) + size_rows(doc) + run_rows(doc)
    assert rows and [r for r in rows if r not in page] == []
    assert page.count("\n| own |") + page.count("\n| small |") + page.count("\n| fixed |") + page.count("\n| none |") == len(rows)
    for q, a in doc["answers"].items():
        assert f"**{q}: {a['verdict']}**" in page
    control, stop = doc["answers"]["small"]["none_minus_own"], doc["stop"]
    assert f"\n{control['mean'] - R.SES * control['se']:.4f}. So" in page and f"{stop['need_s']:,.0f} s and {stop['left_s']:,.0f} s" in page
