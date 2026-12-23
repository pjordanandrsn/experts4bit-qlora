# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""NMOE's published reading recomputes from its receipts (bench/nmoe/receipts/nmoe-5090-1-r1)."""

import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.nmoe import nmoe_reduce as R

NMOE = Path(R.__file__).parent
BOX = NMOE / "receipts" / "nmoe-5090-1-r1"
ROWS = {"orig256": "original (`orig256`)", "rec128": "(`rec128`)", "razor128": "(`razor128`)", "rec256": "(`rec256`)"}
PAIRS = (("rec128", "orig256"), ("razor128", "orig256"), ("rec256", "orig256"), ("rec128", "razor128"))


@pytest.fixture
def evidence(tmp_path):
    (tmp_path / "passes").mkdir()
    for p in [*BOX.glob("*.json"), *BOX.glob("passes/*.json.gz")]:
        name, data = p.relative_to(BOX).as_posix(), p.read_bytes()
        (tmp_path / name.removesuffix(".gz")).write_bytes(gzip.decompress(data) if name.endswith(".gz") else data)
    return tmp_path


def close(got, want):
    if isinstance(want, dict):
        assert got.keys() == want.keys()
        for k in want:
            close(got[k], want[k])
    else:
        assert got == (pytest.approx(want, abs=1e-12) if isinstance(want, float) else want)


def line(page, *parts):
    """The one table row that holds all of ``parts``, as its cells."""
    found = [x for x in page.splitlines() if x.startswith("|") and all(p in x for p in parts)]
    assert len(found) == 1, (parts, found)
    return [c.strip() for c in found[0].strip("|").split("|")]


def test_the_digests_are_the_files():
    read = lambda name: dict(reversed(x.split("  ")) for x in (BOX / name).read_text().splitlines())  # noqa: E731
    sums, store = read("SHA256SUMS"), read("STORE-ONLY.sha256")
    here = {p.relative_to(BOX).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in BOX.rglob("*") if p.is_file()}
    for name in ("README.md", "SHA256SUMS", "STORE-ONLY.sha256"):
        here.pop(name)
    assert {"launch.json", "verdict.json", "registration.json"} <= here.keys() and sums == {**here, **store}
    assert {n.removesuffix(".gz") for n in here if n.startswith("passes/")} == {n for n in store if n.startswith("passes/")}


def test_the_box_ran_the_registered_commit():
    launch, told = (json.loads((BOX / n).read_text()) for n in ("launch.json", "registration.json"))
    assert launch["head"] == told["commit"] and told["package_tree"] == launch["tree"] == R.PINS["tree"]
    assert launch["package_sha256"] == R.PINS["package_sha256"] and told["path"] == "bench/nmoe/NMOE-PREREG.md"
    assert hashlib.sha256((NMOE / "NMOE-PREREG.md").read_bytes()).hexdigest() == told["blob_sha256"]      # as the box read it


def test_the_verdict_recomputes(evidence):
    want = json.loads((evidence / "verdict.json").read_text())
    (evidence / "verdict.json").unlink()
    close(json.loads(json.dumps(R.reduce_dir(evidence))), want)


def test_the_page_states_what_the_receipts_say(evidence):
    page, doc = (NMOE / "RESULTS-nmoe.md").read_text(), json.loads((evidence / "verdict.json").read_text())
    assert "UNKNOWN" not in page
    assert page.splitlines()[0].endswith(f"({doc['verdict']})") and f"**Verdict: {doc['verdict']}.**" in page
    arms = doc.get("arms", {})
    ok = {(a, t): [r["ok"] for r in json.loads((evidence / "passes" / f"{a}-chat-{t}.json").read_text())["rows"]]
          for a in arms for t in R.TASKS}
    for a, label in ROWS.items():
        want = [f"{sum(ok[a, t])} ({sum(ok[a, t]) / 8:.1f}%)" if a in arms else "not read" for t in R.TASKS]
        assert line(page, label, " 256 " if a.endswith("256") else " 128 ")[2:] == want
    for a, b in PAIRS:
        cells = line(page, f"| `{a}` against {'the original' if b == 'orig256' else f'`{b}`'} |")[1:3]
        for t, cell in zip(R.TASKS, cells):
            if not {a, b} <= arms.keys():
                assert cell == "not read"
                continue
            d = [x - y for x, y in zip(ok[a, t], ok[b, t])]
            se = math.sqrt((sum(x * x for x in d) - sum(d) ** 2 / 800) / 799 / 800)
            assert cell == f"{sum(d):+d} ({sum(d) / 8:+.1f}, {100 * se:.1f}; {d.count(1)} / {d.count(-1)})"
    if "lead_over_control" in doc:
        lead = doc["lead_over_control"]
        assert f"{lead['items']:+d} of 1,600 items ({100 * lead['gain']:+.2f} points, standard error {100 * lead['se']:.2f})" in page
        assert f"on both tasks:** {'yes' if doc['control_within_bar'] else 'no'}." in page
    if "readable" in doc:
        assert f"**Scoring:** {round(128 * doc['readable']['flips'])} of 128" in page
        assert f"lower share is {100 * doc['readable']['floor']:.1f}%" in page
    for a, d in arms.items():
        assert f"`{a}` {100 * d['sql']['invalid']:.1f}%, {100 * d['api']['invalid']:.1f}%" in page
        assert f"`{a}` {d['peak'] / 2**30:.2f} GiB" in page and f"{d['expert_bytes'] / 2**30:.2f} GiB with {R.EXPERTS[a]}" in page
    assert "not_read" not in doc or doc["not_read"] in page
