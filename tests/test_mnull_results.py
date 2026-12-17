# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane MNULL's committed reading (bench/mnull/RESULTS-mnull.md): the box's verdict re-derives from its committed
receipts with the committed reducer, and the receipt directory's staged kit copies are this tree's kit.

Byte for byte under Python 3.11, the box's. From Python 3.12 ``sum()`` over floats is compensated, which moves the last
digit of 15 descriptive floats in ``numbers.P3.shadow``; with a left-to-right ``sum()`` swapped into the reducer the
bytes are the box's on any Python, and without it every verdict, gate and graded number is the box's.
"""
import builtins
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MNULL = REPO / "bench" / "mnull"
RUN = MNULL / "receipts" / "mnull-step-mixtral-l40s-1"
VERDICT_SHA256 = "616fbf80286ded81dcde52810a3778dc3fd32928baa5bc808dbac4bc848a0b33"
DESCRIPTIVE = {"rel_l2_A_N", "rel_l2_A_B", "rms_d_over_p"}


def _reducer():
    spec = importlib.util.spec_from_file_location("mnull_reduce_results", MNULL / "mnull_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _left_to_right(iterable, start=0):
    """Python 3.11's ``sum()`` over floats: one add at a time, no compensation."""
    acc = start
    for x in iterable:
        acc = acc + x
    return acc


def _rederive(tmp_path, *, naive):
    run = tmp_path / "run"
    (run / "receipts").mkdir(parents=True)
    for p in (RUN / "receipts").glob("*.json"):
        shutil.copy(p, run / "receipts" / p.name)
    shutil.copy(RUN / "htg_family.env", run / "htg_family.env")
    mr = _reducer()
    if naive:
        mr.sum = _left_to_right
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert mr.main(["mnull_reduce.py", str(run)]) == 0
    return (run / "mnull_verdict.json").read_bytes(), out.getvalue()


def _flat(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _flat(v, path + (k,))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _flat(v, path + (i,))
    else:
        yield path, x


def test_the_committed_verdict_is_the_boxs_file():
    assert hashlib.sha256((RUN / "mnull_verdict.json").read_bytes()).hexdigest() == VERDICT_SHA256
    sums = dict(line.split("  ", 1)[::-1] for line in (RUN / "SHA256SUMS").read_text().splitlines())
    assert sums["mnull_verdict.json"] == VERDICT_SHA256


def test_with_python_3_11s_sum_the_verdict_re_derives_byte_for_byte(tmp_path):
    got, stdout = _rederive(tmp_path, naive=True)
    assert hashlib.sha256(got).hexdigest() == VERDICT_SHA256
    assert stdout == (RUN / "logs" / "reduce.log").read_text()


def test_on_this_python_the_verdict_re_derives_and_only_descriptive_floats_may_move(tmp_path):
    got, _ = _rederive(tmp_path, naive=False)
    if sys.version_info[:2] == (3, 11):
        assert hashlib.sha256(got).hexdigest() == VERDICT_SHA256, "Python 3.11, the box's: byte for byte"
        return
    box = dict(_flat(json.loads((RUN / "mnull_verdict.json").read_text())))
    ours = dict(_flat(json.loads(got)))
    assert box.keys() == ours.keys()
    moved = [k for k in box if box[k] != ours[k]]
    for k in moved:
        assert k[:3] == ("numbers", "P3", "shadow") and k[-1] in DESCRIPTIVE, k
        assert math.isclose(box[k], ours[k], rel_tol=1e-14), (k, box[k], ours[k])
    assert len(moved) <= 15


def test_the_reading_is_the_one_results_states():
    doc = json.loads((RUN / "mnull_verdict.json").read_text())
    assert doc["verdicts"] == {"P1": "HELD", "P2": "HELD", "P3": "REPORTED"} and doc["run_void"] == []
    assert all(g["passes"] for g in doc["gates"].values())
    p1 = doc["numbers"]["P1"]
    assert (round(p1["G_B"], 4), round(p1["G_N"], 4)) == (0.0819, 0.1151)
    text = (MNULL / "RESULTS-mnull.md").read_text()
    for number in ("0.0819", "0.1151", "0.0361 / 0.1011 / 0.0819", "0.1151 / 0.1207 / 0.1037"):
        assert number in text, number


def test_every_licence_quote_is_the_registrations_text():
    import re
    text = (MNULL / "RESULTS-mnull.md").read_text()
    section = text.split("## What it licenses", 1)[1].split("\n## ", 1)[0]
    source = " ".join(" ".join((MNULL / n).read_text().split()) for n in ("MNULL-PREREG.md", "MNULL-PREREG-AMENDMENT-1.md"))
    quotes = re.findall(r'"([^"]+)"', " ".join(section.split()))
    assert len(quotes) >= 8
    for q in quotes:
        assert q.rstrip(".;") in source, q


def test_the_staged_kit_copies_are_this_trees_kit():
    sums = dict(line.split("  ", 1)[::-1] for line in (RUN / "SHA256SUMS").read_text().splitlines())
    for name in ("mnull_measure_steps.py", "mnull_null.py", "mnull_reduce.py", "mnull_run_steps.sh"):
        assert hashlib.sha256((MNULL / name).read_bytes()).hexdigest() == sums[name], name
    kit = json.loads((RUN / "receipts" / "step_N_1689_1.json").read_text())["frl"]["mnull"]["kit"]
    for name in ("mnull_null.py", "mnull_measure_steps.py"):
        assert kit[name] == sums[name] == hashlib.sha256((MNULL / name).read_bytes()).hexdigest()


@pytest.mark.parametrize("name", ["MNULL-PREREG.md", "MNULL-PREREG-AMENDMENT-1.md"])
def test_the_registration_is_the_bytes_the_box_read(name):
    reg = json.loads((RUN / "registration.json").read_text())
    assert reg["path"] == "bench/mnull/MNULL-PREREG.md" and reg["state"] == "pushed"
    if name == "MNULL-PREREG.md":
        assert hashlib.sha256((MNULL / name).read_bytes()).hexdigest() == reg["blob_sha256"]
    assert (MNULL / name).is_file()


def test_builtins_sum_is_untouched():
    assert sum is builtins.sum
