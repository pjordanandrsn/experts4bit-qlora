# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane ESCALE2's kit (bench/escale2/ESCALE2-PREREG.md, #2232): ESCALE's kit at 5d84c330 with only the gate's bars changed.

The box files are pinned to ESCALE's by git blob id: escale_run.sh and escale_measure.py byte for byte, escale_reduce.py
except its one P0_BARS line. ESCALE's own tests (tests/test_escale_reduce.py, tests/test_escale_box_smoke.py,
tests/test_escale_identity_interp.py) therefore cover the same code. This file checks the gate's and the replication's bars
against the registration's arithmetic and its stated inputs, the gate's behaviour in the shipped reducer, D1's unchanged
threshold and the manifest template."""
import hashlib
import importlib.util
import json
import math
import re
import shlex
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
E2 = REPO / "bench" / "escale2"
ESCALE_BLOBS = {"escale_run.sh": "deea38cb01bbe22167bb106b90c080be29ce0da0",       # bench/escale/ at 5d84c330
                "escale_measure.py": "8029d71cc3901de42ee6b4b15aaea6a266530b66",
                "escale_reduce.py": "086c8d62c8d2a05378a59f5facb71ca4ca8880cf"}
OLD_BARS = "P0_BARS = {128: (7.4, 11.2), 256: (15.5, 23.3)}         # µs, T1 kernel median at E = 128, fixed routing (+-20 % of P119)"
NEW_BARS = "P0_BARS = {128: (5.82, 8.75), 256: (9.91, 14.87)}       # µs: ESCALE2 G0, +-20 % of the two ESCALE boxes, geometric mean"
#: the two ESCALE boxes' readings the registration states (µs): escale-5090-1, escale-5090-2
BOXES = {"g0_128": (7.936, 6.688), "g0_256": (13.472, 11.393), "r1a": (18.464, 15.808), "r1b": (26.177, 22.480),
         "r1c": (14.752, 12.448)}
BARS = {"g0_128": (5.82, 8.75), "g0_256": (9.91, 14.87), "r1a": (13.66, 20.51), "r1b": (19.40, 29.11), "r1c": (10.84, 16.27)}


def _blob(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _reducer():
    spec = importlib.util.spec_from_file_location("escale2_reduce", E2 / "escale_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _prereg():
    return (E2 / "ESCALE2-PREREG.md").read_text()


def test_the_box_files_are_escales_but_for_the_gates_bars():
    for name in ("escale_run.sh", "escale_measure.py"):
        assert _blob((E2 / name).read_bytes()) == ESCALE_BLOBS[name], name
    src = (E2 / "escale_reduce.py").read_text()
    assert src.count(NEW_BARS) == 1
    assert _blob(src.replace(NEW_BARS, OLD_BARS).encode()) == ESCALE_BLOBS["escale_reduce.py"]


@pytest.mark.parametrize("key", sorted(BARS))
def test_every_bar_is_plus_minus_20_percent_of_the_two_boxes_geometric_mean_rounded_outward(key):
    a, b = BOXES[key]
    g = math.sqrt(a * b)
    want = (math.floor(g * 0.8 * 100) / 100, math.ceil(g * 1.2 * 100) / 100)
    assert BARS[key] == pytest.approx(want, abs=1e-9), (key, want)
    assert BARS[key][0] <= min(a, b) and max(a, b) <= BARS[key][1], "both boxes inside their own bar"


def test_the_registration_states_these_numbers():
    pre = _prereg()
    for key, (lo, hi) in BARS.items():
        assert f"**{lo:.2f}-{hi:.2f} µs**" in pre, key
    for a, b in BOXES.values():
        assert f"{a:.3f}" in pre and f"{b:.3f}" in pre
    assert "**at least 17.595 µs a launch**" in pre and "`bench/p105/RESULTS-p105.md` 38" in pre


def test_the_reducer_carries_the_gate_and_d1_unchanged():
    R = _reducer()
    assert R.P0_BARS == {128: BARS["g0_128"], 256: BARS["g0_256"]}
    assert R.D1_US == pytest.approx(0.03 * 23.46 * 1000 / 40) and R.D2_RATIO == 1.02 and R.CLIFF_RATIO == 2.5
    assert R.GNF4_PIN == "b4c44dbf2a4847ab64850830263bc6c26242347c" and R.MIN_KERNEL_RECORDS == 10


def _run(us128, us256):
    """A minimal verdict input: the two G0 cells (fixed routing, E = 128), as the box writes them."""
    R = _reducer()

    def arm(us):
        return {"error": None, "refused": False, "identical": True, "kernel_us": us,
                "kernels": {"_tile_table_r1": [20, 20 * us, us]}, "graph_us": [us] * R.REPS}
    cells = [{"B": 16, "R": 128, "arms": {"T1": arm(us128)}}, {"B": 32, "R": 256, "arms": {"T1": arm(us256)}}]
    rec = {"lane": "ESCALE", "device": "NVIDIA GeForce RTX 5090", "cc": [12, 0], "torch": R.TORCH_PIN, "triton": R.TRITON_PIN,
           "gnf4_commit": R.GNF4_PIN, "status": "ok", "cells": cells}
    return R.verdict({"tables": {("fixed", 128): rec}, "gemm": {}, "missing": []})["predictions"]["P0"]


@pytest.mark.parametrize("us128,us256,grade", [(7.936, 13.472, "HELD"), (6.688, 11.393, "HELD"), (5.82, 9.91, "HELD"),
                                               (8.75, 14.87, "HELD"), (5.8199, 12.0, "FALSIFIED"), (7.3, 14.8701, "FALSIFIED"),
                                               (9.3, 19.4, "FALSIFIED")])
def test_the_gate_in_the_shipped_reducer(us128, us256, grade):
    """Both ESCALE boxes pass the gate; the bars are inclusive; P119's October readings would not."""
    assert _run(us128, us256)["grade"] == grade


def test_the_manifest_template():
    t = json.loads((E2 / "escale2_manifest_template.json").read_text())
    for g in t["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(), g
    assert t["work_id"] == "experts4bit-qlora#2232" and t["lane_record"]["status"] == "TEMPLATE_NO_PAID_GO"
    words = shlex.split(t["command"])
    env = dict(w.split("=", 1) for w in words if re.match(r"^[A-Z0-9_]+=", w))
    assert env["TC1_RUNNER"] == "escale_run.sh" and env["GNF4_SHA"] == "b4c44dbf2a4847ab64850830263bc6c26242347c"
    assert sorted(env["TC1_EXTRA_STAGE"].split()) == ["bench/escale2/escale_measure.py", "bench/escale2/escale_reduce.py",
                                                       "bench/escale2/escale_run.sh"]
    assert t["wallclock_h"] == 1.0 and t["est_usd"] <= t["usd_per_hour"] * t["wallclock_h"]
    assert t["lane_record"]["worst_usd"] == round(t["wallclock_h"] * t["usd_per_hour"]
                                                  + t["download_gb"] * t["max_download_usd_per_gb"], 2) == 1.08
    run = (E2 / "escale_run.sh").read_text()
    assert re.search(r"^MIN_DISK_GB=(\d+)$", run, re.M).group(1) == str(t["lane_record"]["min_disk_gb"])
    assert "**1.08 USD**" in _prereg() and "`escale2-5090-1`" in _prereg()
