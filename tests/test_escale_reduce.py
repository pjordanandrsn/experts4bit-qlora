# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane ESCALE's reducer, self-tested on synthetic receipts before a real one exists (bench/escale/ESCALE-PREREG.md, #2226).

A clean synthetic run is built cell by cell as the box's measurement writes it; each test mutates it the way one failure the
registration names would, and checks the verdict the registration gives. The boundary tests are there to kill the plausible
wrong reducers: a strict bar where the registration says "at least" or "at most", the graph time where P0 and P1 read the
kernel time, the uniform routing where every graded cell is fixed, the 256-row cell where D1 reads 128 rows, a self-pair
outside its bar read as a number, and a GEMM arm that moved a bit read as a ratio."""
import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ESCALE = Path(__file__).resolve().parents[1] / "bench" / "escale"
#: the reducer under test: the shipped one, or a mutant written by test_every_mutant_is_killed
UNDER_TEST = os.environ.get("ESCALE_REDUCE_UNDER_TEST") or str(ESCALE / "escale_reduce.py")
_spec = importlib.util.spec_from_file_location("escale_reduce", UNDER_TEST)
er = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(er)

#: T1's kernel time (µs) in the clean run, by (E, R); other R follow R / 128 x the R = 128 value
T1_US = {(128, 128): 9.3, (128, 256): 19.4, (256, 128): 20.0, (256, 256): 38.8, (512, 128): 90.0, (512, 256): 160.0,
         (4096, 32): 150.0}
T4_US = 40.0


def _t1(E, R):
    if (E, R) in T1_US:
        return T1_US[(E, R)]
    base = T1_US.get((E, 128), 9.3)
    return base * max(R, 8) / 128


def _kernels(arm, us, n=None):
    """The raw per-kernel record the measurement stores: {kernel name: [records, total µs, median µs]}."""
    n = er.PROF_CALLS if n is None else n
    return {er.KERNEL_OF.get(arm, "chained_builder_kernels"): [n, n * us, us]}


def _arm(us, graph=None, identical=True, arm="T1"):
    g = graph if graph is not None else us * 1.05
    return {"error": None, "refused": False, "identical": identical, "first_call_s": 1.0, "compiled": [],
            "kernel_us": us if arm in er.KERNEL_OF else None, "dev_us": us, "kernels": _kernels(arm, us),
            "graph_us": [g * (1 + 0.001 * (i % 3)) for i in range(er.REPS)]}


def _refused(arm):
    return {"error": "CompilationError: numel (2097152) exceeds triton maximum tensor numel (1048576)", "refused": True,
            "identical": None, "first_call_s": 0.5}


def _cell(E, B, kind):
    R = B * er.TOPK
    arms = {}
    for arm in er.arms_for(R):
        if er.skipped(arm, E, R):
            arms[arm] = {"error": None, "refused": False, "identical": None, "skipped": "not attempted"}
        elif arm == "T1":
            arms[arm] = _refused(arm) if er.t1_refused(E, R) else _arm(_t1(E, R))
        elif arm == "T2":
            arms[arm] = _arm(_t1(E, R) * 0.9, arm="T2")
        elif arm == "T3":
            arms[arm] = _refused(arm) if er.t3_refused(E) else _arm(_t1(E, R) * 0.4, arm="T3")
        else:
            arms[arm] = _arm(T4_US * (1.1 if E == 16384 else 1.0), graph=T4_US * (1.1 if E == 16384 else 1.0), arm="T4")
    ref = next(a for a in er.ARMS if a in arms and arms[a].get("identical"))
    arms["S"] = {"of": ref, "graph_us": list(arms[ref]["graph_us"])}
    return {"B": B, "R": R, "kind": kind, "E": E, "budget": er.budget(R, E), "arms": arms}


def _stamp(d):
    d.update(lane="ESCALE", device="NVIDIA GeForce RTX 5090", cc=[12, 0], torch=er.TORCH_PIN, triton=er.TRITON_PIN,
             gnf4_commit=er.GNF4_PIN, e4b_commit="e" * 40, status="ok")
    return d


#: compaction F over K in the clean run, by (family, E)
COMPACT = {("qwen36", 128): 1.004, ("qwen36", 256): 1.010, ("qwen3", 128): 1.002, ("qwen3", 256): 1.004}
K_MS = {"qwen36": 9.6, "qwen3": 10.6}
COLS = {"qwen36": 96, "qwen3": 40}


def _gemm_cell(fam, kind, E, ratio=None, cap_ratio=None, self_pair=1.0):
    L = er.FAMILIES[fam]["layers"]
    live = [84] * L
    dead = sum((er.budget(128, E) - n) * COLS[fam] for n in live)
    if ratio is None:
        ratio = COMPACT.get((fam, E))
        if ratio is None:
            ratio = 1.0 + dead * er.P4_DEAD_PS * 1e-9 / K_MS[fam] + 0.05
    cap_ratio = cap_ratio if cap_ratio is not None else 1.0 + (ratio - 1.0) * 0.2
    k = K_MS[fam]
    reps = []
    for r in range(er.GEMM_REPS):
        j = 1 + 0.0001 * (r % 5)
        reps.append({"rotation": list(er.GEMM_ARMS), "ms": {"F": [k * ratio * j] * er.GEMM_ITERS,
                                                           "F2": [k * ratio * j / self_pair] * er.GEMM_ITERS,
                                                           "K": [k * j] * er.GEMM_ITERS,
                                                           "C": [k * ratio * j / cap_ratio] * er.GEMM_ITERS}})
    return {"kind": kind, "E": E, "budget": er.budget(128, E), "cap": er.cap(128, E), "live_tiles": live,
            "dead_programs": dead, "identical": {"F2": True, "K": True, "C": True}, "reps": reps}


def clean():
    rec = {"tables": {}, "gemm": {}, "missing": []}
    for kind, E in er.TABLE_PROCS:
        rec["tables"][(kind, E)] = _stamp({"proc": "tables", "kind": kind, "E": E,
                                           "cells": [_cell(E, B, kind) for B in er.BATCHES]})
    for fam in er.GEMM_PROCS:
        rec["gemm"][fam] = _stamp({"proc": "gemm", "family": fam,
                                   "cells": [_gemm_cell(fam, k, E) for k in er.KINDS for E in er.EXPERTS]})
    return rec


def _c(rec, kind, E, R):
    for c in rec["tables"][(kind, E)]["cells"]:
        if c["R"] == R:
            return c
    raise KeyError((kind, E, R))


def _set_t1(rec, E, R, us, kind="fixed", n=None):
    a = _c(rec, kind, E, R)["arms"]["T1"]
    a["kernel_us"], a["kernels"] = us, _kernels("T1", us, n)


def _gc(rec, fam, E, kind="fixed"):
    for i, c in enumerate(rec["gemm"][fam]["cells"]):
        if c["kind"] == kind and c["E"] == E:
            return i
    raise KeyError((fam, E))


def _set_gemm(rec, fam, E, **kw):
    i = _gc(rec, fam, E, kw.pop("kind", "fixed"))
    rec["gemm"][fam]["cells"][i] = _gemm_cell(fam, "fixed", E, **kw)


def V(rec):
    return er.verdict(rec)


# --------------------------------------------------------------------------- the clean run

def test_a_clean_run_holds_every_prediction():
    v = V(clean())
    assert {k: p["grade"] for k, p in v["predictions"].items()} == {"P0": "HELD", "P1": "HELD", "P2": "HELD",
                                                                  "P3": "HELD", "P4": "HELD"}, v["predictions"]
    assert v["rules"]["D1"]["decision"] == "REGISTER_FIX_LANE"       # 20.0 µs >= 17.595
    assert v["rules"]["D2"]["decision"] == "NO_ACTION"               # 1.010 < 1.02
    assert v["rules"]["D3"]["decision"] == "REPORT_GUARD"
    assert v["identity_failures"] == [] and v["missing"] == [] and v["faults"] == {}


def test_the_d1_threshold_is_three_percent_of_p105s_step_over_40_layers():
    assert er.D1_US == pytest.approx(0.03 * 23.46 * 1000 / 40) and round(er.D1_US, 3) == 17.595


def _cells(pred, arm):
    return sorted((E, 8 * B) for E in er.EXPERTS for B in er.BATCHES if arm in er.arms_for(8 * B) and pred(arm, E, 8 * B))


def test_every_arms_skip_guard_and_refusal_sets_are_the_registrations():
    """ESCALE-PREREG.md, "The instrument" step 1 and P2, written out cell by cell."""
    big = [(E, R) for E in (4096, 16384) for R in (8, 16, 32, 64, 128, 256, 512)]
    assert _cells(er.skipped, "T1") == [(4096, 64), (4096, 128), (4096, 256), (16384, 16), (16384, 32), (16384, 64)]
    assert _cells(er.guarded, "T1") == [(512, 256), (4096, 32), (16384, 8)]
    assert _cells(er.refusal_predicted, "T1") == [(16384, 128), (16384, 256)]
    assert _cells(er.skipped, "T2") == [(4096, 512)] + [(16384, R) for R in (16, 32, 64, 128, 256, 512)]
    assert _cells(er.guarded, "T2") == [(4096, 256), (16384, 8)]
    assert _cells(er.refusal_predicted, "T2") == []
    assert _cells(er.skipped, "T3") == []
    assert _cells(er.guarded, "T3") == [(512, R) for R in (8, 16, 32, 64, 128, 256, 512)]
    assert _cells(er.refusal_predicted, "T3") == big
    assert _cells(er.skipped, "T4") == _cells(er.guarded, "T4") == _cells(er.refusal_predicted, "T4") == []


def test_a_cliff_at_256_rows_fires_d1_when_the_128_row_cell_is_lost():
    rec = clean()
    _set_t1(rec, 256, 256, 19.4 * 2.6)
    _c(rec, "fixed", 256, 128)["arms"]["T1"]["identical"] = False
    v = V(rec)
    assert v["predictions"]["P1"]["grade"] == "VOID" and v["predictions"]["P1"]["cliff"] is True
    assert v["rules"]["D1"]["decision"] == "REGISTER_FIX_LANE"


def test_the_refusal_predicates_are_the_element_limit():
    assert [E for E in er.EXPERTS if er.t1_refused(E, 128)] == [16384]
    assert [E for E in er.EXPERTS if er.t1_refused(E, 256)] == [16384]
    assert not any(er.t1_refused(E, R) for E in er.EXPERTS for R in (8, 16, 32, 64))
    assert [E for E in er.EXPERTS if er.t3_refused(E)] == [4096, 16384]


# --------------------------------------------------------------------------- P0 and its gate

@pytest.mark.parametrize("R,us,grade", [(128, 7.4, "HELD"), (128, 11.2, "HELD"), (128, 11.2001, "FALSIFIED"),
                                        (128, 7.3999, "FALSIFIED"), (256, 23.3, "HELD"), (256, 15.4999, "FALSIFIED")])
def test_p0_bars_are_inclusive(R, us, grade):
    rec = clean()
    _set_t1(rec, 128, R, us)
    if R == 128:                                                     # keep P1's ratios out of the way
        _set_t1(rec, 256, 128, us * 2.2)
    else:
        _set_t1(rec, 256, 256, us * 2.0)
    assert V(rec)["predictions"]["P0"]["grade"] == grade


def test_p0_reads_the_kernel_time_not_the_graph_time():
    rec = clean()
    a = _c(rec, "fixed", 128, 128)["arms"]["T1"]
    a["graph_us"] = [30.0] * er.REPS                                 # far outside the bar; the kernel time is 9.3
    _c(rec, "fixed", 128, 128)["arms"]["S"]["graph_us"] = [30.0] * er.REPS
    assert V(rec)["predictions"]["P0"]["grade"] == "HELD"


def test_p0_reads_the_fixed_routing_only():
    rec = clean()
    _set_t1(rec, 128, 128, 30.0, kind="uniform")
    assert V(rec)["predictions"]["P0"]["grade"] == "HELD"


@pytest.mark.parametrize("mutation", ["missing", "device", "identity", "kernel_count", "triton", "torch", "gnf4", "cc"])
def test_p0_is_void_when_its_cell_cannot_be_read(mutation):
    rec = clean()
    if mutation == "missing":
        del rec["tables"][("fixed", 128)]
        rec["missing"].append("tables_fixed_128.json")
    elif mutation == "device":
        rec["tables"][("fixed", 128)]["device"] = "NVIDIA GeForce RTX 4090"
    elif mutation == "identity":
        _c(rec, "fixed", 128, 128)["arms"]["T1"]["identical"] = False
    elif mutation == "kernel_count":
        _c(rec, "fixed", 128, 256)["arms"]["T1"]["kernels"] = _kernels("T1", 19.4, n=er.MIN_KERNEL_RECORDS - 1)
    elif mutation == "torch":
        rec["tables"][("fixed", 128)]["torch"] = "2.9.0+cu128"
    elif mutation == "gnf4":
        rec["tables"][("fixed", 128)]["gnf4_commit"] = "30adb1bfa76f95f9ce4a4c29734b8f36de907eca"
    elif mutation == "cc":
        rec["tables"][("fixed", 128)]["cc"] = [8, 9]
    else:
        rec["tables"][("fixed", 128)]["triton"] = "3.5.0"
    assert V(rec)["predictions"]["P0"]["grade"] == "VOID"


@pytest.mark.parametrize("n,read", [(20, True), (19, True), (er.MIN_KERNEL_RECORDS, True),
                                    (er.MIN_KERNEL_RECORDS - 1, False), (er.PROF_CALLS + 1, False), (0, False)])
def test_the_kernel_time_is_the_median_of_the_delivered_records(n, read):
    """Amendment 1. escale-5090-1 stored kernel_us null wherever the profiler delivered 19 of 20 records; the reducer reads
    the raw record, so this cell reads its median whatever the stored field says."""
    rec = clean()
    a = _c(rec, "fixed", 128, 128)["arms"]["T1"]
    a["kernels"], a["kernel_us"] = {"_tile_table_r1": [n, n * 7.936, 7.936]}, None
    p0 = V(rec)["predictions"]["P0"]
    assert (p0["cells"]["128"]["us"] == 7.936) == read and p0["grade"] == ("HELD" if read else "VOID")


def test_the_stored_kernel_us_is_never_read():
    rec = clean()
    a = _c(rec, "fixed", 128, 128)["arms"]["T1"]
    a["kernel_us"] = 30.0                                            # would falsify P0 if read
    assert V(rec)["predictions"]["P0"]["grade"] == "HELD"


def test_only_the_arms_own_kernel_is_read():
    rec = clean()
    a = _c(rec, "fixed", 128, 128)["arms"]["T1"]
    a["kernels"] = {"_tile_table_cumsum_mp": [20, 186.0, 9.3]}       # T3's kernel name under T1
    assert V(rec)["predictions"]["P0"]["grade"] == "VOID"


def test_escale_5090_1s_e128_cells_read_under_the_amendment():
    """The E = 128 T1 records as escale-5090-1 stored them (19 of 20; kernel_us null): the amended read gives 7.936 and
    13.472 µs, and the second is under P0's registered 256-row bar. Descriptive: that box is never graded."""
    rec = clean()
    for R, (total, med) in {128: (150.559, 7.936), 256: (255.935, 13.472)}.items():
        a = _c(rec, "fixed", 128, R)["arms"]["T1"]
        a["kernels"], a["kernel_us"] = {"_tile_table_r1": [19, total, med]}, None
    p0 = V(rec)["predictions"]["P0"]
    assert p0["cells"]["128"]["grade"] == "HELD" and p0["cells"]["256"]["grade"] == "FALSIFIED" and p0["grade"] == "FALSIFIED"


def test_a_p0_miss_stops_every_other_prediction_and_rule():
    rec = clean()
    _set_t1(rec, 128, 128, 12.0)
    v = V(rec)
    assert v["predictions"]["P0"]["grade"] == "FALSIFIED"
    for k in ("P1", "P2", "P3", "P4"):
        assert v["predictions"][k]["grade"] == "UNTESTED", k
        assert "measured_grade" in v["predictions"][k]
    assert v["rules"]["D1"]["decision"] == "UNTESTED" and v["rules"]["D2"]["decision"] == "UNTESTED"


# --------------------------------------------------------------------------- P1

@pytest.mark.parametrize("r128,r256,grade,cliff", [(2.0, 1.8, "HELD", False), (1.9999, 2.0, "FALSIFIED", False),
                                                   (2.2, 1.7999, "FALSIFIED", False), (2.5, 2.5, "HELD", False),
                                                   (2.5001, 1.9, "HELD", True), (2.1, 2.6, "HELD", True),
                                                   (1.9, 2.6, "FALSIFIED", True)])
def test_p1_minimums_and_the_cliff(r128, r256, grade, cliff):
    rec = clean()
    _set_t1(rec, 256, 128, 9.3 * r128)
    _set_t1(rec, 256, 256, 19.4 * r256)
    p1 = V(rec)["predictions"]["P1"]
    assert (p1["grade"], p1["cliff"]) == (grade, cliff)


def test_a_cliff_at_either_r_fires_d1_whatever_p1s_grade():
    rec = clean()
    _set_t1(rec, 128, 128, 8.0)
    _set_t1(rec, 256, 128, 15.0)                                     # 1.875x: P1 FALSIFIED, under D1's threshold
    _set_t1(rec, 256, 256, 19.4 * 2.6)
    v = V(rec)
    assert v["predictions"]["P1"]["grade"] == "FALSIFIED" and v["rules"]["D1"]["decision"] == "REGISTER_FIX_LANE"


def test_p1_reads_the_boxs_own_e128_not_the_receipts():
    rec = clean()
    _set_t1(rec, 128, 128, 8.0)                                      # P0 still holds
    _set_t1(rec, 256, 128, 16.5)                                     # 2.06x the box's 8.0, 1.77x P119's 9.3
    assert V(rec)["predictions"]["P1"]["grade"] == "HELD"


# --------------------------------------------------------------------------- P2

def test_p2_a_refusal_where_none_is_predicted_falsifies():
    rec = clean()
    _c(rec, "fixed", 4096, 32)["arms"]["T1"] = _refused("T1")
    assert V(rec)["predictions"]["P2"]["refusals"]["grade"] == "FALSIFIED"


def test_p2_a_predicted_refusal_that_compiled_falsifies():
    rec = clean()
    _c(rec, "fixed", 16384, 128)["arms"]["T1"] = _arm(800.0)
    assert V(rec)["predictions"]["P2"]["refusals"]["grade"] == "FALSIFIED"


def test_p2_another_error_at_a_predicted_refusal_is_not_the_refusal():
    rec = clean()
    a = _c(rec, "fixed", 4096, 64)["arms"]["T3"]
    a.update(error="OutOfResources: shared memory", refused=False)
    assert V(rec)["predictions"]["P2"]["refusals"]["grade"] == "FALSIFIED"


def test_p2_a_lost_cell_voids_the_refusal_pattern():
    rec = clean()
    rec["tables"][("fixed", 16384)]["cells"] = rec["tables"][("fixed", 16384)]["cells"][:4]
    assert V(rec)["predictions"]["P2"]["refusals"]["grade"] == "VOID"


@pytest.mark.parametrize("us,grade", [(er.P2_E4096_R32_MIN_US, "HELD"), (er.P2_E4096_R32_MIN_US - 0.01, "FALSIFIED")])
def test_p2_the_e4096_floor_is_inclusive(us, grade):
    rec = clean()
    _set_t1(rec, 4096, 32, us)
    assert V(rec)["predictions"]["P2"]["t1_4096_32"]["grade"] == grade


def test_p2_a_compile_that_ran_out_of_time_is_not_read_where_a_compile_is_predicted():
    rec = clean()
    _c(rec, "fixed", 512, 256)["arms"]["T1"] = {"error": "compile timeout after 600 s", "refused": False,
                                               "compile_timeout": True, "identical": None}
    p2 = V(rec)["predictions"]["P2"]["refusals"]
    assert p2["cells"]["T1|512|256"]["grade"] == "NOT_READ" and p2["grade"] == "HELD"


def test_p2_a_predicted_refusal_that_timed_out_voids():
    rec = clean()
    _c(rec, "fixed", 16384, 256)["arms"]["T1"] = {"error": "compile timeout after 600 s", "refused": False,
                                                 "compile_timeout": True, "identical": None}
    assert V(rec)["predictions"]["P2"]["refusals"]["grade"] == "VOID"


def test_p2_another_error_where_a_compile_is_predicted_falsifies():
    rec = clean()
    a = _c(rec, "fixed", 512, 256)["arms"]["T1"]
    a.update(error="OutOfResources: out of resource: shared memory", refused=False, identical=None)
    assert V(rec)["predictions"]["P2"]["refusals"]["grade"] == "FALSIFIED"


def test_p2_skips_the_cells_t1_does_not_attempt():
    cells = V(clean())["predictions"]["P2"]["refusals"]["cells"]
    assert not {"T1|4096|64", "T1|4096|128", "T1|4096|256", "T1|16384|16", "T1|16384|32", "T1|16384|64"} & set(cells)
    assert {k for k, x in cells.items() if x["predicted_refusal"]} == (
        {"T1|16384|128", "T1|16384|256"} | {f"T3|{E}|{8 * B}" for E in (4096, 16384) for B in er.BATCHES})


# --------------------------------------------------------------------------- P3

def _graph(rec, E, R, arm, us):
    c = _c(rec, "fixed", E, R)
    c["arms"][arm]["graph_us"] = [us] * er.REPS
    if c["arms"]["S"]["of"] == arm:
        c["arms"]["S"]["graph_us"] = [us] * er.REPS


@pytest.mark.parametrize("t3,grade", [(er.P3_T3_OVER_T1_MAX * 40.0, "HELD"), (er.P3_T3_OVER_T1_MAX * 40.0 + 0.01, "FALSIFIED")])
def test_p3_t3_over_t1_at_most_the_bar(t3, grade):
    rec = clean()
    _graph(rec, 256, 256, "T1", 40.0)
    _graph(rec, 256, 256, "T3", t3)
    assert V(rec)["predictions"]["P3"]["t3_over_t1"]["grade"] == grade


def test_p3_reads_graph_time_not_kernel_time():
    rec = clean()
    a = _c(rec, "fixed", 256, 256)["arms"]["T3"]
    a["kernel_us"], a["kernels"] = 1000.0, _kernels("T3", 1000.0)
    assert V(rec)["predictions"]["P3"]["t3_over_t1"]["grade"] == "HELD"


def test_p3_a_self_pair_outside_its_bar_untests_not_falsifies():
    rec = clean()
    s = _c(rec, "fixed", 256, 256)["arms"]["S"]
    s["graph_us"] = [x * 1.031 for x in s["graph_us"]]
    _graph(rec, 256, 256, "T3", 1000.0)                              # would falsify if read
    assert V(rec)["predictions"]["P3"]["t3_over_t1"]["grade"] == "UNTESTED"


@pytest.mark.parametrize("ratio,grade", [(1.5, "HELD"), (1.5001, "FALSIFIED")])
def test_p3_t4_flatness(ratio, grade):
    rec = clean()
    for R in (128, 256):
        _graph(rec, 128, R, "T4", T4_US)
        _graph(rec, 16384, R, "T4", T4_US * ratio)
    assert V(rec)["predictions"]["P3"]["t4_flat"]["grade"] == grade


def test_p3_a_t3_identity_failure_voids_its_ratio():
    rec = clean()
    _c(rec, "fixed", 256, 256)["arms"]["T3"]["identical"] = False
    v = V(rec)
    assert v["predictions"]["P3"]["t3_over_t1"]["grade"] == "VOID"
    assert any(f["arm"] == "T3" and f["E"] == 256 for f in v["identity_failures"])


# --------------------------------------------------------------------------- P4, D2

@pytest.mark.parametrize("fam,E,ratio,grade", [("qwen36", 256, 1.003, "HELD"), ("qwen36", 256, 1.06, "HELD"),
                                               ("qwen36", 256, 1.0601, "FALSIFIED"), ("qwen36", 256, 1.0029, "FALSIFIED"),
                                               ("qwen3", 256, 1.03, "HELD"), ("qwen3", 256, 1.0301, "FALSIFIED"),
                                               ("qwen3", 128, 1.0101, "FALSIFIED"), ("qwen36", 128, 0.998, "HELD"),
                                               ("qwen36", 128, 0.9979, "FALSIFIED")])
def test_p4_bars(fam, E, ratio, grade):
    rec = clean()
    _set_gemm(rec, fam, E, ratio=ratio)
    assert V(rec)["predictions"]["P4"]["cells"][f"{fam}|{E}"]["grade"] == grade


@pytest.mark.parametrize("delta,grade", [(0.0, "HELD"), (-0.001, "FALSIFIED")])
def test_p4_the_dead_program_floor_at_large_e(delta, grade):
    rec = clean()
    E = 4096
    dead = sum((er.budget(128, E) - 84) * COLS["qwen36"] for _ in range(40))
    floor = 1.0 + dead * er.P4_DEAD_PS * 1e-9 / K_MS["qwen36"]
    _set_gemm(rec, "qwen36", E, ratio=floor + delta)
    assert V(rec)["predictions"]["P4"]["cells"][f"qwen36|{E}"]["grade"] == grade


def test_p4_an_arm_that_moved_a_bit_voids_the_cell():
    rec = clean()
    rec["gemm"]["qwen36"]["cells"][_gc(rec, "qwen36", 256)]["identical"]["K"] = False
    v = V(rec)
    assert v["predictions"]["P4"]["cells"]["qwen36|256"]["grade"] == "VOID"
    assert v["rules"]["D2"]["decision"] == "UNTESTED"


def test_p4_a_self_pair_outside_one_percent_untests():
    rec = clean()
    _set_gemm(rec, "qwen36", 256, self_pair=1.011)
    v = V(rec)
    assert v["predictions"]["P4"]["cells"]["qwen36|256"]["grade"] == "UNTESTED"
    assert v["rules"]["D2"]["decision"] == "UNTESTED"


@pytest.mark.parametrize("ratio,decision", [(1.0199, "NO_ACTION"), (1.02, "REGISTER_DEAD_TILE_LANE")])
def test_d2_threshold(ratio, decision):
    rec = clean()
    _set_gemm(rec, "qwen36", 256, ratio=ratio, cap_ratio=1.0 + (ratio - 1) * 0.6)
    d2 = V(rec)["rules"]["D2"]
    assert d2["decision"] == decision
    assert d2["cap_recovers"] == pytest.approx(0.6, abs=1e-6)


def test_d2_reads_qwen36_not_qwen3_and_fixed_not_uniform():
    rec = clean()
    _set_gemm(rec, "qwen3", 256, ratio=1.05)
    i = _gc(rec, "qwen36", 256, "uniform")
    rec["gemm"]["qwen36"]["cells"][i] = _gemm_cell("qwen36", "uniform", 256, ratio=1.05)
    assert V(rec)["rules"]["D2"]["decision"] == "NO_ACTION"


# --------------------------------------------------------------------------- D1

@pytest.mark.parametrize("us,decision", [(17.594, "NO_ACTION"), (17.595, "REGISTER_FIX_LANE")])
def test_d1_threshold_in_microseconds(us, decision):
    rec = clean()
    _set_t1(rec, 128, 128, 8.0)                                      # P0 holds; P1's ratio 2.2 holds, no cliff
    _set_t1(rec, 256, 128, us)
    assert V(rec)["rules"]["D1"]["decision"] == decision


@pytest.mark.parametrize("us,decision", [(20.0, "REGISTER_FIX_LANE"), (17.0, "UNTESTED")])
def test_d1_over_the_threshold_needs_no_p1(us, decision):
    rec = clean()
    _set_t1(rec, 128, 128, 8.0)
    _set_t1(rec, 256, 128, us)
    _c(rec, "fixed", 256, 256)["arms"]["T1"]["identical"] = False      # P1 VOID: a cliff can be neither seen nor ruled out
    v = V(rec)
    assert v["predictions"]["P1"]["grade"] == "VOID" and v["rules"]["D1"]["decision"] == decision


def test_p4_a_table_that_failed_its_check_voids_the_cell():
    rec = clean()
    rec["gemm"]["qwen36"]["cells"][_gc(rec, "qwen36", 256)]["table_faults"] = [{"table": "F", "layer": 3}]
    v = V(rec)
    assert v["predictions"]["P4"]["cells"]["qwen36|256"]["grade"] == "VOID" and v["rules"]["D2"]["decision"] == "UNTESTED"


def test_the_p0_gate_names_its_reason_on_every_prediction_and_rule():
    """The gate's reason survives the GEMM cells' own VOID/UNTESTED reasons (escale-5090-1's verdict lost it on P4, D1, D2)."""
    rec = clean()
    _set_t1(rec, 128, 128, 12.0)
    v = V(rec)
    for k in ("P1", "P2", "P3", "P4"):
        assert v["predictions"][k]["why"] == "P0 FALSIFIED: the read stops (ESCALE-PREREG.md, P0)", k
    for k in ("D1", "D2"):
        assert v["rules"][k]["why"] == "P0 FALSIFIED: the read stops (ESCALE-PREREG.md, P0)", k


def test_the_p0_gate_turns_a_void_prediction_untested_too():
    rec = clean()
    del rec["gemm"]["qwen36"]
    _set_t1(rec, 128, 128, 12.0)
    p4 = V(rec)["predictions"]["P4"]
    assert p4["grade"] == "UNTESTED" and p4["measured_grade"] == "VOID"


def test_d1_reads_128_rows_not_256():
    rec = clean()
    _set_t1(rec, 128, 128, 8.0)
    _set_t1(rec, 256, 128, 17.0)                                     # under the threshold
    _set_t1(rec, 256, 256, 80.0)                                     # far over it, but not the registered cell
    v = V(rec)
    assert v["predictions"]["P1"]["cliff"] is True                   # 80 / 19.4 > 2.5: the cliff fires D1 by itself
    assert v["rules"]["D1"]["decision"] == "REGISTER_FIX_LANE" and v["rules"]["D1"]["cliff"]
    _set_t1(rec, 256, 256, 40.0)                                     # no cliff now: only the 128-row cell decides
    assert V(rec)["rules"]["D1"]["decision"] == "NO_ACTION"


def test_d1_names_the_fastest_matching_alternative():
    rec = clean()
    _graph(rec, 256, 128, "T1", 20.0)
    _graph(rec, 256, 128, "T3", 6.0)
    _graph(rec, 256, 128, "T2", 15.0)
    best = V(rec)["rules"]["D1"]["fastest_alternative"]
    assert best[0] == "T3" and best[1] == pytest.approx(0.3)


# --------------------------------------------------------------------------- the files

def test_the_verdict_file_round_trips(tmp_path):
    rec = clean()
    (tmp_path / "receipts").mkdir()
    for (kind, E), r in rec["tables"].items():
        (tmp_path / "receipts" / f"tables_{kind}_{E}.json").write_text(json.dumps(r))
    for fam, r in rec["gemm"].items():
        (tmp_path / "receipts" / f"gemm_{fam}.json").write_text(json.dumps(r))
    assert er.main([str(tmp_path)]) == 0
    v = json.loads((tmp_path / "escale_verdict.json").read_text())
    assert v["predictions"]["P0"]["grade"] == "HELD" and v["missing"] == []
    assert v == json.loads(json.dumps(er.verdict(er.load(str(tmp_path))), sort_keys=True))


def test_a_missing_receipt_is_listed_and_voids_its_cells(tmp_path):
    rec = clean()
    (tmp_path / "receipts").mkdir()
    for (kind, E), r in rec["tables"].items():
        if (kind, E) != ("fixed", 256):
            (tmp_path / "receipts" / f"tables_{kind}_{E}.json").write_text(json.dumps(r))
    v = er.verdict(er.load(str(tmp_path)))
    assert "tables_fixed_256.json" in v["missing"] and "gemm_qwen36.json" in v["missing"]
    assert v["predictions"]["P1"]["grade"] == "VOID" and v["predictions"]["P4"]["grade"] == "VOID"


def test_the_clean_fixture_is_not_mutated_by_the_reducer():
    rec = clean()
    before = copy.deepcopy(rec)
    V(rec)
    assert rec == before


# --------------------------------------------------------------------------- mutants: plausible wrong reducers

_P4_BLOCK = ('            r, why4 = gemm_ratio_why(c, "F", "K")\n'
             '            row = {"ratio": r, "cap_ratio": gemm_ratio_why(c, "F", "C")[0], "self_pair": gemm_ratio(c, "F", "F2", pair=False)}\n'
             '            if (fam, E) in P4_BARS:\n'
             '                lo, hi = P4_BARS[(fam, E)]\n'
             '                row.update(bar=[lo, hi], grade=why4 or _grade(r, lo, hi))\n'
             '            elif E >= 4096:\n'
             '                fl = dead_floor(c) if c else None\n'
             '                row.update(floor=fl, grade=why4 or ("VOID" if fl is None else ("HELD" if r >= fl else "FALSIFIED")))\n')
_GEMM_ID = ('    if c is None or not all((c.get("identical") or {}).get(a) is True for a in GEMM_ARMS if a != "F"):\n'
            '        return None, "VOID"')
MUTANTS = {
    "inclusive bars made strict": ('return "HELD" if lo <= v <= hi else "FALSIFIED"',
                                   'return "HELD" if lo < v < hi else "FALSIFIED"'),
    "P0 reads the graph time": ('v = kernel_us(cell(T, "fixed", 128, R // TOPK), "T1")',
                                'v = graph_us(cell(T, "fixed", 128, R // TOPK), "T1")'),
    "P0 reads the uniform routing": ('v = kernel_us(cell(T, "fixed", 128, R // TOPK), "T1")',
                                     'v = kernel_us(cell(T, "uniform", 128, R // TOPK), "T1")'),
    "P1 minimum made strict": ('g = "HELD" if all(rs[str(R)] >= P1_MIN[R] for R in P1_MIN) else "FALSIFIED"',
                               'g = "HELD" if all(rs[str(R)] > P1_MIN[R] for R in P1_MIN) else "FALSIFIED"'),
    "P1 against the receipts, not the box": ('b = kernel_us(cell(T, "fixed", 128, R // TOPK), "T1")',
                                             "b = {128: 9.3, 256: 19.4}[R]"),
    "D1 reads 256 rows": ('t = kernel_us(cell(T, "fixed", 256, 16), "T1")', 't = kernel_us(cell(T, "fixed", 256, 32), "T1")'),
    "D1 threshold made strict": ("fire = cliff is True or t >= D1_US", "fire = cliff is True or t > D1_US"),
    "the cliff ignored by D1": ("fire = cliff is True or t >= D1_US", "fire = t >= D1_US"),
    "the grouped-nf4-gemm pin not checked": ('    if r.get("gnf4_commit") != GNF4_PIN:\n', "    if False:\n"),
    "the compute capability not checked": ("    if tuple(r.get(\"cc\") or ()) != CC:\n", "    if False:\n"),
    "torch not checked": ('if r.get("torch") != TORCH_PIN or r.get("triton") != TRITON_PIN:',
                          'if r.get("triton") != TRITON_PIN:'),
    "a GEMM table fault read": ('    if c.get("table_faults"):\n        return None, "VOID"\n', ""),
    "D1 waits on P1 even over the threshold": ("    elif cliff is None and t < D1_US:", "    elif cliff is None:"),
    "the stored kernel_us read (escale-5090-1's fault)": ("    return kernel_time(a, arm) if a else None",
                                                         '    return a.get("kernel_us") if a and _num(a.get("kernel_us")) else None'),
    "every record demanded (escale-5090-1's rule)": ("MIN_KERNEL_RECORDS <= n <= PROF_CALLS", "n == PROF_CALLS"),
    "no upper bound on the records": ("MIN_KERNEL_RECORDS <= n <= PROF_CALLS", "MIN_KERNEL_RECORDS <= n"),
    "the gate's reason shadowed (escale-5090-1's verdict)": (_P4_BLOCK, _P4_BLOCK.replace("why4", "why")),
    "any kernel's records read": ("    if k is None or not isinstance(rec.get(k), (list, tuple)) or len(rec[k]) != 3:\n        return None\n"
                                  "    n, _total, med = rec[k]",
                                  "    if not rec:\n        return None\n    n, _total, med = next(iter(rec.values()))"),
    "the cliff read at R = 128 only": ("if any(r > CLIFF_RATIO for r in readable):", 'if (rs["128"] or 0) > CLIFF_RATIO:'),
    "the self-pair ignored": ("if len(rs) != REPS or not self_pair_ok(c):", "if len(rs) != REPS:"),
    "a GEMM arm that moved a bit read": (_GEMM_ID, '    if c is None:\n        return None, "VOID"'),
    "no P0 gate": ('stop = P["P0"]["grade"] != "HELD"', "stop = False"),
    "D2 reads Qwen3-30B-A3B": ('c = gemm_cell(G, "qwen36", "fixed", 256)', 'c = gemm_cell(G, "qwen3", "fixed", 256)'),
    "a non-limit error read as the refusal": ('g = "HELD" if a.get("refused") else "FALSIFIED"',
                                              'g = "HELD" if a.get("error") else "FALSIFIED"'),
    "a compile timeout read as a failure": ('if a is None or a.get("compile_timeout") or a.get("skipped"):',
                                            'if a is None or a.get("skipped"):'),
}


@pytest.mark.skipif(bool(os.environ.get("ESCALE_REDUCE_UNDER_TEST")), reason="already running against a mutant")
@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_every_mutant_is_killed(name, tmp_path):
    old, new = MUTANTS[name]
    src = (ESCALE / "escale_reduce.py").read_text()
    assert src.count(old) == 1, f"{name}: the mutated statement is not in the reducer exactly once"
    mut = tmp_path / "escale_reduce.py"
    mut.write_text(src.replace(old, new))
    env = dict(os.environ, ESCALE_REDUCE_UNDER_TEST=str(mut))
    r = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", __file__, "-k", "not mutant"],
                       env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode != 0, f"mutant survived: {name}\n{r.stdout[-400:]}"
