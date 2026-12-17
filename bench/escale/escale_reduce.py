# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane ESCALE's reducer (bench/escale/ESCALE-PREREG.md, experts4bit-qlora#2226): how grouped-nf4-gemm's decode grouping
cost grows with the expert count E at a fixed routed workload.

Pure Python, no torch. The registered constants and rules live here, and the box's measurement imports them
(``escale_measure.py``), so the sweep, the routing seed, the rotation and the bars are written once:
- :func:`rotation`: each timing rep's replay order;
- :func:`verdict`: P0-P4 and the rules D1-D3 from the receipts' raw numbers (``graph_us``, ``kernel_us``, the GEMM
  replays), with every VOID and UNTESTED the registration names.

    python escale_reduce.py RUN_DIR            # reads RUN_DIR/receipts/*.json, writes RUN_DIR/escale_verdict.json
    python escale_reduce.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys

LANE = "ESCALE"
ISSUE = 2226
GNF4_PIN = "b4c44dbf2a4847ab64850830263bc6c26242347c"
TORCH_PIN, TRITON_PIN = "2.8.0+cu128", "3.4.0"          # pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel's own
CC = (12, 0)                                            # the RTX 5090 (sm_120)

# ---- the sweep (ESCALE-PREREG.md "Routing" and "The builder arms")
SEED = 20261216
POOL, TOPK, TOKENS = 128, 8, 64                         # 128 live experts; top-8 distinct; 64 tokens at most
BM = 16                                                 # the served tile height
EXPERTS = (128, 256, 512, 4096, 16384)
BATCHES = (1, 2, 4, 8, 16, 32, 64)
KINDS = ("fixed", "uniform")
ARMS = ("T1", "T2", "T3", "T4")
PAIRWISE_MAX_R, CUMSUM_MAX_R = 256, 1024                # build_group_tiles_fused's own contract (int4_b32.py 962-966)
PROGRAMS = 4                                            # T3: e4b's _TILE_PROGRAMS_AUTO (hot_residency.py 303)
TRITON_MAX_NUMEL = 1 << 20                              # triton.language.core.TRITON_MAX_TENSOR_NUMEL
CUMSUM_TILE_ELEMS = 8192                                # int4_b32's own: the cumsum rank chunks its rows above it
SKIP_ABOVE = 1 << 17                                    # an arm whose largest tile is past this is not attempted (compile time)
GUARD_ABOVE = 1 << 16                                   # past this an arm's first call compiles in a child under COMPILE_S
COMPILE_S = 600                                         # seconds a guarded compile may take
CALLS = 100                                             # builder calls per captured graph
REPS = 21                                               # paired, rotated replays per cell
WARM = 3                                                # eager calls before capture (the first compiles)
PROF_CALLS = 20                                         # eager calls under torch.profiler per arm per cell
MIN_KERNEL_RECORDS = PROF_CALLS // 2                    # Amendment 1: the kernel time needs this many of the 20 records
KERNEL_OF = {"T1": "_tile_table_r1", "T2": "_tile_table_r1", "T3": "_tile_table_cumsum_mp"}

# ---- the GEMM arm (ESCALE-PREREG.md "The GEMM arm")
GEMM_B = 16                                             # 128 routed rows
STORE_EXPERTS = 128                                     # experts held per layer (the live ones, remapped)
GEMM_REPS, GEMM_ITERS = 21, 5
GEMM_ARMS = ("F", "F2", "K", "C")                       # full, full again (self-pair), live prefix, capped budget
FAMILIES = {                                            # (N, K) per projection; layers; e4b's model_type
    "qwen36": {"layers": 40, "gu": (1024, 2048), "dn": (2048, 512), "model_type": "qwen3_5_moe"},
    "qwen3": {"layers": 48, "gu": (1536, 2048), "dn": (2048, 768), "model_type": "qwen3_moe"},
}

# ---- the box's processes (escale_run.sh runs them in PROC_ORDER: what the rules read first, the slow compiles last)
TABLE_PROCS = tuple((k, e) for k in KINDS for e in EXPERTS)
GEMM_PROCS = ("qwen36", "qwen3")
PROC_ORDER = (("tables", "fixed", 128), ("tables", "fixed", 256), ("tables", "fixed", 512), ("gemm", "qwen36"),
              ("gemm", "qwen3"), ("tables", "fixed", 4096), ("tables", "fixed", 16384)) + tuple(
              ("tables", "uniform", e) for e in EXPERTS)

# ---- predictions and rules (ESCALE-PREREG.md "Predictions" and "Rules"); every number is the registration's
P0_BARS = {128: (7.4, 11.2), 256: (15.5, 23.3)}         # µs, T1 kernel median at E = 128, fixed routing (+-20 % of P119)
P1_MIN = {128: 2.0, 256: 1.8}                           # T1 at E = 256 over E = 128, by R, fixed: at least
P2_E4096_R32_MIN_US = 35.0                              # T1 at E = 4096, R = 32 at least this
P3_T3_OVER_T1_MAX = 0.6                                 # E = 256, R = 256, graph per-call medians
P3_T4_FLAT_MAX = 1.5                                    # T4(E = 16384) / T4(E = 128), R = 128 and 256, graph basis
P4_BARS = {("qwen36", 128): (0.998, 1.010), ("qwen36", 256): (1.003, 1.060),
           ("qwen3", 128): (0.998, 1.010), ("qwen3", 256): (1.001, 1.030)}
P4_DEAD_PS = 92.2                                       # P155's amortized cost of one dead program (ps), the floor at E >= 4096
SELF_PAIR_MAX = 0.03                                    # |self-pair median ratio - 1| above this: the cell's graph reads are UNTESTED
GEMM_SELF_PAIR_MAX = 0.01
QWEN36_LAYERS = 40
QWEN36_STEP_MS = 23.46                                  # P105's 16-row graph step, fla + causal-conv1d (RESULTS-p105.md 38)
D1_SHARE = 0.03                                         # the builder's share of that step that registers a fix lane
D1_US = D1_SHARE * QWEN36_STEP_MS * 1000.0 / QWEN36_LAYERS   # 17.595 µs a launch
D2_RATIO = 1.02                                         # compaction at E = 256, Qwen3.6's shapes: under it, no action
CLIFF_RATIO = 2.5                                       # T1 at E = 256 over E = 128 above this, at either R: a cliff


def np2(n):
    return 1 << (max(1, int(n)) - 1).bit_length()


def budget(R, E):
    return -(-R // BM) + E


def cap(R, E):
    """The capped tile budget: every live tile holds at least one routed row, so R slots always suffice."""
    return min(R, budget(R, E))


def t1_refused(E, R):
    """Whether T1's [next_pow2(E), next_pow2(R)] tiles pass Triton's element limit (the compile refusal P2a predicts)."""
    return np2(E) * np2(R) > TRITON_MAX_NUMEL


def t3_refused(E):
    """Whether T3's [EBP, HB] select tile passes the limit (_tile_table_cumsum_mp's ``sel``, int4_b32.py 852)."""
    ebp = np2(-(-E // PROGRAMS))
    return ebp * np2(E + 1) > TRITON_MAX_NUMEL


def arms_for(R):
    return tuple(a for a in ARMS if not (a == "T1" and R > PAIRWISE_MAX_R))


def arm_elems(arm, E, R):
    """The largest tile a Triton arm's kernel builds at (E, R), in elements, as ``build_group_tiles_fused`` sizes it
    (``int4_b32.py`` 897-909, 991-1020): T1 ``[EB, RB]``; T2 its hit tile ``[EB, RB]`` or ``[EB, RCHUNK]`` and the tile slots
    ``[EB, MAXT]``; T3 its select tile ``[EBP, HB]``, its row chunks and its slots. T4 runs no Triton kernel: 0."""
    eb, rb, maxt = np2(E), np2(R), np2(-(-R // BM) + 1)
    if arm == "T1":
        return eb * max(rb, maxt)
    if arm == "T2":
        rch = rb if eb * rb <= CUMSUM_TILE_ELEMS else min(rb, max(16, CUMSUM_TILE_ELEMS // eb))
        return eb * max(rch, maxt)
    if arm == "T3":
        ebp, hb = np2(-(-E // PROGRAMS)), np2(E + 1)
        return max(ebp * hb, ebp * min(rb, max(16, CUMSUM_TILE_ELEMS // ebp)), ebp * maxt)
    return 0


def refusal_predicted(arm, E, R):
    return (arm == "T1" and t1_refused(E, R)) or (arm == "T3" and t3_refused(E))


def skipped(arm, E, R):
    """Not attempted: its largest tile is past ``SKIP_ABOVE`` and Triton is not predicted to refuse it (a refusal is
    attempted: Triton refuses before it compiles anything). ESCALE-PREREG.md, "The instrument"."""
    return arm_elems(arm, E, R) > SKIP_ABOVE and not refusal_predicted(arm, E, R)


def guarded(arm, E, R):
    """Its first call compiles in a child process under ``COMPILE_S``."""
    return GUARD_ABOVE < arm_elems(arm, E, R) <= SKIP_ABOVE and not refusal_predicted(arm, E, R)


def rotation(arms, r):
    """Rep r's replay order: the arms rotated by r positions, so their places spread over the reps."""
    k = r % len(arms)
    return list(arms[k:]) + list(arms[:k])


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def _med(xs):
    xs = [x for x in (xs or []) if _num(x)]
    return statistics.median(xs) if xs else None


# --------------------------------------------------------------------------- the receipts

def load(run_dir):
    rec = {"tables": {}, "gemm": {}, "missing": []}
    rd = os.path.join(run_dir, "receipts")
    for kind, E in TABLE_PROCS:
        p = os.path.join(rd, f"tables_{kind}_{E}.json")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                rec["tables"][(kind, E)] = json.load(f)
        else:
            rec["missing"].append(os.path.basename(p))
    for fam in GEMM_PROCS:
        p = os.path.join(rd, f"gemm_{fam}.json")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                rec["gemm"][fam] = json.load(f)
        else:
            rec["missing"].append(os.path.basename(p))
    return rec


def receipt_faults(r):
    """Why a receipt cannot be read at all (an empty list when it can)."""
    out = []
    if r.get("lane") != LANE:
        out.append("not an ESCALE receipt")
    if tuple(r.get("cc") or ()) != CC:
        out.append(f"compute capability {r.get('cc')} is not sm_120")
    if "RTX 5090" not in str(r.get("device", "")):
        out.append(f"device {r.get('device')!r} is not an RTX 5090")
    if r.get("gnf4_commit") != GNF4_PIN:
        out.append(f"grouped-nf4-gemm {r.get('gnf4_commit')} is not the pin")
    if r.get("torch") != TORCH_PIN or r.get("triton") != TRITON_PIN:
        out.append(f"torch {r.get('torch')} / triton {r.get('triton')} are not the image's pins")
    return out


def cell(tables, kind, E, B):
    r = tables.get((kind, E))
    if not r or receipt_faults(r):
        return None
    for c in r.get("cells", []):
        if c.get("B") == B:
            return c
    return None


def arm_ok(c, arm):
    """An arm's numbers are read only when it ran, its tables were the reference's integers, and its record is whole."""
    if c is None:
        return None
    a = (c.get("arms") or {}).get(arm)
    if not a or a.get("error") or a.get("identical") is not True:
        return None
    return a


def kernel_time(a, arm):
    """An arm's kernel time in a cell (ESCALE-PREREG-AMENDMENT-1.md): the median duration over the records of its kernel the
    profiler delivered in the 20 profiled calls, read from the raw per-kernel record (``kernels``: count, total, median) when
    there are at least ``MIN_KERNEL_RECORDS`` and at most ``PROF_CALLS`` of them; else None. The stored ``kernel_us`` is never
    read: ``escale-5090-1`` stored null where the profiler had delivered 19."""
    k = KERNEL_OF.get(arm)
    rec = (a or {}).get("kernels") or {}
    if k is None or not isinstance(rec.get(k), (list, tuple)) or len(rec[k]) != 3:
        return None
    n, _total, med = rec[k]
    ok = isinstance(n, int) and not isinstance(n, bool) and MIN_KERNEL_RECORDS <= n <= PROF_CALLS and _num(med)
    return med if ok else None


def kernel_us(c, arm):
    a = arm_ok(c, arm)
    return kernel_time(a, arm) if a else None


def self_pair_ok(c):
    """The cell's graph instrument: the self-pair's per-rep ratio to the arm it copies, median within the bar."""
    if c is None:
        return False
    s = (c.get("arms") or {}).get("S")
    if not s:
        return False
    ref = arm_ok(c, s.get("of"))
    if not ref:
        return False
    rs = [x / y for x, y in zip(s.get("graph_us") or [], ref.get("graph_us") or []) if _num(x) and _num(y)]
    return len(rs) == REPS and abs(statistics.median(rs) - 1.0) <= SELF_PAIR_MAX


def graph_ratio_why(c, num, den):
    """``(ratio, why)``: the median over the paired reps of num's per-call graph time over den's, or None with VOID (an
    arm did not run, or its tables differ) or UNTESTED (the reps are not whole, or the self-pair is outside its bar)."""
    a, b = arm_ok(c, num), arm_ok(c, den)
    if not (a and b):
        return None, "VOID"
    rs = [x / y for x, y in zip(a.get("graph_us") or [], b.get("graph_us") or []) if _num(x) and _num(y)]
    if len(rs) != REPS or not self_pair_ok(c):
        return None, "UNTESTED"
    return statistics.median(rs), None


def graph_ratio(c, num, den):
    return graph_ratio_why(c, num, den)[0]


def graph_us(c, arm):
    a = arm_ok(c, arm)
    return _med(a.get("graph_us")) if a and len(a.get("graph_us") or []) == REPS else None


# --------------------------------------------------------------------------- the GEMM arm

def gemm_cell(gemm, fam, kind, E):
    r = gemm.get(fam)
    if not r or receipt_faults(r):
        return None
    for c in r.get("cells", []):
        if c.get("kind") == kind and c.get("E") == E:
            return c
    return None


def gemm_ratio(c, num, den, pair=True):
    """Median over the reps of (num's median replay / den's median replay); None unless every rep is whole and every arm
    kept F's outputs bit for bit (and, with ``pair``, F over F2 within its bar)."""
    if pair:
        return gemm_ratio_why(c, num, den)[0]
    if c is None or not all((c.get("identical") or {}).get(a) is True for a in GEMM_ARMS if a != "F"):
        return None
    reps = c.get("reps") or []
    if len(reps) != GEMM_REPS:
        return None
    rs = []
    for rep in reps:
        ms = rep.get("ms") or {}
        xs, ys = ms.get(num) or [], ms.get(den) or []
        if len(xs) != GEMM_ITERS or len(ys) != GEMM_ITERS or not all(_num(v) for v in xs + ys):
            return None
        rs.append(statistics.median(xs) / statistics.median(ys))
    return statistics.median(rs)


def gemm_ratio_why(c, num, den):
    """``(ratio, why)``: VOID when the cell is missing, an arm moved a bit, or a table failed its check against the host
    reference; UNTESTED when the reps are not whole or the self-pair F over F2 is outside its bar."""
    if c is None or not all((c.get("identical") or {}).get(a) is True for a in GEMM_ARMS if a != "F"):
        return None, "VOID"
    if c.get("table_faults"):
        return None, "VOID"
    r, sp = gemm_ratio(c, num, den, pair=False), gemm_ratio(c, "F", "F2", pair=False)
    if r is None or sp is None or abs(sp - 1.0) > GEMM_SELF_PAIR_MAX:
        return None, "UNTESTED"
    return r, None


def dead_floor(c):
    """P4b's floor for a cell: 1 + (dead programs per replay) x P155's 92.2 ps / (the live prefix's median replay)."""
    k_ms = _med([_med((rep.get("ms") or {}).get("K")) for rep in c.get("reps") or []])
    dead = c.get("dead_programs")
    if not (_num(k_ms) and isinstance(dead, int) and dead >= 0):
        return None
    return 1.0 + dead * P4_DEAD_PS * 1e-9 / k_ms


# --------------------------------------------------------------------------- the verdict

_RANK = {"HELD": 0, "FALSIFIED": 1, "UNTESTED": 2, "VOID": 3}


def _worst(*gs):
    """A prediction of several cells: VOID if any is, else UNTESTED if any is, else FALSIFIED if any is, else HELD."""
    return max(gs, key=lambda g: _RANK[g])


def _grade(v, lo, hi):
    if v is None:
        return "VOID"
    return "HELD" if lo <= v <= hi else "FALSIFIED"


def verdict(rec):
    T, G = rec["tables"], rec["gemm"]
    out = {"lane": LANE, "issue": ISSUE, "missing": list(rec["missing"]), "faults": {}, "identity_failures": [],
           "predictions": {}, "rules": {}, "reported": {}}
    for (kind, E), r in sorted(T.items()):
        f = receipt_faults(r)
        if f:
            out["faults"][f"tables_{kind}_{E}"] = f
        for c in r.get("cells", []):
            for arm, a in (c.get("arms") or {}).items():
                if arm != "S" and a.get("identical") is False:
                    out["identity_failures"].append({"kind": kind, "E": E, "B": c.get("B"), "arm": arm,
                                                     "mismatch": a.get("mismatch")})
    for fam, r in sorted(G.items()):
        f = receipt_faults(r)
        if f:
            out["faults"][f"gemm_{fam}"] = f
        for c in r.get("cells", []):
            for arm, ok in (c.get("identical") or {}).items():
                if ok is not True:
                    out["identity_failures"].append({"family": fam, "kind": c.get("kind"), "E": c.get("E"), "arm": arm})
    P = out["predictions"]

    # P0: replication at E = 128 (fixed routing, T1's kernel median)
    p0 = {}
    for R, (lo, hi) in P0_BARS.items():
        v = kernel_us(cell(T, "fixed", 128, R // TOPK), "T1")
        p0[str(R)] = {"us": v, "bar": [lo, hi], "grade": _grade(v, lo, hi)}
    g0 = [x["grade"] for x in p0.values()]
    P["P0"] = {"cells": p0, "grade": "VOID" if "VOID" in g0 else ("FALSIFIED" if "FALSIFIED" in g0 else "HELD")}
    stop = P["P0"]["grade"] != "HELD"
    why = f"P0 {P['P0']['grade']}: the read stops (ESCALE-PREREG.md, P0)"      # read by gated(), D1 and D2: never reassigned

    def gated(d):
        if stop:
            d["measured_grade"], d["grade"], d["why"] = d["grade"], "UNTESTED", why
        return d

    # P1: E = 256 over E = 128, T1, fixed, R = 128 and 256 (kernel medians, the box's own)
    p1 = {}
    for R in (128, 256):
        a = kernel_us(cell(T, "fixed", 256, R // TOPK), "T1")
        b = kernel_us(cell(T, "fixed", 128, R // TOPK), "T1")
        ratio = a / b if a and b else None
        p1[str(R)] = {"us_256": a, "us_128": b, "ratio": ratio}
    rs = {R: x["ratio"] for R, x in p1.items()}
    readable = [r for r in rs.values() if r is not None]
    if any(r > CLIFF_RATIO for r in readable):                    # recorded whatever the grade, from any readable ratio
        cliff = True
    else:
        cliff = False if len(readable) == len(rs) else None       # None: an unreadable ratio could hide one
    if len(readable) < len(rs):
        g = "VOID"
    else:
        g = "HELD" if all(rs[str(R)] >= P1_MIN[R] for R in P1_MIN) else "FALSIFIED"
    P["P1"] = gated({"cells": p1, "min": {str(k): v for k, v in P1_MIN.items()}, "cliff_above": CLIFF_RATIO,
                     "cliff": cliff, "grade": g})

    # P2: the compile refusals (T1 by Triton's element limit, T3 by its select tile) and T1 at E = 4096, R = 32
    cells2 = {}
    for E in EXPERTS:
        for B in BATCHES:
            R = B * TOPK
            c = cell(T, "fixed", E, B)
            for arm in ("T1", "T3"):
                if (arm == "T1" and R > PAIRWISE_MAX_R) or skipped(arm, E, R):
                    continue
                predicted = refusal_predicted(arm, E, R)
                a = (c.get("arms") or {}).get(arm) if c else None
                if a is None or a.get("compile_timeout") or a.get("skipped"):
                    g = "VOID" if predicted else "NOT_READ"
                elif predicted:
                    g = "HELD" if a.get("refused") else "FALSIFIED"
                else:
                    g = "FALSIFIED" if a.get("error") else "HELD"
                cells2[f"{arm}|{E}|{R}"] = {"predicted_refusal": predicted, "refused": bool(a and a.get("refused")),
                                            "error": a.get("error") if a else None, "grade": g}
    read = [x["grade"] for x in cells2.values() if x["grade"] != "NOT_READ"]
    p2a = _worst(*read) if read else "VOID"
    v4096 = kernel_us(cell(T, "fixed", 4096, 4), "T1")
    p2b = "VOID" if v4096 is None else ("HELD" if v4096 >= P2_E4096_R32_MIN_US else "FALSIFIED")
    P["P2"] = gated({"refusals": {"grade": p2a, "cells": cells2},
                     "t1_4096_32": {"us": v4096, "min": P2_E4096_R32_MIN_US, "grade": p2b},
                     "grade": _worst(p2a, p2b)})

    # P3: T3 against T1 at E = 256, R = 256; T4 flat in E (graph basis)
    r31, why31 = graph_ratio_why(cell(T, "fixed", 256, 32), "T3", "T1")
    flat, gfl = {}, "HELD"
    for R in (128, 256):
        hi, lo = cell(T, "fixed", 16384, R // TOPK), cell(T, "fixed", 128, R // TOPK)
        a, b = graph_us(hi, "T4"), graph_us(lo, "T4")
        if not (a and b):
            flat[str(R)], g = None, "VOID"
        elif not (self_pair_ok(hi) and self_pair_ok(lo)):
            flat[str(R)], g = None, "UNTESTED"
        else:
            flat[str(R)] = a / b
            g = "HELD" if a / b <= P3_T4_FLAT_MAX else "FALSIFIED"
        gfl = _worst(gfl, g)
    g31 = why31 or ("HELD" if r31 <= P3_T3_OVER_T1_MAX else "FALSIFIED")
    P["P3"] = gated({"t3_over_t1": {"ratio": r31, "max": P3_T3_OVER_T1_MAX, "grade": g31},
                     "t4_flat": {"ratios": flat, "max": P3_T4_FLAT_MAX, "grade": gfl},
                     "grade": _worst(g31, gfl)})

    # P4: compaction (F over K) at E = 128 and 256 (bars), and the dead-program floor at E = 4096 and 16384
    p4 = {}
    for fam in GEMM_PROCS:
        for E in EXPERTS:
            c = gemm_cell(G, fam, "fixed", E)
            r, why4 = gemm_ratio_why(c, "F", "K")
            row = {"ratio": r, "cap_ratio": gemm_ratio_why(c, "F", "C")[0], "self_pair": gemm_ratio(c, "F", "F2", pair=False)}
            if (fam, E) in P4_BARS:
                lo, hi = P4_BARS[(fam, E)]
                row.update(bar=[lo, hi], grade=why4 or _grade(r, lo, hi))
            elif E >= 4096:
                fl = dead_floor(c) if c else None
                row.update(floor=fl, grade=why4 or ("VOID" if fl is None else ("HELD" if r >= fl else "FALSIFIED")))
            else:
                row["grade"] = "REPORTED"
            p4[f"{fam}|{E}"] = row
    gs = [x["grade"] for x in p4.values() if x["grade"] != "REPORTED"]
    P["P4"] = gated({"cells": p4, "grade": _worst(*gs)})

    # D1: a fix lane for the served builder at E = 256 (cliff, or the share of Qwen3.6's 16-row step)
    R_ = out["rules"]
    t = kernel_us(cell(T, "fixed", 256, 16), "T1")
    cliff = P["P1"].get("cliff")
    if stop:
        d1 = {"decision": "UNTESTED", "why": why}
    elif t is None and cliff is not True:
        d1 = {"decision": "UNTESTED", "why": "T1 at E = 256 and 128 rows is not readable"}
    elif cliff is None and t < D1_US:
        d1 = {"decision": "UNTESTED", "why": "under the threshold, and P1 is VOID: a cliff cannot be ruled out"}
    else:
        fire = cliff is True or t >= D1_US
        best = None
        for arm in ("T2", "T3", "T4"):
            rr = graph_ratio(cell(T, "fixed", 256, 16), arm, "T1")
            if rr is not None and (best is None or rr < best[1]):
                best = (arm, rr)
        d1 = {"decision": "REGISTER_FIX_LANE" if fire else "NO_ACTION", "us": t, "threshold_us": D1_US,
              "us_256_rows_reported": kernel_us(cell(T, "fixed", 256, 32), "T1"),
              "share": None if t is None else QWEN36_LAYERS * t / (QWEN36_STEP_MS * 1000.0),
              "cliff": cliff is True, "fastest_alternative": best}
    R_["D1"] = d1

    # D2: compaction at E = 256 on Qwen3.6's shapes (the family served at E = 256)
    c = gemm_cell(G, "qwen36", "fixed", 256)
    r = gemm_ratio(c, "F", "K")
    if stop:
        R_["D2"] = {"decision": "UNTESTED", "why": why}
    elif r is None:
        R_["D2"] = {"decision": "UNTESTED", "why": "the E = 256 Qwen3.6 cell is not readable"}
    else:
        rc = gemm_ratio(c, "F", "C")
        R_["D2"] = {"decision": "NO_ACTION" if r < D2_RATIO else "REGISTER_DEAD_TILE_LANE", "ratio": r,
                    "cap_ratio": rc, "cap_recovers": (None if rc is None or r <= 1.0 else (rc - 1.0) / (r - 1.0))}

    # D3: a latent refusal (reported): the served call at E > 8,192 and 128 rows does not compile
    refused = sorted(k for k, x in cells2.items() if k.startswith("T1|") and x["refused"])
    R_["D3"] = {"t1_refused_cells": refused, "decision": "REPORT_GUARD" if refused else "NONE"}

    # reported, never graded: every arm's numbers per cell, both routings
    rep = out["reported"]
    for (kind, E), r in sorted(T.items()):
        for c in r.get("cells", []):
            for arm in ARMS:
                a = (c.get("arms") or {}).get(arm)
                if a:
                    rep[f"{kind}|{E}|{c.get('B') * TOPK}|{arm}"] = {
                        "kernel_us": a.get("kernel_us"), "dev_us": a.get("dev_us"), "graph_us": _med(a.get("graph_us")),
                        "refused": a.get("refused"), "identical": a.get("identical"),
                        "compiled": a.get("compiled"), "self_pair_ok": self_pair_ok(c)}
    for fam, r in sorted(G.items()):
        for c in r.get("cells", []):
            rep[f"gemm|{fam}|{c.get('kind')}|{c.get('E')}"] = {
                "F_over_K": gemm_ratio(c, "F", "K"), "F_over_C": gemm_ratio(c, "F", "C"),
                "F_over_F2": gemm_ratio(c, "F", "F2"), "dead_programs": c.get("dead_programs")}
    return out


# --------------------------------------------------------------------------- self-test

def self_test():
    """The rules on a hand-built run (tests/test_escale_reduce.py holds the full set, with its mutants)."""
    assert abs(D1_US - 17.595) < 1e-9, D1_US
    assert t1_refused(16384, 128) and not t1_refused(16384, 64) and not t1_refused(4096, 256)
    assert t3_refused(4096) and t3_refused(16384) and not t3_refused(512)
    assert [(E, R) for E in EXPERTS for R in (8, 16, 32, 64, 128, 256) if skipped("T1", E, R)] == [
        (4096, 64), (4096, 128), (4096, 256), (16384, 16), (16384, 32), (16384, 64)]
    assert [(E, R) for E in EXPERTS for R in (8, 16, 32, 64, 128, 256, 512) if guarded("T2", E, R)] == [
        (4096, 256), (16384, 8)]
    assert cap(128, 256) == 128 and cap(8, 128) == 8 and budget(128, 256) == 264
    assert rotation(["a", "b", "c"], 4) == ["b", "c", "a"]
    k = {"kernels": {"_tile_table_r1": [19, 150.56, 7.936]}, "kernel_us": None}            # escale-5090-1, E = 128, 128 rows
    assert kernel_time(k, "T1") == 7.936 and kernel_time(k, "T3") is None and kernel_time(k, "T4") is None
    print("escale_reduce self-test OK (8 cases)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        self_test()
        return 0
    if not a.run_dir:
        ap.error("RUN_DIR is required")
    v = verdict(load(a.run_dir))
    with open(os.path.join(a.run_dir, "escale_verdict.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(v, f, indent=1, sort_keys=True)
    print("ESCALE_VERDICT " + json.dumps({k: v["predictions"][k]["grade"] for k in v["predictions"]}
                                         | {k: v["rules"][k]["decision"] for k in v["rules"]}
                                         | {"missing": len(v["missing"]), "identity_failures": len(v["identity_failures"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
