# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane ESCALE's measurement (bench/escale/ESCALE-PREREG.md, experts4bit-qlora#2226), one process per invocation.

``tables``: grouped-nf4-gemm's decode tile builders at one expert count E and one routing kind, every batch of the sweep:
- T1 ``build_group_tiles_fused(ids, E, 16, lean=True, sorted_ids=True)``, the call e4b serves at <= 256 routed rows
  (``hot_residency.py`` 1323-1326); T2 the same with ``rank="cumsum"``; T3 with ``rank="cumsum", programs=4``; T4 the
  chained ``build_group_tiles_device(ids, E, 16)`` and ``ids.index_select(0, order)``;
- per arm: the first call (Triton's compile, or its refusal), the compiled variants' registers, spills and shared memory,
  the six tables against an independent CPU reference (``torch.equal``), the per-call device time under
  ``torch.profiler`` (PROF_CALLS eager calls), and the per-call time in a CUDA graph of CALLS calls, replayed REPS times in
  rotated order beside a self-pair S (a second graph of the cell's reference arm).

``gemm``: K25 (``nf4_smallm.gemm_nf4_grouped_smallm``) at one family's shapes and its served plan, read from the installed
e4b, over the 128-row (B = 16) tile table at every E: the full table F (``ceil(R/16) + E`` slots), F again (F2, the
self-pair), its live prefix K and the table capped at R slots C; both projections of every layer in one graph per arm.

The registered constants and the rotation come from the staged ``escale_reduce.py``. Every device tensor is made on the
host and moved by ``to_dev``.

    python escale_measure.py tables --kind fixed --experts 256 --out receipts/tables_fixed_256.json
    python escale_measure.py gemm --family qwen36 --out receipts/gemm_qwen36.json
    python escale_measure.py identity --experts 40,128,256 --batches 1,16,32,64     (interpreter or card: tables only)
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import escale_reduce as R  # noqa: E402  (the registered constants: the staged sibling)

DEV = "cuda"
NAMES = ("row0", "rows", "grp", "order", "counts", "sids")


class Poisoned(RuntimeError):
    """A failure left the CUDA context unusable; nothing after it can be timed."""


def to_dev(t):
    return t.to(DEV)


# --------------------------------------------------------------------------- routing

def pool_ids(E):
    """The 128 live experts, spread over [0, E): the same positions in the pool at every E."""
    return [(i * E) // R.POOL for i in range(R.POOL)]


def picks(seed, tokens=R.TOKENS):
    """[tokens, 8] pool indices, each token's 8 distinct (one seeded host generator)."""
    import torch
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randperm(R.POOL, generator=g)[:R.TOPK] for _ in range(tokens)])


def routing(E, B, kind, seed=R.SEED):
    """The routed ids of B tokens (int64, host): ``fixed`` maps one draw of pool indices through ``pool_ids(E)``, so
    the rows and their groups are the same at every E; ``uniform`` draws each token's 8 from all E experts."""
    import torch
    if kind == "fixed":
        pool = torch.tensor(pool_ids(E), dtype=torch.int64)
        return pool[picks(seed)[:B]].reshape(-1).contiguous()
    if kind == "uniform":
        g = torch.Generator().manual_seed(seed + 1)
        return torch.stack([torch.randperm(E, generator=g)[:R.TOPK] for _ in range(R.TOKENS)])[:B].reshape(-1).contiguous()
    raise ValueError(f"routing kind {kind!r}")


def reference(ids, E, bm=R.BM, tiles_budget=None):
    """The six tables from first principles on the host, independent of grouped-nf4-gemm: a stable sort, the counts,
    and each expert's tiles in expert order, padding slots all zero."""
    import torch
    ids = ids.cpu().to(torch.int64)
    r = ids.numel()
    tb = R.budget(r, E) if tiles_budget is None else tiles_budget
    order = torch.argsort(ids, stable=True)
    counts = torch.bincount(ids, minlength=E)
    row0, rows, grp = [0] * tb, [0] * tb, [0] * tb
    slot, off = 0, 0
    for e in torch.nonzero(counts).flatten().tolist():
        c = int(counts[e])
        for t in range(-(-c // bm)):
            row0[slot], rows[slot], grp[slot] = off + t * bm, min(bm, c - t * bm), e
            slot += 1
        off += c
    i32 = torch.int32
    return (torch.tensor(row0, dtype=i32), torch.tensor(rows, dtype=i32), torch.tensor(grp, dtype=i32), order, counts,
            ids.index_select(0, order))


def compare(got, ref):
    bad = []
    for name, x, y in zip(NAMES, got, ref):
        x = x.cpu()
        if x.dtype != y.dtype or tuple(x.shape) != tuple(y.shape) or not bool((x == y).all()):
            bad.append({"table": name, "dtype": str(x.dtype), "shape": list(x.shape),
                        "n_diff": int((x != y).sum()) if x.shape == y.shape else None})
    return bad


# --------------------------------------------------------------------------- the arms

def arm_fn(arm, ids, E):
    """The call each arm makes, returning the six tables."""
    from int4_b32 import build_group_tiles_fused
    from nf4_grouped import build_group_tiles_device
    if arm == "T1":
        return lambda: build_group_tiles_fused(ids, E, R.BM, lean=True, sorted_ids=True)
    if arm == "T2":
        return lambda: build_group_tiles_fused(ids, E, R.BM, lean=True, sorted_ids=True, rank="cumsum")
    if arm == "T3":
        return lambda: build_group_tiles_fused(ids, E, R.BM, lean=True, sorted_ids=True, rank="cumsum",
                                               programs=R.PROGRAMS)

    def t4():
        row0, rows, grp, order, counts = build_group_tiles_device(ids, E, R.BM)
        return row0, rows, grp, order, counts, ids.index_select(0, order)
    return t4


def jit_fns():
    import int4_b32
    return {"T1": int4_b32._tile_table_r1, "T2": int4_b32._tile_table_r1, "T3": int4_b32._tile_table_cumsum_mp}


def compiled_variants(fn):
    """Every compiled variant in a Triton JIT function's per-device caches (P155's reader); empty if this Triton lays
    them out differently."""
    out = {}
    try:
        for dev in getattr(fn, "device_caches", {}).values():
            cache = dev[0] if isinstance(dev, tuple) else dev
            if isinstance(cache, dict):
                out.update(cache)
    except Exception:                                  # noqa: BLE001  (reported only)
        return {}
    return out


def new_variants(fn, before):
    rows = []
    for key, k in compiled_variants(fn).items():
        if key in before:
            continue
        try:
            m = getattr(k, "metadata", None)
            rows.append({"n_regs": getattr(k, "n_regs", None), "n_spills": getattr(k, "n_spills", None),
                         "shared": getattr(m, "shared", None), "num_warps": getattr(m, "num_warps", None)})
        except Exception as e:                         # noqa: BLE001  (reported only)
            rows.append({"unread": type(e).__name__})
    return rows


def refusal(e):
    """Whether an exception is Triton refusing the specialization at compile (the element limit P2a predicts), rather
    than any other failure."""
    s = f"{type(e).__name__}: {e}"
    return "numel" in s and "exceeds triton maximum tensor numel" in s


# --------------------------------------------------------------------------- timing

def check_context():
    import torch
    try:
        torch.cuda.synchronize()
    except Exception as e:
        raise Poisoned(f"{type(e).__name__}: {str(e)[:200]}") from e


def capture(fn, warm=2):
    import torch
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        outs = fn()
    torch.cuda.synchronize()
    return gr, outs


def replay_ms(gr):
    import torch
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    gr.replay()
    e1.record()
    e1.synchronize()
    return e0.elapsed_time(e1)


def device_times(fn, n=R.PROF_CALLS):
    """``n`` eager calls under torch.profiler (CUDA activity): per kernel name [count, total µs, median µs]."""
    import torch
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    by = {}
    for ev in prof.events():
        if "CUDA" not in str(getattr(ev, "device_type", "")):
            continue
        tr = getattr(ev, "time_range", None)
        d = (tr.end - tr.start) if tr is not None else getattr(ev, "device_time", None)
        if d is None:
            continue
        by.setdefault(ev.name, []).append(float(d))
    return {k: [len(v), sum(v), statistics.median(v)] for k, v in by.items()}


def kernel_of(arm):
    return {"T1": "_tile_table_r1", "T2": "_tile_table_r1", "T3": "_tile_table_cumsum_mp"}.get(arm)


# --------------------------------------------------------------------------- receipts

def stamp(rec):
    import torch
    rec["lane"] = R.LANE
    rec["device"] = torch.cuda.get_device_name()
    rec["cc"] = list(torch.cuda.get_device_capability())
    rec["torch"] = torch.__version__
    try:
        import triton
        rec["triton"] = triton.__version__
    except Exception as e:                             # noqa: BLE001  (recorded; the reducer refuses it)
        rec["triton"] = f"unread: {type(e).__name__}"
    for dist, key in (("grouped-nf4-gemm", "gnf4_commit"), ("experts4bit-qlora", "e4b_commit")):
        try:
            rec[key] = json.loads(md.distribution(dist).read_text("direct_url.json") or "{}").get(
                "vcs_info", {}).get("commit_id")
        except Exception as e:                         # noqa: BLE001
            rec[key] = f"unread: {type(e).__name__}"
    return rec


def write(path, rec):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rec, f, indent=1)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- tables

def warm_child(kind, E, B, arm):
    """T1's first call at a guarded cell, compiled in a child process under ``COMPILE_S`` so a runaway compile costs
    that much and no more; the child leaves the kernel in Triton's cache for this process. Returns (status, message,
    seconds): ``ok``, ``refused``, ``error`` or ``timeout``."""
    import shutil
    import subprocess
    t0 = time.time()
    # the box's own `python` (escale_run.sh starts this process with it), so the child is this interpreter
    cmd = [shutil.which("python") or sys.executable, os.path.abspath(__file__), "warm", "--kind", kind, "--experts", str(E), "--batch", str(B),
           "--arm", arm]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=R.COMPILE_S)
    except subprocess.TimeoutExpired:
        return "timeout", f"compile timeout after {R.COMPILE_S} s", round(time.time() - t0, 1)
    msg = (r.stdout + r.stderr).strip().splitlines()
    status = {0: "ok", 3: "refused"}.get(r.returncode, "error")
    return status, (msg[-1][:300] if msg else ""), round(time.time() - t0, 1)


def warm_main(a):
    """The child of :func:`warm_child`: one call of one arm at one cell. Exit 0, 3 for Triton's element-limit refusal,
    1 for anything else."""
    import torch
    ids = to_dev(routing(int(a.experts), int(a.batch), a.kind))
    try:
        arm_fn(a.arm, ids, int(a.experts))()
        torch.cuda.synchronize()
    except Exception as e:                             # noqa: BLE001
        print(f"{type(e).__name__}: {str(e)[-300:]}".replace("\n", " "), flush=True)
        return 3 if refusal(e) else 1
    print("ESCALE_WARM ok", flush=True)
    return 0


def tables_cell(E, B, kind, limits):
    """One cell: every arm's first call, compile record, identity, device times; then the graph timing of the arms
    whose tables were the reference's, beside the self-pair. ``limits``: per arm, the smallest tile (elements) whose
    guarded compile ran out of time in this sweep or the fixed one; the arm is not attempted at that size or above, and a
    new timeout here lowers it."""
    import torch
    ids_h = routing(E, B, kind)
    ref = reference(ids_h, E)
    ids = to_dev(ids_h)
    Rr = ids.numel()
    c = {"B": B, "R": Rr, "kind": kind, "E": E, "budget": R.budget(Rr, E),
         "live_groups": int((ref[4] > 0).sum()), "live_tiles": int((ref[1] > 0).sum()),
         "ids_head": ids_h[:16].tolist(), "arms": {}}
    fns = jit_fns()
    calls = {}
    # predicted refusals first, so an alarm during a later compile cannot lose them; then T1..T4
    order = sorted(R.arms_for(Rr), key=lambda x: (not R.refusal_predicted(x, E, Rr), R.ARMS.index(x)))
    for arm in order:
        a = {"error": None, "refused": False, "identical": None, "elems": R.arm_elems(arm, E, Rr)}
        if R.skipped(arm, E, Rr):
            a["skipped"] = f"not attempted: its largest tile is {a['elems']} elements, past {R.SKIP_ABOVE} (ESCALE-PREREG.md)"
            c["arms"][arm] = a
            continue
        if arm in limits and a["elems"] >= limits[arm]:
            a["skipped"] = f"not attempted: a compile of {limits[arm]} elements ran out of time"
            c["arms"][arm] = a
            continue
        if R.guarded(arm, E, Rr):
            st, msg, sec = warm_child(kind, E, B, arm)
            a["guard"] = {"status": st, "s": sec}
            if st != "ok":
                a.update(error=msg, refused=(st == "refused"), compile_timeout=(st == "timeout"))
                if st == "timeout":
                    limits[arm] = min(limits.get(arm, a["elems"]), a["elems"])
                c["arms"][arm] = a
                continue
        fn = arm_fn(arm, ids, E)
        jf = fns.get(arm)
        before = set(compiled_variants(jf)) if jf is not None else set()
        t0 = time.time()
        try:
            out = fn()
            torch.cuda.synchronize()
        except Exception as e:                         # noqa: BLE001  (a refusal or failure is recorded, never fatal)
            a["error"] = f"{type(e).__name__}: {str(e)[-300:]}"            # Triton's reason ends the message
            a["refused"] = refusal(e)
            a["first_call_s"] = round(time.time() - t0, 2)
            check_context()
            c["arms"][arm] = a
            continue
        a["first_call_s"] = round(time.time() - t0, 2)
        a["compiled"] = new_variants(jf, before) if jf is not None else []
        bad = compare(out, ref)
        a["identical"] = not bad
        if bad:
            a["mismatch"] = bad
        del out
        for _ in range(R.WARM - 1):
            fn()
        torch.cuda.synchronize()
        try:
            kt = device_times(fn)
            a["kernels"] = kt
            a["dev_us"] = sum(v[1] for v in kt.values()) / R.PROF_CALLS
            k = kernel_of(arm)
            a["kernel_us"] = kt[k][2] if (k in kt and kt[k][0] == R.PROF_CALLS) else None
        except Exception as e:                         # noqa: BLE001  (the profiler is an instrument: unread, not fatal)
            a["kernels"], a["dev_us"], a["kernel_us"] = None, None, None
            a["profiler_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            check_context()
        c["arms"][arm] = a
        if a["identical"]:
            calls[arm] = fn
    if calls:
        ref_arm = next(x for x in R.ARMS if x in calls)          # T1 where it ran, else the first that did
        calls["S"] = calls[ref_arm]
        c["arms"]["S"] = {"of": ref_arm}
        order = [a for a in (*R.ARMS, "S") if a in calls]
        graphs = {}
        for arm in order:
            f = calls[arm]
            graphs[arm] = capture(lambda f=f: [f() for _ in range(R.CALLS)])
        us = {arm: [] for arm in order}
        rots = []
        for r in range(R.REPS):
            rot = R.rotation(order, r)
            rots.append(rot)
            for arm in rot:
                us[arm].append(replay_ms(graphs[arm][0]) * 1000.0 / R.CALLS)
        for arm in order:
            c["arms"][arm]["graph_us"] = us[arm]
        c["rotation"] = rots
        del graphs
    torch.cuda.empty_cache()
    return c


def tables_main(a):
    E, kind = int(a.experts), a.kind
    if E not in R.EXPERTS or kind not in R.KINDS:
        raise SystemExit(f"ESCALE_REFUSED E={E} kind={kind}: not the registered sweep")
    rec = stamp({"proc": "tables", "kind": kind, "E": E, "status": "running", "cells": []})
    t0 = time.time()
    write(a.out, rec)
    limits = {}
    sib = os.path.join(os.path.dirname(os.path.abspath(a.out)), f"tables_fixed_{E}.json")
    if kind != "fixed" and os.path.isfile(sib):            # the uniform sweep compiles the fixed sweep's specializations
        with open(sib, encoding="utf-8") as f:
            for c in json.load(f).get("cells", []):
                for arm, v in c.get("arms", {}).items():
                    if v.get("compile_timeout"):
                        limits[arm] = min(limits.get(arm, v["elems"]), v["elems"])
    rec["limits_from_fixed"] = dict(limits)
    try:
        for B in R.BATCHES:
            tc = time.time()
            c = tables_cell(E, B, kind, limits)
            c["wall_s"] = round(time.time() - tc, 1)
            rec["cells"].append(c)
            write(a.out, rec)
            print(f"ESCALE_CELL {kind} E={E} B={B} " + " ".join(
                f"{arm}={'refused' if v.get('refused') else ('skip' if v.get('skipped') else ('err' if v.get('error') else v.get('kernel_us')))}"
                f"/{v.get('identical')}" for arm, v in c["arms"].items() if arm != "S"), flush=True)
    except Poisoned as e:
        rec.update(status="poisoned", poisoned=str(e), wall_s=round(time.time() - t0, 1))
        write(a.out, rec)
        print(f"ESCALE_POISONED {e}", flush=True)
        return 32
    rec.update(status="ok", wall_s=round(time.time() - t0, 1))
    write(a.out, rec)
    print(f"ESCALE_RECEIPT tables {kind} E={E} ok {rec['wall_s']} s", flush=True)
    return 0


# --------------------------------------------------------------------------- gemm

def served_plans(model_type):
    """K25's plan and decode as e4b serves this family at the launch commit, read from the installed package (never
    retyped): ``_K25_PLAN`` under the family's ``K25_PLAN_DEFAULT_FAMILIES`` / ``K25_LUT_DEFAULT_FAMILIES`` defaults."""
    from experts4bit_qlora.engines import hot_residency as hr
    name = hr.K25_PLAN_DEFAULT_FAMILIES.get(model_type, "today")
    lut = hr.K25_LUT_DEFAULT_FAMILIES.get(model_type, "tree")
    base = {k: hr._K25_PLAN[k] for k in ("block_n", "kc", "warps", "stages")}
    gu, dn = hr._K25_PLANS[name]
    return {"name": name, "lut": lut, "dot_bf16": hr._K25_PLAN["dot_bf16"], "gu": dict(base, **gu), "dn": dict(base, **dn)}


def gemm_routing(E, kind, layer):
    """Layer ``layer``'s 128 routed rows (B = 16): fixed through the pool (one draw per layer), or uniform over E."""
    import torch
    if kind == "fixed":
        pool = torch.tensor(pool_ids(E), dtype=torch.int64)
        return pool[picks(R.SEED + 1000 + layer, R.GEMM_B)].reshape(-1).contiguous()
    g = torch.Generator().manual_seed(R.SEED + 2000 + layer)
    return torch.stack([torch.randperm(E, generator=g)[:R.TOPK] for _ in range(R.GEMM_B)]).reshape(-1).contiguous()


def gemm_tables(ids_h, E):
    """F and C (the chained builder on the device, at ``ceil(R/16) + E`` and at R slots), each checked against the host
    reference; grp remapped to the layer's live experts in id order (the store holds only those); K = F's live prefix."""
    import torch
    from nf4_grouped import build_group_tiles_device
    ids = to_dev(ids_h)
    r = ids.numel()
    out, faults = {}, []
    for arm, tb in (("F", R.budget(r, E)), ("C", R.cap(r, E))):
        row0, rows, grp, order, counts = build_group_tiles_device(ids, E, R.BM, tiles_budget=tb)
        ref = reference(ids_h, E, tiles_budget=tb)
        bad = compare((row0, rows, grp, order, counts, ids.index_select(0, order)), ref)
        if bad:
            faults.append({"table": arm, "mismatch": bad})
        live = torch.unique(ids_h)                                     # sorted
        lut = torch.zeros(E, dtype=torch.int32)
        lut[live] = torch.arange(live.numel(), dtype=torch.int32)
        grp_h = grp.cpu()
        grp_r = torch.where(rows.cpu() > 0, lut[grp_h.long()], torch.zeros_like(grp_h))
        out[arm] = (row0, rows, to_dev(grp_r.contiguous()), order)
        n = int((rows > 0).sum())
        rv = rows.cpu()
        if bool((rv[:n] <= 0).any()) or bool((rv[n:] != 0).any()):
            faults.append({"table": arm, "fault": "the live tiles are not a prefix"})
        out[arm + "_live"] = n
    n = out["F_live"]
    out["K"] = (out["F"][0][:n], out["F"][1][:n], out["F"][2][:n], out["F"][3])
    return out, faults


def gemm_main(a):
    import torch
    import nf4_smallm
    fam = a.family
    if fam not in R.FAMILIES:
        raise SystemExit(f"ESCALE_REFUSED family={fam}: not registered")
    spec = R.FAMILIES[fam]
    L, (Ngu, Kgu), (Ndn, Kdn) = spec["layers"], spec["gu"], spec["dn"]
    plan = served_plans(spec["model_type"])
    k25 = nf4_smallm.gemm_nf4_grouped_smallm
    rec = stamp({"proc": "gemm", "family": fam, "layers": L, "plan": plan, "status": "running", "cells": []})
    write(a.out, rec)
    t0 = time.time()
    g = torch.Generator().manual_seed(R.SEED + 3000)
    W, X, H = [], [], []
    for _ in range(L):                       # random NF4 bytes and fp32 absmax, 128 experts a layer, every layer distinct
        W.append({p: (to_dev(torch.randint(0, 256, (R.STORE_EXPERTS, N, K // 2), dtype=torch.uint8, generator=g)),
                      to_dev(torch.rand(R.STORE_EXPERTS, N, K // 64, generator=g) * 0.05 + 0.01))
                  for p, (N, K) in (("gu", (Ngu, Kgu)), ("dn", (Ndn, Kdn)))})
        X.append(to_dev((torch.randn(R.GEMM_B, Kgu, generator=g) / 4).to(torch.bfloat16)))
        H.append(to_dev((torch.randn(R.GEMM_B * R.TOPK, Kdn, generator=g) / 4).to(torch.bfloat16)))
    torch.cuda.synchronize()
    rec["store_s"] = round(time.time() - t0, 1)
    kw = {"lut": plan["lut"], "dot_bf16": plan["dot_bf16"]}

    def gu(li, tab):                          # the served gate_up call: token rows gathered through order
        row0, rows, grp, order = tab
        return k25(X[li], *W[li]["gu"], row0, rows, grp, order, gather_div=R.TOPK, **kw, **plan["gu"])

    def dn(li, tab):                          # the served down call: sorted rows in, stored to the caller's order
        row0, rows, grp, order = tab
        return k25(H[li], *W[li]["dn"], row0, rows, grp, None, scatter=order, **kw, **plan["dn"])

    cols = {"gu": -(-Ngu // plan["gu"]["block_n"]), "dn": -(-Ndn // plan["dn"]["block_n"])}
    rec["col_programs"] = cols
    first = True
    try:
        for kind in R.KINDS:
            for E in R.EXPERTS:
                tc = time.time()
                tabs, faults, live = [], [], []
                for li in range(L):
                    t, f = gemm_tables(gemm_routing(E, kind, li), E)
                    tabs.append(t)
                    faults += [dict(x, layer=li) for x in f]
                    live.append(t["F_live"])
                Rr = R.GEMM_B * R.TOPK
                c = {"kind": kind, "E": E, "budget": R.budget(Rr, E), "cap": R.cap(Rr, E), "live_tiles": live,
                     "table_faults": faults,
                     "dead_programs": sum((R.budget(Rr, E) - n) * (cols["gu"] + cols["dn"]) for n in live),
                     "cap_dead_programs": sum((R.cap(Rr, E) - n) * (cols["gu"] + cols["dn"]) for n in live)}
                arms = {"F": "F", "F2": "F", "K": "K", "C": "C"}
                before = set(compiled_variants(nf4_smallm._gemm_nf4_grouped_smallm)) if first else None
                graphs = {}
                for arm, which in arms.items():
                    graphs[arm] = capture(lambda which=which, tabs=tabs: [(gu(li, tabs[li][which]), dn(li, tabs[li][which]))
                                                                          for li in range(L)])
                if first:
                    rec["k25_compiled"] = new_variants(nf4_smallm._gemm_nf4_grouped_smallm, before)
                    first = False
                reps = []
                for r in range(R.GEMM_REPS):
                    rot = R.rotation(list(R.GEMM_ARMS), r)
                    ms = {arm: [] for arm in rot}
                    for _ in range(R.GEMM_ITERS):
                        for arm in rot:
                            ms[arm].append(replay_ms(graphs[arm][0]))
                    reps.append({"rotation": rot, "ms": ms})
                c["reps"] = reps
                # after the replays: each graph's outputs are what its last replay wrote (capture runs nothing)
                torch.cuda.synchronize()
                ref = graphs["F"][1]
                c["identical"] = {arm: all(torch.equal(o[0], q[0]) and torch.equal(o[1], q[1])
                                           for o, q in zip(graphs[arm][1], ref)) for arm in R.GEMM_ARMS if arm != "F"}
                c["wall_s"] = round(time.time() - tc, 1)
                del graphs, ref
                torch.cuda.empty_cache()
                rec["cells"].append(c)
                write(a.out, rec)
                med = {arm: statistics.median(statistics.median(rp["ms"][arm]) for rp in reps) for arm in R.GEMM_ARMS}
                print(f"ESCALE_GEMM {fam} {kind} E={E} " + " ".join(f"{k}={v:.3f}" for k, v in med.items())
                      + f" identical={all(c['identical'].values())}", flush=True)
    except Poisoned as e:
        rec.update(status="poisoned", poisoned=str(e), wall_s=round(time.time() - t0, 1))
        write(a.out, rec)
        return 32
    rec.update(status="ok", wall_s=round(time.time() - t0, 1))
    write(a.out, rec)
    print(f"ESCALE_RECEIPT gemm {fam} ok {rec['wall_s']} s", flush=True)
    return 0


# --------------------------------------------------------------------------- identity (interpreter or card)

def identity_main(a):
    """The identity arm alone, on whatever device the kernels run on (``TRITON_INTERPRET=1`` on a CPU): every arm's six
    tables against the host reference, both routing kinds. Prints one JSON line per cell; exit 1 on any mismatch."""
    global DEV
    import torch
    DEV = "cuda" if torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET", "0") != "1" else "cpu"
    bad = 0
    for E in [int(x) for x in a.experts.split(",")]:
        for B in [int(x) for x in a.batches.split(",")]:
            for kind in R.KINDS:
                ids_h = routing(E, B, kind)
                ref = reference(ids_h, E)
                ids = to_dev(ids_h)
                row = {"E": E, "B": B, "kind": kind, "arms": {}}
                for arm in R.arms_for(ids.numel()):
                    if a.skip_refused and ((arm == "T1" and R.t1_refused(E, ids.numel())) or
                                           (arm == "T3" and R.t3_refused(E))):
                        row["arms"][arm] = "skipped (refused at compile on a card)"
                        continue
                    try:
                        m = compare(arm_fn(arm, ids, E)(), ref)
                    except Exception as e:             # noqa: BLE001
                        row["arms"][arm] = f"error {type(e).__name__}: {str(e)[:160]}"
                        bad += 1
                        continue
                    row["arms"][arm] = "identical" if not m else m
                    bad += bool(m)
                print("ESCALE_IDENTITY " + json.dumps(row), flush=True)
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tables")
    t.add_argument("--kind", required=True)
    t.add_argument("--experts", required=True)
    t.add_argument("--out", required=True)
    gm = sub.add_parser("gemm")
    gm.add_argument("--family", required=True)
    gm.add_argument("--out", required=True)
    w = sub.add_parser("warm")
    w.add_argument("--kind", required=True)
    w.add_argument("--experts", required=True)
    w.add_argument("--batch", required=True)
    w.add_argument("--arm", required=True)
    i = sub.add_parser("identity")
    i.add_argument("--experts", default="40,128,256")
    i.add_argument("--batches", default="1,2,16,32,64")
    i.add_argument("--skip-refused", action="store_true")
    a = ap.parse_args(argv)
    return {"tables": tables_main, "gemm": gemm_main, "warm": warm_main, "identity": identity_main}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
