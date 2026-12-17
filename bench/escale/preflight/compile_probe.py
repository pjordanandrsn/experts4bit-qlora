# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""ESCALE's pre-flight at USD 0 (bench/escale/ESCALE-PREREG.md, "The pre-flight"): grouped-nf4-gemm's tile-table kernels
compiled for sm_120 under triton 3.4.0 (the box image's), on a CPU host with no GPU.

For each (arm, E, R) cell: ``triton.compile`` of the specialization ``build_group_tiles_fused`` would launch (its constexprs
derived as the wrapper derives them, ``lean=True, sorted_ids=True``), then ``ptxas -v --gpu-name=sm_120a`` on the PTX for
registers, spill bytes and stack, and ``cuobjdump -sass`` for the instruction count (both ship with triton). Each cell runs in
its own subprocess under a wall limit. One JSON line per cell; ``compile_s`` is the compile's wall time on the host it ran on
(an emulated x86 CPU here: times are an upper guide, not a box's).

    PYTHONPATH=<grouped-nf4-gemm b4c44dbf>/kernel python compile_probe.py OUT.jsonl [--timeout S]
    PYTHONPATH=... python compile_probe.py --cells T1:16384:8,T2:4096:256 OUT.jsonl [--timeout S]
    PYTHONPATH=... python compile_probe.py --one ARM E R
"""
import json
import os
import re
import subprocess
import sys
import time

EXPERTS = (128, 256, 512, 4096, 16384)
ROWS = (8, 16, 32, 64, 128, 256, 512)
CUMSUM_TILE_ELEMS = 8192


def np2(n):
    return 1 << (max(1, int(n)) - 1).bit_length()


def cell_spec(arm, E, R):
    bm = 16
    budget = -(-R // bm) + E
    maxt = np2(-(-R // bm) + 1)
    if arm in ("T1", "T2"):
        if arm == "T1":
            rch = 0
        else:
            eb, rb = np2(E), np2(R)
            rch = 0 if eb * rb <= CUMSUM_TILE_ELEMS else min(rb, max(16, CUMSUM_TILE_ELEMS // eb))
        names = ["eids_ptr", "row0_ptr", "rows_ptr", "grp_ptr", "order_ptr", "counts_ptr", "sids_ptr"]
        sig = {"eids_ptr": "*i64", "row0_ptr": "*i32", "rows_ptr": "*i32", "grp_ptr": "*i32", "order_ptr": "*i64",
               "counts_ptr": "*i64", "sids_ptr": "*i64"}
        const = dict(R=R, RB=np2(R), E=E, EB=np2(E), TB=budget, BM=bm, MAXT=maxt, TBB=np2(budget), SELF_ZERO=True,
                     SIDS=True, RANK_CUMSUM=(arm == "T2"), RCHUNK=rch)
        return "_tile_table_r1", names, sig, const
    # T3: programs=4
    P = 4
    ebp = np2(-(-E // P))
    rb = np2(R)
    hb = np2(E + 1)
    tile = ebp
    names = ["eids_ptr", "row0_ptr", "rows_ptr", "grp_ptr", "order_ptr", "counts_ptr", "sids_ptr", "owners_ptr"]
    sig = {n: t for n, t in zip(names, ["*i64", "*i32", "*i32", "*i32", "*i64", "*i64", "*i64", "*i64"])}
    const = dict(R=R, RB=rb, E=E, HB=hb, EBP=ebp, TB=budget, BM=bm, MAXT=maxt,
                 RCHUNK=min(rb, max(16, CUMSUM_TILE_ELEMS // tile)), TBB=np2(budget), SELF_ZERO=True, SIDS=True,
                 HIST=True, OWNERS=False)
    return "_tile_table_cumsum_mp", names, sig, const


def one(arm, E, R):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    import int4_b32
    kname, names, sig, const = cell_spec(arm, E, R)
    fn = getattr(int4_b32, kname)
    full_sig = dict(sig)
    for n in fn.arg_names:
        if n not in full_sig:
            full_sig[n] = "constexpr"
    attrs = {(fn.arg_names.index(n),): [["tt.divisibility", 16]] for n in names}
    src = ASTSource(fn=fn, signature=full_sig, constexprs=const, attrs=attrs)
    t0 = time.time()
    out = {"arm": arm, "E": E, "R": R, "kernel": kname, "const": const}
    try:
        k = triton.compile(src, target=GPUTarget("cuda", 120, 32), options={"num_warps": 4})
    except Exception as e:  # noqa: BLE001
        out.update(ok=False, error=f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}",
                   compile_s=round(time.time() - t0, 1))
        return out
    out["compile_s"] = round(time.time() - t0, 1)
    out["shared"] = getattr(k.metadata, "shared", None)
    ptx = k.asm["ptx"]
    out["ptx_lines"] = ptx.count("\n")
    from triton.backends.nvidia.compiler import get_ptxas
    p = "/tmp/escale_probe.ptx"
    open(p, "w").write(ptx)
    r = subprocess.run([get_ptxas().path, "-v", "--gpu-name=sm_120a", p, "-o", "/tmp/escale_probe.o"], capture_output=True,
                       text=True)
    log = r.stderr
    m = re.search(r"Used (\d+) registers", log)
    out["n_regs"] = int(m.group(1)) if m else None
    m = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log)
    out["spill_stores"], out["spill_loads"] = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    m = re.search(r"(\d+) bytes stack frame", log)
    out["stack"] = int(m.group(1)) if m else None
    open("/tmp/escale_probe.cubin", "wb").write(k.asm["cubin"])
    from triton.backends.nvidia.compiler import get_ptxas
    cuobj = os.path.join(os.path.dirname(get_ptxas().path), "cuobjdump")
    r = subprocess.run([cuobj, "-sass", "/tmp/escale_probe.cubin"], capture_output=True, text=True)
    out["sass_instr"] = len(re.findall(r"/\*[0-9a-f]{4,}\*/\s+[A-Z@]", r.stdout))
    out["ok"] = True
    return out


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        arm, E, R = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        print("PROBE " + json.dumps(one(arm, E, R)), flush=True)
        return
    args = sys.argv[1:]
    chosen = None
    if args[:1] == ["--cells"]:
        chosen = [(a, int(e), int(r)) for a, e, r in (c.split(":") for c in args[1].split(","))]
        args = args[2:]
    out = args[0]
    timeout = int(args[2]) if len(args) > 2 and args[1] == "--timeout" else 900
    cells = []
    for E in EXPERTS:                       # the served builder first, at every cell it takes
        for R in ROWS:
            if R <= 256:
                cells.append(("T1", E, R))
    for E in EXPERTS:                       # the cumsum arms at the wide rows
        for R in (128, 256, 512):
            cells.append(("T2", E, R))
            cells.append(("T3", E, R))
    order = {128: 0, 256: 1, 512: 2, 4096: 3, 16384: 4}
    cells.sort(key=lambda c: (order[c[1]] >= 3, c[0] != "T1", order[c[1]], c[2]))
    if chosen is not None:
        cells = chosen
    with open(out, "a") as f:
        for arm, E, R in cells:
            t0 = time.time()
            try:
                r = subprocess.run([sys.executable, __file__, "--one", arm, str(E), str(R)], capture_output=True,
                                   text=True, timeout=timeout)
                line = [ln for ln in r.stdout.splitlines() if ln.startswith("PROBE ")]
                rec = json.loads(line[-1][6:]) if line else {"arm": arm, "E": E, "R": R, "ok": False,
                                                              "error": "no record: " + r.stderr[-300:]}
            except subprocess.TimeoutExpired:
                rec = {"arm": arm, "E": E, "R": R, "ok": False, "error": f"TIMEOUT after {timeout} s"}
            rec["wall_s"] = round(time.time() - t0, 1)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(json.dumps({k: rec.get(k) for k in ("arm", "E", "R", "ok", "n_regs", "spill_stores", "shared",
                                                     "compile_s", "error")}), flush=True)


if __name__ == "__main__":
    main()
