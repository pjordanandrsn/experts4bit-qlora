#!/usr/bin/env python3
"""xn3_box.py -- lane XN3's BOX script (bench/xn3/XN3-PREREG.md, #2253). XMB's box (``bench/xmb/xmb_box.py``) with K draws an
arm in place of two: one process, one load, XMB's warm-up, then K rounds of ``layer_major_step(..., moe_group=g)`` for g = 1, 2,
4 (odd rounds in that order, even rounds reversed), then two REPORTING draws at g = 1 with the deterministic token gather.

Everything but the arm list comes from XMB's box by import, unchanged: ``load``, ``warmup``, ``reset``, ``run_steps``,
``heldout``, the gradient comparison and the version record (and, through it, P140's fixture functions). Two named
substitutions:

- the arm list and the recipe record are ``xn3_reduce.tags()`` and ``xn3_reduce.RECIPE`` (one source for box and reducer);
- XMB's kernel census gains one counter, e4b's ``FAST_TRAIN_STATS["det_gather"]`` (training forwards whose token gather took
  the deterministic backward), so every step records whether it ran the default gather.

An arm keeps every step's four losses (XMB's box kept step 0's only) and its held-out loss as hex too.

    python xn3_box.py --model DIR --data data.json --outdir DIR [--revision SHA]
    python xn3_box.py --self-test
"""
import argparse
import gc
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", "xmb"), os.path.join(HERE, "..", "p140")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import xmb_box as X  # noqa: E402  (XMB's box, unchanged)
import xn3_reduce as R  # noqa: E402  (the arm list and the recipe)

P = X.P
DET_ENV = "E4B_TRAIN_DET_GATHER"
_XMB_KERNEL_COUNTERS = X.kernel_counters


def kernel_counters():
    """XMB's census plus e4b's deterministic-gather count (0 where e4b's fast path is absent)."""
    out = _XMB_KERNEL_COUNTERS()
    try:
        from experts4bit_qlora.engines import fast
        out["FAST_TRAIN_STATS"] = {"det_gather": int(fast.FAST_TRAIN_STATS["det_gather"])}
    except Exception:
        out["FAST_TRAIN_STATS"] = {}
    return out


X.kernel_counters = kernel_counters          # run_steps looks the census up by name at each step


def recipe():
    return dict(R.RECIPE)


def run_arm(tag, g, model, named, snapshot, snap_hash, handles, plan, held, pad_id, device, ref_holder, common, mem_baseline,
            outdir, catch_all=False):
    """One arm, as XMB's box runs one (``xmb_box.run``'s loop body), keeping every step's losses."""
    import bitsandbytes as bnb
    import torch

    X.reset(model, named, snapshot, handles)
    start_hash = P.adapter_hash([p for _, p in named])
    mem_at_start = X._allocated()
    opt = (bnb.optim.AdamW8bit if device == "cuda" else torch.optim.AdamW)([p for _, p in named], lr=P.LR)
    steps = []
    out = {**common, "tag": tag, "moe_group": g, "adapter_sha_at_start": start_hash, "adapter_sha_snapshot": snap_hash,
           "mem_at_start": mem_at_start, "mem_baseline": mem_baseline, "steps": steps,
           "det_gather_env": os.environ.get(DET_ENV)}
    try:
        X.run_steps(model, plan, pad_id, device, g, handles, opt, steps, named, ref_holder)
        out["step0_losses"] = steps[0]["losses"]
        out["step0_hex"] = steps[0]["losses_hex"]
        out["heldout"] = X.heldout(model, held, pad_id, device)
        out["heldout_hex"] = float(out["heldout"]).hex()
    except torch.cuda.OutOfMemoryError as e:
        out["oom"] = f"step {len(steps)}: {str(e)[:300]}"
    except Exception as e:                  # only the REPORTING draws catch everything; a main arm's raise ends the run
        if not catch_all:
            raise
        out["error"] = {"type": type(e).__name__, "message": str(e)[:600], "step": len(steps)}
    with open(os.path.join(outdir, f"arm_{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("XN3_ARM " + json.dumps({k: out.get(k) for k in ("tag", "moe_group", "heldout", "oom", "error")}), flush=True)
    del opt
    gc.collect()
    return out


def run(a):
    from experts4bit_qlora.engines import ckpt_offload

    os.environ.pop(DET_ENV, None)           # the runner refuses the variable; the main arms take the default gather
    device = "cuda" if (X._cuda() and not a.smoke) else "cpu"
    import time
    t0 = time.perf_counter()
    tok, pad_id, model, n_fast, handles = X.load(a.model, device, a.smoke)
    load_s = round(time.perf_counter() - t0, 1)
    print("XN3_LOAD " + json.dumps({"seconds": load_s, "n_fast": n_fast, "n_offloaded": len(handles)}), flush=True)
    with open(a.data) as f:
        rows = [P.encode(tok, ex) for ex in json.load(f)]
    n_steps = P.WARM + P.TIMED
    plan = P.micro_batches(rows[: n_steps * P.ACCUM * P.MB_ROWS + 4 * P.HELD_ROWS], n_steps)
    held = [r for r in rows[n_steps * P.ACCUM * P.MB_ROWS:] if any(t != -100 for t in r[1])][:P.HELD_ROWS]
    named = X.adapter_params(model)
    snapshot = [p.detach().to("cpu").clone() for _, p in named]
    snap_hash = P.adapter_hash([p for _, p in named])
    common = {"model": a.model, "versions": X._versions(a.revision), "recipe": recipe(), "n_fast": n_fast,
              "n_offloaded": len(handles), "ckpt": dict(ckpt_offload.CKPT_OFFLOAD_STATS), "load_s": load_s,
              "smoke": bool(a.smoke)}
    wu = X.warmup(model, named, snapshot, handles, plan, pad_id, device, held)
    mem_baseline = X._allocated()
    with open(os.path.join(a.outdir, "warmup.json"), "w") as f:
        json.dump({**common, **wu, "mem_baseline": mem_baseline, "adapter_sha_snapshot": snap_hash}, f, indent=1)
    if wu["error"] is not None:
        print("XN3_STOP the warm-up raised " + json.dumps(wu["error"])[:400], flush=True)
        return 0
    ref_holder = {"ref": None}
    args = (model, named, snapshot, snap_hash, handles, plan, held, pad_id, device, ref_holder, common, mem_baseline,
            a.outdir)
    tags = R.tags(a.smoke_rounds) if a.smoke and a.smoke_rounds else R.tags()
    for tag in tags:
        run_arm(tag, R.group_of(tag), *args)
    # REPORTING only, after every main arm: two g = 1 draws whose token gather takes the deterministic backward.
    os.environ[DET_ENV] = "1"
    try:
        for tag in R.DET_TAGS:
            run_arm(tag, 1, *args, catch_all=True)
    finally:
        os.environ.pop(DET_ENV, None)
    return 0


def self_test():
    n = 0
    assert R.tags()[:6] == ("G1-01", "G2-01", "G4-01", "G4-02", "G2-02", "G1-02") and len(R.tags()) == 3 * R.K == 36
    assert [R.group_of(t) for t in R.tags()[:3]] == [1, 2, 4] and R.DET_TAGS == ("D1a", "D1b")
    n += 1
    assert (P.SEQ, P.MB_ROWS, P.ACCUM, P.WARM, P.TIMED, P.HELD_ROWS) == (2048, 2, 4, 2, 32, 16)
    assert (P.SEED, P.LR, P.R, P.ALPHA) == (3407, 2e-4, 16, 16)
    rec = recipe()
    assert {k: rec[k] for k in ("seq", "mb_rows", "accum", "warm", "timed", "seed", "lr", "r", "alpha", "held_rows")} == {
        "seq": P.SEQ, "mb_rows": P.MB_ROWS, "accum": P.ACCUM, "warm": P.WARM, "timed": P.TIMED, "seed": P.SEED, "lr": P.LR,
        "r": P.R, "alpha": P.ALPHA, "held_rows": P.HELD_ROWS}
    n += 1
    assert X.WARMUP_GROUPS == (1, 2, 4) and X.kernel_counters is kernel_counters
    k = kernel_counters()
    assert {"LORA_PATH_STATS", "PREFILL_BM_STATS", "ROUTE_STATS", "FAST_TRAIN_STATS"} <= set(k)
    n += 1
    print(f"xn3_box self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--model")
    p.add_argument("--data", help="alpaca rows as a JSON list (the staged slice)")
    p.add_argument("--outdir")
    p.add_argument("--revision", default=None, help="the model revision, recorded")
    p.add_argument("--smoke", action="store_true", help="the kit's CPU rehearsal: never a reading")
    p.add_argument("--smoke-rounds", type=int, default=0, help="with --smoke only: run this many rounds (the CI rehearsal)")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.smoke_rounds and not a.smoke:
        p.error("--smoke-rounds needs --smoke")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
