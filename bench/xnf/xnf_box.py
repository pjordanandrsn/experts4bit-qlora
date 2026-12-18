#!/usr/bin/env python3
"""xnf_box.py -- lane XNF's BOX script (bench/xnf/XNF-PREREG.md, #2269). One process per router: one load with FRL's switch,
XMB's warm-up, then rounds of ``layer_major_step(..., moe_group=g)`` draws, each a reset, a new optimizer, 34 steps and the
held-out loss. ``--router fp32`` runs the 36 main arms (12 rounds of g = 1, 2, 4); ``--router bf16`` runs the control (up to 12
rounds of g = 1, 4), starting a round only while ``--deadline-epoch`` leaves ``ROUND_S`` for it.

Named substitution of lane XN3's box (``bench/xn3/xn3_box.py`` on ``registration/xn3`` at ``a1e2d486``), re-typed here:

- the load is XFR's (``bench/xfr/xfr_box.py``'s ``load``, by import: XMB's load with FRL's ``Kit.switch`` between the load and
  ``gradient_checkpointing_enable``), in place of XMB's;
- the arm lists and the recipe record are ``xnf_reduce``'s, and the process's router is recorded in every record;
- each arm records, per layer, the calls its router served during the arm (FRL's ``router_evidence``, before and after);
- XN3's deterministic-gather pair is dropped; the gather counter in XMB's census is XN3's, unchanged;
- FRL's receipt (the switch's evidence) goes to ``router_<router>.json`` after the warm-up, after every complete round
  and at the end; the fp32 process exits 3 unless it ran all its rounds.

Everything else is XMB's box by import, unchanged: ``warmup``, ``reset``, ``run_steps``, ``heldout``, the gradient comparison
and the version record (and, through it, P140's fixture functions).

    python xnf_box.py --router fp32|bf16 --model DIR --data data.json --outdir DIR [--revision SHA] [--deadline-epoch S]
    python xnf_box.py --self-test
"""
import argparse
import gc
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", "xfr"), os.path.join(HERE, "..", "xmb"), os.path.join(HERE, "..", "p140"),
           os.path.join(HERE, "..", "frl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import xmb_box as X  # noqa: E402  (XMB's box, unchanged)
import xnf_reduce as R  # noqa: E402  (the arm lists, the recipe, the deadline rule)

P = X.P
DET_ENV = "E4B_TRAIN_DET_GATHER"
_XMB_KERNEL_COUNTERS = X.kernel_counters


def kernel_counters():
    """XMB's census plus e4b's deterministic-gather count (0 where e4b's fast path is absent): XN3's, unchanged."""
    out = _XMB_KERNEL_COUNTERS()
    try:
        from experts4bit_qlora.engines import fast
        out["FAST_TRAIN_STATS"] = {"det_gather": int(fast.FAST_TRAIN_STATS["det_gather"])}
    except Exception:
        out["FAST_TRAIN_STATS"] = {}
    return out


X.kernel_counters = kernel_counters          # run_steps looks the census up by name at each step


def recipe():
    return json.loads(json.dumps(R.RECIPE))


def router_calls(model):
    """Per layer, the calls the router's rebound forward has served so far (``None`` where it is not rebound)."""
    import frl_router as FR
    return [e.get("calls") for e in FR.router_evidence(model)]


def run_arm(tag, g, model, named, snapshot, snap_hash, handles, plan, held, pad_id, device, ref_holder, common, mem_baseline,
            outdir, catch_all=False):
    """One arm, as XN3's box runs one, with the router's calls counted across it."""
    import bitsandbytes as bnb
    import torch

    X.reset(model, named, snapshot, handles)
    start_hash = P.adapter_hash([p for _, p in named])
    mem_at_start = X._allocated()
    calls0 = router_calls(model)
    opt = (bnb.optim.AdamW8bit if device == "cuda" else torch.optim.AdamW)([p for _, p in named], lr=P.LR)
    steps = []
    out = {**common, "tag": tag, "moe_group": g, "adapter_sha_at_start": start_hash, "adapter_sha_snapshot": snap_hash,
           "mem_at_start": mem_at_start, "mem_baseline": mem_baseline, "steps": steps, "det_gather_env": os.environ.get(DET_ENV)}
    try:
        X.run_steps(model, plan, pad_id, device, g, handles, opt, steps, named, ref_holder)
        out["step0_losses"] = steps[0]["losses"]
        out["step0_hex"] = steps[0]["losses_hex"]
        out["heldout"] = X.heldout(model, held, pad_id, device)
        out["heldout_hex"] = float(out["heldout"]).hex()
    except torch.cuda.OutOfMemoryError as e:
        out["oom"] = f"step {len(steps)}: {str(e)[:300]}"
    except Exception as e:                  # only the control catches everything; a main arm's raise ends the run
        if not catch_all:
            raise
        out["error"] = {"type": type(e).__name__, "message": str(e)[:600], "step": len(steps)}
    calls1 = router_calls(model)
    out["router_calls"] = [None if b is None else b - (a or 0) for a, b in zip(calls0, calls1)]
    with open(os.path.join(outdir, f"arm_{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("XNF_ARM " + json.dumps({k: out.get(k) for k in ("tag", "moe_group", "heldout", "oom", "error")}), flush=True)
    del opt
    gc.collect()
    return out


def write_receipt(outdir, router, kit, done, stopped, deadline):
    """FRL's receipt and the rounds run so far, to ``router_<router>.json`` through a temporary file and a rename, so a
    process killed later leaves the last complete one."""
    path = os.path.join(outdir, f"router_{router}.json")
    with open(path + ".tmp", "w") as f:
        json.dump({"variant": router, "rounds_run": done, "stopped_by_deadline": stopped, "deadline_epoch": deadline or None,
                   "receipt": kit.receipt({})}, f, indent=1, default=str)
    os.replace(path + ".tmp", path)


def rounds_of(tags):
    """[(round, [tags])] in run order."""
    out = []
    for t in tags:
        if not out or out[-1][0] != R.round_of(t):
            out.append((R.round_of(t), []))
        out[-1][1].append(t)
    return out


def run(a):
    import xfr_box as XF
    from experts4bit_qlora.engines import ckpt_offload

    os.environ.pop(DET_ENV, None)           # the runner refuses the variable; every arm takes the default gather
    device = "cuda" if (X._cuda() and not a.smoke) else "cpu"
    t0 = time.perf_counter()
    tok, pad_id, model, n_fast, handles, kit = XF.load(a.model, device, a.smoke, a.router)
    load_s = round(time.perf_counter() - t0, 1)
    print("XNF_LOAD " + json.dumps({"router": a.router, "seconds": load_s, "n_fast": n_fast, "n_offloaded": len(handles)}),
          flush=True)
    with open(a.data) as f:
        rows = [P.encode(tok, ex) for ex in json.load(f)]
    n_steps = P.WARM + P.TIMED
    plan = P.micro_batches(rows[: n_steps * P.ACCUM * P.MB_ROWS + 4 * P.HELD_ROWS], n_steps)
    held = [r for r in rows[n_steps * P.ACCUM * P.MB_ROWS:] if any(t != -100 for t in r[1])][:P.HELD_ROWS]
    named = X.adapter_params(model)
    snapshot = [p.detach().to("cpu").clone() for _, p in named]
    snap_hash = P.adapter_hash([p for _, p in named])
    common = {"model": a.model, "versions": X._versions(a.revision), "recipe": recipe(), "router": a.router, "n_fast": n_fast,
              "n_offloaded": len(handles), "ckpt": dict(ckpt_offload.CKPT_OFFLOAD_STATS), "load_s": load_s,
              "smoke": bool(a.smoke)}
    wu = X.warmup(model, named, snapshot, handles, plan, pad_id, device, held)
    mem_baseline = X._allocated()
    with open(os.path.join(a.outdir, f"warmup_{a.router}.json"), "w") as f:
        json.dump({**common, **wu, "mem_baseline": mem_baseline, "adapter_sha_snapshot": snap_hash,
                   "router_calls_after_warmup": router_calls(model)}, f, indent=1)
    done, stopped = 0, False
    write_receipt(a.outdir, a.router, kit, done, stopped, a.deadline_epoch)
    if wu["error"] is not None:
        print("XNF_STOP the warm-up raised " + json.dumps(wu["error"])[:400], flush=True)
    else:
        ref_holder = {"ref": None}
        args = (model, named, snapshot, snap_hash, handles, plan, held, pad_id, device, ref_holder, common, mem_baseline,
                a.outdir)
        control = a.router == "bf16"
        k = a.smoke_rounds if (a.smoke and a.smoke_rounds) else (R.K_C if control else R.K)
        for r, tg in rounds_of(R.control_tags(k) if control else R.tags(k)):
            if control and a.deadline_epoch and time.time() + R.ROUND_S > a.deadline_epoch:
                stopped = True
                print(f"XNF_DEADLINE the control stops before round {r}: {R.ROUND_S} s would pass the deadline", flush=True)
                break
            outs = [run_arm(t, R.group_of(t), *args, catch_all=control) for t in tg]
            if any(o.get("oom") or o.get("error") for o in outs):
                print(f"XNF_STOP round {r} ended in an error or an OOM", flush=True)
                break
            done = r
            write_receipt(a.outdir, a.router, kit, done, stopped, a.deadline_epoch)
    write_receipt(a.outdir, a.router, kit, done, stopped, a.deadline_epoch)
    if a.router == "fp32" and done != (a.smoke_rounds if (a.smoke and a.smoke_rounds) else R.K):
        print(f"XNF_STOP the fp32 process ran {done} of its rounds: rc 3, the control does not start", flush=True)
        return 3
    return 0


def self_test():
    n = 0
    assert R.tags()[:6] == ("F1-01", "F2-01", "F4-01", "F4-02", "F2-02", "F1-02") and len(R.tags()) == 3 * R.K == 36
    assert R.control_tags()[:4] == ("B1-01", "B4-01", "B4-02", "B1-02") and len(R.control_tags()) == 2 * R.K_C == 24
    assert [r for r, _ in rounds_of(R.tags())] == list(range(1, R.K + 1))
    assert all(len(tg) == 3 for _, tg in rounds_of(R.tags())) and all(len(tg) == 2 for _, tg in rounds_of(R.control_tags()))
    n += 1
    assert (P.SEQ, P.MB_ROWS, P.ACCUM, P.WARM, P.TIMED, P.HELD_ROWS) == (2048, 2, 4, 2, 32, 16)
    assert (P.SEED, P.LR, P.R, P.ALPHA) == (3407, 2e-4, 16, 16)
    rec = recipe()
    assert {k: rec[k] for k in ("seq", "mb_rows", "accum", "warm", "timed", "seed", "lr", "r", "alpha", "held_rows")} == {
        "seq": P.SEQ, "mb_rows": P.MB_ROWS, "accum": P.ACCUM, "warm": P.WARM, "timed": P.TIMED, "seed": P.SEED, "lr": P.LR,
        "r": P.R, "alpha": P.ALPHA, "held_rows": P.HELD_ROWS}
    assert (R.ACCUM, R.MB_ROWS, R.HELD_ROWS, R.WARM, R.TIMED) == (P.ACCUM, P.MB_ROWS, P.HELD_ROWS, P.WARM, P.TIMED)
    n += 1
    assert X.WARMUP_GROUPS == (1, 2, 4) and X.kernel_counters is kernel_counters
    k = kernel_counters()
    assert {"LORA_PATH_STATS", "PREFILL_BM_STATS", "ROUTE_STATS", "FAST_TRAIN_STATS"} <= set(k)
    n += 1
    import xfr_box as XF
    import frl_router as FR
    assert XF.VARIANTS == FR.VARIANTS == ("bf16", "fp32")
    n += 1
    print(f"xnf_box self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--router", choices=("fp32", "bf16"))
    p.add_argument("--model")
    p.add_argument("--data", help="alpaca rows as a JSON list (the staged slice)")
    p.add_argument("--outdir")
    p.add_argument("--revision", default=None, help="the model revision, recorded")
    p.add_argument("--deadline-epoch", type=float, default=0.0, help="bf16 only: start no control round after this, less "
                                                                        "ROUND_S")
    p.add_argument("--smoke", action="store_true", help="the kit's CPU rehearsal: never a reading")
    p.add_argument("--smoke-rounds", type=int, default=0, help="with --smoke only: run this many rounds (the CI rehearsal)")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.smoke_rounds and not a.smoke:
        p.error("--smoke-rounds needs --smoke")
    if not a.router:
        p.error("--router is required")
    if a.deadline_epoch and a.router != "bf16":
        p.error("--deadline-epoch is the control's only")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
