#!/usr/bin/env python3
"""xmf_box.py -- lane XMF's BOX script (bench/xmf/XMF-PREREG.md, #2277). One family, one process, one load:

1. XMB's warm-up (``bench/xmb/xmb_box.py``'s ``warmup``, unchanged): the untrained held-out loss, P140's stock forward and
   backward, the gradient self-check, ``layer_major_step`` on step 0's micro-batches at g = 1, 2, 4 with the split guard;
2. the speed run (lane RPX's design, ``bench/rpx/rpx_box.py``'s ``speed_run`` and ``present`` with two named substitutions:
   the arms are ``G1`` and ``G4`` (``moe_group`` 1 and 4, no route-plan flag), and the order is ``xmf_reduce.order``): one
   trajectory of 34 steps, each step's micro-batches presented four times (each arm twice), then one optimizer step;
3. the held-out rounds (lane XN3's, ``bench/xn3/xn3_box.py``'s ``run_arm`` on registration/xn3 without its deterministic
   pair): each round runs every arm of the family's ``groups`` once (odd rounds in order, even rounds reversed), each a reset,
   a new optimizer, 34 steps at ``moe_group=g`` and the held-out loss. A round starts only if the time it is estimated to
   take fits before ``--stop-at``; otherwise the rounds stop and ``heldout_stop.json`` says so (XMF-PREREG.md, "The deadline
   rule").

Everything else is XMB's box by import, unchanged: ``load`` (P140's: bf16, r 16 / alpha 16, NF4 experts offloaded and pinned,
``enable_fast_train(dgrad=True)``), ``reset``, ``run_steps``, ``heldout``, the gradient comparison, the counters and the
version record (and, through it, P140's fixture functions). The family substitution is RPF's (``bench/rpf/rpf_box.py``'s
``_load``): the class the checkpoint loads as must be the family's, and Mixtral's ``router_jitter_noise`` must be 0.

Writes ``warmup.json``, ``speed.json``, ``arm_<tag>.json`` and ``heldout_stop.json`` into ``--outdir``.

    python xmf_box.py --family {olmoe,mixtral} --model DIR --data data.json --outdir DIR [--revision SHA] [--stop-at EPOCH]
    python xmf_box.py --self-test
"""
import argparse
import gc
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", "xmb"), os.path.join(HERE, "..", "p140")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import xmb_box as X  # noqa: E402  (XMB's box, unchanged)
import xmf_reduce as R  # noqa: E402  (the family table, the orders and the recipe)

P = X.P
#: The first round's time estimate, before any round has run: per arm, 34 steps at the speed run's median wall for that
#: moe_group (G1's for g = 2), plus this much for the reset and the held-out loss, times FIRST_ROUND_FACTOR.
ARM_OVERHEAD_S = 30.0
FIRST_ROUND_FACTOR = 1.5
LATER_ROUND_FACTOR = 1.25          # later rounds: this times the longest round so far


def load(model_dir, device, smoke, family):
    """XMB's load, then RPF's family checks."""
    tok, pad_id, model, n_fast, handles = X.load(model_dir, device, smoke)
    cls = type(model).__name__
    if cls != R.FAMILIES[family]["cls"]:
        raise SystemExit(f"XMF REFUSED: the {family} checkpoint loaded as {cls}, not {R.FAMILIES[family]['cls']}")
    if family == "mixtral" and float(getattr(model.config, "router_jitter_noise", 0) or 0) != 0:
        raise SystemExit(f"XMF REFUSED: router_jitter_noise is {model.config.router_jitter_noise}, registered 0")
    return tok, pad_id, model, n_fast, handles, cls


def _err(e):
    return {"type": type(e).__name__, "message": str(e)[:600]}


def present(model, batches, w, arm, handles, opt):
    """One presentation (RPX's): the staging and peak counters reset, then the wall over ``zero_grad`` and one
    ``layer_major_step`` at the arm's ``moe_group``, CUDA-synchronised at both ends. A raise propagates to the caller."""
    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.engines.layer_major import layer_major_step

    off.reset_offload_stats()
    X._reset_peak()
    x0, k0 = X.xmb_counters(), X.kernel_counters()
    X._sync()
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    losses = layer_major_step(model, batches, w, handles=handles, moe_group=R.group_of(arm))
    X._sync()
    wall = time.perf_counter() - t0
    x1 = X.xmb_counters()
    return {"arm": arm, "wall_s": wall, "losses": [float(x) for x in losses],
            "losses_hex": [float(x).hex() for x in losses], "stagings": len(off._stats().copies), "peak_alloc": X._peak(),
            "xmb": {k: x1[k] - x0[k] for k in x1}, "kernel": X.counter_delta(X.kernel_counters(), k0)}


def speed_run(model, named, snapshot, snap_hash, handles, plan, pad_id, device, opt_cls, common):
    """The registered speed run: one trajectory; per step the micro-batches padded once, four presentations in
    ``R.order(s)``, then one optimizer step on the last presentation's gradients. At step 0 every presentation's gradients
    are compared with ``G1_a``'s (its first presentation), after the wall. A raise is recorded and ends the run."""
    out = {**common, "steps": [], "error": None}
    where = {"step": None, "position": None, "arm": None, "draw": None}
    try:
        X.reset(model, named, snapshot, handles)
        out.update(adapter_sha_at_start=P.adapter_hash([p for _, p in named]), adapter_sha_snapshot=snap_hash,
                   mem_at_start=X._allocated())
        opt = opt_cls([p for _, p in named], lr=P.LR)
        ref = None
        for s, mbs in enumerate(plan):
            where.update(step=s, position=None, arm=None, draw=None)
            batches = [P.pad(mb, pad_id, device) for mb in mbs]
            w = P.weights_of(batches)
            step = {"step": s, "presentations": []}
            out["steps"].append(step)
            for pos, (arm, draw) in enumerate(R.order(s)):
                where.update(position=pos + 1, arm=arm, draw=draw)
                pr = {"position": pos + 1, "arm": arm, "draw": draw}
                pr.update(present(model, batches, w, arm, handles, opt))
                if s == 0:
                    if ref is None:
                        ref = X.capture_grads(named)          # the step's first presentation: G1_a
                    pr["grads_vs_ref"] = X.compare_grads(named, ref)
                    X._sync()
                step["presentations"].append(pr)
            where.update(position=None, arm=None, draw=None)
            opt.step()
            X._sync()
            step["loss"] = sum(x * wk for x, wk in zip(step["presentations"][-1]["losses"], w))
            if s > 0:
                for pr in step["presentations"]:
                    pr.pop("losses", None)
            print("XMF_STEP " + json.dumps({"step": s, "walls": {f"{p['arm']}_{p['draw']}": round(p["wall_s"], 4)
                                                                for p in step["presentations"]}}), flush=True)
        out["adapter_sha_end"] = P.adapter_hash([p for _, p in named])
    except Exception as e:                      # anything (a presentation, the reset, the optimizer): recorded, ends the run
        out["error"] = _err(e) | where
        print("XMF_SPEED_STOP " + json.dumps(out["error"])[:600], flush=True)
    return out


def run_arm(tag, g, model, named, snapshot, snap_hash, handles, plan, held, pad_id, device, ref_holder, common, mem_baseline,
            outdir):
    """One held-out arm (XN3's ``run_arm``): XMB's arm body, every step's losses kept, the held-out loss as hex too. An OOM
    or any other raise is recorded in the arm's record (the caller then stops the rounds)."""
    import bitsandbytes as bnb
    import torch

    steps = []
    out = {**common, "tag": tag, "moe_group": g, "adapter_sha_snapshot": snap_hash, "mem_baseline": mem_baseline,
           "steps": steps, "t_start": time.time()}
    opt = None
    try:
        X.reset(model, named, snapshot, handles)
        out["adapter_sha_at_start"] = P.adapter_hash([p for _, p in named])
        out["mem_at_start"] = X._allocated()
        opt = (bnb.optim.AdamW8bit if device == "cuda" else torch.optim.AdamW)([p for _, p in named], lr=P.LR)
        X.run_steps(model, plan, pad_id, device, g, handles, opt, steps, named, ref_holder)
        out["step0_losses"] = steps[0]["losses"]
        out["step0_hex"] = steps[0]["losses_hex"]
        out["heldout"] = X.heldout(model, held, pad_id, device)
        out["heldout_hex"] = float(out["heldout"]).hex()
    except torch.cuda.OutOfMemoryError as e:
        out["oom"] = f"step {len(steps)}: {str(e)[:300]}"
    except Exception as e:
        out["error"] = {**_err(e), "step": len(steps)}
    with open(os.path.join(outdir, f"arm_{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("XMF_ARM " + json.dumps({k: out.get(k) for k in ("tag", "moe_group", "heldout", "oom", "error")}), flush=True)
    del opt
    gc.collect()
    return out


def first_round_estimate(speed, groups, ref_step_s):
    """Seconds: FIRST_ROUND_FACTOR x the sum over the round's arms of (34 x the speed run's median timed wall for the arm's
    moe_group, G1's for g = 2, + ARM_OVERHEAD_S). When the speed run has no timed walls for an arm, the family's
    ``ref_step_s`` (RPF's step on this card) stands in for every arm."""
    walls = {}
    for arm in R.SPEED_ARMS:
        w = [p["wall_s"] for st in (speed.get("steps") or [])[R.WARM:] for p in st.get("presentations", [])
             if p.get("arm") == arm and "wall_s" in p]
        walls[arm] = statistics.median(w) if w else None
    if any(v is None for v in walls.values()):
        walls = {arm: ref_step_s for arm in R.SPEED_ARMS}
    n_steps = R.WARM + R.TIMED
    return FIRST_ROUND_FACTOR * sum(n_steps * walls["G4" if g == 4 else "G1"] + ARM_OVERHEAD_S for g in groups)


def next_round_fits(now, stop_at, round_s, first_est):
    """(fits, estimate): the next round starts only if now + its estimate <= stop_at. The estimate is LATER_ROUND_FACTOR
    times the longest round so far, or ``first_est`` before any round."""
    est = LATER_ROUND_FACTOR * max(round_s) if round_s else first_est
    if stop_at is None or est is None:
        return True, est
    return now + est <= stop_at, est


def heldout_rounds(family, args, stop_at, speed, outdir, max_rounds):
    groups = R.FAMILIES[family]["groups"]
    first_est = first_round_estimate(speed, groups, R.FAMILIES[family]["ref_step_s"])
    round_s, done = [], 0
    rec = {"rounds_done": 0, "stopped": False, "reason": None, "stop_at": stop_at, "first_estimate_s": first_est,
           "round_s": round_s}
    for r in range(1, max_rounds + 1):
        fits, est = next_round_fits(time.time(), stop_at, round_s, first_est)
        if not fits:
            rec.update(stopped=True, reason="deadline", estimate_s=est, left_s=stop_at - time.time())
            print(f"XMF_STOP the deadline: round {r} needs ~{est:.0f} s, {stop_at - time.time():.0f} s left", flush=True)
            break
        t0 = time.time()
        bad = None
        for g in R.round_order(r, groups):
            out = run_arm(f"G{g}-{r:02d}", g, *args)
            if out.get("oom") or out.get("error"):
                bad = "oom" if out.get("oom") else "error"
                break
        if bad:
            rec.update(stopped=True, reason=bad)
            break
        round_s.append(time.time() - t0)
        done = r
    rec["rounds_done"] = done
    with open(os.path.join(outdir, "heldout_stop.json"), "w") as f:
        json.dump(rec, f, indent=1)
    return rec


def run(a):
    import torch

    from experts4bit_qlora.engines import ckpt_offload

    device = "cuda" if (X._cuda() and not a.smoke) else "cpu"
    t0 = time.perf_counter()
    tok, pad_id, model, n_fast, handles, cls = load(a.model, device, a.smoke, a.family)
    load_s = round(time.perf_counter() - t0, 1)
    print("XMF_LOAD " + json.dumps({"family": a.family, "class": cls, "seconds": load_s, "n_fast": n_fast,
                                    "n_offloaded": len(handles)}), flush=True)
    with open(a.data) as f:
        rows = [P.encode(tok, ex) for ex in json.load(f)]
    n_steps = P.WARM + P.TIMED
    plan = P.micro_batches(rows[: n_steps * P.ACCUM * P.MB_ROWS + 4 * P.HELD_ROWS], n_steps)
    held = [r for r in rows[n_steps * P.ACCUM * P.MB_ROWS:] if any(t != -100 for t in r[1])][:P.HELD_ROWS]
    if a.smoke and a.smoke_steps:
        plan = plan[:a.smoke_steps]                 # the CI rehearsal only: never a reading (the reducer VOIDs it)
    named = X.adapter_params(model)
    snapshot = [p.detach().to("cpu").clone() for _, p in named]
    snap_hash = P.adapter_hash([p for _, p in named])
    common = {"family": a.family, "model": a.model, "model_class": cls, "versions": X._versions(a.revision),
              "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
              "recipe": R.recipe(a.family), "n_fast": n_fast, "n_offloaded": len(handles),
              "ckpt": dict(ckpt_offload.CKPT_OFFLOAD_STATS), "load_s": load_s, "smoke": bool(a.smoke)}
    wu = X.warmup(model, named, snapshot, handles, plan, pad_id, device, held)
    mem_baseline = X._allocated()
    with open(os.path.join(a.outdir, "warmup.json"), "w") as f:
        json.dump({**common, **wu, "mem_baseline": mem_baseline, "adapter_sha_snapshot": snap_hash}, f, indent=1)
    if wu["error"] is not None:
        print("XMF_STOP the warm-up raised " + json.dumps(wu["error"])[:400], flush=True)
        return 0
    import bitsandbytes as bnb
    opt_cls = bnb.optim.AdamW8bit if device == "cuda" else torch.optim.AdamW
    speed = speed_run(model, named, snapshot, snap_hash, handles, plan, pad_id, device, opt_cls, common)
    with open(os.path.join(a.outdir, "speed.json"), "w") as f:
        json.dump(speed, f, indent=1)
    gc.collect()
    ref_holder = {"ref": None}
    args = (model, named, snapshot, snap_hash, handles, plan, held, pad_id, device, ref_holder, common, mem_baseline,
            a.outdir)
    max_rounds = a.smoke_rounds if a.smoke and a.smoke_rounds else R.K
    rec = heldout_rounds(a.family, args, a.stop_at, speed, a.outdir, max_rounds)
    print("XMF_HELDOUT_STOP " + json.dumps({k: rec.get(k) for k in ("rounds_done", "stopped", "reason")}), flush=True)
    return 0


def self_test():
    n = 0
    assert (P.SEQ, P.MB_ROWS, P.ACCUM, P.WARM, P.TIMED, P.HELD_ROWS) == (2048, 2, 4, 2, 32, 16)
    assert (P.SEED, P.LR, P.R, P.ALPHA) == (3407, 2e-4, 16, 16)
    assert (R.ACCUM, R.WARM, R.TIMED) == (P.ACCUM, P.WARM, P.TIMED) and X.WARMUP_GROUPS == (1, 2, 4)
    for fam in R.FAMILIES:
        rec = R.recipe(fam)
        assert {k: rec[k] for k in ("seq", "mb_rows", "accum", "warm", "timed", "seed", "lr", "r", "alpha", "held_rows")} == {
            "seq": P.SEQ, "mb_rows": P.MB_ROWS, "accum": P.ACCUM, "warm": P.WARM, "timed": P.TIMED, "seed": P.SEED,
            "lr": P.LR, "r": P.R, "alpha": P.ALPHA, "held_rows": P.HELD_ROWS}
    n += 1
    # the deadline rule: the first round from the speed run's walls, later rounds from the longest round so far
    speed = {"steps": [{"presentations": [{"arm": a, "wall_s": w} for a, w in (("G1", 3.0), ("G4", 2.0))] * 2}
                       for _ in range(R.WARM + R.TIMED)]}
    est = first_round_estimate(speed, (1, 4), 9.0)
    assert abs(est - 1.5 * (34 * 3.0 + 30 + 34 * 2.0 + 30)) < 1e-9, est
    assert abs(first_round_estimate(speed, (1, 2, 4), 9.0) - 1.5 * (2 * (34 * 3.0 + 30) + 34 * 2.0 + 30)) < 1e-9
    assert abs(first_round_estimate({"steps": []}, (1, 4), 3.0) - 1.5 * 2 * (34 * 3.0 + 30)) < 1e-9
    assert next_round_fits(100.0, 100.0 + est, [], est) == (True, est)
    assert next_round_fits(100.0, 100.0 + est - 1, [], est)[0] is False
    assert next_round_fits(100.0, 200.0, [40.0, 70.0], est) == (True, 87.5)
    assert next_round_fits(100.0, 187.0, [40.0, 70.0], est)[0] is False
    assert next_round_fits(100.0, None, [40.0], None) == (True, 50.0) and next_round_fits(1e9, 0.0, [], None)[0] is True
    n += 1
    assert R.order(0) == [("G1", "a"), ("G4", "a"), ("G4", "b"), ("G1", "b")]
    n += 1
    print(f"xmf_box self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--family", choices=sorted(R.FAMILIES))
    p.add_argument("--model")
    p.add_argument("--data", help="alpaca rows as a JSON list (the staged slice)")
    p.add_argument("--outdir")
    p.add_argument("--revision", default=None, help="the model revision, recorded")
    p.add_argument("--stop-at", type=float, default=None, help="epoch seconds: no held-out round starts that would end later")
    p.add_argument("--smoke", action="store_true", help="the kit's CPU rehearsal: never a reading")
    p.add_argument("--smoke-rounds", type=int, default=0, help="with --smoke only: run this many held-out rounds")
    p.add_argument("--smoke-steps", type=int, default=0, help="with --smoke only: run this many steps a phase")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if (a.smoke_rounds or a.smoke_steps) and not a.smoke:
        p.error("--smoke-rounds and --smoke-steps need --smoke")
    if not (a.family and a.model and a.data and a.outdir):
        p.error("--family, --model, --data and --outdir are required")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
