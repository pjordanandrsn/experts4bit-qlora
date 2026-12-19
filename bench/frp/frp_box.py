#!/usr/bin/env python3
"""frp_box.py -- lane FRP's BOX script (bench/frp/FRP-PREREG.md, #2297). One process per role on OLMoE-1B-7B: one load,
a refusal unless the class is ``OlmoeForCausalLM``, XMB's warm-up, then arms of ``layer_major_step(..., moe_group=g)``,
each a reset, a new optimizer, 34 steps and the held-out loss.

``--process pkg``: the package option (``experts4bit_qlora.engines.fp32_router``) enabled at the router step of the load,
then 20 rounds of P1, P4, B1 (odd rounds; even rounds B1, P4, P1), the option set for each arm (on for P, off for B).
``--process frl``: lane FRL's bench switch (``FRL_ROUTER=fp32``) at the same step, then F1-01 and F4-01, starting an arm
only while ``--deadline-epoch`` leaves ``ROUND_S_F`` for it.

Imported unchanged: XFR's ``load`` (``bench/xfr/xfr_box.py``) for the bench-switch process; lane XNF's box
(``bench/xnf/xnf_box.py``) for its helpers (``write_receipt``) and, through it, XMB's box and P140's fixture. Re-typed here
with named substitutions only: XFR's ``load`` for the package process (the router step calls ``enable_fp32_router`` in place
of FRL's switch); XNF's ``run_arm`` (the router's call counter is a parameter: the option's counter or FRL's evidence).

    python frp_box.py --process pkg|frl --model DIR --data data.json --outdir DIR [--revision SHA] [--deadline-epoch S]
    python frp_box.py --self-test
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", "xnf"), os.path.join(HERE, "..", "xfr"), os.path.join(HERE, "..", "xmb"),
           os.path.join(HERE, "..", "p140"), os.path.join(HERE, "..", "frl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import frp_reduce as R  # noqa: E402  (the arm lists, the recipe, the class)
import xnf_box as XB  # noqa: E402  (lane XNF's box: its receipt helper, and XMB's box and P140's fixture through it)

X, P = XB.X, XB.P
CLASS_REFUSED = 4                        # the checkpoint is not OLMoE (the runner finishes 9, no reducer)
REFUSED = 3                              # the package process did not run all its rounds


def digest(obj):
    """sha256 of a plan or of held-out rows as canonical JSON (both processes must agree)."""
    return hashlib.sha256(json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def arm_fits(now, deadline):
    """The bench-switch process starts an arm only while ``ROUND_S_F`` remains before its deadline (none: always)."""
    return not deadline or now + R.ROUND_S_F <= deadline


def recipe():
    return json.loads(json.dumps(R.RECIPE))


def tf32():
    import torch
    return {"allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision()}


def load_pkg(model_dir, device, smoke):
    """XFR's ``load`` with one substitution: the router step enables the package option (``enable_fp32_router``) in place
    of FRL's switch. Returns what XFR's load returns, with the option's record in place of FRL's kit."""
    import torch
    from transformers import AutoTokenizer

    import frl_router as FR
    import xfr_box as XF
    from experts4bit_qlora.engines import fp32_router as F
    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.loader import load_moe_4bit_streaming

    FR.set_tf32_off()
    start = tf32()
    if start != R.TF32_OFF:
        raise SystemExit(f"TF32 is not off at start: {start}")
    copies = hash_copies([os.path.abspath(__file__), F.__file__, P.__file__, X.__file__, XB.__file__, XF.__file__])
    if not smoke:
        os.environ["E4B_OFFLOAD_STATS"] = "1"
    torch.manual_seed(XF.SEED)
    tok = AutoTokenizer.from_pretrained(model_dir)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model, _ = load_moe_4bit_streaming(model_dir, device, torch.float32 if smoke else torch.bfloat16, r=XF.R,
                                       alpha=XF.ALPHA, offload=True, pin=not smoke, quant_type="nf4")
    record = F.enable_fp32_router(model)                    # the router step: after the load, before checkpointing
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    n_fast = 0
    if not smoke:
        from experts4bit_qlora.engines.fast import enable_fast_train
        n_fast = enable_fast_train(model, dgrad=True)
        if n_fast <= 0:
            raise SystemExit(f"FRP REFUSED: enable_fast_train patched {n_fast} modules")
    else:
        from experts4bit_qlora.engines.ckpt_offload import enable_checkpoint_offload
        enable_checkpoint_offload(model, explicit=False, mode="reentrant")
    return tok, pad_id, model, n_fast, off.offload_handles(model), {"enable": record, "tf32_at_start": start,
                                                                      "copies": copies}


def hash_copies(paths):
    """The sha256 of each file the package process runs, by file name, as XFR's load records the bench switch's (FRL's
    ``Kit.hash_copies``): the box script, the installed option module and the fixtures it imports."""
    return {os.path.basename(p): hashlib.sha256(open(p, "rb").read()).hexdigest() for p in paths if os.path.isfile(p)}


def pkg_calls(model):
    from experts4bit_qlora.engines import fp32_router as F
    return F.fp32_router_calls(model)


def run_arm(tag, g, model, named, snapshot, snap_hash, handles, plan, held, pad_id, device, ref_holder, common,
            mem_baseline, outdir, calls_fn, catch_all=False):
    """XNF's ``run_arm`` with the router's call counter as a parameter (``calls_fn``)."""
    import bitsandbytes as bnb
    import torch

    X.reset(model, named, snapshot, handles)
    start_hash = P.adapter_hash([p for _, p in named])
    mem_at_start = X._allocated()
    calls0 = calls_fn(model)
    opt = (bnb.optim.AdamW8bit if device == "cuda" else torch.optim.AdamW)([p for _, p in named], lr=P.LR)
    steps = []
    out = {**common, "tag": tag, "moe_group": g, "option": R.option_on(tag), "adapter_sha_at_start": start_hash,
           "adapter_sha_snapshot": snap_hash, "mem_at_start": mem_at_start, "mem_baseline": mem_baseline, "steps": steps,
           "det_gather_env": os.environ.get(XB.DET_ENV)}
    try:
        X.run_steps(model, plan, pad_id, device, g, handles, opt, steps, named, ref_holder)
        out["step0_losses"] = steps[0]["losses"]
        out["step0_hex"] = steps[0]["losses_hex"]
        out["heldout"] = X.heldout(model, held, pad_id, device)
        out["heldout_hex"] = float(out["heldout"]).hex()
    except torch.cuda.OutOfMemoryError as e:
        out["oom"] = f"step {len(steps)}: {str(e)[:300]}"
    except Exception as e:                  # only the bench-switch process catches everything
        if not catch_all:
            raise
        out["error"] = {"type": type(e).__name__, "message": str(e)[:600], "step": len(steps)}
    calls1 = calls_fn(model)
    out["router_calls"] = [None if b is None else b - (a or 0) for a, b in zip(calls0, calls1)]
    with open(os.path.join(outdir, f"arm_{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("FRP_ARM " + json.dumps({k: out.get(k) for k in ("tag", "moe_group", "option", "heldout", "oom", "error")}),
          flush=True)
    del opt
    gc.collect()
    return out


def write_pkg_receipt(outdir, info, toggles, done, model):
    path = os.path.join(outdir, "router_pkg.json")
    with open(path + ".tmp", "w") as f:
        json.dump({"process": "pkg", "rounds_run": done, "toggles": toggles, "enable": info["enable"],
                   "copies": info["copies"], "tf32_at_start": info["tf32_at_start"], "tf32_at_receipt": tf32(),
                   "calls_now": pkg_calls(model)}, f, indent=1, default=str)
    os.replace(path + ".tmp", path)


def set_option(model, on, toggles):
    """Set the package option for the next arm: on (``enable_fp32_router``) or off (``disable_fp32_router``)."""
    from experts4bit_qlora.engines import fp32_router as F
    enabled = any(c is not None for c in F.fp32_router_calls(model))
    if on and not enabled:
        F.enable_fp32_router(model)
        toggles.append("on")
    elif not on and enabled:
        F.disable_fp32_router(model)
        toggles.append("off")


def run(a):
    import xfr_box as XF
    from experts4bit_qlora.engines import ckpt_offload

    os.environ.pop(XB.DET_ENV, None)
    device = "cuda" if (X._cuda() and not a.smoke) else "cpu"
    t0 = time.perf_counter()
    if a.process == "pkg":
        tok, pad_id, model, n_fast, handles, info = load_pkg(a.model, device, a.smoke)
        kit, calls_fn = None, pkg_calls
    else:
        tok, pad_id, model, n_fast, handles, kit = XF.load(a.model, device, a.smoke, "fp32")
        info, calls_fn = None, XB.router_calls
    load_s = round(time.perf_counter() - t0, 1)
    cls = type(model).__name__
    if cls != R.CLS:
        print(f"FRP_REFUSED the checkpoint loaded as {cls}, not {R.CLS}", flush=True)
        return CLASS_REFUSED
    print("FRP_LOAD " + json.dumps({"process": a.process, "class": cls, "seconds": load_s, "n_fast": n_fast,
                                    "n_offloaded": len(handles)}), flush=True)
    with open(a.data) as f:
        rows = [P.encode(tok, ex) for ex in json.load(f)]
    n_steps = P.WARM + P.TIMED
    plan = P.micro_batches(rows[: n_steps * P.ACCUM * P.MB_ROWS + 4 * P.HELD_ROWS], n_steps)
    held = [r for r in rows[n_steps * P.ACCUM * P.MB_ROWS:] if any(t != -100 for t in r[1])][:P.HELD_ROWS]
    named = X.adapter_params(model)
    snapshot = [p.detach().to("cpu").clone() for _, p in named]
    snap_hash = P.adapter_hash([p for _, p in named])
    common = {"model": a.model, "model_class": cls, "versions": X._versions(a.revision), "recipe": recipe(),
              "process": a.process, "n_fast": n_fast, "n_offloaded": len(handles),
              "ckpt": dict(ckpt_offload.CKPT_OFFLOAD_STATS), "load_s": load_s, "smoke": bool(a.smoke),
              "plan_sha256": digest(plan), "held_sha256": digest(held),
              "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    wu = X.warmup(model, named, snapshot, handles, plan, pad_id, device, held)
    mem_baseline = X._allocated()
    with open(os.path.join(a.outdir, f"warmup_{a.process}.json"), "w") as f:
        json.dump({**common, **wu, "mem_baseline": mem_baseline, "adapter_sha_snapshot": snap_hash,
                   "router_calls_after_warmup": calls_fn(model)}, f, indent=1)
    k = a.smoke_rounds if (a.smoke and a.smoke_rounds) else R.K
    done, toggles = 0, []
    ref_holder = {"ref": None}
    args = (model, named, snapshot, snap_hash, handles, plan, held, pad_id, device, ref_holder, common, mem_baseline,
            a.outdir, calls_fn)
    if a.process == "pkg":
        write_pkg_receipt(a.outdir, info, toggles, done, model)
        if wu["error"] is not None:
            print("FRP_STOP the warm-up raised " + json.dumps(wu["error"])[:400], flush=True)
        else:
            for r, tg in R.rounds(R.tags(k)):
                outs = []
                for t in tg:
                    set_option(model, R.option_on(t), toggles)
                    outs.append(run_arm(t, R.group_of(t), *args))
                    if outs[-1].get("oom") or outs[-1].get("error"):
                        break
                if any(o.get("oom") or o.get("error") for o in outs):
                    print(f"FRP_STOP round {r} ended in an error or an OOM", flush=True)
                    break
                done = r
                write_pkg_receipt(a.outdir, info, toggles, done, model)
        write_pkg_receipt(a.outdir, info, toggles, done, model)
        if done != k:
            print(f"FRP_STOP the package process ran {done} of its {k} rounds: rc 3", flush=True)
            return REFUSED
        return 0
    stopped = False
    XB.write_receipt(a.outdir, "frl", kit, done, stopped, a.deadline_epoch)
    if wu["error"] is not None:
        print("FRP_STOP the warm-up raised " + json.dumps(wu["error"])[:400], flush=True)
    else:
        for t in R.F_TAGS:
            if not arm_fits(time.time(), a.deadline_epoch):
                stopped = True
                print(f"FRP_DEADLINE the bench-switch process stops before {t}", flush=True)
                break
            out = run_arm(t, R.group_of(t), *args, catch_all=True)
            if out.get("oom") or out.get("error"):
                print(f"FRP_STOP {t} ended in an error or an OOM", flush=True)
                break
            done += 1
            XB.write_receipt(a.outdir, "frl", kit, done, stopped, a.deadline_epoch)
    XB.write_receipt(a.outdir, "frl", kit, done, stopped, a.deadline_epoch)
    return 0


def self_test():
    n = 0
    t = R.tags()
    assert t[:6] == ("P1-01", "P4-01", "B1-01", "B1-02", "P4-02", "P1-02") and len(t) == 3 * R.K == 60
    assert R.F_TAGS == ("F1-01", "F4-01")
    assert [r for r, _ in R.rounds(t)] == list(range(1, R.K + 1)) and all(len(tg) == 3 for _, tg in R.rounds(t))
    assert [R.option_on(x) for x in ("P1-01", "P4-03", "B1-07", "F1-01", "F4-01")] == [True, True, False, True, True]
    n += 1
    assert (P.SEQ, P.MB_ROWS, P.ACCUM, P.WARM, P.TIMED, P.HELD_ROWS) == (2048, 2, 4, 2, 32, 16)
    assert (P.SEED, P.LR, P.R, P.ALPHA) == (3407, 2e-4, 16, 16)
    rec = recipe()
    assert {k: rec[k] for k in ("seq", "mb_rows", "accum", "warm", "timed", "seed", "lr", "r", "alpha", "held_rows")} == {
        "seq": P.SEQ, "mb_rows": P.MB_ROWS, "accum": P.ACCUM, "warm": P.WARM, "timed": P.TIMED, "seed": P.SEED,
        "lr": P.LR, "r": P.R, "alpha": P.ALPHA, "held_rows": P.HELD_ROWS}
    n += 1
    assert X.WARMUP_GROUPS == (1, 2, 4)
    import frl_router as FR
    import xfr_box as XF
    assert XF.VARIANTS == FR.VARIANTS == ("bf16", "fp32")
    from experts4bit_qlora.engines import fp32_router as F
    assert callable(F.enable_fp32_router) and callable(F.disable_fp32_router) and callable(F.fp32_router_calls)
    n += 1
    assert digest([[([1, 2], [-100, 2])]]) == digest([[[[1, 2], [-100, 2]]]]) != digest([[([1, 2], [-100, 3])]])
    assert (REFUSED, CLASS_REFUSED) == (3, 4)
    got = hash_copies([os.path.abspath(__file__), os.path.join(HERE, "no-such-file.py")])
    assert list(got) == ["frp_box.py"] and len(got["frp_box.py"]) == 64
    assert arm_fits(100.0, 100.0 + R.ROUND_S_F) and not arm_fits(100.0, 99.0 + R.ROUND_S_F) and arm_fits(1e12, 0.0)
    n += 1
    print(f"frp_box self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--process", choices=("pkg", "frl"))
    p.add_argument("--model")
    p.add_argument("--data", help="alpaca rows as a JSON list (the staged slice)")
    p.add_argument("--outdir")
    p.add_argument("--revision", default=None, help="the model revision, recorded")
    p.add_argument("--deadline-epoch", type=float, default=0.0, help="frl only: start no arm after this, less ROUND_S_F")
    p.add_argument("--smoke", action="store_true", help="the kit's CPU rehearsal: never a reading")
    p.add_argument("--smoke-rounds", type=int, default=0, help="with --smoke only: run this many rounds (the CI rehearsal)")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.smoke_rounds and not a.smoke:
        p.error("--smoke-rounds needs --smoke")
    if not (a.process and a.model and a.data and a.outdir):
        p.error("--process, --model, --data and --outdir are required")
    if a.deadline_epoch and a.process != "frl":
        p.error("--deadline-epoch is the bench-switch process's only")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
