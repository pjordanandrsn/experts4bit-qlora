#!/usr/bin/env python3
"""xof_box.py -- lane XOF's BOX script (bench/xof/XOF-PREREG.md, #2292). One process per router on OLMoE-1B-7B: one load with
FRL's switch, a refusal unless the class is ``OlmoeForCausalLM``, XMB's warm-up, then arms of
``layer_major_step(..., moe_group=g)``, each a reset, a new optimizer, 34 steps and the held-out loss.
``--router fp32`` runs 60 arms (20 rounds of g = 1, 2, 4); ``--router bf16`` runs ``B1-01`` to ``B1-20``, starting an arm
only while ``--deadline-epoch`` leaves ``ROUND_S_B`` for it.

Lane XNF's box (``bench/xnf/xnf_box.py``) by import, unchanged: ``run_arm`` (XN3's arm with the router's calls counted),
``router_calls``, ``write_receipt`` (FRL's receipt to ``router_<router>.json``) and ``rounds_of``; importing it also puts
XN3's deterministic-gather count in XMB's census, as XNF's arms record it. XFR's ``load`` (``bench/xfr/xfr_box.py``) by
import, unchanged. Re-typed here: XNF's ``run`` with these named substitutions only: the class check after the load, the
arm lists and the recipe record from ``xof_reduce``, the loaded class in every record, and the bf16 process's arm-by-arm
deadline (XNF's control stopped round by round).

    python xof_box.py --router fp32|bf16 --model DIR --data data.json --outdir DIR [--revision SHA] [--deadline-epoch S]
    python xof_box.py --self-test
"""
import argparse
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
import xnf_box as XB  # noqa: E402  (lane XNF's box: its arm, receipt and round helpers, unchanged)
import xof_reduce as R  # noqa: E402  (the arm lists, the recipe and the class)

#: Amendment 1 (XOF-PREREG-AMENDMENT-1.md): every record carries the sha256 of the plan and of the held-out rows, and the
#: class refusal exits CLASS_REFUSED (4), which the runner finishes as a refusal (9) without the reducer.

X, P = XB.X, XB.P                           # XMB's box and P140's fixture, as XNF imports them
REFUSED = 3                                 # the fp32 process did not run all its rounds
CLASS_REFUSED = 4                           # Amendment 1, A1.4: the checkpoint is not OLMoE (the runner finishes 9, no reducer)


def digest(obj):
    """sha256 of a plan or of held-out rows as canonical JSON (Amendment 1, A1.1: both processes must agree)."""
    return hashlib.sha256(json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def arm_fits(now, deadline):
    """The bf16 process starts an arm only while at least ``ROUND_S_B`` remains before its deadline (no deadline: always)."""
    return not deadline or now + R.ROUND_S_B <= deadline


def recipe():
    return json.loads(json.dumps(R.RECIPE))


def run(a):
    import xfr_box as XF
    from experts4bit_qlora.engines import ckpt_offload

    os.environ.pop(XB.DET_ENV, None)        # the runner refuses the variable; every arm takes the default gather
    device = "cuda" if (X._cuda() and not a.smoke) else "cpu"
    t0 = time.perf_counter()
    tok, pad_id, model, n_fast, handles, kit = XF.load(a.model, device, a.smoke, a.router)
    load_s = round(time.perf_counter() - t0, 1)
    cls = type(model).__name__
    if cls != R.CLS:
        print(f"XOF_REFUSED the checkpoint loaded as {cls}, not {R.CLS}", flush=True)
        return CLASS_REFUSED
    print("XOF_LOAD " + json.dumps({"router": a.router, "class": cls, "seconds": load_s, "n_fast": n_fast,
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
              "router": a.router, "n_fast": n_fast, "n_offloaded": len(handles),
              "ckpt": dict(ckpt_offload.CKPT_OFFLOAD_STATS), "load_s": load_s, "smoke": bool(a.smoke),
              "plan_sha256": digest(plan), "held_sha256": digest(held),
              "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    wu = X.warmup(model, named, snapshot, handles, plan, pad_id, device, held)
    mem_baseline = X._allocated()
    with open(os.path.join(a.outdir, f"warmup_{a.router}.json"), "w") as f:
        json.dump({**common, **wu, "mem_baseline": mem_baseline, "adapter_sha_snapshot": snap_hash,
                   "router_calls_after_warmup": XB.router_calls(model)}, f, indent=1)
    k = a.smoke_rounds if (a.smoke and a.smoke_rounds) else R.K
    done, stopped = 0, False
    XB.write_receipt(a.outdir, a.router, kit, done, stopped, a.deadline_epoch)
    if wu["error"] is not None:
        print("XOF_STOP the warm-up raised " + json.dumps(wu["error"])[:400], flush=True)
    else:
        ref_holder = {"ref": None}
        args = (model, named, snapshot, snap_hash, handles, plan, held, pad_id, device, ref_holder, common, mem_baseline,
                a.outdir)
        if a.router == "fp32":
            for r, tg in XB.rounds_of(R.tags(k)):
                outs = [XB.run_arm(t, R.group_of(t), *args) for t in tg]
                if any(o.get("oom") or o.get("error") for o in outs):
                    print(f"XOF_STOP round {r} ended in an error or an OOM", flush=True)
                    break
                done = r
                XB.write_receipt(a.outdir, a.router, kit, done, stopped, a.deadline_epoch)
        else:
            for t in R.b_tags(k):
                if not arm_fits(time.time(), a.deadline_epoch):
                    stopped = True
                    print(f"XOF_DEADLINE the bf16 process stops before {t}: {R.ROUND_S_B} s would pass the deadline",
                          flush=True)
                    break
                out = XB.run_arm(t, 1, *args, catch_all=True)
                if out.get("oom") or out.get("error"):
                    print(f"XOF_STOP {t} ended in an error or an OOM", flush=True)
                    break
                done = R.round_of(t)
                XB.write_receipt(a.outdir, a.router, kit, done, stopped, a.deadline_epoch)
    XB.write_receipt(a.outdir, a.router, kit, done, stopped, a.deadline_epoch)
    if a.router == "fp32" and done != k:
        print(f"XOF_STOP the fp32 process ran {done} of its {k} rounds: rc 3, the bf16 process does not start", flush=True)
        return REFUSED
    return 0


def self_test():
    n = 0
    assert R.tags()[:6] == ("F1-01", "F2-01", "F4-01", "F4-02", "F2-02", "F1-02") and len(R.tags()) == 3 * R.K == 60
    assert R.b_tags() == tuple(f"B1-{r:02d}" for r in range(1, R.K + 1))
    assert [r for r, _ in XB.rounds_of(R.tags())] == list(range(1, R.K + 1))
    assert all(len(tg) == 3 for _, tg in XB.rounds_of(R.tags()))
    n += 1
    assert (P.SEQ, P.MB_ROWS, P.ACCUM, P.WARM, P.TIMED, P.HELD_ROWS) == (2048, 2, 4, 2, 32, 16)
    assert (P.SEED, P.LR, P.R, P.ALPHA) == (3407, 2e-4, 16, 16)
    rec = recipe()
    assert {k: rec[k] for k in ("seq", "mb_rows", "accum", "warm", "timed", "seed", "lr", "r", "alpha", "held_rows")} == {
        "seq": P.SEQ, "mb_rows": P.MB_ROWS, "accum": P.ACCUM, "warm": P.WARM, "timed": P.TIMED, "seed": P.SEED, "lr": P.LR,
        "r": P.R, "alpha": P.ALPHA, "held_rows": P.HELD_ROWS}
    assert (R.ACCUM, R.MB_ROWS, R.HELD_ROWS, R.WARM, R.TIMED) == (P.ACCUM, P.MB_ROWS, P.HELD_ROWS, P.WARM, P.TIMED)
    n += 1
    assert X.WARMUP_GROUPS == (1, 2, 4) and X.kernel_counters is XB.kernel_counters
    assert {"LORA_PATH_STATS", "PREFILL_BM_STATS", "ROUTE_STATS", "FAST_TRAIN_STATS"} <= set(X.kernel_counters())
    n += 1
    import frl_router as FR
    import xfr_box as XF
    assert XF.VARIANTS == FR.VARIANTS == ("bf16", "fp32")
    n += 1
    assert digest([[([1, 2], [-100, 2])]]) == digest([[[[1, 2], [-100, 2]]]]) != digest([[([1, 2], [-100, 3])]])
    assert (REFUSED, CLASS_REFUSED) == (3, 4)
    assert arm_fits(100.0, 160.0) and not arm_fits(100.0, 159.999) and arm_fits(1e12, 0.0) and arm_fits(1e12, None)
    n += 1
    print(f"xof_box self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--router", choices=("fp32", "bf16"))
    p.add_argument("--model")
    p.add_argument("--data", help="alpaca rows as a JSON list (the staged slice)")
    p.add_argument("--outdir")
    p.add_argument("--revision", default=None, help="the model revision, recorded")
    p.add_argument("--deadline-epoch", type=float, default=0.0, help="bf16 only: start no arm after this, less ROUND_S_B")
    p.add_argument("--smoke", action="store_true", help="the kit's CPU rehearsal: never a reading")
    p.add_argument("--smoke-rounds", type=int, default=0, help="with --smoke only: run this many rounds (the CI rehearsal)")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.smoke_rounds and not a.smoke:
        p.error("--smoke-rounds needs --smoke")
    if not (a.router and a.model and a.data and a.outdir):
        p.error("--router, --model, --data and --outdir are required")
    if a.deadline_epoch and a.router != "bf16":
        p.error("--deadline-epoch is the bf16 process's only")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
