#!/usr/bin/env python3
"""rdh_box.py -- lane RDH's BOX script (bench/rdh/RDH-PREREG.md, #2278). One SEGMENT per process: one release, one load.

Built from RPX's box (bench/rpx/rpx_box.py: P140's fixture by import, the load, the reset, the presentation, the
Williams square, the plan and dispatch counters) by named substitution. RDH reads two releases of experts4bit-qlora,
which cannot share a process, so the runner starts eight of these in the order A N N A N A A N:
  --release A  arm A (0.58.1 at defaults): every step presents A four times;
  --release N  arms B C D E (0.59.0: defaults; moe_group=4; moe_group=4 with E4B_ROUTE_PLAN_REUSE=1; reuse only), each
               once per step in the step's row of RPX's 4 x 4 Williams square.
Per segment: the load and the adapter snapshot; the warm-up (P140's stock forward and backward, then one layer-major step
per arm, the guards included); 14 steps of four presentations, with the trajectory arm's gradients (A's first, or B's)
stashed and stepped on after the fourth; the held-out loss. Writes ``seg<k>.json`` into ``--outdir``; ``rdh_reduce.py``
reads the eight.

    python rdh_box.py --release A|N --segment K --model DIR --data data.json --outdir DIR [--revision SHA]
    python rdh_box.py --self-test
"""
import argparse
import gc
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", "p140")):
    if os.path.exists(os.path.join(_p, "p140_box.py")) and _p not in sys.path:
        sys.path.insert(0, _p)
import p140_box as P  # noqa: E402  (P140's fixture functions, unchanged)

SEQ, MB_ROWS, ACCUM = P.SEQ, P.MB_ROWS, P.ACCUM            # 2048, 2, 4
SEED, LR, R, ALPHA = P.SEED, P.LR, P.R, P.ALPHA             # 3407, 2e-4, 16, 16
PLAN_STEPS = P.WARM + P.TIMED                               # P140's 34-step plan: its held-out rows follow it
STEPS, WARM, TIMED = 14, 2, 12                              # RDH-PREREG.md: steps 0-1 warm, 2-13 timed
PRES = 4                                                    # presentations per step, every segment
ARMS_N = ("B", "C", "D", "E")                               # the Williams square's indices 0..3
ROWS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))   # RPX's square, row s mod 4 at step s
#: arm -> (moe_group, E4B_ROUTE_PLAN_REUSE); A is 0.58.1, where neither exists
CONFIG = {"A": (None, None), "B": (1, False), "C": (4, False), "D": (4, True), "E": (1, True)}
SEGMENTS = ("A", "N", "N", "A", "N", "A", "A", "N")         # segment k (1..8) is SEGMENTS[k - 1]
FLAG = "E4B_ROUTE_PLAN_REUSE"
COUNTERS = ("built", "recorded", "reused", "fresh", "shape_fallback", "checks", "mismatches")
DEVICE = "cuda"


def arms_of(release):
    return ("A",) if release == "A" else ARMS_N


def order(release, s):
    """The registered presentation order of step ``s``: four arms."""
    if release == "A":
        return ["A"] * PRES
    return [ARMS_N[i] for i in ROWS[s % 4]]


def trajectory_position(release, s):
    """The 0-based position whose gradients the step's optimizer step uses: A's first presentation, or B's."""
    return 0 if release == "A" else order(release, s).index("B")


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _peak():
    import torch
    return torch.cuda.max_memory_allocated()


def _reset_peak():
    import torch
    torch.cuda.reset_peak_memory_stats()


def xmb_counters():
    from experts4bit_qlora.engines import layer_major as lm
    return {"dispatches": lm.XMB_STATS["dispatches"], "micro_batches": lm.XMB_STATS["micro_batches"]}


def rpr_counters():
    from experts4bit_qlora.engines import route_plan
    return {k: route_plan.STATS[k] for k in COUNTERS}


def delta(after, before):
    return {k: after[k] - before[k] for k in after}


def set_flag(arm):
    """N arms only: the flag is read when a checkpoint is entered, so setting it between presentations switches it."""
    reuse = CONFIG[arm][1]
    if reuse is not None:
        os.environ[FLAG] = "1" if reuse else "0"


def adapter_params(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def load(model_dir, release):
    """P140's ``_load`` (as XMB's and RPX's): bf16, r 16 / alpha 16, experts offloaded and pinned, NF4; Hugging Face's
    non-reentrant checkpoint first, then ``enable_fast_train(dgrad=True)``, which routes every layer through e4b's
    reentrant checkpoint."""
    import torch
    from transformers import AutoTokenizer

    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.engines.fast import enable_fast_train
    from experts4bit_qlora.loader import load_moe_4bit_streaming

    os.environ["E4B_OFFLOAD_STATS"] = "1"
    if release == "N":
        os.environ[FLAG] = "0"
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(model_dir)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model, _ = load_moe_4bit_streaming(model_dir, DEVICE, torch.bfloat16, r=R, alpha=ALPHA, offload=True, pin=True,
                                       quant_type="nf4")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    n_fast = enable_fast_train(model, dgrad=True)
    if n_fast <= 0:
        raise SystemExit(f"RDH REFUSED: enable_fast_train patched {n_fast} modules")
    return tok, pad_id, model, n_fast, off.offload_handles(model)


def reset(model, named, snapshot, handles):
    """P140's ``_reset``: adapters back to the snapshot, no grads, every offloaded layer evicted, caches and peaks, seeds."""
    import numpy as np
    import torch

    from experts4bit_qlora.engines import offload as off

    with torch.no_grad():
        for (_, p), s in zip(named, snapshot):
            p.copy_(s)
            p.grad = None
    for h in handles:
        h.evict()
    off._ExpertOffload._resident = None
    off.reset_offload_stats()
    gc.collect()
    _sync()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _reset_peak()
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)


def _err(e):
    return {"type": type(e).__name__, "message": str(e)[:600]}


def present(model, batches, w, arm, handles, opt, stash_bytes=0):
    """One presentation: the flag set (N), the staging and peak counters reset, then the wall over ``zero_grad`` and one
    ``layer_major_step`` (CUDA-synchronised at both ends); at A, without ``moe_group`` (0.58.1 has no such argument). A
    raise propagates to the caller, which records it."""
    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.engines.layer_major import layer_major_step

    n = arm != "A"
    set_flag(arm)
    off.reset_offload_stats()
    _reset_peak()
    c0, x0 = (rpr_counters(), xmb_counters()) if n else (None, None)
    _sync()
    t0 = time.perf_counter()
    if opt is not None:
        opt.zero_grad(set_to_none=True)
    if n:
        losses = layer_major_step(model, batches, w, handles=handles, moe_group=CONFIG[arm][0])
    else:
        losses = layer_major_step(model, batches, w, handles=handles)
    _sync()
    wall = time.perf_counter() - t0
    rec = {"arm": arm, "wall_s": wall, "losses_hex": [float(x).hex() for x in losses],
           "stagings": len(off._stats().copies), "peak_alloc": _peak(), "stash_bytes": stash_bytes}
    if n:
        rec["rpr"] = delta(rpr_counters(), c0)
        rec["xmb"] = delta(xmb_counters(), x0)
    return rec


def warmup(model, named, snapshot, handles, plan, pad_id, release):
    """P140's stock forward and backward on step 0's first micro-batch, then one layer-major step per arm on step 0's
    micro-batches in the arms' order (layer-major's drift guard at the first; XMB's split guard at C), a reset after each.
    A raise is recorded and ends the warm-up."""
    from experts4bit_qlora.engines import offload as off

    rec = {"calls": [], "error": None}
    reset(model, named, snapshot, handles)
    if release == "N":
        os.environ[FLAG] = "0"
    off.reset_offload_stats()
    model(**P.pad(plan[0][0], pad_id, DEVICE)).loss.backward()
    _sync()
    rec["stock_stagings"] = len(off._stats().copies)
    batches = [P.pad(mb, pad_id, DEVICE) for mb in plan[0]]
    for arm in arms_of(release):
        reset(model, named, snapshot, handles)
        call = {"arm": arm}
        if release == "N":
            from experts4bit_qlora.engines import layer_major as lm
            lm.XMB_STATS["guard"] = None
        try:
            call.update(present(model, batches, P.weights_of(batches), arm, handles, None))
        except Exception as e:                      # recorded for the reducer; the segment measures nothing further
            call["error"] = _err(e)
            rec["error"] = call["error"] | {"arm": arm}
        if release == "N":
            from experts4bit_qlora.engines import layer_major as lm
            g = lm.XMB_STATS["guard"]
            call["guard"] = json.loads(json.dumps(g)) if g is not None else None
        rec["calls"].append(call)
        print("RDH_WARMUP " + json.dumps({k: call.get(k) for k in ("arm", "wall_s", "stagings", "rpr", "xmb", "error")})
              [:900], flush=True)
        if "error" in call:
            break
    reset(model, named, snapshot, handles)
    return rec


def _stash(named):
    """The trajectory arm's adapter gradients, copied on the device; and their bytes."""
    st = [None if p.grad is None else p.grad.detach().clone() for _, p in named]
    return st, sum(0 if g is None else g.numel() * g.element_size() for g in st)


def speed_run(model, named, snapshot, handles, plan, pad_id, release, opt_cls):
    """The registered speed run: one trajectory from the snapshot; per step the micro-batches padded once, four
    presentations in the step's order, the trajectory arm's gradients stashed after its presentation (outside the wall),
    then the stash put back and one optimizer step. A raise is recorded in its presentation and ends the run."""
    reset(model, named, snapshot, handles)
    out = {"adapter_sha_at_start": P.adapter_hash([p for _, p in named]), "steps": [], "error": None}
    opt = opt_cls([p for _, p in named], lr=LR)
    for s, mbs in enumerate(plan[:STEPS]):
        batches = [P.pad(mb, pad_id, DEVICE) for mb in mbs]
        w = P.weights_of(batches)
        tpos = trajectory_position(release, s)
        step = {"step": s, "order": order(release, s), "trajectory_position": tpos + 1, "presentations": []}
        out["steps"].append(step)
        stash, stash_bytes = None, 0
        for pos, arm in enumerate(order(release, s)):
            pr = {"position": pos + 1}
            try:
                pr.update(present(model, batches, w, arm, handles, opt, stash_bytes))
            except Exception as e:
                pr["arm"], pr["error"] = arm, _err(e)
                step["presentations"].append(pr)
                out["error"] = pr["error"] | {"step": s, "position": pos + 1, "arm": arm}
                print("RDH_STOP " + json.dumps(out["error"])[:600], flush=True)
                return out
            if pos == tpos:
                stash, stash_bytes = _stash(named)
                _sync()
            step["presentations"].append(pr)
        for (_, p), g in zip(named, stash):
            p.grad = g
        del stash
        opt.step()
        _sync()
        step["stash_bytes"] = stash_bytes
        print("RDH_STEP " + json.dumps({"step": s, "walls": [round(p["wall_s"], 4) for p in step["presentations"]],
                                       "order": step["order"]}), flush=True)
    out["adapter_sha_end"] = P.adapter_hash([p for _, p in named])
    return out


def heldout(model, held, pad_id):
    """P140's held-out loss: its 16 held-out rows, eval mode, no gradient (REPORTING)."""
    import torch
    model.eval()
    with torch.no_grad():
        hl = [float(model(**P.pad(held[i:i + MB_ROWS], pad_id, DEVICE)).loss) for i in range(0, len(held), MB_ROWS)]
    model.train()
    return sum(hl) / len(hl)


def versions(revision):
    import importlib.metadata as md

    import torch
    import transformers

    import experts4bit_qlora

    def ver(dist):
        try:
            return md.version(dist)
        except Exception:
            return None

    def where(mod):
        try:
            return os.path.realpath(__import__(mod).__file__)
        except Exception:
            return None

    return {"e4b": experts4bit_qlora.__version__, "e4b_dist": ver("experts4bit-qlora"),
            "e4b_file": os.path.realpath(experts4bit_qlora.__file__), "gnf4": ver("grouped-nf4-gemm"),
            "gnf4_file": where("nf4_grouped"), "torch": torch.__version__, "transformers": transformers.__version__,
            "bitsandbytes": ver("bitsandbytes"), "huggingface_hub": ver("huggingface_hub"), "prefix": os.path.realpath(sys.prefix),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "cc": list(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None,
            "model_revision": revision, "kit_sha": os.environ.get("E4B_SHA"),
            "pycache_prefix": os.environ.get("PYTHONPYCACHEPREFIX")}


def h2d_ceiling():
    """The pinned host-to-device ceiling, as P140's kits read it (REPORTING; None where it cannot be read)."""
    try:
        from experts4bit_qlora.engines.offload import report_offload_environment
        return report_offload_environment(DEVICE, lambda *a, **k: None)
    except Exception as e:
        return {"error": _err(e)}


def run(a):
    import torch

    from experts4bit_qlora.engines import ckpt_offload

    release, k = a.release, a.segment
    if SEGMENTS[k - 1] != release:
        raise SystemExit(f"RDH REFUSED: segment {k} is registered as {SEGMENTS[k - 1]}, not {release}")
    t0 = time.perf_counter()
    tok, pad_id, model, n_fast, handles = load(a.model, release)
    load_s = round(time.perf_counter() - t0, 1)
    print("RDH_LOAD " + json.dumps({"segment": k, "release": release, "seconds": load_s, "n_fast": n_fast,
                                    "n_offloaded": len(handles)}), flush=True)
    try:
        from experts4bit_qlora.engines import train_qkv_fuse
        qkv = {"fused": train_qkv_fuse.TRAIN_QKV_STATS.get("fused"),
               "refused": sorted(train_qkv_fuse.TRAIN_QKV_STATS.get("refused", {}))}
    except Exception as e:
        qkv = {"fused": None, "error": _err(e)}
    rows = [P.encode(tok, ex) for ex in json.load(open(a.data))]
    full = P.micro_batches(rows[: PLAN_STEPS * ACCUM * MB_ROWS + 4 * P.HELD_ROWS], PLAN_STEPS)
    plan = full[:STEPS]
    held = [r for r in rows[PLAN_STEPS * ACCUM * MB_ROWS:] if any(t != -100 for t in r[1])][:P.HELD_ROWS]
    named = adapter_params(model)
    snapshot = [p.detach().to("cpu").clone() for _, p in named]
    rec = {"segment": k, "release": release, "model": a.model, "versions": versions(a.revision),
           "recipe": recipe(), "n_fast": n_fast, "n_offloaded": len(handles),
           "ckpt": dict(ckpt_offload.CKPT_OFFLOAD_STATS), "qkv": qkv, "load_s": load_s, "h2d": h2d_ceiling(),
           "adapter_sha_snapshot": P.adapter_hash([p for _, p in named]), "warmup": None, "speed": None,
           "heldout": None, "error": None}
    if DEVICE == "cuda" and torch.cuda.is_available():
        import bitsandbytes as bnb
        opt_cls = bnb.optim.AdamW8bit
    else:
        opt_cls = torch.optim.AdamW
    wu = warmup(model, named, snapshot, handles, plan, pad_id, release)
    rec["warmup"] = wu
    if wu["error"] is not None:
        rec["error"] = {"phase": "warmup"} | wu["error"]
    else:
        sp = speed_run(model, named, snapshot, handles, plan, pad_id, release, opt_cls)
        rec["speed"] = sp
        if sp["error"] is not None:
            rec["error"] = {"phase": "speed"} | sp["error"]
        else:
            try:
                rec["heldout"] = heldout(model, held, pad_id)
            except Exception as e:
                rec["error"] = {"phase": "heldout"} | _err(e)
    rec["hybrid_train_imported"] = "experts4bit_qlora.engines.hybrid_train" in sys.modules
    with open(os.path.join(a.outdir, f"seg{k}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print("RDH_SEGMENT " + json.dumps({"segment": k, "release": release, "error": rec["error"],
                                       "heldout": rec["heldout"]})[:600], flush=True)
    return 0


def recipe():
    return {"seq": SEQ, "mb_rows": MB_ROWS, "accum": ACCUM, "steps": STEPS, "warm": WARM, "timed": TIMED, "pres": PRES,
            "seed": SEED, "lr": LR, "r": R, "alpha": ALPHA, "rows": [list(r) for r in ROWS], "segments": list(SEGMENTS)}


def self_test():
    n = 0
    assert (SEQ, MB_ROWS, ACCUM, SEED, LR, R, ALPHA) == (2048, 2, 4, 3407, 2e-4, 16, 16) and PLAN_STEPS == 34
    assert (STEPS, WARM, TIMED, PRES) == (14, 2, 12, 4) and WARM + TIMED == STEPS
    n += 1
    assert SEGMENTS == ("A", "N", "N", "A", "N", "A", "A", "N")
    a_pos = [i + 1 for i, x in enumerate(SEGMENTS) if x == "A"]
    n_pos = [i + 1 for i, x in enumerate(SEGMENTS) if x == "N"]
    assert sum(a_pos) == sum(n_pos) == 18 and sum(t * t for t in a_pos) == sum(t * t for t in n_pos) == 102
    n += 1
    assert CONFIG == {"A": (None, None), "B": (1, False), "C": (4, False), "D": (4, True), "E": (1, True)}
    for row in ROWS:
        assert sorted(row) == [0, 1, 2, 3]
    assert all(sorted(col) == [0, 1, 2, 3] for col in zip(*ROWS))
    assert len({(r[i], r[i + 1]) for r in ROWS for i in range(3)}) == 12
    n += 1
    seen = {}
    for s in range(WARM, STEPS):
        o = order("N", s)
        assert sorted(o) == sorted(ARMS_N) and order("A", s) == ["A"] * 4
        for pos, arm in enumerate(o):
            seen[(arm, pos)] = seen.get((arm, pos), 0) + 1
    assert len(seen) == 16 and set(seen.values()) == {3}, seen          # each arm, each position, three times
    n += 1
    for s in range(STEPS):
        assert order("N", s)[trajectory_position("N", s)] == "B" and trajectory_position("A", s) == 0
    n += 1
    assert delta({"x": 5, "y": 2}, {"x": 3, "y": 2}) == {"x": 2, "y": 0}
    n += 1
    print(f"rdh_box self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--release", choices=["A", "N"])
    p.add_argument("--segment", type=int, choices=range(1, 9))
    p.add_argument("--model")
    p.add_argument("--data", help="alpaca rows as a JSON list (the staged slice)")
    p.add_argument("--outdir")
    p.add_argument("--revision", default=None, help="the model revision, recorded")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
