#!/usr/bin/env python3
"""xmb_box.py -- lane XMB's BOX script (bench/xmb/XMB-PREREG.md, #2245). One process, one load, then the warm-up and the six
arms G1a G2a G4a G4b G2b G1b of ``layer_major_step(..., moe_group=g)`` on P140's configuration and fixture.

The fixture is P140's, by import: ``encode``, ``micro_batches``, ``pad``, ``weights_of`` and ``adapter_hash`` come from
``bench/p140/p140_box.py`` (staged beside this file on the box), so the steps and micro-batches are P140's to the byte. The load
is P140's ``_load`` with the device and the fused path made explicit (``--smoke`` is the kit's CPU rehearsal: no fused path,
never a reading).

Writes ``warmup.json`` and ``arm_<tag>.json`` into ``--outdir``; the reducer (``xmb_reduce.py``) reads them.

    python xmb_box.py --model DIR --data data.json --outdir DIR [--revision SHA]
    python xmb_box.py --self-test
"""
import argparse
import gc
import json
import math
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
WARM, TIMED, HELD_ROWS = P.WARM, P.TIMED, P.HELD_ROWS       # 2, 32, 16
SEED, LR, R, ALPHA = P.SEED, P.LR, P.R, P.ALPHA             # 3407, 2e-4, 16, 16
TAGS = ("G1a", "G2a", "G4a", "G4b", "G2b", "G1b")            # XMB-PREREG.md: the arms' order
WARMUP_GROUPS = (1, 2, 4)


def group_of(tag):
    return int(tag[1])


def _cuda():
    import torch
    return torch.cuda.is_available()


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _peak():
    import torch
    return torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0


def _allocated():
    import torch
    return torch.cuda.memory_allocated() if torch.cuda.is_available() else 0


def _reset_peak():
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def kernel_counters():
    """grouped-nf4-gemm's route and tile counters, as plain dicts (empty where the kernel package is absent)."""
    out = {}
    for mod, name in (("nf4_qlora", "LORA_PATH_STATS"), ("nf4_grouped", "PREFILL_BM_STATS"), ("nf4_route", "ROUTE_STATS")):
        try:
            m = __import__(mod)
            out[name] = {str(k): int(v) for k, v in getattr(m, name).items()}
        except Exception:
            out[name] = {}
    return out


def counter_delta(after, before):
    return {name: {k: v - before.get(name, {}).get(k, 0) for k, v in d.items()} for name, d in after.items()}


def xmb_counters():
    from experts4bit_qlora.engines import layer_major as lm
    return {"dispatches": lm.XMB_STATS["dispatches"], "micro_batches": lm.XMB_STATS["micro_batches"]}


def adapter_params(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def capture_grads(named):
    """The reference: every adapter gradient on the host (``None`` for a parameter with no gradient)."""
    return {n: (None if p.grad is None else p.grad.detach().to("cpu", copy=True)) for n, p in named}


def compare_grads(named, ref):
    """Step-0 gradients against the reference, one tensor at a time on the device, fp64 sums: the global cosine, each tensor's
    relative L2 difference (max, median), and the tensors whose reference norm is zero counted apart with the largest norm the
    compared arm has there."""
    import torch
    dot = nr = ng = 0.0
    rel, zero_n, zero_max = [], 0, 0.0
    for n, p in named:
        r = ref.get(n)
        if p.grad is None and r is None:
            zero_n += 1
            continue
        dev = p.grad.device if p.grad is not None else getattr(p, "device", "cpu")
        g = p.grad.detach().double() if p.grad is not None else torch.zeros(r.shape, dtype=torch.float64, device=dev)
        r = torch.zeros_like(g) if r is None else r.to(dev).double()
        dot += float((g * r).sum())
        rr, gg = float((r * r).sum()), float((g * g).sum())
        nr += rr
        ng += gg
        if rr == 0.0:
            zero_n += 1
            zero_max = max(zero_max, math.sqrt(gg))
        else:
            rel.append(float((g - r).norm()) / math.sqrt(rr))
        del g, r
    srt = sorted(rel)
    med = (srt[len(srt) // 2] if len(srt) % 2 else (srt[len(srt) // 2 - 1] + srt[len(srt) // 2]) / 2) if srt else None
    cos = dot / math.sqrt(nr * ng) if nr > 0 and ng > 0 else None
    return {"cosine": cos, "max_rel": max(rel) if rel else None, "median_rel": med, "n_tensors": len(rel) + zero_n,
            "n_zero_ref": zero_n, "zero_ref_max_norm": zero_max}


def heldout(model, held, pad_id, device):
    import torch
    model.eval()
    with torch.no_grad():
        hl = [float(model(**P.pad(held[i:i + MB_ROWS], pad_id, device)).loss) for i in range(0, len(held), MB_ROWS)]
    model.train()
    return sum(hl) / len(hl)


def load(model_dir, device, smoke):
    """P140's ``_load`` (bench/p140/p140_box.py): bf16, r 16 / alpha 16, experts offloaded and pinned, NF4; Hugging Face's
    non-reentrant checkpoint first, then ``enable_fast_train(dgrad=True)``, which routes every layer through e4b's reentrant
    checkpoint. ``smoke``: the CPU rehearsal (fp32, nothing pinned, no fused path)."""
    import torch
    from transformers import AutoTokenizer

    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.loader import load_moe_4bit_streaming

    if not smoke:                       # the copy counter records CUDA events; the CPU rehearsal counts no stagings
        os.environ["E4B_OFFLOAD_STATS"] = "1"
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(model_dir)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model, _ = load_moe_4bit_streaming(model_dir, device, torch.float32 if smoke else torch.bfloat16, r=R, alpha=ALPHA,
                                       offload=True, pin=not smoke, quant_type="nf4")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    n_fast = 0
    if not smoke:
        from experts4bit_qlora.engines.fast import enable_fast_train
        n_fast = enable_fast_train(model, dgrad=True)
        if n_fast <= 0:
            raise SystemExit(f"XMB REFUSED: enable_fast_train patched {n_fast} modules")
    else:
        from experts4bit_qlora.engines.ckpt_offload import enable_checkpoint_offload
        enable_checkpoint_offload(model, explicit=False, mode="reentrant")     # the checkpoint the fused path installs
    return tok, pad_id, model, n_fast, off.offload_handles(model)


def reset(model, named, snapshot, handles):
    """P140's ``_reset``: adapters back to the snapshot, no grads, every offloaded layer evicted, caches and peaks reset, seeds."""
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


def run_steps(model, plan, pad_id, device, g, handles, opt, steps, named, ref_holder):
    """The timed loop at ``moe_group=g``. One record per step, appended as it ends (an OOM keeps the steps before it). Step 0:
    after its backward and before its optimizer step, with the clock stopped, the gradient comparison against the reference
    (``ref_holder["ref"]``, captured here when empty: the first arm)."""
    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.engines.layer_major import layer_major_step

    for s, mbs in enumerate(plan):
        batches = [P.pad(mb, pad_id, device) for mb in mbs]
        w = P.weights_of(batches)
        off.reset_offload_stats()
        _reset_peak()
        k0, x0 = kernel_counters(), xmb_counters()
        _sync()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        losses = layer_major_step(model, batches, w, handles=handles, moe_group=g)
        _sync()
        t1 = time.perf_counter()
        grads = None
        if s == 0:
            if ref_holder.get("ref") is None:
                ref_holder["ref"] = capture_grads(named)
            grads = compare_grads(named, ref_holder["ref"])
            _sync()
        t2 = time.perf_counter()
        opt.step()
        _sync()
        t3 = time.perf_counter()
        x1 = xmb_counters()
        rec = {"step": s, "wall_s": (t1 - t0) + (t3 - t2), "loss": sum(float(x) * wk for x, wk in zip(losses, w)),
               "stagings": len(off._stats().copies), "peak_alloc": _peak(),
               "xmb": {k: x1[k] - x0[k] for k in x1}, "kernel": counter_delta(kernel_counters(), k0)}
        if grads is not None:
            rec["grads_vs_ref"] = grads
        print("XMB_STEP " + json.dumps({k: rec[k] for k in ("step", "wall_s", "loss", "stagings", "peak_alloc")}), flush=True)
        rec["losses"] = [float(x) for x in losses]
        rec["losses_hex"] = [float(x).hex() for x in losses]
        steps.append(rec)


def _versions(revision):
    import importlib.metadata as md

    import torch
    import transformers

    def commit(dist):
        try:
            return json.loads(md.distribution(dist).read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
        except Exception:
            return None

    def ver(dist):
        try:
            return md.version(dist)
        except Exception:
            return None

    return {"torch": torch.__version__, "transformers": transformers.__version__, "bitsandbytes": ver("bitsandbytes"),
            "gnf4": ver("grouped-nf4-gemm"), "gnf4_commit": commit("grouped-nf4-gemm"), "e4b": ver("experts4bit-qlora"),
            "e4b_commit": commit("experts4bit-qlora"), "e4b_sha_env": os.environ.get("E4B_SHA"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "cc": list(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None,
            "model_revision": revision}


def recipe():
    return {"seq": SEQ, "mb_rows": MB_ROWS, "accum": ACCUM, "warm": WARM, "timed": TIMED, "seed": SEED, "lr": LR, "r": R,
            "alpha": ALPHA, "held_rows": HELD_ROWS, "tags": list(TAGS)}


def warmup(model, named, snapshot, handles, plan, pad_id, device, held):
    """The registered warm-up, in its order: the untrained held-out loss; P140's stock forward and backward on step 0's first
    micro-batch; a gradient comparison of those gradients against themselves; layer-major on step 0's micro-batches at g = 1,
    2, 4 (the model out of the split-verified set before g = 4), each guard reading copied; a reset after each. A raise is
    recorded and ends the warm-up."""
    from experts4bit_qlora.engines import layer_major as lm
    from experts4bit_qlora.engines import offload as off

    rec = {"heldout_untrained": heldout(model, held, pad_id, device), "calls": [], "error": None}
    model.train()
    off.reset_offload_stats()
    model(**P.pad(plan[0][0], pad_id, device)).loss.backward()
    _sync()
    rec["stock_stagings"] = len(off._stats().copies)
    ref = capture_grads(named)
    rec["self_compare"] = compare_grads(named, ref)
    del ref
    reset(model, named, snapshot, handles)
    batches = [P.pad(mb, pad_id, device) for mb in plan[0]]
    for g in WARMUP_GROUPS:
        if g == 4:
            lm._XMB_VERIFIED.discard(model)
        lm.XMB_STATS["guard"] = None
        call = {"moe_group": g}
        try:
            losses = lm.layer_major_step(model, batches, P.weights_of(batches), handles=handles, moe_group=g)
            _sync()
            call["losses"] = [float(x) for x in losses]
        except Exception as e:                      # recorded for the reducer; nothing after it runs
            call["error"] = {"type": type(e).__name__, "message": str(e)[:600]}
            rec["error"] = call["error"] | {"moe_group": g}
        call["stagings"] = len(off._stats().copies)
        call["guard"] = json.loads(json.dumps(lm.XMB_STATS["guard"])) if lm.XMB_STATS["guard"] is not None else None
        rec["calls"].append(call)
        reset(model, named, snapshot, handles)
        print("XMB_WARMUP " + json.dumps(call)[:1200], flush=True)
        if "error" in call:
            break
    return rec


def run(a):
    import torch

    from experts4bit_qlora.engines import ckpt_offload

    device = "cuda" if (_cuda() and not a.smoke) else "cpu"
    t0 = time.perf_counter()
    tok, pad_id, model, n_fast, handles = load(a.model, device, a.smoke)
    load_s = round(time.perf_counter() - t0, 1)
    print("XMB_LOAD " + json.dumps({"seconds": load_s, "n_fast": n_fast, "n_offloaded": len(handles)}), flush=True)
    rows = [P.encode(tok, ex) for ex in json.load(open(a.data))]
    n_steps = WARM + TIMED
    plan = P.micro_batches(rows[: n_steps * ACCUM * MB_ROWS + 4 * HELD_ROWS], n_steps)
    held = [r for r in rows[n_steps * ACCUM * MB_ROWS:] if any(t != -100 for t in r[1])][:HELD_ROWS]
    named = adapter_params(model)
    snapshot = [p.detach().to("cpu").clone() for _, p in named]
    snap_hash = P.adapter_hash([p for _, p in named])
    common = {"model": a.model, "versions": _versions(a.revision), "recipe": recipe(), "n_fast": n_fast,
              "n_offloaded": len(handles), "ckpt": dict(ckpt_offload.CKPT_OFFLOAD_STATS), "load_s": load_s,
              "smoke": bool(a.smoke)}
    wu = warmup(model, named, snapshot, handles, plan, pad_id, device, held)
    mem_baseline = _allocated()
    json.dump({**common, **wu, "mem_baseline": mem_baseline, "adapter_sha_snapshot": snap_hash},
              open(os.path.join(a.outdir, "warmup.json"), "w"), indent=1)
    if wu["error"] is not None:
        print("XMB_STOP the warm-up raised " + json.dumps(wu["error"])[:400], flush=True)
        return 0
    ref_holder = {"ref": None}
    import bitsandbytes as bnb

    for tag in TAGS:
        g = group_of(tag)
        reset(model, named, snapshot, handles)
        start_hash = P.adapter_hash([p for _, p in named])
        mem_at_start = _allocated()
        opt = (bnb.optim.AdamW8bit if device == "cuda" else torch.optim.AdamW)([p for _, p in named], lr=LR)
        steps = []
        out = {**common, "tag": tag, "moe_group": g, "adapter_sha_at_start": start_hash, "adapter_sha_snapshot": snap_hash,
               "mem_at_start": mem_at_start, "mem_baseline": mem_baseline, "steps": steps}
        try:
            run_steps(model, plan, pad_id, device, g, handles, opt, steps, named, ref_holder)
            out["step0_losses"] = steps[0]["losses"]
            out["step0_hex"] = steps[0]["losses_hex"]
            out["heldout"] = heldout(model, held, pad_id, device)
        except torch.cuda.OutOfMemoryError as e:
            out["oom"] = f"step {len(steps)}: {str(e)[:300]}"
        for st in steps[1:]:
            st.pop("losses", None)
            st.pop("losses_hex", None)
        json.dump(out, open(os.path.join(a.outdir, f"arm_{tag}.json"), "w"), indent=1)
        print("XMB_ARM " + json.dumps({k: out.get(k) for k in ("tag", "moe_group", "heldout", "step0_losses", "oom")}),
              flush=True)
        del opt
        gc.collect()
    return 0


def self_test():
    n = 0
    assert TAGS == ("G1a", "G2a", "G4a", "G4b", "G2b", "G1b") and [group_of(t) for t in TAGS] == [1, 2, 4, 4, 2, 1]
    n += 1
    assert (SEQ, MB_ROWS, ACCUM, WARM, TIMED, HELD_ROWS) == (2048, 2, 4, 2, 32, 16)
    assert (SEED, LR, R, ALPHA) == (3407, 2e-4, 16, 16)
    n += 1
    assert WARMUP_GROUPS == (1, 2, 4)
    n += 1
    assert counter_delta({"A": {"x": 5, "y": 2}}, {"A": {"x": 3}}) == {"A": {"x": 2, "y": 2}}
    n += 1
    try:
        import torch
    except ImportError:
        print(f"xmb_box self-test OK ({n} cases; torch absent, the gradient cases skipped)")
        return 0

    class Prm:
        def __init__(self, g):
            self.grad = g

    a = [("a", Prm(torch.tensor([1.0, 2.0]))), ("z", Prm(torch.zeros(3))), ("n", Prm(None))]
    ref = capture_grads(a)
    same = compare_grads(a, ref)
    assert abs(same["cosine"] - 1.0) < 1e-12 and same["max_rel"] == 0.0, same
    assert same["n_zero_ref"] == 2 and same["n_tensors"] == 3, same      # the zero tensor and the gradient-less one
    n += 1
    a2 = [("a", Prm(torch.tensor([1.0, 2.5]))), ("z", Prm(torch.tensor([0.0, 3.0, 4.0]))), ("n", Prm(None))]
    c = compare_grads(a2, ref)
    assert abs(c["max_rel"] - 0.5 / math.sqrt(5)) < 1e-12 and c["zero_ref_max_norm"] == 5.0, c
    assert abs(c["cosine"] - (1.0 + 5.0) / (math.sqrt(5) * math.sqrt(1 + 6.25 + 25))) < 1e-12, c
    n += 1
    print(f"xmb_box self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--model")
    p.add_argument("--data", help="alpaca rows as a JSON list (the staged slice)")
    p.add_argument("--outdir")
    p.add_argument("--revision", default=None, help="the model revision, recorded")
    p.add_argument("--smoke", action="store_true", help="the kit's CPU rehearsal: never a reading")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
