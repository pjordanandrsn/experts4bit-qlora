#!/usr/bin/env python3
"""bpf_box.py -- lane BPF's BOX script (bench/bpf/BPF-PREREG.md, #2273). One process, one load.

RPX's box (bench/rpx/rpx_box.py) by named substitution: what BPF varies is ``E4B_BACKWARD_PREFETCH`` on
``layer_major_step`` at ``moe_group=1``, with ``E4B_ROUTE_PLAN_REUSE=1`` in both arms: the arms off and on. In order: the
load and the adapter snapshot; the warm-up (P140's stock forward and backward, then one ``layer_major_step`` per arm on
step 0's micro-batches: off runs layer-major's drift guard, on is the process's first backward with the flag on and only
learns); the census under sync debug mode; the speed run, ONE training trajectory of 34 steps in which every step presents
its micro-batches four times (each arm twice, in the registered order, the draws swapping halves every two steps) before
one optimizer step; then the identity probe under e4b's deterministic mode (at moe_group 4, then 1), with the held-out
loss after each moe_group 1 arm. Every call records its copies by policy (``E4B_OFFLOAD_STATS``'s events: counts, copy
time, prefetch stall and slack) and the change of ``BPF_STATS``. ``--smoke`` is the kit's CPU rehearsal (no fused path,
never a reading).

Writes ``warmup.json``, ``census.json``, ``speed.json`` and ``probe.json`` into ``--outdir``; ``bpf_reduce.py`` reads them.

    python bpf_box.py --model DIR --data data.json --outdir DIR [--revision SHA] [--smoke]
    python bpf_box.py --self-test
"""
import argparse
import gc
import hashlib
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
WARM, TIMED = P.WARM, P.TIMED                               # 2, 32
SEED, LR, R, ALPHA = P.SEED, P.LR, P.R, P.ALPHA             # 3407, 2e-4, 16, 16
ARMS = ("off", "on")                                        # BPF-PREREG.md: index 0, 1
ROWS = ((0, 1), (1, 0))                                     # the 2 x 2 square, row s mod 2 at step s
PROBE_TAGS = ("P4_off_1", "P4_on_1", "P4_off_2", "P4_on_2", "P1_off_1", "P1_on_1", "P1_off_2", "P1_on_2")
PROBE_STEPS = 3
FLAG = "E4B_BACKWARD_PREFETCH"
RPR_FLAG = "E4B_ROUTE_PLAN_REUSE"                           # on in both arms (BPF-PREREG.md, "The question")
COUNTERS = ("built", "recorded", "reused", "fresh", "shape_fallback", "checks", "mismatches")
BPF_COUNTERS = ("linked", "issued", "consumed", "ready", "in_flight", "unused", "backward_sync")


def prefetch_of(arm):
    return arm == "on"


def order(s):
    """The registered presentation order of step ``s``: [(arm, draw)] x 4. The step's row in order, then reversed; the
    first half is the ``a`` draws when floor(s / 2) is even, the ``b`` draws when it is odd."""
    row = ROWS[s % 2]
    first, second = ("a", "b") if (s // 2) % 2 == 0 else ("b", "a")
    return [(ARMS[i], first) for i in row] + [(ARMS[i], second) for i in reversed(row)]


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
    """grouped-nf4-gemm's route and tile counters, as plain dicts (empty where the kernel package is absent). XMB's."""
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


def rpr_counters():
    from experts4bit_qlora.engines import route_plan
    return {k: route_plan.STATS[k] for k in COUNTERS}


def bpf_counters():
    from experts4bit_qlora.engines import offload as off
    return {k: off.BPF_STATS[k] for k in BPF_COUNTERS}


def delta(after, before):
    return {k: after[k] - before[k] for k in after}


def set_flag(on):
    """The flag is read at every stage (engines/offload.py, ``stage``), so setting it between steps switches it. The
    counters are not reset: each call records their change."""
    os.environ[FLAG] = "1" if on else "0"


def staging_record():
    """The copies since the last ``reset_offload_stats()``, from ``E4B_OFFLOAD_STATS``'s per-copy events: the count per
    policy and, where the events are timed (CUDA), each policy's summed copy time, the mean, and the prefetch stall and
    slack (``offload_stats_report``, which synchronises once; read after the wall)."""
    from experts4bit_qlora.engines import offload as off
    stats = off._STATS
    copies = list(stats.copies) if stats is not None else []
    by_policy = {}
    for c in copies:
        by_policy[c[4]] = by_policy.get(c[4], 0) + 1
    rec = {"stagings": len(copies), "by_policy": by_policy, "copy_ms": None, "mean_copy_ms": None, "stall_ms": None,
           "slack_ms": None}
    if copies and _cuda():
        rep = off.offload_stats_report()
        if rep is not None:
            rec["copy_ms"] = {k: v["mean_stage_ms"] * v["stages"] for k, v in rep["by_policy"].items()}
            rec["mean_copy_ms"] = {k: v["mean_stage_ms"] for k, v in rep["by_policy"].items()}
            rec["stall_ms"], rec["slack_ms"] = rep["stall_ms"], rep["slack_ms"]
    return rec


def adapter_params(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def fingerprint(named, attr):
    """RPR's: sha256 over (name, dtype, shape, bytes) of each tensor in order; attr 'grad' hashes ``.grad`` ('-' if None)."""
    import torch
    h = hashlib.sha256()
    for name, p in named:
        t = p.grad if attr == "grad" else p
        h.update(name.encode())
        if t is None:
            h.update(b"-")
            continue
        t = t.detach()
        h.update(f"{t.dtype}{tuple(t.shape)}".encode())
        h.update(t.to("cpu").contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def capture_grads(named):
    """XMB's reference: every adapter gradient on the host (``None`` for a parameter with no gradient)."""
    return {n: (None if p.grad is None else p.grad.detach().to("cpu", copy=True)) for n, p in named}


def compare_grads(named, ref):
    """XMB's comparison, unchanged: one tensor at a time on the device, fp64 sums; the global cosine, each tensor's relative
    L2 difference (max, median), the tensors whose reference norm is zero counted apart."""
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


def load(model_dir, device, smoke):
    """XMB's load (P140's ``_load``): bf16, r 16 / alpha 16, experts offloaded and pinned, NF4; Hugging Face's non-reentrant
    checkpoint first, then ``enable_fast_train(dgrad=True)``, which routes every layer through e4b's reentrant checkpoint.
    ``smoke``: the CPU rehearsal (fp32, nothing pinned, no fused path; e4b's reentrant checkpoint installed directly)."""
    import torch
    from transformers import AutoTokenizer

    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.loader import load_moe_4bit_streaming

    if not smoke:                       # the copy counter records CUDA events; the CPU rehearsal counts no stagings
        os.environ["E4B_OFFLOAD_STATS"] = "1"
    os.environ[RPR_FLAG] = "1"
    set_flag(False)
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
            raise SystemExit(f"BPF REFUSED: enable_fast_train patched {n_fast} modules")
    else:
        from experts4bit_qlora.engines.ckpt_offload import enable_checkpoint_offload
        enable_checkpoint_offload(model, explicit=False, mode="reentrant")     # the checkpoint the fused path installs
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


def _peak_reserved():
    import torch
    return torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0


def present(model, batches, w, arm, handles, opt):
    """One presentation: the flag set, the copy records and the peak counters reset, then the wall over ``zero_grad``
    and one ``layer_major_step`` at ``moe_group=1`` (CUDA-synchronised at both ends); the copy records are read after the
    wall. A raise propagates to the caller, which records it."""
    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.engines.layer_major import layer_major_step

    set_flag(prefetch_of(arm))
    off.reset_offload_stats()
    _reset_peak()
    c0, b0, k0 = rpr_counters(), bpf_counters(), kernel_counters()
    _sync()
    t0 = time.perf_counter()
    if opt is not None:
        opt.zero_grad(set_to_none=True)
    losses = layer_major_step(model, batches, w, handles=handles, moe_group=1)
    _sync()
    wall = time.perf_counter() - t0
    rec = {"arm": arm, "wall_s": wall, "losses": [float(x) for x in losses],
           "losses_hex": [float(x).hex() for x in losses], "peak_alloc": _peak(), "peak_reserved": _peak_reserved(),
           "rpr": delta(rpr_counters(), c0), "bpf": delta(bpf_counters(), b0),
           "kernel": counter_delta(kernel_counters(), k0)}
    rec.update(staging_record())
    return rec


def warmup(model, named, snapshot, handles, plan, pad_id, device):
    """The registered warm-up: P140's stock forward and backward on step 0's first micro-batch (flag off), then one
    layer-major step per arm on step 0's micro-batches, in the arms' order (off: layer-major's drift guard; on: the
    process's first backward with the flag on, which only learns), a reset before each. A raise is recorded and ends the
    warm-up."""
    from experts4bit_qlora.engines import offload as off

    rec = {"calls": [], "error": None}
    reset(model, named, snapshot, handles)
    set_flag(False)
    off.reset_offload_stats()
    model(**P.pad(plan[0][0], pad_id, device)).loss.backward()
    _sync()
    rec["stock_stagings"] = len(off._stats().copies)
    batches = [P.pad(mb, pad_id, device) for mb in plan[0]]
    for arm in ARMS:
        reset(model, named, snapshot, handles)
        call = {"arm": arm}
        try:
            call.update(present(model, batches, P.weights_of(batches), arm, handles, None))
        except Exception as e:                      # recorded for the reducer; nothing after it runs but the probe
            call["error"] = _err(e)
            rec["error"] = call["error"] | {"arm": arm}
            call.update(staging_record())
        rec["calls"].append(call)
        print("BPF_WARMUP " + json.dumps({k: call.get(k) for k in ("arm", "wall_s", "by_policy", "rpr", "bpf", "error")})
              [:900], flush=True)
        if "error" in call:
            break
    reset(model, named, snapshot, handles)
    return rec


def census(model, named, snapshot, handles, plan, pad_id, device):
    """RPR's census: one presentation per arm on step 0's micro-batches, each after a reset, under sync debug mode "warn"
    (CUDA only), set back to "default" after each. A raise is recorded and ends the census."""
    import warnings

    import torch
    out = {"arms": {}, "error": None}
    batches = [P.pad(mb, pad_id, device) for mb in plan[0]]
    for arm in ARMS:
        reset(model, named, snapshot, handles)
        rec = {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if torch.cuda.is_available():
                torch.cuda.set_sync_debug_mode("warn")
            try:
                rec = present(model, batches, P.weights_of(batches), arm, handles, None)
            except Exception as e:
                out["error"] = _err(e) | {"arm": arm}
            finally:
                if torch.cuda.is_available():
                    torch.cuda.set_sync_debug_mode("default")
        _sync()
        n_sync = sum("synchroniz" in str(w.message).lower() for w in caught) if torch.cuda.is_available() else None
        out["arms"][arm] = {"flagged_syncs": n_sync, "rpr": rec.get("rpr"), "bpf": rec.get("bpf"),
                            "by_policy": rec.get("by_policy"), "stagings": rec.get("stagings")}
        if out["error"] is not None:
            break
    reset(model, named, snapshot, handles)
    print("BPF_CENSUS " + json.dumps(out)[:900], flush=True)
    return out


def speed_run(model, named, snapshot, handles, plan, pad_id, device, opt_cls):
    """The registered speed run: one trajectory; per step the micro-batches padded once, four presentations in the step's
    order, then one optimizer step on the last presentation's gradients. At step 0 the gradient comparison against
    off_a's (its first presentation), after each wall. A raise is recorded in its presentation and ends the run."""
    reset(model, named, snapshot, handles)
    out = {"adapter_sha_at_start": P.adapter_hash([p for _, p in named]), "mem_at_start": _allocated(), "steps": [],
           "error": None}
    opt = opt_cls([p for _, p in named], lr=LR)
    ref = None
    for s, mbs in enumerate(plan):
        batches = [P.pad(mb, pad_id, device) for mb in mbs]
        w = P.weights_of(batches)
        step = {"step": s, "order": [f"{a}_{d}" for a, d in order(s)], "presentations": []}
        out["steps"].append(step)
        for pos, (arm, draw) in enumerate(order(s)):
            pr = {"position": pos + 1, "arm": arm, "draw": draw}
            try:
                pr.update(present(model, batches, w, arm, handles, opt))
            except Exception as e:
                pr["error"] = _err(e)
                step["presentations"].append(pr)
                out["error"] = pr["error"] | {"step": s, "position": pos + 1, "arm": arm, "draw": draw}
                print("BPF_STOP " + json.dumps(out["error"])[:600], flush=True)
                return out
            if s == 0:
                if ref is None:
                    ref = capture_grads(named)          # the step's first presentation: off_a
                pr["grads_vs_ref"] = compare_grads(named, ref)
                _sync()
            step["presentations"].append(pr)
        opt.step()
        _sync()
        step["loss"] = sum(x * wk for x, wk in zip(step["presentations"][-1]["losses"], w))
        if s > 0:
            for pr in step["presentations"]:
                pr.pop("losses", None)                  # the hex stays (REPORTING: same-g equality at every step)
        print("BPF_STEP " + json.dumps({"step": s, "walls": {f"{p['arm']}_{p['draw']}": round(p["wall_s"], 4)
                                                            for p in step["presentations"]}}), flush=True)
    del ref
    out["adapter_sha_end"] = P.adapter_hash([p for _, p in named])
    return out


def heldout(model, held, pad_id, device):
    """P140's held-out loss: the held rows as micro-batches of ``MB_ROWS``, eval mode, ``no_grad``, the mean of the losses;
    then ``model.train()`` again, so the next arm's forwards are training forwards (checkpointed)."""
    import torch
    model.eval()
    try:
        with torch.no_grad():
            hl = [float(model(**P.pad(held[i:i + MB_ROWS], pad_id, device)).loss) for i in range(0, len(held), MB_ROWS)]
    finally:
        model.train()
    v = sum(hl) / len(hl)
    return {"heldout": v, "heldout_hex": float(v).hex(), "n_rows": len(held)}


def probe(model, named, snapshot, handles, plan, held, pad_id, device, opt_cls):
    """RPX's identity probe with the flag in RPR's place (BPF-PREREG.md, P1 and P1x), RPR on throughout: e4b's
    deterministic mode, eight arms of 3 steps from the snapshot at moe_group 4 then 1, each after a reset with
    ``reset_route_plan_reuse()`` and a new optimizer; per step the losses' hex, the gradient fingerprint (after the
    backward, before the optimizer step), the copies by policy and the plan and BPF counters; the adapters' fingerprint at
    the end, and for the moe_group 1 arms the held-out loss (P4)."""
    from experts4bit_qlora.engines import layer_major as lm
    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.engines import route_plan
    from experts4bit_qlora.engines import train_determinism as td

    out = {"error": None, "arms": {}}
    try:
        td.enable_training_determinism()
        os.environ["E4B_TRAIN_DETERMINISTIC"] = "1"
    except Exception as e:                       # recorded; P1 reads UNTESTED
        out["error"] = _err(e)
        print("BPF_PROBE_ERROR " + json.dumps(out["error"])[:400], flush=True)
        return out
    for tag in PROBE_TAGS:
        g, on = int(tag[1]), "_on_" in tag
        reset(model, named, snapshot, handles)
        route_plan.reset_route_plan_reuse()
        set_flag(on)
        rec = {"tag": tag, "moe_group": g, "prefetch": on, "adapter_sha_at_start": fingerprint(named, "data"), "steps": []}
        opt = opt_cls([p for _, p in named], lr=LR)
        try:
            for s, mbs in enumerate(plan[:PROBE_STEPS]):
                batches = [P.pad(mb, pad_id, device) for mb in mbs]
                off.reset_offload_stats()
                c0, b0 = rpr_counters(), bpf_counters()
                guarded = model not in lm._VERIFIED or (g > 1 and model not in lm._XMB_VERIFIED)  # a guard runs here
                opt.zero_grad(set_to_none=True)
                losses = lm.layer_major_step(model, batches, P.weights_of(batches), handles=handles, moe_group=g)
                _sync()
                st = {"step": s, "losses_hex": [float(x).hex() for x in losses], "grad_sha": fingerprint(named, "grad"),
                      "rpr": delta(rpr_counters(), c0), "bpf": delta(bpf_counters(), b0), "guarded": guarded}
                cp = staging_record()
                st["stagings"], st["by_policy"] = cp["stagings"], cp["by_policy"]
                opt.step()
                _sync()
                rec["steps"].append(st)
            rec["adapter_sha_end"] = fingerprint(named, "data")
            if g == 1:
                rec.update(heldout(model, held, pad_id, device))
        except Exception as e:
            rec["error"] = _err(e)
        del opt
        out["arms"][tag] = rec
        print("BPF_PROBE " + json.dumps({k: rec.get(k) for k in ("tag", "error", "adapter_sha_end", "heldout_hex")}),
              flush=True)
    os.environ.pop("E4B_TRAIN_DETERMINISTIC", None)
    return out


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
            "model_revision": revision, "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def recipe():
    return {"seq": SEQ, "mb_rows": MB_ROWS, "accum": ACCUM, "warm": WARM, "timed": TIMED, "seed": SEED, "lr": LR, "r": R,
            "alpha": ALPHA, "arms": list(ARMS), "rows": [list(r) for r in ROWS], "probe_steps": PROBE_STEPS}


def _dump(outdir, name, obj):
    with open(os.path.join(outdir, name), "w") as f:
        json.dump(obj, f, indent=1)


def run(a):
    import torch

    from experts4bit_qlora.engines import ckpt_offload

    device = "cuda" if (_cuda() and not a.smoke) else "cpu"
    t0 = time.perf_counter()
    tok, pad_id, model, n_fast, handles = load(a.model, device, a.smoke)
    load_s = round(time.perf_counter() - t0, 1)
    print("BPF_LOAD " + json.dumps({"seconds": load_s, "n_fast": n_fast, "n_offloaded": len(handles)}), flush=True)
    rows = [P.encode(tok, ex) for ex in json.load(open(a.data))]
    n_steps = WARM + TIMED
    plan = P.micro_batches(rows[: n_steps * ACCUM * MB_ROWS + 4 * P.HELD_ROWS], n_steps)
    held = [r for r in rows[n_steps * ACCUM * MB_ROWS:] if any(t != -100 for t in r[1])][:P.HELD_ROWS]   # P140's
    named = adapter_params(model)
    snapshot = [p.detach().to("cpu").clone() for _, p in named]
    common = {"model": a.model, "versions": _versions(a.revision), "recipe": recipe(), "n_fast": n_fast,
              "n_offloaded": len(handles), "ckpt": dict(ckpt_offload.CKPT_OFFLOAD_STATS), "load_s": load_s,
              "smoke": bool(a.smoke), "adapter_sha_snapshot": P.adapter_hash([p for _, p in named])}
    if device == "cuda":
        import bitsandbytes as bnb
        opt_cls = bnb.optim.AdamW8bit
    else:
        opt_cls = torch.optim.AdamW
    wu = warmup(model, named, snapshot, handles, plan, pad_id, device)
    _dump(a.outdir, "warmup.json", {**common, **wu})
    if wu["error"] is None:
        cen = census(model, named, snapshot, handles, plan, pad_id, device)
        _dump(a.outdir, "census.json", {**common, **cen})
        if cen["error"] is None:
            sp = speed_run(model, named, snapshot, handles, plan, pad_id, device, opt_cls)
            _dump(a.outdir, "speed.json", {**common, **sp})
    else:
        print("BPF_STOP the warm-up raised " + json.dumps(wu["error"])[:400], flush=True)
    gc.collect()
    pr = probe(model, named, snapshot, handles, plan, held, pad_id, device, opt_cls)
    _dump(a.outdir, "probe.json", {**common, **pr})
    return 0


def self_test():
    n = 0
    assert ARMS == ("off", "on") and [prefetch_of(x) for x in ARMS] == [False, True]
    assert FLAG == "E4B_BACKWARD_PREFETCH" and RPR_FLAG == "E4B_ROUTE_PLAN_REUSE"
    n += 1
    assert (SEQ, MB_ROWS, ACCUM, WARM, TIMED) == (2048, 2, 4, 2, 32) and (SEED, LR, R, ALPHA) == (3407, 2e-4, 16, 16)
    n += 1
    assert order(0) == [("off", "a"), ("on", "a"), ("on", "b"), ("off", "b")]
    assert order(1) == [("on", "a"), ("off", "a"), ("off", "b"), ("on", "b")]
    assert [d for _, d in order(2)] == ["b", "b", "a", "a"]
    for s in range(34):
        o = order(s)
        assert sorted(o) == sorted((arm, d) for arm in ARMS for d in "ab"), s
        assert [x for x, _ in o[:2]] == [x for x, _ in reversed(o[2:])]
    n += 1
    # over any four consecutive steps each arm-draw takes each position once; over the timed steps 2..33, 8 times
    for s0 in range(31):
        seen = {}
        for s in range(s0, s0 + 4):
            for pos, ad in enumerate(order(s)):
                seen[(ad, pos)] = seen.get((ad, pos), 0) + 1
        assert set(seen.values()) == {1} and len(seen) == 16, (s0, seen)
    seen = {}
    for s in range(WARM, WARM + TIMED):
        for pos, ad in enumerate(order(s)):
            seen[(ad, pos)] = seen.get((ad, pos), 0) + 1
    assert set(seen.values()) == {8} and len(seen) == 16, seen
    n += 1
    assert counter_delta({"A": {"x": 5, "y": 2}}, {"A": {"x": 3}}) == {"A": {"x": 2, "y": 2}}
    assert PROBE_TAGS[:4] == ("P4_off_1", "P4_on_1", "P4_off_2", "P4_on_2") and [int(t[1]) for t in PROBE_TAGS] == [4] * 4 + [1] * 4
    assert BPF_COUNTERS == ("linked", "issued", "consumed", "ready", "in_flight", "unused", "backward_sync")
    n += 1
    try:
        import torch
    except ImportError:
        print(f"bpf_box self-test OK ({n} cases; torch absent, the tensor cases skipped)")
        return 0

    class Prm:
        def __init__(self, g):
            self.grad = g

    a = [("a", Prm(torch.tensor([1.0, 2.0]))), ("z", Prm(torch.zeros(3))), ("n", Prm(None))]
    ref = capture_grads(a)
    same = compare_grads(a, ref)
    assert abs(same["cosine"] - 1.0) < 1e-12 and same["max_rel"] == 0.0 and same["n_zero_ref"] == 2, same
    n += 1
    x = [("x", torch.zeros(3, dtype=torch.bfloat16))]
    fx = fingerprint(x, "data")
    assert fx == fingerprint([("x", torch.zeros(3, dtype=torch.bfloat16))], "data")
    assert fx != fingerprint([("x", torch.zeros(3, dtype=torch.float32))], "data")
    neg = torch.zeros(3, dtype=torch.bfloat16)
    neg[1] = -0.0
    assert fx != fingerprint([("x", neg)], "data")                          # bytes, not values
    n += 1
    print(f"bpf_box self-test OK ({n} cases)")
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
