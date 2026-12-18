#!/usr/bin/env python3
"""bph_box.py -- lane BPH's BOX script (bench/bph/BPH-PREREG.md, #2291). One process, one load.

BPF's box (bench/bpf/bpf_box.py) with four arms in two blocks: ``E4B_BACKWARD_PREFETCH`` off and on at ``moe_group=1``
(``off1``, ``on1``) and at ``moe_group=4`` (``off4``, ``on4``), ``E4B_ROUTE_PLAN_REUSE=1`` in every arm. In order: the load
and the adapter snapshot; the warm-up (P140's stock forward and backward, then one ``layer_major_step`` per arm: off1 runs
layer-major's drift guard, on1 is the process's first backward with the flag on and only learns, off4 runs XMB's split
guard); the census under sync debug mode; the speed run, ONE training trajectory of 34 steps in which every step presents
its micro-batches eight times (a moe_group 1 block and a moe_group 4 block, each BPF's four presentations in BPF's order,
the blocks swapping every four steps) before one optimizer step; the busy shares (per arm, one untimed presentation, then
one under torch.profiler with CUDA activity: the union of the device's activity over the wall); then BPF's identity probe
under e4b's deterministic mode, unchanged. Every call records its copies by policy and the change of ``BPF_STATS``.
``--smoke`` is the kit's CPU rehearsal (no fused path, no profiler activity, never a reading).

Writes ``warmup.json``, ``census.json``, ``speed.json``, ``busy.json`` and ``probe.json`` into ``--outdir``;
``bph_reduce.py`` reads them.

    python bph_box.py --model DIR --data data.json --outdir DIR [--revision SHA] [--smoke]
    python bph_box.py --self-test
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
ARMS = ("off1", "on1", "off4", "on4")                       # BPH-PREREG.md, "The question"; also the warm-up's order
BLOCKS = ((1, ("off1", "on1")), (4, ("off4", "on4")))       # (moe_group, the block's arms as (off, on))
ROWS = ((0, 1), (1, 0))                                     # BPF's 2 x 2 square inside a block, row s mod 2 at step s
PROBE_TAGS = ("P4_off_1", "P4_on_1", "P4_off_2", "P4_on_2", "P1_off_1", "P1_on_1", "P1_off_2", "P1_on_2")
PROBE_STEPS = 3
FLAG = "E4B_BACKWARD_PREFETCH"
RPR_FLAG = "E4B_ROUTE_PLAN_REUSE"                           # on in every arm (BPH-PREREG.md, "The question")
COUNTERS = ("built", "recorded", "reused", "fresh", "shape_fallback", "checks", "mismatches")
BPF_COUNTERS = ("linked", "issued", "consumed", "ready", "in_flight", "unused", "backward_sync")


def prefetch_of(arm):
    return arm.startswith("on")


def group_of(arm):
    return int(arm[-1])


def block_order(s, arms):
    """BPF's order inside one block: the block's row in order, then reversed; the first half is the ``a`` draws when
    floor(s / 2) is even, the ``b`` draws when it is odd."""
    row = ROWS[s % 2]
    first, second = ("a", "b") if (s // 2) % 2 == 0 else ("b", "a")
    return [(arms[i], first) for i in row] + [(arms[i], second) for i in reversed(row)]


def order(s):
    """The registered presentation order of step ``s``: [(arm, draw)] x 8. The moe_group 1 block first when floor(s / 4)
    is even, the moe_group 4 block first when it is odd."""
    blocks = [arms for _, arms in BLOCKS]
    if (s // 4) % 2:
        blocks = blocks[::-1]
    return [x for arms in blocks for x in block_order(s, arms)]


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
            raise SystemExit(f"BPH REFUSED: enable_fast_train patched {n_fast} modules")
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


def peak_rss_bytes():
    """The process's peak resident set (Amendment 6, A6.2; REPORTING): ``VmHWM`` from ``/proc/self/status``, else
    ``resource.getrusage``'s ``ru_maxrss`` (kB on Linux, bytes on macOS), else None."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(r) if sys.platform == "darwin" else int(r) * 1024
    except Exception:
        return None


def _err(e):
    return {"type": type(e).__name__, "message": str(e)[:600]}


def _peak_reserved():
    import torch
    return torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0


def present(model, batches, w, arm, handles, opt):
    """One presentation: the flag set, the copy records and the peak counters reset, then the wall over ``zero_grad``
    and one ``layer_major_step`` at the arm's ``moe_group`` (CUDA-synchronised at both ends); the copy records are read
    after the wall. A raise propagates to the caller, which records it."""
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
    losses = layer_major_step(model, batches, w, handles=handles, moe_group=group_of(arm))
    _sync()
    wall = time.perf_counter() - t0
    rec = {"arm": arm, "moe_group": group_of(arm), "wall_s": wall, "losses": [float(x) for x in losses],
           "losses_hex": [float(x).hex() for x in losses], "peak_alloc": _peak(), "peak_reserved": _peak_reserved(),
           "rpr": delta(rpr_counters(), c0), "bpf": delta(bpf_counters(), b0),
           "kernel": counter_delta(kernel_counters(), k0)}
    rec.update(staging_record())
    return rec


def warmup(model, named, snapshot, handles, plan, pad_id, device):
    """The registered warm-up: P140's stock forward and backward on step 0's first micro-batch (flag off), then one
    layer-major step per arm on step 0's micro-batches, in the arms' order (off1: layer-major's drift guard; on1: the
    process's first backward with the flag on, which only learns; off4: XMB's split guard; on4), a reset before each. A
    raise is recorded and ends the warm-up."""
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
        print("BPH_WARMUP " + json.dumps({k: call.get(k) for k in ("arm", "wall_s", "by_policy", "rpr", "bpf", "error")})
              [:900], flush=True)
        if "error" in call:
            break
    reset(model, named, snapshot, handles)
    return rec


def census(model, named, snapshot, handles, plan, pad_id, device):
    """RPR's census: one presentation per arm (the four, in the warm-up's order) on step 0's micro-batches, each after a
    reset, under sync debug mode "warn" (CUDA only), set back to "default" after each. A raise is recorded and ends it."""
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
    print("BPH_CENSUS " + json.dumps(out)[:1400], flush=True)
    return out


def speed_run(model, named, snapshot, handles, plan, pad_id, device, opt_cls):
    """The registered speed run: one trajectory; per step the micro-batches padded once, eight presentations in the
    step's order, then one optimizer step on the last presentation's gradients. At step 0, each block's gradients are
    compared, after each wall, against that block's off_a (its first presentation, a host copy). A raise is recorded in
    its presentation and ends the run."""
    reset(model, named, snapshot, handles)
    out = {"adapter_sha_at_start": P.adapter_hash([p for _, p in named]), "mem_at_start": _allocated(), "steps": [],
           "error": None}
    opt = opt_cls([p for _, p in named], lr=LR)
    refs = {}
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
                print("BPH_STOP " + json.dumps(out["error"])[:600], flush=True)
                return out
            if s == 0:
                g = group_of(arm)
                if g not in refs:
                    refs[g] = capture_grads(named)      # the block's first presentation: off<g>_a
                pr["grads_vs_ref"] = compare_grads(named, refs[g])
                _sync()
            step["presentations"].append(pr)
        opt.step()
        _sync()
        step["loss"] = sum(x * wk for x, wk in zip(step["presentations"][-1]["losses"], w))
        if s > 0:
            for pr in step["presentations"]:
                pr.pop("losses", None)                  # the hex stays (REPORTING: same-g equality at every step)
        print("BPH_STEP " + json.dumps({"step": s, "walls": {f"{p['arm']}_{p['draw']}": round(p["wall_s"], 4)
                                                            for p in step["presentations"]}}), flush=True)
    del refs
    out["adapter_sha_end"] = P.adapter_hash([p for _, p in named])
    out["peak_rss_bytes"] = peak_rss_bytes()
    print("BPH_RSS " + json.dumps({"after": "speed run", "peak_rss_bytes": out["peak_rss_bytes"]}), flush=True)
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


def union_ns(intervals):
    """The total length of the union of ``[(start, end)]`` intervals (any unit)."""
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        elif e > cur_e:
            cur_e = e
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def device_intervals(prof):
    """``([(start_ns, end_ns, is_kernel)], source)``: every device-side record the profiler kept (kernels, memory copies
    and sets, every stream). A record named ``Memcpy*`` or ``Memset*`` is not a kernel. Read from the Kineto results when
    they are there, else from ``prof.events()``."""
    from torch.autograd import DeviceType
    out = []
    try:
        for e in prof.profiler.kineto_results.events():
            if e.device_type() != DeviceType.CUDA or (hasattr(e, "is_user_annotation") and e.is_user_annotation()):
                continue
            s = e.start_ns() if hasattr(e, "start_ns") else e.start_us() * 1000
            d = e.duration_ns() if hasattr(e, "duration_ns") else e.duration_us() * 1000
            out.append((int(s), int(s + d), not e.name().startswith(("Memcpy", "Memset"))))
        if out:
            return out, "kineto_results"
    except Exception:
        out = []
    for e in prof.events():
        if getattr(e, "device_type", None) == DeviceType.CUDA and not getattr(e, "is_user_annotation", False):
            out.append((int(e.time_range.start * 1000), int(e.time_range.end * 1000),
                        not e.name.startswith(("Memcpy", "Memset"))))
    return out, "events"


def profiled(model, batches, w, arm, handles):
    """One presentation under ``torch.profiler`` with CUDA activity only: its wall, and the union of the device's activity
    over it (busy: every record; compute: the kernels alone). REPORTING only (BPH-PREREG.md, "The busy share")."""
    import torch
    if not torch.cuda.is_available():
        pr = present(model, batches, w, arm, handles, None)
        return {"wall_s": pr["wall_s"], "skipped": "no CUDA (the CPU rehearsal)", "busy_share": None,
                "compute_share": None, "by_policy": pr.get("by_policy"), "bpf": pr.get("bpf")}
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        pr = present(model, batches, w, arm, handles, None)
    ivs, source = device_intervals(prof)
    busy_ns = union_ns([(s, e) for s, e, _ in ivs])
    comp_ns = union_ns([(s, e) for s, e, k in ivs if k])
    wall_ns = pr["wall_s"] * 1e9
    return {"wall_s": pr["wall_s"], "source": source, "n_device_records": len(ivs),
            "n_kernels": sum(1 for _, _, k in ivs if k), "busy_s": busy_ns / 1e9, "compute_s": comp_ns / 1e9,
            "span_s": (max(e for _, e, _ in ivs) - min(s for s, _, _ in ivs)) / 1e9 if ivs else None,
            "busy_share": busy_ns / wall_ns if ivs else None, "compute_share": comp_ns / wall_ns if ivs else None,
            "by_policy": pr.get("by_policy"), "bpf": pr.get("bpf")}


def warm_profiler():
    """Amendment 2, A2.1: one throwaway profiler region with CUDA activity only, around a small device operation, so the
    profiler's first-use setup does not land in off1's profiled presentation. Nothing from it is kept; a raise is
    returned (and the arms still run). On a CPU there is nothing to warm."""
    import torch
    if not torch.cuda.is_available():
        return {"skipped": "no CUDA (the CPU rehearsal)", "error": None}
    from torch.profiler import ProfilerActivity, profile
    try:
        with profile(activities=[ProfilerActivity.CUDA]):
            x = torch.ones(1024, device="cuda")
            (x * 2).sum().item()
            torch.cuda.synchronize()
        return {"error": None}
    except Exception as e:
        return {"error": _err(e)}


def busy(model, named, snapshot, handles, plan, pad_id, device):
    """The busy shares, after the speed run: per arm in the warm-up's order, a reset, one untimed presentation at the
    snapshot (the layers then stand as in a steady step), the gradients set to None (as a timed presentation's
    ``zero_grad`` does), then one profiled presentation. A raise is recorded for that arm and the next arm runs: nothing
    here gates the reading."""
    out = {"arms": {}, "error": None, "warm_profiler": warm_profiler()}
    batches = [P.pad(mb, pad_id, device) for mb in plan[0]]
    w = P.weights_of(batches)
    for arm in ARMS:
        try:
            reset(model, named, snapshot, handles)
            present(model, batches, w, arm, handles, None)
            for _, prm in named:                        # as the timed presentations' zero_grad(set_to_none=True)
                prm.grad = None
            rec = profiled(model, batches, w, arm, handles)
        except Exception as e:
            rec = {"error": _err(e)}
        out["arms"][arm] = rec
        print("BPH_BUSY " + json.dumps({"arm": arm, **{k: rec.get(k) for k in ("wall_s", "busy_share", "compute_share",
                                                                            "n_device_records", "source", "error")}}),
              flush=True)
    try:
        reset(model, named, snapshot, handles)
    except Exception as e:                              # recorded; the probe resets again before each arm
        out["error"] = _err(e)
    return out


def probe(model, named, snapshot, handles, plan, held, pad_id, device, opt_cls):
    """BPF's identity probe, unchanged (BPH-PREREG.md; BPF-PREREG.md, P1 and P1x), RPR on throughout: e4b's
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
        print("BPH_PROBE_ERROR " + json.dumps(out["error"])[:400], flush=True)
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
        print("BPH_PROBE " + json.dumps({k: rec.get(k) for k in ("tag", "error", "adapter_sha_end", "heldout_hex")}),
              flush=True)
    os.environ.pop("E4B_TRAIN_DETERMINISTIC", None)
    out["peak_rss_bytes"] = peak_rss_bytes()
    print("BPH_RSS " + json.dumps({"after": "probe", "peak_rss_bytes": out["peak_rss_bytes"]}), flush=True)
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
            "alpha": ALPHA, "arms": list(ARMS), "blocks": [[g, list(a)] for g, a in BLOCKS],
            "rows": [list(r) for r in ROWS], "probe_steps": PROBE_STEPS}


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
    print("BPH_LOAD " + json.dumps({"seconds": load_s, "n_fast": n_fast, "n_offloaded": len(handles)}), flush=True)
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
            if sp["error"] is None:
                try:                                    # REPORTING only: a raise here never costs the probe
                    bz = busy(model, named, snapshot, handles, plan, pad_id, device)
                except Exception as e:
                    bz = {"arms": {}, "error": _err(e)}
                    print("BPH_BUSY_ERROR " + json.dumps(bz["error"])[:400], flush=True)
                _dump(a.outdir, "busy.json", {**common, **bz})
    else:
        print("BPH_STOP the warm-up raised " + json.dumps(wu["error"])[:400], flush=True)
    gc.collect()
    pr = probe(model, named, snapshot, handles, plan, held, pad_id, device, opt_cls)
    _dump(a.outdir, "probe.json", {**common, **pr})
    return 0


def self_test():
    n = 0
    assert ARMS == ("off1", "on1", "off4", "on4") and [prefetch_of(x) for x in ARMS] == [False, True, False, True]
    assert [group_of(x) for x in ARMS] == [1, 1, 4, 4] and [a for _, arms in BLOCKS for a in arms] == list(ARMS)
    assert FLAG == "E4B_BACKWARD_PREFETCH" and RPR_FLAG == "E4B_ROUTE_PLAN_REUSE"
    n += 1
    assert (SEQ, MB_ROWS, ACCUM, WARM, TIMED) == (2048, 2, 4, 2, 32) and (SEED, LR, R, ALPHA) == (3407, 2e-4, 16, 16)
    n += 1
    assert order(0) == [("off1", "a"), ("on1", "a"), ("on1", "b"), ("off1", "b"),
                        ("off4", "a"), ("on4", "a"), ("on4", "b"), ("off4", "b")]
    assert order(1)[:4] == [("on1", "a"), ("off1", "a"), ("off1", "b"), ("on1", "b")]
    assert [a for a, _ in order(4)[:4]] == ["off4", "on4", "on4", "off4"]       # floor(4 / 4) odd: moe_group 4 first
    assert [d for _, d in order(2)] == ["b", "b", "a", "a"] * 2
    for s in range(34):
        o = order(s)
        assert sorted(o) == sorted((arm, d) for arm in ARMS for d in "ab"), s
        for blk in (o[:4], o[4:]):
            assert len({group_of(a) for a, _ in blk}) == 1, s                  # a block is one moe_group
            assert [x for x, _ in blk[:2]] == [x for x, _ in reversed(blk[2:])]
    n += 1
    # within a block, over the 32 timed steps, each arm-draw takes each of the block's four positions 8 times;
    # each block goes first 16 times
    seen, first = {}, {1: 0, 4: 0}
    for s in range(WARM, WARM + TIMED):
        o = order(s)
        first[group_of(o[0][0])] += 1
        for pos, ad in enumerate(o):
            seen[(ad, pos % 4)] = seen.get((ad, pos % 4), 0) + 1
    assert set(seen.values()) == {8} and len(seen) == 32 and first == {1: 16, 4: 16}, (seen, first)
    n += 1
    assert counter_delta({"A": {"x": 5, "y": 2}}, {"A": {"x": 3}}) == {"A": {"x": 2, "y": 2}}
    assert PROBE_TAGS[:4] == ("P4_off_1", "P4_on_1", "P4_off_2", "P4_on_2") and [int(t[1]) for t in PROBE_TAGS] == [4] * 4 + [1] * 4
    assert BPF_COUNTERS == ("linked", "issued", "consumed", "ready", "in_flight", "unused", "backward_sync")
    n += 1
    assert union_ns([]) == 0 and union_ns([(0, 10)]) == 10 and union_ns([(0, 10), (5, 12), (20, 25)]) == 17
    assert union_ns([(20, 25), (0, 10), (2, 3), (10, 11)]) == 16                # touching, nested, out of order
    n += 1
    try:
        import torch
    except ImportError:
        print(f"bph_box self-test OK ({n} cases; torch absent, the tensor cases skipped)")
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
    print(f"bph_box self-test OK ({n} cases)")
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
