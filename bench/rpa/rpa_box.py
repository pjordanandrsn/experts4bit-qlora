#!/usr/bin/env python3
"""rpa_box.py -- lane RPA's BOX script (bench/rpa/RPA-PREREG.md, #2271). One process, one load.

Built from RPX's box (bench/rpx/rpx_box.py: P140's fixture by import, the load, the reset, the warm-up, the census, the
interleaved speed run, the step-0 gradient comparison, the kernel counters, the identity probe) by named substitution.
What RPA varies is what the checkpoint recompute skips under route-plan reuse (``E4B_ROUTE_PLAN_REUSE``), at
``moe_group=1``: the arms off, read_only, build_only and on. The two variant arms are made HERE, never in the package: for
them ``fast.dispatch_plan`` (the name ``fused_experts_train_forward`` calls, engines/fast.py 71 and 775) is bound to
``variant_dispatch_plan``, which calls ``route_plan.dispatch_plan`` unchanged and, only after a reuse, adds the work that
arm keeps and discards it; for off and on it is bound back to ``route_plan.dispatch_plan``, ``main``'s code. Then the
microbenchmark of the plan build (REPORTING) and the probe under e4b's deterministic mode. ``--smoke`` is the kit's CPU
rehearsal (fp32, nothing pinned, the fused path on a stand-in kernel the caller installs; never a reading).

Writes ``warmup.json``, ``census.json``, ``speed.json``, ``micro.json`` and ``probe.json`` into ``--outdir``;
``rpa_reduce.py`` reads them.

    python rpa_box.py --model DIR --data data.json --outdir DIR [--revision SHA] [--smoke]
    python rpa_box.py --self-test
"""
import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import statistics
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
ARMS = ("off", "read_only", "build_only", "on")             # RPA-PREREG.md: index 0..3
VARIANT = {"off": None, "read_only": "read_only", "build_only": "build_only", "on": None}
ROWS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))   # RPX's 4 x 4 Williams square, row s mod 4 at step s
PROBE_TAGS = tuple(f"P_{a}_{i}" for i in (1, 2) for a in ARMS)
PROBE_STEPS = 3
FLAG = "E4B_ROUTE_PLAN_REUSE"
COUNTERS = ("built", "recorded", "reused", "fresh", "shape_fallback", "checks", "mismatches")
MB_WARM, MB_REPS = 20, 200                                  # the microbenchmark (P7)

#: The variants' own counters (cumulative; each presentation records their change). ``device_builds``: read_only's
#: discarded device-side builds; ``reads``: build_only's discarded reads of fresh sizes; ``sizes_equal``: of those, the
#: ones whose host lists equal the reused plan's.
SHADOW = {"device_builds": 0, "reads": 0, "sizes_equal": 0}
_MODE = {"mode": None}

#: The source text the variants wrap and copy (engines/fast.py at the registration's base): the box refuses a tree
#: without it, and so do the runner's tripwire and the kit's tests.
SOURCE_LINES = {
    "_dispatch_plan": ("flat = top_k_index.reshape(-1)", "order = torch.argsort(flat, stable=True)",
                       "token_rows = order // k", "sizes, expert_ids = _group_by_expert(flat, E)",
                       "return order, token_rows, sizes, expert_ids"),
    "_group_by_expert": ("counts = torch.zeros(E, dtype=torch.int64, device=flat.device)",
                         "counts.scatter_add_(0, flat.reshape(-1).to(torch.int64), torch.ones(flat.numel(), "
                         "dtype=torch.int64, device=flat.device))",
                         "counts_h = counts.tolist()",
                         "return [counts_h[e] for e in expert_ids], expert_ids"),
    "fused_experts_train_forward": ("order, token_rows, sizes, expert_ids = dispatch_plan(top_k_index, E, lambda: "
                                    "_dispatch_plan(top_k_index, k, E))",),
    "route_plan.dispatch_plan": ('STATS["reused"] += 1', "return rec.plan"),
}


# ------------------------------------------------------------------------------------------------------ the variants --

def count_kernel(flat, E):
    """``_group_by_expert``'s device half (engines/fast.py 209-210), the read left out."""
    import torch
    counts = torch.zeros(E, dtype=torch.int64, device=flat.device)
    counts.scatter_add_(0, flat.reshape(-1).to(torch.int64), torch.ones(flat.numel(), dtype=torch.int64, device=flat.device))
    return counts


def shadow_device_build(top_k_index, E):
    """read_only's discarded work: ``_dispatch_plan``'s device half (engines/fast.py 731-733 and 209-210), no read."""
    import torch
    flat = top_k_index.reshape(-1)
    k = top_k_index.shape[1]
    order = torch.argsort(flat, stable=True)
    token_rows = order // k
    return order, token_rows, count_kernel(flat, E)


def variant_dispatch_plan(top_k_index, experts, build):
    """``route_plan.dispatch_plan``, unchanged, and what it returns; after a reuse only, the arm's discarded work."""
    from experts4bit_qlora.engines import fast, route_plan
    before = route_plan.STATS["reused"]
    plan = route_plan.dispatch_plan(top_k_index, experts, build)
    if route_plan.STATS["reused"] == before:
        return plan                         # built here (a forward, a fallback, outside a checkpoint): nothing to add
    if _MODE["mode"] == "read_only":
        shadow_device_build(top_k_index, experts)
        SHADOW["device_builds"] += 1
    elif _MODE["mode"] == "build_only":
        sizes, expert_ids = fast._group_by_expert(top_k_index.reshape(-1), experts)   # main's own count and read
        SHADOW["reads"] += 1
        SHADOW["sizes_equal"] += int(sizes == plan[2] and expert_ids == plan[3])
    return plan


def bind(arm):
    """Bind ``fast.dispatch_plan`` for ``arm``: the wrapper for the two variants, ``main``'s function otherwise. Returns
    whether the wrapper is bound."""
    from experts4bit_qlora.engines import fast, route_plan
    _MODE["mode"] = VARIANT[arm]
    fast.dispatch_plan = variant_dispatch_plan if VARIANT[arm] else route_plan.dispatch_plan
    return fast.dispatch_plan is variant_dispatch_plan


def check_source():
    """[] when the installed e4b holds the code the variants wrap and copy; else what differs."""
    import inspect

    from experts4bit_qlora.engines import fast, route_plan
    bad = []
    if fast.dispatch_plan is not route_plan.dispatch_plan:
        bad.append("fast.dispatch_plan is not route_plan.dispatch_plan")
    srcs = {"_dispatch_plan": inspect.getsource(fast._dispatch_plan),
            "_group_by_expert": inspect.getsource(fast._group_by_expert),
            "fused_experts_train_forward": inspect.getsource(fast.fused_experts_train_forward),
            "route_plan.dispatch_plan": inspect.getsource(route_plan.dispatch_plan)}
    for name, lines in SOURCE_LINES.items():
        flat = " ".join(srcs[name].split())
        for line in lines:
            if " ".join(line.split()) not in flat:
                bad.append(f"{name}: missing {line!r}")
    callers = len(re.findall(r"(?<![\w.])dispatch_plan\(", inspect.getsource(fast)))
    if callers != 1:
        bad.append(f"fast.py calls dispatch_plan( {callers} times, not once")
    return bad


# --------------------------------------------------------------------------------------------------- RPX's helpers --

def order(s):
    """The registered presentation order of step ``s``: [(arm, draw)] x 8. The step's Williams row in order, then reversed;
    the first half is the ``a`` draws when floor(s / 4) is even, the ``b`` draws when it is odd."""
    row = ROWS[s % 4]
    first, second = ("a", "b") if (s // 4) % 2 == 0 else ("b", "a")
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
    """grouped-nf4-gemm's route and tile counters, as plain dicts (empty where the kernel package is absent). RPX's."""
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


def rpr_counters():
    from experts4bit_qlora.engines import route_plan
    return {k: route_plan.STATS[k] for k in COUNTERS}


def shadow_counters():
    return dict(SHADOW)


def delta(after, before):
    return {k: after[k] - before[k] for k in after}


def set_arm(arm):
    """The flag (read when a checkpoint is entered, engines/route_plan.py) and the binding. Counters are not reset: each
    presentation records their change."""
    os.environ[FLAG] = "0" if arm == "off" else "1"
    return bind(arm)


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
    """RPX's reference: every adapter gradient on the host (``None`` for a parameter with no gradient)."""
    return {n: (None if p.grad is None else p.grad.detach().to("cpu", copy=True)) for n, p in named}


def compare_grads(named, ref):
    """RPX's comparison, unchanged: one tensor at a time on the device, fp64 sums; the global cosine, each tensor's relative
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
    """RPX's load (P140's ``_load``): bf16, r 16 / alpha 16, experts offloaded and pinned, NF4; Hugging Face's non-reentrant
    checkpoint first, then ``enable_fast_train(dgrad=True)``, which routes every layer through e4b's reentrant checkpoint.
    ``smoke``: the CPU rehearsal (fp32, nothing pinned; the fused path runs on the stand-in kernel the caller installed)."""
    import torch
    from transformers import AutoTokenizer

    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.engines.fast import enable_fast_train
    from experts4bit_qlora.loader import load_moe_4bit_streaming

    if not smoke:                       # the copy counter records CUDA events; the CPU rehearsal counts no stagings
        os.environ["E4B_OFFLOAD_STATS"] = "1"
    set_arm("off")
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(model_dir)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model, _ = load_moe_4bit_streaming(model_dir, device, torch.float32 if smoke else torch.bfloat16, r=R, alpha=ALPHA,
                                       offload=True, pin=not smoke, quant_type="nf4")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    if smoke:                           # B = 0 at init would leave every A gradient zero, and the rehearsal reads them
        with torch.no_grad():
            g = torch.Generator().manual_seed(SEED)
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.02)
    n_fast = enable_fast_train(model, dgrad=True)
    if n_fast <= 0:
        raise SystemExit(f"RPA REFUSED: enable_fast_train patched {n_fast} modules")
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


def present(model, batches, w, arm, handles, opt):
    """One presentation: the arm set (flag and binding), the staging and peak counters reset, then the wall over
    ``zero_grad`` and one ``layer_major_step`` at ``moe_group=1`` (CUDA-synchronised at both ends). A raise propagates to
    the caller, which records it."""
    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.engines.layer_major import layer_major_step

    wrapped = set_arm(arm)
    off.reset_offload_stats()
    _reset_peak()
    c0, s0, x0, k0 = rpr_counters(), shadow_counters(), xmb_counters(), kernel_counters()
    _sync()
    t0 = time.perf_counter()
    if opt is not None:
        opt.zero_grad(set_to_none=True)
    losses = layer_major_step(model, batches, w, handles=handles)
    _sync()
    wall = time.perf_counter() - t0
    return {"arm": arm, "wall_s": wall, "wrapped": wrapped, "losses": [float(x) for x in losses],
            "losses_hex": [float(x).hex() for x in losses], "stagings": len(off._stats().copies), "peak_alloc": _peak(),
            "rpr": delta(rpr_counters(), c0), "shadow": delta(shadow_counters(), s0), "xmb": delta(xmb_counters(), x0),
            "kernel": counter_delta(kernel_counters(), k0)}


def warmup(model, named, snapshot, handles, plan, pad_id, device):
    """The registered warm-up: P140's stock forward and backward on step 0's first micro-batch, then one layer-major step
    per arm on step 0's micro-batches, in the arms' order (off: layer-major's drift guard), a reset after each. A raise is
    recorded and ends the warm-up."""
    from experts4bit_qlora.engines import offload as off

    rec = {"calls": [], "error": None}
    reset(model, named, snapshot, handles)
    set_arm("off")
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
            call["stagings"] = len(off._stats().copies)
        rec["calls"].append(call)
        print("RPA_WARMUP " + json.dumps({k: call.get(k) for k in ("arm", "wall_s", "stagings", "rpr", "shadow", "error")})
              [:900], flush=True)
        if "error" in call:
            break
    set_arm("off")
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
        out["arms"][arm] = {"flagged_syncs": n_sync, "wrapped": rec.get("wrapped"), "rpr": rec.get("rpr"),
                            "shadow": rec.get("shadow"), "xmb": rec.get("xmb")}
        if out["error"] is not None:
            break
    set_arm("off")
    reset(model, named, snapshot, handles)
    print("RPA_CENSUS " + json.dumps(out)[:900], flush=True)
    return out


def speed_run(model, named, snapshot, handles, plan, pad_id, device, opt_cls):
    """The registered speed run: one trajectory; per step the micro-batches padded once, eight presentations in the step's
    order, then one optimizer step on the last presentation's gradients. At step 0 the gradient comparison against
    off_a's (its first presentation), after each wall. A raise is recorded in its presentation and ends the run."""
    reset(model, named, snapshot, handles)
    out = {"adapter_sha_at_start": P.adapter_hash([p for _, p in named]), "mem_at_start": _allocated(), "steps": [],
           "error": None}
    opt = opt_cls([p for _, p in named], lr=LR)
    ref = None
    try:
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
                    print("RPA_STOP " + json.dumps(out["error"])[:600], flush=True)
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
                    pr.pop("losses", None)                  # the hex stays
            print("RPA_STEP " + json.dumps({"step": s, "walls": {f"{p['arm']}_{p['draw']}": round(p["wall_s"], 4)
                                                                for p in step["presentations"]}}), flush=True)
    finally:
        set_arm("off")
    del ref
    out["adapter_sha_end"] = P.adapter_hash([p for _, p in named])
    return out


def token_counts(plan):
    """T per micro-batch, in plan order: its rows times the longer row (P140's ``pad`` pads to the micro-batch's longest)."""
    return [len(mb) * max(len(ids) for ids, _ in mb) for st in plan for mb in st]


def microbench(plan, cfg, device):
    """P7 (REPORTING): the plan build's pieces on their own, at step 0's four T and the run's largest, with the model's k
    and E; top-k drawn uniformly (distinct experts per token, a fixed seed). Per piece: the median device time (CUDA
    events; None on a CPU) and the median host time to launch it (for the read and the whole plan, the host wall). The
    device is idle before each repetition."""
    import torch

    from experts4bit_qlora.engines import fast
    E, k = int(cfg.num_experts), int(cfg.num_experts_per_tok)
    tokens = token_counts(plan)
    step0 = tokens[:ACCUM]
    Ts = list(dict.fromkeys(step0 + [max(tokens)]))
    out = {"E": E, "k": k, "warm": MB_WARM, "reps": MB_REPS, "routes": "uniform, distinct per token", "T_step0": step0,
           "T_max": max(tokens), "T_median": statistics.median(tokens), "cases": [], "error": None}
    gen = torch.Generator().manual_seed(SEED)
    cuda = device == "cuda"
    try:
        for T in Ts:
            top = torch.rand(T, E, generator=gen).topk(k, dim=1).indices.to(device)
            flat = top.reshape(-1)
            sorted_order = torch.argsort(flat, stable=True)
            counts = count_kernel(flat, E)
            pieces = (("argsort", lambda: torch.argsort(flat, stable=True)),
                      ("div", lambda: sorted_order // k),
                      ("count", lambda: count_kernel(flat, E)),
                      ("device_build", lambda: shadow_device_build(top, E)),
                      ("read", lambda: counts.tolist()),
                      ("dispatch_plan", lambda: fast._dispatch_plan(top, k, E)))
            case = {"T": T, "slots": T * k}
            for name, fn in pieces:
                dev, host = [], []
                for i in range(MB_WARM + MB_REPS):
                    _sync()
                    if cuda:
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record()
                    t0 = time.perf_counter()
                    fn()
                    t1 = time.perf_counter()
                    if cuda:
                        e1.record()
                    _sync()
                    if i >= MB_WARM:
                        host.append((t1 - t0) * 1e6)
                        if cuda:
                            dev.append(e0.elapsed_time(e1) * 1e3)
                case[name] = {"host_us": statistics.median(host), "device_us": statistics.median(dev) if dev else None}
            out["cases"].append(case)
    except Exception as e:
        out["error"] = _err(e)
    print("RPA_MICRO " + json.dumps(out)[:900], flush=True)
    return out


def probe(model, named, snapshot, handles, plan, pad_id, device, opt_cls):
    """RPR's identity probe over the four arms (RPA-PREREG.md, P1): e4b's deterministic mode, eight arms of 3 steps from the
    snapshot, each after a reset with ``reset_route_plan_reuse()`` and a new optimizer; per step the losses' hex, the
    gradient fingerprint (after the backward, before the optimizer step), the plan and shadow counters; the adapters'
    fingerprint at the end."""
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
        print("RPA_PROBE_ERROR " + json.dumps(out["error"])[:400], flush=True)
        return out
    for tag in PROBE_TAGS:
        arm = tag[2:-2]
        reset(model, named, snapshot, handles)
        route_plan.reset_route_plan_reuse()
        wrapped = set_arm(arm)
        rec = {"tag": tag, "arm": arm, "wrapped": wrapped, "adapter_sha_at_start": fingerprint(named, "data"), "steps": []}
        opt = opt_cls([p for _, p in named], lr=LR)
        try:
            for s, mbs in enumerate(plan[:PROBE_STEPS]):
                batches = [P.pad(mb, pad_id, device) for mb in mbs]
                off.reset_offload_stats()
                c0, s0 = rpr_counters(), shadow_counters()
                guarded = model not in lm._VERIFIED                  # layer-major's drift guard runs in this call
                opt.zero_grad(set_to_none=True)
                losses = lm.layer_major_step(model, batches, P.weights_of(batches), handles=handles)
                _sync()
                st = {"step": s, "losses_hex": [float(x).hex() for x in losses], "grad_sha": fingerprint(named, "grad"),
                      "rpr": delta(rpr_counters(), c0), "shadow": delta(shadow_counters(), s0),
                      "stagings": len(off._stats().copies), "guarded": guarded}
                opt.step()
                _sync()
                rec["steps"].append(st)
            rec["adapter_sha_end"] = fingerprint(named, "data")
        except Exception as e:
            rec["error"] = _err(e)
        del opt
        out["arms"][tag] = rec
        print("RPA_PROBE " + json.dumps({k: rec.get(k) for k in ("tag", "error", "adapter_sha_end")}), flush=True)
    set_arm("off")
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
            "alpha": ALPHA, "moe_group": 1, "arms": list(ARMS), "rows": [list(r) for r in ROWS],
            "probe_steps": PROBE_STEPS}


def _dump(outdir, name, obj):
    with open(os.path.join(outdir, name), "w") as f:
        json.dump(obj, f, indent=1)


def run(a):
    import torch

    from experts4bit_qlora.engines import ckpt_offload

    bad = check_source()
    if bad:
        raise SystemExit("RPA REFUSED: the installed e4b is not the code the variants wrap: " + "; ".join(bad))
    device = "cuda" if (_cuda() and not a.smoke) else "cpu"
    t0 = time.perf_counter()
    tok, pad_id, model, n_fast, handles = load(a.model, device, a.smoke)
    load_s = round(time.perf_counter() - t0, 1)
    print("RPA_LOAD " + json.dumps({"seconds": load_s, "n_fast": n_fast, "n_offloaded": len(handles)}), flush=True)
    rows = [P.encode(tok, ex) for ex in json.load(open(a.data))]
    n_steps = WARM + TIMED
    plan = P.micro_batches(rows[: n_steps * ACCUM * MB_ROWS + 4 * P.HELD_ROWS], n_steps)
    named = adapter_params(model)
    snapshot = [p.detach().to("cpu").clone() for _, p in named]
    common = {"model": a.model, "versions": _versions(a.revision), "recipe": recipe(), "n_fast": n_fast,
              "n_offloaded": len(handles), "ckpt": dict(ckpt_offload.CKPT_OFFLOAD_STATS), "load_s": load_s,
              "smoke": bool(a.smoke), "adapter_sha_snapshot": P.adapter_hash([p for _, p in named]),
              "adapter_fp_snapshot": fingerprint(named, "data"),
              "n_layers": int(model.config.num_hidden_layers)}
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
        print("RPA_STOP the warm-up raised " + json.dumps(wu["error"])[:400], flush=True)
    gc.collect()
    mb = microbench(plan, model.config, device)
    _dump(a.outdir, "micro.json", {**common, **mb})
    pr = probe(model, named, snapshot, handles, plan, pad_id, device, opt_cls)
    _dump(a.outdir, "probe.json", {**common, **pr})
    return 0


def self_test():
    n = 0
    assert ARMS == ("off", "read_only", "build_only", "on") and [VARIANT[a] for a in ARMS] == [None, "read_only",
                                                                                               "build_only", None]
    n += 1
    assert (SEQ, MB_ROWS, ACCUM, WARM, TIMED) == (2048, 2, 4, 2, 32) and (SEED, LR, R, ALPHA) == (3407, 2e-4, 16, 16)
    n += 1
    for row in ROWS:                                     # a Williams square: each row a permutation; each column too;
        assert sorted(row) == [0, 1, 2, 3]               # every ordered adjacent pair exactly once
    assert all(sorted(col) == [0, 1, 2, 3] for col in zip(*ROWS))
    pairs = [(r[i], r[i + 1]) for r in ROWS for i in range(3)]
    assert len(set(pairs)) == 12
    n += 1
    assert order(0)[0] == ("off", "a") and [d for _, d in order(0)] == ["a"] * 4 + ["b"] * 4
    assert [d for _, d in order(4)] == ["b"] * 4 + ["a"] * 4
    for s in range(34):
        o = order(s)
        assert sorted(o) == sorted((arm, d) for arm in ARMS for d in "ab"), s
        assert [x for x, _ in o[:4]] == [x for x, _ in reversed(o[4:])]
    n += 1
    seen = {}                                            # over the timed steps each arm-draw takes each position 4 times
    for s in range(WARM, WARM + TIMED):
        for pos, ad in enumerate(order(s)):
            seen[(ad, pos)] = seen.get((ad, pos), 0) + 1
    assert set(seen.values()) == {4} and len(seen) == 8 * 8, seen
    n += 1
    assert counter_delta({"A": {"x": 5, "y": 2}}, {"A": {"x": 3}}) == {"A": {"x": 2, "y": 2}}
    assert PROBE_TAGS == ("P_off_1", "P_read_only_1", "P_build_only_1", "P_on_1", "P_off_2", "P_read_only_2",
                          "P_build_only_2", "P_on_2") and [t[2:-2] for t in PROBE_TAGS] == list(ARMS) * 2
    assert token_counts([[[([1, 2, 3], [0]), ([1], [0])]], [[([1] * 5, [0]), ([1] * 7, [0])]]]) == [6, 14]
    n += 1
    try:
        import torch
    except ImportError:
        print(f"rpa_box self-test OK ({n} cases; torch absent, the tensor cases skipped)")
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
    top = torch.tensor([[3, 1], [1, 0], [2, 3]])                             # the shadow build is the plan's device half
    o, tr, c = shadow_device_build(top, 4)
    assert o.tolist() == torch.argsort(top.reshape(-1), stable=True).tolist() and tr.tolist() == (o // 2).tolist()
    assert c.tolist() == [1, 2, 1, 2]
    n += 1
    print(f"rpa_box self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--model")
    p.add_argument("--data", help="alpaca rows as a JSON list (the staged slice)")
    p.add_argument("--outdir")
    p.add_argument("--revision", default=None, help="the model revision, recorded")
    p.add_argument("--smoke", action="store_true", help="the kit's CPU rehearsal on a stand-in kernel: never a reading")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
