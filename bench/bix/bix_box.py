#!/usr/bin/env python3
"""bix_box.py -- lane BIX's BOX script (bench/bix/BIX-PREREG.md, #2303). One process, one load.

BPH's box (bench/bph/bph_box.py on registration/bph) with eight arms in two blocks: at ``moe_group`` 1 and 4, ``off``
(both flags off), ``bpf`` (``E4B_BACKWARD_PREFETCH=1``), ``bpfx`` (that and ``E4B_BACKWARD_INDEX_CACHE=1``) and ``idx``
(the cache alone), ``E4B_ROUTE_PLAN_REUSE=1`` in every arm. In order: the load and the adapter snapshot; the warm-up
(P140's stock forward and backward, then one ``layer_major_step`` per arm: off1 runs layer-major's drift guard, bpf1 is
the process's first backward with the prefetch on and only learns, off4 runs XMB's split guard); the census under sync
debug mode; the speed run, ONE training trajectory of 34 steps in which every step presents its micro-batches sixteen
times (a moe_group 1 block and a moe_group 4 block, each a 4 x 4 Williams square row run in order then reversed, the
blocks swapping every eight steps) before one optimizer step; the busy times (per arm, one untimed presentation, then
three under torch.profiler with CUDA activity: the union of the device's activity, the prefetch copy time, and the
upload trace from the profiler's chrome trace, parsed here and deleted); then BPH's identity probe over twelve arms under
e4b's deterministic mode. Every presentation records its copies by policy, the change of ``BPF_STATS`` and of
``index_cache.STATS``, and grouped-nf4-gemm's index uploads in its forward and in its backward (the backward is the
window of e4b's ``train_determinism.deterministic_backward``, which ``layer_major_step`` runs its one backward in).
``--smoke`` is the kit's CPU rehearsal (no fused path, no profiler activity, never a reading).

Writes ``warmup.json``, ``census.json``, ``speed.json``, ``busy.json`` and ``probe.json`` into ``--outdir``;
``bix_reduce.py`` reads them.

    python bix_box.py --model DIR --data data.json --outdir DIR [--revision SHA] [--smoke]
    python bix_box.py --self-test
"""
import argparse
import contextlib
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
KINDS = ("off", "bpf", "bpfx", "idx")                       # BIX-PREREG.md, "The question"; the square's arm order
ARMS = tuple(f"{k}{g}" for g in (1, 4) for k in KINDS)      # also the warm-up's, the census's and the busy times' order
BLOCKS = tuple((g, tuple(f"{k}{g}" for k in KINDS)) for g in (1, 4))
ROWS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))  # the 4 x 4 Williams square; row s mod 4 at step s
PROBE_KINDS = ("off_1", "bpf_1", "bpfx_1", "idx_1", "off_2", "bpfx_2")
PROBE_TAGS = tuple(f"P{g}_{k}" for g in (4, 1) for k in PROBE_KINDS)
PROBE_STEPS = 3
PROFILED = 3                                                # profiled presentations per arm (BPH took one)
SMALL_UPLOAD = 1 << 20                                      # the trace's uploads: host-to-device copies under 1 MiB
SIZE_BUCKETS = (512, 4 << 10, 16 << 10, 64 << 10, 1 << 20)  # the trace's sizes (Amendment 2, A2.5), upper bounds in bytes
STAGING_BYTES = 339_738_624                                 # one layer's experts: the prefetch copy
FLAG = "E4B_BACKWARD_PREFETCH"
CACHE_FLAG = "E4B_BACKWARD_INDEX_CACHE"
RPR_FLAG = "E4B_ROUTE_PLAN_REUSE"                           # on in every arm (BIX-PREREG.md, "The question")
COUNTERS = ("built", "recorded", "reused", "fresh", "shape_fallback", "checks", "mismatches")
BPF_COUNTERS = ("linked", "issued", "consumed", "ready", "in_flight", "unused", "backward_sync")
UPLOAD_KEYS = ("staged", "overflow", "hits", "misses")


def kind_of(arm):
    return arm[:-1]


def group_of(arm):
    return int(arm[-1])


def prefetch_of(arm):
    return kind_of(arm) in ("bpf", "bpfx")


def cache_of(arm):
    return kind_of(arm) in ("bpfx", "idx")


def block_order(s, arms):
    """The order inside one block: the square's row ``s mod 4`` over the block's arms, then that row reversed; the first
    half is the ``a`` draws when floor(s / 4) is even, the ``b`` draws when it is odd."""
    row = ROWS[s % 4]
    first, second = ("a", "b") if (s // 4) % 2 == 0 else ("b", "a")
    return [(arms[i], first) for i in row] + [(arms[i], second) for i in reversed(row)]


def order(s):
    """The registered presentation order of step ``s``: [(arm, draw)] x 16. The moe_group 1 block first when floor(s / 8)
    is even, the moe_group 4 block first when it is odd."""
    blocks = [arms for _, arms in BLOCKS]
    if (s // 8) % 2:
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


def cache_counters():
    from experts4bit_qlora.engines import index_cache
    return {k: index_cache.STATS[k] for k in ("steps", "capacity", "trimmed")}


def upload_counters():
    """grouped-nf4-gemm's index uploads so far: the pinned rings' ``staged`` and ``overflow`` summed over devices, and the
    upload memo's hits and misses. All zero where the kernel package is absent (the CPU rehearsal has no fused path)."""
    out = dict.fromkeys(UPLOAD_KEYS, 0)
    ng = sys.modules.get("nf4_grouped")
    if ng is None:
        return out
    for ring in list(getattr(ng, "_RINGS", {}).values()):
        out["staged"] += int(getattr(ring, "staged", 0))
        out["overflow"] += int(getattr(ring, "overflow", 0))
    hr = getattr(ng, "HOST_REUSE_STATS", {})
    out["hits"], out["misses"] = int(hr.get("upload_hits", 0)), int(hr.get("upload_misses", 0))
    return out


BACKWARD = []                                               # per backward: (counters at entry, counters at exit)


def install_backward_reader():
    """Wrap ``train_determinism.deterministic_backward`` (``layer_major_step`` imports it from the module at each call, so
    the wrapper is what it enters): the upload counters at the backward's entry and exit, appended to ``BACKWARD``. The
    wrapped context is entered as before; nothing else changes."""
    from experts4bit_qlora.engines import train_determinism as td
    if getattr(td.deterministic_backward, "_bix_reader", False):
        return
    real = td.deterministic_backward

    @contextlib.contextmanager
    def reader(*a, **k):
        entry = upload_counters()
        try:
            with real(*a, **k):
                yield
        finally:                                        # Amendment 2, A2.5: a raise still closes its window
            BACKWARD.append((entry, upload_counters()))

    reader._bix_reader = True
    td.deterministic_backward = reader


SITES = []                                                  # per pinned upload: (inside a backward, site, ints)
GNF4_FILES = ("nf4_grouped.py", "nf4_qlora.py", "nf4_route.py")
PASS_THROUGH = ("stage", "to_device_i32", "_to_device_i32")


def upload_site(frame):
    """The grouped-nf4-gemm function that made a pinned upload: the first frame above ``frame`` in one of its kernel files
    that is not the upload machinery itself; ``build_group_tiles`` carries its tile height (``build_group_tiles@32``)."""
    f = frame
    while f is not None:
        code = f.f_code
        if os.path.basename(code.co_filename) in GNF4_FILES and code.co_name not in PASS_THROUGH:
            name = f"{os.path.basename(code.co_filename)[:-3]}.{code.co_name}"
            if code.co_name == "build_group_tiles":
                name += f"@{f.f_locals.get('block_m')}"
            return name
        f = f.f_back
    return "unknown"


@contextlib.contextmanager
def site_reader():
    """Amendment 2, A2.5 and Amendment 3, A3.1 (REPORTING): for the block only, wrap grouped-nf4-gemm's
    ``_PinnedRing.stage`` to record each pinned upload's site, size and whether it ran inside a backward; the wrapped call
    runs as before, and the ring's own ``stage`` is put back on the way out. Used around the census and the probe only:
    no timed or profiled presentation passes through it. Yields whether it is reading (False where the kernel package or
    its ring is absent: the CPU rehearsal)."""
    ng = sys.modules.get("nf4_grouped")
    ring = getattr(ng, "_PinnedRing", None) if ng is not None else None
    if ring is None:
        yield False
        return
    real = ring.stage

    def stage(self, flat, n):
        from experts4bit_qlora.engines.offload import _in_backward
        SITES.append((_in_backward(), upload_site(sys._getframe(1)), int(n)))
        return real(self, flat, n)

    ring.stage = stage
    try:
        yield True
    finally:
        ring.stage = real


def site_record(entries):
    """{"forward"|"backward": {site: [count, ints]}} over one call's pinned uploads."""
    out = {"forward": {}, "backward": {}}
    for bwd, site, n in entries:
        c = out["backward" if bwd else "forward"].setdefault(site, [0, 0])
        c[0] += 1
        c[1] += n
    return out


def upload_record(start, end, windows):
    """One call's uploads: the backward's (summed over the backward windows inside the call) and the forward's (the rest)."""
    total = delta(end, start)
    bwd = dict.fromkeys(UPLOAD_KEYS, 0)
    for a, b in windows:
        for k in UPLOAD_KEYS:
            bwd[k] += b[k] - a[k]
    return {"backward": bwd, "forward": {k: total[k] - bwd[k] for k in UPLOAD_KEYS}, "n_backward": len(windows)}


def set_flags(arm):
    """Both flags are read when a stage (the prefetch) or a step (the cache) starts, so setting them between steps switches
    them. Their counters are not reset: each call records their change."""
    os.environ[FLAG] = "1" if prefetch_of(arm) else "0"
    os.environ[CACHE_FLAG] = "1" if cache_of(arm) else "0"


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
    set_flags("off1")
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
            raise SystemExit(f"BIX REFUSED: enable_fast_train patched {n_fast} modules")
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
    """The process's peak resident set (BPH's Amendment 6, A6.2; REPORTING): ``VmHWM`` from ``/proc/self/status``, else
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


def rss_parts():
    """Amendment 1, A1.2 (REPORTING): ``RssAnon`` and ``RssFile`` from ``/proc/self/status`` in bytes, None where absent."""
    out = {"rss_anon_bytes": None, "rss_file_bytes": None}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("RssAnon:"):
                    out["rss_anon_bytes"] = int(line.split()[1]) * 1024
                elif line.startswith("RssFile:"):
                    out["rss_file_bytes"] = int(line.split()[1]) * 1024
    except OSError:
        pass
    return out


def _err(e):
    return {"type": type(e).__name__, "message": str(e)[:600]}


def _peak_reserved():
    import torch
    return torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0


def present(model, batches, w, arm, handles, opt):
    """One presentation: the flags set, the copy records and the peak counters reset, then the wall over ``zero_grad``
    and one ``layer_major_step`` at the arm's ``moe_group`` (CUDA-synchronised at both ends); the copy records are read
    after the wall. A raise propagates to the caller, which records it."""
    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.engines.layer_major import layer_major_step

    set_flags(arm)
    off.reset_offload_stats()
    _reset_peak()
    c0, b0, k0, x0 = rpr_counters(), bpf_counters(), kernel_counters(), cache_counters()
    u0, nb, ns = upload_counters(), len(BACKWARD), len(SITES)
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
           "kernel": counter_delta(kernel_counters(), k0), "cache": cache_delta(cache_counters(), x0),
           "uploads": upload_record(u0, upload_counters(), BACKWARD[nb:]), "sites": site_record(SITES[ns:])}
    rec.update(staging_record())
    return rec


def cache_delta(after, before):
    """``steps`` and ``trimmed`` as changes; ``capacity`` as the value after (the last step's memo size)."""
    return {"steps": after["steps"] - before["steps"], "trimmed": after["trimmed"] - before["trimmed"],
            "capacity": after["capacity"]}


def warmup(model, named, snapshot, handles, plan, pad_id, device):
    """The registered warm-up: P140's stock forward and backward on step 0's first micro-batch (both flags off), then one
    layer-major step per arm on step 0's micro-batches, in the arms' order (off1: layer-major's drift guard; bpf1: the
    process's first backward with the prefetch on, which only learns; off4: XMB's split guard), a reset before each. A
    raise is recorded and ends the warm-up."""
    from experts4bit_qlora.engines import offload as off

    rec = {"calls": [], "error": None}
    reset(model, named, snapshot, handles)
    set_flags("off1")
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
        print("BIX_WARMUP " + json.dumps({k: call.get(k) for k in ("arm", "wall_s", "by_policy", "bpf", "cache",
                                                                   "uploads", "error")})[:1200], flush=True)
        if "error" in call:
            break
    reset(model, named, snapshot, handles)
    return rec


def census(model, named, snapshot, handles, plan, pad_id, device):
    """BPH's census: one presentation per arm (the eight, in the warm-up's order) on step 0's micro-batches, each after a
    reset, under sync debug mode "warn" (CUDA only), set back to "default" after each. A raise is recorded and ends it."""
    out = {"arms": {}, "error": None}
    batches = [P.pad(mb, pad_id, device) for mb in plan[0]]
    with site_reader() as reading:
        out["site_reader"] = reading
        _census_arms(model, named, snapshot, handles, batches, out)
    reset(model, named, snapshot, handles)
    print("BIX_CENSUS " + json.dumps(out)[:1600], flush=True)
    return out


def _census_arms(model, named, snapshot, handles, batches, out):
    import warnings

    import torch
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
        out["arms"][arm] = {"flagged_syncs": n_sync, **{k: rec.get(k) for k in ("rpr", "bpf", "by_policy", "stagings",
                                                                                "cache", "uploads", "sites")}}
        if out["error"] is not None:
            break


def speed_run(model, named, snapshot, handles, plan, pad_id, device, opt_cls):
    """The registered speed run: one trajectory; per step the micro-batches padded once, sixteen presentations in the
    step's order, then one optimizer step on the last presentation's gradients. At step 0, every presentation's gradients
    are compared, after its wall, against its block's off_a (the block's first presentation, a host copy). A raise is
    recorded in its presentation and ends the run."""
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
                print("BIX_STOP " + json.dumps(out["error"])[:600], flush=True)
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
                pr.pop("losses", None)                  # the hex stays (P1s: same-block equality at every step)
        print("BIX_STEP " + json.dumps({"step": s, "walls": {f"{p['arm']}_{p['draw']}": round(p["wall_s"], 4)
                                                            for p in step["presentations"]},
                                        "bwd_uploads": {f"{p['arm']}_{p['draw']}": p["uploads"]["backward"]["staged"]
                                                        + p["uploads"]["backward"]["overflow"]
                                                        for p in step["presentations"]}}), flush=True)
    del refs
    out["adapter_sha_end"] = P.adapter_hash([p for _, p in named])
    out["peak_rss_bytes"] = peak_rss_bytes()
    out.update(rss_parts())
    print("BIX_RSS " + json.dumps({"after": "speed run", "peak_rss_bytes": out["peak_rss_bytes"],
                                   "rss_anon_bytes": out["rss_anon_bytes"], "rss_file_bytes": out["rss_file_bytes"]}),
          flush=True)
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


def trace_summary(events):
    """The upload trace of one profiled presentation (REPORTING; BIX-PREREG.md, "The busy time"), from its chrome trace's
    ``traceEvents``: every host-to-device ``Memcpy`` record under ``SMALL_UPLOAD`` bytes, with its wait (its device start
    minus the end of the runtime call of the same correlation id), and whether a ``STAGING_BYTES`` copy was running on
    another stream when that call ended and ended before the upload started (``behind``). Times in ms."""
    calls, small, big = {}, [], []
    for e in events:
        if e.get("ph") != "X":
            continue
        args = e.get("args") or {}
        if e.get("cat") == "cuda_runtime" and "correlation" in args:
            calls[args["correlation"]] = (float(e["ts"]) + float(e.get("dur", 0))) / 1e3
            continue
        name = str(e.get("name", ""))
        if not name.startswith("Memcpy HtoD") or "bytes" not in args:
            continue
        rec = {"start": float(e["ts"]) / 1e3, "end": (float(e["ts"]) + float(e.get("dur", 0))) / 1e3,
               "bytes": int(args["bytes"]), "stream": args.get("stream"), "corr": args.get("correlation")}
        if rec["bytes"] < SMALL_UPLOAD:
            small.append(rec)
        elif rec["bytes"] == STAGING_BYTES:
            big.append(rec)
    waits, behind, in_flight = [], 0, 0
    for u in small:
        issued = calls.get(u["corr"])
        if issued is None:
            continue
        waits.append(max(0.0, u["start"] - issued))
        running = [b for b in big if b["stream"] != u["stream"] and b["start"] <= issued < b["end"]]
        if running:
            in_flight += 1
            if any(u["start"] >= b["end"] for b in running):
                behind += 1
    sizes = sorted(u["bytes"] for u in small)
    srt = sorted(waits)
    by_size = {}
    for u in small:
        b = next(lim for lim in SIZE_BUCKETS if u["bytes"] <= lim)
        e = by_size.setdefault(str(b), {"n": 0, "issued_while_prefetch_ran": 0, "behind_a_prefetch": 0})
        e["n"] += 1
        issued = calls.get(u["corr"])
        if issued is None:
            continue
        running = [x for x in big if x["stream"] != u["stream"] and x["start"] <= issued < x["end"]]
        if running:
            e["issued_while_prefetch_ran"] += 1
            e["behind_a_prefetch"] += any(u["start"] >= x["end"] for x in running)
    return {"n_small": len(small), "n_matched": len(waits), "n_prefetch_copies": len(big),
            "bytes": {"min": sizes[0], "median": sizes[len(sizes) // 2], "max": sizes[-1]} if sizes else None,
            "wait_ms": {"median": srt[len(srt) // 2], "max": srt[-1], "total": sum(srt),
                        "over_1ms": sum(1 for x in srt if x > 1.0)} if srt else None,
            "issued_while_prefetch_ran": in_flight, "behind_a_prefetch": behind, "by_size": by_size}


def profiled(model, batches, w, arm, handles, outdir=None, tag="p"):
    """One presentation under ``torch.profiler`` with CUDA activity only: its wall, the union of the device's activity
    over it (busy: every record; compute: the kernels alone), its prefetch copy time, and the upload trace (the chrome
    trace written to ``outdir``, parsed, and deleted). REPORTING and Q2's inputs (BIX-PREREG.md, "The busy time")."""
    import torch
    if not torch.cuda.is_available():
        pr = present(model, batches, w, arm, handles, None)
        return {"wall_s": pr["wall_s"], "skipped": "no CUDA (the CPU rehearsal)", "busy_s": None, "compute_s": None,
                "busy_share": None, "compute_share": None, "by_policy": pr.get("by_policy"), "bpf": pr.get("bpf"),
                "prefetch_copy_s": None, "uploads": pr.get("uploads"), "trace": None}
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        pr = present(model, batches, w, arm, handles, None)
    ivs, source = device_intervals(prof)
    busy_ns = union_ns([(s, e) for s, e, _ in ivs])
    comp_ns = union_ns([(s, e) for s, e, k in ivs if k])
    wall_ns = pr["wall_s"] * 1e9
    cm = pr.get("copy_ms") or {}
    rec = {"wall_s": pr["wall_s"], "source": source, "n_device_records": len(ivs),
           "n_kernels": sum(1 for _, _, k in ivs if k), "busy_s": busy_ns / 1e9 if ivs else None,
           "compute_s": comp_ns / 1e9 if ivs else None,
           "span_s": (max(e for _, e, _ in ivs) - min(s for s, _, _ in ivs)) / 1e9 if ivs else None,
           "busy_share": busy_ns / wall_ns if ivs else None, "compute_share": comp_ns / wall_ns if ivs else None,
           "by_policy": pr.get("by_policy"), "bpf": pr.get("bpf"), "uploads": pr.get("uploads"),
           "prefetch_copy_s": cm["prefetch"] / 1e3 if cm.get("prefetch") is not None else None, "trace": None}
    path = os.path.join(outdir or ".", f"trace_{arm}_{tag}.json")
    try:
        prof.export_chrome_trace(path)
        with open(path) as f:
            rec["trace"] = trace_summary(json.load(f).get("traceEvents") or [])
    except Exception as e:                              # the trace is REPORTING: recorded, never a gate
        rec["trace"] = {"error": _err(e)}
    finally:
        with contextlib.suppress(OSError):
            os.remove(path)
    return rec


def warm_profiler():
    """BPH's Amendment 2, A2.1: one throwaway profiler region with CUDA activity only, around a small device operation, so the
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


def busy(model, named, snapshot, handles, plan, pad_id, device, outdir=None):
    """The busy times, after the speed run: per arm in the warm-up's order, a reset, one untimed presentation at the
    snapshot (the layers then stand as in a steady step), then ``PROFILED`` profiled presentations, the gradients set to
    None before each (as a timed presentation's ``zero_grad`` does). A raise is recorded for that presentation and the
    next runs: nothing here gates the reading but Q2, which reads what exists."""
    out = {"arms": {}, "error": None, "warm_profiler": warm_profiler()}
    batches = [P.pad(mb, pad_id, device) for mb in plan[0]]
    w = P.weights_of(batches)
    for arm in ARMS:
        recs = []
        try:
            reset(model, named, snapshot, handles)
            present(model, batches, w, arm, handles, None)
        except Exception as e:
            out["arms"][arm] = [{"error": _err(e)}]
            continue
        for i in range(PROFILED):
            try:
                for _, prm in named:                    # as the timed presentations' zero_grad(set_to_none=True)
                    prm.grad = None
                rec = profiled(model, batches, w, arm, handles, outdir, str(i))
            except Exception as e:
                rec = {"error": _err(e)}
            recs.append(rec)
            print("BIX_BUSY " + json.dumps({"arm": arm, "i": i, **{k: rec.get(k) for k in (
                "wall_s", "busy_s", "compute_s", "prefetch_copy_s", "n_device_records", "error")},
                "trace": {k: (rec.get("trace") or {}).get(k) for k in ("n_small", "behind_a_prefetch", "wait_ms")}}),
                flush=True)
        out["arms"][arm] = recs
    try:
        reset(model, named, snapshot, handles)
    except Exception as e:                              # recorded; the probe resets again before each arm
        out["error"] = _err(e)
    return out


def probe_arm(tag):
    """(moe_group, kind) of a probe tag: ``P4_bpfx_1`` -> (4, "bpfx")."""
    g, k, _ = tag.split("_")
    return int(g[1:]), k


def probe(model, named, snapshot, handles, plan, held, pad_id, device, opt_cls):
    """BPH's identity probe over twelve arms (BIX-PREREG.md, "The identity probe"), RPR on throughout: e4b's deterministic
    mode, twelve arms of 3 steps from the snapshot at moe_group 4 then 1, each after a reset with
    ``reset_route_plan_reuse()`` and a new optimizer; per step the losses' hex, the gradient fingerprint (after the
    backward, before the optimizer step), the copies by policy, the plan, BPF and index-cache counters and the uploads; the
    adapters' fingerprint at the end, and for the moe_group 1 arms the held-out loss (P4)."""
    from experts4bit_qlora.engines import train_determinism as td

    out = {"error": None, "arms": {}}
    try:
        td.enable_training_determinism()
        os.environ["E4B_TRAIN_DETERMINISTIC"] = "1"
    except Exception as e:                       # recorded; P1 reads UNTESTED
        out["error"] = _err(e)
        print("BIX_PROBE_ERROR " + json.dumps(out["error"])[:400], flush=True)
        return out
    with site_reader() as reading:
        out["site_reader"] = reading
        _probe_arms(model, named, snapshot, handles, plan, held, pad_id, device, opt_cls, out)
    os.environ.pop("E4B_TRAIN_DETERMINISTIC", None)
    out["peak_rss_bytes"] = peak_rss_bytes()
    out.update(rss_parts())
    print("BIX_RSS " + json.dumps({"after": "probe", "peak_rss_bytes": out["peak_rss_bytes"],
                                   "rss_anon_bytes": out["rss_anon_bytes"], "rss_file_bytes": out["rss_file_bytes"]}),
          flush=True)
    return out


def _probe_arms(model, named, snapshot, handles, plan, held, pad_id, device, opt_cls, out):
    from experts4bit_qlora.engines import layer_major as lm
    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.engines import route_plan
    for tag in PROBE_TAGS:
        g, k = probe_arm(tag)
        arm = f"{k}{g}"
        reset(model, named, snapshot, handles)
        route_plan.reset_route_plan_reuse()
        set_flags(arm)
        rec = {"tag": tag, "moe_group": g, "kind": k, "adapter_sha_at_start": fingerprint(named, "data"), "steps": []}
        opt = opt_cls([p for _, p in named], lr=LR)
        try:
            for s, mbs in enumerate(plan[:PROBE_STEPS]):
                batches = [P.pad(mb, pad_id, device) for mb in mbs]
                off.reset_offload_stats()
                c0, b0, x0 = rpr_counters(), bpf_counters(), cache_counters()
                u0, nb, ns = upload_counters(), len(BACKWARD), len(SITES)
                guarded = model not in lm._VERIFIED or (g > 1 and model not in lm._XMB_VERIFIED)  # a guard runs here
                opt.zero_grad(set_to_none=True)
                losses = lm.layer_major_step(model, batches, P.weights_of(batches), handles=handles, moe_group=g)
                _sync()
                st = {"step": s, "losses_hex": [float(x).hex() for x in losses], "grad_sha": fingerprint(named, "grad"),
                      "rpr": delta(rpr_counters(), c0), "bpf": delta(bpf_counters(), b0),
                      "cache": cache_delta(cache_counters(), x0), "uploads": upload_record(u0, upload_counters(),
                                                                                          BACKWARD[nb:]),
                      "sites": site_record(SITES[ns:]),
                      "guarded": guarded}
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
        print("BIX_PROBE " + json.dumps({k2: rec.get(k2) for k2 in ("tag", "error", "adapter_sha_end", "heldout_hex")}),
              flush=True)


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
            "rows": [list(r) for r in ROWS], "probe_tags": list(PROBE_TAGS), "probe_steps": PROBE_STEPS,
            "profiled": PROFILED}


def _dump(outdir, name, obj):
    with open(os.path.join(outdir, name), "w") as f:
        json.dump(obj, f, indent=1)


def run(a):
    import torch

    from experts4bit_qlora.engines import ckpt_offload

    device = "cuda" if (_cuda() and not a.smoke) else "cpu"
    install_backward_reader()
    t0 = time.perf_counter()
    tok, pad_id, model, n_fast, handles = load(a.model, device, a.smoke)
    with contextlib.suppress(ImportError):
        import nf4_grouped  # noqa: F401  (the fused path imports it lazily; the site reader wraps its ring for a block)
    load_s = round(time.perf_counter() - t0, 1)
    print("BIX_LOAD " + json.dumps({"seconds": load_s, "n_fast": n_fast, "n_offloaded": len(handles)}), flush=True)
    rows = [P.encode(tok, ex) for ex in json.load(open(a.data))]
    n_steps = WARM + TIMED
    if a.smoke_steps:                                   # the CPU rehearsal only: fewer steps, every square row and order
        if not a.smoke or a.smoke_steps < 16:
            raise SystemExit("BIX REFUSED: --smoke-steps is the rehearsal's (with --smoke), at least 16 steps")
        n_steps = a.smoke_steps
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
                try:                                    # Q2's inputs and REPORTING: a raise here never costs the probe
                    bz = busy(model, named, snapshot, handles, plan, pad_id, device, a.outdir)
                except Exception as e:
                    bz = {"arms": {}, "error": _err(e)}
                    print("BIX_BUSY_ERROR " + json.dumps(bz["error"])[:400], flush=True)
                _dump(a.outdir, "busy.json", {**common, **bz})
    else:
        print("BIX_STOP the warm-up raised " + json.dumps(wu["error"])[:400], flush=True)
    gc.collect()
    pr = probe(model, named, snapshot, handles, plan, held, pad_id, device, opt_cls)
    _dump(a.outdir, "probe.json", {**common, **pr})
    return 0


def self_test():
    n = 0
    assert ARMS == ("off1", "bpf1", "bpfx1", "idx1", "off4", "bpf4", "bpfx4", "idx4")
    assert [prefetch_of(x) for x in ARMS[:4]] == [False, True, True, False]
    assert [cache_of(x) for x in ARMS[:4]] == [False, False, True, True]
    assert [group_of(x) for x in ARMS] == [1] * 4 + [4] * 4 and [a for _, arms in BLOCKS for a in arms] == list(ARMS)
    assert (FLAG, CACHE_FLAG, RPR_FLAG) == ("E4B_BACKWARD_PREFETCH", "E4B_BACKWARD_INDEX_CACHE", "E4B_ROUTE_PLAN_REUSE")
    n += 1
    assert (SEQ, MB_ROWS, ACCUM, WARM, TIMED) == (2048, 2, 4, 2, 32) and (SEED, LR, R, ALPHA) == (3407, 2e-4, 16, 16)
    n += 1
    # the square: a Latin square whose every ordered pair of neighbours appears once (Williams)
    assert all(sorted(r) == [0, 1, 2, 3] for r in ROWS) and all(sorted(c) == [0, 1, 2, 3] for c in zip(*ROWS))
    pairs = [(r[i], r[i + 1]) for r in ROWS for i in range(3)]
    assert len(set(pairs)) == 12
    assert order(0)[:8] == [("off1", "a"), ("bpf1", "a"), ("idx1", "a"), ("bpfx1", "a"),
                            ("bpfx1", "b"), ("idx1", "b"), ("bpf1", "b"), ("off1", "b")]
    assert order(0)[8][0] == "off4" and order(8)[0][0] == "off4"           # floor(8 / 8) odd: moe_group 4 first
    assert [d for _, d in order(4)[:8]] == ["b"] * 4 + ["a"] * 4
    for s in range(34):
        o = order(s)
        assert len(o) == 16 and sorted(o) == sorted((arm, d) for arm in ARMS for d in "ab"), s
        for blk in (o[:8], o[8:]):
            assert len({group_of(a) for a, _ in blk}) == 1, s                  # a block is one moe_group
            assert [x for x, _ in blk[:4]] == [x for x, _ in reversed(blk[4:])]
    n += 1
    # over the 32 timed steps each block goes first 16 times, and each arm-draw takes each of its block's eight positions
    # 4 times
    seen, first = {}, {1: 0, 4: 0}
    for s in range(WARM, WARM + TIMED):
        o = order(s)
        first[group_of(o[0][0])] += 1
        for pos, ad in enumerate(o):
            seen[(ad, pos % 8)] = seen.get((ad, pos % 8), 0) + 1
    assert set(seen.values()) == {4} and len(seen) == 128 and first == {1: 16, 4: 16}, (seen, first)
    n += 1
    assert counter_delta({"A": {"x": 5, "y": 2}}, {"A": {"x": 3}}) == {"A": {"x": 2, "y": 2}}
    assert len(PROBE_TAGS) == 12 and PROBE_TAGS[0] == "P4_off_1" and PROBE_TAGS[6] == "P1_off_1"
    assert probe_arm("P4_bpfx_2") == (4, "bpfx") and probe_arm("P1_idx_1") == (1, "idx")
    assert BPF_COUNTERS == ("linked", "issued", "consumed", "ready", "in_flight", "unused", "backward_sync")
    n += 1
    assert union_ns([]) == 0 and union_ns([(0, 10)]) == 10 and union_ns([(0, 10), (5, 12), (20, 25)]) == 17
    assert union_ns([(20, 25), (0, 10), (2, 3), (10, 11)]) == 16                # touching, nested, out of order
    n += 1
    # the upload record: the backward windows summed, the forward the rest
    z = dict.fromkeys(UPLOAD_KEYS, 0)
    ur = upload_record(z, {"staged": 10, "overflow": 1, "hits": 30, "misses": 11},
                       [(z, {"staged": 4, "overflow": 0, "hits": 20, "misses": 4})])
    assert ur["backward"] == {"staged": 4, "overflow": 0, "hits": 20, "misses": 4} and ur["n_backward"] == 1
    assert ur["forward"] == {"staged": 6, "overflow": 1, "hits": 10, "misses": 7}
    assert cache_delta({"steps": 3, "trimmed": 9, "capacity": 960}, {"steps": 2, "trimmed": 4, "capacity": 1536}) == {
        "steps": 1, "trimmed": 5, "capacity": 960}
    n += 1
    # the trace: a small upload issued while a prefetch copy ran on another stream, started after it ended (behind); one
    # issued with nothing running; a big copy that is not a staging; a runtime call without a match
    ev = [{"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)", "ts": 1000.0, "dur": 6000.0,
           "args": {"bytes": STAGING_BYTES, "stream": 13, "correlation": 1}},
          {"ph": "X", "cat": "cuda_runtime", "name": "cudaMemcpyAsync", "ts": 1500.0, "dur": 10.0, "args": {"correlation": 2}},
          {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)", "ts": 7010.0, "dur": 3.0,
           "args": {"bytes": 1024, "stream": 7, "correlation": 2}},
          {"ph": "X", "cat": "cuda_runtime", "name": "cudaMemcpyAsync", "ts": 9000.0, "dur": 5.0, "args": {"correlation": 3}},
          {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)", "ts": 9010.0, "dur": 2.0,
           "args": {"bytes": 512, "stream": 7, "correlation": 3}},
          {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)", "ts": 9100.0, "dur": 900.0,
           "args": {"bytes": 64 << 20, "stream": 7, "correlation": 4}},
          {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Pinned)", "ts": 9200.0, "dur": 1.0,
           "args": {"bytes": 4, "stream": 7, "correlation": 5}},
          {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)", "ts": 9300.0, "dur": 1.0,
           "args": {"bytes": 8, "stream": 7, "correlation": 99}}]
    t = trace_summary(ev)
    assert (t["n_small"], t["n_matched"], t["n_prefetch_copies"]) == (3, 2, 1), t
    assert (t["issued_while_prefetch_ran"], t["behind_a_prefetch"]) == (1, 1), t
    assert t["bytes"] == {"min": 8, "median": 512, "max": 1024} and t["wait_ms"]["over_1ms"] == 1, t
    assert abs(t["wait_ms"]["max"] - 5.5) < 1e-9 and abs(t["wait_ms"]["median"] - 5.5) < 1e-9, t
    assert t["by_size"] == {"4096": {"n": 1, "issued_while_prefetch_ran": 1, "behind_a_prefetch": 1},
                            "512": {"n": 2, "issued_while_prefetch_ran": 0, "behind_a_prefetch": 0}}, t["by_size"]
    assert trace_summary([]) == {"n_small": 0, "n_matched": 0, "n_prefetch_copies": 0, "bytes": None, "wait_ms": None,
                                 "issued_while_prefetch_ran": 0, "behind_a_prefetch": 0, "by_size": {}}
    n += 1
    assert site_record([(False, "nf4_grouped.build_group_tiles@128", 900), (True, "nf4_grouped.build_group_tiles@32", 3000),
                        (True, "nf4_grouped.build_group_tiles@32", 3000), (False, "nf4_grouped.gemm_4bit_grouped", 120)]) == {
        "forward": {"nf4_grouped.build_group_tiles@128": [1, 900], "nf4_grouped.gemm_4bit_grouped": [1, 120]},
        "backward": {"nf4_grouped.build_group_tiles@32": [2, 6000]}}
    n += 1
    try:
        import torch
    except ImportError:
        print(f"bix_box self-test OK ({n} cases; torch absent, the tensor cases skipped)")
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
    print(f"bix_box self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--model")
    p.add_argument("--data", help="alpaca rows as a JSON list (the staged slice)")
    p.add_argument("--outdir")
    p.add_argument("--revision", default=None, help="the model revision, recorded")
    p.add_argument("--smoke", action="store_true", help="the kit's CPU rehearsal: never a reading")
    p.add_argument("--smoke-steps", type=int, default=0,
                   help="with --smoke: run this many steps (at least 16, which cover every square row, both draw halves "
                        "and both block orders) instead of 34")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
