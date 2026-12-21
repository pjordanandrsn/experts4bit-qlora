#!/usr/bin/env python3
"""mrp_box.py -- lane MRP's BOX script (bench/mrp/MRP-PREREG.md, "What is measured", sections 3 to 10, 9a and 9b; #2314).

One process, one load. In order:

- the host's single-thread loop (``host_facts.cpu_loop_mops()``, the largest of three), before anything else;
- the model (section 3): ``load_moe_4bit_streaming(snapshot, "cuda", torch.bfloat16, r=8, alpha=16, quant_type="nf4",
  arena=arena)``, ``eval()``, ``config.use_cache = True``; the arena index's sha256;
- the placement (section 4): ``random.Random(12192026)``, for layer 0 to 47 in order ``set(rng.sample(range(128), 96))``
  hot, the other 32 in DRAM, nothing in NVMe, written as an ``e4b-placement/1`` manifest (its sha256 recorded);
  ``enable_hybrid_tier(model, arena, manifest, hot_rows=64, threads=4, pool=False, dispatch_diet=False,
  collapse_resident=True)``; every layer's ``prefill_gpu_only(True)`` for the whole run; the binding facts. A failed
  section-4 binding stops the box here (the reducer VOIDs the reading; nothing after it could be the registered
  placement);
- the prompts (section 6): ``random.Random(410 + text)``, an instruction line, 160 dated records, more records until
  the tokens reach the case's length, tokenized without special tokens and cut to it (the ids' sha256 recorded);
- the validation (section 8): per case A to E, block D0 then D1, arm stock, serial, early: one request with a forward
  pre-hook (``with_kwargs``) on every ``target_modules`` entry recording its routing, then three greedy decode steps on
  the cache; the hooks come off before the timed rounds;
- the timed rounds (section 9): per case A to E, 12 rounds; round ``r`` runs D0 then D1 when ``r + r // 6`` is even, D1
  then D0 when it is odd; inside a block the arms run in the order of row ``r mod 6`` of ``ROWS``;
- the profiled pass (9a, REPORTING): case A, D0, one request per arm under ``torch.profiler`` with CUDA activity, the
  trace parsed here and deleted, the host time of each staged gather;
- the host's record (section 10).

Before every request (outside every wall, section 5) the box sets ``dispatch_diet`` on every tier to the block's value,
then calls ``disable_dram_staging(model)`` for ``stock`` or ``enable_dram_staging(model, mode, allocate=True)`` for a
staged arm, and records the binding facts before and after the request and the change of ``dram_staging_stats``
across it. The wall (section 7): ``torch.cuda.synchronize()``, the allocator's peak reset, a ``perf_counter_ns`` start, a
fresh ``DynamicCache``, each chunk's ``model(input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)``
under ``torch.inference_mode()``, the last logits' argmax read to the host, a synchronize and the stop.

Out of memory (9b): the box stops at the first out-of-memory error (a device ``torch.OutOfMemoryError``, or a
``RuntimeError`` raised from a pinned host allocation, i.e. a traceback line that allocates with ``pin_memory``) at an
enable or in a request, records where, and writes what it has. Any other raise in the validation or the timed rounds
stops the box too (the reducer VOIDs it); one in the profiled pass is recorded and the pass goes on.

Writes ``versions.json``, ``setup.json`` (with ``placement.json``), ``validation.json``, ``timed.json``,
``profile.json`` and ``host.json`` into ``--outdir``; ``mrp_reduce.py`` reads them. The box decides nothing: every
check is recorded as a fact and the reducer applies the rule.

``--device`` and ``--smoke`` exist for the kit's CPU rehearsal (tests/test_mrp_kit.py): ``--device cpu`` runs the model
on the host (no synchronize, no allocator peaks, the profiler with CPU activity) and ``--smoke`` runs the five cases at
the rehearsal's lengths (``SMOKE_CASES``). ``mrp_run.sh`` passes neither, and the reducer VOIDs a run whose device or
cases are not the registered ones.

    python mrp_box.py --model DIR --arena PATH --outdir DIR [--revision SHA] [--device cuda] [--smoke]
    python mrp_box.py --self-test
"""
import argparse
import contextlib
import gc
import hashlib
import json
import linecache
import os
import random
import statistics
import struct
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", "common")):
    if os.path.exists(os.path.join(_p, "host_facts.py")) and _p not in sys.path:
        sys.path.append(_p)

# ---- the registration's numbers (MRP-PREREG.md, "What is measured"); mrp_reduce.py holds the same, and the kit test
# asserts that the two agree
SEED = 12192026                                          # section 4: the placement's draw
N_LAYERS, N_EXPERTS, N_HOT, N_DRAM, TOP_K = 48, 128, 96, 32, 8
LOAD_KW = {"r": 8, "alpha": 16, "quant_type": "nf4"}     # section 3, beside the snapshot, the device, bf16 and the arena
ENABLE_KW = {"hot_rows": 64, "threads": 4, "pool": False, "dispatch_diet": False, "collapse_resident": True}
ARMS = ("stock", "serial", "early")
STAGED = ("serial", "early")
BLOCKS = ("D0", "D1")
DIET = {"D0": False, "D1": True}
ROWS = (("stock", "serial", "early"), ("stock", "early", "serial"), ("serial", "stock", "early"),
        ("serial", "early", "stock"), ("early", "stock", "serial"), ("early", "serial", "stock"))
ROUNDS = 12
CASE_ORDER = ("A", "B", "C", "D", "E")
CASES = {"A": {"tokens": 2048, "chunks": [2048], "text": 0}, "B": {"tokens": 2048, "chunks": [2048], "text": 1},
         "C": {"tokens": 512, "chunks": [512], "text": 0}, "D": {"tokens": 4096, "chunks": [4096], "text": 0},
         "E": {"tokens": 2305, "chunks": [2048, 257], "text": 0}}
# the CPU rehearsal's lengths (--smoke): the same five cases, texts and chunk shapes, short enough for a host
SMOKE_CASES = {"A": {"tokens": 32, "chunks": [32], "text": 0}, "B": {"tokens": 32, "chunks": [32], "text": 1},
               "C": {"tokens": 16, "chunks": [16], "text": 0}, "D": {"tokens": 64, "chunks": [64], "text": 0},
               "E": {"tokens": 40, "chunks": [32, 8], "text": 0}}
DECODE_STEPS = 3                                         # section 8
PROMPT_BASE = 410                                        # section 6: random.Random(410 + text)
RECORDS = 160
PROFILED_CASE, PROFILED_BLOCK = "A", "D0"                # 9a
SMALL_COPY = 1 << 20                                     # 9a: the host-to-device copies under 1 MiB
COUNTERS = ("gathered", "staged", "early", "copies", "bytes", "experts")
STATUS_KEYS = ("VmHWM", "RssAnon", "RssFile", "RssShmem")
ENV_SET = {"HF_HUB_DISABLE_XET": "1", "TOKENIZERS_PARALLELISM": "false", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
ENV_UNSET = ("PYTORCH_CUDA_ALLOC_CONF", "OMP_NUM_THREADS", "MKL_NUM_THREADS")

# ---- section 6: the prompts' grammar
INSTRUCTION = "Read the engineering log and identify the two most important changes in performance.\n"
STATIONS = ("Trinity", "Brazos", "Colorado", "Pecos", "Lavaca", "Nueces", "Sabine")
ACTIONS = ("cleaned the intake screen", "replaced a flow meter", "restarted pump two", "tested the pressure regulator",
           "switched the lead pump", "calibrated the return sensor")


def record_line(rng, i):
    """Record ``i`` (0-based): a dated crew action at a named station, with two readings."""
    station = rng.choice(STATIONS)
    action = rng.choice(ACTIONS)
    return (f"On day {i + 1} at {station} the crew {action}. The control room recorded {rng.randrange(100, 300)} "
            f"gallons per minute and a pressure of {rng.randrange(25, 65)} psi.\n")


def prompt(encode, n, text):
    """``(ids, records)``: text ``text``'s token ids cut to ``n``, and how many records it took. The instruction line and
    160 records, then one more record at a time (the same generator, the same rng) until the text tokenizes to at least
    ``n`` tokens. ``encode`` tokenizes without special tokens."""
    rng = random.Random(PROMPT_BASE + text)
    parts = [INSTRUCTION] + [record_line(rng, i) for i in range(RECORDS)]
    ids = list(encode("".join(parts)))
    while len(ids) < n:
        parts.append(record_line(rng, len(parts) - 1))
        ids = list(encode("".join(parts)))
    return ids[:n], len(parts) - 1


# ---- section 9: the schedule
def block_order(r):
    return ("D0", "D1") if (r + r // 6) % 2 == 0 else ("D1", "D0")


def arm_order(r):
    return ROWS[r % 6]


def schedule():
    """``[(round, block, position, arm)]`` for one case, in the order the box runs it."""
    return [(r, b, p, a) for r in range(ROUNDS) for b in block_order(r) for p, a in enumerate(arm_order(r))]


# ---- hashes
def sha_ids(ids):
    """The token ids as little-endian int64, hashed."""
    return hashlib.sha256(struct.pack(f"<{len(ids)}q", *[int(i) for i in ids])).hexdigest()


def tensor_bytes(t):
    import torch
    return t.detach().contiguous().cpu().view(-1).view(torch.uint8).numpy().tobytes()


def sha_tensor(t):
    return hashlib.sha256(tensor_bytes(t)).hexdigest()


def sha_file(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return None


# ---- the device
class Dev:
    """The run's device: on ``cuda`` the synchronize and the allocator's peak; on the CPU rehearsal neither (a peak is
    None, never a number the box did not measure)."""

    def __init__(self, device):
        self.device = device
        self.cuda = str(device).startswith("cuda")

    def sync(self):
        if self.cuda:
            import torch
            torch.cuda.synchronize()

    def reset_peak(self):
        if self.cuda:
            import torch
            torch.cuda.reset_peak_memory_stats()

    def peak(self):
        if self.cuda:
            import torch
            return int(torch.cuda.max_memory_allocated())
        return None


# ---- out of memory (9b)
def oom_kind(e):
    """``"device"`` for a ``torch.OutOfMemoryError``, ``"pinned_host"`` for a ``RuntimeError`` raised from a pinned host
    allocation (a traceback line that allocates with ``pin_memory``), else None."""
    import torch
    oom = getattr(torch, "OutOfMemoryError", None) or getattr(torch.cuda, "OutOfMemoryError", None)
    if oom is not None and isinstance(e, oom):
        return "device"
    if isinstance(e, RuntimeError):
        tb = e.__traceback__
        while tb is not None:
            if "pin_memory" in linecache.getline(tb.tb_frame.f_code.co_filename, tb.tb_lineno):
                return "pinned_host"
            tb = tb.tb_next
    return None


def error_record(e, at, where):
    return {**where, "at": at, "type": type(e).__name__, "message": str(e)[:600], "oom": oom_kind(e),
            "traceback": "".join(traceback.format_exception(type(e), e, e.__traceback__))[-3000:]}


# ---- section 4: the placement
def draw_placement():
    """``(hot, manifest)``: per layer the sorted hot ids of ``set(rng.sample(range(128), 96))``, drawn in layer order
    from one ``random.Random(12192026)``; the other 32 in DRAM, none in NVMe."""
    rng = random.Random(SEED)
    hot = [sorted(set(rng.sample(range(N_EXPERTS), N_HOT))) for _ in range(N_LAYERS)]
    tiers = {"vram": [], "dram": [], "nvme": []}
    for layer, h in enumerate(hot):
        hs = set(h)
        for e in range(N_EXPERTS):
            tiers["vram" if e in hs else "dram"].append([layer, e])
    manifest = {"schema": "e4b-placement/1", "geometry": {"n_layers": N_LAYERS, "n_experts": N_EXPERTS},
                "tiers": tiers, "masses": {"vram_frac": N_HOT / N_EXPERTS, "dram_frac": N_DRAM / N_EXPERTS,
                                           "nvme_frac": 0.0},
                "note": "lane MRP (bench/mrp/MRP-PREREG.md, section 4): a seeded draw, no routing profile; the masses "
                        "are expert counts"}
    return hot, manifest


def tier_facts(sts, hot, device):
    """Section 4's binding facts, per tier in ``target_modules`` order."""
    import torch
    want = torch.device(device).type
    out = []
    for layer, st in enumerate(sts):
        out.append({"layer": getattr(st, "layer", None), "hot": int(st.is_hot.sum()), "dram": int(st.is_dram.sum()),
                    "cover": bool((st.is_hot | st.is_dram).all()), "h_gu_p": str(st.h_gu_p.device),
                    "d_gu_p": str(st.d_gu_p.device), "hot_on_device": st.h_gu_p.device.type == want,
                    "gptoss": bool(getattr(st, "gptoss", False)), "amort": getattr(st, "amort", None) is not None,
                    "prefetch": bool(getattr(st, "pf_enabled", False)) or getattr(st, "pf", None) is not None,
                    "nvme": len(getattr(st, "nvme_set", ()) or ()), "gpu_only": getattr(st, "_gpu_only", None) is True,
                    "hot_is_draw": layer < len(hot) and sorted(int(e) for e in st.hot_ids.tolist()) == hot[layer]})
    return out


def binding4_ok(enabled, targets, facts):
    """The box's own reading of section 4 (it stops on a False; the reducer reads the facts again)."""
    return (enabled == N_LAYERS and targets == N_LAYERS and len(facts) == N_LAYERS
            and all(f["hot"] == N_HOT and f["dram"] == N_DRAM and f["cover"] and f["hot_on_device"]
                    and f["d_gu_p"] == "cpu" and not f["gptoss"] and not f["amort"] and not f["prefetch"]
                    and f["nvme"] == 0 for f in facts))


# ---- section 5: the arms
def switch(model, sts, arm, block):
    """Outside every wall: ``dispatch_diet`` to the block's value on every tier, then the arm's staging call."""
    from experts4bit_qlora.engines.dram_staging import disable_dram_staging, enable_dram_staging
    for st in sts:
        st.dispatch_diet = DIET[block]
    if arm == "stock":
        return {"arm": arm, "disabled": disable_dram_staging(model)}
    return {"arm": arm, "enable": enable_dram_staging(model, arm, allocate=True)}


def stats(model):
    from experts4bit_qlora.engines.dram_staging import dram_staging_stats
    return dram_staging_stats(model)


def before_facts(model, sts, block):
    s = stats(model)
    want = DIET[block]
    return {"tiers": len(sts), "diet": sum(1 for st in sts if st.dispatch_diet is want),
            "gpu_only": sum(1 for st in sts if getattr(st, "_gpu_only", None) is True),
            "cold_early": sum(1 for st in sts if "_cold_early" in st.__dict__),
            "stages": s["stages"], "allocated": s["allocated"],
            # the expert modules' forward pre-hooks (REPORTING): the validation's 48, none in the timed rounds
            "hooks": sum(len(getattr(st.mod, "_forward_pre_hooks", None) or {}) for st in sts)}


def rt_keys(sts):
    return [set((st.__dict__.get("_rt_cache") or {}).keys()) for st in sts]


def after_facts(sts, keys0, chunks):
    """``held``: tiers whose ``_row_index`` cache holds ``(chunk length, 8, device)`` for every chunk; ``gained``: tiers
    whose cache gained any key across the request."""
    keys1 = rt_keys(sts)
    held = sum(1 for st, k in zip(sts, keys1) if all((int(T), TOP_K, str(st.device)) in k for T in chunks))
    gained = sum(1 for k0, k1 in zip(keys0, keys1) if k1 - k0)
    return {"held": held, "gained": gained}


def stats_delta(after, before):
    d = {k: after[k] - before[k] for k in COUNTERS}
    d["skipped"] = {r: after["skipped"][r] - before["skipped"].get(r, 0) for r in after["skipped"]}
    d["stages"], d["allocated"] = after["stages"], after["allocated"]
    return d


# ---- section 7: one request
def fresh_cache(model):
    from transformers import DynamicCache
    return DynamicCache(config=model.config)


def request(model, dev, ids, chunks):
    """One request; returns ``(record, cache, first_token)``."""
    import torch
    with torch.inference_mode():
        dev.sync()
        dev.reset_peak()
        t0 = time.perf_counter_ns()
        cache = fresh_cache(model)
        out = None
        for chunk in torch.split(ids, list(chunks), dim=1):
            out = model(input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
        last = out.logits[:, -1, :]
        first = int(last.argmax(-1).item())
        dev.sync()
        t1 = time.perf_counter_ns()
    rec = {"wall_ms": (t1 - t0) / 1e6, "peak_allocated": dev.peak(), "first_token": first,
           "logits_sha256": sha_tensor(last), "logits_dtype": str(last.dtype), "seq_len": int(cache.get_seq_length())}
    return rec, cache, first


# ---- section 8: the routing record
class Routing:
    """Forward pre-hooks (``with_kwargs``) on the patched expert modules: each call's ``top_k_index``."""

    def __init__(self, mods, sts):
        self.layer_of = {id(m): i for i, m in enumerate(mods)}
        self.dram = [st.is_dram.detach().cpu() for st in sts]
        self.calls, self.handles = [], []

    def attach(self, mods):
        for m in mods:
            self.handles.append(m.register_forward_pre_hook(self._pre, with_kwargs=True))

    def _pre(self, mod, args, kwargs):
        import torch
        idx = args[1] if len(args) > 1 else kwargs.get("top_k_index")
        if idx is None:
            raise RuntimeError("the routing pre-hook saw no top_k_index")
        self.calls.append((self.layer_of[id(mod)], idx.detach().to("cpu", torch.int64).clone()))

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def routing_summary(calls, dram, n_layers, n_chunks, steps=DECODE_STEPS):
    """The validation's routing: per forward (each prefill chunk, then each decode step) the rows and DRAM-routed rows
    of every layer's call, every call's ``top_k_index`` hashed in call order, and per chunk whether every layer routed
    to both tiers. Raises unless the calls are ``n_layers`` per forward, layers in order."""
    import torch
    n_fw = n_chunks + steps
    layers = [layer for layer, _ in calls]
    if layers != list(range(n_layers)) * n_fw:
        raise RuntimeError(f"the routing record has {len(calls)} calls, not {n_layers} x {n_fw} in layer order")
    forwards = []
    for f in range(n_fw):
        rows, drams = [], []
        for layer, idx in calls[f * n_layers:(f + 1) * n_layers]:
            flat = idx.reshape(-1)
            rows.append(int(flat.numel()))
            drams.append(int(dram[layer][flat].sum()))
        forwards.append({"phase": "prefill" if f < n_chunks else "decode", "index": f if f < n_chunks else f - n_chunks,
                         "rows": rows, "dram": drams})
    both = [all(0 < d < r for r, d in zip(fw["rows"], fw["dram"])) for fw in forwards[:n_chunks]]
    sha = hashlib.sha256(torch.cat([idx.reshape(-1) for _, idx in calls]).numpy().tobytes()).hexdigest()
    return {"sha256": sha, "forwards": forwards, "both_tiers": both, "calls": len(calls)}


# ---- 9a: the profiled pass's trace
def merge(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def overlap(s, e, merged):
    return sum(max(0.0, min(e, b) - max(s, a)) for a, b in merged)


def parse_trace(events):
    """A chrome trace's ``traceEvents`` (times in us): every host-to-device ``Memcpy`` record (bytes, stream, device
    time); the compute stream (the one with the most kernel time); the copies on any other stream (the side stream's)
    with how much of their time overlaps a kernel on the compute stream; and every host-to-device copy under 1 MiB on
    the compute stream with its wait (its device start minus the end of the runtime call of the same correlation id)."""
    runtime_end, kernels, copies = {}, [], []
    for e in events:
        if e.get("ph") != "X":
            continue
        args = e.get("args") or {}
        cat, name = str(e.get("cat", "")), str(e.get("name", ""))
        ts, dur = float(e.get("ts", 0.0)), float(e.get("dur", 0.0))
        if cat in ("cuda_runtime", "cuda_driver") and "correlation" in args:
            runtime_end[args["correlation"]] = ts + dur
        elif cat == "kernel":
            kernels.append((args.get("stream"), ts, ts + dur))
        elif name.startswith("Memcpy HtoD"):
            copies.append({"bytes": int(args.get("bytes", 0) or 0), "stream": args.get("stream"), "start": ts,
                           "end": ts + dur, "us": dur, "correlation": args.get("correlation"), "name": name})
    by_stream = {}
    for s, a, b in kernels:
        by_stream[s] = by_stream.get(s, 0.0) + (b - a)
    compute = max(by_stream, key=lambda k: by_stream[k]) if by_stream else None
    comp = merge([(a, b) for s, a, b in kernels if s == compute])
    side = [c for c in copies if c["stream"] != compute]
    small = []
    for c in copies:
        if c["stream"] == compute and c["bytes"] < SMALL_COPY:
            end = runtime_end.get(c["correlation"])
            small.append({"bytes": c["bytes"], "us": c["us"], "wait_us": (c["start"] - end) if end is not None else None})
    waits = sorted(w["wait_us"] for w in small if w["wait_us"] is not None)
    return {"compute_stream": compute, "kernel_us_by_stream": {str(k): v for k, v in by_stream.items()},
            "h2d": [{"bytes": c["bytes"], "stream": c["stream"], "us": c["us"], "name": c["name"]} for c in copies],
            "side": {"n": len(side), "bytes": sum(c["bytes"] for c in side), "us": sum(c["us"] for c in side),
                     "overlap_us": sum(overlap(c["start"], c["end"], comp) for c in side)},
            "small": small,
            "small_waits_us": {"n": len(small), "matched": len(waits),
                               "median": statistics.median(waits) if waits else None,
                               "max": waits[-1] if waits else None, "total": sum(waits)}}


# ---- section 10: the host
def proc_status():
    out = {k: None for k in STATUS_KEYS}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                k, _, v = line.partition(":")
                if k in out and v.split():
                    out[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    return out


def memory():
    """The host's memory as this box sees it: MemTotal and the cgroup's limit (v2, else v1), in bytes."""
    out = {"mem_total": None, "cgroup_limit": None}
    with contextlib.suppress(OSError, ValueError, IndexError):
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    out["mem_total"] = int(line.split()[1]) * 1024
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        with contextlib.suppress(OSError):
            with open(path) as f:
                v = f.read().strip()
            out["cgroup_limit"] = int(v) if v.isdigit() else v
            break
    return out


def nvidia_smi():
    q = ("name,driver_version,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,"
         "memory.total")
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True,
                           timeout=60)
        return {"query": q, "rc": r.returncode, "lines": r.stdout.strip().splitlines()}
    except Exception as e:
        return {"query": q, "rc": None, "error": f"{type(e).__name__}: {e}"[:300]}


def cpu_loop():
    try:
        import host_facts
        return round(max(host_facts.cpu_loop_mops() for _ in range(3)), 2)
    except Exception:
        return None


def versions(revision):
    import importlib.metadata as md

    import torch

    def ver(dist):
        try:
            return md.version(dist)
        except Exception:
            return None

    def commit(dist):
        try:
            return json.loads(md.distribution(dist).read_text("direct_url.json") or "{}").get("vcs_info", {}).get(
                "commit_id")
        except Exception:
            return None

    try:
        import transformers
        tv = transformers.__version__
    except Exception:
        tv = None
    cuda = torch.cuda.is_available()
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "transformers": tv,
            "bitsandbytes": ver("bitsandbytes"), "huggingface_hub": ver("huggingface_hub"), "fastapi": ver("fastapi"),
            "gnf4": ver("grouped-nf4-gemm"), "gnf4_commit": commit("grouped-nf4-gemm"),
            "e4b": ver("experts4bit-qlora"), "e4b_commit": commit("experts4bit-qlora"),
            "e4b_sha_env": os.environ.get("E4B_SHA"), "gnf4_sha_env": os.environ.get("GNF4_SHA"),
            "gpu": torch.cuda.get_device_name(0) if cuda else None,
            "cc": list(torch.cuda.get_device_capability(0)) if cuda else None, "model_revision": revision}


def env_record():
    return {k: os.environ.get(k) for k in (*ENV_SET, *ENV_UNSET)}


def _dump(outdir, name, obj):
    tmp = os.path.join(outdir, name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, os.path.join(outdir, name))


def say(tag, obj):
    print(f"{tag} " + json.dumps(obj, default=str)[:600], flush=True)


# ---- the run
def validation_phase(model, mods, sts, dev, ids, cases):
    import torch
    routing = Routing(mods, sts)
    routing.attach(mods)
    out = {"requests": [], "error": None}
    try:
        for case in CASE_ORDER:
            chunks = cases[case]["chunks"]
            for block in BLOCKS:
                for arm in ARMS:
                    where = {"phase": "validation", "case": case, "block": block, "arm": arm, "round": None}
                    at = "enable"
                    try:
                        sw = switch(model, sts, arm, block)
                        at = "request"
                        b = before_facts(model, sts, block)
                        keys0, s0 = rt_keys(sts), stats(model)
                        routing.calls.clear()
                        rec, cache, tok = request(model, dev, ids[case], chunks)
                        logits, tokens = [rec["logits_sha256"]], [tok]
                        for _ in range(DECODE_STEPS):
                            with torch.inference_mode():
                                o = model(input_ids=torch.tensor([[tok]], dtype=torch.long, device=dev.device),
                                          past_key_values=cache, use_cache=True, logits_to_keep=1)
                                last = o.logits[:, -1, :]
                                tok = int(last.argmax(-1).item())
                            logits.append(sha_tensor(last))
                            tokens.append(tok)
                        del cache
                        summ = routing_summary(routing.calls, routing.dram, len(mods), len(chunks))
                        a = after_facts(sts, keys0, chunks)
                        r = {**where, "switch": sw, "before": b, "after": a, **rec, "logits": logits, "tokens": tokens,
                             "routing": summ, "staging": stats_delta(stats(model), s0)}
                    except Exception as e:
                        out["error"] = error_record(e, at, where)
                        return out
                    out["requests"].append(r)
                    say("MRP_VALIDATION", {"case": case, "block": block, "arm": arm, "wall_ms": round(r["wall_ms"], 2),
                                           "tokens": tokens, "routing": summ["sha256"][:16],
                                           "staged": r["staging"]["staged"]})
    finally:
        routing.detach()                                # the pre-hooks come off before the timed rounds
    return out


def timed_phase(model, sts, dev, ids, cases, outdir):
    out = {"requests": [], "error": None}
    for case in CASE_ORDER:
        chunks = cases[case]["chunks"]
        for r, block, pos, arm in schedule():
            where = {"phase": "timed", "case": case, "block": block, "arm": arm, "round": r}
            at = "enable"
            try:
                sw = switch(model, sts, arm, block)
                at = "request"
                b = before_facts(model, sts, block)
                keys0, s0 = rt_keys(sts), stats(model)
                rec, cache, _ = request(model, dev, ids[case], chunks)
                del cache
                q = {**where, "position": pos, "d0_first": block_order(r)[0] == "D0", "switch": sw, "before": b,
                     "after": after_facts(sts, keys0, chunks), **rec, "staging": stats_delta(stats(model), s0)}
            except Exception as e:
                out["error"] = error_record(e, at, where)
                _dump(outdir, "timed.json", out)
                return out
            out["requests"].append(q)
            if pos == len(ARMS) - 1 and block == block_order(r)[1]:
                _dump(outdir, "timed.json", out)       # one write a round: a box killed mid-run leaves its rounds
                done = [x for x in out["requests"] if x["case"] == case and x["round"] == r]
                say("MRP_ROUND", {"case": case, "round": r,
                                  "walls": {f"{x['block']}:{x['arm']}": round(x["wall_ms"], 2) for x in done}})
    _dump(outdir, "timed.json", out)
    return out


def profiled_phase(model, sts, dev, ids, cases, scratch):
    """9a (REPORTING). A profiler or trace that raises is recorded and the pass goes on; an out-of-memory error stops
    the box (9b)."""
    from torch.profiler import ProfilerActivity, profile

    from experts4bit_qlora.engines.dram_staging import DramStage
    out = {"requests": [], "error": None, "activity": "cuda" if dev.cuda else "cpu"}
    chunks = cases[PROFILED_CASE]["chunks"]
    for arm in ARMS:
        where = {"phase": "profile", "case": PROFILED_CASE, "block": PROFILED_BLOCK, "arm": arm, "round": None}
        try:
            sw = switch(model, sts, arm, PROFILED_BLOCK)
        except Exception as e:
            err = error_record(e, "enable", where)
            if err["oom"]:
                out["error"] = err
                return out
            out["requests"].append({**where, "error": err})
            continue
        b = before_facts(model, sts, PROFILED_BLOCK)
        keys0, s0 = rt_keys(sts), stats(model)
        gathers = []
        orig = DramStage.gather

        def timed_gather(self, sources, routed, _orig=orig):
            t = time.perf_counter_ns()
            try:
                return _orig(self, sources, routed)
            finally:
                gathers.append(time.perf_counter_ns() - t)

        rec = {**where, "switch": sw, "before": b, "error": None, "trace": None}
        path = os.path.join(scratch, f"mrp_trace_{arm}.json")   # outside --outdir: the driver copies that back
        DramStage.gather = timed_gather
        try:
            acts = [ProfilerActivity.CUDA] if dev.cuda else [ProfilerActivity.CPU]
            with profile(activities=acts) as prof:
                r, cache, _ = request(model, dev, ids[PROFILED_CASE], chunks)
                del cache
            rec.update(r)
            try:
                prof.export_chrome_trace(path)
                with open(path) as f:
                    rec["trace"] = parse_trace(json.load(f).get("traceEvents") or [])
            except Exception as e:                      # REPORTING: recorded, never a gate
                rec["trace"] = {"error": f"{type(e).__name__}: {e}"[:400]}
        except Exception as e:
            err = error_record(e, "request", where)
            if err["oom"]:
                out["error"] = err
                return out
            rec["error"] = err
        finally:
            DramStage.gather = orig
            with contextlib.suppress(OSError):
                os.remove(path)
        rec["after"] = after_facts(sts, keys0, chunks)
        rec["staging"] = stats_delta(stats(model), s0)
        rec["gather_ns"] = gathers
        out["requests"].append(rec)
        say("MRP_PROFILE", {"arm": arm, "wall_ms": rec.get("wall_ms"), "error": (rec["error"] or {}).get("type"),
                            "gathers": len(gathers), "side": (rec["trace"] or {}).get("side")})
    return out


def run(a):
    import torch
    from transformers import AutoTokenizer

    from experts4bit_qlora import load_moe_4bit_streaming
    from experts4bit_qlora.engines import hybrid
    from experts4bit_qlora.engines.dram_staging import disable_dram_staging
    from experts4bit_qlora.engines.hot_residency import target_modules
    from experts4bit_qlora.engines.placement import save_manifest

    cases = SMOKE_CASES if a.smoke else CASES
    dev = Dev(a.device)
    os.makedirs(a.outdir, exist_ok=True)
    host = {"cpu_loop_mops": cpu_loop(), "cpu_loop_python": f"{sys.version_info[0]}{sys.version_info[1]}",
            "os_cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "affinity_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}
    ver = versions(a.revision)
    _dump(a.outdir, "versions.json", ver)
    setup = {"smoke": bool(a.smoke), "device": a.device, "model": a.model, "revision": a.revision,
             "cases": {c: cases[c] for c in CASE_ORDER}, "versions": ver, "env": env_record(), "error": None,
             "hybrid_available": hybrid.hybrid_available(), "config_sha256": sha_file(os.path.join(a.model,
                                                                                                  "config.json"))}
    where = {"phase": "setup", "case": None, "block": None, "arm": None, "round": None}
    try:
        tok = AutoTokenizer.from_pretrained(a.model)
        t0 = time.perf_counter()
        model, cfg = load_moe_4bit_streaming(a.model, a.device, torch.bfloat16, arena=a.arena, **LOAD_KW)
        model.eval()
        model.config.use_cache = True
        setup["load"] = {"seconds": round(time.perf_counter() - t0, 1), "arena_index_sha256":
                         sha_file(a.arena + ".index.json"), "top_k": getattr(cfg, "num_experts_per_tok", None),
                         "layers": getattr(cfg, "num_hidden_layers", None), "experts": getattr(cfg, "num_experts", None)}
    except Exception as e:
        setup["error"] = error_record(e, "load", where)
        _dump(a.outdir, "setup.json", setup)
        say("MRP_STOP", setup["error"])
        return 1
    host["status_after_load"] = proc_status()
    say("MRP_LOAD", setup["load"])
    hot, manifest = draw_placement()
    manifest_sha = save_manifest(manifest, os.path.join(a.outdir, "placement.json"))
    mods = target_modules(model)
    kw = dict(ENABLE_KW)
    if a.device != "cuda":
        kw["device"] = a.device                         # the rehearsal's; on the box the registered call, its default
    try:
        enabled = hybrid.enable_hybrid_tier(model, a.arena, manifest, **kw)
        sts = [m._hot_residency for m in mods]
        for st in sts:
            st.prefill_gpu_only(True)
        facts = tier_facts(sts, hot, a.device)
    except Exception as e:
        setup["error"] = error_record(e, "placement", where)
        _dump(a.outdir, "setup.json", setup)
        say("MRP_STOP", setup["error"])
        return 1
    setup["placement"] = {"seed": SEED, "manifest_sha256": manifest_sha, "enabled": enabled, "targets": len(mods),
                          "tiers": facts, "enable_kw": {k: v for k, v in ENABLE_KW.items()}}
    encode = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    ids, setup["prompts"] = {}, {}
    for c in CASE_ORDER:
        got, nrec = prompt(encode, cases[c]["tokens"], cases[c]["text"])
        setup["prompts"][c] = {"tokens": len(got), "records": nrec, "ids_sha256": sha_ids(got)}
        ids[c] = torch.tensor([got], dtype=torch.long, device=a.device)
    ok4 = binding4_ok(enabled, len(mods), facts)
    setup["binding4_box"] = ok4
    _dump(a.outdir, "setup.json", setup)
    say("MRP_PLACEMENT", {"enabled": enabled, "targets": len(mods), "manifest_sha256": manifest_sha, "binding": ok4})
    if not ok4:
        say("MRP_STOP", {"why": "a section-4 binding check failed: nothing after it is the registered placement"})
        host["status_end"] = proc_status()
        _dump(a.outdir, "host.json", {**host, "memory": memory(), "nvidia_smi": nvidia_smi(), "versions": ver})
        return 0
    gc.collect()
    val = validation_phase(model, mods, sts, dev, ids, cases)
    _dump(a.outdir, "validation.json", val)
    if val["error"] is not None:
        say("MRP_STOP", val["error"])
    else:
        tim = timed_phase(model, sts, dev, ids, cases, a.outdir)
        if tim["error"] is not None:
            say("MRP_STOP", tim["error"])
        else:
            try:
                prof = profiled_phase(model, sts, dev, ids, cases, os.path.dirname(os.path.abspath(a.arena)))
            except Exception as e:                      # 9a: a raise outside its requests is recorded, nothing more
                prof = {"requests": [], "error": None, "raised": error_record(e, "harness", {"phase": "profile"})}
            _dump(a.outdir, "profile.json", prof)
            if prof["error"] is not None:
                say("MRP_STOP", prof["error"])
    with contextlib.suppress(Exception):
        disable_dram_staging(model)
    host["status_end"] = proc_status()
    _dump(a.outdir, "host.json", {**host, "memory": memory(), "nvidia_smi": nvidia_smi(), "versions": ver})
    say("MRP_DONE", {"validations": len(val["requests"])})
    return 0


# ---- self-test (pure functions; the kit's CPU rehearsal runs the rest)
def _raise_pinned():
    raise RuntimeError("CUDA error: out of memory")  # stands for a host allocation with pin_memory=True failing


def _raise_other():
    raise RuntimeError("CUDA error: an illegal memory access was encountered")


def self_test():
    import torch
    sch = schedule()
    assert len(sch) == ROUNDS * 2 * 3 == 72 and len(sch) * len(CASE_ORDER) == 360
    for arm in ARMS:
        for pos in range(3):
            for half in (range(0, 6), range(6, 12)):
                n = sum(1 for r, b, p, a in sch if a == arm and p == pos and r in half and b == "D0")
                assert n == 2, (arm, pos, half, n)
    for row in range(6):
        firsts = sorted(block_order(r)[0] for r in range(ROUNDS) if r % 6 == row)
        assert firsts == ["D0", "D1"], (row, firsts)
    assert [block_order(r)[0] for r in range(ROUNDS)] == ["D0", "D1"] * 3 + ["D1", "D0"] * 3
    assert sorted(set(ROWS)) == sorted({(a, b, c) for a in ARMS for b in ARMS for c in ARMS if len({a, b, c}) == 3})
    # the prompts: a word encoder; 160 records are short of 6,000 words, so the generator adds records one at a time
    words = lambda s: s.split()  # noqa: E731
    ids, nrec = prompt(words, 6000, 0)
    assert len(ids) == 6000 and nrec > RECORDS
    short, nrec2 = prompt(words, 100, 0)
    assert nrec2 == RECORDS and short == ids[:100]
    rng = random.Random(PROMPT_BASE + 0)
    assert prompt(words, 10, 0)[0] == words(INSTRUCTION + record_line(rng, 0))[:10]
    assert prompt(words, 50, 1)[0] != prompt(words, 50, 0)[0]
    # the trace: kernels on stream 7, a side copy on 22 half under a kernel, a small upload 3 us behind its call
    ev = [{"ph": "X", "cat": "kernel", "name": "k", "ts": 0.0, "dur": 100.0, "args": {"stream": 7}},
          {"ph": "X", "cat": "kernel", "name": "k2", "ts": 150.0, "dur": 10.0, "args": {"stream": 22}},
          {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)", "ts": 50.0, "dur": 100.0,
           "args": {"stream": 22, "bytes": 4 << 20, "correlation": 1}},
          {"ph": "X", "cat": "cuda_runtime", "name": "cudaMemcpyAsync", "ts": 190.0, "dur": 7.0,
           "args": {"correlation": 2}},
          {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pageable -> Device)", "ts": 200.0, "dur": 2.0,
           "args": {"stream": 7, "bytes": 4096, "correlation": 2}},
          {"ph": "i", "name": "marker"}]
    t = parse_trace(ev)
    assert t["compute_stream"] == 7 and len(t["h2d"]) == 2
    assert t["side"] == {"n": 1, "bytes": 4 << 20, "us": 100.0, "overlap_us": 50.0}
    assert t["small"] == [{"bytes": 4096, "us": 2.0, "wait_us": 3.0}] and t["small_waits_us"]["median"] == 3.0
    assert parse_trace([])["compute_stream"] is None
    # out of memory
    assert oom_kind(torch.OutOfMemoryError("CUDA out of memory")) == "device"
    for fn, want in ((_raise_pinned, "pinned_host"), (_raise_other, None)):
        try:
            fn()
        except Exception as e:
            assert oom_kind(e) == want, (fn.__name__, oom_kind(e))
    assert oom_kind(RuntimeError("index out of range")) is None and oom_kind(ValueError("x")) is None
    # the counters' change and the routing record
    z = {"stages": 1, "allocated": 1, "skipped": {"grad": 0, "stale": 0}, **{k: 0 for k in COUNTERS}}
    z2 = {**z, "gathered": 3, "staged": 3, "copies": 12, "skipped": {"grad": 0, "stale": 1}}
    d = stats_delta(z2, z)
    assert d["staged"] == 3 and d["copies"] == 12 and d["skipped"] == {"grad": 0, "stale": 1} and d["stages"] == 1
    dram = [torch.tensor([i % 2 == 0 for i in range(8)]) for _ in range(2)]
    calls = [(layer, torch.tensor([[0, 1], [2, 4]])) for _ in range(2) for layer in range(2)]
    s = routing_summary(calls, dram, 2, 1, steps=1)
    assert s["forwards"][0] == {"phase": "prefill", "index": 0, "rows": [4, 4], "dram": [3, 3]}
    assert s["forwards"][1]["phase"] == "decode" and s["both_tiers"] == [True] and s["calls"] == 4
    try:
        routing_summary(calls[:3], dram, 2, 1, steps=1)
        raise AssertionError("a short routing record was accepted")
    except RuntimeError:
        pass
    hot, man = draw_placement()
    assert len(hot) == N_LAYERS and all(len(h) == N_HOT for h in hot)
    assert len(man["tiers"]["vram"]) == N_LAYERS * N_HOT and len(man["tiers"]["dram"]) == N_LAYERS * N_DRAM
    rng = random.Random(SEED)
    assert hot == [sorted(set(rng.sample(range(N_EXPERTS), N_HOT))) for _ in range(N_LAYERS)]
    print("mrp_box self-test OK")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--model", help="the checkpoint snapshot directory")
    p.add_argument("--arena", help="the NF4 arena baked on the box")
    p.add_argument("--outdir")
    p.add_argument("--revision", default=None, help="the model revision, recorded")
    p.add_argument("--device", default="cuda", help="cuda on the box; cpu only for the kit's rehearsal")
    p.add_argument("--smoke", action="store_true", help="the kit's rehearsal lengths (SMOKE_CASES): never a reading")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if not (a.model and a.arena and a.outdir):
        p.error("--model, --arena and --outdir are required")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
