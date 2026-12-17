#!/usr/bin/env python3
"""dsk_box.py -- lane DSK's BOX script (bench/dsk/DSK-PREREG.md). One process, one load.

P140's configuration (bench/p140/p140_box.py, by named substitutions from bench/rpr/rpr_box.py on registration/rpr):
Qwen3-30B-A3B's NF4 experts in pinned host RAM (``offload=True``), ``enable_fast_train(dgrad=True)`` (the grouped kernels
and e4b's reentrant checkpoint), the chunked loss at its default, r 16 / alpha 16, AdamW 8-bit at lr 2e-4, alpaca at seq
2048, micro-batch 2 x accumulation 4. What DSK varies is ``E4B_DOWN_SKIP`` (engines/down_skip.py), under both loops:
  L   ``layer_major_step(model, batches, weights)`` (P140's L1);
  A   the stock loop, per micro-batch ``model(**b)`` then ``(loss * w).backward()`` (P140's A0).
In order: the load and the adapter snapshot; an untimed warm-up of both loops with the flag off, then on (the flag-on
stock warm-up probes every module, once per process); a census step per loop and mode under
``torch.cuda.set_sync_debug_mode("warn")``; the eight speed arms L_off_a L_on_a L_on_b L_off_b A_off_a A_on_a A_on_b
A_off_b; then the identity probe under e4b's deterministic mode, PL_off_1 PL_on_1 PL_off_2 PL_on_2 (3 steps) and
PA_off_1 PA_on_1 PA_off_2 PA_on_2 (2 steps), with a fingerprint per trainable tensor at every step. Every arm starts from
the snapshot (asserted by hash) with a new optimizer, the same seed, everything evicted, the allocator emptied and the
peak reset. The module probes are kept across arms (the flag's counters are zeroed per arm, its probes are not).

    python dsk_box.py --model DIR --data data.json --outdir DIR [--dry]
    python dsk_box.py --self-test
"""
import argparse
import hashlib
import json
import os
import sys
import time
import types

SEQ, MB_ROWS, ACCUM = 2048, 2, 4
WARM, TIMED = 2, 32
HELD_ROWS = 16
SEED, LR, R, ALPHA = 3407, 2e-4, 16, 16
LOOPS = {"L": "layer_major", "A": "stock"}
SPEED_TAGS = ("L_off_a", "L_on_a", "L_on_b", "L_off_b", "A_off_a", "A_on_a", "A_on_b", "A_off_b")
PROBE_TAGS = ("PL_off_1", "PL_on_1", "PL_off_2", "PL_on_2", "PA_off_1", "PA_on_1", "PA_off_2", "PA_on_2")
PROBE_STEPS = {"L": 3, "A": 2}
PROBE_B_SEED, PROBE_B_STD = 2241, 0.02   # the probe snapshot's lora_B draw (the CPU tests' std)
GRAD_PRINT_STEPS = (0, 1)               # warm steps: the fingerprint is taken after the wall is read
FLAG = "E4B_DOWN_SKIP"
COUNTERS = ("forwards", "skipped", "full", "probes", "probe_failures", "checks", "zero_weights")
#: The last decoder layer (Qwen3-30B-A3B's 48 layers): the backward reaches its expert adapters first, so their gradients
#: are P1's identity set. The box reads the loaded model's own count (the dry fixture has 2).
LAST_LAYER = 47


def encode(tok, ex, seq=SEQ):
    """P140's (train.py's encode_alpaca at seq 2048): the prompt masked, loss on the response."""
    head = f"### Instruction:\n{ex['instruction']}\n\n"
    if ex.get("input"):
        head += f"### Input:\n{ex['input']}\n\n"
    prompt = head + "### Response:\n"
    p_ids = tok(prompt, add_special_tokens=True)["input_ids"]
    full = tok(prompt + ex["output"] + tok.eos_token, add_special_tokens=True)["input_ids"][:seq]
    labels = list(full)
    for i in range(min(len(p_ids), len(labels))):
        labels[i] = -100
    return full, labels


def micro_batches(rows, n_steps, accum=ACCUM, mb_rows=MB_ROWS):
    """P140's: consecutive rows -> n_steps x accum micro-batches of mb_rows rows, after dropping rows with no supervised
    token."""
    rows = [r for r in rows if any(t != -100 for t in r[1])]
    need = n_steps * accum * mb_rows
    if len(rows) < need:
        raise ValueError(f"{len(rows)} usable rows < {need}")
    out = [rows[i:i + mb_rows] for i in range(0, need, mb_rows)]
    return [out[s * accum:(s + 1) * accum] for s in range(n_steps)]


def pad(mb, pad_id, device):
    import torch
    w = max(len(ids) for ids, _ in mb)
    ids = torch.full((len(mb), w), pad_id, dtype=torch.long)
    lbl = torch.full((len(mb), w), -100, dtype=torch.long)
    att = torch.zeros((len(mb), w), dtype=torch.long)
    for i, (a, b) in enumerate(mb):
        ids[i, :len(a)] = torch.tensor(a)
        lbl[i, :len(b)] = torch.tensor(b)
        att[i, :len(a)] = 1
    return {"input_ids": ids.to(device), "labels": lbl.to(device), "attention_mask": att.to(device)}


def weights_of(batches):
    return [1.0 / len(batches)] * len(batches)


def summarize(steps, warm=WARM):
    """P140's per-arm summary: the median timed wall, the stagings, the timed-step peak (and the all-steps peak)."""
    timed = [s["wall_s"] for s in steps[warm:]]
    srt = sorted(timed)
    mid = len(srt) // 2
    med = srt[mid] if len(srt) % 2 else (srt[mid - 1] + srt[mid]) / 2
    return {"median_s": med, "timed_walls": timed, "stagings_steady": sorted({s["stagings"] for s in steps[1:]}),
            "stagings_step0": steps[0]["stagings"], "peak_alloc": max(s["peak_alloc"] for s in steps[warm:]),
            "peak_alloc_all": max(s["peak_alloc"] for s in steps)}


def fingerprint(named, attr):
    """sha256 over (name, dtype, shape, bytes) of each tensor in order; attr 'grad' hashes ``.grad`` ('-' when None)."""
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


def _check_errors():
    from experts4bit_qlora.engines import down_skip
    return (down_skip.DownSkipProbeError, down_skip.DownSkipZeroWeightError)


def set_flag(on):
    from experts4bit_qlora.engines import down_skip
    os.environ[FLAG] = "1" if on else "0"
    down_skip.reset_down_skip(probes=False)        # the counters and a turn-off; the module probes stay


def counters():
    from experts4bit_qlora.engines import down_skip
    return {k: down_skip.STATS[k] for k in COUNTERS}


def tensor_prints(named):
    """{name: sha256 over dtype, shape and the bytes of ``.grad``} ('-' when None), one per trainable tensor."""
    import torch
    out = {}
    for name, p in named:
        t = p.grad
        if t is None:
            out[name] = "-"
            continue
        t = t.detach()
        h = hashlib.sha256(f"{t.dtype}{tuple(t.shape)}".encode())
        h.update(t.to("cpu").contiguous().view(-1).view(torch.uint8).numpy().tobytes())
        out[name] = h.hexdigest()
    return out


def identity_set(names, last=LAST_LAYER):
    """P1's identity set: the last decoder layer's expert adapters."""
    pre = f"model.layers.{last}.mlp.experts."
    return sorted(n for n in names if n.startswith(pre) and "lora" in n)


def rel_diffs(named, ref):
    """Per trainable tensor, ||g - ref|| / ||ref|| in float64 on the host (REPORTING); None where either is missing."""
    out = {}
    for name, p in named:
        r = ref.get(name)
        if p.grad is None or r is None:
            out[name] = None
            continue
        g = p.grad.detach().to("cpu", dtype=__import__("torch").float64)
        rr = r.to(dtype=g.dtype)
        den = float(rr.norm())
        out[name] = float((g - rr).norm()) / den if den else (0.0 if float(g.norm()) == 0 else float("inf"))
    return out


def delta(after, before):
    return {k: after[k] - before[k] for k in COUNTERS}


def ring_stats():
    """grouped-nf4-gemm's pinned index ring, per device: staged, waits, overflow (REPORTING)."""
    try:
        import nf4_grouped
    except ImportError:
        return {}
    return {str(k): {"staged": r.staged, "waits": r.waits, "overflow": r.overflow}
            for k, r in getattr(nf4_grouped, "_RINGS", {}).items()}


def one_step(model, batches, loop, handles=None, det=False):
    """One accumulation step's forward and backward (no optimizer step); returns the micro-batch losses, detached."""
    from experts4bit_qlora.engines.layer_major import layer_major_step
    w = weights_of(batches)
    if loop == "layer_major":
        return layer_major_step(model, batches, w, handles=handles)
    import contextlib
    from experts4bit_qlora.engines.train_determinism import deterministic_backward
    losses = []
    for b, wk in zip(batches, w):
        out = model(**b)
        with (deterministic_backward() if det else contextlib.nullcontext()):
            (out.loss * wk).backward()
        losses.append(out.loss.detach())
    return losses


def _train(model, params, named, plan, pad_id, dev, loop, handles, opt, steps, n_steps=None, det=False, probe=False,
           ref=None, keep_ref=None, ctx_last=(LAST_LAYER,)):
    """Per step: wall (CUDA-synced), losses, stagings, peak, plan counters; fingerprints as registered. A step's record
    is appended before the next starts, so an OOM or a check error keeps the steps before it."""
    import torch
    from experts4bit_qlora.engines import offload as off
    for s, mbs in enumerate(plan[:n_steps] if n_steps else plan):
        batches = [pad(mb, pad_id, dev) for mb in mbs]
        w = weights_of(batches)
        off.reset_offload_stats()
        torch.cuda.reset_peak_memory_stats()
        c0 = counters()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        losses = one_step(model, batches, loop, handles=handles, det=det)
        if probe:
            torch.cuda.synchronize()
            gprint = fingerprint(named, "grad")
            tprints = tensor_prints(named)
            ident = set(identity_set([n for n, _ in named], ctx_last[0]))
            nonzero = {n: bool(p.grad is not None and bool(p.grad.detach().abs().sum() > 0)) for n, p in named if n in ident}
            if s == 0 and keep_ref is not None:          # the control's step-0 gradients, on the host, for REPORTING
                keep_ref.update({n: p.grad.detach().to("cpu").clone() for n, p in named if p.grad is not None})
            diffs = rel_diffs(named, ref) if (s == 0 and ref) else None
        opt.step()
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        st = off._stats()
        rec = {"step": s, "wall_s": wall, "loss": sum(float(x) * wk for x, wk in zip(losses, w)),
               "losses": [float(x) for x in losses], "losses_hex": [float(x).hex() for x in losses],
               "stagings": len(st.copies), "peak_alloc": torch.cuda.max_memory_allocated(), "dsk": delta(counters(), c0),
               "tokens": sum(int(b["input_ids"].numel()) for b in batches)}
        if probe:
            rec["grad_sha"] = gprint
            rec["tensor_sha"] = tprints
            rec["identity_nonzero"] = nonzero
            if diffs is not None:
                rec["rel_diff_vs_off_1"] = diffs
        elif s in GRAD_PRINT_STEPS:
            rec["grad_sha"] = fingerprint(named, "grad")          # after the wall: not timed
        print("DSK_STEP " + json.dumps({k: rec[k] for k in ("step", "wall_s", "loss", "stagings", "peak_alloc", "dsk")}),
              flush=True)
        steps.append(rec)


def _load(model_dir):
    import torch
    from transformers import AutoTokenizer
    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.engines.fast import enable_fast_train
    from experts4bit_qlora.loader import load_moe_4bit_streaming
    os.environ["E4B_OFFLOAD_STATS"] = "1"
    os.environ[FLAG] = "0"
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(model_dir)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model, _ = load_moe_4bit_streaming(model_dir, "cuda", torch.bfloat16, r=R, alpha=ALPHA, offload=True, pin=True,
                                       quant_type="nf4")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    n_fast = enable_fast_train(model, dgrad=True)
    if n_fast <= 0:
        raise SystemExit(f"DSK REFUSED: enable_fast_train patched {n_fast} modules")
    return tok, pad_id, model, n_fast, off.offload_handles(model)


def _reset(model, params, snapshot, handles):
    """P140's between-arm reset."""
    import gc
    import random
    import numpy as np
    import torch
    from experts4bit_qlora.engines import offload as off
    with torch.no_grad():
        for p, s in zip(params, snapshot):
            p.copy_(s)
            p.grad = None
    for h in handles:
        h.evict()
    off._ExpertOffload._resident = None
    off.reset_offload_stats()
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)


def _arm(tag, ctx, out_path, n_steps=None, det=False, probe=False):
    import torch
    import bitsandbytes as bnb
    from experts4bit_qlora.engines import ckpt_offload, down_skip
    model, params, named = ctx["model"], ctx["params"], ctx["named"]
    loop = LOOPS[tag.lstrip("P")[0]]
    on = "_on_" in tag
    _reset(model, params, ctx["snapshot"], ctx["handles"])
    set_flag(on)
    start_hash = fingerprint(named, "data")
    mem_at_start = torch.cuda.memory_allocated()
    ring0 = ring_stats()
    model.train()
    opt = bnb.optim.AdamW8bit(params, lr=LR)
    steps = []
    rec = {"tag": tag, "loop": loop, "skip": on, "probe_snapshot": bool(probe), "model": ctx["model_dir"],
           "adapter_sha_at_start": start_hash,
           "adapter_sha_snapshot": ctx["snap_hash"], "mem_at_start": mem_at_start, "mem_baseline": ctx["mem_baseline"],
           "warmup": ctx["warmup"], "n_fast": ctx["n_fast"], "n_offloaded": len(ctx["handles"]),
           "ckpt": dict(ckpt_offload.CKPT_OFFLOAD_STATS), "dry": ctx["dry"], "probe": probe, "det": det,
           "process": "one process, one load", "versions": ctx["versions"],
           "recipe": {"seq": SEQ, "mb_rows": MB_ROWS, "accum": ACCUM, "warm": WARM, "timed": TIMED, "seed": SEED,
                      "lr": LR, "r": R, "alpha": ALPHA}}
    ref = ctx["ref"].get(tag[1]) if (probe and on) else None
    keep = ctx["ref"].setdefault(tag[1], {}) if (probe and tag.endswith("_off_1")) else None
    try:
        _train(model, params, named, ctx["plan"], ctx["pad_id"], "cuda", loop, ctx["handles"], opt, steps,
               n_steps=n_steps, det=det, probe=probe, ref=ref, keep_ref=keep, ctx_last=(ctx["last_layer"],))
    except torch.cuda.OutOfMemoryError as e:
        rec["oom"] = f"step {len(steps)}: {str(e)[:200]}"
    except (down_skip.DownSkipProbeError, down_skip.DownSkipZeroWeightError) as e:
        rec["check_error"] = f"step {len(steps)}: {type(e).__name__}: {str(e)[:400]}"
    except Exception as e:                       # recorded, and the next arm runs: a speed arm's VOIDs, a probe arm's UNTESTED
        import traceback
        rec["error"] = f"step {len(steps)}: {type(e).__name__}: {str(e)[:400]}"
        rec["traceback"] = traceback.format_exc()[-3000:]
    rec["steps"] = steps
    rec["ring"] = {"before": ring0, "after": ring_stats()}
    rec["dsk_disabled"] = down_skip.STATS["disabled"]
    rec["dsk_refused"] = dict(down_skip.STATS["refused"])
    rec["identity_set"] = identity_set([n for n, _ in named], ctx["last_layer"])
    if not any(rec.get(k) for k in ("oom", "check_error", "error")):
        rec["adapter_sha_end"] = fingerprint(named, "data")
        if not probe:
            rec["summary"] = summarize(steps)
            model.eval()
            with torch.no_grad():
                held = ctx["held"]
                hl = [float(model(**pad(held[i:i + MB_ROWS], ctx["pad_id"], "cuda")).loss)
                      for i in range(0, len(held), MB_ROWS)]
            rec["heldout"] = sum(hl) / len(hl)
            model.train()
    json.dump(rec, open(out_path, "w"), indent=1)
    show = {k: rec.get(k) for k in ("tag", "skip", "oom", "check_error", "error", "heldout", "adapter_sha_end")}
    if "summary" in rec:
        show["median_s"] = rec["summary"]["median_s"]
        show["peak_alloc"] = rec["summary"]["peak_alloc"]
    print("DSK_ARM " + json.dumps(show), flush=True)
    return rec


def _census(ctx):
    """One step per loop and mode on step 0's micro-batches under sync debug mode "warn": the synchronising calls flagged
    and the plan counters. Untimed; the adapters are restored after each."""
    import warnings
    import torch
    out = {}
    for loop_key in ("L", "A"):
        for on in (False, True):
            _reset(ctx["model"], ctx["params"], ctx["snapshot"], ctx["handles"])
            set_flag(on)
            batches = [pad(mb, ctx["pad_id"], "cuda") for mb in ctx["plan"][0]]
            c0 = counters()
            torch.cuda.synchronize()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                torch.cuda.set_sync_debug_mode("warn")
                err = None
                try:
                    one_step(ctx["model"], batches, LOOPS[loop_key], handles=ctx["handles"])
                except _check_errors() as e:                       # recorded: P5 reads it
                    err = f"{type(e).__name__}: {str(e)[:400]}"
                finally:
                    torch.cuda.set_sync_debug_mode("default")
            torch.cuda.synchronize()
            n_sync = sum("synchroniz" in str(w.message).lower() for w in caught)
            out[f"{loop_key}_{'on' if on else 'off'}"] = {"flagged_syncs": n_sync, "dsk": delta(counters(), c0)}
            if err:
                out[f"{loop_key}_{'on' if on else 'off'}"]["check_error"] = err
    print("DSK_CENSUS " + json.dumps(out), flush=True)
    return out


def run(a):
    import torch
    from experts4bit_qlora.engines.layer_major import layer_major_step  # noqa: F401  (the import is the check)
    t0 = time.perf_counter()
    tok, pad_id, model, n_fast, handles = _load(a.model)
    print("DSK_LOAD " + json.dumps({"seconds": round(time.perf_counter() - t0, 1), "n_fast": n_fast,
                                    "n_offloaded": len(handles)}), flush=True)
    rows = [encode(tok, ex) for ex in json.load(open(a.data))]
    n_steps = WARM + TIMED
    plan = micro_batches(rows[: n_steps * ACCUM * MB_ROWS + 4 * HELD_ROWS], n_steps)
    held = [r for r in rows[n_steps * ACCUM * MB_ROWS:] if any(t != -100 for t in r[1])][:HELD_ROWS]
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    snapshot = [p.detach().to("cpu").clone() for p in params]
    import importlib.metadata as md
    import transformers
    versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                "bitsandbytes": md.version("bitsandbytes"), "gnf4": md.version("grouped-nf4-gemm"),
                "e4b_sha": os.environ.get("E4B_SHA"), "gpu": torch.cuda.get_device_name(0),
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    ctx = {"model": model, "params": params, "named": named, "snapshot": snapshot, "handles": handles, "plan": plan,
           "held": held, "pad_id": pad_id, "n_fast": n_fast, "model_dir": a.model, "dry": bool(a.dry),
           "versions": versions, "snap_hash": fingerprint(named, "data"), "ref": {},
           "last_layer": model.config.num_hidden_layers - 1}
    # The untimed warm-up (P140 Amendment 3's, then the same with the flag on): first-use costs, the layer-major drift
    # guard's one-time stock forwards and the module probes are paid here, before the baseline.
    from experts4bit_qlora.engines import down_skip
    from experts4bit_qlora.engines import offload as off
    warmup = {}
    down_skip.reset_down_skip(probes=True)
    for on in (False, True):
        _reset(model, params, snapshot, handles)
        set_flag(on)
        model.train()
        off.reset_offload_stats()
        try:                      # the flag-on stock step probes every module (one micro-batch: one backward)
            one_step(model, [pad(plan[0][0], pad_id, "cuda")], "stock")
        except (down_skip.DownSkipProbeError, down_skip.DownSkipZeroWeightError) as e:
            warmup[f"check_error_{int(on)}"] = f"{type(e).__name__}: {str(e)[:400]}"
        torch.cuda.synchronize()
        warmup[f"stock_stagings_{int(on)}"] = len(off._stats().copies)
        warmup[f"probes_{int(on)}"] = down_skip.STATS["probes"]
        warmup[f"probe_failures_{int(on)}"] = down_skip.STATS["probe_failures"]
        _reset(model, params, snapshot, handles)
        set_flag(on)
        try:
            one_step(model, [pad(mb, pad_id, "cuda") for mb in plan[0]], "layer_major", handles=handles)
        except _check_errors() as e:
            warmup[f"check_error_layer_major_{int(on)}"] = f"{type(e).__name__}: {str(e)[:400]}"
        torch.cuda.synchronize()
        warmup[f"layer_major_stagings_{int(on)}"] = len(off._stats().copies)
        warmup[f"layer_major_probes_{int(on)}"] = down_skip.STATS["probes"]
    print("DSK_WARMUP " + json.dumps(warmup), flush=True)
    ctx["warmup"] = warmup
    _reset(model, params, snapshot, handles)
    ctx["mem_baseline"] = torch.cuda.memory_allocated()
    census = _census(ctx)
    json.dump({"census": census, "warmup": warmup, "versions": versions}, open(os.path.join(a.outdir, "census.json"), "w"),
              indent=1)
    for tag in SPEED_TAGS:
        _arm(tag, ctx, os.path.join(a.outdir, f"arm_{tag}.json"))
    # The identity probe: e4b's deterministic mode (CUBLAS_WORKSPACE_CONFIG is in this process's starting environment).
    from experts4bit_qlora.engines import train_determinism as td
    try:
        td.enable_training_determinism()
        os.environ["E4B_TRAIN_DETERMINISTIC"] = "1"
    except Exception as e:                                       # recorded; P1 reads UNTESTED
        json.dump({"error": f"{type(e).__name__}: {e}"[:600]}, open(os.path.join(a.outdir, "probe_error.json"), "w"))
        print("DSK_PROBE_ERROR " + json.dumps({"error": f"{type(e).__name__}: {e}"[:300]}), flush=True)
        return 0
    # The probe starts from its own snapshot: the post-load adapters with every lora_B drawn N(0, PROBE_B_STD) under a fixed
    # seed. At the post-load B = 0 every A gradient and the delta's input gradient are zero, which would make half the
    # identity set (and the order of the two input-gradient contributions) match trivially.
    g = torch.Generator().manual_seed(PROBE_B_SEED)
    probe_snapshot = [(torch.randn(s.shape, generator=g, dtype=torch.float32) * PROBE_B_STD).to(s.dtype)
                      if "lora_B" in n else s.clone() for (n, _), s in zip(named, snapshot)]
    ctx["snapshot"], ctx["snap_hash"] = probe_snapshot, None
    _reset(model, params, probe_snapshot, handles)
    ctx["snap_hash"] = fingerprint(named, "data")
    for tag in PROBE_TAGS:
        _arm(tag, ctx, os.path.join(a.outdir, f"probe_{tag}.json"), n_steps=PROBE_STEPS[tag[1]], det=True, probe=True)
    return 0


def self_test():
    n = 0

    class Tok:
        eos_token = "</s>"

        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": [ord(c) % 97 for c in text]}

    ids, lbl = encode(Tok(), {"instruction": "hi", "input": "", "output": "yo"})
    plen = len("### Instruction:\nhi\n\n### Response:\n")
    assert lbl[:plen] == [-100] * plen and lbl[plen:] == ids[plen:]
    n += 1
    rows = [([1, 2, 3], [-100, 2, 3])] * 9 + [([1], [-100])]
    plan = micro_batches(rows, 2, accum=2, mb_rows=2)
    assert len(plan) == 2 and all(len(s) == 2 for s in plan)
    n += 1
    steps = [{"wall_s": w, "stagings": st, "peak_alloc": p} for w, st, p in
             [(9.0, 381, 1), (5.0, 380, 2), (4.0, 380, 3), (6.0, 380, 2), (5.5, 380, 1)]]
    sm = summarize(steps, warm=2)
    assert sm["median_s"] == 5.5 and sm["stagings_steady"] == [380] and sm["peak_alloc"] == 3
    n += 1
    assert SPEED_TAGS == ("L_off_a", "L_on_a", "L_on_b", "L_off_b", "A_off_a", "A_on_a", "A_on_b", "A_off_b")
    assert [LOOPS[t[0]] for t in SPEED_TAGS] == ["layer_major"] * 4 + ["stock"] * 4
    assert [("_on_" in t) for t in SPEED_TAGS] == [False, True, True, False] * 2
    n += 1
    assert [LOOPS[t.lstrip("P")[0]] for t in PROBE_TAGS] == ["layer_major"] * 4 + ["stock"] * 4
    assert [("_on_" in t) for t in PROBE_TAGS] == [False, True] * 4 and PROBE_STEPS == {"L": 3, "A": 2}
    n += 1
    assert (WARM, TIMED, SEQ, MB_ROWS, ACCUM, SEED, LR, R, ALPHA) == (2, 32, 2048, 2, 4, 3407, 2e-4, 16, 16)
    n += 1
    import torch

    a = [("x", torch.zeros(3, dtype=torch.bfloat16))]
    fa = fingerprint([(nm, t) for nm, t in a], "data")
    assert fa == fingerprint([("x", torch.zeros(3, dtype=torch.bfloat16))], "data")
    assert fa != fingerprint([("x", torch.zeros(3, dtype=torch.float32))], "data")      # the dtype is hashed
    assert fa != fingerprint([("y", torch.zeros(3, dtype=torch.bfloat16))], "data")     # and the name
    neg = torch.zeros(3, dtype=torch.bfloat16)
    neg[1] = -0.0
    assert fa != fingerprint([("x", neg)], "data")                                       # bytes, not values
    t = torch.ones(2)
    assert fingerprint([("x", t)], "grad") != fingerprint([("x", t.requires_grad_())], "data")
    n += 1
    names = [f"model.layers.{i}.mlp.experts.{p}_lora_{m}" for i in (0, 46, 47) for p in ("gate_up", "down") for m in "AB"]
    names += ["model.layers.47.self_attn.q_proj.lora_A", "model.layers.47.mlp.gate.weight"]
    assert identity_set(names) == sorted(x for x in names if x.startswith("model.layers.47.mlp.experts."))
    assert len(identity_set(names)) == 4 and identity_set(names, 0)[0].startswith("model.layers.0.")
    n += 1
    g = torch.ones(4)
    t1 = types.SimpleNamespace(grad=g.clone())
    assert rel_diffs([("x", t1)], {"x": g.double()}) == {"x": 0.0}
    t1.grad[0] = 2.0
    assert abs(rel_diffs([("x", t1)], {"x": g})["x"] - 0.5) < 1e-12
    pa = tensor_prints([("x", t1), ("y", types.SimpleNamespace(grad=None))])
    assert pa["y"] == "-" and pa["x"] != tensor_prints([("x", types.SimpleNamespace(grad=g))])["x"]
    n += 1
    assert FLAG == "E4B_DOWN_SKIP" and COUNTERS == ("forwards", "skipped", "full", "probes", "probe_failures", "checks",
                                                    "zero_weights")
    n += 1
    print(f"dsk_box self-test OK ({n}/10 cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--model")
    p.add_argument("--data", help="alpaca rows as a JSON list (the staged slice)")
    p.add_argument("--outdir")
    p.add_argument("--dry", action="store_true", help="the tiny fixture: never a reading")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
