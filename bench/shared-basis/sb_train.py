# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane SB, Amendment 2 (bench/shared-basis/SHARED-BASIS-PREREG-AMENDMENT-2.md): ONE training run per process.

    python sb_train.py --run Q1 --steps 1000 --snap-at "0 100 300 1000" --snap <model> --arena <nf4 arena>
        --data <alpaca_data_cleaned.json> --snapdir <dir outside the driver's copy> --out receipts/train_Q1.json

Loads Qwen3-30B-A3B on its NF4 arena with the hybrid training seam on and every expert on the GPU (placement A, the
path lane HTG measured on this card), draws the adapters' init from the run's seed, writes the step-0 snapshot BEFORE any
update, trains on the registered text, and writes a snapshot after each registered step: every expert LoRA tensor, in
the fp32 the adapters train in, as safetensors. Writes one sb-train/1 receipt and a tab-separated list of the
snapshots (step, file, sha256) for the box script. Nothing here decides a verdict.
"""
import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

# Amendment 2's registered recipe.
RUNS = {"Q1": {"seed": 42, "rows": (0, 8000)}, "Q2": {"seed": 43, "rows": (8000, 16000)}}
BATCH, SEQ = 8, 128
R, ALPHA = 8, 16
LR, LR_MIN, WARMUP, WD, CLIP = 2e-4, 2e-5, 30, 0.001, 1.0
# The Unsloth notebooks' alpaca_prompt, verbatim as bench/tc1/tc1_arm.py carries it (ALPACA_PROMPT).
ALPACA_PROMPT = ("Below is an instruction that describes a task, paired with an input that provides further context. "
                 "Write a response that appropriately completes the request.\n\n"
                 "### Instruction:\n{}\n\n### Input:\n{}\n\n### Response:\n{}")
LORA_KEYS = ("gate_up_lora_A", "gate_up_lora_B", "down_lora_A", "down_lora_B")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def lr_at(step: int, steps: int) -> float:
    """The learning rate for optimizer step ``step`` (1-based): linear warmup over WARMUP steps, then cosine to LR_MIN."""
    if step <= WARMUP:
        return LR * step / WARMUP
    t = (step - WARMUP) / max(1, steps - WARMUP)
    return LR_MIN + 0.5 * (LR - LR_MIN) * (1.0 + math.cos(math.pi * min(1.0, t)))


def token_rows(src, tok, first: int, count: int):
    """Rows [first, first + count) of SEQ tokens from tp4's Alpaca source: every row in tp4_alpaca.py's shuffled order but
    its 48 held-out rows, rendered with the Alpaca prompt, EOS after each, concatenated and cut. The source must be the
    file tp4_alpaca.py pins."""
    import torch
    import tp4_alpaca
    got = sha256_file(src)
    if got != tp4_alpaca.FILE_SHA256:
        raise SystemExit(f"SOURCE MISMATCH: {src} is {got}, not tp4_alpaca's {tp4_alpaca.FILE_SHA256}")
    rows = json.loads(Path(src).read_text())
    idx = list(range(len(rows)))
    random.Random(tp4_alpaca.SEED).shuffle(idx)
    held = set(idx[tp4_alpaca.N_TRAIN: tp4_alpaca.N_TRAIN + tp4_alpaca.N_EVAL])
    need = (first + count) * SEQ
    ids, used = [], 0
    for i in idx:
        if i in held:
            continue
        r = rows[i]
        text = ALPACA_PROMPT.format(r["instruction"], r.get("input", "") or "", r["output"])
        ids.extend(tok.encode(text, add_special_tokens=False))
        ids.append(tok.eos_token_id)
        used += 1
        if len(ids) >= need:
            break
    if len(ids) < need:
        raise SystemExit(f"the source holds {len(ids)} tokens; the run needs {need}")
    t = torch.tensor(ids[:need], dtype=torch.long).view(-1, SEQ)[first:first + count].contiguous()
    return t, {"source_sha256": got, "examples_read": used, "rows": [first, first + count], "tokens": t.numel(),
               "token_stream_sha256": hashlib.sha256(t.numpy().astype("<i8").tobytes()).hexdigest()}


def _load(args):
    """The model on its arena with the hybrid training seam on, every expert on the GPU (placement A)."""
    import torch
    from transformers import AutoTokenizer

    from experts4bit_qlora import load_moe_4bit_streaming
    from experts4bit_qlora.engines import hybrid_train as ht
    from experts4bit_qlora.engines.hot_residency import target_modules
    from experts4bit_qlora.lora import ExpertsLoRA
    from experts4bit_qlora.train import placement_manifest

    tok = AutoTokenizer.from_pretrained(args.snap)
    model, _cfg = load_moe_4bit_streaming(args.snap, "cuda", torch.bfloat16, r=R, alpha=ALPHA, quant_type="nf4",
                                          arena=args.arena, arena_train=True)
    mods = target_modules(model)
    n_layers, n_experts = len(mods), mods[0].num_experts
    manifest = placement_manifest(n_layers, n_experts, 1.0)
    manifest_sha = hashlib.sha256((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()).hexdigest()
    n = ht.enable_hybrid_train(model, args.arena, manifest, hot_rows=max(n_experts, 128), threads=args.threads)
    if n != n_layers:
        raise SystemExit(f"enable_hybrid_train patched {n} modules, not the model's {n_layers}")
    loras = [(name, m) for name, m in model.named_modules() if isinstance(m, ExpertsLoRA)]
    if len(loras) != n_layers:
        raise SystemExit(f"{len(loras)} ExpertsLoRA modules, not {n_layers}")
    return {"torch": torch, "ht": ht, "model": model, "tok": tok, "loras": loras, "n_layers": n_layers,
            "n_experts": n_experts, "enable_count": n, "manifest_sha": manifest_sha}


def fp32_adapters(ctx):
    """Amendment 2: the adapters train in fp32 over bf16 compute. In bf16 an AdamW step of lr size rounds away on most of
    A, so A - A0 would be a rounding mask rather than what training learned. The hybrid seam reads the four tensors off
    the module at every call and computes the delta in their dtype (batched._lora_delta_padded)."""
    torch = ctx["torch"]
    for _name, mod in ctx["loras"]:
        for k in LORA_KEYS:
            old = getattr(mod, k)
            setattr(mod, k, torch.nn.Parameter(old.detach().to(torch.float32), requires_grad=True))
        mod._delegate_ok = None


def init_adapters(ctx, seed: int):
    """The run's init, drawn here so the run defines it: A normal(0, std 1/r), B zero, module by module in model order."""
    torch = ctx["torch"]
    torch.manual_seed(seed)
    with torch.no_grad():
        for _name, mod in ctx["loras"]:
            torch.nn.init.normal_(mod.gate_up_lora_A, std=1.0 / mod.r)
            torch.nn.init.normal_(mod.down_lora_A, std=1.0 / mod.r)
            torch.nn.init.zeros_(mod.gate_up_lora_B)
            torch.nn.init.zeros_(mod.down_lora_B)
            mod._delegate_ok = None


def save_snapshot(ctx, path: Path, step: int, run: str) -> dict:
    """Every expert LoRA tensor, in fp32, keyed by its module's name in the model."""
    from safetensors.torch import save_file
    tensors = {}
    for name, mod in ctx["loras"]:
        for k in LORA_KEYS:
            tensors[f"{name}.{k}"] = getattr(mod, k).detach().float().cpu().contiguous()
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path), metadata={"lane": "SB", "run": run, "step": str(step), "dtype_trained":
                                            str(getattr(ctx["loras"][0][1], LORA_KEYS[0]).dtype)})
    return {"step": step, "file": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size,
            "tensors": len(tensors), "numel": sum(t.numel() for t in tensors.values())}


def train(args):
    import importlib.metadata as md

    spec = RUNS[args.run]
    snaps = sorted({int(x) for x in args.snap_at.split()})
    if not snaps or snaps[0] != 0 or snaps[-1] != args.steps:
        raise SystemExit(f"--snap-at {args.snap_at!r} must start at 0 and end at --steps {args.steps}")
    ctx = _load(args)
    torch = ctx["torch"]
    first, last = spec["rows"]
    if (last - first) < args.steps * BATCH:
        raise SystemExit(f"run {args.run} holds {last - first} rows; {args.steps} steps need {args.steps * BATCH}")
    ids, data = token_rows(args.data, ctx["tok"], first, args.steps * BATCH)
    fp32_adapters(ctx)
    init_adapters(ctx, spec["seed"])
    lora_ids = {id(getattr(m, k)) for _n, m in ctx["loras"] for k in LORA_KEYS}
    frozen = 0
    for _n, p in ctx["model"].named_parameters():          # only the expert LoRA tensors train (HTG's loop selected the
        if id(p) not in lora_ids and p.requires_grad:      # same set by name)
            p.requires_grad_(False)
            frozen += 1
    params = [p for _n, p in ctx["model"].named_parameters() if p.requires_grad]
    lora_numel = sum(getattr(m, k).numel() for _n, m in ctx["loras"] for k in LORA_KEYS)
    if {id(p) for p in params} != lora_ids or sum(p.numel() for p in params) != lora_numel:
        raise SystemExit("the trainable parameters are not exactly the expert LoRA tensors")
    snapdir = Path(args.snapdir)
    written = [save_snapshot(ctx, snapdir / f"{args.run}_s{0:04d}.safetensors", 0, args.run)]   # before any update
    model = ctx["model"]
    model.gradient_checkpointing_enable()
    model.train()
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    torch.cuda.reset_peak_memory_stats()
    losses, times, norms, lrs = [], [], [], []
    for step in range(1, args.steps + 1):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, args.steps)
        batch = ids[(step - 1) * BATCH: step * BATCH].to("cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(input_ids=batch, labels=batch)
        out.loss.backward()
        norms.append(float(torch.nn.utils.clip_grad_norm_(params, CLIP)))
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        losses.append(float(out.loss))
        lrs.append(opt.param_groups[0]["lr"])
        if not math.isfinite(losses[-1]):
            raise SystemExit(f"step {step}: the loss is not finite ({losses[-1]})")
        if step in snaps:
            written.append(save_snapshot(ctx, snapdir / f"{args.run}_s{step:04d}.safetensors", step, args.run))
            print(f"SB_SNAPSHOT {args.run} step {step} loss {losses[-1]:.4f}", flush=True)
    ts = sorted(times)
    stats = ctx["ht"].hybrid_train_stats(model)
    rec = {"schema": "sb-train/1", "run": args.run, "seed": spec["seed"], "steps": args.steps, "batch": BATCH,
           "seq": SEQ, "r": R, "alpha": ALPHA,
           "optimizer": {"name": "torch.optim.AdamW", "lr": LR, "lr_min": LR_MIN, "warmup": WARMUP,
                         "schedule": "linear warmup, then cosine to lr_min", "weight_decay": WD, "clip_norm": CLIP},
           "data": data, "snapshots": written, "losses": losses, "step_s": times, "grad_norms": norms, "lrs": lrs,
           "median_step_s": (ts[len(ts) // 2 - 1] + ts[len(ts) // 2]) / 2,
           "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
           "trainable_numel": lora_numel, "frozen_other_params": frozen, "adapter_dtype": str(getattr(ctx["loras"][0][1], LORA_KEYS[0]).dtype),
           "enable_count": ctx["enable_count"], "n_layers": ctx["n_layers"], "n_experts": ctx["n_experts"],
           "manifest_sha256": ctx["manifest_sha"], "gather": sorted({s["gather"] for s in stats}),
           "train_forward_calls": [s["train_forward_calls"] for s in stats],
           "gradient_checkpointing": "gradient_checkpointing_enable() with no arguments",
           "versions": {"torch": torch.__version__, "transformers": md.version("transformers"),
                        "experts4bit-qlora": md.version("experts4bit-qlora"),
                        "grouped-nf4-gemm": md.version("grouped-nf4-gemm"),
                        "e4b_sha": os.environ.get("E4B_SHA", "UNKNOWN"), "gnf4_sha": os.environ.get("GNF4_SHA", "UNKNOWN")},
           "gpu": torch.cuda.get_device_name()}
    Path(args.out).write_text(json.dumps(rec, indent=1) + "\n")
    Path(args.out).with_suffix(".snaps.tsv").write_text(
        "".join(f"{s['step']}\t{snapdir / s['file']}\t{s['sha256']}\n" for s in written))
    print("SB_TRAIN " + json.dumps({"run": args.run, "steps": args.steps, "snapshots": len(written),
                                    "first_loss": losses[0], "last_loss": losses[-1],
                                    "median_step_s": rec["median_step_s"]}), flush=True)


def _parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=sorted(RUNS), required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--snap-at", required=True, help="space-separated steps, from 0 to --steps")
    ap.add_argument("--snap", required=True, help="the model snapshot directory")
    ap.add_argument("--arena", required=True)
    ap.add_argument("--data", required=True, help="tp4_alpaca.py's pinned source file")
    ap.add_argument("--snapdir", required=True, help="where the adapter snapshots go (outside the driver's copy)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    return ap


def main():
    train(_parser().parse_args())


if __name__ == "__main__":
    main()
