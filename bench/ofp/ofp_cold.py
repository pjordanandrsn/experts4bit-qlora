#!/usr/bin/env python3
"""ofp_cold.py -- lane OFP question 3: what the first steps and first tokens cost on e4b's own offload paths, and how much
of it an expert-cache warm-up could remove.

The parent runs children in the order cold, warm, warm, cold. A cold child gets an empty Triton kernel cache
(``TRITON_CACHE_DIR``); a warm child gets one that an unread child has filled. ``train`` children time eight identical
layer-major steps from the load, then repeat the first step's drift guard alone, so its one-time cost is known. ``decode``
children turn on the offload decode stack with its expert cache and read one prompt four times: the process's first use, then
from EMPTY expert pools, from pools that prompt just filled (the most any warm-up could do), and from pools another prompt
filled (what a warm-up on other text does). Training keeps no expert cache: whole-layer staging copies each layer when it is
needed, so only ``decode`` can show a warm-up's saving. Writes ``cold.json``.

    python ofp_cold.py --model DIR --data data.json --outdir DIR [--smoke]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

T_IMPORT = time.perf_counter()
import ofp_common as C  # noqa: E402

ORDER = ("cold", "warm", "warm", "cold")
STEPS, NEW_TOKENS = 8, 48
PROMPT_TOKENS = 128


def train_child(a, out):
    from experts4bit_qlora.engines import layer_major as lm
    data, _ = C.read_rows(a.data, a.data_sha)
    t0 = time.perf_counter()
    tok, pad_id, model, handles = C.load_offloaded(a.model, a.smoke)
    C.B._sync()
    out["load_s"] = time.perf_counter() - t0
    rows = [C.P.encode(tok, ex) for ex in data]
    batches = [C.P.pad(mb, pad_id, "cpu" if a.smoke else "cuda") for mb in C.P.micro_batches(rows, 1)[0]]
    opt = C.optimizer([q for q in model.parameters() if q.requires_grad], a.smoke)
    out["steps"] = [C.step(model, batches, "lm1", handles, opt) for _ in range(a.steps)]
    lm._VERIFIED.discard(model)                         # the guard runs again: its cost alone, with every kernel compiled
    out["guard_step"] = C.step(model, batches, "lm1", handles, opt)


def decode(model, ids, n_new):
    """Greedy decode, one token a call; seconds for the prompt and for each new token, and the tokens."""
    import torch
    walls, toks = [], []
    with torch.no_grad():
        C.B._sync()
        t0 = time.perf_counter()
        o = model(input_ids=ids, use_cache=True)
        for _ in range(n_new):
            nxt = o.logits[:, -1:].argmax(-1)
            toks.append(int(nxt))
            C.B._sync()
            t1 = time.perf_counter()
            walls.append(t1 - t0)
            t0 = t1
            o = model(input_ids=nxt, past_key_values=o.past_key_values, use_cache=True)
        C.B._sync()
        walls.append(time.perf_counter() - t0)
    return {"prompt_s": walls[0], "token_s": walls[1:], "tokens": toks}


def decode_child(a, out):
    import torch
    from transformers import AutoTokenizer

    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.loader import load_moe_4bit_streaming
    data, _ = C.read_rows(a.data, a.data_sha)
    dev = "cpu" if a.smoke else "cuda"
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(a.model)
    model, _ = load_moe_4bit_streaming(a.model, dev, torch.float32 if a.smoke else torch.bfloat16, r=C.P.R, alpha=C.P.ALPHA, offload=True,
                                       pin=not a.smoke, quant_type="nf4")
    model.eval()
    C.B._sync()
    out["load_s"] = time.perf_counter() - t0
    handles = off.offload_handles(model)
    k = int(getattr(model.config, "num_experts_per_tok", 8))
    if a.smoke:                                         # speculative staging needs a CUDA stream; the rest runs anywhere
        off.enable_routed_staging(handles)
        out["stack"] = {"routed_staging": True, "expert_cache": True, "speculative_layers": 0}
    else:
        out["stack"] = off.enable_decode_stack(model, handles, fidelity="fast", k=k, expert_cache=True)
    stream = [t for ex in data for t in C.P.encode(tok, ex)[0]]
    n = a.prompt_tokens
    ids = [torch.tensor([stream[i * n:(i + 1) * n]], device=dev) for i in range(2)]
    out["runs"] = []
    for name, i, empty in (("first_use", 0, True), ("empty", 0, True), ("same_prompt", 0, False), ("other_fill", 1, False),
                           ("other_prompt", 0, False)):
        if empty:
            pools = off.enable_expert_cache(handles, top_k=k)       # new pools: nothing held
        h0 = pools.stats()[:2]
        r = decode(model, ids[i], a.new_tokens)
        h1 = pools.stats()[:2]
        out["runs"].append({"name": name, "hits": h1[0] - h0[0], "misses": h1[1] - h0[1], "resident": pools.resident, **r})


def child(a):
    out = {"kind": a.child, "label": a.label, "import_s": time.perf_counter() - T_IMPORT}
    {"train": train_child, "decode": decode_child}[a.child](a, out)
    out["versions"] = C.versions(a.revision)
    d = os.environ.get("TRITON_CACHE_DIR")
    out["triton_cache_files"] = sum(len(f) for _, _, f in os.walk(d)) if d else None
    C.dump(a.outdir, f"cold_{a.child}_{a.label}.json", out)
    return 0


def run_child(a, kind, label, cache):
    before = sum(len(f) for _, _, f in os.walk(cache))
    cmd = [sys.executable, os.path.abspath(__file__), "--child", kind, "--label", label, "--model", a.model, "--data", a.data,
           "--outdir", a.outdir, "--steps", str(a.steps), "--new-tokens", str(a.new_tokens), "--prompt-tokens",
           str(a.prompt_tokens)]
    cmd += (["--smoke"] if a.smoke else []) + (["--data-sha", a.data_sha] if a.data_sha else [])
    t0 = time.perf_counter()
    r = subprocess.run(cmd, env={**os.environ, "TRITON_CACHE_DIR": cache})
    if r.returncode:
        raise SystemExit(f"OFP REFUSED: child {kind} {label} rc {r.returncode}")
    with open(os.path.join(a.outdir, f"cold_{kind}_{label}.json")) as f:
        return {**json.load(f), "process_s": time.perf_counter() - t0, "cache_files_before": before}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--data-sha")
    p.add_argument("--outdir", required=True)
    p.add_argument("--revision")
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--new-tokens", type=int, default=NEW_TOKENS)
    p.add_argument("--prompt-tokens", type=int, default=PROMPT_TOKENS)
    p.add_argument("--kinds", nargs="+", default=["train", "decode"])
    p.add_argument("--child")
    p.add_argument("--label")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    bad = C.refuse_levers()
    if bad:
        raise SystemExit(f"OFP REFUSED: levers set: {bad}")
    if a.child:
        return child(a)
    out = {"script": "ofp_cold", "smoke": a.smoke, "order": list(ORDER), "children": []}
    for kind in a.kinds:
        warm = tempfile.mkdtemp(prefix="ofp_triton_warm_")
        try:
            out["children"].append({**run_child(a, kind, "fill", warm), "arm": "fill"})      # fills the warm cache; not read
            for i, arm in enumerate(ORDER):
                cache = warm if arm == "warm" else tempfile.mkdtemp(prefix="ofp_triton_cold_")
                try:
                    out["children"].append({**run_child(a, kind, f"{arm}{i}", cache), "arm": arm})
                finally:
                    if arm == "cold":
                        shutil.rmtree(cache, ignore_errors=True)
                C.dump(a.outdir, "cold.json", out)
        finally:
            shutil.rmtree(warm, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
