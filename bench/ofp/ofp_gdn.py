#!/usr/bin/env python3
"""ofp_gdn.py -- lane OFP question 4 (#2244): the share of Qwen3.6's time in its linear-attention layers, and in the gated
norm a fused "norm + quantize" kernel would replace.

A resident NF4 model on e4b's fused inference path. Each decoder layer's mixer, its MoE block, and inside a Gated DeltaNet
its gated norm and output projection are bracketed by device events (forward hooks); the same forward is also timed with no
hooks, so the events' own cost is known. ``quantized_in_mixer`` counts the linear-attention projections that quantize their
input: it is what #2244's first question asks. Writes ``gdn.json``.

    python ofp_gdn.py --model DIR --outdir DIR [--smoke]
"""
import argparse
import collections
import json
import statistics
import time

import ofp_common as C


def spans(model):
    """``(name, module)`` for each timed region. ``norm`` and ``out_proj`` lie inside ``linear_mixer``."""
    for ly in model.model.layers:
        lin = getattr(ly, "linear_attn", None)
        if lin is not None:
            yield "linear_mixer", lin
            yield "gated_norm", lin.norm
            yield "out_proj", lin.out_proj
        else:
            yield "full_attention", ly.self_attn
        yield "moe_block", ly.mlp


class Timer:
    def __init__(self, model):
        import torch
        self.cuda, self.rec, self.open = torch.cuda.is_available(), [], {}
        self.hooks = []
        for name, m in spans(model):
            self.hooks.append(m.register_forward_pre_hook(lambda mod, args, n=name: self._start(mod)))
            self.hooks.append(m.register_forward_hook(lambda mod, args, out, n=name: self._stop(mod, n)))

    def _mark(self):
        if not self.cuda:
            return time.perf_counter()
        import torch
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def _start(self, mod):
        self.open[id(mod)] = self._mark()

    def _stop(self, mod, name):
        self.rec.append((name, self.open.pop(id(mod)), self._mark()))

    def take(self):
        C.B._sync()
        out = collections.Counter()
        for n, s, e in self.rec:
            out[n] += s.elapsed_time(e) / 1e3 if self.cuda else e - s
        self.rec = []
        return dict(out)

    def close(self):
        for h in self.hooks:
            h.remove()


def census(model):
    """Classes of the leaf modules inside every linear-attention mixer, and how many of them quantize their input."""
    import torch.nn as nn
    kinds, quant = collections.Counter(), 0
    for name, m in spans(model):
        if name == "linear_mixer":
            for n, c in m.named_children():
                kinds[f"{n}:{type(c).__name__}"] += 1
                quant += type(c) is not nn.Linear and "Int" in type(c).__name__
    return dict(kinds), quant


def read(model, ids, n_new, timer=None):
    """Prefill, then ``n_new`` decode steps of a fixed token: walls, and the regions' seconds when ``timer`` is given."""
    import torch
    out = {}
    with torch.no_grad():
        C.B._sync()
        t0 = time.perf_counter()
        o = model(input_ids=ids, use_cache=True)
        C.B._sync()
        out["prefill_s"] = time.perf_counter() - t0
        if timer:
            out["prefill"] = timer.take()
        nxt = ids[:, -1:]
        t0 = time.perf_counter()
        for _ in range(n_new):
            o = model(input_ids=nxt, past_key_values=o.past_key_values, use_cache=True)
        C.B._sync()
        out["decode_s"] = (time.perf_counter() - t0) / n_new
        if timer:
            out["decode"] = {k: v / n_new for k, v in timer.take().items()}
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--revision")
    p.add_argument("--rows", type=int, nargs="+", default=[1, 8])
    p.add_argument("--prompt-tokens", type=int, default=1024)
    p.add_argument("--new-tokens", type=int, default=32)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    bad = C.refuse_levers()
    if bad:
        raise SystemExit(f"OFP REFUSED: levers set: {bad}")
    import torch

    from experts4bit_qlora.loader import load_moe_4bit_streaming
    dev = "cpu" if a.smoke else "cuda"
    model, _ = load_moe_4bit_streaming(a.model, dev, torch.float32 if a.smoke else torch.bfloat16, r=C.P.R, alpha=C.P.ALPHA, quant_type="nf4")
    model.eval()
    n_fast = 0
    if not a.smoke:
        from experts4bit_qlora.engines.fast import enable_fast
        n_fast = enable_fast(model)
    kinds, quant = census(model)
    out = {"script": "ofp_gdn", "smoke": a.smoke, "versions": C.versions(a.revision), "n_fast": n_fast, "mixer_children": kinds,
           "quantized_in_mixer": quant, "cells": []}
    gen = torch.Generator().manual_seed(C.P.SEED)
    for rows in a.rows:
        ids = torch.randint(5, int(model.config.vocab_size) - 1, (rows, a.prompt_tokens), generator=gen).to(dev)
        read(model, ids, a.new_tokens)                                      # compile and allocate, unread
        plain, timed = [], []
        for _ in range(a.reps):
            plain.append(read(model, ids, a.new_tokens))
            t = Timer(model)
            try:
                timed.append(read(model, ids, a.new_tokens, t))
            finally:
                t.close()
        cell = {"rows": rows, "prompt_tokens": a.prompt_tokens, "plain": plain, "timed": timed}
        for ph in ("prefill", "decode"):
            wall = statistics.median(x[f"{ph}_s"] for x in timed)
            cell[f"{ph}_share"] = {k: statistics.median(x[ph][k] for x in timed) / wall for k in timed[0][ph]}
            cell[f"{ph}_hook_cost"] = wall / statistics.median(x[f"{ph}_s"] for x in plain)
        out["cells"].append(cell)
        print("OFP_GDN " + json.dumps({k: v for k, v in cell.items() if k not in ("plain", "timed")}), flush=True)
    C.dump(a.outdir, "gdn.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
