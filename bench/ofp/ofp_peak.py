#!/usr/bin/env python3
"""ofp_peak.py -- lane OFP question 2: the shipped memory estimate against the measured peak of offloaded training steps.

Packed micro-batches of two rows, 256 to 2,048 tokens a row (512 to 4,096 a micro-batch), four micro-batches a step, for the
stock loop and for layer-major at ``moe_group`` 1 and 4. The estimate is computed before the step it is compared with.
Lengths ascend, so an out-of-memory error costs only the lengths above it; it is recorded and the
run ends there (the offload state after one is not trusted).
Two estimates are written beside the shipped one, neither of them package code: ``terms`` adds what layer-major holds and
the estimate does not price (the other micro-batches' layer inputs, a second resident layer); ``group`` prices the step as
one micro-batch of ``moe_group`` times the tokens, plus the terms (never below ``terms``). Writes ``peak.json``.

    python ofp_peak.py --model DIR --data data.json --outdir DIR [--smoke]
    python -c "import ofp_peak; ofp_peak.check(DIR)"        # the registered estimates alone, from DIR/config.json: no weights
"""
import argparse
import json

import ofp_common as C
from ofp_reduce import P_TOKENS, frozen

ROW_TOKENS = (256, 512, 1024, 2048)
PEAK_ARMS = ("stock_full", "stock_exact", "lm1", "lm4")
_ESTIMATES = {}


def predict(topology, tokens, arm, accum=C.P.ACCUM, cc=None, torch_version=None, smoke=False):
    """The three estimates for one step of ``arm`` at ``tokens`` a micro-batch, in bytes on the device."""
    from experts4bit_qlora.recipe import QLoRASetup, estimate_qlora_footprint
    setup = QLoRASetup(r=C.P.R, alpha=C.P.ALPHA, adapter_dtype="fp32" if smoke else "bf16", train_attention=False,
                       expert_residency="host", pin=not smoke)

    def est(t):                                         # one estimate builds every stack on meta: seconds on a 48-layer model
        key = (id(topology), t, cc, torch_version, smoke)
        if key in _ESTIMATES:
            return _ESTIMATES[key]
        f = estimate_qlora_footprint(topology, setup, tokens_per_microbatch=t, optimizer="adamw" if smoke else "adamw_8bit",
                                     compute_capability=cc, torch_version=torch_version if cc else None)
        if f.refusals:
            raise SystemExit(f"OFP REFUSED: the estimator refused the setup: {f.refusals}")
        _ESTIMATES[key] = f
        return f
    loop, group, _ = C.ARMS[arm]
    group = min(group, accum)
    shipped = est(tokens)
    layer = next(i.bytes for i in shipped.items if i.name == "frozen expert stacks, one layer staged")
    inputs = topology.n_layers * topology.hidden_size * 2 * tokens          # one micro-batch's saved layer inputs, bf16
    if loop == "stock":
        return {"shipped": shipped.device_bytes, "terms": shipped.device_bytes, "group": shipped.device_bytes}
    terms = shipped.device_bytes + (accum - 1) * inputs + layer
    # the loss is still taken a micro-batch at a time, so the grouped price never goes below ``terms``
    grouped = est(group * tokens).device_bytes + (accum - group) * inputs + layer
    return {"shipped": shipped.device_bytes, "terms": terms, "group": max(terms, grouped)}


def off_table(topology, cc, torch_version):
    """The registered cells, the exact-row ones included, whose estimates this install does not compute, with the difference in bytes."""
    out = {}
    for tokens in P_TOKENS:
        for arm in PEAK_ARMS:
            got, want = predict(topology, tokens, arm, cc=cc, torch_version=torch_version), frozen(arm, tokens)
            if got != want:
                out[f"{arm}@{tokens}"] = {k: got[k] - v for k, v in want.items() if got[k] != v}
    return out


def check(model_dir):
    """Refuse, before the weights are fetched, an install that prices this model otherwise than the plan's table: part P would be
    unread. It is ``main``'s own estimate, for the card and the torch it runs on, from the model's config alone."""
    import torch
    from transformers import AutoConfig

    from experts4bit_qlora.arch.topology import describe_moe
    wrong = off_table(describe_moe(AutoConfig.from_pretrained(model_dir)), tuple(torch.cuda.get_device_capability(0)), torch.__version__)
    if wrong:
        raise SystemExit(f"OFP REFUSED: {len(wrong)} of {len(P_TOKENS) * len(PEAK_ARMS)} cells off the registered estimates, bytes: {json.dumps(wrong)}")
    print(f"OFP_ESTIMATES as registered, {len(P_TOKENS) * len(PEAK_ARMS)} cells", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--data-sha")
    p.add_argument("--outdir", required=True)
    p.add_argument("--revision")
    p.add_argument("--rows", type=int, nargs="+", default=list(ROW_TOKENS))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    bad = C.refuse_levers()
    if bad:
        raise SystemExit(f"OFP REFUSED: levers set: {bad}")
    import torch
    from transformers import AutoConfig

    from experts4bit_qlora.arch.topology import describe_moe
    data, sha = C.read_rows(a.data, a.data_sha)
    topo = describe_moe(AutoConfig.from_pretrained(a.model))
    cc = None if a.smoke else tuple(torch.cuda.get_device_capability(0))
    tok, pad_id, model, handles = C.load_offloaded(a.model, a.smoke)
    dev = "cpu" if a.smoke else "cuda"
    enc = [C.P.encode(tok, ex) for ex in data]
    params = [q for q in model.parameters() if q.requires_grad]
    opt = C.optimizer(params, a.smoke)
    arms, missing = C.arms_here(PEAK_ARMS)
    out = {"script": "ofp_peak", "smoke": a.smoke, "versions": C.versions(a.revision), "data_sha256": sha, "cells": [],
           "unavailable": missing, "device_total": None if a.smoke else torch.cuda.get_device_properties(0).total_memory}
    first = [C.P.pad(mb, pad_id, dev) for mb in C.packed(enc, min(a.rows), C.P.ACCUM)]
    for arm in arms:                        # the optimizer's state, both guards and every lazy workspace, before any cell
        C.step(model, first, arm, handles, opt)
    dead = False
    for row in sorted(a.rows):
        mbs = C.packed(enc, row, C.P.ACCUM)
        batches = [C.P.pad(mb, pad_id, dev) for mb in mbs]
        tokens = max(C.tokens_of(mbs))
        for arm in arms:
            cell = {"arm": arm, "row_tokens": row, "tokens": tokens,
                    "estimate": predict(topo, tokens, arm, cc=cc, torch_version=torch.__version__, smoke=a.smoke)}
            if dead:
                cell["skipped"] = "after an out-of-memory error"
            else:
                try:
                    for h in handles:
                        h.evict()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    cell["measured"] = C.step(model, batches, arm, handles, opt)
                    cell["binding"] = C.binding_error(cell["measured"], not a.smoke)
                except torch.cuda.OutOfMemoryError as e:
                    cell["oom"] = str(e)[:2000]        # whole: what PyTorch held is said near its end
                    dead = True
            out["cells"].append(cell)
            print("OFP_PEAK " + json.dumps({"arm": arm, "tokens": tokens, "est": cell["estimate"]["shipped"],
                                            "peak": (cell.get("measured") or {}).get("peak_requested"), "oom": "oom" in cell}),
                  flush=True)
            C.dump(a.outdir, "peak.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
