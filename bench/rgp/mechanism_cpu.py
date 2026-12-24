# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Which part of cross-micro-batch grouping moves the routes? A CPU census on a tiny bf16 MoE (issue #2286).

A MECHANISM check, not a measurement of a card: the counts below say which products CAN move a route, not how often.

The package's own step runs (``layer_major_step`` over ``enable_fast_train``'s fused training forward, NF4 experts under
``ExpertsLoRA``, e4b's reentrant checkpoint, grouped-nf4-gemm's own ``lora_delta_grouped`` when installed). Two things
are stand-ins, and both are declared in the output:

1. The frozen grouped product needs CUDA. Here it is a CPU decode (bitsandbytes) and one fp32 product per expert group.
2. On this CPU a bf16 product's row does not depend on how many rows share the call, so every arm would read zero
   ("native" below, run as a control). On a card the library picks its algorithm by shape. ``ShapeRule`` stands in for
   that: a product's reduction is cut into partial sums whose number and order are a fixed function of the product's
   SHAPE and a seed, each held in the product's own dtype ("fine": in fp32 instead, rounded once at the end). Same shape
   and operands, same bits, always. It can be limited to one family of products (router, adapter delta, frozen), which
   attributes the change.

Arms, all against A, all from the same weights and data:
  A   ``moe_group=1``: each micro-batch's own products (the reference), run twice
  B   ``moe_group=M``: router, frozen and adapter products on the group's rows
  C   the router per micro-batch, the expert module once on the group's rows (bench-only: ``c_unit`` below)
  D   ``route_group=M``: A's products, the routing read shared
  and each again with the fp32 router (E), against A with the fp32 router.
"""
import argparse
import collections
import contextlib
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
import types

import torch
import transformers as tr
from torch.utils._python_dispatch import TorchDispatchMode

N_LAYERS, E, TOP_K, VOCAB, M = 3, 20, 4, 97, 4          # E and R are no other dimension of the model: they name the router's
R = 6                                                   # and the expert adapters' products in the backward too
WIDTHS = (48, 64, 40, 56)                               # two rows each
FAMILIES = ("router", "delta", "frozen")
TAG = []                                                # the family of the product being run, innermost last


@contextlib.contextmanager
def tagged(name):
    TAG.append(name)
    try:
        yield
    finally:
        TAG.pop()


class ShapeRule(TorchDispatchMode):
    """Emulates a library that picks its algorithm by shape, for the product families in ``families`` (module docstring).
    Also logs every product of the router, the adapters and the frozen experts: (family, shapes, operand bytes)."""

    def __init__(self, seed, families, log, fine=False):
        super().__init__()
        self.seed, self.families, self.log, self.fine = seed, set(families), log, fine

    @staticmethod
    def family(name, a, b):
        dims = (*a.shape[-2:], *b.shape[-2:])
        if TAG:
            return TAG[-1]
        if name == "aten::bmm":
            return "delta" if R in dims else "other"
        return "router" if E in dims else "other"

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        name = func._schema.name
        if name not in ("aten::mm", "aten::bmm"):
            return func(*args, **(kwargs or {}))
        a, b = args[:2]
        fam = self.family(name, a, b)
        if fam != "other":
            self.log.append((fam, tuple(a.shape), tuple(b.shape), digest(a), digest(b)))
        if fam not in self.families:
            return func(*args, **(kwargs or {}))
        k = a.shape[-1]
        h = int.from_bytes(hashlib.sha256(repr((self.seed, tuple(a.shape), tuple(b.shape))).encode()).digest()[:8], "big")
        cuts = min(k, 1 + h % 7)
        order = torch.randperm(cuts, generator=torch.Generator().manual_seed(h % (2 ** 31))).tolist()
        edge = [k * i // cuts for i in range(cuts + 1)]
        out, own = None, torch.promote_types(a.dtype, b.dtype)
        for c in order:
            part = func(a[..., edge[c]:edge[c + 1]].float(), b[..., edge[c]:edge[c + 1], :].float())
            part = part if self.fine else part.to(own)
            out = part if out is None else out + part
        return out.to(own)


def digest(t):
    t = t.detach().contiguous().reshape(-1)                 # a dimension of one row keeps an odd stride: flatten it away
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"").hexdigest()[:16]


# ------------------------------------------------------------------------------------------- the frozen product --

def _decode(packed_e, absmax_e, n, k):
    import bitsandbytes.functional as F
    from bitsandbytes.functional import QuantState
    state = QuantState(absmax=absmax_e.reshape(-1).float(), shape=torch.Size((n, k)), blocksize=64, quant_type="nf4",
                       code=F.get_4bit_type("nf4", device=packed_e.device), dtype=torch.float32)
    return F.dequantize_4bit(packed_e.reshape(-1, 1), quant_state=state)


class FrozenCPU(torch.autograd.Function):
    """The frozen grouped product on a CPU: per expert group, the decoded expert and one fp32 product, bf16 out."""

    @staticmethod
    def forward(ctx, a_cat, packed, absmax, sizes, ids, weights_fn):
        ctx.args = (sizes, ids, weights_fn, packed.shape)
        return FrozenCPU.run(a_cat, packed, absmax, sizes, ids, True)

    @staticmethod
    def run(x, packed, absmax, sizes, ids, transpose):
        _, n, half = packed.shape
        out, row = [], 0
        with tagged("frozen"):
            for rows, e in zip(sizes, ids):
                w = _decode(packed[e], absmax[e], n, 2 * half)
                out.append(torch.mm(x[row:row + rows].float(), w.t() if transpose else w))
                row += rows
        return torch.cat(out).to(torch.bfloat16)

    @staticmethod
    def backward(ctx, g):
        sizes, ids, weights_fn, _ = ctx.args
        packed, absmax = weights_fn()
        return (FrozenCPU.run(g, packed, absmax, sizes, ids, False),) + (None,) * 5


def install_kernel():
    """grouped-nf4-gemm's own module with its frozen product replaced; without the package, a per-expert delta loop. The
    fused paths that need a card (attention, norm, loss) are set off. Called by a CPU process only: importing this file for
    :func:`c_unit` changes nothing."""
    for v in ("E4B_CHUNKED_LM_LOSS", "E4B_FUSED_ROPE", "E4B_FUSED_RMSNORM", "E4B_TRAIN_FUSE_QKV"):
        os.environ.setdefault(v, "0")
    def gemm(a_cat, packed, absmax, sizes, expert_ids, weights_fn=None, **_):
        return FrozenCPU.apply(a_cat, packed, absmax, sizes, expert_ids, weights_fn)
    try:
        import nf4_qlora as q
        q.gemm_4bit_grouped_train = gemm
        import importlib.metadata as md
        return f"grouped-nf4-gemm {md.version('grouped-nf4-gemm')} lora_delta_grouped"
    except ImportError:
        q = types.ModuleType("nf4_qlora")

        def fused_grouped_lora(a_cat, packed, absmax, sizes, ids, A=None, B=None, weights_fn=None, scaling=1.0, **_):
            out, parts, row = gemm(a_cat, packed, absmax, sizes, ids, weights_fn), [], 0
            for rows, e in zip(sizes, ids):
                parts.append(torch.bmm(torch.bmm(a_cat[row:row + rows][None].to(A.dtype), A[e].t()[None]), B[e].t()[None])[0])
                row += rows
            return out + (torch.cat(parts) * scaling).to(out.dtype)
        q.fused_grouped_lora = fused_grouped_lora
        sys.modules["nf4_qlora"] = q
        return "a per-expert loop (grouped-nf4-gemm is not installed)"


# ------------------------------------------------------------------------------------------------------ the arms --

def c_unit(layer, i, calls, child, *hs):
    """Arm C's checkpoint unit in ``_xmb_unit``'s place: each micro-batch's layer with its experts deferred (so its router
    runs on its own rows), then the expert module ONCE over the group's rows, split back."""
    from experts4bit_qlora.engines import layer_major as lm
    block = layer._modules[child]
    name, stub = lm._moe_child(block), lm._DeferredExperts()
    experts, saved = block._modules[name], layer.gradient_checkpointing
    block._modules[name], layer.gradient_checkpointing = stub, False
    try:
        mids = [call(layer, i, h) for call, h in zip(calls, hs)]
    finally:
        block._modules[name], layer.gradient_checkpointing = experts, saved
    out = experts(*(torch.cat(t) for t in zip(*stub.calls)))
    return tuple(m + o.view(m.shape) for m, o in zip(mids, out.split([c[0].shape[0] for c in stub.calls])))


def checkpoint_dir(d):
    from safetensors.torch import save_file
    torch.manual_seed(0)
    model = tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        hidden_size=128, intermediate_size=256, moe_intermediate_size=64, num_hidden_layers=N_LAYERS, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, num_experts=E, num_experts_per_tok=TOP_K, vocab_size=VOCAB, decoder_sparse_step=1,
        mlp_only_layers=[], max_position_embeddings=128, norm_topk_prob=True))
    new = {}
    for key, v in model.state_dict().items():
        if key.endswith("experts.gate_up_proj"):
            for e in range(E):
                new[f"{key[:-12]}{e}.gate_proj.weight"], new[f"{key[:-12]}{e}.up_proj.weight"] = v[e].chunk(2, dim=0)
        elif key.endswith("experts.down_proj"):
            for e in range(E):
                new[f"{key[:-9]}{e}.down_proj.weight"] = v[e]
        else:
            new[key] = v
    new = {k: v.to(torch.bfloat16).contiguous().clone() for k, v in new.items()}
    save_file(new, os.path.join(d, "model.safetensors"))
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": dict.fromkeys(new, "model.safetensors")}, f)
    model.config.save_pretrained(d)


def load(path):
    from experts4bit_qlora import load_moe_4bit_streaming
    from experts4bit_qlora.engines import fast
    torch.manual_seed(0)
    with contextlib.redirect_stdout(sys.stderr):
        model, _ = load_moe_4bit_streaming(path, "cpu", torch.bfloat16, r=R, alpha=2 * R, offload=False, pin=False, quant_type="nf4")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    assert fast.enable_fast_train(model) == N_LAYERS
    return model


def batches():
    g = torch.Generator().manual_seed(3)
    out = []
    for w in WIDTHS:
        ids = torch.randint(1, VOCAB, (2, w), generator=g)
        out.append({"input_ids": ids, "labels": ids.clone(), "attention_mask": torch.ones_like(ids)})
    return out


def run(path, arm, rule, steps, lr=5e-3):
    """One arm from the same start: per step the routes of every layer (and the bytes each router read), the losses, the
    gradients and the adapters after the update. ``rule``: ``(seed, families, fine)`` or None for the CPU's own products."""
    from experts4bit_qlora.engines import fast, fp32_router
    from experts4bit_qlora.engines import layer_major as lm
    model, data = load(path), batches()
    fp32 = arm.endswith("e")
    if fp32:
        fp32_router.enable_fp32_router(model)
    params = [p for p in model.parameters() if p.requires_grad]
    b_all = [p for n, p in model.named_parameters() if "lora_B" in n]
    assert all(p.abs().sum() == 0 for p in b_all)                # the adapters start at zero, as a run does
    opt = torch.optim.AdamW(params, lr=lr)
    rec, reads, log, on = collections.defaultdict(list), [0], [], [False]
    for la, layer in enumerate(model.model.layers):
        def hook(mod, args, out, la=la):
            if on[0] and not torch.is_grad_enabled():            # the checkpoint's first run: the forward
                rec[la].append((args[0].detach().reshape(-1, args[0].shape[-1]).clone(), out[2].detach().clone()))
        layer.mlp.gate.register_forward_hook(hook)
    real_read, real_unit = fast._group_by_expert, lm._xmb_unit

    def read(flat, n):
        reads[0] += on[0]
        return real_read(flat, n)
    fast._group_by_expert = read
    if arm[0] == "C":
        lm._xmb_unit = c_unit
    kw = {"A": {}, "B": {"moe_group": M}, "C": {"moe_group": M}, "D": {"route_group": M}}[arm[0]]
    out = []
    try:
        import warnings
        with ShapeRule(rule[0], rule[1], log, rule[2]) if rule else ShapeRule(0, (), log):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")                  # B's gross check may warn; the census reports the numbers
                lm.layer_major_step(model, data, [1.0 / M] * M, **kw)            # the first step's guards, not counted
            for _ in range(steps):
                model.zero_grad(set_to_none=True)
                rec.clear(), log.clear()
                reads[0], on[0] = 0, True
                losses = lm.layer_major_step(model, data, [1.0 / M] * M, **kw)
                on[0] = False
                grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
                opt.step()
                out.append({"rows": {la: torch.cat([r for r, _ in v]) for la, v in rec.items()},
                            "routes": {la: torch.cat([x for _, x in v]).sort(-1).values for la, v in rec.items()},
                            "losses": [float(x) for x in losses], "grads": grads, "reads": reads[0], "products": list(log),
                            "adapters": digest(torch.cat([p.detach().reshape(-1).to(torch.float32) for p in params]))})
    finally:
        fast._group_by_expert, lm._xmb_unit = real_read, real_unit
    return out


def against(ref, got):
    """Per step: decisions (token, layer) whose expert SET changed, the slots changed, and how many of those decisions
    read a row that is still the reference's bytes (their own product moved them, not an upstream change)."""
    res = []
    for a, b in zip(ref, got):
        dec = slots = own = 0
        for la in a["routes"]:
            ra, rb = a["routes"][la], b["routes"][la]
            assert ra.shape == rb.shape == (sum(2 * w for w in WIDTHS), TOP_K)
            missing = (~(ra[:, :, None] == rb[:, None, :]).any(-1)).sum(-1)
            same_row = (a["rows"][la].view(torch.int16) == b["rows"][la].view(torch.int16)).all(-1)
            dec += int((missing > 0).sum())
            slots += int(missing.sum())
            own += int(((missing > 0) & same_row).sum())
        res.append({"decisions": dec, "slots": slots, "own": own,
                    "losses_equal": a["losses"] == b["losses"], "max_loss_gap": max(abs(x - y) for x, y in zip(a["losses"], b["losses"])),
                    "grads_equal": all(torch.equal(a["grads"][n], b["grads"][n]) for n in a["grads"]),
                    "grads_differ": {k: sum(k in n and not torch.equal(a["grads"][n], b["grads"][n]) for n in a["grads"])
                                     for k in ("lora_A", "lora_B")},
                    "adapters_equal": a["adapters"] == b["adapters"],
                    "products_equal": all([p for p in a["products"] if p[0] == f] == [p for p in b["products"] if p[0] == f]
                                          for f in FAMILIES)})
    return res


def cell_job(job):
    """One reference and the arms read against it, under one rule: a process of its own."""
    path, label, suffix, seed, arms, steps = job
    torch.set_num_threads(1)
    install_kernel()
    rule = None if label == "native" else (seed, FAMILIES if label in ("all", "fine") else (label,), label == "fine")
    ref = run(path, "A" + suffix, rule, steps)
    out = {}
    for arm in arms:                                                       # A again is the self-check
        got = run(path, arm + suffix, rule, steps)
        out[arm] = (against(ref, got), got[0]["reads"])
    return label, suffix, seed, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3, help="shape rules tried per cell")
    ap.add_argument("--jobs", type=int, default=2, help="processes, one thread each")
    ap.add_argument("--out", default="-")
    a = ap.parse_args()
    t0 = time.time()
    delta = install_kernel()
    decisions = N_LAYERS * sum(2 * w for w in WIDTHS)
    rep = {"what": "mechanism check on a CPU; the shape rule is an emulation, so no count is a card's rate",
           "torch": torch.__version__, "transformers": tr.__version__, "machine": platform.machine(), "adapter_delta": delta,
           "frozen_product": "CPU stand-in", "decisions_per_step": decisions, "slots_per_step": decisions * TOP_K,
           "steps": a.steps, "shape_rules": a.seeds, "cells": []}
    with tempfile.TemporaryDirectory() as d:
        checkpoint_dir(d)
        jobs = [(d, "native", sfx, 0, "ABCD", a.steps) for sfx in ("", "e")]
        jobs += [(d, "all", sfx, seed, "ABCD", a.steps) for sfx in ("", "e") for seed in range(a.seeds)]
        jobs += [(d, f, "", seed, "BC", a.steps) for f in (*FAMILIES, "fine") for seed in range(a.seeds)]
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.jobs) as pool:
            done = pool.map(cell_job, jobs, chunksize=1)
    cells = collections.OrderedDict()
    for label, sfx, _, out in done:
        for arm, (steps, reads) in out.items():
            c = cells.setdefault((label, sfx, arm), {"rule": label, "router": "fp32" if sfx else "bf16", "arm": arm,
                                                     "host_reads_per_step": reads, "runs": []})
            c["runs"].append(steps)
    for c in cells.values():
        runs = c.pop("runs")
        for k in ("decisions", "slots", "own"):
            c[k + "_by_step"] = [[s[k] for s in r] for r in runs]
        c["max_loss_gap"] = max(s["max_loss_gap"] for r in runs for s in r)
        c["step0_losses_equal"] = [r[0]["losses_equal"] for r in runs]      # the first step, before any update: what differs there
        c["step0_grads_differ"] = [r[0]["grads_differ"] for r in runs]      # is the cause of everything after it
        for k in ("losses_equal", "grads_equal", "adapters_equal", "products_equal"):
            c[k] = all(s[k] for r in runs for s in r)
        rep["cells"].append(c)
        print(f"{c['rule']:7s} {c['router']} {c['arm']} reads {c['host_reads_per_step']:3d} decisions {c['decisions_by_step']} own "
              f"{c['own_by_step']} loss= {c['losses_equal']} grad= {c['grads_equal']} adapters= {c['adapters_equal']} "
              f"products= {c['products_equal']}", file=sys.stderr)
    rep["seconds"] = round(time.time() - t0, 1)
    text = json.dumps(rep, indent=1)
    if a.out == "-":
        print(text)
    else:
        with open(a.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
