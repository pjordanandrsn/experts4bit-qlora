#!/usr/bin/env python3
"""rpf_tiny.py -- lane RPF's DRY fixture (bench/rpf/RPF-PREREG.md): the family's REAL configuration at its pinned revision
with ``num_hidden_layers`` cut to 2, random weights, and the family's own tokenizer, written in the released checkpoint's
on-disk layout (OLMoE: ``mlp.experts.{e}.{gate,up,down}_proj``; Mixtral: ``block_sparse_moe.experts.{e}.{w1,w3,w2}`` and
``block_sparse_moe.gate``), so the dry run drives the real loader with expert offload, enable_fast_train, the layer-major
step and the reducer at full width on a CUDA card at no cost. Never a reading.

The weights are drawn from one seeded generator (normal at the config's ``initializer_range``, norms at one): an expert
stack one expert's matrix at a time, everything else tensor by tensor, one shard per layer. The 2-layer Mixtral is about
6.3 GB in bf16; its peak is one layer's experts (about 2.8 GB) and their serialisation, never the whole model.

    python rpf_tiny.py --family {olmoe,mixtral} --out DIR/rpf-tiny-<family> [--source DIR]

``--source``: a directory holding the revision's config.json and tokenizer files (Mixtral's repository is gated); without
it they are fetched from the hub at the pinned revision.
"""
import argparse
import hashlib
import json
import os
import sys

FAMILIES = {
    "olmoe": ("allenai/OLMoE-1B-7B-0924-Instruct", "7f1c97f440f06ce36705e4f2b843edb5925f4498"),
    "mixtral": ("mistralai/Mixtral-8x7B-Instruct-v0.1", "eba92302a2861cdc0098cc54bc9f17cb2c47eb61"),
}
LAYERS = 2
NAME = "rpf-tiny-"


def disk_names(family, name, n_experts):
    """The released checkpoint's names for one in-memory tensor: [(disk name, slicer)], slicer(t) -> the disk tensor."""
    if name.endswith("mlp.experts.gate_up_proj"):
        base = name[: -len("mlp.experts.gate_up_proj")]
        keys = (("block_sparse_moe.experts.{e}.w1.weight", "block_sparse_moe.experts.{e}.w3.weight") if family == "mixtral"
                else ("mlp.experts.{e}.gate_proj.weight", "mlp.experts.{e}.up_proj.weight"))
        out = []
        for e in range(n_experts):
            out.append((base + keys[0].format(e=e), lambda t, e=e: t[e].chunk(2, dim=0)[0]))
            out.append((base + keys[1].format(e=e), lambda t, e=e: t[e].chunk(2, dim=0)[1]))
        return out
    if name.endswith("mlp.experts.down_proj"):
        base = name[: -len("mlp.experts.down_proj")]
        key = "block_sparse_moe.experts.{e}.w2.weight" if family == "mixtral" else "mlp.experts.{e}.down_proj.weight"
        return [(base + key.format(e=e), lambda t, e=e: t[e]) for e in range(n_experts)]
    if family == "mixtral" and name.endswith("mlp.gate.weight"):
        return [(name[: -len("mlp.gate.weight")] + "block_sparse_moe.gate.weight", lambda t: t)]
    return [(name, lambda t: t)]


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--family", required=True, choices=sorted(FAMILIES))
    p.add_argument("--out", required=True)
    p.add_argument("--source", help="a local directory with the revision's config.json and tokenizer files")
    a = p.parse_args(argv)
    if os.path.basename(a.out.rstrip("/")) != NAME + a.family:
        raise SystemExit(f"REFUSED: the fixture directory must be named {NAME}{a.family} (the reducer reads it by that name)")
    import torch
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    repo, rev = FAMILIES[a.family]
    src = a.source or repo
    kw = {} if a.source else {"revision": rev}
    cfg = AutoConfig.from_pretrained(src, **kw)
    tok = AutoTokenizer.from_pretrained(src, **kw)
    real_layers = cfg.num_hidden_layers
    cfg.num_hidden_layers = LAYERS
    with torch.device("meta"):
        shapes = [(n, tuple(t.shape)) for n, t in AutoModelForCausalLM.from_config(cfg).named_parameters()]
    std = float(cfg.initializer_range)
    g = torch.Generator().manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    shards = {}
    for name, shape in shapes:                       # named_parameters order: the embedding, the layers in order, the head
        shard = f"layer{name.split('.')[2]}" if name.startswith("model.layers.") else "rest"
        shards.setdefault(shard, []).append((name, shape))
    weight_map, h = {}, hashlib.sha256()
    for i, (shard, items) in enumerate(sorted(shards.items())):
        fname = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        out = {}
        for name, shape in items:
            if name.endswith("norm.weight"):
                out[name] = torch.ones(shape, dtype=torch.bfloat16)
            elif ".mlp.experts." in name:              # an expert stack: drawn one expert at a time, never whole
                names = disk_names(a.family, name, shape[0])
                per = len(names) // shape[0]           # 2 for gate_up (gate, up), 1 for down
                for e in range(shape[0]):
                    one = torch.randn(shape[1:], generator=g, dtype=torch.float32).mul_(std).to(torch.bfloat16)
                    for disk, cut in names[e * per:(e + 1) * per]:
                        out[disk] = cut(one.unsqueeze(0).expand(e + 1, *shape[1:])).contiguous().clone()
                    del one
            else:
                t = torch.randn(shape, generator=g, dtype=torch.float32).mul_(std).to(torch.bfloat16)
                for disk, cut in disk_names(a.family, name, shape[0]):
                    out[disk] = cut(t).contiguous().clone()
                del t
        save_file(out, os.path.join(a.out, fname), metadata={"format": "pt"})
        weight_map.update({k: fname for k in out})
        del out
        with open(os.path.join(a.out, fname), "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
    with open(os.path.join(a.out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=1)
    cfg.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print("RPF_TINY " + json.dumps({"family": a.family, "dir": a.out, "source": f"{repo}@{rev}", "layers": LAYERS,
                                     "real_layers": real_layers, "hidden": cfg.hidden_size, "vocab": len(tok),
                                     "tensors": len(weight_map), "weights_sha256": h.hexdigest()}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
