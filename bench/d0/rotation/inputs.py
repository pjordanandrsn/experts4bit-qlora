# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Real inputs of one MoE layer: what OLMoE-1B-7B-0924 feeds its layer L on WikiText-2, and where its router sends them. CPU, fp32,
one layer in memory at a time.

    python bench/d0/rotation/inputs.py <folder of OLMoE-1B-7B-0924> <folder of wikitext-2-raw-v1's parquet files> 8 inputs-8.pt
"""
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.olmoe.modeling_olmoe import OlmoeDecoderLayer, OlmoeRotaryEmbedding

SIZE, SEQUENCES = 512, {"fit": ("train", 24), "held": ("validation", 8)}


def tensors(model, index, prefix):
    out = {}
    for f in sorted({v for k, v in index.items() if k.startswith(prefix)}):
        with safe_open(model / f, "pt") as h:
            out.update({k[len(prefix):]: h.get_tensor(k).float() for k in h.keys() if k.startswith(prefix)})
    return out


def stacked(sd, experts):
    """The checkpoint's one tensor per expert, as the stacks that newer transformers releases hold."""
    parts = {p: torch.stack([sd.pop(f"mlp.experts.{e}.{p}_proj.weight") for e in range(experts)]) for p in ("gate", "up", "down")}
    return {**sd, "mlp.experts.gate_up_proj": torch.cat([parts["gate"], parts["up"]], 1), "mlp.experts.down_proj": parts["down"]}


def main():
    model, text, last, out = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    cfg = AutoConfig.from_pretrained(model)
    cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(model)
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    table = tensors(model, index, "model.embed_tokens.")["weight"]
    h = {}
    for name, (split, n) in SEQUENCES.items():
        lines = pq.read_table(next(text.glob(f"{split}-*.parquet")))["text"].to_pylist()[:6000]
        h[name] = table[tok("".join(lines), return_tensors="pt").input_ids[0][: n * SIZE].view(n, SIZE)]
    where = torch.arange(SIZE)[None]
    angles = OlmoeRotaryEmbedding(cfg)(h["fit"][:1], where)
    for li in range(last + 1):
        with torch.device("meta"):
            layer = OlmoeDecoderLayer(cfg, li)
        sd = tensors(model, index, f"model.layers.{li}.")
        layer.load_state_dict(stacked(sd, cfg.num_experts) if hasattr(layer.mlp.experts, "gate_up_proj") else sd, assign=True)
        layer.eval()
        for name in h:
            done = []
            for c in h[name].split(4):
                if li < last:
                    y = layer(c, attention_mask=None, position_ids=where.expand(len(c), -1), position_embeddings=angles)
                    done.append(y[0] if isinstance(y, tuple) else y)
                else:
                    a = layer.self_attn(hidden_states=layer.input_layernorm(c), attention_mask=None, position_embeddings=angles)[0]
                    done.append(layer.post_attention_layernorm(c + a))
            h[name] = torch.cat(done)
        print("layer", li, flush=True)
    for name, x in h.items():
        x = x.reshape(-1, cfg.hidden_size)
        w, i = torch.softmax(x @ layer.mlp.gate.weight.T, -1).topk(cfg.num_experts_per_tok, -1)
        h[name] = {"x": x, "w": w / w.sum(-1, keepdim=True) if cfg.norm_topk_prob else w, "i": i}
    torch.save(h, out)


if __name__ == "__main__":
    main()
