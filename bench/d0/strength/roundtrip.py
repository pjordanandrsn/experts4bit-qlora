# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Does what an adapter learned survive a merge into 4 bits? A tiny real mixture of experts, end to end, on a CPU.

One OLMoE of 2 layers and 8 experts learns a small language, is loaded in NF4 as ``train`` loads it, and trains an adapter on
new facts at several learning rates. Each adapter is saved and loaded again, and merged by ``merged_arena.write`` from both of
its sources. The distance is the mean KL of the next-token distributions to the live adapter's; the merged models run in fp32.

    PYTHONPATH=.:tests:<grouped-nf4-gemm>/kernel python bench/d0/strength/roundtrip.py --seed 0 --out roundtrip-seed0.json
"""
import argparse
import json
import math
import os
import tempfile
import warnings
from pathlib import Path

os.environ["E4B_ABSMAX_DQ"] = "0"                                  # fp32 scales: the trained base is the arena's, bit for bit

import nvme_bake_nf4 as nb
import test_merged_arena as T
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import OlmoeConfig, OlmoeForCausalLM

from experts4bit_qlora import load_moe_4bit_streaming
from experts4bit_qlora import merged_arena as MA
from experts4bit_qlora.lora import add_attention_lora
from experts4bit_qlora.trained_extra import read_adapter, save_adapter_files

VOCAB, LAYERS, EXPERTS, HIDDEN, INNER, SEQ, RANK, ALPHA = 128, 2, 8, 128, 64, 32, 8, 16
T.L, T.E, T.INTER, T.H, T.R, T.ALPHA = LAYERS, EXPERTS, INNER, HIDDEN, RANK, ALPHA
T.SHAPES = {"gate_up": (2 * INNER, HIDDEN), "down": (HIDDEN, INNER)}
KEYS = [(li, e, w) for li in range(LAYERS) for e in range(EXPERTS) for w in MA.WHICH]
ATTENTION = [(li, p) for li in range(LAYERS) for p in ("q_proj", "k_proj", "v_proj", "o_proj")]


class Data:
    """A random Markov language, and facts: four tokens that name one, then the four that answer."""

    def __init__(self, seed):
        self.g = torch.Generator().manual_seed(1000 + seed)
        self.p = torch.softmax(torch.randn(VOCAB, VOCAB, generator=self.g) * 2.5, -1)
        self.old, self.new = (torch.randint(2, VOCAB, (n, 8), generator=self.g) for n in (100, 30))

    def text(self, n):
        x = [torch.randint(2, VOCAB, (n,), generator=self.g)]
        for _ in range(SEQ - 1):
            x.append(torch.multinomial(self.p[x[-1]], 1, generator=self.g)[:, 0])
        return torch.stack(x, 1)

    def rows(self, facts, n):
        return facts[torch.randint(0, len(facts), (n * SEQ // 8,), generator=self.g)].view(n, SEQ)


def fit(model, params, lr, steps, batch, **kw):
    opt = torch.optim.AdamW(params, lr=lr, **kw)
    model.train()
    for _ in range(steps):
        ids = batch()
        loss = F.cross_entropy(model(input_ids=ids).logits[:, :-1].float().reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def scores(model, held, facts):
    logp = torch.log_softmax(model(input_ids=held).logits.float(), -1)
    x = facts.clone()
    for j in range(4, 8):
        x[:, j] = model(input_ids=x[:, :j]).logits[:, -1].argmax(-1)
    return logp, int((x[:, 4:] == facts[:, 4:]).all(1).sum())


def with_adapter(path):
    model = load_moe_4bit_streaming(str(path), "cpu", torch.bfloat16, RANK, ALPHA)[0]
    add_attention_lora(model, RANK, ALPHA, torch.float32)
    for name, p in model.named_parameters():
        p.requires_grad_("lora" in name)
        if "lora" in name:
            p.data = p.data.float()
    return model


def by_chance(q, absmax, d, g):
    """The other remedy: the old scales stay, and each weight moves to one of its two neighbours, right on average."""
    levels, _ = torch.sort(MA._code())
    s = absmax.repeat_interleave(64).view_as(q)
    v = torch.where(s > 0, (q + d) / s.clamp_min(1e-30), torch.zeros_like(q)).clamp(-1, 1).contiguous()
    hi = torch.searchsorted(levels, v).clamp(1, 15)
    p = (v - levels[hi - 1]) / (levels[hi] - levels[hi - 1])
    return torch.where(torch.rand(v.shape, generator=g) < p, levels[hi], levels[hi - 1]) * s


def size(d):
    return math.sqrt(sum(float(v.double().pow(2).sum()) for v in d.values()))


def kept(left, d):
    return sum(float((left[k].double() * d[k].double()).sum()) for k in d) / size(d) ** 2


def run(seed, rates, steps, tmp):
    data = Data(seed)
    torch.manual_seed(seed)
    cfg = OlmoeConfig(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=INNER, num_hidden_layers=LAYERS,
                      num_attention_heads=4, num_key_value_heads=4, num_experts=EXPERTS, num_experts_per_tok=2,
                      max_position_embeddings=64, pad_token_id=0, eos_token_id=1)
    model = OlmoeForCausalLM(cfg).float()
    fit(model, model.parameters(), 2e-3, 800, lambda: torch.cat([data.text(16), data.rows(data.old, 16)]))
    snap = tmp / "models--org--tiny-moe" / "snapshots" / T.REV
    model.to(torch.bfloat16).save_pretrained(snap)
    if not (snap / "model.safetensors.index.json").exists():
        with safe_open(str(snap / "model.safetensors"), "pt") as f:
            names = dict.fromkeys(f.keys(), "model.safetensors")
        (snap / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": names}))
    arena = str(tmp / "base.arena")
    nb.bake_nf4(str(snap), arena, quantize_fn=nb.default_quantize_expert(dev="cpu"), log=lambda *a, **k: None)
    stored = T._rows(arena)
    Q = {k: T._deq(stored, k) for k in KEYS}
    absmax = {k: torch.frombuffer(bytearray(stored[k][1]), dtype=torch.float32) for k in KEYS}
    W = {(li, p): getattr(model.model.layers[li].self_attn, p).weight.detach().float().clone() for li, p in ATTENTION}
    plain = OlmoeForCausalLM(cfg).float().eval()
    plain.load_state_dict({k: v.float() for k, v in model.state_dict().items()})
    held = torch.cat([data.rows(data.new, 32), data.text(32), data.rows(data.old, 16)])

    @torch.no_grad()
    def outputs(experts, attention):
        for (li, e, w), t in experts.items():
            getattr(plain.model.layers[li].mlp.experts, f"{w}_proj")[e].copy_(t)
        for (li, p), t in attention.items():
            getattr(plain.model.layers[li].self_attn, p).weight.copy_(t)
        return scores(plain, held, data.new)

    out = []
    for lr in rates:
        torch.manual_seed(seed + 7)
        q = with_adapter(snap)
        fit(q, [p for p in q.parameters() if p.requires_grad], lr, steps,
            lambda: torch.cat([data.rows(data.new, 12), data.text(4)]), weight_decay=0.0)
        live, _ = scores(q, held, data.new)
        lora = {k: v.detach().cpu().clone() for k, v in q.state_dict().items() if "lora" in k}
        file = tmp / f"{lr:g}" / "adapter_best.pt"
        file.parent.mkdir()
        save_adapter_files(q, lora, file)
        again = with_adapter(snap)
        again.load_state_dict(read_adapter(file)[0], strict=False)
        same = torch.equal(live, scores(again.eval(), held, data.new)[0])

        scale, d, da = ALPHA / RANK, {}, {}
        for li, e, w in KEYS:
            m = q.model.layers[li].mlp.experts
            d[li, e, w] = scale * getattr(m, f"{w}_lora_B")[e].detach() @ getattr(m, f"{w}_lora_A")[e].detach()
        for li, p in ATTENTION:
            m = getattr(q.model.layers[li].self_attn, p)
            da[li, p] = scale * m.lora_B.detach() @ m.lora_A.detach()
        experts = {k: v.contiguous() for k, v in lora.items() if k.endswith(tuple(f"{w}_lora_{x}" for w in MA.WHICH for x in "AB"))}
        folder = T._adapter(tmp, q, name=f"ad{lr:g}", alpha=ALPHA, tensors=experts)
        merged = {}
        for source in MA.SOURCES:
            path = str(tmp / f"{lr:g}-{source}.arena")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")                    # the writer's own warning about a light adapter
                MA.write(arena, folder, path, source=source, checkpoint=str(snap) if source == "checkpoint" else None,
                         log=lambda *a: None)
            rows = T._rows(path)
            merged[source] = {k: T._deq(rows, k) for k in KEYS}
        g = torch.Generator().manual_seed(99)
        merged["by chance"] = {k: by_chance(Q[k], absmax[k], d[k], g) for k in KEYS}
        X, A = {k: Q[k] + d[k] for k in KEYS}, {k: W[k] + da[k] for k in W}
        ref, recalled = outputs(X, A)
        bf16 = {k: v.to(torch.bfloat16).float() for k, v in A.items()}
        rec = {"seed": seed, "learning_rate": lr, "steps": steps, "expert_change_over_weight": size(d) / size(Q),
               "attention_change_over_weight": size(da) / size(W), "saved_and_loaded_is_identical": same,
               "facts_recalled_live": recalled, "arms": {}}
        arms = {"no adapter": (Q, W), "expert change left out": (Q, A), "experts merged, source=arena": (merged["arena"], A),
                "experts merged, source=checkpoint": (merged["checkpoint"], A), "experts merged by chance": (merged["by chance"], A),
                "attention merged into bf16": (X, bf16)}
        for name, (x, a) in arms.items():
            logp, n = outputs(x, a)
            rec["arms"][name] = {"kl": float((ref.exp() * (ref - logp)).sum(-1).mean()), "facts_recalled": n}
            if "experts merged" in name:
                rec["arms"][name]["kept"] = kept({k: x[k] - Q[k] for k in KEYS}, d)
            if a is bf16:
                rec["arms"][name]["kept"] = kept({k: bf16[k] - W[k] for k in W}, da)
        out.append(rec)
        print(json.dumps(rec), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rates", default="3e-6,1e-5,3e-5,6e-5,1e-4,3e-4")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as folder:
        result = run(args.seed, [float(x) for x in args.rates.split(",")], args.steps, Path(folder))
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
