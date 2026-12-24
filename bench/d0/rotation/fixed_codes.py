# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""How much of a trained change the block scales alone can hold: the 4-bit codes stay, and every block of 64 weights gets the scale that fits
base plus change best (least squares). Beside it, what today's merge keeps of the same experts. Reads only; CPU.

    python bench/d0/rotation/fixed_codes.py stacks.safetensors adapter.safetensors out.json
"""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "strength"))
import kept as K  # noqa: E402

LAYERS, EVERY, STRENGTHS = (0, 5, 10, 15), 4, (1.0, 0.5, 0.25, 0.1)


def main():
    torch.set_num_threads(2)
    base, ad = safe_open(sys.argv[1], "pt"), safe_open(sys.argv[2], "pt")
    fit, energy, today = 0.0, 0.0, {s: [0.0, 0.0] for s in STRENGTHS}
    for layer in LAYERS:
        for which, shape in K.SHAPES.items():
            packed, absmax = base.get_slice(f"{layer}.{which}_proj"), base.get_slice(f"{layer}.{which}_absmax")
            A, B = (ad.get_tensor(f"model.layers.{layer}.mlp.experts.{which}_lora_{x}").float() for x in "AB")
            for e in range(0, K.EXPERTS, EVERY):
                p, d = packed[e], (K.LORA_SCALE * (B[e] @ A[e])).view(shape).reshape(-1, K.BLOCK)
                c = K.LEVELS[K.RANK[torch.stack([(p >> 4).long(), (p & 15).long()], -1).view(-1, K.BLOCK)]]
                # the best scale is <base + d, c> / <c, c>, so what is left of d is c <d, c> / <c, c>: linear in d, the same share at any strength
                fit += float(((d * c).sum(1).double() ** 2 / (c * c).sum(1).double().clamp_min(1e-30)).sum())
                energy += float(d.double().pow(2).sum())
                for s in STRENGTHS:
                    r = K.one(p, absmax[e], s * d)
                    today[s][0] += r["dot"]
                    today[s][1] += r["dd"]
    doc = {"layers": LAYERS, "every_nth_expert": EVERY, "kept_by_scales_alone_at_any_strength": fit / energy,
           "kept_by_todays_merge": {str(s): a / b for s, (a, b) in today.items()}}
    Path(sys.argv[3]).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
