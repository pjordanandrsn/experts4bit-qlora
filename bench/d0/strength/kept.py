# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""How much of a real adapter's expert change is left after a merge into its own stored NF4 weights. Reads only; CPU.

For every weight: is the change smaller than half the step to the next NF4 level (so that rounding undoes it), and what is
left of the change after the merge rounds to the nearest level with new scales, as ``merged_arena.write`` does. ``kept`` is
D0's rho: sum<left, change> / sum|change|^2. ``--scale`` makes the same change weaker.

    python bench/d0/strength/kept.py --base stacks.safetensors --adapter adapter.safetensors --out kept.json
"""
import argparse
import hashlib
import json
import math

import torch
from bitsandbytes import functional as BF
from safetensors import safe_open

SHAPES = {"gate_up": (2048, 2048), "down": (2048, 1024)}          # OLMoE-1B-7B: [2 * intermediate, hidden], [hidden, intermediate]
LAYERS, EXPERTS, BLOCK, LORA_SCALE = 16, 64, 64, 2.0               # alpha 16 / rank 8, as the adapter's manifest records

code = BF.get_4bit_type("nf4", device="cpu").float()
LEVELS, order = torch.sort(code)
RANK = torch.empty(16, dtype=torch.long)
RANK[order] = torch.arange(16)
MID = (LEVELS[1:] + LEVELS[:-1]) / 2
# from each level to the border where rounding moves on; the outermost level has none outward: the block's scale grows instead
UP = torch.cat([MID - LEVELS[:-1], torch.zeros(1)])
DOWN = torch.cat([torch.zeros(1), LEVELS[1:] - MID])


def one(packed, absmax, change):
    """The sums of one expert's projection; every tensor in blocks of 64 weights that share a scale."""
    codes = RANK[torch.stack([(packed >> 4).long(), (packed & 15).long()], -1).view(-1, BLOCK)]
    s = absmax.float().view(-1, 1)
    base, d = LEVELS[codes] * s, change.reshape(-1, BLOCK)
    small = d.abs() < torch.where(d >= 0, UP[codes], DOWN[codes]) * s
    new = base + d
    s = new.abs().amax(1, keepdim=True)
    left = LEVELS[torch.bucketize((new / s.clamp_min(1e-30)).contiguous(), MID)] * s - base
    d, left = d.double(), left.double()
    return {"weights": d.numel(), "small": int(small.sum()), "small_dd": float((d * d * small).sum()), "dd": float((d * d).sum()),
            "ww": float(base.double().pow(2).sum()), "dot": float((left * d).sum())}


def summary(rows):
    z = {k: sum(r[k] for r in rows) for k in ("weights", "small", "small_dd", "dd", "ww", "dot")}
    return {"change_over_weight": math.sqrt(z["dd"] / z["ww"]), "smaller_than_half_a_step": z["small"] / z["weights"],
            "energy_in_those": z["small_dd"] / z["dd"], "kept": z["dot"] / z["dd"]}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scale", type=float, action="append", help="make the change this much weaker; may be repeated (default 1)")
    p.add_argument("--layers", default=",".join(map(str, range(LAYERS))))
    a = p.parse_args()
    torch.set_num_threads(2)
    layers = [int(x) for x in a.layers.split(",")]
    base, ad = safe_open(a.base, "pt"), safe_open(a.adapter, "pt")
    runs = []
    for scale in a.scale or [1.0]:
        modules, everything = [], []
        for layer in layers:
            for which, shape in SHAPES.items():
                packed, absmax = base.get_slice(f"{layer}.{which}_proj"), base.get_slice(f"{layer}.{which}_absmax")
                A, B = (ad.get_tensor(f"model.layers.{layer}.mlp.experts.{which}_lora_{x}").float() for x in "AB")
                rows = [one(packed[e], absmax[e], (scale * LORA_SCALE * (B[e] @ A[e])).view(shape)) for e in range(EXPERTS)]
                kept = sorted(r["dot"] / r["dd"] for r in rows)
                modules.append({"layer": layer, "module": which, **summary(rows), "kept_lowest_expert": kept[0],
                                "kept_highest_expert": kept[-1]})
                everything += rows
        runs.append({"scale": scale, "layers": layers, "all": summary(everything), "modules": modules})
        print(scale, json.dumps(runs[-1]["all"]), flush=True)
    doc = {"what": "a rank-8 expert adapter merged into its own stored NF4 weights, rounded to the nearest level",
           "adapter_sha256": sha256(a.adapter), "base_sha256": sha256(a.base), "torch": torch.__version__, "runs": runs}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
