# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""A rotation of an expert's gated product before its down projection, and merging a trained change into 4 bits. One real layer; CPU.

The rotation is built from the public text of arXiv 2609.32429, section 3: R = H D P G. G is a product of reflections that puts the k
strongest directions of the product's second moment on the first coordinate of k groups; P spreads the other coordinates' energy over the
groups; D is random signs; H is a normalised Walsh-Hadamard matrix per group of 128, which turns each group's first coordinate into a
constant there. The zero point of an asymmetric quantiser absorbs that constant. R's transpose is folded into the down projection.

    python bench/d0/rotation/rotation.py stacks.safetensors adapter.safetensors inputs-8.pt 8 out.json
"""
import json
import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "strength"))
import kept as K  # noqa: E402

GROUP, WIDTH, HIDDEN, EXPERTS = 128, 1024, 2048, 64       # WIDTH: the gated product, what down_proj reads
STRENGTHS = (1.0, 0.5, 0.25, 0.1)


def nf4(w):
    """The merge's own rounding: nearest NF4 level, blocks of 64, the block's largest weight as its scale."""
    b = w.reshape(-1, K.BLOCK)
    s = b.abs().amax(1, keepdim=True).clamp_min(1e-30)
    return (K.LEVELS[torch.bucketize((b / s).contiguous(), K.MID)] * s).view(w.shape)


def int4(w):
    """Asymmetric, 16 levels, one scale and one zero point per group of 128 along the last dimension (per token for activations)."""
    b = w.reshape(*w.shape[:-1], -1, GROUP)
    low, high = b.amin(-1, keepdim=True).clamp(max=0), b.amax(-1, keepdim=True).clamp(min=0)
    s = ((high - low) / 15).clamp_min(1e-30)
    zero = (-low / s).round()
    return (((b / s).round() + zero).clamp(0, 15).sub(zero) * s).view(w.shape)


def hadamard(x):
    h = torch.ones(1, 1)
    while len(h) < GROUP:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    return (x.reshape(-1, WIDTH // GROUP, GROUP) @ (h / math.sqrt(GROUP))).reshape(x.shape)


def rotation(sigma, k):
    """R for a second moment ``sigma``, as a matrix [WIDTH, WIDTH]; a row vector h turns into ``h @ R.T``. ``k`` 0 is the Hadamard alone."""
    sigma, groups = sigma.double(), WIDTH // GROUP
    R = torch.eye(WIDTH, dtype=torch.float64)
    V = torch.linalg.eigh(sigma)[1].flip(1)[:, :k]
    for j in range(k):                                    # reflect the j-th direction onto coordinate j * GROUP, up to its sign
        u = R @ V[:, j]
        u[j * GROUP] += 1.0 if u[j * GROUP] >= 0 else -1.0
        u = u / u.norm()
        R = R - 2 * torch.outer(u, u @ R)
    energy = ((R @ sigma) * R).sum(1)
    slots, load = [[j * GROUP] if j < k else [] for j in range(groups)], [0.0] * groups
    for c in energy.argsort(descending=True).tolist():    # the next strongest coordinate goes to the lightest group with room
        if c % GROUP == 0 and c // GROUP < k:
            continue
        g = min((g for g in range(groups) if len(slots[g]) < GROUP), key=lambda g: load[g])
        slots[g].append(c)
        load[g] += float(energy[c])
    R = R[[c for s in slots for c in s]] * (torch.randint(0, 2, (WIDTH, 1)) * 2 - 1)
    R = hadamard(R.T.float()).T
    assert (R @ R.T - torch.eye(WIDTH)).abs().max() < 1e-4
    if k:                                                 # the strongest direction is one constant on its group and nothing elsewhere
        v = (R @ V[:, 0].float()).abs()
        assert (v[:GROUP] - 1 / math.sqrt(GROUP)).abs().max() < 1e-4 and v[GROUP:].max() < 1e-4
    return R


def product(z):
    return torch.nn.functional.silu(z[:, :WIDTH]) * z[:, WIDTH:]


class Layer:
    """One layer's stored NF4 experts, the trained adapter on them, and the recorded inputs."""

    def __init__(self, stacks, adapter, inputs, layer):
        base, ad = safe_open(stacks, "pt"), safe_open(adapter, "pt")
        self.data = torch.load(inputs, weights_only=True)
        self.weights = {w: self._stored(base, layer, w) for w in K.SHAPES}
        self.lora = {w: [ad.get_tensor(f"model.layers.{layer}.mlp.experts.{w}_lora_{x}").float() for x in "AB"] for w in K.SHAPES}

    @staticmethod
    def _stored(base, layer, which):
        out = []
        for p, s in zip(base.get_tensor(f"{layer}.{which}_proj"), base.get_tensor(f"{layer}.{which}_absmax")):
            codes = K.RANK[torch.stack([(p >> 4).long(), (p & 15).long()], -1).view(-1, K.BLOCK)]
            out.append((K.LEVELS[codes] * s.float().view(-1, 1)).view(K.SHAPES[which]))
        return torch.stack(out)

    def change(self, which, e):
        A, B = self.lora[which]
        return K.LORA_SCALE * (B[e] @ A[e])

    def rows(self, split):
        d = self.data[split]
        for e in range(EXPERTS):
            t, c = (d["i"] == e).nonzero(as_tuple=True)
            yield e, t, d["x"][t], d["w"][t, c][:, None]


def measure(layer, strength):
    second = torch.zeros(EXPERTS, WIDTH, WIDTH)
    for e, _, x, _ in layer.rows("fit"):
        h = product(x @ (layer.weights["gate_up"][e] + strength * layer.change("gate_up", e)).T)
        second[e] = h.T @ h
    shared = second.sum(0)
    fixed = {"none": None, "Hadamard alone": rotation(shared, 0), "shared by the layer, rank 6": rotation(shared, 6)}
    held, out, share = len(layer.data["held"]["x"]), {}, {}

    def add(name, t, y):
        out.setdefault(name, torch.zeros(held, HIDDEN)).index_add_(0, t, y)

    for e, t, x, w in layer.rows("held"):
        up, down = layer.weights["gate_up"][e], layer.weights["down"][e]
        d_up, d_down = strength * layer.change("gate_up", e), strength * layer.change("down", e)
        live = product(x @ (up + d_up).T)
        add("live", t, w * (live @ (down + d_down).T))
        add("change left out", t, w * (product(x @ up.T) @ down.T))
        add("down's change left out", t, w * (live @ down.T))
        x4 = int4(x)                                      # the stored gate_up is on its 4-bit grid already, so "beside" adds no rounding
        inner = {"merged": product(x4 @ nf4(up + d_up).T), "beside": product(x4 @ (up + d_up).T)}
        for name, R in {**fixed, "one per expert, rank 6": rotation(second[e], 6), "one per expert, rank 8": rotation(second[e], 8)}.items():
            def turn(m, R=R):
                return m if R is None else m @ R.T
            products = {"4-bit product": int4(turn(live)), "exact product": turn(live)}
            for fmt, quantise in (("NF4", nf4), ("INT4", int4)):
                without, merged = quantise(turn(down)), quantise(turn(down + d_down))
                d = turn(d_down)
                s = share.setdefault((name, fmt), [0.0, 0.0])
                s[0] += float(((merged - without) * d).double().sum())
                s[1] += float((d * d).double().sum())
                for how, m in (("merged", merged), ("beside", without + d)):
                    for case, h in products.items():
                        add((name, fmt, how, case), t, w * (h @ m.T))
                    add((name, fmt, how, "whole expert"), t, w * (int4(turn(inner[how])) @ m.T))
    ref = out.pop("live").double()
    error = {k: float((y.double() - ref).pow(2).sum() / ref.pow(2).sum()) for k, y in out.items()}
    return {"strength": strength, "change_left_out": error.pop("change left out"), "downs_change_left_out": error.pop("down's change left out"),
            "arms": [{"rotation": n, "weights": f, "adapter": how, "case": case, "error": v,
                      "kept": share[n, f][0] / share[n, f][1] if how == "merged" else None} for (n, f, how, case), v in error.items()]}


def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    layer, rows = Layer(*sys.argv[1:4], int(sys.argv[4])), []
    for strength in STRENGTHS:
        rows.append(measure(layer, strength))
        doc = {"layer": int(sys.argv[4]), "fit_tokens": len(layer.data["fit"]["x"]), "held_tokens": len(layer.data["held"]["x"]),
               "error": "squared distance of the layer's output to the live adapter's, over the live output's square", "strengths": rows}
        Path(sys.argv[5]).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        print(strength, "done", flush=True)


if __name__ == "__main__":
    main()
