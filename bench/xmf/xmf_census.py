#!/usr/bin/env python3
"""xmf_census.py -- lane XMF's dispatch arithmetic (bench/xmf/XMF-PREREG.md, "The speed arithmetic"). Runs on the
controller; measures nothing.

XMB's model (bench/xmb/XMB-PREREG.md, "Predictions": S_4's band) scaled to each family. ``moe_group=g`` changes no copy, so
only per-dispatch work can move. Two parts of it, per family:

- **The expert GEMMs' fixed cost per dispatch.**
  - OLMoE (top-8 of 64; more than 16 experts present in a call, so grouped-nf4-gemm's fused kernels): XMB's cost rule,
    ``sum over present groups of ceil(m_e / BLOCK_M) x (96 + BLOCK_M)`` (``xmb_census.tile_cost``), over the forward, the
    recompute and the dgrad, gives R_g = cost at g over cost at g = 1. The share it multiplies is XMB's (0.15 to 0.41 of
    P140's 2.597 s step) carried to OLMoE as absolute time, scaled by the GEMM work: layers x cost units at g = 1 x the
    expert's 3 x hidden x intermediate, OLMoE's over Qwen3-30B-A3B's.
  - Mixtral (top-2 of 8; at most 16 present, so grouped-nf4-gemm's dense route: each present expert dequantized to bf16,
    then ``torch.mm``): each present expert in each call pays a fixed decode-and-read of its weights; the rows' products
    do not change with g. The saving is (present-expert calls at g = 1 minus at g) x 3 passes x n layers x that fixed
    time, which is the bytes moved over the card's bandwidth.
- **Host work per dispatch** (XMB's h, 0 to 0.15 of P140's step), carried as absolute time scaled by the layer count, falls
  to 1/g.

Routes are drawn as XMB drew them (``numpy.random.default_rng(0)``, a fresh generator per draw kind; each token takes k
distinct experts, uniform, or by one Dirichlet(0.3) popularity draw per step). The positions are each family's P140 plan
(``bench/xmf/xmf_positions.json``: per step, the four micro-batches' padded positions, from the pinned tokenizers through
P140's ``encode``, ``micro_batches`` and ``pad``; ``--tokenizer`` rebuilds a family's row).

    python xmf_census.py                                   # the registered table, from xmf_positions.json
    python xmf_census.py --family olmoe --tokenizer DIR --data data.json   # rebuild one family's positions
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", "xmb"), os.path.join(HERE, "..", "p140")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import xmb_census as XC  # noqa: E402  (XMB's cost rule and P140's plan, unchanged)

POSITIONS = os.path.join(HERE, "xmf_positions.json")
GROUPS = (1, 2, 4)
KINDS = ("uniform", "dirichlet0.3")
#: (n layers, experts, top-k, hidden, expert intermediate) at the pinned revisions' configs.
SPEC = {"qwen3": (48, 128, 8, 2048, 768), "olmoe": (16, 64, 8, 2048, 1024), "mixtral": (32, 8, 2, 4096, 14336)}
ROUTE = {"olmoe": "fused", "mixtral": "dense"}
#: Borrowed from XMB-PREREG.md: the fused base GEMMs' share of P140's L1 step, its host share, and that step.
PHI = (0.15, 0.41)
H_MAX = 0.15
P140_L1_S = 2.597
#: The dense route's fixed bytes per expert element per call: the NF4 read (0.5 B) and its absmax (one fp32 per 64), the
#: bf16 write (2 B), and torch.mm's read of that bf16 copy (2 B). The low end assumes the down projection's copy (the
#: smaller one) is read back from cache, not DRAM.
NF4_B = 0.5 + 4 / 64
BYTES_HI = NF4_B + 2 + 2
BYTES_LO_DOWN = NF4_B + 2
BW = (1.2e12, 1.792e12)          # B/s: an assumed floor; the RTX 5090's specified DRAM bandwidth
#: Orientation only, never a bar: RPF's layer-major step medians on the RTX 5090 at this recipe (flag off), the mean of the
#: two `off` arms of rpf-olmoe-5090-2 and rpf-mixtral-5090-r1 (bench/rpf/RESULTS-rpf.md).
L1_REF_S = {"olmoe": (1.0230 + 1.0253) / 2, "mixtral": (3.1858 + 3.1770) / 2}


def load_positions(path=POSITIONS):
    with open(path) as f:
        return json.load(f)


def simulate(pos, experts, top_k, kind):
    """Per step, averaged over the plan: the three passes' cost-rule units and the present-expert calls, at each g."""
    import numpy as np
    rng = np.random.default_rng(0)
    units = {g: 0.0 for g in GROUPS}
    calls = {g: 0 for g in GROUPS}
    for step in pos:
        p = rng.dirichlet([0.3] * experts) if kind == "dirichlet0.3" else np.full(experts, 1.0 / experts)
        counts = []
        for n in step:
            c = np.zeros(experts, int)
            for _ in range(n):
                c[rng.choice(experts, top_k, replace=False, p=p)] += 1
            counts.append(c)
        for g in GROUPS:
            for j in range(0, len(step), g):
                sz = [int(x) for x in sum(counts[j:j + g])]
                units[g] += 2 * XC.tile_cost(sz) + XC.tile_cost(sz, XC.DGRAD_BLOCK_M)
                calls[g] += sum(1 for x in sz if x > 0)
    return {"units": {g: units[g] / len(pos) for g in GROUPS}, "calls": {g: calls[g] / len(pos) for g in GROUPS}}


def _work(family, units1):
    n, _, _, h, i = SPEC[family]
    return n * units1 * 3 * h * i


def arithmetic(positions):
    """The registered table: per family and g > 1, the per-step saving's low and high ends (seconds) and their parts."""
    sims = {(f, k): simulate(positions[f], SPEC[f][1], SPEC[f][2], k) for f in ("qwen3", "olmoe", "mixtral") for k in KINDS}
    out = {}
    for f in ("olmoe", "mixtral"):
        n, _, _, h, i = SPEC[f]
        host = H_MAX * P140_L1_S * n / SPEC["qwen3"][0]
        row = {"route": ROUTE[f], "host_max_s": host, "g": {}}
        for g in (2, 4):
            lo, hi, parts = [], [], {}
            for k in KINDS:
                s = sims[(f, k)]
                if ROUTE[f] == "fused":
                    r = s["units"][g] / s["units"][1]
                    scale = _work(f, s["units"][1]) / _work("qwen3", sims[("qwen3", k)]["units"][1])
                    dev = [PHI[0] * P140_L1_S * scale * (1 - r), PHI[1] * P140_L1_S * scale * (1 - r)]
                    parts[k] = {"R": r, "work_vs_qwen3": scale}
                else:
                    removed = 3 * n * (s["calls"][1] - s["calls"][g])
                    t_lo = (2 * h * i * BYTES_HI + h * i * BYTES_LO_DOWN) / BW[1]
                    t_hi = 3 * h * i * BYTES_HI / BW[0]
                    dev = [removed * t_lo, removed * t_hi]
                    parts[k] = {"calls_per_layer": {str(x): s["calls"][x] for x in (1, g)}, "removed_per_step": removed,
                                "t_fix_s": [t_lo, t_hi]}
                lo.append(dev[0])
                hi.append(dev[1])
            d_lo, d_hi = min(lo), max(hi) + host * (1 - 1 / g)
            ref = L1_REF_S[f]
            row["g"][str(g)] = {"delta_s": [d_lo, d_hi], "parts": parts,
                                "S_at_ref": [ref / (ref - d_lo), ref / (ref - d_hi)]}
        out[f] = row
    out["qwen3_check"] = {k: {str(g): sims[("qwen3", k)]["units"][g] / sims[("qwen3", k)]["units"][1] for g in (2, 4)}
                          for k in KINDS}
    return out


def plan_summary(pos):
    """RPF's tokens table (RPF-PREREG.md, "The pins"): padded tokens per step, min / max / mean, and the widest
    micro-batch."""
    per = [sum(s) for s in pos]
    return {"min": min(per), "max": max(per), "mean": round(sum(per) / len(per), 1), "widest": max(max(s) for s in pos)}


def table(a):
    lines = []
    for f in ("olmoe", "mixtral"):
        for g in (2, 4):
            r = a[f]["g"][str(g)]
            lines.append(f"| {f} | {g} | {r['delta_s'][0]:.3f} | {r['delta_s'][1]:.3f} | {L1_REF_S[f]:.4f} | "
                         f"{r['S_at_ref'][0]:.3f} | {r['S_at_ref'][1]:.3f} |")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=sorted(SPEC))
    ap.add_argument("--tokenizer")
    ap.add_argument("--data")
    a = ap.parse_args(argv)
    if a.tokenizer:
        from transformers import AutoTokenizer
        with open(a.data) as f:
            pos, _, _ = XC.plan_positions(AutoTokenizer.from_pretrained(a.tokenizer), json.load(f))
        print(json.dumps({a.family: pos}, separators=(",", ":")))
        return 0
    positions = load_positions()
    print(json.dumps({f: plan_summary(positions[f]) for f in positions}))
    ar = arithmetic(positions)
    print(json.dumps(ar, indent=1))
    for line in table(ar):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
