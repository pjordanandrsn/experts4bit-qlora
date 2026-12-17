#!/usr/bin/env python3
"""xmb_census.py -- lane XMB's fixture census (bench/xmb/XMB-PREREG.md, "The fixture" and the speed model's R_g). Runs on the
controller, from the registered data slice and the pinned tokenizer; measures nothing.

- The table: P140's plan (``bench/p140/p140_box.py``'s ``encode``, ``micro_batches``, ``pad``) per moe_group g in {1, 2, 4}:
  dispatches a step, positions a dispatch, mean routed rows an expert, dispatches at or over grouped-nf4-gemm's bucket gate.
- ``--tiles``: R_g, the fused base GEMMs' cost at g over g = 1 in grouped-nf4-gemm's cost-rule units,
  ``sum over present groups of ceil(m_e / BLOCK_M) x (96 + BLOCK_M)`` (``kernel/nf4_grouped.py``: ``_TILE_D_DEFAULT = 96.0``
  and ``_prefill_block_m_cost``), for the forward's argmin ``BLOCK_M`` and for the dgrad kernel's fixed 32, over routes drawn
  with ``numpy.random.default_rng(0)`` (a fresh generator per draw kind): each token takes 8 distinct experts, uniform over 128,
  or proportional to one Dirichlet(0.3) popularity draw per step.

    python xmb_census.py --tokenizer DIR --data data.json [--tiles]
"""
import argparse
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", "p140")):
    if os.path.exists(os.path.join(_p, "p140_box.py")) and _p not in sys.path:
        sys.path.insert(0, _p)

E, TOP_K, D = 128, 8, 96.0
BUCKET_GATE = 16384
GROUPS = (1, 2, 4)
DGRAD_BLOCK_M = 32


def plan_positions(tok, data):
    import p140_box as P
    rows = [P.encode(tok, ex) for ex in data]
    n_steps = P.WARM + P.TIMED
    plan = P.micro_batches(rows[: n_steps * P.ACCUM * P.MB_ROWS + 4 * P.HELD_ROWS], n_steps)
    pos = [[len(mb) * max(len(ids) for ids, _ in mb) for mb in step] for step in plan]
    real = [sum(len(ids) for mb in step for ids, _ in mb) for step in plan]
    return pos, real, P.WARM


def table(pos, real, warm):
    out = {"steps": len(pos), "step0_positions": pos[0],
           "real_tokens_timed": {"median": statistics.median(real[warm:]), "min": min(real[warm:]), "max": max(real[warm:])}}
    for g in GROUPS:
        disp = [sum(p[j:j + g]) for p in pos for j in range(0, len(p), g)]
        routed = [TOP_K * d for d in disp]
        out[f"g{g}"] = {"dispatches_per_step": len(disp) // len(pos), "positions": [min(disp), statistics.median(disp),
                                                                                     max(disp)],
                        "rows_per_expert_mean": [statistics.median(routed) / E, max(routed) / E],
                        "at_bucket_gate": sum(r >= BUCKET_GATE for r in routed), "of": len(routed)}
    return out


def tile_cost(sizes, block_m=None):
    """The cost rule's units for one launch; ``block_m`` None takes the rule's argmin (ties to the taller tile)."""
    sizes = [s for s in sizes if s > 0]
    if block_m is not None:
        return sum(-(-s // block_m) for s in sizes) * (D + block_m)
    best = None
    for bm in (16, 32, 64, 128):
        c = sum(-(-s // bm) for s in sizes) * (D + bm)
        if best is None or c <= best:
            best = c
    return best


def tiles(pos):
    import numpy as np
    out = {}
    for kind, alpha in (("uniform", None), ("dirichlet0.3", 0.3)):
        rng = np.random.default_rng(0)
        fwd = {g: 0.0 for g in GROUPS}
        dgr = {g: 0.0 for g in GROUPS}
        for step in pos:
            p = rng.dirichlet([alpha] * E) if alpha else np.full(E, 1.0 / E)
            counts = []
            for n in step:
                c = np.zeros(E, int)
                for _ in range(n):
                    c[rng.choice(E, TOP_K, replace=False, p=p)] += 1
                counts.append(c)
            for g in GROUPS:
                for j in range(0, len(step), g):
                    sz = list(sum(counts[j:j + g]))
                    fwd[g] += tile_cost(sz)
                    dgr[g] += tile_cost(sz, DGRAD_BLOCK_M)
        out[kind] = {"forward": {g: round(fwd[g] / fwd[1], 3) for g in GROUPS},
                     "dgrad": {g: round(dgr[g] / dgr[1], 3) for g in GROUPS},
                     "three_passes": {g: round((2 * fwd[g] + dgr[g]) / (2 * fwd[1] + dgr[1]), 3) for g in GROUPS}}
    return out


def self_test():
    assert tile_cost([11] * 128) == 128 * (D + 16)            # 11 rows an expert: one 16-row tile each
    assert tile_cost([46] * 128) == 128 * (D + 64)            # 46: one 64-row tile beats three 16-row ones
    assert tile_cost([46] * 128, 32) == 256 * (D + 32)
    assert tile_cost([0, 5]) == D + 16
    print("xmb_census self-test OK (4 cases)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer")
    ap.add_argument("--data")
    ap.add_argument("--tiles", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    with open(a.data) as f:
        pos, real, warm = plan_positions(tok, json.load(f))
    out = {"table": table(pos, real, warm)}
    if a.tiles:
        out["tiles"] = tiles(pos)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
