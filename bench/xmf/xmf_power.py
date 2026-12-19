#!/usr/bin/env python3
"""xmf_power.py -- lane XMF's power calculation (bench/xmf/XMF-PREREG.md, "How K was chosen"). Measures nothing.

XN3's method (bench/xn3/xn3_power.py on registration/xn3), on the shipped ``xmf_reduce.contrast`` (not a copy): for K draws
an arm, a draw standard deviation ``sigma`` and a true gap ``delta``, an arm's mean is ``N(mu, sigma^2 / K)`` and its
variance ``sigma^2 chi2_{K-1} / (K - 1)``, independent (normal draws); ``N_SIM`` an entry, each entry from its own generator
``random.Random(f"{SEED}/{K}/{sigma}/{delta}")``. Each cell reads ``P(EQUIV) P(BEYOND) P(SHIFT)``.

The rule for K (registered): the smallest K in ``KS`` with P(SHIFT) >= 0.80 at ``delta`` = 0.02 and the planning sigma.

    python xmf_power.py            # prints the table the registration quotes
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xmf_reduce as R  # noqa: E402

SEED, N_SIM = 2277, 20000
#: XN3's pooled same-arm sd on 33 df and the upper end of its 95 % interval (xn3-5090-2's verdict.json, "sigma"), the
#: planning value (that end, rounded), and the RPF boxes' own held-out spread on these families (XMF-PREREG.md).
SIGMAS = (0.007, 0.0168, 0.022)
PLANNING_SIGMA = 0.022
KS = (12, 16, 20, 24)
DELTAS = (0.0, 0.01, 0.02, 0.03, 0.04)
OUTCOMES = ("EQUIV", "BEYOND", "SHIFT")


def power(k, sigma, delta, n_sim=N_SIM, seed=SEED):
    rng = random.Random(f"{seed}/{k}/{sigma}/{delta}")
    hits = dict.fromkeys(OUTCOMES, 0)
    se_mean = sigma / k ** 0.5
    for _ in range(n_sim):
        m0, m1 = rng.gauss(0.0, se_mean), rng.gauss(delta, se_mean)
        s0 = sigma * (rng.gammavariate((k - 1) / 2.0, 2.0) / (k - 1)) ** 0.5
        s1 = sigma * (rng.gammavariate((k - 1) / 2.0, 2.0) / (k - 1)) ** 0.5
        c = R.contrast(m0, s0, m1, s1, k=k)
        for o in OUTCOMES:
            hits[o] += c[o]
    return {o: hits[o] / n_sim for o in OUTCOMES}


def choose_k(sigma=PLANNING_SIGMA, ks=KS):
    return next(k for k in ks if power(k, sigma, 0.02)["SHIFT"] >= 0.80)


def tables(ks=KS, sigmas=SIGMAS, deltas=DELTAS, n_sim=N_SIM):
    lines = []
    for sigma in sigmas:
        for k in ks:
            cells = [" ".join(f"{power(k, sigma, d, n_sim=n_sim)[o]:.2f}" for o in OUTCOMES) for d in deltas]
            lines.append(f"| {sigma} | {k} | " + " | ".join(cells) + " |")
    return lines


def main():
    print("| sigma | K | " + " | ".join(f"delta {d:.2f}: EQUIV BEYOND SHIFT" for d in DELTAS) + " |")
    for line in tables():
        print(line)
    print(f"K = {choose_k()} (the smallest K in {KS} with P(SHIFT | delta 0.02, sigma {PLANNING_SIGMA}) >= 0.80)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
