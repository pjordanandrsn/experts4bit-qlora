#!/usr/bin/env python3
"""xn3_power.py -- lane XN3's power calculation (bench/xn3/XN3-PREREG.md, "How K was chosen"). Measures nothing.

1. The planning standard deviation of one draw's held-out loss, from the same-arm pairs the registration may read: a pair's
   difference ``d`` has variance ``2 sigma^2``, so ``sigma_hat^2 = sum(d^2) / (2 n)`` on ``n`` degrees of freedom, and its
   one-sided 80 % upper bound is ``sigma_hat sqrt(n / chi2_{0.20, n})``.
2. The probability of each registered outcome of one contrast (``xn3_reduce.contrast``, the shipped rule, not a copy), for
   ``K`` draws an arm, a true gap ``delta`` and a draw sd ``sigma``, by simulation: an arm's mean is ``N(mu, sigma^2 / K)``
   and its variance ``sigma^2 chi2_{K-1} / (K - 1)``, independent (normal draws); ``N_SIM`` an entry, each entry from its
   own generator ``random.Random(f"{SEED}/{K}/{sigma}/{delta}")``.

    python xn3_power.py            # prints the tables the registration quotes
"""
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xn3_reduce as R  # noqa: E402

SEED, N_SIM = 2253, 20000
#: Same-arm held-out pairs the registration reads (XN3-PREREG.md, "The noise, measured so far"):
#: P140's L1 and A0 (bench/p140/RESULTS-p140.md 30-33) and xmb-5090-2's G1, G2, G4 (its arm_<tag>.json ``heldout``).
PAIRS_READ = {"p140 L1": (1.0728, 1.0826), "p140 A0": (1.0708, 1.0690),
              "xmb-5090-2 G1": (1.0700997803360224, 1.0600106930360198),
              "xmb-5090-2 G2": (1.0844181180000305, 1.0888393241912127),
              "xmb-5090-2 G4": (1.0476003838703036, 1.076879620552063)}
#: The void box's pairs (xmb-5090-1, not read): a sensitivity line only.
PAIRS_VOID = {"xmb-5090-1 G1": (1.0708933910354972, 1.0651903208345175),
              "xmb-5090-1 G2": (1.1165424212813377, 1.0595695348456502),
              "xmb-5090-1 G4": (1.07200638204813, 1.086161877028644)}
SIGMAS = (0.010, 0.015, 0.020)
KS = (2, 4, 6, 8, 12, 16)
DELTAS = (0.0, 0.01, 0.02, 0.03, 0.04)
OUTCOMES = ("N3_K", "EQUIV", "BEYOND", "SHIFT")


def sigma_hat(pairs):
    d2 = [(a - b) ** 2 for a, b in pairs.values()]
    n = len(d2)
    s = math.sqrt(sum(d2) / (2 * n))
    return s, n, s * math.sqrt(n / R.chi2_ppf(0.20, n))


def power(k, sigma, delta, n_sim=N_SIM, seed=SEED):
    """P(outcome) for one contrast; ``N3_K`` counts HELD."""
    rng = random.Random(f"{seed}/{k}/{sigma}/{delta}")
    hits = dict.fromkeys(OUTCOMES, 0)
    se_mean = sigma / math.sqrt(k)
    for _ in range(n_sim):
        m0, m1 = rng.gauss(0.0, se_mean), rng.gauss(delta, se_mean)
        s0 = sigma * math.sqrt(rng.gammavariate((k - 1) / 2.0, 2.0) / (k - 1))
        s1 = sigma * math.sqrt(rng.gammavariate((k - 1) / 2.0, 2.0) / (k - 1))
        c = R.contrast(m0, s0, m1, s1, k=k)
        hits["N3_K"] += c["N3_K"] == "HELD"
        hits["EQUIV"] += c["EQUIV"]
        hits["BEYOND"] += c["BEYOND"]
        hits["SHIFT"] += c["SHIFT"]
    return {o: hits[o] / n_sim for o in OUTCOMES}


def tables(ks=KS, sigmas=SIGMAS, deltas=DELTAS, n_sim=N_SIM):
    """One line per (sigma, K): for each delta, the four probabilities to two places."""
    lines = []
    for sigma in sigmas:
        for k in ks:
            cells = []
            for d in deltas:
                p = power(k, sigma, d, n_sim=n_sim)
                cells.append(" ".join(f"{p[o]:.2f}" for o in OUTCOMES))
            lines.append(f"| {sigma:.3f} | {k} | " + " | ".join(cells) + " |")
    return lines


def main():
    for name, pairs in (("read (5 pairs)", PAIRS_READ), ("read + void box (8 pairs)", {**PAIRS_READ, **PAIRS_VOID})):
        s, n, up = sigma_hat(pairs)
        print(f"sigma_hat {name}: {s:.4f} on {n} df, 80 % upper bound {up:.4f}")
    print("| sigma | K | " + " | ".join(f"delta {d:.2f}: N3_K EQUIV BEYOND SHIFT" for d in DELTAS) + " |")
    for line in tables():
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
