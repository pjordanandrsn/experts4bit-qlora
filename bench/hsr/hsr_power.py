# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""What HSR's lines can see: the score and the loss by simulation with the reducer's own ``bound``, the stability line by counting. Standard
library only.

An item is always right, always wrong, or a coin toss for each run (``FLIP`` of the items change between two runs of one model). The cut
loses and gains items at random so that ``DIFFER`` of them change side and the expected gap is the given one. Every run then moves by a
common shift drawn with the assumed standard deviation: nobody has measured what another seed does to a score, or to this loss.
``ROW`` is the spread of one row's difference in loss between the two models, from the training micro-batches of SAPI and RCT."""

import argparse
import math
import random

from bench.hsr import hsr_reduce as rule

FLIP, DIFFER, RIGHT, RUNS, ROW = 0.05, 0.05, 0.735, 2000, 0.095


def counted(rnd, n, p):
    """A binomial draw; the normal approximation where it is good."""
    if min(n * p, n * (1 - p)) < 20:
        return sum(rnd.random() < p for _ in range(n))
    return min(n, max(0, round(rnd.gauss(n * p, math.sqrt(n * p * (1 - p))))))


def one(rnd, gap, spread, seeds, n):
    """The read of one repeat of the whole test. Items of one kind, (chance the whole model is right, chance the cut is), are counted together."""
    moved = max(DIFFER, abs(gap))
    toss = counted(rnd, n, 2 * FLIP)
    right = counted(rnd, n - toss, (RIGHT - FLIP) / (1 - 2 * FLIP))
    wrong = n - toss - right
    lost, won = counted(rnd, right, min(1, (moved + gap) / 2 * n / right)), counted(rnd, wrong, min(1, (moved - gap) / 2 * n / wrong))
    kinds = {(0.5, 0.5): toss, (1, 1): right - lost, (1, 0): lost, (0, 1): won, (0, 0): wrong - won}
    whole, cut = ([sum(counted(rnd, many, kind[k]) if kind[k] == 0.5 else many * kind[k] for kind, many in kinds.items()) / n
                   + rnd.gauss(0, spread / 100) for _ in range(seeds)] for k in (0, 1))
    # An item's difference, averaged over the seeds: its expected square, less the square of the mean.
    mean = sum(many * (p - q) for (p, q), many in kinds.items()) / n
    square = sum(many * ((p - q) ** 2 + (p * (1 - p) + q * (1 - q)) / seeds) for (p, q), many in kinds.items()) / n
    return rule.score_line(rule.bound((sum(whole) - sum(cut)) / seeds, (square - mean**2) * n / (n - 1), n, whole, cut))["read"]


def share(gap, spread, runs=RUNS):
    rnd = random.Random(f"{gap} {spread}")
    reads = [one(rnd, gap / 100, spread, len(rule.SEEDS), rule.N_TEST) for _ in range(runs)]
    return {k: reads.count(k) / runs for k in ("WITHIN", "UNRESOLVED", "WORSE")}


def stays(rate):
    """How often at most the allowed number of cut runs breaks down, when each does with this chance."""
    n = len(rule.SEEDS)
    return sum(math.comb(n, k) * rate**k * (1 - rate) ** (n - k) for k in range(rule.MAX_BROKEN + 1))


def loss(gap, spread, runs=RUNS):
    """How often the loss line shows the cut's loss to be higher at all, and how often its bound is met."""
    rnd, n = random.Random(f"loss {gap} {spread}"), rule.N_TEST
    higher = met = 0
    for _ in range(runs):
        whole, cut = ([rnd.gauss(0, spread) for _ in rule.SEEDS] for _ in range(2))
        b = rule.bound(gap + rnd.gauss(0, ROW / math.sqrt(n)) + (sum(cut) - sum(whole)) / len(cut), ROW**2, n, whole, cut)
        higher, met = higher + (b["low"] > 0), met + (b["high"] <= rule.LOSS_MARGIN)
    return higher / runs, met / runs


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    for spread in (0, 1, 1.5, 2):
        for gap in (0, 2, 3, 4.5, 6, 8):
            print(f"spread {spread}, true gap {gap}: " + ", ".join(f"{k} {v:.0%}" for k, v in share(gap, spread).items()), flush=True)
    for rate in (0.05, 0.1, 0.2, 0.3, 0.5):
        print(f"a cut run breaks down with a chance of {rate:.0%}: the stability line holds in {stays(rate):.0%}")
    for spread in (0.003, 0.006, 0.012):
        for gap in (0, 0.004, 0.0084, 0.0166):
            print("loss spread {}, true gap {}: shown higher at all {:.0%}, bound met {:.0%}".format(spread, gap, *loss(gap, spread)))
