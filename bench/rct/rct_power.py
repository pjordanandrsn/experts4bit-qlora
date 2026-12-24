# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""How often RCT's rule gives each verdict for a true loss, by simulation with the reducer's own ``decide``. Standard library only.

Items the whole model has right are lost at random and items it has wrong are gained, so that the expected loss is the given one and
the two models differ on ``flips`` of the items. The held-out rule counts as met; the spread between training runs is left out."""

import math
import random

from bench.rct import rct_reduce as rule

N, RIGHT, RUNS = rule.base.N_TEST, {"sql": 588, "api": 567}, 20_000


def moved(rnd, n, p):
    """Binomial draw; the normal approximation where it is good."""
    if min(n * p, n * (1 - p)) < 20:
        return sum(rnd.random() < p for _ in range(n))
    return min(n, max(0, round(rnd.gauss(n * p, math.sqrt(n * p * (1 - p))))))


def task(rnd, right, loss, flips):
    lost, gained = (moved(rnd, n, N * share / 2 / n) for n, share in ((right, flips + loss), (N - right, flips - loss)))
    mean = (lost - gained) / N
    return {"loss": mean, "se": math.sqrt(((lost + gained) / N - mean ** 2) / (N - 1)), "ok": lost - gained <= rule.LOST}


def share(loss, flips, runs=RUNS, seed=0):
    rnd, seen = random.Random(f"{seed} {loss} {flips}"), dict.fromkeys(("WITHIN", "UNRESOLVED", "OUTSIDE", "STOP_SQL"), 0)
    for _ in range(runs):
        tasks = {t: task(rnd, RIGHT[t], loss, flips) for t in rule.TASKS}
        seen[rule.decide(tasks)[0] if tasks["sql"]["ok"] else "STOP_SQL"] += 1
    return {k: v / runs for k, v in seen.items()}


if __name__ == "__main__":
    for points in (0, 2, 3, 4.5, 6):
        for flip in (0.10, 0.15, 0.20):
            print(f"true loss {points} points, flips {flip:.0%}: " + ", ".join(f"{k} {v:.1%}" for k, v in share(points / 100, flip).items()))
