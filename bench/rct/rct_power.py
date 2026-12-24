# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""How often RCT's rule gives each verdict for a true loss, by simulation with the reducer's own ``decide``. Standard library only.

Items the whole model has right are lost at random and items it has wrong are gained, so that the expected loss is the given one and
the two models differ on ``flips`` of the items. The held-out rule counts as met. ``spread`` is the standard deviation that another
training run would add to one model's score on one task; it has not been measured, so the plan's table leaves it at zero."""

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


def share(loss, flips, spread=0.0, runs=RUNS):
    """``loss`` is the true loss on (SQL, API), as shares."""
    rnd, seen = random.Random(f"{loss} {flips} {spread}"), dict.fromkeys(("WITHIN", "UNRESOLVED", "OUTSIDE", "STOP_SQL"), 0)
    for _ in range(runs):
        true = [x + rnd.gauss(0, spread * math.sqrt(2)) for x in loss]          # both models were trained once
        tasks = {t: task(rnd, RIGHT[t], x, max(flips, abs(x))) for t, x in zip(rule.TASKS, true)}
        seen[rule.decide(tasks)[0] if tasks["sql"]["ok"] else "STOP_SQL"] += 1
    return {k: v / runs for k, v in seen.items()}


if __name__ == "__main__":
    def show(sql, api, flip, spread=0.0):
        got = share((sql / 100, api / 100), flip, spread / 100)
        print(f"true loss {sql} and {api} points, flips {flip:.0%}, spread {spread}: " + ", ".join(f"{k} {v:.1%}" for k, v in got.items()))
    for points in (0, 2, 3, 4.5, 6):
        for share_of_items in (0.10, 0.15, 0.20):
            show(points, points, share_of_items)
    for share_of_items in (0.10, 0.15, 0.20):
        show(1.4, 2.1, share_of_items)                      # what the cut lost untrained (NMOE)
    show(4.5, 4.5, 0.15, 1.5)
