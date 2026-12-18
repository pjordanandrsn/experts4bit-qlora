#!/usr/bin/env python3
"""xof_power.py -- lane XOF's power table (bench/xof/XOF-PREREG.md, "Power"; #2292). Simulates the shipped ``contrast()``
(lane XNF's reducer's, imported through ``xof_reduce``, not a copy): two arms of ``K`` = 20 draws, the reference from
``N(0, sigma^2)`` and the other from ``N(gap, sigma^2)``; ``N`` draws an entry, each entry from its own generator seeded from
"xof", sigma and the gap. Each cell is P(NOISE) / P(PASSES) / P(SHIFT), where PASSES is NOISE or WITHIN_BAR_SHIFT (XMF's
held-out check).

    python xof_power.py            # the registration's table, as markdown
"""
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import xof_reduce as R  # noqa: E402

# XMF's OLMoE arms (20 draws each under the bf16 router): their pooled sd 0.0047 (95% interval 0.0040 to 0.0058); 0.0037 and
# 0.0060 bracket the smallest arm's sd (0.0036) and the interval's top (0.0058). Amendment 1, A1.8.
SIGMAS = (0.0037, 0.0047, 0.0060)
# 0 and the bar; 0.0025 and 0.005 near the detection edge; 0.0119 is XNF's fp32-router cost on Qwen3-30B-A3B; 0.0177 is XN3's
# g = 2 gap on Qwen3-30B-A3B, carried from XNF's table as a reference size (A1.8).
GAPS = (0.0, 0.0025, 0.005, 0.0119, 0.0177, 0.02)
N = 4000


def cell(sigma, gap, n=N, k=R.K):
    rng = random.Random(f"xof-{sigma}-{gap}")
    noise = passes = shift = 0
    for _ in range(n):
        a = [rng.gauss(0.0, sigma) for _ in range(k)]
        b = [rng.gauss(gap, sigma) for _ in range(k)]
        c = R.contrast(statistics.fmean(a), statistics.stdev(a), statistics.fmean(b), statistics.stdev(b), k=k)
        noise += c["reading"] == "NOISE"
        passes += R.ANSWER[c["reading"]] == "PASSES"
        shift += c["SHIFT"]
    return noise / n, passes / n, shift / n


def table(n=N):
    rows = ["| sigma | " + " | ".join(str(g) for g in GAPS) + " |", "|---" * (len(GAPS) + 1) + "|"]
    for s in SIGMAS:
        rows.append(f"| {s:.4f} | " + " | ".join("{:.2f} / {:.2f} / {:.2f}".format(*cell(s, g, n)) for g in GAPS) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    print(table())
