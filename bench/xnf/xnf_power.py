#!/usr/bin/env python3
"""xnf_power.py -- lane XNF's power calculation (bench/xnf/XNF-PREREG.md, "Power"). Measures nothing.

Every probability is a simulation of the shipped rule (``xnf_reduce.contrast`` and ``xnf_reduce.interaction``, not copies):
an arm of ``k`` draws with true mean ``mu`` and draw sd ``sigma`` has a mean ``N(mu, sigma^2 / k)`` and a variance
``sigma^2 chi2_{k-1} / (k - 1)``, independent across arms (normal draws). ``N_SIM`` draws an entry, each entry from its own
generator ``random.Random(f"{SEED}/<table>/<entry>")``.

- ``contrast_row``: one contrast of an arm against a reference, K draws each: P(NOISE), P(SHIFT), P(EQUIV), P(BEYOND).
- ``control_row``: the bf16 control's contrast at ``n`` draws an arm: P(SHIFT).
- ``joint``: the g = 4 answer and its attribution, the four arms F1, F4 (fp32, K draws) and B1, B4 (bf16, ``n`` draws) drawn
  together: P(VANISHES), P(STAYS), P(the control SHIFT), P(REDUCED), P(THE_ROUTER).

    python xnf_power.py            # prints the tables the registration quotes
"""
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xnf_reduce as R  # noqa: E402

SEED, N_SIM = 2269, 20000
#: The planning sigma and its 95 % interval: XN3's pooled same-arm sd on 33 df (xn3-5090-1's verdict.json, "sigma").
SIGMAS = (0.0107, 0.0133, 0.0175)
#: XN3's own per-arm sds (g = 1, 2, 4), a sensitivity line: the grouped arms spread more than g = 1 did.
XN3_SD = {1: 0.0087, 2: 0.0173, 4: 0.0125}
#: True gaps: none; a quarter (0.0036), 0.005, a half (0.0073) and all of XN3's g = 4 gap (0.0145); XN3's g = 2 gap (0.0177).
DELTAS = (0.0, 0.0036, 0.005, 0.0073, 0.0145, 0.0177)
CONTROL_NS = (6, 8, 12)


def _arm(rng, mu, sigma, k):
    m = rng.gauss(mu, sigma / math.sqrt(k))
    s = sigma * math.sqrt(rng.gammavariate((k - 1) / 2.0, 2.0) / (k - 1))
    return m, s


def contrast_row(sigma_ref, sigma_g, delta, k=R.K, n_sim=N_SIM, tag=""):
    rng = random.Random(f"{SEED}/contrast/{tag}{sigma_ref}/{sigma_g}/{delta}/{k}")
    hit = {"NOISE": 0, "SHIFT": 0, "EQUIV": 0, "BEYOND": 0}
    for _ in range(n_sim):
        m0, s0 = _arm(rng, 0.0, sigma_ref, k)
        m1, s1 = _arm(rng, delta, sigma_g, k)
        c = R.contrast(m0, s0, m1, s1, k=k)
        hit["NOISE"] += c["reading"] == "NOISE"
        hit["SHIFT"] += c["SHIFT"]
        hit["EQUIV"] += c["EQUIV"]
        hit["BEYOND"] += c["BEYOND"]
    return {o: v / n_sim for o, v in hit.items()}


def control_row(sigma, delta, n, n_sim=N_SIM):
    return contrast_row(sigma, sigma, delta, k=n, n_sim=n_sim, tag="control/")["SHIFT"]


def joint(sigma, delta_f, delta_b, n=R.K_C, k=R.K, n_sim=N_SIM, sds=None):
    """The g = 4 answer and attribution. ``sds`` maps "F1", "F4", "B1", "B4" to each arm's sd (default ``sigma``)."""
    sds = sds or {a: sigma for a in ("F1", "F4", "B1", "B4")}
    rng = random.Random(f"{SEED}/joint/{sigma}/{delta_f}/{delta_b}/{n}/{k}/{sorted(sds.items())}")
    hit = {"VANISHES": 0, "STAYS": 0, "CONTROL_SHIFT": 0, "REDUCED": 0, "THE_ROUTER": 0}
    for _ in range(n_sim):
        m, s = {}, {}
        m["F1"], s["F1"] = _arm(rng, 0.0, sds["F1"], k)
        m["F4"], s["F4"] = _arm(rng, delta_f, sds["F4"], k)
        m["B1"], s["B1"] = _arm(rng, 0.0, sds["B1"], n)
        m["B4"], s["B4"] = _arm(rng, delta_b, sds["B4"], n)
        a = R.ANSWER[R.contrast(m["F1"], s["F1"], m["F4"], s["F4"], k=k)["reading"]]
        ctl = R.contrast(m["B1"], s["B1"], m["B4"], s["B4"], k=n)["SHIFT"]
        red = R.interaction(m, s, k, n)["reading"] == "REDUCED"
        hit["VANISHES"] += a == "VANISHES"
        hit["STAYS"] += a == "STAYS"
        hit["CONTROL_SHIFT"] += ctl
        hit["REDUCED"] += red
        hit["THE_ROUTER"] += a == "VANISHES" and ctl and red
    return {o: v / n_sim for o, v in hit.items()}


def table_contrast(n_sim=N_SIM):
    lines = []
    for sigma in SIGMAS:
        cells = []
        for d in DELTAS:
            p = contrast_row(sigma, sigma, d, n_sim=n_sim)
            cells.append(f"{p['NOISE']:.2f} {p['SHIFT']:.2f}")
        lines.append(f"| {sigma:.4f} | " + " | ".join(cells) + " |")
    return lines


def table_contrast_xn3_sds(n_sim=N_SIM):
    lines = []
    for g in (2, 4):
        cells = []
        for d in DELTAS:
            p = contrast_row(XN3_SD[1], XN3_SD[g], d, n_sim=n_sim, tag="xn3sd/")
            cells.append(f"{p['NOISE']:.2f} {p['SHIFT']:.2f}")
        lines.append(f"| XN3's sds, g = {g} | " + " | ".join(cells) + " |")
    return lines


def table_control(n_sim=N_SIM):
    lines = []
    for sigma in SIGMAS:
        cells = [f"{control_row(sigma, d, n, n_sim=n_sim):.2f}" for n in CONTROL_NS for d in (0.0, 0.0145)]
        lines.append(f"| {sigma:.4f} | " + " | ".join(cells) + " |")
    return lines


SCENARIOS = (("all of it", 0.0, 0.0145), ("half of it", 0.0073, 0.0145), ("none of it", 0.0145, 0.0145),
             ("no shift on the box", 0.0, 0.0))


def table_joint(n_sim=N_SIM):
    lines = []
    for name, df_, db in SCENARIOS:
        for sigma in SIGMAS:
            p = joint(sigma, df_, db, n_sim=n_sim)
            lines.append(f"| {name} | {sigma:.4f} | " + " | ".join(
                f"{p[o]:.2f}" for o in ("VANISHES", "STAYS", "CONTROL_SHIFT", "REDUCED", "THE_ROUTER")) + " |")
    sds = {"F1": XN3_SD[1], "F4": XN3_SD[4], "B1": XN3_SD[1], "B4": XN3_SD[4]}
    for name, df_, db in SCENARIOS[:3]:
        p = joint(None, df_, db, n_sim=n_sim, sds=sds)
        lines.append(f"| {name} | XN3's sds | " + " | ".join(
            f"{p[o]:.2f}" for o in ("VANISHES", "STAYS", "CONTROL_SHIFT", "REDUCED", "THE_ROUTER")) + " |")
    return lines


def main():
    print("primary contrast, K = 12, each cell P(NOISE) P(SHIFT); deltas", DELTAS)
    for line in table_contrast() + table_contrast_xn3_sds():
        print(line)
    print("the control's P(SHIFT): n =", CONTROL_NS, "each at delta 0 and 0.0145")
    for line in table_control():
        print(line)
    print("g = 4 jointly, K = n = 12: P(VANISHES) P(STAYS) P(control SHIFT) P(REDUCED) P(THE_ROUTER)")
    for line in table_joint():
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
