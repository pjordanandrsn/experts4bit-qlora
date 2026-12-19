#!/usr/bin/env python3
"""bench/bxs/bxs_gate.py -- lane BXS's default gate G (bench/bxs/BXS-PREREG.md, "The rule", and Amendment 1; #2307).

Reads the ``verdict.json`` BIX's reducer (``bench/bix/bix_reduce.py``, unchanged) wrote for this box and writes
``gate.json``; it never edits BIX's verdict.

- ``S1``: BIX's Q1 S (off1 over bpfx1, per draw). ``S4``: BIX's speed report's ``off/bpfx`` S at ``moe_group=4`` (per
  draw), with the off4 and bpfx4 self-pairs in [0.98, 1.02].
- **DEFAULT_ON** iff the verdict is VALID; Q1 is not UNTESTED; the off4 and bpfx4 self-pairs are in band;
  min(S1) >= 1.00 and min(S4) >= 1.00; and every check in ``CHECKS`` reads HELD.
- **STAY_OPT_IN** iff the verdict is VALID, every check is read (none UNTESTED), and min(S1) < 1.00 or min(S4) < 1.00 or
  a check reads FALSIFIED.
- **UNTESTED** otherwise.

Amendment 1: a number is read only if it is finite, above 0 and not a boolean (every S draw and self-pair); Q1's verdict
must be LICENSED, NO_GAIN or SLOWER; Q1's own off1 and bpfx1 self-pairs are checked against the band; and the runner's
memory forensics (``mem_forensics.json``) with an ``oom_kill`` delta above 0 make the BXS reading VOID (G UNTESTED).

Usage::

    python bxs_gate.py --verdict verdict.json --forensics mem_forensics.json --out gate.json
    python bxs_gate.py --self-test
"""
import argparse
import json
import math
import sys

GATE_BAR = 1.00
SELF_LO, SELF_HI = 0.98, 1.02                          # BIX's self-pair band
CHECKS = ("P2", "P1", "P1x", "P1g_1", "P1g_4", "P1s_1", "P1s_4", "P3_1", "P3_4", "P4")
Q1_READ = ("LICENSED", "NO_GAIN", "SLOWER")             # Amendment 1, A1.3: the Q1 verdicts G reads


def _num(x):
    """A number G may read (Amendment 1, A1.3): finite, above 0, not a boolean."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def _verdict_of(v, key):
    x = v.get(key)
    return x.get("verdict") if isinstance(x, dict) else None


def _draws(S):
    if not isinstance(S, dict) or set(S) != {"a", "b"} or not all(_num(S[x]) for x in "ab"):
        return None
    return [float(S["a"]), float(S["b"])]


def oom_kills(forensics):
    """The oom_kill delta the runner recorded around the box script, or None when it could not be read."""
    if not isinstance(forensics, dict):
        return None
    d = forensics.get("oom_kill_delta")
    return d if isinstance(d, int) and not isinstance(d, bool) else None


def gate(v, forensics=None):
    """G from BIX's verdict dict (and the runner's memory forensics). Returns {"G": ..., "reading": ..., "why": [...],
    "S1": ..., "S4": ..., "checks": {...}}."""
    out = {"bar": GATE_BAR, "self_pair_band": [SELF_LO, SELF_HI], "why": [], "reading": "VALID",
           "oom_kill_delta": oom_kills(forensics)}
    if (out["oom_kill_delta"] or 0) > 0:
        out.update(G="UNTESTED", reading="VOID",
                   why=[f"VOID: the box's memory cgroup recorded {out['oom_kill_delta']} oom_kill(s) (Amendment 1, A1.1)"])
        return out
    if not isinstance(v, dict) or v.get("verdict") != "VALID":
        out["reading"] = "VOID"
        out.update(G="UNTESTED", why=[f"BIX's verdict is {v.get('verdict') if isinstance(v, dict) else None!r}, not VALID"])
        return out
    q1 = v.get("Q1") if isinstance(v.get("Q1"), dict) else {}
    s1 = _draws(q1.get("S"))
    block4 = ((v.get("speed") or {}).get("4") or {})
    s4 = _draws(((block4.get("pairs") or {}).get("off/bpfx") or {}).get("S"))
    sp4 = block4.get("self_pairs") or {}
    checks = {k: _verdict_of(v, k) for k in CHECKS}
    sp1 = q1.get("self_pairs") if isinstance(q1.get("self_pairs"), dict) else {}
    out.update(S1=s1, S4=s4, Q1=q1.get("verdict"), self_pairs_1={a: sp1.get(a) for a in ("off1", "bpfx1")},
               self_pairs_4={a: sp4.get(a) for a in ("off4", "bpfx4")}, checks=checks)
    untested = []
    if q1.get("verdict") not in Q1_READ:
        untested.append(f"Q1 reads {q1.get('verdict')!r}, not one of {', '.join(Q1_READ)}")
    if s1 is None:
        untested.append("Q1's S is missing or not two finite positive draws")
    for a, x in [(a, sp1.get(a)) for a in ("off1", "bpfx1")] + [(a, sp4.get(a)) for a in ("off4", "bpfx4")]:
        if not _num(x) or not SELF_LO <= x <= SELF_HI:
            untested.append(f"{a}'s self-pair {x!r} is not a number in [{SELF_LO}, {SELF_HI}]")
    if s4 is None:
        untested.append("S4 (off/bpfx at moe_group=4) is missing or not two finite positive draws")
    for k, x in checks.items():
        if x not in ("HELD", "FALSIFIED"):
            untested.append(f"{k} reads {x!r}")
    if untested:
        out.update(G="UNTESTED", why=untested)
        return out
    slower = [f"min(S{g}) = {min(s):.4f} < {GATE_BAR}" for g, s in (("1", s1), ("4", s4)) if min(s) < GATE_BAR]
    falsified = [f"{k} FALSIFIED" for k, x in checks.items() if x == "FALSIFIED"]
    if slower or falsified:
        out.update(G="STAY_OPT_IN", why=slower + falsified)
    else:
        out.update(G="DEFAULT_ON", why=[f"min(S1) = {min(s1):.4f}, min(S4) = {min(s4):.4f}, every check HELD"])
    return out


def _fake(s1=(1.10, 1.11), s4=(1.05, 1.06), sp4=(1.0, 1.0), sp1=(1.0, 1.0), verdict="VALID", q1="NO_GAIN", **checks):
    v = {"verdict": verdict, "Q1": {"verdict": q1, "S": {"a": s1[0], "b": s1[1]},
                                    "self_pairs": {"off1": sp1[0], "bpfx1": sp1[1]}},
         "speed": {"4": {"pairs": {"off/bpfx": {"S": {"a": s4[0], "b": s4[1]}}},
                         "self_pairs": {"off4": sp4[0], "bpfx4": sp4[1]}}}}
    for k in CHECKS:
        v[k] = {"verdict": checks.get(k, "HELD")}
    return v


def self_test():
    cases = [
        ("both gain, all held", _fake(), "DEFAULT_ON"),
        ("licensed", _fake(q1="LICENSED", s1=(1.16, 1.17)), "DEFAULT_ON"),
        ("exactly 1.00 at both", _fake(s1=(1.0, 1.0), s4=(1.0, 1.0)), "DEFAULT_ON"),
        ("one draw at g=1 slower", _fake(s1=(0.999, 1.02)), "STAY_OPT_IN"),
        ("g=4 slower", _fake(s4=(0.99, 0.995)), "STAY_OPT_IN"),
        ("Q1 SLOWER", _fake(q1="SLOWER", s1=(0.97, 0.975)), "STAY_OPT_IN"),
        ("an identity check falsified", _fake(P1g_4="FALSIFIED"), "STAY_OPT_IN"),
        ("P2 falsified", _fake(P2="FALSIFIED"), "STAY_OPT_IN"),
        ("Q1 untested (self-pairs)", _fake(q1="UNTESTED"), "UNTESTED"),
        ("g=4 self-pair out of band", _fake(sp4=(1.03, 1.0)), "UNTESTED"),
        ("g=4 self-pair low", _fake(sp4=(1.0, 0.979)), "UNTESTED"),
        ("a check untested", _fake(P3_1="UNTESTED"), "UNTESTED"),
        ("a check missing", _fake(P4=None), "UNTESTED"),
        ("VOID verdict", _fake(verdict="VOID"), "UNTESTED"),
        ("untested beats slower", _fake(s1=(0.9, 0.9), P1="UNTESTED"), "UNTESTED"),
        ("Q1 REFUSED_MEMORY (not a read verdict)", _fake(q1="REFUSED_MEMORY"), "UNTESTED"),
        ("Q1 verdict missing", _fake(q1=None), "UNTESTED"),
        ("Q1 off1 self-pair out of band", _fake(sp1=(1.025, 1.0)), "UNTESTED"),
        ("Q1 bpfx1 self-pair missing", _fake(sp1=(1.0, None)), "UNTESTED"),
        ("an S draw is NaN", _fake(s1=(float("nan"), 1.1)), "UNTESTED"),
        ("an S draw is infinite", _fake(s4=(float("inf"), 1.1)), "UNTESTED"),
        ("an S draw is a boolean", _fake(s1=(True, True)), "UNTESTED"),
        ("an S draw is zero", _fake(s4=(0.0, 1.1)), "UNTESTED"),
        ("a self-pair is a boolean", _fake(sp4=(True, 1.0)), "UNTESTED"),
        ("a self-pair is NaN", _fake(sp1=(float("nan"), 1.0)), "UNTESTED"),
        ("BIX's REFUSED_MEMORY verdict", _fake(verdict="REFUSED_MEMORY"), "UNTESTED"),
    ]
    bad = []
    for name, v, want in cases:
        got = gate(v)["G"]
        if got != want:
            bad.append(f"{name}: got {got}, want {want}")
    v = _fake()
    del v["speed"]["4"]["pairs"]["off/bpfx"]
    if gate(v)["G"] != "UNTESTED":
        bad.append("S4 missing: not UNTESTED")
    if gate(None)["G"] != "UNTESTED":
        bad.append("no verdict: not UNTESTED")
    g = gate(_fake(), {"oom_kill_delta": 1})
    if g["G"] != "UNTESTED" or g["reading"] != "VOID":
        bad.append("an oom_kill: not VOID / UNTESTED")
    for f in ({"oom_kill_delta": 0}, {"oom_kill_delta": None}, {}, None):
        if gate(_fake(), f)["G"] != "DEFAULT_ON":
            bad.append(f"forensics {f!r}: not DEFAULT_ON")
    if gate(_fake(), {"oom_kill_delta": True})["G"] != "DEFAULT_ON":
        bad.append("a boolean oom_kill delta is read as a count")
    n_extra = 7
    for b in bad:
        print("SELF-TEST FAIL", b)
    print(f"bxs_gate self-test: {len(cases) + 2 + n_extra - len(bad)}/{len(cases) + 2 + n_extra} {'OK' if not bad else 'FAILED'}")
    return 0 if not bad else 1


def main(argv=None):
    p = argparse.ArgumentParser(prog="bxs_gate.py")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--verdict")
    p.add_argument("--forensics", help="the runner's mem_forensics.json (Amendment 1, A1.1); unreadable is recorded, not VOID")
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if not a.verdict or not a.out:
        p.error("--verdict and --out are required")
    with open(a.verdict) as f:
        v = json.load(f)
    forensics = None
    if a.forensics:
        try:
            with open(a.forensics) as f:
                forensics = json.load(f)
        except (OSError, ValueError):
            forensics = None
    g = gate(v, forensics)
    with open(a.out, "w") as f:
        json.dump(g, f, indent=1, sort_keys=True)
    print("BXS_GATE " + json.dumps({"G": g["G"], "reading": g["reading"], "S1": g.get("S1"), "S4": g.get("S4"),
                                     "oom_kill_delta": g["oom_kill_delta"], "why": g["why"][:6]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
