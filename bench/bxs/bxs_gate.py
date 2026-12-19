#!/usr/bin/env python3
"""bench/bxs/bxs_gate.py -- lane BXS's default gate G (bench/bxs/BXS-PREREG.md, "The rule"; #2307).

Reads the ``verdict.json`` BIX's reducer (``bench/bix/bix_reduce.py``, unchanged) wrote for this box and writes
``gate.json``; it never edits BIX's verdict.

- ``S1``: BIX's Q1 S (off1 over bpfx1, per draw). ``S4``: BIX's speed report's ``off/bpfx`` S at ``moe_group=4`` (per
  draw), with the off4 and bpfx4 self-pairs in [0.98, 1.02].
- **DEFAULT_ON** iff the verdict is VALID; Q1 is not UNTESTED; the off4 and bpfx4 self-pairs are in band;
  min(S1) >= 1.00 and min(S4) >= 1.00; and every check in ``CHECKS`` reads HELD.
- **STAY_OPT_IN** iff the verdict is VALID, every check is read (none UNTESTED), and min(S1) < 1.00 or min(S4) < 1.00 or
  a check reads FALSIFIED.
- **UNTESTED** otherwise.

Usage::

    python bxs_gate.py --verdict verdict.json --out gate.json
    python bxs_gate.py --self-test
"""
import argparse
import json
import sys

GATE_BAR = 1.00
SELF_LO, SELF_HI = 0.98, 1.02                          # BIX's self-pair band
CHECKS = ("P2", "P1", "P1x", "P1g_1", "P1g_4", "P1s_1", "P1s_4", "P3_1", "P3_4", "P4")


def _verdict_of(v, key):
    x = v.get(key)
    return x.get("verdict") if isinstance(x, dict) else None


def _draws(S):
    if not isinstance(S, dict) or set(S) != {"a", "b"} or not all(isinstance(S[x], (int, float)) for x in "ab"):
        return None
    return [float(S["a"]), float(S["b"])]


def gate(v):
    """G from BIX's verdict dict. Returns {"G": ..., "why": [...], "S1": ..., "S4": ..., "checks": {...}}."""
    out = {"bar": GATE_BAR, "self_pair_band": [SELF_LO, SELF_HI], "why": []}
    if not isinstance(v, dict) or v.get("verdict") != "VALID":
        out.update(G="UNTESTED", why=[f"BIX's verdict is {v.get('verdict') if isinstance(v, dict) else None!r}, not VALID"])
        return out
    q1 = v.get("Q1") if isinstance(v.get("Q1"), dict) else {}
    s1 = _draws(q1.get("S"))
    block4 = ((v.get("speed") or {}).get("4") or {})
    s4 = _draws(((block4.get("pairs") or {}).get("off/bpfx") or {}).get("S"))
    sp4 = block4.get("self_pairs") or {}
    checks = {k: _verdict_of(v, k) for k in CHECKS}
    out.update(S1=s1, S4=s4, Q1=q1.get("verdict"), self_pairs_4={a: sp4.get(a) for a in ("off4", "bpfx4")},
               checks=checks)
    untested = []
    if q1.get("verdict") in (None, "UNTESTED") or s1 is None:
        untested.append("Q1 is UNTESTED or its S is missing")
    for a in ("off4", "bpfx4"):
        x = sp4.get(a)
        if not isinstance(x, (int, float)) or not SELF_LO <= x <= SELF_HI:
            untested.append(f"{a}'s self-pair {x!r} is outside [{SELF_LO}, {SELF_HI}]")
    if s4 is None:
        untested.append("S4 (off/bpfx at moe_group=4) is missing")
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


def _fake(s1=(1.10, 1.11), s4=(1.05, 1.06), sp4=(1.0, 1.0), verdict="VALID", q1="NO_GAIN", **checks):
    v = {"verdict": verdict, "Q1": {"verdict": q1, "S": {"a": s1[0], "b": s1[1]}},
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
    for b in bad:
        print("SELF-TEST FAIL", b)
    print(f"bxs_gate self-test: {len(cases) + 2 - len(bad)}/{len(cases) + 2} {'OK' if not bad else 'FAILED'}")
    return 0 if not bad else 1


def main(argv=None):
    p = argparse.ArgumentParser(prog="bxs_gate.py")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--verdict")
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if not a.verdict or not a.out:
        p.error("--verdict and --out are required")
    with open(a.verdict) as f:
        v = json.load(f)
    g = gate(v)
    with open(a.out, "w") as f:
        json.dump(g, f, indent=1, sort_keys=True)
    print("BXS_GATE " + json.dumps({"G": g["G"], "S1": g.get("S1"), "S4": g.get("S4"), "why": g["why"][:6]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
