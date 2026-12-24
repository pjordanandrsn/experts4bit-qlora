#!/usr/bin/env python3
"""rgp_reduce.py -- lane RGP's reducer (bench/rgp/RGP-PREREG.md, "The rule"). Reads ``reading.json`` (rgp_box.py) from ``--dir``
and writes ``verdict.json``. A pure function of the record: P1 and P4 read the probe, P2, P3, P5 and P6 the speed run. A value that is
missing, not finite or not possible (NaN, an empty loss list, a zero peak, no gradient, adapters that never moved) makes the
prediction that reads it UNTESTED: two broken arms that agree are not an identity.

    python rgp_reduce.py --dir DIR --out verdict.json
    python rgp_reduce.py --self-test
"""
import argparse
import copy
import hashlib
import json
import math
import os
import statistics
import sys

ARMS = ("1off", "1on", "Ron", "4on")
ROWS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
N_LAYERS, ACCUM, WARM, TIMED, PROBE_STEPS = 48, 4, 2, 16, 4
PROBE = ("A_1", "D_1", "A_2", "D_2", "N_1", "B_1", "C_1")
S_LICENSED, S_FALSIFIED = 1.03, 1.01                         # P2, both draws
SELF_LO, SELF_HI = 0.98, 1.02                                # RPX's self-pair band
MEM_BAR = 256 * 2 ** 20                                      # P6
SYNC_SAVED = N_LAYERS * (ACCUM - 1)                          # P5: 144 forward reads
RECIPE = {"seq": 2048, "mb_rows": 2, "accum": ACCUM, "warm": WARM, "timed": TIMED, "seed": 3407, "lr": 2e-4, "r": 16, "alpha": 16,
          "arms": {"1off": [{}, False], "1on": [{}, True], "Ron": [{"route_group": 4}, True], "4on": [{"moe_group": 4}, True]},
          "probe_steps": PROBE_STEPS, "probe": [["A_1", {}, True], ["D_1", {"route_group": 4}, True], ["A_2", {}, True],
                                                ["D_2", {"route_group": 4}, True], ["N_1", {"route_group": 4}, False],
                                                ["B_1", {"moe_group": 4}, True], ["C_1", {"moe_group": 4}, True]]}
PINS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "gnf4": "0.51.0",
        "gnf4_commit": "30adb1bfa76f95f9ce4a4c29734b8f36de907eca",
        "model_revision": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", "cublas_workspace_config": ":4096:8"}


def order(s):
    row, (first, second) = ROWS[s % 4], ("ab" if (s // 4) % 2 == 0 else "ba")
    return [(ARMS[i], first) for i in row] + [(ARMS[i], second) for i in reversed(row)]


def counts(kind, reuse=True, n=N_LAYERS, m=ACCUM):
    """The counters one step must show: ``kind`` ``1`` (``moe_group=1``), ``R`` (``route_group=M``) or ``4`` (``moe_group=M``)."""
    groups = n * (1 if kind == "4" else m)
    c = {"built": groups * (1 if reuse else 2), "recorded": groups * reuse, "reused": groups * reuse, "fresh": 0,
         "shape_fallback": 0, "checks": int(reuse), "mismatches": 0, "shared_builds": 0, "shared_plans": 0, "dispatches": 0,
         "micro_batches": 0}
    if kind == "R":
        c |= {"shared_builds": n, "shared_plans": n * m}
    if kind == "4":
        c |= {"dispatches": 2 * n, "micro_batches": 2 * n * m}
    return c


def arm_counts(arm, n=N_LAYERS):
    return counts(arm[0], arm.endswith("on"), n)


def probe_counts(tag, n=N_LAYERS):
    c = counts({"A": "1", "D": "R", "N": "R", "B": "4", "C": "4"}[tag[0]], tag[0] != "N", n)
    return c | {"dispatches": 0, "micro_batches": 0} if tag[0] == "C" else c          # arm C's unit is the kit's, uncounted


def positive(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def count(x):
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def sha256(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def losses_ok(xs):
    """One finite positive loss a micro-batch, as ``float.hex`` writes it."""
    try:
        return isinstance(xs, list) and len(xs) == ACCUM and all(positive(float.fromhex(x)) for x in xs)
    except (TypeError, ValueError, OverflowError):
        return False


def routes_ok(r, n):
    return (isinstance(r, dict) and all(count(r.get(k)) for k in ("decisions", "own", "of", "rows_moved")) and r["of"] > 0 and r["of"] % n == 0
            and r["own"] <= r["decisions"] <= r["of"] and r["decisions"] - r["own"] <= r["rows_moved"] <= r["of"])


def moved(arm):
    """A route decision or a router input row that is not the reference's, at any step."""
    return any(s["routes"]["decisions"] or s["routes"]["rows_moved"] for s in arm["steps"])


def void_terms(rec, n=N_LAYERS):
    bad, v = [], rec.get("versions") or {}
    bad += [f"off-pin: {k} is {v.get(k)!r}, registered {want!r}" for k, want in PINS.items() if v.get(k) != want]
    if v.get("cc") != [12, 0]:
        bad.append(f"compute capability {v.get('cc')!r}, registered [12, 0]")
    if not v.get("e4b_commit") or v.get("e4b_commit") != v.get("e4b_sha_env"):
        bad.append(f"installed e4b {v.get('e4b_commit')!r} is not the run's {v.get('e4b_sha_env')!r}")
    if rec.get("recipe") != RECIPE:
        bad.append(f"the recipe is not the registered one: {rec.get('recipe')!r}")
    if rec.get("smoke"):
        bad.append("a CPU rehearsal is never a reading")
    for k in ("n_fast", "n_offloaded"):
        if rec.get(k) != n:
            bad.append(f"{k} is {rec.get(k)}, not {n}")
    warm = rec.get("warm") or {}
    if warm.get("error") or "error" not in warm:
        bad.append(f"the warm-up raised or left no record: {warm.get('error')}")
    return bad


def identity(probe, tags, n=N_LAYERS):
    """(verdict, reason) for ``tags`` against ``A_1``: the losses' and gradients' bytes at every step and the final adapters.
    UNTESTED unless ``A_2`` is ``A_1`` and every arm started from the snapshot and shows its registered counters."""
    if not probe or probe.get("error"):
        return "UNTESTED", f"the probe did not run: {(probe or {}).get('error')}"
    arms = probe.get("arms") or {}

    def seq(r):
        return [(s["losses_hex"], s["grad_sha"]) for s in r["steps"]], r["end"]
    for t in ("A_1", "A_2", *tags):
        r = arms.get(t) or {}
        if r.get("error") or len(r.get("steps") or []) != PROBE_STEPS or not r.get("end"):
            return "UNTESTED", f"{t} is incomplete: {r.get('error')}"
        if not sha256(r.get("start")) or r["start"] != arms["A_1"].get("start"):
            return "UNTESTED", f"{t} did not start from the snapshot"
        if not sha256(r["end"]) or r["end"] == r["start"]:
            return "UNTESTED", f"{t}'s adapters did not train"
        for s, st in enumerate(r["steps"]):
            if st.get("guarded") is not False or st.get("counters") != probe_counts(t, n):
                return "UNTESTED", f"{t} step {s}: a guard ran, or the counters are {st.get('counters')}, not {probe_counts(t, n)}"
            if not (losses_ok(st.get("losses_hex")) and sha256(st.get("grad_sha")) and positive(st.get("grad_abs_sum"))
                    and routes_ok(st.get("routes"), n) and st["routes"]["of"] == arms["A_1"]["steps"][s]["routes"]["of"]):
                return "UNTESTED", f"{t} step {s}: a loss, gradient or route count is missing or not possible"
    if seq(arms["A_1"]) != seq(arms["A_2"]):
        return "UNTESTED", "the reference does not reproduce itself (A_2 is not A_1)"
    if moved(arms["A_2"]):
        return "UNTESTED", "the reference does not reproduce its own routes"
    diff = [t for t in tags if seq(arms[t]) != seq(arms["A_1"]) or moved(arms[t])]
    return ("FALSIFIED", f"{diff} differ from A_1 in bytes") if diff else ("HELD", "")


def attribution(probe, n=N_LAYERS):
    """P4: what is left of B's route changes when the router alone is ungrouped (C)."""
    why = identity(probe, ("B_1", "C_1"), n)                 # its preconditions; B and C are expected to differ
    if why[0] == "UNTESTED":
        return {"verdict": "UNTESTED", "reason": why[1]}
    dec, own = ({t: [s["routes"][k] for s in probe["arms"][t]["steps"]] for t in ("A_2", "B_1", "C_1")} for k in ("decisions", "own"))
    b, c = dec["B_1"], dec["C_1"]
    a0, c0 = probe["arms"]["A_1"]["steps"][0], probe["arms"]["C_1"]["steps"][0]
    same = c0["losses_hex"] == a0["losses_hex"] and not c0["routes"]["rows_moved"]
    if not any(b):
        v = "NOTHING_TO_ATTRIBUTE"
    elif c[0] or not same:                                   # the adapters start at zero, so they cannot have moved a value
        v = "FORWARD_PRODUCT_TOO"                            # at the first step: a merged frozen product did
    else:
        v = "ROUTER_AND_ADAPTERS" if any(c) else "ROUTER_ONLY"
    return {"verdict": v, "decisions": dec, "own": own, "of": probe["arms"]["A_1"]["steps"][0]["routes"]["of"],
            "C_step0_losses_equal": c0["losses_hex"] == a0["losses_hex"], "C_step0_rows_moved": c0["routes"]["rows_moved"]}


def reads(rec):
    """P5, from the warm-up's sync census alone."""
    warm = rec.get("warm") or {}
    sy = warm.get("syncs") or {}
    if warm.get("census_error") or set(sy) != set(ARMS) or not all(count(v) and v for v in sy.values()):
        return {"verdict": "UNTESTED", "reason": f"the census is {sy}, error {warm.get('census_error')}"}
    saved = sy["1on"] - sy["Ron"]
    return {"verdict": "HELD" if saved == SYNC_SAVED else "FALSIFIED", "saved": saved, "syncs": sy}


def speed(rec, n=N_LAYERS):
    """P2, P3 and P6, or UNTESTED with the reason. P6 needs the registered steps, not their walls or losses."""
    sp, out = rec.get("speed") or {}, {}
    steps = sp.get("steps") or []

    def untested(why, keys=("P2", "P3", "P6")):
        return {**out, **{k: {"verdict": "UNTESTED", "reason": why} for k in keys}}
    if sp.get("error") or len(steps) != WARM + TIMED:
        return untested(f"the speed run is incomplete: {len(steps)} steps, error {sp.get('error')}")
    for s, st in enumerate(steps):
        if [(p.get("arm"), p.get("draw")) for p in st.get("presentations") or []] != order(s):
            return untested(f"step {s} is not in the registered order")
        for p in st["presentations"]:
            if p.get("counters") != arm_counts(p["arm"], n):
                return untested(f"step {s} {p['arm']}_{p['draw']}: counters {p.get('counters')}, not {arm_counts(p['arm'], n)}")
    wall, peak = {}, {}
    for st in steps[WARM:]:
        for p in st["presentations"]:
            wall.setdefault((p["arm"], p["draw"]), []).append(p.get("wall_s"))
            peak.setdefault(p["arm"], []).append(p.get("peak_alloc"))
    if not all(positive(x) for xs in peak.values() for x in xs):
        out["P6"] = {"verdict": "UNTESTED", "reason": "a peak is missing or not possible"}
    else:
        top = {a: max(xs) for a, xs in peak.items()}
        out["P6"] = {"verdict": "HELD" if top["Ron"] - top["1on"] <= MEM_BAR else "FALSIFIED",
                     "delta_mib": (top["Ron"] - top["1on"]) / 2 ** 20, "delta_4on_mib": (top["4on"] - top["1on"]) / 2 ** 20}
    for s, st in enumerate(steps):
        for p in st["presentations"]:
            if not (positive(p.get("wall_s")) and losses_ok(p.get("losses_hex"))):
                return untested(f"step {s} {p['arm']}_{p['draw']}: a wall or loss is missing or not possible", ("P2", "P3"))
    out["same_losses_steps"] = [len({tuple(p["losses_hex"]) for p in st["presentations"] if p["arm"] != "4on"}) == 1
                                for st in steps]              # REPORTING: the default mode's own bytes
    med = statistics.median

    def ratio(a, b, d):
        return med([x / y for x, y in zip(wall[(a, d)], wall[(b, d)])])
    out["medians_s"] = {f"{a}_{d}": med(w) for (a, d), w in sorted(wall.items())}
    out["self_pairs"] = {a: med([y / x for x, y in zip(wall[(a, "a")], wall[(a, "b")])]) for a in ARMS}
    if not all(SELF_LO <= v <= SELF_HI for v in out["self_pairs"].values()):
        out["P2"] = out["P3"] = {"verdict": "UNTESTED", "reason": f"a self-pair is outside [{SELF_LO}, {SELF_HI}]"}
        return out
    S = {d: ratio("1on", "Ron", d) for d in "ab"}
    v = "LICENSED" if min(S.values()) >= S_LICENSED else "FALSIFIED" if max(S.values()) < S_FALSIFIED else "INCONCLUSIVE"
    out["P2"] = {"verdict": v, "S_D": S}
    kept = {}
    for d in "ab":
        gain = med([x - y for x, y in zip(wall[("1on", d)], wall[("4on", d)])])
        kept[d] = med([x - y for x, y in zip(wall[("1on", d)], wall[("Ron", d)])]) / gain if gain > 0 else None
    out["P3"] = {"verdict": "REPORTED", "kept": kept, "S_4on": {d: ratio("1on", "4on", d) for d in "ab"},
                 "S_both_opt_ins": {d: ratio("1off", "Ron", d) for d in "ab"}}
    return out


def reduce(rec, n=N_LAYERS):
    void = void_terms(rec, n)
    p1 = identity(rec.get("probe"), ("D_1", "D_2", "N_1"), n)
    out = {"lane": "RGP", "verdict": "VOID" if void else "VALID", "reasons": void,
           "P1": {"verdict": p1[0], "reason": p1[1]}, "P4": attribution(rec.get("probe"), n), "P5": reads(rec), **speed(rec, n)}
    out["claim"] = "S_D" if not void and p1[0] == "HELD" and out["P2"]["verdict"] == "LICENSED" else None    # exact AND faster
    if void:                                                 # what was read is kept, and licenses nothing
        for k in ("P1", "P2", "P3", "P4", "P5", "P6"):
            out[k] = {"verdict": "VOID", "read": out[k]}
    return out


def fake(n=N_LAYERS):
    """A record a healthy box would write (for the self-test and the kit's tests)."""
    base = {"1off": 3.0, "1on": 2.6, "Ron": 2.4, "4on": 2.0}
    sha = "a" * 40

    def digest(*x):
        return hashlib.sha256(repr(x).encode()).hexdigest()

    def losses(*x):
        return [(2.0 + int(digest(m, *x)[:6], 16) / 2 ** 30).hex() for m in range(ACCUM)]
    def st(tag, s):
        moved = {"B": [40, 90, 200, 400], "C": [0, 30, 60, 90]}.get(tag[0], [0] * 4)[s]
        name = tag[0] if tag[0] in "BC" else "A"
        first = "A" if name == "C" and s == 0 else name
        return {"losses_hex": losses(first, s), "grad_sha": digest(name, s), "grad_abs_sum": 1.5, "guarded": False,
                "counters": probe_counts(tag, n), "routes": {"decisions": moved, "slots": moved, "own": min(moved, 5),
                                                             "rows_moved": moved, "of": 1000 * n, "first_layer": 0}}
    return {"versions": {**PINS, "cc": [12, 0], "e4b_commit": sha, "e4b_sha_env": sha}, "n_fast": n, "n_offloaded": n, "smoke": False,
            "recipe": RECIPE,
            "warm": {"error": None, "syncs": {"1off": 409, "1on": 217, "Ron": 73, "4on": 73}},
            "speed": {"error": None, "steps": [{"step": s, "presentations": [
                {"arm": a, "draw": d, "wall_s": base[a] * (1 + 0.001 * (s % 3)), "peak_alloc": 8 * 2 ** 30, "losses_hex": losses("speed", s),
                 "counters": arm_counts(a, n)} for a, d in order(s)]} for s in range(WARM + TIMED)]},
            "probe": {"error": None, "arms": {t: {"tag": t, "start": digest("s"), "end": digest(t[0] if t[0] in "BC" else "A"),
                                                  "steps": [st(t, s) for s in range(PROBE_STEPS)]} for t in PROBE}}}


def self_test():
    ok = reduce(fake())
    assert (ok["verdict"], *(ok[f"P{i}"]["verdict"] for i in range(1, 7))) == (
        "VALID", "HELD", "LICENSED", "REPORTED", "ROUTER_AND_ADAPTERS", "HELD", "HELD"), ok
    assert abs(ok["P3"]["kept"]["a"] - 0.2 / 0.6) < 1e-9 and ok["P4"]["C_step0_losses_equal"]

    def after(change):
        rec = copy.deepcopy(fake())
        change(rec)
        return reduce(rec)

    def scale(arm, f, draw="ab"):
        def go(rec):
            for s in rec["speed"]["steps"]:
                for p in s["presentations"]:
                    if p["arm"] == arm and p["draw"] in draw:
                        p["wall_s"] *= f
        return go

    def arm(tag, s, key, value):
        return lambda rec: rec["probe"]["arms"][tag]["steps"][s].__setitem__(key, value)

    def routes(tag, s, v):
        return lambda rec: rec["probe"]["arms"][tag]["steps"][s]["routes"].update(decisions=v, own=v)

    def all_routes(tag, v):
        return lambda rec: [routes(tag, s, v)(rec) for s in range(PROBE_STEPS)]
    nan = float("nan")

    def every(arm_, key, value):
        return lambda rec: [p.__setitem__(key, value) for s in rec["speed"]["steps"] for p in s["presentations"] if p["arm"] == arm_]

    def all_probe(change):
        return lambda rec: [change(a) for a in rec["probe"]["arms"].values()]

    def all_steps(key, value):
        return all_probe(lambda a: [s.__setitem__(key, value) for s in a["steps"]])
    # Broken alike in every arm, or half written: nothing that reads them may say HELD, LICENSED or name a cause.
    broken = [
        (all_steps("losses_hex", ["nan"] * ACCUM), "P1 P4"), (all_steps("losses_hex", []), "P1 P4"), (all_steps("grad_sha", None), "P1 P4"),
        (all_steps("grad_abs_sum", nan), "P1 P4"), (all_steps("grad_abs_sum", None), "P1 P4"), (all_steps("grad_abs_sum", 0.0), "P1 P4"),
        (all_probe(lambda a: a.__setitem__("end", a["start"])), "P1 P4"), (all_probe(lambda a: a.pop("end")), "P1 P4"),
        (all_probe(lambda a: a["steps"].pop()), "P1 P4"), (all_probe(lambda a: a["steps"].clear()), "P1 P4"),
        (all_probe(lambda a: [s.pop("routes") for s in a["steps"]]), "P1 P4"),
        (all_probe(lambda a: [s["routes"].__setitem__("of", 0) for s in a["steps"]]), "P1 P4"), (routes("C_1", 1, nan), "P4"),
        *((lambda rec, t=t: rec["probe"]["arms"].pop(t), "P1 P4" if t[0] == "A" else "P1" if t[0] in "DN" else "P4") for t in PROBE),
        *((lambda rec, t=t: rec["probe"]["arms"][t].__setitem__("error", {"type": "X"}), "P1 P4" if t[0] == "A" else "P1" if t[0] in "DN" else "P4")
          for t in PROBE),
        (lambda rec: rec["probe"]["arms"]["A_2"]["steps"][1]["routes"].update(rows_moved=900), "P1 P4"),
        (lambda rec: rec["probe"]["arms"]["C_1"]["steps"][2]["routes"].update(own=0, rows_moved=0), "P4"),   # moved by nothing
        (lambda rec: rec.pop("probe"), "P1 P4"), (lambda rec: rec.__setitem__("speed", None), "P2 P3 P6"),
        (lambda rec: rec["speed"].__setitem__("error", {"type": "OOM"}), "P2 P3 P6"),
        (lambda rec: rec["warm"].__setitem__("census_error", {"type": "X"}), "P5"),
        *((every(a, "wall_s", v), "P2 P3") for a in ARMS for v in (nan, math.inf, 0.0, -1.0, None)),
        *((every(a, "peak_alloc", v), "P6") for a in ARMS for v in (nan, 0, None)),
        (lambda rec: (rec["warm"]["syncs"].pop("4on"), rec["warm"].__setitem__("census_error", {"type": "X"})), "P5"),
        *((lambda rec, a=a: [s.__setitem__("presentations", [p for p in s["presentations"] if p["arm"] != a])
                             for s in rec["speed"]["steps"]], "P2 P3 P6") for a in ARMS),
        (lambda rec: rec["speed"]["steps"][9]["presentations"][2].__setitem__("wall_s", nan), "P2 P3"),
        (lambda rec: rec["speed"]["steps"][9]["presentations"][2].pop("wall_s"), "P2 P3"),
        (every("1on", "losses_hex", ["nan"] * ACCUM), "P2 P3"),
        *((lambda rec, v=v: rec["warm"]["syncs"].__setitem__("Ron", v), "P5") for v in (nan, 0, None)),
    ]
    for i, (change, keys) in enumerate(broken):
        got = after(change)
        for k in keys.split():
            assert got[k]["verdict"] == "UNTESTED", ("broken", i, k, got[k])
        for k in {"P1", "P2", "P3", "P4", "P5", "P6"} - set(keys.split()):     # and costs nothing that does not read it
            assert got[k]["verdict"] == ok[k]["verdict"], ("collateral", i, keys, k, got[k])
        assert got["claim"] is None or not {"P1", "P2"} & set(keys.split()), ("broken", i, got["claim"])
    for change in (lambda rec: rec.clear(), lambda rec: rec.pop("warm"), lambda rec: rec.pop("recipe"), lambda rec: rec.pop("versions")):
        got = after(change)
        assert got["verdict"] == "VOID" and got["claim"] is None and all(got[f"P{i}"]["verdict"] == "VOID" for i in range(1, 7))
    assert ok["claim"] == "S_D" and after(arm("D_1", 2, "grad_sha", "0" * 64))["claim"] is None      # not exact: no speed claim
    cases = [
        (lambda r: r["versions"].__setitem__("torch", "2.9"), "P1", "VOID"),
        (lambda r: r.__setitem__("n_fast", 47), "P2", "VOID"),
        (lambda r: r["warm"].__setitem__("error", {"type": "X"}), "P4", "VOID"),
        (arm("D_1", 2, "grad_sha", "0" * 64), "P1", "FALSIFIED"),
        (arm("N_1", 0, "losses_hex", [(2.5).hex()] * ACCUM), "P1", "FALSIFIED"),
        (lambda r: r["probe"]["arms"]["D_2"].__setitem__("end", "0" * 64), "P1", "FALSIFIED"),
        (routes("D_1", 3, 1), "P1", "FALSIFIED"),
        (lambda r: r["probe"]["arms"]["D_1"]["steps"][0]["routes"].update(rows_moved=900), "P1", "FALSIFIED"),
        (arm("A_2", 3, "grad_sha", "0" * 64), "P1", "UNTESTED"),
        (arm("A_2", 3, "grad_sha", "0" * 64), "P4", "UNTESTED"),
        (routes("A_2", 1, 2), "P1", "UNTESTED"),
        (arm("D_1", 1, "guarded", True), "P1", "UNTESTED"),
        (arm("D_1", 1, "counters", counts("1")), "P1", "UNTESTED"),               # D that shared nothing is not D
        (lambda r: r["probe"].__setitem__("error", {"type": "X"}), "P1", "UNTESTED"),
        (scale("Ron", 1.07), "P2", "INCONCLUSIVE"), (scale("Ron", 1.09), "P2", "FALSIFIED"),
        (scale("Ron", 1.03, "a"), "P2", "UNTESTED"),                              # its own two draws disagree
        (lambda r: r["speed"]["steps"].pop(), "P2", "UNTESTED"),
        (lambda r: r["speed"]["steps"][3]["presentations"].reverse(), "P2", "UNTESTED"),
        (lambda r: r["speed"]["steps"][5]["presentations"][0]["counters"].__setitem__("built", 1), "P2", "UNTESTED"),
        (lambda r: r["warm"]["syncs"].__setitem__("Ron", 80), "P5", "FALSIFIED"),
        (lambda r: r["warm"]["syncs"].pop("Ron"), "P5", "UNTESTED"),
        (lambda r: [p.__setitem__("peak_alloc", 9 * 2 ** 30) for s in r["speed"]["steps"] for p in s["presentations"]
                    if p["arm"] == "Ron"], "P6", "FALSIFIED"),
        (all_routes("C_1", 0), "P4", "ROUTER_ONLY"), (routes("C_1", 0, 3), "P4", "FORWARD_PRODUCT_TOO"),
        (arm("C_1", 0, "losses_hex", [(2.5).hex()] * ACCUM), "P4", "FORWARD_PRODUCT_TOO"),
        (lambda r: r["probe"]["arms"]["C_1"]["steps"][0]["routes"].update(rows_moved=900), "P4", "FORWARD_PRODUCT_TOO"),
        (all_routes("B_1", 0), "P4", "NOTHING_TO_ATTRIBUTE"),
    ]
    for i, (change, key, want) in enumerate(cases):
        got = after(change)[key]["verdict"]
        assert got == want, (i, key, got, want)
    print(f"rgp_reduce self-test OK ({len(cases) + len(broken) + 5} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dir")
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    path = os.path.join(a.dir, "reading.json")
    if os.path.exists(path):
        with open(path) as f:
            out = reduce(json.load(f))
    else:                                                    # the box script ended before its first stage was written
        out = reduce({})
        out["reasons"].insert(0, "the box script left no reading.json")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("RGP_VERDICT " + json.dumps({k: (v.get("verdict") if isinstance(v, dict) else v) for k, v in out.items()
                                       if k in ("verdict", "claim") or k[0] == "P"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
