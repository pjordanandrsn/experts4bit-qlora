#!/usr/bin/env python3
"""xmb_reduce.py -- lane XMB's reducer (bench/xmb/XMB-PREREG.md, "The rule"). Reads ``warmup.json`` and ``arm_<tag>.json``
from ``--dir`` (written by ``xmb_box.py``) and writes ``verdict.json``: the whole run's VOID or SPLIT_INEXACT, else a verdict
per ``moe_group`` in {4, 2} (the lane's is ``g = 4``'s), and the REPORTING readings.

    python xmb_reduce.py --dir DIR --out verdict.json
    python xmb_reduce.py --self-test
"""
import argparse
import copy
import json
import os
import statistics
import sys

TAGS = ("G1a", "G2a", "G4a", "G4b", "G2b", "G1b")
N_LAYERS = 48                     # Qwen3-30B-A3B: patched modules, offload handles, reentrant-checkpoint layers
ACCUM = 4
STAGE0, STEADY = 96, 95           # stagings: step 0 cold, every later step (P140's)
WARM, TIMED = 2, 32
SELF_LO, SELF_HI = 0.97, 1.03     # P140's self-pair band, later draw over earlier
S_BAR = 1.05
MEM_BAR = 24 * 2 ** 30            # 25,769,803,776 B
MEM_START_TOL = 16 * 2 ** 20
G1_BAR = 1e-2                     # the warm-up guard's grouped-against-stock relative loss difference (the change's XMB_WARN_REL)
G2_BAR = 0.9                      # step-0 global gradient cosine against G1a
N3_BAR = 0.02                     # held-out
BANDS = {4: (1.07, 1.55), 2: (1.04, 1.32)}
P140_L1_MEDIAN = 2.597
PINS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2",
        "gnf4_commit": "30adb1bfa76f95f9ce4a4c29734b8f36de907eca", "model_revision": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"}
RECIPE = {"seq": 2048, "mb_rows": 2, "accum": 4, "warm": 2, "timed": 32, "seed": 3407, "lr": 2e-4, "r": 16, "alpha": 16,
          "held_rows": 16, "tags": list(TAGS)}


def group_of(tag):
    return int(tag[1])


def expected_xmb(g):
    """Per step: the forward and the reentrant checkpoint's one recompute, every layer, ceil(ACCUM / g) groups each."""
    if g == 1:
        return {"dispatches": 0, "micro_batches": 0}
    return {"dispatches": 2 * N_LAYERS * -(-ACCUM // g), "micro_batches": 2 * N_LAYERS * ACCUM}


def median(xs):
    return statistics.median(xs)


def _load(d):
    def read(name):
        p = os.path.join(d, name)
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return json.load(f)
    return read("warmup.json"), {t: read(f"arm_{t}.json") for t in TAGS}


def _stack(rec):
    v = rec.get("versions") or {}
    return {k: v.get(k) for k in ("torch", "transformers", "bitsandbytes", "gnf4", "gnf4_commit", "e4b", "e4b_commit",
                                  "model_revision", "gpu", "cc")}


def _void(reasons, base):
    return {"verdict": "VOID", "reasons": reasons, **base}


def reduce(warm, arms):
    base = {"per_g": {}, "reporting": {}}
    if warm is None:
        return _void(["the warm-up record is missing"], base)
    reasons = []
    # ---- the stack and the model, on every record that exists
    recs = [("warmup", warm)] + [(t, a) for t, a in arms.items() if a is not None]
    stacks = {name: _stack(r) for name, r in recs}
    if len({json.dumps(s, sort_keys=True) for s in stacks.values()}) != 1:
        reasons.append(f"mixed stacks across records: {stacks}")
    s0 = stacks["warmup"]
    for k, want in PINS.items():
        if s0.get(k) != want:
            reasons.append(f"off-pin: {k} is {s0.get(k)!r}, registered {want!r}")
    if s0.get("cc") != [12, 0]:
        reasons.append(f"compute capability {s0.get('cc')!r}, registered [12, 0]")
    for name, r in recs:
        if r.get("recipe") != RECIPE:
            reasons.append(f"{name}: recipe {r.get('recipe')!r} is not the registered one")
        if r.get("n_fast") != N_LAYERS:
            reasons.append(f"{name}: enable_fast_train patched {r.get('n_fast')}, not {N_LAYERS}")
        if r.get("n_offloaded") != N_LAYERS:
            reasons.append(f"{name}: {r.get('n_offloaded')} offload handles, not {N_LAYERS}")
        ck = r.get("ckpt") or {}
        if ck.get("layers") != N_LAYERS or ck.get("mode") != "reentrant":
            reasons.append(f"{name}: e4b's checkpoint on {ck.get('layers')} layer(s), mode {ck.get('mode')!r}, not "
                           f"{N_LAYERS} reentrant")
    # ---- the warm-up's calls
    err = warm.get("error")
    split_inexact = None
    if err is not None:
        g, typ = err.get("moe_group"), err.get("type")
        if typ == "LayerMajorNotReproducibleError":
            reasons.append(f"the warm-up's g={g} call: the stock forward is not reproducible on this card")
        elif g == 1:
            reasons.append(f"the warm-up's g=1 call raised {typ} (the preamble, not the split)")
        elif typ == "LayerMajorDriftError" and g in (2, 4):
            split_inexact = ("SPLIT_INEXACT", f"the warm-up's g={g} call refused the split: {err.get('message', '')[:300]}")
        elif typ == "OutOfMemoryError" and g in (2, 4):
            split_inexact = ("REFUSED_MEMORY", f"the warm-up's g={g} call (its first step, guard included) ran out of memory")
        else:
            reasons.append(f"the warm-up's g={g} call raised {typ}: {err.get('message', '')[:200]}")
    guards = {c.get("moe_group"): c.get("guard") for c in warm.get("calls", [])}
    base["reporting"]["guards"] = guards
    base["reporting"]["heldout_untrained"] = warm.get("heldout_untrained")
    if reasons:
        return _void(reasons, base)
    if split_inexact is not None:
        return {"verdict": split_inexact[0], "reasons": [split_inexact[1]], **base}
    if [c.get("moe_group") for c in warm.get("calls", [])] != [1, 2, 4]:
        reasons.append(f"the warm-up's calls are {[c.get('moe_group') for c in warm.get('calls', [])]}, not [1, 2, 4]")
    for g in (2, 4):
        if not isinstance(guards.get(g), dict) or "max_rel_diff" not in guards[g]:
            reasons.append(f"the warm-up's g={g} guard reading is missing")
    # ---- the arms
    for t in ("G1a", "G1b"):
        if arms.get(t) is None:
            reasons.append(f"arm {t} is missing")
        elif arms[t].get("oom"):
            reasons.append(f"arm {t} hit OOM ({arms[t]['oom'][:120]})")
    for t in TAGS:
        if arms.get(t) is None and t not in ("G1a", "G1b"):
            reasons.append(f"arm {t} is missing")
    ran = {t: a for t, a in arms.items() if a is not None and not a.get("oom")}
    mb = warm.get("mem_baseline")
    for t, a in ran.items():
        g = group_of(t)
        if a.get("adapter_sha_at_start") != a.get("adapter_sha_snapshot") or a.get("adapter_sha_snapshot") != warm.get(
                "adapter_sha_snapshot"):
            reasons.append(f"{t} did not start from the snapshot")
        if mb is None or abs(a.get("mem_at_start", 0) - mb) > MEM_START_TOL:
            reasons.append(f"{t}: arm-start memory {a.get('mem_at_start')} is more than 16 MiB off the baseline {mb}")
        steps = a.get("steps") or []
        if len(steps) != WARM + TIMED:
            reasons.append(f"{t}: {len(steps) - WARM} timed steps, not {TIMED}")
            continue
        if steps[0].get("stagings") != STAGE0 or any(s.get("stagings") != STEADY for s in steps[1:]):
            reasons.append(f"{t}: stagings {steps[0].get('stagings')} then {sorted({s.get('stagings') for s in steps[1:]})}, "
                           f"not {STAGE0} then {STEADY}")
        want = expected_xmb(g)
        bad = [s["step"] for s in steps if (s.get("xmb") or {}) != want]
        if bad:
            reasons.append(f"{t}: steps {bad[:5]} counted {steps[bad[0]].get('xmb')}, not {want} (engagement)")
        if (steps[0].get("grads_vs_ref") or {}).get("cosine") is None:
            reasons.append(f"{t}: no step-0 gradient comparison")
    med = {t: median([s["wall_s"] for s in a["steps"][WARM:]]) for t, a in ran.items()
           if len(a.get("steps") or []) == WARM + TIMED}
    selfp = {}
    for g in (1, 2, 4):
        a, b = f"G{g}a", f"G{g}b"
        if a in med and b in med:
            selfp[f"{b}/{a}"] = med[b] / med[a]
    base["reporting"]["medians_s"] = med
    base["self_pairs"] = selfp
    noisy = [k for k, v in selfp.items() if not SELF_LO <= v <= SELF_HI]
    reasons += [f"self-pair {k} = {selfp[k]:.4f} outside [{SELF_LO}, {SELF_HI}]" for k in noisy]
    if reasons:
        return _void(reasons, base)
    # ---- per g
    h = {t: a.get("heldout") for t, a in ran.items()}
    for g in (4, 2):
        ga, gb = f"G{g}a", f"G{g}b"
        row = {}
        if ga not in ran or gb not in ran:
            oom = [t for t in (ga, gb) if arms.get(t) is not None and arms[t].get("oom")]
            row.update(verdict="REFUSED_MEMORY", why=f"OOM in {oom}")
            base["per_g"][g] = row
            continue
        peak = max(max(s["peak_alloc"] for s in ran[t]["steps"][WARM:]) for t in (ga, gb))
        s_g = min(med["G1a"] / med[ga], med["G1b"] / med[gb])
        g1 = guards[g]["max_rel_diff"]
        cos = [ran[t]["steps"][0]["grads_vs_ref"]["cosine"] for t in (ga, gb)]
        spread = abs(h["G1a"] - h["G1b"])
        gap = abs((h[ga] + h[gb]) / 2 - (h["G1a"] + h["G1b"]) / 2)
        n3 = "UNTESTED" if spread > N3_BAR else ("HELD" if gap <= N3_BAR else "FALSIFIED")
        row.update(S=s_g, pairs={f"G1a/{ga}": med["G1a"] / med[ga], f"G1b/{gb}": med["G1b"] / med[gb]}, peak_alloc=peak,
                   G1={"max_rel_diff": g1, "held": g1 <= G1_BAR}, G2={"cosines": cos, "held": min(cos) >= G2_BAR},
                   N3={"verdict": n3, "G1_spread": spread, "gap": gap})
        if peak > MEM_BAR:
            row["verdict"] = "REFUSED_MEMORY"
        elif not (row["G1"]["held"] and row["G2"]["held"]):
            row["verdict"] = "NUMERICS_FALSIFIED"
        elif s_g < S_BAR:
            row["verdict"] = "NO_GAIN"
        elif n3 == "FALSIFIED":
            row["verdict"] = "NUMERICS_FALSIFIED"
        elif n3 == "UNTESTED":
            row["verdict"] = "LICENSED_SPEED_ONLY"
        else:
            row["verdict"] = "LICENSED"
        lo, hi = BANDS[g]
        row["band"] = {"lo": lo, "hi": hi, "inside": lo <= s_g <= hi}
        base["per_g"][g] = row
    # ---- REPORTING
    rp = base["reporting"]
    hex1a, hex1b = ran["G1a"].get("step0_hex"), ran["G1b"].get("step0_hex")
    rp["N1"] = ({"verdict": "UNTESTED", "why": "G1a and G1b's step-0 losses differ"} if hex1a != hex1b else
                {"premise": "G1a == G1b at step 0", **{t: (ran[t].get("step0_hex") == hex1a) for t in TAGS if t in ran}})
    rp["N2"] = {t: ran[t]["steps"][0]["grads_vs_ref"] for t in TAGS if t in ran}
    rp["heldout"] = h
    rp["kernel"] = {t: _sum_kernel(ran[t]["steps"]) for t in ran}
    rp["G1_vs_P140_L1"] = med["G1a"] / P140_L1_MEDIAN if "G1a" in med else None
    s4, s2 = base["per_g"].get(4, {}).get("S"), base["per_g"].get(2, {}).get("S")
    rp["S4_ge_S2"] = None if s4 is None or s2 is None else s4 >= s2
    return {"verdict": base["per_g"][4]["verdict"], "reasons": [], **base}


def _sum_kernel(steps):
    out = {}
    for s in steps:
        for name, d in (s.get("kernel") or {}).items():
            acc = out.setdefault(name, {})
            for k, v in d.items():
                acc[k] = acc.get(k, 0) + v
    return out


# ------------------------------------------------------------------------------------------------------- self-test --

def _fake(walls=None, heldout=None, cos=0.999, guard_rel=1e-4):
    walls = walls or {"G1": 2.6, "G2": 2.2, "G4": 2.0}
    heldout = heldout or {t: 1.07 for t in TAGS}
    versions = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "gnf4": "0.51.0",
                "gnf4_commit": PINS["gnf4_commit"], "e4b": "0.58.1", "e4b_commit": "a" * 40, "model_revision":
                PINS["model_revision"], "gpu": "NVIDIA GeForce RTX 5090", "cc": [12, 0]}
    common = {"versions": versions, "recipe": dict(RECIPE), "n_fast": 48, "n_offloaded": 48,
              "ckpt": {"layers": 48, "skipped": None, "mode": "reentrant"}}
    warm = {**common, "calls": [{"moe_group": 1, "guard": None},
                                {"moe_group": 2, "guard": {"moe_group": 2, "max_rel_diff": guard_rel}},
                                {"moe_group": 4, "guard": {"moe_group": 4, "max_rel_diff": guard_rel}}],
            "error": None, "mem_baseline": 1000, "adapter_sha_snapshot": "s", "heldout_untrained": 1.4}
    arms = {}
    for t in TAGS:
        g = group_of(t)
        steps = [{"step": i, "wall_s": walls[f"G{g}"] + (0.5 if i == 0 else 0.001 * (i % 3)), "stagings": STAGE0 if i == 0
                  else STEADY, "peak_alloc": 8 * 2 ** 30, "xmb": expected_xmb(g), "kernel": {"LORA_PATH_STATS": {"padded": 4}}}
                 for i in range(WARM + TIMED)]
        steps[0]["grads_vs_ref"] = {"cosine": 1.0 if t == "G1a" else (0.99999 if g == 1 else cos), "max_rel": 0.0}
        arms[t] = {**common, "tag": t, "moe_group": g, "steps": steps, "adapter_sha_at_start": "s",
                   "adapter_sha_snapshot": "s", "mem_at_start": 1000, "heldout": heldout[t],
                   "step0_hex": ["0x1p+0"] * 4 if g == 1 else ["0x1.0000000000001p+0"] * 4}
    return warm, arms


def self_test():
    cases = []

    def case(name, warm, arms, want, g2=None):
        got = reduce(warm, arms)
        ok = got["verdict"] == want and (g2 is None or got["per_g"].get(2, {}).get("verdict") == g2)
        cases.append(name)
        assert ok, (name, want, g2, got["verdict"], got.get("reasons"), got.get("per_g"))
        return got

    w, a = _fake()
    v = case("ok: S4 = 1.3, every check held", w, a, "LICENSED", g2="LICENSED")
    assert abs(v["per_g"][4]["S"] - 2.6 / 2.0) < 1e-3 and v["reporting"]["N1"]["G4a"] is False and v["reporting"]["S4_ge_S2"]
    case("the warm-up record missing", None, a, "VOID")
    for t in ("G1a", "G1b"):
        w, a = _fake()
        a[t] = None
        case(f"{t} missing", w, a, "VOID")
        w, a = _fake()
        a[t]["oom"] = "step 3: CUDA out of memory"
        case(f"{t} OOM", w, a, "VOID")
    w, a = _fake()
    a["G2b"] = None
    case("a G2 arm missing", w, a, "VOID")
    w, a = _fake()
    a["G4a"]["oom"] = "step 0: CUDA out of memory"
    case("a G4 arm OOM is REFUSED_MEMORY for g = 4 only", w, a, "REFUSED_MEMORY", g2="LICENSED")
    w, a = _fake()
    a["G4b"]["steps"][5]["peak_alloc"] = MEM_BAR + 1
    case("a G4 timed peak over 24 GiB", w, a, "REFUSED_MEMORY", g2="LICENSED")
    w, a = _fake()
    a["G4b"]["steps"][0]["peak_alloc"] = MEM_BAR + 1
    case("step 0's peak is not a timed step", w, a, "LICENSED")
    w, a = _fake()
    w["error"] = {"moe_group": 2, "type": "LayerMajorDriftError", "message": "the split has drifted"}
    w["calls"] = w["calls"][:2]
    case("the g = 2 split refused", w, {t: None for t in TAGS}, "SPLIT_INEXACT")
    w, a = _fake()
    w["error"] = {"moe_group": 4, "type": "LayerMajorDriftError", "message": "x"}
    case("the g = 4 split refused", w, {t: None for t in TAGS}, "SPLIT_INEXACT")
    w, a = _fake()
    w["error"] = {"moe_group": 1, "type": "LayerMajorDriftError", "message": "preamble"}
    case("the g = 1 warm-up raised", w, {t: None for t in TAGS}, "VOID")
    w, a = _fake()
    w["error"] = {"moe_group": 2, "type": "LayerMajorNotReproducibleError", "message": "x"}
    case("not reproducible", w, {t: None for t in TAGS}, "VOID")
    w, a = _fake()
    w["error"] = {"moe_group": 4, "type": "OutOfMemoryError", "message": "CUDA out of memory"}
    case("the g = 4 warm-up call ran out of memory", w, {t: None for t in TAGS}, "REFUSED_MEMORY")
    w, a = _fake()
    w["error"] = {"moe_group": 1, "type": "OutOfMemoryError", "message": "CUDA out of memory"}
    case("the g = 1 warm-up call ran out of memory", w, {t: None for t in TAGS}, "VOID")
    w, a = _fake()
    w["error"] = {"moe_group": 4, "type": "RuntimeError", "message": "x"}
    case("another raise in the warm-up", w, {t: None for t in TAGS}, "VOID")
    w, a = _fake()
    w["error"] = {"moe_group": 2, "type": "LayerMajorDriftError", "message": "x"}
    w["n_fast"] = 47
    case("a VOID term on the warm-up precedes SPLIT_INEXACT", w, {t: None for t in TAGS}, "VOID")
    w, a = _fake()
    a["G2a"]["versions"] = dict(a["G2a"]["versions"], transformers="5.27.1")
    case("mixed stacks", w, a, "VOID")
    for k, bad in (("torch", "2.9.0+cu128"), ("gnf4_commit", "b" * 40), ("model_revision", "c" * 40)):
        w, a = _fake()
        for r in [w] + list(a.values()):
            r["versions"] = dict(r["versions"], **{k: bad})
        case(f"off-pin {k}", w, a, "VOID")
    w, a = _fake()
    for r in [w] + list(a.values()):
        r["versions"] = dict(r["versions"], cc=[8, 6])
    case("another card", w, a, "VOID")
    w, a = _fake()
    a["G4a"]["recipe"] = dict(a["G4a"]["recipe"], lr=1e-4)
    case("another recipe", w, a, "VOID")
    for key, val in (("n_fast", 47), ("n_offloaded", 47), ("ckpt", {"layers": 47, "mode": "reentrant"}),
                     ("ckpt", {"layers": 48, "mode": "offload"})):
        w, a = _fake()
        a["G2b"][key] = val
        case(f"{key} = {val}", w, a, "VOID")
    w, a = _fake()
    a["G4b"]["adapter_sha_at_start"] = "x"
    case("an arm not from the snapshot", w, a, "VOID")
    w, a = _fake()
    a["G1b"]["mem_at_start"] = 1000 + MEM_START_TOL + 1
    case("arm-start memory off", w, a, "VOID")
    w, a = _fake()
    a["G2a"]["steps"] = a["G2a"]["steps"][:-1]
    case("31 timed steps", w, a, "VOID")
    w, a = _fake()
    a["G4a"]["steps"][0]["stagings"] = 97
    case("step 0 stagings 97", w, a, "VOID")
    w, a = _fake()
    a["G1a"]["steps"][9]["stagings"] = 96
    case("a steady step staging 96", w, a, "VOID")
    w, a = _fake()
    a["G1b"]["steps"][3]["xmb"] = {"dispatches": 96, "micro_batches": 384}
    case("a G1 step that grouped", w, a, "VOID")
    w, a = _fake()
    a["G4a"]["steps"][3]["xmb"] = {"dispatches": 95, "micro_batches": 384}
    case("a G4 step one dispatch short", w, a, "VOID")
    w, a = _fake()
    a["G2b"]["steps"][7]["xmb"] = {"dispatches": 192, "micro_batches": 383}
    case("a G2 step one micro-batch short", w, a, "VOID")
    w, a = _fake()
    assert expected_xmb(2) == {"dispatches": 192, "micro_batches": 384} and expected_xmb(4) == {"dispatches": 96,
                                                                                               "micro_batches": 384}
    for s in a["G4b"]["steps"]:
        s["wall_s"] *= 1.05
    case("a self-pair at 1.05", w, a, "VOID")
    w, a = _fake()
    del a["G2a"]["steps"][0]["grads_vs_ref"]
    case("no step-0 gradient comparison", w, a, "VOID")
    w, a = _fake()
    w["calls"][2]["guard"] = None
    case("the g = 4 guard reading missing", w, a, "VOID")
    w, a = _fake(guard_rel=0.011)
    case("G1: the guard's grouped losses 1.1 % off", w, a, "NUMERICS_FALSIFIED", g2="NUMERICS_FALSIFIED")
    w, a = _fake(cos=0.89)
    case("G2: step-0 cosine 0.89", w, a, "NUMERICS_FALSIFIED", g2="NUMERICS_FALSIFIED")
    w, a = _fake(walls={"G1": 2.6, "G2": 2.55, "G4": 2.5})
    case("S4 = 1.04: NO_GAIN", w, a, "NO_GAIN", g2="NO_GAIN")
    w, a = _fake(walls={"G1": 2.6, "G2": 2.55, "G4": 2.5}, guard_rel=0.02)
    case("a gross check fails before NO_GAIN is read", w, a, "NUMERICS_FALSIFIED")
    hd = {t: 1.07 for t in TAGS}
    hd.update(G4a=1.10, G4b=1.10)
    w, a = _fake(heldout=hd)
    case("N3: held-out 0.03 apart", w, a, "NUMERICS_FALSIFIED", g2="LICENSED")
    w, a = _fake(walls={"G1": 2.6, "G2": 2.55, "G4": 2.5}, heldout=hd)
    case("NO_GAIN precedes N3", w, a, "NO_GAIN")
    hd = {t: 1.07 for t in TAGS}
    hd.update(G1b=1.095)
    w, a = _fake(heldout=hd)
    case("N3 UNTESTED: G1's own draws 0.025 apart", w, a, "LICENSED_SPEED_ONLY", g2="LICENSED_SPEED_ONLY")
    hd = {t: 1.07 for t in TAGS}
    hd.update(G4a=1.0895, G4b=1.0895)
    w, a = _fake(heldout=hd)
    case("N3 at 0.0195 holds", w, a, "LICENSED")
    w, a = _fake()
    a["G1b"]["step0_hex"] = ["0x1.8p+0"] * 4
    v = case("N1 UNTESTED does not move a verdict", w, a, "LICENSED")
    assert v["reporting"]["N1"]["verdict"] == "UNTESTED"
    w, a = _fake(walls={"G1": 2.6, "G2": 2.4, "G4": 2.47})
    v = case("S4 = 1.053 just passes", w, a, "LICENSED")
    assert v["per_g"][4]["band"]["inside"] is False and v["reporting"]["S4_ge_S2"] is False
    print(f"xmb_reduce self-test OK ({len(cases)} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dir")
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    warm, arms = _load(a.dir)
    v = reduce(copy.deepcopy(warm), copy.deepcopy(arms))
    with open(a.out, "w") as f:
        json.dump(v, f, indent=1, sort_keys=True, default=str)
    print("XMB_VERDICT " + json.dumps({"verdict": v["verdict"], "per_g": {g: {k: r.get(k) for k in ("verdict", "S")}
                                                                          for g, r in v.get("per_g", {}).items()},
                                       "reasons": v.get("reasons")}, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
