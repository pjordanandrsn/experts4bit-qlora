#!/usr/bin/env python3
"""rpf_reduce.py -- lane RPF's reducer (bench/rpf/RPF-PREREG.md). Lane RPR's reducer (bench/rpr/rpr_reduce.py) by named
substitutions: the family table, the layer-major loop only, and the licence bar in milliseconds saved per step. Reads
arm_<tag>.json (the four speed arms), probe_<tag>.json (the four probe arms), census.json and probe_error.json (when the
probe could not start), and writes the verdict.

The rule, as registered:
  VOID (the whole reading): an arm record missing, OOM or another error; a record from another e4b commit than the run's,
  mixed stacks, another family than the run's, or a model path without the family's pinned revision; a dry record in a
  reading or the reverse; the patched, offloaded or reentrant-checkpointed layer count not n (the family's; the dry
  fixture's 2); step 0's per-micro-batch losses not bit-identical across the four speed arms; step 0 not cold (2n) or a
  later step's stagings not 2n-1; an arm not from the snapshot, or its start memory more than MEM_START_TOL_MIB off the
  baseline; the warm-up record missing or differing, or not stock 2n / 2n and layer-major above 2n / exactly 2n; other
  than TIMED_REG timed steps; the binding (every step of an on arm: built = recorded = reused = n*M, fresh =
  shape_fallback = 0, checks = 1; every step of an off arm: built = 2*n*M, recorded = reused = 0).
  A RoutePlanMismatchError in an arm: P5 FALSIFIED (scored under a VOID reading too), P2 VOID (not the reading).
  P1 (probe; scored under a VOID reading too), first rule that applies: UNTESTED when the probe did not run or an arm did
  not finish (refusal, OOM, mismatch, any error, other step count, not from the snapshot, binding); UNTESTED when
  off_1 != off_2; HELD when on_1 and on_2 equal off_1 on every step's loss hex and gradient fingerprint and on the final
  adapters; FALSIFIED otherwise.
  P2 (Amendment 2), first rule that applies: UNTESTED when a self-pair is outside [SELF_LO, SELF_HI]; LICENSED when
  delta = min(off_a - on_a, off_b - on_b) >= the family's bar_ms AND S - 1 >= d, d the larger self-pair deviation
  max(|1 - off_a/off_b|, |1 - on_a/on_b|); NO_GAIN when delta < bar_ms AND d <= bar_ms / D (the box resolves the bar);
  UNTESTED otherwise (the box drifted as much as the difference it read). REPORTING: S = min(off_a/on_a, off_b/on_b)
  against [D/(D - low), D/(D - high)], D the mean of the two off medians, and whether S is below, inside or above it.
  P4: every on/off pair's timed-step peak difference <= MEM_BAR_MIB.
  P5: FALSIFIED on a mismatch in any arm or in the warm-up or census (census.json's "mismatch"); HELD only when every
  speed and probe arm ran without one; UNTESTED otherwise.
  P6 (REPORTING): the census's flagged syncs off - on, against n*M - 1.
  P7 (REPORTING): held-out |on - off| <= HELD_TOL.

    python rpf_reduce.py --family {olmoe,mixtral} --dir RUN --out verdict.json --e4b-sha SHA [--dry]
    python rpf_reduce.py --self-test
"""
import argparse
import json
import os
import sys

SPEED = ("L_off_a", "L_on_a", "L_on_b", "L_off_b")
PROBE = ("PL_off_1", "PL_on_1", "PL_off_2", "PL_on_2")
PROBE_STEPS = {"L": 3}
SELF_LO, SELF_HI = 0.97, 1.03          # Amendment 2 (XMB's band); the registration's was 0.997, 1.003
MEM_BAR_MIB = 16
MEM_START_TOL_MIB = 16
HELD_TOL = 0.01
TIMED_REG = 32
WARM = 2
ACCUM = 4
TINY = "rpf-tiny-"
MIB = 2 ** 20

# The family table (RPF-PREREG.md, "The pins" and "The estimate"): model, pinned revision, MoE layers n, and the time saved
# per layer-major step at 60 and 181 us per removed read, net of the added device operations, in milliseconds.
# rpf_run.sh carries the same model, revision and n (tests/test_rpf_kit.py checks they agree).
FAMILIES = {
    "olmoe": {"model": "allenai/OLMoE-1B-7B-0924-Instruct", "revision": "7f1c97f440f06ce36705e4f2b843edb5925f4498",
              "n": 16, "bar_ms": 2.50, "band_ms": (2.50, 10.12)},
    "mixtral": {"model": "mistralai/Mixtral-8x7B-Instruct-v0.1", "revision": "eba92302a2861cdc0098cc54bc9f17cb2c47eb61",
                "n": 32, "bar_ms": 5.06, "band_ms": (5.06, 20.43)},
}
US_PER_READ = (60, 120, 181)
US_ADDED_PER_PASS = 4 * 5
DRY_N = 2


def saved_ms(n, us):
    """RPF-PREREG.md's arithmetic: (n*M - 1) reads removed at ``us`` each, minus 4 x 5 us per pass, in ms."""
    passes = n * ACCUM
    return ((passes - 1) * us - passes * US_ADDED_PER_PASS) / 1000.0


def _ratio(a, b):
    return a / b if b else float("inf")


def binding_problems(tag, rec, n):
    """Every step of the arm against the registered plan counters."""
    out = []
    passes = n * ACCUM
    for st in rec.get("steps", []):
        c = st.get("rpr", {})
        if rec.get("reuse"):
            want = {"built": passes, "recorded": passes, "reused": passes, "fresh": 0, "shape_fallback": 0,
                    "checks": 1, "mismatches": 0}
        else:
            want = {"built": 2 * passes, "recorded": 0, "reused": 0, "fresh": 0, "shape_fallback": 0, "checks": 0,
                    "mismatches": 0}
        bad = {k: (c.get(k), v) for k, v in want.items() if c.get(k) != v}
        if bad:
            out.append(f"{tag} step {st.get('step')}: plan counters {bad} (got, registered)")
    return out


def _void_reasons(recs, e4b_sha, family, dry):
    reasons = []
    fam = FAMILIES[family]
    n = DRY_N if dry else fam["n"]
    missing = [t for t in SPEED if recs.get(t) is None]
    if missing:
        return [f"arm record missing: {t}" for t in missing], n
    bad = [t for t in SPEED if recs[t].get("oom") or recs[t].get("error")]
    if bad:
        return [f"{t}: {'OOM' if recs[t].get('oom') else 'error'} ({recs[t].get('oom') or recs[t].get('error')})"
                for t in bad], n
    for t in SPEED:
        r = recs[t]
        v = r.get("versions", {})
        if v.get("e4b_sha") != e4b_sha:
            reasons.append(f"{t}: e4b {v.get('e4b_sha')} is not the run's {e4b_sha}")
        if bool(r.get("dry")) != bool(dry):
            reasons.append(f"{t}: dry={r.get('dry')} in a {'dry run' if dry else 'reading'}")
        if r.get("family") != family:
            reasons.append(f"{t}: family {r.get('family')} is not the run's {family}")
        model = str(r.get("model", ""))
        if dry and os.path.basename(model.rstrip("/")) != TINY + family:
            reasons.append(f"{t}: the dry model is {model}, not the {TINY}{family} fixture")
        if not dry and fam["revision"] not in model:
            reasons.append(f"{t}: model path {model} does not carry {fam['model']}@{fam['revision']}")
        if r.get("n_fast") != n or r.get("n_offloaded") != n or (r.get("ckpt") or {}).get("layers") != n \
                or (r.get("ckpt") or {}).get("mode") != "reentrant":
            reasons.append(f"{t}: patched {r.get('n_fast')}, offloaded {r.get('n_offloaded')}, checkpoint "
                           f"{r.get('ckpt')} (registered {n}, reentrant)")
        if r.get("adapter_sha_at_start") != r.get("adapter_sha_snapshot"):
            reasons.append(f"{t}: did not start from the snapshot")
        if abs(int(r.get("mem_at_start", 0)) - int(r.get("mem_baseline", 0))) > MEM_START_TOL_MIB * MIB:
            reasons.append(f"{t}: start memory {r.get('mem_at_start')} is more than {MEM_START_TOL_MIB} MiB off "
                           f"{r.get('mem_baseline')}")
        wu = r.get("warmup") or {}
        if not wu or wu != recs[SPEED[0]].get("warmup"):
            reasons.append(f"{t}: the warm-up record is missing or differs")
        elif not (wu.get("stock_stagings_0") == wu.get("stock_stagings_1") == 2 * n
                  and (wu.get("layer_major_stagings_0") or 0) > 2 * n and wu.get("layer_major_stagings_1") == 2 * n):
            reasons.append(f"{t}: the warm-up record {wu} is not stock {2 * n} / {2 * n}, layer-major above {2 * n} "
                           f"(the drift guard) / {2 * n}")
        if r.get("mismatch"):
            continue                       # P5 FALSIFIED; P2 is VOID below, not the reading
        steps = r.get("steps", [])
        if len(steps) - WARM != TIMED_REG:
            reasons.append(f"{t}: {len(steps) - WARM} timed steps, registered {TIMED_REG}")
            continue
        cold, steady = 2 * n, 2 * n - 1
        if steps[0].get("stagings") != cold or any(s.get("stagings") != steady for s in steps[1:]):
            reasons.append(f"{t}: stagings step 0 {steps[0].get('stagings')} (registered {cold}), steady "
                           f"{sorted({s.get('stagings') for s in steps[1:]})} (registered {steady})")
        reasons += binding_problems(t, r, n)
    stacks = {json.dumps({k: v for k, v in recs[t].get("versions", {}).items() if k != "e4b_sha"}, sort_keys=True)
              for t in SPEED}
    if len(stacks) != 1:
        reasons.append(f"mixed stacks across the arms: {sorted(stacks)}")
    step0 = {t: tuple(recs[t]["steps"][0].get("losses_hex", ())) for t in SPEED if recs[t].get("steps")}
    if len(set(step0.values())) != 1:
        reasons.append(f"step 0's per-micro-batch losses are not bit-identical across the speed arms: {step0}")
    return reasons, n


def _speed(recs, family):
    fam = FAMILIES[family]
    off_a, on_a, on_b, off_b = (recs[f"L_{m}"] for m in ("off_a", "on_a", "on_b", "off_b"))
    if any(r.get("mismatch") for r in (off_a, on_a, on_b, off_b)):
        return {"verdict": "VOID", "reason": "a RoutePlanMismatchError in the speed arms (P5)"}
    med = {k: r["summary"]["median_s"] for k, r in (("off_a", off_a), ("on_a", on_a), ("on_b", on_b), ("off_b", off_b))}
    self_off, self_on = _ratio(med["off_a"], med["off_b"]), _ratio(med["on_a"], med["on_b"])
    s = min(_ratio(med["off_a"], med["on_a"]), _ratio(med["off_b"], med["on_b"]))
    delta_ms = 1000.0 * min(med["off_a"] - med["on_a"], med["off_b"] - med["on_b"])
    d = (med["off_a"] + med["off_b"]) / 2
    lo_ms, hi_ms = fam["band_ms"]
    band = [_ratio(d, d - lo_ms / 1000.0), _ratio(d, d - hi_ms / 1000.0)]
    where = "below" if s < band[0] else ("above" if s > band[1] else "inside")
    drift = max(abs(1 - self_off), abs(1 - self_on))
    bar_frac = fam["bar_ms"] / 1000.0 / d
    out = {"medians": med, "self_off": self_off, "self_on": self_on, "S": s, "delta_ms": delta_ms,
           "bar_ms": fam["bar_ms"], "band_ms": [lo_ms, hi_ms], "band_S": band, "S_vs_band": where,
           "drift": drift, "bar_frac": bar_frac}
    if not all(SELF_LO <= x <= SELF_HI for x in (self_off, self_on)):
        out["verdict"] = "UNTESTED"
        out["reason"] = f"a self-pair outside [{SELF_LO}, {SELF_HI}]"
    elif delta_ms >= fam["bar_ms"] and s - 1 >= drift:
        out["verdict"] = "LICENSED"
    elif delta_ms < fam["bar_ms"] and drift <= bar_frac:
        out["verdict"] = "NO_GAIN"
    else:
        out["verdict"] = "UNTESTED"
        out["reason"] = f"the box drifted {drift:.4f} between arms, as much as the difference read (S {s:.4f})"
    return out


def _seq(rec):
    """What P1 compares for one probe arm: per step (loss hex, gradient fingerprint), then the final adapters."""
    return ([(tuple(s.get("losses_hex", ())), s.get("grad_sha")) for s in rec.get("steps", [])],
            rec.get("adapter_sha_end"))


def _identity(probe, n, probe_error):
    if probe_error is not None:
        return {"verdict": "UNTESTED", "reason": f"the probe did not run: {probe_error}"}
    if any(probe.get(t) is None for t in PROBE):
        return {"verdict": "UNTESTED", "reason": f"probe record missing: {[t for t in PROBE if probe.get(t) is None]}"}
    off1, on1, off2, on2 = (probe[t] for t in PROBE)
    for t, r in zip(PROBE, (off1, on1, off2, on2)):
        for why in ("oom", "mismatch", "error"):
            if r.get(why):
                return {"verdict": "UNTESTED", "reason": f"{t}: {why} ({r[why]})"}
        if len(r.get("steps", [])) != PROBE_STEPS["L"] or r.get("adapter_sha_end") is None:
            return {"verdict": "UNTESTED", "reason": f"{t}: {len(r.get('steps', []))} steps or no end fingerprint"}
        if r.get("adapter_sha_at_start") != r.get("adapter_sha_snapshot"):
            return {"verdict": "UNTESTED", "reason": f"{t}: did not start from the snapshot"}
    bind = []
    for t, r in zip(PROBE, (off1, on1, off2, on2)):
        bind += binding_problems(t, r, n)
    if bind:
        return {"verdict": "UNTESTED", "reason": "the probe's binding failed", "binding": bind}
    if _seq(off1) != _seq(off2):
        return {"verdict": "UNTESTED", "reason": "the control does not reproduce itself (off_1 != off_2)"}
    diff = [t for t, r in ((PROBE[1], on1), (PROBE[3], on2)) if _seq(r) != _seq(off1)]
    if diff:
        return {"verdict": "FALSIFIED", "reason": f"{diff} differ from off_1 in bytes"}
    return {"verdict": "HELD"}


def _p5(recs, probe, census):
    """FALSIFIED on a mismatch anywhere: a speed arm, a probe arm, or a reuse step of the warm-up or the census (recorded
    in census.json). HELD only when every speed and probe arm ran and none raised one; UNTESTED otherwise."""
    hits = [t for t in SPEED if (recs.get(t) or {}).get("mismatch")] + \
        [t for t in PROBE if (probe.get(t) or {}).get("mismatch")]
    if (census or {}).get("mismatch"):
        hits.insert(0, "warm-up/census")
    if hits:
        return {"verdict": "FALSIFIED", "arms": hits}
    missing = [t for t in SPEED if recs.get(t) is None] + [t for t in PROBE if probe.get(t) is None]
    if census is None or missing:
        return {"verdict": "UNTESTED", "arms": [], "reason": f"not every arm ran: {missing or 'no census.json'}"}
    return {"verdict": "HELD", "arms": []}


def reduce(recs, probe, census, probe_error, e4b_sha, family, dry=False):
    if family not in FAMILIES:
        raise ValueError(f"family {family!r} is not registered ({', '.join(FAMILIES)})")
    reasons, n = _void_reasons(recs, e4b_sha, family, dry)
    out = {"family": family, "dry": bool(dry), "n_layers": n, "e4b_sha": e4b_sha}
    out["P1"] = _identity(probe, n, probe_error)                # scored under a VOID reading too
    out["P5"] = _p5(recs, probe, census)
    if census is not None and census.get("family") != family:
        reasons.append(f"census.json names family {census.get('family')}, not the run's {family}")
    if reasons:
        out.update({"verdict": "VOID", "reasons": reasons})
        return out
    out["verdict"] = "VALID"
    out["P2"] = _speed(recs, family)
    mem = {}
    for off, on in (("L_off_a", "L_on_a"), ("L_off_b", "L_on_b")):
        if recs[on].get("mismatch") or recs[off].get("mismatch"):
            continue
        mem[f"{on}-{off}"] = (recs[on]["summary"]["peak_alloc"] - recs[off]["summary"]["peak_alloc"]) / MIB
    out["P4"] = {"verdict": "HELD" if mem and max(mem.values()) <= MEM_BAR_MIB else ("FALSIFIED" if mem else "UNTESTED"),
                 "delta_mib": mem, "bar_mib": MEM_BAR_MIB}
    c = (census or {}).get("census", {})
    want = n * ACCUM - 1
    got = (c.get("L_off", {}).get("flagged_syncs", 0) - c.get("L_on", {}).get("flagged_syncs", 0)) if c else None
    out["P6"] = {"flagged_off_minus_on": got, "registered": want, "census": {m: c.get(f"L_{m}") for m in ("off", "on")},
                 "verdict": "REPORTING: " + ("as registered" if got == want else f"{got} against {want}")}
    on = [recs[f"L_on_{x}"].get("heldout") for x in "ab"]
    off = [recs[f"L_off_{x}"].get("heldout") for x in "ab"]
    if None in on + off:
        out["P7"] = {"verdict": "REPORTING: unread"}
    else:
        d = abs(sum(on) / 2 - sum(off) / 2)
        out["P7"] = {"delta": d, "verdict": "REPORTING: " + ("within" if d <= HELD_TOL else "outside") + f" {HELD_TOL}"}
    out["reporting"] = {
        "speed_arms_step0_grad_equal": len({recs[t]["steps"][0].get("grad_sha") for t in SPEED if recs[t].get("steps")}) == 1,
        "speed_arms_end_adapters": {t: recs[t].get("adapter_sha_end") for t in SPEED},
        "ring": {t: recs[t].get("ring") for t in SPEED}}
    return out


def load(d):
    def rd(name):
        p = os.path.join(d, name)
        return json.load(open(p)) if os.path.exists(p) else None
    recs = {t: rd(f"arm_{t}.json") for t in SPEED}
    probe = {t: rd(f"probe_{t}.json") for t in PROBE}
    err = rd("probe_error.json")
    return recs, probe, rd("census.json"), (err or {}).get("error") if err is not None else None


# --------------------------------------------------------------------------- #
# self-test
# --------------------------------------------------------------------------- #

def _fake(family="olmoe", dry=False, sha="a" * 40):
    fam = FAMILIES[family]
    n = DRY_N if dry else fam["n"]
    passes = n * ACCUM
    model = (f"/root/.cache/huggingface/hub/models--{fam['model'].replace('/', '--')}/snapshots/{fam['revision']}"
             if not dry else f"/x/{TINY}{family}")
    base = {"versions": {"e4b_sha": sha, "torch": "2.8.0+cu128", "gnf4": "0.51.0"}, "dry": dry, "model": model,
            "family": family, "n_fast": n, "n_offloaded": n, "ckpt": {"layers": n, "mode": "reentrant"},
            "adapter_sha_at_start": "s", "adapter_sha_snapshot": "s", "mem_at_start": 100, "mem_baseline": 100,
            "warmup": {"stock_stagings_0": 2 * n, "stock_stagings_1": 2 * n, "layer_major_stagings_0": 4 * n + 1,
                       "layer_major_stagings_1": 2 * n},
            "adapter_sha_end": "end"}
    on_c = {"built": passes, "recorded": passes, "reused": passes, "fresh": 0, "shape_fallback": 0, "checks": 1,
            "mismatches": 0}
    off_c = {"built": 2 * passes, "recorded": 0, "reused": 0, "fresh": 0, "shape_fallback": 0, "checks": 0,
             "mismatches": 0}
    med = {"L_off_a": 0.800, "L_on_a": 0.790, "L_on_b": 0.7905, "L_off_b": 0.8001}
    recs = {}
    for t in SPEED:
        on = "_on_" in t
        steps = [{"step": i, "stagings": 2 * n if i == 0 else 2 * n - 1, "losses_hex": ["0x1.0p+0"] * ACCUM,
                  "rpr": dict(on_c if on else off_c), "grad_sha": "g"} for i in range(WARM + TIMED_REG)]
        r = dict(base, tag=t, reuse=on, steps=steps,
                 summary={"median_s": med[t], "peak_alloc": 8 * 2 ** 30 + (3 * MIB if on else 0)}, heldout=1.07)
        recs[t] = json.loads(json.dumps(r))
    probe = {}
    for t in PROBE:
        on = "_on_" in t
        steps = [{"step": i, "losses_hex": [f"0x1.{i}p+0"] * ACCUM, "grad_sha": f"g{i}", "rpr": dict(on_c if on else off_c)}
                 for i in range(PROBE_STEPS["L"])]
        probe[t] = json.loads(json.dumps(dict(base, tag=t, reuse=on, steps=steps)))
    census = {"family": family, "census": {"L_off": {"flagged_syncs": 200}, "L_on": {"flagged_syncs": 200 - passes + 1}}}
    return recs, probe, census


def _set_medians(recs, meds):
    for t, m in zip(SPEED, meds):
        recs[t]["summary"]["median_s"] = m


def self_test():
    n_cases = 0
    sha = "a" * 40

    def run(mut=None, pmut=None, dry=False, err=None, census_mut=None, family="olmoe", as_family=None):
        recs, probe, census = _fake(family=family, dry=dry, sha=sha)
        if mut:
            mut(recs)
        if pmut:
            pmut(probe)
        if census_mut:
            census_mut(census)
        return reduce(recs, probe, census, err, sha, as_family or family, dry=dry)

    v = run()
    assert v["verdict"] == "VALID" and v["P2"]["verdict"] == "LICENSED", v
    assert v["P1"] == {"verdict": "HELD"} and v["P4"]["verdict"] == "HELD" and v["P5"]["verdict"] == "HELD"
    assert v["P6"]["verdict"].endswith("as registered") and v["P6"]["registered"] == 63
    n_cases += 1
    v = run(family="mixtral", mut=lambda r: _set_medians(r, (5.300, 5.290, 5.291, 5.301)))
    assert v["verdict"] == "VALID" and v["P2"]["verdict"] == "LICENSED" and v["P6"]["registered"] == 127, v
    n_cases += 1
    assert run(dry=True)["verdict"] == "VALID" and run(dry=True, family="mixtral")["verdict"] == "VALID"
    n_cases += 1
    # the VOID rungs, each on its own
    voids = {
        "missing arm": lambda r: r.pop("L_on_b"),
        "oom": lambda r: r["L_on_a"].update(oom="step 3"),
        "speed arm error": lambda r: r["L_on_b"].update(error="RuntimeError: x"),
        "other e4b": lambda r: r["L_off_a"]["versions"].update(e4b_sha="b" * 40),
        "dry record": lambda r: r["L_off_a"].update(dry=True),
        "other family": lambda r: r["L_off_b"].update(family="mixtral"),
        "other model": lambda r: r["L_off_a"].update(model="/m/other"),
        "other revision": lambda r: r["L_off_a"].update(
            model="/h/models--allenai--OLMoE-1B-7B-0924-Instruct/snapshots/" + "0" * 40),
        "15 patched": lambda r: r["L_off_b"].update(n_fast=15),
        "15 offloaded": lambda r: r["L_on_a"].update(n_offloaded=15),
        "hf checkpoint": lambda r: r["L_off_b"]["ckpt"].update(mode="offload"),
        "not from snapshot": lambda r: r["L_on_a"].update(adapter_sha_at_start="x"),
        "start memory": lambda r: r["L_on_a"].update(mem_at_start=100 + 17 * MIB),
        "warm-up differs": lambda r: r["L_on_b"]["warmup"].update(stock_stagings_1=31),
        "warm-up without the guard": lambda r: [r[t]["warmup"].update(layer_major_stagings_0=32) for t in SPEED],
        "warm-up on not cold": lambda r: [r[t]["warmup"].update(layer_major_stagings_1=31) for t in SPEED],
        "31 timed": lambda r: r["L_off_b"]["steps"].pop(),
        "not cold": lambda r: r["L_on_a"]["steps"][0].update(stagings=31),
        "steady 32": lambda r: r["L_on_a"]["steps"][7].update(stagings=32),
        "step 0 losses": lambda r: r["L_on_b"]["steps"][0].update(losses_hex=["0x1.1p+0"] * ACCUM),
        "on not reusing": lambda r: r["L_on_b"]["steps"][9]["rpr"].update(reused=63, built=65),
        "on reads the flag twice": lambda r: r["L_on_a"]["steps"][4]["rpr"].update(checks=2),
        "off reusing": lambda r: r["L_off_a"]["steps"][2]["rpr"].update(reused=1),
        "fresh build": lambda r: r["L_on_b"]["steps"][2]["rpr"].update(fresh=1),
        "shape fallback": lambda r: r["L_on_b"]["steps"][3]["rpr"].update(shape_fallback=1),
        "mixed stacks": lambda r: r["L_off_b"]["versions"].update(torch="2.9.0"),
    }
    for name, mut in voids.items():
        got = run(mut=mut)
        assert got["verdict"] == "VOID", (name, got)
        n_cases += 1
    got = run(census_mut=lambda c: c.update(family="mixtral"))
    assert got["verdict"] == "VOID", got
    n_cases += 1
    got = run(as_family="mixtral")                                      # an olmoe run reduced as mixtral
    assert got["verdict"] == "VOID", got
    n_cases += 1
    # P2's verdicts: delta in ms against the family's bar (OLMoE 2.50 ms, Mixtral 5.06 ms)
    got = run(mut=lambda r: _set_medians(r, (0.800, 0.7975, 0.7975, 0.8001)))     # 2.5 ms: at the bar
    assert got["P2"]["verdict"] == "LICENSED" and got["P2"]["delta_ms"] >= 2.5 - 1e-9, got["P2"]
    n_cases += 1
    got = run(mut=lambda r: _set_medians(r, (0.800, 0.7977, 0.7978, 0.8001)))     # 2.3 ms: under
    assert got["P2"]["verdict"] == "NO_GAIN" and got["P2"]["delta_ms"] < 2.5, got["P2"]
    n_cases += 1
    got = run(mut=lambda r: _set_medians(r, (0.800, 0.7970, 0.7980, 0.8001)))     # 3.0 and 2.1 ms: min() decides
    assert got["P2"]["verdict"] == "NO_GAIN" and abs(got["P2"]["delta_ms"] - 2.1) < 1e-6, got["P2"]
    n_cases += 1
    got = run(family="mixtral", mut=lambda r: _set_medians(r, (5.300, 5.296, 5.2962, 5.3001)))
    assert got["P2"]["verdict"] == "NO_GAIN", got["P2"]                 # 3.9 ms: over OLMoE's bar, under Mixtral's 5.06
    n_cases += 1
    got = run(mut=lambda r: r["L_off_b"]["summary"].update(median_s=0.830))           # self_off 0.9639: outside
    assert got["P2"]["verdict"] == "UNTESTED" and "outside" in got["P2"]["reason"], got["P2"]
    n_cases += 1
    got = run(mut=lambda r: r["L_on_b"]["summary"].update(median_s=0.820))            # self_on 0.9634: outside
    assert got["P2"]["verdict"] == "UNTESTED" and "outside" in got["P2"]["reason"], got["P2"]
    n_cases += 1
    got = run(mut=lambda r: _set_medians(r, (0.800, 0.7965, 0.7965, 0.8001)))       # 0.996 was RPR's band edge: inside now
    assert got["P2"]["verdict"] == "LICENSED", got["P2"]
    got = run(mut=lambda r: _set_medians(r, (0.800, 0.790, 0.790, 0.8247)))          # self_off 0.97005: just inside,
    assert got["P2"]["verdict"] == "UNTESTED" and "drifted" in got["P2"]["reason"], got["P2"]    # but d 0.030 > S - 1
    n_cases += 1
    # Amendment 2: the box's own drift is its resolution
    got = run(mut=lambda r: _set_medians(r, (0.800, 0.795, 0.8045, 0.810)))         # S - 1 = 0.0063 < d = 0.0123
    assert got["P2"]["verdict"] == "UNTESTED" and "drifted" in got["P2"]["reason"] and got["P2"]["delta_ms"] >= 2.5, \
        got["P2"]
    n_cases += 1
    got = run(mut=lambda r: _set_medians(r, (0.800, 0.7985, 0.8085, 0.810)))        # 1.5 ms under the bar, d 0.0124 > b
    assert got["P2"]["verdict"] == "UNTESTED" and got["P2"]["delta_ms"] < 2.5, got["P2"]
    n_cases += 1
    got = run(mut=lambda r: _set_medians(r, (0.800, 0.785, 0.7945, 0.810)))         # S - 1 = 0.0191 >= d 0.0123
    assert got["P2"]["verdict"] == "LICENSED" and got["P2"]["drift"] > 0.012, got["P2"]
    n_cases += 1
    # the REPORTING band: S against [D/(D-2.50ms), D/(D-10.12ms)] at D = the mean off median
    v = run()
    assert v["P2"]["S_vs_band"] == "inside" and v["P2"]["band_S"][0] < v["P2"]["S"] < v["P2"]["band_S"][1], v["P2"]
    big = run(mut=lambda r: _set_medians(r, (0.800, 0.640, 0.6401, 0.8001)))
    assert big["P2"]["S_vs_band"] == "above" and big["P2"]["verdict"] == "LICENSED", big["P2"]
    n_cases += 1
    # a mismatch: P5 FALSIFIED, P2 VOID, the reading not VOID
    got = run(mut=lambda r: (r["L_on_a"].update(mismatch="step 4: ..."), r["L_on_a"]["steps"].__delitem__(slice(5, None))))
    assert got["verdict"] == "VALID" and got["P5"]["verdict"] == "FALSIFIED" and got["P2"]["verdict"] == "VOID", got
    n_cases += 1
    # P4
    got = run(mut=lambda r: r["L_on_b"]["summary"].update(peak_alloc=8 * 2 ** 30 + 17 * MIB))
    assert got["P4"]["verdict"] == "FALSIFIED", got["P4"]
    n_cases += 1
    got = run(mut=lambda r: r["L_on_b"]["summary"].update(peak_alloc=8 * 2 ** 30 + 16 * MIB))
    assert got["P4"]["verdict"] == "HELD", got["P4"]
    n_cases += 1
    # P1's verdicts
    got = run(pmut=lambda p: p["PL_off_2"]["steps"][2].update(grad_sha="x"))
    assert got["P1"]["verdict"] == "UNTESTED", got["P1"]
    n_cases += 1
    got = run(pmut=lambda p: p["PL_on_2"]["steps"][1].update(grad_sha="x"))
    assert got["P1"]["verdict"] == "FALSIFIED", got["P1"]
    n_cases += 1
    got = run(pmut=lambda p: p["PL_on_1"]["steps"][0].update(losses_hex=["0x1.8p+0"] * ACCUM))
    assert got["P1"]["verdict"] == "FALSIFIED", got["P1"]
    n_cases += 1
    got = run(pmut=lambda p: p["PL_on_1"].update(adapter_sha_end="other"))
    assert got["P1"]["verdict"] == "FALSIFIED", got["P1"]
    n_cases += 1
    got = run(pmut=lambda p: p["PL_on_1"]["steps"][0]["rpr"].update(reused=0, built=128))
    assert got["P1"]["verdict"] == "UNTESTED", got["P1"]          # an on arm that did not reuse tests nothing
    n_cases += 1
    got = run(pmut=lambda p: p["PL_off_2"]["steps"].pop())
    assert got["P1"]["verdict"] == "UNTESTED", got["P1"]
    n_cases += 1
    got = run(err="RuntimeError: refused")
    assert got["P1"]["verdict"] == "UNTESTED", got["P1"]
    n_cases += 1
    got = run(pmut=lambda p: p["PL_on_1"].update(mismatch="step 0"))
    assert got["P1"]["verdict"] == "UNTESTED" and got["P5"]["verdict"] == "FALSIFIED", got
    n_cases += 1
    got = run(pmut=lambda p: (p["PL_on_1"].update(mismatch="step 0"), p["PL_off_2"]["steps"][0].update(grad_sha="x")))
    assert got["P1"]["verdict"] == "UNTESTED" and "mismatch" in got["P1"]["reason"], got["P1"]
    n_cases += 1
    got = run(pmut=lambda p: p["PL_off_1"].update(error="RuntimeError: deterministic"))
    assert got["P1"]["verdict"] == "UNTESTED" and "deterministic" in got["P1"]["reason"], got["P1"]
    n_cases += 1
    got = run(mut=lambda r: r.pop("L_off_a"), pmut=lambda p: p["PL_on_2"]["steps"][1].update(grad_sha="x"))
    assert got["verdict"] == "VOID" and got["P1"]["verdict"] == "FALSIFIED" and got["P5"]["verdict"] == "UNTESTED"
    n_cases += 1
    # P5 beyond the arms: a mismatch in the warm-up or the census, and a run that never reached the arms
    got = run(mut=lambda r: [r.pop(t) for t in SPEED], pmut=lambda p: [p.pop(t) for t in PROBE],
              census_mut=lambda c: (c.pop("census"), c.update(mismatch="warm-up: E4B_ROUTE_PLAN_REUSE: ...")))
    assert got["verdict"] == "VOID" and got["P5"]["verdict"] == "FALSIFIED" and got["P1"]["verdict"] == "UNTESTED", got
    n_cases += 1
    recs, probe, _ = _fake(sha=sha)
    got = reduce({t: None for t in SPEED}, {t: None for t in PROBE}, None, None, sha, "olmoe")
    assert got["verdict"] == "VOID" and got["P5"]["verdict"] == "UNTESTED", got
    got = reduce(recs, probe, None, None, sha, "olmoe")
    assert got["P5"]["verdict"] == "UNTESTED", got["P5"]
    n_cases += 1
    # the warm-up record differs across arms while each copy is valid on its own (the "differs" rung alone)
    got = run(mut=lambda r: r["L_on_b"]["warmup"].update(layer_major_stagings_0=4 * 16 + 2))
    assert got["verdict"] == "VOID" and any("differs" in x for x in got["reasons"]), got
    n_cases += 1
    # a probe arm that did not start from the snapshot
    got = run(pmut=lambda p: p["PL_on_1"].update(adapter_sha_at_start="x"))
    assert got["P1"]["verdict"] == "UNTESTED" and "snapshot" in got["P1"]["reason"], got["P1"]
    n_cases += 1
    # the band's D is the mean of the two OFF medians: an S between D/(D - 10.12 ms) at that D and at off_a alone (or at
    # the on medians) reads "above" here and "inside" under either wrong D
    s_target = 1.012804
    got = run(mut=lambda r: _set_medians(r, (0.800, 0.800 / s_target, 0.802 / s_target, 0.802)))
    assert got["P2"]["S_vs_band"] == "above" and got["P2"]["verdict"] == "LICENSED", got["P2"]
    assert 0.800 / (0.800 - 0.01012) > got["P2"]["S"] > got["P2"]["band_S"][1], got["P2"]
    n_cases += 1
    got = run(mut=lambda r: _set_medians(r, (0.800, 0.799, 0.7991, 0.8001)))      # 1 ms: below the band
    assert got["P2"]["S_vs_band"] == "below" and got["P2"]["verdict"] == "NO_GAIN", got["P2"]
    n_cases += 1
    # P6 is reporting
    got = run(census_mut=lambda c: c["census"]["L_on"].update(flagged_syncs=150))
    assert got["verdict"] == "VALID" and "against 63" in got["P6"]["verdict"]
    n_cases += 1
    # the registered constants, and the arithmetic they come from
    assert (SELF_LO, SELF_HI, MEM_BAR_MIB, TIMED_REG) == (0.97, 1.03, 16, 32)
    for fam in FAMILIES.values():
        lo, hi = saved_ms(fam["n"], US_PER_READ[0]), saved_ms(fam["n"], US_PER_READ[2])
        assert fam["bar_ms"] == fam["band_ms"][0] == round(lo, 2) and fam["band_ms"][1] == round(hi, 2), (fam, lo, hi)
    assert (FAMILIES["olmoe"]["bar_ms"], FAMILIES["mixtral"]["bar_ms"]) == (2.50, 5.06)
    assert (FAMILIES["olmoe"]["n"], FAMILIES["mixtral"]["n"]) == (16, 32) and round(saved_ms(48, 60), 2) == 7.62
    n_cases += 1
    print(f"rpf_reduce self-test OK ({n_cases}/{n_cases} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--family", choices=sorted(FAMILIES))
    p.add_argument("--dir")
    p.add_argument("--out")
    p.add_argument("--e4b-sha")
    p.add_argument("--dry", action="store_true")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if not a.family:
        p.error("--family is required")
    recs, probe, census, err = load(a.dir)
    v = reduce(recs, probe, census, err, a.e4b_sha, a.family, dry=a.dry)
    json.dump(v, open(a.out, "w"), indent=1, sort_keys=True)
    show = {"family": v["family"], "verdict": v["verdict"]}
    if "reasons" in v:
        show["reasons"] = v["reasons"]
    for k in ("P1", "P2", "P4", "P5"):
        if isinstance(v.get(k), dict):
            show[k] = v[k].get("verdict")
    if isinstance(v.get("P2"), dict) and "S" in v["P2"]:
        show["S"], show["delta_ms"], show["S_vs_band"] = v["P2"]["S"], v["P2"]["delta_ms"], v["P2"]["S_vs_band"]
    print("RPF_VERDICT " + json.dumps(show), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
