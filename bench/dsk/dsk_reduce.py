#!/usr/bin/env python3
"""dsk_reduce.py -- lane DSK's reducer (bench/dsk/DSK-PREREG.md). Reads arm_<tag>.json (the eight speed arms),
probe_<tag>.json (the eight probe arms), census.json and probe_error.json (when the probe could not start), and writes
the verdict.

The rule, as registered:
  VOID (the whole reading): an arm record missing or OOM; a record from another e4b commit than the run's, mixed stacks,
  or another model; a dry record in a reading or the reverse; the patched, offloaded or reentrant-checkpointed layer
  count not n (48; the dry fixture's 2); step 0's per-micro-batch losses not bit-identical across the eight speed arms;
  step 0 not cold (stock M(2n-1)+1, layer-major 2n) or a later step's stagings not M(2n-1) / 2n-1; an arm not from the
  snapshot, or its start memory more than MEM_START_TOL_MIB off the baseline; the warm-up record missing, differing, or
  not reading stock 2n / 2n, layer-major above 2n / 2n, and the flag-on stock warm-up probing n modules with no failure;
  other than TIMED_REG timed steps; the binding (every step of an on arm: forwards = skipped = n*M, full = probes =
  probe_failures = zero_weights = 0, checks = backwards; every step of an off arm: every counter 0). An arm that raised
  anything else VOIDs the reading. A DownSkipProbeError or DownSkipZeroWeightError in an arm or the warm-up: P5
  FALSIFIED (scored under a VOID reading too), that loop's speed verdict VOID (an arm), or the reading VOID (the warm-up).
  P1 (probe, per loop; scored under a VOID reading too), first rule that applies: UNTESTED when the probe did not run or
  an arm did not finish (refusal, OOM, a check error, any error, other step count, not from the snapshot, binding);
  UNTESTED when off_1 != off_2 (every step's loss hex, gradient fingerprint and per-tensor fingerprints, the final
  adapters); UNTESTED when an arm did not start from the probe snapshot (lora_B drawn) or an identity-set gradient is
  missing or zero at step 0; FALSIFIED when on_1 != on_2 the same way; HELD when on_1's step-0 loss hex equal off_1's and its step-0
  per-tensor fingerprints of the identity set (the last layer's four expert adapters) equal off_1's; FALSIFIED otherwise.
  P2 (layer-major): with both self-pairs in [SELF_LO, SELF_HI], LICENSED iff S_L >= S_MIN, else NO_GAIN; UNTESTED
  when a self-pair is outside. REPORTING: S_L in [BAND_LO, BAND_HI].
  P3 (stock): REPORTING, S_A and its self-pairs against the same band, against [A_BAND_LO, A_BAND_HI].
  P4: every on/off pair's timed-step peak difference (on - off) <= MEM_BAR_MIB.
  P5: no check error in any arm, the warm-up or the census (FALSIFIED); UNTESTED when a record is missing.
  P6 (REPORTING): the census's flagged syncs off - on per loop, against -1 and -4.
  P7 (REPORTING): held-out |on - off| <= HELD_TOL per loop.

    python dsk_reduce.py --dir RUN --out verdict.json --e4b-sha SHA [--dry]
    python dsk_reduce.py --self-test
"""
import argparse
import json
import os
import sys

SPEED = ("L_off_a", "L_on_a", "L_on_b", "L_off_b", "A_off_a", "A_on_a", "A_on_b", "A_off_b")
PROBE = ("PL_off_1", "PL_on_1", "PL_off_2", "PL_on_2", "PA_off_1", "PA_on_1", "PA_off_2", "PA_on_2")
PROBE_STEPS = {"L": 3, "A": 2}
SELF_LO, SELF_HI = 0.99, 1.01
S_MIN = 1.0204
BAND_LO, BAND_HI = 1.0256, 1.0870
A_BAND_LO, A_BAND_HI = 1.0109, 1.0358
MEM_BAR_MIB = 16
MEM_START_TOL_MIB = 16
HELD_TOL = 0.01
TIMED_REG = 32
WARM = 2
ACCUM = 4
SYNC_DIFF = {"L": -1, "A": -4}
CHECK = "check_error"
QWEN = "Qwen/Qwen3-30B-A3B"
QWEN_REV = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
TINY = "dsk-tiny"
N_LAYERS = {"reading": 48, "dry": 2}
MIB = 2 ** 20


def _ratio(a, b):
    return a / b if b else float("inf")


def _backwards(loop_key):
    return 1 if loop_key == "L" else ACCUM


def binding_problems(tag, rec, n):
    """Every step of the arm against the registered skip counters."""
    out = []
    loop_key = tag.lstrip("P")[0]
    passes = n * ACCUM
    for st in rec.get("steps", []):
        c = st.get("dsk", {})
        if rec.get("skip"):
            want = {"forwards": passes, "skipped": passes, "full": 0, "probes": 0, "probe_failures": 0,
                    "checks": _backwards(loop_key), "zero_weights": 0}
        else:
            want = {k: 0 for k in ("forwards", "skipped", "full", "probes", "probe_failures", "checks", "zero_weights")}
        bad = {k: (c.get(k), v) for k, v in want.items() if c.get(k) != v}
        if bad:
            out.append(f"{tag} step {st.get('step')}: skip counters {bad} (got, registered)")
    return out


def _void_reasons(recs, e4b_sha, dry):
    reasons = []
    n = N_LAYERS["dry" if dry else "reading"]
    missing = [t for t in SPEED if recs.get(t) is None]
    if missing:
        return [f"arm record missing: {t}" for t in missing], n
    oom = [t for t in SPEED if recs[t].get("oom") or recs[t].get("error")]
    if oom:
        return [f"{t}: {'OOM' if recs[t].get('oom') else 'error'} ({recs[t].get('oom') or recs[t].get('error')})"
                for t in oom], n
    for t in SPEED:
        r = recs[t]
        v = r.get("versions", {})
        if v.get("e4b_sha") != e4b_sha:
            reasons.append(f"{t}: e4b {v.get('e4b_sha')} is not the run's {e4b_sha}")
        if bool(r.get("dry")) != bool(dry):
            reasons.append(f"{t}: dry={r.get('dry')} in a {'dry run' if dry else 'reading'}")
        model = str(r.get("model", ""))
        if dry and os.path.basename(model.rstrip("/")) != TINY:
            reasons.append(f"{t}: the dry model is {model}, not the {TINY} fixture")
        if not dry and QWEN_REV not in model:
            reasons.append(f"{t}: model path {model} does not carry {QWEN}@{QWEN_REV}")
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
                  and (wu.get("layer_major_stagings_0") or 0) > 2 * n and wu.get("layer_major_stagings_1") == 2 * n
                  and wu.get("probes_1") == n and wu.get("probe_failures_1") == 0 and wu.get("probes_0") == 0
                  and wu.get("layer_major_probes_1") == 0 and not any(k.startswith(CHECK) for k in wu)):
            reasons.append(f"{t}: the warm-up record {wu} is not stock {2 * n} / {2 * n}, layer-major above {2 * n} "
                           f"(the drift guard) / {2 * n}, with the flag-on stock step probing {n} modules cleanly")
        if r.get(CHECK):
            continue                       # P5 FALSIFIED; its loop's speed verdict is VOID below, not the reading
        steps = r.get("steps", [])
        if len(steps) - WARM != TIMED_REG:
            reasons.append(f"{t}: {len(steps) - WARM} timed steps, registered {TIMED_REG}")
            continue
        loop_key = t[0]
        cold = ACCUM * (2 * n - 1) + 1 if loop_key == "A" else 2 * n
        steady = ACCUM * (2 * n - 1) if loop_key == "A" else 2 * n - 1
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


def _speed(recs, loop_key, s_min, band):
    off_a, on_a, on_b, off_b = (recs[f"{loop_key}_{m}"] for m in ("off_a", "on_a", "on_b", "off_b"))
    if any(r.get(CHECK) for r in (off_a, on_a, on_b, off_b)):
        return {"verdict": "VOID", "reason": "a DownSkipProbeError or DownSkipZeroWeightError in this loop's arms (P5)"}
    med = {k: r["summary"]["median_s"] for k, r in (("off_a", off_a), ("on_a", on_a), ("on_b", on_b), ("off_b", off_b))}
    self_off, self_on = _ratio(med["off_a"], med["off_b"]), _ratio(med["on_a"], med["on_b"])
    s = min(_ratio(med["off_a"], med["on_a"]), _ratio(med["off_b"], med["on_b"]))
    out = {"medians": med, "self_off": self_off, "self_on": self_on, "S": s,
           "in_band": band[0] <= s <= band[1], "band": list(band)}
    inside = all(SELF_LO <= x <= SELF_HI for x in (self_off, self_on))
    if s_min is None:
        out["verdict"] = "REPORTING"
        out["self_pairs_inside"] = inside
    elif not inside:
        out["verdict"] = "UNTESTED"
        out["reason"] = f"a self-pair outside [{SELF_LO}, {SELF_HI}]"
    else:
        out["verdict"] = "LICENSED" if s >= s_min else "NO_GAIN"
    return out


def _seq(rec):
    """What P1 compares for one probe arm: per step (loss hex, gradient fingerprint, per-tensor fingerprints), then the
    final adapters."""
    return ([(tuple(s.get("losses_hex", ())), s.get("grad_sha"), json.dumps(s.get("tensor_sha"), sort_keys=True))
             for s in rec.get("steps", [])], rec.get("adapter_sha_end"))


def _identity(probe, loop_key, n, probe_error):
    tags = [f"P{loop_key}_{m}" for m in ("off_1", "on_1", "off_2", "on_2")]
    if probe_error is not None:
        return {"verdict": "UNTESTED", "reason": f"the probe did not run: {probe_error}"}
    if any(probe.get(t) is None for t in tags):
        return {"verdict": "UNTESTED", "reason": f"probe record missing: {[t for t in tags if probe.get(t) is None]}"}
    off1, on1, off2, on2 = (probe[t] for t in tags)
    for t, r in zip(tags, (off1, on1, off2, on2)):
        for why in ("oom", CHECK, "error"):
            if r.get(why):
                return {"verdict": "UNTESTED", "reason": f"{t}: {why} ({r[why]})"}
        if len(r.get("steps", [])) != PROBE_STEPS[loop_key] or r.get("adapter_sha_end") is None:
            return {"verdict": "UNTESTED", "reason": f"{t}: {len(r.get('steps', []))} steps or no end fingerprint"}
        if r.get("adapter_sha_at_start") != r.get("adapter_sha_snapshot"):
            return {"verdict": "UNTESTED", "reason": f"{t}: did not start from the snapshot"}
        if any(not s.get("tensor_sha") for s in r["steps"]):
            return {"verdict": "UNTESTED", "reason": f"{t}: a step without per-tensor fingerprints"}
    bind = binding_problems(tags[1], on1, n) + binding_problems(tags[3], on2, n) + binding_problems(tags[0], off1, n) \
        + binding_problems(tags[2], off2, n)
    if bind:
        return {"verdict": "UNTESTED", "reason": "the probe's binding failed", "binding": bind}
    ident = sorted(on1.get("identity_set") or [])
    if len(ident) != 4 or ident != sorted(off1.get("identity_set") or []) \
            or not all(nm.startswith(f"model.layers.{n - 1}.mlp.experts.") for nm in ident):
        return {"verdict": "UNTESTED", "reason": f"the identity set is {ident}, not the last layer's four expert adapters"}
    for t, r in zip(tags, (off1, on1, off2, on2)):
        s0 = r["steps"][0]
        nz = s0.get("identity_nonzero") or {}
        if not r.get("probe_snapshot") or sorted(nz) != ident or not all(nz.values()) \
                or any(s0["tensor_sha"].get(nm) in (None, "-") for nm in ident):
            return {"verdict": "UNTESTED", "reason": f"{t}: the identity set's step-0 gradients are missing or zero, or the "
                                                     "arm did not start from the probe snapshot (B drawn)"}
    if _seq(off1) != _seq(off2):
        return {"verdict": "UNTESTED", "reason": "the control does not reproduce itself (off_1 != off_2)"}
    report = _p1_report(on1, off1, ident)
    if _seq(on1) != _seq(on2):
        return {"verdict": "FALSIFIED", "reason": "the skip does not reproduce itself (on_1 != on_2)", **report}
    s_on, s_off = on1["steps"][0], off1["steps"][0]
    if tuple(s_on.get("losses_hex", ())) != tuple(s_off.get("losses_hex", ())):
        return {"verdict": "FALSIFIED", "reason": "step 0's losses differ (the forward moved)", **report}
    moved = [nm for nm in ident if s_on["tensor_sha"].get(nm) != s_off["tensor_sha"].get(nm)]
    if moved:
        return {"verdict": "FALSIFIED", "reason": f"the identity set's step-0 gradients differ: {moved}", **report}
    return {"verdict": "HELD", **report}


def _p1_report(on1, off1, ident):
    """REPORTING: at step 0, how many trainable tensors' gradients are byte-equal on and off, and the normwise relative
    difference of the rest (the box's rel_diff_vs_off_1); the later steps' loss differences."""
    s_on, s_off = on1["steps"][0], off1["steps"][0]
    ton, toff = s_on.get("tensor_sha") or {}, s_off.get("tensor_sha") or {}
    equal = sorted(nm for nm in ton if ton.get(nm) == toff.get(nm))
    rel = [v for nm, v in (s_on.get("rel_diff_vs_off_1") or {}).items() if v is not None and nm not in equal]
    rel.sort()
    later = [[float.fromhex(a) - float.fromhex(b) for a, b in zip(x.get("losses_hex", ()), y.get("losses_hex", ()))]
             for x, y in zip(on1["steps"][1:], off1["steps"][1:])]
    return {"report": {"step0_tensors": len(ton), "step0_byte_equal": len(equal),
                       "step0_identity_set_equal": all(nm in equal for nm in ident),
                       "step0_rel_diff_rest": {"n": len(rel), "max": rel[-1] if rel else None,
                                               "median": rel[len(rel) // 2] if rel else None},
                       "later_step_loss_diffs": later}}


def _p5(recs, probe, census=None):
    """HELD only when every record exists and none, the warm-up and the census included, holds a check error."""
    hits = [t for t in SPEED if (recs.get(t) or {}).get(CHECK)] + [t for t in PROBE if (probe.get(t) or {}).get(CHECK)]
    wu = (recs.get(SPEED[0]) or {}).get("warmup") or {}
    hits += [f"warmup:{k}" for k in wu if k.startswith(CHECK)]
    c = (census or {}).get("census") or {}
    hits += [f"census:{k}" for k, v in c.items() if (v or {}).get(CHECK)]
    if hits:
        return {"verdict": "FALSIFIED", "arms": hits}
    missing = [t for t in SPEED if recs.get(t) is None] + [t for t in PROBE if probe.get(t) is None]
    if missing or not wu or not c:
        return {"verdict": "UNTESTED", "reason": "records missing: " + ", ".join(missing + ([] if wu else ["warm-up"])
                                                                                 + ([] if c else ["census"]))}
    return {"verdict": "HELD", "arms": []}


def reduce(recs, probe, census, probe_error, e4b_sha, dry=False):
    reasons, n = _void_reasons(recs, e4b_sha, dry)
    out = {"dry": bool(dry), "n_layers": n, "e4b_sha": e4b_sha}
    out["P1"] = {k: _identity(probe, k, n, probe_error) for k in ("L", "A")}     # scored under a VOID reading too
    out["P5"] = _p5(recs, probe, census)
    if reasons:
        out.update({"verdict": "VOID", "reasons": reasons})
        return out
    out["verdict"] = "VALID"
    out["P2"] = _speed(recs, "L", S_MIN, (BAND_LO, BAND_HI))
    out["P3"] = _speed(recs, "A", None, (A_BAND_LO, A_BAND_HI))
    pairs = [("L_off_a", "L_on_a"), ("L_off_b", "L_on_b"), ("A_off_a", "A_on_a"), ("A_off_b", "A_on_b")]
    mem = {}
    for off, on in pairs:
        if recs[on].get(CHECK) or recs[off].get(CHECK):
            continue
        mem[f"{on}-{off}"] = (recs[on]["summary"]["peak_alloc"] - recs[off]["summary"]["peak_alloc"]) / MIB
    out["P4"] = {"verdict": "HELD" if mem and max(mem.values()) <= MEM_BAR_MIB else ("FALSIFIED" if mem else "UNTESTED"),
                 "delta_mib": mem, "bar_mib": MEM_BAR_MIB}
    c = (census or {}).get("census", {})
    out["P6"] = {k: {"flagged_off_minus_on": (c.get(f"{k}_off", {}).get("flagged_syncs", 0)
                                              - c.get(f"{k}_on", {}).get("flagged_syncs", 0)) if c else None,
                     "registered": SYNC_DIFF[k], "census": {m: c.get(f"{k}_{m}") for m in ("off", "on")}}
                 for k in ("L", "A")}
    for k in ("L", "A"):
        d = out["P6"][k]["flagged_off_minus_on"]
        out["P6"][k]["verdict"] = "REPORTING: " + ("as registered" if d == SYNC_DIFF[k] else f"{d} against {SYNC_DIFF[k]}")
    p7 = {}
    for k in ("L", "A"):
        on = [recs[f"{k}_on_{x}"].get("heldout") for x in "ab"]
        off = [recs[f"{k}_off_{x}"].get("heldout") for x in "ab"]
        if None in on + off:
            p7[k] = {"verdict": "REPORTING: unread"}
            continue
        d = abs(sum(on) / 2 - sum(off) / 2)
        p7[k] = {"delta": d, "verdict": "REPORTING: " + ("within" if d <= HELD_TOL else "outside") + f" {HELD_TOL}"}
    out["P7"] = p7
    out["reporting"] = {"speed_arms_step0_grad_equal": {
        k: len({recs[t]["steps"][0].get("grad_sha") for t in SPEED if t[0] == k and recs[t].get("steps")}) == 1
        for k in ("L", "A")},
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

IDENT = [f"model.layers.47.mlp.experts.{p}_lora_{m}" for p in ("gate_up", "down") for m in "AB"]


def _fake(n=48, dry=False, sha="a" * 40):
    passes = n * ACCUM
    model = f"/root/.cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B/snapshots/{QWEN_REV}" if not dry else "/x/dsk-tiny"
    ident = IDENT if not dry else [x.replace("layers.47", "layers.1") for x in IDENT]
    base = {"versions": {"e4b_sha": sha, "torch": "2.8.0+cu128", "gnf4": "0.51.0"}, "dry": dry, "model": model,
            "n_fast": n, "n_offloaded": n, "ckpt": {"layers": n, "mode": "reentrant"}, "adapter_sha_at_start": "s",
            "adapter_sha_snapshot": "s", "mem_at_start": 100, "mem_baseline": 100,
            "warmup": {"stock_stagings_0": 2 * n, "stock_stagings_1": 2 * n, "layer_major_stagings_0": 4 * n + 1,
                       "layer_major_stagings_1": 2 * n, "probes_0": 0, "probes_1": n, "probe_failures_0": 0,
                       "probe_failures_1": 0, "layer_major_probes_0": 0, "layer_major_probes_1": 0},
            "adapter_sha_end": "end", "identity_set": ident}

    def counts(lk, on):
        if on:
            return {"forwards": passes, "skipped": passes, "full": 0, "probes": 0, "probe_failures": 0,
                    "checks": _backwards(lk), "zero_weights": 0}
        return {k: 0 for k in ("forwards", "skipped", "full", "probes", "probe_failures", "checks", "zero_weights")}

    recs = {}
    med = {"L_off_a": 2.600, "L_on_a": 2.445, "L_on_b": 2.446, "L_off_b": 2.601,
           "A_off_a": 6.017, "A_on_a": 5.860, "A_on_b": 5.861, "A_off_b": 6.016}
    for t in SPEED:
        lk, on = t[0], "_on_" in t
        cold = ACCUM * (2 * n - 1) + 1 if lk == "A" else 2 * n
        steady = ACCUM * (2 * n - 1) if lk == "A" else 2 * n - 1
        steps = [{"step": i, "stagings": cold if i == 0 else steady, "losses_hex": ["0x1.0p+0"] * ACCUM,
                  "dsk": counts(lk, on), "grad_sha": "g"} for i in range(WARM + TIMED_REG)]
        r = dict(base, tag=t, skip=on, steps=steps,
                 summary={"median_s": med[t], "peak_alloc": 8 * 2 ** 30 + (5 * MIB if on else 0)}, heldout=1.07)
        recs[t] = json.loads(json.dumps(r))
    probe = {}
    for t in PROBE:
        lk, on = t[1], "_on_" in t
        steps = []
        for i in range(PROBE_STEPS[lk]):
            tsha = {nm: f"t{i}" for nm in ident}
            tsha["model.layers.0.mlp.experts.down_lora_A"] = f"o{i}" if on else f"f{i}"   # moved by the rebuilt gw
            st = {"step": i, "losses_hex": [f"0x1.{i}p+0" if (i == 0 or not on) else f"0x1.{i}8p+0"] * ACCUM,
                  "grad_sha": f"{'o' if on else 'f'}{i}", "tensor_sha": tsha, "dsk": counts(lk, on)}
            st["identity_nonzero"] = {nm: True for nm in ident}
            if on and i == 0:
                st["rel_diff_vs_off_1"] = {**{nm: 0.0 for nm in ident}, "model.layers.0.mlp.experts.down_lora_A": 3e-3}
            steps.append(st)
        probe[t] = json.loads(json.dumps(dict(base, tag=t, skip=on, steps=steps, probe_snapshot=True)))
    census = {"census": {"L_off": {"flagged_syncs": 400}, "L_on": {"flagged_syncs": 401},
                         "A_off": {"flagged_syncs": 400}, "A_on": {"flagged_syncs": 404}}}
    return recs, probe, census


def self_test():
    n = 0
    sha = "a" * 40

    def run(mut=None, pmut=None, dry=False, err=None, census_mut=None):
        recs, probe, census = _fake(n=2 if dry else 48, dry=dry, sha=sha)
        if mut:
            mut(recs)
        if pmut:
            pmut(probe)
        if census_mut:
            census_mut(census)
        return reduce(recs, probe, census, err, sha, dry=dry)

    v = run()
    assert v["verdict"] == "VALID" and v["P2"]["verdict"] == "LICENSED", v
    assert v["P1"]["L"]["verdict"] == "HELD" and v["P1"]["A"]["verdict"] == "HELD", v["P1"]
    assert v["P1"]["L"]["report"]["step0_byte_equal"] == 4 and v["P1"]["L"]["report"]["step0_rel_diff_rest"]["n"] == 1
    assert v["P4"]["verdict"] == "HELD" and v["P5"]["verdict"] == "HELD" and v["P3"]["verdict"] == "REPORTING"
    assert v["P6"]["L"]["verdict"].endswith("registered") and v["P6"]["A"]["verdict"].endswith("registered")
    n += 1
    assert run(dry=True)["verdict"] == "VALID"
    n += 1
    voids = {
        "missing arm": lambda r: r.pop("L_on_b"),
        "oom": lambda r: r["A_on_a"].update(oom="step 3"),
        "other e4b": lambda r: r["L_off_a"]["versions"].update(e4b_sha="b" * 40),
        "dry record": lambda r: r["L_off_a"].update(dry=True),
        "other model": lambda r: r["L_off_a"].update(model="/m/other"),
        "47 patched": lambda r: r["A_off_b"].update(n_fast=47),
        "hf checkpoint": lambda r: r["A_off_b"]["ckpt"].update(mode="offload"),
        "not from snapshot": lambda r: r["L_on_a"].update(adapter_sha_at_start="x"),
        "start memory": lambda r: r["L_on_a"].update(mem_at_start=100 + 17 * MIB),
        "warm-up differs": lambda r: r["A_on_b"]["warmup"].update(stock_stagings_1=95),
        "warm-up without the guard": lambda r: [r[t]["warmup"].update(layer_major_stagings_0=96) for t in SPEED],
        "warm-up on not cold": lambda r: [r[t]["warmup"].update(layer_major_stagings_1=95) for t in SPEED],
        "warm-up probed too few": lambda r: [r[t]["warmup"].update(probes_1=47) for t in SPEED],
        "warm-up probe failed": lambda r: [r[t]["warmup"].update(probe_failures_1=1) for t in SPEED],
        "warm-up check error": lambda r: [r[t]["warmup"].update(check_error_1="DownSkipProbeError: x") for t in SPEED],
        "other revision": lambda r: r["L_off_a"].update(model="/h/models--Qwen--Qwen3-30B-A3B/snapshots/" + "0" * 40),
        "speed arm error": lambda r: r["L_on_b"].update(error="RuntimeError: x"),
        "31 timed": lambda r: r["L_off_b"]["steps"].pop(),
        "not cold": lambda r: r["L_on_a"]["steps"][0].update(stagings=95),
        "steady 96": lambda r: r["L_on_a"]["steps"][7].update(stagings=96),
        "stock steady": lambda r: r["A_off_a"]["steps"][5].update(stagings=381),
        "step 0 losses": lambda r: r["A_on_b"]["steps"][0].update(losses_hex=["0x1.1p+0"] * ACCUM),
        "on not skipping": lambda r: r["L_on_b"]["steps"][9]["dsk"].update(skipped=191, full=1),
        "on reads the flag twice": lambda r: r["A_on_a"]["steps"][4]["dsk"].update(checks=5),
        "on probing again": lambda r: r["A_on_a"]["steps"][4]["dsk"].update(probes=1),
        "off skipping": lambda r: r["L_off_a"]["steps"][2]["dsk"].update(skipped=1),
        "off recording": lambda r: r["A_off_b"]["steps"][2]["dsk"].update(forwards=4),
        "mixed stacks": lambda r: r["A_off_b"]["versions"].update(torch="2.9.0"),
    }
    for name, mut in voids.items():
        got = run(mut=mut)
        assert got["verdict"] == "VOID", (name, got)
        n += 1
    got = run(mut=lambda r: [r[t]["warmup"].update(check_error_1="DownSkipProbeError: x") for t in SPEED])
    assert got["P5"]["verdict"] == "FALSIFIED", got["P5"]
    n += 1
    # P2's verdicts
    got = run(mut=lambda r: (r["L_on_a"]["summary"].update(median_s=2.560), r["L_on_b"]["summary"].update(median_s=2.561)))
    assert got["P2"]["verdict"] == "NO_GAIN" and abs(got["P2"]["S"] - min(2.600 / 2.560, 2.601 / 2.561)) < 1e-12, got["P2"]
    n += 1
    got = run(mut=lambda r: r["L_off_b"]["summary"].update(median_s=2.627))       # self_off 0.98972
    assert got["P2"]["verdict"] == "UNTESTED", got["P2"]
    n += 1
    got = run(mut=lambda r: r["L_on_b"]["summary"].update(median_s=2.4205))       # self_on 1.01012: just outside
    assert got["P2"]["verdict"] == "UNTESTED", got["P2"]
    n += 1
    got = run(mut=lambda r: (r["L_on_a"]["summary"].update(median_s=2.5480), r["L_on_b"]["summary"].update(median_s=2.5490)))
    assert got["P2"]["verdict"] == "LICENSED" and got["P2"]["S"] >= S_MIN, got["P2"]          # S just over 1.0204
    n += 1
    got = run(mut=lambda r: (r["L_on_a"]["summary"].update(median_s=2.5482), r["L_on_b"]["summary"].update(median_s=2.5492)))
    assert got["P2"]["verdict"] == "NO_GAIN" and got["P2"]["S"] < S_MIN, got["P2"]            # S just under
    n += 1
    assert run()["P2"]["in_band"] and not run(mut=lambda r: (r["L_on_a"]["summary"].update(median_s=2.3),
                                                           r["L_on_b"]["summary"].update(median_s=2.3)))["P2"]["in_band"]
    n += 1
    # a check error in an arm: P5 FALSIFIED, its loop's speed VOID, the reading not VOID
    got = run(mut=lambda r: (r["L_on_a"].update(check_error="step 4: ..."), r["L_on_a"]["steps"].__delitem__(slice(5, None))))
    assert got["verdict"] == "VALID" and got["P5"]["verdict"] == "FALSIFIED" and got["P2"]["verdict"] == "VOID", got
    n += 1
    # P4
    got = run(mut=lambda r: r["A_on_b"]["summary"].update(peak_alloc=8 * 2 ** 30 + 17 * MIB))
    assert got["P4"]["verdict"] == "FALSIFIED", got["P4"]
    n += 1
    got = run(mut=lambda r: r["A_on_b"]["summary"].update(peak_alloc=8 * 2 ** 30 + 16 * MIB))
    assert got["P4"]["verdict"] == "HELD", got["P4"]
    n += 1
    # P1's verdicts
    got = run(pmut=lambda p: p["PL_off_2"]["steps"][2].update(grad_sha="x"))
    assert got["P1"]["L"]["verdict"] == "UNTESTED" and got["P1"]["A"]["verdict"] == "HELD", got["P1"]
    n += 1
    got = run(pmut=lambda p: p["PL_off_2"]["steps"][1]["tensor_sha"].update({IDENT[0]: "x"}))
    assert got["P1"]["L"]["verdict"] == "UNTESTED", got["P1"]                 # the per-tensor prints are compared too
    n += 1
    got = run(pmut=lambda p: p["PL_on_2"]["steps"][1].update(grad_sha="x"))
    assert got["P1"]["L"]["verdict"] == "FALSIFIED" and "itself" in got["P1"]["L"]["reason"], got["P1"]
    n += 1
    got = run(pmut=lambda p: [p[t]["steps"][0].update(losses_hex=["0x1.8p+0"] * ACCUM) for t in ("PA_on_1", "PA_on_2")])
    assert got["P1"]["A"]["verdict"] == "FALSIFIED" and "forward" in got["P1"]["A"]["reason"], got["P1"]
    n += 1
    got = run(pmut=lambda p: [p[t]["steps"][0]["tensor_sha"].update({IDENT[3]: "x"}) for t in ("PL_on_1", "PL_on_2")])
    assert got["P1"]["L"]["verdict"] == "FALSIFIED" and IDENT[3] in got["P1"]["L"]["reason"], got["P1"]
    n += 1
    got = run(pmut=lambda p: [p[t]["steps"][1].update(losses_hex=["0x1.4p+0"] * ACCUM) for t in ("PL_on_1", "PL_on_2")])
    assert got["P1"]["L"]["verdict"] == "HELD", got["P1"]                     # later steps may move: reported, not ruled
    n += 1
    got = run(pmut=lambda p: [p[t].update(identity_set=IDENT[:3]) for t in PROBE])
    assert got["P1"]["L"]["verdict"] == "UNTESTED", got["P1"]
    n += 1
    got = run(pmut=lambda p: p["PL_on_1"]["steps"][0]["dsk"].update(skipped=0, full=192))
    assert got["P1"]["L"]["verdict"] == "UNTESTED", got["P1"]          # an on arm that did not skip tests nothing
    n += 1
    got = run(pmut=lambda p: p["PA_off_2"]["steps"].pop())
    assert got["P1"]["A"]["verdict"] == "UNTESTED", got["P1"]
    n += 1
    got = run(pmut=lambda p: p["PA_on_1"]["steps"][1].pop("tensor_sha"))
    assert got["P1"]["A"]["verdict"] == "UNTESTED", got["P1"]
    n += 1
    got = run(err="RuntimeError: refused")
    assert got["P1"]["L"]["verdict"] == got["P1"]["A"]["verdict"] == "UNTESTED", got["P1"]
    n += 1
    got = run(pmut=lambda p: p["PL_on_1"].update(check_error="step 0"))
    assert got["P1"]["L"]["verdict"] == "UNTESTED" and got["P5"]["verdict"] == "FALSIFIED", got
    n += 1
    got = run(pmut=lambda p: p["PA_off_1"].update(error="RuntimeError: deterministic"))
    assert got["P1"]["A"]["verdict"] == "UNTESTED" and "deterministic" in got["P1"]["A"]["reason"], got["P1"]
    n += 1
    got = run(mut=lambda r: r.pop("A_off_a"), pmut=lambda p: [p[t]["steps"][0]["tensor_sha"].update({IDENT[1]: "x"})
                                                             for t in ("PL_on_1", "PL_on_2")])
    assert got["verdict"] == "VOID" and got["P1"]["L"]["verdict"] == "FALSIFIED" and got["P5"]["verdict"] == "UNTESTED"
    n += 1
    got = run(pmut=lambda p: p["PL_off_1"]["steps"][0]["identity_nonzero"].update({IDENT[0]: False}))
    assert got["P1"]["L"]["verdict"] == "UNTESTED", got["P1"]          # a zero gradient matches trivially
    n += 1
    got = run(pmut=lambda p: [p[t]["steps"][0]["tensor_sha"].update({IDENT[2]: "-"}) for t in PROBE])
    assert got["P1"]["L"]["verdict"] == "UNTESTED", got["P1"]          # so does a missing one
    n += 1
    got = run(pmut=lambda p: p["PA_on_2"].update(probe_snapshot=False))
    assert got["P1"]["A"]["verdict"] == "UNTESTED", got["P1"]
    n += 1
    got = run(census_mut=lambda c: c["census"]["A_on"].update(check_error="DownSkipZeroWeightError: x"))
    assert got["P5"]["verdict"] == "FALSIFIED", got["P5"]
    n += 1
    got = reduce({t: None for t in SPEED}, {t: None for t in PROBE}, None, None, sha)
    assert got["verdict"] == "VOID" and got["P5"]["verdict"] == "UNTESTED", got["P5"]   # nothing ran: never HELD
    n += 1
    got = run(census_mut=lambda c: c["census"]["L_on"].update(flagged_syncs=300))
    assert got["verdict"] == "VALID" and "against -1" in got["P6"]["L"]["verdict"]
    n += 1
    assert (S_MIN, SELF_LO, SELF_HI, BAND_LO, BAND_HI, MEM_BAR_MIB, TIMED_REG) == (1.0204, 0.99, 1.01, 1.0256, 1.087, 16, 32)
    assert (A_BAND_LO, A_BAND_HI) == (1.0109, 1.0358)
    assert SYNC_DIFF == {"L": -1, "A": -4} and N_LAYERS == {"reading": 48, "dry": 2}
    n += 1
    print(f"dsk_reduce self-test OK ({n}/{n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dir")
    p.add_argument("--out")
    p.add_argument("--e4b-sha")
    p.add_argument("--dry", action="store_true")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    recs, probe, census, err = load(a.dir)
    v = reduce(recs, probe, census, err, a.e4b_sha, dry=a.dry)
    json.dump(v, open(a.out, "w"), indent=1, sort_keys=True)
    print("DSK_VERDICT " + json.dumps({k: (v[k] if k in ("verdict", "reasons") else v[k].get("verdict") if isinstance(v.get(k), dict) and "verdict" in v[k] else v.get(k))
                                       for k in ("verdict", "reasons", "P2", "P4", "P5") if k in v}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
