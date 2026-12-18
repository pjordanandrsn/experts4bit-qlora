#!/usr/bin/env python3
"""frp_reduce.py -- lane FRP's reducer (bench/frp/FRP-PREREG.md, "The rules"; #2297). Reads what ``frp_box.py`` wrote in
``--dir``: the package process's ``warmup_pkg.json``, ``arm_P1-<r>.json``, ``arm_P4-<r>.json``, ``arm_B1-<r>.json`` and
``router_pkg.json``; the bench-switch process's ``warmup_frl.json``, ``arm_F1-01.json``, ``arm_F4-01.json`` and
``router_frl.json``. Writes ``verdict.json``: VOID with its reasons, or READ with Q1 (XMF's held-out check of ``moe_group = 4``
under the package option), Q2 (the option's step-0 bytes against the bench switch's), Q3 (the option's step-time cost at
``g = 1`` and ``moe_group = 4``'s speed-up under it) and the REPORTING readings.

Amendment 1 (``FRP-PREREG-AMENDMENT-1.md``): only the package process's records can make the reading VOID; a missing,
failed or mismatched bench-switch process makes Q2 UNTESTED (A1.4). Q2 also needs every ``P1`` and ``P4`` draw to repeat its
first draw's step-0 bytes (A1.3); Q3 needs each kind's half-``a`` / half-``b`` wall ratio in [0.98, 1.02] (A1.5). Every
round's ``B1`` step-0 bytes must differ from its ``P1``'s, and ``B1`` starts against the baseline less the copies' bytes
(A1.6, A1.7); ``router_pkg.json`` names the files the package process ran (A1.8).

    python frp_reduce.py --dir DIR --out verdict.json
    python frp_reduce.py --self-test

Lane XNF's statistics are imported from ``bench/xnf/xnf_reduce.py`` unchanged (``contrast``, XN3's; ``sd_interval``). The
record checks follow lane XOF's for OLMoE (16 layers; 32 then 31 stagings; 64 and 32 dispatches carrying 128 micro-batches
at ``g`` = 2 and 4; the router's calls ``2 x 34 x ceil(4/g) + 8`` per layer and arm). The reducer fails closed: any exception
while reading the records reads VOID with its reason.
"""
import argparse
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", "xnf")):
    if os.path.exists(os.path.join(_p, "xnf_reduce.py")) and _p not in sys.path:
        sys.path.insert(0, _p)
        break
import xnf_reduce as XR  # noqa: E402  (lane XNF's reducer: its statistics, unchanged)

contrast, sd_interval = XR.contrast, XR.sd_interval

K = 20                                      # draws per arm in the package process
KINDS = ("P1", "P4", "B1")                  # option on at g = 1 and 4; option off (the stock router) at g = 1
F_TAGS = ("F1-01", "F4-01")                 # the bench-switch process
ROUND_S_F = 90                              # the bench-switch process starts an arm only with this long left
N_LAYERS = 16                               # OLMoE-1B-7B
CLS = "OlmoeForCausalLM"
ACCUM, MB_ROWS, HELD_ROWS = 4, 2, 16
STAGE0, STEADY = 32, 31
WARM, TIMED = 2, 32
MEM_START_TOL = 16 * 2 ** 20
BAR = 0.02                                  # XMB's N3 bar, through XN3, XMF and XOF: held-out loss, nats
G1_BAR = 1e-2
G2_BAR = 0.9
COST_BAR = 1.03                             # Q3: the option's g = 1 step time over the stock router's
S4_BAR = 1.20                               # Q3: moe_group = 4's speed-up under the option
HALVES = {"a": range(1, 11), "b": range(11, 21)}
SELF_PAIR = (0.98, 1.02)                    # Amendment 1, A1.5: each kind's half-a / half-b median wall, inclusive
COPIES = ("frp_box.py", "fp32_router.py")   # Amendment 1, A1.8: the files router_pkg.json must name
XOF_STEP0 = {                               # Amendment 1, A1.6 (REPORTING): lane XOF's step-0 losses on this recipe
    "B1": ["0x1.3b417c0000000p+0", "0x1.c028ae0000000p+0", "0x1.689e760000000p+0", "0x1.a7ec8e0000000p+0"],
    "F1": ["0x1.419d860000000p+0", "0x1.bf8cc60000000p+0", "0x1.68f2340000000p+0", "0x1.a7d2f20000000p+0"]}
TF32_OFF = {"allow_tf32": False, "float32_matmul_precision": "highest"}
PINS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2",
        "gnf4_commit": "30adb1bfa76f95f9ce4a4c29734b8f36de907eca", "model_revision": "7f1c97f440f06ce36705e4f2b843edb5925f4498"}


def round_order(r):
    """Round ``r`` (1-based): odd rounds P1, P4, B1; even rounds B1, P4, P1."""
    return KINDS if r % 2 else tuple(reversed(KINDS))


def tags(k=K):
    return tuple(f"{kind}-{r:02d}" for r in range(1, k + 1) for kind in round_order(r))


def rounds(ts):
    """[(round, [tags])] in run order."""
    out = []
    for t in ts:
        if not out or out[-1][0] != round_of(t):
            out.append((round_of(t), []))
        out[-1][1].append(t)
    return out


def kind_of(tag):
    return tag[:2]


def group_of(tag):
    return int(tag[1])


def round_of(tag):
    return int(tag[3:])


def option_on(tag):
    """The fp32 router is on for P (the package option) and F (the bench switch); off for B (the stock router)."""
    return tag[0] in "PF"


RECIPE = {"seq": 2048, "mb_rows": 2, "accum": 4, "warm": 2, "timed": 32, "seed": 3407, "lr": 2e-4, "r": 16, "alpha": 16,
          "held_rows": 16, "k": K, "tags": list(tags()), "f_tags": list(F_TAGS)}


def expected_xmb(g):
    if g == 1:
        return {"dispatches": 0, "micro_batches": 0}
    return {"dispatches": 2 * N_LAYERS * -(-ACCUM // g), "micro_batches": 2 * N_LAYERS * ACCUM}


def expected_router_calls(g):
    """Per layer and arm with the fp32 router on: every step's ceil(ACCUM / g) dispatches in the forward and in the
    checkpoint's recompute, then the held-out loss's HELD_ROWS / MB_ROWS forwards (280 at g = 1, 76 at g = 4)."""
    return 2 * (WARM + TIMED) * -(-ACCUM // g) + HELD_ROWS // MB_ROWS


# ------------------------------------------------------------------------------------------------------------ records --

def _load(d):
    def read(name):
        p = os.path.join(d, name)
        if not os.path.exists(p):
            return None
        try:
            with open(p) as f:
                return json.load(f)
        except (OSError, ValueError) as e:
            return {"_unreadable": f"{type(e).__name__}: {e}"}
    return {"warmup": {v: read(f"warmup_{v}.json") for v in ("pkg", "frl")},
            "router": {v: read(f"router_{v}.json") for v in ("pkg", "frl")},
            "arms": {t: read(f"arm_{t}.json") for t in tags() + F_TAGS}}


def _ok(r):
    return isinstance(r, dict) and "_unreadable" not in r


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _stack(rec):
    v = rec.get("versions") or {}
    return {k: v.get(k) for k in ("torch", "transformers", "bitsandbytes", "gnf4", "gnf4_commit", "e4b", "e4b_commit",
                                  "model_revision", "gpu", "cc")}


def _common_checks(name, r, reasons, process):
    if r.get("recipe") != RECIPE:
        reasons.append(f"{name}: recipe is not the registered one")
    if r.get("process") != process:
        reasons.append(f"{name}: process {r.get('process')!r}, not {process!r}")
    if r.get("model_class") != CLS:
        reasons.append(f"{name}: the model loaded as {r.get('model_class')!r}, not {CLS}")
    if r.get("n_fast") != N_LAYERS:
        reasons.append(f"{name}: enable_fast_train patched {r.get('n_fast')}, not {N_LAYERS}")
    if r.get("n_offloaded") != N_LAYERS:
        reasons.append(f"{name}: {r.get('n_offloaded')} offload handles, not {N_LAYERS}")
    ck = r.get("ckpt") or {}
    if ck.get("layers") != N_LAYERS or ck.get("mode") != "reentrant":
        reasons.append(f"{name}: e4b's checkpoint on {ck.get('layers')} layer(s), mode {ck.get('mode')!r}, not "
                       f"{N_LAYERS} reentrant")


def _warmup_checks(name, warm, reasons):
    if warm.get("error") is not None:
        reasons.append(f"{name}: the warm-up raised {str(warm['error'])[:200]}")
        return
    calls = [c.get("moe_group") for c in warm.get("calls", [])]
    if calls != [1, 2, 4]:
        reasons.append(f"{name}: the warm-up's calls are {calls}, not [1, 2, 4]")
    guards = {c.get("moe_group"): c.get("guard") for c in warm.get("calls", [])}
    for g in (2, 4):
        if not isinstance(guards.get(g), dict) or not _finite(guards[g].get("max_rel_diff")):
            reasons.append(f"{name}: the warm-up's g={g} guard reading is missing")


def _pkg_receipt_checks(rr, reasons):
    if not _ok(rr):
        reasons.append("router_pkg.json is missing or unreadable")
        return
    for when in ("tf32_at_start", "tf32_at_receipt"):
        if rr.get(when) != TF32_OFF:
            reasons.append(f"router_pkg: {when} is {rr.get(when)!r}, not TF32 off at precision 'highest'")
    en = rr.get("enable") or {}
    if en.get("layers") != N_LAYERS or en.get("weights_dtype") != "torch.bfloat16":
        reasons.append(f"router_pkg: the option enabled {en.get('layers')} layer(s) with weights dtype "
                       f"{en.get('weights_dtype')!r}, not {N_LAYERS} and torch.bfloat16")
    if rr.get("rounds_run") != K:
        reasons.append(f"router_pkg: {rr.get('rounds_run')} rounds run, not {K}")
    if not _finite(en.get("copy_bytes")) or en["copy_bytes"] <= 0:
        reasons.append(f"router_pkg: the option's copy_bytes is {en.get('copy_bytes')!r}")
    cp = rr.get("copies") or {}
    bad = [n for n in COPIES if not (isinstance(cp.get(n), str) and len(cp[n]) == 64)]
    if bad:
        reasons.append(f"router_pkg: copies has no sha256 for {bad}")


def _frl_receipt_checks(rr, reasons):
    """FRL's switch took: its evidence, at the end of the process."""
    if not _ok(rr):
        reasons.append("router_frl.json is missing or unreadable")
        return
    rc = rr.get("receipt") or {}
    for when in ("tf32_at_start", "tf32_at_receipt"):
        if rc.get(when) != TF32_OFF:
            reasons.append(f"router_frl: {when} is {rc.get(when)!r}, not TF32 off at precision 'highest'")
    if rc.get("router") != "fp32" or rc.get("probe_dtype") != "torch.bfloat16":
        reasons.append(f"router_frl: the switch recorded router {rc.get('router')!r}, probe dtype {rc.get('probe_dtype')!r}")
    ev = rc.get("evidence") or []
    if [e.get("layer") for e in ev] != list(range(N_LAYERS)):
        reasons.append(f"router_frl: evidence for {len(ev)} layer(s), not {N_LAYERS}")
        return
    bad = [e["layer"] for e in ev if not (e.get("rebound") is True and e.get("logits_dtypes") == ["torch.float32"]
                                          and e.get("weights_dtypes") == ["torch.bfloat16"]
                                          and e.get("weight_bits_equal") is True)]
    if bad:
        reasons.append(f"router_frl: the switch's evidence fails at layers {bad[:5]}")


def _arm_problem(t, a):
    if a is None:
        return f"arm {t} is missing"
    if not _ok(a):
        return f"arm {t} is unreadable"
    if a.get("oom"):
        return f"arm {t} hit OOM ({str(a['oom'])[:120]})"
    if a.get("error"):
        return f"arm {t} raised {str(a['error'])[:160]}"
    return None


def _arm_checks(t, a, warm, reasons, copy_bytes=0):
    """``copy_bytes``: the option's fp32 copies, freed while it is off; a ``B`` arm starts that far under the baseline
    measured with the option on (Amendment 1, A1.7)."""
    g = group_of(t)
    if a.get("adapter_sha_at_start") != a.get("adapter_sha_snapshot") or a.get("adapter_sha_snapshot") != warm.get(
            "adapter_sha_snapshot"):
        reasons.append(f"{t} did not start from the snapshot")
    mb, ms = warm.get("mem_baseline"), a.get("mem_at_start")
    if _finite(mb) and not option_on(t):
        mb = mb - (copy_bytes if _finite(copy_bytes) else 0)
    if not _finite(mb) or not _finite(ms) or abs(ms - mb) > MEM_START_TOL:
        reasons.append(f"{t}: arm-start memory {ms} is more than 16 MiB off the baseline {mb}")
    if a.get("moe_group") != g:
        reasons.append(f"{t}: moe_group {a.get('moe_group')}, not {g}")
    want = [expected_router_calls(g)] * N_LAYERS if option_on(t) else [None] * N_LAYERS
    if a.get("router_calls") != want:
        reasons.append(f"{t}: the routers' calls this arm {sorted({str(c) for c in a.get('router_calls') or []})}, not "
                       f"{want[0]} at each of {N_LAYERS} layers")
    steps = a.get("steps") or []
    if len(steps) != WARM + TIMED:
        reasons.append(f"{t}: {len(steps)} steps, not {WARM + TIMED}")
        return
    if steps[0].get("stagings") != STAGE0 or any(s.get("stagings") != STEADY for s in steps[1:]):
        reasons.append(f"{t}: stagings {steps[0].get('stagings')} then "
                       f"{sorted({str(s.get('stagings')) for s in steps[1:]})}, not {STAGE0} then {STEADY}")
    want_x = expected_xmb(g)
    bad = [s.get("step") for s in steps if (s.get("xmb") or {}) != want_x]
    if bad:
        reasons.append(f"{t}: steps {bad[:5]} did not count {want_x}")
    dg = [((s.get("kernel") or {}).get("FAST_TRAIN_STATS") or {}).get("det_gather") for s in steps]
    if any(not isinstance(x, int) or isinstance(x, bool) or x != 0 for x in dg):
        reasons.append(f"{t}: deterministic-gather forwards {sorted({str(x) for x in dg})} a step, not 0")
    if not all(_finite(s.get("wall_s")) for s in steps):
        reasons.append(f"{t}: a step has no wall clock")
    if not _finite((steps[0].get("grads_vs_ref") or {}).get("cosine")):
        reasons.append(f"{t}: no step-0 gradient comparison")
    if not _finite(a.get("heldout")):
        reasons.append(f"{t}: no finite held-out loss")


# ------------------------------------------------------------------------------------------------------------ the rule --

ANSWER = {"NOISE": "PASSES", "WITHIN_BAR_SHIFT": "PASSES", "BEYOND_BAR": "BEYOND_BAR", "SHIFT_UNSIZED": "NOT_PLACED",
          "UNRESOLVED": "NOT_PLACED"}


def arm_wall(a):
    """An arm's wall: the median of its timed steps' walls (steps 2 to 33)."""
    return statistics.median(s["wall_s"] for s in a["steps"][WARM:WARM + TIMED])


def _speed(arms):
    """Q3: per round the option's cost c_r = wall(P1_r) / wall(B1_r) and the speed-up s_r = wall(P1_r) / wall(P4_r); each
    half's median; the registered readings."""
    c = {r: arm_wall(arms[f"P1-{r:02d}"]) / arm_wall(arms[f"B1-{r:02d}"]) for r in range(1, K + 1)}
    s = {r: arm_wall(arms[f"P1-{r:02d}"]) / arm_wall(arms[f"P4-{r:02d}"]) for r in range(1, K + 1)}
    ch = {h: statistics.median(c[r] for r in rs) for h, rs in HALVES.items()}
    sh = {h: statistics.median(s[r] for r in rs) for h, rs in HALVES.items()}
    cost = ("NO_COST" if all(v <= COST_BAR for v in ch.values()) else
            "COST" if all(v > COST_BAR for v in ch.values()) else "SPLIT")
    g4 = ("FASTER" if all(v >= S4_BAR for v in sh.values()) else
          "SHORT" if all(v < S4_BAR for v in sh.values()) else "SPLIT")
    self_pairs = {kind: statistics.median(arm_wall(arms[f"{kind}-{r:02d}"]) for r in HALVES["a"])
                  / statistics.median(arm_wall(arms[f"{kind}-{r:02d}"]) for r in HALVES["b"]) for kind in KINDS}
    drift = {kind: v for kind, v in self_pairs.items() if not SELF_PAIR[0] <= v <= SELF_PAIR[1]}
    out = {"cost": {"reading": cost, "halves": ch, "bar": COST_BAR, "per_round": c},
           "g4": {"reading": g4, "halves": sh, "bar": S4_BAR, "per_round": s},
           "self_pairs": {"ratios": self_pairs, "interval": list(SELF_PAIR), "drifting": drift}}
    if drift:                               # Amendment 1, A1.5: both readings reported, not read
        for q in ("cost", "g4"):
            out[q]["computed"] = out[q]["reading"]
            out[q]["reading"] = "UNTESTED"
    return out


def _identity(arms, frl_reasons):
    """Q2: P1-01 against F1-01 and P4-01 against F4-01, step 0's per-micro-batch losses as hex. UNTESTED when the
    bench-switch process's records fail (Amendment 1, A1.4) or a P1 / P4 draw does not repeat its first (A1.3)."""
    if frl_reasons:
        return {"reading": "UNTESTED", "why": "the bench-switch process", "reasons": frl_reasons}
    unrepeated = [f"{kind}-{r:02d}" for kind in ("P1", "P4") for r in range(2, K + 1)
                  if arms[f"{kind}-{r:02d}"].get("step0_hex") != arms[f"{kind}-01"].get("step0_hex")]
    out, equal = {}, True
    for p, f in (("P1-01", "F1-01"), ("P4-01", "F4-01")):
        hp, hf = arms[p].get("step0_hex"), arms[f].get("step0_hex")
        lp, lf = arms[p].get("step0_losses") or [], arms[f].get("step0_losses") or []
        same = isinstance(hp, list) and hp == hf and len(hp) == ACCUM
        diffs = [abs(x - y) for x, y in zip(lp, lf)] if len(lp) == len(lf) == ACCUM else []
        out[f"{p}~{f}"] = {"equal": same, "max_abs": max(diffs) if diffs else None,
                           "max_rel": max(d / abs(y) for d, y in zip(diffs, lf) if y) if diffs else None}
        equal = equal and same
    if unrepeated:
        return {"reading": "UNTESTED", "why": "a P1 or P4 draw did not repeat its first draw's step-0 bytes",
                "unrepeated": unrepeated, "computed": "BYTE_EQUAL" if equal else "DIFFERS", "pairs": out}
    return {"reading": "BYTE_EQUAL" if equal else "DIFFERS", "pairs": out}


def _frl_checks(recs, wp):
    """The bench-switch process's records (Amendment 1, A1.4): their failures make Q2 UNTESTED, not the reading VOID."""
    reasons = []
    wf, arms = recs["warmup"]["frl"], recs["arms"]
    if not _ok(wf):
        return ["warmup_frl.json is missing or unreadable (the process failed or was skipped)"]
    _common_checks("warmup_frl", wf, reasons, "frl")
    _warmup_checks("warmup_frl", wf, reasons)
    _frl_receipt_checks(recs["router"]["frl"], reasons)
    for t in F_TAGS:
        prob = _arm_problem(t, arms.get(t))
        if prob:
            reasons.append(prob)
            continue
        _common_checks(t, arms[t], reasons, "frl")
        _arm_checks(t, arms[t], wf, reasons)
    if reasons:
        return reasons
    for key in ("plan_sha256", "held_sha256"):
        if {r.get(key) for r in [wf] + [arms[t] for t in F_TAGS]} != {wp.get(key)}:
            reasons.append(f"{key}: the bench-switch process's differs from the package process's")
    if wf.get("adapter_sha_snapshot") != wp.get("adapter_sha_snapshot"):
        reasons.append("the two processes' adapter snapshots differ")
    want = json.dumps(_stack(wp), sort_keys=True)
    if any(json.dumps(_stack(r), sort_keys=True) != want for r in [wf] + [arms[t] for t in F_TAGS]):
        reasons.append("the bench-switch process's stack differs from the package process's")
    return reasons


def _reduce(recs):
    reasons = []
    wp = recs["warmup"]["pkg"]
    arms = recs["arms"]
    if not _ok(wp):
        reasons.append("warmup_pkg.json is missing or unreadable")
    else:
        _common_checks("warmup_pkg", wp, reasons, "pkg")
        _warmup_checks("warmup_pkg", wp, reasons)
    rp = recs["router"]["pkg"]
    _pkg_receipt_checks(rp, reasons)
    copy_bytes = ((rp.get("enable") or {}).get("copy_bytes") if _ok(rp) else None)
    for t in tags():
        prob = _arm_problem(t, arms.get(t))
        if prob:
            reasons.append(prob)
            continue
        if _ok(wp):
            _common_checks(t, arms[t], reasons, "pkg")
            _arm_checks(t, arms[t], wp, reasons, copy_bytes)
    if not reasons:
        recs_pkg = [wp] + [arms[t] for t in tags()]
        for key in ("plan_sha256", "held_sha256"):
            vals = {r.get(key) for r in recs_pkg}
            if len(vals) != 1 or None in vals:
                reasons.append(f"{key} is missing or differs across the records")
        stacks = {"warmup_pkg": _stack(wp)}
        stacks.update({t: _stack(arms[t]) for t in tags()})
        if len({json.dumps(st, sort_keys=True) for st in stacks.values()}) != 1:
            reasons.append("mixed stacks across the records")
        s0 = stacks["warmup_pkg"]
        for k, want in PINS.items():
            if s0.get(k) != want:
                reasons.append(f"off-pin: {k} is {s0.get(k)!r}, registered {want!r}")
        if s0.get("cc") != [12, 0]:
            reasons.append(f"compute capability {s0.get('cc')!r}, registered [12, 0]")
        same = [r for r in range(1, K + 1) if arms[f"B1-{r:02d}"].get("step0_hex") == arms[f"P1-{r:02d}"].get("step0_hex")]
        if same:                            # Amendment 1, A1.6: the option was not switched for one of the two
            reasons.append(f"rounds {same[:5]}: B1's step-0 losses equal P1's (the option off is the option on)")
    if reasons:
        return {"verdict": "VOID", "reasons": reasons, "q1": {"answer": "UNTESTED"}, "q2": None, "q3": None,
                "reporting": {}}
    h = {kind: [arms[f"{kind}-{r:02d}"]["heldout"] for r in range(1, K + 1)] for kind in KINDS}
    mean = {kind: statistics.fmean(v) for kind, v in h.items()}
    sd = {kind: statistics.stdev(v) for kind, v in h.items()}
    guards = {c.get("moe_group"): c.get("guard") for c in wp.get("calls", [])}
    g1 = guards[4]["max_rel_diff"]
    cos4 = min(arms[f"P4-{r:02d}"]["steps"][0]["grads_vs_ref"]["cosine"] for r in range(1, K + 1))
    cos1 = min(arms[f"P1-{r:02d}"]["steps"][0]["grads_vs_ref"]["cosine"] for r in range(1, K + 1))
    gross = {"G1": {"max_rel_diff": g1, "held": g1 <= G1_BAR},
             "G2": {"min_cosine": cos4, "ref_min_cosine": cos1, "held": None if cos1 < G2_BAR else cos4 >= G2_BAR}}
    c = contrast(mean["P1"], sd["P1"], mean["P4"], sd["P4"], k=K, bar=BAR)
    if gross["G2"]["held"] is None:
        answer = "UNTESTED"
    elif not gross["G1"]["held"] or not gross["G2"]["held"]:
        answer = "GROSS_FAIL"
    else:
        answer = ANSWER[c["reading"]]
    q1 = {"answer": answer, "contrast": c, "gross": gross, "means": mean, "sds": sd}
    router_cost = contrast(mean["B1"], sd["B1"], mean["P1"], sd["P1"], k=K, bar=BAR)
    repeats = {kind: len({json.dumps(arms[f"{kind}-{r:02d}"]["step0_hex"]) for r in range(1, K + 1)}) == 1
               for kind in KINDS}
    pooled = sum(v * v for v in sd.values()) / len(sd)
    reporting = {"router_cost_heldout": router_cost, "step0_bytes_repeat": repeats,
                 "sd_pooled": {"value": math.sqrt(pooled), "interval95": sd_interval(pooled, len(sd) * (K - 1))},
                 "peak_alloc_max": {kind: max(max(s["peak_alloc"] for s in arms[f"{kind}-{r:02d}"]["steps"])
                                              for r in range(1, K + 1)) for kind in KINDS},
                 "arm_walls": {t: arm_wall(arms[t]) for t in tags()}}
    frl_reasons = _frl_checks(recs, wp)
    if not frl_reasons:
        reporting["arm_walls"].update({t: arm_wall(arms[t]) for t in F_TAGS})
    reporting["xof_step0"] = {"B1-01_is_xof_B1": arms["B1-01"].get("step0_hex") == XOF_STEP0["B1"],
                              "P1-01_is_xof_F1": arms["P1-01"].get("step0_hex") == XOF_STEP0["F1"],
                              "P4-01_equals_P1-01": arms["P4-01"].get("step0_hex") == arms["P1-01"].get("step0_hex"),
                              "xof": XOF_STEP0}
    if not frl_reasons:
        reporting["xof_step0"]["F1-01_is_xof_F1"] = arms["F1-01"].get("step0_hex") == XOF_STEP0["F1"]
    reporting["frl_process"] = {"ok": not frl_reasons, "reasons": frl_reasons}
    return {"verdict": "READ", "reasons": [], "q1": q1, "q2": _identity(arms, frl_reasons), "q3": _speed(arms),
            "reporting": reporting}


def reduce(recs):
    """The rule, failing closed: any exception while reading the records reads VOID with its reason."""
    try:
        return _reduce(recs)
    except Exception as e:                  # noqa: BLE001 -- fail closed
        return {"verdict": "VOID", "reasons": [f"the reducer could not read the records: {type(e).__name__}: "
                                               f"{str(e)[:300]}"],
                "q1": {"answer": "UNTESTED"}, "q2": None, "q3": None, "reporting": {}}


# ---------------------------------------------------------------------------------------------------------- self-test --

COPY_BYTES = N_LAYERS * 64 * 2048 * 4      # the fakes' fp32 copies: OLMoE's 16 x 64 experts x 2048 hidden, fp32


def _fake(heldout=None, wall=None, hexes=None, guard4=0.0, cos=0.9999, ref_cos=0.99999):
    """A complete fake record set that reads READ; the arguments perturb it."""
    import copy
    stack = {"torch": PINS["torch"], "transformers": PINS["transformers"], "bitsandbytes": PINS["bitsandbytes"],
             "gnf4": "0.51.0", "gnf4_commit": PINS["gnf4_commit"], "e4b": "0.59.0", "e4b_commit": "a" * 40,
             "model_revision": PINS["model_revision"], "gpu": "NVIDIA GeForce RTX 5090", "cc": [12, 0]}

    def base(proc):
        return {"recipe": json.loads(json.dumps(RECIPE)), "process": proc, "model_class": CLS, "n_fast": N_LAYERS,
                "n_offloaded": N_LAYERS, "ckpt": {"layers": N_LAYERS, "mode": "reentrant"}, "versions": dict(stack),
                "plan_sha256": "p" * 64, "held_sha256": "h" * 64}
    warm = {**base("pkg"), "error": None, "calls": [{"moe_group": 1, "guard": None},
                                                    {"moe_group": 2, "guard": {"max_rel_diff": 0.0}},
                                                    {"moe_group": 4, "guard": {"max_rel_diff": guard4}}],
            "mem_baseline": 1000, "adapter_sha_snapshot": "s" * 64}
    wf = {**copy.deepcopy(warm), "process": "frl"}
    heldout = heldout or {}
    wall = wall or {}
    hexes = hexes or {}
    arms = {}
    for t in tags() + F_TAGS:
        g, kind = group_of(t), kind_of(t)
        w = wall.get(kind, {1: 1.0, 4: 0.76}[g])
        steps = [{"step": i, "wall_s": w, "stagings": STAGE0 if i == 0 else STEADY, "xmb": expected_xmb(g),
                  "kernel": {"FAST_TRAIN_STATS": {"det_gather": 0}}, "peak_alloc": 5_000_000_000,
                  "grads_vs_ref": {"cosine": (ref_cos if kind == "P1" else cos)} if i == 0 else None}
                 for i in range(WARM + TIMED)]
        r = round_of(t)
        ho = heldout.get(kind, 1.02) + 0.004 * math.sin(r * (1 + KINDS.index(kind) if kind in KINDS else 1))
        arms[t] = {**base("pkg" if t[0] in "PB" else "frl"), "tag": t, "moe_group": g, "option": option_on(t),
                   "adapter_sha_at_start": "s" * 64, "adapter_sha_snapshot": "s" * 64,
                   "mem_at_start": 1000 if option_on(t) else 1000 - COPY_BYTES,
                   "mem_baseline": 1000, "router_calls": ([expected_router_calls(g)] * N_LAYERS if option_on(t)
                                                          else [None] * N_LAYERS),
                   "steps": steps, "heldout": ho,
                   "step0_hex": hexes.get(t, [f"0x1.{g}{'0' if option_on(t) else 'b'}p+0"] * ACCUM),
                   "step0_losses": [1.0 + 0.1 * g] * ACCUM}
    ev = [{"layer": i, "rebound": True, "logits_dtypes": ["torch.float32"], "weights_dtypes": ["torch.bfloat16"],
           "weight_bits_equal": True} for i in range(N_LAYERS)]
    return {"warmup": {"pkg": warm, "frl": wf},
            "router": {"pkg": {"tf32_at_start": TF32_OFF, "tf32_at_receipt": TF32_OFF, "rounds_run": K,
                               "enable": {"layers": N_LAYERS, "weights_dtype": "torch.bfloat16",
                                          "copy_bytes": COPY_BYTES},
                               "copies": {n: "c" * 64 for n in COPIES + ("p140_box.py",)}},
                       "frl": {"receipt": {"tf32_at_start": TF32_OFF, "tf32_at_receipt": TF32_OFF, "router": "fp32",
                                           "probe_dtype": "torch.bfloat16", "evidence": ev}}},
            "arms": arms}


def self_test():
    n = 0
    assert expected_router_calls(1) == 280 and expected_router_calls(4) == 76
    assert expected_xmb(4) == {"dispatches": 32, "micro_batches": 128} and expected_xmb(1)["dispatches"] == 0
    assert len(tags()) == 60 and tags()[:3] == ("P1-01", "P4-01", "B1-01") and tags()[3:6] == ("B1-02", "P4-02", "P1-02")
    n += 1
    v = reduce(_fake())
    assert v["verdict"] == "READ", v["reasons"]
    assert v["q1"]["answer"] == "PASSES" and v["q2"]["reading"] == "BYTE_EQUAL"
    assert v["q3"]["cost"]["reading"] == "NO_COST" and v["q3"]["g4"]["reading"] == "FASTER"
    assert abs(v["q3"]["g4"]["halves"]["a"] - 1.0 / 0.76) < 1e-12
    n += 1
    assert reduce(_fake(heldout={"P4": 1.06}))["q1"]["answer"] == "BEYOND_BAR"
    assert reduce(_fake(heldout={"P4": 1.04}))["q1"]["answer"] == "NOT_PLACED"
    assert reduce(_fake(guard4=0.011))["q1"]["answer"] == "GROSS_FAIL"
    assert reduce(_fake(cos=0.5))["q1"]["answer"] == "GROSS_FAIL"
    assert reduce(_fake(cos=0.9))["q1"]["answer"] == "PASSES"                      # 0.9 holds
    assert reduce(_fake(ref_cos=0.5))["q1"]["answer"] == "UNTESTED"                 # the reference does not repeat
    n += 1
    v = reduce(_fake(hexes={"F4-01": ["0x1.5p+0"] * ACCUM}))
    assert v["q2"]["reading"] == "DIFFERS" and v["q2"]["pairs"]["P4-01~F4-01"]["equal"] is False
    n += 1
    assert reduce(_fake(wall={"P1": 1.05, "B1": 1.0}))["q3"]["cost"]["reading"] == "COST"
    assert reduce(_fake(wall={"P1": 1.03, "B1": 1.0}))["q3"]["cost"]["reading"] == "NO_COST"   # the bar holds
    assert reduce(_fake(wall={"P4": 0.9}))["q3"]["g4"]["reading"] == "SHORT"
    r = _fake()
    for i in range(1, 21):                   # s_a 1.205, s_b 1.190; P4's own halves 0.988 apart: SPLIT
        for st in r["arms"][f"P4-{i:02d}"]["steps"]:
            st["wall_s"] = 0.83 if i <= 10 else 0.84
    v = reduce(r)
    assert v["q3"]["g4"]["reading"] == "SPLIT" and not v["q3"]["self_pairs"]["drifting"]
    n += 1
    r = _fake()                              # Amendment 1, A1.5: P4's half b 25% slower than its half a
    for i in range(11, 21):
        for st in r["arms"][f"P4-{i:02d}"]["steps"]:
            st["wall_s"] = 0.95
    v = reduce(r)
    assert v["q3"]["g4"]["reading"] == v["q3"]["cost"]["reading"] == "UNTESTED" and v["q3"]["g4"]["computed"] == "SPLIT"
    assert list(v["q3"]["self_pairs"]["drifting"]) == ["P4"] and v["q1"]["answer"] == "PASSES"
    r = _fake()                              # B1's halves 1.02 apart: inside, inclusive
    for i in range(11, 21):
        for st in r["arms"][f"B1-{i:02d}"]["steps"]:
            st["wall_s"] = 1.0 / 1.02
    assert not reduce(r)["q3"]["self_pairs"]["drifting"]
    n += 1
    v = reduce(_fake(hexes={"P1-05": ["0x1.3p+0"] * ACCUM}))   # A1.3: a P1 draw that does not repeat P1-01
    assert v["verdict"] == "READ" and v["q2"]["reading"] == "UNTESTED" and v["q2"]["unrepeated"] == ["P1-05"]
    assert v["q2"]["computed"] == "BYTE_EQUAL" and v["q1"]["answer"] == "PASSES"
    assert reduce(_fake(hexes={"P4-20": ["0x1.3p+0"] * ACCUM}))["q2"]["unrepeated"] == ["P4-20"]
    v = reduce(_fake(hexes={"B1-07": ["0x1.3p+0"] * ACCUM}))   # B1 need not repeat itself for Q2: REPORTING only
    assert v["q2"]["reading"] == "BYTE_EQUAL" and v["reporting"]["step0_bytes_repeat"]["B1"] is False
    n += 1
    import copy
    frl_cases = []                           # A1.4: the bench-switch process fails, Q2 alone is UNTESTED
    r = _fake()
    del r["arms"]["F4-01"]
    frl_cases.append((r, "arm F4-01 is missing"))
    r = _fake()
    r["warmup"]["frl"] = None
    for t in F_TAGS:
        del r["arms"][t]
    r["router"]["frl"] = None
    frl_cases.append((r, "warmup_frl.json is missing"))
    r = _fake()
    r["arms"]["F4-01"]["steps"][3]["stagings"] = 30
    frl_cases.append((r, "F4-01: stagings"))
    r = _fake()
    r["warmup"]["frl"]["adapter_sha_snapshot"] = "t" * 64
    for t in F_TAGS:
        r["arms"][t]["adapter_sha_snapshot"] = r["arms"][t]["adapter_sha_at_start"] = "t" * 64
    frl_cases.append((r, "adapter snapshots differ"))
    r = _fake()
    r["router"]["frl"]["receipt"]["evidence"][4]["weight_bits_equal"] = False
    frl_cases.append((r, "router_frl: the switch's evidence fails at layers [4]"))
    r = _fake()
    for x in [r["warmup"]["frl"]] + [r["arms"][t] for t in F_TAGS]:
        x["versions"]["torch"] = "2.9.0"
    frl_cases.append((r, "stack differs"))
    r = _fake()
    for x in [r["warmup"]["frl"]] + [r["arms"][t] for t in F_TAGS]:
        x["plan_sha256"] = "q" * 64
    frl_cases.append((r, "plan_sha256: the bench-switch"))
    for r, want in frl_cases:
        v = reduce(copy.deepcopy(r))
        assert v["verdict"] == "READ" and v["q2"]["reading"] == "UNTESTED", (want, v["reasons"][:3])
        assert any(want in x for x in v["q2"]["reasons"]), (want, v["q2"]["reasons"])
        assert v["q1"]["answer"] == "PASSES" and v["q3"]["cost"]["reading"] == "NO_COST"
        n += 1
    v = reduce(_fake())
    assert v["reporting"]["xof_step0"]["P4-01_equals_P1-01"] is False and v["reporting"]["frl_process"]["ok"]
    v = reduce(_fake(hexes={**{f"B1-{r:02d}": XOF_STEP0["B1"] for r in range(1, K + 1)},
                            **{f"{k}-{r:02d}": XOF_STEP0["F1"] for k in ("P1", "P4") for r in range(1, K + 1)},
                            **{t: XOF_STEP0["F1"] for t in F_TAGS}}))
    assert v["verdict"] == "READ" and all(v["reporting"]["xof_step0"][k] for k in (
        "B1-01_is_xof_B1", "P1-01_is_xof_F1", "P4-01_equals_P1-01", "F1-01_is_xof_F1"))
    n += 1
    cases = []
    r = _fake()
    del r["arms"]["P4-07"]
    cases.append((r, "arm P4-07 is missing"))
    r = _fake()
    r["arms"]["B1-03"]["router_calls"] = [76] * N_LAYERS
    cases.append((r, "B1-03: the routers' calls"))
    r = _fake()
    r["arms"]["P1-05"]["router_calls"] = [None] * N_LAYERS
    cases.append((r, "P1-05: the routers' calls"))
    r = _fake()
    r["arms"]["P4-02"]["steps"][3]["stagings"] = 30
    cases.append((r, "P4-02: stagings"))
    r = _fake()
    r["arms"]["P4-02"]["moe_group"] = 1
    cases.append((r, "P4-02: moe_group 1"))
    r = _fake()
    r["arms"]["P1-09"]["error"] = {"type": "RuntimeError"}
    cases.append((r, "arm P1-09 raised"))
    r = _fake()
    r["arms"]["B1-11"]["plan_sha256"] = "q" * 64
    cases.append((r, "plan_sha256"))
    r = _fake()
    r["router"]["pkg"]["tf32_at_receipt"] = {"allow_tf32": True, "float32_matmul_precision": "high"}
    cases.append((r, "router_pkg: tf32_at_receipt"))
    r = _fake()
    r["arms"]["P4-10"]["versions"]["torch"] = "2.9.0"
    cases.append((r, "mixed stacks"))
    r = _fake()
    r["warmup"]["pkg"]["calls"][2]["guard"] = None
    cases.append((r, "g=4 guard reading is missing"))
    r = _fake()
    r["router"]["pkg"]["enable"]["weights_dtype"] = "torch.float32"
    cases.append((r, "router_pkg: the option enabled"))
    r = _fake()                              # A1.6: the option off is the option on in round 6
    r["arms"]["B1-06"]["step0_hex"] = list(r["arms"]["P1-06"]["step0_hex"])
    cases.append((r, "rounds [6]: B1's step-0 losses equal P1's"))
    r = _fake()                              # A1.7: B1 is checked against the baseline less copy_bytes ...
    r["router"]["pkg"]["enable"]["copy_bytes"] = COPY_BYTES + 17 * 2 ** 20
    cases.append((r, "B1-01: arm-start memory"))
    r = _fake()                              # ... and an option-on arm 8 MiB under it is off by the copies
    r["arms"]["P4-03"]["mem_at_start"] = 1000 - 17 * 2 ** 20
    cases.append((r, "P4-03: arm-start memory"))
    r = _fake()                              # A1.8: the package process names what it ran
    del r["router"]["pkg"]["copies"]["fp32_router.py"]
    cases.append((r, "copies has no sha256 for ['fp32_router.py']"))
    r = _fake()
    del r["router"]["pkg"]["enable"]["copy_bytes"]
    cases.append((r, "copy_bytes"))
    for r, want in cases:
        v = reduce(copy.deepcopy(r))
        assert v["verdict"] == "VOID" and any(want in x for x in v["reasons"]), (want, v["reasons"][:3])
        n += 1
    v = reduce({"warmup": None})
    assert v["verdict"] == "VOID" and "could not read" in v["reasons"][0]   # fails closed
    n += 1
    print(f"frp_reduce self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dir")
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if not (a.dir and a.out):
        p.error("--dir and --out are required")
    v = reduce(_load(a.dir))
    with open(a.out, "w") as f:
        json.dump(v, f, indent=1, sort_keys=True)
    print("FRP_VERDICT " + json.dumps({"verdict": v["verdict"], "q1": (v.get("q1") or {}).get("answer"),
                                       "q2": (v.get("q2") or {}).get("reading"),
                                       "q3_cost": ((v.get("q3") or {}).get("cost") or {}).get("reading"),
                                       "q3_g4": ((v.get("q3") or {}).get("g4") or {}).get("reading"),
                                       "reasons": v["reasons"][:5]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
