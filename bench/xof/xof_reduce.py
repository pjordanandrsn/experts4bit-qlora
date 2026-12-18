#!/usr/bin/env python3
"""xof_reduce.py -- lane XOF's reducer (bench/xof/XOF-PREREG.md, "The rule"; #2292). Reads what ``xof_box.py`` wrote in
``--dir``: the fp32-router process's ``warmup_fp32.json``, ``arm_F<g>-<round>.json`` and ``router_fp32.json``, and the bf16
process's ``warmup_bf16.json``, ``arm_B1-<round>.json`` and ``router_bf16.json``. Writes ``verdict.json``: VOID, or READ with
XMF's held-out check of ``moe_group`` 4 and 2 against 1 under the fp32 router (questions 1 and 2), the fp32 router's
held-out cost at ``g = 1`` against the bf16 router (question 3), and the REPORTING readings. No speed term decides anything.

    python xof_reduce.py --dir DIR --out verdict.json
    python xof_reduce.py --self-test

Lane XNF's statistics are imported from ``bench/xnf/xnf_reduce.py`` unchanged: ``contrast`` (XN3's, which XMF's held-out
rule also uses), ``sd_interval``, ``welch``, ``t_ppf`` and ``_spearman``. The record checks are XNF's, re-typed for OLMoE's
counts (16 layers, 32 then 31 stagings, 64 and 32 dispatches carrying 128 micro-batches at ``g`` = 2 and 4), the 20-round
arm lists and the loaded class, as XOF-PREREG.md says. Amendment 1 (XOF-PREREG-AMENDMENT-1.md): question 3's conditions
(the same snapshot, plan and held-out rows in both processes; each process's step-0 bytes repeat across its draws), G2's
reference (an F1 draw under 0.9 makes G2, and questions 1 and 2, UNTESTED), and a reducer that fails closed (any exception
reads VOID with its reason).

XMF is not on ``main``: its held-out rule, its OLMoE counts and its G1-01 step-0 bytes are constants here, read from
``registration/xmf`` at ``d90d4abc`` and asserted by ``tests/test_xof_kit.py``; nothing of XMF's is imported.
"""
import argparse
import copy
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

contrast, sd_interval, welch, t_ppf, _spearman = XR.contrast, XR.sd_interval, XR.welch, XR.t_ppf, XR._spearman

K = 20                                      # draws per arm in each process (XMF's K on OLMoE)
GROUPS = (1, 2, 4)                          # the fp32 process
B_GROUPS = (1,)                             # the bf16 process
ROUND_S_B = 60                              # the bf16 process starts an arm only with this long left before its deadline
DEADLINE_MARGIN_S = 900                     # the bf16 process's deadline: the launcher's deadline less this
N_LAYERS = 16                               # OLMoE-1B-7B: patched modules, offload handles, reentrant-checkpoint layers
CLS = "OlmoeForCausalLM"
ACCUM, MB_ROWS, HELD_ROWS = 4, 2, 16
STAGE0, STEADY = 32, 31                     # stagings: step 0 cold, every later step (2n then 2n - 1; XMF's records)
WARM, TIMED = 2, 32
MEM_START_TOL = 16 * 2 ** 20
BAR = 0.02                                  # XMB's N3 bar, borrowed through XN3 and XMF: the number and its units
G1_BAR = 1e-2                               # XMB's gross checks, borrowed unchanged
G2_BAR = 0.9
BF16_EXACT_MAX = 0.01                       # FRL's bar: under fp32, under 1 % of a layer's logits exactly bf16 values
TF32_OFF = {"allow_tf32": False, "float32_matmul_precision": "highest"}
PINS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2",
        "gnf4_commit": "30adb1bfa76f95f9ce4a4c29734b8f36de907eca", "model_revision": "7f1c97f440f06ce36705e4f2b843edb5925f4498"}
#: REPORTING only: XMF's G1-01 step-0 losses on this model and fixture under the bf16 router (xmf-olmoe-5090-1).
XMF_BF16_STEP0_HEX = ["0x1.3b417c0000000p+0", "0x1.c028ae0000000p+0", "0x1.689e760000000p+0", "0x1.a7ec8e0000000p+0"]


def round_order(r, groups=GROUPS):
    """The arms of round ``r`` (1-based): odd rounds in ``groups``' order, even rounds reversed."""
    return tuple(groups) if r % 2 else tuple(reversed(groups))


def tags(k=K):
    """The fp32 process's arms in run order: ``F<g>-<round>``, rounds 01 to ``k``, g = 1, 2, 4 (even rounds 4, 2, 1)."""
    return tuple(f"F{g}-{r:02d}" for r in range(1, k + 1) for g in round_order(r))


def b_tags(k=K):
    """The bf16 process's arms in run order: ``B1-01`` to ``B1-<k>``."""
    return tuple(f"B{g}-{r:02d}" for r in range(1, k + 1) for g in round_order(r, B_GROUPS))


def group_of(tag):
    return int(tag[1])


def round_of(tag):
    return int(tag[3:])


RECIPE = {"seq": 2048, "mb_rows": 2, "accum": 4, "warm": 2, "timed": 32, "seed": 3407, "lr": 2e-4, "r": 16, "alpha": 16,
          "held_rows": 16, "k": K, "tags": list(tags()), "b_tags": list(b_tags())}


def expected_xmb(g):
    """Per step: the forward and the reentrant checkpoint's one recompute, every layer, ceil(ACCUM / g) groups each."""
    if g == 1:
        return {"dispatches": 0, "micro_batches": 0}
    return {"dispatches": 2 * N_LAYERS * -(-ACCUM // g), "micro_batches": 2 * N_LAYERS * ACCUM}


def expected_router_calls(g):
    """Per layer and arm under the fp32 router: every step's ceil(ACCUM / g) dispatches, once in the forward and once in the
    checkpoint's recompute, then the held-out loss's HELD_ROWS / MB_ROWS forwards (280, 144, 76 at g = 1, 2, 4)."""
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
    return {"warmup": {v: read(f"warmup_{v}.json") for v in ("fp32", "bf16")},
            "router": {v: read(f"router_{v}.json") for v in ("fp32", "bf16")},
            "arms": {t: read(f"arm_{t}.json") for t in tags() + b_tags()}}


def _stack(rec):
    v = rec.get("versions") or {}
    return {k: v.get(k) for k in ("torch", "transformers", "bitsandbytes", "gnf4", "gnf4_commit", "e4b", "e4b_commit",
                                  "model_revision", "gpu", "cc")}


def _ok(r):
    return isinstance(r, dict) and "_unreadable" not in r


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _common_checks(name, r, reasons, variant):
    if r.get("recipe") != RECIPE:
        reasons.append(f"{name}: recipe is not the registered one")
    if r.get("router") != variant:
        reasons.append(f"{name}: router {r.get('router')!r}, not {variant!r}")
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


def _stack_checks(stacks, reasons, what):
    if len({json.dumps(s, sort_keys=True) for s in stacks.values()}) != 1:
        reasons.append(f"mixed stacks across the {what} records")
    s0 = next(iter(stacks.values()))
    for k, want in PINS.items():
        if s0.get(k) != want:
            reasons.append(f"off-pin: {k} is {s0.get(k)!r}, registered {want!r}")
    if s0.get("cc") != [12, 0]:
        reasons.append(f"compute capability {s0.get('cc')!r}, registered [12, 0]")


def _warmup_checks(name, warm, reasons):
    err = warm.get("error")
    if err is not None:
        reasons.append(f"{name}: the warm-up raised {str(err)[:200]}")
        return
    calls = [c.get("moe_group") for c in warm.get("calls", [])]
    if calls != [1, 2, 4]:
        reasons.append(f"{name}: the warm-up's calls are {calls}, not [1, 2, 4]")
    guards = {c.get("moe_group"): c.get("guard") for c in warm.get("calls", [])}
    for g in (2, 4):
        if not isinstance(guards.get(g), dict) or not _finite(guards[g].get("max_rel_diff")):
            reasons.append(f"{name}: the warm-up's g={g} guard reading is missing")


def _router_checks(variant, rr, reasons):
    """The switch took (fp32) or did not (bf16): FRL's evidence, at the end of the process."""
    if not _ok(rr):
        reasons.append(f"router_{variant}.json is missing or unreadable")
        return
    rc = rr.get("receipt") or {}
    for when in ("tf32_at_start", "tf32_at_receipt"):
        if rc.get(when) != TF32_OFF:
            reasons.append(f"router_{variant}: {when} is {rc.get(when)!r}, not TF32 off at precision 'highest'")
    if rc.get("router") != variant or rc.get("probe_dtype") != "torch.bfloat16":
        reasons.append(f"router_{variant}: the switch recorded router {rc.get('router')!r}, probe dtype "
                       f"{rc.get('probe_dtype')!r}")
    ev = rc.get("evidence") or []
    if [e.get("layer") for e in ev] != list(range(N_LAYERS)):
        reasons.append(f"router_{variant}: evidence for {len(ev)} layer(s), not {N_LAYERS}")
        return
    if variant == "bf16":
        bad = [e["layer"] for e in ev if e.get("rebound") is not False]
        if bad:
            reasons.append(f"router_bf16: layers {bad[:5]} rebound")
        return
    bad = [e["layer"] for e in ev if not (
        e.get("rebound") is True and isinstance(e.get("calls"), int) and e["calls"] > 0
        and e.get("logits_dtypes") == ["torch.float32"] and e.get("weights_dtypes") == ["torch.bfloat16"]
        and e.get("copy_weight_dtype") == "torch.float32" and e.get("copy_weight_requires_grad") is False
        and e.get("weight_bits_equal") is True and e.get("copy_class") == e.get("router_class")
        and isinstance(e.get("logits"), int) and e["logits"] > 0 and isinstance(e.get("bf16_exact"), int)
        and e["bf16_exact"] < BF16_EXACT_MAX * e["logits"])]
    if bad:
        reasons.append(f"router_fp32: the switch's evidence fails at layers {bad[:5]}")


def _arm_checks(t, a, warm, reasons, variant):
    g = group_of(t)
    if a.get("adapter_sha_at_start") != a.get("adapter_sha_snapshot") or a.get("adapter_sha_snapshot") != warm.get(
            "adapter_sha_snapshot"):
        reasons.append(f"{t} did not start from the snapshot")
    mb, ms = warm.get("mem_baseline"), a.get("mem_at_start")
    if not _finite(mb) or not _finite(ms) or abs(ms - mb) > MEM_START_TOL:
        reasons.append(f"{t}: arm-start memory {ms} is more than 16 MiB off the baseline {mb}")
    if a.get("moe_group") != g:
        reasons.append(f"{t}: moe_group {a.get('moe_group')}, not {g}")
    calls = a.get("router_calls")
    want = [expected_router_calls(g)] * N_LAYERS if variant == "fp32" else [None] * N_LAYERS
    if calls != want:
        reasons.append(f"{t}: the routers' calls this arm {sorted({str(c) for c in calls or []})}, not "
                       f"{want[0]} at each of {N_LAYERS} layers")
    steps = a.get("steps") or []
    if len(steps) != WARM + TIMED:
        reasons.append(f"{t}: {len(steps)} steps, not {WARM + TIMED}")
        return
    if steps[0].get("stagings") != STAGE0 or any(s.get("stagings") != STEADY for s in steps[1:]):
        reasons.append(f"{t}: stagings {steps[0].get('stagings')} then {sorted({str(s.get('stagings')) for s in steps[1:]})}"
                       f", not {STAGE0} then {STEADY}")
    want_x = expected_xmb(g)
    bad = [s.get("step") for s in steps if (s.get("xmb") or {}) != want_x]
    if bad:
        reasons.append(f"{t}: steps {bad[:5]} counted {steps[0].get('xmb') if bad[0] == 0 else 'other'}, not {want_x}")
    dg = [((s.get("kernel") or {}).get("FAST_TRAIN_STATS") or {}).get("det_gather") for s in steps]
    if any(not isinstance(x, int) or isinstance(x, bool) or x != 0 for x in dg):
        reasons.append(f"{t}: deterministic-gather forwards {sorted({str(x) for x in dg})} a step, not 0")
    if not _finite((steps[0].get("grads_vs_ref") or {}).get("cosine")):
        reasons.append(f"{t}: no step-0 gradient comparison")
    if not _finite(a.get("heldout")):
        reasons.append(f"{t}: no finite held-out loss")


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


def _gross(warm, arms, tg, g):
    """XMB's G1 and G2, borrowed: the warm-up guard's grouped losses within 1e-2 of the stock forward's, and every draw's
    step-0 gradient cosine against the process's first g = 1 draw at least 0.9. Amendment 1 (A1.3): G2's reference is
    F1-01, so if any g = 1 draw's own cosine against it is under 0.9 the reference did not repeat and G2 reads UNTESTED
    (``held`` None)."""
    guards = {c.get("moe_group"): c.get("guard") for c in warm.get("calls", [])}
    g1 = guards[g]["max_rel_diff"]
    cos = [arms[t]["steps"][0]["grads_vs_ref"]["cosine"] for t in tg if group_of(t) == g]
    ref = [arms[t]["steps"][0]["grads_vs_ref"]["cosine"] for t in tg if group_of(t) == 1]
    g2 = {"min_cosine": min(cos), "ref_min_cosine": min(ref)}
    g2["held"] = None if min(ref) < G2_BAR else min(cos) >= G2_BAR
    return {"G1": {"max_rel_diff": g1, "held": g1 <= G1_BAR}, "G2": g2}


def _per_g(arms, tg, groups):
    h = {g: [arms[t]["heldout"] for t in tg if group_of(t) == g] for g in groups}
    return h, {g: statistics.fmean(h[g]) for g in groups}, {g: statistics.stdev(h[g]) for g in groups}


#: XMF's held-out check (its family verdict's LICENSED row): NOISE and WITHIN_BAR_SHIFT pass.
ANSWER = {"NOISE": "PASSES", "WITHIN_BAR_SHIFT": "PASSES", "BEYOND_BAR": "BEYOND_BAR", "SHIFT_UNSIZED": "NOT_PLACED",
          "UNRESOLVED": "NOT_PLACED", "GROSS_FAIL": "GROSS_FAIL", "UNTESTED": "UNTESTED"}


def _bf16_process(recs, main_stack):
    """The bf16 process: READ only with all K draws of B1, every record and arm check passing, on the fp32 process's stack."""
    warm, rr, arms = recs["warmup"].get("bf16"), recs["router"].get("bf16"), recs["arms"]
    out = {"status": "UNTESTED", "reasons": [], "draws": 0}
    if not _ok(warm):
        out["reasons"].append("warmup_bf16.json is missing or unreadable")
        return out
    rs = []
    _common_checks("warmup_bf16", warm, rs, "bf16")
    _warmup_checks("warmup_bf16", warm, rs)
    _router_checks("bf16", rr, rs)
    for t in b_tags():
        p = _arm_problem(t, arms.get(t))
        if p:
            rs.append(p)
            continue
        out["draws"] += 1
        _common_checks(t, arms[t], rs, "bf16")
        _arm_checks(t, arms[t], warm, rs, "bf16")
    stacks = {"fp32": main_stack, "warmup_bf16": _stack(warm)}
    stacks.update({t: _stack(arms[t]) for t in b_tags() if _ok(arms.get(t))})
    if len({json.dumps(s, sort_keys=True) for s in stacks.values()}) != 1:
        rs.append("the bf16 process's stack differs from the fp32 process's")
    out["stopped_by_deadline"] = rr.get("stopped_by_deadline") if _ok(rr) else None
    if rs:
        out["reasons"] = rs
        return out
    out["status"] = "READ"
    return out


def reduce(recs):
    """The rule, failing closed: any exception while reading the records reads VOID with its reason (Amendment 1)."""
    try:
        return _reduce(recs)
    except Exception as e:                  # noqa: BLE001 -- fail closed
        return {"verdict": "VOID", "reasons": [f"the reducer could not read the records: {type(e).__name__}: {str(e)[:300]}"],
                "per_g": {}, "answer": None, "g2_vs_g4": None, "q3": {"reading": "UNTESTED"},
                "bf16": {"status": "UNTESTED", "reasons": ["the run is VOID"], "draws": 0}, "reporting": {}}


def _q3_conditions(recs, arms, main, bt):
    """Amendment 1, A1.1 and A1.2: question 3 is read only when both processes started from the same snapshot, trained on
    the same plan and scored the same held-out rows, and each process's step-0 losses repeat byte for byte across its own
    g = 1 draws. Returns the reasons it is not (empty when it is)."""
    rs = []
    wf, wb = recs["warmup"]["fp32"], recs["warmup"]["bf16"]
    if wf.get("adapter_sha_snapshot") != wb.get("adapter_sha_snapshot"):
        rs.append("the two processes' adapter snapshots differ")
    recs_all = [wf, wb] + [arms[t] for t in main + bt]
    for key in ("plan_sha256", "held_sha256"):
        vals = {r.get(key) for r in recs_all}
        if len(vals) != 1 or None in vals:
            rs.append(f"{key} is missing or differs across the two processes' records")
    for name, tg in (("B1", bt), ("F1", [t for t in main if group_of(t) == 1])):
        if len({json.dumps(arms[t].get("step0_hex")) for t in tg}) != 1:
            rs.append(f"{name}'s step-0 losses are not byte-equal across its draws")
    return rs


def _reduce(recs):
    base = {"per_g": {}, "answer": None, "g2_vs_g4": None, "q3": {"reading": "UNTESTED"},
            "bf16": {"status": "UNTESTED", "reasons": ["the fp32 process is VOID"], "draws": 0}, "reporting": {}}
    warm, arms = recs["warmup"].get("fp32"), recs["arms"]
    if not _ok(warm):
        return {"verdict": "VOID", "reasons": ["the fp32 warm-up record is missing or unreadable"], **base}
    reasons = []
    main = tags()
    for t in main:
        p = _arm_problem(t, arms.get(t))
        if p:
            reasons.append(p)
    recs_main = [("warmup_fp32", warm)] + [(t, arms[t]) for t in main if _ok(arms.get(t))]
    stacks = {name: _stack(r) for name, r in recs_main}
    _stack_checks(stacks, reasons, "fp32")
    for name, r in recs_main:
        _common_checks(name, r, reasons, "fp32")
    _warmup_checks("warmup_fp32", warm, reasons)
    _router_checks("fp32", recs["router"].get("fp32"), reasons)
    for t in main:
        if not _arm_problem(t, arms.get(t)):
            _arm_checks(t, arms[t], warm, reasons, "fp32")
    base["reporting"]["guards_fp32"] = {str(c.get("moe_group")): c.get("guard") for c in warm.get("calls", [])}
    base["reporting"]["heldout_untrained_fp32"] = warm.get("heldout_untrained")
    if reasons:
        return {"verdict": "VOID", "reasons": reasons, **base}

    # ---- questions 1 and 2: XMF's held-out check of g = 4 and g = 2 against g = 1, under the fp32 router
    h, mean, sd = _per_g(arms, main, GROUPS)
    base["heldout_fp32"] = {str(g): {"draws": h[g], "mean": mean[g], "sd": sd[g]} for g in GROUPS}
    base["sigma_fp32"] = sd_interval(statistics.fmean([sd[g] ** 2 for g in GROUPS]), len(GROUPS) * (K - 1))
    for g in (2, 4):
        row = {"gross": _gross(warm, arms, main, g)}
        g1_held, g2_held = row["gross"]["G1"]["held"], row["gross"]["G2"]["held"]
        if not g1_held or g2_held is False:
            row["reading"] = "GROSS_FAIL"
        elif g2_held is None:                # Amendment 1, A1.3: G2's reference did not repeat
            row["reading"] = "UNTESTED"
            row["reported_contrast"] = contrast(mean[1], sd[1], mean[g], sd[g], k=K)
        else:
            row.update(contrast(mean[1], sd[1], mean[g], sd[g], k=K))
        base["per_g"][str(g)] = row
    base["answer"] = {str(g): ANSWER[base["per_g"][str(g)]["reading"]] for g in (2, 4)}
    if all(base["per_g"][str(g)]["reading"] not in ("GROSS_FAIL", "UNTESTED") for g in (2, 4)):
        c = contrast(mean[4], sd[4], mean[2], sd[2], k=K)
        base["g2_vs_g4"] = {"diff": c["gap"], "se": c["se"], "df": c["df"], "ci95": c["ci95"],
                            "reading": "DIFFER" if c["SHIFT"] else "NOT_DISTINGUISHED"}

    # ---- question 3: the fp32 router's held-out cost at g = 1, against the bf16 process's B1
    bp = _bf16_process(recs, stacks["warmup_fp32"])
    base["bf16"] = bp
    if bp["status"] == "READ":
        wb = recs["warmup"]["bf16"]
        bt = b_tags()
        hb = [arms[t]["heldout"] for t in bt]
        mb, sb = statistics.fmean(hb), statistics.stdev(hb)
        bp["heldout_bf16"] = {"1": {"draws": hb, "mean": mb, "sd": sb}}
        why = _q3_conditions(recs, arms, main, bt)
        if why:
            base["q3"] = {"reading": "UNTESTED", "reasons": why}
        else:
            base["q3"] = {**contrast(mb, sb, mean[1], sd[1], k=K),
                          "sign": "cost" if mean[1] > mb else "gain" if mean[1] < mb else "none"}
        base["reporting"]["guards_bf16"] = {str(c.get("moe_group")): c.get("guard") for c in wb.get("calls", [])}
        base["reporting"]["heldout_untrained_bf16"] = wb.get("heldout_untrained")
        base["reporting"]["router_time_g1"] = _router_time(arms, main, bt)
        base["reporting"]["round_trend_bf16"] = _spearman(list(range(1, K + 1)), hb)
        rt = base["reporting"]["round_trend_bf16"]
        base["reporting"]["drift_bf16"] = rt is not None and abs(rt) >= 0.6
        base["reporting"]["b1_repeats_xmf_step0"] = arms[bt[0]].get("step0_hex") == XMF_BF16_STEP0_HEX
        base["reporting"]["b1_step0_same_bytes"] = len({json.dumps(arms[t].get("step0_hex")) for t in bt}) == 1
    base["reporting"].update(_reporting(arms, main, h, warm))
    return {"verdict": "READ", "reasons": [], **base}


def _arm_median(a):
    return statistics.median([s["wall_s"] for s in a["steps"][WARM:]])


def _speed(arms, tg, groups):
    by_g = {g: [_arm_median(arms[t]) for t in tg if group_of(t) == g] for g in groups}
    return {"median_of_medians_s": {str(g): statistics.median(by_g[g]) for g in groups},
            "S": {str(g): statistics.median(by_g[1]) / statistics.median(by_g[g]) for g in groups if g != 1}}


def _router_time(arms, main, bt):
    f1 = statistics.median([_arm_median(arms[t]) for t in main if group_of(t) == 1])
    b1 = statistics.median([_arm_median(arms[t]) for t in bt])
    return {"median_s_fp32_g1": f1, "median_s_bf16_g1": b1, "bf16_over_fp32": b1 / f1}


def _bytes(arms, tg, groups):
    first = {}
    for g in groups:
        runs = [[json.dumps(s.get("losses_hex")) for s in arms[t]["steps"]] for t in tg if group_of(t) == g]
        first[str(g)] = next((i for i in range(WARM + TIMED) if len({r[i] for r in runs}) > 1), None)
    return {"step0_same_bytes": {str(g): len({json.dumps(arms[t].get("step0_hex")) for t in tg if group_of(t) == g}) == 1
                                 for g in groups},
            "first_step_same_g_draws_differ": first}


def _reporting(arms, main, h, warm):
    rp = {"speed_fp32": _speed(arms, main, GROUPS), **{k + "_fp32": v for k, v in _bytes(arms, main, GROUPS).items()}}
    rp["step0_grads_vs_ref_fp32"] = {t: arms[t]["steps"][0]["grads_vs_ref"] for t in main}
    rp["train_loss_last_step_fp32"] = {str(g): [arms[t]["steps"][-1].get("loss") for t in main if group_of(t) == g]
                                       for g in GROUPS}
    rp["round_trend_fp32"] = {str(g): _spearman(list(range(1, len(h[g]) + 1)), h[g]) for g in GROUPS}
    rp["drift_fp32"] = any(x is not None and abs(x) >= 0.6 for x in rp["round_trend_fp32"].values())
    guards = {c.get("moe_group"): c.get("guard") for c in warm.get("calls", [])}
    rp["fp32_guards_zero_as_xff"] = all((guards.get(g) or {}).get("max_rel_diff") == 0.0 for g in (2, 4))
    return rp


# ------------------------------------------------------------------------------------------------------- self-test --

def _evidence(variant, calls=10_000):
    if variant == "bf16":
        return [{"layer": la, "rebound": False} for la in range(N_LAYERS)]
    cls = "transformers.models.olmoe.modeling_olmoe:OlmoeTopKRouter"
    return [{"layer": la, "rebound": True, "calls": calls, "logits": calls * 1000, "bf16_exact": 3,
             "logits_dtypes": ["torch.float32"], "weights_dtypes": ["torch.bfloat16"], "copy_class": cls,
             "router_class": cls, "copy_weight_dtype": "torch.float32", "copy_weight_requires_grad": False,
             "weight_bits_equal": True} for la in range(N_LAYERS)]


def _fake(heldout=None, b1=None, cos=0.996, guard_rel=0.0, b_draws=K, guard4=None):
    """A complete READ-able record set. ``heldout`` maps g to the fp32 process's K draws; ``b1`` is the bf16 process's draws
    (``b_draws`` of them run)."""
    wob = [((i % 4) - 1.5) / 1.5 for i in range(K)]
    heldout = heldout or {1: [1.021 + 0.004 * w for w in wob], 2: [1.0205 + 0.004 * w for w in wob],
                          4: [1.0203 + 0.004 * w for w in wob]}
    b1 = b1 or [1.0214 + 0.004 * w for w in wob]
    versions = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "gnf4": "0.51.0",
                "gnf4_commit": PINS["gnf4_commit"], "e4b": "0.59.0", "e4b_commit": "a" * 40, "model_revision":
                PINS["model_revision"], "gpu": "NVIDIA GeForce RTX 5090", "cc": [12, 0]}
    recs = {"warmup": {}, "router": {}, "arms": {}}
    for variant, tg, rel in (("fp32", tags(), guard_rel), ("bf16", b_tags()[:b_draws], 0.02096)):
        common = {"versions": versions, "recipe": copy.deepcopy(RECIPE), "n_fast": N_LAYERS, "n_offloaded": N_LAYERS,
                  "router": variant, "model_class": CLS, "ckpt": {"layers": N_LAYERS, "skipped": None, "mode": "reentrant"},
                  "plan_sha256": "p" * 64, "held_sha256": "h" * 64}
        recs["warmup"][variant] = {**common, "calls": [
            {"moe_group": 1, "guard": None},
            {"moe_group": 2, "guard": {"moe_group": 2, "max_rel_diff": rel}},
            {"moe_group": 4, "guard": {"moe_group": 4, "max_rel_diff": guard4 if (guard4 is not None and variant == "fp32")
                                       else rel}}],
            "error": None, "mem_baseline": 1000, "adapter_sha_snapshot": "s", "heldout_untrained": 1.529}
        recs["router"][variant] = {"variant": variant, "rounds_run": len(tg) // (3 if variant == "fp32" else 1),
                                   "stopped_by_deadline": variant == "bf16" and b_draws < K,
                                   "receipt": {"router": variant, "probe_dtype": "torch.bfloat16", "tf32_at_start": TF32_OFF,
                                               "tf32_at_receipt": TF32_OFF, "evidence": _evidence(variant)}}
        seen = {}
        for t in tg:
            g = group_of(t)
            i = seen.get(g, 0)
            seen[g] = i + 1
            steps = [{"step": j, "wall_s": {1: 0.90, 2: 0.75, 4: 0.64}[g] * (1.01 if variant == "bf16" else 1.0)
                      + 0.001 * (j % 3), "stagings": STAGE0 if j == 0 else STEADY, "peak_alloc": 4 * 2 ** 30,
                      "xmb": expected_xmb(g), "loss": 1.2,
                      "kernel": {"LORA_PATH_STATS": {"padded": 4}, "FAST_TRAIN_STATS": {"det_gather": 0}},
                      "losses_hex": [f"0x1.{g}p+0"] * 4 if j < 1 else [f"0x1.{g}{i:02x}p+0"] * 4}
                     for j in range(WARM + TIMED)]
            steps[0]["grads_vs_ref"] = {"cosine": 1.0 if t == tg[0] else (0.99993 if g == 1 else cos)}
            s0 = XMF_BF16_STEP0_HEX if variant == "bf16" else [f"0x1.{g}p+0"] * 4
            h = heldout[g][i] if variant == "fp32" else b1[i]
            recs["arms"][t] = {**common, "tag": t, "moe_group": g, "steps": steps, "adapter_sha_at_start": "s",
                               "adapter_sha_snapshot": "s", "mem_at_start": 1000, "heldout": h, "step0_hex": s0,
                               "router_calls": [expected_router_calls(g) if variant == "fp32" else None] * N_LAYERS}
    return recs


def self_test():
    cases = []

    def case(name, recs, want, a4=None, a2=None, q3=None, bf=None):
        got = reduce(recs)
        ok = got["verdict"] == want and (a4 is None or got["answer"]["4"] == a4) and (
            a2 is None or got["answer"]["2"] == a2) and (q3 is None or got["q3"]["reading"] == q3) and (
            bf is None or got["bf16"]["status"] == bf)
        cases.append(name)
        assert ok, (name, want, got["verdict"], got.get("answer"), got["q3"].get("reading"), got["bf16"].get("status"),
                    got.get("reasons"), got["bf16"].get("reasons"))
        return got

    # the statistics are XNF's, imported: the quantiles at this lane's df (k = 20: 38 df)
    assert abs(t_ppf(0.95, 38) - 1.6860) < 5e-5 and abs(t_ppf(0.975, 38) - 2.0244) < 5e-5
    assert contrast is XR.contrast and sd_interval is XR.sd_interval and _spearman is XR._spearman
    cases.append("XNF's statistics, imported; the quantiles at 38 df")
    # the arm lists and the registered counts
    assert tags()[:6] == ("F1-01", "F2-01", "F4-01", "F4-02", "F2-02", "F1-02") and len(tags()) == 3 * K == 60
    assert b_tags()[:2] == ("B1-01", "B1-02") and len(b_tags()) == K == 20 and all(group_of(t) == 1 for t in b_tags())
    assert [round_of(t) for t in tags()[:6]] == [1, 1, 1, 2, 2, 2]
    assert [expected_router_calls(g) for g in (1, 2, 4)] == [280, 144, 76]
    assert expected_xmb(2) == {"dispatches": 64, "micro_batches": 128} and expected_xmb(4) == {"dispatches": 32,
                                                                                            "micro_batches": 128}
    cases.append("the arm lists and OLMoE's counts")

    g = case("a clean run: READ, both pass, Q3 read", _fake(), "READ", a4="PASSES", a2="PASSES", bf="READ")
    assert g["q3"]["reading"] in ("NOISE", "WITHIN_BAR_SHIFT") and g["reporting"]["b1_repeats_xmf_step0"] is True
    assert g["reporting"]["fp32_guards_zero_as_xff"] is True and g["g2_vs_g4"]["reading"] == "NOT_DISTINGUISHED"
    assert abs(g["reporting"]["router_time_g1"]["bf16_over_fp32"] - 1.01) < 0.01
    wob = [((i % 4) - 1.5) / 1.5 for i in range(K)]
    base_h = {1: [1.021 + 0.004 * w for w in wob]}
    case("g = 4 beyond the bar", _fake(heldout={**base_h, 2: base_h[1], 4: [1.051 + 0.004 * w for w in wob]}), "READ",
         a4="BEYOND_BAR", a2="PASSES")
    case("g = 4 shifted, inside the bar: WITHIN_BAR_SHIFT passes", _fake(heldout={**base_h, 2: base_h[1],
                                                                                  4: [1.026 + 0.004 * w for w in wob]}),
         "READ", a4="PASSES")
    case("g = 4 shifted near the bar, not placed", _fake(heldout={**base_h, 2: base_h[1],
                                                                  4: [1.040 + 0.004 * w for w in wob]}), "READ",
         a4="NOT_PLACED")
    case("G1 fails at g = 2 and at g = 4: GROSS_FAIL at both", _fake(guard_rel=0.011), "READ", a4="GROSS_FAIL",
         a2="GROSS_FAIL")
    case("G1 fails at g = 4 only: GROSS_FAIL at 4, g = 2 still passes", _fake(guard4=0.011), "READ", a4="GROSS_FAIL",
         a2="PASSES")
    case("G1 at exactly 1e-2 holds", _fake(guard_rel=0.01), "READ", a4="PASSES")
    case("G2 fails: a cosine under 0.9", _fake(cos=0.89), "READ", a4="GROSS_FAIL", a2="GROSS_FAIL")
    case("G2: a cosine of exactly 0.9 holds", _fake(cos=0.9), "READ", a4="PASSES", a2="PASSES")
    r = _fake()
    r["arms"]["F1-07"]["steps"][0]["grads_vs_ref"]["cosine"] = 0.5
    g = case("G2's reference did not repeat (an F1 cosine 0.5): UNTESTED at both (A1.3)", r, "READ", a4="UNTESTED",
             a2="UNTESTED")
    assert g["g2_vs_g4"] is None and "reported_contrast" in g["per_g"]["4"] and g["per_g"]["4"]["gross"]["G2"]["held"] is None
    r = _fake()
    r["arms"]["F1-07"]["steps"][0]["grads_vs_ref"]["cosine"] = 0.5
    r["warmup"]["fp32"]["calls"][2]["guard"]["max_rel_diff"] = 0.02
    case("G1 failing beside an unrepeated reference reads GROSS_FAIL", r, "READ", a4="GROSS_FAIL", a2="UNTESTED")
    r = case("Q3: the fp32 router costs 0.012", _fake(b1=[1.009 + 0.004 * w for w in wob]), "READ", q3="WITHIN_BAR_SHIFT")
    assert r["q3"]["sign"] == "cost" and r["q3"]["gap"] > 0
    # Q3's se and df against hand values: two arms of 20 with the same spread s, se = s sqrt(2 / 20), df = 38
    s = statistics.stdev([1.021 + 0.004 * w for w in wob])
    assert abs(r["q3"]["se"] - s * math.sqrt(2 / 20)) < 1e-15 and r["q3"]["df"] == 38
    assert abs(r["q3"]["gap"] - 0.012) < 1e-12
    # Amendment 1: Q3's conditions (A1.1, A1.2)
    r = _fake()
    r["warmup"]["bf16"]["adapter_sha_snapshot"] = "t"
    for t in b_tags():
        r["arms"][t]["adapter_sha_snapshot"] = r["arms"][t]["adapter_sha_at_start"] = "t"
    case("the processes' snapshots differ: Q3 UNTESTED", r, "READ", q3="UNTESTED", bf="READ")
    for key in ("plan_sha256", "held_sha256"):
        r = _fake()
        r["arms"]["B1-04"][key] = "x" * 64
        case(f"a bf16 record's {key} differs: Q3 UNTESTED", r, "READ", q3="UNTESTED")
        r = _fake()
        del r["arms"]["F1-04"][key]
        case(f"an fp32 record without {key}: Q3 UNTESTED", r, "READ", q3="UNTESTED")
    r = _fake()
    r["arms"]["B1-09"]["step0_hex"] = ["0x1.0p+0"] * 4
    case("B1's step-0 bytes differ across draws: Q3 UNTESTED", r, "READ", q3="UNTESTED")
    r = _fake()
    r["arms"]["F1-09"]["step0_hex"] = ["0x1.0p+0"] * 4
    case("F1's step-0 bytes differ across draws: Q3 UNTESTED", r, "READ", q3="UNTESTED")
    r = _fake()
    for t in b_tags():
        r["arms"][t]["step0_hex"] = ["0x1.2p+0"] * 4
    g = case("B1 not repeating XMF's G1-01 is REPORTING only (A1.2)", r, "READ", bf="READ")
    assert g["q3"]["reading"] != "UNTESTED" and g["reporting"]["b1_repeats_xmf_step0"] is False
    # the bf16 process's own checks, each alone: UNTESTED, never a VOID
    r = _fake()
    r["warmup"]["bf16"]["error"] = {"type": "RuntimeError"}
    case("the bf16 warm-up raised: UNTESTED", r, "READ", bf="UNTESTED")
    for gi in (1, 2):
        r = _fake()
        r["warmup"]["bf16"]["calls"][gi]["guard"] = None
        case(f"the bf16 warm-up lacks its g = {2 * gi} guard: UNTESTED", r, "READ", bf="UNTESTED")
    r = _fake()
    r["router"]["bf16"]["receipt"]["tf32_at_start"] = {"allow_tf32": True, "float32_matmul_precision": "high"}
    case("bf16 TF32 on: UNTESTED", r, "READ", bf="UNTESTED")
    for key, val in (("router", "fp32"), ("recipe", {**RECIPE, "k": 12}), ("model_class", "MixtralForCausalLM"),
                     ("moe_group", 4)):
        r = _fake()
        r["arms"]["B1-12"][key] = val
        case(f"a B1 arm with {key} = {str(val)[:20]}: UNTESTED", r, "READ", bf="UNTESTED")
    r = _fake()
    r["arms"]["B1-13"]["error"] = {"type": "RuntimeError"}
    case("a B1 arm with an error: UNTESTED", r, "READ", bf="UNTESTED")
    g = case("a clean run reports both drift flags", _fake(), "READ")
    assert g["reporting"]["drift_bf16"] is False and g["reporting"]["drift_fp32"] is False
    case("the bf16 process stopped at 19 draws: Q3 UNTESTED", _fake(b_draws=19), "READ", q3="UNTESTED", bf="UNTESTED")
    r = _fake()
    del r["warmup"]["bf16"]
    case("no bf16 warm-up: Q3 UNTESTED", r, "READ", q3="UNTESTED", bf="UNTESTED")
    r = _fake()
    r["router"]["bf16"]["receipt"]["evidence"][3]["rebound"] = True
    case("a bf16 gate rebound: Q3 UNTESTED", r, "READ", q3="UNTESTED")
    r = _fake()
    r["arms"]["B1-05"]["versions"] = {**r["arms"]["B1-05"]["versions"], "e4b_commit": "b" * 40}
    case("a bf16 arm on another stack: Q3 UNTESTED", r, "READ", q3="UNTESTED")
    r = _fake()
    r["arms"]["B1-07"]["router_calls"] = [280] * N_LAYERS
    case("a bf16 arm whose router served calls: Q3 UNTESTED", r, "READ", q3="UNTESTED")

    # the fp32 process's VOID terms
    r = _fake()
    del r["warmup"]["fp32"]
    case("no fp32 warm-up", r, "VOID")
    for t in ("F1-01", "F4-20", "F2-11"):
        r = _fake()
        del r["arms"][t]
        case(f"missing {t}", r, "VOID")
    r = _fake()
    r["arms"]["F4-03"]["oom"] = "step 5: out of memory"
    case("an OOM", r, "VOID")
    r = _fake()
    r["arms"]["F2-03"] = {"_unreadable": "ValueError"}
    case("an unreadable arm", r, "VOID")
    for key, val in (("model_class", "Qwen3MoeForCausalLM"), ("n_fast", 48), ("n_offloaded", 15), ("router", "bf16")):
        r = _fake()
        r["arms"]["F1-04"][key] = val
        case(f"{key} = {val}", r, "VOID")
    r = _fake()
    r["arms"]["F1-04"]["recipe"] = {**RECIPE, "k": 12}
    case("another recipe", r, "VOID")
    r = _fake()
    r["arms"]["F1-04"]["versions"] = {**r["arms"]["F1-04"]["versions"], "model_revision": "x" * 40}
    case("another model revision on one arm", r, "VOID")
    r = _fake()
    for rec in [r["warmup"]["fp32"]] + [r["arms"][t] for t in tags()]:
        rec["versions"] = {**rec["versions"], "cc": [8, 9]}
    case("another card class", r, "VOID")
    r = _fake()
    r["arms"]["F4-06"]["steps"][3]["stagings"] = 30
    case("a step staging 30", r, "VOID")
    r = _fake()
    r["arms"]["F4-06"]["steps"][0]["stagings"] = 31
    case("step 0 staging 31", r, "VOID")
    r = _fake()
    r["arms"]["F2-08"]["moe_group"] = 4
    case("an F2 arm labelled moe_group 4", r, "VOID")
    r = _fake()
    r["arms"]["F2-08"]["error"] = {"type": "RuntimeError"}
    case("an fp32 arm with an error", r, "VOID")
    r = _fake()
    r["arms"]["F4-06"]["steps"][3]["xmb"] = {"dispatches": 31, "micro_batches": 128}
    case("a g = 4 step with 31 dispatches", r, "VOID")
    r = _fake()
    r["arms"]["F1-06"]["steps"][3]["xmb"] = {"dispatches": 2, "micro_batches": 8}
    case("a g = 1 step that dispatched", r, "VOID")
    r = _fake()
    r["arms"]["F2-02"]["steps"] = r["arms"]["F2-02"]["steps"][:33]
    case("33 steps", r, "VOID")
    r = _fake()
    r["arms"]["F2-02"]["heldout"] = float("nan")
    case("a NaN held-out loss", r, "VOID")
    r = _fake()
    r["arms"]["F2-02"]["heldout"] = True
    case("a bool held-out loss", r, "VOID")
    r = _fake()
    r["arms"]["F4-09"]["mem_at_start"] = 1000 + 17 * 2 ** 20
    case("arm-start memory 17 MiB off", r, "VOID")
    r = _fake()
    r["arms"]["F4-09"]["adapter_sha_at_start"] = "t"
    case("an arm not from the snapshot", r, "VOID")
    r = _fake()
    r["arms"]["F4-09"]["router_calls"] = [75] * N_LAYERS
    case("75 router calls at g = 4", r, "VOID")
    r = _fake()
    r["arms"]["F4-09"]["steps"][5]["kernel"]["FAST_TRAIN_STATS"]["det_gather"] = 1
    case("a deterministic-gather forward", r, "VOID")
    r = _fake()
    r["warmup"]["fp32"]["calls"] = r["warmup"]["fp32"]["calls"][:2]
    case("a warm-up without g = 4", r, "VOID")
    r = _fake()
    r["warmup"]["fp32"]["error"] = {"type": "RuntimeError"}
    case("a warm-up that raised", r, "VOID")
    for key, val in (("rebound", False), ("logits_dtypes", ["torch.bfloat16"]), ("weight_bits_equal", False),
                     ("copy_weight_requires_grad", True), ("weights_dtypes", ["torch.float32"]), ("calls", 0),
                     ("copy_class", "transformers.models.qwen3_moe.modeling_qwen3_moe:Qwen3MoeTopKRouter")):
        r = _fake()
        r["router"]["fp32"]["receipt"]["evidence"][7][key] = val
        case(f"the switch's evidence: {key} = {val}", r, "VOID")
    r = _fake()
    r["router"]["fp32"]["receipt"]["evidence"][9]["bf16_exact"] = 10_000 * 1000 // 100
    case("bf16-exact logits at 1 %", r, "VOID")
    r = _fake()
    r["router"]["fp32"]["receipt"]["evidence"] = r["router"]["fp32"]["receipt"]["evidence"][:15]
    case("evidence for 15 layers", r, "VOID")
    r = _fake()
    r["router"]["fp32"]["receipt"]["tf32_at_receipt"] = {"allow_tf32": True, "float32_matmul_precision": "high"}
    case("TF32 on at the receipt", r, "VOID")
    r = _fake()
    del r["router"]["fp32"]
    r["router"]["fp32"] = None
    case("no fp32 receipt", r, "VOID")
    # fail closed: a record the checks cannot read reads VOID with the reason, never a crash
    r = _fake()
    r["arms"]["F1-05"]["steps"][0]["grads_vs_ref"] = "not a dict"
    case("an unreadable step-0 comparison fails closed", r, "VOID")
    r = _fake()
    r["warmup"]["fp32"]["calls"] = "garbage"
    got = case("a malformed warm-up fails closed", r, "VOID")
    assert got["reasons"]
    print(f"xof_reduce self-test OK ({len(cases)} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dir")
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if not (a.dir and a.out):
        p.error("--dir and --out are required")
    v = reduce(copy.deepcopy(_load(a.dir)))
    with open(a.out, "w") as f:
        json.dump(v, f, indent=1, sort_keys=True, default=str)
    print("XOF_VERDICT " + json.dumps({
        "verdict": v["verdict"], "answer": v.get("answer"),
        "per_g": {g: {k: r.get(k) for k in ("reading", "gap", "se")} for g, r in v.get("per_g", {}).items()},
        "q3": {k: v["q3"].get(k) for k in ("reading", "gap", "se", "sign")},
        "bf16": {k: (v.get("bf16") or {}).get(k) for k in ("status", "draws")},
        "reasons": (v.get("reasons") or [])[:8]}, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
