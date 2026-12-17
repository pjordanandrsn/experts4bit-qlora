# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane TPEAK's reducer (bench/tpeak/TPEAK-PREREG.md, #2213): tpeak-arm/1 receipts -> P0 .. P6, the rules R1 .. R3, and a report.

Pure JSON in, JSON out: no torch, so it runs anywhere and is tested on synthetic receipts (tests/test_tpeak_reduce.py) before a
real one exists. Verdict words: HELD, FALSIFIED, UNTESTED, VOID. A prediction with several cells takes the worst of them: any
FALSIFIED, else any VOID, else any UNTESTED, else HELD. Rule words: R1 REOPEN / KEEP / UNTESTED; R2 PROPOSE / NO CHANGE /
UNTESTED; R3 names a lever per default arm, never a verdict.

    python bench/tpeak/tpeak_reduce.py <run dir>     # reads receipts/<arm>.json, writes tpeak_verdict.json beside them
"""
import json
import math
import sys
from pathlib import Path

ORDER = ("fd8", "pre8", "fd32", "pre32", "cd8", "cl8", "f32a8", "keep8", "ref8")
ROWS = {"fd8": 8, "pre8": 8, "fd32": 32, "pre32": 32, "cd8": 8, "cl8": 8, "f32a8": 8, "keep8": 8, "ref8": 8}
SIDE = {a: ("pre" if a.startswith("pre") else "post") for a in ORDER}
N_LAYERS, STEPS, ACCUM, SEQ = 48, 8, 2, 128
WINDOW = range(2, STEPS + 1)             # steps 2..8: AdamW's state exists from step 1's optimizer step
NULL_STEP = 2                            # parameters equal the initial ones by construction (step 1's lr is 0)
GNF4 = {"post": ("b4c44dbf2a4847ab64850830263bc6c26242347c", "82376e30deb73c6bd9011b002d41692b7f0c6120"),
        "pre": ("f0f78573e8a8fee5ee3dcced55f00af9b65c24ac", "c516041191500c532a7a63e99412576875f3183f")}
#: recipe.estimate_qlora_footprint(describe_moe(Qwen3-30B-A3B), QLoRASetup(...), optimizer="adamw").device_bytes at e4b b765fe43,
#: with E4B_CHUNKED_LM_LOSS and E4B_ABSMAX_DQ unset (tests/test_tpeak_node_census.py recomputes them from the shipped code)
ESTIMATE = {"fd8": 22_991_601_024, "fd32": 22_820_420_992, "f32a8": 26_184_514_944}
BAR_BYTES = 250_000_000                  # 0.25 GB: the design note's reopening threshold (R1), borrowed for R2
LIVE_FLOOR = 1 << 20                     # "delta tensors live": at least 1 MiB of them at the bracket's peak
TRANSIENT_FRACTION = 0.05
MOE_KINDS = ("rc", "gl", "moe")          # a layer's recompute, its glue to the MoE backward, the MoE (LoRA delta) backward
BACKWARD_KINDS = ("loss_bwd",) + MOE_KINDS
#: Census errors that lose no bracket: a failed reduction (live sets only), the closing static census, the recorder's stop
LOSSLESS_ERRORS = ("reduce ", "write:", "stop:")
AUTO_GATE_BYTES = 1 << 30               # engines/chunked_lm_loss.py AUTO_MIN_LOGITS_BYTES: the chunked loss's auto gate
VERDICTS = ("FALSIFIED", "VOID", "UNTESTED", "HELD")


def worst(cells):
    cells = list(cells)
    for v in VERDICTS:
        if v in cells:
            return v
    return "VOID"


def calls_of(rec):
    keys = rec.get("call_keys") or []
    return [dict(zip(keys, c)) for c in rec.get("calls") or []]


def window_rows(rec, steps=WINDOW):
    return [r for r in rec.get("rows") or [] if r.get("step") in steps and "peak_alloc" in r]


def binding(rows, key="peak_alloc"):
    """The highest bracket (the earliest on a tie), or None."""
    best = None
    for r in rows:
        if best is None or r[key] > best[key]:
            best = r
    return best


def void_reasons(name, rec, tokens_sha=None, e4b_commit=None):
    """Why this arm's receipt cannot carry a bar; empty when it binds (TPEAK-PREREG.md "Validity")."""
    if rec is None:
        return ["no receipt"]
    why = []
    if rec.get("arm") != name or rec.get("schema") != "tpeak-arm/1":
        why.append(f"receipt is {rec.get('schema')} for {rec.get('arm')!r}")
    if rec.get("status") != "ok":
        return why + [f"status {rec.get('status')}: {rec.get('why')}"]
    if tokens_sha and rec.get("tokens_sha256") != tokens_sha:
        why.append("tokens differ from the run's")
    code = rec.get("code") or {}
    want = GNF4[SIDE[name]]
    g = code.get("grouped-nf4-gemm") or {}
    if g.get("commit") != want[0] or (code.get("nf4_qlora") or {}).get("git_blob") != want[1]:
        why.append(f"grouped-nf4-gemm {g.get('commit')} / nf4_qlora blob {(code.get('nf4_qlora') or {}).get('git_blob')} is not the "
                   f"{SIDE[name]} build")
    if not (code.get("experts4bit-qlora") or {}).get("commit") or (e4b_commit and code["experts4bit-qlora"]["commit"] != e4b_commit):
        why.append("experts4bit-qlora commit missing or not the run's")
    m = ROWS[name]
    shapes = rec.get("shapes") or []
    want_shapes = [[s, j, m, SEQ] for s in range(1, STEPS + 1) for j in range(1, ACCUM + 1)]
    if shapes != want_shapes:
        why.append(f"micro-batch shapes are not {STEPS} x {ACCUM} of [{m}, {SEQ}]")
    meta = rec.get("train_meta") or {}
    if meta.get("token_budget_effective") != m * SEQ:
        why.append(f"token budget {meta.get('token_budget_effective')} is not {m * SEQ} (train.py's OOM backoff?)")
    losses = rec.get("losses") or []
    if len(losses) != STEPS or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in losses):
        why.append("not eight finite step losses")
    cen = rec.get("census") or {}
    if not cen.get("record"):
        why.append("the allocator history was not recorded")
    broken = [e for e in cen.get("errors") or [] if not str(e).startswith(LOSSLESS_ERRORS)]
    if broken:                                   # a failed setup, bracket edge, hook or call record: the brackets are incomplete
        why.append(f"census errors: {broken[:2]}")
    facts = rec.get("facts") or {}
    if facts.get("n_layers") != N_LAYERS or facts.get("moe_children") != N_LAYERS:
        why.append(f"{facts.get('n_layers')} layers / {facts.get('moe_children')} MoE blocks, not {N_LAYERS}")
    fused = name != "ref8"
    fast = facts.get("FAST_TRAIN_STATS") or {}
    patched = fast.get("patched") if isinstance(fast, dict) else None
    if fused and (patched != N_LAYERS or facts.get("experts_lora_modules") != N_LAYERS):
        why.append(f"enable_fast_train patched {patched} of {facts.get('experts_lora_modules')} ExpertsLoRA modules, not {N_LAYERS}")
    if not fused and patched:
        why.append("the reference arm ran the fused path")
    keep = (facts.get("MOE_KEEP_STATS") or {}).get("layers", 0) if isinstance(facts.get("MOE_KEEP_STATS"), dict) else None
    if keep != (N_LAYERS if name == "keep8" else 0):
        why.append(f"E4B_MOE_KEEP_LAYERS kept {keep} layers")
    ck = (facts.get("CKPT_OFFLOAD_STATS") or {}).get("layers") if isinstance(facts.get("CKPT_OFFLOAD_STATS"), dict) else None
    if fused and ck != (0 if name == "keep8" else N_LAYERS):
        why.append(f"the reentrant checkpoint routed {ck} layers, not {0 if name == 'keep8' else N_LAYERS}")
    if name == "ref8" and facts.get("ckpt_layers") != N_LAYERS:
        why.append("the reference arm does not checkpoint every layer")
    dt = facts.get("trainable_by_dtype") or {}
    if set(dt) != ({"float32"} if name == "f32a8" else {"bfloat16"}):
        why.append(f"trainable dtypes {sorted(dt)}")
    flags = facts.get("nf4_flags") if fused else None
    if fused:
        if not isinstance(flags, dict):
            why.append("grouped-nf4-gemm's flags unreadable")
        elif flags.get("compact_delta") != (name in ("cd8", "keep8")) or flags.get("pad_buckets") != "auto" \
                or flags.get("lora_path") != "auto" or flags.get("compact_buckets") is not True:
            why.append(f"grouped-nf4-gemm flags {flags}")
    cl = rec.get("chunked_lm_loss") or {}
    want_chunked = chunked_calls(name, facts.get("vocab"))
    if cl.get("chunked_calls") != want_chunked or cl.get("small_calls") != STEPS * ACCUM - want_chunked:
        why.append(f"chunked LM loss {cl.get('chunked_calls')} chunked / {cl.get('small_calls')} stock training calls, not "
                   f"{want_chunked} / {STEPS * ACCUM - want_chunked}")
    why += path_reasons(name, rec)
    why += bracket_reasons(name, rec)
    return why


def chunked_calls(name, vocab):
    """The training forwards that take the chunked LM loss: every one under E4B_CHUNKED_LM_LOSS=1 (cl8), else those whose stock fp32
    logits, T x V x 4 bytes, reach the auto gate -- at Qwen3's 151,936-token vocabulary the 32 x 128 arms and no 8 x 128 arm."""
    if name == "cl8":
        return STEPS * ACCUM
    if not vocab:
        return None
    return STEPS * ACCUM if ROWS[name] * SEQ * int(vocab) * 4 >= AUTO_GATE_BYTES else 0


def path_reasons(name, rec):
    """Every delta call took the path the arm registers (TPEAK-PREREG.md "Validity", the path)."""
    calls = calls_of(rec)
    if name == "ref8":
        return [f"{len(calls)} grouped-nf4-gemm delta calls on the reference loop"] if calls else []
    per_mb = 2 * N_LAYERS * (1 if name == "keep8" else 2)          # gate_up + down, in the forward and again in the recompute
    why = []
    if len(calls) != STEPS * ACCUM * per_mb:
        why.append(f"{len(calls)} delta calls, not {STEPS * ACCUM * per_mb}")
    paths = {}
    for c in calls:
        paths[c["path"]] = paths.get(c["path"], 0) + 1
    if ROWS[name] == 8:
        if set(paths) != {"padded"}:
            why.append(f"delta paths {paths} at 8 x 128 (the single block only)")
    elif paths.get("compact_bucketed", 0) == 0 or set(paths) - {"compact_bucketed", "loop"}:
        why.append(f"delta paths {paths} at 32 x 128 (the compact bucketed node, the loop where the block exceeds 2 GiB)")
    if name != "keep8":
        if sum(1 for c in calls if c["grad"]) != sum(1 for c in calls if not c["grad"]):
            why.append("the recompute's delta calls do not match the forward's")
    elif any(not c["grad"] for c in calls):
        why.append("a kept MoE layer ran its delta without grad")
    return why


def bracket_reasons(name, rec):
    """Each micro-batch's backward split into every layer's brackets (counted against the layer count, not 'non-zero')."""
    why = []
    rows = rec.get("rows") or []
    for s in range(1, STEPS + 1):
        for j in range(1, ACCUM + 1):
            mb = [r for r in rows if r.get("step") == s and r.get("mb") == j]
            moe = {r["layer"] for r in mb if r["kind"] == "moe"}
            rc = [r["layer"] for r in mb if r["kind"] == "rc"]
            if moe != set(range(N_LAYERS)):
                why.append(f"s{s}.mb{j}: MoE-backward brackets for {len(moe)} layers")
            if name == "keep8":
                if rc:
                    why.append(f"s{s}.mb{j}: {len(rc)} recompute brackets with every MoE layer kept")
            elif sorted(rc) != list(range(N_LAYERS)):
                why.append(f"s{s}.mb{j}: {len(rc)} recompute brackets, not one per layer")
            if sum(r["kind"] == "loss_bwd" for r in mb) != 1 or sum(r["kind"] == "fwd" for r in mb) != 1:
                why.append(f"s{s}.mb{j}: the forward / loss-backward brackets are not one each")
            if why:
                return why[:3]
    return why


# --------------------------------------------------------------------------- #
# the predictions
# --------------------------------------------------------------------------- #

def _pair_step(a, b, step=NULL_STEP):
    """The step's brackets of two arms aligned by (mb, kind, layer) sequence, or None where the sequences differ."""
    ra = [r for r in a.get("rows") or [] if r.get("step") == step and "peak_req" in r]
    rb = [r for r in b.get("rows") or [] if r.get("step") == step and "peak_req" in r]
    if [(r["mb"], r["kind"], r["layer"]) for r in ra] != [(r["mb"], r["kind"], r["layer"]) for r in rb]:
        return None
    return list(zip(ra, rb))


def _routing(rec, step=NULL_STEP):
    return [c["h"] for c in calls_of(rec) if c["step"] == step]


def null_control(fd, pre, valid):
    """P4: the two builds at 8 x 128, step 2, bracket by bracket on the requested basis."""
    if not (valid.get("fd8") and valid.get("pre8")):
        return "VOID", "an arm is VOID", {}
    if not ((fd.get("census") or {}).get("requested_peak_resets") and (pre.get("census") or {}).get("requested_peak_resets")):
        return "UNTESTED", "the requested peak did not reset with the others", {}
    if _routing(fd) != _routing(pre) or not _routing(fd):
        return "UNTESTED", "step 2's routing differs between the builds (or was not recorded)", {}
    pairs = _pair_step(fd, pre)
    if pairs is None:
        return "UNTESTED", "step 2's bracket sequences differ", {}
    diff = [(a["id"], a["kind"], a["layer"], b["peak_req"] - a["peak_req"], b["peak_alloc"] - a["peak_alloc"])
            for a, b in pairs if a["peak_req"] != b["peak_req"] or a["peak_alloc"] != b["peak_alloc"]]
    req = [d for d in diff if d[3]]
    detail = {"brackets": len(pairs), "requested_differ": len(req), "allocated_differ": sum(1 for d in diff if d[4]),
              "first": diff[:5]}
    return ("FALSIFIED" if req else "HELD"), ("" if not req else f"{len(req)} brackets differ"), detail


def bucket_bounds(rec, step=NULL_STEP):
    """{(mb, layer): bound}: the bytes #594 can free early in that layer's MoE backward -- for each compact bucketed call its
    recompute made, P x (N + r) x itemsize (gd and gh) -- and its node identity, P x min(N, 2K) x itemsize."""
    rows = {r["id"]: r for r in rec.get("rows") or []}
    out = {}
    for c in calls_of(rec):
        r = rows.get(c["b"])
        if c["step"] != step or c["path"] != "compact_bucketed" or not c["grad"] or r is None or r["kind"] != "rc":
            continue
        key = (c["mb"], r["layer"])
        bound, ident = out.get(key, (0, 0))
        out[key] = (max(bound, c["P"] * (c["N"] + c["r"]) * c["s_ad"]), max(ident, c["P"] * min(c["N"], 2 * c["K"]) * c["s_ad"]))
    return out


def gnf4_594(fd, pre, valid, p4):
    """P5 (every step-2 bracket) and P6 (step 2's peak) at 32 x 128, on the requested basis."""
    if p4 != "HELD":
        return ("UNTESTED", f"the null control is {p4}", {}), ("UNTESTED", f"the null control is {p4}", {})
    if not (valid.get("fd32") and valid.get("pre32")):
        return ("VOID", "an arm is VOID", {}), ("VOID", "an arm is VOID", {})
    if _routing(fd) != _routing(pre):
        return ("UNTESTED", "step 2's routing differs", {}), ("UNTESTED", "step 2's routing differs", {})
    pairs = _pair_step(fd, pre)
    if pairs is None:
        return ("UNTESTED", "step 2's bracket sequences differ", {}), ("UNTESTED", "step 2's bracket sequences differ", {})
    bounds = bucket_bounds(fd)
    bad, moe, hit_identity = [], [], 0
    for a, b in pairs:                                  # a: post (fd32), b: pre (pre32)
        d = b["peak_req"] - a["peak_req"]
        bound, ident = bounds.get((a["mb"], a["layer"]), (0, 0)) if a["kind"] == "moe" else (0, 0)
        if not 0 <= d <= bound:
            bad.append((a["id"], a["kind"], a["layer"], d, bound))
        if a["kind"] == "moe":
            moe.append(d)
            hit_identity += bool(ident) and d >= ident
    p5 = ("FALSIFIED" if bad else "HELD", f"{len(bad)} brackets outside [0, bound]" if bad else "",
          {"brackets": len(pairs), "moe_brackets": len(moe), "moe_lowered": sum(1 for d in moe if d > 0),
           "moe_drop_max": max(moe) if moe else None, "moe_at_node_identity": hit_identity, "outside": bad[:5]})
    pa, pb = binding([a for a, _ in pairs], "peak_req"), binding([b for _, b in pairs], "peak_req")
    dg = pb["peak_req"] - pa["peak_req"]
    if pb["kind"] == "moe":
        bound = bounds.get((pb["mb"], pb["layer"]), (0, 0))[0]
        ok = 0 <= dg <= bound
    else:
        bound, ok = 0, dg == 0
    p6 = ("HELD" if ok else "FALSIFIED", "" if ok else f"step-2 peak drop {dg} against [0, {bound}]",
          {"pre_binding": [pb["mb"], pb["kind"], pb["layer"]], "post_binding": [pa["mb"], pa["kind"], pa["layer"]],
           "drop_requested": dg, "bound": bound})
    return p5, p6


# --------------------------------------------------------------------------- #
# the rules
# --------------------------------------------------------------------------- #

def _pn(r):
    return (r.get("delta") or {}).get("PN", 0)


def reopen_rule(recs, valid):
    """R1: tile-local LoRA B accumulation reopens only if, in a default arm, the peak's bracket is a recompute or MoE backward with
    [P, N] delta tensors live and min(their bytes, peak - the highest bracket without them) >= 0.25 GB."""
    out, any_untested = {}, False
    for name in ("fd8", "fd32"):
        if not valid.get(name):
            out[name] = {"rule": "UNTESTED", "why": "arm VOID"}
            any_untested = True
            continue
        rows = window_rows(recs[name])
        b = binding(rows)
        if b["kind"] not in MOE_KINDS:
            out[name] = {"rule": "KEEP", "why": f"the peak is in {b['kind']}, not a recompute or MoE backward"}
            continue
        if "delta" not in b:
            out[name] = {"rule": "UNTESTED", "why": "the binding bracket's live set was not reduced"}
            any_untested = True
            continue
        pn = _pn(b)
        without = [r["peak_alloc"] for r in rows if r is not b and ("delta" not in r or _pn(r) < LIVE_FLOOR)]
        margin = b["peak_alloc"] - max(without) if without else b["peak_alloc"]
        val = min(pn, margin)
        fire = pn >= LIVE_FLOOR and val >= BAR_BYTES
        out[name] = {"rule": "REOPEN" if fire else "KEEP", "pn_bytes": pn, "margin": margin, "min": val,
                     "why": "" if fire else ("no [P, N] delta tensors live at the peak" if pn < LIVE_FLOOR
                                             else f"min {val} < {BAR_BYTES}")}
    rules = [v["rule"] for v in out.values()]
    verdict = "REOPEN" if "REOPEN" in rules else ("UNTESTED" if any_untested or "UNTESTED" in rules else "KEEP")
    return verdict, out


def compact_rule(recs, valid):
    """R2: a COMPACT_DELTA default is proposed (its own registration, with a speed read) only if at 8 x 128 the defaults' peak is a
    recompute or MoE backward holding the single-block delta and the compact node lowers the peak by at least 0.25 GB."""
    if not (valid.get("fd8") and valid.get("cd8")):
        return "UNTESTED", {"why": "an arm is VOID"}
    b = binding(window_rows(recs["fd8"]))
    drop = b["peak_alloc"] - binding(window_rows(recs["cd8"]))["peak_alloc"]
    if b["kind"] not in MOE_KINDS:
        return "NO CHANGE", {"why": f"the single-block delta does not bind: the peak is in {b['kind']}", "drop": drop}
    if "delta" not in b:
        return "UNTESTED", {"why": "the binding bracket's live set was not reduced", "drop": drop}
    held = sum((b.get("delta") or {}).values())
    if held < LIVE_FLOOR:
        return "NO CHANGE", {"why": "no delta tensor live at the peak", "drop": drop}
    if drop < BAR_BYTES:
        return "NO CHANGE", {"why": f"the compact node lowers the peak {drop} B, under {BAR_BYTES}", "drop": drop}
    return "PROPOSE", {"drop": drop, "delta_at_peak": held}


def lever(rec):
    """R3: the next lever by the binding bracket (TPEAK-PREREG.md, the design note's section 5 list)."""
    b = binding(window_rows(rec))
    static = (rec.get("static_after_train") or {}).get("classified_bytes") or 0
    transient = b["peak_alloc"] - static
    if transient < TRANSIENT_FRACTION * b["peak_alloc"]:
        what = "static: e.g. TRAIN_ATTN_4BIT=1 (train.py 61-65)"
    elif b["kind"] in ("loss_fwd", "loss_bwd"):
        what = "the loss: a training gate below 1 GiB, or drop the held output before backward()"
    elif b["kind"] in MOE_KINDS:
        bucketed = any(c["path"] == "compact_bucketed" for c in calls_of(rec))
        what = ("the compact bucket backward: _CompactPaddedDelta's order (gAt before gx, free x), then the engine-held g"
                if bucketed else "the single block: a group-chunked block (pos74pd) or a COMPACT_DELTA default (R2)")
    elif b["kind"] == "optimizer":
        what = "the optimizer: fused or 8-bit AdamW"
    else:
        what = f"none registered for {b['kind']}"
    return {"binding": [b["step"], b["mb"], b["kind"], b["layer"]], "peak_alloc": b["peak_alloc"], "transient": transient,
            "lever": what}


# --------------------------------------------------------------------------- #

def arm_report(rec):
    rows = window_rows(rec)
    b = binding(rows)
    kinds = {}
    for r in rows:
        if r["kind"] not in kinds or r["peak_alloc"] > kinds[r["kind"]]:
            kinds[r["kind"]] = r["peak_alloc"]
    calls = calls_of(rec)
    paths = {}
    for c in calls:
        paths[c["path"]] = paths.get(c["path"], 0) + 1
    ps = sorted(c["P"] for c in calls if c["P"])
    return {"peak_alloc": b["peak_alloc"], "peak_req": max(r["peak_req"] for r in rows),
            "peak_res": max(r.get("peak_res", 0) for r in rows), "binding": [b["step"], b["mb"], b["kind"], b["layer"]],
            "binding_delta": b.get("delta"), "binding_top": (rec.get("targets") or {}).get(str(b["id"])),
            "kind_max": kinds, "paths": paths, "P_median": ps[len(ps) // 2] if ps else None, "P_max": ps[-1] if ps else None,
            "estimate": (rec.get("estimate") or {}).get("device_bytes"), "losses": rec.get("losses"),
            "static_after_train": (rec.get("static_after_train") or {}).get("classified_bytes")}


def reduce_run(recs):
    """{arm: receipt or None} -> the verdict document."""
    first = next((r for r in recs.values() if r), {}) or {}
    tokens = first.get("tokens_sha256")
    e4b = ((first.get("code") or {}).get("experts4bit-qlora") or {}).get("commit")
    voids = {n: void_reasons(n, recs.get(n), tokens, e4b) for n in ORDER}
    valid = {n: not w for n, w in voids.items()}
    cells = {"P0": {}, "P1": {}, "P2": {}, "P3": {}}
    for name in ("fd8", "fd32", "f32a8"):
        if not valid[name]:
            cells["P0"][name] = "VOID"
            continue
        cells["P0"][name] = "HELD" if binding(window_rows(recs[name]))["peak_alloc"] <= ESTIMATE[name] else "FALSIFIED"
    for p, name, ok in (("P1", "fd8", ("loss_bwd",)), ("P2", "fd32", BACKWARD_KINDS), ("P3", "f32a8", MOE_KINDS)):
        cells[p][name] = ("HELD" if binding(window_rows(recs[name]))["kind"] in ok else "FALSIFIED") if valid[name] else "VOID"
    p4 = null_control(recs.get("fd8") or {}, recs.get("pre8") or {}, valid)
    p5, p6 = gnf4_594(recs.get("fd32") or {}, recs.get("pre32") or {}, valid, p4[0])
    verdicts = {p: worst(c.values()) for p, c in cells.items()}
    verdicts.update({"P4": p4[0], "P5": p5[0], "P6": p6[0]})
    r1, r1d = reopen_rule(recs, valid)
    r2, r2d = compact_rule(recs, valid)
    r3 = {n: lever(recs[n]) for n in ("fd8", "fd32") if valid[n]}
    report = {n: arm_report(recs[n]) for n in ORDER if valid[n]}
    deltas = {}
    for n in ("cd8", "cl8", "keep8", "ref8", "f32a8", "pre8"):
        if valid[n] and valid["fd8"]:
            deltas[f"{n}-fd8"] = report[n]["peak_alloc"] - report["fd8"]["peak_alloc"]
    if valid["pre32"] and valid["fd32"]:
        deltas["pre32-fd32"] = report["pre32"]["peak_alloc"] - report["fd32"]["peak_alloc"]
    licence = []
    for n, v in cells["P0"].items():
        if v == "FALSIFIED":
            licence.append(f"P0 {n}: the estimate under-prices this arm's peak; a fix to estimate_qlora_footprint may be proposed, "
                           "naming the missing item from the live set")
    licence.append({"REOPEN": "R1: a tile-local LoRA B accumulation registration may be proposed, citing this read",
                    "KEEP": "R1: the NO-GO on tile-local LoRA B accumulation stands, on the ground that the delta does not bind",
                    "UNTESTED": "R1: nothing changes; the NO-GO keeps its earlier ground"}[r1])
    licence.append({"PROPOSE": "R2: a registration of NF4_QLORA_COMPACT_DELTA=1 as the default (memory and speed) may be proposed",
                    "NO CHANGE": "R2: NF4_QLORA_COMPACT_DELTA stays opt-in",
                    "UNTESTED": "R2: nothing changes"}[r2])
    return {"schema": "tpeak-verdict/1", "arms_void": {n: w for n, w in voids.items() if w}, "verdicts": verdicts, "cells": cells,
            "P4": {"why": p4[1], **p4[2]}, "P5": {"why": p5[1], **p5[2]}, "P6": {"why": p6[1], **p6[2]},
            "R1": {"rule": r1, "arms": r1d}, "R2": {"rule": r2, **r2d}, "R3": r3, "report": report, "deltas": deltas,
            "licence": licence}


def load_run(run_dir):
    recs = {}
    for name in ORDER:
        p = Path(run_dir) / "receipts" / f"{name}.json"
        recs[name] = json.loads(p.read_text()) if p.exists() else None
    return recs


def main(argv):
    run_dir = Path(argv[1] if len(argv) > 1 else ".")
    doc = reduce_run(load_run(run_dir))
    (run_dir / "tpeak_verdict.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print("TPEAK " + json.dumps({"verdicts": doc["verdicts"], "R1": doc["R1"]["rule"], "R2": doc["R2"]["rule"],
                                 "void": sorted(doc["arms_void"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
