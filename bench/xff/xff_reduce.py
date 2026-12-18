#!/usr/bin/env python3
"""xff_reduce.py -- lane XFF's reducer (bench/xff/XFF-PREREG.md, #2275). Reads ``xff_bf16.json`` and ``xff_fp32.json``
(written by ``xff_box.py``) for one family from ``--dir`` and writes ``verdict.json``: P0 per router, P2, P4 and P5 as
HELD / FALSIFIED / UNTESTED / VOID, P1 and P3 REPORTED, the family's answer (P2, with P5 beside it), and every count by
layer, sequence and margin bin.

Lane XFR's reducer (``bench/xfr/xfr_reduce.py``) re-typed with these named substitutions only (XFF-PREREG.md, "The
reducer"): the family's layers, top-k, positions, row lengths, real tokens and model revision come from ``xff_family.py``;
the dispatch and micro-batch counts are derived from the layers; the handed-on weights dtype is the family's under both
routers; the records are ``xff_<variant>.json`` and carry the family block; P1 drops XMB's Qwen3 bytes, and P4 is this
registration's (``gap_f,4 <= 0.8 x gap_b,4``, UNTESTED under ``gap_b,4 < 1e-4``). Everything else is XFR's. Standard
library only. P2's rule and the margin bins are lane FRL's, by import (``bench/frl/frl_reduce.py``: ``p1``, ``margin_ulps``,
``_ulp_bin``, ``ULP_BINS``), unchanged.

    python xff_reduce.py --family olmoe|mixtral --dir DIR --out verdict.json
    python xff_reduce.py --self-test
"""
import argparse
import copy
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", "frl")):
    if os.path.exists(os.path.join(_p, "frl_reduce.py")) and _p not in sys.path:
        sys.path.insert(0, _p)
        break
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import frl_reduce as FRL  # noqa: E402  (P1's rule, margin_ulps and the bins, unchanged)
import xff_family as FAM  # noqa: E402  (the lane's family table)

VARIANTS = ("bf16", "fp32")
PASSES = {"G1a": 1, "G2": 2, "G4": 4, "G1b": 1}
EXACT_BF16_BAR = 0.01
TF32_OFF = {"allow_tf32": False, "float32_matmul_precision": "highest"}
LOGITS_DTYPE = {"bf16": "torch.bfloat16", "fp32": "torch.float32"}
P4_FACTOR = 0.8
P4_FLOOR = 1e-4
PINS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2",
        "gnf4_commit": "30adb1bfa76f95f9ce4a4c29734b8f36de907eca"}


def spec(family):
    """The family's registered numbers, as the reducer reads them."""
    r = FAM.FAMILIES[family]
    n = r["layers"]
    return {"family": family, "n": n, "k": r["top_k"], "positions": FAM.positions(family),
            "lengths": [list(x) for x in r["lengths"]], "real": r["real_tokens"], "D": FAM.decisions(family),
            "dispatches": {1: 0, 2: 2 * n * 2, 4: 2 * n * 1}, "micro_batches": {1: 0, 2: 2 * n * 4, 4: 2 * n * 4},
            "weights_dtype": r["weights_dtype"], "pins": {**PINS, "model_revision": r["revision"]},
            "block": FAM.expected_block(family)}


def calls_per_layer(g):
    return -(-4 // g)


def real_rows(fx):
    """{row: sequence} for every real token, from the micro-batches' widths and row lengths (right padding, rows in order)."""
    out, at = {}, 0
    for m, (wd, lens) in enumerate(zip(fx["widths"], fx["lengths"])):
        for r, n in enumerate(lens):
            for t in range(n):
                out[at + r * wd + t] = 2 * m + r
        at += len(lens) * wd
    return out


def _boundary(hexstr):
    b = bytes.fromhex(hexstr)
    v = struct.unpack(f"<{len(b) // 4}f", b)
    return list(zip(v[0::2], v[1::2]))


# --------------------------------------------------------------------------------------------------- binding --

def bind(rec, variant, S):
    """(void reasons, repeat failures, replay failures, P0) for one process's record."""
    void, rep, rpl = [], [], []
    N = S["n"]
    if rec is None:
        return [f"{variant}: the record is missing"], rep, rpl, "VOID"
    if rec.get("router") != variant:
        void.append(f"{variant}: the record says router {rec.get('router')!r}")
    if rec.get("family") != S["family"] or rec.get("family_block") != S["block"]:
        void.append(f"{variant}: the family block {rec.get('family')!r} {rec.get('family_block')} is not the registered "
                    f"{S['family']} row")
    if rec.get("smoke"):
        void.append(f"{variant}: a smoke rehearsal, never a reading")
    v = rec.get("versions") or {}
    for k, want in S["pins"].items():
        if v.get(k) != want:
            void.append(f"{variant}: off-pin: {k} is {v.get(k)!r}, registered {want!r}")
    if v.get("cc") != [12, 0] or "5090" not in str(v.get("gpu")):
        void.append(f"{variant}: card {v.get('gpu')!r} cc {v.get('cc')!r}, registered an RTX 5090 at [12, 0]")
    fx = rec.get("fixture") or {}
    if (fx.get("lengths") != S["lengths"] or [2 * w for w in (fx.get("widths") or [])] != S["positions"]
            or fx.get("positions") != S["positions"] or fx.get("real_tokens") != S["real"]):
        void.append(f"{variant}: the fixture's widths {fx.get('widths')}, lengths {fx.get('lengths')} and "
                    f"{fx.get('real_tokens')} real tokens are not the registered micro-batches")
    if rec.get("error"):
        void.append(f"{variant}: the process recorded {rec['error'].get('type')}: {rec['error'].get('message', '')[:200]}")
    probe = ((rec.get("frl_switch") or {}).get("probe") or {}).get("weights_dtype")
    if probe != S["weights_dtype"]:
        void.append(f"{variant}: the switch's probe read the stock weights as {probe!r}, not {S['weights_dtype']}")
    if rec.get("top_k") != S["k"]:
        void.append(f"{variant}: top-k is {rec.get('top_k')}, not {S['k']}")
    for key in ("n_layers", "n_fast", "n_offloaded"):
        if rec.get(key) != N:
            void.append(f"{variant}: {key} is {rec.get(key)}, not {N}")
    ck = rec.get("ckpt") or {}
    if ck.get("layers") != N or ck.get("mode") != "reentrant":
        void.append(f"{variant}: e4b's checkpoint on {ck.get('layers')} layer(s), mode {ck.get('mode')!r}")
    rc = rec.get("receipt") or {}
    if rc.get("tf32_at_start") != TF32_OFF or rc.get("tf32_at_receipt") != TF32_OFF:
        void.append(f"{variant}: TF32 not off at start and receipt ({rc.get('tf32_at_start')}, {rc.get('tf32_at_receipt')})")
    ev = rc.get("evidence") or []
    if len(ev) != N:
        void.append(f"{variant}: switch evidence for {len(ev)} layers")
    for e in ev:
        la = e.get("layer")
        if variant == "fp32":
            ok = (e.get("rebound") and (e.get("calls") or 0) > 0 and e.get("logits_dtypes") == ["torch.float32"]
                  and (e.get("logits") or 0) > 0 and e.get("bf16_exact", 1) / e["logits"] < EXACT_BF16_BAR
                  and e.get("weight_bits_equal") is True and e.get("weights_dtypes") == [S["weights_dtype"]])
            if not ok:
                void.append(f"fp32: layer {la}'s switch did not take ({json.dumps(e)[:200]})")
        elif e.get("rebound"):
            void.append(f"bf16: layer {la}'s gate is rebound")
    # ---- the warm-up and P0
    wu = rec.get("warmup") or {}
    err = wu.get("error")
    p0 = "HELD"
    if err is not None:
        typ = err.get("type")
        if typ == "LayerMajorDriftError":
            p0 = "FALSIFIED"
        else:
            p0 = "VOID"
            void.append(f"{variant}: the warm-up's g={err.get('moe_group')} call raised {typ}")
        return void, rep, rpl, p0
    calls = wu.get("calls") or []
    if [c.get("moe_group") for c in calls] != [1, 2, 4]:
        void.append(f"{variant}: the warm-up's calls are {[c.get('moe_group') for c in calls]}")
        return void, rep, rpl, "VOID"
    # ---- the passes
    ps = rec.get("passes") or {}
    for name, g in PASSES.items():
        p = ps.get(name)
        if p is None:
            void.append(f"{variant}: pass {name} is missing")
            continue
        c = p.get("counts") or {}
        n = calls_per_layer(g)
        if c.get("kept_calls") != [n] * N or c.get("recompute_calls") != [n] * N:
            void.append(f"{variant}: pass {name}'s gate calls are not {n} kept and {n} recomputed at every layer")
        if c.get("rows") != [sum(S["positions"])] * N:
            void.append(f"{variant}: pass {name}'s kept rows are not {sum(S['positions'])} at every layer")
        if p.get("xmb") != {"dispatches": S["dispatches"][g], "micro_batches": S["micro_batches"][g]}:
            void.append(f"{variant}: pass {name}'s XMB counters {p.get('xmb')}")
        if p.get("adapter_sha_at_start") != rec.get("adapter_sha_snapshot"):
            void.append(f"{variant}: pass {name} did not start from the snapshot")
        if name != "G1a":
            dl = p.get("diff_vs_G1a")
            if not isinstance(dl, list) or len(dl) != N:
                void.append(f"{variant}: pass {name} has no comparison with G1a")
            elif dl[0]["input"]:
                void.append(f"{variant}: pass {name}'s router input at layer 0 differs from G1a's ({len(dl[0]['input'])} rows)")
    if not void:
        for name in PASSES:
            if ps[name].get("logits_dtypes") != [LOGITS_DTYPE[variant]]:
                void.append(f"{variant}: pass {name}'s logits are {ps[name].get('logits_dtypes')}")
            if ps[name].get("weights_dtypes") != [S["weights_dtype"]]:
                void.append(f"{variant}: pass {name}'s handed-on weights are {ps[name].get('weights_dtypes')}")
        if len(ps["G1a"].get("boundary_hex") or []) != N:
            void.append(f"{variant}: G1a's boundary logits are missing")
    if void:
        return void, rep, rpl, p0
    # ---- repeats
    guard = {c["moe_group"]: c.get("guard") for c in calls}
    if ps["G1a"]["losses_hex"] != calls[0].get("losses_hex"):
        rep.append("G1a's losses do not repeat the warm-up's g = 1 losses")
    d1 = ps["G1b"]["diff_vs_G1a"]
    if any(x[k] for x in d1 for k in ("sets", "order", "logits", "weights", "input")) or ps["G1b"]["losses_hex"] != ps["G1a"]["losses_hex"]:
        rep.append("G1b does not repeat G1a")
    for name, g in (("G2", 2), ("G4", 4)):
        if not isinstance(guard.get(g), dict) or ps[name]["losses_hex"] != guard[g].get("grouped_hex"):
            rep.append(f"{name}'s losses do not repeat the warm-up's g = {g} grouped losses")
    # ---- the replay
    r = rec.get("replay") or {}
    try:
        if any(x[k] for x in r["R1"]["diff_vs_G1a"] for k in ("sets", "order", "logits", "weights")):
            rpl.append("R1 does not repeat G1a")
        if r["R2"]["hashes"][0] != ps["G2"]["hashes"][0] or r["R4"]["hashes"][0] != ps["G4"]["hashes"][0]:
            rpl.append("at layer 0, R2 or R4 does not repeat G2 or G4")
        for name in ("R2", "R4"):
            if len(r[name]["diff_vs_R1"]) != N:
                rpl.append(f"{name}'s comparison is not {N} layers")
    except (KeyError, IndexError, TypeError) as e:
        rpl.append(f"the replay record is incomplete ({type(e).__name__}: {e})")
    return void, rep, rpl, p0


# ---------------------------------------------------------------------------------------------------- counts --

def flips(diffs, real, key="sets"):
    """(total, by layer, by sequence) over real tokens."""
    by_layer, by_seq = [], {}
    for dl in diffs:
        rows = [i for i in dl[key] if i in real]
        by_layer.append(len(rows))
        for i in rows:
            by_seq[real[i]] = by_seq.get(real[i], 0) + 1
    return sum(by_layer), by_layer, {str(k): by_seq.get(k, 0) for k in sorted(set(real.values()))}


def margins(diffs, real, bnd):
    """Flips by G1a's margin bin (FRL's), and top-k-only flips (logits bytes equal)."""
    bins = {label: 0 for _e, label in FRL.ULP_BINS}
    topk_only = 0
    for la, dl in enumerate(diffs):
        lg = set(dl["logits"])
        for i in dl["sets"]:
            if i not in real:
                continue
            lk, lk1 = bnd[la][i]
            _m, u = FRL.margin_ulps(lk, lk1)
            bins[FRL._ulp_bin(u)] += 1             # unequal logits that tie in probability land above "0"
            topk_only += i not in lg
    return bins, topk_only


def ties(bnd, real):
    n = sum(1 for la in range(len(bnd)) for i in real if bnd[la][i][0] == bnd[la][i][1])
    return n, n / (len(bnd) * len(real))


def seeds(diffs, real):
    """Per sequence: the first layer whose router input differs on a real token, and whether the layer before changed that
    sequence's weights or sets on a real token (a router seed) or not (an expert seed)."""
    out = {}
    for s in sorted(set(real.values())):
        rows = {i for i, q in real.items() if q == s}
        first = next((la for la, dl in enumerate(diffs) if rows & set(dl["input"])), None)
        kind, order = None, None
        if first is not None:
            prev = diffs[first - 1] if first > 0 else None
            kind = "router" if prev and rows & (set(prev["weights"]) | set(prev["sets"])) else "expert"
            order = bool(prev and rows & set(prev.get("order", [])))      # a top-k order change there (REPORTED)
        out[str(s)] = {"first_layer": first, "kind": kind, "order_change_before": order}
    return out


def changed(diffs, real):
    return {k: [len([i for i in dl[k] if i in real]) for dl in diffs] for k in diffs[0]}


def per_mb(diff, real, fx):
    """G4 against G2: flips per micro-batch (over all layers)."""
    seq_to_mb = {2 * m + r: m for m in range(len(fx["widths"])) for r in range(len(fx["lengths"][m]))}
    out = [0] * len(fx["widths"])
    for dl in diff:
        for i in dl["sets"]:
            if i in real:
                out[seq_to_mb[real[i]]] += 1
    return out


def numbers(rec):
    real = real_rows(rec["fixture"])
    bnd = [_boundary(h) for h in rec["passes"]["G1a"]["boundary_hex"]]
    ps, rp = rec["passes"], rec.get("replay") or {}
    n_layers = len(bnd)
    out = {"real_tokens": len(real), "decisions": n_layers * len(real), "ties": dict(zip(("n", "share"), ties(bnd, real)))}
    for name in ("G2", "G4", "G1b"):
        dl = ps[name]["diff_vs_G1a"]
        tot, by_layer, by_seq = flips(dl, real)
        b, topk_only = margins(dl, real, bnd)
        out[name] = {"A": tot, "by_layer": by_layer, "by_sequence": by_seq, "by_margin": b, "topk_only": topk_only,
                     "changed_rows": changed(dl, real), "seeds": seeds(dl, real)}
    out["G4_vs_G2_by_micro_batch"] = per_mb(ps["G4"]["diff_vs_G2"], real, rec["fixture"])
    for name in ("R2", "R4"):
        if name in rp and "diff_vs_R1" in rp[name]:
            dl = rp[name]["diff_vs_R1"]
            tot, by_layer, by_seq = flips(dl, real)
            b, topk_only = margins(dl, real, bnd)
            out[name] = {"L": tot, "by_layer": by_layer, "by_sequence": by_seq, "by_margin": b, "topk_only": topk_only,
                         "changed_rows": changed(dl, real)}
    g = {c["moe_group"]: c.get("guard") for c in rec["warmup"]["calls"]}
    out["gap"] = {str(k): (g[k] or {}).get("max_rel_diff") for k in (2, 4)}
    out["guards"] = g
    return out


# ---------------------------------------------------------------------------------------------------- the rule --

def p4(gap_f4, gap_b4):
    """P4: HELD if the fp32 router's g = 4 gap is at most 0.8 of the bf16 router's on the same box; UNTESTED under the
    floor. (verdict, reason or None)."""
    if gap_b4 is None or gap_f4 is None:
        return "UNTESTED", "a gap is missing"
    if gap_b4 < P4_FLOOR:
        return "UNTESTED", f"gap_b,4 = {gap_b4!r} is under the floor {P4_FLOOR}"
    return ("HELD" if gap_f4 <= P4_FACTOR * gap_b4 else "FALSIFIED"), None


def reduce(recs, family):
    S = spec(family)
    res = {"family": family, "verdicts": {}, "reasons": {}, "numbers": {}, "binding": {}}
    b = {}
    for v in VARIANTS:
        void, rep, rpl, p0 = bind(recs.get(v), v, S)
        b[v] = {"void": void, "repeats": rep, "replay": rpl, "P0": p0}
        res["binding"][v] = b[v]
        res["verdicts"][f"P0_{v}"] = "VOID" if void else p0
    for v in VARIANTS:
        if not b[v]["void"] and b[v]["P0"] == "HELD":
            try:
                res["numbers"][v] = numbers(recs[v])
            except (KeyError, IndexError, TypeError, ValueError, struct.error) as e:
                b[v]["void"].append(f"{v}: the record cannot be counted ({type(e).__name__}: {e})")
                res["verdicts"][f"P0_{v}"] = "VOID"
    nb, nf = res["numbers"].get("bf16"), res["numbers"].get("fp32")

    def state(vs, need_replay=False):
        """VOID if a process does not bind, UNTESTED if P0 is not HELD or a repeat (or the replay) fails, else None."""
        for v in vs:
            if b[v]["void"]:
                return "VOID", b[v]["void"][:3]
            if need_replay and b[v]["replay"]:
                return "VOID", [f"{v}: {x}" for x in b[v]["replay"]]
        for v in vs:
            if b[v]["P0"] != "HELD":
                return "UNTESTED", [f"P0 under {v} is {b[v]['P0']}"]
            if b[v]["repeats"]:
                return "UNTESTED", [f"{v}: {x}" for x in b[v]["repeats"]]
        return None, []

    # P1 (REPORTED)
    s, why = state(["bf16"])
    res["verdicts"]["P1"] = "VOID" if s == "VOID" else "REPORTED"
    if nb:
        res["numbers"]["P1"] = {"A_b2": nb["G2"]["A"], "A_b4": nb["G4"]["A"], "D": nb["decisions"],
                                "A_b4_share": nb["G4"]["A"] / nb["decisions"], "gap_b": nb["gap"], "flagged": why}
    flagged = {v: b[v]["repeats"] for v in VARIANTS if b[v]["repeats"]}
    # P2
    s, why = state(VARIANTS)
    if s:
        res["verdicts"]["P2"], res["reasons"]["P2"] = s, why
    else:
        verdict, nums = FRL.p1(nf["G4"]["A"], nb["G4"]["A"])
        res["verdicts"]["P2"], res["numbers"]["P2"] = verdict, nums
        v2, n2 = FRL.p1(nf["G2"]["A"], nb["G2"]["A"])
        res["numbers"]["P2_g2"] = {"reading": v2, **n2}
        res["numbers"]["P2_by_sequence"] = {"bf16": nb["G4"]["by_sequence"], "fp32": nf["G4"]["by_sequence"]}
    # P3 (REPORTED): local flips, the tie shares, the replay's changed-weight rows
    p3 = {v: ("VOID" if (b[v]["void"] or b[v]["replay"] or v not in res["numbers"]) else "REPORTED") for v in VARIANTS}
    res["verdicts"]["P3"] = "REPORTED" if "REPORTED" in p3.values() else "VOID"
    res["numbers"]["P3"] = {v: ({**{k: res["numbers"][v][k]["L"] for k in ("R2", "R4")},
                                 "tie_share": res["numbers"][v]["ties"]["share"],
                                 "R4_changed_weight_rows": sum(res["numbers"][v]["R4"]["changed_rows"]["weights"])}
                                if p3[v] == "REPORTED" else "VOID") for v in VARIANTS}
    res["numbers"]["P3"]["flagged"] = flagged          # a repeat failure: P3 is reported with it flagged
    # P4
    s, why = state(VARIANTS)
    if s:
        res["verdicts"]["P4"], res["reasons"]["P4"] = s, why
    else:
        verdict, reason = p4(nf["gap"]["4"], nb["gap"]["4"])
        res["verdicts"]["P4"] = verdict
        if reason:
            res["reasons"]["P4"] = [reason]
        res["numbers"]["P4"] = {"gap_f4": nf["gap"]["4"], "gap_b4": nb["gap"]["4"], "factor": P4_FACTOR, "floor": P4_FLOOR,
                                "gap_f2": nf["gap"]["2"], "gap_b2": nb["gap"]["2"],
                                "ratio_f_b": (nf["gap"]["4"] / nb["gap"]["4"]) if nb["gap"]["4"] else None}
    # P5
    s, why = state(["fp32"], need_replay=True)
    if s:
        res["verdicts"]["P5"], res["reasons"]["P5"] = s, why
    else:
        counts = [nf["G2"]["A"], nf["G4"]["A"], nf["R2"]["L"], nf["R4"]["L"]]
        res["verdicts"]["P5"] = "HELD" if not any(counts) else "FALSIFIED"
        res["numbers"]["P5"] = dict(zip(("A_f2", "A_f4", "L_f2", "L_f4"), counts))
    res["answer"] = {"family": family, "P2": res["verdicts"]["P2"], "P5": res["verdicts"]["P5"], "P4": res["verdicts"]["P4"]}
    return res


def load_dir(d):
    out = {}
    for v in VARIANTS:
        p = os.path.join(d, f"xff_{v}.json")
        try:
            with open(p) as f:
                out[v] = json.load(f)
        except (OSError, ValueError):
            out[v] = None
    return out


# ------------------------------------------------------------------------------------------------- self-test --

def _diff(sets=(), logits=(), weights=(), inp=(), order=()):
    return {"sets": list(sets), "order": list(order), "logits": list(logits), "weights": list(weights), "input": list(inp)}


STOCK_HEX = [float(x).hex() for x in (1.5, 1.625, 1.875, 2.0)]
G2_HEX = [float(x).hex() for x in (1.5078125, 1.625, 1.875, 2.015625)]
G4_HEX = [float(x).hex() for x in (1.5, 1.6328125, 1.8671875, 2.0)]


def synthetic(family, variant, a2=0, a4=0, l2=0, l4=0, gap4=0.009, gap2=0.008):
    """A record that binds for ``family``, with ``a2`` / ``a4`` accumulated and ``l2`` / ``l4`` local flips spread over
    real rows."""
    S = spec(family)
    N = S["n"]
    fx = {"widths": [p // 2 for p in S["positions"]], "positions": S["positions"], "lengths": copy.deepcopy(S["lengths"]),
          "real_tokens": S["real"]}
    real = sorted(real_rows(fx))
    assert len(real) == S["real"]

    def spread(n):
        out = [[] for _ in range(N)]
        for j in range(n):
            out[1 + j % (N - 1)].append(real[(j // (N - 1)) % len(real)])
        return [_diff(sets=r, logits=r, weights=r) for r in out]

    def seeded(n):
        ds = spread(n)
        for la in range(2, N):
            ds[la]["input"] = list(real) if n else []
        return ds

    wd = S["weights_dtype"]
    ev = [{"layer": la, "rebound": True, "calls": 9, "logits": 1000, "bf16_exact": 0, "logits_dtypes": ["torch.float32"],
           "weights_dtypes": [wd], "weight_bits_equal": True} if variant == "fp32" else {"layer": la, "rebound": False}
          for la in range(N)]
    rows = sum(S["positions"])
    bnd = struct.pack(f"<{2 * rows}f", *([2.0, 2.0] * 3 + [2.0, 2.0 - 2.0 ** -7] + [2.0, 1.0] * (rows - 4))).hex()
    h = [{"logits": f"l{la}", "w": f"w{la}", "idx": f"i{la}"} for la in range(N)]

    def pas(g, losses, diff=None):
        p = {"moe_group": g, "losses_hex": losses, "xmb": {"dispatches": S["dispatches"][g],
             "micro_batches": S["micro_batches"][g]}, "adapter_sha_at_start": "snap", "hashes": h,
             "counts": {"kept_calls": [calls_per_layer(g)] * N, "recompute_calls": [calls_per_layer(g)] * N,
                        "rows": [rows] * N, "rows_expected": rows},
             "logits_dtypes": [LOGITS_DTYPE[variant]], "weights_dtypes": [wd]}
        if diff is not None:
            p["diff_vs_G1a"] = diff
        return p

    passes = {"G1a": {**pas(1, STOCK_HEX), "boundary_hex": [bnd] * N},
              "G2": pas(2, G2_HEX, seeded(a2)), "G4": {**pas(4, G4_HEX, seeded(a4)), "diff_vs_G2": [_diff()] * N},
              "G1b": pas(1, STOCK_HEX, [_diff()] * N)}
    return {"family": family, "family_block": dict(S["block"]), "router": variant, "smoke": False,
            "versions": {**S["pins"], "cc": [12, 0], "gpu": "NVIDIA GeForce RTX 5090"},
            "fixture": fx, "n_layers": N, "top_k": S["k"], "n_fast": N, "n_offloaded": N,
            "ckpt": {"layers": N, "mode": "reentrant"}, "adapter_sha_snapshot": "snap",
            "frl_switch": {"router": variant, "probe": {"weights_dtype": wd}},
            "receipt": {"tf32_at_start": TF32_OFF, "tf32_at_receipt": TF32_OFF, "evidence": ev},
            "warmup": {"error": None, "calls": [
                {"moe_group": 1, "losses_hex": STOCK_HEX, "guard": None},
                {"moe_group": 2, "losses_hex": G2_HEX, "guard": {"max_rel_diff": gap2, "stock_hex": STOCK_HEX,
                                                                 "grouped_hex": G2_HEX}},
                {"moe_group": 4, "losses_hex": G4_HEX, "guard": {"max_rel_diff": gap4, "stock_hex": STOCK_HEX,
                                                                 "grouped_hex": G4_HEX}}]},
            "passes": passes,
            "replay": {"R1": {"hashes": h, "diff_vs_G1a": [_diff()] * N},
                       "R2": {"hashes": h, "diff_vs_R1": spread(l2)}, "R4": {"hashes": h, "diff_vs_R1": spread(l4)}}}


def self_test():
    n = 0
    assert real_rows({"widths": [3, 2], "lengths": [[3, 1], [2, 0]]}) == {0: 0, 1: 0, 2: 0, 3: 1, 6: 2, 7: 2}
    so, sm = spec("olmoe"), spec("mixtral")
    assert (so["D"], so["dispatches"], so["micro_batches"]) == (12_976, {1: 0, 2: 64, 4: 32}, {1: 0, 2: 128, 4: 128})
    assert (sm["D"], sm["dispatches"], sm["micro_batches"]) == (27_552, {1: 0, 2: 128, 4: 64}, {1: 0, 2: 256, 4: 256})
    assert (so["weights_dtype"], sm["weights_dtype"]) == ("torch.bfloat16", "torch.float32") and (so["k"], sm["k"]) == (8, 2)
    assert p4(0.008, 0.01) == ("HELD", None) and p4(0.0081, 0.01)[0] == "FALSIFIED" and p4(1.0, 9.9e-5)[0] == "UNTESTED"
    assert p4(8e-5, 1e-4) == ("HELD", None) and p4(1.0, 1e-4)[0] == "FALSIFIED"          # the floor itself is tested
    n += 1
    for fam in ("olmoe", "mixtral"):
        def run(bb, ff):
            return reduce({"bf16": bb, "fp32": ff}, fam)

        def syn(v, **kw):
            return synthetic(fam, v, **kw)

        # P2 FALSIFIED (r = 0.8), P4 HELD (gap 0.006 <= 0.8 x 0.009), P5 FALSIFIED, everything binds
        r = run(syn("bf16", a2=900, a4=1000, l2=5, l4=6), syn("fp32", a2=700, a4=800, gap4=0.006))
        assert r["verdicts"] == {"P0_bf16": "HELD", "P0_fp32": "HELD", "P1": "REPORTED", "P2": "FALSIFIED",
                                 "P3": "REPORTED", "P4": "HELD", "P5": "FALSIFIED"}, (fam, r["verdicts"], r["binding"])
        assert r["numbers"]["P1"]["A_b4"] == 1000 and r["numbers"]["P1"]["D"] == spec(fam)["D"]
        assert r["numbers"]["P3"]["bf16"]["R4"] == 6 and r["numbers"]["P3"]["fp32"]["R2"] == 0
        assert r["numbers"]["P3"]["bf16"]["R4_changed_weight_rows"] == 6
        assert r["numbers"]["fp32"]["G4"]["seeds"]["0"] == {"first_layer": 2, "kind": "router", "order_change_before": False}
        assert r["numbers"]["bf16"]["ties"]["n"] == 3 * spec(fam)["n"]
        assert r["answer"] == {"family": fam, "P2": "FALSIFIED", "P5": "FALSIFIED", "P4": "HELD"}
        n += 1
        # P2 HELD (r = 0.1), P4 FALSIFIED (above 0.8 of the bf16 gap), P4 UNTESTED under the floor
        r = run(syn("bf16", a2=1000, a4=1000), syn("fp32", a2=90, a4=100, gap4=0.0073))
        assert (r["verdicts"]["P2"], r["verdicts"]["P4"]) == ("HELD", "FALSIFIED"), r["verdicts"]
        r = run(syn("bf16", a4=1000, gap4=9e-5), syn("fp32", a4=100, gap4=0.0))
        assert r["verdicts"]["P4"] == "UNTESTED" and r["verdicts"]["P2"] == "HELD", r["verdicts"]
        # P5 HELD: nothing flips under fp32
        r = run(syn("bf16", a2=500, a4=600), syn("fp32", gap4=0.0))
        assert (r["verdicts"]["P2"], r["verdicts"]["P5"], r["verdicts"]["P4"]) == ("HELD", "HELD", "HELD"), r["verdicts"]
        n += 1
        # the floor: A_b,4 < 200 -> P2 UNTESTED; a ratio near 0.5 -> UNTESTED
        assert run(syn("bf16", a2=150, a4=150), syn("fp32", a2=10, a4=10))["verdicts"]["P2"] == "UNTESTED"
        assert run(syn("bf16", a4=300), syn("fp32", a4=150))["verdicts"]["P2"] == "UNTESTED"
        n += 1
        # a repeat failure: G1b differs under fp32 -> P2, P4, P5 UNTESTED; P1 still reported
        f = syn("fp32", a4=800)
        f["passes"]["G1b"]["diff_vs_G1a"][1] = _diff(sets=[3])
        r = run(syn("bf16", a4=1000), f)
        assert [r["verdicts"][k] for k in ("P1", "P2", "P4", "P5")] == ["REPORTED", "UNTESTED", "UNTESTED", "UNTESTED"], r
        assert r["verdicts"]["P3"] == "REPORTED" and r["numbers"]["P3"]["flagged"] == {"fp32": ["G1b does not repeat G1a"]}
        f = syn("fp32", a4=800)
        f["passes"]["G1a"]["losses_hex"] = list(reversed(f["passes"]["G1a"]["losses_hex"]))
        f["passes"]["G1b"]["losses_hex"] = f["passes"]["G1a"]["losses_hex"]
        r = run(syn("bf16", a4=1000), f)
        assert r["verdicts"]["P2"] == "UNTESTED" and "warm-up's g = 1" in r["reasons"]["P2"][0], r["reasons"]
        f = syn("fp32", a4=800)
        f["passes"]["G4"]["losses_hex"] = list(reversed(f["passes"]["G4"]["losses_hex"]))
        assert run(syn("bf16", a4=1000), f)["verdicts"]["P2"] == "UNTESTED"
        n += 1
        # the replay does not bind -> P3 (fp32) and P5 VOID, P2 still read
        f = syn("fp32", a4=800)
        f["replay"]["R1"]["diff_vs_G1a"][1] = _diff(logits=[1])
        r = run(syn("bf16", a4=1000), f)
        assert (r["verdicts"]["P5"], r["verdicts"]["P2"]) == ("VOID", "FALSIFIED"), r["verdicts"]
        assert r["numbers"]["P3"]["fp32"] == "VOID" and r["numbers"]["P3"]["bf16"]["R4"] == 0
        f = syn("fp32", a4=800)
        f["replay"]["R4"]["hashes"] = [{"logits": "x", "w": "w0", "idx": "i0"}] + f["replay"]["R4"]["hashes"][1:]
        assert run(syn("bf16", a4=1000), f)["verdicts"]["P5"] == "VOID"
        n += 1
        # P0 FALSIFIED: the split refused under fp32
        f = syn("fp32")
        f["warmup"] = {"error": {"type": "LayerMajorDriftError", "moe_group": 4}, "calls": f["warmup"]["calls"][:2]}
        r = run(syn("bf16", a4=1000), f)
        assert (r["verdicts"]["P0_fp32"], r["verdicts"]["P2"], r["verdicts"]["P5"]) == ("FALSIFIED", "UNTESTED", "UNTESTED")
        n += 1
        # VOID: missing, off-pin, switch did not take, smoke, a rebound bf16 gate, fixture, family, weights dtype
        other = "mixtral" if fam == "olmoe" else "olmoe"
        wrong_w = "torch.float32" if fam == "olmoe" else "torch.bfloat16"
        for mutate in (lambda b, f: (None, f),
                       lambda b, f: (b, {**f, "versions": {**f["versions"], "transformers": "5.17.0"}}),
                       lambda b, f: (b, {**f, "versions": {**f["versions"], "model_revision": "0" * 40}}),
                       lambda b, f: (b, {**f, "receipt": {**f["receipt"], "evidence": [{**e, "bf16_exact": 20}
                                                                                       for e in f["receipt"]["evidence"]]}}),
                       lambda b, f: (b, {**f, "smoke": True}),
                       lambda b, f: ({**b, "receipt": {**b["receipt"], "evidence": [{**e, "rebound": True}
                                                                                    for e in b["receipt"]["evidence"]]}}, f),
                       lambda b, f: (b, {**f, "fixture": {**f["fixture"], "real_tokens": f["fixture"]["real_tokens"] - 1}}),
                       lambda b, f: (b, {**f, "family_block": {**f["family_block"], "top_k": 4}}),
                       lambda b, f: (b, {**f, "family": other}),
                       lambda b, f: ({**b, "frl_switch": {"router": "bf16", "probe": {"weights_dtype": wrong_w}}}, f),
                       lambda b, f: (b, {**f, "receipt": {**f["receipt"], "evidence": [{**e, "weights_dtypes": [wrong_w]}
                                                                                       for e in f["receipt"]["evidence"]]}}),
                       lambda b, f: (b, {**f, "versions": {**f["versions"], "cc": [8, 9]}}),
                       lambda b, f: (b, {**f, "versions": {**f["versions"], "gpu": "NVIDIA L40S"}}),
                       lambda b, f: (b, {**f, "receipt": {**f["receipt"], "tf32_at_receipt": {"allow_tf32": True,
                                                                         "float32_matmul_precision": "high"}}}),
                       lambda b, f: (b, {**f, "receipt": {**f["receipt"], "tf32_at_start": {"allow_tf32": True,
                                                                         "float32_matmul_precision": "highest"}}}),
                       lambda b, f: ({**b, "ckpt": {"layers": spec(fam)["n"], "mode": "nonreentrant"}}, f),
                       lambda b, f: (b, {**f, "ckpt": {"layers": spec(fam)["n"] - 1, "mode": "reentrant"}}),
                       lambda b, f: (b, {**f, "passes": {**f["passes"], "G4": {**f["passes"]["G4"], "counts": {
                           **f["passes"]["G4"]["counts"], "rows": [1] * spec(fam)["n"]}}}}),
                       lambda b, f: (b, {**f, "passes": {**f["passes"], "G2": {**f["passes"]["G2"], "counts": {
                           **f["passes"]["G2"]["counts"], "recompute_calls": [1] * spec(fam)["n"]}}}}),
                       lambda b, f: (b, {**f, "passes": {**f["passes"], "G4": {**f["passes"]["G4"], "counts": {
                           **f["passes"]["G4"]["counts"], "kept_calls": [2] * spec(fam)["n"]}}}}),
                       lambda b, f: (b, {**f, "passes": {**f["passes"], "G1b": {**f["passes"]["G1b"],
                                                                                "adapter_sha_at_start": "other"}}})):
            b0, f0 = mutate(syn("bf16", a4=1000), syn("fp32", a4=800))
            r = run(b0, f0)
            assert r["verdicts"]["P2"] == "VOID" and r["verdicts"]["P4"] == "VOID", (fam, r["verdicts"])
        f = syn("fp32", a4=800)
        f["passes"]["G4"]["diff_vs_G1a"][0]["input"] = [1]
        assert run(syn("bf16", a4=1000), f)["verdicts"]["P2"] == "VOID"
        f = syn("fp32", a4=800)
        f["passes"]["G2"]["xmb"] = {"dispatches": spec(fam)["dispatches"][2] - 1, "micro_batches": spec(fam)["micro_batches"][2]}
        assert run(syn("bf16", a4=1000), f)["verdicts"]["P5"] == "VOID"
        f = syn("fp32", a4=800)
        f["passes"]["G2"]["weights_dtypes"] = [wrong_w]
        assert run(syn("bf16", a4=1000), f)["verdicts"]["P2"] == "VOID"
        f = syn("fp32", a4=800)
        f["fixture"]["lengths"][0] = [f["fixture"]["lengths"][0][0], f["fixture"]["lengths"][0][1] - 1]
        assert run(syn("bf16", a4=1000), f)["verdicts"]["P2"] == "VOID"
        n += 1
        # margins: exact ties in "0", unequal logits within an ulp in "(0,1]", a wide margin in ">16"; top-k-only flips
        rec = syn("bf16", a4=0)
        rec["passes"]["G4"]["diff_vs_G1a"][1] = _diff(sets=[0, 3, 5], logits=[3, 5])
        r = run(rec, syn("fp32"))
        m = r["numbers"]["bf16"]["G4"]["by_margin"]
        assert (m["0"], m["(0,1]"], m[">16"], r["numbers"]["bf16"]["G4"]["topk_only"]) == (1, 1, 1, 1), m
        # an expert seed: input differs at layer 2 with no weights or sets changed at layer 1
        rec = syn("bf16")
        rec["passes"]["G4"]["diff_vs_G1a"][2] = _diff(inp=[0, 1])
        rec["passes"]["G4"]["diff_vs_G1a"][1] = _diff(order=[1])
        r = run(rec, syn("fp32"))
        assert r["numbers"]["bf16"]["G4"]["seeds"]["0"] == {"first_layer": 2, "kind": "expert", "order_change_before": True}
        n += 1
    # a record of one family read as the other's VOIDs
    r = reduce({"bf16": synthetic("olmoe", "bf16", a4=1000), "fp32": synthetic("olmoe", "fp32", a4=800)}, "mixtral")
    assert r["verdicts"]["P2"] == "VOID" and r["verdicts"]["P0_bf16"] == "VOID"
    n += 1
    assert copy.deepcopy(r) == r and json.loads(json.dumps(r)) is not None
    print(f"xff_reduce self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--family", choices=sorted(FAM.FAMILIES))
    p.add_argument("--dir")
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if not a.family or not a.dir or not a.out:
        p.error("--family, --dir and --out are required")
    res = reduce(load_dir(a.dir), a.family)
    staged = None
    try:
        staged = FAM.staged(a.dir)
    except ValueError as e:
        staged = f"unreadable: {e}"
    if staged is not None and staged != a.family:                # the run directory names another family: nothing binds
        for k in res["verdicts"]:
            res["verdicts"][k] = "VOID"
        res["reasons"]["family"] = [f"the run directory's {FAM.ENV_FILE} names {staged!r}, not {a.family!r}"]
        res["answer"] = {"family": a.family, "P2": "VOID", "P5": "VOID", "P4": "VOID"}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print("XFF_VERDICT " + json.dumps({"family": a.family, "verdicts": res["verdicts"], "answer": res["answer"]}), flush=True)
    for v in VARIANTS:
        for k in ("void", "repeats", "replay"):
            for x in res["binding"][v][k][:5]:
                print(f"  {v} {k}: {x}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
