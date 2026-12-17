#!/usr/bin/env python3
"""xfr_reduce.py -- lane XFR's reducer (bench/xfr/XFR-PREREG.md, #2255). Reads ``xfr_bf16.json`` and ``xfr_fp32.json`` (written
by ``xfr_box.py``) from ``--dir`` and writes ``verdict.json``: P0 per router, P2, P4 and P5 as HELD / FALSIFIED / UNTESTED /
VOID, P1 and P3 REPORTED, the lane's answer (P2, with P5 beside it), and every count by layer, sequence and margin bin.

Standard library only. P2's rule and the margin bins are lane FRL's, by import (``bench/frl/frl_reduce.py``: ``p1``,
``margin_ulps``, ``_ulp_bin``), unchanged.

    python xfr_reduce.py --dir DIR --out verdict.json
    python xfr_reduce.py --self-test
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
import frl_reduce as FRL  # noqa: E402  (P1's rule, margin_ulps and the bins, unchanged)

VARIANTS = ("bf16", "fp32")
N_LAYERS = 48
TOP_K = 8
POSITIONS = [114, 184, 332, 486]
REAL_TOKENS = 766
D = N_LAYERS * REAL_TOKENS                  # 36,768 decisions per pass
PASSES = {"G1a": 1, "G2": 2, "G4": 4, "G1b": 1}
GROUP_DISPATCHES = {1: 0, 2: 2 * N_LAYERS * 2, 4: 2 * N_LAYERS * 1}             # 0, 192, 96
GROUP_MICRO_BATCHES = {1: 0, 2: 2 * N_LAYERS * 4, 4: 2 * N_LAYERS * 4}          # 0, 384, 384
EXACT_BF16_BAR = 0.01
TF32_OFF = {"allow_tf32": False, "float32_matmul_precision": "highest"}
LOGITS_DTYPE = {"bf16": "torch.bfloat16", "fp32": "torch.float32"}
WEIGHTS_DTYPE = "torch.bfloat16"
P4_BAR = 7.5e-3
PINS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2",
        "gnf4_commit": "30adb1bfa76f95f9ce4a4c29734b8f36de907eca", "model_revision": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"}
# XMB's warm-up losses at g = 4 on its two RTX 5090 boxes (XFR-PREREG.md, "Context"): P4 is tested only if the bf16 process
# reproduces them byte for byte.
XMB_STOCK_HEX = ["0x1.937a120000000p+0", "0x1.a2ae2a0000000p+0", "0x1.dccdda0000000p+0", "0x1.04d90a0000000p+1"]
XMB_G4_HEX = ["0x1.96c3820000000p+0", "0x1.a227940000000p+0", "0x1.db43180000000p+0", "0x1.074e1c0000000p+1"]
XMB_G2_HEX = ["0x1.96d4360000000p+0", "0x1.a3fcb20000000p+0", "0x1.db43180000000p+0", "0x1.074e1c0000000p+1"]
XMB_GAP = 0.009420458309198486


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

def bind(rec, variant):
    """(void reasons, repeat failures, replay failures, P0) for one process's record."""
    void, rep, rpl = [], [], []
    if rec is None:
        return [f"{variant}: the record is missing"], rep, rpl, "VOID"
    if rec.get("router") != variant:
        void.append(f"{variant}: the record says router {rec.get('router')!r}")
    if rec.get("smoke"):
        void.append(f"{variant}: a smoke rehearsal, never a reading")
    v = rec.get("versions") or {}
    for k, want in PINS.items():
        if v.get(k) != want:
            void.append(f"{variant}: off-pin: {k} is {v.get(k)!r}, registered {want!r}")
    if v.get("cc") != [12, 0] or "5090" not in str(v.get("gpu")):
        void.append(f"{variant}: card {v.get('gpu')!r} cc {v.get('cc')!r}, registered an RTX 5090 at [12, 0]")
    fx = rec.get("fixture") or {}
    lens, wds = fx.get("lengths") or [], fx.get("widths") or []
    if ([2 * w for w in wds] != POSITIONS or [len(x) for x in lens] != [2] * len(POSITIONS)
            or sum(map(sum, lens)) != REAL_TOKENS or any(n > w for x, w in zip(lens, wds) for n in x)):
        void.append(f"{variant}: the fixture's widths {wds} and lengths {lens} are not the registered micro-batches")
    if rec.get("error"):
        void.append(f"{variant}: the process recorded {rec['error'].get('type')}: {rec['error'].get('message', '')[:200]}")
    probe = ((rec.get("frl_switch") or {}).get("probe") or {}).get("weights_dtype")
    if probe != WEIGHTS_DTYPE:
        void.append(f"{variant}: the switch's probe read the stock weights as {probe!r}, not {WEIGHTS_DTYPE}")
    if fx.get("positions") != POSITIONS or fx.get("real_tokens") != REAL_TOKENS:
        void.append(f"{variant}: fixture {fx.get('positions')} / {fx.get('real_tokens')} real, registered {POSITIONS} / "
                    f"{REAL_TOKENS}")
    if rec.get("top_k") != TOP_K:
        void.append(f"{variant}: top-k is {rec.get('top_k')}, not {TOP_K}")
    for key in ("n_layers", "n_fast", "n_offloaded"):
        if rec.get(key) != N_LAYERS:
            void.append(f"{variant}: {key} is {rec.get(key)}, not {N_LAYERS}")
    ck = rec.get("ckpt") or {}
    if ck.get("layers") != N_LAYERS or ck.get("mode") != "reentrant":
        void.append(f"{variant}: e4b's checkpoint on {ck.get('layers')} layer(s), mode {ck.get('mode')!r}")
    rc = rec.get("receipt") or {}
    if rc.get("tf32_at_start") != TF32_OFF or rc.get("tf32_at_receipt") != TF32_OFF:
        void.append(f"{variant}: TF32 not off at start and receipt ({rc.get('tf32_at_start')}, {rc.get('tf32_at_receipt')})")
    ev = rc.get("evidence") or []
    if len(ev) != N_LAYERS:
        void.append(f"{variant}: switch evidence for {len(ev)} layers")
    for e in ev:
        la = e.get("layer")
        if variant == "fp32":
            ok = (e.get("rebound") and (e.get("calls") or 0) > 0 and e.get("logits_dtypes") == ["torch.float32"]
                  and (e.get("logits") or 0) > 0 and e.get("bf16_exact", 1) / e["logits"] < EXACT_BF16_BAR
                  and e.get("weight_bits_equal") is True and e.get("weights_dtypes") == [WEIGHTS_DTYPE])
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
        if c.get("kept_calls") != [n] * N_LAYERS or c.get("recompute_calls") != [n] * N_LAYERS:
            void.append(f"{variant}: pass {name}'s gate calls are not {n} kept and {n} recomputed at every layer")
        if c.get("rows") != [sum(POSITIONS)] * N_LAYERS:
            void.append(f"{variant}: pass {name}'s kept rows are not {sum(POSITIONS)} at every layer")
        if p.get("xmb") != {"dispatches": GROUP_DISPATCHES[g], "micro_batches": GROUP_MICRO_BATCHES[g]}:
            void.append(f"{variant}: pass {name}'s XMB counters {p.get('xmb')}")
        if p.get("adapter_sha_at_start") != rec.get("adapter_sha_snapshot"):
            void.append(f"{variant}: pass {name} did not start from the snapshot")
        if name != "G1a":
            dl = p.get("diff_vs_G1a")
            if not isinstance(dl, list) or len(dl) != N_LAYERS:
                void.append(f"{variant}: pass {name} has no comparison with G1a")
            elif dl[0]["input"]:
                void.append(f"{variant}: pass {name}'s router input at layer 0 differs from G1a's ({len(dl[0]['input'])} rows)")
    if not void:
        for name in PASSES:
            if ps[name].get("logits_dtypes") != [LOGITS_DTYPE[variant]]:
                void.append(f"{variant}: pass {name}'s logits are {ps[name].get('logits_dtypes')}")
            if ps[name].get("weights_dtypes") != [WEIGHTS_DTYPE]:
                void.append(f"{variant}: pass {name}'s handed-on weights are {ps[name].get('weights_dtypes')}")
        if len(ps["G1a"].get("boundary_hex") or []) != N_LAYERS:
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
            if len(r[name]["diff_vs_R1"]) != N_LAYERS:
                rpl.append(f"{name}'s comparison is not {N_LAYERS} layers")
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
            order = bool(prev and rows & set(prev.get("order", [])))      # a top-8 order change there (REPORTED)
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
    out = {"real_tokens": len(real), "decisions": N_LAYERS * len(real), "ties": dict(zip(("n", "share"), ties(bnd, real)))}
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

def reduce(recs):
    res = {"verdicts": {}, "reasons": {}, "numbers": {}, "binding": {}}
    b = {}
    for v in VARIANTS:
        void, rep, rpl, p0 = bind(recs.get(v), v)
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
        res["numbers"]["P1"] = {"A_b2": nb["G2"]["A"], "A_b4": nb["G4"]["A"], "D": nb["decisions"], "gap_b": nb["gap"],
                                "xmb_bytes_reproduce": _xmb_reproduces(recs["bf16"]),
                                "xmb_g2_bytes_reproduce": _xmb_reproduces(recs["bf16"], 2), "flagged": why}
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
    # P3 (REPORTED)
    p3 = {v: ("VOID" if (b[v]["void"] or b[v]["replay"] or v not in res["numbers"]) else "REPORTED") for v in VARIANTS}
    res["verdicts"]["P3"] = "REPORTED" if "REPORTED" in p3.values() else "VOID"
    res["numbers"]["P3"] = {v: ({k: res["numbers"][v][k]["L"] for k in ("R2", "R4")} if p3[v] == "REPORTED" else "VOID")
                            for v in VARIANTS}
    # P4
    s, why = state(VARIANTS)
    if s:
        res["verdicts"]["P4"], res["reasons"]["P4"] = s, why
    elif not _xmb_reproduces(recs["bf16"]):
        res["verdicts"]["P4"], res["reasons"]["P4"] = "UNTESTED", ["the bf16 process does not reproduce XMB's g = 4 bytes"]
    else:
        gap = nf["gap"]["4"]
        res["verdicts"]["P4"] = "HELD" if gap <= P4_BAR else "FALSIFIED"
        res["numbers"]["P4"] = {"gap_f4": gap, "bar": P4_BAR, "gap_f2": nf["gap"]["2"], "gap_b4": nb["gap"]["4"],
                                "ratio_f_b": (gap / nb["gap"]["4"]) if nb["gap"]["4"] else None}
    # P5
    s, why = state(["fp32"], need_replay=True)
    if s:
        res["verdicts"]["P5"], res["reasons"]["P5"] = s, why
    else:
        counts = [nf["G2"]["A"], nf["G4"]["A"], nf["R2"]["L"], nf["R4"]["L"]]
        res["verdicts"]["P5"] = "HELD" if not any(counts) else "FALSIFIED"
        res["numbers"]["P5"] = dict(zip(("A_f2", "A_f4", "L_f2", "L_f4"), counts))
    res["answer"] = {"P2": res["verdicts"]["P2"], "P5": res["verdicts"]["P5"]}
    return res


def _xmb_reproduces(rec, g=4):
    try:
        gd = {c["moe_group"]: c["guard"] for c in rec["warmup"]["calls"]}[g]
        return gd["stock_hex"] == XMB_STOCK_HEX and gd["grouped_hex"] == (XMB_G4_HEX if g == 4 else XMB_G2_HEX)
    except (KeyError, TypeError):
        return False


def load_dir(d):
    out = {}
    for v in VARIANTS:
        p = os.path.join(d, f"xfr_{v}.json")
        try:
            with open(p) as f:
                out[v] = json.load(f)
        except (OSError, ValueError):
            out[v] = None
    return out


# ------------------------------------------------------------------------------------------------- self-test --

def _diff(sets=(), logits=(), weights=(), inp=(), order=()):
    return {"sets": list(sets), "order": list(order), "logits": list(logits), "weights": list(weights), "input": list(inp)}


def synthetic(variant, a2=0, a4=0, l2=0, l4=0, gap4=0.009420458309198486, xmb_bytes=True):
    """A record that binds, with ``a2`` / ``a4`` accumulated and ``l2`` / ``l4`` local flips spread over real rows."""
    fx = {"widths": [57, 92, 166, 243], "positions": POSITIONS,
          "lengths": [[57, 26], [83, 92], [166, 24], [75, 243]], "real_tokens": REAL_TOKENS}
    real = sorted(real_rows(fx))
    assert len(real) == REAL_TOKENS

    def spread(n):
        out = [[] for _ in range(N_LAYERS)]
        for j in range(n):
            out[1 + j % (N_LAYERS - 1)].append(real[(j // (N_LAYERS - 1)) % len(real)])
        return [_diff(sets=r, logits=r, weights=r) for r in out]

    def seeded(n):
        ds = spread(n)
        for la in range(2, N_LAYERS):
            ds[la]["input"] = list(real) if n else []
        return ds

    stock = XMB_STOCK_HEX if xmb_bytes else [float(1.5).hex()] * 4
    g4 = XMB_G4_HEX
    g2 = XMB_G2_HEX
    ev = [{"layer": la, "rebound": variant == "fp32", "calls": 9, "logits": 1000, "bf16_exact": 0,
           "logits_dtypes": ["torch.float32"], "weights_dtypes": [WEIGHTS_DTYPE], "weight_bits_equal": True}
          if variant == "fp32" else {"layer": la, "rebound": False} for la in range(N_LAYERS)]
    bnd = struct.pack(f"<{2 * sum(POSITIONS)}f", *([2.0, 2.0] * 3 + [2.0, 2.0 - 2.0 ** -7] + [2.0, 1.0] * (sum(POSITIONS) - 4))).hex()
    h = [{"logits": f"l{la}", "w": f"w{la}", "idx": f"i{la}"} for la in range(N_LAYERS)]

    def pas(g, losses, diff=None):
        p = {"moe_group": g, "losses_hex": losses, "xmb": {"dispatches": GROUP_DISPATCHES[g],
             "micro_batches": GROUP_MICRO_BATCHES[g]}, "adapter_sha_at_start": "snap", "hashes": h,
             "counts": {"kept_calls": [calls_per_layer(g)] * N_LAYERS, "recompute_calls": [calls_per_layer(g)] * N_LAYERS,
                        "rows": [sum(POSITIONS)] * N_LAYERS, "rows_expected": sum(POSITIONS)}}
        if diff is not None:
            p["diff_vs_G1a"] = diff
        p["logits_dtypes"], p["weights_dtypes"] = [LOGITS_DTYPE[variant]], [WEIGHTS_DTYPE]
        return p

    passes = {"G1a": {**pas(1, stock), "boundary_hex": [bnd] * N_LAYERS},
              "G2": pas(2, g2, seeded(a2)), "G4": {**pas(4, g4, seeded(a4)), "diff_vs_G2": [_diff()] * N_LAYERS},
              "G1b": pas(1, stock, [_diff()] * N_LAYERS)}
    gap2 = 0.009420458309198486
    return {"router": variant, "smoke": False, "versions": {**PINS, "cc": [12, 0], "gpu": "NVIDIA GeForce RTX 5090"},
            "fixture": fx, "n_layers": N_LAYERS, "top_k": TOP_K, "n_fast": N_LAYERS, "n_offloaded": N_LAYERS,
            "ckpt": {"layers": N_LAYERS, "mode": "reentrant"}, "adapter_sha_snapshot": "snap",
            "frl_switch": {"router": variant, "probe": {"weights_dtype": WEIGHTS_DTYPE}},
            "receipt": {"tf32_at_start": TF32_OFF, "tf32_at_receipt": TF32_OFF, "evidence": ev},
            "warmup": {"error": None, "calls": [
                {"moe_group": 1, "losses_hex": stock, "guard": None},
                {"moe_group": 2, "losses_hex": g2, "guard": {"max_rel_diff": gap2, "stock_hex": stock, "grouped_hex": g2}},
                {"moe_group": 4, "losses_hex": g4, "guard": {"max_rel_diff": gap4, "stock_hex": stock, "grouped_hex": g4}}]},
            "passes": passes,
            "replay": {"R1": {"hashes": h, "diff_vs_G1a": [_diff()] * N_LAYERS},
                       "R2": {"hashes": h, "diff_vs_R1": spread(l2)}, "R4": {"hashes": h, "diff_vs_R1": spread(l4)}}}


def self_test():
    n = 0

    def run(b, f):
        return reduce({"bf16": b, "fp32": f})

    assert real_rows({"widths": [3, 2], "lengths": [[3, 1], [2, 0]]}) == {0: 0, 1: 0, 2: 0, 3: 1, 6: 2, 7: 2}
    assert D == 36_768 and GROUP_DISPATCHES == {1: 0, 2: 192, 4: 96} and abs(0.8 * XMB_GAP - 0.0075365) < 1e-6
    n += 1
    # P2 FALSIFIED (r = 0.8), P4 HELD, P5 FALSIFIED, everything binds
    r = run(synthetic("bf16", a2=900, a4=1000, l2=5, l4=6), synthetic("fp32", a2=700, a4=800, gap4=0.006))
    assert r["verdicts"] == {"P0_bf16": "HELD", "P0_fp32": "HELD", "P1": "REPORTED", "P2": "FALSIFIED", "P3": "REPORTED",
                             "P4": "HELD", "P5": "FALSIFIED"}, r["verdicts"]
    assert r["numbers"]["P1"]["A_b4"] == 1000 and r["numbers"]["P1"]["xmb_bytes_reproduce"] is True
    assert r["numbers"]["P3"] == {"bf16": {"R2": 5, "R4": 6}, "fp32": {"R2": 0, "R4": 0}}
    assert r["numbers"]["fp32"]["G4"]["seeds"]["0"] == {"first_layer": 2, "kind": "router", "order_change_before": False}
    assert r["numbers"]["bf16"]["ties"]["n"] == 3 * N_LAYERS
    n += 1
    # P2 HELD (r = 0.1), P4 FALSIFIED (gap above the bar)
    r = run(synthetic("bf16", a2=1000, a4=1000), synthetic("fp32", a2=90, a4=100, gap4=0.008))
    assert (r["verdicts"]["P2"], r["verdicts"]["P4"]) == ("HELD", "FALSIFIED"), r["verdicts"]
    n += 1
    # P5 HELD: nothing flips under fp32; P2 HELD (r = 0)
    r = run(synthetic("bf16", a2=500, a4=600), synthetic("fp32", gap4=0.0))
    assert (r["verdicts"]["P2"], r["verdicts"]["P5"], r["verdicts"]["P4"]) == ("HELD", "HELD", "HELD"), r["verdicts"]
    assert r["numbers"]["fp32"]["G4"]["seeds"]["0"] == {"first_layer": None, "kind": None, "order_change_before": None}
    n += 1
    # the floor: A_b,4 < 200 -> P2 UNTESTED; ratio near 0.5 with few counts -> UNTESTED
    r = run(synthetic("bf16", a2=150, a4=150), synthetic("fp32", a2=10, a4=10))
    assert r["verdicts"]["P2"] == "UNTESTED", r["verdicts"]
    r = run(synthetic("bf16", a4=300), synthetic("fp32", a4=150))
    assert r["verdicts"]["P2"] == "UNTESTED", r["numbers"]["P2"]
    n += 1
    # P4 UNTESTED when XMB's bytes do not reproduce under bf16
    r = run(synthetic("bf16", a4=1000, xmb_bytes=False), synthetic("fp32", a4=800, gap4=0.001))
    assert r["verdicts"]["P4"] == "UNTESTED" and r["verdicts"]["P2"] != "UNTESTED", r["verdicts"]
    n += 1
    # a repeat failure: G1b differs under fp32 -> P2, P4, P5 UNTESTED; P1 still reported
    f = synthetic("fp32", a4=800)
    f["passes"]["G1b"]["diff_vs_G1a"][5] = _diff(sets=[3])
    r = run(synthetic("bf16", a4=1000), f)
    assert [r["verdicts"][k] for k in ("P1", "P2", "P4", "P5")] == ["REPORTED", "UNTESTED", "UNTESTED", "UNTESTED"], r
    f = synthetic("fp32", a4=800)
    f["passes"]["G4"]["losses_hex"] = list(reversed(f["passes"]["G4"]["losses_hex"]))
    assert run(synthetic("bf16", a4=1000), f)["verdicts"]["P2"] == "UNTESTED"
    n += 1
    # the replay does not bind -> P3 and P5 VOID, P2 still read
    f = synthetic("fp32", a4=800)
    f["replay"]["R1"]["diff_vs_G1a"][7] = _diff(logits=[1])
    r = run(synthetic("bf16", a4=1000), f)
    assert (r["verdicts"]["P5"], r["verdicts"]["P2"]) == ("VOID", "FALSIFIED"), r["verdicts"]
    assert r["numbers"]["P3"]["fp32"] == "VOID" and r["numbers"]["P3"]["bf16"] == {"R2": 0, "R4": 0}
    f["passes"]["G1b"]["diff_vs_G1a"][5] = _diff(sets=[3])                 # a repeat failure too: the replay's VOID wins
    assert run(synthetic("bf16", a4=1000), f)["verdicts"]["P5"] == "VOID"
    f = synthetic("fp32", a4=800)
    f["replay"]["R4"]["hashes"] = [{"logits": "x", "w": "w0", "idx": "i0"}] + f["replay"]["R4"]["hashes"][1:]
    assert run(synthetic("bf16", a4=1000), f)["verdicts"]["P5"] == "VOID"
    n += 1
    # P0 FALSIFIED: the split refused under fp32
    f = synthetic("fp32")
    f["warmup"] = {"error": {"type": "LayerMajorDriftError", "moe_group": 4}, "calls": f["warmup"]["calls"][:2]}
    r = run(synthetic("bf16", a4=1000), f)
    assert (r["verdicts"]["P0_fp32"], r["verdicts"]["P2"], r["verdicts"]["P5"]) == ("FALSIFIED", "UNTESTED", "UNTESTED")
    n += 1
    # VOID: a missing record, off-pin, a switch that did not take, a smoke run, a rebound bf16 gate, layer-0 input
    for mutate in (lambda b, f: (None, f),
                   lambda b, f: (b, {**f, "versions": {**f["versions"], "transformers": "5.17.0"}}),
                   lambda b, f: (b, {**f, "receipt": {**f["receipt"], "evidence": [{**e, "bf16_exact": 20}
                                                                                   for e in f["receipt"]["evidence"]]}}),
                   lambda b, f: (b, {**f, "smoke": True}),
                   lambda b, f: ({**b, "receipt": {**b["receipt"], "evidence": [{**e, "rebound": True}
                                                                                for e in b["receipt"]["evidence"]]}}, f),
                   lambda b, f: (b, {**f, "fixture": {**f["fixture"], "real_tokens": 765}})):
        b0, f0 = mutate(synthetic("bf16", a4=1000), synthetic("fp32", a4=800))
        r = run(b0, f0)
        assert r["verdicts"]["P2"] == "VOID" and r["verdicts"]["P4"] == "VOID", r["verdicts"]
    f = synthetic("fp32", a4=800)
    f["passes"]["G4"]["diff_vs_G1a"][0]["input"] = [1]
    assert run(synthetic("bf16", a4=1000), f)["verdicts"]["P2"] == "VOID"
    f = synthetic("fp32", a4=800)
    f["passes"]["G2"]["xmb"] = {"dispatches": 191, "micro_batches": 384}
    assert run(synthetic("bf16", a4=1000), f)["verdicts"]["P5"] == "VOID"
    n += 1
    # margins: exact ties land in bin "0", unequal logits with a zero ulp margin in "(0,1]"; top-k-only flips
    rec = synthetic("bf16", a4=0)
    rec["passes"]["G4"]["diff_vs_G1a"][3] = _diff(sets=[0, 3, 5], logits=[3, 5])
    r = run(rec, synthetic("fp32"))
    assert r["numbers"]["bf16"]["G4"]["by_margin"]["0"] == 1 and r["numbers"]["bf16"]["G4"]["by_margin"]["(0,1]"] == 1
    assert r["numbers"]["bf16"]["G4"]["by_margin"][">16"] == 1 and r["numbers"]["bf16"]["G4"]["topk_only"] == 1
    n += 1
    # an expert seed: input differs at layer 4 with no weights or sets changed at layer 3
    rec = synthetic("bf16")
    rec["passes"]["G4"]["diff_vs_G1a"][4] = _diff(inp=[0, 1])
    rec["passes"]["G4"]["diff_vs_G1a"][3] = _diff(order=[1])
    r = run(rec, synthetic("fp32"))
    assert r["numbers"]["bf16"]["G4"]["seeds"]["0"] == {"first_layer": 4, "kind": "expert", "order_change_before": True}
    # P0 FALSIFIED in a process that does not bind reads VOID; a fixture whose lengths do not add up VOIDs
    f = synthetic("fp32", a4=800)
    f["versions"]["transformers"] = "5.17.0"
    f["warmup"] = {"error": {"type": "LayerMajorDriftError", "moe_group": 4}, "calls": []}
    assert run(synthetic("bf16", a4=1000), f)["verdicts"]["P0_fp32"] == "VOID"
    f = synthetic("fp32", a4=800)
    f["fixture"]["lengths"][0] = [57, 25]
    assert run(synthetic("bf16", a4=1000), f)["verdicts"]["P2"] == "VOID"
    f = synthetic("fp32", a4=800)
    f["passes"]["G2"]["weights_dtypes"] = ["torch.float32"]
    assert run(synthetic("bf16", a4=1000), f)["verdicts"]["P2"] == "VOID"
    n += 1
    n += 1
    assert copy.deepcopy(r) == r and json.loads(json.dumps(r)) is not None
    print(f"xfr_reduce self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dir")
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if not a.dir or not a.out:
        p.error("--dir and --out are required")
    res = reduce(load_dir(a.dir))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print("XFR_VERDICT " + json.dumps({"verdicts": res["verdicts"], "answer": res["answer"]}), flush=True)
    for v in VARIANTS:
        for k in ("void", "repeats", "replay"):
            for x in res["binding"][v][k][:5]:
                print(f"  {v} {k}: {x}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
