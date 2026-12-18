#!/usr/bin/env python3
"""rdh_reduce.py -- lane RDH's reducer (bench/rdh/RDH-PREREG.md, "The rule"; #2278). Reads the eight segment records
``seg1.json`` .. ``seg8.json`` and the four release-proof files the runner wrote, and writes ``verdict.json``:
the reading (VALID or VOID, with every reason), the ten self-pairs, the cross-release ratios S_X,h with each one's
Direction and Band, and the REPORTING terms.

    python rdh_reduce.py --dir DIR --out verdict.json --new-version 0.59.0 --new-wheel-sha256 HEX [--rehearsal]
    python rdh_reduce.py --self-test

``--rehearsal`` is the kit's CPU rehearsal (a tiny model, stand-in kernels, one code tree for both releases): it reads
the layer count from the records and skips the pins and the proofs. Never a reading.
"""
import argparse
import json
import os
import statistics
import sys

OLD_VERSION = "0.58.1"
OLD_WHEEL_SHA256 = "325fd8727b8191c8e53e45d0bc322720a090d2c5a780fa2f34e7681a9760000a"
GNF4_VERSION = "0.51.0"
GNF4_WHEEL_SHA256 = "1bf4906dea6e577e60afb434a9431f9750a8ed47e920c9f0e48471b732586d8d"
PINS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2"}
N_LAYERS = 48
SEGMENTS = ("A", "N", "N", "A", "N", "A", "A", "N")
HALVES = {1: (1, 2, 3, 4), 2: (5, 6, 7, 8)}
#: the ten self-pairs: (arm, later segment, earlier segment)
SELF_PAIRS = [("A", 4, 1), ("A", 7, 6)] + [(x, a, b) for x in "BCDE" for a, b in ((3, 2), (8, 5))]
STEPS, WARM, TIMED, PRES = 14, 2, 12, 4
ARMS_N = ("B", "C", "D", "E")
ROWS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
SELF_LO, SELF_HI = 0.97, 1.03
SAME_LO, SAME_HI = 0.97, 1.03
BANDS = {"B": (0.97, 1.03), "C": (1.281, 1.469), "D": (1.374, 1.836), "E": (1.048, 1.297)}
#: RPX's within-release readings (bench/rpx/RESULTS-rpx.md, draw a), REPORTING
RPX = {"B/C": 1.4252, "B/D": 1.7708, "B/E": 1.2399, "C/D": 1.2383}


def order(release, s):
    if release == "A":
        return ["A"] * PRES
    return [ARMS_N[i] for i in ROWS[s % 4]]


def binding(arm, L):
    """The registered plan and dispatch counts of one presentation of an N arm, at L MoE layers and accumulation 4."""
    rpr = {"B": (8 * L, 0, 0, 0), "E": (4 * L, 4 * L, 4 * L, 1), "C": (2 * L, 0, 0, 0), "D": (L, L, L, 1)}[arm]
    want = dict(zip(("built", "recorded", "reused", "checks"), rpr)) | {"fresh": 0, "shape_fallback": 0, "mismatches": 0}
    xmb = {"dispatches": 2 * L, "micro_batches": 8 * L} if arm in "CD" else {"dispatches": 0, "micro_batches": 0}
    return want, xmb


def median(xs):
    return statistics.median(xs) if xs else None


def load(d):
    segs, missing = {}, []
    for k in range(1, 9):
        p = os.path.join(d, f"seg{k}.json")
        try:
            with open(p) as f:
                segs[k] = json.load(f)
        except Exception as e:
            missing.append(f"seg{k}.json: {type(e).__name__}")
    return segs, missing


def check_proofs(d, new_version, new_sha):
    """The four proof files: two releases, before and after the segments, two distributions each."""
    reasons = []
    want = {"A": {"experts4bit-qlora": (OLD_VERSION, OLD_WHEEL_SHA256), "grouped-nf4-gemm": (GNF4_VERSION, GNF4_WHEEL_SHA256)},
            "N": {"experts4bit-qlora": (new_version, new_sha), "grouped-nf4-gemm": (GNF4_VERSION, GNF4_WHEEL_SHA256)}}
    for rel in "AN":
        for when in ("pre", "post"):
            p = os.path.join(d, f"release_proof_{rel}_{when}.jsonl")
            try:
                rows = [json.loads(x) for x in open(p) if x.strip()]
            except Exception as e:
                reasons.append(f"{os.path.basename(p)}: {type(e).__name__}")
                continue
            got = {r.get("dist"): r for r in rows}
            if len(rows) != 2 or set(got) != set(want[rel]):
                reasons.append(f"{os.path.basename(p)}: {len(rows)} lines for {sorted(got)}")
                continue
            for dist, (ver, sha) in want[rel].items():
                r = got[dist]
                if r.get("version") != ver or r.get("sha256") != sha or r.get("record_equal") is not True \
                        or r.get("pycache_fresh") is not True:
                    reasons.append(f"{os.path.basename(p)}: {dist} proof {r.get('version')} {str(r.get('sha256'))[:12]} "
                                   f"record_equal={r.get('record_equal')} pycache_fresh={r.get('pycache_fresh')}")
    return reasons


def void_reasons(segs, missing, new_version, rehearsal):
    reasons = list(missing)
    if missing:
        return reasons, None
    L = segs[1].get("n_fast") if rehearsal else N_LAYERS
    stack = None
    qkv = None
    snaps = {}
    for k in range(1, 9):
        s = segs[k]
        rel = SEGMENTS[k - 1]
        tag = f"seg{k}"
        if s.get("release") != rel or s.get("segment") != k:
            reasons.append(f"{tag}: release {s.get('release')} segment {s.get('segment')}, registered {rel}")
            continue
        if s.get("error"):
            reasons.append(f"{tag}: raised {s['error']}")
            continue
        v = s.get("versions", {})
        if not rehearsal:
            want_v = OLD_VERSION if rel == "A" else new_version
            if v.get("e4b") != want_v or v.get("e4b_dist") != want_v:
                reasons.append(f"{tag}: e4b {v.get('e4b')}/{v.get('e4b_dist')}, registered {want_v}")
            pre = (v.get("prefix") or "").rstrip("/") + "/"
            if not str(v.get("e4b_file") or "").startswith(pre) or not pre.rstrip("/").endswith(f"venv-{rel}"):
                reasons.append(f"{tag}: e4b imported from {v.get('e4b_file')}, not venv-{rel}")
            if v.get("gnf4") != GNF4_VERSION:
                reasons.append(f"{tag}: grouped-nf4-gemm {v.get('gnf4')}")
            for kk, want in PINS.items():
                if v.get(kk) != want:
                    reasons.append(f"{tag}: {kk} {v.get(kk)}, pinned {want}")
        st = tuple(v.get(x) for x in ("gnf4", "torch", "transformers", "bitsandbytes"))
        if stack is None:
            stack = st
        elif st != stack:
            reasons.append(f"{tag}: stack {st} differs from seg1's {stack}")
        if s.get("n_fast") != L or s.get("n_offloaded") != L or (s.get("ckpt") or {}).get("layers") != L:
            reasons.append(f"{tag}: n_fast {s.get('n_fast')}, offloaded {s.get('n_offloaded')}, "
                           f"checkpointed {(s.get('ckpt') or {}).get('layers')}; registered {L}")
        q = (s.get("qkv") or {}).get("fused")
        if qkv is None:
            qkv = q
        elif q != qkv:
            reasons.append(f"{tag}: {q} fused attention modules, seg1 {qkv}")
        snaps.setdefault(rel, set()).add(s.get("adapter_sha_snapshot"))
        sp = s.get("speed") or {}
        steps = sp.get("steps") or []
        if len(steps) != STEPS:
            reasons.append(f"{tag}: {len(steps)} steps, registered {STEPS}")
            continue
        first = True
        for st_ in steps:
            prs = st_.get("presentations") or []
            want_order = order(rel, st_["step"])
            if [p.get("arm") for p in prs] != want_order or [p.get("position") for p in prs] != [1, 2, 3, 4]:
                reasons.append(f"{tag} step {st_['step']}: order {[p.get('arm') for p in prs]}, registered {want_order}")
                break
            for p in prs:
                want_st = 2 * L if first else 2 * L - 1
                first = False
                if p.get("stagings") != want_st:
                    reasons.append(f"{tag} step {st_['step']} pos {p['position']}: {p.get('stagings')} stagings, "
                                   f"registered {want_st}")
                if rel == "N":
                    wr, wx = binding(p["arm"], L)
                    gr = {kk: (p.get("rpr") or {}).get(kk) for kk in wr}
                    gx = {kk: (p.get("xmb") or {}).get(kk) for kk in wx}
                    if gr != wr or gx != wx:
                        reasons.append(f"{tag} step {st_['step']} {p['arm']}: plans {gr} dispatches {gx}, "
                                       f"registered {wr} {wx}")
        if rel == "N":
            s0 = {p["arm"]: p.get("losses_hex") for p in steps[0]["presentations"]}
            if s0.get("B") != s0.get("E") or s0.get("C") != s0.get("D"):
                reasons.append(f"{tag}: step 0's losses differ between B and E, or C and D")
    for rel, hs in snaps.items():
        if len(hs) != 1:
            reasons.append(f"release {rel}: {len(hs)} different adapter snapshots")
    return reasons, L


def walls(seg, arm, timed=True, positions=None):
    out = []
    for st in (seg.get("speed") or {}).get("steps") or []:
        if timed and st["step"] < WARM:
            continue
        for p in st["presentations"]:
            if p.get("arm") == arm and (positions is None or p.get("position") in positions):
                out.append(p["wall_s"])
    return out


def paired(segs, ks, num, den):
    """median over the N steps of segments ks of num(s) / den(s), each pair from one step"""
    r = []
    for k in ks:
        for st in segs[k]["speed"]["steps"]:
            if st["step"] < WARM:
                continue
            w = {p["arm"]: p["wall_s"] for p in st["presentations"]}
            r.append(w[num] / w[den])
    return median(r)


def direction(vals):
    if all(SAME_LO <= v <= SAME_HI for v in vals):
        return "SAME"
    if all(v > SAME_HI for v in vals):
        return "FASTER"
    if all(v < SAME_LO for v in vals):
        return "SLOWER"
    return "INCONCLUSIVE"


def band(vals, lo, hi):
    if all(lo <= v <= hi for v in vals):
        return "IN_BAND"
    if all(v > hi for v in vals):
        return "ABOVE"
    if all(v < lo for v in vals):
        return "BELOW"
    return "SPLIT"


def speed(segs):
    out = {"segment_medians": {}, "self_pairs": [], "M": {}, "S": {}}
    for k in range(1, 9):
        rel = SEGMENTS[k - 1]
        out["segment_medians"][str(k)] = {a: median(walls(segs[k], a)) for a in (("A",) if rel == "A" else ARMS_N)}
    for arm, later, earlier in SELF_PAIRS:
        r = out["segment_medians"][str(later)][arm] / out["segment_medians"][str(earlier)][arm]
        out["self_pairs"].append({"arm": arm, "segments": [later, earlier], "ratio": r,
                                  "inside": SELF_LO <= r <= SELF_HI})
    for h, ks in HALVES.items():
        for arm in "ABCDE":
            rel = "A" if arm == "A" else "N"
            pool = [w for k in ks if SEGMENTS[k - 1] == rel for w in walls(segs[k], arm)]
            out["M"].setdefault(arm, {})[str(h)] = median(pool)
        for arm in "BCDE":
            out["S"].setdefault(arm, {})[str(h)] = out["M"]["A"][str(h)] / out["M"][arm][str(h)]
    out["self_pairs_inside"] = all(p["inside"] for p in out["self_pairs"])
    return out


def reporting(segs, sp):
    rep = {"within_release": {}, "S_B_position1": {}, "peak": {}, "heldout": {}, "step0": {}, "segments": {}}
    for h, ks in [(str(h), ks) for h, ks in HALVES.items()] + [("both", tuple(range(1, 9)))]:   # str keys: sort_keys
        nks = [k for k in ks if SEGMENTS[k - 1] == "N"]
        aks = [k for k in ks if SEGMENTS[k - 1] == "A"]
        rep["within_release"][h] = {f"{a}/{b}": paired(segs, nks, a, b) for a, b in (("B", "C"), ("B", "D"),
                                                                                      ("B", "E"), ("C", "D"))}
        ma = median([w for k in aks for w in walls(segs[k], "A", positions=(1,))])
        mb = median([w for k in nks for w in walls(segs[k], "B", positions=(1,))])
        rep["S_B_position1"][h] = ma / mb if ma and mb else None
    rep["within_release"]["rpx"] = RPX
    for arm in "ABCDE":
        rel = "A" if arm == "A" else "N"
        ps = [p for k in range(1, 9) if SEGMENTS[k - 1] == rel for st in segs[k]["speed"]["steps"] if st["step"] >= WARM
              for p in st["presentations"] if p["arm"] == arm]
        rep["peak"][arm] = {"max": max(p["peak_alloc"] for p in ps),
                            "max_without_stash": max(p["peak_alloc"] - p.get("stash_bytes", 0) for p in ps)}
    rep["peak"]["B_minus_A_MiB"] = (rep["peak"]["B"]["max"] - rep["peak"]["A"]["max"]) / 2 ** 20
    rep["peak"]["B_minus_A_without_stash_MiB"] = (rep["peak"]["B"]["max_without_stash"]
                                                  - rep["peak"]["A"]["max_without_stash"]) / 2 ** 20
    for k in range(1, 9):
        s = segs[k]
        rep["heldout"][str(k)] = s.get("heldout")
        g = [c.get("guard") for c in (s.get("warmup") or {}).get("calls", []) if c.get("arm") == "C"]
        rep["segments"][str(k)] = {"release": SEGMENTS[k - 1], "load_s": s.get("load_s"), "h2d": s.get("h2d"),
                              "hybrid_train_imported": s.get("hybrid_train_imported"),
                              "qkv_fused": (s.get("qkv") or {}).get("fused"),
                              "adapter_sha_snapshot": s.get("adapter_sha_snapshot"),
                              "xmb_guard_max_rel_diff": (g[0] or {}).get("max_rel_diff") if g and g[0] else None}
    a0 = segs[1]["speed"]["steps"][0]["presentations"][0]["losses_hex"]
    n0 = {p["arm"]: p["losses_hex"] for p in segs[2]["speed"]["steps"][0]["presentations"]}
    rep["step0"] = {"A_equals_B": a0 == n0["B"], "C_equals_B": n0["C"] == n0["B"]}
    rep["snapshot_equal_across_releases"] = segs[1].get("adapter_sha_snapshot") == segs[2].get("adapter_sha_snapshot")
    return rep


def reduce(segs, missing, new_version, rehearsal=False, proof_reasons=()):
    v = {"lane": "RDH", "rehearsal": bool(rehearsal), "new_version": new_version, "verdict": None, "reasons": []}
    reasons, L = void_reasons(segs, missing, new_version, rehearsal)
    reasons += list(proof_reasons)
    v["n_layers"] = L
    if reasons:
        v["verdict"], v["reasons"] = "VOID", reasons
        return v
    v["verdict"] = "VALID"
    sp = speed(segs)
    v["speed"] = sp
    v["reporting"] = reporting(segs, sp)
    q = {}
    for i, arm in enumerate("BCDE", 1):
        vals = [sp["S"][arm]["1"], sp["S"][arm]["2"]]
        if not sp["self_pairs_inside"]:
            q[f"Q{i}"] = {"arm": arm, "S": vals, "direction": "UNTESTED (self-pairs)", "band": "UNTESTED (self-pairs)"}
        else:
            q[f"Q{i}"] = {"arm": arm, "S": vals, "direction": direction(vals), "band": band(vals, *BANDS[arm]),
                          "band_range": list(BANDS[arm])}
    v["Q"] = q
    return v


# ---------------------------------------------------------------------------------------------------------------------
def _fake(walls_of, L=2, release_versions=("0.58.1", "0.59.0")):
    """Synthetic segment records for the self-test: walls_of(seg, arm, step, pos) -> seconds."""
    segs = {}
    for k in range(1, 9):
        rel = SEGMENTS[k - 1]
        steps, first = [], True
        for s in range(STEPS):
            prs = []
            for pos, arm in enumerate(order(rel, s)):
                p = {"position": pos + 1, "arm": arm, "wall_s": walls_of(k, arm, s, pos + 1),
                     "losses_hex": ["0x1p+0"] * 4 if arm in "ABE" else ["0x1.1p+0"] * 4,
                     "stagings": 2 * L if first else 2 * L - 1, "peak_alloc": 100 + (10 if arm in "CD" else 0),
                     "stash_bytes": 0}
                first = False
                if rel == "N":
                    wr, wx = binding(arm, L)
                    p["rpr"], p["xmb"] = dict(wr), dict(wx)
                prs.append(p)
            steps.append({"step": s, "presentations": prs})
        segs[k] = {"segment": k, "release": rel, "error": None, "n_fast": L, "n_offloaded": L, "ckpt": {"layers": L},
                   "qkv": {"fused": 0}, "adapter_sha_snapshot": "x", "speed": {"steps": steps}, "heldout": 1.0,
                   "warmup": {"calls": []},
                   "versions": {"e4b": release_versions[rel == "N"], "gnf4": "0.51.0", "torch": "t",
                                "transformers": "x", "bitsandbytes": "b"}}
    return segs


def self_test():
    n = 0
    base = {"A": 3.0, "B": 3.0, "C": 3.0 / 1.4, "D": 3.0 / 1.6, "E": 3.0 / 1.2}
    segs = _fake(lambda k, a, s, p: base[a])
    v = reduce(segs, [], "0.59.0", rehearsal=True)
    assert v["verdict"] == "VALID", v["reasons"]
    assert v["Q"]["Q1"]["direction"] == "SAME" and v["Q"]["Q1"]["band"] == "IN_BAND"
    assert v["Q"]["Q2"]["direction"] == "FASTER" and v["Q"]["Q2"]["band"] == "IN_BAND"
    assert v["Q"]["Q3"]["band"] == "IN_BAND" and v["Q"]["Q4"]["band"] == "IN_BAND"
    assert abs(v["reporting"]["within_release"]["both"]["B/C"] - 1.4) < 1e-9
    n += 1
    # linear drift in time over the run: the order cancels it in each half's S_B (B at 1.00 x A's code)
    t = {k: k for k in range(1, 9)}
    v = reduce(_fake(lambda k, a, s, p: base[a] * (1 + 0.004 * (t[k] + s / STEPS))), [], "0.59.0", rehearsal=True)
    assert v["verdict"] == "VALID" and v["Q"]["Q1"]["direction"] == "SAME", v["Q"]["Q1"]
    n += 1
    # B 5 % slower than A everywhere: SLOWER, BELOW
    v = reduce(_fake(lambda k, a, s, p: base[a] * (1.05 if a == "B" else 1.0)), [], "0.59.0", rehearsal=True)
    assert v["Q"]["Q1"]["direction"] == "SLOWER" and v["Q"]["Q1"]["band"] == "BELOW", v["Q"]["Q1"]
    n += 1
    # one A segment 5 % slow: the self-pair fails, every Q UNTESTED
    v = reduce(_fake(lambda k, a, s, p: base[a] * (1.05 if k == 7 else 1.0)), [], "0.59.0", rehearsal=True)
    assert not v["speed"]["self_pairs_inside"] and v["Q"]["Q2"]["direction"] == "UNTESTED (self-pairs)"
    n += 1
    # VOID terms: a missing segment, a raise, a wrong binding, a wrong order, stagings, B/E step-0 bits, snapshot
    v = reduce({k: s for k, s in segs.items() if k != 5}, ["seg5.json: FileNotFoundError"], "0.59.0", rehearsal=True)
    assert v["verdict"] == "VOID"
    for mut in ("error", "binding", "order", "stagings", "step0", "snap", "qkv", "nfast"):
        s2 = _fake(lambda k, a, s, p: base[a])
        if mut == "error":
            s2[3]["error"] = {"type": "OutOfMemoryError"}
        elif mut == "binding":
            s2[2]["speed"]["steps"][5]["presentations"][1]["rpr"]["reused"] -= 1
        elif mut == "order":
            pr = s2[8]["speed"]["steps"][3]["presentations"]
            pr[0]["arm"], pr[1]["arm"] = pr[1]["arm"], pr[0]["arm"]
        elif mut == "stagings":
            s2[4]["speed"]["steps"][7]["presentations"][2]["stagings"] = 4
        elif mut == "step0":
            [p for p in s2[5]["speed"]["steps"][0]["presentations"] if p["arm"] == "E"][0]["losses_hex"] = ["0x0p+0"] * 4
        elif mut == "snap":
            s2[6]["adapter_sha_snapshot"] = "y"
        elif mut == "qkv":
            s2[7]["qkv"]["fused"] = 1
        elif mut == "nfast":
            s2[1]["n_fast"] = 1
        assert reduce(s2, [], "0.59.0", rehearsal=True)["verdict"] == "VOID", mut
    n += 1
    # the reading's own pins: versions and venv prefixes are checked outside a rehearsal
    v = reduce(segs, [], "0.59.0", rehearsal=False)
    assert v["verdict"] == "VOID" and any("venv-A" in r for r in v["reasons"])
    n += 1
    assert direction([1.02, 1.04]) == "INCONCLUSIVE" and band([1.2, 1.3], 1.281, 1.469) == "SPLIT"
    assert band([1.5, 1.6], 1.281, 1.469) == "ABOVE" and direction([0.96, 0.95]) == "SLOWER"
    n += 1
    assert SELF_PAIRS[:2] == [("A", 4, 1), ("A", 7, 6)] and len(SELF_PAIRS) == 10
    assert binding("B", 48) == ({"built": 384, "recorded": 0, "reused": 0, "checks": 0, "fresh": 0, "shape_fallback": 0,
                                 "mismatches": 0}, {"dispatches": 0, "micro_batches": 0})
    assert binding("D", 48)[0]["reused"] == 48 and binding("C", 48)[1] == {"dispatches": 96, "micro_batches": 384}
    assert binding("E", 48)[0]["built"] == 192
    n += 1
    # main() on a VALID reading writes a verdict.json that parses back (sort_keys over every dict's keys)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        for k, s in _fake(lambda k, a, s, p: base[a]).items():
            with open(os.path.join(d, f"seg{k}.json"), "w") as f:
                json.dump(s, f)
        out = os.path.join(d, "verdict.json")
        assert main(["--dir", d, "--out", out, "--new-version", "0.59.0", "--rehearsal"]) == 0
        with open(out) as f:
            back = json.load(f)
        assert back["verdict"] == "VALID" and back["Q"]["Q1"]["direction"] == "SAME" and back["speed"]["S"]["B"]["1"] == 1.0
    n += 1
    print(f"rdh_reduce self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dir")
    p.add_argument("--out")
    p.add_argument("--new-version")
    p.add_argument("--new-wheel-sha256", default=None)
    p.add_argument("--rehearsal", action="store_true", help="the kit's CPU rehearsal: never a reading")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    segs, missing = load(a.dir)
    proofs = [] if a.rehearsal else check_proofs(a.dir, a.new_version, a.new_wheel_sha256)
    v = reduce(segs, missing, a.new_version, a.rehearsal, proofs)
    with open(a.out, "w") as f:
        json.dump(v, f, indent=1, sort_keys=True)
    print("RDH_VERDICT " + json.dumps({"verdict": v["verdict"], "reasons": v["reasons"][:5], "Q": v.get("Q"),
                                       "self_pairs_inside": (v.get("speed") or {}).get("self_pairs_inside")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
