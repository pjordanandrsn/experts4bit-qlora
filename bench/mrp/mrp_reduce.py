#!/usr/bin/env python3
"""mrp_reduce.py -- lane MRP's reducer (bench/mrp/MRP-PREREG.md, "The rule" and "Predictions"; #2314). Reads
``setup.json``, ``validation.json``, ``timed.json``, ``profile.json``, ``host.json`` and ``versions.json`` (written by
``mrp_box.py``) and ``premise.json`` (written by ``mrp_run.sh``) from ``--dir``, and writes ``verdict.json``.

In the registered order:

1. **Out of memory decides first.** REFUSED_MEMORY for an out-of-memory error at a staged arm's enable or in its
   request, in a case and block where every stock request before it ran without one (at least one stock request of
   that case and block is recorded before it: the box stops at the first, so every one recorded ran without one);
   VOID for one in a stock request, and for one anywhere else.
2. **VOID**, the whole reading (STRICT): a pin or the premise; a binding check of section 4 or 5 (every request's,
   before and after it); any other raise in the validation or the timed rounds; a request's staging counters (in
   ``stock``, no stage; in a staged arm ``staged = gathered = calls`` for a timed request or ``vcalls`` for a
   validation, ``copies = 4 x staged``, every stand-down 0, ``early`` equal to ``staged`` in ``early`` and 0 in
   ``serial``), except a staged timed request whose counters are wrong AND whose first token or last-logits sha256
   also differs from its stock validation's, which is scored under P1 instead; fewer than 12 rounds of a case (a round
   counts when its six requests ran in the registered order, in a registered case).
3. Otherwise **VALID**, and the questions are read: Q1 and Q2 (D0, cases A and B), Q1d and Q2d (D1), P1 (identity), P3
   (memory). P1d and everything under ``reporting`` are REPORTING. HARNESS_ERROR is the launcher's (no verdict file).

Every gate fails closed: a missing, None or empty input reads VOID (the reading) or UNTESTED (a question), never a
pass; ``--self-test`` removes each gate's evidence in turn.

    python mrp_reduce.py --dir DIR --out verdict.json
    python mrp_reduce.py --self-test
"""
import argparse
import copy
import json
import math
import os
import statistics
import sys

# ---- the registration's numbers (mrp_box.py holds the same; the kit test asserts that the two agree)
SEED = 12192026
N_LAYERS, N_EXPERTS, N_HOT, N_DRAM, TOP_K = 48, 128, 96, 32, 8
ARMS = ("stock", "serial", "early")
STAGED = ("serial", "early")
BLOCKS = ("D0", "D1")
DIET = {"D0": False, "D1": True}
ROWS = (("stock", "serial", "early"), ("stock", "early", "serial"), ("serial", "stock", "early"),
        ("serial", "early", "stock"), ("early", "stock", "serial"), ("early", "serial", "stock"))
ROUNDS = 12
CASE_ORDER = ("A", "B", "C", "D", "E")
CASES = {"A": {"tokens": 2048, "chunks": [2048], "text": 0}, "B": {"tokens": 2048, "chunks": [2048], "text": 1},
         "C": {"tokens": 512, "chunks": [512], "text": 0}, "D": {"tokens": 4096, "chunks": [4096], "text": 0},
         "E": {"tokens": 2305, "chunks": [2048, 257], "text": 0}}
DECODE_STEPS = 3
SCORED = ("A", "B")                                       # the cases Q1 and Q2 read
Q1_BAND, Q1_BAR = (0.98, 1.02), 1.05                      # Q1 (and Q1d): serial / early
Q2_BAND, Q2_BAR = (0.95, 1.05), 1.10                      # Q2 (and Q2d): stock / serial
SLOWER = 0.98
MEM_BAR = 16 * 2 ** 20                                    # P3: 16,777,216 B
PREMISE_PASSED = 58
PINS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "gnf4": "0.52.0",
        "gnf4_commit": "5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d",
        "model_revision": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"}
ENV = {"HF_HUB_DISABLE_XET": "1", "TOKENIZERS_PARALLELISM": "false", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
       "PYTORCH_CUDA_ALLOC_CONF": None, "OMP_NUM_THREADS": None, "MKL_NUM_THREADS": None}
FILES = ("setup", "validation", "timed", "profile", "host", "versions", "premise")
REQUIRED = ("setup", "validation", "timed", "versions", "premise")     # profile and host are REPORTING
PAIRS = (("stock", "serial"), ("serial", "early"), ("stock", "early"))
MAX_REASONS = 60


def block_order(r):
    return ("D0", "D1") if (r + r // 6) % 2 == 0 else ("D1", "D0")


def arm_order(r):
    return ROWS[r % 6]


def schedule():
    return [(r, b, p, a) for r in range(ROUNDS) for b in block_order(r) for p, a in enumerate(arm_order(r))]


VAL_ORDER = [(c, b, a) for c in CASE_ORDER for b in BLOCKS for a in ARMS]


# ---- small helpers
def _load(d):
    def read(name):
        p = os.path.join(d, f"{name}.json")
        if not os.path.exists(p):
            return None
        try:
            with open(p) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None
    return {k: read(k) for k in FILES}


def _is_sha(x):
    return isinstance(x, str) and len(x) == 40 and all(c in "0123456789abcdef" for c in x)


def _pos(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def _count(x):
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def _ver(s):
    try:
        return tuple(int(p) for p in str(s).split("+")[0].split(".")[:3])
    except (TypeError, ValueError):
        return None


def med(xs):
    return statistics.median(xs)


def _requests(rec):
    rs = (rec or {}).get("requests")
    return rs if isinstance(rs, list) else []


# ---- 1. out of memory
def oom_decision(recs):
    """``(verdict, why)`` for the first out-of-memory stop the box recorded in the validation or the timed rounds, or
    None. Amendment 1 (A1.1): one in the profiled pass ends that pass and decides nothing (it is reported)."""
    for phase in ("validation", "timed"):
        e = (recs.get(phase) or {}).get("error")
        if not (isinstance(e, dict) and e.get("oom")):
            continue
        arm, case, block, at = e.get("arm"), e.get("case"), e.get("block"), e.get("at")
        where = f"the {phase}'s {case}/{block}/{arm} ({at}, round {e.get('round')})"
        if arm == "stock":
            return "VOID", f"an out-of-memory error ({e.get('oom')}) in a stock request: {where}"
        if arm in STAGED and at in ("enable", "request"):
            before = [q for p in ("validation", "timed") for q in _requests(recs.get(p))
                      if q.get("arm") == "stock" and q.get("case") == case and q.get("block") == block
                      and not q.get("error")]
            if before:
                return "REFUSED_MEMORY", (f"an out-of-memory error ({e.get('oom')}) at {where}; {len(before)} stock "
                                          f"request(s) of {case}/{block} ran before it without one")
            return "VOID", f"an out-of-memory error at {where}, with no stock request of {case}/{block} before it"
        return "VOID", f"an out-of-memory error outside an arm's enable or request: {where}"
    return None


# ---- 2. the VOID terms
def pin_reasons(setup, versions, premise):
    r = []
    v = versions if isinstance(versions, dict) else {}
    for k, want in PINS.items():
        if v.get(k) != want:
            r.append(f"off-pin: {k} is {v.get(k)!r}, registered {want!r}")
    if not (_is_sha(v.get("e4b_commit")) and v.get("e4b_commit") == v.get("e4b_sha_env")):
        r.append(f"the installed e4b {v.get('e4b_commit')!r} is not the run's E4B_SHA {v.get('e4b_sha_env')!r}")
    hub = _ver(v.get("huggingface_hub"))
    if hub is None or not ((0, 23) <= hub[:2] and hub[0] < 2):
        r.append(f"off-pin: huggingface_hub is {v.get('huggingface_hub')!r}, registered >=0.23,<2")
    fa = _ver(v.get("fastapi"))
    if fa is None or fa[:2] < (0, 110):
        r.append(f"off-pin: fastapi is {v.get('fastapi')!r}, registered >=0.110")
    env = (setup or {}).get("env")
    if not isinstance(env, dict):
        r.append("the box's environment was not recorded")
    else:
        for k, want in ENV.items():
            if env.get(k, "<absent>") != want:
                r.append(f"the environment: {k} is {env.get(k, '<absent>')!r}, registered "
                         f"{'unset' if want is None else repr(want)}")
    p = premise if isinstance(premise, dict) else {}
    if not (p.get("passed") == PREMISE_PASSED and p.get("skipped") == 0 and p.get("rc") == 0):
        r.append(f"the premise: {p or 'no record'}, registered {PREMISE_PASSED} passed, none skipped")
    return r


def binding4_reasons(setup):
    r = []
    s = setup if isinstance(setup, dict) else {}
    if s.get("error"):
        e = s["error"]
        r.append(f"the setup raised at {e.get('at')}: {e.get('type')}: {str(e.get('message'))[:200]}")
    if s.get("device") != "cuda":
        r.append(f"the run's device is {s.get('device')!r}: h_gu_p is not on the card")
    if s.get("smoke") is not False:
        r.append(f"smoke {s.get('smoke')!r}: the rehearsal's lengths, never a reading")
    if s.get("cases") != CASES:
        r.append(f"the cases {s.get('cases')!r} are not the registered ones")
    prompts = s.get("prompts") if isinstance(s.get("prompts"), dict) else {}
    for c in CASE_ORDER:
        if (prompts.get(c) or {}).get("tokens") != CASES[c]["tokens"]:
            r.append(f"case {c}'s prompt has {(prompts.get(c) or {}).get('tokens')!r} tokens, not {CASES[c]['tokens']}")
    pl = s.get("placement") if isinstance(s.get("placement"), dict) else {}
    if pl.get("seed") != SEED:
        r.append(f"the placement's seed is {pl.get('seed')!r}, not {SEED}")
    if pl.get("enabled") != N_LAYERS or pl.get("targets") != N_LAYERS:
        r.append(f"enable_hybrid_tier returned {pl.get('enabled')!r} over {pl.get('targets')!r} target modules, not "
                 f"{N_LAYERS}")
    tiers = pl.get("tiers") if isinstance(pl.get("tiers"), list) else []
    if len(tiers) != N_LAYERS:
        r.append(f"{len(tiers)} tiers recorded, not {N_LAYERS}")
    for i, t in enumerate(tiers):
        t = t if isinstance(t, dict) else {}
        bad = []
        if t.get("hot") != N_HOT or t.get("dram") != N_DRAM or t.get("cover") is not True:
            bad.append(f"{t.get('hot')} hot / {t.get('dram')} DRAM, cover {t.get('cover')}")
        if not str(t.get("h_gu_p", "")).startswith("cuda"):
            bad.append(f"h_gu_p on {t.get('h_gu_p')!r}")
        if t.get("d_gu_p") != "cpu":
            bad.append(f"d_gu_p on {t.get('d_gu_p')!r}")
        if t.get("gptoss") is not False or t.get("amort") is not False or t.get("prefetch") is not False:
            bad.append(f"gpt-oss {t.get('gptoss')}, amortization {t.get('amort')}, prefetch {t.get('prefetch')}")
        if t.get("nvme") != 0:
            bad.append(f"{t.get('nvme')} NVMe experts")
        if bad:
            r.append(f"layer {i}: " + "; ".join(bad))
    return r


def binding5(q, n=N_LAYERS):
    """Section 5's binding checks of one request, before and after it."""
    arm, block = q.get("arm"), q.get("block")
    b, a, sw = q.get("before"), q.get("after"), q.get("switch")
    if not (isinstance(b, dict) and isinstance(a, dict) and isinstance(sw, dict)) or block not in DIET \
            or arm not in ARMS:
        return ["its binding facts are missing"]
    out = []
    if b.get("tiers") != n or b.get("diet") != n:
        out.append(f"dispatch_diet is the block's on {b.get('diet')} of {b.get('tiers')} tiers")
    if b.get("gpu_only") != n:
        out.append(f"_gpu_only is True on {b.get('gpu_only')} tiers")
    if arm == "stock":
        if not _count(sw.get("disabled")) or b.get("cold_early") != 0 or b.get("stages") != 0:
            out.append(f"after the disable: {b.get('cold_early')} tiers hold _cold_early, {b.get('stages')} stages")
    else:
        en = sw.get("enable") if isinstance(sw.get("enable"), dict) else {}
        if en.get("layers") != n or en.get("stages") != 1 or en.get("mode") != arm:
            out.append(f"enable_dram_staging returned {en.get('layers')} layers, {en.get('stages')} stages, mode "
                       f"{en.get('mode')!r}")
        if not _count(en.get("device_bytes")):
            out.append("the stage's device_bytes is not recorded")
        if b.get("stages") != 1 or b.get("allocated") != 1:
            out.append(f"after the enable: {b.get('stages')} stages, {b.get('allocated')} allocated")
    if DIET[block]:
        if a.get("held") != n:
            out.append(f"D1: {a.get('held')} of {n} tiers hold (chunk length, {TOP_K}, device) for every chunk")
    elif a.get("gained") != 0:
        out.append(f"D0: {a.get('gained')} tiers' _row_index caches gained a key")
    return out


def calls_of(v, chunks):
    """``(calls, vcalls)`` from a validation's own routing: the (layer, prefill chunk) calls with at least one
    DRAM-routed row, and the same over the prefill and decode calls. None when the routing is not complete."""
    fw = (v.get("routing") or {}).get("forwards") if isinstance(v, dict) else None
    if not isinstance(fw, list) or not fw:
        return None
    pre = [f for f in fw if isinstance(f, dict) and f.get("phase") == "prefill"]
    dec = [f for f in fw if isinstance(f, dict) and f.get("phase") == "decode"]
    if len(pre) != len(chunks) or len(dec) != DECODE_STEPS or len(fw) != len(pre) + len(dec):
        return None
    for f in fw:
        d = f.get("dram")
        if not (isinstance(d, list) and len(d) == N_LAYERS and all(_count(x) for x in d)):
            return None
    calls = sum(1 for f in pre for d in f["dram"] if d >= 1)
    return calls, calls + sum(1 for f in dec for d in f["dram"] if d >= 1)


def counters_ok(arm, st, n):
    """A request's staging counters against the registration (``n``: its calls or vcalls)."""
    if not isinstance(st, dict) or arm not in ARMS:
        return False
    if arm == "stock":
        return st.get("stages") == 0
    sk = st.get("skipped")
    if not _count(n) or not isinstance(sk, dict) or not sk or not all(_count(x) for x in sk.values()):
        return False
    return (st.get("staged") == n and st.get("gathered") == n and st.get("copies") == 4 * n
            and all(x == 0 for x in sk.values()) and st.get("early") == (n if arm == "early" else 0))


def val_index(validation):
    return {(q.get("case"), q.get("block"), q.get("arm")): q for q in _requests(validation)}


def validation_reasons(validation):
    rs = _requests(validation)
    got = [(q.get("case"), q.get("block"), q.get("arm")) for q in rs]
    if got != VAL_ORDER:
        return [f"the validation ran {len(rs)} requests, not the registered {len(VAL_ORDER)} in order"]
    out = []
    for q in rs:
        tag = f"validation {q['case']}/{q['block']}/{q['arm']}"
        out += [f"{tag}: {x}" for x in binding5(q)]
        if not (isinstance(q.get("logits"), list) and len(q["logits"]) == DECODE_STEPS + 1
                and isinstance(q.get("tokens"), list) and len(q["tokens"]) == DECODE_STEPS + 1
                and isinstance((q.get("routing") or {}).get("sha256"), str)):
            out.append(f"{tag}: its logits, tokens or routing are not recorded")
        c = calls_of(q, CASES[q["case"]]["chunks"])
        if c is None:
            out.append(f"{tag}: its routing is not complete (no calls/vcalls)")
        elif not counters_ok(q["arm"], q.get("staging"), c[1]):
            out.append(f"{tag}: staging counters {q.get('staging')}, vcalls {c[1]}")
    return out


def rounds_complete(timed):
    """``{case: {round: [requests]}}`` for the rounds whose six requests ran in the registered order."""
    want = {r: [(b, p, a) for rr, b, p, a in schedule() if rr == r] for r in range(ROUNDS)}
    seen = {c: {} for c in CASE_ORDER}
    for q in _requests(timed):
        c, r = q.get("case"), q.get("round")
        if c in seen and isinstance(r, int) and 0 <= r < ROUNDS:
            seen[c].setdefault(r, []).append(q)
    out = {c: {} for c in CASE_ORDER}
    for c, by in seen.items():
        for r, qs in by.items():
            if [(q.get("block"), q.get("position"), q.get("arm")) for q in qs] == want[r]:
                out[c][r] = qs
    return out


def identity_ok(q, sv):
    """A timed request's first token and last-logits sha256 against its case's and block's stock validation."""
    return (isinstance(sv, dict) and isinstance(sv.get("tokens"), list) and isinstance(sv.get("logits"), list)
            and bool(sv["tokens"]) and bool(sv["logits"]) and q.get("first_token") is not None
            and q.get("first_token") == sv["tokens"][0] and q.get("logits_sha256") == sv["logits"][0])


def timed_reasons(timed, V):
    """The timed rounds' VOID terms, and the staged requests scored under P1 instead (counters and identity both
    wrong)."""
    out, under_p1 = [], []
    comp = rounds_complete(timed)
    for c in CASE_ORDER:
        if len(comp[c]) < ROUNDS:
            out.append(f"case {c}: {len(comp[c])} complete rounds in the registered order, not {ROUNDS}")
    total = len(_requests(timed))
    if total != ROUNDS * 6 * len(CASE_ORDER):
        out.append(f"{total} timed requests, not {ROUNDS * 6 * len(CASE_ORDER)}")
    for q in _requests(timed):
        tag = f"timed {q.get('case')}/r{q.get('round')}/{q.get('block')}/{q.get('arm')}"
        out += [f"{tag}: {x}" for x in binding5(q)]
        arm, case, block = q.get("arm"), q.get("case"), q.get("block")
        if case not in CASES:
            out.append(f"{tag}: not a registered case")
            continue
        if not _pos(q.get("wall_ms")):
            out.append(f"{tag}: no wall")
        if arm == "stock":
            if not counters_ok(arm, q.get("staging"), 0):
                out.append(f"{tag}: staging attached in stock ({q.get('staging')})")
            continue
        v = V.get((case, block, arm))
        c = calls_of(v, CASES[case]["chunks"]) if v else None
        if c is None:
            out.append(f"{tag}: no calls({case}, {block}, {arm}): that arm's validation routing is missing")
            continue
        if counters_ok(arm, q.get("staging"), c[0]):
            continue
        sv = V.get((case, block, "stock"))
        if sv is None:
            out.append(f"{tag}: staging counters {q.get('staging')}, calls {c[0]}; no stock validation to score it")
        elif identity_ok(q, sv):
            out.append(f"{tag}: staging counters {q.get('staging')}, calls {c[0]}")
        else:
            under_p1.append(tag)                        # its routing moved with its output: a FALSIFIED identity
    return out, under_p1


def error_reasons(recs):
    out = []
    for phase in ("validation", "timed"):
        e = (recs.get(phase) or {}).get("error")
        if e:
            out.append(f"the {phase} raised at {e.get('case')}/{e.get('block')}/{e.get('arm')} ({e.get('at')}): "
                       f"{e.get('type')}: {str(e.get('message'))[:200]}")
    return out


# ---- 3. the questions
def walls(timed):
    """``{(case, block, arm): [wall_ms of rounds 0..11]}`` from the complete rounds (None where a round is missing)."""
    comp = rounds_complete(timed)
    W = {}
    for c in CASE_ORDER:
        for b in BLOCKS:
            for a in ARMS:
                xs = []
                for r in range(ROUNDS):
                    q = next((q for q in comp[c].get(r, []) if q.get("block") == b and q.get("arm") == a), None)
                    xs.append(q.get("wall_ms") if q else None)
                W[(c, b, a)] = xs
    return W


def _walls_ok(w):
    return isinstance(w, list) and len(w) == ROUNDS and all(_pos(x) for x in w)


def ratio(W, case, block, x, y):
    """R(x / y): the median over the 12 rounds of wall_x(r) / wall_y(r), both in the same block. None if a wall is
    missing."""
    wx, wy = W.get((case, block, x)), W.get((case, block, y))
    if not (_walls_ok(wx) and _walls_ok(wy)):
        return None
    return med([a / b for a, b in zip(wx, wy)])


def self_pair(w):
    """median(rounds 6 to 11) / median(rounds 0 to 5). None if a wall is missing."""
    if not _walls_ok(w):
        return None
    return med(w[6:12]) / med(w[:6])


def q_gate(W, block, num, den, band, bar):
    """Q1 / Q2 (and Q1d / Q2d): the self-pairs of both arms in both scored cases inside ``band``, then
    ``R(num / den)`` per case: LICENSED iff the smaller is at least ``bar``, SLOWER iff the larger is at most 0.98,
    NO_GAIN otherwise."""
    sp = {f"{c}:{a}": self_pair(W.get((c, block, a))) for c in SCORED for a in (num, den)}
    rs = {c: ratio(W, c, block, num, den) for c in SCORED}
    out = {"block": block, "pair": f"{num}/{den}", "self_pairs": sp, "R": rs, "band": list(band), "bar": bar,
           "slower": SLOWER}
    if any(v is None for v in sp.values()) or any(v is None for v in rs.values()):
        out.update(verdict="UNTESTED", reason="a scored case's walls are missing")
    elif not all(band[0] <= v <= band[1] for v in sp.values()):
        out.update(verdict="UNTESTED", reason="self-pairs")
    elif min(rs.values()) >= bar:
        out["verdict"] = "LICENSED"
    elif max(rs.values()) <= SLOWER:
        out["verdict"] = "SLOWER"
    else:
        out["verdict"] = "NO_GAIN"
    return out


def p1(V, timed):
    """P1: the stock route against itself first (UNTESTED, stock not reproducible), then every staged validation's
    routing, four logits and four tokens against its block's stock, and every staged timed request's first token and
    last-logits sha256 against its case's and block's stock validation."""
    rs = _requests(timed)
    sv = {}
    for c in CASE_ORDER:
        for b in BLOCKS:
            v = V.get((c, b, "stock"))
            if not (isinstance(v, dict) and isinstance(v.get("logits"), list) and len(v["logits"]) == DECODE_STEPS + 1
                    and isinstance(v.get("tokens"), list) and len(v["tokens"]) == DECODE_STEPS + 1
                    and isinstance((v.get("routing") or {}).get("sha256"), str)):
                return {"verdict": "UNTESTED", "reason": f"the stock validation of {c}/{b} is missing"}
            sv[(c, b)] = v
    staged_t = [q for q in rs if q.get("arm") in STAGED]
    stock_t = [q for q in rs if q.get("arm") == "stock"]
    if len(staged_t) != 2 * ROUNDS * 2 * len(CASE_ORDER) or len(stock_t) != ROUNDS * 2 * len(CASE_ORDER):
        return {"verdict": "UNTESTED", "reason": f"{len(stock_t)} stock and {len(staged_t)} staged timed requests"}
    if any(q.get("first_token") is None or not isinstance(q.get("logits_sha256"), str) for q in rs):
        return {"verdict": "UNTESTED", "reason": "a timed request's first token or logits sha256 is missing"}
    bad_stock = [q for q in stock_t if not identity_ok(q, sv.get((q.get("case"), q.get("block"))))]
    if bad_stock:
        return {"verdict": "UNTESTED", "reason": "stock not reproducible", "n_stock_differ": len(bad_stock),
                "first": {k: bad_stock[0].get(k) for k in ("case", "block", "round")}}
    fails = []
    for c in CASE_ORDER:
        for b in BLOCKS:
            s = sv[(c, b)]
            for a in STAGED:
                v = V.get((c, b, a))
                if not isinstance(v, dict):
                    return {"verdict": "UNTESTED", "reason": f"the {a} validation of {c}/{b} is missing"}
                for k, got, want in (("routing", (v.get("routing") or {}).get("sha256"), s["routing"]["sha256"]),
                                     ("logits", v.get("logits"), s["logits"]), ("tokens", v.get("tokens"), s["tokens"])):
                    if got != want:
                        fails.append(f"validation {c}/{b}/{a}: {k}")
    for q in staged_t:
        if not identity_ok(q, sv.get((q.get("case"), q.get("block")))):
            fails.append(f"timed {q.get('case')}/r{q.get('round')}/{q.get('block')}/{q.get('arm')}")
    return {"verdict": "FALSIFIED" if fails else "HELD", "n_fail": len(fails), "fails": fails[:20],
            "staged_timed": len(staged_t), "staged_validations": 2 * 2 * len(CASE_ORDER)}


def p1d(V):
    """P1d (REPORTING): D1's stock validation against D0's, case by case."""
    out = {}
    for c in CASE_ORDER:
        a, b = V.get((c, "D0", "stock")), V.get((c, "D1", "stock"))
        if not (isinstance(a, dict) and isinstance(b, dict)):
            out[c] = None
            continue
        out[c] = {"routing": (a.get("routing") or {}).get("sha256") == (b.get("routing") or {}).get("sha256"),
                  "logits": a.get("logits") == b.get("logits"), "tokens": a.get("tokens") == b.get("tokens")}
    same = [v for v in out.values() if v is not None]
    return {"cases": out, "identical": bool(same) and len(same) == len(CASE_ORDER) and all(all(v.values())
                                                                                          for v in same)}


def p3(timed):
    """P3: per case and block, the largest allocated peak of serial's timed requests, and of early's, at most the
    largest of stock's plus the stage's device_bytes and 16 MiB."""
    rs = _requests(timed)
    cells, falsified, missing = {}, False, False
    for c in CASE_ORDER:
        for b in BLOCKS:
            stock = [q.get("peak_allocated") for q in rs if (q.get("case"), q.get("block"), q.get("arm")) == (c, b, "stock")]
            for a in STAGED:
                qs = [q for q in rs if (q.get("case"), q.get("block"), q.get("arm")) == (c, b, a)]
                peaks = [q.get("peak_allocated") for q in qs]
                dev = [((q.get("switch") or {}).get("enable") or {}).get("device_bytes") for q in qs]
                if not (stock and peaks and all(_count(x) for x in stock + peaks + dev)):
                    cells[f"{c}/{b}/{a}"] = {"verdict": "UNTESTED", "reason": "a peak or the stage's bytes is missing"}
                    missing = True
                    continue
                bound = max(stock) + max(dev) + MEM_BAR
                held = max(peaks) <= bound
                falsified |= not held
                cells[f"{c}/{b}/{a}"] = {"peak": max(peaks), "stock_peak": max(stock), "device_bytes": max(dev),
                                         "bound": bound, "over_stock": max(peaks) - max(stock), "held": held}
    v = "FALSIFIED" if falsified else ("UNTESTED" if missing else "HELD")
    return {"verdict": v, "cells": cells}


# ---- REPORTING
def _stats(xs):
    xs = [x for x in xs if _pos(x)]
    return {"median": med(xs), "min": min(xs), "max": max(xs), "n": len(xs)} if xs else None


def reporting(recs):
    timed, V = recs.get("timed"), val_index(recs.get("validation"))
    W = walls(timed)
    rs = _requests(timed)
    rep = {"walls": {}, "block_order": {}, "staging": {}, "slots": {}, "peaks": {}, "routing": {}}
    for c in CASE_ORDER:
        for b in BLOCKS:
            key = f"{c}/{b}"
            arms = {a: {**(_stats(W[(c, b, a)]) or {}), "self_pair": self_pair(W[(c, b, a)])} for a in ARMS}
            pairs = {}
            for x, y in PAIRS:
                mx, my = (arms[x].get("median"), arms[y].get("median"))
                pairs[f"{x}/{y}"] = {"R": ratio(W, c, b, x, y), "medians": (mx / my) if (mx and my) else None}
            rep["walls"][key] = {"arms": arms, "pairs": pairs}
            order = {}
            for a in ARMS:
                first = [q.get("wall_ms") for q in rs if (q.get("case"), q.get("block"), q.get("arm")) == (c, b, a)
                         and isinstance(q.get("round"), int) and block_order(q["round"])[0] == b]
                second = [q.get("wall_ms") for q in rs if (q.get("case"), q.get("block"), q.get("arm")) == (c, b, a)
                          and isinstance(q.get("round"), int) and block_order(q["round"])[1] == b]
                f, s = _stats(first), _stats(second)
                order[a] = {"block_first": f and f["median"], "block_second": s and s["median"],
                            "second_over_first": (s["median"] / f["median"]) if (f and s) else None}
            rep["block_order"][key] = order
            rep["peaks"][key] = {a: {"max": max([q.get("peak_allocated") for q in rs if (q.get("case"), q.get("block"),
                                                                                         q.get("arm")) == (c, b, a)
                                                 and _count(q.get("peak_allocated"))] or [None], key=lambda x: x or 0)}
                                 for a in ARMS}
    for a in ARMS:
        qs = [q for q in rs if q.get("arm") == a and isinstance(q.get("staging"), dict)]
        rep["staging"][a] = {k: sum(q["staging"].get(k) or 0 for q in qs) for k in ("copies", "bytes", "experts",
                                                                                   "staged", "gathered", "early")}
        en = [((q.get("switch") or {}).get("enable") or {}) for q in rs if q.get("arm") == a]
        if a in STAGED:
            rep["slots"][a] = {"host_bytes": sorted({e.get("host_bytes") for e in en if e}, key=str),
                               "device_bytes": sorted({e.get("device_bytes") for e in en if e}, key=str)}
    for c in CASE_ORDER:
        for b in BLOCKS:
            v = V.get((c, b, "stock")) or {}
            fw = (v.get("routing") or {}).get("forwards") or []
            pre = [f for f in fw if isinstance(f, dict) and f.get("phase") == "prefill"]
            rows = sum(sum(f.get("rows") or []) for f in pre)
            dram = sum(sum(f.get("dram") or []) for f in pre)
            rep["routing"][f"{c}/{b}"] = {"dram_share": (dram / rows) if rows else None,
                                          "both_tiers_every_chunk": all(all((x.get("routing") or {}).get("both_tiers")
                                                                            or [False]) for x in
                                                                        (V.get((c, b, a)) for a in ARMS) if x)
                                          if any(V.get((c, b, a)) for a in ARMS) else None}
    host = recs.get("host") or {}
    rep["host"] = {k: host.get(k) for k in ("cpu_loop_mops", "cpu_loop_python", "os_cpu_count", "affinity_cpus",
                                            "torch_threads", "memory", "nvidia_smi")}
    rep["rss"] = {"after_load": host.get("status_after_load"), "end": host.get("status_end")}
    rep["versions"] = recs.get("versions")
    prof = recs.get("profile") or {}
    rep["profile"] = {"activity": prof.get("activity"), "error": prof.get("error"), "raised": prof.get("raised"),
                      # Amendment 1 (A1.1): section 5's checks on a profiled request are reported, never a gate
                      "binding": {str(q.get("arm")): (["the request raised"] if q.get("error") else binding5(q))
                                  for q in _requests(prof)},
                      "arms": {q.get("arm"): {"wall_ms": q.get("wall_ms"), "error": (q.get("error") or {}).get("type"),
                                              "trace": {k: (q.get("trace") or {}).get(k) for k in
                                                        ("compute_stream", "side", "small_waits_us", "error")},
                                              "n_h2d": len((q.get("trace") or {}).get("h2d") or []),
                                              "gathers": _stats([x / 1e6 for x in (q.get("gather_ns") or [])])}
                               for q in _requests(prof)}}
    rep["P1d"] = p1d(V)
    rep["hooks"] = {ph: sorted({(q.get("before") or {}).get("hooks") for q in _requests(recs.get(ph))}, key=str)
                    for ph in ("validation", "timed", "profile")}
    return rep


# ---- the reading
def reduce(recs):
    out = {"verdict": None, "reasons": []}
    try:
        out["reporting"] = reporting(recs)
    except Exception as e:                              # REPORTING never gates
        out["reporting"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    if not isinstance(recs.get("setup"), dict):
        out.update(verdict="VOID", reasons=["setup.json is missing"])
        return out
    d = oom_decision(recs)
    if d is not None:
        out.update(verdict=d[0], reasons=[d[1]])
        return out
    reasons = [f"{k}.json is missing" for k in REQUIRED if not isinstance(recs.get(k), dict)]
    reasons += pin_reasons(recs["setup"], recs.get("versions"), recs.get("premise"))
    reasons += binding4_reasons(recs["setup"])
    reasons += error_reasons(recs)
    V = val_index(recs.get("validation"))
    reasons += validation_reasons(recs.get("validation"))
    tr, under_p1 = timed_reasons(recs.get("timed"), V)
    reasons += tr
    if reasons:
        n = len(reasons)
        out.update(verdict="VOID", reasons=reasons[:MAX_REASONS] + ([f"... {n - MAX_REASONS} more"]
                                                                     if n > MAX_REASONS else []))
        return out
    out["verdict"] = "VALID"
    out["scored_under_p1"] = under_p1
    W = walls(recs["timed"])
    out["Q1"] = q_gate(W, "D0", "serial", "early", Q1_BAND, Q1_BAR)
    out["Q2"] = q_gate(W, "D0", "stock", "serial", Q2_BAND, Q2_BAR)
    out["Q1d"] = q_gate(W, "D1", "serial", "early", Q1_BAND, Q1_BAR)
    out["Q2d"] = q_gate(W, "D1", "stock", "serial", Q2_BAND, Q2_BAR)
    out["P1"] = p1(V, recs["timed"])
    out["P3"] = p3(recs["timed"])
    return out


# ------------------------------------------------------------------------------------------------------- self-test --

SHA = "e4b0" * 10
WALLS = {"stock": 130.0, "serial": 110.0, "early": 100.0}
DEV_BYTES = 1_048_576_000
STOCK_PEAK = 20_000_000_000


def _jit(r):
    # the same pattern in each half (every self-pair is 1), a power-of-two step, so a wall times it is exact and the
    # bar cases compare the quotients the registration names (110 / 100 is the float 1.1)
    return 1.0 + ((r % 3) - 1) / 1024


def _staging(arm, n):
    sk = {r: 0 for r in ("not_gpu_route", "nvme_rows", "grad", "capture", "gptoss", "amort", "oversize", "stale")}
    if arm == "stock":
        return {"gathered": 0, "staged": 0, "early": 0, "copies": 0, "bytes": 0, "experts": 0, "skipped": sk,
                "stages": 0, "allocated": 0}
    return {"gathered": n, "staged": n, "early": n if arm == "early" else 0, "copies": 4 * n, "bytes": 4096 * n,
            "experts": 20 * n, "skipped": sk, "stages": 1, "allocated": 1}


def _switch(arm):
    if arm == "stock":
        return {"arm": arm, "disabled": N_LAYERS}
    return {"arm": arm, "enable": {"layers": N_LAYERS, "stages": 1, "mode": arm, "host_bytes": DEV_BYTES,
                                   "device_bytes": DEV_BYTES}}


def _before(arm):
    staged = arm != "stock"
    return {"tiers": N_LAYERS, "diet": N_LAYERS, "gpu_only": N_LAYERS, "cold_early": N_LAYERS if staged else 0,
            "stages": int(staged), "allocated": int(staged)}


def _after(block):
    return {"held": N_LAYERS if DIET[block] else 0, "gained": N_LAYERS if False else 0}


def _fake(walls=None, d1_walls=None, peak_over=1_000_000):
    """A VALID reading: the registered cases, order and counters; walls (ms) per arm, D1's alike unless given."""
    walls, d1_walls = walls or dict(WALLS), d1_walls or walls or dict(WALLS)
    ver = {**PINS, "e4b_commit": SHA, "e4b_sha_env": SHA, "huggingface_hub": "0.36.0", "fastapi": "0.115.0",
           "cuda": "12.8", "gpu": "NVIDIA GeForce RTX 5090", "cc": [12, 0], "gnf4_sha_env": PINS["gnf4_commit"]}
    tier = {"layer": 0, "hot": N_HOT, "dram": N_DRAM, "cover": True, "h_gu_p": "cuda:0", "d_gu_p": "cpu",
            "hot_on_device": True, "gptoss": False, "amort": False, "prefetch": False, "nvme": 0, "gpu_only": True,
            "hot_is_draw": True}
    setup = {"smoke": False, "device": "cuda", "cases": copy.deepcopy(CASES), "env": dict(ENV), "error": None,
             "versions": ver, "placement": {"seed": SEED, "enabled": N_LAYERS, "targets": N_LAYERS,
                                            "tiers": [dict(tier, layer=i) for i in range(N_LAYERS)]},
             "prompts": {c: {"tokens": CASES[c]["tokens"], "records": 160, "ids_sha256": "i" * 64} for c in CASE_ORDER}}
    val = {"requests": [], "error": None}
    for c, b, a in VAL_ORDER:
        chunks = CASES[c]["chunks"]
        fws = [{"phase": "prefill", "index": i, "rows": [T * TOP_K] * N_LAYERS, "dram": [T * 2] * N_LAYERS}
               for i, T in enumerate(chunks)]
        fws += [{"phase": "decode", "index": i, "rows": [TOP_K] * N_LAYERS,
                 "dram": [2 if layer % 2 == 0 else 0 for layer in range(N_LAYERS)]} for i in range(DECODE_STEPS)]
        vcalls = N_LAYERS * len(chunks) + DECODE_STEPS * N_LAYERS // 2
        val["requests"].append({"phase": "validation", "case": c, "block": b, "arm": a, "round": None,
                                "switch": _switch(a), "before": _before(a), "after": _after(b),
                                "wall_ms": 100.0, "peak_allocated": STOCK_PEAK, "first_token": 11,
                                "logits_sha256": f"L{c}0", "logits": [f"L{c}{i}" for i in range(4)],
                                "tokens": [11, 12, 13, 14], "routing": {"sha256": f"R{c}", "forwards": fws,
                                                                        "both_tiers": [True] * len(chunks)},
                                "staging": _staging(a, vcalls)})
    tim = {"requests": [], "error": None}
    scale = {"A": 1.0, "B": 1.0, "C": 0.25, "D": 2.2, "E": 1.2}
    for c in CASE_ORDER:
        calls = N_LAYERS * len(CASES[c]["chunks"])
        for r, b, p, a in schedule():
            w = (walls if b == "D0" else d1_walls)[a] * scale[c] * _jit(r)
            peak = STOCK_PEAK + (0 if a == "stock" else DEV_BYTES + peak_over)
            tim["requests"].append({"phase": "timed", "case": c, "block": b, "arm": a, "round": r, "position": p,
                                    "d0_first": block_order(r)[0] == "D0", "switch": _switch(a), "before": _before(a),
                                    "after": _after(b), "wall_ms": w, "peak_allocated": peak, "first_token": 11,
                                    "logits_sha256": f"L{c}0", "staging": _staging(a, calls)})
    prof = {"activity": "cuda", "error": None, "requests": [
        {"phase": "profile", "case": "A", "block": "D0", "arm": a, "round": None, "switch": _switch(a),
         "before": _before(a), "after": _after("D0"), "error": None, "wall_ms": 120.0, "gather_ns": [2_000_000] * 48,
         "trace": {"compute_stream": 7, "side": {"n": 192 if a == "early" else 0, "us": 9000.0, "overlap_us": 6000.0,
                                                  "bytes": 1}, "small_waits_us": {"n": 1, "matched": 1}, "h2d": []}}
        for a in ARMS]}
    host = {"cpu_loop_mops": 30.1, "cpu_loop_python": "311", "os_cpu_count": 32, "torch_threads": 16,
            "status_after_load": {"VmHWM": 1}, "status_end": {"VmHWM": 2}}
    return {"setup": setup, "validation": val, "timed": tim, "profile": prof, "host": host, "versions": ver,
            "premise": {"passed": PREMISE_PASSED, "skipped": 0, "rc": 0, "required": PREMISE_PASSED}}


def _dig(d, path):
    for k in path.split("."):
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _q(recs, phase, case, block, arm, rnd=None):
    for q in _requests(recs[phase]):
        if (q["case"], q["block"], q["arm"]) == (case, block, arm) and (rnd is None or q.get("round") == rnd):
            return q
    raise KeyError((phase, case, block, arm, rnd))


def self_test():
    cases = []

    def case(name, recs, want, **kv):
        got = reduce(copy.deepcopy(recs))
        ok = got["verdict"] == want and all(_dig(got, k) == v for k, v in kv.items())
        cases.append(name)
        assert ok, (name, want, kv, got["verdict"], got.get("reasons")[:6], {k: _dig(got, k) for k in kv})
        return got

    def mut(fn):
        r = _fake()
        fn(r)
        return r

    # the schedule's properties
    sch = schedule()
    assert len(sch) == 72 and len(VAL_ORDER) == 30
    for a in ARMS:
        for pos in range(3):
            for half in (range(6), range(6, 12)):
                for b in BLOCKS:
                    assert sum(1 for r, bb, p, aa in sch if aa == a and p == pos and r in half and bb == b) == 2
    for row in range(6):
        assert sorted(block_order(r)[0] for r in range(ROUNDS) if r % 6 == row) == ["D0", "D1"]
    cases.append("the schedule")

    v = case("the staging gains, the copy hides: VALID, all LICENSED, HELD", _fake(), "VALID", **{
        "Q1.verdict": "LICENSED", "Q2.verdict": "LICENSED", "Q1d.verdict": "LICENSED", "Q2d.verdict": "LICENSED",
        "P1.verdict": "HELD", "P3.verdict": "HELD"})
    assert abs(v["Q1"]["R"]["A"] - 1.1) < 1e-12 and abs(v["Q2"]["R"]["B"] - 130 / 110) < 1e-12
    assert v["Q1"]["self_pairs"]["A:serial"] == 1.0 and v["P1"]["staged_timed"] == 240
    assert v["P1"]["staged_validations"] == 20 and v["reporting"]["P1d"]["identical"] is True
    assert v["reporting"]["walls"]["C/D1"]["pairs"]["stock/early"]["R"] == 1.3
    assert v["reporting"]["staging"]["early"]["early"] == v["reporting"]["staging"]["early"]["staged"] > 0
    assert v["reporting"]["routing"]["A/D0"]["dram_share"] == 0.25
    assert v["reporting"]["slots"]["serial"]["device_bytes"] == [DEV_BYTES]
    assert v["P3"]["cells"]["E/D1/early"]["over_stock"] == DEV_BYTES + 1_000_000
    # Q1: serial / early
    case("Q1 under the bar: NO_GAIN", _fake({**WALLS, "early": 106.0}), "VALID", **{"Q1.verdict": "NO_GAIN"})
    case("Q1 at the bar exactly", _fake({"stock": 130.0, "serial": 105.0, "early": 100.0}), "VALID",
         **{"Q1.verdict": "LICENSED"})
    case("Q1 at 1.04", _fake({"stock": 130.0, "serial": 104.0, "early": 100.0}), "VALID", **{"Q1.verdict": "NO_GAIN"})
    case("Q1 slower", _fake({**WALLS, "early": 113.0}), "VALID", **{"Q1.verdict": "SLOWER", "Q2.verdict": "LICENSED"})
    case("Q1 at 0.98 exactly: SLOWER", _fake({"stock": 130.0, "serial": 98.0, "early": 100.0}), "VALID",
         **{"Q1.verdict": "SLOWER"})

    def drift(arm, f, cases_=("A",), block="D0"):
        def go(r):
            for q in r["timed"]["requests"]:
                if q["arm"] == arm and q["case"] in cases_ and q["block"] == block and q["round"] >= 6:
                    q["wall_ms"] *= f
        return go
    g = case("serial drifts 3 % in A: Q1 UNTESTED (self-pairs), Q2 within its band", mut(drift("serial", 1.03)),
             "VALID", **{"Q1.verdict": "UNTESTED", "Q1.reason": "self-pairs", "Q2.verdict": "LICENSED"})
    assert abs(g["Q1"]["self_pairs"]["A:serial"] - 1.03) < 1e-12           # rounds 6 to 11 over rounds 0 to 5
    assert abs(g["reporting"]["walls"]["A/D0"]["arms"]["serial"]["self_pair"] - 1.03) < 1e-12
    case("early drifts 2 % exactly in B: inside", mut(drift("early", 1.02, ("B",))), "VALID",
         **{"Q1.verdict": "LICENSED"})
    case("stock drifts 6 % in B: Q2 UNTESTED, Q1 stands", mut(drift("stock", 1.06, ("B",))), "VALID",
         **{"Q2.verdict": "UNTESTED", "Q1.verdict": "LICENSED"})
    case("a drift in case C reads nowhere", mut(drift("serial", 1.3, ("C",))), "VALID",
         **{"Q1.verdict": "LICENSED", "Q2.verdict": "LICENSED"})
    case("a D1 drift moves only Q1d", mut(drift("early", 1.04, ("A",), "D1")), "VALID",
         **{"Q1.verdict": "LICENSED", "Q1d.verdict": "UNTESTED"})
    # Q2: stock / serial
    case("Q2 at 1.09: NO_GAIN", _fake({"stock": 109.0, "serial": 100.0, "early": 90.0}), "VALID",
         **{"Q2.verdict": "NO_GAIN", "Q1.verdict": "LICENSED"})
    case("Q2 at the bar exactly", _fake({"stock": 110.0, "serial": 100.0, "early": 95.0}), "VALID",
         **{"Q2.verdict": "LICENSED", "Q1.verdict": "LICENSED"})
    case("Q2 slower", _fake({"stock": 100.0, "serial": 110.0, "early": 100.0}), "VALID", **{"Q2.verdict": "SLOWER"})
    case("Q1d / Q2d read D1 alone", _fake(d1_walls={"stock": 100.0, "serial": 100.0, "early": 100.0}), "VALID",
         **{"Q1.verdict": "LICENSED", "Q2.verdict": "LICENSED", "Q1d.verdict": "NO_GAIN", "Q2d.verdict": "NO_GAIN"})
    r = _fake()
    _q(r, "timed", "B", "D0", "early", 3)["wall_ms"] *= 3
    case("one outlier request", r, "VALID", **{"Q1.verdict": "LICENSED"})
    # P1
    case("a stock timed request differs: UNTESTED (stock not reproducible)",
         mut(lambda r: _q(r, "timed", "D", "D1", "stock", 7).update(first_token=99)), "VALID",
         **{"P1.verdict": "UNTESTED", "P1.reason": "stock not reproducible"})
    case("a staged validation's third logits differ: FALSIFIED",
         mut(lambda r: _q(r, "validation", "C", "D0", "early")["logits"].__setitem__(2, "x")), "VALID",
         **{"P1.verdict": "FALSIFIED"})
    case("a staged validation's routing differs: FALSIFIED",
         mut(lambda r: _q(r, "validation", "E", "D1", "serial")["routing"].update(sha256="y")), "VALID",
         **{"P1.verdict": "FALSIFIED"})
    case("a staged validation's fourth token differs: FALSIFIED",
         mut(lambda r: _q(r, "validation", "A", "D1", "serial")["tokens"].__setitem__(3, 0)), "VALID",
         **{"P1.verdict": "FALSIFIED"})
    case("a staged timed request's logits differ: FALSIFIED",
         mut(lambda r: _q(r, "timed", "B", "D0", "serial", 11).update(logits_sha256="z")), "VALID",
         **{"P1.verdict": "FALSIFIED"})
    case("D1's stock differs from D0's: P1d only (REPORTING)",
         mut(lambda r: [q.update(tokens=[11, 12, 13, 15]) for q in r["validation"]["requests"]
                        if q["case"] == "C" and q["block"] == "D1"]), "VALID",
         **{"P1.verdict": "HELD", "reporting.P1d.identical": False})
    # P3
    case("P3 at the bound exactly: HELD", _fake(peak_over=MEM_BAR), "VALID", **{"P3.verdict": "HELD"})
    case("P3 one byte over: FALSIFIED", _fake(peak_over=MEM_BAR + 1), "VALID", **{"P3.verdict": "FALSIFIED"})
    r = _fake()
    _q(r, "timed", "D", "D0", "stock", 2)["peak_allocated"] += 5 * MEM_BAR
    case("a larger stock peak raises the bound", r, "VALID", **{"P3.verdict": "HELD"})
    # the exception clause: counters wrong AND identity wrong is scored under P1
    case("staged counters wrong, identity kept: VOID",
         mut(lambda r: _q(r, "timed", "A", "D0", "early", 4)["staging"].update(staged=95)), "VOID")
    r = _fake()
    _q(r, "timed", "A", "D0", "early", 4)["staging"].update(staged=95)
    _q(r, "timed", "A", "D0", "early", 4).update(first_token=7)
    g = case("staged counters AND identity wrong: VALID, P1 FALSIFIED", r, "VALID", **{"P1.verdict": "FALSIFIED"})
    assert g["scored_under_p1"] == ["timed A/r4/D0/early"]
    _q(r, "timed", "A", "D1", "stock", 0).update(first_token=8)
    case("... with stock not reproducible: P1 UNTESTED", r, "VALID", **{"P1.verdict": "UNTESTED"})
    case("a stock timed request's identity wrong is no exception: counters must still hold",
         mut(lambda r: _q(r, "timed", "A", "D0", "stock", 4).update(staging=_staging("serial", 96))), "VOID")
    # the VOID terms: every pin, the premise, the environment
    for k in PINS:
        case(f"off-pin {k}", mut(lambda r, k=k: r["versions"].update({k: "other"})), "VOID")
    case("e4b not E4B_SHA", mut(lambda r: r["versions"].update(e4b_commit="f" * 40)), "VOID")
    case("huggingface_hub 2", mut(lambda r: r["versions"].update(huggingface_hub="2.8.0")), "VOID")
    case("fastapi 0.100", mut(lambda r: r["versions"].update(fastapi="0.100.0")), "VOID")
    case("the premise 57", mut(lambda r: r["premise"].update(passed=57)), "VOID")
    case("the premise skipped one", mut(lambda r: r["premise"].update(skipped=1)), "VOID")
    case("CUBLAS_WORKSPACE_CONFIG unset", mut(lambda r: r["setup"]["env"].update(CUBLAS_WORKSPACE_CONFIG=None)), "VOID")
    case("OMP_NUM_THREADS set", mut(lambda r: r["setup"]["env"].update(OMP_NUM_THREADS="4")), "VOID")
    # section 4
    case("enable_hybrid_tier 47", mut(lambda r: r["setup"]["placement"].update(enabled=47)), "VOID")
    case("a tier with 95 hot", mut(lambda r: r["setup"]["placement"]["tiers"][9].update(hot=95)), "VOID")
    case("h_gu_p on the host", mut(lambda r: r["setup"]["placement"]["tiers"][3].update(h_gu_p="cpu")), "VOID")
    case("d_gu_p on the card", mut(lambda r: r["setup"]["placement"]["tiers"][3].update(d_gu_p="cuda:0")), "VOID")
    case("gpt-oss biases", mut(lambda r: r["setup"]["placement"]["tiers"][0].update(gptoss=True)), "VOID")
    case("the amortization instrument", mut(lambda r: r["setup"]["placement"]["tiers"][0].update(amort=True)), "VOID")
    case("prefetch", mut(lambda r: r["setup"]["placement"]["tiers"][0].update(prefetch=True)), "VOID")
    case("an NVMe expert", mut(lambda r: r["setup"]["placement"]["tiers"][0].update(nvme=1)), "VOID")
    case("47 tiers recorded", mut(lambda r: r["setup"]["placement"]["tiers"].pop()), "VOID")
    case("the CPU rehearsal's device", mut(lambda r: r["setup"].update(device="cpu")), "VOID")
    case("a smoke run", mut(lambda r: r["setup"].update(smoke=True)), "VOID")
    case("a case's length", mut(lambda r: r["setup"]["cases"]["E"].update(chunks=[2305])), "VOID")
    case("a prompt short", mut(lambda r: r["setup"]["prompts"]["D"].update(tokens=4000)), "VOID")
    case("the setup raised", mut(lambda r: r["setup"].update(error={"at": "load", "type": "OSError"})), "VOID")
    # section 5, before and after every request
    case("D1's diet off on one tier", mut(lambda r: _q(r, "validation", "B", "D1", "early")["before"].update(diet=47)),
         "VOID")
    case("_gpu_only off on one tier", mut(lambda r: _q(r, "timed", "C", "D0", "stock", 1)["before"].update(gpu_only=47)),
         "VOID")
    case("a stock tier still holds _cold_early",
         mut(lambda r: _q(r, "timed", "A", "D1", "stock", 5)["before"].update(cold_early=1)), "VOID")
    case("two stages", mut(lambda r: _q(r, "timed", "E", "D0", "serial", 9)["switch"]["enable"].update(stages=2)),
         "VOID")
    case("the enable did not allocate",
         mut(lambda r: _q(r, "timed", "E", "D0", "serial", 9)["before"].update(allocated=0)), "VOID")
    case("D0 gained a _row_index key", mut(lambda r: _q(r, "timed", "D", "D0", "early", 0)["after"].update(gained=1)),
         "VOID")
    case("D1 missed a chunk key", mut(lambda r: _q(r, "timed", "E", "D1", "stock", 2)["after"].update(held=47)),
         "VOID")
    got = case("a profiled request's binding is reported (Amendment 1)",
               mut(lambda r: r["profile"]["requests"][1]["after"].update(gained=2)), "VALID",
               **{"Q1.verdict": "LICENSED"})
    pb = got["reporting"]["profile"]["binding"]
    assert pb["serial"] and pb["stock"] == [] and pb["early"] == [], pb
    r = _fake()
    r["profile"]["requests"][2] = {"phase": "profile", "arm": "early", "error": {"type": "RuntimeError"}}
    case("a profiled request that raised changes nothing", r, "VALID", **{"Q1.verdict": "LICENSED"})
    case("no profile record changes nothing", mut(lambda r: r.update(profile=None)), "VALID",
         **{"P1.verdict": "HELD"})
    # the counters
    case("a validation's staged count", mut(lambda r: _q(r, "validation", "C", "D1", "serial")["staging"].update(
        staged=1)), "VOID")
    case("serial issued early", mut(lambda r: _q(r, "timed", "B", "D0", "serial", 0)["staging"].update(early=96)),
         "VOID")
    case("early did not", mut(lambda r: _q(r, "timed", "B", "D0", "early", 0)["staging"].update(early=0)), "VOID")
    case("three copies a call", mut(lambda r: _q(r, "timed", "B", "D1", "early", 6)["staging"].update(copies=288)),
         "VOID")
    case("a stand-down", mut(lambda r: _q(r, "timed", "C", "D1", "serial", 6)["staging"]["skipped"].update(stale=1)),
         "VOID")
    case("stock with a stage", mut(lambda r: _q(r, "validation", "A", "D0", "stock")["staging"].update(stages=1)),
         "VOID")
    # the rounds and the order
    case("11 rounds of C", mut(lambda r: r["timed"].update(requests=[q for q in r["timed"]["requests"]
                                                                     if not (q["case"] == "C" and q["round"] == 11)])),
         "VOID")

    def swap(r):
        rs = r["timed"]["requests"]
        i = next(i for i, q in enumerate(rs) if q["case"] == "D" and q["round"] == 4 and q["position"] == 0)
        rs[i]["arm"], rs[i + 1]["arm"] = rs[i + 1]["arm"], rs[i]["arm"]
    case("a round out of order", mut(swap), "VOID")
    case("the validation out of order", mut(lambda r: r["validation"]["requests"].reverse()), "VOID")
    case("a raise in the validation", mut(lambda r: r["validation"].update(error={
        "phase": "validation", "case": "B", "block": "D0", "arm": "serial", "at": "request", "type": "RuntimeError",
        "message": "boom", "oom": None})), "VOID")
    case("a raise in the timed rounds", mut(lambda r: r["timed"].update(error={
        "phase": "timed", "case": "B", "block": "D0", "arm": "stock", "at": "request", "type": "KeyError",
        "message": "x", "oom": None})), "VOID")
    # 1. out of memory decides first
    oom = {"phase": "timed", "case": "D", "block": "D1", "arm": "early", "round": 3, "at": "enable",
           "type": "OutOfMemoryError", "message": "CUDA out of memory", "oom": "device"}
    r = _fake()
    r["timed"]["requests"] = [q for q in r["timed"]["requests"] if q["case"] in ("A", "B", "C")]
    r["timed"]["error"] = oom
    case("an early enable out of memory: REFUSED_MEMORY", r, "REFUSED_MEMORY")
    r["versions"]["torch"] = "other"
    case("... decides before a pin", r, "REFUSED_MEMORY")
    r2 = copy.deepcopy(r)
    r2["timed"]["error"] = dict(oom, arm="stock", at="request")
    case("a stock request out of memory: VOID", r2, "VOID")
    r3 = _fake()
    r3["validation"]["requests"] = r3["validation"]["requests"][:1]
    r3["validation"]["error"] = dict(oom, phase="validation", case="A", block="D0", arm="serial", at="request",
                                     round=None, oom="pinned_host")
    r3["timed"], r3["profile"] = {"requests": [], "error": None}, None
    case("a pinned allocation in serial's request, after A/D0's stock: REFUSED_MEMORY", r3, "REFUSED_MEMORY")
    r4 = copy.deepcopy(r3)
    r4["validation"]["requests"] = []
    case("... with no stock request before it: VOID", r4, "VOID")
    r5 = _fake()
    r5["profile"]["requests"] = r5["profile"]["requests"][:1]
    r5["profile"]["error"] = dict(oom, phase="profile", case="A", block="D0", arm="serial", at="request", round=None)
    case("out of memory in a staged profiled request decides nothing (Amendment 1)", r5, "VALID",
         **{"Q1.verdict": "LICENSED", "P1.verdict": "HELD"})
    r6 = copy.deepcopy(r5)
    r6["profile"]["error"].update(arm="stock", at="enable")
    case("out of memory in stock's profiled enable decides nothing (Amendment 1)", r6, "VALID")
    r7 = _fake()
    r7["timed"]["error"] = dict(oom, arm=None, at="harness")
    case("out of memory outside an arm: VOID", r7, "VOID")
    # every gate fails closed with its evidence removed
    for k in FILES:
        want = "VALID" if k in ("profile", "host") else "VOID"
        case(f"{k}.json missing", mut(lambda r, k=k: r.update({k: None})), want)
    case("an empty timed record", mut(lambda r: r["timed"].update(requests=[])), "VOID")
    case("an empty validation", mut(lambda r: r["validation"].update(requests=[])), "VOID")
    case("a request's before facts gone", mut(lambda r: _q(r, "timed", "A", "D0", "serial", 0).pop("before")), "VOID")
    case("a request's after facts gone", mut(lambda r: _q(r, "validation", "A", "D0", "serial").pop("after")), "VOID")
    case("a request's counters gone", mut(lambda r: _q(r, "timed", "C", "D0", "early", 2).update(staging=None)), "VOID")
    case("a stand-down table emptied",
         mut(lambda r: _q(r, "timed", "C", "D0", "early", 2)["staging"].update(skipped={})), "VOID")
    case("a validation's routing gone", mut(lambda r: _q(r, "validation", "D", "D1", "early").update(routing=None)),
         "VOID")
    case("a routing forward short", mut(lambda r: _q(r, "validation", "D", "D1", "early")["routing"]["forwards"].pop()),
         "VOID")
    case("a wall gone", mut(lambda r: _q(r, "timed", "A", "D0", "early", 0).update(wall_ms=None)), "VOID")
    case("the stage's device_bytes gone",
         mut(lambda r: _q(r, "timed", "A", "D0", "early", 0)["switch"]["enable"].pop("device_bytes")), "VOID")
    case("an out-of-memory record without an arm", mut(lambda r: r["timed"].update(error=dict(oom, arm=None))), "VOID")
    fk = _fake()
    W = walls(fk["timed"])
    assert q_gate(W, "D0", "serial", "early", Q1_BAND, Q1_BAR)["verdict"] == "LICENSED"
    for gone in ([None] * ROUNDS, [], None, [100.0] * 11, [0.0] * ROUNDS):
        for arm in ("serial", "early"):
            W2 = dict(W)
            W2[("B", "D0", arm)] = gone
            assert q_gate(W2, "D0", "serial", "early", Q1_BAND, Q1_BAR)["verdict"] == "UNTESTED", (gone, arm)
            assert q_gate(W2, "D0", "stock", "serial", Q2_BAND, Q2_BAR)["verdict"] == ("UNTESTED" if arm == "serial"
                                                                                       else "LICENSED")
    assert q_gate({}, "D0", "serial", "early", Q1_BAND, Q1_BAR)["verdict"] == "UNTESTED"
    cases.append("Q gates, walls removed")
    # the gates' min / max and the pairing: walls built so a gate that read the wrong one gives another verdict
    def wq(xa, ya, xb=None, yb=None):
        xb, yb = xb or xa, yb or ya
        return {("A", "D0", "serial"): xa, ("A", "D0", "early"): ya, ("B", "D0", "serial"): xb, ("B", "D0", "early"): yb}

    flat = [100.0] * ROUNDS

    def gq(W):
        return q_gate(W, "D0", "serial", "early", Q1_BAND, Q1_BAR)["verdict"]

    assert gq(wq([106.0] * ROUNDS, flat, [103.0] * ROUNDS, flat)) == "NO_GAIN"     # one case under the bar
    assert gq(wq([103.0] * ROUNDS, flat, [106.0] * ROUNDS, flat)) == "NO_GAIN"
    assert gq(wq([106.0] * ROUNDS, flat)) == "LICENSED"
    assert gq(wq([97.0] * ROUNDS, flat, [100.0] * ROUNDS, flat)) == "NO_GAIN"      # one case at SLOWER, one not
    assert gq(wq([97.0] * ROUNDS, flat)) == "SLOWER"
    # paired: the median of the round ratios is 1.00 (eight rounds 1.00, four 1.50); the ratio of the medians is 1.50
    half_y, half_x = [100.0, 100.0, 100.0, 100.0, 200.0, 200.0], [100.0, 100.0, 150.0, 150.0, 200.0, 200.0]
    assert gq(wq(half_x * 2, half_y * 2)) == "NO_GAIN"
    assert ratio(wq(half_x * 2, half_y * 2), "A", "D0", "serial", "early") == 1.0
    cases.append("Q gates: min, max and the pairing")
    V = val_index(fk["validation"])
    assert p1(V, fk["timed"])["verdict"] == "HELD"
    assert p1({}, fk["timed"])["verdict"] == "UNTESTED" and p1(V, {"requests": []})["verdict"] == "UNTESTED"
    V2 = dict(V)
    del V2[("C", "D1", "early")]
    assert p1(V2, fk["timed"])["verdict"] == "UNTESTED"
    t2 = copy.deepcopy(fk["timed"])
    t2["requests"][5]["first_token"] = None
    assert p1(V, t2)["verdict"] == "UNTESTED" and p1(V, None)["verdict"] == "UNTESTED"
    cases.append("P1, evidence removed")
    assert p3(fk["timed"])["verdict"] == "HELD" and p3(None)["verdict"] == "UNTESTED"
    t3 = copy.deepcopy(fk["timed"])
    next(q for q in t3["requests"] if q["arm"] == "early")["peak_allocated"] = None
    assert p3(t3)["verdict"] == "UNTESTED"
    t4 = copy.deepcopy(fk["timed"])
    for q in t4["requests"]:
        if q["arm"] == "stock" and q["case"] == "A":
            q["peak_allocated"] = None
    assert p3(t4)["verdict"] == "UNTESTED"
    cases.append("P3, evidence removed")
    assert not counters_ok("serial", None, 96) and not counters_ok("serial", _staging("serial", 96), None)
    assert not counters_ok("early", {}, 0) and not counters_ok("stock", None, 0) and counters_ok("stock",
                                                                                                _staging("stock", 0), 0)
    assert binding5({}) and binding5({"arm": "serial", "block": "D0", "before": {}, "after": {}, "switch": {}})
    assert calls_of(None, [2048]) is None and calls_of({"routing": {"forwards": []}}, [2048]) is None
    assert oom_decision({"validation": None, "timed": None, "profile": None}) is None
    assert pin_reasons(None, None, None) and binding4_reasons(None)
    assert reduce({k: None for k in FILES})["verdict"] == "VOID"
    cases.append("the terms, evidence removed")
    print(f"mrp_reduce self-test OK ({len(cases)} cases)")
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
    v = reduce(_load(a.dir))
    with open(a.out, "w") as f:
        json.dump(v, f, indent=1, sort_keys=True, default=str)
    show = {k: (v.get(k) or {}).get("verdict") for k in ("Q1", "Q2", "Q1d", "Q2d", "P1", "P3")}
    print("MRP_VERDICT " + json.dumps({"verdict": v["verdict"], **show, "reasons": v.get("reasons", [])[:6]},
                                      default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
