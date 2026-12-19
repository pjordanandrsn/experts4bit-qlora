#!/usr/bin/env python3
"""bix_reduce.py -- lane BIX's reducer (bench/bix/BIX-PREREG.md, "The rule" and "Predictions", with Amendment 1). Reads
``warmup.json``, ``census.json``, ``speed.json``, ``busy.json`` and ``probe.json`` from ``--dir`` (written by
``bix_box.py``) and writes ``verdict.json``. BPH's reducer (bench/bph/bph_reduce.py on registration/bph) over four arms
per block: ``off``, ``bpf`` (backward prefetch), ``bpfx`` (prefetch and the index cache) and ``idx`` (the cache alone), at
moe_group 1 and 4.

The reading's verdict, in the registered order: VOID (section 1), then the first raise (section 2: REFUSED_MEMORY after an
out-of-memory error in a cache arm's call, else VOID), then the completeness and binding terms (sections 3 and 4: VOID),
else VALID. P1, P1x and P4 (the probe) are scored under every verdict; P1g, P1s and P3 per block where the speed run
exists; Q1 (off1 against bpfx1), Q2 (the busy time) and P2 (the uploads) only on a VALID reading. Every other pair, the
moe_group 4 block's speeds, the upload trace, the upload counts, the resident memory and the host's class are REPORTING.

    python bix_reduce.py --dir DIR --out verdict.json
    python bix_reduce.py --self-test
"""
import argparse
import copy
import json
import os
import statistics
import sys

KINDS = ("off", "bpf", "bpfx", "idx")
ARMS = tuple(f"{k}{g}" for g in (1, 4) for k in KINDS)
BLOCKS = tuple((g, tuple(f"{k}{g}" for k in KINDS)) for g in (1, 4))
ROWS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
PROBE_KINDS = ("off_1", "bpf_1", "bpfx_1", "idx_1", "off_2", "bpfx_2")
PROBE_TAGS = tuple(f"P{g}_{k}" for g in (4, 1) for k in PROBE_KINDS)
N_LAYERS = 48
ACCUM = 4
WARM, TIMED, STEPS = 2, 32, 34
PER_STEP = 16
PROBE_STEPS = 3
PROFILED = 3
PREFETCHED = N_LAYERS - 1                               # 47: every layer of a backward but its first
STAGING_BYTES = 339_738_624                             # one Qwen3-30B-A3B layer's experts (P140's registration)
CAPACITY = {1: 5 * N_LAYERS * (ACCUM + ACCUM), 4: 5 * N_LAYERS * (ACCUM + 1)}     # index_cache.capacity: 1,920, 1,200 (A3.2)
SELF_LO, SELF_HI = 0.98, 1.02
BAR, SLOWER = 1.05, 0.98                                # BPF's bar (RPX Amendment 1, A1.3)
Q2_SHARE = 0.5                                          # the busy time drops by at least half the prefetch copy time
GPU_BOUND, HOST_BOUND = 0.90, 0.70                      # the host's class (REPORTING)
MEM_BAR = 16 * 2 ** 20                                  # P3: 16,777,216 B
G_REL_FACTOR, G_REL_FLOOR, G_COS = 3.0, 1e-2, 0.999     # P1g
PINS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "gnf4": "0.51.0",
        "gnf4_commit": "30adb1bfa76f95f9ce4a4c29734b8f36de907eca",
        "model_revision": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", "cublas_workspace_config": ":4096:8"}
RECIPE = {"seq": 2048, "mb_rows": 2, "accum": 4, "warm": 2, "timed": 32, "seed": 3407, "lr": 2e-4, "r": 16, "alpha": 16,
          "arms": list(ARMS), "blocks": [[g, list(a)] for g, a in BLOCKS], "rows": [list(r) for r in ROWS],
          "probe_tags": list(PROBE_TAGS), "probe_steps": PROBE_STEPS, "profiled": PROFILED}
BPF_KEYS = ("linked", "issued", "consumed", "ready", "in_flight", "unused", "backward_sync")
UPLOAD_KEYS = ("staged", "overflow", "hits", "misses")
OOM = "OutOfMemoryError"
# REPORTING pairs (numerator over denominator: above 1 means the denominator's arm is faster)
PAIRS = (("off", "bpf"), ("off", "idx"), ("bpf", "bpfx"), ("off", "bpfx"))


def kind(arm):
    return arm[:-1]


def group_of(arm):
    return int(arm[-1])


def prefetches(k):
    return k in ("bpf", "bpfx")


def caches(k):
    return k in ("bpfx", "idx")


def block_order(s, arms):
    row = ROWS[s % 4]
    first, second = ("a", "b") if (s // 4) % 2 == 0 else ("b", "a")
    return [(arms[i], first) for i in row] + [(arms[i], second) for i in reversed(row)]


def order(s):
    """The registered order of step ``s`` (bix_box.py's, restated: the tests hold the two equal)."""
    blocks = [arms for _, arms in BLOCKS]
    if (s // 8) % 2:
        blocks = blocks[::-1]
    return [x for arms in blocks for x in block_order(s, arms)]


def plan_counts(g, n=N_LAYERS):
    """Per step with RPR on (every arm): RPX's counts at moe_group g."""
    passes = n * -(-ACCUM // g)
    return {"built": passes, "recorded": passes, "reused": passes, "fresh": 0, "shape_fallback": 0, "checks": 1,
            "mismatches": 0}


def stagings(k, cold, n=N_LAYERS):
    """Copies by policy in one layer-major step after a reset (cold) or after another step (steady): the prefetch's,
    never the cache's or moe_group's."""
    forward = n if cold else n - 1
    if not prefetches(k):
        return {"sync": forward + n}
    return {"sync": forward + 1, "prefetch": n - 1}


def bpf_ok(k, d, n=N_LAYERS):
    """The BPF counters' change over one call after the learning one (BPF's section 4): exact."""
    if d is None:
        return False
    if not prefetches(k):
        return all(d.get(x) == 0 for x in BPF_KEYS)
    return (d.get("issued") == d.get("consumed") == n - 1 and d.get("ready", 0) + d.get("in_flight", 0) == n - 1
            and d.get("backward_sync") == 1 and d.get("linked") == 0 and d.get("unused") == 0)


def learning_ok(d, n=N_LAYERS):
    """The process's first backward with the prefetch on: links learned, nothing issued."""
    return d is not None and d.get("linked") == n - 1 and d.get("backward_sync") == n and all(
        d.get(x) == 0 for x in ("issued", "consumed", "ready", "in_flight", "unused"))


def cache_ok(k, c, g):
    """The index cache's change over one call: a cache arm widened the memo once, to its moe_group's capacity; every
    other arm did not touch it."""
    if c is None:
        return False
    if caches(k):
        return c.get("steps") == 1 and c.get("capacity") == CAPACITY[g]
    return c.get("steps") == 0 and c.get("trimmed") == 0


def _load(d):
    def read(name):
        p = os.path.join(d, name)
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return json.load(f)
    return {k: read(f"{k}.json") for k in ("warmup", "census", "speed", "busy", "probe")}


def _stack(rec):
    v = rec.get("versions") or {}
    return {k: v.get(k) for k in ("torch", "transformers", "bitsandbytes", "gnf4", "gnf4_commit", "e4b", "e4b_commit",
                                  "e4b_sha_env", "model_revision", "gpu", "cc", "cublas_workspace_config")}


def _is_sha(x):
    return isinstance(x, str) and len(x) == 40 and all(c in "0123456789abcdef" for c in x)


def section1(recs):
    """VOID terms on what exists (BPH's section 1)."""
    reasons = []
    present = [(k, r) for k, r in recs.items() if r is not None]
    stacks = {k: json.dumps(_stack(r), sort_keys=True) for k, r in present}
    if len(set(stacks.values())) > 1:
        reasons.append(f"mixed stacks across records: {sorted(set(stacks.values()))}")
    s0 = _stack(recs["warmup"])
    for k, want in PINS.items():
        if s0.get(k) != want:
            reasons.append(f"off-pin: {k} is {s0.get(k)!r}, registered {want!r}")
    if s0.get("cc") != [12, 0]:
        reasons.append(f"compute capability {s0.get('cc')!r}, registered [12, 0]")
    if not (_is_sha(s0.get("e4b_commit")) and s0.get("e4b_commit") == s0.get("e4b_sha_env")):
        reasons.append(f"installed e4b {s0.get('e4b_commit')!r} is not the run's E4B_SHA {s0.get('e4b_sha_env')!r}")
    for k, r in present:
        if r.get("recipe") != RECIPE:
            reasons.append(f"{k}: recipe {r.get('recipe')!r} is not the registered one")
        if r.get("n_fast") != N_LAYERS:
            reasons.append(f"{k}: enable_fast_train patched {r.get('n_fast')}, not {N_LAYERS}")
        if r.get("n_offloaded") != N_LAYERS:
            reasons.append(f"{k}: {r.get('n_offloaded')} offload handles, not {N_LAYERS}")
        ck = r.get("ckpt") or {}
        if ck.get("layers") != N_LAYERS or ck.get("mode") != "reentrant":
            reasons.append(f"{k}: e4b's checkpoint on {ck.get('layers')} layer(s), mode {ck.get('mode')!r}, not "
                           f"{N_LAYERS} reentrant")
    return reasons


def first_raise(recs):
    """(where, arm, type, message) of the first raise in the warm-up, the census or the speed run, or None."""
    for where in ("warmup", "census", "speed"):
        r = recs[where]
        if r is not None and r.get("error"):
            e = r["error"]
            return where, e.get("arm"), e.get("type"), e.get("message", "")
    return None


def section2(raised):
    where, arm, typ, msg = raised
    if typ == OOM and arm in ARMS and caches(kind(arm)):
        return "REFUSED_MEMORY", f"an out-of-memory error in the {where}'s {arm} call"
    return "VOID", f"the {where}'s {arm} raised {typ}: {msg[:200]}"


def section3(warm, n=N_LAYERS):
    """The warm-up's terms: the eight calls in order, each with its registered copies and counters."""
    reasons = []
    calls = warm.get("calls", [])
    if [c.get("arm") for c in calls] != list(ARMS):
        return [f"the warm-up's calls are {[c.get('arm') for c in calls]}, not {list(ARMS)}"]
    for c in calls:
        arm = c["arm"]
        k, g = kind(arm), group_of(arm)
        bp = c.get("by_policy") or {}
        if k == "off":
            ok = (c.get("stagings") or 0) > 2 * n and set(bp) == {"sync"} and bpf_ok(k, c.get("bpf"), n)
            want = f"more than {2 * n}, all sync, BPF all 0"
        elif arm == "bpf1":
            ok = bp == {"sync": 2 * n} and learning_ok(c.get("bpf"), n)
            want = f"{{'sync': {2 * n}}}, linked {n - 1}, backward_sync {n}, the rest 0"
        else:
            ok = bp == stagings(k, True, n) and bpf_ok(k, c.get("bpf"), n)
            want = f"{stagings(k, True, n)} with {'the steady' if prefetches(k) else 'zero'} BPF counters"
        if not ok:
            reasons.append(f"the warm-up's {arm} call: {c.get('stagings')} {bp}, BPF {c.get('bpf')}; registered {want}")
        if not cache_ok(k, c.get("cache"), g):
            reasons.append(f"the warm-up's {arm} call: index cache {c.get('cache')} (binding)")
    return reasons


def section4(census, speed, n=N_LAYERS):
    reasons = []
    arms = (census or {}).get("arms") or {}
    if census is None or set(arms) != set(ARMS):
        reasons.append("the census record is missing or incomplete")
    else:
        for arm in ARMS:
            a, k, g = arms[arm], kind(arm), group_of(arm)
            if a.get("by_policy") != stagings(k, True, n) or not bpf_ok(k, a.get("bpf"), n) \
                    or a.get("rpr") != plan_counts(g, n) or not cache_ok(k, a.get("cache"), g):
                reasons.append(f"the census's {arm}: {a.get('by_policy')}, BPF {a.get('bpf')}, plans {a.get('rpr')}, "
                               f"cache {a.get('cache')} (binding)")
    if speed is None:
        return reasons + ["the speed record is missing"]
    steps = speed.get("steps") or []
    if len(steps) != STEPS or any(len(s.get("presentations") or []) != PER_STEP for s in steps):
        return reasons + [f"the speed run has {len(steps)} steps / {[len(s.get('presentations') or []) for s in steps]} "
                          f"presentations, not {STEPS} x {PER_STEP}"]
    if speed.get("adapter_sha_at_start") != speed.get("adapter_sha_snapshot"):
        reasons.append("the speed run did not start from the snapshot")
    first = True
    for s, st in enumerate(steps):
        want = order(s)
        got = [(p.get("arm"), p.get("draw")) for p in st["presentations"]]
        if got != want or [p.get("position") for p in st["presentations"]] != list(range(1, PER_STEP + 1)):
            reasons.append(f"step {s}: order {got}, registered {want}")
            first = False
            continue
        for p in st["presentations"]:
            tag = f"step {s} {p['arm']}_{p['draw']}"
            k, g = kind(p["arm"]), group_of(p["arm"])
            stg = stagings(k, first, n)
            if p.get("by_policy") != stg:
                reasons.append(f"{tag}: stagings {p.get('by_policy')}, not {stg}")
            if p.get("rpr") != plan_counts(g, n):
                reasons.append(f"{tag}: plan counters {p.get('rpr')}, not {plan_counts(g, n)} (binding)")
            if not bpf_ok(k, p.get("bpf"), n):
                reasons.append(f"{tag}: BPF counters {p.get('bpf')} (binding)")
            if not cache_ok(k, p.get("cache"), g):
                reasons.append(f"{tag}: index cache {p.get('cache')} (binding)")
            if s == 0 and (p.get("grads_vs_ref") or {}).get("cosine") is None:
                reasons.append(f"step 0 {p['arm']}_{p['draw']}: no gradient comparison")
            first = False
    return reasons[:40]


def med(xs):
    return statistics.median(xs)


def walls(speed, arms):
    """{(arm, draw): [wall at each timed step]}."""
    out = {(a, d): [] for a in arms for d in "ab"}
    for st in speed["steps"][WARM:]:
        for p in st["presentations"]:
            if p["arm"] in arms:
                out[(p["arm"], p["draw"])].append(p["wall_s"])
    return out


def _timed(speed, arm, key):
    return [p.get(key) for st in speed["steps"][WARM:] for p in st["presentations"] if p["arm"] == arm]


def self_pair(W, arm):
    return med([b / a for a, b in zip(W[(arm, "a")], W[(arm, "b")])])


def pair(W, num, den):
    """S per draw: the median over the timed steps of num's wall over den's (above 1: den is faster)."""
    return {x: med([p / q for p, q in zip(W[(num, x)], W[(den, x)])]) for x in "ab"}


def q1(speed):
    """Q1: off1 over bpfx1, BPF's P2 rule (the self-pairs first)."""
    W = walls(speed, ("off1", "bpfx1"))
    sp = {a: self_pair(W, a) for a in ("off1", "bpfx1")}
    S = pair(W, "off1", "bpfx1")
    if not all(SELF_LO <= v <= SELF_HI for v in sp.values()):
        return {"verdict": "UNTESTED", "why": "self-pairs", "self_pairs": sp, "S": S}
    v = "LICENSED" if min(S.values()) >= BAR else ("SLOWER" if max(S.values()) <= SLOWER else "NO_GAIN")
    return {"verdict": v, "S": S, "bar": BAR, "self_pairs": sp}


def speed_report(speed):
    """REPORTING: per block every arm's self-pair, every registered pair's S per draw, BPF's D and hidden fractions, the
    prefetch stall and slack, the timed median walls."""
    out = {}
    for g, arms in BLOCKS:
        W = walls(speed, arms)
        taus = [m["sync"] / 1e3 for m in _timed(speed, f"off{g}", "mean_copy_ms") if m and "sync" in m]
        tau = med(taus) if taus else None
        D = PREFETCHED * tau if tau else None
        pairs = {}
        for num, den in PAIRS:
            S = pair(W, f"{num}{g}", f"{den}{g}")
            d = {x: med([p - q for p, q in zip(W[(f"{num}{g}", x)], W[(f"{den}{g}", x)])]) for x in "ab"}
            pairs[f"{num}/{den}"] = {"S": S, "S_min": min(S.values()), "d_s": d,
                                     "h": {x: d[x] / D if D else None for x in "ab"}}
        rep = {"self_pairs": {a: self_pair(W, a) for a in arms}, "pairs": pairs, "tau_s": tau, "D_s": D,
               "median_wall_s": {a: med(W[(a, "a")] + W[(a, "b")]) for a in arms}}
        for k in ("bpf", "bpfx"):
            stall = [v for v in _timed(speed, f"{k}{g}", "stall_ms") if v is not None]
            slack = [v for v in _timed(speed, f"{k}{g}", "slack_ms") if v is not None]
            rep[f"{k}_stall_ms_median"] = med(stall) if stall else None
            rep[f"{k}_slack_ms_median"] = med(slack) if slack else None
        out[str(g)] = rep
    return out


def _bwd(p):
    u = (p.get("uploads") or {}).get("backward")
    if not isinstance(u, dict) or u.get("staged") is None or u.get("overflow") is None:
        return None
    return u["staged"] + u["overflow"]


def p2(speed):
    """P2: every cache arm's backward uploads nothing; every other arm's uploads something, in every timed presentation."""
    bad, empty = [], []
    for st in speed["steps"][WARM:]:
        for p in st["presentations"]:
            b = _bwd(p)
            tag = f"step {st['step']} {p['arm']}_{p['draw']}"
            if b is None:
                return {"verdict": "UNTESTED", "why": f"{tag}: no upload counts"}
            if caches(kind(p["arm"])) and b != 0:
                bad.append(f"{tag}: {b}")
            elif not caches(kind(p["arm"])) and b < 1:
                empty.append(tag)
    if bad:
        return {"verdict": "FALSIFIED", "where": bad[:8], "n": len(bad)}
    if empty:
        return {"verdict": "UNTESTED", "why": "a flag-off arm's backward made no upload (nothing to remove)",
                "where": empty[:8]}
    return {"verdict": "HELD"}


def uploads_report(speed):
    """REPORTING: per arm the medians over its timed presentations of the forward's and the backward's uploads."""
    out = {}
    for arm in ARMS:
        pres = [p for st in speed["steps"][WARM:] for p in st["presentations"] if p["arm"] == arm]
        rows = [(p.get("uploads") or {}) for p in pres]
        out[arm] = {}
        for ph in ("forward", "backward"):
            out[arm][ph] = {}
            for k in UPLOAD_KEYS:
                xs = [r[ph][k] for r in rows if isinstance(r.get(ph), dict) and r[ph].get(k) is not None]
                out[arm][ph][k] = med(xs) if xs else None
    return out


def _mean_sites(recs):
    """{"forward"|"backward": {site: {"count", "ints"}}}: each site's mean count and integers per record, or None."""
    recs = [r for r in recs if isinstance(r, dict)]
    if not recs:
        return None
    out = {"forward": {}, "backward": {}}
    for ph in out:
        acc = {}
        for r in recs:
            for site, (c, ints) in (r.get(ph) or {}).items():
                a = acc.setdefault(site, [0, 0])
                a[0] += c
                a[1] += ints
        out[ph] = {k: {"count": v[0] / len(recs), "ints": v[1] / len(recs)} for k, v in acc.items()}
    return out


def sites_report(census, probe):
    """Amendment 2, A2.5 and Amendment 3, A3.1 (REPORTING): the upload sites, read only in the census (one presentation per
    arm) and the probe (per step of each arm), never in a timed or profiled presentation."""
    c = (census or {}).get("arms") or {}
    p = (probe or {}).get("arms") or {}
    return {"census": {arm: _mean_sites([(c.get(arm) or {}).get("sites")]) for arm in ARMS},
            "probe": {t: _mean_sites([st.get("sites") for st in (p.get(t) or {}).get("steps", [])]) for t in PROBE_TAGS},
            "read": {"census": (census or {}).get("site_reader"), "probe": (probe or {}).get("site_reader")}}


def _busy_recs(busy, arm):
    recs = ((busy or {}).get("arms") or {}).get(arm)
    return recs if isinstance(recs, list) else []


def _B(busy, arm):
    """The median busy time of an arm's profiled presentations, or None unless all PROFILED exist without error."""
    recs = _busy_recs(busy, arm)
    if len(recs) != PROFILED or any(r.get("error") or r.get("busy_s") is None for r in recs):
        return None
    return med([r["busy_s"] for r in recs])


def _P(busy, arm):
    """The median prefetch copy time of an arm's profiled presentations, or None unless all PROFILED made 47 prefetches."""
    recs = _busy_recs(busy, arm)
    if len(recs) != PROFILED or any(r.get("error") or (r.get("by_policy") or {}).get("prefetch") != PREFETCHED
                                    or r.get("prefetch_copy_s") is None for r in recs):
        return None
    return med([r["prefetch_copy_s"] for r in recs])


def q2(busy):
    """Q2: B(off1) - B(bpfx1) >= 0.5 x P, P the median prefetch copy time of bpfx1's profiled presentations."""
    b_off, b_x, P = _B(busy, "off1"), _B(busy, "bpfx1"), _P(busy, "bpfx1")
    if b_off is None or b_x is None:
        return {"verdict": "UNTESTED", "why": "a profiled presentation of off1 or bpfx1 is missing or raised"}
    if P is None or P <= 0:
        return {"verdict": "UNTESTED", "why": "bpfx1's prefetch copy time is missing, not 47 copies, or not positive",
                "P_s": P}
    drop = b_off - b_x
    return {"verdict": "HELD" if drop >= Q2_SHARE * P else "FALSIFIED", "drop_s": drop, "P_s": P,
            "bar_s": Q2_SHARE * P, "B_s": {"off1": b_off, "bpfx1": b_x}}


def _tmed(traces, key, sub=None):
    xs = [(t.get(key) or {}).get(sub) if sub else t.get(key) for t in traces]
    xs = [x for x in xs if isinstance(x, (int, float))]
    return med(xs) if xs else None


def _by_size(traces):
    """The trace's uploads by size (Amendment 2, A2.5): per size bucket the median over the profiled presentations."""
    keys = sorted({b for t in traces for b in (t.get("by_size") or {})}, key=int)
    return {b: {f: med([((t.get("by_size") or {}).get(b) or {}).get(f, 0) for t in traces])
                for f in ("n", "issued_while_prefetch_ran", "behind_a_prefetch")} for b in keys} if traces else None


def busy_report(busy, speed):
    """REPORTING: per arm B, compute and B over its timed median wall; per moe_group each arm's drop from off against
    0.5 x P(bpfx); the upload trace's medians; the host's class from B(off1) over off1's timed median wall."""
    if busy is None:
        return {"class": None, "why": "no busy record"}
    out = {"arms": {}, "drops": {}, "warm_profiler": busy.get("warm_profiler"), "error": busy.get("error")}
    timed = {}
    if speed is not None and speed.get("steps"):
        for _, arms in BLOCKS:
            W = walls(speed, arms)
            for a in arms:
                xs = W[(a, "a")] + W[(a, "b")]
                timed[a] = med(xs) if xs else None
    for arm in ARMS:
        recs = [r for r in _busy_recs(busy, arm) if not r.get("error")]
        B = _B(busy, arm)
        comp = [r["compute_s"] for r in recs if r.get("compute_s") is not None]
        tr = [r.get("trace") or {} for r in recs]
        out["arms"][arm] = {
            "n_profiled": len(recs), "B_s": B, "compute_s": med(comp) if comp else None,
            "timed_median_wall_s": timed.get(arm), "B_over_timed": B / timed[arm] if B is not None and timed.get(arm)
            else None, "profiled_wall_s": med([r["wall_s"] for r in recs]) if recs else None,
            "P_s": _P(busy, arm) if prefetches(kind(arm)) else None,
            "trace": {"n_small": _tmed(tr, "n_small"), "behind_a_prefetch": _tmed(tr, "behind_a_prefetch"),
                      "issued_while_prefetch_ran": _tmed(tr, "issued_while_prefetch_ran"),
                      "wait_ms_median": _tmed(tr, "wait_ms", "median"), "wait_ms_total": _tmed(tr, "wait_ms", "total"),
                      "over_1ms": _tmed(tr, "wait_ms", "over_1ms"), "bytes_median": _tmed(tr, "bytes", "median"),
                      "bytes_max": _tmed(tr, "bytes", "max"), "errors": sum(1 for t in tr if t.get("error")),
                      "by_size": _by_size(tr)}}
    for g, arms in BLOCKS:
        b_off, P = out["arms"][f"off{g}"]["B_s"], _P(busy, f"bpfx{g}")
        out["drops"][str(g)] = {a: {"drop_s": (b_off - out["arms"][a]["B_s"]) if b_off is not None
                                    and out["arms"][a]["B_s"] is not None else None,
                                    "half_P_s": Q2_SHARE * P if P else None} for a in arms[1:]}
    share = out["arms"]["off1"]["B_over_timed"]
    out["class"] = None if share is None else (
        "GPU-bound" if share >= GPU_BOUND else ("host-bound" if share <= HOST_BOUND else "mixed"))
    out["thresholds"] = {"gpu_bound": GPU_BOUND, "host_bound": HOST_BOUND}
    return out


def p1g(speed, arms):
    """One block's step-0 gradients: each other arm's two draws against the block's off_a, within 3x its off_b's spread
    (floor 0.01), cosine 0.999."""
    off = arms[0]
    try:
        p0 = {f"{p['arm']}_{p['draw']}": p.get("grads_vs_ref") for p in speed["steps"][0]["presentations"]
              if p.get("arm") in arms}
        r = (p0[f"{off}_b"] or {}).get("max_rel")
        others = {f"{a}_{d}": p0[f"{a}_{d}"] for a in arms[1:] for d in "ab"}
        if r is None or any(v is None or v.get("max_rel") is None or v.get("cosine") is None for v in others.values()):
            raise KeyError("incomplete")
    except (KeyError, TypeError, IndexError, AttributeError):
        return {"verdict": "UNTESTED", "why": "the step-0 comparisons are missing"}
    bar = max(G_REL_FACTOR * r, G_REL_FLOOR)
    ok = all(v["max_rel"] <= bar and v["cosine"] >= G_COS for v in others.values())
    return {"verdict": "HELD" if ok else "FALSIFIED", "bar_max_rel": bar, "off_b_max_rel": r,
            "arms": {k: {"max_rel": v["max_rel"], "cosine": v["cosine"]} for k, v in others.items()}}


def p1s(speed, arms):
    """One block, every step: off_a and off_b agree (control), and every other arm-draw equals off_a's bits."""
    off = arms[0]
    if speed is None or not speed.get("steps"):
        return {"verdict": "UNTESTED", "why": "no speed record"}
    bad, seen = [], 0
    for st in speed["steps"]:
        h = {f"{p['arm']}_{p['draw']}": tuple(p.get("losses_hex") or ()) for p in st.get("presentations", [])
             if "error" not in p and p.get("arm") in arms}
        if f"{off}_a" in h and f"{off}_b" in h and h[f"{off}_a"] != h[f"{off}_b"]:
            return {"verdict": "UNTESTED", "why": f"step {st['step']}: {off}_a and {off}_b differ (the forward does not "
                                                  "repeat itself)"}
        if f"{off}_a" in h:
            seen += 1
            bad += [f"step {st['step']} {k}" for k in h if not k.startswith(f"{off}_") and h[k] != h[f"{off}_a"]]
    if not seen:
        return {"verdict": "UNTESTED", "why": "no step of this block ran"}
    return {"verdict": "FALSIFIED", "where": bad[:8]} if bad else {"verdict": "HELD"}


def p3(speed, g, arms):
    """One block, per draw: the largest timed-step allocated peak of bpfx minus bpf's, and of idx minus off's (bar 16 MiB)."""
    steps = [st for st in (speed or {}).get("steps", [])[WARM:] if len(st.get("presentations") or []) == PER_STEP
             and all("peak_alloc" in p for p in st["presentations"])]
    if not steps:
        return {"verdict": "UNTESTED", "why": "no timed step with every peak"}
    peak = {}
    for st in steps:
        for p in st["presentations"]:
            if p["arm"] in arms:
                k = (p["arm"], p["draw"])
                peak[k] = max(peak.get(k, 0), p["peak_alloc"])
    if any((a, x) not in peak for a in arms for x in "ab"):
        return {"verdict": "UNTESTED", "why": "an arm-draw of this block has no timed peak"}
    d = {f"{c}-{b}": {x: peak[(f"{c}{g}", x)] - peak[(f"{b}{g}", x)] for x in "ab"}
         for c, b in (("bpfx", "bpf"), ("idx", "off"))}
    worst = max(v for dd in d.values() for v in dd.values())
    return {"verdict": "HELD" if worst <= MEM_BAR else "FALSIFIED", "delta_bytes": d, "bar_bytes": MEM_BAR}


def _probe_binding(tag, rec, n=N_LAYERS):
    g, k = int(tag[1]), tag.split("_")[1]
    bad = []
    for st in rec.get("steps", []):
        if st.get("guarded"):
            continue                                   # a library guard ran in this call (BPF's P1 rule 1)
        cold = st.get("step") == 0
        w = f"{tag} step {st.get('step')}"
        if st.get("rpr") != plan_counts(g, n):
            bad.append(f"{w}: plans {st.get('rpr')} not {plan_counts(g, n)}")
        if st.get("by_policy") != stagings(k, cold, n):
            bad.append(f"{w}: stagings {st.get('by_policy')} not {stagings(k, cold, n)}")
        if not bpf_ok(k, st.get("bpf"), n):
            bad.append(f"{w}: BPF {st.get('bpf')}")
        if not cache_ok(k, st.get("cache"), g):
            bad.append(f"{w}: index cache {st.get('cache')}")
    return bad


def _seq(rec):
    return [(tuple(s.get("losses_hex", ())), s.get("grad_sha")) for s in rec.get("steps", [])], rec.get("adapter_sha_end")


def _identity(arms, g, n=N_LAYERS):
    tags = [f"P{g}_{m}" for m in PROBE_KINDS]
    for t in tags:
        r = arms.get(t)
        if r is None:
            return {"verdict": "UNTESTED", "reason": f"{t} missing"}
        if r.get("error"):
            return {"verdict": "UNTESTED", "reason": f"{t} raised {r['error']}"}
        if len(r.get("steps", [])) != PROBE_STEPS or r.get("adapter_sha_end") is None:
            return {"verdict": "UNTESTED", "reason": f"{t}: {len(r.get('steps', []))} steps or no end fingerprint"}
        if r.get("adapter_sha_at_start") != arms[tags[0]].get("adapter_sha_at_start"):
            return {"verdict": "UNTESTED", "reason": f"{t} did not start from the snapshot"}
    bind = sum((_probe_binding(t, arms[t], n) for t in tags), [])
    if bind:
        return {"verdict": "UNTESTED", "reason": "the probe's binding failed", "binding": bind[:8]}
    ref = arms[f"P{g}_off_1"]
    if _seq(arms[f"P{g}_off_2"]) != _seq(ref):
        return {"verdict": "UNTESTED", "reason": "the control does not reproduce itself (off_1 != off_2)"}
    diff = [t for t in tags if "_off_" not in t and _seq(arms[t]) != _seq(ref)]
    return {"verdict": "FALSIFIED", "reason": f"{diff} differ from off_1 in bytes"} if diff else {"verdict": "HELD"}


def probe_reads(probe, n=N_LAYERS):
    """P1 (moe_group 1), P1x (moe_group 4) and P4 (held-out after the moe_group 1 arms)."""
    if probe is None or probe.get("error"):
        why = "the probe record is missing" if probe is None else f"the probe did not run: {probe['error']}"
        u = {"verdict": "UNTESTED", "reason": why}
        return u, dict(u), dict(u)
    arms = probe.get("arms") or {}
    p1, p1x = _identity(arms, 1, n), _identity(arms, 4, n)
    tags = [f"P1_{m}" for m in PROBE_KINDS]
    hx = {t: (arms.get(t) or {}).get("heldout_hex") for t in tags}
    if any(arms.get(t) is None or arms[t].get("error") or hx[t] is None for t in tags):
        p4 = {"verdict": "UNTESTED", "reason": "a moe_group 1 arm or its held-out loss is missing"}
    elif hx["P1_off_1"] != hx["P1_off_2"]:
        p4 = {"verdict": "UNTESTED", "reason": "the control's held-out losses differ"}
    else:
        p4 = {"verdict": "HELD" if len(set(hx.values())) == 1 else "FALSIFIED", "hex": hx}
    return p1, p1x, p4


def rss_report(recs):
    """Amendment 1, A1.2 (REPORTING): the peak, anonymous and file-backed resident memory after the speed run and after
    the probe."""
    return {k: {f: (recs.get(k) or {}).get(f) for f in ("peak_rss_bytes", "rss_anon_bytes", "rss_file_bytes")}
            for k in ("speed", "probe")}


def reduce(recs, n=N_LAYERS):
    out = {"reasons": []}
    out["P1"], out["P1x"], out["P4"] = probe_reads(recs["probe"], n)
    out["rss"] = rss_report(recs)
    if recs["warmup"] is None:
        out.update(verdict="VOID", reasons=["the warm-up record is missing"])
        return out
    if recs["speed"] is not None:
        for g, arms in BLOCKS:
            out[f"P1g_{g}"], out[f"P1s_{g}"], out[f"P3_{g}"] = (p1g(recs["speed"], arms), p1s(recs["speed"], arms),
                                                               p3(recs["speed"], g, arms))
    out["busy"] = busy_report(recs.get("busy"), recs["speed"])
    r1 = section1({k: v for k, v in recs.items() if k != "busy"})
    if r1:
        out.update(verdict="VOID", reasons=r1)
        return out
    raised = first_raise(recs)
    if raised is not None:
        v, why = section2(raised)
        out.update(verdict=v, reasons=[why])
        return out
    r34 = section3(recs["warmup"], n) + section4(recs["census"], recs["speed"], n)
    if r34:
        out.update(verdict="VOID", reasons=r34)
        return out
    out["verdict"] = "VALID"
    c = recs["census"]["arms"]
    out["census"] = {"flagged_syncs": {a: c[a]["flagged_syncs"] for a in ARMS}}
    out["Q1"] = q1(recs["speed"])
    out["Q2"] = q2(recs.get("busy"))
    out["P2"] = p2(recs["speed"])
    out["speed"] = speed_report(recs["speed"])
    out["uploads"] = uploads_report(recs["speed"])
    out["sites"] = sites_report(recs["census"], recs["probe"])
    return out


# ------------------------------------------------------------------------------------------------------- self-test --

WALLS = {"off1": 1.45, "bpf1": 1.45, "bpfx1": 1.20, "idx1": 1.45, "off4": 1.10, "bpf4": 1.10, "bpfx4": 0.90, "idx4": 1.10}
BUSY = {"off1": 1.5, "bpf1": 1.5, "bpfx1": 1.25, "idx1": 1.5, "off4": 1.125, "bpf4": 1.125, "bpfx4": 0.875,
        "idx4": 1.125}
P_COPY = 0.25


def _fake(walls=None, peak_extra=None, mean_copy_ms=6.0, cos_on=0.99992, rel_on=0.02, rel_offb=0.021, busy=None,
          bwd_uploads=None):
    """A VALID reading: walls per arm (seconds), step-to-step jitter, the registered order and counters."""
    walls = walls or dict(WALLS)
    peak_extra = 2 * 2 ** 20 if peak_extra is None else peak_extra
    busy = busy or dict(BUSY)
    bwd_uploads = bwd_uploads or {"off": 180, "bpf": 180, "bpfx": 0, "idx": 0}
    versions = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "gnf4": "0.51.0",
                "gnf4_commit": PINS["gnf4_commit"], "e4b": "0.59.0", "e4b_commit": "a" * 40, "e4b_sha_env": "a" * 40,
                "model_revision": PINS["model_revision"], "gpu": "NVIDIA GeForce RTX 5090", "cc": [12, 0],
                "cublas_workspace_config": ":4096:8"}
    common = {"versions": versions, "recipe": copy.deepcopy(RECIPE), "n_fast": 48, "n_offloaded": 48,
              "ckpt": {"layers": 48, "skipped": None, "mode": "reentrant"}, "adapter_sha_snapshot": "s"}
    zero = dict.fromkeys(BPF_KEYS, 0)
    steady = {**zero, "issued": 47, "consumed": 47, "ready": 30, "in_flight": 17, "backward_sync": 1}
    learn = {**zero, "linked": 47, "backward_sync": 48}

    def cache(arm):
        return {"steps": 1, "trimmed": 300, "capacity": CAPACITY[group_of(arm)]} if caches(kind(arm)) else \
            {"steps": 0, "trimmed": 0, "capacity": CAPACITY[1]}

    def ups(arm):
        return {"forward": {"staged": 190, "overflow": 0, "hits": 400, "misses": 190},
                "backward": {"staged": bwd_uploads[kind(arm)], "overflow": 0, "hits": 500, "misses": 0}}

    def bpf_of(arm):
        return dict(steady if prefetches(kind(arm)) else zero)

    calls = []
    for arm in ARMS:
        k = kind(arm)
        c = {"arm": arm, "bpf": bpf_of(arm), "cache": cache(arm), "uploads": ups(arm)}
        if k == "off":
            c.update(stagings=336, by_policy={"sync": 336})
        elif arm == "bpf1":
            c.update(stagings=96, by_policy={"sync": 96}, bpf=dict(learn))
        else:
            c.update(stagings=96, by_policy=stagings(k, True))
        calls.append(c)
    warm = {**common, "calls": calls, "error": None}
    def sites(arm):
        return {"forward": {"nf4_grouped.build_group_tiles@128": [48, 50000]},
                "backward": {} if caches(kind(arm)) else {"nf4_grouped.build_group_tiles@32": [48, 160000]}}

    census = {**common, "arms": {arm: {"flagged_syncs": 209, "by_policy": stagings(kind(arm), True), "bpf": bpf_of(arm),
                                       "rpr": plan_counts(group_of(arm)), "cache": cache(arm), "uploads": ups(arm),
                                       "sites": sites(arm)} for arm in ARMS}, "error": None, "site_reader": True}
    steps = []
    first = True
    for s in range(STEPS):
        jit = 0.001 * (s % 3) + (0.2 if (s // 6) % 2 else 0.0)
        pres = []
        for pos, (arm, draw) in enumerate(order(s)):
            k = kind(arm)
            p = {"position": pos + 1, "arm": arm, "draw": draw, "moe_group": group_of(arm),
                 "wall_s": walls[arm] * (1 + jit), "losses_hex": [f"0x1.{s % 9}{group_of(arm)}p+0"] * 4,
                 "by_policy": stagings(k, first), "peak_alloc": 8 * 2 ** 30 + (STAGING_BYTES if prefetches(k) else 0)
                 + (peak_extra if caches(k) else 0), "peak_reserved": 9 * 2 ** 30,
                 "rpr": plan_counts(group_of(arm)), "bpf": bpf_of(arm), "cache": cache(arm), "uploads": ups(arm),
                 "sites": {"forward": {}, "backward": {}},
                 "mean_copy_ms": {"sync": mean_copy_ms} if not prefetches(k) else {"sync": mean_copy_ms, "prefetch": 6.1},
                 "stall_ms": 1.0 if prefetches(k) else 0.0, "slack_ms": 200.0 if prefetches(k) else 0.0}
            first = False
            if s == 0:
                p["grads_vs_ref"] = {"cosine": 1.0, "max_rel": 0.0} if (k, draw) == ("off", "a") else (
                    {"cosine": 0.99992, "max_rel": rel_offb} if k == "off" else {"cosine": cos_on, "max_rel": rel_on})
            pres.append(p)
        steps.append({"step": s, "presentations": pres})
    speed = {**common, "steps": steps, "error": None, "adapter_sha_at_start": "s", "peak_rss_bytes": 87_700_074_496,
             "rss_anon_bytes": 30 * 2 ** 30, "rss_file_bytes": 50 * 2 ** 30}

    def prof(arm):
        k = kind(arm)
        return {"wall_s": walls[arm] * 1.1, "busy_s": busy[arm], "compute_s": 0.88, "n_device_records": 50000,
                "source": "kineto_results", "by_policy": stagings(k, False),
                "prefetch_copy_s": P_COPY if prefetches(k) else None,
                "trace": {"n_small": 100 if not caches(k) else 50, "behind_a_prefetch": 47 if k == "bpf" else 0,
                          "issued_while_prefetch_ran": 47 if k == "bpf" else 0,
                          "wait_ms": {"median": 0.01, "max": 6.0, "total": 280.0, "over_1ms": 47},
                          "bytes": {"min": 512, "median": 1024, "max": 1536},
                          "by_size": {"4096": {"n": 50, "issued_while_prefetch_ran": 47 if k == "bpf" else 0,
                                               "behind_a_prefetch": 47 if k == "bpf" else 0}}}}
    busy_rec = {**common, "error": None, "warm_profiler": {"error": None},
                "arms": {arm: [prof(arm) for _ in range(PROFILED)] for arm in ARMS}}
    parms = {}
    for t in PROBE_TAGS:
        g, k = int(t[1]), t.split("_")[1]
        parms[t] = {"tag": t, "adapter_sha_at_start": "h0", "adapter_sha_end": f"h1{g}",
                    "steps": [{"step": i, "losses_hex": [f"0x1.{g}p+0"] * 4, "grad_sha": f"g{g}{i}",
                               "rpr": plan_counts(g), "bpf": dict(steady if prefetches(k) else zero),
                               "cache": cache(f"{k}{g}"), "by_policy": stagings(k, i == 0), "guarded": False,
                               "sites": sites(f"{k}{g}")}
                              for i in range(PROBE_STEPS)]}
        if g == 1:
            parms[t]["heldout_hex"] = "0x1.1p+0"
    probe = {**common, "error": None, "arms": parms, "site_reader": True, "peak_rss_bytes": 87_700_074_496, "rss_anon_bytes": 1,
             "rss_file_bytes": 2}
    return {"warmup": warm, "census": census, "speed": speed, "busy": busy_rec, "probe": probe}


def _pres(r, s, arm, draw=None):
    return next(p for p in r["speed"]["steps"][s]["presentations"] if p["arm"] == arm and (draw is None or p["draw"] == draw))


def _dig(d, path):
    for k in path.split("."):
        d = (d or {}).get(k)
    return d


def self_test():
    cases = []

    def case(name, recs, want, **kv):
        got = reduce(copy.deepcopy(recs))
        ok = got["verdict"] == want and all(_dig(got, k) == v for k, v in kv.items())
        cases.append(name)
        assert ok, (name, want, kv, got["verdict"], got.get("reasons"), {k: _dig(got, k) for k in kv})
        return got

    assert order(0)[:8] == [("off1", "a"), ("bpf1", "a"), ("idx1", "a"), ("bpfx1", "a"),
                            ("bpfx1", "b"), ("idx1", "b"), ("bpf1", "b"), ("off1", "b")]
    assert stagings("off", True) == {"sync": 96} == stagings("idx", True)
    assert stagings("bpfx", False) == {"sync": 48, "prefetch": 47} == stagings("bpf", False)
    assert CAPACITY == {1: 1920, 4: 1200} and MEM_BAR == 16_777_216 and plan_counts(4)["reused"] == 48
    cases.append("counts")
    v = case("the pair gains, the copies hide: LICENSED, HELD", _fake(), "VALID", **{
        "Q1.verdict": "LICENSED", "Q2.verdict": "HELD", "P2.verdict": "HELD", "P1.verdict": "HELD",
        "P1x.verdict": "HELD", "P4.verdict": "HELD", "P1g_1.verdict": "HELD", "P1g_4.verdict": "HELD",
        "P1s_1.verdict": "HELD", "P1s_4.verdict": "HELD", "P3_1.verdict": "HELD", "P3_4.verdict": "HELD",
        "busy.class": "GPU-bound"})
    assert abs(v["Q1"]["S"]["a"] - 1.45 / 1.20) < 1e-9
    assert (v["Q2"]["drop_s"], v["Q2"]["P_s"], v["Q2"]["bar_s"]) == (0.25, 0.25, 0.125)
    assert abs(v["speed"]["1"]["pairs"]["off/bpf"]["S_min"] - 1.0) < 1e-9
    assert abs(v["speed"]["4"]["pairs"]["off/bpfx"]["S"]["a"] - 1.10 / 0.90) < 1e-9
    assert v["uploads"]["bpfx1"]["backward"]["staged"] == 0 and v["uploads"]["bpf1"]["backward"]["staged"] == 180
    assert v["busy"]["arms"]["bpf1"]["trace"]["behind_a_prefetch"] == 47 and v["rss"]["speed"]["rss_file_bytes"] > 0
    assert v["busy"]["drops"]["1"]["bpfx1"] == {"drop_s": 0.25, "half_P_s": 0.125}
    assert v["sites"]["census"]["bpf1"]["backward"] == {"nf4_grouped.build_group_tiles@32": {"count": 48, "ints": 160000}}
    assert v["sites"]["census"]["bpfx1"]["backward"] == {} and v["sites"]["read"] == {"census": True, "probe": True}
    assert v["sites"]["probe"]["P1_idx_1"]["backward"] == {} and "sites" not in v["uploads"]["bpf1"]
    assert v["busy"]["arms"]["bpf1"]["trace"]["by_size"]["4096"]["behind_a_prefetch"] == 47
    assert v["census"]["flagged_syncs"]["off1"] == 209
    # Q1
    case("no gain", _fake({**WALLS, "bpfx1": 1.40}), "VALID", **{"Q1.verdict": "NO_GAIN"})
    w = {**WALLS, "off1": 1.5, "bpfx1": 1.5 / 1.05}
    case("1.05 exactly", _fake(w), "VALID", **{"Q1.verdict": "LICENSED"})
    case("1.04", _fake({**w, "bpfx1": 1.5 / 1.04}), "VALID", **{"Q1.verdict": "NO_GAIN"})
    case("slower", _fake({**w, "bpfx1": 1.56}), "VALID", **{"Q1.verdict": "SLOWER"})
    for arm, want in (("bpfx1", "UNTESTED"), ("off1", "UNTESTED"), ("bpf1", "LICENSED")):
        r = _fake()
        for st in r["speed"]["steps"]:
            for p in st["presentations"]:
                if p["arm"] == arm and p["draw"] == "b":
                    p["wall_s"] *= 1.03
        case(f"a {arm} self-pair at 1.03", r, "VALID", **{"Q1.verdict": want})
    r = _fake()
    _pres(r, 5, "off1", "a")["wall_s"] *= 3
    case("one outlier presentation", r, "VALID", **{"Q1.verdict": "LICENSED"})
    # Q2
    case("no overlap: FALSIFIED", _fake(busy={**BUSY, "bpfx1": 1.45}), "VALID", **{"Q2.verdict": "FALSIFIED"})
    case("the drop at half P exactly: HELD", _fake(busy={**BUSY, "bpfx1": 1.375}), "VALID", **{"Q2.verdict": "HELD"})
    case("just under half P: FALSIFIED", _fake(busy={**BUSY, "bpfx1": 1.375 + 2 ** -10}), "VALID",
         **{"Q2.verdict": "FALSIFIED"})
    r = _fake()
    r["busy"]["arms"]["bpfx1"] = r["busy"]["arms"]["bpfx1"][:2]
    case("two profiled bpfx1: UNTESTED", r, "VALID", **{"Q2.verdict": "UNTESTED"})
    r = _fake()
    r["busy"]["arms"]["off1"][1] = {"error": {"type": "RuntimeError", "message": "cupti"}}
    case("a profiled off1 raised: UNTESTED", r, "VALID", **{"Q2.verdict": "UNTESTED", "Q1.verdict": "LICENSED"})
    r = _fake()
    r["busy"]["arms"]["bpfx1"][0]["by_policy"] = {"sync": 95}
    case("a profiled bpfx1 without its prefetches: UNTESTED", r, "VALID", **{"Q2.verdict": "UNTESTED"})
    r = _fake()
    for x in r["busy"]["arms"]["bpfx1"]:
        x["prefetch_copy_s"] = 0.0
    case("P zero: UNTESTED", r, "VALID", **{"Q2.verdict": "UNTESTED"})
    r = _fake()
    r["busy"] = None
    case("no busy record: Q2 UNTESTED, no class", r, "VALID", **{"Q2.verdict": "UNTESTED", "busy.class": None})
    r = _fake()
    r["busy"]["arms"]["idx4"] = [{"error": {"type": "RuntimeError", "message": "x"}}]
    case("a REPORTING arm's profile raised: Q2 still read", r, "VALID", **{"Q2.verdict": "HELD"})
    r = _fake()
    r["busy"]["arms"]["bpf1"][0]["trace"] = {"error": {"type": "OSError", "message": "disk"}}
    v = case("a trace raised: REPORTING only", r, "VALID", **{"Q2.verdict": "HELD"})
    assert v["busy"]["arms"]["bpf1"]["trace"]["errors"] == 1
    # the host's class: B(off1) over off1's timed median wall
    case("host-bound", _fake(busy={**BUSY, "off1": 0.6}), "VALID", **{"busy.class": "host-bound"})
    case("mixed", _fake(busy={**BUSY, "off1": 1.2}), "VALID", **{"busy.class": "mixed"})
    # P2
    case("a cache arm uploads in its backward: FALSIFIED", _fake(bwd_uploads={"off": 180, "bpf": 180, "bpfx": 2, "idx": 0}),
         "VALID", **{"P2.verdict": "FALSIFIED", "Q1.verdict": "LICENSED"})
    case("a flag-off arm uploads nothing: UNTESTED", _fake(bwd_uploads={"off": 0, "bpf": 180, "bpfx": 0, "idx": 0}),
         "VALID", **{"P2.verdict": "UNTESTED"})
    r = _fake()
    _pres(r, 9, "idx4", "b")["uploads"]["backward"]["overflow"] = 1
    case("an overflow upload in a cache arm: FALSIFIED", r, "VALID", **{"P2.verdict": "FALSIFIED"})
    r = _fake()
    del _pres(r, 9, "idx4", "b")["uploads"]
    case("upload counts missing: UNTESTED", r, "VALID", **{"P2.verdict": "UNTESTED"})
    # section 1
    for k, bad in (("torch", "2.9.0+cu128"), ("gnf4_commit", "b" * 40), ("model_revision", "c" * 40),
                   ("cublas_workspace_config", None), ("e4b_sha_env", "b" * 40)):
        r = _fake()
        for rec in r.values():
            rec["versions"] = dict(rec["versions"], **{k: bad})
        case(f"off-pin {k}", r, "VOID")
    r = _fake()
    r["speed"]["versions"] = dict(r["speed"]["versions"], transformers="5.27.1")
    case("mixed stacks", r, "VOID")
    r = _fake()
    r["speed"]["recipe"] = dict(r["speed"]["recipe"], profiled=1)
    case("another recipe (one profiled presentation)", r, "VOID")
    for key, val in (("n_fast", 47), ("n_offloaded", 0), ("ckpt", {"layers": 48, "mode": "offload"})):
        r = _fake()
        r["census"][key] = val
        case(f"{key} = {val}", r, "VOID")
    r = _fake()
    r["warmup"] = None
    case("the warm-up missing", r, "VOID", **{"P1.verdict": "HELD"})
    # section 2
    for arm, want in (("bpfx1", "REFUSED_MEMORY"), ("idx4", "REFUSED_MEMORY"), ("bpf1", "VOID"), ("off4", "VOID")):
        r = _fake()
        r["warmup"]["error"] = {"arm": arm, "type": OOM, "message": "x"}
        r["census"] = r["speed"] = None
        case(f"an OOM in the warm-up's {arm}", r, want, **{"P1.verdict": "HELD"})
    r = _fake()
    r["warmup"]["error"] = {"arm": "idx1", "type": "IndexCacheUnavailableError", "message": "x"}
    case("the cache refused", r, "VOID")
    r = _fake()
    r["speed"]["steps"] = r["speed"]["steps"][:5]
    r["speed"]["error"] = {"arm": "bpfx4", "draw": "a", "step": 4, "type": OOM, "message": "x"}
    v = case("a bpfx4 OOM in the speed run", r, "REFUSED_MEMORY")
    assert v["P3_1"]["verdict"] == "HELD" and v["P1s_4"]["verdict"] == "HELD"
    # section 3
    r = _fake()
    r["warmup"]["calls"][1]["bpf"]["issued"] = 47
    case("the warm-up's bpf1 issued (it should only learn)", r, "VOID")
    r = _fake()
    r["warmup"]["calls"][2]["by_policy"] = {"sync": 96}
    case("the warm-up's bpfx1 did not prefetch", r, "VOID")
    r = _fake()
    r["warmup"]["calls"][3]["by_policy"] = stagings("bpf", True)
    case("the warm-up's idx1 prefetched", r, "VOID")
    r = _fake()
    r["warmup"]["calls"][4]["stagings"] = 96
    case("the warm-up's off4 without XMB's guard", r, "VOID")
    r = _fake()
    r["warmup"]["calls"][7]["cache"]["capacity"] = 1920
    case("the warm-up's idx4 at moe_group 1's capacity", r, "VOID")
    r = _fake()
    r["warmup"]["calls"][0]["cache"]["steps"] = 1
    case("the warm-up's off1 widened the memo", r, "VOID")
    r = _fake()
    r["warmup"]["calls"].reverse()
    case("warm-up order", r, "VOID")
    # section 4
    r = _fake()
    r["census"]["arms"]["idx1"]["cache"]["steps"] = 0
    case("the census's idx1 without the cache", r, "VOID")
    r = _fake()
    del r["census"]["arms"]["bpf4"]
    case("the census missing an arm", r, "VOID")
    r = _fake()
    r["speed"]["steps"].pop()
    case("33 steps", r, "VOID")
    r = _fake()
    r["speed"]["steps"][3]["presentations"].pop()
    case("a step of fifteen presentations", r, "VOID")
    r = _fake()
    p = r["speed"]["steps"][9]["presentations"]
    p[0], p[8] = p[8], p[0]
    case("a step with its blocks crossed", r, "VOID")
    r = _fake()
    r["speed"]["steps"][0]["presentations"][0]["by_policy"] = {"sync": 95}
    case("first presentation warm", r, "VOID")
    r = _fake()
    _pres(r, 7, "bpfx4", "a")["cache"] = {"steps": 0, "trimmed": 0, "capacity": 960}
    case("binding: a bpfx4 presentation without the cache", r, "VOID")
    r = _fake()
    _pres(r, 7, "bpf1", "a")["cache"]["steps"] = 1
    case("binding: a bpf1 presentation with the cache", r, "VOID")
    r = _fake()
    _pres(r, 7, "idx1")["bpf"]["issued"] = 47
    case("binding: idx1 issued a prefetch", r, "VOID")
    r = _fake()
    _pres(r, 11, "bpfx4")["rpr"] = plan_counts(1)
    case("binding: moe_group 1's plan counts at 4", r, "VOID")
    r = _fake()
    del _pres(r, 0, "idx4", "a")["grads_vs_ref"]
    case("a step-0 comparison missing", r, "VOID", **{"P1g_4.verdict": "UNTESTED", "P1g_1.verdict": "HELD"})
    # P1g, P1s, P3
    case("P1g: a gross gradient difference", _fake(rel_on=0.2), "VALID",
         **{"P1g_1.verdict": "FALSIFIED", "P1g_4.verdict": "FALSIFIED"})
    r = _fake()
    _pres(r, 0, "idx1", "b")["grads_vs_ref"] = {"cosine": 0.99, "max_rel": 0.02}
    case("P1g: a low cosine in idx1 only", r, "VALID", **{"P1g_1.verdict": "FALSIFIED", "P1g_4.verdict": "HELD"})
    case("P1g: the floor when off_b repeats exactly", _fake(rel_offb=0.0, rel_on=0.009), "VALID",
         **{"P1g_1.verdict": "HELD"})
    case("P1g: past the floor", _fake(rel_offb=0.0, rel_on=0.011), "VALID", **{"P1g_1.verdict": "FALSIFIED"})
    r = _fake()
    _pres(r, 12, "idx4", "b")["losses_hex"] = ["x"] * 4
    case("P1s FALSIFIED at g = 4 by idx4", r, "VALID", **{"P1s_4.verdict": "FALSIFIED", "P1s_1.verdict": "HELD"})
    r = _fake()
    _pres(r, 12, "off1", "b")["losses_hex"] = ["x"] * 4
    case("P1s control fails at g = 1", r, "VALID", **{"P1s_1.verdict": "UNTESTED"})
    case("P3 at 16 MiB + 1", _fake(peak_extra=MEM_BAR + 1), "VALID", **{"P3_1.verdict": "FALSIFIED"})
    case("P3 at 16 MiB", _fake(peak_extra=MEM_BAR), "VALID", **{"P3_1.verdict": "HELD", "P3_4.verdict": "HELD"})
    r = _fake(peak_extra=0)
    _pres(r, 20, "idx1", "a")["peak_alloc"] += MEM_BAR + 1
    case("P3: idx over off past the bar", r, "VALID", **{"P3_1.verdict": "FALSIFIED", "P3_4.verdict": "HELD"})
    # the probe
    r = _fake()
    r["probe"]["arms"]["P1_idx_1"]["steps"][2]["grad_sha"] = "x"
    case("P1 FALSIFIED by idx", r, "VALID", **{"P1.verdict": "FALSIFIED", "P1x.verdict": "HELD"})
    r = _fake()
    r["probe"]["arms"]["P4_bpfx_2"]["adapter_sha_end"] = "x"
    case("P1x FALSIFIED by bpfx_2", r, "VALID", **{"P1x.verdict": "FALSIFIED", "P1.verdict": "HELD"})
    r = _fake()
    r["probe"]["arms"]["P1_off_2"]["adapter_sha_end"] = "x"
    case("P1 control does not reproduce", r, "VALID", **{"P1.verdict": "UNTESTED"})
    r = _fake()
    r["probe"]["arms"]["P4_idx_1"]["steps"][1]["cache"]["steps"] = 0
    case("P1x binding: the cache did not run", r, "VALID", **{"P1x.verdict": "UNTESTED"})
    r = _fake()
    r["probe"]["arms"]["P1_bpfx_1"]["heldout_hex"] = "0x1.2p+0"
    case("P4 FALSIFIED", r, "VALID", **{"P4.verdict": "FALSIFIED"})
    r = _fake()
    r["probe"]["arms"]["P1_off_2"]["heldout_hex"] = "0x1.2p+0"
    case("P4 control", r, "VALID", **{"P4.verdict": "UNTESTED"})
    r = _fake()
    r["probe"] = {**{k: r["probe"][k] for k in r["probe"] if k != "arms"}, "error": {"type": "RuntimeError", "message": "d"}}
    case("the probe refused", r, "VALID", **{"P1.verdict": "UNTESTED", "P1x.verdict": "UNTESTED", "P4.verdict": "UNTESTED"})
    print(f"bix_reduce self-test OK ({len(cases)} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dir")
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    v = reduce(_load(a.dir))
    with open(a.out, "w") as f:
        json.dump(v, f, indent=1, sort_keys=True, default=str)
    show = {k: (v.get(k) or {}).get("verdict") if isinstance(v.get(k), dict) else v.get(k)
            for k in ("verdict", "Q1", "Q2", "P2", "P1", "P1x", "P1g_1", "P1g_4", "P1s_1", "P1s_4", "P3_1", "P3_4", "P4")}
    show["host_class"] = (v.get("busy") or {}).get("class")
    print("BIX_VERDICT " + json.dumps({**show, "reasons": v.get("reasons", [])[:6]}, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
