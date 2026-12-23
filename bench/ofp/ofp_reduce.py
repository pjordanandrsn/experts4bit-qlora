#!/usr/bin/env python3
"""ofp_reduce.py -- lane OFP's registered rules (bench/ofp/OFP-PREREG.md) over the scripts' records. Reads what is there:
a missing record makes its verdicts UNTESTED, never a pass. Writes ``verdict.json``.

    python ofp_reduce.py DIR
"""
import json
import os
import re
import statistics as st
import sys

LONG_STEPS, LONG_CYCLE = 480, 16        # Q1: the registered run, whole or not at all
HOLDS, SLOWS = 1.02, 1.05               # Q1: late over early step time at equal content
SELF = (0.98, 1.02)                     # Q1: odd against even cycles of the middle third; outside, the host is too noisy
CLOCK_DROP = 0.05                       # Q1: a median SM clock this much lower late in the run is the card's, not e4b's
LEAK_DEVICE, LEAK_HOST = 16 << 20, 256 << 20
P_ARMS, P_TOKENS = ("stock_full", "lm1", "lm4"), (512, 1024, 2048, 4096)        # Q2: the twelve registered cells
MB_ROWS = 2                             # Q2: rows a micro-batch
LAYER = 339_738_624                     # Q2: one staged layer in bytes; a step that staged one peaked at more than this
ESTIMATES = ("shipped", "terms", "group")
SPLIT = ("kernel_s", "copy_only_s", "idle_s")
#: micro-batches an expert call may take, by arm; 0 is the stock loop. ofp_common.ARMS holds the same.
GROUP = {"stock_full": 0, "stock_exact": 0, "lm1": 1, "lm4": 4}
SHAPE = (48, 4)                         # offloaded layers and micro-batches of every step on the card
UNREAD = "no binding record"
#: a step's requested bytes are at least this share of its allocated ones, and an allocator that ran out had at least this share of the card
SHARE = 0.9
UNITS = {"bytes": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
_SIZE = r"(\d+(?:\.\d+)?) (bytes|KiB|MiB|GiB)"
OOM = re.compile(rf"CUDA out of memory\. Tried to allocate {_SIZE}\. GPU 0 has a total capacity of {_SIZE} of which "
                 rf".*Of the allocated memory {_SIZE} is allocated by PyTorch, "
                 rf".*?and {_SIZE} is reserved by PyTorch but unallocated", re.S)
#: the estimates registered in OFP-PREREG.md, bytes, by tokens: shipped (every arm), terms (lm1, lm4), group (lm4); lm1's group is
#: its terms. Computed with PR 2319 on grouped-nf4-gemm 0.52.0 (ofp_common.release_priced) and CUBLAS_WORKSPACE_CONFIG=:4096:8,
#: which the estimator reads and ofp_run.sh sets.
FROZEN = {512: (8_479_600_704, 9_121_329_280, 9_121_329_280), 1024: (9_669_341_248, 10_613_059_712, 10_613_059_712),
          2048: (8_634_396_736, 10_182_094_976, 11_979_092_096), 4096: (9_464_606_784, 12_220_264_576, 16_328_585_344)}
WARMUP_S = 0.10                         # Q3: a full expert cache must save at least this over the first eight tokens
FIRST_TOKENS = 8


def real(x, whole=False):
    """A finite positive number: not a bool, a string, a NaN or an infinity. ``whole``: an int, as every byte count is."""
    return type(x) in ((int,) if whole else (int, float)) and 0 < x < float("inf")


def finite(x):
    """Zero or :func:`real`: what a loss, a time share or a byte count of nothing may read."""
    return real(x) or (type(x) in (int, float) and x == 0)


def binding_error(rec, on_cuda):
    """Why a step was not the arm it is named for, or None. For an arm's second and later steps: the first one also runs the
    one-time guards and learns the prefetch links. With L layers and M micro-batches (exact-row copies are recorded as ``routed``):

    - ``lm1``/``lm4``: L-1 prefetch copies, L or L+1 blocking ones (one more when no layer was resident at the start), no other;
    - ``lm4`` also: 2L grouped expert calls over 2LM micro-batches, one in the forward and one in the recompute a layer; every
      other arm none, since layer-major counts them only when it groups;
    - ``stock_full``: blocking copies only, from 2L-1 to 2L a micro-batch;
    - ``stock_exact``: routed copies only, at least L a micro-batch.
    A CPU step records no copies; there only the prefetch and grouping counters are checked."""
    arm, n, m, by = rec["arm"], rec["layers"], rec["micro_batches"], rec["by_policy"] or {}
    group = min(GROUP[arm], m)
    if rec["bpf"]["consumed"] != (n - 1 if group else 0):
        return f"{arm}: {rec['bpf']['consumed']} prefetched layers used, of {n} layers"
    calls = {"dispatches": 2 * n * -(-m // group), "micro_batches": 2 * n * m} if group > 1 else {"dispatches": 0, "micro_batches": 0}
    if rec["xmb"] != calls:
        return f"{arm}: grouped expert calls {rec['xmb']}, not {calls}"
    if not on_cuda:
        return None
    if group:
        ok = set(by) == {"sync", "prefetch"} and by["prefetch"] == n - 1 and by["sync"] in (n, n + 1)
    elif arm == "stock_full":
        ok = set(by) == {"sync"} and (2 * n - 1) * m <= by["sync"] <= 2 * n * m
    else:
        ok = set(by) == {"routed"} and by["routed"] >= n * m
    return None if ok else f"{arm}: copies by policy {by} over {n} layers and {m} micro-batches"


def recount(rec):
    """``(binding error, None)`` of a registered step on a card, worked out again from its raw counters, or ``(None, why)`` it cannot
    be."""
    try:
        shape = (rec["layers"], rec["micro_batches"])
        counts = [*shape, rec["bpf"]["consumed"], *rec["xmb"].values(), *rec["by_policy"].values()]
        if all(type(x) is int for x in counts):
            return (binding_error(rec, True), None) if shape == SHAPE else (None, f"{shape} layers and micro-batches, registered {SHAPE}")
    except (KeyError, TypeError, AttributeError):
        pass
    return None, "raw counters missing or not counts"


def bound(rec, stated):
    """:func:`recount`, refused where the binding the script ``stated`` beside the counters is not the one they give."""
    err, why = recount(rec)
    if not why and (type(stated) is not type(err) or stated != err):
        return None, f"binding stated {stated!r}, by its counters {err!r}"
    return err, why


def _by_pos(steps, cycles):
    out = {}
    for r in steps:
        if r["cycle"] in cycles:
            out.setdefault(r["pos"], []).append(r["wall_s"])
    return {k: st.median(v) for k, v in out.items()}


def ratio(steps, late, early):
    """The median, over cycle positions, of a position's late median wall over its early one."""
    a, b = _by_pos(steps, late), _by_pos(steps, early)
    return st.median(a[k] / b[k] for k in a if k in b)


def long_problem(rec):
    """Why the long run is not the registered one, or None: every step there, in order, of arm lm1, with a wall and a loss."""
    steps = rec["long"]
    if len(steps) != LONG_STEPS or rec.get("cycle") != LONG_CYCLE:
        return f"{len(steps)} steps in cycles of {rec.get('cycle')}, registered {LONG_STEPS} in cycles of {LONG_CYCLE}"
    for i, r in enumerate(steps):
        if type(r) is not dict or r.get("arm") != "lm1" or [r.get("step"), r.get("pos"), r.get("cycle")] != [i, i % LONG_CYCLE, i // LONG_CYCLE]:
            return f"step {i} is not step {i} of lm1"
        if not real(r.get("wall_s")):
            return f"step {i} has no wall time ({r.get('wall_s')!r})"
        if not finite(r.get("loss")):
            return f"step {i} has no finite loss ({r.get('loss')!r})"
    return None


def long_binding(rec):
    """``(errors, why)`` over the steps that are there: the binding errors that a step's counters give and the script listed, whatever
    else cannot be read; and why the steps cannot all be read, or None."""
    if type(rec.get("long")) is not list or type(rec.get("binding")) is not list:
        return [], "no list of steps" if type(rec.get("long")) is not list else UNREAD
    errors, unread = [], []
    for i, r in enumerate(rec["long"]):
        err, why = recount(r)
        errors += [err] if err else []
        unread += [f"step {i}: {why}"] if why else []
    if rec["binding"] != errors:
        unread.append(f"{len(rec['binding'])} binding errors stated, by the counters {len(errors)}: {errors[:1] or rec['binding'][:1]}")
    return [e for e in errors if e in rec["binding"]], unread[0] if unread else None


def q1_sustained(rec):
    if not rec or rec.get("smoke") is not False:
        return {"verdict": "UNTESTED", "why": "no long run on a card"}
    errors, bad = long_binding(rec)
    if errors:
        return {"verdict": "VOID", "why": errors[:3]}
    bad = bad or long_problem(rec)
    if bad:
        return {"verdict": "UNTESTED", "why": bad}
    steps, size, n = rec["long"], LONG_CYCLE, LONG_STEPS // LONG_CYCLE
    third = (n - 1) // 3                                    # cycle 0 is the warm-up
    early, mid, late = range(1, 1 + third), range(1 + third, n - third), range(n - third, n)
    d = ratio(steps, late, early)
    own = ratio(steps, [c for c in mid if c % 2], [c for c in mid if not c % 2])
    clock = []
    for block in (early, late):
        gpu = [r.get("gpu") for r in steps if r["cycle"] in block]
        mhz = [g["sm_mhz"] for g in gpu if type(g) is dict and real(g.get("sm_mhz"))]
        clock.append(st.median(mhz) if mhz else None)
    out = {"complete": True, "late_over_early": d, "self_ratio": own, "clock_mhz": clock, "cycles": n}
    dev = [[r.get("allocated_after") for r in part] for part in (steps[size:2 * size], steps[-size:])]
    host = [steps[2 * size - 1].get("rss_anon_bytes"), steps[-1].get("rss_anon_bytes")]
    if all(real(x, whole=True) for x in dev[0] + dev[1] + host):
        out["device_growth"], out["host_growth"] = max(dev[1]) - max(dev[0]), host[1] - host[0]
        out["memory"] = "GROWS" if out["device_growth"] > LEAK_DEVICE or out["host_growth"] > LEAK_HOST else "FLAT"
    else:
        out["memory"] = "UNTESTED"
    if not SELF[0] <= own <= SELF[1]:
        return {**out, "verdict": "UNTESTED", "why": "odd and even cycles disagree: the host is too noisy"}
    v = "HOLDS" if d <= HOLDS else "SLOWS" if d >= SLOWS else "UNCLEAR"
    if v == "SLOWS" and (None in clock or clock[1] < clock[0] * (1 - CLOCK_DROP)):
        return {**out, "verdict": "UNTESTED", "why": "the card's clock fell with the step time, or was not read"}
    return {**out, "verdict": v}


def row_problem(r):
    """Why a row of the ``where`` table is left out, or None."""
    if type(r) is not dict or type(r.get("arm")) is not str or type(r.get("shape")) is not str or r.get("kind") not in ("timed", "profiled"):
        return "not a row"
    name = f"{r['arm']} {r['shape']} {r['kind']}"
    err, why = bound(r, r.get("binding", UNREAD))
    if err or why:
        return f"{name}: {err or why}"
    nums = [r.get("staged_bytes"), r.get("loss"), *([r.get(k) for k in SPLIT] if r["kind"] == "profiled" else [])]
    if not real(r.get("wall_s")) or not all(finite(x) for x in nums):
        return f"{name}: a time, a loss or a byte count is unread"
    return None


def q1_where(rec):
    """REPORTING: each arm's wall and its split, by shape; exact rows against whole layers in bytes and in seconds. A row that
    was not its arm, or holds an unread number, is left out and named under ``dropped``."""
    out, dropped, rows = {}, [], (rec or {}).get("where")
    for r in rows if type(rows) is list else []:
        why = row_problem(r)
        if why:
            dropped.append(why)
        else:
            out.setdefault(r["shape"], {}).setdefault(r["arm"], []).append(r)
    tab = {}
    for shape, arms in out.items():
        tab[shape] = {}
        for a, rs in arms.items():
            t, p = [r for r in rs if r["kind"] == "timed"], [r for r in rs if r["kind"] == "profiled"]
            if t:
                tab[shape][a] = {"wall_s": st.median(r["wall_s"] for r in t), "staged_bytes": st.median(r["staged_bytes"] for r in t),
                                 "n": len(t),
                                 **{k: st.median(r[k] for r in p) if p else None for k in SPLIT}}
        f, e = tab[shape].get("stock_full"), tab[shape].get("stock_exact")
        if f and e and f["staged_bytes"]:
            tab[shape]["exact_over_full"] = {k: e[k] / f[k] for k in ("wall_s", "staged_bytes")}
    return {**tab, "dropped": dropped}


def oom_bytes(text, total):
    """What PyTorch had allocated plus the request that failed, from the allocator's own message. None for any other text, for one
    about a card of another size (the message rounds it to two decimals), and when those two and what PyTorch held unused come to
    under ``SHARE`` of the card: something else had the rest."""
    m = OOM.match(text) if type(text) is str else None
    if not m:
        return None
    tried, card, held, unused = (float(m[i]) * UNITS[m[i + 1]] for i in (1, 3, 5, 7))
    return tried + held if abs(card - total) < 0.01 * UNITS[m[4]] and held + unused <= total and tried + held + unused >= SHARE * total else None


def state(c, total):
    """What became of a cell: exactly one of ``measured``, ``oom`` (the allocator's message, the card PyTorch's own) and
    ``skipped`` (why), else None."""
    has = [k for k in ("measured", "oom", "skipped") if k in c]
    ok = {"measured": lambda x: True, "oom": lambda x: oom_bytes(x, total), "skipped": lambda x: type(x) is str and x.strip()}
    return has[0] if len(has) == 1 and ok[has[0]](c[has[0]]) else None


def cells_problem(rec):
    """Why part P's record cannot be one ``ofp_peak.py`` wrote on a card, or None. An out-of-memory error ends that script's run:
    nothing is skipped before it, everything after it is, and every cell is still listed, by name and in order."""
    cells = rec.get("cells")
    if rec.get("smoke") is not False or type(cells) is not list or not cells or not all(type(c) is dict for c in cells):
        return "no cells read on a card"
    if not real(rec.get("device_total"), whole=True):
        return f"the card's memory reads {rec.get('device_total')!r}"
    states = [state(c, rec["device_total"]) for c in cells]
    end = states.index("oom") if "oom" in states else len(states)
    if "skipped" in states[:end] or any(s != "skipped" for s in states[end + 1:]):
        return "cells skipped with no out-of-memory error of PyTorch's own before them, or read after one"
    listed = [tuple(x if type(x) in (str, int) else None for x in (c.get("arm"), c.get("tokens"), c.get("row_tokens"))) for c in cells]
    arms = ("stock_full", "stock_exact", "lm1", "lm4")
    full = [[(a, t, t // MB_ROWS) for t in P_TOKENS for a in some] for some in (arms, P_ARMS)]      # with #2319 installed, without
    if "oom" in states and listed not in full:
        return "an out-of-memory error in a record that does not list every cell in order"
    return None


def cell_peak(same, arm, tokens, total):
    """``(requested peak, None)`` of a cell, or ``(None, why)``. ``same`` is every record that claims to be this cell."""
    if len(same) != 1:
        return None, "missing" if not same else f"recorded {len(same)} times"
    c = same[0]
    if type(c.get("row_tokens")) is not int or c["row_tokens"] * MB_ROWS != tokens:
        return None, f"row_tokens {c.get('row_tokens')!r}"
    if state(c, total) in ("oom", "skipped"):
        return None, "out of memory" if state(c, total) == "oom" else "skipped"
    m = c.get("measured")
    if state(c, total) is None or type(m) is not dict or m.get("arm") != arm:
        return None, "no measurement of this arm"
    err, why = bound(m, c.get("binding", UNREAD))
    if err or why:
        return None, err or why
    if not finite(m.get("loss")):
        return None, f"loss {m.get('loss')!r}"
    req, alloc, reserved = (m.get(k) for k in ("peak_requested", "peak_alloc", "peak_reserved"))
    if not all(real(x, whole=True) for x in (req, alloc, reserved)):
        return None, f"peaks {req!r}, {alloc!r}, {reserved!r}"
    if not (LAYER < req <= alloc <= reserved <= total and req >= SHARE * alloc):       # what the allocator's counters must satisfy
        return None, f"peaks that cannot be: requested {req}, allocated {alloc}, reserved {reserved}"
    return req, None


def cell_binding(rec):
    """The binding errors of the registered cells that are there, each stated by the script and given by the cell's own counters,
    whatever else of the record cannot be read."""
    cells, names = rec.get("cells"), [(a, t) for a in P_ARMS for t in P_TOKENS]
    if rec.get("smoke") is not False or type(cells) is not list:
        return []
    mine = [c for c in cells if type(c) is dict and (c.get("arm"), c.get("tokens")) in names]
    return [err for c in mine for err in [bound(c.get("measured"), c.get("binding", UNREAD))[0]] if err]


def frozen(arm, tokens):
    shipped, terms, group = FROZEN[tokens]
    return dict(zip(ESTIMATES, (shipped,) * 3 if arm.startswith("stock") else (shipped, terms, group if arm == "lm4" else terms)))


def q2_peak(rec):
    """Over the twelve registered cells. COVERS: at every one the estimate is at least the requested peak. SHORT: at one it is
    not. UNTESTED: the part is not whole, or an out-of-memory error left a cell unread and none is short. VOID, before either: a
    registered cell was not its arm. ``complete``, whole: every registered cell was read, or PyTorch ran out of memory and only the cells from there on
    are not, and the box computed the registered estimates. The exact-row cells are REPORTING."""
    bad = cell_binding(rec or {})
    if bad:
        return {**{n: {"verdict": "VOID", "why": bad[:3]} for n in ESTIMATES}, "complete": False, "unread": {}}
    why = cells_problem(rec or {})
    if why:
        return {**{n: {"verdict": "UNTESTED"} for n in ESTIMATES}, "complete": False, "unread": {"all": why}}
    by, total = {}, rec["device_total"]
    for c in rec["cells"]:
        if type(c.get("tokens")) is int:
            by.setdefault(f"{c.get('arm')}@{c['tokens']}", []).append(c)

    def read(k, arm, tokens):
        """The cell's peak, or why it is not read; a wrong estimate means that something else was priced."""
        peak, no = cell_peak(by.get(k, []), arm, tokens, total)
        if no in (None, "out of memory", "skipped") and by[k][0].get("estimate") != frozen(arm, tokens):
            return None, "the estimates are not the registered ones"
        return peak, no
    keys = [(f"{a}@{t}", a, t) for a in P_ARMS for t in P_TOKENS]
    cells = {k: read(k, a, t) for k, a, t in keys}
    out = {"unread": {k: no for k, (_, no) in cells.items() if no}, "reporting": {}}
    for t in P_TOKENS:
        peak, no = read(f"stock_exact@{t}", "stock_exact", t)
        out["reporting"][f"stock_exact@{t}"] = no or frozen("stock_exact", t)["shipped"] - peak
    out["complete"] = set(out["unread"].values()) <= {"out of memory", "skipped"}
    for n in ESTIMATES:
        margins, short, blind = {}, [], []
        for k, a, t in keys:
            e, (peak, no) = frozen(a, t)[n], cells[k]
            if peak is not None:
                margins[k] = e - peak
            if peak is not None and e < peak:
                short.append(k)
            elif no == "out of memory" and e < SHARE * oom_bytes(by[k][0]["oom"], total):
                short.append(k + " (out of memory)")        # PyTorch asked for more than the estimate, rounding set aside
            elif no:
                blind.append(k)
        out[n] = {"verdict": "UNTESTED" if not out["complete"] or (blind and not short) else "SHORT" if short else "COVERS",
                  "short": short, "unread": blind, "margin_bytes": margins}
    return out


def q3_cold(rec):
    kids = [c for c in (rec or {}).get("children") or []]
    if not kids or rec.get("smoke"):
        return {"warmup": {"verdict": "UNTESTED"}}
    out = {}
    tr = [c for c in kids if c["kind"] == "train" and c["arm"] in ("cold", "warm")]
    for arm in ("cold", "warm"):
        ks = [c for c in tr if c["arm"] == arm]
        if ks:
            steady = [st.median(s["wall_s"] for s in c["steps"][3:]) for c in ks]
            out[f"train_{arm}"] = {"load_s": st.median(c["load_s"] for c in ks), "steady_s": st.median(steady),
                                   "first_step_s": st.median(c["steps"][0]["wall_s"] for c in ks),
                                   "excess_s": st.median(sum(s["wall_s"] - q for s in c["steps"][:3]) for c, q in zip(ks, steady)),
                                   "guard_s": st.median(c["guard_step"]["wall_s"] - q for c, q in zip(ks, steady))}
    saved = []
    for c in kids:
        if c["kind"] != "decode" or c["arm"] == "fill":
            continue
        r = {x["name"]: x for x in c["runs"]}
        if len({tuple(r[n]["tokens"]) for n in ("empty", "same_prompt", "other_prompt")}) != 1:
            return {**out, "warmup": {"verdict": "VOID", "why": "the cache's state changed the tokens"}}
        if not r["same_prompt"]["misses"] < r["empty"]["misses"]:
            return {**out, "warmup": {"verdict": "VOID", "why": "a filled cache missed as often as an empty one"}}
        first = {n: r[n]["prompt_s"] + sum(r[n]["token_s"][:FIRST_TOKENS]) for n in r}
        saved.append({"same": first["empty"] - first["same_prompt"], "other": first["empty"] - first["other_prompt"],
                      "first_use": first["first_use"] - first["empty"]})
    if not saved:
        return {**out, "warmup": {"verdict": "UNTESTED"}}
    best = st.median(s["same"] for s in saved)
    return {**out, "warmup": {"verdict": "WORTH_BUILDING" if best >= WARMUP_S else "NOT_WORTH_BUILDING", "best_saving_s": best,
                              "other_prompt_saving_s": st.median(s["other"] for s in saved),
                              "first_use_excess_s": st.median(s["first_use"] for s in saved)}}


def q4_gdn(rec):
    if not rec or rec.get("smoke") or not rec.get("cells"):
        return {"verdict": "UNTESTED"}
    return {"verdict": "NOTHING_TO_FUSE" if rec["quantized_in_mixer"] == 0 else "BOUNDARY_EXISTS",
            "shares": [{k: c[k] for k in ("rows", "prefill_share", "decode_share", "prefill_hook_cost", "decode_hook_cost")}
                       for c in rec["cells"]]}


def gate(v):
    """Whether the box may go on, by part: ``OK``, else why not. A part that was not read whole never passes for one that was."""
    p, s = v["q2"], v["q1_sustained"]
    return {"P": "VOID: " + str(p["shipped"]["why"]) if p["shipped"]["verdict"] == "VOID"
            else "OK" if p["complete"] else f"INCOMPLETE: {p['unread']}",
            "S": "VOID: " + str(s["why"]) if s["verdict"] == "VOID" else "OK" if s.get("complete") else f"INCOMPLETE: {s['why']}"}


def reduce(recs):
    recs = {k: r for k, r in recs.items() if type(r) is dict}
    v = {"q1_sustained": q1_sustained(recs.get("sustain")), "q1_where": q1_where(recs.get("sustain")),
         "q2": q2_peak(recs.get("peak")), "q3": q3_cold(recs.get("cold")), "q4": q4_gdn(recs.get("gdn"))}
    return {**v, "gate": gate(v)}


def main(argv=None):
    d = (argv or sys.argv[1:])[0]
    recs = {}
    for n in ("sustain", "peak", "cold", "gdn"):
        if os.path.exists(os.path.join(d, n + ".json")):
            with open(os.path.join(d, n + ".json")) as f:
                recs[n] = json.load(f)
    v = reduce(recs)
    tmp = os.path.join(d, "verdict.json.tmp")
    with open(tmp, "w") as f:
        json.dump(v, f, indent=1)
    os.replace(tmp, os.path.join(d, "verdict.json"))
    print(json.dumps({"q1": v["q1_sustained"]["verdict"], "q2": {k: v["q2"][k]["verdict"] for k in ESTIMATES}, "gate": v["gate"]})[:600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
