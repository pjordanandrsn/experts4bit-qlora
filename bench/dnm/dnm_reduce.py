#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM: is a training step on long micro-batches shorter when the experts' frozen weights are decoded once a call, and when the attention gets no padding mask that it
does not need? Its pins, arms and rules, and the reading (DNM-PREREG.md, DNM-AMENDMENT-1.md for the losses, DNM-AMENDMENT-2.md for arm E, DNM-AMENDMENT-3.md for the arms as they are built and the
experts' adapters over nine pairs). Standard library only: the box asks the same functions which cycles count.

    dnm_reduce.py score FOLDER    dnm_reading.json, and the verdict on the last line"""
import json
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "wholeruns")]
import whole_exact as X  # noqa: E402

# -- the pins ----------------------------------------------------------------------------------------------------------------------------------------
PLAN, AMENDED, SECOND, THIRD, OPEN = "DNM-PREREG.md", "DNM-AMENDMENT-1.md", "DNM-AMENDMENT-2.md", "DNM-AMENDMENT-3.md", ()       # a box is refused while anything is open
#: the settings that the development box of the whole runs chose for e4b
SETTINGS = {"micro_tokens": 4096, "accum": 2, "attn_4bit": True, "keep_layers_under_gb": 30}
LONG, BARE = {"GNF4_DECODED_FROM_ROWS": "on"}, {"E4B_TRAIN_PAD_MASK": "0"}
#: {arm: (the switches it sets, whether its long calls are decoded once, whether the attention gets the padding mask)}. The switches are the packages' own (Amendment 3)
ARMS = {"A": ({}, False, True), "B": (LONG, True, True), "C": ({**LONG, **BARE}, True, False), "E": (BARE, False, False)}
LAYERS, ROWS_SEED = 48, 1

# -- the times ----------------------------------------------------------------------------------------------------------------------------------------
UPDATES, BLOCKS = 4, 8                                     # updates a turn; the blocks of the trial's updates, each with its own rows
ORDERS = ("ABEC", "BCAE", "CEBA", "EACB")                  # every arm once at every place, and once behind every other
WARM, CYCLES, MORE = 2, 16, 8                              # cycles before the count; those that the reading wants; how many a noisy host may add
SIZES, EACH_SIZE, PAIRS = (512, 1024, 2048), 4, 8          # the shorter micro-batches: their token budgets, how many of each, turns of A and B on them
FOREIGN = 12.0                                             # cores of the host that others use, the median of a cycle's updates
ENOUGH = 12                                                # counted cycles below which no time is read
SHARE = 0.03                                               # of A's time: what a change has to save to be worth its place
ALIKE, ALIKE_MEAN = 0.10, 0.03                             # how far an arm's loss may lie from A's on the same rows: of one update, and in the mean
T95 = {3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646, 15: 2.1314, 16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860, 21: 2.0796, 22: 2.0739, 23: 2.0687, 24: 2.0639, 25: 2.0595, 26: 2.0555, 27: 2.0518,
       28: 2.0484, 29: 2.0452, 30: 2.0423, 31: 2.0395}     # two-sided 95 %, by degrees of freedom: six to eight blocks, the eight pairs of a shorter length, or 16 to 32 updates
JUDGED, AS_FAR = 16, 2.0                                   # updates with a loss in fp32 below which that is no reading; how many times A's mean distance from it an arm's may be
#: what the second box read, ms a micro-batch: the kernels today and with the change, and a whole one of each arm. E's is worked out from it, and the third box ran it
EXPECTED = {"frozen": (554, 327), "attention": (112, 29), "micro-batch": {"A": 1340, "B": 1140, "C": 1037, "E": 1236}}
CLOCK_MHZ = 2700                                           # below it no time is set beside what was expected

# -- the gradients --------------------------------------------------------------------------------------------------------------------------------------
NEAR = 0.03                                                # A's own middle distance from fp32: beyond it the fp32 calculation is not of the same thing
GROUPS = ("experts' adapters", "attention's adapters", "experts' outputs", "attention's outputs", "passed down to the experts' tokens", "passed down to the routing weights", "passed down by the attention")
MANY = 2500                                                # with fewer to compare, the 1 in 100 furthest are no more than the 25 furthest: the 90th of 100 is judged instead
WORSE, UNCLEAR, NEAR_ENOUGH, UNREAD = "WORSE THAN A", "CANNOT TELL", "AS NEAR AS A", "NOT READ"
FURTHER, HIGHER = "FURTHER FROM FP32 THAN A", "HIGHER THAN FP32, AND A IS NOT"

PAYS, LITTLE, NOTHING, COSTS = "PAYS", "PAYS LITTLE", "NOTHING SHOWN", "COSTS TIME"
#: {the change: (the arm without it, the arm with it)}
CHANGES = {"no mask": ("A", "E"), "decoding once": ("A", "B"), "no mask after decoding once": ("B", "C"), "both": ("A", "C")}
DECIDES = ("no mask", "decoding once", "both")             # the changes that this box can give a yes. The other one is read by the same rules and reported
SHORT = ("A", "B")                                         # the arms of the shorter lengths: there the length rule has to keep B's time at A's
KINDS = (("frozen, forward", r"^_gemm_nf4_grouped"), ("frozen, gradient", r"^_dgrad_nf4_grouped"), ("frozen, decoding once", r"^_dequant_groups"), ("frozen, on decoded weights", r"^_grouped_bf16_gemm"),
         ("attention, flash", r"pytorch_flash|flash_(fwd|bwd)"), ("attention, memory-efficient", r"PyTorchMemEffAttention|fmha_"))


# -- the experts' adapters over several pairs of micro-batches (Amendment 3) -----------------------------------------------------------------------------------
PAIRED = ("A", "B")                                        # C has B's experts, and E has A's
NEW, USED = 9, 16                                          # pairs that are read, and how many micro-batches beside the gradients' own two the third box had read before
PAIRS_LEAST, SEEN_IN = 8, 6                                # pairs below which that is no reading; in how many of them an adapter's expert needs a token for its middle distance to count
MIDDLE, OVER = "the middle of the pairs", "expert, over the pairs"
HOLDS, FAILS = "HOLDS", "DOES NOT HOLD"                    # the length rule


def order_of(i):
    """(block, order) of cycle ``i``: sixteen cycles take every block twice, in two different orders, and every order four times."""
    return i % BLOCKS, ORDERS[(i + i // BLOCKS) % len(ORDERS)]


def cores(cycle):
    return statistics.median(x for arm in cycle["arms"].values() for x in arm["foreign"])


def counted(cycles):
    """The cycles that count: every arm of one or none, and no arm's time decides."""
    return [c for c in cycles if cores(c) <= FOREIGN]


def next_cycle(cycles):
    """The number of the next cycle, or None when that is all: sixteen, and again the place in the plan of each that did not count."""
    if len(cycles) < CYCLES:
        return len(cycles)
    have = {c["number"] for c in counted(cycles)}
    lacking = [i for i in range(CYCLES) if i not in have]
    return lacking[(len(cycles) - CYCLES) % len(lacking)] if lacking and len(cycles) < CYCLES + MORE else None


def noisy_from_the_start(warm):
    return len(warm) == WARM and all(cores(c) > FOREIGN for c in warm)


def to_read(cycles):
    """The first counted cycle of each place in the plan."""
    found = {}
    for c in counted(cycles):
        found.setdefault(c["number"], c)
    return [found[i] for i in sorted(found)]


def a_micro_batch(arm):
    return statistics.fmean(arm["ms"]) / SETTINGS["accum"]


def by_block(cycles, worth):
    """One number for each block of rows. Its two cycles have the same rows, so they are no two answers."""
    of = {}
    for c in cycles:
        of.setdefault(c["block"], []).append(worth(c))
    return [statistics.fmean(v) for v in of.values()]


def interval(xs, digits=2):
    m, half = statistics.fmean(xs), T95[len(xs) - 1] * statistics.stdev(xs) / math.sqrt(len(xs))
    return [round(m, digits), round(m - half, digits), round(m + half, digits)]


def says(saved, usual):
    low, high = saved[1], saved[2]
    return PAYS if low >= SHARE * usual else LITTLE if low > 0 else COSTS if high < 0 else NOTHING


# -- the gradients' reading ---------------------------------------------------------------------------------------------------------------------------------
def slices(doc, group, arm):
    """[(name, tokens, size, the arm's distance, A's distance, 0)], as whole_exact.judge takes them."""
    if group == GROUPS[0]:
        return adapters(doc["table"][group], doc["tokens"], arm)
    return [(name, 1, columns["size"], columns[arm], columns["A"], 0) for name, columns in doc["table"][group].items()]


def adapters(table, tokens, arm):
    """The same of the experts' adapters. An expert without a token is left out before a distance is read."""
    out = []
    for name, columns in table.items():
        got = tokens[name.split(".layers.")[1].split(".")[0]]
        out += [(f"{name}[{i}]", got[i], *row, 0) for i, row in enumerate(zip(*(columns[k] for k in ("size", arm, "A")), strict=True)) if got[i]]
    return out


def ghosts(table, tokens):
    return sum(size is not None for name, c in table.items() for size, n in zip(c["size"], tokens[name.split(".layers.")[1].split(".")[0]], strict=True) if not n)


def judge(found):
    """whole_exact's rule. Of a few hundred, one or two far off are no 1 in 100: there the middle one and the 90th of 100 say WORSE, and the furthest ones CANNOT TELL."""
    rows = X.judge(found)
    if len(found) >= MANY:
        return rows
    f, p = (sorted(s[i] for s in found)[math.ceil(0.9 * len(found)) - 1] for i in (3, 4))
    return {"90 of 100 are nearer": {"fast": f, "plain": p, "most": X.WHOLE, "beyond": not f <= X.WHOLE * p}, **{name: r for name, r in rows.items() if name == "the middle one" or r["most"] == X.FEW}}


def number(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def unread(doc):
    """Why the gradients are no reading. An arm's distance is no reason."""
    if not doc:
        return ["no receipt"]
    if doc.get("failed"):
        return [doc["failed"]]
    why = [] if (doc.get("e4b") or {}).get("of_the_kit") is False else ["another e4b than the installed one"]
    stacks, want = doc["table"][GROUPS[0]], dict(zip(GROUPS, (k * LAYERS for k in (4, 8, 2, 2, 2, 2, 2)), strict=True))      # two micro-batches
    why += [f"{len(doc['table'][g])} {g}, {n} expected" for g, n in want.items() if len(doc["table"][g]) < n]
    if len(doc["batches"]) != SETTINGS["accum"] or not all(b["padding"] > 0 for b in doc["batches"]):
        why.append(f"the micro-batches are {doc['batches']}, and both need padding")
    if idle := ghosts(stacks, doc["tokens"]):
        why.append(f"{idle} adapters have a gradient though their expert got no token")
    for g in GROUPS:
        found = slices(doc, g, "A")
        bad = [s[0] for s in found if not number(s[2]) or not number(s[4])]
        if bad:
            why.append(f"{g}: {len(bad)} have none in A or in fp32, first {bad[0]}")
        elif found and not judge(found)["the middle one"]["plain"] <= NEAR:
            why.append(f"{g}: A's middle one is {judge(found)['the middle one']['plain']:.4f} from fp32, {NEAR} at most")
    return why + routes_wrong(doc.get("counts") or {}, doc.get("layer_passes"), doc.get("layer_passes"))


def routes_wrong(counts, passes, padded, arms=tuple(ARMS)):
    """What does not show that an arm was what its name says: its route, its mask as every attention module got it, its chunks. ``passes``: how often a layer's experts went
    backward; each time that is two frozen products, and at least one call of the attention. ``padded``: how many of those were on a micro-batch with padding. Without any,
    transformers itself leaves the mask out, in every arm. ``padded`` is None where the experts ran alone."""
    why = []
    for arm in arms:
        n, (_, once, mask) = counts.get(arm) or {}, ARMS[arm]
        want = {"kernel": 0 if once else 2 * passes, "decoded_dgrad": 2 * passes if once else 0} if passes else None
        if want is None or {k: n.get(k) for k in want} != want or (n.get("decoded_fwd", 0) >= 2 * passes) != once or (not once and n.get("decoded_fwd", 0)):
            why.append(f"{arm}: its counts {n} do not show its route in {passes} passes")
        elif padded is not None and mask_wrong(n, mask, passes, padded):
            why.append(f"{arm}: its attention was to get {'the' if mask else 'no'} mask, and its counts are {n}")
        elif once and n.get("chunks", 0) < n["decoded_fwd"] + n["decoded_dgrad"]:
            why.append(f"{arm}: {n.get('chunks')} chunks for its products, and each has one at the least: {n}")
    return why


def mask_wrong(n, mask, passes, padded):
    return (n.get("masked", 0) < padded or (padded == passes and n.get("unmasked") != 0)) if mask else (n.get("masked") != 0 or n.get("unmasked", 0) < passes)


def pairs_unread(doc):
    """Why the nine pairs are no reading. B's distance is no reason."""
    if not doc:
        return ["the pairs: no receipt"]
    if doc.get("failed"):
        return [f"the pairs: {doc['failed']}"]
    why = [] if (doc.get("e4b") or {}).get("of_the_kit") is False else ["another e4b than the installed one"]
    if len(doc["pairs"]) < PAIRS_LEAST:
        why.append(f"{len(doc['pairs'])} are done, {PAIRS_LEAST} are the least: {doc.get('ended')}")
    if len(doc["planted"]["reads"]) != len(doc["pairs"]) or not all(map(number, doc["planted"]["reads"])):
        why.append(f"the planted fault reads {doc['planted']['reads']}")
    for i, p in enumerate(doc["pairs"], 1):
        found = adapters(p["table"], p["tokens"], "A")
        bad = [s[0] for s in found if not number(s[2]) or not number(s[4])]
        if len(p["table"]) != 4 * LAYERS:
            why.append(f"pair {i}: {len(p['table'])} stacks of adapters, {4 * LAYERS} expected")
        elif idle := ghosts(p["table"], p["tokens"]):
            why.append(f"pair {i}: {idle} adapters have a gradient though their expert got no token")
        elif bad or not found:
            why.append(f"pair {i}: {len(bad)} have none in A or in fp32, first {(bad or ['all'])[0]}")
        elif not judge(found)["the middle one"]["plain"] <= NEAR:
            why.append(f"pair {i}: A's middle one is {judge(found)['the middle one']['plain']:.4f} from fp32, {NEAR} at most")
    return [f"the pairs: {w}" for w in why + routes_wrong(doc.get("counts") or {}, doc.get("layer_passes"), None, PAIRED)]


def middles(doc, arm="B"):
    """[(name, pairs, 1, the arm's middle distance, A's, 0)] of every adapter whose expert got a token in enough of the pairs, and the names of the others. A gradient that it lacks
    has no distance, and over_pairs() names it."""
    of = {}
    for p in doc["pairs"]:
        for s in adapters(p["table"], p["tokens"], arm):
            of.setdefault(s[0], []).extend([s] if number(s[3]) else [])
    return [(name, len(v), 1.0, *(statistics.median(s[i] for s in v) for i in (3, 4)), 0) for name, v in of.items() if len(v) >= SEEN_IN], [name for name, v in of.items() if len(v) < SEEN_IN]


def told(judged):
    """{what: {the rule's row: [the arm's distance, A's]}}"""
    return {g: rows if "missing" in rows else {k: [round(r["fast"], 5), round(r["plain"], 5)] for k, r in rows.items()} for g, rows in judged.items()}


def broad(rows):
    """The bars that rest on many adapters: 1.5 times."""
    return {name: r for name, r in rows.items() if r["most"] == X.WHOLE}


def over_pairs(doc, many, arm="B"):
    """{what is judged: the rule's rows} of the arm's experts' adapters: each one's middle distance by every bar, and each pair by itself by the bars that rest on many of them."""
    out = {}
    for i, p in enumerate(doc["pairs"], 1):
        found = adapters(p["table"], p["tokens"], arm)
        missing = [s[0] for s in found if not number(s[3])]
        out[f"{GROUPS[0]}, pair {i}"] = {"missing": missing[:5]} if missing else broad(judge(found))
    return {**out, f"{GROUPS[0]}, {MIDDLE}": judge(many)}


def beside_the_rule(doc, many, few, arm="B"):
    """What the nine pairs say beyond the verdict."""
    worst = sorted(many, key=lambda s: -s[3] / max(s[4], 1e-9))[:5]
    added = [s for s in adapters(doc.get("added") or {}, {k: [sum(n) for n in zip(*(p["tokens"][k] for p in doc["pairs"]), strict=True)] for k in doc["pairs"][0]["tokens"]}, arm) if number(s[3]) and number(s[4])]
    one = [judge([s for s in adapters(p["table"], p["tokens"], arm) if number(s[3])]) for p in doc["pairs"]]
    return {"pairs": len(doc["pairs"]), "adapters": len(many), "in too few pairs": len(few), f"{arm} more than twice as far as A": sum(s[3] > 2 * s[4] for s in many), f"A more than twice as far as {arm}": sum(s[4] > 2 * s[3] for s in many),
            f"the largest {arm} over A": [[s[0], round(s[3], 5), round(s[4], 5)] for s in worst], f"the furthest of one pair, {arm} over A": [round(r["the furthest"]["fast"] / r["the furthest"]["plain"], 2) for r in one],
            **(told({"the gradients added up": judge(added)}) if added else {})}


def gradients(doc, paired=None):
    """``paired``: the nine pairs' receipt. Without it nothing is said of an arm that decodes once."""
    why = unread(doc)
    if why:
        return {"verdict": UNREAD, "why": why, "arms": {}}
    furthest = {g: max(s[4] for s in slices(doc, g, "A")) for g in GROUPS[:2]}
    seen = {name: {"reads": doc["planted"][name]["reads"], "seen": number(doc["planted"][name]["reads"]) and doc["planted"][name]["reads"] > X.FEW * furthest[g]}
            for name, g in (("expert", GROUPS[0]), ("attention", GROUPS[1]))}
    out, no_pairs = {"verdict": "READ", "why": [], "planted": seen, "arms": {}}, pairs_unread(paired)
    if not no_pairs:
        many, few = middles(paired)
        more, reads = over_pairs(paired, many), statistics.median(paired["planted"]["reads"])
        seen[OVER] = {"reads": reads, "seen": reads > X.FEW * max(s[4] for s in many)}
        out["over the pairs"] = beside_the_rule(paired, many, few)
    for arm in list(ARMS)[1:]:
        once = ARMS[arm][1]
        lacking = no_pairs if once else []
        if arm == "C" and doc["c_unlike_b"]:
            lacking = [*lacking, f"{doc['c_unlike_b']} of the experts' adapters have another gradient than in B, whose pairs were to count for C"]
        if lacking:
            out["arms"][arm] = {"verdict": UNREAD, "why": lacking, "distances": {}}
            continue
        judged = {}
        for g in GROUPS:
            found = slices(doc, g, arm)
            missing = [s[0] for s in found if not number(s[3])]
            judged[g] = {"missing": missing[:5]} if missing else judge(found)
        said = told(judged)
        if once:                                           # one pair's few furthest say little about an adapter, and are only told
            judged[GROUPS[0]] = judged[GROUPS[0]] if "missing" in judged[GROUPS[0]] else broad(judged[GROUPS[0]])
            judged.update(more)
            said.update(told(more))
        beyond = {most: [f"{g}: {name}, {r['fast']:.4f} against A's {r['plain']:.4f}" for g, rows in judged.items() if "missing" not in rows for name, r in rows.items() if r["beyond"] and r["most"] == most] for most in (X.WHOLE, X.FEW)}
        lost = [f"{g}: no gradient at {rows['missing'][0]}" for g, rows in judged.items() if "missing" in rows]
        blind = [f"the planted fault in one {name} was not seen: {s['reads']}" for name, s in seen.items() if not s["seen"] and name != ("expert" if once else OVER)]
        verdict = WORSE if beyond[X.WHOLE] or lost else UNCLEAR if beyond[X.FEW] or blind else NEAR_ENOUGH
        out["arms"][arm] = {"verdict": verdict, "why": lost + beyond[X.WHOLE] + beyond[X.FEW] + blind, "distances": said}
    out["e_unlike_a"], out["c_unlike_b"] = doc["e_unlike_a"], doc["c_unlike_b"]              # how many of the experts' tensors. There each two run the same route on the same input
    return out


# -- the losses' reading (Amendment 1) ------------------------------------------------------------------------------------------------------------------------
def losses(exact, clock):
    """Whether an arm's loss lies as near to the same updates' loss in fp32 as A's. ``clock``: the times' receipt, of which only the losses and the rows are read."""
    def no(why):
        return {"verdict": UNREAD, "why": [why], "arms": {}}
    if not exact or not clock:
        return no("no receipt")
    if exact.get("failed"):
        return no(exact["failed"])
    of = {}
    for c in clock["warm"] + clock["cycles"]:
        for arm, a in c["arms"].items():
            for u, x in enumerate(a["loss"]):
                of.setdefault((c["block"], u), {}).setdefault(arm, []).append(x)
    n, rows = SETTINGS["accum"], []
    for x in exact["updates"]:
        b, u = x["block"], x["update"]
        if x["positions"] != clock["positions"][b][n * u:n * u + n]:
            return no(f"update {u} of block {b} has other rows in fp32")
        if (b, u) in of:
            rows.append((x["loss"], {arm: statistics.fmean(v) for arm, v in of[b, u].items()}))
    if len(rows) < JUDGED:
        return no(f"{len(rows)} updates have a loss in fp32, {JUDGED} are the least")
    if not all(number(x) for right, of_arm in rows for x in (right, of_arm["A"])):
        return no("a loss of A or of fp32 is no number")
    out = {}
    for arm in ARMS:
        off = [of_arm[arm] - right for right, of_arm in rows]
        if not all(map(number, off)):
            out[arm] = {"verdict": f"{UNREAD}: a loss is no number"}
            continue
        out[arm] = {"signed": interval(off, 5), "distance": interval([abs(x) for x in off], 5), "against A": interval([of_arm[arm] - of_arm["A"] for _, of_arm in rows], 5)}
    usual, mean = out["A"], statistics.fmean(right for right, _ in rows)
    if usual["distance"][0] > NEAR * mean:
        return no(f"A's losses are {usual['distance'][0]} from fp32 in the mean, {NEAR:g} of {mean:.4f} at most")
    for arm, r in out.items():
        if arm != "A" and "signed" in r:
            said = [FURTHER] * (r["distance"][0] > AS_FAR * usual["distance"][0]) + [HIGHER] * (r["signed"][1] > 0 >= usual["signed"][1])
            r["verdict"] = "; ".join(said) or NEAR_ENOUGH
    return {"verdict": "READ", "why": [], "updates": len(rows), "fp32": round(mean, 5), "arms": out}


# -- the times' reading ----------------------------------------------------------------------------------------------------------------------------------------
def clock(text, spans):
    """The card's clock, the median of the second-by-second log within the cycles that are read."""
    mhz = []
    for line in text.splitlines():
        try:
            at, rest = line.split(" ", 1)
            at, now = float(at), float(rest.split(",")[0])
        except ValueError:
            continue
        if any(a <= at <= b for a, b in spans):
            mhz.append(now)
    return statistics.median(mhz) if mhz else None


def unsound(cycles, padding):
    """{arm: what is wrong with it}. ``padding``: of each block's micro-batches. A fault of A, or of the whole (""), takes every number away."""
    out = {}

    def say(arm, what):
        if what not in out.setdefault(arm, []):
            out[arm].append(what)
    for c in cycles:
        block, order = order_of(c["number"])
        if [c["block"], list(c["arms"])] != [block, list(order)] or any(len(a[k]) != UPDATES for a in c["arms"].values() for k in ("ms", "foreign", "loss")) or any(len(a["kept"]) != UPDATES * SETTINGS["accum"] for a in c["arms"].values()):
            return {"": ["a cycle is not the plan's four arms on its block, in their order"]}
        usual, n = c["arms"]["A"]["loss"], LAYERS * UPDATES * SETTINGS["accum"]
        for what in routes_wrong({k: a["counts"] for k, a in c["arms"].items()}, n, LAYERS * sum(p > 0 for p in padding[block])):
            say(what[0], what)
        for name, a in c["arms"].items():                  # A's comes first where it is A that is at fault
            if any(not isinstance(k, int) for k in a["kept"]):
                say(name, f"{name} did not say how many layers it kept: {a['kept']}")
            elif a["kept"] != c["arms"]["A"]["kept"]:
                say(name, f"{name} kept other layers than A: {a['kept']} and {c['arms']['A']['kept']}")
            if not all(math.isfinite(x) and abs(x - u) <= ALIKE * abs(u) for x, u in zip(a["loss"], usual, strict=True)):
                say(name, f"{name} had the losses {a['loss']} where A had {usual}")
    mean = {name: statistics.fmean(x for c in cycles for x in c["arms"][name]["loss"]) for name in ARMS}
    for name, m in mean.items():
        if not abs(m - mean["A"]) <= ALIKE_MEAN * abs(mean["A"]):
            say(name, f"{name} had the loss {m:.4f} in the mean where A had {mean['A']:.4f}")
    return out


def by_kind(profile):
    """ms a micro-batch of the card's time, by the kernels' names; and the names of the attention's."""
    if not profile or "failed" in profile:
        return None
    ms, names = {k: 0.0 for k, _ in KINDS}, {}
    for row in profile["kernels"]:
        kind = next((k for k, pattern in KINDS if re.search(pattern, row["name"])), None)
        if kind:
            ms[kind] += row["ms"]
            if kind.startswith("attention"):
                names.setdefault(kind, []).append([row["name"][:70], row["count"]])
    out = {k: round(v, 1) for k, v in ms.items()}
    return {**out, "frozen": round(sum(v for k, v in ms.items() if k.startswith("frozen")), 1), "attention": round(sum(v for k, v in ms.items() if k.startswith("attention")), 1), "all of the card": profile["card_ms"],
            "places": profile["places"], "attention's kernels": names}


def sizes(doc, held, void, doubt):
    """Per shorter length, what B saves of a micro-batch, turn by turn, and whether the length rule keeps it from costing time there. Where no call was decoded once B ran A's
    code, by its counts: a difference in time is then the clock's noise, and says nothing about the rule. ``held``: the verdict on B's gradient.
    ``void``: why B's long turns are none. ``doubt``: what leaves no yes for B."""
    out = {}
    for size, rows in (doc.get("sizes") or {}).items():
        why = [rows["failed"]] if rows.get("failed") else [] if len(rows.get("saved") or []) == PAIRS else ["not every turn was made"]
        why = why or void or short_wrong(rows["counts"], rows["padding"]) or ([f"B's gradient: {held}"] if held not in (NEAR_ENOUGH, UNCLEAR) else [])
        if why:
            out[size] = {"verdict": f"NOT READ: {'; '.join(why)}"}
            continue
        saved, once = interval(rows["saved"]), rows["counts"]["B"]["decoded_dgrad"] / (2 * LAYERS * EACH_SIZE)
        said = says(saved, rows["a_ms"])
        out[size] = {"positions": rows["positions"], "a_ms": round(rows["a_ms"], 1), "saves_ms": saved, "decoded once": round(once, 3), "keeps A's time": not once or saved[1] > -SHARE * rows["a_ms"],
                     "verdict": "NO YES: " + "; ".join([*doubt, f"the time alone says {said}"]) if doubt else said}
    return out


def short_wrong(counts, padding):
    """On a shorter length a call of B may take either route, but every product took one of the two, and a backward its forward's."""
    n, passes = {arm: counts.get(arm) or {} for arm in SHORT}, LAYERS * EACH_SIZE
    why = routes_wrong(counts, passes, None, ("A",))
    b = n["B"]
    if b.get("kernel", 0) + b.get("decoded_dgrad", 0) != 2 * passes or b.get("decoded_fwd", 0) < b.get("decoded_dgrad", 0) or bool(b.get("decoded_fwd")) != bool(b.get("decoded_dgrad")):
        why.append(f"B: its counts {b} do not show {2 * passes} products on one route or the other")
    return why + [f"{arm}: its attention was to get the mask, and its counts are {n[arm]}" for arm in SHORT if len(padding) != EACH_SIZE or mask_wrong(n[arm], True, passes, LAYERS * sum(p > 0 for p in padding))]


def length_rule(small):
    """Whether B keeps A's time on every shorter length."""
    lacking = [f"{s}: {small[str(s)]['verdict'] if str(s) in small else 'no receipt'}" for s in SIZES if "keeps A's time" not in small.get(str(s), {})]
    if lacking:
        return f"{UNREAD}: " + "; ".join(lacking)
    lost = [f"{s} saves {small[str(s)]['saves_ms'][0]} ms ({small[str(s)]['saves_ms'][1]} to {small[str(s)]['saves_ms'][2]}) of {small[str(s)]['a_ms']}" for s in SIZES if not small[str(s)]["keeps A's time"]]
    return f"{FAILS}: " + "; ".join(lost) if lost else HOLDS


def shares(positions, sizes_):
    """Of the training's micro-batches, and of their positions, how many are at least so large."""
    whole = sum(positions)
    return {str(s): [round(sum(p >= s for p in positions) / len(positions), 3), round(sum(p for p in positions if p >= s) / whole, 3)] for s in sizes_} if positions else None


def times(doc, log, near, loss):
    """``near``: {arm: the gradients' verdict}. Where that can't tell, the arm's time is said, and no yes. Where it is worse or not read, no time of the arm is said.
    ``loss``: {arm: the losses' verdict}. Where that is not as near as A's, or was not read, the arm's time is said, and no yes."""
    if not doc:
        return {"verdict": UNREAD, "why": ["no receipt"]}
    cycles = doc["cycles"]
    out = {"cycles": len(cycles), "counted": len(counted(cycles)), "foreign_cores": [round(cores(c), 1) for c in doc["warm"] + cycles], "ended": doc.get("ended")}
    if noisy_from_the_start(doc["warm"]):
        return {**out, "verdict": UNREAD, "why": ["the host was busy with others' work from the start"]}
    read = to_read(cycles)
    if len(read) < ENOUGH:
        return {**out, "verdict": UNREAD, "why": [f"{len(read)} cycles count, {ENOUGH} are the least"]}
    wrong = unsound(read, doc["padding"])
    if "" in wrong or "A" in wrong:
        return {**out, "verdict": UNREAD, "why": wrong.get("", []) + wrong.get("A", [])}
    mean = {arm: [a_micro_batch(c["arms"][arm]) for c in read] for arm in ARMS}
    usual = statistics.fmean(mean["A"])
    said = [arm for arm in ARMS if arm not in wrong and (arm == "A" or near.get(arm) in (NEAR_ENOUGH, UNCLEAR))]
    doubt = {arm: [f"{arm}'s {what}: {v}" for what, v in (("gradient", near.get(arm, UNREAD)), ("loss", loss.get(arm, UNREAD))) if v != NEAR_ENOUGH] for arm in ARMS if arm != "A"}
    out.update(verdict="READ", read=len(read), clock_mhz=clock(log, [c["span"] for c in read]), ms={k: round(statistics.fmean(mean[k]), 1) for k in said}, changes={})
    for change, (without, with_) in CHANGES.items():
        saved = interval(by_block(read, lambda c: a_micro_batch(c["arms"][without]) - a_micro_batch(c["arms"][with_])))  # noqa: B023
        off = [x for arm in (without, with_) for x in wrong.get(arm, [])]
        bad = [x for arm in (without, with_) for x in doubt.get(arm, [])]
        named = without in said and with_ in said
        out["changes"][change] = {"decides": change in DECIDES, **({"saves_ms": saved} if named else {}), "verdict": "NOT READ: " + "; ".join(off + bad) if not named else "NO YES: " + "; ".join([*bad, f"the time alone says {says(saved, usual)}"]) if bad else says(saved, usual)}
    out["peak_gb"] = {arm: round(max(c["arms"][arm]["peak"] for c in read) / 1e9, 2) for arm in ARMS}
    kept = {arm: [k for c in read for k in c["arms"][arm]["kept"] if isinstance(k, int)] for arm in ARMS}
    out["kept_layers"] = {arm: round(statistics.fmean(v), 2) if v else None for arm, v in kept.items()}
    out["allocation retries"] = {arm: sum(c["arms"][arm]["alloc_retries"] for c in read) for arm in ARMS}
    out["card"] = {arm: by_kind((doc.get("profiles") or {}).get(arm)) for arm in said}
    out["sizes"] = sizes(doc, near.get("B", UNREAD), wrong.get("B", []), doubt["B"])
    out["the length rule"] = length_rule(out["sizes"])
    out["share from a size on"] = shares(doc.get("training_positions") or [], SIZES)
    out["beside what was expected"] = beside(out)
    return out


def beside(out):
    if out["clock_mhz"] is None or out["clock_mhz"] < CLOCK_MHZ:
        return f"not set beside it: the card's clock was {out['clock_mhz']} MHz"
    a, b, e = (out["card"].get(x) or {} for x in "ABE")
    return {"frozen products, today and decoded once": {"expected": EXPECTED["frozen"], "measured": [a.get("frozen"), b.get("frozen")]},
            "attention, with the mask and without": {"expected": EXPECTED["attention"], "measured": [a.get("attention"), e.get("attention")]},
            "a micro-batch": {"expected": EXPECTED["micro-batch"], "measured": out["ms"]}}


def reading(folder):
    def doc(name):
        try:
            return json.loads((folder / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    grads = gradients(doc("dnm-gradients.json"), doc("dnm-pairs.json"))
    try:
        log = (folder / "gpuclk.txt").read_text()
    except OSError:
        log = ""
    clock_ = doc("dnm-times.json")
    loss = losses(doc("dnm-losses.json"), clock_)
    t = times(clock_, log, *({arm: r["verdict"] for arm, r in x["arms"].items() if arm != "A"} for x in (grads, loss)))
    said = [f"the {what}: " + ("; ".join(f"{arm} {r['verdict']}" for arm, r in x["arms"].items() if arm != "A") or f"{UNREAD}: {'; '.join(x['why'][:3])}") for what, x in (("gradients", grads), ("losses", loss))]
    if t["verdict"] == "READ":
        said += [f"{change}{'' if r['decides'] else ' (reported only)'}: " + ("{0:.0f} ms a micro-batch ({1:.0f} to {2:.0f}), ".format(*r["saves_ms"]) if "saves_ms" in r else "") + r["verdict"] for change, r in t["changes"].items()]
        said.append(f"the length rule: {t['the length rule']}")
    else:
        said.append(f"the times: {UNREAD}: {'; '.join(t['why'][:3])}")
    return {"gradients": grads, "losses": loss, "times": t, "verdict": "; ".join(said)}


def main(argv):
    folder = Path(argv[1])
    out = reading(folder)
    (folder / "dnm_reading.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"VERDICT {out['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
