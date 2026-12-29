#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM: is a training step on long micro-batches shorter when the experts' frozen weights are decoded once a call, and when the attention gets no padding mask that it
does not need? Its pins, arms and rules, and the reading (DNM-PREREG.md, DNM-AMENDMENT-1.md for the losses, DNM-AMENDMENT-2.md for arm E and the one expert). Standard library only: the box asks the same functions which cycles count.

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
PLAN, AMENDED, SECOND, OPEN = "DNM-PREREG.md", "DNM-AMENDMENT-1.md", "DNM-AMENDMENT-2.md", ()       # a box is refused while anything is open
#: the settings that the development box of the whole runs chose for e4b
SETTINGS = {"micro_tokens": 4096, "accum": 2, "attn_4bit": True, "keep_layers_under_gb": 30}
DECODED = {"GNF4_TRAIN_GEMM": "decoded"}
#: {arm: (the variables it sets, whether the attention gets the padding mask)}. E has D's place since Amendment 2: D's smaller chunks had shown nothing
ARMS = {"A": ({}, True), "B": (DECODED, True), "C": (DECODED, False), "E": ({}, False)}
LAYERS, ROWS_SEED = 48, 1

# -- the times ----------------------------------------------------------------------------------------------------------------------------------------
UPDATES, BLOCKS = 4, 8                                     # updates a turn; the blocks of the trial's updates, each with its own rows
ORDERS = ("ABEC", "BCAE", "CEBA", "EACB")                  # every arm once at every place, and once behind every other
WARM, CYCLES, MORE = 2, 16, 8                              # cycles before the count; those that the reading wants; how many a noisy host may add
SIZES, EACH_SIZE, PAIRS = (512, 1024, 2048), 4, 8          # the shorter micro-batches: their token budgets, how many of each, turns of A and E on them
FOREIGN = 12.0                                             # cores of the host that others use, the median of a cycle's updates
ENOUGH = 12                                                # counted cycles below which no time is read
SHARE = 0.03                                               # of A's time: what a change has to save to be worth its place
ALIKE, ALIKE_MEAN = 0.10, 0.03                             # how far an arm's loss may lie from A's on the same rows: of one update, and in the mean
T95 = {5: 2.5706, 6: 2.4469, 7: 2.3646, 15: 2.1314, 16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860, 21: 2.0796, 22: 2.0739, 23: 2.0687, 24: 2.0639, 25: 2.0595, 26: 2.0555, 27: 2.0518,
       28: 2.0484, 29: 2.0452, 30: 2.0423, 31: 2.0395}     # two-sided 95 %, by degrees of freedom: six to eight blocks, the eight pairs of a shorter length, or 16 to 32 updates
JUDGED, AS_FAR = 16, 2.0                                   # updates with a loss in fp32 below which that is no reading; how many times A's mean distance from it an arm's may be
#: what the second box read, ms a micro-batch: today, and with the change. A micro-batch without the mask on today's route is worked out from it
EXPECTED = {"frozen": (554, 327), "attention": (112, 29), "micro-batch": (1340, 1236)}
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
DECIDES = "no mask"                                        # the one change that this box can give a yes. The others are read by the same rules and reported
KINDS = (("frozen, forward", r"^_gemm_nf4_grouped"), ("frozen, gradient", r"^_dgrad_nf4_grouped"), ("frozen, decoding once", r"^_dequant_groups"), ("frozen, on decoded weights", r"^_grouped_bf16_gemm"),
         ("attention, flash", r"pytorch_flash|flash_(fwd|bwd)"), ("attention, memory-efficient", r"PyTorchMemEffAttention|fmha_"))


# -- the one expert (Amendment 2): a diagnosis, which changes no verdict -------------------------------------------------------------------------------------
ODD, HALVES = (18, 103), ("gate_up_lora_A", "gate_up_lora_B")                              # (layer, expert), and its two adapters that were far off
AGAIN, OTHERS, PAIRS_READ = 4, 8, 6                        # how often the gradients' own two micro-batches are taken, how many other pairs, and how many pairs are the least
FAR_OFF, SAME, NONE = 1.5, (0.75, 1.25), 0.25              # B's distance over A's that is worth a cause; the slope that says it is this cause; and the most that A, the control, may have of it
ROUNDING, ELSEWHERE, NO_MATTER = "THE WEIGHTS' ROUNDING", "NOT THE WEIGHTS' ROUNDING ALONE", "NOT CLEARLY FURTHER THAN A"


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
    """[(name, tokens, size, the arm's distance, A's distance, 0)], as whole_exact.judge takes them. An expert without a token is left out before a distance is read."""
    out = []
    for name, columns in doc["table"][group].items():
        if group == GROUPS[0]:
            got = doc["tokens"][name.split(".layers.")[1].split(".")[0]]
            out += [(f"{name}[{i}]", got[i], *row, 0) for i, row in enumerate(zip(*(columns[k] for k in ("size", arm, "A")), strict=True)) if got[i]]
        else:
            out.append((name, 1, columns["size"], columns[arm], columns["A"], 0))
    return out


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
    ghosts = sum(size is not None for name, c in stacks.items() for size, n in zip(c["size"], doc["tokens"][name.split(".layers.")[1].split(".")[0]], strict=True) if not n)
    if ghosts:
        why.append(f"{ghosts} adapters have a gradient though their expert got no token")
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
    transformers itself leaves the mask out, in every arm."""
    why = []
    for arm in arms:
        n, (env, mask) = counts.get(arm) or {}, ARMS[arm]
        once = bool(env)
        want = {"kernel": 0 if once else 2 * passes, "decoded_dgrad": 2 * passes if once else 0} if passes else None
        if want is None or {k: n.get(k) for k in want} != want or (n.get("decoded_fwd", 0) >= 2 * passes) != once or (not once and n.get("decoded_fwd", 0)):
            why.append(f"{arm}: its counts {n} do not show its route in {passes} passes")
        elif (n.get("masked", 0) < padded or (padded == passes and n.get("unmasked") != 0)) if mask else (n.get("masked") != 0 or n.get("unmasked", 0) < passes):
            why.append(f"{arm}: its attention was to get {'the' if mask else 'no'} mask, and its counts are {n}")
        elif once and n.get("chunks", 0) < n["decoded_fwd"] + n["decoded_dgrad"]:
            why.append(f"{arm}: {n.get('chunks')} chunks for its products, and each has one at the least: {n}")
    return why


def gradients(doc):
    why = unread(doc)
    if why:
        return {"verdict": UNREAD, "why": why, "arms": {}}
    furthest = {g: max(s[4] for s in slices(doc, g, "A")) for g in GROUPS[:2]}
    seen = {name: {"reads": doc["planted"][name]["reads"], "seen": number(doc["planted"][name]["reads"]) and doc["planted"][name]["reads"] > X.FEW * furthest[g]}
            for name, g in (("expert", GROUPS[0]), ("attention", GROUPS[1]))}
    out = {"verdict": "READ", "why": [], "planted": seen, "arms": {}}
    for arm in list(ARMS)[1:]:
        judged = {}
        for g in GROUPS:
            found = slices(doc, g, arm)
            missing = [s[0] for s in found if not number(s[3])]
            judged[g] = {"missing": missing[:5]} if missing else judge(found)
        beyond = {most: [f"{g}: {name}, {r['fast']:.4f} against A's {r['plain']:.4f}" for g, rows in judged.items() if "missing" not in rows for name, r in rows.items() if r["beyond"] and r["most"] == most] for most in (X.WHOLE, X.FEW)}
        lost = [f"{g}: no gradient at {rows['missing'][0]}" for g, rows in judged.items() if "missing" in rows]
        blind = [f"the planted fault in one {name} was not seen: {s['reads']}" for name, s in seen.items() if not s["seen"]]
        verdict = WORSE if beyond[X.WHOLE] or lost else UNCLEAR if beyond[X.FEW] or blind else NEAR_ENOUGH
        out["arms"][arm] = {"verdict": verdict, "why": lost + beyond[X.WHOLE] + beyond[X.FEW] + blind,
                            "distances": {g: {k: [round(r["fast"], 5), round(r["plain"], 5)] for k, r in rows.items()} for g, rows in judged.items() if "missing" not in rows}}
    return {**out, "e_unlike_a": doc["e_unlike_a"]}        # how many of the experts' tensors. Said, and no rule: there both run the same route on the same input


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
    """From how many positions on the step is shorter without the mask: per size, what E saves of a micro-batch, turn by turn. ``held``: the verdict on E's gradient. ``void``: why
    E's long turns are none. ``doubt``: what leaves no yes for E."""
    out = {}
    for size, rows in (doc.get("sizes") or {}).items():
        why = [rows["failed"]] if rows.get("failed") else [] if len(rows.get("saved") or []) == PAIRS else ["not every turn was made"]
        why = why or ([] if len(rows["padding"]) == EACH_SIZE and all(rows["padding"]) else [f"the padding is {rows['padding']}, and without any there is no mask to leave out"])
        why = why or void or routes_wrong(rows["counts"], LAYERS * EACH_SIZE, LAYERS * sum(p > 0 for p in rows["padding"]), CHANGES[DECIDES]) or ([f"E's gradient: {held}"] if held not in (NEAR_ENOUGH, UNCLEAR) else [])
        if why:
            out[size] = {"verdict": f"NOT READ: {'; '.join(why)}"}
            continue
        saved = interval(rows["saved"])
        said = says(saved, rows["a_ms"])
        out[size] = {"positions": rows["positions"], "a_ms": round(rows["a_ms"], 1), "saves_ms": saved, "verdict": "NO YES: " + "; ".join([*doubt, f"the time alone says {said}"]) if doubt else said}
    return out


def from_where(small, main, usual):
    """{"positions": those of the shortest micro-batches from which on every longer kind has its whole interval above zero, "below": what the next shorter kind says, which may
    be that it was not read}. ``usual``: the whole runs' own positions."""
    if main not in (PAYS, LITTLE):
        return None
    found = usual
    for size, r in sorted(small.items(), key=lambda x: -int(x[0])):
        if r["verdict"] not in (PAYS, LITTLE):
            return {"positions": found, "below": f"{size}: {r['verdict']}"}
        found = max(r["positions"])
    return {"positions": found, "below": "not tried"}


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
        out["changes"][change] = {"decides": change == DECIDES, **({"saves_ms": saved} if named else {}), "verdict": "NOT READ: " + "; ".join(off + bad) if not named else "NO YES: " + "; ".join([*bad, f"the time alone says {says(saved, usual)}"]) if bad else says(saved, usual)}
    out["peak_gb"] = {arm: round(max(c["arms"][arm]["peak"] for c in read) / 1e9, 2) for arm in ARMS}
    kept = {arm: [k for c in read for k in c["arms"][arm]["kept"] if isinstance(k, int)] for arm in ARMS}
    out["kept_layers"] = {arm: round(statistics.fmean(v), 2) if v else None for arm, v in kept.items()}
    out["allocation retries"] = {arm: sum(c["arms"][arm]["alloc_retries"] for c in read) for arm in ARMS}
    out["card"] = {arm: by_kind((doc.get("profiles") or {}).get(arm)) for arm in said}
    out["sizes"] = sizes(doc, near.get("E", UNREAD), wrong.get("E", []), doubt["E"])
    out["it pays from"] = from_where(out["sizes"], out["changes"][DECIDES]["verdict"], round(statistics.fmean(p for block in doc["positions"] for p in block)))
    out["share from a size on"] = shares(doc.get("training_positions") or [], SIZES)
    out["beside what was expected"] = beside(out)
    return out


def beside(out):
    if out["clock_mhz"] is None or out["clock_mhz"] < CLOCK_MHZ:
        return f"not set beside it: the card's clock was {out['clock_mhz']} MHz"
    a, b, e = (out["card"].get(x) or {} for x in "ABE")
    return {"frozen products, today and decoded once": {"expected": EXPECTED["frozen"], "measured": [a.get("frozen"), b.get("frozen")]},
            "attention, with the mask and without": {"expected": EXPECTED["attention"], "measured": [a.get("attention"), e.get("attention")]},
            "a micro-batch, today and without the mask": {"expected": EXPECTED["micro-batch"], "measured": [out["ms"]["A"], out["ms"].get("E")]}}


# -- the one expert's reading (Amendment 2) -----------------------------------------------------------------------------------------------------------------------
def one_expert(doc):
    """Is B further from fp32 at this expert than A over several pairs of micro-batches, and is that the rounding of the frozen weights? A pair that was taken several times is
    one answer. ``slope``: how much of the error that the rounded weights alone make, with all else in fp32, is found in an arm's error: 1 is all of it, 0 is none."""
    def no(why):
        return {"verdict": UNREAD, "why": [why]}
    if not doc:
        return no("no receipt")
    if doc.get("failed"):
        return no(doc["failed"])
    if (doc.get("e4b") or {}).get("of_the_kit") is not False:
        return no("another e4b than the installed one")
    a, b, products = doc["counts"]["A"], doc["counts"]["B"], 2 * doc["passes"]
    if not (a["kernel"] == 2 * products and b["decoded_dgrad"] == products and a["decoded_dgrad"] == a["decoded_fwd"] == b["kernel"] == 0 < b["decoded_fwd"]):         # A runs twice
        return no(f"the counts {doc['counts']} do not show the two routes in {doc['passes']} passes")
    slot = ODD[1]
    draws = [d for d in doc["draws"] if d["tokens"][slot]]
    pairs = len({d["pair"] for d in draws})
    if pairs < PAIRS_READ:
        return no(f"the expert got tokens in {pairs} pairs, {PAIRS_READ} are the least")
    if not all(number(x[slot]) for d in draws for half in HALVES for x in d["far"][half].values()):
        return no("a distance is missing")

    def middle(half, column):
        of = {}
        for d in draws:
            of.setdefault(d["pair"], []).append(d["far"][half][column][slot])
        return statistics.median(statistics.fmean(v) for v in of.values())
    out = {"verdict": "READ", "why": [], "pairs": pairs, "halves": {}}
    for half in HALVES:
        m = {k: middle(half, k) for k in draws[0]["far"][half]}
        if m["B"] < FAR_OFF * m["A"]:
            said = NO_MATTER
        elif not (SAME[0] <= m["slope of B"] <= SAME[1] and m["B from the rounded weights"] <= FAR_OFF * m["A"]):
            said = ELSEWHERE
        else:
            said = ROUNDING if abs(m["slope of A"]) <= NONE else f"{UNREAD}: A, the control, has {m['slope of A']:.2f} of the rounding's error"
        out["halves"][half] = {"verdict": said, "times A": round(m["B"] / m["A"], 2), **{k: round(v, 5) for k, v in m.items()},
                               "moved by a repeat": [round(d["moved"][half][slot], 5) for d in draws if d.get("moved")]}
    out["heaviest token"] = [d["heaviest"][0] for d in draws]
    return out


def reading(folder):
    def doc(name):
        try:
            return json.loads((folder / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    grads = gradients(doc("dnm-gradients.json"))
    try:
        log = (folder / "gpuclk.txt").read_text()
    except OSError:
        log = ""
    clock_ = doc("dnm-times.json")
    loss = losses(doc("dnm-losses.json"), clock_)
    one = one_expert(doc("dnm-expert.json"))
    t = times(clock_, log, *({arm: r["verdict"] for arm, r in x["arms"].items() if arm != "A"} for x in (grads, loss)))
    said = [f"the {what}: " + ("; ".join(f"{arm} {r['verdict']}" for arm, r in x["arms"].items() if arm != "A") or f"{UNREAD}: {'; '.join(x['why'][:3])}") for what, x in (("gradients", grads), ("losses", loss))]
    if t["verdict"] == "READ":
        said += [f"{change}{'' if r['decides'] else ' (reported only)'}: " + ("{0:.0f} ms a micro-batch ({1:.0f} to {2:.0f}), ".format(*r["saves_ms"]) if "saves_ms" in r else "") + r["verdict"] for change, r in t["changes"].items()]
    else:
        said.append(f"the times: {UNREAD}: {'; '.join(t['why'][:3])}")
    said.append(f"expert {ODD[1]} of layer {ODD[0]}: " + ("; ".join(f"{half} {r['verdict']}, {r['times A']:g} times A" for half, r in one.get("halves", {}).items()) or f"{UNREAD}: {one['why'][0]}"))
    return {"gradients": grads, "losses": loss, "times": t, "one expert": one, "verdict": "; ".join(said)}


def main(argv):
    folder = Path(argv[1])
    out = reading(folder)
    (folder / "dnm_reading.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"VERDICT {out['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
