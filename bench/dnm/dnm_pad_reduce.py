#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 5: is e4b's own training step shorter when the experts leave the padding out? The arms, their turns, what each process is started with, and the reading
(DNM-AMENDMENT-5.md). Standard library only.

    dnm_pad_reduce.py score FOLDER    dnm_pad_reading.json, and the verdict on the last line"""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_loop_reduce as loop  # noqa: E402
import dnm_reduce as red  # noqa: E402

PLAN, OPEN = "DNM-AMENDMENT-5.md", ()                      # a box is refused while anything is open
OUT = {"E4B_TRAIN_PAD_EXPERTS": "0"}
#: {arm: (the switches it sets, whether its long calls are decoded once, whether the attention gets the padding mask)}, as dnm_reduce.ARMS has it
ARMS = {"A": ({}, False, True), "C": ({**red.LONG, **red.BARE}, True, False), "P": (OUT, False, True), "Q": ({**red.LONG, **red.BARE, **OUT}, True, False)}
SAID = {"A": "today", "C": "the two earlier switches", "P": "the padding left out", "Q": "all three"}
ORDERS = ("ACPQ", "CQAP", "QPCA", "PAQC")                  # every arm once at every place, and once behind every other
ONE, MAJOR, ACCUM = loop.ONE, loop.MAJOR, loop.ACCUM
SHORT = {"one": ONE, "major": MAJOR}
WARM = 2                                                   # groups of rows before the count
GROUPS, PASSES = {ONE: 24, MAJOR: 20}, {ONE: 2, MAJOR: 1}  # groups of rows that are timed, each under every arm; how often
LEAST = 16                                                 # groups below which no time is read
PROFILED = {ONE: "APQ", MAJOR: ""}
#: {what is asked: (the arm without it, the arm with it)}
CHANGES = {"leaving the padding out": ("A", "P"), "the same beside the two earlier switches": ("C", "Q"), "all three": ("A", "Q"), "the two earlier switches": ("A", "C")}
DECIDES = tuple(CHANGES)[:3]                               # the last one was judged on the fourth box, and is only reported

# -- the gradients ---------------------------------------------------------------------------------------------------------------------------------------
PAIRED, PAIRS, STEP = ("A", "P", "Q"), 9, 2                # C's experts were judged on the fourth box; pairs of micro-batches; every how many-th layer. All of them would need 70 GB for the arms
LAYERS = red.LAYERS // STEP
PASSED = red.GROUPS[2], red.GROUPS[4], red.GROUPS[5]       # what else is read, on the first pair


def left_out(arm):
    return "E4B_TRAIN_PAD_EXPERTS" in ARMS[arm][0]


def plan(name):
    """The steps of one run: [{"phase", "group", "arm", "pass"}]. The last one is there so that the one before it has an end."""
    out = [{"phase": "warm", "group": g, "arm": a, "pass": 0} for g in range(WARM) for a in ORDERS[g]]
    out += [{"phase": "timed", "group": WARM + g, "arm": a, "pass": p} for p in range(PASSES[name]) for g in range(GROUPS[name]) for a in ORDERS[(g + p) % len(ORDERS)]]
    return out + [{"phase": phase, "group": None, "arm": a, "pass": 0} for a in PROFILED[name] for phase in ("settle", "profile", "profile")] + [{"phase": "end", "group": 0, "arm": "A", "pass": 0}]


def environment(name, out):
    """The trainer's variables. It is started with the padding left out and with the mask; every step then has its own arm's."""
    return {**loop.COMMON, **loop.LOOPS[name], "STEPS": str(len(plan(name))), "EVAL_EVERY": "100000", "LR": "0", **OUT, "OUT": str(out)}


# -- the times -------------------------------------------------------------------------------------------------------------------------------------------------
def places(group):
    return sum(rows * width for rows, width, _ in group)


def tokens(group):
    return sum(n for *_, n in group)


def must_decode(layers, sizes):
    """How many of the frozen products' backwards have to be decoded once: both of every layer, for each micro-batch whose experts get ``loop.LONG`` rows or more in all."""
    return 2 * layers * sum(n >= loop.LONG for n in sizes)


def unsound(name, step, group):
    """Why a step is not what its arm says. It has to be so for each step that is timed."""
    counts, arm, passes = step["counts"], step["arm"], red.LAYERS * ACCUM
    _, once, mask = ARMS[arm]
    pads = red.LAYERS * sum(rows * width > n for rows, width, n in group)
    why = []
    if counts["kernel"] + counts["decoded_dgrad"] != 2 * passes or counts["dense"] or counts["loop"] or (not once and (counts["decoded_dgrad"] or counts["decoded_fwd"])):
        why.append(f"{arm}: its counts {counts} do not show its route")
    least = must_decode(red.LAYERS, [n if left_out(arm) else rows * width for rows, width, n in group])
    if once and (counts["decoded_dgrad"] < least or counts["decoded_fwd"] < counts["decoded_dgrad"]):
        why.append(f"{arm}: at least {least} of its products were to be decoded once, and its counts are {counts}")
    if red.mask_wrong(counts, mask, passes, pads):
        why.append(f"{arm}: its attention was to get {'the' if mask else 'no'} mask, and its counts are {counts}")
    calls = counts["masked"] + counts["unmasked"]
    want = {"padded calls": calls * pads // passes, "left out": calls // passes * red.LAYERS * (places(group) - tokens(group))} if left_out(arm) else {"padded calls": 0, "left out": 0}
    if calls == 2 * passes and {k: counts[k] for k in want} != want:
        why.append(f"{arm}: its experts were to leave out {want}, and its counts are {counts}")
    if not (red.number(step.get("loss")) and red.number(step.get("norm")) and step["norm"] > 0):
        why.append(f"{arm}: its loss is {step.get('loss')}, and its gradient's length {step.get('norm')}")
    return why


def cycles(name, doc):
    """[(pass, group, {arm: step})] of the timed steps, in which every arm is there; and why the others do not count."""
    found, lost = {}, []
    for what, s in zip(doc["plan"], doc["steps"], strict=False):
        if what["phase"] == "timed":
            found.setdefault((what["pass"], what["group"]), {})[what["arm"]] = {**s, "arm": what["arm"]}
    good = []
    for (p, g), arms in found.items():
        if set(arms) != set(ARMS):
            lost.append(f"group {g}, pass {p}: only {sorted(arms)}")
        elif statistics.median(s["foreign"] for s in arms.values()) > red.FOREIGN:
            lost.append(f"group {g}, pass {p}: a busy host")
        elif any(s["counts"]["masked"] + s["counts"]["unmasked"] != 2 * red.LAYERS * ACCUM for s in arms.values()):
            lost.append(f"group {g}, pass {p}: a step with more forwards than one and its recompute")          # layer-major's own check, at the first micro-batches of a kind
        else:
            good.append((p, g, arms))
    return good, lost


def by_group(good, worth):
    """One number for each group of rows. Its two passes have the same rows, so they are no two answers."""
    of = {}
    for _, g, arms in good:
        of.setdefault(g, []).append(worth(arms))
    return {g: statistics.fmean(v) for g, v in of.items()}


def ms(step):
    return step["step_wall_ms"] / ACCUM


def correlation(xs, ys):
    return round(statistics.correlation(xs, ys), 2) if len(xs) > 2 and len(set(xs)) > 1 and len(set(ys)) > 1 else None


def times(name, doc, near):
    """``near``: {arm: the gradients' verdict}. Without a clean one an arm's time is said, and no yes."""
    def no(*why):
        return {"verdict": red.UNREAD, "why": list(why), "changes": {}}
    if not doc:
        return no("no receipt")
    if not doc.get("steps"):
        return no(doc.get("failed") or "no step was made")
    if (doc.get("e4b") or {}).get("of_the_kit") is not False:
        return no("another e4b than the installed one")
    if doc["plan"] != plan(name):
        return no("its steps are not the plan's")
    if doc.get("empty") != []:
        return no(f"its adapters were to begin with values, and these did not: {doc.get('empty')}"[:300])
    good, lost = cycles(name, doc)
    out = {"groups": len({g for _, g, _ in good}), "cycles": len(good), "not counted": lost, "ended": doc.get("failed") or "all are done"}
    if out["groups"] < LEAST:
        return {**no(f"{out['groups']} groups of rows count, {LEAST} are the least"), **out}
    faults = {}
    for _, g, arms in good:
        for a, s in arms.items():
            for w in unsound(name, s, doc["groups"][g]):
                faults.setdefault(a, []).append(w)
    loss = {a: {"furthest": max(abs(arms[a]["loss"] - arms["A"]["loss"]) / abs(arms["A"]["loss"]) for *_, arms in good),
                "mean": statistics.fmean(arms[a]["loss"] for *_, arms in good) / statistics.fmean(arms["A"]["loss"] for *_, arms in good) - 1,
                "gradient": max(abs(arms[a]["norm"] / arms["A"]["norm"] - 1) for *_, arms in good)} for a in ARMS} if not faults else {}
    for a, x in loss.items():
        if not (x["furthest"] <= red.ALIKE and abs(x["mean"]) <= red.ALIKE_MEAN):
            faults.setdefault(a, []).append(f"{a}: its losses lie up to {x['furthest']:.2%} from A's, and {x['mean']:.2%} in the mean")
        if not x["gradient"] <= red.ALIKE:
            faults.setdefault(a, []).append(f"{a}: the length of its whole gradient lies up to {x['gradient']:.2%} from A's")
    if "A" in faults:
        return {**no(*faults["A"][:3]), **out}
    of = {a: by_group(good, lambda arms, a=a: ms(arms[a])) for a in ARMS}
    usual, groups = statistics.fmean(of["A"].values()), list(of["A"])
    share = [1 - tokens(doc["groups"][g]) / places(doc["groups"][g]) for g in groups]
    real = [tokens(doc["groups"][g]) / ACCUM for g in groups]
    out.update({"ms": {a: round(statistics.fmean(v.values()), 1) for a, v in of.items()}, "losses beside A's": {a: {k: float(f"{v:.3g}") for k, v in x.items()} for a, x in loss.items()},
                "tokens a second": {a: round(1000 * statistics.fmean(real) / statistics.fmean(v.values())) for a, v in of.items()},
                "peak_gb": {a: round(max(arms[a]["peak"] for *_, arms in good) / 1e9, 2) for a in ARMS}, "positions": round(statistics.fmean(places(doc["groups"][g]) for g in groups) / ACCUM), "tokens": round(statistics.fmean(real)), "padding": round(statistics.fmean(share), 3),
                "time follows": {a: {"the share of padding": correlation(share, [of[a][g] for g in groups]), "the tokens": correlation(real, [of[a][g] for g in groups])} for a in ARMS},
                "longest_ms": {a: round(max(ms(arms[a]) for *_, arms in good), 1) for a in ARMS}, "allocation retries": {a: sum(arms[a]["alloc_retries"] for *_, arms in good) for a in ARMS},
                "adapters' way": {a: {k: sum(arms[a]["path"][k] for *_, arms in good) for k in good[0][2]["A"]["path"]} for a in ARMS},
                "decoded once": {a: round(statistics.fmean(arms[a]["counts"]["decoded_dgrad"] for *_, arms in good) / (2 * red.LAYERS * ACCUM), 3) for a in ARMS}, "changes": {}})
    for what, (without, with_) in CHANGES.items():
        saved = red.interval([of[without][g] - of[with_][g] for g in groups], 1)
        said = {"saves_ms": saved, "share": round(saved[0] / statistics.fmean(of[without].values()), 3)}
        bad = [w for a in (without, with_) for w in faults.get(a, [])]
        doubt = [f"{a}'s gradients: {near.get(a, red.UNREAD)}" for a in (without, with_) if a in PAIRED[1:] and near.get(a) != red.NEAR_ENOUGH]
        clock = red.says(saved, statistics.fmean(of[without].values()))
        out["changes"][what] = {"verdict": red.UNREAD, "why": bad[:3]} if bad else {**said, "verdict": "NO YES", "why": [*doubt, f"the clock alone says {clock}"]} if doubt else {**said, "verdict": clock, "why": []}
    return {**out, "verdict": "READ", "why": [], "usual": round(usual, 1)}


# -- the gradients' reading --------------------------------------------------------------------------------------------------------------------------------
def pairs_unread(doc):
    """Why the pairs are no reading. An arm's distance is no reason."""
    if not doc:
        return ["no receipt"]
    if doc.get("failed"):
        return [doc["failed"]]
    why = [] if (doc.get("e4b") or {}).get("of_the_kit") is False else ["another e4b than the installed one"]
    if len(doc["pairs"]) < red.PAIRS_LEAST:
        why.append(f"{len(doc['pairs'])} pairs are done, {red.PAIRS_LEAST} are the least: {doc.get('ended')}")
    if len(doc["planted"]["reads"]) != len(doc["pairs"]) or not all(map(red.number, doc["planted"]["reads"])):
        why.append(f"the planted fault reads {doc['planted']['reads']}")
    for i, p in enumerate(doc["pairs"], 1):
        found = red.adapters(p["table"], p["tokens"], "A")
        bad = [s[0] for s in found if not red.number(s[2]) or not red.number(s[4])]
        if len(p["table"]) != 4 * LAYERS:
            why.append(f"pair {i}: {len(p['table'])} stacks of adapters, {4 * LAYERS} expected")
        elif idle := red.ghosts(p["table"], p["tokens"]):
            why.append(f"pair {i}: {idle} adapters have a gradient though their expert got no token")
        elif bad or not found:
            why.append(f"pair {i}: {len(bad)} have none in A or in fp32, first {(bad or ['all'])[0]}")
        elif not red.judge(found)["the middle one"]["plain"] <= red.NEAR:
            why.append(f"pair {i}: A's middle one is {red.judge(found)['the middle one']['plain']:.4f} from fp32, {red.NEAR} at most")
        if min(p["places in the stream"]) < ACCUM * (WARM + GROUPS[ONE]):
            why.append(f"pair {i}: the times have one of its micro-batches")
        if not all(b["padding"] > 0 for b in p["batches"]):
            why.append(f"pair {i}: a micro-batch without padding")
    passes, away = doc["layer_passes"], LAYERS * sum(b["padding"] for p in doc["pairs"] for b in p["batches"])
    for arm in PAIRED:
        n = doc["counts"].get(arm) or {}
        if n.get("kernel", 0) + n.get("decoded_dgrad", 0) != 2 * passes or n.get("dense") or n.get("loop") or (not ARMS[arm][1] and n.get("decoded_fwd")):
            why.append(f"{arm}: its counts {n} do not show its route in {passes} passes")
        least = must_decode(LAYERS, [b["positions"] - b["padding"] * left_out(arm) for p in doc["pairs"] for b in p["batches"]]) if ARMS[arm][1] else 0
        if n.get("decoded_dgrad", 0) < least or n.get("decoded_fwd", 0) < n.get("decoded_dgrad", 0):
            why.append(f"{arm}: at least {least} of its products were to be decoded once, and its counts are {n}")
        if len(doc["pairs"]) == PAIRS and n.get("left out") != (away if left_out(arm) else 0):
            why.append(f"{arm}: {n.get('left out')} places were left out, and {away if left_out(arm) else 0} are padding")
    return why


def gradients(doc):
    """{"verdict", "arms": {arm: {"verdict", "why", "distances"}}}: the bars of the plan and of Amendment 3, for each arm that leaves the padding out."""
    if why := pairs_unread(doc):
        return {"verdict": red.UNREAD, "why": why, "arms": {}}
    out = {"verdict": "READ", "why": [], "arms": {}}
    reads = statistics.median(doc["planted"]["reads"])
    for arm in PAIRED[1:]:
        many, few = red.middles(doc, arm)
        judged = red.over_pairs(doc, many, arm)
        for g in PASSED:
            found = [(name, 1, c["size"], c[arm], c["A"], 0) for name, c in doc["others"][g].items()]
            missing = [s[0] for s in found if not red.number(s[3])]
            judged[g] = {"missing": missing[:5]} if missing or not found else red.judge(found)
        over = {most: [f"{g}: {name}, {r['fast']:.4f} against A's {r['plain']:.4f}" for g, rows in judged.items() if "missing" not in rows for name, r in rows.items() if r["beyond"] and r["most"] == most] for most in (red.X.WHOLE, red.X.FEW)}
        lost = [f"{g}: no gradient at {(rows['missing'] or ['all'])[0]}" for g, rows in judged.items() if "missing" in rows]
        blind = [] if reads > red.X.FEW * max(s[4] for s in many) else [f"the planted fault was not seen: {reads}"]
        out["arms"][arm] = {"verdict": red.WORSE if over[red.X.WHOLE] or lost else red.UNCLEAR if over[red.X.FEW] or blind else red.NEAR_ENOUGH, "why": lost + over[red.X.WHOLE] + over[red.X.FEW] + blind,
                            "distances": red.told(judged), "beside": red.beside_the_rule(doc, many, few, arm)}
    return {**out, "planted": {"reads": reads, "A's furthest": max(s[4] for s in many)}}


def reading(folder):
    def receipt(name):
        try:
            return json.loads((Path(folder) / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    near = gradients(receipt("dnm-pad-pairs.json"))
    arms = {a: r["verdict"] for a, r in near["arms"].items()}
    out = {"gradients": near, "times": {name: times(name, receipt(f"turns-{short}.json"), arms) for short, name in SHORT.items()}}
    log = Path(folder) / "gpuclk.txt"
    for short, name in SHORT.items():
        doc = receipt(f"turns-{short}.json")
        if doc and doc.get("span") and log.is_file():
            out["times"][name]["card_mhz"] = red.clock(log.read_text(encoding="utf-8"), [doc["span"]])
    said = ["gradients: " + (", ".join(f"{SAID[a]} {v}" for a, v in arms.items()) or f"{red.UNREAD} ({near['why'][0]})")]
    for name, t in out["times"].items():
        said.append(f"{name}: " + (", ".join(f"{what} {t['changes'][what]['verdict']}" + (f" ({t['changes'][what]['saves_ms'][0]} ms, {t['changes'][what]['share']:.0%})" if "share" in t["changes"][what] else "") for what in DECIDES) if t["changes"] else f"{t['verdict']} ({t['why'][0]})"))
    return {**out, "verdict": "; ".join(said)}


def main(argv):
    folder = Path(argv[1])
    out = reading(folder)
    (folder / "dnm_pad_reading.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"VERDICT {out['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
