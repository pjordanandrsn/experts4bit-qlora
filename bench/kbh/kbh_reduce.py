#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Kit KBH, a look at the host's part of lane KBL's step (KBH-LOOK.md): its pins, its arms, the next check or draw for the box script, and what the draws say.
It registers nothing and decides nothing: its numbers choose what a registered test may try. Standard library only.

    kbh_reduce.py next FOLDER [--left SECONDS]     the next gradient check or draw, "DONE", or "STOP"
    kbh_reduce.py score FOLDER                     kbh_look.json, and one line for each arm

Every arm is lane KBL's arm F, the setting that ships. What makes a draw a sound one of arm F is asked of lane KBL's scorer as it is (``kbl.faults``)."""
import argparse
import hashlib
import importlib.util
import itertools
import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def own_copy(name):
    """Another lane's file ``name``.py as a module of this kit's own. On the box it lies beside this one, in the repository in that lane's folder."""
    path = next(p for p in (HERE / f"{name}.py", HERE.parent / name[:3] / f"{name}.py") if p.exists())
    spec = importlib.util.spec_from_file_location(f"kbh_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(path.parent))
    return mod


kbl = own_copy("kbl_reduce")
kml = kbl.kml

# -- the pins: lane KBL's second box, but for the kernels' package, which holds the switch that arm X flips. At level 0 it is the pinned kernel --------------
E4B_SHA = "953fdf7d880430cc4981fe3a2f5765afbb4f98bc"
GNF4_SHA = "909c648b7f424d91234cdacd2a9ca7a0bea48ba6"
WITHOUT_THE_EDITS = (kbl.E4B_SHA, "bcbf5df9c344b0de18db85c952cc7b644d4f79fe")      # not the commit that holds every edit
TORCH, TRITON, TOKENS_SHA256, TEXT_SHA256, ARM_FILE_SHA256 = kbl.TORCH, kbl.TRITON, kbl.TOKENS_SHA256, kbl.TEXT_SHA256, kbl.ARM_FILE_SHA256
LAYERS, STEPS, ACCUM, PROFILED = kbl.LAYERS, kbl.STEPS, kbl.ACCUM, kbl.PROFILED
CLOCK_MHZ, LIMIT_GB = kbl.CLOCK_MHZ, kbl.LIMIT_GB
TOLERANCE = {}                                        # every gradient check asks for the same bytes
MOST_MOPS = 19.0                                      # one CPU core's speed: the question is about a slow host, and a faster one is refused at the door
PLAN = "KBH-LOOK.md"

# -- the arms --------------------------------------------------------------------------------------------------------------------------------------
BASE = {"NF4_QLORA_COMPACT_DELTA": "1", "KBL_KEEP": "F"}
SWITCHES = {"F": BASE}                              # what kml_box.py asks for: every arm here starts from this one
ARMS = {"F": "as it ships",
        "B": "bound, before Python starts, to one group of cores that share an L3 cache on the card's NUMA node",
        "G": "one full collection and gc.freeze() after the model is built; automatic collection stays on",
        "X": "the code switches, on and off in turn between steps: for their difference alone, never a step time",
        "A": "every code switch on, with G's part and B's where each showed no harm (compose)",
        "P": "a sampling profile of the main thread and the backward's; its times are not read"}
#: the code edits. Each switch is read at every call, and what ran is counted by its package: (module, {what: calls}). While it is off all its counts stand
#: still; on, those named ``new`` rise. ``None``: its commit is not there yet, and the kit refuses to be staged. The package's two switches are attributes,
#: which kbh_hook.py sets. The optimizer's count is of the waits for the card: one a tensor, or one a step. The saved state's is of the passes through a kept
#: layer that asked for it, beside the kept passes there were; that it took on each of their tensors is proven by the untimed checks (``placed``)
EDITS = {"one write": {"factor": "kernel", "env": "NF4_QLORA_ONE_WRITE", "off": "0", "on": "2", "counts": ("nf4_qlora", "ONE_WRITE_STATS"), "new": ("2",)},
         "one upload": {"factor": "kernel", "env": "GNF4_ONE_UPLOAD", "off": "0", "on": "1", "counts": ("nf4_grouped", "ONE_UPLOAD_STATS"), "new": ("built", "found")},
         "optimizer": {"factor": "package", "env": "KBH_ONE_WAIT", "off": "0", "on": "1", "counts": ("kbh_hook", "WAITS"), "new": ()},
         "saved state": {"factor": "package", "env": "KBH_DIRECT", "off": "0", "on": "1", "counts": ("experts4bit_qlora.engines.kept_tensors", "CALLS"), "new": ("1",)}}
#: where a kept layer has tensors that are made again, by the package's own names, and how many of them a pass has there on this model: 7 in all
PLACES = {"activation": 1, "cast_linear": 2, "down input": 1, "gate_up input": 1, "keys and values": 2}
FACTORS = ("kernel", "package")
ORDER = ("F-1", "B-1", "G-1", "X-1", "A-1", "F-2", "P-1")
DROP = ("P-1", "B-1", "G-1", "X-1")                   # what goes, in this order, when the time does not hold every draw that is left
DRAW_S = 380                                          # what a draw takes
GATES = ("gate-F", "gate-F-again", "gate-kernel", "gate-package", "gate-A")      # arm F twice, then the edits of each factor, then all of them


def unfinished():
    return [name for name, x in EDITS.items() if not (x["env"] and x["counts"])] + [f"the pin {sha[:12]}" for sha in (E4B_SHA, GNF4_SHA) if sha in WITHOUT_THE_EDITS]


def arm_of(tag):
    return tag.removeprefix("gate-").removesuffix("-again") if tag.startswith("gate-") else tag.rsplit("-", 1)[0]


def levels(on):
    """{switch: its level} where ``on`` holds the factors that are on."""
    return {name: x["on" if x["factor"] in on else "off"] for name, x in EDITS.items()}


def factors_on(arm):
    return {"A": FACTORS, "kernel": FACTORS[:1], "package": FACTORS[1:]}.get(arm, ())


def parts(tag, chosen=None):
    """What an arm has beside the code switches. For arm A ``chosen`` says it, which ``compose`` made on the box."""
    return () if tag in GATES else {"G": ("freeze",), "B": ("bound",), "A": tuple((chosen or {}).get("parts", ()))}.get(arm_of(tag), ())


def switches(tag, chosen=None):
    """The environment that a gradient check or a draw adds: arm F's own, every switch at a stated level, and what the hook has to know."""
    at = levels(plan_of(arm_of(tag))[0])
    return {**BASE, **{EDITS[name]["env"]: level for name, level in at.items()}, "KBH_ARM": arm_of(tag), "KBH_PARTS": " ".join(parts(tag, chosen))}


# -- arm X: which steps run which switches -----------------------------------------------------------------------------------------------------------
FIRST, BLOCK, SEED = 10, 2, 2387                      # blocks of two steps, from step 10 to the last one that no draw profiles: three times eight blocks
#: eight blocks, half of them on. In each pattern the even drift of the machine falls on both halves alike, and any two of the four are balanced against each
#: other: every pair of levels comes twice in the eight
PATTERNS = ((1, 1, -1, -1, -1, -1, 1, 1), (1, -1, 1, -1, -1, 1, -1, 1), (1, -1, -1, 1, 1, -1, -1, 1), (1, -1, -1, 1, -1, 1, 1, -1))
SIGNED = tuple(tuple(sign * x for x in p) for p in PATTERNS for sign in (1, -1))


def window():
    """The steps, counted from 1, that are compared one by one with those of the base draws."""
    return range(FIRST, STEPS - PROFILED + 1)


def eights():
    return len(window()) // (8 * BLOCK)


def others(taken):
    """The patterns that a factor may have had in eight blocks where the other factor has ``taken``."""
    return [p for p in SIGNED if p != taken and p != tuple(-x for x in taken)]


def drawn(seed=SEED):
    """{factor: its pattern in each eight}: two different ones at random, each either way round."""
    rng, out = random.Random(seed), {f: [] for f in FACTORS}
    for _ in range(eights()):
        first = rng.choice(SIGNED)
        out[FACTORS[0]].append(first)
        out[FACTORS[1]].append(rng.choice(others(first)))
    return out


def plan_of(arm):
    """[the factors that are on, for each step]. Before the compared steps arm X runs its four ways in turn: each has compiled what it needs by then."""
    if arm != "X":
        return [factors_on(arm)] * STEPS
    ways = [(), FACTORS[:1], FACTORS[1:], FACTORS]
    during = [tuple(f for f in FACTORS if d[f][e][b] > 0) for d in [drawn()] for e in range(eights()) for b in range(8) for _ in range(BLOCK)]
    before = [ways[i % 4] for i in range(FIRST - 1)]
    return [*before, *during, *[()] * (STEPS - len(before) - len(during))]


# -- is a draw what its name says --------------------------------------------------------------------------------------------------------------------
def look(r):
    return kml.record(r).get("look") or {}


def collections_as_named(own, k):
    """Why the collector was not set as the arm says; empty when it was."""
    c = k.get("collections") or {}
    edges = c.get("edges") or []
    if len(edges) != STEPS + 1 or len(c.get("steps") or []) != STEPS:
        return ["no record of the collector at every step"]
    out = [] if all(e["on"] for e in edges) else ["automatic collection was off"]
    if any((e["frozen"] > c["frozen_before"]) != ("freeze" in own) for e in edges):
        out.append(f"objects set aside from the collector: {sorted({e['frozen'] for e in edges})[:3]}, {c['frozen_before']} before the arm's own part")
    return out


def threads_as_named(own, k, box):
    """Why the two busy threads were not allowed on the CPUs that the arm says."""
    group, masks, out = (box or {}).get("complex") or {}, (k.get("host") or {}).get("masks") or [], []
    want = group.get("cpus" if "bound" in own else "allowed")
    for who in ("main", "backward"):
        seen = {m.get(who) for m in masks} or {None}
        if seen != {want} or not want:
            out.append(f"the {who} thread was allowed on {sorted(map(str, seen))[:2]}, not on {want}")
    return out


def did(name, n, level):
    """Did switch ``name`` do in a step what its level says, by that step's counts ``n``?"""
    x = EDITS[name]
    if not n:
        return False
    if name == "optimizer":                                # the arm's own wait at the step's end is one more
        return n["tensors"] > 0 and n["waits"] == (2 if level == x["on"] else n["tensors"] + 1)
    if name == "saved state":                              # in a step of long rows few layers are kept, or none
        return n["1"] == (n["kept"] if level == x["on"] else 0)
    new = sum(n.get(k, 0) for k in x["new"])
    return not any(n.values()) if level == x["off"] else all(n.get(k) for k in x["new"]) and sum(n.values()) - new <= new // 100


def kept_passes(record):
    """How many passes through a kept layer each step had, by the counts that were held against the table of the lengths (kbl.wrong_layers)."""
    kept = [n for _, n in record.get("kept_by_micro_batch") or []]
    return [sum(kept[i:i + ACCUM]) for i in range(0, len(kept), ACCUM)]


def switches_as_named(arm, k, kept):
    """Why the switches were not where the arm says, step by step, or did not do it. The profiler of the last steps waits for the card itself. ``kept``:
    the kept passes of each step, from another count than the switch's own."""
    told, want, out = k.get("levels") or [], [levels(on) for on in plan_of(arm)], []
    if told != want:
        at = next((i for i, (a, b) in enumerate(zip(told, want)) if a != b), min(len(told), len(want)))
        return [f"the switches in step {at + 1} are {told[at:at + 1]}, not {want[at:at + 1]}"]
    for name in EDITS:
        counts = (k.get("counts") or {}).get(name) or []
        upto = STEPS - PROFILED if name == "optimizer" else STEPS
        bad = next((i for i, (n, w) in enumerate(zip(counts[:upto], want)) if not did(name, n, w[name])), None)
        if len(counts) != STEPS or bad is not None:
            out.append(f"switch {name}: no count of what it did" if bad is None else f"switch {name} in step {bad + 1}: {counts[bad]}, and it is at {want[bad][name]}")
    said = [(n or {}).get("kept") for n in (k.get("counts") or {}).get("saved state") or []]
    if said != kept:
        at = next((i for i, (a, b) in enumerate(zip(said, kept)) if a != b), min(len(said), len(kept)))
        out.append(f"switch saved state counted {said[at:at + 1]} kept passes in step {at + 1}, not {kept[at:at + 1]}")
    return out


def optimizer_as_named(o):
    """Why the optimizer's edit is not the same optimizer, by its untimed proof on copies of every adapter (kbh_hook.py); empty when it is."""
    if not o or not o["tensors"] or not o["steps"]:
        return ["the optimizer's edit was not compared"]
    out = [f"the optimizer's edit gives other bytes: {o['different'][:4]}"] if o["different"] else []
    if o["direct"] != o["steps"] * o["of_8_bits"] or not o["direct"]:
        out.append(f"the optimizer's edit called the kernel itself {o['direct']} times for {o['of_8_bits']} tensors in {o['steps']} steps")
    if (o["waits"], o["waits_off"]) != (o["steps"] * o["groups"], o["steps"] * o["tensors"]):
        out.append(f"the optimizer waited {o['waits']} times with its edit and {o['waits_off']} without, in {o['steps']} steps of {o['groups']} groups with {o['tensors']} tensors")
    return out


def not_everywhere(p):
    """How the edit on the saved tensors did not take on all of them, by the proof of an untimed check (kbh_hook.Placed); None when it did. The gradients are
    right either way, but such a tensor is held whole and costs memory."""
    want = {place: [n * p["passes"]] * 2 for place, n in PLACES.items()}
    if p["places"] == want and p["again"] == p["named"] == sum(PLACES.values()) * p["passes"] and not p["other"]:
        return None
    return (f"in {p['passes']} kept passes {p['named']} tensors were named and the backward made one again {p['again']} times; {p['other']} hooks held another tensor; "
            f"[named, hooked] where a place falls short: { {x: p['places'].get(x) for x in {**want, **p['places']} if p['places'].get(x) != want.get(x)} or 'none' }")


def faults(tag, r, box):
    """Why this draw is not what its name says, its clock aside; empty when it is."""
    arm, own, k = arm_of(tag), parts(tag, r.get("chosen")), look(r)
    if r.get("status") != "ok":
        return [f"status {r.get('status')}: {str(r.get('reason'))[:200]}"]
    out = [] if r.get("tag") == tag else [f"the receipt calls itself {r.get('tag')}"]
    out += kbl.faults("F-1", {**r, "tag": "F-1"})
    if k.get("arm") != arm or tuple(k.get("parts", ())) != own:
        return [*out, f"the hook ran arm {k.get('arm')} with {k.get('parts')}, not {arm} with {list(own)}"]
    if any(len(k.get(x) or []) != STEPS for x in ("compiled", "uploads")):
        out.append("no count of the compiles and uploads of every step")
    if any(len(k["host"].get(x) or []) != STEPS for x in ("process", "pinned", "cpus")):
        out.append("no reading of the host at every step's edge")
    out += [*collections_as_named(own, k), *threads_as_named(own, k, box), *switches_as_named(arm, k, kept_passes(kml.record(r)))]
    if arm == "P" and not (k.get("samples") or {}).get("taken"):
        out.append("no samples")
    return out


# -- the gradient checks: the edits of each factor, then all, against arm F, whose second reading is the control ---------------------------------------------------
def other_bytes(made, reference, doc):
    """Why two readings that the shared gate calls the same are not the same bytes: it lets a zero's sign pass, and this look does not. The second word is the
    digest over every name and every gradient's bytes, which each process wrote itself."""
    out = [f"{made.get('zero_signs')} gradients differ in the sign of a zero"] if made.get("zero_signs") != 0 else []
    mine, its = doc.get("gradients_sha256"), reference.get("gradients_sha256")
    return out + ([] if mine and mine == its else [f"the digests of all gradients are {str(mine)[:16]} and the reference's {str(its)[:16]}"])


def gradients(folder):
    out, pins = {}, {"experts4bit-qlora": E4B_SHA, "grouped-nf4-gemm": GNF4_SHA}
    reference = kml._read(folder / f"{GATES[0]}.json") or {}
    for gate in GATES[1:]:
        arm, doc = arm_of(gate), kml._read(folder / f"{gate}.json")
        made = kml._read(folder / f"grad_gate-{arm}.json")
        if doc is None:
            out[arm] = {"verdict": "NOT RUN", "why": ["its process left no record"]}
            continue
        why = [f"refused: {doc['refused']}"] if doc.get("refused") else []
        why += [f"out of memory: {doc['out_of_memory']}"] if doc.get("out_of_memory") else []
        for g, d in ([(gate, doc)] if arm != "F" else [(GATES[0], reference), (gate, doc)]):
            sizes, ad = d.get("positions") or [], d.get("adapters") or {}
            why += [*kbl.another_arm("F", d), *kbl.wrong_layers("F", [sizes], d.get("kept_by_micro_batch"))]
            if d.get("commits") != pins:
                why.append(f"the installed packages are {d.get('commits')}, not the pinned ones")
            if len(set(sizes)) != ACCUM or d.get("attention_ran") != kbl.attention(kbl.step_layers("F", sizes)):
                why.append(f"attention's runs layer by layer are not arm F's over micro-batches of {sizes} positions")
            if not ad.get("trained") or ad.get("in_one_only") or ad.get("installed") != ad["trained"] or d.get("for_inference") != 0:
                why.append(f"the adapters that train are not the ones that are installed, or a module was not in training mode: {ad}, {d.get('for_inference')}")
            if made and ({x: made.get(x) for x in ("base", "batch_sha256", "objective")} != d.get("first_step") or made.get("expected") != ad.get("installed")):
                why.append("the record is of another step, or of other adapters, than the ones that ran")
            for name, level in levels(factors_on(arm_of(g))).items():
                n = (d.get("counts") or {}).get(name)
                if name != "optimizer" and not did(name, n, level):      # a check takes no optimizer step: that edit has its own proof
                    why.append(f"switch {name}: {n}, and the check is of level {level}")
            kept, n = sum(kept_passes(d)), (d.get("counts") or {}).get("saved state") or {}
            if n.get("kept") != kept or d.get("placed") and d["placed"]["passes"] != kept:
                why.append(f"{kept} kept passes, and the switch of the saved state counted {n} and {(d.get('placed') or {}).get('passes')}")
        if "package" in factors_on(arm):
            p = doc.get("placed")
            why += [*optimizer_as_named(doc.get("optimizer")), *([] if p and p["again"] else ["the edit on the saved tensors made none of them again"])]
        if made and (made.get("reference"), made.get("arm"), made.get("kind")) != ("F", arm, "repeat" if arm == "F" else "arms"):
            why.append(f"a record of {made.get('arm')} against {made.get('reference')}, kind {made.get('kind')}")
        if made and (made.get("tolerance") is not None or made.get("commits") != {"reference": pins, "arm": pins}):
            why.append(f"tolerance {made.get('tolerance')}, packages {made.get('commits')}")
        if made and arm != "F" and (made.get("control") or {}).get("verdict") != "PASS":
            why.append("compared without the reference's second reading")
        says, reasons = kml.grad_gate.verdict(made)       # read again from the record's counts
        if says == "PASS" and (literal := other_bytes(made, reference, doc)):
            says, reasons = "DIFFER", literal
        out[arm] = {"verdict": "VOID" if why else says, "why": [*why, *reasons], "first_step": doc.get("first_step"),
                    **{x: (made or {}).get(x) for x in ("expected", "same_bytes", "zero_signs", "worst")}, "gradients_sha256": doc.get("gradients_sha256"), "placed": doc.get("placed"),
                    "peak_allocated": doc.get("peak_allocated")}
    return out


# -- the next one ------------------------------------------------------------------------------------------------------------------------------------
def compose(found, box):
    """Which parts arm A takes beside the code switches: the rule for "it showed no harm", kept before the run (KBH-LOOK.md). Each is read against the first
    base draw, the only one there is by then. The set-aside objects by the collector's own time, which one process measures in itself; the bound cores by
    the step, where a part that does nothing is left out half the time, since two equal processes differ by some 40 ms."""
    base, out, why = found.get("F-1"), [], {}
    for tag, part in (("G-1", "freeze"), ("B-1", "bound")):
        r = found.get(tag)
        bad = ["not run"] if r is None else [x for t, d in (("F-1", base), (tag, r)) for x in [*faults(t, d, box), *(kml.clock_fault(d) if d.get("status") == "ok" else [])]]
        if not bad and part == "freeze":
            was, now, more = collector(look(base))["ms_a_step"], collector(look(r))["ms_a_step"], look(r)["allocated"][window()[-1]] - look(base)["allocated"][window()[-1]]
            why[part] = f"the collector takes {now} ms a step, {was} without it; {more / 1e6:+.1f} MB allocated at the end"
            bad = [] if now < was and more <= 10e6 else ["harm"]
        elif not bad:
            gap = list(gaps(r, [base]).values())
            middle, mean = typical(gap), statistics.mean(map(sum, gap))
            why[part] = f"{middle:+.1f} ms a step, {mean:+.1f} by the mean"
            bad = [] if middle <= 0 and mean <= 0 else ["harm"]
        why.setdefault(part, "; ".join(bad))
        out += [] if bad else [part]
    return {"parts": out, "why": why}


def next_one(checked, draws, said, found, box, left=None):
    """The next gradient check or draw. The base arm has to repeat itself and its first draw has to be sound, or nothing can be compared. An arm that fails
    fails alone. Only a failed clock earns a repeat, one in the whole run and at once, since the draws are compared with their neighbours. ``left``: the
    seconds that remain for draws."""
    if GATES[1] in checked and said["F"]["verdict"] != "PASS":
        return "STOP"
    gate = next((g for g in GATES if g not in checked), None)
    if gate:
        return gate
    if draws and (ORDER[0] not in found or faults(ORDER[0], found[ORDER[0]], box)):
        return "STOP"
    if len(draws) == 2 and all((found.get(t, {}).get("clock") or {}).get("verdict") != "PASS" for t in draws):
        return "STOP"                                     # the card doesn't hold its clock
    right = all(x["verdict"] == "PASS" for x in said.values())
    # wrong gradients: no speed of the edits is worth a draw. No group of cores (kbh_host.choose): there is nothing to bind to
    waiting = [t for t in ORDER if t not in draws and (right or arm_of(t) not in ("X", "A")) and (box["complex"]["cpus"] or arm_of(t) != "B")]
    last = draws[-1] if draws and len(set(draws)) == len(draws) else None
    if last in found and (found[last].get("clock") or {}).get("verdict") in ("REFUSE", "UNREAD") and not faults(last, found[last], box):
        waiting.insert(0, last)
    for t in DROP:
        if left is not None and left < DRAW_S * len(waiting) and t in waiting:
            waiting.remove(t)
    return waiting[0] if waiting else "DONE"


def hand_out(folder, left=None):
    """The box script's step: the next check or draw, written down before it starts, and with arm A what it is made of."""
    logs = [folder / "gates-started.txt", folder / "draws-started.txt"]
    checked, draws = (f.read_text(encoding="utf-8").split() if f.exists() else [] for f in logs)
    found, box = receipts(folder), kml._read(folder / "box.json")
    tag = next_one(checked, draws, gradients(folder), found, box, left)
    if tag == "A-1":
        (folder / "arm-A.json").write_text(json.dumps(compose(found, box), indent=1) + "\n", encoding="utf-8")
    if tag in draws:                                       # its first try stays beside it
        for old in (folder / f.format(tag) for f in (*kml.FILES, "start-{}.json", "samples-{}.txt")):
            if old.exists():
                old.rename(old.with_name(f"{old.stem}.first{old.suffix}"))
    if tag not in ("STOP", "DONE"):
        with open(logs[tag not in GATES], "a", encoding="utf-8") as f:
            f.write(f"{tag}\n")
    return tag


def receipts(folder, end=""):
    """{tag: receipt, with what lies beside it}; ``end`` ".first" reads a try that was repeated."""
    return {t: {**r, "clock": kml._read(folder / f"clock-{t}{end}.json"), "start": kml._read(folder / f"start-{t}{end}.json"), "host_load": kml._load(folder / f"gpuclk-{t}{end}.txt"),
                "chosen": kml._read(folder / "arm-A.json") if t == "A-1" else None}
            for t, r in ((t, kml._read(folder / f"{t}{end}.json")) for t in ORDER) if r}


for _mod in (kbl, kml):                                    # their scorers ask for these pins
    _mod.E4B_SHA, _mod.GNF4_SHA = E4B_SHA, GNF4_SHA


# -- what the draws say ----------------------------------------------------------------------------------------------------------------------------
GOAL_S = 1.925                                        # what the registered test will ask of both its draws, under 24.0 GB allocated
T95 = {5: 2.571, 19: 2.093}                           # Student's t, two-sided, by the blocks less the levels that are fitted


def card(r):
    """[[ms of each micro-batch, then of the clipping and the optimizer's step] for each step], on the card's clock."""
    return [b["card_ms"] for b in kml.record(r)["micro_batches"]]


def gaps(r, bases):
    """{step: [this draw's part of the step less the mean of the base draws' same part]} over the compared steps."""
    own, base = card(r), [card(b) for b in bases]
    return {s: [x - statistics.mean(o[s - 1][i] for o in base) for i, x in enumerate(own[s - 1])] for s in window()}


def typical(rows):
    """What a step gains or loses by the middle of its parts: ``ACCUM`` times the median micro-batch, and the median rest. A stall does not move it."""
    return ACCUM * statistics.median(x for r in rows for x in r[:ACCUM]) + statistics.median(r[ACCUM] for r in rows)


def with_stalls(rows):
    return statistics.mean(map(sum, rows))


def half(pattern, values):
    """On less off over one eight."""
    return sum(p * v for p, v in zip(pattern, values)) / 4


def flipped(r, bases, plan=None):
    """{factor: what its edits change, in ms a step}. ``by_chance``: of all orders that this factor could have had beside the other one's own, 6 in each
    eight, the share whose difference is as large. They are all counted, none is drawn. ``within_95``: from the scatter of the blocks about the two
    factors' levels in their eight."""
    gap, plan, out = gaps(r, bases), plan or drawn(), {}
    blocks = [[gap[s] for s in window()[i:i + BLOCK]] for i in range(0, 8 * BLOCK * eights(), BLOCK)]
    for read, name in ((typical, "ms_a_step"), (with_stalls, "mean_with_the_stalls")):
        value = [read(b) for b in blocks]
        by_eight = [value[8 * e:8 * e + 8] for e in range(eights())]
        change = {f: statistics.mean(half(p, v) for p, v in zip(plan[f], by_eight)) for f in FACTORS}
        for f in FACTORS:
            out.setdefault(f, {})[name] = round(change[f], 1)
            if read is typical:
                out[f]["unrounded"] = change[f]
        if read is typical:
            rest = [v - statistics.mean(of) - sum(change[f] / 2 * plan[f][e][b] for f in FACTORS) for e, of in enumerate(by_eight) for b, v in enumerate(of)]
            free = len(rest) - len(by_eight) - len(FACTORS)
            wide = T95[free] * (sum(x * x for x in rest) / free) ** 0.5 * 2 / len(rest) ** 0.5
            for f, other in zip(FACTORS, reversed(FACTORS)):
                could = [[half(p, v) for p in others(taken)] for taken, v in zip(plan[other], by_eight)]
                every = [statistics.mean(x) for x in itertools.product(*could)]
                share = sum(abs(x) >= abs(change[f]) - 1e-9 for x in every) / len(every)
                out[f].update(within_95=round(wide, 1), orders=len(every), by_chance=round(share, 4), by_eight=[round(half(p, v), 1) for p, v in zip(plan[f], by_eight)],
                              says="NOT TOLD APART" if share > 0.05 else "FASTER" if change[f] < 0 else "SLOWER")
    return out


def tens(values):
    """Median and mean of each ten steps, in ms: the drift inside a process."""
    return [[round(statistics.median(v), 1), round(statistics.mean(v), 1)] for v in (values[i:i + 10] for i in range(0, len(values), 10)) if v]


def collector(k):
    """What Python's collector took inside the compared steps."""
    c, w = k["collections"], window()
    steps = [c["steps"][s - 1] for s in w]
    return {"ms_a_step": round(sum(sum(s["ms"]) for s in steps) / len(steps), 2), "young_a_step": round(sum(s["times"][0] + s["times"][1] for s in steps) / len(steps), 1),
            "full": [[x["step"], x["micro_batch"], x["ms"], x["thread"]] for x in c["full"] if x["step"] in w]}


def stalls(r, bases, over=100.0):
    """[[step, micro-batch, ms more than the base draws, ms of the full collections that ran inside it]]: does a stall coincide with a collection?"""
    full = {}
    for x in look(r)["collections"]["full"]:
        full[x["step"], x["micro_batch"]] = full.get((x["step"], x["micro_batch"]), 0) + x["ms"]
    return [[s, i + 1, round(x), round(full.get((s, i + 1), 0))] for s, row in gaps(r, bases).items() for i, x in enumerate(row[:ACCUM]) if x > over]


def host_of(k):
    """Medians over the compared steps of what the kernel counted of each thread."""
    out, h = {}, k["host"]
    for who, rows in h["counts"].items():
        for name, col in zip(h["names"], zip(*[rows[s - 1] for s in window()])):
            known = [x for x in col if x is not None]
            out.setdefault(who, {})[name.replace("_ns", "_ms")] = round(statistics.median(known) / (1e6 if name.endswith("_ns") else 1), 2) if known else None
    mhz = {who: [m[who] for m in h["mhz"] if m.get(who)] for who in ("main", "backward")}
    whole = {}                                             # the whole process: the CPU time by its median, what should not happen by its sum
    for where in ("process", "pinned"):
        for name, col in zip(h[f"{where}_names"], zip(*[h[where][s - 1] for s in window()])):
            whole[name] = None if None in col else round(statistics.median(col), 1) if name in ("cpu_ms", "pinned_bytes") else round(sum(col), 1)
    ran = {who: sorted({c[who] for c in h["cpus"][FIRST - 1:] if c.get(who) is not None}) for who in ("main", "backward")}
    return {**out, "process": whole, "mhz": {who: round(statistics.median(v)) if v else None for who, v in mhz.items()}, "cpus_it_ran_on": {who: len(v) for who, v in ran.items()},
            "memory_gb_by_node": h["memory_by_node"],
            "waits_for_the_card_ms": round(statistics.median(h["waited_ms"][s - 1] for s in window()), 2), "the_last_of_them_ms": round(statistics.median(h["drain_ms"][s] for s in window()), 2)}


def told(tag, r, bases):
    """One sound draw, described."""
    k, steps, w = look(r), r["step_ms"], window()
    held = k["allocated"]                                 # after each step; from the first one on the optimizer's state is there
    out = {"steps_ms_by_ten": tens(steps), "collector": collector(k), "host": host_of(k), "peak_allocated_gb": r["peak_vram_gb"], "longest_micro_batch_peaks_gb": kbl.longest_peaks(r),
           "allocated_grew_by_mb": round((held[w[-1]] - held[1]) / 1e6, 2), "tracked_objects": [[x["after_step"], x["tracked"], x["frozen"]] for x in k["objects"]],
           "start": r.get("start"), "this_process": {**{x: k["layout"][-1][x] for x in ("starts", "held", "a_hash", "random_addresses", "huge_pages", "kb")}, "first_ran_on": k["ran_first_on"]}, "clock_mhz": (r.get("clock") or {}).get("sm_median"), "host_load_median": r.get("host_load")}
    out["uploads_a_step"] = statistics.median(k["uploads"][s - 1] for s in w)
    out["compiled_in_steps"] = [[s, k["compiled"][s - 1]] for s in w if k["compiled"][s - 1]]      # marked, and still in the score
    if arm_of(tag) == "X":
        ways = {" and ".join(on) or "neither": [s for s in w if plan_of("X")[s - 1] == on] for on in dict.fromkeys(plan_of("X"))}
        out["by_way"] = {way: {"steps": len(at), "uploads": statistics.median(k["uploads"][s - 1] for s in at), "waits": statistics.median(k["counts"]["optimizer"][s - 1]["waits"] for s in at),
                               "waited_ms": round(statistics.median(k["host"]["waited_ms"][s - 1] for s in at), 2),
                               "collections": round(statistics.mean(sum(k["collections"]["steps"][s - 1]["times"]) for s in at), 1),
                               "collector_ms": round(statistics.mean(sum(k["collections"]["steps"][s - 1]["ms"]) for s in at), 2)} for way, at in ways.items()}
    if arm_of(tag) not in ("X", "P"):                     # these two have no step time to give
        out = {"s_per_step": r["s_per_step_median_11plus"], "mean_s_compared_steps": round(statistics.mean(steps[s - 1] for s in w) / 1e3, 4), **out}
    against = {b: x for b, x in bases.items() if b != tag}
    if arm_of(tag) != "P" and against:
        out["stalls"] = stalls(r, list(against.values()))
        out["against"] = {b: {"ms_a_step": round(typical(list(g.values())), 1), "mean_with_the_stalls": round(with_stalls(g.values()), 1),
                              "by_ten": [round(typical([x for s, x in g.items() if (s - 1) // 10 == t]), 1) for t in sorted({(s - 1) // 10 for s in w})]}
                          for b, g in ((b, gaps(r, [x])) for b, x in against.items())}
    return out


def void(found, said, box, plan, firsts):
    """{tag: why it says nothing}, and "the box" when nothing can be compared."""
    out = {}
    for t in ORDER:
        r = found.get(t)
        why = ["not run"] if r is None else [*faults(t, r, box), *(kml.clock_fault(r) if r.get("status") == "ok" else [])]
        for g in ["F", *(("kernel", "package", "A") if arm_of(t) in ("X", "A") else ())] if r else ():
            if (said.get(g) or {}).get("verdict") != "PASS":
                why.append(f"gradients of {g}: {(said.get(g) or {}).get('verdict')}")
            elif r.get("status") == "ok" and kml.another_step(kml.record(r), said[g]):
                why.append("its rows do not form the step whose gradients were checked")
        if t in firsts and (firsts[t].get("clock") or {}).get("verdict") not in ("REFUSE", "UNREAD"):
            why.append("repeated, and its first try's clock had not failed")
        if why:
            out[t] = why
    good, whole = [r for t, r in found.items() if t not in out], []
    same = [*((key, lambda r, key=key: r.get(key)) for key in kml.SAME), ("host", kml.host), ("order of micro-batches", lambda r: [b["positions"] for b in kml.record(r)["micro_batches"]])]
    whole += [f"more than one {what}" for what, read in same if len({json.dumps(read(r), sort_keys=True) for r in good}) > 1]
    if (box or {}).get("plan_sha256") != plan:
        whole.append("the box held another plan")
    return {**out, "the box": whole} if whole else out


def seconds(r):
    """The registered step time, the median from step 11 on, before any rounding of it."""
    return statistics.median(r["step_ms"][10:]) / 1e3


def over(s):
    return f"{abs(s - GOAL_S) * 1e3:.1f} ms {'under' if s < GOAL_S else 'NOT under'} {GOAL_S}"


def score(found, said, box, plan, firsts=None):
    firsts = firsts or {}
    lost = void(found, said, box, plan, firsts)
    doc = {"what": "an unregistered look on one host: it chooses what a registered test tries, and none of its numbers is a result",
           "packages": {"experts4bit-qlora": E4B_SHA, "grouped-nf4-gemm": GNF4_SHA}, "gradients": said, "void": lost,
           "host": {x: (box or {}).get(x) for x in ("cpu", "physical_cores", "single_thread_mops", "complex", "driver", "memory_gib")}}
    if "the box" in lost:
        return {**doc, "says": ["NOTHING CAN BE COMPARED: " + "; ".join(lost["the box"])]}
    good = {t: found[t] for t in ORDER if t in found and t not in lost}
    bases = {t: r for t, r in good.items() if arm_of(t) == "F"}
    doc["draws"] = {t: told(t, r, bases) for t, r in good.items()}
    doc["repeated"] = {t: {"clock_mhz": (r.get("clock") or {}).get("sm_median"), "s_per_step": r.get("s_per_step_median_11plus")} for t, r in firsts.items()}      # recorded, never scored
    late = {t: d["compiled_in_steps"] for t, d in doc["draws"].items() if d["compiled_in_steps"]}
    s = {t: r["s_per_step_median_11plus"] for t, r in good.items()}
    lines = ["F " + (" and ".join(str(s[t]) for t in bases) or "NOT READ") + " s a step"]
    lines += [f"VOID {t}: {why[0][:300]}" for t, why in lost.items() if why != ["not run"]]
    peaks = {a: x["peak_allocated"] / 1e9 for a, x in said.items() if x.get("peak_allocated")}
    lines += ["PEAKS OF THE GRADIENT CHECKS, GB ALLOCATED: " + ", ".join(f"{a} {x:.3f}" for a, x in peaks.items())] if peaks else []
    lines += [f"THE EDIT ON THE SAVED TENSORS DID NOT TAKE EVERYWHERE in the check of {a}: {not_everywhere(x['placed'])}" for a, x in said.items() if x.get("placed") and not_everywhere(x["placed"])]
    lines += [f"{t} WAS REPEATED: the card's clock failed in its first try, {x['clock_mhz']} MHz" for t, x in doc["repeated"].items()]
    lines += [f"A COMPILE IN COMPARED STEPS OF {t}: {', '.join(str(s) for s, _ in at)}; they stay in the score" for t, at in late.items()]
    for t in ("B-1", "G-1"):
        if t in good and bases:
            lines.append(f"{arm_of(t)} {s[t]} s; " + ", ".join(f"{x['ms_a_step']:+} ms a step against {b}, {x['mean_with_the_stalls']:+} by the mean" for b, x in doc["draws"][t]["against"].items()))
    if "X-1" in good and bases:
        doc["edits"] = flipped(good["X-1"], list(bases.values()))
        lines += [f"THE EDITS OF THE {f.upper()} {x['ms_a_step']:+} ms a step, within {x['within_95']}, by chance {x['by_chance']}: {x['says']}" for f, x in doc["edits"].items()]
        # what a user gets from the packages: added up, not measured in one run. From the slower base draw, for a registered test asks both of its draws
        if len(bases) == 2:
            doc["parts_that_ship_s"] = ships = max(map(seconds, bases.values())) + sum(x["unrounded"] for x in doc["edits"].values()) / 1e3
            lines.append(f"THE PARTS THAT SHIP, ADDED UP, {ships:.4f} s: {over(ships)}")
    if "A-1" in good:
        fits = kbl.under_the_limit(good["A-1"])
        lines.append(f"ALL TOGETHER, WITH {' AND '.join(parts('A-1', good['A-1']['chosen'])).upper() or 'THE EDITS ALONE'}, {s['A-1']} s: {over(s['A-1'])}, memory {'under' if fits else 'NOT UNDER'} {kbl.GOAL_GB:g} GB")
        if "parts_that_ship_s" in doc:
            doc["worth_a_registered_test"] = doc["parts_that_ship_s"] < GOAL_S and fits
    lacks = [what for what, there in (("both draws of F", len(bases) == 2), ("the edits' difference", "edits" in doc), ("arm A's memory", "A-1" in good)) if not there]
    lines.append("WORTH A REGISTERED TEST: " + (f"NOT DECIDED, without {' and '.join(lacks)}" if lacks else "YES" if doc["worth_a_registered_test"] else "NO"))
    return {**doc, "says": lines}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=("score", "next"))
    p.add_argument("folder", type=Path)
    p.add_argument("--left", type=int, help="seconds that remain for draws")
    p.add_argument("--plan", type=Path, default=HERE / PLAN)
    a = p.parse_args()
    if a.what == "next":
        print(hand_out(a.folder, a.left))
        return
    doc = score(receipts(a.folder), gradients(a.folder), kml._read(a.folder / "box.json"), hashlib.sha256(a.plan.read_bytes()).hexdigest(), receipts(a.folder, ".first"))
    (a.folder / "kbh_look.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print("\n".join(doc["says"]))
    print("LOOK " + "; ".join(doc["says"]))


if __name__ == "__main__":
    main()
