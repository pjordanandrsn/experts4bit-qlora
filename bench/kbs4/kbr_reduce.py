#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBR: is a step under 1,925 ms, with every peak under 24 GB allocated, on what a user of these two packages gets? Its pins, its arms, its bars, the next
check or draw for the box script, and the verdict (KBR-PREREG.md). Standard library only.

    kbr_reduce.py next FOLDER     the next gradient check or draw, "DONE", or "STOP"
    kbr_reduce.py score FOLDER    kbr_verdict.json, and the verdict on the last line

Built on lane KBL's scorer as it is (``kbl.faults``, ``kbl.gradients``), which stands on lane KML's. New here: nothing is switched on by a variable, so what ran
is proven by the packages' own counts in every step; and the two bars are read before any rounding."""
import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent


def own_copy(name):
    """Another lane's file ``name``.py as a module of this lane's own. On the box it lies beside this one, in the repository in that lane's folder."""
    path = next(p for p in (HERE / f"{name}.py", HERE.parent / name[:3] / f"{name}.py") if p.exists())
    spec = importlib.util.spec_from_file_location(f"kbr_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(path.parent))
    return mod


kbl = own_copy("kbl_reduce")
kml = kbl.kml

# -- the pins ----------------------------------------------------------------------------------------------------------------------------------------
E4B_SHA = "4807f8a0ffe91fa7a31bb947a343d8cd24fd31ba"
GNF4_SHA = "4dd4f227dfc5bc9b40640e9f775ada5f00037fc6"
TRITON = "3.7.1"
OPEN = ()                                             # what is not decided yet: while a name stands here the kit refuses to be staged, and no box runs it
TORCH, TOKENS_SHA256, TEXT_SHA256, ARM_FILE_SHA256 = kbl.TORCH, kbl.TOKENS_SHA256, kbl.TEXT_SHA256, kbl.ARM_FILE_SHA256
PYTHON = (3, 11)                                      # the interpreter that the host's one-core reading and lane KBL's second box had
PLAN = "KBS-PREREG-AMENDMENT-3.md"

# -- the arms ----------------------------------------------------------------------------------------------------------------------------------------
LAYERS, STEPS, ACCUM, PROFILED = kbl.LAYERS, kbl.STEPS, kbl.ACCUM, kbl.PROFILED
TENSORS = 576                                         # adapters that train, each large enough for 8-bit state
#: D is what these packages do by themselves, F the same with ``keep_layers_under_gb=24.0`` and nothing else. KBL_KEEP tells lane KBL's hook to ask the package
#: for it: the training arm builds its model without a setup
SWITCHES = {"D": {}, "F": {"KBL_KEEP": "F"}}
ORDER = ("D-1", "F-1", "F-2", "D-2")
DRAWS = {"D": ("D-1", "D-2"), "F": ("F-1", "F-2")}
GATES = ("gate-D", "gate-D-again", "gate-F")
TOLERANCE = {}                                        # every gradient must be D's bytes; the sign of a zero does not count
CLOCK_MHZ, CARD, DRIVERS = kbl.CLOCK_MHZ, "5090", (580, 615)
#: what a user might set and this kit never does, to any value, zero included
VARIABLES = ("NF4_QLORA_COMPACT_DELTA", "NF4_QLORA_ONE_WRITE", "GNF4_ONE_UPLOAD")
#: the variables of either package, of PyTorch's allocator and of cuBLAS that a process of this kit has: the two pins, the allocator's setting that every lane
#: on this recipe has used, and what tells the hook its arm. A gradient check has four more
ITS_OWN = ("E4B_SHA", "GNF4_SHA", "PYTORCH_CUDA_ALLOC_CONF")
OF_A_CHECK = ("CUBLAS_WORKSPACE_CONFIG", "E4B_TRAIN_DETERMINISTIC", "KML_GATE", "KML_GRADIENTS")
#: where a kept layer has tensors that its backward makes again, by the package's own names: (calls a pass, tensors a pass)
PLACES = {"activation": (1, 1), "cast_linear": (2, 2), "down input": (1, 1), "gate_up input": (1, 1), "keys and values": (1, 2)}
#: the one place that a micro-batch without padding does not have: transformers then drops the mask, and torch copies the keys and values by itself
NEEDS_A_MASK = "keys and values"

# -- the bars, each read before any rounding ---------------------------------------------------------------------------------------------------------
BAR_MS, BAR_BYTES, LOSS = 1925.0, 24_000_000_000, Decimal("0.005")
MOPS = (15.0, float("inf"))                           # one core's speed, from the one reading at the door. The second side takes a faster host too: KBS-PREREG-AMENDMENT-2.md
SAME_CLOCK_MS = 0.1                                   # the arm writes a step to 0.1 ms, so the hook's own reading of it lies within half of that, and the calls between
MET = "THE REGISTERED REQUIREMENT IS MET ON THIS CONFIGURATION"
MEMORY, SPEED, INCOMPLETE, QUALITY = "MEMORY REQUIREMENT MISSED", "SPEED REQUIREMENT MISSED", "INCOMPLETE", "QUALITY REQUIREMENT MISSED"
DIFFER = "NOT MET: THE GRADIENTS OF F ARE NOT D'S, AND F WAS NOT TIMED"
NO_ROOM = "NOT MET: F RAN OUT OF MEMORY IN ITS GRADIENT CHECK, AND WAS NOT TIMED"
NOT_SAID = "It is no claim that this recipe runs on a card with 24 GB, and none about any other trainer."

kbl.use("kbl-5090-2")                                 # draws, checks and arms as on that box, and then this lane's pins
for _name in ("E4B_SHA", "GNF4_SHA", "TRITON"):
    setattr(kbl, _name, globals()[_name])
    setattr(kml, _name, globals()[_name])
assert (kbl.ORDER, kbl.GATES, kbl.KEEP) == (ORDER, GATES, ("F",))
step_layers, arm_of = kbl.step_layers, kml.arm_of


def arm(tag):
    return tag.rsplit("-", 1)[0]


# -- what a step must have counted -------------------------------------------------------------------------------------------------------------------
def positions(rows):
    """The padded positions of each micro-batch, from the lengths of its rows."""
    return [len(r) * max(r) for r in rows]


def places(name, rows):
    """{place: how many kept passes have it} over micro-batches whose rows are ``rows`` tokens long. Rows of one length need no padding."""
    kept = step_layers(name, positions(rows))
    masked = sum(n for n, r in zip(kept, rows) if len(set(r)) > 1)
    return {p: n for p in PLACES for n in [masked if p == NEEDS_A_MASK else sum(kept)] if n}


def expected(name, rows, optimizer=True):
    """The packages' own counts over one optimizer step of micro-batches whose rows are ``rows`` tokens long. A frozen product runs twice a layer pass; a layer
    that is not kept has two forward passes, and each layer has one backward. Each count is an equality with all products of the step: kept layers alone cannot
    reach it."""
    products = 2 * sum(2 * LAYERS - n for n in step_layers(name, positions(rows)))
    once = products if name == "F" else 0                  # the kernels' own default writes a block once where the compact form serves the call, so never in D
    calls = sum(PLACES[p][0] * n for p, n in places(name, rows).items())
    out = {"one write": {"1": 0, "2": once, "auto": once}, "one upload": {"served": products, "not_served": 0, "auto": products, "backward": 2 * LAYERS * len(rows)},
           "kept tensors": {"direct": calls, "again": 0, "whole": 0}, "fell back": {}}
    return {**out, "optimizer": {"direct": TENSORS, "bitsandbytes": 0}} if optimizer else out


def as_counted(got):
    """The record's counts in the form of ``expected``: a grouping that was built and one that was found again were both served from one upload."""
    got = {k: dict(v) if isinstance(v, dict) else v for k, v in (got or {}).items()}
    up = got.get("one upload")
    if isinstance(up, dict):
        up["served"] = up.pop("built", 0) + up.pop("found", 0)
    return got


def below_none(got):
    """The counters that ran backwards: a sum could hide one."""
    return sorted(k for k, v in (got or {}).items() if (below_none(v) if isinstance(v, dict) else isinstance(v, int) and v < 0))


def wrong_counts(name, rows, got, optimizer=True):
    back, got = below_none(got), as_counted(got)
    return [f"{what} counted {got.get(what)}, not {want}" for what, want in expected(name, rows, optimizer).items() if got.get(what) != want] + ([f"below none: {', '.join(back)}"] if back else [])


def unbound(got):
    """The packages whose own launches did not go through their binding: under another Triton they take its slower way without a word."""
    n = {p: ((got or {}).get("bound") or {}).get(p, {}).get("prebound") for p in ("experts4bit-qlora", "grouped-nf4-gemm")}
    return [p for p, x in n.items() if type(x) is not int or x <= 0]


def wrong_start(name, start, check=False):
    """What the process was given, written down before it existed. A variable that is set to its default is set."""
    if not start:
        return ["nobody wrote down what the process was given"]
    env, want = set(start.get("environment") or {}), {*ITS_OWN, *SWITCHES[name], *(OF_A_CHECK if check else ())}
    out = [f"its environment has {', '.join(sorted(env - want))}"] if env - want else []
    out += [f"its environment lacks {', '.join(sorted(want - env))}"] if want - env else []
    if tuple(start.get("python") or ())[:2] != PYTHON:
        out.append(f"Python {start.get('python')}, not {PYTHON[0]}.{PYTHON[1]}")
    return out


def own(r):
    return kml.record(r).get("own") or {}


def finite(xs, n):
    return isinstance(xs, list) and len(xs) == n and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0 for x in xs)


def peaks(r):
    """Every allocated peak that the memory bar is held against, in bytes: the run's, and forward and backward of both passes over the longest text."""
    h, out = kml.record(r), {}
    out["the 60 steps"] = (h.get("edges") or [{}])[-1].get("peak_allocated")
    for which, p in zip(("the longest text, first in its step", "the longest text, later in its step"), (h.get("longest_micro_batch") or {}).get("passes") or []):
        at = [(p.get(x) or {}).get("peak") for x in ("forward", "loss_backward")]
        out[which] = None if None in at else max(at)
    return out


def ms(r):
    """The registered step time: the median of steps 11 to 60, on the hook's clock, which is not rounded."""
    return statistics.median(own(r)["step_ms"][10:])


UNTIMED = ("third_micro_batch", "longest_micro_batch")


def wrong_lengths(name, h, mine):
    """The two untimed lengths, whose peaks are held against the memory bar: each ran twice, as the first of a step and as a later one, with every default on."""
    if any((h.get(x) or {}).get("out_of_memory") for x in UNTIMED):
        return []                                          # ``unresolved`` or ``without_room`` tells of it
    rows = mine.get("untimed_rows") or {}
    if any(not rows.get(x) or positions([rows[x]]) != [(h.get(x) or {}).get("slots")] for x in UNTIMED):
        return ["the lengths of the rows are not those of the two untimed micro-batches"]
    a, b = (expected(name, [rows[x]] * 2, optimizer=False) for x in UNTIMED)
    got, want = as_counted(mine.get("in_the_untimed_lengths")), {what: {k: n + b[what][k] for k, n in of.items()} for what, of in a.items()}
    return [f"in the two untimed lengths {what} counted {got.get(what)}, not {n}" for what, n in want.items() if got.get(what) != n]


def faults(tag, r):
    """Why this draw is not what its name says, its clock aside; empty when it is."""
    out = kbl.faults(tag, r)
    if r.get("status") != "ok":
        return out
    name, mine, h = arm(tag), own(r), kml.record(r)
    out += wrong_start(name, r.get("start"))
    if mine.get("asked") != dict.fromkeys(VARIABLES):
        out.append(f"when the hook was loaded the variables were {mine.get('asked')}")
    if mine.get("optimizer") != "experts4bit_qlora.engines.adamw8bit.AdamW8bit":
        out.append(f"the optimizer is {mine.get('optimizer')}, not the package's")
    if not finite(mine.get("step_ms"), STEPS):
        out.append(f"not {STEPS} step times that are not rounded")
    elif len(r.get("step_ms") or []) == STEPS and max(abs(a - b) for a, b in zip(mine["step_ms"], r["step_ms"])) > SAME_CLOCK_MS:
        out.append("the hook's step times are not the arm's")
    counts, rows, sizes = mine.get("counts") or [], mine.get("rows") or [], [list(b.get("positions", ())) for b in h.get("micro_batches") or []]
    if len(counts) != STEPS or len(rows) != STEPS:
        out.append(f"counts of {len(counts)} steps and rows of {len(rows)}, not {STEPS}")
    elif [positions(s) for s in rows] != sizes:
        out.append("the lengths of the rows are not those of the micro-batches that ran")
    else:
        bad = [(i + 1, w) for i, (c, s) in enumerate(zip(counts, rows)) for w in [wrong_counts(name, s, c)] if w]
        if bad:
            out.append(f"{len(bad)} steps ran something else, the first is step {bad[0][0]}: {'; '.join(bad[0][1])}")
        loose = [i + 1 for i, c in enumerate(counts) if i >= 10 and unbound(c)]
        if loose:
            out.append(f"in steps {loose[:4]} {' and '.join(unbound(counts[loose[0] - 1]))} did not launch through its own binding")
    out += wrong_lengths(name, h, mine)
    window = r.get("profile_warm", STEPS - PROFILED), r.get("profile_steps", PROFILED)
    if window != (STEPS - PROFILED, PROFILED):
        out.append(f"{window[1]} steps profiled after {window[0]}, not {PROFILED} after {STEPS - PROFILED}")
    whole = (h.get("edges") or [{}])[-1].get("peak_allocated")
    if not isinstance(whole, int) or round(whole / 1e9, 3) != r.get("peak_vram_gb"):
        out.append(f"the peak of the steps is {whole} bytes, and the arm says {r.get('peak_vram_gb')} GB")
    return out


# -- the gradient checks -----------------------------------------------------------------------------------------------------------------------------
def wrong_check(name, doc, start):
    """What lane KBL's rules do not ask of a gradient check: that nothing was set, that the defaults took, in kept and in recomputed layers alike, and that every
    tensor to be made again was, at the place that names it."""
    out = wrong_start(name, start, check=True)
    if doc.get("asked") != dict.fromkeys(VARIABLES):
        out.append(f"when the hook was loaded the variables were {doc.get('asked')}")
    if doc.get("out_of_memory") or doc.get("refused"):
        return out
    sizes, rows = doc.get("positions") or [], doc.get("rows") or []
    if positions(rows) != sizes:
        return [*out, "the lengths of the rows are not those of the micro-batches that ran"]
    passes, form = sum(step_layers(name, sizes)), "on" if name == "F" else "off"
    out += wrong_counts(name, rows, doc.get("counts"), optimizer=False)
    want = {"kept": {form: passes} if passes else {}, "recomputed": {form: 2 * (LAYERS * len(sizes) - passes)}}
    if doc.get("compact_form") != want:
        out.append(f"the compact form by layer pass is {doc.get('compact_form')}, not {want}")
    want = of_the_places(name, rows)
    if doc.get("places") != want:
        out.append(f"the places of a kept layer are {doc.get('places')}, not {want}")
    again = sum(x["tensors"] for x in want.values())
    if type(doc.get("made_in_the_backward")) is not int or doc["made_in_the_backward"] < again or doc["made_in_the_backward"] and not again:
        out.append(f"{doc.get('made_in_the_backward')} tensors were made again in the backward, and the places name {again}")
    if doc.get("never_made_again") != 0:
        out.append(f"{doc.get('never_made_again')} of the tensors that the places gave up were never made again")
    return out


def of_the_places(name, rows):
    return {p: {"calls": PLACES[p][0] * n, "direct": PLACES[p][0] * n, "tensors": PLACES[p][1] * n} for p, n in places(name, rows).items()}


def gradients(folder):
    """Lane KBL's reading of the two files of each check, and this lane's of what ran in it."""
    out = kbl.gradients(folder)
    for name, x in out.items():
        if x["verdict"] == "NOT RUN":
            continue
        why, docs = [], [(g, kml._read(folder / f"{g}.json")) for g in GATES if arm_of(g) == name]
        for g, doc in docs:
            why += [f"{g}: {w}" for w in (wrong_check(name, doc, kml._read(folder / f"start-{g}.json")) if doc else ["no record"])]
        x["peak_allocated"] = [(doc or {}).get("peak_allocated") for _, doc in docs]
        digests = {g: (kml._read(folder / f"{g}.json") or {}).get("gradients_sha256") for g in dict.fromkeys(("gate-D", *(g for g, _ in docs)))}
        # the gate takes the two zeros for equal. The word for more than that needs both: no such tensor, and one digest over the bytes of all of them
        x.update(gradients_sha256=digests, byte_for_byte=x.get("zero_signs") == 0 and None not in digests.values() and len(set(digests.values())) == 1)
        # a function that reads a saved tensor twice makes it twice: that costs time and hides nothing, since each tensor is followed by itself as well
        x["made_in_the_backward"] = {g: {"tensors": doc.get("made_in_the_backward"), "named": sum(p["tensors"] for p in of_the_places(name, doc.get("rows") or []).values())} for g, doc in docs if doc}
        if why:
            x.update(verdict="VOID", why=[*why, *x["why"]])
    return out


# -- the next check or draw, and what a draw is worth ------------------------------------------------------------------------------------------------
def failed_clock(r):
    return (r.get("clock") or {}).get("verdict") in ("REFUSE", "UNREAD")


def unsound(tag, r, said):
    """Why a draw says nothing, its clock aside; empty when it is sound."""
    checked = said.get(arm(tag)) or {"verdict": "NOT RUN", "why": []}
    why = faults(tag, r)
    if checked["verdict"] != "PASS":
        why.append(f"gradients {checked['verdict']}: {'; '.join(checked['why'][:3])}")
    elif r.get("status") == "ok" and kml.another_step(kml.record(r), checked):
        why.append("its rows do not form the step whose gradients were checked")
    return why


#: the adapters as each draw made them, as it was given them, and as it started from them
STARTS = ("init_sha", "matched_init_sha", "start_sha_as_bf16")


def apart(draws):
    """What draws that are sound each by itself do not share, though they have to."""
    same = [*((key, lambda r, key=key: r.get(key)) for key in kml.SAME), ("checked step", lambda r: kml.record(r).get("first_step")), ("host", kml.host), ("card", lambda r: (r.get("env") or {}).get("gpu")),
            ("order of micro-batches", lambda r: [b["positions"] for b in kml.record(r)["micro_batches"]])]
    # four draws without a word on where they started agree with each other, and say nothing
    unsaid = [key for key in STARTS if any(not isinstance(r.get(key), str) or not r[key] for r in draws)]
    return [f"more than one {what}" for what, read in same if len({json.dumps(read(r), sort_keys=True) for r in draws}) > 1] + ([f"no {', '.join(unsaid)} in each draw"] if unsaid else [])


def ran_out(r):
    """The untimed lengths at which a draw that finished its steps ran out of memory."""
    return [x.replace("_", " ") for x in UNTIMED if (kml.record(r).get(x) or {}).get("out_of_memory")]


def without_room(found, said):
    """{tag: where it ran out of memory}, of the draws that show that their arm does not fit. Of the other claims nothing is read."""
    return {t: claim for t, (claim, lacks) in kml.no_room(found, said).items() if not lacks}


def unresolved(found, said):
    """{tag: why}, of the draws that ran out of memory at an untimed length without showing that their arm does not fit. Such a draw is no pass."""
    claims, small = kml.no_room(found, said), without_room(found, said)
    return {t: f"out of memory at {' and '.join(at)}, and it is not known why: {'; '.join(claims.get(t, ('', []))[1]) or 'no reading of it'}" for t, r in found.items()
            for at in [ran_out(r)] if at and t not in small}


def next_one(checked, draws, said, found):
    """The next gradient check or draw. No time is looked at here. D has to repeat itself, F to have D's gradients, and the first draw has to be sound. Only a
    failed clock earns a repeat: one in the whole run, at once, and only of a draw that was sound but for it and had room at every length. A box on which F ran out of memory is done."""
    if GATES[1] in checked and said["D"]["verdict"] != "PASS":
        return "STOP"
    gate = next((g for g in GATES if g not in checked), None)
    if gate:
        return gate
    if said["F"]["verdict"] != "PASS" or draws and (ORDER[0] not in found or unsound(ORDER[0], found[ORDER[0]], said)):
        return "STOP"
    if len(draws) == 2 and all((found.get(t, {}).get("clock") or {}).get("verdict") != "PASS" for t in draws):
        return "STOP"                                     # the card doesn't hold its clock
    if any(arm(t) == "F" for t in without_room(found, said)):
        return "DONE"
    last = draws[-1] if draws and len(set(draws)) == len(draws) else None
    if last in found and failed_clock(found[last]) and not ran_out(found[last]) and not unsound(last, found[last], said) and not apart([found[t] for t in draws if t in found]):
        return last
    return next((t for t in ORDER if t not in draws), "DONE")


def receipts(folder, end=""):
    """{tag: receipt, with what lies beside it}; ``end`` ".first" reads a try that was repeated."""
    return {t: {**r, "clock": kml._read(folder / f"clock-{t}{end}.json"), "start": kml._read(folder / f"start-{t}{end}.json"), "where": kml._read(folder / f"where-{t}{end}.json"),
                "host_load": kml._load(folder / f"gpuclk-{t}{end}.txt")} for t, r in ((t, kml._read(folder / f"{t}{end}.json")) for t in ORDER) if r}


def started(folder, name):
    f = folder / f"{name}-started.txt"
    return f.read_text(encoding="utf-8").split() if f.exists() else []


def hand_out(folder):
    """The box script's step: the next check or draw, written down before it starts. The first try of a draw that is repeated stays beside it."""
    checked, draws = started(folder, "gates"), started(folder, "draws")
    tag = next_one(checked, draws, gradients(folder), receipts(folder))
    if tag in draws:
        for old in (folder / f.format(tag) for f in (*kml.FILES, "start-{}.json", "{}.log")):
            if old.exists():
                old.rename(old.with_name(f"{old.stem}.first{old.suffix}"))
    if tag not in ("STOP", "DONE"):
        with open(folder / f"{'gates' if tag in GATES else 'draws'}-started.txt", "a", encoding="utf-8") as f:
            f.write(f"{tag}\n")
    return tag


# -- the verdict -------------------------------------------------------------------------------------------------------------------------------------
def wrong_box(box, plan):
    """The host, from the door's own record: the one reading of a core is used as it was written down."""
    box, out = box or {}, []
    mops, major = box.get("single_thread_mops"), str(box.get("driver")).split(".")[0]
    if not isinstance(mops, (int, float)) or not MOPS[0] <= mops <= MOPS[1]:
        out.append(f"one core reads {mops} Mops, outside {MOPS[0]:g} to {MOPS[1]:g}")
    if tuple(box.get("python") or ())[:2] != PYTHON:
        out.append(f"that was read under Python {box.get('python')}, not {PYTHON[0]}.{PYTHON[1]}")
    if CARD not in str(box.get("card")) or not major.isdigit() or not DRIVERS[0] <= int(major) < DRIVERS[1]:
        out.append(f"card {box.get('card')} with driver {box.get('driver')}")
    if box.get("plan_sha256") != plan:
        out.append(f"the box held the plan {str(box.get('plan_sha256'))[:16]}, not the registered {str(plan)[:16]}")
    return out


def wrong_order(draws, firsts, found):
    """The draws as they were started have to be the registered ones in their order, a repeat right behind its first try, and each receipt has to have its start.
    A run that ended early has a start for every receipt too."""
    out = [f"more than one draw was repeated: {', '.join(firsts)}"] if len(firsts) > 1 else []
    unknown = [t for t in ORDER if (t in found or t in firsts) and t not in draws]
    if unknown:
        out.append(f"receipts of {', '.join(unknown)}, whose start nobody wrote down")
    once = [t for i, t in enumerate(draws) if i == 0 or t != draws[i - 1]]
    if tuple(once) != ORDER[:len(once)] or {t for t in ORDER if draws.count(t) > 1} != set(firsts) or any(draws.count(t) > 2 for t in ORDER):
        out.append(f"the draws started as {' '.join(draws)}, with first tries kept of {', '.join(firsts) or 'none'}")
    return out


def void(found, said, box, plan, firsts, draws):
    """{tag: why it says nothing}, and "the box" when nothing can be read. A first try has to have been sound but for its clock, or its repeat is void."""
    out = {}
    for t in ORDER:
        r = found.get(t)
        why = ["not run, or it left no receipt"] if r is None else [*unsound(t, r, said), *(kml.clock_fault(r) if r.get("status") == "ok" else [])]
        twin = next((u for u in ORDER if u != t and r and r.get("step_ms") and (found.get(u) or {}).get("step_ms") == r["step_ms"]), None)
        if twin:
            why.append(f"its step times are those of {twin}, all of them")
        if t in firsts:
            why += [] if failed_clock(firsts[t]) else ["repeated, and its first try's clock had not failed"]
            why += [f"repeated, and more than its first try's clock had failed: {x}" for x in [*unsound(t, firsts[t], said), *(f"out of memory at {x}" for x in ran_out(firsts[t]))][:1]]
        if why:
            out[t] = why
    whole = [*wrong_box(box, plan), *wrong_order(draws, firsts, found), *apart([r for t, r in [*found.items(), *firsts.items()] if t not in out])]
    return {**out, "the box": whole} if whole else out


def told(r):
    """One draw as it is printed. The two numbers with a bar are whole."""
    t, h, p = own(r)["step_ms"], kml.record(r), peaks(r)
    mid, window = ms(r), t[10:]
    half = len(window) // 2
    late = {pkg: sum(c["bound"][pkg]["triton"] for c in own(r)["counts"][10:]) for pkg in ("experts4bit-qlora", "grouped-nf4-gemm")}
    up = [c["one upload"] for c in own(r)["counts"]]
    return {"ms_a_step": mid, "peaks_allocated_bytes": p, "peak_reserved_gb": round(h["peak_reserved"] / 1e9, 3), "whole_card_estimate_gb": round(h["peak_whole_card"] / 1e9, 3),
            "held_out": r["eval_loss_final"], "clock_mhz": r["clock"].get("sm_median"), "host_load_median": r.get("host_load"),
            "steps_over_1.1_medians": [[i + 11, round(x, 1)] for i, x in enumerate(window) if x > 1.1 * mid], "median_of_each_half_ms": [round(statistics.median(x), 2) for x in (window[:half], window[half:]) if x],
            "launches_left_to_triton_from_step_11": late, "uploads": {k: sum(u[k] for u in up) for k in ("built", "found", "backward")}}


def verdict(found, said, box=None, plan=None, firsts=None, draws=ORDER):
    """The evidence in the plan's order. What one valid draw of F has shown stays shown, whatever else is missing; the first line that holds is the verdict and
    the others are printed after it."""
    firsts = firsts or {}
    lost, small = void(found, said, box, plan, firsts, list(draws)), without_room(found, said)
    doc = {"rules": PLAN, "packages": {"experts4bit-qlora": E4B_SHA, "grouped-nf4-gemm": GNF4_SHA, "torch": TORCH, "triton": TRITON}, "gradients": said, "void": lost, "did_not_fit": small,
           "host": {k: (box or {}).get(k) for k in ("card", "driver", "cpu", "physical_cores", "memory_gib", "single_thread_mops", "python")},
           "repeated": {t: {"clock_mhz": (r.get("clock") or {}).get("sm_median"), "s_per_step": r.get("s_per_step_median_11plus")} for t, r in firsts.items()}, "not_said": NOT_SAID}
    if "the box" in lost:
        return {**doc, "verdict": "VOID: " + "; ".join(lost["the box"])}
    if (said.get("D") or {}).get("verdict") != "PASS":
        return {**doc, "verdict": "VOID: D DOES NOT REPEAT ITS OWN GRADIENTS, SO NOTHING CAN BE HELD AGAINST THEM"}
    if (said.get("F") or {}).get("verdict") in ("DIFFER", "DID NOT FIT"):
        return {**doc, "verdict": DIFFER if said["F"]["verdict"] == "DIFFER" else NO_ROOM}
    good = {t: found[t] for t in ORDER if t in found and t not in lost}
    doc["draws"] = {t: told(r) for t, r in good.items()}
    says, mine = [], [t for t in DRAWS["F"] if t in good]
    over = [f"{t} {what} {n:,} bytes" for t in mine for what, n in peaks(good[t]).items() if n is not None and n >= BAR_BYTES] + [f"{t} {small[t]}" for t in DRAWS["F"] if t in small]
    if over:
        says.append(f"{MEMORY}: {'; '.join(over)}")
    slow = [f"{t} {ms(good[t]):.4f} ms" for t in mine if ms(good[t]) >= BAR_MS]
    if slow:
        says.append(f"{SPEED}: {', '.join(slow)}, and the bar is under {BAR_MS:g}")
    if not mine and not over:
        return {**doc, "verdict": "VOID: F HAS NO VALID DRAW"}
    gaps = [f"{t}: {lost[t][0]}" for t in ORDER if t in lost and t not in small] + [f"{t}: {why}" for t, why in unresolved(good, said).items()] + [f"{t}: the peaks of the longest text were not read" for t in mine if t not in small and (len(peaks(good[t])) != 3 or None in peaks(good[t]).values())]
    held = None
    if len(good) == len(ORDER):
        mean = {a: sum(Decimal(str(good[t]["eval_loss_final"])) for t in DRAWS[a]) / len(DRAWS[a]) for a in ("D", "F")}      # exact, on the decimals that were written down
        held = mean["F"] - mean["D"]
        ratio = [ms(good[f]) / ms(good[d]) for f in DRAWS["F"] for d in DRAWS["D"]]
        doc["F_over_D"], doc["held_out_means"], doc["held_out_F_minus_D"] = ratio, {a: float(x) for a, x in mean.items()}, float(held)
        doc["spread_ms"] = {a: abs(ms(good[x]) - ms(good[y])) for a, (x, y) in DRAWS.items()}
        doc["by_length"] = kbl.by_length(good, "F")
        doc["beside_it"] = "NOT READ: THE HELD-OUT LOSS MOVED" if abs(held) > LOSS else "A GAIN OVER D" if max(ratio) < 1 else "NO GAIN OVER D"
    if gaps:
        says.append(f"{INCOMPLETE}: {'; '.join(gaps)}")
    if held is not None and abs(held) > LOSS:
        says.append(f"{QUALITY}: held-out loss {held:+.5f} against D, and {LOSS} is allowed")
    doc["established"] = says
    return {**doc, "verdict": ". ALSO ".join(says) if says else MET}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=("score", "next"))
    p.add_argument("folder", type=Path)
    p.add_argument("--plan", type=Path, default=HERE / PLAN, help="the registered plan; the box must have held the same bytes")
    a = p.parse_args()
    if a.what == "next":
        print(hand_out(a.folder))
        return
    doc = verdict(receipts(a.folder), gradients(a.folder), kml._read(a.folder / "box.json"), hashlib.sha256(a.plan.read_bytes()).hexdigest(), receipts(a.folder, ".first"), started(a.folder, "draws"))
    (a.folder / "kbr_verdict.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(doc, indent=1))
    print("VERDICT", doc["verdict"])


if __name__ == "__main__":
    main()
