#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBL: its pins, its arms and its bars in one table, the next gradient check or draw for the box script, and the scoring (KBL-PREREG.md).
Standard library only.

    kbl_reduce.py next FOLDER     the next check or draw, "DONE", or "STOP"
    kbl_reduce.py score FOLDER    kbl_verdict.json, and the verdict on the last line; --run kbl-5090-1 for the lane's first box

Built on lane KML's scorer, unchanged: its rules for a clock, a repeat, a draw without room, the pins and the host are used as they were registered.
Amendment 1 (KBL-PREREG-AMENDMENT-1.md) is in ``numbers`` and ``reading``, Amendment 2 in ``RUNS`` and ``gain_only``. What this lane does otherwise is written here and put into a copy of that module of its own (``own_copy``), so lane KML's stays as it is."""
import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def own_copy(name):
    """Lane KML's file ``name``.py as a module of this lane's own. On the box it lies beside this one, in the repository in bench/kml."""
    path = next(p for p in (HERE / f"{name}.py", HERE.parent / "kml" / f"{name}.py") if p.exists())
    spec = importlib.util.spec_from_file_location(f"kbl_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(path.parent))
    return mod


kml = own_copy("kml_reduce")

# -- the pins: lane KML's, but for the package ---------------------------------------------------------------------------------------------------
E4B_SHA = "3853852221d415bd6d110062f1872e07eedec969"
GNF4_SHA, TORCH, TRITON = kml.GNF4_SHA, kml.TORCH, kml.TRITON
ARM_FILE_SHA256, TEXT_SHA256, TOKENS_SHA256 = kml.ARM_FILE_SHA256, kml.TEXT_SHA256, kml.TOKENS_SHA256

# -- the arms ------------------------------------------------------------------------------------------------------------------------------------
LAYERS = 48
STEPS, ACCUM, PROFILED = 60, 4, 3                     # the last three steps are the profiled ones
LIMIT_GB = 24.0                                       # what the setting may reach, of memory allocated by PyTorch
LONGEST = 1510                                        # padded positions of the longest micro-batch that the training text can form
#: the lane's two boxes: the package's commit, the draws in their order, the plan that the box held, and the rules that score it. The first also ran arm K, which
#: pays for the gradients in every micro-batch, through a switch that the package no longer has. The second reads the code that ships (Amendment 2). Arm F
#: is the setting itself: the gradients are not priced in a step's first micro-batch, where they do not exist yet
RUNS = {"kbl-5090-1": ("3f66b7320528d456ce8a745ae4752a8ba0327d8f", "D-1 K-1 F-1 F-2 K-2 D-2", "KBL-PREREG.md", "KBL-PREREG.md with Amendment 1"),
        "kbl-5090-2": (E4B_SHA, "D-1 F-1 F-2 D-2", "KBL-PREREG-AMENDMENT-2.md", "KBL-PREREG.md with Amendments 1 and 2")}
LAST = "kbl-5090-2"
GOAL_RUN = "kbl-5090-1"                               # the one box that was asked for the goal. It missed it, and no later box can say otherwise
#: the optimizer step, counted from 1, whose micro-batches the gradient checks run. In the first step both arms keep the same layers
CHECKED_STEP = 43
#: {"up_to": positions, arm: {"first" | "later": [the longest micro-batch, in padded positions, that keeps at least 1, 2, ... layers]}},
#: computed on a CPU from the pinned package (kbl_layers.py). The box computes it again from what it installed
TABLE = json.loads((HERE / "kbl_layers.json").read_text(encoding="utf-8"))

# -- the bars ------------------------------------------------------------------------------------------------------------------------------------
GOAL_S, GOAL_GB = kml.GOAL_S, kml.GOAL_GB             # 1.975 s a step and under 24.0 GB allocated, in the same draw
SPREAD_S = 0.013                                      # two draws of one arm differed by this much in lane KML
LOSS = kml.LOSS                                       # held-out loss, mean of the two draws against D's
OVER_THE_LIMIT, NO_ROOM, STAYS = "ITS MEMORY IS NOT UNDER 24.0 GB", "IT DOES NOT FIT", ". THE GOAL STAYS NOT MET"
NAMED = "F"                                           # the arm that the goal is read on; K is printed beside it where it ran
CLOCK_MHZ = kml.CLOCK_MHZ
TOLERANCE = {}                                        # every gradient must be D's bytes
UNTIMED = kml.UNTIMED


def layers(arm, positions, first):
    """How many layers ``arm`` keeps in a micro-batch of ``positions``; ``first``: no adapter has a gradient yet."""
    if arm == "D":
        return 0
    if positions > TABLE["up_to"]:
        raise ValueError(f"{positions} positions: the table ends at {TABLE['up_to']}")
    return sum(positions <= p for p in TABLE[arm]["first" if first else "later"])


def step_layers(arm, positions):
    """The same for the micro-batches of one optimizer step, in order."""
    return [layers(arm, p, k == 0) for k, p in enumerate(positions)]


def attention(kept):
    """How often each decoder layer's attention runs over passes that keep ``kept`` layers each: once where the layer is kept, else twice."""
    return [sum(1 if i >= LAYERS - n else 2 for n in kept) for i in range(LAYERS)]


def another_arm(arm, h):
    """How a process, by its own record, is not this arm, whatever its micro-batches kept."""
    out = []
    if bool(h.get("compact_delta")) != (arm != "D"):
        out.append(f"compact form {h.get('compact_delta')}")
    want = {"limit_bytes": int(LIMIT_GB * 1e9), "layers": LAYERS, "arm": arm} if arm in KEEP else None
    if h.get("kept_layers") != want:
        out.append(f"the setting is {h.get('kept_layers')}, not {want}")
    if h.get("layers_kept") != {"layers": 0, "checkpointed_children": 0} or h.get("whole_layers") != 0 or h.get("kept_at") != {"MoE half": [], "whole": []}:
        out.append(f"layers are kept some other way: {h.get('layers_kept')}, {h.get('whole_layers')}, {h.get('kept_at')}")
    if (h.get("attention_fused") or {}).get("fused") != LAYERS:
        out.append(f"attention's fused products {h.get('attention_fused')}, not in all {LAYERS} layers")
    if h.get("checkpoints") != {"layer reentrant": LAYERS}:
        out.append(f"checkpoints between two forwards {h.get('checkpoints')}, not the reentrant one in {LAYERS} layers")
    return out


def wrong_layers(arm, steps, kept):
    """Why ``kept``, ``[[positions, layers], ...]`` of the training forwards as the package counted them, is not the table's; empty when it is."""
    want = [[p, n] for s in steps for p, n in zip(s, step_layers(arm, s))] if arm in KEEP else []
    if kept == want:
        return []
    at = next((i for i, (a, b) in enumerate(zip(kept or [], want)) if a != b), min(len(kept or []), len(want)))
    return [f"layers kept: {len(kept or [])} forwards of {len(want)}, and forward {at + 1} is {(kept or [])[at:at + 1]}, not the table's {want[at:at + 1]}"]


def numbers(tag, r):
    """Amendment 1: the numbers that a finished draw must have, and that they are this draw's; empty when all is well."""
    h, steps = kml.record(r), r.get("step_ms") or []
    long = h.get("longest_micro_batch") or {}
    need = {"step times": (steps, STEPS), "median step": ([r.get("s_per_step_median_11plus")], 1),
            "card's times of the micro-batches": ([x for b in h.get("micro_batches") or [] for x in b.get("card_ms") or []], STEPS * (ACCUM + 1)),
            "memory peaks": ([r.get("peak_vram_gb"), h.get("peak_reserved"), h.get("peak_whole_card")], 3),
            "training losses": (r.get("losses") or [], STEPS), "held-out losses": ([r.get("eval_loss_step0"), r.get("eval_loss_final")], 2)}
    if not long.get("out_of_memory"):
        need["peaks and losses in the longest text"] = ([x for p in long.get("passes") or [] for x in ((p.get("forward") or {}).get("peak"),
                                                                                                    (p.get("loss_backward") or {}).get("peak"), p.get("loss"))], 6)
    out = [f"{what}: not {n} finite number{'s' * (n > 1)}" for what, (xs, n) in need.items()
           if len(xs) != n or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in xs)]
    out += [f"{what}: not above zero" for what in ("memory peaks", "peaks and losses in the longest text") if what in need
            and not any(x.startswith(what) for x in out) and min(need[what][0]) <= 0]              # Amendment 2
    if r.get("tag") != tag:
        out.append(f"the receipt calls itself {r.get('tag')}")
    if long.get("slots") != LONGEST:
        out.append(f"the longest text it ran has {long.get('slots')} positions, not {LONGEST}")
    if not any(x.startswith(("step times", "median step")) for x in out):
        own = statistics.median(steps[10:] if len(steps) > 10 else steps) / 1e3
        if abs(own - r["s_per_step_median_11plus"]) > 1.001e-4:
            out.append(f"its median is {r['s_per_step_median_11plus']} s, and its own steps say {own:.4f}")
    return out


def faults(tag, r):
    """Why this draw is not what its name says, its clock aside; empty when it is."""
    arm = tag.rsplit("-", 1)[0]
    if r.get("status") != "ok":
        return [f"status {r.get('status')}"]
    out, h = [*kml.off_the_pins(r), *numbers(tag, r)], kml.record(r)
    loops = r.get("lora_path_loop_steps")                 # the kernel's slow way through the experts' adapters, one expert at a time
    if not r.get("lora_path_present") or loops is None or loops:
        out.append(f"the experts' adapters went one by one in steps {loops[:6]}" if loops else "no count of the way that the experts' adapters took")
    marks = h.get("micro_batches") or []
    sizes = [list(b.get("positions", ())) for b in marks]
    if [(len(s), len(b.get("card_ms", ()))) for s, b in zip(sizes, marks)] != [(ACCUM, ACCUM + 1)] * STEPS:
        return [*out, "not every micro-batch was timed"]
    want = [2 * sum(2 * LAYERS - n for n in step_layers(arm, s)) for s in sizes]
    calls = r.get("kernel_calls_per_step") or []
    if calls != want:                                     # two frozen products a layer pass; a kept layer's forward is not run a second time
        at = next((i for i, (a, b) in enumerate(zip(calls, want)) if a != b), min(len(calls), len(want)))
        out.append(f"frozen products: {len(calls)} steps, and step {at + 1} has {calls[at:at + 1]}, not {want[at:at + 1]}")
    if r.get("n_wrong_batches") != 0:
        out.append("a batch was not the registered one")
    out += [*another_arm(arm, h), *kml.another_triton(h), *wrong_layers(arm, sizes, h.get("kept_by_micro_batch"))]
    if not h.get("trainable"):
        out.append("no record of the trainable side")
    lost = h.get("no_gradient_in_the_first_step")
    if lost is None or lost:
        out.append(f"trainable tensors without a gradient in the first step: {lost and [len(lost), *lost[:2]]}")
    for which in UNTIMED:                                 # the same micro-batch twice, first without gradients and then beside them, as in a step
        at = h.get(which) or {}
        if at.get("out_of_memory"):
            continue
        kept = step_layers(arm, [at["slots"]] * 2) if at.get("slots") else None
        if kept is None or at.get("attention_ran") != attention(kept):
            out.append(f"{which}: attention's runs layer by layer are not those of {kept} kept layers")
        out += [f"{which}: {x}" for x in wrong_layers(arm, [[at.get("slots", 0)] * 2], at.get("kept"))] if arm in KEEP else []
        g = at.get("gradients") or {}
        gone = {k: v for k, v in g.items() if k != "tensors" and v}
        if not g.get("tensors") or gone:
            out.append(f"{which}: trainable tensors without a usable gradient: { {k: [len(v), *v[:2]] for k, v in gone.items()} or 'not read'}")
    return out


def gradients(folder):
    """{arm: {"verdict": "PASS" | "DIFFER" | "VOID" | "NOT RUN" | "DID NOT FIT", "why": [...], ...}} from the checks' two files each: the process's record
    of itself, gate-<arm>.json, and the shared gate's record against D, grad_gate-<arm>.json. D's own is a repeat: its second reading against its first."""
    out, pins = {}, {"experts4bit-qlora": E4B_SHA, "grouped-nf4-gemm": GNF4_SHA}
    for gate in GATES[1:]:
        arm, doc = kml.arm_of(gate), kml._read(folder / f"{gate}.json")
        made = kml._read(folder / f"grad_gate-{arm}.json")
        if doc is None:
            out[arm] = {"verdict": "NOT RUN", "why": ["its process left no record"]}
            continue
        why, full = [f"refused: {doc['refused']}"] if doc.get("refused") else [], doc.get("out_of_memory")
        for d in ([doc] if arm != "D" else [kml._read(folder / "gate-D.json") or {}, doc]):       # D's first reading is the reference of both arms
            why += another_arm(arm, d)
            if d.get("commits") != pins:
                why.append(f"the installed packages are {d.get('commits')}, not the pinned ones")
            if not d.get("out_of_memory"):
                sizes = d.get("positions") or []
                why += wrong_layers(arm, [sizes], d.get("kept_by_micro_batch"))
                if len(set(sizes)) != ACCUM or d.get("attention_ran") != attention(step_layers(arm, sizes)):
                    why.append(f"attention's runs layer by layer are not those of this arm over micro-batches of {sizes} positions")
            ad = d.get("adapters") or {}
            if not ad.get("trained") or ad.get("in_one_only") or ad.get("installed") != ad["trained"]:
                why.append(f"the adapters that train are not the ones that are installed: {ad}")
            if d.get("for_inference") != 0:
                why.append(f"{d.get('for_inference')} modules were not in training mode")
            if made and {k: made.get(k) for k in ("base", "batch_sha256", "objective")} != d.get("first_step"):
                why.append("the record is of another step than the one that ran")
            if made and made.get("expected") != ad.get("installed"):
                why.append(f"{made.get('expected')} gradients were compared, {ad.get('installed')} adapters are installed")
        if full:
            if doc.get("outside_the_allocator") is None:
                why.append("out of memory, and nobody read what else was on the card")
            at = f"in micro-batch {len(doc['positions'])}, of {doc['positions'][-1]} positions" if doc.get("positions") else "before its first micro-batch"
            out[arm] = {"verdict": "VOID" if why else "DID NOT FIT", "why": why or [f"out of memory {at}"], "first_step": doc.get("first_step")}
            continue
        if made and made.get("tolerance") is not None:
            why.append(f"tolerance {made.get('tolerance')}, and the plan has none")
        if made and (made.get("reference"), made.get("arm"), made.get("kind")) != ("D", arm, "repeat" if arm == "D" else "arms"):
            why.append(f"a record of {made.get('arm')} against {made.get('reference')}, kind {made.get('kind')}")
        if made and arm != "D" and (made.get("control") or {}).get("verdict") != "PASS":
            why.append("compared without the reference's second reading")
        if made and made.get("commits") != {"reference": pins, "arm": pins}:
            why.append(f"the packages of the record are {made.get('commits')}, not the pinned ones")
        says, reasons = kml.grad_gate.verdict(made)       # read again from the record's counts
        out[arm] = {"verdict": "VOID" if why else says, "why": [*why, *reasons], "first_step": doc.get("first_step"),
                    **{k: (made or {}).get(k) for k in ("expected", "same_bytes", "zero_signs", "worst", "slices")}}
    return out


def next_gate(started, said):
    """The next gradient check, "STOP", or None when they are done. If D does not repeat itself, nothing can be held against it. The arms fail alone."""
    if GATES[1] in started and said["D"]["verdict"] != "PASS":
        return "STOP"
    return next((g for g in GATES if g not in started), None)


def use(run):
    """Set this module, and its copy of lane KML's, to one of the lane's boxes."""
    global E4B_SHA, PLAN, RULES, ORDER, ARMS, KEEP, SWITCHES, DRAWS, GATES, ASKS_GOAL
    ASKS_GOAL = run == GOAL_RUN
    E4B_SHA, order, PLAN, RULES = RUNS[run]
    ORDER = tuple(order.split())
    ARMS = tuple(dict.fromkeys(t.rsplit("-", 1)[0] for t in ORDER))
    KEEP = ARMS[1:]                                       # the arms with the setting on
    SWITCHES = {"D": {}, **{a: {"NF4_QLORA_COMPACT_DELTA": "1", "KBL_KEEP": a} for a in KEEP}}
    DRAWS = {arm: (f"{arm}-1", f"{arm}-2") for arm in ARMS}
    GATES = ("gate-D", "gate-D-again", *(f"gate-{a}" for a in KEEP))        # the reference, the reference again, then the arms
    for name in ("E4B_SHA", "LAYERS", "STEPS", "ACCUM", "PROFILED", "DRAWS", "ORDER", "GATES", "TOLERANCE", "TORCH", "TEXT_SHA256", "TOKENS_SHA256",
                 "another_arm", "faults", "gradients", "next_gate"):
        setattr(kml, name, globals()[name])


use(LAST)
arm_of = kml.arm_of


# -- the verdict ---------------------------------------------------------------------------------------------------------------------------------
def void_draws(receipts, said, firsts, box, plan):
    """``(void, did not fit)``, as in lane KML: {tag: why}, and "the box" when the draws cannot be compared at all."""
    full, void, small = kml.no_room(receipts, said), {}, {}
    for tag in ORDER:
        r = receipts.get(tag)
        claim, lacks = full.get(tag, (None, []))
        if claim and not lacks:
            small[tag] = claim
        why = ["no receipt"] if r is None else [*faults(tag, r), *(kml.clock_fault(r) if r.get("status") == "ok" else [])]
        if lacks:
            why.append(f"{claim}, and that is no reading of its arm: {'; '.join(lacks)}")
        checked = said.get(tag.rsplit("-", 1)[0]) or {"verdict": "NOT RUN", "why": []}
        if checked["verdict"] != "PASS":
            why.append(f"gradients {checked['verdict']}: {'; '.join(checked['why'][:3])}")
        elif r is not None and r.get("status") == "ok" and kml.another_step(kml.record(r), checked):
            why.append("its rows do not form the step whose gradients were checked")
        twin = next((t for t in ORDER if t != tag and r and r.get("step_ms") and (receipts.get(t) or {}).get("step_ms") == r["step_ms"]), None)
        if twin:                                          # Amendment 2: two processes do not take the same 60 times
            why.append(f"its step times are those of {twin}, all of them")
        if tag in firsts and (firsts[tag].get("clock") or {}).get("verdict") not in ("REFUSE", "UNREAD"):
            why.append("repeated, and its first try's clock had not failed")
        if why:
            void[tag] = why
    good, whole = {t: receipts[t] for t in ORDER if t not in void}, []
    for key in kml.SAME:                                  # one start for every arm: they may differ in nothing but their switches
        seen = {json.dumps(r.get(key)) for r in good.values()}
        if len(seen) > 1 or seen == {"null"}:
            whole.append(f"{key} is not one value: {sorted(seen)}")
    for what, read in (("host", kml.host), ("card", lambda r: (r.get("env") or {}).get("gpu")),
                       ("order of micro-batches", lambda r: [b["positions"] for b in kml.record(r)["micro_batches"]])):
        if len({json.dumps(read(r), sort_keys=True) for r in good.values()}) > 1:
            whole.append(f"more than one {what}")
    if plan and (box or {}).get("plan_sha256") != plan:
        whole.append(f"the box held the plan {str((box or {}).get('plan_sha256'))[:16]}, not the registered {plan[:16]}")
    return ({**void, "the box": whole} if whole else void), small


def longest_peaks(r):
    """GB allocated at the peak of the longest micro-batch that the text can form: as the first of a step, and as a later one."""
    return [round(max(p["forward"]["peak"], p["loss_backward"]["peak"]) / 1e9, 3) for p in (kml.record(r).get("longest_micro_batch") or {}).get("passes") or []]


def under_the_limit(r):
    """Every allocated peak of a draw under 24.0 GB: that of its run and both of the longest micro-batch."""
    longest = longest_peaks(r)
    return len(longest) == 2 and not any(x >= GOAL_GB for x in (r["peak_vram_gb"], *longest))


def gain_only(times, over, held, fits):
    """Amendment 2: what a box says that is not asked for the goal. None of these words can be read as the goal being met."""
    if not fits:
        return OVER_THE_LIMIT
    if over is None or held is None:
        return "NOT READ: a draw of D is missing or void"
    if abs(held) > LOSS:
        return "NOT READ: THE HELD-OUT LOSS MOVED"
    return "A GAIN OVER D" if max(over) < 1 else "NO GAIN OVER D"


def reading(arm, good, small, said, held):
    """The goal on one arm: its words, and the numbers behind them. ``held``: its held-out loss less D's, None when that is not read."""
    draws, checked = DRAWS[arm], (said.get(arm) or {}).get("verdict")
    if checked == "DIFFER":
        return {"says": "NOT READ: ITS GRADIENTS ARE NOT D'S"}
    if any(t in small for t in draws):
        return {"says": f"NOT MET: {NO_ROOM}" if ASKS_GOAL else NO_ROOM, "why": [small[t] for t in draws if t in small]}
    if any(t not in good for t in draws):
        sound = [t for t in draws if t in good]
        if not ASKS_GOAL and not all(under_the_limit(good[t]) for t in sound):          # one draw is enough to show it; the lost one can't take it back
            return {"says": OVER_THE_LIMIT, "read_from": sound, "peak_allocated_gb": [good[t]["peak_vram_gb"] for t in sound],
                    "longest_micro_batch_peaks_gb": [longest_peaks(good[t]) for t in sound]}
        return {"says": "NOT READ: a draw or its gradient check is missing or void"}
    times, peaks, longest = [good[t]["s_per_step_median_11plus"] for t in draws], [good[t]["peak_vram_gb"] for t in draws], [longest_peaks(good[t]) for t in draws]
    d = [good[t]["s_per_step_median_11plus"] for t in DRAWS["D"] if t in good]
    over, mean = [x / y for x in times for y in d] if len(d) == 2 else None, statistics.mean(times)
    gain = over and max(over) < 1
    out = {"a_gain_over_D": gain, "s_per_step": times, "peak_allocated_gb": peaks, "longest_micro_batch_peaks_gb": longest, "over_D": over and [round(x, 4) for x in over],
           "to_the_goal": {"ms_a_step": [round((x - GOAL_S) * 1e3, 1) for x in times], "gb": [round(x - GOAL_GB, 3) for x in peaks]}}
    fits = all(under_the_limit(good[t]) for t in draws)
    if not ASKS_GOAL:
        del out["to_the_goal"]
        return {"says": gain_only(times, over, held, fits), **out, **({} if over is None else {"both_medians_at_or_below_1.975_s": max(times) <= GOAL_S})}
    if not fits:
        says = f"NOT MET: {OVER_THE_LIMIT}"
    elif max(times) <= GOAL_S:
        says = "MET" if held is not None else "NOT READ: THE HELD-OUT LOSS IS NOT COMPARED WITH D'S"
    elif abs(mean - GOAL_S) <= SPREAD_S:
        says = "AT THE GOAL WITHIN THE SPREAD, NOT MET"
    elif min(times) <= GOAL_S:
        says = "NOT MET: ONE DRAW ON EACH SIDE OF 1.975 S"
    elif over is None:
        says = "NOT MET; a gain over D is not read"
    else:
        says = "A GAIN AND NOT THE GOAL" if gain else "NOT MET, AND NO GAIN OVER D"
    return {"says": says, **out}


def by_length(good, arm):
    """Steps 11 to 57, split at the median length: the layers kept, and what a kept layer pass saves over D, the same micro-batch in both arms on the
    card's clock. Four readings each, from two draws of either."""
    if any(t not in good for a in ("D", arm) for t in DRAWS[a]):
        return None

    def marks(t):
        return [(n, ms, k) for step in kml.record(good[t])["micro_batches"][min(10, STEPS // 2):STEPS - PROFILED]
                for n, ms, k in zip(step["positions"], step["card_ms"], step_layers(arm, step["positions"]))]
    d, k = ([marks(t) for t in DRAWS[a]] for a in ("D", arm))
    cut, out = statistics.median(n for n, _, _ in d[0]), {}
    for name, ix in (("short", [i for i, x in enumerate(d[0]) if x[0] <= cut]), ("long", [i for i, x in enumerate(d[0]) if x[0] > cut])):
        kept = [k[0][i][2] for i in ix]
        out[name] = {"positions": statistics.median(d[0][i][0] for i in ix), "micro_batches": len(ix), "layers_kept": round(statistics.mean(kept), 1),
                     "ms_saved_a_micro_batch": [round(statistics.mean(a[i][1] - b[i][1] for i in ix), 2) for a in d for b in k],
                     "ms_saved_a_kept_pass": [round(sum(a[i][1] - b[i][1] for i in ix) / sum(kept), 3) for a in d for b in k] if sum(kept) else None}
    out["share_of_passes_kept"] = round(statistics.mean(x[2] for x in k[0]) / LAYERS, 4)
    return out


def rebuilds(good, arm="K"):
    """What making tensors again costs a kept pass: the same micro-batch, the same layers, with and without it. For each draw, ms a pass."""
    out = []
    for t in DRAWS[arm]:
        rows = (kml.record(good[t]).get("rebuild_cost") or {}).get("micro_batches") if t in good else None
        each = [(statistics.mean(x["with"]) - statistics.mean(x["without"])) / x["layers"] for x in rows or [] if x["layers"]]
        out.append(round(statistics.median(each), 3) if each else None)
    return out


def verdict(receipts, said, firsts=None, box=None, plan=None):
    """``receipts``: {tag: receipt or None}; ``said``: ``gradients()``; ``firsts``: {tag: the first try's receipt} of the draws that were repeated;
    ``box``: the door's record; ``plan``: the digest of the registered plan."""
    firsts = firsts or {}
    void, small = void_draws(receipts, said, firsts, box, plan)
    doc = {"rules": RULES, "host": {k: (box or {}).get(k) for k in ("card", "driver", "cpu", "physical_cores", "memory_gib", "single_thread_mops")}, "gradients": said, "void": void,
           "did_not_fit": small, "repeated": {t: {"first_clock_mhz": (r.get("clock") or {}).get("sm_median"), "first_s_per_step": r.get("s_per_step_median_11plus")}
                                              for t, r in firsts.items()}}
    if not ASKS_GOAL:
        doc["goal"] = f"NOT MET on {GOAL_RUN}; this box does not ask again"
    if "the box" in void:
        return {**doc, "verdict": "VOID" if ASKS_GOAL else f"VOID{STAYS}"}
    good = {t: receipts[t] for t in ORDER if t not in void}
    doc["draws"] = {t: {"s_per_step": r["s_per_step_median_11plus"], "peak_allocated_gb": r["peak_vram_gb"], "peak_reserved_gb": round(kml.record(r)["peak_reserved"] / 1e9, 3),
                        "whole_card_estimate_gb": round(kml.record(r)["peak_whole_card"] / 1e9, 3), "longest_micro_batch_peaks_gb": longest_peaks(r),
                        "held_out": r["eval_loss_final"], "clock_mhz": r["clock"].get("sm_median"), "host_load_median": r.get("host_load")} for t, r in good.items()}
    held = {a: statistics.mean(good[t]["eval_loss_final"] for t in d) if all(t in good for t in d) else None for a, d in DRAWS.items()}
    doc["held_out_minus_D"] = {a: None if None in (held[a], held["D"]) else round(held[a] - held["D"], 5) for a in KEEP}
    arms = {arm: reading(arm, good, small, said, doc["held_out_minus_D"][arm]) for arm in KEEP}
    if ASKS_GOAL:
        doc["goal"] = arms
    else:
        doc["reading"] = arms
    doc["by_length"] = {arm: by_length(good, arm) for arm in KEEP}
    moved = [a for a, x in doc["held_out_minus_D"].items() if x is not None and abs(x) > LOSS]
    beside = ""
    if "K" in KEEP:                                       # what only the first box asked: the price of the rebuilt tensors, and K or F
        doc["rebuild_ms_a_kept_pass"] = rebuilds(good)
        form = doc["the_setting_works_as"] = next((a for a in ("F", "K") if (said.get(a) or {}).get("verdict") == "PASS"), None)
        beside = f". BESIDE IT, K: {doc['goal']['K']['says']}. THE SETTING WORKS AS {form or 'NEITHER: no arm passed its gradient check'}"
    if moved:
        doc["verdict"] = f"STOP: the held-out loss moved in {', '.join(moved)}; nothing is recommended until that is explained"
        if not ASKS_GOAL:                                 # a moved loss hides neither memory over the limit nor a text that did not fit
            says = arms[NAMED]["says"]
            doc["verdict"] += (f". {says}" if says in (OVER_THE_LIMIT, NO_ROOM) else "") + STAYS
    elif ASKS_GOAL:
        doc["verdict"] = f"GOAL, READ ON {NAMED}: {doc['goal'][NAMED]['says']}{beside}"
    else:
        below = arms[NAMED].get("both_medians_at_or_below_1.975_s")
        described = "" if below is None else f". BOTH MEDIANS AT OR BELOW 1.975 S, AS A DESCRIPTION ONLY: {'YES' if below else 'NO'}"
        doc["verdict"] = f"READ ON {NAMED}: {arms[NAMED]['says']}{described}{STAYS}"
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=("score", "next"))
    p.add_argument("folder", type=Path)
    p.add_argument("--run", choices=tuple(RUNS), default=LAST, help="which of the lane's boxes")
    p.add_argument("--plan", type=Path, help="that box's plan, if it does not lie beside this file; the box must have held the same bytes")
    a = p.parse_args()
    use(a.run)
    if a.what == "next":
        print(kml.hand_out(a.folder))
        return
    doc = verdict(kml._receipts(a.folder), gradients(a.folder), kml._receipts(a.folder, ".first"), kml._read(a.folder / "box.json"),
                  hashlib.sha256((a.plan or HERE / PLAN).read_bytes()).hexdigest())
    (a.folder / "kbl_verdict.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(doc, indent=1))
    print("VERDICT", doc["verdict"])


if __name__ == "__main__":
    main()
