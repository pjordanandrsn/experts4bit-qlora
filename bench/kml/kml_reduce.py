# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KML's scoring: twelve receipts of one box in, one verdict and the price of a kept layer pass out. Every bar is written here and in
KML-PREREG.md, before the run.

    python bench/kml/kml_reduce.py score <receipt folder>      writes kml_verdict.json there; at home, from the registered commit's checkout
    python bench/kml/kml_reduce.py next <receipt folder>       the box script's loop: the next gradient check or draw to run, or DONE, or STOP

Arms: D (today's defaults); C, the same with the compact form, which every keeping arm needs; M24 and M48, the MoE half of the last 24 or of all
48 layers kept by the package's setting; W16 and W32, the last 16 or 32 layers kept whole. Two draws each. M24 and W16 hold about the same
bytes, and so do M48 and W32. An arm over D is what a user gets; C less an arm is the price of keeping alone.
Before any draw each arm runs one step untimed, and its gradients are held against C's (kml_grad_gate.py). An arm without a passed record
is neither timed nor read for speed.
Beside each receipt <tag>.json lies clock-<tag>.json, ``card_clock_timed.py check-draw``'s verdict on the card's clock during the timed steps. A
draw that did not run what its name says, or whose clock was not read or failed, is VOID and so is every number that needs it: nothing is filled
in from another run. A draw that ran out of memory has to show the same things before it is a word about its arm. Only a failed clock earns a draw one repeat, at the end; its first try stays beside it with ``.first`` in its name."""
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kml_grad_gate as grad_gate  # noqa: E402  the shared gradient gate at the bytes that were reviewed for this lane; bench/common's may move on

# -- the pins ------------------------------------------------------------------------------------------------------------------------------------
E4B_SHA = "270dde4be107f2cf2b52395e3b69a120eab7aaf5"
GNF4_SHA = "8867ec56081cb75c317d383a7620bc63827c1a2f"
TORCH, TRITON = "2.14.1+cu130", "3.7.1"                # both packages bind their own launches under 3.7, and not yet under the 3.8 this torch asks for
ARM_FILE_SHA256 = "cdaf26d92c2d46579a15bc7f27aa85ae4a09e300b1794819cbf4a74bfd191889"      # bench/tc1/tc1_trainer_arm.py, by its bytes
TEXT_SHA256 = "5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb"          # TC1's pinned text, and its rows as the arms read them
TOKENS_SHA256 = "bfc742f67e376ecfee191e2c6fd34170ab2ed310260a8c89bc79c46e3e7521ac"

# -- the arms ------------------------------------------------------------------------------------------------------------------------------------
LAYERS = 48
STEPS, ACCUM, PROFILED = 60, 4, 3                     # the last three steps are the profiled ones
KEPT = {"D": 0, "C": 0, "M24": LAYERS // 2, "M48": LAYERS, "W16": LAYERS // 3, "W32": 2 * LAYERS // 3}
BUDGETS = {"smaller": ("M24", "W16"), "larger": ("M48", "W32")}                         # the pairs that hold about the same bytes
NAMES = {"M": "MoE halves", "W": "whole layers"}
KEEPING = ("M24", "M48", "W16", "W32")
ASKS = {"M": "E4B_MOE_KEEP_LAYERS", "W": "KML_WHOLE_LAYERS"}                            # the package's setting; this lane's observer
SWITCHES = {"D": {}, "C": {"NF4_QLORA_COMPACT_DELTA": "1"}, **{k: {"NF4_QLORA_COMPACT_DELTA": "1", ASKS[k[0]]: str(KEPT[k])} for k in KEEPING}}
DRAWS = {arm: (f"{arm}-1", f"{arm}-2") for arm in KEPT}
ORDER = ("D-1", "C-1", "M24-1", "W16-1", "M48-1", "W32-1", "W32-2", "M48-2", "W16-2", "M24-2", "C-2", "D-2")
# the gradient checks, before any draw: the reference, the reference again, then the arms from the most kept down
GATES = ("gate-C", "gate-C-again", "gate-D", "gate-M48", "gate-W32", "gate-M24", "gate-W16")
# what the backward runs again, and through which checkpoint; and how many layers' attention runs how often in a micro-batch
FORMS = {arm: {x: n for x, n in (("layer reentrant", LAYERS - KEPT[arm]), ({"M": "attention non-reentrant", "W": "nothing"}.get(arm[0]), KEPT[arm])) if n} for arm in KEPT}
# which layers they are, counted from 0: always the last ones
KEPT_AT = {arm: {kind: list(range(LAYERS - KEPT[arm], LAYERS)) if arm[0] == k else [] for k, kind in (("M", "MoE half"), ("W", "whole"))} for arm in KEPT}
ATTENTION = {arm: {x: n for x, n in (("1", KEPT[arm] if arm[0] == "W" else 0), ("2", LAYERS - (KEPT[arm] if arm[0] == "W" else 0))) if n} for arm in KEPT}

# -- the bars ------------------------------------------------------------------------------------------------------------------------------------
PASS, FAIL = 0.90, 0.95                               # PASS: the worst of the four ratios is at most PASS. FAIL: the best is above FAIL
LOSS = 0.005                                          # held-out loss, mean of the two draws against D's
#: grad_gate's tolerance: every keeping arm, and C read again, must give C's bytes; D runs the same arithmetic in another autograd graph
TOLERANCE = {"D": {"relative": 0.01, "reason": "the same products in another autograd graph, whose sums may be added in another order; no claim rests on D's bytes",
                   "registered": "bench/kml/KML-PREREG.md#gradients"}}
KB = {"M": (104.0, 156.0), "W": (157.0, 235.0)}       # kB that a kept layer holds for a padded position: the counted 130 and 196, and 20 %
OUTSIDE_GB = 1.0                                      # a draw that ran out of memory had at most this much more outside the allocator than any that finished
GOAL_S, GOAL_GB = 1.975, 24.0                         # the goal for this card, both in one run; each arm's distance is information, not a bar
CLOCK_MHZ = 2700
SAME = ("init_sha", "matched_init_sha", "start_sha_as_bf16", "eval_loss_step0", "trainable_params")

REPEATS = 4                                           # on the whole box, one a draw
HOST = ("uuid", "container_host", "driver_version", "cpu")


def calls_per_step(arm):
    """Frozen products a step: two per layer pass; a kept layer's forward is not run a second time."""
    return 2 * ACCUM * (2 * LAYERS - KEPT[arm])


def host(r):
    """What names the machine. The link's current speed and the like are left out: they move while a card idles."""
    h = (r.get("env") or {}).get("host") or {}
    return [h.get(k) for k in HOST]


def record(r):
    return (r.get("arm_hook") or {}).get("record") or {}


def does_not_fit(r):
    """Out of memory, in the timed steps or afterwards in the longest micro-batch that the text can form; None for a draw that fits both."""
    if r.get("status") == "oom":
        w = r.get("where") or {}
        at = f", in step {w['step']}, micro-batch {w['micro_batch']} of {w['positions']} positions{' or after it' * bool(w['after_the_last_backward'])}" if w else ""
        return f"out of memory in the {STEPS} steps{at}" if r.get("phase") != "load" else "out of memory while loading"
    if (record(r).get("longest_micro_batch") or {}).get("out_of_memory"):
        return "ran the timed steps, but not the longest micro-batch that the text can form"
    return None


def no_room(receipts, said):
    """{tag: (where it ran out of memory, why that is no reading of its arm)}; the second is empty when the draw shows what it was."""
    finished, out = {t: r for t, r in receipts.items() if r and not faults(t, r)}, {}
    for t, r in receipts.items():
        claim = does_not_fit(r) if r else None
        if claim:
            out[t] = claim, unproven(t, r, said.get(t.rsplit("-", 1)[0]) or {}, [o for x, o in finished.items() if x != t])
    return out


def unproven(tag, r, checked, finished):
    """An arm lacks room only if the draw was that arm, on the pins and the host of the draws that finished, and nothing else held the card: the
    training arm writes no record for a draw that ends inside its steps, so the observer leaves its own (``where``)."""
    if r["status"] == "oom":
        if r.get("phase") != "train":
            return ["it was still loading, which is the same in every arm"]
        at = r.get("where") or {}
        h, why = at.get("record") or {}, off_the_pins(r, rows=False)       # the rows are held by the first step's digest, below
        why += [*another_arm(tag.rsplit("-", 1)[0], h), *another_triton(h)]
    else:
        at, h, why = record(r)["longest_micro_batch"], record(r), faults(tag, r)
    if another_step(h, checked):
        why.append("its first step is not the one whose gradients were checked")
    if not finished or any((host(r), (r.get("env") or {}).get("gpu")) != (host(o), (o.get("env") or {}).get("gpu")) for o in finished):
        why.append("it did not run on the host and the card of the draws that finished" if finished else "no other draw finished, so nothing says what this card holds")
    usual, mine = max((e["outside_the_allocator"] for o in finished for e in record(o).get("edges") or []), default=None), at.get("outside_the_allocator")
    if None in (usual, mine) or mine > usual + OUTSIDE_GB * 1e9:
        why.append(f"bytes outside the allocator: {mine}, and at most {usual} in the draws that finished")
    return why


def another_step(h, checked):
    return not h.get("first_step") or h["first_step"] != checked.get("first_step")


def clock_fault(r):
    clock = r.get("clock") or {}
    return [] if clock.get("verdict") == "PASS" else [f"card clock {clock.get('verdict', 'not checked')}: {clock.get('why', '')}"]


def another_arm(arm, h):
    """How a process, by its own record, is not this arm: the form of its adapters, what it keeps, its fused products, its checkpoints."""
    out = []
    if bool(h.get("compact_delta")) != (arm != "D"):
        out.append(f"compact form {h.get('compact_delta')}")
    n = KEPT[arm] if arm[0] == "M" else 0
    if h.get("layers_kept") != {"layers": n, "checkpointed_children": n}:
        out.append(f"layers with their MoE half kept, and their attention checkpointed: {h.get('layers_kept')}")
    if h.get("whole_layers") != (KEPT[arm] if arm[0] == "W" else 0):
        out.append(f"layers kept whole: {h.get('whole_layers')}")
    if (h.get("attention_fused") or {}).get("fused") != LAYERS:
        out.append(f"attention's fused products {h.get('attention_fused')}, not in all {LAYERS} layers")
    if h.get("checkpoints") != FORMS[arm]:
        out.append(f"checkpoints {h.get('checkpoints')}, not {FORMS[arm]}")
    if h.get("kept_at") != KEPT_AT[arm]:
        out.append(f"the kept layers are {h.get('kept_at')}, not the last {KEPT[arm]}")
    return out


def another_triton(h):
    got = (h.get("launches") or {}).get("triton")
    return [] if got == TRITON else [f"Triton {got}, not the pinned {TRITON}"]


def off_the_pins(r, rows=True):
    env, out = r.get("env") or {}, []
    for what, got, want in (("experts4bit-qlora", (env.get("commits") or {}).get("experts4bit-qlora"), E4B_SHA), ("torch", env.get("torch"), TORCH),
                            ("grouped-nf4-gemm", (env.get("commits") or {}).get("grouped-nf4-gemm"), GNF4_SHA),
                            ("the arm file", (r.get("arm_file") or {}).get("sha256"), ARM_FILE_SHA256),
                            *([("the rows", (r.get("tokens") or {}).get("sha256"), TOKENS_SHA256)] if rows else [])):
        if got != want:
            out.append(f"{what} {str(got)[:16]}, not the pinned {want[:16]}")
    return out


UNTIMED = ("third_micro_batch", "longest_micro_batch")


def faults(tag, r):
    """Why this draw is not what its name says, its clock aside; empty when it is."""
    arm = tag.rsplit("-", 1)[0]
    if r.get("status") != "ok":
        return [f"status {r.get('status')}"]
    out = off_the_pins(r)
    loops = r.get("lora_path_loop_steps")                 # the kernel's slow way through the experts' adapters, one expert at a time (as tc1_reduce.py)
    if not r.get("lora_path_present") or loops is None or loops:
        out.append(f"the experts' adapters went one by one in steps {loops[:6]}" if loops else "no count of the way that the experts' adapters took")
    calls = r.get("kernel_calls_per_step") or []
    if len(calls) != STEPS or set(calls) != {calls_per_step(arm)}:
        out.append(f"frozen products a step {sorted(set(calls))}, not {calls_per_step(arm)} in each of {STEPS}")
    if r.get("n_wrong_batches") != 0:
        out.append("a batch was not the registered one")
    h = record(r)
    out += [*another_arm(arm, h), *another_triton(h)]
    if not h.get("trainable"):
        out.append("no record of the trainable side")
    first = h.get("no_gradient_in_the_first_step")
    if first is None or first:
        out.append(f"trainable tensors without a gradient in the first step: {first and [len(first), *first[:2]]}")
    if [(len(b.get("positions", ())), len(b.get("card_ms", ()))) for b in h.get("micro_batches") or []] != [(ACCUM, ACCUM + 1)] * STEPS:
        out.append("not every micro-batch was timed")
    for which in UNTIMED:                                 # read after the timed steps, at both lengths: what ran again, and who got a gradient
        at = h.get(which) or {}
        if at.get("out_of_memory"):
            continue
        if at.get("attention_ran") != ATTENTION[arm]:
            out.append(f"{which}: attention ran {at.get('attention_ran')}, not {ATTENTION[arm]} (times: layers)")
        g = at.get("gradients") or {}
        lost = {k: v for k, v in g.items() if k != "tensors" and v}
        if not g.get("tensors") or lost:
            out.append(f"{which}: trainable tensors without a usable gradient: { {k: [len(v), *v[:2]] for k, v in lost.items()} or 'not read'}")
    return out


def ratios(times, top, base):
    a, b = (times.get(t) for t in DRAWS[top]), [times.get(t) for t in DRAWS[base]]
    a = list(a)
    return None if None in a or None in b else [x / y for x in a for y in b]


def judge(four):
    if four is None:
        return "NOT READ"
    return "PASS" if max(four) <= PASS else "FAIL" if min(four) > FAIL else "INCONCLUSIVE"


def live_after_forward(r, which):
    """What is held between a micro-batch's forward and its backward, on the pass that also holds gradients."""
    passes = (record(r).get(which) or {}).get("passes") or []
    return passes[1]["forward"]["after"] - passes[1]["before"] if len(passes) == 2 else None


def held_bytes(good, arm, which="longest_micro_batch"):
    """What the arm's kept layers hold at that micro-batch, over C, and its padded positions; (None, None) if either is not read."""
    live = {a: pooled([live_after_forward(good[t], which) for t in DRAWS[a] if t in good]) for a in (arm, "C")}
    if None in live.values():
        return None, None
    return live[arm] - live["C"], next(record(good[t])[which]["slots"] for t in DRAWS[arm] if t in good)


def two_lengths(good, arm):
    """The held bytes of a kept layer as a line through its two micro-batches: what a position adds, and what is there at any length."""
    (long, p), (short, q) = held_bytes(good, arm), held_bytes(good, arm, "third_micro_batch")
    if None in (long, short) or p == q:
        return None
    slope = (long - short) / (p - q)
    return {"positions": [q, p], "held_gb": [round(x / 1e9, 3) for x in (short, long)], "kb_a_position_a_layer": round(slope / KEPT[arm] / 1e3, 1),
            "mb_a_layer_at_any_length": round((long - slope * p) / KEPT[arm] / 1e6, 2)}


def saved_ms(times, arm):
    """Four readings of what keeping alone saves in a step: each draw of C less each of the arm."""
    c, k = ([times.get(t) for t in DRAWS[a]] for a in ("C", arm))
    return None if None in c + k else [(x - y) * 1e3 for x in c for y in k]


def by_length(good, arm):
    """The price of a kept layer pass in short and in long micro-batches, split at the median of their padded positions: C less the arm, the same
    micro-batch in both, on the card's clock, steps 11 to the first profiled one. Four readings each. The share that grows is 0 for a price that
    is the same at every length and 1 for one in proportion to it."""
    draws = {a: [good.get(t) for t in DRAWS[a]] for a in ("C", arm)}
    if None in draws["C"] + draws[arm]:
        return None
    marks = {a: [[(n, ms) for step in record(r)["micro_batches"][min(10, STEPS // 2):STEPS - PROFILED] for n, ms in zip(step["positions"], step["card_ms"])] for r in rs]
             for a, rs in draws.items()}
    sizes = [n for n, _ in marks["C"][0]]
    cut, out = statistics.median(sizes), {"short": [], "long": [], "positions": {}, "short_less_long_us_a_position": [], "share_that_grows": []}
    halves = {"short": [i for i, n in enumerate(sizes) if n <= cut], "long": [i for i, n in enumerate(sizes) if n > cut]}
    if not all(halves.values()):
        return None
    out["positions"] = {h: statistics.median(sizes[i] for i in ix) for h, ix in halves.items()}
    for c in marks["C"]:
        for k in marks[arm]:
            ms = {h: statistics.median(c[i][1] - k[i][1] for i in ix) / KEPT[arm] for h, ix in halves.items()}
            for h in halves:
                out[h].append(round(ms[h], 3))
            per = {h: ms[h] / out["positions"][h] * 1e3 for h in halves}
            out["short_less_long_us_a_position"].append(per["short"] - per["long"])
            p, both = out["positions"], ms["long"] + ms["short"]
            grows = (ms["long"] - ms["short"]) / (p["long"] - p["short"]) * (p["long"] + p["short"])
            out["share_that_grows"].append(round(grows / both, 3) if both > 0 else None)
    return out


JUDGED = {"over_D": 4, "over_C": 4, "C over D": 4, "ms_a_step_for_a_gb": 2, "short_less_long_us_a_position": 3}      # decimals to print


def shown(x, key=None):
    """The numbers that a bar is held against stay whole until every bar has been read; this rounds them for the page."""
    if isinstance(x, dict):
        return {k: shown(v, k if k in JUDGED else key) for k, v in x.items()}
    if isinstance(x, list):
        return [shown(v, key) for v in x]
    return round(x, JUDGED[key]) if key and isinstance(x, float) else x


def pooled(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def arm_of(gate):
    return gate.removeprefix("gate-").removesuffix("-again")


def gradients(folder):
    """{arm: {"verdict": "PASS" | "DIFFER" | "VOID" | "NOT RUN" | "DID NOT FIT", "why": [...], ...}} from the checks' two files each: the process's record of
    itself, gate-<arm>.json, and the shared gate's record, grad_gate-<arm>.json. C's own is a repeat: its second reading against its first."""
    out, pins = {}, {"experts4bit-qlora": E4B_SHA, "grouped-nf4-gemm": GNF4_SHA}
    plan = (_read(folder / "box.json") or {}).get("plan_sha256")
    for gate in GATES[1:]:
        arm, doc = arm_of(gate), _read(folder / f"{gate}.json")
        made = _read(folder / f"grad_gate-{arm}.json")
        if doc is None:
            out[arm] = {"verdict": "NOT RUN", "why": ["its process left no record"]}
            continue
        why, full = [f"refused: {doc['refused']}"] if doc.get("refused") else [], doc.get("out_of_memory")
        for d in ([doc] if arm != "C" else [_read(folder / "gate-C.json") or {}, doc]):       # C's first reading is every arm's reference
            why += another_arm(arm, d)
            if d.get("commits") != pins:
                why.append(f"the installed packages are {d.get('commits')}, not the pinned ones")
            if not d.get("out_of_memory") and d.get("attention_ran") != ATTENTION[arm]:
                why.append(f"attention ran {d.get('attention_ran')}, not {ATTENTION[arm]} (times: layers)")
            ad = d.get("adapters") or {}
            if not ad.get("trained") or ad.get("in_one_only") or ad.get("installed") != ad["trained"]:
                why.append(f"the adapters that train are not the ones that are installed: {ad}")
            if d.get("for_inference") != 0:
                why.append(f"{d.get('for_inference')} modules were not in training mode")
            if made and {k: made.get(k) for k in ("base", "batch_sha256", "objective")} != d.get("first_step"):
                why.append("the record is of another step than the one that ran")
            if made and made.get("expected") != ad.get("installed"):
                why.append(f"{made.get('expected')} gradients were compared, {ad.get('installed')} adapters are installed")
        if full:                                          # its draws still say whether the arm fits; without a record they say nothing about speed
            if doc.get("outside_the_allocator") is None:
                why.append("out of memory, and nobody read what else was on the card")
            at = f"in micro-batch {len(doc['positions'])}, of {doc['positions'][-1]} positions" if doc.get("positions") else "before its first micro-batch"
            out[arm] = {"verdict": "VOID" if why else "DID NOT FIT", "why": why or [f"out of memory {at}"], "first_step": doc.get("first_step")}
            continue
        if made and made.get("tolerance") != (arm in TOLERANCE and {**TOLERANCE[arm], "registered_sha256": plan} or None):
            why.append(f"tolerance {made.get('tolerance')}, not the plan's")
        if made and (made.get("reference"), made.get("arm"), made.get("kind")) != ("C", arm, "repeat" if arm == "C" else "arms"):
            why.append(f"a record of {made.get('arm')} against {made.get('reference')}, kind {made.get('kind')}")
        if made and arm != "C" and (made.get("control") or {}).get("verdict") != "PASS":
            why.append("compared without the reference's second reading")
        if made and made.get("commits") != {"reference": pins, "arm": pins}:
            why.append(f"the packages of the record are {made.get('commits')}, not the pinned ones")
        says, reasons = grad_gate.verdict(made)           # read again from the record's counts
        out[arm] = {"verdict": "VOID" if why else says, "why": [*why, *reasons], "first_step": doc.get("first_step"),
                    **{k: (made or {}).get(k) for k in ("expected", "same_bytes", "zero_signs", "worst", "slices")}}
    return out


def next_gate(started, said):
    """The next gradient check, "STOP", or None when they are done. Without the reference, its repeat or D no bar can be read, so a failure of theirs
    for any reason, no room included, ends the run."""
    if any(said[arm_of(g)]["verdict"] != "PASS" for g in GATES[1:3] if g in started):
        return "STOP"
    return next((g for g in GATES if g not in started), None)


def next_draw(started, tries, skip=()):
    """The next draw, or None when the box is finished, or "STOP". ``started``: the draws handed out so far, repeats included; ``tries``: {tag:
    {"clock": its verdict or None, "broken": not what its name says, "oom": out of memory, in the timed steps or after them}}; ``skip``: the arms whose gradients were
    wrong. Times are never looked at here."""
    def of(tag, what):
        return (tries.get(tag) or {}).get(what)
    if started == [ORDER[0]] and of(ORDER[0], "broken"):
        return "STOP"                                     # every bar needs the first arm: nothing after it could be decided
    if len(started) == 2 and all(of(t, "clock") != "PASS" for t in started):
        return "STOP"                                     # the card doesn't hold its clock
    full = {arm for arm, tags in DRAWS.items() if any(of(t, "oom") for t in tags)} | set(skip)
    for tag in ORDER:
        if tag not in started and tag.rsplit("-", 1)[0] not in full:      # the same rows run out of memory again
            return tag
    failed = [t for t in ORDER if of(t, "clock") in ("REFUSE", "UNREAD") and not of(t, "broken") and started.count(t) == 1 and t.rsplit("-", 1)[0] not in full]
    return failed[0] if failed and len(started) - len(set(started)) < REPEATS else None


def verdict(receipts, said, firsts=None, box=None, plan=None):
    """``receipts``: {tag: receipt or None}; ``said``: ``gradients()``; ``firsts``: {tag: the first try's receipt} of the draws that were repeated;
    ``box``: the door's record; ``plan``: the digest of the registered plan."""
    firsts, full = firsts or {}, no_room(receipts, said)
    doc = {"host": {k: (box or {}).get(k) for k in ("card", "driver", "cpu", "physical_cores", "memory_gib", "single_thread_mops")},
           "gradients": said, "arms": {}, "void": {}, "did_not_fit": {}, "repeated": {}, "speed": {}, "price": {}, "curve": [], "memory": {}, "budgets": {}, "held_out": {}}
    for tag in ORDER:
        r = receipts.get(tag)
        claim, lacks = full.get(tag, (None, []))
        if claim and not lacks:
            doc["did_not_fit"][tag] = claim
        why = ["no receipt"] if r is None else [*faults(tag, r), *(clock_fault(r) if r.get("status") == "ok" else [])]
        if lacks:
            why.append(f"{claim}, and that is no reading of its arm: {'; '.join(lacks)}")
        checked = said.get(tag.rsplit("-", 1)[0]) or {"verdict": "NOT RUN", "why": []}
        if checked["verdict"] != "PASS":
            why = [*why, f"gradients {checked['verdict']}: {'; '.join(checked['why'][:3])}"]
        elif r is not None and r.get("status") == "ok" and another_step(record(r), checked):
            why = [*why, "its first step is not the one whose gradients were checked"]
        if tag in firsts:                                 # recorded, never scored
            clock = firsts[tag].get("clock") or {}
            doc["repeated"][tag] = {"first_clock": clock.get("verdict"), "first_clock_mhz": clock.get("sm_median"),
                                    "first_s_per_step": firsts[tag].get("s_per_step_median_11plus")}
            if clock.get("verdict") not in ("REFUSE", "UNREAD"):
                why = [*why, "repeated, and its first try's clock had not failed"]
        if why:
            doc["void"][tag] = why
    good = {t: receipts[t] for t in ORDER if t not in doc["void"]}
    for key in SAME:                                      # one start for every arm: they may differ in nothing but their switches
        seen = {json.dumps(r.get(key)) for r in good.values()}
        if len(seen) > 1 or seen == {"null"}:
            doc["void"]["the box"] = doc["void"].get("the box", []) + [f"{key} is not one value: {sorted(seen)}"]
    for what, read in (("host", host), ("card", lambda r: (r.get("env") or {}).get("gpu")),
                       ("tokens", lambda r: (r.get("tokens") or {}).get("sha256")), ("arm file", lambda r: (r.get("arm_file") or {}).get("sha256")),
                       ("order of micro-batches", lambda r: [b["positions"] for b in record(r)["micro_batches"]])):
        if len({json.dumps(read(r), sort_keys=True) for r in good.values()}) > 1:
            doc["void"]["the box"] = doc["void"].get("the box", []) + [f"more than one {what}"]
    if plan and (box or {}).get("plan_sha256") != plan:
        doc["void"]["the box"] = doc["void"].get("the box", []) + [f"the box held the plan {str((box or {}).get('plan_sha256'))[:16]}, not the registered {plan[:16]}"]
    if "the box" in doc["void"]:
        doc["verdict"] = "VOID"
        return doc
    times = {t: r["s_per_step_median_11plus"] for t, r in good.items()}
    for t, r in good.items():
        p, h = r.get("profile") or {}, record(r)
        long = h.get("longest_micro_batch") or {}
        kernels = p["device_ms"] / p["profiled_steps"] if p.get("device_ms_method") == "kernels_only_at_source" else None
        doc["arms"][t] = {
            "s_per_step": times[t], "over_the_goal": {"s_per_step": round(times[t] - GOAL_S, 4), "peak_allocated_gb": round(r["peak_vram_gb"] - GOAL_GB, 3)},
            "held_out": r["eval_loss_final"], "host_load_median": r.get("host_load"), "peak_allocated_gb": r["peak_vram_gb"],
            "peak_reserved_gb": round(h["peak_reserved"] / 1e9, 3), "whole_card_estimate_gb": round(h["peak_whole_card"] / 1e9, 3), "clock_mhz": r["clock"].get("sm_median"),
            "card_gb": round(h["card_bytes"] / 1e9, 3), "trainable": h["trainable"], "launches": h["launches"],
            "the_timed_steps_held_the_longest_micro_batch": long.get("the_timed_steps_held_it"), "longest_out_of_memory": long.get("out_of_memory"),
            # two proxies; neither is a busy time, and nothing about the host is concluded from them
            "kernels_ms_a_profiled_step_over_its_wall": round(kernels / p["wall_ms_per_step"], 4) if kernels else None,
            "kernels_ms_a_profiled_step_over_the_steady_step": round(kernels / (times[t] * 1e3), 4) if kernels else None}
    held = {a: statistics.mean(good[t]["eval_loss_final"] for t in d) if all(t in good for t in d) else None for a, d in DRAWS.items()}      # one draw is no mean of two
    peak = {a: pooled([good[t]["peak_vram_gb"] for t in d if t in good]) for a, d in DRAWS.items()}
    for arm in KEEPING:
        doc["speed"][arm] = {"over_D": ratios(times, arm, "D"), "over_C": ratios(times, arm, "C"), "verdict": judge(ratios(times, arm, "D"))}
        if (said.get(arm) or {}).get("verdict") == "DIFFER":
            doc["speed"][arm]["verdict"] = "GRADIENTS DIFFER"
        elif any(t in doc["did_not_fit"] for t in DRAWS[arm]):            # one draw is enough
            doc["speed"][arm]["verdict"] = "DID NOT FIT"
        saved, (held_b, slots) = saved_ms(times, arm), held_bytes(good, arm)
        if held_b is not None:
            kb = held_b / KEPT[arm] / slots / 1e3
            doc["memory"][arm] = {"kb_a_position_a_layer": round(kb, 1), "ok": KB[arm[0]][0] <= kb <= KB[arm[0]][1], "positions": slots,
                                  "held_gb": round(held_b / 1e9, 3), "run_peak_minus_C_gb": round(peak[arm] - peak["C"], 3), "two_lengths": two_lengths(good, arm)}
        doc["price"][arm] = {"ms_a_layer_pass": saved and [round(x / ACCUM / KEPT[arm], 3) for x in saved], "by_length": by_length(good, arm),
                             "ms_a_step_for_a_gb": [x / held_b * 1e9 for x in saved] if saved and held_b and held_b > 0 else None}
        if held[arm] is not None and held["D"] is not None:
            d = held[arm] - held["D"]
            doc["held_out"][arm] = {"minus_D": round(d, 5), "ok": abs(d) <= LOSS}
    doc["speed"]["C over D"] = ratios(times, "C", "D")
    doc["speed"]["between the two draws"] = {a: round(max(v) / min(v), 4) for a, d in DRAWS.items() if len(v := [times[t] for t in d if t in times]) == 2}
    for arm, draws in DRAWS.items():                      # kept layers against seconds and memory: what the page's table is made of
        mine, full = [t for t in draws if t in good], [doc["did_not_fit"][t] for t in draws if t in doc["did_not_fit"]]
        s, over = pooled([times[t] for t in mine]), ratios(times, arm, "D")
        doc["curve"].append({
            "arm": arm, "layers_kept": KEPT[arm], "draws": len(mine), "s_per_step": s and round(s, 4), "over_D": over and round(statistics.mean(over), 4),
            **{f"{k}_gb": max((doc["arms"][t][f"{k}_gb"] for t in mine), default=None) for k in ("peak_allocated", "peak_reserved", "whole_card_estimate")},
            "does_not_fit": full[0] if full else None,
            "meets_the_goal": len(mine) == 2 and not full and all(times[t] <= GOAL_S and good[t]["peak_vram_gb"] < GOAL_GB for t in mine)})
    doc["verdict"] = conclude(doc)
    return shown(doc)


def conclude(doc):
    """Two answers: what the docs say about the package's setting on this card, which M48 alone decides, and what a choice for each micro-batch would keep."""
    doc["budgets"] = {b: at_a_budget(doc, *arms) for b, arms in BUDGETS.items()}
    if any(not d["ok"] for d in doc["held_out"].values()):
        return "STOP: the held-out loss moved; nothing is recommended until that is explained"
    where = next((doc["did_not_fit"][t] for t in DRAWS["M48"] if t in doc["did_not_fit"]), None)
    setting = {"PASS": "RECOMMEND M48", "INCONCLUSIVE": "OPT-IN: M48 with its number, no recommendation", "FAIL": "NO RECOMMENDATION: M48 does not pay",
               "NOT READ": "NOT DECIDED: a draw or a gradient check that M48 needs is missing or void", "DID NOT FIT": f"NO RECOMMENDATION ON 32 GB: M48 did not fit, {where}",
               "GRADIENTS DIFFER": "NO RECOMMENDATION: M48's gradients are not those of the arm that keeps nothing"}[doc["speed"]["M48"]["verdict"]]
    outside = [a for a, m in doc["memory"].items() if not m["ok"]]
    return f"{setting}. A CHOICE FOR EACH MICRO-BATCH: {choice(doc)}" + (f". MEMORY OUTSIDE ITS BAR: {', '.join(outside)}" if outside else "")


def at_a_budget(doc, *arms):
    """Which kind saves more for the bytes it holds, at one budget: all four readings of one above all four of the other, and above nothing."""
    worth = {NAMES[a[0]]: doc["price"][a]["ms_a_step_for_a_gb"] for a in arms}
    out = {"held_gb_over_C": {a: (doc["memory"].get(a) or {}).get("held_gb") for a in arms}, "ms_a_step_for_a_gb": worth}
    if None in worth.values():
        return {**out, "read": False, "better": None, "why": "not read: " + ", ".join(f"{a} {doc['speed'][a]['verdict']}" for a in arms if doc["price"][a]["ms_a_step_for_a_gb"] is None)}
    out["read"] = True
    if min(map(min, worth.values())) <= 0:
        return {**out, "better": None, "why": "a saving is not above nothing"}
    ahead = [k for k, v in worth.items() if all(min(v) > max(w) for other, w in worth.items() if other != k)]
    return {**out, "better": ahead[0] if ahead else None, "why": None if ahead else "no difference seen"}


def choice(doc):
    """What a choice for each micro-batch would keep, and in which order. A comparison that is missing leaves its question open."""
    # a kind whose larger count does not fit is judged by its smaller one; only a time that was read can say that keeping does not pay
    hows = [next((v for a in pair if (v := doc["speed"][a]["verdict"]) != "DID NOT FIT"), "DID NOT FIT") for pair in zip(BUDGETS["larger"], BUDGETS["smaller"])]
    if all(how == "FAIL" for how in hows):
        return "not built, for keeping does not pay"
    fits = [a for a in KEEPING if doc["speed"][a]["verdict"] != "DID NOT FIT"]
    unread = [a for a in fits if not doc["price"][a]["by_length"]]
    if unread or {a[0] for a in fits} != {"M", "W"}:
        order = f"order not decided ({'no reading by length of ' + ', '.join(unread) if unread else 'no arm of one kind fits'})"
    else:
        flat = [x for a in fits for x in doc["price"][a]["by_length"]["short_less_long_us_a_position"]]
        order = "short ones first" if min(flat) > 0 else "long ones first" if max(flat) < 0 else "in no order"
    found = {b: v["better"] or v["why"] for b, v in doc["budgets"].items()}
    if len(set(found.values())) == 1 and doc["budgets"]["larger"]["better"]:
        return f"{found['larger']}, {order}"
    return ("no general winner (" if all(v["read"] for v in doc["budgets"].values()) else "kind not decided (") + "; ".join(f"at the {b} budget {x}" for b, x in found.items()) + f"), {order}"


def _read(f):
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def _load(path):
    """The median of the host's one-minute load during a draw, from the clock log's second field. Recorded, never judged."""
    values = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if path.exists() else []:
        try:
            values.append(float(line.split("|")[1].split()[0]))
        except (IndexError, ValueError):
            pass
    return statistics.median(values) if values else None


FILES = ("{}.json", "clock-{}.json", "gpuclk-{}.txt", "{}_profile.json", "where-{}.json", "{}.log")       # what one draw leaves behind


def _receipts(folder, end=""):
    """{tag: receipt with its clock verdict}; ``end`` ".first" reads the tries that were repeated."""
    found = {t: _read(folder / f"{t}{end}.json") for t in ORDER}
    return {t: {**r, "clock": _read(folder / f"clock-{t}{end}.json"), "where": _read(folder / f"where-{t}{end}.json"),
                "host_load": _load(folder / f"gpuclk-{t}{end}.txt")} for t, r in found.items() if r}


def hand_out(folder):
    """The box script's step: name the next gradient check or draw, write it down, and move the files of a try that is about to be repeated aside."""
    log, gates = folder / "draws-started.txt", folder / "gates-started.txt"
    started, checked = (f.read_text(encoding="utf-8").split() if f.exists() else [] for f in (log, gates))
    said = gradients(folder)
    gate = next_gate(checked, said)
    if gate == "STOP":
        return gate
    if gate:
        gates.write_text("".join(f"{g}\n" for g in [*checked, gate]), encoding="utf-8")
        return gate
    found = _receipts(folder)
    full = {t for t, (_, lacks) in no_room(found, said).items() if not lacks}
    tries = {t: {"clock": ((found.get(t) or {}).get("clock") or {}).get("verdict"), "oom": t in full,
                 "broken": t not in found or bool(faults(t, found[t])) or another_step(record(found[t]), said[t.rsplit("-", 1)[0]])} for t in started}
    tag = next_draw(started, tries, [arm for arm, x in said.items() if x["verdict"] not in ("PASS", "DID NOT FIT")])
    if tag in (None, "STOP"):
        return tag or "DONE"
    if tag in started:
        for old in (folder / f.format(tag) for f in FILES):
            if old.exists():
                old.rename(old.with_name(f"{old.stem}.first{old.suffix}"))
    log.write_text("".join(f"{t}\n" for t in [*started, tag]), encoding="utf-8")
    return tag


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=("score", "next"))
    p.add_argument("folder", type=Path)
    p.add_argument("--plan", type=Path, default=Path(__file__).with_name("KML-PREREG.md"), help="the registered plan; the box must have held the same bytes")
    a = p.parse_args()
    if a.what == "next":
        print(hand_out(a.folder))
        return
    doc = verdict(_receipts(a.folder), gradients(a.folder), _receipts(a.folder, ".first"), _read(a.folder / "box.json"),
                  hashlib.sha256(a.plan.read_bytes()).hexdigest())
    (a.folder / "kml_verdict.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in doc.items() if k != "arms"}, indent=1))
    print("VERDICT", doc["verdict"])


if __name__ == "__main__":
    main()
