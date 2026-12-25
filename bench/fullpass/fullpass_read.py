# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""What a full pass shows (FULLPASS-PREREG.md, *Time*, *Quality* and *What must hold*).

    fullpass_read.py FOLDER --made FILE [--out FOLDER]        writes reading.json and READING.md

FILE is what ``fullpass_set.py build`` wrote. Every stored answer is scored again from it.

    NOT_READ      a rule of the runs themselves broke, so neither times nor scores are read
    TIME_ONLY     the times stand. The base weights, an adapter or a pass is not as registered, so the scores are not read
    UNRESOLVED    the times stand. A side failed the test in its own loader, so the scores are not read
    READ          both are read
"""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.common import grad_gate  # noqa: E402
from bench.fullpass import fullpass_set as F  # noqa: E402
from bench.fullpass.fullpass_answer import LOADER_ROWS, SMALL, loader_rule  # noqa: E402
from bench.fullpass.fullpass_train import BARS, GATE, GATED, GRADIENT_STEPS, rotary_why  # noqa: E402
from bench.tc1 import pos85  # noqa: E402

PINS = Path(__file__).with_name("fullpass_pins.json")
P = importlib.util.module_from_spec(importlib.util.spec_from_file_location("fullpass_pos85", pos85.__file__))      # a copy of its own: only here does e4b have another commit
P.__spec__.loader.exec_module(P)

SIDES = ("e4b", "unsloth")
NAME = {"e4b": "e4b", "unsloth": "Unsloth"}
GAP = 0.05                                                 # of the slower side's time
LOADER_SECONDS = 600
GATED_TENSORS = 48 * (4 + 4 * 2)                           # as e4b holds them: a layer's experts in four stacks, and an A and a B for each attention projection
WHOLE = {"verdict": "PASS", "why": [], "training": True, "modules": 48 * 5 + 1, "calls": 48 * (2 * 4 + 3) + 1, "switched_off": 48, "still_replaced": 0, "positions_lost": 0}          # attention and experts in 4 micro-batches; a layer's router and two norms, and the last norm, in one
ADAPTER_SLOTS = 48 * (2 * 128 + 4)                         # the adapted weights: a layer's experts (two each) and its attention
FIRST_LOSS = 0.25                                          # of the larger loss, in steps 1 and 2: the learning rate of step 1 is zero, so both show the untrained model
BASE_WEIGHTS = 48 * (2 * 128 + 4 + 1 + 4) + 3               # a layer's experts (two each), attention, router and norms; then embedding, head and last norm
PARTS = ("start", "load", "matched_start", "first_step", "other_steps", "save")
OURS = ("matched_start",)
RUNS = "fullpass"                                          # the box writes our receipts there, beside amendment 85's own records
OUR_HOOKS = (*P.OUR_MODULES, "bench.", "fullpass")
box_why = P.box_why
#: amendment 85's recipe over this plan's steps, as each side records its options
RECIPE = {"lr": 2e-4, "weight_decay": 0.001, "optim": "adamw_8bit", "lr_schedule": "linear", "warmup_steps": 5, "micro_batch": F.MICRO, "accum": F.ACCUM, "seq": 2048,
          "r": 16, "alpha": 16, "seed": 3407, "lora_init": "matched:3407", "adapter_dtype": "native", "autocast": 0}
#: the same recipe as Unsloth's trainer holds it once it is built, and the plan's own three arguments
SETTINGS = {"per_device_train_batch_size": F.MICRO, "gradient_accumulation_steps": F.ACCUM, "learning_rate": 2e-4, "weight_decay": 0.001, "lr_scheduler_type": "linear",
            "warmup_steps": 5, "optim": "adamw_8bit", "seed": 3407, "max_grad_norm": 1.0, "train_sampling_strategy": "sequential", "torch_compile": False,
            "neftune_noise_alpha": None, "packing": False, "completion_only_loss": True, "router_aux_loss_coef": 0.0, "save_strategy": "no"}


def _json(d, name):
    return P._json(os.path.join(d, RUNS, name + ".json"))


def clock_verdict(d, side, r):
    """Amendment 85's rule for the card's clock over steps 2 to 375."""
    clock = P._clock()
    return P.read_clock(clock, os.path.join(d, f"gpuclk_train-{side}.txt"), r) if clock else {"verdict": "UNREAD", "why": "no clock helper at its pin"}


# ---- a run ------------------------------------------------------------------------------------------------------------------
def seconds(r):
    """The clock's figures, taken from its parts again. None when a part is missing or the receipt's own sums are others."""
    c = P._as_dict(r.get("clock"))
    parts = P._as_dict(c.get("parts"))
    if tuple(parts) != PARTS or any(P._num(v, positive=False) is None or v < 0 for v in parts.values()):
        return None
    whole = sum(parts.values())
    ours = sum(parts[k] for k in OURS)
    if any(P._num(c.get(k)) is None or abs(c[k] - v) > 1e-6 for k, v in (("with_our_start", whole), ("seconds", whole - ours))):
        return None
    return {"parts": parts, "with_our_start": whole, "seconds": whole - ours}


def env_why(env):
    env, why = P._as_dict(env), []
    want = {"torch": P.TORCH, **P.PINS, **{k: P.STACK[k] for k in P.STACK_IN_RECEIPT}}
    why += [f"{k} {env.get(k)!r}, not the pinned {v}" for k, v in want.items() if env.get(k) != v]
    why += [f"{k} was installed from {P._as_dict(env.get('commits')).get(k)!r}, not from {c}" for k, (_, c) in P.SOURCE.items() if P._as_dict(env.get("commits")).get(k) != c]
    return why + ([] if env.get("unsloth_env") == P.ARM_ENV else [f"it ran with {env.get('unsloth_env')!r}, not {P.ARM_ENV!r}"])


def precision_why(r):
    p = P.precision(r)
    if p is None:
        return ["the adapters' types are unread, mixed, or others after the last step than before the first"]
    if r["framework"] == "e4b" and p != P.E4B_PRECISION:
        return [f"e4b trained its adapters in {p}, not in its default {P.E4B_PRECISION}"]
    if r["framework"] == "unsloth" and P.rounding(r) is None:
        return ["how Unsloth's optimizer rounded its bf16 adapters is unread, or it covered only some of them"]
    return []


def own_way_why(r):
    """Each side in its own loop, on its own fast path, and nothing of this kit in Unsloth's way."""
    loop, loaded = P._as_dict(r.get("loop")), P._as_dict(r.get("loaded"))
    if r["framework"] == "e4b":
        n = loaded.get("n_layers")
        return rotary_why(P._as_dict(r.get("rotary"))) + ([] if loop.get("loop") == "plain" else [f"e4b trained in {loop.get('loop')!r}, not in the plain loop"]) + (
            [] if n and loaded.get("n_patched") == n else [f"e4b's kernels took {loaded.get('n_patched')} of {n} expert stacks"])
    why = [] if loop.get("loop") == "trainer" else [f"Unsloth trained in {loop.get('loop')!r}, not in its own trainer"]
    calls, state = loop.get("callbacks"), P._as_dict(r.get("unsloth_state"))
    if not calls or any(not str(c).startswith(P.KNOWN_CALLBACKS) for c in calls):
        why.append(f"the trainer's callbacks are unread or not all its libraries' own ({calls})")
    if loaded.get("moe_backend_selected") != P.BACKEND:
        why.append(f"Unsloth's experts ran on {loaded.get('moe_backend_selected')!r}, not on {P.BACKEND}")
    cache, hooks = state.get("weight_cache"), [P._as_dict(s).get("foreign_step_hooks") for s in state.get("steps") or []]
    if not isinstance(cache, dict) or not hooks or any(not isinstance(h, list) for h in hooks):
        why.append("what might have switched off Unsloth's cache or its folded clip is unread")
    elif cache.get("user_callbacks_off") or any(str(n).startswith(OUR_HOOKS) for h in hooks for n in h):
        why.append("a callback or a hook of ours switched off a part of Unsloth")
    return why


def schedule(steps):
    """The learning rate of each step: up over 5 steps from zero, then down to zero after the last one."""
    lr, warm = RECIPE["lr"], RECIPE["warmup_steps"]
    return [lr * (i / warm if i < warm else (steps - i) / (steps - warm)) for i in range(steps)]


def recipe_why(r, steps):
    """The registered recipe: as asked for, as the trainer held it, and as the learning rate really went."""
    loop, recipe, rates, why = P._as_dict(r.get("loop")), P._as_dict(r.get("recipe")), r.get("lr_per_step"), []

    def off(have, want):
        return ", ".join(f"{k} {have.get(k, 'unread')!r}" for k, v in want.items() if k not in have or have[k] != v)
    if wrong := off(recipe, {**RECIPE, "steps": steps}):
        why.append(f"another recipe: {wrong}")
    if not isinstance(rates, list) or len(rates) != steps or any(P._num(v, positive=False) is None or abs(v - w) > 1e-8 for v, w in zip(rates, schedule(steps), strict=True)):
        why.append("the learning rate did not go as registered")
    if r["framework"] == "e4b":
        return why + ([] if loop.get("max_grad_norm") == 1.0 else [f"e4b clipped its gradients at {loop.get('max_grad_norm')!r}, not at 1.0"])
    if wrong := off(P._as_dict(loop.get("settings")), {**SETTINGS, "max_steps": steps}):
        why.append(f"Unsloth's trainer held other settings: {wrong}")
    held = P._as_dict(loop.get("settings"))
    if held.get("max_length") != RECIPE["seq"] and (held.get("max_length", 0), held.get("padding_free"), held.get("max_seq_length")) != (None, True, RECIPE["seq"]):
        why.append(f"Unsloth's trainer cut its rows at another length: {held.get('max_length', 'unread')!r}")      # without padding it moves the limit to max_seq_length
    if loop.get("aux_loss_enabled") is not False:
        why.append("Unsloth's trainer added the router's loss, or that is unread")
    return why


def padding(r):
    """How Unsloth's trainer batched the rows: "none", "by its own check" when that said that rows laid end to end would mix, or None."""
    given = P._as_dict(r.get("given"))
    if type(given.get("forwards")) is not int or given["forwards"] < 1:
        return None
    if given.get("in_one_row") == given["forwards"]:
        return "none"
    return "by its own check" if given.get("in_one_row") == 0 and P._as_dict(r.get("unsloth_state")).get("packed_rows") == "mixes" else None


def run_why(d, side, r, doc_steps):
    """Everything that must hold for one side's training, as reasons why it does not."""
    if not isinstance(r, dict) or r.get("framework") != side:
        return ["no receipt of its training"]
    given, start, why = P._as_dict(r.get("given")), P._as_dict(r.get("matched_start")), []
    losses = r.get("losses") if isinstance(r.get("losses"), list) else []
    if r.get("steps") != doc_steps or len(r.get("step_ms") or []) != doc_steps:
        why.append(f"{r.get('steps')} steps instead of {doc_steps}")
    if len(losses) != doc_steps:
        why.append(f"{len(losses)} losses for {doc_steps} steps")
    elif r.get("losses_finite") is not True or any(P._num(v, positive=False) is None for v in losses):
        why.append("a loss is not a finite number")
    if given.get("wrong") != []:
        why.append(f"{len(given.get('wrong') or [])} forwards were not as registered, the first: {(given.get('wrong') or ['unread'])[0]}")
    if type(given.get("again")) is not int or (side == "e4b" and given["again"]):
        why.append(f"{given.get('again')!r} forwards were done again")
    if side == "unsloth" and padding(r) is None:
        why.append("not every micro-batch came without padding, and no check of Unsloth's own accounts for that")
    if not P._ints(given.get("positions"), doc_steps) or P._num(r.get("peak_bytes")) is None:
        why.append("the positions of its steps or its peak memory are unread")
    if P._as_dict(r.get("saved")).get("finite") is not True:
        why.append("a value of its adapter is not finite, or that is unread")
    if r.get("other_optimizer_steps") != 0:
        why.append(f"{r.get('other_optimizer_steps')} steps of another optimizer")
    if (start.get("complete"), start.get("b_nonzero"), start.get("n_slots_set"), start.get("n_slots_expected")) != (True, [], ADAPTER_SLOTS, ADAPTER_SLOTS) or not r.get("start_sha_as_bf16"):
        why.append("the matched start values are incomplete or unread")
    first = P._as_dict(_json(d, f"gradients-{side}"))
    if (first.get("holds"), first.get("steps"), first.get("wrong")) != (True, GRADIENT_STEPS, []):
        why.append(f"the check of its first gradients failed or is unread: {(first.get('wrong') or ['nothing named'])[0]}")
    elif first.get("framework") != side or first.get("start_sha_as_bf16") != r.get("start_sha_as_bf16"):
        why.append("the check of its first gradients is another side's, or did not start from the values that the training started from")
    if side == "e4b":
        record, did = _json(d, "grad_gate-e4b"), P._as_dict(r.get("first_step"))
        _, off = grad_gate.speed_reading("TIME", record, arm="fused", commits={k: P.SOURCE[k][1] for k in GATED}, base=did.get("base"), batch_sha256=did.get("batch"), objective=did.get("objective"))
        if not off and ({k: P._as_dict(record["tolerance"]).get(k) for k in GATE} != GATE or record["control"] is None or record["expected"] != GATED_TENSORS):
            off = ["another bound, no second reading of the plain loop, or not every adapter"]
        held = P._as_dict(first.get("against_plain"))
        if held and not off and (not record.get("slices") or (held.get("worst_gradient"), held.get("slices")) != (record.get("worst"), record["slices"])):
            off = ["its receipt and the gate's own record are not of the same reading"]
        why += [f"its gradients against its plain loop: {w}" for w in [*off, *held_why(held)]]
    if P._as_dict(_json(d, f"files-{side}")).get("holds") is not True:
        why.append("its files were not all in memory at the start, or that is unread")
    if seconds(r) is None:
        why.append("the clock's parts are missing or don't add up")
    clock = clock_verdict(d, side, r)
    if clock.get("verdict") != "PASS":
        why.append(f"card {clock.get('verdict')}: {clock.get('why')}")
    return why + recipe_why(r, doc_steps) + env_why(r.get("env")) + precision_why(r) + own_way_why(r)


def together_why(runs):
    """What the two runs must share: the starting values, and the loss before anything is learned."""
    a, b = (P._as_dict(runs[s]) for s in SIDES)
    x, y = a.get("start_sha_as_bf16"), b.get("start_sha_as_bf16")
    why = ["the two sides did not start from the same adapter values"] if x and y and x != y else []
    for i, (v, w) in enumerate(zip(*((r.get("losses") or [])[:2] for r in (a, b)))):
        if P._num(v) is not None and P._num(w) is not None and abs(v - w) > FIRST_LOSS * max(v, w):
            why.append(f"the two sides' losses in step {i + 1} are {v:.4f} and {w:.4f}, before either had learned anything: they did not train on the same loss")
    return why


# ---- the scores ----------------------------------------------------------------------------------------------------------------
def base_why(runs, common):
    """One base: the digest of the decoded bytes is the same after each training and in the common program, covers every weight, and each decodes
    its stored bytes rightly."""
    found = {**{f"after {NAME[s]}'s training": P._as_dict(runs[s].get("base")) for s in SIDES}, "in the common program": P._as_dict(common.get("base"))}
    digests = {k: v.get("digest") for k, v in found.items()}
    if None in digests.values() or len(set(digests.values())) != 1:
        return ["the base weights differ or are unread: " + ", ".join(f"{str(v)[:12]} {k}" for k, v in digests.items())]
    why = [f"{v.get('n_slots')!r} of the {BASE_WEIGHTS:,} base weights were read {k}" for k, v in found.items() if v.get("n_slots") != BASE_WEIGHTS]
    return why + [f"the base weights read by their raw bytes are others {k}" for k, v in found.items() if v.get("raw_ok") is not True]


def adapter_why(side, r, common):
    saved, made, held = P._as_dict(r.get("saved")), P._as_dict(r.get("common")), P._as_dict(P._as_dict(P._as_dict(common.get("sides")).get(side)).get("adapter"))
    why = [] if saved.get("differs", "unread") is None else [f"{NAME[side]}'s saved file does not hold the trained values: {saved.get('differs', 'unread')}"]
    if not made.get("sha256") or (held.get("sha256"), held.get("n_slots"), held.get("types")) != (made["sha256"], ADAPTER_SLOTS, [P.FP32]):
        why.append(f"the common program did not hold {NAME[side]}'s whole adapter in fp32")
    return why


def rows_of(p):
    """The stored answers of a pass, or None when one of them lacks its id, its text or its score."""
    rows = P._as_dict(p).get("rows")
    whole = isinstance(rows, list) and all(isinstance(r, dict) and isinstance(r.get("id"), str) and isinstance(r.get("text"), str) and r.get("ok") in (0, 1) for r in rows)
    return rows if whole else None


def pass_why(p, doc, part, who, batch=F.BATCH):
    """Why a pass is not the registered one, or None: which items, for whom, in which form, in which batches, how long."""
    want = {"part": part, "who": who, "form": doc["untrained_also" if part == "untrained_also" else "template"]["form"], "batch": batch, "cap": F.CAP}
    if part != "calibration":
        want["batches_sha256"] = doc[part]["batches_sha256"]
    off = [f"{k} {p.get(k)!r}" for k, v in want.items() if p.get(k) != v]
    if (rows := rows_of(p)) is None:
        return "a pass with an answer that lacks its id, its text or its score"
    ids = doc["calibration"]["ids"][:LOADER_ROWS] if part == "calibration" else doc["held"]["ids"]
    if sorted(r["id"] for r in rows) != sorted(ids):
        return "a pass that does not answer each of its items exactly once"
    return f"another pass than registered ({', '.join(off)})" if off else None


def loader_test(d, doc, side, sha):
    """(result, whether it ran). The rule itself is ``fullpass_answer.loader_rule``."""
    whole, small, own = (_json(d, n) for n in (f"{side}-calibration-{F.BATCH}", f"{side}-calibration-{SMALL}", f"own-{side}"))
    differs = P._as_dict((own or {}).get("loaded")).get("differs", "unread")
    out = {"a": None, "b": None, "both": None, "passes": False, "seconds": (own or {}).get("seconds"), "loaded_differs": differs, "loss": P._as_dict((own or {}).get("loss")).get("loss"),
           "common_loss": P._as_dict(P._as_dict(P._as_dict(P._as_dict(_json(d, "common")).get("sides")).get(side)).get("loss")).get("loss")}
    if whole is None or small is None or own is None:
        return {**out, "why": "it did not answer, or the common program did not"}, False
    if {whole.get("adapter"), small.get("adapter")} != {sha} or pass_why(whole, doc, "calibration", side) or pass_why(small, doc, "calibration", side, SMALL):
        return {**out, "why": "the common program answered with another adapter or in other batches, or left an answer out"}, False
    if own.get("error") or own.get("pass") is None:
        return {**out, "why": f"it gave no answers: {own.get('error')}"}, True
    if (P._num(own.get("seconds")) or LOADER_SECONDS + 1) > LOADER_SECONDS:
        return {**out, "why": f"it took {own.get('seconds')} s, more than the 10 minutes"}, True
    if differs is not None:
        return {**out, "why": f"it does not hold the values of its own file: {differs}"}, True
    if other := pass_why(own["pass"], doc, "calibration", side):
        return {**out, "why": f"its answers are {other}"}, True
    if own["pass"].get("batches_sha256") != whole.get("batches_sha256"):
        return {**out, "why": "it answered in other batches than the common program"}, True
    return {**out, **loader_rule(whole, small, own["pass"])}, True


def scored_why(d, doc, items):
    """Every stored answer once more through the scorer at its frozen digest, over the frozen items. The reason for a wrong score is not compared:
    it may quote Python's own error, which can hold a memory address."""
    if F.S.sha(F.D.__file__) != doc["scorer"]["sha256"]:
        return ["this is not the frozen scorer"]
    if any(F.D.digest([items.get(i) for i in doc[part]["ids"]]) != doc[part]["items_sha256"] for part in ("held", "calibration")):
        return ["the items are not the frozen ones, so no answer can be scored again"]
    passes = {n: _json(d, n) for n in (*HELD, *(f"{s}-calibration-{b}" for s in SIDES for b in (F.BATCH, SMALL)))}
    passes.update({f"own-{s}": P._as_dict(_json(d, f"own-{s}")).get("pass") for s in SIDES})
    why = []
    for name, p in passes.items():
        again = [(r, F.score_row(items[r["id"]], r["text"])) for r in rows_of(p) or [] if r["id"] in items]
        if off := sum((r["ok"], r.get("form")) != (new["ok"], new["form"]) for r, new in again):
            why.append(f"{off} scores of {name} are not what the scorer gives for the stored answers")
    return why


HELD = {"e4b-held": ("held", "e4b"), "unsloth-held": ("held", "unsloth"), "untrained-held": ("held", "untrained"), "untrained-untrained_also": ("untrained_also", "untrained")}


def score(d, doc, runs):
    """(quality or None, reasons)."""
    passes = {n: _json(d, n) for n in HELD}
    if missing := [n for n, p in passes.items() if p is None]:
        return None, [f"no pass {', '.join(missing)}: the box stopped at or before {P._as_dict(_json(d, 'common')).get('stopped') or 'a pass that nothing names'}"]
    if other := [f"{n}: {w}" for n, p in passes.items() if (w := pass_why(p, doc, *HELD[n]))]:
        return None, other
    try:
        return F.reading(*passes.values(), doc, {s: runs[s]["common"]["sha256"] for s in SIDES}), []
    except F.Refused as e:
        return None, [str(e)]


# ---- in words --------------------------------------------------------------------------------------------------------------------
LIMITS = ("**The set's limits.** The dataset's system text was dropped, and with it the date that it gave for 615 of the 821 test items. In 55 of them the right answer holds a year that "
          "the prompt never shows. Both lower both scores alike.")


def format_words(share):
    if share is None:
        return "no gain"
    return "none of it" if share < 0 else "more than all of it" if share > 1 else f"{100 * share:.0f} %"


def times(runs):
    got = {s: seconds(runs[s]) for s in SIDES}
    fast, slow = sorted(SIDES, key=lambda s: got[s]["seconds"])
    gap = 1 - got[fast]["seconds"] / got[slow]["seconds"]
    out = {k: {s: got[s][k] for s in SIDES} for k in ("seconds", "with_our_start", "parts")}
    return {**out, "faster": fast, "slower": slow, "gap_percent": 100 * gap, "called": gap >= GAP}


def sentence(t, q):
    """The headline. The times stand on their own, and the words about the score need the quality reading."""
    if not t["called"]:
        return None
    fast, slow = t["faster"], t["slower"]
    text = (f"{NAME[fast]} took {t['gap_percent']:.1f} % less time than {NAME[slow]} from starting the process to a saved adapter "
            f"({t['seconds'][fast]:,.0f} s against {t['seconds'][slow]:,.0f} s)")
    if q and q["not_behind"][fast]:
        ahead = q["sides"][f"only_{fast}"] - q["sides"][f"only_{slow}"]
        low, high = q["sides"]["interval"]
        chat = q["gains"][fast]["over_chat"]["difference"]
        text += (f", to an adapter that scored {'higher' if ahead > 0 else f'no more than {F.BAR} points lower'} on these items ({NAME['e4b']} minus {NAME['unsloth']}: "
                 f"{q['sides']['difference']:+.1f} points, 95 % interval {low:+.1f} to {high:+.1f}; {NAME[fast]}'s adapter {chat:+.1f} points over the untrained model in the chat form)")
    return text + "."


def state_words(r):
    """What Unsloth did by itself, as its own counters say. Nothing here is judged."""
    state = P._as_dict(r.get("unsloth_state"))
    kept = [n for step in state.get("layers_kept") or [] for f in step for n in (f if isinstance(f, list) else [f]) if type(n) is int]
    graphs = [P._as_dict(s).get("graphs") for s in state.get("steps") or []]
    first = next((i + 1 for i, g in enumerate(graphs) if g not in (None, "off")), None)
    cache = {k: v for k, v in P._as_dict(state.get("weight_cache")).items() if v}
    return [("rows", "each micro-batch in one row, without padding" if padding(r) == "none" else "padded, because its own check said that rows laid end to end would mix"),
            ("layers kept from checkpointing, of 48", f"{min(kept)} to {max(kept)} in a forward" if kept else "unread"),
            ("its compiled graphs", "unread" if not graphs or None in graphs else f"on from step {first}" if first else "off throughout"),
            ("its cache of decoded weights", ", ".join(f"{k} {v:,}" for k, v in sorted(cache.items())) or "nothing counted"),
            ("forwards done again", str(P._as_dict(r.get("given")).get("again")))]


#: what the check compares: in every kind of module its output and what it passed down, and in the two with adapters their gradients too
COMPARED = {"experts": ("output", "passed_down", "gradient"), "attention": ("output", "passed_down", "gradient"), "norms": ("output", "passed_down"), "router": ("output", "passed_down"), "sums": ("joint",)}
KINDS = {"experts": "the experts", "attention": "attention", "norms": "the norms", "router": "the routers", "sums": "the sums between modules"}


def gap(held, kind, what, i=0):
    """The check's largest distance for one kind of module, or its next one."""
    rows = P._as_dict(P._as_dict(held.get("furthest")).get(kind)).get(what)
    return P._num(P._as_dict(rows[i]).get("relative"), positive=False) if isinstance(rows, list) and len(rows) > i else None


def largest(held, kind):
    """The largest distance of one kind of module over all that was compared. None when one of them is unread."""
    gaps = [gap(held, kind, what) for what in COMPARED[kind]]
    return None if any(g is None or g < 0 for g in gaps) else max(gaps)


def shown_why(held, want):
    """Why the check's own receipt does not show e4b's fast path held against its plain loop, whole."""
    off = [f"{k} is {held.get(k)!r}" for k, v in want.items() if held.get(k) != v]
    fused = P._as_dict(held.get("fused_calls"))
    off += [f"e4b's fused {k} did not run once a layer and micro-batch, or that is unread" for k in ("rotary", "q/k/v", "norms") if type(fused.get(k)) is not int or fused[k] < 48 * 4]
    return off if held else ["no receipt of its modules"]


def held_why(held):
    far = [f"{KINDS[k]}: the largest distance is unread or above {bar}" for k, bar in BARS.items() if (g := largest(held, k)) is None or not g <= bar]
    return shown_why(held, WHOLE) + (far if held else [])


def gradient_words(record, first):
    """What the gradient check read, and what it did not test."""
    held, slices = P._as_dict(first.get("against_plain")), P._as_dict(record.get("slices"))
    untested, whole = (slices.get(k) for k in ("not_exercised", "compared"))
    return ("e4b's first step was held against its own plain loop, one module at a time. The largest distance, as a share of the plain value's size, and its bar: "
            + "; ".join(f"{KINDS[k]} {largest(held, k):.4f} ({bar})" for k, bar in BARS.items())
            + (f". {untested:,} of the {whole:,} adapter matrices of single experts got no token in that step and were not tested. " if type(untested) is int and type(whole) is int else ". How many experts got no token in that step is unread. ")
            + "Unsloth's gradients were checked to be there, finite and not all zero, and not compared with anything.")


def answers(d, side):
    """A side's 32 rows as the common program and its own library answered them. For a test that failed."""
    whole, own = (rows_of(v) or [] for v in (_json(d, f"{side}-calibration-{F.BATCH}"), P._as_dict(_json(d, f"own-{side}")).get("pass")))
    mine, mark = {r["id"]: r for r in own}, {1: "right", 0: "wrong"}

    def cells(r):
        return f"{mark.get(r['ok'])} | `" + repr(r["text"][:300]).replace("`", "'").replace("|", "\\|") + "`" if r else "no answer | "
    return [f"| {r['id']} | {cells(r)} | {cells(mine.get(r['id']))} |" for r in whole]


def table(rows):
    return ["| | e4b | Unsloth |", "|---|---:|---:|"] + [f"| {name} | {a} | {b} |" for name, a, b in rows] + [""]


def report(got, doc, runs):
    t, q, out = got["time"], got["quality"], []
    if q and any(q["mostly_format"].values()):
        out += ["Most of the gain on the raw prompt is the answer's format: the untrained model asked in the chat form already gets " +
                " and ".join(f"{format_words(q['format_share'][s])} of {NAME[s]}'s gain" for s in SIDES if q["mostly_format"][s]) + ".", ""]
    if got["sentence"]:
        out += [got["sentence"], ""]
    elif t:
        out += [f"The two times are within {100 * GAP:.0f} % of each other, so none is called shorter.", ""]
    else:
        out += ["**Not read.** " + " ".join(f"{w[0].upper()}{w[1:]}." for w in got["why"]), ""]
        return "\n".join(out)
    out += [f"One run a side, so the times have no interval. The {100 * GAP:.0f} % is a line for calling a gap one, not a measured spread. The answering program is ours." +
            (" Of the gain over the untrained model on the raw prompt, asking it in the chat form alone gives " +
             " and ".join(f"{format_words(q['format_share'][x])} of {NAME[x]}'s" if q["format_share"][x] is not None else f"{NAME[x]} had none" for x in SIDES) + "." if q else ""), ""]
    out += ["Both sides train on the answers' tokens alone and on that loss alone. Unsloth's trainer adds the router's load-balancing loss of a mixture of experts by default, e4b's loop has "
            "none, and here it is off. The plan lists every argument of Unsloth's trainer that is not its default.", "", got["gradients"], ""]
    s, trained = t["parts"], doc["train"].get("trained")
    out += ["## Time", ""] + table([
        ("**Start of the process to the saved adapter, s**", *(f"**{t['seconds'][x]:,.1f}**" for x in SIDES)),
        *((name, *(f"{s[x][k]:,.1f}" for x in SIDES)) for name, k in (("starting up", "start"), ("loading", "load"), ("the first step", "first_step"), ("the other steps", "other_steps"), ("saving", "save"))),
        ("the matched start values, left out above", *(f"{s[x]['matched_start']:,.1f}" for x in SIDES)),
        ("steps, and trained tokens in all of them", *(f"{runs[x]['steps']}, {trained:,}" if trained else str(runs[x]["steps"]) for x in SIDES)),
        ("positions the model was given, padding included", *(f"{sum(runs[x]['given']['positions']):,}" for x in SIDES)),
        ("peak GPU memory, GB", *(f"{runs[x]['peak_bytes'] / 1e9:.1f}" for x in SIDES))])
    out += ["## Scores", ""]
    if q:
        n, only = q["sides"]["items"], q["sides"]
        out += [q["text"].replace("unsloth", NAME["unsloth"]), ""] + table([
            (f"right, of {n}", *(f"{only[x]:.1f} %" for x in SIDES)), ("right where the other side is wrong", *(only[f"only_{x}"] for x in SIDES)),
            ("over the untrained model, raw prompt, points", *(f"{q['gains'][x]['over_raw']['difference']:+.1f}" for x in SIDES)),
            ("over the untrained model, chat form, points", *(f"{q['gains'][x]['over_chat']['difference']:+.1f}" for x in SIDES)),
            ("of the raw gain, the chat form alone gives", *(format_words(q["format_share"][x]) for x in SIDES))])
        if rest := q["sides"]["without_close"]:
            out += [f"Without the {len(F.CLOSE)} test items that a reader judged close to used questions, e4b minus Unsloth is {rest['difference']:+.1f} points, plus or minus {rest['half_width']:.1f}. "
                    "That decides nothing.", ""]
        out += [LIMITS, ""]
    else:
        out += [("**Unresolved.** " if got["verdict"] == "UNRESOLVED" else "**Not read.** ") + " ".join(f"{w[0].upper()}{w[1:]}." for w in got["why"]), ""]
    if got["loaders"]:
        def number(x, key, how):
            v = got["loaders"][x].get(key)
            return "unread" if P._num(v, positive=False) is None else format(v, how)
        out += ["## The test in each library's own loader", ""] + table([
            ("passes", *("yes" if got["loaders"][x]["passes"] else "no" for x in SIDES)),
            ("seconds to its 32 answers, loading included", *(number(x, "seconds", ",.0f") for x in SIDES)),
            (f"scores of {LOADER_ROWS} that changed between the common program's two passes", *(", ".join(got["loaders"][x]["a"] or []) or "none" if got["loaders"][x]["a"] is not None else "unread" for x in SIDES)),
            ("scores that differ from the library's own answers", *(", ".join(got["loaders"][x]["b"] or []) or "none" if got["loaders"][x]["b"] is not None else "unread" for x in SIDES)),
            ("rows in both lists", *(", ".join(got["loaders"][x]["both"] or []) or "none" if got["loaders"][x]["both"] is not None else "unread" for x in SIDES)),
            ("loss on the 64 calibration rows, own loader", *(number(x, "loss", ".4f") for x in SIDES)),
            ("the same in the common program", *(number(x, "common_loss", ".4f") for x in SIDES))])
        out += ["The losses decide nothing. e4b's own loader here takes the steps of its training. That is not today's one-call path, `load_for_inference`, which holds attention in bf16.", ""]
        for x in SIDES:
            if got["verdict"] == "UNRESOLVED" and not got["loaders"][x]["passes"] and got["answers"][x]:
                out += [f"### {NAME[x]}'s 32 rows, both ways", "", "| row | common program | its answer | own loader | its answer |", "|---|---|---|---|---|", *got["answers"][x], ""]
    out += ["## What Unsloth did by itself", "", "| | |", "|---|---|", *(f"| {k} | {v} |" for k, v in state_words(runs["unsloth"])), ""]
    return "\n".join(out)


def read(d, doc, items):
    runs = {s: _json(d, f"train-{s}") for s in SIDES}
    facts, why = box_why(d)
    why = [*why, *(f"{NAME[s]}: {w}" if w != "no receipt of its training" else f"{NAME[s]} left {w}" for s in SIDES for w in run_why(d, s, runs[s], doc["updates"]["steps"]))]
    why += together_why(runs)
    got = {"verdict": "NOT_READ", "why": why, "box": facts, "time": None, "quality": None, "loaders": None, "sentence": None, "gradients": None, "predictions": dict.fromkeys(("F1", "F2", "F3", "F4"), "untested")}
    if not why:
        def says(ok):
            return "held" if ok else "falsified"
        common = P._as_dict(_json(d, "common"))
        got["time"], got["gradients"] = times(runs), gradient_words(_json(d, "grad_gate-e4b"), _json(d, "gradients-e4b"))
        ran = {s: loader_test(d, doc, s, P._as_dict(runs[s].get("common")).get("sha256")) for s in SIDES}
        got["loaders"] = {s: x for s, (x, _) in ran.items()}
        got["answers"] = {s: answers(d, s) for s in SIDES}
        stated = base_why(runs, common) + [w for s in SIDES for w in adapter_why(s, runs[s], common)] + scored_why(d, doc, items)
        quality, unread = score(d, doc, runs)
        failed = [f"{NAME[s]}'s own loader: {x['why']}" for s, x in got["loaders"].items() if not x["passes"]]
        got["verdict"] = "TIME_ONLY" if stated or unread else "UNRESOLVED" if failed else "READ"
        got["why"] = stated + unread + failed
        got["quality"] = quality if got["verdict"] == "READ" else None
        q = got["quality"]
        got["sentence"] = sentence(got["time"], q)
        got["predictions"] = {"F1": says(all(q["useful"].values())) if q else "untested", "F2": says(q["within_bar"]) if q else "untested",
                              "F3": says(got["time"]["called"] and got["time"]["faster"] == "unsloth"),
                              "F4": says(not failed) if all(r for _, r in ran.values()) else "untested"}
    got["text"] = report(got, doc, runs)
    return got


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder")
    ap.add_argument("--made", required=True, help="what fullpass_set.py build wrote")
    ap.add_argument("--out")
    o = ap.parse_args(argv)
    doc = json.loads((Path(__file__).parent / "fullpass_set.json").read_text())
    P.repin(PINS)
    out = Path(o.out or o.folder)
    try:
        items = dict(json.loads(Path(o.made).read_text())["items"])
    except (OSError, ValueError, KeyError, TypeError):     # a box that stopped before its rows were made, or while they were written, is read as well
        items = {}
    got = read(o.folder, doc, items)
    (out / "reading.json").write_text(json.dumps({k: v for k, v in got.items() if k not in ("text", "answers")}, indent=1) + "\n")
    (out / "READING.md").write_text(got["text"].rstrip("\n") + "\n")
    print(f"FULLPASS_READING {got['verdict']}" + (": " + "; ".join(got["why"]) if got["why"] else ""))


if __name__ == "__main__":
    main()
