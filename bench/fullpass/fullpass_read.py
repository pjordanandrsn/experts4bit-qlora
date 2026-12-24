# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""What a full pass shows (FULLPASS-PREREG.md, *Time*, *Quality* and *What must hold*).

    fullpass_read.py FOLDER [--out FOLDER]        writes reading.json and READING.md

    NOT_READ      a rule of the runs themselves broke, so neither times nor scores are read
    TIME_ONLY     the times stand. The base weights, an adapter or a pass is not as registered, so the scores are not read
    UNRESOLVED    the times stand. A side failed the test in its own loader, so the scores are not read
    READ          both are read
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.fullpass import fullpass_set as F  # noqa: E402
from bench.fullpass.fullpass_answer import LOADER_ROWS, SMALL, loader_rule  # noqa: E402
from bench.tc1 import pos85 as P  # noqa: E402

SIDES = ("e4b", "unsloth")
NAME = {"e4b": "e4b", "unsloth": "Unsloth"}
GAP = 0.05                                                 # of the slower side's time
LOADER_SECONDS = 600
BASE_WEIGHTS = 48 * (2 * 128 + 4 + 1 + 4) + 3               # a layer's experts (two each), attention, router and norms; then embedding, head and last norm
PARTS = ("start", "load", "matched_start", "first_step", "other_steps", "save")
OURS = ("matched_start",)
RUNS = "fullpass"                                          # the box writes our receipts there, beside amendment 85's own records
OUR_HOOKS = (*P.OUR_MODULES, "bench.", "fullpass")
box_why = P.box_why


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
        return ([] if loop.get("loop") == "plain" else [f"e4b trained in {loop.get('loop')!r}, not in the plain loop"]) + (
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
    if r.get("other_optimizer_steps") != 0:
        why.append(f"{r.get('other_optimizer_steps')} steps of another optimizer")
    if start.get("complete") is not True or start.get("b_nonzero") != [] or not r.get("start_sha_as_bf16"):
        why.append("the matched start values are incomplete or unread")
    if P._as_dict(_json(d, f"files-{side}")).get("holds") is not True:
        why.append("its files were not all in memory at the start, or that is unread")
    if seconds(r) is None:
        why.append("the clock's parts are missing or don't add up")
    clock = clock_verdict(d, side, r)
    if clock.get("verdict") != "PASS":
        why.append(f"card {clock.get('verdict')}: {clock.get('why')}")
    return why + env_why(r.get("env")) + precision_why(r) + own_way_why(r)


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
    if not made.get("sha256") or (held.get("sha256"), held.get("n_slots"), held.get("types")) != (made["sha256"], made.get("n_slots"), [P.FP32]):
        why.append(f"the common program did not hold {NAME[side]}'s whole adapter in fp32")
    return why


def loader_test(d, side, sha):
    """(result, whether it ran). The rule itself is ``fullpass_answer.loader_rule``."""
    whole, small, own = (_json(d, n) for n in (f"{side}-calibration-{F.BATCH}", f"{side}-calibration-{SMALL}", f"own-{side}"))
    out = {"a": None, "b": None, "both": None, "passes": False, "seconds": (own or {}).get("seconds"), "loaded_differs": P._as_dict((own or {}).get("loaded")).get("differs", "unread"),
           "loss": P._as_dict((own or {}).get("loss")).get("loss")}
    if whole is None or small is None or own is None:
        return {**out, "why": "it did not answer, or the common program did not"}, False
    if {whole.get("adapter"), small.get("adapter")} != {sha} or (whole.get("batch"), small.get("batch")) != (F.BATCH, SMALL):
        return {**out, "why": "the common program answered with another adapter or in other batches"}, False
    if own.get("error") or own.get("pass") is None:
        return {**out, "why": f"it gave no answers: {own.get('error')}"}, True
    if (P._num(own.get("seconds")) or LOADER_SECONDS + 1) > LOADER_SECONDS:
        return {**out, "why": f"it took {own.get('seconds')} s, more than the 10 minutes"}, True
    return {**out, **loader_rule(whole, small, own["pass"])}, True


def score(d, doc, runs):
    """(quality or None, reasons)."""
    passes = {n: _json(d, n) for n in ("e4b-held", "unsloth-held", "untrained-held", "untrained-untrained_also")}
    if missing := [n for n, p in passes.items() if p is None]:
        return None, [f"no pass {', '.join(missing)}: the box stopped before {P._as_dict(_json(d, 'common')).get('stopped') or 'it was written'}"]
    try:
        return F.reading(*passes.values(), doc, {s: runs[s]["common"]["sha256"] for s in SIDES}), []
    except F.Refused as e:
        return None, [str(e)]


# ---- in words --------------------------------------------------------------------------------------------------------------------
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
    out += [f"One run a side, so the times have no interval. The {100 * GAP:.0f} % is a line for calling a gap one, not a measured spread. The answering program is ours.", ""]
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
    else:
        out += [("**Unresolved.** " if got["verdict"] == "UNRESOLVED" else "**Not read.** ") + " ".join(f"{w[0].upper()}{w[1:]}." for w in got["why"]), ""]
    if got["loaders"]:
        out += ["## The test in each library's own loader", ""] + table([
            ("passes", *("yes" if got["loaders"][x]["passes"] else "no" for x in SIDES)),
            (f"scores of {LOADER_ROWS} that changed between the common program's two passes", *(", ".join(got["loaders"][x]["a"] or []) or "none" if got["loaders"][x]["a"] is not None else "unread" for x in SIDES)),
            ("scores that differ from the library's own answers", *(", ".join(got["loaders"][x]["b"] or []) or "none" if got["loaders"][x]["b"] is not None else "unread" for x in SIDES))])
    return "\n".join(out)


def read(d, doc):
    runs = {s: _json(d, f"train-{s}") for s in SIDES}
    facts, why = box_why(d)
    why = [*why, *(f"{NAME[s]}: {w}" if w != "no receipt of its training" else f"{NAME[s]} left {w}" for s in SIDES for w in run_why(d, s, runs[s], doc["updates"]["steps"]))]
    if not why and runs["e4b"]["start_sha_as_bf16"] != runs["unsloth"]["start_sha_as_bf16"]:
        why = ["the two sides did not start from the same adapter values"]
    got = {"verdict": "NOT_READ", "why": why, "box": facts, "time": None, "quality": None, "loaders": None, "sentence": None, "predictions": dict.fromkeys(("F1", "F2", "F3", "F4"), "untested")}
    if not why:
        def says(ok):
            return "held" if ok else "falsified"
        common = P._as_dict(_json(d, "common"))
        got["time"] = times(runs)
        ran = {s: loader_test(d, s, P._as_dict(runs[s].get("common")).get("sha256")) for s in SIDES}
        got["loaders"] = {s: x for s, (x, _) in ran.items()}
        stated = base_why(runs, common) + [w for s in SIDES for w in adapter_why(s, runs[s], common)]
        quality, unread = (None, []) if stated else score(d, doc, runs)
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
    ap.add_argument("--out")
    o = ap.parse_args(argv)
    doc = json.loads((Path(__file__).parent / "fullpass_set.json").read_text())
    got, out = read(o.folder, doc), Path(o.out or o.folder)
    (out / "reading.json").write_text(json.dumps({k: v for k, v in got.items() if k != "text"}, indent=1) + "\n")
    (out / "READING.md").write_text(got["text"].rstrip("\n") + "\n")
    print(f"FULLPASS_READING {got['verdict']}" + (": " + "; ".join(got["why"]) if got["why"] else ""))


if __name__ == "__main__":
    main()
