# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""HSR's verdict from the evidence directories of its boxes, in the order they ran. Standard library only; every gate fails
closed. Records and answers are written by SAPI's code, so a directory carries its schema."""

import argparse
import hashlib
import json
import math
import re
import sqlite3
from pathlib import Path
from statistics import median, stdev, variance

from bench.nmoe import nmoe_reduce as nmoe
from bench.sapi import sapi_reduce as base
from bench.sapi.sapi_data import score_sql
from bench.sapi.sapi_reduce import number, read, require

SCHEMA, SEEDS, MODELS = base.SCHEMA, (11, 12, 13, 14, 15), ("whole", "cut")
EXPERTS, MODULES = {"whole": 256, "cut": 128}, base.MODULES
TRAINABLE = {"whole": 115_773_440, "cut": 58_101_760}
N_TEST, UNTRAINED, BATCH = 2304, 800, 48        # test items; how many of them the untrained models answer; prompts a batch
CARD, CARD_BYTES = "NVIDIA GeForce RTX 5090", (31e9, 36e9)

MARGIN, LOSS_MARGIN = 0.045, 0.015              # share of right answers; nats
T8, T4 = 1.8595, 2.1318                         # one-sided 95 % of Student's t: 2 x (5 - 1) and 5 - 1 degrees of freedom
LEARNED = 0.25                                  # nats every run's loss has to fall
WARM, WINDOW, FACTOR, IN_A_ROW, MAX_BROKEN = 20, 50, 10, 5, 1
MIN_SPEED = 1.10                                # training tokens per second, cut over whole
CAP_BYTES = 45 * 2**29                          # 22.5 GiB, RCT's: what a 24 GB card is taken to leave the allocator
SEGMENT, ROOM = 20 * 2**20, 4 * 2**30           # one more segment may be mapped; the card must have had this much more than the cap
SAVED, SAVED_RESERVED = 8.3e9, 7.0e9            # bytes
RESERVE, FIRST_S, SLOWER = 300, 5400, 1.05      # seconds, seconds for the first run pair, allowance on the measured one

SQLITE, BUILT_WITH = "3.54.1", {"ENABLE_MATH_FUNCTIONS", "ENABLE_PERCENTILE"}   # what the test items were frozen with: its scores count
IDS = Path(__file__).with_name("hsr_ids.json")
PINS = {"tree": "c161040fff18edcb67432476d5b610216771c160",
        "package_sha256": "77fe0f1a9e1eef6a4ee3ac91e022752742b65d5ad898818d81759f7e0bdada3f",
        "kernel": base.PINS["kernel"], "versions": base.PINS["versions"]}
SNAPSHOTS = {"whole": {"revision": base.PINS["revision"], "config_sha256": base.PINS["config_sha256"]},
             "cut": {"revision": "d897617a6431c5c8fca70fd646cb14f7632162e8",
                     "config_sha256": "ff4aec4bf7c997922191e31618d29149d4bec20d1646ee8d126500286dfa67cc"}}
DECIDE = ("learning", "stability", "speed", "memory")                           # with the score; the loss is only published
FAULTS = nmoe.FAULTS


def frozen():
    return json.loads(IDS.read_text())


def ids_sha():
    return hashlib.sha256(IDS.read_bytes()).hexdigest()


def settings(seed):
    """SAPI's SQL recipe with another seed."""
    return dict(base.settings("sql"), SEED=str(seed))


def order(seed):
    """The two models of a pair: whole first for the first, third and fifth seed."""
    return MODELS if SEEDS.index(seed) % 2 == 0 else MODELS[::-1]


def rows_of(seed):
    """The digests a run of this seed has to record, by the trainer's names for the two splits."""
    n, val, want = int(settings(seed)["N_TRAIN"]), 64, frozen()["rows"]
    return {f"train[:{n}]": {"rows": n, "sha256": want["train"][str(seed)]}, f"train[{n}:{n + val}]": {"rows": val, "sha256": want["val"]}}


# ---- the lines of the verdict -----------------------------------------------------------------------------------------
def bound(gap, item_var, n, whole, cut):
    """A mean gap over items and seeds with its one-sided 95 % bounds. The error counts the items and, within each model, the
    spread between seeds. Differences that a seed's row order causes in both models are left in it, which widens the bound."""
    se = math.sqrt(item_var / n + (variance(whole) + variance(cut)) / len(whole))
    return {"gap": gap, "se": se, "low": gap - T8 * se, "high": gap + T8 * se}


def against(whole, cut, sign=1):
    """``bound`` of two tables, one row of item values per seed. ``sign`` 1 where a higher value is better."""
    n, s = len(whole[0]), len(whole)
    d = [sign * sum(w[i] - c[i] for w, c in zip(whole, cut)) / s for i in range(n)]
    return bound(math.fsum(d) / n, variance(d), n, [math.fsum(w) / n for w in whole], [math.fsum(c) / n for c in cut])


def number_or_not(x):
    """A number of zero or more, or what the recorder writes for one that is not finite. ``None`` is neither."""
    return number(x, 0) or x in ("nan", "inf")


def score_line(b):
    return dict(b, read="WITHIN" if b["high"] <= MARGIN else "WORSE" if b["low"] >= MARGIN else "UNRESOLVED")


def runs_away(norms):
    """The steps where the gradient norm starts to stay above ``FACTOR`` times the median of the ``WINDOW`` steps before it for
    ``IN_A_ROW`` steps. A norm that is not a number counts as above."""
    v = [float(x) for x in norms]
    v = [math.inf if math.isnan(x) else x for x in v]
    out, streak = [], 0
    for i in range(WARM, len(v)):
        streak = streak + 1 if v[i] > FACTOR * median(v[max(0, i - WINDOW):i]) or math.isinf(v[i]) else 0
        if streak == IN_A_ROW:
            out.append(i + 2 - IN_A_ROW)
    return out


def speed_line(pairs):
    """Non-padding training tokens per second after the warm-up, cut over whole, seed by seed. Both saw the same tokens."""
    logs = [math.log(p["cut"]["tokens_s"] / p["whole"]["tokens_s"]) for p in pairs]
    mean = sum(logs) / len(logs)
    low = math.exp(mean - T4 * stdev(logs) / math.sqrt(len(logs)))
    return {"ratio": math.exp(mean), "low": low, "seeds": [math.exp(x) for x in logs], "ok": low > MIN_SPEED and min(logs) >= 0}


def memory_line(pairs):
    worst = max(p["cut"]["memory"]["reserved"] + p["cut"]["memory"]["outside"] for p in pairs)
    less = {k: min(p["whole"]["memory"][k] - p["cut"]["memory"][k] for p in pairs) for k in ("allocated", "reserved")}
    return {"worst_cut": worst, "saved": less["allocated"], "saved_reserved": less["reserved"],
            "ok": worst <= CAP_BYTES and less["allocated"] >= SAVED and less["reserved"] >= SAVED_RESERVED}


# ---- evidence ---------------------------------------------------------------------------------------------------------
def launched(out):
    """The commit, stack, both models, card, rows and memory cap one box recorded before any training, against the pins."""
    doc = read(out / "launch.json")
    require(all(doc.get(k) == v for k, v in dict(PINS, snapshots=SNAPSHOTS, ids_sha256=ids_sha()).items()), "launch: a pin differs")
    require(re.fullmatch(r"[0-9a-f]{40}", str(doc.get("head"))) and doc.get("gpu") == CARD and type(doc.get("gpu_bytes")) is int
            and CARD_BYTES[0] < doc["gpu_bytes"] < CARD_BYTES[1], "launch: head or card")
    require(doc.get("rows") == {str(s): rows_of(s) for s in SEEDS} and doc.get("first") in SEEDS, "launch: not the registered rows")
    require(doc.get("cap") == {"bytes": CAP_BYTES, "allowed_below": True, "refused_above": True, "lifted": True}, "launch: the memory cap")
    require(isinstance(doc.get("sqlite"), str), "launch: which SQLite")
    return {k: doc[k] for k in ("head", "main", "gpu", "gpu_bytes", "first", "sqlite")}


def memory(doc, capped, name):
    m = doc.get("memory")
    require(isinstance(m, dict) and all(type(m.get(k)) is int and m[k] > 0 for k in ("allocated", "reserved", "card"))
            and type(m.get("outside")) is int and m["outside"] >= 0 and m["allocated"] <= m["reserved"], f"{name}: memory")
    if capped:
        require(m.get("cap") == CAP_BYTES and m["reserved"] <= CAP_BYTES + SEGMENT and m["card"] - m["outside"] >= CAP_BYTES + ROOM,
                f"{name}: not under the cap")
    else:
        require(m.get("cap") is None, f"{name}: capped where it should not be")
    return m


def trained(out, model, seed):
    from bench.lin.lin_reduce import fused_path_problems

    who = f"{model}-{seed}"
    doc = read(out / f"train-{who}.json")
    require(doc.get("who") == who and doc.get("settings") == settings(seed) and doc.get("rows") == rows_of(seed), f"{who}: settings or rows")
    path = doc.get("path")
    require(isinstance(path, dict) and not fused_path_problems(path) and path.get("oom_backoffs") == 0
            and path.get("expert_modules") == MODULES and path.get("trainable_params") == TRAINABLE[model], f"{who}: path")
    require(doc.get("experts") == doc.get("router_rows") == [EXPERTS[model]] * MODULES
            and doc.get("expert_bytes") == nmoe.expert_bytes(EXPERTS[model]), f"{who}: not that model")
    steps, curve = doc.get("steps"), doc.get("validation")
    require(isinstance(steps, list) and [s["step"] for s in steps] == list(range(1, base.STEPS + 1)), f"{who}: steps")
    require(all(number(s["wall_s"], 0) and number(s["probe_s"], 0) and s["probe_s"] < s["wall_s"] and type(s["tokens"]) is int
                and s["tokens"] > 0 and s["max_norm"] == 1.0 and number_or_not(s["loss"]) and number_or_not(s["grad_norm"]) for s in steps),
            f"{who}: step record")
    require(isinstance(curve, dict) and set(curve) == {str(k) for k in range(base.EVAL_EVERY, base.STEPS + 1, base.EVAL_EVERY)}
            and all(number(v, 0) for v in curve.values()) and number(doc.get("untrained_validation"), 0), f"{who}: validation")
    best = min(curve, key=lambda k: (curve[k], int(k)))
    require(doc.get("selected_step") == int(best) and number(doc.get("reload_validation"))
            and abs(doc["reload_validation"] - curve[best]) <= 1e-4, f"{who}: selected step")
    load = doc.get("load")
    require(re.fullmatch(r"[0-9a-f]{64}", str(doc.get("adapter_sha256"))) and number(doc.get("train_s"), 0) and isinstance(load, dict)
            and set(load) == {"seconds", "allocated", "reserved"} and all(number(x, 0) for x in load.values()), f"{who}: adapter, clock or load")
    late = steps[WARM:]
    return {"tokens_s": sum(s["tokens"] for s in late) / math.fsum(s["wall_s"] - s["probe_s"] for s in late),
            "tokens": [s["tokens"] for s in steps], "away": runs_away([s["grad_norm"] for s in steps]),
            "finite": all(number(s["loss"], 0) for s in steps), "memory": memory(doc, model == "cut", who), "adapter_sha256": doc["adapter_sha256"],
            **{k: doc[k] for k in ("selected_step", "untrained_validation", "validation", "train_s", "load")}}


def answers(out, who, ids):
    return base.a_pass(out, who, who, "sql", "raw", BATCH, ids)


def right(rows, items):
    """(right or wrong for every answer, how many the box had scored the other way). With the test items every answer is scored again here."""
    told = [r["ok"] for r in rows]
    ok = told if items is None else [score_sql(items[r["id"]], r["text"])[0] for r in rows]
    return ok, sum(a != b for a, b in zip(ok, told))


def losses(out, who, ids, value=number_or_not):
    doc = read(out / f"loss-{who}.json")
    require(doc.get("who") == who and doc.get("ids_sha256") == ids_sha() and isinstance(doc.get("rows"), list) and len(doc["rows"]) == len(ids)
            and all(map(value, doc["rows"])), f"{who}: losses")
    return [float(x) for x in doc["rows"]]


def files(seed):
    names = [f"{m}-{seed}" for m in MODELS]
    made = {f"train-{w}.json" for w in names} | {f"loss-{w}.json" for w in names} | {f"passes/{w}.json" for w in names} | {f"pair-{seed}.json"}
    if seed == SEEDS[0]:
        made |= {f"{k}{m}-untrained.json" for m in MODELS for k in ("loss-", "passes/")}
    return made


def a_pair(out, seed, ids, items=None):
    pair, clock = {}, read(out / f"pair-{seed}.json")
    require(clock.get("seed") == seed and clock.get("order") == list(order(seed)) and number(clock.get("wall_s"), 1)
            and number(clock.get("untrained_s"), 0) and clock["untrained_s"] < clock["wall_s"], f"pair {seed}: order or clock")
    for m in MODELS:
        who = f"{m}-{seed}"
        ok, moved = right(answers(out, who, ids)["rows"], items)
        pair[m] = dict(trained(out, m, seed), ok=ok, moved=moved, loss=losses(out, who, ids))
        if seed == SEEDS[0]:
            free = f"{m}-untrained"
            ok, moved = right(answers(out, free, ids[:UNTRAINED])["rows"], items)
            pair[m].update(untrained_ok=ok, moved=pair[m]["moved"] + moved, untrained_loss=losses(out, free, ids, lambda x: number(x, 0)))                       # every loss is measured against these
    require(pair["whole"]["tokens"] == pair["cut"]["tokens"], f"pair {seed}: the models saw different tokens")
    return pair


def need_s(walls, left):
    """Seconds that have to be left to go on: an allowance for a box's first pair; after it, all ``left`` pairs at its speed, so that a
    slow box stops early; after that, one pair at the slowest speed so far."""
    return FIRST_S if not walls else SLOWER * max(walls) * (left if len(walls) == 1 else 1)


def a_box(out, ids, items=None):
    """One box: its launch record, the complete pairs it made, and why it stopped before the last one, if it did."""
    doc, pairs, there = {"launch": launched(out)}, {}, {p.relative_to(out).as_posix() for p in out.rglob("*.json")} - {"verdict.json", "launch.json"}
    todo, walls = SEEDS[SEEDS.index(doc["launch"]["first"]):], []
    for seed in todo:
        if not files(seed) <= there:
            break
        pairs[seed] = a_pair(out, seed, ids, items)
        clock = read(out / f"pair-{seed}.json")
        walls.append(clock["wall_s"] - clock["untrained_s"])
        there -= files(seed)
    rest = todo[len(pairs):]
    if "stop.json" in there:
        stop = read(out / "stop.json")
        there -= {"stop.json"}
        require(rest and stop.get("seed") == rest[0] and stop.get("reason") in ("time", "nofit", "failed"), "stop: record")
        if stop["reason"] == "time":
            stop["need_s"] = need_s(walls, len(rest))
            require(not there and number(stop.get("left_s")) and stop["left_s"] < stop["need_s"], "stop: it does not follow from the evidence")
        else:
            require(stop.get("model") in MODELS, "stop: which model")
        if stop["reason"] == "nofit":
            require(isinstance(stop.get("said"), str) and stop["said"] and stop.get("during") in ("training", "test"), "stop: what did not fit")
            memory(stop, stop["model"] == "cut" and stop["during"] == "training", "stop")
        if stop["reason"] == "failed":
            require(type(stop.get("code")) is int and stop["code"], "stop: a process that did not fail")
        doc["stop"] = stop
    require(there <= (files(rest[0]) if rest else set()), "evidence that does not belong to this run")
    if there:
        doc["void_pair"] = rest[0]                      # begun and not finished: not read, whatever is in it
    return doc, pairs


def lines(pairs):
    """Every line of the verdict from five complete pairs."""
    both = {m: [p[m] for p in pairs.values()] for m in MODELS}
    ok, loss = ([[r[k] for r in both[m]] for m in MODELS] for k in ("ok", "loss"))
    first, finite = pairs[SEEDS[0]], all(math.isfinite(x) for m in loss for run in m for x in run)
    fell = {m: [math.fsum(first[m]["untrained_loss"]) / N_TEST - math.fsum(r["loss"]) / N_TEST for r in both[m]] for m in MODELS}
    gone = {m: [s for s, r in zip(pairs, both[m]) if r["away"] or not r["finite"]] for m in MODELS}
    lost = against(*loss, sign=-1) if finite else {"gap": None, "high": None}
    doc = {"score": score_line(against(*ok)), "loss": dict(lost, within=finite and lost["high"] <= LOSS_MARGIN, higher=finite and lost["low"] > 0,
                                                                  lower=finite and lost["high"] < 0),
           "learning": {"fell": fell, "ok": all(x >= LEARNED for v in fell.values() for x in v)},
           "stability": {"broke_down": gone, "ok": len(gone["cut"]) <= MAX_BROKEN},
           "speed": speed_line(list(pairs.values())), "memory": memory_line(list(pairs.values()))}
    return doc


def verdict(doc):
    """PASS only with every line but the loss, which is published and does not decide."""
    if doc["score"]["read"] != "WITHIN":
        return doc["score"]["read"]
    return "PASS" if all(doc[k]["ok"] for k in DECIDE) else "WITHIN_BUT"


def sentence(doc):
    """The result as it has to be stated: the score with both bounds, every line that failed and the breakdowns together, the loss beside them."""
    s, gone, n = doc["score"], doc["stability"]["broke_down"], len(SEEDS)
    lost, side = doc["loss"]["gap"], lambda x: f"{abs(100 * x):.1f} points {'below' if x >= 0 else 'above'}"
    margin = {"WITHIN": "within the margin of", "WORSE": "worse than the margin of", "UNRESOLVED": "not settled against the margin of"}[s["read"]]
    failed = [k for k in DECIDE if not doc[k]["ok"]]
    return (f"The cut scored {side(s['gap'])} the whole model (one-sided 95 % bounds: {side(s['low'])} and {side(s['high'])}), {margin} "
            f"{100 * MARGIN:.1f} points, {'failed on ' + ' and '.join(failed) + ', ' if failed else ''}and the gradients "
            f"of {len(gone['cut'])} of {n} cut runs and {len(gone['whole'])} of {n} whole-model runs broke down in training. "
            + (f"Its loss on the test answers was {abs(lost):.4f} nats {'higher' if lost >= 0 else 'lower'}, "
               f"{'more than chance explains' if doc['loss']['higher'] or doc['loss']['lower'] else 'which chance could explain'}." if lost is not None else "Its loss on the test answers is not a number."))


def frozen_sqlite():
    built = {r[0] for r in sqlite3.connect(":memory:").execute("PRAGMA compile_options")}
    return sqlite3.sqlite_version == SQLITE and BUILT_WITH <= built


def reduce(outs, items=None):
    """``items`` (id -> test item): score every answer again here, under the SQLite the items were frozen with. That is the lane's score;
    without them the boxes' own is read."""
    ids, pairs, boxes, seen = frozen()["test"]["ids"], {}, [], []
    require(len(ids) == N_TEST, "ids")
    require(items is None or (set(ids) == set(items) and frozen_sqlite()), f"scoring again needs every item and SQLite {SQLITE}, not {sqlite3.sqlite_version}")
    for out in outs:
        box, new = a_box(Path(out), ids, items)
        require(not any(b.get("stop", {}).get("reason") in ("nofit", "failed") for b in boxes), "a box after a run that did not fit or failed")
        if boxes:                                       # a later box goes on with the first pair that is missing, and repeats none
            require(box["launch"]["head"] == boxes[0]["launch"]["head"], "another commit than the first box's")
            require([box["launch"]["first"]] == [s for s in SEEDS if s >= boxes[0]["launch"]["first"] and s not in pairs][:1], "not the next pair")
        boxes.append(box)
        pairs.update(new)
    require(boxes, "no evidence")
    for p in pairs.values():
        seen += [p[m]["adapter_sha256"] for m in MODELS]
    require(len(set(seen)) == len(seen), "two runs left the same adapter")
    doc = {"schema": SCHEMA, "boxes": boxes, "pairs": {str(s): {m: {
        "right": sum(p[m]["ok"]), "loss": math.fsum(p[m]["loss"]) / N_TEST,
        **{k: p[m][k] for k in ("tokens_s", "away", "finite", "memory", "selected_step", "untrained_validation", "validation", "train_s", "load")}}
        for m in MODELS} for s, p in pairs.items()}}
    doc["scored_by"] = "the boxes" if items is None else {"sqlite": SQLITE, "moved": sum(p[m]["moved"] for p in pairs.values() for m in MODELS)}
    if SEEDS[0] in pairs:
        doc["untrained"] = {m: {"right": sum(pairs[SEEDS[0]][m]["untrained_ok"]), "of": UNTRAINED,
                                "loss": math.fsum(pairs[SEEDS[0]][m]["untrained_loss"]) / N_TEST} for m in MODELS}
    if boxes[-1].get("stop", {}).get("reason") == "nofit":
        return dict(doc, verdict="NO_FIT")
    if len(pairs) < len(SEEDS):
        return dict(doc, verdict="INCOMPLETE")
    doc["lines"] = lines(pairs)
    loss = {m: [math.fsum(p[m]["loss"]) / N_TEST for p in pairs.values()] for m in MODELS}                      # measured here for the first time
    doc["spread"] = {m: {"points": 100 * stdev(sum(p[m]["ok"]) / N_TEST for p in pairs.values()),
                         "nats": stdev(loss[m]) if all(map(math.isfinite, loss[m])) else None} for m in MODELS}
    return dict(doc, verdict=verdict(doc["lines"]), sentence=sentence(doc["lines"]))


def reduce_dirs(outs, items=None):
    try:
        return reduce([Path(o) for o in outs], items)
    except FAULTS as e:
        return {"schema": SCHEMA, "verdict": "VOID", "why": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path, nargs="+", help="one directory per box, in the order they ran")
    p.add_argument("--data", type=Path, help="folder with SAPI's two SQL files: score every answer again under the frozen SQLite (the published verdict)")
    a, items = p.parse_args(), None
    if a.data:
        from bench.hsr.hsr_select import build

        items = {it["id"]: it for it in build(a.data)["test"]}
    print(json.dumps(reduce_dirs(a.evidence, items), indent=1, sort_keys=True))
