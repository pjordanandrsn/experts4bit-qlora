# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""SAPI's verdict from its evidence directory. Standard library only; every gate fails closed."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

SCHEMA = "sapi/1"
TASKS, FORMS, PROCESSES = ("sql", "api"), ("raw", "chat"), ("sql", "api", "stack")
GOOD = {"sql": "rows", "api": "calls"}        # why a completion was scored, when it could be
N_TEST, BATCH, CAP = 800, 128, 320
STEPS, EVAL_EVERY = 200, 50
REPEAT, REPEAT_BATCH, PROBES = 64, 32, 4
MODULES = 40                                # MoE layers of the model
RESERVE = 600
NEED = {"sql": 2700, "api": 1400, "stack": 300}
MAX_BASE, MIN_GAIN, MAX_PASS_S, MAX_FLIPS = 0.85, 0.05, 640.0, 0.05
STACK_BAR, CONTROL_FACTOR = 0.05, 3.0
# What is still to be paid for, in seconds: 200 steps with their evaluations, a model load, and the decode steps one
# specialist needs for both tests (1.25 times the steps of reference-length answers in batches of 128).
TRAIN_S, LOAD_S, SPECIALIST_STEPS = 950, 150, 2400

PINS = {
    "main": "99e470bf7cbd5f3462516efa9c3db7183d432d5b",
    "tree": "87e5276ec7ffb9d8f241eb9e57790b7ff9634659",
    "package_sha256": "1afe49a000548cdf0349b7b87d90cc1fe86fa28821643ad78b5604c00a090ac7",
    "kernel": "5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d",
    "revision": "995ad96eacd98c81ed38be0c5b274b04031597b0",
    "config_sha256": "93a4693fa9d8392fbfccd4b3c9873f4bfdcb14fdede978b123d07d19675efe99",
    "versions": {"torch": "2.8.0+cu128", "triton": "3.4.0", "transformers": "5.18.0", "bitsandbytes": "0.50.2",
                 "datasets": "5.2.0"},
}


class Void(ValueError):
    pass


def require(ok, why):
    if not ok:
        raise Void(why)


def settings(process):
    r = 4 if process == "stack" else 2
    return {"SEED": "3", "R": str(r), "ALPHA": str(2 * r), "LR": "2e-4", "STEPS": str(STEPS),
            "EVAL_EVERY": str(EVAL_EVERY),
            "SEQ": "1024", "N_TRAIN": "3000" if process == "api" else "8000", "TOKEN_BUDGET": "2048", "GRAD_ACCUM": "4",
            "FAST_TRAIN": "1", "DO_GEN": "0", "E4B_ABSMAX_DQ": "1"}


def batches(n, batch):
    return -(-n // batch)


def need_s(stage, base, first=None):
    """Seconds needed from here to the end, at the slowest seconds per decode step of the ``base`` passes so far.
    ``stage``: 'trained' just before the first specialist trains, 'api' before the API process starts (``first`` is then the
    first specialist's (training seconds, decode steps), used where it is above the plan), or the number of base passes
    still to run, priced at the most decode steps per batch seen so far."""
    rate = max(p["wall_s"] / p["steps"] for p in base)
    train, steps = (max(x) for x in zip((TRAIN_S, SPECIALIST_STEPS), first or (0, 0)))
    one = train + steps * rate
    rest = {"api": LOAD_S + one + NEED["stack"]}
    rest["trained"] = one + rest["api"]
    if stage in rest:
        return rest[stage]
    repeats = 2 * batches(REPEAT, REPEAT_BATCH)
    n = batches(N_TEST, BATCH)
    return rest["trained"] + (stage * n + repeats) * max(p["steps"] for p in base) / n * rate


def number(x, low=None):
    return type(x) in (int, float) and math.isfinite(x) and (low is None or x >= low)


def frozen_ids():
    doc = json.loads(Path(__file__).with_name("sapi_ids.json").read_text(encoding="utf-8"))
    return {t: doc["items"][t]["test"]["ids"] for t in TASKS}


def launched(out):
    """The commit, stack, model and card the run recorded about itself, against the registered pins."""
    doc = read(out / "launch.json")
    require(all(doc.get(k) == v for k, v in PINS.items()), "launch: a pin differs")
    ids = hashlib.sha256(Path(__file__).with_name("sapi_ids.json").read_bytes()).hexdigest()
    require(doc.get("ids_sha256") == ids and re.fullmatch(r"[0-9a-f]{40}", str(doc.get("head"))), "launch: ids or head")
    require(str(doc.get("gpu")).startswith("NVIDIA H100"), "launch: card")
    return {k: doc[k] for k in ("head", "gpu")}


def share(doc):
    return sum(r["ok"] for r in doc["rows"]) / len(doc["rows"])


def headroom(base):
    """True when both prompt forms of the untrained model are at or below the bar on both tasks."""
    return all(base[f, t] <= MAX_BASE for f in FORMS for t in TASKS)


def flip_share(repeats, first):
    """Share of repeated items whose score differs from the first pass over the same items."""
    pairs = [(x, y) for t in TASKS for x, y in zip(repeats[t]["rows"], first[t]["rows"])]
    return sum(x["ok"] != y["ok"] for x, y in pairs) / len(pairs)


def read(path):
    require(path.is_file() and not path.is_symlink(), f"missing {path.name}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(doc, dict) and doc.get("schema") == SCHEMA, f"{path.name}: not SAPI evidence")
    return doc


def a_pass(out, name, model, task, form, batch, ids):
    doc = read(out / "passes" / f"{name}.json")
    want = dict(model=model, task=task, form=form, batch=batch, cap=CAP)
    require(all(doc.get(k) == v for k, v in want.items()), f"{name}: wrong pass")
    rows = doc.get("rows")
    require(isinstance(rows, list) and all(isinstance(r, dict) for r in rows), f"{name}: rows")
    require([r.get("id") for r in rows] == ids, f"{name}: not the frozen items")
    for r in rows:
        require(type(r.get("ok")) is int and r["ok"] in (0, 1) and isinstance(r.get("text"), str), f"{name}: score")
        require(r.get("why") == GOOD[task] or (r["ok"] == 0 and isinstance(r.get("why"), str)), f"{name}: reason")
        require(type(r.get("tokens")) is int and 0 <= r["tokens"] <= CAP, f"{name}: tokens")
    n = batches(len(ids), batch)
    least = sum(sorted((r["tokens"] for r in rows), reverse=True)[::batch])     # however the rows were batched
    require(type(doc.get("steps")) is int and max(n, least) <= doc["steps"] <= n * CAP, f"{name}: decode steps")
    require(number(doc.get("wall_s")) and 1e-4 * doc["steps"] < doc["wall_s"] < 1e5, f"{name}: wall")
    return doc


def trained(out, task):
    from bench.lin.lin_reduce import fused_path_problems

    doc = read(out / f"train-{task}.json")
    require(doc.get("task") == task and doc.get("settings") == settings(task), f"train {task}: settings")
    path = doc.get("path")
    require(isinstance(path, dict) and not fused_path_problems(path) and path.get("oom_backoffs") == 0
            and path.get("expert_modules") == MODULES, f"train {task}: path")
    steps = doc.get("steps")
    require(isinstance(steps, list) and [s["step"] for s in steps] == list(range(1, STEPS + 1)), f"train {task}: steps")
    require(all(number(s["loss"], 0) for s in steps), f"train {task}: loss")
    curve = doc.get("validation")
    require(isinstance(curve, dict) and set(curve) == {str(k) for k in range(EVAL_EVERY, STEPS + 1, EVAL_EVERY)}
            and all(number(v, 0) for v in curve.values()), f"train {task}: validation")
    best = min(curve, key=lambda k: (curve[k], int(k)))
    require(type(doc.get("selected_step")) is int and doc["selected_step"] == int(best), f"train {task}: selected step")
    require(number(doc.get("reload_validation")) and abs(doc["reload_validation"] - curve[best]) <= 1e-4, f"train {task}: reload")
    require(re.fullmatch(r"[0-9a-f]{64}", str(doc.get("adapter_sha256"))), f"train {task}: adapter")
    require(number(doc.get("peak_bytes"), 1) and number(doc.get("train_s"), 0), f"train {task}: cost")
    return doc


def paired(a, b):
    """Mean of a - b over the same items, with its standard error."""
    d = [x["ok"] - y["ok"] for x, y in zip(a["rows"], b["rows"])]
    m = sum(d) / len(d)
    return {"gain": m, "se": math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))}


def stack_reads(out):
    if not (out / "stack.json").exists():
        return {"read": "UNRUN"}
    doc = read(out / "stack.json")
    small = [doc.get(k) for k in ("sql_half_vs_single", "api_half_vs_single", "fused_vs_reference")]
    control = [doc.get(k) for k in ("control_drop_sql", "control_drop_api")]
    require(all(number(x, 0) for x in small + control) and doc.get("probes") == 2 * PROBES and doc.get("modules") == MODULES,
            "stack: evidence")
    worst = max(small)
    if worst > STACK_BAR:
        read_ = "FAIL"
    elif min(control) < CONTROL_FACTOR * worst or min(control) == 0:
        read_ = "UNTESTED"                                          # the check could not have seen a lost half
    else:
        read_ = "PASS"
    return dict(doc, read=read_, worst=worst)


def price_stop(out, base, ids):
    """The runner's own stop for time, checked against the evidence it was computed from. None when there was none. A stop
    may stand only beside what ran before it."""
    if not (out / "price.json").exists():
        return None
    doc, first = read(out / "price.json"), None
    stage, todo = doc.get("stage"), len(FORMS) * len(TASKS) - len(base)
    require(type(stage) is int and stage == todo if todo else stage in ("trained", "api"), "price: stage")
    ran = {"launch.json", "price.json", *(f"passes/base-{f}-{t}.json" for f, t in base)}
    if not todo:
        ran |= {f"passes/repeat-raw-{t}.json" for t in TASKS}
    if stage == "api":
        steps = sum(a_pass(out, f"sql-raw-{t}", "sql", t, "raw", BATCH, ids[t])["steps"] for t in TASKS)
        first = trained(out, "sql")["train_s"], steps
        ran |= {"train-sql.json", *(f"passes/sql-raw-{t}.json" for t in TASKS)}
    there = {p.relative_to(out).as_posix() for p in out.rglob("*.json")} - {"verdict.json"}
    require(there == ran, "price: evidence that does not belong beside this stop")
    need = need_s(stage, base.values(), first)
    require(number(doc.get("left_s")) and doc["left_s"] < need, "price: the stop does not follow from the evidence")
    return dict(doc, need_s=need)


def reduce(out):
    launch, ids, base = launched(out), frozen_ids(), {}
    price = (out / "price.json").exists()
    for f, t in ((f, t) for f in FORMS for t in TASKS):
        if price and base and not (out / "passes" / f"base-{f}-{t}.json").exists():
            break
        base[f, t] = a_pass(out, f"base-{f}-{t}", "base", t, f, BATCH, ids[t])
    price = price_stop(out, base, ids)
    shares = {k: share(v) for k, v in base.items()}
    doc = {"schema": SCHEMA, "launch": launch, "base": {f"{f}-{t}": {
        "share": shares[f, t], "wall_s": v["wall_s"], "steps": v["steps"],
        "invalid": sum(r["why"] != GOOD[t] for r in v["rows"]) / len(v["rows"])} for (f, t), v in base.items()}}
    if price:
        doc["price"] = price
    if len(base) < len(FORMS) * len(TASKS):
        return dict(doc, verdict="REPRICE")
    again = {t: a_pass(out, f"repeat-raw-{t}", "base", t, "raw", REPEAT_BATCH, ids[t][:REPEAT]) for t in TASKS}
    doc["flips"] = flip_share(again, {t: base["raw", t] for t in TASKS})
    if not headroom(shares):
        return dict(doc, verdict="STOP_NO_HEADROOM")
    if doc["flips"] > MAX_FLIPS:
        return dict(doc, verdict="UNSTEADY")
    if price:
        return dict(doc, verdict="REPRICE")
    doc["specialists"], wall, files = {}, [], set()
    for who in TASKS:
        tr = trained(out, who)
        files.add(tr["adapter_sha256"])
        row = {k: tr[k] for k in ("selected_step", "peak_bytes", "train_s")}
        own = 0.0
        for t in TASKS:
            p = a_pass(out, f"{who}-raw-{t}", who, t, "raw", BATCH, ids[t])
            best = max(FORMS, key=lambda f: shares[f, t])
            row[t] = dict(paired(p, base[best, t]), share=share(p), against=best, tokens=sum(r["tokens"] for r in p["rows"]),
                          wall_s=p["wall_s"], steps=p["steps"])
            own += p["wall_s"]
        wall.append(own)
        doc["specialists"][who] = row
    require(len(files) == len(TASKS), "both specialists are the same adapter file")
    doc["pass_s"] = max(wall)
    doc["stack"] = stack_reads(out)
    if any(doc["specialists"][t][t]["gain"] < MIN_GAIN for t in TASKS):
        return dict(doc, verdict="STOP_NO_GAIN")
    if doc["stack"]["read"] != "PASS":
        return dict(doc, verdict="STACK_" + doc["stack"]["read"])
    return dict(doc, verdict="REPRICE" if doc["pass_s"] > MAX_PASS_S else "PROCEED")


def reduce_dir(out):
    try:
        return reduce(Path(out))
    except (LookupError, TypeError, ValueError, AttributeError, ArithmeticError, OSError) as e:
        return {"schema": SCHEMA, "verdict": "VOID", "why": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    print(json.dumps(reduce_dir(p.parse_args().evidence), indent=1, sort_keys=True))
