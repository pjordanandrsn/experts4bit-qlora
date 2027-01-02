# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""MCR's verdict from its evidence directory. Standard library only; every gate fails closed. The pass files are written
by SAPI's code, so the whole directory carries its schema."""

import argparse
import gzip
import hashlib
import json
import math
import re
from pathlib import Path

from bench.mcr import mcr_data as D
from bench.nmoe import nmoe_reduce as nmoe
from bench.sapi import sapi_reduce as base
from bench.sapi.sapi_reduce import number, read, require

SCHEMA = base.SCHEMA
ARMS = ("orig256", "razor128")                              # in the order they run
EXPERTS = {a: nmoe.EXPERTS[a] for a in ARMS}
FORM, BATCHES, REPEAT = "chat", (32, 16, 8), 64             # per task the first batch the original fits, for both arms
CONTROL, CONTROL_N, CONTROL_SLACK = base.TASKS, 400, 12     # SAPI's first items, read again: within 3 points of NMOE's count
ALL = CONTROL + D.TASKS                                     # the order of the passes
FAMILIES = {f: tuple(t for t in D.TASKS if D.FAMILY[t] == f) for f in ("math", "code")}
MIN_BASE, MAX_FLIPS, MAX_CAPPED = 0.50, 0.08, 0.10
MARGIN, SHOWN, Z = 0.04, 0.02, 1.645                        # 4 points; a loss is shown from 2; one-sided 95 %
MIN_CARD = 30e9                                             # bytes
RESERVE, FIRST_S, CUT_S, SLOWER = 300, 9000, 400, 1.25
FAULTS = nmoe.FAULTS
IDS = Path(__file__).with_name("mcr_ids.json")
EARLIER = Path(nmoe.__file__).with_name("receipts") / "nmoe-5090-1-r1" / "passes"

# SAPI's stack with the package as it is on ``main`` at the registration. ``main`` itself is recorded, not pinned.
PINS = {"tree": "db3860b0c5d404ecda7f9b20fc0c14c654a408c6",
        "package_sha256": "6a854bd877207257585c93aac39deb9c2babf45616fec340b408353d6efc9d61",
        "kernel": base.PINS["kernel"], "versions": base.PINS["versions"]}
ORIGINAL, KEEP = nmoe.ORIGINAL, nmoe.KEEP["razor128"]
# Amendment 2 reads two code tests in a reading of its own. What differs by reading: the new tests (``D.TASKS``), their
# frozen ids, and the seconds the original's arm is given before any arm is measured.
READING = "first"
IDS_OF = {"first": IDS, "code": IDS.with_name("mcr_ids_code.json")}
FIRST_OF = {"first": FIRST_S, "code": 17500}


def use(name):
    """Speak of one reading from here on: the plan's four tests ("first") or Amendment 2's two code tests ("code")."""
    global READING, ALL, FAMILIES, IDS, FIRST_S
    require(name in D.READINGS, "reading: not one of MCR's")
    READING, D.TASKS = name, D.READINGS[name]
    ALL = CONTROL + D.TASKS
    FAMILIES = {f: ts for f, ts in ((f, tuple(t for t in D.TASKS if D.FAMILY[t] == f)) for f in ("math", "code")) if ts}
    IDS, FIRST_S = IDS_OF[name], FIRST_OF[name]


def need_s(walls):
    """Seconds the next arm may take: the cut, and the first arm's time and a quarter again."""
    return CUT_S + SLOWER * max(walls) if walls else FIRST_S


def more_sha():
    return hashlib.sha256(IDS.read_bytes()).hexdigest()


def frozen_ids():
    doc = json.loads(IDS.read_text(encoding="utf-8"))
    return dict({t: ids[:CONTROL_N] for t, ids in base.frozen_ids().items()}, **{t: doc["items"][t]["ids"] for t in D.TASKS})


def launched(out):
    """What the run recorded about itself before any arm, against the pins, and that nothing secret was within reach."""
    doc = read(out / "launch.json")
    want = dict(PINS, original=ORIGINAL, keep=KEEP, ids_sha256=nmoe.ids_sha(), more_sha256=more_sha())
    require(all(v is not None and doc.get(k) == v for k, v in want.items()), "launch: a pin differs")
    require(doc.get("reading", "first") == READING, "launch: another reading")
    require(re.fullmatch(r"[0-9a-f]{40}", str(doc.get("head"))) and number(doc.get("gpu_bytes"), MIN_CARD), "launch: head or card")
    require(re.fullmatch(r"[0-9a-f]{64}", str(doc.get("prompts"))), "launch: prompts")
    require(doc.get("secrets") == [], "launch: something secret was within reach of the programs")
    return {k: doc[k] for k in ("head", "main", "gpu", "gpu_bytes", "prompts")}


def a_pass(out, name, model, task, batch, ids):
    doc, cap = read(out / "passes" / f"{name}.json"), D.CAPS[task]
    want = dict(model=model, task=task, form=FORM, batch=batch, cap=cap)
    require(all(doc.get(k) == v for k, v in want.items()), f"{name}: wrong pass")
    rows = doc.get("rows")
    require(isinstance(rows, list) and all(isinstance(r, dict) for r in rows), f"{name}: rows")
    require([r.get("id") for r in rows] == ids, f"{name}: not the frozen items")
    for r in rows:
        require(type(r.get("ok")) is int and r["ok"] in (0, 1) and isinstance(r.get("text"), str), f"{name}: score")
        require(r.get("why") == D.GOOD[task] or (r["ok"] == 0 and isinstance(r.get("why"), str)), f"{name}: reason")
        require(type(r.get("tokens")) is int and 0 <= r["tokens"] <= cap and (r["tokens"] or not r["ok"]), f"{name}: tokens")
    n = base.batches(len(ids), batch)
    least = sum(sorted((r["tokens"] for r in rows), reverse=True)[::batch])     # however the rows were batched
    require(type(doc.get("steps")) is int and max(n, least) <= doc["steps"] <= n * cap, f"{name}: decode steps")
    require(number(doc.get("wall_s")) and 1e-4 * doc["steps"] < doc["wall_s"] < 1e5, f"{name}: wall")
    return doc


def passes(out, arm, ids, batches):
    """One arm's answers to the two earlier tests and the four new ones."""
    return {t: a_pass(out, f"{arm}-{FORM}-{t}", arm, t, batches[t], ids[t]) for t in ALL}


def repeats(out, ids, batches):
    """The original's second answers to the first items of the four new tests, in batches half as large."""
    return {t: a_pass(out, f"repeat-{FORM}-{t}", ARMS[0], t, batches[t] // 2, ids[t][:REPEAT]) for t in D.TASKS}


def capped(doc):
    """Share of answers that ran into the limit on new tokens."""
    return sum(r["tokens"] == D.CAPS[doc["task"]] for r in doc["rows"]) / len(doc["rows"])


def readable(first, again):
    """Whether the original's scores on the new tests can show a loss: high enough, steady, and not cut off by the limit."""
    floor = min(base.share(first[t]) for t in D.TASKS)
    pairs = [(x, y) for t in D.TASKS for x, y in zip(again[t]["rows"], first[t]["rows"])]
    flips = sum(x["ok"] != y["ok"] for x, y in pairs) / len(pairs)
    cut_off = max(capped(first[t]) for t in D.TASKS)
    return {"floor": floor, "flips": flips, "capped": cut_off,
            "ok": floor >= MIN_BASE and flips <= MAX_FLIPS and cut_off <= MAX_CAPPED}


def arm_file(out, arm, launch, batches=None):
    """What the arm's process loaded: the right expert count in both stacks of every module and in every router, on the
    fused path, from the right source and kept list, with the registered prompts, in the original's batch sizes."""
    doc, n = read(out / f"arm-{arm}.json"), EXPERTS[arm]
    require(doc.get("arm") == arm and doc.get("experts") == [n] * nmoe.MODULES == doc.get("router_rows"), f"{arm}: expert count")
    require(doc.get("fused") is True and doc.get("config_experts") == n, f"{arm}: path or config")
    held, want = doc.get("expert_bytes"), nmoe.expert_bytes(n)
    require(number(held) and abs(held - want) <= want / 100, f"{arm}: expert bytes")
    made = {"experts": n, "keep_sha256": KEEP, "source_config_sha256": ORIGINAL["config_sha256"], "compared": nmoe.COMPARED,
            "layers": nmoe.MODULES, "routed": 3 * nmoe.MODULES} if arm == ARMS[1] else None
    require(doc.get("cut") == made and doc.get("config_sha256") == (None if made else ORIGINAL["config_sha256"]), f"{arm}: source")
    require(doc.get("prompts_sha256") == launch["prompts"], f"{arm}: prompts")
    got = doc.get("batches")
    require(isinstance(got, dict) and set(got) == set(ALL) and all(b in BATCHES for b in got.values())
            and (batches is None or got == batches), f"{arm}: batches")
    require(all(number(doc.get(k), 1) for k in ("allocated", "peak")), f"{arm}: memory")
    return doc


def measured(doc, made):
    """One arm's line in the verdict. Its wall time holds its passes."""
    require(number(doc.get("wall_s"), sum(p["wall_s"] for p in made.values())), "wall")
    return dict({k: doc[k] for k in ("allocated", "peak", "wall_s", "expert_bytes", "batches")}, tasks={t: {
        "right": sum(r["ok"] for r in p["rows"]), "of": len(p["rows"]), "share": base.share(p),
        "invalid": sum(r["why"] != D.GOOD[t] for r in p["rows"]) / len(p["rows"]), "capped": capped(p),
        "steps": p["steps"], "wall_s": p["wall_s"]} for t, p in made.items()})


def earlier(arm, task, ids):
    """NMOE's committed scores of the same items, in the same order."""
    with gzip.open(EARLIER / f"{arm}-{FORM}-{task}.json.gz", "rt", encoding="utf-8") as f:
        rows = json.load(f)["rows"][:len(ids)]
    require([r["id"] for r in rows] == ids, f"control: NMOE read other items of {task}")
    return [r["ok"] for r in rows]


def control(ran, ids):
    """Does this harness, on this package, read SAPI's items as NMOE did? Counts may differ by ``CONTROL_SLACK`` a cell."""
    cells = {}
    for arm in ARMS:
        for t in CONTROL:
            then, now = earlier(arm, t, ids[t]), [r["ok"] for r in ran[arm][t]["rows"]]
            cells[f"{arm}-{t}"] = {"then": sum(then), "now": sum(now), "changed": sum(x != y for x, y in zip(then, now))}
    return {"cells": cells, "ok": all(abs(c["now"] - c["then"]) <= CONTROL_SLACK for c in cells.values())}


def paired(first, arm, tasks):
    """What the original answers correctly and the cut does not, less the reverse, as a share of the items of ``tasks``,
    with its standard error and the one-sided 95 % bounds."""
    d = [x["ok"] - y["ok"] for t in tasks for x, y in zip(first[t]["rows"], arm[t]["rows"])]
    m = sum(d) / len(d)
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
    return {"items": len(d), "only_original": d.count(1), "only_cut": d.count(-1), "loss": m, "se": se,
            "lower": m - Z * se, "upper": m + Z * se}


def state(p):
    if p["loss"] >= MARGIN and p["lower"] > SHOWN:
        return "GAP"
    return "NO_GAP" if p["upper"] <= MARGIN else "UNCLEAR"


def stopped(out, walls):
    """The runner's own stop for time before the cut, checked against the arm it was computed from."""
    doc = read(out / "price.json")
    need = need_s(walls)
    require(doc.get("next") == ARMS[1] and number(doc.get("left_s")) and doc["left_s"] < need,
            "price: the stop does not follow from the evidence")
    return {"next": ARMS[1], "left_s": doc["left_s"], "need_s": need}


def reduce(out):
    """The verdict of the reading that the evidence names. This process speaks of its own reading again afterwards."""
    name = read(out / "launch.json").get("reading", "first")
    if name == READING:
        return verdict(out)
    was = (READING, D.TASKS, ALL, FAMILIES, IDS, FIRST_S)
    use(name)
    try:
        return verdict(out)
    finally:
        restore(was)


def restore(was):
    global READING, ALL, FAMILIES, IDS, FIRST_S
    READING, D.TASKS, ALL, FAMILIES, IDS, FIRST_S = was


def verdict(out):
    launch, ids = launched(out), frozen_ids()
    doc = dict({"schema": SCHEMA, "launch": launch}, **({"reading": READING} if READING != "first" else {}))
    told = arm_file(out, ARMS[0], launch)
    batches = doc["batches"] = told["batches"]
    ran = {ARMS[0]: passes(out, ARMS[0], ids, batches)}
    doc["readable"] = readable(ran[ARMS[0]], repeats(out, ids, batches))
    doc["arms"] = {ARMS[0]: measured(told, ran[ARMS[0]])}
    if not (out / f"arm-{ARMS[1]}.json").exists():
        if not doc["readable"]["ok"]:
            require(not (out / "price.json").exists(), "price: beside a closed gate")
            return dict(doc, verdict="UNTESTED")
        return dict(doc, price=stopped(out, [told["wall_s"]]), verdict="REPRICE")
    require(doc["readable"]["ok"] and not (out / "price.json").exists(), "a second arm beside a closed gate or a stop")
    ran[ARMS[1]] = passes(out, ARMS[1], ids, batches)
    doc["arms"][ARMS[1]] = measured(arm_file(out, ARMS[1], launch, batches), ran[ARMS[1]])
    doc["control"] = control(ran, ids)
    doc["tasks"] = {t: paired(ran[ARMS[0]], ran[ARMS[1]], (t,)) for t in ALL}
    doc["families"] = {f: dict(p, state=state(p)) for f, p in ((f, paired(ran[ARMS[0]], ran[ARMS[1]], ts)) for f, ts in FAMILIES.items())}
    if not doc["control"]["ok"]:
        return dict(doc, verdict="UNMATCHED")
    states = {p["state"] for p in doc["families"].values()}
    return dict(doc, verdict="RECOVER" if "GAP" in states else "NOTHING_TO_RECOVER" if states == {"NO_GAP"} else "UNCLEAR")


def reduce_dir(out):
    try:
        return reduce(Path(out))
    except FAULTS as e:
        return {"schema": SCHEMA, "verdict": "VOID", "why": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    print(json.dumps(reduce_dir(p.parse_args().evidence), indent=1, sort_keys=True))
