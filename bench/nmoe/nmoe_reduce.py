# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""NMOE's verdict from its evidence directory. Standard library only; every gate fails closed. The pass files are written
and checked by SAPI's code, so the whole directory carries its schema."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from bench.sapi import sapi_reduce as base
from bench.sapi.sapi_reduce import number, read, require

SCHEMA, TASKS = base.SCHEMA, base.TASKS
ARMS = ("orig256", "rec128", "razor128", "rec256")          # in the order they run
DECIDING = ARMS[:3]                                         # the last arm is reported and decides nothing
EXPERTS = {"orig256": 256, "rec128": 128, "razor128": 128, "rec256": 256}
FORM, BATCHES, REPEAT = "chat", (32, 16), 64                # the first batch the original fits, for every arm; repeats at half of it
MODULES, COMPARED = 40, 1026                                # MoE layers; tensors of either checkpoint without the MTP block
MIN_BASE, MAX_FLIPS = 0.50, 0.08
MAX_LOST = 32               # of 800 items on one task: 4 points
MIN_LEAD, LEAD_SE = 32, 2   # of the 1,600 items of both tasks: 2 points, and that many paired standard errors
MIN_CARD = 30e9             # bytes
RESERVE, FIRST_S, CUT_S, SLOWER = 300, 1500, 400, 1.5
FAULTS = (LookupError, TypeError, ValueError, AttributeError, ArithmeticError, OSError)

# SAPI's stack, with the package on ``main`` after #2321 (Amendment 1). ``main`` itself is recorded, not pinned: the
# package tree and its digest are.
PINS = {"tree": "95f35d24363353ac4e74d829f3c0d3f00df58cfd",
        "package_sha256": "8b0da24d2bad3b3eaa59a31ea79f9dea1569ae5e73ca63648e841c056af1a462",
        "kernel": base.PINS["kernel"], "versions": base.PINS["versions"]}
ORIGINAL = {"revision": base.PINS["revision"], "config_sha256": base.PINS["config_sha256"]}
NESTED = {"revision": "35e0a8a96bf752ec1561c733b9957d01b01a6b6b",
          "config_sha256": "391def4a2c1a1c348eb9d2022871eac50e1d2f8c4025598a7b55acbeb0258d3c"}
KEEP = {"rec128": "b8761b9bfcae0899f6cfef09bb6ebd6d957d15727e9ff62b743dbb7479c51468",
        "razor128": "a692647ffa92c3944a60f332ccebfeb6a74403fd5e74727f8dfbe5911f37e306"}
SOURCE = {"orig256": ORIGINAL, "razor128": ORIGINAL, "rec128": NESTED, "rec256": NESTED}


def expert_bytes(experts, layers=40, hidden=2048, inter=512):
    """NF4 weights and compressed scales of every expert stack: half a byte a weight, a byte per 64, a float per 256 of
    those, one offset and one 256-entry table per stack, and the 16-entry NF4 table of the module."""
    out = 64
    for each in (2 * inter * hidden, hidden * inter):
        weights = experts * each
        out += weights // 2 + weights // 64 + 4 * -(-(weights // 64) // 256) + 4 + 1024
    return layers * out


def need_s(walls, cut):
    """Seconds the next arm may take: the longest arm so far and half as long again, and the cut where it is still to be made."""
    return CUT_S * cut + (SLOWER * max(walls) if walls else FIRST_S)


def ids_sha():
    return hashlib.sha256(Path(base.__file__).with_name("sapi_ids.json").read_bytes()).hexdigest()


def launched(out):
    """What the run recorded about itself before any arm, against the pins. Both tokenizers must give the same prompts."""
    doc = read(out / "launch.json")
    want = dict(PINS, original=ORIGINAL, nested=NESTED, keep=KEEP, ids_sha256=ids_sha())
    require(all(doc.get(k) == v for k, v in want.items()), "launch: a pin differs")
    require(re.fullmatch(r"[0-9a-f]{40}", str(doc.get("head"))) and number(doc.get("gpu_bytes"), MIN_CARD), "launch: head or card")
    seen = doc.get("prompts")
    require(isinstance(seen, dict) and set(seen) == {"original", "nested"} and len(set(seen.values())) == 1
            and re.fullmatch(r"[0-9a-f]{64}", str(seen["original"])), "launch: prompts")
    return {k: doc[k] for k in ("head", "main", "gpu", "gpu_bytes", "prompts")}


def readable(first, again):
    """Whether the original model's scores can show a loss, and whether they hold still. ``again`` repeats the first items."""
    floor = min(base.share(p) for p in first.values())
    flips = base.flip_share(again, first)
    return {"floor": floor, "flips": flips, "ok": floor >= MIN_BASE and flips <= MAX_FLIPS}


def passes(out, arm, ids, batch, name=None):
    """One arm's answers to both tests, or with ``name`` its second answers to the first items."""
    n = REPEAT if name else base.N_TEST
    made = {t: base.a_pass(out, f"{name or arm}-{FORM}-{t}", arm, t, FORM, batch, ids[t][:n]) for t in TASKS}
    require(all(r["tokens"] for p in made.values() for r in p["rows"] if r["ok"]), f"{arm}: a right answer without a token")
    return made


def original(out, ids, batch):
    """The first arm's answers and whether they can carry a comparison."""
    first = passes(out, ARMS[0], ids, batch)
    return first, readable(first, passes(out, ARMS[0], ids, batch // 2, "repeat"))


def arm_file(out, arm, launch, batch=None):
    """What the arm's process loaded: the right expert count in both stacks of every module and in every router, on the
    fused path, from the right source and kept list, with the registered prompts, in the first arm's batch size."""
    doc, n = read(out / f"arm-{arm}.json"), EXPERTS[arm]
    require(doc.get("arm") == arm and doc.get("experts") == [n] * MODULES == doc.get("router_rows"), f"{arm}: expert count")
    require(doc.get("fused") is True and doc.get("config_experts") == n, f"{arm}: path or config")
    held, want = doc.get("expert_bytes"), expert_bytes(n)
    require(number(held) and abs(held - want) <= want / 100, f"{arm}: expert bytes")
    made = {"experts": n, "keep_sha256": KEEP[arm], "source_config_sha256": SOURCE[arm]["config_sha256"], "compared": COMPARED,
            "layers": MODULES, "routed": 3 * MODULES} if arm in KEEP else None
    require(doc.get("cut") == made and doc.get("config_sha256") == (None if made else SOURCE[arm]["config_sha256"]), f"{arm}: source")
    require(doc.get("prompts_sha256") == launch["prompts"]["original"], f"{arm}: prompts")
    require(doc.get("batch") in ((batch,) if batch else BATCHES), f"{arm}: batch")
    require(all(number(doc.get(k), 1) for k in ("allocated", "peak")), f"{arm}: memory")
    return doc


def measured(doc, made, first):
    """One arm's line in the verdict. Its wall time holds its passes."""
    require(number(doc.get("wall_s"), sum(p["wall_s"] for p in made.values())), "wall")
    return dict({k: doc[k] for k in ("allocated", "peak", "wall_s", "expert_bytes")}, **{t: {
        "share": base.share(p), "invalid": sum(r["why"] != base.GOOD[t] for r in p["rows"]) / len(p["rows"]),
        "against_original": base.paired(p, first[t]), "steps": p["steps"], "wall_s": p["wall_s"]} for t, p in made.items()})


def lost(first, arm):
    """How many more items the first arm answers correctly, per task."""
    return {t: sum(x["ok"] - y["ok"] for x, y in zip(first[t]["rows"], arm[t]["rows"])) for t in TASKS}


def stopped(out, following, walls):
    """The runner's own stop for time before the arm ``following``, checked against the arms it was computed from."""
    doc = read(out / "price.json")
    require(doc.get("next") == following and (doc.get("cut") is False or doc.get("cut") is True and following in KEEP), "price: arm")
    need = need_s(walls, doc["cut"])
    require(number(doc.get("left_s")) and doc["left_s"] < need, "price: the stop does not follow from the evidence")
    return {"next": following, "left_s": doc["left_s"], "need_s": need}


def reduce(out):
    launch, ids = launched(out), base.frozen_ids()
    doc, ran, arms, batch = {"schema": SCHEMA, "launch": launch}, {}, {}, None
    price = (out / "price.json").exists()
    for arm in DECIDING:
        if price and not (out / f"arm-{arm}.json").exists():
            break
        told = arm_file(out, arm, launch, batch)
        if arm == ARMS[0]:
            batch = doc["batch"] = told["batch"]
            ran[arm], doc["readable"] = original(out, ids, batch)
        else:
            ran[arm] = passes(out, arm, ids, batch)
        arms[arm] = measured(told, ran[arm], ran[ARMS[0]])
        if not doc["readable"]["ok"]:
            break
    doc["arms"] = arms
    walls = [a["wall_s"] for a in arms.values()]
    if len(ran) < len(DECIDING):
        there = {p.name[4:-5] for p in out.glob("arm-*.json")}
        require(there == set(ran), "evidence that does not belong beside this stop")
        if ran and not doc["readable"]["ok"]:
            require(not price, "price: beside a closed gate")
            return dict(doc, verdict="UNTESTED")
        return dict(doc, price=stopped(out, DECIDING[len(ran)], walls), verdict="REPRICE")
    try:                                                        # nothing about the last arm can undo what the others decided
        if price:
            doc["price"] = stopped(out, ARMS[3], walls)
            doc["not_read"] = "rec256: no time left"
        else:
            arms[ARMS[3]] = measured(arm_file(out, ARMS[3], launch, batch), passes(out, ARMS[3], ids, batch), ran[ARMS[0]])
    except FAULTS as e:
        doc["not_read"] = f"rec256: {type(e).__name__}: {e}"
    gone = {a: lost(ran["orig256"], ran[a]) for a in DECIDING[1:]}
    lead = sum(lost(ran["rec128"], ran["razor128"]).values())
    each = [base.paired(ran["rec128"][t], ran["razor128"][t])["se"] for t in TASKS]
    doc.update(lost=gone, lead_over_control={"items": lead, "gain": lead / (2 * base.N_TEST), "se": math.hypot(*each) / 2},
               control_within_bar=max(gone["razor128"].values()) <= MAX_LOST)
    if max(gone["rec128"].values()) > MAX_LOST:
        return dict(doc, verdict="DROP_TRAILS")
    ahead = lead >= MIN_LEAD and doc["lead_over_control"]["gain"] >= LEAD_SE * doc["lead_over_control"]["se"]
    return dict(doc, verdict="PASS" if ahead else "DROP_MATCHED")


def reduce_dir(out):
    try:
        return reduce(Path(out))
    except FAULTS as e:
        return {"schema": SCHEMA, "verdict": "VOID", "why": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    print(json.dumps(reduce_dir(p.parse_args().evidence), indent=1, sort_keys=True))
