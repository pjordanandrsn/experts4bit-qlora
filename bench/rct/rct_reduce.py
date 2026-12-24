# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""RCT's verdict from its evidence directory. Standard library only; every gate fails closed. The training record and the
pass are written and checked by SAPI's code, so the whole directory carries its schema."""

import argparse
import gzip
import hashlib
import json
import math
import re
from pathlib import Path

from bench.nmoe import nmoe_reduce as nmoe
from bench.sapi import sapi_reduce as base
from bench.sapi.sapi_reduce import number, read, require

SCHEMA, TASKS, FORM, WHO = base.SCHEMA, base.TASKS, "raw", "cut"
EXPERTS, MODULES = 128, base.MODULES
TRAINABLE = 58_101_760              # rank 2 on 40 x 128 experts (11,264 each) and SAPI's 430,080 on attention
CAP_BYTES = 45 * 2**29              # 22.5 GiB: what a 24 GB card is taken to leave the allocator
SEGMENT = 20 * 2**20                # torch 2.8.0 holds the request to the limit, then maps whole segments of this size
ROOM = 8 * 2**30                    # the card must have had this much more than the cap, or the cap was not what refused
MARGIN, WIDTH, LEARNED = 0.045, 2, 0.90
LOST = 36                           # 4.5% of 800
RESERVE, FIRST_S, SLOWER = 300, 2000, 1.25

PINS = dict(nmoe.PINS, ids_sha256=nmoe.ids_sha(), revision="d897617a6431c5c8fca70fd646cb14f7632162e8",
            config_sha256="ff4aec4bf7c997922191e31618d29149d4bec20d1646ee8d126500286dfa67cc")
# SAPI's full model, trained with the same recipe on the same rows: its receipts are the other arm.
REFERENCE = Path(base.__file__).parent / "receipts" / "sapi-h100-1"
REFERENCE_SHA = {
    "train-sql.json": "2121882fcb87ee201a2d50bd04a965b81720ca5ba6fc116ae8ed44911bcb0357",
    "train-api.json": "99e85373aa16c0bcf60f1a032c7ca29b5b2d5ddea134e3d78bdf05d4a048e807",
    "passes/sql-raw-sql.json.gz": "822dc36a892bbb9ab0a1b02ddc3e8cdfb4babf7fd60ba2a2c11ee402a4aa1031",
    "passes/api-raw-api.json.gz": "d4e2ccb05356dcd7fa3b41909a517de013770ad74bc04ef3b80a7be43bd00c82",
}


def reference(task):
    """SAPI's training record and answers for one task, by digest."""
    docs = []
    for name in (f"train-{task}.json", f"passes/{task}-raw-{task}.json.gz"):
        data = (REFERENCE / name).read_bytes()
        require(hashlib.sha256(data).hexdigest() == REFERENCE_SHA[name], f"reference: {name}")
        docs.append(json.loads(gzip.decompress(data) if name.endswith(".gz") else data))
    return docs


def launched(out):
    """The commit, stack, model and card the run recorded, against the pins; that the box makes SAPI's rows; and that the memory cap
    worked: not too early, not too late, and gone once lifted."""
    doc = read(out / "launch.json")
    require(all(doc.get(k) == v for k, v in PINS.items()), "launch: a pin differs")
    require(re.fullmatch(r"[0-9a-f]{40}", str(doc.get("head"))) and str(doc.get("gpu")).startswith("NVIDIA H100"), "launch: head or card")
    require(doc.get("rows") == {t: reference(t)[0]["rows"] for t in TASKS}, "launch: not SAPI's rows")
    require(doc.get("cap") == {"bytes": CAP_BYTES, "allowed_below": True, "refused_above": True, "lifted": True}, "launch: the memory cap")
    return {k: doc[k] for k in ("head", "main", "gpu", "gpu_bytes")}


def need_s(first=None):
    """Seconds one task needs: an allowance for the first; for the second, a load, then the first one's training and three
    times its scoring (SAPI's API test took three times its SQL test), a quarter more on both."""
    return FIRST_S if first is None else base.LOAD_S + SLOWER * (first["train_s"] + 3 * first["score_s"])


def fall(train):
    return train["untrained_validation"] - min(train["validation"].values())


def memory(doc, name):
    m = doc.get("memory")
    require(isinstance(m, dict) and m.get("cap") == CAP_BYTES and all(type(m.get(k)) is int and m[k] > 0 for k in ("allocated", "reserved", "card")),
            f"{name}: memory")
    require(type(m.get("outside")) is int and m["outside"] >= 0, f"{name}: memory outside the allocator")
    require(m["allocated"] <= m["reserved"] <= CAP_BYTES + SEGMENT and m["card"] - m["outside"] >= CAP_BYTES + ROOM, f"{name}: not under the cap")
    return m


def task_read(out, task, ids):
    """One task of the cut against SAPI's full model on the same items."""
    told, theirs = reference(task)
    doc = base.trained(out, task)
    require(doc["rows"] == told["rows"], f"train {task}: not SAPI's rows")
    require(number(doc.get("untrained_validation"), 0), f"train {task}: untrained loss")
    require(doc["path"].get("trainable_params") == TRAINABLE and doc.get("experts") == doc.get("router_rows") == [EXPERTS] * MODULES
            and doc.get("expert_bytes") == nmoe.expert_bytes(EXPERTS), f"train {task}: not the cut")
    m = memory(doc, f"train {task}")
    require(m["allocated"] >= doc["peak_bytes"], f"train {task}: peak")
    made = base.a_pass(out, f"{WHO}-{FORM}-{task}", WHO, task, FORM, base.BATCH, ids[task])
    pair = base.paired(made, theirs)
    right, full = (sum(r["ok"] for r in d["rows"]) for d in (made, theirs))
    learned = fall(doc) / fall(told)
    return {"right": right, "full_right": full, "lost": full - right, "loss": -pair["gain"], "se": pair["se"],
            "validation": min(doc["validation"].values()), "untrained_validation": doc["untrained_validation"], "learned": learned,
            "ok": full - right <= LOST and learned >= LEARNED, "selected_step": doc["selected_step"], "memory": m,
            "train_s": doc["train_s"], "score_s": made["wall_s"]}


def pooled(tasks):
    """Both tasks weigh the same: the mean loss, and the standard error of the two independent samples."""
    rows = [tasks[t] for t in TASKS]
    return {"loss": sum(r["loss"] for r in rows) / 2, "se": math.hypot(*(r["se"] for r in rows)) / 2}


def decide(tasks):
    both = pooled(tasks)
    if both["loss"] + WIDTH * both["se"] <= MARGIN and all(r["ok"] for r in tasks.values()):
        return "WITHIN", both
    return ("OUTSIDE" if both["loss"] - WIDTH * both["se"] >= MARGIN else "UNRESOLVED"), both


def reduce(out):
    doc = {"schema": SCHEMA, "launch": launched(out), "tasks": {}}
    ids, tasks, ran, verdict = base.frozen_ids(), doc["tasks"], {"launch.json"}, None
    for task in TASKS:
        if (out / "price.json").exists() and not (out / f"train-{task}.json").exists():
            stop = read(out / "price.json")
            need = need_s(*tasks.values())
            require(stop.get("next") == task and number(stop.get("left_s")) and stop["left_s"] < need, "price: the stop does not follow")
            doc["price"], verdict = dict(stop, need_s=need), "REPRICE"
            ran.add("price.json")
            break
        if (out / "nofit.json").exists() and not (out / f"train-{task}.json").exists():
            stop = read(out / "nofit.json")
            require(stop.get("task") == task and isinstance(stop.get("said"), str) and stop["said"], "nofit: record")
            require(memory(stop, "nofit")["reserved"] >= CAP_BYTES / 2, "nofit: refused far below the cap, by one request of over half of it")
            doc["nofit"], verdict = stop, "NO_FIT"
            ran.add("nofit.json")
            break
        tasks[task] = task_read(out, task, ids)
        ran |= {f"train-{task}.json", f"passes/{WHO}-{FORM}-{task}.json"}
        if task == TASKS[0] and not tasks[task]["ok"]:
            verdict = "STOP_SQL"
            break
    require({p.relative_to(out).as_posix() for p in out.rglob("*.json")} - {"verdict.json"} == ran, "evidence that does not belong to this run")
    if verdict is None:
        require(len({read(out / f"train-{t}.json")["adapter_sha256"] for t in TASKS}) == len(TASKS), "both tasks are the same adapter file")
        verdict, doc["both"] = decide(tasks)
    return dict(doc, verdict=verdict)


def reduce_dir(out):
    try:
        return reduce(Path(out))
    except nmoe.FAULTS as e:
        return {"schema": SCHEMA, "verdict": "VOID", "why": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    print(json.dumps(reduce_dir(p.parse_args().evidence), indent=1, sort_keys=True))
