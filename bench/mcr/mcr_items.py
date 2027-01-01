# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Freeze MCR's items (``--freeze``: before the registration, and once more for Amendment 1) or rebuild them on the box from
the frozen ids.

``mcr_ids.json`` holds ids and digests only. The box downloads the pinned dataset files, rebuilds each item by id and refuses
if a digest differs. An item whose own reference answer its scorer does not accept is left out at the freeze, by name."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from bench.mcr import mcr_data as D
from bench.sapi import sapi_data as S
from bench.sapi.sapi_reduce import require

IDS = Path(__file__).with_name("mcr_ids.json")
SCHEMA = "mcr/1"
# task: repository, revision, file. Each is the public test split, unchanged.
SOURCES = {
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet"),
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "test.jsonl"),
    "humaneval": ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
                  "openai_humaneval/test-00000-of-00001.parquet"),
    "mbpp": ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c", "full/test-00000-of-00001.parquet"),
}
TAKE, SEED = {"gsm8k": 800}, 20270101       # of GSM8K's 1,319 a fixed draw
HALVED = {"math500": "level"}               # Amendment 1: of MATH-500 half of each level of difficulty; the other two whole


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def place(folder, task):
    """Where the task's file lies under ``folder``: ``<task>/<its name>``."""
    return Path(folder) / task / Path(SOURCES[task][2]).name


def rows(folder, task):
    path = place(folder, task)
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def every(folder, task):
    """Every row of the file as an item, in file order. HumanEval's number is the one in its own task id."""
    made = [D.ITEM[task](i, row) for i, row in enumerate(rows(folder, task))]
    require(len({it["id"] for it in made}) == len(made), f"{task}: an id twice")
    return made


def halved(made, field):
    """Half of the items of each value of ``field``, by one generator that takes the values in rising order. Where a
    value's count is odd, the lowest such value gives one more than half, until half of all items are drawn."""
    groups = {}
    for i, item in enumerate(made):
        groups.setdefault(item[field], []).append(i)
    rng, spare, took = random.Random(SEED), len(made) // 2 - sum(len(g) // 2 for g in groups.values()), []
    for value in sorted(groups, key=lambda v: (v is None, v)):
        n = len(groups[value]) // 2
        if len(groups[value]) % 2 and spare:
            n, spare = n + 1, spare - 1
        took += rng.sample(groups[value], n)
    return [made[i] for i in sorted(took)]


def drawn(task, made):
    if task in HALVED:
        return halved(made, HALVED[task])
    n = TAKE.get(task)
    if n is None or n >= len(made):
        return made
    return [made[i] for i in sorted(random.Random(SEED).sample(range(len(made)), n))]


def freeze(folder):
    doc = {"schema": SCHEMA, "seed": SEED, "sources": {}, "items": {}}
    for task, (repo, revision, name) in SOURCES.items():
        made = every(folder, task)
        took = drawn(task, made)
        kept = [it for it in took if D.telling(it)]
        doc["sources"][task] = {"repository": repo, "revision": revision, "file": name, "sha256": sha(place(folder, task))}
        doc["items"][task] = {"rows": len(made), "ids": [it["id"] for it in kept], "sha256": S.digest(kept),
                              "left_out": sorted(it["id"] for it in took if it not in kept)}
        print(f"{task}: {len(made)} rows, {len(took)} drawn, {len(kept)} kept", flush=True)
    IDS.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return doc


def rebuild(folder, ids=IDS):
    doc = json.loads(Path(ids).read_text(encoding="utf-8"))
    require(doc.get("schema") == SCHEMA and set(doc["items"]) == set(SOURCES) == set(D.TASKS), "ids: not MCR's")
    out = {}
    for task in D.TASKS:
        want = doc["sources"][task]
        require([want["repository"], want["revision"], want["file"]] == list(SOURCES[task]), f"{task}: another source")
        require(sha(place(folder, task)) == want["sha256"], f"{task}: the file differs from the frozen one")
        by = {it["id"]: it for it in every(folder, task)}
        out[task] = [by[i] for i in doc["items"][task]["ids"]]
        require(S.digest(out[task]) == doc["items"][task]["sha256"], f"{task}: the items differ from the frozen ones")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path, help="holds <task>/<file> for each of the four tasks")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.freeze:
        freeze(a.folder)
    else:
        made = rebuild(a.folder)
        with a.out.open("x", encoding="utf-8") as f:
            json.dump(made, f, sort_keys=True)
        print({t: len(v) for t, v in made.items()})
