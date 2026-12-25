# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Freeze HSR's 2,304 new SQL test items (``--freeze``, once, before registration), or rebuild the lane's rows on the box.

Training and validation rows are SAPI's, by its frozen ids. The test items come from the same pool as SAPI's and were never used:
no question and no whole set of table definitions is one of a training or validation item, no question is one of a SAPI test item or a
near copy of a training one. A single table can be in both: ``shared`` counts them. ``hsr_ids.json`` holds ids and digests only."""

import argparse
import bisect
import hashlib
import json
import re
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from bench.sapi import sapi_data as D
from bench.sapi import sapi_select as S

IDS = Path(__file__).with_name("hsr_ids.json")
SEEDS, N_TEST, VAL = (11, 12, 13, 14, 15), 2304, 64
MAX_PROMPT = 420        # tokens: 48 prompts of this length are fewer tokens than the widest batch NMOE answered on this card class
SOURCES = ("sql_train", "sql_test")


def ordered(items, seed):
    """The training rows in the order of one seed, the same for both models. Without it every seed would train on the same
    micro-batches: the trainer's own seed only draws the adapter."""
    return sorted(items, key=lambda it: hashlib.sha256(f"hsr/{seed}:{it['id']}".encode()).digest())


def build(folder, frozen=None):
    """{part: [item]}, every part checked against its digest and every test reference against the scorer."""
    frozen, sapi = frozen or json.loads(IDS.read_text()), json.loads(S.IDS.read_text())
    for n in SOURCES:
        if S.sha(Path(folder) / sapi["sources"][n]["file"]) != sapi["sources"][n]["sha256"]:
            raise ValueError(f"dataset file differs: {n}")
    raw = {f"sql-{r['id']}": r for r in S.rows(folder, "sql_train")[:S.SQL_HELD] + S.rows(folder, "sql_test")}
    out = {}
    for part, want in {**{p: sapi["items"]["sql"][p] for p in ("train", "val")}, "test": frozen["test"]}.items():
        out[part] = [dict(task="sql", id=i, context=raw[i]["sql_context"].strip(), question=raw[i]["sql_prompt"].strip(),
                          reference=D.sql_answer(raw[i]["sql"])) for i in want["ids"]]
        if D.digest(out[part]) != want["sha256"]:
            raise ValueError(f"items differ from the frozen ones: {part}")
    bad = [it["id"] for it in out["test"] if not holds(it)]
    if bad:
        raise ValueError(f"references that do not score as correct under SQLite {sqlite3.sqlite_version}: {bad}")
    return out


def holds(it):
    try:
        return D.SCORE["sql"](it, it["reference"])[0] == 1
    except ValueError:
        return False


def shared(items):
    """{part: [test items with a table definition of that part, those with no other]}: ``fresh`` compares an item's tables as one set."""
    tables = {p: [{D._norm(t) for t in re.findall(r"create\s+table[^;]*", it["context"], re.I)} for it in part] for p, part in items.items()}
    seen = {p: set().union(*tables[p]) for p in ("train", "val")}
    return {p: [sum(bool(t & s) for t in tables["test"]), sum(bool(t) and t <= s for t in tables["test"])] for p, s in seen.items()}


def fresh(kept, used):
    """Items of the pool that are not in ``used`` ({part: [item]}), with no question and no set of tables of its training and validation rows,
    each question once, none a near copy of a training one. The tables may be those of SAPI's test items: nothing was trained on those."""
    taken = {it["id"] for p in used.values() for it in p}
    trained = set().union(*(D.keys(it) for p in ("train", "val") for it in used[p]))
    near = sorted((D._grams(it["question"]) for it in used["train"]), key=len)
    sizes, out, seen = [len(g) for g in near], [], {D._norm(it["question"]) for it in used["test"]}
    for it in D.shuffled(kept):
        q, g = D._norm(it["question"]), D._grams(it["question"])
        if it["id"] in taken or D.keys(it) & trained or q in seen:
            continue
        lo, hi = bisect.bisect_left(sizes, 0.6 * len(g)), bisect.bisect_right(sizes, len(g) / 0.6)
        if not D.alike(g, near[lo:hi]):
            out.append(it)
            seen.add(q)
    return out


def freeze(folder, tokenizer, workers=2):
    from transformers import AutoTokenizer

    from bench.lin.lin_measure import _rows_sha256
    from bench.sapi.sapi_run import encode

    tok = AutoTokenizer.from_pretrained(tokenizer)
    used = S.build(folder)["sql"]
    pool = S.rows(folder, "sql_test") + S.rows(folder, "sql_train")[S.SQL_POOL:S.SQL_HELD]
    with ProcessPoolExecutor(workers) as ex:
        kept = [it for it, _ in ex.map(D.sql_item, pool, chunksize=200) if it]
        sizes = [[len(x) for x in tok([f(it) for it in kept])["input_ids"]] for f in (D.prompt, lambda it: it["reference"])]
        kept = [it for it, p, r in zip(kept, *sizes) if p <= MAX_PROMPT and r <= S.MAX_REFERENCE]
        kept = [it for it, good in zip(kept, ex.map(D.telling, kept, chunksize=50)) if good]
    new = fresh(kept, used)
    if len(new) < N_TEST:
        raise ValueError(f"only {len(new)} new items")
    test = new[:N_TEST]
    rows = {str(s): _rows_sha256(encode(tok, ordered(used["train"], s), 1024))[0] for s in SEEDS}
    doc = {"schema": "hsr-items/1", "counts": {"telling": len(kept), "new": len(new)},
           "test": {"ids": [it["id"] for it in test], "sha256": D.digest(test)},
           "rows": {"train": rows, "val": _rows_sha256(encode(tok, used["val"], 1024))[0]}}
    IDS.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--freeze", metavar="TOKENIZER")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.freeze:
        freeze(a.folder, a.freeze)
    items = build(a.folder)
    if a.out:
        with a.out.open("x") as f:
            json.dump(items, f)
    print({k: len(v) for k, v in items.items()}, "tables shared with the test items, any and all:", shared(items))
