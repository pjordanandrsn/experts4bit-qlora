# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Freeze SAPI's items (``--freeze``, once, before registration) or rebuild them on the box from the frozen ids.

``sapi_ids.json`` holds ids and digests only. The box downloads the pinned dataset files, rebuilds each item by id and
refuses if any digest differs, so a different SQLite or parser cannot change which items are read."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from bench.sapi import sapi_data as D

IDS = Path(__file__).with_name("sapi_ids.json")
SOURCES = {
    "sql_train": ("gretelai/synthetic_text_to_sql", "synthetic_text_to_sql_train.snappy.parquet"),
    "sql_test": ("gretelai/synthetic_text_to_sql", "synthetic_text_to_sql_test.snappy.parquet"),
    "api": ("Team-ACE/ToolACE", "data.json"),
}
MAX_PROMPT, MAX_REFERENCE = 768, 256        # tokens; SEQ 1024 therefore never truncates an example
SQL_POOL = 24_000                           # rows of the training file read for training, in file order
SQL_HELD = 48_000                           # the rows from there to here are read for test and validation, with the test file


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rows(folder, name):
    path = Path(folder) / SOURCES[name][1]
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    import pyarrow.parquet as pq

    out = pq.read_table(path, columns=["id", "sql_prompt", "sql_context", "sql"]).to_pylist()
    return [dict(r, id=f"{name[4:]}-{r['id']}") for r in out]       # the two files number their rows alike


def _api(pair):
    return D.api_item(*pair)


def pools(folder):
    raw = {n: rows(folder, n) for n in SOURCES}
    raw["sql_test"] = raw["sql_test"] + raw["sql_train"][SQL_POOL:SQL_HELD]
    raw["sql_train"] = raw["sql_train"][:SQL_POOL]
    counts, kept = {}, {}
    with ProcessPoolExecutor(5) as ex:
        for name, fn, data in (("sql_train", D.sql_item, raw["sql_train"]), ("sql_test", D.sql_item, raw["sql_test"]),
                               ("api", _api, list(enumerate(raw["api"])))):
            made = list(ex.map(fn, data, chunksize=200))
            kept[name] = [it for it, _ in made if it]
            why = {}
            for _, reason in made:
                if reason:
                    why[reason] = why.get(reason, 0) + 1
            counts[name] = {"rows": len(data), "kept": len(kept[name]), "left_out": why}
    return kept, counts


def freeze(folder, tokenizer, revisions):
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(tokenizer)
    kept, counts = pools(folder)
    for name, items in kept.items():
        p = tk.encode_batch([D.prompt(it) for it in items])
        r = tk.encode_batch([it["reference"] for it in items])
        kept[name] = [it for it, a, b in zip(items, p, r) if len(a.ids) <= MAX_PROMPT and len(b.ids) <= MAX_REFERENCE]
        counts[name]["within_length"] = len(kept[name])
    with ProcessPoolExecutor(5) as ex:                              # held-out SQL items must be able to see a wrong query
        good = list(ex.map(D.telling, kept["sql_test"], chunksize=50))
    kept["sql_test"] = [it for it, g in zip(kept["sql_test"], good) if g]
    counts["sql_test"]["telling"] = len(kept["sql_test"])
    parts = {"sql": D.split(kept["sql_test"], kept["sql_train"], D.SIZES["sql"]),
             "api": D.split(kept["api"], kept["api"], D.SIZES["api"])}
    doc = {"schema": "sapi-items/1", "counts": counts,
           "sources": {n: {"dataset": d, "file": f, "revision": revisions[d], "sha256": sha(Path(folder) / f)}
                       for n, (d, f) in SOURCES.items()},
           "items": {t: {p: {"ids": [it["id"] for it in v], "sha256": D.digest(v)} for p, v in s.items()}
                     for t, s in parts.items()}}
    IDS.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n")
    return doc


def build(folder, frozen=None):
    """{task: {part: [item]}} from the pinned files, each part checked against its frozen digest."""
    frozen = frozen or json.loads(IDS.read_text())
    for n, s in frozen["sources"].items():
        if sha(Path(folder) / s["file"]) != s["sha256"]:
            raise ValueError(f"dataset file differs: {n}")
    sql = {}
    for r in rows(folder, "sql_train")[:SQL_HELD] + rows(folder, "sql_test"):
        if sql.setdefault(f"sql-{r['id']}", r) is not r:
            raise ValueError(f"two SQL rows share the id {r['id']}")
    api = rows(folder, "api")
    out = {"sql": {}, "api": {}}
    for part, want in frozen["items"]["sql"].items():
        made = []
        for i in want["ids"]:
            r = sql[i]
            made.append(dict(task="sql", id=i, context=r["sql_context"].strip(), question=r["sql_prompt"].strip(),
                             reference=D.sql_answer(r["sql"])))
        out["sql"][part] = made
    for part, want in frozen["items"]["api"].items():
        out["api"][part] = [D.api_item(int(i[4:]), api[int(i[4:])])[0] for i in want["ids"]]
    for task, parts in out.items():
        for part, items in parts.items():
            if None in items or D.digest(items) != frozen["items"][task][part]["sha256"]:
                raise ValueError(f"items differ from the frozen ones: {task} {part}")
        if any(D.SCORE[task](it, it["reference"])[0] != 1 for it in parts["test"]):
            raise ValueError(f"a {task} reference does not score as correct here")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--tokenizer")
    p.add_argument("--revisions", type=json.loads)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.freeze:
        d = freeze(a.folder, a.tokenizer, a.revisions)
        print(json.dumps({"counts": d["counts"], "sources": d["sources"]}, indent=1))
    items = build(a.folder)
    if a.out:
        with a.out.open("x") as f:
            json.dump(items, f)
    print({t: {k: len(v) for k, v in s.items()} for t, s in items.items()})
