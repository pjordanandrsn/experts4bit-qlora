# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""VSQ's items from the three files of the data set, and the digests that freeze them.

    vsq_select.py freeze FOLDER          prints vsq_items.json: how many items of each part, what was left out and why, and a digest of each part
    vsq_select.py build FOLDER OUT       writes the items, refused unless they are the frozen ones

The rows themselves are never committed. ViGGO (Juraska, Bowden and Walker, 2019) is licensed CC BY-SA 4.0."""

import csv
import io
import json
import sys
from pathlib import Path

import vsq_data as D
import vsq_reduce as R

FILES = {"train": "train.csv", "dev": "validation.csv", "test": "test.csv"}
FROZEN = Path(__file__).with_name("vsq_items.json")


def rows(path):
    return list(csv.DictReader(io.StringIO(Path(path).read_text(encoding="utf-8-sig"), newline="")))


def examples(train):
    """One training row for each function, the first of a fixed order. The described prompt shows them to the untrained model, and nobody trains on them."""
    out = {}
    for it in D.ordered(train, "examples"):
        out.setdefault(D.meaning(it["meaning"])[0], it)
    return [out[f] for f in D.FUNCTIONS if f in out]


def build(folder):
    """(the items, an account of them)"""
    out, account = {}, {"left out": {}}
    for part, name in FILES.items():
        got = [D.item(r, part) for r in rows(Path(folder) / name)]
        out[part], why = [it for it, _ in got if it], [w for _, w in got if w]
        account["left out"][part] = {w: why.count(w) for w in sorted(set(why))}
    tested = {it["structure"] for it in out["test"] if not D.label(it["meaning"])}         # the published split repeats a few; the test keeps them
    account["left out"]["dev"]["its meaning is in the test"] = sum(it["structure"] in tested for it in out["dev"])
    out["dev"] = [it for it in out["dev"] if it["structure"] not in tested]
    out["train"], account["left out of training"] = D.apart(out["train"], out["dev"] + out["test"])
    out["examples"] = examples(out["train"])
    R.require(len(out["examples"]) == len(D.FUNCTIONS), "a function has no training sentence")
    shown = {it["id"] for it in out["examples"]}
    out["train"] = [it for it in out["train"] if it["id"] not in shown]
    account.update(items={p: len(v) for p, v in out.items()}, structures={p: len({it["structure"] for it in v}) for p, v in out.items()},
                   digests={p: D.digest(v) for p, v in out.items()},
                   ids_unique=len({it["id"] for p in FILES for it in out[p]}) == sum(len(out[p]) for p in FILES))
    R.require(account["ids_unique"], "two rows have one id")
    R.require(len(out["train"]) >= R.STEPS * R.ROWS_A_STEP, "too few training rows")
    return out, account


def frozen(folder, path=FROZEN):
    out, account = build(folder)
    want = R.read(path)
    R.require(account["digests"] == want["digests"], f"not the frozen items: {[p for p in want['digests'] if account['digests'].get(p) != want['digests'][p]]}")
    return out


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        print(json.dumps(build(sys.argv[2])[1], indent=1))
    else:
        Path(sys.argv[3]).write_text(json.dumps(frozen(sys.argv[2]), ensure_ascii=False), encoding="utf-8")
