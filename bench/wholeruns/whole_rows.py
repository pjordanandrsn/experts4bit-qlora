# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The files that every side and the scorer read, made before any clock starts (bench/fullpass/WHOLERUNS-PREREG.md).

    python whole_rows.py DATA_FOLDER TOKENIZER_FOLDER --out FOLDER

``rows-N.jsonl``: the first N training rows of the frozen set, with ``input_ids``, ``attention_mask`` and ``labels``. All three sides read this one form.
``items.json``: the development items with their loss rows, the test items, and the prompts of both. Every part is held against its frozen digest."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent)]
sys.path.append(str(ROOT))

from whole_sides import EXAMPLES, SHORT, TRIAL, require  # noqa: E402

from bench.fullpass import fullpass_set as F  # noqa: E402
from bench.sapi import sapi_select as S  # noqa: E402


def make(folder, tokenizer, tk, doc=None, frozen=None):
    """(training rows, what the scorer needs)."""
    doc, frozen = doc or json.loads(F.SET.read_text(encoding="utf-8")), frozen or json.loads(S.IDS.read_text(encoding="utf-8"))
    made = F.build(folder, tokenizer, doc, tk=tk, frozen=frozen)
    _, parts = F.load(folder, frozen)
    form, development = doc["template"]["form"], parts["test"]
    require(not {it["id"] for it in development} & ({r["id"] for r in made["train"]} | {p["id"] for p in made["held"]} | {p["id"] for p in made["calibration"]}), "a development item is in another part")
    rows = [{"input_ids": r["input_ids"], "attention_mask": [1] * len(r["input_ids"]), "labels": r["labels"]} for r in made["train"]]
    return rows, {"development": [{"id": it["id"], "input_ids": F.ids(tk, F.prompt(form, it))} for it in development],
                  "development_rows": [F.encode(tk, form, it) for it in development], "held": made["held"], "untrained_also": made["untrained_also"],
                  "items": {**made["items"], **{it["id"]: it for it in development}}}


def write(rows, items, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for n in (TRIAL, SHORT, EXAMPLES):
        (out / f"rows-{n}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:n]), encoding="utf-8")
    (out / "items.json").write_text(json.dumps(items), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("tokenizer", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    o = ap.parse_args(argv)
    from tokenizers import Tokenizer
    rows, items = make(o.data, o.tokenizer, Tokenizer.from_file(str(o.tokenizer / "tokenizer.json")))
    write(rows, items, o.out)
    print(f"{len(rows)} training rows, {len(items['development'])} development items, {len(items['held'])} test items, all as frozen")
    return 0


if __name__ == "__main__":
    sys.exit(main())
