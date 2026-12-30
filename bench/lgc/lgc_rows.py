# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The card test's rows: tool-calling items as a reader's chat file, rebuilt from pinned ids or not at all.

``lgc_ids.json`` holds ids and digests only. The items are REUSED: they are the frozen items of an earlier test of experts4bit-qlora
(``bench/sapi/sapi_ids.json``), which share no question, near copy or function name between its parts, and earlier lanes have read them.
Nothing was chosen on them for this test: each part here is a run of its part there, in the order frozen there (``PARTS``), and the 250
training items between ``train`` and ``screen`` are not used. ``held`` and ``scored`` share nothing with any other part (``shared``);
``screen`` is for timing alone, and what it shares with ``train`` is not checked.
``sapi_data.py`` beside this file is that test's own reader and scorer as it was then, pinned here by its hash. The one in ``bench/sapi`` has changed since.

    python lgc_rows.py --freeze DATA_JSON SAPI_IDS      once, before registration
    python lgc_rows.py DATA_JSON OUT_DIR                on the box: writes train.jsonl, screen.jsonl, held.jsonl, scored.jsonl"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IDS = HERE / "lgc_ids.json"
SOURCE = {"dataset": "Team-ACE/ToolACE", "file": "data.json", "revision": "6bda777c88d21e5a204703c1ee45597a8fa4f734",
          "sha256": "ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e"}
SCORER_SHA256 = "09f99cdccd48c38a091961b28dc2b8c41b24208ababd3c5486517e70033686fd"
#: part: (the earlier test's part, from, to)
PARTS = {"train": ("train", 0, 1750),           # 844 rows of 1,024 tokens, 106 updates: above 100, so the second way in line is tried
         "screen": ("train", 2000, 2300),       # rows of the same shapes for the hand-set ways; never trained on in the scored runs
         "held": ("val", 0, 64),                # the held-out loss
         "scored": ("test", 0, 100)}            # the tool calls


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scorer():
    """The earlier test's module, refused unless it is that file."""
    here = next((d for d in (HERE, HERE.parent / "sapi") if (d / "sapi_data.py").exists()), HERE)       # flat on the box, in the tree elsewhere
    if sha256(here / "sapi_data.py") != SCORER_SHA256:
        raise SystemExit("sapi_data.py is not the pinned file")
    sys.path.insert(0, str(here))
    import sapi_data

    return sapi_data


def chat(D, item) -> dict:
    """One line of a reader's file."""
    return {"messages": [{"role": "user", "content": D.prompt(item)}, {"role": "assistant", "content": item["reference"]}]}


def lines(D, items) -> bytes:
    return "".join(json.dumps(chat(D, it), ensure_ascii=False) + "\n" for it in items).encode()


def items(data_json, ids: dict) -> dict:
    """``{part: [item]}``; every item answered by its own reference, or the scorer reads this file differently here."""
    if sha256(data_json) != SOURCE["sha256"]:
        raise SystemExit("the dataset file is not the pinned one")
    D, raw = scorer(), json.loads(Path(data_json).read_text(encoding="utf-8"))
    out = {p: [D.api_item(int(i[4:]), raw[int(i[4:])])[0] for i in v] for p, v in ids.items()}
    if any(it is None or D.score_api(it, it["reference"])[0] != 1 for v in out.values() for it in v):
        raise SystemExit("an item does not read here as it did when it was frozen")
    return out


def shared(D, parts: dict) -> list:
    """What a held-out part shares with any other part: a question, a function name or a near copy. Empty when all is well."""
    keys = {p: set().union(*map(D.keys, v)) for p, v in parts.items()}
    grams = {p: [D._grams(it["question"]) for it in v] for p, v in parts.items()}
    return [f"{a} and {b}" for a in ("held", "scored") for b in parts if a != b
            and (keys[a] & keys[b] or any(D.alike(g, grams[b]) for g in grams[a]))]


def freeze(data_json, sapi_ids) -> dict:
    theirs = json.loads(Path(sapi_ids).read_text())["items"]["api"]
    ids = {p: theirs[part]["ids"][a:b] for p, (part, a, b) in PARTS.items()}
    D, parts = scorer(), items(data_json, ids)
    if shared(D, parts):
        raise SystemExit(f"parts are not apart: {shared(D, parts)}")
    doc = {"schema": "lgc-rows/1", "source": SOURCE, "taken_from": {"file": "bench/sapi/sapi_ids.json", "sha256": sha256(sapi_ids)},
           "parts": {p: {"ids": ids[p], "sha256": hashlib.sha256(lines(D, v)).hexdigest()} for p, v in parts.items()}}
    IDS.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n")
    return doc


def build(data_json, out_dir) -> dict:
    """Write the four files; refuse if one differs from the frozen one by a byte."""
    frozen = json.loads(IDS.read_text())["parts"]
    D, out = scorer(), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for part, v in items(data_json, {p: f["ids"] for p, f in frozen.items()}).items():
        body = lines(D, v)
        if hashlib.sha256(body).hexdigest() != frozen[part]["sha256"]:
            raise SystemExit(f"{part}.jsonl is not the frozen one")
        (out / f"{part}.jsonl").write_bytes(body)
    return {p: str(out / f"{p}.jsonl") for p in frozen}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--freeze"]:
        print({p: (len(v["ids"]), v["sha256"][:12]) for p, v in freeze(*sys.argv[2:4])["parts"].items()})
    else:
        print(json.dumps(build(*sys.argv[1:3])))
