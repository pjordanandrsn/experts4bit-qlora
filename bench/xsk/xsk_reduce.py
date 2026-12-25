# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""XSK's verdict from its evidence directory (XSK-PREREG.md). Standard library only; every gate fails closed. The pass files are written and
checked by SAPI's code, so the whole directory carries its schema."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from bench.hsr import hsr_reduce as hsr
from bench.sapi import sapi_reduce as base
from bench.sapi.sapi_reduce import number, read, require

SCHEMA, MODELS, MODULES = base.SCHEMA, hsr.MODELS, base.MODULES
ARMS = ("base", "sql")                          # without the adapter, then with it: one process, one loaded model
TASK, FORM, BATCH, N_TEST = "api", "chat", 32, base.N_TEST
LINE = 40                                       # of 800 items: 5 points
RESERVE, FIRST_S, SLOWER = 300, 2400, 1.25      # seconds, seconds for the first model, allowance on it for the second

# The last adapters of HSR's seed 11, by digest, and the losses HSR recorded for them on the 64 held-out SQL rows.
ADAPTERS = {"whole": {"sha256": "fd6a5942f25b21468c83cee188893418dd4a4af24d8e19f76d290f05869100de", "base": 0.5874883458018303, "sql": 0.13951801454822998},
            "cut": {"sha256": "10f716472da8aaef39723d23493a8cae6fb9eb34ff5da4f023d7139cfb2eca77", "base": 0.5059685301966965, "sql": 0.141610644182947}}
CLOSE = 0.01                                    # nats a loss may differ from the recorded one
PINS = {"tree": "45c8e21b547f45e611eee689ff454472b83aa5ee", "package_sha256": "0db8b17a91380a8b398a3cef6b87403585d13297c74994812b82b853a3c1547b", "kernel": base.PINS["kernel"], "versions": base.PINS["versions"]}


IDS = Path(base.__file__).with_name("sapi_ids.json")


def ids_sha():
    return hashlib.sha256(IDS.read_bytes()).hexdigest()


def frozen_items():
    """SAPI's frozen digests of the two parts a model reads. They cover the references too, which no prompt shows."""
    told = json.loads(IDS.read_text(encoding="utf-8"))["items"]
    return {f"{t}-{part}": told[t][part]["sha256"] for t, part in ((TASK, "test"), ("sql", "val"))}


def need_s(walls):
    """Seconds the next model needs."""
    return SLOWER * max(walls) if walls else FIRST_S


def launched(out):
    """What the run recorded about itself before any answer, against the pins. Both tokenizers must give the same prompts."""
    doc = read(out / "launch.json")
    want = dict(PINS, snapshots=hsr.SNAPSHOTS, ids_sha256=ids_sha(), items=frozen_items(), adapters={m: a["sha256"] for m, a in ADAPTERS.items()})
    require(all(doc.get(k) == v for k, v in want.items()), "launch: a pin differs")
    require(re.fullmatch(r"[0-9a-f]{40}", str(doc.get("head"))) and doc.get("gpu") == hsr.CARD and type(doc.get("gpu_bytes")) is int
            and hsr.CARD_BYTES[0] < doc["gpu_bytes"] < hsr.CARD_BYTES[1], "launch: head or card")
    seen = doc.get("prompts")
    require(isinstance(seen, dict) and set(seen) == set(MODELS) and len(set(seen.values())) == 1
            and re.fullmatch(r"[0-9a-f]{64}", str(seen["whole"])), "launch: prompts")
    return {k: doc[k] for k in ("head", "main", "gpu", "gpu_bytes", "prompts")}


def loaded(out, model, launch):
    """What the process held: the right model on the fused path, the registered prompts, and in each arm the loss HSR read there."""
    doc, n, want = read(out / f"model-{model}.json"), hsr.EXPERTS[model], ADAPTERS[model]
    require(doc.get("model") == model and doc.get("experts") == doc.get("router_rows") == [n] * MODULES
            and doc.get("expert_bytes") == hsr.nmoe.expert_bytes(n) and doc.get("fused") is True, f"{model}: not that model on that path")
    require(doc.get("prompts_sha256") == launch["prompts"][model] and doc.get("adapter_sha256") == want["sha256"]
            and doc.get("items") == frozen_items(), f"{model}: prompts, adapter or items")
    require(isinstance(doc.get("loss"), dict) and set(doc["loss"]) == set(ARMS) and number(doc.get("wall_s"), 0), f"{model}: record")
    for arm in ARMS:
        require(number(doc["loss"][arm], 0) and abs(doc["loss"][arm] - want[arm]) <= CLOSE, f"{model}-{arm}: not the loss HSR recorded")
    return doc


def lost(before, after):
    """What the adapter costs on the same items: items, points, the paired standard error, and answers that do not parse, also
    among the lost ones: a right answer that became unreadable is another fault than one that became wrong."""
    d, parses = base.paired(before, after), lambda r: r["why"] == base.GOOD[TASK]
    both = list(zip(before["rows"], after["rows"]))
    pairs = [(x["ok"], y["ok"]) for x, y in both]
    gone = [parses(y) for x, y in both if x["ok"] > y["ok"]]
    return {"right": {"base": sum(x for x, _ in pairs), "sql": sum(y for _, y in pairs)}, "lost_items": sum(x - y for x, y in pairs),
            "won": sum(y > x for x, y in pairs), "lost": len(gone), "lost_unread": gone.count(False), "lost_wrong": gone.count(True), "points": 100 * d["gain"], "se": 100 * d["se"],
            "unread": {k: sum(not parses(r) for r in p["rows"]) for k, p in (("base", before), ("sql", after))}}


def reduce(out):
    launch, ids, read_, walls = launched(out), base.frozen_ids()[TASK][:N_TEST], {}, []
    stop = read(out / "stop.json") if (out / "stop.json").exists() else None
    if stop:
        require(stop.get("model") in MODELS and stop.get("reason") in ("time", "failed"), "stop: record")
    for m in MODELS:
        if stop and stop["model"] == m:
            require(not any((out / f"model-{x}.json").exists() for x in MODELS[MODELS.index(m):]), "stop: evidence that does not belong beside it")
            if stop["reason"] == "time":
                require(number(stop.get("left_s")) and stop["left_s"] < need_s(walls), "stop: does not follow from the evidence")
            break
        held = loaded(out, m, launch)
        walls.append(held["wall_s"])
        passes = [base.a_pass(out, f"{m}-{a}", f"{m}-{a}", TASK, FORM, BATCH, ids) for a in ARMS]
        read_[m] = dict(lost(*passes), loss=held["loss"], wall_s=held["wall_s"])
    doc = {"schema": SCHEMA, "launch": launch, "models": read_, "line": LINE}
    if stop:
        doc["stop"] = stop
    over = [m for m, r in read_.items() if r["lost_items"] >= LINE]
    if over:
        return dict(doc, verdict="LOSS", which=over)
    return dict(doc, verdict="NO_LOSS" if len(read_) == len(MODELS) else "INCOMPLETE")


def reduce_dir(out):
    try:
        return reduce(Path(out))
    except hsr.FAULTS as e:
        return {"schema": SCHEMA, "verdict": "VOID", "why": f"{type(e).__name__}: {e}"}


def chance(points, lost_share=0.15, n=N_TEST):
    """The normal chance that a true loss of ``points`` is read as LOSS. ``lost_share``: share of items whose score changes at no loss."""
    p = points / 100
    se = math.sqrt((max(lost_share, abs(p)) - p * p) / n)
    return 0.5 * math.erfc((LINE / N_TEST - 0.5 / n - p) / se / math.sqrt(2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    print(json.dumps(reduce_dir(p.parse_args().evidence), indent=1, sort_keys=True))
