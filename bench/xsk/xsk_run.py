# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""XSK's measurement on one prepared host, offline, no retries (XSK-PREREG.md).

    launch    this checkout, its stack, the card, both snapshots, the two adapter files and the prompts, before any weight is loaded
    a model   the package trainer up to its first evaluation, where every adapter is zero: the 800 API calls in chat form. Then the
              adapter HSR trained on SQL is copied in, and the same model answers the same calls again.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from bench.hsr import hsr_run
from bench.sapi import sapi_run as sapi
from bench.sapi.sapi_data import digest as items_digest
from bench.sapi.sapi_reduce import require
from bench.xsk import xsk_reduce as rule

ROOT = Path(__file__).resolve().parents[2]
SEED = 11                                       # HSR's: the adapters are this seed's


def prompts_digest(tok, items):
    """One digest of every prompt's token ids and of the ids that end or pad an answer."""
    ids = [tok(sapi.text_prompt(tok, it, rule.FORM), add_special_tokens=False)["input_ids"] for it in items[rule.TASK]["test"]]
    return hashlib.sha256(json.dumps([ids, tok.eos_token_id, tok.pad_token_id]).encode()).hexdigest()


def read_items(path):
    """The items, and the digests of the two parts a model reads. Another item, or another reference for one, is refused here."""
    items = json.loads(path.read_text())
    seen = {k: items_digest(items[k.split("-")[0]][k.split("-")[1]]) for k in rule.frozen_items()}
    require(seen == rule.frozen_items(), "not SAPI's frozen items")
    return items, seen


def measure(torch, train, name, items, seen, args):
    """Both arms of one model. The held-out SQL loss is read in each: it says whether the adapter is the trained one and is in use."""
    began, held, read_loss, digest = time.monotonic(), {}, train.eval_loss, sapi.sha(args.adapter)
    require(digest == rule.ADAPTERS[name]["sha256"], "not the registered adapter")

    def before(model, tok):
        from experts4bit_qlora.lora import ExpertsLoRA

        mods = [m for m in model.modules() if isinstance(m, ExpertsLoRA)]
        held.update(hsr_run.bound(model, name, args.snapshot), prompts_sha256=prompts_digest(tok, items),
                    fused=all(hasattr(m, "_e4b_train_ref") for m in mods), adapter_sha256=digest, items=seen, loss={})
        val = sapi.encode(tok, items["sql"]["val"], train.SEQ)
        for arm in rule.ARMS:
            if arm == "sql":
                sapi.load(torch, model, torch.load(args.adapter, weights_only=True, map_location="cpu"))
            held["loss"][arm] = read_loss(model, val)
            print(f"{name}-{arm}: held-out SQL loss {held['loss'][arm]:.4f}", flush=True)
            sapi.one_pass(torch, model, tok, items[rule.TASK]["test"], rule.FORM, f"{name}-{arm}", args, batch=rule.BATCH, name=f"{name}-{arm}")
        raise sapi.Built

    try:
        sapi.drive(torch, train, "sql", items, args, before)
    except sapi.Built:
        pass
    sapi.write(args.out / f"model-{name}.json", dict(held, schema=rule.SCHEMA, model=name, wall_s=time.monotonic() - began))


def worker(args):
    with tempfile.TemporaryDirectory(prefix="xsk-") as scratch:
        hsr_run.environment(SEED, args.snapshot, Path(scratch))
        import torch

        from experts4bit_qlora import train

        measure(torch, train, args.model, *read_items(args.items), args)


def launch(args):
    """What can be known before the weights are loaded."""
    from transformers import AutoTokenizer

    (items, seen), where = read_items(args.items), {"whole": args.whole, "cut": args.cut}
    return dict(hsr_run.stack(), schema=rule.SCHEMA, ids_sha256=rule.ids_sha(), items=seen,
                snapshots={k: {"revision": p.name, "config_sha256": sapi.sha(p / "config.json")} for k, p in where.items()},
                adapters={k: sapi.sha(args.adapters / f"last-{k}-{SEED}.pt") for k in where},
                prompts={k: prompts_digest(AutoTokenizer.from_pretrained(p), items) for k, p in where.items()})


def models(args, call):
    """Both models in order, each only if it fits the time left. A process that fails ends the run, and the record says so."""
    walls = []
    for name in rule.MODELS:
        left, need = args.deadline - time.time() - rule.RESERVE, rule.need_s(walls)
        print(f"{name}: {left:.0f}s left, {need:.0f}s needed", flush=True)
        if left < need:
            sapi.write(args.out / "stop.json", {"schema": rule.SCHEMA, "reason": "time", "model": name, "left_s": left})
            return
        try:
            call(name, ["--model", name, "--snapshot", getattr(args, name), "--adapter", args.adapters / f"last-{name}-{SEED}.pt"], left)
        except subprocess.SubprocessError as e:
            sapi.write(args.out / "stop.json", {"schema": rule.SCHEMA, "reason": "failed", "model": name, "said": type(e).__name__})
            raise
        walls.append(rule.read(args.out / f"model-{name}.json")["wall_s"])


def run(args):
    """The launch check and the models, every step in its own process: this one never touches the card."""
    (args.out / "passes").mkdir(parents=True)

    def call(name, more, seconds):
        cmd = [sys.executable, "-m", "bench.xsk.xsk_run", "--items", args.items, "--out", args.out, *more]
        with (args.out / f"{name}.log").open("x") as log:
            subprocess.run([str(x) for x in cmd], check=True, stdout=log, stderr=subprocess.STDOUT, timeout=seconds, cwd=ROOT)

    try:
        call("launch", ["--launch", "--whole", args.whole, "--cut", args.cut, "--adapters", args.adapters], 600)
        rule.launched(args.out)
        models(args, call)
    finally:
        doc = rule.reduce_dir(args.out)
        sapi.write(args.out / "verdict.json", doc)
        print(doc["verdict"], flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--items", "--out"):
        p.add_argument(name, required=True, type=Path)
    for name in ("--whole", "--cut", "--adapters", "--snapshot", "--adapter"):
        p.add_argument(name, type=Path)
    p.add_argument("--deadline", type=int)
    p.add_argument("--launch", action="store_true")
    p.add_argument("--model", choices=rule.MODELS)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    for k, v in vars(a).items():
        if isinstance(v, Path):
            setattr(a, k, v.absolute())
    a.device, a.cap = "cuda", rule.base.CAP
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    if a.launch:
        sapi.write(a.out / "launch.json", launch(a))
    else:
        worker(a) if a.model else run(a)


if __name__ == "__main__":
    main()
