# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""NMOE on one prepared host: four models answer SAPI's test items, one process each, offline, no training (NMOE-PREREG.md).

    orig256    the original checkpoint. It settles the batch size, and answers its first items twice, to see how steady the scores are.
    rec128     the released Nested-MoE checkpoint cut to its first 128 experts per layer.
    razor128   the original cut to RAZOR's published 128 experts per layer. The control: same size, no recovery.
    rec256     the released checkpoint uncut. It decides nothing.

The models are loaded, patched and scored by SAPI's code: the package trainer runs up to its first evaluation, where the
untrained adapters are zero, and is stopped there.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from itertools import chain
from pathlib import Path

from bench.nmoe import nmoe_cut
from bench.nmoe import nmoe_reduce as rule
from bench.sapi import sapi_run as sapi
from bench.sapi.sapi_reduce import require

ROOT = Path(__file__).resolve().parents[2]


def prompts_digest(tok, items):
    """One digest of every prompt's token ids and of the ids that end or pad an answer."""
    ids = [tok(sapi.text_prompt(tok, it, rule.FORM), add_special_tokens=False)["input_ids"] for t in rule.TASKS for it in items[t]["test"]]
    return hashlib.sha256(json.dumps([ids, tok.eos_token_id, tok.pad_token_id]).encode()).hexdigest()


def bound(model, arm, snapshot):
    """What was loaded, read from the modules themselves. A hard stop, before any answer, unless both stacks and the router of
    every layer hold the config's expert count: the loader does not compare the stacks with the config (#2325)."""
    from experts4bit_qlora.lora import ExpertsLoRA

    mods = [m for m in model.modules() if isinstance(m, ExpertsLoRA)]
    gates = [m for n, m in model.named_modules() if n.endswith("mlp.gate")]
    config = json.loads((snapshot / "config.json").read_text())
    made = snapshot / "cut.json"
    frozen = [t for m in mods for t in chain(m.base.parameters(), m.base.buffers())]
    doc = {"schema": rule.SCHEMA, "arm": arm, "experts": [m.base.gate_up_proj.shape[0] for m in mods],
           "router_rows": [g.weight.shape[0] for g in gates], "config_experts": config.get("text_config", config)["num_experts"],
           "fused": bool(mods) and all(hasattr(m, "_e4b_train_ref") for m in mods),
           "expert_bytes": sum(t.numel() * t.element_size() for t in frozen),
           "config_sha256": None if made.exists() else nmoe_cut.sha(snapshot / "config.json"),
           "cut": json.loads(made.read_text()) if made.exists() else None}
    n = rule.EXPERTS[arm]
    require(doc["experts"] == [n] * rule.MODULES == doc["router_rows"] and doc["config_experts"] == n
            and all(m.base.num_experts == m.base.down_proj.shape[0] == n for m in mods), "not the arm's expert count")
    return doc


def settled_batch(torch, model, tok, items, args):
    """The first registered batch size whose longest prompts fit the card. Asked of the largest model, before any answer."""
    every = [it for t in rule.TASKS for it in items[t]["test"]]
    every.sort(key=lambda it: -len(tok(sapi.text_prompt(tok, it, rule.FORM), add_special_tokens=False)["input_ids"]))
    for batch in rule.BATCHES:
        try:
            sapi.complete(torch, model, tok, every[:batch], rule.FORM, batch=batch, cap=2, device=args.device)
            return batch
        except torch.cuda.OutOfMemoryError:
            print(f"a batch of {batch} does not fit", flush=True)
        if args.device == "cuda":
            torch.cuda.empty_cache()
    raise rule.base.Void("no registered batch size fits the card")


def measure(torch, train, items, args):
    began, held = time.monotonic(), {}

    def before(model, tok):
        held.update(bound(model, args.arm, args.snapshot), prompts_sha256=prompts_digest(tok, items))
        if args.device == "cuda":
            held["allocated"] = torch.cuda.memory_allocated()
        batch = held["batch"] = args.batch or settled_batch(torch, model, tok, items, args)
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for t in rule.TASKS:
            sapi.one_pass(torch, model, tok, items[t]["test"], rule.FORM, args.arm, args, batch=batch)
        if args.arm == rule.ARMS[0]:
            for t in rule.TASKS:
                sapi.one_pass(torch, model, tok, items[t]["test"][:rule.REPEAT], rule.FORM, args.arm, args,
                              batch=batch // 2, name=f"repeat-{rule.FORM}-{t}")
        if args.device == "cuda":
            held["peak"] = torch.cuda.max_memory_allocated()
        raise sapi.Built

    try:
        sapi.drive(torch, train, "sql", items, args, before)
    except sapi.Built:
        pass
    sapi.write(args.out / f"arm-{args.arm}.json", dict(held, wall_s=time.monotonic() - began))


def worker(args):
    with tempfile.TemporaryDirectory(prefix="nmoe-") as scratch:
        sapi.environment("sql", args.snapshot, Path(scratch))
        import torch

        from experts4bit_qlora import train

        measure(torch, train, json.loads(args.items.read_text()), args)


def models(args, items):
    """The two checkpoints, the two kept lists, and the prompts each checkpoint's own tokenizer makes."""
    from transformers import AutoTokenizer

    def one(folder):
        return {"revision": folder.name, "config_sha256": nmoe_cut.sha(folder / "config.json")}
    return {"original": one(args.original), "nested": one(args.nested), "ids_sha256": rule.ids_sha(),
            "keep": {"rec128": nmoe_cut.sha(args.nested / "expert_order.json"), "razor128": nmoe_cut.sha(args.razor)},
            "prompts": {k: prompts_digest(AutoTokenizer.from_pretrained(getattr(args, k)), items) for k in ("original", "nested")}}


def stack():
    """This checkout, what is installed, and the card."""
    from importlib import metadata

    import torch

    import experts4bit_qlora

    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, check=True, capture_output=True, text=True, timeout=60).stdout.strip()
    source = ROOT / "experts4bit_qlora"
    require(Path(experts4bit_qlora.__file__).resolve().parent == source, "e4b is imported from somewhere else")
    require(not git("status", "--porcelain"), "the checkout has changes")
    require(torch.cuda.device_count() == 1, "not exactly one card")
    versions = {k: metadata.version(k) for k in rule.PINS["versions"]}
    versions["torch"] = str(torch.__version__)
    kernel = json.loads(metadata.distribution("grouped-nf4-gemm").read_text("direct_url.json") or "{}")
    return {"head": git("rev-parse", "HEAD"), "main": git("merge-base", "HEAD", "origin/main"),
            "tree": git("rev-parse", "HEAD:experts4bit_qlora"), "package_sha256": sapi.lin.files_digest(source)[0],
            "kernel": kernel["vcs_info"]["commit_id"], "versions": versions, "gpu": torch.cuda.get_device_name(0),
            "gpu_bytes": torch.cuda.get_device_properties(0).total_memory}


def command(args, arm, snapshot=None, batch=None):
    out = [sys.executable, "-m", "bench.nmoe.nmoe_run", "--arm", arm, "--items", args.items, "--out", args.out]
    extra = {"--snapshot": snapshot, "--batch": batch} if snapshot else {k: getattr(args, k[2:]) for k in ("--original", "--nested", "--razor")}
    return [str(x) for x in out + [y for kv in extra.items() if kv[1] for y in kv]]


def arms(args, call):
    """The arms in order, each only if it fits the time left. ``call(arm, snapshot, batch, seconds)`` runs one."""
    whole = {"orig256": args.original, "rec256": args.nested}
    cuts = {"rec128": (args.nested, args.nested / "expert_order.json"), "razor128": (args.original, args.razor)}
    walls, batch = [], None

    def left():
        return args.deadline - time.time() - rule.RESERVE

    def time_for(arm, cut):
        now = left()
        if now < rule.need_s(walls, cut):
            sapi.write(args.out / "price.json", {"schema": rule.SCHEMA, "next": arm, "cut": cut, "left_s": now})
            return False
        return True

    for arm in rule.ARMS:
        if not time_for(arm, arm in cuts):
            return
        snapshot = whole.get(arm)
        if snapshot is None:
            snapshot, began = args.scratch / arm, time.monotonic()
            made = nmoe_cut.cut(cuts[arm][0], snapshot, cuts[arm][1], rule.EXPERTS[arm])
            print(arm, json.dumps(made, sort_keys=True), f"{time.monotonic() - began:.0f}s", flush=True)
            if not time_for(arm, False):
                return
        try:
            call(arm, snapshot, batch, left())
        except subprocess.SubprocessError as e:
            if arm in rule.DECIDING:
                raise
            print(f"{arm} gave no reading and decides nothing: {type(e).__name__}", flush=True)
            return
        if arm in cuts:
            shutil.rmtree(snapshot)                                 # this run's own copy; the disk holds one cut at a time
        told = rule.read(args.out / f"arm-{arm}.json")
        walls.append(told["wall_s"])
        if arm == rule.ARMS[0]:
            batch = told["batch"]
            if not rule.original(args.out, rule.base.frozen_ids(), batch)[1]["ok"]:
                return


def run(args):
    """The launch check and the arms, each in its own process: this one never touches the card, so it holds none of its memory."""
    (args.out / "passes").mkdir(parents=True)
    args.scratch.mkdir(parents=True, exist_ok=True)

    def call(arm, snapshot, batch, seconds):
        with (args.out / f"{arm}.log").open("x") as log:
            subprocess.run(command(args, arm, snapshot, batch), check=True, stdout=log, stderr=subprocess.STDOUT, timeout=seconds, cwd=ROOT)

    try:
        call("launch", None, None, 300)
        rule.launched(args.out)
        arms(args, call)
    finally:
        doc = rule.reduce_dir(args.out)
        sapi.write(args.out / "verdict.json", doc)
        print(doc["verdict"], flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--items", "--out"):
        p.add_argument(name, required=True, type=Path)
    for name in ("--original", "--nested", "--razor", "--scratch", "--snapshot"):
        p.add_argument(name, type=Path)
    p.add_argument("--deadline", type=int)
    p.add_argument("--batch", type=int, choices=rule.BATCHES)
    p.add_argument("--arm", choices=("launch", *rule.ARMS))
    return p


if __name__ == "__main__":
    a = parser().parse_args()
    for k, v in vars(a).items():
        if isinstance(v, Path):
            setattr(a, k, v.absolute())
    a.device, a.cap = "cuda", rule.base.CAP
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    if a.arm == "launch":
        sapi.write(a.out / "launch.json", dict(stack(), **models(a, json.loads(a.items.read_text())), schema=rule.SCHEMA))
    else:
        worker(a) if a.arm else run(a)
