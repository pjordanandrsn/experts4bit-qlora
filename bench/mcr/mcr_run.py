# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""MCR on one prepared host: the original and its 128-expert cut answer four math and code tests and SAPI's first items, one
process each, offline, no training (MCR-PREREG.md). ``--reading code`` reads Amendment 2's two code tests in their place.

    orig256    the original checkpoint. It settles each test's batch size, and answers the first items of the new tests twice.
    razor128   the original cut to RAZOR's published 128 experts per layer.

The models are loaded, patched and cut by SAPI's and NMOE's code: the package trainer runs up to its first evaluation, where
the untrained adapters are zero, and is stopped there. A code answer is run when it is scored, so the launch check records
what secrets a program started here could read, and the verdict is VOID unless that list is empty.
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
from pathlib import Path

from bench.mcr import mcr_data as D
from bench.mcr import mcr_reduce as rule
from bench.nmoe import nmoe_cut
from bench.nmoe import nmoe_run as N
from bench.sapi import sapi_data as S
from bench.sapi import sapi_run as sapi
from bench.sapi.sapi_reduce import Void, require

ROOT = Path(__file__).resolve().parents[2]


def six_tests():
    """Give SAPI's generation loop the prompts, the early stop and the scorers of all six tests. Only the processes that
    answer call this: importing this module changes nothing for SAPI's own runs."""
    sapi.D = D.BOTH


def work(items, more):
    """Each test's items, in the order of the passes: SAPI's first items, then the reading's new tests."""
    return dict({t: items[t]["test"][:rule.CONTROL_N] for t in rule.CONTROL}, **{t: more[t] for t in D.TASKS})


def prompts_digest(tok, todo):
    """One digest of every prompt's token ids and of the ids that end or pad an answer."""
    ids = [tok(sapi.text_prompt(tok, it, rule.FORM), add_special_tokens=False)["input_ids"] for t in rule.ALL for it in todo[t]]
    return hashlib.sha256(json.dumps([ids, tok.eos_token_id, tok.pad_token_id]).encode()).hexdigest()


def answered(torch, model, tok, rows, task, args):
    """One test, in the first registered batch size that fits the card. The cut is given the original's."""
    args.cap = D.CAPS[task]
    for batch in ([args.batches[task]] if args.batches else rule.BATCHES):
        try:
            sapi.one_pass(torch, model, tok, rows, rule.FORM, args.arm, args, batch=batch)
            return batch
        except torch.cuda.OutOfMemoryError:
            print(f"{task}: a batch of {batch} does not fit", flush=True)
            if args.device == "cuda":
                torch.cuda.empty_cache()
    raise Void(f"{task}: no registered batch size fits the card")


def measure(torch, train, items, more, args):
    six_tests()
    began, held, todo = time.monotonic(), {}, work(items, more)

    def before(model, tok):
        held.update(N.bound(model, args.arm, args.snapshot), prompts_sha256=prompts_digest(tok, todo))
        if args.device == "cuda":
            held["allocated"] = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        held["batches"] = {t: answered(torch, model, tok, todo[t], t, args) for t in rule.ALL}
        if args.arm == rule.ARMS[0]:
            for t in D.TASKS:
                args.cap = D.CAPS[t]
                sapi.one_pass(torch, model, tok, todo[t][:rule.REPEAT], rule.FORM, args.arm, args,
                              batch=held["batches"][t] // 2, name=f"repeat-{rule.FORM}-{t}")
        if args.device == "cuda":
            held["peak"] = torch.cuda.max_memory_allocated()
        raise sapi.Built

    try:
        sapi.drive(torch, train, "sql", items, args, before)
    except sapi.Built:
        pass
    sapi.write(args.out / f"arm-{args.arm}.json", dict(held, wall_s=time.monotonic() - began))


def worker(args):
    with tempfile.TemporaryDirectory(prefix="mcr-") as scratch:
        sapi.environment("sql", args.snapshot, Path(scratch))
        import torch

        from experts4bit_qlora import train

        measure(torch, train, json.loads(args.items.read_text()), json.loads(args.more.read_text()), args)


def launch(args):
    """This checkout, the stack, the card, the checkpoint, the kept list, the items and the prompts, before any arm is paid
    for; and what a program started here could read that it should not."""
    from transformers import AutoTokenizer

    six_tests()
    items, more = json.loads(args.items.read_text()), json.loads(args.more.read_text())
    frozen = json.loads(rule.IDS.read_text(encoding="utf-8"))["items"]
    require(all(S.digest(more[t]) == frozen[t]["sha256"] for t in D.TASKS), "the new items are not the frozen ones")
    sapi.write(args.out / "launch.json", dict(
        N.stack(), **({"reading": rule.READING} if rule.READING != "first" else {}),
        schema=rule.SCHEMA, keep=nmoe_cut.sha(args.razor), ids_sha256=rule.nmoe.ids_sha(), more_sha256=rule.more_sha(),
        original={"revision": args.original.name, "config_sha256": nmoe_cut.sha(args.original / "config.json")},
        prompts=prompts_digest(AutoTokenizer.from_pretrained(args.original), work(items, more)), secrets=D.secrets_visible()))


def command(args, arm, snapshot=None, batches=None):
    out = [sys.executable, "-m", "bench.mcr.mcr_run", "--arm", arm, "--items", args.items, "--more", args.more, "--out", args.out,
           "--reading", rule.READING]
    extra = ({"--snapshot": snapshot, "--batches": json.dumps(batches, sort_keys=True) if batches else None} if snapshot
             else {"--original": args.original, "--razor": args.razor})
    return [str(x) for x in out + [y for kv in extra.items() if kv[1] for y in kv]]


def arms(args, call):
    """The original, then the cut if the original can carry a comparison and the time is there. ``call(arm, snapshot,
    batches, seconds)`` runs one arm."""
    first, cut = rule.ARMS

    def left():
        return args.deadline - time.time() - rule.RESERVE

    require(left() >= rule.need_s([]), "no time for the first arm")
    call(first, args.original, None, left())
    told, ids = rule.read(args.out / f"arm-{first}.json"), rule.frozen_ids()
    ran = rule.passes(args.out, first, ids, told["batches"])
    if not rule.readable(ran, rule.repeats(args.out, ids, told["batches"]))["ok"]:
        return
    if left() < rule.need_s([told["wall_s"]]):
        sapi.write(args.out / "price.json", {"schema": rule.SCHEMA, "next": cut, "left_s": left()})
        return
    args.scratch.mkdir(parents=True, exist_ok=True)
    snapshot, began = args.scratch / cut, time.monotonic()
    made = nmoe_cut.cut(args.original, snapshot, args.razor, rule.EXPERTS[cut])
    print(cut, json.dumps(made, sort_keys=True), f"{time.monotonic() - began:.0f}s", flush=True)
    call(cut, snapshot, told["batches"], left())
    shutil.rmtree(snapshot)                                     # this run's own copy


def run(args):
    """The launch check and the two arms, each in its own process: this one never touches the card."""
    (args.out / "passes").mkdir(parents=True)

    def call(arm, snapshot, batches, seconds):
        with (args.out / f"{arm}.log").open("x") as log:
            subprocess.run(command(args, arm, snapshot, batches), check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=seconds, cwd=ROOT)

    try:
        call("launch", None, None, 600)
        rule.launched(args.out)
        arms(args, call)
    finally:
        doc = rule.reduce_dir(args.out)
        sapi.write(args.out / "verdict.json", doc)
        print(doc["verdict"], flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--items", "--more", "--out"):
        p.add_argument(name, required=True, type=Path)
    for name in ("--original", "--razor", "--scratch", "--snapshot"):
        p.add_argument(name, type=Path)
    p.add_argument("--deadline", type=int)
    p.add_argument("--batches", type=json.loads)
    p.add_argument("--arm", choices=("launch", *rule.ARMS))
    p.add_argument("--reading", choices=tuple(D.READINGS), default="first")
    return p


if __name__ == "__main__":
    a = parser().parse_args()
    for k, v in vars(a).items():
        if isinstance(v, Path):
            setattr(a, k, v.absolute())
    a.device, a.cap = "cuda", None
    rule.use(a.reading)
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    if a.arm == "launch":
        launch(a)
    else:
        worker(a) if a.arm else run(a)
