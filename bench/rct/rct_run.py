# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""RCT on one prepared host: RAZOR's published 128-expert checkpoint trained with SAPI's recipe, one process per task, offline,
no retries (RCT-PREREG.md).

    sql    the package trainer on SAPI's SQL rows under a memory cap, then, with the cap lifted, SAPI's SQL test.
    api    the same on the API rows and test. Not started when the SQL reading already rules WITHIN out.

Rows, trainer, recorder, generation and scoring are SAPI's code. Its full model, trained the same way, is the other arm."""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from itertools import chain
from pathlib import Path

from bench.nmoe import nmoe_run as nmoe
from bench.rct import rct_reduce as rule
from bench.sapi import sapi_run as sapi
from bench.sapi.sapi_reduce import require

ROOT = Path(__file__).resolve().parents[2]


class NoFit(Exception):
    """The trainer ran out of memory and was about to go on with a smaller token budget, which is another recipe."""


def cap(torch, on):
    """Limit what this process's allocator may reserve to the registered bytes, or give it the whole card again."""
    total = torch.cuda.mem_get_info()[1]                                    # what torch multiplies the fraction by
    require(total >= rule.CAP_BYTES + rule.ROOM, "the card is too small to test the cap on")
    torch.cuda.set_per_process_memory_fraction(rule.CAP_BYTES / total if on else 1.0)


def cap_holds(torch):
    """The cap lets an allocation just below it through, refuses one just above it, and stops refusing once lifted."""
    def fits(size):
        try:
            torch.empty(size, dtype=torch.uint8, device="cuda")
        except torch.cuda.OutOfMemoryError:
            return False
        finally:
            torch.cuda.empty_cache()
        return True

    cap(torch, True)
    below, above = fits(rule.CAP_BYTES - 2**28), fits(rule.CAP_BYTES + 2**28)
    cap(torch, False)
    return {"bytes": rule.CAP_BYTES, "allowed_below": below, "refused_above": not above, "lifted": fits(rule.CAP_BYTES + 2**28)}


def used(torch):
    """Peaks since the trainer reset them, and what the card holds outside this process's allocator (its context, or a neighbour)."""
    free, total = torch.cuda.mem_get_info()
    return {"cap": rule.CAP_BYTES, "allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved(),
            "outside": total - free - torch.cuda.memory_reserved(), "card": total}


def bound(model, snapshot):
    """What was loaded, read from the modules. A hard stop before the first step unless both stacks and the router of every
    layer hold 128 experts, and the frozen bytes and trainable parameters are theirs: the loader does not compare the stacks
    with the config (#2325)."""
    from experts4bit_qlora.lora import ExpertsLoRA

    mods = [m for m in model.modules() if isinstance(m, ExpertsLoRA)]
    gates = [m for n, m in model.named_modules() if n.endswith("mlp.gate")]
    config = json.loads((snapshot / "config.json").read_text())
    frozen = [t for m in mods for t in chain(m.base.parameters(), m.base.buffers())]
    doc = {"experts": [m.base.gate_up_proj.shape[0] for m in mods], "router_rows": [g.weight.shape[0] for g in gates],
           "expert_bytes": sum(t.numel() * t.element_size() for t in frozen)}
    trainable = sum(p.numel() for p in sapi.params(model).values())
    require(doc["experts"] == doc["router_rows"] == [rule.EXPERTS] * rule.MODULES and config["text_config"]["num_experts"] == rule.EXPERTS
            and all(m.base.num_experts == m.base.down_proj.shape[0] == rule.EXPERTS for m in mods)
            and doc["expert_bytes"] == rule.nmoe.expert_bytes(rule.EXPERTS) and trainable == rule.TRAINABLE, f"not the 128-expert model: {trainable}")
    return doc


def trial(torch, train, task, items, args, directory):
    """One task: train under the cap, read the memory, reload the best adapter, answer the test."""
    held, began, log = {}, [0.0], train.log

    def before(model, tok):
        held.update(bound(model, args.snapshot))
        began[0] = time.monotonic()

    def no_smaller_budget(msg, *a, **k):
        if str(msg).lstrip().startswith("[oom]"):
            raise NoFit(str(msg).strip())
        return log(msg, *a, **k)

    cap(torch, True)
    train.log = no_smaller_budget
    try:
        rec, keep = sapi.drive(torch, train, task, items, args, before)
    except (NoFit, torch.cuda.OutOfMemoryError) as e:
        sapi.write(args.out / "nofit.json", {"schema": rule.SCHEMA, "task": task, "said": f"{type(e).__name__}: {e}"[:2000], "memory": used(torch)})
        print(f"{task}: does not fit under the cap", flush=True)
        return
    finally:
        train.log = log
    held["memory"], train_s = used(torch), time.monotonic() - began[0]
    cap(torch, False)
    curve, _ = sapi.lin.split_evals(rec.evals, True)
    start = curve.pop("0")
    path = directory / "adapter_best.pt"
    state = torch.load(path, weights_only=True, map_location="cpu")
    model, tok = keep["model"], keep["tok"]
    sapi.load(torch, model, state)
    again = train.eval_loss(model, keep["val"])
    step = min(curve, key=lambda s: (curve[s], int(s)))
    require(math.isclose(again, curve[step], abs_tol=1e-4), "the saved adapter is not the selected step")
    sapi.write(args.out / f"train-{task}.json", dict(
        held, schema=rule.SCHEMA, task=task, settings=rule.base.settings(task), path=rec.path(), steps=rec.steps,
        untrained_validation=start, validation=curve, selected_step=int(step), reload_validation=again, adapter_sha256=sapi.sha(path),
        adapter_bytes=path.stat().st_size, rows=rec.data, peak_bytes=rec.peak_training_done, train_s=train_s))
    sapi.one_pass(torch, model, tok, items[task]["test"], rule.FORM, rule.WHO, args)


def worker(args):
    with tempfile.TemporaryDirectory(prefix="rct-") as scratch:
        directory = Path(scratch)
        sapi.environment(args.process, args.snapshot, directory)
        import torch

        from experts4bit_qlora import train

        for k, v in rule.base.settings(args.process).items():
            if hasattr(train, k):
                require(float(getattr(train, k)) == float(v), f"the trainer ignored {k}")
        trial(torch, train, args.process, json.loads(args.items.read_text()), args, directory)


def rows(args):
    """Digests of the encoded training and validation rows, by the trainer's own split names, as SAPI's receipts have them."""
    from transformers import AutoTokenizer

    tok, items, out = AutoTokenizer.from_pretrained(args.snapshot), json.loads(args.items.read_text()), {}
    for task in rule.TASKS:
        want = rule.base.settings(task)
        require(not sapi.lin.foreign_env(want), f"foreign training settings: {sapi.lin.foreign_env(want)}")
        n = int(want["N_TRAIN"])
        for split, part in ((f"train[:{n}]", "train"), (f"train[{n}:{n + 64}]", "val")):
            digest, count = sapi.lin._rows_sha256(sapi.encode(tok, items[task][part], int(want["SEQ"])))
            out.setdefault(task, {})[split] = {"rows": count, "sha256": digest}
    return out


def launch(args):
    """What can be known before the weights are paid for: this checkout, its stack, the card, the snapshot, the rows, and a try
    of the memory cap."""
    import torch

    return dict(nmoe.stack(), schema=rule.SCHEMA, ids_sha256=rule.nmoe.ids_sha(), revision=args.snapshot.name,
                config_sha256=sapi.sha(args.snapshot / "config.json"), rows=rows(args), cap=cap_holds(torch))


def tasks(args, call):
    """The tasks in order, each only if it fits the time left, the second only if the first leaves WITHIN possible.
    ``call(process, seconds)`` runs one."""
    ids, done = rule.base.frozen_ids(), []
    for task in rule.TASKS:
        left, need = args.deadline - time.time() - rule.RESERVE, rule.need_s(*done)
        print(f"{task}: {left:.0f}s left, {need:.0f}s needed", flush=True)
        if left < need:
            sapi.write(args.out / "price.json", {"schema": rule.SCHEMA, "next": task, "left_s": left})
            return
        call(task, left)
        if (args.out / "nofit.json").exists():
            return
        done.append(rule.task_read(args.out, task, ids))
        if not done[0]["ok"]:
            return


def run(args):
    """The launch check and the tasks, each in its own process: this one never touches the card."""
    (args.out / "passes").mkdir(parents=True)

    def call(process, seconds):
        cmd = [sys.executable, "-m", "bench.rct.rct_run", "--process", process, "--snapshot", args.snapshot, "--items", args.items, "--out", args.out]
        with (args.out / f"{process}.log").open("x") as log:
            subprocess.run([str(x) for x in cmd], check=True, stdout=log, stderr=subprocess.STDOUT, timeout=seconds, cwd=ROOT)

    try:
        call("launch", 300)
        rule.launched(args.out)
        tasks(args, call)
    finally:
        doc = rule.reduce_dir(args.out)
        sapi.write(args.out / "verdict.json", doc)
        print(doc["verdict"], flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--snapshot", "--items", "--out"):
        p.add_argument(name, required=True, type=Path)
    p.add_argument("--deadline", type=int)
    p.add_argument("--process", choices=("launch", *rule.TASKS))
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    for k in ("snapshot", "items", "out"):
        setattr(a, k, getattr(a, k).absolute())
    a.device, a.cap = "cuda", rule.base.CAP
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    if a.process == "launch":
        sapi.write(a.out / "launch.json", launch(a))
    else:
        worker(a) if a.process else run(a)


if __name__ == "__main__":
    main()
