# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""HSR on one prepared host: the whole Qwen3.6-35B-A3B and its frozen 128-expert cut trained with SAPI's SQL recipe, five seeds
each, one process per run, offline, no retries (HSR-PREREG.md).

A run trains with the package trainer, the cut under RCT's memory cap, reloads its best held-out checkpoint, reads the loss of every
test answer, and answers the 2,304 test items. The first seed's runs then set their adapter to zero and read the same losses and the
first 800 items again, and their last adapters are kept beside the evidence. The two runs of a seed follow each other on one box; a
pair that was not finished is not read.

``--first`` starts at a later seed, for a second box after one that was lost."""

import argparse
import contextlib
import gc
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from itertools import chain
from pathlib import Path

from bench.hsr import hsr_reduce as rule
from bench.hsr import hsr_select
from bench.rct import rct_run as rct
from bench.sapi import sapi_run as sapi
from bench.sapi.sapi_reduce import require

ROOT = Path(__file__).resolve().parents[2]
SPARE = 2 * 10**9                                                            # bytes of disk the evidence never has to share with a kept adapter


# ---- read-only probes -------------------------------------------------------------------------------------------------
class Probes:
    """Two readings beside SAPI's recorder: the non-padding tokens of each training step, and before the trainer clips, the gradient
    norm of every layer, experts and attention apart. The time of the second is measured and taken off the step."""

    def __init__(self, torch):
        self.torch, self.real, self.names, self.masks = torch, torch.nn.utils.clip_grad_norm_, {}, []
        self.groups, self.norms, self.seconds, self.tokens = [], [], [], []

    def attach(self, model):
        def group(name):
            layer = re.search(r"\blayers\.(\d+)\.", name)
            return f"{int(layer[1]):02d}-{'experts' if '.mlp.' in name else 'attention'}" if layer else "other"
        self.names = {id(p): group(n) for n, p in sapi.params(model).items()}
        self.groups = sorted(set(self.names.values()))
        self.hook = model.register_forward_pre_hook(self.saw, with_kwargs=True)

    def saw(self, module, args, kwargs):
        if module.training and self.torch.is_grad_enabled():
            self.masks.append(kwargs["attention_mask"].sum())

    def clip(self, parameters, *a, **k):
        torch, parameters = self.torch, list(parameters)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        have = [p for p in parameters if p.grad is not None]
        square = dict.fromkeys(self.groups, 0.0)
        for p, x in zip(have, torch.stack([torch.linalg.vector_norm(p.grad.detach(), dtype=torch.float32) for p in have]).tolist()):
            square[self.names[id(p)]] += x * x
        self.norms.append([float(f"{math.sqrt(square[g]):.4g}") for g in self.groups])
        self.tokens.append(int(sum(int(m) for m in self.masks)))
        self.masks.clear()
        self.seconds.append(time.perf_counter() - t0)
        return self.real(parameters, *a, **k)

    def __enter__(self):
        self.torch.nn.utils.clip_grad_norm_ = self.clip
        return self

    def __exit__(self, *a):
        self.torch.nn.utils.clip_grad_norm_ = self.real
        if self.names:
            self.hook.remove()


def bound(model, name, snapshot):
    """What was loaded, read from the modules, before the first step: the loader does not compare the stacks with the config (#2325)."""
    from experts4bit_qlora.lora import ExpertsLoRA

    mods, n = [m for m in model.modules() if isinstance(m, ExpertsLoRA)], rule.EXPERTS[name]
    gates = [m for k, m in model.named_modules() if k.endswith("mlp.gate")]
    config = json.loads((snapshot / "config.json").read_text())
    frozen = [t for m in mods for t in chain(m.base.parameters(), m.base.buffers())]
    doc = {"experts": [m.base.gate_up_proj.shape[0] for m in mods], "router_rows": [g.weight.shape[0] for g in gates],
           "expert_bytes": sum(t.numel() * t.element_size() for t in frozen)}
    trainable = sum(p.numel() for p in sapi.params(model).values())
    require(doc["experts"] == doc["router_rows"] == [n] * rule.MODULES and config.get("text_config", config)["num_experts"] == n
            and all(m.base.num_experts == m.base.down_proj.shape[0] == n for m in mods)
            and doc["expert_bytes"] == rule.nmoe.expert_bytes(n) and trainable == rule.TRAINABLE[name], f"not the {name} model: {trainable}")
    return doc


def used(torch, capped):
    """RCT's reading of the card, without a cap where there was none."""
    return dict(rct.used(torch), cap=rule.CAP_BYTES if capped else None)


def no_room(torch, e):
    """A memory error of the card: the allocator's own, the trainer's before it would halve the budget, or one a driver or library words itself."""
    return isinstance(e, (rct.NoFit, torch.cuda.OutOfMemoryError)) or isinstance(e, RuntimeError) and "out of memory" in str(e).lower()


def timed_load(torch, real, told):
    """The trainer's loader with its time and its peaks, read before the trainer resets the counters."""
    def load(*a, **k):
        t0 = time.monotonic()
        made = real(*a, **k)
        torch.cuda.synchronize()
        told["load"] = {"seconds": time.monotonic() - t0, "allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved()}
        return made
    return load


# ---- the test --------------------------------------------------------------------------------------------------------
def row_losses(torch, model, rows, budget, device):
    """The trainer's response-only loss of every row, many rows at a time and in float32 where the labels are."""
    out, todo, was = [None] * len(rows), sorted(range(len(rows)), key=lambda i: (len(rows[i]["input_ids"]), i)), model.training
    model.eval()
    try:
        while todo:
            some = [todo.pop()]                                             # the longest left, then as many as the budget holds
            width = len(rows[some[0]]["input_ids"])
            while todo and width * (len(some) + 1) <= budget:
                some.append(todo.pop())
            ids, mask, lab = padded(torch, [rows[i] for i in some], width, device)
            with torch.no_grad():
                logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            for k, i in enumerate(some):
                at = (lab[k, 1:] != -100).nonzero().squeeze(1)
                out[i] = torch.nn.functional.cross_entropy(logits[k, at].float(), lab[k, at + 1]).item()
            del logits
    finally:
        model.train(was)
    return out


def padded(torch, rows, width, device):
    made = [[list(r[k]) + [fill] * (width - len(r[k])) for r in rows] for k, fill in (("input_ids", 0), ("labels", -100))]
    mask = [[1] * len(r["input_ids"]) + [0] * (width - len(r["input_ids"])) for r in rows]
    return (torch.tensor(x, device=device) for x in (made[0], mask, made[1]))


def read_test(torch, train, model, tok, test, who, args, first=None):
    """Every row's loss, then the answers (to the first ``first`` items only)."""
    rows = row_losses(torch, model, sapi.encode(tok, test, train.SEQ), int(train.TOKEN_BUDGET), args.device)
    sapi.write(args.out / f"loss-{who}.json", {"schema": rule.SCHEMA, "who": who, "ids_sha256": rule.ids_sha(), "rows": rows})
    sapi.one_pass(torch, model, tok, test[:first], "raw", who, args, batch=rule.BATCH, name=who)


def keep_last(path, out, who):
    """The run's last adapter, copied beside the evidence for work on adapters. No line reads it, and a failure to keep it is not the run's."""
    to = out.parent / "adapters" / f"last-{who}.pt"
    try:
        to.parent.mkdir(exist_ok=True)
        if shutil.disk_usage(to.parent).free < path.stat().st_size + SPARE:
            raise OSError("no room")
        shutil.copyfile(path, to)
        return {"file": to.name, "bytes": to.stat().st_size, "sha256": sapi.sha(to)}
    except OSError as e:
        with contextlib.suppress(OSError):
            to.unlink(missing_ok=True)
        return {"failed": f"{type(e).__name__}: {e}"[:200]}


def trial(torch, train, name, seed, items, args, directory):
    """One run. Memory that runs out anywhere in it, in training or in the test, is the lane's result and not a crash."""
    at = ["training"]
    try:
        measured(torch, train, name, seed, items, args, directory, at)
    except Exception as e:
        if not no_room(torch, e):
            raise
        sapi.write(args.out / "stop.json", {"schema": rule.SCHEMA, "reason": "nofit", "seed": seed, "model": name, "during": at[0],
                                            "said": f"{type(e).__name__}: {e}"[:2000], "memory": used(torch, name == "cut" and at[0] == "training")})
        print(f"{name}-{seed}: does not fit", flush=True)


def measured(torch, train, name, seed, items, args, directory, at):
    """Train, read the memory, reload the best adapter, read the test."""
    who, held, began, log, loader = f"{name}-{seed}", {}, [0.0], train.log, train.load_moe_4bit_streaming
    data = {"sql": {"train": hsr_select.ordered(items["train"], seed), "val": items["val"]}}

    def before(model, tok):
        held.update(bound(model, name, args.snapshot))
        probes.attach(model)
        began[0] = time.monotonic()

    def no_smaller_budget(msg, *a, **k):
        if str(msg).lstrip().startswith("[oom]"):
            raise rct.NoFit(str(msg).strip())
        return log(msg, *a, **k)

    if name == "cut":
        rct.cap(torch, True)
    train.log, train.load_moe_4bit_streaming = no_smaller_budget, timed_load(torch, loader, held)
    try:
        with Probes(torch) as probes:
            rec, keep = sapi.drive(torch, train, "sql", data, args, before)
    finally:
        train.log, train.load_moe_4bit_streaming = log, loader
    held["memory"], ended = used(torch, name == "cut"), time.monotonic()
    if name == "cut":
        rct.cap(torch, False)
    at[0] = "test"
    curve, _ = sapi.lin.split_evals(rec.evals, True)
    start, path = curve.pop("0"), directory / "adapter_best.pt"
    model, tok, steps = keep["model"], keep["tok"], rec.steps
    require(len(steps) == len(probes.tokens) == len(probes.seconds), "a step without its probes")
    steps = [dict(s, tokens=t, probe_s=p) for s, t, p in zip(steps, probes.tokens, probes.seconds)]
    record = dict(held, schema=rule.SCHEMA, who=who, settings=rule.settings(seed), path=rec.path(), steps=steps, rows=rec.data,
                  untrained_validation=start, validation=curve, train_s=ended - began[0],
                  norm_groups=probes.groups, layer_norms=probes.norms, adapter_bytes=path.stat().st_size, adapter_sha256=sapi.sha(path))
    if seed == rule.SEEDS[0]:
        record["last_adapter"] = keep_last(directory / "adapter_last.pt", args.out, who)
    rec.optimizer = None                                                    # its state and the gradients are not part of answering
    for p in model.parameters():
        p.grad = None
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()
    sapi.load(torch, model, torch.load(path, weights_only=True, map_location="cpu"))
    again, step = train.eval_loss(model, keep["val"]), min(curve, key=lambda s: (curve[s], int(s)))
    require(math.isclose(again, curve[step], abs_tol=1e-4), "the saved adapter is not the selected step")
    sapi.write(args.out / f"train-{who}.json", dict(record, selected_step=int(step), reload_validation=again))
    read_test(torch, train, model, tok, items["test"], who, args)
    if seed == rule.SEEDS[0]:
        t0 = time.monotonic()
        with torch.no_grad():                                               # all of it: half would keep what is not a number
            for p in sapi.params(model).values():
                p.zero_()
        require(math.isclose(train.eval_loss(model, keep["val"]), start, abs_tol=1e-4), "the model without its adapter is not the untrained one")
        read_test(torch, train, model, tok, items["test"], f"{name}-untrained", args, first=rule.UNTRAINED)
        print(f"UNTRAINED {time.monotonic() - t0:.3f}", flush=True)


# ---- processes --------------------------------------------------------------------------------------------------------
def environment(seed, snapshot, directory):
    want = dict(rule.settings(seed), MODEL=str(snapshot), OUT=str(directory))
    require(not sapi.lin.foreign_env(want), f"foreign training settings: {sapi.lin.foreign_env(want)}")
    os.environ.update(want)


def worker(args):
    with tempfile.TemporaryDirectory(prefix="hsr-") as scratch:
        directory = Path(scratch)
        environment(args.seed, args.snapshot, directory)
        import torch

        from experts4bit_qlora import train

        for k, v in rule.settings(args.seed).items():
            if hasattr(train, k):
                require(float(getattr(train, k)) == float(v), f"the trainer ignored {k}")
        trial(torch, train, args.model, args.seed, json.loads(args.items.read_text()), args, directory)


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
            "kernel": kernel["vcs_info"]["commit_id"], "versions": versions, "sqlite": sqlite3.sqlite_version, "gpu": torch.cuda.get_device_name(0),
            "gpu_bytes": torch.cuda.get_device_properties(0).total_memory}


def rows(args):
    """Digests of the encoded rows of every seed, by the trainer's split names. Both snapshots have to give the same ones."""
    from transformers import AutoTokenizer

    items, made = json.loads(args.items.read_text()), []
    for where in (args.whole, args.cut):
        tok, out = AutoTokenizer.from_pretrained(where), {}
        for seed in rule.SEEDS:
            want = rule.settings(seed)
            require(not sapi.lin.foreign_env(want), f"foreign training settings: {sapi.lin.foreign_env(want)}")
            n = int(want["N_TRAIN"])
            parts = ((f"train[:{n}]", hsr_select.ordered(items["train"], seed)), (f"train[{n}:{n + 64}]", items["val"]))
            out[str(seed)] = {}
            for split, part in parts:
                digest, count = sapi.lin._rows_sha256(sapi.encode(tok, part, int(want["SEQ"])))
                out[str(seed)][split] = {"rows": count, "sha256": digest}
        made.append(out)
    require(made[0] == made[1], "the two snapshots encode the rows differently")
    return made[0]


def launch(args):
    """What can be known before the weights are paid for: this checkout, its stack, the card, both configs, the rows of every seed,
    and a try of the memory cap."""
    import torch

    snapshots = {k: {"revision": p.name, "config_sha256": sapi.sha(p / "config.json")} for k, p in (("whole", args.whole), ("cut", args.cut))}
    return dict(stack(), schema=rule.SCHEMA, first=args.first, ids_sha256=rule.ids_sha(), snapshots=snapshots, rows=rows(args), cap=rct.cap_holds(torch))


def pairs(args, call):
    """The pairs in order. After the first, all that are left have to fit the time left, or the box stops; later, the next one.
    ``call`` runs one process and returns its log. A process that fails on a live box ends the lane: the record says so, and the
    reducer accepts no box after it."""
    todo, walls = rule.SEEDS[rule.SEEDS.index(args.first):], []
    for k, seed in enumerate(todo):
        left, need = args.deadline - time.time() - rule.RESERVE, rule.need_s(walls, len(todo) - k)
        print(f"pair {seed}: {left:.0f}s left, {need:.0f}s needed", flush=True)
        if left < need:
            sapi.write(args.out / "stop.json", {"schema": rule.SCHEMA, "reason": "time", "seed": seed, "left_s": left})
            return
        t0, untrained = time.monotonic(), 0.0
        for name in rule.order(seed):
            try:
                said = call(f"{name}-{seed}", ["--model", name, "--seed", seed, "--snapshot", getattr(args, name)], args.deadline - time.time() - rule.RESERVE)
            except subprocess.CalledProcessError as e:
                sapi.write(args.out / "stop.json", {"schema": rule.SCHEMA, "reason": "failed", "seed": seed, "model": name, "code": e.returncode})
                raise
            if (args.out / "stop.json").exists():
                return
            untrained += sum(float(x) for x in re.findall(r"^UNTRAINED ([0-9.]+)$", said, re.M))
        wall = time.monotonic() - t0
        walls.append(wall - untrained)
        sapi.write(args.out / f"pair-{seed}.json",
                   {"schema": rule.SCHEMA, "seed": seed, "order": list(rule.order(seed)), "wall_s": wall, "untrained_s": untrained})


def run(args):
    """The launch check and the pairs, every step in its own process: this one never touches the card."""
    (args.out / "passes").mkdir(parents=True)

    def call(name, more, seconds):
        cmd = [sys.executable, "-m", "bench.hsr.hsr_run", "--items", args.items, "--out", args.out, *more]
        with (args.out / f"{name}.log").open("x") as log:
            subprocess.run([str(x) for x in cmd], check=True, stdout=log, stderr=subprocess.STDOUT, timeout=seconds, cwd=ROOT)
        return (args.out / f"{name}.log").read_text()

    try:
        call("launch", ["--launch", "--first", args.first, "--whole", args.whole, "--cut", args.cut], 600)
        rule.launched(args.out)
        pairs(args, call)
    finally:
        doc = rule.reduce_dirs([args.out])
        sapi.write(args.out / "verdict.json", doc)
        print(doc["verdict"], flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--items", "--out"):
        p.add_argument(name, required=True, type=Path)
    for name in ("--whole", "--cut", "--snapshot"):
        p.add_argument(name, type=Path)
    p.add_argument("--deadline", type=int)
    p.add_argument("--first", type=int, choices=rule.SEEDS, default=rule.SEEDS[0])
    p.add_argument("--launch", action="store_true")
    p.add_argument("--model", choices=rule.MODELS)
    p.add_argument("--seed", type=int, choices=rule.SEEDS)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    for k in ("items", "out", "whole", "cut", "snapshot"):
        if getattr(a, k):
            setattr(a, k, getattr(a, k).absolute())
    a.device, a.cap = "cuda", rule.base.CAP
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    if a.launch:
        sapi.write(a.out / "launch.json", launch(a))
    else:
        worker(a) if a.model else run(a)


if __name__ == "__main__":
    main()
