# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""EAD's measurement on one prepared host, offline (EAD-PREREG.md). One process per run, no retries.

A run (``small-16-1``: design, step size, replicate) is the package trainer, unchanged, on the replicate's rows; its best
checkpoint by validation is reloaded and scored on the choice rows and, unless it already lost there, on the test rows.

The driver asks ``ead_reduce.study`` which run is next, checks that it fits the time left, runs it, and stops at the first
process that fails or evidence that cannot be read. It exits 0 only when the lane's question has an answer.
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

from bench.ead import ead_reduce as rule
from bench.ead.ead_reduce import require
from bench.lin import lin_measure as lin

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    """Whole or not at all, and never over another file."""
    path = Path(path)
    require(not path.exists(), f"{path.name} exists")
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(lin.clean(dict(data, schema=rule.SCHEMA)), sort_keys=True, indent=1, allow_nan=False) + "\n")
    part.rename(path)


# ---- rows --------------------------------------------------------------------------------------------------------------
def prompt(row):
    return tuple(t for t, y in zip(row["input_ids"], row["labels"]) if y == -100)


def distinct(candidates, seen, n):
    """The first ``n`` rows whose prompt is not in ``seen``, which grows by theirs."""
    out = []
    for row in candidates:
        if prompt(row) not in seen and len(out) < n:
            seen.add(prompt(row))
            out.append(row)
    require(len(out) == n, "too few distinct held-out prompts")
    return out


class Rows:
    """The trainer's own encoding. A replicate trains on its own block; the held-out rows are the same in every run."""

    def __init__(self, encode, rep):
        self.encode, self.rep, self.data, self.record = encode, rep, {}, {}

    def keep(self, key, rows):
        self.data[key] = rows
        digest, n = lin._rows_sha256(rows)
        self.record[key] = {"n": n, "sha256": digest}
        return rows

    def __call__(self, tokenizer, split):
        if split == "train[2000:2064]":
            rows = self.keep(split, self.encode(tokenizer, split))
            self.hold_out(tokenizer, rows)
            return rows
        require(split == rule.BLOCKS[1], f"the trainer asked for {split}")
        return self.keep(rule.BLOCKS[self.rep], self.encode(tokenizer, rule.BLOCKS[self.rep]))

    def hold_out(self, tokenizer, validation):
        """LIN50's test rows choose the step size; the test rows follow them, distinct from every row any run trains on."""
        blocks = {rep: self.data.get(b) or self.encode(tokenizer, b) for rep, b in rule.BLOCKS.items()}
        seen = {prompt(r) for r in (*blocks[1], *validation)}
        self.keep("choose", distinct(self.encode(tokenizer, "train[2064:2600]"), seen, rule.N_CHOOSE))
        seen |= {prompt(r) for rep in (2, 3) for r in blocks[rep]}
        self.keep("test", distinct(self.encode(tokenizer, "train[2600:4000]"), seen, rule.N_TEST))


def score(evaluate, model, rows):
    """Each row's loss from the trainer's own evaluation, which would leave a row that is not a number out of its mean."""
    out = []
    hook = model.register_forward_hook(lambda module, args, result: out.append(float(result.loss.detach())))
    try:
        evaluate(model, rows)
    finally:
        hook.remove()
    return rule.losses(out, len(rows), "evaluation")


# ---- the model ----------------------------------------------------------------------------------------------------------
def modules(model):
    from experts4bit_qlora.lora import ExpertsLoRA, LoRALinear

    return ([(n, m) for n, m in model.named_modules() if isinstance(m, ExpertsLoRA)],
            [(n, m) for n, m in model.named_modules() if isinstance(m, LoRALinear)])


def adapter_state(model):
    return {k: v for k, v in model.state_dict().items() if "lora" in k}


def load(model, state):
    """Load through the package's own check of the design's records; every adapter tensor must be there."""
    have = adapter_state(model)
    require(have and set(state) == set(have), "adapter names differ")
    require(all(state[k].shape == v.shape and state[k].dtype == v.dtype for k, v in have.items()), "adapter tensors differ")
    require(not model.load_state_dict(state, strict=False).unexpected_keys, "adapter names differ")


def adapters(model):
    """What the untrained model holds, for the reducer to compare with the design."""
    experts, attention = modules(model)
    a, b = ([t for _, m in experts for p in rule.WIDTHS if (t := getattr(m, f"{p}_lora_{x}")) is not None] for x in "AB")
    zero = [m.lora_B for _, m in attention] + b
    return {"r": sorted({m.r for _, m in experts}), "scaling": sorted({float(m.scaling) for _, m in experts}),
            "slots": sorted({t.shape[0] for t in a}), "frozen_a": sorted({not t.requires_grad for t in a}),
            "init": sorted({m.lora_init for _, m in experts} | {m.lora_init for _, m in attention}),
            "attention_r": sorted({m.lora_A.shape[0] for _, m in attention}),
            "attention_scaling": sorted({float(m.scaling) for _, m in attention}),
            "zero_b": bool(zero) and all(t.count_nonzero().item() == 0 for t in zero)}


def attention_digest(model):
    import torch

    h = hashlib.sha256()
    for n, m in modules(model)[1]:
        h.update(n.encode() + m.lora_A.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


# ---- one run -------------------------------------------------------------------------------------------------------------
def drive(torch, train, rep, first):
    """``train.main()`` on a replicate's rows. ``first(model)`` runs at its first evaluation, before any step. The attention
    adapters are drawn from a seed of their own: the designs draw different amounts for the experts before them."""
    raw = train.encode_alpaca, train.eval_loss, train.add_attention_lora
    rows, held, parts = Rows(raw[0], rep), {}, lin.PROJ

    def attention(*a, **k):
        torch.manual_seed(1000 + rule.SEEDS[rep])
        return raw[2](*a, **k)

    def evaluate(model, data):
        if not held:
            held["model"] = model
            first(model)
        values = score(raw[1], model, data)
        return sum(values) / len(values)

    argv, rec = sys.argv, None
    try:
        train.encode_alpaca, train.eval_loss, train.add_attention_lora = rows, evaluate, attention
        lin.PROJ = ()                                               # no reading of each expert matrix: the control has none
        rec = lin.Recorder(torch, train).install()
        sys.argv = [train.__file__]
        train.main()
    finally:
        sys.argv, lin.PROJ = argv, parts
        if rec is not None:
            rec.uninstall()
        train.encode_alpaca, train.eval_loss, train.add_attention_lora = raw
    return rec, rows, held["model"]


def path_taken(train, rec):
    """The training path, in the names LIN's rule reads. Its own recorder's version needs an expert adapter to describe."""
    trained = [p for p in rec.model.parameters() if p.requires_grad]
    flags = {k.lower(): bool(getattr(train, k)) for k in ("FAST_TRAIN", "LAYER_MAJOR", "OFFLOAD_EXPERTS", "ABSMAX_DQ", "TRAIN_EXPERTS")}
    return {**flags, "expert_modules": len(rec.experts), "trainable_params": sum(p.numel() for p in trained),
            "adapter_dtypes": sorted({str(p.dtype) for p in trained}), "oom_backoffs": len(rec.ooms), "fused": rec.fused(),
            **rec.defaults_record()}


def beaten(out, job, mean):
    """Whether an earlier step size of the same sweep already did at least as well on the choice rows."""
    design, _, rep = rule.parse(job)
    done = (rule.read(p) for p in sorted((out / "runs").glob(f"{design}-*-1.json"))) if rep == 1 else ()
    return any(sum(d["choose"]) / len(d["choose"]) <= mean for d in done)


def training_run(torch, train, job, args, directory):
    """One training run and its scores. Anything not finite raises: the run then leaves no evidence and the process fails."""
    start, before = time.monotonic(), code()
    rec, rows, model = drive(torch, train, rule.parse(job)[2],
                             lambda m: before.update(adapters=adapters(m), attention_sha256=attention_digest(m)))
    for step in rec.steps:
        require(rule.number(step["loss"]) and rule.number(step["grad_norm"]), f"step {step['step']} is not finite")
    curve, _ = lin.split_evals(rec.evals, True)
    path = directory / "adapter_best.pt"
    load(model, torch.load(path, weights_only=True, map_location="cpu"))
    again = score(train.eval_loss, model, rows.data["train[2000:2064]"])
    choose = score(train.eval_loss, model, rows.data["choose"])
    test = None if beaten(args.out, job, sum(choose) / len(choose)) else score(train.eval_loss, model, rows.data["test"])
    write(args.out / "runs" / f"{job}.json", {
        "job": job, "rehearsal": train.DEVICE == "cpu", "settings": rule.settings(job), "path": path_taken(train, rec), "steps": rec.steps,
        "validation": curve, "selected_step": int(min((k for k in curve if k != "0"), key=lambda k: (curve[k], int(k)))),
        "reload_validation": sum(again) / len(again), "choose": choose, "test": test, "rows": rows.record,
        "adapter_sha256": sha(path), "adapter_bytes": path.stat().st_size, "peak_bytes": rec.peak_training_done,
        "kernels": lin.kernel_counters(), "wall_s": time.monotonic() - start, **before})


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, check=True, capture_output=True, text=True, timeout=60).stdout.strip()


def code():
    """The commit checked out here and the digest of the package that is imported. Every run records it."""
    import experts4bit_qlora

    require(Path(experts4bit_qlora.__file__).resolve().parent == ROOT / "experts4bit_qlora", "e4b is imported from somewhere else")
    return {"head": git("rev-parse", "HEAD"), "package_sha256": lin.files_digest(ROOT / "experts4bit_qlora")[0]}


def environment(job, snapshot, directory):
    want = dict(rule.settings(job), MODEL=str(snapshot), OUT=str(directory))
    require(not lin.foreign_env(want), f"foreign training settings: {lin.foreign_env(want)}")
    os.environ.update(want)


def worker(args, setup=lambda train: None):
    job = args.process
    with tempfile.TemporaryDirectory(prefix="ead-") as directory:
        environment(job, args.snapshot, directory)
        import torch

        from experts4bit_qlora import train

        setup(train)
        for k, v in rule.settings(job).items():
            if hasattr(train, k):
                require(float(getattr(train, k)) == float(v), f"the trainer ignored {k}")
        training_run(torch, train, job, args, Path(directory))


# ---- the driver --------------------------------------------------------------------------------------------------------
def launch(snapshot):
    """What this checkout, its stack, the card and the snapshot are, or a refusal (``ead_reduce.check_launch``)."""
    from importlib import metadata

    import torch

    require(not git("status", "--porcelain"), "the checkout has changes")
    require(torch.cuda.device_count() == 1, "not exactly one card")
    versions = {k: metadata.version(k) for k in rule.PINS["versions"]}
    versions["torch"] = str(torch.__version__)
    kernel = json.loads(metadata.distribution("grouped-nf4-gemm").read_text("direct_url.json") or "{}")
    return rule.check_launch({
        **code(), "main": git("merge-base", "HEAD", "origin/main"),
        "tree": git("rev-parse", "HEAD:experts4bit_qlora"),
        "kernel": kernel["vcs_info"]["commit_id"], "versions": versions, "gpu": torch.cuda.get_device_name(0),
        "gpu_bytes": torch.cuda.get_device_properties(0).total_memory, "revision": snapshot.name,
        "config_sha256": sha(snapshot / "config.json")})


def start(args, job, timeout):
    """One job in a process of its own, its output in a log beside the evidence. Raises when it fails or outlasts the time."""
    cmd = [sys.executable, "-m", "bench.ead.ead_run", "--process", job, "--snapshot", str(args.snapshot), "--out", str(args.out),
           "--deadline", str(args.deadline)]
    with (args.out / f"{job}.log").open("x") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, cwd=ROOT)


def run(args, launch=launch, start=start):
    """Run what the study asks for until it asks for nothing, the time is up, or something fails."""
    (args.out / "runs").mkdir(parents=True)
    job = "launch"
    try:
        write(args.out / "launch.json", launch(args.snapshot))
        while True:
            reader, runs, _ = rule.evidence(args.out)
            answers, todo = rule.study(reader)
            if rule.broken(answers):
                raise rule.Bad(rule.broken(answers))
            if todo is None:
                break
            job = todo
            left, need = args.deadline - time.time() - rule.RESERVE, rule.price(job, runs)
            print(f"{job}: {left:.0f}s left, {need:.0f}s set aside", flush=True)
            if left < need:
                write(args.out / "stop.json", {"job": job, "left_s": left, "need_s": need})
                break
            start(args, job, min(left, rule.patience(runs)))
            require((args.out / "runs" / f"{job}.json").is_file(), f"{job} left no evidence")
    except Exception as e:                                          # noqa: BLE001  (the verdict must say that a stage failed)
        print(f"FAILED at {job}: {type(e).__name__}: {e}", flush=True)
        write(args.out / "failed.json", {"job": job, "why": f"{type(e).__name__}: {e}"[:2000]})
    doc = rule.reduce_dir(args.out)
    write(args.out / "verdict.json", doc)
    print(json.dumps({q: a["verdict"] for q, a in doc["answers"].items()}), flush=True)
    return rule.exit_code(doc)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("--snapshot", "--out"):
        p.add_argument(flag, required=True, type=lambda s: Path(s).absolute())
    p.add_argument("--deadline", required=True, type=int, help="absolute, Unix seconds")
    p.add_argument("--process", help="run one job (the driver's own calls)")
    return p


if __name__ == "__main__":
    options = parser().parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    sys.exit(worker(options) if options.process else run(options))
