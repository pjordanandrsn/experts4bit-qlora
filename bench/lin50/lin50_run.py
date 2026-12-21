# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Offline LIN50 measurement on one prepared host. No provisioning, downloads or retries."""

import argparse
import hashlib
import importlib.metadata as md
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from bench.lin import lin_measure as lin
from bench.lin50 import lin50_reduce as rule
from bench.lin50.lin50_reduce import require

ROOT = Path(__file__).resolve().parents[2]
REG = Path(__file__).with_name("LIN50-PREREG.md")
BOOT, SETUP, ARM, RESERVE, GUARD = 540, 3600, 900, 600, 7200
FIT_NEED = (SETUP + ARM + RESERVE) * 125 // 100


def preinstall_guard(created, now, deadline, hourly_usd, transfer_usd):
    """Validate a future host's time and money bounds before any install. No provider calls."""
    require(all(type(v) is int for v in (created, now, deadline)) and 0 < created <= now < deadline, "invalid times")
    require(0 < rule.number(hourly_usd) <= 3.50 and rule.number(transfer_usd) <= 1.60, "cost outside cap")
    require(
        (BOOT + SETUP + ARM + RESERVE) * 1.25 <= deadline - created <= GUARD and deadline - now >= FIT_NEED,
        "guard cannot fit",
    )
    return (deadline - created) * hourly_usd / 3600 + transfer_usd


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(lin.clean(data), f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")


def prompt(row):
    ids, labels = row["input_ids"], row["labels"]
    end = next((i for i, x in enumerate(labels) if x != -100), None)
    require(end and len(labels) == len(ids), "missing prompt or response")
    return tuple(ids[:end])


def holdout(training, validation, candidates):
    seen = {prompt(row) for split in (training, validation) for row in split}
    rows = []
    for row in candidates:
        key = prompt(row)
        if key not in seen:
            rows.append(row)
            seen.add(key)
            if len(rows) == 256:
                return rows
    raise ValueError("fewer than 256 distinct held-out prompts")


def checked_eval(fn, model, rows):
    """Capture every unweighted row loss, including any NaN the trainer would otherwise skip."""
    losses = []

    def record(module, args, out):
        losses.append(float(out.loss.detach()))

    hook = model.register_forward_hook(record)
    try:
        value = fn(model, rows)
    finally:
        hook.remove()
    mean = rule.scores(losses, len(rows))
    require(math.isclose(mean, value, abs_tol=1e-9), "inconsistent response loss")
    return value, losses


def restore(torch, model, path, checkpoint):
    require(path.is_file() and not path.is_symlink(), "missing adapter")
    checkpoint["loaded_sha256"] = sha(path)
    require(checkpoint["loaded_sha256"] == checkpoint["sha256"], "checkpoint changed")
    state = torch.load(path, weights_only=True, map_location="cpu")
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    require(params and set(state) == set(params), "adapter key mismatch")
    with torch.no_grad():
        for name, p in params.items():
            value = state[name]
            require(p.dtype == value.dtype and p.shape == value.shape, "adapter tensor mismatch")
            p.copy_(value)


def measure(torch, train, cell, directory, launch):
    """Call the real trainer. The only synthetic dependency substitutions live in the CPU test."""
    from experts4bit_qlora.lora import LoRALinear

    start = time.monotonic()
    rehearsal = train.DEVICE == "cpu"
    raw_encode, raw_eval, raw_save = train.encode_alpaca, train.eval_loss, train.save_adapter
    adapter = directory / "adapter_best.pt"
    require(not adapter.exists() and train.OUT == str(directory), "stale adapter directory")
    rec = lin.Recorder(torch, train).install()
    encode, evaluate = train.encode_alpaca, train.eval_loss
    datasets, cp, checks = {}, {}, {}

    def prepare(tokenizer, split):
        data = encode(tokenizer, split)
        datasets[split] = data
        if split == "train[2000:2064]":
            require(rehearsal or rec.data == rule.SPLITS, "LIN training or validation data drift")
            rows = holdout(datasets["train[:2000]"], data, raw_encode(tokenizer, "train[2064:2600]"))
            datasets["test"] = rows
            checks["test_sha256"], checks["test_rows"] = lin._rows_sha256(rows)
        return data

    def validate(model, rows):
        if rec.calls == 0:
            b = [p for name, p in model.named_parameters() if p.requires_grad and name.endswith("lora_B")]
            checks["initial_zero_b"] = bool(b) and all(p.count_nonzero().item() == 0 for p in b)
            require(checks["initial_zero_b"], "expected a fresh adapter")
            checks["attention_scaling"] = sorted(
                {float(m.scaling) for m in model.modules() if isinstance(m, LoRALinear)}
            )
            _, checks["base_losses"] = checked_eval(raw_eval, model, datasets["test"])
        return checked_eval(evaluate, model, rows)[0]

    def save(model, out, name):
        n = raw_save(model, out, name)
        if name == "best":
            cp.update(step=rec.calls, sha256=sha(adapter), bytes=adapter.stat().st_size)
        return n

    argv = sys.argv
    try:
        train.encode_alpaca, train.eval_loss, train.save_adapter = prepare, validate, save
        sys.argv = [train.__file__]
        train.main()
    finally:
        sys.argv = argv
        train.save_adapter = raw_save
        rec.uninstall()

    curve, after = lin.split_evals(rec.evals, True)
    rule.number(after, loss=True)
    require([s for s, _ in rec.evals] == [0, *rule.CHECKS, 50], "wrong validation cadence")
    require(rule.selected(curve) == cp["step"], "trainer saved the wrong checkpoint")
    for step in rec.steps:
        rule.number(step["loss"], loss=True)
    restore(torch, rec.model, adapter, cp)
    cp["reload_validation"], _ = checked_eval(raw_eval, rec.model, datasets["train[2000:2064]"])
    require(abs(cp["reload_validation"] - curve[str(cp["step"])]) <= 1e-4, "reload loss drift")
    _, test_losses = checked_eval(raw_eval, rec.model, datasets["test"])
    return dict(
        schema=rule.SCHEMA,
        tag=rule.tag(cell),
        ordinal=rule.ORDER.index(cell),
        launch=launch,
        rehearsal=rehearsal,
        settings=rule.settings(cell),
        path=rec.path(),
        steps=rec.steps,
        validation=curve,
        checkpoint=cp,
        test_losses=test_losses,
        splits=rec.data,
        draw=rec.draw_check(),
        peak_bytes=rec.peak_training_done,
        elapsed_s=time.monotonic() - start,
        oom_backoffs=rec.ooms,
        dgrad=lin.kernel_counters()["dgrad"],
        **checks,
    )


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def environment(cell, snapshot, directory):
    want = dict(rule.settings(cell), MODEL=str(snapshot), OUT=str(directory))
    bad = lin.foreign_env(want)
    require(
        not bad and not any(k.startswith("LIN_REHEARSAL") for k in os.environ), f"foreign training settings: {bad}"
    )
    os.environ.update(want)


def provenance(head, snapshot):
    """The checkout is also the imported e4b source. The kernel comes from the pinned VCS install."""
    require(
        git("rev-parse", "HEAD") == head and git("rev-parse", "origin/main") == rule.MAIN,
        "checkout or freshly fetched main differs",
    )
    require(git("merge-base", head, rule.MAIN) == rule.MAIN, "lane missing current main")
    require(
        not git("status", "--porcelain", "--", "bench/lin", "bench/lin50", "experts4bit_qlora"),
        "modified instrument or source",
    )
    require(snapshot.name == rule.REV and sha(snapshot / "config.json") == rule.CONFIG, "wrong snapshot")
    import torch

    import experts4bit_qlora

    versions = {k: md.version(k) for k in rule.VERSIONS}
    versions["torch"] = str(torch.__version__)
    origin = json.loads(md.distribution("grouped-nf4-gemm").read_text("direct_url.json") or "{}")
    require(versions == rule.VERSIONS and origin["vcs_info"]["commit_id"] == rule.KERNEL, "stack drift")
    source = ROOT / "experts4bit_qlora"
    require(Path(experts4bit_qlora.__file__).resolve().parent == source, "wrong e4b import")
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (9, 0), "wrong device")
    uid = str(torch.cuda.get_device_properties(0).uuid)
    require(uid and uid != "None", "unidentified device")
    launch = {
        "run": rule.RUN,
        "head": head,
        "main": rule.MAIN,
        "tree": git("rev-parse", "HEAD:experts4bit_qlora"),
        "kernel": rule.KERNEL,
        "versions": versions,
        "gpu": torch.cuda.get_device_name(0),
        "device_sha256": hashlib.sha256(uid.encode()).hexdigest(),
        "revision": snapshot.name,
        "config_sha256": sha(snapshot / "config.json"),
        "order": list(map(rule.tag, rule.ORDER)),
        "registration_sha256": sha(REG),
        "package_sha256": lin.files_digest(source)[0],
    }
    rule.check_launch(launch, head)
    return launch


def worker(args):
    cell = rule.ORDER[args.ordinal]
    with tempfile.TemporaryDirectory(prefix="lin50-") as scratch:
        directory = Path(scratch)
        environment(cell, args.snapshot, directory)
        launch = provenance(args.head, args.snapshot)
        require(launch == rule.read_json(args.out / "launch.json"), "changed launch")
        import torch

        from experts4bit_qlora import lora, train

        require(lora.lora_init_name() == cell[2] and train.DEVICE == "cuda", "wrong draw or device")
        for k, v in rule.settings(cell).items():
            if k not in ("SEED", "E4B_LORA_INIT", "E4B_ABSMAX_DQ"):
                require(float(getattr(train, k)) == float(v), f"trainer ignored {k}")
        try:
            doc = lin.clean(measure(torch, train, cell, directory, launch))
            write(args.out / "receipts" / (rule.tag(cell) + ".json"), doc)
            rule.read_arm(doc, cell, launch)
        except FloatingPointError:
            write(args.out / "failure.json", {"verdict": "DIVERGED", "tag": rule.tag(cell)})
            raise


def run(args):
    out = args.out
    require(ARM + RESERVE <= args.deadline - time.time() <= GUARD, "invalid remaining time")
    require(not out.exists(), "use a fresh evidence directory")
    launch = provenance(args.head, args.snapshot)
    out.mkdir(parents=True)
    (out / "receipts").mkdir()
    write(out / "launch.json", launch)
    digest = None
    try:
        for i, cell in enumerate(rule.ORDER):
            name = rule.tag(cell)
            left = args.deadline - time.time() - RESERVE
            require(left >= ARM, "insufficient time for next process")
            cmd = [
                sys.executable,
                "-m",
                "bench.lin50.lin50_run",
                "--head",
                args.head,
                "--snapshot",
                str(args.snapshot),
                "--out",
                str(out),
                "--deadline",
                str(args.deadline),
                "--ordinal",
                str(i),
            ]
            with (out / f"{name}.log").open("x") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=left, cwd=ROOT)
            doc = rule.read_json(out / "receipts" / (name + ".json"))
            rule.read_arm(doc, cell, launch)
            require(digest in (None, doc["test_sha256"]), "test digest drift")
            digest = doc["test_sha256"]
    finally:
        result = rule.reduce_dir(out, args.head)
        write(out / "verdict.json", result)
        print(result["verdict"], flush=True)
    require(result["verdict"] in ("KEEP_NORMAL", "PROPOSE_R2"), "invalid evidence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", required=True)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=int, help="absolute deadline in Unix seconds")
    parser.add_argument("--ordinal", type=int, choices=range(len(rule.ORDER)), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out, args.snapshot = args.out.absolute(), args.snapshot.absolute()
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    require(ARM + RESERVE <= args.deadline - time.time() <= GUARD, "invalid deadline")
    if args.ordinal is None:
        run(args)
    else:
        worker(args)
