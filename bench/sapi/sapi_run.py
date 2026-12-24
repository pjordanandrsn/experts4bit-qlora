# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""SAPI's measurement on one prepared host: three processes, offline, no retries (SAPI-PREREG.md).

    sql    the package trainer on the SQL items. Before its first step the untrained model answers both tests in both
           prompt forms; no headroom, unsteady scores or too little time left stop the run there. After training the best
           checkpoint answers both tests.
    api    the same trainer on the API items, then both tests, then the logits the stack check compares with.
    stack  a rank-4 model holding both rank-2 adapters side by side, fused path against reference path.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from bench.lin import lin_measure as lin
from bench.sapi import sapi_data as D
from bench.sapi import sapi_reduce as rule
from bench.sapi.sapi_reduce import require

ROOT = Path(__file__).resolve().parents[2]


class Built(Exception):
    """Raised at the trainer's first evaluation, to keep the model it built and train nothing."""


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(lin.clean(data), f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")


# ---- training rows --------------------------------------------------------------------------------------------------
def encode(tok, items, seq):
    """The trainer's response-only encoding on SAPI's prompts. Refuses an example it would have to cut."""
    out = []
    for it in items:
        head = tok(D.prompt(it), add_special_tokens=True)["input_ids"]
        full = tok(D.prompt(it) + it["reference"] + tok.eos_token, add_special_tokens=True)["input_ids"]
        require(len(full) <= seq and len(head) < len(full), "an example does not fit SEQ")
        out.append({"input_ids": full, "labels": [-100] * len(head) + full[len(head):]})
    return out


# ---- generation -----------------------------------------------------------------------------------------------------
def text_prompt(tok, item, form):
    if form == "raw":
        return D.prompt(item)
    return tok.apply_chat_template([{"role": "user", "content": D.prompt(item)}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def complete(torch, model, tok, items, form, *, batch, cap, device):
    """Greedy completions, left-padded, longest prompts first. A row stops once its scored answer cannot change."""
    from transformers import StoppingCriteria, StoppingCriteriaList

    ids = [tok(text_prompt(tok, it, form), add_special_tokens=form == "raw")["input_ids"] for it in items]
    order = sorted(range(len(items)), key=lambda i: (-len(ids[i]), i))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ends = sorted({tok.eos_token_id, pad} | set(tok.convert_tokens_to_ids(
        [t for t in ("<|im_end|>", "<|endoftext|>") if t in tok.get_vocab()])))
    out, steps = [None] * len(items), 0

    class Done(StoppingCriteria):
        def __init__(self, rows, width):
            self.rows, self.width = rows, width

        def __call__(self, input_ids, scores, **kw):
            texts = tok.batch_decode(input_ids[:, self.width:], skip_special_tokens=True)
            return torch.tensor([D.finished(items[i]["task"], t) for i, t in zip(self.rows, texts)],
                                device=input_ids.device)

    was = model.training
    model.eval()
    try:
        for lo in range(0, len(order), batch):
            rows = order[lo:lo + batch]
            width = max(len(ids[i]) for i in rows)
            x = torch.tensor([[pad] * (width - len(ids[i])) + ids[i] for i in rows], device=device)
            m = torch.tensor([[0] * (width - len(ids[i])) + [1] * len(ids[i]) for i in rows], device=device)
            with torch.no_grad():
                y = model.generate(input_ids=x, attention_mask=m, max_new_tokens=cap, do_sample=False, use_cache=True,
                                   num_beams=1, repetition_penalty=1.0, pad_token_id=pad, eos_token_id=ends,
                                   stopping_criteria=StoppingCriteriaList([Done(rows, width)]))
            steps += y.shape[1] - width
            for i, seq in zip(rows, y[:, width:].tolist()):
                n = next((j for j, t in enumerate(seq) if t in ends), len(seq))
                out[i] = {"text": tok.decode(seq[:n], skip_special_tokens=True), "tokens": n}
    finally:
        model.train(was)
    return out, steps


def one_pass(torch, model, tok, items, form, who, args, *, batch=None, name=None):
    """One test in one prompt form: every completion, its score and the wall time, written as its own file."""
    batch = batch or rule.BATCH
    task = items[0]["task"]
    if args.device == "cuda":
        torch.cuda.synchronize()
    t0 = time.monotonic()
    made, steps = complete(torch, model, tok, items, form, batch=batch, cap=args.cap, device=args.device)
    if args.device == "cuda":
        torch.cuda.synchronize()
    wall = time.monotonic() - t0
    rows = []
    for it, m in zip(items, made):
        ok, why = D.SCORE[task](it, m["text"])
        rows.append({"id": it["id"], "ok": ok, "why": why, "tokens": m["tokens"], "text": m["text"]})
    doc = {"schema": rule.SCHEMA, "model": who, "task": task, "form": form, "batch": batch, "cap": args.cap,
           "wall_s": wall, "steps": steps, "rows": rows}
    write(args.out / "passes" / f"{name or f'{who}-{form}-{task}'}.json", doc)
    print(f"{who} {form} {task}: {sum(r['ok'] for r in rows)}/{len(rows)} in {wall:.0f}s, {steps} decode steps", flush=True)
    return doc


# ---- adapters -------------------------------------------------------------------------------------------------------
def params(model):
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def load(torch, model, state):
    have = params(model)
    require(have and set(state) == set(have), "adapter names differ")
    with torch.no_grad():
        for n, p in have.items():
            require(p.shape == state[n].shape and p.dtype == state[n].dtype, f"adapter tensor differs: {n}")
            p.copy_(state[n])


def stacked(torch, a, b, keep=(True, True)):
    """Both adapters side by side on the rank axis (A's second-last, B's last); ``keep`` zeroes a half's B."""
    require(set(a) == set(b), "adapter names differ")
    out = {}
    for n in a:
        require(n.endswith(("lora_A", "lora_B")), f"not an adapter tensor: {n}")
        if n.endswith("lora_A"):
            out[n] = torch.cat([a[n], b[n]], dim=-2)
        else:
            out[n] = torch.cat([t if k else torch.zeros_like(t) for t, k in zip((a[n], b[n]), keep)], dim=-1)
    return out


def last_logits(torch, model, tok, items, device):
    """The last position's logits of each prompt, one prompt per forward, fp32 on the host."""
    was = model.training
    model.eval()
    rows = []
    with torch.no_grad():
        for it in items:
            x = torch.tensor([tok(D.prompt(it), add_special_tokens=True)["input_ids"]], device=device)
            rows.append(model(input_ids=x, use_cache=False).logits[0, -1].float().cpu())
    model.train(was)
    return torch.stack(rows)


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


# ---- the processes --------------------------------------------------------------------------------------------------
def environment(task, snapshot, directory):
    want = dict(rule.settings(task), MODEL=str(snapshot), OUT=str(directory))
    require(not lin.foreign_env(want), f"foreign training settings: {lin.foreign_env(want)}")
    os.environ.update(want)


def drive(torch, train, task, items, args, before):
    """Run ``train.main()`` on SAPI's rows. ``before(model, tok)`` runs at its first evaluation, before any step."""
    raw = train.encode_alpaca, train.eval_loss
    keep = {}
    rec = None

    def rows(tok, split):
        keep["tok"] = tok
        part = "train" if split.startswith("train[:") else "val"
        made = encode(tok, items[task][part], train.SEQ)
        keep[part] = made
        return made

    def first_eval(model, data):
        if "model" not in keep:
            keep["model"] = model
            b = [p for n, p in params(model).items() if n.endswith("lora_B")]
            require(b and all(p.count_nonzero().item() == 0 for p in b), "the untrained adapter is not zero")
            before(model, keep["tok"])
        return raw[1](model, data)

    argv = sys.argv
    try:
        train.encode_alpaca, train.eval_loss = rows, first_eval
        rec = lin.Recorder(torch, train).install()
        sys.argv = [train.__file__]
        train.main()
    finally:
        sys.argv = argv
        if rec is not None:
            rec.uninstall()
        train.encode_alpaca, train.eval_loss = raw
    return rec, keep


def affordable(out, stage, base, deadline, first=None):
    """False, with the reason on file, when what is left to run no longer fits the time left."""
    left, need = deadline - time.time() - rule.RESERVE, rule.need_s(stage, base, first)
    print(f"{stage}: {left:.0f}s left, {need:.0f}s needed", flush=True)
    if left >= need:
        return True
    write(out / "price.json", {"schema": rule.SCHEMA, "stage": stage, "left_s": left})
    return False


def specialist(torch, train, task, items, args, directory):
    base, began = {}, [0.0]

    def before(model, tok):
        if task == "sql":
            untrained(model, tok)
        began[0] = time.monotonic()

    def untrained(model, tok):
        plan = [(f, t) for f in rule.FORMS for t in rule.TASKS]
        for k, (form, t) in enumerate(plan):
            if base and not affordable(args.out, len(plan) - k, base.values(), args.deadline):
                raise Built
            base[form, t] = one_pass(torch, model, tok, items[t]["test"], form, "base", args)
        again = {t: one_pass(torch, model, tok, items[t]["test"][:rule.REPEAT], "raw", "base", args,
                             batch=rule.REPEAT_BATCH, name=f"repeat-raw-{t}") for t in rule.TASKS}
        if not rule.headroom({k: rule.share(v) for k, v in base.items()}):
            raise Built
        if rule.flip_share(again, {t: base["raw", t] for t in rule.TASKS}) > rule.MAX_FLIPS:
            raise Built
        if not affordable(args.out, "trained", base.values(), args.deadline):
            raise Built

    rec, keep = drive(torch, train, task, items, args, before)
    train_s = time.monotonic() - began[0]
    curve, _ = lin.split_evals(rec.evals, True)
    start = curve.pop("0")
    path = directory / "adapter_best.pt"
    state = torch.load(path, weights_only=True, map_location="cpu")
    model, tok = keep["model"], keep["tok"]
    load(torch, model, state)
    again = train.eval_loss(model, keep["val"])
    step = min(curve, key=lambda s: (curve[s], int(s)))
    require(math.isclose(again, curve[step], abs_tol=1e-4), "the saved adapter is not the selected step")
    write(args.out / f"train-{task}.json", {
        "schema": rule.SCHEMA, "task": task, "settings": rule.settings(task), "path": rec.path(), "steps": rec.steps,
        "untrained_validation": start, "validation": curve, "selected_step": int(step), "reload_validation": again,
        "adapter_sha256": sha(path),
        "adapter_bytes": path.stat().st_size, "rows": rec.data, "peak_bytes": rec.peak_training_done,
        "train_s": train_s})
    for t in rule.TASKS:
        one_pass(torch, model, tok, items[t]["test"], "raw", task, args)
    kept = args.scratch / f"{task}.pt"
    torch.save(state, kept)
    if task == "api":
        probe = [it for t in rule.TASKS for it in items[t]["val"][:rule.PROBES]]
        ref = {"api": last_logits(torch, model, tok, probe, args.device)}
        load(torch, model, torch.load(args.scratch / "sql.pt", weights_only=True, map_location="cpu"))
        ref["sql"] = last_logits(torch, model, tok, probe, args.device)
        torch.save(ref, args.scratch / "singles.pt")


def stack(torch, train, items, args):
    held = {}

    def before(model, tok):
        held.update(model=model, tok=tok)
        raise Built

    try:
        drive(torch, train, "sql", items, args, before)
    except Built:
        pass
    model, tok = held["model"], held["tok"]
    a, b = (torch.load(args.scratch / f"{t}.pt", weights_only=True, map_location="cpu") for t in rule.TASKS)
    ref = torch.load(args.scratch / "singles.pt", weights_only=True)
    probe = [it for t in rule.TASKS for it in items[t]["val"][:rule.PROBES]]
    from experts4bit_qlora.lora import ExpertsLoRA

    mods = [m for m in model.modules() if isinstance(m, ExpertsLoRA)]
    require(mods and all(m.r == 4 and m.scaling == 2 and hasattr(m, "_e4b_train_ref") for m in mods), "not a rank-4 fused model")
    got = {}
    for name, keep in (("sql", (True, False)), ("api", (False, True)), ("both", (True, True))):
        load(torch, model, stacked(torch, a, b, keep))
        got[name] = last_logits(torch, model, tok, probe, args.device)
    fused = [m.forward for m in mods]
    for m in mods:
        m.forward = m._e4b_train_ref
    try:
        slow = last_logits(torch, model, tok, probe, args.device)
    finally:
        for m, f in zip(mods, fused):
            m.forward = f
    write(args.out / "stack.json", {
        "schema": rule.SCHEMA, "probes": len(probe), "modules": len(mods),
        "sql_half_vs_single": rel(got["sql"], ref["sql"]), "api_half_vs_single": rel(got["api"], ref["api"]),
        "fused_vs_reference": rel(got["both"], slow),
        "control_drop_sql": rel(got["api"], got["both"]), "control_drop_api": rel(got["sql"], got["both"])})


def launch(snapshot=None):
    """What this checkout, its installed stack, the card and (when given) the snapshot are. Refuses any registered pin that
    differs; without a snapshot, everything but the model."""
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
    doc = {"schema": rule.SCHEMA, "head": git("rev-parse", "HEAD"), "main": git("merge-base", "HEAD", "origin/main"),
           "tree": git("rev-parse", "HEAD:experts4bit_qlora"), "package_sha256": lin.files_digest(source)[0],
           "kernel": kernel["vcs_info"]["commit_id"], "versions": versions, "gpu": torch.cuda.get_device_name(0),
           "gpu_bytes": torch.cuda.get_device_properties(0).total_memory, "ids_sha256": sha(ROOT / "bench/sapi/sapi_ids.json")}
    if snapshot is not None:
        doc.update(revision=snapshot.name, config_sha256=sha(snapshot / "config.json"))
    wrong = [k for k, v in rule.PINS.items() if k in doc and doc[k] != v]
    require(not wrong, f"not the registered {', '.join(wrong)}")
    return doc


# ---- one process, and the run ---------------------------------------------------------------------------------------
def worker(args):
    with tempfile.TemporaryDirectory(prefix="sapi-") as scratch:
        directory = Path(scratch)
        environment(args.process, args.snapshot, directory)
        import torch

        from experts4bit_qlora import train

        for k, v in rule.settings(args.process).items():
            if hasattr(train, k):
                require(float(getattr(train, k)) == float(v), f"the trainer ignored {k}")
        items = json.loads(args.items.read_text())
        try:
            if args.process == "stack":
                stack(torch, train, items, args)
            else:
                specialist(torch, train, args.process, items, args, directory)
        except Built:
            print("stopped before training", flush=True)


def run(args):
    """The three processes in order, each inside the time left. A failure or a closed gate ends the run; the verdict is
    always written from whatever evidence exists."""
    (args.out / "passes").mkdir(parents=True)
    try:
        write(args.out / "launch.json", launch(args.snapshot))
        for name in rule.PROCESSES:
            if name == "api":
                done = [rule.read(p) for p in sorted((args.out / "passes").glob("base-*.json"))]
                steps = sum(rule.read(args.out / "passes" / f"sql-raw-{t}.json")["steps"] for t in rule.TASKS)
                first = rule.read(args.out / "train-sql.json")["train_s"], steps
                if not affordable(args.out, "api", done, args.deadline, first):
                    break
            left = args.deadline - time.time() - rule.RESERVE
            if left < rule.NEED[name]:
                print(f"{name}: not started, {left:.0f}s left of the {rule.NEED[name]}s it needs", flush=True)
                break
            cmd = [sys.executable, "-m", "bench.sapi.sapi_run", "--process", name, "--snapshot", str(args.snapshot),
                   "--items", str(args.items), "--out", str(args.out), "--scratch", str(args.scratch),
                   "--deadline", str(args.deadline)]
            with (args.out / f"{name}.log").open("x") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=left, cwd=ROOT)
            if name == "sql" and not (args.out / "train-sql.json").exists():
                break                                               # a gate closed before training
    finally:
        doc = rule.reduce_dir(args.out)
        write(args.out / "verdict.json", doc)
        print(doc["verdict"], flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--snapshot", "--items", "--out", "--scratch"):
        p.add_argument(name, required=True, type=Path)
    p.add_argument("--deadline", required=True, type=int)
    p.add_argument("--process", choices=rule.PROCESSES)
    return p


if __name__ == "__main__":
    a = parser().parse_args()
    for k in ("snapshot", "items", "out", "scratch"):
        setattr(a, k, getattr(a, k).absolute())
    a.device, a.cap = "cuda", rule.CAP
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    worker(a) if a.process else run(a)
