# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""One side of the full pass: one process, from its start to a closed adapter file, and only then our checks (FULLPASS-PREREG.md).

The two loops are those of TC1 amendment 85 (``bench/tc1/tc1_trainer_arm.py``): Unsloth's own trainer, and a plain loop around
``enable_fast_train``. That file keeps its bytes. What is added here:

    labels    the prompt is masked, on both sides, by the rows' own labels
    clock     the parts of one wall clock, end to end. The parent reads the same clock just before it starts this process
    save      each library's own, inside the clock
    checks    after the save: what the model was given, the saved file against the live model, the adapter in one common form,
              and the digest of the frozen weights as this library decodes them

Setting the matched starting values has to happen before the first step. It is a part of its own, and the only one that is ours.
"""

import argparse
import hashlib
import importlib
import json
import logging
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for folder in (ROOT, ROOT / "bench" / "tc1", ROOT / "bench" / "hp1"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

STARTED = "FULLPASS_STARTED"                               # the parent's time.monotonic() just before it starts this process
MASKED = -100
#: the parts of the clock, in order. They touch: nothing between the start and the closed file is left out. A step ends where the next
#: one's first forward begins
PARTS = ("start", "load", "matched_start", "first_step", "other_steps", "save")
OURS = ("matched_start",)
#: every argument of Unsloth's trainer that is not its default, apart from the recipe and the row order (FULLPASS-PREREG.md, *The two sides*)
ASKED = {"packing": False,                                 # its default packs rows when a run has whole epochs, and drops tokens at the end
         "completion_only_loss": True,                     # train on the answer alone, which the rows' completion_mask names
         "router_aux_loss_coef": 0.0}                      # TRL adds the router's load-balancing loss to a mixture of experts by default; e4b's loop has none
RECIPE = ("lr", "weight_decay", "optim", "lr_schedule", "warmup_steps", "steps", "micro_batch", "accum", "seq", "r", "alpha", "seed", "lora_init", "adapter_dtype", "autocast")


class Refused(RuntimeError):
    pass


def require(ok, why):
    if not ok:
        raise Refused(why)


class Clock:
    """The parts of one wall clock. A part closes where the next one opens, so they add up to the whole."""

    def __init__(self, started, now=time.monotonic):
        self.now, self.last, self.parts = now, started, {}
        require(started <= now(), "the parent's clock is ahead of this process")

    def close(self, name):
        require(len(self.parts) < len(PARTS) and name == PARTS[len(self.parts)], f"the clock's part {name} is out of order")
        t = self.now()
        self.parts[name], self.last = t - self.last, t

    def report(self):
        require(tuple(self.parts) == PARTS, "the clock is not closed")
        whole, ours = sum(self.parts.values()), sum(self.parts[k] for k in OURS)
        return {"parts": self.parts, "with_our_start": whole, "seconds": whole - ours}


# ---- rows ---------------------------------------------------------------------------------------------------------------
def read_rows(path, doc):
    """The training rows the box made from the data file, held against the frozen set before anything is timed on them."""
    from bench.fullpass import fullpass_set as F
    rows = json.loads(Path(path).read_text())
    want = doc["train"]
    require([r["id"] for r in rows] == want["ids"] and F.digest([r["input_ids"] for r in rows]) == want["inputs_sha256"]
            and F.digest([r["labels"] for r in rows]) == want["labels_sha256"], "the training rows are not the frozen ones")
    return rows


def step_rows(rows, step, micro, accum):
    """The micro-batches of one optimizer step, each row once and in order."""
    at = step * micro * accum
    return [rows[at + j * micro:at + (j + 1) * micro] for j in range(accum)]


def trained(rows):
    """How many tokens count, after the shift."""
    return sum(t != MASKED for r in rows for t in r["labels"][1:])


def collate(torch, rows, pad, device):
    """Padded on the right to the longest row. Nothing is trained on in the padding."""
    width = max(len(r["input_ids"]) for r in rows)

    def pack(key, fill):
        return torch.tensor([r[key] + [fill] * (width - len(r[key])) for r in rows], device=device)
    mask = torch.tensor([[1] * len(r["input_ids"]) + [0] * (width - len(r["input_ids"])) for r in rows], device=device)
    return pack("input_ids", pad), mask, pack("labels", MASKED)


# ---- the two loops --------------------------------------------------------------------------------------------------------
def train_e4b(A, a, model, rows, x, watch):
    """Amendment 85's plain loop with the rows' own labels."""
    torch = A.torch
    params = [p for p in model.parameters() if p.requires_grad]
    opt, sched = A.make_optimizer(a, params)
    losses = []
    for i in range(int(a.steps)):
        batches = step_rows(rows, i, int(a.micro_batch), int(a.accum))
        items, total = trained([r for b in batches for r in b]), 0.0
        for batch in batches:
            ids, mask, labels = collate(torch, batch, x["pad_id"], A.T.DEV)
            loss = model(input_ids=ids, attention_mask=mask, labels=labels, num_items_in_batch=torch.tensor(items, device=A.T.DEV)).loss
            loss.backward()
            total = total + loss.detach()
            del loss
        torch.nn.utils.clip_grad_norm_(params, A.MAX_GRAD_NORM)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append(total)
    return [float(v) for v in losses], {"loop": "plain", "mixed_precision": "no", "max_grad_norm": A.MAX_GRAD_NORM}


class Counts(logging.Handler):
    """The tokens each step's loss is divided by, as Unsloth's own counter logs them (``unsloth_zoo/loss_utils.py:759``). TRL's trainer
    divides after the model's forward, so the model never sees the number."""
    LOGGER, LINE = "unsloth_zoo.log", "Unsloth: num_items_in_batch = "

    def __init__(self):
        super().__init__()
        self.counts = []

    def emit(self, record):
        text = record.getMessage()
        if text.startswith(self.LINE):
            tail = text[len(self.LINE):].strip()
            self.counts.append(int(tail) if tail.isdigit() else None)

    def __enter__(self):
        logging.getLogger(self.LOGGER).addHandler(self)
        return self

    def __exit__(self, *exc):
        logging.getLogger(self.LOGGER).removeHandler(self)


def train_unsloth(A, a, model, rows, x, watch):
    """Unsloth's own trainer. We name the recipe, the row order and ``ASKED``. The masks go in as TRL's ``completion_mask``: Unsloth takes a
    ``labels`` column for a forgotten collator and pads every micro-batch (``unsloth_zoo/dataset_utils.py:4425-4431``), which its users' rows don't get."""
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer                  # after the load, so these are the classes Unsloth put there
    data = Dataset.from_dict({"input_ids": [r["input_ids"] for r in rows], "completion_mask": [[int(t != MASKED) for t in r["labels"]] for r in rows]})
    asked = {**A.trainer_settings(a, os.path.join(a.out, "trainer")), **ASKED}
    trainer = SFTTrainer(model=model, processing_class=x.get("tokenizer_obj"), train_dataset=data, args=SFTConfig(**asked))
    watch.state = A.UnslothState(trainer.model, x.get("n_layers"), trainer)
    with Counts() as seen:
        trainer.train()
    losses = [float(e["loss"]) for e in trainer.state.log_history if "loss" in e]
    return losses, {"loop": "trainer", "asked": {k: v for k, v in asked.items() if k != "output_dir"}, "counts": seen.counts,
                    "settings": {k: A._plain(getattr(trainer.args, k)) for k in (*A.SETTINGS_KEPT, *ASKED) if hasattr(trainer.args, k)},
                    "aux_loss_enabled": A._plain(getattr(trainer, "aux_loss_enabled", None)),
                    "collator": f"{type(trainer.data_collator).__module__}.{type(trainer.data_collator).__name__}",
                    "mixed_precision": A._plain(getattr(getattr(trainer, "accelerator", None), "mixed_precision", None)),
                    "callbacks": sorted(f"{type(c).__module__}.{type(c).__name__}" for c in trainer.callback_handler.callbacks)}


LOOPS = {"e4b": train_e4b, "unsloth": train_unsloth}
IMPORTS = {"e4b": ("bitsandbytes", "accelerate", "nf4_qlora", "experts4bit_qlora", "experts4bit_qlora.train"), "unsloth": ("unsloth", "trl", "datasets", "peft", "bitsandbytes", "accelerate")}


def watch_class(A):
    class Watch(A.StepWatch):
        """Amendment 85's watch, which also closes two parts of the clock and keeps the loss divisor. What a step was given moves to the
        host once the step is over, so that 375 steps of it don't sit on the card."""

        def __init__(self, a, model, counter, clock):
            super().__init__(a, model, counter, None)
            self.clock, self.own_s, self.edges = clock, 0.0, []

        def _forward(self, module, args, kwargs):
            seen = sum(map(len, self.batches))
            super()._forward(module, args, kwargs)
            if sum(map(len, self.batches)) > seen:
                self.batches[-1][-1].update(items=kwargs.get("num_items_in_batch"), position_ids=kwargs.get("position_ids"))

        def _edge(self, last=False):
            done = self.steps_done
            A.T.cuda_sync()
            if done == 1:
                self.clock.close("first_step")
            if last:
                self.clock.close("other_steps")
            super()._edge(last)
            t = time.perf_counter()
            if done:
                self.batches[done - 1] = [{k: A._host(v) for k, v in b.items()} for b in self.batches[done - 1]]
                self.own_s += time.perf_counter() - t
            self.edges.append({"i": done, "t": time.time()})    # card_clock_timed.py reads the card between these
            if not last:
                self.t_step = time.perf_counter()
    return Watch


# ---- what the model was given --------------------------------------------------------------------------------------------
def lengths_in_line(batch):
    """The length of every row in a line of rows: as the batch says it, else from positions that start at zero again with each row, or None."""
    said, at = batch["packed_seq_lengths"], batch.get("position_ids")
    if said is not None or at is None:
        return None if said is None else said.flatten().tolist()
    at = at.flatten().tolist()
    starts = [i for i, p in enumerate(at) if p == 0]
    out = [b - a for a, b in zip(starts, [*starts[1:], len(at)], strict=True)]
    return out if at == [p for n in out for p in range(n)] else None


def given(torch, batch, rows):
    """None when one forward held exactly these rows with exactly their labels, padded on the right or end to end in one row. Otherwise
    the reason. Filler behind the rows is allowed when nothing in it is trained on."""
    ids, labels, mask = batch["input_ids"], batch["labels"], batch["attention_mask"]
    if ids is None or labels is None or ids.dim() != 2 or labels.shape != ids.shape:
        return "no token ids with labels of the same shape"
    if ids.shape[0] == len(rows) and (len(rows) == 1 or mask is not None):
        spans = [(r, 0) for r in range(len(rows))]
    elif ids.shape[0] == 1:
        ends = [0]
        for r in rows:
            ends.append(ends[-1] + len(r["input_ids"]))
        spans, mask = [(0, at) for at in ends[:-1]], None
        if (lengths_in_line(batch) or [])[:len(rows)] != [len(r["input_ids"]) for r in rows]:
            return "rows end to end without their lengths"
    else:
        return f"{ids.shape[0]} rows instead of {len(rows)}"
    count = 0
    for (line, at), row in zip(spans, rows, strict=True):
        n = len(row["input_ids"])
        if ids[line, at:at + n].tolist() != row["input_ids"]:
            return f"other tokens than row {row['id']}"
        if labels[line, at:at + n].tolist() != row["labels"]:
            return f"other labels than row {row['id']}"
        if mask is not None and (int(mask[line].sum()) != n or not bool(mask[line, :n].all())):
            return f"another mask than row {row['id']}"
        count += trained([row])
    if int((labels != MASKED).sum()) != sum(t != MASKED for r in rows for t in r["labels"]):
        return "labels outside the rows"
    return None


def ran(torch, steps, rows, micro, accum, counts=None):
    """Every forward against the registered rows: which were wrong, how many were done again, and the positions each step ran. ``counts``
    are the divisors a trainer used outside the model, one a step."""
    out = {"wrong": [], "again": 0, "positions": [], "forwards": sum(map(len, steps)), "in_one_row": 0}
    require(len(rows) == len(steps) * micro * accum, "the steps don't use every row once")
    for i, step in enumerate(steps):
        want, j = step_rows(rows, i, micro, accum), 0
        items = trained([r for b in want for r in b])
        for f, b in enumerate(step):
            why = given(torch, b, want[j]) if j < accum else "one forward too many"
            if why and j and given(torch, b, want[j - 1]) is None:
                out["again"] += 1                          # a forward that ran out of memory and was done again
                why = None
            else:
                j += 1                                     # a wrong forward uses up its place, so the next one is held against its own rows
            by = [int(v) for v in (b.get("items"), counts[i] if i < len(counts or []) else None) if v is not None]
            if why is None and (not by or set(by) != {items}):
                why = f"the loss was divided by {' or '.join(map(str, by)) or None} and not by {items}"
            if why:
                out["wrong"].append(f"step {i + 1}, forward {f + 1}: {why}")
            out["in_one_row"] += int(b["input_ids"] is not None and b["input_ids"].shape[0] < micro)
        if j != accum:
            out["wrong"].append(f"step {i + 1}: {j} micro-batches instead of {accum}")
        out["positions"].append(sum(int(b["input_ids"].numel()) for b in step if b["input_ids"] is not None))
    return out


# ---- the saved adapter ----------------------------------------------------------------------------------------------------
def save(framework, model, folder):
    """Each library's own way. Returns the file that holds the adapter."""
    if framework == "e4b":
        from experts4bit_qlora.train import save_adapter
        save_adapter(model, str(folder), "fullpass")
        return Path(folder) / "adapter_fullpass.pt"
    model.save_pretrained(str(folder))
    return Path(folder) / "adapter_model.safetensors"


def saved_tensors(torch, path):
    if path.suffix == ".pt":
        return torch.load(path, map_location="cpu", weights_only=True)
    from safetensors.torch import load_file
    return load_file(str(path))


def live_tensors(framework, model):
    """The adapter as the library itself would name it in its file."""
    if framework == "e4b":
        return {k: v for k, v in model.state_dict().items() if "lora" in k}
    from peft import get_peft_model_state_dict
    return get_peft_model_state_dict(model)


def same_values(torch, saved, live):
    """None when the file holds every adapter value of the live model, whatever type either uses. Otherwise the reason."""
    if set(saved) != set(live) or not live:
        return f"{len(set(live) - set(saved))} tensors missing from the file, {len(set(saved) - set(live))} not in the model"
    for name, v in live.items():
        here, there = v.detach().to("cpu", torch.float32), saved[name].to(torch.float32)
        if here.shape != there.shape or not torch.equal(here, there):
            return f"another value in {name}"
        if not bool(torch.isfinite(here).all()):
            return f"a value in {name} is not finite"
    return None


# ---- one side ---------------------------------------------------------------------------------------------------------------
def run(A, a, model_of, rows, clock, save_fn=save, loop=None):
    """Load, start values, train, save: the clock closes there. Then the checks. Returns the receipt, and where the files are."""
    T, torch = A.T, A.torch
    folder = Path(a.adapter_dir) / a.framework
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    clock.close("start")
    model, x = model_of(a)
    T.cuda_sync()
    clock.close("load")
    matched = T.apply_matched_init(model, a.lora_init, x.get("n_layers"), getattr(model, "config", None), attn_only=False)
    start = A.start_sha_as_bf16(model)
    T.cuda_sync()
    clock.close("matched_start")
    tok = x.get("tokenizer_obj")
    x["pad_id"] = next((v for v in (getattr(tok, "pad_token_id", None), getattr(tok, "eos_token_id", None)) if v is not None), 0)
    model.train()
    watch = watch_class(A)(a, model, A.NoCounter(), clock)
    with watch:
        losses, how = (loop or LOOPS[a.framework])(A, a, model, rows, x, watch)
    path = save_fn(a.framework, model, folder)
    clock.close("save")
    times = clock.report()                                 # from here on nothing is timed

    steps = watch.batches[:watch.steps_done]
    seen = ran(torch, steps, rows, int(a.micro_batch), int(a.accum), how.get("counts"))
    saved = saved_tensors(torch, path)
    why = same_values(torch, saved, live_tensors(a.framework, model))
    doc = {"framework": a.framework, "model": a.model, "revision": a.revision, "recipe": {k: getattr(a, k) for k in RECIPE}, "steps": watch.steps_done, "clock": times, "step_ms": watch.step_ms,
           "watch_own_s": watch.own_s, "losses": losses, "losses_finite": bool(losses) and all(map(math.isfinite, losses)), "lr_per_step": watch.lr, "loop": how, "given": seen,
           "other_optimizer_steps": watch.other_optimizer_steps, "start_sha_as_bf16": start, "arm_hook": {"record": {"edges": watch.edges}},
           "loaded": {k: x.get(k) for k in ("n_layers", "n_patched", "n_attn4", "moe_backend_selected", "unsloth_load_in_4bit", "unsloth_targets")}, "matched_start": {k: matched[k] for k in ("n_slots_set", "n_slots_expected", "complete", "b_nonzero")},
           "adapter_precision": watch.precision, "matmul_settings": watch.matmul, "peak_bytes": int(torch.cuda.max_memory_allocated()) if T.DEV == "cuda" else 0,
           "saved": {"file": path.name, "bytes": path.stat().st_size, "types": sorted({str(v.dtype) for v in saved.values()}), "differs": why,
                     "finite": bool(saved) and all(bool(torch.isfinite(v).all()) for v in saved.values())},
           "unsloth_state": {"steps": watch.states, "layers_kept": [[b.get("layers_kept") for b in s] for s in steps],
                             **{k: getattr(watch.state, k)() for k in ("retries", "weight_cache", "block_graphs", "clip_folding", "packed_rows")}} if watch.state else None}
    del saved
    slots, unmapped, _ = T.lora_slots(model, T.hidden_size_of(model)[0])
    require(not unmapped, f"{len(unmapped)} adapter tensors have no place in the common form")
    import hp1_lib
    doc["common"] = hp1_lib.export_canonical(model, slots, str(folder / "common.safetensors"), {"framework": a.framework})
    doc["base"] = base_weights(T, model)
    return doc


def base_weights(T, model, at_once=64):
    """Every frozen weight as this library decodes it: name, shape, type and the sha256 of its bytes, in the order of the names, folded into one
    digest. ``parts`` holds the same for each kind of weight in each layer, so that two digests that differ say where."""
    slots, regimes, layers = T.hp1_base_slots(model)
    names = {"|".join(map(str, key)): key for key in slots}
    lines, kinds, size, t0 = {}, {}, 0, time.monotonic()

    def read(name, w):
        return f"{name}|{'x'.join(map(str, w.shape))}|{w.dtype}|{hashlib.sha256(w.contiguous().view(T.torch.uint8).numpy()).hexdigest()}"
    order = sorted(names)
    with ThreadPoolExecutor(8) as pool, T.torch.no_grad():
        for i in range(0, len(order), at_once):
            held = [slots[names[n]][1]().detach().cpu() for n in order[i:i + at_once]]
            size += sum(w.numel() * w.element_size() for w in held)
            for n, w in zip(order[i:], held):
                k = kinds.setdefault(str(names[n][1]), {})
                what = f"{'x'.join(map(str, w.shape))} {w.dtype}"
                k[what] = k.get(what, 0) + 1
            lines.update(zip(order[i:], pool.map(read, order[i:], held)))
            del held
    parts = {}
    for n in order:
        parts.setdefault("|".join(n.split("|")[:2]), []).append(lines[n])
    marks = T.hp1_base_digest(model, slots)                                # layer 0 again by its stored bytes, against what the library decodes
    return {"digest": digest_of(lines[n] for n in order), "n_slots": len(order), "n_layers": layers, "bytes": size, "kinds": kinds, "regimes": regimes,
            "parts": {k: digest_of(v)[:16] for k, v in parts.items()}, "seconds": round(time.monotonic() - t0, 1),
            "raw_ok": marks["raw_ok"], "raw_checked": marks["raw_checked"], "raw_mismatch": marks["raw_mismatch"]}


def digest_of(lines):
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def options(A, framework, *, model, revision, out, steps, micro, accum):
    """Amendment 85's recipe for one side (``bench/tc1/tc1_run.sh``, ``tc1_pos85_family``) over other rows and steps."""
    side = ["--arm", "fused", "--attn-4bit", "1"] if framework == "e4b" else [
        "--arm", "unsloth", "--grad-ckpt", "unsloth", "--unsloth-targets", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"]
    return A.T.build_parser().parse_args([
        "--framework", framework, "--tag", framework, "--fam", "fullpass", "--model", model, "--revision", revision, "--steps", str(steps), "--seq", "2048",
        "--micro-batch", str(micro), "--accum", str(accum), "--autocast", "0", "--lr", "2e-4", "--r", "16", "--alpha", "16", "--seed", "3407", "--offload", "0",
        "--optim", "adamw_8bit", "--weight-decay", "0.001", "--lr-schedule", "linear", "--warmup-steps", "5", "--adapter-dtype", "native",
        "--lora-init", "matched:3407", "--unsloth-loader", "FastLanguageModel", "--prereg", "bench/fullpass/FULLPASS-PREREG.md",
        "--out", str(out), "--adapter-dir", str(Path(out) / "adapters"), "--tokens", "none", *side])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("framework", choices=("e4b", "unsloth"))
    ap.add_argument("--rows")
    ap.add_argument("--out")
    ap.add_argument("--import-only", action="store_true", help="import what a training imports and stop, so that its bytecode exists")
    o = ap.parse_args(argv)
    if o.import_only:
        import tc1_trainer_arm  # noqa: F401
        for name in IMPORTS[o.framework]:
            importlib.import_module(name)
        return
    require(o.rows and o.out, "a training needs --rows and --out")
    clock = Clock(float(os.environ[STARTED]))
    import tc1_trainer_arm as A

    from bench.fullpass import fullpass_set as F
    doc = json.loads((Path(__file__).parent / "fullpass_set.json").read_text())
    rows = read_rows(o.rows, doc)
    a = options(A, o.framework, model=doc["model"]["id"], revision=doc["model"]["revision"], out=o.out, steps=doc["updates"]["steps"], micro=F.MICRO, accum=F.ACCUM)
    require(A.torch.cuda.is_available(), "no CUDA device")
    cell = run(A, a, A.T.load_e4b if o.framework == "e4b" else A.T.load_unsloth, rows, clock)
    A.T.write_json(str(Path(o.out) / f"train-{o.framework}.json"), {**cell, "env": A.environment(a)})
    print(f"{o.framework}: {cell['clock']['seconds']:.1f} s to the saved adapter, {len(cell['given']['wrong'])} wrong forwards, base {cell['base']['digest'][:12]}", flush=True)


if __name__ == "__main__":
    main()
