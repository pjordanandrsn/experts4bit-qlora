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
import collections
import contextlib
import functools
import hashlib
import importlib
import importlib.metadata
import json
import logging
import math
import os
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for folder in (ROOT, ROOT / "bench" / "tc1", ROOT / "bench" / "hp1", ROOT / "bench" / "common"):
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
         "router_aux_loss_coef": 0.0,                      # TRL adds the router's load-balancing loss to a mixture of experts by default; e4b's loop has none
         "save_strategy": "no"}                            # its default also writes a checkpoint with the optimizer's state at the last step, inside the clock
GRADIENT_STEPS = 3                                         # the adapters' B halves start at zero and the first learning rate is zero, so an A half has no gradient before step 3
#: how far e4b's fast path may be from its plain loop, ||fast - plain|| / ||plain||, by the kind of module. A sum between two modules is one addition in
#: bf16, which rounds a value by 1/256 at most. fullpass_bar.py reads what these should be
BARS = {"experts": 0.03, "attention": 0.03, "norms": 0.03, "router": 0.03, "sums": 0.005}
#: bench/common/grad_gate.py's bound on each expert's own adapter gradient. Between two paths that round alike there would be none
GATE = {"relative": max(BARS["experts"], BARS["attention"]), "registered": "bench/fullpass/FULLPASS-PREREG.md",
        "reason": "both paths compute the experts in bf16 and add the same products in another order; between them lane RLG's worst expert was 0.0171 apart on this model, one module at a time"}
GATED = ("experts4bit-qlora", "grouped-nf4-gemm")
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


NO_CLOCK = types.SimpleNamespace(close=lambda name: None)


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
def one_step(A, a, model, rows, x, i, inside=contextlib.nullcontext):
    """The forwards and backwards of step ``i`` of e4b's loop, without the update. ``inside``: a context for each forward."""
    torch = A.torch
    batches = step_rows(rows, i, int(a.micro_batch), int(a.accum))
    items, total = trained([r for b in batches for r in b]), 0.0
    for batch in batches:
        ids, mask, labels = collate(torch, batch, x["pad_id"], A.T.DEV)
        with inside():
            loss = model(input_ids=ids, attention_mask=mask, labels=labels, num_items_in_batch=torch.tensor(items, device=A.T.DEV)).loss
        loss.backward()
        total = total + loss.detach()
        del loss
    return total


def train_e4b(A, a, model, rows, x, watch):
    """Amendment 85's plain loop with the rows' own labels."""
    torch = A.torch
    params = [p for p in model.parameters() if p.requires_grad]
    opt, sched = A.make_optimizer(a, params)
    losses = []
    for i in range(int(a.steps)):
        total = one_step(A, a, model, rows, x, i)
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


def gradient_watch(A):
    class Watch(watch_class(A)):
        """Looks at every trainable gradient right after the optimizer's step and before it is cleared. It changes nothing, and Unsloth may leave
        its clipping to the step: so what is read is finite and zero exactly where the gradient itself is."""

        def __init__(self, a, model):
            super().__init__(a, model, A.NoCounter(), NO_CLOCK)
            self.trained, self.gradients = [(n, p) for n, p in model.named_parameters() if p.requires_grad], []

        def _stepped(self, optimizer, args, kwargs):
            if not self.closed and self.optimizer in (None, optimizer):
                self.gradients.append({n: "none" if p.grad is None else "not finite" if not bool(A.torch.isfinite(p.grad).all()) else "some" if bool(p.grad.any()) else "zero"
                                       for n, p in self.trained})
            super()._stepped(optimizer, args, kwargs)
        _stepped._unsloth_step_observer = True             # as amendment 85's own: Unsloth keeps its fast path, which is the one to look at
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
def ready(A, a, model_of, clock):
    """The model as its library loads it, with the matched starting values."""
    T = A.T
    A.torch.manual_seed(a.seed)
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
    return model, x, matched, start


def apart(new, ref):
    """||new - ref|| / ||ref||, where a missing gradient counts as zero."""
    new, ref = (0.0 if t is None else t if isinstance(t, float) else t.detach().cpu().double() for t in (new, ref))
    gap, size = (float(abs(v) if isinstance(v, float) else v.norm()) for v in (new - ref, ref))
    return gap / size if size else math.inf if gap else 0.0


def lost(new, ref):
    """The positions that are exactly zero in one of the two and not in the other. One of thousands would not move ``apart``. A value a millionth of
    the largest position's size does not count: it can vanish in rounding."""
    if any(t is None or isinstance(t, float) for t in (new, ref)):
        return 0                                               # ``apart`` names a gradient that is missing whole
    n, r = (t.detach().cpu().float().reshape(-1, t.shape[-1]).norm(dim=1) for t in (new, ref))
    return int((((n == 0) & (r > 1e-6 * r.max())) | ((r == 0) & (n > 1e-6 * n.max()))).sum())


class Tape:
    """What each module was given in the timed path's own step, what it gave back, that output's gradient, and the gradient it passed down through
    its inputs. ``replay`` runs each one alone on the same input and output gradient, whatever path it takes by then: no rounding of an earlier
    layer comes with it. Because the output gradients are the timed path's own, a module that passes down a wrong one shows in ``inputs`` alone,
    and what goes wrong between two modules shows in ``joints`` alone. ``once``: modules that are taken in the first micro-batch only."""
    def __init__(self, torch, modules, once, device):
        self.torch, self.modules, self.device, self.once = torch, [*modules, *once], device, {n for n, _ in once}
        self.calls, self.recording, self.owed, self.open, self.outputs, self.inputs, self.gone = [], False, {}, {}, [], [], []

    def _moved(self, tree, device):
        def one(t):
            return t.detach().to(device, copy=True).requires_grad_(t.requires_grad) if isinstance(t, self.torch.Tensor) else t
        return self.torch.utils._pytree.tree_map(one, tree)

    @contextlib.contextmanager
    def forward(self):
        self.recording = True
        try:
            yield
        finally:
            self.recording = False

    def _live(self, tree):
        """The tensors of what a module takes or gives back that carry a gradient. A router gives back its logits too, which only an auxiliary loss reads."""
        return [t for t in self.torch.utils._pytree.tree_leaves(tree) if isinstance(t, self.torch.Tensor) and t.requires_grad]

    def _take(self, name):
        """The one run of a checkpointed layer that its backward goes through. e4b's own checkpoint runs the forward without gradients and again in
        the backward, and that second run counts. Another checkpoint's second run only restores what the first one had."""
        owed = self.owed.get(name, 0)
        if not self.torch.is_grad_enabled():
            self.owed[name] = owed + 1
            return False
        if not self.recording:
            self.owed[name] = max(owed - 1, 0)
        return (self.recording or owed > 0) and not (name in self.once and any(c["name"] == name for c in self.calls))

    @contextlib.contextmanager
    def hooks(self):
        tree_map = self.torch.utils._pytree.tree_map

        def tapped(tree, into):
            """The same tensors, each through a view of its own whose gradient goes ``into`` the list. So what is read of an input is this module's share and
            not the residual's too, and of an output what came from outside: a router's logits are also a step on the way to its weights."""
            def tap(t):
                if not isinstance(t, self.torch.Tensor) or not t.requires_grad:
                    return t
                i, t = len(into), t.view_as(t)
                into.append(None)
                t.register_hook(lambda g: into.__setitem__(i, g.detach().to("cpu", copy=True)))
                return t
            return tree_map(tap, tree)

        def before(name, mod, args, kwargs):
            if not self._take(name):
                return None
            self.open[name] = []
            return tapped((args, kwargs), self.open[name])

        def after(name, mod, args, kwargs, out):
            outs, passed = self._live(out), self.open.pop(name, None)
            if passed is None or not outs:
                return None
            args, kwargs = self._moved((args, kwargs), "cpu")
            call = {"name": name, "module": mod, "args": args, "kwargs": kwargs, "outs": [t.detach().to("cpu", copy=True) for t in outs], "grads": [], "passed": passed}
            self.calls.append(call)
            return tapped(out, call["grads"])
        handles = [h for n, m in self.modules for h in (m.register_forward_pre_hook(functools.partial(before, n), with_kwargs=True),
                                                        m.register_forward_hook(functools.partial(after, n), with_kwargs=True))]
        try:
            yield self
        finally:
            for h in handles:
                h.remove()

    def replay(self):                                          # deterministic in the backward, or the plain loop would not repeat itself on a card
        from experts4bit_qlora.engines.train_determinism import deterministic_backward
        self.outputs, self.inputs, self.gone = [], [], []
        for c in self.calls:
            args, kwargs = self._moved((c["args"], c["kwargs"]), self.device)
            outs = self._live(c["module"](*args, **kwargs))
            with deterministic_backward(True):
                self.torch.autograd.backward(*zip(*[(t, g.to(self.device)) for t, g in zip(outs, c["grads"], strict=True) if g is not None], strict=True))
            for what, into, pairs in (("the output of", self.outputs, zip(c["outs"], outs, strict=True)), ("the gradient passed down by", self.inputs, zip(c["passed"], [t.grad for t in self._live((args, kwargs))], strict=True))):
                for new, ref in pairs:
                    into.append((apart(new, ref), c["name"]))
                    if n := lost(new, ref):
                        self.gone.append((n, f"{what} {c['name']}"))

    def joints(self, layers):
        """Between two modules lie a residual sum and, around the layer, the checkpoint, whose second run has to read what the first one read. What a
        module was given has to be what the ones below gave back, up to the last norm, which runs once. What its output was given as gradient has to be
        what the ones above passed down. Read from the first micro-batch, where every module of a layer was taken."""
        first, found = {}, []
        for c in self.calls:
            first.setdefault(c["name"], c)

        def tokens(t):
            return 0.0 if t is None else t.double().reshape(-1, t.shape[-1])

        def joint(what, new, ref):
            found.append((apart(new, ref), what))
            if n := lost(new, ref):
                self.gone.append((n, what))

        def out(name, key):                                    # the output that carries the gradient
            return next(tokens(t) for t, g in zip(first[name][key], first[name]["grads"], strict=True) if g is not None)

        def took(name, i=0):
            return tokens(self._live((first[name]["args"], first[name]["kwargs"]))[i])

        def passed(name, i=0):
            return tokens(first[name]["passed"][i])
        after, above = ("norm", took("norm")), passed("norm")
        for i in reversed(range(layers)):
            before, attention, middle, router, experts = (f"{i}.{n}" for n in (ONCE[0], EVERY[0], ONCE[1], ONCE[2], EVERY[1]))
            for name, given, ref in ((*after, took(middle) + out(experts, "outs")), (middle, took(middle), took(before) + out(attention, "outs")), (attention, took(attention), out(before, "outs")),
                                     (router, took(router), out(middle, "outs")), (experts, took(experts), out(middle, "outs")), (f"{experts}, as the router's weights,", took(experts, 1), out(router, "outs"))):
                joint(f"what the modules below gave back, against the input of {name}", given, ref)
            for name, ref in ((experts, above), (attention, out(experts, "grads") + passed(middle)), (router, passed(experts, 1)), (middle, passed(experts) + passed(router)), (before, passed(attention))):
                joint(f"what the modules above passed down, against the gradient given to {name}", out(name, "grads"), ref)
            after, above = (before, took(before)), out(attention, "grads") + passed(before)
        return found


def kind(name):
    return next((k for part, k in (("mlp.experts", "experts"), ("self_attn", "attention"), ("mlp.gate", "router")) if part in name), "norms")


def worst(gaps, bar=lambda name: 1.0):
    """The largest gap, as a share of its module's bar, and that module. A NaN is the worst there is."""
    return max(gaps, key=lambda g: (g[0] != g[0], g[0] / bar(g[1])), default=(math.nan, "no module"))


def by_expert(new, ref, name):
    """``apart`` for one adapter. A stack holds one for each expert, and the worst of them counts, by its number."""
    if new is None or ref is None or ref.dim() < 3:
        return apart(new, ref), name
    return worst([(apart(n, r), f"{name}[{i}]") for i, (n, r) in enumerate(zip(new, ref, strict=True))])


def furthest(gaps, most=3):
    """The largest gaps by kind of module and by what was compared, each module once."""
    found = {}
    for what, pairs in gaps.items():
        once = {}
        for g in pairs:
            once[g[1]] = worst([g, once.get(g[1], (-1.0, g[1]))])
        for gap, name in sorted(once.values(), key=lambda g: (g[0] != g[0], g[0]), reverse=True):
            into = found.setdefault("sums" if what == "joint" else kind(name), {}).setdefault(what, [])
            if len(into) < most:
                into.append({"name": name, "relative": gap if math.isfinite(gap) else None})
    return found


def first_step(A, a, rows, x):
    """What a gradient check and the timed training must share: the frozen start, the first step's batch as it is padded, the package commits and the loss."""
    first = rows[:int(a.micro_batch) * int(a.accum)]
    batch = {f"{k}_{i}": v for i, two in enumerate(step_rows(first, 0, int(a.micro_batch), int(a.accum))) for k, v in zip(("input_ids", "mask", "labels"), collate(A.torch, two, x["pad_id"], "cpu"))}
    return {"base": {"model": f"{a.model}@{a.revision}", "quantization": "nf4"}, "batch": batch, "commits": {k: A.installed_commit(k) for k in GATED},
            "objective": f"summed CE over the step's {trained(first)} label tokens, {a.accum} micro-batches of {a.micro_batch}"}


EVERY, ONCE = ("self_attn", "mlp.experts"), ("input_layernorm", "post_attention_layernorm", "mlp.gate")               # of each layer: in every micro-batch, and in the first


def fused_calls():
    """How often each part of e4b's fast path ran that is not an expert stack. Its experts count themselves when they are switched off."""
    from experts4bit_qlora.engines import rmsnorm_train, rope_train, train_qkv_fuse
    return {"rotary": rope_train.ROPE_TRAIN_STATS["calls"], "q/k/v": train_qkv_fuse.TRAIN_QKV_STATS["calls"], "norms": rmsnorm_train.RMSNORM_TRAIN_STATS["calls"]}


def against_plain(A, a, model, rows, x, out, plain, gate):
    """The timed path's own first step, whole, against e4b's plain loop on the same input and output gradient, one module at a time: attention, experts,
    router and norms. Then the sums between them. Every adapter that is installed counts. Returns what the receipt says of it; the gate's own record
    goes to ``out``."""
    from experts4bit_qlora.engines.train_determinism import enable_training_determinism
    gate.check_tolerance(GATE)
    model.train()
    torch, layers = A.torch, model.model.layers
    held, once = ([(f"{i}.{n}", layer.get_submodule(n)) for i, layer in enumerate(layers) for n in names] for names in (EVERY, ONCE))
    once.append(("norm", model.model.norm))
    tape = Tape(torch, held, once, A.T.DEV)
    inside = {id(p) for _, m in held for p in m.parameters()}
    require(all(id(p) in inside for _, p in gate.installed_adapters(model)), "an adapter outside the modules that are held against the plain loop")
    same, before = first_step(A, a, rows, x), fused_calls()
    with tape.hooks():                                         # the path as it is timed: the deterministic mode comes on after it, for the plain loop alone
        new = gate.read(model, lambda: one_step(A, a, model, rows, x, 0, tape.forward), arm="fused", **same)
    fused = {k: n - before[k] for k, n in fused_calls().items()}
    due, took = {**{n: int(a.accum) for n, _ in held}, **{n: 1 for n, _ in once}}, collections.Counter(c["name"] for c in tape.calls)
    many = sorted(n for n in due if took[n] > due[n])
    require(not many, f"{len(many)} modules ran more often than once a micro-batch, first {', '.join(many[:3])}")
    off, cut = plain(model), sorted({n for n in due if took[n] < due[n]} | {c["name"] for c in tape.calls if not any(g is not None for g in c["grads"])})       # a checkpointed layer whose output gets none is never run with gradients
    own = [".".join(filter(None, (n, k))) for n, m in held + once if not n.endswith("mlp.experts") for k, part in m.named_modules() if "forward" in vars(part)]       # the experts are counted by e4b's switch
    said = {"training": all(m.training for m in model.modules()), "modules": len(due), "calls": len(tape.calls), "switched_off": off, "still_replaced": len(own), "fused_calls": fused}
    if cut:                                                    # nothing to replay with, and no record: the timed path itself lost it
        return {"verdict": "DIFFER", "why": [f"no gradient reaches the output of {len(cut)} modules, first {', '.join(cut[:3])}"], **said}

    def again():                                               # the loss is not computed anew: its own gradient is in what was taken
        tape.replay()
        return new["loss"]
    enable_training_determinism()
    before = fused_calls()
    ref, control = (gate.read(model, again, arm="plain", **same) for _ in range(2))
    still = [k for k, n in fused_calls().items() if n != before[k]]
    record = gate.compare(ref, new, GATE, control=control)
    gate.write(record, str(Path(out) / "grad_gate-e4b.json"))
    says, why = gate.verdict(record)
    far, gaps = [w for w in why if w.endswith(" gradients different")], {"output": tape.outputs, "passed_down": tape.inputs, "joint": tape.joints(len(layers)),
                                                                          "gradient": [by_expert(new["grads"][n], g, n) for n, g in ref["grads"].items()]}
    said["furthest"] = furthest(gaps)
    for what, words in (("output", "the output of "), ("passed_down", "the gradient passed down by "), ("joint", ""), ("gradient", "the gradient of ")):
        def bar(name, what=what):
            return BARS["sums" if what == "joint" else kind(name)]
        gap, where = worst(gaps[what], bar)
        if not gap <= bar(where) and (what != "gradient" or gap <= GATE["relative"]):                    # beyond that the gate itself names it
            far.append(f"{words}{where} is {gap:.3g} away")
    why = [*(w for w in why if w not in far), *far]
    said["too_far"] = far                                      # of ``why``, the distances alone. Anything else is a fault at any bar
    said["positions_lost"] = sum(n for n, _ in tape.gone)
    why = [*why, *(f"{n} positions of {what} are zero on one side alone" for n, what in sorted(tape.gone, reverse=True)[:3]), *(f"e4b's fused {k} still ran in the plain loop" for k in still),
           *([f"{len(own)} modules do not run their class's own forward in the plain loop, first {', '.join(own[:3])}"] if own else []),
           *(f"e4b's fused {k} ran {n} times in the timed path, less than once a layer and micro-batch" for k, n in fused.items() if n < len(layers) * int(a.accum) and A.T.DEV == "cuda")]
    return {"verdict": "DIFFER" if why and says == "PASS" else says, "why": why, **said, "worst_gradient": record["worst"], "slices": record["slices"]}


def rotary():
    """How often e4b's fused rotary embedding ran, and the version of the package ``kernels``. Where that is installed transformers wraps the function
    that e4b replaces, and the fused one stays off without a word."""
    from experts4bit_qlora.engines.rope_train import ROPE_TRAIN_STATS
    try:
        found = importlib.metadata.version("kernels")
    except importlib.metadata.PackageNotFoundError:
        found = None
    return {**ROPE_TRAIN_STATS, "kernels": found}


def rotary_why(turned, device="cuda"):
    """Why a run is not e4b at its defaults. The fused kernel runs on a card alone."""
    return [] if device != "cuda" or type(turned.get("calls")) is int and turned["calls"] > 0 else [f"e4b's fused rotary embedding never ran, or that is unread ({turned})"]


def gradients(A, a, model_of, rows, loop=None, out=None, plain=None):
    """The first steps of the same training, for their gradients alone. Every one is finite, every B half has some at step 1, and every A half at
    step 3. Nothing is timed or saved. ``wrong`` names what does not hold."""
    model, x, matched, start = ready(A, a, model_of, NO_CLOCK)
    slots, unmapped, _ = A.T.lora_slots(model, A.T.hidden_size_of(model)[0])
    half = {id(s[k]): k for s in slots for k in "AB"}
    watch = gradient_watch(A)(a, model)
    with watch:
        losses, how = (loop or LOOPS[a.framework])(A, a, model, rows, x, watch)
    seen, names = watch.gradients, {k: [n for n, p in watch.trained if half.get(id(p)) == k] for k in ("A", "B")}
    wrong = [] if matched["complete"] and not unmapped else ["the matched start values are incomplete"]
    if len(seen) != GRADIENT_STEPS or watch.steps_done != GRADIENT_STEPS:
        wrong.append(f"{len(seen)} steps instead of {GRADIENT_STEPS}")
    if not names["A"] or len(names["A"]) + len(names["B"]) != len(watch.trained):
        wrong.append(f"{len(watch.trained)} trained tensors, of which {len(names['A'])} are A halves and {len(names['B'])} B halves")
    for i, step in enumerate(seen):
        must = {0: names["B"], GRADIENT_STEPS - 1: [n for n, _ in watch.trained]}.get(i, [])
        off = [f"{n}: {v}" for n, v in step.items() if v == "not finite" or (n in must and v != "some")]
        if off:
            wrong.append(f"step {i + 1}: {len(off)} of {len(step)} trained tensors, first {', '.join(off[:3])}")
    given = ran(A.torch, watch.batches[:watch.steps_done], rows, int(a.micro_batch), int(a.accum), how.get("counts"))
    wrong += given["wrong"][:3]
    held = None
    if a.framework == "e4b":                                                                              # last: it leaves the model on the plain loop
        import grad_gate
        from experts4bit_qlora import disable_fast_train
        wrong += rotary_why(rotary(), A.T.DEV)
        held = against_plain(A, a, model, rows, x, out, plain or disable_fast_train, grad_gate)
        wrong += [f"against the plain loop: {w}" for w in held["why"]] + ([] if held["switched_off"] == x["n_patched"] else [f"{held['switched_off']} of {x['n_patched']} expert modules went back to the plain loop"])
    return {"framework": a.framework, "steps": len(seen), "trained": {k: len(v) for k, v in names.items()}, "kinds": [{v: list(s.values()).count(v) for v in sorted(set(s.values()))} for s in seen],
            "losses": losses, "lr_per_step": watch.lr, "start_sha_as_bf16": start, "wrong": wrong, "holds": not wrong, "against_plain": held,
            "unsloth_state": {"steps": watch.states, "clip_folding": watch.state.clip_folding()} if watch.state else None}


def run(A, a, model_of, rows, clock, save_fn=save, loop=None):
    """Load, start values, train, save: the clock closes there. Then the checks. Returns the receipt, and where the files are."""
    T, torch = A.T, A.torch
    folder = Path(a.adapter_dir) / a.framework
    folder.mkdir(parents=True, exist_ok=True)
    model, x, matched, start = ready(A, a, model_of, clock)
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
    if a.framework == "e4b":                               # the gradient check stands for this training only if it took the same first step
        import grad_gate
        same = first_step(A, a, rows, x)
        doc["first_step"], doc["rotary"] = {**same, "batch": grad_gate.batch_sha256(same["batch"])}, rotary()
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


def set_up(framework, rows, out, steps=None):
    """In a process on a card: the trainer arm, its options, its loader and the frozen rows."""
    import tc1_trainer_arm as A

    from bench.fullpass import fullpass_set as F
    doc = json.loads((Path(__file__).parent / "fullpass_set.json").read_text())
    rows = read_rows(rows, doc)
    a = options(A, framework, model=doc["model"]["id"], revision=doc["model"]["revision"], out=out, steps=steps or doc["updates"]["steps"], micro=F.MICRO, accum=F.ACCUM)
    require(A.torch.cuda.is_available(), "no CUDA device")
    return A, a, A.T.load_e4b if framework == "e4b" else A.T.load_unsloth, rows


def look(framework, rows, out, step=1, **how):
    """The look at the first gradients, on the rows of ``step`` and the two after it. Leaves its receipt in ``out`` and says whether they hold."""
    A, a, model_of, rows = set_up(framework, rows, out, GRADIENT_STEPS)
    each = int(a.accum) * int(a.micro_batch)
    got = gradients(A, a, model_of, rows[(step - 1) * each:(step - 1 + GRADIENT_STEPS) * each], out=out, **how)
    A.T.write_json(str(Path(out) / f"gradients-{framework}.json"), got)
    print(f"{framework}: gradients of {got['steps']} steps {'hold' if got['holds'] else 'DO NOT HOLD: ' + '; '.join(got['wrong'])}", flush=True)
    return got["holds"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("framework", choices=("e4b", "unsloth"))
    ap.add_argument("--rows")
    ap.add_argument("--out")
    ap.add_argument("--import-only", action="store_true", help="import what a training imports and stop, so that its bytecode exists")
    ap.add_argument("--gradients", action="store_true", help=f"take the first {GRADIENT_STEPS} steps and look at their gradients. Nothing is timed or saved")
    o = ap.parse_args(argv)
    if o.import_only:
        import tc1_trainer_arm  # noqa: F401
        for name in IMPORTS[o.framework]:
            importlib.import_module(name)
        return
    require(o.rows and o.out, "a training needs --rows and --out")
    if o.gradients:
        return 0 if look(o.framework, o.rows, o.out) else 1
    clock = Clock(float(os.environ[STARTED]))
    knobs = {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_")}                                # as it was started: Unsloth sets more of its own when it is imported
    A, a, model_of, rows = set_up(o.framework, o.rows, o.out)
    cell = run(A, a, model_of, rows, clock)
    A.T.write_json(str(Path(o.out) / f"train-{o.framework}.json"), {**cell, "env": {**A.environment(a), "unsloth_env": knobs}})
    print(f"{o.framework}: {cell['clock']['seconds']:.1f} s to the saved adapter, {len(cell['given']['wrong'])} wrong forwards, base {cell['base']['digest'][:12]}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
