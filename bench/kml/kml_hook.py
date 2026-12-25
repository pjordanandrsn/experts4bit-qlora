# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KML's two hooks into the training arm (bench/tc1/tc1_arm.py, ``load_arm_hook``): ``TC1_ARM_HOOK=kml_hook:make`` observes a timed draw, and
``kml_hook:gate`` checks an arm's gradients before any draw is timed, and trains nothing.

One thing it sets, before the first forward: ``KML_WHOLE_LAYERS=n`` takes the checkpoint off the last n decoder layers, attention and MoE
together. The package has no setting for that. Everything else is read.
During the run: at every step edge the time (the stamp that ``card_clock_timed.py`` judges a draw's clock by, in its form), the allocator's
peaks and the memory in use on the card outside the allocator; at the start of every micro-batch, and after the last one before the gradients are
clipped, the host's clock and a CUDA event, the same in every arm and without waiting for the card; and once, after the first optimizer step has
created its state and before the gradients are cleared, what the trainable side holds in bytes.
After the run, when the arm has read its own numbers, it runs two micro-batches untimed, one of about a third of the longest one's length and then
the longest, each twice without clearing the gradients between, and reads the memory window by window. Two arms that differ only in kept layers
differ there by the kept layers alone; two lengths tell the bytes of a position from those that are always there. The same passes show how often
each layer's attention ran, and whether every trainable tensor got a gradient."""
import atexit
import hashlib
import json
import os
import re
import sys
import time

import torch

GROUPS = (("experts", ".experts."), ("attention", "self_attn"))


def group(name):
    return next((g for g, part in GROUPS if part in name), "other")


def _storages(tensors, seen):
    """Bytes of the storages behind ``tensors``, each storage once over the whole count."""
    n = 0
    for t in tensors:
        s = t.untyped_storage()
        if s.nbytes() and s.data_ptr() not in seen:
            seen.add(s.data_ptr())
            n += s.nbytes()
    return n


def _tensors(v):
    if torch.is_tensor(v):
        return [v]
    if isinstance(v, dict):
        return [t for x in v.values() for t in _tensors(x)]
    if isinstance(v, (list, tuple)):
        return [t for x in v for t in _tensors(x)]
    return []


def trainable_bytes(named, optimizer):
    """``{group: {"parameters" | "gradients" | "optimizer state": bytes, "numel": n, "dtypes": {...}}}``. A master copy that the optimizer keeps
    in its state counts there."""
    out, seen = {}, set()
    for name, p in named:
        if not p.requires_grad:
            continue
        g = out.setdefault(group(name), {"numel": 0, "parameters": 0, "gradients": 0, "optimizer state": 0, "dtypes": {}})
        g["numel"] += p.numel()
        g["parameters"] += _storages([p.data], seen)
        g["gradients"] += _storages([p.grad], seen) if p.grad is not None else 0
        state = _tensors(optimizer.state.get(p, {}))
        g["optimizer state"] += _storages(state, seen)
        for what, ts in (("parameter", [p]), ("gradient", [p.grad] if p.grad is not None else []), ("state", state)):
            for t in ts:
                k = f"{what} {str(t.dtype).removeprefix('torch.')}"
                g["dtypes"][k] = g["dtypes"].get(k, 0) + 1
    return out


def decoder_layers(model):
    return [m for m in model.modules() if hasattr(m, "_gradient_checkpointing_func") and hasattr(m, "self_attn")]          # the model carries the first too


def keep_whole_layers(model, n):
    """No checkpoint on the last ``n`` decoder layers: their forward keeps all it saves, and nothing of them runs again."""
    layers = decoder_layers(model)
    if not 0 < n <= len(layers) or not all(m.gradient_checkpointing for m in layers):
        raise ValueError(f"KML_WHOLE_LAYERS={n}: {len(layers)} decoder layers, {sum(bool(m.gradient_checkpointing) for m in layers)} of them checkpointed whole")
    for m in layers[-n:]:
        m.gradient_checkpointing = False


def set_up(model):
    """The arm's whole layers, if it has any; their number."""
    n = int(os.environ.get("KML_WHOLE_LAYERS") or 0)
    if n:
        keep_whole_layers(model, n)
    return n


def kept_at(model):
    """Which decoder layers, counted from 0, keep something, read from the layers themselves: ``{"MoE half": [...], "whole": [...]}``."""
    off = [(i, m) for i, m in enumerate(decoder_layers(model)) if not getattr(m, "gradient_checkpointing", False)]
    return {"MoE half": [i for i, m in off if hasattr(m, "_e4b_keep_refs")], "whole": [i for i, m in off if not hasattr(m, "_e4b_keep_refs")]}


def is_oom(e):
    """What the training arm's own ``is_oom`` accepts: CUDA also says it in other errors than PyTorch's."""
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def outside_the_allocator(cuda):
    """Bytes in use on the card that PyTorch's allocator does not hold: CUDA's own, and another process's if there is one."""
    free, total = cuda.mem_get_info()
    return int(total - free) - int(cuda.memory_reserved())


def as_it_is(model, whole):
    """What the arm runs, read from the model and the packages in this process and not from what was asked for."""
    try:
        from experts4bit_qlora.engines.moe_keep import moe_keep_installed
        kept = moe_keep_installed(model)                   # from the modules; the first version that trains a kept layer's attention has it
    except ImportError:
        kept = None
    try:
        from experts4bit_qlora.engines.train_qkv_fuse import TRAIN_QKV_STATS
        fused = {k: TRAIN_QKV_STATS[k] for k in ("fused", "refused")}
    except ImportError:
        fused = None
    try:
        import nf4_qlora
        compact = bool(nf4_qlora._compact_delta_enabled())
    except (ImportError, AttributeError):
        compact = None
    return {"asked": {k: os.environ.get(k) for k in ("E4B_MOE_KEEP_LAYERS", "NF4_QLORA_COMPACT_DELTA", "E4B_CKPT_OFFLOAD", "KML_WHOLE_LAYERS")},
            "layers_kept": kept, "whole_layers": whole, "kept_at": kept_at(model), "attention_fused": fused, "checkpoints": checkpoint_forms(model), "compact_delta": compact}


def launches():
    """Triton's version, the one that the installed torch asks for, and how many launches each package bound itself or left to Triton. Neither
    package binds a launch under a Triton that it doesn't list. Beside them the calls of the fused rotary, which stays off where "kernels" is installed."""
    import importlib.metadata as md

    def of(module, attr):
        try:
            return dict(getattr(__import__(module, fromlist=[attr]), attr))
        except (ImportError, AttributeError):
            return None
    try:
        version = md.version("triton")
        wanted = [r.split(";")[0].strip() for r in md.requires("torch") or () if re.match(r"triton\s*([<>=~!(;]|$)", r)]
    except md.PackageNotFoundError:
        version, wanted = None, None
    return {"triton": version, "torch_asks_for": wanted, "experts4bit-qlora": of("experts4bit_qlora.engines.triton_prebind", "PREBIND_STATS"),
            "grouped-nf4-gemm": of("_triton_shim", "PREBIND_STATS"),
            "fused_rotary": of("experts4bit_qlora.engines.rope_train", "ROPE_TRAIN_STATS"), "kernels_installed": any(md.distributions(name="kernels"))}


def installed_commits():
    """What pip wrote down for the two packages, as the training arm reads it."""
    import importlib.metadata as md
    out = {}
    for name in ("experts4bit-qlora", "grouped-nf4-gemm"):
        try:
            out[name] = json.loads(md.distribution(name).read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
        except (md.PackageNotFoundError, ValueError):
            out[name] = None
    return out


class AttentionRuns:
    """How often each layer's attention ran inside the ``with``, by its output projection: called inside a checkpoint and outside alike."""

    def __init__(self, model):
        self.layers = decoder_layers(model)

    def __enter__(self):
        self.runs = [0] * len(self.layers)
        self.hooks = [m.self_attn.o_proj.register_forward_pre_hook(lambda *a, _i=i: self.runs.__setitem__(_i, self.runs[_i] + 1)) for i, m in enumerate(self.layers)]
        return self

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()

    def a_pass(self, passes):
        """``{times: layers}`` of one of ``passes`` like ones; the bare counts when they do not divide."""
        if any(n % passes for n in self.runs):
            return self.runs
        return {str(n): self.runs.count(passes * n) for n in sorted({r // passes for r in self.runs})}


def gradients(named):
    """The trainable tensors that a backward left without a gradient, with a zero one, or with one that is not finite, by name."""
    out = {"tensors": 0, "missing": [], "zero": [], "not finite": []}
    for name, p in named:
        if p.requires_grad:
            out["tensors"] += 1
            top = None if p.grad is None else float(p.grad.detach().abs().max())
            if top is None or top == 0 or top != top or top == float("inf"):
                out["missing" if top is None else "zero" if top == 0 else "not finite"].append(name)
    return out


def checkpoint_forms(model):
    """``{"layer reentrant" | "layer non-reentrant" | "attention non-reentrant" | ...: n}``: what each decoder layer runs again in the backward,
    and through which of PyTorch's two checkpoints. The two differ in speed by themselves, and a kept layer's attention stays on the one that
    Hugging Face set while the other layers move to e4b's default, so the scoring has to know."""
    try:
        from experts4bit_qlora.engines.ckpt_offload import offloaded_checkpoint, reentrant_checkpoint
    except ImportError:
        return None
    out = {}
    for m in decoder_layers(model):
        if getattr(m, "gradient_checkpointing", False):
            found = [("layer", m._gradient_checkpointing_func)]
        else:
            found = [("attention" if c is m.self_attn else "another part", (c.forward.__kwdefaults__ or {}).get("_ckpt"))
                     for c, _ in getattr(m, "_e4b_keep_refs", ())] or [("nothing", None)]
        for what, f in found:
            form = ("reentrant" if f is reentrant_checkpoint else "reentrant, inputs in host memory" if f is offloaded_checkpoint else
                    {True: "reentrant", False: "non-reentrant"}.get((getattr(f, "keywords", None) or {}).get("use_reentrant"), "unknown"))
            k = what if what == "nothing" else f"{what} {form}"
            out[k] = out.get(k, 0) + 1
    return out


def read_rows(args):
    with open(args.tokens, encoding="utf-8") as f:
        return [[int(t) for t in r] for r in json.load(f)["train"]]


def padded(rows, k, m, device):
    """Micro-batch ``k`` as the training loop forms it, the rows repeating: ``{"input_ids", "attention_mask", "labels"}``."""
    batch = [rows[(k * m + j) % len(rows)] for j in range(m)]
    width = max(map(len, batch))
    ids, labels, mask = torch.zeros((m, width), dtype=torch.long), torch.full((m, width), -100, dtype=torch.long), torch.zeros((m, width), dtype=torch.long)
    for j, r in enumerate(batch):
        ids[j, :len(r)] = labels[j, :len(r)] = torch.tensor(r)
        mask[j, :len(r)] = 1
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device), "labels": labels.to(device)}


def first_step(args, device="cpu"):
    """The first optimizer step of every arm: its micro-batches, their trained tokens, and what the shared gate's record says of it. A timed draw
    writes the same down, so that the step whose gradients were checked is the one that it ran."""
    import kml_grad_gate as grad_gate
    rows, m = read_rows(args), int(args.micro_batch)
    batches = [padded(rows, k, m, device) for k in range(int(args.accum))]
    items, tensors = sum(trained_tokens(b) for b in batches), {f"{k} {name}": t for k, b in enumerate(batches) for name, t in b.items()}
    return batches, items, tensors, {
        "base": {"model": f"{args.model}@{args.revision}", "quantization": "nf4", "attention": "nf4"}, "batch_sha256": grad_gate.batch_sha256(tensors),
        "objective": f"cross entropy summed over the trained tokens of {len(batches)} micro-batches, over their number, {int(items)}"}


def slots(rows, m, k):
    """The padded token positions of micro-batch ``k``; the rows repeat, as the training loop reads them."""
    return m * max(len(rows[(k * m + j) % len(rows)]) for j in range(m))


def longest(rows, m, count):
    """``(index, padded token slots)`` of the longest of the first ``count`` micro-batches."""
    k = max(range(count), key=lambda k: slots(rows, m, k))
    return k, slots(rows, m, k)


def trained_tokens(batch):
    return (batch["labels"][:, 1:] != -100).sum()


def loss_of(model, args, batch, items):
    """A micro-batch's loss as the training loop computes it: its trained tokens' sum over ``items``, those of the whole step."""
    with torch.enable_grad(), torch.autocast(batch["input_ids"].device.type, dtype=torch.bfloat16, enabled=bool(getattr(args, "autocast", False))):
        return model(**batch, num_items_in_batch=items).loss


class Observer:
    def __init__(self, cuda=None):
        self.cuda, self.edges, self.trainable, self.handle = cuda or torch.cuda, [], None, None
        self.untouched = None
        self.steps = []                                    # per step: the marks of its micro-batches and of its end

    def _mark_before_clipping(self):
        """The arm looks ``clip_grad_norm_`` up at each call. Clipping reads every gradient, so its time is not the last micro-batch's."""
        real = torch.nn.utils.clip_grad_norm_

        def marked(*a, **k):
            self._mark(0)
            return real(*a, **k)
        torch.nn.utils.clip_grad_norm_ = marked
        self.leave_clipping = lambda: setattr(torch.nn.utils, "clip_grad_norm_", real)

    def post_load(self, args, model):
        self.args, self.model = args, model
        self.whole = set_up(model)
        if os.environ.get("KML_WHERE"):
            atexit.register(self._ended_early, os.environ["KML_WHERE"])
        self.after_load = int(self.cuda.memory_allocated())
        from torch.optim.optimizer import register_optimizer_step_post_hook
        self.handle = register_optimizer_step_post_hook(self._stepped)
        # the arm's own hook opens a step from the first forward, before this one marks it
        self.forwards = model.register_forward_pre_hook(self._micro_batch, with_kwargs=True)
        self._mark_before_clipping()

    def _ended_early(self, path):
        """A draw that ends inside its steps, out of memory for one, says where, and what it was: the arm's receipt knows the step only."""
        if self.steps and len(self.steps) <= int(self.args.steps):
            sizes = [m[0] for m in self.steps[-1]]
            doc = {"step": len(self.steps), "micro_batch": sum(n > 0 for n in sizes), "positions": next((n for n in reversed(sizes) if n > 0), None),
                   "after_the_last_backward": 0 in sizes, "outside_the_allocator": outside_the_allocator(self.cuda), "record": self.identity()}
            with open(path, "w", encoding="utf-8") as f:
                json.dump(doc, f)

    def identity(self):
        """What this process runs, by its own reading: what a finished draw is judged by, and what an unfinished one has to show."""
        return {**as_it_is(self.model, self.whole), "first_step": first_step(self.args)[-1], "launches": launches()}

    def _mark(self, positions):
        if self.steps:                                     # not before the first step: the held-out rows are read then
            event = self.cuda.Event(enable_timing=True)
            event.record()
            self.steps[-1].append((positions, time.perf_counter(), event))

    def _micro_batch(self, module, args, kwargs):
        if module.training and torch.is_grad_enabled():
            self._mark(int(kwargs.get("input_ids", args[0] if args else None).numel()))

    def _stepped(self, optimizer, args, kwargs):
        if self.trainable is not None:                     # the first step only: the state exists and the gradients are not cleared yet
            return
        self.trainable = trainable_bytes(self.model.named_parameters(), optimizer)
        self.untouched = [n for n, p in self.model.named_parameters() if p.requires_grad and p.grad is None]
        self.trainable_allocated = int(self.cuda.memory_allocated())

    def step_edge(self, i):
        now = time.time()                                  # first: the reads below must not move the stamp
        if self.trainable is not None and self.handle is not None:
            self.handle.remove()                           # here and not in the hook: PyTorch is walking its list of hooks then, and the arm has one too
            self.handle = None
        self._mark(-1)                                     # the end of the step before; the arm has waited for the card
        self.steps.append([])
        if i >= int(self.args.steps):
            self.forwards.remove()
            self.leave_clipping()
        self.card = int(self.cuda.mem_get_info()[1])
        self.edges.append({"i": int(i), "t": now, "peak_allocated": int(self.cuda.max_memory_allocated()), "peak_reserved": int(self.cuda.max_memory_reserved()),
                           "outside_the_allocator": outside_the_allocator(self.cuda)})

    def micro_batches(self):
        """Per step: the padded positions of each micro-batch and the milliseconds from its start to the next mark, on the card and on the host; the
        last pair is the clipping and the optimizer's step."""
        out = []
        for marks in self.steps:
            if marks and marks[-1][0] == -1:
                pairs = list(zip(marks, marks[1:]))
                out.append({"positions": [m[0] for m in marks if m[0] > 0], "card_ms": [round(a[2].elapsed_time(b[2]), 3) for a, b in pairs],
                            "host_ms": [round((b[1] - a[1]) * 1e3, 3) for a, b in pairs]})
        return out

    def _window(self, run):
        self.cuda.reset_peak_memory_stats()
        out = run()
        self.cuda.synchronize()
        return out, {"peak": int(self.cuda.max_memory_allocated()), "after": int(self.cuda.memory_allocated())}

    def two_lengths(self):
        """Untimed: the micro-batch nearest a third of the longest one's positions, then the longest. The short one first: an arm with no room for
        the long one still has its reading."""
        a = self.args
        rows, m = read_rows(a), int(a.micro_batch)
        in_run, count = longest(rows, m, int(a.steps) * int(a.accum)), max(int(a.steps) * int(a.accum), -(-len(rows) // m))
        # every micro-batch the file can form in its own order; the run's when that is the longer one
        k, most = longest(rows, m, count)
        third = min(range(count), key=lambda j: abs(slots(rows, m, j) - most / 3))
        return {"third_micro_batch": self._twice(rows, third), "longest_micro_batch": {
            **self._twice(rows, k), "longest_in_the_timed_steps": {"slots": in_run[1], "step": in_run[0] // int(a.accum) + 1, "micro_batch": in_run[0] % int(a.accum) + 1},
            "the_timed_steps_held_it": in_run[1] == most}}

    def _twice(self, rows, k):
        """Micro-batch ``k``, forward and backward, twice; the second pass runs with the first one's gradients held, as in training."""
        m, device = int(self.args.micro_batch), next(self.model.parameters()).device
        batch = padded(rows, k, m, device)
        out = {"slots": slots(rows, m, k), "micro_batch_index": k, "passes": []}
        was_training = self.model.training
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        self.cuda.empty_cache()
        try:
            with AttentionRuns(self.model) as attention:
                for _ in range(2):
                    before = int(self.cuda.memory_allocated())
                    loss, forward = self._window(lambda: loss_of(self.model, self.args, batch, trained_tokens(batch)))
                    _, backward = self._window(loss.backward)
                    out["passes"].append({"before": before, "forward": forward, "loss_backward": backward, "loss": float(loss.detach())})
                    del loss
            out["attention_ran"] = attention.a_pass(2)
            out["gradients"] = gradients(self.model.named_parameters())
        except Exception as e:
            if not is_oom(e):
                raise
            out.update(out_of_memory=str(e)[:300], outside_the_allocator=outside_the_allocator(self.cuda))
        self.model.zero_grad(set_to_none=True)
        self.model.train(was_training)
        return out

    def record(self):
        return {**self.identity(),
                "micro_batches": self.micro_batches(), "card_bytes": self.card, "allocated_after_load": self.after_load,
                "card_clock_timed": 1, "edges": self.edges, "peak_reserved": self.edges[-1]["peak_reserved"],
                # an estimate of the card's own peak: the allocator's highest reserve, and the most seen outside it at a step's edges, perhaps at another time
                "peak_whole_card": self.edges[-1]["peak_reserved"] + max(e["outside_the_allocator"] for e in self.edges),
                "trainable": self.trainable, "no_gradient_in_the_first_step": self.untouched, "allocated_after_the_first_step": getattr(self, "trainable_allocated", None),
                **self.two_lengths()}


def make():
    return Observer()


class Gate:
    """One optimizer step's micro-batches, forward and backward as the arm trains, untimed and in e4b's deterministic mode, read by the shared
    gradient gate (kml_grad_gate.py), which gives every adapter the same small values first. What the arm is goes into ``KML_GATE``, its
    gradients into ``KML_GRADIENTS``. Then the process ends: nothing is trained."""

    def post_load(self, args, model):
        import kml_grad_gate as grad_gate
        doc, reading = self.read(args, model)
        with open(os.environ["KML_GATE"], "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
        if reading is not None:
            grad_gate.save(reading, os.environ["KML_GRADIENTS"])
        print(f"GATE {doc['adapters']}", flush=True)
        sys.stderr.flush()
        os._exit(0)

    def read(self, args, model):
        import kml_grad_gate as grad_gate
        from experts4bit_qlora.engines.train_determinism import deterministic_backward, enable_training_determinism
        enable_training_determinism()
        doc = {**as_it_is(model, set_up(model)), "commits": installed_commits()}
        trained = {n for n, p in model.named_parameters() if p.requires_grad}
        installed = {n for n, _ in grad_gate.installed_adapters(model)}
        doc["adapters"] = {"installed": len(installed), "trained": len(trained), "in_one_only": sorted(trained ^ installed)[:8]}
        batches, items, tensors, doc["first_step"] = first_step(args, next(model.parameters()).device)
        doc["positions"] = []

        def backward():
            total = 0.0
            for b in batches:
                doc["positions"].append(b["input_ids"].numel())
                loss = loss_of(model, args, b, items)
                with deterministic_backward():
                    loss.backward()
                total += float(loss.detach())
                del loss
            return total
        model.train()                                     # the loader hands it over for inference, where no checkpoint runs and a fault of theirs hides
        doc["for_inference"] = sum(not x.training for x in model.modules())
        try:
            with AttentionRuns(model) as attention:
                reading = grad_gate.read(model, backward, arm=args.tag.removeprefix("gate-").removesuffix("-again"), commits=doc["commits"],
                                         base=doc["first_step"]["base"], batch=tensors, objective=doc["first_step"]["objective"])
        except Exception as e:
            if is_oom(e):
                return {**doc, "out_of_memory": str(e)[:300], "outside_the_allocator": outside_the_allocator(torch.cuda)}, None
            if isinstance(e, ValueError):                 # the shared gate's own refusals, such as a parameter that trains and is no adapter
                return {**doc, "refused": str(e)[:500]}, None
            raise
        doc.update(attention_ran=attention.a_pass(len(batches)), loss=reading["loss"],
                   gradients_sha256=hashlib.sha256(json.dumps([[r["name"], r["sha256"]] for r in grad_gate.table(reading)]).encode()).hexdigest())
        return doc, reading


def gate():
    return Gate()
