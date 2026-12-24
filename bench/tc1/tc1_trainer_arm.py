#!/usr/bin/env python3
"""tc1_trainer_arm.py -- one arm of TC1 amendment 85, trained the way that library's users train it.

``tc1_arm.py`` runs every library in one loop of ours. Unsloth's own trainer does more than that loop: batches without padding, layers that
keep their activations, a cache of decoded 4-bit weights, and on torch 2.13 or newer recorded block graphs. So here each side has its own:

    unsloth   trl's ``SFTTrainer`` as Unsloth patches it, at its defaults. We name the recipe and the row order, and nothing else.
    e4b       a plain PyTorch loop around ``enable_fast_train(dgrad=True)`` at its defaults, two rows a micro-batch, right-padded. It takes two
              rules from that trainer, so that both sides minimise the same thing: the loss is weighted by tokens over the whole step, and
              the gradient norm is clipped at 1.0.

Both see the same rows in the same order, with the same optimizer, schedule, start and held-out rows. The WORK IS NOT IDENTICAL: the padded
side runs more positions for the same trained tokens. Both counts are in the receipt, a step at a time.

HOW A STEP IS READ, the same code on both sides (``StepWatch``). A step runs from the first forward of one optimizer step to the first forward
of the next, so it holds everything the loop does between them. The last step ends in its optimizer step. The device is waited for once a
step, at that edge. The watch is two forward hooks on the whole model and torch's own optimizer hook. IT IS NOT A TRAINER CALLBACK, because
Unsloth switches its weight cache off when it sees a callback it does not know. The optimizer hook carries the mark by which Unsloth knows
hooks that leave the gradients alone, which is true of it: without the mark Unsloth clips in a pass of its own, slower than its users have
it. The watch counts the forwards of each step, so a step that ran out of memory and was tried again shows as more forwards than
micro-batches.

NOTHING OF OURS RUNS INSIDE UNSLOTH'S LAYERS. ``tc1_arm.py`` counts Unsloth's expert calls with an operation on a CPU tensor, and torch does
not record a compiled block that holds a CPU operation: the counter would switch off the graphs it is there to observe. So the Unsloth arm
installs no counter. What its layers did is read from Unsloth's own marks and, on the profiled steps, from the launches themselves. e4b's
arm keeps its counter, one addition in Python a call.

EACH SIDE AT ITS OWN PRECISION. ``--adapter-dtype native`` leaves the adapters as each library makes them. That is not settled when the model
is loaded: Unsloth may mark its fp32 adapters there, and its trainer then turns them to bf16 when it builds the schedule and rounds their
steps stochastically. So the types are read from the parameters themselves, before the first step and after the last one, experts and
attention apart, together with the rounding that Unsloth's optimizer really carries (``adapter_precision``). Both sides start from the same
values, which ``start_sha_as_bf16`` shows whatever type holds them. THE TYPE A PRODUCT RUNS IN IS NOT READ, on either side: that needs an
operation of ours inside the layers. What bears on it and can be read from outside is in the receipt: the loop's autocast
(``loop.mixed_precision``) and torch's settings for fp32 products (``matmul_settings``). Nothing here sets either.

``tc1_arm.py`` keeps its bytes. Its loaders, its counters, its checks and its receipt fields are used from here.

    python3 tc1_trainer_arm.py --framework e4b|unsloth ...      # tc1_arm.py's command line; an option this file does not act on is refused
"""
from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib
import json
import os
import re
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import tc1_arm as T  # noqa: E402

E4B, UNSLOTH = "e4b", "unsloth"
MAX_GRAD_NORM = 1.0                                        # transformers' TrainingArguments default, which Unsloth's trainer keeps
#: tc1_arm.py's options this file acts on. Any other one set to something else than its default is refused, never ignored.
ACTED_ON = {"framework", "arm", "tag", "fam", "model", "revision", "steps", "seq", "micro_batch", "accum", "autocast", "lr", "r", "alpha", "seed", "offload",
            "optim", "weight_decay", "lr_schedule", "warmup_steps", "tokens", "tokens_sha", "eval_n", "unsloth_loader", "expect_trainable",
            "prereg", "out", "adapter_dir", "attn_4bit", "adapter_dtype", "lora_init", "grad_ckpt", "unsloth_targets", "unsloth_moe_backend",
            "profile_steps", "profile_warm", "note", "log_every", "dgrad", "phase_budget_s", "no_sampler"}
#: the box's runner passes this one to every arm. No evaluation interrupts either loop here: held-out rows are read before and after it
NOT_USED = {"eval_every"}
#: the trainer's own settings worth a line in the receipt: what a reader needs to run the same thing
SETTINGS_KEPT = ("per_device_train_batch_size", "gradient_accumulation_steps", "max_steps", "learning_rate", "weight_decay", "lr_scheduler_type", "warmup_steps",
                 "optim", "seed", "bf16", "fp16", "max_grad_norm", "logging_steps", "train_sampling_strategy", "average_tokens_across_devices", "packing",
                 "padding_free", "max_length", "max_seq_length", "gradient_checkpointing", "torch_compile", "dataloader_num_workers", "neftune_noise_alpha")
ENV_PACKAGES = ("transformers", "experts4bit-qlora", "grouped-nf4-gemm", "bitsandbytes", "peft", "accelerate", "trl", "unsloth", "unsloth_zoo", "triton",
                "datasets", "huggingface_hub")
GIT_PACKAGES = ("experts4bit-qlora", "grouped-nf4-gemm", "unsloth", "unsloth_zoo")


def sha256_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# -- the adapters: their types, and the values they start from ------------------------------------------------------------------------
def adapter_types(model):
    """{"experts" | "attention" | "other": {dtype: how many trainable tensors}}, by ``tc1_arm.trainable_census``'s own grouping."""
    out = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            attention = "self_attn" in name or re.search(r"\.(q_proj|k_proj|v_proj|o_proj)\.", name)
            group = "experts" if "experts" in name else "attention" if attention else "other"
            out.setdefault(group, {})
            out[group][str(p.dtype)] = out[group].get(str(p.dtype), 0) + 1
    return out


#: torch's settings for products of fp32 numbers on the GPU
MATMUL_SETTINGS = {"float32_matmul_precision": lambda: torch.get_float32_matmul_precision(), "cuda_fp32_precision": lambda: torch.backends.cuda.matmul.fp32_precision,
                   "cuda_allow_tf32": lambda: torch.backends.cuda.matmul.allow_tf32}


def matmul_settings():
    """The settings above as this process has them now. They are read and never set. One that this torch lacks or refuses to read says so."""
    out = {}
    for name, read in MATMUL_SETTINGS.items():
        try:
            out[name] = _plain(read())
        except Exception as e:                             # torch raises when two of its settings contradict each other
            out[name] = f"unread: {type(e).__name__}"
    return out


def start_sha_as_bf16(model):
    """``tc1_arm.lora_slots_sha`` over the same slots, each rounded to bf16 first: equal on two sides that start from the same values, one
    holding them in bf16 and the other in fp32."""
    slots, unmapped, _ = T.lora_slots(model, T.hidden_size_of(model)[0])
    h = hashlib.sha256()
    for s in sorted(slots, key=lambda s: tuple(s["key"][:3])):
        how, A = s["sel"], s["A"].data
        v = A[how[1]:how[2]] if how[0] == "rows" else A[how[1]] if how[0] == "index" else A
        h.update(v.detach().to("cpu", torch.bfloat16).to(torch.float32).contiguous().numpy().tobytes())
    return None if unmapped or not slots else h.hexdigest()


def innermost(optimizer):
    """The optimizer inside accelerate's wrapper and Unsloth's own."""
    for _ in range(8):
        inner = getattr(optimizer, "optimizer", None)
        if not hasattr(inner, "param_groups"):
            break
        optimizer = inner
    return optimizer


# -- what Unsloth's trainer did, read from its own state -----------------------------------------------------------------------------
class UnslothState:
    """Unsloth's own record of its automatic features. Host-side reads of plain Python state: no device work, and nothing is set. A name
    that this release does not have reads None, and the judge then has no proof."""

    def __init__(self, model, n_layers=None, trainer=None):
        self.model, self.trainer = model, trainer
        lists = [m for m in model.modules() if isinstance(m, torch.nn.ModuleList) and len(m) == n_layers]
        self.layers = list(lists[0]) if len(lists) == 1 else None      # one list as long as the model is deep, or nothing is read

    @staticmethod
    def _module(name):
        return sys.modules.get(name)

    def layers_kept(self):
        """How many decoder layers keep their activations in the forward that just ran: the mark that Unsloth's checkpointing reads."""
        return None if self.layers is None else sum(1 for m in self.layers if m.__dict__.get("_unsloth_skip_checkpoint"))

    def retries(self):
        planner = getattr(self.model, "_unsloth_auto_skip", None)
        value = getattr(planner, "retries", None)
        return value if value is None or isinstance(value, (bool, int, float, str)) else str(value)

    def packed_rows(self):
        """What Unsloth's own check of this model said of rows laid end to end: "as_is", or "mixes", and then its trainer pads."""
        base = getattr(self.model, "get_base_model", None)
        return _plain(getattr(base() if callable(base) else self.model, "_unsloth_packed_rows_verdict", None))

    def weight_cache(self):
        """The decoded-weight cache's own counters, with the number of weights it holds."""
        mod = self._module("unsloth.kernels.dequant_cache")
        stats = getattr(mod, "STATS", None)
        if stats is None:
            return None
        out = {str(k): int(v) for k, v in dict(stats).items() if isinstance(v, (bool, int, float))}
        with contextlib.suppress(Exception):
            out["held_now"] = int(mod.cached_count())
        return out

    def clip_folding(self):
        """How many gradient clips Unsloth put off to its optimizer step, and how many that step then took in."""
        mod = self._module("unsloth.bnb_shim.bitsandbytes.optim.optimizer")    # its own Adam; it never takes bitsandbytes' name
        counts = [getattr(mod, name, None) for name in ("CLIP_DEFERRED", "CLIP_FOLDED")]
        return {"deferred": int(counts[0][0]), "folded": int(counts[1][0])} if all(isinstance(c, list) and c for c in counts) else None

    def rounding(self):
        """The stochastic rounding of bf16 weights, as Unsloth's optimizer carries it now and not as its settings promise it: how many
        trained weights it covers, whether the optimizer's own update goes through it, its seed, and its counters. ``by_itself``: some of its
        other optimizers round without any of these marks. None without its module."""
        mod = self._module("unsloth.optimizers.bf16_stochastic_rounding")
        optimizer = innermost(getattr(self.trainer, "optimizer", None))
        if mod is None or optimizer is None:
            return None
        own, covered = vars(optimizer), getattr(optimizer, "_unsloth_sr_index", None) or {}
        bf16 = [p for group in optimizer.param_groups for p in group["params"] if p.dtype == torch.bfloat16]
        seed_of = own.get("_unsloth_sr_seed_for")
        cells = dict(zip(getattr(getattr(seed_of, "__code__", None), "co_freevars", ()), getattr(seed_of, "__closure__", None) or ()))
        seed = cells["seed"].cell_contents if "seed" in cells else None
        return {"enabled": bool(mod.bf16_stochastic_rounding_enabled()), "in_the_update": bool(getattr(own.get("update_step"), "_unsloth_sr_bnb", False)),
                "bf16_weights": len(bf16), "bf16_weights_covered": sum(1 for p in bf16 if id(p) in covered), "seed": _plain(seed),
                "by_itself": bool(getattr(optimizer, "_unsloth_rounds_bf16", False)),
                "optimizer_class": f"{type(optimizer).__module__}.{type(optimizer).__name__}",
                "counts": {k: v for k, v in own.items() if k.startswith("_unsloth_sr_") and type(v) is int}}

    @staticmethod
    def foreign_step_hooks():
        """The optimizer hooks that Unsloth would not know as harmless: neither its own nor marked. Read while ours is in place."""
        import torch.optim.optimizer as O
        hooks = [*(getattr(O, "_global_optimizer_pre_hooks", None) or {}).values(),
                 *(h for h in (getattr(O, "_global_optimizer_post_hooks", None) or {}).values() if getattr(h, "_unsloth_step_observer", False) is not True)]
        names = [f"{getattr(h, '__module__', None)}.{getattr(h, '__qualname__', type(h).__name__)}" for h in hooks]
        return [n for n in names if not n.startswith("unsloth.")]

    def block_graphs(self):
        """Whether decoder blocks run as recorded graphs: {"phase": "probe" | "on" | "off", "why", ...} as Unsloth keeps it."""
        mod = self._module("unsloth.models._block_compile")
        auto = (getattr(mod, "_CUDAGRAPH_STATE", None) or {}).get("auto")
        if not isinstance(auto, dict):
            return None
        costs = getattr(mod, "_GRAPH_COSTS", None) or {}
        padded = getattr(mod, "BUCKET_STATS", None) or {}
        return {"mode": getattr(mod, "_CUDAGRAPH_MODE", None), "phase": auto.get("phase"), "why": auto.get("why"), "decision": auto.get("decision"),
                "detail": auto.get("detail"), "off": (mod._CUDAGRAPH_STATE.get("off") and str(mod._CUDAGRAPH_STATE["off"])[:200]) or None,
                "graphs_recorded": costs.get("graphs"), "recording_s": round(float(costs.get("seconds") or 0.0), 2), "batches_padded": dict(padded)}

    def at_edge(self):
        cache, graphs = self.weight_cache(), self.block_graphs() or {}
        hits, misses, dropped = (None if cache is None else cache.get(k, 0) for k in ("hits", "misses", "foreign_off"))   # no entry before the first event
        return {"cache_hits": hits, "cache_misses": misses, "cache_held": (cache or {}).get("held_now"), "cache_foreign_off": dropped,
                "graphs": "off" if graphs.get("off") else graphs.get("phase"), "foreign_step_hooks": self.foreign_step_hooks()}


class NoCounter:
    """Unsloth's side: nothing is wrapped and nothing is counted (see the module's text)."""
    absent = ("not counted: an operation of ours inside a compiled block would stop its graphs",)

    def snapshot(self):
        return {}

    def uninstall(self):
        pass


# -- one step, read the same way on both sides ---------------------------------------------------------------------------------------
class StepWatch:
    """Times, counts and profiles the optimizer steps of a training loop it does not own. See the module's text for what a step is."""

    def __init__(self, a, model, counter, hook, state=None, profile_path=None):
        self.a, self.model, self.counter, self.hook, self.state = a, model, counter, hook, state
        self.profile_path = profile_path
        self.steps_done, self.pending, self.closed = 0, True, False
        self.optimizer = None
        self.other_optimizer_steps = 0
        self.t_step = None
        self.step_ms, self.kcalls, self.lr, self.states = [], [], [], []
        self.batches = [[]]                                # per step, per forward: references to the tensors the model was given
        self.prof, self.prof_wall, self.profile_summary = None, 0.0, None
        self.before, self.first_forward_s, self.t_open = None, None, None
        self.precision, self.matmul = {}, {}               # the adapters and torch's settings, before the first step and after the last
        self._handles = []

    def __enter__(self):
        from torch.optim.optimizer import register_optimizer_step_post_hook
        self._handles = [self.model.register_forward_pre_hook(self._forward, prepend=True, with_kwargs=True), self.model.register_forward_hook(self._forwarded),
                         register_optimizer_step_post_hook(self._stepped)]
        self.t_open = time.perf_counter()
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        if self.prof is not None:                          # the loop died inside the profiled steps: nothing is summarised
            with contextlib.suppress(Exception):
                self.prof.stop()
            self.prof = None
        return False

    def _forward(self, module, args, kwargs):
        if self.closed or not module.training or not torch.is_grad_enabled():
            return None
        if self.pending:
            self._edge()
        ids = kwargs.get("input_ids", args[0] if args else None)
        self.batches[-1].append({"input_ids": ids, **{k: kwargs.get(k) for k in ("labels", "attention_mask", "packed_seq_lengths")}})
        return None

    def _forwarded(self, module, args, output):
        if self.state is not None and not self.closed and module.training and torch.is_grad_enabled():
            self.batches[-1][-1]["layers_kept"] = self.state.layers_kept()
        return None

    def _stepped(self, optimizer, args, kwargs):
        if self.closed:
            return
        if self.optimizer is None:
            self.optimizer = optimizer
        if optimizer is not self.optimizer:
            self.other_optimizer_steps += 1
            return
        self.lr.append(float(optimizer.param_groups[0]["lr"]))
        self.steps_done += 1
        self.pending = True
        if self.steps_done >= int(self.a.steps):
            self._edge(last=True)
    _stepped._unsloth_step_observer = True                 # it reads the learning rate and never a gradient (see the module's text)

    def _read_precision(self, when):
        self.precision[when] = {**adapter_types(self.model), "rounding": self.state.rounding() if self.state is not None else None}
        self.matmul[when] = matmul_settings()

    def _edge(self, last=False):
        """Close the step that ended, then open the next. What runs here between the two is in neither."""
        T.cuda_sync()
        now = time.perf_counter()
        a, i = self.a, self.steps_done
        if self.t_step is not None:
            dt = now - self.t_step
            self.step_ms.append(round(dt * 1e3, 1))
            after = self.counter.snapshot()
            self.kcalls.append({k: after[k] - self.before.get(k, 0) for k in after})
            if self.state is not None:
                self.states.append(self.state.at_edge())
            if self.prof is not None:
                self.prof_wall += dt
                if i == a.profile_warm + a.profile_steps:
                    self.prof.stop()
                    self.profile_summary = T.summarize_profile(self.prof, self.prof_wall, a.profile_steps, self.profile_path)
                    self.prof = None
                    print("PROFILE " + json.dumps(self.profile_summary), flush=True)
            if i % max(1, int(a.log_every)) == 0:
                print(f"    step {i}/{a.steps} {self.step_ms[-1]} ms forwards {len(self.batches[-1])}", flush=True)
        else:
            self.first_forward_s = round(now - self.t_open, 3)
            self._read_precision("before_step_1")          # the optimizer and the schedule exist, and no step is taken
        self.pending = False
        T.arm_hook_call(self.hook, "step_edge", i)
        if last:
            self.closed = True
            self._read_precision("after_the_last_step")
            return
        if self.steps_done:
            self.batches.append([])
        if a.profile_steps and i == a.profile_warm:
            from torch.profiler import ProfilerActivity, profile
            acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
            self.prof = profile(activities=acts, record_shapes=False, profile_memory=False, with_stack=False)
            self.prof.start()
        self.before = self.counter.snapshot()
        self.t_step = time.perf_counter()


def _host(x):
    return x.detach().cpu() if torch.is_tensor(x) else x


def read_batches(batches, rows, micro_batch, accum):
    """What the model was given, against what it should have been given. Read once, after the last step.

    Returns per-step lists: ``forwards``, ``positions`` (every token slot the model ran), ``trained_tokens`` (labels that count after the
    shift), ``slots`` (positions of each forward), ``packed`` (forwards that came as one row without padding), ``kept`` (layers that kept
    their activations in each forward; None where the forward did not finish or the side has no such record), and ``wrong``: the forwards
    whose real tokens are not the registered rows, in order. A retried forward repeats the micro-batch before it and is not wrong."""
    out = {k: [] for k in ("forwards", "positions", "trained_tokens", "slots", "packed", "extra_forwards", "kept")}
    wrong = []
    for i, step in enumerate(batches):
        want = [[rows[((i * accum + j) * micro_batch + k) % len(rows)] for k in range(micro_batch)] for j in range(accum)]
        slots, trained, packed, j, extra = [], 0, 0, 0, 0
        for f, b in enumerate(step):
            ids, labels, lengths = _host(b["input_ids"]), _host(b["labels"]), _host(b["packed_seq_lengths"])
            slots.append(int(ids.numel()))
            packed += int(lengths is not None and ids.shape[0] == 1)
            if j < accum and _holds(ids, _host(b["attention_mask"]), labels, want[j]):
                trained += int((labels[..., 1:] != -100).sum())
                j += 1
            elif j and _holds(ids, _host(b["attention_mask"]), labels, want[j - 1]):
                extra += 1
            else:
                wrong.append(f"step {i + 1}, forward {f + 1}")
        if j != accum:
            wrong.append(f"step {i + 1}: {j} of {accum} micro-batches")
        out["forwards"].append(len(step))
        out["positions"].append(sum(slots))
        out["trained_tokens"].append(trained)
        out["slots"].append(slots)
        out["packed"].append(packed)
        out["extra_forwards"].append(extra)
        out["kept"].append([b.get("layers_kept") for b in step])
    return dict(out, wrong=wrong)


def _holds(ids, mask, labels, rows):
    """True when one batch is exactly these rows: padded on the right, or end to end in one row, with nothing trained on in the padding."""
    if ids is None or labels is None or ids.dim() != 2 or labels.shape != ids.shape:
        return False
    if ids.shape[0] == len(rows) and not (len(rows) > 1 and mask is None):
        for r in range(len(rows)):
            n = len(rows[r])
            if n > ids.shape[1] or ids[r, :n].tolist() != list(rows[r]) or bool((labels[r, n:] != -100).any()):
                return False
            if mask is not None and (int(mask[r].sum()) != n or bool((mask[r, :n] == 0).any())):
                return False
        return True
    flat = [t for row in rows for t in row]
    return ids.shape[0] == 1 and ids.shape[1] >= len(flat) and ids[0, :len(flat)].tolist() == flat and not bool((labels[0, len(flat):] != -100).any())


# -- e4b: a plain loop ---------------------------------------------------------------------------------------------------------------
def make_optimizer(a, params):
    """The recipe's optimizer and schedule, as ``tc1_arm.py`` builds them."""
    if a.optim == "adamw_8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(params, lr=a.lr, weight_decay=a.weight_decay)
    else:
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    warmup, steps = int(a.warmup_steps or 0), int(a.steps)

    def factor(step):
        if a.lr_schedule != "linear":
            return 1.0
        return step / max(1, warmup) if step < warmup else max(0.0, (steps - step) / max(1, steps - warmup))
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor)


def train_plain(a, model, rows, pad_id, x):
    """Returns the loss of every step, as the trainer logs it: the sum over the step's trained tokens, divided by their number."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt, sched = make_optimizer(a, params)
    M, losses = int(a.micro_batch), []
    for i in range(int(a.steps)):
        batches = [T.collate([rows[((i * a.accum + j) * M + k) % len(rows)] for k in range(M)], pad_id) for j in range(a.accum)]
        items = sum((labels[:, 1:] != -100).sum() for _, _, labels in batches)
        total = 0.0
        for ids, mask, labels in batches:
            with T.autocast_ctx(a.autocast):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels, num_items_in_batch=items).loss
            loss.backward()
            total = total + loss.detach()
            del loss
        torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append(round(float(total), 5))
    return losses, {"loop": "plain", "optimizer_class": f"{type(opt).__module__}.{type(opt).__name__}", "max_grad_norm": MAX_GRAD_NORM,
                    "loss": "sum over the step's trained tokens / their number", "batches": "right-padded to the longest row",
                    "mixed_precision": "bf16" if a.autocast else "no"}


# -- Unsloth: its own trainer --------------------------------------------------------------------------------------------------------
def trainer_settings(a, output_dir):
    """The recipe and the row order. Everything else is the trainer's default. ``report_to`` keeps the box off the network, and no
    checkpoint is due within the steps."""
    return {"output_dir": output_dir, "per_device_train_batch_size": int(a.micro_batch), "gradient_accumulation_steps": int(a.accum), "max_steps": int(a.steps),
            "warmup_steps": int(a.warmup_steps or 0), "learning_rate": a.lr, "weight_decay": a.weight_decay, "lr_scheduler_type": a.lr_schedule,
            "optim": a.optim, "seed": int(a.seed), "logging_steps": 1, "report_to": "none", "train_sampling_strategy": "sequential"}


def train_unsloth(a, model, rows, pad_id, x):
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer                  # after the load, so these are the classes Unsloth put there
    n = int(a.steps) * int(a.accum) * int(a.micro_batch)
    data = Dataset.from_dict({"input_ids": [list(rows[k % len(rows)]) for k in range(n)]})
    asked = trainer_settings(a, os.path.join(a.out, f"trainer_{a.fam}_{a.tag}"))
    trainer = SFTTrainer(model=model, processing_class=x.get("tokenizer_obj"), train_dataset=data, args=SFTConfig(**asked))
    x["watched"].state = UnslothState(trainer.model, x.get("n_layers"), trainer)
    trainer.train()
    losses = [round(float(e["loss"]), 5) for e in trainer.state.log_history if "loss" in e]
    args = trainer.args
    return losses, {"loop": "trainer", "trainer_class": f"{type(trainer).__module__}.{type(trainer).__name__}",
                    "asked": {k: v for k, v in asked.items() if k != "output_dir"},
                    "settings": {k: _plain(getattr(args, k)) for k in SETTINGS_KEPT if hasattr(args, k)},
                    "mixed_precision": _plain(getattr(getattr(trainer, "accelerator", None), "mixed_precision", None)),       # what accelerate runs its forwards under
                    "callbacks": sorted(f"{type(c).__module__}.{type(c).__name__}" for c in trainer.callback_handler.callbacks),
                    "collator": f"{type(trainer.data_collator).__module__}.{type(trainer.data_collator).__name__}",
                    "optimizer_class": (lambda o: f"{type(o).__module__}.{type(o).__name__}")(getattr(trainer.optimizer, "optimizer", trainer.optimizer)),
                    "rows_given": n}


def _plain(v):
    v = getattr(v, "value", v)
    return v if v is None or isinstance(v, (bool, int, float, str)) else str(v)[:120]


TRAIN = {E4B: train_plain, UNSLOTH: train_unsloth}


# -- the arm -------------------------------------------------------------------------------------------------------------------------
def refused_options(a, defaults):
    """Options of ``tc1_arm.py`` that were set and that nothing here acts on."""
    return sorted(k for k, v in vars(a).items() if k not in ACTED_ON | NOT_USED and k in defaults and v != defaults[k])


def restore_peak(bytes_after_load):
    """Set the allocator's peak back to what the load left. Unsloth sizes the layers it keeps from the highest peak so far, and our checks
    between the load and the training are not part of a user's run. The peak is raised again by one allocation that is freed at once."""
    if T.DEV != "cuda":
        return None
    gc.collect()
    torch.cuda.empty_cache()
    ours = int(torch.cuda.max_memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    missing = int(bytes_after_load) - int(torch.cuda.memory_allocated())
    if missing > 0:
        block = torch.empty(missing, dtype=torch.uint8, device="cuda")
        del block
        torch.cuda.empty_cache()
    return {"after_load": int(bytes_after_load), "with_our_checks": ours, "restored": int(torch.cuda.max_memory_allocated())}


def read_tokens(a):
    with open(a.tokens, encoding="utf-8") as fh:
        tk = json.load(fh)
    body = json.dumps({"train": tk["train"], "eval": tk["eval"]}, separators=(",", ":")).encode()
    if T.sha_bytes(body) != tk["sha256"] or (a.tokens_sha and tk["sha256"] != a.tokens_sha) or tk.get("fam") not in (None, a.fam) or tk.get("pack"):
        T.stub(a, "tokens_mismatch", f"{a.tokens}: not the registered rows for {a.fam}", code=13)
    return tk


def installed_commit(pkg):
    """The commit pip installed a distribution from, by pip's own record, or None."""
    import importlib.metadata as md
    try:
        return json.loads(md.distribution(pkg).read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
    except (md.PackageNotFoundError, ValueError):
        return None


def environment(a):
    import importlib.metadata as md
    env = {"framework": a.framework, "torch": torch.__version__, "device": T.DEV, "gpu": torch.cuda.get_device_name(0) if T.DEV == "cuda" else "cpu",
           "cap": list(torch.cuda.get_device_capability()) if T.DEV == "cuda" else None, "host": T.host_fingerprint(), "box_class": os.environ.get("TC1_BOX_CLASS"),
           "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"), "unsloth_loader": a.unsloth_loader if a.framework == UNSLOTH else None,
           "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
           "unsloth_env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_")}}
    for pkg in ENV_PACKAGES:
        try:
            env[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            env[pkg] = None
    env["commits"] = {pkg: installed_commit(pkg) for pkg in GIT_PACKAGES}
    env["gnf4_code"] = T.gnf4_code_identity()
    return env


def run(a, load_fn, train_fn=None, sampler=True):
    """Load, check, train, check again, and write the receipt. ``tc1_arm.py``'s own steps in its own order, around another loop."""
    T.PH.reset()
    T.PH.begin(time.perf_counter())
    knobs = T.apply_unsloth_knobs(a)                       # into the environment before `import unsloth`
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.adapter_dir, exist_ok=True)
    tk = read_tokens(a)
    rows, held = tk["train"], tk["eval"][:a.eval_n]
    env = environment(a)
    hook = T.load_arm_hook(a)
    T.arm_hook_call(hook, "post_import", a)
    idle_w = T.idle_power() if sampler else 0.0
    host_ram0 = T.host_ram_report()
    torch.manual_seed(a.seed)
    t_load = time.perf_counter()
    T.PH.mark("preamble", t_load - T.PH._t0)
    ctx = {}
    T.PH.start_watchdog(T.phase_budget_for(a), T._phase_alarm_action(a, ctx))
    try:
        model, x = load_fn(a)
    except Exception as e:
        status, code = T.classify_load_exception(e)
        T.stub(a, status, f"{type(e).__name__}: {str(e)[:700]}", {"phase": "load", "exception_type": type(e).__name__}, code=code)
    load_s = round(time.perf_counter() - t_load, 1)
    peak_after_load = int(torch.cuda.max_memory_allocated()) if T.DEV == "cuda" else 0
    ctx.update({"n_layers": x.get("n_layers"), "model_type": x.get("model_type"), "load_s": load_s})
    if a.framework == UNSLOTH and not x.get("moe_backend_selected"):
        x["moe_backend_selected"] = T.unsloth_backend_selected()

    with T.PH("census"):
        tr, _, dtypes_before, _, _ = T.trainable_census(model)
        cast = 0
        if a.adapter_dtype == "fp32":
            for _, p in tr:
                if p.dtype != torch.float32:
                    p.data = p.data.to(torch.float32)
                    cast += 1
        matched = None
        if T.parse_lora_init(a.lora_init) is not None:
            matched = T.apply_matched_init(model, a.lora_init, x.get("n_layers"), getattr(model, "config", None), attn_only=False)
            if matched["b_nonzero"]:
                T.stub(a, "harness_error", f"matched init: {len(matched['b_nonzero'])} LoRA B tensor(s) are not zero after construction", {"phase": "census"}, code=18)
        tr, n_trainable, dtypes_after, non_adapter, groups = T.trainable_census(model)
        slots_sha = T.lora_slots_sha(model, trainable_only=False)
        start_sha = start_sha_as_bf16(model)
        census = T.quant_census(model)
        pad_id = tk.get("pad_id")
        tok = x.get("tokenizer_obj")
        if pad_id is None:
            pad_id = getattr(tok, "pad_token_id", None) if getattr(tok, "pad_token_id", None) is not None else getattr(tok, "eos_token_id", None)
    mismatch = {"expected": a.expect_trainable, "got": n_trainable, "by_group": groups} if a.expect_trainable and n_trainable != a.expect_trainable else None
    if non_adapter:
        T.stub(a, "void_trainable", f"non-adapter trainables {non_adapter[:4]}", {"trainable_params": n_trainable, "n_layers": x.get("n_layers")}, code=15)
    with T.PH("frozen_probe"):
        probe = T.frozen_base_probe(model, a.framework)
        init_sha = T.trainable_sha(tr)
    print("LOAD OK " + json.dumps({"fam": a.fam, "framework": a.framework, "arm": a.arm, "load_s": load_s, "n_patched": x["n_patched"], "n_attn4": x["n_attn4"],
                                   "trainable_params": n_trainable, "trainable_mismatch": mismatch, "lora_cast_to_fp32": cast}), flush=True)
    for line in x["banner_lines"]:
        print("ENGAGE " + line[:300], flush=True)

    with T.PH("counters"):
        counter = T.Counters() if a.framework == E4B else NoCounter()
        if a.framework == E4B:
            counter.install_e4b()
    with T.PH("c1_before"):
        h_before, bytes_before, empties_before, regimes = T.hashes_frozen(model)
        control = T.c1_control(model, h_before)
        if not (bytes_before > 0 and empties_before == 0 and control["detects"]):
            T.stub(a, "harness_error", f"C1 is vacuous: {bytes_before} bytes, {empties_before} empty tensors, control {control}", {"phase": "c1_before"}, code=10)
    T.arm_hook_call(hook, "post_load", a, model)
    with T.PH("eval0"):
        ev0, rows0 = T.eval_loss(model, held, x["fwd_kwargs"], a.autocast)
    model.train()
    peak_restored = restore_peak(peak_after_load)

    watch = StepWatch(a, model, counter, hook, profile_path=os.path.splitext(T.receipt_path(a))[0] + "_profile.json")
    x["watched"] = watch
    train = train_fn or TRAIN[a.framework]
    losses, loop = [], None

    def facts():
        return {"n_patched": x["n_patched"], "n_attn4": x["n_attn4"], "init_sha": init_sha, "load_s": load_s, "trainable_params": n_trainable,
                "n_layers": x.get("n_layers"), "model_type": x.get("model_type"), "env": env, "arm_file": arm_file(), "steps_done": watch.steps_done,
                "step_ms": watch.step_ms, "unsloth_state": watch.state and {"block_graphs": watch.state.block_graphs(), "steps": watch.states},
                "peak_vram_gb": T.peak_gb()}

    with T.PowerSampler(enabled=sampler) as power:
        T.cuda_sync()
        T.PH.end_prologue()
        print("PROLOGUE " + json.dumps(T.PH.report()), flush=True)
        try:
            with watch:
                t0 = time.perf_counter()
                losses, loop = train(a, model, rows, pad_id, x)
                T.cuda_sync()
                loop_s = time.perf_counter() - t0
        except Exception as e:
            import traceback
            counter.uninstall()
            status, code = ("oom", 5) if T.is_oom(e) else ("refused", 3)
            T.stub(a, status, f"{type(e).__name__} at step {watch.steps_done + 1}: {str(e)[:600]}",
                   dict(facts(), phase="train", exception_type=type(e).__name__, traceback_tail=traceback.format_exc()[-1500:]), code=code)
    counter.uninstall()
    peak_bytes = int(torch.cuda.max_memory_allocated()) if T.DEV == "cuda" else 0
    host_ram = T.host_ram_report(host_ram0)
    state = {"layers_retry_rule": watch.state.retries(), "weight_cache": watch.state.weight_cache(), "block_graphs": watch.state.block_graphs(),
             "clip_folding": watch.state.clip_folding(), "packed_rows": watch.state.packed_rows(), "steps": watch.states} if watch.state else None

    with T.PH("eval_final"):
        ev1, rows1 = T.eval_loss(model, held, x["fwd_kwargs"], a.autocast)
    with T.PH("c1_after"):
        h_after, bytes_after, empties_after, _ = T.hashes_frozen(model)
    changed = [k for k in h_before if h_before[k] != h_after.get(k)]
    c1_ok = not changed and bytes_after == bytes_before and empties_after == 0
    given = read_batches(watch.batches, rows, int(a.micro_batch), int(a.accum))
    watch.batches = []

    key = "fused_grouped_lora" if a.framework == E4B else None
    kps = [k[key] for k in watch.kcalls] if key else None
    paths = bool(key and watch.kcalls) and all(c.get("lora_path_loop") is not None for c in watch.kcalls)
    steady = watch.step_ms[10:] if len(watch.step_ms) > 10 else watch.step_ms
    mean_w = statistics.mean(power.samples) if power.samples else None
    curve = [{"step": 0, "heldout_loss": round(ev0, 5), "row_losses": rows0}, {"step": watch.steps_done, "heldout_loss": round(ev1, 5), "row_losses": rows1}]
    cell = {
        "framework": a.framework, "fam": a.fam, "model": a.model, "revision": a.revision, "arm": a.arm, "tag": a.tag, "status": "ok" if c1_ok else "c1_failed",
        "arm_file": arm_file(), "harness": T.HARNESS, "prereg": a.prereg, "note": getattr(a, "note", None), "env": env,
        "model_type": x.get("model_type"), "n_layers": x.get("n_layers"), "weights_commit": x.get("weights_commit"), "snapshot_dir": x.get("snapshot_dir"),
        # the recipe. ``autocast`` is our own option: e4b's loop and both sides' held-out rows. Unsloth's trainer has its own, in ``loop``
        "steps": a.steps, "seq": a.seq, "accum": a.accum, "micro_batch": int(a.micro_batch), "autocast": bool(a.autocast), "r": a.r, "alpha": a.alpha, "lr": a.lr,
        "seed": a.seed, "offload": bool(a.offload), "grad_ckpt": x["ckpt_mode"], "attn_4bit": bool(a.attn_4bit),
        "optimizer": f"{a.optim}(lr={a.lr}, weight_decay={a.weight_decay}) schedule={a.lr_schedule} warmup_steps={a.warmup_steps}", "template": tk.get("template"),
        "tokens": {"path": os.path.basename(a.tokens), "sha256": tk["sha256"], "n_train": len(rows), "eval_rows_used": len(held), "pad_id": pad_id, "pack": False},
        # the loop, and what it gave the model
        "loop": loop, "loop_wall_s": round(loop_s, 2), "first_forward_s": watch.first_forward_s, "forwards_per_step": given["forwards"],
        "extra_forwards_per_step": given["extra_forwards"], "positions_per_step": given["positions"], "trained_tokens_per_step": given["trained_tokens"],
        "slots_per_forward": given["slots"], "packed_forwards_per_step": given["packed"], "layers_kept_per_forward": given["kept"] if state else None,
        "wrong_batches": given["wrong"][:12], "n_wrong_batches": len(given["wrong"]),
        "other_optimizer_steps": watch.other_optimizer_steps, "unsloth_state": state,
        # the start: the adapters and the frozen weights
        "adapter_dtype": a.adapter_dtype, "lora_init": a.lora_init, "matched_init": matched, "matched_init_sha": slots_sha["sha"],
        "matched_init_sha_slots": slots_sha["n_slots"], "matched_init_sha_unmapped": slots_sha["n_unmapped"], "init_sha": init_sha, "lora_cast_to_fp32": cast,
        "start_sha_as_bf16": start_sha, "adapter_precision": watch.precision, "matmul_settings": watch.matmul,
        "adapter_dtypes_before": dtypes_before, "adapter_dtypes_after": dtypes_after, "trainable_params": n_trainable, "trainable_tensors": len(tr),
        "trainable_by_group": groups, "expect_trainable": a.expect_trainable, "trainable_mismatch": mismatch, "frozen_base_probe": probe, "census": census,
        "n_patched": x["n_patched"], "enable_reason": x["reason"], "n_attn4": x["n_attn4"], "structural_expected_n_attn4": x.get("structural_expected_n_attn4"),
        "dgrad": bool(a.dgrad) if a.framework == E4B else None, "engagement_banners": x["banner_lines"], "unsloth_knobs": knobs,
        "moe_backend_selected": x.get("moe_backend_selected"), "unsloth_double_quant": x.get("unsloth_double_quant"), "unsloth_targets": x.get("unsloth_targets"),
        "unsloth_load_in_4bit": x.get("unsloth_load_in_4bit"), "unsloth_bnb4bit_modules": T.u8_bnb4bit(model) if a.framework == UNSLOTH else None,
        # the counters, a step at a time
        "kernel_counter_key": key, "kernel_calls_per_step": kps, "kernel_calls_per_step_min": min(kps, default=0) if key else None, "kernel_calls_all": watch.kcalls if key else None,
        "counter_note": None if key else counter.absent[0],
        "lora_path_present": paths, "lora_loop_share": T._lora_loop_share(watch.kcalls) if paths else None,
        "lora_path_loop_steps": [i + 1 for i, c in enumerate(watch.kcalls) if c.get("lora_path_loop", 0)] if paths else None,
        "chunked_lm_loss": chunked_loss_record() if a.framework == E4B else None,
        # C1: no frozen byte moved
        "C1_tensors_hashed": len(h_before), "C1_bytes_hashed": bytes_before, "C1_empties_skipped": empties_before, "C1_regime_by_tensor": regimes,
        "C1_control_detects_flipped_byte": bool(control["detects"]), "C1_control_tensor": control["tensor"], "C1_experts_changed": len(changed),
        "C1_bit_exact": c1_ok, "C1_changed_sample": changed[:3],
        # the results
        "losses": losses, "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None, "loss_step2": losses[2] if len(losses) > 2 else None,
        "eval_loss_step0": round(ev0, 5), "eval_loss_final": round(ev1, 5), "eval_curve": curve, "lr_per_step": [round(v, 8) for v in watch.lr],
        "step_ms": watch.step_ms, "s_per_step_median_11plus": round(statistics.median(steady) / 1e3, 4) if steady else None,
        "peak_vram_gb": round(peak_bytes / 1e9, 3), "peak_after_load_gb": round(peak_after_load / 1e9, 3), "peak_restored": peak_restored,
        "peak_is_from_training": peak_bytes > (peak_restored or {}).get("restored", 0), "host_ram": host_ram, "load_s": load_s, **T.PH.report(),
        "mean_w": round(mean_w, 1) if mean_w else None, "idle_w": round(idle_w, 1), "sampler": bool(sampler),
        "profile": watch.profile_summary, "profile_steps": int(a.profile_steps), "profile_warm": int(a.profile_warm),
    }
    if hook is not None:
        cell["arm_hook"] = T.arm_hook_receipt(hook, T.arm_hook_call(hook, "record"))
    T.write_json(T.receipt_path(a), cell)
    print(("CELL OK " if c1_ok else "CELL C1_FAILED ") + json.dumps({k: cell[k] for k in (
        "framework", "tag", "status", "steps", "s_per_step_median_11plus", "peak_vram_gb", "eval_loss_step0", "eval_loss_final", "n_wrong_batches", "trainable_params")}), flush=True)
    if not c1_ok:
        sys.exit(4)
    return cell


def arm_file():
    return {"name": os.path.basename(__file__), "sha256": sha256_file(os.path.abspath(__file__)), "tc1_arm_sha256": sha256_file(T.__file__)}


def chunked_loss_record():
    try:
        stats = dict(importlib.import_module("experts4bit_qlora.engines.chunked_lm_loss").CHUNKED_LM_LOSS_STATS)
    except (ImportError, AttributeError):
        return None
    return {k: int(v) if isinstance(v, (bool, int)) else dict(v) if isinstance(v, dict) else str(v) for k, v in stats.items()}


def main(argv=None):
    parser = T.build_parser()
    a = parser.parse_args(argv)
    a.tag = a.tag or a.arm
    T.parse_lora_init(a.lora_init)
    if not a.prereg:
        parser.error("--prereg is required: a receipt names the pre-registration it ran under")
    if (a.framework, a.arm) not in ((E4B, "fused"), (UNSLOTH, "unsloth")):
        parser.error(f"this file runs e4b/fused and unsloth/unsloth, not {a.framework}/{a.arm}")
    off = refused_options(a, {k: parser.get_default(k) for k in vars(a)})
    if off or a.offload:
        T.stub(a, "refused", f"options this file does not act on: {', '.join(off or ['offload'])}", {"phase": "preamble"}, code=3)
    if not torch.cuda.is_available():
        T.stub(a, "harness_error", "no CUDA device", {"phase": "preamble"}, code=10)
    run(a, T.load_e4b if a.framework == E4B else T.load_unsloth, sampler=not a.no_sampler)


if __name__ == "__main__":
    main()
