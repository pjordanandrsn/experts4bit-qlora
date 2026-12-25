# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBR's two hooks into the training arm: ``TC1_ARM_HOOK=kbr_hook:make`` observes a draw, ``kbr_hook:gate`` checks gradients and trains nothing. Both are
lane KBL's (kbl_hook.py), with what this lane needs beside them, in both arms alike:

- the three variables that a user might set are read when this file is loaded, before the package is asked for anything;
- the arm trains with the optimizer that ``build_optimizer(params, "adamw_8bit", ...)`` returns, in the place of bitsandbytes' class of that name;
- each step's time without rounding. The arm starts its clock right after it has read its counters and stops it right after its wait for the card, so the ends of
  these two calls are the step's ends too: this reading holds the arm's and the call of a clock at either end;
- at each step's edge, in no step's time, what both packages counted until then.

A gradient check also counts, layer pass by layer pass, whether the kernels' compact form is on, and place by place which tensors a kept layer made again."""
import importlib
import os
import time

import bitsandbytes
import torch

import kbr_reduce as red
from experts4bit_qlora import build_optimizer
from experts4bit_qlora.engines import adamw8bit, kept_tensors  # noqa: F401  the class has to exist before bitsandbytes' is replaced: it is made from it

ASKED = {name: os.environ.get(name) for name in red.VARIABLES}
kbl = red.own_copy("kbl_hook")
kml = kbl.kml
COUNTS = {"one write": ("nf4_qlora", "ONE_WRITE_STATS"), "one upload": ("nf4_grouped", "ONE_UPLOAD_STATS"),
          "kept tensors": ("experts4bit_qlora.engines.kept_tensors", "CALLS"), "fell back": ("experts4bit_qlora.engines.kept_tensors", "FELL_BACK")}
BOUND = {"experts4bit-qlora": "experts4bit_qlora.engines.triton_prebind", "grouped-nf4-gemm": "_triton_shim"}


def counted(optimizer=None):
    """What both packages counted until now, by their own names."""
    def of(module, attr):
        return {str(k): int(n) for k, n in getattr(importlib.import_module(module), attr).items()}
    out = {what: of(*where) for what, where in COUNTS.items()}
    out["bound"] = {package: of(module, "PREBIND_STATS") for package, module in BOUND.items()}
    return out if optimizer is None else {**out, "optimizer": dict(optimizer.updates)}


def since(before, now):
    """What was counted in between. A place that fell back for the first time was at none before."""
    return {k: since(before.get(k, {}), v) if isinstance(v, dict) else v - before.get(k, 0) for k, v in now.items()
            if k != "fell back"} | ({"fell back": {k: n for k, n in since(before["fell back"], now["fell back"]).items() if n}} if "fell back" in now else {})


def row_lengths(args, first, count):
    """How many tokens each row of ``count`` micro-batches has, from micro-batch ``first`` on, by the file that the arm reads them from."""
    rows, m = kml.read_rows(args), int(args.micro_batch)
    return [[len(rows[(k * m + j) % len(rows)]) for j in range(m)] for k in range(first, first + count)]


class Observer(kbl.Observer):
    def post_load(self, args, model):
        super().post_load(args, model)
        self.optimizer, self.ended, self.read, self.own_ms, self.seen = None, None, [], [], []
        arm = importlib.import_module("tc1_arm")
        wait, snapshot = arm.cuda_sync, arm.Counters.snapshot

        def made(params, **settings):
            self.optimizer = build_optimizer(params, "adamw_8bit", **settings)
            return self.optimizer

        def waited():
            wait()
            self.ended = time.perf_counter()

        def read(counters):
            out = snapshot(counters)
            self.read.append(time.perf_counter())
            return out
        bitsandbytes.optim.AdamW8bit, arm.cuda_sync, arm.Counters.snapshot = made, waited, read      # the arm looks all three up when it needs them

    def step_edge(self, i):
        """The arm has read its counters twice since the last edge: when that step began, and just now, after it ended."""
        if i:
            self.own_ms.append((self.ended - self.read[-2]) * 1e3)
        super().step_edge(i)
        self.seen.append(counted(self.optimizer))

    def record(self):
        steps = [since(a, b) for a, b in zip(self.seen, self.seen[1:])]
        kind, before = type(self.optimizer), counted()
        out = super().record()                             # runs the two untimed lengths
        ran, a = counted(), self.args
        rows = row_lengths(a, 0, int(a.steps) * int(a.accum))
        return {**out, "own": {"rows": [rows[i:i + int(a.accum)] for i in range(0, len(rows), int(a.accum))],
                               "untimed_rows": {x: row_lengths(a, out[x]["micro_batch_index"], 1)[0] for x in red.UNTIMED}, "asked": ASKED, "optimizer": f"{kind.__module__}.{kind.__qualname__}", "step_ms": self.own_ms, "counts": steps, "in_the_untimed_lengths": since(before, ran)}}


def make():
    return Observer()


class Places:
    """Of an untimed check: whether the compact form was on in each pass through a layer's experts, whether that layer was a kept one, and at which places the
    kept ones made their tensors again. The package looks both functions up at each call."""

    def __init__(self, model):
        self.layers, self.form, self.places, self.again = kml.decoder_layers(model), {"kept": {}, "recomputed": {}}, {}, 0
        self.waiting, self.lost = set(), 0                 # the tensors that a place gave up and no backward has made again yet; by id, since holding them would hold their memory

    def __enter__(self):
        from nf4_qlora import _compact_delta_enabled
        kept_tensors._able()                               # it tries itself out once in a process, on tensors of its own: before anything is counted here
        self.real, real = (kept_tensors.on_its_node, kept_tensors._make), kept_tensors.on_its_node
        make = kept_tensors._make

        def before(*_):
            of, on = self.form["kept" if kept_tensors.KEEPING else "recomputed"], "on" if _compact_delta_enabled() else "off"
            of[on] = of.get(on, 0) + 1

        def on_its_node(place, y, one_each, *made):
            took = real(place, y, one_each, *made)
            if isinstance(place, str):                     # the package tries itself out once, under no name
                n = self.places.setdefault(place, {"calls": 0, "direct": 0, "tensors": 0})
                n["calls"], n["direct"], n["tensors"] = n["calls"] + 1, n["direct"] + bool(took), n["tensors"] + len(one_each)
                self.lost += len(self.waiting & {id(one) for one in one_each})       # an id is used again only after its first owner is gone
                self.waiting |= {id(one) for one in one_each if took}
            return took

        def _make(saved):
            # the package's first look for a place reads saved tensors in the forward, and that makes them too: once in a process, and no backward's work
            out = make(saved)
            if type(saved) is kept_tensors._Made and not kept_tensors.KEEPING:
                self.again += 1
                self.waiting.discard(id(saved))
            return out
        kept_tensors.on_its_node, kept_tensors._make = on_its_node, _make
        self.hooks = [m.mlp.register_forward_pre_hook(before) for m in self.layers]
        return self

    def __exit__(self, *_):
        kept_tensors.on_its_node, kept_tensors._make = self.real
        for h in self.hooks:
            h.remove()


class Gate(kbl.Gate):
    def read(self, args, model):
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:                                  # its peak is then the loading's, and None without a card
            pass
        before = counted()
        with Places(model) as seen:
            doc, reading = super().read(args, model)
        first = (kbl.red.CHECKED_STEP - 1) * int(args.accum)
        return {**doc, "rows": row_lengths(args, first, int(args.accum)), "asked": ASKED, "counts": since(before, counted()), "compact_form": seen.form, "places": seen.places, "made_in_the_backward": seen.again, "never_made_again": seen.lost + len(seen.waiting),
                "peak_allocated": torch.cuda.max_memory_allocated() or None}, reading


def gate():
    return Gate()
