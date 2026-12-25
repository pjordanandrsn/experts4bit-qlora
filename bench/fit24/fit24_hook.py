# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Look FIT24's two hooks into the training arm: ``TC1_ARM_HOOK=fit24_hook:make`` observes a draw, ``fit24_hook:gate`` checks gradients and trains nothing. Both are
lane KBR's (kbr_hook.py), with what a full card needs beside them:

- the limit of ``keep_layers_under_gb`` is this look's (``FIT24_LIMIT_GB``);
- a process whose loss is not the one its setting asks for ends as soon as the model has loaded, and the micro-batches that the one-node loss took are counted;
- after the model has loaded, between two steps and at the end, in no step's time: what the allocator holds, how often it had to give its cache back because the card
  had no more, and what is used on the card;
- after the steps the two longest texts, first **with the cache as the steps left it**, which is how training would meet them; then lane KBR's two lengths, each after
  emptying the cache."""
import os
import time

import torch

import kbr_hook as kbr
from experts4bit_qlora.engines import one_node_loss

kbl, kml = kbr.kbl, kbr.kml
if os.environ.get("FIT24_LIMIT_GB"):
    kbl.red.LIMIT_GB = float(os.environ["FIT24_LIMIT_GB"])      # lane KBL's hook asks the package for this many


STATS = one_node_loss.ONE_NODE_LOSS_STATS


def loss_as_asked():
    asked = one_node_loss.one_node_loss_requested()
    if STATS["installed"] != int(asked) or STATS["refused"]:
        raise RuntimeError(f"the one-node loss is {'' if asked else 'not '}asked for, and the package says {STATS}")


def memory(cuda=None):
    """What PyTorch's allocator and the card say now. ``gave_back``: how often an allocation failed at first and the cache was emptied for it."""
    cuda = cuda or torch.cuda
    s, (free, total) = cuda.memory_stats(), cuda.mem_get_info()
    return {"t": time.time(), "allocated": int(s["allocated_bytes.all.current"]), "reserved": int(s["reserved_bytes.all.current"]), "peak_reserved": int(s["reserved_bytes.all.peak"]),
            "gave_back": int(s["num_alloc_retries"]), "failed": int(s["num_ooms"]), "card_used": int(total - free), "handed_out": int(total)}


class KeepsItsCache:
    """``torch.cuda`` whose ``empty_cache`` does nothing."""

    def __init__(self, cuda):
        self._cuda = cuda

    def __getattr__(self, name):
        return getattr(self._cuda, name)

    def empty_cache(self):
        pass


class Observer(kbr.Observer):
    def post_load(self, args, model):
        super().post_load(args, model)
        loss_as_asked()
        self.after_load, self.after_each_step, self.node_calls = memory(self.cuda), [], []

    def step_edge(self, i):
        super().step_edge(i)
        self.after_each_step.append(memory(self.cuda))
        self.node_calls.append(STATS["calls"])

    def _twice(self, rows, k):
        before = STATS["calls"]
        out = super()._twice(rows, k)
        return {**out, "memory": memory(self.cuda), "node_calls": STATS["calls"] - before}

    def two_lengths(self):
        a = self.args
        rows, m = kml.read_rows(a), int(a.micro_batch)
        count = max(int(a.steps) * int(a.accum), -(-len(rows) // m))      # as lane KML counts them
        longest, second = sorted(range(count), key=lambda k: -kml.slots(rows, m, k))[:2]
        real, self.cuda = self.cuda, KeepsItsCache(self.cuda)
        try:
            left = {"second_longest_as_left": self._twice(rows, second), "longest_as_left": self._twice(rows, longest)}
        finally:
            self.cuda = real
        return {**left, **super().two_lengths()}

    def record(self):
        out = super().record()
        return {**out, "fit24": {"limit_gb": os.environ.get("FIT24_LIMIT_GB"), "after_load": self.after_load, "after_each_step": self.after_each_step, "at_the_end": memory(self.cuda),
                                 "node_calls": self.node_calls, "one_node_loss": {**STATS, "rows": one_node_loss.ROWS}}}


def make():
    return Observer()


class Gate(kbr.Gate):
    def read(self, args, model):
        loss_as_asked()
        before = STATS["calls"]
        doc, reading = super().read(args, model)
        return {**doc, "limit_gb": os.environ.get("FIT24_LIMIT_GB"), "memory": memory(), "node_calls": STATS["calls"] - before}, reading


def gate():
    return Gate()
