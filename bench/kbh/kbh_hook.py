# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Kit KBH's two hooks into the training arm: ``TC1_ARM_HOOK=kbh_hook:make`` observes a draw, ``kbh_hook:gate`` checks gradients and trains nothing. Both are
lane KBL's for its arm F (kbl_hook.py), with what the look needs beside them, in every arm alike (KBH-LOOK.md):

- each run of Python's collector: its generation, when it started and how long it took, in which step, micro-batch and thread. In the step's time are only
  the two callbacks, which read a clock;
- at each step's edge, in no step's time: what the kernel counted of the main thread and of the backward's, the CPUs that they may run on, the clock of the
  CPU that each ran on last, the memory that is allocated, and the calls that each code switch counted;
- how long the wait for the card at the step's end took. The arm makes that wait inside the step's time, before it reads the clock;
- at every tenth edge the number of objects that the collector tracks.

``KBH_PARTS`` may hold "freeze". Arm X sets the code switches between two steps, by the plan of kbh_reduce.py. Arm P looks at both threads' stacks."""
import collections
import gc
import importlib
import os
import sys
import threading
import time
from pathlib import Path

import kbh_host as host
import kbh_reduce as red

kbl = red.own_copy("kbl_hook")
kml = kbl.kml
THREADS = ("main", "backward")


def own_parts():
    return tuple(os.environ.get("KBH_PARTS", "").split())


def counted():
    """{switch: {level: calls}}, the packages' own counts until now. None for one whose package has no such count."""
    out = {}
    for name, x in red.EDITS.items():
        try:
            module, attr = x["counts"]
            out[name] = {str(level): int(n) for level, n in getattr(importlib.import_module(module), attr).items()}
        except (ImportError, AttributeError, TypeError):
            out[name] = None
    return out


def since(before, now):
    return {name: n and {level: calls - (before[name] or {}).get(level, 0) for level, calls in n.items()} for name, n in now.items()}


class Collector:
    """What Python's collector does while the steps run."""

    def __init__(self, where):
        self.where, self.step, self.t0 = where, 0, None    # step 0: before the first one, or between two
        self.steps, self.full, self.between, self.edges = [], [], {"times": [0, 0, 0], "ms": [0.0, 0.0, 0.0]}, []
        self.now, self.frozen_before = self.between, gc.get_freeze_count()
        self.thresholds = gc.get_threshold()

    def __call__(self, phase, info):
        if phase == "start":
            self.t0 = time.perf_counter()
        elif self.t0 is not None:
            ms, g = (time.perf_counter() - self.t0) * 1e3, info["generation"]
            self.now["times"][g] += 1
            self.now["ms"][g] += ms
            if g == 2 and self.step:
                micro_batch, into = self.where(self.t0)
                self.full.append({"step": self.step, "micro_batch": micro_batch, "into_it_ms": into, "ms": round(ms, 3), "collected": info["collected"],
                                  "thread": "main" if threading.current_thread() is threading.main_thread() else "backward"})

    def close(self):
        self.step, self.now = 0, self.between

    def open(self, step):
        self.steps.append({"times": [0, 0, 0], "ms": [0.0, 0.0, 0.0]})
        self.step, self.now = step, self.steps[-1]

    def record(self):
        def short(x):
            return {"times": x["times"], "ms": [round(v, 3) for v in x["ms"]]}
        return {"thresholds": self.thresholds, "frozen_before": self.frozen_before, "edges": self.edges, "steps": [short(s) for s in self.steps], "between": short(self.between), "full": self.full}


class Sampler(threading.Thread):
    """Arm P: the Python stacks of both threads, some 200 times a second. A sample can only be taken when another thread lets go of the interpreter, so a
    place that lets go often is seen too often: it says where to look, and no share of it is a time."""

    def __init__(self, threads, every=0.005, deep=40):
        super().__init__(daemon=True, name="kbh sampler")
        self.threads, self.every, self.deep, self.stop, self.stacks = threads, every, deep, threading.Event(), collections.Counter()

    def run(self):
        while not self.stop.wait(self.every):
            frames = sys._current_frames()
            for who, (ident, native) in self.threads.items():
                f, stack = frames.get(ident), []
                while f is not None and len(stack) < self.deep:
                    stack.append(f"{Path(f.f_code.co_filename).name}:{f.f_code.co_name}:{f.f_lineno}")
                    f = f.f_back
                self.stacks[who, host.state(native), ";".join(reversed(stack))] += 1
            del frames

    def record(self, path):
        """Every stack goes into a file of its own, one a line and its count last; the receipt keeps the forty most frequent innermost places."""
        with open(path, "w", encoding="utf-8") as out:
            out.writelines(f"{who} {state};{stack or 'no Python'} {n}\n" for (who, state, stack), n in self.stacks.most_common())
        inner = collections.Counter()
        for (who, state, stack), n in self.stacks.items():
            inner[who, state, stack.rsplit(";", 1)[-1] or "no Python"] += n
        return {"taken": sum(self.stacks.values()), "every_ms": self.every * 1e3, "file": Path(path).name, "innermost": [[*k, n] for k, n in inner.most_common(40)]}


class Observer(kbl.Observer):
    def post_load(self, args, model):
        super().post_load(args, model)
        self.arm, self.parts, self.plan = os.environ["KBH_ARM"], own_parts(), red.plan_of(os.environ["KBH_ARM"])
        self.threads = {"main": (threading.get_ident(), threading.get_native_id())}
        self.levels, self.calls, self.allocated, self.objects, self.drains = [], [], [], [], []
        self.counts, self.masks, self.mhz, self.sampler, self.drain = {who: [] for who in THREADS}, [], [], None, 0.0
        self.throttled, self.started = host.throttled(), None
        self.collector = Collector(self._where)
        gc.callbacks.append(self.collector)
        self._time_the_wait()
        self.first_loss = model.register_forward_hook(self._ask_the_backward)
        if "freeze" in self.parts:                         # as a user would write it, once, with the model built
            gc.collect()
            gc.freeze()

    def _where(self, t):
        """The micro-batch that runs at ``t``, counted from 1, and the ms since it began; ``ACCUM + 1`` is the clipping and the optimizer's step."""
        marks = self.steps[-1] if self.steps else []
        return len(marks), round((t - marks[-1][1]) * 1e3, 3) if marks else None

    def _time_the_wait(self):
        """The arm looks its wait for the card up at each call."""
        arm = importlib.import_module("tc1_arm")
        real = arm.cuda_sync

        def timed():
            t = time.perf_counter()
            real()
            self.drain = (time.perf_counter() - t) * 1e3
        arm.cuda_sync = timed

    def _ask_the_backward(self, module, args, out):
        """Which thread runs the backward: a hook on the first training loss, once, and gone after it."""
        if module.training and out.loss is not None and out.loss.requires_grad:
            self.first_loss.remove()

            def told(grad):
                self.threads["backward"] = (threading.get_ident(), threading.get_native_id())
            out.loss.register_hook(told)

    def _read_threads(self):
        return {who: host.thread(native) for who, (_, native) in self.threads.items()}

    def step_edge(self, i):
        self.collector.close()
        now, calls = self._read_threads(), counted()
        super().step_edge(i)
        last = i >= int(self.args.steps)
        self.allocated.append(int(self.cuda.memory_allocated()))
        self.drains.append(round(self.drain, 3))
        if i:
            self.levels.append({name: os.environ.get(x["env"]) for name, x in red.EDITS.items()})
            self.calls.append(since(self.before, calls))
            for who in THREADS:                            # step 1 ran the first backward: its thread was not known before
                self.counts[who].append(host.less(now.get(who), self.started.get(who)))
            self.masks.append({who: host.allowed(native) for who, (_, native) in self.threads.items()})
            self.mhz.append({who: host.mhz(now[who][-1]) for who in now})
        if i % 10 == 0:
            t = time.perf_counter()
            tracked = len(gc.get_objects())
            self.objects.append({"after_step": i, "tracked": tracked, "frozen": gc.get_freeze_count(), "ms": round((time.perf_counter() - t) * 1e3, 1)})
        self.collector.edges.append({"on": gc.isenabled(), "frozen": gc.get_freeze_count()})
        if self.arm == "P" and i == red.FIRST:
            self.sampler = Sampler(self.threads)
            self.sampler.start()
        if self.sampler and i == red.window()[-1]:         # the profiler of the last steps runs alone
            self.sampler.stop.set()
            self.sampler.join()
        if last:
            gc.callbacks.remove(self.collector)
            self.throttled = [a if a is None or b is None else b - a for a, b in zip(self.throttled, host.throttled())]
            return
        os.environ.update({red.EDITS[name]["env"]: level for name, level in red.levels(self.plan[i]).items()})
        self.before, self.started = counted(), self._read_threads()
        self.collector.open(i + 1)

    def record(self):
        look = {"arm": self.arm, "parts": list(self.parts), "levels": self.levels, "calls_by_level": {name: [c[name] for c in self.calls] for name in red.EDITS},
                "collections": self.collector.record(), "allocated": self.allocated, "objects": self.objects,
                "host": {"names": list(host.COUNTS[:-1]), "counts": {who: [c[:-1] for c in rows] for who, rows in self.counts.items()}, "masks": self.masks, "mhz": self.mhz,
                         "throttled": self.throttled, "memory_by_node": host.memory_by_node(), "drain_ms": self.drains}}
        if self.sampler:
            look["samples"] = self.sampler.record(Path(self.args.out) / f"samples-{self.args.tag}.txt")
        return {**super().record(), "look": look}


def make():
    return Observer()


class Gate(kbl.Gate):
    def read(self, args, model):
        before = counted()
        doc, reading = super().read(args, model)
        return {**doc, "calls_by_level": since(before, counted())}, reading


def gate():
    return Gate()
