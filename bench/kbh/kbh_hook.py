# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Kit KBH's two hooks into the training arm: ``TC1_ARM_HOOK=kbh_hook:make`` observes a draw, ``kbh_hook:gate`` checks gradients and trains nothing. Both are
lane KBL's for its arm F (kbl_hook.py), with what the look needs beside them, in every arm alike (KBH-LOOK.md):

- each run of Python's collector: its generation, when it started and how long it took, in which step, micro-batch and thread. In the step's time are only
  the two callbacks, which read a clock;
- at each step's edge, in no step's time: what the kernel counted of the main thread and of the backward's, the CPUs that they may run on, the clock of the
  CPU that each ran on last, the memory that is allocated, and what each code switch counted;
- there too, of the whole process and its container: CPU time, page faults that read a disk, switches, bytes read, throttled time, and what PyTorch pinned of
  the host's memory in the step. They explain a step and leave none out;
- once after the first step and once after the last: where the process lies in memory and how much of it is in huge pages (kbh_host.layout), and the CPU and NUMA
  node that each thread ran on first. That is what two processes of one arm do not share;
- how many kernels Triton compiled or bound anew in a step, and how many uploads went through the kernels' pinned ring;
- how many waits for the card a step made, how long they took, and how long the last one did. The arm makes that one inside the step's time, before it reads
  the clock;
- at every tenth edge the number of objects that the collector tracks.

``KBH_PARTS`` may hold "freeze". Arm X sets the code switches between two steps, by the plan of kbh_reduce.py. Arm P looks at both threads' stacks. Every arm
trains with the package's own optimizer class in the place of bitsandbytes', whose step it runs while ``KBH_ONE_WAIT`` is 0.

A gradient check also proves, tensor by tensor, that the edit on the saved tensors took (``Placed``), and keeps the peak of the allocated memory."""
import collections
import gc
import importlib
import os
import sys
import threading
import time
from pathlib import Path

import bitsandbytes
import torch

import kbh_host as host
import kbh_reduce as red
from experts4bit_qlora.engines import adamw8bit, kept_tensors

kbl = red.own_copy("kbl_hook")
kml = kbl.kml
THREADS = ("main", "backward")


def own_parts():
    return tuple(os.environ.get("KBH_PARTS", "").split())


WAITS = {"waits": 0, "tensors": 0}                    # for the card, by torch.cuda.synchronize; and the tensors that train
_waited = [0.0]                                       # their ms


def count_the_waits():
    real = torch.cuda.synchronize

    def synchronize(*a, **k):
        t = time.perf_counter()
        real(*a, **k)
        _waited[0] += (time.perf_counter() - t) * 1e3
        WAITS["waits"] += 1
    torch.cuda.synchronize = synchronize


def counted():
    """{switch: {what: calls}}, the packages' own counts until now. None for one whose package has no such count."""
    out, kept = {}, sum(n for _, n in kbl.KEPT)            # the passes through a kept layer so far, by lane KBL's own hook
    for name, x in red.EDITS.items():
        try:
            out[name] = dict(WAITS) if name == "optimizer" else {str(what): int(n) for what, n in getattr(importlib.import_module(x["counts"][0]), x["counts"][1]).items()}
        except (ImportError, AttributeError, TypeError):
            out[name] = None
        if name == "saved state" and out[name]:
            out[name]["kept"] = kept
    return out


def since(before, now):
    """What was counted in between. The number of tensors is no count of calls."""
    return {name: n and {what: v if what == "tensors" else v - (before[name] or {}).get(what, 0) for what, v in n.items()} for name, n in now.items()}


def passed_by():
    """(launches that went to Triton itself, which compiles there or binds anew; uploads through the kernels' pinned ring), until now, of both packages."""
    anew = sum(importlib.import_module(m).PREBIND_STATS["triton"] for m in ("_triton_shim", "experts4bit_qlora.engines.triton_prebind"))
    return anew, sum(ring.staged for ring in importlib.import_module("nf4_grouped")._RINGS.values())


def set_switches(levels):
    """Between two steps. The optimizer reads its class's attribute at every step, and a kept layer its module's at every forward."""
    os.environ.update({red.EDITS[name]["env"]: level for name, level in levels.items()})
    adamw8bit.AdamW8bit.one_wait = levels["optimizer"] == red.EDITS["optimizer"]["on"]
    kept_tensors.DIRECT = levels["saved state"] == red.EDITS["saved state"]["on"]


def levels_now():
    return {**{name: os.environ.get(x["env"]) for name, x in red.EDITS.items()}, "optimizer": str(int(adamw8bit.AdamW8bit.one_wait)),
            "saved state": str(int(kept_tensors.DIRECT))}


PINNED = ("pinned_bytes", "pinned_anew", "pinned_anew_us")


def pinned():
    """What PyTorch holds pinned of the host's memory, and how many blocks the driver gave it until now, in how many microseconds."""
    try:
        now = torch.cuda.host_memory_stats()
        return [int(now["allocated_bytes.current"]), int(now["num_host_alloc"]), float(now["host_alloc_time.total"])]
    except Exception:                                      # a description, and no draw ends or is judged by it
        return [None] * 3


def rings():
    """{the kernels' pinned upload ring: its address}"""
    return {f"ring {name}": ring.host.data_ptr() for name, ring in importlib.import_module("nf4_grouped")._RINGS.items() if hasattr(ring, "host")}


class Placed:
    """The proof, in an untimed check, that the edit on the saved tensors took: how many tensors its places named, how many got their hook at each place, how many
    were then made again in the backward, and at how many hooks another tensor was held than the one expected. The package looks these three up at each call."""

    def __enter__(self):
        self.real = {name: getattr(kept_tensors, name) for name in ("on_its_node", "_Made", "_hook", "_make")}
        self.passes, self.places, self.place, self.last, self.seen = kept_tensors.CALLS[1], collections.defaultdict(lambda: [0, 0]), None, None, []
        real = self.real

        def on_its_node(place, y, *made):
            self.place = place
            real["on_its_node"](place, y, *made)
            self._named()

        def made():
            self._named()
            self.last = real["_Made"]()
            return self.last

        def hook(*a):
            took = real["_hook"](*a)
            self.places[self.place][1] += took
            return took

        def make(saved):
            self.seen.append(type(saved) is real["_Made"])
            return real["_make"](saved)
        for name, f in (("on_its_node", on_its_node), ("_Made", made), ("_hook", hook), ("_make", make)):
            setattr(kept_tensors, name, f)
        return self

    def _named(self):
        """The last one made is complete by now. One without a shape is a cast that did nothing, whose tensor is held anyway."""
        if self.last is not None:
            self.places[self.place][0] += hasattr(self.last, "shape")
            self.last = None

    def __exit__(self, *_):
        for name, f in self.real.items():
            setattr(kept_tensors, name, f)

    def record(self):
        return {"passes": kept_tensors.CALLS[1] - self.passes, "named": sum(a for a, _ in self.places.values()), "again": sum(self.seen), "other": len(self.seen) - sum(self.seen),
                "places": {p: list(n) for p, n in sorted(self.places.items())}, "ways": sorted(kept_tensors._WAYS)}


def same_bytes(a, b):
    """Of two tensors, their type and shape too; two of anything else have to be equal."""
    if not torch.is_tensor(a) or not torch.is_tensor(b):
        return type(a) is type(b) and a == b
    raw = [x.detach().contiguous().reshape(-1).view(torch.uint8) for x in (a, b)]
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(*raw)


def the_same_optimizer(params, lr, weight_decay, steps=3, at_a_time=12):
    """The optimizer's edit against bitsandbytes' own step, in no step's time: copies of every adapter, a dozen at a time, take ``steps`` steps each way from
    the same bytes and the same gradients. After each step parameters and state have to be the same bytes, of the same type and shape. Counted: the calls that
    went to the kernel itself, against the tensors that are large enough for 8-bit state (bitsandbytes keeps 32 bits for the small ones, and the edit leaves
    those to it), and the waits."""
    out = {"tensors": len(params), "of_8_bits": sum(p.numel() >= 4096 for p in params), "steps": steps, "groups": 0, "direct": 0, "waits": 0, "waits_off": 0, "different": []}
    real = adamw8bit._kernel

    def kernel(device_type):
        found = real(device_type)

        def call(*a):
            out["direct"] += 1
            return found(*a)
        return found and call
    adamw8bit._kernel = kernel
    try:
        for g in range(0, len(params), at_a_time):
            few, make, ways = params[g:g + at_a_time], torch.Generator(params[g].device).manual_seed(g), {}
            for on in (True, False):
                mine = [torch.nn.Parameter(p.detach().clone()) for p in few]
                opt = adamw8bit.AdamW8bit(mine, lr=lr, weight_decay=weight_decay)
                opt.one_wait, ways[on] = on, (mine, opt)
            out["groups"] += 1
            for _ in range(steps):
                gradients = [torch.randn(p.shape, generator=make, device=p.device).to(p.dtype) for p in few]
                for on, (mine, opt) in ways.items():
                    before = WAITS["waits"]
                    for p, grad in zip(mine, gradients):
                        p.grad = grad.clone()
                    opt.step()
                    out["waits" if on else "waits_off"] += WAITS["waits"] - before
                a, b = ([{"parameter": p.detach(), **opt.state[p]} for p in mine] for mine, opt in ways.values())
                out["different"] += [g + i for i, (x, y) in enumerate(zip(a, b)) if g + i not in out["different"] and (x.keys() != y.keys() or not all(same_bytes(v, y[k]) for k, v in x.items()))]
    finally:
        adamw8bit._kernel = real
    return out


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
        self.levels, self.ran, self.allocated, self.objects, self.drains, self.waited, self.compiled, self.uploads = [], [], [], [], [], [], [], []
        self.counts, self.masks, self.mhz, self.sampler, self.drain = {who: [] for who in THREADS}, [], [], None, 0.0
        self.started, self.process, self.pinned, self.cpus, self.layout, self.ran_first_on = None, [], [], [], [], None
        self.collector = Collector(self._where)
        gc.callbacks.append(self.collector)
        bitsandbytes.optim.AdamW8bit = adamw8bit.AdamW8bit      # the arm looks the class up when it builds its optimizer, after this
        WAITS["tensors"] = sum(p.requires_grad for p in model.parameters())
        count_the_waits()
        self._time_the_last_wait()
        self.first_loss = model.register_forward_hook(self._ask_the_backward)
        if "freeze" in self.parts:                         # as a user would write it, once, with the model built
            gc.collect()
            gc.freeze()

    def _where(self, t):
        """The micro-batch that runs at ``t``, counted from 1, and the ms since it began; ``ACCUM + 1`` is the clipping and the optimizer's step."""
        marks = self.steps[-1] if self.steps else []
        return len(marks), round((t - marks[-1][1]) * 1e3, 3) if marks else None

    def _time_the_last_wait(self):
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

    def _mark(self, positions):
        """Lane KML's marks on the card's clock. The one that ends a step comes first, and at once after it what the step has used is read: before anything
        else at the edge uses more, and in no interval of the card's."""
        super()._mark(positions)
        if positions == -1:
            self.used = self._read_threads(), host.process(), pinned(), counted(), _waited[0], passed_by()

    def step_edge(self, i):
        self.collector.close()
        super().step_edge(i)                               # it makes the mark
        now, whole, pins, ran, waited, (anew, sent) = self.used
        last = i >= int(self.args.steps)
        self.allocated.append(int(self.cuda.memory_allocated()))
        self.drains.append(round(self.drain, 3))
        if i:
            self.levels.append(levels_now())
            self.ran.append(since(self.before, ran))
            self.waited.append(round(waited - self.waited_before, 3))
            self.compiled.append(anew - self.passed_before[0])
            self.uploads.append(sent - self.passed_before[1])
            for who in THREADS:                            # step 1 ran the first backward: its thread was not known before
                self.counts[who].append(host.less(now.get(who), self.started.get(who)))
            self.masks.append({who: host.allowed(native) for who, (_, native) in self.threads.items()})
            self.mhz.append({who: host.mhz(now[who][-1]) for who in now})
            self.cpus.append({who: n[-1] for who, n in now.items()})
            self.process.append([None if a is None or b is None else round(a - b, 3) for a, b in zip(whole, self.process_before)])
            self.pinned.append([pins[0], *(None if a is None or b is None else round(a - b, 3) for a, b in zip(pins[1:], self.pinned_before[1:]))])
        if i == 1 or last:
            self.layout.append(host.layout(rings()))
        if i == 1:
            self.ran_first_on = {who: [n[-1], host.node_of(n[-1])] for who, n in now.items()}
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
            return
        set_switches(red.levels(self.plan[i]))
        self.before, self.waited_before, self.passed_before, self.started = counted(), _waited[0], passed_by(), self._read_threads()
        self.process_before, self.pinned_before = host.process(), pinned()
        self.collector.open(i + 1)

    def record(self):
        look = {"arm": self.arm, "parts": list(self.parts), "levels": self.levels, "counts": {name: [c[name] for c in self.ran] for name in red.EDITS},
                "compiled": self.compiled, "uploads": self.uploads, "layout": self.layout, "ran_first_on": self.ran_first_on, "collections": self.collector.record(), "allocated": self.allocated, "objects": self.objects,
                "host": {"names": list(host.COUNTS[:-1]), "counts": {who: [c[:-1] for c in rows] for who, rows in self.counts.items()}, "masks": self.masks, "mhz": self.mhz,
                         "process_names": list(host.PROCESS), "process": self.process, "pinned_names": list(PINNED), "pinned": self.pinned, "cpus": self.cpus, "memory_by_node": host.memory_by_node(), "drain_ms": self.drains, "waited_ms": self.waited}}
        if self.sampler:
            look["samples"] = self.sampler.record(Path(self.args.out) / f"samples-{self.args.tag}.txt")
        return {**super().record(), "look": look}


def make():
    return Observer()


class Gate(kbl.Gate):
    def read(self, args, model):
        on = red.factors_on(os.environ["KBH_ARM"])
        set_switches(red.levels(on))
        before = counted()
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:                                  # its peak is then the loading's, and None without a card
            pass
        with Placed() as placed:
            doc, reading = super().read(args, model)
        doc["counts"], doc["peak_allocated"] = since(before, counted()), torch.cuda.max_memory_allocated() or None
        if "package" in on:
            doc["placed"] = placed.record()
        if "package" in on and reading is not None:
            count_the_waits()
            doc["optimizer"] = the_same_optimizer([p for p in model.parameters() if p.requires_grad], args.lr, args.weight_decay)
        return doc, reading


def gate():
    return Gate()
