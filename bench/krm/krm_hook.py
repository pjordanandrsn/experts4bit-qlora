# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KRM's two hooks into the training arm: lane KBR's (kbr_hook.py) at the limit that the draw's folder names, and beside them :class:`Travel`. In setting
"room" it holds stand-ins of the size of the optimizer's state, which leave the card and come back in every other step. The state itself stays where it is:
nothing that is trained depends on them. Its hooks run in all settings, so that they cost the same in each."""
import time
from pathlib import Path

import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

import krm_reduce as red

kbr = red.kbr.own_copy("kbr_hook")
kml = kbr.kml


def setting(args):
    return Path(args.out).resolve().name


def at_its_limit(args):
    kbr.kbl.red.LIMIT_GB = red.SETTINGS[setting(args)]


def pattern(i, n):
    """The bytes of stand-in ``i``: another row for each, so that a piece that came back into the wrong place is seen."""
    return (torch.arange(n, dtype=torch.int32) * (2 * i + 1) % 251).to(torch.uint8)


class Travel:
    def __init__(self, args, model, cuda=torch.cuda):
        self.tag, self.accum, self.cuda = f"{setting(args)}/{args.tag}", int(args.accum), cuda
        self.step = self.forwards = self.done = 0
        self.away = self.last = False                      # whether the stand-ins are in host memory; whether the last micro-batch of a step has begun
        self.here, self.steps, self.late, self.missing = [], [], [], []
        self.out = self.home = None                        # the marks around this step's two copies
        if setting(args) == "room":
            device = next(model.parameters()).device
            self.side = cuda.Stream()
            self.host = [pattern(i, red.PIECE).pin_memory() for i in range(red.PIECES)]
            self.here = [x.to(device, copy=True) for x in self.host]
            for x in self.host:                            # so that only a real way out brings the bytes there
                x.zero_()
        self.hooks = [model.register_forward_pre_hook(self._micro_batch), register_optimizer_step_pre_hook(self._update),
                      *(layer.register_forward_pre_hook(self._layer) for layer in kml.decoder_layers(model))]

    def next_step(self, i):
        """Between two steps' clocks: ``i`` steps are over."""
        self.step, self.forwards, self.last = i + 1, 0, False

    def _mark(self):
        event = self.cuda.Event(enable_timing=True)
        event.record()
        return event

    def _micro_batch(self, model, args):
        if model.training and torch.is_grad_enabled() and self.step:
            self.forwards += 1
            self.last, self.done = self.forwards == self.accum, 0
            if self.forwards == 1 and self.here and red.travels(self.tag, self.step):
                self._leave()

    def _layer(self, layer, args):
        """The gradient of a layer's input is there when the layer's backward is over, whether the layer was kept or runs again."""
        if self.last and torch.is_grad_enabled() and args and args[0].requires_grad:
            args[0].register_hook(self._over)

    def _over(self, grad):
        self.done += 1
        if self.done == red.BACK_AFTER and self.away:
            self._back()

    def _leave(self):
        t, main = time.perf_counter(), self.cuda.current_stream()
        self.side.wait_stream(main)
        with self.cuda.stream(self.side):
            self.out = [self._mark()]
            for here, host in zip(self.here, self.host):
                host.copy_(here, non_blocking=True)
            self.out.append(self._mark())
        for here in self.here:                             # the allocator hands the memory out again only when the copy is through; the tensor itself stays
            here.record_stream(self.side)
            here.untyped_storage().resize_(0)
        self.away, self.host_s = True, time.perf_counter() - t

    def _back(self):
        t, main = time.perf_counter(), self.cuda.current_stream()
        for here in self.here:
            here.untyped_storage().resize_(red.PIECE)
        self.side.wait_stream(main)                        # the memory may still be written by what the main stream has queued
        with self.cuda.stream(self.side):
            self.home = [self._mark()]
            for here, host in zip(self.here, self.host):
                here.copy_(host, non_blocking=True)
            self.home.append(self._mark())
        self.away, self.host_s = False, self.host_s + time.perf_counter() - t

    def _update(self, optimizer, args, kwargs):
        if not (self.here and self.step and red.travels(self.tag, self.step)):
            return
        if self.away:
            self.late.append(self.step)
            self._back()
        t, waited = time.perf_counter(), [self._mark()]
        self.cuda.current_stream().wait_stream(self.side)  # on the card, as the real state would have to: the processor goes on
        waited.append(self._mark())
        if self.out and self.home:
            self.steps.append((self.step, self.out, self.home, waited, self.host_s + time.perf_counter() - t))
        else:
            self.missing.append(self.step)
        self.out = self.home = None                        # another step's marks prove nothing for the next one

    def close(self):
        """After the last step: what travelled, and whether it is what it was. Its memory is gone before anything else is read."""
        for h in self.hooks:
            h.remove()
        if not self.here:
            return {"steps": [], "late": [], "missing": []}
        self.cuda.synchronize()
        same = all(torch.equal(x.cpu(), pattern(i, red.PIECE)) for i, x in enumerate(self.here))
        told = [{"step": s, "out_ms": out[0].elapsed_time(out[1]), "back_ms": home[0].elapsed_time(home[1]), "waited_ms": waited[0].elapsed_time(waited[1]),
                 "host_ms": host_s * 1e3} for s, out, home, waited, host_s in self.steps]
        self.here, self.host = [], []
        return {"steps": told, "late": self.late, "missing": self.missing, "pieces": red.PIECES, "piece_bytes": red.PIECE, "same_bytes": same}


class Observer(kbr.Observer):
    def post_load(self, args, model):
        at_its_limit(args)
        super().post_load(args, model)
        self.travel = Travel(args, model)

    def step_edge(self, i):
        super().step_edge(i)
        self.travel.next_step(i)

    def record(self):
        told = self.travel.close()                         # before the two untimed lengths
        return {**super().record(), "moves": told}


def make():
    return Observer()


class Gate(kbr.Gate):
    def read(self, args, model):
        at_its_limit(args)
        return super().read(args, model)


def gate():
    return Gate()
