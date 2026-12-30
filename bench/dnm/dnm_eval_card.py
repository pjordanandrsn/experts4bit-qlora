# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 9, on the card: a short training by e4b's own trainer, as it is installed, and behind it the trainer's own held-out evaluation six times, by turns a row at a
time and with several rows in one forward.

    dnm_eval_card.py RUN --out FOLDER       with that run's variables in the environment (dnm_eval_reduce.environment)

The first look, before the training, is made with what the environment says. The others are where the trainer looks when it is done, so that all have the same weights."""
import argparse
import contextlib
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_eval_reduce as red  # noqa: E402
import dnm_whole_card as C  # noqa: E402

L = C.L


def clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def peak(again=False):
    if not torch.cuda.is_available():
        return 0
    most = torch.cuda.max_memory_allocated()
    if again:
        torch.cuda.reset_peak_memory_stats()
    return most


class Watch(C.Watch):
    def __init__(self, plan):
        super().__init__(plan)
        self.looks, self.parts = [], []

    def around(self, T):
        one, losses = T.eval_loss, T._eval_losses

        def kept(*a):
            for x in losses(*a):
                self.parts.append(x)
                yield x

        def look(model, rows):
            for tokens in red.LOOKS if self.looks else (T.EVAL_TOKENS,):
                T.EVAL_TOKENS, self.parts, start, calls = tokens, [], len(self.batches), dict(self.calls[False])
                before, begun = peak(again=True), clock()
                loss = one(model, rows)
                took, forwards = clock() - begun, self.batches[start:]
                del self.batches[start:]                   # those are the training's
                size = [len(r["input_ids"]) for r in rows]
                own = self.parts if tokens else [self.parts[i] for i in sorted(range(len(self.parts)), key=size.__getitem__)]          # both by length, as the forwards have them
                self.looks.append({"tokens": tokens, "seconds": took, "loss": loss, "rows": own, "forwards": forwards, "calls": {k: v - calls[k] for k, v in self.calls[False].items()}, "peak": peak(again=True), "peak before": before})
            return loss
        all_ = contextlib.ExitStack()
        all_.enter_context(mock.patch.multiple(T, eval_loss=look, _eval_losses=kept, EVAL_TOKENS=T.EVAL_TOKENS))
        all_.enter_context(super().around(T))
        return all_


def run(name, out, T):
    watch, write = [], L.write

    def made(plan):
        watch.append(Watch(plan))
        return watch[0]
    plan = SimpleNamespace(ROWS=red.ROWS, HELD_ROWS=red.HELD[red.RUNS[name][0]], SWITCHES=red.SWITCHES)
    with mock.patch.object(C, "Watch", made), mock.patch.object(L, "write", lambda doc, path: write({**doc, "looks": watch[0].looks}, path)):
        return {**C.run(name, out, T, plan), "looks": watch[0].looks}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", choices=tuple(red.RUNS))
    ap.add_argument("--out", type=Path, required=True)
    o = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped from outside"))         # the box's time limit. Without this nothing would be written down
    import experts4bit_qlora.train as T                    # it reads its variables here
    print(f"EVAL {o.run}: {'; '.join(red.wrong(run(o.run, o.out, T), o.run)) or 'as planned'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
