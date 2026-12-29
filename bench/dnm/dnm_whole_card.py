# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 6, on the card: one whole training by e4b's own trainer, as it is installed, under dnm_loop.py's watcher.

    dnm_whole_card.py RUN --out FOLDER       with that run's variables in the environment (dnm_whole_reduce.environment)

Beyond dnm_loop.py it counts the padding that the experts left out, and the held-out loss is taken on more rows than the trainer's own 64: those right behind the training's."""
import argparse
import contextlib
import signal
import sys
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_loop as L  # noqa: E402
import dnm_whole_reduce as red  # noqa: E402


class Watch(L.Watch):
    def __init__(self):
        super().__init__()
        from experts4bit_qlora.engines import pad_experts
        self.stats.update(calls=pad_experts.STATS, left_out=pad_experts.STATS)
        self.routes = {t: dict.fromkeys(self.stats, 0) for t in (True, False)}
        self.held_rows = self.held_split = None

    def around(self, T):
        encode, stack = T.encode_alpaca, super().around(T)

        def more(tokenizer, split):
            if split != f"train[{red.ROWS}:{red.ROWS + 64}]":
                return encode(tokenizer, split)
            self.held_split = f"train[{red.ROWS}:{red.ROWS + red.HELD_ROWS + 64}]"                  # a row without an answer is dropped there
            rows = encode(tokenizer, self.held_split)
            self.held_rows = [rows[i] for i in range(min(red.HELD_ROWS, len(rows)))]
            return self.held_rows
        both = contextlib.ExitStack()
        both.enter_context(stack)
        both.enter_context(mock.patch.object(T, "encode_alpaca", more))
        return both


def run(name, out, T):
    watch = []

    def made():
        watch.append(Watch())
        return watch[0]
    write = L.write

    def held():
        return {"held_out_rows": len(watch[0].held_rows or ()), "held_out_split": watch[0].held_split}
    with mock.patch.multiple(L, Watch=made, SWITCHES=sorted({k for env, *_ in red.pad.ARMS.values() for k in env}), write=lambda doc, path: write({**doc, **held()}, path)):
        return {**L.run(name, out, T), **held()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", choices=tuple(red.RUNS))
    ap.add_argument("--out", type=Path, required=True)
    o = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped from outside"))         # the box's time limit. Without this nothing would be written down
    import experts4bit_qlora.train as T                    # it reads its variables here
    doc = run(o.run, o.out, T)
    print(f"WHOLE {o.run}: {'; '.join(red.wrong(doc, o.run)) or 'as planned'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
