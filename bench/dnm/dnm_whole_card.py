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
    def __init__(self, plan):
        super().__init__()
        self.plan = plan
        from experts4bit_qlora.engines import pad_experts
        self.stats.update(calls=pad_experts.STATS, left_out=pad_experts.STATS)
        self.routes = {t: dict.fromkeys(self.stats, 0) for t in (True, False)}
        self.held_rows = self.held_split = None

    def around(self, T):
        encode, stack, rows, held = T.encode_alpaca, super().around(T), self.plan.ROWS, self.plan.HELD_ROWS

        def more(tokenizer, split):
            if split != f"train[{rows}:{rows + 64}]":
                return encode(tokenizer, split)
            self.held_split = f"train[{rows}:{rows + held + 64}]"          # a row without an answer is dropped there
            found = encode(tokenizer, self.held_split)
            self.held_rows = [found[i] for i in range(min(held, len(found)))]
            return self.held_rows
        both = contextlib.ExitStack()
        both.enter_context(stack)
        both.enter_context(mock.patch.object(T, "encode_alpaca", more))
        return both


def run(name, out, T, plan=red):
    """``plan``: whose run it is. dnm_sort_card.py gives its own."""
    watch = []

    def made():
        watch.append(Watch(plan))
        return watch[0]
    write = L.write

    def held():
        import nf4_qlora
        import torch
        card = {"alloc_retries": torch.cuda.memory_stats()["num_alloc_retries"], "reserved": torch.cuda.max_memory_reserved()} if torch.cuda.is_available() else {}
        return {"held_out_rows": len(watch[0].held_rows or ()), "held_out_split": watch[0].held_split, "adapter_calls": dict(nf4_qlora.LORA_PATH_STATS), **card}
    with mock.patch.multiple(L, Watch=made, SWITCHES=plan.SWITCHES, write=lambda doc, path: write({**doc, **held()}, path)):
        return {**L.run(name, out, T), **held()}


def main(argv=None, plan=red, about=__doc__):
    ap = argparse.ArgumentParser(description=about, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", choices=tuple(plan.RUNS))
    ap.add_argument("--out", type=Path, required=True)
    o = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped from outside"))         # the box's time limit. Without this nothing would be written down
    import experts4bit_qlora.train as T                    # it reads its variables here
    doc = run(o.run, o.out, T, plan)
    print(f"WHOLE {o.run}: {'; '.join(plan.wrong(doc, o.run)) or 'as planned'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
