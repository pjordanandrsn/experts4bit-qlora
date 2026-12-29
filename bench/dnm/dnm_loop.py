# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 4, on the card: e4b's own trainer, ``experts4bit_qlora.train.main()``, as it is installed, and what it did.

    dnm_loop.py RUN --out FOLDER       with that run's variables in the environment (dnm_loop_reduce.environment)

Nothing in the loop is changed or replaced. Four of its functions are called through a wrapper that takes notes: the loader, the one that pads a micro-batch, the held-out loss and
the log. Hooks on the attention modules see with what mask the loop called them. FOLDER/loop-RUN.json is written also when the trainer fails or is stopped."""
import argparse
import json
import os
import signal
import sys
from pathlib import Path
from unittest import mock

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_loop_reduce as loop  # noqa: E402
import whole_sides as W  # noqa: E402

W.kit_last(HERE.parents[1])
SWITCHES = sorted({k for env, *_ in loop.red.ARMS.values() for k in env})


def write(doc, path):
    new = Path(f"{path}.new")
    new.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    new.replace(path)


class Watch:
    """What the attention modules were given and which way the frozen products went, in training and in evaluation apart. The trainer evaluates between its steps, and always
    without a mask, so the kernels' counters are read whenever the model changes from one to the other."""

    def __init__(self):
        import nf4_qlora
        import nf4_route
        self.stats = {"decoded_fwd": nf4_route.ROUTE_STATS, "decoded_dgrad": nf4_route.ROUTE_STATS, "kernel": nf4_qlora.DGRAD_STATS, "dense": nf4_qlora.DGRAD_STATS, "loop": nf4_qlora.DGRAD_STATS}
        self.calls = {t: {"masked": 0, "unmasked": 0} for t in (True, False)}
        self.routes = {t: dict.fromkeys(self.stats, 0) for t in (True, False)}
        self.training, self.last = None, None
        self.batches, self.held_out, self.lines = [], [], []

    def settle(self, training=None):
        now = {k: d[k] for k, d in self.stats.items()}
        if self.training is not None:
            for k, v in now.items():
                self.routes[self.training][k] += v - self.last[k]
        self.training, self.last = training, now

    def called(self, module, args, kwargs):
        if module.training != self.training:
            self.settle(module.training)
        self.calls[module.training]["unmasked" if kwargs.get("attention_mask") is None else "masked"] += 1

    def around(self, T):
        """The trainer's four functions with a note taken at each."""
        load, pad, held, log = T.load_moe_4bit_streaming, T._pad_batch, T.eval_loss, T.log

        def loaded(*a, **k):
            model, more = load(*a, **k)
            for layer in model.model.layers:
                layer.self_attn.register_forward_pre_hook(self.called, with_kwargs=True)
            return model, more

        def batch(rows, *a):
            n = [len(r["input_ids"]) for r in rows]
            self.batches.append([len(n), max(n), sum(n)])
            return pad(rows, *a)

        def held_out(*a, **k):
            self.held_out.append(held(*a, **k))
            return self.held_out[-1]

        def line(text):
            self.lines.append(str(text)[:500])
            return log(text)
        return mock.patch.multiple(T, load_moe_4bit_streaming=loaded, _pad_batch=batch, eval_loss=held_out, log=line)


def adapter(path):
    """Of the file that the trainer leaves: how many tensors, how many of them with a value that is no number, and how many that began at zero and still are."""
    got = {k: v for k, v in torch.load(path, map_location="cpu", weights_only=True).items() if isinstance(v, torch.Tensor)}
    return {"tensors": len(got), "not finite": sum(not bool(torch.isfinite(v).all()) for v in got.values()), "never trained": sum("lora_B" in k and not bool(v.any()) for k, v in got.items())}


def run(name, out, T):
    steps, watch = out / f"loop-{name}-steps.json", Watch()
    os.environ["TR1_CENSUS_OUT"] = str(steps)              # the trainer's own record of its steps
    doc = {"run": name, "e4b": W.e4b_used(HERE.parents[1]), "torch": torch.__version__, "switches": {k: os.environ[k] for k in SWITCHES if k in os.environ}}
    try:
        with watch.around(T):
            T.main()
        said = json.loads(steps.read_text(encoding="utf-8"))
        doc.update(steps=said["steps"], budget=said["meta"]["token_budget_effective"], adapter=adapter(Path(T.OUT) / "adapter_last.pt"))
    except BaseException as e:                             # SystemExit is how the trainer refuses
        doc["failed"] = f"{type(e).__name__}: {str(e)[:600]}"
        raise
    finally:
        watch.settle()
        doc.update(batches=watch.batches, held_out=watch.held_out, calls=watch.calls[True], routes=watch.routes[True], evaluation={**watch.calls[False], **watch.routes[False]},
                   peak=torch.cuda.max_memory_allocated(), log=watch.lines)
        write(doc, out / f"loop-{name}.json")
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", choices=tuple(loop.RUNS))
    ap.add_argument("--out", type=Path, required=True)
    o = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped from outside"))         # the box's time limit. Without this nothing would be written down
    import experts4bit_qlora.train as T                    # it reads its variables here
    doc = run(o.run, o.out, T)
    print(f"LOOP {o.run}: {'; '.join(loop.wrong(doc, o.run)) or 'as planned'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
