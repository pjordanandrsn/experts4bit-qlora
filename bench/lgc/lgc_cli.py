# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""``python lgc_cli.py COUNTERS_JSON [--cut-after N | --squeeze-after N] train MODEL ...``: ``python -m loggetta train MODEL ...``, and when it ends the counters its own packages
keep: which path the expert adapters took, which one their gradients took, whether the loss was taken in chunks, and how often the fused rotary ran; and
whether an optimizer step ever set the run's memory peak. It sets nothing and resets nothing, but for those two (:func:`cut_card`), each for one extra run."""
import atexit
import json
import runpy
import sys
from pathlib import Path


def counters() -> dict:
    """The integers kept by the modules that are loaded; what is not loaded was not used."""
    kept = {"adapters": ("nf4_qlora", "LORA_PATH_STATS"), "gradients": ("nf4_qlora", "DGRAD_STATS"), "buckets": ("nf4_qlora", "BUCKET_ADMISSION_STATS"),
            "loss": ("experts4bit_qlora.engines.chunked_lm_loss", "CHUNKED_LM_LOSS_STATS"), "rotary": ("experts4bit_qlora.engines.rope_train", "ROPE_TRAIN_STATS")}
    found = {name: getattr(sys.modules.get(module), table, None) for name, (module, table) in kept.items()}
    return {name: {k: int(v) for k, v in t.items() if isinstance(v, int)} for name, t in found.items() if t is not None}


def since(before: dict) -> dict:
    return {name: {k: v - before.get(name, {}).get(k, 0) for k, v in t.items()} for name, t in counters().items()}


def watch_optimizer(cuda=None) -> dict:
    """Count the optimizer steps and read the allocator's running peak before and after each, and nothing else: ``raised_to`` is the highest
    peak that a step itself set, None when none did; then the steps stayed at or below ``peak_before``. Without a card it reads 0."""
    from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

    if cuda is None:
        from torch import cuda
    seen, state = {"steps": 0, "peak_before": 0, "raised_to": None}, {}

    def before(*_):
        state["peak"] = cuda.max_memory_allocated()

    def after(*_):
        seen["steps"] += 1
        seen["peak_before"] = max(seen["peak_before"], state["peak"])
        now = cuda.max_memory_allocated()
        if now > state["peak"]:
            seen["raised_to"] = max(now, seen["raised_to"] or 0)

    register_optimizer_step_pre_hook(before)
    register_optimizer_step_post_hook(after)
    return seen


class OptimizerPeak:
    """The allocator's peak inside optimizer steps, exactly and apart from the rest: the count starts anew before each step, and what the
    package reads of its own peak stays the true one. For the screen's process alone, which is ours."""

    def __init__(self, cuda):
        from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

        self.inside, self.high = 0, [0, 0]
        allocated, reserved, reset = cuda.max_memory_allocated, cuda.max_memory_reserved, cuda.reset_peak_memory_stats

        def fresh(*_):
            self.high = [0, 0]
            reset()

        def before(*_):
            self.high = [max(self.high[0], allocated()), max(self.high[1], reserved())]
            reset()

        def after(*_):
            self.inside = max(self.inside, allocated())

        cuda.max_memory_allocated = lambda *_: max(self.high[0], allocated())
        cuda.max_memory_reserved = lambda *_: max(self.high[1], reserved())
        cuda.reset_peak_memory_stats = fresh
        register_optimizer_step_pre_hook(before)
        register_optimizer_step_post_hook(after)

    def take(self) -> int:
        """The highest since the last call."""
        got, self.inside = self.inside, 0
        return got


def cut_card(after: int, share: float, cuda, kept=None) -> dict:
    """A real out-of-memory at a known place: after ``after`` optimizer steps this process may hold only ``share`` of the most that its tensors have
    needed, the gaps between them included, so the allocator itself refuses in the middle of the next update. Returns the record of it, empty until it is done.
    ``kept`` is a file for it: a run that starts over is a new program in this process, and :func:`keep_cut` holds that one to the same."""
    from torch.optim.optimizer import register_optimizer_step_post_hook

    steps, done = [], {}

    def then(*_):
        steps.append(1)
        if len(steps) == after:
            most = cuda.max_memory_allocated()
            cuda.empty_cache()
            cuda.set_per_process_memory_fraction(share * most / cuda.get_device_properties(0).total_memory)
            done.update(after_optimizer_steps=len(steps), needed_bytes=int(most), granted_bytes=int(share * most))
            if kept:
                kept.write_text(json.dumps(done))
            print(f"lgc: from here on at most {share * most / 1e9:.2f} GB of the card, {share:.2f} of the {most / 1e9:.2f} that its tensors needed", flush=True)

    register_optimizer_step_post_hook(then)
    return done


def keep_cut(kept, cuda) -> dict:
    """The cut that this run had before it started over, from the first byte on."""
    done = json.loads(kept.read_text())
    cuda.set_per_process_memory_fraction(done["granted_bytes"] / cuda.get_device_properties(0).total_memory)
    return {**done, "again": True}


def write(path, **more) -> None:
    with open(path, "w") as f:
        json.dump({**counters(), **more}, f, sort_keys=True)


if __name__ == "__main__":
    out, more = sys.argv.pop(1), {}
    if sys.argv[1] in ("--cut-after", "--squeeze-after"):
        from lgc_plan import CUT_SHARE, SQUEEZED_SHARE
        from torch import cuda

        kept = Path(out + ".cut") if sys.argv.pop(1) == "--squeeze-after" else None
        after = int(sys.argv.pop(1))
        more["cut"] = keep_cut(kept, cuda) if kept and kept.exists() else cut_card(after, SQUEEZED_SHARE if kept else CUT_SHARE, cuda, kept)
    atexit.register(write, out, optimizer_step=watch_optimizer(), **more)
    runpy.run_module("loggetta", run_name="__main__", alter_sys=True)
