# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane MNULL (bench/mnull/MNULL-PREREG.md): ONE step process per call, FRL part (b)'s step stage with the stock router.

    MNULL_ARM=A|B|N E4B_HYBRID_TRAIN_GATHER=rows|tokens FRL_ROUTER=bf16 python mnull_measure_steps.py step \
        --placement A --arm R|T --draw N --seed S --snap ... --arena ... --captures ... --threads ... --out ...

FRL's entry point (``bench/frl/frl_measure_steps.py``) with three additions that touch no value the process computes:
arm N installed before the model loads (``mnull_null.install``, ``MNULL_ARM=N`` only); an optimizer step post-hook that
records, after measured steps 1 and 2, the sha256 of every adapter's gradient and of every adapter; and an ``mnull``
block inside the receipt's ``frl`` block. The step stage is FRL's copy of HTG's (``bench/frl/steps/htg_measure.py``),
run unchanged; FRL's router kit runs with ``FRL_ROUTER=bf16`` (the checks and the probe, no rebinding; TF32 off).

On the box every staged file sits flat beside this one; in the tree FRL's files are under ``../frl/`` and
``../frl/steps/``.
"""
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = {"A": ("R", "rows"), "B": ("T", "tokens"), "N": ("R", "rows")}   # MNULL arm -> (HTG's --arm, the gather flag)
RECORDED_STEPS = (1, 2)                     # measured steps whose gradients and adapters are hashed
OPTIMIZER_STEPS = 9                         # the warm step and the eight measured ones


def _module(name, *subs):
    """``name``.py beside this file, else in each of ``subs`` (relative to this file) in turn."""
    for sub in ("",) + subs:
        path = (HERE / sub / f"{name}.py").resolve()
        if path.is_file():
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise SystemExit(f"{name}.py is not staged beside {HERE}")


def _sha_tensor(t):
    """htg_measure's ``_sha_tensor``: dtype, shape and the raw bytes."""
    import torch
    t = t.detach().contiguous().cpu()
    as_int = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
    return hashlib.sha256(str(t.dtype).encode() + str(tuple(t.shape)).encode()
                          + t.view(as_int).numpy().tobytes()).hexdigest()


class StepHashes:
    """The optimizer step post-hook. Optimizer step ``i`` (1-based, every optimizer in the process) is measured step
    ``i - 1``: the warm step's optimizer steps once, then the measured loop's eight times. After each measured step in
    ``RECORDED_STEPS`` it hashes every parameter the optimizer holds, its gradient (before ``zero_grad``) and its value
    (after the update), named from ``model``."""

    def __init__(self):
        self.calls = 0
        self.model = None
        self.steps = {}

    def __call__(self, optimizer, args, kwargs):
        self.calls += 1
        step = self.calls - 1
        if step not in RECORDED_STEPS or self.model is None:
            return
        names = {id(p): n for n, p in self.model.named_parameters()}
        rec = {"grad": [], "param": []}
        for group in optimizer.param_groups:
            for p in group["params"]:
                name = names.get(id(p), "?")
                rec["grad"].append([name, None if p.grad is None else _sha_tensor(p.grad)])
                rec["param"].append([name, _sha_tensor(p)])
        self.steps[str(step)] = rec

    def receipt(self):
        return {"optimizer_steps": self.calls, "recorded_steps": list(RECORDED_STEPS), "steps": self.steps}


def make_kit(router, null, arm, hashes):
    """FRL's router kit, its receipt carrying the ``mnull`` block."""

    class Kit(router.Kit):
        mnull_files = {}

        def switch(self, model):
            hashes.model = model
            return super().switch(model)

        def receipt(self, ctx):
            rec = super().receipt(ctx)
            rec["mnull"] = {"arm": arm, "MNULL_ARM": os.environ.get("MNULL_ARM"), "null": null.evidence(),
                            "step_hashes": hashes.receipt(), "kit": dict(self.mnull_files)}
            return rec

    return Kit


def main():
    if sys.argv[1:2] != ["step"]:
        raise SystemExit("MNULL runs FRL part (b)'s step stage only (MNULL-PREREG.md)")
    arm = os.environ.get("MNULL_ARM")
    if arm not in ARMS:
        raise SystemExit(f"MNULL_ARM={arm!r}: the registered arms are {', '.join(ARMS)}")
    htg_arm, flag = ARMS[arm]
    if os.environ.get("E4B_HYBRID_TRAIN_GATHER") != flag or "--arm" not in sys.argv or \
            sys.argv[sys.argv.index("--arm") + 1] != htg_arm:
        raise SystemExit(f"arm {arm} runs E4B_HYBRID_TRAIN_GATHER={flag} with --arm {htg_arm}")
    if os.environ.get("FRL_ROUTER") != "bf16":
        raise SystemExit("MNULL runs the stock router: FRL_ROUTER=bf16")
    router = _module("frl_router", "../frl")
    router.set_tf32_off()                               # every process, at start; the receipt reads it again
    null = _module("mnull_null")
    hashes = StepHashes()
    import torch.optim.optimizer as opt_mod
    opt_mod.register_optimizer_step_post_hook(hashes)
    kit = make_kit(router, null, arm, hashes)(os.environ.get("FRL_ROUTER"))
    stage = _module("htg_measure", "../frl/steps")
    here = Path(stage.__file__).resolve().parent        # the copy, its family table beside it, the staged family file
    kit.hash_copies([here / "htg_measure.py", here / "htg_family.py", Path("htg_family.env")])
    kit.mnull_files = {Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()
                       for f in (router.__file__, null.__file__, __file__)}
    if arm == "N":
        null.install()                                  # before the load: the seam looks the name up at every call
    stage.FRL = kit
    stage.main()


if __name__ == "__main__":
    sys.exit(main())
