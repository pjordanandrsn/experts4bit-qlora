# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane FRL, part (b) (bench/frl/FRL-PREREG.md, #2224): ONE step process per call, lane HTG's step stage under the router
switch.

    E4B_HYBRID_TRAIN_GATHER=rows|tokens FRL_ROUTER=bf16|fp32 python frl_measure_steps.py step --placement A --arm R|T \
        --draw N --seed S --snap ... --arena ... --captures ... --threads ... --out ...

The arguments are HTG's (``bench/frl/steps/htg_measure.py``, copied from HTG Amendment 13's kit and changed only as
FRL-PREREG.md lists, each change marked ``# FRL change:``), plus the seed. This entry point sets TF32 off and fp32 matmul
precision ``highest`` before anything else, hands the copy the switch's hooks (``frl_router.Kit`` for ``FRL_ROUTER``) and
calls the copy's ``main()``. Only the step stage is FRL's; nothing here decides a verdict.

On the box every staged file sits flat beside this one; in the tree the copy is under ``steps/``.
"""
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _module(name, sub=None):
    """``name``.py beside this file, else in ``sub``/ beside it."""
    path = HERE / f"{name}.py"
    if not path.is_file() and sub is not None:
        path = HERE / sub / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    if sys.argv[1:2] != ["step"]:
        raise SystemExit("FRL runs HTG's step stage only (FRL-PREREG.md, part (b))")
    router = _module("frl_router")
    router.set_tf32_off()                               # every process, at start; the receipt reads it again
    kit = router.Kit(os.environ.get("FRL_ROUTER"))
    stage = _module("htg_measure", "steps")
    here = Path(stage.__file__).resolve().parent        # the copy, its family table beside it, the staged family file
    kit.hash_copies([here / "htg_measure.py", here / "htg_family.py", Path("htg_family.env")])
    stage.FRL = kit
    stage.main()


if __name__ == "__main__":
    sys.exit(main())
