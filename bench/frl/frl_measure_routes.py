# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane FRL, part (a) (bench/frl/FRL-PREREG.md, #2224): ONE route process per call, lane RFM's stage under the router switch.

    FRL_ROUTER=bf16|fp32 python frl_measure_routes.py route --arm R|C --draw 1|2 --snap ... --ds ... --work ... --r1 ... --out ...

The arguments are RFM's (``bench/frl/routes/rfm_measure.py``, copied from RFM Amendment 4's kit and changed only as
FRL-PREREG.md lists, each change marked ``# FRL change:``). This entry point sets TF32 off and fp32 matmul precision
``highest`` before anything else, hands the copy the switch's hooks (``frl_router.Kit`` for ``FRL_ROUTER``: the switch
after the load and before any hook, and the receipt's ``frl`` block) and calls the copy's ``main()``. Nothing here
decides a verdict: ``frl_reduce.py`` reads the receipts.

On the box every staged file sits flat beside this one (``tc1_drive.sh`` copies flat); in the tree the copy is under
``routes/``.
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
    router = _module("frl_router")
    router.set_tf32_off()                               # every process, at start; the receipt reads it again
    kit = router.Kit(os.environ.get("FRL_ROUTER"))
    stage = _module("rfm_measure", "routes")
    here = Path(stage.__file__).resolve().parent        # the copy, its family table beside it, the staged family file
    kit.hash_copies([here / "rfm_measure.py", here / "rfm_family.py", Path("rfm_family.env")])
    stage.FRL = kit
    stage.main()


if __name__ == "__main__":
    sys.exit(main())
