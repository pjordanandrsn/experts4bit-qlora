#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBG on the box: lane KBL's helper (kbl_box.py on kml_box.py, the same commands) with this lane's files, pins and arms. New here:

    kbg_box.py door         also refuses a host whose core is too fast, and another Python than the one that the reading belongs to
    kbg_box.py tripwire     also refuses packages whose defaults are not the ones to be tested, or do not take on this card
    kbg_box.py arm TAG      writes down what the training process is given, then becomes it"""
import importlib
import json
import os
import sys
from pathlib import Path

import kbg_reduce as red

kbl = red.own_copy("kbl_box")
kml = kbl.kml
FAM, PLAN = "qwen3kbg", Path("bench/kbg") / red.PLAN
FILES = {"bench/kbg/kbg_run.sh": None, "bench/kbg/kbg_box.py": None, "bench/kbg/kbg_hook.py": None, "bench/kbg/kbg_reduce.py": None, str(PLAN): None,      # this lane's own
         # lane KBL's, at the bytes of its second box, and through its list lane KML's and the shared ones
         "bench/kbl/kbl_box.py": "0db16489c9f657b7804a940708336761b74bd0253b1f5898f6f604c4a433880b",
         "bench/kbl/kbl_hook.py": "1e51fe6228e46bda8bf6a3e6689f21c5d0d3ed7714a6c41758a9eac5807b8fbb",
         "bench/kbl/kbl_reduce.py": "7be04a1453c648518edabf102f147a7246bf719c11df97cd4c0c605c887b2c61",
         "bench/kbl/kbl_layers.py": "1a5eec0c8ed6596a2ecf522f6393e0eb8586282e9b41c1bdd22c8191194b338f",
         "bench/kbl/kbl_layers.json": "50ea6963259716e9f715421e09964edfddcbb7019cc2d4050e034cef32a39d94",
         **{f: sha for f, sha in kbl.FILES.items() if not f.startswith("bench/kbl/")}}
Refused, DRAWS = kml.Refused, kml.DRAWS
_before = {name: getattr(kml, name) for name in ("stage", "check", "door", "draw", "gate", "tripwire")}


def decided():
    if red.OPEN:
        raise Refused(f"the plan is not finished: {', '.join(red.OPEN)} still open")


def stage(repo):
    decided()
    return _before["stage"](repo)


def check(*env):
    decided()
    return _before["check"](*env).replace("KBL", "KBG").replace("KML", "KBG")


def door(*where):
    said = _before["door"](*where)
    box = {**json.loads((DRAWS / "box.json").read_text(encoding="utf-8")), "python": list(sys.version_info[:3])}
    (DRAWS / "box.json").write_text(json.dumps(box, indent=1) + "\n", encoding="utf-8")
    if box["single_thread_mops"] > red.MOPS[1]:
        raise Refused(f"one CPU core reads {box['single_thread_mops']} Mops: the plan asks for a host of at most {red.MOPS[1]:g}", 18)
    if sys.version_info[:2] != red.PYTHON:
        raise Refused(f"Python {sys.version.split()[0]}: the plan's limit for one core was read under {red.PYTHON[0]}.{red.PYTHON[1]}", 18)
    return said


def defaults():
    """{what the packages do by themselves: whether they do}. The kit sets none of it, so another default would be found out only by a void draw."""
    import torch
    from experts4bit_qlora.engines import adamw8bit, kept_tensors, triton_prebind
    import nf4_grouped
    import nf4_qlora
    shim = importlib.import_module("_triton_shim")
    return {"the optimizer waits once a step": adamw8bit.AdamW8bit.one_wait is True, "bitsandbytes' own update can be called directly": adamw8bit._kernel("cuda") is not None,
            "a kept layer hooks its saved tensors one by one": kept_tensors.DIRECT is True and kept_tensors._trial() is True,
            "this is the card that the kernels' defaults know": bool(nf4_grouped._is_rtx_5090(torch.device("cuda"))),
            "a block is written once": nf4_qlora._ONE_WRITE_AUTO == "2" and {"1", "2", "auto"} <= set(nf4_qlora.ONE_WRITE_STATS),
            "a grouping is sent once": nf4_grouped._ONE_UPLOAD_AUTO is True and {"built", "found", "not_served", "backward", "auto"} <= set(nf4_grouped.ONE_UPLOAD_STATS),
            "both packages bind their launches under this Triton": triton_prebind._triton_version() in triton_prebind.SUPPORTED_TRITON and shim._triton_version() in shim.PREBIND_TRITON}


def tripwire():
    said = _before["tripwire"]()
    off = [what for what, on in defaults().items() if not on]
    if off:
        raise Refused(f"not so with the installed packages: {'; '.join(off)}", 9)
    return said + "; every default is there"


def draw(tag, work):
    argv, env = _before["draw"](tag, work)
    argv[argv.index("--prereg") + 1] = str(PLAN)
    return argv, {**env, "TC1_ARM_HOOK": "kbg_hook:make", "TC1_ARM_HOOK_SHA256": kml.sha256("kbg_hook.py")}


def gate(tag, work):
    argv, env = _before["gate"](tag, work)                 # it starts from ``draw`` above
    return argv, {**env, "TC1_ARM_HOOK": "kbg_hook:gate"}


#: what is written down of a process's environment: all that names a setting of either package, of a lane's hook, of PyTorch's allocator, or of cuBLAS
NAMED = ("E4B_", "NF4_", "GNF4_", "KBL_", "KBG_", "KML_WHOLE", "KML_G", "CUBLAS", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")


def write_down(tag):
    """Before the training process exists: what it is given, by name and value."""
    _, env = (gate if tag in red.GATES else draw)(tag, os.environ["KML_WORK"])
    given = {k: v for k, v in sorted({**os.environ, **env}.items()) if k.startswith(NAMED)}
    (DRAWS / f"start-{tag}.json").write_text(json.dumps({"environment": given, "python": list(sys.version_info[:3])}, indent=1) + "\n", encoding="utf-8")


for _name in ("red", "FAM", "PLAN", "FILES", "stage", "check", "door", "draw", "gate", "tripwire"):
    setattr(kml, _name, globals()[_name])
kml.KNOBS = (*kml.KNOBS, "KBG_", "NF4_")


def main(argv):
    if argv[0] == "arm":
        write_down(argv[1])
    return kml.main(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
