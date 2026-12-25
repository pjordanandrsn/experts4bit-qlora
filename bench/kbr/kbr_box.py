#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBR on the box: lane KBL's helper (kbl_box.py on kml_box.py, the same commands) with this lane's files, pins and arms. New here:

    kbr_box.py door         also refuses a host whose core is too fast, and another Python than the one that the reading belongs to
    kbr_box.py tripwire     also refuses packages whose defaults are not the ones to be tested, or do not take on this card
    kbr_box.py card-tests   the kernels' own tests of their two defaults, with those that need a card, from their repository at the pinned commit
    kbr_box.py arm TAG      writes down what the training process is given, then becomes it"""
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import kbr_reduce as red

kbl = red.own_copy("kbl_box")
kml = kbl.kml
FAM, PLAN = "qwen3kbr", Path("bench/kbr") / red.PLAN
FILES = {"bench/kbr/kbr_run.sh": None, "bench/kbr/kbr_box.py": None, "bench/kbr/kbr_hook.py": None, "bench/kbr/kbr_reduce.py": None,
         "bench/kbr/kbr_pair.py": None, str(PLAN): None,      # this lane's own
         # lane KBL's, at the bytes of its second box, and through its list lane KML's and the shared ones
         "bench/kbl/kbl_box.py": "0db16489c9f657b7804a940708336761b74bd0253b1f5898f6f604c4a433880b",
         "bench/kbl/kbl_hook.py": "1e51fe6228e46bda8bf6a3e6689f21c5d0d3ed7714a6c41758a9eac5807b8fbb",
         "bench/kbl/kbl_reduce.py": "7be04a1453c648518edabf102f147a7246bf719c11df97cd4c0c605c887b2c61",
         "bench/kbl/kbl_layers.py": "1a5eec0c8ed6596a2ecf522f6393e0eb8586282e9b41c1bdd22c8191194b338f",
         "bench/kbl/kbl_layers.json": "50ea6963259716e9f715421e09964edfddcbb7019cc2d4050e034cef32a39d94",
         **{f: sha for f, sha in kbl.FILES.items() if not f.startswith("bench/kbl/")}}
Refused, DRAWS = kml.Refused, kml.DRAWS
KERNEL_REPO, CARD_TESTS = "https://github.com/pjordanandrsn/grouped-nf4-gemm.git", ("kernel/test_one_write.py", "kernel/test_one_upload.py")
ON_A_CARD = 10                                        # of their tests and of kbr_pair.py are called so. One of them runs without a card too
_before = {name: getattr(kml, name) for name in ("stage", "check", "door", "draw", "gate", "tripwire", "requirements", "hold_against_c")}


def decided():
    if red.OPEN:
        raise Refused(f"the plan is not finished: {', '.join(red.OPEN)} still open")


def stage(repo):
    decided()
    return _before["stage"](repo)


def check(*env):
    decided()
    return _before["check"](*env).replace("KBL", "KBR").replace("KML", "KBR")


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


def requirements():
    return [*_before["requirements"](), "pytest"]          # for the card tests


def card_tests():
    folder = Path(os.environ["KML_WORK"]) / "kernels"

    def run(*argv, **more):
        p = subprocess.run([str(x) for x in argv], capture_output=True, text=True, **more)
        print(p.stdout[-6000:], p.stderr[-3000:])
        return p
    for argv in (["init", "-q", folder], ["-C", folder, "fetch", "-q", "--depth", "1", KERNEL_REPO, red.GNF4_SHA], ["-C", folder, "checkout", "-q", "FETCH_HEAD"]):
        if run("git", *argv).returncode:
            raise Refused(f"the kernels' repository does not come at {red.GNF4_SHA[:12]}", 9)
    pair = "kernel/test_kbr_pair.py"
    shutil.copy("kbr_pair.py", folder / pair)
    p = run(sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider", pair, *CARD_TESTS, cwd=folder)
    last, n = (p.stdout.strip().splitlines() or ["nothing"])[-1], len(re.findall(r"^\S+::test_on_an?_\S* PASSED", p.stdout, re.M))
    if p.returncode or n != ON_A_CARD:
        raise Refused(f"the kernels' tests: {last}; {n} of the {ON_A_CARD} on a card passed", 9)
    return f"CARD TESTS {last.strip('= ')}, {n} of them on a card, at {red.GNF4_SHA[:12]}"


def draw(tag, work):
    argv, env = _before["draw"](tag, work)
    argv[argv.index("--prereg") + 1] = str(PLAN)
    return argv, {**env, "TC1_ARM_HOOK": "kbr_hook:make", "TC1_ARM_HOOK_SHA256": kml.sha256("kbr_hook.py")}


def gate(tag, work):
    argv, env = _before["gate"](tag, work)                 # it starts from ``draw`` above
    return argv, {**env, "TC1_ARM_HOOK": "kbr_hook:gate"}


def hold_against_c(tag, work):
    """With what the backward made again, since more than the plan's places name is no refusal."""
    said = _before["hold_against_c"](tag, work)
    made = red.gradients(DRAWS)[red.arm_of(tag)].get("made_in_the_backward", {}).get(tag)
    return f"{said}; made again in the backward: {made['tensors']}, named {made['named']}" if made else said


#: what is written down of a process's environment: all that names a setting of either package, of a lane's hook, of PyTorch's allocator, or of cuBLAS
NAMED = ("E4B_", "NF4_", "GNF4_", "KBL_", "KBR_", "KML_WHOLE", "KML_G", "CUBLAS", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")


def write_down(tag):
    """Before the training process exists: what it is given, by name and value."""
    _, env = (gate if tag in red.GATES else draw)(tag, os.environ["KML_WORK"])
    given = {k: v for k, v in sorted({**os.environ, **env}.items()) if k.startswith(NAMED)}
    (DRAWS / f"start-{tag}.json").write_text(json.dumps({"environment": given, "python": list(sys.version_info[:3])}, indent=1) + "\n", encoding="utf-8")


for _name in ("red", "FAM", "PLAN", "FILES", "stage", "check", "door", "draw", "gate", "tripwire", "requirements", "hold_against_c"):
    setattr(kml, _name, globals()[_name])
kml.KNOBS = (*kml.KNOBS, "KBR_", "NF4_")


def main(argv):
    if argv[0] == "arm":
        write_down(argv[1])
    if argv[0] == "card-tests":
        try:
            print(card_tests())
            return 0
        except Refused as e:
            print(f"REFUSED: {e}")
            return e.code
    return kml.main(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
