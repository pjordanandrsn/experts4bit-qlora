#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBL on the box: lane KML's helper (kml_box.py, the same commands and the same box) with this lane's files, pins and arms. New here: the
package that was installed has to give the registered table of layers by length (``tripwire``), and the training process gets this lane's hooks."""
import sys
from pathlib import Path

import kbl_reduce as red

kml = red.own_copy("kml_box")
FAM, PLAN = "qwen3kbl", Path("bench/kbl/KBL-PREREG.md")
FILES = {"bench/kbl/kbl_run.sh": None, "bench/kbl/kbl_box.py": None, "bench/kbl/kbl_hook.py": None, "bench/kbl/kbl_reduce.py": None,
         "bench/kbl/kbl_layers.py": None, "bench/kbl/kbl_layers.json": None, "bench/kbl/KBL-PREREG.md": None,      # this lane's own
         # lane KML's, at the bytes it registered and ran
         "bench/kml/kml_box.py": "3d4951f499ffa339ebe62b4e3078d55866874cfb18de08930aeb190f7e3be308",
         "bench/kml/kml_hook.py": "8954aa0781c1460d64fb5b58767a7ff0c15455467cbf92391af15b6ccd6a6862",
         "bench/kml/kml_reduce.py": "8ac3ef04347ba3015e50a35bd0ecec76ce4a6cedbe2f527c79034223914c6a8b",
         **{f: sha for f, sha in kml.FILES.items() if not f.startswith("bench/kml/") or f.endswith("kml_grad_gate.py")}}
BY_THE_DRIVER = kml.BY_THE_DRIVER
_kml = {name: getattr(kml, name) for name in ("check", "draw", "gate", "tripwire")}


def check(*env):
    return _kml["check"](*env).replace("KML", "KBL")


def draw(tag, work):
    argv, env = _kml["draw"](tag, work)
    argv[argv.index("--prereg") + 1] = str(PLAN)
    return argv, {**env, "TC1_ARM_HOOK": "kbl_hook:make", "TC1_ARM_HOOK_SHA256": kml.sha256("kbl_hook.py")}


def gate(tag, work):
    argv, env = _kml["gate"](tag, work)                    # it starts from ``draw`` above
    return argv, {**env, "TC1_ARM_HOOK": "kbl_hook:gate"}


def config():
    """The model's configuration alone, a few kB: the weights are fetched only if the table is right."""
    from huggingface_hub import hf_hub_download
    return str(Path(hf_hub_download(kml.MODEL, "config.json", revision=kml.REVISION)).parent)


def tripwire():
    said = _kml["tripwire"]()
    import kbl_layers
    got = kbl_layers.table(config(), up_to=red.TABLE["up_to"])
    if got != red.TABLE:
        raise kml.Refused("the installed package keeps other numbers of layers by length than the plan registers", 9)
    return said + "; the table of layers by length is the plan's"


for _name in ("red", "FAM", "PLAN", "FILES", "check", "draw", "gate", "tripwire"):
    setattr(kml, _name, globals()[_name])
kml.KNOBS = (*kml.KNOBS, "KBL_")
main, stage, Refused = kml.main, kml.stage, kml.Refused

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
