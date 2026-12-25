#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KRM on the box: lane KBR's helper (kbr_box.py, the same commands) with this lane's files, pins and settings. A check or draw is named SETTING/TAG here; it
runs as TAG in that setting's own folder of draws/, and what lane KBR's files ask and write is then that folder's."""
import shutil
import sys
from pathlib import Path

import krm_reduce as red

kbr = red.kbr.own_copy("kbr_box")
kbl, kml = kbr.kbl, kbr.kml
PLAN, DRAWS, Refused = Path("bench/krm") / red.PLAN, Path("draws"), kml.Refused
FILES = {**{f"bench/krm/{f}": None for f in ("krm_run.sh", "krm_box.py", "krm_hook.py", "krm_reduce.py", "krm_layers.py", "krm_layers.json", red.PLAN)},
         # lane KBR's, at the bytes it registered and ran, and through its list the older ones
         "bench/kbr/kbr_box.py": "460b7be1f61ce5c2f6e9e75e400d063a72f2d49e73a6a6cca548209193f84e18",
         "bench/kbr/kbr_hook.py": "3b920a253feb0afb48e7100ad41230adb8880be28cad996458e1713ae7119420",
         "bench/kbr/kbr_reduce.py": "9c3fd3afdf2563ec76aed43613d02b2959e6fd24bcb3c40f4d8c7486539a3590",
         "bench/kbr/kbr_pair.py": "454b5fb4df7bb5a36720d08259a25a4cbd7ab1adf57a69f96a9f0792166aca6e",
         **{f: sha for f, sha in kbr.FILES.items() if not f.startswith("bench/kbr/")}}
_before = kbr._before                                 # what a rehearsal reaches into
_kbr = {name: getattr(kbr, name) for name in ("stage", "check", "door", "draw", "gate", "tripwire")}


def decided():
    if red.OPEN:
        raise Refused(f"the plan is not finished: {', '.join(red.OPEN)} still open")


def stage(repo):
    decided()
    return _kbr["stage"](repo)


def check(*env):
    decided()
    return _kbr["check"](*env).replace("KBR", "KRM")


def door(*where):
    said = _kbr["door"](*where)
    for setting in red.SETTINGS:                           # each folder has the host beside its draws
        (DRAWS / setting).mkdir(exist_ok=True)
        shutil.copy(DRAWS / "box.json", DRAWS / setting)
    return said


def tripwire():
    said = _kbr["tripwire"]()
    import krm_layers
    if krm_layers.tables(kbl.config()) != red.TABLES:
        raise Refused("the installed package keeps other numbers of layers by length than the plan registers", 9)
    return said + "; so are those of the other limits"


def _ours(argv, env, hook):
    argv[argv.index("--prereg") + 1] = str(PLAN)
    return argv, {**env, "TC1_ARM_HOOK": f"krm_hook:{hook}", "TC1_ARM_HOOK_SHA256": kml.sha256("krm_hook.py")}


def draw(tag, work):
    return _ours(*_kbr["draw"](tag, work), "make")


def gate(tag, work):
    return _ours(*_kbr["gate"](tag, work), "gate")


for _name in ("PLAN", "FILES", "stage", "check", "door", "draw", "gate", "tripwire"):
    setattr(kml, _name, globals()[_name])
kml.KNOBS = (*kml.KNOBS, "KRM_")


def share():
    """The two checks of D are the reference of every setting."""
    for setting in red.SETTINGS:
        for f in red.OF_D:
            if setting != "now" and (DRAWS / "now" / f).exists():
                shutil.copy(DRAWS / "now" / f, DRAWS / setting)


def main(argv):
    if argv[0] not in ("arm", "after"):
        return kbr.main(argv)
    setting, tag = red.split(argv[1])
    kbr.DRAWS = kml.DRAWS = DRAWS / setting
    print(f"{setting}: ", end="", flush=True)
    with red.at(setting):
        code = kbr.main([argv[0], tag])
    share()
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
