#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Kit KBH on the box: lane KBL's helper (kbl_box.py on kml_box.py, the same commands) with this kit's files, pins and arms. New here:

    kbh_box.py door          also refuses a host whose core is too fast for the question, and names the group of cores for the arm that is bound; where
                             there is none, that arm is not run
    kbh_box.py card-tests    the kernel edits' own tests, with those that need a card, from its repository at the pinned commit, before the model is fetched
    kbh_box.py arm TAG       binds itself first where the arm says so, reads one core's speed there, then becomes the training process
    kbh_box.py after TAG     says no step time of an arm that has none
    kbh_box.py sha FILE      the digest of a file"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import kbh_host as host
import kbh_reduce as red

kbl = red.own_copy("kbl_box")
kml = kbl.kml
FAM, PLAN = "qwen3kbh", Path("bench/kbh") / red.PLAN
FILES = {"bench/kbh/kbh_run.sh": None, "bench/kbh/kbh_box.py": None, "bench/kbh/kbh_hook.py": None, "bench/kbh/kbh_reduce.py": None, "bench/kbh/kbh_host.py": None, "bench/kbh/kbh_pair.py": None,
         "bench/kbh/gnf4_card_check_two.sh": "25fad22d9a0ab2e3ce8fe09ce826f3fcd3ca8cc578c78c1585fc09f65446f86e",      # the guest, by the kernels' owner
         str(PLAN): None,                                  # this kit's own
         # lane KBL's, at the bytes of its second box, and through its list lane KML's and the shared ones
         "bench/kbl/kbl_box.py": "0db16489c9f657b7804a940708336761b74bd0253b1f5898f6f604c4a433880b", "bench/kbl/kbl_hook.py": "1e51fe6228e46bda8bf6a3e6689f21c5d0d3ed7714a6c41758a9eac5807b8fbb", "bench/kbl/kbl_reduce.py": "7be04a1453c648518edabf102f147a7246bf719c11df97cd4c0c605c887b2c61",
         "bench/kbl/kbl_layers.py": "1a5eec0c8ed6596a2ecf522f6393e0eb8586282e9b41c1bdd22c8191194b338f", "bench/kbl/kbl_layers.json": "50ea6963259716e9f715421e09964edfddcbb7019cc2d4050e034cef32a39d94",
         **{f: sha for f, sha in kbl.FILES.items() if not f.startswith("bench/kbl/")}}
BY_THE_DRIVER, Refused, DRAWS = kml.BY_THE_DRIVER, kml.Refused, kml.DRAWS
KERNEL_REPO, CARD_TESTS = "https://github.com/pjordanandrsn/grouped-nf4-gemm.git", ("kernel/test_one_write.py", "kernel/test_one_upload.py")
ON_A_CARD = 7                                         # of their tests and this kit's (kbh_pair.py) are called so, and six of those skip without one
_before = {name: getattr(kml, name) for name in ("stage", "check", "door", "draw", "gate", "tripwire", "after", "requirements")}


def finished():
    if red.unfinished():
        raise Refused(f"the kit is not finished: no commit yet for {', '.join(red.unfinished())}")


def stage(repo):
    finished()
    return _before["stage"](repo)


def check(*env):
    finished()
    return _before["check"](*env).replace("KBL", "KBH").replace("KML", "KBH")


def door(*where):
    said = _before["door"](*where)
    box = json.loads((DRAWS / "box.json").read_text(encoding="utf-8"))
    root = where[0] if where else Path("/")
    group = host.choose(kml._smi("pci.bus_id")[0], host.may_use(), root)
    box["complex"] = group
    (DRAWS / "box.json").write_text(json.dumps(box, indent=1) + "\n", encoding="utf-8")
    if box["single_thread_mops"] > red.MOST_MOPS:
        raise Refused(f"one CPU core reads {box['single_thread_mops']} Mops: the question is about a host of at most {red.MOST_MOPS:g}", 18)
    return f"{said} GROUP {json.dumps(group)}"


def requirements():
    return [*_before["requirements"](), "pytest"]          # for the card tests


def tripwire():
    import importlib

    from experts4bit_qlora.engines import adamw8bit
    said = _before["tripwire"]()
    for name, x in red.EDITS.items():
        if name == "optimizer":
            continue
        try:
            stats = getattr(importlib.import_module(x["counts"][0]), x["counts"][1])
        except (ImportError, AttributeError) as e:
            raise Refused(f"the installed packages have no switch {name}: {e}", 9) from e
        if not {*x["new"]} <= {str(k) for k in stats}:
            raise Refused(f"switch {name} counts {sorted(map(str, stats))}, not {', '.join(x['new'])}", 9)
    importlib.import_module("kbh_hook").passed_by()        # raises where a count is missing
    if adamw8bit._kernel("cuda") is None:
        raise Refused("this bitsandbytes has no 8-bit update that the optimizer's edit can call itself: only its waits would go", 9)
    return said + "; every switch is there"


def card_tests(folder="kernels"):
    def run(*argv, **more):
        p = subprocess.run(argv, capture_output=True, text=True, **more)
        print(p.stdout[-3000:], p.stderr[-3000:])
        return p
    for argv in (["init", "-q", folder], ["-C", folder, "fetch", "-q", "--depth", "1", KERNEL_REPO, red.GNF4_SHA], ["-C", folder, "checkout", "-q", "FETCH_HEAD"]):
        if run("git", *argv).returncode:
            raise Refused(f"the kernels' repository does not come at {red.GNF4_SHA[:12]}", 9)
    pair = "kernel/test_kbh_pair.py"
    shutil.copy("kbh_pair.py", Path(folder) / pair)
    p = run(sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider", pair, *CARD_TESTS, cwd=folder)
    last, n = (p.stdout.strip().splitlines() or ["nothing"])[-1], len(re.findall(r"^\S+::test_on_a_card\S* PASSED", p.stdout, re.M))
    if p.returncode or n != ON_A_CARD:
        raise Refused(f"the kernel edits' tests: {last}; {n} of the {ON_A_CARD} on a card passed", 9)
    return f"CARD TESTS {last.strip('= ')}, {n} of them on a card, at {red.GNF4_SHA[:12]}"


# -- one draw --------------------------------------------------------------------------------------------------------------------------------------
def chosen():
    f = DRAWS / "arm-A.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def group():
    return json.loads((DRAWS / "box.json").read_text(encoding="utf-8"))["complex"]


def draw(tag, work):
    argv, env = _before["draw"]("F-1", work)
    argv[argv.index("--tag") + 1], argv[argv.index("--prereg") + 1] = tag, str(PLAN)
    env.update({"TC1_ARM_HOOK": "kbh_hook:make", "TC1_ARM_HOOK_SHA256": kml.sha256("kbh_hook.py"), "KML_WHERE": str((DRAWS / f"where-{tag}.json").resolve()),
                **red.switches(tag, chosen())})
    if "bound" in red.parts(tag, chosen()):
        env["OMP_NUM_THREADS"] = str(group()["cores"])     # as many as it has cores there; the other arms have the machine's number, as in lane KBL
    return argv, env


def gate(tag, work):
    argv, env = _before["gate"](tag, work)                 # it starts from ``draw`` above
    threads = _before["draw"]("F-1", work)[1]["OMP_NUM_THREADS"]      # the checks are never bound
    return argv, {**env, "OMP_NUM_THREADS": threads, "TC1_ARM_HOOK": "kbh_hook:gate", **red.switches(tag)}


def bind(tag):
    """Where this process runs, and with it all that it becomes and starts. Written down before the training process exists."""
    import host_facts
    memory = "as it was"
    if "bound" in red.parts(tag, chosen()):
        g = group()
        os.sched_setaffinity(0, host.cpulist(g["cpus"]))
        memory = host.bind_memory(g["node"], g["nodes"])
    doc = {"cpus": host.shown(host.may_use()), "memory": memory, "single_thread_mops": host_facts.cpu_loop_mops()}
    (DRAWS / f"start-{tag}.json").write_text(json.dumps(doc) + "\n", encoding="utf-8")


def after(tag):
    said = _before["after"](tag)
    return re.sub(r", [\d.]+ s a step", "", said) if red.arm_of(tag) in ("X", "P") else said


for _name in ("red", "FAM", "PLAN", "FILES", "stage", "check", "door", "draw", "gate", "tripwire", "after", "requirements"):
    setattr(kml, _name, globals()[_name])
kml.KNOBS = (*kml.KNOBS, "KBH_")


def main(argv):
    if argv[0] == "sha":
        print(kml.sha256(argv[1]))
        return 0
    if argv[0] == "arm":
        bind(argv[1])
    if argv[0] == "card-tests":
        try:
            print(card_tests())
        except Refused as e:
            print(f"REFUSED: {e}")
            return e.code
        return 0
    return kml.main(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
