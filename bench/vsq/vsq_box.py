#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane VSQ on the box: lane KML's helper (kml_box.py: the door, the install, the check of what was installed, the model) with this lane's files and pins, and the items.

    vsq_box.py stage REPO | check | door | pip | tripwire | fetch SECONDS       as in kml_box.py
    vsq_box.py items FOLDER      the three files of the data set at their pinned bytes, and items.json from them, refused unless it is the frozen one (exit 29)
    vsq_box.py argv WORK         the command line of the run, one word a line: the pilot or the pairs, as TC1_FAMILIES says"""
import json
import os
import sys
from pathlib import Path

import kml_box as kml
import vsq_reduce as red

PLAN = Path("bench/vsq") / red.PLAN
FILES = {**{f"bench/vsq/{f}": None for f in ("vsq_run.sh", "vsq_box.py", "vsq_run.py", "vsq_data.py", "vsq_reduce.py", "vsq_select.py", "vsq_items.json", red.PLAN)},
         "bench/kml/kml_box.py": "3d4951f499ffa339ebe62b4e3078d55866874cfb18de08930aeb190f7e3be308",
         "bench/kml/kml_reduce.py": "8ac3ef04347ba3015e50a35bd0ecec76ce4a6cedbe2f527c79034223914c6a8b",
         **{f: kml.FILES[f] for f in ("bench/kml/kml_grad_gate.py", "bench/common/hf_fetch_watchdog.py", "bench/common/fetch_pace.py", "bench/common/host_facts.py")}}
Refused = kml.Refused
_kml = {name: getattr(kml, name) for name in ("stage", "check")}
red.ARM_FILE_SHA256 = "none"                             # kml_box's own line names it; this lane trains with the package's public call


def stage(repo):
    if red.undecided():
        raise Refused(f"the plan is not finished: {', '.join(red.undecided())} still open")
    if "DRAFT" in (Path(repo) / PLAN).read_text(encoding="utf-8"):
        raise Refused("the plan is still a draft")
    return _kml["stage"](repo)


def check(*env):
    what()
    return _kml["check"](*env).replace("KML", "VSQ")


def what(env=os.environ):
    """("pilot", []) or ("pairs", [seeds]), from the one word that the driver hands over: ``pilot``, ``pairs``, or ``pairs:25,26,27,28`` for one machine's share."""
    word, _, seeds = env.get("TC1_FAMILIES", "").partition(":")
    picked = [int(s) for s in seeds.split(",")] if seeds else []
    if word not in ("pilot", "pairs") or (word == "pilot" and seeds) or not set(picked) <= set(red.SEEDS) or len(set(picked)) != len(picked):
        raise Refused(f"TC1_FAMILIES={env.get('TC1_FAMILIES')!r} names no part of the plan")
    return word, picked


def items(folder):
    import vsq_select
    from huggingface_hub import hf_hub_download
    at = Path(folder)
    at.mkdir(parents=True, exist_ok=True)
    for name, want in red.ITEMS_SHA256.items():
        got = Path(hf_hub_download(red.ITEMS_REPO, name, repo_type="dataset", revision=red.ITEMS_REVISION, local_dir=at))
        if kml.sha256(got) != want:
            raise Refused(f"{name} is {kml.sha256(got)[:16]}, not the pinned {want[:16]}", 29)
    try:
        made = vsq_select.frozen(at)
    except red.Void as e:
        raise Refused(str(e), 29) from e
    (at / "items.json").write_text(json.dumps(made, ensure_ascii=False), encoding="utf-8")
    return "ITEMS " + ", ".join(f"{len(v)} {k}" for k, v in made.items())


def argv(work, env=os.environ):
    word, seeds = what(env)
    deadline = env.get("TC1_DEADLINE_EPOCH", "")
    if not deadline.isdigit():
        raise Refused("no deadline")
    return ["vsq_run.py", word, "--items", f"{work}/items/items.json", "--out", "run", "--scratch", f"{work}/adapters", "--model", kml.MODEL, "--revision", kml.REVISION,
            "--deadline", deadline, *(["--seeds", *map(str, seeds)] if seeds else [])]


for _name in ("red", "PLAN", "FILES", "stage", "check"):
    setattr(kml, _name, globals()[_name])
kml.KNOBS = (*kml.KNOBS, "NF4_", "VSQ_")


def main(args):
    own = {"items": lambda: items(args[1]), "argv": lambda: "\n".join(argv(args[1]))}
    if args[0] not in own:
        return kml.main(args)
    try:
        print(own[args[0]]())
        return 0
    except Refused as e:
        print(f"REFUSED: {e}")
        return e.code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
