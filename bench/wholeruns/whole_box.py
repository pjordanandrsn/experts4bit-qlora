# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The whole runs on one machine with one card (bench/fullpass/WHOLERUNS-PREREG.md).

    python3 whole_box.py race --plan race.json --order e4b,unsloth,axolotl --seed 1 --work FOLDER       one box of the race. This is the one command
    python3 whole_box.py dev e4b|unsloth|axolotl --work FOLDER                                            a development box: trials, trainings, scores

It starts from a clean machine: every environment, download and cache lies in FOLDER, and each side gets an empty home of its own. Everything is
written to FOLDER/receipts as soon as it is known. Exit codes: 0 done, 10 the machine is refused before it counts, 1 stopped later. Standard library only."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "bench" / "fullpass")]

import fullpass_files  # noqa: E402
import whole_clock as C  # noqa: E402
import whole_sides as W  # noqa: E402

DATA = ("Team-ACE/ToolACE", "6bda777c88d21e5a204703c1ee45597a8fa4f734")
CARD, DISK, NET = "RTX 5090", 300e9, W.GBIT                # the machine's floors, with fullpass_files.py's for memory
PROBE = f"https://huggingface.co/{W.MODEL['e4b']}/resolve/main/model-00001-of-00016.safetensors"
SEED = 1                                                   # of every training on a development box
STEP_S = {"install": 1800, "load": 3600, "trial": 1800, "check": 1500, "train": 5400, "score": 2400}                     # when a step that the race does not time is stopped
REFUSED, STOPPED = 10, 1


class Refusal(Exception):
    pass


class Stop(Exception):
    pass


# ---- the machine -------------------------------------------------------------------------------------------------------------
def speed(url=PROBE, seconds=10.0, connections=8, part=2 ** 28):
    """Bytes a second from the model's own server, over several connections."""
    got, end = [0] * connections, time.monotonic() + seconds

    def pull(i):
        ask = urllib.request.Request(url, headers={"Range": f"bytes={i * part}-{(i + 1) * part - 1}"})
        with urllib.request.urlopen(ask, timeout=30) as r:
            while time.monotonic() < end and (chunk := r.read(1 << 20)):
                got[i] += len(chunk)
    began, threads = time.monotonic(), [threading.Thread(target=pull, args=(i,), daemon=True) for i in range(connections)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(seconds + 30)
    return sum(got) / (time.monotonic() - began)


def card():
    try:
        said = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit", "--format=csv,noheader"], capture_output=True, text=True)
    except OSError:                                        # no driver here
        return []
    return said.stdout.strip().splitlines()


def floors(work, *, any_card=False):
    """What the machine shows before it counts. Raises Refusal with what is missing."""
    memory, disk, cards = fullpass_files.memory(), shutil.disk_usage(work).free, card()
    net = speed()
    seen = {"memory": memory, "disk_free": disk, "net_bytes_s": net, "cards": cards}
    low = [*([] if memory["holds"] else ["memory"]), *([] if disk >= DISK else ["disk"]), *([] if net >= NET else ["network"]), *([] if len(cards) == 1 and (any_card or CARD in cards[0]) else ["card"])]
    if low:
        raise Refusal(f"too little for this plan: {', '.join(low)} ({json.dumps(seen)})")
    return seen


# ---- the box ---------------------------------------------------------------------------------------------------------------------
class Box:
    def __init__(self, work, *, versions, net, until, kit=ROOT):
        self.work, self.versions, self.net, self.until, self.kit = Path(work), versions, net, until, Path(kit)
        self.receipts, self.data, self.models, self.n = self.work / "receipts", self.work / "data", {}, 0
        self.receipts.mkdir(parents=True, exist_ok=True)

    def write(self, name, doc):
        new = self.receipts / f"{name}.json.new"
        new.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        new.replace(self.receipts / f"{name}.json")

    def step(self, name, argv, env, what, cwd=None):
        """One command that no race times. Raises Stop if it fails."""
        got = C.watched(argv, env=env, cwd=cwd or self.work, log=self.receipts / f"{name}.txt", deadline=min(time.monotonic() + STEP_S[what], self.until))
        if got["rc"] or got["at_limit"]:
            raise Stop(f"{name}: {'time limit' if got['at_limit'] else 'exit code ' + str(got['rc'])}")
        return got

    def install(self, side, folder):
        """The side's own install command in an empty home. (environment folder, the home's variables, seconds without the download, bytes)."""
        env, venv = C.fresh(folder), Path(folder) / "env"
        began = time.monotonic()
        for line in W.install(side, venv, self.versions[side]):
            self.step(f"install-{Path(folder).name}", line, env, "install", cwd=folder)
        ended = time.monotonic()
        time.sleep(2 * self.net.every)
        got, busy = self.net.between(began, ended)
        return {"env": venv, "vars": env, "seconds": ended - began - busy, "bytes": got}

    def prepare(self):
        """The kit's own environment, e4b's by its install command, and the frozen rows. Before any clock."""
        self.kit_env = self.install("e4b", self.work / "kit")
        py, vars = f"{self.kit_env['env']}/bin/python", self.kit_env["vars"]
        os.environ["PATH"] = f"{self.work}/bin:{os.environ['PATH']}"                                           # uv, which two of the install commands begin with
        self.step("uv", f"{py} -m pip install uv && mkdir -p {self.work}/bin && ln -sf {self.kit_env['env']}/bin/uv {self.work}/bin/uv", vars, "install")
        get = "import sys; from huggingface_hub import hf_hub_download as g; g(sys.argv[1], 'data.json', repo_type='dataset', revision=sys.argv[2], local_dir=sys.argv[3]); " \
              "[g(sys.argv[4], f, local_dir=sys.argv[3]) for f in ('tokenizer.json', 'tokenizer_config.json', 'config.json')]"
        self.step("data", [py, "-c", get, *DATA, str(self.data), W.MODEL["e4b"]], vars, "load")
        self.step("rows", [py, f"{self.kit}/bench/wholeruns/whole_rows.py", str(self.data), str(self.data), "--out", str(self.data)], vars, "load")

    def rows(self, n):
        return self.data / f"rows-{n}.jsonl"

    # ---- scores -----------------------------------------------------------------------------------------------------------
    def score(self, name, what, part, run=None, side=None):
        """One process of whole_score.py, in the kit's environment or in the side's own."""
        where, out = side or self.kit_env, self.receipts / f"score-{name}.json"
        argv = [f"{where['env']}/bin/python", f"{self.kit}/bench/wholeruns/whole_score.py", what, "--part", part, "--items", str(self.data / "items.json"), "--tokenizer", str(self.data), "--out", str(out)]
        self.step(f"score-{name}", argv + (["--run", str(run)] if run else []), C.inside(where["env"], {**where["vars"], **({} if side else self.hub)}), "score")
        got = json.loads(out.read_text(encoding="utf-8"))
        self.released(name, got)
        return got

    @staticmethod
    def released(name, got):
        """What a user installs is measured, and never the source that lies beside this program."""
        if (got.get("e4b") or {}).get("of_the_kit"):
            raise Stop(f"{name}: e4b came from the kit's checkout and not from its release")

    @property
    def hub(self):
        """Where the 4-bit base's files already are, so that the kit does not download them once more."""
        name = "hub/models--" + W.MODEL["e4b"].replace("/", "--") + "/snapshots"
        homes = [self.work / f / "home/.cache/huggingface" for f in ("e4b", "unsloth", "kit")]
        return {"HF_HOME": str(next((h for h in homes if (h / name).is_dir()), homes[-1]))}

    def snapshots(self, home):
        """Which commit of which model was downloaded there. The sides' own commands name none, so the receipt says it."""
        found = Path(home).glob("hub/models--*/snapshots/*")
        return sorted(f"{d.parent.parent.name.removeprefix('models--').replace('--', '/')}@{d.name}" for d in found)

    def scored(self, run, base, part, side):
        """The score of a finished run: by the common program where its base is that program's, otherwise by its own library."""
        what = "common" if (run.get("facts") or {}).get("common") and run["facts"].get("base", {}).get("digest") == base["base"]["digest"] else "own"
        path = self.receipts / f"run-{run['name']}.json"
        try:
            got = self.score(run["name"], what, part, run=path, side=None if what == "common" else side)
            return {"how": what, "loss": got["loss"]["loss"], "right": got["right"]}
        except Stop as e:
            return {"how": what, "loss": None, "right": None, "why": str(e)}

    def finish(self, run, name, folder):
        """A run's receipt, with what its own script said of it."""
        facts = Path(folder) / "facts.json"
        run = {**run, "name": name, "folder": str(folder), "facts": json.loads(facts.read_text(encoding="utf-8")) if facts.is_file() else None}
        self.write(f"run-{name}", run)
        return run


# ---- a development box ---------------------------------------------------------------------------------------------------------
def dev(box, side):
    """The trials, the trainings and their scores (the plan's points 1 to 3). Returns what ``whole_read.py decide`` reads."""
    box.prepare()
    own = box.install(side, box.work / side)
    doc = {"side": side, "version": box.versions[side], "install_s": own["seconds"], "install_bytes": own["bytes"], "trials": [], "runs": [], "notes": [], "model_bytes": box.models}

    def go(name, who, where, settings, n, limit):
        """One training with an empty home of its own, on files that are already here."""
        hub = box.hub["HF_HOME"] if where is box.kit_env else str(Path(where["vars"]["HOME"]) / ".cache/huggingface")
        folder, model = box.work / "runs" / name, f"{W.model_of(who, settings)} for {Path(where['env']).parent.name}"
        if model not in box.models:
            began = time.monotonic()
            box.step(f"load-{name}", W.fetch(who, settings, env=where["env"], kit=box.kit, rows=box.rows(W.TRIAL), out=box.work / "load"), C.inside(where["env"], {**where["vars"], "HF_HOME": hub}), "load")
            time.sleep(2 * box.net.every)
            box.models[model] = box.net.between(began, time.monotonic())[0]
        env = {**C.fresh(folder), "HF_HOME": hub}
        run = C.train(who, settings, env_folder=where["env"], env=env, kit=box.kit, rows=box.rows(n), examples=n, seed=SEED, out=folder / "run",
                      deadline=min(time.monotonic() + limit, box.until))
        run = box.finish(C.relative(run), name, folder / "run")
        ran = run["stop"] is None and run["updates"] >= 4
        run["predicted_s"] = W.predicted(box.models[model], where["seconds"], where["bytes"], run, W.EXAMPLES if n == W.TRIAL else n) if ran else None
        return run

    def attempt(*a):
        """A setting that cannot even be loaded has lost, like one that stops later."""
        try:
            return go(*a)
        except Stop as e:
            doc["notes"].append(str(e))
            return {"predicted_s": None, "stop": str(e), "seconds": None}
    while True:
        kept, settings, notes = W.replay(side, doc["trials"])
        if settings is None:
            break
        run = attempt(f"trial-{len(doc['trials']) + 1}", side, own, settings, W.TRIAL, STEP_S["trial"])
        doc["trials"].append({"settings": settings, "predicted_s": run["predicted_s"], "seconds": run["seconds"], "stop": run["stop"], "facts": run.get("facts")})
        box.write(f"dev-{side}", doc)
    doc["notes"] += notes
    if kept is None:
        raise Stop(f"no setting of {side} ran")
    settings = kept["settings"]
    if side == "e4b" and settings != W.START["e4b"]:
        argv = [f"{own['env']}/bin/python", f"{box.kit}/bench/wholeruns/whole_train.py", "e4b", "--check", "--rows", str(box.rows(W.EXAMPLES)), "--settings", json.dumps(settings), "--out", str(box.work / "check")]
        try:
            box.step("check", argv, C.inside(own["env"], {**own["vars"], "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}), "check")
            box.released("check", json.loads((box.work / "check/gradients.json").read_text(encoding="utf-8")))
            doc["gradients"] = "hold"
        except Stop as e:
            doc["gradients"], settings = str(e), W.START["e4b"]
            doc["notes"].append("the chosen settings did not pass the gradient check, so the documented start is used")
    todo = [(n, settings) for n in (W.EXAMPLES, W.SHORT)]
    for n, s in todo:
        name = f"{n}{'-unpacked' if s.get('packing') is False else ''}"
        run = attempt(name, side, own, s, n, STEP_S["train"])
        doc["runs"].append({"examples": n, "settings": s, "name": name, "predicted_s": run["predicted_s"], "seconds": run["seconds"], "stop": run["stop"], "updates": run.get("updates"), "facts": run.get("facts"), "loss": None, "right": None})
        box.write(f"dev-{side}", doc)
        if n == W.EXAMPLES and s.get("packing", False) is not False and run.get("updates") and W.packs_less(run["updates"]):
            todo += [(m, {**s, "packing": False}) for m in (W.EXAMPLES, W.SHORT)]
    base = box.score("untrained", "untrained", "development")
    doc["base"] = {"digest": base["base"]["digest"], "loss": base["loss"]["loss"], "right": base["right"]}
    for r in doc["runs"]:
        if r["stop"] is None:
            r.update(box.scored(json.loads((box.receipts / f"run-{r['name']}.json").read_text(encoding="utf-8")), base, "development", own))
        box.write(f"dev-{side}", doc)
    doc["snapshots"] = box.snapshots(Path(own["vars"]["HOME"]) / ".cache/huggingface")
    box.write(f"dev-{side}", doc)
    # last, so that a fault here loses no score: how fast this machine is, by the run that all three boxes have
    starts = [t["seconds"] for t in doc["trials"][:2] if side == "e4b" and t["settings"] == W.START["e4b"] and t["predicted_s"]]
    if not starts:
        pace = go("pace", "e4b", box.kit_env, W.START["e4b"], W.TRIAL, STEP_S["trial"])
        if pace["predicted_s"] is None:
            raise Stop(f"pace: e4b's documented start stopped at {pace['stop']}")
        starts = [pace["seconds"]]
    doc["pace_s"] = sum(starts) / len(starts)
    return doc


# ---- a box of the race ------------------------------------------------------------------------------------------------------------
def race(box, plan, order, seed, name):
    """All sides one after another, then the scores. Returns what ``whole_read.py read`` reads."""
    W.require(plan.get("race") and sorted(order) == sorted(plan["sides"]), "the order does not name the sides of this plan")
    box.prepare()
    doc = {"id": name, "order": list(order), "seed": seed, "versions": box.versions, "lost": False, "untrained": None, "sides": {}}
    for side in order:
        p = plan["sides"][side]
        limit = min(p["limit_s"], max(1.0, box.until - time.monotonic()))
        run = C.whole(side, p["settings"], version=box.versions[side], kit=box.kit, rows=box.rows(p["examples"]), examples=p["examples"], seed=seed, folder=box.work / side, limit=limit, net=box.net)
        run = box.finish({**run, "limit_s": p["limit_s"], "cut_short": limit < p["limit_s"]}, side, box.work / side / "run")
        doc["sides"][side] = {**{k: run[k] for k in ("stop", "whole_s", "install_s", "first_update_s", "training_s", "bytes", "downloading_s", "updates", "examples", "settings", "parts_s", "merge_warning", "facts", "cut_short")},
                              "loss": None, "right": None, "snapshots": box.snapshots(box.work / side / "home/.cache/huggingface")}
        box.write(name, doc)
        print(f"{side}: {'stopped at ' + run['stop'] if run['stop'] else 'done'} after {run['whole_s']:.0f} s", flush=True)
    base = box.score("untrained", "untrained", "held")
    doc["untrained"] = {"raw": base["right"], "chat": base["chat"]["right"], "loss": base["loss"]["loss"], "digest": base["base"]["digest"]}
    for side in order:
        if doc["sides"][side]["stop"] is None:
            home = {"env": box.work / side / "env", "vars": {**C.fresh(box.work / f"score-{side}"), "HF_HOME": str(box.work / side / "home/.cache/huggingface")}}
            doc["sides"][side].update(box.scored(json.loads((box.receipts / f"run-{side}.json").read_text(encoding="utf-8")), base, "held", home))
        box.write(name, doc)
    return doc


def beside(doc, plan, ours=None):
    """The result in lines, with ours beside it."""
    lines = [f"{'':10}{'time':>9}{'loss':>9}{'right of 821':>14}   level (loss {plan['target']:.3f} and 5 points)"]
    for side, r in doc["sides"].items():
        reached = r["loss"] is not None and r["loss"] <= plan["target"] and 100 * (r["right"] - doc["untrained"]["raw"]) >= 5 * 821
        lines.append(f"{side:10}{r['whole_s']:>8.0f}s" + (f"{r['loss']:>9.3f}{r['right']:>14}   {'reached' if reached else 'not reached'}" if r["loss"] is not None else f"   stopped at {r['stop'] or 'the score'}"))
        if ours:
            times = [b["sides"][side]["whole_s"] for b in ours if side in b["sides"]]
            lines.append(f"  ours: {min(times):.0f} to {max(times):.0f} s on {len(times)} boxes")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("race", "dev"))
    ap.add_argument("side", nargs="?", choices=W.SIDES)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--order")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--name", default="box")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--hours", type=float, default=5.8)
    ap.add_argument("--ours", type=Path, nargs="*", default=[], help="receipts of our boxes, to print beside")
    ap.add_argument("--any-card", action="store_true", help="run on another card than an RTX 5090. The times are then not comparable")
    o = ap.parse_args(argv)
    W.require((o.what == "dev") == (o.side is not None) and (o.what == "race") == bool(o.plan and o.order), "dev takes a side, race takes --plan and --order")
    plan = json.loads(o.plan.read_text(encoding="utf-8")) if o.plan else None
    W.require(plan is None or plan["box_needs_s"] <= 3600 * o.hours, "the plan's limits and scoring do not fit into this box")
    until, work = time.monotonic() + 3600 * o.hours, o.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    W.require(not any(work.iterdir()), f"{work} is not empty, and every side has to start from nothing")
    with C.Net() as net:
        box = Box(work, versions=json.loads((HERE / "whole_pins.json").read_text(encoding="utf-8")), net=net, until=until)
        try:
            box.write("machine", floors(work, any_card=o.any_card))
        except Refusal as e:
            print(f"BOX REFUSED: {e}")
            return REFUSED
        try:
            if o.what == "dev":
                doc = dev(box, o.side)
                box.write(f"dev-{o.side}", doc)
                print("\n".join(doc["notes"]))
            else:
                doc = race(box, plan, o.order.split(","), o.seed, o.name)
                print("\n".join(beside(doc, plan, [json.loads(f.read_text(encoding="utf-8")) for f in o.ours])))
        except Stop as e:
            box.write("stopped", {"why": str(e)})
            print(f"STOPPED: {e}")
            return STOPPED
    return 0


if __name__ == "__main__":
    sys.exit(main())
