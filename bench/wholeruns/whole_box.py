# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The whole runs on one machine with one card (bench/fullpass/WHOLERUNS-PREREG.md).

    python3 whole_box.py race --plan race.json --box 1 --work FOLDER       one of the six boxes of the race, with its order and seed. This is the one command
    python3 whole_box.py dev e4b|unsloth|axolotl --work FOLDER             a development box: installs, trials, trainings, scores
    python3 whole_box.py exact --work FOLDER                               e4b's gradients against fp32 (WHOLERUNS-AMENDMENT-4.md)

It starts from a clean machine: every environment, download and cache lies in FOLDER, and each side gets an empty home of its own. Everything is
written to FOLDER/receipts as soon as it is known. Exit codes: 0 done, 10 the machine is refused before anything of ours has run on it, 11 an
environment could not be installed or has another build of torch, 12 the box's hours ran out, 16 the untrained model, what this side
trains or e4b's documented start could not be read, 1 stopped at something else. From the first test of our own code on the card on, receipts/begun.json
is there. Standard library only."""

import argparse
import json
import math
import os
import re
import secrets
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
CARD, DISK, NET = "NVIDIA GeForce RTX 5090", 300e9, W.GBIT                          # the machine's floors, with fullpass_files.py's for memory. The laptop's card and the D have other names
PROBE = f"https://huggingface.co/{W.MODEL['e4b']}/resolve/main/model-00001-of-00016.safetensors"
SEED = 1                                                   # of every training on a development box
STOPPED, REFUSED, NOT_INSTALLED, OUT_OF_TIME, NOT_READ = 1, 10, 11, 12, 16              # not 13, 14, 17 or 18, which name a host's fault in every driver here (bench/common/drive_tail.sh)
GO_ON = ("hold", "too far")                                # what a gradient check on a development box may answer


class Refusal(Exception):
    pass


class Stop(Exception):
    """``whose``: the side whose program stopped, or "kit". ``limit``: it was our own time limit that stopped it. Neither says whose fault it was."""

    def __init__(self, why, code=STOPPED, whose="kit", limit=False):
        super().__init__(why)
        self.code, self.said = code, {"why": why, "whose": whose, "limit": limit or code == OUT_OF_TIME}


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


def driver(line):
    """The first number of the driver's version, in what the card says of itself."""
    fields = [f.strip() for f in line.split(",")]
    return int(fields[1].split(".")[0]) if len(fields) > 1 and re.fullmatch(r"\d+(\.\d+)+", fields[1]) else 0


def floors(work, *, any_card=False):
    """What the machine shows before it counts. Raises Refusal with what is missing. ``any_card`` asks for the driver's floor alone, which torch's build needs."""
    memory, disk, cards = fullpass_files.memory(), shutil.disk_usage(work).free, card()
    net = speed()
    seen = {"memory": memory, "disk_free": disk, "net_bytes_s": net, "cards": cards}
    one, (low_driver, below) = len(cards) == 1, W.DRIVERS
    low = [*([] if memory["holds"] else ["memory"]), *([] if disk >= DISK else ["disk"]), *([] if net >= NET else ["network"]), *([] if one and (any_card or cards[0].split(",")[0].strip() == CARD) else ["card"]),
           *([] if one and low_driver <= driver(cards[0]) and (any_card or driver(cards[0]) < below) else ["driver"])]
    if low:
        raise Refusal(f"not fit for this plan: {', '.join(low)} ({json.dumps(seen)})")
    return seen


def build(env):
    """Which torch lies in an environment: its version, the CUDA it was built for, and the commit. Read from its own file, so nothing is started for it."""
    found = [p.read_text(encoding="utf-8") for p in Path(env).glob("lib/python*/site-packages/torch/version.py")]
    said = [dict(re.findall(r"""^(__version__|cuda|git_version)\b[^=\n]*=\s*['"]([^'"]*)['"]""", text, re.M)) for text in found]
    return {"torch": said[0].get("__version__", "").split("+")[0], "cuda": said[0].get("cuda"), "commit": said[0].get("git_version")} if len(said) == 1 else None


LIST = """
import json, pathlib, sys
from importlib.metadata import distributions
json.dump({x.metadata["Name"]: x.version for x in distributions() if x.metadata["Name"]}, open(sys.argv[1], "w"), indent=1, sort_keys=True)
for root in map(pathlib.Path, sys.path):
    for file in (f for name in ("transformers", "trl", "unsloth", "axolotl") for f in sorted((root / name).rglob("*.py"))):
        for n, line in enumerate(file.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if "nan_inf_filter" in line:
                print(f"{file.relative_to(root)}:{n}: {line.strip()}")
"""


# ---- the box ---------------------------------------------------------------------------------------------------------------------
class Box:
    def __init__(self, work, *, versions, net, until, kit=ROOT, commits=None):
        """``commits``: e4b's two packages from git, on a development box before the release is out. {package: commit}, or None for the published release."""
        self.work, self.versions, self.net, self.until, self.kit, self.commits = Path(work), versions, net, until, Path(kit), commits
        self.receipts, self.data, self.models, self.n = self.work / "receipts", self.work / "data", {}, 0
        self.wider = {}                                    # limits that this box raised by what it measured
        self.last = None                                   # at the end of a development box: (the scores still to come, the seconds to keep for what follows them)
        self.receipts.mkdir(parents=True, exist_ok=True)

    def write(self, name, doc):
        new = self.receipts / f"{name}.json.new"
        new.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        new.replace(self.receipts / f"{name}.json")

    def begin(self):
        """From here on the box counts as a start: next comes the first clock of the race, or our own code on the card."""
        if not (self.receipts / "begun.json").is_file():
            self.write("begun", {"at": time.time()})

    def limit(self, what):
        wider = self.wider.get(what, 0)
        if self.last:                                      # no score takes the hours of the next one, or of the pace run
            wider = min(wider, (self.until - time.monotonic() - self.last[1]) / self.last[0])
        return max(W.LIMIT_S[what], wider)

    def step(self, name, argv, env, what, cwd=None, code=STOPPED, began=None, whose="kit"):
        """One command that no race times, with its limit by ``LIMIT_S``. Raises Stop if it fails. ``began``: the lines of one command share one limit."""
        now, limit = time.monotonic() if began is None else began, self.limit(what)
        got = C.watched(argv, env=env, cwd=cwd or self.work, log=self.receipts / f"{name}.txt", deadline=min(now + limit, self.until))
        if got["at_limit"] and self.until <= now + limit:
            raise Stop(f"{name}: the box's hours ran out", OUT_OF_TIME)
        if got["rc"] == W.TOO_LONG and name.startswith("score-"):                        # it said so itself, with the figure
            raise Stop(f"{name}: " + re.sub(r"^\[[ 0-9.]+\] ", "", (self.receipts / f"{name}.txt").read_text(encoding="utf-8").splitlines()[-1]), code, whose, True)
        if got["rc"] or got["at_limit"]:
            raise Stop(f"{name}: {'time limit' if got['at_limit'] else 'exit code ' + str(got['rc'])}", code, whose, got["at_limit"])
        return got

    def install(self, side, folder):
        """The side's own install command in an empty home. (environment folder, the home's variables, seconds without the download, bytes)."""
        env, venv = C.fresh(folder), Path(folder) / "env"
        began = time.monotonic()
        for line in W.install(side, venv, self.versions[side], self.commits):
            self.step(f"install-{Path(folder).name}", line, env, f"install {side}", cwd=folder, code=NOT_INSTALLED, began=began, whose=side)
        ended = time.monotonic()
        time.sleep(2 * self.net.every)
        got, busy = self.net.between(began, ended)
        own = {"env": venv, "vars": env, "seconds": ended - began - busy, "bytes": got}
        self.packages(side, own)
        return own

    def packages(self, side, own):
        """The full list of what lies in an environment, in a receipt of its own. Its log shows who keeps the Trainer's filter for losses that are no number."""
        self.step(f"packages-{side}", [f"{own['env']}/bin/python", "-I", "-c", LIST, str(self.receipts / f"packages-{side}.json")], own["vars"], "packages", code=NOT_INSTALLED)

    def tool(self):
        """uv, which two of the install commands begin with."""
        os.environ["PATH"] = f"{self.work}/bin:{os.environ['PATH']}"
        py = f"{self.kit_env['env']}/bin/python"
        self.step("uv", f"{py} -m pip install uv && mkdir -p {self.work}/bin && ln -sf {self.kit_env['env']}/bin/uv {self.work}/bin/uv", self.kit_env["vars"], "uv", code=NOT_INSTALLED)

    def prepare(self, torch):
        """The kit's own environment, which is e4b's by its install command, and the frozen rows. Before any clock. If the package index hands out
        another build of torch by now than the development boxes had, no side starts."""
        self.kit_env = self.install("e4b", self.work / "kit")
        if build(self.kit_env["env"]) != torch:
            raise Stop(f"torch is {json.dumps(build(self.kit_env['env']))} here, and the plan has {json.dumps(torch)}", NOT_INSTALLED)
        self.tool()
        self.get_rows()

    def prove(self):
        """The installed packages are, file for file, the release's or the commit's."""
        self.step("proof", [f"{self.kit_env['env']}/bin/python", f"{self.kit}/bench/wholeruns/whole_proof.py", str(self.receipts / "proof.json"), *([json.dumps(self.commits)] if self.commits else [])], self.kit_env["vars"], "proof", code=NOT_INSTALLED)

    def alone(self):
        """Axolotl's package that is built on the machine, by itself."""
        env, began = C.fresh(self.work / "deepspeed"), time.monotonic()
        for line in W.DEEPSPEED:
            self.step("deepspeed", line.format(env=self.work / "deepspeed/env"), env, "deepspeed", code=NOT_INSTALLED, began=began, whose="axolotl")

    def environments(self, side):
        """All that a development box installs, before it fetches anything else. The box ends here if its own side cannot be installed, or if the
        environments hold different builds of torch. Another side that cannot be installed is written down and not judged by it: its own box shows
        that. (environments, the build of torch, {side: what stopped it})."""
        self.kit_env = self.install("e4b", self.work / "e4b")
        envs, failed = {"e4b": self.kit_env}, {}
        if side == "e4b":                                  # at once, while the index can be asked again, and not on the card after the gradients
            self.prove()
        self.tool()
        for s in W.installs(side)[1:]:
            try:
                if side == W.FIRST and s == "axolotl":
                    self.alone()
                envs[s] = self.install(s, self.work / s)
            except Stop as e:
                if s == side or e.code == OUT_OF_TIME:
                    raise
                failed[s] = e.said
                print(f"{s} could not be installed here: {e}", flush=True)
        builds = {s: build(e["env"]) for s, e in envs.items()}
        self.write("torch", builds)
        if None in builds.values() or len({json.dumps(b) for b in builds.values()}) > 1:
            raise Stop(f"torch is not the same build in every environment: {json.dumps(builds)}", NOT_INSTALLED)
        return envs, builds["e4b"], failed

    def get_rows(self):
        py, vars = f"{self.kit_env['env']}/bin/python", self.kit_env["vars"]
        get = "import sys; from huggingface_hub import hf_hub_download as g; g(sys.argv[1], 'data.json', repo_type='dataset', revision=sys.argv[2], local_dir=sys.argv[3]); " \
              "[g(sys.argv[4], f, local_dir=sys.argv[3]) for f in ('tokenizer.json', 'tokenizer_config.json', 'config.json')]"
        self.step("data", [py, "-c", get, *DATA, str(self.data), W.MODEL["e4b"]], vars, "data")
        self.step("rows", [py, f"{self.kit}/bench/wholeruns/whole_rows.py", str(self.data), str(self.data), "--out", str(self.data)], vars, "rows")

    def rows(self, n):
        return self.data / f"rows-{n}.jsonl"

    # ---- scores -----------------------------------------------------------------------------------------------------------
    def read(self, name, what, part, limit, run=None, side=None, code=STOPPED, began=None, model=None):
        """One process of whole_score.py, in the kit's environment, which is e4b's, or in the side's own: (what it says, its seconds). The program is ours,
        in whatever library it runs, so where it stops the receipt names the kit."""
        where, out, now = side or self.kit_env, self.receipts / f"score-{name}.json", time.monotonic()
        argv = [f"{where['env']}/bin/python", f"{self.kit}/bench/wholeruns/whole_score.py", what, "--part", part, "--items", str(self.data / "items.json"), "--tokenizer", str(self.data), "--out", str(out),
                "--seconds", str(round(min((now if began is None else began) + self.limit(limit), self.until) - now)), *(["--run", str(run)] if run else []), *(["--model", str(model)] if model else [])]
        took = self.step(f"score-{name}", argv, C.inside(where["env"], {**where["vars"], **({} if side else self.hub), **W.threads()}), limit, code=code, began=began)
        return json.loads(out.read_text(encoding="utf-8")), took["ended"] - took["began"]

    def score(self, name, what, part, run=None, side=None, code=STOPPED, by="e4b"):
        """A score of that program. A loss that is no number is no score. ``by``: whose library answers."""
        limit = f"untrained {part}" if what == "untrained" else W.limit_of(by, part) if part == "few" else part
        got, took = self.read(name, what, part, limit, run, side, code)
        if limit == "untrained development":               # all its answers run to the cap, so no trained model's take more steps. Half as much again for the adapter
            self.wider["development"] = 1.5 * took
        elif part == "few":                                # on the two other boxes this look is what a whole score's pace is known from
            self.wider["development"] = max(self.wider.get("development", 0), 1.5 * (took + got["whole_s"]))
        self.released(name, got)
        self.number(name, got, code, run)
        return got

    @staticmethod
    def number(name, got, code, run):
        """A trained model that was read and has no loss was lost in its own training: the same program has just given the untrained one a loss."""
        if not math.isfinite(got["loss"]["loss"]):
            raise Stop(f"score-{name}: its loss is {got['loss']['loss']}", code, got["who"] if run else "kit")

    @staticmethod
    def released(name, got):
        """What a user installs is measured, and never the source that lies beside this program."""
        if (got.get("e4b") or {}).get("of_the_kit"):
            raise Stop(f"{name}: e4b came from the kit's checkout and not from its release", NOT_READ)

    @property
    def hub(self):
        """Where the 4-bit base's files already are, so that the kit does not download them once more."""
        name = "hub/models--" + W.MODEL["e4b"].replace("/", "--") + "/snapshots"
        homes = [Path(h) / ".cache/huggingface" for h in (self.work / "e4b/home", self.work / "unsloth/home", self.kit_env["vars"]["HOME"])]
        return {"HF_HOME": str(next((h for h in homes if (h / name).is_dir()), homes[-1]))}

    def snapshots(self, home):
        """Which commit of which model was downloaded there. The sides' own commands name none, so the receipt says it."""
        found = Path(home).glob("hub/models--*/snapshots/*")
        return sorted(f"{d.parent.parent.name.removeprefix('models--').replace('--', '/')}@{d.name}" for d in found)

    def scored(self, run, base, part, side):
        """The score of a finished run (``whole_sides.scorer`` says by whom), or why there is none. That is then the side's only if the model was read and its loss is no number."""
        what, path, none = W.scorer(run, base["base"]["digest"]), self.receipts / f"run-{run['name']}.json", {"how": None, "loss": None, "right": None, "parsed": None}
        if what is None:
            facts, late = run.get("facts") or {}, run.get("after_the_clock")
            why = f"its base weights are {'not known: ' + (late or facts.get('no_common_form') or 'it left no digest') if not facts.get('base') else 'not those of the common program'}"
            return {**none, "why": why, "whose": "e4b", "limit": late == C.LATE}
        try:
            got = self.score(("few-" if part == "few" else "") + run["name"], what, part, run=path, side=None if what == "common" else side, by="e4b" if what == "common" else run["side"])
            return {"how": what, "loss": got["loss"]["loss"], "right": got["right"], "parsed": got["parsed"], "why": None, "whose": None, "limit": False}
        except Stop as e:
            return {**none, "how": what, **e.said, **({"whose": run["side"]} if W.diverged(run) else {})}                   # lost in its own training, whoever was to score it

    def finish(self, run, name, folder, env):
        """A run's receipt, with what its own script said of it. Axolotl's command says nothing of its rows, so its prepared data is counted."""
        facts = Path(folder) / "facts.json"
        if run["side"] == "axolotl" and run["stop"] is None:
            got = C.watched(W.count_rows(env, folder), env=C.inside(env, C.fresh(Path(folder).parent / "count")), cwd=folder, log=Path(folder) / "rows.txt", deadline=time.monotonic() + W.LIMIT_S["after, not scored"])
            said = re.findall(r'\{"rows": (\d+)\}', (Path(folder) / "rows.txt").read_text(encoding="utf-8")) if not got["rc"] and not got["at_limit"] else []
            n = int(said[-1]) if said else None
            facts.write_text(json.dumps({"rows": n, "limit": got["at_limit"], "updates": run["updates"], "packed": n and run["updates"] < n, "packing_setting": run["settings"]["packing"]}), encoding="utf-8")
        run = {**run, "name": name, "folder": str(folder), "facts": json.loads(facts.read_text(encoding="utf-8")) if facts.is_file() else None}
        self.write(f"run-{name}", run)
        return {**run, "card": run["card"] and {k: v for k, v in run["card"].items() if k != "each"}}


# ---- the box that reads e4b's gradients in fp32 ------------------------------------------------------------------------------------
def exact(box):
    """Three gradient checks, each with the third calculation of whole_exact.py after it (WHOLERUNS-AMENDMENT-4.md). Nothing is timed, trained to its end
    or scored. The first has the start and the rows of e4b's development box. The other two have the settings of whole_exact.json."""
    import whole_exact as X
    own = box.kit_env = box.install("e4b", box.work / "e4b")
    box.write("torch", {"e4b": build(own["env"])})
    box.prove()
    box.get_rows()
    box.begin()
    env = C.inside(own["env"], {**own["vars"], **box.hub, "CUBLAS_WORKSPACE_CONFIG": ":4096:8", **W.threads()})
    box.step("load-e4b-1", W.fetch("e4b", W.START["e4b"], env=own["env"], kit=box.kit, rows=box.rows(W.TRIAL), out=box.work / "load"), env, "fetch 61 GB", whose="e4b")
    chosen = json.loads((HERE / "whole_exact.json").read_text(encoding="utf-8"))["settings"]
    for what in X.RUNS:
        out = box.work / f"exact-{what}"
        box.step(out.name, [f"{own['env']}/bin/python", f"{box.kit}/bench/wholeruns/whole_exact.py", what, "--rows", str(box.rows(W.EXAMPLES)), "--settings", json.dumps(W.START["e4b"] if what == "again" else chosen),
                            "--proof", str(box.receipts / "proof.json"), "--out", str(out)], env, "exact", whose="e4b")
        said = json.loads((out / "exact.json").read_text(encoding="utf-8"))
        box.write(out.name, said)
        if (gate := out / "grad_gate-e4b.json").is_file():
            shutil.copy(gate, box.receipts / f"{out.name}-gate.json")
        box.released(out.name, said)
    got = X.read(box.receipts)
    box.write("exact", got)
    if got["verdict"] == "NOT_READ":
        raise Stop(f"the gradients could not be read: {'; '.join(got['why'])}", NOT_READ, "e4b")
    return X.report(got)


# ---- a development box ---------------------------------------------------------------------------------------------------------
def last_line(log):
    """Where a process that failed says why. The whole log is a receipt of its own."""
    lines = [x for x in Path(log).read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()] if Path(log).is_file() else []
    return re.sub(r"^\[[ 0-9.]+\] ", "", lines[-1])[:300] if lines else "no log"


def drop(folder):
    """Axolotl's merged model and its checkpoints, 18 GB each for the full model."""
    for left in (*Path(folder).glob("merged"), *Path(folder).glob("checkpoint-*")):
        shutil.rmtree(left)


def rehearse(box, side, own, hub):
    """Everything between the settings and a parsed answer, once, on the first two layers of the side's own model (WHOLERUNS-AMENDMENT-5.md). The documented start
    trains, merges, loads in the side's own library, gives losses and answers, and answers in the common program too if it left an adapter for that. Each change
    only has to start. Nothing here is a time or a result. All of it is tried, and then any fault ends the box, as the kit's: what fails here is our set-up until
    somebody has read the log. ``hub``: where the side's model lies already, or None."""
    box.begin()
    began, model, rows = time.monotonic(), box.data / "small", box.rows("small")
    until, doc = min(began + box.limit("small"), box.until), {"model": W.MODEL[side], "trials": [], "read": {}, "same_base": None, "no_common_form": None, "faults": [], "limit": False, "seconds": None}

    def fault(what, why, log, limit):
        doc["faults"].append(f"{what}: {why} ({last_line(log)})")
        doc["limit"] = doc["limit"] or limit

    def answers(what, name, facts):
        """The finished run in its own library, or in the common program."""
        log = f"small-{what}"
        try:
            got, _ = box.read(log, what, "few", "small", box.receipts / f"run-{name}.json", own if what == "own" else None, began=began, model=model)
            box.released(log, got)
            box.number(log, got, STOPPED, None)
        except Stop as e:
            if e.code == OUT_OF_TIME:
                raise
            return fault(log, e, box.receipts / f"score-{log}.txt", e.said["limit"])
        doc["read"][what] = {"loss": got["loss"]["loss"], "right": got["right"], "parsed": got["parsed"]}
        if what == "common":
            doc["same_base"] = got["base"]["digest"] == facts["base"]["digest"]
    home = {"HF_HOME": hub} if hub else C.fresh(box.work / "small")
    box.step("small", [f"{own['env']}/bin/python", f"{box.kit}/bench/wholeruns/whole_small.py", W.MODEL[side], str(model)], C.inside(own["env"], {**own["vars"], **home}), "small", began=began)
    rows.write_text("".join(box.rows(W.TRIAL).read_text(encoding="utf-8").splitlines(keepends=True)[:W.SMALL]), encoding="utf-8")
    for i, change in enumerate(({}, *W.CHANGES[side]), 1):
        name, settings = f"small-{i}", {**W.START[side], **change, "model": str(model)}
        folder = box.work / "runs" / name
        run = C.train(side, settings, env_folder=own["env"], env={**C.fresh(folder), **({W.NOT_SCORED: "1"} if change else {})}, kit=box.kit, rows=rows, examples=W.SMALL, seed=SEED, out=folder / "run", deadline=until,
                      after="after, not scored")
        doc["trials"].append({"change": change, "stop": run["stop"], "updates": run["updates"], "losses": run["losses"], "seconds": run["ended"] - run["began"]})
        if run["stop"]:
            fault(f"{name}, {json.dumps(change) if change else 'the documented start'}", f"stopped at {run['stop']}", folder / "run/log.txt", run["stop"] == "limit")
        elif not change:
            run = box.finish(C.relative(run), name, folder / "run", own["env"])
            facts = run["facts"] or {}
            doc["no_common_form"] = facts.get("no_common_form")
            for what in ("own", *(["common"] if facts.get("common") else [])):
                answers(what, name, facts)
        drop(folder / "run")
    for left in (model, box.work / "small"):
        shutil.rmtree(left, ignore_errors=True)
    doc["seconds"] = time.monotonic() - began
    box.write("small", doc)
    print(f"the small model: {doc['seconds']:.0f} s, " + ("; ".join(doc["faults"]) or "everything ran"), flush=True)
    if doc["faults"]:
        raise Stop(f"the small model: {'; '.join(doc['faults'])}", limit=doc["limit"])
    return doc


def dev(box, side):
    """The installs, the trials, the trainings and their scores (the plan's points 1 to 3). Returns what ``whole_read.py decide`` reads. A stop here is never
    called a side's fault: the box goes on as the plan says and leaves the stop in its receipt, and nothing is decided until somebody has named its cause."""
    envs, torch, failed = box.environments(side)
    own = envs[side]
    proof = box.receipts / "proof.json"
    doc = {"side": side, "versions": box.versions, "commits": box.commits, "proof": json.loads(proof.read_text(encoding="utf-8")) if proof.is_file() else None, "torch": torch, "install_s": own["seconds"], "install_bytes": own["bytes"], "trials": [], "runs": [], "gradients": {}, "few": {}, "notes": [f"{s} could not be installed here: {e['why']}" for s, e in failed.items()],
           "not_installed_here": failed, "model_bytes": box.models, "done": False}
    box.write(f"dev-{side}", doc)
    box.get_rows()
    gone = {}                                              # the models that did not come. None is asked for twice: the download has tried again by itself

    def home(where):
        return box.hub["HF_HOME"] if where is box.kit_env else str(Path(where["vars"]["HOME"]) / ".cache/huggingface")

    def bring(who, where, settings):
        """A model's files, once for each environment, before anything is timed with them. Returns what stopped them, or None."""
        model = f"{W.model_of(who, settings)} for {who}"
        if model not in box.models and model not in gone:
            began = time.monotonic()
            box.begin()
            try:
                box.step(f"load-{who}-{len(box.models) + 1}", W.fetch(who, settings, env=where["env"], kit=box.kit, rows=box.rows(W.TRIAL), out=box.work / "load"), C.inside(where["env"], {**where["vars"], "HF_HOME": home(where)}),
                         "fetch 61 GB" if W.model_of(who, settings) == W.MODEL["e4b"] else "fetch 18 GB", whose=who)
            except Stop as e:
                if e.code == OUT_OF_TIME:
                    raise
                gone[model] = e.said
            else:
                time.sleep(2 * box.net.every)
                box.models[model] = box.net.between(began, time.monotonic())[0]
        return gone.get(model)

    def go(name, who, where, settings, n, scored=True):
        """One training with an empty home of its own, on files that are already here. ``scored``: whether its adapter is asked for later. Otherwise the digest
        of all base weights after its clock is left out."""
        what, after, only = W.limit_of(who, n), "after" if scored else "after, not scored", {} if scored else {W.NOT_SCORED: "1"}
        missing = bring(who, where, settings)
        if missing:
            return {"name": name, "stop": "fetch", **missing}
        folder, now = box.work / "runs" / name, time.monotonic()
        run = C.train(who, settings, env_folder=where["env"], env={**C.fresh(folder), "HF_HOME": home(where), **only}, kit=box.kit, rows=box.rows(n), examples=n, seed=SEED, out=folder / "run", after=after,
                      deadline=min(now + W.LIMIT_S[what], box.until))
        run = box.finish(C.relative(run), name, folder / "run", where["env"])
        if run["stop"] == "limit" and box.until <= now + W.LIMIT_S[what]:
            raise Stop(f"{name}: the box's hours ran out", OUT_OF_TIME)
        short, lost = run["updates"] < 4, W.diverged(run)
        ran = run["stop"] is None and not short and not lost
        run["predicted_s"] = W.predicted(box.models[f"{W.model_of(who, settings)} for {who}"], where["seconds"], where["bytes"], run, W.EXAMPLES if n == W.TRIAL else n) if ran else None
        return {**run, "stop": run["stop"] or ("fewer than four updates" if short else "a loss that is no number" if lost else None), "whose": who, "limit": run["stop"] == "limit"}

    def gradients(settings):
        """e4b's fast path on these settings against its plain loop: "hold", "too far", "differ", or None where the comparison itself came to nothing."""
        out = box.work / f"check-{len(doc['gradients']) + 1}"
        argv, failed, said = [f"{own['env']}/bin/python", f"{box.kit}/bench/wholeruns/whole_train.py", "e4b", "--check", "--proof", str(box.receipts / "proof.json"), "--rows", str(box.rows(W.EXAMPLES)),
                              "--settings", json.dumps(settings), "--out", str(out)], None, {}
        try:
            box.step(out.name, argv, C.inside(own["env"], {**own["vars"], "CUBLAS_WORKSPACE_CONFIG": ":4096:8", **W.threads()}), "check", whose="e4b")
        except Stop as e:
            if e.code == OUT_OF_TIME:
                raise
            failed = e.said
        if (out / "gradients.json").is_file():
            said = json.loads((out / "gradients.json").read_text(encoding="utf-8"))
            box.write(out.name, said)
            if (gate := out / "grad_gate-e4b.json").is_file():
                shutil.copy(gate, box.receipts / f"{out.name}-gate.json")
            box.released(out.name, said)
        if failed is None and said.get("holds"):
            return {"answer": "hold", "why": None, "limit": False, "settings": settings}
        if said.get("only_too_far"):                       # nobody has calibrated the bars for whole modules yet, so the distances are written down and stop nothing (WHOLERUNS-AMENDMENT-3.md)
            return {"answer": "too far", "why": f"{out.name}: {'; '.join(said['wrong'])}", "limit": False, "settings": settings}
        compared = (said.get("against_plain") or {}).get("verdict") in ("PASS", "DIFFER")
        return {"answer": "differ" if compared else None, "why": f"{failed['why'] if failed else out.name}: {'; '.join(said.get('wrong') or ['it left no answer'])}", "limit": bool(failed and failed["limit"]), "settings": settings}

    # ---- first what everything else rests on: the way from the settings to a parsed answer on a small model, then the files, one short trial of the start,
    # and what basis() reads, before anything else is paid for
    if side != W.FIRST:
        if W.MODEL[side] != W.MODEL["e4b"]:                # 18 GB, and cut where they lie. Unsloth's are the 61 GB
            bring(side, own, W.START[side])
        if not gone:
            doc["small"] = rehearse(box, side, own, home(own) if box.models else None)
            box.write(f"dev-{side}", doc)
    bring(side, own, W.START[side])
    if missing := bring("e4b", box.kit_env, W.START["e4b"]):
        raise Stop(f"the untrained model's files: {missing['why']}", NOT_READ, "e4b", missing["limit"])

    def basis():
        """Between the first trial and all others: e4b's gradients, and the untrained model's score. Its answers are taken on e4b's box alone."""
        if side == "e4b":
            doc["gradients"]["start"] = gradients(W.START["e4b"])
            box.write(f"dev-{side}", doc)
            if doc["gradients"]["start"]["answer"] not in GO_ON:
                raise Stop(f"e4b's documented start: {doc['gradients']['start']['why']}", NOT_READ, "e4b", doc["gradients"]["start"]["limit"])
        got = box.score("untrained", "untrained", "development" if side == "e4b" else "loss", code=NOT_READ)
        doc["base"] = {"digest": got["base"]["digest"], "loss": got["loss"]["loss"], "right": got["right"]}
        box.write(f"dev-{side}", doc)
        return got
    # ---- the trials. Each form that this side can deliver is read once, on eight items, before more is paid for. If that comes to nothing, the fault is ours and says
    # nothing about the setting: its time stands, the other settings are tried, and the runs at the end are read again (WHOLERUNS-AMENDMENT-5.md)
    base = None
    while True:
        kept, settings, notes = W.replay(side, doc["trials"])
        if settings is None:
            break
        name, form = f"trial-{len(doc['trials']) + 1}", W.form(settings)
        run = go(name, side, own, settings, W.TRIAL, form not in doc["few"])
        trial = {"settings": settings, **{k: run.get(k) for k in ("name", "predicted_s", "seconds", "stop", "why", "whose", "limit", "updates", "facts", "card")}}
        doc["trials"].append(trial)
        box.write(f"dev-{side}", doc)
        base = base or basis()
        if run["stop"] is None and form not in doc["few"]:
            got = doc["few"][form] = box.scored(run, base, "few", own)
            if got["how"] is None:                         # e4b alone: its base is not the common program's, and nothing else reads it
                raise Stop(f"nothing that {side} trained can be scored: {got['why']}", NOT_READ, got["whose"], got["limit"])
            if got["loss"] is None and got["whose"] == side:                                 # it was read, and its own training had lost it
                trial.update({"stop": "score", "predicted_s": None, **{k: got[k] for k in ("why", "whose", "limit")}})
            elif got["loss"] is None:
                doc["notes"].append(f"{name} trained to its end and our program could not read it ({got['why']}). Its time stands")
            box.write(f"dev-{side}", doc)
        drop(box.work / "runs" / name / "run")             # no trial is scored again
    doc["notes"] += notes
    if kept is None:
        raise Stop(f"no setting of {side} trained to its end with a loss that is a number", whose=side, limit=any(t["limit"] for t in doc["trials"]))
    settings = kept["settings"]
    if side == "e4b" and settings != W.START["e4b"]:
        doc["gradients"]["chosen"] = gradients(settings)
        if doc["gradients"]["chosen"]["answer"] not in GO_ON:
            settings = W.START["e4b"]
            doc["notes"].append(f"the chosen settings did not pass the gradient check, so the documented start is used: {doc['gradients']['chosen']['why']}")
    # ---- the trainings, and their scores
    todo = [(n, settings) for n in (W.EXAMPLES, W.SHORT)]
    for n, s in todo:
        run = go(f"{n}{'-unpacked' if s.get('packing') is False else ''}", side, own, s, n)
        doc["runs"].append({"examples": n, "settings": s, **{k: run.get(k) for k in ("name", "predicted_s", "seconds", "stop", "why", "whose", "limit", "updates", "facts", "card")}, "loss": None, "right": None})
        box.write(f"dev-{side}", doc)
        if n == W.EXAMPLES and W.may_unpack(side) and s["packing"] is not False and run["stop"] is None and W.packs_less(run["updates"]):
            todo += [(m, {**s, "packing": False}) for m in (W.EXAMPLES, W.SHORT)]
    ended = [r for r in doc["runs"] if r["stop"] is None]
    for i, r in enumerate(ended):
        box.last = (len(ended) - i, 0 if side == "e4b" else W.LIMIT_S["trial"] + W.LIMIT_S["after, not scored"])
        r.update(box.scored(json.loads((box.receipts / f"run-{r['name']}.json").read_text(encoding="utf-8")), base, "development", own))
        box.write(f"dev-{side}", doc)
    doc["snapshots"] = box.snapshots(Path(own["vars"]["HOME"]) / ".cache/huggingface")
    box.write(f"dev-{side}", doc)
    # last, so that a fault here loses no score: how fast this machine is, by the run that all three boxes have
    starts = [t["seconds"] for t in doc["trials"][:2] if side == "e4b" and t["settings"] == W.START["e4b"] and t["predicted_s"]]
    if not starts:
        pace = go("pace", "e4b", box.kit_env, W.START["e4b"], W.TRIAL, False)
        if pace["stop"]:
            raise Stop(f"pace: e4b's documented start stopped at {pace['stop']}", whose="e4b", limit=pace["limit"])
        starts = [pace["seconds"]]
    doc["pace_s"], doc["done"] = sum(starts) / len(starts), True
    return doc


# ---- a box of the race ------------------------------------------------------------------------------------------------------------
def race(box, plan, number, name=None):
    """All sides one after another, then the scores. Returns what ``whole_read.py read`` reads."""
    W.require(plan.get("race") and 1 <= number <= len(plan["boxes"]), "this plan has no such box")
    W.require(box.versions == plan["versions"], "the kit's versions are not the plan's")
    W.require(box.commits is None, "the race runs published packages only, and never a commit")
    order, seed = (plan["boxes"][number - 1][k] for k in ("order", "seed"))
    box.prepare(plan["torch"])
    doc = {"id": name or f"box-{number}", "mark": secrets.token_hex(8), "order": list(order), "seed": seed, "versions": box.versions, "lost": False, "untrained": None, "sides": {}, "done": False}
    began, envs = time.monotonic(), {}

    def accept(env):
        return None if build(env) == plan["torch"] else "another build of torch"
    box.begin()
    for side in order:
        p = plan["sides"][side]
        limit = min(p["limit_s"], max(1.0, box.until - time.monotonic()))
        run = C.whole(side, p["settings"], version=box.versions[side], kit=box.kit, rows=box.rows(p["examples"]), examples=p["examples"], seed=seed, folder=box.work / side, limit=limit, net=box.net, accept=accept)
        env = envs[side] = {"env": box.work / side / "env", "vars": {**C.fresh(box.work / f"score-{side}"), "HF_HOME": str(box.work / side / "home/.cache/huggingface")}}
        run = box.finish({**run, "began_s": run.pop("began") - began, "limit_s": p["limit_s"], "cut_short": limit < p["limit_s"], "torch": build(env["env"])}, side, box.work / side / "run", env["env"])
        doc["sides"][side] = {**{k: run[k] for k in ("stop", "after_the_clock", "began_s", "whole_s", "install_s", "first_update_s", "training_s", "bytes", "downloading_s", "updates", "examples", "seed", "version", "torch", "settings",
                                                     "limit_s", "parts_s", "merge_warning", "facts", "cut_short", "card")}, "how": None, "loss": None, "right": None, "parsed": None, "why": None, "whose": side, "limit": False, "snapshots": box.snapshots(env["vars"]["HF_HOME"])}
        box.write(doc["id"], doc)
        print(f"{side}: {'stopped at ' + run['stop'] if run['stop'] else 'done'} after {run['whole_s']:.0f} s", flush=True)
        try:
            box.packages(side, env)
        except (Stop, OSError):                            # it did not install. The stop above says so
            pass
    try:
        base = box.score("untrained", "untrained", "held")
    except Stop as e:
        doc["untrained_why"], doc["done"] = str(e), True
        return doc
    doc["untrained"] = {"raw": base["right"], "chat": base["chat"]["right"], "raw_parsed": base["parsed"], "chat_parsed": base["chat"]["parsed"], "loss": base["loss"]["loss"], "digest": base["base"]["digest"]}
    for side in order:
        if (run := doc["sides"][side])["stop"] is None:
            run.update(box.scored(json.loads((box.receipts / f"run-{side}.json").read_text(encoding="utf-8")), base, "held", envs[side]))
            if run["whose"] == "kit":                      # by now our program has scored this side on its development box: the plan's rule holds here, so the reader hears in whose library it stopped
                run["whose"] = "e4b" if run["how"] == "common" else side
        box.write(doc["id"], doc)
    doc["done"] = True
    return doc


def beside(doc, plan, ours=()):
    """The result in lines, with ours beside it."""
    lines = [f"{'':10}{'time':>9}{'loss':>9}{'right of 821':>14}   level (loss {plan['target']:.3f} and 5 points)"]
    for side, r in doc["sides"].items():
        scored = r["loss"] is not None
        reached = scored and r["loss"] <= plan["target"] and 100 * (r["right"] - doc["untrained"]["raw"]) >= 5 * 821
        lines.append(f"{side:10}{r['whole_s']:>8.0f}s" + (f"{r['loss']:>9.3f}{r['right']:>14}   {'reached' if reached else 'not reached'}" if scored else f"   stopped at {r['stop'] or 'the score'}"))
        if times := [b["sides"][side]["whole_s"] for b in ours if side in b["sides"]]:
            lines.append(f"  ours: {min(times):.0f} to {max(times):.0f} s on {len(times)} boxes")
    return lines


def needed(o, plan):
    """The seconds that every step at its limit takes."""
    return {"dev": lambda: W.seconds(W.schedule(o.side)), "exact": lambda: W.seconds(W.EXACT), "race": lambda: plan["box_needs_s"]}[o.what]()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("race", "dev", "exact"))
    ap.add_argument("side", nargs="?", choices=W.SIDES)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--box", type=int, help="1 to 6, by the plan's list of orders and seeds")
    ap.add_argument("--name")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--hours", type=float, help="when the box ends itself. Without it: when every step has reached its limit")
    ap.add_argument("--ours", type=Path, nargs="*", default=[], help="receipts of our boxes, to print beside")
    ap.add_argument("--any-card", action="store_true", help="run on another card than an RTX 5090. The times are then not comparable")
    o = ap.parse_args(argv)
    W.require((o.what == "dev") == (o.side is not None) and (o.what == "race") == bool(o.plan and o.box), "dev takes a side, race takes --plan and --box, exact takes neither")
    plan = json.loads(o.plan.read_text(encoding="utf-8")) if o.plan else None
    seconds = needed(o, plan)
    if o.hours is not None and seconds > 3600 * o.hours:
        print(f"BOX REFUSED: the limits of all steps come to {seconds / 3600:.2f} hours, and {o.hours:.2f} are left")
        return REFUSED
    until, work = time.monotonic() + (3600 * o.hours if o.hours else seconds), o.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    W.require(not any(work.iterdir()), f"{work} is not empty, and every side has to start from nothing")
    with C.Net() as net:
        commits = json.loads((HERE / "whole_commits.json").read_text(encoding="utf-8")) if o.what != "race" else None
        box = Box(work, versions=json.loads((HERE / "whole_pins.json").read_text(encoding="utf-8")), net=net, until=until, commits=commits)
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
            elif o.what == "exact":
                print(exact(box))
            else:
                doc = race(box, plan, o.box, o.name)
                box.write(doc["id"], doc)
                print("\n".join(beside(doc, plan, [json.loads(f.read_text(encoding="utf-8")) for f in o.ours])))
        except Stop as e:
            stopped = {**e.said, "code": e.code}
            box.write("stopped", stopped)
            if o.what == "dev":                            # what the box did until then, for whoever names the cause and for whole_read.py
                left = box.receipts / f"dev-{o.side}.json"
                box.write(f"dev-{o.side}", {**(json.loads(left.read_text(encoding="utf-8")) if left.is_file() else {"side": o.side}), "stopped": stopped})
            print(f"STOPPED: {e}")
            return e.code
    return 0


if __name__ == "__main__":
    sys.exit(main())
