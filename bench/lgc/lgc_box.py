# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""LGC on the box: one subcommand per process (LGC-PREREG.md; lgc_run.sh calls them in order, with the python the first install made).

    pins | optimizer | rows | fetch | screen GROUP | needs | finalist | timed NAME | score NAME | calls NAME        (--out EVIDENCE --work SCRATCH)

``timed`` is the command a reader types, started afresh and watched from outside. ``screen`` runs the package's own training loop, a few updates
for each way set by hand, on one loaded model."""
import argparse
import contextlib
import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "sapi")]                 # flat on the box, in the tree elsewhere
import lgc_plan as P  # noqa: E402

DEVICE = P.DEVICE


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, doc) -> None:
    """Whole or not at all: a step that dies while it writes leaves what was there."""
    path.parent.mkdir(parents=True, exist_ok=True)
    aside = path.with_name(f".{path.name}")
    aside.write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    os.replace(aside, path)


def read(path):
    """None for a file that is missing, and for one that cannot be read, which is said."""
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        print(f"{path} cannot be read: {type(error).__name__}: {error}", file=sys.stderr)
        return None


#: a question to the card that was killed, and may still be there
HANGING = []


def smi(query: str) -> list:
    """The card's answer; empty when it gives none in 10 s. The question is then killed and not waited for, since no kill may end it, and as long as
    it is there the card is not asked again."""
    if HANGING and HANGING[-1].poll() is None:
        return []
    try:
        p = subprocess.Popen(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits", "-i", "0"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except OSError:
        return []
    try:
        said = p.communicate(timeout=10)[0]
    except subprocess.TimeoutExpired:
        p.kill()
        HANGING.append(p)
        return []
    return [x.strip() for x in said.strip().split("\n")[0].split(",")] if p.returncode == 0 else []


#: bytes that the look at the driver takes on the card, as many as Loggetta takes to find itself, and how often it asks
LOOK, ASKS = 194 << 20, 5


def listed() -> dict:
    """``{process number: bytes}`` of every process that the driver lists on the card."""
    said = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    rows = [[x.strip() for x in line.split(",")] for line in said.splitlines()]
    return {r[0]: int(r[1]) << 20 for r in reversed(rows) if len(r) == 2 and r[1].isdigit()}


def unseen(cuda=None) -> str:
    """Why the driver does not show what this process holds on the card, asked as Loggetta asks it; empty when it does. It is listed under its own
    number or, where a container counts its processes itself, under another: then it is the one entry that grows by a block and shrinks by it again.
    Where neither is so, a run trains but is not checked. Before any install, so the driver's own library takes the memory."""
    import ctypes

    if DEVICE == "cpu":                                               # the rehearsal: no card, and nothing to show
        return ""
    try:
        cuda = cuda or ctypes.CDLL("libcuda.so.1")
    except OSError as error:
        return f"the driver's library cannot be loaded: {error}"
    device, context, block = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_uint64()
    ask = lambda steps: next((f"the card gives a process no memory: {name} ended with {code}" for name, *given in steps if (code := getattr(cuda, name)(*given))), "")  # noqa: E731
    if no := ask((("cuInit", 0), ("cuDeviceGet", ctypes.byref(device), 0), ("cuDevicePrimaryCtxRetain", ctypes.byref(context), device), ("cuCtxSetCurrent", context))):
        return no
    for n in range(ASKS):
        time.sleep(n and 1)
        before = listed()
        if no := ask((("cuMemAlloc_v2", ctypes.byref(block), ctypes.c_size_t(LOOK)),)):
            return no
        during = listed()
        if no := ask((("cuMemFree_v2", block),)):
            return no
        after = listed()
        moved = [p for p, held in during.items() if held - before.get(p, held) == held - after.get(p, held) == LOOK]
        if str(os.getpid()) in during or len(moved) == 1:
            return ""
    return "the driver does not show here what a process holds on the card"


# ---- before the runs --------------------------------------------------------------------------------------------------------
def unlike_wheel(wheel) -> list:
    """The code files of ``wheel`` that are not installed byte for byte."""
    import importlib.metadata as md

    name = Path(wheel).name.split("-")[0]
    dist, bad = md.distribution(name.replace("_", "-")), []
    with zipfile.ZipFile(wheel) as z:
        for f in z.namelist():
            if f.endswith((".py", ".so", ".c")) and ".dist-info/" not in f and ".data/" not in f:
                here = Path(dist.locate_file(f))
                if not here.exists() or here.read_bytes() != z.read(f):
                    bad.append(f)
    return bad


def cannot_plan() -> str:
    """Why the installed packages cannot plan a way that the screens time, in Loggetta's own words; empty when they can plan every one. The screens
    time without a plan, so an install like that would only be found out when the finalist needs its own."""
    from types import SimpleNamespace

    from loggetta.backends.experts4bit import layer_major_refusal

    return layer_major_refusal(SimpleNamespace(architecture=P.ARCHITECTURE, model_type=P.MODEL_TYPE, random_draws=None)) or ""


def rotary_off() -> str:
    """Why training on this install would quietly keep the stock rotary; empty when the package puts its fused one into this model's family. The
    family's module is asked alone, before the model is fetched, and this process trains nothing."""
    import importlib
    from types import SimpleNamespace

    from experts4bit_qlora.engines.rope_train import enable_fused_rope

    family = importlib.import_module(f"transformers.models.{P.MODEL_TYPE}.modeling_{P.MODEL_TYPE}").__name__
    attention = type("Attention", (), {"__module__": family})()
    return "" if enable_fused_rope(SimpleNamespace(modules=lambda: [attention])) else f"experts4bit-qlora finds no rotary to replace in {family}"


def pins(args) -> int:
    """What is installed, which card and which host. 9 for the software, 12 for another card, 18 for the host."""
    import importlib.metadata as md

    import torch
    from loggetta.backends.experts4bit_train import link_h2d

    (name, least, most, _), host = P.box(args.run_id)
    row = smi("name,driver_version,memory.total,memory.used,pcie.link.gen.max,pcie.link.width.max")
    if DEVICE == "cuda" and torch.cuda.is_available():
        total, cards = torch.cuda.get_device_properties(0).total_memory, torch.cuda.device_count()
        torch.zeros(1, device="cuda")
        link = link_h2d()
    else:                                                             # no card: refused below, but in the rehearsal
        total, cards, link = (int(row[2]) << 20, 1, {"link_h2d_gbps": P.MIN_LINK_GBPS}) if DEVICE == "cpu" else (0, 0, {"link_h2d_gbps": 0})
    doc = {"run_id": args.run_id, "host": host, "card": row, "card_bytes": total, "cards": cards, "link": link, "ram_gib": ram_gib(),
           "versions": {n.lower().replace("_", "-"): md.version(n) for n in {d.name for d in md.distributions() if d.name}},
           "unlike": {Path(w).name: unlike_wheel(w) for w in sorted((args.out / "wheels").glob("*.whl"))},
           "wheels": {w.name: sha256(w) for w in sorted((args.out / "wheels").glob("*.whl"))}, "cannot_plan": cannot_plan(),
           "rotary_off": rotary_off() if DEVICE == "cuda" else ""}
    write(args.out / "pins.json", doc)
    print(json.dumps(doc))
    if other := {n: doc["versions"].get(n) for n, v in P.PACKAGES.items() if doc["versions"].get(n) != v}:
        print(f"other versions than {P.PACKAGES}: {other}")
        return 9
    if doc["wheels"] != {c["wheel"]: c["sha256"] for c in P.CANDIDATES.values()} or any(doc["unlike"].values()):
        return 9
    if doc["cannot_plan"]:
        print(f"this install cannot plan a way of the screen: {doc['cannot_plan']}")
        return 9
    if doc["rotary_off"]:
        print(f"this install trains without the fused rotary: {doc['rotary_off']}")
        return 9
    if len(row) != 6 or row[0] != name or doc["cards"] != 1 or not least <= total / 2**30 <= most:
        return 12
    return 0 if link["link_h2d_gbps"] >= P.MIN_LINK_GBPS and int(row[3]) <= P.MAX_USED_MIB and doc["ram_gib"] >= P.MIN_RAM_GIB else 18


def ram_gib() -> float:
    """The smaller of the machine's memory and this container's limit."""
    def number(path):
        try:
            return int(Path(path).read_text())
        except (OSError, ValueError):
            return None

    total = next((int(x.split()[1]) * 1024 for x in open("/proc/meminfo") if x.startswith("MemTotal:")), 0) if Path("/proc/meminfo").exists() else 0
    limit = number("/sys/fs/cgroup/memory.max") or number("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    return round(min(total, limit or total) / 2**30, 2)


def retried(get):
    for attempt in (1, 2, 3):
        try:
            return get()
        except Exception as e:
            print(f"fetch attempt {attempt} of 3 failed: {type(e).__name__}: {e}", flush=True)
            time.sleep(20 if attempt < 3 else 0)
    raise SystemExit(15)


def snapshot(*patterns) -> Path:
    """The model's files as the reader's command finds them: by the name alone, which must still mean the pinned revision."""
    from huggingface_hub import snapshot_download

    path = Path(retried(lambda: snapshot_download(P.MODEL, allow_patterns=list(patterns), max_workers=8)))
    if path.name != P.REVISION:
        print(f"{P.MODEL} is now {path.name}, not {P.REVISION}")
        raise SystemExit(15)
    return path


def packed(args, rows_file: str) -> dict:
    """What the reader's command will make of these rows, by the package's own recipe and packing: no plan, no card and no weights."""
    from loggetta.data import TrainingData, encode_dataset, load_tokenizer, packing_summary, prepare_data
    from loggetta.model import context_length
    from loggetta.recipe import freeze_recipe

    spec = TrainingData(source=str(args.work / "rows" / rows_file), shuffle=True)      # as the command line has it by default
    tok, context = load_tokenizer(P.MODEL), context_length(P.MODEL)
    with encode_dataset(tok, spec, context=context, cache_dir=str(args.work)) as encoded:
        recipe = freeze_recipe(encoded.profile, context=context)
        n = packing_summary(encoded, recipe.seq_len)["rows"]
    with prepare_data(tok, n, recipe.seq_len, spec, seed=recipe.seed, cache_dir=str(args.work), max_passes=1) as data:
        return {**data.info, "updates": -(-n // recipe.rows_per_update)}


def rows(args) -> int:
    """The rows, and their tokens held against the frozen digests before the model is fetched."""
    import lgc_rows
    from huggingface_hub import hf_hub_download

    src = lgc_rows.SOURCE
    snapshot("*.json", "*.txt")
    raw = retried(lambda: hf_hub_download(src["dataset"], src["file"], repo_type="dataset", revision=src["revision"]))
    print(lgc_rows.build(raw, args.work / "rows"))
    for name, frozen, updates in (("train.jsonl", P.RECIPE, P.UPDATES), ("screen.jsonl", P.SHORT, P.SHORT_UPDATES)):
        got = packed(args, name)
        other = {k: got.get(k) for k, v in {**frozen, "updates": updates}.items() if got.get(k) != v}
        print(f"{name}: {'the frozen tokens' if not other else f'other tokens than the frozen ones: {other}'}")
        if other:
            return 15
    shutil.copy(raw, args.work / "data.json")                         # the scored items are read from it later, offline
    return 0


def optimizer(args) -> int:
    """The candidate's own test that its optimizer step gives the same bits without a copy of all adapters. pytest goes beside the reader's
    environment, never into it. The result is recorded; nothing here ends the box."""
    name, test, digest = P.OPTIMIZER_TEST
    beside = args.work / "pytest"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", str(beside), "pytest"])
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider", str(HERE / name), "-k", test], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(beside)})
    print(done.stdout[-6000:], done.stderr[-2000:])
    said = [x.split(" - ")[0] for x in done.stdout.splitlines() if x.startswith(("PASSED", "FAILED", "SKIPPED", "ERROR"))]
    write(args.out / "optimizer.json", {"file": name, "sha256": sha256(HERE / name), "rc": done.returncode, "tests": said, "tail": done.stdout[-1500:]})
    return done.returncode


def fetch(args) -> int:
    snap = snapshot("*.json", "*.txt", "*.safetensors")
    shards = set(json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"].values())
    missing = sorted(n for n in shards if not (snap / n).exists())
    write(args.out / "fetched.json", {"model": P.MODEL, "revision": snap.name, "missing": missing})
    print(f"{len(shards)} shards, {sum((snap / n).stat().st_size for n in shards - set(missing))} bytes; missing: {missing}")
    return 15 if missing else 0


# ---- the screen -------------------------------------------------------------------------------------------------------------
class NoPlan(SystemExit):
    """``loggetta plan`` gave none: its reason."""


def planned(args, rows_file: str, options: list, name: str) -> tuple:
    """``(plan, options)`` of ``loggetta plan`` with these options; when its estimate calls the way too big, with a bigger budget typed."""
    out = args.out / "plans" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.unlink(missing_ok=True)                                      # a plan of another try is no answer to this one
    log = args.out / "logs" / f"plan-{name}.log"
    for more in ([], P.ANYWAY):
        with log.open("a") as f:
            subprocess.run([sys.executable, "-m", "loggetta", "plan", P.MODEL, "--dataset", str(args.work / "rows" / rows_file), *options, *more, "--out", str(out)],
                           stdout=f, stderr=subprocess.STDOUT)
        plan = read(out)
        if plan and plan["status"] == "feasible":
            return plan, options + more
    said = [line.strip() for line in log.read_text(errors="replace").splitlines() if line.strip()]
    raise NoPlan(str((plan or {}).get("refusal") or (said or ["it said nothing"])[-1])[:300])


def screen(args) -> int:
    import torch
    from experts4bit_qlora.recipe import QLoRASetup, prepare_qlora_training
    from lgc_cli import OptimizerPeak, counters, since
    from loggetta import Workload
    from loggetta.backends.experts4bit import loss_rule
    from loggetta.backends.experts4bit_train import loss_branch, loss_branch_counters, train_loop
    from loggetta.data import TrainingData, prepare_data
    from loggetta.measure import DriverMemorySampler
    from loggetta.pace import out_of_memory
    from transformers import AutoTokenizer

    group, host = args.name, P.box(args.run_id)[1]
    changed, listed = P.GROUPS[group]
    plan, options = planned(args, "screen.jsonl", [*P.GROUP_OPTIONS[group], "--micro-batch", "4", "--loop", "stock"], f"screen-{group}")
    setup = plan["selected"]["setup"]
    if any(setup[k] != v for k, v in changed.items()):
        raise SystemExit(f"the plan's setup is not this group's: {setup}")
    w = plan["workload"]
    common = {k: w[k] for k in ("optimizer", "learning_rate", "lr_schedule", "warmup_steps", "seed", "loss_in_chunks") if w.get(k) is not None}
    per = P.ROWS_PER_UPDATE
    inside = None
    if DEVICE == "cuda":
        torch.zeros(1, device="cuda")
        inside = OptimizerPeak(torch.cuda)
    began = time.monotonic()
    doc = {"group": group, "setup": setup, "loss_in_chunks": w.get("loss_in_chunks"), "options": options, "first": [], "second": []}
    rule = Workload(seq_len=w["seq_len"], micro_batch=per, grad_accum=1, steps=1, rows=per, **common)
    with prepare_data(AutoTokenizer.from_pretrained(P.MODEL), P.SECOND * per, w["seq_len"], TrainingData.from_dict(w["data"]), seed=w["seed"] or 0,
                      cache_dir=str(args.work), max_passes=1) as data, DriverMemorySampler() as watch:
        with loss_rule(rule):                                # the full runs load by the plan's rule for the loss, and so do these
            prep = prepare_qlora_training(P.MODEL, QLoRASetup(**setup), device=DEVICE)
        doc["load_seconds"] = time.monotonic() - began
        start = [p.detach().cpu().clone() for p in prep.trainable]

        def timed(way, updates):
            """``updates`` of the same rows from the same adapters, in the package's own loop; its step times and peaks."""
            with torch.no_grad():
                for p, was in zip(prep.trainable, start):
                    p.copy_(was)
                    p.grad = None
            work = Workload(seq_len=w["seq_len"], micro_batch=way["micro_batch"], grad_accum=per // way["micro_batch"], steps=updates, rows=updates * per,
                            loop=way["loop"], **common)
            before, whole, meas, failed = counters(), loss_branch_counters(), {}, None
            try:
                out = train_loop(prep.model, prep.trainable, P.MODEL, work, watch, meas, prepared_data=data, device=DEVICE, log=lambda *a, **k: None)
            except Exception as error:                      # out of memory is a reading; any other error is one that ends this way
                failed = {"status": "DOES_NOT_FIT" if out_of_memory(error) else "FAILED", "error": f"{type(error).__name__}: {str(error)[:600]}"}
            got = {**way, "updates": updates, "paths": since(before), "loss": loss_branch(prep.model, whole, loss_branch_counters()).get("branch"),
                   "optimizer_step_peak_bytes": inside and inside.take()}
            if failed:                                      # outside the handler: the failed frames and what they held are gone
                gc.collect()
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()
                return {**got, **failed}
            return {**got, "status": "TIMED", "step_seconds": meas["step_seconds"], "device_peak_bytes": meas["device_peak_bytes"],
                    "device_reserved_peak_bytes": meas["device_reserved_peak_bytes"], "losses": out["correctness"]["losses"]}

        for way in P.ways(group, host):
            doc["first"].append(timed(way, P.FIRST))
            print(json.dumps(doc["first"][-1]), flush=True)
            write(args.out / "screens" / f"{group}.json", doc)
        for r in P.best(doc["first"], P.BEST):
            doc["second"].append(timed({k: r[k] for k in ("micro_batch", "loop")}, P.SECOND))
            print(json.dumps(doc["second"][-1]), flush=True)
            write(args.out / "screens" / f"{group}.json", doc)
    doc["seconds"] = time.monotonic() - began
    write(args.out / "screens" / f"{group}.json", doc)
    return 0


def screens_of(args) -> dict:
    return {g: s for g in P.GROUPS if (s := read(args.out / "screens" / f"{g}.json"))}


def needs(args) -> int:
    said = read(args.out / "finalist.json") or read(args.out / "no_finalist.json") or {}
    print(round(P.full_run_seconds(screens_of(args), [P.name_of(r) for r in said.get("refused", ())])))
    return 0


def finalist(args) -> int:
    """The way that runs in full against the automatic one: the best way timed that the planner takes, written down before either starts, with the
    better ones that it refused, their times and its words. Beside those, or a screen that is not whole, the choice can fail, but not pass. 29
    without a finalist, and then ``no_finalist.json`` says why: no way ended, or the planner took none."""
    screens, refused = screens_of(args), []
    for n, way in enumerate(P.finalists(screens), 1):
        try:
            plan, options = planned(args, "train.jsonl", P.options(way), f"finalist-{n}")
            setup, seen = plan["selected"]["setup"], screens[way["group"]]["setup"]
            if setup == seen:
                break
            why = f"its plan has another setup than its screen: {setup} and {seen}"
        except NoPlan as error:
            why = f"its plan was refused: {error}"
        refused.append({**P.name_of(way), "median_step_seconds": P.median(way), "why": why})
        print(json.dumps(refused[-1]), flush=True)
    else:
        why = f"the planner took none of the {len(refused)} ways that were timed; the best one: {refused[0]['why']}" if refused else "no way of the screen ran to its end"
        write(args.out / "no_finalist.json", {"why": why, "refused": refused})
        print(why)
        return 29
    doc = {**P.name_of(way), "median_step_seconds": P.median(way), "options": options, "refused": refused,
           "screen": P.unfinished(screens, P.box(args.run_id)[0][3])}
    write(args.out / "finalist.json", doc)
    print(json.dumps(doc))
    return 0


# ---- one full run -----------------------------------------------------------------------------------------------------------
def held(pid) -> tuple:
    """Bytes of ``pid`` that cannot be dropped and read again (its own pages and shared ones, which hold pinned memory), and those swapped out."""
    try:
        kb = {k: int(v.split()[0]) * 1024 for k, v in (x.split(":", 1) for x in open(f"/proc/{pid}/status") if x.startswith(("RssAnon", "RssShmem", "VmSwap")))}
    except (OSError, ValueError, IndexError):
        return 0, 0
    return kb.get("RssAnon", 0) + kb.get("RssShmem", 0), kb.get("VmSwap", 0)


#: where Linux counts them, in its newer and its older form: the name of the group in /proc/self/cgroup, its folder, its file
KILL_COUNTS = (("", "sys/fs/cgroup", "memory.events"), ("memory", "sys/fs/cgroup/memory", "memory.oom_control"))


def system_kills(root=Path("/")):
    """How many processes of this process's own group the system has ended for want of memory, by its own count; None where it shows none. A
    container mostly sees its own group as the whole tree. Where it sees the host's, its own is further down, and the top one counts others."""
    own = {}
    with contextlib.suppress(OSError):
        for line in (root / "proc/self/cgroup").read_text().splitlines():
            _, names, path = line.split(":", 2)
            own.update(dict.fromkeys(names.split(","), path.strip("/")))
    for name, tree, file in KILL_COUNTS:
        for folder in (root / tree / own.get(name, ""), root / tree):
            with contextlib.suppress(OSError):
                if found := re.search(r"^oom_kill (\d+)$", (folder / file).read_text(), re.M):
                    return int(found[1])
    return None


def follow(command: list, out, seconds: float, stop=lambda: False, **how) -> dict:
    """``command`` from its start to its end, watched from outside once a second.

    ``code`` is what the process left, None when it was not gone ``DIES_WITHIN_S`` after a kill: then ``stuck.json`` says so, and the box starts
    nothing more on the card. ``ending`` says whether an end was attempted here: at the ``limit``, or because ``stop`` ``asked``. ``rc`` is what the
    run is judged by. It is ``code``, but for one case: 124 says that the run was seen running after its limit and then left -9 or nothing. It does
    not say who ended it. A run that left any other code ended by itself. ``alive_seconds`` is when it was last seen running, and all that is known
    of its time; ``seconds`` holds the time it took to die too. Both, and the order of the runs, come from a clock that nobody sets; ``began`` and
    ``ended`` are the time of day, to be read and no more. ``system_kills`` is the system's own count before and after, ``memory_lines`` are
    the lines of its output that say that memory ran out, and ``card_unanswered`` is how often the card gave no answer."""
    out.mkdir(parents=True, exist_ok=True)
    idle, since = smi("memory.used"), time.monotonic()
    while DEVICE != "cpu" and not (idle and int(idle[0]) <= P.MAX_USED_MIB) and time.monotonic() - since < 60:
        time.sleep(1)                                                 # the run before it may still be giving the card back
        idle = smi("memory.used")
    began, start, kills, alive, most, swapped, card, unanswered, code, ending = time.time(), time.monotonic(), system_kills(), 0.0, 0, 0, 0, 0, None, None
    with open(out / "output.txt", "w") as log, open(out / "card.txt", "w") as clocks:
        p = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, **how)
        while code is None:
            now = time.monotonic() - start                            # read before the look that shows it still runs
            code = p.poll()
            if code is not None:
                break
            alive = now
            ending = "limit" if alive > seconds else "asked" if stop() else None
            if ending:
                p.kill()                                              # does nothing to one that is over
            else:                                                     # the limit comes first: these looks can take their time
                holds, away = held(p.pid)
                most, swapped = max(most, holds), max(swapped, away)
                used = smi("memory.used,clocks.sm,temperature.gpu,power.draw,utilization.gpu")
                card, unanswered = max(card, int(used[0]) if used and used[0].isdigit() else 0), unanswered + (not used)
                clocks.write(f"{now:.0f} {' '.join(used)}\n")
            try:
                code = p.wait(timeout=P.DIES_WITHIN_S if ending else 1.0)
            except subprocess.TimeoutExpired:
                pass
            if ending:
                break
    end = time.monotonic()
    if stuck := code is None:
        write(out / "stuck.json", {"pid": p.pid, "waited_seconds": P.DIES_WITHIN_S})
    said = [x for x in (out / "output.txt").read_text(errors="replace").splitlines() if x.strip()]
    return {"rc": P.LATE if ending == "limit" and code in (-9, None) else code, "code": code, "ending": ending, "stuck": stuck, "began": began, "ended": time.time(),
            "steady_began": start, "steady_ended": end, "seconds": end - start, "alive_seconds": alive, "system_kills": [kills, system_kills()],
            "memory_lines": [x.strip()[:300] for x in said if P.OUT_OF_MEMORY.search(x)][:5], "idle_mib": int(idle[0]) if idle else None,
            "host_held_peak_bytes": most, "host_swapped_bytes": swapped, "card_peak_mib": card, "card_unanswered": unanswered, "last_line": said[-1][:400] if said else ""}


def reader(args, name: str, rows_file: str, options: list, own: tuple = ()) -> tuple:
    """``(command, run folder)``: what a reader types, through ``lgc_cli.py``. The folder is outside the evidence: its saves are too big to copy back."""
    out, folder = args.out / "runs" / name, args.work / "runs" / name
    return [sys.executable, str(HERE / "lgc_cli.py"), str(out / "paths.json"), *own, "train", P.MODEL, "--dataset", str(args.work / "rows" / rows_file), *options,
            "--out", str(folder), "--adapter-out", str(args.work / "adapters" / name)], folder


def record(out, folder, **more) -> dict:
    """The run's record, with the package's own receipt in it, and the setup of the plan it wrote down at its start: a run that was stopped has
    no more. Half a file, from a run that died while it wrote one, counts as missing and is named under ``unreadable``."""
    for f in [*sorted(folder.glob("*.json")), *folder.glob("*/plan.json"), *folder.glob("*/starts.jsonl"), *folder.glob("*/start-over.json")]:
        shutil.copy(f, out / ("receipt.json" if f.parent == folder else f.name))
    names = ("receipt.json", "plan.json", "paths.json")
    receipt, plan, paths = got = [read(out / n) for n in names]
    doc = {**more, "paths": paths, "planned_setup": (plan or {}).get("plan", {}).get("selected", {}).get("setup"), "receipt": receipt,
           "unreadable": [n for n, d in zip(names, got) if d is None and (out / n).exists()]}
    write(out / "run.json", doc)
    print(json.dumps({k: doc[k] for k in ("name", "rc", "seconds", "host_held_peak_bytes", "card_peak_mib")}))
    return doc


def timed(args) -> int:
    """``automatic``: the reader's command with no setting. ``finalist``: the same with the screen's best way typed. From the start of the
    process to its end, with the adapter saved, the checkpoint on this disk and nothing fetched."""
    options = [] if args.name == "automatic" else read(args.out / "finalist.json")["options"]
    command, folder = reader(args, args.name, "train.jsonl", options)
    out = args.out / "runs" / args.name
    record(out, folder, name=args.name, options=options, **follow(command, out, args.seconds))
    return 0


# ---- the adapter ------------------------------------------------------------------------------------------------------------
def questions(tok, items) -> list:
    """The items' questions as tokens, in the chat form with thinking off."""
    import lgc_rows

    D = lgc_rows.scorer()
    return [tok(tok.apply_chat_template([{"role": "user", "content": D.prompt(it)}], tokenize=False, add_generation_prompt=True, enable_thinking=False),
                add_special_tokens=False)["input_ids"] for it in items]


def by_step(torch, model, ids, last: int = 8) -> dict:
    """The ``last`` tokens of one question read one by one, as an answer is written, against the question read in one pass. ``held``: how many
    earlier tokens each step had, one number when every layer had as many. An attention that does not take the earlier tokens over raises
    nothing, in one layer or in all, and every answer is then wrong."""
    x = torch.tensor([ids], device=DEVICE)
    with torch.no_grad():
        whole = model(input_ids=x, use_cache=False, logits_to_keep=last).logits[0].float()
        out = model(input_ids=x[:, :-last], use_cache=True, logits_to_keep=1)
        name = "cache" if getattr(out, "cache", None) is not None else "past_key_values"       # newer transformers renamed it
        layers, held, steps = model.config.num_hidden_layers, [], []
        for i in range(len(ids) - last, len(ids)):
            held.append(sorted({int(getattr(out, name).get_seq_length(n)) for n in range(layers)}))
            out = model(input_ids=x[:, i:i + 1], use_cache=True, **{name: getattr(out, name)})
            steps.append(out.logits[0, -1].float())
    return {"tokens": len(ids), "layers": layers, "held": held, "worst_difference": float((torch.stack(steps) - whole).abs().max()), "largest": float(whole.abs().max())}


def compared(torch, model, tok, items) -> dict:
    """:func:`by_step` of the first few questions, and why no answer would count: what they show, or the error that ended this check."""
    read = []
    try:
        for it in items[:P.ASKED]:
            read.append({"id": it["id"], **by_step(torch, model, questions(tok, [it])[0])})
        why = P.says_otherwise(read)
    except Exception as error:
        why = f"the comparison of both ways to read ended with {type(error).__name__}: {str(error)[:300]}"
    return {"by_step": read, **({"not_counted": why} if why else {})}


def answers(torch, model, tok, items, cap: int = 320):
    """Greedy answers, all items at once."""
    import lgc_rows

    D = lgc_rows.scorer()
    ids, pad = questions(tok, items), tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    width = max(map(len, ids))
    x = torch.tensor([[pad] * (width - len(i)) + i for i in ids], device=DEVICE)
    mask = torch.tensor([[0] * (width - len(i)) + [1] * len(i) for i in ids], device=DEVICE)
    y = model.generate(input_ids=x, attention_mask=mask, max_new_tokens=cap, do_sample=False, use_cache=True, num_beams=1, pad_token_id=pad,
                       eos_token_id=sorted({tok.eos_token_id, pad}), temperature=None, top_p=None, top_k=None)
    said = [tok.decode(row, skip_special_tokens=True) for row in y[:, width:]]
    return [{"id": it["id"], "ok": bool(D.score_api(it, t)[0]), "text": t} for it, t in zip(items, said)]


def reload(adapter):
    """``(model, tokenizer, use)`` from the saved folder alone. ``use("base")`` puts every up-projection at zero, which is the untrained model."""
    import torch
    from loggetta import load_adapter
    from transformers import AutoTokenizer

    model, tok = load_adapter(str(adapter), device=DEVICE), AutoTokenizer.from_pretrained(str(adapter))
    up = [p for n, p in model.named_parameters() if "lora_B" in n]
    trained = [p.detach().clone() for p in up]

    def use(which) -> None:
        with torch.no_grad():
            for p, t in zip(up, trained):
                p.copy_(t if which == "adapter" else torch.zeros_like(t))

    return model, tok, use


def score(args) -> int:
    """The held-out loss with the saved adapter and without it, in a process of its own."""
    import torch
    from loggetta.data import TrainingData, encode_masked, resolve_loss

    began = time.time()
    model, tok, use = reload(args.work / "adapters" / args.name)
    spec = TrainingData(source=str(args.work / "rows" / "held.jsonl"))
    loss_kind = resolve_loss(spec, "chat")
    held_out = [encode_masked(tok, json.loads(x), spec, "chat", loss_kind) for x in open(spec.source, encoding="utf-8")]
    doc = {"name": args.name, "load_seconds": time.time() - began, "held_rows": len(held_out), "held_tokens": sum(sum(m[1:]) for _, m in held_out), "loss": {}}
    for which in ("adapter", "base"):
        use(which)
        total = 0.0
        with torch.no_grad():
            for ids, mask in held_out:
                x = torch.tensor([ids], device=DEVICE)
                loss = model(input_ids=x, labels=x.masked_fill(torch.tensor([mask], device=DEVICE) == 0, -100), use_cache=False).loss
                total += float(loss) * sum(mask[1:])
        doc["loss"][which] = total / doc["held_tokens"]
    write(args.out / "scores" / f"{args.name}.json", doc)
    print(json.dumps(doc["loss"]))
    return 0


def calls(args) -> int:
    """The tool calls of the scored items, a batch at a time, each with the adapter and then without it: when the time does not do for all, both
    have answered the same first ones. The next batch starts only when it fits, and every whole pair is on the disk. Where the answers would not
    count, none is written: that can take an hour."""
    import torch
    from lgc_rows import IDS, items

    began = time.time()
    model, tok, use = reload(args.work / "adapters" / args.name)
    scored = items(args.work / "data.json", {"scored": json.loads(IDS.read_text())["parts"]["scored"]["ids"]})["scored"]
    longest, doc = 0.0, {"name": args.name, **compared(torch, model, tok, scored), "calls": {"adapter": [], "base": []}}
    write(args.out / "scores" / f"{args.name}-calls.json", doc)
    if why := doc.get("not_counted"):
        print(f"no answers: {why}")
        return 0
    for i in range(0, len(scored), args.batch):
        start = time.time()
        if start + longest > began + args.seconds:
            break
        for which in ("adapter", "base"):
            use(which)
            with torch.no_grad():
                doc["calls"][which] += answers(torch, model, tok, scored[i:i + args.batch])
        longest = max(longest, time.time() - start)
        print({k: f"{sum(a['ok'] for a in v)} of {len(v)}" for k, v in doc["calls"].items()}, flush=True)
        write(args.out / "scores" / f"{args.name}-calls.json", doc)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("pins", "optimizer", "rows", "fetch", "screen", "needs", "finalist", "timed", "score", "calls"))
    p.add_argument("name", nargs="?")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--run-id", default=os.environ.get("TC1_RUN_ID"))
    p.add_argument("--seconds", type=float, default=float("inf"))
    p.add_argument("--batch", type=int, default=25)
    args = p.parse_args(argv)
    (args.out / "logs").mkdir(parents=True, exist_ok=True)
    return globals()[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
