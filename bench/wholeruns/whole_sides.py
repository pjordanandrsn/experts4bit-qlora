# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""What each side of the whole runs is started with, and which setting is tried next (bench/fullpass/WHOLERUNS-PREREG.md).

``START`` is a side's own documented example for this model. ``CHANGES`` are the settings tried after it, in this order. Every value that is
not in one of its pages is named in ``OURS``. Standard library only: this runs before anything is installed."""

import itertools
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

MODEL = {"e4b": "Qwen/Qwen3-30B-A3B", "unsloth": "Qwen/Qwen3-30B-A3B", "axolotl": "nvidia/Qwen3-30B-A3B-NVFP4"}
SIDES = tuple(MODEL)
EXAMPLES, SHORT, TRIAL = 3000, 1000, 480
SMALL = 160                                                # examples of the rehearsal on two layers. Packed, they are at least two updates of 16 rows
BUSIER = 4                                                 # busy threads of the machine over the mean of the start's two runs. A change that was tried on such a host is named; nothing hangs on it
TIE = 0.02                                                 # below this, or below the gap between the two runs of the start, a change is not faster
GBIT = 125e6                                               # bytes a second at 1 Gbit/s
RECIPE = {"r": 16, "alpha": 32, "lr": 2e-4, "weight_decay": 0.01, "warmup": 0.1, "schedule": "cosine", "epochs": 1, "seq": 2048}

START = {"e4b": {"micro_tokens": 2048, "accum": 4, "attn_4bit": True, "keep_layers_under_gb": None},
         "unsloth": {"micro": 2, "accum": 8, "backend": None, "router_aux": None, "packing": None, "model": MODEL["unsloth"]},
         "axolotl": {"kernel": "sonicmoe", "backend": None, "fused_attn": False, "packing": True}}
CHANGES = {"e4b": ({"keep_layers_under_gb": 30}, {"micro_tokens": 4096, "accum": 2}, {"micro_tokens": 8192, "accum": 1}),
           "unsloth": ({"backend": "unsloth_triton"}, {"router_aux": 0.0}, {"micro": 8, "accum": 2}),
           "axolotl": ({"kernel": "scattermoe"}, {"fused_attn": True})}                                                     # what was taken off this list, and why: WHOLERUNS-AMENDMENT-3.md
#: values above that stand on no page of the side
OURS = {"e4b": {"attn_4bit": "all sides train in 4 bits here; the recipe's own default holds the attention in 16", "keep_layers_under_gb": "the card has 34 GB; the guide only says to stay well below that",
                "torch==2.14.1": "its page names no torch, and pip then takes the newest. Named, so that all three run on one build of torch (WHOLERUNS-AMENDMENT-2.md)"},
        "unsloth": {"--torch-backend=cu130": "its page says auto, which goes by the machine's driver. Named, so that all three run on one build of torch"}, "axolotl": {}}

#: the install command on each side's own page, with the version of this plan put in
INSTALL = {"e4b": ("python3 -m venv {env}", "{env}/bin/pip install torch==2.14.1 'experts4bit-qlora[train,fast]=={version}'"),
           "unsloth": ("uv venv {env}", "uv pip install --python {env}/bin/python unsloth=={version} --torch-backend=cu130"),
           "axolotl": ("uv venv --python 3.12 {env}", "UV_TORCH_BACKEND=cu130 uv pip install --python {env}/bin/python 'axolotl[deepspeed]=={version}'",
                       "uv pip install --python {env}/bin/python 'quack-kernels==0.6.1' 'nvidia-cutlass-dsl==4.6.0' 'apache-tvm-ffi>=0.1.10,<0.2'")}

#: e4b's, on a development box before the release is published: the release's own two commits, from the public repositories (whole_commits.json). Never in the
#: race. One such install has hung on a rented machine, so git gives up on a transfer that stands still for 20 seconds, and the same command is given again
AT_COMMITS = ("python3 -m venv {env}", "export GIT_HTTP_LOW_SPEED_LIMIT=1000 GIT_HTTP_LOW_SPEED_TIME=20 GIT_TERMINAL_PROMPT=0; for i in 1 2 3; do {env}/bin/pip install torch==2.14.1 'experts4bit-qlora[train,fast] @ git+https://github.com/pjordanandrsn/experts4bit-qlora@{experts4bit-qlora}' "
              "'grouped-nf4-gemm @ git+https://github.com/pjordanandrsn/grouped-nf4-gemm@{grouped-nf4-gemm}' && exit 0; sleep 5; done; exit 1")

#: Axolotl's optional package that is built on the machine, in the range its release asks for. Built once by itself first, so that a build that fails or hangs has a name
DEEPSPEED = ("uv venv --python 3.12 {env}", "uv pip install --python {env}/bin/python --no-deps 'deepspeed>=0.18.6,<0.20.0'")
DRIVERS = (580, 615)                                       # torch's CUDA 13.0 build needs 580. From 615 on our other benchmarks refuse a card too (bench/tc1/pos85.py)
FIRST = "e4b"                                              # the development box that starts first, and installs all three sides before it fetches a model
NOT_SCORED = "WHOLE_NOT_SCORED"                            # set for a training that nobody scores
SAVED = b"WHOLE-RUN: the adapter is saved"                 # what whole_train.py prints when the file is closed. The clock has stopped, and what follows is ours

# ---- whose fault a stop is, as its reader names it. Whose program it was that stopped is written down by the box ------------------
VOID, MISS = ("machine", "network", "box", "kit"), ("library", "instructions")          # box: its paid hours ran out

# ---- the longest that a step may take, in seconds -----------------------------------------------------------------------------
LIMIT_S = {"floors": 120, "install e4b": 600, "install unsloth": 600, "install axolotl": 900, "uv": 120, "proof": 300, "deepspeed": 600, "packages": 60, "data": 300, "rows": 180,
           "fetch 61 GB": 1500, "fetch 18 GB": 600, "trial": 480, 3000: 1800, 1000: 780, "trial axolotl": 1200, "3000 axolotl": 3000, "1000 axolotl": 1600, "few axolotl": 900, "after": 400, "after, not scored": 120, "check": 900, "exact": 1200, "few": 300, "development": 780, "untrained development": 2400, "untrained loss": 400, "small": 900,
           "held": 1200, "untrained held": 2100}            # these two are guesses. They are set anew from what the development boxes measure, before any race (WHOLERUNS-AMENDMENT-3.md)
BOX_S = 6 * 3600                                           # the longest a box may run
START_S, END_S = 12 * 60, 5 * 60                           # of those hours: until the machine is up and the kit is on it, and to bring the receipts home


TOO_LONG = 5                                               # the exit code of a score that has seen, after its first answers, that it cannot end in its time


class Refused(ValueError):
    pass


def require(ok, why):
    if not ok:
        raise Refused(why)


def kit_last(root):
    """The kit's root goes to the end of the search path. It also holds e4b's source, and what is scored is the installed release."""
    sys.path[:] = [p for p in sys.path if p != str(root)] + [str(root)]


def processors(root="/sys/fs/cgroup"):
    """How many processors this machine lets us use: a container's quota, or all of them. torch starts a thread for every other processor that it sees,
    and under a quota those stand in each other's way."""
    there = os.cpu_count() or 1
    try:
        new, old = Path(root) / "cpu.max", Path(root) / "cpu"
        most, period = new.read_text(encoding="ascii").split() if new.is_file() else ((old / f"cpu.cfs_{k}_us").read_text(encoding="ascii").strip() for k in ("quota", "period"))
        return max(1, min(there, int(most) // int(period))) if most not in ("max", "-1") else there
    except (OSError, ValueError):                          # no such files here
        return there


def threads():
    """For what we do not time: scores, digests and checks. A training that is timed starts as its own user's would."""
    return {"OMP_NUM_THREADS": str(processors())}


def e4b_used(root):
    """Which e4b this process has loaded: its version, and whether it is the kit's own copy."""
    m = sys.modules.get("experts4bit_qlora")
    return m and {"version": getattr(m, "__version__", None), "of_the_kit": Path(m.__file__).resolve().is_relative_to(Path(root).resolve())}


def boxes(sides):
    """The six boxes of the race: [{"order", "seed"}]. Three sides have six orders. Two have two, and each comes three times, by turns."""
    orders = list(itertools.permutations(sides))
    return [{"order": list(orders[i % len(orders)]), "seed": i + 1} for i in range(6)]


def installs(side):
    """What a development box installs, in this order. The first box shows that all three can be installed at all."""
    return (side, *(s for s in SIDES if s != side)) if side == FIRST else ("e4b", side)


def limit_of(side, examples):
    """The name in ``LIMIT_S`` of a training, or of the ``few`` first answers. A new process of Axolotl's starts slowly: under an earlier release its first three
    steps took about eight minutes here (bench/h2h-2026-10-02/tc1/RESULTS-tc1-nativebest.md), and its first eight losses up to three (receipts/tc1-5090-33)."""
    what = "trial" if examples == TRIAL else examples
    return f"{what} axolotl" if side == "axolotl" else what


def schedule(side):
    """Every step that a side's development box may take: [the names in ``LIMIT_S``]."""
    trials, trial, twice, ours = 2 + len(CHANGES[side]), limit_of(side, TRIAL), 2 if may_unpack(side) else 1, side == "e4b"
    after = "after, not scored" if side == "axolotl" else "after"                                 # after its clock only its rows are counted
    models = {"e4b": ["fetch 61 GB"], "unsloth": ["fetch 61 GB"] * 2, "axolotl": ["fetch 18 GB", "fetch 61 GB"]}[side]              # the last is e4b's, for the untrained model and the pace
    return ["floors", "install e4b", *["proof"] * ours, "uv", *(["deepspeed"] if side == FIRST else []), *(f"install {s}" for s in installs(side) if s != "e4b"), *["packages"] * len(installs(side)), "data", "rows", *([] if ours else ["small", "after, not scored"]), *models,
            "untrained development" if ours else "untrained loss", *["check"] * 2 * ours, *[trial] * trials, *[after] * len(forms(side)), *["after, not scored"] * (trials - len(forms(side))),
            *[limit_of(side, "few")] * len(forms(side)), *[limit_of(side, EXAMPLES), after, limit_of(side, SHORT), after] * twice, *["development"] * 2 * twice, *([] if ours else ["trial", "after, not scored"])]


EXACT = ("floors", "install e4b", "packages", "proof", "data", "rows", "fetch 61 GB", "exact", "exact", "exact")            # the box of WHOLERUNS-AMENDMENT-4.md


def race_schedule(sides):
    """The same for a box of the race, without the sides' own limits."""
    return ["floors", "install e4b", "uv", "data", "rows", *["after", "packages"] * len(sides), "untrained held", *["held"] * len(sides)]


def seconds(steps):
    return sum(LIMIT_S[s] for s in steps)


def may_unpack(side):
    """Packing can leave Unsloth fewer updates than 16 rows an update make. Axolotl's packed row is an update of its own, and e4b does not pack."""
    return side == "unsloth"


def install(side, env, version, commits=None):
    """The lines of a side's install command. ``version`` is a published release and nothing else; ``commits`` ({package: commit}) are e4b's on a development box."""
    require(re.fullmatch(r"\d+(\.\d+)*", version), f"{side}: {version} is not a published release")
    if side == "e4b" and commits:
        require(all(re.fullmatch("[0-9a-f]{40}", c) for c in commits.values()), f"not full commits: {commits}")
        return [line.format(env=env, **commits) for line in AT_COMMITS]
    return [line.format(env=env, version=version) for line in INSTALL[side]]


def merges(settings):
    """Whether the merged checkpoint is the trained model. By Axolotl's page that is so when it trains merge-aware, which needs SonicMoE."""
    return settings.get("kernel") == "sonicmoe"


def form(settings):
    """What a run delivers, by name."""
    return "merged checkpoint" if merges(settings) else "adapter"


def forms(side):
    """Every form in which a side's trials can deliver."""
    return {form({**START[side], **change}) for change in ({}, *CHANGES[side])}


def scorer(run, digest):
    """Who answers for a trained model: the common program if its base weights are that program's, byte for byte, and otherwise the side's own library.
    e4b has no such way out. It is scored by the common program, like the others, or not at all (None)."""
    facts = run.get("facts") or {}
    same = facts.get("common") and (facts.get("base") or {}).get("digest") == digest
    return "common" if same else None if run["side"] == "e4b" else "own"


def environment(side, settings):
    """Variables of a side's own process. Usage reports are off: they are nobody's result, and Axolotl waits ten seconds when it isn't told either way."""
    env = {"PYTHONUNBUFFERED": "1", "DO_NOT_TRACK": "1", "AXOLOTL_DO_NOT_TRACK": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
    if side == "unsloth" and settings["backend"]:
        env["UNSLOTH_MOE_BACKEND"] = settings["backend"]
    if side == "axolotl" and settings["backend"]:
        env["AXOLOTL_SONICMOE_NVFP4_BACKEND"] = settings["backend"]
    return env


def axolotl_config(settings, *, rows, out, seed):
    """Axolotl's example for this model with our rows, seed and weight decay. JSON is YAML, so nothing has to be installed to write it."""
    kernel = {"use_sonicmoe": True, "nvfp4_merge_aware": True} if merges(settings) else {"use_scattermoe": True}
    return {"base_model": model_of("axolotl", settings), "plugins": ["axolotl.integrations.kernels.KernelsPlugin"], **kernel, "strict": False,
            "datasets": [{"path": str(rows), "ds_type": "json", "type": None}], "dataset_prepared_path": f"{out}/prepared", "val_set_size": 0, "output_dir": str(out),
            "sequence_len": RECIPE["seq"], "sample_packing": settings["packing"], "attn_implementation": "flash_attention_2",
            **({"fused_attn_kernel": True} if settings["fused_attn"] else {}),
            "adapter": "lora", "lora_r": RECIPE["r"], "lora_alpha": RECIPE["alpha"], "lora_dropout": 0, "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "lora_target_parameters": ["experts.gate_up_proj", "experts.down_proj"], "micro_batch_size": 1, "gradient_accumulation_steps": 1, "num_epochs": RECIPE["epochs"],
            "optimizer": "adamw_torch_fused", "lr_scheduler": RECIPE["schedule"], "learning_rate": RECIPE["lr"], "warmup_ratio": RECIPE["warmup"],
            "weight_decay": RECIPE["weight_decay"], "bf16": "auto", "tf32": "auto", "activation_checkpointing": True, "logging_steps": 1, "saves_per_epoch": 1, "seed": seed}


def commands(side, settings, *, env, kit, rows, out, seed):
    """[(name, argv)] from the installed library to the file that holds the trained model."""
    if side == "axolotl":
        steps = [("train", [f"{env}/bin/axolotl", "train", f"{out}/config.yaml"])]
        return steps + ([("merge", [f"{env}/bin/axolotl", "merge-lora", f"{out}/config.yaml"])] if merges(settings) else [])
    return [("train", [f"{env}/bin/python", f"{kit}/bench/wholeruns/whole_train.py", side, "--rows", str(rows), "--settings", json.dumps(settings), "--seed", str(seed), "--out", str(out)])]


def fetch(side, settings, *, env, kit, rows, out):
    """Everything that a training with these settings downloads, once, before the trials: the library's own load where it has one of its own."""
    if side == "axolotl":
        return [f"{env}/bin/python", "-c", "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1])", MODEL["axolotl"]]
    return [f"{env}/bin/python", f"{kit}/bench/wholeruns/whole_train.py", side, "--load-only", "--rows", str(rows), "--settings", json.dumps(settings), "--out", str(out)]


def count_rows(env, out):
    """How many rows Axolotl trained on, by the data that it prepared itself. Read once its clock has stopped."""
    return [f"{env}/bin/python", "-c", "import json, sys, glob; from datasets import load_from_disk; print(json.dumps({'rows': sum(len(load_from_disk(d)) for d in glob.glob(sys.argv[1] + '/*/'))}))", f"{out}/prepared"]


def model_of(side, settings):
    return settings.get("model", MODEL[side])


def result(side, settings, out):
    """What the run delivers: one file, or the folder of the merged checkpoint."""
    return f"{out}/merged" if merges(settings) else f"{out}/adapter_whole.pt" if side == "e4b" else f"{out}/adapter_model.safetensors"


# ---- the trials ----------------------------------------------------------------------------------------------------------
def predicted(model_bytes, install_s, install_bytes, trial, examples=EXAMPLES):
    """The whole time a side would take for ``examples``, from one trial: install and download with their bytes at 1 Gbit/s, the trial as
    measured, and the rest at the pace of its second half. ``trial``: ``seconds``, ``loss_at`` (when each update's loss was printed) and ``examples``."""
    at = trial["loss_at"]
    require(len(at) >= 4, "a trial with fewer than four updates gives no pace")
    half = len(at) // 2
    pace = (at[-1] - at[half - 1]) / (len(at) - half)
    more = len(at) * (examples / trial["examples"] - 1)
    return install_s + (install_bytes + model_bytes) / GBIT + trial["seconds"] + more * pace


def replay(side, done):
    """What the trials so far decide. ``done``: [{"settings", "predicted_s"}] in the order they ran, ``predicted_s`` None for one that did not run
    to its end. Returns (kept, next settings or None when all are done, one line for each decision).

    The start runs twice, so that the gap between its two runs is known before anything is held against it. If it does not run, the first change
    that does takes its place, and that one runs twice."""
    results, kept, tie, notes, start = iter(done), None, TIE, [], []

    def host(r):
        """What to say of the machine during this trial. Nothing, if it was as quiet as during the start's two runs."""
        now = (r.get("card") or {}).get("busy")
        if now is None or None in start:
            return " (how busy the machine was is not known)"
        return f" (ON A BUSIER MACHINE: {now:.1f} busy threads against {statistics.fmean(start):.1f})" if now > statistics.fmean(start) + BUSIER else ""
    for change in ({}, *CHANGES[side]):
        settings = {**(kept["settings"] if kept else START[side]), **change}
        name = json.dumps(change) if change else "the documented start"
        seen, last = [], []
        for _ in range(1 if kept else 2):
            r = next(results, None)
            if r is None:
                return kept, settings, notes
            require(r["settings"] == settings, f"{side}: the trials were run in another order than the plan's")
            seen.append(r["predicted_s"])
            last.append(r)
            if r["predicted_s"] is None:
                break
        if None in seen:
            notes.append(f"{name}: did not run to its end, not kept")
        elif not kept:
            mean = sum(seen) / 2
            start = [(x.get("card") or {}).get("busy") for x in last]
            kept, tie = {"settings": settings, "predicted_s": mean}, max(TIE, abs(seen[0] - seen[1]) / mean)
            notes.append(f"{name}: {seen[0]:.0f} and {seen[1]:.0f} s, so a tie is under {100 * tie:.1f}%")
        elif seen[0] < kept["predicted_s"] * (1 - tie):
            notes.append(f"{name}: {seen[0]:.0f} s against {kept['predicted_s']:.0f}, kept{host(r)}")
            kept = {"settings": settings, "predicted_s": seen[0]}
        else:
            notes.append(f"{name}: {seen[0]:.0f} s against {kept['predicted_s']:.0f}, not kept{host(r)}")
    require(next(results, None) is None, f"{side}: more trials than the plan has")
    return kept, None, notes


def diverged(run):
    """Whether a training ended with a loss that is no number. Hugging Face's Trainer, under Unsloth and Axolotl, hides that by default
    (``logging_nan_inf_filter``): it prints the average of the earlier losses since the last line, and with a line for every update that is 0."""
    return bool(run["losses"]) and (run["losses"][-1] == 0 or not math.isfinite(run["losses"][-1]))


def packs_less(updates):
    """Whether packing left a side fewer updates than 16 rows an update make. Then it is also trained with packing off."""
    return updates < math.ceil(EXAMPLES / 16)
