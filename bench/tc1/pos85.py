#!/usr/bin/env python3
"""TC1 amendment 85 (the ``qwen3pos85`` token): the pins, Unsloth's engagement bars, the gate, the rule and the published sentences.

One file holds everything that is this amendment's own, so that another commit of either framework changes it in one place. The box script
and the drive call it (``check-pins``, ``pip-args``, ``tripwire``, ``knob-env``, ``gate``, ``reduce``), and the tests call the same
functions. TC1's general predicates (C1, the adapters, the counts, the step-0 band) are ``tc1_reduce.py``'s, unchanged. Standard library
only, except ``tripwire``, which imports the installed packages.

THE ARMS. Each side trains as its user would, in ``tc1_trainer_arm.py``: Unsloth in its own trainer, e4b in a plain loop. Two draws a side are
timed and run no profiler. Two more are profiled and give the GPU time and the launch counts, so no judged second comes from a profiled step.
The first profiled draw of each side is also the gate. The step stamps are ``card_clock_timed.py``'s, on both sides.

UNSLOTH'S ENGAGEMENT, for the two pinned commits of ``unsloth`` and ``unsloth_zoo`` and no other. Read from their source; no run has
confirmed it. Unsloth measures free memory and lets some layers keep their activations, so a step's expert forwards F are not fixed
(``unsloth/models/_utils.py:15812``, ``:15534``, ``:15438``). With P = layers x accumulation (192 here), a layer that is recomputed
runs its experts twice a micro-batch and a kept layer once, so F = 2P - the kept layers summed over the step's micro-batches, and P <= F <= 2P.
The kept layers are read from the marks Unsloth's own checkpointing obeys (``_utils.py:15883``), after each forward. Nothing of ours runs
inside its layers. For micro-batches of at most 1,024 positions each step then launches exactly:

    _nf4_grouped_kernel     2F + 2P    the 4-bit base weights inside the product (moe_nf4_grouped.py:744, moe_utils.py:7204-7247)
    _grouped_gemm_kernel    4F + 4P    the two LoRA factors                       (moe_utils.py:7400-7426)
    _grouped_wgrad_kernel        4P    their weight gradients                     (moe_utils.py:1061)

and ``torch._grouped_mm`` never runs. The profile is one census over its steps, so the bars are the formulas summed over them. The two
sources are independent, and a mismatch between them is no answer. A larger micro-batch takes another path, for which nothing is
registered: without padding only step 27 holds one, and with padding none of the profiled steps does.

WHAT THE ARM MAY NOT HAVE SWITCHED OFF. Kept layers and the cache of decoded weights work only inside Unsloth's trainer, and Unsloth itself
decides from free memory how far each goes. So how much they did is reported and never judged. Judged is only what our own arm could spoil:
a callback or an optimizer hook of ours that Unsloth answers by switching a feature off (``switched_off_why``).

PADDING. Unsloth's trainer lays the rows end to end, but tries that on the model first, and pads when its own check fails
(``unsloth/trainer.py:949-1021``, ``unsloth/models/rl.py:6410-6511``). Then padding is its default here: the draw counts, and all its judged
draws must be alike in it. A padded draw without that verdict beside it is not read.

PRECISION. Each side trains its adapters in its own default type: that is how a reader of either gets it. e4b's are bf16 on the experts and
fp32 on attention. Unsloth marks its fp32 adapters while it loads, when they would take a large share of the free memory, and its trainer
then turns them to bf16 and rounds their steps stochastically (``unsloth/models/loader.py:1719-1866``,
``unsloth/optimizers/bf16_stochastic_rounding.py:2296-2399``). So the types and the rounding are read from every arm before its first step and
after its last. Unsloth may do either, but all its judged draws must do the same. The rows, the updates, the rank and the starting values are
matched. The types are not.

ITS CUDA GRAPHS. On this torch Unsloth may run its layers as recorded graphs, and decides that by itself in each run. With graphs on, its
state is the proof and the launches are only reported, but fewer than 4P or more than 6P base launches a step mean that the profiler did not
see the replayed kernels: the GPU time is then not read. Draws in different states are never averaged.

    python3 pos85.py check-pins --families F --e4b-sha S --gnf4-sha S --unsloth V --zoo V [--e4b-env X] [--extra-env X] [--staged DIR]
    python3 pos85.py drive-env                  # the pins as the drive's environment, for the manifest's command
    python3 pos85.py pip-args unsloth|stack|ours|proof
    python3 pos85.py tripwire VERSIONS_TXT      # in the arms' own environment
    python3 pos85.py knob-env
    python3 pos85.py gate RUN_DIR               # prints POS85_GATE PASS | FAIL why; exit 0 | 1
    python3 pos85.py reduce RUN_DIR [--md OUT]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import re
import statistics
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
FAM = "qwen3pos85"

# -- the pins: every version, commit and digest of the kit, here and nowhere else in its code (read on 2026-12-24; the registration fixes
# them). For other commits change this block and the tables of the amendment's text, then run tests/test_tc1_pos85.py. The box script, the
# drive, the manifest and the tests all read it from here. Unsloth's launch counts (KERNELS, below) are one commit's own as well.
HEADS_DAY = "24 December 2026"
#: each project's main branch on that day. The box installs these commits, and source_proof.py holds every installed file to them
SOURCE = {"experts4bit-qlora": ("https://github.com/pjordanandrsn/experts4bit-qlora", "6923073f25cc51602ef44c4044f8852e11f32cde"),
          "grouped-nf4-gemm": ("https://github.com/pjordanandrsn/grouped-nf4-gemm", "51a3abe43c4d19200aa3061605fba2a7fa310fca"),
          "unsloth": ("https://github.com/unslothai/unsloth", "551bc0aff2078cafad8da0fc0d37d5db2376cc99"),
          "unsloth_zoo": ("https://github.com/unslothai/unsloth-zoo", "b049e54bb2a1b760dff3165a7b1f4a908c36ae2d")}
#: what each commit calls itself. It proves nothing: a commit after a release still carries that release's version
PINS = {"experts4bit-qlora": "0.60.0", "grouped-nf4-gemm": "0.53.0", "unsloth": "2026.12.16", "unsloth_zoo": "2026.12.13"}
E4B_SHA, GNF4_SHA = SOURCE["experts4bit-qlora"][1], SOURCE["grouped-nf4-gemm"][1]     # the names the drive and the box script know them by
PINS_OF_ANOTHER_RUN = "fullpass_pins.json"                 # staged beside this file when another run borrows this kit; TC1_POS85_PINS names it before a box is there
E4B_CALLS_PER_FORWARD = 2                                  # e4b's counter: one fused call per projection, and an expert forward has two
TORCH = "2.14.1+cu130"                                    # on both sides; the older rows of this comparison ran on 2.12.1
UNSLOTH_EXTRA = "cu130-torch2141"                          # the extra of Unsloth's own install line for that torch
#: what Unsloth's own install line resolved to on 2026-12-24
STACK = {"bitsandbytes": "0.51.0", "peft": "0.22.0", "accelerate": "1.16.0", "transformers": "5.18.0", "trl": "1.20.0", "triton": "3.8.0",
         "datasets": "4.8.5", "torchao": "0.18.0"}
#: the box may remove torchao when its import breaks Unsloth's (P38 amendment 2), so it is pinned at install and not asserted afterwards
STACK_ASSERTED = tuple(k for k in STACK if k != "torchao")
STACK_IN_RECEIPT = STACK_ASSERTED
HELPER_SHA256 = {"source_proof": "1eb9d4341c5abfdeadcc51b7aba21ed91a3b8f58a61880b596374f690a4bbade",
                 "release_proof": "aff3fc80db8d35bbf94a9aaeed125c9d424cfe93bf16eb0e6868b6f9d03f13e0",
                 "card_clock": "14494c6d045f5840457fb26477c83435f17ecfdf35438a0cfcbd703d6547eba8",
                 "card_clock_timed": "b1049675e97001ca06e8ead32c57074d6444cfcfcc10098e067507dd75ea23c4"}
OWN_IMPORT = {"experts4bit-qlora": "experts4bit_qlora", "grouped-nf4-gemm": "nf4_qlora", "unsloth": "unsloth", "unsloth_zoo": "unsloth_zoo"}
HARNESS_ENV = ("E4B_SHA", "E4B_VENV", "GNF4_SHA", "GNF4_SHA_B")
PYCACHE_PREFIX = "/tmp/tc1-pycache-"
CLOCK_FLOOR, STOCK_WATTS, MIN_MOPS = 2700, 575, 15
DRIVER_BELOW = 615     # in our logs from driver 615, NVML's Reliability flag is on every busy sample that the power limit doesn't hold back, and the clock rule refuses that. Newer ones: assumed
ARM_FILE, HARNESS_FILE = "tc1_trainer_arm.py", "tc1_arm.py"

# -- the arms ------------------------------------------------------------------------------------------------------------------------
E4B, UNSLOTH = "e4b", "unsloth"
BASE = {E4B: "fused_attn4_m_fd", UNSLOTH: "ckpt_unsloth_m_fv"}
NAME = {E4B: "e4b", UNSLOTH: "Unsloth"}
STEPS, STEADY = 60, 10                                     # every arm runs 60 steps; wall time and Unsloth's state are read after the first ten
#: a side's judged arms: two that are timed and run no profiler, and two that are profiled and whose wall time is never judged
SUFFIX = {"timed": "", "profiled": "_prof"}
DRAWS = {(side, kind): (tag + x, tag + x + "_d2") for side, tag in BASE.items() for kind, x in SUFFIX.items()}
WINDOW = (3, 27)                                           # (profiled steps, warm): steps 28..30
HEAVY_TAG, HEAVY_WINDOW = "_s27", (1, 26)                  # step 27 alone: Unsloth's one micro-batch over the cap
KEEP0_TAG = "_keep0"                                       # Unsloth with UNSLOTH_GC_KEEP_LAYERS=0
OLD_LOOP_TAG = "_oldloop"                                  # Unsloth in tc1_arm.py's loop, as in every older row
#: fewer steps than this can't pay for Unsloth's recorded graphs with these rows: its own rule (``unsloth/models/_block_compile.py``,
#: ``_run_pays_for_graphs``) at its best case, where the GPU takes no time at all. Read from its source, not measured
GRAPH_STEPS = 110
#: the UNSLOTH_* names each arm must have run with, and no other. The harness sets this one on every arm; it only prints
ARM_ENV = {"UNSLOTH_ENABLE_LOGGING": "1"}
KEEP0_ENV = {**ARM_ENV, "UNSLOTH_GC_KEEP_LAYERS": "0"}
BACKEND = "grouped_mm"                                     # what Unsloth picks here by itself; no arm asks for it

#: the trained adapter tensors on each side, and the type e4b gives them when nobody asks for another
ADAPTERS = {"experts": 192, "attention": 384}
BF16, FP32 = "torch.bfloat16", "torch.float32"
E4B_PRECISION = {"experts": BF16, "attention": FP32}

# -- the bars ------------------------------------------------------------------------------------------------------------------------
SLOT_CAP = 1024
KERNELS = {"_nf4_grouped_kernel": (2, 2), "_grouped_gemm_kernel": (4, 4), "_grouped_wgrad_kernel": (0, 4)}     # a x F + b x P a step
TORCH_OP = "aten::_grouped_mm"
KEPT_ROWS = 80                                             # tc1_arm.summarize_profile keeps this many rows of each list
HELDOUT_MAX = 0.01
BAR = 0.05                                                 # a side's two draws, and the gap between the sides
ANNOTATION_RE = re.compile(r"^(Optimizer\.step#|ProfilerStep#)")
#: a callback from anywhere else switches Unsloth's weight cache off
KNOWN_CALLBACKS = ("transformers.", "trl.", "unsloth.", "accelerate.", "peft.")
OUR_MODULES = ("__main__.", "tc1_", "card_clock", "pos85")   # where an optimizer hook of this kit would come from


def sha256_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def helper_path(name, staged=None):
    """A staged helper beside this file on the box, or its place in the repository."""
    for path in ([os.path.join(staged, name + ".py")] if staged else
                 [os.path.join(HERE, name + ".py"), os.path.join(HERE, "..", "common", name + ".py")]):
        if os.path.exists(path):
            return path
    return None


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _clock():
    """card_clock_timed.py, run only when it and the card_clock.py beside it are the pinned bytes. None otherwise: every draw is unread."""
    path = helper_path("card_clock_timed")
    beside = os.path.join(os.path.dirname(path), "card_clock.py") if path else ""
    ok = path and os.path.exists(beside) and sha256_file(path) == HELPER_SHA256["card_clock_timed"] and sha256_file(beside) == HELPER_SHA256["card_clock"]
    return _module("_pos85_clock", path) if ok else None


def _reducer():
    """tc1_reduce.py beside this file, with this family registered in it. The general report never prints this family: ``reduce`` does."""
    T = _module("_pos85_tc1_reduce", os.path.join(HERE, "tc1_reduce.py"))
    T.N_LAYERS[FAM], T.ATTN_CENSUS[FAM], T.DENSE_PINS[FAM] = 48, 192, T.DENSE_PINS[T.QDENSE_FAM]
    T.NAMES[FAM] = "Qwen3-30B-A3B (amendment 85)"
    T.FAM_ANCHOR[FAM] = (E4B, BASE[E4B])
    T.EXPECTED[FAM] = [(side, tag) for side in BASE for tag in DRAWS[side, "timed"]]
    T.OWN_ENGAGEMENT_FAMS.add(FAM)
    T.UNCOUNTED_FAMS.add(FAM)
    T.OWN_PRECISION_FAMS.add(FAM)
    return T


# -- before the box, and before any install ------------------------------------------------------------------------------------------
def pins_why(families, e4b_sha, gnf4_sha, unsloth, zoo, e4b_env="", extra_env="", staged=None):
    """Every reason this is not the kit's box, as a list. The drive asks before renting, the box again with its staged files."""
    why = [] if families.split() == [FAM] else [f"the {FAM} token runs alone (got: {families!r})"]
    for name, got, want in (("E4B_SHA", e4b_sha, E4B_SHA), ("GNF4_SHA", gnf4_sha, GNF4_SHA), ("TC1_UNSLOTH_VERSION", unsloth, PINS["unsloth"]),
                            ("TC1_UNSLOTH_ZOO_VERSION", zoo, PINS["unsloth_zoo"])):
        if got != want:
            why.append(f"{name} {got or 'unset'} is not the kit's {want}")
    for name, got in (("TC1_E4B_ENV", e4b_env), ("TC1_ARM_EXTRA_ENV", extra_env)):
        if got:
            why.append(f"{name} is set ({got}): the arms get no extra environment")
    for name, want in HELPER_SHA256.items():
        path = helper_path(name, staged)
        got = sha256_file(path) if path else None
        if got != want:
            why.append(f"{name}.py is {'absent' if got is None else 'sha256 ' + got[:16]}, not the pinned {want[:16]}")
    return why


def repin(path):
    """Other commits of our own two packages, for a run that borrows this kit. Unsloth's stay: the rule is written for that commit."""
    global E4B_SHA, GNF4_SHA
    with open(path, encoding="utf-8") as fh:
        pins = json.load(fh)
    for dist, new in pins.items():
        if dist not in ("experts4bit-qlora", "grouped-nf4-gemm") or not re.fullmatch(r"[0-9a-f]{40}", new.get("commit") or "") or not new.get("version"):
            raise SystemExit(f"{os.path.basename(path)}: no version and commit for {dist}, or not one of our two packages")
    for dist, new in pins.items():
        SOURCE[dist], PINS[dist] = (SOURCE[dist][0], new["commit"]), new["version"]
    E4B_SHA, GNF4_SHA = SOURCE["experts4bit-qlora"][1], SOURCE["grouped-nf4-gemm"][1]


def pins_line():
    return "POS85_PINS " + " ".join([f"e4b {PINS['experts4bit-qlora']} @{E4B_SHA} gnf4 {PINS['grouped-nf4-gemm']} @{GNF4_SHA}",
                                     f"unsloth {PINS['unsloth']} @{SOURCE['unsloth'][1]} unsloth_zoo {PINS['unsloth_zoo']} @{SOURCE['unsloth_zoo'][1]}"] + [f"{k} {v}" for k, v in HELPER_SHA256.items()])


def drive_env():
    """The four assignments the drive and the box check, for the manifest's command."""
    return f"E4B_SHA={E4B_SHA} GNF4_SHA={GNF4_SHA} TC1_UNSLOTH_VERSION={PINS['unsloth']} TC1_UNSLOTH_ZOO_VERSION={PINS['unsloth_zoo']}"


def pip_args(kind):
    """``unsloth`` and ``ours`` are the four commits, as pip takes them. ``stack`` goes with Unsloth's install. ``ours`` goes into the same
    environment afterwards, with every pin but torchao's: the box may have removed that by then, and naming it would put it back. ``proof``
    is the four commits as source_proof.py takes them."""
    git = {k: f"{k}@git+{url}@{commit}" for k, (url, commit) in SOURCE.items()}
    if kind == "proof":
        return list(git.values())
    if kind == "unsloth":
        return [git["unsloth"].replace("unsloth@", f"unsloth[{UNSLOTH_EXTRA}]@", 1), git["unsloth_zoo"]]
    stack = [f"{k}=={STACK[k]}" for k in (STACK if kind == "stack" else STACK_ASSERTED)]
    return stack if kind == "stack" else [git["experts4bit-qlora"], git["grouped-nf4-gemm"], *stack]


def version_lines():
    short = {"experts4bit-qlora": "e4b", "grouped-nf4-gemm": "gnf4"}
    return [*(f"{short.get(k, k)}(t212) {PINS[k]} @{commit}" for k, (_, commit) in SOURCE.items()), f"torch(e4b-t212) {TORCH}",
            *(f"{k}(t212) {STACK[k]}" for k in STACK_ASSERTED)]


def tripwire(versions_txt):
    """In the arms' environment, after both installs: every version is the pin, the four came from their commits, and ours import."""
    import importlib.metadata as md
    import inspect

    import torch
    from experts4bit_qlora import enable_fast_train, load_moe_4bit_streaming  # noqa: F401  the arm's own two imports
    from nf4_qlora import fused_grouped_lora
    if "dgrad_kernel" not in inspect.signature(fused_grouped_lora).parameters:
        raise SystemExit("tripwire: fused_grouped_lora has no dgrad_kernel")
    want = {**PINS, **{k: STACK[k] for k in STACK_ASSERTED}}
    off = {k: md.version(k) for k in want if md.version(k) != want[k]}
    if off or torch.__version__ != TORCH:
        raise SystemExit(f"tripwire: {off or torch.__version__} where {({k: want[k] for k in off} or TORCH)} is pinned")
    for dist, (url, commit) in SOURCE.items():
        origin = _as_dict(md.distribution(dist).read_text("direct_url.json"))
        if (origin.get("url"), _as_dict(origin.get("vcs_info")).get("commit_id")) != (url, commit):
            raise SystemExit(f"tripwire: {dist} was not installed from {commit}")
    if not torch.cuda.is_available():
        raise SystemExit("tripwire: no CUDA")
    with open(versions_txt, "a", encoding="utf-8") as fh:
        fh.write("\n".join(version_lines()) + "\n")
    print("pos85 tripwire OK:", " ".join(version_lines()))


def knobs(env):
    """Names that would change either framework's behaviour and are not the harness's own."""
    return sorted(k for k in env if k.startswith(("E4B_", "NF4_QLORA_", "GNF4_", "UNSLOTH_")) and k not in HARNESS_ENV and not k.startswith("E4B_RENT_"))


# -- the box's own records -----------------------------------------------------------------------------------------------------------
def _lines(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read().replace("\r", "\n").splitlines()
    except OSError:
        return []


def _json(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _one(lines, prefix):
    """The rest of the one line that starts with ``prefix``, or None when there is none or more than one."""
    got = [ln[len(prefix):] for ln in lines if ln.startswith(prefix)]
    return got[0] if len(got) == 1 else None


def box_why(d):
    """(facts, [failures]): what must hold for the box itself, outside its arms. Every missing or second record is a failure."""
    lines, bad = _lines(os.path.join(d, "summary.txt")), []
    if lines.count(pins_line()) != 1:
        bad.append("no single POS85_PINS line at this kit's pins")
    prefix = None
    for kind in ("fastcheck", "binding"):
        m = re.fullmatch(re.escape(" ".join(pip_args("proof"))) + r" pycache_prefix (\S+)", (_one(lines, f"SOURCE_PROOF {kind} OK ") or "").strip())
        if not m or not m.group(1).startswith(PYCACHE_PREFIX):
            bad.append(f"no single SOURCE_PROOF {kind} line for the four commits under a fresh prefix")
        elif kind == "binding":
            prefix = m.group(1)
    if (_one(lines, "POS85_KNOB_ENV ") or "").strip() != "none":
        bad.append("the arms' environment is unread, or it sets a knob of either framework (POS85_KNOB_ENV)")
    recs = [_as_dict(ln) for ln in _lines(os.path.join(d, "source_proof_pos85_binding.json")) if ln.strip()]
    for dist, version in PINS.items():
        got = [x for x in recs if x.get("dist") == dist]
        x = got[0] if len(got) == 1 else {}
        if not (x.get("version") == version and (x.get("url"), x.get("commit")) == SOURCE[dist] and x.get("source_equal") is True and x.get("source") == "SOURCE equal"
                and x.get("first_diff") is None and x.get("pycache_fresh") is True and prefix and x.get("pycache_prefix") == prefix and OWN_IMPORT[dist] in (x.get("imports") or {})):
            bad.append(f"no single proof that {dist} on the box is the registered commit {SOURCE[dist][1][:16]}")
    have = _lines(os.path.join(d, "versions.txt"))
    bad += [f"versions.txt has no line {want!r}" for want in version_lines() if want not in have]
    burn = _as_dict(_one(lines, "CARD_CLOCK "))
    if not (burn.get("pass") is True and burn.get("rule") == "timed_steps" and burn.get("floor_mhz") == CLOCK_FLOOR and burn.get("stock_watts") == STOCK_WATTS
            and burn.get("mode") == "clock"):
        bad.append(f"no single passing burn at {CLOCK_FLOOR} MHz and {STOCK_WATTS} W")
    m = re.match(r"(\d+(?:\.\d+)?) Mops", _one(lines, "SINGLE_THREAD ") or "")
    if not m or float(m.group(1)) < MIN_MOPS:
        bad.append(f"no single-thread speed of at least {MIN_MOPS} Mops")
    m = re.match(r"(\d+)\.\S+ cu130_ok=1$", _one(lines, "DRIVER ") or "")
    if not m or int(m.group(1)) >= DRIVER_BELOW:
        bad.append(f"no single driver below {DRIVER_BELOW} in summary.txt")
    cpu = _as_dict(_json(os.path.join(d, "box.json"))).get("cpu")
    if not cpu:
        bad.append("no host CPU in box.json")
    return {"cpu": cpu, "burn": burn}, bad


def _as_dict(x):
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except ValueError:
            x = None
    return x if isinstance(x, dict) else {}


# -- one arm -------------------------------------------------------------------------------------------------------------------------
def _num(x, positive=True):
    """x as a finite float (above 0 unless told otherwise), else None. JSON reads NaN and Infinity, and no bar may compare them."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    try:
        x = float(x)
    except OverflowError:
        return None
    return x if x == x and abs(x) != float("inf") and (x > 0 or not positive) else None


def _ints(x, n):
    return isinstance(x, list) and len(x) == n and all(type(v) is int and v >= 0 for v in x)


def read_clock(clock, path, r):
    """card_clock_timed.py's own verdict over steps 2 to the last. Step 1 is left out on both sides, as a precaution: it holds compilation,
    while the card waits, and how long that takes on this torch is not known. The stamps must still be whole, step 1's included."""
    edges, ms = _as_dict(_as_dict(r.get("arm_hook")).get("record")).get("edges"), r.get("step_ms")
    windows, why = clock.step_windows(edges, ms)
    if windows is None:
        return {"verdict": "UNREAD", "why": why}
    rest = dict(r, step_ms=ms[1:], arm_hook={"record": {"edges": [{"i": e["i"] - 1, "t": e["t"]} for e in edges[1:]]}})
    if r.get("profile_steps"):
        rest["profile_warm"] = r["profile_warm"] - 1 if type(r.get("profile_warm")) is int else None
    return clock.read_draw(path, rest, CLOCK_FLOOR)


def load_arm(d, side, tag):
    """The arm's receipt with its profile, its clock verdict and its log lines beside it, or None when it left no file. A file that is not
    this arm's own receipt is unreadable: a draw is read once, as itself."""
    base = f"{FAM}_{side}_{tag}"
    path = os.path.join(d, base + ".json")
    if not os.path.exists(path):
        return None
    r = _json(path)
    if not isinstance(r, dict) or (r.get("fam"), r.get("framework"), r.get("tag")) != (FAM, side, tag):
        who = "not a JSON object" if not isinstance(r, dict) else f"{r.get('fam')}/{r.get('framework')}/{r.get('tag')}'s"
        r = {"fam": FAM, "framework": side, "tag": tag, "status": "unreadable", "reason": f"the receipt under this name is {who}"}
    r["_profile_file"] = _json(os.path.join(d, base + "_profile.json"))
    clock = _clock()
    r["_clock"] = read_clock(clock, os.path.join(d, f"gpuclk_{base}.txt"), r) if clock else {"verdict": "UNREAD", "why": "no clock helper at its pin"}
    r["_log"] = [re.sub(r"[0-9a-f]{16,}", "<key>", ln.strip())[:200] for ln in _lines(os.path.join(d, "logs", f"run_{base}.log"))
                 if "Mega-cache" in ln or "checkpoint_skip_layers" in ln or "CUDA graph" in ln]
    return r


def _layers_x_accum(r):
    L, A = r.get("n_layers"), r.get("accum")
    return L * A if type(L) is int and type(A) is int and L > 0 and A > 0 else None


def kept(r):
    """Per step, the layers that kept their activations in each micro-batch, as Unsloth's own marks had them, or None for a step that can't
    be read (a retried step has a forward too many). None altogether when the arm has no such record."""
    v, n, L, A = r.get("layers_kept_per_forward"), r.get("steps"), r.get("n_layers"), r.get("accum")
    if type(n) is not int or type(A) is not int or type(L) is not int or not isinstance(v, list) or len(v) != n:
        return None
    return [k if _ints(k, A) and max(k, default=0) <= L else None for k in v]


def forwards(r):
    """F for every step (None for a step that can't be read), or None. e4b's is its counter over E4B_CALLS_PER_FORWARD. Unsloth's follows from
    its marks: every layer runs its experts once a micro-batch, and once more in the backward pass unless it kept its activations."""
    r = r or {}
    side, n, P = r.get("framework"), r.get("steps"), _layers_x_accum(r)
    if type(n) is not int or P is None:
        return None
    if side == UNSLOTH:
        k = kept(r)
        return None if k is None else [None if v is None else 2 * P - sum(v) for v in k]
    kps = r.get("kernel_calls_per_step")
    if side == E4B and r.get("kernel_counter_key") == "fused_grouped_lora" and _ints(kps, n) and all(k % E4B_CALLS_PER_FORWARD == 0 for k in kps):
        return [k // E4B_CALLS_PER_FORWARD for k in kps]
    return None


def slots(r):
    """Per step, the positions of its largest micro-batch as the model was given it, or None."""
    v, n = (r or {}).get("slots_per_forward"), (r or {}).get("steps")
    if type(n) is not int or not isinstance(v, list) or len(v) != n or not all(isinstance(s, list) and s and _ints(s, len(s)) for s in v):
        return None
    return [max(s) for s in v]


def _states(r):
    v, n = _as_dict((r or {}).get("unsloth_state")).get("steps"), (r or {}).get("steps")
    return v if type(n) is int and isinstance(v, list) and len(v) == n and all(isinstance(x, dict) for x in v) else None


def graph_state(r):
    """Whether Unsloth ran its decoder blocks as recorded graphs over the steps after the first ten: "on", "off" or "changed", or None when
    the arm did not record it. While Unsloth is still deciding ("probe") it replays nothing, so that counts as off."""
    v = [x.get("graphs") for x in (_states(r) or [])[STEADY:]]
    if not v or any(x not in ("on", "off", "probe") for x in v):
        return None
    on = {x == "on" for x in v}
    return "changed" if len(on) == 2 else "on" if on == {True} else "off"


# -- the adapters' precision -----------------------------------------------------------------------------------------------------------
def _precision_records(r):
    v = _as_dict((r or {}).get("adapter_precision"))
    return [_as_dict(v.get(k)) for k in ("before_step_1", "after_the_last_step")]


def precision(r):
    """{"experts": type, "attention": type} that the adapters trained in, or None: unread, two types in one kind, a tensor too many or too
    few, or another type before the first step than after the last."""
    seen = [{k: list(v) for k, v in rec.items() if k != "rounding"} for rec in _precision_records(r)
            if {k: list(_as_dict(v).values()) for k, v in rec.items() if k != "rounding"} == {k: [n] for k, n in ADAPTERS.items()}]
    if len(seen) != 2 or seen[0] != seen[1] or not {t for v in seen[0].values() for t in v} <= {BF16, FP32}:
        return None
    return {k: seen[0][k][0] for k in ADAPTERS}


def rounding(r):
    """Whether Unsloth's optimizer rounded the steps of its bf16 adapters stochastically: "on" when that was switched on, sat in its own update
    and covered every one of them, before the first step and after the last; "off" when it covered none; None when it is unread or in between, or
    when the optimizer rounds by itself, without the marks that are read here."""
    states = set()
    for rec in _precision_records(r):
        x = _as_dict(rec.get("rounding"))
        n, covered = x.get("bf16_weights"), x.get("bf16_weights_covered")
        if type(n) is not int or type(covered) is not int:
            return None
        whole = x.get("enabled") is True and x.get("in_the_update") is True and covered == n > 0 and type(x.get("seed")) is int
        states.add("on" if whole else "off" if covered == 0 and x.get("by_itself") is False else None)
    return states.pop() if len(states) == 1 else None


def _types(p):
    """A precision in words."""
    short = {BF16: "bf16", FP32: "fp32"}
    e, a = (short[p[k]] for k in ADAPTERS)
    return e if e == a else f"{e} on the experts and {a} on attention"


def precision_why(r):
    """Why the precision of an arm is not one that its side trains in by default, as a list."""
    p = precision(r)
    if p is None:
        return [f"the adapters' types are unread, mixed, or not the same before step 1 and after step {STEPS} ({json.dumps(r.get('adapter_precision'))[:200]})"]
    why = []
    if r.get("framework") == E4B and p != E4B_PRECISION:
        why.append(f"e4b trained its adapters in {_types(p)}, not in its default {_types(E4B_PRECISION)}")
    if r.get("framework") == UNSLOTH and rounding(r) is None:
        why.append("how Unsloth's optimizer rounded its bf16 adapters is unread, or it covered only some of them")
    return why


def start_why(receipts):
    """Why the arms did not all start from the same adapter values, or []. Held in bf16 on both sides, whichever type each trains in."""
    starts = {str(r.get("start_sha_as_bf16")) for r in receipts}
    return [] if len(starts) == 1 and re.fullmatch(r"[0-9a-f]{64}", *starts) else ["the arms did not start from the same adapter values, or that is unread"]


# -- what Unsloth's memory features and the profiler did -----------------------------------------------------------------------------
def _grown(r, key, first, last):
    """How much one of the counters that Unsloth's cache keeps grew over steps ``first`` to ``last``, or None."""
    v = [x.get(key) for x in _states(r) or []]
    return None if len(v) < last or type(v[first - 2]) is not int or type(v[last - 1]) is not int else v[last - 1] - v[first - 2]


def cache_share(r, first=STEADY + 1, last=STEPS):
    """The share of the reads in steps ``first`` to ``last`` that Unsloth's cache of decoded weights served, or None. No read at all is 0. Its
    counters miss the reads made while the cache is empty or being dropped, so this is the share of the reads it counted."""
    hits, misses = (_grown(r, k, first, last) for k in ("cache_hits", "cache_misses"))
    if hits is None or misses is None:
        return None
    return hits / (hits + misses) if hits + misses > 0 else 0.0


def window_forwards(r, window=WINDOW):
    """The expert forwards of an arm over the profiled steps' numbers, by Unsloth's marks, or None."""
    n, warm = window
    f = (forwards(r) or [])[warm:warm + n]
    return sum(f) if len(f) == n and None not in f else None


def _torch_op(prof):
    """How often torch's own grouped product ran, or that the list, cut to its top rows, does not say."""
    op = [x["count"] for x in prof["top_cpu"] if x["name"] == TORCH_OP]
    return sum(op) if op or len(prof["top_cpu"]) < KEPT_ROWS else "not in the kept rows"


def launches(T, r):
    """{name: launches over the profiled steps} for the three kernels and the torch op, or None without a whole profile. The arm keeps the
    top rows of each list by time, so a name that is absent from a full list may have run: a kernel then makes this None, and the torch op
    reads "not in the kept rows". Neither is ever a zero."""
    prof = T._pos80_profile(r)
    if prof is None or len(prof["top_device"]) >= KEPT_ROWS and not set(KERNELS) <= {x["name"] for x in prof["top_device"]}:
        return None
    got = {name: sum(x["count"] for x in prof["top_device"] if x["name"] == name) for name in KERNELS}
    return {**got, TORCH_OP: _torch_op(prof)}


def engagement(T, r, window=WINDOW):
    """("ENGAGED" | "REPLAYED" | "SHORT" | "MISMATCH" | "UNREAD", why, detail) for one profiled Unsloth arm.

    Graphs off: the launches must be exactly what Unsloth's source gives for the forwards its own marks give. MISMATCH means that both were
    read and disagree: the amendment then has no answer, and publishes the counts. Graphs on: Unsloth's state is the proof and the launches
    are only reported (REPLAYED), unless they are fewer than any number of kept layers allows. Then the profiler did not see every kernel
    (SHORT) and its GPU time would be too low. ``detail`` carries the counts either way."""
    n, warm = window
    r = r or {}
    F, P, S, got, graphs = forwards(r), _layers_x_accum(r), slots(r), launches(T, r), graph_state(r)
    detail = {"F": F[warm:warm + n] if F else None, "P": P, "got": got, "want": None, "graphs": graphs}
    if F is None or P is None or S is None or got is None or len(F) < warm + n or None in detail["F"]:
        return "UNREAD", "the kept layers, the micro-batches or the profile are missing or not whole on a profiled step", detail
    if graphs not in ("on", "off"):
        return "UNREAD", f"Unsloth's graph state reads {graphs}", detail
    if max(S[warm:warm + n]) > SLOT_CAP:
        return "UNREAD", f"a profiled step holds a micro-batch of {max(S[warm:warm + n])} slots, over {SLOT_CAP}: nothing is registered for that path", detail
    f = f"F {'/'.join(map(str, detail['F']))} on steps {warm + 1} to {warm + n}"
    if graphs == "on":
        low = [f"{k} launched {got[k]} times, not {(a + b) * P * n} to {(2 * a + b) * P * n}" for k, (a, b) in KERNELS.items()
               if not (a + b) * P * n <= got[k] <= (2 * a + b) * P * n]
        return ("SHORT", "with graphs on, " + "; ".join(low), detail) if low else ("REPLAYED", f"graphs on, {f}", detail)
    want = {k: a * sum(detail["F"]) + b * P * n for k, (a, b) in KERNELS.items()}
    detail["want"] = {**want, TORCH_OP: 0}
    why = [f"{k} launched {got[k]} times, not {w}" for k, w in detail["want"].items() if got[k] != w and not isinstance(got[k], str)]
    return ("MISMATCH", "; ".join(why), detail) if why else ("ENGAGED", f"graphs off, {f}", detail)


def profiler_effect(profiled, timed):
    """Why the profiler itself may have changed Unsloth's run, or "". The planner keeps fewer layers when memory outside torch's allocator
    grows (``_utils.py:14876-14911``), and the profiler's own buffers are such memory. So each profiled draw's expert forwards on the
    profiled steps are held against the timed draws' on the same steps: more than BAR outside their range, on either side, is not the
    same work."""
    mine, theirs = ([window_forwards(r) for r in rs] for rs in (profiled, timed))
    seen = [v for v in theirs if v is not None]
    if not seen or None in mine:
        return "the expert forwards on the profiled steps can't be compared between the profiled and the timed Unsloth draws"
    off = [v for v in mine if not min(seen) * (1 - BAR) <= v <= max(seen) * (1 + BAR)]
    if not off:
        return ""
    return (f"a profiled Unsloth draw ran {off[0]:,} expert forwards on the profiled steps, where the timed draws ran {' and '.join(f'{v:,}' for v in seen)}: "
            "the profiler may have changed how many layers it keeps")


def profiler_on_the_cache(profiled, timed):
    """Why the profiler may have changed what Unsloth's cache of decoded weights did, or "". Unsloth empties that cache when memory outside
    torch's allocator looks like another process's (``unsloth/kernels/dequant_cache.py:466-477``), and the profiler's buffers may look so.
    Once it is dropped, neither of its counters moves any more, so its share alone would not show that. A profiled draw is therefore held
    against the timed draws in three things over the profiled steps: the share, the reads that were counted at all, and the times it was
    emptied."""
    first, last = WINDOW[1] + 1, sum(WINDOW)
    mine, theirs = ([cache_share(r, first, last) for r in rs] for rs in (profiled, timed))
    reads, usual = ([None if None in v else sum(v) for v in ([_grown(r, k, first, last) for k in ("cache_hits", "cache_misses")] for r in rs)] for rs in (profiled, timed))
    drops, other = ([_grown(r, "cache_foreign_off", first, last) for r in rs] for rs in (profiled, timed))
    if None in (*mine, *theirs, *drops, *other):
        return "what Unsloth's cache served on the profiled steps can't be compared between the profiled and the timed draws"
    off = [v for v in mine if max(min(theirs) - v, v - max(theirs)) > BAR + 1e-9]
    if off:
        return (f"Unsloth's cache served {off[0]:.0%} of the reads it counted on the profiled steps of a profiled draw, where it served {' and '.join(f'{v:.0%}' for v in theirs)} in the "
                "timed draws: the profiler may have changed what it holds")
    if max(drops) > max(other):
        return "Unsloth emptied its cache on the profiled steps of a profiled draw because of memory it did not know, more often than in either timed draw: the profiler may be that memory"
    off = [v for v in reads if not min(usual) * (1 - BAR) <= v <= max(usual) * (1 + BAR)]
    if off:
        return (f"Unsloth's cache counted {off[0]:,} reads on the profiled steps of a profiled draw, where it counted {' and '.join(f'{v:,}' for v in usual)} in the timed draws: "
                "the profiler may have switched it off")
    return ""


def profile_why(r, window):
    """Why the profile beside a receipt is not that arm's own, over the registered steps, or ""."""
    own, s = r.get("profile"), (r.get("_profile_file") or {}).get("summary") or {}
    if not isinstance(own, dict):
        return "the receipt carries no profile summary to hold its file against"
    keys = set(s) | set(own) - {"path", "top_device", "top_cpu"}
    off = sorted(k for k in keys if k not in s or k not in own or json.dumps(own[k], sort_keys=True) != json.dumps(s[k], sort_keys=True))
    if off:
        return f"the profile file is not this receipt's own: {', '.join(off[:4])} differ"
    if own.get("path") != f"{FAM}_{r.get('framework')}_{r.get('tag')}_profile.json":
        return f"the receipt's profile was written to {own.get('path')!r}"
    if (r.get("profile_steps"), r.get("profile_warm")) != window or s.get("profiled_steps") != window[0]:
        return f"profiled {s.get('profiled_steps')} steps after {r.get('profile_warm')!r}, not {window[0]} after {window[1]}"
    return ""


def gpu_ms(T, r):
    """Kernels-only GPU milliseconds a profiled step, as the arm recorded it. Raises ValueError when the profile does not hold together."""
    prof = T._pos80_profile(r)
    if prof is None:
        raise ValueError("no whole profile beside the receipt")
    return T._pos80_device_ms(prof, SimpleNamespace(ANNOTATION_RE=ANNOTATION_RE))[0]


def _arm_files():
    return {name: sha256_file(os.path.join(HERE, name)) if os.path.exists(os.path.join(HERE, name)) else None for name in (ARM_FILE, HARNESS_FILE)}


def padding(r):
    """How Unsloth's trainer batched the rows: "none" when every micro-batch came as one row without padding, "by its own check" when none did
    and its check of the model said that such rows would mix, or None."""
    packed, total, n, A = r.get("packed_forwards_per_step"), r.get("forwards_per_step"), r.get("steps"), r.get("accum")
    if not _ints(packed, n) or not _ints(total, n) or min(total, default=0) < (A if type(A) is int else 1):
        return None
    if packed == total:
        return "none"
    return "by its own check" if not any(packed) and _as_dict(r.get("unsloth_state")).get("packed_rows") == "mixes" else None


def loop_why(r):
    """Each side must have trained the way its user does, on the registered rows in their order: Unsloth in its own trainer, without padding
    unless its own check asked for it, and e4b in a plain loop."""
    side, loop, n, why = r.get("framework"), _as_dict(r.get("loop")), r.get("steps"), []
    files, got = _arm_files(), _as_dict(r.get("arm_file"))
    if None in files.values() or (got.get("name"), got.get("sha256"), got.get("tc1_arm_sha256")) != (ARM_FILE, files[ARM_FILE], files[HARNESS_FILE]):
        why.append(f"the arm did not run from this kit's {ARM_FILE}")
    if r.get("n_wrong_batches") != 0:
        why.append(f"{r.get('n_wrong_batches')} forwards were not the registered rows in their order")
    if r.get("other_optimizer_steps") != 0:
        why.append(f"{r.get('other_optimizer_steps')} steps of another optimizer")
    if not _ints(r.get("trained_tokens_per_step"), n if type(n) is int else -1) or not _ints(r.get("positions_per_step"), n):
        why.append("the trained tokens or the positions per step are unread")
    if side == E4B:
        return why + ([] if loop.get("loop") == "plain" else [f"e4b trained in {loop.get('loop')!r}, not in the plain loop"])
    if loop.get("loop") != "trainer":
        why.append(f"Unsloth trained in {loop.get('loop')!r}, not in its own trainer")
    calls = loop.get("callbacks")
    if not isinstance(calls, list) or not calls or any(not str(c).startswith(KNOWN_CALLBACKS) for c in calls):
        why.append(f"the trainer's callbacks are unread or not all its libraries' own ({calls})")
    if padding(r) is None:
        why.append("not every micro-batch came without padding, and no check of Unsloth's own accounts for that")
    if r.get("moe_backend_selected") != BACKEND:
        why.append(f"Unsloth's experts ran on {r.get('moe_backend_selected')!r}, not on {BACKEND}")
    return why


def switched_off_why(r):
    """What this arm itself may have switched off in Unsloth. Its cache of decoded weights stays off for the whole run when a callback is
    unknown to it (``kernels/dequant_cache.py:1233``), and it applies the gradient clip in a pass of its own when an optimizer hook is not
    marked as one that leaves the gradients alone (``bnb_shim/bitsandbytes/optim/optimizer.py:518-523``). What the features then do depends
    on free memory, which is Unsloth's to judge: a draw in which one of them did nothing is as valid as any other, and the report says so."""
    cache, hooks, why = _as_dict(r.get("unsloth_state")).get("weight_cache"), [x.get("foreign_step_hooks") for x in _states(r) or []], []
    if not isinstance(cache, dict):
        why.append("the counters of Unsloth's weight cache are unread")
    elif cache.get("user_callbacks_off"):
        why.append("a callback switched Unsloth's weight cache off")
    if not hooks or any(not isinstance(h, list) for h in hooks):
        why.append("the optimizer hooks beside Unsloth's own are unread")
    elif ours := sorted({n for h in hooks for n in map(str, h) if n.startswith(OUR_MODULES)}):
        why.append(f"a hook of ours kept Unsloth from folding the clip into its optimizer step ({', '.join(ours)})")
    return why


#: the receipt's figures that must be finite, and whether they must be positive as well
FIGURES = {"s_per_step_median_11plus": True, "peak_vram_gb": True, "eval_loss_final": False}


def arm_why(T, r, *, kind, window=WINDOW, env=None, bars=True):
    """This amendment's own predicates on one finished arm, beside TC1's general ones. An empty list is as registered. ``bars=False`` is for
    the arm that profiles step 27, for which no launch count is registered."""
    side, have, why = r.get("framework"), r.get("env") or {}, []
    for pkg, want in {"torch": TORCH, **PINS, **{k: STACK[k] for k in STACK_IN_RECEIPT}}.items():
        if have.get(pkg) != want:
            why.append(f"{pkg} {have.get(pkg)!r}, not the pinned {want}")
    for pkg, (_, commit) in SOURCE.items():
        if (got := _as_dict(have.get("commits")).get(pkg)) != commit:
            why.append(f"{pkg} was installed from {got!r}, not from the registered {commit}")
    if have.get("unsloth_env") != (env or ARM_ENV):
        why.append(f"the arm ran with {have.get('unsloth_env')!r}, not {env or ARM_ENV!r}")
    if _as_dict(r.get("arm_hook")).get("sha256") != HELPER_SHA256["card_clock_timed"]:
        why.append("the step stamps are not card_clock_timed.py's at its pin")
    for key, positive in FIGURES.items():
        if _num(r.get(key), positive) is None:
            why.append(f"{key} {r.get(key)!r} is not a finite number")
    chunked = _as_dict(r.get("chunked_lm_loss"))
    if side == E4B and (not chunked or chunked.get("runtime_refusals") or 0):
        why.append("e4b's chunked loss refused at run time, or recorded nothing")
    why += loop_why(r) + precision_why(r)
    if forwards(r) is None:
        why.append("the expert forwards per step are unread")
    if side == UNSLOTH:
        if graph_state(r) is None:
            why.append("Unsloth's graph state is unread")
        why += switched_off_why(r)
    if kind == "timed":
        if r.get("profile_steps") != 0 or r.get("profile") is not None or r.get("_profile_file") is not None:
            why.append("a timed arm ran under the profiler")
    else:
        extra = r.get("extra_forwards_per_step")
        if not _ints(extra, STEPS) or any(extra[window[1]:window[0] + window[1]]):
            why.append("a profiled step was run again after an out-of-memory error, or that is unread")
        try:
            gpu_ms(T, r)
            why += [w for w in [profile_why(r, window)] if w]
            if side == UNSLOTH and bars:
                verdict, text, _ = engagement(T, r, window)
                why += [f"engagement {verdict}: {text}"] if verdict in ("MISMATCH", "UNREAD") and graph_state(r) != "changed" else []
        except ValueError as e:
            why.append(f"GPU time: {e}")
    clock = r.get("_clock") or {}
    if clock.get("verdict") != "PASS":
        why.append(f"card {clock.get('verdict')}: {clock.get('why')}")
    return why


def _rows(T, d, kind, draws=(0, 1)):
    """[{side, tag, kind, r, status, why}] for a kind's arms, judged by TC1's general predicates (as this family's registered draws) and by
    this amendment's own. ``why`` is empty only for a valid arm."""
    tags = {(side, DRAWS[side, "timed"][i]): DRAWS[side, kind][i] for side in BASE for i in draws}
    arms = {(side, slot): load_arm(d, side, tag) for (side, slot), tag in tags.items()}
    summary = T.load_summary(d)
    rcs = {(FAM, side, slot): summary.get((FAM, side, tag)) for (side, slot), tag in tags.items()}
    # a figure the receipt lacks is "not a number" to TC1's reducer, which would else stop on it; arm_why names it
    whole = {k: {**r, **{f: float("nan") for f in FIGURES if _num(r.get(f), positive=False) is None}} for k, r in arms.items() if r}
    general = T.reduce_family(FAM, whole, rcs, STEPS)
    by = {(x["fw"], x["tag"]): x for x in general["rows"]}
    out = []
    for (side, slot), r in arms.items():
        x = by.get((side, slot)) or {}
        if not r or x.get("status") != "OK":
            why = [f"the arm did not finish ({x.get('status') or 'no receipt'}: {str(x.get('reason') or '')[:160]})"]
        else:
            why = ([] if x.get("validity") == "VALID" else [x.get("why") or f"general validity {x.get('validity')}"]) + arm_why(T, r, kind=kind)
        out.append({"side": side, "tag": tags[side, slot], "kind": kind, "r": r or {}, "status": x.get("status") or "NOT_RUN", "why": why})
    return out


def gate(T, d):
    """(passed, [reasons]): the box's own facts, then each side's first profiled draw, judged as it is judged at the end."""
    why = box_why(d)[1]
    for x in _rows(T, d, "profiled", (0,)):
        why += [f"{x['side']}: {w}" for w in x["why"]]
    why += [] if why else start_why([load_arm(d, side, DRAWS[side, "profiled"][0]) for side in BASE])
    return not why, why


# -- the rule ------------------------------------------------------------------------------------------------------------------------
def measure(e4b, unsloth):
    """One figure, two draws a side, lower is better: UNSTABLE when a side's draws are more than BAR apart, else AHEAD when one median is
    lower by at least BAR, else NO_DIFFERENCE. AHEAD then already means that both its draws are below both of the other side's. Exchanging
    the two arguments exchanges the names and nothing else."""
    draws = {E4B: list(e4b), UNSLOTH: list(unsloth)}
    med = {k: statistics.median(v) for k, v in draws.items()}
    spread = {k: abs(v[0] - v[1]) / statistics.mean(v) for k, v in draws.items()}
    low = None if med[E4B] == med[UNSLOTH] else min(med, key=med.get)
    out = {"draws": draws, "median": med, "spread": spread, "lower": low, "state": "NO_DIFFERENCE", "ahead": None}
    if max(spread.values()) > BAR:
        return dict(out, state="UNSTABLE")
    if low:
        high = UNSLOTH if low == E4B else E4B
        if (med[high] - med[low]) / med[high] >= BAR:
            return dict(out, state="AHEAD", ahead=low)
    return out


def headline_side(measures):
    """The one side a headline may name: at least one measure reads it AHEAD, none is UNSTABLE, none reads the other side AHEAD, and both
    medians point the same way. Otherwise None, and the figures stand without a side."""
    ahead = {m["ahead"] for m in measures.values() if m["ahead"]}
    if len(ahead) != 1 or any(m["state"] == "UNSTABLE" for m in measures.values()) or {m["lower"] for m in measures.values()} != ahead:
        return None
    return ahead.pop()


def score(T, d):
    """The whole reading: {verdict, why, rows, gate, facts, measures, headline, ...}. The first clause that applies is the verdict:
    NOT_READ (the box, the gate or a judged arm is not as registered), STATES_DIFFER (Unsloth's graphs were on in some draws or steps and
    off in others, or its adapters' precision, its rounding or its padding was not the same in all its draws: nothing is averaged), QUALITY_DIFFERS, WALL_ONLY (the
    GPU time can't be read, the wall time can), READ."""
    facts, bad = box_why(d)
    passed, gate_why = gate(T, d)
    rows = [x for kind in SUFFIX for x in _rows(T, d, kind)]
    out = {"facts": facts, "gate": passed, "gate_why": gate_why, "rows": rows, "measures": {}, "headline": None, "heldout": None, "graphs": None,
           "differ": [], "precision": {}, "rounding": None, "padding": None}
    if bad:
        return dict(out, verdict="NOT_READ", why=bad)
    if not passed:
        return dict(out, verdict="NOT_READ", why=[f"the gate failed: {w}" for w in gate_why])
    draws = {(side, kind): [x["r"] for x in rows if (x["side"], x["kind"]) == (side, kind)] for side, kind in DRAWS}
    why = [f"{x['side']}/{x['tag']}: {w}" for x in rows for w in x["why"]]
    if not why and len({json.dumps(x["r"]["trained_tokens_per_step"]) for x in rows}) != 1:
        why.append("the arms did not train on the same number of tokens in every step")
    if why or (why := start_why([x["r"] for x in rows])):
        return dict(out, verdict="NOT_READ", why=why)
    graphs, types, rounded, padded = names = ("recorded graphs after step 10", "adapters", "stochastic rounding", "padding")
    states = {name: {} for name in names}
    for x in rows:
        if x["side"] == UNSLOTH:
            for name, v in zip(names, (graph_state(x["r"]), _types(precision(x["r"])), rounding(x["r"]), padding(x["r"]))):
                states[name][x["tag"]] = v
    differ = [name for name, v in states.items() if len(set(v.values())) != 1 or "changed" in v.values()]
    agreed = {name: next(iter(v.values())) for name, v in states.items() if name not in differ}         # what did not differ is still said as it was
    out.update(graphs=agreed.get(graphs), rounding=agreed.get(rounded), padding=agreed.get(padded))
    out["precision"] = {side: precision(draws[side, "timed"][0]) for side in BASE if side == E4B or types in agreed}
    if differ:
        return dict(out, verdict="STATES_DIFFER", differ=differ, why=[f"Unsloth's {name}: " + ", ".join(f"{t} {v}" for t, v in states[name].items()) for name in differ])
    held = out["heldout"] = {side: statistics.mean(float(x["r"]["eval_loss_final"]) for x in rows if x["side"] == side) for side in BASE}
    short = [f"{x['tag']}: {text}" for x in rows if (x["side"], x["kind"]) == (UNSLOTH, "profiled") for verdict, text, _ in [engagement(T, x["r"])] if verdict == "SHORT"]
    effect = profiler_effect(draws[UNSLOTH, "profiled"], draws[UNSLOTH, "timed"])
    unread = short + [w for w in (effect, profiler_on_the_cache(draws[UNSLOTH, "profiled"], draws[UNSLOTH, "timed"])) if w]
    if not unread:
        out["measures"]["gpu"] = measure(*([gpu_ms(T, r) for r in draws[side, "profiled"]] for side in (E4B, UNSLOTH)))
    out["measures"]["wall"] = measure(*([float(r["s_per_step_median_11plus"]) for r in draws[side, "timed"]] for side in (E4B, UNSLOTH)))
    if abs(held[E4B] - held[UNSLOTH]) > HELDOUT_MAX:
        return dict(out, verdict="QUALITY_DIFFERS", why=[f"mean held-out loss at step {STEPS}: e4b {held[E4B]:.5f}, Unsloth {held[UNSLOTH]:.5f}, more than {HELDOUT_MAX} apart"] + unread)
    if unread:
        return dict(out, verdict="WALL_ONLY", why=unread)
    return dict(out, verdict="READ", why=[], headline=headline_side(out["measures"]))


def predictions(T, d, res):
    """P239 to P241, each as registered: HELD, FALSIFIED or UNTESTED. P239 is about launch counts, so graphs leave it untested."""
    reads = [(t, engagement(T, load_arm(d, UNSLOTH, t))) for t in DRAWS[UNSLOTH, "profiled"]]
    state = {v for _, (v, _, _) in reads}
    out = [("P239", "FALSIFIED" if "MISMATCH" in state else "HELD" if state == {"ENGAGED"} else "UNTESTED", "; ".join(f"{t}: {v} ({w})" for t, (v, w, _) in reads))]
    for pid, key, name in (("P240", "gpu", "GPU time"), ("P241", "wall", "wall time")):
        m = res["measures"].get(key) if res["verdict"] in ("READ", "WALL_ONLY") else None
        out.append((pid, "UNTESTED" if m is None else "HELD" if m["ahead"] == UNSLOTH else "FALSIFIED",
                    f"the rule read {res['verdict']}" if m is None else f"{name} reads {m['state']}{' for ' + NAME[m['ahead']] if m['ahead'] else ''}"))
    return out


# -- the report ----------------------------------------------------------------------------------------------------------------------
def _date(rows):
    """The UTC day of the first judged draw, from its own stamps."""
    try:
        t = min(float(x["r"]["arm_hook"]["record"]["edges"][0]["t"]) for x in rows)
        return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).date().isoformat()
    except (KeyError, IndexError, TypeError, ValueError, OverflowError, OSError):
        return "an unread date"


def over_cap(r):
    """1-based steps that hold a micro-batch over the slot cap."""
    return [i + 1 for i, s in enumerate(slots(r) or []) if s > SLOT_CAP]


STATES = {"AHEAD": "a gap over our 5 % bar", "NO_DIFFERENCE": "no difference shown at our 5 % bar", "UNSTABLE": "not stable between a side's own two draws"}


def sentences(res):
    """The claim, as the results page and the README may state it, fixed before the run. Every sentence with a ratio gives GPU time and wall
    time together. No sentence ranks the two peaks."""
    if res["verdict"] == "NOT_READ":
        return [f"The run of {_date(res['rows'])} gave no valid reading, for the reasons listed. No side is named, and no ratio is given."]
    where = (f"On {_date(res['rows'])}, on one RTX 5090 ({res['facts']['cpu']}) and torch {TORCH}, at TC1's field recipe, the main branches of e4b (`{E4B_SHA[:8]}`) "
             f"and Unsloth (`{SOURCE['unsloth'][1][:8]}`) of {HEADS_DAY}")
    if res["verdict"] == "STATES_DIFFER":
        return [f"{where} gave no single comparison: Unsloth's {' and '.join(res['differ'])} did not stay the same over all its draws. The draws are listed apart, with no average, side or ratio."]
    where += f", with adapters in {_types(res['precision'][E4B])} (e4b) and in {_types(res['precision'][UNSLOTH])} (Unsloth)"
    g, w = res["measures"].get("gpu"), res["measures"]["wall"]
    gpu = (f"GPU time a step: e4b {g['median'][E4B]:.0f} ms, Unsloth {g['median'][UNSLOTH]:.0f} ms (steps {WINDOW[1] + 1} to {sum(WINDOW)}, kernels only). " if g
           else "The GPU time could not be read. ")
    figures = gpu + f"Wall time a step: e4b {w['median'][E4B]:.3f} s, Unsloth {w['median'][UNSLOTH]:.3f} s (median of steps 11 to {STEPS})."
    if res["verdict"] == "QUALITY_DIFFERS":
        return [f"{where} did not reach the same held-out loss, so no side is named. {figures}"]
    if res["verdict"] == "WALL_ONLY":
        return [f"{where}: no side is named, because only the wall time could be read. It shows {STATES[w['state']]}. {figures}"]
    side = res["headline"]
    if not side:
        return [f"{where}: no side is named. GPU time shows {STATES[g['state']]}, wall time {STATES[w['state']]}. {figures}"]
    slow = UNSLOTH if side == E4B else E4B
    ratio = {k: m["median"][slow] / m["median"][side] for k, m in res["measures"].items()}
    shown = {k: "" if m["state"] == "AHEAD" else " (under our 5 % bar)" for k, m in res["measures"].items()}
    return [f"{where}: {NAME[slow]} took {ratio['gpu']:.2f}x {NAME[side]}'s GPU time a step{shown['gpu']} and {ratio['wall']:.2f}x its wall time{shown['wall']}. {figures}"]


PADDED = {"none": ", laid end to end.", "by its own check": ", with padding too: its own check of this model found that rows laid end to end would mix.", None: " in its first timed draw. Its draws did not all pad alike."}


def conditions(res):
    """What a reader must know to use the figures, one short line each. Fixed before the run like the claim; the numbers in them are the run's own."""
    if res["verdict"] == "NOT_READ":
        return []
    first = {side: next(x["r"] for x in res["rows"] if (x["side"], x["kind"]) == (side, "timed")) for side in BASE}
    pos = {side: r["positions_per_step"] for side, r in first.items()}
    share = {side: statistics.mean(v[WINDOW[1]:sum(WINDOW)]) / statistics.mean(v[STEADY:]) for side, v in pos.items()}
    heavy = [i for i in over_cap(first[UNSLOTH]) if i > STEADY]
    here = "" if res["padding"] else ", in its first timed draw"                        # draws that did not pad alike differ in every size
    kept_mean = _mean([v for s in (kept(first[UNSLOTH]) or [])[STEADY:] if s for v in s])
    served = cache_share(first[UNSLOTH])
    out = [f"Both sides are the main branch as it stood at 19:07 UTC on {HEADS_DAY}, by commit and unreleased: " + ", ".join(f"{k} `{commit[:8]}`" for k, (_, commit) in SOURCE.items()) + ".",
           "Unsloth trained in its own trainer at its defaults. e4b trained in a plain loop around `enable_fast_train`, the fast path its README gives. Its command-line trainer, "
           "which sorts rows by length and pads less, was not used, because both sides had to see the same rows in the same order.",
           "Both weight the loss by the step's tokens and clip gradients at 1.0. Our older rows did neither, and ran both sides in one shared loop.",
           _precision_line(res),
           f"Both sides trained on the same rows in the same order: {sum(first[E4B]['trained_tokens_per_step']):,} tokens in {STEPS} steps. e4b's batches hold "
           f"{sum(pos[E4B]):,} positions, with padding, and Unsloth's {sum(pos[UNSLOTH]):,}{PADDED[res['padding']]} A ratio per trained token is therefore the ratio per step.",
           f"Wall time comes from draws that ran no profiler, GPU time from separate profiled draws. The profiled steps hold {share[E4B]:.1%} (e4b) and {share[UNSLOTH]:.1%} "
           f"(Unsloth{here}) of the mean positions of steps 11 to {STEPS}.",
           f"Each figure has two draws a side, on one box. They show that a side repeats itself there, within {BAR:.0%}, and not how boxes differ. A gap under {BAR:.0%} is never called one.",
           {"on": "With graphs on, Unsloth's own state is the proof of its fast path, and the kernel counts are only reported.",
            "off": "The kernel counts prove Unsloth's fast path on the profiled steps, not on every step."}.get(
               res["graphs"], "Where graphs were on, Unsloth's own state is the proof of its fast path. Where they were off, the kernel counts on the profiled steps are."),
           f"Both sides ran on torch {TORCH}. Our older rows ran on 2.12.1. They also differ in the training loop, the loss weighting, the adapters' precision and "
           "Unsloth's release, so this result and theirs are not a before and an after.",
           "Unsloth can run its layers as recorded CUDA graphs. " + {
               "on": "It ran them in every draw here.",
               "off": f"It did not here. By its own rule, as we read it, a run with these rows needs about {GRAPH_STEPS} steps or more before they can pay, and this one has {STEPS}. "
                      "They may switch on in a full pass over a few thousand rows, which this run doesn't test."}.get(res["graphs"], "Its draws here were not in one state."),
           f"Unsloth's trainer spends free memory on speed. After step {STEADY}, in its first timed draw, it kept the activations of {_f(kept_mean, 1)} of {first[UNSLOTH].get('n_layers')} layers a "
           f"micro-batch on average, and its cache of decoded weights served {'an unread share' if served is None else f'{served:.0%}'} of the reads it counted.",
           "This is no test of Unsloth's automatic offloading: the model fits on this card, and nothing asked for it.",
           "When a run is set in epochs, Unsloth's trainer packs rows by default if its own check of the model allows that. A fixed number of steps turns it off. We did not measure it."]
    if heavy:
        out.append(f"Step{'s' if len(heavy) > 1 else ''} {', '.join(map(str, heavy))} hold{'' if len(heavy) > 1 else 's'} an Unsloth micro-batch over {SLOT_CAP:,} positions{here}, which takes "
                   f"another kernel path. The wall time includes {'them' if len(heavy) > 1 else 'it'} and the GPU time does not.")
    return out


def _precision_line(res):
    """Both precisions as they were read, and who rounded how. "Matched" is said of what was: the rows, the number of updates, the rank, and the
    starting values as bf16."""
    theirs = res["precision"].get(UNSLOTH)
    if theirs is None:
        said = "Unsloth not alike in all its draws. The table gives each one's"
    else:
        r = next(x["r"] for x in res["rows"] if x["side"] == UNSLOTH)
        seed = _as_dict(_precision_records(r)[1].get("rounding")).get("seed")
        said = f"Unsloth in {_types(theirs)}. " + {
            "on": f"Unsloth rounded their steps stochastically (seed {seed}), which e4b does not do", "off": "Nothing was rounded stochastically"}.get(
                res["rounding"], "Unsloth rounded their steps stochastically in some of its draws only, which the list of its optimizer's counters gives")
    return (f"Each side trained its adapters at its own default precision, read before the first step and after the last: e4b in {_types(E4B_PRECISION)}, {said}. "
            "That is the type the adapters are stored in. The type they are multiplied in and the type of their gradients were not read. The rows, the number of updates, the "
            "rank and the starting values, compared as bf16, were matched. Our older matched rows set both sides to fp32.")


def _precision_cell(r):
    p = precision(r)
    return "unread" if p is None else " / ".join({BF16: "bf16", FP32: "fp32"}[p[k]] for k in ADAPTERS)


def _optimizer_line(r):
    """What Unsloth's optimizer did beside its update, by its own counters."""
    state = _as_dict(r.get("unsloth_state"))
    clip = _as_dict(state.get("clip_folding"))
    x = _as_dict(_precision_records(r)[1].get("rounding"))
    hooks = sorted({str(n) for step in _states(r) or [] for n in step.get("foreign_step_hooks") or []})
    return (f"gradient clips put off to the optimizer step {clip.get('deferred', 'unread')}, folded in there {clip.get('folded', 'unread')}; stochastic rounding {rounding(r) or 'unread'} "
            f"({x.get('bf16_weights_covered', 'unread')} of {x.get('bf16_weights', 'unread')} bf16 weights, seed {x.get('seed')}, {_counts(x.get('counts')) if x.get('counts') else 'no counters'}); "
            f"hooks from other libraries: {', '.join(hooks) or 'none'}")


def _settings_line(r):
    """The autocast of the draw's loop and torch's settings for fp32 products, before step 1 and after the last step."""
    s = _as_dict(r.get("matmul_settings"))
    seen = [", ".join(f"{k} {v}" for k, v in _as_dict(s.get(k)).items()) or "unread" for k in ("before_step_1", "after_the_last_step")]
    return f"autocast {_as_dict(r.get('loop')).get('mixed_precision') or 'unread'}; " + (seen[0] if seen[0] == seen[1] else f"{seen[0]} before step 1, {seen[1]} after the last step")


def _product_kernels(T, r):
    """The matrix kernels of a profile, by the names the profiler gives them, with their launches."""
    out = {}
    for x in (T._pos80_profile(r) or {}).get("top_device") or []:
        name = re.split(r"(?<=>)\(", str(x["name"]))[0]      # without the arguments
        if re.search("gemm|gemv|grouped|matmul", name, re.I):
            out[name] = out.get(name, 0) + x["count"]
    return ", ".join(f"`{k}` {n:,}" for k, n in out.items()) or "unread"


OUR_PRODUCTS = (f"in the type its adapters are stored in, so {_types(E4B_PRECISION)}. Each product casts its input to the adapter's own type (`experts4bit_qlora/engines/train_qkv_fuse.py:185`, "
                "`experts4bit_qlora/lora.py:1081`, and grouped-nf4-gemm's `kernel/nf4_qlora.py`, `_lora_delta_*`), and its loop ran without autocast.")


def _product_lines(T, arms):
    """What this run can say of the type that products run in, and what it can't. Reported, never judged."""
    judged = [(use, f"{side}/{tag}", r) for use, side, tag, r, _ in arms if use != "reported only"]
    out = ["The loop's autocast and torch's settings for fp32 products in each judged draw (reported, never judged):", *(f"- {arm}: {_settings_line(r)}" for _, arm, r in judged)]
    out += ["", f"Matrix kernels on steps {WINDOW[1] + 1} to {sum(WINDOW)}, with their launches, among the {KEPT_ROWS} rows with the most GPU time (reported, never judged):"]
    out += [f"- {arm}: {_product_kernels(T, r)}" for use, arm, r in judged if use == "profiled"]
    ours = [_as_dict(r.get("loop")).get("mixed_precision") == "no" and precision(r) == E4B_PRECISION for _, arm, r in judged if arm.startswith(f"{E4B}/")]
    return out + ["", "**This run does not read the type in which either side multiplies its adapters.** Attention, the experts and the output layer share torch's kernels, so such a name gives a type and not "
                  "whose product it was, and `_gemm_nf4_grouped`, `_dgrad_nf4_grouped` and `_grouped_gemm_kernel` name no operand type. What is known comes from both sources at the pinned commits, as we read them:",
                  "- **e4b:** " + (OUR_PRODUCTS if ours and all(ours) else "unknown here, because not every judged draw was read as running without autocast and with its adapters at their default types."),
                  "- **Unsloth's experts:** for this model every route to `_grouped_gemm_kernel` takes bf16 or fp16 operands only (`unsloth_zoo/temporary_patches/moe_utils.py:921-932` and `:2303-2309`, "
                  "`moe_lora_fold.py:90-92`), so expert adapters that run in it are multiplied in 16 bits, however they are stored.",
                  "- **Unsloth's other adapter products,** those of attention and any expert product outside that kernel: unknown."]


def _mean(v):
    return statistics.mean(v) if v else None


def _range(v, nd=0):
    v = [x for x in v or [] if x is not None]
    return "unread" if not v else f"{v[0]:.{nd}f}" if min(v) == max(v) else f"{min(v):.{nd}f} to {max(v):.{nd}f}, median {statistics.median(v):g}"


def _layers(r):
    """The kept layers a micro-batch, over the steps after the first ten."""
    k = kept(r) if (r or {}).get("framework") == UNSLOTH else None
    return "none by design" if (r or {}).get("framework") == E4B else _range([v for s in (k or [])[STEADY:] if s for v in s])


def _f(x, nd):
    return "unread" if _num(x, positive=False) is None else f"{x:.{nd}f}"


def _peak(r):
    """The peak, marked when it was reached while loading and not while training."""
    return _f(r.get("peak_vram_gb"), 3) + ("" if r.get("peak_is_from_training", True) else " (loading)")


def _heavy_counts(T, r):
    """Step 27's kernels as recorded: every expert kernel among the kept rows, and the torch op."""
    prof = T._pos80_profile(r)
    if prof is None:
        return None
    return {**{x["name"]: x["count"] for x in prof["top_device"] if x.get("family") == "fused_kernel"},
            TORCH_OP: _torch_op(prof)}


def _counts(c):
    return ", ".join(f"{k} {v}" for k, v in c.items()) if c else "unread"


def _gpu_or_none(T, r):
    try:
        return gpu_ms(T, r)
    except ValueError:
        return None


def extras(T, d):
    """[(side, tag, receipt, why)] for the arms that are reported and never judged."""
    out = []
    for side, suffix, kw in ((E4B, HEAVY_TAG, {"kind": "profiled", "window": HEAVY_WINDOW, "bars": False}), (UNSLOTH, HEAVY_TAG, {"kind": "profiled", "window": HEAVY_WINDOW, "bars": False}),
                             (UNSLOTH, KEEP0_TAG, {"kind": "timed", "env": KEEP0_ENV}), (UNSLOTH, OLD_LOOP_TAG, None)):
        r = load_arm(d, side, BASE[side] + suffix)
        if not r or r.get("status") != "ok":
            why = [f"did not finish ({(r or {}).get('status') or 'no receipt'})"]
        elif kw is None:                                   # the old harness's receipt: its clock and its versions are all this file reads
            why = [f"{k} {(r.get('env') or {}).get(k)!r}, not the pinned {v}" for k, v in {"torch": TORCH, "unsloth": PINS["unsloth"]}.items() if (r.get("env") or {}).get(k) != v]
            why += [] if r["_clock"].get("verdict") == "PASS" else [f"card {r['_clock'].get('verdict')}: {r['_clock'].get('why')}"]
        else:
            why = arm_why(T, r, **kw)
        out.append((side, BASE[side] + suffix, r or {}, why))
    return out


def render(T, d):
    res = score(T, d)
    out = [f"## Amendment 85: the main branches of e4b and Unsloth of {HEADS_DAY} at TC1's field recipe", "", f"**Rule: {res['verdict']}**"]
    out += [f"- {w}" for w in res["why"]] + [""] + [f"> {s}" for s in sentences(res)]
    if res["measures"]:
        out += ["", f"| measure (torch {TORCH}) | e4b draws | Unsloth draws | spread e4b / Unsloth | reads |", "|---|---|---|---|---|"]
        for key, name, nd in (("gpu", f"GPU ms a step, steps {WINDOW[1] + 1} to {sum(WINDOW)}", 1), ("wall", f"wall s a step, median of 11 to {STEPS}", 4)):
            m = res["measures"].get(key)
            if m is None:
                out.append(f"| {name} | unread | unread | | |")
                continue
            cells = [" / ".join(f"{v:.{nd}f}" for v in m["draws"][s]) for s in (E4B, UNSLOTH)]
            out.append(f"| {name} | {cells[0]} | {cells[1]} | {m['spread'][E4B]:.2%} / {m['spread'][UNSLOTH]:.2%} | {m['state']}{'' if not m['ahead'] else ' ' + NAME[m['ahead']] if res['verdict'] == 'READ' else ', no side named'} |")
    out += ["", *(f"- {c}" for c in conditions(res))]
    more = extras(T, d)
    arms = [(x["kind"], x["side"], x["tag"], x["r"], x["why"]) for x in res["rows"]] + [("reported only", *a) for a in more]
    out += ["", "Every arm the box ran. The timed draws give the wall time, the profiled draws the GPU time. The first profiled draw of each side was also the gate.", "",
            "| arm | use | valid | GPU ms a profiled step | wall s a step | kept layers a micro-batch, from step 11 | expert forwards, steps 28 to 30 | cache served, from step 11 | "
            "cache served, steps 28 to 30 | graphs | rows padded | adapters, experts / attention | clock MHz in steps 2 to 60 | peak GB | last held-out |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for use, side, tag, r, why in arms:
        uns = side == UNSLOTH and not tag.endswith(OLD_LOOP_TAG)
        clock = _as_dict(r.get("_clock"))
        n, warm = WINDOW
        shares = ["unread" if v is None else f"{v:.0%}" for v in (cache_share(r), cache_share(r, warm + 1, warm + n))] if uns else []
        F = window_forwards(r) if uns else None
        cells = [_layers(r), "unread" if F is None else f"{F:,}", *shares, graph_state(r) or "unread"] if uns else ["-"] * 5
        cells.append({"none": "no", "by its own check": "yes, by its own check"}.get(padding(r), "unread") if uns else "yes" if r.get("status") == "ok" else "unread")       # our own two loops always pad
        cells.append("read before training only" if tag.endswith(OLD_LOOP_TAG) else _precision_cell(r))
        out.append(f"| {side}/{tag} | {use} | {'NO' if why else 'yes'} | {'-' if not r.get('profile_steps') else _f(_gpu_or_none(T, r), 1)} | {_f(r.get('s_per_step_median_11plus'), 4)} | "
                   f"{' | '.join(cells)} | {_f(clock.get('sm_median'), 0)} ({clock.get('verdict', 'unread')}) | {_peak(r)} | {_f(r.get('eval_loss_final'), 5)} |")
    notes = [f"- {side}/{tag} (reported only): {w}" for side, tag, _, why in more for w in why]
    notes += [f"- {side}/{tag}: {sum(r['extra_forwards_per_step'])} micro-batches were run again after an out-of-memory error" for _, side, tag, r, _ in arms
              if isinstance(r.get("extra_forwards_per_step"), list) and any(r["extra_forwards_per_step"])]
    out += ["", *notes] if notes else []
    out += ["", f"Kernel launches over the profiled steps on Unsloth's arms. With graphs off the counts are a bar on steps {WINDOW[1] + 1} to {sum(WINDOW)}. With graphs on they are reported. "
            f"Step {HEAVY_WINDOW[1] + 1} has no bar.", "", "| arm | profiled steps | expert forwards by its marks | launches | registered |", "|---|---|---|---|---|"]
    for _, side, tag, r, _ in arms:
        if side != UNSLOTH or not r.get("profile_steps"):
            continue
        heavy = tag.endswith(HEAVY_TAG)
        window = HEAVY_WINDOW if heavy else WINDOW
        _, _, x = engagement(T, r, window)
        out.append(f"| {tag} | {window[1] + 1} to {sum(window)} | {'/'.join(map(str, x['F'])) if x['F'] else 'unread'} | {_counts(_heavy_counts(T, r) if heavy else x['got'])} | "
                   f"{'none' if heavy or not x['want'] else _counts(x['want'])} |")
    out += ["", "**Peak memory is reported and not ranked.** Unsloth measures the card's free memory and spends it on speed, by keeping layers it would otherwise recompute and weights it would "
            f"otherwise decode, so its peak partly shows how large the card is. The `{KEEP0_TAG}` arm shows its peak with no layers kept (`UNSLOTH_GC_KEEP_LAYERS=0`). Recorded graphs may add to a peak."]
    old = next((r for _, tag, r, why in more if tag.endswith(OLD_LOOP_TAG) and not why), None)
    if old and res["measures"]:
        mine = res["measures"]["wall"]["median"][UNSLOTH]
        out += ["", f"The `{OLD_LOOP_TAG}` arm is Unsloth in the shared loop of our older rows, one draw: {_f(old.get('s_per_step_median_11plus'), 3)} s a step, against {mine:.3f} s in its own trainer. That loop never reaches the "
                "point at which Unsloth's trainer turns its adapters to bf16, so the two may differ in precision as well as in the loop, and this arm explains nothing about the timed draws."]
    decided = [f"- {tag}: graphs {g.get('phase')}, {g.get('why') or 'no reason recorded'}" for _, side, tag, r, _ in arms if side == UNSLOTH
               for g in [_as_dict(_as_dict(r.get("unsloth_state")).get("block_graphs"))] if g]
    out += ["", "Unsloth's own reason for its graph state at the end of each arm:", *(decided or ["- none"])]
    own = [f"- {tag}: {_optimizer_line(r)}" for _, side, tag, r, _ in arms if side == UNSLOTH and r.get("adapter_precision")]
    out += ["", "Unsloth's optimizer, by its own counters (reported, never judged but for the rounding):", *(own or ["- none"])]
    out += ["", *_product_lines(T, arms)]
    notes = [f"- {side}/{tag}: {ln}" for _, side, tag, r, _ in arms if side == UNSLOTH for ln in r.get("_log") or []]
    out += ["", "Unsloth's own lines on its compile cache, kept layers and graphs (reported, never judged):", *(notes or ["- none"])]
    out += T.loadgate_lines(d)
    out += ["", "| prediction | reads | evidence |", "|---|---|---|"] + [f"| {p} | **{v}** | {e} |" for p, v, e in predictions(T, d, res)]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="TC1 amendment 85's pins, gate and rule")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check-pins")
    for name in ("families", "e4b-sha", "gnf4-sha", "unsloth", "zoo", "e4b-env", "extra-env"):
        c.add_argument("--" + name, default="")
    c.add_argument("--staged", default=None)
    sub.add_parser("pip-args").add_argument("kind", choices=("stack", "ours", "proof", "unsloth"))
    sub.add_parser("tripwire").add_argument("versions_txt")
    sub.add_parser("knob-env")
    sub.add_parser("drive-env")
    sub.add_parser("gate").add_argument("dir")
    r = sub.add_parser("reduce")
    r.add_argument("dir")
    r.add_argument("--md", default=None)
    a = ap.parse_args(argv)
    if os.path.isfile(other := os.environ.get("TC1_POS85_PINS") or os.path.join(HERE, PINS_OF_ANOTHER_RUN)):
        repin(other)
    if a.cmd == "check-pins":
        why = pins_why(a.families, a.e4b_sha, a.gnf4_sha, a.unsloth, a.zoo, a.e4b_env, a.extra_env, a.staged)
        print("; ".join(why) if why else pins_line())
        return 78 if why else 0
    if a.cmd == "pip-args":
        print(" ".join(pip_args(a.kind)))
    elif a.cmd == "tripwire":
        tripwire(a.versions_txt)
    elif a.cmd == "drive-env":
        print(drive_env())
    elif a.cmd == "knob-env":
        print("POS85_KNOB_ENV " + (" ".join(knobs(os.environ)) or "none"))
    elif a.cmd == "gate":
        passed, why = gate(_reducer(), a.dir)
        print("POS85_GATE " + ("PASS" if passed else "FAIL " + "; ".join(why).replace("\n", " ")[:900]))
        return 0 if passed else 1
    else:
        text = render(_reducer(), a.dir)
        print(text)
        if a.md:
            with open(a.md, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
