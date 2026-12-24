#!/usr/bin/env python3
"""TC1 amendment 85 (the ``qwen3pos85`` token): the pins, Unsloth's engagement bars, the gate, the rule and the published sentences.

One file holds everything that is this amendment's own, so that a new release of either framework changes it in one place. The box script
and the drive call it (``check-pins``, ``pip-args``, ``tripwire``, ``knob-env``, ``gate``, ``reduce``), and the tests call the same
functions. TC1's general predicates (C1, the adapters, the counts, the step-0 band) are ``tc1_reduce.py``'s, unchanged. Standard library
only, except ``tripwire``, which imports the installed packages.

UNSLOTH'S ENGAGEMENT, for ``unsloth`` 2026.12.16 with ``unsloth_zoo`` 2026.12.13 and no other version. Read from the two release wheels;
no run has confirmed it. This release measures free memory and lets some layers keep their activations, so a step's expert forwards F are
not fixed (``unsloth/models/_utils.py:15750``, ``:15472``, ``:15376``). F is counted by our arm. With P = layers x accumulation (192 here),
a layer that is recomputed runs its experts twice a micro-batch and a kept layer once, so P <= F <= 2P, and 2P - F layer-forwards were kept.
For micro-batches of at most 1,024 token slots, padding included, each step launches exactly:

    _nf4_grouped_kernel     2F + 2P    the 4-bit base weights inside the product (moe_nf4_grouped.py:744, moe_utils.py:7152-7195)
    _grouped_gemm_kernel    4F + 4P    the two LoRA factors                       (moe_utils.py:7348-7374)
    _grouped_wgrad_kernel        4P    their weight gradients                     (moe_utils.py:1061)

and ``torch._grouped_mm`` never runs. The profile is one census over its steps, so the bars are the formulas summed over them. A larger
micro-batch takes another path, for which nothing is registered: 11 of the 60 steps hold one, and steps 23, 24 and 25 do not.

THE COUNTER. F is the arm's own counter of ``forward_moe_backend_bnb4bit``: one Python integer added to per call, or one addition on a CPU
tensor inside a compiled block. It never reads the device or waits for it. The step stamps are ``card_clock_timed.py``'s, on both sides.

    python3 pos85.py check-pins --families F --e4b-sha S --gnf4-sha S --unsloth V --zoo V [--e4b-env X] [--extra-env X] [--staged DIR]
    python3 pos85.py drive-env                  # the pins as the drive's environment, for the manifest's command
    python3 pos85.py pip-args stack|release|proof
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
# them). For another release change this block and the tables of the amendment's text, then run tests/test_tc1_pos85.py. The box script, the
# drive, the manifest and the tests all read it from here. Unsloth's launch counts (KERNELS, below) are one release's own as well.
PINS = {"experts4bit-qlora": "0.60.0", "grouped-nf4-gemm": "0.52.0", "unsloth": "2026.12.16", "unsloth_zoo": "2026.12.13"}
WHEEL_SHA256 = {"experts4bit-qlora": "d665fbc3552b571413349a752fe437fde1e8d3a1d2d319ee2f173bc596b8b18b",
                "grouped-nf4-gemm": "ae413b1bbcc201c51bcc87a930477ef51f84527f6e1a3a5db989d403afa6db20",
                "unsloth": "7d963528992447d7ae8c1f0e5480397ac0c9c9ae701d8af115630c5a0e25e5de",
                "unsloth_zoo": "af170645d342da5f68eae943c431249890690eb8da2db051d49ad6fc3958c403"}
E4B_SHA = "2d22a5ba2fef978e969d9cb404265eb9e41e8484"      # the release's tag commit: venv-e4b's git install, which no arm uses
GNF4_SHA = "5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d"     # the release's tag commit
E4B_CALLS_PER_FORWARD = 2                                  # e4b's counter: one fused call per projection, and an expert forward has two
TORCH = "2.12.1+cu130"
#: what Unsloth's own install line for these versions resolved to on 2026-12-24
STACK = {"bitsandbytes": "0.51.0", "peft": "0.22.0", "accelerate": "1.16.0", "transformers": "5.18.0", "trl": "1.20.0", "triton": "3.7.1",
         "torchao": "0.18.0"}
#: the box may remove torchao when its import breaks Unsloth's (P38 amendment 2), so it is pinned at install and not asserted afterwards
STACK_ASSERTED = tuple(k for k in STACK if k != "torchao")
STACK_IN_RECEIPT = ("bitsandbytes", "peft", "transformers", "triton")
HELPER_SHA256 = {"release_proof": "aff3fc80db8d35bbf94a9aaeed125c9d424cfe93bf16eb0e6868b6f9d03f13e0",
                 "card_clock": "14494c6d045f5840457fb26477c83435f17ecfdf35438a0cfcbd703d6547eba8",
                 "card_clock_timed": "b1049675e97001ca06e8ead32c57074d6444cfcfcc10098e067507dd75ea23c4"}
OWN_IMPORT = {"experts4bit-qlora": "experts4bit_qlora", "grouped-nf4-gemm": "nf4_qlora", "unsloth": "unsloth", "unsloth_zoo": "unsloth_zoo"}
HARNESS_ENV = ("E4B_SHA", "E4B_VENV", "GNF4_SHA", "GNF4_SHA_B")
PYCACHE_PREFIX = "/tmp/tc1-pycache-"
CLOCK_FLOOR, STOCK_WATTS, MIN_MOPS = 2700, 575, 15

# -- the arms ------------------------------------------------------------------------------------------------------------------------
E4B, UNSLOTH = "e4b", "unsloth"
BASE = {E4B: "fused_attn4_m_fd", UNSLOTH: "ckpt_unsloth_m_fv"}
NAME = {E4B: "e4b", UNSLOTH: "Unsloth"}
DRAWS = {side: (tag, tag + "_d2") for side, tag in BASE.items()}
STEPS, WINDOW = 60, (3, 22)                                # (profiled steps, warm): steps 23..25
GATE_STEPS, GATE_TAG = 28, "_gate"                         # the gate arms: the draws' flags and window, 28 steps
HEAVY_TAG, HEAVY_STEPS, HEAVY_WINDOW = "_s22", 22, (1, 21)  # step 22 alone: one of the 11 steps with a micro-batch over the cap
KEEP0_TAG = "_keep0"                                       # Unsloth with UNSLOTH_GC_KEEP_LAYERS=0
#: the UNSLOTH_* names each arm must have run with, and no other: the harness sets the first on every arm and the second on Unsloth's
ARM_ENV = {E4B: {"UNSLOTH_ENABLE_LOGGING": "1"}, UNSLOTH: {"UNSLOTH_ENABLE_LOGGING": "1", "UNSLOTH_MOE_BACKEND": "grouped_mm"}}
KEEP0_ENV = {**ARM_ENV[UNSLOTH], "UNSLOTH_GC_KEEP_LAYERS": "0"}

# -- the bars ------------------------------------------------------------------------------------------------------------------------
SLOT_CAP = 1024
KERNELS = {"_nf4_grouped_kernel": (2, 2), "_grouped_gemm_kernel": (4, 4), "_grouped_wgrad_kernel": (0, 4)}     # a x F + b x P a step
TORCH_OP = "aten::_grouped_mm"
KEPT_ROWS = 80                                             # tc1_arm.summarize_profile keeps this many rows of each list
HELDOUT_MAX = 0.01
BAR = 0.05                                                 # a side's two draws, and the gap between the sides
ANNOTATION_RE = re.compile(r"^(Optimizer\.step#|ProfilerStep#)")
OTHER_PATHS = ("torch_grouped_mm", "manual_grouped_mm", "unsloth_loop", "unsloth_triton")     # the arm's counters of every other backend
BEFORE_PROFILER = 10                                       # steps before the window that show whether the planner was keeping layers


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
    T.EXPECTED[FAM] = [(side, tag) for side in BASE for tag in DRAWS[side]]
    T.OWN_ENGAGEMENT_FAMS.add(FAM)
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


def pins_line():
    return "POS85_PINS " + " ".join([f"e4b {PINS['experts4bit-qlora']} @{E4B_SHA} gnf4 {PINS['grouped-nf4-gemm']} @{GNF4_SHA}",
                                     f"unsloth {PINS['unsloth']} unsloth_zoo {PINS['unsloth_zoo']}"] + [f"{k} {v}" for k, v in HELPER_SHA256.items()])


def drive_env():
    """The four assignments the drive and the box check, for the manifest's command."""
    return f"E4B_SHA={E4B_SHA} GNF4_SHA={GNF4_SHA} TC1_UNSLOTH_VERSION={PINS['unsloth']} TC1_UNSLOTH_ZOO_VERSION={PINS['unsloth_zoo']}"


def pip_args(kind):
    """``stack`` goes with Unsloth's install. ``release`` is ours, installed into the same environment afterwards, with every pin but
    torchao's: the box may have removed that by then, and naming it would put it back."""
    ours = {k: PINS[k] for k in ("experts4bit-qlora", "grouped-nf4-gemm")}
    versions = {"stack": STACK, "release": {**ours, **{k: STACK[k] for k in STACK_ASSERTED}}, "proof": PINS}[kind]
    return [f"{k}=={v}" for k, v in versions.items()]


def version_lines():
    return [f"e4b(t212) {PINS['experts4bit-qlora']} (PyPI)", f"gnf4(t212) {PINS['grouped-nf4-gemm']} (PyPI)", f"torch(e4b-t212) {TORCH}",
            *(f"{k}(t212) {STACK[k]}" for k in STACK_ASSERTED)]


def tripwire(versions_txt):
    """In the arms' environment, after both installs: every version is the pin, the two of ours came from the index, and they import."""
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
    for dist in ("experts4bit-qlora", "grouped-nf4-gemm"):
        if md.distribution(dist).read_text("direct_url.json") is not None:
            raise SystemExit(f"tripwire: {dist} is not an index install")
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
        m = re.fullmatch(re.escape(" ".join(pip_args("proof"))) + r" pycache_prefix (\S+)", (_one(lines, f"RELEASE_PROOF {kind} OK ") or "").strip())
        if not m or not m.group(1).startswith(PYCACHE_PREFIX):
            bad.append(f"no single RELEASE_PROOF {kind} line for the four pins under a fresh prefix")
        elif kind == "binding":
            prefix = m.group(1)
    if (_one(lines, "POS85_KNOB_ENV ") or "").strip() != "none":
        bad.append("the arms' environment is unread, or it sets a knob of either framework (POS85_KNOB_ENV)")
    recs = [_as_dict(ln) for ln in _lines(os.path.join(d, "release_proof_pos85_binding.json")) if ln.strip()]
    for dist, version in PINS.items():
        got = [x for x in recs if x.get("dist") == dist]
        x = got[0] if len(got) == 1 else {}
        if not (x.get("version") == version and x.get("record_equal") is True and x.get("record") == "RECORD equal" and x.get("first_diff") is None
                and x.get("sha256") == WHEEL_SHA256[dist] and x.get("pycache_fresh") is True and prefix and x.get("pycache_prefix") == prefix and OWN_IMPORT[dist] in (x.get("imports") or {})
                and str(x.get("wheel") or "").startswith(f"{dist.replace('-', '_')}-{version}-")):
            bad.append(f"no single proof that {dist} {version} on the box is the registered wheel {WHEEL_SHA256[dist][:16]}")
    have = _lines(os.path.join(d, "versions.txt"))
    bad += [f"versions.txt has no line {want!r}" for want in version_lines() if want not in have]
    burn = _as_dict(_one(lines, "CARD_CLOCK "))
    if not (burn.get("pass") is True and burn.get("rule") == "timed_steps" and burn.get("floor_mhz") == CLOCK_FLOOR and burn.get("stock_watts") == STOCK_WATTS
            and burn.get("mode") == "clock"):
        bad.append(f"no single passing burn at {CLOCK_FLOOR} MHz and {STOCK_WATTS} W")
    m = re.match(r"(\d+(?:\.\d+)?) Mops", _one(lines, "SINGLE_THREAD ") or "")
    if not m or float(m.group(1)) < MIN_MOPS:
        bad.append(f"no single-thread speed of at least {MIN_MOPS} Mops")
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
    r["_clock"] = clock.read_draw(os.path.join(d, f"gpuclk_{base}.txt"), r, CLOCK_FLOOR) if clock else {"verdict": "UNREAD", "why": "no clock helper at its pin"}
    r["_log"] = [re.sub(r"[0-9a-f]{16,}", "<key>", ln.strip())[:200] for ln in _lines(os.path.join(d, "logs", f"run_{base}.log"))
                 if "Mega-cache" in ln or "checkpoint_skip_layers" in ln]
    return r


def forwards(r):
    """F for every step, or None. Unsloth's is the backend counter itself, e4b's is its counter over E4B_CALLS_PER_FORWARD."""
    r = r or {}
    side, kps, n = r.get("framework"), r.get("kernel_calls_per_step"), r.get("steps")
    if type(n) is not int or not _ints(kps, n):
        return None
    if side == UNSLOTH and r.get("kernel_counter_key") == "moe_bnb4bit_backend":
        return list(kps)
    if side == E4B and r.get("kernel_counter_key") == "fused_grouped_lora" and all(k % E4B_CALLS_PER_FORWARD == 0 for k in kps):
        return [k // E4B_CALLS_PER_FORWARD for k in kps]
    return None


def _layers_x_accum(r):
    L, A = r.get("n_layers"), r.get("accum")
    return L * A if type(L) is int and type(A) is int and L > 0 and A > 0 else None


def slots(r):
    """Per step, the token slots (padding included) of its largest micro-batch, or None."""
    lens, m, n = (r or {}).get("microbatch_padded_len"), (r or {}).get("micro_batch"), (r or {}).get("steps")
    if type(m) is not int or type(n) is not int or not isinstance(lens, list) or len(lens) != n or not all(isinstance(s, list) and s and _ints(s, len(s)) for s in lens):
        return None
    return [max(s) * m for s in lens]


def launches(T, r):
    """{name: launches over the profiled steps} for the three kernels and the torch op, or None without a whole profile. The arm keeps the
    top rows of each list by time, so a kernel that is absent from a full list may have run: that is None as well, never a zero."""
    prof = T._pos80_profile(r)
    if prof is None or len(prof["top_device"]) >= KEPT_ROWS and not set(KERNELS) <= {x["name"] for x in prof["top_device"]}:
        return None
    return {name: sum(x["count"] for x in prof["top_cpu" if name == TORCH_OP else "top_device"] if x["name"] == name) for name in (*KERNELS, TORCH_OP)}


def engagement(T, r, window=WINDOW):
    """("ENGAGED" | "MISMATCH" | "UNREAD", why, detail) for one Unsloth arm. MISMATCH means that the counts were read and are not the
    source's: the amendment then has no answer, and publishes the counts. ``detail`` carries them either way."""
    n, warm = window
    F, P, S, got = forwards(r), _layers_x_accum(r or {}), slots(r), launches(T, r)
    detail = {"F": F[warm:warm + n] if F else None, "P": P, "got": got, "want": None}
    if F is None or P is None or S is None or got is None or len(F) < warm + n:
        return "UNREAD", "the forward counts, the micro-batch lengths or the profile are missing or not whole", detail
    if max(S[warm:warm + n]) > SLOT_CAP:
        return "UNREAD", f"a profiled step holds a micro-batch of {max(S[warm:warm + n])} slots, over {SLOT_CAP}: nothing is registered for that path", detail
    want = {k: a * sum(detail["F"]) + b * P * n for k, (a, b) in KERNELS.items()}
    detail["want"] = {**want, TORCH_OP: 0}
    why = [f"step {warm + 1 + i}: {f} expert forwards, outside {P} to {2 * P}" for i, f in enumerate(detail["F"]) if not P <= f <= 2 * P]
    why += [f"{k} launched {got[k]} times, not {w}" for k, w in detail["want"].items() if got[k] != w]
    per = (r.get("kernel_calls_all") or [])[warm:warm + n]
    if len(per) != n or any(not isinstance(c, dict) or c.get("unsloth_grouped_mm") != f or any(c.get(k) != 0 for k in OTHER_PATHS)
                            for c, f in zip(per, detail["F"])):
        why.append("a profiled step's experts did not all run on the grouped backend (kernel_calls_all)")
    return ("MISMATCH", "; ".join(why), detail) if why else ("ENGAGED", f"F {'/'.join(map(str, detail['F']))} on steps {warm + 1} to {warm + n}", detail)


def planner_stopped(r, window=WINDOW):
    """Why the profiler itself may have changed Unsloth's run, or "". The planner stops keeping layers for good when memory outside torch's
    allocator grows (``_utils.py:14814-14849``), and the profiler's own buffers are such memory. The sign: layers were kept in the ten steps
    before the profiler, and in no step after it, although one of those has a micro-batch as short as one that was kept."""
    n, warm = window
    F, P, lens = forwards(r), _layers_x_accum(r or {}), (r or {}).get("microbatch_padded_len")
    if F is None or P is None or slots(r) is None:
        return "the forward counts are unread"
    before = [i for i in range(max(1, warm - BEFORE_PROFILER), warm) if F[i] < 2 * P]
    after = range(warm + n, len(F))
    if not before or not after or any(F[i] < 2 * P for i in after):
        return ""
    if min(min(lens[i]) for i in after) > max(min(lens[i]) for i in before):
        return ""
    return f"layers were kept at step {before[-1] + 1} and at no step after the profiled ones: the profiler may have switched that off"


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


def arm_why(T, r, *, window=WINDOW, gate=False, env=None, bars=True):
    """This amendment's own predicates on one finished arm, beside TC1's general ones. An empty list is as registered. ``bars=False`` is for
    the arm that profiles step 22, for which no launch count is registered."""
    side, have, why = r.get("framework"), r.get("env") or {}, []
    for pkg, want in {"torch": TORCH, **PINS, **{k: STACK[k] for k in STACK_IN_RECEIPT}}.items():
        if have.get(pkg) != want:
            why.append(f"{pkg} {have.get(pkg)!r}, not the pinned {want}")
    if have.get("unsloth_env") != (env or ARM_ENV[side]):
        why.append(f"the arm ran with {have.get('unsloth_env')!r}, not {env or ARM_ENV[side]!r}")
    hook = r.get("arm_hook") or {}
    if hook.get("sha256") != HELPER_SHA256["card_clock_timed"]:
        why.append("the step stamps are not card_clock_timed.py's at its pin")
    for key, positive in (("s_per_step_median_11plus", True), ("peak_vram_gb", True), ("eval_loss_final", False)):
        if _num(r.get(key), positive) is None:
            why.append(f"{key} {r.get(key)!r} is not a finite number")
    chunked = _as_dict(r.get("chunked_lm_loss"))
    if side == E4B and (not chunked or chunked.get("runtime_refusals") or 0):
        why.append("e4b's chunked loss refused at run time, or recorded nothing")
    if forwards(r) is None:
        why.append("the expert forwards per step are unread")
    try:
        gpu_ms(T, r)
        why += [w for w in [profile_why(r, window)] if w]
        if side == UNSLOTH and bars:
            verdict, text, _ = engagement(T, r, window)
            why += [f"engagement {verdict}: {text}"] if verdict != "ENGAGED" else []
    except ValueError as e:
        why.append(f"GPU time: {e}")
    clock = r.get("_clock") or {}
    # a 28-step gate arm may hold too few clock samples to judge, which is no fault of the card's; missing stamps are a fault at any length
    if clock.get("verdict") != "PASS" and not (gate and clock.get("verdict") == "UNREAD" and "busy_samples" in clock):
        why.append(f"card {clock.get('verdict')}: {clock.get('why')}")
    return why


def _rows(T, d, tags, steps, *, gate=False):
    """[{side, tag, r, status, why}] for the named arms, judged by TC1's general predicates (as this family's registered draws) and by this
    amendment's own. ``why`` is empty only for a valid arm."""
    arms = {(side, tag): load_arm(d, side, tag + (GATE_TAG if gate else "")) for side, tag in tags}
    rcs = T.load_summary(d)
    rcs = {(FAM, side, tag): rcs.get((FAM, side, tag + (GATE_TAG if gate else ""))) for side, tag in tags}
    general = T.reduce_family(FAM, {k: r for k, r in arms.items() if r}, rcs, steps)
    by = {(x["fw"], x["tag"]): x for x in general["rows"]}
    out = []
    for (side, tag), r in arms.items():
        x = by.get((side, tag)) or {}
        if not r or x.get("status") != "OK":
            why = [f"the arm did not finish ({x.get('status') or 'no receipt'}: {str(x.get('reason') or '')[:160]})"]
        else:
            why = ([] if x.get("validity") == "VALID" else [x.get("why") or f"general validity {x.get('validity')}"]) + arm_why(T, r, gate=gate)
        out.append({"side": side, "tag": tag, "r": r or {}, "status": x.get("status") or "NOT_RUN", "why": why})
    return out


def gate(T, d):
    """(passed, [reasons]): the box's own facts, then one short arm a side at the draws' flags and window, judged as the draws are."""
    why = box_why(d)[1]
    for x in _rows(T, d, [(side, tag) for side, tag in BASE.items()], GATE_STEPS, gate=True):
        why += [f"{x['side']}: {w}" for w in x["why"]]
        if x["side"] == UNSLOTH and not x["why"] and planner_stopped(x["r"]):
            why.append(f"{x['side']}: {planner_stopped(x['r'])}")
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
    """The whole reading: {verdict, why, rows, gate, facts, measures, headline, ...}. The first clause that applies is the verdict."""
    facts, bad = box_why(d)
    passed, gate_why = gate(T, d)
    rows = _rows(T, d, [(side, tag) for side in BASE for tag in DRAWS[side]], STEPS)
    out = {"facts": facts, "gate": passed, "gate_why": gate_why, "rows": rows, "measures": {}, "headline": None, "heldout": None}
    if bad:
        return dict(out, verdict="NOT_READ", why=bad)
    if not passed:
        return dict(out, verdict="NOT_READ", why=[f"the gate failed: {w}" for w in gate_why])
    why = [f"{x['side']}/{x['tag']}: {w}" for x in rows for w in x["why"]]
    why += [f"{x['side']}/{x['tag']}: {planner_stopped(x['r'])}" for x in rows if x["side"] == UNSLOTH and not x["why"] and planner_stopped(x["r"])]
    if why:
        return dict(out, verdict="NOT_READ", why=why)
    draws = {side: [x["r"] for x in rows if x["side"] == side] for side in BASE}
    held = out["heldout"] = {side: statistics.mean(float(r["eval_loss_final"]) for r in rs) for side, rs in draws.items()}
    out["measures"] = {"gpu": measure(*([gpu_ms(T, r) for r in draws[side]] for side in (E4B, UNSLOTH))),
                       "wall": measure(*([float(r["s_per_step_median_11plus"]) for r in draws[side]] for side in (E4B, UNSLOTH)))}
    if abs(held[E4B] - held[UNSLOTH]) > HELDOUT_MAX:
        return dict(out, verdict="QUALITY_DIFFERS", why=[f"mean held-out loss at step {STEPS}: e4b {held[E4B]:.5f}, Unsloth {held[UNSLOTH]:.5f}, more than {HELDOUT_MAX} apart"])
    return dict(out, verdict="READ", why=[], headline=headline_side(out["measures"]))


def predictions(T, d, res):
    """P239 to P241, each as registered: HELD, FALSIFIED or UNTESTED."""
    reads = [(t, engagement(T, load_arm(d, UNSLOTH, t) or {})) for t in (BASE[UNSLOTH] + GATE_TAG, *DRAWS[UNSLOTH])]
    state = [v for _, (v, _, _) in reads]
    out = [("P239", "FALSIFIED" if "MISMATCH" in state else "UNTESTED" if "UNREAD" in state else "HELD", "; ".join(f"{t}: {v} ({w})" for t, (v, w, _) in reads))]
    for pid, key, name in (("P240", "gpu", "GPU time"), ("P241", "wall", "wall time")):
        m = res["measures"].get(key) if res["verdict"] == "READ" else None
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


def sentences(res):
    """What the results page and the README may say, fixed before the run. Every sentence with a ratio gives GPU time and wall time together.
    No sentence ranks the two peaks."""
    if res["verdict"] == "NOT_READ":
        return [f"The run of {_date(res['rows'])} gave no valid reading. No side is named, and no ratio is given."]
    g, w = res["measures"]["gpu"], res["measures"]["wall"]
    where = (f"On {_date(res['rows'])}, on one RTX 5090 ({res['facts']['cpu']}) at TC1's field recipe, e4b {PINS['experts4bit-qlora']} and Unsloth {PINS['unsloth']} "
             f"on torch {TORCH}")
    figures = (f"GPU time a step: e4b {g['median'][E4B]:.0f} ms, Unsloth {g['median'][UNSLOTH]:.0f} ms (steps 23 to 25, kernels only). "
               f"Wall time a step: e4b {w['median'][E4B]:.3f} s, Unsloth {w['median'][UNSLOTH]:.3f} s (median of steps 11 to 60).")
    heavy = over_cap(res["rows"][0]["r"])
    path = (f"{len(heavy)} of the {STEPS} steps hold a micro-batch over {SLOT_CAP:,} token slots, which Unsloth runs on another kernel path. The GPU time leaves "
            f"those steps out and the wall time includes them.")
    if res["verdict"] == "QUALITY_DIFFERS":
        return [f"{where} did not reach the same held-out loss, so no side is named. {figures}", path]
    side = res["headline"]
    if side:
        slow = UNSLOTH if side == E4B else E4B
        ratio = {k: m["median"][slow] / m["median"][side] for k, m in res["measures"].items()}
        shown = {k: "" if m["state"] == "AHEAD" else ", under our 5 % bar" for k, m in res["measures"].items()}
        first = (f"{where}: {NAME[slow]} took {ratio['gpu']:.2f}x {NAME[side]}'s GPU time a step{shown['gpu']} and {ratio['wall']:.2f}x its wall time{shown['wall']}. {figures}")
    else:
        states = {"AHEAD": "a gap over our 5 % bar", "NO_DIFFERENCE": "no difference shown at our 5 % bar", "UNSTABLE": "not stable between a side's own two draws"}
        first = f"{where}: no side is named. GPU time reads {states[g['state']]}, wall time {states[w['state']]}. {figures}"
    return [first, path]


def _span(r, kept=False):
    """F, or the kept layer-forwards 2P - F, over the steps the wall time is read on (11 onwards: Unsloth's first step makes a pass more)."""
    F, P = (forwards(r) or [])[10:], _layers_x_accum(r or {})
    v = F if not kept else [2 * P - f for f in F] if P else []
    return "unread" if not v else str(v[0]) if min(v) == max(v) else f"{min(v)} to {max(v)}, median {statistics.median(v):g}"


def _f(x, nd):
    return "unread" if _num(x, positive=False) is None else f"{x:.{nd}f}"


def _heavy_counts(T, r):
    """Step 22's kernels as recorded: every expert kernel among the kept rows, and the torch op."""
    prof = T._pos80_profile(r)
    if prof is None:
        return None
    return {**{x["name"]: x["count"] for x in prof["top_device"] if x.get("family") == "fused_kernel"},
            TORCH_OP: sum(x["count"] for x in prof["top_cpu"] if x["name"] == TORCH_OP)}


def _counts(c):
    return ", ".join(f"{k} {v}" for k, v in c.items()) if c else "unread"


def _gpu_or_none(T, r):
    try:
        return gpu_ms(T, r)
    except ValueError:
        return None


def render(T, d):
    res = score(T, d)
    out = [f"## Amendment 85: e4b {PINS['experts4bit-qlora']} and Unsloth {PINS['unsloth']} at TC1's field recipe", "", f"**Rule: {res['verdict']}**"]
    out += [f"- {w}" for w in res["why"]] + [""] + [f"> {s}" for s in sentences(res)]
    if res["measures"]:
        out += ["", "| measure | e4b draws | Unsloth draws | spread e4b / Unsloth | reads |", "|---|---|---|---|---|"]
        for key, name, nd in (("gpu", "GPU ms a step, steps 23 to 25", 1), ("wall", "wall s a step, median of 11 to 60", 4)):
            m = res["measures"][key]
            cells = [" / ".join(f"{v:.{nd}f}" for v in m["draws"][s]) for s in (E4B, UNSLOTH)]
            out.append(f"| {name} | {cells[0]} | {cells[1]} | {m['spread'][E4B]:.2%} / {m['spread'][UNSLOTH]:.2%} | {m['state']}{' ' + NAME[m['ahead']] if m['ahead'] else ''} |")
    gates = [(side, tag + GATE_TAG, load_arm(d, side, tag + GATE_TAG)) for side, tag in BASE.items()]
    extras = [(side, tag + HEAVY_TAG, load_arm(d, side, tag + HEAVY_TAG)) for side, tag in BASE.items()]
    extras.append((UNSLOTH, BASE[UNSLOTH] + KEEP0_TAG, load_arm(d, UNSLOTH, BASE[UNSLOTH] + KEEP0_TAG)))
    why = {(x["side"], x["tag"]): x["why"] for x in res["rows"]}
    for side, tag, r in gates + extras:
        kw = {"window": HEAVY_WINDOW, "bars": False} if tag.endswith(HEAVY_TAG) else {"env": KEEP0_ENV} if tag.endswith(KEEP0_TAG) else {"gate": True}
        why[(side, tag)] = arm_why(T, r, **kw) if r and r.get("status") == "ok" else [f"did not finish ({(r or {}).get('status') or 'no receipt'})"]
    arms = [("gate", *a) for a in gates] + [("draw", x["side"], x["tag"], x["r"]) for x in res["rows"]] + [("reported only", *a) for a in extras]
    out += ["", "Every arm the box ran. Only the four draws are judged.", "",
            "| arm | use | valid | GPU ms a profiled step | wall s a step | F a step, from step 11 | kept layer-forwards a step, from step 11 | clock MHz in the timed steps | peak GB | last held-out |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for use, side, tag, r in arms:
        r = r or {}
        out.append(f"| {side}/{tag} | {use} | {'NO' if why[(side, tag)] else 'yes'} | {_f(_gpu_or_none(T, r), 1)} | {_f(r.get('s_per_step_median_11plus'), 4)} | {_span(r)} | {_span(r, kept=True)} | "
                   f"{_f((r.get('_clock') or {}).get('sm_median'), 0)} ({(r.get('_clock') or {}).get('verdict', 'unread')}) | {_f(r.get('peak_vram_gb'), 3)} | {_f(r.get('eval_loss_final'), 5)} |")
    notes = [f"- {side}/{tag} (reported only): {w}" for side, tag, _ in extras for w in why[(side, tag)]]
    out += ["", *notes] if notes else []
    out += ["", f"Kernel launches over the profiled steps on Unsloth's arms. The bars hold for steps 23 to 25, in the gate arm and the two draws. Step 22 holds a micro-batch over "
            f"{SLOT_CAP:,} slots: it has no bar, and its kernels are listed as recorded.", "", "| arm | profiled steps | F in them | launches | registered |", "|---|---|---|---|---|"]
    for use, side, tag, r in arms:
        if side != UNSLOTH:
            continue
        heavy = tag.endswith(HEAVY_TAG)
        window = HEAVY_WINDOW if heavy else WINDOW
        _, _, x = engagement(T, r or {}, window)
        out.append(f"| {tag} | {window[1] + 1} to {window[0] + window[1]} | {'/'.join(map(str, x['F'])) if x['F'] else 'unread'} | {_counts(_heavy_counts(T, r) if heavy else x['got'])} | "
                   f"{'none' if heavy else _counts(x['want'])} |")
    out += ["", "**Peak memory is reported and not ranked.** Unsloth measures the card's free memory and spends it on speed, by keeping layers it would otherwise recompute, so its peak "
            "partly shows how large the card is. The `_keep0` arm shows its peak with that turned off (`UNSLOTH_GC_KEEP_LAYERS=0`)."]
    heavy_rows = []
    for x in res["rows"]:
        ms, cap = x["r"].get("step_ms"), set(over_cap(x["r"]))
        if isinstance(ms, list) and len(ms) == STEPS and all(_num(v) for v in ms):
            split = [[v for i, v in enumerate(ms, 1) if i >= 11 and (i in cap) is over] for over in (True, False)]
            if all(split):
                heavy_rows.append(f"| {x['side']}/{x['tag']} | {statistics.median(split[0]):.0f} | {statistics.median(split[1]):.0f} |")
    if heavy_rows:
        steps = over_cap(res["rows"][0]["r"])
        out += ["", f"Steps with a micro-batch over {SLOT_CAP:,} slots: {', '.join(map(str, steps))}. Median wall ms in steps 11 to 60:", "",
                "| draw | those steps | the others |", "|---|---|---|", *heavy_rows]
    notes = [f"- {side}/{tag}: {ln}" for use, side, tag, r in arms if side == UNSLOTH for ln in (r or {}).get("_log") or []]
    out += ["", "Unsloth's own lines on its compile cache and on kept layers (reported, never judged):", *(notes or ["- none"])]
    out += ["", "| prediction | reads | evidence |", "|---|---|---|"] + [f"| {p} | **{v}** | {e} |" for p, v, e in predictions(T, d, res)]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="TC1 amendment 85's pins, gate and rule")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check-pins")
    for name in ("families", "e4b-sha", "gnf4-sha", "unsloth", "zoo", "e4b-env", "extra-env"):
        c.add_argument("--" + name, default="")
    c.add_argument("--staged", default=None)
    sub.add_parser("pip-args").add_argument("kind", choices=("stack", "release", "proof"))
    sub.add_parser("tripwire").add_argument("versions_txt")
    sub.add_parser("knob-env")
    sub.add_parser("drive-env")
    sub.add_parser("gate").add_argument("dir")
    r = sub.add_parser("reduce")
    r.add_argument("dir")
    r.add_argument("--md", default=None)
    a = ap.parse_args(argv)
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
