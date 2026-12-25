# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KML on the box: what it stages, which boxes it refuses, what it installs, and the command line of one draw. The pins and the arms are
``kml_reduce.py``'s, so what runs and what is scored are one table. Standard library only, except ``tripwire`` and ``fetch``.

    kml_box.py stage REPO       the kit's files, checked against their digests (kml_drive.sh, before anything is rented)
    kml_box.py check            the same question on the box, and the two commits
    kml_box.py door             card, driver, disk, memory, one CPU core; writes draws/box.json. Exit 13 for the disk, 18 for the rest
    kml_box.py pip              the requirements, one a line; Triton comes after them, by itself (kml_run.sh)
    kml_box.py tripwire         the installed versions and commits are the pins
    kml_box.py fetch SECONDS    the model, given up as soon as its average pace is too slow for SECONDS
    kml_box.py tokens           the micro-batches' rows, checked against their digest
    kml_box.py arm TAG          becomes the training process of that draw, or of that gradient check
    kml_box.py after TAG        its files under the draw's own name, and the card's clock during its timed steps if it finished; a check's gradients
                                against those of C"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import types
import time
from pathlib import Path

import kml_reduce as red

FAM, FILES = "qwen3kml", {
    "bench/kml/kml_run.sh": None, "bench/kml/kml_box.py": None, "bench/kml/kml_hook.py": None, "bench/kml/kml_reduce.py": None,     # this lane's own
    "bench/kml/KML-PREREG.md": None,                      # the shared gate reads the registration that D's tolerance names
    "bench/tc1/tc1_trainer_arm.py": red.ARM_FILE_SHA256,
    "bench/tc1/tc1_arm.py": "434c77c17720944e5564706f4615742f9fdc675e1a9ac57b51c3e2efbffe17c0",
    "bench/tp4/tp4_alpaca.py": "34761911c2a6986bffbcb72d3ebb5ce56d54834bb2285fec8a6f0b996562535d",
    "bench/common/card_clock.py": "14494c6d045f5840457fb26477c83435f17ecfdf35438a0cfcbd703d6547eba8",
    "bench/common/card_clock_timed.py": "b1049675e97001ca06e8ead32c57074d6444cfcfcc10098e067507dd75ea23c4",
    "bench/common/hf_fetch_watchdog.py": "3db26fc46e3ada94013f0849501775bd6d425ab20668f763f68f5e881ffb3635",
    "bench/common/fetch_pace.py": "ee31c430244e8e2f0902e21c685c0bc13e020c2175d57fd52be8ac522796a99b",
    "bench/kml/kml_grad_gate.py": "bdd3f4c027eef5c69efcf10aac8e6890be52f91ff359a83c8dce9487f079f5d7",
    "bench/common/host_facts.py": "a7acfa7ed6425b5f0dd0c30ad1f4e43701ac9cb6969668dc7fa38ab01bbe1077"}
PLAN = Path("bench/kml/KML-PREREG.md")
#: these two are always staged by tc1_drive.sh; naming them twice would copy them twice
BY_THE_DRIVER = ("bench/tc1/tc1_arm.py", "bench/tp4/tp4_alpaca.py")
MODEL, REVISION = "Qwen/Qwen3-30B-A3B", "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
#: what the baseline of the day resolved to, for the packages this side uses
STACK = {"transformers": "5.18.0", "bitsandbytes": "0.51.0", "accelerate": "1.16.0", "peft": "0.22.0"}
CARD, CARD_MIB, DRIVERS = "5090", (31000, 33000), (580, 615)    # torch's cu130 build needs 580; from 615 on the clock rule can refuse a fast card
DISK_GB, RAM_GIB, MOPS = 100, 64, 15.0
KNOBS = ("E4B_", "NF4_QLORA_", "GNF4_", "KML_WHOLE", "KML_G", "CUBLAS_", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")    # would change an arm unseen
DRAWS = Path("draws")


class Refused(Exception):
    def __init__(self, why, code=78):
        super().__init__(why)
        self.code = code


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# -- before anything is installed ------------------------------------------------------------------------------------------------------------
def staged(paths):
    """Refuse a file that is missing or is not the pinned one. ``paths``: {the kit's path: where it lies now}."""
    for name, path in paths.items():
        if not Path(path).is_file():
            raise Refused(f"{name} is missing")
        if FILES[name] and sha256(path) != FILES[name]:
            raise Refused(f"{name} is {sha256(path)[:16]}, not the pinned {FILES[name][:16]}")


def stage(repo):
    staged({f: Path(repo) / f for f in FILES})
    return " ".join(str(Path(repo) / f) for f in FILES if f not in BY_THE_DRIVER)


def check(env=os.environ):
    staged({f: Path(f).name for f in FILES})
    for name, want in (("E4B_SHA", red.E4B_SHA), ("GNF4_SHA", red.GNF4_SHA)):
        if env.get(name) != want:
            raise Refused(f"{name} {env.get(name)} is not the plan's {want}")
    stray = sorted(k for k in env if k.startswith(KNOBS) and k not in ("E4B_SHA", "GNF4_SHA"))
    if stray:
        raise Refused(f"the environment sets {', '.join(stray)}: only an arm's own switches may")
    PLAN.parent.mkdir(parents=True, exist_ok=True)        # the driver copies every file flat; the gate looks for the plan at its own path
    shutil.copy(PLAN.name, PLAN)
    return f"KML pins: e4b {red.E4B_SHA} gnf4 {red.GNF4_SHA} arm file {red.ARM_FILE_SHA256[:16]}"


def _smi(query):
    out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
    return [x.strip() for x in (out.strip().splitlines() or [""])[0].split(",")]


def memory_gib(root=Path("/")):
    """What this container may use: the machine's memory, or its own limit when that is lower."""
    kib = int(re.search(r"MemTotal:\s+(\d+)", (root / "proc/meminfo").read_text()).group(1))
    limits = [kib * 1024]
    for f in ("sys/fs/cgroup/memory.max", "sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            limits.append(int((root / f).read_text()))
        except (OSError, ValueError):
            pass
    return round(min(limits) / 2 ** 30, 1)


def cpu(root=Path("/")):
    """(model, physical cores)"""
    text = (root / "proc/cpuinfo").read_text()
    name = re.search(r"model name\s*:\s*(.+)", text)
    cores = {(re.search(r"physical id\s*:\s*(\d+)", b), re.search(r"core id\s*:\s*(\d+)", b)) for b in text.split("\n\n") if b.strip()}
    cores = {(a.group(1), b.group(1)) for a, b in cores if a and b}
    return (name.group(1).strip() if name else None), len(cores) or os.cpu_count()


def door(root=Path("/"), disk="/root"):
    import host_facts
    try:
        name, mib, driver = (_smi("name,memory.total,driver_version") + ["", "", ""])[:3]
        model, cores = cpu(root)
    except (OSError, subprocess.SubprocessError) as e:
        raise Refused(f"the card or the CPU cannot be read: {e}", 18) from e
    box = {"card": name, "card_mib": mib, "driver": driver, "disk_free_gb": round(shutil.disk_usage(disk).free / 1e9), "memory_gib": memory_gib(root),
           "cpu": model, "physical_cores": cores, "single_thread_mops": host_facts.cpu_loop_mops(), "plan_sha256": sha256(PLAN)}
    DRAWS.mkdir(exist_ok=True)
    (DRAWS / "box.json").write_text(json.dumps(box, indent=1) + "\n", encoding="utf-8")
    major = driver.split(".")[0]
    for ok, why, code in (
            (CARD in name and mib.isdigit() and CARD_MIB[0] <= int(mib) <= CARD_MIB[1], f"card {name!r} with {mib} MiB is not an RTX {CARD}", 18),
            (major.isdigit() and DRIVERS[0] <= int(major) < DRIVERS[1], f"driver {driver or 'unreadable'} is outside {DRIVERS[0]} to {DRIVERS[1] - 1}", 18),
            (box["disk_free_gb"] >= DISK_GB, f"{box['disk_free_gb']} GB of free disk, {DISK_GB} needed", 13),
            (box["memory_gib"] >= RAM_GIB, f"{box['memory_gib']} GiB of memory, {RAM_GIB} needed", 18),
            (box["single_thread_mops"] >= MOPS, f"one CPU core reads {box['single_thread_mops']} Mops, {MOPS:g} needed", 18)):
        if not ok:
            raise Refused(why, code)
    return "DOOR " + json.dumps(box)


# -- the install, the model, the rows --------------------------------------------------------------------------------------------------------
def requirements():
    git = "git+https://github.com/pjordanandrsn/{0}.git@{1}"
    return [f"torch=={red.TORCH}", f"experts4bit-qlora @ {git.format('experts4bit-qlora', red.E4B_SHA)}",
            f"grouped-nf4-gemm @ {git.format('grouped-nf4-gemm', red.GNF4_SHA)}", *(f"{k}=={v}" for k, v in STACK.items()),
            "safetensors", "huggingface_hub>=0.23", "sentencepiece", "tiktoken", "brotli>=1.2.0"]


def tripwire():
    import importlib.metadata as md
    import inspect

    import torch
    from experts4bit_qlora import enable_fast_train, load_moe_4bit_streaming  # noqa: F401  the arm's own two imports
    try:                                                  # came with the fix for the attention adapters of kept layers
        from experts4bit_qlora.engines.moe_keep import moe_keep_installed  # noqa: F401
    except ImportError as e:
        raise Refused("this experts4bit-qlora doesn't train the attention adapters of kept layers", 9) from e
    from nf4_qlora import _compact_delta_enabled, fused_grouped_lora
    for dist, want in (("experts4bit-qlora", red.E4B_SHA), ("grouped-nf4-gemm", red.GNF4_SHA)):
        got = json.loads(md.distribution(dist).read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
        if got != want:
            raise Refused(f"{dist} was installed from {got}, not {want}", 9)
    pins = {**STACK, "triton": red.TRITON}
    off = {k: md.version(k) for k, v in pins.items() if md.version(k) != v}
    if off or torch.__version__ != red.TORCH:
        raise Refused(f"{off or torch.__version__} where {({k: pins[k] for k in off} or red.TORCH)} is pinned", 9)
    if "dgrad_kernel" not in inspect.signature(fused_grouped_lora).parameters or _compact_delta_enabled():
        raise Refused("the kernel's training entry is not the one the arms call, or its compact form is on by itself", 9)
    if not torch.cuda.is_available():
        raise Refused("torch sees no card", 9)
    # the package asked by itself: where the package "kernels" is installed, transformers wraps this function and the fused rotary stays off, without a word
    from experts4bit_qlora.engines.rope_train import enable_fused_rope
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeAttention
    if enable_fused_rope(types.SimpleNamespace(modules=lambda: [object.__new__(Qwen3MoeAttention)])) != 1:
        raise Refused(f"the fused rotary stays off; the package kernels is {'' if any(md.distributions(name='kernels')) else 'not '}installed", 9)
    return "TRIPWIRE OK " + " ".join([f"torch {torch.__version__}", *(f"{k} {md.version(k)}" for k in ("experts4bit-qlora", "grouped-nf4-gemm", *pins))])


def fetch(budget_s, every_s=30.0):
    """The pinned model. The shared watchdog restarts a fetch that stops; one that runs too slowly to finish in time ends here (exit 15)."""
    import fetch_pace
    import hf_fetch_watchdog as dog
    from huggingface_hub import hf_hub_download
    t0 = time.time()
    with open(hf_hub_download(MODEL, "model.safetensors.index.json", revision=REVISION), encoding="utf-8") as f:
        total = int(json.load(f)["metadata"]["total_size"])
    allow = [x for p in ("*.safetensors", "*.json", "*.txt", "tokenizer*") for x in ("--allow", p)]
    run = subprocess.Popen([sys.executable, "hf_fetch_watchdog.py", "--repo", MODEL, "--revision", REVISION, "--budget-s", str(budget_s), *allow])
    while run.poll() is None:
        done, spent = dog.blob_bytes(dog.blobs_dir(MODEL)), time.time() - t0
        if not fetch_pace.can_finish(done, total, spent, budget_s - spent):
            run.terminate()
            raise Refused(f"the model comes too slowly: {done / 1e9:.1f} of {total / 1e9:.1f} GB in {spent:.0f} s, {budget_s:.0f} s allowed", 15)
        time.sleep(every_s)
    if run.returncode:
        raise Refused(f"the model's fetch ended with {run.returncode}", 15)
    return f"MODEL {MODEL}@{REVISION[:12]} {total / 1e9:.1f} GB in {time.time() - t0:.0f} s"


def recipe():
    """TC1's field recipe, as its box script hands it to the baseline's own e4b arm."""
    return ["--fam", FAM, "--model", MODEL, "--revision", REVISION, "--steps", str(red.STEPS), "--seq", "2048", "--micro-batch", "2", "--accum", str(red.ACCUM),
            "--autocast", "0", "--lr", "2e-4", "--r", "16", "--alpha", "16", "--seed", "3407", "--offload", "0", "--optim", "adamw_8bit", "--weight-decay", "0.001",
            "--lr-schedule", "linear", "--warmup-steps", "5", "--eval-n", "8", "--attn-4bit", "1", "--adapter-dtype", "native", "--lora-init", "matched:3407"]


def tokens():
    Path("data").mkdir(exist_ok=True)
    subprocess.run([sys.executable, str(Path("tp4_alpaca.py").resolve()), "--out", str(Path("data/ds_alpaca.json").resolve())], check=True, cwd="data")
    got = sha256("data/ds_alpaca.json")
    if got != red.TEXT_SHA256:
        raise Refused(f"the text is {got[:16]}, not the pinned {red.TEXT_SHA256[:16]}", 29)
    subprocess.run([sys.executable, "tc1_arm.py", "--prepare", "--fam", FAM, "--model", MODEL, "--revision", REVISION, "--data", "data/ds_alpaca.json", "--data-sha", got,
                    "--seq", "2048", "--eval-n", "8", "--template", "alpaca", "--tokens", "tokens.json"], check=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    got = json.loads(Path("tokens.json").read_text(encoding="utf-8"))["sha256"]
    if got != red.TOKENS_SHA256:
        raise Refused(f"the rows are {got[:16]}, not the pinned {red.TOKENS_SHA256[:16]}", 29)
    return f"ROWS {got}"


# -- one draw --------------------------------------------------------------------------------------------------------------------------------
def draw(tag, work):
    """(argv, the environment it adds) of the training process. Every draw is the same but for its arm's switches."""
    arm = tag.rsplit("-", 1)[0]
    cores = json.loads((DRAWS / "box.json").read_text(encoding="utf-8"))["physical_cores"]
    argv = ["tc1_trainer_arm.py", "--framework", "e4b", "--arm", "fused", "--tag", tag, *recipe(), "--tokens", "tokens.json", "--tokens-sha", red.TOKENS_SHA256,
            "--profile-steps", str(red.PROFILED), "--profile-warm", str(red.STEPS - red.PROFILED), "--prereg", "bench/kml/KML-PREREG.md",
            "--out", str(DRAWS), "--adapter-dir", f"{work}/adapters"]
    env = {"OMP_NUM_THREADS": str(cores), "HF_HUB_OFFLINE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TC1_BOX_CLASS": "RTX 5090",
           "TC1_ARM_HOOK": "kml_hook:make", "TC1_ARM_HOOK_SHA256": sha256("kml_hook.py"), "KML_WHERE": str((DRAWS / f"where-{tag}.json").resolve()), **red.SWITCHES[arm]}
    return argv, env


def gate(tag, work):
    """The same process as the arm's draws up to its first forward; then the gradient check of ``kml_hook.Gate`` in place of the training."""
    argv, env = draw(f"{red.arm_of(tag)}-1", work)
    argv[argv.index("--tag") + 1] = tag
    # cuBLAS reads its setting when the process first uses it, so it has to be in the environment from the start
    return argv, {**env, "TC1_ARM_HOOK": "kml_hook:gate", "KML_GATE": str((DRAWS / f"{tag}.json").resolve()), "KML_GRADIENTS": str(gradients_of(tag, work)),
                  "E4B_TRAIN_DETERMINISTIC": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}


def gradients_of(tag, work):
    return Path(work, f"{tag}.pt")


def hold_against_c(tag, work):
    """The shared gate's record of this arm against C, with C's second reading as the control; one arm's gradients at a time stay on the disk."""
    import kml_grad_gate as grad_gate
    mine, c, again = (gradients_of(t, work) for t in (tag, *red.GATES[:2]))
    if tag == red.GATES[0]:
        return f"{tag}: {'the reference is read' if mine.exists() else 'NO GRADIENTS'}"
    arm = red.arm_of(tag)
    if all(f.exists() for f in (mine, c, again)):
        first, second = grad_gate.load(c), grad_gate.load(again)
        if mine == again:
            made = grad_gate.repeat(first, second)
        else:
            made = grad_gate.compare(first, grad_gate.load(mine), red.TOLERANCE.get(arm), control=second)
            mine.unlink()
        grad_gate.write(made, DRAWS / f"grad_gate-{arm}.json")
    said = red.gradients(DRAWS)[arm]
    return f"{tag}: gradients {said['verdict']}: " + ("; ".join(said["why"][:4]) or f"{said['same_bytes']} of {said['expected']} the same bytes, worst {said['worst']}")


def after(tag):
    """Only a draw that finished has a clock to judge. One that ran out of memory or died leaves none, so it is never repeated."""
    if tag in red.GATES:
        return hold_against_c(tag, os.environ["KML_WORK"])
    for end in (".json", "_profile.json"):
        if (DRAWS / f"{FAM}_e4b_{tag}{end}").exists():
            (DRAWS / f"{FAM}_e4b_{tag}{end}").replace(DRAWS / f"{tag}{end}")
    try:
        receipt = json.loads((DRAWS / f"{tag}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"{tag}: no readable receipt"
    if receipt.get("status") != "ok":
        return f"{tag}: {receipt.get('status')}: {str(receipt.get('reason'))[:200]}"
    out = subprocess.run([sys.executable, "card_clock_timed.py", "check-draw", str(DRAWS / f"gpuclk-{tag}.txt"), str(DRAWS / f"{tag}.json"), "--floor", str(red.CLOCK_MHZ)],
                         capture_output=True, text=True).stdout
    (DRAWS / f"clock-{tag}.json").write_text(out, encoding="utf-8")
    judged = json.loads(out)
    return f"{tag}: ok, clock {judged['verdict']} {judged.get('sm_median')} MHz, {receipt['s_per_step_median_11plus']} s a step, peak {receipt['peak_vram_gb']} GB"


def main(argv):
    what, rest = argv[0], argv[1:]
    if what == "arm":
        line, env = (gate if rest[0] in red.GATES else draw)(rest[0], os.environ["KML_WORK"])
        Path(os.environ["KML_WORK"], "adapters").mkdir(parents=True, exist_ok=True)
        os.execve(sys.executable, [sys.executable, "-u", *line], {**os.environ, **env})
    do = {"stage": lambda: stage(rest[0]), "check": check, "door": door, "pip": lambda: "\n".join(requirements()), "tripwire": tripwire,
          "fetch": lambda: fetch(float(rest[0])), "tokens": tokens, "after": lambda: after(rest[0])}[what]
    try:
        print(do())
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr if what in ("stage", "pip") else sys.stdout)
        return e.code
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
