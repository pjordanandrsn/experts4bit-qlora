# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KML's box side, rehearsed on a CPU before a card is rented: bench/kml/kml_run.sh itself, in a sandbox, through every one of its exits.

What is real: the box script, ``kml_box.py``, ``kml_reduce.py`` and ``kml_hook.py``; the pinned training arm and the pinned clock check, byte for
byte; every process as its own process; e4b's loader, ``enable_fast_train``, checkpoints and kept layers on transformers' Qwen3-MoE, tiny; and
grouped-nf4-gemm's own ``nf4_qlora.py`` (the copy under bench/tpeak, or the file ``KML_NF4_QLORA`` names).

What stands in: the grouped GEMMs, over bitsandbytes' NF4 dequantize (test_tpeak_census_smoke.py); the CUDA calls; nvidia-smi and /proc; pip, the
model's download, the text and the tokenizer; and the burn's matmul. The staged scoring file is set to the tiny model's 3 layers, 12 steps, this torch and
these rows, the staged recipe to PyTorch's AdamW. Nothing here says how fast or how large a real step is.

This file is also the sandbox's python: ``python test_kml_box.py --box-python <arguments>``."""
import hashlib
import importlib.util
import json
import os
import re
import runpy
import shutil
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KML, HERE = ROOT / "bench" / "kml", Path(__file__).resolve()
LAYERS, STEPS, ACCUM = 3, 12, 2
CONFIG = dict(hidden_size=64, intermediate_size=64, moe_intermediate_size=64, num_attention_heads=2, num_key_value_heads=2, head_dim=32, num_hidden_layers=LAYERS,
              num_experts=8, num_experts_per_tok=2, vocab_size=512, max_position_embeddings=512, use_cache=False, tie_word_embeddings=False)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# -- the sandbox's python ----------------------------------------------------------------------------------------------------------------------
def _box():
    return Path(os.environ["KML_SANDBOX"])


def _says(what, tag=None):
    """What this case wants to go wrong: KML_CASE is JSON."""
    v = json.loads(os.environ.get("KML_CASE", "{}")).get(what)
    return (tag in v) if tag and v else v


class Tokenizer:
    eos_token, eos_token_id, pad_token_id = "</s>", 1, 0

    def __call__(self, text, **k):
        return types.SimpleNamespace(input_ids=[2 + (ord(c) * 7 + i) % 500 for i, c in enumerate(text[-90:])])


class Event:
    """A mark in time, read from the host's clock."""
    def __init__(self, enable_timing):
        assert enable_timing

    def record(self):
        self.at = time.perf_counter()

    def elapsed_time(self, other):
        return (other.at - self.at) * 1e3


def _cuda(torch):
    """The calls of ``torch.cuda`` that the arm and the hook make, with a card that holds 10 GB more after every read."""
    c, state = torch.cuda, {"n": 0}

    def grows(*a, **k):
        state["n"] += 1
        return 10 ** 10 + state["n"]
    for name in ("memory_allocated", "max_memory_allocated", "memory_reserved", "max_memory_reserved"):
        setattr(c, name, grows)
    c.mem_get_info = lambda *a: (4 * 10 ** 9, 34 * 10 ** 9)
    c.reset_peak_memory_stats = c.synchronize = c.empty_cache = lambda *a, **k: None
    c.Event = Event
    # only the arm's own question "is there a card" is answered with yes: to every library this stays a machine without one
    c.is_available = lambda: sys._getframe(1).f_code.co_name in ("main", "tripwire")

    def cpu(x):
        return "cpu" if (isinstance(x, str) and x.startswith("cuda")) or (isinstance(x, torch.device) and x.type == "cuda") else x
    for owner, name in ((torch.Tensor, "to"), (torch.nn.Module, "to"), (torch, "tensor")):
        real = getattr(owner, name)
        setattr(owner, name, lambda *a, _real=real, **k: _real(*[cpu(x) for x in a], **{n: cpu(v) for n, v in k.items()}))


def _arm(argv):
    """One training process: the pinned arm file as it is, on the tiny model."""
    tag, out = argv[argv.index("--tag") + 1], Path(argv[argv.index("--out") + 1])
    (_box() / "clock").write_text("2400" if _says("slow", tag) and not (out / f"{tag}.first.json").exists() else "2880")
    if _says("dies", tag):
        print("the rehearsal's injected failure", file=sys.stderr)
        return 1
    replay = os.environ.get("KML_REPLAY")
    if replay and tag.startswith("gate-"):
        for f in Path(replay).glob(f"{tag}.json"), Path(replay).glob(f"grad_{tag.removesuffix('-again')}.json"):
            for x in f:
                shutil.copy(x, out / x.name)
        return 0
    if replay and not _says("oom", tag):
        time.sleep(0.2)
        for end in (".json", "_profile.json"):
            shutil.copy(Path(replay) / f"{tag}{end}", out / f"qwen3kml_e4b_{tag}{end}")
        return 0
    import torch
    import transformers

    smoke = _load("tpeak_smoke", ROOT / "tests" / "test_tpeak_census_smoke.py")
    smoke.torch = torch
    torch.set_num_threads(1)
    sys.modules["nf4_grouped"], sys.modules["nf4_route"] = smoke._kernel_modules()
    _cuda(torch)
    import bitsandbytes.nn.modules
    bitsandbytes.nn.modules.has_avx512bf16 = lambda: False     # a CPU that has it repacks each 4-bit weight in place at its first eval; no card does
    import experts4bit_qlora
    from experts4bit_qlora.engines import moe_keep
    real = experts4bit_qlora.load_moe_4bit_streaming
    experts4bit_qlora.load_moe_4bit_streaming = lambda model, device, dtype, r, alpha, **k: real(str(_box() / "tiny"), "cpu", dtype, r, alpha, quant_type=k["quant_type"])
    moe_keep._experts_offloaded = lambda layer: False
    transformers.AutoTokenizer.from_pretrained = staticmethod(lambda *a, **k: Tokenizer())

    def slow_step(*a):
        time.sleep(0.4)                                    # the clock check wants whole seconds of timed steps
        if _says("oom", tag):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory: the rehearsal's")
    from torch.optim.optimizer import register_optimizer_step_post_hook
    register_optimizer_step_post_hook(slow_step)
    import tc1_arm
    tc1_arm.DEV = "cpu"                                    # the arm's own switch for its tests
    sys.argv = argv
    runpy.run_path(argv[0], run_name="__main__")
    return 0


def _pip(argv):
    smoke = _load("tpeak_smoke", ROOT / "tests" / "test_tpeak_census_smoke.py")
    if "-r" not in argv:
        for name, _, version in (x.partition("==") for x in argv if "==" in x):
            assert "--no-deps" in argv, argv               # alone it would argue with torch's own requirement
            smoke._dist_info(_box() / "site", name, "3.8.0" if _says("triton") else version, None)
        return 0
    if _says("pip"):
        print("ERROR: the rehearsal's index is down", file=sys.stderr)
        return 1
    from packaging.requirements import Requirement
    for line in Path(argv[argv.index("-r") + 1]).read_text().splitlines():
        r = Requirement(line)
        if r.url:
            smoke._dist_info(_box() / "site", r.name, "0.0.1", "0" * 40 if _says("commit") else r.url.rsplit("@", 1)[1])
        elif str(r.specifier).startswith("==") and r.name != "torch":
            smoke._dist_info(_box() / "site", r.name, str(r.specifier)[2:], None)
    named = os.environ.get("KML_NF4_QLORA")
    shutil.copy(named or ROOT / "bench" / "tpeak" / "gnf4" / "nf4_qlora.b4c44dbf.py.txt", _box() / "site" / "nf4_qlora.py")
    return 0


def _box_python(argv):
    with open(_box() / "calls.txt", "a") as f:
        f.write(" ".join(argv) + "\n")
    argv = argv[1:] if argv[0] == "-u" else argv
    name = Path(argv[0]).name
    if argv[:2] == ["-m", "venv"]:
        (Path(argv[2]) / "bin").mkdir(parents=True)
        shutil.copy(_box() / "bin" / "python3", Path(argv[2]) / "bin" / "python")
        return 0
    if argv[:2] == ["-m", "pip"]:
        return _pip(argv) if argv[2] == "install" else 0
    if argv[0] == "-c":
        sys.path.insert(0, os.getcwd())
        exec(argv[1], {})
        return 0
    sys.path[:0] = [os.getcwd(), str(_box() / "site"), str(ROOT)]
    sys.executable = str(_box() / "bin" / "python3")
    if name == "tp4_alpaca.py":
        rows = [{"instruction": f"Say {i}.", "input": "", "output": "word " * (1 + i * 7 % 23)} for i in range(56)]
        Path(argv[argv.index("--out") + 1]).write_text(json.dumps({"train": rows[:48], "eval": rows[48:]}))
        return 0
    if name == "hf_fetch_watchdog.py":
        return 75 if _says("model") else 0
    if name == "tc1_trainer_arm.py":
        return _arm(argv)
    if name == "tc1_arm.py":
        import transformers
        transformers.AutoTokenizer.from_pretrained = staticmethod(lambda *a, **k: Tokenizer())
        sys.argv = argv
        runpy.run_path(argv[0], run_name="__main__")
        return 0
    if name == "card_clock_timed.py":
        cct = _load("card_clock_timed", Path(argv[0]).resolve())
        real, mhz = cct.screen_card, _says("burn") or 2880
        burned = lambda s: cct._card_clock().summarize([(mhz, 14000, 60, 0)] * 60)  # noqa: E731
        cct.screen_card = lambda floor, watts, seconds: real(floor, watts, seconds, burn=burned)
        return cct.main(argv[1:])
    if name == "kml_box.py":
        box = _load("kml_box", Path(argv[0]).resolve())
        box.door.__defaults__ = (_box(), str(_box()))
        box.shutil = types.SimpleNamespace(copy=shutil.copy, disk_usage=lambda p: types.SimpleNamespace(free=(_says("disk") or 300) * 10 ** 9))
        if argv[1] == "door":
            import host_facts
            host_facts.cpu_loop_mops = lambda: _says("mops") or 24.0
        if argv[1] == "tripwire":
            import torch
            _cuda(torch)
            smoke = _load("tpeak_smoke", ROOT / "tests" / "test_tpeak_census_smoke.py")
            sys.modules["nf4_grouped"], sys.modules["nf4_route"] = smoke._kernel_modules()
            from experts4bit_qlora.engines import rope_train
            from transformers.models.qwen3_moe import modeling_qwen3_moe as qwen
            rope_train.triton, plain = rope_train.triton or object(), qwen.apply_rotary_pos_emb       # there is no Triton here
            if _says("kernels"):                           # a wrapper with another result: the package refused any wrapper then, and judges by the result since #2382
                qwen.apply_rotary_pos_emb = lambda *args, **kwargs: tuple(-x for x in plain(*args, **kwargs))
        if argv[1] == "fetch":
            import huggingface_hub
            (_box() / "index.json").write_text(json.dumps({"metadata": {"total_size": 1}}))
            huggingface_hub.hf_hub_download = lambda *a, **k: str(_box() / "index.json")
            box.fetch.__defaults__ = (0.05,)
        return box.main(argv[1:])
    assert name == "kml_reduce.py", argv
    sys.argv = argv
    runpy.run_path(argv[0], run_name="__main__")
    return 0


if __name__ == "__main__":
    assert sys.argv[1] == "--box-python"
    sys.path.pop(0)                                        # tests/, which a box's python doesn't have
    try:
        sys.exit(_box_python(sys.argv[2:]))
    except SystemExit as e:
        raise SystemExit(e.code) from None

import pytest  # noqa: E402

torch = pytest.importorskip("torch")
sys.path.insert(0, str(KML))
red, box = _load("kml_reduce", KML / "kml_reduce.py"), _load("kml_box", KML / "kml_box.py")
sys.path.remove(str(KML))

SMI = r'''#!/bin/bash
case "$1" in
  *name,memory.total*) echo "${CARD_SAYS:-NVIDIA GeForce RTX 5090, 32607, 595.99}";;
  *enforced.power.limit*) echo "${KML_WATTS:-575.00}, 575.00, 575.00";;
  *clocks.sm,clocks.mem*) echo "$(cat "$KML_SANDBOX/clock" 2>/dev/null || echo 300), 14000, 60, 0x0000000000000000";;
  *) echo "GPU-1, 0:1, 5, 5, 16, 16, 575.00, 3090, 14001, 98.0, 595.99";;
esac
'''


class Sandbox:
    def __init__(self, at, tokens=None):
        self.at, self.w = at, at / "root" / "tc1"
        self.w.mkdir(parents=True)
        (at / "bin").mkdir()
        (at / "site").mkdir()
        assert not any((p / box.PLAN).exists() for p in (self.w, *self.w.parents)), "run it outside the repository: the shared gate would find the plan there"
        for f in box.FILES:                                # flat, as the driver copies them
            shutil.copy(ROOT / f, self.w)
        for tool, text in {"python3": f'#!/bin/sh\nexec "{sys.executable}" "{HERE}" --box-python "$@"\n', "nvidia-smi": SMI,
                           "sleep": f'#!/bin/sh\nexec {shutil.which("sleep")} 0.03\n', "git": "#!/bin/sh\n"}.items():
            (at / "bin" / tool).write_text(text)
            (at / "bin" / tool).chmod(0o755)
        (at / "proc").mkdir()
        (at / "proc" / "cpuinfo").write_text("".join(f"processor\t: {i}\nmodel name\t: A CPU @ 5 GHz\nphysical id\t: 0\ncore id\t\t: {i % 8}\n\n" for i in range(16)))
        (at / "proc" / "meminfo").write_text("MemTotal:       131072000 kB\n")
        self.edit("kml_run.sh", ("/root/", f"{at}/root/"))
        self.edit("kml_reduce.py", ("LAYERS = 48", f"LAYERS = {LAYERS}"), ("STEPS, ACCUM, PROFILED = 60, 4, 3", f"STEPS, ACCUM, PROFILED = {STEPS}, {ACCUM}, 3"),
                  (red.TORCH, torch.__version__), (red.TEXT_SHA256, self.text_sha()), *([(red.TOKENS_SHA256, tokens)] if tokens else []))
        self.edit("kml_box.py", ('"adamw_8bit"', '"adamw_torch"'))

    def edit(self, name, *pairs):
        s = (self.w / name).read_text()
        for old, new in pairs:
            assert old in s, (name, old)
            s = s.replace(old, new)
        (self.w / name).write_text(s)

    def text_sha(self):
        subprocess.run([str(self.at / "bin" / "python3"), "tp4_alpaca.py", "--out", str(self.at / "text.json")], check=True, env=self.env())
        return hashlib.sha256((self.at / "text.json").read_bytes()).hexdigest()

    def env(self, **more):
        return {"PATH": f"{self.at / 'bin'}:/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(self.at), "KML_SANDBOX": str(self.at), "TC1_RUN_NONCE": "n0", "E4B_SHA": red.E4B_SHA,
                "GNF4_SHA": red.GNF4_SHA, "TC1_DEADLINE_EPOCH": str(int(time.time()) + 10800), "PYTHONDONTWRITEBYTECODE": "1",
                **{k: os.environ[k] for k in ("KML_NF4_QLORA",) if k in os.environ}, **more}

    def run(self, replay=None, env=None, **case):
        """The box script to its end; its exit code, which it also has to have written down."""
        env = self.env(KML_CASE=json.dumps(case), **({"KML_REPLAY": str(replay)} if replay else {}), **(env or {}))
        p = subprocess.run(["bash", "kml_run.sh"], cwd=self.w, env=env, capture_output=True, text=True, timeout=1500)
        self.out = p.stdout + p.stderr
        self.summary = (self.w / "summary.txt").read_text()
        assert (self.w / "TC1_EXIT_CODE.n0").read_text().strip() == str(p.returncode), self.out[-2000:]
        assert (self.w / "TP_DONE.n0").exists() and (self.w / "TC1_SUCCESS.n0").exists() == (p.returncode == 0) and (self.w / "TC1_RUN_NONCE").read_text() == "n0\n"
        assert not (self.at / "root" / "kml-work").exists()
        return p.returncode

    @property
    def calls(self):
        return (self.at / "calls.txt").read_text()

    @property
    def verdict(self):
        return json.loads((self.w / "draws" / "kml_verdict.json").read_text())

    @property
    def started(self):
        return (self.w / "draws" / "draws-started.txt").read_text().split()

    def told(self):
        """What the box itself says of its draws, for an assertion that fails: on another machine the sandbox is gone afterwards."""
        logs = [f"{f.name}: ...{f.read_text(errors='replace')[-1500:]}" for f in (self.w / "draws" / f"{t}.log" for t in self.started[-1:]) if f.exists()]
        import bitsandbytes.nn.modules as bnb
        cpu = f"has_avx512bf16 of this machine: {getattr(bnb, 'has_avx512bf16', lambda: 'not in this bitsandbytes')()}; the arm is told False"
        return "\n".join([self.summary[-3000:], f"void: {json.dumps(self.verdict.get('void'))[:3000]}", cpu, *logs])


@pytest.fixture(scope="module")
def rows_sha(tmp_path_factory):
    """The rows' digest, from a box that refuses them: they are not the pinned ones."""
    s = Sandbox(tmp_path_factory.mktemp("rows"))
    assert s.run() == 29 and "rows rc=29 REFUSED: the rows are " in s.summary, s.out[-3000:]
    return json.loads((s.w / "tokens.json").read_text())["sha256"]


@pytest.fixture(scope="module")
def full(tmp_path_factory, rows_sha):
    """All seven gradient checks and all twelve draws for real, the second draw's clock too low the first time."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    s = Sandbox(tmp_path_factory.mktemp("full"), rows_sha)
    torch.manual_seed(1)
    Qwen3MoeForCausalLM(Qwen3MoeConfig(**CONFIG)).save_pretrained(s.at / "tiny")
    s.code = s.run(slow=["C-1"])
    return s


def test_the_whole_run(full):
    assert full.code == 0, full.out[-4000:] + "".join(p.read_text()[-1500:] for p in (full.w / "draws").glob("*.log"))
    assert full.started == [*red.ORDER, "C-1"] and "draws: DONE" in full.summary, full.told()
    assert (full.w / "draws" / "gates-started.txt").read_text().split() == list(red.GATES)
    d = full.verdict
    assert {a: x["verdict"] for a, x in d["gradients"].items()} == dict.fromkeys(red.KEPT, "PASS"), d["gradients"]
    assert all(x["same_bytes"] == x["expected"] == 4 * 2 * LAYERS + 4 * LAYERS for x in d["gradients"].values()), d["gradients"]        # attention's four, the experts' two
    held = {a: json.loads((full.w / "draws" / f"grad_gate-{a}.json").read_text()) for a in red.KEPT}
    assert {a: (x["kind"], (x["tolerance"] or {}).get("registered_sha256")) for a, x in held.items()} == {
        a: ("repeat" if a == "C" else "arms", hashlib.sha256((ROOT / box.PLAN).read_bytes()).hexdigest() if a == "D" else None) for a in red.KEPT}
    assert all(x["slices"]["compared"] == 8 * 4 * LAYERS and x["left_out"]["count"] == 0 for x in held.values()), held["M48"]["slices"]
    assert d["void"] == {}, d["void"]                      # every draw did what the table says: products, form, layers kept, checkpoints, pins, rows, clock
    assert d["repeated"]["C-1"]["first_clock"] == "REFUSE" and d["repeated"]["C-1"]["first_clock_mhz"] == 2400
    assert [(c["arm"], c["layers_kept"], c["draws"]) for c in d["curve"]] == [("D", 0, 2), ("C", 0, 2), ("M24", 1, 2), ("M48", 3, 2), ("W16", 1, 2), ("W32", 2, 2)]
    assert d["host"] == {"card": "NVIDIA GeForce RTX 5090", "driver": "595.99", "cpu": "A CPU @ 5 GHz", "physical_cores": 8, "memory_gib": 125.0, "single_thread_mops": 24.0}
    assert d["verdict"] in full.summary and "VERDICT" in full.summary


def test_one_draw_as_the_box_ran_it(full):
    r = json.loads((full.w / "draws" / "W32-1.json").read_text())
    h = r["arm_hook"]["record"]
    assert r["kernel_calls_per_step"] == [2 * ACCUM * (2 * LAYERS - 2)] * STEPS and r["arm_file"]["sha256"] == red.ARM_FILE_SHA256
    assert h["checkpoints"] == {"layer reentrant": 1, "nothing": 2} and h["longest_micro_batch"]["attention_ran"] == {"1": 2, "2": 1}
    # a mark on every micro-batch: its positions are the batch's, and the pieces add up to the step that the arm timed
    assert len(h["micro_batches"]) == STEPS and [sum(b["positions"]) for b in h["micro_batches"]] == r["positions_per_step"]
    # but in the last step, whose end is marked only after the profiler has written its file; no bar reads that piece
    apart = {i: (sum(b["card_ms"]), ms) for i, (b, ms) in enumerate(zip(h["micro_batches"], r["step_ms"])) if abs(sum(b["card_ms"]) - ms) >= 30}
    assert set(apart) <= {0, STEPS - 1}, apart
    assert h["kept_at"] == {"MoE half": [], "whole": [1, 2]}
    # the package's own setting: the MoE half kept, attention run again in the backward, through its checkpoint
    m = json.loads((full.w / "draws" / "M48-1.json").read_text())["arm_hook"]["record"]
    assert m["kept_at"] == {"MoE half": [0, 1, 2], "whole": []} and m["checkpoints"] == {"attention non-reentrant": 3} and m["longest_micro_batch"]["attention_ran"] == {"2": 3} and m["attention_fused"] == {"fused": 3, "refused": {}}
    assert m["longest_micro_batch"]["gradients"]["tensors"] > 20 and not m["longest_micro_batch"]["gradients"]["missing"]
    assert (r["profile_warm"], r["profile_steps"]) == (STEPS - 3, 3) and r["prereg"] == "bench/kml/KML-PREREG.md"
    first = json.loads((full.w / "draws" / "C-1.first.json").read_text())
    assert first["status"] == "ok" and (full.w / "draws" / "gpuclk-C-1.first.txt").exists() and (full.w / "draws" / "C-1.log").exists()


def test_nothing_is_installed_or_fetched_before_the_box_is_accepted(full):
    order = [next(i for i, line in enumerate(full.calls.splitlines()) if what in line) for what in
             ("kml_box.py check", "kml_box.py door", "card_clock_timed.py burn", "-m venv", "-r requirements.txt", "--no-deps triton==3.7.1", "tripwire", "fetch", "kml_box.py tokens", "arm gate-C",
              "after gate-W16", "arm D-1", "score")]
    assert order == sorted(order)


@pytest.mark.parametrize("code,why,env,case", [
    (78, "E4B_SHA", {"E4B_SHA": "0" * 40}, {}), (78, "GNF4_SHA", {"GNF4_SHA": "0" * 40}, {}), (78, "E4B_MOE_KEEP_LAYERS", {"E4B_MOE_KEEP_LAYERS": "48"}, {}), (78, "KML_WHOLE_LAYERS", {"KML_WHOLE_LAYERS": "16"}, {}),
    (78, "no deadline", {"TC1_DEADLINE_EPOCH": ""}, {}), (13, "free disk", {}, {"disk": 80}), (18, "Mops", {}, {"mops": 9.0}), (18, "burn", {}, {"burn": 2600}),
    (18, "power limit", {"KML_WATTS": "450.00"}, {}), (18, "outside 580", {"CARD_SAYS": "NVIDIA GeForce RTX 5090, 32607, 615.10"}, {}),
    (18, "outside 580", {"CARD_SAYS": "NVIDIA GeForce RTX 5090, 32607, [N/A]"}, {}), (18, "outside 580", {"CARD_SAYS": "NVIDIA GeForce RTX 5090, 32607, 575.57"}, {}),
    (18, "is not an RTX 5090", {"CARD_SAYS": "NVIDIA GeForce RTX 4090, 24564, 595.99"}, {}), (18, "is not an RTX 5090", {"CARD_SAYS": "NVIDIA GeForce RTX 5090, 49140, 595.99"}, {})])
def test_a_box_that_is_refused_costs_no_install(tmp_path, code, why, env, case):
    s = Sandbox(tmp_path)
    assert s.run(env=env, **case) == code and why in s.summary, s.out[-2000:]
    assert "pip" not in s.calls and "fetch" not in s.calls


def test_a_changed_file_is_refused(tmp_path):
    s = Sandbox(tmp_path)
    s.edit("tc1_trainer_arm.py", ("MAX_GRAD_NORM = 1.0", "MAX_GRAD_NORM = 2.0"))
    assert s.run() == 78 and "tc1_trainer_arm.py is" in s.summary and "pip" not in s.calls


@pytest.mark.parametrize("code,why,case", [(9, "install rc=1", {"pip": True}), (9, "was installed from 000", {"commit": True}), (9, "the fused rotary stays off", {"kernels": True}), (9, "{'triton': '3.8.0'} where {'triton': '3.7.1'} is pinned", {"triton": True}), (15, "fetch ended with 75", {"model": True})])
def test_an_install_or_a_download_that_fails_ends_the_run(tmp_path, code, why, case):
    s = Sandbox(tmp_path)
    assert s.run(**case) == code and why in s.summary, s.out[-2000:]
    assert "kml_box.py arm" not in s.calls


def _again(tmp_path, full, rows_sha, env=None, **case):
    s = Sandbox(tmp_path, rows_sha)
    (s.at / "tiny").symlink_to(full.at / "tiny")
    return s, s.run(replay=full.w / "draws", env=env, **case)


def test_out_of_memory_ends_that_arm_and_not_the_run(tmp_path, full, rows_sha):
    """The clock logs of a replay hold no sample of the recorded steps, so its clocks are judged by hand here: this is about the draws' order."""
    s = Sandbox(tmp_path, rows_sha)
    (s.at / "tiny").symlink_to(full.at / "tiny")
    s.edit("kml_run.sh", ('clock_log "draws/gpuclk-$tag.txt" &', f'cp {full.w}/draws/gpuclk-$tag.txt draws/ & true &'))
    assert s.run(replay=full.w / "draws", oom=["M48-1"]) == 0, s.out[-3000:]
    assert s.started == [t for t in red.ORDER if t != "M48-2"], s.told()
    r = json.loads((s.w / "draws" / "M48-1.json").read_text())
    assert (r["status"], r["phase"]) == ("oom", "train") and not (s.w / "draws" / "clock-M48-1.json").exists()
    d = s.verdict
    where = json.loads((s.w / "draws" / "where-M48-1.json").read_text())
    assert where["step"] == 1 and where["micro_batch"] == ACCUM and where["after_the_last_backward"] is True
    assert list(d["did_not_fit"]) == ["M48-1"] and f"in step 1, micro-batch 2 of {where['positions']} positions or after it" in d["did_not_fit"]["M48-1"]
    assert d["speed"]["M48"]["verdict"] == "DID NOT FIT" and d["verdict"].startswith("NO RECOMMENDATION ON 32 GB: M48 did not fit, out of memory in the 12 steps, in step 1")
    assert d["curve"][3]["does_not_fit"] and set(d["void"]) == {"M48-1", "M48-2"}


def test_a_first_draw_that_dies_ends_the_run(tmp_path, full, rows_sha):
    s, code = _again(tmp_path, full, rows_sha, dies=["D-1"])
    assert code == 0 and "draws: STOP" in s.summary and s.verdict["verdict"].startswith("NOT DECIDED")
    assert s.started == ["D-1"], s.told()


def test_a_gradient_check_that_dies_ends_the_run_or_only_its_arm(tmp_path, full, rows_sha):
    s, code = _again(tmp_path / "d", full, rows_sha, dies=["gate-D"])
    assert code == 0 and "draws: STOP" in s.summary and "gate-D: gradients NOT RUN" in s.summary and s.verdict["verdict"].startswith("NOT DECIDED")
    assert "arm D-1" not in s.calls and "arm gate-M48" not in s.calls
    s = Sandbox(tmp_path / "m", rows_sha)
    s.edit("kml_run.sh", ('clock_log "draws/gpuclk-$tag.txt" &', f'cp {full.w}/draws/gpuclk-$tag.txt draws/ & true &'))
    assert s.run(replay=full.w / "draws", dies=["gate-M24"]) == 0
    assert s.started == [t for t in red.ORDER if t not in red.DRAWS["M24"]] and s.verdict["speed"]["M24"]["verdict"] == "NOT READ", s.told()


def test_two_clocks_that_fail_at_the_start_end_the_run(tmp_path, full, rows_sha):
    s, code = _again(tmp_path, full, rows_sha)             # a replay's own log holds no sample of the steps it copies: UNREAD
    assert code == 0 and s.started == ["D-1", "C-1"] and s.verdict["verdict"].startswith("NOT DECIDED"), s.told()


def test_the_deadline_cuts_the_draws_and_what_ran_is_scored(tmp_path, full, rows_sha):
    s, code = _again(tmp_path, full, rows_sha, env={"TC1_DEADLINE_EPOCH": str(int(time.time()) + 400)})
    assert code == 12 and "CUT" in s.summary and s.verdict["verdict"].startswith("NOT DECIDED") and "arm" not in s.calls.split("tokens")[-1]


def test_a_stopped_run_says_so(tmp_path):
    s = Sandbox(tmp_path)
    p = subprocess.Popen(["bash", "kml_run.sh"], cwd=s.w, env=s.env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    while not (s.w / "summary.txt").exists() or "check rc=0" not in (s.w / "summary.txt").read_text():
        assert p.poll() is None, (s.w / "summary.txt").read_text()                # it ended by itself: there is nothing to wait for
        time.sleep(0.05)
    p.send_signal(signal.SIGTERM)
    assert p.wait(60) == 130 and (s.w / "TC1_EXIT_CODE.n0").read_text() == "130\n" and (s.w / "TP_DONE.n0").exists()


# -- the parts that a whole run does not reach ---------------------------------------------------------------------------------------------------
def test_the_driver_would_stage_these_files():
    names = box.stage(ROOT).split()
    assert sorted(Path(n).name for n in names) == sorted(Path(f).name for f in box.FILES if f not in box.BY_THE_DRIVER)
    drive = (ROOT / "bench" / "tc1" / "tc1_drive.sh").read_text()
    assert all(Path(f).name in re.search(r'\nSTAGE="(.*)"', drive).group(1) for f in box.BY_THE_DRIVER)
    ssh = {f"E4B_RENT_{k}": "1" for k in ("SSH_HOST", "SSH_PORT", "SSH_OPTS", "RUN_DIR", "RUN_ID", "DEADLINE_EPOCH", "INSTANCE_ID")}
    out = subprocess.run(["bash", "bench/tc1/tc1_drive.sh"], cwd=ROOT, capture_output=True, text=True, env={
        "PATH": os.environ["PATH"], "HOME": "/nowhere", **ssh, "TC1_BOX": "A", "TC1_DRIVE_DRYRUN": "1", "TC1_RUNNER": "kml_run.sh", "TC1_EXTRA_STAGE": " ".join(names),
        "E4B_SHA": red.E4B_SHA, "GNF4_SHA": red.GNF4_SHA}).stdout
    staged = re.search(r"DRYRUN stage \[(.*?)\]", out).group(1).split()
    assert "bash kml_run.sh" in out and {Path(f).name for f in box.FILES} <= set(staged) and len(staged) == len(set(staged))


def test_the_recipe_is_the_field_recipe():
    """TC1's own defaults, read from its box script; the steps are this lane's."""
    text = (ROOT / "bench" / "tc1" / "tc1_run.sh").read_text()
    recipe = box.recipe()
    mine = {k: recipe[recipe.index(k) + 1] for k in recipe if k.startswith("--")}
    for option, name in {"--seq": "SEQ", "--micro-batch": "MB", "--accum": "ACCUM", "--r": "R", "--alpha": "ALPHA", "--lr": "LR", "--weight-decay": "WD", "--warmup-steps": "WARMUP",
                         "--lr-schedule": "SCHED", "--optim": "OPTIM", "--seed": "SEED", "--eval-n": "EVAL_N", "--autocast": "AUTOCAST"}.items():
        assert mine[option] == re.search(rf"\b{name}=\$\{{TC1_\w+:-([^}}]*)\}}", text).group(1), option
    assert red.TEXT_SHA256 in text and mine["--steps"] == "60" and mine["--lora-init"] == "matched:3407"


def test_the_requirements_name_every_pin():
    lines = box.requirements()
    assert f"torch=={red.TORCH}" in lines and all(f"{k}=={v}" in lines for k, v in box.STACK.items()) and not any("triton" in x for x in lines)
    assert [x.rsplit("@", 1)[1] for x in lines if "git+" in x] == [red.E4B_SHA, red.GNF4_SHA]


def test_what_a_container_may_use_is_its_own_limit(tmp_path):
    (tmp_path / "proc").mkdir()
    (tmp_path / "proc" / "meminfo").write_text("MemTotal:       131072000 kB\n")
    (tmp_path / "sys/fs/cgroup").mkdir(parents=True)
    for limit, gib in (("max", 125.0), (str(48 * 2 ** 30), 48.0), (str(2 ** 60), 125.0)):
        (tmp_path / "sys/fs/cgroup/memory.max").write_text(limit)
        assert box.memory_gib(tmp_path) == gib


@pytest.mark.parametrize("fast,want", [(True, "MODEL"), (False, "comes too slowly")])
def test_a_download_that_cannot_finish_in_time_is_given_up(tmp_path, monkeypatch, fast, want):
    monkeypatch.syspath_prepend(str(ROOT / "bench" / "common"))
    import hf_fetch_watchdog
    import huggingface_hub
    (tmp_path / "i.json").write_text(json.dumps({"metadata": {"total_size": 60 * 10 ** 9}}))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(tmp_path / "i.json"))
    now, polls, ended = [0.0], [0], []
    rate = 5 * 10 ** 7 if fast else 10 ** 7                # 20 minutes, or 100
    monkeypatch.setattr(box.time, "time", lambda: now[0])
    monkeypatch.setattr(box.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    monkeypatch.setattr(hf_fetch_watchdog, "blob_bytes", lambda d: int(rate * now[0]))

    class Watchdog:
        returncode = 0

        def __init__(self, argv):
            assert argv[argv.index("--revision") + 1] == box.REVISION and argv[argv.index("--budget-s") + 1] == "2400"

        def poll(self):
            polls[0] += 1
            return 0 if rate * now[0] >= 60 * 10 ** 9 else None

        def terminate(self):
            ended.append(now[0])
    monkeypatch.setattr(box.subprocess, "Popen", Watchdog)
    if fast:
        assert box.fetch(2400).startswith(want) and not ended
    else:
        with pytest.raises(box.Refused, match=want) as e:
            box.fetch(2400)
        assert e.value.code == 15 and ended == [120.0]     # two minutes, not forty
