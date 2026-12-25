# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBL's box side, rehearsed on a CPU before a card is rented: bench/kbl/kbl_run.sh itself, in lane KML's sandbox (tests/test_kml_box.py says
what is real there and what stands in), through its exits.

Real here beside that: ``keep_layers_under`` and its price, on the tiny model and under a limit so low that the lengths keep 0 to 3 of its 3 layers; the
table of layers by length, made for that model by ``kbl_layers.py`` and made again by the box; the rebuilt tensors; and the gradient checks of a step
whose first micro-batch is priced otherwise than its later ones. The lane's second box is the one rehearsed: arm K ran on the first and needs a switch that the
package no longer has; its receipts are scored in tests/test_kbl.py. The fused norm and rotary are switched on and take their CPU way, which is the plain one. PyTorch's AdamW is used and priced.

This file is also the sandbox's python: ``python test_kbl_box.py --box-python <arguments>``."""
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KBL, HERE = ROOT / "bench" / "kbl", Path(__file__).resolve()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(Path(path).parent))
    return mod


kmlbox = _load("kbl_kml_box_tests", ROOT / "tests" / "test_kml_box.py")
LAYERS, STEPS, ACCUM = kmlbox.LAYERS, kmlbox.STEPS, kmlbox.ACCUM


# -- the sandbox's python ----------------------------------------------------------------------------------------------------------------------
class Tokenizer(kmlbox.Tokenizer):
    """Rows of many lengths: the setting goes by them."""
    def __call__(self, text, **k):
        return super().__call__(text[-(6 + sum(map(ord, text)) % 84):])


kmlbox.Tokenizer = Tokenizer


def _fused_without_a_card():
    """Both fused passes look for Triton when they are switched on, and for a card at each call."""
    from experts4bit_qlora.engines import rmsnorm_train, rope_train
    rmsnorm_train.triton = rmsnorm_train.triton or object()
    rope_train.triton = rope_train.triton or object()


def _arm(argv):
    replay, tag = os.environ.get("KML_REPLAY"), argv[argv.index("--tag") + 1]
    if replay and not tag.startswith("gate-") and not kmlbox._says("oom", tag) and not kmlbox._says("dies", tag):
        time.sleep(0.2)
        out = Path(argv[argv.index("--out") + 1])
        for end in (".json", "_profile.json"):
            shutil.copy(Path(replay) / f"{tag}{end}", out / f"qwen3kbl_e4b_{tag}{end}")
        return 0
    if not (replay and tag.startswith("gate-")):
        _fused_without_a_card()
    import torch
    torch.cuda.memory_stats = lambda: {"reserved_bytes.all.current": 5 * 10 ** 9, "segment.all.current": 70, "inactive_split_bytes.all.current": 10 ** 8}
    code = kmlbox._arm(argv)
    made = Path(argv[argv.index("--out") + 1]) / f"qwen3kbl_e4b_{tag}.json"
    if not tag.startswith("gate-") and made.exists():      # told that it runs on a CPU, the arm writes a peak of 0, which voids a draw: here is the stand-in card's
        doc = json.loads(made.read_text())
        assert doc["peak_vram_gb"] == 0.0
        made.write_text(json.dumps({**doc, "peak_vram_gb": round(max(e["peak_allocated"] for e in doc["arm_hook"]["record"]["edges"]) / 1e9, 3)}))
    return code


def _box_python(argv):
    bare = argv[1:] if argv[0] == "-u" else argv
    name = Path(bare[0]).name
    if name not in ("kbl_box.py", "kbl_reduce.py", "tc1_trainer_arm.py"):
        return kmlbox._box_python(argv)
    with open(kmlbox._box() / "calls.txt", "a") as f:
        f.write(" ".join(argv) + "\n")
    sys.path[:0] = [os.getcwd(), str(kmlbox._box() / "site"), str(ROOT)]
    sys.executable = str(kmlbox._box() / "bin" / "python3")
    if name == "tc1_trainer_arm.py":
        return _arm(bare)
    if name == "kbl_reduce.py":
        sys.argv = bare
        import runpy
        runpy.run_path(bare[0], run_name="__main__")
        return 0
    box = _load("kbl_box", Path(bare[0]).resolve())
    sandbox, says = kmlbox._box(), kmlbox._says
    box.kml.door.__defaults__ = (sandbox, str(sandbox))
    box.kml.shutil = types.SimpleNamespace(copy=shutil.copy, disk_usage=lambda p: types.SimpleNamespace(free=(says("disk") or 300) * 10 ** 9))
    if bare[1] == "door":
        import host_facts
        host_facts.cpu_loop_mops = lambda: says("mops") or 24.0
    if bare[1] == "tripwire":
        import torch
        kmlbox._cuda(torch)
        smoke = kmlbox._load("tpeak_smoke", ROOT / "tests" / "test_tpeak_census_smoke.py")
        sys.modules["nf4_grouped"], sys.modules["nf4_route"] = smoke._kernel_modules()
        _fused_without_a_card()
        box.config = lambda: str(sandbox / "tiny")
    if bare[1] == "fetch":
        import huggingface_hub
        (sandbox / "index.json").write_text(json.dumps({"metadata": {"total_size": 1}}))
        huggingface_hub.hf_hub_download = lambda *a, **k: str(sandbox / "index.json")
        box.kml.fetch.__defaults__ = (0.05,)
    return box.main(bare[1:])


if __name__ == "__main__":
    assert sys.argv[1] == "--box-python"
    sys.path.pop(0)                                        # tests/, which a box's python doesn't have
    try:
        sys.exit(_box_python(sys.argv[2:]))
    except SystemExit as e:
        raise SystemExit(e.code) from None

import pytest  # noqa: E402

torch = pytest.importorskip("torch")
red, box = _load("kbl_reduce", KBL / "kbl_reduce.py"), _load("kbl_box", KBL / "kbl_box.py")
LIMIT = {}                                                 # the tiny model's limit and table, once


def _tiny(folder):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    torch.manual_seed(1)
    Qwen3MoeForCausalLM(Qwen3MoeConfig(**kmlbox.CONFIG)).to(torch.bfloat16).save_pretrained(folder)       # like the real one: a norm in fp32 is not fused
    return folder


class Sandbox(kmlbox.Sandbox):
    def __init__(self, at, tiny=None, like=None, tokens=None):
        self.at, self.w = at, at / "root" / "tc1"
        self.w.mkdir(parents=True)
        (at / "bin").mkdir()
        (at / "site").mkdir()
        for f in box.FILES:                                # flat, as the driver copies them
            shutil.copy(ROOT / f, self.w)
        for tool, text in {"python3": f'#!/bin/sh\nexec "{sys.executable}" "{HERE}" --box-python "$@"\n', "nvidia-smi": kmlbox.SMI,
                           "sleep": f'#!/bin/sh\nexec {shutil.which("sleep")} 0.03\n', "git": "#!/bin/sh\n"}.items():
            (at / "bin" / tool).write_text(text)
            (at / "bin" / tool).chmod(0o755)
        (at / "proc").mkdir()
        (at / "proc" / "cpuinfo").write_text("".join(f"processor\t: {i}\nmodel name\t: A CPU @ 5 GHz\nphysical id\t: 0\ncore id\t\t: {i % 8}\n\n" for i in range(16)))
        (at / "proc" / "meminfo").write_text("MemTotal:       131072000 kB\n")
        if tiny:
            (at / "tiny").symlink_to(tiny)
        self.edit("kbl_run.sh", ("/root/", f"{at}/root/"))
        self.edit("kbl_reduce.py", ("LAYERS = 48", f"LAYERS = {LAYERS}"), ("STEPS, ACCUM, PROFILED = 60, 4, 3", f"STEPS, ACCUM, PROFILED = {STEPS}, {ACCUM}, 3"),
                  ("GNF4_SHA, TORCH, TRITON = kml.GNF4_SHA, kml.TORCH, kml.TRITON", f"GNF4_SHA, TORCH, TRITON = kml.GNF4_SHA, {torch.__version__!r}, kml.TRITON"),
                  ("kml.TEXT_SHA256, kml.TOKENS_SHA256", f"{self.text_sha()!r}, {tokens or kmlbox.red.TOKENS_SHA256!r}"))
        # the tiny model trains with PyTorch's AdamW, and is priced so
        self.edit("kbl_box.py", ("main, stage, Refused = ", 'real = kml.recipe\nkml.recipe = lambda: ["adamw_torch" if x == "adamw_8bit" else x for x in real()]\nmain, stage, Refused = '))
        self.edit("kbl_hook.py", ("optimizer=args.optim", 'optimizer="adamw"'))
        self.edit("kbl_layers.py", ('optimizer="adamw_8bit", card=CARD', 'optimizer="adamw", card=None'))
        if like:
            for f in ("kbl_reduce.py", "kbl_layers.json", "kbl_layers.py"):
                shutil.copy(like.w / f, self.w)

    def run(self, replay=None, env=None, **case):
        """The box script to its end; its exit code, which it also has to have written down."""
        env = self.env(KML_CASE=json.dumps(case), **({"KML_REPLAY": str(replay)} if replay else {}), **(env or {}))
        p = subprocess.run(["bash", "kbl_run.sh"], cwd=self.w, env=env, capture_output=True, text=True, timeout=1500)
        self.out = p.stdout + p.stderr
        self.summary = (self.w / "summary.txt").read_text()
        assert (self.w / "TC1_EXIT_CODE.n0").read_text().strip() == str(p.returncode), self.out[-2000:]
        assert (self.w / "TP_DONE.n0").exists() and (self.w / "TC1_SUCCESS.n0").exists() == (p.returncode == 0)
        assert not (self.at / "root" / "kml-work").exists()
        return p.returncode

    def env(self, **more):
        return {**super().env(**more), "E4B_SHA": more.get("E4B_SHA", red.E4B_SHA), "GNF4_SHA": more.get("GNF4_SHA", red.GNF4_SHA)}

    @property
    def verdict(self):
        return json.loads((self.w / "draws" / "kbl_verdict.json").read_text())


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return _tiny(tmp_path_factory.mktemp("tiny") / "model")


def _python(sandbox, code):
    """``code`` in the sandbox's folder, with its files and this repository's package."""
    env = {**os.environ, "PYTHONPATH": f"{sandbox.w}:{ROOT}", "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-c", code], cwd=sandbox.w, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    return p.stdout


@pytest.fixture(scope="module")
def fitted(tmp_path_factory, tiny):
    """A sandbox whose limit, table and checked step fit the tiny model: the lengths keep 0 to 3 layers, and in the checked step the first micro-batch keeps more than a later one of its length would."""
    s = Sandbox(tmp_path_factory.mktemp("rows"), tiny)
    s.edit("kbl_layers.json", (s.w.joinpath("kbl_layers.json").read_text(), _python(s, "import kbl_layers, json; print(json.dumps(kbl_layers.table({!r}, up_to=512)))".format(str(tiny)))))
    assert s.run() == 29 and "rows rc=29 REFUSED: the rows are " in s.summary, s.out[-3000:]
    tokens = json.loads((s.w / "tokens.json").read_text())
    rows = tokens["train"]
    sizes = [[2 * max(len(rows[(2 * (i * ACCUM + k) + j) % len(rows)]) for j in range(2)) for k in range(ACCUM)] for i in range(STEPS)]
    s = Sandbox(tmp_path_factory.mktemp("fitted"), tiny, tokens=tokens["sha256"])
    found = _python(s, f"""
import json, kbl_layers, kbl_reduce as red
sizes, up = {sizes!r}, {2 * max(map(len, rows))}
low, high = 1e-4, 1.0
def at(gb):
    red.LIMIT_GB = gb
    red.TABLE = kbl_layers.table({str(tiny)!r}, up_to=up)
    return red.TABLE
for _ in range(40):                                        # the limit at which the longest text keeps nothing any more, then a little above it
    gb = (low + high) / 2
    low, high = (gb, high) if at(gb)["K"]["later"][0] < up else (low, gb)
best = None
for n in range(400):
    gb = high * (0.80 + n * 0.0005)
    t = at(gb)
    kept = [red.step_layers("K", s) for s in sizes]
    more = [red.step_layers("F", s) for s in sizes]
    steps = [i for i, (k, f, s) in enumerate(zip(kept, more, sizes)) if k[0] < f[0] and k[1:] == f[1:] and len(set(s)) == len(s)]
    seen = len({{n for k in kept for n in k}})
    if steps and (best is None or seen > best[0]):
        best = seen, gb, steps[0] + 1, t
print(json.dumps(best))
""")
    seen, gb, step, table = json.loads(found)
    assert seen >= 3, "the lengths of this text do not tell enough counts of layers apart"
    s.edit("kbl_reduce.py", ("LIMIT_GB = 24.0 ", f"LIMIT_GB = {gb!r} "), ("CHECKED_STEP = 43", f"CHECKED_STEP = {step}"),
           ("LONGEST = 1510 ", f"LONGEST = {2 * max(map(len, rows))} "))
    (s.w / "kbl_layers.json").write_text(json.dumps(table))
    return s


@pytest.fixture(scope="module")
def full(tmp_path_factory, tiny, fitted):
    """All three gradient checks and all four draws for real, one draw's clock too low the first time."""
    s = Sandbox(tmp_path_factory.mktemp("full"), tiny, like=fitted)
    s.code = s.run(slow=["F-1"])
    return s


def test_the_whole_run(full):
    assert full.code == 0, full.out[-4000:] + "".join(p.read_text()[-1500:] for p in (full.w / "draws").glob("*.log"))
    started = (full.w / "draws" / "draws-started.txt").read_text().split()
    assert started == [*red.ORDER, "F-1"] and "draws: DONE" in full.summary
    assert (full.w / "draws" / "gates-started.txt").read_text().split() == list(red.GATES)
    d = full.verdict
    assert {a: x["verdict"] for a, x in d["gradients"].items()} == dict.fromkeys(red.ARMS, "PASS"), d["gradients"]
    assert all(x["same_bytes"] == x["expected"] == 4 * 2 * LAYERS + 4 * LAYERS for x in d["gradients"].values()), d["gradients"]
    assert d["void"] == {}, d["void"]                      # every draw kept what the table says, micro-batch by micro-batch, and ran as many products
    assert list(d["repeated"]) == ["F-1"] and list(d["reading"]) == ["F"] and d["verdict"].endswith("THE GOAL STAYS NOT MET") and d["verdict"] in full.summary and d["host"]["cpu"] == "A CPU @ 5 GHz"


def test_what_the_draws_say(full):
    def record(tag):
        return json.loads((full.w / "draws" / f"{tag}.json").read_text())["arm_hook"]["record"]
    f, d, table = record("F-1"), record("D-1"), json.loads((full.w / "kbl_layers.json").read_text())
    assert len({n for _, n in f["kept_by_micro_batch"]}) >= 3 and len(f["kept_by_micro_batch"]) == STEPS * ACCUM and d["kept_by_micro_batch"] == []
    later = [(n, sum(p <= x for x in table["F"]["later"])) for p, n in f["kept_by_micro_batch"]]        # kept, and what a later micro-batch of that length keeps
    assert all(a >= b for a, b in later[::ACCUM]) and any(a > b for a, b in later[::ACCUM]) and all(a == b for i, (a, b) in enumerate(later) if i % ACCUM)
    gate = json.loads((full.w / "draws" / "gate-F.json").read_text())
    p, n = gate["kept_by_micro_batch"][0]
    assert n > sum(p <= x for x in table["F"]["later"]) and gate["first_step"] == f["first_step"] == d["first_step"]
    assert f["longest_micro_batch"]["kept"][0][0] == f["longest_micro_batch"]["slots"] and len(f["longest_micro_batch"]["kept"]) == 2 and "rebuild_cost" not in f
    held = {"reserved_bytes": 5 * 10 ** 9, "segments": 70, "split_and_unused_bytes": 10 ** 8}
    assert f["allocator_after_each_step"] == d["allocator_after_each_step"] == [held] * (STEPS + 1)


def test_nothing_is_installed_or_fetched_before_the_box_is_accepted(full):
    order = [next(i for i, line in enumerate(full.calls.splitlines()) if what in line) for what in
             ("kbl_box.py check", "kbl_box.py door", "card_clock_timed.py burn", "-m venv", "-r requirements.txt", "--no-deps triton==3.7.1", "tripwire", "fetch", "kbl_box.py tokens",
              "arm gate-D", "after gate-F", "arm D-1", "kbl_reduce.py score")]
    assert order == sorted(order)


def test_out_of_memory_ends_that_arm_and_not_the_run(tmp_path, tiny, full):
    s = Sandbox(tmp_path, tiny, like=full)
    s.edit("kbl_run.sh", ('clock_log "draws/gpuclk-$tag.txt" &', f'cp {full.w}/draws/gpuclk-$tag.txt draws/ & true &'))
    assert s.run(replay=full.w / "draws", oom=["F-1"]) == 0, s.out[-3000:]
    assert (s.w / "draws" / "draws-started.txt").read_text().split() == [t for t in red.ORDER if t != "F-2"]
    d = s.verdict
    assert list(d["did_not_fit"]) == ["F-1"] and d["reading"]["F"]["says"] == "IT DOES NOT FIT" and set(d["void"]) == {"F-1", "F-2"}, d


def test_a_check_that_dies_ends_the_run_or_only_its_arm(tmp_path, tiny, full):
    s = Sandbox(tmp_path / "d", tiny, like=full)
    assert s.run(replay=full.w / "draws", dies=["gate-D-again"]) == 0 and "draws: STOP" in s.summary and "arm D-1" not in s.calls
    s = Sandbox(tmp_path / "k", tiny, like=full)
    s.edit("kbl_run.sh", ('clock_log "draws/gpuclk-$tag.txt" &', f'cp {full.w}/draws/gpuclk-$tag.txt draws/ & true &'))
    assert s.run(replay=full.w / "draws", dies=["gate-F"]) == 0
    assert (s.w / "draws" / "draws-started.txt").read_text().split() == ["D-1", "D-2"] and s.verdict["verdict"].startswith("READ ON F: NOT READ")


def test_the_deadline_cuts_the_draws_and_what_ran_is_scored(tmp_path, tiny, full):
    s = Sandbox(tmp_path, tiny, like=full)
    assert s.run(replay=full.w / "draws", env={"TC1_DEADLINE_EPOCH": str(int(time.time()) + 400)}) == 12
    assert "CUT" in s.summary and s.verdict["reading"]["F"]["says"].startswith("NOT READ") and "arm gate-D" not in s.calls


@pytest.mark.parametrize("code,why,env,case", [
    (78, "E4B_SHA", {"E4B_SHA": "0" * 40}, {}), (78, "GNF4_SHA", {"GNF4_SHA": "0" * 40}, {}), (78, "KBL_KEEP", {"KBL_KEEP": "F"}, {}),
    (78, "E4B_MOE_KEEP_LAYERS", {"E4B_MOE_KEEP_LAYERS": "48"}, {}), (78, "no deadline", {"TC1_DEADLINE_EPOCH": ""}, {}), (13, "free disk", {}, {"disk": 80}),
    (18, "Mops", {}, {"mops": 9.0}), (18, "burn", {}, {"burn": 2600}), (18, "outside 580", {"CARD_SAYS": "NVIDIA GeForce RTX 5090, 32607, 615.10"}, {}),
    (18, "is not an RTX 5090", {"CARD_SAYS": "NVIDIA GeForce RTX 4090, 24564, 595.99"}, {})])
def test_a_box_that_is_refused_costs_no_install(tmp_path, code, why, env, case):
    s = Sandbox(tmp_path)
    assert s.run(env=env, **case) == code and why in s.summary, s.out[-2000:]
    assert "pip" not in s.calls and "fetch" not in s.calls


@pytest.mark.parametrize("name", ["tc1_trainer_arm.py", "kml_reduce.py", "kml_hook.py", "kml_box.py", "kml_grad_gate.py"])
def test_a_changed_file_is_refused(tmp_path, name):
    s = Sandbox(tmp_path)
    (s.w / name).write_text((s.w / name).read_text() + "\n")
    assert s.run() == 78 and f"{name} is " in s.summary and "pip" not in s.calls


@pytest.mark.parametrize("code,why,case", [(9, "install rc=1", {"pip": True}), (9, "was installed from 000", {"commit": True}), (15, "the model's fetch ended with 75", {"model": True})])
def test_an_install_or_a_download_that_fails_ends_the_run(tmp_path, tiny, fitted, code, why, case):
    s = Sandbox(tmp_path, tiny, like=fitted)
    assert s.run(**case) == code and why in s.summary, s.out[-2000:]
    assert "kbl_box.py arm" not in s.calls


def test_a_package_with_another_table_is_refused_before_the_model_is_fetched(tmp_path, tiny, fitted):
    s = Sandbox(tmp_path, tiny, like=fitted)
    table = json.loads((s.w / "kbl_layers.json").read_text())
    table["F"]["first"][0] -= 2
    (s.w / "kbl_layers.json").write_text(json.dumps(table))
    assert s.run() == 9 and "other numbers of layers by length" in s.summary and "fetch" not in s.calls


def test_a_stopped_run_says_so(tmp_path):
    s = Sandbox(tmp_path)
    p = subprocess.Popen(["bash", "kbl_run.sh"], cwd=s.w, env=s.env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    while not (s.w / "summary.txt").exists() or "check rc=0" not in (s.w / "summary.txt").read_text():
        assert p.poll() is None, (s.w / "summary.txt").read_text()
        time.sleep(0.05)
    p.send_signal(signal.SIGTERM)
    assert p.wait(60) == 130 and (s.w / "TC1_EXIT_CODE.n0").read_text() == "130\n" and (s.w / "TP_DONE.n0").exists()


# -- the parts that a whole run does not reach ---------------------------------------------------------------------------------------------------
def test_the_driver_would_stage_these_files():
    names = box.stage(ROOT).split()
    assert sorted(Path(n).name for n in names) == sorted(Path(f).name for f in box.FILES if f not in box.BY_THE_DRIVER)
    assert len({Path(f).name for f in box.FILES}) == len(box.FILES) and all(f in box.FILES for f in kmlbox.box.FILES if not f.endswith(("kml_run.sh", "KML-PREREG.md")))


def test_lane_kml_s_files_are_the_ones_it_registered():
    pinned = {f: sha for f, sha in box.FILES.items() if f.startswith("bench/kml/")}
    assert len(pinned) == 4 and all(hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == sha for f, sha in pinned.items())


def test_the_requirements_name_every_pin():
    lines = box.kml.requirements()
    assert f"torch=={red.TORCH}" in lines and [x.rsplit("@", 1)[1] for x in lines if "git+" in x] == [red.E4B_SHA, red.GNF4_SHA]


def test_the_training_process_gets_this_lane_s_hooks_and_nothing_else_changes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "draws").mkdir()
    (tmp_path / "draws" / "box.json").write_text('{"physical_cores": 8}')
    for f in ("kbl_hook.py", "kml_hook.py"):
        shutil.copy(ROOT / "bench" / f[:3] / f, tmp_path)
    kmlbox.box.sha256                                      # lane KML's helper, untouched
    for tag, arm in (("D-1", None), ("F-2", "F"), ("F-1", "F")):
        argv, env = box.kml.draw(tag, "/w")
        theirs, before = kmlbox.box.draw("D-1", "/w")
        assert env["TC1_ARM_HOOK"] == "kbl_hook:make" and env.get("KBL_KEEP") == arm and env.get("NF4_QLORA_COMPACT_DELTA") == (arm and "1")
        assert env["TC1_ARM_HOOK_SHA256"] == hashlib.sha256((tmp_path / "kbl_hook.py").read_bytes()).hexdigest()
        swap = {"qwen3kml": "qwen3kbl", "bench/kml/KML-PREREG.md": f"bench/kbl/{red.PLAN}", "D-1": tag}
        assert argv == [swap.get(x, x) for x in theirs]
        assert {k for k in env if env[k] != before.get(k)} <= {"TC1_ARM_HOOK", "TC1_ARM_HOOK_SHA256", "KML_WHERE", "KBL_KEEP", "NF4_QLORA_COMPACT_DELTA"}
    argv, env = box.kml.gate("gate-F", "/w")
    assert env["TC1_ARM_HOOK"] == "kbl_hook:gate" and env["KBL_KEEP"] == "F" and argv[argv.index("--tag") + 1] == "gate-F" and env["E4B_TRAIN_DETERMINISTIC"] == "1"


def test_the_table_is_the_package_s():
    """Computed from this checkout. When the package's price moves on after the run, the registered table stays: the box installed the pinned one."""
    pytest.importorskip("transformers")
    s = subprocess.run([sys.executable, str(KBL / "kbl_layers.py"), str(ROOT / "tests" / "fixtures" / "topology_controls" / "qwen3-30b-a3b")], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(ROOT)}, cwd=ROOT)
    assert s.returncode == 0, s.stderr[-2000:]
    assert json.loads(s.stdout) == red.TABLE
