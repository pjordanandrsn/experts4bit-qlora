# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Kit KBH's box side, rehearsed on a CPU before a card is rented: bench/kbh/kbh_run.sh itself, in lane KBL's sandbox (tests/test_kbl_box.py and, below it,
tests/test_kml_box.py say what is real there and what stands in), through its exits.

Real here beside that: every arm's own part, Python's collector and what the hook writes of it, the threads' counts and, on Linux, the binding to a group of
cores. The code switches stand in: each counts its calls by level, as the packages do, and changes nothing. The backward has no thread of its own on a CPU.
On a Mac, which binds no process, a file stands in for the mask.

This file is also the sandbox's python: ``python test_kbh_box.py --box-python <arguments>``."""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KBH, HERE = ROOT / "bench" / "kbh", Path(__file__).resolve()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(Path(path).parent))
    return mod


if "--box-python" in sys.argv:                             # the module below asks by its own name whether it is the sandbox's python
    import unittest.mock
    with unittest.mock.patch.dict(sys.modules, {"pytest": unittest.mock.MagicMock()}):
        kblbox = _load("kbh_kbl_box_tests", ROOT / "tests" / "test_kbl_box.py")
else:
    kblbox = _load("kbh_kbl_box_tests", ROOT / "tests" / "test_kbl_box.py")
kmlbox = kblbox.kmlbox
LAYERS, STEPS, ACCUM = kmlbox.LAYERS, kmlbox.STEPS, kmlbox.ACCUM
LINUX = hasattr(os, "sched_getaffinity")

# -- the switches that stand in ----------------------------------------------------------------------------------------------------------------------
STAND_INS = '''
# -- the rehearsal's switches: each counts what it is asked and changes nothing
import functools as _functools
import os as _os

if "ONE_WRITE_STATS" not in globals():
    ONE_WRITE_STATS = {"1": 0, "2": 0}
    _ours = True
else:
    _ours = False
_plain = fused_grouped_lora


@_functools.wraps(_plain)
def fused_grouped_lora(*a, **k):
    from nf4_grouped import ONE_UPLOAD_STATS as uploads
    level = _os.environ.get("NF4_QLORA_ONE_WRITE", "0")
    if _ours and level != "0":
        ONE_WRITE_STATS[level] += 1
    from nf4_grouped import _RINGS as rings
    one = _os.environ.get("GNF4_ONE_UPLOAD") == "1"
    if one:
        uploads["built" if uploads["built"] == uploads["found"] else "found"] += 1
    rings["cuda:0"].staged += 1 if one else 5
    return _plain(*a, **k)
'''
GIT = r'''#!/bin/bash
# the kernels' repository: a folder with its two files of tests, and as many of them on a card as the case says
case "$*" in
  "init "*) mkdir -p "${@: -1}/kernel";;
  *fetch*) echo "$*" >> "$KML_SANDBOX/git.txt";;
  *checkout*) skip=9; other=True; case "$KML_CASE" in *no_card*) skip=3;; *bad_test*) other=False;; esac
    printf 'import pytest\n\n\n@pytest.mark.parametrize("i", range(4))\ndef test_on_a_card_no_sync(i):\n    if i == %s:\n        pytest.skip("no card")\n\n\ndef test_other():\n    assert %s\n' "$skip" "$other" > "$2/kernel/test_one_write.py"
    printf 'def test_on_a_card_it_goes_once():\n    pass\n\n\ndef test_on_a_card():\n    pass\n' > "$2/kernel/test_one_upload.py";;
esac
'''


# -- the sandbox's python ----------------------------------------------------------------------------------------------------------------------------
def _mask(host):
    """A Mac has no mask of CPUs: a file has it."""
    if LINUX:
        return
    f = kmlbox._box() / "mask.txt"
    host.may_use = lambda: set(host.cpulist(f.read_text())) if f.exists() else set(range(16))
    host.allowed = lambda tid: host.shown(host.may_use())
    os.sched_setaffinity = lambda pid, cpus: f.write_text(host.shown(cpus))


def _waits_without_a_card(torch):
    """Both ways of the 8-bit optimizer wait for a card alone. Here they wait for the stand-in one, as often as they would."""
    import bitsandbytes.optim.optimizer as bnb

    from experts4bit_qlora.engines import adamw8bit
    bnb.sync_gpu = lambda t: torch.cuda.synchronize()
    adamw8bit._wait = lambda devices: [torch.cuda.synchronize(d) for d in devices]
    adamw8bit._KERNELS["cuda"] = adamw8bit._KERNELS["cpu"]


def _with_uploads(modules):
    modules[0].ONE_UPLOAD_STATS, modules[0]._RINGS = {"built": 0, "found": 0, "not_served": 0}, {"cuda:0": types.SimpleNamespace(staged=0)}
    sys.modules["_triton_shim"] = types.ModuleType("_triton_shim")
    sys.modules["_triton_shim"].PREBIND_STATS = {"prebound": 0, "triton": 0}
    return modules


def _arm(argv):
    tag, out = argv[argv.index("--tag") + 1], Path(argv[argv.index("--out") + 1])
    replay = os.environ.get("KML_REPLAY")
    if replay and not tag.startswith("gate-") and not kmlbox._says("dies", tag):
        for end in (".json", "_profile.json"):
            shutil.copy(Path(replay) / f"{tag}{end}", out / f"qwen3kbh_e4b_{tag}{end}")
        return 0
    if not (replay and tag.startswith("gate-")):
        kblbox._fused_without_a_card()
    import torch
    torch.cuda.memory_stats = lambda: {"reserved_bytes.all.current": 5 * 10 ** 9, "segment.all.current": 70, "inactive_split_bytes.all.current": 10 ** 8}
    import kbh_host
    import tc1_arm
    _mask(kbh_host)
    _waits_without_a_card(torch)
    tc1_arm.cuda_sync = lambda: torch.cuda.synchronize()       # told that it runs on a CPU, the arm would make no wait at a step's end
    load = kmlbox._load

    def loaded(name, path):
        mod = load(name, path)
        if name == "tpeak_smoke":
            real = mod._kernel_modules
            mod._kernel_modules = lambda: _with_uploads(real())
        return mod
    kmlbox._load = loaded
    code = kmlbox._arm(argv)
    made = out / f"qwen3kbh_e4b_{tag}.json"
    if made.exists():                                      # a CPU's peak is 0: here is the stand-in card's
        doc = json.loads(made.read_text())
        made.write_text(json.dumps({**doc, "peak_vram_gb": round(max(e["peak_allocated"] for e in doc["arm_hook"]["record"]["edges"]) / 1e9, 3)}))
    return code


def _box_python(argv):
    bare = argv[1:] if argv[0] == "-u" else argv
    name = Path(bare[0]).name
    sandbox, says = kmlbox._box(), kmlbox._says
    if bare[:2] == ["-m", "pytest"]:
        return subprocess.run([sys.executable, *bare]).returncode
    if name not in ("kbh_box.py", "kbh_reduce.py", "tc1_trainer_arm.py"):
        code = kmlbox._box_python(argv)
        if bare[:3] == ["-m", "pip", "install"] and "-r" in bare and not code and not says("no_switch"):
            with open(sandbox / "site" / "nf4_qlora.py", "a") as f:
                f.write(STAND_INS)
        return code
    with open(sandbox / "calls.txt", "a") as f:
        f.write(" ".join(argv) + "\n")
    sys.path[:0] = [os.getcwd(), str(sandbox / "site"), str(ROOT)]
    real = sys.executable
    sys.executable = str(sandbox / "bin" / "python3")
    if name == "tc1_trainer_arm.py":
        return _arm(bare)
    if name == "kbh_reduce.py":
        sys.argv = bare
        import runpy
        runpy.run_path(bare[0], run_name="__main__")
        return 0
    box = _load("kbh_box", Path(bare[0]).resolve())
    _mask(box.host)
    door = box.kml.door
    box.kml.door = lambda: door(sandbox, str(sandbox))
    box.kml.shutil = types.SimpleNamespace(copy=shutil.copy, disk_usage=lambda p: types.SimpleNamespace(free=(says("disk") or 300) * 10 ** 9))
    import host_facts
    host_facts.cpu_loop_mops = lambda: says("mops") or 16.5
    if bare[1] == "arm" and not LINUX:
        (sandbox / "mask.txt").unlink(missing_ok=True)
    if bare[1] == "card-tests":
        sys.executable = real
    if bare[1] == "tripwire":
        import torch
        kmlbox._cuda(torch)
        smoke = kmlbox._load("tpeak_smoke", ROOT / "tests" / "test_tpeak_census_smoke.py")
        sys.modules["nf4_grouped"], sys.modules["nf4_route"] = _with_uploads(smoke._kernel_modules())
        kblbox._fused_without_a_card()
        _waits_without_a_card(torch)
        box.kbl.config = lambda: str(sandbox / "tiny")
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
red, box = _load("kbh_reduce", KBH / "kbh_reduce.py"), _load("kbh_box", KBH / "kbh_box.py")
tiny, fitted = kblbox.tiny, kblbox.fitted                  # lane KBL's fixtures: the model, and a limit under which the lengths keep 0 to 3 of its layers


class Sandbox(kblbox.Sandbox):
    def __init__(self, at, tiny=None, like=None, groups=True):
        super().__init__(at, tiny, like if like and like.w.joinpath("kbl_reduce.py").exists() else None)
        for f in ("kbl_box.py", "kbl_hook.py"):
            assert (self.w / f).exists()
        for f in box.FILES:
            if f.startswith("bench/kbh/"):
                shutil.copy(ROOT / f, self.w)
        for tool, text in {"python3": f'#!/bin/sh\nexec "{sys.executable}" "{HERE}" --box-python "$@"\n', "git": GIT,
                           "nvidia-smi": kmlbox.SMI.replace('case "$1" in\n', 'case "$1" in\n  *pci.bus_id*) echo 00000000:82:00.0;;\n')}.items():
            (at / "bin" / tool).write_text(text)
        self.edit("kbh_run.sh", ("/root/", f"{at}/root/"))
        (self.w / "kbh_pair.py").write_text("def test_on_a_card_both():\n    pass\n")      # it needs the kernels' repository: test_the_pair runs it there
        self.edit("kbh_reduce.py", ("FIRST, BLOCK, SEED = 10, 2, 2387", "FIRST, BLOCK, SEED = 2, 1, 2387"))
        # this kit's arms train with the 8-bit optimizer itself, which lane KBL's sandbox replaces
        self.edit("kbl_box.py", ('kml.recipe = lambda: ["adamw_torch" if x == "adamw_8bit" else x for x in real()]', "kml.recipe = real"))
        self.pin()
        if groups:
            self.cores()

    def pin(self):
        """The digests of lane KBL's files as this sandbox has them."""
        for f, sha in box.FILES.items():
            if f.startswith("bench/kbl/"):
                self.edit("kbh_box.py", (sha, hashlib.sha256((self.w / Path(f).name).read_bytes()).hexdigest()))

    def cores(self):
        """One NUMA node; the CPUs of this machine in two groups, or in one when they are few."""
        cpus = sorted(os.sched_getaffinity(0)) if LINUX else list(range(16))
        half = len(cpus) // 2 if len(cpus) >= 8 else len(cpus)
        base = self.at / "sys/devices/system"
        (base / "node/node0").mkdir(parents=True)
        (base / "node/node0/cpulist").write_text(box.host.shown(cpus))
        for i, c in enumerate(cpus):
            d = base / f"cpu/cpu{c}/cache/index3"
            d.mkdir(parents=True)
            (d / "level").write_text("3\n")
            (d / "shared_cpu_list").write_text(box.host.shown(cpus[:half] if i < half else cpus[half:]))

    def run(self, replay=None, env=None, **case):
        env = self.env(KML_CASE=json.dumps(case), **({"KML_REPLAY": str(replay)} if replay else {}), **(env or {}))
        p = subprocess.run(["bash", "kbh_run.sh"], cwd=self.w, env=env, capture_output=True, text=True, timeout=1500)
        self.out, self.summary = p.stdout + p.stderr, (self.w / "summary.txt").read_text()
        assert (self.w / "TC1_EXIT_CODE.n0").read_text().strip() == str(p.returncode), self.out[-2000:]
        assert (self.w / "TP_DONE.n0").exists() and (self.w / "TC1_SUCCESS.n0").exists() == (p.returncode == 0)
        assert not (self.at / "root" / "kml-work").exists()
        return p.returncode

    def env(self, **more):
        return {**super().env(**more), "E4B_SHA": more.get("E4B_SHA", red.E4B_SHA), "GNF4_SHA": more.get("GNF4_SHA", red.GNF4_SHA)}

    @property
    def verdict(self):
        return json.loads((self.w / "draws" / "kbh_look.json").read_text())

    @property
    def gated(self):
        return (self.w / "draws" / "gates-started.txt").read_text().split()


def _same_clocks(s, full):
    s.edit("kbh_run.sh", ('clock_log "draws/gpuclk-$tag.txt" &', f'cp {full.w}/draws/gpuclk-$tag.txt draws/ & true &'))
    return s


@pytest.fixture(scope="module")
def full(tmp_path_factory, tiny, fitted):
    """Every gradient check and every draw for real."""
    if len(os.sched_getaffinity(0) if LINUX else range(16)) < box.host.MIN_CORES:
        pytest.skip("fewer than four CPUs")
    s = Sandbox(tmp_path_factory.mktemp("full"), tiny, like=fitted)
    s.code = s.run()
    return s


def _record(s, tag):
    return json.loads((s.w / "draws" / f"{tag}.json").read_text())["arm_hook"]["record"]


def test_the_whole_run(full):
    assert full.code == 0, full.out[-4000:] + "".join(p.read_text()[-1500:] for p in (full.w / "draws").glob("*.log"))
    assert full.gated == list(red.GATES) and full.started == list(red.ORDER) and "draws: DONE" in full.summary, full.told()
    d = full.verdict
    assert {a: x["verdict"] for a, x in d["gradients"].items()} == dict.fromkeys(("F", "kernel", "package", "A"), "PASS"), d["gradients"]
    assert d["void"] == {} == d["repeated"], (d["void"], d["repeated"])
    assert len({x["gradients_sha256"] for x in d["gradients"].values()}) == 1 and {x["zero_signs"] for x in d["gradients"].values()} == {0}
    assert set(d["draws"]) == set(red.ORDER) and set(d["edits"]) == set(red.FACTORS) and all(x["orders"] == 6 for x in d["edits"].values()), d
    assert "CARD TESTS 8 passed" in full.summary and "7 of them on a card" in full.summary and red.GNF4_SHA in (full.at / "git.txt").read_text() and "LOOK F " in full.summary


def test_each_arm_did_its_own_part(full):
    look = {t: _record(full, t)["look"] for t in red.ORDER}
    chosen = json.loads((full.w / "draws" / "arm-A.json").read_text())["parts"]
    group = json.loads((full.w / "draws" / "box.json").read_text())["complex"]
    own = {t: list(red.parts(t, {"parts": chosen})) for t in red.ORDER}
    for t, k in look.items():
        edges = k["collections"]["edges"]
        assert k["parts"] == own[t] and all(e["on"] for e in edges) and all((e["frozen"] > 10 ** 4) == ("freeze" in own[t]) for e in edges)
        assert {m["main"] for m in k["host"]["masks"]} == {group["cpus" if "bound" in own[t] else "allowed"]}
        start = json.loads((full.w / "draws" / f"start-{t}.json").read_text())
        assert start["cpus"] == group["cpus" if "bound" in own[t] else "allowed"] and start["single_thread_mops"] == 16.5 and start["memory"] == ("one node" if "bound" in own[t] else "as it was")
        assert len(k["allocated"]) == len(k["host"]["drain_ms"]) == STEPS + 1 and [x["after_step"] for x in k["objects"]] == [0, 10]
        assert all(x["tracked"] + x["frozen"] > 10 ** 4 and (x["tracked"] < x["frozen"]) == ("freeze" in own[t]) for x in k["objects"]), (t, k["objects"])      # what is set aside is tracked no more
    counts = look["X-1"]["counts"]
    ran = {(w["2"] > 0, u["built"] == u["found"] > 0, o["waits"] == 2, s["1"] == s["kept"]) for w, u, o, s in zip(*(counts[name] for name in red.EDITS)) if s["kept"]}
    assert ran == {(k, k, p, p) for k in (False, True) for p in (False, True)}      # all four ways ran, by the packages' own counts
    # step for step, since a kept layer launches less. The switches are those that the draw recorded: its plan has 12 steps, and the kit's own has 60
    sent = [(a, b, at["one upload"]) for a, b, at in zip(look["X-1"]["uploads"], look["F-1"]["uploads"], look["X-1"]["levels"])]
    assert len(sent) == STEPS and {at for *_, at in sent} == {"0", "1"} and all(a == (b if at == "0" else b / 5) > 0 for a, b, at in sent), sent
    assert set(full.verdict["draws"]["X-1"]["by_way"]) == {"neither", "kernel", "package", "kernel and package"}
    assert {o["waits"] for o in look["F-1"]["counts"]["optimizer"]} == {look["F-1"]["counts"]["optimizer"][0]["tensors"] + 1}
    if group["cpus"] != group["allowed"]:
        assert look["B-1"]["host"]["masks"] != look["F-1"]["host"]["masks"]


def test_the_collector_and_the_threads_are_written_down(full):
    k = _record(full, "F-1")["look"]
    assert sum(s["times"][0] for s in k["collections"]["steps"]) > 0 and all(len(s["ms"]) == 3 for s in k["collections"]["steps"])
    assert all(1 <= x["step"] <= STEPS and x["ms"] > 0 and x["thread"] == "main" for x in k["collections"]["full"])
    if LINUX:
        at = {name: i for i, name in enumerate(k["host"]["process_names"])}
        assert all(p[at["cpu_ms"]] > 1 and p[at["major_faults"]] >= 0 and p[at["read_bytes"]] >= 0 for p in k["host"]["process"]) and all(c["main"] >= 0 for c in k["host"]["cpus"])
        assert len(k["layout"]) == 2 and all(m["starts"]["heap"] and m["starts"]["stack"] and m["starts"]["libtorch"] and m["kb"]["Rss"] > 10 ** 5 for m in k["layout"])
        assert set(k["ran_first_on"]) == {"main", "backward"} and k["layout"][0]["starts"]["heap"] != _record(full, "F-2")["look"]["layout"][0]["starts"]["heap"]
        rows = k["host"]["counts"]["main"]
        assert len(rows) == STEPS and all(r[0] > 10 ** 6 for r in rows) and all(r[5] is not None for r in rows), rows
        assert all(r[0] > 10 ** 6 for r in k["host"]["counts"]["backward"][1:]) and k["host"]["counts"]["backward"][0][0] is None


def test_the_optimizer_s_edit_was_compared_on_every_adapter(full):
    docs = {g: json.loads((full.w / "draws" / f"{g}.json").read_text()) for g in red.GATES}
    assert [g for g, d in docs.items() if d.get("optimizer")] == ["gate-package", "gate-A"]
    o = docs["gate-A"]["optimizer"]
    assert o["different"] == [] and o["tensors"] == docs["gate-A"]["adapters"]["trained"] and 0 < o["of_8_bits"] <= o["tensors"] and red.optimizer_as_named(o) == []
    made = [json.loads((full.w / "draws" / f"{t}.json").read_text())["loop"]["optimizer_class"] for t in red.ORDER]
    assert set(made) == {"experts4bit_qlora.engines.adamw8bit.AdamW8bit"}


def test_the_saved_state_s_edit_was_proven_tensor_by_tensor(full):
    docs = {g: json.loads((full.w / "draws" / f"{g}.json").read_text()) for g in red.GATES}
    assert [g for g, d in docs.items() if "placed" in d] == ["gate-package", "gate-A"]
    p = docs["gate-A"]["placed"]
    assert p["passes"] == docs["gate-A"]["counts"]["saved state"]["1"] == sum(n for _, n in docs["gate-A"]["kept_by_micro_batch"]) > 0
    assert p["named"] == p["again"] > 0 and p["other"] == 0 and all(a == b > 0 for a, b in p["places"].values()) and set(p["places"]) == set(p["ways"]) <= set(red.PLACES), p
    assert docs["gate-F"]["counts"]["saved state"]["1"] == 0 < docs["gate-F"]["counts"]["saved state"]["kept"]


def test_the_guest_comes_last_and_cannot_change_the_look(tmp_path, tiny, full):
    lines = full.summary.splitlines()
    at = {what: next(i for i, x in enumerate(lines) if what in x) for what in ("score rc=0", "the look is written: ", "guest: ")}
    assert list(at.values()) == sorted(at.values()) and at["guest: "] == len(lines) - 1 and "VERDICT 627 NOT RUN" in lines[-1] and "VERDICT 639 NOT RUN" in lines[-1]
    sha = hashlib.sha256((full.w / "draws" / "kbh_look.json").read_bytes()).hexdigest()
    assert f"the look is written: {sha}" in full.summary
    s = _same_clocks(Sandbox(tmp_path, tiny, like=full), full)
    guest = "bench/kbh/gnf4_card_check_two.sh"
    (s.w / Path(guest).name).write_text("echo broken; exit 7\n")
    s.edit("kbh_box.py", (box.FILES[guest], hashlib.sha256(b"echo broken; exit 7\n").hexdigest()))
    assert s.run(replay=full.w / "draws") == 0 and s.summary.splitlines()[-1].endswith("guest: NOT PASSED, no answer")


def test_the_profile_goes_into_its_own_file(full):
    s = _record(full, "P-1")["look"]["samples"]
    lines = (full.w / "draws" / s["file"]).read_text().splitlines()
    assert s["taken"] == sum(int(x.rsplit(" ", 1)[1]) for x in lines) > 10 and s["innermost"] and any("train_plain" in x for x in lines)
    assert "samples" not in _record(full, "F-1")["look"]
    assert " s a step" not in next(x for x in full.summary.splitlines() if "P-1: ok" in x) and " s a step" in next(x for x in full.summary.splitlines() if "F-1: ok" in x)


def test_nothing_is_fetched_before_the_box_and_the_edits_are_accepted(full):
    order = [next(i for i, line in enumerate(full.calls.splitlines()) if what in line) for what in
             ("kbh_box.py check", "kbh_box.py door", "card_clock_timed.py burn", "-m venv", "-r requirements.txt", "--no-deps triton==3.7.1", "tripwire", "card-tests", "fetch", "kbh_box.py tokens",
              "arm gate-F", "after gate-A", "arm F-1", "kbh_reduce.py score")]
    assert order == sorted(order)


def test_edits_with_no_gradient_check_are_not_timed(tmp_path, tiny, full):
    s = _same_clocks(Sandbox(tmp_path, tiny, like=full), full)
    assert s.run(replay=full.w / "draws", dies=["gate-kernel"]) == 0, s.out[-3000:]
    assert s.started == ["F-1", "B-1", "G-1", "F-2", "P-1"] and "edits" not in s.verdict and s.verdict["gradients"]["kernel"]["verdict"] == "NOT RUN"


def test_a_base_that_does_not_repeat_ends_the_run(tmp_path, tiny, full):
    s = Sandbox(tmp_path, tiny, like=full)
    assert s.run(replay=full.w / "draws", dies=["gate-F-again"]) == 0 and "draws: STOP" in s.summary and "arm F-1" not in s.calls


def test_a_machine_without_a_group_of_cores_loses_that_arm_alone(tmp_path, tiny, full):
    s = _same_clocks(Sandbox(tmp_path, tiny, like=full, groups=False), full)
    assert s.run(replay=full.w / "draws") == 0
    assert s.started == [t for t in red.ORDER if t != "B-1"] and '"cpus": null' in s.summary


def test_the_time_that_is_left_decides_what_goes(tmp_path, tiny, full):
    s = _same_clocks(Sandbox(tmp_path, tiny, like=full), full)
    assert s.run(replay=full.w / "draws", env={"TC1_DEADLINE_EPOCH": str(int(time.time()) + 4 * red.DRAW_S + 90)}) == 0
    # time for three of the six after the first: those that decide go before the ones that explain. A replay takes no time, so some of these come later
    assert s.started[:2] == ["F-1", "X-1"] and {"A-1", "F-2"} <= set(s.started) and s.verdict["void"].keys() <= set(red.DROP[:3]), s.started
    s = Sandbox(tmp_path / "x", tiny, like=full)
    assert s.run(replay=full.w / "draws", env={"TC1_DEADLINE_EPOCH": str(int(time.time()) + 300)}) == 12 and "CUT" in s.summary and "guest dropped: " in s.summary.splitlines()[-1]


def test_a_draw_with_a_slow_clock_runs_once_more(tmp_path, tiny, full):
    s = _same_clocks(Sandbox(tmp_path, tiny, like=full), full)
    s.edit("kbh_run.sh", (f'cp {full.w}/draws/gpuclk-$tag.txt draws/ & true &', '{ if [ "$tag" = G-1 ] && [ ! -e slow ]; then : > slow; sed -E "s/^([0-9]+) [0-9]+/\\1 2400/" '
                          f'{full.w}/draws/gpuclk-$tag.txt > draws/gpuclk-$tag.txt; else cp {full.w}/draws/gpuclk-$tag.txt draws/; fi; }} &'))
    assert s.run(replay=full.w / "draws") == 0, s.out[-3000:]
    at = red.ORDER.index("G-1")
    assert s.started == [*red.ORDER[:at + 1], *red.ORDER[at:]], s.started
    first, d = json.loads((s.w / "draws" / "clock-G-1.first.json").read_text()), s.verdict
    assert first["verdict"] == "REFUSE" and (s.w / "draws" / "G-1.first.json").exists() and (s.w / "draws" / "G-1.first.log").exists()
    assert d["void"] == {} and d["repeated"]["G-1"]["clock_mhz"] == 2400 and any(x.startswith("G-1 WAS REPEATED") for x in d["says"]), d["says"]      # the summary's line is cut


@pytest.mark.parametrize("code,why,env,case", [
    (78, "E4B_SHA", {"E4B_SHA": "0" * 40}, {}), (78, "KBL_KEEP", {"KBL_KEEP": "F"}, {}), (78, "KBH_ARM", {"KBH_ARM": "F"}, {}), (78, "NF4_QLORA_ONE_WRITE", {"NF4_QLORA_ONE_WRITE": "2"}, {}),
    (78, "GNF4_ONE_UPLOAD", {"GNF4_ONE_UPLOAD": "1"}, {}), (78, "no deadline", {"TC1_DEADLINE_EPOCH": ""}, {}), (13, "free disk", {}, {"disk": 80}), (18, "15 needed", {}, {"mops": 9.0}),
    (18, "a host of at most 19", {}, {"mops": 19.1}), (18, "burn", {}, {"burn": 2600})])
def test_a_box_that_is_refused_costs_no_install(tmp_path, code, why, env, case):
    s = Sandbox(tmp_path)
    assert s.run(env=env, **case) == code and why in s.summary, s.out[-2000:]
    assert "pip" not in s.calls and "fetch" not in s.calls


@pytest.mark.parametrize("why,case", [("no switch one write", {"no_switch": True}), ("6 of the 7 on a card passed", {"no_card": True}), ("1 failed", {"bad_test": True}), ("was installed from 000", {"commit": True})])
def test_edits_that_are_not_there_or_fail_on_the_card_cost_no_model(tmp_path, tiny, fitted, why, case):
    s = Sandbox(tmp_path, tiny, like=fitted)
    assert s.run(**case) == 9 and why in s.summary, s.summary
    assert "kbh_box.py fetch" not in s.calls


@pytest.mark.parametrize("name", ["kbl_box.py", "kbl_reduce.py", "kbl_hook.py", "kml_box.py", "kml_hook.py", "tc1_trainer_arm.py", "host_facts.py"])
def test_a_changed_file_is_refused(tmp_path, name):
    s = Sandbox(tmp_path)
    (s.w / name).write_text((s.w / name).read_text() + "\n")
    assert s.run() == 78 and f"{name} is " in s.summary and "pip" not in s.calls


# -- the parts that a whole run does not reach ---------------------------------------------------------------------------------------------------------
def test_what_is_staged_and_when_not(monkeypatch):
    names = [Path(f).name for f in box.stage(ROOT).split()]
    assert red.unfinished() == [] and sorted(names) == sorted(Path(f).name for f in box.FILES if f not in box.BY_THE_DRIVER) and len({Path(f).name for f in box.FILES}) == len(box.FILES)
    monkeypatch.setattr(box.red, "EDITS", {**red.EDITS, "another": {**red.EDITS["one write"], "env": None}})
    with pytest.raises(box.Refused, match="no commit yet for another$"):
        box.stage(ROOT)
    monkeypatch.setattr(box.red, "EDITS", red.EDITS)
    monkeypatch.setattr(box.red, "WITHOUT_THE_EDITS", (red.GNF4_SHA,))
    with pytest.raises(box.Refused, match=f"the pin {red.GNF4_SHA[:12]}"):
        box.stage(ROOT)


def test_the_other_lanes_files_are_the_ones_they_registered():
    pinned = {f: sha for f, sha in box.FILES.items() if not f.startswith("bench/kbh/")}
    assert all(sha for sha in pinned.values()) and sum(f.startswith("bench/kbl/") for f in pinned) == 5
    assert {f for f, sha in pinned.items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != sha} == set()


def test_the_requirements_name_every_pin():
    lines = box.kml.requirements()
    assert f"torch=={red.TORCH}" in lines and "pytest" in lines and [x.rsplit("@", 1)[1] for x in lines if "git+" in x] == [red.E4B_SHA, red.GNF4_SHA]


def test_an_arm_differs_from_the_base_in_its_own_part_alone(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(box.red, "EDITS", {name: {**x, "env": x["env"] or f"E_{name}"} for name, x in box.red.EDITS.items()})
    (tmp_path / "draws").mkdir()
    (tmp_path / "draws" / "box.json").write_text(json.dumps({"physical_cores": 63, "complex": {"cpus": "8-15", "cores": 4, "node": 0, "nodes": 1}}))
    (tmp_path / "draws" / "arm-A.json").write_text('{"parts": ["freeze", "bound"]}')
    for f in ("kbh_hook.py", "../kbl/kbl_hook.py", "../kml/kml_hook.py"):
        shutil.copy(KBH / f, tmp_path)
    base_argv, base = box.kml.draw("F-1", "/w")
    assert base["TC1_ARM_HOOK"] == "kbh_hook:make" and base["OMP_NUM_THREADS"] == "63" and base["KBL_KEEP"] == "F" and base["NF4_QLORA_COMPACT_DELTA"] == "1"
    assert base["TC1_ARM_HOOK_SHA256"] == hashlib.sha256((tmp_path / "kbh_hook.py").read_bytes()).hexdigest() and base_argv[base_argv.index("--prereg") + 1] == "bench/kbh/KBH-LOOK.md"
    ways = {x["env"] for x in box.red.EDITS.values()}
    for tag, more in (("F-2", set()), ("G-1", {"KBH_ARM", "KBH_PARTS"}), ("B-1", {"KBH_ARM", "KBH_PARTS", "OMP_NUM_THREADS"}), ("X-1", {"KBH_ARM"}), ("P-1", {"KBH_ARM"}),
                      ("A-1", {"KBH_ARM", "KBH_PARTS", "OMP_NUM_THREADS", *ways})):
        argv, env = box.kml.draw(tag, "/w")
        assert argv == [tag if x == "F-1" else x for x in base_argv] and {k for k in env if env[k] != base.get(k)} == {"KML_WHERE", *more} and set(env) == set(base), tag
    argv, env = box.kml.gate("gate-kernel", "/w")
    assert env["TC1_ARM_HOOK"] == "kbh_hook:gate" and argv[argv.index("--tag") + 1] == "gate-kernel" and env["E4B_TRAIN_DETERMINISTIC"] == "1" and env["OMP_NUM_THREADS"] == "63"
    assert env["NF4_QLORA_ONE_WRITE"] == "2" and env["KBH_ONE_WAIT"] == env["KBH_DIRECT"] == "0" and env["KBH_PARTS"] == ""
    assert box.kml.gate("gate-A", "/w")[1]["KBH_ONE_WAIT"] == "1" and box.kml.gate("gate-A", "/w")[1]["OMP_NUM_THREADS"] == "63"
