# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBR's box side, rehearsed on a CPU before a card is rented: bench/kbr/kbr_run.sh itself, in lane KBL's sandbox (tests/test_kbl_box.py and, below it,
tests/test_kml_box.py say what is real there and what stands in), through its exits.

Real here beside that: the package's setting and all that it switches on, the tensors that a kept layer makes again, the 8-bit optimizer (its update runs on the
CPU), and what the package counts of them. The kernels' three counters stand in: each counts a call as the pinned kernels do on the card they know, by the same
settings, and changes nothing. A CPU launches no kernel, so the launches are counted there too. The kernels' repository, whose card tests run before a draw, is
a folder with as many tests as it has; the kit's own test beside them runs against the pinned kernels in ``test_the_kits_own_card_test``.

This file is also the sandbox's python: ``python test_kbr_box.py --box-python <arguments>``."""
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KBR, HERE = ROOT / "bench" / "kbr", Path(__file__).resolve()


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
        kblbox = _load("kbr_kbl_box_tests", ROOT / "tests" / "test_kbl_box.py")
else:
    kblbox = _load("kbr_kbl_box_tests", ROOT / "tests" / "test_kbl_box.py")
kmlbox = kblbox.kmlbox
LAYERS, STEPS, ACCUM = kmlbox.LAYERS, kmlbox.STEPS, kmlbox.ACCUM

# -- the kernels' counters that stand in ---------------------------------------------------------------------------------------------------------------
COUNTERS = '''
# -- the rehearsal's counters: by the settings that the pinned kernels read, on a card that their defaults know
import functools as _functools
import os as _os

ONE_WRITE_STATS, _ONE_WRITE_AUTO = {"1": 0, "2": 0, "auto": 0}, "2"
_plain = fused_grouped_lora


@_functools.wraps(_plain)
def fused_grouped_lora(*a, **k):
    from nf4_grouped import ONE_UPLOAD_STATS as uploads
    asked = _os.environ.get("NF4_QLORA_ONE_WRITE", "auto")
    level = _ONE_WRITE_AUTO if asked == "auto" else asked
    if _compact_delta_enabled() and level != "0":
        ONE_WRITE_STATS[level] += 1
        ONE_WRITE_STATS["auto"] += asked == "auto"
    asked = _os.environ.get("GNF4_ONE_UPLOAD", "auto")
    if asked != "0":
        uploads["built" if uploads["built"] == uploads["found"] else "found"] += 1
        uploads["auto"] += asked == "auto"
    import _triton_shim
    from experts4bit_qlora.engines import triton_prebind
    _triton_shim.PREBIND_STATS["prebound"] += 1
    triton_prebind.PREBIND_STATS["prebound"] += 1
    return _plain(*a, **k)
'''


GIT = r'''#!/bin/bash
# the kernels' repository: a folder with its two files of tests, and as many of them on a card as the case says
case "$*" in
  "init "*) mkdir -p "${@: -1}/kernel";;
  *fetch*) echo "$*" >> "$KML_SANDBOX/git.txt"; case "$KML_CASE" in *no_kernels*) exit 128;; esac;;
  *checkout*) skip=9; other=True; case "$KML_CASE" in *no_card*) skip=3;; *bad_test*) other=False;; esac
    printf 'import pytest\n\n\n@pytest.mark.parametrize("i", range(4))\ndef test_on_a_card_no_sync(i):\n    if i == %s:\n        pytest.skip("no card")\n\n\ndef test_other():\n    assert %s\n' "$skip" "$other" > "$2/kernel/test_one_write.py"
    printf 'import pytest\n\n\ndef test_on_a_card_it_goes_once():\n    pass\n\n\n@pytest.mark.parametrize("i", range(3))\ndef test_on_a_card(i):\n    pass\n\n\ndef test_on_an_rtx_5090():\n    pass\n' > "$2/kernel/test_one_upload.py";;
esac
'''


def _counting(modules):
    """The stand-in kernels, with the counter of the uploads that a backward finds, and the module that binds the kernels' launches."""
    nf4 = modules[0]
    nf4.ONE_UPLOAD_STATS, nf4._ONE_UPLOAD_AUTO = {"built": 0, "found": 0, "not_served": 0, "backward": 0, "auto": 0}, not kmlbox._says("no_default")
    nf4._is_rtx_5090 = lambda device: True
    plain = nf4.dgrad_4bit_grouped

    def dgrad_4bit_grouped(*a, **k):
        nf4.ONE_UPLOAD_STATS["backward"] += os.environ.get("GNF4_ONE_UPLOAD", "auto") != "0"
        return plain(*a, **k)
    nf4.dgrad_4bit_grouped = dgrad_4bit_grouped
    shim = sys.modules["_triton_shim"] = types.ModuleType("_triton_shim")
    shim.PREBIND_STATS, shim.PREBIND_TRITON, shim._triton_version = {"prebound": 0, "triton": 0}, ((3, 7),), lambda: (3, 7)
    return modules


class Tokenizer(kmlbox.Tokenizer):
    """Lane KBL's lengths, and one micro-batch of two rows of one length, as the pinned rows have one: nothing is padded there."""
    def __call__(self, text, **k):
        ids = super().__call__(text).input_ids
        return types.SimpleNamespace(input_ids=(ids * 8)[:41] if "Say 15." in text else ids)


kmlbox.Tokenizer = Tokenizer


# -- the sandbox's python ------------------------------------------------------------------------------------------------------------------------------
def _an_optimizer_without_a_card(torch):
    """Both ways of the 8-bit optimizer wait for a card alone, and the direct one calls a card's update."""
    import bitsandbytes.optim.optimizer as bnb

    from experts4bit_qlora.engines import adamw8bit
    bnb.sync_gpu = lambda t: torch.cuda.synchronize()
    adamw8bit._wait = lambda devices: [torch.cuda.synchronize(d) for d in devices]
    adamw8bit._KERNELS["cuda"] = adamw8bit._KERNELS["cpu"]


def _arm(argv):
    tag, out = argv[argv.index("--tag") + 1], Path(argv[argv.index("--out") + 1])
    replay = os.environ.get("KML_REPLAY")
    if replay and not tag.startswith("gate-") and not kmlbox._says("oom", tag) and not kmlbox._says("dies", tag):
        for end in (".json", "_profile.json"):
            shutil.copy(Path(replay) / f"{tag}{end}", out / f"qwen3kbr_e4b_{tag}{end}")
        return 0
    if not (replay and tag.startswith("gate-")):
        kblbox._fused_without_a_card()
    import torch
    torch.cuda.memory_stats = lambda: {"reserved_bytes.all.current": 5 * 10 ** 9, "segment.all.current": 70, "inactive_split_bytes.all.current": 10 ** 8}
    import tc1_arm
    _an_optimizer_without_a_card(torch)
    tc1_arm.cuda_sync = lambda: torch.cuda.synchronize()       # told that it runs on a CPU, the arm would make no wait at a step's end
    load = kmlbox._load

    def loaded(name, path):
        mod = load(name, path)
        if name == "tpeak_smoke":
            real = mod._kernel_modules
            mod._kernel_modules = lambda: _counting(real())
        return mod
    kmlbox._load = loaded
    if kmlbox._says("sets"):                               # what a package that sets a variable while it is imported would do
        os.environ[kmlbox._says("sets")] = "1"
    code = kmlbox._arm(argv)
    made = out / f"qwen3kbr_e4b_{tag}.json"
    if made.exists() and not tag.startswith("gate-"):      # a CPU's peak is 0: here is the stand-in card's, as the arm would have read it
        doc = json.loads(made.read_text())
        if doc.get("status") == "ok":
            made.write_text(json.dumps({**doc, "peak_vram_gb": round(doc["arm_hook"]["record"]["edges"][-1]["peak_allocated"] / 1e9, 3)}))
    return code


def _box_python(argv):
    bare = argv[1:] if argv[0] == "-u" else argv
    name = Path(bare[0]).name
    sandbox, says, real = kmlbox._box(), kmlbox._says, sys.executable
    if name not in ("kbr_box.py", "kbr_reduce.py", "tc1_trainer_arm.py"):
        code = kmlbox._box_python(argv)
        if bare[:3] == ["-m", "pip", "install"] and "-r" in bare and not code:
            with open(sandbox / "site" / "nf4_qlora.py", "a") as f:
                f.write(COUNTERS)
        return code
    with open(sandbox / "calls.txt", "a") as f:
        f.write(" ".join(argv) + "\n")
    sys.path[:0] = [os.getcwd(), str(sandbox / "site"), str(ROOT)]
    sys.executable = str(sandbox / "bin" / "python3")
    if name == "tc1_trainer_arm.py":
        return _arm(bare)
    if name == "kbr_reduce.py":
        sys.argv = bare
        import runpy
        runpy.run_path(bare[0], run_name="__main__")
        return 0
    box = _load("kbr_box", Path(bare[0]).resolve())
    box._before["door"].__defaults__ = (sandbox, str(sandbox))
    box.kml.shutil = types.SimpleNamespace(copy=shutil.copy, disk_usage=lambda p: types.SimpleNamespace(free=(says("disk") or 300) * 10 ** 9))
    import host_facts
    host_facts.cpu_loop_mops = lambda: says("mops") or 16.5
    if bare[1] == "card-tests":
        sys.executable = real                              # the tests themselves are real ones, of a stand-in repository
    if bare[1] == "tripwire":
        import torch
        kmlbox._cuda(torch)
        smoke = kmlbox._load("tpeak_smoke", ROOT / "tests" / "test_tpeak_census_smoke.py")
        sys.modules["nf4_grouped"], sys.modules["nf4_route"] = _counting(smoke._kernel_modules())
        kblbox._fused_without_a_card()
        _an_optimizer_without_a_card(torch)
        from experts4bit_qlora.engines import triton_prebind
        triton_prebind._triton_version = lambda: (3, 7)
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
red, box = _load("kbr_reduce", KBR / "kbr_reduce.py"), _load("kbr_box", KBR / "kbr_box.py")
#: with grouped key heads, as the real model has them: without, nothing is copied for them and no kept layer makes its keys and values again
kblbox.kmlbox.CONFIG = {**kblbox.kmlbox.CONFIG, "num_attention_heads": 4}
tiny, limits = kblbox.tiny, kblbox.fitted                  # lane KBL's fixtures: the model, and a limit under which the lengths keep 0 to 3 of its layers
#: the tiny model's adapters: the experts' two pairs a layer are large enough for 8-bit state, the attention's four pairs a layer are not
LARGE, SMALL = 4 * LAYERS, 8 * LAYERS


@pytest.fixture(scope="module")
def fitted(limits, tiny, tmp_path_factory):
    """Lane KBL's fitted sandbox, told the digest of this file's rows. No micro-batch has another size by them."""
    s = Sandbox(tmp_path_factory.mktemp("alike"), tiny, limits)
    assert s.run() == 29, s.summary
    pinned = re.search(re.escape(repr(limits.text_sha())) + r", '([0-9a-f]{64})'", (limits.w / "kbl_reduce.py").read_text())[1]
    limits.edit("kbl_reduce.py", (pinned, json.loads((s.w / "tokens.json").read_text())["sha256"]))
    return limits


class Sandbox(kblbox.Sandbox):
    def __init__(self, at, tiny=None, like=None, decided=True):
        super().__init__(at, tiny, like if like and like.w.joinpath("kbl_reduce.py").exists() else None)
        for f in box.FILES:
            if f.startswith("bench/kbr/"):
                shutil.copy(ROOT / f, self.w)
        (at / "bin" / "python3").write_text(f'#!/bin/sh\nexec "{sys.executable}" "{HERE}" --box-python "$@"\n')
        (at / "bin" / "git").write_text(GIT)
        (self.w / "kbr_pair.py").write_text("def test_on_a_card_as_installed():\n    pass\n")      # it needs the kernels themselves
        self.edit("kbr_run.sh", ("/root/", f"{at}/root/"))
        self.edit("kbr_reduce.py", ("PYTHON = (3, 11) ", f"PYTHON = {tuple(sys.version_info[:2])} "),
                  ('"optimizer": {"direct": TENSORS, "bitsandbytes": 0}', f'"optimizer": {{"direct": {LARGE}, "bitsandbytes": {SMALL}}}'))
        if decided:
            self.edit("kbr_reduce.py", (f"OPEN = {json.dumps(list(red.OPEN)).replace('[', '(').replace(']', ')')}", "OPEN = ()")) if red.OPEN else None
        # this lane trains with the 8-bit optimizer itself, which lane KBL's sandbox replaces
        self.edit("kbl_box.py", ('kml.recipe = lambda: ["adamw_torch" if x == "adamw_8bit" else x for x in real()]', "kml.recipe = real"))
        for f, sha in box.FILES.items():                   # the digests of lane KBL's files as this sandbox has them
            if f.startswith("bench/kbl/"):
                self.edit("kbr_box.py", (sha, hashlib.sha256((self.w / Path(f).name).read_bytes()).hexdigest()))

    def run(self, replay=None, env=None, **case):
        env = self.env(KML_CASE=json.dumps(case), **({"KML_REPLAY": str(replay)} if replay else {}), **(env or {}))
        p = subprocess.run(["bash", "kbr_run.sh"], cwd=self.w, env=env, capture_output=True, text=True, timeout=1500)
        self.out, self.summary = p.stdout + p.stderr, (self.w / "summary.txt").read_text()
        assert (self.w / "TC1_EXIT_CODE.n0").read_text().strip() == str(p.returncode), self.out[-2000:]
        assert (self.w / "TP_DONE.n0").exists() and (self.w / "TC1_SUCCESS.n0").exists() == (p.returncode == 0)
        assert not (self.at / "root" / "kml-work").exists()
        return p.returncode

    def env(self, **more):
        return {**super().env(**more), "E4B_SHA": more.get("E4B_SHA", red.E4B_SHA), "GNF4_SHA": more.get("GNF4_SHA", red.GNF4_SHA)}

    @property
    def verdict(self):
        return json.loads((self.w / "draws" / "kbr_verdict.json").read_text())

    @property
    def gated(self):
        return (self.w / "draws" / "gates-started.txt").read_text().split()

    def read(self, name):
        return json.loads((self.w / "draws" / f"{name}.json").read_text())

    def record(self, tag):
        return self.read(tag)["arm_hook"]["record"]


def _same_clocks(s, full):
    s.edit("kbr_run.sh", ('clock_log "draws/gpuclk-$tag.txt" &', f'cp {full.w}/draws/gpuclk-$tag.txt draws/ & true &'))
    return s


@pytest.fixture(scope="module")
def full(tmp_path_factory, tiny, fitted):
    """Every gradient check and every draw for real."""
    s = Sandbox(tmp_path_factory.mktemp("full"), tiny, like=fitted)
    s.code = s.run()
    return s


def test_the_whole_run(full):
    assert full.code == 0, full.out[-4000:] + "".join(p.read_text()[-1500:] for p in (full.w / "draws").glob("*.log"))
    assert full.gated == list(red.GATES) and full.started == list(red.ORDER) and "draws: DONE" in full.summary, full.told()
    d = full.verdict
    assert {a: x["verdict"] for a, x in d["gradients"].items()} == {"D": "PASS", "F": "PASS"}, d["gradients"]
    assert d["void"] == {} == d["repeated"] and set(d["draws"]) == set(red.ORDER), d["void"]
    # the tiny model's steps take under the bar, and its stand-in peaks are near 10 GB. Its two draws of an arm train alike, F and D as well
    assert d["verdict"] == red.MET and d["verdict"] in full.summary and d["host"]["python"][:2] == list(sys.version_info[:2]) and d["host"]["single_thread_mops"] == 16.5, d


def test_the_defaults_ran_in_every_step_by_the_packages_own_counts(full):
    f, d = full.record("F-1"), full.record("D-1")
    assert f["own"]["asked"] == d["own"]["asked"] == dict.fromkeys(red.VARIABLES)
    products = [2 * (2 * LAYERS * ACCUM - sum(n for _, n in f["kept_by_micro_batch"][ACCUM * i:ACCUM * (i + 1)])) for i in range(STEPS)]
    assert [c["one write"]["auto"] for c in f["own"]["counts"]] == products and len(set(products)) > 1 and {c["one write"]["auto"] for c in d["own"]["counts"]} == {0}
    assert [c["one upload"]["built"] + c["one upload"]["found"] for c in f["own"]["counts"]] == products == [c["one upload"]["auto"] for c in f["own"]["counts"]]
    kept, rows = [n for _, n in f["kept_by_micro_batch"]], [r for step in f["own"]["rows"] for r in step]
    calls = [n * (6 if len(set(r)) > 1 else 5) for n, r in zip(kept, rows)]
    assert [c["kept tensors"]["direct"] for c in f["own"]["counts"]] == [sum(calls[ACCUM * i:ACCUM * (i + 1)]) for i in range(STEPS)]
    assert {len(set(r)) for n, r in zip(kept, rows) if n} == {1, 2}, "the run has a kept micro-batch with padding and one without"
    assert {json.dumps(c["optimizer"]) for x in (f, d) for c in x["own"]["counts"]} == {json.dumps({"direct": LARGE, "bitsandbytes": SMALL})}
    assert {full.read(t)["loop"]["optimizer_class"] for t in red.ORDER} == {"experts4bit_qlora.engines.adamw8bit.AdamW8bit"}


def test_the_step_s_own_clock_is_the_arm_s_without_its_rounding(full):
    for t in red.ORDER:
        r, own = full.read(t), full.record(t)["own"]["step_ms"]
        off = [a - b for a, b in zip(own, r["step_ms"])]
        assert len(own) == STEPS and max(map(abs, off)) <= red.SAME_CLOCK_MS and any(x != round(x, 1) for x in own), off
        assert full.verdict["draws"][t]["ms_a_step"] == red.statistics.median(own[10:])


def test_the_check_saw_the_compact_form_in_kept_and_recomputed_layers(full):
    f, d = full.read("gate-F"), full.read("gate-D")
    n = sum(k for _, k in f["kept_by_micro_batch"])
    assert 0 < n < LAYERS * ACCUM and f["compact_form"] == {"kept": {"on": n}, "recomputed": {"on": 2 * (LAYERS * ACCUM - n)}} and d["compact_form"] == {"kept": {}, "recomputed": {"off": 2 * LAYERS * ACCUM}}
    assert all(a != b for a, b in f["rows"])               # padded, so that a mask is there
    assert f["places"] == {p: {"calls": c * n, "direct": c * n, "tensors": t * n} for p, (c, t) in red.PLACES.items()} and f["made_in_the_backward"] == 7 * n and f["never_made_again"] == 0 and d["made_in_the_backward"] == 0 and d["places"] == {}
    assert f["asked"] == dict.fromkeys(red.VARIABLES) and f["peak_allocated"] and full.verdict["gradients"]["F"]["same_bytes"] == LARGE + SMALL


def test_what_each_process_was_given(full):
    for t in (*red.GATES, *red.ORDER):
        start = full.read(f"start-{t}")
        assert set(start["environment"]) == {*red.ITS_OWN, *red.SWITCHES[(red.arm_of if t in red.GATES else red.arm)(t)], *(red.OF_A_CHECK if t in red.GATES else ())}, t
    assert full.read("start-F-1")["environment"]["KBL_KEEP"] == "F" and full.read("start-D-1")["environment"]["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"


def test_nothing_is_fetched_before_the_box_and_the_defaults_are_accepted(full):
    order = [next(i for i, line in enumerate(full.calls.splitlines()) if what in line) for what in
             ("kbr_box.py check", "kbr_box.py door", "card_clock_timed.py burn", "-m venv", "-r requirements.txt", "--no-deps triton==3.7.1", "tripwire", "card-tests", "fetch", "kbr_box.py tokens",
              "arm gate-D", "after gate-F", "arm D-1", "kbr_reduce.py score")]
    assert order == sorted(order) and "every default is there" in full.summary
    assert "CARD TESTS 11 passed" in full.summary and "10 of them on a card" in full.summary and red.GNF4_SHA in (full.at / "git.txt").read_text()


# -- the other ends of a run ---------------------------------------------------------------------------------------------------------------------------
def test_a_draw_with_a_slow_clock_runs_once_more(tmp_path, tiny, full):
    s = _same_clocks(Sandbox(tmp_path, tiny, like=full), full)
    s.edit("kbr_run.sh", (f'cp {full.w}/draws/gpuclk-$tag.txt draws/ & true &', '{ if [ "$tag" = F-1 ] && [ ! -e slow ]; then : > slow; sed -E "s/^([0-9]+) [0-9]+/\\1 2400/" '
                          f'{full.w}/draws/gpuclk-$tag.txt > draws/gpuclk-$tag.txt; else cp {full.w}/draws/gpuclk-$tag.txt draws/; fi; }} &'))
    assert s.run(replay=full.w / "draws") == 0, s.out[-3000:]
    assert s.started == ["D-1", "F-1", "F-1", "F-2", "D-2"], s.started
    assert s.read("clock-F-1.first")["verdict"] == "REFUSE" and all((s.w / "draws" / f"{x}.first{e}").exists() for x, e in (("F-1", ".json"), ("F-1", ".log"), ("start-F-1", ".json")))
    assert s.verdict["void"] == {} and s.verdict["repeated"]["F-1"]["clock_mhz"] == 2400 and s.verdict["verdict"] == red.MET


def test_out_of_memory_misses_the_requirement_and_ends_the_draws(tmp_path, tiny, full):
    s = _same_clocks(Sandbox(tmp_path, tiny, like=full), full)
    assert s.run(replay=full.w / "draws", oom=["F-1"]) == 0, s.out[-3000:]
    assert s.started == ["D-1", "F-1"] and list(s.verdict["did_not_fit"]) == ["F-1"] and s.verdict["verdict"].startswith(f"{red.MEMORY}: F-1 out of memory"), s.told()


def test_a_check_that_dies_ends_the_run(tmp_path, tiny, full):
    for name, gate, says in (("d", "gate-D-again", "VOID: D DOES NOT REPEAT"), ("f", "gate-F", "VOID: F HAS NO VALID DRAW")):
        s = Sandbox(tmp_path / name, tiny, like=full)
        assert s.run(replay=full.w / "draws", dies=[gate]) == 0 and "draws: STOP" in s.summary and "arm D-1" not in s.calls
        assert s.verdict["verdict"].startswith(says), s.verdict["verdict"]


def test_a_variable_that_the_process_sets_itself_voids_the_check(tmp_path, tiny, fitted):
    s = Sandbox(tmp_path, tiny, like=fitted)
    assert s.run(sets="NF4_QLORA_COMPACT_DELTA") == 0 and s.gated == ["gate-D", "gate-D-again"] and s.verdict["gradients"]["D"]["verdict"] == "VOID"
    assert any("when the hook was loaded the variables were" in x for x in s.verdict["gradients"]["D"]["why"]), s.verdict["gradients"]


def test_the_deadline_cuts_the_draws_and_what_ran_is_scored(tmp_path, tiny, full):
    s = Sandbox(tmp_path, tiny, like=full)
    assert s.run(replay=full.w / "draws", env={"TC1_DEADLINE_EPOCH": str(int(time.time()) + 400)}) == 12
    assert "CUT" in s.summary and s.verdict["verdict"].startswith("VOID") and "arm gate-D" not in s.calls


@pytest.mark.parametrize("code,why,env,case", [
    (78, "E4B_SHA", {"E4B_SHA": "0" * 40}, {}), (78, "GNF4_SHA", {"GNF4_SHA": "0" * 40}, {}), (78, "KBL_KEEP", {"KBL_KEEP": "F"}, {}), (78, "NF4_QLORA_ONE_WRITE", {"NF4_QLORA_ONE_WRITE": "0"}, {}),
    (78, "NF4_QLORA_COMPACT_DELTA", {"NF4_QLORA_COMPACT_DELTA": "1"}, {}), (78, "GNF4_ONE_UPLOAD", {"GNF4_ONE_UPLOAD": "auto"}, {}), (78, "no deadline", {"TC1_DEADLINE_EPOCH": ""}, {}),
    (13, "free disk", {}, {"disk": 80}), (18, "15 needed", {}, {"mops": 9.0}), (18, "at most 19", {}, {"mops": 19.01}), (18, "burn", {}, {"burn": 2600}),
    (18, "outside 580", {"CARD_SAYS": "NVIDIA GeForce RTX 5090, 32607, 615.10"}, {})])
def test_a_box_that_is_refused_costs_no_install(tmp_path, code, why, env, case):
    s = Sandbox(tmp_path)
    assert s.run(env=env, **case) == code and why in s.summary, s.out[-2000:]
    assert "pip" not in s.calls and "fetch" not in s.calls


def test_another_python_is_refused_at_the_door(tmp_path):
    s = Sandbox(tmp_path)
    s.edit("kbr_reduce.py", (f"PYTHON = {tuple(sys.version_info[:2])} ", "PYTHON = (3, 9) "))
    assert s.run() == 18 and "was read under 3.9" in s.summary and "pip" not in s.calls and s.read("box")["python"] == list(sys.version_info[:3])


def test_a_kit_with_an_open_pin_does_not_run(tmp_path):
    s = Sandbox(tmp_path, decided=False)
    if not red.OPEN:
        s.edit("kbr_reduce.py", ("OPEN = ()", 'OPEN = ("GNF4_SHA",)'))
    assert s.run() == 78 and "still open" in s.summary and "door" not in s.calls


@pytest.mark.parametrize("code,why,case", [(9, "install rc=1", {"pip": True}), (9, "was installed from 000", {"commit": True}), (9, "not so with the installed packages: a grouping is sent once", {"no_default": True}),
                                           (9, "9 of the 10 on a card passed", {"no_card": True}), (9, "1 failed, 10 passed", {"bad_test": True}), (9, "does not come at", {"no_kernels": True}),
                                           (15, "the model's fetch ended with 75", {"model": True})])
def test_an_install_a_default_or_a_download_that_fails_ends_the_run(tmp_path, tiny, fitted, code, why, case):
    s = Sandbox(tmp_path, tiny, like=fitted)
    assert s.run(**case) == code and why in s.summary, s.summary
    assert "kbr_box.py arm" not in s.calls


@pytest.mark.parametrize("name", ["kbl_box.py", "kbl_reduce.py", "kbl_hook.py", "kbl_layers.json", "kml_box.py", "kml_hook.py", "tc1_trainer_arm.py", "host_facts.py"])
def test_a_changed_file_is_refused(tmp_path, name):
    s = Sandbox(tmp_path)
    (s.w / name).write_text((s.w / name).read_text() + "\n")
    assert s.run() == 78 and f"{name} is " in s.summary and "pip" not in s.calls


# -- the parts that a whole run does not reach ---------------------------------------------------------------------------------------------------------
def test_what_is_staged_and_when_not(monkeypatch):
    monkeypatch.setattr(box.red, "OPEN", ())
    names = [Path(f).name for f in box.stage(ROOT).split()]
    assert sorted(names) == sorted(Path(f).name for f in box.FILES if f not in box.kml.BY_THE_DRIVER) and len({Path(f).name for f in box.FILES}) == len(box.FILES)
    monkeypatch.setattr(box.red, "OPEN", ("E4B_SHA", "TRITON"))
    with pytest.raises(box.Refused, match="E4B_SHA, TRITON still open"):
        box.stage(ROOT)


def test_the_other_lanes_files_are_the_ones_they_registered():
    pinned = {f: sha for f, sha in box.FILES.items() if not f.startswith("bench/kbr/")}
    assert all(pinned.values()) and sum(f.startswith("bench/kbl/") for f in pinned) == 5
    assert {f for f, sha in pinned.items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != sha} == set()


def test_the_requirements_name_every_pin():
    lines = box.kml.requirements()
    assert f"torch=={red.TORCH}" in lines and "pytest" in lines and [x.rsplit("@", 1)[1] for x in lines if "git+" in x] == [red.E4B_SHA, red.GNF4_SHA]


def test_the_card_has_to_draw_520_watts():
    line = next(x for x in (KBR / "kbr_run.sh").read_text().splitlines() if x.startswith("step burn"))
    assert "--floor 2700 --stock-watts 520" in line
    clock = _load("kbr_clock", ROOT / "bench" / "common" / "card_clock_timed.py")
    assert clock.judge_power("520.00, 520.00, 575.00", 520)[0] and not clock.judge_power("519.00, 519.00, 575.00", 520)[0]


def test_the_kits_own_card_test(tmp_path):
    """kbr_pair.py beside the pinned kernels' own tests, with their reference kernels: KBR_KERNELS names a checkout of them at the pin."""
    kernels = os.environ.get("KBR_KERNELS")
    if not kernels:
        pytest.skip("KBR_KERNELS: no checkout of the kernels at the pin")
    shutil.copytree(Path(kernels) / "kernel", tmp_path / "kernel")
    shutil.copy(KBR / "kbr_pair.py", tmp_path / "kernel" / "test_kbr_pair.py")
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", "kernel/test_kbr_pair.py"], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode == 0 and "1 passed" in p.stdout, p.stdout[-3000:]


def test_f_differs_from_d_in_one_word(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "draws").mkdir()
    (tmp_path / "draws" / "box.json").write_text('{"physical_cores": 63}')
    for f in ("kbr/kbr_hook.py", "kbl/kbl_hook.py", "kml/kml_hook.py"):
        shutil.copy(ROOT / "bench" / f, tmp_path)
    (argv_d, d), (argv_f, f) = box.kml.draw("D-1", "/w"), box.kml.draw("F-1", "/w")
    assert argv_f == ["F-1" if x == "D-1" else x for x in argv_d] and "adamw_8bit" in argv_d and argv_d[argv_d.index("--prereg") + 1] == "bench/kbr/KBR-PREREG.md"
    assert {k: v for k, v in f.items() if d.get(k) != v} == {"KBL_KEEP": "F", "KML_WHERE": str((tmp_path / "draws" / "where-F-1.json").resolve())} and not set(red.VARIABLES) & {*d, *f}
    assert d["TC1_ARM_HOOK"] == "kbr_hook:make" and d["TC1_ARM_HOOK_SHA256"] == hashlib.sha256((tmp_path / "kbr_hook.py").read_bytes()).hexdigest()
    assert box.kml.gate("gate-F", "/w")[1]["TC1_ARM_HOOK"] == "kbr_hook:gate"


def test_a_fall_back_is_counted_from_its_first_time():
    code = "import kbr_hook as h; a = {'one': {'x': 1}, 'fell back': {}}; print(h.since(a, {'one': {'x': 3}, 'fell back': {'p': 2}}), h.since(a, {'one': {'x': 1}, 'fell back': {}}))"
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": f"{KBR}:{ROOT / 'bench' / 'kbl'}:{ROOT / 'bench' / 'kml'}:{ROOT}"})
    assert p.stdout.strip() == "{'one': {'x': 2}, 'fell back': {'p': 2}} {'one': {'x': 0}, 'fell back': {}}", p.stderr[-2000:]
