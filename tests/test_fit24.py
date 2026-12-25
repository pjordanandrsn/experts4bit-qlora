# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Look FIT24, the second one, rehearsed on a CPU before a card is rented: bench/fit24/fit24_run.sh itself, in lane KBR's sandbox (tests/test_kbr_box.py and, below it,
tests/test_kbl_box.py and tests/test_kml_box.py say what is real there and what stands in), and its reader on made-up draws.

This file is also the sandbox's python: ``python test_fit24.py --box-python <arguments>``."""
import copy
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIT24, HERE = ROOT / "bench" / "fit24", Path(__file__).resolve()
HANDED_OUT = 25 * 10 ** 9


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(Path(path).parent))
    return mod


if "--box-python" in sys.argv:
    import unittest.mock
    with unittest.mock.patch.dict(sys.modules, {"pytest": unittest.mock.MagicMock()}):
        kbrbox = _load("fit24_kbr_box_tests", ROOT / "tests" / "test_kbr_box.py")
else:
    kbrbox = _load("fit24_kbr_box_tests", ROOT / "tests" / "test_kbr_box.py")
kblbox, kmlbox = kbrbox.kblbox, kbrbox.kmlbox
LAYERS, STEPS, ACCUM = kmlbox.LAYERS, kmlbox.STEPS, kmlbox.ACCUM


# -- the sandbox's python ------------------------------------------------------------------------------------------------------------------------------
def _an_rtx_4090(torch, state):
    """What the stand-in card says of itself and of its memory. ``state["gave_back"]``: how often the allocator emptied its cache."""
    c = torch.cuda
    c.mem_get_info = lambda *a: (HANDED_OUT - 24 * 10 ** 9, HANDED_OUT)
    c.get_device_capability = lambda *a: (8, 9)
    c.memory_stats = lambda *a: {"allocated_bytes.all.current": 20 * 10 ** 9, "reserved_bytes.all.current": 23 * 10 ** 9, "reserved_bytes.all.peak": 23 * 10 ** 9, "num_alloc_retries": state["gave_back"],
                                 "num_ooms": 0, "segment.all.current": 70, "inactive_split_bytes.all.current": 10 ** 8}


def look_arm(tag):
    return tag.removeprefix("gate-").removesuffix("-again")


def _arm(argv):
    says, tag, out = kmlbox._says, argv[argv.index("--tag") + 1], Path(argv[argv.index("--out") + 1])
    replay = os.environ.get("KML_REPLAY")
    if replay and not says("oom", tag) and not says("dies", tag):
        if tag.startswith("gate-"):
            for f in (f"{tag}.json", f"grad_gate-{look_arm(tag)}.json"):
                if (Path(replay) / f).exists():
                    shutil.copy(Path(replay) / f, out / f)
        else:
            for end in (".json", "_profile.json"):
                shutil.copy(Path(replay) / f"{tag}{end}", out / f"qwen3fit24_e4b_{tag}{end}")
        return 0
    real, state = kmlbox._cuda, {"gave_back": 0}

    def cuda(torch):
        real(torch)
        _an_rtx_4090(torch, state)
    kmlbox._cuda = cuda
    os.environ.pop("KML_REPLAY", None)
    return kbrbox._arm(argv)


def _box_python(argv):
    bare = argv[1:] if argv[0] == "-u" else argv
    name, sandbox, says = Path(bare[0]).name, kmlbox._box(), kmlbox._says
    if name not in ("fit24_box.py", "fit24_look.py", "tc1_trainer_arm.py"):
        return kbrbox._box_python(argv)
    with open(sandbox / "calls.txt", "a") as f:
        f.write(" ".join(argv) + "\n")
    sys.path[:0] = [os.getcwd(), str(sandbox / "site"), str(ROOT)]
    sys.executable = str(sandbox / "bin" / "python3")
    if name == "tc1_trainer_arm.py":
        return _arm(bare)
    if name == "fit24_look.py":
        import runpy
        sys.argv = bare
        runpy.run_path(bare[0], run_name="__main__")
        return 0
    box = _load("fit24_box", Path(bare[0]).resolve())
    box._kml["door"].__defaults__ = (sandbox, str(sandbox))
    box.kml.shutil = types.SimpleNamespace(copy=shutil.copy, disk_usage=lambda p: types.SimpleNamespace(free=(says("disk") or 300) * 10 ** 9))
    import host_facts
    host_facts.cpu_loop_mops = lambda: says("mops") or 24.0
    if bare[1] == "tripwire":
        import torch
        kmlbox._cuda(torch)
        _an_rtx_4090(torch, {"gave_back": 0})
        smoke = kmlbox._load("tpeak_smoke", ROOT / "tests" / "test_tpeak_census_smoke.py")
        grouped, route = kbrbox._counting(smoke._kernel_modules())
        grouped._sm_count, grouped._is_rtx_5090 = lambda device: 128, lambda device: False
        sys.modules["nf4_grouped"], sys.modules["nf4_route"] = grouped, route
        kblbox._fused_without_a_card()
        kbrbox._an_optimizer_without_a_card(torch)
        from experts4bit_qlora.engines import adamw8bit, triton_prebind
        triton_prebind._triton_version = lambda: (3, 7)
        if says("waits"):                                  # a package whose optimizer waits once a tensor, as before
            adamw8bit.AdamW8bit.one_wait = False
        box.config = lambda: str(sandbox / "tiny")
    if bare[1] == "fetch":
        import huggingface_hub
        (sandbox / "index.json").write_text(json.dumps({"metadata": {"total_size": 1}}))
        huggingface_hub.hf_hub_download = lambda *a, **k: str(sandbox / "index.json")
        box.kml.fetch.__defaults__ = (0.05,)
    return box.kml.main(bare[1:])


if __name__ == "__main__":
    assert sys.argv[1] == "--box-python"
    sys.path.pop(0)                                        # tests/, which a box's python doesn't have
    try:
        sys.exit(_box_python(sys.argv[2:]))
    except SystemExit as e:
        raise SystemExit(e.code) from None

import pytest  # noqa: E402

torch = pytest.importorskip("torch")
look = _load("fit24_look_under_test", FIT24 / "fit24_look.py")
TODAY = "today's"
tiny, limits, fitted = kbrbox.tiny, kbrbox.limits, kbrbox.fitted      # the model, a limit under which the lengths keep 0 to 3 of its layers, and the digest of its rows
SMI = r'''#!/bin/bash
case "$1" in
  *timestamp,memory.used*) while :; do echo "$(date -u '+%Y/%m/%d %H:%M:%S.250'), ${REHEARSAL_USED:-22000}"; sleep 1; done;;
  *=memory.used*) echo "${REHEARSAL_BUSY:-4}";;
  *name,memory.total*) echo "${CARD_SAYS:-NVIDIA GeForce RTX 4090, 24564, 595.99}";;
  *enforced.power.limit*) echo "${KML_WATTS:-450.00}, 450.00, 450.00";;
  *clocks.sm,clocks.mem*) echo "$(cat "$KML_SANDBOX/clock" 2>/dev/null || echo 300), 10501, 60, 0x0000000000000000";;
  *) echo "GPU-1, 0:1, 4, 4, 16, 16, 450.00, 3105, 10501, 98.0, 595.99";;
esac
'''


def box_files():
    """The kit's {file: pinned digest}, asked of a process of its own: the helper changes lane KML's module, which other tests use."""
    said = subprocess.run([sys.executable, "-c", "import json, fit24_box as b; print(json.dumps(b.FILES))"], cwd=FIT24, capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert said.returncode == 0, said.stderr
    return json.loads(said.stdout)


FILES = box_files()


class Sandbox(kbrbox.Sandbox):
    def __init__(self, at, tiny=None, like=None, table=None):
        super().__init__(at, tiny, like)
        for f in FILES:
            if f.startswith("bench/fit24/"):
                shutil.copy(ROOT / f, self.w)
        for tool, text in {"python3": f'#!/bin/sh\nexec "{sys.executable}" "{HERE}" --box-python "$@"\n', "nvidia-smi": SMI, "stdbuf": '#!/bin/sh\nshift\nexec "$@"\n'}.items():
            (at / "bin" / tool).write_text(text)
            (at / "bin" / tool).chmod(0o755)
        self.edit("fit24_run.sh", ("/root/", f"{at}/root/"))
        self.edit("fit24_look.py", ("STEPS, ACCUM, PROFILED, FIRST_READ = 48, 60, 4, 3, 11", f"STEPS, ACCUM, PROFILED, FIRST_READ = {LAYERS}, {STEPS}, {ACCUM}, 3, 3"),
                  (f'TORCH, TRITON = "{look.TORCH}"', f'TORCH, TRITON = "{torch.__version__}"'), (look.TEXT_SHA256, self.text_sha()))
        self.edit("fit24_box.py", ("card=look.CAPABILITY):", "card=None):"))        # what the tiny model trains on
        self.edit("fit24_run.sh", ("NEED_GATE_S=300 NEED_DRAW_S=600", "NEED_GATE_S=60 NEED_DRAW_S=220"))
        if like:
            kept = (like.w / "kbl_reduce.py").read_text()
            gb, tokens = float(re.search(r"LIMIT_GB = (\S+)", kept)[1]), re.search(re.escape(repr(self.text_sha())) + r", '([0-9a-f]{64})'", kept)[1]
            self.edit("fit24_look.py", (look.TOKENS_SHA256, tokens), ('"N230": 23.0}', f'"N230": {gb!r}}}'))
            if table is None:
                table = kblbox._python(self, f"import fit24_box, json; print(json.dumps(fit24_box.table({str(tiny)!r})))")
            (self.w / "fit24_layers.json").write_text(table)
        for f, sha in FILES.items():                       # the digests of the other lanes' files as this sandbox has them
            if sha and f.startswith(("bench/kbr/", "bench/kbl/")):
                self.edit("fit24_box.py", (sha, hashlib.sha256((self.w / Path(f).name).read_bytes()).hexdigest()))

    def run(self, replay=None, env=None, **case):
        env = self.env(E4B_SHA=look.E4B_SHA, GNF4_SHA=look.GNF4_SHA, KML_CASE=json.dumps(case), **({"KML_REPLAY": str(replay)} if replay else {}), **(env or {}))
        p = subprocess.run(["bash", "fit24_run.sh"], cwd=self.w, env=env, capture_output=True, text=True, timeout=1500)
        self.out, self.summary = p.stdout + p.stderr, (self.w / "summary.txt").read_text()
        assert (self.w / "TC1_EXIT_CODE.n0").read_text().strip() == str(p.returncode), self.out[-2000:]
        assert (self.w / "TP_DONE.n0").exists() and (self.w / "TC1_SUCCESS.n0").exists() == (p.returncode == 0)
        assert not (self.at / "root" / "kml-work").exists()
        return p.returncode

    @property
    def ran(self):
        return re.findall(r"tc1_trainer_arm\.py .*?--tag (\S+)", self.calls)

    @property
    def said(self):
        doc = self.read("fit24_read")
        return {r["setting"]: r for r in doc["settings"]}, doc

    def logs(self):
        return self.out[-3000:] + "".join(f"\n{p.name}: {p.read_text(errors='replace')[-1500:]}" for p in [*(self.w / "draws").glob("*.log"), *(self.w / "logs").glob("*.log")])


@pytest.fixture(scope="module")
def full(tmp_path_factory, tiny, fitted):
    """Every gradient check and every draw for real."""
    s = Sandbox(tmp_path_factory.mktemp("full"), tiny, like=fitted)
    s.code = s.run()
    return s


def again(tmp_path, tiny, full):
    return Sandbox(tmp_path, tiny, like=full, table=(full.w / "fit24_layers.json").read_text())


def test_the_whole_run(full):
    assert full.code == 0, full.logs()
    assert full.ran == [*look.GATES, *look.DRAWS], full.summary
    rows, doc = full.said
    assert {a: r["word"] for a, r in rows.items()} == dict.fromkeys(look.LIMITS, look.FITS), (rows, full.logs())
    assert {a: g["verdict"] for a, g in doc["gradients"].items()} == dict.fromkeys(look.LIMITS, "PASS"), doc["gradients"]
    assert "LOOK FIT24 S FITS WITH ROOM; N FITS WITH ROOM; N230 FITS WITH ROOM" in full.summary
    assert rows["S"]["kept"] == rows["N"]["kept"] == 0 < rows["N230"]["kept"] and set(doc["times"]) == {"N against S", "N230 against N"} and all(r["ms_a_step"] > 0 and r["held_out"] for r in rows.values())
    assert doc["card"]["handed_out"] == HANDED_OUT and doc["card"]["defaults_of_the_5090"] is False and doc["box"]["card"] == look.CARD
    assert all(r["most_used"] == 24 * 10 ** 9 and r["samples"] > 5 for r in rows.values())


def test_each_setting_asked_the_package_for_its_own_limit(full):
    here = json.loads(kblbox._python(full, "import fit24_look as k, json; print(json.dumps(k.LIMITS))"))
    assert {t: full.record(t)["fit24"]["limit_gb"] for t in look.DRAWS} == {"S-1": None, "N-1": None, "N230-1": str(here["N230"])}
    bytes_ = {t: (full.record(t).get("keep_layers_under") or {}).get("limit_bytes") for t in look.DRAWS}
    assert not any(bytes_.values()) or bytes_ == {"S-1": None, "N-1": None, "N230-1": int(here["N230"] * 1e9)}


def test_the_node_took_every_training_loss_where_it_was_asked_for_and_none_elsewhere(full):
    for tag in look.DRAWS:
        on, r = int(look.NODE[look.arm_of(tag)]), full.record(tag)
        assert r["fit24"]["node_calls"] == [ACCUM * on * i for i in range(STEPS + 1)] and {r[x]["node_calls"] for x in (*look.LONG, "third_micro_batch")} == {2 * on}, r["fit24"]["node_calls"]
        said = r["fit24"]["one_node_loss"]
        assert (said["installed"], said["refused"], said["rows"]) == (on, {}, 128) and said["calls"] == on * (STEPS * ACCUM + 8) and bool(said["stock_calls"]) == bool(on)      # the held-out rows
    for gate in look.GATES:
        assert full.read(gate)["node_calls"] == ACCUM * look.NODE[look.arm_of(gate)]


def test_a_package_that_does_not_take_the_node_ends_the_draw_before_its_first_step(tmp_path, tiny, full):
    s = again(tmp_path, tiny, full)
    s.edit("fit24_look.py", ('DRAWS = ("S-1", "N-1", "N230-1")', 'DRAWS = ("N-1",)'), ('GATES = ("gate-S", "gate-S-again", "gate-N", "gate-N230")', 'GATES = ("gate-N", "gate-N-again")'))
    with open(s.w / "fit24_hook.py", "a") as f:
        f.write("\n\none_node_loss.SUPPORTED = ()                             # the rehearsal's: a model whose loss the package does not know\n")
    assert s.run() == 0, s.logs()
    row, doc = s.said[0]["N"], s.said[1]
    for tag in ("gate-N", "gate-N-again", "N-1"):
        log = (s.w / "draws" / f"{tag}.log").read_text()
        assert "the one-node loss is asked for, and the package says" in log and "is not in the chunked loss's table" in log, s.logs()
    assert row["word"] == look.UNREAD and row.get("ms_a_step") is None
    assert doc["gradients"]["N"]["verdict"] == "NOT READ" and not (s.w / "draws" / "gate-N.json").exists()


def test_the_long_texts_met_the_cache_that_the_steps_left(full):
    for tag in look.DRAWS:
        r = full.record(tag)
        a, b = (r[x]["slots"] for x in look.LONG[:2])
        assert a <= b == r["longest_micro_batch"]["slots"] and all(len(r[x]["passes"]) == 2 for x in look.LONG)
        assert len(r["fit24"]["after_each_step"]) == STEPS + 1


def test_nothing_is_installed_or_fetched_before_the_box_is_accepted(full):
    order = [next(i for i, line in enumerate(full.calls.splitlines()) if what in line) for what in
             ("fit24_box.py check", "fit24_box.py door", "card_clock_timed.py burn", "-m venv", "-r requirements.txt", "--no-deps triton==3.7.1", "tripwire", "fetch", "fit24_box.py tokens",
              "arm gate-S", "after gate-N230", "arm S-1", "arm N230-1", "fit24_look.py read")]
    assert order == sorted(order)


def test_a_setting_that_does_not_fit_does_not_end_the_run(tmp_path, tiny, full):
    s = again(tmp_path, tiny, full)
    assert s.run(replay=full.w / "draws", oom=["N-1"]) == 0, s.logs()
    rows, _ = s.said
    assert s.ran[-3:] == list(look.DRAWS) and rows["N"]["word"] == look.FULL and "out of memory in step 1" in rows["N"]["why"][0], rows["N"]
    assert rows["S"]["word"] != look.FULL and rows["N230"]["word"] != look.FULL


FULL_ONCE = '''

class Observer(Observer):                                  # the rehearsal's: the first untimed text finds the card full
    def _window(self, run):
        if not hasattr(self, "was_full"):
            self.was_full = True
            raise torch.cuda.OutOfMemoryError("CUDA out of memory: the rehearsal's")
        return super()._window(run)
'''


def test_a_long_text_that_does_not_fit_after_the_steps(tmp_path, tiny, full):
    s = again(tmp_path, tiny, full)
    s.edit("fit24_look.py", ('DRAWS = ("S-1", "N-1", "N230-1")', 'DRAWS = ("N230-1",)'), ('GATES = ("gate-S", "gate-S-again", "gate-N", "gate-N230")', "GATES = ()"))
    with open(s.w / "fit24_hook.py", "a") as f:
        f.write(FULL_ONCE)
    assert s.run() == 0, s.logs()
    rows, _ = s.said
    assert rows["N230"]["word"] == look.FULL and "second longest as left" in rows["N230"]["why"][0] and rows["N230"]["ms_a_step"], rows


def test_the_deadline_cuts_the_draws_and_what_ran_is_read(tmp_path, tiny, full):
    s = again(tmp_path, tiny, full)
    s.edit("fit24_run.sh", ("NEED_DRAW_S=220", "NEED_DRAW_S=99999"))
    assert s.run(replay=full.w / "draws") == 12 and "CUT before S-1" in s.summary, s.logs()
    assert {r["word"] for r in s.said[0].values()} == {look.UNREAD}


@pytest.mark.parametrize("code,why,env,case", [
    (78, "E4B_SHA", {"E4B_SHA": "0" * 40}, {}), (78, "NF4_QLORA_ONE_WRITE", {"NF4_QLORA_ONE_WRITE": "2"}, {}), (78, "KBL_KEEP", {"KBL_KEEP": "F"}, {}), (78, "FIT24_LIMIT_GB", {"FIT24_LIMIT_GB": "22"}, {}),
    (78, "no deadline", {"TC1_DEADLINE_EPOCH": ""}, {}), (13, "free disk", {}, {"disk": 80}), (18, "Mops", {}, {"mops": 9.0}), (18, "burn", {}, {"burn": 2300}),
    (18, "is not an RTX 4090", {"CARD_SAYS": "NVIDIA GeForce RTX 5090, 32607, 595.99"}, {}), (18, "not 'NVIDIA GeForce RTX 4090'", {"CARD_SAYS": "NVIDIA GeForce RTX 4090 D, 24564, 595.99"}, {}),
    (18, "is not an RTX 4090", {"CARD_SAYS": "NVIDIA GeForce RTX 4090, 49140, 595.99"}, {}), (18, "in use before we start", {"REHEARSAL_BUSY": "1800"}, {})])
def test_a_box_that_is_refused_costs_no_install(tmp_path, code, why, env, case):
    s = Sandbox(tmp_path)
    env = dict(env)
    s.env = lambda _real=s.env, **more: _real(**{**more, **env})
    assert s.run(**case) == code and why in s.summary, s.out[-2000:]
    assert "pip" not in s.calls and "fetch" not in s.calls


def test_a_package_with_a_default_off_or_another_table_is_refused_before_the_model(tmp_path, tiny, full):
    s = again(tmp_path, tiny, full)
    assert s.run(waits=True) == 9 and "the optimizer waits once a step" in s.summary and "fetch" not in s.calls, s.logs()
    table = json.loads((s.w / "fit24_layers.json").read_text())
    table["N230"]["later"][0] += 2
    (s.w / "fit24_layers.json").write_text(json.dumps(table))
    shutil.rmtree(s.w / "draws")
    assert s.run() == 9 and "other numbers of layers" in s.summary and "fetch" not in s.calls, s.logs()


@pytest.mark.parametrize("name", ["tc1_trainer_arm.py", "kbr_hook.py", "kbl_layers.py"])
def test_a_changed_file_is_refused(tmp_path, name):
    s = Sandbox(tmp_path)
    (s.w / name).write_text((s.w / name).read_text() + "\n")
    assert s.run() == 78 and f"{name} is" in s.summary and "pip" not in s.calls


def test_what_is_staged(tmp_path):
    p = subprocess.run([sys.executable, str(FIT24 / "fit24_box.py"), "stage", str(ROOT)], capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    names = [Path(x).name for x in p.stdout.split()]
    assert p.returncode == 0 and len(names) == len(set(names)) == len(FILES) - 2 and {"fit24_run.sh", "fit24_hook.py", "fit24_layers.json", "FIT24-LOOK-2.md", "kbr_hook.py"} <= set(names), p.stderr


# -- the reader, on made-up draws ------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def made(tmp_path):
    """A folder with one good draw of each setting; each test spoils one thing."""
    (tmp_path / "card.json").write_text(json.dumps({"handed_out": HANDED_OUT}))
    held = {"t": 1002.0, "allocated": 1, "reserved": 1, "peak_reserved": 23 * 10 ** 9, "gave_back": 0, "failed": 0, "card_used": 23 * 10 ** 9, "handed_out": HANDED_OUT}
    for tag in look.DRAWS:
        arm = look.arm_of(tag)
        lengths = [200 + 5 * (k % 200) for k in range(look.STEPS * look.ACCUM)]
        node = int(look.NODE[arm])
        text = {"slots": 1500, "node_calls": 2 * node, "passes": [{"loss_backward": {"peak": 22 * 10 ** 9}}] * 2, "memory": held}
        rec = {"edges": [{"t": 1000.0 + i, "peak_allocated": 21 * 10 ** 9, "peak_reserved": 23 * 10 ** 9} for i in range(look.STEPS + 1)], "own": {"step_ms": [9000.0] * 10 + [2000.0] * 50},
               "kept_by_micro_batch": [] if look.LIMITS[arm] is None else [[p, look.layers(arm, p, k % look.ACCUM == 0)] for k, p in enumerate(lengths)],
               "fit24": {"after_load": held, "after_each_step": [held] * (look.STEPS + 1), "at_the_end": {**held, "t": 1079.0}, "node_calls": [look.ACCUM * node * i for i in range(look.STEPS + 1)]}, **{x: copy.deepcopy(text) for x in look.LONG}}
        (tmp_path / f"{tag}.json").write_text(json.dumps({"status": "ok", "eval_loss_final": 1.25, "arm_hook": {"record": rec}}))
        (tmp_path / f"used-{tag}.txt").write_text("".join(f"1970/01/01 00:{16 + (40 + s) // 60:02}:{(40 + s) % 60:02}.200, {22000 + (s == 70) * 500}\n" for s in range(80)) + "cut in the mid")
    return tmp_path


def spoil(folder, tag, change):
    doc = json.loads((folder / f"{tag}.json").read_text())
    change(doc, doc["arm_hook"]["record"])
    (folder / f"{tag}.json").write_text(json.dumps(doc))


def words(folder):
    return {r["setting"]: r for r in look.read(folder)[0]["settings"]}


def test_good_draws_fit_with_room(made):
    for r in words(made).values():
        assert r["word"] == look.FITS and r["ms_a_step"] == 2000.0 and r["most_used"] == 22500 * 2 ** 20 and r["most_used_in_the_steps"] == 22000 * 2 ** 20 and r["room"] == HANDED_OUT - 22500 * 2 ** 20, r
        assert r["allocated"] == 22 * 10 ** 9 and r["allocated_in_the_steps"] == 21 * 10 ** 9, r


@pytest.mark.parametrize("mib,word", [(23365, look.FITS), (23366, look.TIGHT)])                 # 0.5 GB below what is handed out lies between these two
def test_the_room_is_held_against_what_cuda_hands_out(made, mib, word):
    log = made / "used-N230-1.txt"
    log.write_text(log.read_text().replace(", 22500", f", {mib}"))
    assert words(made)["N230"]["word"] == word


def test_the_higher_of_the_two_readings_counts(made):
    spoil(made, "N230-1", lambda doc, rec: rec["longest_as_left"]["memory"].update(card_used=24_700_000_000))
    r = words(made)["N230"]
    assert r["most_used"] == 24_700_000_000 and r["word"] == look.TIGHT and r["why"] == ["only 0.30 GB were never used"]


@pytest.mark.parametrize("spoiled", ["starts late", "ends early", "has a hole"])
def test_readings_that_do_not_cover_the_draw_are_none(made, spoiled):
    log = made / "used-N230-1.txt"
    lines = log.read_text().splitlines(keepends=True)
    log.write_text("".join({"starts late": lines[25:], "ends early": lines[:-3], "has a hole": lines[:30] + lines[40:]}[spoiled]))
    r = words(made)["N230"]
    assert r["word"] == look.UNREAD and "do not cover" in r["why"][0], r


@pytest.mark.parametrize("where", ["in the steps", "in a long text"])
def test_cache_that_was_given_back_is_tight(made, where):
    def change(doc, rec):
        rec["fit24"]["at_the_end"]["gave_back"] = 2
        if where == "in the steps":
            rec["fit24"]["after_each_step"][-1]["gave_back"] = 2
    spoil(made, "N-1", change)
    r = words(made)["N"]
    assert r["word"] == look.TIGHT and r["gave_back"] == 2 and r["gave_back_in_the_steps"] == (2 if where == "in the steps" else 0)


@pytest.mark.parametrize("which", look.LONG)
def test_a_long_text_out_of_memory_does_not_fit(made, which):
    spoil(made, "N230-1", lambda doc, rec: rec[which].update(out_of_memory="CUDA out of memory", passes=[]))
    assert words(made)["N230"]["word"] == look.FULL and words(made)["S"]["word"] == look.FITS


def test_steps_out_of_memory_do_not_fit(made):
    (made / "N-1.json").write_text(json.dumps({"status": "oom", "reason": "CUDA out of memory"}))
    assert words(made)["N"]["word"] == look.FULL
    (made / "where-N-1.json").write_text(json.dumps({"step": 7, "micro_batch": 2, "positions": 1200}))
    assert words(made)["N"]["why"] == ["out of memory in step 7, micro-batch 2 of 1200 positions"]


@pytest.mark.parametrize("spoiled,why", [
    (lambda f: (f / "N230-1.json").unlink(), "no receipt"), (lambda f: (f / "used-N230-1.txt").unlink(), "missing"), (lambda f: (f / "card.json").unlink(), "missing"),
    (lambda f: spoil(f, "N230-1", lambda doc, rec: rec["fit24"].pop("at_the_end")), "missing"), (lambda f: spoil(f, "N230-1", lambda doc, rec: rec.pop("longest_as_left")), "nothing was read of longest as left"),
    (lambda f: spoil(f, "N230-1", lambda doc, rec: rec["longest_micro_batch"]["passes"].pop()), "nothing was read of longest micro batch"),
    (lambda f: spoil(f, "N230-1", lambda doc, rec: rec["kept_by_micro_batch"][5].__setitem__(1, 3)), "micro-batch 5"),
    (lambda f: spoil(f, "N230-1", lambda doc, rec: rec["kept_by_micro_batch"].pop()), "239 of 240"),
    (lambda f: spoil(f, "N230-1", lambda doc, rec: doc.update(status="refused", reason="x")), "refused")])
def test_what_cannot_be_read_is_said_so(made, spoiled, why):
    spoiled(made)
    r = words(made)["N230"]
    assert r["word"] == look.UNREAD and why in r["why"][0], r


def test_the_default_must_keep_no_layer(made):
    spoil(made, "S-1", lambda doc, rec: rec.update(kept_by_micro_batch=[[300, 1]]))
    assert words(made)["S"]["word"] == look.UNREAD


def test_the_gradient_checks_say_what_happened(tmp_path):
    assert {a: g["verdict"] for a, g in look.gradients(tmp_path).items()} == dict.fromkeys(look.LIMITS, "NOT READ")
    for arm, gate, calls, verdict, same in (("S", "gate-S-again", 0, "PASS", 9), ("N230", "gate-N230", look.ACCUM, "FAIL", 8)):
        (tmp_path / f"grad_gate-{arm}.json").write_text(json.dumps({"verdict": verdict, "same_bytes": same, "expected": 9, "worst": 0.0}))
        (tmp_path / f"{gate}.json").write_text(json.dumps({"node_calls": calls}))
    (tmp_path / "gate-N.json").write_text(json.dumps({"out_of_memory": "CUDA out of memory"}))
    got = look.gradients(tmp_path)
    assert (got["S"]["verdict"], got["N230"]["why"], got["N"]["verdict"]) == ("PASS", ["8 of 9 the same bytes"], "OUT OF MEMORY")
    for gate, calls in (("gate-S-again", look.ACCUM), ("gate-N230", 0), ("gate-N230", None)):       # the same bytes from the other loss say nothing of this one
        (tmp_path / f"{gate}.json").write_text(json.dumps({"node_calls": calls} if calls is not None else {}))
        got = look.gradients(tmp_path)[look.arm_of(gate)]
        assert got["verdict"] == "NOT READ" and f"the node took {calls} of the 4 micro-batches" in got["why"][0], got


@pytest.mark.parametrize("tag,change,why", [
    ("N-1", lambda rec: rec["fit24"]["node_calls"].__setitem__(60, 239), "the node took 3 micro-batches of step 60, not 4; 1 such"),
    ("N230-1", lambda rec: rec["fit24"].update(node_calls=[0] * 61), "the node took 0 micro-batches of step 1, not 4; 60 such"),
    ("S-1", lambda rec: rec["fit24"].update(node_calls=[4 * i for i in range(61)]), "the node took 4 micro-batches of step 1, not 0; 60 such"),
    ("N-1", lambda rec: rec["longest_as_left"].update(node_calls=0), "the node took 0 micro-batches of longest as left, not 2; 1 such"),
    ("S-1", lambda rec: rec["longest_micro_batch"].pop("node_calls"), "the node took None micro-batches of longest micro batch, not 0; 1 such"),
    ("S-1", lambda rec: rec["fit24"].pop("node_calls"), "was not written down after every step")])
def test_a_draw_with_the_other_loss_is_not_read(made, tag, change, why):
    spoil(made, tag, lambda doc, rec: change(rec))
    r = words(made)[look.arm_of(tag)]
    assert r["word"] == look.UNREAD and why in r["why"][0], r


def test_a_long_text_out_of_memory_with_the_node_is_no_missing_count(made):
    spoil(made, "N-1", lambda doc, rec: rec["longest_as_left"].update(out_of_memory="CUDA out of memory", passes=[], node_calls=0))
    assert words(made)["N"]["word"] == look.FULL


@pytest.mark.parametrize("ms,says", [(2099.0, "no difference seen"), (1901.0, "no difference seen"), (2100.0, "a hint: slower"), (1899.0, "a hint: faster")])
def test_a_small_difference_in_time_is_none(made, ms, says):
    spoil(made, "N-1", lambda doc, rec: rec["own"].update(step_ms=[9000.0] * 10 + [ms] * 50))
    doc, lines = look.read(made)
    assert doc["times"]["N against S"] == {"ratio": round(ms / 2000, 4), "says": says} and any(x.startswith("N against S:") and says in x for x in lines)
    (made / "S-1.json").unlink()                           # nothing to hold it against
    assert set(look.read(made)[0]["times"]) == {"N230 against N"}


def test_the_page_says_what_the_kit_does():
    page, script = (FIT24 / "FIT24-LOOK-2.md").read_text(), (FIT24 / "fit24_run.sh").read_text()
    assert "unregistered look" in page and f"at least {look.ROOM_BYTES / 1e9:g} GB" in page and f"refused under {look.CLOCK_MHZ:,} MHz" in page and f"--floor {look.CLOCK_MHZ} " in script
    assert f"torch {look.TORCH}, Triton {look.TRITON}" in page and all(w.lower() in page for w in (look.FITS, look.TIGHT, look.FULL, look.UNREAD))
    for arm, gb in look.LIMITS.items():
        assert f"| {arm} | {'one node' if look.NODE[arm] else TODAY} | {'not set, the default' if gb is None else gb} |" in page
    assert [look.arm_of(t) for t in (*look.GATES, *look.DRAWS)] == ["S", "S", "N", "N230", "S", "N", "N230"]
    assert all(len(t[w]) == look.LAYERS and t[w] == sorted(t[w], reverse=True) for t in look.TABLE.values() for w in ("first", "later")) and set(look.TABLE) == {"N230"} and f"difference under {look.TIME_COUNTS:.0%} of a step".replace("%", " %") in page
