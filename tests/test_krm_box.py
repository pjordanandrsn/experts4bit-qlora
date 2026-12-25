# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KRM's box side, rehearsed on a CPU before a card is rented: bench/krm/krm_run.sh itself, in lane KBR's sandbox (tests/test_kbr_box.py and, below it, lanes
KBL's and KML's say what is real there and what stands in), through its exits.

Beside that a card's streams stand in: on a CPU a copy is over when it was called, so who waits for whom is checked by itself (``test_who_waits_for_whom``).

This file is also the sandbox's python: ``python test_krm_box.py --box-python <arguments>``."""
import contextlib
import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KRM, HERE = ROOT / "bench" / "krm", Path(__file__).resolve()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(Path(path).parent))
    return mod


if "--box-python" in sys.argv:                             # the module below imports pytest where it is not the sandbox's python itself
    import unittest.mock
    with unittest.mock.patch.dict(sys.modules, {"pytest": unittest.mock.MagicMock()}):
        kbrbox = _load("krm_kbr_box_tests", ROOT / "tests" / "test_kbr_box.py")
else:
    kbrbox = _load("krm_kbr_box_tests", ROOT / "tests" / "test_kbr_box.py")
kmlbox = kbrbox.kmlbox
LAYERS, STEPS, ACCUM = kbrbox.LAYERS, kbrbox.STEPS, kbrbox.ACCUM


# -- the sandbox's python ------------------------------------------------------------------------------------------------------------------------------
class Stream:
    def wait_stream(self, other):
        pass


def _arm(argv, _kbr=kbrbox._arm):
    """Lane KBR's stand-in for one process, told of this setting's cases and receipts alone."""
    setting = Path(argv[argv.index("--out") + 1]).name
    os.environ["KML_CASE"] = json.dumps({k: [t.partition("/")[2] for t in v if t.startswith(f"{setting}/")] if isinstance(v, list) else v
                                         for k, v in json.loads(os.environ.get("KML_CASE", "{}")).items()})
    if os.environ.get("KML_REPLAY"):
        os.environ["KML_REPLAY"] += f"/{setting}"
    import torch
    main = Stream()
    torch.cuda.Stream, torch.cuda.current_stream, torch.cuda.stream = Stream, lambda *a: main, lambda s: contextlib.nullcontext()
    torch.Tensor.pin_memory, torch.Tensor.record_stream = lambda self: self, lambda self, s: None
    from transformers.integrations import sdpa_attention
    sdpa_attention._is_torch_mps_available = False         # a Mac's own card would copy the keys and values itself: here a card is asked, as on the box
    return _kbr(argv)


def _box_python(argv):
    bare = argv[1:] if argv[0] == "-u" else argv
    kbrbox._arm = _arm
    if Path(bare[0]).name == "krm_reduce.py":
        import runpy
        sys.path.insert(0, os.getcwd())
        sys.argv = bare
        runpy.run_path(bare[0], run_name="__main__")
        return 0
    if Path(bare[0]).name == "krm_box.py":                 # lane KBR's sandbox prepares its own helper for each command. This lane's has the same parts
        real = kbrbox._load
        kbrbox._load = lambda name, path: real("krm_box", path.with_name("krm_box.py")) if name == "kbr_box" else real(name, path)
        bare[0] = "kbr_box.py"
    return kbrbox._box_python(argv)


if __name__ == "__main__":
    assert sys.argv[1] == "--box-python"
    sys.path.pop(0)                                        # tests/, which a box's python doesn't have
    try:
        sys.exit(_box_python(sys.argv[2:]))
    except SystemExit as e:
        raise SystemExit(e.code) from None

import pytest  # noqa: E402

torch = pytest.importorskip("torch")
red, box = _load("krm_reduce", KRM / "krm_reduce.py"), _load("krm_box", KRM / "krm_box.py")
tiny, limits, alike = kbrbox.tiny, kbrbox.limits, kbrbox.fitted      # the model, and a limit under which the lengths keep 0 to 3 of its layers
PINS = "a" * 40, "b" * 40
WARM, UNPROFILED = 2, STEPS - 3                            # of the tiny run


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Sandbox(kbrbox.Sandbox):
    def __init__(self, at, tiny=None, like=None, decided=True):
        super().__init__(at, tiny, like)
        for f in box.FILES:
            if f.startswith("bench/krm/"):
                shutil.copy(ROOT / f, self.w)
        (at / "bin" / "python3").write_text(f'#!/bin/sh\nexec "{sys.executable}" "{HERE}" --box-python "$@"\n')
        self.edit("krm_run.sh", ("/root/", f"{at}/root/"))
        self.edit("krm_reduce.py", ("PIECES, PIECE = 48, 27_189_760", "PIECES, PIECE = 3, 4096"), ("BACK_AFTER = 16", "BACK_AFTER = 1"),
                  ("FIRST, UNPROFILED = 10, 57", f"FIRST, UNPROFILED = {WARM}, {UNPROFILED}"), ("LONG = 870", "LONG = 60"))
        self.edit("krm_reduce.py", (f'E4B_SHA, GNF4_SHA, PLAN = "{red.E4B_SHA}", "{red.GNF4_SHA}"', f'E4B_SHA, GNF4_SHA, PLAN = "{PINS[0]}", "{PINS[1]}"'))
        if decided and red.OPEN:
            self.edit("krm_reduce.py", (f"OPEN = {json.dumps(list(red.OPEN)).replace('[', '(').replace(']', ',)')}", "OPEN = ()"))
        for f, sha in box.FILES.items():                   # the digests of lane KBR's files as this sandbox has them
            if f.startswith("bench/kbr/"):
                self.edit("krm_box.py", (sha, _sha(self.w / Path(f).name)))
        if like and like.w.joinpath("krm_layers.json").exists():
            shutil.copy(like.w / "krm_layers.json", self.w)
            self.edit("krm_reduce.py", (f"SETTINGS = {json.dumps(red.SETTINGS)}", f"SETTINGS = {json.dumps(like.limits)}"))
            self.limits = like.limits

    def run(self, replay=None, env=None, **case):
        env = self.env(KML_CASE=json.dumps(case), **({"KML_REPLAY": str(replay)} if replay else {}), **(env or {}))
        p = subprocess.run(["bash", "krm_run.sh"], cwd=self.w, env=env, capture_output=True, text=True, timeout=1500)
        self.out, self.summary = p.stdout + p.stderr, (self.w / "summary.txt").read_text()
        assert (self.w / "TC1_EXIT_CODE.n0").read_text().strip() == str(p.returncode), self.out[-2000:]
        assert (self.w / "TP_DONE.n0").exists() and (self.w / "TC1_SUCCESS.n0").exists() == (p.returncode == 0)
        assert not (self.at / "root" / "kml-work").exists()
        return p.returncode

    def env(self, **more):
        return super().env(**{"E4B_SHA": PINS[0], "GNF4_SHA": PINS[1], **more})

    @property
    def reading(self):
        return self.read("krm_reading")

    def told(self):
        logs = [f"{f}: ...{f.read_text(errors='replace')[-1500:]}" for f in sorted((self.w / "draws").glob("*/*.log"), key=lambda f: f.stat().st_mtime)[-2:]]
        return "\n".join([self.summary[-3000:], json.dumps({k: self.reading.get(k) for k in ("verdict", "lost", "gradients")})[:4000] if (self.w / "draws" / "krm_reading.json").exists() else "", *logs])


@pytest.fixture(scope="module")
def fitted(alike, tiny, tmp_path_factory):
    """Lane KBR's fitted sandbox, whose limit is this lane's "now"; one a little above it, at which more layers are kept; and one at which all are at every length."""
    s = Sandbox(tmp_path_factory.mktemp("limits"), tiny, like=alike)
    now = float(alike.w.joinpath("kbl_reduce.py").read_text().split("LIMIT_GB = ")[1].split()[0])
    s.limits, tables = json.loads(kbrbox.kblbox._python(s, f"""
import json, krm_reduce as red, krm_layers
def at(room):
    red.SETTINGS = {{"now": {now!r}, "room": room, "all": {now!r} * 20}}
    return red.SETTINGS, krm_layers.tables({str(tiny)!r})
print(json.dumps(next(x for x in (at({now!r} * (1 + n / 200)) for n in range(1, 200)) if x[1]["room"]["later"][-1] > 1.1 * x[1]["now"]["later"][-1] > 0)))"""))
    (s.w / "krm_layers.json").write_text(json.dumps(tables))
    return s


def _same_clocks(s, full):
    s.edit("krm_run.sh", ('clock_log "draws/$set/gpuclk-$name.txt" &', f'cp {full.w}/draws/$set/gpuclk-$name.txt draws/$set/ & true &'))
    return s


@pytest.fixture(scope="module")
def full(tmp_path_factory, tiny, fitted):
    """Every gradient check and every draw for real."""
    s = Sandbox(tmp_path_factory.mktemp("full"), tiny, like=fitted)
    s.code = s.run()
    return s


def test_the_whole_run(full):
    assert full.code == 0, full.out[-3000:] + full.told()
    assert full.gated == list(red.GATES) and full.started == list(red.ORDER) and "draws: DONE" in full.summary, full.told()
    d = full.reading
    assert d["lost"] == {} and {s: {a: x["verdict"] for a, x in g.items()} for s, g in d["gradients"].items()} == {s: {"D": "PASS", "F": "PASS"} for s in red.SETTINGS}, full.told()
    # what three layers on a CPU take says nothing. That it is read, by one of the plan's answers, does
    assert d["verdict"].startswith((red.GO, red.SOME, red.STOP)) and d["verdict"] in full.summary and d["packages"]["experts4bit-qlora"] == PINS[0]


def test_each_setting_kept_what_its_limit_says(full, fitted):
    def kept(tag):
        return [n for _, n in full.record(tag)["kept_by_micro_batch"]]
    assert kept("all/F-1") == [LAYERS] * STEPS * ACCUM == kept("all/F-2")
    assert kept("now/F-1") == kept("now/F-2") and kept("room/F-1") == kept("room/F-2") and sum(kept("now/F-1")) < sum(kept("room/F-1")) < LAYERS * STEPS * ACCUM
    for tag in red.ORDER:
        assert full.record(tag)["kept_layers"] == {"limit_bytes": int(fitted.limits[red.split(tag)[0]] * 1e9), "layers": LAYERS, "arm": "F"}


def test_the_stand_ins_travelled_in_the_planned_steps(full):
    for tag in red.ORDER:
        m = full.record(tag)["moves"]
        want = {"room/F-1": list(range(2, STEPS + 1, 2)), "room/F-2": list(range(1, STEPS + 1, 2))}.get(tag, [])
        assert [x["step"] for x in m["steps"]] == want and m["late"] == [], (tag, m)
        assert not want or (m["pieces"], m["piece_bytes"], m["same_bytes"]) == (3, 4096, True)
        assert all(x[k] >= 0 for x in m["steps"] for k in ("out_ms", "back_ms", "waited_ms", "host_ms"))


def test_what_each_process_was_given(full):
    """Lane KBR's rules on it hold too, and they name every variable. The limit is in none: it is the folder's."""
    for tag in (*red.GATES, *red.ORDER):
        setting, name = red.split(tag)
        assert set(full.read(f"{setting}/start-{name}")["environment"]) >= {"E4B_SHA", "GNF4_SHA", "PYTORCH_CUDA_ALLOC_CONF"}
    given = [full.read(f"{s}/start-F-1")["environment"] for s in red.SETTINGS]
    assert given[0] == given[1] == given[2] and given[0]["KBL_KEEP"] == "F"
    prereg = {json.dumps(full.read(t).get("prereg")) for t in red.ORDER}
    assert len(prereg) == 1


# -- the other ends of a run ---------------------------------------------------------------------------------------------------------------------------
def test_a_draw_with_a_slow_clock_runs_once_more(tmp_path, tiny, full):
    s = _same_clocks(Sandbox(tmp_path, tiny, like=full), full)
    s.edit("krm_run.sh", (f'cp {full.w}/draws/$set/gpuclk-$name.txt draws/$set/ & true &', '{ if [ "$tag" = room/F-1 ] && [ ! -e slow ]; then : > slow; sed -E "s/^([0-9]+) [0-9]+/\\1 2400/" '
                          f'{full.w}/draws/$set/gpuclk-$name.txt > draws/$set/gpuclk-$name.txt; else cp {full.w}/draws/$set/gpuclk-$name.txt draws/$set/; fi; }} &'))
    assert s.run(replay=full.w / "draws") == 0, s.told()
    assert s.started == ["now/F-1", "room/F-1", "room/F-1", *red.ORDER[2:]], s.told()
    assert s.read("room/clock-F-1.first")["verdict"] == "REFUSE" and (s.w / "draws" / "room" / "F-1.first.json").exists() and s.reading["lost"] == {}, s.told()
    assert s.reading["verdict"] == full.reading["verdict"]


@pytest.mark.parametrize("case,started,says", [
    ({"dies": ["now/gate-D-again"]}, [], "INCOMPLETE"), ({"dies": ["all/gate-F"]}, [], "INCOMPLETE"), ({"dies": ["room/F-1"]}, ["now/F-1", "room/F-1"], "INCOMPLETE: room/F-1: "),
    ({"oom": ["all/F-1"]}, ["now/F-1", "room/F-1", "all/F-1"], "INCOMPLETE: all/F-1: ")])
def test_a_check_or_a_draw_that_is_lost_ends_the_run(tmp_path, tiny, full, case, started, says):
    s = _same_clocks(Sandbox(tmp_path, tiny, like=full), full)
    assert s.run(replay=full.w / "draws", **case) == 0 and "draws: STOP" in s.summary, s.told()
    assert (s.started if started else (s.w / "draws" / "draws-started.txt").exists()) == (started or False) and s.reading["verdict"].startswith(says), s.told()


def test_the_deadline_cuts_the_draws_and_what_ran_is_scored(tmp_path, tiny, full):
    s = Sandbox(tmp_path, tiny, like=full)
    assert s.run(replay=full.w / "draws", env={"TC1_DEADLINE_EPOCH": str(int(time.time()) + 400)}) == 12
    assert "CUT" in s.summary and s.reading["verdict"].startswith("INCOMPLETE") and "arm now/gate-D" not in s.calls


@pytest.mark.parametrize("code,why,env,case", [
    (78, "E4B_SHA", {"E4B_SHA": "0" * 40}, {}), (78, "KRM_LIMIT", {"KRM_LIMIT": "24"}, {}), (78, "KBL_KEEP", {"KBL_KEEP": "F"}, {}), (13, "free disk", {}, {"disk": 80}), (18, "at most 19", {}, {"mops": 19.01})])
def test_a_box_that_is_refused_costs_no_install(tmp_path, code, why, env, case):
    s = Sandbox(tmp_path)
    assert s.run(env=env, **case) == code and why in s.summary, s.out[-2000:]
    assert "pip" not in s.calls and "fetch" not in s.calls


def test_a_kit_with_an_open_pin_does_not_run(tmp_path):
    s = Sandbox(tmp_path, decided=False)
    if not red.OPEN:
        s.edit("krm_reduce.py", ("OPEN = ()", 'OPEN = ("E4B_SHA",)'))
    assert s.run() == 78 and "still open" in s.summary and "door" not in s.calls


@pytest.mark.parametrize("name", ["kbr_box.py", "kbr_hook.py", "kbr_reduce.py", "kbl_hook.py", "kml_box.py", "tc1_trainer_arm.py"])
def test_a_changed_file_is_refused(tmp_path, name):
    s = Sandbox(tmp_path)
    (s.w / name).write_text((s.w / name).read_text() + "\n")
    assert s.run() == 78 and f"{name} is " in s.summary and "pip" not in s.calls


def test_a_package_with_another_table_is_refused_before_the_model_is_fetched(tmp_path, tiny, fitted):
    s = Sandbox(tmp_path, tiny, like=fitted)
    table = json.loads((s.w / "krm_layers.json").read_text())
    table["room"]["later"][0] += 1
    (s.w / "krm_layers.json").write_text(json.dumps(table))
    assert s.run() == 9 and "keeps other numbers of layers" in s.summary and "kbr_box.py fetch" not in s.calls, s.summary


# -- the parts by themselves ---------------------------------------------------------------------------------------------------------------------------
def test_the_table_is_the_package_s_and_now_is_lane_kbl_s():
    p = subprocess.run([sys.executable, str(KRM / "krm_layers.py"), str(ROOT / "tests" / "fixtures" / "topology_controls" / "qwen3-30b-a3b")], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": ":".join(str(ROOT / x) for x in ("", "bench/kbr", "bench/kbl", "bench/kml", "bench/common"))})
    assert json.loads(p.stdout) == red.TABLES, p.stderr[-2000:]
    assert red.TABLES["now"] == red.kbl.TABLE["F"] and red.SETTINGS["now"] == red.kbl.LIMIT_GB
    assert red.TABLES["now"]["later"][-1] < red.TABLES["room"]["later"][-1] < red.TABLES["all"]["later"][-1]


def test_what_is_staged_and_when_not(monkeypatch):
    monkeypatch.setattr(red, "OPEN", ())
    monkeypatch.setattr(box.red, "OPEN", ())
    names = [Path(f).name for f in box.stage(ROOT).split()]
    assert sorted(names) == sorted(Path(f).name for f in box.FILES if f not in box.kml.BY_THE_DRIVER) and len({Path(f).name for f in box.FILES}) == len(box.FILES)
    pinned = {f: sha for f, sha in box.FILES.items() if not f.startswith("bench/krm/")}
    assert all(pinned.values()) and sum(f.startswith("bench/kbr/") for f in pinned) == 4 and {f for f, sha in pinned.items() if _sha(ROOT / f) != sha} == set()


def _kbr_draw(tag):
    return json.loads(gzip.decompress((ROOT / "bench" / "kbr" / "receipts" / "kbr-5090-1-r2" / "draws" / f"{tag}.json.gz").read_bytes()))


def _six(room=(150.0, 160.0), every=190.0, copies=0.0, slow=0.0):
    """Six draws made from lane KBR's two of arm F: "room" is so many ms faster, its travelling steps take ``copies`` more, and its second draw is slower as a whole."""
    out = {}
    for tag in red.ORDER:
        setting, name = red.split(tag)
        r = _kbr_draw(name)
        less = {"now": 0.0, "room": room[int(name[-1]) - 1], "all": every}[setting] - slow * (tag == "room/F-2")
        own, went = r["arm_hook"]["record"]["own"], [s for s in range(1, 61) if red.travels(tag, s)]
        own["step_ms"] = [x - less + copies * (i + 1 in went) for i, x in enumerate(own["step_ms"])]
        r["arm_hook"]["record"]["moves"] = {"steps": [{"step": s, "out_ms": 50.0, "back_ms": 50.0, "waited_ms": copies, "host_ms": 3.0} for s in went], "late": [],
                                            **({"pieces": red.PIECES, "piece_bytes": red.PIECE, "same_bytes": True} if went else {})}
        out[tag] = r
    return out


@pytest.mark.parametrize("copies,slow", [(0.0, 0.0), (18.0, 0.0), (40.0, 25.0)])
def test_the_copies_are_told_from_the_room_and_from_a_slower_draw(copies, slow):
    """On the lengths and the scatter of lane KBR's real steps."""
    n, none = red.numbers(_six(copies=copies, slow=slow)), red.numbers(_six())
    assert n["copies_ms"] - none["copies_ms"] == pytest.approx(copies, abs=1e-6) and abs(none["copies_ms"]) < 10
    saved = [a - b for a, b in zip(none["saved_ms"]["room"], n["saved_ms"]["room"])]
    assert saved == pytest.approx([0.0, slow], abs=1e-6) and n["saved_ms"]["all"] == pytest.approx([190.0, 190.0]) and n["out_gb_a_second"] == pytest.approx(26.1, abs=0.1)
    assert n["long_micro_batches"] == 44 and n["card_ms_a_position_when_long"]["all"] == n["card_ms_a_position_when_long"]["now"]


def test_the_plan_s_three_answers():
    def says(room, copies=0.0, pace=0.45):
        return red.decide({"saved_ms": {"room": room}, "copies_ms": copies, "card_ms_a_position_when_long": {"all": pace}})
    assert says([100.0, 160.0]) == says([100.0, 100.0], 25.0) == red.GO
    assert says([99.9, 160.0]) == says([100.0, 160.0], 25.1) == says([60.0, 60.0]) == red.SOME
    assert says([59.9, 160.0]) == says([160.0, 59.9], 30.0) == red.STOP
    assert says([100.0, 160.0], pace=0.501) == f"{red.GO}. ALSO {red.REDO}" and says([100.0, 160.0], pace=0.5) == red.GO


def test_which_host_may_be_set_beside_lane_kbr_s():
    def says(cpu="AMD EPYC 7702P 64-Core Processor", now=(1740.0, 1789.0)):
        return red.unlike_kbr({"cpu": cpu}, {"ms_a_step": {"now/F-1": now[0], "now/F-2": now[1]}})
    box = json.loads((ROOT / "bench" / "kbr" / "receipts" / "kbr-5090-1-r2" / "draws" / "box.json").read_text())
    assert red.unlike_kbr(box, red.numbers(_six())) == [] and [round(red.numbers(_six())["ms_a_step"][f"now/F-{n}"], 1) for n in (1, 2)] == list(red.KBR_MS)
    for same in ("7232P 8", "7402 24", "7F32 8", "7H12 64", "7B12 64", "7K62 48", "7R32 48", "7V12 64"):
        assert says(f"AMD EPYC {same}-Core Processor") == [], same
    for other in ("AMD EPYC 7763 64-Core Processor", "AMD EPYC 7C13 64-Core Processor", "AMD EPYC 7551P 32-Core Processor", "AMD EPYC 9654 96-Core Processor",
                  "AMD Ryzen 9 7950X 16-Core Processor", "Intel(R) Xeon(R) Platinum 8260 CPU @ 2.40GHz", None):
        assert len(says(other)) == 1 and "another generation" in says(other)[0], other
    assert says(now=(1690.0, 1839.0)) == [] and len(says(now=(1689.9, 1740.0))) == len(says(now=(1740.0, 1839.1))) == 1 and len(says(None, (1500.0, 1500.0))) == 2


def test_another_kind_of_host_changes_no_answer_and_is_said_beside_it(monkeypatch):
    monkeypatch.setattr(red, "unsound", lambda *a: [])
    monkeypatch.setattr(red.kbr, "wrong_box", lambda *a: [])
    monkeypatch.setattr(red.kml, "clock_fault", lambda r: [])
    checks = {s: {"D": {"verdict": "PASS"}, "F": {"verdict": "PASS"}} for s in red.SETTINGS}
    said = [red.verdict(_six(), checks, {"cpu": cpu}, "") for cpu in ("AMD EPYC 7702P 64-Core Processor", "Intel(R) Xeon(R) Gold 6240 CPU @ 2.60GHz")]
    answer = red.decide(red.numbers(_six()))               # lane KBR's own pace is over 0.50 ms where layers run again, so it says so too
    assert answer.startswith(red.GO) and said[0]["verdict"] == answer and said[0]["not_beside_lane_kbr"] == []
    assert said[1]["verdict"].startswith(f"{answer}. NOT TO BE SET AGAINST 1.45 S: the processor") and len(said[1]["verdict"]) < 500      # the summary keeps 600 characters of it


def test_stand_ins_that_did_not_travel_as_planned_lose_the_draw():
    six = _six()
    assert {t: red.wrong_moves(t, r) for t, r in six.items()} == {t: [] for t in red.ORDER}
    m = six["room/F-1"]["arm_hook"]["record"]["moves"]
    for key, value in (("steps", m["steps"][1:]), ("late", [4]), ("same_bytes", False), ("pieces", 47)):
        r = _six()["room/F-1"]
        r["arm_hook"]["record"]["moves"][key] = value
        assert len(red.wrong_moves("room/F-1", r)) == 1, key
    assert red.wrong_moves("now/F-1", six["room/F-1"]) and red.wrong_moves("room/F-2", six["room/F-1"]) and red.wrong_moves("room/F-1", six["now/F-1"])


def test_who_waits_for_whom(tmp_path):
    """The hook's stand-ins on a model of 20 layers and four micro-batches a step, with streams that write down what they are asked."""
    code = """
import json, types, torch
import krm_reduce as red
red.PIECES, red.PIECE = 2, 64
import krm_hook as h
told = []
class S:
    def __init__(self, name="side"): self.name = name
    def wait_stream(self, o): told.append(f"{self.name} waits for {o.name}")
class On:
    def __init__(self, s): self.s = s
    def __enter__(self): now.append(self.s)
    def __exit__(self, *_): now.pop()
class Event:
    def __init__(self, enable_timing): pass
    def record(self): told.append(f"mark on {now[-1].name}")
    def elapsed_time(self, o): return 1.0
now = [S("main")]
cuda = types.SimpleNamespace(Stream=S, current_stream=lambda: now[-1], stream=On, Event=Event, synchronize=lambda: None)
torch.Tensor.pin_memory = lambda self: self
torch.Tensor.record_stream = lambda self, s: told.append(f"held for {s.name}: {self.untyped_storage().nbytes()}")
class Layer(torch.nn.Linear):
    def forward(self, x): return super().forward(x)
class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module(); self.model.layers = torch.nn.ModuleList(Layer(4, 4) for _ in range(20))
    def forward(self, x):
        for n, layer in enumerate(self.model.layers):      # every third layer is kept, the others run again
            x = layer(x) if n % 3 == 0 else torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=True)
        return x
h.kml.decoder_layers = lambda m: list(m.model.layers)
def run(tag, accum=4, steps=3):
    del told[:]
    model = Model(); opt = torch.optim.SGD(model.parameters(), lr=0.1)
    t = h.Travel(types.SimpleNamespace(out="draws/" + tag.split("/")[0], tag=tag.split("/")[1], accum=accum), model, cuda)
    at, over, back = [], [], t._back
    t._back = lambda: (over.append(t.done), back())
    for i in range(steps):
        t.next_step(i)
        for k in range(accum):
            y = model(torch.ones(1, 4, requires_grad=True)); at.append((i + 1, k + 1, "forward", t.away)); y.sum().backward(); at.append((i + 1, k + 1, "backward", t.away))
        with torch.no_grad(): model(torch.ones(1, 4))
        opt.step()
    return dict(told=list(told), over=over, at=[x for x in at if x[3]], moves=t.close())
print(json.dumps([run("room/F-1"), run("room/F-2"), run("now/F-1"), run("room/F-1", accum=1, steps=2)]))
"""
    p = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": ":".join(str(ROOT / x) for x in ("bench/krm", "bench/kbr", "bench/kbl", "bench/kml", "bench/common", "bench/tc1", ""))})
    assert p.returncode == 0, p.stderr[-3000:]
    first, second, now, one = json.loads(p.stdout.splitlines()[-1])
    trip = ["side waits for main", "mark on side", "mark on side", "held for side: 64", "held for side: 64",      # out: after what wrote them, their memory held until it is through
            "side waits for main", "mark on side", "mark on side",                                              # back: into memory that the backward may still use
            "mark on main", "main waits for side", "mark on main"]                                              # the update
    assert first["told"] == trip and second["told"] == trip * 2 and now["told"] == [] and one["told"] == trip
    # before 16 layers are over there may be no room for them, kept or not
    assert (first["over"], second["over"], now["over"], one["over"]) == ([red.BACK_AFTER], [red.BACK_AFTER] * 2, [], [red.BACK_AFTER])
    # away from the first micro-batch's forward on, and back before the last one's backward is over
    assert [x[:3] for x in first["at"]] == [[2, k, w] for k in (1, 2, 3, 4) for w in ("forward", "backward")][:-1]
    assert [x["step"] for x in first["moves"]["steps"]] == [2] and [x["step"] for x in second["moves"]["steps"]] == [1, 3] and now["moves"] == {"steps": [], "late": []}
    assert first["moves"]["same_bytes"] is True and first["moves"]["late"] == [] == one["moves"]["late"]
