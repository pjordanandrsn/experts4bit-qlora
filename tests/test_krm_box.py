# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KRM's box side, rehearsed on a CPU before a card is rented: bench/krm/krm_run.sh itself, in lane KBR's sandbox (tests/test_kbr_box.py and, below it, lanes
KBL's and KML's say what is real there and what stands in), through its exits.

Beside that a card's streams stand in: on a CPU a copy is over when it was called, so who waits for whom is checked by itself. That and the rules are in
tests/test_krm.py, which runs beside this file.

This file is also the sandbox's python: ``python test_krm_box.py --box-python <arguments>``."""
import contextlib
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
    # what three layers on a CPU take says nothing. That it is read, by one of the plan's lines, does
    assert d["verdict"].startswith((red.GO, red.SOME, red.STOP, red.SLOW, red.QUICK)) and d["verdict"] in full.summary and d["packages"]["experts4bit-qlora"] == PINS[0]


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
    ({"dies": ["now/gate-D-again"]}, [], f"{red.CHECKS['NOT RUN']}: D ("), ({"dies": ["all/gate-F"]}, [], f"{red.CHECKS['NOT RUN']}: F in all ("), ({"dies": ["room/F-1"]}, ["now/F-1", "room/F-1"], "INCOMPLETE: room/F-1: "),
    ({"oom": ["all/F-1"]}, ["now/F-1", "room/F-1", "all/F-1"], f"{red.NO_ROOM}: all/F-1 out of memory in the ")])
def test_a_check_or_a_draw_that_is_lost_ends_the_run(tmp_path, tiny, full, case, started, says):
    s = _same_clocks(Sandbox(tmp_path, tiny, like=full), full)
    assert s.run(replay=full.w / "draws", **case) == 0 and "draws: STOP" in s.summary, s.told()
    assert (s.started if started else (s.w / "draws" / "draws-started.txt").exists()) == (started or False) and s.reading["verdict"].startswith(says), s.told()


def test_the_deadline_cuts_the_draws_and_what_ran_is_scored(tmp_path, tiny, full):
    s = Sandbox(tmp_path, tiny, like=full)
    assert s.run(replay=full.w / "draws", env={"TC1_DEADLINE_EPOCH": str(int(time.time()) + 400)}) == 12
    assert "CUT" in s.summary and s.reading["verdict"].startswith("INCOMPLETE") and "arm now/gate-D" not in s.calls


def test_a_package_with_another_table_is_refused_before_the_model_is_fetched(tmp_path, tiny, fitted):
    s = Sandbox(tmp_path, tiny, like=fitted)
    table = json.loads((s.w / "krm_layers.json").read_text())
    table["room"]["later"][0] += 1
    (s.w / "krm_layers.json").write_text(json.dumps(table))
    assert s.run() == 9 and "keeps other numbers of layers" in s.summary and "kbr_box.py fetch" not in s.calls, s.summary


def test_the_scorer_on_the_run_s_own_receipts(tmp_path, full):
    """What the rules make of the whole run when one thing in its folder is another. Each reads an edited copy as the box script would have it read."""
    code = f"""
import hashlib, json, pathlib, shutil
import krm_reduce as red
def scored(name, change=lambda at: None):
    at = pathlib.Path({str(tmp_path)!r}) / name
    shutil.copytree("draws", at)
    change(at)
    return red.verdict(red.receipts(at), red.said(at), red.kml._read(at / "box.json"), hashlib.sha256(pathlib.Path(red.PLAN).read_bytes()).hexdigest(), red.receipts(at, ".first"), red.kbr.started(at, "draws"))["verdict"]
def edited(f, change):
    def edit(at):
        doc = json.loads((at / f).read_text())
        change(doc)
        (at / f).write_text(json.dumps(doc))
    return edit
def full(where, more):
    def change(r):
        h = r["arm_hook"]["record"]
        h[where] = {{"slots": h[where]["slots"], "out_of_memory": "CUDA out of memory", "outside_the_allocator": max(e["outside_the_allocator"] for e in h["edges"]) + more, "passes": []}}
    return change
out = {{"as it is": scored("as-it-is"), "no starts": scored("no-starts", lambda at: (at / "draws-started.txt").unlink()),
       "no last start": scored("no-last-start", lambda at: (at / "draws-started.txt").write_text("\\n".join(red.ORDER[:-1]))),
       "clock": scored("clock", edited("now/clock-F-2.json", lambda d: d.update(verdict="REFUSE")))}}
for t in red.ORDER:
    f, n = t + ".json", t.replace("/", "-")
    out[t] = [scored(n + "-long", edited(f, full("longest_micro_batch", 0))), scored(n + "-held", edited(f, full("longest_micro_batch", 5 * 10 ** 9))), scored(n + "-third", edited(f, full("third_micro_batch", 0)))]
    folder = pathlib.Path({str(tmp_path)!r}) / (n + "-long")
    out[t].append(red.next_one(list(red.GATES), list(red.ORDER[:red.ORDER.index(t) + 1]), red.said(folder), red.receipts(folder)))
print(json.dumps(out))"""
    out = json.loads(kbrbox.kblbox._python(full, code))
    assert out["as it is"] == full.reading["verdict"] and out["clock"].startswith("INCOMPLETE: now/F-2: card clock REFUSE")
    assert out["no starts"] == f"VOID: receipts of {', '.join(red.ORDER)}, whose start nobody wrote down" and out["no last start"].startswith("VOID: receipts of now/F-2, whose")
    for t in red.ORDER:
        fits_not, held, third, then = out[t]
        assert fits_not == f"{red.NO_ROOM}: {t} ran the timed steps, but not the longest micro-batch that the text can form", (t, fits_not)
        assert held.startswith(f"INCOMPLETE: {t}: ran the timed steps, but not the longest") and "bytes outside the allocator" in held, (t, held)
        assert third.startswith(f"INCOMPLETE: {t}: out of memory at third micro batch, and it is not known why") and then == "STOP", (t, third, then)
