# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBS's repeat on the commits that go out (bench/kbs3, KBS-PREREG-AMENDMENT-3.md): lane KBS's kit and comparison with other pins, another plan and other runs' names, and nothing else.
What the kit does on a box is covered by tests/test_kbr.py and tests/test_kbr_box.py, the comparison by tests/test_kbs.py."""
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KBS = ROOT / "bench" / "kbs"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


base = _load("kbs3_kbs_tests", ROOT / "tests" / "test_kbs.py")            # its made-up machines, on this repeat's scorers and plan
old, old_beside = base.pins, base.beside
kbs3 = _load("kbs3_tested", ROOT / "bench" / "kbs3" / "kbs3.py")
pins, beside = kbs3.repeat()
passing = base.kit.passing
OF, NEW = "kbs-5090-3", "kbs-5090-4"
PLAN = pins.PLAN.read_text(encoding="utf-8")


def _stand_ins(name, scorer):
    kit = _load(name, ROOT / "tests" / "test_kbr.py")
    kit.red = kit.theirs.red = pins.load(name + "_scorer", scorer)
    kit.theirs.red = kit.red.kbl
    return kit


three, four = _stand_ins("kbs3_of_the_class", pins.SCORER), _stand_ins("kbs3_any", pins.SCORER_2)
DIGEST = hashlib.sha256(pins.PLAN.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _on_the_repeat(monkeypatch, passing):
    real = beside.scorers

    def scorers():
        (_, one), (a, two), (b, second) = real()
        assert [Path(x.__file__) for x in (a, b)] == [pins.SCORER, pins.SCORER_2]
        return (base.kit.red, one), (three.red, two), (four.red, second)
    monkeypatch.setattr(beside, "scorers", scorers)
    monkeypatch.setattr(base, "beside", beside)
    monkeypatch.setattr(base, "_of", lambda run: (base.kit, base.PLANS["kbr"]) if run.startswith("kbr") else (four if run.startswith(NEW) else three, DIGEST))


def _run(*argv, **more):
    return subprocess.run([sys.executable, "-B", *map(str, argv)], cwd=more.pop("cwd", ROOT), capture_output=True, text=True, **more)


def _staged(*side):
    p = _run("bench/kbs3/kbs3.py", "stage", ".", *side)
    assert p.returncode == 0, p.stderr
    return p.stdout.split()


def _git(*argv):
    return subprocess.run(["git", "-C", str(ROOT), *argv], capture_output=True, text=True)


def test_the_kit_is_lane_kbs_s_but_for_the_pins_and_the_plan():
    pins.held()
    a, b, c = (f.read_text(encoding="utf-8").splitlines() for f in (old.SCORER, pins.SCORER, pins.SCORER_2))
    assert [(x, y) for x, y in zip(a, b, strict=True) if x != y] == [(x[1], y[1]) for x, y in zip(old.LINES, kbs3.LINES, strict=True)] and len(kbs3.LINES) == 3
    assert [(x, y) for x, y in zip(b, c, strict=True) if x != y] == [old.LINE_2] == [pins.LINE_2]
    before, now = _run("bench/kbs/kbs_kit.py", "stage", ".").stdout.split(), _staged()
    assert [(x, y) for x, y in zip(before, now, strict=True) if x != y] == [("bench/kbs/kbr_reduce.py", "bench/kbs3/kbr_reduce.py"), ("bench/kbs/KBS-PREREG.md", "bench/kbs/KBS-PREREG-AMENDMENT-3.md")]
    assert [(x, y) for x, y in zip(now, _staged("2"), strict=True) if x != y] == [("bench/kbs3/kbr_reduce.py", "bench/kbs4/kbr_reduce.py")]


def test_lane_kbs_s_own_modules_stay_as_they_are():
    assert (old.SCORER, old.PLAN) == (KBS / "kbr_reduce.py", KBS / "KBS-PREREG.md") and old_beside.SIDES == ("kbs-5090-1", "kbs-5090-2") and old_beside.kbs_kit is old is sys.modules["kbs_kit"]
    old.held()


def test_the_plan_names_these_bytes_and_these_commits():
    for f in (pins.SCORER, pins.SCORER_2):
        assert PLAN.count(f"`{hashlib.sha256(f.read_bytes()).hexdigest()}`") == 1, f
    was, now = base.kit2.red, three.red
    for name in ("E4B_SHA", "GNF4_SHA"):
        assert re.search(rf"^\| .*\| `{getattr(was, name)}` \| `{getattr(now, name)}` \|$", PLAN, re.M), name
    low, high = now.DRIVERS
    assert f"driver {low} to {high - 1}, a power limit of at least 520 W" in PLAN and "1e09edbe985b7e1f883adbe843b778dca422c8ffbbb16a1b9843df98cadc42ec" in PLAN and not now.OPEN
    for run in (OF, NEW):
        assert PLAN.count(f"`{run}`") >= 3 and kbs3.SIDES == (OF, NEW)


def test_the_package_is_the_one_of_the_pin():
    """The pin is a commit below the one that holds this file, so the package in this tree has to be the pin's, or the box reads another code than the one that goes out."""
    was, now = re.search(r"^\| its package tree \| `([0-9a-f]{40})` \| `([0-9a-f]{40})` \|$", PLAN, re.M).groups()
    if any(_git("cat-file", "-e", f"{x.E4B_SHA}^{{commit}}").returncode for x in (base.kit2.red, three.red)):
        pytest.skip("this checkout does not hold the pinned commits")
    assert [_git("rev-parse", f"{x.E4B_SHA}:experts4bit_qlora").stdout.strip() for x in (base.kit2.red, three.red)] == [was, now]


@pytest.mark.parametrize("side,mops,code", [((), 18.5, 0), ((), 19.01, 18), (("2",), 18.5, 0), (("2",), 31.0, 0)])
def test_the_box_s_own_check_and_door(tmp_path, side, mops, code):
    for f in [*_staged(*side), "bench/tc1/tc1_arm.py", "bench/tp4/tp4_alpaca.py"]:
        shutil.copy(ROOT / f, tmp_path)
    (tmp_path / "draws").mkdir()

    def env(red):
        return {"PATH": "/usr/bin:/bin", "E4B_SHA": red.E4B_SHA, "GNF4_SHA": red.GNF4_SHA}
    good, bad = (_run("kbr_box.py", "check", cwd=tmp_path, env=env(r)) for r in (three.red, base.kit2.red))
    assert good.returncode == 0 and f"e4b {three.red.E4B_SHA} gnf4 {three.red.GNF4_SHA}" in good.stdout, good.stdout + good.stderr
    assert bad.returncode == 78 and (tmp_path / "bench/kbr" / pins.PLAN.name).read_bytes() == pins.PLAN.read_bytes()
    show = f"""import json, sys, kbr_box as b
b._before["door"] = lambda *a: (b.DRAWS / "box.json").write_text(json.dumps(dict(single_thread_mops={mops}))) and "in"
b.red.PYTHON = sys.version_info[:2]
print(b.PLAN)
try:
    b.door()
except b.Refused as e:
    sys.exit(18 if 18 in e.args or getattr(e, "code", 0) == 18 else 1)"""
    p = _run("-c", show, cwd=tmp_path, env=env(three.red))
    assert p.returncode == code and p.stdout.strip() == f"bench/kbr/{pins.PLAN.name}", p.stdout + p.stderr


@pytest.mark.parametrize("f3,f4,start,door,says", [
    ((1850.0, 1870.0), (1150.0, 1140.0), 30.5, 32.7, "FASTER"), ((1850.0, 1870.0), (1700.0, 1710.0), 18.5, 18.5, "CLEARED"), ((1850.0, 1925.0), (1150.0, 1140.0), 30.5, 32.7, "HELD"),
    ((1850.0, 1870.0), (1930.0, 1140.0), 30.5, 32.7, "HELD"), ((1850.0, 1870.0), (1150.0, 1140.0), 14.9, 32.7, "OPEN")])
def test_what_the_two_boxes_say(tmp_path, f3, f4, start, door, says):
    kit = base.kit
    first = base._machine(tmp_path, base.FIRST, "GPU-1", kit._times(F=(1800.0, 1810.0)))
    a = base._machine(tmp_path, OF + "-r1", "GPU-2", kit._times(F=f3))
    b = base._machine(tmp_path, NEW, "GPU-3", kit._times(F=f4), start=start, box={"single_thread_mops": door})
    doc = beside.three(first, a, b)[0]
    assert doc["says"] == getattr(beside, says) and doc["rules"] == kbs3.RULES == doc["one"]["rules"] == doc["two"]["rules"]
    assert [doc[k]["second"]["commits"] for k in ("one", "two")] == [{"experts4bit-qlora": three.red.E4B_SHA, "grouped-nf4-gemm": three.red.GNF4_SHA}] * 2
    with pytest.raises(beside.Refused, match="is not a run of kbs-5090-3"):
        beside.three(first, b, a)


def test_the_command_judges_a_host_and_refuses_what_it_does_not_know(tmp_path):
    a = base._machine(tmp_path, OF, "GPU-2", judged=False)
    p = _run("bench/kbs3/kbs3.py", "host", a)
    assert p.returncode == 0 and p.stdout.strip().endswith("OF THE CLASS AT ITS START AND AT ITS DOOR: YES") and json.loads((a / "tc1/kbs_host.json").read_text())["run"] == OF
    assert _run("bench/kbs3/kbs3.py", "show").stdout.count("+ ") == 4 and _run("bench/kbs3/kbs3.py").returncode == _run("bench/kbs3/kbs3.py", "stage", ".", "3").returncode == 2
