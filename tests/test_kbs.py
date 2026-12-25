# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBS (bench/kbs): its kit, which is lane KBR's but for three lines, and one more on the second side, and the boxes side by side, on whole folders whose answer is known. What the kit does on
a box is covered by tests/test_kbr.py and tests/test_kbr_box.py."""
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


beside = _load("kbs_beside_tested", KBS / "kbs_beside.py")
pins = beside.kbs_kit
kit = _load("kbs_kbr_tests", ROOT / "tests" / "test_kbr.py")
kit2 = _load("kbs_kbr_tests_of_the_second", ROOT / "tests" / "test_kbr.py")      # the same stand-ins, on this lane's scorer
kit2.red = kit2.theirs.red = pins.load("kbs_scorer_of_the_second", pins.SCORER)
kit2.theirs.red = kit2.red.kbl
kit3 = _load("kbs_kbr_tests_of_the_third", ROOT / "tests" / "test_kbr.py")       # and on the second side's (amendment 2)
kit3.red = kit3.theirs.red = pins.load("kbs_scorer_of_the_third", pins.SCORER_2)
kit3.theirs.red = kit3.red.kbl
red, passing = kit.red, kit.passing
PLANS = {"kbr": pins.FILES["KBR-PREREG.md"], "kbs": hashlib.sha256(pins.PLAN.read_bytes()).hexdigest()}


def _of(run):
    """The stand-ins, and the plan that the box held, of this run."""
    return (kit, PLANS["kbr"]) if run.startswith("kbr") else (kit3 if run.startswith("kbs-5090-2") else kit2, PLANS["kbs"])


@pytest.fixture(autouse=True)
def _the_scorers_under_test(monkeypatch, passing):
    """The folders pass the gate as lane KBL's stand-ins do, so the comparison has to read them through the same modules."""
    real = beside.scorers

    def scorers():
        (_, one), (a, two), (b, three) = real()
        assert [Path(x.__file__) for x in (a, b)] == [pins.SCORER, pins.SCORER_2]
        return (kit.red, one), (kit2.red, two), (kit3.red, three)
    monkeypatch.setattr(beside, "scorers", scorers)


def _machine(home, run, card, change=lambda found: None, box=None, start=18.5, machine=None, judged=True, name=None, python=311):
    """A whole finished run: three checks, four draws, the verdict that the box wrote, and the record that names the run and its machine."""
    folder, (kit, plan) = home / run / "tc1" / "draws", _of(run)
    red = kit.red
    folder.mkdir(parents=True)
    (home / run / "receipt.json").write_text(json.dumps({"experiment_id": name or run, "environment": {"vast_machine_id": machine or f"machine of {run}"}}))
    if start is not None:
        (home / run / "host_facts.json").write_text(json.dumps({"cpu_loop_mops": start, "cpu_loop_python": python}))
    kit._checks(folder)
    found = {t: kit._receipt(t) for t in red.ORDER}
    change(found)
    for r in found.values():
        r["env"]["host"] = {k: v for k, v in {**((r.get("env") or {}).get("host") or {}), "uuid": card}.items() if v is not None}
    kit._run(folder, {t: (lambda tag, r=found.get(t): r) for t in red.ORDER})                    # a draw that is gone leaves no receipt
    (folder / "box.json").write_text(json.dumps({**kit.BOX, "plan_sha256": plan, **(box or {})}))
    doc = red.verdict(red.receipts(folder), red.gradients(folder), red.kml._read(folder / "box.json"), plan, red.receipts(folder, ".first"), red.started(folder, "draws"))
    (folder / "kbr_verdict.json").write_text(json.dumps(doc))
    if judged and start and python == 311:
        (home / run / "tc1" / "kbs_host.json").write_text(json.dumps(beside.host(home / run)))
    return home / run


FIRST, SECOND, THIRD = "kbr-5090-1-r2", "kbs-5090-1", "kbs-5090-2"
SLOW, FAST = kit._times(F=(1930.0, 1800.0)), kit._times(F=(1850.0, 1870.0))


@pytest.fixture
def first(tmp_path):
    return _machine(tmp_path, FIRST, "GPU-1", kit._times(F=(1800.0, 1810.0)))


def _both(first, second):
    return beside.beside(first, second)[0]


def _git(*argv):
    return subprocess.run(["git", "-C", str(ROOT), *argv], capture_output=True, text=True)


def test_the_kit_is_the_registered_one_but_for_three_lines_and_the_plan_says_so():
    pins.held()
    plan = pins.PLAN.read_text(encoding="utf-8")
    for name, want in pins.FILES.items():
        assert hashlib.sha256((ROOT / "bench" / "kbr" / name).read_bytes()).hexdigest() == want and f"| `{name}` | `{want}` |" in plan, name
    old, new = ((d / "kbr_reduce.py").read_text().splitlines() for d in (ROOT / "bench" / "kbr", KBS))
    assert [(a, b) for a, b in zip(old, new, strict=True) if a != b] == list(pins.LINES) and len(pins.LINES) == 3
    for name in ("E4B_SHA", "GNF4_SHA"):
        assert re.search(rf"^\| .*\| `{getattr(red, name)}` \| `{getattr(kit2.red, name)}` \|$", plan, re.M), name
    assert red.TRITON == kit2.red.TRITON and f"Triton {red.TRITON}" in plan and not kit2.red.OPEN and kit2.red.PLAN == pins.PLAN.name
    assert (kit2.red.kml.E4B_SHA, kit2.red.kml.GNF4_SHA) == (kit2.red.E4B_SHA, kit2.red.GNF4_SHA) != (red.kml.E4B_SHA, red.kml.GNF4_SHA)


def test_the_plan_is_the_registered_one():
    """Both boxes are held to these bytes. A change after registration is an amendment in a file of its own."""
    assert PLANS["kbs"] == "f498ed3ce74b70c2d77ab6b453225577eef2b698ac2b3751d123d25162b4c2f4"


def test_the_amendment_leaves_the_plan_and_the_door_as_they_are():
    """It adds machines. The bytes it says stay are these, and its limits are those that the door and the scorer hold."""
    text = (KBS / "KBS-PREREG-AMENDMENT-1.md").read_text(encoding="utf-8")
    low, high = kit2.red.DRIVERS
    assert f"`{PLANS['kbs']}`" in text and f"driver {low} to {high - 1}, power limit of at least 520 W" in text
    assert "--stock-watts 520" in (ROOT / "bench/kbr/kbr_run.sh").read_text(encoding="utf-8")
    assert not {p.name for p in KBS.glob("*AMENDMENT*")} & {Path(f).name for f in _staged("bench/kbs/kbs_kit.py", "stage", ".")}


def test_the_second_side_s_scorer_is_the_first_s_but_for_the_core_s_upper_bound():
    old, new = (f.read_text(encoding="utf-8").splitlines() for f in (pins.SCORER, pins.SCORER_2))
    assert [(a, b) for a, b in zip(old, new, strict=True) if a != b] == [pins.LINE_2]
    assert (kit2.red.MOPS, kit3.red.MOPS) == ((15.0, 19.0), (15.0, float("inf"))) and red.MOPS == beside.CLASS == kit2.red.MOPS
    first = _staged("bench/kbs/kbs_kit.py", "stage", ".")
    assert [(a, b) for a, b in zip(first, _staged("bench/kbs/kbs_kit.py", "stage", ".", "2"), strict=True) if a != b] == [("bench/kbs/kbr_reduce.py", "bench/kbs2/kbr_reduce.py")]
    assert subprocess.run([sys.executable, "-B", "bench/kbs/kbs_kit.py", "stage", ".", "3"], cwd=ROOT, capture_output=True).returncode == 2


def test_the_second_amendment_names_these_bytes_and_these_words():
    text = (KBS / "KBS-PREREG-AMENDMENT-2.md").read_text(encoding="utf-8")
    for f in (pins.PLAN, KBS / "KBS-PREREG-AMENDMENT-1.md", pins.SCORER, pins.SCORER_2):
        assert text.count(f"`{hashlib.sha256(f.read_bytes()).hexdigest()}`") == 1, f.name
    low, high = kit2.red.DRIVERS
    assert f"driver {low} to {high - 1}, a power limit of at least 520 W" in text
    assert "meets the requirement on two machines, one of the class and one with a faster processor" in " ".join(text.split()) and beside.FASTER.endswith("ON TWO MACHINES, ONE OF THE CLASS AND ONE WITH A FASTER PROCESSOR")
    assert not {p.name for p in KBS.glob("*AMENDMENT*")} & {Path(f).name for f in _staged("bench/kbs/kbs_kit.py", "stage", ".", "2")}


@pytest.mark.parametrize("side,mops,code", [((), 18.5, 0), ((), 19.01, 18), ((), 24.0, 18), (("2",), 18.5, 0), (("2",), 19.01, 0), (("2",), 31.0, 0)])
def test_the_door_of_each_side(tmp_path, side, mops, code):
    """The box's own door, flat in one folder as the driver leaves it, after the part that lane KML's does. That part holds the lower bound."""
    for f in [*_staged("bench/kbs/kbs_kit.py", "stage", ".", *side), "bench/tc1/tc1_arm.py", "bench/tp4/tp4_alpaca.py"]:
        shutil.copy(ROOT / f, tmp_path)
    (tmp_path / "draws").mkdir()
    show = f"""import json, sys, kbr_box as b
assert b.kml.MOPS == 15.0
b._before["door"] = lambda *a: (b.DRAWS / "box.json").write_text(json.dumps(dict(single_thread_mops={mops}))) and "in"
b.red.PYTHON = sys.version_info[:2]
try:
    print(b.door())
except b.Refused as e:
    print(*e.args)
    sys.exit(18 if 18 in e.args or getattr(e, "code", 0) == 18 else 1)"""
    env = {"PATH": "/usr/bin:/bin", "E4B_SHA": kit2.red.E4B_SHA, "GNF4_SHA": kit2.red.GNF4_SHA}
    checked = subprocess.run([sys.executable, "-B", "kbr_box.py", "check"], cwd=tmp_path, env=env, capture_output=True, text=True)
    p = subprocess.run([sys.executable, "-B", "-c", show], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert checked.returncode == 0 and p.returncode == code and (f"reads {mops} Mops" in p.stdout) is bool(code), checked.stdout + p.stdout + p.stderr


def test_the_package_trees_of_the_plan_are_the_pins_own():
    plan = pins.PLAN.read_text(encoding="utf-8")
    old, new = re.search(r"^\| its package tree \| `([0-9a-f]{40})` \| `([0-9a-f]{40})` \|$", plan, re.M).groups()
    if _git("cat-file", "-e", f"{kit2.red.E4B_SHA}^{{commit}}").returncode or _git("cat-file", "-e", f"{red.E4B_SHA}^{{commit}}").returncode:
        pytest.skip("this checkout does not hold the pinned commits")
    assert [_git("rev-parse", f"{sha}:experts4bit_qlora").stdout.strip() for sha in (red.E4B_SHA, kit2.red.E4B_SHA)] == [old, new]


def _staged(*argv):
    """The list for the box, from a process of its own: in this one another test file may have loaded lane KBR's scorer already."""
    p = subprocess.run([sys.executable, "-B", *argv], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return p.stdout.split()


def test_what_goes_to_the_box_is_lane_kbr_s_list_with_two_files_in_the_place_of_its_own():
    theirs, ours = _staged("bench/kbr/kbr_box.py", "stage", "."), _staged("bench/kbs/kbs_kit.py", "stage", ".")
    assert [(a, b) for a, b in zip(theirs, ours, strict=True) if a != b] == [("bench/kbr/kbr_reduce.py", "bench/kbs/kbr_reduce.py"), ("bench/kbr/KBR-PREREG.md", "bench/kbs/KBS-PREREG.md")]
    assert "bench/kbr/kbr_run.sh" in ours and len({Path(f).name for f in ours}) == len(ours)


BOX = "real = k.load\ndef load(*a, **kw):\n    box = real(*a, **kw)\n    {}\n    return box\nk.load = load"


@pytest.mark.parametrize("change,why", [
    ("sys.path.insert(0, 'bench/kbr'); import kbr_reduce", "the box's helper took .*bench/kbr/kbr_reduce.py for its scorer"),
    ("repo = 'tests'", "tests is not the repository that this file belongs to"),
    ("k.LINES = (*k.LINES, ('no such line', 'another'))", "has the line 'no such line' 0 times"),
    ("k.FILES['kbr_run.sh'] = '0' * 64", "bench/kbr/kbr_run.sh is .*, not the registered 0000"),
    (BOX.format("box.FILES.pop('bench/kbr/KBS-PREREG.md')"), "the box's list lacks .*KBS-PREREG.md"),
    (BOX.format("box.FILES['bench/common/host_facts.py'] = '0' * 64"), "host_facts.py"),
    (BOX.format("box.red.OPEN = ('a bar',)"), "a bar")])
def test_nothing_goes_to_a_box_when(change, why):
    code = f"import sys; sys.path.insert(0, 'bench/kbs'); import kbs_kit as k; repo = '.'\n{change}\ntry:\n    k.stage(repo)\nexcept Exception as e:\n    print('REFUSED', e)"
    p = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0 and re.search(f"^REFUSED .*{why}", p.stdout, re.M | re.S), p.stdout + p.stderr


def test_a_box_with_these_files_holds_this_plan_and_asks_for_these_commits(tmp_path):
    """The box's own check, flat in one folder as the driver leaves it."""
    for f in [*_staged("bench/kbs/kbs_kit.py", "stage", "."), "bench/tc1/tc1_arm.py", "bench/tp4/tp4_alpaca.py"]:
        shutil.copy(ROOT / f, tmp_path)
    ran = {}
    for who, r in (("this lane", kit2.red), ("lane KBR", red)):
        env = {"PATH": "/usr/bin:/bin", "E4B_SHA": r.E4B_SHA, "GNF4_SHA": r.GNF4_SHA}
        ran[who] = subprocess.run([sys.executable, "-B", "kbr_box.py", "check"], cwd=tmp_path, env=env, capture_output=True, text=True)
    good, bad = ran["this lane"], ran["lane KBR"]
    assert good.returncode == 0 and f"e4b {kit2.red.E4B_SHA} gnf4 {kit2.red.GNF4_SHA}" in good.stdout, good.stdout + good.stderr
    assert (tmp_path / "bench/kbr/KBS-PREREG.md").read_bytes() == pins.PLAN.read_bytes()
    assert bad.returncode == 78 and f"is not the plan's {kit2.red.E4B_SHA}" in bad.stdout
    # a draw is asked for as lane KBR's was, but for the plan it names; on the box that is where the plan lies
    show = "import kbr_box as b; print(b.PLAN); print(b.kml.draw('F-1', '/w')[0])"
    (tmp_path / "draws").mkdir()
    (tmp_path / "draws/box.json").write_text('{"physical_cores": 63}')
    asked = []
    for scorer, plan in ((pins.SCORER, pins.PLAN), (pins.KIT / "kbr_reduce.py", pins.KIT / "KBR-PREREG.md")):
        shutil.copy(scorer, tmp_path / "kbr_reduce.py")
        p = subprocess.run([sys.executable, "-B", "-c", show], cwd=tmp_path, env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
        assert p.returncode == 0 and p.stdout.splitlines()[0] == f"bench/kbr/{plan.name}", p.stdout + p.stderr
        asked.append(p.stdout.splitlines()[1])
    assert "'--prereg', 'bench/kbr/KBS-PREREG.md'" in asked[0] and asked[0].replace("KBS-PREREG", "KBR-PREREG") == asked[1]


@pytest.mark.parametrize("name,why", [("kbr/kbr_reduce.py", "bench/kbr/kbr_reduce.py is .* not the registered"), ("kbr/kbr_run.sh", "bench/kbr/kbr_run.sh is .* not the registered"),
                                      ("kbs/kbr_reduce.py", "is not lane KBR's scorer with the three lines changed"),
                                      ("kbs2/kbr_reduce.py", "is not the first side's scorer with the one line changed")])
def test_a_kit_that_was_touched_is_refused(tmp_path, monkeypatch, name, why):
    for at in ("kbr", "kbs", "kbs2"):
        shutil.copytree(ROOT / "bench" / at, tmp_path / at, ignore=shutil.ignore_patterns("receipts", "__pycache__"))
    fresh = _load("kbs_beside_fresh", KBS / "kbs_beside.py")
    monkeypatch.setattr(fresh.kbs_kit, "KIT", tmp_path / "kbr")
    monkeypatch.setattr(fresh.kbs_kit, "SCORER", tmp_path / "kbs" / "kbr_reduce.py")
    monkeypatch.setattr(fresh.kbs_kit, "SCORER_2", tmp_path / "kbs2" / "kbr_reduce.py")
    fresh.kbs_kit.held()
    (tmp_path / name).open("a").write("\n")
    with pytest.raises(fresh.Refused, match=why):
        fresh.scorers()


def test_met_on_both(tmp_path, first):
    d = _both(first, _machine(tmp_path, SECOND, "GPU-2", kit._times(F=(1850.0, 1870.0))))
    assert d["one_gradient_digest_on_both"] is (d["first"]["gradient_digests"] == d["second"]["gradient_digests"]) and len(d["first"]["gradient_digests"]) == 1
    assert [d[x]["commits"] for x in ("first", "second")] == [{"experts4bit-qlora": x.E4B_SHA, "grouped-nf4-gemm": x.GNF4_SHA} for x in (red, kit2.red)]
    assert d["says"] == beside.BOTH and d["first"]["F_ms"] == [1800.0, 1810.0] and d["second"]["F_ms"] == [1850.0, 1870.0]
    assert d["spread_of_F"] == {"lowest_ms": 1800.0, "highest_ms": 1870.0, "between_the_two_draws_ms": [10.0, 20.0], "second_mean_minus_first_ms": 55.0, "draws_under_the_bar": 4}


@pytest.mark.parametrize("digests,one", [((["a"], ["a"]), True), ((["a"], ["b"]), False), ((["a", "b"], ["a", "b"]), False), (([], []), False)])
def test_one_gradient_digest_on_both(tmp_path, first, monkeypatch, digests, one):
    said, real = iter(digests), beside.box
    monkeypatch.setattr(beside, "box", lambda *a: {**real(*a), "gradient_digests": next(said)})
    d = _both(first, _machine(tmp_path, SECOND, "GPU-2"))
    assert d["one_gradient_digest_on_both"] is one and d["says"] == beside.BOTH


def test_missed_on_the_second_is_shown_and_no_mean_rescues_it(tmp_path, first):
    d = _both(first, _machine(tmp_path, SECOND, "GPU-2", kit._times(F=(1900.0, 1925.0))))
    assert d["says"].startswith(f"{beside.ONE}: {red.SPEED}: F-2 1925.0000 ms") and d["spread_of_F"]["draws_under_the_bar"] == 3 and d["spread_of_F"]["highest_ms"] == 1925.0


@pytest.mark.parametrize("change,box,why", [(lambda found: None, {"single_thread_mops": 20.03}, "VOID: one core reads 20.03 Mops"), (kit._gone("D-2"), {}, red.INCOMPLETE)])
def test_a_box_that_says_nothing_is_no_second_machine(tmp_path, first, change, box, why):
    d = _both(first, _machine(tmp_path, SECOND, "GPU-2", change, box))
    outside = " (a host outside the named class: one core read 18.5 Mops at the start and 20.03 at the door)" if box else ""
    assert d["says"].startswith(f"{beside.SILENT}{outside}: {why}") and ("spread_of_F" in d) is why.startswith(red.INCOMPLETE)


def test_a_miss_stays_a_miss_when_a_draw_is_missing(tmp_path, first):
    d = _both(first, _machine(tmp_path, SECOND, "GPU-2", kit._all(kit._times(F=(1950.0, 1900.0)), kit._gone("D-2"))))
    assert d["says"].startswith(f"{beside.ONE}: {red.SPEED}: F-1 1950.0000 ms") and red.INCOMPLETE in d["says"]


@pytest.mark.parametrize("card,why", [("GPU-1", "the same card"), (None, "does not name its card")])
def test_it_has_to_be_another_card(tmp_path, first, card, why):
    with pytest.raises(beside.Refused, match=why):
        _both(first, _machine(tmp_path, SECOND, card))


def test_the_first_has_to_have_met_it(tmp_path):
    slow = _machine(tmp_path, FIRST, "GPU-1", kit._times(F=(1930.0, 1800.0)))
    with pytest.raises(beside.Refused, match="the first machine's verdict is SPEED REQUIREMENT MISSED"):
        beside.beside(slow, _machine(tmp_path, SECOND, "GPU-2"))


@pytest.mark.parametrize("start,said", [(19.0, beside.BOTH), (15.0, beside.BOTH), (19.01, beside.OTHER), (23.03, beside.OTHER), (14.99, beside.OTHER)])
def test_a_faster_host_that_the_door_let_in_is_no_second_machine_of_the_class(tmp_path, first, start, said):
    d = _both(first, _machine(tmp_path, SECOND, "GPU-2", start=start))
    assert d["says"].split(" (")[0] == said and (f"one core read {start} Mops" in d["says"]) is (said == beside.OTHER) and d["second"]["core_at_the_start_mops"] == start and "spread_of_F" in d


@pytest.mark.parametrize("start,door,said,faster", [(18.5, 19.0, beside.BOTH, False), (18.9, 24.0, beside.OTHER, True), (24.0, 18.4, beside.OTHER, True), (23.0, 25.0, beside.OTHER, True), (15.0, 19.01, beside.OTHER, True),
                                                    (14.99, 24.0, beside.OTHER, False), (14.99, 18.5, beside.OTHER, False)])
def test_the_second_side_is_of_the_class_only_by_both_readings(tmp_path, first, start, door, said, faster):
    """Its door keeps no fast host out, so one reading in the class is not enough. The scorer scores it whatever the core reads."""
    d = _both(first, _machine(tmp_path, THIRD, "GPU-3", FAST, start=start, box={"single_thread_mops": door}))
    assert d["second"]["verdict"] == red.MET and d["says"].split(" (")[0] == said and beside.faster(d["second"]) is faster
    assert (f"one core read {start} Mops at the start and {door} at the door" in d["says"]) is (said == beside.OTHER)


@pytest.mark.parametrize("file,key", [("host_facts.json", "cpu_loop_mops"), ("tc1/draws/box.json", "single_thread_mops")])
@pytest.mark.parametrize("value", ["1e999", "NaN", "-1e999", "true", "null"])
def test_a_reading_that_is_no_number_is_refused(tmp_path, file, key, value):
    third = _machine(tmp_path, THIRD, "GPU-3", judged=False)
    x = json.loads((third / file).read_text())
    (third / file).write_text(json.dumps({**x, key: "HERE"}).replace('"HERE"', value))
    with pytest.raises(beside.Refused, match=f"no {key} in"):
        beside.host(third)


def test_a_miss_on_another_class_is_still_a_miss(tmp_path, first):
    d = _both(first, _machine(tmp_path, SECOND, "GPU-2", kit._times(F=(1930.0, 1800.0)), start=23.03))
    assert d["says"].startswith(f"{beside.ONE} (a host outside the named class: one core read 23.03 Mops at the start and {kit.BOX['single_thread_mops']} at the door): {red.SPEED}: F-1")


@pytest.mark.parametrize("python", [312, None, "311"])
def test_a_start_reading_under_another_python_is_refused(tmp_path, first, python):
    with pytest.raises(beside.Refused, match=f"under Python {python}, not 311"):
        beside.beside(first, _machine(tmp_path, SECOND, "GPU-2", python=python))


@pytest.mark.parametrize("a,b,why", [(23.03, 18.5, "it is not of the class itself"), (None, 18.5, "kbr-5090-1-r2: no cpu_loop_mops"), (18.5, None, "kbs-5090-1: no cpu_loop_mops"), (18.5, 0, "kbs-5090-1: no cpu_loop_mops")])
def test_the_start_reading_has_to_be_there(tmp_path, a, b, why):
    with pytest.raises(beside.Refused, match=why):
        beside.beside(_machine(tmp_path, FIRST, "GPU-1", start=a), _machine(tmp_path, SECOND, "GPU-2", start=b))


@pytest.mark.parametrize("which", ["first", "second"])
def test_a_verdict_that_the_receipts_do_not_give_is_refused(tmp_path, first, which):
    folders = {"first": first, "second": _machine(tmp_path, SECOND, "GPU-2")}
    f = folders[which] / "tc1/draws/kbr_verdict.json"
    f.write_text(f.read_text().replace("2400.0", "2401.0", 1))
    with pytest.raises(beside.Refused, match=f"{folders[which].name}/tc1/draws: the verdict on file"):
        beside.beside(folders["first"], folders["second"])


@pytest.mark.parametrize("change,found", [(kit._all(*(kit._set(t, "eval_loss_final", 1.21) for t in ("F-1", "F-2")), kit._full("F-2", "longest_micro_batch")), "QUALITY"), (kit._all(kit._times(F=(1950.0, 1900.0)), kit._gone("D-2")), "SPEED")])
def test_a_miss_that_was_read_beside_a_gap_is_a_miss(tmp_path, first, change, found):
    """The scorer names the gap before the quality, so the first word of the verdict does not tell."""
    second = _machine(tmp_path, SECOND, "GPU-2", change)
    d = _both(first, second)
    assert d["says"].startswith(beside.ONE) and red.INCOMPLETE in d["says"] and getattr(red, found) in d["says"], d["says"]


@pytest.mark.parametrize("verdict", [red.DIFFER, red.NO_ROOM])
def test_a_run_that_ended_at_its_gradient_check_missed_too(verdict):
    assert beside.missed(red, {"verdict": verdict}) == [verdict] and beside.missed(red, {"verdict": "VOID: x"}) == [] == beside.missed(red, {"verdict": f"{red.INCOMPLETE}: x", "established": [f"{red.INCOMPLETE}: x"]})


def _three(tmp_path, first, one, two):
    """What the two boxes together say. Each is (its times or gaps, what its core read at the start, and at the door if that is another figure)."""
    boxes = [_machine(tmp_path, run, card, change, start=start, box={"single_thread_mops": door[0]} if door else None) for run, card, (change, start, *door) in ((SECOND, "GPU-2", one), (THIRD, "GPU-3", two))]
    return beside.three(first, *boxes)[0]


MEETS, MISSES, OUTSIDE, NOTHING, LATE = (FAST, 18.5), (SLOW, 18.5), (FAST, 23.03), (kit._gone("D-2"), 18.5), (SLOW, 23.03)
DOOR, UNDER, OVER = (FAST, 18.5, 24.0), (FAST, 14.9), (FAST, 14.9, 24.0)


@pytest.mark.parametrize("one,two,says", [(MEETS, MEETS, "CLEARED"), (MEETS, MISSES, "HELD"), (MISSES, MEETS, "HELD"), (MISSES, MISSES, "HELD"), (NOTHING, MISSES, "HELD"), (LATE, MEETS, "HELD"),
                                          (OUTSIDE, MISSES, "HELD"), (MEETS, OUTSIDE, "FASTER"), (MEETS, DOOR, "FASTER"), (MEETS, UNDER, "OPEN"), (MEETS, OVER, "OPEN"), (MEETS, LATE, "HELD"), (MISSES, OUTSIDE, "HELD"), (NOTHING, OUTSIDE, "OPEN"),
                                          (OUTSIDE, OUTSIDE, "OPEN"), (UNDER, OUTSIDE, "OPEN"), (OUTSIDE, MEETS, "OPEN"), (MEETS, NOTHING, "OPEN"), (NOTHING, MEETS, "OPEN"), (NOTHING, NOTHING, "OPEN")])
def test_both_boxes_have_to_meet_it_and_a_miss_outlasts_the_other(tmp_path, first, one, two, says):
    d = _three(tmp_path, first, one, two)
    assert d["says"] == getattr(beside, says) and d["by_the_plan_alone"] == getattr(beside, "OPEN" if says == "FASTER" else says) and [d[x]["second"]["run"] for x in ("one", "two")] == [SECOND, THIRD]
    assert [d[x] for x in ("one", "two")] == [_both(first, tmp_path / run) for run in (SECOND, THIRD)]            # each as it is alone, and nothing else is reckoned
    assert set(d) == {"rules", "one", "two", "by_the_plan_alone", "says"}


def test_the_two_boxes_have_to_be_two(tmp_path, first):
    one, two = _machine(tmp_path, SECOND, "GPU-2"), _machine(tmp_path, THIRD, "GPU-3")
    with pytest.raises(beside.Refused, match="kbs-5090-2 is not a run of kbs-5090-1"):
        beside.three(first, two, one)
    with pytest.raises(beside.Refused, match="kbs-5090-1 is not a run of kbs-5090-2"):
        beside.three(first, one, one)
    with pytest.raises(beside.Refused, match="code were on the same machine"):
        beside.three(first, one, _machine(tmp_path / "a", THIRD, "GPU-3", machine=f"machine of {SECOND}"))
    with pytest.raises(beside.Refused, match="code had the same card"):
        beside.three(first, one, _machine(tmp_path / "b", THIRD, "GPU-2"))
    assert beside.three(first, one, _machine(tmp_path / "c", f"{THIRD}-r1", "GPU-3"))[1] == [f"machine of {x}" for x in (FIRST, SECOND, f"{THIRD}-r1")]


def test_a_box_has_one_card():
    of = lambda *ids: [{"env": {"host": {"uuid": x}}} for x in ids]                # noqa: E731
    assert beside.cards(of("GPU-1", "GPU-1")) == {"GPU-1"}
    with pytest.raises(beside.Refused, match="the draws of one box name 2 cards"):
        beside.cards(of("GPU-1", "GPU-1", "GPU-2"))


def test_a_box_without_a_draw_does_not_show_another_card(tmp_path, first):
    d = _both(first, _machine(tmp_path, SECOND, "GPU-2", kit._gone(*red.ORDER)))
    assert d["says"].startswith(beside.SILENT) and d["another_card"].startswith("NOT SHOWN") and "spread_of_F" not in d
    assert _both(first, _machine(tmp_path / "x", SECOND, "GPU-2"))["another_card"] == "shown by the cards' own ids"


def test_swapped_folders_and_the_same_machine_are_refused(tmp_path, first):
    second = _machine(tmp_path, SECOND, "GPU-2")
    with pytest.raises(beside.Refused, match="kbs-5090-1 is not a finished run of kbr-5090-"):
        beside.beside(second, first)
    with pytest.raises(beside.Refused, match="its record says kbr-5090-1"):
        beside.beside(first, _machine(tmp_path / "b", SECOND, "GPU-2", name="kbr-5090-1"))
    with pytest.raises(beside.Refused, match="on the same machine"):
        beside.beside(first, _machine(tmp_path / "c", SECOND, "GPU-2", machine=f"machine of {FIRST}"))


def test_a_run_that_does_not_name_its_machine_is_refused(tmp_path, first):
    second = _machine(tmp_path, SECOND, "GPU-2")
    (second / "receipt.json").write_text(json.dumps({"experiment_id": SECOND, "environment": {}}))
    with pytest.raises(beside.Refused, match="kbs-5090-1 does not name its machine"):
        beside.beside(first, second)


def test_the_host_is_judged_first(tmp_path, first):
    with pytest.raises(beside.Refused, match="reading is not written down yet"):
        beside.beside(first, _machine(tmp_path, SECOND, "GPU-2", judged=False))


def test_the_host_is_judged_without_opening_a_draw(tmp_path):
    second = _machine(tmp_path, SECOND, "GPU-2", start=23.03, judged=False)
    for f in (second / "tc1/draws").glob("*.json"):
        if f.name != "box.json":
            f.write_text("not to be read")
    assert beside.host(second) == {"run": SECOND, "core_at_the_start_mops": 23.03, "core_at_the_door_mops": kit.BOX["single_thread_mops"], "of_the_class": False}


def test_the_command(tmp_path, first, monkeypatch, capsys):
    second = _machine(tmp_path, SECOND, "GPU-2", judged=False)

    def run(*a):
        monkeypatch.setattr("sys.argv", ["kbs_beside.py", *map(str, a)])
        return beside.main(), capsys.readouterr().out.strip()
    assert run("both", first, second)[0] == 1
    rc, out = run("host", second)
    assert rc == 0 and out.endswith("OF THE CLASS AT ITS START AND AT ITS DOOR: YES")
    rc, out = run("both", first, second)
    text = (second / "tc1/kbs_beside.json").read_text()
    assert rc == 0 and out.endswith(beside.BOTH) and json.loads(text)["says"] == beside.BOTH and "machine of" in out and "machine of" not in text
    assert {k: json.loads(text)[k]["core_at_the_door_mops"] for k in ("first", "second")} == dict.fromkeys(("first", "second"), kit.BOX["single_thread_mops"])
    third = _machine(tmp_path, THIRD, "GPU-3", judged=False)
    assert run("three", first, second, third)[0] == 1 and run("host", third)[0] == 0
    rc, out = run("three", first, second, third)
    text = (third / "tc1/kbs_three.json").read_text()
    assert rc == 0 and out.endswith(beside.CLEARED) and json.loads(text)["says"] == beside.CLEARED and out.count("machine of") == 3 and "machine of" not in text
    for wrong in (("host", first, second), ("both", first), ("three", first, second)):
        with pytest.raises(SystemExit):
            run(*wrong)


def test_every_failure_that_the_scorer_can_say_has_its_next_change_in_the_plan():
    plan = (KBS / "KBS-PREREG.md").read_text(encoding="utf-8")
    table = plan[plan.index("## If it fails"):]
    for word in ("Void", "Gradients", "Memory", "Speed", "Incomplete", "Quality", "Refused at the door", "Card tests", "Model not fetched"):
        assert re.search(rf"^\| \*\*{word}", table, re.M), word
