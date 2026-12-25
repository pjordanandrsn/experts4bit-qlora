# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBS (bench/kbs): two machines side by side, on whole folders whose answer is known. The kit that runs is lane KBR's; tests/test_kbr.py and
tests/test_kbr_box.py cover it."""
import hashlib
import importlib.util
import json
import re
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
kit = _load("kbs_kbr_tests", ROOT / "tests" / "test_kbr.py")
red, passing = kit.red, kit.passing
PLAN = beside.FILES["KBR-PREREG.md"]


@pytest.fixture(autouse=True)
def _the_scorer_under_test(monkeypatch, passing):
    """The folders pass the gate as lane KBL's stand-ins do, so the comparison has to read them through the same module."""
    real = beside.scorer

    def scorer():
        real()
        return red
    monkeypatch.setattr(beside, "scorer", scorer)


def _machine(home, run, card, change=lambda found: None, box=None, start=18.5, machine=None, judged=True, name=None, python=311):
    """A whole finished run: three checks, four draws, the verdict that the box wrote, and the record that names the run and its machine."""
    folder = home / run / "tc1" / "draws"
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
    (folder / "box.json").write_text(json.dumps({**kit.BOX, "plan_sha256": PLAN, **(box or {})}))
    _write_the_verdict(folder)
    if judged and start and python == 311:
        (home / run / "tc1" / "kbs_host.json").write_text(json.dumps(beside.host(red, home / run)))
    return home / run


def _write_the_verdict(folder):
    doc = red.verdict(red.receipts(folder), red.gradients(folder), red.kml._read(folder / "box.json"), PLAN, red.receipts(folder, ".first"), red.started(folder, "draws"))
    (folder / "kbr_verdict.json").write_text(json.dumps(doc))
    return doc


FIRST, SECOND = "kbr-5090-1-r2", "kbs-5090-1"


@pytest.fixture
def first(tmp_path):
    return _machine(tmp_path, FIRST, "GPU-1", kit._times(F=(1800.0, 1810.0)))


def _both(first, second):
    return beside.beside(first, second)[0]


def test_the_kit_is_the_registered_one_and_the_plan_says_so():
    plan = (KBS / "KBS-PREREG.md").read_text(encoding="utf-8")
    for name, want in beside.FILES.items():
        assert hashlib.sha256((ROOT / "bench" / "kbr" / name).read_bytes()).hexdigest() == want and f"| `{name}` | `{want}` |" in plan, name
    assert {f.name for f in (ROOT / "bench" / "kbr").iterdir() if f.is_file()} >= set(beside.FILES)
    assert red.E4B_SHA in plan and red.GNF4_SHA in plan and red.TRITON in plan


def test_a_kit_that_was_touched_is_refused(tmp_path, monkeypatch):
    (tmp_path / "kbr").mkdir()
    for name in beside.FILES:
        (tmp_path / "kbr" / name).write_bytes((ROOT / "bench" / "kbr" / name).read_bytes())
    (tmp_path / "kbr" / "kbr_reduce.py").open("a").write("\n")
    fresh = _load("kbs_beside_fresh", KBS / "kbs_beside.py")
    monkeypatch.setattr(fresh, "KIT", tmp_path / "kbr")
    with pytest.raises(fresh.Refused, match="kbr_reduce.py is .* not the registered"):
        fresh.scorer()


def test_met_on_both(tmp_path, first):
    d = _both(first, _machine(tmp_path, SECOND, "GPU-2", kit._times(F=(1850.0, 1870.0))))
    assert d["says"] == beside.BOTH and d["first"]["F_ms"] == [1800.0, 1810.0] and d["second"]["F_ms"] == [1850.0, 1870.0]
    assert d["spread_of_F"] == {"lowest_ms": 1800.0, "highest_ms": 1870.0, "between_the_two_draws_ms": [10.0, 20.0], "second_mean_minus_first_ms": 55.0, "draws_under_the_bar": 4}


def test_missed_on_the_second_is_shown_and_no_mean_rescues_it(tmp_path, first):
    d = _both(first, _machine(tmp_path, SECOND, "GPU-2", kit._times(F=(1900.0, 1925.0))))
    assert d["says"].startswith(f"{beside.ONE}: {red.SPEED}: F-2 1925.0000 ms") and d["spread_of_F"]["draws_under_the_bar"] == 3 and d["spread_of_F"]["highest_ms"] == 1925.0


@pytest.mark.parametrize("change,box,why", [(lambda found: None, {"single_thread_mops": 20.03}, "VOID: one core reads 20.03 Mops"), (kit._gone("D-2"), {}, red.INCOMPLETE)])
def test_a_box_that_says_nothing_is_no_second_machine(tmp_path, first, change, box, why):
    d = _both(first, _machine(tmp_path, SECOND, "GPU-2", change, box))
    assert d["says"].startswith(f"{beside.SILENT}: {why}") and ("spread_of_F" in d) is why.startswith(red.INCOMPLETE)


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


def test_a_miss_on_another_class_is_still_a_miss(tmp_path, first):
    d = _both(first, _machine(tmp_path, SECOND, "GPU-2", kit._times(F=(1930.0, 1800.0)), start=23.03))
    assert d["says"].startswith(f"{beside.ONE} (a host outside the named class: one core read 23.03 Mops at the start): {red.SPEED}: F-1")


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
    assert beside.host(red, second) == {"run": SECOND, "core_at_the_start_mops": 23.03, "core_at_the_door_mops": kit.BOX["single_thread_mops"], "of_the_class": False}


def test_the_command(tmp_path, first, monkeypatch, capsys):
    second = _machine(tmp_path, SECOND, "GPU-2", judged=False)

    def run(*a):
        monkeypatch.setattr("sys.argv", ["kbs_beside.py", *map(str, a)])
        return beside.main(), capsys.readouterr().out.strip()
    assert run("both", first, second)[0] == 1
    rc, out = run("host", second)
    assert rc == 0 and out.endswith("OF THE CLASS BY ITS START READING: YES")
    rc, out = run("both", first, second)
    text = (second / "tc1/kbs_beside.json").read_text()
    assert rc == 0 and out.endswith(beside.BOTH) and json.loads(text)["says"] == beside.BOTH and "machine of" in out and "machine of" not in text
    assert {k: json.loads(text)[k]["core_at_the_door_mops"] for k in ("first", "second")} == dict.fromkeys(("first", "second"), kit.BOX["single_thread_mops"])


def test_every_failure_that_the_scorer_can_say_has_its_next_change_in_the_plan():
    plan = (KBS / "KBS-PREREG.md").read_text(encoding="utf-8")
    table = plan[plan.index("## If it fails"):]
    for word in ("Void", "Gradients", "Memory", "Speed", "Incomplete", "Quality", "Refused at the door"):
        assert re.search(rf"^\| \*\*{word}", table, re.M), word
