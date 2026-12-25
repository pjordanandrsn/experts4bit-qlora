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


def _machine(folder, card, change=lambda found: None, box=None):
    """A whole box: three checks, four draws, and the verdict that it wrote."""
    folder.mkdir()
    kit._checks(folder)
    found = {t: kit._receipt(t) for t in red.ORDER}
    change(found)
    for r in found.values():
        host = r["env"]["host"] = dict((r.get("env") or {}).get("host") or {})
        host["uuid"] = card
        if card is None:
            del host["uuid"]
    kit._run(folder, {t: (lambda tag, r=found.get(t): r) for t in red.ORDER})                    # a draw that is gone leaves no receipt
    (folder / "box.json").write_text(json.dumps({**kit.BOX, "plan_sha256": PLAN, **(box or {})}))
    doc = red.verdict(red.receipts(folder), red.gradients(folder), red.kml._read(folder / "box.json"), PLAN, red.receipts(folder, ".first"), red.started(folder, "draws"))
    (folder / "kbr_verdict.json").write_text(json.dumps(doc))
    return folder


@pytest.fixture
def first(tmp_path):
    return _machine(tmp_path / "first", "GPU-1", kit._times(F=(1800.0, 1810.0)))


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
    d = beside.beside(first, _machine(tmp_path / "second", "GPU-2", kit._times(F=(1850.0, 1870.0))))
    assert d["says"] == beside.BOTH and d["first"]["F_ms"] == [1800.0, 1810.0] and d["second"]["F_ms"] == [1850.0, 1870.0]
    assert d["spread_of_F"] == {"lowest_ms": 1800.0, "highest_ms": 1870.0, "between_the_two_draws_ms": [10.0, 20.0], "second_mean_minus_first_ms": 55.0, "draws_under_the_bar": 4}


def test_missed_on_the_second_is_shown_and_no_mean_rescues_it(tmp_path, first):
    d = beside.beside(first, _machine(tmp_path / "second", "GPU-2", kit._times(F=(1900.0, 1925.0))))
    assert d["says"].startswith(f"{beside.ONE}: {red.SPEED}: F-2 1925.0000 ms") and d["spread_of_F"]["draws_under_the_bar"] == 3 and d["spread_of_F"]["highest_ms"] == 1925.0


@pytest.mark.parametrize("change,box,why", [(lambda found: None, {"single_thread_mops": 20.03}, "VOID: one core reads 20.03 Mops"), (kit._gone("D-2"), {}, red.INCOMPLETE)])
def test_a_box_that_says_nothing_is_no_second_machine(tmp_path, first, change, box, why):
    d = beside.beside(first, _machine(tmp_path / "second", "GPU-2", change, box))
    assert d["says"].startswith(f"{beside.SILENT}: {why}") and ("spread_of_F" in d) is why.startswith(red.INCOMPLETE)


def test_a_miss_stays_a_miss_when_a_draw_is_missing(tmp_path, first):
    d = beside.beside(first, _machine(tmp_path / "second", "GPU-2", kit._all(kit._times(F=(1950.0, 1900.0)), kit._gone("D-2"))))
    assert d["says"].startswith(f"{beside.ONE}: {red.SPEED}: F-1 1950.0000 ms") and red.INCOMPLETE in d["says"]


@pytest.mark.parametrize("card,why", [("GPU-1", "the same card"), (None, "does not name its card")])
def test_it_has_to_be_another_card(tmp_path, first, card, why):
    with pytest.raises(beside.Refused, match=why):
        beside.beside(first, _machine(tmp_path / "second", card))


def test_the_first_has_to_have_met_it(tmp_path):
    slow = _machine(tmp_path / "first", "GPU-1", kit._times(F=(1930.0, 1800.0)))
    with pytest.raises(beside.Refused, match="the first machine's verdict is SPEED REQUIREMENT MISSED"):
        beside.beside(slow, _machine(tmp_path / "second", "GPU-2"))


@pytest.mark.parametrize("which", ["first", "second"])
def test_a_verdict_that_the_receipts_do_not_give_is_refused(tmp_path, first, which):
    folders = {"first": first, "second": _machine(tmp_path / "second", "GPU-2")}
    f = folders[which] / "kbr_verdict.json"
    f.write_text(f.read_text().replace("2400.0", "2401.0", 1))
    with pytest.raises(beside.Refused, match=f"{which}: the verdict on file"):
        beside.beside(folders["first"], folders["second"])


def test_the_command(tmp_path, first, monkeypatch, capsys):
    second = _machine(tmp_path / "second", "GPU-2")
    monkeypatch.setattr("sys.argv", ["kbs_beside.py", str(first), str(second)])
    assert beside.main() == 0 and capsys.readouterr().out.strip().endswith(beside.BOTH) and json.loads((second / "kbs_beside.json").read_text())["says"] == beside.BOTH
    monkeypatch.setattr("sys.argv", ["kbs_beside.py", str(first), str(first)])
    assert beside.main() == 1 and "REFUSED: both boxes had the same card" in capsys.readouterr().out


def test_every_failure_that_the_scorer_can_say_has_its_next_change_in_the_plan():
    plan = (KBS / "KBS-PREREG.md").read_text(encoding="utf-8")
    table = plan[plan.index("## If it fails"):]
    for word in ("Void", "Gradients", "Memory", "Speed", "Incomplete", "Quality", "Refused at the door"):
        assert re.search(rf"^\| \*\*{word}", table, re.M), word
