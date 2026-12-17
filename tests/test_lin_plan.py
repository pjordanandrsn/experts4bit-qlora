# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane LIN's box plan (bench/lin/lin_plan.py; LIN-PREREG-AMENDMENT-1.md, section 5) on synthetic pre-flight receipts:
the three outcomes at their edges, each box's deadline and cap, the rail and guard-fit checks printed beside the plan,
the receipts it refuses, and mutants (another projection, another threshold, another factor or cap) that turn a case red.
"""
import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LIN = REPO / "bench" / "lin"


def _load():
    spec = importlib.util.spec_from_file_location("lin_plan_under_test", LIN / "lin_plan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def lp():
    return _load()


def preflight(load, step, ev, setup=1800.0, **over):
    rec = {"schema": "lin-preflight/1", "preflight": True, "arm": {"rank": 16, "draw": "normal", "seed": 0},
           "env": {"STEPS": "20", "EVAL_EVERY": "10", "R": "16"}, "rehearsal": None, "error": None,
           "timing": {"load_s": load, "step_mean_s": step, "eval_mean_s": ev, "box_setup_s": setup}}
    rec.update(over)
    return rec


#: (name, load, step, eval, the outcome the amendment gives); T = load + 200 step + 5 eval
EDGES = [
    ("12 T = 5 h", 250.0, 6.0, 10.0, "THREE"),             # T 1,500 s
    ("12 T just over 5 h", 250.5, 6.0, 10.0, "SIX"),
    ("6 T = 5 h", 800.0, 10.0, 40.0, "SIX"),               # T 3,000 s
    ("6 T just over 5 h", 800.5, 10.0, 40.0, "STOP"),
    ("quick", 60.0, 1.0, 5.0, "THREE"),
]


@pytest.mark.parametrize("name,load,step,ev,want", EDGES, ids=[e[0] for e in EDGES])
def test_the_three_outcomes_at_their_edges(lp, name, load, step, ev, want):
    out = lp.plan(preflight(load, step, ev))
    assert out["outcome"] == want, (name, out["T_s"])
    assert math.isclose(out["T_s"], load + 200 * step + 5 * ev)


def test_three_boxes_one_per_seed(lp):
    out = lp.plan(preflight(250.0, 3.0, 10.0, setup=1200.0))     # T 900 s: 12 T = 3 h
    assert out["outcome"] == "THREE" and [b["run_id"] for b in out["boxes"]] == \
        ["lin-s0-h100nvl-1", "lin-s1-h100nvl-1", "lin-s2-h100nvl-1"]
    assert all(b["ranks"] == [2, 4, 8, 16] and b["processes"] == 12 for b in out["boxes"])
    b = out["boxes"][0]
    assert math.isclose(b["projected_s"], 1200 + 12 * 900) and math.isclose(b["deadline_s"], 1.3 * (1200 + 12 * 900))


def test_six_boxes_split_by_rank_with_every_draw_of_a_rank_on_one_box(lp):
    out = lp.plan(preflight(400.0, 10.0, 20.0, setup=1500.0))    # T 2,500 s: 6 T = 4.17 h
    assert out["outcome"] == "SIX" and len(out["boxes"]) == 6
    assert [(b["run_id"], b["ranks"]) for b in out["boxes"][:2]] == [("lin-s0-r24-h100nvl-1", [2, 4]),
                                                                     ("lin-s0-r816-h100nvl-1", [8, 16])]
    assert all(b["processes"] == 6 for b in out["boxes"])
    assert math.isclose(out["boxes"][0]["deadline_s"], min(1.3 * (1500 + 6 * 2500), 6 * 3600))


def test_stop_names_no_box(lp):
    out = lp.plan(preflight(1000.0, 12.0, 60.0))
    assert out["outcome"] == "STOP" and out["boxes"] == [] and "amendment" in out["why"]


def test_the_deadline_is_capped_at_six_hours(lp):
    out = lp.plan(preflight(250.0, 6.0, 10.0, setup=1800.0))     # 1.3 x (1,800 + 18,000) = 25,740 s > 21,600
    assert out["boxes"][0]["deadline_s"] == 6 * 3600 and out["boxes"][0]["wallclock_h"] == 6.0


def test_the_rail_and_the_guard_fit_are_checked_beside_the_plan(lp):
    out = lp.plan(preflight(250.0, 6.0, 10.0), usd_per_hour=3.5, download_gb=80, fit_s=6375)
    assert out["rail"]["worst_usd"] == round(6 * 3.5 + 80 * 0.02, 2) == 22.6 and out["rail"]["ok"] is False
    assert out["guard_fit"]["ok"] is True
    short = lp.plan(preflight(60.0, 1.0, 5.0, setup=600.0), fit_s=6375)      # 1.3 x (600 + 12 x 285) = 5,226 s
    assert short["guard_fit"]["ok"] is False and short["rail"]["ok"] is True
    assert lp.guard_fit_s() == (3600 + 900 + 600) * 125 // 100 == 6375      # lin_run.sh's own constants


def test_the_receipt_must_be_the_pre_flights(lp):
    ok = preflight(250.0, 6.0, 10.0)
    assert lp.refusals(ok) == []
    bad = {
        "a run's receipt": preflight(250.0, 6.0, 10.0, schema="lin-receipt/2", preflight=False),
        "another arm": preflight(250.0, 6.0, 10.0, arm={"rank": 2, "draw": "normal", "seed": 0}),
        "200 steps": preflight(250.0, 6.0, 10.0, env={"STEPS": "200", "EVAL_EVERY": "50"}),
        "a rehearsal": preflight(250.0, 6.0, 10.0, rehearsal={"LIN_REHEARSAL_STEPS": "4"}),
        "failed": preflight(250.0, 6.0, 10.0, error="OutOfMemoryError: x"),
        "no timing": preflight(250.0, None, 10.0),
    }
    for name, rec in bad.items():
        assert lp.refusals(rec), name
    assert lp.refusals(bad["a rehearsal"], rehearsal=True) == []


def test_the_command_line(lp, tmp_path, capsys):
    rec = tmp_path / "lin_pre_s0_r16_normal.json"
    rec.write_text(json.dumps(preflight(400.0, 5.5, 20.0, setup=0.0)))     # T 1,600 s: SIX, 3.47 h a box
    out = tmp_path / "lin_plan.json"
    assert lp.main([str(rec), "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    assert doc["outcome"] == "SIX" and doc["rehearsal"] is False and out.read_bytes().endswith(b"\n")
    printed = capsys.readouterr().out
    assert printed.startswith("LIN_PLAN {") and '"outcome": "SIX"' in printed and "LIN_PLAN RAIL" not in printed
    rec.write_text(json.dumps(preflight(250.0, 6.0, 10.0)))
    assert lp.main([str(rec)]) == 0 and "LIN_PLAN RAIL: a box's worst case 22.6 USD" in capsys.readouterr().out
    rec.write_text(json.dumps(preflight(250.0, 6.0, 10.0, schema="lin-receipt/2", preflight=False)))
    assert lp.main([str(rec)]) == 2 and "LIN_PLAN REFUSED" in capsys.readouterr().err


def _cases():
    out = [(n, preflight(a, b, c), "outcome", w) for n, a, b, c, w in EDGES]
    out.append(("deadline", preflight(250.0, 3.0, 10.0, setup=1200.0), "deadline_s", 1.3 * (1200 + 12 * 900)))
    out.append(("cap", preflight(250.0, 6.0, 10.0, setup=1800.0), "deadline_s", 6 * 3600))
    return out


def _read(lp, rec, field):
    out = lp.plan(copy.deepcopy(rec))
    return out["outcome"] if field == "outcome" else out["boxes"][0]["deadline_s"]


def test_the_cases_hold_on_the_shipped_helper(lp):
    bad = [(n, _read(lp, r, f), w) for n, r, f, w in _cases() if not _same(_read(lp, r, f), w)]
    assert not bad, bad


def _same(a, b):
    return math.isclose(a, b) if isinstance(b, float) else a == b


MUTANTS = {
    "six evaluations": ("EVALS", 6),
    "twenty steps": ("STEPS", 20),
    "a 6 h limit": ("LIMIT_S", 6 * 3600),
    "a 4 h limit": ("LIMIT_S", 4 * 3600),
    "factor 1.5": ("FACTOR", 1.5),
    "a 5 h cap": ("CAP_S", 5 * 3600),
}


@pytest.mark.parametrize("mutant", sorted(MUTANTS))
def test_every_mutant_turns_a_case_red(mutant):
    m = _load()
    name, value = MUTANTS[mutant]
    setattr(m, name, value)
    caught = [n for n, r, f, w in _cases() if not _same(_read(m, r, f), w)]
    assert caught, f"the mutant {mutant!r} survives every case"
