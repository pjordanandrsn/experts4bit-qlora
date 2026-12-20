# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane LIN's box plan (bench/lin/lin_plan.py; LIN-PREREG-AMENDMENT-2.md, section 2, and Amendment 3's fused-path rule)
on synthetic pre-flight receipts:
the four outcomes at their edges, the one-rank split, T with the trainer's six evaluations, each box's deadline under
the 6 h cap and the 15 USD rail, the lane's total worst case, the receipts it refuses, and mutants (five evaluations,
another factor, cap or rail, a missing tier) that turn a case red.
"""
import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LIN = REPO / "bench" / "lin"
SETUP = 1800.0


def _load():
    spec = importlib.util.spec_from_file_location("lin_plan_under_test", LIN / "lin_plan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def lp():
    return _load()


def _fused_path():
    spec = importlib.util.spec_from_file_location("lin_reduce_for_plan", LIN / "lin_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.fused_path_block()


def preflight(load, step=3.0, ev=10.0, setup=SETUP, **over):
    rec = {"schema": "lin-preflight/2", "preflight": True, "arm": {"rank": 16, "draw": "normal", "seed": 0},
           "env": {"STEPS": "20", "EVAL_EVERY": "10", "R": "16", "FAST_TRAIN": "1"}, "rehearsal": None, "error": None,
           "path": _fused_path(),
           "timing": {"load_s": load, "step_mean_s": step, "eval_mean_s": ev, "box_setup_s": setup}}
    rec.update(over)
    return rec


def T(load, step=3.0, ev=10.0):
    return load + 200 * step + 6 * ev


# At 3.50 USD/h with the 80 GB download the rail allows (15 - 1.6) / 3.5 h = 13,782.9 s, under the 6 h cap, so
# C = 10,602.2 s; with setup 1,800 s: THREE iff T <= 733.5 s, SIX iff T <= 1,467.0 s, TWELVE iff T <= 2,934.1 s.
# T = load + 200 x 3 + 6 x 10 = load + 660.
EDGES = [
    ("THREE inside", 73.0, "THREE"),         # T 733
    ("THREE outside", 74.0, "SIX"),          # T 734
    ("SIX inside", 807.0, "SIX"),            # T 1,467
    ("SIX outside", 808.0, "TWELVE"),        # T 1,468
    ("TWELVE inside", 2274.0, "TWELVE"),     # T 2,934
    ("TWELVE outside", 2275.0, "STOP"),      # T 2,935
]


@pytest.mark.parametrize("name,load,want", EDGES, ids=[e[0] for e in EDGES])
def test_the_four_outcomes_at_their_edges(lp, name, load, want):
    out = lp.plan(preflight(load))
    assert out["outcome"] == want, (name, out["T_s"], out["C_s"])
    assert math.isclose(out["C_s"], (15 - 80 * 0.02) / 3.5 * 3600 / 1.3)


def test_t_counts_the_trainers_six_evaluations(lp):
    out = lp.plan(preflight(100.0, step=4.0, ev=25.0))
    assert out["T_s"] == 100 + 200 * 4 + 6 * 25 == T(100.0, 4.0, 25.0) and out["evals"] == 6
    assert out["tiers"] == {"THREE": SETUP + 12 * 1050, "SIX": SETUP + 6 * 1050, "TWELVE": SETUP + 3 * 1050}


def test_three_boxes_one_per_seed(lp):
    out = lp.plan(preflight(73.0))
    assert [b["run_id"] for b in out["boxes"]] == ["lin-s0-h100nvl-1", "lin-s1-h100nvl-1", "lin-s2-h100nvl-1"]
    assert all(b["ranks"] == [2, 4, 8, 16] and b["processes"] == 12 for b in out["boxes"])


def test_six_boxes_split_into_ranks_2_4_and_8_16(lp):
    out = lp.plan(preflight(807.0))
    assert [(b["run_id"], b["ranks"]) for b in out["boxes"][:2]] == [("lin-s0-r24-h100nvl-1", [2, 4]),
                                                                     ("lin-s0-r816-h100nvl-1", [8, 16])]
    assert len(out["boxes"]) == 6 and all(b["processes"] == 6 for b in out["boxes"])


def test_twelve_boxes_one_rank_each(lp):
    out = lp.plan(preflight(2274.0))
    assert len(out["boxes"]) == 12 and all(b["processes"] == 3 for b in out["boxes"])
    assert [(b["run_id"], b["ranks"]) for b in out["boxes"][:4]] == [
        ("lin-s0-r2-h100nvl-1", [2]), ("lin-s0-r4-h100nvl-1", [4]), ("lin-s0-r8-h100nvl-1", [8]),
        ("lin-s0-r16-h100nvl-1", [16])]
    assert sorted(b["seed"] for b in out["boxes"]) == [0] * 4 + [1] * 4 + [2] * 4


def test_stop_names_no_box(lp):
    out = lp.plan(preflight(2275.0))
    assert out["outcome"] == "STOP" and out["boxes"] == [] and out["lane_worst_usd"] == 0.0 and "amendment" in out["why"]


def test_each_deadline_is_the_smallest_of_its_three_caps(lp):
    six = lp.plan(preflight(807.0))["boxes"][0]                         # 1.3 x 10,602 s, just under the rail's time
    assert math.isclose(six["deadline_s"], 1.3 * (SETUP + 6 * T(807.0)))
    assert six["deadline_s"] <= lp.rail_s(3.5, 80) and six["worst_usd"] <= 15
    cheap = lp.plan(preflight(574.0), usd_per_hour=1.0)                 # 13.4 h of rail: the 6 h cap binds
    assert cheap["outcome"] == "THREE" and math.isclose(cheap["boxes"][0]["deadline_s"], 1.3 * (SETUP + 12 * T(574.0)))
    cheap = lp.plan(preflight(574.0, setup=5000.0), usd_per_hour=1.0)
    assert cheap["outcome"] == "SIX" and cheap["boxes"][0]["deadline_s"] == 1.3 * (5000 + 6 * T(574.0))


def test_the_lane_total_and_the_checks_beside_the_plan(lp, tmp_path, capsys):
    for load, boxes in ((73.0, 3), (807.0, 6), (2274.0, 12)):
        out = lp.plan(preflight(load))
        assert out["lane_worst_usd"] == round(out["boxes"][0]["worst_usd"] * boxes, 2) and out["rail"]["ok"]
    short = lp.plan(preflight(60.0, step=1.0, ev=5.0, setup=600.0), fit_s=6375)   # 1.3 x (600 + 12 x 290) = 5,304 s
    assert short["guard_fit"]["ok"] is False
    assert lp.guard_fit_s() == (3600 + 900 + 600) * 125 // 100 == 6375                 # lin_run.sh's own constants
    rec = tmp_path / "lin_pre_s0_r16_normal.json"
    rec.write_text(json.dumps(preflight(807.0)))
    assert lp.main([str(rec), "--out", str(tmp_path / "lin_plan.json")]) == 0
    printed = capsys.readouterr().out
    assert '"outcome": "SIX"' in printed and "LIN_PLAN TOTAL: the lane's worst case is" in printed
    assert "over 6 boxes at 3.5 USD/h" in printed and "LIN_PLAN RAIL" not in printed
    assert json.loads((tmp_path / "lin_plan.json").read_text())["outcome"] == "SIX"
    rec.write_text(json.dumps(preflight(60.0, step=1.0, ev=5.0, setup=600.0)))
    assert lp.main([str(rec)]) == 0 and "LIN_PLAN FIT: the deadline" in capsys.readouterr().out
    rec.write_text(json.dumps(preflight(73.0, schema="lin-receipt/3", preflight=False)))
    assert lp.main([str(rec)]) == 2 and "LIN_PLAN REFUSED" in capsys.readouterr().err


def test_the_receipt_must_be_the_pre_flights(lp):
    assert lp.refusals(preflight(73.0)) == []
    bad = {
        "a run's receipt": preflight(73.0, schema="lin-receipt/3", preflight=False),
        "another arm": preflight(73.0, arm={"rank": 2, "draw": "normal", "seed": 0}),
        "200 steps": preflight(73.0, env={"STEPS": "200", "EVAL_EVERY": "50", "FAST_TRAIN": "1"}),
        "lin-pre-1's schema": preflight(73.0, schema="lin-preflight/1"),
        "a rehearsal": preflight(73.0, rehearsal={"LIN_REHEARSAL_STEPS": "4"}),
        "failed": preflight(73.0, error="OutOfMemoryError: x"),
        "no timing": preflight(73.0, step=None),
    }
    for name, rec in bad.items():
        assert lp.refusals(rec), name
    assert lp.refusals(bad["a rehearsal"], rehearsal=True) == []


def _off_path(edit):
    rec = preflight(73.0)
    edit(rec)
    return rec


OFF_PATH = {      # Amendment 3, section 7: a receipt off the fused path is VOID for the plan, rehearsal or not
    "the reference loop": (lambda r: r["path"].update(fast_train=False), "fast_train is False"),
    "no path block": (lambda r: r.pop("path"), "fast_train is None"),
    "FAST_TRAIN not 1": (lambda r: r["env"].update(FAST_TRAIN="0"), "FAST_TRAIN='0'"),
    "FAST_TRAIN unset": (lambda r: r["env"].pop("FAST_TRAIN"), "FAST_TRAIN=None"),
    "one module skipped": (lambda r: r["path"]["fused"].update(patched=39, skipped={"K not divisible by 64": 1}),
                           "patched 39"),
    "a module not rebound": (lambda r: r["path"]["fused"].update(rebound=39), "rebound 39"),
    "no dgrad backward": (lambda r: r["path"]["fused"].update(dgrad=[False]), "dgrad"),
    "layer-major": (lambda r: r["path"].update(layer_major=True), "layer-major"),
    "offloaded": (lambda r: r["path"].update(offload_experts=True), "offloaded"),
    "prefetch engaged": (lambda r: r["path"]["backward_prefetch"].update(engaged=True), "backward_prefetch engaged"),
    "index cache unrecorded": (lambda r: r["path"].pop("backward_index_cache"), "backward_index_cache engaged or not"),
}


@pytest.mark.parametrize("case", sorted(OFF_PATH))
def test_a_receipt_off_the_fused_path_is_refused(lp, case, tmp_path, capsys):
    edit, why = OFF_PATH[case]
    rec = _off_path(edit)
    for rehearsal in (False, True):
        got = lp.refusals(rec, rehearsal=rehearsal)
        assert any(why in w for w in got), (case, got)
    path = tmp_path / "lin_pre_s0_r16_normal.json"
    path.write_text(json.dumps(rec))
    assert lp.main([str(path), "--out", str(tmp_path / "plan.json")]) == 2 and not (tmp_path / "plan.json").exists()
    assert "LIN_PLAN REFUSED" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# mutants
# --------------------------------------------------------------------------- #

def _cases():
    out = [(n, preflight(load), {}, "outcome", w) for n, load, w in EDGES]
    out.append(("cap binds", preflight(574.0), {"usd_per_hour": 1.0}, "deadline_s", 1.3 * (SETUP + 12 * T(574.0))))
    out.append(("cap edge", preflight(1234.0, step=0.0, ev=0.0), {"usd_per_hour": 1.0}, "outcome", "THREE"))
    return out


def _read(lp, rec, kw, field):
    out = lp.plan(copy.deepcopy(rec), **kw)
    return out["outcome"] if field == "outcome" else out["boxes"][0]["deadline_s"] if out["boxes"] else None


def _same(a, b):
    return isinstance(a, float) and math.isclose(a, b) if isinstance(b, float) else a == b


def test_the_cases_hold_on_the_shipped_helper(lp):
    bad = [(n, _read(lp, r, kw, f), w) for n, r, kw, f, w in _cases() if not _same(_read(lp, r, kw, f), w)]
    assert not bad, bad


MUTANTS = {
    "five evaluations": lambda m: setattr(m, "EVALS", 5),
    "twenty steps": lambda m: setattr(m, "STEPS", 20),
    "factor 1.0": lambda m: setattr(m, "FACTOR", 1.0),
    "factor 1.5": lambda m: setattr(m, "FACTOR", 1.5),
    "a 5 h cap": lambda m: setattr(m, "CAP_S", 5 * 3600),
    "no rail": lambda m: setattr(m, "RAIL_USD", 1000.0),
    "a free download": lambda m: setattr(m, "USD_PER_GB", 0.0),
    "no twelve-box tier": lambda m: setattr(m, "TIERS", m.TIERS[:2]),
    "six boxes of 8 processes": lambda m: setattr(m, "TIERS", (m.TIERS[0], ("SIX", 8, m.TIERS[1][2]), m.TIERS[2])),
}


@pytest.mark.parametrize("mutant", sorted(MUTANTS))
def test_every_mutant_turns_a_case_red(mutant):
    m = _load()
    MUTANTS[mutant](m)
    caught = [n for n, r, kw, f, w in _cases() if not _same(_read(m, r, kw, f), w)]
    assert caught, f"the mutant {mutant!r} survives every case"
