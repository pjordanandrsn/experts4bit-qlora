# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane MNULL's reducer (bench/mnull/mnull_reduce.py), self-tested on synthetic receipts before a real one exists
(MNULL-PREREG.md, Stage 0). Each case is one the registration names, with the verdict it names, and each mutant the
registration lists is shown to move a verdict or a gate on a case built for it.

The twelve receipts are FRL's synthetic step receipts (tests/test_frl_reduce.py's ``_step_rec``: every field FRL's
``step_binding`` checks) with MNULL's ``mnull`` block added. Losses are binary fractions, so every gap below is exact.
"""
import copy
import importlib.util
import json
import statistics
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MNULL = REPO / "bench" / "mnull"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mr = _load("mnull_reduce", MNULL / "mnull_reduce.py")
REAL_P1, REAL_P2 = mr.p1_verdict, mr.p2_verdict
frl_tests = _load("test_frl_reduce_for_mnull", REPO / "tests" / "test_frl_reduce.py")

STEP_TEXT = "HTG_FAMILY=mixtral\n"
BASE = [7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0]          # binary fractions: every gap is exact
H = "0123456789abcdef" * 4


def _sha(tag):
    return (tag.encode().hex() + H)[:64]


def _hashes(seed, step, arm, kind):
    """128 adapter hashes. After step 1 every arm's gradients and adapters are A's (the step-1 identity); after
    step 2 the arms differ."""
    who = "A" if step == "1" else arm
    return [[f"model.layers.{la}.mlp.experts.{t}", _sha(f"{seed}{step}{who}{kind}{la}{t}")]
            for la in range(32) for t in ("gate_up_lora_A", "gate_up_lora_B", "down_lora_A", "down_lora_B")]


def _shadow(an=900, ab=1000, bn=500, zero_rows=True, step2=None):
    rows = []
    for i in range(mr.SHADOW_ROWS):
        if i < mr.ZERO_ROWS and zero_rows:
            d = (0, 0, 0)
        elif step2 is not None and mr.G4_ROWS[0] <= i < mr.G4_ROWS[0] + 32:
            d = step2
        else:
            d = (an, ab, bn)
        rows.append([float(mr.ELEMENTS), *map(float, d), 1.0, 2.0, 1.0, 100.0, 50.0, 0.5])
    return rows


def _mnull(arm, seed, rec, shadow=None):
    if arm == "N":
        calls = sum(c[0] for c in rec["counters"])
        null = {"installed": True, "shipped_sha256_registered": mr.SHIPPED_SHA256,
                "installed_sha256": mr.SHIPPED_SHA256, "train_forward_is_patched": True,
                "patched_sha256": mr.PATCHED_SHA256, "namespace_same": True,
                "forward_calls": {"grad": calls, "no_grad": 0}, "backward_calls": mr.SHADOW_ROWS, "shadow_skipped": 0,
                "columns": list(mr.COLUMNS), "shadow": shadow if shadow is not None else _shadow()}
    else:
        null = {"installed": False, "shipped_sha256_registered": mr.SHIPPED_SHA256,
                "installed_sha256": mr.SHIPPED_SHA256, "train_forward_is_patched": False, "patched_sha256": None,
                "forward_calls": {"grad": 0, "no_grad": 0}, "backward_calls": 0, "shadow_skipped": 0,
                "columns": list(mr.COLUMNS), "shadow": []}
    steps = {st: {k: _hashes(seed, st, arm, k) for k in ("grad", "param")} for st in ("1", "2")}
    return {"arm": arm, "MNULL_ARM": arm, "null": null, "kit": {},
            "step_hashes": {"optimizer_steps": 9, "recorded_steps": [1, 2], "steps": steps}}


def _losses(gap, at=7):
    return [x + (gap if i == at else 0.0) for i, x in enumerate(BASE)]


def box(g_b=(0.0625, 0.0625, 0.0625), g_n=(0.0625, 0.0625, 0.0625), *, card="NVIDIA L40S", repeat=None,
        shadow=None, at=7):
    """Twelve receipts: per seed, A's losses BASE, B's and N's BASE plus g at step ``at`` (index)."""
    procs = {}
    for i, s in enumerate(mr.SEEDS):
        for arm, losses in (("A", BASE), ("B", _losses(g_b[i], at)), ("N", _losses(g_n[i], at))):
            rec = frl_tests._step_rec(mr.HTG_ARM[arm], "b", s, 1, list(losses), card=card)
            rec["frl"]["mnull"] = _mnull(arm, s, rec, shadow if arm == "N" else None)
            procs[(arm, s, 1)] = rec
    for arm in mr.ARMS:
        first = procs[(arm, mr.REPEAT_SEED, 1)]
        rec = frl_tests._step_rec(mr.HTG_ARM[arm], "b", mr.REPEAT_SEED, 2, list(first["losses"]), card=card)
        rg = (repeat or {}).get(arm, 0.0)
        rec["losses"] = [x + (rg if j == 4 else 0.0) for j, x in enumerate(first["losses"])]
        rec["frl"]["mnull"] = _mnull(arm, mr.REPEAT_SEED, rec, shadow if arm == "N" else None)
        procs[(arm, mr.REPEAT_SEED, 2)] = rec
    return procs


FRL_SAME = {s: list(BASE) for s in mr.SEEDS}             # G1's reference, as the box's own arm A (a passing G1)


def reduce(procs, frl_r=FRL_SAME, text=STEP_TEXT):
    return mr.reduce(procs, text, frl_r=frl_r, frl_t={s: list(BASE) for s in mr.SEEDS})


# --------------------------------------------------------------------------- #
# the constants and the shape
# --------------------------------------------------------------------------- #

def test_the_reducer_uses_the_standard_library_and_frls_reducer_only():
    src = (MNULL / "mnull_reduce.py").read_text()
    imports = {line.split()[1].split(".")[0] for line in src.splitlines() if line.startswith(("import ", "from "))}
    assert imports <= {"importlib", "json", "math", "re", "sys", "fractions", "pathlib"}, imports


def test_the_constants_are_the_registrations():
    assert mr.SEEDS == (1689, 2711, 3733) and mr.REPEAT_SEED == 1689 and mr.N_STEPS == 8
    assert mr.PROCS[:3] == [("A", 1689, 1), ("B", 1689, 1), ("N", 1689, 1)] and len(mr.PROCS) == 12
    assert mr.PROCS[-3:] == [("A", 1689, 2), ("B", 1689, 2), ("N", 1689, 2)]
    assert (mr.P1_GATE, mr.P2_BAR, mr.REPEAT_BAR) == (0.03, 0.01, 0.01)
    assert (mr.P1_HELD, mr.P1_FALSIFIED) == (mr.Fraction(1, 3), mr.Fraction(1, 4))
    assert (mr.G4_LOW, mr.G4_HIGH, mr.G4_BN_FLOOR) == (mr.Fraction(1, 3), 3, mr.Fraction(1, 4))
    assert (mr.SHADOW_ROWS, mr.ZERO_ROWS, mr.G4_ROWS, mr.ELEMENTS) == (288, 64, (64, 288), 4_194_304)
    text = (MNULL / "MNULL-PREREG.md").read_text()
    for h in (mr.SHIPPED_SHA256, mr.PATCHED_SHA256):
        assert h in text
    assert all(len(v) == 8 for v in (*mr.FRL_R.values(), *mr.FRL_T.values()))
    assert all(mr.FRL_R[s][:2] == mr.FRL_T[s][:2] for s in mr.SEEDS), "FRL's arms share steps 1 and 2"
    gb = statistics.median(mr.gap(mr.FRL_T[s], mr.FRL_R[s]) for s in mr.SEEDS)
    assert round(gb, 4) == 0.0819, "the declared G_B"


# --------------------------------------------------------------------------- #
# the verdicts
# --------------------------------------------------------------------------- #

def test_a_clean_box_reads_p1_and_p2_held_with_every_gate():
    doc = reduce(box())
    assert doc["run_void"] == [], doc["run_void"][:5]
    assert doc["verdicts"] == {"P1": "HELD", "P2": "HELD", "P3": "REPORTED"}
    assert all(g["passes"] for g in doc["gates"].values()), doc["gates"]
    assert doc["numbers"]["P1"]["G_B"] == doc["numbers"]["P1"]["G_N"] == 0.0625
    assert mr.LICENCE["P1 HELD G1"] in doc["licence"] and mr.LICENCE["G1 failed"] not in doc["licence"]
    assert doc["numbers"]["P3"]["G_NB"] == 0.0


def test_p1_falsified_when_n_moves_less_than_a_quarter_as_far():
    doc = reduce(box(g_n=(0.0078125,) * 3))
    assert doc["verdicts"]["P1"] == "FALSIFIED" and doc["verdicts"]["P2"] == "FALSIFIED"


@pytest.mark.parametrize("g_n,want", [(0.03125, "HELD"),             # exactly G_B / 3 (G_B = 0.09375)
                                      (0.0234375, "UNTESTED"),        # exactly G_B / 4: the band
                                      (0.025, "UNTESTED"),            # inside the band
                                      (0.0234375 - 2 ** -20, "FALSIFIED")])
def test_p1s_band_edges(g_n, want):
    doc = reduce(box(g_b=(0.09375,) * 3, g_n=(g_n,) * 3))
    assert doc["verdicts"]["P1"] == want, doc["numbers"]["P1"]


def test_p1_reads_medians_not_means():
    doc = reduce(box(g_b=(0.0625, 0.0625, 1.0), g_n=(0.0625, 0.03125, 0.03125)))
    assert doc["numbers"]["P1"]["G_B"] == 0.0625 and doc["verdicts"]["P1"] == "HELD"


def test_p1_untested_below_its_gate_and_tested_at_it():
    below = reduce(box(g_b=(0.0234375,) * 3))
    assert below["verdicts"]["P1"] == "UNTESTED" and below["numbers"]["P1"]["tested"] is False
    assert below["verdicts"]["P2"] == "HELD", "P2 has no G_B gate"
    at = reduce(box(g_b=(0.03,) * 3, g_n=(0.03,) * 3))
    assert at["numbers"]["P1"]["G_B"] == 0.03 and at["verdicts"]["P1"] == "HELD"


def test_p2_needs_more_than_its_bar():
    at = reduce(box(g_n=(0.01,) * 3))
    assert at["numbers"]["P1"]["G_N"] == 0.01 and at["verdicts"]["P2"] == "FALSIFIED"
    above = reduce(box(g_n=(0.015625,) * 3))
    assert above["verdicts"]["P2"] == "HELD"


def test_the_gap_is_the_largest_over_the_steps_not_the_last():
    doc = reduce(box(g_n=(0.0625,) * 3, at=4))
    assert doc["numbers"]["P1"]["G_N"] == 0.0625 and doc["verdicts"]["P1"] == "HELD"


# --------------------------------------------------------------------------- #
# the gates
# --------------------------------------------------------------------------- #

def test_g1_failing_keeps_the_verdict_and_narrows_the_licence():
    off = {s: list(BASE) for s in mr.SEEDS}
    off[2711][5] += 2 ** -40                     # one loss, one part in 2^40 away from FRL's
    doc = reduce(box(), frl_r=off)
    assert doc["gates"]["G1"]["passes"] is False and doc["verdicts"]["P1"] == "HELD"
    assert mr.LICENCE["G1 failed"] in doc["licence"] and mr.LICENCE["P1 HELD G1"] not in doc["licence"]


def test_g1_reads_frls_real_losses_by_default():
    doc = mr.reduce(box(), STEP_TEXT)
    assert doc["gates"]["G1"]["passes"] is False, "a synthetic arm A is not FRL's L40S"


def test_an_arm_that_does_not_repeat_makes_p1_and_p2_untested():
    doc = reduce(box(repeat={"N": 0.015625}))
    assert doc["gates"]["G2"]["passes"] is False
    assert doc["verdicts"]["P1"] == doc["verdicts"]["P2"] == "UNTESTED"
    ok = reduce(box(repeat={"N": 0.0078125}))
    assert ok["gates"]["G2"]["passes"] is True and ok["verdicts"]["P1"] == "HELD"


@pytest.mark.parametrize("what", ["loss", "grad"])
@pytest.mark.parametrize("arm", ["B", "N"])
def test_g3_an_arm_that_moves_before_step_3_is_untested(what, arm):
    procs = box()
    rec = procs[(arm, 2711, 1)]
    if what == "loss":
        rec["losses"][1] += 2 ** -20
    else:
        rec["frl"]["mnull"]["step_hashes"]["steps"]["1"]["grad"][7][1] = _sha("other")
    doc = reduce(procs)
    assert doc["gates"]["G3"]["passes"] is False and doc["verdicts"]["P1"] == "UNTESTED"


@pytest.mark.parametrize("an,ab,bn,ok", [(3000, 1000, 500, True), (3001, 1000, 500, False), (333, 1000, 500, False),
                                         (334, 1000, 500, True), (900, 1000, 250, True), (900, 1000, 249, False),
                                         (0, 0, 0, False)])
def test_g4_size_and_third_rounding_bounds(an, ab, bn, ok):
    doc = reduce(box(shadow=_shadow(an, ab, bn)))
    assert doc["gates"]["G4"]["passes"] is ok, doc["gates"]["G4"]
    assert doc["verdicts"]["P1"] == ("HELD" if ok else "UNTESTED")


def test_g4_needs_zero_counts_where_every_b_is_zero():
    doc = reduce(box(shadow=_shadow(zero_rows=False)))
    assert doc["gates"]["G4"]["passes"] is False and doc["verdicts"]["P1"] == "UNTESTED"


def test_g4_pools_steps_2_to_8():
    doc = reduce(box(shadow=_shadow(an=1000, ab=1000, bn=500, step2=(10 ** 6, 10, 10))))
    assert doc["gates"]["G4"]["passes"] is False, "step 2's rows are in the pool"


# --------------------------------------------------------------------------- #
# binding: VOID
# --------------------------------------------------------------------------- #

def _void(procs):
    doc = reduce(procs)
    return doc["verdicts"]["P1"], doc["verdicts"]["P2"], doc["run_void"]


@pytest.mark.parametrize("mutate", [
    lambda p: p.pop(("N", 3733, 1)),
    lambda p: p[("N", 1689, 1)]["frl"]["mnull"]["null"].update(installed=False),
    lambda p: p[("N", 1689, 1)]["frl"]["mnull"]["null"].update(patched_sha256="0" * 64),
    lambda p: p[("N", 1689, 1)]["frl"]["mnull"]["null"].update(installed_sha256="0" * 64),
    lambda p: p[("N", 1689, 1)]["frl"]["mnull"]["null"].update(namespace_same=False),
    lambda p: p[("N", 1689, 1)]["frl"]["mnull"]["null"].update(backward_calls=287),
    lambda p: p[("N", 1689, 1)]["frl"]["mnull"]["null"]["forward_calls"].update(grad=1),
    lambda p: p[("N", 1689, 1)]["frl"]["mnull"]["null"]["shadow"].pop(),
    lambda p: p[("N", 1689, 1)]["frl"]["mnull"]["null"]["shadow"][5].__setitem__(0, 7.0),
    lambda p: p[("A", 2711, 1)]["frl"]["mnull"]["null"].update(installed=True),
    lambda p: p[("B", 2711, 1)]["frl"]["mnull"]["null"].update(installed_sha256="0" * 64),
    lambda p: p[("B", 2711, 1)]["frl"]["mnull"].update(arm="N"),
    lambda p: p[("A", 1689, 2)]["frl"]["mnull"]["step_hashes"].update(optimizer_steps=8),
    lambda p: p[("A", 1689, 2)]["frl"]["mnull"]["step_hashes"]["steps"]["2"]["param"].pop(),
    lambda p: p[("B", 3733, 1)].update(flag_at_enable="rows"),           # FRL's binding: the arm's gather
    lambda p: p[("N", 3733, 1)]["frl"].update(token_ids_sha256="other"),  # the seed's ids
    lambda p: p[("B", 2711, 1)].update(versions={"torch": "y"}),          # the box's versions
    lambda p: p[("A", 3733, 1)]["frl"]["mnull"].update(kit={"mnull_null.py": "0" * 64}),   # the box's kit files
], ids=["missing", "not-installed", "patched-sha", "installed-sha", "namespace", "backward", "forward-calls",
        "shadow-rows", "shadow-elements", "A-installed", "B-source", "arm-name", "optimizer-steps", "hash-count",
        "frl-binding", "seed-ids", "versions", "kit"])
def test_a_process_that_does_not_bind_voids_p1_and_p2(mutate):
    procs = box()
    mutate(procs)
    p1, p2, why = _void(procs)
    assert (p1, p2) == ("VOID", "VOID") and why


def test_p3_keeps_every_pairs_gaps():
    doc = reduce(box(g_b=(0.0625,) * 3, g_n=(0.125,) * 3))
    gaps = doc["numbers"]["P3"]["gaps_per_step"]
    assert gaps["B-A_1689"][-1] == 0.0625 and gaps["N-A_1689"][-1] == 0.125 and gaps["N-B_1689"][-1] == 0.0625
    assert len(gaps) == 9 and doc["numbers"]["P3"]["g_NB"]["2711"] == 0.0625


def test_p3_reports_the_gap_against_the_descent_amendment_1():
    doc = reduce(box(g_b=(0.0625,) * 3, g_n=(0.125,) * 3))
    d = doc["numbers"]["P3"]["descent"]
    assert d["D"] == {"1689": 7.0, "2711": 7.0, "3733": 7.0} and d["median_D"] == 7.0
    assert d["g_B_over_D"]["2711"] == 0.0625 / 7.0 and d["median_g_N_over_D"] == 0.125 / 7.0
    assert d["median_g_NB_over_D"] == 0.0625 / 7.0
    assert doc["verdicts"]["P1"] == "HELD", "the normalized gap carries no bar: P1 reads the raw gaps"


def test_a_void_box_reports_nothing():
    procs = box()
    procs.pop(("B", 1689, 2))
    doc = reduce(procs)
    assert doc["verdicts"] == {"P1": "VOID", "P2": "VOID", "P3": "VOID"} and "P3" not in doc["numbers"]


def test_void_comes_before_untested():
    procs = box(g_b=(0.0078125,) * 3, repeat={"A": 0.5})                 # untested twice over
    procs[("N", 2711, 1)]["frl"]["mnull"]["null"].update(backward_calls=0)
    assert _void(procs)[:2] == ("VOID", "VOID")


def test_a_family_other_than_mixtral_voids():
    assert reduce(box(), text="HTG_FAMILY=olmoe\n")["verdicts"]["P1"] == "VOID"
    assert reduce(box(), text=None)["verdicts"]["P1"] == "VOID"


# --------------------------------------------------------------------------- #
# the mutants the registration lists: each moves a verdict or a gate on its case
# --------------------------------------------------------------------------- #

def _inverted(void, tested, G_B, G_N):
    v, why = REAL_P1(void, tested, G_B, G_N)
    return {"HELD": "FALSIFIED", "FALSIFIED": "HELD"}.get(v, v), why


def _untested_first(void, tested, G_B, G_N):
    if not tested:
        return "UNTESTED", None
    return REAL_P1(void, tested, G_B, G_N)


def _p2_at_least(void, tested, G_N):
    if void or not tested:
        return REAL_P2(void, tested, G_N)
    return "HELD" if G_N >= mr.P2_BAR else "FALSIFIED"


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def _last_step(a, b):
    return abs(a[-1] - b[-1])


def _g1_close(loss, frl_r, frl_t):
    ok = all(all(abs(x - y) <= 1e-6 for x, y in zip(loss[("A", s, 1)], frl_r[s])) for s in mr.SEEDS)
    return ok, {}


def _always(*a):
    return True, {}


OFF = {s: list(BASE) for s in mr.SEEDS}
OFF[1689][6] += 2 ** -40

MUTANTS = {
    "the bar's direction": ({"p1_verdict": _inverted}, dict(), "P1", "HELD"),
    "a mean for the median": ({"median": _mean}, dict(g_b=(0.0625, 0.0625, 1.0), g_n=(0.0625, 0.03125, 0.03125)),
                              "P1", "HELD"),
    "the last step for the largest gap": ({"gap": _last_step}, dict(g_n=(0.0625,) * 3, at=4), "P1", "HELD"),
    "the second draw for the first": ({"FIRST": 2}, dict(), "P1", "HELD"),
    "no G_B gate": ({"P1_GATE": 0.0}, dict(g_b=(0.0234375,) * 3), "P1", "UNTESTED"),
    "the band's bounds swapped": ({"P1_HELD": mr.Fraction(1, 4), "P1_FALSIFIED": mr.Fraction(1, 3)},
                                  dict(g_b=(0.09375,) * 3, g_n=(0.025,) * 3), "P1", "UNTESTED"),
    "no repeat check": ({"g2": _always}, dict(repeat={"N": 0.015625}), "P1", "UNTESTED"),
    "no G3": ({"g3": _always}, "g3-case", "P1", "UNTESTED"),
    "G4's bounds widened": ({"G4_HIGH": 5}, dict(shadow=_shadow(4000, 1000, 500)), "P1", "UNTESTED"),
    "G4's bounds reversed": ({"G4_LOW": 3, "G4_HIGH": mr.Fraction(1, 3)}, dict(), "P1", "HELD"),
    "G4's B-N floor lowered": ({"G4_BN_FLOOR": mr.Fraction(1, 10)}, dict(shadow=_shadow(900, 1000, 200)), "P1",
                               "UNTESTED"),
    "G4's zero rows unchecked": ({"ZERO_ROWS": 0}, dict(shadow=_shadow(zero_rows=False)), "P1", "UNTESTED"),
    "G4 read at a shifted window": ({"G4_ROWS": (96, 288)}, dict(shadow=_shadow(step2=(10 ** 6, 10, 10))), "P1",
                                    "UNTESTED"),
    "UNTESTED before VOID": ({"p1_verdict": _untested_first}, "void-case", "P1", "VOID"),
    ">= for P2's >": ({"p2_verdict": _p2_at_least}, dict(g_n=(0.01,) * 3), "P2", "FALSIFIED"),
}


def _case(spec):
    if spec == "g3-case":
        procs = box()
        procs[("N", 2711, 1)]["losses"][1] += 2 ** -20
        return procs, FRL_SAME
    if spec == "void-case":
        procs = box(g_b=(0.0078125,) * 3)
        procs[("N", 2711, 1)]["frl"]["mnull"]["null"].update(backward_calls=0)
        return procs, FRL_SAME
    return box(**spec), FRL_SAME


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_each_listed_mutant_moves_its_cases_verdict(monkeypatch, name):
    patch, spec, which, right = MUTANTS[name]
    procs, ref = _case(spec)
    assert reduce(copy.deepcopy(procs), frl_r=ref)["verdicts"][which] == right
    for attr, value in patch.items():
        monkeypatch.setattr(mr, attr, value)
    try:
        got = reduce(copy.deepcopy(procs), frl_r=ref)["verdicts"][which]
    except (KeyError, IndexError, TypeError):
        return                                   # a raise counts as red
    assert got != right, f"the mutant '{name}' leaves {which} at {got}"


def test_the_g1_tolerance_mutant_moves_g1(monkeypatch):
    assert reduce(box(), frl_r=OFF)["gates"]["G1"]["passes"] is False
    monkeypatch.setattr(mr, "g1", _g1_close)
    assert reduce(box(), frl_r=OFF)["gates"]["G1"]["passes"] is True


def test_the_g1_failure_made_untested_mutant_moves_p1(monkeypatch):
    real = REAL_P1
    assert reduce(box(), frl_r=OFF)["verdicts"]["P1"] == "HELD"
    seen = {}

    def gated_on_g1(void, tested, G_B, G_N):
        return ("UNTESTED", None) if seen.get("g1") is False else real(void, tested, G_B, G_N)

    real_g1 = mr.g1

    def spy(*a):
        ok, d = real_g1(*a)
        seen["g1"] = ok
        return ok, d

    monkeypatch.setattr(mr, "g1", spy)
    monkeypatch.setattr(mr, "p1_verdict", gated_on_g1)
    assert reduce(box(), frl_r=OFF)["verdicts"]["P1"] == "UNTESTED"


def test_the_reducer_writes_its_verdict_from_a_run_dir(tmp_path):
    (tmp_path / "receipts").mkdir()
    for (arm, s, d), rec in box().items():
        (tmp_path / "receipts" / f"step_{arm}_{s}_{d}.json").write_text(json.dumps(rec))
    (tmp_path / "htg_family.env").write_text(STEP_TEXT)
    assert mr.main(["mnull_reduce.py", str(tmp_path)]) == 0
    doc = json.loads((tmp_path / "mnull_verdict.json").read_text())
    assert doc["schema"] == "mnull-verdict/1" and doc["run_void"] == []
    assert doc["gates"]["G1"]["passes"] is False, "against FRL's real losses a synthetic box does not reproduce"
