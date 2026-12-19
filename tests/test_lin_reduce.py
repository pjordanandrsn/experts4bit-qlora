# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane LIN's reducer (bench/lin/lin_reduce.py, LIN-PREREG.md as Amendments 1 to 3 amend it) on synthetic receipts: every
verdict path, the bars at their edges, Amendment 1's clip-factor gate, data digests, DIVERGED rule and boxes, Amendment
3's fused-path rule, and mutants
(a wrong bar, a swapped ratio, a swapped width, another statistic, a wrong k tolerance) that the edge cases turn red.

The synthetic receipts (``lin_reduce.synthetic``) obey the registration's mechanism: against ``fanin_normal`` the first
backward's B-gradient RMS and ``||dW||`` are exactly sqrt(3 d_in) / r smaller and B's update is the same; against
``fanin_uniform`` 2 % off that. Each edge case moves one cell of one seed to just inside or just outside its bar.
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
    spec = importlib.util.spec_from_file_location("lin_reduce_under_test", LIN / "lin_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def lr():
    return _load()


ALL_HELD = {"P1": "HELD", "P1u": "HELD", "P2": "HELD", "P2u": "HELD", "P3": "HELD", "P3u": "REPORTED", "P4": "REPORTED",
            "P5": "HELD", "P6": "HELD", "P7": "REPORTED"}


def _runs(lr, **kw):
    return lr.synthetic_runs(**kw)


def _reduce(lr, receipts, launches, **kw):
    return lr.reduce(receipts, launches, lr.HEAD, lr.TREE, **kw)


def _put(rec, which, proj, value):
    if which == "first_backward":
        rec["first_backward"][proj]["rms"] = value
    elif which == "b_update":
        rec["first_nonzero_lr"]["b_update"][proj]["rms"] = value
    else:
        rec["first_nonzero_lr"]["delta_w"][proj]["fro"] = value


def _with_ratio(lr, name, target, rank=2, proj="gate_up", seed=0):
    """Receipts where one cell's ratio, ``normal`` over the prediction's other draw, is ``target``."""
    which, other = lr.TABLE[name][:2]
    receipts, launches = _runs(lr)
    va = lr.quantity(receipts[(seed, rank, "normal")], which, proj)
    _put(receipts[(seed, rank, other)], which, proj, va / target)
    return receipts, launches


def _scale(lr, proj, rank):
    return math.sqrt(3 * lr.D_IN[proj]) / rank


# --------------------------------------------------------------------------- #
# the mechanism, read whole
# --------------------------------------------------------------------------- #

def test_the_self_test_passes(lr, capsys):
    assert lr.self_test() == 0 and "lin_reduce self-test OK" in capsys.readouterr().out


def test_receipts_that_obey_the_mechanism_hold_every_strict_prediction(lr):
    doc = _reduce(lr, *_runs(lr))
    assert doc["verdicts"] == ALL_HELD
    assert doc["kinds"] == {"P1": "STRICT", "P1u": "STRICT", "P2": "STRICT", "P2u": "STRICT", "P3": "STRICT",
                            "P3u": "REPORTING", "P4": "REPORTING", "P5": "STRICT", "P6": "STRICT", "P7": "REPORTING"}
    assert {v["status"] for v in doc["runs"].values()} == {"OK"} and len(doc["runs"]) == 36
    p1 = doc["numbers"]["P1"]["cells"]
    assert len(p1) == 4 * 2 * 3 and all(c["ok"] for c in p1)
    cell = next(c for c in p1 if (c["rank"], c["proj"], c["seed"]) == (2, "gate_up", 0))
    assert math.isclose(cell["expected"], math.sqrt(3 * 2048) / 2) and math.isclose(cell["expected"], 39.191835884530846)
    down = next(c for c in p1 if (c["rank"], c["proj"]) == (16, "down"))
    assert math.isclose(down["expected"], math.sqrt(3 * 512) / 16) and abs(down["deviation"]) < 1e-12
    assert doc["numbers"]["P3u"]["meets_bar"] is True and doc["numbers"]["P4"]["meets_bar"] is True


def test_the_registered_widths_and_bars():
    lr = _load()
    assert lr.D_IN == {"gate_up": 2048, "down": 512} and lr.RANKS == (2, 4, 8, 16) and lr.SEEDS == (0, 1, 2)
    assert (lr.P1_TOL, lr.P1U_TOL, lr.P3_TOL, lr.P3U_TOL) == (0.01, 0.05, 0.02, 0.25)
    assert (lr.P2_BAND, lr.P2U_BAND) == ((0.99, 1.01), (0.90, 1.10))
    assert (lr.P5_FLOOR, lr.P5_SE_MULT, lr.P5_LOW_RANK, lr.P5_HIGH_RANK) == (0.01, 3, 2, 16)
    assert (lr.P6_MEM_TOL, lr.P6_TIME_TOL, lr.P4_RANK) == (0.005, 0.03, 2)
    assert lr.REVISION == "995ad96eacd98c81ed38be0c5b274b04031597b0"
    assert lr.REGISTERED_ENV == {"LR": "2e-4", "STEPS": "200", "GRAD_ACCUM": "4", "SEQ": "192", "N_TRAIN": "2000",
                                 "EVAL_EVERY": "50"}
    assert lr.PATH_ENV == {"FAST_TRAIN": "1"} and (lr.SCHEMA, lr.PREFLIGHT_SCHEMA) == ("lin-receipt/3", "lin-preflight/2")
    text = (LIN / "LIN-PREREG.md").read_text(encoding="utf-8")
    for row in ("| P1 | first-backward `B`-gradient RMS, `normal` over `fanin_normal` | √(3·d_in)/r within 1%, per rank, "
                "gate/up and down | STRICT |",
                "| P1u | the same, over `fanin_uniform` | within 5% | STRICT |",
                "| P2 | `B`'s update RMS at the first non-zero step, `normal` over `fanin_normal` | within [0.99, 1.01] | "
                "STRICT |",
                "| P2u | the same, over `fanin_uniform` | within [0.90, 1.10] | STRICT |",
                "| P3 | ‖ΔW‖_F at that step, `normal` over `fanin_normal` | √(3·d_in)/r within 2% | STRICT |",
                "| P3u | the same, over `fanin_uniform` | within 25% | REPORTING |",
                "| P6 | peak memory and median step time across the three draws at one rank | memory within 0.5%, time "
                "within 3% | STRICT |"):
        assert row in text, row


# --------------------------------------------------------------------------- #
# the bars at their edges (each case also kills a mutant below)
# --------------------------------------------------------------------------- #

def _edge_cases(lr):
    """(name, prediction, receipts, launches, the verdict the registration gives)."""
    e = _scale(lr, "gate_up", 2)
    cases = [
        ("P1 +0.9 %", "P1", *_with_ratio(lr, "P1", e * 1.009), "HELD"),
        ("P1 +1.1 %", "P1", *_with_ratio(lr, "P1", e * 1.011), "FALSIFIED"),
        ("P1 -1.1 %", "P1", *_with_ratio(lr, "P1", e * 0.989), "FALSIFIED"),
        ("P1u +4.9 %", "P1u", *_with_ratio(lr, "P1u", e * 1.049), "HELD"),
        ("P1u +5.1 %", "P1u", *_with_ratio(lr, "P1u", e * 1.051), "FALSIFIED"),
        ("P2 0.991", "P2", *_with_ratio(lr, "P2", 0.991), "HELD"),
        ("P2 0.989", "P2", *_with_ratio(lr, "P2", 0.989), "FALSIFIED"),
        ("P2 1.011", "P2", *_with_ratio(lr, "P2", 1.011), "FALSIFIED"),
        ("P2u 1.09", "P2u", *_with_ratio(lr, "P2u", 1.09), "HELD"),
        ("P2u 1.11", "P2u", *_with_ratio(lr, "P2u", 1.11), "FALSIFIED"),
        ("P3 +1.9 %", "P3", *_with_ratio(lr, "P3", e * 1.019), "HELD"),
        ("P3 +2.1 %", "P3", *_with_ratio(lr, "P3", e * 1.021), "FALSIFIED"),
    ]
    down = _scale(lr, "down", 16)
    cases.append(("P1 down r16 +1.1 %", "P1", *_with_ratio(lr, "P1", down * 1.011, rank=16, proj="down"), "FALSIFIED"))
    cases.append(("P1 down r16 +0.9 %", "P1", *_with_ratio(lr, "P1", down * 1.009, rank=16, proj="down"), "HELD"))
    return cases


def test_each_bar_at_its_edge(lr):
    for name, pred, receipts, launches, want in _edge_cases(lr):
        assert _reduce(lr, receipts, launches)["verdicts"][pred] == want, name


def test_p3u_is_reported_with_whether_its_bar_is_met(lr):
    e = _scale(lr, "gate_up", 2)
    inside = _reduce(lr, *_with_ratio(lr, "P3u", e * 1.24))
    outside = _reduce(lr, *_with_ratio(lr, "P3u", e * 1.26))
    assert inside["verdicts"]["P3u"] == outside["verdicts"]["P3u"] == "REPORTED"
    assert inside["numbers"]["P3u"]["meets_bar"] is True and outside["numbers"]["P3u"]["meets_bar"] is False


def test_p4_reports_whether_normal_clips_at_least_as_often(lr):
    receipts, launches = _runs(lr)
    for s in lr.SEEDS:
        receipts[(s, 2, "fanin_uniform")] = lr.synthetic(s, 2, "fanin_uniform", clip=0.6)
    doc = _reduce(lr, receipts, launches)
    assert doc["verdicts"]["P4"] == "REPORTED" and doc["numbers"]["P4"]["meets_bar"] is False
    assert doc["numbers"]["P4"]["mean_share"] == pytest.approx({"normal": 0.5, "fanin_uniform": 0.6, "fanin_normal": 0.1})
    for s in lr.SEEDS:                  # only r = 2 counts
        receipts[(s, 2, "fanin_uniform")] = lr.synthetic(s, 2, "fanin_uniform")
        receipts[(s, 4, "fanin_uniform")] = lr.synthetic(s, 4, "fanin_uniform", clip=0.9)
    assert _reduce(lr, receipts, launches)["numbers"]["P4"]["meets_bar"] is True


# --------------------------------------------------------------------------- #
# P5
# --------------------------------------------------------------------------- #

def _p5(lr, fan, nor, rank=2, draw="fanin_normal", base=None):
    """Receipts whose step-200 held-out losses are ``fan`` and ``nor`` (one per seed) at ``rank`` for ``draw``."""
    receipts, launches = base or _runs(lr)
    for s, (f, n) in enumerate(zip(fan, nor)):
        receipts[(s, rank, draw)]["eval"]["at"]["200"] = f
        receipts[(s, rank, "normal")]["eval"]["at"]["200"] = n
    return receipts, launches


def test_p5_reads_delta_and_se_as_registered(lr):
    receipts, launches = _p5(lr, [1.60, 1.62, 1.61], [1.50, 1.53, 1.51])
    doc = _reduce(lr, receipts, launches)
    cell = doc["numbers"]["P5"]["cells"]["r2 fanin_normal"]
    delta = (1.60 + 1.62 + 1.61) / 3 - (1.50 + 1.53 + 1.51) / 3
    s_f, s_n = 0.01, math.sqrt(((1.50 - 1.5133333) ** 2 + (1.53 - 1.5133333) ** 2 + (1.51 - 1.5133333) ** 2) / 2)
    se = math.sqrt(s_f ** 2 / 3 + s_n ** 2 / 3)
    assert math.isclose(cell["delta"], delta, rel_tol=1e-9) and math.isclose(cell["se"], se, rel_tol=1e-5)
    assert math.isclose(cell["bar"], max(0.01, 3 * se), rel_tol=1e-5) and cell["reading"] == "DIFFERENT"
    assert doc["verdicts"]["P5"] == "HELD"


@pytest.mark.parametrize("fan,nor,reading", [
    ([1.509, 1.509, 1.509], [1.5, 1.5, 1.5], "NO DIFFERENCE DETECTED"),      # SE 0: the 0.01 floor binds
    ([1.511, 1.511, 1.511], [1.5, 1.5, 1.5], "DIFFERENT"),
    ([1.50, 1.56, 1.53], [1.50, 1.50, 1.50], "NO DIFFERENCE DETECTED"),       # |Delta| 0.03 < 3 SE (0.052)
    ([1.55, 1.56, 1.57], [1.50, 1.50, 1.50], "DIFFERENT"),                    # |Delta| 0.06 > 3 SE (0.017)
])
def test_p5_floor_and_three_se(lr, fan, nor, reading):
    doc = _reduce(lr, *_p5(lr, fan, nor))
    assert doc["numbers"]["P5"]["cells"]["r2 fanin_normal"]["reading"] == reading


def test_p5_falsified_when_r2_reads_no_difference(lr):
    doc = _reduce(lr, *_p5(lr, [1.505, 1.515, 1.525], [1.5, 1.51, 1.52]))
    assert doc["numbers"]["P5"]["cells"]["r2 fanin_normal"]["reading"] == "NO DIFFERENCE DETECTED"
    assert doc["verdicts"]["P5"] == "FALSIFIED" and doc["numbers"]["P5"]["first_half"] is False


def test_p5_falsified_when_a_fanin_draw_is_better_at_r2(lr):
    doc = _reduce(lr, *_p5(lr, [1.40, 1.41, 1.42], [1.50, 1.51, 1.52], draw="fanin_uniform"))
    cell = doc["numbers"]["P5"]["cells"]["r2 fanin_uniform"]
    assert cell["reading"] == "DIFFERENT" and cell["delta"] < 0 and doc["verdicts"]["P5"] == "FALSIFIED"


def test_p5_falsified_when_r16_is_not_smaller(lr):
    base = _p5(lr, [1.56, 1.57, 1.58], [1.50, 1.51, 1.52], rank=2)
    doc = _reduce(lr, *_p5(lr, [1.57, 1.58, 1.59], [1.50, 1.51, 1.52], rank=16, base=base))
    assert doc["numbers"]["P5"]["first_half"] is True and doc["numbers"]["P5"]["second_half"] is False
    assert doc["verdicts"]["P5"] == "FALSIFIED"
    doc = _reduce(lr, *_p5(lr, [1.55, 1.56, 1.57], [1.50, 1.51, 1.52], rank=16,
                           base=_p5(lr, [1.56, 1.57, 1.58], [1.50, 1.51, 1.52], rank=2)))
    assert doc["verdicts"]["P5"] == "HELD"


def test_p5_reads_the_step_200_evaluation_not_the_earlier_ones(lr):
    receipts, launches = _runs(lr)
    for s in lr.SEEDS:
        for d in lr.FANIN:
            receipts[(s, 2, d)]["eval"]["at"]["150"] = 0.1          # reported, not graded
            receipts[(s, 2, d)]["eval"]["after"] = 0.1
    assert _reduce(lr, receipts, launches)["verdicts"]["P5"] == "HELD"


# --------------------------------------------------------------------------- #
# P6
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("mem,wall,want", [
    ((1.0, 1.004, 1.0), (1.0, 1.0, 1.0), "HELD"),
    ((1.0, 1.006, 1.0), (1.0, 1.0, 1.0), "FALSIFIED"),
    ((1.0, 1.0, 1.0), (1.0, 1.029, 0.9995), "HELD"),
    ((1.0, 1.0, 1.0), (0.99, 1.0, 1.021), "FALSIFIED"),        # 3.1 % from the smallest to the largest
])
def test_p6_memory_and_median_step_time(lr, mem, wall, want):
    receipts, launches = _runs(lr)
    for d, m, w in zip(lr.DRAWS, mem, wall):
        receipts[(1, 8, d)] = lr.synthetic(1, 8, d, wall=w, mem=int(30_000_000_000 * m))
    assert _reduce(lr, receipts, launches)["verdicts"]["P6"] == want


def test_p6_reads_the_median_not_the_mean(lr):
    receipts, launches = _runs(lr)
    rec = receipts[(2, 16, "fanin_normal")]
    for s in rec["steps"][:20]:
        s["wall_s"] = 100.0                                     # 20 slow steps of 200: the median does not move
    assert _reduce(lr, receipts, launches)["verdicts"]["P6"] == "HELD"


# --------------------------------------------------------------------------- #
# VOID, DIVERGED, UNTESTED
# --------------------------------------------------------------------------- #

def _void_case(lr, edit):
    receipts, launches = _runs(lr)
    edit(receipts, launches)
    return _reduce(lr, receipts, launches)


VOIDS = {
    "missing": (lambda r, la: r.pop((1, 4, "normal")), "receipt missing"),
    "package tree": (lambda r, la: r[(1, 4, "normal")]["package"].update(package_tree="9" * 40), "installed package tree"),
    "package commit": (lambda r, la: r[(1, 4, "normal")]["package"].update(e4b_commit="9" * 40), "installed package commit"),
    "package files": (lambda r, la: r[(1, 4, "normal")]["package"].update(package_files_sha256="9" * 64),
                      "installed package's files"),
    "revision": (lambda r, la: r[(1, 4, "normal")]["model"].update(revision="9" * 40, snapshot="9" * 40), "model revision"),
    "snapshot": (lambda r, la: r[(1, 4, "normal")]["model"].update(snapshot="9" * 40), "not the snapshot"),
    "another arm": (lambda r, la: r[(1, 4, "normal")]["arm"].update(rank=8), "not this arm's receipt"),
    "another lr": (lambda r, la: r[(1, 4, "normal")]["env"].update(LR="1e-4"), "not the registered configuration"),
    "another alpha": (lambda r, la: r[(1, 4, "normal")]["env"].update(ALPHA="4"), "not the registered configuration"),
    "another draw": (lambda r, la: r[(1, 4, "normal")]["draw_check"].update(lora_init=["fanin_normal"]), "the adapters drew"),
    "a rehearsal": (lambda r, la: r[(1, 4, "normal")].update(rehearsal={"LIN_REHEARSAL_STEPS": "4"}), "a rehearsal"),
    "a failed process": (lambda r, la: r[(1, 4, "normal")].update(error="OutOfMemoryError: x"), "the process failed"),
    "short run": (lambda r, la: r[(1, 4, "normal")]["steps"].pop(), "optimizer steps recorded"),
    # Amendment 3, section 7: off the fused expert path, or partly on it
    "the reference loop": (lambda r, la: r[(1, 4, "normal")]["path"].update(fast_train=False), "fast_train is False"),
    "FAST_TRAIN not in the env": (lambda r, la: r[(1, 4, "normal")]["env"].pop("FAST_TRAIN"),
                                  "not the registered configuration: ['FAST_TRAIN']"),
    "a module skipped": (lambda r, la: r[(1, 4, "normal")]["path"]["fused"].update(patched=39, skipped={"x": 1}),
                         "the fused path patched 39"),
    "no dgrad": (lambda r, la: r[(1, 4, "normal")]["path"]["fused"].update(dgrad=[False, True]), "dgrad reads"),
    "layer-major": (lambda r, la: r[(1, 4, "normal")]["path"].update(layer_major=True), "layer-major"),
    "prefetch engaged": (lambda r, la: r[(1, 4, "normal")]["path"]["backward_prefetch"].update(engaged=True),
                         "backward_prefetch engaged"),
    "index cache engaged": (lambda r, la: r[(1, 4, "normal")]["path"]["backward_index_cache"].update(engaged=True),
                            "backward_index_cache engaged"),
}


@pytest.mark.parametrize("case", sorted(VOIDS))
def test_a_void_run_leaves_its_predictions_untested(lr, case):
    edit, why = VOIDS[case]
    doc = _void_case(lr, edit)
    run = doc["runs"]["lin_s1_r4_normal"]
    assert run["status"] == "VOID" and any(why in w for w in run["why"]), run
    assert sum(v["status"] == "VOID" for v in doc["runs"].values()) == 1
    v = doc["verdicts"]
    assert all(v[p] == "UNTESTED" for p in ("P1", "P1u", "P2", "P2u", "P3", "P3u", "P6", "P7")), v
    assert v["P4"] == "REPORTED" and v["P5"] == "HELD", "r = 4 is not read by P4 or P5"


@pytest.mark.parametrize("edit,why", [
    (lambda la: la.update({1: {**la[1], "main_merged": False}}), "not current main merged"),
    (lambda la: la.update({1: {**la[1], "lane_head": "9" * 40}}), "not the lane head"),
    (lambda la: la.pop(1), "no launch record"),
], ids=["main-not-merged", "another-head", "no-launch-record"])
def test_a_box_launched_off_the_lane_head_voids_every_run_it_made(lr, edit, why):
    receipts, launches = _runs(lr)
    edit(launches)
    doc = _reduce(lr, receipts, launches)
    for k, v in doc["runs"].items():
        assert (v["status"] == "VOID") == k.startswith("lin_s1_"), k
        if k.startswith("lin_s1_"):
            assert any(why in w for w in v["why"]), v
    assert set(doc["verdicts"].values()) == {"UNTESTED"}


def test_a_nan_loss_is_diverged_a_result_not_a_void(lr):
    receipts, launches = _runs(lr)
    receipts[(2, 2, "fanin_normal")]["steps"][150]["loss"] = "nan"
    doc = _reduce(lr, receipts, launches)
    assert doc["runs"]["lin_s2_r2_fanin_normal"] == {"status": "DIVERGED", "why": []}
    v = doc["verdicts"]
    assert v["P1"] == v["P2"] == v["P3"] == "HELD", "a NaN at step 151 does not touch the first two steps"
    assert v["P4"] == "DIVERGED" and v["P6"] == "HELD" and v["P7"] == "REPORTED"
    # Amendment 1, section 4: its P4, P5 and P7 entries read DIVERGED; any P5 comparison with it is UNTESTED
    n = doc["numbers"]
    assert n["P4"]["shares"]["fanin_normal"]["2"] == "DIVERGED"
    assert n["P7"]["cells"]["r2 gate_up fanin_normal"]["per_seed"]["2"] == "DIVERGED"
    assert n["P7"]["cells"]["r2 gate_up fanin_normal"]["of_means"] is None
    cell = n["P5"]["cells"]["r2 fanin_normal"]
    assert cell["fanin"][2] == "DIVERGED" and cell["reading"] == "UNTESTED" and "DIVERGED" in cell["why"]
    assert n["P5"]["cells"]["r2 fanin_uniform"]["reading"] == "DIFFERENT"
    assert n["P5"]["first_half"] == "UNTESTED" and n["P5"]["second_half"] == "UNTESTED" and v["P5"] == "UNTESTED"


def test_a_nonfinite_first_step_value_reads_diverged(lr):
    receipts, launches = _runs(lr)
    receipts[(0, 8, "fanin_normal")]["first_backward"]["down"]["rms"] = "nan"
    receipts[(0, 8, "fanin_normal")]["steps"][0]["loss"] = "nan"
    doc = _reduce(lr, receipts, launches)
    assert doc["verdicts"]["P1"] == "DIVERGED" and doc["verdicts"]["P1u"] == "HELD"


def test_untested_wins_over_diverged_and_both_are_reported_per_cell(lr):
    receipts, launches = _runs(lr)
    receipts.pop((0, 16, "normal"))
    receipts[(1, 2, "fanin_uniform")]["steps"][10]["loss"] = "nan"
    doc = _reduce(lr, receipts, launches)
    assert doc["verdicts"]["P5"] == "UNTESTED"
    cells = doc["numbers"]["P5"]["cells"]
    assert cells["r16 fanin_normal"]["reading"] == "UNTESTED" and cells["r2 fanin_uniform"]["reading"] == "UNTESTED"
    assert cells["r2 fanin_uniform"]["fanin"][1] == "DIVERGED"
    assert cells["r4 fanin_normal"]["reading"] == "DIFFERENT"


def test_a_second_copy_of_an_arm_voids_it(lr, tmp_path):
    receipts, launches = _runs(lr)
    dirs = _write_boxes(lr, tmp_path, receipts, launches)
    extra = tmp_path / "extra" / "receipts"
    extra.mkdir(parents=True)
    (extra / "lin_s0_r2_normal.json").write_text(json.dumps(receipts[(0, 2, "normal")]))
    (dirs[0] / "receipts" / "lin_s0_r4_normal.partial.json").write_text("{}")        # never read
    doc = lr.reduce_dirs(dirs + [tmp_path / "extra"], lr.HEAD, lr.TREE)
    assert doc["runs"]["lin_s0_r2_normal"]["status"] == "VOID" and doc["notes"]
    assert doc["runs"]["lin_s0_r4_normal"]["status"] == "OK"


# --------------------------------------------------------------------------- #
# the files, the command line and the bytes
# --------------------------------------------------------------------------- #

def _write_boxes(lr, root, receipts, launches):
    dirs = []
    for s in lr.SEEDS:
        d = root / f"box{s}"
        (d / "receipts").mkdir(parents=True)
        (d / "launch.json").write_text(json.dumps(launches[s]))
        for (seed, r, dr), rec in receipts.items():
            if seed == s:
                (d / "receipts" / f"{lr.tag(seed, r, dr)}.json").write_text(lr.canonical(rec))
        dirs.append(d)
    return dirs


def test_the_command_line_writes_the_verdict_byte_for_byte(lr, tmp_path, capsys):
    receipts, launches = _runs(lr)
    receipts[(2, 2, "fanin_normal")]["steps"][150]["loss"] = "nan"
    dirs = _write_boxes(lr, tmp_path, receipts, launches)
    outs = []
    for i, ds in enumerate((dirs, list(reversed(dirs)))):
        out = tmp_path / f"verdict{i}.json"
        assert lr.main([*map(str, ds), "--lane-head", lr.HEAD, "--lane-tree", lr.TREE, "--out", str(out)]) == 0
        outs.append(out.read_bytes())
    assert outs[0] == outs[1], "the order of the box directories does not matter"
    assert b"\r" not in outs[0] and outs[0].endswith(b"\n")
    doc = json.loads(outs[0])
    assert outs[0].decode() == lr.canonical(doc) == json.dumps(doc, indent=1, sort_keys=True) + "\n"
    assert doc["verdicts"]["P5"] == "UNTESTED" and doc["reported"]["curves"]["lin_s2_r2_fanin_normal"][150] == "nan"
    assert "LIN_VERDICT " in capsys.readouterr().out
    assert sorted(doc["launches"]) == ["lin-s0-h100nvl-1", "lin-s1-h100nvl-1", "lin-s2-h100nvl-1"], "boxes by run id"
    again = lr.reduce_dirs(dirs, lr.HEAD, lr.TREE)
    assert lr.canonical(again) == outs[0].decode()


def test_a_whole_box_on_the_reference_loop_is_void(lr):
    """Amendment 3: a box whose processes ran FAST_TRAIN unset (lin-pre-1's path) voids every run it made."""
    receipts, launches = _runs(lr)
    for k, rec in receipts.items():
        if k[0] == 2:
            rec["path"].update(fast_train=False, fused={"patched": 0, "rebound": 0, "skipped": {}, "dgrad": [False],
                                                       "recurrent_fallbacks": []})
            rec["env"].pop("FAST_TRAIN")
    doc = _reduce(lr, receipts, launches)
    assert {k for k, v in doc["runs"].items() if v["status"] == "VOID"} == {lr.tag(2, r, d) for r in lr.RANKS
                                                                             for d in lr.DRAWS}
    assert set(doc["verdicts"].values()) == {"UNTESTED"}


def test_the_verdict_reports_what_is_not_graded(lr):
    doc = _reduce(lr, *_runs(lr))
    rep = doc["reported"]
    assert set(rep["eval"]["lin_s0_r2_normal"]["at"]) == {"0", "50", "100", "150", "200"}
    assert len(rep["curves"]["lin_s0_r2_normal"]) == 200 and rep["path_identical"] and rep["data_identical"]
    assert set(rep["first_nonzero_lr_step"].values()) == {2} == {rep["first_nonzero_lr_step_registered"]}
    assert rep["cards"] == {"0": ["NVIDIA H100 NVL"], "1": ["NVIDIA H100 NVL"], "2": ["NVIDIA H100 NVL"]}
    assert set(rep["clip_k"].values()) == {1.0}
    p7 = doc["numbers"]["P7"]["cells"]["r2 gate_up fanin_normal"]
    assert p7["of_means"] > 1 and set(p7["per_seed"]) == {"0", "1", "2"}, "a fan-in draw moves A further"


# --------------------------------------------------------------------------- #
# mutants: a wrong bar, a swapped ratio, a swapped width, another statistic -- each turns an edge case red
# --------------------------------------------------------------------------- #

def _mutants():
    def table(name, **kw):
        def apply(m):
            which, other, test, kind, gated = m.TABLE[name]
            m.TABLE[name] = (kw.get("which", which), kw.get("other", other), kw.get("test", test), kw.get("kind", kind),
                             kw.get("gated", gated))
        return apply

    def setattr_(name, value):
        return lambda m: setattr(m, name, value)

    def p5_reads_diverged(m):             # P5's comparisons read a DIVERGED arm's held-out loss as if it were OK
        cell = m.p5_cell
        m.p5_cell = lambda receipts, status, *a: cell(
            receipts, {k: (("OK", []) if v[0] == "DIVERGED" else v) for k, v in status.items()}, *a)

    def p5_mutant(m):
        m.sd = lambda xs: math.sqrt(math.fsum((x - m.mean(xs)) ** 2 for x in xs) / len(xs))   # population SD

    return {
        "P1 bar 2 %": table("P1", test=("scale", 0.02)),
        "P1u bar 10 %": table("P1u", test=("scale", 0.10)),
        "P2 band 2 %": table("P2", test=("band", (0.98, 1.02))),
        "P2u band 15 %": table("P2u", test=("band", (0.85, 1.15))),
        "P3 bar 3 %": table("P3", test=("scale", 0.03)),
        "P1 against fanin_uniform": table("P1", other="fanin_uniform"),
        "swapped ratio": setattr_("ratio", lambda normal, other: other / normal),
        "widths swapped": setattr_("D_IN", {"gate_up": 512, "down": 2048}),
        "scale r over sqrt(3 d_in)": setattr_("expected_scale", lambda d_in, rank: rank / math.sqrt(3 * d_in)),
        "scale sqrt(d_in) / r": setattr_("expected_scale", lambda d_in, rank: math.sqrt(d_in) / rank),
        "P5 floor 0.001": setattr_("P5_FLOOR", 0.001),
        "P5 two SE": setattr_("P5_SE_MULT", 2),
        "P5 population SD": p5_mutant,
        "P5 low rank 4": setattr_("P5_LOW_RANK", 4),
        "P6 memory 1 %": setattr_("P6_MEM_TOL", 0.01),
        "P6 time 5 %": setattr_("P6_TIME_TOL", 0.05),
        "k tolerance 1 %": setattr_("K_TOL", 0.01),
        "k tolerance 0.01 %": setattr_("K_TOL", 0.0001),
        "P2 without the k gate": table("P2", gated=False),
        "P3 without the k gate": table("P3", gated=False),
        "k always 1": setattr_("clip_k", lambda rec: 1.0),
        "P5 reads a DIVERGED arm": p5_reads_diverged,
        "no data-digest void": setattr_("digest", lambda rec: "same"),
        "Amendment 1's half rule": setattr_("conjunction", lambda rs: "UNTESTED" if any(r == "UNTESTED" for r in rs)
                                            else all(r is True for r in rs)),
        "a half untested on any failure": setattr_("conjunction", lambda rs: "UNTESTED" if "UNTESTED" in rs and
                                                   False in rs else (False if False in rs else
                                                                     ("UNTESTED" if "UNTESTED" in rs else True))),
    }


def _all_cases(lr):
    """Every edge case above, as (name, receipts, launches, prediction, the registration's verdict)."""
    out = [(n, r, la, p, w) for n, p, r, la, w in _edge_cases(lr)]
    out.append(("P5 floor", *_p5(lr, [1.509, 1.509, 1.509], [1.5, 1.5, 1.5]), "P5", "FALSIFIED"))
    out.append(("P5 3 SE", *_p5(lr, [1.51, 1.57, 1.54], [1.50, 1.50, 1.50]), "P5", "FALSIFIED"))   # 2 SE < 0.04 < 3 SE
    out.append(("P5 held", *_runs(lr), "P5", "HELD"))
    out.append(("P5 sd", *_p5(lr, [1.511, 1.531, 1.551], [1.50, 1.50, 1.50]), "P5", "FALSIFIED"))  # 0.031 < 3 SE 0.0346
    out += [(n, r, la, p, w) for n, p, r, la, w in _k_cases(lr)]
    out.append(("P5 diverged r2", *_diverged_r2(lr), "P5", "UNTESTED"))
    out.append(("P5 first half fails beside untested", *_p5_first_half_fails_beside_untested(lr), "P5", "FALSIFIED"))
    out.append(("P5 second half fails beside untested", *_p5_second_half_fails_beside_untested(lr), "P5", "FALSIFIED"))
    out.append(("data void", *_digest_void(lr), "P1u", "UNTESTED"))
    for name, mem, wall, want in (("P6 mem", (1.0, 1.006, 1.0), (1, 1, 1), "FALSIFIED"),
                                  ("P6 time", (1, 1, 1), (1.0, 1.0, 1.04), "FALSIFIED")):
        receipts, launches = _runs(lr)
        for d, m, w in zip(lr.DRAWS, mem, wall):
            receipts[(1, 8, d)] = lr.synthetic(1, 8, d, wall=w, mem=int(30_000_000_000 * m))
        out.append((name, receipts, launches, "P6", want))
    return out


def test_the_edge_cases_hold_on_the_shipped_reducer(lr):
    bad = [(n, p, _reduce(lr, r, la)["verdicts"][p], w) for n, r, la, p, w in _all_cases(lr)
           if _reduce(lr, r, la)["verdicts"][p] != w]
    assert not bad, bad


@pytest.mark.parametrize("mutant", sorted(_mutants()))
def test_every_mutant_turns_an_edge_case_red(mutant):
    m = _load()
    cases = _all_cases(m)
    _mutants()[mutant](m)
    caught = [n for n, r, la, p, w in cases if _reduce(m, copy.deepcopy(r), la)["verdicts"][p] != w]
    assert caught, f"the mutant {mutant!r} survives every edge case"


# --------------------------------------------------------------------------- #
# Amendment 1, section 3: P2 and P3 are STRICT only where the two arms' k = a1 / a2 agree within 0.1 %
# --------------------------------------------------------------------------- #

def _with_k(lr, k, name="P2", target=None, seed=0, rank=2):
    """Receipts where ``normal``'s k at (seed, rank) is ``k`` (fanin_normal's stays 1), and, when ``target`` is given, the
    prediction's ratio in that cell is ``target`` (gate/up)."""
    receipts, launches = _with_ratio(lr, name, target, rank=rank, seed=seed) if target is not None else _runs(lr)
    rec = lr.synthetic(seed, rank, "normal", k=k)
    which = lr.TABLE[name][0]
    for proj in lr.PROJ:
        lr_put = receipts[(seed, rank, "normal")]
        _put(rec, which, proj, lr.quantity(lr_put, which, proj))
    receipts[(seed, rank, "normal")] = rec
    return receipts, launches


def _k_cases(lr):
    e = _scale(lr, "gate_up", 2)
    return [
        ("P2 k off 0.5 %, ratio 1.05", "P2", *_with_k(lr, 1.005, "P2", 1.05), "HELD"),        # the cell is REPORTING
        ("P2 k off 0.09 %, ratio 1.05", "P2", *_with_k(lr, 1.0009, "P2", 1.05), "FALSIFIED"),  # graded
        ("P2 k off 0.11 %, ratio 1.05", "P2", *_with_k(lr, 1.0011, "P2", 1.05), "HELD"),
        ("P3 k off 0.5 %, ratio +5 %", "P3", *_with_k(lr, 1.005, "P3", e * 1.05), "HELD"),
        ("P3 k agree, ratio +5 %", "P3", *_with_k(lr, 1.0, "P3", e * 1.05), "FALSIFIED"),
        ("P2u ignores k", "P2u", *_with_k(lr, 1.5, "P2u", 1.2), "FALSIFIED"),
    ]


def test_a_k_mismatch_turns_a_cell_reporting_with_both_k_shown(lr):
    receipts, launches = _with_k(lr, 1.005, "P2", 1.05)
    doc = _reduce(lr, receipts, launches)
    cell = next(c for c in doc["numbers"]["P2"]["cells"] if (c["seed"], c["rank"], c["proj"]) == (0, 2, "gate_up"))
    assert cell["kind"] == "REPORTING" and cell["ok"] is False
    assert math.isclose(cell["k_normal"], 1.005) and cell["k_fanin_normal"] == 1.0
    assert doc["verdicts"]["P2"] == "HELD" and doc["numbers"]["P2"]["graded_cells"] == 4 * 2 * 3 - 2
    assert doc["numbers"]["P2"]["k_tol"] == 0.001
    assert doc["verdicts"]["P2u"] == "HELD", "P2u reads every cell"


@pytest.mark.parametrize("case", range(6))
def test_each_k_case(lr, case):
    name, pred, receipts, launches, want = _k_cases(lr)[case]
    assert _reduce(lr, receipts, launches)["verdicts"][pred] == want, name


def test_where_no_cell_is_gradeable_p2_and_p3_are_untested(lr):
    receipts, launches = _runs(lr)
    for s in lr.SEEDS:
        for r in lr.RANKS:
            receipts[(s, r, "normal")] = lr.synthetic(s, r, "normal", k=1.02)
    doc = _reduce(lr, receipts, launches)
    assert doc["verdicts"]["P2"] == doc["verdicts"]["P3"] == "UNTESTED"
    assert doc["numbers"]["P2"]["graded_cells"] == 0 and "k agree" in doc["numbers"]["P2"]["why"]
    assert doc["verdicts"]["P1"] == doc["verdicts"]["P2u"] == "HELD" and doc["verdicts"]["P3u"] == "REPORTED"


def test_k_is_a1_over_a2_from_the_clip_factors(lr):
    rec = lr.synthetic(0, 2, "normal", k=1.25)
    assert rec["clip"]["1"]["a"] == 0.5 and rec["clip"]["2"]["a"] == 0.4 and math.isclose(lr.clip_k(rec), 1.25)
    assert lr.k_agree(1.0, 1.001) and not lr.k_agree(1.0, 1.0011) and not lr.k_agree(None, 1.0)


# --------------------------------------------------------------------------- #
# Amendment 1, section 2: data digests
# --------------------------------------------------------------------------- #

def _digest_void(lr):
    receipts, launches = _runs(lr)
    receipts[(1, 8, "fanin_uniform")]["data"]["train[:2000]"]["sha256"] = "0" * 64
    return receipts, launches


def test_a_process_whose_digests_differ_from_its_boxs_first_is_void(lr):
    doc = _reduce(lr, *_digest_void(lr))
    run = doc["runs"]["lin_s1_r8_fanin_uniform"]
    assert run["status"] == "VOID" and run["why"] == ["its data digests differ from its box's first process, "
                                                      "lin_s1_r2_fanin_uniform"]
    assert sum(v["status"] == "VOID" for v in doc["runs"].values()) == 1
    receipts, launches = _runs(lr)
    receipts[(1, 2, "fanin_uniform")]["data"]["train[2000:2064]"]["sha256"] = "0" * 64     # seed 1's first process
    doc = _reduce(lr, receipts, launches)
    assert {k for k, v in doc["runs"].items() if v["status"] == "VOID"} == {
        lr.tag(1, r, d) for r in lr.RANKS for d in lr.DRAWS if (r, d) != (2, "fanin_uniform")}


def test_p5_is_untested_unless_all_three_seeds_digests_are_equal(lr):
    receipts, launches = _runs(lr)
    for r in lr.RANKS:
        for d in lr.DRAWS:
            receipts[(2, r, d)]["data"]["train[:2000]"]["sha256"] = "9" * 64      # seed 2's box: the same in every process
    doc = _reduce(lr, receipts, launches)
    assert {v["status"] for v in doc["runs"].values()} == {"OK"}
    assert doc["verdicts"]["P5"] == "UNTESTED" and doc["numbers"]["P5"]["data_equal"] is False
    assert {c["reading"] for c in doc["numbers"]["P5"]["cells"].values()} == {"UNTESTED"}
    assert {k: v for k, v in doc["verdicts"].items() if k != "P5"} == {k: v for k, v in ALL_HELD.items() if k != "P5"}


# --------------------------------------------------------------------------- #
# Amendment 1, section 4: a DIVERGED arm at r = 2 leaves P5's first half UNTESTED
# --------------------------------------------------------------------------- #

def _diverged_r2(lr):
    receipts, launches = _runs(lr)
    receipts[(0, 2, "fanin_uniform")]["steps"][199]["loss"] = "nan"
    return receipts, launches


def test_a_diverged_arm_at_r2_leaves_p5s_first_half_untested(lr):
    doc = _reduce(lr, *_diverged_r2(lr))
    n = doc["numbers"]["P5"]
    assert n["first_half"] == "UNTESTED" and n["cells"]["r2 fanin_uniform"]["reading"] == "UNTESTED"
    assert n["cells"]["r2 fanin_normal"]["reading"] == "DIFFERENT" and doc["verdicts"]["P5"] == "UNTESTED"
    assert doc["verdicts"]["P1"] == doc["verdicts"]["P6"] == "HELD"


# Amendment 2, section 3: each half is a conjunction. A tested comparison that fails falsifies the half even beside an
# untested one; a half with no failure and an untested comparison is UNTESTED.

def _p5_first_half_fails_beside_untested(lr):
    receipts, launches = _diverged_r2(lr)                 # r = 2 fanin_uniform: untested
    for s in lr.SEEDS:                                    # r = 2 fanin_normal: DIFFERENT, but better (Delta < 0): fails
        receipts[(s, 2, "fanin_normal")]["eval"]["at"]["200"] = receipts[(s, 2, "normal")]["eval"]["at"]["200"] - 0.05
    return receipts, launches


def _p5_second_half_fails_beside_untested(lr):
    receipts, launches = _runs(lr)
    receipts[(0, 16, "fanin_uniform")]["steps"][199]["loss"] = "nan"     # r = 16 fanin_uniform: untested
    for s in lr.SEEDS:                                    # r = 16 fanin_normal further from normal than at r = 2: fails
        receipts[(s, 16, "fanin_normal")]["eval"]["at"]["200"] = 1.7 + 0.01 * s
    return receipts, launches


def test_a_tested_failure_falsifies_its_half_beside_an_untested_comparison(lr):
    doc = _reduce(lr, *_p5_first_half_fails_beside_untested(lr))
    n = doc["numbers"]["P5"]
    assert n["comparisons"]["first"] == {"fanin_uniform": "UNTESTED", "fanin_normal": False}
    assert n["first_half"] is False and n["second_half"] == "UNTESTED" and doc["verdicts"]["P5"] == "FALSIFIED"
    doc = _reduce(lr, *_p5_second_half_fails_beside_untested(lr))
    n = doc["numbers"]["P5"]
    assert n["comparisons"]["second"] == {"fanin_uniform": "UNTESTED", "fanin_normal": False}
    assert n["first_half"] is True and n["second_half"] is False and doc["verdicts"]["P5"] == "FALSIFIED"


def test_the_conjunction(lr):
    assert lr.conjunction([True, True]) is True
    assert lr.conjunction([True, "UNTESTED"]) == "UNTESTED"
    assert lr.conjunction([False, "UNTESTED"]) is False and lr.conjunction(["UNTESTED", False]) is False
    assert lr.conjunction([False, True]) is False and lr.conjunction(["UNTESTED", "UNTESTED"]) == "UNTESTED"


# --------------------------------------------------------------------------- #
# Amendment 1, section 5: the pre-flight is read for no prediction; six boxes read as three
# --------------------------------------------------------------------------- #

def test_the_pre_flight_receipt_is_refused(lr, tmp_path):
    receipts, launches = _runs(lr)
    pre = copy.deepcopy(receipts[(0, 16, "normal")])
    pre.update(schema="lin-preflight/2", preflight=True)
    receipts[(0, 16, "normal")] = pre
    doc = _reduce(lr, receipts, launches)
    assert doc["runs"]["lin_s0_r16_normal"]["status"] == "VOID"
    assert any("pre-flight" in w for w in doc["runs"]["lin_s0_r16_normal"]["why"])
    # under its own name, in a pre-flight box's directory, it is not a run at all
    box = tmp_path / "lin-pre-1"
    (box / "receipts").mkdir(parents=True)
    (box / "receipts" / "lin_pre_s0_r16_normal.json").write_text(json.dumps(pre))
    (box / "launch.json").write_text(json.dumps(lr.launch_record(0, run_id="lin-pre-1", ranks=[16], preflight=True)))
    doc = lr.reduce_dirs([box], lr.HEAD, lr.TREE)
    assert {v["status"] for v in doc["runs"].values()} == {"VOID"}
    assert {tuple(v["why"]) for v in doc["runs"].values()} == {("receipt missing",)}
    assert set(doc["verdicts"].values()) == {"UNTESTED"}


def test_a_pre_flight_box_voids_a_run_it_holds(lr):
    receipts, launches = _runs(lr)
    launches[0] = {**launches[0], "preflight": True}
    doc = _reduce(lr, receipts, launches)
    assert any("pre-flight" in w for w in doc["runs"]["lin_s0_r2_normal"]["why"])


def _six_boxes(lr, root, receipts):
    dirs = []
    for s in lr.SEEDS:
        for suffix, ranks in (("r24", [2, 4]), ("r816", [8, 16])):
            d = root / f"s{s}{suffix}" / "tc1"                          # every box's fetch is a tc1/ directory
            (d / "receipts").mkdir(parents=True)
            (d / "launch.json").write_text(json.dumps(lr.launch_record(s, run_id=f"lin-s{s}-{suffix}-h100nvl-1",
                                                                       ranks=ranks)))
            for r in ranks:
                for dr in lr.DRAWS:
                    (d / "receipts" / f"{lr.tag(s, r, dr)}.json").write_text(lr.canonical(receipts[(s, r, dr)]))
            dirs.append(d)
    return dirs


def test_six_boxes_read_as_the_three_do(lr, tmp_path):
    receipts, launches = _runs(lr)
    dirs = _six_boxes(lr, tmp_path, receipts)
    doc = lr.reduce_dirs(dirs, lr.HEAD, lr.TREE)
    assert doc["verdicts"] == ALL_HELD and len(doc["launches"]) == 6
    assert {tuple(c["box"]) for c in doc["numbers"]["P6"]["cells"] if c["rank"] in (2, 4) and c["seed"] == 1} == \
        {("lin-s1-r24-h100nvl-1",)}
    # each box's first process is its own: seed 0's r816 box starts at r = 8 normal
    rec = json.loads((dirs[1] / "receipts" / "lin_s0_r8_fanin_normal.json").read_text())
    rec["data"]["train[:2000]"]["sha256"] = "1" * 64
    (dirs[1] / "receipts" / "lin_s0_r8_fanin_normal.json").write_text(json.dumps(rec))
    doc = lr.reduce_dirs(dirs, lr.HEAD, lr.TREE)
    assert doc["runs"]["lin_s0_r8_fanin_normal"]["why"] == ["its data digests differ from its box's first process, "
                                                           "lin_s0_r8_normal"]


def test_a_box_that_did_not_run_a_rank_voids_it(lr, tmp_path):
    receipts, launches = _runs(lr)
    dirs = _six_boxes(lr, tmp_path, receipts)
    (dirs[0] / "receipts" / "lin_s0_r8_normal.json").write_text(lr.canonical(receipts[(0, 8, "normal")]))
    (dirs[1] / "receipts" / "lin_s0_r8_normal.json").unlink()
    doc = lr.reduce_dirs(dirs, lr.HEAD, lr.TREE)
    assert any("ran ranks [2, 4], not 8" in w for w in doc["runs"]["lin_s0_r8_normal"]["why"])


def test_twelve_one_rank_boxes_read_as_the_three_do(lr, tmp_path):
    """Amendment 2, section 2: the third tier, one rank per box (run ids lin-s<seed>-r<rank>-...)."""
    receipts, launches = _runs(lr)
    dirs = []
    for s in lr.SEEDS:
        for r in lr.RANKS:
            d = tmp_path / f"s{s}r{r}" / "tc1"
            (d / "receipts").mkdir(parents=True)
            (d / "launch.json").write_text(json.dumps(lr.launch_record(s, run_id=f"lin-s{s}-r{r}-h100nvl-1", ranks=[r])))
            for dr in lr.DRAWS:
                (d / "receipts" / f"{lr.tag(s, r, dr)}.json").write_text(lr.canonical(receipts[(s, r, dr)]))
            dirs.append(d)
    doc = lr.reduce_dirs(dirs, lr.HEAD, lr.TREE)
    assert doc["verdicts"] == ALL_HELD and len(doc["launches"]) == 12
    assert {tuple(c["box"]) for c in doc["numbers"]["P6"]["cells"] if (c["seed"], c["rank"]) == (2, 8)} == \
        {("lin-s2-r8-h100nvl-1",)}
    first = dirs[5] / "receipts" / "lin_s1_r4_fanin_uniform.json"      # seed 1's r4 box starts with fanin_uniform
    rec = json.loads(first.read_text())
    rec["data"]["train[:2000]"]["sha256"] = "1" * 64
    first.write_text(json.dumps(rec))
    doc = lr.reduce_dirs(dirs, lr.HEAD, lr.TREE)
    assert {k for k, v in doc["runs"].items() if v["status"] == "VOID"} == {"lin_s1_r4_normal", "lin_s1_r4_fanin_normal"}
