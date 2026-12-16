# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane HTG's reducer, self-tested on synthetic receipts before a real one exists (bench/htg/HTG-PREREG.md, stop
rules). Each case below is one the registration names, with the verdict it names."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

HTG = Path(__file__).resolve().parents[1] / "bench" / "htg"
_spec = importlib.util.spec_from_file_location("htg_reduce", HTG / "htg_reduce.py")
hr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hr)

MIB = 1 << 20
FIX = {"batch": 8, "seq": 128, "seed": 1689}


def _standalone(placement, arm):
    calls = [0] * 48
    calls[0] = calls[47] = 60
    cell = {"bus_rows": {"hot": 4096, "cold": 2048, "dram": 2048} if placement == "B" else {"hot": 8192},
            "b_base_sha256": "b" * 64, "a_sha256": "a" * 64,
            "m1": [{"grad": "o" * 64, "no_grad": "n" * 64}] * (2 if arm == "R" else 1),
            "m2_adapter_sha256": [["a1", "a2", "a3", "a4"]] * (3 if arm == "R" else 2),
            "m2_self_pair": 2e-3 if arm == "R" else 0.0,
            "m3_grad_bytes": {"median": (300 if arm == "R" else 236) * MIB}}
    if arm == "T":
        cell["m2_ratio"] = 4e-3
    return {"stage": "standalone", "arm": arm, "placement": placement, "flag_at_enable": hr.ARM_FLAG[arm], "fixture": dict(FIX),
            "stats_gather": [hr.ARM_FLAG[arm]], "enable_count": 48, "n_layers": 48,
            "counters": [[c, c if arm == "T" else 0] for c in calls], "measured_layers": [0, 47], "captures_ok": True,
            "manifest_sha256": hr.PLACEMENT_B_SHA256 if placement == "B" else "m" * 64, "versions": {"torch": "x"},
            "scale": {"scale": 0.04, "reached": True}, "cells": {"0": copy.deepcopy(cell), "47": copy.deepcopy(cell)}}


def _step(arm, draw, losses):
    return {"stage": "step", "arm": arm, "placement": "A", "draw": draw, "flag_at_enable": hr.ARM_FLAG[arm], "fixture": dict(FIX),
            "stats_gather": [hr.ARM_FLAG[arm]], "enable_count": 48, "n_layers": 48,
            "counters": [[18, 18 if arm == "T" else 0]] * 48, "manifest_sha256": "m" * 64, "versions": {"torch": "x"},
            "losses": list(losses)}


def _run():
    base = [11.9, 11.8, 11.7, 11.6, 11.5, 11.4, 11.3, 11.2]
    standalone = {(pl, arm): _standalone(pl, arm) for pl in ("A", "B") for arm in ("R", "T")}
    steps = {("R", 1): _step("R", 1, base), ("R", 2): _step("R", 2, [x + 0.001 for x in base]),
             ("T", 1): _step("T", 1, [x + 0.002 for x in base]), ("T", 2): _step("T", 2, [x - 0.002 for x in base])}
    return standalone, steps


def _verdicts(mutate=None):
    standalone, steps = _run()
    if mutate:
        mutate(standalone, steps)
    return hr.reduce_run(standalone, steps)


def test_a_clean_run_holds_everything_and_licenses_the_proposal():
    doc = _verdicts()
    assert doc["run_void"] == []
    assert doc["verdicts"] == {p: "HELD" for p in ("P1", "P2", "P3", "P4", "P5")}
    assert doc["licence"].startswith("tokens may be proposed")
    assert len(doc["cells"]["P1"]) == 8 and len(doc["cells"]["P2"]) == 16 and len(doc["cells"]["P3"]) == 4


def test_arm_t_counter_at_zero_voids_its_placement():
    def m(sa, st):
        sa[("A", "T")]["counters"][0][1] = 0
    doc = _verdicts(m)
    assert doc["run_void"]
    assert doc["verdicts"] == {"P1": "VOID", "P2": "VOID", "P3": "VOID", "P4": "VOID", "P5": "HELD"}
    assert doc["cells"]["P1"]["B/L0/grad"] == "HELD"            # placement B's own processes bound
    assert doc["licence"].startswith("nothing is licensed")


def test_an_enable_count_of_47_voids_its_placement():
    def m(sa, st):
        sa[("B", "R")]["enable_count"] = 47
    doc = _verdicts(m)
    assert doc["verdicts"]["P1"] == "VOID" and doc["verdicts"]["P4"] == "HELD" and doc["cells"]["P3"]["B/L47"] == "VOID"


def test_a_void_elsewhere_does_not_hide_a_falsified_forward():
    """A differing M1 byte on placement A stays FALSIFIED when an M4 process or placement B did not bind."""
    def m(sa, st):
        sa[("A", "T")]["cells"]["0"]["m1"][0]["grad"] = "x" * 64
        del st[("T", 2)]
        sa[("B", "R")]["enable_count"] = 47
    doc = _verdicts(m)
    assert doc["verdicts"]["P1"] == "FALSIFIED" and doc["verdicts"]["P5"] == "VOID"
    assert doc["licence"] == "the change is withdrawn"


def test_a_missing_placement_voids_what_it_would_have_measured():
    def m(sa, st):
        del sa[("B", "T")]
    doc = _verdicts(m)
    assert doc["verdicts"]["P1"] == "VOID" and doc["verdicts"]["P4"] == "HELD" and doc["verdicts"]["P5"] == "HELD"


def test_one_differing_byte_in_m1_falsifies_p1_and_withdraws_the_change():
    def m(sa, st):
        sa[("A", "T")]["cells"]["0"]["m1"][0]["grad"] = "x" * 64
    doc = _verdicts(m)
    assert doc["verdicts"]["P1"] == "FALSIFIED" and doc["licence"] == "the change is withdrawn"


def test_arm_r_differing_from_itself_in_m1_is_void_not_falsified():
    def m(sa, st):
        sa[("A", "R")]["cells"]["0"]["m1"] = [{"grad": "o" * 64, "no_grad": "n" * 64}, {"grad": "z" * 64, "no_grad": "n" * 64}]
        sa[("A", "T")]["cells"]["0"]["m1"][0]["grad"] = "y" * 64
    doc = _verdicts(m)
    assert doc["cells"]["P1"]["A/L0/grad"] == "VOID" and doc["verdicts"]["P1"] == "VOID"
    assert doc["licence"].startswith("nothing is licensed")


def test_p1_void_with_another_prediction_falsified_keeps_the_flag_opt_in():
    def m(sa, st):
        sa[("A", "R")]["cells"]["0"]["m1"] = [{"grad": "o" * 64, "no_grad": "n" * 64}, {"grad": "z" * 64, "no_grad": "n" * 64}]
        sa[("A", "T")]["cells"]["0"]["m3_grad_bytes"]["median"] = 290 * MIB
    doc = _verdicts(m)
    assert doc["verdicts"]["P1"] == "VOID" and doc["verdicts"]["P4"] == "FALSIFIED"
    assert doc["licence"].startswith("the flag stays opt-in")


def test_an_m3_fall_of_55_mib_falsifies_p4_and_56_holds():
    def m55(sa, st):
        sa[("A", "T")]["cells"]["0"]["m3_grad_bytes"]["median"] = (300 - 55) * MIB

    def m56(sa, st):
        sa[("A", "T")]["cells"]["0"]["m3_grad_bytes"]["median"] = (300 - 56) * MIB
    assert _verdicts(m55)["verdicts"]["P4"] == "FALSIFIED"
    assert _verdicts(m56)["verdicts"]["P4"] == "HELD"


def test_a_cross_pair_at_0_011_falsifies_p5():
    def m(sa, st):
        st[("T", 1)]["losses"][3] = st[("R", 1)]["losses"][3] + 0.011
    assert _verdicts(m)["verdicts"]["P5"] == "FALSIFIED"


def test_arm_r_draws_0_011_apart_leave_p5_untested_whatever_the_cross_pairs_say():
    def m(sa, st):
        st[("R", 2)]["losses"][3] = st[("R", 1)]["losses"][3] + 0.011
        st[("T", 1)]["losses"][3] = st[("R", 1)]["losses"][3] + 0.02
    assert _verdicts(m)["verdicts"]["P5"] == "UNTESTED"


def test_a_scale_that_never_reached_the_share_voids_p3():
    def m(sa, st):
        sa[("B", "R")]["scale"] = {"scale": 0.64, "reached": False, "tried": [{"scale": 0.64, "shares": {"0": 0.09}}]}
    doc = _verdicts(m)
    assert doc["cells"]["P3"]["B/L0"] == "VOID" and doc["cells"]["P3"]["A/L0"] == "HELD"
    assert doc["verdicts"]["P3"] == "VOID"


def test_an_arm_r_self_pair_above_the_bar_leaves_p3_untested_even_with_a_ratio_of_2e_2():
    def m(sa, st):
        sa[("A", "R")]["cells"]["47"]["m2_self_pair"] = 1.1e-2
        sa[("A", "T")]["cells"]["47"]["m2_ratio"] = 2e-2
    doc = _verdicts(m)
    assert doc["cells"]["P3"]["A/L47"] == "UNTESTED" and doc["verdicts"]["P3"] == "UNTESTED"


def test_a_ratio_above_the_bar_falsifies_p3():
    def m(sa, st):
        sa[("B", "T")]["cells"]["0"]["m2_ratio"] = 1.2e-2
    assert _verdicts(m)["verdicts"]["P3"] == "FALSIFIED"


def test_an_adapter_gradient_byte_falsifies_p2_and_an_unstable_reference_is_untested():
    def falsified(sa, st):
        sa[("A", "T")]["cells"]["0"]["m2_adapter_sha256"][0][1] = "zz"

    def untested(sa, st):
        sa[("A", "R")]["cells"]["0"]["m2_adapter_sha256"] = [["a1", "a2", "a3", "a4"], ["a1", "q", "a3", "a4"], ["a1", "a2", "a3", "a4"]]
    assert _verdicts(falsified)["verdicts"]["P2"] == "FALSIFIED"
    assert _verdicts(untested)["verdicts"]["P2"] == "UNTESTED"


@pytest.mark.parametrize("why", ("bus", "manifest", "capture", "adapters", "scale", "versions"))
def test_other_binding_failures_void_placement_b(why):
    def m(sa, st):
        if why == "bus":
            sa[("B", "R")]["cells"]["0"]["bus_rows"]["dram"] = 0
            sa[("B", "T")]["cells"]["0"]["bus_rows"]["dram"] = 0
        elif why == "manifest":
            sa[("B", "T")]["manifest_sha256"] = "0" * 64
        elif why == "capture":
            sa[("B", "T")]["captures_ok"] = False
        elif why == "adapters":
            sa[("B", "T")]["cells"]["47"]["a_sha256"] = "z" * 64
        elif why == "scale":
            sa[("B", "T")]["scale"] = {"scale": 0.08, "reached": True}
        else:
            sa[("B", "T")]["versions"] = {"torch": "y"}
    doc = _verdicts(m)
    assert doc["verdicts"]["P1"] == "VOID" and doc["verdicts"]["P3"] == "VOID"
    assert doc["cells"]["P1"]["A/L0/grad"] == "HELD" and doc["verdicts"]["P4"] == "HELD"


def test_a_draw_without_eight_losses_voids_p5():
    def m(sa, st):
        st[("T", 2)]["losses"] = st[("T", 2)]["losses"][:7]
    assert _verdicts(m)["verdicts"]["P5"] == "VOID"


def test_placement_b_hash_matches_the_committed_manifest():
    import hashlib
    assert hashlib.sha256((HTG / "placement_b.json").read_bytes()).hexdigest() == hr.PLACEMENT_B_SHA256
    m = json.loads((HTG / "placement_b.json").read_text())
    assert {k: len(v) for k, v in m["tiers"].items()} == {"vram": 48 * 64, "dram": 48 * 32, "nvme": 48 * 32}


def test_load_run_reads_a_run_directory(tmp_path):
    standalone, steps = _run()
    (tmp_path / "receipts").mkdir()
    for (pl, arm), rec in standalone.items():
        (tmp_path / "receipts" / f"standalone_{pl}_{arm}.json").write_text(json.dumps(rec))
    for (arm, draw), rec in steps.items():
        (tmp_path / "receipts" / f"step_{arm}_{draw}.json").write_text(json.dumps(rec))
    assert hr.main(["htg_reduce.py", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "htg_verdict.json").read_text())["verdicts"]["P4"] == "HELD"


def test_amendment_5_scales_p4s_bar_with_the_fixture():
    """At 4,096 tokens the copy is 256 MiB and the bar 224 MiB: 223 MiB falls short, 224 MiB holds."""
    def at_4k(fall_mib):
        def m(sa, st):
            for rec in list(sa.values()) + list(st.values()):
                rec["fixture"] = {"batch": 32, "seq": 128, "seed": 1689}
            sa[("A", "R")]["cells"]["0"]["m3_grad_bytes"]["median"] = 900 * MIB
            sa[("A", "T")]["cells"]["0"]["m3_grad_bytes"]["median"] = (900 - fall_mib) * MIB
        return m
    assert _verdicts(at_4k(223))["verdicts"]["P4"] == "FALSIFIED"
    assert _verdicts(at_4k(224))["verdicts"]["P4"] == "HELD"
    assert _verdicts(at_4k(224))["run_void"] == []


def test_receipts_that_disagree_on_the_fixture_void_everything():
    def m(sa, st):
        st[("T", 2)]["fixture"] = {"batch": 32, "seq": 128, "seed": 1689}
    doc = _verdicts(m)
    assert set(doc["verdicts"].values()) == {"VOID"} and any("fixture" in w for w in doc["run_void"])


def test_a_receipt_without_a_fixture_voids_everything():
    def m(sa, st):
        del sa[("B", "T")]["fixture"]
    assert set(_verdicts(m)["verdicts"].values()) == {"VOID"}
