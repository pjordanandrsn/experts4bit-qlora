# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane HTG's reducer, self-tested on synthetic receipts before a real one exists (bench/htg/HTG-PREREG.md, stop
rules). Each case below is one the registration names, with the verdict it names."""
import copy
import importlib.util
import json
import subprocess
import sys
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


# --------------------------------------------------------------------------- #
# Amendment 7: OLMoE, Mixtral and Qwen3.6, from a staged htg_family.env
# --------------------------------------------------------------------------- #

_fspec = importlib.util.spec_from_file_location("htg_family", HTG / "htg_family.py")
hf = importlib.util.module_from_spec(_fspec)
_fspec.loader.exec_module(hf)
FAMILIES = ("olmoe", "mixtral", "qwen36")
A7 = (HTG / "HTG-PREREG-AMENDMENT-7.md").read_text()
TOPOLOGY = Path(__file__).resolve().parent / "fixtures" / "topology_controls"
FIXTURE_DIR = {"olmoe": "olmoe-1b-7b-0924-instruct", "mixtral": "mixtral-8x7b-instruct-v0.1", "qwen36": "qwen3.6-35b-a3b"}


def _env(name):
    return f"# a staged family\n{hf.KEY}={name}\n"


def _family_run(name, batch=8):
    """The clean synthetic run, re-shaped as one family's: its module count, measured layers, rows per layer, placement
    B hash and the family block every receipt carries."""
    row = hf.FAMILIES[name]
    n, last, rows = row["layers"], row["layers"] - 1, batch * 128 * row["top_k"]
    standalone, steps = _run()
    block = hf.expected_block(name)
    for (pl, arm), rec in standalone.items():
        calls = [0] * n
        calls[0] = calls[last] = 60
        rec.update(enable_count=n, n_layers=n, measured_layers=[0, last], family=dict(block),
                   fixture={"batch": batch, "seq": 128, "seed": 1689},
                   counters=[[c, c if arm == "T" else 0] for c in calls])
        if pl == "B":
            rec["manifest_sha256"] = row["placement_b_sha256"]
        cell = rec["cells"].pop("0")
        cell["bus_rows"] = ({"hot": rows // 2, "cold": rows // 4, "dram": rows - rows // 2 - rows // 4} if pl == "B"
                            else {"hot": rows})
        # the fall is the whole copy, t x k x H fp32 values
        cell["m3_grad_bytes"] = {"median": 4096 * MIB - (rows * row["hidden"] * 4 if arm == "T" else 0)}
        rec["cells"] = {"0": copy.deepcopy(cell), str(last): copy.deepcopy(cell)}
    for (arm, draw), rec in steps.items():
        rec.update(enable_count=n, n_layers=n, counters=[[18, 18 if arm == "T" else 0]] * n, family=dict(block),
                   fixture={"batch": batch, "seq": 128, "seed": 1689})
    return standalone, steps


def _family_verdicts(name, mutate=None, batch=8, text=None):
    standalone, steps = _family_run(name, batch)
    if mutate:
        mutate(standalone, steps)
    return hr.reduce_run(standalone, steps, family_text=_env(name) if text is None else text)


@pytest.mark.parametrize("name", FAMILIES)
def test_a_clean_family_run_holds_everything_and_licenses_that_family_only(name):
    doc = _family_verdicts(name)
    assert doc["run_void"] == [] and doc["family"] == name
    assert doc["verdicts"] == {p: "HELD" for p in ("P1", "P2", "P3", "P4", "P5")}
    assert doc["licence"] == f"the default flip may say the reading holds on {hf.FAMILIES[name]['model']} at 1024 tokens"
    last = hf.FAMILIES[name]["layers"] - 1
    assert set(doc["cells"]["P3"]) == {"A/L0", f"A/L{last}", "B/L0", f"B/L{last}"}


@pytest.mark.parametrize("name", FAMILIES)
def test_the_family_module_count_binds_one_short_voids_its_placement(name):
    n = hf.FAMILIES[name]["layers"]

    def m(sa, st):
        sa[("B", "R")]["enable_count"] = n - 1
    doc = _family_verdicts(name, m)
    assert doc["verdicts"]["P1"] == "VOID" and doc["verdicts"]["P4"] == "HELD"
    assert any(f"enable count {n - 1} is not {n}" in w for w in doc["run_void"])


@pytest.mark.parametrize("name", FAMILIES)
def test_the_registrations_receipts_under_a_family_file_void_everything(name):
    """Qwen3-30B-A3B's 48-module receipts (no family block) reduced as a family's run."""
    standalone, steps = _run()
    doc = hr.reduce_run(standalone, steps, family_text=_env(name))
    assert set(doc["verdicts"].values()) == {"VOID"}
    assert any(f"is not {hf.FAMILIES[name]['layers']}" in w for w in doc["run_void"])
    assert any(f"its family does not record the staged family {name}" in w for w in doc["run_void"])


@pytest.mark.parametrize("name,batch", [(n, b) for n in FAMILIES for b in (8, 32)])
def test_p4s_bar_is_seven_eighths_of_the_familys_copy_at_each_fixture(name, batch):
    row = hf.FAMILIES[name]
    copy_bytes = batch * 128 * row["top_k"] * row["hidden"] * 4
    bar = copy_bytes * 7 // 8
    assert hf.p4_bar(batch * 128, row["top_k"], row["hidden"]) == bar
    assert f"**{bar:,} B ({bar >> 20} MiB)**" in A7, "Amendment 7's table"

    def fall_of(nbytes):
        def m(sa, st):
            sa[("A", "R")]["cells"]["0"]["m3_grad_bytes"]["median"] = 4096 * MIB
            sa[("A", "T")]["cells"]["0"]["m3_grad_bytes"]["median"] = 4096 * MIB - nbytes
        return m
    assert _family_verdicts(name, fall_of(bar - MIB), batch)["verdicts"]["P4"] == "FALSIFIED"
    held = _family_verdicts(name, fall_of(bar), batch)
    assert held["verdicts"]["P4"] == "HELD" and held["run_void"] == []


def test_the_bars_by_name():
    """Amendment 7's numbers: 56 / 224 MiB for OLMoE and Qwen3.6, 28 / 112 MiB for Mixtral; Qwen3-30B-A3B's own bars
    are the same formula (the registration's 56 MiB, Amendment 5's 224 MiB)."""
    assert [hf.p4_bar(t, hf.FAMILIES["mixtral"]["top_k"], hf.FAMILIES["mixtral"]["hidden"]) >> 20
            for t in (1024, 4096)] == [28, 112]
    for name in ("olmoe", "qwen36"):
        assert [hf.p4_bar(t, hf.FAMILIES[name]["top_k"], hf.FAMILIES[name]["hidden"]) >> 20
                for t in (1024, 4096)] == [56, 224]
    assert hf.p4_bar(1024, 8, 2048) == hr.P4_BAR_BYTES and hf.p4_bar(4096, 8, 2048) == 234_881_024


@pytest.mark.parametrize("why", ["other family", "revision", "top_k", "hidden", "experts", "layers", "no block"])
def test_a_receipt_whose_family_is_not_the_staged_one_voids_what_its_process_measured(why):
    """Amendment 7 with Amendment 1's reading of "run": placement A's arm T receipt disagrees, so placement A's cells
    are VOID; placement B and M4 bound and keep their verdicts."""
    def m(sa, st):
        rec = sa[("A", "T")]
        if why == "layers":                # Amendment 7 lists the layers among what a receipt must agree on
            rec["n_layers"] += 1
            rec["enable_count"] += 1       # (an enable count that matches it, so only the family check can catch it)
        elif why == "other family":
            rec["family"] = hf.expected_block("mixtral")
        elif why == "no block":
            del rec["family"]
        else:
            rec["family"][why] = "0" * 40 if why == "revision" else rec["family"][why] + 1
    doc = _family_verdicts("olmoe", m)
    assert doc["verdicts"] == {"P1": "VOID", "P2": "VOID", "P3": "VOID", "P4": "VOID", "P5": "HELD"}, doc["verdicts"]
    assert doc["cells"]["P1"]["B/L0/grad"] == "HELD" and doc["cells"]["P1"]["A/L0/grad"] == "VOID"
    assert any(w.startswith("standalone A T: its family does not record the staged family olmoe")
               for w in doc["run_void"]), doc["run_void"]


def test_a_family_mismatch_in_m4_voids_p5_and_does_not_hide_a_falsified_forward():
    def m(sa, st):
        st[("T", 2)]["family"]["top_k"] = 7
        sa[("A", "T")]["cells"]["0"]["m1"][0]["grad"] = "x" * 64
    doc = _family_verdicts("olmoe", m)
    assert doc["verdicts"]["P1"] == "FALSIFIED" and doc["verdicts"]["P5"] == "VOID"
    assert doc["licence"] == "the change is withdrawn"
    assert doc["run_void"] == ["step T 2: its family does not record the staged family olmoe"]


def test_a_family_block_in_a_run_without_a_family_file_voids_its_placement():
    standalone, steps = _run()
    standalone[("B", "R")]["family"] = hf.expected_block("olmoe")
    doc = hr.reduce_run(standalone, steps)
    assert doc["verdicts"]["P1"] == "VOID" and doc["verdicts"]["P4"] == "HELD" and doc["verdicts"]["P5"] == "HELD"
    assert doc["run_void"] == ["standalone B R: its family does not record no staged family (Qwen3-30B-A3B)"]


@pytest.mark.parametrize("text", ["HTG_FAMILY=gptoss\n", "HTG_FAMILY=qwen3\n", "HTG_FAMILY=olmoe\nHTG_FAMILY=qwen36\n",
                                  "HTG_FAMILY=olmoe\r\n", " HTG_FAMILY=olmoe\n", "HTG_FAMILY=olmoe # note\n",
                                  "HTG_FAMILY=olmoe\nHTG_LAYERS=48\n", "# nothing\n", ""])
def test_a_staged_family_file_the_table_refuses_voids_the_run(text):
    doc = _family_verdicts("olmoe", text=text)
    assert set(doc["verdicts"].values()) == {"VOID"} and doc["family"] is None
    assert any("the staged htg_family.env is refused" in w for w in doc["run_void"])
    with pytest.raises(ValueError):
        hf.parse(text)


def test_a_staged_file_that_is_not_utf8_voids_the_run_as_the_box_refuses_it(tmp_path):
    (tmp_path / "htg_family.env").write_bytes(b"# caf\xe9\nHTG_FAMILY=olmoe\n")
    text = hr.staged_family_text(tmp_path)
    with pytest.raises(ValueError):
        hf.parse(text)
    with pytest.raises(UnicodeDecodeError):
        hf.read(tmp_path / "htg_family.env")
    assert set(_family_verdicts("olmoe", text=text)["verdicts"].values()) == {"VOID"}


def test_gptoss_is_refused_by_name():
    with pytest.raises(ValueError, match="gptoss is refused: openai/gpt-oss-20b"):
        hf.parse("HTG_FAMILY=gptoss\n")
    assert "gptoss" not in hf.FAMILIES and "`openai/gpt-oss-20b` at `6cee5e81ee83917806bbde320786a8fb61efebee`" in A7


def test_the_familys_placement_b_binds_the_registrations_does_not():
    def m(sa, st):
        sa[("B", "T")]["manifest_sha256"] = hr.PLACEMENT_B_SHA256
    doc = _family_verdicts("qwen36", m)
    assert doc["verdicts"]["P1"] == "VOID" and doc["verdicts"]["P4"] == "HELD"
    assert any("placement B is not the amended manifest" in w for w in doc["run_void"])


def test_rows_per_layer_bind_the_familys_top_k():
    """Mixtral's receipts carrying 8 rows per token in place of its top-2."""
    def m(sa, st):
        for rec in (sa[("A", "R")], sa[("A", "T")]):
            for cell in rec["cells"].values():
                cell["bus_rows"] = {"hot": 1024 * 8}
    doc = _family_verdicts("mixtral", m)
    assert doc["verdicts"]["P4"] == "VOID" and doc["cells"]["P1"]["B/L0/grad"] == "HELD"
    assert any("rows, not 1024 tokens x top-2" in w for w in doc["run_void"])


def test_a_family_licence_names_the_family_and_p1_still_withdraws_the_change():
    def p4(sa, st):
        sa[("A", "T")]["cells"]["0"]["m3_grad_bytes"]["median"] = sa[("A", "R")]["cells"]["0"]["m3_grad_bytes"]["median"]

    def p1(sa, st):
        sa[("A", "T")]["cells"]["0"]["m1"][0]["grad"] = "x" * 64

    def untested(sa, st):
        sa[("A", "R")]["cells"]["0"]["m2_self_pair"] = 1.1e-2
    model = hf.FAMILIES["mixtral"]["model"]
    assert _family_verdicts("mixtral", p4)["licence"] == (
        f"the result is published at full volume; the default flip's scope must name {model} at 1024 tokens and the "
        "prediction")
    assert _family_verdicts("mixtral", p1)["licence"] == "the change is withdrawn"
    assert _family_verdicts("mixtral", untested, batch=32)["licence"] == (
        f"nothing is licensed for {model} at 4096 tokens; one re-ask may be registered by amendment")


def test_load_run_and_main_read_the_staged_family_file(tmp_path):
    standalone, steps = _family_run("mixtral", 32)
    (tmp_path / "receipts").mkdir()
    for (pl, arm), rec in standalone.items():
        (tmp_path / "receipts" / f"standalone_{pl}_{arm}.json").write_text(json.dumps(rec))
    for (arm, draw), rec in steps.items():
        (tmp_path / "receipts" / f"step_{arm}_{draw}.json").write_text(json.dumps(rec))
    (tmp_path / "htg_family.env").write_bytes((HTG / "family-mixtral" / "htg_family.env").read_bytes())
    assert hr.main(["htg_reduce.py", str(tmp_path)]) == 0
    doc = json.loads((tmp_path / "htg_verdict.json").read_text())
    assert doc["family"] == "mixtral" and doc["run_void"] == [] and doc["verdicts"]["P4"] == "HELD"
    (tmp_path / "htg_family.env").unlink()                    # the same receipts without the file: VOID
    assert hr.main(["htg_reduce.py", str(tmp_path)]) == 0
    assert set(json.loads((tmp_path / "htg_verdict.json").read_text())["verdicts"].values()) == {"VOID"}


def test_a_run_without_a_family_file_writes_the_registrations_verdict_document():
    """No family key in the document, the registration's licence: the default run is the one Amendments 1-6 read."""
    doc = _verdicts()
    assert "family" not in doc and doc["licence"].startswith("tokens may be proposed")


@pytest.mark.parametrize("name", FAMILIES)
def test_the_family_table_is_the_pinned_configs_and_amendment_7(name):
    row = hf.FAMILIES[name]
    cfg = json.loads((TOPOLOGY / FIXTURE_DIR[name] / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    experts = tc.get("num_local_experts") or tc.get("num_experts")
    inter = tc.get("moe_intermediate_size") or tc.get("intermediate_size")
    assert (row["layers"], row["experts"], row["top_k"], row["hidden"], row["expert_intermediate"]) == (
        tc["num_hidden_layers"], experts, tc["num_experts_per_tok"], tc["hidden_size"], inter)
    pin = json.loads((TOPOLOGY / "SOURCES.json").read_text())[FIXTURE_DIR[name]]
    assert (pin["repo"], pin["revision"]) == (row["model"], row["revision"])
    assert f"`{row['model']}` at `{row['revision']}`" in A7 and f"`{row['placement_b_sha256']}`" in A7
    assert f"| `{name}` | `{row['model']}`" in A7
    assert row["min_disk_gb"] >= 120 and row["min_disk_gb"] % 10 == 0
    assert hf.parse((HTG / f"family-{name}" / "htg_family.env").read_text()) == name


@pytest.mark.parametrize("name", FAMILIES)
def test_each_familys_placement_b_is_the_committed_file_split_by_index(name):
    import hashlib
    row = hf.FAMILIES[name]
    raw = (HTG / f"family-{name}" / "placement_b.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row["placement_b_sha256"]
    m = json.loads(raw)
    n, e = row["layers"], row["experts"]
    assert m["schema"] == "e4b-placement/1" and m["masses"] == {"vram_frac": 0.5, "dram_frac": 0.25, "nvme_frac": 0.25}
    assert m["tiers"] == {"vram": [[la, x] for la in range(n) for x in range(e // 2)],
                          "dram": [[la, x] for la in range(n) for x in range(e // 2, e * 3 // 4)],
                          "nvme": [[la, x] for la in range(n) for x in range(e * 3 // 4, e)]}
    assert raw == (json.dumps(m, indent=2, sort_keys=True) + "\n").encode(), "save_manifest's serialization"
    q = json.loads((HTG / "placement_b.json").read_bytes())          # the same rule gives Amendment 1's file
    assert q["tiers"]["dram"] == [[la, x] for la in range(48) for x in range(64, 96)]


def test_the_box_scripts_reader_prints_the_fields_it_reads(tmp_path):
    for name in FAMILIES:
        p = tmp_path / f"{name}.env"
        p.write_text(_env(name))
        out = subprocess.run([sys.executable, str(HTG / "htg_family.py"), str(p)], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        got = dict(zip(hf.FIELDS, out.stdout.split("\n")))
        row = hf.row(name)
        assert got["model"] == row["model"] and got["tag"] == name and got["min_disk_gb"] == str(row["min_disk_gb"])
        assert got["layers"] == str(row["layers"]) and got["placement_b_sha256"] == row["placement_b_sha256"]
        assert got["bake_kwargs"] == hf.bake_kwargs(name)
    assert hf.bake_kwargs("olmoe") == ""
    assert hf.bake_kwargs("mixtral") == ", moe='block_sparse_moe', proj=('w1', 'w3', 'w2')"
    assert hf.bake_kwargs("qwen36") == ", prefix='model.language_model.layers'"
    p = tmp_path / "bad.env"
    p.write_text("HTG_FAMILY=gptoss\n")
    out = subprocess.run([sys.executable, str(HTG / "htg_family.py"), str(p)], capture_output=True, text=True)
    assert out.returncode == 2 and out.stdout == "" and "gptoss is refused" in out.stderr
