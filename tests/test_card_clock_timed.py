# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""bench/common/card_clock_timed.py: the card-clock floor over the timed steps alone, and the stock power limit at the burn.

The main case is one real RTX 5090 that ran both frameworks (p238-shake-r6, loads 4 and 7), each with a stamp before every step. Read over
the whole log, e4b's median is 2992 MHz and Unsloth's is 2647, so the old rule refuses one side of a comparison on one healthy card. Read
over the timed steps they are 3000 and 2947. The slow cards are real logs too: tc1-5090-pos79-r1 (2400 MHz, Reliability on every busy
sample) and tc1-5090-136 (2377 MHz under its power cap)."""
import hashlib
import importlib.util
import json
import pathlib
import re
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
TOOL = REPO / "bench" / "common" / "card_clock_timed.py"
FX = REPO / "tests" / "fixtures" / "card_clock"
RECEIPTS = REPO / "bench" / "h2h-2026-10-02" / "tc1" / "receipts"
SLOW = RECEIPTS / "tc1-5090-pos79-r1" / "tc1" / "gpuclk_qwen3pos79_e4b_fused_attn4_m_fd.txt"
POWER_CAPPED = RECEIPTS / "tc1-5090-136" / "gpuclk_qwen3pos68_e4b_fused_attn4_m_pd.txt"
FIXTURE_SHA256 = {"p238-shake-r6_gpuclk_4.txt": "b6ba177d12fadad509f62f4cda267d0d9eeed2b992e77d4441ed56f5fd9cb828",
                  "p238-shake-r6_gpuclk_7.txt": "9c0b3d725e88a839f0e0a3dd2f32191d95b1f278fbd7c344f39c2edb9a31da90",
                  "p238-shake-r6_steps_4.json": "2899e6000a40bb087a784afa31ebfec69130d52e5cf6c82a84bc8ca54bb06a75",
                  "p238-shake-r6_steps_7.json": "6796f7bbd8dfb965da79240eb62e56df9fae0be0547c8145ce548fafa10b6741"}
FLOOR = 2700


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _load(TOOL, "card_clock_timed")
CC = T._card_clock()


def receipt(starts, step_s, **extra):
    """An arm receipt whose step i starts at starts[i] and lasts step_s; the closing stamp follows the last step."""
    edges = [{"i": i, "t": float(t)} for i, t in enumerate(list(starts) + [starts[-1] + step_s])]
    return dict({"step_ms": [step_s * 1000.0] * len(starts), "arm_hook": {"record": {"edges": edges}}}, **extra)


def log(path, rows):
    """A clock log from (epoch, SM MHz) or (epoch, SM MHz, reason mask) rows."""
    path.write_text("".join(f"{r[0]} {r[1]}, 14001, 50, 0x{(r[2] if len(r) > 2 else 0):016x}\n" for r in rows))
    return str(path)


def draw(tmp_path, rows, rec, floor=FLOOR):
    return T.read_draw(log(tmp_path / "gpuclk.txt", rows), rec, floor)


# -- one healthy card, two frameworks -------------------------------------------------------------------------------------------------
def test_the_fixtures_are_the_stored_bytes():
    assert {n: hashlib.sha256((FX / n).read_bytes()).hexdigest() for n in FIXTURE_SHA256} == FIXTURE_SHA256


def test_one_healthy_card_is_refused_for_one_framework_by_the_whole_log_and_for_neither_by_the_timed_steps():
    whole, timed = {}, {}
    for load in (4, 7):
        rec, path = json.loads((FX / f"p238-shake-r6_steps_{load}.json").read_text()), str(FX / f"p238-shake-r6_gpuclk_{load}.txt")
        s = CC.summarize_log(path)
        whole[rec["framework"]] = (s["sm_median"], CC.passes(s, FLOOR, mode="clock")[0])
        d = T.read_draw(path, rec, FLOOR)
        timed[rec["framework"]] = (d["sm_median"], d["verdict"], d["busy_samples"], d["whole_log_sm_median"])
    assert whole == {"e4b": (2992, True), "unsloth": (2647, False)}
    assert timed == {"e4b": (3000, "PASS", 679, 2992), "unsloth": (2947, "PASS", 358, 2647)}


def test_an_arm_that_finishes_sooner_is_not_judged_by_its_idle_seconds(tmp_path):
    """Two arms of 60 steps on one card at 2880 MHz under load and 2400 MHz while it waits, in logs of the same length. The one that takes a
    third of the time per step spends most of its log waiting. The whole log refuses it alone; the timed steps give both one verdict."""
    old, new = {}, {}
    for name, step in (("slow", 6.0), ("fast", 2.0)):
        starts = [1000 + i * step for i in range(60)]
        rows = [(t, 2880 if 1000 <= t < 1000 + 60 * step else 2400) for t in range(900, 1400)]
        d = draw(tmp_path, rows, receipt(starts, step))
        old[name] = CC.passes(CC.summarize_log(str(tmp_path / "gpuclk.txt")), FLOOR, mode="clock")[0]
        new[name] = (d["verdict"], d["sm_median"])
    assert old == {"slow": True, "fast": False} and new == {"slow": ("PASS", 2880), "fast": ("PASS", 2880)}


@pytest.mark.parametrize("idle", [0, 60, 6000])
def test_seconds_outside_the_steps_never_change_the_verdict(tmp_path, idle):
    rec = receipt([1000 + 2 * i for i in range(30)], 2.0)
    steps = [(t, 2880) for t in range(1000, 1060)]
    d = draw(tmp_path, steps + [(1060 + i, 2400, 0x8) for i in range(idle)], rec)       # a slowdown bit too: it is not a step's
    assert (d["verdict"], d["sm_median"], d["busy_samples"], d["any_sample_bits_seen"]) == ("PASS", 2880, 60, [])


# -- a slow card is still refused ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("path, clock", [(SLOW, 2400), (POWER_CAPPED, 2377)])
def test_a_card_that_is_slow_under_load_is_refused(path, clock):
    busy = [r[0] for r in map(CC.parse_gpuclk_line, path.open()) if r and r[1] > CC.BUSY_MHZ]
    first, last = busy[len(busy) // 4], busy[-len(busy) // 4]                            # the middle half of its busy stretch
    d = T.read_draw(str(path), receipt(list(range(first, last, 5)), 5.0), FLOOR)
    assert d["verdict"] == "REFUSE" and d["sm_median"] == clock and "MHz < floor 2700" in d["why"]


def test_a_fast_wait_does_not_hide_a_slow_step(tmp_path):
    rows = [(t, 2400 if 1000 <= t < 1060 else 2900) for t in range(500, 2000)]
    assert CC.passes(CC.summarize_log(log(tmp_path / "g.txt", rows)), FLOOR, mode="clock")[0]      # the whole log passes it
    assert draw(tmp_path, rows, receipt([1000 + 2 * i for i in range(30)], 2.0))["verdict"] == "REFUSE"


def test_a_slowdown_bit_inside_a_step_refuses(tmp_path):
    rows = [(t, 2880, 0x40 if t == 1010 else 0) for t in range(1000, 1060)]
    d = draw(tmp_path, rows, receipt([1000 + 2 * i for i in range(30)], 2.0))
    assert d["verdict"] == "REFUSE" and d["any_sample_bits_seen"] == ["HwThermalSlowdown"]


# -- unread is neither a pass nor a refusal --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seconds, verdict", [(19, "UNREAD"), (20, "PASS")])
def test_fewer_than_twenty_samples_is_unread(tmp_path, seconds, verdict):
    assert draw(tmp_path, [(t, 2880) for t in range(900, 1200)], receipt([1000], float(seconds)))["verdict"] == verdict


def test_twenty_slow_samples_refuse_and_nineteen_do_not(tmp_path):
    rows = [(t, 2400) for t in range(900, 1200)]
    assert [draw(tmp_path, rows, receipt([1000], float(s)))["verdict"] for s in (19, 20)] == ["UNREAD", "REFUSE"]


def _bad(change):
    rec = receipt([1000 + 2 * i for i in range(30)], 2.0)
    change(rec, rec["arm_hook"]["record"]["edges"])
    return rec


@pytest.mark.parametrize("change", [
    lambda r, e: r.pop("arm_hook"), lambda r, e: r.pop("step_ms"), lambda r, e: r.update(step_ms=[]),
    lambda r, e: e.pop(), lambda r, e: e.pop(3), lambda r, e: e.reverse(), lambda r, e: e[4].pop("t"),
    lambda r, e: e[4].update(t=float("nan")), lambda r, e: r["step_ms"].__setitem__(4, 0.0), lambda r, e: r["step_ms"].__setitem__(4, None),
    lambda r, e: r["step_ms"].__setitem__(4, 2100.0),                                    # longer than the gap to its next stamp
], ids=["no hook", "no durations", "no steps", "no closing stamp", "a stamp short", "reversed", "a stamp without a time", "a NaN stamp",
        "a zero step", "a missing step", "a step past its next stamp"])
def test_stamps_that_do_not_describe_the_steps_are_unread(tmp_path, change):
    d = draw(tmp_path, [(t, 2880) for t in range(900, 1200)], _bad(change))
    assert d["verdict"] == "UNREAD" and d["why"]


def test_no_log_and_no_receipt_are_unread(tmp_path):
    assert T.read_draw(str(tmp_path / "absent.txt"), receipt([1000], 60.0), FLOOR)["verdict"] == "UNREAD"
    assert draw(tmp_path, [(t, 2880) for t in range(900, 1200)], None)["verdict"] == "UNREAD"


# -- which seconds count ---------------------------------------------------------------------------------------------------------------
def test_an_evaluation_between_two_steps_is_left_out_and_a_log_line_is_not():
    starts = [1000.0, 1002.1, 1004.2, 1034.2, 1036.3]                                    # 30 s of evaluation after step 2
    windows, why = T.step_windows(receipt(starts, 2.0)["arm_hook"]["record"]["edges"], [2000.0] * 5)
    assert why == "" and windows == [(1000.0, 1006.2), (1034.2, 1038.3)]
    alone, _ = T.step_windows(receipt([1000.0, 1030.0], 2.0)["arm_hook"]["record"]["edges"], [2000.0] * 2)      # one step, then an evaluation
    assert alone == [(1000.0, 1002.0), (1030.0, 1032.0)]


def test_a_row_counts_only_when_its_whole_second_is_inside():
    rows = [(e, 2880, 0, 0, 0) for e in range(998, 1008)]
    assert [r[0] for r in T.timed_samples(rows, [(1000.5, 1004.5)])] == [1001, 1002, 1003]
    assert [r[0] for r in T.timed_samples(rows, [(1000.0, 1002.0), (1005.0, 1006.0)])] == [1000, 1001, 1005]


def test_the_step_where_the_profiler_starts_is_left_out(tmp_path):
    rows = [(t, 2400 if 1040 <= t < 1100 else 2880) for t in range(1000, 1200)]          # slow only from step 2's stamp to its end
    rec = receipt([1000, 1020, 1040, 1100], 20.0)
    rec["arm_hook"]["record"]["edges"][2]["t"] = 1040.0
    d = draw(tmp_path, rows, dict(rec, profile_steps=3, profile_warm=2))
    assert (d["busy_samples"], d["sm_median"], d["any_sample_bits_seen"]) == (60, 2880, [])
    assert draw(tmp_path, rows, dict(rec, profile_steps=0, profile_warm=2))["busy_samples"] == 80      # no profiler: every step counts


# -- the stamps come from tc1_arm.py's own hook ----------------------------------------------------------------------------------------
def test_tc1_arm_loads_the_stamping_hook_and_its_record_is_what_the_rule_reads(monkeypatch, tmp_path):
    arm = _load(REPO / "bench" / "tc1" / "tc1_arm.py", "tc1_arm_for_card_clock_timed")
    monkeypatch.syspath_prepend(str(TOOL.parent))
    monkeypatch.setenv("TC1_ARM_HOOK", "card_clock_timed:make")
    monkeypatch.setenv("TC1_ARM_HOOK_SHA256", hashlib.sha256(TOOL.read_bytes()).hexdigest())
    h = arm.load_arm_hook(arm.build_parser().parse_args(["--out", str(tmp_path), "--tag", "clock"]))
    assert h["phases"] == ["step_edge", "record"]
    now = iter([1000.0, 1002.0, 1004.0])
    monkeypatch.setattr(sys.modules["card_clock_timed"].time, "time", lambda: next(now))
    for i in range(3):
        h["obj"].step_edge(i)
    record = json.loads(json.dumps(h["obj"].record()))
    assert T.step_windows(record["edges"], [1990.0, 1990.0]) == ([(1000.0, 1003.99)], "")


# -- the power limit at the burn --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("line, ok", [
    ("575.00, 575.00, 575.00", True), ("600.00, 600.00, 575.00", True), ("450.00, 450.00, 575.00", False),
    ("450.00, 575.00, 575.00", False),                                                   # the enforced limit binds, not the one set
    ("574.00, 574.00, 575.00", False), ("[N/A], 575.00, 575.00", False), ("nan, 575.00, 575.00", False), ("575.00", False), ("", False)])
def test_the_enforced_power_limit_must_reach_the_stock_limit(line, ok):
    """``line`` is what nvidia-smi prints for the enforced, set and default limits, in the order the query names them."""
    assert T.POWER_QUERY == "enforced.power.limit,power.limit,power.default_limit"
    assert T.judge_power(line, 575)[0] is ok


GOOD_BURN = CC.summarize([(2880, 14001, 60, 0)] * 80)


def test_the_screen_needs_the_power_limit_and_the_clock():
    ran = []

    def screen(line, summary=GOOD_BURN):
        return T.screen_card(FLOOR, 575, 1.0, power_line=lambda: line, burn=lambda s: ran.append(s) or dict(summary))
    good = screen("575.00, 575.00, 575.00")
    assert good["pass"] is True and good["power"]["enforced.power.limit"] == 575.0 and good["refusal"] is None and len(ran) == 1
    low = screen("450.00, 450.00, 575.00")
    assert (low["pass"], low["refusal"]) == (False, "power_limit") and "450 W" in low["why"] and len(ran) == 1      # no burn is spent on it
    assert screen("[N/A], 575.00, 575.00")["refusal"] == "probe_error"
    slow = screen("575.00, 575.00, 575.00", CC.summarize([(2400, 14001, 60, 0)] * 80))
    assert (slow["pass"], slow["refusal"]) == (False, "below_floor")


def test_a_screen_that_cannot_read_the_card_refuses():
    def fails(*_):
        raise OSError("no nvidia-smi")
    assert T.screen_card(FLOOR, 575, 1.0, power_line=fails)["refusal"] == "probe_error"
    out = T.screen_card(FLOOR, 575, 1.0, power_line=lambda: "575.00, 575.00, 575.00", burn=fails)
    assert (out["pass"], out["refusal"]) == (False, "probe_error")


# -- the note beside the published rows ------------------------------------------------------------------------------------------------
def test_the_note_says_what_the_scan_counted_and_names_real_claims():
    scan = json.loads((REPO / "bench" / "tc1" / "clock_window_scan.json").read_text(encoding="utf-8"))
    note = (REPO / "bench" / "h2h-2026-10-02" / "tc1" / "NOTE-card-clock-2026-12-24.md").read_text(encoding="utf-8")
    for fw, name in (("e4b", "e4b"), ("unsloth", "Unsloth")):
        s = scan[fw]
        assert f"| {name} | {s['logs']} | {s['refused_whole_log']} | {s['refused_under_load']} |" in note and s["refused_under_load_only"] == 0
    whole, load = scan["one_sided_whole_log"], scan["one_sided_under_load"]
    assert sorted(v["refused"] for v in whole.values()) == ["e4b"] * 6 + ["unsloth"] and list(load) == ["tc1-5090-113"]
    assert f"read {scan['logs']} stored TC1 training logs from {scan['boxes']} RTX 5090 boxes" in note
    assert f"{scan['logs_with_under_20_loaded_samples']} logs had fewer than 20" in note
    for box, v in whole.items():
        watts = scan["boxes_below_stock_limit"].get(box, 575)
        assert f"| `{box}` | {v['e4b_mhz']:,} / {v['unsloth_mhz']:,} | {watts:.0f} W |" in note, box
    for box, v in scan["refused_under_load_by_box"].items():
        if box not in whole:
            assert f"| `{box}` | {v['mhz']:,} ({v['logs']} of {v['of']}" in note, box
    claims = {c["id"] for c in json.loads((REPO / "docs" / "claims.json").read_text(encoding="utf-8"))["claims"]}
    named = set(re.findall(r"`(e4b\.[^`]+)`", note))
    assert len(named) >= 12 and named <= claims
    common = (REPO / "bench" / "common" / "README.md").read_text(encoding="utf-8")
    below, held = len(scan["boxes_below_stock_limit"]), scan["boxes_below_stock_limit_that_passed_every_draw_under_load"]
    assert f"{below} of {scan['boxes']} RTX 5090 boxes, and {held} of those {below} held" in common


# -- the command line -------------------------------------------------------------------------------------------------------------------
def test_the_command_line_exit_codes(tmp_path):
    rec = tmp_path / "arm.json"
    rec.write_text(json.dumps(receipt([1000 + 2 * i for i in range(30)], 2.0)))

    def check(rows, receipt_path=rec):
        p = subprocess.run([sys.executable, str(TOOL), "check-draw", log(tmp_path / "g.txt", rows), str(receipt_path), "--floor", "2700"],
                           capture_output=True, text=True)
        return p.returncode, json.loads(p.stdout)["verdict"]
    assert check([(t, 2880) for t in range(1000, 1060)]) == (0, "PASS")
    assert check([(t, 2400) for t in range(1000, 1060)]) == (1, "REFUSE")
    assert check([(t, 2880) for t in range(1000, 1010)]) == (2, "UNREAD")
    assert check([(t, 2880) for t in range(1000, 1060)], tmp_path / "absent.json") == (2, "UNREAD")
    burn = subprocess.run([sys.executable, str(TOOL), "burn", "--floor", "2700", "--stock-watts", "575", "--out", str(tmp_path / "b.json")],
                          capture_output=True, text=True, env={"PATH": str(tmp_path)})           # no nvidia-smi on this path
    assert burn.returncode == 18 and json.loads((tmp_path / "b.json").read_text())["pass"] is False
