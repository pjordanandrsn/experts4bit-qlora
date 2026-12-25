# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBG (bench/kbg): the scoring on receipts whose answer is known, one rule of the plan at a time. The whole run in miniature is tests/test_kbg_box.py.
The receipts are lane KBL's stand-ins (tests/test_kbl.py) with what this lane's hook adds."""
import copy
import hashlib
import importlib.util
import json
import re
import statistics
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KBG = ROOT / "bench" / "kbg"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


red = _load("kbg_reduce_tested", KBG / "kbg_reduce.py")
theirs = _load("kbg_kbl_tests", ROOT / "tests" / "test_kbl.py")
theirs.red = red.kbl                                       # their receipts, on this lane's pins and arms
SIZES, STEP = theirs.SIZES, theirs.STEP
TIME, PEAK = {"D": 2400.0, "F": 1900.0}, {"D": 23_002_000_000, "F": 23_792_000_000}
PLAN = "p" * 64
BOX = {"card": "NVIDIA GeForce RTX 5090", "driver": "595.84", "cpu": "a CPU", "single_thread_mops": 17.41, "python": [3, 11, 9], "plan_sha256": PLAN}
PACKAGES = ("experts4bit-qlora", "grouped-nf4-gemm")


def _start(arm, check=False):
    names = [*red.ITS_OWN, *red.SWITCHES[arm], *(red.OF_A_CHECK if check else ())]
    return {"environment": dict.fromkeys(names, "x"), "python": [3, 11, 9]}


def _counts(arm, sizes=SIZES, optimizer=True):
    """What a step counts when all is as the plan says: every second grouping is found again."""
    c = copy.deepcopy(red.expected(arm, sizes, optimizer))
    n = c["one upload"].pop("served")
    c["one upload"] = {"built": n // 2, "found": n - n // 2, **c["one upload"]}
    return {**c, "bound": {p: {"prebound": 9, "triton": 0} for p in PACKAGES}}


def _steps(median, draw=1):
    """60 step times whose median from step 11 on is ``median`` ms, to the last bit. The first ten are slow, as they are on a card."""
    return [median + 900.0 + draw] * 10 + [median + d for d in (-3.0, 0.0, 0.0, 3.0, 40.0)] * 10


def _timed(r, median, draw):
    own = _steps(median, draw)
    r.update(step_ms=[round(x, 1) for x in own], s_per_step_median_11plus=round(median / 1e3, 4))
    r["arm_hook"]["record"]["own"]["step_ms"] = own


def _receipt(tag):
    arm, draw = tag.rsplit("-", 1)
    r = theirs._receipt(tag)
    h = r["arm_hook"]["record"]
    h["edges"] = [{**e, "peak_allocated": PEAK[arm]} for e in h["edges"]]
    h["own"] = {"asked": dict.fromkeys(red.VARIABLES), "optimizer": "experts4bit_qlora.engines.adamw8bit.AdamW8bit", "counts": [_counts(arm) for _ in range(60)]}
    _timed(r, TIME[arm] + 4.0 * (int(draw) - 1), int(draw))
    return {**r, "peak_vram_gb": round(PEAK[arm] / 1e9, 3), "start": _start(arm), "host_load": 3.0}


SAID = {a: {"verdict": "PASS", "why": [], "first_step": STEP} for a in ("D", "F")}


def judged(change=None, said=SAID, box=BOX, plan=PLAN, **kw):
    found = {t: _receipt(t) for t in red.ORDER}
    if change:
        change(found)
    kw.setdefault("draws", red.ORDER[:1 + max(red.ORDER.index(t) for t in found)])                  # a draw that left no receipt was started all the same
    return red.verdict(found, said, box, plan, **kw)


def _set(tag, *path):
    """``_set("F-1", "a", "b", value)``: one entry of that draw's receipt. A path that starts with "record" is the hook's."""
    *path, value = path

    def change(found):
        at = found[tag]
        steps = ["arm_hook", *path] if path[0] == "record" else path
        for key in steps[:-1]:
            at = at[key]
        at[steps[-1]] = value
    return change


def _times(**ms):
    def change(found):
        for arm, pair in ms.items():
            for i, (t, x) in enumerate(zip(red.DRAWS[arm], pair)):
                _timed(found[t], x, 10 + i)
    return change


def _all(*changes):
    return lambda found: [c(found) for c in changes] and None


def _gone(*tags):
    return lambda found: [found.pop(t) for t in tags] and None


# -- the bars ----------------------------------------------------------------------------------------------------------------------------------------
def test_a_good_box():
    d = judged()
    assert d["void"] == {} and d["verdict"] == red.MET and d["established"] == [], d
    assert d["draws"]["F-2"]["ms_a_step"] == 1904.0 and d["draws"]["F-1"]["peaks_allocated_bytes"]["the 60 steps"] == PEAK["F"] and len(d["draws"]["F-1"]["peaks_allocated_bytes"]) == 3
    assert d["F_over_D"] == [f / x for f in (1900.0, 1904.0) for x in (2400.0, 2404.0)] and d["beside_it"] == "A GAIN OVER D" and d["spread_ms"] == {"D": 4.0, "F": 4.0}
    assert d["draws"]["D-1"]["peak_reserved_gb"] == 23.6 and d["draws"]["D-1"]["whole_card_estimate_gb"] == 24.3 and "no claim that this recipe runs on a card with 24 GB" in d["not_said"]


BELOW = float.fromhex((1925.0).hex()) - 2 ** -42           # the last number under the bar


@pytest.mark.parametrize("pair,missed", [
    ((BELOW, BELOW), []), ((1925.0, 1900.0), ["F-1"]), ((1900.0, 1925.0), ["F-2"]), ((1925.0000001, 1925.0), ["F-1", "F-2"]), ((1924.96, 1924.98), []),
    ((1800.0, 1925.04), ["F-2"]), ((2000.0, 1700.0), ["F-1"])])
def test_each_draw_is_held_against_the_bar_before_any_rounding(pair, missed):
    """1924.98 rounds to 1925.0 and passes; 1925.04 rounds to 1925.0 too and does not. No mean and no better draw helps the other."""
    assert BELOW < 1925.0
    d = judged(_times(F=pair))
    assert d["void"] == {} and [t for t in red.DRAWS["F"] if re.search(rf"\b{t} ", d["verdict"])] == missed, d["verdict"]
    assert d["verdict"].startswith(red.SPEED if missed else red.MET)


LONGEST = ("record", "longest_micro_batch", "passes")


def _peak(tag, where, n):
    if where == "the 60 steps":
        def change(found):
            found[tag]["arm_hook"]["record"]["edges"][-1]["peak_allocated"] = n
            found[tag]["peak_vram_gb"] = round(n / 1e9, 3)
        return change
    return _set(tag, *LONGEST, "later" in where, "forward" if "forward" in where else "loss_backward", "peak", n)


PLACES = ("the 60 steps", "first forward", "first backward", "later forward", "later backward")


@pytest.mark.parametrize("where", PLACES)
def test_each_peak_is_held_against_the_bar_in_bytes(where):
    under, at = judged(_peak("F-2", where, 23_999_999_999)), judged(_peak("F-2", where, 24_000_000_000))
    assert under["verdict"] == red.MET and at["verdict"].startswith(f"{red.MEMORY}: F-2 ") and "24,000,000,000 bytes" in at["verdict"]
    assert judged(_peak("D-1", where, 25_000_000_000))["verdict"] == red.MET                      # the bar is F's


def test_a_miss_stays_when_the_other_draw_is_missing_and_no_pass_is_said():
    for gone in (("F-2", "D-2"), ("F-2",)):
        d = judged(_all(_gone(*gone), _set("F-1", "peak_vram_gb", 23.792)))
        assert d["verdict"].startswith(red.INCOMPLETE) and red.MET not in d["verdict"] and "F_over_D" not in d
    d = judged(_all(_gone("F-2", "D-2"), _peak("F-1", "later backward", 24_100_000_000)))
    assert d["verdict"].startswith(red.MEMORY) and f"ALSO {red.INCOMPLETE}" in d["verdict"]
    d = judged(_all(_times(F=(1950.0, 1900.0)), _gone("F-2")))
    assert d["verdict"].startswith(f"{red.SPEED}: F-1 1950.0000 ms") and red.INCOMPLETE in d["verdict"]
    d = judged(_all(_times(F=(1950.0, 1900.0)), _peak("F-1", "the 60 steps", 24_000_000_000), _set("D-1", "status", "error")))
    assert d["verdict"].startswith(red.MEMORY) and red.SPEED in d["verdict"] and red.INCOMPLETE in d["verdict"] and list(d["void"]) == ["D-1"]


def test_running_out_of_memory_misses_the_memory_requirement():
    d = judged(_all(lambda found: theirs._out_of_memory(found, "F-1"), lambda found: found["F-1"].update(clock={}, start=_start("F")), _gone("F-2", "D-2")))
    assert list(d["did_not_fit"]) == ["F-1"] and d["verdict"].startswith(f"{red.MEMORY}: F-1 out of memory in the 60 steps, in step 7"), d["verdict"]


def test_the_held_out_loss_is_the_mean_of_two_draws_each():
    def loss(a, b):
        return _all(_set("F-1", "eval_loss_final", a), _set("F-2", "eval_loss_final", b))
    assert judged(loss(1.21, 1.198))["verdict"] == red.MET and judged(loss(1.204, 1.204))["verdict"] == red.MET
    for pair in ((1.206, 1.206), (1.194, 1.194)):
        d = judged(loss(*pair))
        assert d["verdict"].startswith(red.QUALITY) and d["beside_it"] == "NOT READ: THE HELD-OUT LOSS MOVED"
    d = judged(_all(loss(1.3, 1.3), _times(F=(1930.0, 1900.0))))
    assert d["verdict"].startswith(red.SPEED) and red.QUALITY in d["verdict"]                      # one failure hides no other


def test_a_gain_needs_all_four_ratios():
    assert judged(_times(F=(2401.0, 2402.0)))["beside_it"] == "NO GAIN OVER D" and judged(_times(F=(2399.0, 2399.5)))["beside_it"] == "A GAIN OVER D"


# -- what a draw must have been ----------------------------------------------------------------------------------------------------------------------
def test_the_counts_of_the_checked_step():
    """By hand, for 930, 828, 498 and 322 positions: F keeps 25, 16, 39 and 48 layers, D none."""
    kept = red.step_layers("F", SIZES)
    products = 4 * 96 - sum(kept)
    assert kept == [25, 16, 39, 48] and red.expected("F", SIZES)["one write"] == {"1": 0, "2": 2 * products, "auto": 2 * products} == {"1": 0, "2": 512, "auto": 512}
    assert red.expected("D", SIZES)["one upload"] == {"served": 768, "not_served": 0, "auto": 768, "backward": 384} and red.expected("D", SIZES)["one write"]["auto"] == 0
    assert red.expected("F", SIZES)["kept tensors"]["direct"] == 6 * 128 and sum(t for _, t in red.PLACES.values()) == 7


def _count(tag, step, what, key, value):
    return _set(tag, "record", "own", "counts", step, what, key, value)


@pytest.mark.parametrize("change,why", [
    (lambda at: at["one write"].update({"2": 0, "auto": 0}), "one write counted {'1': 0, '2': 0, 'auto': 0}"),
    (lambda at: at["one write"].update({"2": 256, "auto": 256}), "not {'1': 0, '2': 512"),          # the kept layers' own products: the form was off in the others
    (lambda at: at["one write"].update({"auto": 0}), "'auto': 0}"),                                    # somebody set it
    (lambda at: at["one write"].update({"1": 512, "2": 0}), "one write"), (lambda at: at["one upload"].update(built=0), "one upload"),
    (lambda at: at["one upload"].update(not_served=1), "one upload"), (lambda at: at["one upload"].update(backward=383), "one upload"),
    (lambda at: at["one upload"].update(auto=0), "one upload"), (lambda at: at["kept tensors"].update(direct=767, again=1), "kept tensors"),
    (lambda at: at["kept tensors"].update(direct=640), "kept tensors"), (lambda at: at.update({"fell back": {"activation": 1}}), "fell back"),
    (lambda at: at["optimizer"].update(direct=575, bitsandbytes=1), "optimizer"), (lambda at: at.pop("optimizer"), "optimizer")])
def test_a_step_that_counted_something_else_voids_the_draw(change, why):
    d = judged(lambda found: change(found["F-1"]["arm_hook"]["record"]["own"]["counts"][20]))
    assert list(d["void"]) == ["F-1"] and "1 steps ran something else, the first is step 21" in d["void"]["F-1"][0] and why in d["void"]["F-1"][0] and d["verdict"].startswith(red.INCOMPLETE)


def test_d_counts_no_block_and_no_kept_layer():
    d = judged(_all(_count("D-1", 0, "one write", "2", 768), _count("D-2", 59, "kept tensors", "direct", 6)))
    assert set(d["void"]) == {"D-1", "D-2"} and d["verdict"].startswith(red.INCOMPLETE) and "F_over_D" not in d


@pytest.mark.parametrize("package", PACKAGES)
def test_a_launch_way_that_was_never_taken_voids_the_draw(package):
    def slow(found, steps):
        for c in found["F-2"]["arm_hook"]["record"]["own"]["counts"][steps]:
            c["bound"][package] = {"prebound": 0, "triton": 9}
    d = judged(lambda found: slow(found, slice(10, None)))
    assert f"{package} did not launch through its own binding" in d["void"]["F-2"][0]
    assert judged(lambda found: slow(found, slice(0, 10)))["void"] == {}                             # Triton compiles in the first steps


@pytest.mark.parametrize("change,why", [
    (_set("F-1", "start", None), "nobody wrote down"), (_set("F-1", "start", "environment", "NF4_QLORA_ONE_WRITE", "0"), "its environment has NF4_QLORA_ONE_WRITE"),
    (_set("F-1", "start", "environment", "GNF4_ONE_UPLOAD", "0"), "has GNF4_ONE_UPLOAD"), (_set("F-1", "start", "environment", "NF4_QLORA_COMPACT_DELTA", "1"), "has NF4_QLORA_COMPACT_DELTA"),
    (_set("F-1", "start", "environment", "E4B_TRAIN_DETERMINISTIC", "1"), "has E4B_TRAIN_DETERMINISTIC"), (_set("F-1", "start", "environment", {}), "lacks E4B_SHA"),
    (_set("F-1", "start", "python", [3, 12, 1]), "Python [3, 12, 1]"), (_set("F-1", "record", "own", "asked", "GNF4_ONE_UPLOAD", "auto"), "when the hook was loaded"),
    (_set("F-1", "record", "own", "asked", {}), "when the hook was loaded"),
    (_set("F-1", "record", "own", "optimizer", "bitsandbytes.optim.adamw.AdamW8bit"), "the optimizer is bitsandbytes"),
    (_set("F-1", "record", "own", "step_ms", 7, 1.0), "not the arm's"), (_set("F-1", "record", "own", "step_ms", 30, float("nan")), "not rounded"),
    (_set("F-1", "record", "own", "step_ms", [1.0] * 59), "not 60 step times"), (_set("F-1", "record", "own", "counts", []), "counts of 0 steps"),
    (_set("F-1", "peak_vram_gb", 23.791), "the peak of the steps is"), (_set("F-1", "clock", {"verdict": "REFUSE", "why": "slow"}), "card clock REFUSE"),
    (_set("F-1", "record", "compact_delta", False), "compact"), (_set("F-1", "record", "first_step", {}), "do not form the step"),
    (_set("F-1", "env", "commits", "grouped-nf4-gemm", "0" * 40), "not the pinned")])
def test_a_draw_that_was_something_else_is_void(change, why):
    d = judged(change)
    assert list(d["void"]) == ["F-1"] and any(why in x for x in d["void"]["F-1"]), d["void"]
    assert d["verdict"].startswith(red.INCOMPLETE)


def test_no_valid_draw_of_f_is_void():
    d = judged(_all(_set("F-1", "start", None), _set("F-2", "start", None), _peak("F-1", "the 60 steps", 25 * 10 ** 9)))
    assert d["verdict"] == "VOID: F HAS NO VALID DRAW"                                                # what a void draw read is no reading


def test_a_copied_draw_counts_for_neither():
    d = judged(lambda found: found["F-2"].update(step_ms=found["F-1"]["step_ms"]))
    assert set(d["void"]) == {"F-1", "F-2"}


# -- the box -----------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("key,value,why", [
    ("single_thread_mops", 19.01, "one core reads 19.01"), ("single_thread_mops", 14.99, "one core"), ("single_thread_mops", None, "one core"), ("python", [3, 12, 1], "Python"),
    ("driver", "615.10", "driver 615.10"), ("driver", "579.9", "driver"), ("card", "NVIDIA GeForce RTX 4090", "card"), ("plan_sha256", "q" * 64, "the box held the plan")])
def test_another_host_or_plan_voids_the_box(key, value, why):
    d = judged(box={**BOX, key: value})
    assert d["verdict"].startswith("VOID: ") and why in d["verdict"] and "draws" not in d
    assert judged(box={**BOX, "single_thread_mops": 19.0})["verdict"] == red.MET


@pytest.mark.parametrize("change,why", [
    (_set("D-2", "env", "host", "uuid", "another"), "more than one host"), (_set("F-2", "eval_loss_step0", 1.8), "more than one eval_loss_step0"),
    (_set("F-2", "start_sha_as_bf16", "z"), "more than one start_sha_as_bf16")])
def test_draws_that_cannot_be_compared_void_the_box(change, why):
    assert why in judged(change)["verdict"] and judged(change)["verdict"].startswith("VOID")


@pytest.mark.parametrize("draws", [("F-1", "D-1", "F-2", "D-2"), ("D-1", "F-1", "F-2", "D-2", "F-1"), ("D-1", "F-1", "F-1", "F-1", "F-2", "D-2"), ("D-1", "F-1", "F-1", "F-2", "D-2")])
def test_another_order_voids_the_box(draws):
    """The last one is a repeat whose first try nobody kept."""
    assert judged(draws=draws)["verdict"].startswith("VOID: the draws started as ")


def test_what_the_checks_decide():
    def said(**x):
        return {**SAID, **{a: {"verdict": v, "why": ["w"], "first_step": STEP} for a, v in x.items()}}
    assert judged(said=said(F="DIFFER"))["verdict"] == red.DIFFER and judged(said=said(F="DID NOT FIT"))["verdict"] == red.NO_ROOM
    assert judged(said=said(D="DIFFER"))["verdict"].startswith("VOID: D DOES NOT REPEAT") and judged(said=said(F="VOID"))["verdict"] == "VOID: F HAS NO VALID DRAW"


# -- the checks and the order ------------------------------------------------------------------------------------------------------------------------
passing = theirs.passing


def _checks(folder, change=lambda docs: None):
    """The files of the three checks, as the box leaves them, after ``change``."""
    docs = theirs._checks(folder)
    for g in red.GATES:
        name = red.arm_of(g)
        n = sum(red.step_layers(name, SIZES))
        form = "on" if name == "F" else "off"
        docs[f"{g}.json"].update(asked=dict.fromkeys(red.VARIABLES), counts=_counts(name, optimizer=False), peak_allocated=23 * 10 ** 9, made_in_the_backward=7 * n,
                                 compact_form={"kept": {form: n} if n else {}, "recomputed": {form: 2 * (192 - n)}},
                                 places={p: {"calls": c * n, "direct": c * n, "tensors": t * n} for p, (c, t) in red.PLACES.items()} if n else {})
        docs[f"start-{g}.json"] = _start(name, check=True)
    change(docs)
    for name, doc in docs.items():
        (folder / name).unlink(missing_ok=True)
        if doc is not None:
            (folder / name).write_text(json.dumps(doc))


def test_the_checks_of_a_good_box_pass(tmp_path, passing):
    _checks(tmp_path)
    said = red.gradients(tmp_path)
    assert {a: x["verdict"] for a, x in said.items()} == {"D": "PASS", "F": "PASS"} and said["D"]["peak_allocated"] == [23 * 10 ** 9] * 2, said


@pytest.mark.parametrize("gate,change,why", [
    ("gate-F", lambda d: d["compact_form"].update(recomputed={"off": 128}), "the compact form by layer pass"),      # on in kept layers alone
    ("gate-F", lambda d: d["compact_form"].update(kept={"on": 127}), "the compact form by layer pass"),
    ("gate-F", lambda d: d["counts"]["one write"].update({"2": 256, "auto": 256}), "one write counted"), ("gate-F", lambda d: d.update(made_in_the_backward=895), "895 tensors"),
    ("gate-F", lambda d: d["places"].pop("activation"), "the places of a kept layer"), ("gate-F", lambda d: d["places"]["keys and values"].update(tensors=128), "the places"),
    ("gate-F", lambda d: d["asked"].update(NF4_QLORA_COMPACT_DELTA="1"), "when the hook was loaded"), ("gate-D", lambda d: d["compact_form"].update(recomputed={"on": 384}), "gate-D: the compact form"),
    ("gate-D-again", lambda d: d["counts"]["one upload"].update(auto=0), "gate-D-again: one upload"), ("start-gate-F", lambda d: d["environment"].update(GNF4_ONE_UPLOAD="1"), "has GNF4_ONE_UPLOAD"),
    ("start-gate-D", lambda d: d["environment"].pop("KML_GATE"), "lacks KML_GATE")])
def test_a_check_that_ran_something_else_is_void(tmp_path, passing, gate, change, why):
    _checks(tmp_path, lambda docs: change(docs[f"{gate}.json"]))
    arm = "F" if gate.endswith("F") else "D"
    said = red.gradients(tmp_path)
    assert said[arm]["verdict"] == "VOID" and any(why in x for x in said[arm]["why"]), said[arm]
    assert said["D" if arm == "F" else "F"]["verdict"] == "PASS"


def _run(folder, tries=None):
    """Hand out the whole run; every draw leaves the receipt of ``tries``, else a good one. Returns what was started, and the last word."""
    ran = []
    while (tag := red.hand_out(folder)) not in ("DONE", "STOP"):
        ran.append(tag)
        assert len(ran) < 20
        if tag in red.GATES:
            continue
        r = (tries or {}).get(tag, _receipt)(tag)
        if r is None:
            continue
        for name, key in (("clock-{}", "clock"), ("start-{}", "start"), ("where-{}", "where")):
            if r.get(key) is not None:
                (folder / f"{name.format(tag)}.json").write_text(json.dumps(r.pop(key)))
        (folder / f"{tag}.json").write_text(json.dumps(r))
    return ran, tag


def _score(folder):
    return red.verdict(red.receipts(folder), red.gradients(folder), BOX, PLAN, red.receipts(folder, ".first"), red.started(folder, "draws"))


def _slow(change=lambda r: None, always=False):
    """A draw whose card did not hold its clock, the first time or always."""
    seen = []

    def made(tag):
        r = _receipt(tag)
        change(r)
        if always or not seen:
            r["clock"] = {"verdict": "REFUSE", "why": "slow", "sm_median": 2400}
        seen.append(tag)
        return r
    return made


def test_the_order(tmp_path, passing):
    _checks(tmp_path)
    assert _run(tmp_path) == (["gate-D", "gate-D-again", "gate-F", "D-1", "F-1", "F-2", "D-2"], "DONE") and _score(tmp_path)["verdict"] == red.MET


@pytest.mark.parametrize("tag", red.ORDER)
def test_a_failed_clock_alone_is_repeated_at_once_and_both_tries_are_kept(tmp_path, passing, tag):
    _checks(tmp_path)
    at = red.ORDER.index(tag)
    assert _run(tmp_path, {tag: _slow()})[0] == [*red.GATES, *red.ORDER[:at], tag, *red.ORDER[at:]]
    d = _score(tmp_path)
    assert d["verdict"] == red.MET and list(d["repeated"]) == [tag] and d["repeated"][tag]["clock_mhz"] == 2400 and (tmp_path / f"{tag}.first.json").exists()


def test_nothing_else_is_repeated(tmp_path, passing):
    cases = {"slow": lambda tag: _slowly(tag), "void too": _slow(lambda r: r["arm_hook"]["record"]["own"]["counts"][3]["one write"].update(auto=0)),
             "another host": _slow(lambda r: r["env"]["host"].update(uuid="x")), "died": lambda tag: None, "twice": _slow(always=True)}
    for name, made in cases.items():
        folder = tmp_path / name
        folder.mkdir()
        _checks(folder)
        ran, last = _run(folder, {"F-1": made})
        assert ran.count("F-1") == (2 if name == "twice" else 1) and ran[-1] == "D-2" and last == "DONE", (name, ran)
        assert not _score(folder)["verdict"].startswith(red.MET), name


def _slowly(tag):
    """Too slow for the bar, and nothing wrong with it."""
    r = _receipt(tag)
    _timed(r, 1999.0, 1)
    return r


def test_only_one_draw_in_the_run_is_repeated(tmp_path, passing):
    _checks(tmp_path)
    assert _run(tmp_path, {"F-1": _slow(), "D-2": _slow()})[0] == [*red.GATES, "D-1", "F-1", "F-1", "F-2", "D-2"]
    assert _score(tmp_path)["verdict"].startswith(f"{red.INCOMPLETE}: D-2: card clock REFUSE")
    second = _receipt("D-2")
    d = judged(firsts={"F-1": {**_receipt("F-1"), "clock": {"verdict": "REFUSE"}}, "D-2": {**second, "clock": {"verdict": "REFUSE"}}}, draws=("D-1", "F-1", "F-1", "F-2", "D-2", "D-2"))
    assert d["verdict"].startswith("VOID: more than one draw was repeated")


def test_a_repeat_of_a_draw_that_had_more_wrong_or_nothing_is_void():
    draws = ("D-1", "F-1", "F-1", "F-2", "D-2")
    d = judged(firsts={"F-1": _receipt("F-1")}, draws=draws)
    assert "its first try's clock had not failed" in d["void"]["F-1"][0]
    first = {**_receipt("F-1"), "clock": {"verdict": "UNREAD"}, "start": None}
    assert "more than its first try's clock had failed" in judged(firsts={"F-1": first}, draws=draws)["void"]["F-1"][0]


def test_when_the_run_stops(tmp_path, passing):
    def ran(name, change=lambda docs: None, tries=None):
        folder = tmp_path / name
        folder.mkdir()
        _checks(folder, change)
        out = _run(folder, tries)
        return out, _score(folder)["verdict"]
    out, says = ran("no reference", lambda docs: docs["grad_gate-D.json"].update(says="DIFFER"))
    assert out == (["gate-D", "gate-D-again"], "STOP") and says.startswith("VOID: D DOES NOT REPEAT")
    out, says = ran("F differs", lambda docs: docs["grad_gate-F.json"].update(says="DIFFER"))
    assert out == (list(red.GATES), "STOP") and says == red.DIFFER
    assert ran("first draw died", tries={"D-1": lambda tag: None})[0] == ([*red.GATES, "D-1"], "STOP")
    out, says = ran("no clock", tries={"D-1": _slow(always=True)})
    assert out == ([*red.GATES, "D-1", "D-1"], "STOP") and says.startswith("VOID: F HAS NO VALID DRAW")

    def full(tag):
        found = {tag: _receipt(tag)}
        theirs._out_of_memory(found, tag)
        return {**found[tag], "clock": {}, "start": _start("F")}
    out, says = ran("no room", tries={"F-1": full})
    assert out == ([*red.GATES, "D-1", "F-1"], "DONE") and says.startswith(red.MEMORY)


def test_the_command_scores_a_folder(tmp_path, passing, monkeypatch, capsys):
    _checks(tmp_path)
    _run(tmp_path)
    (tmp_path / "box.json").write_text(json.dumps({**BOX, "plan_sha256": hashlib.sha256((KBG / red.PLAN).read_bytes()).hexdigest()}))
    monkeypatch.setattr("sys.argv", ["kbg_reduce.py", "score", str(tmp_path)])
    red.main()
    assert capsys.readouterr().out.strip().splitlines()[-1] == f"VERDICT {red.MET}"
    doc = json.loads((tmp_path / "kbg_verdict.json").read_text())
    assert doc["draws"]["F-1"]["ms_a_step"] == statistics.median(_steps(1900.0)[10:]) and doc["packages"]["grouped-nf4-gemm"] == red.GNF4_SHA


# -- the plan ----------------------------------------------------------------------------------------------------------------------------------------
def test_the_plan_says_what_the_kit_does():
    text = (KBG / red.PLAN).read_text(encoding="utf-8")
    for name in ("E4B_SHA", "GNF4_SHA", "TRITON", "TORCH"):
        assert getattr(red, name) in text, name
    assert ("OPEN" in text) == bool(red.OPEN) and all(v in text for v in red.VARIABLES) and "1,925 ms" in text and "24,000,000,000 bytes" in text
    assert "15.0 to 19.0 Mops" in text and red.MOPS == (15.0, 19.0) and "Python 3.11" in text and "0.005" in text and red.kbl.CHECKED_STEP == 43 and "number 43" in text
    assert all(f"`{p}`" in text for p in red.PLACES)


def test_lane_kbl_s_own_module_is_left_alone():
    alone = _load("kbl_reduce_alone", ROOT / "bench" / "kbl" / "kbl_reduce.py")
    assert alone.E4B_SHA == alone.RUNS["kbl-5090-2"][0] != red.kbl.E4B_SHA == red.kml.E4B_SHA == red.E4B_SHA and red.kml.GNF4_SHA == red.GNF4_SHA != alone.GNF4_SHA
