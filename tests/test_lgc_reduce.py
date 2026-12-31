# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""LGC's decisions and its reducer (bench/lgc/): one whole box as evidence files, then one thing wrong at a time."""
import copy
import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "bench" / "lgc"
sys.path.insert(0, str(HERE))
import lgc_cli as C  # noqa: E402
import lgc_plan as P  # noqa: E402
import lgc_reduce as R  # noqa: E402
import lgc_rows  # noqa: E402

GiB = 1 << 30
#: five questions read token by token and in one pass: one of them as far off as a sound small model was, 0.148 of the largest value
BY_STEP = [{"id": f"api:{i}", "tokens": 500 + i, "layers": 48, "held": [[n] for n in range(492 + i, 500 + i)], "worst_difference": d, "largest": 25.0} for i, d in enumerate((0.4, 3.7, 1.0, 0.8, 2.1))]
SETUP = {"adapter_dtype": "fp32", "alpha": 32.0, "attention_adapter_dtype": None, "attn_4bit": False, "blocksize": 64, "quant_type": "nf4", "r": 16, "train_attention": True,
         "train_experts": True, "expert_residency": "host", "expert_kernel": "grouped_nf4", "pin": True}
CANDIDATES = {n: {"version": v, "commit": "c" * 40, "wheel": f"{n}-{v}.whl", "sha256": n[0] * 64}
              for n, v in (("loggetta", "0.8.0"), ("experts4bit-qlora", "0.61.0"), ("grouped-nf4-gemm", "0.54.0"))}


def kept(updates, **change) -> dict:
    """What a process counted that kept the package's defaults for ``updates``: the least of it."""
    return {"rotary": {"calls": 48 * updates}, "loss": {"runtime_refusals": 0}, **change}


def receipt(m, loop, said=5000.0):
    return {"status": "OK", "model": {"model": P.MODEL}, "setup": dict(SETUP), "data": {**P.RECIPE, "format": "chat"},
            "workload": {"micro_batch": m, "grad_accum": 8 // m, "loop": loop, "rows": P.RECIPE["blocks"], "loss_in_chunks": True},
            "correctness": {"losses": [1.0] * P.UPDATES, "steps_without_trained_tokens": 0},
            "measured": {"step_seconds": [40.0] * P.UPDATES, "s_per_step_median": 40.0, "device_peak_bytes": 10 * GiB, "host_required_peak_bytes": 23 * GiB},
            "engaged": {"chunked_lm_loss": {"branch": "chunked"}}, "artifacts": {"adapter": {"dir": "automatic"}},
            "plan": {"selected": {"device_bytes": 10 * GiB, "host_bytes": 23 * GiB}},
            "pace": {"out_of_memory": {"probe": 0, "trial": 0, "training": 0, "any": False}, "errors": [], "chosen_way_held": True,
                     "ways": [{"from_update": 1, "to_update": P.UPDATES, "micro_batch": m, "loop": loop, "why": "chosen"}],
                     "forecasts": [{"after_update": 9, "total_seconds": said}]}}


def run(name, began, seconds, options, r):
    return {"name": name, "options": options, "rc": 0, "code": 0, "ending": None, "stuck": False, "began": 1.7e9 + began, "ended": 1.7e9 + began + seconds, "steady_began": began,
            "steady_ended": began + seconds, "seconds": seconds, "alive_seconds": seconds - 1, "system_kills": [0, 0], "memory_lines": [], "idle_mib": 100, "host_held_peak_bytes": 24 * GiB, "card_peak_mib": 11500, "card_unanswered": 0, "paths": kept(P.UPDATES), "last_line": "receipt: x.json", "receipt": r, "unreadable": []}


def timed(m, loop, s, n=3, status="TIMED"):
    way = {"micro_batch": m, "loop": loop, "updates": n, "paths": kept(n if status == "TIMED" else 0), "loss": "chunked", "optimizer_step_peak_bytes": GiB, "status": status}
    return {**way, "step_seconds": [2 * s] + [s] * (n - 1), "device_peak_bytes": 9 * GiB} if status == "TIMED" else {**way, "error": "CUDA out of memory"}


def screen(host):
    """The registered ways in the host's order: two do not fit, and two rows layer by layer are the fastest."""
    seconds = {(4, "stock"): 90, (2, "stock"): 95, (1, "stock"): 99, (2, "layer_major"): 40, (1, "layer_major"): 60}
    first = [timed(w["micro_batch"], w["loop"], seconds[k]) if (k := (w["micro_batch"], w["loop"])) in seconds else timed(*k, 0, status="DOES_NOT_FIT") for w in P.ways("host", host)]
    return {"group": "host", "setup": dict(SETUP), "loss_in_chunks": True, "load_seconds": 100.0, "first": first, "second": [timed(4, "stock", 90, 6), timed(1, "layer_major", 60, 6), timed(2, "layer_major", 40, 6)]}


def refused(*ways) -> list:
    """The planner's words to each of these ways of the made-up screen, as the box writes them down."""
    return [{"group": "host", "micro_batch": m, "loop": loop, "median_step_seconds": float(t), "why": f"its plan was refused: no to {m} {loop}"} for m, loop, t in ways]


#: the ways that ended on the made-up screen, best first
TIMED = ((2, "layer_major", 40), (1, "layer_major", 60), (4, "stock", 90), (2, "stock", 95), (1, "stock", 99))
REFUSED = {"why": "the planner took none of the 5 ways that were timed; the best one: its plan was refused: no to 2 layer_major", "refused": refused(*TIMED)}


def evidence(host=1):
    final_options = P.options({"micro_batch": 2, "loop": "layer_major", "group": "host"})
    a, f = (1000.0, 7000.0) if host == 1 else (7000.0, 1000.0)
    calls = {k: [{"id": f"api:{i}", "ok": i < n, "text": ""} for i in range(100)] for k, n in (("adapter", 60), ("base", 40))}
    e = {"pins.json": {"run_id": f"lgc4-3060-{host}", "host": host, "card": ["NVIDIA GeForce RTX 3060", "580.95.05", "12288", "10", "4", "16"], "card_bytes": int(11.6 * GiB),
                       "cards": 1, "link": {"link_h2d_gbps": 12.0}, "ram_gib": 60.0, "versions": {**{n: c["version"] for n, c in CANDIDATES.items()}, **P.PACKAGES},
                       "unlike": {c["wheel"]: [] for c in CANDIDATES.values()}, "wheels": {c["wheel"]: c["sha256"] for c in CANDIDATES.values()}, "cannot_plan": "", "rotary_off": ""},
         "fetched.json": {"model": P.MODEL, "revision": P.REVISION, "missing": []},
         "optimizer.json": {"sha256": "f" * 64, "rc": 0, "tests": [f"PASSED test_optimizer_copy.py::test_on_a_card[dtype{i}]" for i in (0, 1)]},
         "first/first_run.json": {"exit": 0, "refusal": None, "gpu": "NVIDIA GeForce RTX 3060, 580.95.05", "torch_index": "cu130", "versions": {}, "seconds_to_trained": 300,
                                  "steps": [{"step": "execute", "exit": 0, "seconds": 60}]},
         "screens/host.json": screen(host),
         "finalist.json": {"group": "host", "micro_batch": 2, "loop": "layer_major", "median_step_seconds": 40.0, "options": final_options, "refused": []},
         "runs/automatic/run.json": run("automatic", a, 5000.0, [], receipt(2, "layer_major")),
         "runs/finalist/run.json": run("finalist", f, 4800.0, final_options, receipt(2, "layer_major")),
         "scores/automatic.json": {"name": "automatic", "held_rows": 64, "held_tokens": 3000, "loss": {"adapter": 0.5, "base": 1.5}},
         "scores/automatic-calls.json": {"name": "automatic", "by_step": BY_STEP, "calls": calls}}
    if host == 2:
        e["first-refused/first_run.json"] = {"exit": 4, "refusal": "no working C compiler: ...", "gpu": "", "steps": [{"step": "plan", "exit": 2, "seconds": 3}]}
    return e


@pytest.fixture
def reduce(monkeypatch, tmp_path):
    monkeypatch.setattr(P, "CANDIDATES", CANDIDATES)
    monkeypatch.setattr(P, "OPTIMIZER_TEST", ("test_optimizer_copy.py", "test_on_a_card", "f" * 64))

    def go(e):
        for name, doc in e.items():
            if doc is not None:
                (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
                (tmp_path / name).write_text(json.dumps(doc))
        return R.reduce(tmp_path)
    return go


def at(e, path, value):
    """``e`` with one value changed; ``path`` is file, then keys. A callable gets the old value."""
    e = copy.deepcopy(e)
    if len(path) == 1:
        e[path[0]] = value
        return e
    d = e[path[0]]
    for k in path[1:-1]:
        d = d[k]
    d[path[-1]] = value(d[path[-1]]) if callable(value) else value
    return e


AUTO, FINAL = "runs/automatic/run.json", "runs/finalist/run.json"


@pytest.mark.parametrize("host", (1, 2))
def test_a_whole_box_reads_and_passes(reduce, host):
    v = reduce(evidence(host))
    assert v["verdict"] == "READ" and {b["verdict"] for b in v["bars"].values()} == {"PASS"}, v
    assert v["bars"]["choice"]["ratio"] == pytest.approx(5000 / 4800) and v["bars"]["forecast"]["error"] == 0
    assert v["tool_calls"] == {"items": 100, "adapter": 60, "base": 40, "by_step": BY_STEP} and v["first_use"]["install"]["verdict"] == "PASS"
    assert ("no compiler" in v["first_use"]) == (host == 2) and len(v["screens"]["host"]["first"]) == 7
    assert not {"screen", "against"} & set(v["bars"]["choice"])


@pytest.mark.parametrize("path,value,bar,verdict", [
    ((AUTO, "receipt", "pace", "forecasts", 0, "total_seconds"), 6001.0, "forecast", "FAIL"),
    ((AUTO, "receipt", "pace", "forecasts", 0, "total_seconds"), 5999.0, "forecast", "PASS"),
    ((AUTO, "receipt", "pace", "forecasts", 0, "total_seconds"), 3999.0, "forecast", "FAIL"),
    ((AUTO, "receipt", "pace", "forecasts"), [], "forecast", "FAIL"),
    ((AUTO, "receipt", "pace", "out_of_memory"), {"probe": 0, "trial": 0, "training": 1, "any": True}, "memory", "FAIL"),
    ((AUTO, "receipt", "pace", "out_of_memory", "trial"), 1, "memory", "FAIL"),
    ((AUTO, "receipt", "pace", "errors"), [{"update": 3, "while": "training", "memory": True}], "memory", "FAIL"),
    ((AUTO, "receipt", "pace", "errors"), [{"update": 3, "while": "trial", "memory": False}], "memory", "PASS"),
    ((AUTO, "receipt", "pace", "out_of_memory"), {}, "memory", "UNRESOLVED"),
    ((AUTO, "receipt", "pace", "out_of_memory"), {"any": False}, "memory", "UNRESOLVED"),
    (("scores/automatic.json", "loss", "adapter"), 1.5, "result", "FAIL"),
    (("scores/automatic.json", "loss"), {}, "result", "UNRESOLVED"),
    (("scores/automatic.json",), None, "result", "UNRESOLVED"),
    ((AUTO, "receipt", "setup", "attn_4bit"), True, "choice", "UNRESOLVED"),
    ((AUTO, "receipt", "setup", "expert_residency"), "device", "choice", "PASS"),
    ((FINAL, "receipt", "setup", "expert_residency"), "device", "choice", "UNRESOLVED"),
    ((FINAL, "receipt", "workload", "loop"), "stock", "choice", "UNRESOLVED"),
    ((FINAL, "receipt", "pace", "ways", 0, "loop"), "stock", "choice", "UNRESOLVED"),
    ((FINAL, "receipt", "pace", "ways", 0, "to_update"), 1, "choice", "UNRESOLVED"),
    ((FINAL, "receipt", "pace", "ways", 0, "from_update"), 2, "choice", "UNRESOLVED"),
    ((FINAL, "receipt", "pace", "ways"), lambda w: w + [{**w[0], "micro_batch": 1, "from_update": 50}], "choice", "UNRESOLVED"),
])
def test_one_thing_wrong_moves_its_own_bar_alone(reduce, path, value, bar, verdict):
    v = reduce(at(evidence(), path, value))
    assert v["bars"][bar]["verdict"] == verdict and {b["verdict"] for n, b in v["bars"].items() if n != bar} == {"PASS"}, v["bars"]
    assert v["verdict"] == ("PART" if verdict == "UNRESOLVED" else "READ")


@pytest.mark.parametrize("path,value,recipe", [
    ((AUTO, "receipt", "data", "token_stream_sha256"), "0" * 64, "FAIL"),
    ((FINAL, "receipt", "data", "position_sha256"), "0" * 64, "FAIL"),
    ((AUTO, "receipt", "correctness", "steps_without_trained_tokens"), 1, "FAIL"),
    ((AUTO, "receipt", "workload", "grad_accum"), 2, "FAIL"),
    ((FINAL,), None, "UNRESOLVED"),
    ((FINAL, "rc"), 124, "UNRESOLVED"),
])
def test_the_choice_has_no_answer_without_two_whole_runs_of_the_frozen_rows(reduce, path, value, recipe):
    v = reduce(at(evidence(), path, value))
    assert (v["bars"]["choice"]["verdict"], v["bars"]["recipe"]["verdict"], v["verdict"]) == ("UNRESOLVED", recipe, "PART"), v["bars"]
    assert {b["verdict"] for n, b in v["bars"].items() if n not in ("choice", "recipe")} == {"PASS"}


def test_a_finalist_with_the_bigger_budget_typed_is_the_same_way(reduce):
    e = at(evidence(), ("finalist.json", "options"), lambda o: o + P.ANYWAY)
    assert reduce(at(e, (FINAL, "options"), lambda o: o + P.ANYWAY))["bars"]["choice"]["verdict"] == "PASS"


@pytest.mark.parametrize("seconds,verdict", ((5279.0, "PASS"), (5281.0, "FAIL")))
def test_the_choice_is_held_to_ten_percent_of_the_whole_run(reduce, seconds, verdict):
    e = at(at(evidence(), (AUTO, "seconds"), seconds), (AUTO, "steady_ended"), 1000.0 + seconds)
    assert reduce(e)["bars"]["choice"]["verdict"] == verdict


@pytest.mark.parametrize("path,value,verdict", [((), None, "PASS"), (("optimizer.json",), None, "UNRESOLVED"), (("optimizer.json", "tests"), ["SKIPPED [2] requires CUDA"], "UNRESOLVED"),
                                                (("optimizer.json", "rc"), 1, "FAIL"), (("optimizer.json", "tests", 1), "FAILED test_optimizer_copy.py::test_on_a_card[dtype1]", "FAIL")])
def test_the_optimizers_own_test_is_reported_and_moves_no_bar(reduce, path, value, verdict):
    v = reduce(at(evidence(), path, value) if path else evidence())
    assert v["optimizer_test"]["verdict"] == verdict and v["verdict"] == "READ" and {b["verdict"] for b in v["bars"].values()} == {"PASS"}


def test_an_automatic_run_that_died_fails_every_bar_and_says_why(reduce):
    v = reduce(at(at(evidence(), (AUTO, "rc"), 1), (AUTO, "receipt"), None))
    assert v["verdict"] == "READ" and {b["verdict"] for b in v["bars"].values()} == {"FAIL"} and "code 1" in v["bars"]["choice"]["why"]


@pytest.mark.parametrize("status", ("ALARM", "SAVE_FAILED"))
def test_a_run_that_kept_its_receipt_and_ended_badly_fails_every_bar_too(reduce, status):
    """Also the memory bar, which its counts alone would pass."""
    v = reduce(at(at(evidence(), (AUTO, "rc"), 1), (AUTO, "receipt", "status"), status))
    assert {b["verdict"] for b in v["bars"].values()} == {"FAIL"} and status in v["bars"]["memory"]["why"] and "cause unknown" in v["bars"]["memory"]["why"], v["bars"]


COUNTED = {"probe": 0, "trial": 0, "training": 1, "any": True}


@pytest.mark.parametrize("rc", (1, 2, -9))
@pytest.mark.parametrize("change,shows", [
    ({}, None), ({"system_kills": [None, None]}, None), ({"system_kills": [3, 3]}, None), ({"system_kills": [None, 4]}, None),
    ({"last_line": "execution failed: [Errno 28] No space left on device"}, None),
    ({"system_kills": [3, 4]}, {"system_kills": 1}),
    ({"memory_lines": ["torch.OutOfMemoryError: CUDA out of memory."]}, {"lines": ["torch.OutOfMemoryError: CUDA out of memory."]}),
    ({"receipt": {"status": "ALARM", "pace": {"out_of_memory": COUNTED, "errors": []}}}, {"counts": {"training": 1, "any": True}}),
    ({"receipt": {"status": "ALARM", "pace": {"errors": [{"memory": False}, {"memory": True}]}}}, {"errors": [{"memory": True}]})])
def test_a_failed_run_is_called_out_of_memory_only_when_something_shows_it(reduce, rc, change, shows):
    e = evidence()
    e[AUTO].update({"rc": rc, "code": rc, "receipt": None, **change})
    m = reduce(e)["bars"]["memory"]
    assert m["verdict"] == "FAIL" and f"code {rc}" in m["why"], m
    if shows:                                                              # the system's count alone names no process, so no more than it says is written
        ran = "the system ended a process of this container for want of memory" if set(shows) == {"system_kills"} else "memory ran out"
        assert m["why"].endswith(f"; {ran}") and m["shown"] == shows, m
    else:
        assert "cause unknown" in m["why"] and "says that memory ran out" in m["why"] and not m["shown"], m


@pytest.mark.parametrize("change", ({"system_kills": [0, 1]}, {"memory_lines": ["Out of memory in update 6 with all rows at once."]}))
def test_a_whole_run_does_not_hide_that_memory_ran_out(reduce, change):
    e = evidence()
    e[AUTO].update(change)
    v = reduce(e)
    assert v["bars"]["memory"]["verdict"] == "FAIL" and v["bars"]["memory"]["shown"] and v["bars"]["choice"]["verdict"] == "PASS", v["bars"]


def test_a_late_run_that_showed_that_memory_ran_out_has_failed_that_bar_and_no_other(reduce, follow):
    """As the tool says it before it goes on with a smaller way; then the run is still there at the limit."""
    e = stopped_second_host(60.0)
    seen = follow(says="step 6/106\nOut of memory in update 7 with all rows at once. It is done again, whole, with 4 row(s) at a time, 2 parts.\nstep 7/106\n")
    assert (seen["rc"], seen["ending"], len(seen["memory_lines"])) == (124, "limit", 1), seen
    for change, says in ((seen, "memory ran out"), ({"system_kills": [0, 1]}, "the system ended a process of this container for want of memory")):
        v = reduce({**e, AUTO: {**e[AUTO], **{k: change[k] for k in ("memory_lines", "system_kills") if k in change}}})
        m = v["bars"].pop("memory")
        assert m["verdict"] == "FAIL" and "seen running after the time limit" in m["why"] and m["why"].endswith(f"; {says}") and m["shown"], m
        assert v["verdict"] == "PART" and {b["verdict"] for b in v["bars"].values()} == {"UNRESOLVED"} and v["automatic"]["code"] == -9, v["bars"]


def test_a_run_that_could_not_be_ended_says_so(reduce):
    e = stopped_second_host(60.0, dying=60.0)
    e[AUTO].update(code=None, stuck=True)
    v = reduce(e)
    assert {b["verdict"] for b in v["bars"].values()} == {"UNRESOLVED"} and "could not be ended" in v["bars"]["memory"]["why"] and v["automatic"]["stuck"], v


# ---- a finalist that may be slower than the best way ------------------------------------------------------------------------
def beside(way, *better, seconds=4800.0, auto=5000.0):
    """The first host, whose planner refused the ``better`` ways, so that ``way`` ran in full."""
    m, loop, t = way
    e, options = evidence(), P.options({"micro_batch": m, "loop": loop, "group": "host"})
    e["finalist.json"].update(micro_batch=m, loop=loop, median_step_seconds=float(t), options=options, refused=refused(*better))
    e[FINAL] = run("finalist", 20000.0, seconds, options, receipt(m, loop))
    e[AUTO] = run("automatic", 1000.0, auto, [], receipt(2, "layer_major", said=auto))
    return e


@pytest.mark.parametrize("better", (1, 3, 4))
def test_beside_a_better_way_that_the_planner_refused_the_choice_can_fail_and_not_pass(reduce, better):
    ways = TIMED[better], *TIMED[:better]
    for auto, verdict in ((10000.0, "FAIL"), (7000.0, "UNRESOLVED")):
        v = reduce(beside(*ways, seconds=7000.0, auto=auto))
        c = v["bars"]["choice"]
        assert c["verdict"] == verdict and c["refused"] == refused(*TIMED[:better]) and "that the planner takes" in c["against"], c
        assert (f"the planner refused {better} faster way" in c.get("why", "")) == (verdict == "UNRESOLVED") and c["ratio"] == pytest.approx(auto / 7000), c
        assert {b["verdict"] for n, b in v["bars"].items() if n != "choice"} == {"PASS"}, v["bars"]


@pytest.mark.parametrize("e", [beside(TIMED[2], TIMED[0]), beside(TIMED[1], TIMED[1]), beside(TIMED[0], TIMED[0]), beside(TIMED[1], (2, "layer_major", 39)),
                               at(beside(TIMED[1], TIMED[0]), ("finalist.json", "refused", 0, "why"), "")])
def test_the_refused_ways_are_the_better_ones_and_none_is_left_out(reduce, e):
    v = reduce(e)
    assert v["verdict"] == "VOID" and "of these screens" in v["why"], v


@pytest.mark.parametrize("seconds,step,verdict", [
    (5874.0, 40.0, "PASS"), (5876.0, 40.0, "UNRESOLVED"), (5700.0, 49.9, "PASS"), (5700.0, 50.1, "UNRESOLVED"), (9000.0, 40.0, "UNRESOLVED")])
def test_a_finalist_that_was_held_back_lets_nothing_pass(reduce, seconds, step, verdict):
    """Its screen says 106 updates of 40 s, 100 s to load, 300 s around them and 60 s for the first two: 4,700 s. Its updates after those two are
    held against theirs too: on a fast card the rest is big enough to hide them."""
    e = at(beside(TIMED[0], seconds=seconds), (FINAL, "receipt", "measured", "step_seconds"), [90.0, 60.0] + [step] * (P.UPDATES - 2))
    c = reduce(e)["bars"]["choice"]
    assert c["verdict"] == verdict and c["ratio"] == pytest.approx(5000 / seconds), c
    f = c["finalist_against_its_screen"]
    assert (f["screen_says_seconds"], f["took_seconds"], f["screen_says_updates_seconds"]) == (4700.0, seconds, 4160.0) and f["times"] == pytest.approx(max(seconds / 4700, step / 40)), f
    assert (f"the finalist took {f['times']:.2f} times" in c.get("why", "")) == (verdict == "UNRESOLVED"), c


def test_the_first_updates_of_a_fast_card_hold_no_finalist_back():
    """2.5 s an update and 50 s more at the start: the same card as in its screen, which does not time its first updates. Slow ones after them count."""
    def times(steps, seconds):
        return P.held_back({"seconds": seconds, "receipt": {"measured": {"step_seconds": steps}}}, {"median_step_seconds": 2.5}, 30.0)["times"]
    for slow in ([52.5, 2.5], [2.5, 52.5], [40.0, 15.0]):
        steps = slow + [2.5] * (P.UPDATES - 2)
        assert times(steps, sum(steps) + 30 + P.AROUND_S) == pytest.approx(1.0) and sum(steps) / (P.UPDATES * 2.5) > 1.18
    assert times([2.5] * 2 + [52.5] * 2 + [2.5] * (P.UPDATES - 4), 500.0) > P.HELD_BACK and times([2.5] * P.UPDATES, 1.26 * (265 + 30 + P.AROUND_S + 60)) > P.HELD_BACK


def test_a_finalist_that_was_held_back_hides_no_failure(reduce):
    """It only helps the automatic run, so one that is still too slow beside it has failed, also when it was seen running after the limit."""
    c = reduce(beside(TIMED[0], seconds=9000.0, auto=10000.0))["bars"]["choice"]
    assert c["verdict"] == "FAIL" and c["finalist_against_its_screen"]["times"] > P.HELD_BACK, c
    e = stopped_second_host(10900.0)
    e[FINAL].update(seconds=6000.0, steady_began=0.0, steady_ended=6000.0)
    c = reduce(e)["bars"]["choice"]
    assert c["verdict"] == "FAIL" and c["finalist_against_its_screen"]["times"] > P.HELD_BACK and c["ratio_at_least"] == pytest.approx(10900 / 6000), c


@pytest.mark.parametrize("stopped", (None, 124))
def test_a_run_that_we_stopped_or_never_started_answers_no_bar(reduce, stopped):
    """Our own time limit says nothing about the candidate: no answer, and no failure."""
    e = evidence()
    e[AUTO] = None if stopped is None else {**e[AUTO], "rc": 124, "receipt": None}
    e["scores/automatic.json"] = None
    v = reduce(e)
    assert v["verdict"] == "PART" and {n: b["verdict"] for n, b in v["bars"].items()} == dict.fromkeys(("choice", "forecast", "recipe", "result", "memory"), "UNRESOLVED"), v["bars"]
    assert ("not started" if stopped is None else "time limit") in v["bars"]["memory"]["why"]


@pytest.mark.parametrize("change,why", [
    (lambda s: s.update(first=s["first"][:4], second=[]), "4 of 7"),
    (lambda s: s.update(second=s["second"][:1]), "1 of 3"),
    (lambda s: s.update(second=s["second"][:2]), "2 of 3"),
])
def test_an_unfinished_screen_can_fail_the_choice_and_never_pass_it(reduce, change, why):
    """The best way of half a screen is not the best way of the screen. One that beats the automatic run by more than the bar is still proof."""
    e = evidence()
    s = e["screens/host.json"]
    change(s)
    way = P.finalists({"host": s})[0]
    e["finalist.json"] = {"group": "host", "micro_batch": way["micro_batch"], "loop": way["loop"], "median_step_seconds": P.median(way), "options": P.options(way), "refused": []}
    for seconds, verdict in ((5000.0, "UNRESOLVED"), (4500.0, "FAIL")):
        e[FINAL] = run("finalist", 7000.0, seconds, P.options(way), receipt(way["micro_batch"], way["loop"]))
        v = reduce(e)
        c = v["bars"]["choice"]
        assert c["verdict"] == verdict and why in c["screen"] and c["ratio"] == pytest.approx(5000 / seconds), v
        assert (why in c.get("why", "")) == (verdict == "UNRESOLVED")
        assert v["bars"]["memory"]["verdict"] == v["bars"]["forecast"]["verdict"] == "PASS"


@pytest.mark.parametrize("second,way,seconds", [
    ([], (2, "layer_major"), 40), ([(4, "stock", 80)], (2, "layer_major"), 40), ([(4, "stock", 30)], (4, "stock"), 30),
    ([(4, "stock", 90), (1, "layer_major", 60), (2, "layer_major", 50)], (2, "layer_major"), 50),
    ([(4, "stock", 90), (1, "layer_major", 60), (2, "layer_major", None)], (1, "layer_major"), 60),
    ([(4, "stock", 120), (1, "layer_major", 110), (2, "layer_major", 105)], (2, "layer_major"), 105)])
def test_the_finalist_is_the_fastest_of_the_best_three_by_the_last_look_each_had(second, way, seconds):
    """The second look starts with the slowest of the three, so a screen that ends in it has not seen the fastest again. One that failed
    there is out. The other ways (stock 2 took 95, stock 1 took 99) come after all three, for a planner that refuses those."""
    s = {**screen(1), "second": [timed(m, loop, t or 0, 6, "TIMED" if t else "FAILED") for m, loop, t in second]}
    got, *rest = P.finalists({"host": s})
    assert (got["micro_batch"], got["loop"], P.median(got), got["group"]) == (*way, seconds, "host")
    assert [(r["micro_batch"], r["loop"]) for r in rest[-2:]] == [(2, "stock"), (1, "stock")] and len(rest) == 4 - sum(t is None for *_, t in second)
    turned = P.finalists({"host": {**s, "first": s["first"][::-1]}})                # the second host's order: the same ways, asked for in the same order
    assert [P.name_of(r) for r in turned] == [P.name_of(r) for r in (got, *rest)]


def test_an_unfinished_screen_without_a_finalist_gives_the_choice_no_answer(reduce):
    e = evidence()
    e["screens/host.json"].update(first=e["screens/host.json"]["first"][:1], second=[])          # its only way did not fit
    e["finalist.json"] = e[FINAL] = None
    assert P.finalists({"host": e["screens/host.json"]}) == []
    for none, says in ((None, "its step left nothing"), ({"why": "no way of the screen ran to its end", "refused": []}, "ran to its end")):
        c = reduce({**e, "no_finalist.json": none})["bars"]["choice"]
        assert c["verdict"] == "UNRESOLVED" and "1 of 7" in c["why"] and "there was no finalist: " in c["why"] and says in c["why"], c


@pytest.mark.parametrize("rc,choice,others", [(0, "UNRESOLVED", "PASS"), (124, "UNRESOLVED", "UNRESOLVED"), (1, "FAIL", "FAIL")])
def test_a_screen_without_a_way_that_plans_is_its_own_outcome_and_no_failure_of_the_choice(reduce, rc, choice, others):
    """The planner refused every way of the screen: nothing to compare with. What the automatic run did stands by itself, and only its own
    end can fail it, here with code 1."""
    e = {**evidence(), "finalist.json": None, FINAL: None, "no_finalist.json": REFUSED}
    if rc:
        e[AUTO] = {**e[AUTO], "rc": rc, "receipt": None}
        e["scores/automatic.json"] = None
    v = reduce(e)
    bars, why = {n: b["verdict"] for n, b in v["bars"].items()}, v["bars"]["choice"]["why"]
    assert v["no_finalist"] == REFUSED and bars["choice"] == choice and bars["memory"] == bars["result"] == others, v
    if rc == 0:
        assert v["verdict"] == "PART" and why == f"there was no finalist: {REFUSED['why']}" and why in v["bars"]["recipe"]["why"]
    else:
        assert why.startswith("the automatic run ") and "ratio" not in str(v["bars"]["choice"])


@pytest.mark.parametrize("change,why", [
    ({"finalist.json": None}, "never written down"), ({FINAL: None}, "a finalist, and a reason for having none"),
    ({FINAL: None, "finalist.json": None, "no_finalist.json": {**REFUSED, "refused": []}}, "was not asked for"),
    ({FINAL: None, "finalist.json": None, "no_finalist.json": {**REFUSED, "refused": refused(*TIMED[:-1])}}, "was not asked for"),
    ({FINAL: None, "finalist.json": None, "no_finalist.json": {**REFUSED, "refused": refused(*TIMED[::-1])}}, "not the best ones of these screens"),
    ({FINAL: None, "finalist.json": None, "no_finalist.json": {**REFUSED, "refused": refused((2, "layer_major", 41), *TIMED[1:])}}, "not the best ones of these screens")])
def test_a_reason_for_having_no_finalist_belongs_to_these_screens(reduce, change, why):
    v = reduce({**evidence(), "no_finalist.json": REFUSED, **change})
    assert v["verdict"] == "VOID" and why in v["why"], v


def stopped_second_host(alive, dying=3.0):
    """Host 2: a whole finalist of 4,800 s, then an automatic run that was last seen alive after ``alive`` and then ended by our limit."""
    e, seconds = evidence(2), alive + dying
    e[AUTO].update(rc=124, code=-9, ending="limit", receipt=None, seconds=seconds, alive_seconds=alive, steady_ended=e[AUTO]["steady_began"] + seconds, planned_setup=dict(e[FINAL]["receipt"]["setup"]))
    e["scores/automatic.json"] = None
    return e


@pytest.mark.parametrize("seconds,verdict", [(10900.0, "FAIL"), (5281.0, "FAIL"), (5279.0, "UNRESOLVED"), (60.0, "UNRESOLVED")])
def test_a_stopped_run_that_was_already_too_slow_fails_the_choice(reduce, seconds, verdict):
    v = reduce(stopped_second_host(seconds))
    c = v["bars"]["choice"]
    assert c["verdict"] == verdict and c["automatic_seconds_so_far"] == seconds and v["verdict"] == "PART", v
    assert "seen running after the time limit" in c["why"] and v["automatic"]["seconds"] == seconds + 3          # the whole time stands apart
    if verdict == "FAIL":
        assert "already too slow" in c["why"] and c["finalist_seconds"] == 4800.0 and c["ratio_at_least"] == pytest.approx(seconds / 4800)
    assert {b["verdict"] for n, b in v["bars"].items() if n != "choice"} == {"UNRESOLVED"}


@pytest.mark.parametrize("path,value", [
    ((FINAL, "rc"), 1), ((FINAL, "receipt", "data", "blocks"), 843), ((FINAL, "receipt", "pace", "ways", 0, "to_update"), 50)])
def test_a_stopped_run_is_too_slow_only_against_a_finalist_that_counts(reduce, path, value):
    v = reduce(at(stopped_second_host(10900.0), path, value))
    assert v["bars"]["choice"]["verdict"] == "UNRESOLVED", v


@pytest.mark.parametrize("setup,says", [({"attn_4bit": True}, "differently stored"), ({"r": 8}, "differently stored"), (None, "no plan")])
def test_a_stopped_run_is_too_slow_only_if_it_learned_on_the_finalists_weights(reduce, setup, says):
    """A run that ends has no answer then either. The plan that the command writes at its start is all that a stopped one leaves."""
    e = stopped_second_host(10900.0)
    e[AUTO]["planned_setup"] = setup and {**e[AUTO]["planned_setup"], **setup}
    c = reduce(e)["bars"]["choice"]
    assert c["verdict"] == "UNRESOLVED" and says in c["why"] and c["automatic_seconds_so_far"] == 10900.0, c


def test_the_time_that_had_passed_on_the_first_host_is_published(reduce):
    e = evidence()
    e[AUTO].update(rc=124, receipt=None)
    e["scores/automatic.json"] = e[FINAL] = None
    c = reduce(e)["bars"]["choice"]
    assert c["verdict"] == "UNRESOLVED" and c["automatic_seconds_so_far"] == 4999.0


@pytest.mark.parametrize("alive", (-1.0, 5004.0, None))
def test_a_run_seen_alive_after_its_end_is_no_evidence(reduce, alive):
    assert "clock" in reduce(at(evidence(), (AUTO, "alive_seconds"), alive))["why"]


@pytest.mark.parametrize("alive", (60.0, 10900.0))
def test_a_run_that_the_system_killed_fails_and_is_not_taken_for_our_stop(reduce, alive):
    """Also when it had taken too long by then: no time and no ratio is read from a run that nobody stopped."""
    e = at(stopped_second_host(alive), (AUTO, "rc"), -9)
    v = reduce(e)
    c = v["bars"]["choice"]
    assert v["verdict"] == "READ" and {b["verdict"] for b in v["bars"].values()} == {"FAIL"} and "code -9" in c["why"], v
    assert "ratio_at_least" not in c and "automatic_seconds_so_far" not in c, c


@pytest.mark.parametrize("look,at_", [("first", 0), ("first", 6), ("second", 0), ("second", 1)])
def test_a_way_that_crashed_was_not_looked_at_and_hides_no_failure(reduce, look, at_):
    """Out of memory is an answer; any other error says nothing about how fast the way is. A way that did run and beat the bar is still proof."""
    e = evidence()
    r = e["screens/host.json"][look][at_]
    e["screens/host.json"][look][at_] = {**timed(r["micro_batch"], r["loop"], 0, n=r["updates"], status="FAILED"), "error": "RuntimeError: x"}
    if look == "first":
        e["screens/host.json"]["second"] = [timed(w["micro_batch"], w["loop"], P.median(w), 6) for w in P.best(e["screens/host.json"]["first"], P.BEST)]
    v = reduce(e)
    c = v["bars"]["choice"]
    assert c["verdict"] == "UNRESOLVED" and "crashed" in c["why"] and c["ratio"] == pytest.approx(5000 / 4800), v
    assert v["bars"]["memory"]["verdict"] == "PASS"
    way = P.finalists({"host": e["screens/host.json"]})[0]
    e["finalist.json"].update({k: way[k] for k in ("micro_batch", "loop")}, median_step_seconds=P.median(way), options=P.options(way))
    e[AUTO] = run("automatic", 1000.0, 9600.0, [], receipt(2, "layer_major"))
    e[FINAL] = run("finalist", 11000.0, 4800.0, P.options(way), receipt(way["micro_batch"], way["loop"]))
    c = reduce(e)["bars"]["choice"]
    assert c["verdict"] == "FAIL" and c["ratio"] == 2.0 and "crashed" in c["screen"] and "not of the whole screen" in c["against"], c


def test_a_crashed_way_does_not_excuse_a_stopped_run_that_was_too_slow(reduce):
    crash = {**timed(4, "stock", 0, 6, status="FAILED"), "error": "RuntimeError: x"}
    c = reduce(at(stopped_second_host(10900.0), ("screens/host.json", "second", 0), crash))["bars"]["choice"]
    assert c["verdict"] == "FAIL" and "crashed" in c["screen"], c


def test_the_clock_and_the_heat_of_both_runs_stand_beside_the_choice(reduce, tmp_path):
    for name, mhz, heat in (("automatic", 900, 84), ("finalist", 1800, 61)):
        (tmp_path / "runs" / name).mkdir(parents=True)
        (tmp_path / "runs" / name / "card.txt").write_text(f"0 5 210 30 20.0 0\n1 9000 {mhz} {heat} 160.0 99\n2 9000 {mhz} {heat - 1} 160.0 98\n")
    v = reduce(at(evidence(), (FINAL, "alive_seconds"), 10.0))
    card = v["bars"]["choice"]["card"]
    assert [(card[n]["clock_mhz"], card[n]["hottest_c"], card[n]["busy_samples"]) for n in ("automatic", "finalist")] == [(900, 84, 2), (1800, 61, 2)]


def used(tmp_path, name, *mib):
    (tmp_path / "runs" / name).mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs" / name / "card.txt").write_text("".join(f"{i} {m} 1800 60 150.0 100\n" for i, m in enumerate(mib)))


@pytest.mark.parametrize("who,seconds,choice,forecast", (
    (("automatic",), 5760.0, "UNRESOLVED", "UNRESOLVED"), (("automatic",), 5040.0, "PASS", "UNRESOLVED"), (("finalist",), 5760.0, "FAIL", "PASS"), (("finalist",), 5040.0, "UNRESOLVED", "PASS"),
    (("automatic", "finalist"), 5760.0, "UNRESOLVED", "UNRESOLVED"), (("automatic", "finalist"), 5040.0, "UNRESOLVED", "UNRESOLVED"), ((), 5760.0, "FAIL", "PASS")))
def test_another_program_on_the_card_can_only_have_slowed_a_run(reduce, tmp_path, who, seconds, choice, forecast):
    """100 MiB were in use before each run, and the run's own process held 9,000 at most."""
    e = at(at(evidence(), (AUTO, "seconds"), seconds), (AUTO, "steady_ended"), 1000.0 + seconds)
    for path, name in ((AUTO, "automatic"), (FINAL, "finalist")):
        e = at(e, (path, "receipt", "measured", "driver_process_peak_bytes"), 9000 << 20)
        used(tmp_path, name, *([9100] * 50 + [9100 + (P.SHARED_MIB + 1) * (name in who)] * (P.SHARED_LOOKS + 1)))
    v = reduce(e)
    assert (v["bars"]["choice"]["verdict"], v["bars"]["forecast"]["verdict"]) == (choice, forecast), v["bars"]
    assert {b["verdict"] for n, b in v["bars"].items() if n not in ("choice", "forecast")} == {"PASS"} and v["bars"]["choice"]["ratio"] == seconds / 4800
    assert {n: c["another_program"] for n, c in v["bars"]["choice"]["card"].items()} == {n: {"looks": P.SHARED_LOOKS + 1, "of": 61, "most_mib": P.SHARED_MIB + 1} if n in who else {} for n in ("automatic", "finalist")}


@pytest.mark.parametrize("own,more,looks", ((9000, P.SHARED_MIB, 50), (9000, 900, P.SHARED_LOOKS), (None, 900, 50)))
def test_a_little_more_a_few_looks_or_no_figure_of_its_own_is_no_other_program(reduce, tmp_path, own, more, looks):
    e = at(at(evidence(), (AUTO, "seconds"), 5760.0), (AUTO, "steady_ended"), 6760.0)
    e = at(e, (AUTO, "receipt", "measured", "driver_process_peak_bytes"), own and own << 20)
    used(tmp_path, "automatic", *[9100 + more] * looks)
    v = reduce(e)
    assert v["bars"]["choice"]["verdict"] == "FAIL" and v["bars"]["choice"]["card"]["automatic"]["another_program"] == {}, v["bars"]["choice"]


def test_a_32_gb_card_whose_on_card_ways_crashed_gives_the_choice_no_answer():
    crashed = {"first": [timed(m, loop, 0, status="FAILED") for m, loop in P.GROUPS["card"][1]], "second": []}
    assert "crashed" in P.unfinished({"host": screen(1), "card": crashed}, P.CARDS["5090"][3])


def test_the_tool_calls_are_answered_in_pairs_and_stop_before_the_time_does(monkeypatch, tmp_path):
    """Both sides have the same items at every moment that is written down, and no pair starts that would not fit."""
    import argparse

    import lgc_box as B

    now, used, items = [0.0], [], [{"id": f"api:{i}"} for i in range(100)]
    monkeypatch.setattr(B.time, "time", lambda: now[0])
    monkeypatch.setattr(B, "reload", lambda a: ("model", "tok", used.append))
    monkeypatch.setattr(lgc_rows, "items", lambda raw, ids: {"scored": items})

    def answers(torch, model, tok, part):
        now[0] += 400
        return [{"id": it["id"], "ok": True, "text": ""} for it in part]
    monkeypatch.setattr(B, "answers", answers)
    monkeypatch.setattr(B, "questions", lambda tok, part: [it["id"] for it in part])
    monkeypatch.setattr(B, "by_step", lambda torch, model, ids: next(r for r in BY_STEP if r["id"] == ids))
    B.calls(argparse.Namespace(name="automatic", work=tmp_path, out=tmp_path, seconds=2500.0, batch=25))
    doc = json.loads((tmp_path / "scores" / "automatic-calls.json").read_text())
    got = doc["calls"]
    assert doc["by_step"] == BY_STEP and "not_counted" not in doc
    assert used == ["adapter", "base"] * 3 and now[0] == 2400 and [x["id"] for x in got["adapter"]] == [x["id"] for x in got["base"]] and len(got["base"]) == 75


def off_by(*shares):
    return [{**r, "worst_difference": 25.0 * x} for r, x in zip(BY_STEP, shares, strict=True)]


@pytest.mark.parametrize("path,value,why", [
    ((3, "held", 3), [0], "a layer did not have every earlier token"),
    ((3, "held", 3), [0, 498], "a layer did not have every earlier token"),
    ((3, "held", 7), [502, 503], "a layer did not have every earlier token"),
    ((0, "held"), [], "a layer did not have every earlier token"),
    ((2, "layers"), 1, "a layer did not have every earlier token"),
    ((4, "worst_difference"), float("nan"), "gives no numbers"),
    ((1, "largest"), 0.0, "gives no numbers"),
    ((), off_by(0.01, 0.01, 0.2, 0.25, 0.3), "off by 0.20 of the largest value"),
    ((), off_by(*[0.249] * 5), "off by 0.25 of the largest value"),
    ((), BY_STEP[:4], "4 of 5 questions"),
    ((), [], "0 of 5 questions"),
    ((), None, "0 of 5 questions"),
])
def test_answers_that_were_not_written_as_the_model_reads_are_not_counted(reduce, path, value, why):
    v = reduce(at(evidence(), ("scores/automatic-calls.json", "by_step", *path), value))
    assert v["verdict"] == "READ" and v["tool_calls"]["items"] == 0 and why in v["tool_calls"]["not_counted"] and "adapter" not in v["tool_calls"], v["tool_calls"]


def test_one_question_that_is_far_off_does_not_take_the_count(reduce):
    """In bf16 a sound model is not exact, and one question of it can be off by more than most."""
    v = reduce(at(evidence(), ("scores/automatic-calls.json", "by_step"), off_by(0.0, 0.9, 0.199, 0.5, 0.1)))
    assert v["tool_calls"]["items"] == 100 and "not_counted" not in v["tool_calls"], v["tool_calls"]


@pytest.mark.parametrize("ends", (0, 3, None))
def test_where_no_answer_would_count_none_is_written(monkeypatch, reduce, tmp_path, ends):
    """The comparison ends with an error, at once or at the fourth question, or shows a fault. What it did read stays in the evidence."""
    import argparse

    import lgc_box as B

    e, faulty = evidence(), off_by(*[0.3] * 5)

    def by_step(torch, model, ids):
        if ids == f"api:{ends}":
            raise RuntimeError("no such cache")
        return next(r for r in faulty if r["id"] == ids)

    def answers(*a):
        raise AssertionError("an answer that would not count")
    monkeypatch.setattr(B, "reload", lambda a: ("model", "tok", lambda which: None))
    monkeypatch.setattr(lgc_rows, "items", lambda raw, ids: {"scored": [{"id": f"api:{i}"} for i in range(50)]})
    monkeypatch.setattr(B, "answers", answers)
    monkeypatch.setattr(B, "questions", lambda tok, part: [it["id"] for it in part])
    monkeypatch.setattr(B, "by_step", by_step)
    assert B.calls(argparse.Namespace(name="automatic", work=tmp_path, out=tmp_path, seconds=2500.0, batch=25)) == 0
    made = json.loads((tmp_path / "scores" / "automatic-calls.json").read_text())
    assert made["calls"] == {"adapter": [], "base": []} and made["by_step"] == faulty[:ends]
    v, why = reduce({**e, "scores/automatic-calls.json": made}), "off by 0.30 of the largest value" if ends is None else "RuntimeError: no such cache"
    assert v["verdict"] == "READ" and v["tool_calls"]["items"] == 0 and why in v["tool_calls"]["not_counted"] and v["tool_calls"]["by_step"] == faulty[:ends], v["tool_calls"]


@pytest.mark.parametrize("lost", [(), (0, 1), (1,)])
def test_a_model_that_loses_the_earlier_tokens_is_seen(monkeypatch, lost):
    """On a real Qwen3-MoE, tiny; the lost ones as experts4bit-qlora's fused attention lost them when transformers renamed what holds them."""
    torch, tr = pytest.importorskip("torch"), pytest.importorskip("transformers")
    from transformers.models.qwen3_moe import modeling_qwen3_moe as M

    import lgc_box as B

    monkeypatch.setattr(B, "DEVICE", "cpu")
    monkeypatch.setattr(P, "LAYERS", 2)
    torch.manual_seed(0)
    model = tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, num_experts=4, num_experts_per_tok=2, max_position_embeddings=64)).eval().float()
    if lost:
        real = M.Qwen3MoeAttention.forward
        monkeypatch.setattr(M.Qwen3MoeAttention, "forward", lambda self, *a, **k: real(
            self, *a, **{**k, **{n: None for n in ("cache", "past_key_values") if n in k and self.layer_idx in lost}}))
    s = B.by_step(torch, model, list(range(1, 21)))
    assert s["tokens"] == 20 and s["layers"] == 2 and len(s["held"]) == 8 and (s["held"] == [[n] for n in range(12, 20)]) is not bool(lost)
    assert lost != (1,) or s["held"] == [[0, n] for n in range(12, 20)]                # the first layer alone would have looked sound
    got = R.calls({"by_step": [s] * 5, "calls": {k: [{"id": "api:1", "ok": True}] for k in ("adapter", "base")}})
    assert ("a layer did not have" in got["not_counted"]) if lost else got["items"] == 1, got


class Process:
    """A run on a made-up clock. It ends by itself at ``ends`` with ``code``. Killed before that, it is gone ``dying`` seconds later; the kill
    itself comes ``late`` seconds after it was decided."""
    pid, now, ends, code, dying, late, says = 0, 0.0, 1e9, 0, 0.0, 0.0, ""

    def __init__(self, command, stdout=None, **how):
        self.rc, self.killed = None, False
        stdout.write(self.says)

    def poll(self):
        if self.rc is None and not self.killed and Process.now >= self.ends:
            self.rc = self.code
        return self.rc

    def kill(self):
        Process.now += self.late
        self.killed = self.poll() is None

    def wait(self, timeout=None):
        if self.poll() is not None:
            return self.rc
        if self.killed and self.dying <= (timeout or 1e9):
            Process.now, self.rc = Process.now + self.dying, -9
        elif self.killed:                                                  # it cannot be killed, or not within this time
            Process.now += timeout
            raise subprocess.TimeoutExpired("run", timeout)
        elif self.ends <= Process.now + timeout:
            Process.now, self.rc = self.ends, self.code
        else:
            Process.now += timeout
            raise subprocess.TimeoutExpired("run", timeout)
        return self.rc


@pytest.fixture
def follow(monkeypatch, tmp_path):
    """``sample``: seconds that a look at the card takes. None: the kit's own look, at a card whose questions are ``Question``."""
    import lgc_box as B

    def start(command, **how):
        return Question() if command[:1] == ["nvidia-smi"] else Process(command, **how)

    def go(limit=100.0, sample=0.1, stop=lambda: False, set_back=0.0, **run):
        for k, v in {"now": 0.0, **run}.items():
            monkeypatch.setattr(Process, k, v)

        def wait(seconds):
            Process.now += seconds

        def smi(query):
            Process.now += sample
            return ["100", "1000", "50", "100.0", "99"]
        if sample is not None:
            monkeypatch.setattr(B, "smi", smi)
        monkeypatch.setattr(B, "subprocess", types.SimpleNamespace(Popen=start, STDOUT=-2, PIPE=-1, DEVNULL=-3, TimeoutExpired=subprocess.TimeoutExpired))
        monkeypatch.setattr(B, "time", types.SimpleNamespace(time=lambda: 1e6 + Process.now - (set_back if Process.now > 50 else 0), monotonic=lambda: Process.now, sleep=wait))
        return B.follow([], tmp_path / "run", limit, stop)
    return go


class Question:
    """nvidia-smi as it is when the driver hangs: no answer, and no kill ends it before ``gone``. Whoever waits for it, waits for ever."""
    asked, gone = 0, 1e9

    def __init__(self):
        Question.asked, self.returncode = Question.asked + 1, None

    def communicate(self, timeout=None):
        assert timeout == 10, "asked without a limit"
        Process.now += timeout
        raise subprocess.TimeoutExpired("nvidia-smi", timeout)

    def kill(self):
        pass

    def poll(self):
        self.returncode = -9 if Process.now >= self.gone else None
        return self.returncode

    def wait(self, timeout=None):
        raise AssertionError("waited for it")


@pytest.mark.parametrize("gone", (1e9, 50.0))
def test_a_card_that_no_longer_answers_does_not_hold_the_box(follow, monkeypatch, gone):
    """The question that hangs costs its 10 s once: nobody waits for it, and nobody asks again before it is gone. The limit holds all the same."""
    import lgc_box as B

    monkeypatch.setattr(B, "HANGING", [])
    monkeypatch.setattr(Question, "asked", 0)
    monkeypatch.setattr(Question, "gone", gone)
    monkeypatch.setattr(B, "DEVICE", "cuda")
    got = follow(limit=200.0, sample=None)
    assert (got["rc"], got["ending"]) == (124, "limit") and 200 < got["alive_seconds"] < 212 and got["idle_mib"] is None and got["card_peak_mib"] == 0, got
    assert (Question.asked == 1 and got["card_unanswered"] >= 200) if gone > 1000 else 15 < Question.asked < 25, (Question.asked, got)


def test_the_limit_is_looked_at_before_the_card(follow):
    """A look that takes 10 s, and one more after the limit would be 10 s that the steps after this run need."""
    got = follow(sample=10.0, limit=100.0)
    assert got["alive_seconds"] < 112 and got["seconds"] == got["alive_seconds"], got


@pytest.mark.parametrize("code", (0, 1, -9))
def test_a_run_that_ends_by_itself_while_the_card_is_read_was_not_stopped(follow, code):
    """The look at the card takes 10 s and the limit passes in it. The run was over before anyone could stop it; -9 is then the system's."""
    got = follow(sample=10.0, ends=115.0, code=code)                       # it begins at 10, after a first look at the idle card
    assert got["rc"] == code and got["seconds"] > 100 > got["alive_seconds"] > 0, got


def test_a_run_that_ends_between_the_look_and_the_kill_was_not_stopped(follow):
    got = follow(ends=101.5, late=5.0)
    assert got["rc"] == got["code"] == 0 and got["ending"] == "limit" and got["alive_seconds"] <= 101.5, got


def test_a_run_that_the_system_kills_between_the_look_and_our_kill_is_late_and_nobody_is_blamed(follow):
    """Its code is the one our kill leaves. What is known: it was seen running after the limit, an end was attempted, and this is what it left."""
    got = follow(ends=101.5, late=5.0, code=-9)
    assert (got["rc"], got["code"], got["ending"], got["stuck"]) == (124, -9, "limit", False) and 100 < got["alive_seconds"] <= 101.5, got


@pytest.mark.parametrize("stop,rc,ending", ((False, 124, "limit"), (True, None, "asked")))
def test_a_process_that_cannot_be_killed_is_left_behind_and_named(follow, tmp_path, stop, rc, ending):
    got = follow(dying=1e6, stop=lambda: stop)
    assert (got["rc"], got["code"], got["ending"], got["stuck"]) == (rc, None, ending, True) and got["seconds"] < 165, got
    assert json.loads((tmp_path / "run" / "stuck.json").read_text()) == {"pid": 0, "waited_seconds": P.DIES_WITHIN_S}


def test_a_run_that_ends_leaves_no_word_of_being_stuck(follow, tmp_path):
    assert follow(dying=59.0)["stuck"] is False and not (tmp_path / "run" / "stuck.json").exists()


def test_the_follower_writes_down_what_shows_that_memory_ran_out(follow, monkeypatch):
    import lgc_box as B

    counts = iter((2, 3))
    monkeypatch.setattr(B, "system_kills", lambda: next(counts))
    got = follow(ends=5.0, code=-9, says="step 1/106\nCUDA out of memory. Tried to allocate 2.00 GiB\nstep 2/106\n")
    assert got["system_kills"] == [2, 3] and got["memory_lines"] == ["CUDA out of memory. Tried to allocate 2.00 GiB"] and got["last_line"] == "step 2/106", got


@pytest.mark.parametrize("line,says", [
    ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB.", True), ("RuntimeError: CUBLAS_STATUS_ALLOC_FAILED", True), ("MemoryError", True),
    ("Out of memory in update 6 with all rows at once. It is done again, whole, with 4 row(s) at a time, 2 parts.", True),
    ("execution failed: out of memory inside the optimizer step of update 7: some weights have changed", True), ("OSError: [Errno 12] Cannot allocate memory", True),
    ("RuntimeError: [enforce fail at alloc_cpu.cpp] DefaultCPUAllocator: can't allocate memory: you tried to allocate 8 bytes", True),
    ("A feasible plan is an estimate, not a guarantee against out-of-memory errors.", False), ("pinned memory: 16.3 GB", False), ("Killed", False),
    ("  host memory   23.25 GiB needed, 40.00 GiB free", False), ("execution failed: [Errno 28] No space left on device", False)])
def test_what_counts_as_an_error_that_says_so(line, says):
    assert bool(P.OUT_OF_MEMORY.search(line)) == says


def test_the_time_a_stopped_run_needs_to_die_is_not_time_it_ran(follow):
    got = follow(dying=30.0)
    assert got["rc"] == 124 and 100 < got["alive_seconds"] < 102 and got["seconds"] >= got["alive_seconds"] + 30, got
    assert got["ended"] - got["began"] == pytest.approx(got["seconds"])


def test_a_clock_set_back_during_a_run_does_not_shorten_it(follow):
    got, set_back = follow(ends=80.0), follow(ends=80.0, set_back=3600.0)
    assert set_back["seconds"] == got["seconds"] == set_back["steady_ended"] - set_back["steady_began"] > 79 and set_back["ended"] < set_back["began"], set_back


def test_a_run_that_we_kill_between_two_saves_is_told_from_one_that_was_over(follow):
    assert follow(stop=lambda: True)["rc"] == -9
    assert follow(stop=lambda: True, sample=10.0, ends=5.0)["rc"] == 0


def test_a_file_that_cannot_be_read_counts_as_missing_and_is_named(tmp_path):
    """The package writes its receipt in place, so a run that dies then leaves half of one."""
    import lgc_box as B

    out, folder = tmp_path / "out", tmp_path / "run"
    out.mkdir()
    (folder / "id").mkdir(parents=True)
    (folder / "id.json").write_text('{"status": "OK", "setup"')
    (folder / "id" / "plan.json").write_text("")
    (out / "paths.json").write_bytes(b"\xff")
    doc = B.record(out, folder, name="automatic", rc=1, stuck=False, seconds=60.0, host_held_peak_bytes=0, card_peak_mib=0)
    assert json.loads((out / "run.json").read_text()) == doc and doc["unreadable"] == ["receipt.json", "plan.json", "paths.json"]
    assert doc["receipt"] is doc["planned_setup"] is doc["paths"] is None and "receipt.json" in R.ended(doc)
    (folder / "id.json").write_text('{"status": "OK"}')
    (folder / "id" / "plan.json").write_text(json.dumps({"plan": {"selected": {"setup": SETUP}}}))
    (out / "paths.json").unlink()
    doc = B.record(out, folder, name="automatic", rc=1, stuck=False, seconds=60.0, host_held_peak_bytes=0, card_peak_mib=0)
    assert doc["unreadable"] == [] and doc["receipt"] == {"status": "OK"} and doc["planned_setup"] == SETUP and "cannot be read" not in R.ended(doc)


def test_a_screen_that_dies_while_it_writes_leaves_what_it_had(monkeypatch, tmp_path):
    import lgc_box as B

    B.write(tmp_path / "host.json", {"first": [1]})
    whole = Path.write_text
    monkeypatch.setattr(Path, "write_text", lambda self, text: (whole(self, text[:9]), 1 / 0))
    with pytest.raises(ZeroDivisionError):
        B.write(tmp_path / "host.json", {"first": [1, 2]})
    assert B.read(tmp_path / "host.json") == {"first": [1]}
    names = []
    monkeypatch.setattr(Path, "write_text", lambda self, text: (names.append(self.name), whole(self, text)))
    B.write(tmp_path / "host.json", {"first": [1, 2]})
    assert B.read(tmp_path / "host.json") == {"first": [1, 2]} and names and "host.json" not in names      # only a whole file gets the name


@pytest.mark.parametrize("change,says", [
    (lambda s: None, None), (lambda s: s["second"].__setitem__(0, timed(4, "stock", 0, 6, status="FAILED")), "crashed"),
    (lambda s: s.update(first=s["first"][:5], second=[]), "5 of 7"), (lambda s: s.update(first=s["first"][:1], second=[]), 29)])
def test_the_best_way_timed_runs_in_full_also_after_a_crash(monkeypatch, tmp_path, change, says):
    import argparse

    import lgc_box as B

    s = screen(1)
    change(s)
    B.write(tmp_path / "screens" / "host.json", s)
    monkeypatch.setattr(B, "planned", lambda args, rows, options, name: ({"selected": {"setup": SETUP}}, options))
    code = B.finalist(argparse.Namespace(run_id="lgc4-3060-1", out=tmp_path, work=tmp_path))
    if says == 29:
        assert code == 29 and not (tmp_path / "finalist.json").exists()
        assert B.read(tmp_path / "no_finalist.json") == {"why": "no way of the screen ran to its end", "refused": []}
        return
    assert not (tmp_path / "no_finalist.json").exists()
    doc, best_ = B.read(tmp_path / "finalist.json"), P.finalists({"host": s})[0]
    assert code == 0 and doc["refused"] == [] and (doc["micro_batch"], doc["loop"]) == (best_["micro_batch"], best_["loop"]) == ((4, "stock") if says == "5 of 7" else (2, "layer_major"))
    assert says in doc["screen"] if says else doc["screen"] == ""


@pytest.mark.parametrize("left,says", [
    (None, "its plan was refused: invalid plan: --loop layer-major cannot run here: no price"),
    ({"status": "infeasible", "refusal": "needs 90 GiB of host memory"}, "its plan was refused: needs 90 GiB of host memory"),
    ({"status": "feasible", "selected": {"setup": {**SETUP, "attn_4bit": True}}}, "its plan has another setup than its screen")])
def test_a_finalist_without_its_plan_says_why_in_the_planners_words(monkeypatch, tmp_path, capsys, left, says):
    import argparse

    import lgc_box as B

    def planner(command, stdout, stderr):
        stdout.write("reading the rows\ninvalid plan: --loop layer-major cannot run here: no price\n\n")
        if left:
            Path(command[command.index("--out") + 1]).write_text(json.dumps(left))

    B.write(tmp_path / "screens" / "host.json", screen(1))
    B.write(tmp_path / "plans" / "finalist-1.json", {"status": "feasible", "selected": {"setup": SETUP}})      # of another try: no answer to this one
    (tmp_path / "logs").mkdir()
    monkeypatch.setattr(B.subprocess, "run", planner)
    assert B.finalist(argparse.Namespace(run_id="lgc4-3060-1", out=tmp_path, work=tmp_path)) == 29 and not (tmp_path / "finalist.json").exists()
    none = B.read(tmp_path / "no_finalist.json")
    assert [(r["micro_batch"], r["loop"], r["median_step_seconds"]) for r in none["refused"]] == list(TIMED) and all(r["why"].startswith(says) for r in none["refused"]), none
    assert none["why"].startswith(f"the planner took none of the 5 ways that were timed; the best one: {says}"), none
    assert capsys.readouterr().out.strip().endswith(none["why"])              # the line that the box's summary shows


@pytest.mark.parametrize("better", (1, 3, 4))
def test_the_next_best_way_that_plans_is_the_finalist_and_the_better_ones_are_written_down(monkeypatch, tmp_path, capsys, better):
    import argparse

    import lgc_box as B

    asked = []

    def planned(args, rows, options, name):
        asked.append((options, name))
        if len(asked) <= better:
            raise B.NoPlan(f"no to number {len(asked)}")
        return {"selected": {"setup": SETUP}}, options + P.ANYWAY

    B.write(tmp_path / "screens" / "host.json", screen(1))
    monkeypatch.setattr(B, "planned", planned)
    args = argparse.Namespace(run_id="lgc4-3060-1", out=tmp_path, work=tmp_path)
    B.needs(args)
    assert B.finalist(args) == 0 and not (tmp_path / "no_finalist.json").exists()
    doc = B.read(tmp_path / "finalist.json")
    names = [P.options({"group": "host", "micro_batch": m, "loop": loop}) for m, loop, _ in TIMED]
    assert [o for o, _ in asked] == names[:better + 1] and len({n for _, n in asked}) == better + 1
    assert (doc["micro_batch"], doc["loop"], doc["median_step_seconds"], doc["options"]) == (*TIMED[better], names[better] + P.ANYWAY)
    assert [(r["micro_batch"], r["loop"], r["median_step_seconds"], r["why"]) for r in doc["refused"]] == [
        (*w, f"its plan was refused: no to number {i}") for i, w in enumerate(TIMED[:better], 1)]
    B.needs(args)                                                           # a full run is then given the time of the way that can run
    before, *_, after = capsys.readouterr().out.split()
    assert [int(before), int(after)] == [round(P.UPDATES * t * P.CHOICE_AT_MOST + 100 + P.AROUND_S) for t in (40, TIMED[better][2])]


def test_a_32_gb_card_without_its_second_screen_gives_the_choice_no_answer():
    s, card = {"host": screen(1)}, P.CARDS["5090"][3]
    assert "card" in P.unfinished(s, card) and P.unfinished(s, P.CARDS["3060"][3]) == ""
    nothing_fits = {"first": [timed(m, loop, 0, status="DOES_NOT_FIT") for m, loop in P.GROUPS["card"][1]], "second": []}
    assert P.unfinished({**s, "card": nothing_fits}, card) == ""                       # ways that do not fit were looked at


def test_an_automatic_run_that_died_by_itself_fails_the_choice_whatever_the_screen(reduce):
    e = evidence()
    e[AUTO].update(rc=1, receipt=None)
    e["screens/host.json"]["second"], e["finalist.json"], e[FINAL] = [], None, None
    assert reduce(e)["bars"]["choice"]["verdict"] == "FAIL"


@pytest.mark.parametrize("change,code,says", [
    ({}, 0, ""), ({"cannot_plan": "this experts4bit-qlora cannot price a layer-major step"}, 9, "cannot plan a way of the screen: this experts4bit-qlora cannot price"),
    ({"versions": {"pytest": "0.0.1"}}, 9, "other versions than"), ({"candidates": {"x": {"wheel": "x-1.whl", "sha256": "0" * 64}}}, 9, ""),
    ({"rotary": 0}, 9, "trains without the fused rotary: experts4bit-qlora finds no rotary to replace in transformers.models.qwen3_moe.modeling_qwen3_moe"),
    ({"unlike": ["x/a.py"]}, 9, ""), ({"card": ["NVIDIA GeForce RTX 4090", "580.95.05", "12288", "100", "4", "16"]}, 12, ""),
    ({"card": ["NVIDIA GeForce RTX 3060", "580.95.05", "8192", "100", "4", "16"]}, 12, ""),
    ({"card": ["NVIDIA GeForce RTX 3060", "580.95.05", "12288", "2000", "4", "16"]}, 18, ""), ({"ram": 30.0}, 18, ""), ({"link": 1.0}, 18, ""), ({"cards": 2}, 12, "")])
def test_the_install_the_card_and_the_host_are_checked_before_the_model_is_fetched(monkeypatch, tmp_path, capsys, change, code, says):
    """The box's own step, with stand-ins for the card and the packages; each code is one that its script refuses the box by."""
    import argparse
    from importlib.metadata import version

    import lgc_box as B

    card = change.get("card", ["NVIDIA GeForce RTX 3060", "580.95.05", "12288", "100", "4", "16"])
    torch = types.ModuleType("torch")
    torch.zeros = lambda *a, **k: None
    torch.cuda = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: change.get("cards", 1),
                                       get_device_properties=lambda i: types.SimpleNamespace(total_memory=int(card[2]) << 20))
    train, planner = types.ModuleType("loggetta.backends.experts4bit_train"), types.ModuleType("loggetta.backends.experts4bit")
    train.link_h2d, planner.layer_major_refusal = (lambda: {"link_h2d_gbps": change.get("link", 12.0)}), lambda model: change.get("cannot_plan")
    family, rope, asked = "transformers.models.qwen3_moe.modeling_qwen3_moe", types.ModuleType("experts4bit_qlora.engines.rope_train"), []
    rope.enable_fused_rope = lambda model: asked.extend(type(m).__module__ for m in model.modules() if type(m).__name__.endswith("Attention")) or change.get("rotary", 1)
    monkeypatch.setitem(sys.modules, family, types.ModuleType(family))
    monkeypatch.setitem(sys.modules, rope.__name__, rope)
    for name, module in (("torch", torch), ("loggetta", types.ModuleType("loggetta")), ("loggetta.backends", types.ModuleType("loggetta.backends")), (train.__name__, train), (planner.__name__, planner)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(P, "PACKAGES", change.get("versions", {"pytest": version("pytest")}))
    monkeypatch.setattr(P, "CANDIDATES", change.get("candidates", {}))
    monkeypatch.setattr(B, "smi", lambda query: card)
    monkeypatch.setattr(B, "ram_gib", lambda: change.get("ram", 60.0))
    if "unlike" in change:
        (tmp_path / "wheels").mkdir()
        (tmp_path / "wheels" / "x-1.whl").write_bytes(b"")
        monkeypatch.setattr(P, "CANDIDATES", {"x": {"wheel": "x-1.whl", "sha256": hashlib.sha256(b"").hexdigest()}})
        monkeypatch.setattr(B, "unlike_wheel", lambda wheel: change["unlike"])
    assert B.pins(argparse.Namespace(run_id="lgc4-3060-1", out=tmp_path)) == code and says in capsys.readouterr().out
    doc = json.loads((tmp_path / "pins.json").read_text())
    assert doc["cannot_plan"] == change.get("cannot_plan", "") and bool(doc["rotary_off"]) == ("rotary" in change) and asked == [family]


@pytest.mark.parametrize("groups,files,count", [
    ("0::/", {"memory.events": 2, "memory/memory.oom_control": 4}, 2), ("0::/docker/a", {"memory.events": 4}, 4), ("0::/", {}, None),
    ("0::/pods/a", {"pods/a/memory.events": 3}, 3), ("0::/pods/a", {"pods/a/memory.events": 3, "memory.events": 9}, 3),
    ("5:cpu:/docker/a\n4:memory:/docker/a", {"memory/memory.oom_control": 5}, 5),
    ("4:memory:/docker/a\n0::/", {"memory/memory.oom_control": 0, "memory/docker/a/memory.oom_control": 6}, 6),
    ("4:hugetlb,memory:/a", {"memory/memory.oom_control": 0, "memory/a/memory.oom_control": 7}, 7),
    ("4:memory:/a", {"memory/memory.oom_control": None}, None), (None, {"memory.events": 0}, 0), (None, {}, None)])
def test_the_systems_count_is_that_of_the_boxs_own_group(tmp_path, groups, files, count):
    """The newer and the older form, a container that sees its own group alone and one that sees the host's whole tree, and a host without a count."""
    import lgc_box as B

    (tmp_path / "proc" / "self").mkdir(parents=True)
    if groups is not None:
        (tmp_path / "proc" / "self" / "cgroup").write_text(groups + "\n")
    for name, n in files.items():
        (f := tmp_path / "sys" / "fs" / "cgroup" / name).parent.mkdir(parents=True, exist_ok=True)
        f.write_text("oom_kill_disable 0\nunder_oom 0\n" + (f"oom 1\noom_kill {n}\noom_group_kill 8\n" if n is not None else ""))
    assert B.system_kills(tmp_path) == count


NOT_COUNTED = "not counted: no training forward reached the chunked-loss patch"


def by_size(e):
    """The same box on a card with more than 16 GB: the package decides by size, for each loss."""
    e["screens/host.json"]["loss_in_chunks"] = None
    for way in e["screens/host.json"]["first"] + e["screens/host.json"]["second"]:
        way["loss"] = "stock"
    for name in (AUTO, FINAL):
        e[name]["receipt"]["workload"].pop("loss_in_chunks")               # as a plan leaves it out
        e[name]["receipt"]["engaged"]["chunked_lm_loss"]["branch"] = "mixed"
    return e


def test_where_the_package_decides_by_size_any_branch_of_the_loss_is_its_default(reduce):
    v = reduce(by_size(evidence()))
    assert v["verdict"] == "READ" and v["finalist_run"]["loss"]["branch"] == "mixed" and v["screens"]["host"]["first"][0]["loss"] == "stock", v


def test_the_wrapper_keeps_every_counter_that_the_verdict_reads(monkeypatch, tmp_path):
    """From the package's own tables, through the file that a full run leaves, to the verdict's rule."""
    pytest.importorskip("torch")
    from experts4bit_qlora.engines import chunked_lm_loss, rope_train

    monkeypatch.setitem(rope_train.ROPE_TRAIN_STATS, "calls", 0)
    monkeypatch.setitem(chunked_lm_loss.CHUNKED_LM_LOSS_STATS, "runtime_refusals", 0)

    def says(updates):
        C.write(tmp_path / "paths.json", cut={})
        return P.off_path(json.loads((tmp_path / "paths.json").read_text()), "chunked", True, updates)
    assert "ran 0 times" in says(1)
    rope_train.ROPE_TRAIN_STATS["calls"] = 48 * P.UPDATES
    assert says(P.UPDATES) == "" and "fewer than once" in says(P.UPDATES + 1)
    chunked_lm_loss.CHUNKED_LM_LOSS_STATS["runtime_refusals"] = 1
    assert says(P.UPDATES) == "the loss in chunks was refused on the way: 1"


@pytest.mark.parametrize("path,value,why", [
    (("screens/host.json", "first", 5, "loss"), NOT_COUNTED, "screen host: nothing shows how it took its losses"),
    ((FINAL, "receipt", "engaged", "chunked_lm_loss", "branch"), NOT_COUNTED, "finalist: nothing shows how it took its losses"),
    ((AUTO, "paths", "loss", "runtime_refusals"), 1, "automatic: the loss in chunks was refused on the way: 1"),
])
def test_a_loss_that_was_not_counted_or_was_refused_passes_on_no_card(reduce, path, value, why):
    v = reduce(at(by_size(evidence()), path, value))
    assert v["verdict"] == "VOID" and why in v["why"], v


def attention():
    """A sound screen of the group that no bar reads."""
    first = [timed(w["micro_batch"], w["loop"], 50) for w in P.ways("attention", 1)]
    return {"group": "attention", "setup": {**SETUP, "attn_4bit": True}, "loss_in_chunks": True, "load_seconds": 100.0, "first": first, "second": []}


SCREEN, CALLS = "screens/attention.json", "scores/automatic-calls.json"


@pytest.mark.parametrize("path,value,line", [
    ((SCREEN, "first", 0, "paths", "rotary", "calls"), 0, "screen attention: the fused rotary ran 0 times"),
    ((SCREEN, "first", 1, "loss"), NOT_COUNTED, "nothing shows how it took its losses"),
    ((SCREEN, "first", 1, "paths", "loss", "runtime_refusals"), 2, "refused on the way: 2"),
    ((SCREEN, "first"), lambda s: s[::-1], "other ways than the registered ones"),
    ((SCREEN, "first", 0, "updates"), 9, "a reading of other updates"),
    ((SCREEN, "setup", "attn_4bit"), False, "another setup"),
    ((SCREEN, "setup"), None, "screen attention: cannot be read: TypeError"),
    ((SCREEN, "loss_in_chunks"), None, "took their losses by different rules"),
    ((SCREEN, "first", 0), {}, "screen attention: cannot be read: KeyError"),
    ((SCREEN,), "{", "screen attention: cannot be read: JSONDecodeError"),
    ((SCREEN,), [1], "screen attention: cannot be read: TypeError"),
    ((CALLS, "calls", "base", 0, "id"), "api:9", "the tool calls: the two models answered other items"),
    ((CALLS, "calls", "base", 0), {}, "the tool calls: cannot be read: KeyError"),
    ((CALLS,), "{", "the tool calls: cannot be read: JSONDecodeError"),
    (("optimizer.json", "tests"), 3, "the optimizer's own test: cannot be read: TypeError"),
    ((AUTO, "receipt", "plan"), None, "the automatic run's figures: cannot be read: TypeError"),
    ((FINAL, "receipt", "measured", "s_per_step_median"), "gone", "the finalist's figures: cannot be read: KeyError"),
])
def test_what_no_bar_reads_voids_nothing_and_gets_a_line(reduce, tmp_path, path, value, line):
    e = {**evidence(), SCREEN: attention()}
    whole = reduce(e)
    assert whole["verdict"] == "READ" and whole["looks_wrong"] == [] and set(whole["screens"]) == {"host", "attention"}, whole
    e = at(e, path, value)
    if value == "gone":
        del e[path[0]]["receipt"]["measured"]["s_per_step_median"]
    if value == "{":
        (tmp_path / path[0]).write_text("{")
        del e[path[0]]
    v = reduce(e)
    assert v["verdict"] == "READ" and v["bars"] == whole["bars"], v
    assert any(line in x for x in v["looks_wrong"]) and not any(x.count("screen attention") > 1 for x in v["looks_wrong"]), v["looks_wrong"]
    if path[0] == SCREEN and len(path) > 1 and path[1:] != ("first", 0):              # what was counted stays there to be seen
        assert [r["paths"] for r in v["screens"]["attention"]["first"]] == [r["paths"] for r in e[SCREEN]["first"]]


@pytest.mark.parametrize("box,path,value,line", [
    ("2", ("first-refused/first_run.json", "steps"), 3, "the first run without a compiler: cannot be read: TypeError"),
    ("x", ("scores/killed.json",), [1], "the adapter's score: cannot be read: TypeError"),
    ("x", ("runs/cut/run.json", "receipt", "plan"), None, "the figures of cut: cannot be read: TypeError"),
])
def test_the_same_on_a_second_host_and_on_the_extra_box(reduce, box, path, value, line):
    e = evidence(2) if box == "2" else extra_evidence()
    whole, v = reduce(e), reduce(at(e, path, value))
    assert whole["verdict"] == v["verdict"] == "READ" and whole["looks_wrong"] == [] and v["bars"] == whole["bars"] and line in " ".join(v["looks_wrong"]), v


@pytest.mark.parametrize("name", ("automatic", "finalist"))
def test_a_broken_byte_in_the_cards_own_word_voids_nothing(reduce, tmp_path, name):
    whole = reduce(evidence())
    (tmp_path / "runs" / name / "card.txt").write_bytes(b"3 9000 1800 60 150 99\n4 9000 18\xff0 60 150 99\n")
    v = reduce(evidence())
    assert v["verdict"] == "READ" and v["bars"]["choice"].pop("card")[name] is None and whole["bars"]["choice"].pop("card") and v["bars"] == whole["bars"], v
    assert [x.split(": Uni")[0] for x in v["looks_wrong"]] == [f"the card's clocks in the {name} run: cannot be read"], v["looks_wrong"]


@pytest.mark.parametrize("name", P.EXTRA)
@pytest.mark.parametrize("losses", (None, [], [1.0] * 5 + [None] + [1.0] * (P.SHORT_UPDATES - 6)), ids=("null", "empty", "one is null"))
def test_a_run_without_its_losses_fails_its_own_bar_and_no_other(reduce, name, losses):
    v = reduce(at(extra_evidence(), (f"runs/{name}/run.json", "receipt", "correctness", "losses"), losses))
    assert v["verdict"] == "READ" and {n: b["verdict"] for n, b in v["bars"].items()} == {**dict.fromkeys(P.EXTRA, "PASS"), name: "FAIL"}, v
    assert any("loss that is no number" in x or "updates: 0" in x for x in v["bars"][name]["faults"]) and any("the losses of" in x for x in v["looks_wrong"]), v


@pytest.mark.parametrize("name", ("automatic", "finalist"))
@pytest.mark.parametrize("key", ("memory_lines", "system_kills"))
def test_a_run_of_which_nobody_says_whether_memory_ran_out_is_no_reading(reduce, name, key):
    e = evidence()
    del e[f"runs/{name}/run.json"][key]
    v = reduce(e)
    assert v["verdict"] == "VOID" and v["why"] == f"{name}: nobody looked whether memory ran out", v


@pytest.mark.parametrize("change", ({"memory_lines": None}, {"system_kills": None}, {"system_kills": [None, None]}, {"system_kills": [0, None]}, {"system_kills": [None, 0]}))
def test_what_was_not_read_is_no_pass_and_hides_no_sign(reduce, change):
    e = evidence()
    e[AUTO].update(change)
    v = reduce(e)
    m = v["bars"].pop("memory")
    assert v["verdict"] == "PART" and m["verdict"] == "UNRESOLVED" and "was not read" in m["why"] and {b["verdict"] for b in v["bars"].values()} == {"PASS"}, m
    e[AUTO]["receipt"]["pace"]["out_of_memory"] = COUNTED
    assert reduce(e)["bars"]["memory"]["verdict"] == "FAIL"


@pytest.mark.parametrize("started", (True, False))
@pytest.mark.parametrize("step,left,where", [
    ("calls", CALLS, lambda v: v["tool_calls"] == {"items": 0, "not_counted": v["says"]}),
    ("optimizer", "optimizer.json", lambda v: v["optimizer_test"] == {"verdict": "UNRESOLVED", "why": v["says"]}),
    ("screen-attention", SCREEN, lambda v: "attention" not in v["screens"]),
    ("score", "scores/killed.json", lambda v: v["score"] == {"not_scored": v["says"]})])
def test_a_step_that_left_nothing_is_named(reduce, tmp_path, step, left, where, started):
    e = extra_evidence() if step == "score" else evidence()
    e.pop(left, None)
    (tmp_path / "logs").mkdir()
    if started:
        (tmp_path / "logs" / f"{step}.log").write_text("Traceback")
    v = reduce(e)
    v["says"] = "it ended before it wrote anything" if started else "it was not started"
    assert v["verdict"] == "READ" and where(v), v
    assert len(v["looks_wrong"]) == started and all(x.endswith(v["says"]) for x in v["looks_wrong"]), v["looks_wrong"]


def test_one_thing_that_looks_wrong_hides_no_other(reduce):
    e = at({**evidence(), "optimizer.json": {"tests": 3}, SCREEN: attention()}, (SCREEN, "first", 0, "paths", "rotary", "calls"), 0)
    v = reduce(e)
    assert v["verdict"] == "READ" and len(v["screens"]["attention"]["first"]) == len(e[SCREEN]["first"]), v
    assert [x.split(": ")[0] for x in v["looks_wrong"]] == ["the optimizer's own test", "screen attention"], v["looks_wrong"]


def test_a_step_that_ended_before_its_first_answers_says_so(reduce):
    v = reduce(at(evidence(), (CALLS, "calls"), {"adapter": [], "base": []}))
    assert v["verdict"] == "READ" and v["tool_calls"] == {"items": 0, "not_counted": "it ended before both models had answered a question", "by_step": BY_STEP}, v["tool_calls"]


def test_another_optimizer_test_is_no_reading_of_it(reduce):
    v = reduce(at(evidence(), ("optimizer.json", "sha256"), "0" * 64))
    assert v["verdict"] == "READ" and v["optimizer_test"] == {"verdict": "UNRESOLVED", "why": "it was another test than the registered one"}


@pytest.mark.parametrize("in_chunks", (True, None))
def test_the_screen_loads_by_the_loss_rule_of_the_full_runs(monkeypatch, tmp_path, in_chunks):
    """The box's own screen, with stand-ins for the packages. The model reads the rule while it is loaded and never again, so that is where it counts.
    What a way is said to have done is its own: the process had counted before it, and each way takes its losses in another manner than the next."""
    import argparse
    import contextlib

    import lgc_box as B

    torch = pytest.importorskip("torch")
    from experts4bit_qlora import recipe
    from experts4bit_qlora.engines import rope_train

    inside, loads, works, took = [], [], [], {"stock": 5, "chunked": 5}
    monkeypatch.setitem(rope_train.ROPE_TRAIN_STATS, "calls", 100000)

    class Workload:
        def __init__(self, **k):
            self.loss_in_chunks, self.steps, self.loop = k.pop("loss_in_chunks", None), k["steps"], k.get("loop")

    @contextlib.contextmanager
    def loss_rule(workload):
        inside.append(workload.loss_in_chunks)
        yield
        inside.pop()

    def train_loop(model, trainable, name, work, watch, meas, **k):
        works.append((work.loss_in_chunks, list(inside)))
        rope_train.ROPE_TRAIN_STATS["calls"] += 48 * work.steps
        took["chunked" if work.loop == "layer_major" else "stock"] += work.steps
        meas.update(step_seconds=[1.0] * 3, device_peak_bytes=1, device_reserved_peak_bytes=1)
        return {"correctness": {"losses": [1.0]}}

    def loss_branch(model, before, after):
        """The package's, in short; it has no ``branch`` when its own counting fails."""
        new = [k for k in took if after[k] > before[k]]
        return {"branch": new[0] if len(new) == 1 else "mixed"} if not lost else {"error": "ImportError"}

    here, lost = lambda *a, **k: contextlib.nullcontext(a), []
    for name, things in {"loggetta": {"Workload": Workload}, "loggetta.backends": {}, "loggetta.backends.experts4bit": {"loss_rule": loss_rule},
                         "loggetta.backends.experts4bit_train": {"train_loop": train_loop, "loss_branch_counters": lambda: dict(took), "loss_branch": loss_branch},
                         "loggetta.data": {"TrainingData": types.SimpleNamespace(from_dict=dict), "prepare_data": here}, "loggetta.measure": {"DriverMemorySampler": here},
                         "loggetta.pace": {"out_of_memory": lambda e: False}, "transformers": {"AutoTokenizer": types.SimpleNamespace(from_pretrained=lambda name: None)}}.items():
        module = types.ModuleType(name)
        vars(module).update(things)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(recipe, "QLoRASetup", dict)
    monkeypatch.setattr(recipe, "prepare_qlora_training", lambda *a, **k: loads.append(list(inside)) or types.SimpleNamespace(model=None, trainable=[torch.zeros(1)]))
    monkeypatch.setattr(B, "DEVICE", "cpu")
    plan = {"selected": {"setup": SETUP}, "workload": {"seq_len": 1024, "optimizer": "adamw", "data": {}, "seed": 0, **({"loss_in_chunks": True} if in_chunks else {})}}
    monkeypatch.setattr(B, "planned", lambda *a: (plan, []))
    B.write(tmp_path / "x.json", {})
    assert B.screen(argparse.Namespace(name="host", run_id="lgc4-3060-1", out=tmp_path, work=tmp_path)) == 0
    doc = B.read(tmp_path / "screens" / "host.json")
    assert loads == [[in_chunks]] and set(map(repr, works)) == {repr((in_chunks, []))}, (loads, works)
    assert doc["loss_in_chunks"] is in_chunks
    for look, updates in (("first", P.FIRST), ("second", P.SECOND)):
        for r in doc[look]:
            assert r["loss"] == ("chunked" if r["loop"] == "layer_major" else "stock") and r["paths"]["rotary"]["calls"] == 48 * updates, r
    lost.append(1)
    assert B.screen(argparse.Namespace(name="host", run_id="lgc4-3060-1", out=tmp_path, work=tmp_path)) == 0
    lost = B.read(tmp_path / "screens" / "host.json")["first"][0]
    assert lost["status"] == "TIMED" and lost["loss"] is None and "nothing shows how it took its losses" in P.off_path(kept(3), lost["loss"], in_chunks, 3)


@pytest.mark.parametrize("name", sorted(P.PACKAGES))
def test_other_tokenizer_packages_are_another_install(reduce, name):
    assert f"{name} {P.PACKAGES[name]}" in " ".join((HERE / "LGC-PREREG.md").read_text().split())
    v = reduce(at(evidence(), ("pins.json", "versions", name), "0.0.1"))
    assert v["verdict"] == "VOID" and "version" in v["why"]


def untrained(**auto):
    """No way of the screen gave a time, there is no finalist, and the automatic run died. ``auto`` is what it left."""
    e = evidence()
    e[AUTO].update({"rc": 1, "code": 1, "receipt": None, **auto})
    return {**e, FINAL: None, "finalist.json": None, "screens/host.json": None}


def test_a_box_on_which_nothing_trained_blames_no_choice(reduce):
    v = reduce(untrained())
    assert v["verdict"] == "PART" and {b["verdict"] for b in v["bars"].values()} == {"UNRESOLVED"}
    assert all("the automatic run ended with code 1" in b["why"] and P.NOTHING_TRAINED in b["why"] for b in v["bars"].values())      # published all the same


def test_a_card_on_which_nothing_fits_is_a_finding(reduce):
    """No way fits and the automatic run dies out of memory: that is the failure this test is there to find, so the box counts."""
    e = untrained(memory_lines=["execution failed: out of memory at 1 row at a time, and no way with less memory is left."])
    none = {**screen(1), "first": [timed(w["micro_batch"], w["loop"], 0, status="DOES_NOT_FIT") for w in P.ways("host", 1)], "second": []}
    crashed = {**none, "first": [{**r, "status": "CRASHED"} for r in none["first"]]}
    quiet, no = untrained(), {"no_finalist.json": {"why": "no way of the screen ran to its end", "refused": []}}
    for case in ({**e, **no, "screens/host.json": none}, {**quiet, **no, "screens/host.json": none}, {**e, **no, "screens/host.json": crashed}, e, untrained(system_kills=[0, 1])):
        v = reduce(case)
        assert v["verdict"] == "READ" and {b["verdict"] for b in v["bars"].values()} == {"FAIL"}, v
        assert all("the automatic run ended with code 1" in b["why"] for b in v["bars"].values()), v["bars"]
        assert ("cause unknown" in v["bars"]["memory"]["why"]) == (not v["bars"]["memory"]["shown"]), v["bars"]["memory"]
    v = reduce({**quiet, **no, "screens/host.json": crashed})
    assert v["verdict"] == "PART" and P.NOTHING_TRAINED in v["bars"]["choice"]["why"], v


def test_the_plan_states_the_exception_as_it_is_applied(reduce):
    """Each part of the condition by itself: one way that was timed, or one full run that finished, and the box has its say."""
    assert P.NOTHING_TRAINED in " ".join((HERE / "LGC-PREREG.md").read_text().split())
    bad, good = {"rc": 1, "receipt": None}, {"rc": 0, "receipt": receipt(2, "layer_major")}
    none = {"host": {"first": [timed(8, "stock", 0, status="CRASHED")], "second": []}}
    assert P.nothing_trained(none, bad, None, False) and P.nothing_trained({}, None, bad, False) and P.nothing_trained(none, None, None, False)
    assert not P.nothing_trained(none, good, None, False) and not P.nothing_trained(none, bad, good, False) and not P.nothing_trained(none, bad, None, True)
    for status in ("TIMED", "DOES_NOT_FIT"):
        way = {"first": [timed(8, "stock", 5, status=status)]}
        assert not P.nothing_trained({"host": way}, bad, None, False) and P.nothing_trained({**none, "attention": way}, bad, None, False)


@pytest.mark.parametrize("status", ("TIMED", "DOES_NOT_FIT", None))
def test_the_attention_screen_does_not_decide_whether_a_box_has_its_say(reduce, status):
    """A box on which nothing trained, and then the screen that no bar reads: with a way that ran, with none that fits, or empty."""
    without, screen = reduce(untrained()), attention()
    screen["first"] = [{**r, "status": status} for r in screen["first"]] if status else []
    v = reduce({**untrained(), SCREEN: screen})
    assert v["verdict"] == "PART" and v["bars"] == without["bars"] and "attention" in v["screens"] and v["looks_wrong"] == [], v


@pytest.mark.parametrize("path,value,why", [
    (("pins.json",), None, "no pins"),
    (("pins.json", "wheels", "loggetta-0.8.0.whl"), "0" * 64, "another install"),
    (("pins.json", "unlike", "loggetta-0.8.0.whl"), ["loggetta/pace.py"], "another install"),
    (("pins.json", "versions", "loggetta"), "0.7.0", "another version"),
    (("pins.json", "cannot_plan"), "cannot price a layer-major step", "cannot plan a way of the screen"),
    (("pins.json", "rotary_off"), "finds no rotary to replace", "trains without the fused rotary"),
    ((AUTO, "paths", "rotary", "calls"), 48 * P.UPDATES - 1, "automatic: the fused rotary ran 5087 times, fewer than once in each of 48 layers in 106 updates"),
    ((AUTO, "paths", "rotary"), None, "automatic: the fused rotary ran 0 times"),
    ((AUTO, "paths"), None, "automatic: what its process counted is not there, or cannot be read"),
    ((FINAL, "paths"), {}, "finalist: what its process counted is not there, or cannot be read"),
    (("screens/host.json", "first", 5, "paths", "rotary", "calls"), 48 * 3 - 1, "screen host: the fused rotary ran 143 times, fewer than once in each of 48 layers in 3 updates"),
    (("screens/host.json", "second", 1, "paths", "rotary", "calls"), 48 * 3, "screen host: the fused rotary ran 144 times, fewer than once in each of 48 layers in 6 updates"),
    ((AUTO, "paths", "loss", "runtime_refusals"), 1, "automatic: the loss in chunks was refused on the way: 1"),
    ((AUTO, "paths", "loss"), None, "automatic: the loss in chunks was refused on the way: None"),
    (("screens/host.json", "second", 1, "paths", "loss", "runtime_refusals"), 1, "screen host: the loss in chunks was refused on the way: 1"),
    ((AUTO, "receipt", "engaged", "chunked_lm_loss", "branch"), NOT_COUNTED, "automatic: nothing shows how it took its losses: not counted"),
    ((FINAL, "receipt", "engaged"), {}, "finalist: nothing shows how it took its losses: None"),
    (("screens/host.json", "first", 5, "loss"), NOT_COUNTED, "screen host: nothing shows how it took its losses: not counted"),
    ((AUTO, "receipt", "engaged", "chunked_lm_loss", "branch"), "mixed", "automatic: its plan takes every loss in chunks, and they were: mixed"),
    (("screens/host.json", "second", 2, "loss"), "stock", "screen host: its plan takes every loss in chunks, and they were: stock"),
    (("screens/host.json", "loss_in_chunks"), None, "took their losses by different rules"),
    ((AUTO, "receipt", "workload", "loss_in_chunks"), None, "took their losses by different rules"),
    ((FINAL, "receipt", "workload", "loss_in_chunks"), None, "took their losses by different rules"),
    (("pins.json", "card", 0), "NVIDIA GeForce RTX 4090", "another card"),
    (("pins.json", "card_bytes"), 24 * GiB, "another card"),
    (("fetched.json", "revision"), "0" * 40, "another checkpoint"),
    (("fetched.json", "missing"), ["a"], "another checkpoint"),
    (("first/first_run.json",), None, "the install left no record"),
    ((AUTO, "options"), ["--micro-batch", "2"], "another command"),
    ((FINAL, "options"), ["--micro-batch", "4"], "other settings than the frozen ones"),
    (("pins.json", "link", "link_h2d_gbps"), 1.0, "a host that is refused"),
    (("pins.json", "ram_gib"), 30.0, "a host that is refused"),
    (("pins.json", "card", 3), "2000", "a host that is refused"),
    (("pins.json", "card", 1), "[N/A]", "a host that is refused"),
    (("screens/host.json",), None, "not the best way of these screens"),
    (("screens/host.json", "second", 0, "step_seconds"), [30.0] * 6, "not the best way of these screens"),
    (("screens/host.json", "second", 2, "step_seconds"), [41.0] * 6, "not the best way of these screens"),
    (("screens/host.json", "second", 2, "step_seconds"), [40.0] * 5, "a reading of other updates"),
    (("screens/host.json", "second", 2, "updates"), 3, "a reading of other updates"),
    (("screens/host.json", "second"), lambda s: s[1:], "other ways than the registered ones"),
    (("screens/host.json", "first"), lambda s: s[::-1], "other ways than the registered ones"),
    (("screens/host.json", "first"), lambda s: s[:5], "other ways than the registered ones"),
    (("screens/host.json", "setup", "attn_4bit"), True, "another setup"),
    (("finalist.json",), None, "never written down"),
    (("finalist.json", "micro_batch"), 1, "not the best way of these screens"),
    (("finalist.json", "options"), ["--micro-batch", "2"], "settings are not its way's"),
    ((AUTO, "steady_ended"), 5000.0, "no clock"),
    ((AUTO, "receipt", "measured", "step_seconds"), [60.0] * P.UPDATES, "step times no run can have had"),
    ((AUTO, "receipt", "correctness", "losses", 3), None, "a loss that is no number"),
    ((FINAL, "steady_began"), 900.0, "no clock"),
    (("scores/automatic.json", "held_rows"), 63, "not of the 64 rows"),
    ((AUTO, "receipt", "workload"), None, "cannot be read"),
])
def test_evidence_of_another_run_is_void(reduce, path, value, why):
    v = reduce(at(evidence(), path, value))
    assert v["verdict"] == "VOID" and why in v["why"], v


def test_no_second_look_before_the_first_was_whole(reduce):
    assert "before the first was whole" in reduce(at(evidence(2), ("screens/host.json", "first"), lambda s: s[:-1]))["why"]      # the last one did not fit


def test_the_two_full_runs_keep_this_hosts_order(reduce):
    e = evidence(1)
    for name, began in ((AUTO, 7000.0), (FINAL, 1000.0)):
        e = at(at(e, (name, "steady_began"), began), (name, "steady_ended"), began + e[name]["seconds"])
    assert "order" in reduce(e)["why"]


@pytest.mark.parametrize("host", (1, 2))
@pytest.mark.parametrize("by", (-5000.0, 5000.0))
def test_a_clock_that_somebody_sets_moves_nothing(reduce, host, by):
    """The time of day is corrected on rented machines while they run. The order and the length of the runs come from the other clock."""
    e, second = evidence(host), FINAL if host == 1 else AUTO
    e[second].update(began=e[second]["began"] + by, ended=e[second]["ended"] - by)
    v = reduce(e)
    assert v["verdict"] == "READ" and {b["verdict"] for b in v["bars"].values()} == {"PASS"}, v


def test_the_finalist_is_the_fastest_way_of_the_second_look_on_the_same_weights():
    def looked_at(*ways):
        return {"first": [timed(m, loop, t) for m, loop, t in ways], "second": [timed(m, loop, t, 6) for m, loop, t in ways]}
    screens = {"host": looked_at((4, "stock", 90), (2, "layer_major", 40)), "card": looked_at((4, "stock", 50), (8, "stock", 30)), "attention": looked_at((8, "stock", 1))}
    way = P.finalists(screens)[0]
    assert (way["group"], way["micro_batch"]) == ("card", 8)
    assert P.options(way) == ["--micro-batch", "8", "--loop", "stock", "--experts", "device", "--fix", "attn_4bit=false"]
    assert P.finalists({"attention": screens["attention"]}) == P.finalists({}) == []
    assert [r["micro_batch"] for r in P.best([timed(8, "stock", 5), timed(4, "stock", 9), timed(2, "stock", 7), timed(1, "stock", 0, status="DOES_NOT_FIT")], 2)] == [2, 8]


def test_the_second_host_turns_every_order_round():
    for g in P.GROUPS:
        assert P.ways(g, 2) == P.ways(g, 1)[::-1] and len({tuple(w.items()) for w in P.ways(g, 1)}) == len(P.ways(g, 1))
        assert all(P.ROWS_PER_UPDATE % w["micro_batch"] == 0 for w in P.ways(g, 1))


@pytest.mark.parametrize("version,refused", (("580.95.05", False), ("615.71", False), ("620.73", False), ("", True), ("[N/A]", True)))
def test_the_newest_drivers_and_unreadable_ones_are_refused(version, refused):
    assert bool(P.driver_refused(version)) == refused


@pytest.mark.parametrize("run_id,ok", (("lgc4-3060-1", True), ("lgc4-5090-2-r1", True), ("lgc4-3060-x", True), ("lgc4-3060-x-r1", True), ("lgc4-3060-1-r3", True), ("lgc4-3060-1-r4", False), ("lgc4-4090-x", False), ("lgc4-3060-3", False), ("lgc-3090-1", False), ("xlgc-3060-1", False)))
def test_run_ids(run_id, ok):
    if ok:
        assert str(P.box(run_id)[1]) == run_id.split("-")[2] and P.box(run_id)[0] is P.CARDS[run_id.split("-")[1]]
    else:
        with pytest.raises(SystemExit):
            P.box(run_id)


def test_the_rows_file_is_the_earlier_tests_items_in_order():
    ours, theirs = json.loads(lgc_rows.IDS.read_text()), json.loads((HERE.parent / "sapi" / "sapi_ids.json").read_text())["items"]["api"]
    for part, (source, a, b) in lgc_rows.PARTS.items():
        assert ours["parts"][part]["ids"] == theirs[source]["ids"][a:b]
    ids = [i for p in ours["parts"].values() for i in p["ids"]]
    assert len(ids) == len(set(ids)) == 2214 and ours["taken_from"]["sha256"] == hashlib.sha256((HERE.parent / "sapi" / "sapi_ids.json").read_bytes()).hexdigest()
    assert lgc_rows.scorer().score_api


def extra_evidence():
    """The extra box: the three short runs of the screen's rows."""
    e = {k: v for k, v in evidence().items() if not k.startswith(("screens", "finalist", "runs", "scores"))}
    e["pins.json"].update(run_id="lgc4-3060-x", host="x")
    n, at = P.SHORT_UPDATES, P.CUT_AFTER + 1
    r = receipt(4, "layer_major")
    r["data"].update(P.SHORT)
    r["workload"].update(steps=n, rows=P.SHORT["blocks"])
    r["correctness"]["losses"] = [1.0] * n
    r["pace"].update(errors=[], ways=[{"from_update": 1, "to_update": n, "micro_batch": 4, "loop": "layer_major", "why": "chosen", "device_peak_bytes": 11 * GiB}])
    error = {"update": at, "while": "training", "micro_batch": 4, "loop": "layer_major", "memory": True, "error": "CUDA out of memory"}
    ways = [{**r["pace"]["ways"][0], "to_update": at - 1}, {"from_update": at, "to_update": n, "micro_batch": 4, "loop": "stock", "why": "out of memory", "device_peak_bytes": 9 * GiB}]
    cut_to = {**r, "pace": {**r["pace"], "out_of_memory": {"probe": 0, "trial": 0, "training": 1, "any": True}, "errors": [error], "ways": ways}}
    free = {"limit": 62 * GiB, "free": 26 * GiB, "raw": {"memory.events": "oom_kill 0"}}
    for name, doc in (("tight", r), ("cut", cut_to), ("killed", {**r, "continued": {"times": 1, "at_updates": [3], "updates": n}})):
        e[f"runs/{name}/run.json"] = {**run(name, 1000.0, 900.0, ["--save-minutes", "1"] if name == "killed" else [], doc), "host_swapped_bytes": 0, "paths": {"optimizer_step": {"steps": n - 3 if name == "killed" else n}}}
    e["runs/cut/run.json"]["paths"]["cut"] = {"after_optimizer_steps": P.CUT_AFTER, "needed_bytes": 11 * GiB, "granted_bytes": int(P.CUT_SHARE * 11 * GiB)}
    e["runs/tight/run.json"].update(before=free, start=free, end=free, helper={"took": 36 * GiB, "alive": True, "holds": 36 * GiB, "swapped": 0})
    e["runs/killed/run.json"].update(first={"rc": -9, "said_update": 5}, saves=["update-000001", "update-000003"])
    e["scores/killed.json"] = {"name": "killed", "loss": {"adapter": 1.0, "base": 1.5}}
    return json.loads(json.dumps(e))                                    # no part shared between two runs


TIGHT, CUT, KILLED = (f"runs/{n}/run.json" for n in P.EXTRA)


def test_the_extra_box_reads_and_passes(reduce):
    v = reduce(extra_evidence())
    assert v["verdict"] == "READ" and {n: b["verdict"] for n, b in v["bars"].items()} == dict.fromkeys(P.EXTRA, "PASS"), v
    assert v["bars"]["killed"]["went_on_after"] == [3] and v["largest_loss_difference_from_tight"] == {"cut": 0, "killed": 0} and v["score"]["adapter"] == 1.0


@pytest.mark.parametrize("path,value,bar,verdict", [
    ((TIGHT, "helper", "alive"), False, "tight", "UNRESOLVED"),
    ((TIGHT, "helper", "swapped"), 1, "tight", "UNRESOLVED"),
    ((TIGHT, "host_swapped_bytes"), 1, "tight", "UNRESOLVED"),
    ((TIGHT, "helper", "holds"), 30 * GiB, "tight", "UNRESOLVED"),
    ((TIGHT, "start", "free"), 27 * GiB, "tight", "UNRESOLVED"),
    ((TIGHT, "rc"), -9, "tight", "FAIL"),
    ((TIGHT, "rc"), 124, "tight", "UNRESOLVED"),
    ((TIGHT,), None, "tight", "UNRESOLVED"),
    (("runs/tight/not-done.json",), {"why": "this host sets no hard limit"}, "tight", "UNRESOLVED"),
    ((TIGHT, "receipt", "data", "blocks"), 152, "tight", "FAIL"),
    ((TIGHT, "receipt", "correctness", "losses", 3), float("nan"), "tight", "FAIL"),
    ((TIGHT, "paths", "optimizer_step", "steps"), 18, "tight", "FAIL"),
    ((TIGHT, "paths"), None, "tight", "FAIL"),
    ((CUT, "paths", "cut"), {}, "cut", "UNRESOLVED"),
    ((CUT, "paths", "cut"), None, "cut", "UNRESOLVED"),
    ((CUT, "paths", "optimizer_step", "steps"), P.SHORT_UPDATES + 2, "cut", "UNRESOLVED"),
    ((CUT, "receipt", "pace", "errors"), [], "cut", "UNRESOLVED"),
    ((CUT, "receipt", "pace", "errors", 0, "update"), P.CUT_AFTER, "cut", "UNRESOLVED"),
    ((CUT, "receipt", "pace", "errors", 0, "while"), "optimizer step", "cut", "UNRESOLVED"),
    ((CUT, "receipt", "pace", "errors", 0, "while"), "probe", "cut", "FAIL"),
    ((CUT, "receipt", "pace", "errors", 0, "micro_batch"), 2, "cut", "FAIL"),
    ((CUT, "receipt", "pace", "ways"), lambda w: w[:1], "cut", "FAIL"),
    ((CUT, "receipt", "pace", "ways", 0, "from_update"), 2, "cut", "FAIL"),
    ((CUT, "receipt", "pace", "ways", 0, "to_update"), P.CUT_AFTER - 1, "cut", "FAIL"),
    ((CUT, "receipt", "pace", "ways", 1, "loop"), "layer_major", "cut", "FAIL"),
    ((CUT, "receipt", "pace", "ways", 1, "from_update"), P.CUT_AFTER + 2, "cut", "FAIL"),
    ((CUT, "receipt", "pace", "ways", 1, "to_update"), P.SHORT_UPDATES - 1, "cut", "FAIL"),
    ((CUT, "receipt", "pace", "ways", 1, "device_peak_bytes"), int(P.CUT_SHARE * 11 * GiB) + 1, "cut", "FAIL"),
    ((CUT, "paths", "cut", "granted_bytes"), int(0.999 * 11 * GiB), "cut", "UNRESOLVED"),
    ((CUT, "receipt", "correctness", "losses", 3), float("nan"), "cut", "FAIL"),
    ((CUT, "rc"), 1, "cut", "FAIL"),
    ((CUT, "receipt", "correctness", "losses"), [1.0] * 19, "cut", "FAIL"),
    ((CUT, "receipt", "data", "token_stream_sha256"), "0" * 64, "cut", "FAIL"),
    ((KILLED, "first", "rc"), 0, "killed", "UNRESOLVED"),
    ((KILLED, "first", "said_update"), 4, "killed", "UNRESOLVED"),
    ((KILLED, "first", "said_update"), 17, "killed", "UNRESOLVED"),
    ((KILLED, "saves"), ["update-000003", "update-000003"], "killed", "UNRESOLVED"),
    ((KILLED, "saves"), ["update-000004", "update-000003"], "killed", "UNRESOLVED"),
    ((KILLED, "saves"), [], "killed", "UNRESOLVED"),
    ((KILLED, "saves"), ["update-000003"], "killed", "UNRESOLVED"),
    ((KILLED, "saves"), ["update-000001", "update-000004"], "killed", "FAIL"),
    ((KILLED, "saves"), ["update-000001", "update-000006"], "killed", "UNRESOLVED"),
    ((KILLED, "paths", "optimizer_step", "steps"), P.SHORT_UPDATES, "killed", "FAIL"),
    ((KILLED, "receipt", "continued", "times"), 2, "killed", "FAIL"),
    ((KILLED, "receipt", "continued", "at_updates"), [1], "killed", "FAIL"),
    ((KILLED, "receipt", "continued"), None, "killed", "FAIL"),
    ((KILLED, "receipt", "correctness", "losses"), [1.0] * 21, "killed", "FAIL"),
])
def test_one_thing_wrong_on_the_extra_box_moves_its_own_bar_alone(reduce, path, value, bar, verdict):
    v = reduce(at(extra_evidence(), path, value))
    assert v["bars"][bar]["verdict"] == verdict and {b["verdict"] for n, b in v["bars"].items() if n != bar} == {"PASS"}, v["bars"]
    assert v["verdict"] == ("PART" if verdict == "UNRESOLVED" else "READ")


@pytest.mark.parametrize("path,value,verdict", [
    ((), None, "PASS"), (("errors", 0, "update"), P.CUT_AFTER + 2, "FAIL"), (("errors", 1, "update"), P.CUT_AFTER + 2, "FAIL"), (("ways", 1, "to_update"), P.CUT_AFTER + 1, "FAIL"),
    (("ways", 1, "from_update"), P.CUT_AFTER + 2, "FAIL"), (("errors",), lambda x: x[::-1], "FAIL"), (("out_of_memory", "training"), 1, "FAIL"), (("out_of_memory", "probe"), 1, "FAIL")])
def test_a_cut_run_may_need_two_smaller_ways_one_after_the_other(reduce, path, value, verdict):
    e = extra_evidence()
    pace = e[CUT]["receipt"]["pace"]
    second = {"micro_batch": 2, "loop": "layer_major"}
    pace["errors"].append({**pace["errors"][0], **second})
    pace["ways"].insert(1, {**pace["ways"][0], **second, "from_update": P.CUT_AFTER + 1, "to_update": P.CUT_AFTER})
    pace["out_of_memory"]["training"] = 2
    v = reduce(at(e, (CUT, "receipt", "pace", *path), value) if path else e)
    assert v["verdict"] == "READ" and v["bars"]["cut"]["verdict"] == verdict, v["bars"]["cut"]


@pytest.mark.parametrize("path,value,why", [
    ((KILLED, "options"), [], "another command"),
    ((CUT, "receipt", "model", "model"), "org/other", "another model"),
])
def test_evidence_of_other_extra_runs_is_void(reduce, path, value, why):
    v = reduce(at(extra_evidence(), path, value))
    assert v["verdict"] == "VOID" and why in v["why"], v


def evidence_24(host=1):
    """A box of the 24 GB card: the same, with the screen of the experts on the card, and the two runs that start over."""
    e = {**evidence(host)}
    e["pins.json"].update(run_id=f"lgc4-4090-{host}", card=["NVIDIA GeForce RTX 4090", "580.95.05", "24564", "10", "4", "16"], card_bytes=int(23.5 * GiB))
    on_card = {(8, "stock"): timed(8, "stock", 0, status="DOES_NOT_FIT"), (4, "stock"): timed(4, "stock", 45)}
    e["screens/card.json"] = {**screen(host), "group": "card", "setup": {**SETUP, "expert_residency": "device"}, "second": [timed(4, "stock", 45, 6)],
                              "first": [on_card[w["micro_batch"], w["loop"]] for w in P.ways("card", host)]}
    n, r = P.SHORT_UPDATES, receipt(8, "stock")
    r["data"].update(P.SHORT)
    r["workload"].update(steps=n, rows=P.SHORT["blocks"])
    r["correctness"]["losses"] = [1.0] * n
    r["measured"]["device_reserved_peak_bytes"] = 9 * GiB
    r["plan"]["provenance"] = {"started_over": {"run_id": "r1", "setup": "experts on device", "way": "2 parts", "why": "CUDA out of memory. Tried to allocate 96.00 MiB"}}
    for name in P.OVER:
        e[f"runs/{name}/run.json"] = {**run(name, 9000.0, 300.0, [], r), "paths": {"optimizer_step": {"steps": n}}}
    e["runs/crowded/run.json"]["helper"] = {"took": P.TAKEN_GIB * GiB, "alive": True}
    e["runs/squeezed/run.json"]["paths"]["cut"] = {"after_optimizer_steps": P.CUT_AFTER, "needed_bytes": 21 * GiB, "granted_bytes": int(P.SQUEEZED_SHARE * 21 * GiB), "again": True}
    return json.loads(json.dumps(e))


CROWDED, SQUEEZED = (f"runs/{n}/run.json" for n in P.OVER)
NOTE = ("receipt", "plan", "provenance", "started_over")


@pytest.mark.parametrize("host", (1, 2))
def test_a_box_of_the_24_gb_card_reads_with_its_two_runs_that_start_over(reduce, host):
    v = reduce(evidence_24(host))
    assert v["verdict"] == "READ" and {b["verdict"] for b in v["bars"].values()} == {"PASS"} and set(P.OVER) < set(v["bars"]) and len(v["bars"]) == 7, v
    assert set(v["screens"]) == {"host", "card"} and v["looks_wrong"] == []


def test_the_runs_that_start_over_belong_to_the_24_gb_card_alone(reduce):
    assert [P.start_over(f"lgc4-{x}") for x in ("4090-1", "4090-2-r1", "3060-1", "3060-x", "5090-2")] == ["crowded squeezed"] * 2 + [""] * 3
    assert not set(P.OVER) & set(reduce(evidence())["bars"])


@pytest.mark.parametrize("path,value,bar,verdict", [
    ((CROWDED,), None, "crowded", "UNRESOLVED"),
    ((CROWDED, "rc"), 124, "crowded", "UNRESOLVED"),
    ((CROWDED, "helper", "alive"), False, "crowded", "UNRESOLVED"),
    ((CROWDED, "helper", "took"), 0, "crowded", "UNRESOLVED"),
    ((CROWDED, *NOTE), None, "crowded", "UNRESOLVED"),
    ((CROWDED, *NOTE, "why"), "CUDA error: device-side assert", "crowded", "FAIL"),
    ((CROWDED, "rc"), 1, "crowded", "FAIL"),
    ((CROWDED, "receipt"), None, "crowded", "FAIL"),
    ((CROWDED, "receipt", "setup", "expert_residency"), "device", "crowded", "FAIL"),
    ((CROWDED, "receipt", "correctness", "losses"), [1.0] * 19, "crowded", "FAIL"),
    ((CROWDED, "receipt", "data", "blocks"), 152, "crowded", "FAIL"),
    ((CROWDED, "paths", "optimizer_step", "steps"), 12, "crowded", "FAIL"),
    ((SQUEEZED,), None, "squeezed", "UNRESOLVED"),
    ((SQUEEZED, "paths"), None, "squeezed", "UNRESOLVED"),
    ((SQUEEZED, "paths", "cut", "after_optimizer_steps"), 7, "squeezed", "UNRESOLVED"),
    ((SQUEEZED, "paths", "cut", "granted_bytes"), 20 * GiB, "squeezed", "UNRESOLVED"),
    ((SQUEEZED, *NOTE), None, "squeezed", "UNRESOLVED"),
    ((SQUEEZED, "paths", "cut", "again"), None, "squeezed", "FAIL"),
    ((SQUEEZED, "receipt", "measured", "device_reserved_peak_bytes"), 17 * GiB, "squeezed", "FAIL"),
    ((SQUEEZED, "rc"), 1, "squeezed", "FAIL"),
    ((SQUEEZED, "paths", "optimizer_step", "steps"), 28, "squeezed", "FAIL"),
])
def test_one_thing_wrong_in_a_run_that_starts_over_moves_its_own_bar_alone(reduce, path, value, bar, verdict):
    v = reduce(at(evidence_24(), path, value))
    assert v["bars"][bar]["verdict"] == verdict and {b["verdict"] for n, b in v["bars"].items() if n != bar} == {"PASS"}, v["bars"]
    assert v["verdict"] == ("PART" if verdict == "UNRESOLVED" else "READ")


def test_an_automatic_run_that_had_to_start_over_fails_the_memory_bar(reduce):
    """Its receipt is that of the second start, which had no shortage: the line in its output says so."""
    e = at(at(evidence_24(), (AUTO, *NOTE[:3]), {"started_over": {"why": "CUDA out of memory"}}), (AUTO, "memory_lines"), ["Out of memory with the experts on the card: CUDA out of memory"])
    v = reduce(e)
    assert v["bars"]["memory"]["verdict"] == "FAIL" and v["bars"]["memory"]["why"] == "memory ran out" and v["bars"]["choice"]["verdict"] == "PASS"


@pytest.mark.parametrize("path,value", (((CROWDED, "options"), ["--experts", "host"]), ((SQUEEZED, "name"), "cut"), ((SQUEEZED, "receipt", "model", "model"), "org/other")))
def test_evidence_of_other_runs_that_start_over_is_void(reduce, path, value):
    assert reduce(at(evidence_24(), path, value))["verdict"] == "VOID"


def test_a_cut_outlives_the_program_that_had_it(tmp_path):
    """The run that starts over is a new program in the same process: it reads from the file what it may hold, and is held to it at once."""
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from torch.optim import optimizer as o

    asked, hooks = [], dict(o._global_optimizer_post_hooks)
    cuda = SimpleNamespace(max_memory_allocated=lambda: 20 * GiB, empty_cache=lambda: None, set_per_process_memory_fraction=asked.append,
                           get_device_properties=lambda i: SimpleNamespace(total_memory=24 * GiB))
    try:
        done = C.cut_card(2, 0.8, cuda, tmp_path / "paths.json.cut")
        step, = (h for k, h in o._global_optimizer_post_hooks.items() if k not in hooks)
        step()
        assert not done and not asked and not (tmp_path / "paths.json.cut").exists()
        step()
    finally:
        for k in set(o._global_optimizer_post_hooks) - set(hooks):
            del o._global_optimizer_post_hooks[k]
    assert C.keep_cut(tmp_path / "paths.json.cut", cuda) == {**done, "again": True} and done["granted_bytes"] == 16 * GiB
    assert asked == [pytest.approx(16 / 24)] * 2


class Card:
    """An allocator that remembers its highest."""

    def __init__(self):
        self.now = self.top = 0

    def hold(self, n):
        self.now += n
        self.top = max(self.top, self.now)

    max_memory_allocated = max_memory_reserved = lambda self, *_: self.top

    def reset_peak_memory_stats(self, *_):
        self.top = self.now


@pytest.mark.parametrize("copy,raised", ((5, None), (50, 60)))
def test_the_optimizer_steps_own_peak_is_told_apart(copy, raised):
    torch = pytest.importorskip("torch")
    from torch.optim import optimizer as o

    hooks = [dict(o._global_optimizer_pre_hooks), dict(o._global_optimizer_post_hooks)]
    p = torch.nn.Parameter(torch.ones(1))

    class Step(torch.optim.SGD):
        card = None

        def step(self, closure=None):
            for c in self.card:
                c.hold(copy)
                c.hold(-copy)

    try:
        exact, passive = Card(), Card()
        seen, peak = C.watch_optimizer(passive), C.OptimizerPeak(exact)
        opt = Step([p], lr=0.1)
        Step.card = (exact, passive)
        for c in Step.card:
            c.hold(10)
        for _ in range(2):
            for c in Step.card:                                       # the backward pass: 30 above what is held
                c.hold(30)
                c.hold(-30)
            opt.step()
        assert seen == {"steps": 2, "peak_before": 60 if raised else 40, "raised_to": raised}
        assert exact.max_memory_allocated() == exact.max_memory_reserved() == max(40, 10 + copy)      # the package still reads its own true peak
        assert peak.take() == 10 + copy and peak.take() == 0
        exact.reset_peak_memory_stats()
        assert exact.max_memory_allocated() == 10
    finally:
        for table, was in zip((o._global_optimizer_pre_hooks, o._global_optimizer_post_hooks), hooks):
            table.clear()
            table.update(was)
