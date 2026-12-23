# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""EAD's decision and its driver over synthetic evidence: every verdict, every way a run can be missing or broken, the stop for
time. No torch. The real processes are rehearsed in tests/test_ead_smoke.py."""

import hashlib
import json
import math
import statistics as st
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.ead import ead_reduce as rule  # noqa: E402
from bench.ead import ead_run as runner  # noqa: E402

PINS = {k: v or f"pin-{k}" for k, v in rule.PINS.items()}
FLAT = {4: 0.03, 16: 0.0, 64: 0.02, 1: 0.05, 256: 0.05}      # added loss by step size: 16 is best, and bracketed


def launch(snapshot=None):
    return dict(PINS, head="a" * 40, gpu="NVIDIA H100 NVL")


def spread(mean, n, se=0.0):
    """``n`` losses around ``mean``. ``se`` adds a pattern of their own, whose paired standard error over the rows is ``se``."""
    middle = sum(math.sin(i) for i in range(n)) / n
    return [mean + 0.3 * (math.sin(i) - middle) + se * math.sqrt(n) * (-1) ** i for i in range(n)]


def a_run(job, test, choose=None, se=0.0):
    design, size, rep = rule.parse(job)
    sha = hashlib.sha256(job.encode()).hexdigest()
    test += int(sha[:4], 16) * 1e-10                                # no two runs have the same losses
    flags = {k: {"engaged": False} for k in ("backward_prefetch", "backward_index_cache")}
    return {
        "schema": rule.SCHEMA, "job": job, "head": "a" * 40, "package_sha256": PINS["package_sha256"], "rehearsal": False, "settings": rule.settings(job),
        "path": dict(flags, fast_train=True, expert_modules=40, fused={"patched": 40, "rebound": 40, "skipped": {}, "dgrad": [True]},
                     layer_major=False, offload_experts=False, oom_backoffs=0, trainable_params=rule.trained_parameters(design),
                     train_experts=design != "none"),
        "adapters": rule.held(design, size),
        "steps": [{"step": i, "micro_count": 4, "loss": 1.0, "grad_norm": 0.5} for i in range(1, 51)],
        "validation": {"0": 1.55, "10": 1.1, "20": 1.0, "30": 0.97, "40": 0.96, "50": 0.965}, "selected_step": 40,
        "reload_validation": 0.96, "choose": spread(test if choose is None else choose, rule.N_CHOOSE), "test": spread(test, rule.N_TEST, se),
        "rows": {rule.BLOCKS[rep]: {"n": 1999, "sha256": rule.KNOWN[rule.BLOCKS[rep]]},
                 "train[2000:2064]": {"n": 64, "sha256": rule.KNOWN["train[2000:2064]"]},
                 "choose": {"n": rule.N_CHOOSE, "sha256": rule.KNOWN["choose"]}, "test": {"n": rule.N_TEST, "sha256": rule.KNOWN["test"]}},
        "adapter_sha256": sha, "attention_sha256": str(rep) * 64, "wall_s": 300.0, "peak_bytes": 27e9, "adapter_bytes": 3e7}


class World:
    """Losses by design; ``run`` drives the real driver, with a process that writes the evidence instead of measuring it."""

    def __init__(self, tmp_path, monkeypatch, **kw):
        monkeypatch.setattr(rule, "PINS", PINS)
        if not kw.pop("full", False):                                   # fewer rows, for speed; one test keeps the registered counts
            monkeypatch.setattr(rule, "N_CHOOSE", 16)
            monkeypatch.setattr(rule, "N_TEST", 64)
        self.out, self.jobs, self.kw = tmp_path / "out", [], kw
        self.base = dict({"own": 0.960, "small": 0.962, "fixed": 0.963, "none": 1.100}, **kw.get("base", {}))
        self.by_size, self.by_rep = kw.get("by_size", {}), kw.get("by_rep", {})
        self.se, self.break_ = kw.get("se", {}), kw.get("break_", lambda job, doc: doc)

    def loss(self, job):
        design, size, rep = rule.parse(job)
        return self.base[design] + self.by_size.get(design, FLAT)[size] + self.by_rep.get((design, rep), 0.0)

    def start(self, args, job, timeout):
        self.jobs.append(job)
        if job == self.kw.get("crash"):
            raise subprocess.CalledProcessError(1, job)
        doc = a_run(job, self.loss(job), se=self.se.get(rule.parse(job)[0], 0.0))
        if runner.beaten(self.out, job, st.fmean(doc["choose"])):
            doc["test"] = None
        doc = self.break_(job, doc)
        if doc is not None:
            (self.out / "runs" / f"{job}.json").write_text(json.dumps(doc))

    def run(self, seconds=10**6):
        import time

        args = types.SimpleNamespace(out=self.out, snapshot=None, deadline=time.time() + rule.RESERVE + seconds)
        self.code = runner.run(args, launch=launch, start=self.start)
        self.doc = json.loads((self.out / "verdict.json").read_text())
        return {q: a["verdict"] for q, a in self.doc["answers"].items()}


@pytest.fixture()
def world(tmp_path, monkeypatch):
    return lambda **kw: World(tmp_path, monkeypatch, **kw)


def sweep(design):
    return [f"{design}-{s}-1" for s in (16, 4, 64)]


FIRST = [*(f"{d}-16-1" for d in ("own", "none", "small")), *(f"{d}-{s}-1" for d in ("own", "none", "small") for s in (4, 64))]
LATER = [f"{d}-16-{rep}" for rep in (2, 3) for d in ("own", "small")]
FIXED = [*sweep("fixed"), "fixed-16-2", "fixed-16-3"]


# ---- the designs ------------------------------------------------------------------------------------------------------
def test_the_designs_are_the_registered_sizes():
    count = {d: rule.trained_parameters(d) for d in rule.DESIGNS}
    assert count == {"own": 115_773_440, "small": 7_639_040, "fixed": 63_344_640, "none": 430_080}
    own, small, fixed, none = (rule.settings(f"{d}-64-2") for d in ("own", "small", "fixed", "none"))
    assert own["E4B_EXPERT_ADAPTER"] == "r=2,scale=32.0" and small["E4B_EXPERT_ADAPTER"] == "r=2,scale=32.0,groups=16"
    assert fixed["E4B_EXPERT_ADAPTER"] == "r=2,scale=32.0,freeze_a=1" and (own["ALPHA"], own["SEED"]) == ("4", "7")
    assert "E4B_EXPERT_ADAPTER" not in none and (none["ALPHA"], none["TRAIN_EXPERTS"]) == ("64", "0")
    odd = {"E4B_EXPERT_ADAPTER", "ALPHA", "TRAIN_EXPERTS"}                # all that differs between the designs
    assert all({k: v for k, v in s.items() if k not in odd} == {k: v for k, v in own.items() if k not in odd} for s in (small, fixed, none))


def test_the_package_reads_every_registered_design():
    pytest.importorskip("torch")
    from experts4bit_qlora.lora import expert_adapter_design
    for design, spec in rule.DESIGNS.items():
        for size in (*rule.GRID, *rule.BEYOND.values()):
            d = expert_adapter_design(rule.settings(rule.name(design, size, 1)).get("E4B_EXPERT_ADAPTER", ""))
            assert d is None if spec is None else (d.r, d.groups, d.freeze_a, d.scale * d.r) == (*spec, size)


# ---- the verdicts, through the driver ----------------------------------------------------------------------------------
def test_everything_as_good(world):
    w = world(full=True)
    assert w.run() == {"small": "AS_GOOD", "fixed": "AS_GOOD"} and w.code == 0
    assert w.jobs == [*FIRST, *LATER, *FIXED] and len(w.jobs) == 18
    assert w.doc["next"] is None and w.doc["runs"]["small-16-1"]["test"] and w.doc["runs"]["small-4-1"]["test"] is None
    a = w.doc["answers"]["small"]
    assert a["small_minus_own"]["mean"] == pytest.approx(0.002, abs=1e-5) and a["none_minus_own"]["mean"] == pytest.approx(0.14, abs=1e-5)


@pytest.mark.parametrize("kw,verdict,runs", [
    (dict(base={"none": 0.969}), "CANNOT_TELL", 7),                                        # the attention adapters alone do it
    (dict(base={"none": 0.9799}), "CANNOT_TELL", 7), (dict(base={"none": 0.9801}), "AS_GOOD", 13),
    (dict(base={"none": 0.985}, se={"none": 0.0026}), "CANNOT_TELL", 7),
    (dict(base={"none": 0.985}, se={"none": 0.0024}), "AS_GOOD", 13),
    (dict(base={"small": 0.9701}), "NOT_SHOWN", 9),
    (dict(base={"small": 0.9699}), "AS_GOOD", 13),
    (dict(by_rep={("small", 2): 0.0081}), "NOT_SHOWN", 11),
    (dict(by_rep={("small", 3): 0.0081}), "NOT_SHOWN", 13),
    (dict(se={"small": 0.0041}), "NOT_SHOWN", 13),                                         # 0.002 worse
    (dict(se={"small": 0.0039}), "AS_GOOD", 13),
    (dict(base={"small": 0.90}), "AS_GOOD", 13),
    (dict(by_rep={("own", 3): 0.0099}), "AS_GOOD", 13),
])
def test_the_rule(world, kw, verdict, runs):
    w = world(**kw)
    assert w.run()["small"] == verdict, w.doc["answers"]
    assert w.code == 0
    assert w.jobs[:runs] == [*FIRST, *LATER][:runs] and (len(w.jobs) == runs or w.jobs[runs].startswith("fixed"))


@pytest.mark.parametrize("kw", [
    dict(base={"small": 0.9695}, by_rep={("own", 3): 0.03}),                               # 0.0095, 0.0095, then an odd reference
    dict(by_rep={("own", 2): 0.0101}), dict(by_rep={("small", 3): -0.0101}), dict(by_rep={("own", 1): 0.0101}),
])
def test_replicates_that_disagree_read_nothing(world, kw):
    w = world(**kw)
    assert w.run()["small"] == "UNTESTED" and w.code == 3 and "failed" not in w.doc
    a = w.doc["answers"]["small"]
    assert a["why"] == "its replicates disagree" and len(a["small_minus_own"]["each"]) == 3 and max(a["small_minus_own"]["each"]) <= rule.MARGIN


@pytest.mark.parametrize("last,verdict", [(-0.0001, "AS_GOOD"), (0.0001, "UNTESTED")])
def test_a_design_that_is_never_worse_may_be_better_by_uneven_amounts(world, last, verdict):
    w = world(base={"small": 0.96}, by_rep={("small", 1): -0.03, ("small", 2): -0.015, ("small", 3): last})
    assert w.run()["small"] == verdict, w.doc["answers"]


def test_one_row_with_no_loss_is_a_reading(world):
    def zero(job, doc):
        doc["choose"][3] = 0.0
        if doc["test"]:
            doc["test"][3] = 0.0
        return doc
    assert world(break_=zero).run()["small"] == "AS_GOOD"


def test_a_block_that_is_hard_for_both_designs_is_no_disagreement(world):
    assert world(by_rep={("own", 2): 0.03, ("small", 2): 0.03}).run()["small"] == "AS_GOOD"


UP = {4: 0.06, 16: 0.03, 64: 0.0, 256: 0.02, 1: 0.1}
UP_ON = {**UP, 256: -0.02}
DOWN_ON = {1: -0.02, 4: 0.0, 16: 0.03, 64: 0.06, 256: 0.1}


def test_an_end_of_the_grid_gets_one_more_size(world):
    w = world(by_size={"own": UP, "small": {**DOWN_ON, 1: 0.01}})
    assert w.run()["small"] == "AS_GOOD"
    assert w.jobs[:6] == ["own-16-1", "none-16-1", "small-16-1", "own-4-1", "own-64-1", "own-256-1"]
    assert w.jobs[8:11] == ["small-4-1", "small-64-1", "small-1-1"]
    a = w.doc["answers"]["small"]
    assert (a["own"]["size"], a["small"]["size"], a["own"]["bracketed"]) == (64, 4, True) and "small-4-2" in w.jobs and "own-64-2" in w.jobs


@pytest.mark.parametrize("sizes", [UP_ON, DOWN_ON])
@pytest.mark.parametrize("design,base,verdict,runs", [
    ("own", {}, "UNTESTED", 6), ("none", {}, "UNTESTED", 8), ("none", {"none": 0.97}, "CANNOT_TELL", 8), ("small", {}, "AS_GOOD", 14), ("small", {"small": 1.0}, "UNTESTED", 10)])
def test_a_design_still_improving_at_the_last_size_is_not_judged_by_it(world, sizes, design, base, verdict, runs):
    w = world(by_size={design: sizes}, base=base)
    assert w.run()["small"] == verdict and w.doc["answers"]["small"][design]["bracketed"] is False
    assert w.jobs[runs:runs + 1] in ([], ["fixed-16-1"]) and (w.code == 0) is (verdict != "UNTESTED")


@pytest.mark.parametrize("kw,verdict", [(dict(base={"fixed": 0.9701}), "NOT_SHOWN"), (dict(by_rep={("fixed", 3): 0.009}), "NOT_SHOWN"),
                                        (dict(base={"small": 1.0}), "AS_GOOD"), (dict(by_size={"fixed": UP_ON}, base={"fixed": 1.0}), "UNTESTED")])
def test_the_second_question_has_the_same_rule(world, kw, verdict):
    w = world(**kw)
    assert w.run()["fixed"] == verdict and w.code == 0


# ---- time -------------------------------------------------------------------------------------------------------------
def test_it_stops_before_a_run_that_does_not_fit(world, monkeypatch):
    w = world()
    clock = [0.0]
    monkeypatch.setattr(runner.time, "time", lambda: clock[0])
    real, given = w.start, []

    def start(args, job, timeout):
        given.append(timeout)
        real(args, job, timeout)
        clock[0] += 300.0
    args = types.SimpleNamespace(out=w.out, snapshot=None, deadline=rule.RESERVE + 7 * 300 + 344)
    assert runner.run(args, launch=launch, start=start) == 3
    doc = json.loads((w.out / "verdict.json").read_text())
    assert w.jobs == FIRST[:7] and doc["verdict"] == "UNTESTED" and doc["next"] == FIRST[7]                # 344 s left, 345 set aside
    assert given == [900, 900, 900, 900, 900, 900, 644]             # a run that hangs is stopped, and never later than the box
    assert rule.patience({}) == 900 and rule.patience({"own-16-1": {"wall_s": 400.0}, "own-4-1": {"wall_s": 300.0}}) == 1200
    assert doc["stop"] == {"job": FIRST[7], "left_s": 344.0, "need_s": pytest.approx(345.0)}


def test_no_first_run_without_its_time_and_no_second_question_that_cannot_finish(world):
    w = world()
    assert w.run(seconds=rule.FIRST_S - 5) == dict.fromkeys(rule.QUESTIONS, "UNTESTED") and w.jobs == [] and w.code == 3
    runs = {j: {"wall_s": 300.0} for j in FIRST}
    assert rule.price("fixed-16-1", runs) == pytest.approx(1.15 * 300 * 7)                # its grid, and two replicates of two designs
    runs.update({j: {"wall_s": 300.0} for j in LATER})
    assert rule.price("fixed-16-1", runs) == pytest.approx(1.15 * 300 * 5)
    runs["none-4-1"] = {"wall_s": 480.0}                                                  # one slow run among the thirteen
    assert rule.price("fixed-4-1", runs) == rule.price("small-16-2", runs) == pytest.approx(1.15 * 480)
    assert rule.price("fixed-16-1", runs) == pytest.approx(1.15 * 5 * (12 * 300 + 480) / 13)


def test_no_time_for_the_second_question_leaves_the_first_ones_answer(world, monkeypatch):
    w = world()
    clock = [0.0]
    monkeypatch.setattr(runner.time, "time", lambda: clock[0])
    real = w.start

    def start(args, job, timeout):
        real(args, job, timeout)
        clock[0] += 300.0
    args = types.SimpleNamespace(out=w.out, snapshot=None, deadline=rule.RESERVE + 13 * 300 + 5 * 345 - 1)
    assert runner.run(args, launch=launch, start=start) == 0
    doc = json.loads((w.out / "verdict.json").read_text())
    assert (doc["verdict"], doc["answers"]["fixed"]["verdict"], doc["stop"]["job"]) == ("AS_GOOD", "UNTESTED", "fixed-16-1")


# ---- evidence that is missing, broken or not a number -----------------------------------------------------------------
def poison(*where):
    def f(doc, value):
        for k in where[:-1]:
            doc = doc[k]
        doc[where[-1]] = value
    return f


BAD = [
    (poison("test", 7), float("nan")), (poison("test", 7), float("inf")), (poison("test", 7), None), (poison("test", 7), "0.9"),
    (poison("choose", 0), float("nan")), (poison("test"), []), (poison("test"), spread(0.9, 63)), (poison("choose"), None),
    (poison("steps", 3, "loss"), float("nan")), (poison("steps", 3, "grad_norm"), float("inf")), (poison("steps"), []),
    (poison("validation", "20"), float("nan")), (poison("validation", "0"), "nan"), (poison("reload_validation"), 0.97),
    (poison("reload_validation"), float("nan")), (poison("selected_step"), 50), (poison("adapters", "scaling"), [2.0]),
    (poison("adapters", "slots"), [7]), (poison("adapters", "zero_b"), False), (poison("path", "trainable_params"), 1),
    (poison("path", "fused", "patched"), 39), (poison("path", "oom_backoffs"), 1), (poison("path", "fast_train"), False),
    (poison("settings", "LR"), "1e-4"), (poison("rows", "test", "sha256"), "f" * 64), (poison("rows", "test", "n"), 63),
    (poison("rows", "choose", "sha256"), "f" * 64), (poison("attention_sha256"), "f" * 64), (poison("rehearsal"), True),
    (poison("job"), "own-16-2"), (poison("schema"), "ead/0"), (poison("wall_s"), float("nan")), (poison("rows"), None), (poison("test"), None),
    (poison("path", "train_experts"), False), (poison("settings", "TRAIN_EXPERTS"), "0"),
    (poison("head"), "b" * 40), (poison("head"), None), (poison("package_sha256"), "0" * 64), (poison("choose"), [0.9] * 16),
    (poison("test"), [0.9] * 64), (poison("test"), [0.0] * 64),
]


@pytest.mark.parametrize("job", ["small-16-1", "own-16-3"])
@pytest.mark.parametrize("k", range(len(BAD)))
def test_a_broken_run_reads_untested_and_stops_the_box(world, k, job):
    spoil, value = BAD[k]
    if spoil is BAD[29][0] and job == "own-16-3":
        value = "own-16-1"

    def break_(name, doc):
        if name == job:
            spoil(doc, value)
        return doc
    w = world(break_=break_)
    got = w.run()
    # A run without test losses is a step size that lost, until it is the one chosen: seen at the end of the sweep. Another
    # attention draw in the replicate's first run is seen when its second differs.
    caught = {(33, "small-16-1"): "small-64-1", (27, "own-16-3"): "small-16-3"}.get((k, job), job)
    assert set(got.values()) == {"UNTESTED"} and w.code == 3 and w.jobs[-1] == caught, w.doc
    assert w.doc["failed"] == caught
    if caught == "small-64-1":
        assert "small: the chosen step size has no test losses" in w.doc["answers"]["small"]["why"]


@pytest.mark.parametrize("what", ["adapter_sha256", "choose", "test"])
def test_a_run_that_repeats_another_reads_nothing(world, what):
    first = {}

    def copy(job, doc):
        first.setdefault(what, doc[what])
        if job == "small-16-2":
            doc[what] = first[what]
        return doc
    w = world(break_=copy)
    assert w.run()["small"] == "UNTESTED" and w.code == 3 and w.doc["failed"] == "small-16-2" and "as own-16-1" in w.doc["answers"]["small"]["why"]


@pytest.mark.parametrize("raw", ["", "{", "[]", "null", "\x00"])
def test_junk_reads_untested(world, raw, tmp_path):
    w = world()
    w.run()
    (w.out / "runs" / "small-16-2.json").write_text(raw)
    doc = rule.reduce_dir(w.out)
    assert doc["verdict"] == "UNTESTED" and rule.exit_code(doc) == 3


def test_every_file_is_needed_and_none_is_spare(world):
    w = world()
    w.run()
    files = [*sorted((w.out / "runs").glob("*.json")), w.out / "launch.json"]
    assert len(files) == 19
    for f in files:
        kept = f.read_bytes()
        f.unlink()
        whose = [q for q in rule.QUESTIONS if f.stem.startswith(q)] or list(rule.QUESTIONS)     # a question's own run, or a shared one
        for _ in range(2):                                              # gone, then a link in its place
            verdicts = {q: a["verdict"] for q, a in rule.reduce_dir(w.out)["answers"].items()}
            assert all(verdicts[q] == "UNTESTED" for q in whose), (f, verdicts)
            if not f.is_symlink():
                f.symlink_to("/dev/null")
        f.unlink()
        f.write_bytes(kept)
    assert rule.reduce_dir(w.out)["verdict"] == "AS_GOOD"
    (w.out / "runs" / "own-256-1.json").write_text(json.dumps(a_run("own-256-1", 0.9)))
    assert set(a["verdict"] for a in rule.reduce_dir(w.out)["answers"].values()) == {"UNTESTED"}


@pytest.mark.parametrize("job", ["own-16-1", "none-4-1", "small-16-3", "fixed-16-2"])
@pytest.mark.parametrize("silent", [False, True])
def test_a_crash_or_a_process_without_evidence_exits_non_zero(world, job, silent):
    w = world(**({"break_": lambda name, doc: None if name == job else doc} if silent else {"crash": job}))
    got = w.run()
    assert w.code == 3 and w.jobs[-1] == job and w.doc["failed"] == job
    assert got == {"small": "AS_GOOD" if job.startswith("fixed") else "UNTESTED", "fixed": "UNTESTED"}


@pytest.mark.parametrize("flat,last", [("own-16-1", "own-64-1"), ("own-16-2", "own-16-2"), ("own-16-3", "own-16-3")])
def test_a_reference_that_did_not_learn_reads_nothing(world, flat, last):
    def spoil(job, doc):
        if job == flat:
            doc["validation"]["0"] = 1.0
        return doc
    w = world(break_=spoil)
    assert set(w.run().values()) == {"UNTESTED"} and w.jobs[-1] == last and w.code == 3
    assert "did not learn" in w.doc["answers"]["small"]["why"]


@pytest.mark.parametrize("bad", [dict(tree="other"), dict(package_sha256=""), dict(gpu="NVIDIA L40S"), dict(head="main"), dict(versions={})])
def test_a_launch_off_its_pins_reads_untested_whatever_the_runs_say(world, bad):
    w = world()
    w.run()
    (w.out / "launch.json").write_text(json.dumps(dict(launch(), schema=rule.SCHEMA, **bad)))
    doc = rule.reduce_dir(w.out)
    assert set(a["verdict"] for a in doc["answers"].values()) == {"UNTESTED"} and rule.exit_code(doc) == 3


def test_a_refused_launch_runs_nothing(world):
    w = world()

    def refuse(snapshot):
        raise rule.Bad("not the registered tree")
    args = types.SimpleNamespace(out=w.out, snapshot=None, deadline=10**11)
    assert runner.run(args, launch=refuse, start=w.start) == 3 and w.jobs == []
    assert json.loads((w.out / "verdict.json").read_text())["verdict"] == "UNTESTED"


def test_the_launch_check_reads_the_box(tmp_path, monkeypatch):
    """The real ``launch``: the package imported here, with git, the card and the installed versions answered for it."""
    torch = pytest.importorskip("torch")
    from importlib import metadata

    from bench.lin import lin_measure as lin
    git, box = {"status": "", "merge-base": PINS["main"]}, {"card": "NVIDIA H100 NVL"}
    versions = rule.PINS["versions"]
    snap = tmp_path / rule.PINS["revision"]
    snap.mkdir()
    (snap / "config.json").write_text("{}")
    import experts4bit_qlora  # noqa: F401  (before the stand-ins below)
    pins = dict(PINS, package_sha256=lin.files_digest(ROOT / "experts4bit_qlora")[0], config_sha256=runner.sha(snap / "config.json"))
    monkeypatch.setattr(runner.subprocess, "run", lambda cmd, **k: types.SimpleNamespace(
        stdout=git.get(cmd[1], PINS["tree"] if ":" in cmd[2] else "a" * 40)))
    monkeypatch.setattr(torch, "__version__", versions["torch"])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: box["card"])
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(total_memory=1))
    monkeypatch.setattr(metadata, "version", lambda k: versions[k])
    monkeypatch.setattr(metadata, "distribution", lambda k: types.SimpleNamespace(
        read_text=lambda f: json.dumps({"vcs_info": {"commit_id": rule.PINS["kernel"] if box.get("kernel") is None else box["kernel"]}})))
    monkeypatch.setattr(rule, "PINS", pins)
    doc = runner.launch(snap)
    assert all(doc[k] == v for k, v in pins.items()) and doc["head"] == "a" * 40
    box["card"] = "NVIDIA A100"
    with pytest.raises(rule.Bad, match="head or card"):
        runner.launch(snap)
    box.update(card="NVIDIA H100 NVL", kernel=pins["kernel"])
    for k in pins:
        monkeypatch.setattr(rule, "PINS", dict(pins, **{k: dict(versions, triton="0") if k == "versions" else "another"}))
        with pytest.raises(rule.Bad, match=f"registered {k}$"):
            runner.launch(snap)
    monkeypatch.setattr(rule, "PINS", pins)
    git["status"] = " M experts4bit_qlora/lora.py"
    with pytest.raises(rule.Bad, match="has changes"):
        runner.launch(snap)


def test_an_empty_pin_refuses_every_launch(tmp_path):
    """As the file stands until the maintainer names the head."""
    (tmp_path / "launch.json").write_text(json.dumps(dict(rule.PINS, schema=rule.SCHEMA, head="a" * 40, gpu="NVIDIA H100 NVL")))
    (tmp_path / "runs").mkdir()
    doc = rule.reduce_dir(tmp_path)
    assert doc["verdict"] == "UNTESTED" and ("not the registered" in doc["answers"]["small"]["why"]) is (not all(rule.PINS.values()))


def test_the_reducer_alone_exits_as_the_driver_does(world):
    w = world()
    w.run()
    env = {"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, "-m", "bench.ead.ead_reduce", str(w.out)], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 3 or all(rule.PINS.values())                   # the real pins are empty, or not this fixture's
    assert json.loads(r.stdout)["verdict"] == "UNTESTED"


def test_held_out_rows_are_distinct_and_the_choice_rows_are_lin50s():
    def encode(tokenizer, split):
        lo, _, hi = split[6:-1].partition(":")
        lo, hi = int(lo or 0), int(hi)
        return [{"input_ids": [repeat.get(i, i), 7], "labels": [-100, 7]} for i in range(lo, hi)]
    repeat = {2065: 5, 2070: 2001, 2071: 2069, 2601: 2600, 2602: 4100, 2603: 7999, 2604: 2066, 2605: 11}
    got = {}
    for rep in rule.SEEDS:
        r = runner.Rows(encode, rep)
        r(None, rule.BLOCKS[1])
        r(None, "train[2000:2064]")
        assert set(r.record) == {rule.BLOCKS[rep], "train[2000:2064]", "choose", "test"}
        got[rep] = [[x["input_ids"][0] for x in r.data[k]] for k in ("choose", "test")]
    assert got[1] == got[2] == got[3]
    choose, test = got[1]
    assert choose[:7] == [2064, 2066, 2067, 2068, 2069, 2072, 2073] and len(choose) == 256        # LIN50's own rule, block 1 and validation
    assert test[:2] == [2600, 2606] and len(test) == len(set(test)) == 1024 and not set(test) & set(choose)
    assert set(rule.KNOWN) == {*rule.BLOCKS.values(), "train[2000:2064]", "choose", "test"}      # every list of rows is pinned
    with pytest.raises(ValueError):
        runner.Rows(encode, 1)(None, "train[:100]")
