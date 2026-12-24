# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""RSM's verdict from made-up evidence, and every fault it has to see (bench/rsm). No model, no torch."""
import copy
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from bench.rsm import rsm_reduce as R  # noqa: E402

TENSORS = ("a", "b")


def sha(*parts):
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def state(run, step, rows):
    """What the trainer holds after ``step``. ``run`` names the arithmetic it followed; the start is everyone's."""
    who = run if step else "all"
    return {"weights": sha(who, step), "optimizer": sha(who, step, "o"), "schedule": sha(step), "rng_cpu": sha("cpu"),
            "rng_cuda": sha(who if step else 0, step, "r"), "step": step, "rows": rows, "budget": 1024, "tokens": 100 * step,
            "ema": 2.0 - step / 100 if step else None, "best": 1.5 if step >= 8 else None, "eval_before": 3.0}


def evidence(same=False, det_same=True, apart=0.2, resumed=0.2, control=0.8, wobble=0.01):
    """The files of a whole run: ``same`` makes the stock runs bit-identical, else ``apart`` and so on are their distances."""
    events, procs = {}, []
    for name, (path, source, first, kill) in R.ARMS.items():
        alike = same if path == "stock" else det_same
        run = path if alike and name != "X" else name
        ev = [{"kind": "start", "name": name, "token": sha(name)[:32], "resumes": bool(source), "code": dict(R.CODE),
               "settings": {**R.SETTINGS, **R.PATHS[path], **({"LR": R.REFUSED_LR} if name == "REFUSE" else {})}}]
        events[name] = ev
        procs.append({"name": name, "rc": 137 if kill else 1 if name == "REFUSE" else 0, "seconds": 60})
        if name == "REFUSE":
            files = {"resume.pt": sha("file")}
            ev.append({"kind": "refused", "loaded": False, "before": files, "after": dict(files),
                       "message": "RESUME_FROM is from a different run:\n  setting LR: snapshot 0.0002, this run 0.0003"})
            continue
        held = state(path if alike else source, first, 11 * first) if source else state(run, 0, 0)
        shift = 0 if name != "X" else -first
        if name == "X":
            held["rows"] = 0
        if source:
            ev.append({"kind": "restore", "state": copy.deepcopy(held)})
        ev.append({"kind": "begin", "state": held, "base": sha("base"), "dropout": R.DROPOUT, "tensors": 2, "cuda_states": 1,
                   "train_rows": 160})
        last = kill[0] if kill else R.STEPS
        bump = 0 if alike else wobble * (1 + sum(map(ord, name)) % 3)
        i = 0
        for step in range(first + 1, last + 1):
            for micro in range(1, R.ACCUM + 1):
                if kill == (step, micro):
                    break
                ev.append({"kind": "batch", "i": i, "step": step, "rows": 5, "sha256": sha("batch", step + shift, micro)})
                ev.append({"kind": "loss", "loss": 2.0 - step / 100 + bump * (1 if step % 2 else -1)})
                i += 1
            else:
                if step % R.SAVE_EVERY == 0 and kill != (step, "save"):
                    rows = 11 * (step + shift)
                    ev.append({"kind": "save", "state": state(run, step, rows), "written": True, "seconds": 0.5, "bytes": 9, "peak_before": 5,
                               "peak_after": 6})
        ev.append({"kind": "kill", "at": list(kill)} if kill else
                  {"kind": "end", "adapter": ev[-1]["state"]["weights"], "peak": 7, "seconds": 50.0})
    paths = {}
    for path, names in R.FINAL.items():
        alike = same if path == "stock" else det_same
        last = {n: next(e for e in events[n] if e["kind"] == "end")["adapter"] for n in names}

        def ssd(a, b):
            d = 0 if last[a] == last[b] else control if "X" in (a, b) else apart if (a, b) == names[:2] else resumed
            return {t: d * d * 4 / 2 for t in TENSORS}
        paths[path] = {"adapters": last, "init": state("", 0, 0)["weights"], "update": {t: 2.0 for t in TENSORS},
                       "pairs": {f"{a}-{b}": ssd(a, b) for a, b in R.pairs_of(path)}}
    pins = {"versions": dict(R.VERSIONS), "gnf4": R.GNF4_SHA, "code": dict(R.CODE), "config_sha256": R.CONFIG_SHA256, "revision": R.REVISION,
            "data_sha256": R.DATA_SHA256, "e4b": "a" * 40, "e4b_asked": "a" * 40, "card": "a card", "card_gib": 23.6}
    return {"events": events, "processes": procs, "measure": {"paths": paths}, "pins": pins}


def write(root, ev):
    (root / "events").mkdir(parents=True)
    for n, rows in ev["events"].items():
        (root / "events" / f"{n}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "processes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ev["processes"]))
    for k in ("measure", "pins"):
        (root / f"{k}.json").write_text(json.dumps(ev[k]))
    return root


def reads(root, ev):
    v = R.reduce(write(root, ev))
    return v["verdict"], v.get("stock", {}).get("read"), v.get("det", {}).get("read"), v


@pytest.mark.parametrize("case,want", [
    ({}, ("RESUMES", "CLOSE", "IDENTICAL")),
    ({"same": True}, ("RESUMES", "IDENTICAL", "IDENTICAL")),
    ({"det_same": False}, ("RESUMES", "CLOSE", "UNTESTED")),
    ({"resumed": 0.299}, ("RESUMES", "CLOSE", "IDENTICAL")),
    ({"resumed": 0.301}, ("NOT_CLOSE", "NOT_CLOSE", "IDENTICAL")),
    ({"apart": 0.51, "resumed": 0.1, "control": 2.0}, ("UNTESTED", "UNTESTED", "IDENTICAL")),     # never a wider bar
    ({"control": 0.29}, ("UNTESTED", "UNTESTED", "IDENTICAL")),
])
def test_verdicts(tmp_path, case, want):
    got = reads(tmp_path / "r", evidence(**case))
    assert got[:3] == want, got[3]


def test_held_out_losses_are_not_compared_between_runs(tmp_path):
    ev = evidence(same=True)
    for e in ev["events"]["W2"] + ev["events"]["D2"]:
        if "state" in e:
            e["state"].update(eval_before=3.1, best=e["state"]["best"] and 1.6)
    assert reads(tmp_path / "r", ev)[:3] == ("RESUMES", "IDENTICAL", "IDENTICAL")


def test_losses_too_far_apart(tmp_path):
    ev = evidence()
    for e in ev["events"]["B2"]:
        if e["kind"] == "loss":
            e["loss"] += 1.0
    assert reads(tmp_path / "r", ev)[0] == "NOT_CLOSE"


def test_without_the_deterministic_runs(tmp_path):
    ev = evidence()
    for n in ("D1", "D2", "E1", "E2"):
        del ev["events"][n]
    ev["processes"] = ev["processes"][:8]
    del ev["measure"]["paths"]["det"]
    assert reads(tmp_path / "r", ev)[:3] == ("RESUMES", "CLOSE", "UNTESTED")


def of(ev, name, kind, i=0):
    return [e for e in ev["events"][name] if e["kind"] == kind][i]


def setter(name, kind, *path, value, i=0):
    def fault(ev):
        o = of(ev, name, kind, i)
        for k in path[:-1]:
            o = o[k]
        o[path[-1]] = value(o[path[-1]]) if callable(value) else value
    return fault


OTHER = sha("something else")
BROKEN = {
    **{f"live {k}": setter("A2", "begin", "state", k, value=OTHER) for k in R.DIGESTS},
    **{f"file {k}": setter("B2", "restore", "state", k, value=OTHER) for k in R.DIGESTS},
    "live rows": setter("A2", "begin", "state", "rows", value=0),
    "live budget": setter("A2", "begin", "state", "budget", value=512),
    "live tokens": setter("A2", "begin", "state", "tokens", value=1),
    "live ema": setter("A2", "begin", "state", "ema", value=0.1),
    "live best": setter("B2", "begin", "state", "best", value=None),
    "live eval_before": setter("A2", "begin", "state", "eval_before", value=0.1),
    "base": setter("B2", "begin", "base", value=OTHER),
    "a batch after the resume": setter("A2", "batch", "sha256", value=OTHER, i=7),
    "the last batch": setter("B2", "batch", "sha256", value=OTHER, i=-1),
    "the refusal loaded the model": setter("REFUSE", "refused", "loaded", value=True),
    "the refusal changed a file": setter("REFUSE", "refused", "after", "resume.pt", value=OTHER),
    "the refusal names another field": setter("REFUSE", "refused", "message", value=lambda m: m.replace("LR", "SEQ")),
    "the refusal names two": setter("REFUSE", "refused", "message", value=lambda m: m + "\n  setting SEQ: snapshot 1, this run 2"),
    "resumed at another step": setter("A2", "begin", "state", "step", value=0),
    "the file of another step": setter("B2", "restore", "state", "step", value=12),
    "a deterministic batch": setter("E2", "batch", "sha256", value=OTHER),
    "a deterministic state": setter("E2", "begin", "state", "rng_cuda", value=OTHER),
}


@pytest.mark.parametrize("fault", BROKEN)
def test_a_resume_that_is_not_whole_is_broken(tmp_path, fault):
    ev = evidence()
    BROKEN[fault](ev)
    got = reads(tmp_path / "r", ev)
    assert got[0] == "BROKEN", got[3]


@pytest.mark.parametrize("where", ["begin", "restore"])
@pytest.mark.parametrize("field", [*R.DIGESTS, "step", "rows", "budget", "tokens", "ema"])
@pytest.mark.parametrize("names", [("A2", "B2", "X"), ("A2", "B2", "X", "E2")])
def test_a_fault_in_every_resume_is_broken_not_void(tmp_path, field, where, names):
    """The control resumes through the same code: what breaks every resume breaks it too, and that is the likeliest real defect."""
    ev = evidence()
    for n in names:
        of(ev, n, where)["state"][field] = OTHER if field in R.DIGESTS else 0.5 if field == "ema" else 1
    got = reads(tmp_path / "r", ev)
    assert got[:2] == ("BROKEN", "BROKEN") and f"A2: {field}" in " ".join(got[3]["stock"]["why"]), got[3]


@pytest.mark.parametrize("damage,want", [
    (lambda ev: ev["events"].pop("E2"), ("RESUMES", "CLOSE", "VOID")),
    (lambda ev: [ev["events"].pop(n) for n in ("D1", "D2", "E1", "E2")], ("RESUMES", "CLOSE", "VOID")),      # they ran, and left nothing
    (lambda ev: ev["events"].update(D2=[]), ("RESUMES", "CLOSE", "VOID")),
    (lambda ev: (ev["events"].pop("E2"), ev["events"].update(W2=copy.deepcopy(ev["events"]["W1"])),
                 ev["events"]["W2"][0].update(name="W2")), ("VOID", "CLOSE", "VOID")),
    (lambda ev: (ev["events"].pop("E2"), ev["events"].update(W3=[{"kind": "start", "token": "z"}])), ("VOID", "CLOSE", "VOID")),
])
def test_an_unread_fused_path_neither_decides_nor_hides_foreign_evidence(tmp_path, damage, want):
    ev = evidence()
    damage(ev)
    if want[0] == "VOID" and "W3" not in ev["events"]:                 # the copy's distances, so that nothing but its token gives it away
        part = ev["measure"]["paths"]["stock"]
        part["adapters"]["W2"] = part["adapters"]["W1"]
        part["pairs"]["W1-W2"] = {t: 0.0 for t in TENSORS}
    got = reads(tmp_path / "r", ev)
    assert (got[0], got[2]) == (want[0], want[2]), got[3]
    assert want[0] == "VOID" or got[1] == want[1], got[3]


@pytest.mark.parametrize("source,resumed,step,want", [("B1", "B2", 12, ("VOID", "VOID", "IDENTICAL")), ("A1", "A2", 0, ("VOID", "VOID", "IDENTICAL")),
                                                      ("E1", "E2", 8, ("RESUMES", "CLOSE", "VOID"))])
def test_a_snapshot_the_box_could_not_write_is_not_the_resumes_fault(tmp_path, source, resumed, step, want):
    """The trainer keeps the last good snapshot and the resume starts from it, as it promises: a fault of the box, never BROKEN."""
    ev = evidence()
    of(ev, source, "save", -1)["written"] = False
    for kind in ("restore", "begin"):
        of(ev, resumed, kind)["state"]["step"] = step
    got = reads(tmp_path / "r", ev)
    assert got[:3] == want, got[3]


@pytest.mark.parametrize("a,b", [("A2", "W1"), ("A2", "B2"), ("B2", "X")])
def test_evidence_under_another_name_is_void(tmp_path, a, b):
    ev = evidence()
    ev["events"][a], ev["events"][b] = ev["events"][b], ev["events"][a]
    assert reads(tmp_path / "r", ev)[0] == "VOID"


@pytest.mark.parametrize("path,name", [("stock", "A2"), ("stock", "B2"), ("det", "E2")])
def test_identical_whole_runs_leave_no_room(tmp_path, path, name):
    ev = evidence(same=True)
    of(ev, name, "save", -1)["state"]["optimizer"] = OTHER
    assert reads(tmp_path / "r", ev)[0] == "BROKEN"


def test_a_control_that_ends_like_the_whole_runs_tests_nothing(tmp_path):
    ev = evidence(same=True)
    w = of(ev, "W1", "end")["adapter"]
    of(ev, "X", "end")["adapter"] = of(ev, "X", "save", -1)["state"]["weights"] = ev["measure"]["paths"]["stock"]["adapters"]["X"] = w
    for k, row in ev["measure"]["paths"]["stock"]["pairs"].items():
        if "X" in k:
            row.update(a=0.0, b=0.0)
    assert reads(tmp_path / "r", ev)[0] == "UNTESTED"


def test_whole_runs_that_differ_only_outside_their_adapters(tmp_path):
    ev = evidence(same=True)
    of(ev, "W2", "save", -1)["state"]["optimizer"] = OTHER
    assert reads(tmp_path / "r", ev)[0] == "UNTESTED"


def test_a_void_reference_path_comes_before_a_broken_fused_one(tmp_path):
    ev = evidence()
    of(ev, "X", "begin")["state"]["tokens"] = 1
    of(ev, "E2", "begin")["state"]["rng_cuda"] = OTHER
    assert reads(tmp_path / "r", ev)[:3] == ("VOID", "VOID", "BROKEN")


def drop(name, kind, i=0):
    return lambda ev: ev["events"][name].remove(of(ev, name, kind, i))


def swap(name, i, j):
    def fault(ev):
        rows = ev["events"][name]
        rows[i], rows[j] = rows[j], rows[i]
    return fault


def pins(key, value):
    return lambda ev: ev["pins"].update({key: value})


def measured(*path, value):
    def fault(ev):
        o = ev["measure"]["paths"]["stock"]
        for k in path[:-1]:
            o = o[k]
        o[path[-1]] = value
    return fault


VOID = {
    **{f"no {n}": (lambda n: lambda ev: ev["events"].pop(n))(n) for n in R.ARMS if R.ARMS[n][0] == "stock"},
    "no exit code": lambda ev: ev["processes"].pop(3),
    "an exit code twice": lambda ev: ev["processes"].insert(1, ev["processes"][0]),
    "an unregistered process": lambda ev: ev["processes"].append({"name": "W3", "rc": 0, "seconds": 1}),
    "a kill that was no kill": lambda ev: ev["processes"][2].update(rc=0),
    "a crash": lambda ev: ev["processes"][0].update(rc=1),
    "a refused run that ran": lambda ev: ev["processes"][3].update(rc=0),
    "a boolean exit code": lambda ev: ev["processes"][0].update(rc=False),
    "a file copied for another": lambda ev: ev["events"].update(W2=copy.deepcopy(ev["events"]["W1"])),
    "a file copied and renamed": lambda ev: (ev["events"].update(W2=copy.deepcopy(ev["events"]["W1"])), ev["events"]["W2"][0].update(name="W2")),
    "a token shared across the paths": lambda ev: ev["events"]["D1"][0].update(token=ev["events"]["W1"][0]["token"]),
    "an unregistered file": lambda ev: ev["events"].update(W3=[{"kind": "start", "token": "z"}]),
    "another setting": setter("W2", "start", "settings", "LR", value="3e-4"),
    "a numeric setting": setter("W2", "start", "settings", "STEPS", value=24),
    "another trainer": setter("A2", "start", "code", "train.py", value=OTHER),
    "a fresh run called resumed": setter("W2", "start", "resumes", value=True),
    "a missing batch": drop("W1", "batch", 3), "a missing loss": drop("A2", "loss", 3), "a missing snapshot": drop("A1", "save"),
    "a missing kill": drop("A1", "kill"), "a missing end": drop("W1", "end"), "no restore": drop("A2", "restore"),
    "a repeated loss": lambda ev: ev["events"]["W1"].insert(5, of(ev, "W1", "loss")),
    "events out of order": swap("W1", 2, 3),
    "an event after the kill": lambda ev: ev["events"]["A1"].append({"kind": "end"}),
    "out of memory": lambda ev: ev["events"]["W1"].insert(4, {"kind": "oom", "budget": 1024}),
    "a NaN loss": setter("W1", "loss", "loss", value=float("nan"), i=2), "an infinite loss": setter("A2", "loss", "loss", value=float("inf")),
    "a loss as text": setter("W1", "loss", "loss", value="2.0"), "a boolean loss": setter("W1", "loss", "loss", value=True),
    "a batch out of its place": setter("W1", "batch", "i", value=7), "a batch without a digest": setter("W1", "batch", "sha256", value=None, i=5),
    "an empty batch": setter("W2", "batch", "rows", value=0), "a file under another's name": setter("W2", "start", "name", value="W1"),
    "no token": setter("W1", "start", "token", value=None), "a short token": setter("W1", "start", "token", value="ab"),
    "a running loss as text": setter("W1", "save", "state", "ema", value="2"), "no first held-out loss": lambda ev: [
        of(ev, n, k, i)["state"].update(eval_before=None) for n, k, i in (("A1", "save", 0), ("A2", "restore", 0), ("A2", "begin", 0), ("X", "begin", 0))],
    "a state with one field more": lambda ev: of(ev, "W1", "save")["state"].update(more=1),
    "a base cut short": lambda ev: [of(ev, n, "begin").update(base="ab") for n in ev["events"] if n != "REFUSE"],
    "no trained tensors": lambda ev: [of(ev, n, "begin").update(tensors=0) for n in ev["events"] if n != "REFUSE"],
    "more rows than registered": lambda ev: [of(ev, n, "begin").update(train_rows=161) for n in ev["events"] if n != "REFUSE"],
    "rows trained before the start": lambda ev: [of(ev, n, "begin")["state"].update(rows=5) for n in ("W1", "W2", "A1", "B1")],
    "a peak of null": setter("W1", "end", "peak", value=None), "a negative time": setter("W1", "end", "seconds", value=-1.0),
    "a refusal that says maybe": setter("REFUSE", "refused", "loaded", value="no"),
    "a refusal without files": setter("REFUSE", "refused", "before", value={}),
    "a refusal without a message": setter("REFUSE", "refused", "message", value=None),
    "a refused run that also trained": lambda ev: ev["events"]["REFUSE"].append(of(ev, "W1", "loss")),
    "a control from another state": setter("X", "begin", "state", "optimizer", value=OTHER),
    "a digest cut short": setter("A2", "begin", "state", "weights", value=OTHER[:12]),
    "a digest of null": setter("A2", "begin", "state", "rng_cuda", value=None),
    "a state without a field": lambda ev: of(ev, "A1", "save")["state"].pop("rng_cuda"),
    "a float count": setter("A1", "save", "state", "rows", value=44.0),
    "killed elsewhere": setter("A1", "kill", "at", value=[6, 1]),
    "a snapshot not written": setter("A1", "save", "written", value=False),
    "no dropout": setter("W1", "begin", "dropout", value=0.0),
    "two dropout rates": setter("W1", "begin", "dropout", value=[0.0, 0.1]),
    "no CUDA random state": lambda ev: [of(ev, n, "begin").update(cuda_states=0) for n in ev["events"] if n != "REFUSE"],
    "random states that never move": lambda ev: [e["state"].update(rng_cuda=OTHER) for e in ev["events"]["W1"] if e["kind"] == "save"],
    "another start": setter("W2", "begin", "state", "weights", value=OTHER),
    "another base on a fresh run": setter("W2", "begin", "base", value=OTHER),
    "other rows on a fresh run": setter("W2", "batch", "sha256", value=OTHER, i=9),
    "fewer rows on one run": setter("B2", "begin", "train_rows", value=159),
    "a control that kept its place": setter("X", "begin", "state", "rows", value=44),
    "a control on other rows": setter("X", "batch", "sha256", value=OTHER),
    "a final adapter that is not the last step's": setter("W1", "end", "adapter", value=OTHER),
    "another adapter measured": measured("adapters", "A2", value=OTHER),
    "measured from another start": measured("init", value=OTHER),
    "a pair not measured": lambda ev: ev["measure"]["paths"]["stock"]["pairs"].pop("W1-A2"),
    "a tensor not measured": lambda ev: ev["measure"]["paths"]["stock"]["pairs"]["W1-A2"].pop("a"),
    "a tensor missing everywhere": lambda ev: [d.pop("a") for d in (ev["measure"]["paths"]["stock"]["update"],
                                                                      *ev["measure"]["paths"]["stock"]["pairs"].values())],
    "a NaN distance": measured("pairs", "W1-A2", "a", value=float("nan")),
    "a negative distance": measured("pairs", "W1-A2", "a", value=-1.0),
    "a slightly negative distance": measured("pairs", "W1-A2", "a", value=-0.001),
    "a pair nobody registered": measured("pairs", "W1-W1", value={"a": 0.0, "b": 0.0}),
    "an adapter nobody registered": measured("adapters", "W3", value=OTHER), "a field nobody registered": measured("more", value=1),
    "no distance between different adapters": measured("pairs", "W1-A2", value={"a": 0.0, "b": 0.0}),
    "nothing trained": measured("update", value={"a": 0.0, "b": 0.0}),
    "no measurement": lambda ev: ev.update(measure={"paths": {}}),
    "a measurement of another type": lambda ev: ev.update(measure=[]),
    "a pin of another type": lambda ev: ev.update(pins=[]),
    "another torch": lambda ev: ev["pins"]["versions"].update(torch="2.9.0"), "another kernel": pins("gnf4", "b" * 40),
    "another commit": pins("e4b", "b" * 40), "a short commit": lambda ev: ev["pins"].update(e4b="abc", e4b_asked="abc"),
    "another model": pins("revision", "b" * 40), "another config": pins("config_sha256", OTHER), "other data": pins("data_sha256", OTHER),
    "a small card": pins("card_gib", 16), "a card of another class": pins("card_gib", 79.6), "a card of text": pins("card_gib", "24"), "other trainer bytes": pins("code", {}),
}


@pytest.mark.parametrize("fault", VOID)
def test_evidence_that_cannot_be_read_is_void(tmp_path, fault):
    ev = evidence()
    VOID[fault](ev)
    got = reads(tmp_path / "r", ev)
    assert got[0] == "VOID", got[3]


@pytest.mark.parametrize("file,edit", [
    ("events/W1.jsonl", lambda t: t[:-1]), ("events/W1.jsonl", lambda t: ""), ("events/W1.jsonl", lambda t: t + "\n"),
    ("events/A2.jsonl", lambda t: t.replace('"kind": "end"', '"kind": "end", "kind": "end"')), ("events/A2.jsonl", lambda t: "[1]\n" + t),
    ("processes.jsonl", lambda t: t[:40]), ("measure.json", lambda t: t[:-1]), ("pins.json", lambda t: t.replace("{", '{"e4b": "x", ', 1))])
def test_a_damaged_file_is_void(tmp_path, file, edit):
    root = write(tmp_path / "r", evidence())
    p = root / file
    p.write_text(edit(p.read_text()))
    assert R.reduce(root)["verdict"] == "VOID"


def test_missing_files_are_void(tmp_path):
    for file in ("processes.jsonl", "measure.json", "pins.json"):
        root = write(tmp_path / file, evidence())
        (root / file).unlink()
        assert R.reduce(root)["verdict"] == "VOID", file


def test_the_registration_and_the_kit_say_the_same():
    text = (REPO / "bench" / "rsm" / "RSM-PREREG.md").read_text()
    run = (REPO / "bench" / "rsm" / "rsm_run.sh").read_text()
    for x in (R.MODEL, R.REVISION, R.DATA_REVISION, R.DATA_SHA256, R.CONFIG_SHA256, R.GNF4_SHA, *R.CODE.values()):
        assert x in text, x
    assert "`" + " ".join(f"{k}={v}" for k, v in R.SETTINGS.items()) + "`" in text
    assert "unless the reference path is VOID" in text
    for v in ("RESUMES", "NOT_CLOSE", "BROKEN", "UNTESTED", "VOID"):
        assert re.search(rf"^\| \*\*{v}\*\* \|", text, re.M), v
    for n in R.ARMS:
        assert re.search(rf"^\| {n} \|", text, re.M) and re.search(rf"\bproc {n} ", run), n
    for bar in (f"{R.CAP}", f"{R.RATIO} ×", f"{R.LOSS_RATIO:g} ×"):
        assert bar in text, bar
    for name in ("transformers", "bitsandbytes", "datasets"):
        assert f'"{name}=={R.VERSIONS[name]}"' in run
    order = re.findall(r"\bproc ([A-Z]\w*) (\d+)", run)
    assert order == [(n, "137" if a[3] else "1" if n == "REFUSE" else "0") for n, a in R.ARMS.items()]


def test_the_code_the_lane_ran_is_the_registered_one():
    """By the digests its receipts recorded, on the box and in every process. Today's files go on changing."""
    box = REPO / "bench" / "rsm" / "receipts" / "rsm-5090-1"
    assert json.loads((box / "pins.json").read_text())["code"] == R.CODE
    ran = [d["code"] for f in sorted((box / "events").glob("*.jsonl")) for d in map(json.loads, f.read_text().splitlines()) if d["kind"] == "start"]
    assert len(ran) == len(R.ARMS) and all(c == R.CODE for c in ran)
