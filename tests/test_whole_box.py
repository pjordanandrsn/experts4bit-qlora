# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The driver of the whole runs (bench/wholeruns/whole_box.py) from end to end, with stand-ins for the three libraries.

Every process here is a real one. The stand-ins sit where the kit's scripts and the installed commands sit, so what is shown is the order on a
box, what each process is given, the receipts and that the two readers take them. Nothing is installed, downloaded or trained."""

import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "wholeruns"))
import whole_box as B  # noqa: E402
import whole_clock as C  # noqa: E402
import whole_read as R  # noqa: E402

W = C.W                                                    # the one copy that the box and its clock use

QWEN, READY = "Qwen/Qwen3-30B-A3B", "unsloth/Qwen3-30B-A3B-bnb-4bit"
TRAIN = """
import json, os, sys, time
a = sys.argv[1:]
side, get = a[0], lambda k: a[a.index(k) + 1]
s, out, n = json.loads(get("--settings")), get("--out"), int(get("--rows").split("rows-")[1].split(".")[0])
os.makedirs(out, exist_ok=True)
what = "check" if "--check" in a else "load" if "--load-only" in a else "train"
hub = os.environ.get("HF_HOME", os.environ["HOME"] + "/.cache/huggingface")
with open(os.environ["FAKE_LOG"], "a") as fh:
    fh.write(json.dumps([side, s, n, what, os.environ["HOME"], hub, os.environ["VIRTUAL_ENV"], what == "check" or a[a.index("--seed") + 1] if "--seed" in a else None]) + "\\n")
if what != "check":
    os.makedirs(f"{hub}/hub/models--{s.get('model', 'Qwen/Qwen3-30B-A3B').replace('/', '--')}/snapshots/c0", exist_ok=True)
if what == "load":
    sys.exit(0)
if what == "check":
    with open(out + "/gradients.json", "w") as fh:
        json.dump({"holds": True, "e4b": {"version": "1", "of_the_kit": os.environ.get("FAKE_KIT") == "check"}}, fh)
    sys.exit(int(os.environ.get("FAKE_CHECK", "0")))
if json.dumps(s) == os.environ.get("FAKE_FAILS"):
    sys.exit(1)
for i in range(6):
    time.sleep(0.02)
    print({"loss": 1.0}, flush=True)
with open(os.path.join(out, "adapter_whole.pt" if side == "e4b" else "adapter_model.safetensors"), "w") as fh:
    fh.write("x")
with open(out + "/facts.json", "w") as fh:
    json.dump({"common": out + "/c", "base": {"digest": "base" if side == "unsloth" else "other"}}, fh)
"""
SCORE = """
import json, os, sys
a = sys.argv[1:]
get = lambda k: a[a.index(k) + 1]
run = json.load(open(get("--run"))) if "--run" in a else None
with open(os.environ["FAKE_LOG"], "a") as fh:
    fh.write(json.dumps(["score", a[0], run and run["name"], get("--part"), os.environ["VIRTUAL_ENV"], os.environ.get("HF_HOME")]) + "\\n")
got = {"loss": {"loss": 0.1 if run else 1.0}, "right": 300 if run else 20, "base": {"digest": "base"}, "chat": {"right": 60}, "e4b": {"version": "1", "of_the_kit": os.environ.get("FAKE_KIT") == a[0]}}
json.dump(got, open(get("--out"), "w"))
"""
AXOLOTL = """
import json, os, sys, time
c = json.load(open(sys.argv[2]))
assert os.environ["PATH"].split(":")[0] == os.environ["VIRTUAL_ENV"] + "/bin"
if sys.argv[1] == "train":
    for i in range(6):
        time.sleep(0.02)
        print({"loss": "1.0"}, flush=True)
    open(os.path.join(c["output_dir"], "adapter_model.safetensors"), "w").write("x")
else:
    os.makedirs(c["output_dir"] + "/merged")
    open(c["output_dir"] + "/merged/w", "w").write("x")
"""


class Net:
    every = 0.0

    def between(self, a, b):
        return 1.25e8, 0.0


def guess(model_bytes, install_s, install_bytes, trial, examples):
    """In place of the real prediction, which test_whole_read.py has: here the choice must not hang on how busy this machine is."""
    assert install_bytes == model_bytes == 1.25e8 and install_s > 0 and examples == (3000 if trial["examples"] == 480 else trial["examples"])
    s = trial["settings"]
    return 80.0 if s.get("micro_tokens") == 8192 or s.get("backend") in ("unsloth_triton", "dequant") else 100.0


@pytest.fixture
def box(tmp_path, monkeypatch):
    kit = tmp_path / "kit"
    (kit / "bench/wholeruns").mkdir(parents=True)
    for name, text in (("whole_train.py", TRAIN), ("whole_score.py", SCORE), ("whole_rows.py", "")):
        (kit / "bench/wholeruns" / name).write_text(text, encoding="utf-8")
    (tmp_path / "axolotl").write_text(f"#!{sys.executable}\n{AXOLOTL}", encoding="utf-8")
    (tmp_path / "axolotl").chmod(0o755)
    (tmp_path / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    (tmp_path / "python").chmod(0o755)
    assert B.W is W
    monkeypatch.setattr(W, "INSTALL", dict.fromkeys(W.SIDES, ("mkdir -p {env}/bin", f"cp {tmp_path}/python {tmp_path}/axolotl {{env}}/bin/")))
    monkeypatch.setattr(C, "KEPT", (*C.KEPT, "FAKE_LOG", "FAKE_FAILS", "FAKE_CHECK", "FAKE_KIT"))
    monkeypatch.setattr(C, "GRACE_S", 1)
    monkeypatch.setattr(W, "predicted", guess)
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "log"))
    monkeypatch.setenv("PATH", os.environ["PATH"])         # the box puts its own uv in front, and this puts it back
    real = B.Box.step

    def step(self, name, argv, env, what, cwd=None):
        if name in ("uv", "data") or name.startswith("load-") and "snapshot_download" in str(argv):                              # what would really download
            return None
        return real(self, name, argv, env, what, cwd)
    monkeypatch.setattr(B.Box, "step", step)
    return new(tmp_path / "work", kit)


def new(work, kit):
    return B.Box(work, versions=dict.fromkeys(W.SIDES, "1"), net=Net(), until=time.monotonic() + 100, kit=kit)


def log(what=None):
    lines = [json.loads(line) for line in Path(os.environ["FAKE_LOG"]).read_text(encoding="utf-8").splitlines()]
    return [x for x in lines if what is None or x[0] == what]


# ---- a development box ---------------------------------------------------------------------------------------------------------
def test_unsloths_box(box):
    d = B.dev(box, "unsloth")
    trials = [x for x in log("unsloth") if x[2:4] == [480, "train"]]
    assert len(trials) == len(d["trials"]) == 6 and [x[1] for x in trials[:2]] == [W.START["unsloth"]] * 2 and trials[2][1]["backend"] == "unsloth_triton"
    assert [x[1]["model"] for x in log("unsloth") if x[3] == "load"] == [QWEN, READY] and d["snapshots"] == [f"{QWEN}@c0", f"{READY}@c0"]
    assert len({x[4] for x in trials}) == 6 and {x[5] for x in log("unsloth")} == {str(box.work / "unsloth/home/.cache/huggingface")}                    # empty homes, one set of model files
    assert {x[6] for x in log("unsloth")} == {str(box.work / "unsloth/env")} and {x[7] for x in log("unsloth") if x[3] == "train"} == {"1"}
    chosen = {**W.START["unsloth"], "backend": "unsloth_triton"}
    # six updates are fewer than 188, so both lengths once more without packing
    assert [(r["examples"], r["settings"]) for r in d["runs"]] == [(3000, chosen), (1000, chosen), (3000, {**chosen, "packing": False}), (1000, {**chosen, "packing": False})]
    assert [(x[1], x[3]) for x in log("score")] == [("untrained", "development")] + [("common", "development")] * 4 and all((r["how"], r["loss"], r["right"]) == ("common", 0.1, 300) for r in d["runs"])
    assert d["base"] == {"digest": "base", "loss": 1.0, "right": 20}
    # how fast the machine is: e4b's start, last of all, from the kit's environment and the files that are here already
    assert [x[1:4] for x in log("e4b")] == [[W.START["e4b"], 480, "load"], [W.START["e4b"], 480, "train"]] and log()[-1][0] == "e4b" and d["pace_s"] > 0
    assert {(x[5], x[6]) for x in log("e4b")} == {(str(box.work / "unsloth/home/.cache/huggingface"), str(box.work / "kit/env"))}


def test_e4bs_box_checks_the_gradients_of_what_it_chose(box):
    d = B.dev(box, "e4b")
    assert d["gradients"] == "hold" and [(r["examples"], r["settings"]["micro_tokens"], r["how"]) for r in d["runs"]] == [(3000, 8192, "own"), (1000, 8192, "own")]
    assert [x[3] for x in log("e4b")] == ["load"] + ["train"] * 5 + ["check"] + ["train"] * 2                              # no run of its own for the pace: the two starts are that
    assert d["pace_s"] == pytest.approx(sum(t["seconds"] for t in d["trials"][:2]) / 2) and [x[1] for x in log("score")] == ["untrained", "own", "own"]
    assert {x[4] for x in log("score")[1:]} == {str(box.work / "e4b/env")} and log("score")[0][4] == str(box.work / "kit/env")


def test_settings_that_fail_the_check_give_way_to_the_start(box, monkeypatch):
    monkeypatch.setenv("FAKE_CHECK", "1")
    d = B.dev(box, "e4b")
    assert d["gradients"] == "check: exit code 1" and all(r["settings"] == W.START["e4b"] for r in d["runs"]) and any("gradient check" in n for n in d["notes"])


def test_a_check_or_score_with_the_checkouts_own_e4b_does_not_count(box, monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_KIT", "check")
    d = B.dev(box, "e4b")
    assert "not from its release" in d["gradients"] and all(r["settings"] == W.START["e4b"] for r in d["runs"])
    monkeypatch.setenv("FAKE_KIT", "untrained")
    with pytest.raises(B.Stop, match="not from its release"):
        B.dev(new(tmp_path / "second", box.kit), "e4b")


def test_axolotls_start_may_fail_and_what_it_merges_is_scored(box, monkeypatch):
    real = C.train

    def train(side, settings, **k):
        run = real(side, settings, **k)
        return {**run, "stop": "first update", "loss_at": [], "updates": 0} if side == "axolotl" and settings == W.START["axolotl"] else run
    monkeypatch.setattr(C, "train", train)
    d = B.dev(box, "axolotl")
    assert [t["stop"] for t in d["trials"]] == ["first update", None, None, None, None] and any(n == "the documented start: did not run to its end, not kept" for n in d["notes"])
    assert [r["settings"]["backend"] for r in d["runs"]] == ["dequant"] * 4 and [r["settings"]["packing"] for r in d["runs"]] == [True, True, False, False]
    first = json.loads((box.receipts / "run-3000.json").read_text(encoding="utf-8"))
    assert first["result"].endswith("/merged") and set(first["parts_s"]) == {"train", "merge"} and [x[1] for x in log("score")] == ["untrained"] + ["own"] * 4


def test_a_pace_run_that_fails_loses_no_score(box, monkeypatch):
    monkeypatch.setenv("FAKE_FAILS", json.dumps(W.START["e4b"]))
    with pytest.raises(B.Stop, match="pace"):
        B.dev(box, "unsloth")
    d = json.loads((box.receipts / "dev-unsloth.json").read_text(encoding="utf-8"))
    assert "pace_s" not in d and [r["loss"] for r in d["runs"]] == [0.1] * 4


# ---- the race --------------------------------------------------------------------------------------------------------------------
def test_three_boxes_then_a_race_then_both_readers(box, tmp_path):
    plan = R.decide({side: json.loads(json.dumps(B.dev(new(tmp_path / f"dev-{side}", box.kit), side))) for side in W.SIDES})
    assert plan["race"] and set(plan["sides"]) == set(W.SIDES) and plan["target"] == pytest.approx(0.19)
    box.until = time.monotonic() + 1000                    # longer than every limit of this plan
    doc = B.race(box, plan, ["axolotl", "e4b", "unsloth"], 7, "b0")
    assert list(doc["sides"]) == ["axolotl", "e4b", "unsloth"] and all(r["stop"] is None and r["whole_s"] > r["first_update_s"] > r["install_s"] > 0 and not r["cut_short"] for r in doc["sides"].values())
    scores, mine = log("score")[-4:], [x for x in log() if x[0] in ("e4b", "unsloth") and str(box.work) + "/" in x[4]]
    assert [x[1] for x in scores] == ["untrained", "own", "own", "common"] and {x[3] for x in scores} == {"held"} and [x[4] for x in scores[:2]] == [str(box.work / "kit/env"), str(box.work / "axolotl/env")]
    assert [(x[0], x[3], x[4], x[7]) for x in mine] == [(s, "train", str(box.work / s / "home"), "7") for s in ("e4b", "unsloth")]                          # one run each, in a home of its own
    assert doc["untrained"] == {"raw": 20, "chat": 60, "loss": 1.0, "digest": "base"} and doc["sides"]["e4b"]["snapshots"] == [f"{QWEN}@c0"]
    assert json.loads((box.receipts / "b0.json").read_text(encoding="utf-8")) == json.loads(json.dumps(doc))
    assert all(R.outcome(s, doc, {}, plan["target"])[0] == "reached" for s in W.SIDES)
    lines = B.beside(doc, plan, [doc])
    assert len(lines) == 7 and lines[1].endswith("   reached") and "ours:" in lines[2]


def test_a_box_that_runs_out_says_that_it_cut_the_run_short(box, monkeypatch):
    plan = {"race": True, "target": 0.2, "sides": {s: {"settings": W.START[s], "examples": 1000, "limit_s": 5000} for s in ("e4b", "unsloth")}}
    doc = B.race(box, plan, ["unsloth", "e4b"], 7, "b0")
    assert all(r["cut_short"] and r["stop"] is None for r in doc["sides"].values())


def test_a_side_that_stops_leaves_the_others_their_runs(box, monkeypatch):
    monkeypatch.setenv("FAKE_FAILS", json.dumps(W.START["e4b"]))
    plan = {"race": True, "target": 0.2, "sides": {s: {"settings": W.START[s], "examples": 1000, "limit_s": 60} for s in W.SIDES}}
    doc = B.race(box, plan, list(W.SIDES), 7, "b0")
    assert [doc["sides"][s]["stop"] for s in W.SIDES] == ["first update", None, None] and [doc["sides"][s]["loss"] for s in W.SIDES] == [None, 0.1, 0.1]
    assert "stopped at first update" in B.beside(doc, plan)[1]
    with pytest.raises(W.Refused):
        B.race(box, plan, ["e4b", "unsloth"], 7, "b0")


# ---- the machine -----------------------------------------------------------------------------------------------------------------
GOOD = "NVIDIA GeForce RTX 5090, 1"


@pytest.mark.parametrize("what, low", [({}, None), ({"net": 1e8}, "network"), ({"disk": 299e9}, "disk"), ({"memory": False}, "memory"), ({"cards": ["NVIDIA GeForce RTX 4090"]}, "card"), ({"cards": [GOOD] * 2}, "card"), ({"cards": []}, "card")])
def test_the_floors(monkeypatch, tmp_path, what, low):
    d = {"net": 1.3e8, "disk": 400e9, "memory": True, "cards": [GOOD], **what}
    monkeypatch.setattr(B.fullpass_files, "memory", lambda: {"bytes": 1, "floor": 1, "holds": d["memory"]})
    monkeypatch.setattr(B.shutil, "disk_usage", lambda p: B.argparse.Namespace(free=d["disk"]))
    monkeypatch.setattr(B, "speed", lambda: d["net"])
    monkeypatch.setattr(B, "card", lambda: d["cards"])
    if low:
        with pytest.raises(B.Refusal, match=f"plan: {low} "):
            B.floors(tmp_path)
    else:
        assert B.floors(tmp_path)["net_bytes_s"] == 1.3e8


def test_the_memory_floor_is_read_as_the_full_pass_writes_it(tmp_path):
    (tmp_path / "meminfo").write_text("MemTotal: 200000000 kB\n", encoding="ascii")
    assert B.fullpass_files.memory(limits=(), meminfo=tmp_path / "meminfo")["holds"] is True


def test_a_refused_machine_has_run_nothing(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(C, "Net", lambda: type("N", (), {"__enter__": lambda s: Net(), "__exit__": lambda *a: None})())

    def low(*a, **k):
        raise B.Refusal("disk")
    monkeypatch.setattr(B, "floors", low)
    assert B.main(["dev", "e4b", "--work", str(tmp_path / "w")]) == B.REFUSED and "BOX REFUSED: disk" in capsys.readouterr().out
    with pytest.raises(W.Refused, match="not empty"):
        B.main(["dev", "e4b", "--work", str(tmp_path / "w")])
    with pytest.raises(W.Refused, match="takes a side"):
        B.main(["race", "--work", str(tmp_path / "v")])
    (tmp_path / "plan.json").write_text(json.dumps({"box_needs_s": 20881}), encoding="utf-8")
    with pytest.raises(W.Refused, match="do not fit"):
        B.main(["race", "--plan", str(tmp_path / "plan.json"), "--order", "e4b,unsloth", "--work", str(tmp_path / "v")])
    assert not (tmp_path / "v").exists()


def test_a_machine_without_a_driver_has_no_card(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    assert B.card() == []


def test_a_machine_shows_its_speed(tmp_path):
    f = tmp_path / "f"
    f.write_bytes(b"x" * 3_000_000)
    assert B.speed(url=f.as_uri(), seconds=2, connections=2) > 1e6
