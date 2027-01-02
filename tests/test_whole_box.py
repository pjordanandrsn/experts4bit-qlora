# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The driver of the whole runs (bench/wholeruns/whole_box.py) from end to end, with stand-ins for the three libraries.

Every process here is a real one. The stand-ins sit where the kit's scripts and the installed commands sit, so what is shown is the order on a
box, what each process is given, the receipts and that the two readers take them. Nothing is installed, downloaded or trained. The development
boxes have a file of their own, test_whole_devbox.py, so that the two can run side by side."""

import json
import os
import subprocess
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

QWEN = "Qwen/Qwen3-30B-A3B"
TRAIN = """
import json, os, sys, time
a = sys.argv[1:]
side, get = a[0], lambda k: a[a.index(k) + 1]
s, out, n = json.loads(get("--settings")), get("--out"), get("--rows").split("rows-")[1].split(".")[0]
n = n if n == "small" else int(n)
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
    assert "experts4bit-qlora" in json.load(open(get("--proof")))
    bad, how = json.dumps(s) == os.environ.get("FAKE_CHECK"), os.environ.get("FAKE_SAYS")
    if bad and how == "nothing":
        sys.exit(1)
    with open(out + "/gradients.json", "w") as fh:
        json.dump({"holds": not bad, "only_too_far": bad and how == "FAR", "wrong": ["w"] * bad, "against_plain": {"verdict": "DIFFER" if how == "FAR" else how if bad else "PASS"}, "e4b": {"version": "1", "of_the_kit": os.environ.get("FAKE_KIT") == "check"}}, fh)
    sys.exit(int(bad))
if n == "small" and os.environ.get("FAKE_SMALL", "none") in json.dumps(s):
    sys.exit("KeyError: planted")
if json.dumps(s) == os.environ.get("FAKE_FAILS"):
    sys.exit(1)
for i in range(6):
    time.sleep(0.02)
    print({"loss": 1.0 if json.dumps(s) != os.environ.get("FAKE_NAN") else float("nan") if side == "e4b" else 0.0}, flush=True)                       # as e4b's loop says it, and as the Trainer does
with open(os.path.join(out, "adapter_whole.pt" if side == "e4b" else "adapter_model.safetensors"), "w") as fh:
    fh.write("x")
print("WHOLE-RUN: the adapter is saved", flush=True)
with open(out + "/facts.json", "w") as fh:
    json.dump({"rows": n if n != "small" else len(open(get("--rows")).readlines()), "updates": 6, "packed": False, **({} if "WHOLE_NOT_SCORED" in os.environ else {"common": out + "/c", "base": {"digest": os.environ.get("FAKE_BASE", "base")}})}, fh)
"""
SCORE = """
import json, os, sys
a = sys.argv[1:]
get = lambda k: a[a.index(k) + 1]
run = json.load(open(get("--run"))) if "--run" in a else None
with open(os.environ["FAKE_LOG"], "a") as fh:
    fh.write(json.dumps(["score", a[0], run and run["name"], get("--part"), os.environ["VIRTUAL_ENV"], os.environ.get("HF_HOME"), float(get("--seconds")), os.environ["OMP_NUM_THREADS"], get("--model") if "--model" in a else None]) + "\\n")
nan = os.environ.get("FAKE_NAN", "none") in (get("--part") + " " + str(run and run["name"]), run and json.dumps(run["settings"]))
got = {"who": run["side"] if run else "untrained", "loss": {"loss": float("nan") if nan else 0.1 if run else 1.0}, "right": 300 if run else 20 if get("--part") != "loss" else None, "parsed": 700, "whole_s": float(os.environ.get("FAKE_WHOLE", 0)), "base": {"digest": "base"}, "chat": {"right": 60, "parsed": 610}, "e4b": {"version": "1", "of_the_kit": os.environ.get("FAKE_KIT") == a[0]}}
if os.environ.get("FAKE_LONG") == str(run and run["name"]):
    print("loss 800 of 800 after 9 s")
    print("forecast: the other 12 batches take 9000 s", flush=True)
    sys.exit(5)
if os.environ.get("FAKE_SCORE") in (f"{get('--part')} {run and run['name']}", "--model" not in a and f"{get('--part')} {run and run['settings'].get('kernel')}"):
    sys.exit("ValidationError: planted")
json.dump(got, open(get("--out"), "w"))
"""
PROOF = """
import json, os, sys
if os.environ.get("FAKE_PROOF"):
    sys.exit(1)
json.dump({"experts4bit-qlora": {"version": "1", "asked": sys.argv[2:]}}, open(sys.argv[1], "w"))
"""
EXACT = """
import json, os, sys
a = sys.argv[1:]
get = lambda k: a[a.index(k) + 1]
assert "experts4bit-qlora" in json.load(open(get("--proof"))) and os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
with open(os.environ["FAKE_LOG"], "a") as fh:
    fh.write(json.dumps(["exact", a[0], json.loads(get("--settings")), get("--rows")[-15:], os.environ["VIRTUAL_ENV"], os.environ["HF_HOME"]]) + "\\n")
if os.environ.get("FAKE_FAILS") == a[0]:
    sys.exit(1)
os.makedirs(get("--out"))
name, n = "model.layers.4.mlp.experts.gate_up_lora_A", 400
fast = [0.004] * n
if a[0] == "planted":
    fast[-1] = 0.1
json.dump({"what": a[0], "settings": {}, "check": {"wrong": [], "against_plain": {"too_far": []}}, "planted": {"experts": {"gradient": [f"{name}[399]"]}} if a[0] == "planted" else None, "tokens": {"4": [1] * n},
           "table": {name: {"size": [1.0] * n, "fast": fast, "plain": [0.004] * n, "apart": fast}}, "e4b": {"version": "1", "of_the_kit": os.environ.get("FAKE_KIT") == "1"}}, open(get("--out") + "/exact.json", "w"))
json.dump({}, open(get("--out") + "/grad_gate-e4b.json", "w"))
"""
ROWS = """
import sys
from pathlib import Path
Path(sys.argv[-1], "rows-480.jsonl").parent.mkdir(exist_ok=True)
Path(sys.argv[-1], "rows-480.jsonl").write_text("{}\\n" * 480)
"""
SMALL = """
import json, os, sys
with open(os.environ["FAKE_LOG"], "a") as fh:
    fh.write(json.dumps(["cut", sys.argv[1], "small", os.environ["VIRTUAL_ENV"], os.environ.get("HF_HOME"), os.environ["HOME"]]) + "\\n")
if os.environ.get("FAKE_SMALL") == "cut":
    sys.exit("OSError: planted")
os.makedirs(sys.argv[2])
"""
AXOLOTL = """
import json, os, sys, time
c = json.load(open(sys.argv[2]))
if sys.argv[1] == "train":
    with open(os.environ["FAKE_LOG"], "a") as fh:
        n = c["datasets"][0]["path"].split("rows-")[1].split(".")[0]
        fh.write(json.dumps(["axolotl", c, n if n == "small" else int(n)]) + "\\n")
    if n == "small" and os.environ.get("FAKE_SMALL", "none") in json.dumps(c):
        sys.exit("ValueError: planted")
assert os.environ["PATH"].split(":")[0] == os.environ["VIRTUAL_ENV"] + "/bin"
if sys.argv[1] == "train":
    os.makedirs(os.environ.get("HF_HOME", os.environ["HOME"] + "/.cache/huggingface") + "/hub/models--" + c["base_model"].replace("/", "--") + "/snapshots/c1", exist_ok=True)
    for i in range(6):
        time.sleep(0.02)
        print({"loss": "1.0"}, flush=True)
    open(os.path.join(c["output_dir"], "adapter_model.safetensors"), "w").write("x")
    os.makedirs(c["dataset_prepared_path"] + "/a1b2")
    open(c["dataset_prepared_path"] + "/a1b2/n", "w").write(str(len(open(c["datasets"][0]["path"]).readlines())) if n == "small" else n)
else:
    os.makedirs(c["output_dir"] + "/merged")
    os.makedirs(c["output_dir"] + "/checkpoint-6", exist_ok=True)
    open(c["output_dir"] + "/merged/w", "w").write("x")
"""


TORCH = """from typing import Optional
__all__ = ['__version__', 'cuda', 'git_version']
__version__ = '2.14.1+cu130'
cuda: Optional[str] = '13.0'
git_version = 'abc'
"""
BUILD = {"torch": "2.14.1", "cuda": "13.0", "commit": "abc"}


class Net:
    every = 0.0

    def between(self, a, b):
        return 1.25e8, 0.0


def guess(model_bytes, install_s, install_bytes, trial, examples):
    """In place of the real prediction, which test_whole_read.py has: here the choice must not hang on how busy this machine is."""
    assert install_bytes == model_bytes == 1.25e8 and install_s > 0 and examples == (3000 if trial["examples"] == 480 else trial["examples"])
    s = trial["settings"]
    return 80.0 if s.get("micro_tokens") == 8192 or s.get("backend") == "unsloth_triton" or s.get("fused_attn") else 100.0


@pytest.fixture
def box(tmp_path, monkeypatch):
    kit = tmp_path / "kit"
    (kit / "bench/wholeruns").mkdir(parents=True)
    for name, text in (("whole_train.py", TRAIN), ("whole_score.py", SCORE), ("whole_rows.py", ROWS), ("whole_small.py", SMALL), ("whole_proof.py", PROOF), ("whole_exact.py", EXACT)):
        (kit / "bench/wholeruns" / name).write_text(text, encoding="utf-8")
    (tmp_path / "axolotl").write_text(f"#!{sys.executable}\n{AXOLOTL}", encoding="utf-8")
    (tmp_path / "axolotl").chmod(0o755)
    (tmp_path / "stand").mkdir()                           # Axolotl's prepared rows are counted with the package that it brings
    (tmp_path / "stand/datasets.py").write_text("def load_from_disk(d):\n    return range(int(open(d + 'n').read()))\n", encoding="utf-8")
    (tmp_path / "python").write_text(f'#!/bin/sh\nPYTHONPATH="{tmp_path}/stand" exec "{sys.executable}" "$@"\n', encoding="utf-8")
    (tmp_path / "python").chmod(0o755)
    assert B.W is W
    for side in W.SIDES:
        (tmp_path / f"torch-{side}").write_text(TORCH, encoding="utf-8")
    monkeypatch.setattr(W, "INSTALL", {s: ("mkdir -p {env}/bin {env}/lib/python3.12/site-packages/torch", f"cp {tmp_path}/python {tmp_path}/axolotl {{env}}/bin/", f"echo {s} >> {tmp_path}/installed",
                                           f"cp {tmp_path}/torch-{s} {{env}}/lib/python3.12/site-packages/torch/version.py") for s in W.SIDES})
    monkeypatch.setattr(C, "KEPT", (*C.KEPT, "FAKE_LOG", "FAKE_FAILS", "FAKE_SMALL", "FAKE_CHECK", "FAKE_SAYS", "FAKE_KIT", "FAKE_SCORE", "FAKE_NAN", "FAKE_BASE", "FAKE_PROOF", "FAKE_LONG", "FAKE_WHOLE"))
    monkeypatch.setattr(C, "GRACE_S", 1)
    monkeypatch.setattr(W, "predicted", guess)
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "log"))
    monkeypatch.setenv("PATH", os.environ["PATH"])         # the box puts its own uv in front, and this puts it back
    real = B.Box.step

    def step(self, name, argv, env, what, cwd=None, code=B.STOPPED, began=None, whose="kit"):
        if name not in steps[-1:]:                         # an install command has several lines
            steps.append(name)
        if name in ("uv", "deepspeed", "data"):            # what would really download
            return None
        if name.startswith("load-") and "snapshot_download" in str(argv):
            return (Path(env["HF_HOME"]) / f"hub/models--{argv[-1].replace('/', '--')}/snapshots/c1").mkdir(parents=True, exist_ok=True)
        return real(self, name, argv, env, what, cwd, code, began, whose)
    steps = []
    monkeypatch.setattr(B.Box, "step", step)
    made = new(tmp_path / "work", kit)
    made.steps, made.installed = steps, lambda: (tmp_path / "installed").read_text(encoding="utf-8").split()
    made.torch = lambda side, text: (tmp_path / f"torch-{side}").write_text(text, encoding="utf-8")
    return made


def new(work, kit, commits=None):
    return B.Box(work, versions=dict.fromkeys(W.SIDES, "1"), net=Net(), until=time.monotonic() + 100, kit=kit, commits=commits)


def log(what=None, small=False):
    """What the stand-ins were given. ``small``: what the rehearsal on two layers ran, and otherwise all but that."""
    lines = [json.loads(line) for line in Path(os.environ["FAKE_LOG"]).read_text(encoding="utf-8").splitlines()]
    return [x for x in lines if (what is None or x[0] == what) and str(x[2]).startswith("small") is small]


# ---- the race --------------------------------------------------------------------------------------------------------------------
def planned(limit, sides=W.SIDES):
    one = {"examples": 1000, "limit_s": limit, "updates": 6, "rows": 1000}
    return {"race": True, "target": 0.2, "versions": dict.fromkeys(W.SIDES, "1"), "torch": BUILD, "untrained": {"loss": 1.0, "digest": "base"}, "boxes": W.boxes(sides), "sides": {s: {**one, "settings": W.START[s], "snapshots": [f"{QWEN}@c0"]} for s in sides}}


COMMITS = {"experts4bit-qlora": "a" * 40, "grouped-nf4-gemm": "b" * 40}


def test_the_race_refuses_a_commit(box, tmp_path, monkeypatch):
    with pytest.raises(W.Refused, match="never a commit"):
        B.race(new(tmp_path / "with", box.kit, COMMITS), planned(5000), 1)
    assert not box.steps and not (tmp_path / "with/receipts/begun.json").exists()                                         # before it installs anything
    for version in ("git+https://github.com/x/y@" + "a" * 40, "a" * 40, "1 @ https://x"):
        with pytest.raises(W.Refused, match="not a published release"):
            W.install("e4b", "env", version)
    made = []

    def stop(box, *a):
        made.append(box.commits)
        raise B.Stop("enough", B.STOPPED)
    monkeypatch.setattr(B, "floors", lambda *a, **k: {})
    monkeypatch.setattr(B, "race", stop)
    monkeypatch.setattr(B, "dev", stop)
    (tmp_path / "plan.json").write_text(json.dumps({**planned(5000), "box_needs_s": 60}), encoding="utf-8")
    B.main(["race", "--plan", str(tmp_path / "plan.json"), "--box", "1", "--work", str(tmp_path / "r")])
    B.main(["dev", "e4b", "--work", str(tmp_path / "d")])
    assert made == [None, json.loads((ROOT / "bench/wholeruns/whole_commits.json").read_text(encoding="utf-8"))] and set(made[1]) == set(COMMITS)


def test_three_boxes_then_a_race_then_both_readers(box, tmp_path):
    plan = R.decide({side: json.loads(json.dumps(B.dev(new(tmp_path / f"dev-{side}", box.kit), side))) for side in W.SIDES}, {})
    assert plan["race"] and set(plan["sides"]) == set(W.SIDES) and plan["target"] == pytest.approx(0.19)
    box.until = time.monotonic() + 10000                   # longer than every limit of this plan
    doc = B.race(box, plan, 5)
    assert json.loads((box.receipts / "begun.json").read_text(encoding="utf-8"))["at"] <= time.time() - sum(r["whole_s"] for r in doc["sides"].values())      # there before the first clock
    order = ["axolotl", "e4b", "unsloth"]
    assert (doc["id"], doc["order"], doc["seed"]) == ("box-5", order, 5) and list(doc["sides"]) == order
    assert all(r["stop"] is None and r["whole_s"] > r["first_update_s"] > r["install_s"] > 0 and not r["cut_short"] and r["torch"] == BUILD for r in doc["sides"].values())
    scores, mine = log("score")[-4:], [x for x in log() if x[0] in ("e4b", "unsloth") and str(box.work) + "/" in x[4]]
    assert [x[1] for x in scores] == ["untrained", "own", "common", "common"] and {x[3] for x in scores} == {"held"} and [x[4] for x in scores[:2]] == [str(box.work / "kit/env"), str(box.work / "axolotl/env")]
    assert [(x[0], x[3], x[4], x[7]) for x in mine] == [(s, "train", str(box.work / s / "home"), "5") for s in ("e4b", "unsloth")]                          # one run each, in a home of its own
    assert doc["untrained"] == {"raw": 20, "chat": 60, "raw_parsed": 700, "chat_parsed": 610, "loss": 1.0, "digest": "base"} and {r["parsed"] for r in doc["sides"].values()} == {700} and doc["sides"]["e4b"]["snapshots"] == [f"{QWEN}@c0"]
    box.write(doc["id"], doc)
    home = json.loads((box.receipts / "box-5.json").read_text(encoding="utf-8"))
    assert R.belongs(plan, home) == [] and R.whole_box(plan, home) is None and all(R.outcome(s, home, {}, plan["target"])[0] == "reached" for s in W.SIDES)
    lines = B.beside(doc, plan, [doc])
    assert len(lines) == 7 and lines[1].endswith("   reached") and "ours:" in lines[2]
    with pytest.raises(W.Refused, match="no such box"):
        B.race(box, plan, 7)


def test_a_box_that_runs_out_says_that_it_cut_the_run_short(box):
    doc = B.race(box, planned(5000, ("e4b", "unsloth")), 2)
    assert doc["order"] == ["unsloth", "e4b"] and all(r["cut_short"] and r["stop"] is None for r in doc["sides"].values())


def test_a_side_that_stops_leaves_the_others_their_runs(box, monkeypatch):
    monkeypatch.setenv("FAKE_FAILS", json.dumps(W.START["e4b"]))
    plan = planned(60)
    doc = B.race(box, plan, 1)
    assert [doc["sides"][s]["stop"] for s in W.SIDES] == ["first update", None, None] and [doc["sides"][s]["loss"] for s in W.SIDES] == [None, 0.1, 0.1]
    assert "stopped at first update" in B.beside(doc, plan)[1]


def test_no_side_starts_on_another_build_of_torch(box, tmp_path):
    other = {**planned(60), "torch": {**BUILD, "torch": "2.14.0"}}
    with pytest.raises(B.Stop, match="and the plan has") as e:
        B.race(box, other, 1)
    assert e.value.code == B.NOT_INSTALLED and box.installed() == ["e4b"] and not (box.receipts / "begun.json").exists()
    box.torch("unsloth", TORCH.replace("13.0", "12.8"))
    doc = B.race(new(tmp_path / "second", box.kit), planned(60), 1)
    assert [doc["sides"][s]["stop"] for s in W.SIDES] == [None, "another build of torch", None] and doc["sides"]["unsloth"]["torch"]["cuda"] == "12.8"


def test_a_box_without_the_untrained_models_score_says_so(box, monkeypatch):
    monkeypatch.setenv("FAKE_SCORE", "held None")
    doc = B.race(box, planned(60), 1)
    assert doc["untrained"] is None and "score-untrained: exit code 1" in R.whole_box(planned(60), doc) and all(r["stop"] is None for r in doc["sides"].values())
    assert len(B.beside(doc, planned(60))) == 4


def test_the_race_writes_down_in_whose_program_a_score_was_lost(box, monkeypatch, tmp_path):
    """The common program is e4b's. If it dies over Unsloth's adapter, that is no miss of Unsloth's."""
    monkeypatch.setenv("FAKE_SCORE", "held unsloth")
    plan = planned(60)
    doc = B.race(box, plan, 1)
    assert [doc["sides"][s]["whose"] for s in W.SIDES] == [None, "e4b", None] and doc["sides"]["unsloth"]["loss"] is None
    crash = {"box-1": {"unsloth": {"cause": "library", "why": "a crash"}}}
    assert R.outcome("unsloth", doc, crash, 0.2)[0] == "void"
    monkeypatch.setenv("FAKE_SCORE", "held axolotl")       # Axolotl's own library loads its own checkpoint
    doc = B.race(new(tmp_path / "own", box.kit), plan, 1)
    assert doc["sides"]["axolotl"]["whose"] == "axolotl" and R.outcome("axolotl", doc, {"box-1": {"axolotl": {"cause": "library", "why": "a crash"}}}, 0.2)[0] == "missed"
    monkeypatch.delenv("FAKE_SCORE")
    monkeypatch.setenv("FAKE_NAN", json.dumps(W.START["unsloth"]))
    doc = B.race(new(tmp_path / "nan", box.kit), plan, 1)  # its training itself ended without a number, so it is its own miss whoever scores it
    assert doc["sides"]["unsloth"]["stop"] is None and doc["sides"]["unsloth"]["loss"] is None and doc["sides"]["unsloth"]["whose"] == "unsloth" and "its loss is nan" in doc["sides"]["unsloth"]["why"]
    assert R.outcome("unsloth", doc, crash, 0.2)[0] == "missed"
    monkeypatch.setenv("FAKE_NAN", "held unsloth")         # nothing in its log, and yet: the common program had just given the untrained model a loss
    doc = B.race(new(tmp_path / "late", box.kit), plan, 1)
    assert (doc["sides"]["unsloth"]["how"], doc["sides"]["unsloth"]["whose"]) == ("common", "unsloth") and R.outcome("unsloth", doc, crash, 0.2)[0] == "missed"


def test_the_receipt_shows_who_keeps_the_trainers_filter(tmp_path):
    root = tmp_path / "site"
    for name, text in (("transformers/args.py", "class A:\n    logging_nan_inf_filter: bool = True\n"), ("axolotl/deep/build.py", "a['logging_nan_inf_filter'] = False\n"), ("other/x.py", "logging_nan_inf_filter\n")):
        (root / name).parent.mkdir(parents=True)
        (root / name).write_text(text)
    got = subprocess.run([sys.executable, "-c", f"import sys; sys.path[:0] = [{str(root)!r}]\n" + B.LIST.replace("map(pathlib.Path, sys.path)", "map(pathlib.Path, sys.path[:1])"), str(tmp_path / "list.json")], capture_output=True, text=True)
    assert got.stdout.splitlines() == ["transformers/args.py:2: logging_nan_inf_filter: bool = True", "axolotl/deep/build.py:1: a['logging_nan_inf_filter'] = False"], got.stderr
    assert json.loads((tmp_path / "list.json").read_text())["pytest"]


def test_e4b_is_scored_by_the_common_program_or_not_at_all(box, monkeypatch):
    monkeypatch.setenv("FAKE_BASE", "other")
    doc = B.race(box, planned(60), 1)
    assert [doc["sides"][s]["how"] for s in W.SIDES] == [None, "own", "own"] and "not those of the common program" in doc["sides"]["e4b"]["why"] and doc["sides"]["e4b"]["loss"] is None


# ---- e4b's gradients in fp32 -------------------------------------------------------------------------------------------------------
def test_the_box_reads_e4bs_gradients_three_times(box, monkeypatch, tmp_path):
    from pathlib import Path as P
    chosen = json.loads((P(B.__file__).with_name("whole_exact.json")).read_text(encoding="utf-8"))["settings"]
    said = B.exact(box)
    assert "**ROUNDING**" in said and box.steps == ["install-e4b", "packages-e4b", "proof", "data", "rows", "load-e4b-1", "exact-again", "exact-other", "exact-planted"] and box.installed() == ["e4b"]
    assert [(x[1], x[2], x[3]) for x in log("exact")] == [("again", W.START["e4b"], "rows-3000.jsonl"), ("other", chosen, "rows-3000.jsonl"), ("planted", chosen, "rows-3000.jsonl")]
    assert {x[5] for x in log("exact")} == {log("e4b")[0][5]}                                                              # the model that the first load brought
    kept = {p.name for p in box.receipts.glob("exact*")}
    assert {"exact.json", *(f"exact-{w}{end}" for w in ("again", "other", "planted") for end in (".json", "-gate.json", ".txt"))} == kept and (box.receipts / "begun.json").is_file()
    monkeypatch.setenv("FAKE_FAILS", "other")
    with pytest.raises(B.Stop, match="exact-other: exit code 1") as e:
        B.exact(new(tmp_path / "fails", box.kit))
    assert e.value.code == B.STOPPED and (tmp_path / "fails/receipts/exact-again.json").is_file()
    monkeypatch.delenv("FAKE_FAILS")
    monkeypatch.setenv("FAKE_KIT", "1")
    with pytest.raises(B.Stop, match="came from the kit's checkout") as e:
        B.exact(new(tmp_path / "kits", box.kit))
    assert e.value.code == B.NOT_READ


def test_that_box_needs_neither_a_side_nor_a_plan(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(C, "Net", lambda: type("N", (), {"__enter__": lambda s: Net(), "__exit__": lambda *a: None})())
    monkeypatch.setattr(B, "floors", lambda *a, **k: {})
    monkeypatch.setattr(B, "exact", lambda box: f"read at {sorted(box.commits)}")
    assert B.main(["exact", "--work", str(tmp_path / "w")]) == 0 and "read at ['experts4bit-qlora', 'grouped-nf4-gemm']" in capsys.readouterr().out
    assert B.main(["exact", "--work", str(tmp_path / "v"), "--hours", "1.84"]) == B.REFUSED and "come to 1.85 hours" in capsys.readouterr().out
    with pytest.raises(W.Refused, match="exact takes neither"):
        B.main(["exact", "e4b", "--work", str(tmp_path / "u")])


# ---- the machine -----------------------------------------------------------------------------------------------------------------
GOOD = "NVIDIA GeForce RTX 5090, 590.48.01, 32607 MiB, 575.00 W"


@pytest.mark.parametrize("what, low", [({}, None), ({"net": 1e8}, "network"), ({"disk": 299e9}, "disk"), ({"memory": False}, "memory"), ({"cards": [GOOD.replace("5090", "4090")]}, "card"),
                                       ({"cards": [GOOD.replace("5090", "5090 D")]}, "card"), ({"cards": [GOOD.replace("5090", "5090 Laptop GPU")]}, "card"), ({"cards": [GOOD] * 2}, "card, driver"), ({"cards": []}, "card, driver"),
                                       ({"cards": [GOOD.replace("590", "575")]}, "driver"), ({"cards": [GOOD.replace("590", "615")]}, "driver"), ({"cards": [GOOD.replace("590.48.01", "[N/A]")]}, "driver")])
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


def test_another_card_needs_the_driver_alone(monkeypatch, tmp_path):
    monkeypatch.setattr(B.fullpass_files, "memory", lambda: {"holds": True})
    monkeypatch.setattr(B.shutil, "disk_usage", lambda p: B.argparse.Namespace(free=400e9))
    monkeypatch.setattr(B, "speed", lambda: 1.3e8)
    for line, fits in (("NVIDIA L40S, 620.1, 1, 1", True), ("NVIDIA L40S, 570.1, 1, 1", False)):
        monkeypatch.setattr(B, "card", lambda line=line: [line])
        if fits:
            B.floors(tmp_path, any_card=True)
        else:
            with pytest.raises(B.Refusal, match="driver"):
                B.floors(tmp_path, any_card=True)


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
    for argv, hours in ((["race", "--plan", str(tmp_path / "plan.json"), "--box", "1", "--hours", "5.79"], "5.80"), (["dev", "unsloth", "--hours", "5.4"], "5.70")):
        assert B.main([*argv, "--work", str(tmp_path / "v")]) == B.REFUSED and f"come to {hours} hours, and 5." in capsys.readouterr().out and not (tmp_path / "v").exists()
    assert not (tmp_path / "v").exists()


def test_a_stop_ends_with_its_own_code_and_leaves_what_there_is(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(C, "Net", lambda: type("N", (), {"__enter__": lambda s: Net(), "__exit__": lambda *a: None})())
    monkeypatch.setattr(B, "floors", lambda *a, **k: {})

    def stops(box, side):
        box.write(f"dev-{side}", {"side": side, "trials": [1], "done": False})
        raise B.Stop("install-axolotl: exit code 1", B.NOT_INSTALLED, "axolotl")
    monkeypatch.setattr(B, "dev", stops)
    assert B.main(["dev", "e4b", "--work", str(tmp_path / "w")]) == B.NOT_INSTALLED == 11 and "STOPPED: install-axolotl: exit code 1" in capsys.readouterr().out
    kept = json.loads((tmp_path / "w/receipts/dev-e4b.json").read_text(encoding="utf-8"))
    assert kept["trials"] == [1] and [m[:2] for m in R.missing(kept)] == [("box", "install-axolotl: exit code 1")] and kept["stopped"] == {"why": "install-axolotl: exit code 1", "whose": "axolotl", "limit": False, "code": 11}


def test_a_machine_without_a_driver_has_no_card(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    assert B.card() == []


def test_a_machine_shows_its_speed(tmp_path):
    f = tmp_path / "f"
    f.write_bytes(b"x" * 3_000_000)
    assert B.speed(url=f.as_uri(), seconds=2, connections=2) > 1e6
