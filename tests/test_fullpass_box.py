"""bench/fullpass/fullpass_box.sh and fullpass_drive.sh, run under bash with stand-in programs.

What this shows: the order on the box, what each process is given, and every way it stops. What it cannot show: an install, a download, a card,
or how long anything takes.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FULL, TC1 = ROOT / "bench/fullpass", ROOT / "bench/tc1"
BOX, DRIVE = FULL / "fullpass_box.sh", FULL / "fullpass_drive.sh"
SNAP = "home/.cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B/snapshots/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"

# every program of the kit in one: it writes down how it was called, and does what plan.json says of it
PROGRAM = '''
import json, os, sys, time
from pathlib import Path
W = Path(os.environ["FAKE_W"]); name = Path(__file__).stem; arg = sys.argv[1:]; what = " ".join([name.split("_")[1], *arg[:2 if arg[0] == "own" or "--import-only" in arg or "--gradients" in arg else 1]])
home = W / "home"; caches = [str(p.relative_to(W)) for p in (home / ".triton", home / ".nv", home / ".cache/unsloth", home / ".cache/gnf4-native", W / "tmp/torchinductor_x") if p.exists()]
with (W / "calls.jsonl").open("a") as f:
    f.write(json.dumps({"what": what, "argv": arg, "cwd": os.getcwd(), "caches": caches, "sampler": (W / "sampler").exists(), "now": time.monotonic(),
                        "env": {k: v for k, v in os.environ.items() if k.startswith(("UNSLOTH", "HF_HUB", "OMP", "FULLPASS", "PYTHONPATH", "CUBLAS"))}}) + "\\n")
plan = json.loads((W / "plan.json").read_text()).get(what, {})
if name == "fullpass_train" and "--import-only" not in arg:
    for p in (home / ".triton/x", home / ".nv/x", home / ".cache/unsloth/x", home / ".cache/gnf4-native/x", W / "tmp/torchinductor_x/x"):
        p.parent.mkdir(parents=True, exist_ok=True); p.write_text("a kernel")
if name == "fullpass_answer" and arg[0] == "first" and not plan.get("silent"):
    (W / "fullpass/first.json").write_text(json.dumps({"need_s": {"passes": 1000.2, "rest": 1}}))
if name == "fullpass_answer" and arg[0] == "own" and not plan.get("silent"):
    (W / f"fullpass/own-{arg[1]}.json").write_text(json.dumps({"library": arg[1], "error": None}))
if name == "fullpass_set":
    if not (Path(arg[1]) / "data.json").is_file(): sys.exit("the rows are made from a folder that holds data.json, not from " + arg[1])
    Path(arg[arg.index("--out") + 1]).write_text(json.dumps({"train": [{"id": "r0"}], "held": []}))
if plan.get("left") is not None: (W / "left").write_text(str(plan["left"]))
time.sleep(plan.get("sleep", 0))
print("FULLPASS_READING READ" if name == "fullpass_read" else json.dumps({"said": what}))
sys.exit(plan.get("rc", 0))
'''
HARNESS = r'''
set -uo pipefail
W=$FAKE_W; cd $W; PHYS=4; PY_UNS=$W/py; FETCH_OK_N=0; FETCH_FAILED_N=0
say(){ echo "SAY $*"; }; finish(){ echo "FINISH $1"; exit $1; }; left(){ cat $W/left; }
fetch(){ echo "FETCH $*" >> $W/fetched; [ -z "${FAKE_NO_MODEL:-}" ] || { FETCH_REASON="no network"; return 1; }; }
vram_start(){ echo "$1" >> $W/sampled; : > $W/sampler; sleep 60 > /dev/null 2>&1 & echo $!; }
vram_stop(){ rm -f $W/sampler; kill $1; }
nvidia-smi(){ echo "41, 210 MHz"; }
. $FAKE_BOX
body_floor; body_run; echo "BODY rc=$? ok=$FETCH_OK_N failed=$FETCH_FAILED_N"; body_read
'''


PARTS = ("files", "set", "answer", "train", "read")


class Run:
    def __init__(self, tmp_path, box=None):
        self.w, self.box = tmp_path / "w", box or BOX
        for d in ("logs", "tmp", "home", SNAP):
            (self.w / d).mkdir(parents=True)
        with tarfile.open(self.w / "fullpass_kit.tgz", "w:gz") as t:
            for n in PARTS:
                i = tarfile.TarInfo(f"bench/fullpass/fullpass_{n}.py")
                i.size = len(PROGRAM)
                t.addfile(i, io.BytesIO(PROGRAM.encode()))
        py = self.w / "py"                                                                      # a program on stdin is the download
        py.write_text(f'#!/bin/bash\nif [ "$1" = - ]; then echo "$2 $3" >> {self.w}/downloaded; echo "[]" > "$4/data.json"; exit 0; fi\nif [ "$2" = compileall ]; then echo "$* $(cat {self.w}/calls.jsonl | wc -l)" >> {self.w}/compiled; mkdir -p "$PYTHONPYCACHEPREFIX"; sleep "${{FAKE_COMPILE_S:-0}}"; exit "${{FAKE_COMPILE_RC:-1}}"; fi\nexec {sys.executable} "$@"\n')
        py.chmod(0o755)
        (self.w / "summary.txt").write_text("")

    def go(self, plan=None, left=12000, **env):
        (self.w / "plan.json").write_text(json.dumps(plan or {}))
        (self.w / "left").write_text(str(left))
        self.p = subprocess.run(["bash", "-c", HARNESS], capture_output=True, text=True, timeout=100,
                                env={**os.environ, "FAKE_W": str(self.w), "FAKE_BOX": str(self.box), "FP_HOME": str(self.w / "home"), "TMPDIR": str(self.w / "tmp"),
                                     "FP_DATA_DIR": str(self.w / "data"), "FP_IDLE_S": "1", "PYTHONPYCACHEPREFIX": str(self.w / "bytecode"), **{k: str(v) for k, v in env.items()}})
        return self

    @property
    def calls(self):
        f = self.w / "calls.jsonl"
        return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []

    @property
    def order(self):
        return [c["what"] for c in self.calls]

    @property
    def summary(self):
        return (self.w / "summary.txt").read_text()

    def call(self, what):
        return next(c for c in self.calls if c["what"] == what)


@pytest.fixture()
def run(tmp_path):
    return Run(tmp_path)


START = ["files memory", "set build", "files compiled", "train e4b --gradients", "train unsloth --gradients", "answer first"]
TRAIN = {s: [f"train {s} --import-only", "files warm", "files check", f"train {s}"] for s in ("e4b", "unsloth")}
END = ["answer own e4b", "answer own unsloth", "answer all", "read " + "{w}"]


def order(run, *parts):
    return [x.format(w=run.w) for p in parts for x in p]


# ---- the order and what each process is given -----------------------------------------------------------------------------
def test_the_whole_run_goes_in_the_registered_order(run):
    r = run.go()
    assert "BODY rc=0 ok=1 failed=0" in r.p.stdout, r.p.stdout + r.p.stderr
    assert r.order == order(r, START, TRAIN["e4b"], TRAIN["unsloth"], END) and "FULLPASS_STOPPED" not in r.summary and "FULLPASS_READING READ" in r.summary
    assert (r.w / "fetched").read_text() == "FETCH fullpass Qwen/Qwen3-30B-A3B ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 5400\n"
    assert (r.w / "downloaded").read_text() == "Team-ACE/ToolACE 6bda777c88d21e5a204703c1ee45597a8fa4f734\n"
    assert json.loads((r.w / "data/rows.json").read_text()) == [{"id": "r0"}]                    # the training gets the training rows and nothing else
    made, = (r.w / "compiled").read_text().splitlines()                                          # all of Python's own, the libraries' and the kit's files, before any clock
    assert made.startswith("-m compileall -q -j 4 ") and "site-packages" in made.split()[5] and f" {r.w}/fullpass-kit " in made and int(made.split()[-1]) == START.index("files compiled")
    assert r.call("files compiled")["argv"][1:] == made.split()[5:-1]                            # the same folders are looked through afterwards, whatever compileall said
    assert json.loads((r.w / "fullpass/compiled.json").read_text()) == {"said": "files compiled"} and "FULLPASS compiled {" in r.summary
    for c in r.calls:
        if c["what"].startswith(("train", "answer", "set")):
            assert c["env"] == {"UNSLOTH_ENABLE_LOGGING": "1", "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "4", "PYTHONPATH": str(r.w / "fullpass-kit"),
                                **({"FULLPASS_STARTED": c["env"].get("FULLPASS_STARTED")} if c["what"] in ("train e4b", "train unsloth") else {}),
                                **({"CUBLAS_WORKSPACE_CONFIG": ":4096:8"} if c["what"] == "train e4b --gradients" else {})}, c


@pytest.mark.parametrize("side", ["e4b", "unsloth"])
def test_a_training_starts_with_warm_files_and_empty_kernel_caches(run, side):
    r = run.go()
    warm, check = [[c for c in r.calls if c["what"] == f"files {k}"][side == "unsloth"] for k in ("warm", "check")]
    start = r.call(f"train {side}")
    assert start["caches"] == [] and check["caches"] == [] and start["sampler"] and not check["sampler"]
    assert warm["argv"] [1:] == check["argv"][1:] and warm["argv"][1] == str(r.w / SNAP) and "site-packages" in warm["argv"][2] and warm["argv"][3] == str(r.w / "bytecode")
    assert check["now"] - warm["now"] >= 0.9                                                      # the idle: here one second
    assert start["cwd"] == str((r.w / f"fullpass/cwd-{side}").resolve()) and check["now"] < float(start["env"]["FULLPASS_STARTED"]) < start["now"]
    assert start["argv"][1:] == ["--rows", str(r.w / "data/rows.json"), "--out", str(r.w / "fullpass")]
    assert (r.w / "sampled").read_text().split() == ["train-e4b", "train-unsloth"] and not (r.w / "sampler").exists()
    assert "41, 210 MHz" in r.summary and (r.w / f"fullpass/files-{side}.json").exists()


def test_the_gradients_are_looked_at_before_any_clock_and_leave_nothing_for_it(run):
    r = run.go()
    for side in ("e4b", "unsloth"):
        c = r.call(f"train {side} --gradients")
        assert c["argv"][1:] == ["--gradients", "--out", str(r.w / "fullpass"), "--rows", str(r.w / "data/rows.json")] and "FULLPASS_STARTED" not in c["env"] and not c["sampler"]
        assert c["cwd"] == str((r.w / f"fullpass/cwd-gradients-{side}").resolve()) != r.call(f"train {side}")["cwd"]
    assert r.call("answer first")["caches"] and r.call("train e4b")["caches"] == []               # its kernels were compiled then, and none is left when the clock starts


def test_the_answering_processes_get_the_rows_the_adapters_and_the_time_that_is_left(run):
    r = run.go(left=12000)
    read = next(c for c in r.calls if c["what"].startswith("read "))["argv"]
    assert read == [str(r.w), "--made", str(r.w / "data/made.json"), "--out", str(r.w / "fullpass")]
    for what in ("answer first", "answer own e4b", "answer own unsloth", "answer all"):
        c = r.call(what)
        a = dict(zip(c["argv"][(2 if " own " in what else 1)::2], c["argv"][(3 if " own " in what else 2)::2]))
        assert {k: a[k] for k in ("--made", "--tokenizer", "--adapters", "--out")} == {"--made": str(r.w / "data/made.json"), "--tokenizer": str(r.w / SNAP),
                                                                                       "--adapters": str(r.w / "fullpass/adapters"), "--out": str(r.w / "fullpass")}
        assert abs(float(a["--deadline"]) - c["now"] - (12000 - 900)) < 5
        assert ("--rest" in a) is (what == "answer first")
    a = r.call("answer first")["argv"]
    assert int(a[a.index("--rest") + 1]) == 2 * (1 + 120 + 2100) + 2 * 600 + 300


# ---- the ways to stop -----------------------------------------------------------------------------------------------------
def test_a_host_with_too_little_memory_is_given_back_before_anything_is_installed(run):
    r = run.go({"files memory": {"rc": 18}})
    assert r.p.returncode == 18 and "FINISH 18" in r.p.stdout and r.order == ["files memory"] and "BOX_REFUSED memory" in r.summary and not (r.w / "fetched").exists()


STOPS = {
    "rows that differ": ({"set build": {"rc": 1}}, START[:2], "the rows were not made as frozen"),
    "files not compiled": ({"files compiled": {"rc": 18}}, START[:3], "the packages were not compiled"),
    "wrong gradients of e4b's": ({"train e4b --gradients": {"rc": 1}}, START[:4], "the first gradients of e4b do not hold"),
    "wrong gradients of Unsloth's": ({"train unsloth --gradients": {"rc": 1}}, START[:5], "the first gradients of unsloth do not hold"),
    "no speed": ({"answer first": {"rc": 1}}, START, "no speed"),
    "a rest that does not fit": ({"answer first": {"rc": 3}}, START, "does not fit the time left"),
    "a speed left unwritten": ({"answer first": {"silent": True}}, START, "no speed"),
    "no import": ({"train e4b --import-only": {"rc": 1}}, [*START, TRAIN["e4b"][0]], "e4b did not train"),
    "files on disk": ({"files check": {"rc": 18}}, [*START, *TRAIN["e4b"][:3]], "e4b did not train"),
    "e4b fails": ({"train e4b": {"rc": 1}}, [*START, *TRAIN["e4b"]], "e4b did not train"),
    "Unsloth fails": ({"train unsloth": {"rc": 1}}, [*START, *TRAIN["e4b"], *TRAIN["unsloth"]], "Unsloth did not train"),
    "the last passes stop": ({"answer all": {"rc": 3}}, [*START, *TRAIN["e4b"], *TRAIN["unsloth"], *END[:3]], "not all passes ran"),
}


@pytest.mark.parametrize("what", STOPS)
def test_a_stage_that_fails_ends_the_paid_work_and_the_run_is_still_read(run, what):
    plan, done, word = STOPS[what]
    r = run.go(plan)
    assert r.order == order(r, done, END[3:]) and "BODY rc=1" in r.p.stdout and re.search(f"FULLPASS_STOPPED .*{word}", r.summary), r.summary


@pytest.mark.parametrize("env", [{"FAKE_COMPILE_S": 30, "FP_COMPILE_S": 1}, {"FAKE_COMPILE_RC": 2}])
def test_packages_that_were_not_compiled_end_the_run_before_any_clock(run, env):
    r = run.go(**env)
    assert r.order == order(r, START[:2], END[3:]) and "FULLPASS_STOPPED the packages were not compiled" in r.summary and "BODY rc=1" in r.p.stdout


def test_without_the_model_nothing_runs(run):
    r = run.go(FAKE_NO_MODEL=1)
    assert r.order == order(r, ["files memory"], END[3:]) and "ok=0 failed=1" in r.p.stdout and "no network" in r.summary


# What a training needs before it starts: 900 s for the receipts, 1,001 s of passes, 1,500 s for the loaders and one load, and 1 + 120 + 2,100 s for itself.
NEED = 900 + 1001 + 1500 + 2221


@pytest.mark.parametrize("left,trained", [(NEED + 2221, True), (NEED + 2221 - 10, False)])
def test_no_training_starts_that_would_cost_the_passes(run, left, trained):
    r = run.go(left=left)
    assert ("train e4b" in r.order) is trained and ("answer all" in r.order) is trained and ("no room to train e4b" in r.p.stdout) is not trained


@pytest.mark.parametrize("left,trained", [(NEED, True), (NEED - 10, False)])
def test_a_slow_first_training_stops_the_second(run, left, trained):
    r = run.go({"train e4b": {"left": left}})
    assert "train e4b" in r.order and ("train unsloth" in r.order) is trained and ("no room to train unsloth" in r.p.stdout) is not trained


def test_a_training_is_stopped_when_going_on_would_cost_the_passes(run):
    r = run.go({"train unsloth": {"sleep": 30}, "train e4b": {"left": 900 + 1001 + 1500 + 1 + 120 + 2}}, FP_TRAIN_S=2)
    assert "FULLPASS train-unsloth rc=142" in r.summary and "Unsloth did not train" in r.summary and "answer all" not in r.order
    assert not (r.w / "sampler").exists()


@pytest.mark.parametrize("plan,word", [({"silent": True, "sleep": 30}, "did not finish in 10 minutes"), ({"silent": True, "rc": 7}, "ended with 7")])
def test_an_own_loader_that_leaves_nothing_is_written_down_and_the_run_goes_on(run, plan, word):
    r = run.go({"answer own unsloth": plan}, FP_LOADER_S=2)
    doc = json.loads((r.w / "fullpass/own-unsloth.json").read_text())
    assert set(doc) == {"library", "pass", "loss", "loaded", "error", "seconds"} and doc["library"] == "unsloth" and doc["pass"] is None and word in doc["error"]
    assert r.order == order(r, START, TRAIN["e4b"], TRAIN["unsloth"], END) and json.loads((r.w / "fullpass/own-e4b.json").read_text())["error"] is None


# ---- the hooks in amendment 85's script, and the controller -----------------------------------------------------------------
def hooks():
    """The three hooks as amendment 85's script holds them, cut out and run with everything around them replaced."""
    text = (TC1 / "tc1_run.sh").read_text()
    lines = text.splitlines()
    at = [next(i for i, x in enumerate(lines) if x.startswith(k)) for k in ("  perl -e 'alarm 120; exec @ARGV' python3 $W/card_clock_timed.py burn", 'if [ -n "${TC1_POS85_BODY:-}" ]; then', "MIN_DISK_DEFAULT=200")]
    assert at == sorted(at)                                                                      # after the card's screen, before the installs
    assert len(re.findall(r"\bbody_(?:floor|run|read)\b", text)) == 3
    hook = text[text.index('if [ -n "${TC1_POS85_BODY:-}" ]; then\n  {'):]
    hook = hook[:hook.index("\nfi\n") + 4]
    swap, = re.findall(r"^\[ -z .*body_run; \}.*$", text, re.M)
    case, = re.findall(r"^  qwen3pos85\) .*;;.*$", text, re.M)
    assert text.rindex("\ntc1_pos85_family(){") < text.index(swap) < text.index(case)           # after the arms' own definition, or that would win
    read = re.search(r'^if \[ -n "\$\{TC1_POS85_BODY:-\}" \]; then body_read\n.*?; fi', text, re.M | re.S)[0]
    script = ('W=$1; cd $W; FAMILIES=${2}; sha256sum(){ shasum -a 256 "$@"; }; say(){ echo "$@"; }; finish(){ echo "FINISH $1"; exit $1; }\n' + "tc1_pos85_family(){ echo ARMS $1; }; PY_E4B=py; py(){ echo RULE $2 >&2; }\n" +
              hook + swap + '\nfor FAM in $FAMILIES; do case "$FAM" in\n' + case + "\nesac; done\nREDUCE_STEPS=\n" + read + "; true\n")

    def go(tmp, family, body=None, content="body_floor(){ echo FLOOR; }; body_run(){ echo RUN; }; body_read(){ echo READ; }\n"):
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        if content:
            (tmp / "body.sh").write_text(content)
        env = {k: v for k, v in os.environ.items() if k != "TC1_POS85_BODY"}
        p = subprocess.run(["bash", "-c", script, "x", str(tmp), family], capture_output=True, text=True, env={**env, **({"TC1_POS85_BODY": body} if body else {})})
        return p.returncode, p.stdout + ((tmp / "RESULTS.txt").read_text() if (tmp / "RESULTS.txt").exists() else "")
    return go


def test_the_hooks_run_the_body_in_place_of_the_arms_and_the_rule(tmp_path):
    go = hooks()
    rc, out = go(tmp_path / "a", "qwen3pos85", "body.sh")
    assert rc == 0 and [x for x in out.split() if x in ("FLOOR", "RUN", "READ", "ARMS", "RULE")] == ["FLOOR", "RUN", "READ"] and re.search(r"POS85_BODY body.sh sha256 [0-9a-f]{64}", out)
    rc, out = go(tmp_path / "b", "qwen3pos85")
    assert rc == 0 and "ARMS qwen3pos85" in out and "RULE reduce" in out and "RUN" not in out.split()
    for family, body, content in (("qwen3pos85 qwen3", "body.sh", "true\n"), ("qwen3pos85", "gone.sh", "true\n"), ("qwen3pos85", "body.sh", "if then\n")):
        assert go(tmp_path / "c", family, body, content)[0] == 78


E4B_PIN = {"version": "0.61.0", "commit": "ab" * 20}


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    """The files the controller needs, committed in a repository of their own."""
    d = tmp_path_factory.mktemp("repo")
    names = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-co", "--exclude-standard", "bench/tc1", "bench/fullpass", "bench/sapi", "bench/lin", "bench/hp1", "bench/common", "bench/tp4", "bench/flagship-matrix"],
                           capture_output=True, text=True, check=True).stdout.splitlines()
    for n in names:
        if "receipt" not in n and (ROOT / n).is_file() and (ROOT / n).stat().st_size < 2_000_000:
            (d / n).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / n, d / n)
    (d / "bench/fullpass/fullpass_pins.json").write_text(json.dumps({"experts4bit-qlora": E4B_PIN}))      # as it is once the release is out
    git = ["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@invalid", "-c", "commit.gpgsign=false"]
    for a in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "x"]):
        subprocess.run([*git, *a], check=True, capture_output=True)
    return d


def drive(repo, tmp_path, *words, **env):
    base = {k: v for k, v in os.environ.items() if not k.startswith(("TC1_", "E4B_", "GNF4_"))}
    rent = {f"E4B_RENT_{k}": v for k, v in dict(SSH_HOST="fixture.invalid", SSH_PORT="22", SSH_OPTS="-o BatchMode=yes", RUN_DIR=str(tmp_path), RUN_ID="fp-5090-1", DEADLINE_EPOCH="1", INSTANCE_ID="1").items()}
    tmp = tmp_path / "tmp"
    tmp.mkdir(exist_ok=True)
    return subprocess.run(["bash", str(repo / "bench/fullpass/fullpass_drive.sh"), *words], capture_output=True, text=True, timeout=100, env={**base, **rent, "TMPDIR": str(tmp), "TC1_DRIVE_DRYRUN": "1", **env})


def test_the_controller_stages_the_kit_and_names_the_body(repo, tmp_path):
    from bench.tc1 import pos85 as P
    p = drive(repo, tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    staged = set(re.search(r"DRYRUN stage \[(.*?)\]", p.stdout)[1].split())
    assert {"fullpass_box.sh", "fullpass_kit.tgz", "FULLPASS_KIT_COMMIT", "tc1_run.sh", "pos85.py", "fullpass_pins.json", "source_proof.py", "card_clock_timed.py"} <= staged
    ours = [w.replace(P.E4B_SHA, E4B_PIN["commit"]) for w in P.drive_env().split()]                # e4b's commit is this plan's own, and the rest is amendment 85's
    assert ours != P.drive_env().split()
    for word in ("TC1_POS85_BODY=fullpass_box.sh", "TC1_FAMILIES=qwen3pos85", "TC1_GPU_CLASS=5090", *ours, "bash tc1_run.sh"):
        assert word in p.stdout, word


def test_nothing_is_rented_before_the_release_has_a_commit(repo, tmp_path):
    pins = repo / "bench/fullpass/fullpass_pins.json"
    was, git = pins.read_text(), ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@invalid", "-c", "commit.gpgsign=false", "commit", "-qam", "x"]
    try:
        pins.write_text(json.dumps({"experts4bit-qlora": {"version": "0.61.0", "commit": None}}))
        subprocess.run(git, check=True)
        p = drive(repo, tmp_path)
        assert p.returncode == 78 and "refusing" in p.stdout and "DRYRUN stage" not in p.stdout and "no version and commit for experts4bit-qlora" in p.stderr
    finally:
        pins.write_text(was)
        subprocess.run(git, check=True)


def test_the_kit_holds_every_file_its_programs_read(repo, tmp_path):
    """Unpacked alone, as on the box: every program starts, and the set's own list of ids is there."""
    drive(repo, tmp_path)
    [kit] = (tmp_path / "tmp").rglob("fullpass_kit.tgz")
    box = tmp_path / "box"
    box.mkdir()
    subprocess.run(["tar", "xzf", str(kit), "-C", str(box)], check=True)
    assert (kit.parent / "FULLPASS_KIT_COMMIT").read_text().strip() == subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    code = ("import json; from bench.fullpass import fullpass_set as F, fullpass_train, fullpass_answer as W, fullpass_files, fullpass_read as R; from bench.tc1 import tc1_trainer_arm; "
            "import hp1_lib, source_proof, release_proof; doc = json.loads(F.SET.read_text()); assert F.S.IDS.exists() and R.P._clock() is not None; print(len(doc['held']['ids']), F.__file__)")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    p = subprocess.run([sys.executable, "-c", code], cwd=box, env={**env, "PYTHONPATH": str(box)}, capture_output=True, text=True, timeout=100)
    assert p.returncode == 0 and p.stdout.split() == ["821", str((box / "bench/fullpass/fullpass_set.py"))], p.stdout + p.stderr[-1500:]


@pytest.mark.parametrize("what", ["a change left uncommitted", "another pin", "a switch for one side"])
def test_the_controller_refuses_before_a_box_is_rented(repo, tmp_path, what):
    extra = repo / "left.txt"
    try:
        if what == "a change left uncommitted":
            extra.write_text("x")
        p = drive(repo, tmp_path, **({"TC1_E4B_ENV": "E4B_X=1"} if what == "a switch for one side" else {}))
        if what == "another pin":                                                               # the kit sets its pins itself, over whatever stood there
            p = drive(repo, tmp_path, E4B_SHA="0" * 40)
            assert p.returncode == 0 and "0" * 40 not in p.stdout
            return
        assert p.returncode == 78 and "refusing" in p.stdout and "DRYRUN stage" not in p.stdout
    finally:
        extra.unlink(missing_ok=True)


def test_the_manifest_templates_worst_case_and_guards_hold():
    t = json.loads((FULL / "fullpass_manifest_template.json").read_text())
    rec = t["lane_record"]
    worst = t["wallclock_h"] * t["usd_per_hour"] + t["download_gb"] * t["max_download_usd_per_gb"]
    nonstart = 1470 / 3600 * t["usd_per_hour"] + 1.17 * t["max_download_usd_per_gb"]
    assert worst <= rec["worst_usd"] < worst + 0.01 and rec["worst_usd"] <= rec["ceiling_usd"] == 5.00 and nonstart <= rec["nonstart_usd"] < nonstart + 0.01
    assert t["command"].split()[-1] == str(DRIVE.relative_to(ROOT)) and t["ram"] >= 110 and t["storage"] >= rec["min_disk_gb"] == 200
    for g in t["guards"]:
        assert g["pattern"] in (ROOT / g["path"]).read_text(), g
