# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The clock of the whole runs, around small stand-in trainers that are real processes (bench/wholeruns/whole_clock.py)."""

import json
import math
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "wholeruns"))
import whole_clock as C  # noqa: E402

W = C.W                                                    # the clock's own copy: a stand-in put into another would leave the real install command in place

FAKE = """
import json, os, sys, time
out, kind = sys.argv[1], sys.argv[2]
print("loading", flush=True)
if kind == "early":
    sys.exit(3)
time.sleep(0.2)
for i in range(4):
    print("{'loss': '%.2f', 'epoch': 0.1}" % (1 / (i + 1)), end="\\r" if i % 2 else "\\n", flush=True)
    time.sleep(0.1)
    if kind == "late" and i == 2:
        sys.exit(1)
if kind == "slow":
    time.sleep(30)
if kind != "nothing":
    open(os.path.join(out, "adapter_whole.pt"), "w").write("x")
if kind.startswith("ours"):
    print("WHOLE-RUN: the adapter is saved", flush=True)
    time.sleep(1.2)
    sys.exit(5 if kind == "ours fails" else 0)
json.dump(dict(os.environ), open(os.path.join(out, "env.json"), "w"))
time.sleep(0.5)
"""


class NoNet:
    every = 0.0

    def between(self, a, b):
        return 5e8, 2.0


@pytest.fixture
def fake(tmp_path, monkeypatch):
    prog = tmp_path / "fake.py"
    prog.write_text(textwrap.dedent(FAKE))
    monkeypatch.setattr(C, "GRACE_S", 1)

    monkeypatch.setattr(W, "INSTALL", {})                  # whatever a test forgets to replace fails, and installs nothing

    def go(kind="well", limit=20, install=("true",)):
        monkeypatch.setitem(W.INSTALL, "e4b", install)
        monkeypatch.setattr(W, "commands", lambda side, settings, **k: [("train", [sys.executable, str(prog), str(k["out"]), kind])])
        folder = tmp_path / f"{kind}{limit}"
        return folder, C.whole("e4b", W.START["e4b"], version="1", kit=ROOT, rows="r", examples=480, seed=1, folder=folder, limit=limit, net=NoNet())
    return go


def test_the_clock_stops_at_the_file_and_not_at_the_end_of_the_process(fake):
    folder, run = fake()
    assert run["stop"] is None and run["updates"] == 4 and run["losses"] == [1.0, 0.5, 0.33, 0.25]
    assert run["parts_s"]["train"] - (run["whole_s"] - run["install_s"]) > 0.4                                      # the process went on for half a second
    assert 0.2 < run["first_update_s"] < run["whole_s"] and 0.25 < run["training_s"] < run["whole_s"] - run["first_update_s"] + 0.05
    assert (run["bytes"], run["downloading_s"]) == (5e8, 2.0)
    text = (folder / "run" / "log.txt").read_text()
    assert text.startswith("$ ") and "] loading" in text and text.count("'loss'") == 4


def test_each_side_starts_with_an_empty_home(fake, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret")
    monkeypatch.setenv("HF_HOME", "/somewhere")
    folder, _ = fake()
    env = json.loads((folder / "run" / "env.json").read_text())
    assert env["HOME"] == str(folder / "home") and env["TMPDIR"] == str(folder / "tmp") and not {"HF_TOKEN", "HF_HOME"} & set(env)


@pytest.mark.parametrize("kind, install, stop", [("early", ("true",), "first update"), ("late", ("true",), "train"), ("nothing", ("true",), "no result"), ("well", ("exit 4",), "install")])
def test_a_stop_says_where(fake, kind, install, stop):
    _, run = fake(kind, install=install)
    assert run["stop"] == stop and run["whole_s"] > 0


def test_the_cards_clock_is_read_while_a_side_trains_and_stands_beside_its_times(fake, monkeypatch, tmp_path):
    (tmp_path / "bin").mkdir()
    smi = tmp_path / "bin/nvidia-smi"
    smi.write_text(f"#!/bin/sh\necho x >> {tmp_path}/asked\n[ $(wc -l < {tmp_path}/asked) -gt 4 ] && echo '2805, 512.25, 61' || echo '210, [N/A], 40'\n", encoding="utf-8")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}/bin:{os.environ['PATH']}")
    monkeypatch.setattr(C.Card, "every", 0.05)
    _, run = fake()
    card = run["card"]
    assert run["stop"] is None and card["each"] and all(0 <= e[0] <= run["training_s"] for e in card["each"]) and len(card["each"]) < len((tmp_path / "asked").read_text().split())       # the updates alone, not the loading before them
    seen = C.Card()
    seen.seen = [(9.0, 100.0, 1.0, 99.0, 60.0), (10.0, 2700.0, None, 50.0, 2.0), (12.0, 2800.0, 500.0, 60.0, 3.0), (14.0, 2900.0, 510.0, 55.0, 7.0), (16.0, 100.0, 1.0, 99.0, 60.0)]
    assert seen.between(10.0, 14.0) == {"mhz": 2800.0, "watts": 505.0, "celsius": 60.0, "busy": 4.0, "each": [(0.0, 2700.0, None, 50.0, 2.0), (2.0, 2800.0, 500.0, 60.0, 3.0), (4.0, 2900.0, 510.0, 55.0, 7.0)]}
    assert seen.between(20.0, 30.0) is None


def test_a_machine_whose_card_says_nothing_trains_all_the_same(fake, monkeypatch):
    monkeypatch.setattr(C.Card, "ASK", ("no-such-program",))
    monkeypatch.setattr(C, "ticks", lambda: None)          # nor its kernel
    assert fake()[1]["stop"] is None and fake("late")[1]["card"] is None


def test_the_busy_threads_are_the_whole_machines_and_need_no_card(fake, monkeypatch):
    seen = iter([(1000 * i, 8000 * i, 64) for i in range(10000)])                                                          # an eighth of the ticks: 8 of 64 threads
    monkeypatch.setattr(C.Card, "ASK", ("no-such-program",))
    monkeypatch.setattr(C.Card, "every", 0.05)
    monkeypatch.setattr(C, "ticks", lambda: next(seen))
    card = fake()[1]["card"]
    assert card["busy"] == 8.0 and card["mhz"] is card["watts"] is card["celsius"] is None and len(card["each"]) > 1


def test_neither_idling_nor_waiting_for_the_disk_is_busy(tmp_path):
    (tmp_path / "stat").write_text("cpu  100 10 20 5000 300 1 2 7 90 9\ncpu0 50 5 10 2500 150 1 1 4 45 4\ncpu1 50 5 10 2500 150 0 1 3 45 5\nintr 1 2 3\n", encoding="utf-8")
    assert C.ticks(tmp_path / "stat") == (140, 5440, 2) and C.ticks(tmp_path / "none") is None                           # a guest's 90 and 9 stand in the first two already


@pytest.mark.skipif(not Path("/proc/stat").is_file(), reason="Linux only")
def test_a_thread_that_works_is_a_busy_thread():
    def share(work):
        a, end = C.ticks(), time.monotonic() + 1.5
        while time.monotonic() < end:
            if not work:
                time.sleep(0.05)
        b = C.ticks()
        return b[2] * (b[0] - a[0]) / (b[1] - a[1])
    assert C.ticks()[2] == os.cpu_count() and 0 <= share(False) <= os.cpu_count() and 0.8 < share(True) <= os.cpu_count()


TRAINER = """
import sys, torch
from transformers import Trainer, TrainingArguments
class Small(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))
    def forward(self, x, labels=None):
        return {"loss": (self.w * x).pow(2).mean()}
rows, out = [{"x": torch.tensor([1.0]), "labels": torch.tensor([0.0])} for _ in range(6)], sys.argv[1]
if sys.argv[2] == "nan":
    rows[3]["x"] = torch.tensor([float("nan")])
model = Small()
class InOrder(Trainer):
    def _get_train_sampler(self, *a, **k):
        return torch.utils.data.SequentialSampler(rows)
InOrder(model=model, train_dataset=rows, args=TrainingArguments(output_dir=out + "/trainer", per_device_train_batch_size=1, num_train_epochs=1, learning_rate=1e-4, logging_steps=1, report_to="none", save_strategy="no", use_cpu=True)).train()
print("the weight is", model.w.item(), flush=True)
open(out + "/adapter_model.safetensors", "w").write("x")
"""


@pytest.mark.parametrize("kind", ["well", "nan"])
def test_a_real_trainer_that_turns_nan_is_seen_although_it_hides_it(kind, tmp_path, monkeypatch):
    """Its log shows only finite numbers. So nobody but e4b, whose own loop prints the real loss, would have lost a trial over one."""
    pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    (tmp_path / "small.py").write_text(TRAINER, encoding="utf-8")
    monkeypatch.setattr(W, "commands", lambda side, settings, *, out, **k: [("train", [sys.executable, str(tmp_path / "small.py"), str(out), kind])])
    run = C.train("unsloth", W.START["unsloth"], env_folder=tmp_path / "env", env=C.fresh(tmp_path / "home"), kit=ROOT, rows="r", examples=6, seed=1, out=tmp_path / "run", deadline=time.monotonic() + 100)
    log = (tmp_path / "run/log.txt").read_text()
    assert run["stop"] is None and run["updates"] == 6 and all(map(math.isfinite, run["losses"])) and run["losses"][:3] == pytest.approx([1, 1, 1], abs=0.01), log
    assert (W.diverged(run), "the weight is nan" in log) == ((True, True) if kind == "nan" else (False, False)), log


def test_the_limit_ends_the_whole_group(fake):
    t = time.monotonic()
    _, run = fake("slow", limit=1.5)
    assert run["stop"] == "limit" and time.monotonic() - t < 8 and run["updates"] == 4


def test_a_finished_adapter_is_not_a_limit_when_our_own_digest_crosses_it(fake, monkeypatch):
    """The limit fell into what we do after the file was closed, and the finished run was written down as one that reached its limit."""
    folder, run = fake("ours", limit=1.3)
    assert run["stop"] is None and run["after_the_clock"] is None and run["whole_s"] < 1.3 and run["parts_s"]["train"] > 1.3
    _, run = fake("ours fails", limit=1.4)
    assert run["stop"] is None and run["after_the_clock"] == "exit code 5"
    monkeypatch.setitem(W.LIMIT_S, "after", 0.3)
    _, run = fake("ours", limit=1.5)
    assert run["stop"] is None and run["after_the_clock"] == "its time was up" and run["whole_s"] < 1.5


def test_an_environment_that_is_not_accepted_trains_nothing(fake):
    folder = fake()[0].parent / "refused"
    run = C.whole("e4b", W.START["e4b"], version="1", kit=ROOT, rows="r", examples=480, seed=1, folder=folder, limit=20, net=NoNet(), accept=lambda env: "another build of torch" if env == folder / "env" else None)
    assert run["stop"] == "another build of torch" and run["updates"] == 0 and not (folder / "run").exists()


def runs(pid):
    """Whether that process still runs. One that has ended and that nobody has asked after does not."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    return not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"


def test_a_process_left_behind_neither_holds_the_clock_nor_lives_on(tmp_path):
    got = C.watched("sleep 60 & echo $!; echo \"{'loss': 1.5}\"", env=dict(os.environ), cwd=tmp_path, log=tmp_path / "log", deadline=time.monotonic() + 30)
    assert got["rc"] == 0 and not got["at_limit"] and got["ended"] - got["began"] < 5 and got["losses"] == [1.5]
    left = (tmp_path / "log").read_text().splitlines()[1].split("] ")[1]
    time.sleep(0.2)
    until = time.monotonic() + 5
    while runs(int(left)) and time.monotonic() < until:
        time.sleep(0.05)
    assert runs(os.getpid()) and not runs(int(left))


def test_a_merged_folder_is_a_result_and_an_empty_one_is_not(tmp_path):
    folder = tmp_path / "merged"
    folder.mkdir()
    assert C.written(folder) is None and C.written(tmp_path / "missing") is None
    (folder / "a").write_text("x")
    (folder / "b").write_text("y")
    now = time.time()
    os.utime(folder / "a", (now - 50, now - 50))
    os.utime(folder / "b", (now - 20, now - 20))
    assert time.monotonic() - C.written(folder) == pytest.approx(20, abs=1)


def test_downloading_seconds_are_those_in_which_something_came_in():
    net = C.Net()
    net.seen = [(0, 0), (1, 0), (2, 5e8), (3, 1e9), (4, 1e9 + 10), (5, 1e9 + 20)]
    assert net.between(0, 5) == (1e9 + 20, 2.0) and net.between(2.5, 5) == (2.5e8 + 20, 0.5)


def test_the_network_counter_leaves_out_the_loopback(tmp_path):
    f = tmp_path / "dev"
    f.write_text("Inter-|   Receive\n face |bytes    packets\n    lo: 999 1 0\n  eth0: 100 1 0\n  eth1:50 1 0\n")
    assert C.Net(path=f).total() == 150


def test_axolotl_gets_its_config_file_and_its_merge(tmp_path, monkeypatch):
    seen = []

    def watched(argv, **k):
        seen.append(argv)
        if argv[1] == "merge-lora":
            (Path(argv[2]).parent / "merged").mkdir()
            (Path(argv[2]).parent / "merged" / "w").write_text("x")
        k["log"].write_bytes(b"NVFP4 MERGE WARNING: fallback\n")
        t = time.monotonic()
        return {"rc": 0, "began": t, "ended": t, "at_limit": False, "saved": None, "loss_at": [t], "losses": [1.0]}
    monkeypatch.setattr(C, "watched", watched)
    run = C.train("axolotl", W.START["axolotl"], env_folder="v", env={}, kit=ROOT, rows="r", examples=480, seed=3, out=tmp_path / "run", deadline=0)
    assert [a[1] for a in seen] == ["train", "merge-lora"] and run["stop"] is None and set(run["parts_s"]) == {"train", "merge"} and run["merge_warning"]
    assert json.loads((tmp_path / "run" / "config.yaml").read_text())["seed"] == 3
    assert C.relative(run)["loss_at"][0] >= 0 and "began" not in C.relative(run)


# ---- which e4b a script of the kit imports -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("line", ["import whole_score", "import whole_rows", "import whole_train as T; T.W.kit_last(T.ROOT)"])
def test_the_installed_release_comes_before_the_checkouts_source(tmp_path, line):
    (tmp_path / "experts4bit_qlora").mkdir()
    (tmp_path / "experts4bit_qlora/__init__.py").write_text("__version__ = '9'\n", encoding="utf-8")
    code = f"import sys; sys.path[:0] = [{str(ROOT / 'bench/wholeruns')!r}]; {line}; import whole_sides as W, experts4bit_qlora, bench.fullpass; print(W.e4b_used({str(ROOT)!r}))"
    said = subprocess.run([sys.executable, "-c", code], cwd=tmp_path / "experts4bit_qlora", env={**os.environ, "PYTHONPATH": str(tmp_path)}, capture_output=True, text=True)
    assert said.stdout.strip() == "{'version': '9', 'of_the_kit': False}", said.stderr[-2000:]
