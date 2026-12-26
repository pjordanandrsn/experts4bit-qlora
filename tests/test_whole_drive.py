# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The whole runs' way to a rented box and back: the two real scripts, with a folder in the box's place and a stand-in for whole_box.py."""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DRIVE = (ROOT / "bench/wholeruns/whole_drive.sh").read_text(encoding="utf-8")
KIT = re.search(r'^KIT="([^"]+)"', DRIVE, re.M)[1].split()
pytestmark = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None, reason="needs bash and git")

BOX = '''import json, os, signal, sys
from pathlib import Path
a = sys.argv[1:]; w = Path(a[a.index("--work") + 1]); kit = Path(__file__).resolve().parents[2]
for name in ("receipts/machine.json", "receipts/begun.json", "runs/trial-1/run/log.txt", "runs/trial-1/run/adapter_whole.pt", "runs/trial-1/run/tokenizer.json", "env/lib/pip.json", "e4b/home" + "/x.json", "data/items.json"):
    (w / name).parent.mkdir(parents=True, exist_ok=True); (w / name).write_text("{}")
(w / "receipts/asked.json").write_text(json.dumps({"argv": a, "plan": Path("race.json").is_file(), "kit": sorted(p.name for p in kit.iterdir()), "links": os.symlink("/etc/hosts", w / "receipts/link.json")}))
print("the box's last line")
do = DO
if do == "killed": os.kill(os.getppid(), signal.SIGKILL)
sys.exit(do)
'''


@pytest.fixture()
def drive(tmp_path):
    """Runs whole_drive.sh from a small repository of its own. ``ssh`` is a program that runs the box's part on this machine."""
    repo, bin = tmp_path / "repo", tmp_path / "bin"
    for name in KIT:                                       # the names have to exist, which git archive checks
        src, dst = ROOT / name, repo / name
        assert src.exists(), name
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text("", encoding="utf-8")
    for name in ("bench/fullpass/fullpass_files.py", "bench/common/drive_tail.sh", *(f"bench/wholeruns/{n}" for n in ("whole_drive.sh", "whole_start.sh", "whole_sides.py"))):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, repo / name)
    bin.mkdir()
    (bin / "ssh").write_text('#!/bin/bash\nfor last; do :; done\n[ -z "${SSH_FAILS:-}" ] || [[ "$last" != *$SSH_FAILS* ]] || exit 255\nexec bash -c "$last"\n', encoding="utf-8")
    (bin / "ssh").chmod(0o755)

    def go(*args, do=0, left=60, fails="", before=lambda repo: None):
        (repo / "bench/wholeruns/whole_box.py").write_text(BOX.replace("DO", repr(do)), encoding="utf-8")
        for argv in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", "commit", "-q", "--allow-empty", "-m", "x"]):
            subprocess.run(["git", *argv], cwd=repo, check=True)
        before(repo)
        env = {**{k: v for k, v in os.environ.items() if not k.startswith(("E4B_RENT_", "GIT_"))}, "PATH": f"{bin}{os.pathsep}{os.environ['PATH']}", "E4B_RENT_SSH_HOST": "box", "E4B_RENT_SSH_PORT": "22", "E4B_RENT_SSH_OPTS": "-o Batch=yes",
               "E4B_RENT_RUN_DIR": str(tmp_path / "home"), "E4B_RENT_RUN_ID": "whole-1-r2", "E4B_RENT_DEADLINE_EPOCH": str(int(time.time()) + 300 + left), "WHOLE_BOX_FOLDER": str(tmp_path / "box"), "WHOLE_POLL_S": "1", "SSH_FAILS": fails}
        got = subprocess.run(["bash", str(repo / "bench/wholeruns/whole_drive.sh"), *map(str, args)], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=60)
        return got.returncode, got.stdout + got.stderr, tmp_path / "home/whole"
    return go


def test_the_kit_goes_there_and_the_receipts_come_home(drive):
    rc, said, home = drive("dev", "unsloth", left=3600)
    assert rc == 0 and "the box's last line" in said, said
    got = json.loads((home / "box/receipts/asked.json").read_text(encoding="utf-8"))
    assert got["argv"][:2] == ["dev", "unsloth"] and got["kit"] == ["bench"] and not got["plan"]
    assert 0.98 < float(got["argv"][got["argv"].index("--hours") + 1]) <= 1.0                                              # what is left, without the minutes that the way home takes
    files = {str(p.relative_to(home)) for p in home.rglob("*") if not p.is_dir()}
    nonce = (home / next(f for f in files if f.startswith("WHOLE_EXIT_CODE."))).suffix
    assert files == {"KIT_COMMIT", "box.txt", "start.txt", f"WHOLE_EXIT_CODE{nonce}", f"WHOLE_SUCCESS{nonce}", f"WHOLE_DONE{nonce}", "box/runs/trial-1/run/log.txt",
                     *(f"box/receipts/{n}.json" for n in ("asked", "begun", "machine"))}                                 # no weights, environment, home, data, tokenizer or link


@pytest.mark.parametrize(("do", "code"), [(10, 10), (11, 11), (12, 12), (16, 16), (1, 1), (9, 26), ("killed", 23)])
def test_the_boxs_own_code_comes_through(drive, do, code):
    rc, said, home = drive("dev", "e4b", do=do)
    assert rc == code and not list(home.glob("WHOLE_SUCCESS.*")) and (home / "box/receipts/begun.json").is_file(), said


def test_a_box_of_the_race_gets_the_plan(drive, tmp_path):
    (tmp_path / "plan.json").write_text("{}", encoding="utf-8")
    rc, said, home = drive("race", tmp_path / "plan.json", 4)
    got = json.loads((home / "box/receipts/asked.json").read_text(encoding="utf-8"))
    assert rc == 0 and got["plan"] and got["argv"][:5] == ["race", "--plan", "race.json", "--box", "4"], said


def test_what_is_refused_before_anything_is_sent(drive, tmp_path):
    (tmp_path / "plan.json").write_text("{}", encoding="utf-8")
    for args, why in (((), "is neither"), (("dev",), "is neither"), (("dev", "peft"), "'peft' is no side"), (("race", tmp_path / "plan.json", 7), "a box from 1 to 6"), (("race", tmp_path / "none.json", 1), "the plan's file")):
        rc, said, _ = drive(*args)
        assert rc == 78 and why in said, said
    rc, said, _ = drive("dev", "e4b", before=lambda repo: (repo / "more.txt").write_text("x", encoding="utf-8"))
    assert rc == 78 and "is dirty" in said
    (tmp_path / "repo/more.txt").unlink()
    (tmp_path / "home/whole").mkdir(parents=True)
    rc, said, _ = drive("dev", "e4b")
    assert rc == 78 and "never overwritten" in said and not (tmp_path / "box").exists()


@pytest.mark.parametrize(("part", "code"), [("mkdir", 20), ("nohup", 21), ("find .", 22)])
def test_a_box_that_cannot_be_reached_has_a_code_of_its_own(drive, part, code):
    rc, said, _ = drive("dev", "e4b", fails=part)
    assert rc == code, said


def test_nothing_is_unpacked_straight_from_a_pipe():
    """On macOS that fails or not by the archive's size alone, and on Linux it never does. So every archive goes through ``unpack``, which reads to the end."""
    assert re.findall(r"^.*\btar -x.*$", DRIVE, re.M) == ['unpack(){ tar -xf - -C "$1"; local rc=$?; cat > /dev/null; return "$rc"; }'] and len(re.findall(r"\| unpack ", DRIVE)) == 2


def test_the_kit_has_everything_that_its_programs_import(tmp_path):
    pytest.importorskip("torch")
    for name in KIT:
        (shutil.copytree if (ROOT / name).is_dir() else lambda a, b: (b.parent.mkdir(parents=True, exist_ok=True), shutil.copy(a, b)))(ROOT / name, tmp_path / name)
    code = f"import sys; sys.path[:] = [{str(tmp_path / 'bench/wholeruns')!r}] + [p for p in sys.path if p not in ('', {str(ROOT)!r})]; import whole_box, whole_proof, whole_read, whole_rows, whole_score, whole_train; whole_train.harness(); " \
           "print([m for m, x in sys.modules.items() if m.startswith('bench') and 'repo-root' in str(getattr(x, '__file__', ''))])"
    got = subprocess.run([sys.executable, "-c", code.replace("repo-root", str(ROOT))], cwd=tmp_path, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"}, capture_output=True, text=True, timeout=120)
    assert got.returncode == 0 and got.stdout.strip().endswith("[]"), got.stdout + got.stderr
