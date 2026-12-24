#!/usr/bin/env python3
"""rgp_rehearse.py -- lane RGP's whole run, offline and without a card: the real rgp_drive.sh, tc1_drive.sh, rgp_run.sh,
rgp_box.py and rgp_reduce.py, one scene per way a run can end. Started inside a Linux image by rgp_rehearse.sh (no network).

Stand-ins, and nothing else: ``ssh``/``scp``/``rsync`` act on this container; the box's ``nvidia-smi``, ``df`` and memory size; in the
box's heredoc checks torch's version and card, and the installed versions; ``pip install`` checks out the commit it is asked
for from the offline clone (the kernel at its pin is really installed, before the scenes, when rgp_rehearse.sh gets GNF4_REPO); the model download returns a tiny checkpoint; the box script runs with ``--smoke``. The premise runs
for real in the scene ``good`` (its 12 tests that need a card are counted, not run) and is a printed line elsewhere.

Not rehearsed: a real install or download, a timeout, an interrupt (130). Each scene: the driver's exit code must
be the registered one, the expected line must be in what the driver fetched (the refusal's own reason, not only that it refused), and no
prediction may read HELD or LICENSED unless the scene is ``record`` (a healthy box's record, from the reducer's own ``fake()``) or
``crash`` (the same, killed after the warm-up: P5 alone, which reads only the warm-up's count).
"""
import json
import os
import shutil
import subprocess
import sys
import time

LAB = "/lab"
REPO, OFFLINE, BOX, OUT = f"{LAB}/repo", f"{LAB}/offline.git", f"{LAB}/box", "/out"
GNF4 = "30adb1bfa76f95f9ce4a4c29734b8f36de907eca"
STAGE = ("rgp/rgp_run.sh rgp/staged.sha256 rgp/rgp_box.py rgp/rgp_reduce.py rgp/mechanism_cpu.py rpx/rpx_box.py p140/p140_box.py "
         "common/host_facts.py")
NEED_CARD = 12
SITE = '''
import importlib.metadata as md, importlib.util, json, os, sys
if os.environ.get("RGP_STANDIN"):
    scene, real_v, real_d = os.environ["SCENE"], md.version, md.distribution
    WANT = {"bitsandbytes": "0.50.2", "huggingface_hub": "1.3.0", "transformers": "5.18.0"}
    class E4B:
        def read_text(self, name):
            sha = "0" * 40 if scene == "wrong-commit" else open("/lab/installed/commit").read()
            return json.dumps({"vcs_info": {"commit_id": sha}})
    md.version = lambda n: WANT.get(n) or ("0.60.0" if n == "experts4bit-qlora" else real_v(n))
    md.distribution = lambda n: E4B() if n == "experts4bit-qlora" else real_d(n)
    def patch(m):
        if m.__name__ == "transformers":
            m.__version__ = "5.18.0"
            return
        # torch's own version type: on x86-64 bitsandbytes compares it with a tuple
        m.__version__ = type(m.__version__)("2.9.0+cu128" if scene == "torch" else "2.8.0+cu128")
        # True only to the runner's own heredoc: bitsandbytes would load its CUDA ops on a real yes
        m.cuda.is_available = lambda: scene != "no-cuda" and sys._getframe(1).f_code.co_filename == "<stdin>"
        m.cuda.device_count = lambda: 1
        m.cuda.get_device_capability = lambda *a: (12, 0)
        m.cuda.get_device_name = lambda *a: "NVIDIA GeForce RTX " + ("4090" if scene == "card" else "5090")
    class Finder:
        def find_spec(self, name, path=None, target=None):
            if name not in ("torch", "transformers"):
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(name)
            finally:
                sys.meta_path.insert(0, self)
            run = spec.loader.exec_module
            spec.loader.exec_module = lambda m: (run(m), patch(sys.modules.get(m.__name__, m)))[0]   # transformers swaps itself
            return spec
    sys.meta_path.insert(0, Finder())
'''
BINS = {
    "python": '''#!/bin/bash
R=/usr/local/bin/python
case "$*" in
  -) RGP_STANDIN=1 PYTHONPATH=/lab/site:/lab/installed/e4b exec $R - ;;
  "- "*) PYTHONPATH=/lab/installed/e4b exec $R "$@" ;;
  "-m pip install"*|"-m pytest"*|*snapshot_download*|"rgp_box.py --model"*) exec $R /lab/repo/bench/rgp/rgp_rehearse.py standin "$@" ;;
  "rgp_reduce.py --self-test") [ "$SCENE" = self-test ] && exit 1; exec $R "$@" ;;
  *) PYTHONPATH=/lab/installed/e4b exec $R "$@" ;;
esac
''',
    "nvidia-smi": '#!/bin/bash\necho "NVIDIA GeForce RTX 5090, 32607 MiB, 570.00, 5, 16"\n',
    "df": '#!/bin/bash\n[ "$1" = -BG ] || exec /usr/bin/df "$@"\necho Avail; [ "$SCENE" = disk ] && echo 80G || echo 300G\n',
    "awk": '''#!/bin/bash
case "$*" in *MemTotal*) [ "$SCENE" = ram ] && echo 50331648 || echo 98304000 ;; *) exec /usr/bin/awk "$@" ;; esac
''',
    "cat": '''#!/bin/bash
case "$*" in /sys/fs/cgroup/memory*) [ "$SCENE" = ram-limit ] && echo 5368709120 || echo max ;; *) exec /bin/cat "$@" ;; esac
''',
}
# scene: (the driver's exit code, a line the fetched record must hold)
SCENES = {
    "good": (0, "premise ok (177 passed"), "record": (0, '"verdict": "VALID"'), "crash": (0, "THE BOX SCRIPT FAILED"),
    "silent": (0, "RGP_VERDICT"), "load": (0, "THE BOX SCRIPT FAILED"), "lever": (9, "ENV REFUSED"), "pin": (78, "is not the registered"), "box-pin": (9, "PIN REFUSED"), "token": (9, "CREDENTIAL REFUSED"),
    "staged": (9, "STAGED REFUSED"), "no-cuda": (18, "BOX_REFUSED cuda=unusable"), "torch": (28, "refused: torch"),
    "card": (15, "refused: card class"), "disk": (13, "BOX REFUSED: 80 GB"), "ram": (16, "GiB host RAM"), "ram-limit": (16, "5 GiB host RAM"),
    "data": (19, "DATA REFUSED"),
    "pip": (9, "PIP FAIL"), "wrong-commit": (9, "experts4bit-qlora: installed 0000"), "premise-skip": (25, "premise failed"),
    "premise-red": (25, "premise failed"), "fetch": (10, "FETCH FAILED"), "reducer": (22, "REDUCER FAILED"),
    "self-test": (21, "REDUCER SELF-TEST FAILED"),
}


def standin(args):
    """The box's pip, pytest, download and box script."""
    scene, line = os.environ["SCENE"], " ".join(args)
    if args[:3] == ["-m", "pip", "install"]:
        sha = open("/root/tc1/summary.txt").read().split("KNOBS e4b=")[1][:40]
        for want in (f"grouped-nf4-gemm.git@{GNF4}", f"experts4bit-qlora.git@{sha}", "transformers==5.18.0", "bitsandbytes==0.50.2",
                     "-c constraints.txt"):
            assert want in line, want
        assert open("constraints.txt").read().strip() == "torch==2.8.0"
        if scene == "pip":
            print("ERROR: no matching distribution")
            return 1
        shutil.rmtree(f"{LAB}/installed", ignore_errors=True)
        os.makedirs(f"{LAB}/installed")
        subprocess.run(["git", "clone", "-q", OFFLINE, f"{LAB}/installed/e4b"], check=True)
        subprocess.run(["git", "-C", f"{LAB}/installed/e4b", "checkout", "-q", sha], check=True)
        with open(f"{LAB}/installed/commit", "w") as f:
            f.write(sha)
        return 0
    if args[:2] == ["-m", "pytest"]:
        assert os.getcwd() == "/root/rgp-e4bsrc" and all(os.path.exists(a) for a in args if a.startswith("tests/"))
        if scene == "good":
            r = subprocess.run([sys.executable, *args], env={**os.environ, "PYTHONPATH": "/root/rgp-e4bsrc", "OMP_NUM_THREADS": "1"},
                               capture_output=True, text=True)
            print(r.stdout[-3000:].replace("SKIPPED", "NEEDS A CARD"))
            if r.returncode or f"{177 - NEED_CARD} passed, {NEED_CARD} skipped" not in r.stdout:
                return 1
        print({"premise-skip": "176 passed, 1 skipped in 60.00s", "premise-red": "1 failed, 176 passed in 60.00s"}.get(
            scene, "177 passed, 400 warnings in 60.00s (0:01:00)"))
        return int(scene == "premise-red")
    if "snapshot_download" in line:
        assert "Qwen/Qwen3-30B-A3B" in line and "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39" in line
        if scene == "fetch":
            print("ConnectionError", file=sys.stderr)
            return 1
        print(f"{LAB}/tiny")
        return 0
    assert args[0] == "rgp_box.py" and os.getcwd() == "/root/tc1", args
    if scene == "good":
        return subprocess.run([sys.executable, *args, "--smoke"], env={**os.environ, "PYTHONPATH": f"{LAB}/installed/e4b",
                                                                      "OMP_NUM_THREADS": "1"}).returncode
    sys.path.insert(0, "/root/tc1")
    import rgp_reduce
    rec = rgp_reduce.fake()
    if scene in ("silent", "load"):                          # it exits 0 and wrote nothing; it raised while loading
        return int(scene == "load")
    if scene == "crash":                                     # killed after the warm-up: what dump() had written by then
        rec["speed"] = None
        rec.pop("probe")
    with open("reading.json", "w") as f:
        f.write("{" if scene == "reducer" else json.dumps(rec))
    return 137 if scene == "crash" else 0


def remote(tool, args):
    """ssh, scp and rsync onto this container; a remote command gets the box's PATH and none of the controller's variables."""
    if tool == "ssh":
        i = next(i for i, a in enumerate(args) if a.startswith("root@"))
        env = {"PATH": f"{BOX}:/usr/local/bin:/usr/bin:/bin", "HOME": "/root", "SCENE": os.environ["SCENE"]}
        if env["SCENE"] == "lever":
            env["E4B_CKPT_OFFLOAD"] = "1"
        if env["SCENE"] == "box-pin" and "bash -s" in " ".join(args[i + 1:]):      # the pin changed on its way to the box
            text = sys.stdin.read().replace(GNF4, "1" * 40)
            return subprocess.run(["bash", "-c", " ".join(args[i + 1:])], input=text, text=True, env=env).returncode
        os.execve("/bin/bash", ["bash", "-c", " ".join(args[i + 1:]) or "exit 0"], env)
    ends = [a.split(":", 1)[1] if a.startswith("root@") else a for a in args if a.startswith(("root@", "/"))]
    if tool == "scp":
        for f in ends[:-1]:
            shutil.copy(f, ends[-1])
        return 0
    shutil.copytree(ends[-2], ends[-1], dirs_exist_ok=True)
    return 0


def scene(name):
    want, line = SCENES[name]
    run = f"{OUT}/{name}"
    shutil.rmtree(run, ignore_errors=True)
    shutil.rmtree("/root/tc1", ignore_errors=True)
    os.makedirs(run)
    os.makedirs("/root/.cache/huggingface", exist_ok=True)
    token = "/root/.cache/huggingface/token"
    if os.path.exists(token):
        os.remove(token)
    if name == "token":
        open(token, "w").write("not-a-token")
    data = f"{LAB}/{name}-data/data.json"
    os.makedirs(os.path.dirname(data), exist_ok=True)
    shutil.copy(f"{LAB}/data.json", data)
    stage = [f"{REPO}/bench/{f}" for f in STAGE.split()] + [data]
    if name == "data":
        open(data, "a").write(" ")
    if name == "staged":
        alt = f"{LAB}/alt/rgp_reduce.py"
        os.makedirs(os.path.dirname(alt), exist_ok=True)
        open(alt, "w").write(open(stage[3]).read() + "\n")
        stage[3] = alt
    env = {**os.environ, "SCENE": name, "PATH": f"{LAB}/controller:{os.environ['PATH']}", "HF_TOKEN_FILE": "/dev/null",
           "GNF4_SHA": "1" * 40 if name == "pin" else GNF4, "TC1_BOX": "A", "TC1_RUNNER": "rgp_run.sh", "TC1_EXTRA_STAGE": " ".join(stage),
           "TC1_POLL_S": "2", "E4B_RENT_SSH_HOST": "box", "E4B_RENT_SSH_PORT": "22", "E4B_RENT_SSH_OPTS": "-o X=y", "E4B_RENT_RUN_DIR": run,
           "E4B_RENT_RUN_ID": f"rehearsal-{name}", "E4B_RENT_DEADLINE_EPOCH": str(int(time.time()) + 1500), "E4B_RENT_INSTANCE_ID": "0"}
    t0 = time.time()
    with open(f"{run}/drive.log", "w") as f:
        rc = subprocess.run(["bash", f"{REPO}/bench/rgp/rgp_drive.sh"], env=env, stdout=f, stderr=subprocess.STDOUT, cwd=REPO).returncode
    text = open(f"{run}/tc1/summary.txt").read() if os.path.exists(f"{run}/tc1/summary.txt") else ""
    bad = [] if rc == want else [f"driver rc {rc}, not {want}"]
    read = [f"{run}/{n}" for n in ("tc1/summary.txt", "drive.log", "tc1/verdict.json", "tc1/logs/tripwire.log")]
    if not any(line in open(f).read() for f in read if os.path.exists(f)):
        bad.append(f"no {line!r}")
    v = json.load(open(f"{run}/tc1/verdict.json")) if os.path.exists(f"{run}/tc1/verdict.json") else {}
    good = sorted(k for k in v if k[0] == "P" and v[k].get("verdict") in ("HELD", "LICENSED"))
    may = {"record": ["P1", "P2", "P5", "P6"], "crash": ["P5"]}.get(name, [])     # killed after the warm-up: its sync count is whole
    if good != may or (name in ("good", "crash", "silent", "load", "record")) != bool(v):
        bad.append(f"verdict {v.get('verdict')} with {good} HELD or LICENSED")
    if os.path.exists("/root/rgp-e4bsrc"):
        bad.append("the premise's checkout was left behind")
    print(f"{'FAIL' if bad else 'PASS'} {name}: driver rc {rc}, verdict {v.get('verdict')}, {time.time() - t0:.0f} s {'; '.join(bad)}", flush=True)
    if bad:                                                  # the logs may not outlive the container
        with open(f"{run}/drive.log") as f:
            why = open(f"{run}/tc1/logs/tripwire.log").read()[-600:] if "TRIPWIRE FAIL" in text else ""
            print("\n".join("    " + x for x in (text[-2500:] + why + "\n--- drive.log\n" + f.read()[-1500:]).splitlines()), flush=True)
    return not bad


def main(names):
    os.makedirs(f"{LAB}/site", exist_ok=True)
    os.makedirs(BOX, exist_ok=True)
    os.makedirs(f"{LAB}/controller", exist_ok=True)
    open(f"{LAB}/site/sitecustomize.py", "w").write(SITE)
    for n, text in BINS.items():
        open(f"{BOX}/{n}", "w").write(text)
    for n in ("ssh", "scp", "rsync"):
        open(f"{LAB}/controller/{n}", "w").write(f'#!/bin/bash\nexec /usr/local/bin/python {REPO}/bench/rgp/rgp_rehearse.py {n} "$@"\n')
    subprocess.run(f"chmod +x {BOX}/* {LAB}/controller/*", shell=True, check=True)
    sys.path[:0] = [f"{REPO}/tests", REPO, f"{REPO}/bench/rpx", f"{REPO}/bench/p140"]
    os.makedirs(f"{LAB}/tiny", exist_ok=True)
    from test_rpx_kit import _tiny_checkpoint
    _tiny_checkpoint(f"{LAB}/tiny")
    ok = [scene(n) for n in (names or SCENES)]
    print(f"REHEARSAL {'OK' if all(ok) else 'RED'}: {sum(ok)} of {len(ok)} scenes", flush=True)
    return 0 if all(ok) else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(standin(a[1:]) if a[:1] == ["standin"] else remote(a[0], a[1:]) if a[:1] and a[0] in ("ssh", "scp", "rsync") else main(a))
