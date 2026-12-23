"""Lane OFP's box script and driver (bench/ofp/ofp_run.sh, ofp_drive.sh), run for real in a sandbox: every refusal and exit
code, the order of the parts, and one whole run with the real measurement scripts on a tiny CPU model (never a reading).
Stand-ins: the card probe, the install, the tripwire's subject (tested apart below), the premise's result, the download."""
import json
import os
import re
import signal
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OFP = os.path.join(ROOT, "bench", "ofp")
sys.path.insert(0, OFP)
from test_ofp_kit import long_record, peak_record, tiny  # noqa: E402,F401  (the fixture and the made-up records)

RUN = open(os.path.join(OFP, "ofp_run.sh")).read()
DRIVE = open(os.path.join(OFP, "ofp_drive.sh")).read()
PIN = re.search(r"^GNF4_PIN=([0-9a-f]{40})", RUN, re.M).group(1)
NONCE = "ab" * 32
CARD = "ok torch=2.8.0+cu128 cc=12.0 name=NVIDIA_GeForce_RTX_5090"
STAGED = re.search(r'^FILES="([^"]+)"', RUN, re.M).group(1).split()

PYTHON = """#!{exe}
import json, os, signal, sys
a, f = sys.argv[1:], json.load(open({fakes!r}))
open({calls!r}, "a").write(" ".join(a)[:80].replace("\\n", " ") + "\\n")
if a[0] == "-":
    src = sys.stdin.read()
    if "# ofp cuda probe" in src:
        print(f["probe"]); sys.exit(0)
    if "# ofp tripwire" in src:
        print("ofp tripwire stand-in"); sys.exit(f["trip_rc"])
    sys.exit("a heredoc the sandbox does not know")
if a[:2] == ["-m", "pip"]:
    sys.exit(f["pip_rc"])
if a[:2] == ["-m", "pytest"]:
    print(f["premise"]); sys.exit(f["premise_rc"])
if a[0] == "-c" and "snapshot_download" in a[1]:
    print(f["snap"]); sys.exit(0)
if a[0] in f["canned"]:
    rc, name, rec = f["canned"][a[0]]
    if name:
        open(os.path.join(a[a.index("--outdir") + 1], name), "w").write(rec if isinstance(rec, str) else json.dumps(rec))
    if rc == "TERM":
        os.kill(os.getppid(), signal.SIGTERM); sys.exit(0)
    sys.exit(rc)
os.execv(sys.executable, [sys.executable] + a + f["extra"].get(a[0], []))
"""


def sandbox(tmp, *, data="[]", registered=None, mem_kb=100 << 20, cgroup="max", disk=300, env=None, omit=(), **fakes):
    """Run ofp_run.sh with its fixed paths moved under ``tmp`` and the box's tools replaced; returns (rc, dir, calls, text)."""
    import hashlib
    root, bin_ = tmp / "root", tmp / "bin"
    w = root / "tc1"
    w.mkdir(parents=True)
    bin_.mkdir()
    (tmp / "meminfo").write_text(f"MemTotal: {mem_kb} kB\nMemAvailable: {mem_kb} kB\n")
    (tmp / "cg").mkdir()
    (tmp / "cg" / "memory.max").write_text(cgroup + "\n")
    text = RUN
    want = registered or hashlib.sha256(data.encode()).hexdigest()
    for old, new in (("/root/", f"{root}/"), ("/proc/meminfo", str(tmp / "meminfo")), ("/sys/fs/cgroup/", f"{tmp}/cg/"),
                     (re.search(r"^DATA_SHA=([0-9a-f]{64})", RUN, re.M).group(1), want)):
        assert old in text
        text = text.replace(old, new)
    (w / "ofp_run.sh").write_text(text)
    for f in STAGED:
        src = next((p for p in (os.path.join(OFP, f), os.path.join(ROOT, "bench", "bix", f), os.path.join(ROOT, "bench", "p140", f))
                    if os.path.exists(p)), None)
        if f not in omit:
            (w / f).write_text(data if f == "data.json" else open(src).read())
    f = {"probe": CARD, "trip_rc": 0, "pip_rc": 0, "premise": "240 passed, 3 warnings in 61.20s (0:01:01)", "premise_rc": 0,
         "snap": str(tmp), "clone_rc": 0, "extra": {},
         "canned": {"ofp_peak.py": [0, "peak.json", peak_record()], "ofp_sustain.py": [0, "sustain.json", long_record()]}, **fakes}
    (tmp / "fakes.json").write_text(json.dumps(f))
    tools = {"python": PYTHON.format(exe=sys.executable, fakes=str(tmp / "fakes.json"), calls=str(tmp / "calls")),
             "pip": "#!/bin/sh\necho torch==2.8.0\n", "git": f"#!/bin/sh\n[ \"$1\" = clone ] && mkdir -p {root}/ofp-e4bsrc\nexit {f['clone_rc']}\n",
             "df": f"#!/bin/sh\necho Avail\necho ' {disk}G'\n", "nvidia-smi": "#!/bin/sh\necho stand-in\n",
             "lscpu": "#!/bin/sh\necho 'Model name: stand-in'\n"}
    for name, body in tools.items():
        (bin_ / name).write_text(body)
        (bin_ / name).chmod(0o755)
    e = {"PATH": f"{bin_}{os.pathsep}{os.environ['PATH']}", "HOME": str(tmp), "PYTHONPATH": ROOT, "OMP_NUM_THREADS": "2",
         "HF_HUB_OFFLINE": "1", "TC1_RUN_NONCE": NONCE, "E4B_SHA": "1" * 40, "GNF4_SHA": PIN, **(env or {})}
    r = subprocess.run(["bash", str(w / "ofp_run.sh")], env=e, capture_output=True, text=True, timeout=600)
    calls = (tmp / "calls").read_text() if (tmp / "calls").exists() else ""
    assert (w / f"TC1_EXIT_CODE.{NONCE}").read_text().strip() == str(r.returncode), r.stderr[-2000:]
    assert (w / f"TP_DONE.{NONCE}").exists() and (w / f"TC1_SUCCESS.{NONCE}").exists() == (r.returncode == 0)
    assert (w / "TC1_RUN_NONCE").read_text().strip() == NONCE and not (root / "ofp-e4bsrc").exists()
    return r.returncode, w, calls, (w / "summary.txt").read_text()


def void(rec, key):
    if key == "cells":
        rec["cells"][0]["binding"] = "stock_full made 3 exact-row copies"
    else:
        rec["binding"] = ["lm1 staged nothing"]
    return rec


BEFORE_INSTALL = [
    (9, {"env": {"GNF4_SHA": "2" * 40}}), (9, {"env": {"E4B_BACKWARD_PREFETCH": "0"}}), (9, {"env": {"NF4_QLORA_X": "1"}}),
    (9, {"env": {"HF_TOKEN": "x"}}), (9, {"omit": ("bix_box.py",)}), (10, {"probe": "no-torch ImportError"}), (10, {"probe": ""}),
    (18, {"probe": "no-cuda torch 2.8.0+cu128"}), (28, {"probe": CARD.replace("2.8.0", "2.9.0")}),
    (15, {"probe": CARD.replace("5090", "4090")}), (15, {"probe": CARD.replace("12.0", "8.9")}), (13, {"disk": 119}),
    (16, {"mem_kb": 59 << 20}), (16, {"cgroup": str(59 << 30)}), (19, {"registered": "0" * 64})]


@pytest.mark.parametrize("rc,kw", BEFORE_INSTALL)
def test_refusals_before_the_install(tmp_path, rc, kw):
    got, w, calls, text = sandbox(tmp_path, **kw)
    assert got == rc and f"REFUSED rc={rc}" in text and (w / "REFUSAL").read_text().startswith(f"REFUSED rc={rc}")
    assert "-m pip" not in calls and "ofp_peak.py" not in calls


@pytest.mark.parametrize("rc,kw", [
    (9, {"pip_rc": 1}), (9, {"trip_rc": 1}), (9, {"clone_rc": 1}), (25, {"premise_rc": 1, "premise": "1 failed, 239 passed in 60s"}),
    (25, {"premise": "239 passed, 1 skipped in 60.00s"}), (25, {"premise": "no tests ran in 0.01s"}), (10, {"snap": "/nowhere/at/all"})])
def test_refusals_before_a_measurement(tmp_path, rc, kw):
    got, _, calls, text = sandbox(tmp_path, **kw)
    assert got == rc and f"REFUSED rc={rc}" in text and "ofp_peak.py" not in calls


def test_part_p_gates_part_s(tmp_path):
    ok = long_record()
    for i, (rc, peak) in enumerate([(30, [1, None, None]), (30, [0, "peak.json", void(peak_record(), "cells")]),
                                    (22, [0, "peak.json", "{not json"]), (130, ["TERM", "peak.json", peak_record()])]):
        d = tmp_path / str(i)
        d.mkdir()
        got, _, calls, _ = sandbox(d, canned={"ofp_peak.py": peak, "ofp_sustain.py": [0, "sustain.json", ok]})
        assert got == rc and "ofp_peak.py" in calls and "ofp_sustain.py" not in calls


def test_part_s_failing_keeps_part_p(tmp_path):
    for i, sustain in enumerate([[1, None, None], [0, "sustain.json", void(long_record(), "binding")]]):
        d = tmp_path / str(i)
        d.mkdir()
        got, w, _, _ = sandbox(d, canned={"ofp_peak.py": [0, "peak.json", peak_record()], "ofp_sustain.py": sustain})
        assert got == 31 and json.loads((w / "verdict.json").read_text())["q2"]["shipped"]["verdict"] == "SHORT"


def test_a_clean_run(tmp_path):
    got, w, calls, text = sandbox(tmp_path, cgroup=str(70 << 30))
    v = json.loads((w / "verdict.json").read_text())
    assert got == 0 and "REFUSED" not in text and not (w / "REFUSAL").exists()
    assert v["q1_sustained"]["verdict"] == "HOLDS" and calls.index("ofp_peak.py") < calls.index("ofp_sustain.py")


def test_rehearse_the_whole_box(tmp_path, tiny):  # noqa: F811
    """The real scripts and the real reducer from the box's flat folder; a CPU run always reduces to UNTESTED."""
    got, w, _, text = sandbox(tmp_path, data=(tiny / "data.json").read_text(), snap=str(tiny / "tiny"), canned={}, extra={
        "ofp_peak.py": ["--smoke", "--rows", "32"], "ofp_sustain.py": ["--smoke", "--steps", "8", "--cycle", "4", "--packed-row", "32"]})
    assert got == 0, text + (w / "logs" / "peak.log").read_text()[-2000:]
    v = json.loads((w / "verdict.json").read_text())
    assert v["q2"]["shipped"]["verdict"] == v["q1_sustained"]["verdict"] == "UNTESTED"
    assert "OFP_PEAK" in text and "steps=8" in text
    assert json.loads((w / "peak.json").read_text())["versions"]["gnf4_sha"] == PIN


# ------------------------------------------------------------------------------------- the tripwire and the driver --

@pytest.mark.parametrize("broken", [None, "e4b", "gnf4", "transformers", "bnb", "torch", "tree", "exact"])
def test_tripwire(monkeypatch, broken):
    """The box's own tripwire text, against a stand-in install: it passes when all pins hold, and each broken one stops it."""
    torch, tr = pytest.importorskip("torch"), pytest.importorskip("transformers")
    import importlib.metadata as md

    import experts4bit_qlora
    import ofp_common
    code = re.search(r"<<'PYT'[^\n]*\n(.*?)\nPYT\n", RUN, re.S).group(1)
    e4b, gnf4 = "1" * 40, PIN
    got = {"experts4bit-qlora": "3" * 40 if broken == "e4b" else e4b, "grouped-nf4-gemm": "3" * 40 if broken == "gnf4" else gnf4}

    class Dist:
        def __init__(self, name):
            self.name = name

        def read_text(self, _):
            return json.dumps({"vcs_info": {"commit_id": got[self.name]}})
    monkeypatch.setattr(md, "distribution", Dist)
    monkeypatch.setattr(md, "version", lambda n: {"bitsandbytes": "0.51.0" if broken == "bnb" else "0.50.2"}.get(n, "0"))
    monkeypatch.setattr(tr, "__version__", "5.27.1" if broken == "transformers" else "5.18.0")
    monkeypatch.setattr(torch, "__version__", "2.9.0" if broken == "torch" else "2.8.0+cu128")
    if broken != "tree":
        monkeypatch.setattr(experts4bit_qlora, "__file__", "/x/site-packages/experts4bit_qlora/__init__.py")
    monkeypatch.setattr(ofp_common, "exact_available", lambda: broken != "exact")
    for k in [k for k in os.environ if k.startswith(("E4B_", "GNF4_", "NF4_QLORA_"))]:
        monkeypatch.delenv(k)
    monkeypatch.setenv("E4B_SHA", e4b)
    monkeypatch.setenv("GNF4_SHA", gnf4)
    if broken is None:
        exec(compile(code, "tripwire", "exec"), {})
    else:
        with pytest.raises(AssertionError):
            exec(compile(code, "tripwire", "exec"), {})


def test_driver_registers_every_box_code(tmp_path):
    codes = {int(c) for c in re.findall(r"(?:refuse|finish) (\d+)", RUN)} - {0}
    listed = {int(c) for c in re.search(r'TC1 "([\d ]+)"', DRIVE).group(1).split()} | {13, 14, 17, 18}
    assert codes <= listed and listed - codes == {14, 17}
    repo = tmp_path / "repo"
    for d in ("bench/ofp", "bench/tc1", "bench/common"):
        (repo / d).mkdir(parents=True)
    (repo / "bench/ofp/ofp_drive.sh").write_text(DRIVE)
    (repo / "bench/common/drive_tail.sh").write_text(open(os.path.join(ROOT, "bench/common/drive_tail.sh")).read())
    out = tmp_path / "run" / "tc1"
    out.mkdir(parents=True)
    (out / "TC1_RUN_NONCE").write_text(NONCE)

    def drive(tc1_rc, box_rc, token="/dev/null"):
        (repo / "bench/tc1/tc1_drive.sh").write_text(f"exit {tc1_rc}\n")
        (out / f"TC1_EXIT_CODE.{NONCE}").write_text(str(box_rc))
        return subprocess.run(["bash", str(repo / "bench/ofp/ofp_drive.sh")], capture_output=True, text=True, env={
            "PATH": os.environ["PATH"], "E4B_RENT_RUN_DIR": str(tmp_path / "run"), "HF_TOKEN_FILE": token}).returncode
    assert [drive(26, c) for c in sorted(codes)] == sorted(codes)
    assert drive(26, 77) == 26 and drive(0, 0) == 0 and drive(23, 0) == 23 and drive(0, 0, token="/x/token") == 78
    assert signal.SIGTERM and "finish 130" in RUN
