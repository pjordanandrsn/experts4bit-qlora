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
from test_ofp_kit import OURS, as_arm, long_record, peak_record, tiny  # noqa: E402,F401  (the fixture and the made-up records)

RUN = open(os.path.join(OFP, "ofp_run.sh")).read()
DRIVE = open(os.path.join(OFP, "ofp_drive.sh")).read()
PIN = re.search(r"^GNF4_PIN=([0-9a-f]{40})", RUN, re.M).group(1)
TREE = re.search(r"^PKG_TREE=([0-9a-f]{40}) ", RUN, re.M).group(1)
NONCE = "ab" * 32
CARD = "ok torch=2.8.0+cu128 cc=12.0 name=NVIDIA_GeForce_RTX_5090"
CONFIG = os.path.join(ROOT, "tests", "fixtures", "topology_controls", "qwen3-30b-a3b")      # the pinned revision's own config.json
STAGED = re.search(r'^FILES="([^"]+)"', RUN, re.M).group(1).split()

PYTHON = """#!{exe}
import json, os, signal, subprocess, sys, time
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
    print(f["cfg"] if a[2:] == ["config.json"] else f["snap"]); sys.exit(0)
if a[0] == "-c" and "ofp_peak.check" in a[1]:
    if f["estimates"] != "real":
        print("ofp estimates stand-in"); sys.exit(f["estimates"])
    card = "import torch; torch.cuda.get_device_capability = lambda *_: (12, 0); torch.__version__ = torch.torch_version.TorchVersion('2.8.0+cu128'); "
    sys.exit(subprocess.run([sys.executable, "-W", "ignore", "-c", card + a[1]] + a[2:]).returncode)
if a[0] in f["canned"] and a[0] not in f["hang"]:
    rc, name, rec = f["canned"][a[0]]
    if name:
        open(os.path.join(a[a.index("--outdir") + 1], name), "w").write(rec if isinstance(rec, str) else json.dumps(rec))
    if rc == "TERM":
        os.kill(os.getppid(), signal.SIGTERM); sys.exit(0)
    sys.exit(rc)
if a[0] in f["hang"]:
    time.sleep(30)
rc = subprocess.run([sys.executable] + a + f["extra"].get(a[0], [])).returncode
if rc == 0 and a[0] in f["dress"]:                      # a CPU record given a card's fields, so the box's own gate is exercised
    path = os.path.join(a[a.index("--outdir") + 1], {{"ofp_peak.py": "peak.json", "ofp_sustain.py": "sustain.json"}}[a[0]])
    d = json.load(open(path))
    d["smoke"] = False
    sys.path.insert(0, os.getcwd())
    from ofp_reduce import frozen
    for m in [c["measured"] for c in d.get("cells", [])] + d.get("where", []) + d.get("long", []):      # the copies a CPU does not record
        n, mb, tiny = 48, m["micro_batches"], m["layers"]                                                  # and the registered depth
        m.update(layers=n, bpf={{"consumed": m["bpf"]["consumed"] + n - tiny if m["bpf"]["consumed"] else 0}},
                 xmb={{k: v * n // tiny for k, v in m["xmb"].items()}})
        m["by_policy"] = {{"sync": n, "prefetch": n - 1}} if m["arm"][:2] == "lm" else {{"sync": 2 * n * mb}}
    if a[0] == "ofp_peak.py":
        d["device_total"] = 32 * 10 ** 9
        for c in d["cells"]:                            # run at an eighth of the registered lengths, to be quick on a CPU
            c["tokens"], c["row_tokens"] = 8 * c["tokens"], 8 * c["row_tokens"]
            c["estimate"] = frozen(c["arm"], c["tokens"])
            c["measured"].update(peak_requested=9 * 10 ** 8, peak_alloc=9 * 10 ** 8 + 4096, peak_reserved=10 ** 9)
    else:
        n = len(d["long"])
        d["long"] = [{{**d["long"][i % n], "step": i, "cycle": i // d["cycle"]}} for i in range(480)]
    json.dump(d, open(path, "w"))
sys.exit(rc)
"""


def sandbox(tmp, *, data="[]", registered=None, mem_kb=100 << 20, cgroup="max", disk=300, env=None, omit=(), change=(), **fakes):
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
    for old, new in change:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (w / "ofp_run.sh").write_text(text)
    for f in STAGED:
        src = next((p for p in (os.path.join(OFP, f), os.path.join(ROOT, "bench", "bix", f), os.path.join(ROOT, "bench", "p140", f))
                    if os.path.exists(p)), None)
        if f not in omit:
            (w / f).write_text(data if f == "data.json" else open(src).read())
    f = {"probe": CARD, "trip_rc": 0, "pip_rc": 0, "premise": "240 passed, 3 warnings in 61.20s (0:01:01)", "premise_rc": 0,
         "snap": str(tmp), "cfg": CONFIG, "estimates": 0, "clone_rc": 0, "tree": TREE, "extra": {}, "hang": [], "dress": [],
         "canned": {"ofp_peak.py": [0, "peak.json", peak_record()], "ofp_sustain.py": [0, "sustain.json", long_record()]}, **fakes}
    (tmp / "fakes.json").write_text(json.dumps(f))
    tools = {"python": PYTHON.format(exe=sys.executable, fakes=str(tmp / "fakes.json"), calls=str(tmp / "calls")),
             "pip": "#!/bin/sh\necho torch==2.8.0\n", "git": f"#!/bin/sh\n[ \"$1\" = clone ] && mkdir -p {root}/ofp-e4bsrc\n[ \"$2 $3 $4\" = '{root}/ofp-e4bsrc rev-parse HEAD:experts4bit_qlora' ] && echo '{f['tree']}'\nexit {f['clone_rc']}\n",
             "df": f"#!/bin/sh\necho Avail\necho ' {disk}G'\n", "nvidia-smi": "#!/bin/sh\necho stand-in\n",
             "lscpu": "#!/bin/sh\necho 'Model name: stand-in'\n"}
    for name, body in tools.items():
        (bin_ / name).write_text(body)
        (bin_ / name).chmod(0o755)
    e = {"PATH": f"{bin_}{os.pathsep}{os.environ['PATH']}", "HOME": str(tmp), "PYTHONPATH": ROOT, "OMP_NUM_THREADS": "1",
         "HF_HUB_OFFLINE": "1", "TC1_RUN_NONCE": NONCE, "E4B_SHA": "1" * 40, "GNF4_SHA": PIN, **(env or {})}
    r = subprocess.run(["bash", str(w / "ofp_run.sh")], env=e, capture_output=True, text=True, timeout=600)
    calls = (tmp / "calls").read_text() if (tmp / "calls").exists() else ""
    assert (w / f"TC1_EXIT_CODE.{NONCE}").read_text().strip() == str(r.returncode), r.stderr[-2000:]
    assert (w / f"TP_DONE.{NONCE}").exists() and (w / f"TC1_SUCCESS.{NONCE}").exists() == (r.returncode == 0)
    assert (w / "TC1_RUN_NONCE").read_text().strip() == NONCE and not (root / "ofp-e4bsrc").exists()
    return r.returncode, w, calls, (w / "summary.txt").read_text()


def void(rec, key):
    """The record whose first cell or step ran as another arm, as the script would have written it."""
    if key == "cells":
        rec[key][0]["binding"] = as_arm(rec[key][0]["measured"], "lm1")
    else:
        rec["binding"] = [as_arm(rec[key][0], "lm4")]
    return rec


def spoil(rec, key, **kw):
    """The record with one cell (``cells``), one step (``long``) or its top level (None) changed."""
    (rec if key is None else rec[key][0]).update(kw)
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
    (9, {"pip_rc": 1}), (9, {"trip_rc": 1}), (9, {"clone_rc": 1}), (34, {"premise_rc": 1, "premise": "1 failed, 239 passed in 60s"}),
    (34, {"premise": "239 passed, 1 skipped in 60.00s"}), (34, {"premise": "no tests ran in 0.01s"}), (10, {"snap": "/nowhere/at/all"}),
    (10, {"cfg": "/nowhere/at/all"}), (10, {"cfg": ""}), (33, {"estimates": 1}), (9, {"tree": "3" * 40}), (9, {"tree": ""})])
def test_refusals_before_a_measurement(tmp_path, rc, kw):
    got, _, calls, text = sandbox(tmp_path, **kw)
    assert got == rc and f"REFUSED rc={rc}" in text and "ofp_peak.py" not in calls
    if "tree" in kw:                                            # another package, even one priced alike: before the premise and the weights
        assert "the package tree is" in text and "-m pytest" not in calls and calls.count("snapshot_download") == 1


def test_the_registered_package_tree():
    """The plan, the box and the driver mean one tree; the driver reads the box script's."""
    text = open(os.path.join(OFP, "OFP-PREREG.md")).read()
    assert re.findall(r"`([0-9a-f]{40})`: this lane changes no package", text) == [TREE] and "PKG_TREE" in DRIVE and TREE not in DRIVE


@pytest.mark.parametrize("change,ok", [((), True), ([(" CUBLAS_WORKSPACE_CONFIG=:4096:8\n", " CUBLAS_WORKSPACE_CONFIG=\n")], False), (None, False)])
def test_the_estimates_are_checked_before_the_premise_and_the_weights(tmp_path, tiny, change, ok):  # noqa: F811
    """The real check on the pinned model's own config, with the card's and torch's names made up: it passes on main's estimator, and
    refuses another setting, another model (None), and #2319's estimator with that kernel."""
    pytest.importorskip("transformers")
    from experts4bit_qlora import recipe
    released = getattr(recipe, "_compact_grad_released", bool)() is True        # #2319 is in this tree, and prices that kernel's release
    kw = {"cfg": str(tiny / "tiny")} if change is None else {"change": change}
    got, w, calls, text = sandbox(tmp_path, estimates="real", snap="/nowhere/at/all", **kw)
    log = (w / "logs" / "estimates.log").read_text()
    if ok and not released:
        assert got == 10 and "OFP_ESTIMATES as registered, 12 cells" in text and "-m pytest" in calls      # and only then the weights
    else:
        assert got == 33 and "REFUSED rc=33" in text and "OFP REFUSED" in text and "-m pytest" not in calls, log
        assert calls.count("snapshot_download") == 1 and "clone" not in "".join(os.listdir(w / "logs"))
    assert ok or "12 of 12 cells off" in log                     # another setting or model moves every cell
    if ok and released:                                          # the plan's own list of where the two prices part
        wrong = json.loads(log[log.index("{"):])
        assert wrong == {"lm4@2048": {"group": -402653184}, **{f"{a}@4096": {"shipped": -201326592, "terms": -201326592, "group": -805306368 if a == "lm4" else -201326592}
                                                               for a in ("stock_full", "lm1", "lm4")}}


@pytest.mark.parametrize("rc,peak", [
    (30, lambda: [1, None, None]), (30, lambda: [0, None, None]), (30, lambda: [0, "peak.json", {}]),               # failed; wrote nothing
    (30, lambda: [1, "peak.json", peak_record()]),                                                     # failed after a whole record
    (30, lambda: [0, "peak.json", {**peak_record(), "cells": []}]), (30, lambda: [0, "peak.json", {**peak_record(), "smoke": True}]),
    (30, lambda: [0, "peak.json", void(peak_record(), "cells")]),
    (30, lambda: [0, "peak.json", spoil(peak_record(), "cells", binding=True)]), (30, lambda: [0, "peak.json", spoil(peak_record(), "cells", estimate={})]),
    (30, lambda: [0, "peak.json", spoil(peak_record(), "cells", measured={**peak_record()["cells"][0]["measured"], "peak_requested": float("nan")})]),
    (30, lambda: [0, "peak.json", spoil(peak_record(), "cells", tokens=1)]),
    (32, lambda: [0, "peak.json", "{not json"]), (130, lambda: ["TERM", "peak.json", peak_record()])])
def test_part_p_gates_part_s(tmp_path, rc, peak):
    got, _, calls, text = sandbox(tmp_path, canned={"ofp_peak.py": peak(), "ofp_sustain.py": [0, "sustain.json", long_record()]})
    assert got == rc and "ofp_peak.py" in calls and "ofp_sustain.py" not in calls, text


def test_an_out_of_memory_error_ends_part_p_and_not_the_box(tmp_path):
    rec = peak_record()
    for i, c in enumerate(rec["cells"][-2:]):
        del c["measured"]
        c.pop("binding")
        c.update({"oom": OURS} if i == 0 else {"skipped": "after an out-of-memory error"})
    got, w, calls, _ = sandbox(tmp_path, canned={"ofp_peak.py": [0, "peak.json", rec], "ofp_sustain.py": [0, "sustain.json", long_record()]})
    assert got == 0 and "ofp_sustain.py" in calls
    assert json.loads((w / "verdict.json").read_text())["q2"]["shipped"]["verdict"] == "SHORT"


@pytest.mark.parametrize("sustain", [
    lambda: [1, None, None], lambda: [0, None, None], lambda: [1, "sustain.json", long_record()],
    lambda: [0, "sustain.json", void(long_record(), "long")], *(lambda x=x: [0, "sustain.json", {**long_record(), "binding": x}] for x in (True, 5, {"a": 1})),
    lambda: [0, "sustain.json", spoil(long_record(), "long", loss=float("nan"))],
    lambda: [0, "sustain.json", {**long_record(), "long": long_record()["long"][:192]}],
    lambda: [0, "sustain.json", spoil(long_record(), "long", wall_s=-1.0)]])
def test_part_s_failing_keeps_part_p(tmp_path, sustain):
    got, w, _, text = sandbox(tmp_path, canned={"ofp_peak.py": [0, "peak.json", peak_record()], "ofp_sustain.py": sustain()})
    assert got == 31 and json.loads((w / "verdict.json").read_text())["q2"]["shipped"]["verdict"] == "SHORT", text


@pytest.mark.parametrize("rc,says,change,hang", [
    (30, "part P exited 142", ("lim 1200 python ofp_peak.py", "lim 1 python ofp_peak.py"), ["ofp_peak.py"]),
    (31, "part S exited 142", ("lim 3600 python ofp_sustain.py", "lim 1 python ofp_sustain.py"), ["ofp_sustain.py"]),
    (32, "the reducer exited 142", ("lim 60 python ofp_reduce.py", "lim 1 python ofp_reduce.py"), ["ofp_reduce.py"]),
    (10, "no probe output", ("BUDGET_S=6300", "BUDGET_S=0"), [])])
def test_a_step_that_hangs_is_cut(tmp_path, rc, says, change, hang):
    """142 is a kill by the step's own limit: a step that merely failed, or ended late, exits otherwise."""
    got, _, _, text = sandbox(tmp_path, change=[change], hang=hang)
    assert got == rc and says in text, text


def test_every_slow_step_has_a_limit():
    """The box ends itself within its budget, inside the two hours the plan allows."""
    assert int(re.search(r"^BUDGET_S=(\d+)", RUN, re.M).group(1)) <= 6600
    body = "\n".join(x for x in RUN.splitlines() if not x.lstrip().startswith("#"))
    body = re.sub(r"<<'(PY[A-Z])'.*?\n\1\n", "\n", body, flags=re.S)
    for tool in (r"python(?: -m| -c| -| \w+\.py)", r"pip freeze", r"nvidia-smi --", r"git (?:clone|-C)", r"sh -c 'apt"):
        found = [m.start() for m in re.finditer(tool, body)]
        assert found and all(re.search(r"lim \d+ $", body[:i]) for i in found), tool


def test_a_clean_run(tmp_path):
    got, w, calls, text = sandbox(tmp_path, cgroup=str(70 << 30))
    v = json.loads((w / "verdict.json").read_text())
    assert got == 0 and "REFUSED" not in text and not (w / "REFUSAL").exists() and v["gate"] == {"P": "OK", "S": "OK"}
    assert v["q1_sustained"]["verdict"] == "HOLDS" and calls.index("ofp_peak.py") < calls.index("ofp_sustain.py")


def test_rehearse_the_whole_box(tmp_path, tiny):  # noqa: F811
    """The real scripts and the real reducer from the box's flat folder, at short lengths. The CPU records are then given a
    card's fields and the registered lengths, so that they pass the gate; without that the box stops after part P."""
    scripts = {"ofp_peak.py": ["--smoke", "--rows", "32", "64", "128", "256"], "ofp_sustain.py": ["--smoke", "--steps", "16", "--packed-row", "32"]}
    kw = {"data": (tiny / "data.json").read_text(), "snap": str(tiny / "tiny"), "canned": {}, "extra": scripts}
    got, w, _, text = sandbox(tmp_path, dress=list(scripts), **kw)
    assert got == 0, text + (w / "logs" / "peak.log").read_text()[-2000:]
    v, peak = json.loads((w / "verdict.json").read_text()), json.loads((w / "peak.json").read_text())
    six = [n + s for s in ("", "_2319") for n in ("shipped", "terms", "group")]
    assert {k: v["q2"][k]["verdict"] for k in six} == dict.fromkeys(six, "COVERS")
    assert v["q1_sustained"]["complete"] is True and "OFP_PEAK" in text and "steps=16" in text
    assert v["q1_where"]["dropped"] == [] and set(v["q1_where"]["packed"]) == {"stock_full", "lm1"}
    assert peak["versions"]["gnf4_sha"] == PIN and peak["versions"]["cublas_workspace"] == ":4096:8"


def test_a_cpu_record_stops_the_box(tmp_path):
    got, _, calls, _ = sandbox(tmp_path, canned={"ofp_peak.py": [0, "peak.json", {**peak_record(peak=0), "smoke": True}]})
    assert got == 30 and "ofp_sustain.py" not in calls


# ------------------------------------------------------------------------------------- the tripwire and the driver --

@pytest.mark.parametrize("broken", [None, "e4b", "gnf4", "transformers", "bnb", "torch", "tree"])
def test_tripwire(monkeypatch, broken):
    """The box's own tripwire text, against a stand-in install: it passes when all pins hold, and each broken one stops it."""
    torch, tr = pytest.importorskip("torch"), pytest.importorskip("transformers")
    import importlib.metadata as md

    import experts4bit_qlora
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
    own = {int(c) for c in re.findall(r"\bexit (\d+)", open(os.path.join(ROOT, "bench/tc1/tc1_drive.sh")).read())} - {0}
    assert {22, 25} <= own and not own & codes                   # a box code never reads as the driver's own failure
    repo = tmp_path / "repo"
    for d in ("bench/ofp", "bench/tc1", "bench/common"):
        (repo / d).mkdir(parents=True)
    (repo / "bench/ofp/ofp_drive.sh").write_text(DRIVE)
    (repo / "bench/common/drive_tail.sh").write_text(open(os.path.join(ROOT, "bench/common/drive_tail.sh")).read())
    (repo / "bench/ofp/ofp_run.sh").write_text(RUN)
    out, bin_ = tmp_path / "run" / "tc1", tmp_path / "bin"
    out.mkdir(parents=True)
    bin_.mkdir()
    (out / "TC1_RUN_NONCE").write_text(NONCE)

    def drive(tc1_rc, box_rc, token="/dev/null", tree=TREE, sha=None):
        (bin_ / "git").write_text(f"#!/bin/sh\n[ \"$*\" = '-C {repo} rev-parse {sha or 'HEAD'}:experts4bit_qlora' ] && echo '{tree}'\n")
        (bin_ / "git").chmod(0o755)
        (repo / "bench/tc1/tc1_drive.sh").write_text(f"exit {tc1_rc}\n")
        (out / f"TC1_EXIT_CODE.{NONCE}").write_text(str(box_rc))
        return subprocess.run(["bash", str(repo / "bench/ofp/ofp_drive.sh")], capture_output=True, text=True, env={
            "PATH": f"{bin_}{os.pathsep}{os.environ['PATH']}", "E4B_RENT_RUN_DIR": str(tmp_path / "run"), "HF_TOKEN_FILE": token,
            **({"E4B_SHA": sha} if sha else {})}).returncode
    assert [drive(26, c) for c in sorted(codes)] == sorted(codes)
    assert drive(26, 77) == 26 and drive(0, 0) == 0 and drive(23, 0) == 23 and drive(0, 0, token="/x/token") == 78
    assert drive(0, 0, tree="3" * 40) == 78 == drive(0, 0, tree="")
    assert drive(0, 0, sha="4" * 40) == 0                        # tc1_drive.sh keeps a commit it is given: that one's tree is read, not HEAD's
    (repo / "bench/ofp/ofp_run.sh").write_text("")               # nothing registered never equals nothing read
    assert drive(0, 0, tree="") == 78
    assert signal.SIGTERM and "finish 130" in RUN
