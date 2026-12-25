# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane VSQ's box side, rehearsed on a CPU before a card is rented: bench/vsq/vsq_run.sh itself, in lane KML's sandbox (tests/test_kml_box.py says what is
real there and what stands in), through its exits.

Real here beside that: vsq_box.py, vsq_select.py on three made-up files, and vsq_run.py with its processes, as in tests/test_vsq_smoke.py. The staged settings
are set to that file's fewer steps, items and pairs, and the pins that are still open to made-up ones.

This file is also the sandbox's python: ``python test_vsq_box.py --box-python <arguments>``."""
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

ROOT, HERE = Path(__file__).resolve().parents[1], Path(__file__).resolve()
VSQ = ROOT / "bench" / "vsq"


def _load(name, path, *beside):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path[:0] = map(str, beside)
    try:
        spec.loader.exec_module(mod)
    finally:
        for x in beside:
            sys.path.remove(str(x))
    return mod


kmlbox = _load("vsq_kml_box_tests", ROOT / "tests" / "test_kml_box.py")


# -- the sandbox's python ----------------------------------------------------------------------------------------------------------------------
def _measure(argv):
    """vsq_run.py as staged: its parent on the tiny model, its processes with the stand-ins."""
    import vsq_run  # noqa: F401  the staged files come first, so the rehearsal's imports find them
    smoke = _load("vsq_smoke", ROOT / "tests" / "test_vsq_smoke.py")
    assert Path(smoke.V.__file__).parent == Path.cwd() == Path(smoke.R.__file__).parent
    if argv[1] in ("train", "read"):
        return smoke.worker(argv[1:])
    argv[argv.index("--model") + 1] = str(kmlbox._box() / "tiny")
    return vsq_run.main([*argv[1:], "--device", "cpu"])


def _files(repo, name, *, repo_type, revision, local_dir):
    assert (repo, repo_type, revision) == ("GEM/viggo", "dataset", "f" * 40)
    out = Path(shutil.copy(kmlbox._box() / "files" / name, local_dir))
    if kmlbox._says("other_rows") and name == "test.csv":
        out.write_text(out.read_text(encoding="utf-8-sig") + "x,inform(name[X]),X.\n", encoding="utf-8")
    return str(out)


def _box_python(argv):
    bare = argv[1:] if argv[0] == "-u" else argv
    name = Path(bare[0]).name
    if name not in ("vsq_box.py", "vsq_run.py", "vsq_reduce.py"):
        return kmlbox._box_python(argv)
    with open(kmlbox._box() / "calls.txt", "a") as f:
        f.write(" ".join(argv) + "\n")
    sys.path[:0] = [os.getcwd(), str(kmlbox._box() / "site"), str(ROOT)]
    sys.executable = str(kmlbox._box() / "bin" / "python3")
    if name == "vsq_run.py":
        return _measure(bare)
    if name == "vsq_reduce.py":
        import runpy
        sys.argv = bare
        runpy.run_path(bare[0], run_name="__main__")
        return 0
    box, sandbox, says = _load("vsq_box", Path(bare[0]).resolve()), kmlbox._box(), kmlbox._says
    box.kml.door.__defaults__ = (sandbox, str(sandbox))
    box.kml.shutil = types.SimpleNamespace(copy=shutil.copy, disk_usage=lambda p: types.SimpleNamespace(free=(says("disk") or 300) * 10 ** 9))
    if bare[1] == "door":
        import host_facts
        host_facts.cpu_loop_mops = lambda: says("mops") or 24.0
    if bare[1] == "tripwire":
        import torch
        kmlbox._cuda(torch)
        smoke = kmlbox._load("tpeak_smoke", ROOT / "tests" / "test_tpeak_census_smoke.py")
        sys.modules["nf4_grouped"], sys.modules["nf4_route"] = smoke._kernel_modules()
        from experts4bit_qlora.engines import rope_train
        rope_train.triton = rope_train.triton or object()
    if bare[1] in ("fetch", "items"):
        import huggingface_hub
        (sandbox / "index.json").write_text(json.dumps({"metadata": {"total_size": 1}}))
        huggingface_hub.hf_hub_download = _files if bare[1] == "items" else lambda *a, **k: str(sandbox / "index.json")
        box.kml.fetch.__defaults__ = (0.05,)
    return box.main(bare[1:])


if __name__ == "__main__":
    assert sys.argv[1] == "--box-python"
    sys.path.pop(0)                                        # tests/, which a box's python doesn't have
    try:
        sys.exit(_box_python(sys.argv[2:]))
    except SystemExit as e:
        raise SystemExit(e.code) from None

import pytest  # noqa: E402

torch = pytest.importorskip("torch")
pytest.importorskip("nf4_qlora")
if int(subprocess.run(["bash", "-c", "echo ${BASH_VERSINFO[0]}"], capture_output=True, text=True).stdout or 0) < 4:
    pytest.skip("the box script reads its command with bash 4's mapfile", allow_module_level=True)
smoke = _load("vsq_smoke_tests", ROOT / "tests" / "test_vsq_smoke.py")
box = _load("vsq_box_tests", VSQ / "vsq_box.py", ROOT / "bench" / "kml", ROOT / "bench" / "common", VSQ)
E4B, GNF4 = "a" * 40, "b" * 40


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    at = tmp_path_factory.mktemp("tiny")
    smoke.build(at / "tiny")
    (at / "files").mkdir()
    for part, name in {"train": "train.csv", "dev": "validation.csv", "test": "test.csv"}.items():
        with open(at / "files" / name, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, ("gem_id", "mr", "ref"))
            w.writeheader()
            w.writerows(r for r, p in smoke.raw() if p == part)
    return at


class Sandbox(kmlbox.Sandbox):
    def __init__(self, at, tiny):
        self.at, self.w = at, at / "root" / "tc1"
        self.w.mkdir(parents=True)
        (at / "bin").mkdir()
        (at / "site").mkdir()
        (at / "proc").mkdir()
        for f in box.FILES:                                # flat, as the driver copies them. The frozen items are made below, and the plan may still be missing
            if (ROOT / f).exists():
                shutil.copy(ROOT / f, self.w)
        for tool, text in {"python3": f'#!/bin/sh\nexec "{sys.executable}" "{HERE}" --box-python "$@"\n', "nvidia-smi": kmlbox.SMI, "git": "#!/bin/sh\n"}.items():
            (at / "bin" / tool).write_text(text)
            (at / "bin" / tool).chmod(0o755)
        (at / "proc" / "cpuinfo").write_text("".join(f"processor\t: {i}\nmodel name\t: A CPU @ 5 GHz\nphysical id\t: 0\ncore id\t\t: {i % 8}\n\n" for i in range(16)))
        (at / "proc" / "meminfo").write_text("MemTotal:       131072000 kB\n")
        for x in ("tiny", "files"):
            (at / x).symlink_to(tiny / x)
        (self.w / "VSQ-PREREG.md").write_text("a plan\n")
        self.edit("vsq_run.sh", ("/root/", f"{at}/root/"))
        n = smoke.SMALL
        shas = {f: hashlib.sha256((tiny / "files" / f).read_bytes()).hexdigest() for f in ("train.csv", "validation.csv", "test.csv")}
        pins = f"E4B_SHA, GNF4_SHA, ITEMS_REVISION, ITEMS_SHA256 = {E4B!r}, {GNF4!r}, {'f' * 40!r}, {shas!r}"            # over whatever the plan has pinned by now
        self.edit("vsq_reduce.py", ("\n\ndef undecided():", f"\n{pins}\n\n\ndef undecided():"), ('"2.14.1+cu130"', repr(torch.__version__)),
                  ("tuple(range(21, 29))", repr(n["SEEDS"])), ("100, (50, 100), 8", f"{n['STEPS']}, {n['READ_AT']}, {n['ROWS_A_STEP']}"), ('"optimizer": "adamw_8bit"', '"optimizer": "adamw"'))
        made = subprocess.run([sys.executable, "vsq_select.py", "freeze", str(tiny / "files")], cwd=self.w, capture_output=True, text=True, check=True).stdout
        (self.w / "vsq_items.json").write_text(made)

    def run(self, part="pilot", env=None, **case):
        env = self.env(**{"KML_CASE": json.dumps(case), "E4B_SHA": E4B, "GNF4_SHA": GNF4, "TC1_FAMILIES": part, "HF_HUB_OFFLINE": "1", **(env or {})})
        p = subprocess.run(["bash", "vsq_run.sh"], cwd=self.w, env=env, capture_output=True, text=True, timeout=1500)
        self.out = p.stdout + p.stderr
        self.summary = (self.w / "summary.txt").read_text()
        assert (self.w / "TC1_EXIT_CODE.n0").read_text().strip() == str(p.returncode), self.out[-2000:]
        assert (self.w / "TP_DONE.n0").exists() and (self.w / "TC1_SUCCESS.n0").exists() == (p.returncode == 0)
        assert not (self.at / "root" / "vsq-work").exists()
        return p.returncode

    @property
    def calls(self):
        f = self.at / "calls.txt"                          # a run that is refused by the shell alone starts no python
        return f.read_text() if f.exists() else ""

    def told(self):
        return self.out[-3000:] + "".join(f"\n== {f}\n{f.read_text()[-1500:]}" for f in (self.w / "run" / "logs").glob("*.log"))


def test_the_pilot_through_the_box_script(tmp_path, tiny):
    s = Sandbox(tmp_path, tiny)
    assert s.run("pilot") == 0, s.told()
    assert "PILOT gain" in s.summary and "does not serve" in s.summary and "ITEMS 39 train, 4 dev, 6 test, 1 examples" in s.summary, s.summary
    assert json.loads((s.w / "run" / "pilot.json").read_text())["serves"] is False and not (s.w / "run" / "vsq_verdict.json").exists()
    order = [next(i for i, line in enumerate(s.calls.splitlines()) if what in line) for what in
             ("vsq_box.py check", "vsq_box.py door", "-m venv", "-r requirements.txt", "--no-deps triton==3.7.1", "tripwire", "vsq_box.py items", "vsq_box.py fetch", "vsq_box.py argv", "vsq_run.py pilot")]
    assert order == sorted(order)


def test_the_second_machine_s_pairs_through_the_box_script(tmp_path, tiny):
    s = Sandbox(tmp_path, tiny)
    assert s.run("pairs:22") == 0, s.told()
    d = json.loads((s.w / "run" / "vsq_verdict.json").read_text())
    assert d["verdict"] == "INCOMPLETE" and list(d["pairs"]) == ["22"] and d["untrained"] == {} and "VSQ INCOMPLETE 1 pairs" in s.summary
    assert d["pairs"]["22"]["machine"] == 1 and d["machines"][0]["cpu"] == "A CPU @ 5 GHz" and d["machines"][0]["driver"] == "595.99"


def test_a_slow_machine_ends_the_pilot(tmp_path, tiny):
    s = Sandbox(tmp_path, tiny)
    s.edit("vsq_reduce.py", ("24.0, 30.0", "24.0, 1e-6"))
    assert s.run("pilot") == 21 and "SLOW plain-20" in s.summary, s.told()


@pytest.mark.parametrize("code, why, env, case", [
    (78, "E4B_SHA", {"E4B_SHA": "0" * 40}, {}), (78, "NF4_QLORA_ONE_WRITE", {"NF4_QLORA_ONE_WRITE": "1"}, {}), (78, "names no part", {"TC1_FAMILIES": ""}, {}),
    (78, "names no part", {"TC1_FAMILIES": "pairs:99"}, {}), (78, "names no part", {"TC1_FAMILIES": "pilot:21"}, {}), (78, "no deadline", {"TC1_DEADLINE_EPOCH": ""}, {}),
    (13, "free disk", {}, {"disk": 80}), (18, "Mops", {}, {"mops": 9.0}), (18, "is not an RTX 5090", {"CARD_SAYS": "NVIDIA GeForce RTX 4090, 24564, 595.99"}, {})])
def test_a_box_that_is_refused_costs_no_install(tmp_path, tiny, code, why, env, case):
    s = Sandbox(tmp_path, tiny)
    assert s.run(env=env, **case) == code and why in s.summary, s.out[-2000:]
    assert "pip" not in s.calls and "fetch" not in s.calls


@pytest.mark.parametrize("code, why, case", [(9, "install rc=1", {"pip": True}), (9, "was installed from 000", {"commit": True}), (29, "not the pinned", {"other_rows": True}), (15, "model rc=15", {"model": True})])
def test_an_install_or_a_download_that_fails_ends_the_run(tmp_path, tiny, code, why, case):
    s = Sandbox(tmp_path, tiny)
    assert s.run(**case) == code and why in s.summary, s.out[-2000:]
    assert "vsq_run.py" not in s.calls


def test_a_changed_file_is_refused(tmp_path, tiny):
    s = Sandbox(tmp_path, tiny)
    s.edit("host_facts.py", ("def ", "def  "))
    assert s.run() == 78 and "host_facts.py is" in s.summary and "pip" not in s.calls


def test_nothing_is_staged_while_a_pin_is_open_or_the_plan_is_a_draft(tmp_path, monkeypatch):
    monkeypatch.setattr(box.red, "undecided", lambda: ["E4B_SHA"])
    with pytest.raises(box.Refused, match="E4B_SHA still open"):
        box.stage(ROOT)
    monkeypatch.setattr(box.red, "undecided", lambda: [])
    (tmp_path / "bench" / "vsq").mkdir(parents=True)
    (tmp_path / box.PLAN).write_text("a DRAFT\n")
    with pytest.raises(box.Refused, match="still a draft"):
        box.stage(tmp_path)
