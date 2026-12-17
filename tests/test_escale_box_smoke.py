# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane ESCALE's box kit, rehearsed on a CPU before its one paid run (bench/escale/, ESCALE-PREREG.md, #2226).

The rehearsal runs ``bench/escale/escale_run.sh`` ITSELF in a sandbox: the files the manifest template stages and the ones
``tc1_drive.sh`` always stages, copied flat as it copies them, started with the environment it passes and nothing else. Every
``python ...`` the script starts is a real separate process: the constraint line, pip, the tripwire from the script's own
here-document, the twelve ``escale_measure.py`` processes running the real ``main()`` (the routing, the independent reference,
the identity check, the compile record, the profiler read, the graph timing and the rotation, the K25 arm's tables, remap and
arms), and the real ``escale_reduce.py``. e4b is this checkout: the measurement reads its served K25 plans and the tripwire its
served call.

Short rehearsals after it walk the script's other exits: a grouped-nf4-gemm commit that is not the pin, a box under the disk
floor, pip failing, the tripwire failing, a first process that leaves no receipt, and a later process that dies.

Stood in for, because a CPU host has none of them (each checks its caller against the signature it replaces):
- grouped-nf4-gemm's ``int4_b32``, ``nf4_grouped`` and ``nf4_smallm``: the builders as the chained builder's arithmetic (its
  wrapper's row caps and Triton's 2^20-element refusal kept), K25 as a small dense product over the live tiles only, each launch
  recorded into the capture or the profile that is open, with a synthetic kernel time;
- CUDA: ``is_available``, the device's name and capability, ``synchronize``, ``Event``, ``CUDAGraph`` / ``graph`` (a graph
  replays the stand-in launches recorded while it was captured), ``empty_cache``, ``torch.profiler.profile``, ``.to("cuda")``;
  torch's and triton's versions, set to the image's;
- on the box's side: pip, ``nvidia-smi``, ``lscpu``, GNU ``df`` and ``git``.

Edits to the staged copies besides the paths: the tripwire's three kernel blob ids, set to the stand-ins'; and the staged
reducer's sizes (``CALLS``, ``REPS``, ``PROF_CALLS``, ``GEMM_REPS``, ``GEMM_ITERS``, the families' layers and widths), so a CPU
finishes in a minute. The reducer's registered rules are tested on their own in tests/test_escale_reduce.py; the real kernels'
identity in tests/test_escale_identity_interp.py.

Not reached from here: the real kernels and their compile, CUDA graphs, the profiler, tc1_drive.sh.

This file is also the sandbox's ``python``: ``python test_escale_box_smoke.py --box-python <arguments>``.
"""
import hashlib
import importlib.util
import json
import os
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

if __name__ != "__main__":
    pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
ESCALE = REPO / "bench" / "escale"
E4B_SHA, RUN_NONCE = "e4b0" * 10, "5m0ke" * 8
BASH = shutil.which("bash") or "/bin/bash"
DRIVE_STAGE = ("bench/tc1/tc1_run.sh", "bench/tc1/tc1_arm.py", "bench/tc1/tc1_reduce.py", "bench/tp4/tp4_alpaca.py",
               "bench/flagship-matrix/drivers/n9_datasets.py", "bench/flagship-matrix/ds_manifest.json")
#: the staged reducer's sizes in the rehearsal (registered value -> rehearsal value)
SIZES = (("CALLS = 100 ", "CALLS = 4 "), ("REPS = 21 ", "REPS = 3 "), ("PROF_CALLS = 20 ", "PROF_CALLS = 2 "),
         ("GEMM_REPS, GEMM_ITERS = 21, 5", "GEMM_REPS, GEMM_ITERS = 3, 2"), ("COMPILE_S = 600 ", "COMPILE_S = 8 "),
         ('"qwen36": {"layers": 40, "gu": (1024, 2048), "dn": (2048, 512)',
          '"qwen36": {"layers": 2, "gu": (64, 128), "dn": (128, 64)'),
         ('"qwen3": {"layers": 48, "gu": (1536, 2048), "dn": (2048, 768)',
          '"qwen3": {"layers": 2, "gu": (128, 128), "dn": (128, 64)'))

# --------------------------------------------------------------------------- #
# the stand-in kernel modules, written into the sandbox's site as pip would leave them
# --------------------------------------------------------------------------- #

HOOKS = '''"""The rehearsal's launch record (tests/test_escale_box_smoke.py): stand-in launches go into the capture or the profile open."""

CAPTURE = []        # the graphs being captured: lists of launches to replay
PROFILE = []        # the profiles open: lists of kernel events


class _Range:
    def __init__(self, start, end):
        self.start, self.end = start, end


class _Event:
    """A kernel event as torch.profiler's ``events()`` yields one."""
    def __init__(self, name, us):
        self.name, self.device_type, self.time_range = name, "DeviceType.CUDA", _Range(0.0, us)   # exact durations


class Variant:
    def __init__(self, regs, spills, shared):
        self.n_regs, self.n_spills = regs, spills
        self.metadata = type("Meta", (), {"shared": shared, "num_warps": 4})()


class Jit:
    """A Triton JIT function's per-device cache, as P155's reader walks it."""
    def __init__(self, name):
        self.__name__ = name
        self.device_caches = {0: ({}, None)}

    def compiled(self, key, regs=255, spills=0, shared=1024):
        self.device_caches[0][0].setdefault(key, Variant(regs, spills, shared))


def _junk(t):
    """What a captured launch leaves in its output before any replay: NaN where it would be a GEMM's values. Integer tables
    keep their values, because the measurement's own torch ops between launches (an index_select over ``order``) run on the
    CPU at capture here, where on a card they would be captured too."""
    import torch
    return torch.full_like(t, float("nan")) if t.is_floating_point() else t.clone()


def launch(name, us, thunk):
    """One stand-in kernel launch. Under capture it computes nothing into its floating-point outputs, as a CUDA graph capture
    runs nothing: it hands back buffers of the right shapes and records a replay that computes into them."""
    if CAPTURE:
        shaped = thunk()                                     # shapes only (a real launch knows them from its arguments)
        bufs = tuple(_junk(t) for t in shaped) if isinstance(shaped, tuple) else _junk(shaped)

        def replay():
            res = thunk()
            for b, r in (zip(bufs, res) if isinstance(bufs, tuple) else ((bufs, res),)):
                b.copy_(r)
        CAPTURE[-1].append(replay)
        return bufs
    out = thunk()
    if PROFILE:
        PROFILE[-1].append(_Event(name, us))
    return out
'''

CHAINED = '''
def _chained(expert_ids, n_experts, block_m, tiles_budget):
    """grouped-nf4-gemm's build_group_tiles_device arithmetic (nf4_grouped.py at b4c44dbf), on whatever device the ids are."""
    dev = expert_ids.device
    ids = expert_ids.to(torch.int64)
    order = torch.argsort(ids, stable=True)
    counts = torch.zeros(n_experts, dtype=torch.int64, device=dev)
    counts.scatter_add_(0, ids, torch.ones_like(ids))
    row_off = torch.cumsum(counts, 0) - counts
    tpe = (counts + block_m - 1) // block_m
    tile_off = torch.cumsum(tpe, 0) - tpe
    j = torch.arange(tiles_budget, dtype=torch.int64, device=dev)
    e = (torch.searchsorted(tile_off, j, right=True) - 1).clamp_(0, n_experts - 1)
    i = j - tile_off.index_select(0, e)
    rows = (counts.index_select(0, e) - i * block_m).clamp_(0, block_m)
    live = (j < tile_off[-1] + tpe[-1]) & (i < tpe.index_select(0, e))
    rows = torch.where(live, rows, torch.zeros_like(rows))
    row0 = torch.where(live, row_off.index_select(0, e) + i * block_m, torch.zeros_like(rows))
    grp = torch.where(live, e, torch.zeros_like(e))
    return row0.to(torch.int32), rows.to(torch.int32), grp.to(torch.int32), order, counts
'''

INT4_B32 = '''"""Stand-in for grouped-nf4-gemm's int4_b32 (the tile builders only): tests/test_escale_box_smoke.py."""
import torch

from escale_smoke_hooks import Jit, launch
''' + CHAINED + '''
_tile_table_r1 = Jit("_tile_table_r1")
_tile_table_cumsum_mp = Jit("_tile_table_cumsum_mp")
LIMIT = 1 << 20


def _np2(n):
    return 1 << (max(1, int(n)) - 1).bit_length()


class CompilationError(Exception):
    pass


def build_group_tiles_fused(expert_ids, n_experts: int, block_m: int, tiles_budget=None, *, lean=False, sorted_ids=False,
                            warps=4, rank="pairwise", rchunk=None, programs=None, _hist=True, _owners=None):
    r = expert_ids.numel()
    cap = 1024 if rank == "cumsum" else 256
    if r > cap:
        raise ValueError(f"fused tile builder is decode-only (R <= {cap} with rank={rank!r}); got R={r}")
    eb, rb = _np2(n_experts), _np2(r)
    if programs is not None and programs > 1:
        ebp = _np2(-(-n_experts // programs))
        if ebp * _np2(n_experts + 1) > LIMIT:
            raise CompilationError(f"at 53:10: numel ({ebp * _np2(n_experts + 1)}) exceeds triton maximum tensor numel ({LIMIT})")
        jit, name, us = _tile_table_cumsum_mp, "_tile_table_cumsum_mp", 3.0 + 0.4 * eb * rb / 16384
    else:
        if rank == "pairwise" and eb * rb > LIMIT:
            raise CompilationError(f"at 30:8: numel ({eb * rb}) exceeds triton maximum tensor numel ({LIMIT})")
        jit, name = _tile_table_r1, "_tile_table_r1"
        us = 9.3 * eb * rb / 16384 if rank == "pairwise" else 4.0 + 0.5 * eb * rb / 16384
    jit.compiled((n_experts, r, rank, programs), spills=0 if eb * rb <= 16384 else 104)
    tb = -(-r // block_m) + n_experts if tiles_budget is None else tiles_budget

    def thunk():
        t = _chained(expert_ids, n_experts, block_m, tb)
        return t + ((expert_ids.index_select(0, t[3]),) if sorted_ids else ())
    return launch(name, us, thunk)
'''

NF4_GROUPED = '''"""Stand-in for grouped-nf4-gemm's nf4_grouped (the chained builder only): tests/test_escale_box_smoke.py."""
import torch

from escale_smoke_hooks import launch
''' + CHAINED + '''

def build_group_tiles_device(expert_ids, n_experts: int, block_m: int, tiles_budget=None):
    tb = -(-expert_ids.numel() // block_m) + n_experts if tiles_budget is None else tiles_budget
    return launch("chained_builder", 40.0, lambda: _chained(expert_ids, n_experts, block_m, tb))
'''

NF4_SMALLM = '''"""Stand-in for grouped-nf4-gemm's nf4_smallm (K25 only): tests/test_escale_box_smoke.py. Each live tile's rows times its
expert's bytes; empty slots do nothing, as K25's zero-row tiles exit."""
import torch

from escale_smoke_hooks import Jit, launch

_gemm_nf4_grouped_smallm = Jit("_gemm_nf4_grouped_smallm")


def gemm_nf4_grouped_smallm(x, packed, absmax, t_row0, t_rows, t_group, order=None, *, block_n=32, kc=256, warps=4,
                            stages=2, lut="tree", dot_bf16=None, scatter=None, gather_div=1):
    if lut not in ("pair", "load", "tree", "prmt") or kc not in (64, 128, 256):
        raise ValueError(f"lut={lut!r} kc={kc}")
    _gemm_nf4_grouped_smallm.compiled((block_n, kc, warps, stages, lut, x.shape[1]), regs=80)

    def thunk():
        R = order.numel() if gather_div != 1 else x.shape[0]
        E, N, kh = packed.shape
        out = torch.zeros(R, N, dtype=torch.bfloat16, device=x.device)
        for g in torch.nonzero(t_rows > 0).flatten().tolist():
            n, r0, e = int(t_rows[g]), int(t_row0[g]), int(t_group[g])
            idx = torch.arange(r0, r0 + n)
            src = order[idx] // gather_div if order is not None else idx
            y = (x[src].float()[:, :kh] @ (packed[e].float() / 255.0 - 0.5).t()) * absmax[e].float().mean()
            out[scatter[idx] if scatter is not None else idx] = y.to(torch.bfloat16)
        return out
    return launch("_gemm_nf4_grouped_smallm", 50.0, thunk)
'''

STANDINS = {"int4_b32.py": INT4_B32, "nf4_grouped.py": NF4_GROUPED, "nf4_smallm.py": NF4_SMALLM}   # what pip "installs"


def _blob(text):
    data = text.encode()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _dist_info(site, name, version, commit):
    d = Path(site) / f"{name.replace('-', '_')}-{version}.dist-info"
    d.mkdir(parents=True, exist_ok=True)
    (d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    (d / "direct_url.json").write_text(json.dumps({"url": f"https://github.com/x/{name}.git",
                                                   "vcs_info": {"vcs": "git", "commit_id": commit}}))


# --------------------------------------------------------------------------- #
# CUDA, the profiler and the versions, stood in
# --------------------------------------------------------------------------- #

def install_fakes():
    import time

    try:
        import bitsandbytes  # noqa: F401  (imported while CUDA still reads as absent: it picks its backend at import)
    except ImportError:
        pass
    import torch
    import torch.profiler

    import escale_smoke_hooks as hooks
    cuda = torch.cuda
    cuda.is_available = lambda: True
    cuda.synchronize = lambda *a, **k: None
    cuda.empty_cache = lambda: None
    cuda.get_device_name = lambda *a: "NVIDIA GeForce RTX 5090 (a CPU standing in)"
    cc = (8, 9) if os.environ.get("ESCALE_SMOKE_FAIL") == "tripwire" else (12, 0)
    cuda.get_device_capability = lambda *a: cc

    class Event:
        def __init__(self, enable_timing=False):
            self.t = None

        def record(self, *a):
            self.t = time.perf_counter()

        def synchronize(self):
            return None

        def elapsed_time(self, other):
            return (other.t - self.t) * 1000.0

    class CUDAGraph:
        def __init__(self):
            self.ops = []

        def replay(self):
            for op in self.ops:
                op()

    class graph:
        def __init__(self, g, *a, **k):
            self.g = g

        def __enter__(self):
            hooks.CAPTURE.append(self.g.ops)
            return self.g

        def __exit__(self, *exc):
            hooks.CAPTURE.pop()
            return False

    class profile:
        """torch.profiler as escale-5090-1's box behaved: the first session of a process delivers every kernel record, and
        a later one loses its first record (ESCALE-PREREG-AMENDMENT-1.md)."""
        sessions = [0]

        def __init__(self, *a, **k):
            self.evs = []

        def __enter__(self):
            hooks.PROFILE.append(self.evs)
            profile.sessions[0] += 1
            return self

        def __exit__(self, *exc):
            hooks.PROFILE.pop()
            return False

        def events(self):
            return list(self.evs[1:] if profile.sessions[0] > 1 else self.evs)

    cuda.Event, cuda.CUDAGraph, cuda.graph = Event, CUDAGraph, graph
    torch.profiler.profile = profile
    real_to = torch.Tensor.to

    def cpu(x):
        return "cpu" if (isinstance(x, str) and x.startswith("cuda")) or (isinstance(x, torch.device) and x.type == "cuda") else x

    def to(self, *a, **k):
        if "device" in k:
            k["device"] = cpu(k["device"])
        return real_to(self, *[cpu(x) for x in a], **k)
    torch.Tensor.to = to
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.__version__ = "2.8.0+cu128"
    sys.modules["triton"] = types.SimpleNamespace(__version__="3.4.0")


# --------------------------------------------------------------------------- #
# the sandbox's ``python``
# --------------------------------------------------------------------------- #

def _paths():
    """sys.path as the box's interpreter orders it: the script's directory, the sandbox's site (the stand-in kernels and pip's
    records), the checkout (experts4bit_qlora), then everything else."""
    rest = [p for p in sys.path if p != str(REPO)]
    sys.path[:] = [os.getcwd(), os.environ["ESCALE_SMOKE_SITE"], str(REPO)] + rest[1:]


def _box_python(argv):
    """One ``python ...`` call of escale_run.sh. Every call is logged; a call this file has not seen exits 97."""
    with open(os.environ["ESCALE_SMOKE_LOG"], "a") as f:
        f.write(json.dumps({"argv": argv, "cwd": os.getcwd()}) + "\n")
    fail = os.environ.get("ESCALE_SMOKE_FAIL", "")
    site = os.environ["ESCALE_SMOKE_SITE"]
    if argv[:3] == ["-m", "pip", "install"]:
        if fail == "pip":
            print("the smoke test's injected failure", file=sys.stderr)
            return 1
        cons = argv[argv.index("-c") + 1]
        assert Path(cons).read_text().split() == ["torch==2.8.0+cu128", "triton==3.4.0"], "pip runs held by the image's pins"
        for name, text in STANDINS.items():
            (Path(site) / name).write_text(text)
        gnf4 = next(a for a in argv if "grouped-nf4-gemm.git@" in a).rsplit("@", 1)[1]
        e4b = next(a for a in argv if "experts4bit-qlora.git@" in a).rsplit("@", 1)[1]
        _dist_info(site, "grouped-nf4-gemm", "0.51.0", gnf4)
        _dist_info(site, "experts4bit-qlora", "0.0.0+smoke", e4b)
        assert "bitsandbytes==0.50.2" in argv
        return 0
    _paths()
    if argv[:1] == ["-c"]:                                                  # the constraint line; the receipt count
        if "import torch, triton" in argv[1]:
            install_fakes()
        sys.argv = ["-c"] + argv[2:]
        exec(compile(argv[1], "<-c>", "exec"), {"__name__": "__main__"})
        return 0
    if argv[:1] == ["-"]:                                                   # the tripwire, from the script's here-document
        install_fakes()
        sys.argv = list(argv)
        exec(compile(sys.stdin.read(), "<escale_run.sh tripwire>", "exec"), {"__name__": "__main__"})
        return 0
    if argv and os.path.basename(argv[0]) == "escale_measure.py":         # the box's processes and their guarded compiles
        tag = argv[1] + "_" + "_".join(argv[i + 1] for i, a in enumerate(argv) if a in ("--kind", "--experts", "--family"))
        if tag == fail:
            print(f"the smoke test's injected failure in {tag}", file=sys.stderr)
            return 1
        if argv[1] == "warm":
            cell = "_".join(argv[argv.index(k) + 1] for k in ("--arm", "--experts", "--batch"))
            if cell == os.environ.get("ESCALE_SMOKE_SLOW_WARM"):
                import time
                time.sleep(60)                                             # a compile that outlives COMPILE_S
        import torch
        torch.set_num_threads(1)
        install_fakes()
        sys.argv = list(argv)
        try:
            runpy.run_path(argv[0], run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (None, 0):
                return exc.code if isinstance(exc.code, int) else 1
        return 0
    if argv[:1] == ["escale_reduce.py"]:
        sys.argv = list(argv)
        try:
            runpy.run_path(argv[0], run_name="__main__")
        except SystemExit as exc:
            return exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        return 0
    print(f"smoke: escale_run.sh called python in a way this test has not seen: {argv!r}", file=sys.stderr)
    return 97


# --------------------------------------------------------------------------- #
# the sandbox: what tc1_drive.sh stages, where it stages it, started as it starts it
# --------------------------------------------------------------------------- #

def _template():
    return json.loads((ESCALE / "escale_manifest_template.json").read_text())


def _template_command():
    words = shlex.split(_template()["command"])
    env = dict(w.split("=", 1) for w in words if re.match(r"^[A-Z0-9_]+=", w))
    return env, [w for w in words if not re.match(r"^[A-Z0-9_]+=", w)]


def _stage(root, **more_env):
    env, driver = _template_command()
    assert driver == ["bash", "bench/tc1/tc1_drive.sh"], driver
    w = root / "tc1"
    for d in (w / "logs", root / "bin", root / "site"):
        d.mkdir(parents=True)
    (root / "site" / "escale_smoke_hooks.py").write_text(HOOKS)              # the stand-ins' launch record (not grouped-nf4-gemm's)
    staged = list(DRIVE_STAGE) + env["TC1_EXTRA_STAGE"].split()
    assert f"bench/escale/{env['TC1_RUNNER']}" in staged, "tc1_drive refuses a runner that is not a staged file"
    for rel in staged:
        shutil.copy(REPO / rel, w / Path(rel).name)                       # scp $STAGE root@box:$W/ is flat
    runner = w / env["TC1_RUNNER"]
    text = runner.read_text()
    assert text.count("W=/root/tc1;") == 1 and " " not in str(root)
    blobs = dict(re.findall(r'"(int4_b32|nf4_grouped|nf4_smallm)": "([0-9a-f]{40})"', text))
    assert len(blobs) == 3
    for mod, blob in blobs.items():
        text = text.replace(blob, _blob(STANDINS[mod + ".py"]))
    runner.write_text(text.replace("/root/", f"{root}/"))
    reducer = w / "escale_reduce.py"
    src = reducer.read_text()
    for old, new in SIZES:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    reducer.write_text(src)
    me = shlex.quote(str(Path(__file__).resolve()))
    shims = {"python": f'exec {shlex.quote(sys.executable)} {me} --box-python "$@"',
             "pip": "exit 0", "git": "exit 0", "lscpu": "echo 'Model name: a CPU'",
             "df": 'case "$*" in *--output=avail*) echo Avail; echo "${ESCALE_SMOKE_FREE_GB:-500}G";; '
                   '*) echo "sandbox 500G 100G 400G 20% /root";; esac',
             "nvidia-smi": "echo 'a CPU standing in for cuda:0, 0 MiB, 0, 0 W, 0 MHz'"}
    for name, body in shims.items():
        (root / "bin" / name).write_text(f"#!/bin/sh\n{body}\n")
        (root / "bin" / name).chmod(0o755)
    box_env = {"PATH": f"{root / 'bin'}:/usr/bin:/bin", "HOME": str(root),
               "TC1_BOX": env["TC1_BOX"], "TC1_RUN_ID": "escale-smoke", "TC1_RUN_NONCE": RUN_NONCE,
               "TC1_DEADLINE_EPOCH": "0", "TC1_INSTANCE_ID": "0", "E4B_SHA": E4B_SHA, "GNF4_SHA": env["GNF4_SHA"],
               "ESCALE_SMOKE_LOG": str(root / "python_calls.jsonl"), "ESCALE_SMOKE_SITE": str(root / "site"), **more_env}
    return w, runner, box_env


def _calls(root):
    log = root / "python_calls.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _rehearse(root, **more_env):
    w, runner, env = _stage(root, **more_env)
    with open(w / "outer.log", "w") as outer:                             # nohup env $PASS bash $RUNNER > outer.log
        done = subprocess.run([BASH, runner.name], cwd=w, env=env, stdin=subprocess.DEVNULL, stdout=outer,
                              stderr=subprocess.STDOUT, timeout=1800)
    return types.SimpleNamespace(root=root, w=w, rc=done.returncode, calls=_calls(root), env=env)


def _evidence(w):
    logs = "".join(f"\n--- logs/{p.name} (tail)\n" + "\n".join(p.read_text(errors="replace").splitlines()[-15:])
                   for p in sorted((w / "logs").glob("*.log")))
    summary = (w / "summary.txt").read_text() if (w / "summary.txt").exists() else "(no summary.txt)"
    outer = (w / "outer.log").read_text()[-3000:] if (w / "outer.log").exists() else ""
    return f"\n--- summary.txt\n{summary}\n--- outer.log (tail)\n{outer}{logs}"


def _exit_files(run, code):
    w = run.w
    assert run.rc == code, f"escale_run.sh exited {run.rc}, not {code}{_evidence(w)}"
    assert (w / f"TC1_EXIT_CODE.{RUN_NONCE}").read_text().strip() == str(code)
    assert (w / f"TC1_SUCCESS.{RUN_NONCE}").exists() == (code == 0) and (w / f"TP_DONE.{RUN_NONCE}").exists()
    assert not (run.root / "escale-work").exists(), "finish removes the work directory on every exit"
    return (w / "summary.txt").read_text()


def _procs(run):
    out = []
    for c in run.calls:
        a = c["argv"]
        if a[:1] == ["escale_measure.py"]:
            out.append(a[1] + ":" + ":".join(a[i + 1] for i, x in enumerate(a) if x in ("--kind", "--experts", "--family")))
    return out


def _module(name, path=None):
    spec = importlib.util.spec_from_file_location(name, path or ESCALE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    """One rehearsal of the whole box side, shared by the tests that read what it left. T2's guarded compile at E = 4,096
    and 256 rows outlives its time limit there."""
    pytest.importorskip("bitsandbytes")                                   # e4b's import, as on the box
    return _rehearse(tmp_path_factory.mktemp("escale_box"), ESCALE_SMOKE_SLOW_WARM="T2_4096_32")


# --------------------------------------------------------------------------- #
# the script and its processes
# --------------------------------------------------------------------------- #

def test_the_box_script_is_valid_bash():
    done = subprocess.run([BASH, "-n", str(ESCALE / "escale_run.sh")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_rehearsal_finishes_as_a_finished_box_does(box):
    summary = _exit_files(box, 0)
    assert "escale tripwire OK" in summary and "ESCALE done: 12 of 12 receipts complete" in summary, _evidence(box.w)
    assert (box.w / "escale_verdict.json").exists()
    assert not any(p.suffix == ".tmp" for p in (box.w / "receipts").iterdir())


def test_the_processes_run_in_the_registered_order(box):
    R = _module("escale_reduce")
    want = [":".join(str(x) for x in p) for p in R.PROC_ORDER]
    assert want[:5] == ["tables:fixed:128", "tables:fixed:256", "tables:fixed:512", "gemm:qwen36", "gemm:qwen3"]
    assert _procs(box) == want
    first = [c["argv"][:3] for c in box.calls[:3]]
    assert first[0][:1] == ["-c"] and first[1] == ["-m", "pip", "install"] and first[2][:1] == ["-"], first


#: the guarded compile the rehearsal makes outlive its limit: T2 at E = 4,096 and 256 rows (B = 32)
SLOW = ("T2", 4096, 32)


def test_every_builder_cell_is_whole_and_its_tables_are_the_references(box):
    R = _module("escale_reduce_staged", box.w / "escale_reduce.py")
    for kind, E in R.TABLE_PROCS:
        rec = json.loads((box.w / "receipts" / f"tables_{kind}_{E}.json").read_text())
        assert rec["status"] == "ok" and rec["gnf4_commit"] == R.GNF4_PIN and rec["e4b_commit"] == E4B_SHA
        assert [c["B"] for c in rec["cells"]] == list(R.BATCHES)
        for c in rec["cells"]:
            arms, Rr = c["arms"], c["R"]
            assert set(arms) - {"S"} == set(R.arms_for(Rr)), (E, Rr, sorted(arms))
            timed = [x for x in R.ARMS if x in arms and "graph_us" in arms[x]]
            for arm, a in arms.items():
                if arm == "S":
                    assert a["of"] == timed[0] and len(a["graph_us"]) == R.REPS
                    continue
                refused = R.refusal_predicted(arm, E, Rr)
                assert a["refused"] == refused, (kind, E, Rr, arm, a.get("error"))
                assert a["elems"] == R.arm_elems(arm, E, Rr)
                if R.skipped(arm, E, Rr):
                    assert a.get("skipped") and a["identical"] is None and "graph_us" not in a, a
                    continue
                if (arm, E, c["B"]) == SLOW and kind == "fixed":
                    assert a.get("compile_timeout") is True and a["guard"]["status"] == "timeout" and "graph_us" not in a, a
                    continue
                if arm == SLOW[0] and E == SLOW[1] and a["elems"] >= R.arm_elems(*SLOW[:2], 8 * SLOW[2]):
                    assert a.get("skipped") and "ran out of time" in a["skipped"], a   # larger than the one that timed out
                    continue
                if R.guarded(arm, E, Rr):
                    assert a["guard"]["status"] == ("refused" if refused else "ok"), a
                if not refused:
                    assert a["identical"] is True and a["error"] is None, (kind, E, Rr, arm, a.get("mismatch"))
                    assert len(a["graph_us"]) == R.REPS and a["compiled"] is not None
                    assert (a["kernel_us"] is None) == (arm == "T4")
                    if arm != "T4":                       # the stand-in profiler loses one record after a process's first session
                        profiled = [x for x in R.ARMS if x in arms and arms[x].get("kernels") is not None]
                        first = c["B"] == R.BATCHES[0] and arm == profiled[0]
                        assert a["kernel_records"] == R.PROF_CALLS - (0 if first else 1), (kind, E, c["B"], arm, a)
            if timed:
                assert len(c["rotation"]) == R.REPS and all(sorted(r) == sorted(c["rotation"][0]) for r in c["rotation"])
            order = [x for x in arms if x != "S"]
            n_ref = sum(R.refusal_predicted(x, E, Rr) for x in order)
            assert all(R.refusal_predicted(x, E, Rr) for x in order[:n_ref]), order    # refusals are tried first


def test_a_compile_that_ran_out_of_time_is_not_tried_again(box):
    warms = [c["argv"] for c in box.calls if c["argv"][:1] and os.path.basename(c["argv"][0]) == "escale_measure.py"
             and c["argv"][1] == "warm"]
    cells = [tuple(a[a.index(k) + 1] for k in ("--kind", "--arm", "--experts", "--batch")) for a in warms]
    slow = (SLOW[0], str(SLOW[1]), str(SLOW[2]))
    assert cells.count(("fixed",) + slow) == 1 and ("uniform",) + slow not in cells, cells
    R = _module("escale_reduce")
    want = sorted((arm, E, B) for E in R.EXPERTS for B in R.BATCHES for arm in R.arms_for(8 * B)
                  if R.guarded(arm, E, 8 * B) and not (arm == SLOW[0] and E == SLOW[1] and B > SLOW[2]))
    assert sorted({(arm, int(e), int(b)) for k, arm, e, b in cells if k == "fixed"}) == want


def test_the_fixed_routing_is_the_same_rows_at_every_e(box):
    sizes = {}
    for E in (128, 256, 512, 4096, 16384):
        rec = json.loads((box.w / "receipts" / f"tables_fixed_{E}.json").read_text())
        sizes[E] = [(c["B"], c["live_groups"], c["live_tiles"]) for c in rec["cells"]]
    assert all(v == sizes[128] for v in sizes.values()), sizes


def test_the_gemm_arm_reads_the_served_plans_and_keeps_every_output(box):
    R = _module("escale_reduce_staged", box.w / "escale_reduce.py")
    from experts4bit_qlora.engines import hot_residency as hr
    for fam in R.GEMM_PROCS:
        rec = json.loads((box.w / "receipts" / f"gemm_{fam}.json").read_text())
        assert rec["status"] == "ok"
        mt = R.FAMILIES[fam]["model_type"]
        assert rec["plan"]["name"] == hr.K25_PLAN_DEFAULT_FAMILIES.get(mt, "today")
        assert rec["plan"]["lut"] == hr.K25_LUT_DEFAULT_FAMILIES.get(mt, "tree")
        assert [(c["kind"], c["E"]) for c in rec["cells"]] == [(k, e) for k in R.KINDS for e in R.EXPERTS]
        for c in rec["cells"]:
            assert c["identical"] == {"F2": True, "K": True, "C": True} and c["table_faults"] == [], c
            assert len(c["reps"]) == R.GEMM_REPS and all(len(v) == R.GEMM_ITERS for rp in c["reps"] for v in rp["ms"].values())
            cols = rec["col_programs"]["gu"] + rec["col_programs"]["dn"]
            assert c["dead_programs"] == sum((c["budget"] - n) * cols for n in c["live_tiles"])
            assert c["cap"] == min(R.GEMM_B * R.TOPK, c["budget"])


def test_the_reducer_reads_the_receipts(box):
    v = json.loads((box.w / "escale_verdict.json").read_text())
    assert v["missing"] == [] and v["faults"] == {} and v["identity_failures"] == []
    assert v["predictions"]["P0"]["grade"] == "HELD" and v["predictions"]["P1"]["grade"] == "HELD"
    assert v["predictions"]["P2"]["refusals"]["grade"] == "HELD"
    assert all(v["predictions"]["P2"]["refusals"]["cells"][k]["grade"] == "HELD" for k in ("T1|16384|128", "T3|4096|8"))
    assert v["rules"]["D1"]["decision"] == "REGISTER_FIX_LANE"            # the stand-in's 18.6 µs at E = 256
    assert set(v["predictions"]) == {"P0", "P1", "P2", "P3", "P4"} and set(v["rules"]) == {"D1", "D2", "D3"}


# --------------------------------------------------------------------------- #
# the other exits
# --------------------------------------------------------------------------- #

def test_a_grouped_nf4_gemm_commit_other_than_the_pin_is_refused_before_anything_is_installed(tmp_path):
    run = _rehearse(tmp_path, GNF4_SHA="0" * 40)
    summary = _exit_files(run, 9)
    assert "PIN REFUSED" in summary and run.calls == []


def test_a_box_under_the_disk_floor_is_refused_before_anything_is_installed(tmp_path):
    run = _rehearse(tmp_path, ESCALE_SMOKE_FREE_GB="19")
    summary = _exit_files(run, 13)
    assert "BOX REFUSED: 19 GB free" in summary and run.calls == []


@pytest.mark.parametrize("fail,line", [("pip", "PIP FAIL"), ("tripwire", "TRIPWIRE FAIL")])
def test_a_failed_install_or_tripwire_stops_the_box_before_any_process(tmp_path, fail, line):
    pytest.importorskip("bitsandbytes")
    run = _rehearse(tmp_path, ESCALE_SMOKE_FAIL=fail)
    assert line in _exit_files(run, 9) and _procs(run) == []


def test_a_first_process_that_leaves_no_receipt_stops_the_box(tmp_path):
    pytest.importorskip("bitsandbytes")
    run = _rehearse(tmp_path, ESCALE_SMOKE_FAIL="tables_fixed_128")
    assert "FIRST PROCESS LEFT NO RECEIPT" in _exit_files(run, 32) and _procs(run) == ["tables:fixed:128"]


def test_a_later_process_that_dies_leaves_the_others_and_voids_only_its_cells(tmp_path):
    pytest.importorskip("bitsandbytes")
    run = _rehearse(tmp_path, ESCALE_SMOKE_FAIL="gemm_qwen3")
    summary = _exit_files(run, 11)
    assert "ESCALE done: 11 of 12 receipts complete" in summary
    v = json.loads((run.w / "escale_verdict.json").read_text())
    assert v["missing"] == ["gemm_qwen3.json"] and v["predictions"]["P0"]["grade"] == "HELD"
    assert v["predictions"]["P4"]["cells"]["qwen3|128"]["grade"] == "VOID"


# --------------------------------------------------------------------------- #
# the stand-ins and the pins, against what they stand in for
# --------------------------------------------------------------------------- #

def test_the_kernel_stand_ins_take_the_shipped_kernels_arguments():
    """Run where grouped-nf4-gemm is installed (CI pins it): each stand-in's parameters lead the shipped function's."""
    import inspect
    pairs = (("int4_b32", "build_group_tiles_fused"), ("nf4_grouped", "build_group_tiles_device"),
             ("nf4_smallm", "gemm_nf4_grouped_smallm"))
    real = {}
    for mod, name in pairs:
        try:
            real[(mod, name)] = list(inspect.signature(getattr(__import__(mod), name)).parameters)
        except Exception as e:                                           # noqa: BLE001
            pytest.skip(f"grouped-nf4-gemm's {mod} is not importable here ({type(e).__name__})")
    for mod, name in pairs:
        ns = {}
        exec(compile(HOOKS, "escale_smoke_hooks", "exec"), ns)
        exec(compile(STANDINS[mod + ".py"].replace("from escale_smoke_hooks import", "# "), mod, "exec"), ns)
        fake = list(inspect.signature(ns[name]).parameters)
        assert real[(mod, name)][:len(fake)] == fake, f"{mod}.{name}: {real[(mod, name)]} against the stand-in's {fake}"


def test_the_pins_agree_across_the_kit():
    R = _module("escale_reduce")
    run = (ESCALE / "escale_run.sh").read_text()
    pre = (ESCALE / "ESCALE-PREREG.md").read_text()
    assert re.search(r"^GNF4_PIN=([0-9a-f]{40})$", run, re.M).group(1) == R.GNF4_PIN
    assert f"`{R.GNF4_PIN[:8]}`" in pre and R.GNF4_PIN in pre
    assert re.search(r"^MIN_DISK_GB=(\d+)$", run, re.M).group(1) == str(_template()["lane_record"]["min_disk_gb"])
    assert f"**{_template()['lane_record']['min_disk_gb']} GB** free" in pre
    blobs = dict(re.findall(r'"(int4_b32|nf4_grouped|nf4_smallm)": "([0-9a-f]{40})"', run))
    assert blobs == {"int4_b32": "b8a25f882d30c3dfe7b7af9a22d67591bd3268e4",
                     "nf4_grouped": "02882ff170c75cf8544fd4300a9ed53c36934d46",
                     "nf4_smallm": "c63a0c12c8e837295a3d2d0657d03933cadf53b8"}
    assert all(f"`{b[:8]}`" in pre for b in blobs.values())


def test_the_manifest_templates_guards_hold_on_this_tree():
    """The launcher refuses a tree in which a guard's pattern is missing."""
    t = _template()
    for g in t["guards"]:
        assert g["pattern"] in (REPO / g["path"]).read_text(), f"{g['path']} no longer holds {g['pattern']!r}"
    assert t["work_id"] == "experts4bit-qlora#2226" and t["lane_record"]["status"] == "TEMPLATE_NO_PAID_GO"
    env, _ = _template_command()
    assert env["TC1_RUNNER"] == "escale_run.sh" and env["TC1_BOX"] == "A"
    assert sorted(env["TC1_EXTRA_STAGE"].split()) == ["bench/escale/escale_measure.py", "bench/escale/escale_reduce.py",
                                                       "bench/escale/escale_run.sh"]
    assert t["est_usd"] <= t["usd_per_hour"] * t["wallclock_h"]
    assert t["lane_record"]["worst_usd"] == round(t["wallclock_h"] * t["usd_per_hour"] + t["download_gb"] * t["max_download_usd_per_gb"], 2)


# --------------------------------------------------------------------------- #
# the measurement's own pieces, on the host
# --------------------------------------------------------------------------- #

def test_the_reference_is_the_chained_builders_arithmetic():
    torch = pytest.importorskip("torch")
    m = _module("escale_measure")
    ns = {"torch": torch}
    exec(compile(CHAINED, "chained", "exec"), ns)
    for kind in ("fixed", "uniform"):
        for E in (40, 128, 256, 4096):
            for B in (1, 2, 16, 64):
                ids = m.routing(E, B, kind)
                want = m.reference(ids, E)
                got = ns["_chained"](ids, E, 16, -(-ids.numel() // 16) + E)
                assert m.compare(got + (ids.index_select(0, got[3]),), want) == [], (kind, E, B)


def test_the_routing():
    pytest.importorskip("torch")
    m = _module("escale_measure")
    for B in (1, 16, 64):
        ids = {E: m.routing(E, B, "fixed") for E in (128, 256, 16384)}
        pos = {E: [m.pool_ids(E).index(v) for v in ids[E].tolist()] for E in ids}
        assert pos[128] == pos[256] == pos[16384], "the same pool positions at every E"
        for E in ids:
            rows = ids[E].view(B, 8)
            assert all(len(set(r.tolist())) == 8 for r in rows) and ids[E].dtype.is_floating_point is False
        u = m.routing(16384, B, "uniform")
        assert u.numel() == 8 * B and int(u.max()) < 16384 and all(len(set(r.tolist())) == 8 for r in u.view(B, 8))
    assert m.routing(128, 16, "fixed").tolist() == m.routing(128, 64, "fixed")[:128].tolist(), "a batch is a prefix"


def test_a_table_that_differs_is_named_and_not_timed():
    torch = pytest.importorskip("torch")
    m = _module("escale_measure")
    ids = m.routing(128, 16, "fixed")
    ref = m.reference(ids, 128)
    bad = list(ref)
    bad[3] = bad[3].flip(0)                                             # the order reversed
    assert [d["table"] for d in m.compare(bad, ref)] == ["order"]
    bad = list(ref)
    bad[1] = bad[1].to(torch.int64)                                     # the right values at the wrong dtype
    assert [d["table"] for d in m.compare(bad, ref)] == ["rows"]


def test_only_tritons_element_limit_reads_as_the_refusal():
    m = _module("escale_measure")
    assert m.refusal(ValueError("at 30:8: numel (2097152) exceeds triton maximum tensor numel (1048576)"))
    assert not m.refusal(RuntimeError("OutOfResources: out of resource: shared memory, Required: 120000"))
    assert not m.refusal(ValueError("fused tile builder is decode-only (R <= 256 with rank='pairwise'); got R=512"))


if __name__ == "__main__":
    if sys.argv[1:2] != ["--box-python"]:
        sys.exit("this file is a pytest module; `--box-python ...` is the sandbox's interpreter")
    sys.exit(_box_python(sys.argv[2:]))
