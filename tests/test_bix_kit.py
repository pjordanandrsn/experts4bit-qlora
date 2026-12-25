"""Lane BIX's kit (bench/bix/, BIX-PREREG.md and its Amendment 1, #2303): the reducer's and the box's self-tests; the
bars, the order, the floors and the counts against the registration, the amendment and the runner; the box's backward
reader; the driver's codes; the manifest template; and a CPU rehearsal of the real box script and the real reducer, each
as a real process, on a tiny Qwen3-MoE with an offline character tokenizer (BPH's rehearsal over eight arms; never a
reading: the reducer must VOID it, and say why). On a CPU both changes run: the prefetch copies inline (the offload tier
is the loader's host homes), and the index cache widens grouped-nf4-gemm's memo for each cache arm's step (no fused path
runs, so nothing is uploaded); the rehearsal binds both counters at both moe_group values; the busy times record "no
CUDA".
"""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIX = os.path.join(ROOT, "bench", "bix")
sys.path.insert(0, BIX)
sys.path.insert(0, os.path.join(ROOT, "bench", "p140"))

import bix_reduce  # noqa: E402


def _read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


def _box():
    import importlib.util
    spec = importlib.util.spec_from_file_location("bix_box", os.path.join(BIX, "bix_box.py"))
    box = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(box)
    return box


def test_reducer_self_test():
    assert bix_reduce.self_test() == 0


def test_box_self_test():
    r = subprocess.run([sys.executable, os.path.join(BIX, "bix_box.py"), "--self-test"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and "self-test OK" in r.stdout, (r.stdout, r.stderr)


def test_the_box_and_the_reducer_agree_on_the_order():
    box = _box()
    r = bix_reduce
    assert box.ARMS == r.ARMS and box.BLOCKS == r.BLOCKS and box.ROWS == r.ROWS and box.KINDS == r.KINDS
    assert box.PROBE_TAGS == r.PROBE_TAGS and box.BPF_COUNTERS == r.BPF_KEYS and box.UPLOAD_KEYS == r.UPLOAD_KEYS
    assert box.PROFILED == r.PROFILED and box.STAGING_BYTES == r.STAGING_BYTES
    assert all(box.order(s) == r.order(s) for s in range(34))
    assert box.recipe() == r.RECIPE
    assert all(box.prefetch_of(a) == r.prefetches(r.kind(a)) and box.cache_of(a) == r.caches(r.kind(a)) for a in r.ARMS)


def test_the_busy_share_union():
    box = _box()
    assert box.union_ns([(0, 10), (5, 12), (20, 25)]) == 17 and box.union_ns([]) == 0


def test_the_reducer_holds_the_registered_bars():
    prereg = _read("bench", "bix", "BIX-PREREG.md")
    am1 = _read("bench", "bix", "BIX-PREREG-AMENDMENT-1.md")
    am2 = _read("bench", "bix", "BIX-PREREG-AMENDMENT-2.md")
    r = bix_reduce
    assert (r.BAR, r.SLOWER, r.SELF_LO, r.SELF_HI, r.Q2_SHARE) == (1.05, 0.98, 0.98, 1.02, 0.5)
    assert (r.GPU_BOUND, r.HOST_BOUND) == (0.90, 0.70) and r.STAGING_BYTES == 339_738_624 and r.MEM_BAR == 16_777_216
    assert (r.G_REL_FACTOR, r.G_REL_FLOOR, r.G_COS) == (3.0, 1e-2, 0.999)
    assert (r.N_LAYERS, r.PREFETCHED, r.WARM, r.TIMED, r.STEPS, r.PER_STEP, r.PROBE_STEPS, r.PROFILED) == (
        48, 47, 2, 32, 34, 16, 3, 3)
    from experts4bit_qlora.engines import index_cache
    assert r.CAPACITY == {g: index_cache.capacity(48, 4, g) for g in (1, 4)} == {1: 1920, 4: 1200}
    for text in ("**LICENSED** iff `min(S_a, S_b) >= 1.05`", "**SLOWER** iff\n  `max(S_a, S_b) <= 0.98`",
                 "**[0.98, 1.02]**", "`B(off1) - B(bpfx1) >= 0.5 x P`", "**16 MiB** (16,777,216 B)", "339,738,624 B",
                 "`max(3 r, 0.01)`", "at least 0.999", "`(0 1 3 2)`, `(1 2 0 3)`, `(2 3 1 0)`, `(3 0 2 1)`",
                 "`floor(s / 4)` is even", "`floor(s / 8)` is even", "**three** presentations",
                 "**GPU-bound** at 0.90 or more, **host-bound** at 0.70 or less", "**26.00**", "**rc 33**",
                 "At most **2** boxes start", "**Two strikes**", "**4.00 USD**", "**9.80 USD**", "**10 USD**",
                 "`bix-5090-1` to `bix-5090-3`", "`bix-5090-r1` to `bix-5090-r8`", "1,536 on P140", "960 at 4",
                 "`P4_off_1`, `P4_bpf_1`, `P4_bpfx_1`, `P4_idx_1`, `P4_off_2`, `P4_bpfx_2`", "fewer than 1 MiB"):
        assert text in prereg, text
    for text in ("**The floor is 96 GiB**", "**rc 16**", "87,700,074,496 B (81.7 GiB)", "`RssAnon` and `RssFile`"):
        assert text in am1, text
    for text in ("**The floor is 88 GiB**", "`/sys/fs/cgroup/memory.max`", "at least 104 GB", "**rc 9**", "**rc 78**",
                 "**8,060,928 B**", "**7,323,648 B**", "**P2 is kept as registered**", "`build_group_tiles(sizes, _DGRAD_DEFAULT[0], device)`",
                 "up to 512 B, 4 KiB, 16 KiB, 64 KiB, 1 MiB", "BPH's 181 plus that count"):
        assert text in am2, text
    am3 = _read("bench", "bix", "BIX-PREREG-AMENDMENT-3.md")
    for text in ("only around the census and the identity probe", "**`PER_DISPATCH` is 5**", "**1,920**", "**1,200**",
                 "`HUGGING_FACE_HUB_TOKEN` or `HF_TOKEN_PATH`"):
        assert text in am3, text
    run = _read("bench", "bix", "bix_run.sh")
    assert f"GNF4_PIN={r.PINS['gnf4_commit']}" in run and f"QWEN_REV={r.PINS['model_revision']}" in run
    assert "DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5" in run
    assert "export CUBLAS_WORKSPACE_CONFIG=:4096:8" in run and r.PINS["cublas_workspace_config"] == ":4096:8"
    assert re.search(r"^PREMISE_PASSED=222 ", run, re.M) and re.search(r"^MOPS_FLOOR=26\.00; MOPS_PYTHON=311 ", run, re.M)
    assert re.search(r"^MIN_DISK_GB=120; MIN_RAM_GB=88 ", run, re.M)
    for f in ("test_route_plan_reuse.py", "test_layer_major.py", "test_offload_hold.py", "test_offload.py",
              "test_layer_major_xmb.py", "test_backward_prefetch.py", "test_backward_index_cache.py"):
        assert f"tests/{f}" in run, f


def test_the_backward_reader_counts_uploads_inside_the_backward_only(monkeypatch):
    """The box's wrapper around train_determinism.deterministic_backward: the rings' counters at its entry and exit, the
    wrapped context still entered, installed once; upload_record splits a call into its backward and its forward."""
    import contextlib
    import types

    from experts4bit_qlora.engines import train_determinism as td
    box = _box()
    entered = []

    @contextlib.contextmanager
    def real():
        entered.append(1)
        yield

    ring = types.SimpleNamespace(staged=0, overflow=0)
    ng = types.ModuleType("nf4_grouped")
    ng._RINGS, ng.HOST_REUSE_STATS = {"cuda:0": ring}, {"upload_hits": 0, "upload_misses": 0}
    monkeypatch.setitem(sys.modules, "nf4_grouped", ng)
    monkeypatch.setattr(td, "deterministic_backward", real)
    monkeypatch.setattr(box, "BACKWARD", [])
    box.install_backward_reader()
    box.install_backward_reader()                       # idempotent
    start = box.upload_counters()
    ring.staged += 5                                    # the forward's uploads
    with td.deterministic_backward():
        ring.staged += 2
        ring.overflow += 1
        ng.HOST_REUSE_STATS["upload_hits"] += 7
    ring.staged += 1                                    # after the backward: the forward's tally
    rec = box.upload_record(start, box.upload_counters(), box.BACKWARD)
    assert entered == [1] and len(box.BACKWARD) == 1
    assert rec["backward"] == {"staged": 2, "overflow": 1, "hits": 7, "misses": 0}
    assert rec["forward"] == {"staged": 6, "overflow": 0, "hits": 0, "misses": 0}
    monkeypatch.delitem(sys.modules, "nf4_grouped")
    assert box.upload_counters() == {"staged": 0, "overflow": 0, "hits": 0, "misses": 0}


def test_the_site_reader_is_on_only_inside_its_block_and_puts_the_ring_back(monkeypatch):
    """Amendment 3, A3.1: the reader wraps the ring's stage for the block only, records while on, and restores it after
    (a raise included); outside it, a stage records nothing."""
    import types
    box = _box()

    class Ring:
        def stage(self, flat, n):
            return n

    orig = Ring.stage
    ng = types.ModuleType("nf4_grouped")
    ng._PinnedRing = Ring
    monkeypatch.setitem(sys.modules, "nf4_grouped", ng)
    monkeypatch.setattr(box, "SITES", [])
    assert Ring().stage([1], 1) == 1 and box.SITES == []
    with box.site_reader() as reading:
        assert reading is True and Ring.stage is not orig
        assert Ring().stage([1, 2], 2) == 2 and len(box.SITES) == 1 and box.SITES[0][2] == 2
    assert Ring.stage is orig
    with pytest.raises(RuntimeError):
        with box.site_reader():
            raise RuntimeError("inside")
    assert Ring.stage is orig
    Ring().stage([1], 1)
    assert len(box.SITES) == 1                          # nothing recorded outside the block
    monkeypatch.delitem(sys.modules, "nf4_grouped")
    with box.site_reader() as reading:
        assert reading is False


def test_the_speed_run_and_the_busy_times_never_enter_the_site_reader():
    """Amendment 3, A3.1, read from the source: the reader's block appears in the census and the probe, nowhere else."""
    src = _read("bench", "bix", "bix_box.py")
    assert src.count("with site_reader() as reading:") == 2
    for fn in ("speed_run", "busy", "profiled", "warmup"):
        body = re.search(rf"^def {fn}\(.*?(?=^def )", src, re.M | re.S).group(0)
        assert "site_reader" not in body, fn
    for fn in ("census", "probe"):
        body = re.search(rf"^def {fn}\(.*?(?=^def )", src, re.M | re.S).group(0)
        assert "with site_reader() as reading:" in body, fn


def test_the_site_reader_names_the_grouped_nf4_gemm_caller(tmp_path):
    """Amendment 2, A2.5: upload_site walks past the upload machinery to the kernel package's caller; build_group_tiles
    carries its tile height. Run on a stand-in module file named nf4_grouped.py."""
    box = _box()
    (tmp_path / "nf4_grouped.py").write_text(
        "import sys\n"
        "def _site(f): return SITE(f)\n"
        "def stage(n): return _site(sys._getframe(1))\n"
        "def _to_device_i32(n): return stage(n)\n"
        "def to_device_i32(n): return _to_device_i32(n)\n"
        "def build_group_tiles(sizes, block_m, device): return to_device_i32(3)\n"
        "def gemm_4bit_grouped(): return to_device_i32(1)\n")
    import importlib.util                               # loaded under another name: sys.modules and sys.path untouched
    spec = importlib.util.spec_from_file_location("bix_stand_in_nf4_grouped", tmp_path / "nf4_grouped.py")
    fake = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fake)
    fake.SITE = box.upload_site
    assert fake.build_group_tiles([3], 32, "cuda") == "nf4_grouped.build_group_tiles@32"
    assert fake.gemm_4bit_grouped() == "nf4_grouped.gemm_4bit_grouped"
    assert box.upload_site(sys._getframe()) == "unknown"
    assert "bix_stand_in_nf4_grouped" not in sys.modules


def _floor_code():
    """The runner's floor: the Python it feeds the interpreter (between ``<<'PYC'`` and ``PYC``, the first such block)."""
    run = _read("bench", "bix", "bix_run.sh")
    m = re.search(r"^# ---- the host's single-thread loop.*?<<'PYC'[^\n]*\n(.*?)^PYC$", run, re.M | re.S)
    assert m, "the runner's floor block is gone"
    return m.group(1)


def test_the_floor_runs_before_anything_is_installed():
    run = _read("bench", "bix", "bix_run.sh")
    assert run.index("finish 33") < run.index("pip install") and run.index("finish 33") < run.index("apt-get")
    assert "host_facts.py" in run and "bench/common/host_facts.py" in _read("bench", "bix", "bix_manifest_template.json")


def test_the_floor_loop_runs_in_a_function_as_the_probe_s_does():
    """The launcher's probe times its loop inside ``def cpu_loop_mops()`` (fast locals); a module-level copy of the loop
    reads about half as fast under Python 3.11, which would refuse most fast hosts. The runner's floor must call the
    function, and the function's loop must sit in a FunctionDef."""
    import ast
    tree = ast.parse(_read("bench", "common", "host_facts.py"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "cpu_loop_mops")
    assert any(isinstance(n, ast.For) for n in ast.walk(fn))
    floor = ast.parse(_floor_code())
    assert not any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(floor)), "a loop at the floor's module level"
    calls = [n for n in ast.walk(floor) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    assert any(c.func.attr == "cpu_loop_mops" and getattr(c.func.value, "id", None) == "host_facts" for c in calls)


def test_the_floor_keeps_the_best_of_three_calls(tmp_path):
    """BPH Amendment 6, A6.1 (kept by BIX): the floor calls the probe's function three times and keeps the largest. Run on
    a stand-in
    host_facts whose calls read 20, 27.5 and 25 (a single call would have read 20)."""
    (tmp_path / "host_facts.py").write_text("_r = iter([20.0, 27.5, 25.0])\ndef cpu_loop_mops():\n    return next(_r)\n")
    r = subprocess.run([sys.executable, "-c", _floor_code()], capture_output=True, text=True, timeout=60, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr
    py, mops = r.stdout.split()
    assert py == f"{sys.version_info[0]}{sys.version_info[1]}" and mops == "27.50"


def test_the_floor_reads_what_the_probe_reads():
    """The runner's floor code (itself the best of three calls) and the best of three ``host_facts.cpu_loop_mops()`` calls
    in one process: within [0.5, 2]. A loose band on purpose: two CPU timings on a shared CI runner vary; what this
    catches is a floor that times a different loop (a module-level copy reads about half as fast), which the structural
    test above pins exactly."""
    code = ("import io, contextlib, sys\n"
            "buf = io.StringIO()\n"
            "with contextlib.redirect_stdout(buf):\n"
            f"    exec(compile({_floor_code()!r}, 'floor', 'exec'), {{'__name__': '__main__'}})\n"
            "floor = float(buf.getvalue().split()[-1])\n"
            "import host_facts\n"
            "probe = max(host_facts.cpu_loop_mops() for _ in range(3))\n"
            "print(floor / probe)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                       cwd=os.path.join(ROOT, "bench", "common"))
    assert r.returncode == 0, r.stderr
    ratio = float(r.stdout.split()[-1])
    assert 0.5 <= ratio <= 2.0, ratio


def test_device_intervals_and_profiled_on_stand_ins(monkeypatch, tmp_path):
    """The busy share's two pieces on stand-ins: CPU records dropped, user annotations dropped, overlapping streams merged
    by union_ns, a Memset is not a kernel; the fallback path through prof.events(); profiled() with CUDA and the
    profiler patched: its prefetch copy time, and the upload trace parsed from the exported file, which is then deleted."""
    torch = pytest.importorskip("torch")
    from torch.autograd import DeviceType
    box = _box()

    class KE:
        def __init__(self, dev, start, dur, name, ann=False):
            self._d, self._s, self._u, self._n, self._a = dev, start, dur, name, ann

        def device_type(self):
            return self._d

        def start_ns(self):
            return self._s

        def duration_ns(self):
            return self._u

        def name(self):
            return self._n

        def is_user_annotation(self):
            return self._a

    class Prof:
        def __init__(self, kineto=None, events=()):
            self.profiler = type("X", (), {"kineto_results": type("K", (), {"events": lambda s: kineto})()})()
            self._events = list(events)

        def events(self):
            return self._events

    cuda, cpu = DeviceType.CUDA, DeviceType.CPU
    kin = [KE(cpu, 0, 1000, "aten::mm"), KE(cuda, 100, 50, "gemm"), KE(cuda, 120, 60, "Memcpy HtoD (Pinned -> Device)"),
           KE(cuda, 300, 10, "Memset (Device)"), KE(cuda, 0, 999, "ProfilerStep#1", ann=True)]
    ivs, src = box.device_intervals(Prof(kineto=kin))
    assert src == "kineto_results" and sorted(ivs) == [(100, 150, True), (120, 180, False), (300, 310, False)]
    assert box.union_ns([(s, e) for s, e, _ in ivs]) == 90 and box.union_ns([(s, e) for s, e, k in ivs if k]) == 50

    class FE:
        def __init__(self, dev, s_us, e_us, name):
            self.device_type, self.name = dev, name
            self.time_range = type("T", (), {"start": s_us, "end": e_us})()

    ivs, src = box.device_intervals(Prof(kineto=[], events=[FE(cpu, 0, 5, "x"), FE(cuda, 1, 3, "k"), FE(cuda, 2, 6, "Memcpy")]))
    assert src == "events" and sorted(ivs) == [(1000, 3000, True), (2000, 6000, False)]

    class Ctx:
        def __init__(self, *a, **kw):
            self.profiler = Prof(kineto=[KE(cuda, 0, 400_000_000, "gemm"), KE(cuda, 200_000_000, 400_000_000, "Memcpy")]
                                 ).profiler

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def events(self):
            return []

        def export_chrome_trace(self, path):
            ev = [{"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)", "ts": 0.0, "dur": 6000.0,
                   "args": {"bytes": box.STAGING_BYTES, "stream": 13, "correlation": 1}},
                  {"ph": "X", "cat": "cuda_runtime", "name": "cudaMemcpyAsync", "ts": 10.0, "dur": 5.0,
                   "args": {"correlation": 2}},
                  {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)", "ts": 6001.0, "dur": 2.0,
                   "args": {"bytes": 1024, "stream": 7, "correlation": 2}}]
            with open(path, "w") as f:
                json.dump({"traceEvents": ev}, f)

    import torch.profiler as tp
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(tp, "profile", Ctx)
    monkeypatch.setattr(box, "present", lambda *a, **k: {"wall_s": 1.0, "by_policy": {"sync": 48, "prefetch": 47},
                                                         "bpf": {}, "copy_ms": {"sync": 300.0, "prefetch": 282.0}})
    rec = box.profiled(None, None, None, "bpfx1", None, str(tmp_path), "0")
    assert rec["source"] == "kineto_results" and rec["n_device_records"] == 2 and rec["n_kernels"] == 1
    assert rec["busy_share"] == pytest.approx(0.6) and rec["compute_share"] == pytest.approx(0.4)
    assert rec["busy_s"] == pytest.approx(0.6) and rec["span_s"] == pytest.approx(0.6)
    assert rec["prefetch_copy_s"] == pytest.approx(0.282)
    t = rec["trace"]
    assert (t["n_small"], t["n_matched"], t["issued_while_prefetch_ran"], t["behind_a_prefetch"]) == (1, 1, 1, 1), t
    assert t["wait_ms"]["median"] == pytest.approx(5.986) and os.listdir(tmp_path) == []      # the trace is deleted


def test_the_premise_count_is_the_collected_one():
    """The runner's 222 is BPH's 181 (RPX's 136 plus BPF's 45) plus every item the change's test file collects (its CUDA
    variants included; Amendment 2, A2.6)."""
    got = {}
    for f in ("test_backward_prefetch.py", "test_backward_index_cache.py"):
        r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                            os.path.join(ROOT, "tests", f)], capture_output=True, text=True, timeout=300, cwd=ROOT)
        m = re.search(r"(\d+) tests? collected", r.stdout)
        assert m, r.stdout[-2000:]
        got[f] = int(m.group(1))
    assert got == {"test_backward_prefetch.py": 45, "test_backward_index_cache.py": 41}, got
    assert int(re.search(r"^PREMISE_PASSED=(\d+) ", _read("bench", "bix", "bix_run.sh"), re.M).group(1)) == 136 + 45 + 41


def test_the_driver_registers_every_code_the_runner_returns():
    """bix_drive.sh registers every finish code bix_run.sh has (the host codes 13, 14, 17 and 18 pass through drive_tail
    on their own), the floor's 33 among them."""
    run = _read("bench", "bix", "bix_run.sh")
    finish = {int(c) for c in re.findall(r"\bfinish (\d+)", run)} - {0, 13, 14, 17, 18}
    drive = _read("bench", "bix", "bix_drive.sh")
    call = re.search(r'^drive_finish "\$RUN_DIR/tc1" "\$NONCE" TC1 "([0-9 ]+)"$', drive, re.M)
    assert call and {int(c) for c in call.group(1).split()} == finish and 33 in finish, (call and call.group(1),
                                                                                         sorted(finish))


@pytest.mark.parametrize("tc1_rc,box_rc,want", [(26, 33, 33), (26, 25, 25), (26, 12, 26), (25, None, 25), (0, None, 0),
                                                (24, None, 24)])
def test_the_driver_rereads_only_a_26(tmp_path, tc1_rc, box_rc, want):
    """The wrapper on a stand-in tc1_drive.sh: a 26 is read again under BIX's codes (33 and 25 pass, a code BIX does not
    register stays 26); every other exit of tc1_drive.sh passes through unchanged."""
    import shutil
    repo = tmp_path / "repo"
    (repo / "bench" / "bix").mkdir(parents=True)
    (repo / "bench" / "tc1").mkdir(parents=True)
    (repo / "bench" / "common").mkdir(parents=True)
    shutil.copy(os.path.join(BIX, "bix_drive.sh"), repo / "bench" / "bix" / "bix_drive.sh")
    shutil.copy(os.path.join(ROOT, "bench", "common", "drive_tail.sh"), repo / "bench" / "common" / "drive_tail.sh")
    (repo / "bench" / "tc1" / "tc1_drive.sh").write_text(f"exit {tc1_rc}\n")
    run = tmp_path / "run"
    (run / "tc1").mkdir(parents=True)
    (run / "tc1" / "TC1_RUN_NONCE").write_text("n0nce\n")
    if box_rc is not None:
        (run / "tc1" / "TC1_EXIT_CODE.n0nce").write_text(f"{box_rc}\n")
    r = subprocess.run(["bash", str(repo / "bench" / "bix" / "bix_drive.sh")], capture_output=True, text=True, timeout=60,
                       env={"PATH": os.environ.get("PATH", ""), "E4B_RENT_RUN_DIR": str(run), "HF_TOKEN_FILE": "/dev/null"})
    assert r.returncode == want, (r.returncode, r.stderr)


@pytest.mark.parametrize("token_file", [None, "", "/root/.config/hf/token"])
def test_the_driver_refuses_unless_no_token_is_staged(tmp_path, token_file):
    """Amendment 2, A2.4: the driver exits 78 before tc1_drive.sh runs unless HF_TOKEN_FILE is /dev/null."""
    import shutil
    repo = tmp_path / "repo"
    for d in ("bix", "tc1", "common"):
        (repo / "bench" / d).mkdir(parents=True)
    shutil.copy(os.path.join(BIX, "bix_drive.sh"), repo / "bench" / "bix" / "bix_drive.sh")
    (repo / "bench" / "tc1" / "tc1_drive.sh").write_text("touch \"$0.ran\"; exit 0\n")
    env = {"PATH": os.environ.get("PATH", ""), "E4B_RENT_RUN_DIR": str(tmp_path)}
    if token_file is not None:
        env["HF_TOKEN_FILE"] = token_file
    r = subprocess.run(["bash", str(repo / "bench" / "bix" / "bix_drive.sh")], capture_output=True, text=True, timeout=60,
                       env=env)
    assert r.returncode == 78 and "HF_TOKEN_FILE" in r.stderr and not (repo / "bench" / "tc1" / "tc1_drive.sh.ran").exists()


def _ram_fn():
    run = _read("bench", "bix", "bix_run.sh")
    m = re.search(r"^host_ram_gib\(\)\{.*?^\}$", run, re.M | re.S)
    assert m, "the runner's host_ram_gib is gone"
    return m.group(0)


@pytest.mark.parametrize("memtotal_kb,v2,v1,want", [
    (100_663_296, None, None, 96),                         # 96 GiB, no limit file
    (100_663_296, "max", None, 96),                        # cgroup v2, unlimited
    (100_663_296, str(64 << 30), None, 64),                # a 64 GiB container on a 96 GiB host
    (100_663_296, None, "9223372036854771712", 96),        # cgroup v1, unlimited
    (100_663_296, None, str(80 << 30), 80),                # cgroup v1, 80 GiB
    (93_000_000, None, None, 88),                          # a host sold as 96 GB
    (None, None, None, 0),                                 # no MemTotal: refused
])
def test_the_ram_floor_reads_the_smaller_of_memtotal_and_the_cgroup_limit(tmp_path, memtotal_kb, v2, v1, want):
    """Amendment 2, A2.3: the runner's own function on stand-in /proc/meminfo and cgroup files."""
    mi, f2, f1 = tmp_path / "meminfo", tmp_path / "memory.max", tmp_path / "limit_in_bytes"
    mi.write_text(f"MemFree: 1 kB\nMemTotal: {memtotal_kb} kB\n" if memtotal_kb else "MemFree: 1 kB\n")
    for f, v in ((f2, v2), (f1, v1)):
        if v is not None:
            f.write_text(v + "\n")
    r = subprocess.run(["bash", "-c", _ram_fn() + f'\nhost_ram_gib "{mi}" "{f2}" "{f1}"'], capture_output=True, text=True,
                       timeout=30)
    assert r.returncode == 0 and r.stdout.strip() == str(want), (r.stdout, r.stderr)


def test_the_runner_refuses_a_token_before_anything_is_installed():
    run = _read("bench", "bix", "bix_run.sh")
    i = run.index("CREDENTIAL REFUSED")
    assert i < run.index("pip install") and 'HF_TOKEN:-' in run and "/root/.cache/huggingface/token" in run
    assert run.index('ram_gb=$(host_ram_gib /proc/meminfo /sys/fs/cgroup/memory.max') < run.index("pip install")


def test_manifest_template():
    m = json.loads(_read("bench", "bix", "bix_manifest_template.json"))
    run = _read("bench", "bix", "bix_run.sh")
    assert m["preregistration"] == "experts4bit-qlora bench/bix/BIX-PREREG.md, at the launch commit"
    assert m["work_id"] == "experts4bit-qlora#2303" and m["gpu"] == "RTX 5090" and m["run_id"] == "__BIX_RUN_ID__"
    assert m["provider"] == "__FILLED_AT_LAUNCH__" and not any(k.startswith("vast_") or k.startswith("exclude_") for k in m)
    assert "heads" not in m and "heads" in m["lane_record"]["filled_at_launch"]
    assert m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"]
    worst = m["usd_per_hour"] * m["wallclock_h"] + m["download_gb"] * m["max_download_usd_per_gb"]
    assert abs(worst - m["lane_record"]["worst_usd"]) < 1e-9 and worst <= 4.00          # the PREREG's 4.00
    cap = m["lane_record"]["started_box_cap"]
    assert cap == 2 and cap * 4.00 + 9 * 0.20 <= m["lane_record"]["lane_ceiling_usd"] == 10
    assert re.search(r"^MIN_DISK_GB=(\d+);", run, re.M).group(1) == str(m["lane_record"]["min_disk_gb"])
    for g in m["guards"]:
        assert g["repo"] == "e4b" and g["pattern"] in _read(g["path"]), g
    staged = re.search(r'TC1_EXTRA_STAGE=\\?"([^"\\]+)', m["command"]).group(1).split()
    for f in staged:
        if not f.startswith("$HOME"):
            assert os.path.exists(os.path.join(ROOT, f)), f
    assert "TC1_RUNNER=bix_run.sh" in m["command"] and "GNF4_SHA=" + bix_reduce.PINS["gnf4_commit"] in m["command"]
    assert m["command"].endswith("bash bench/bix/bix_drive.sh")
    # Amendment 2, A2.3: the box is ordered with at least 104 GB and refuses under 88 GiB; no credentials staged
    assert m["ram"] == 104 and m["lane_record"]["min_ram_gib"] == 88 == int(re.search(r"MIN_RAM_GB=(\d+)", run).group(1))
    assert m["ram"] * 10 ** 9 > 88 * 2 ** 30
    assert m["command"].startswith("HF_TOKEN_FILE=/dev/null ")
    drive = _read("bench", "tc1", "tc1_drive.sh")
    assert 'if [ -s "$HF_TOKEN_FILE" ]; then' in drive and 'say "no token file, staging none"' in drive


# ------------------------------------------------------------------------------------------------- the rehearsal --

def _tiny_checkpoint(d):
    import tokenizers
    import torch
    import transformers as tr
    from safetensors.torch import save_file

    chars = [chr(c) for c in range(32, 127)] + ["\n"]
    vocab = {"<unk>": 0, "</s>": 1, **{c: i + 2 for i, c in enumerate(chars)}}
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Split(pattern="", behavior="isolated")
    tok = tr.PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="</s>", unk_token="<unk>")
    tok.save_pretrained(d)
    torch.manual_seed(0)
    model = tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        hidden_size=128, intermediate_size=256, moe_intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, num_experts=8, num_experts_per_tok=2, vocab_size=len(vocab),
        decoder_sparse_step=1, mlp_only_layers=[], max_position_embeddings=4096, tie_word_embeddings=False))
    new = {}
    for k, v in model.state_dict().items():
        if k.endswith("experts.gate_up_proj"):
            base = k[: -len("gate_up_proj")]
            for e in range(v.shape[0]):
                g, u = v[e].chunk(2, dim=0)
                new[f"{base}{e}.gate_proj.weight"] = g
                new[f"{base}{e}.up_proj.weight"] = u
        elif k.endswith("experts.down_proj"):
            base = k[: -len("down_proj")]
            for e in range(v.shape[0]):
                new[f"{base}{e}.down_proj.weight"] = v[e]
        else:
            new[k] = v
    save_file({k: v.to(torch.bfloat16).contiguous().clone() for k, v in new.items()}, os.path.join(d, "model.safetensors"))
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {k: "model.safetensors" for k in new}}, f)
    model.config.save_pretrained(d)


def test_cpu_rehearsal_of_the_box_and_the_reducer(tmp_path):
    """The real box script on CPU (``--smoke``: fp32, nothing pinned, no fused path), then the real reducer. The warm-up
    (eight calls), the census, 16 steps of 16 interleaved presentations in the registered order (``--smoke-steps``: every
    square row, both draw halves and both block orders), the busy times and the twelve-arm probe all run; the site reader
    is on around the census and the probe only (no fused path on a CPU, so it reads nothing). Both changes run at both moe_group values: the warm-up's bpf1 call only learns, every later
    prefetch presentation and probe step prefetches every layer but its backward's first (n - 1 = 2 here), the others
    never prefetch; every cache call widens grouped-nf4-gemm's memo once, to its moe_group's capacity, and no other call
    touches it; the backward reader sees one backward per call; each block's presentations share their losses' bits. The
    reducer VOIDs the rehearsal and names why."""
    pytest.importorskip("nf4_grouped", reason="the cache arms widen grouped-nf4-gemm's memo (the [fast] extra)")
    import torch
    from experts4bit_qlora.engines import index_cache
    threads = torch.get_num_threads()
    torch.set_num_threads(2)                            # the tiny checkpoint is built in this process
    try:
        _rehearse(tmp_path, index_cache)
    finally:
        torch.set_num_threads(threads)


def _rehearse(tmp_path, index_cache):
    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    _tiny_checkpoint(str(model_dir))
    rows = [{"instruction": f"say {i % 7} things", "input": "", "output": f"ok {i}"} for i in range(400)]
    (tmp_path / "data.json").write_text(json.dumps(rows))
    out = tmp_path / "out"
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_"))}
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"          # the runner's; the probe's deterministic mode reads it
    env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = "2"   # a tiny model: more threads only contend on a shared runner
    steps = 16                                          # every square row, both draw halves, both block orders
    r = subprocess.run([sys.executable, os.path.join(BIX, "bix_box.py"), "--smoke", "--smoke-steps", str(steps), "--model",
                        str(model_dir), "--data", str(tmp_path / "data.json"), "--outdir", str(out), "--revision", "tiny"],
                       capture_output=True, text=True, timeout=3000, env=env)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    n = 3
    R = bix_reduce
    cap = {g: index_cache.capacity(n, 4, g) for g in (1, 4)}

    def cache_ok(arm, c):
        if R.caches(R.kind(arm)):
            return c["steps"] == 1 and c["capacity"] == cap[R.group_of(arm)]
        return c["steps"] == 0 and c["trimmed"] == 0

    def one_backward(u):
        return u["n_backward"] == 1 and all(v == 0 for ph in ("forward", "backward") for v in u[ph].values())

    warm = json.loads((out / "warmup.json").read_text())
    assert warm["error"] is None and [c["arm"] for c in warm["calls"]] == list(R.ARMS)
    for c in warm["calls"]:
        k = R.kind(c["arm"])
        assert (R.learning_ok(c["bpf"], n) if c["arm"] == "bpf1" else R.bpf_ok(k, c["bpf"], n)), c
        assert cache_ok(c["arm"], c["cache"]) and one_backward(c["uploads"]), c
    census = json.loads((out / "census.json").read_text())
    assert census["error"] is None and set(census["arms"]) == set(R.ARMS) and census["site_reader"] is True
    assert all(census["arms"][a]["sites"] == {"forward": {}, "backward": {}} for a in R.ARMS)
    assert all(R.bpf_ok(R.kind(a), census["arms"][a]["bpf"], n) and cache_ok(a, census["arms"][a]["cache"])
               for a in R.ARMS)
    speed = json.loads((out / "speed.json").read_text())
    assert speed["error"] is None and len(speed["steps"]) == steps
    assert {s % 4 for s in range(steps)} == {0, 1, 2, 3} and {(s // 4) % 2 for s in range(steps)} == {0, 1}
    assert {(s // 8) % 2 for s in range(steps)} == {0, 1}
    assert speed["adapter_sha_at_start"] == speed["adapter_sha_snapshot"]
    assert isinstance(speed["peak_rss_bytes"], int) and speed["peak_rss_bytes"] > 0
    assert all(isinstance(speed[k], int) and speed[k] > 0 for k in ("rss_anon_bytes", "rss_file_bytes")) or \
        not os.path.exists("/proc/self/status")                                        # Amendment 1, A1.2 (Linux)
    for s, st in enumerate(speed["steps"]):
        assert [(p["arm"], p["draw"]) for p in st["presentations"]] == R.order(s)
        for g, block in R.BLOCKS:
            assert len({tuple(p["losses_hex"]) for p in st["presentations"] if p["arm"] in block}) == 1, (s, g)
        for p in st["presentations"]:
            assert p["moe_group"] == R.group_of(p["arm"])
            assert R.bpf_ok(R.kind(p["arm"]), p["bpf"], n), (s, p["arm"], p["bpf"])
            assert cache_ok(p["arm"], p["cache"]) and one_backward(p["uploads"]), (s, p["arm"], p["cache"], p["uploads"])
            assert p["rpr"]["built"] == 0 and p["rpr"]["reused"] == 0          # no fused path on CPU: no plan
    p0 = {f"{p['arm']}_{p['draw']}": p for p in speed["steps"][0]["presentations"]}
    for g in (1, 4):
        assert p0[f"off{g}_a"]["grads_vs_ref"]["cosine"] == pytest.approx(1.0)
        assert all(p0[f"{k}{g}_{d}"]["grads_vs_ref"]["max_rel"] == 0.0 for k in R.KINDS for d in "ab")
    busy = json.loads((out / "busy.json").read_text())
    assert set(busy["arms"]) == set(R.ARMS) and busy["error"] is None and busy["warm_profiler"]["skipped"]
    assert all(len(recs) == R.PROFILED and all(b.get("skipped") and b.get("busy_s") is None and b.get("error") is None
                                               for b in recs) for recs in busy["arms"].values())
    probe = json.loads((out / "probe.json").read_text())
    assert probe["error"] is None and set(probe["arms"]) == set(R.PROBE_TAGS) and probe["site_reader"] is True
    # a peak only grows, but Linux counts pages for each processor and adds them up late: a later reading can be some hundred kB lower
    assert probe["peak_rss_bytes"] >= speed["peak_rss_bytes"] - 4 * 2 ** 20
    assert all(a.get("error") is None and len(a["steps"]) == 3 for a in probe["arms"].values())
    for t, a in probe["arms"].items():
        g, k = int(t[1]), t.split("_")[1]
        assert all(R.bpf_ok(k, st["bpf"], n) and cache_ok(f"{k}{g}", st["cache"]) for st in a["steps"]), t
    assert len({probe["arms"][t]["heldout_hex"] for t in R.PROBE_TAGS if t.startswith("P1_")}) == 1
    v = subprocess.run([sys.executable, os.path.join(BIX, "bix_reduce.py"), "--dir", str(out), "--out",
                        str(out / "verdict.json")], capture_output=True, text=True, timeout=300)
    assert v.returncode == 0, v.stderr
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["verdict"] == "VOID"
    assert any("patched 0, not 48" in x for x in verdict["reasons"]) and any("off-pin" in x for x in verdict["reasons"])
    assert verdict["P1s_1"]["verdict"] == "HELD" and verdict["P1s_4"]["verdict"] == "HELD"
    assert verdict["busy"]["class"] is None and verdict["rss"]["speed"]["peak_rss_bytes"] == speed["peak_rss_bytes"]
    assert verdict["P1"]["verdict"] == "UNTESTED" and "binding" in json.dumps(verdict["P1"])
