"""E4B_TRITON_PREBIND (on by default; =0 turns it off): the prebound launch of the fused RMSNorm and rotary kernels is BIT-IDENTICAL to Triton's own
launch -- it launches the very compiled kernel Triton's lookup returns, across dtypes, odd sizes and misaligned pointers -- and
anything outside its contract (another Triton version, a launch hook, a callable grid, a changed global, since triton 3.7 a stages
hook) takes Triton's path."""
import collections
import copy
import importlib.util
import os
import subprocess
import sys
import types
import warnings

import pytest
import torch

from experts4bit_qlora.engines import triton_prebind as tp

try:
    import triton
    import triton.language as tl
except ImportError:                                    # pragma: no cover - macOS
    triton = tl = None

CUDA = torch.cuda.is_available() and triton is not None
SUPPORTED = triton is not None and tp._triton_version() in tp.SUPPORTED_TRITON
gpu = pytest.mark.skipif(not (CUDA and SUPPORTED), reason="needs CUDA and a Triton release the prebound path supports")


@pytest.fixture(autouse=True)
def _compiled_kernels_only(request):
    """An ``*_interp`` test file switches Triton's interpreter on for its whole process when it is imported, and a kernel decorated after
    that is no compiled kernel. Nothing here holds for such a kernel, so in that company every other test of this file is skipped and
    ``test_this_file_passes_with_the_interpreter_off`` runs the file in a process of its own. The switch is read when a test runs, not at
    import: the file that sets it may be collected after this one."""
    if os.environ.get("TRITON_INTERPRET") == "1" and request.node.name != "test_this_file_passes_with_the_interpreter_off":
        pytest.skip("Triton's interpreter is on in this process; this file's tests run in a process of their own")


def test_this_file_passes_with_the_interpreter_off():
    """Which files share a CI shard changes with every new test file, so what this file covers must not depend on its company."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("the interpreter is off: this file's tests ran in this process")
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.abspath(__file__)], env=env, cwd=root,
                          capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0 and " passed" in done.stdout, done.stdout[-4000:] + done.stderr[-2000:]


def test_on_unless_turned_off(monkeypatch):
    sentinel = object()
    monkeypatch.delenv("E4B_TRITON_PREBIND", raising=False)
    assert tp.prebind_requested()                      # the default (TC1 amendments 26 / 30)
    monkeypatch.setenv("E4B_TRITON_PREBIND", "0")
    assert not tp.prebind_requested() and tp.prebind(sentinel) is sentinel
    monkeypatch.setenv("E4B_TRITON_PREBIND", "1")
    assert tp.prebind_requested()
    assert tp.prebind(sentinel) is sentinel            # not a Triton kernel (or no Triton at all): returned as is


@pytest.mark.skipif(triton is None, reason="needs Triton")
@pytest.mark.filterwarnings("ignore:.*the prebound launches cover Triton:RuntimeWarning")
def test_unsupported_triton_version_keeps_tritons_launch(monkeypatch):
    from experts4bit_qlora.engines.rmsnorm_train import _rms_fwd
    if SUPPORTED:
        assert isinstance(tp.prebind(_rms_fwd, force=True), tp.Prebound)
    for v in ((3, 3), (3, 5), (3, 10), (4, 0), None):
        monkeypatch.setattr(tp, "_triton_version", lambda v=v: v)
        assert tp.prebind(_rms_fwd, force=True) is _rms_fwd


def test_an_uncovered_triton_is_named_once(monkeypatch):
    """With a stand-in for the package, so this runs without Triton: one warning a version, none for a covered release, with the
    launches off, on a ROCm build (which keeps Triton's launch whatever the version), or for a function that is not Triton's kernel."""
    monkeypatch.setattr(tp, "JITFunction", type("JITFunction", (), {}))
    kernel = tp.JITFunction()

    def heard(version, flag="1", hip=None, kernel=kernel):
        monkeypatch.setattr(tp, "triton", types.SimpleNamespace(__version__=version))
        monkeypatch.setattr(torch.version, "hip", hip, raising=False)
        monkeypatch.setenv("E4B_TRITON_PREBIND", flag)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            assert tp.prebind(kernel) is kernel
        return [str(x.message) for x in w]

    monkeypatch.setattr(tp, "_WARNED", set())
    assert heard("3.10.0", flag="0") == heard("3.10.0", hip="6.2") == heard("3.10.0", kernel=len) == []
    (text,) = heard("3.10.0")
    assert "cover Triton 3.4, 3.6, 3.7, 3.8, 3.9, not 3.10.0: Triton's own launch runs, with the same results" in text
    assert heard("3.10.1") == [] and len(heard("4.0.0")) == 1
    assert [heard(f"{a}.{b}.0") for a, b in tp.SUPPORTED_TRITON] == [[]] * len(tp.SUPPORTED_TRITON)


@pytest.mark.parametrize("version", [None, "3.9.0", "3.10.0", "main"])
@pytest.mark.parametrize("gone", [None, "triton.knobs", "triton.runtime.driver", "triton.runtime.jit"])
def test_a_triton_that_moved_its_parts_or_has_no_version_never_stops_the_import(monkeypatch, gone, version):
    """The module is read anew against a stand-in for the package: it loads, names what it met once, and keeps Triton's own launch."""
    fake, JITFunction = types.ModuleType("triton"), type("JITFunction", (), {})
    if version:
        fake.__version__ = version
    parts = {"triton.knobs": {}, "triton.runtime.driver": {"driver": None}, "triton.runtime.jit": {"JITFunction": JITFunction}}
    monkeypatch.setitem(sys.modules, "triton", fake)
    monkeypatch.setitem(sys.modules, "triton.runtime", None)                    # an installed Triton must not bring the missing part back
    for name, has in parts.items():
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        vars(sys.modules[name]).update(has)
        if name == gone:
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.delenv("E4B_TRITON_PREBIND", raising=False)
    spec = importlib.util.spec_from_file_location("experts4bit_qlora.engines._triton_prebind_again", tp.__file__)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    kernel = JITFunction()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert m.prebind(kernel) is kernel and m.prebind(kernel, force=True) is kernel
    covered = gone is None and version == "3.9.0"
    assert [f"not {version or 'this one'}: Triton's own launch runs" in str(x.message) for x in w] == ([] if covered else [True])


@pytest.mark.skipif(not SUPPORTED, reason="needs a Triton release the prebound path supports")
@pytest.mark.parametrize("knob, value", [("instrumentation_mode", "other"), ("fpsan_homomorphic_casts", True)])
def test_a_changed_compile_knob_is_another_kernel(monkeypatch, knob, value):
    """Triton puts these knobs into every launch's options, so a changed one must not reach the kernel kept for the old value. Triton's
    own launch is stood in for, so this needs no GPU."""
    from experts4bit_qlora.engines.rmsnorm_train import _rms_fwd
    knobs = types.SimpleNamespace(instrumentation_mode="", fpsan_homomorphic_casts=False)
    monkeypatch.setattr(tp, "_COMPILATION", knobs)
    p = tp.Prebound(_rms_fwd)
    p.device, p.stream = (lambda: 0), (lambda dev: 0)
    p._triton = lambda grid, args, kwargs: types.SimpleNamespace(run=lambda *a: None, function=0, packed_metadata=b"")
    args = tuple(range(len(p.names)))
    first = p[(1,)](*args)
    assert p[(1,)](*args) is first and len(p.kernels) == 1
    setattr(knobs, knob, value)
    assert p[(1,)](*args) is not first and len(p.kernels) == 2
    p.device = lambda: 1                                                      # so must another card not, nor Triton's debug knob
    assert p[(1,)](*args) is not first and len(p.kernels) == 3
    monkeypatch.setattr(tp.knobs.runtime, "debug", not tp.knobs.runtime.debug)
    assert p[(1,)](*args) is not first and len(p.kernels) == (4 if tp._triton_version() >= (3, 6) else 3)      # before 3.6: read once per kernel


def _launches(monkeypatch, name):
    """``(kernel, [(grid, args, kwargs), ...])``. The first is what the package's own call hands the launcher, on CPU tensors; each of the
    others changes one thing Triton compiles another kernel for."""
    from experts4bit_qlora.engines import rmsnorm_train, rope_train
    module, launcher, kernel = {"norm": (rmsnorm_train, "_rms_fwd_launch", "_rms_fwd"), "norm backward": (rmsnorm_train, "_rms_bwd_launch", "_rms_bwd"),
                                "rotary": (rope_train, "_rope_launch", "_rope_fwd")}[name]
    seen = []

    class Told:
        def __init__(self, keep):
            self.keep = keep

        def __getitem__(self, grid):
            return lambda *a, **kw: self.keep and seen.append((grid, a, kw))
    for mod, n in ((rmsnorm_train, "_rms_fwd_launch"), (rmsnorm_train, "_rms_bwd_launch"), (rope_train, "_rope_launch")):
        monkeypatch.setattr(mod, n, Told(n == launcher))
    if name == "rotary":
        rope_train._launch(torch.zeros(2, 4, 16, 64, dtype=torch.bfloat16), *(torch.zeros(2, 16, 64, dtype=torch.bfloat16) for _ in range(2)), False)
    else:
        x = torch.zeros(4, 2048, dtype=torch.bfloat16, requires_grad=True)
        rmsnorm_train.RMSNormFrozen.apply(x, torch.ones(2048, dtype=torch.bfloat16), 1e-6).sum().backward()
    (grid, args, kw), = seen
    ints = [i for i, a in enumerate(args) if type(a) is int]
    assert all(args[i] % 16 == 0 for i in (ints[0], ints[-1]))

    def other(i, value):
        return grid, args[:i] + (value,) + args[i + 1:], kw
    flag = "BWD" if name == "rotary" else "MUL_FP32"
    return getattr(module, kernel), [(grid, args, kw), other(ints[0], 1 << 33), other(ints[0], args[ints[0]] + 1),        # past 32 bits; odd
                                     other(ints[-1], 1), other(ints[-1], 17),                                             # the same % 16
                                     other(0, torch.zeros(args[0].numel() + 1, dtype=args[0].dtype)[1:]),                 # off a 16-byte boundary
                                     other(1, args[1].float()), (grid, args, dict(kw, num_warps=2 * kw["num_warps"])),
                                     (grid, args, dict(kw, **{flag: not kw[flag]})), (grid, args, dict(kw, enable_fp_fusion=False))]


@pytest.mark.skipif(not SUPPORTED, reason="needs a Triton release the prebound path supports")
@pytest.mark.parametrize("name", ["norm", "norm backward", "rotary"])
def test_both_launches_hand_triton_the_same(monkeypatch, name):
    """No card: Triton's own ``run``, key and compiler, with a driver that stands in for an RTX 5090. Its launcher keeps what it is handed."""
    from triton.backends.compiler import GPUTarget
    from triton.runtime.driver import driver
    fn, launches = _launches(monkeypatch, name)
    k = copy.copy(fn)                                                    # its own caches: nothing here stays with the package's kernel
    k.device_caches = collections.defaultdict(k.create_binder)
    calls, functions = [], iter(range(1, 99))
    utils = types.SimpleNamespace(load_binary=lambda *a: (object(), next(functions), 0, 0, 1024), unload_module=lambda m: None,
                                  get_device_properties=lambda dev: {"max_shared_mem": 1 << 20})
    card = types.SimpleNamespace(get_current_device=lambda: 63, get_current_stream=lambda dev: 700 + dev, utils=utils,
                                 get_current_target=lambda: GPUTarget("cuda", 120, 32), launcher_cls=lambda src, meta: lambda *a: calls.append(a))
    saved = dict(vars(driver))
    driver.set_active(card)
    try:
        p = tp.Prebound(k)

        def nothing(x):                                                  # no hook, a chain without one, or the metadata for it
            return x is None or type(x).__name__ == "LazyDict" or getattr(x, "calls", x) == []
        for grid, args, kw in launches:
            tritons = k[grid](*args, **kw)
            p[grid](*args, **kw)                                         # Triton's own launch the first time
            before = tp.PREBIND_STATS["prebound"]
            assert p[grid](*args, **kw) is tritons and tp.PREBIND_STATS["prebound"] == before + 1         # the very kernel: the same binary
            want, _, got = calls[-3:]
            assert got[:4] == tuple(grid) + (1,) * (3 - len(grid)) + (763,) and len(want) == len(got) == 9 + len(k.params)
            assert all(a is b or (nothing(a) if b is None else type(a) is type(b) and not torch.is_tensor(a) and a == b)
                       for a, b in zip(want, got))
            assert all(a is b for a, b in zip(args, got[9:]) if torch.is_tensor(a))
        assert len({c[4] for c in calls}) == len(launches)               # each case above is another kernel to Triton
    finally:
        for made in k.device_caches[63][0].values():
            made.module = None                                           # nothing to unload when it is freed
        vars(driver).clear()
        vars(driver).update(saved)


@pytest.mark.skipif(triton is None, reason="needs Triton")
def test_flag_binds_the_launchers_at_import():
    code = ("from experts4bit_qlora.engines import rmsnorm_train as r, rope_train as p\n"
            "from experts4bit_qlora.engines.triton_prebind import Prebound\n"
            "print([isinstance(f, Prebound) for f in (r._rms_fwd_launch, r._rms_bwd_launch, p._rope_launch)],"
            " r._rms_fwd_launch is r._rms_fwd)")
    on = f"[{SUPPORTED}, {SUPPORTED}, {SUPPORTED}] {not SUPPORTED}"
    for flag, want in (("1", on), ("0", "[False, False, False] True"), (None, on)):   # None: unset, the default
        env = {k: v for k, v in os.environ.items() if k != "E4B_TRITON_PREBIND"}
        if flag is not None:
            env["E4B_TRITON_PREBIND"] = flag
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
        assert out.strip().splitlines()[-1] == want


def _tritons_kernel(fn, args, kwargs):
    """The compiled kernel Triton's own ``run`` would launch for these arguments (its binder, key and per-device cache)."""
    from triton import knobs
    from triton.runtime.driver import driver
    kw = dict(kwargs)
    kw["debug"] = kw.get("debug", fn.debug) or knobs.runtime.debug
    if tp._triton_version() >= (3, 6):
        kw["instrumentation_mode"] = knobs.compilation.instrumentation_mode
    if tp._triton_version() >= (3, 9):
        kw["fpsan_homomorphic_casts"] = knobs.compilation.fpsan_homomorphic_casts
    caches = fn.device_caches[driver.active.get_current_device()]
    _, spec, opts = caches[-1](*args, **kw)
    if len(caches) == 5:                                # 3.6: (kernels, key cache, target, backend, binder)
        from triton.runtime.jit import compute_cache_key
        return caches[0].get(compute_cache_key(caches[1], spec, opts))
    return caches[0].get(str(spec) + str(opts))


def _rms(rt, base, skip, shape, w, off, f32, fwd_launch, bwd_launch, dy):
    """Forward and dx through ``rmsnorm_frozen`` with the given launchers, on ``base[skip:]`` (a view ``skip`` elements past an
    aligned allocation, so its pointer is misaligned for skip > 0)."""
    saved = rt._rms_fwd_launch, rt._rms_bwd_launch
    rt._rms_fwd_launch, rt._rms_bwd_launch = fwd_launch, bwd_launch
    try:
        b = base.detach().clone().requires_grad_(True)
        y = rt.rmsnorm_frozen(b[skip:].view(shape), w, 1e-6, off, f32)
        (g,) = torch.autograd.grad(y, b, dy)
        return y, g
    finally:
        rt._rms_fwd_launch, rt._rms_bwd_launch = saved


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("variant", [(0.0, False), (0.0, True), (1.0, False), (1.0, True)])
def test_rmsnorm_prebound_is_bit_identical(dtype, variant):
    from experts4bit_qlora.engines import rmsnorm_train as rt
    pf, pb = tp.Prebound(rt._rms_fwd), tp.Prebound(rt._rms_bwd)
    before = tp.PREBIND_STATS["prebound"]
    g = torch.Generator(device="cuda").manual_seed(0)
    # odd widths and row counts move Triton's divisibility specialization; offset views move the pointer off 16-byte alignment
    for rows, N in ((1, 7), (3, 33), (13, 100), (8, 127), (64, 128), (5, 1000), (4, 2047), (6, 2048), (2, 4096)):
        for skip in (0, 1, 3):
            base = torch.randn(rows * N + skip, generator=g, device="cuda").to(dtype)
            w = (torch.rand(N, generator=g, device="cuda") + 0.5).to(dtype)
            dy = torch.randn(rows, N, generator=g, device="cuda").to(dtype)
            for _ in range(2):                         # the first launch of a key fills the cache, the second is prebound
                ya, ga = _rms(rt, base, skip, (rows, N), w, *variant, rt._rms_fwd, rt._rms_bwd, dy)
                yb, gb = _rms(rt, base, skip, (rows, N), w, *variant, pf, pb, dy)
                assert torch.equal(ya, yb) and torch.equal(ga, gb), (rows, N, skip)
    assert tp.PREBIND_STATS["prebound"] > before


@gpu
@pytest.mark.parametrize("B,L,Hq,Hk,D", [(2, 190, 32, 4, 128), (1, 7, 4, 2, 64), (2, 33, 8, 8, 128), (1, 1, 2, 1, 32)])
def test_rope_prebound_is_bit_identical(B, L, Hq, Hk, D):
    from experts4bit_qlora.engines import rope_train as rp
    torch.manual_seed(0)
    q = torch.randn(B, L, Hq, D, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    k = torch.randn(B, L, Hk, D, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    ang = torch.randn(1, L, D // 2, device="cuda")
    ang = torch.cat((ang, ang), -1)
    cos, sin = ang.cos().to(torch.bfloat16), ang.sin().to(torch.bfloat16)
    gq, gk = torch.randn_like(q), torch.randn_like(k)
    outs = []
    for launch in (rp._rope_fwd, tp.Prebound(rp._rope_fwd)):
        saved, rp._rope_launch = rp._rope_launch, launch
        try:
            for _ in range(2):
                before = tp.PREBIND_STATS["prebound"]
                qa, ka = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
                y = rp.rope_qk(qa, ka, cos, sin)
                outs.append(y + torch.autograd.grad(y, (qa, ka), (gq, gk)))
            # the second time round the shortcut takes all four launches, q and k, forward and backward; Triton's own path takes none
            assert tp.PREBIND_STATS["prebound"] - before == (4 if isinstance(launch, tp.Prebound) else 0)
        finally:
            rp._rope_launch = saved
    for a, b in zip(outs[1], outs[3]):
        assert torch.equal(a, b)


@gpu
def test_prebound_launches_tritons_own_compiled_kernel():
    from experts4bit_qlora.engines import rmsnorm_train as rt
    p = tp.Prebound(rt._rms_fwd)
    for dtype in (torch.bfloat16, torch.float16):
        for rows, N in ((1, 2), (2, 16), (3, 17), (4, 48), (7, 1024), (1, 4096)):
            for skip in (0, 1, 8):
                base = torch.randn(rows * N + skip, device="cuda").to(dtype)
                x, w = base[skip:].view(rows, N), torch.ones(N, device="cuda", dtype=dtype)
                y, r = torch.empty_like(x), torch.empty(rows, device="cuda")
                args = (x, w, y, r, x.stride(0), N, 1e-6)
                kw = dict(ROWS=1, BLOCK=triton.next_power_of_2(N), num_warps=1, OFFSET=0.0, MUL_FP32=False)
                p[(rows,)](*args, **kw)                 # fills
                k = p[(rows,)](*args, **kw)             # prebound
                assert k is not None and k is _tritons_kernel(rt._rms_fwd, args, kw), (dtype, rows, N, skip)


@gpu
def test_launch_hook_and_callable_grid_take_tritons_path():
    from triton import knobs
    from experts4bit_qlora.engines import rmsnorm_train as rt
    p = tp.Prebound(rt._rms_fwd)
    x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(64, device="cuda", dtype=torch.bfloat16)
    y, r = torch.empty_like(x), torch.empty(4, device="cuda")
    kw = dict(ROWS=1, BLOCK=64, num_warps=1)
    p[(4,)](x, w, y, r, 64, 64, 1e-6, **kw)
    seen = []

    def hook(meta):
        seen.append(meta)

    chain = knobs.runtime.launch_enter_hook
    if hasattr(chain, "add"):                          # 3.6: a HookChain
        chain.add(hook)
    else:
        knobs.runtime.launch_enter_hook = hook
    try:
        before = tp.PREBIND_STATS["triton"]
        p[(4,)](x, w, y, r, 64, 64, 1e-6, **kw)
        torch.cuda.synchronize()
        assert seen and tp.PREBIND_STATS["triton"] == before + 1
    finally:
        if hasattr(chain, "remove"):
            chain.remove(hook)
        else:
            knobs.runtime.launch_enter_hook = None
    before = tp.PREBIND_STATS["triton"]
    p[lambda meta: (4,)](x, w, y, r, 64, 64, 1e-6, **kw)
    assert tp.PREBIND_STATS["triton"] == before         # a callable grid is Triton's own launch (not even counted)
    ref = torch.empty_like(y)
    rt._rms_fwd[(4,)](x, w, ref, r, 64, 64, 1e-6, **kw)
    assert torch.equal(y, ref)


if triton is not None:
    _SCALE = tl.constexpr(2)

    @triton.jit
    def _scaled_copy(X, Y, n, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        m = i < n
        tl.store(Y + i, tl.load(X + i, mask=m) * _SCALE, mask=m)


@gpu
def test_a_changed_global_is_refused_like_triton_refuses_it():
    global _SCALE
    p = tp.Prebound(_scaled_copy)
    x = torch.arange(8, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    p[(1,)](x, y, 8, BLOCK=8)
    p[(1,)](x, y, 8, BLOCK=8)
    assert torch.equal(y, x * 2)
    if not _scaled_copy.used_global_vals:
        pytest.skip("this Triton does not record the kernel's globals")
    saved, _SCALE = _SCALE, tl.constexpr(3)
    try:
        with pytest.raises(RuntimeError, match="changed"):
            p[(1,)](x, y, 8, BLOCK=8)
    finally:
        _SCALE = saved


@gpu
def test_a_stages_hook_takes_tritons_path_since_triton_37():
    """Since 3.7 Triton adds a registered compiler-stages hook's pipeline hash to its kernel key (3.4 and 3.6 do not), so there a launch
    with one registered takes Triton's path."""
    if tp._triton_version() < (3, 7):
        pytest.skip("this Triton does not key a launch on the stages hook")
    from triton import knobs
    from experts4bit_qlora.engines import rmsnorm_train as rt
    p = tp.Prebound(rt._rms_fwd)
    x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(64, device="cuda", dtype=torch.bfloat16)
    y, r = torch.empty_like(x), torch.empty(4, device="cuda")
    kw = dict(ROWS=1, BLOCK=64, num_warps=1)
    for _ in range(2):
        p[(4,)](x, w, y, r, 64, 64, 1e-6, **kw)

    def hook(*args):                                   # called bare for the key's (key, hash), and with the stages at compile
        return ("prebind-test", "0") if not args else None

    saved, knobs.runtime.add_stages_inspection_hook = knobs.runtime.add_stages_inspection_hook, hook
    try:
        before = dict(tp.PREBIND_STATS)
        ref = torch.empty_like(y)
        p[(4,)](x, w, ref, r, 64, 64, 1e-6, **kw)
        assert tp.PREBIND_STATS == {"prebound": before["prebound"], "triton": before["triton"] + 1}
    finally:
        knobs.runtime.add_stages_inspection_hook = saved
    assert torch.equal(ref, y)


if triton is not None:
    @triton.jit
    def _plus_one(X, Y, n, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        m = i < n
        tl.store(Y + i, tl.load(X + i, mask=m) + 1, mask=m)


@gpu
def test_async_compile_keeps_only_tritons_compiled_kernel():
    """Under AsyncCompileMode the launch that compiles a key returns a FutureKernel proxy in triton 3.7 (3.6 resolves it first):
    what is kept is the CompiledKernel Triton's own lookup returns, never the proxy."""
    ac = pytest.importorskip("triton.runtime._async_compile")
    from concurrent.futures import ThreadPoolExecutor
    p = tp.Prebound(_plus_one)                         # a kernel no other test compiles
    x = torch.arange(32, device="cuda", dtype=torch.float32)
    ys = [torch.empty_like(x) for _ in range(3)]
    with ThreadPoolExecutor(1) as pool, ac.AsyncCompileMode(pool):
        got = [p[(1,)](x, y, 32, BLOCK=32) for y in ys]
    ((kept, *_),) = p.kernels.values()
    assert not hasattr(kept, "result") and kept is _tritons_kernel(_plus_one, (x, ys[0], 32), dict(BLOCK=32)) and got[-1] is kept
    assert all(torch.equal(y, x + 1) for y in ys)


@gpu
def test_a_tensor_passed_by_keyword_is_never_cached():
    from experts4bit_qlora.engines import rmsnorm_train as rt
    p = tp.Prebound(rt._rms_fwd)
    x = torch.randn(2, 32, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(32, device="cuda", dtype=torch.bfloat16)
    y, r = torch.empty_like(x), torch.empty(2, device="cuda")
    for _ in range(3):
        p[(2,)](x, w, y, R=r, stride=32, N=32, eps=1e-6, ROWS=1, BLOCK=32, num_warps=1)
    assert not p.kernels
