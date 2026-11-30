"""The dpp hook on CPU (the $0 shakedown, explore): the real hybrid tier, test_hybrid's one-layer eight-expert arena, the
fused kernel stubbed. Run from the repo root with PYTHONPATH=<repo>:<repo>/tests:
    python -m pytest bench/dpp/test_dpp_hook.py
Each test runs the hook in a fresh interpreter (it patches at import), so the toggle state is what that process set."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HOOK = ROOT / "bench" / "dpp" / "hook"

pytest.importorskip("nvme_arena")
pytest.importorskip("nvme_residency")
pytest.importorskip("cpu_grouped")
pytest.importorskip("bitsandbytes")

SCRIPT = textwrap.dedent(r'''
    import json, sys, torch
    import experts4bit_qlora.engines.hybrid as hy                # the hook patches here
    import nvme_residency
    from experts4bit_qlora.engines import hot_residency as hr
    sys.path.insert(0, sys.argv[2])
    import test_serve_hot_rows_floor_cold_path as t              # its arena builder, unchanged
    from test_hybrid import _manifest, _module, _Wrap, H, K

    real = nvme_residency.ColdTier
    class CpuTier(real):
        def __init__(self, *a, **k):
            k["pinned"] = False
            super().__init__(*a, **k)
    nvme_residency.ColdTier = CpuTier
    hr._fused_over_stack = lambda xr, *a, **k: torch.zeros_like(xr)
    import pathlib, tempfile
    tmp = pathlib.Path(tempfile.mkdtemp())
    path = t.tiny_arena.__wrapped__(tmp)
    model = _Wrap(_module())
    assert hy.enable_hybrid_tier(model, path, _manifest([0, 1], [2, 3, 4, 5, 6, 7], []), hot_rows=8, device="cpu",
                                 verbose=False) == 1
    st = model.experts._hot_residency
    c = hy._dpp_counters
    def fwd(ids):
        T = len(ids)
        with torch.no_grad():
            model.experts(torch.randn(T, H, dtype=torch.bfloat16), torch.tensor(ids), torch.rand(T, K, dtype=torch.bfloat16))
    # one prefill-mode chunk (8 rows) and three decode steps (1 row), as the runner sets them
    st.prefill_gpu_only(True); fwd([[0, 2], [1, 3], [2, 4], [5, 6], [7, 0], [3, 3], [4, 1], [6, 2]])
    for ids in ([[0, 2]], [[3, 4]], [[1, 0]]):
        st.prefill_gpu_only(False); fwd(ids)
    hy._dpp_append()
    print(json.dumps({"c": c, "gpu_only_after": st._gpu_only}))
''')


def _run(tmp_path, force):
    out = tmp_path / "counters.jsonl"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(HOOK), str(ROOT), str(ROOT / "tests")]),
               DPP_COUNTERS_OUT=str(out), DPP_FORCE_GPU_DECODE=force, DPP_COUNTERS_PERIOD_S="3600")
    r = subprocess.run([sys.executable, "-c", SCRIPT, str(tmp_path), str(ROOT / "tests")], env=env, capture_output=True,
                       text=True, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert rows and {k: rows[-1][k] for k in got["c"]} == got["c"]                 # the file carries the counters
    return got


def test_without_the_toggle_decode_dram_rows_stay_on_the_host(tmp_path):
    got = _run(tmp_path, "0")
    c = got["c"]
    # decode, hand-computed: [0,2] -> 2 is DRAM; [3,4] -> both DRAM; [1,0] -> none. 3 rows, 3 calls, 6 routed.
    assert (c["decode_calls"], c["decode_routed"], c["decode_nonvram"]) == (3, 6, 3)
    assert (c["decode_dram_cpu_rows"], c["decode_dram_gpu_rows"], c["decode_dram_gpu_unique"]) == (3, 0, 0)
    # prefill (8 rows, gpu-only on as the runner sets it): 16 routed, 0/1 are VRAM (4 rows), 12 DRAM rows on the GPU
    assert (c["prefill_calls"], c["prefill_routed"], c["prefill_nonvram"], c["prefill_dram_gpu_rows"]) == (1, 16, 12, 12)
    assert c["prefill_dram_gpu_unique"] == 6 and c["prefill_dram_cpu_rows"] == 0
    assert c["force_gpu_decode"] == 0 and c["mode_calls_false"] == 0 and got["gpu_only_after"] is False


def test_with_the_toggle_decode_dram_rows_go_to_the_gpu_and_prefill_is_unchanged(tmp_path):
    got = _run(tmp_path, "1")
    c = got["c"]
    assert (c["decode_calls"], c["decode_routed"], c["decode_nonvram"]) == (3, 6, 3)
    assert (c["decode_dram_cpu_rows"], c["decode_dram_gpu_rows"], c["decode_dram_gpu_unique"]) == (0, 3, 3)
    assert (c["prefill_calls"], c["prefill_routed"], c["prefill_nonvram"], c["prefill_dram_gpu_rows"]) == (1, 16, 12, 12)
    assert c["force_gpu_decode"] == 1 and c["mode_calls_false"] == 3 and got["gpu_only_after"] is True


def test_the_hook_is_inert_without_its_variable(tmp_path):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(HOOK), str(ROOT)]))
    env.pop("DPP_COUNTERS_OUT", None)
    r = subprocess.run([sys.executable, "-c", "import experts4bit_qlora.engines.hybrid as h; "
                        "print(hasattr(h, '_dpp_counters'), h._HybridTier.forward.__qualname__)"],
                       env=env, capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split() == ["False", "_HybridTier.forward"]
