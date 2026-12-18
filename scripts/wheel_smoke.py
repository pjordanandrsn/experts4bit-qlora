"""Built-artifact smoke: run against the INSTALLED wheel, never the repo tree.

Mirrors the README's promised surface (Install + the "Which door?" tree).
The invariant: README's promised surface == the wheel's importable surface.
CPU-pure: bf16-passthrough forward (no quantize kernels), plus the B-series
deprecation check — enable_hot_residency warns DeprecationWarning at call.
"""
import warnings

import torch

import experts4bit_qlora as e4b
from experts4bit_qlora import (  # the "Which door?" surface
    Experts4bit, ExpertsLoRA, ExpertsNbit,
    cold_engine_available, cpu_router_available, disable_cold_engine,
    disable_cpu_router, disable_fast,
    disable_hot_residency, disable_pipelined_residency,
    enable_cold_engine, enable_cpu_router, enable_expert_offload, enable_fast,
    enable_hot_residency, enable_pipelined_residency, verify_moe_4bit,
)

_SURFACE = (
    Experts4bit, ExpertsLoRA, ExpertsNbit,
    cold_engine_available, cpu_router_available, disable_cold_engine,
    disable_cpu_router, disable_fast,
    disable_hot_residency, disable_pipelined_residency,
    enable_cold_engine, enable_cpu_router, enable_expert_offload, enable_fast,
    enable_hot_residency, enable_pipelined_residency, verify_moe_4bit,
)


def check_version() -> None:
    """The installed wheel reports its own metadata's version, and, where the caller names one (E4B_EXPECT_VERSION:
    the release tag in release.yml, pyproject's version in CI), that version. From 0.59.0 the package reads its
    version at import (experts4bit_qlora/_version.py); this is the check that a wheel install answers from its
    metadata rather than from a source tree or the non-release fallback."""
    import importlib.metadata as md
    import os

    meta = md.version("experts4bit-qlora")
    assert e4b.__version__ == meta, f"__version__ {e4b.__version__!r} != installed metadata {meta!r}"
    assert e4b.__version__ != "0+unknown", "the wheel reports the non-release fallback version"
    want = os.environ.get("E4B_EXPECT_VERSION", "").strip()
    if want.startswith("v"):
        want = want[1:]
    if want:
        assert e4b.__version__ == want, f"__version__ {e4b.__version__!r} != expected {want!r} (E4B_EXPECT_VERSION)"
    print("version:", e4b.__version__, f"(metadata; expected {want})" if want else "(metadata)")


def main() -> int:
    check_version()
    print(f"surface: {len(_SURFACE)} public names importable")
    import importlib.resources as ir
    assert ir.files("experts4bit_qlora").joinpath("py.typed").is_file(), "py.typed missing from wheel"
    print("py.typed ships")

    # reference-path micro: bf16 passthrough builds + forwards with no quantize kernels
    gate_up = torch.randn(4, 2 * 64, 32)
    down = torch.randn(4, 32, 64)
    base = ExpertsNbit.from_float(gate_up, down, has_gate=True, quant_type="bf16",
                                  compute_dtype=torch.float32)
    hs = torch.randn(3, 32)
    idx = torch.stack([torch.randperm(4)[:2] for _ in range(3)])
    wts = torch.softmax(torch.randn(3, 2), dim=-1)
    out = base(hs, idx, wts)
    assert out.shape == (3, 32) and torch.isfinite(out).all()
    print("reference forward micro OK")

    # deprecation: fires on the hot path (and only there)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            enable_hot_residency(object(), [])
        except Exception:
            pass  # kernel-import/arg errors are fine; the warning precedes them
        hot_warns = [x for x in w if issubclass(x.category, DeprecationWarning)]
    assert hot_warns, "enable_hot_residency must warn DeprecationWarning at call"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert cold_engine_available() is True
        try:
            enable_cold_engine(base, hot_sets=[[]], device="cpu", dequant="torch")
            disable_cold_engine(base)
        except Exception:
            pass
        assert not [x for x in w if issubclass(x.category, DeprecationWarning)], \
            "no DeprecationWarning outside the hot path"
    print("deprecation fires on the hot path only")
    print("WHEEL SMOKE: ALL GREEN")
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
