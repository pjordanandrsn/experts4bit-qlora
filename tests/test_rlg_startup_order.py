# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RLG's start-up order (bench/rlg/RLG-PREREG-AMENDMENT-1.md, #2211): the deterministic mode is enabled before anything
imports bitsandbytes.

On a CUDA host, importing bitsandbytes initialises CUDA (``bitsandbytes.functional`` imports ``cextension``, whose
module-level ``get_native_library()`` reads each device's capability through ``torch.cuda._lazy_init``), and every import of
experts4bit_qlora imports bitsandbytes. ``enable_training_determinism()`` refuses an initialised CUDA, so box rlg-5090-1
stopped in its first process. A CPU never initialises CUDA, so the box rehearsal (tests/test_rlg_measure_smoke.py, whose
harness also imports the package before the script runs) could not see it. Each case here runs in a fresh interpreter
whose prelude makes the import of bitsandbytes flip ``torch.cuda.is_initialized()`` to True, as a CUDA host does."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("bitsandbytes")

REPO = Path(__file__).resolve().parents[1]
MEASURE = REPO / "bench" / "rlg" / "rlg_measure.py"

PRELUDE = f"""
import importlib.util, sys
import torch
STATE = {{"cuda": False}}
torch.cuda.is_initialized = lambda: STATE["cuda"]


class BitsandbytesInitialisesCuda:
    def find_spec(self, name, path=None, target=None):
        if name == "bitsandbytes":
            STATE["cuda"] = True
        return None


sys.meta_path.insert(0, BitsandbytesInitialisesCuda())
spec = importlib.util.spec_from_file_location("rlg_measure", {str(MEASURE)!r})
rm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rm)
assert "bitsandbytes" not in sys.modules and "experts4bit_qlora" not in sys.modules
"""


def _run(body, cublas_at_start=True):
    """A fresh interpreter with the box's environment. ``cublas_at_start=False`` leaves CUBLAS_WORKSPACE_CONFIG out of the
    environment the process starts with (the body sets it through os.environ): the case the package refuses on every
    version, #2218's fix included, since a setting made after start may postdate a cuBLAS handle."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("E4B_", "CUBLAS_")) and k not in ("PYTHONPATH",)}
    env.update(E4B_TRAIN_DETERMINISTIC="1", E4B_ABSMAX_DQ="0", PYTHONPATH=str(REPO))
    if cublas_at_start:
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    return subprocess.run([sys.executable, "-c", PRELUDE + body], cwd=REPO, env=env, capture_output=True, text=True,
                          timeout=600)


def test_the_simulated_host_reproduces_the_package_s_refusal():
    """The package imported, then the mode enabled: CUDA is initialised by then, and the package refuses, as it did on
    rlg-5090-1. The setting is made inside the process here, so the refusal holds on every package version (#2218's fix
    lets a process that STARTED with the setting through, which rlg-5090-1's would have been)."""
    done = _run("""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import experts4bit_qlora
assert STATE["cuda"], "importing the package imported bitsandbytes"
try:
    rm._environment("R", None)
except RuntimeError as e:
    assert "CUDA is already initialized" in str(e), e
    print("REFUSED")
""", cublas_at_start=False)
    assert done.returncode == 0 and "REFUSED" in done.stdout, done.stdout + done.stderr


def test_the_mode_is_enabled_before_the_package_and_the_package_reuses_it():
    done = _run("""
env = rm._environment("R", None)
assert env["bitsandbytes_imported_at_enable"] is False and env["cuda_initialized_at_enable"] is False, env
import experts4bit_qlora
from experts4bit_qlora.engines import train_determinism as td
from experts4bit_qlora.engines.train_determinism import deterministic_backward
assert STATE["cuda"], "the simulated host initialised CUDA when bitsandbytes was imported"
assert td is sys.modules[rm.TD_MODULE] and td.STATE["enabled"], "one module object, enabled"
with deterministic_backward():
    assert torch.are_deterministic_algorithms_enabled()
assert not torch.are_deterministic_algorithms_enabled()
print("ENABLED")
""")
    assert done.returncode == 0 and "ENABLED" in done.stdout, done.stdout + done.stderr


def test_load_enables_the_mode_before_it_imports_anything():
    """``_load`` itself: the environment and the mode first, then transformers and experts4bit_qlora. Its first failure here
    must be the missing snapshot's, after the imports, not the deterministic mode's refusal."""
    done = _run("""
import types
args = types.SimpleNamespace(snap="/nonexistent/rlg-snapshot", ds="/nonexistent/ds.json", knob_off=None)
try:
    rm._load(args, "R")
except RuntimeError as e:
    if "CUDA is already initialized" in str(e):
        raise
    print("PAST THE MODE:", type(e).__name__)
except (OSError, ValueError) as e:
    print("PAST THE MODE:", type(e).__name__)
assert STATE["cuda"] and sys.modules[rm.TD_MODULE].STATE["enabled"]
print("LOADED IN ORDER")
""")
    assert done.returncode == 0 and "LOADED IN ORDER" in done.stdout, done.stdout + done.stderr
