"""E4B_TRAIN_DETERMINISTIC=1 (engines/train_determinism.py): the fused training path's deterministic mode.

Checked: the knob parses; it refuses BY NAME at trainer start without CUBLAS_WORKSPACE_CONFIG (or with a value that is not
deterministic) and with a disagreeing E4B_TRAIN_DET_GATHER; with CUDA already initialized it enables only when the
process STARTED with a deterministic CUBLAS_WORKSPACE_CONFIG that is unchanged since (#2218: on a CUDA host importing
the package initializes CUDA), read from /proc/self/environ, and refuses where that cannot be read; enabled, it turns
the det gather on and the fill off; and deterministic_backward scopes strict mode to the backward only: on inside, off
after, off after a raise, refused when already on at entry or when the mode was never enabled. The trainer and the
layer-major step wrap their backward in it.
"""
import inspect
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from experts4bit_qlora.engines import train_determinism as td


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    import torch.utils.deterministic
    fill = torch.utils.deterministic.fill_uninitialized_memory
    monkeypatch.setitem(td.STATE, "enabled", False)
    for v in ("E4B_TRAIN_DETERMINISTIC", "E4B_TRAIN_DET_GATHER", "CUBLAS_WORKSPACE_CONFIG"):
        # setenv first so monkeypatch records an absent variable as absent (a delenv of one records nothing), and the
        # E4B_TRAIN_DET_GATHER=1 that enable_training_determinism() sets does not outlive the test
        monkeypatch.setenv(v, "")
        monkeypatch.delenv(v)
    yield
    torch.utils.deterministic.fill_uninitialized_memory = fill
    torch.use_deterministic_algorithms(False)


def test_the_knob_is_off_unless_one(monkeypatch):
    for v, want in (("1", True), (" 1 ", True), ("0", False), ("", False), ("true", False)):
        monkeypatch.setenv("E4B_TRAIN_DETERMINISTIC", v)
        assert td.deterministic_requested() is want


@pytest.mark.parametrize("cw", [None, "", ":0:0", "4096:8"])
def test_it_refuses_by_name_without_a_deterministic_cublas_config(monkeypatch, cw):
    if cw is not None:
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", cw)
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
        td.enable_training_determinism()
    assert td.STATE["enabled"] is False


def test_it_refuses_after_cuda_is_initialized(monkeypatch):
    """Checked, not a convention: with CUDA already initialized a cuBLAS handle may exist that never read the setting,
    unless the setting was in the environment the process started with. Here it was not (only set since)."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(td, "initial_environ_value", lambda name: None)
    with pytest.raises(RuntimeError, match="before any CUDA work") as e:
        td.enable_training_determinism()
    assert "before the process starts" in str(e.value) and "starting environment it is unset" in str(e.value)
    assert td.STATE["enabled"] is False


@pytest.mark.parametrize("cw", [":4096:8", ":16:8"])
def test_after_cuda_it_enables_when_the_process_started_with_the_setting(monkeypatch, cw):
    """#2218: on a CUDA host importing the package initializes CUDA (bitsandbytes reads each device's capability), but
    no cuBLAS handle can predate a setting the process started with."""
    import torch.utils.deterministic
    from experts4bit_qlora.engines import fast
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", cw)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(td, "initial_environ_value", {"CUBLAS_WORKSPACE_CONFIG": cw}.get)
    torch.utils.deterministic.fill_uninitialized_memory = True
    td.enable_training_determinism()
    assert td.STATE["enabled"] is True and fast.det_gather_enabled()
    assert torch.utils.deterministic.fill_uninitialized_memory is False


@pytest.mark.parametrize("start, now", [(":0:0", ":4096:8"),       # started non-deterministic, set since
                                        ("4096:8", "4096:8"),       # never deterministic
                                        (":16:8", ":4096:8"),       # changed since the start
                                        (":4096:8", None)])         # unset since the start
def test_after_cuda_it_refuses_unless_the_start_value_is_deterministic_and_unchanged(monkeypatch, start, now):
    if now is not None:
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", now)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(td, "initial_environ_value", {"CUBLAS_WORKSPACE_CONFIG": start}.get)
    with pytest.raises(RuntimeError, match="CUDA is already initialized") as e:
        td.enable_training_determinism()
    assert f"starting environment it is {start!r}" in str(e.value)
    assert td.STATE["enabled"] is False


def test_after_cuda_it_refuses_where_the_starting_environment_is_unknown(monkeypatch):
    """Not Linux (no /proc/self/environ): as strict as before #2218."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(td, "initial_environ_value", lambda name: td.INITIAL_ENV_UNKNOWN)
    with pytest.raises(RuntimeError, match="CUDA is already initialized") as e:
        td.enable_training_determinism()
    assert "unknown (no /proc/self/environ)" in str(e.value)
    assert td.STATE["enabled"] is False


def test_the_starting_environment_is_read_from_proc_self_environ(monkeypatch, tmp_path):
    """NUL-separated KEY=VALUE bytes; the first entry wins, as getenv's does; an entry that does not decode is absent;
    an unreadable file is unknown."""
    p = tmp_path / "environ"
    p.write_bytes(b"A=1\0CUBLAS_WORKSPACE_CONFIG=:4096:8\0CUBLAS_WORKSPACE_CONFIG=:0:0\0BAD=\xff\xfe\0EMPTY=\0"
                  b"CUBLAS_WORKSPACE_CONFIGX=:16:8\0")
    monkeypatch.setattr(td, "_PROC_ENVIRON", str(p))
    assert td.initial_environ_value("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    assert td.initial_environ_value("A") == "1" and td.initial_environ_value("EMPTY") == ""
    assert td.initial_environ_value("BAD") is None and td.initial_environ_value("MISSING") is None
    assert td.initial_environ_value("CUBLAS_WORKSPACE") is None
    monkeypatch.setattr(td, "_PROC_ENVIRON", str(tmp_path / "missing"))
    assert td.initial_environ_value("A") is td.INITIAL_ENV_UNKNOWN


# A fresh interpreter whose import of bitsandbytes flips torch.cuda.is_initialized() to True, as on a CUDA host:
# bitsandbytes.functional imports cextension, whose module-level get_native_library() reads each device's capability
# through torch.cuda._lazy_init. Every import of experts4bit_qlora imports bitsandbytes.
PRELUDE = """
import os, sys
import torch
STATE = {"cuda": False}
torch.cuda.is_initialized = lambda: STATE["cuda"]


class BitsandbytesInitialisesCuda:
    def find_spec(self, name, path=None, target=None):
        if name == "bitsandbytes":
            STATE["cuda"] = True
        return None


sys.meta_path.insert(0, BitsandbytesInitialisesCuda())
assert "bitsandbytes" not in sys.modules and "experts4bit_qlora" not in sys.modules
"""


def _run_fresh(body, **start_env):
    repo = Path(__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "CUBLAS_")) and k != "PYTHONPATH"}
    env.update(E4B_TRAIN_DETERMINISTIC="1", PYTHONPATH=str(repo), **start_env)
    return subprocess.run([sys.executable, "-c", PRELUDE + body], cwd=repo, env=env, capture_output=True, text=True,
                          timeout=600)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the starting environment is read from /proc/self/environ "
                    "(Linux); elsewhere an initialized CUDA is refused, as before #2218")
def test_a_cuda_host_that_imports_the_package_first_enables_the_mode_when_started_with_the_setting():
    """#2218's reproduction: the package imported (CUDA initialized), then the mode enabled, as experts4bit_qlora/train.py
    does. With CUBLAS_WORKSPACE_CONFIG in the starting environment it enables."""
    done = _run_fresh("""
import experts4bit_qlora
from experts4bit_qlora.engines import train_determinism as td
assert STATE["cuda"] and torch.cuda.is_initialized(), "importing the package imported bitsandbytes"
td.enable_training_determinism()
assert td.STATE["enabled"] and os.environ["E4B_TRAIN_DET_GATHER"] == "1"
assert td.initial_environ_value("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
print("ENABLED")
""", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    assert done.returncode == 0 and "ENABLED" in done.stdout, done.stdout + done.stderr


def test_a_cuda_host_refuses_a_setting_made_only_after_the_process_started():
    """The same order with CUBLAS_WORKSPACE_CONFIG set through os.environ inside the process, before the import: not in
    the starting environment, so a handle could predate it, and the mode refuses (on every platform)."""
    done = _run_fresh("""
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import experts4bit_qlora
from experts4bit_qlora.engines import train_determinism as td
assert STATE["cuda"] and torch.cuda.is_initialized(), "importing the package imported bitsandbytes"
assert td.initial_environ_value("CUBLAS_WORKSPACE_CONFIG") in (None, td.INITIAL_ENV_UNKNOWN)
try:
    td.enable_training_determinism()
except RuntimeError as e:
    assert "CUDA is already initialized" in str(e) and "before the process starts" in str(e), e
    assert not td.STATE["enabled"]
    print("REFUSED")
""")
    assert done.returncode == 0 and "REFUSED" in done.stdout, done.stdout + done.stderr


def test_it_refuses_a_disagreeing_det_gather(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setenv("E4B_TRAIN_DET_GATHER", "0")
    with pytest.raises(RuntimeError, match="E4B_TRAIN_DET_GATHER"):
        td.enable_training_determinism()


@pytest.mark.parametrize("cw", [":4096:8", ":16:8"])
def test_enabled_it_turns_the_gather_on_and_the_fill_off(monkeypatch, cw):
    import torch.utils.deterministic
    from experts4bit_qlora.engines import fast
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", cw)
    torch.utils.deterministic.fill_uninitialized_memory = True
    td.enable_training_determinism()
    assert td.STATE["enabled"] is True and fast.det_gather_enabled()
    assert torch.utils.deterministic.fill_uninitialized_memory is False


def _enabled(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setenv("E4B_TRAIN_DETERMINISTIC", "1")
    td.enable_training_determinism()


def test_strict_mode_is_on_for_the_backward_only(monkeypatch):
    _enabled(monkeypatch)
    x = torch.randn(8, 4, requires_grad=True)
    assert not torch.are_deterministic_algorithms_enabled()               # the forward runs with it off
    loss = (x * 2).sum()
    with td.deterministic_backward():
        assert torch.are_deterministic_algorithms_enabled()
        loss.backward()
    assert not torch.are_deterministic_algorithms_enabled()               # and it is off again for the next step
    assert torch.equal(x.grad, torch.full_like(x, 2.0))


def test_strict_mode_is_off_after_a_raise(monkeypatch):
    _enabled(monkeypatch)
    with pytest.raises(ValueError):
        with td.deterministic_backward():
            raise ValueError("a backward that fails")
    assert not torch.are_deterministic_algorithms_enabled()


def test_it_refuses_when_strict_mode_is_already_on(monkeypatch):
    _enabled(monkeypatch)
    torch.use_deterministic_algorithms(True)
    with pytest.raises(RuntimeError, match="already on"):
        with td.deterministic_backward():
            pass


def test_it_refuses_the_mode_without_enable(monkeypatch):
    monkeypatch.setenv("E4B_TRAIN_DETERMINISTIC", "1")
    with pytest.raises(RuntimeError, match="enable_training_determinism"):
        with td.deterministic_backward():
            pass


def test_off_it_does_nothing():
    with td.deterministic_backward():
        assert not torch.are_deterministic_algorithms_enabled()


def test_the_trainer_and_the_layer_major_step_wrap_their_backward():
    from experts4bit_qlora import train
    from experts4bit_qlora.engines import layer_major
    src = inspect.getsource(train.main)
    assert "enable_training_determinism()" in src and "with deterministic_backward():\n" in src
    i = src.index("with deterministic_backward():\n")
    assert "(out.loss / GRAD_ACCUM).backward()" in src[i:i + 120]
    assert src.index("enable_training_determinism()") < src.index("torch.manual_seed(")      # before any torch/CUDA work
    lm = inspect.getsource(layer_major)
    j = lm.index("with deterministic_backward():")
    assert ".backward()" in lm[j:j + 200]


def test_the_docstring_states_the_mode_is_the_knob_plus_an_in_run_self_identity_check():
    doc = " ".join((td.__doc__ or "").split())
    assert "THE DETERMINISTIC MODE IS THIS KNOB PLUS A SELF-IDENTITY CHECK IN THE GATE'S OWN RUN, NEVER THE FLAG ALONE." in doc
    assert "the same run with the fill ON" in doc
