# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
# ruff: noqa: F811  -- pytest fixtures imported from tests/test_backward_index_cache.py are used as arguments
"""The default since lanes BIX (#2303) and BXS (#2307): with ``E4B_BACKWARD_PREFETCH`` and ``E4B_BACKWARD_INDEX_CACHE``
unset, ``layer_major_step`` runs with backward prefetch and the backward index cache; ``0`` is the old path, call for
call; ``1`` is what it was. Kept apart from tests/test_backward_prefetch.py and tests/test_backward_index_cache.py,
whose collected counts are registered premises of lanes BPF and BIX.
"""
import sys
import types
import warnings

import pytest

from experts4bit_qlora.engines import index_cache, offload
from experts4bit_qlora.engines.layer_major import layer_major_step
from experts4bit_qlora.engines.offload import BPF_ENV

# the index cache tests' model, stand-ins and fixtures (their autouse _env sets both flags to 0)
from test_backward_index_cache import (  # noqa: F401
    ENV, GROUPS, M, N_LAYERS, WEIGHTS, _assert_grads, _batches, _env, _load, _step, ckpt, fake, ng)



@pytest.mark.parametrize("value,on", [(None, True), ("", True), ("  ", True), ("1", True), ("true", True), ("0", False),
                                      ("off", False), (" 2", True)])
def test_unset_is_on_inside_the_default_scope_and_a_set_value_wins(monkeypatch, value, on):
    """Inside the scope: the default and set-on are on, set-off is off; an unrecognised value reads as the default."""
    if value is None:
        monkeypatch.delenv(BPF_ENV, raising=False)
    else:
        monkeypatch.setenv(BPF_ENV, value)
    explicit_on = value is not None and value.strip().lower() in offload.FLAG_ON
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # " 2" warns once: an unrecognised value
        with offload.backward_prefetch_default_scope():
            assert offload.backward_prefetch_requested() is on
            with offload.backward_prefetch_default_scope():   # nested steps
                assert offload.backward_prefetch_requested() is on
            assert offload.backward_prefetch_requested() is on
        assert offload.backward_prefetch_requested() is explicit_on
    assert offload._BPF_DEFAULT_SCOPE["depth"] == 0


def test_the_default_scope_closes_on_a_raise(monkeypatch):
    monkeypatch.delenv(BPF_ENV, raising=False)
    with pytest.raises(ZeroDivisionError):
        with offload.backward_prefetch_default_scope():
            1 / 0
    assert offload._BPF_DEFAULT_SCOPE["depth"] == 0 and not offload.backward_prefetch_requested()


# --------------------------------------------------------------------------- #
# the default (lanes BIX #2303 and BXS #2307): unset is on in layer_major_step
# --------------------------------------------------------------------------- #

@GROUPS
def test_unset_flags_are_both_flags_on_and_zero_is_the_old_path(ckpt, monkeypatch, fake, group):
    """Unset: the step runs as with both flags at 1 (backward prefetch staged, the backward's indices reused); both at 0:
    the path as it was. The same losses and gradients either way."""
    ng = fake
    model = _load(ckpt)
    for _ in range(2):                                   # guards, then BPF's learning backward, every arm alike
        _step(model, group)
    off = _step(model, group)                            # the fixture's 0s
    assert off[2][1] > 0
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setenv(BPF_ENV, "1")
    _step(model, group)                                  # BPF learns its links
    explicit = _step(model, group)
    monkeypatch.delenv(ENV)
    monkeypatch.delenv(BPF_ENV)
    bpf_before = dict(offload.BPF_STATS)
    index_cache.reset_index_cache_stats()
    default = _step(model, group)
    assert default[2] == explicit[2] and default[2][1] == 0           # no backward index upload, as with 1
    assert index_cache.STATS["steps"] == 1 and index_cache.STATS["capacity"] == index_cache.capacity(N_LAYERS, M, group)
    assert offload.BPF_STATS["issued"] > bpf_before["issued"]          # backward prefetch ran
    assert not offload.backward_prefetch_requested()                   # and only inside the step
    _assert_grads(default, off, "cpu")
    _assert_grads(default, explicit, "cpu")
    monkeypatch.setenv(ENV, "0")
    monkeypatch.setenv(BPF_ENV, "0")
    index_cache.reset_index_cache_stats()
    bpf_before = dict(offload.BPF_STATS)
    zero = _step(model, group)
    assert zero[2][1] > 0 and index_cache.STATS["steps"] == 0 and offload.BPF_STATS == bpf_before
    assert ng._UPLOAD_MEMO_SIZE == 8


def test_unset_with_the_memo_off_warns_once_and_runs_without_it(ckpt, monkeypatch, fake):
    ng = fake
    model = _load(ckpt)
    monkeypatch.delenv(ENV)
    monkeypatch.setenv("GNF4_HOST_REUSE", "0")
    with pytest.warns(RuntimeWarning, match="on by default.*GNF4_HOST_REUSE") as rec:
        layer_major_step(model, _batches(), WEIGHTS)
    msg = str(rec[0].message)
    assert not msg.startswith(f"{ENV}=1") and "Backward prefetch is not affected" in msg and "for this process" not in msg
    assert index_cache.STATS["steps"] == 0 and ng._UPLOAD_MEMO_SIZE == 8
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)          # not repeated every step
        layer_major_step(model, _batches(), WEIGHTS)
    assert index_cache.STATS["steps"] == 0


@pytest.mark.parametrize("what", ["absent", "no-memo"])
def test_unset_without_grouped_nf4_gemms_memo_is_off_not_an_error(monkeypatch, what):
    monkeypatch.delenv(ENV)
    monkeypatch.setitem(sys.modules, "nf4_grouped", None if what == "absent" else types.ModuleType("nf4_grouped"))
    with pytest.warns(RuntimeWarning, match="on by default"):
        with index_cache.step_scope(4, 4, 1) as n:
            assert n is None and index_cache.HELD["ng"] is None
    monkeypatch.setenv(ENV, "1")                          # explicit: still refused
    with pytest.raises(index_cache.IndexCacheUnavailableError):
        with index_cache.step_scope(4, 4, 1):
            pass
    monkeypatch.setenv(ENV, "0")                          # off: nothing is imported or checked
    with index_cache.step_scope(4, 4, 1) as n:
        assert n is None


def test_the_step_scope_holds_the_memo_only_for_the_step(monkeypatch, ng):
    monkeypatch.delenv(ENV)
    with index_cache.step_scope(4, 4, 1) as n:
        cap = index_cache.capacity(4, 4, 1)
        assert n == cap and ng._UPLOAD_MEMO_SIZE == cap and index_cache.HELD["ng"] is ng
    assert ng._UPLOAD_MEMO_SIZE == 8 and index_cache.HELD["ng"] is None


# --------------------------------------------------------------------------- #
# a resident step keeps the old path at the default
# --------------------------------------------------------------------------- #

def _load_resident(path):
    from quant_guard import load_or_skip

    import torch
    from experts4bit_qlora.engines import fast
    from experts4bit_qlora.engines.offload import offload_handles

    torch.manual_seed(0)
    model, _ = load_or_skip(path, "cpu", torch.float32, r=4, alpha=8, offload=False, quant_type="nf4")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    assert fast.enable_fast_train(model, dgrad=True) == N_LAYERS
    assert not offload_handles(model)
    return model


def test_a_resident_step_at_the_default_is_the_old_path(ckpt, monkeypatch, fake):
    from experts4bit_qlora.engines import layer_major

    ng = fake

    model = _load_resident(ckpt)
    monkeypatch.delenv(ENV)
    monkeypatch.delenv(BPF_ENV)

    def boom(*a, **k):
        raise AssertionError("a resident step reached the default's path")

    monkeypatch.setattr(index_cache, "capacity", boom)
    monkeypatch.setattr(index_cache, "held", boom)
    monkeypatch.setattr(layer_major, "backward_prefetch_default_scope", boom)
    index_cache.reset_index_cache_stats()
    for g in (1, M):
        layer_major_step(model, _batches(), WEIGHTS, moe_group=g)
    assert index_cache.STATS == {"steps": 0, "capacity": 0, "trimmed": 0, "dgrad_tiles": 0}
    assert ng._UPLOAD_MEMO_SIZE == 8 and index_cache.HELD["ng"] is None


# --------------------------------------------------------------------------- #
# the values each flag reads (the repo's convention for default-on flags)
# --------------------------------------------------------------------------- #

FLAGS = pytest.mark.parametrize("env", [BPF_ENV, ENV])


@FLAGS
@pytest.mark.parametrize("value", ["0", "false", "OFF", " No ", "1", "true", "On", " YES "])
def test_the_recognised_values(monkeypatch, env, value):
    monkeypatch.setenv(env, value)
    want = "off" if value.strip().lower() in ("0", "false", "off", "no") else "on"
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert offload.flag_state(env) == want
    if env == ENV:
        assert index_cache.mode() == {"on": "explicit", "off": "off"}[want]
    else:
        with offload.backward_prefetch_default_scope():
            assert offload.backward_prefetch_requested() is (want == "on")
        assert offload.backward_prefetch_requested() is (want == "on")


@FLAGS
@pytest.mark.parametrize("value", [None, "", "   "])
def test_unset_or_empty_is_the_default(monkeypatch, env, value):
    if value is None:
        monkeypatch.delenv(env, raising=False)
    else:
        monkeypatch.setenv(env, value)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert offload.flag_state(env) == "default"


@FLAGS
def test_an_unrecognised_value_warns_once_and_reads_as_the_default(monkeypatch, env):
    monkeypatch.setattr(offload, "_FLAG_WARNED", set())
    monkeypatch.setenv(env, "maybe")
    with pytest.warns(RuntimeWarning, match=f"{env}='maybe'.*default"):
        assert offload.flag_state(env) == "default"
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)               # once per value
        assert offload.flag_state(env) == "default"
    if env == ENV:
        assert index_cache.mode() == "default"
    else:
        assert not offload.backward_prefetch_requested()
        with offload.backward_prefetch_default_scope():
            assert offload.backward_prefetch_requested()
