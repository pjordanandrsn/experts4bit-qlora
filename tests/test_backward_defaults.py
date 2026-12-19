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



@pytest.mark.parametrize("value,on", [(None, True), ("", True), ("  ", True), ("1", True), ("0", False),
                                      ("true", False), (" 2", False)])
def test_unset_is_on_inside_the_default_scope_and_a_set_value_wins(monkeypatch, value, on):
    if value is None:
        monkeypatch.delenv(BPF_ENV, raising=False)
    else:
        monkeypatch.setenv(BPF_ENV, value)
    with offload.backward_prefetch_default_scope():
        assert offload.backward_prefetch_requested() is on
        with offload.backward_prefetch_default_scope():       # nested steps
            assert offload.backward_prefetch_requested() is on
        assert offload.backward_prefetch_requested() is on
    assert offload.backward_prefetch_requested() is (value is not None and value.strip() == "1")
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
    with pytest.warns(RuntimeWarning, match="on by default.*GNF4_HOST_REUSE"):
        layer_major_step(model, _batches(), WEIGHTS)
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
