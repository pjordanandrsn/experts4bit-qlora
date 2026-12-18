"""Backward prefetch's piece size (``E4B_BACKWARD_PREFETCH_CHUNK_MB``, engines/offload.py; lane BPC, bench/bpc).

Unset, the prefetch copy is the shipped one, call for call; set, each contiguous home larger than a piece is copied as
consecutive pieces of its flat storage, and the bytes that land are the same. The model tests reuse
tests/test_backward_prefetch.py's tiny Qwen3-MoE and stand-in kernel (CPU: the copy runs inline, so only placement and
bytes are tested here; the copy engine's queue is the lane's to measure).
"""
from __future__ import annotations

import ast
import inspect
import math
import textwrap

import pytest
import torch

from experts4bit_qlora.engines import offload
from experts4bit_qlora.engines.offload import (BPF_CHUNK_ENV, BPF_CHUNK_STATS, BPF_ENV, _copy_in_pieces,
                                               _ExpertOffload, backward_prefetch_chunk_bytes, offload_handles)
from test_backward_prefetch import _env, _load, _same_bytes, _step, ckpt  # noqa: F401  (fixtures: autouse env, model)


@pytest.fixture(autouse=True)
def _chunk_env(monkeypatch):
    monkeypatch.delenv(BPF_CHUNK_ENV, raising=False)
    for k in BPF_CHUNK_STATS:
        BPF_CHUNK_STATS[k] = 0
    yield
    for k in BPF_CHUNK_STATS:
        BPF_CHUNK_STATS[k] = 0


# --------------------------------------------------------------------------- the knob

@pytest.mark.parametrize("value,want", [(None, 0), ("", 0), ("0", 0), ("16", 16 << 20), (" 8 ", 8 << 20),
                                        ("-4", 0), ("1.5", 0), ("16MB", 0), ("abc", 0), ("+16", 0)])
def test_only_a_positive_whole_number_of_mib_sets_a_piece_size(monkeypatch, value, want):
    if value is None:
        monkeypatch.delenv(BPF_CHUNK_ENV, raising=False)
    else:
        monkeypatch.setenv(BPF_CHUNK_ENV, value)
    assert backward_prefetch_chunk_bytes() == want


# --------------------------------------------------------------------------- the pieces

def _shapes():
    return [((7, 13), torch.uint8), ((5, 33), torch.float32), ((1000,), torch.bfloat16), ((3, 4, 5), torch.int32)]


def _covers_exactly(copy_fn, chunk_bytes):
    """True iff ``copy_fn`` leaves every destination equal to its source, byte for byte, for every shape."""
    for shape, dt in _shapes():
        src = (torch.arange(math.prod(shape)) % 251).to(dt).reshape(shape)
        dst = torch.full_like(src, 77)
        copy_fn(dst, src, chunk_bytes)
        if not torch.equal(dst.view(torch.uint8) if dt != torch.bfloat16 else dst.view(torch.int16),
                           src.view(torch.uint8) if dt != torch.bfloat16 else src.view(torch.int16)):
            return False
    return True


@pytest.mark.parametrize("chunk_bytes", [1, 3, 64, 100, 4096])
def test_the_pieces_cover_the_tensor_exactly(chunk_bytes):
    assert _covers_exactly(_copy_in_pieces, chunk_bytes)


def test_the_piece_count_is_the_ceiling_and_the_last_piece_is_partial():
    src = torch.arange(1000, dtype=torch.float32)            # 4000 B
    dst = torch.zeros_like(src)
    calls = []
    real = torch.Tensor.copy_

    def spy(self, other, non_blocking=False):
        calls.append((other.numel(), non_blocking))
        return real(self, other, non_blocking=non_blocking)

    torch.Tensor.copy_ = spy
    try:
        _copy_in_pieces(dst, src, 1024)                      # 256 elements a piece
    finally:
        torch.Tensor.copy_ = real
    assert [n for n, _ in calls] == [256, 256, 256, 232] and all(nb for _, nb in calls)
    assert BPF_CHUNK_STATS == {"chunked": 1, "pieces": 4}
    assert torch.equal(dst, src)


@pytest.mark.parametrize("case", ["small", "noncontiguous", "size_mismatch"])
def test_whole_copy_where_pieces_do_not_apply(case):
    if case == "small":
        src, dst = torch.arange(10, dtype=torch.float32), torch.zeros(10)
    elif case == "noncontiguous":
        src, dst = torch.arange(200, dtype=torch.float32).reshape(10, 20).t(), torch.zeros(20, 10)
    else:
        src, dst = torch.arange(200, dtype=torch.float32), torch.zeros(200, dtype=torch.float64)
    _copy_in_pieces(dst, src, 64 if case == "small" else 16)    # small: 40 B, no larger than one 64 B piece
    assert torch.equal(dst, src.to(dst.dtype)) and BPF_CHUNK_STATS == {"chunked": 0, "pieces": 0}


def test_a_mutant_that_drops_the_last_element_is_caught():
    def mutant(dst, src, chunk_bytes):                       # the range stops one piece short: the tail is never copied
        step = max(1, chunk_bytes // src.element_size())
        d, s = dst.view(-1), src.view(-1)
        for i in range(0, s.numel() - step, step):
            d[i:i + step].copy_(s[i:i + step])

    assert _covers_exactly(_copy_in_pieces, 64)
    assert not _covers_exactly(mutant, 64)


# --------------------------------------------------------------------------- where the pieces sit in the prefetch

def _body(fn):
    return ast.parse(textwrap.dedent(inspect.getsource(fn)))


def test_the_event_and_the_timing_end_follow_the_last_piece():
    """The copy's event is recorded after ``_bpf_copy`` returns (so after every piece it issued), and the stats' end event
    after the copy loop: both in source order, as shipped."""
    issue = inspect.getsource(_ExpertOffload._bpf_issue)
    assert issue.index("nxt._bpf_copy(stream)") < issue.index("evt.record(stream)")
    copy = inspect.getsource(_ExpertOffload._bpf_copy)
    loop, end = copy.index("for k, h in src.items():"), copy.index("end.record(stream)")
    assert loop < copy.index("_copy_in_pieces(dst[k], h, chunk)") < end
    assert loop < copy.index("dst[k].copy_(h, non_blocking=True)") < end
    assert any(isinstance(n, ast.For) for n in ast.walk(_body(_ExpertOffload._bpf_copy)))


# --------------------------------------------------------------------------- the model

def test_unset_never_reaches_the_pieces(ckpt, monkeypatch):     # noqa: F811
    seen = []
    monkeypatch.setattr(offload, "_copy_in_pieces", lambda *a: seen.append(a))
    model = _load(ckpt)
    monkeypatch.setenv(BPF_ENV, "1")
    _step(model, "layer_major")
    _step(model, "layer_major")
    assert seen == [] and BPF_CHUNK_STATS == {"chunked": 0, "pieces": 0}


@pytest.mark.parametrize("piece_bytes", [512, 4096])
def test_pieces_land_the_same_bytes_as_one_copy_and_as_flag_off(ckpt, monkeypatch, piece_bytes):   # noqa: F811
    model = _load(ckpt)
    hs = offload_handles(model)
    monkeypatch.setenv(BPF_ENV, "1")
    _step(model, "layer_major")                                  # learns the links
    monkeypatch.setenv(BPF_ENV, "0")
    off = _step(model, "layer_major")
    monkeypatch.setenv(BPF_ENV, "1")
    one = _step(model, "layer_major")
    assert BPF_CHUNK_STATS["pieces"] == 0
    monkeypatch.setattr(offload, "backward_prefetch_chunk_bytes", lambda: piece_bytes)
    offload.reset_backward_prefetch_stats()
    pieced = _step(model, "layer_major")
    assert offload.BPF_STATS["issued"] == offload.BPF_STATS["consumed"] == len(hs) - 1
    assert BPF_CHUNK_STATS["chunked"] > 0 and BPF_CHUNK_STATS["pieces"] > BPF_CHUNK_STATS["chunked"]
    _same_bytes(pieced, one)
    _same_bytes(pieced, off)
