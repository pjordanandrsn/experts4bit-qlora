"""Backward prefetch's piece size (``E4B_BACKWARD_PREFETCH_CHUNK_MB``, engines/offload.py; lane BPC, bench/bpc).

Unset, the prefetch copy is the shipped one, call for call; set, each contiguous home larger than a piece is copied as
consecutive pieces of its flat storage, and the bytes that land are the same. The model tests reuse
tests/test_backward_prefetch.py's tiny Qwen3-MoE and stand-in kernel, on the CPU (the copy runs inline) and on CUDA (the
pieces run on the side stream, and the stream-order race test runs with the knob set); the copy engine's queue is the
lane's to measure.
"""
from __future__ import annotations

import contextlib
import inspect
import math

import pytest
import torch

from experts4bit_qlora.engines import offload
from experts4bit_qlora.engines.offload import (BPF_CHUNK_ENV, BPF_CHUNK_STATS, BPF_ENV, _copy_in_pieces,
                                               _ExpertOffload, backward_prefetch_chunk_bytes, offload_handles)
from test_backward_prefetch import (CASE_IDS, CASES, DEVICES, HOLD, N_LAYERS, SIDE_SLEEP,  # noqa: F401
                                     _assert_grads, _backwards, _env, _load, _poisoned_destinations, _step, ckpt)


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
                                        ("-4", 0), ("1.5", 0), ("16MB", 0), ("abc", 0), ("+16", 0),
                                        ("\u00b2", 0), ("\u0661\u0666", 0)])
def test_only_a_positive_whole_number_of_mib_sets_a_piece_size(monkeypatch, value, want):
    """ASCII digits only: ``"²"`` passes ``str.isdigit`` but ``int`` raises on it, and ``"١٦"`` would parse as 16."""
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
        issued = _copy_in_pieces(dst, src, 1024)             # 256 elements a piece
    finally:
        torch.Tensor.copy_ = real
    assert [n for n, _ in calls] == [256, 256, 256, 232] and all(nb for _, nb in calls) and issued == 4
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
    issued = _copy_in_pieces(dst, src, 64 if case == "small" else 16)   # small: 40 B, no larger than one 64 B piece
    assert torch.equal(dst, src.to(dst.dtype)) and BPF_CHUNK_STATS == {"chunked": 0, "pieces": 0} and issued == 1


def test_the_stats_reset_with_backward_prefetch_s():
    _copy_in_pieces(torch.zeros(100), torch.ones(100), 64)
    assert BPF_CHUNK_STATS["pieces"] == 7
    offload.reset_backward_prefetch_stats()
    assert BPF_CHUNK_STATS == {"chunked": 0, "pieces": 0}


def _mutated(old, new):
    """The shipped ``_copy_in_pieces`` with ``old`` replaced by ``new`` in its source (exactly one occurrence), compiled
    in the offload module's namespace."""
    src = inspect.getsource(offload._copy_in_pieces)
    assert src.count(old) == 1, old
    ns = dict(vars(offload))
    exec(compile(src.replace(old, new), "<mutant>", "exec"), ns)
    return ns["_copy_in_pieces"]


@pytest.mark.parametrize("old,new", [("range(0, n, step)", "range(0, n - step, step)"),     # stops one piece short
                                     ("range(0, n, step)", "range(step, n, step)"),         # skips the first piece
                                     ("d[i:i + step]", "d[i:i + step - 1]")])               # a piece one short
def test_a_mutation_of_the_shipped_function_is_caught(old, new):
    assert _covers_exactly(_copy_in_pieces, 64)
    with pytest.raises((AssertionError, RuntimeError)):
        assert _covers_exactly(_mutated(old, new), 64)


# --------------------------------------------------------------------------- where the pieces sit in the prefetch

class _FakeEvent:
    def __init__(self, log, **kw):
        self.log = log

    def record(self, stream=None):
        self.log.append(("event", stream))


def test_the_copy_events_follow_the_last_piece_and_the_stats_count_the_pieces(ckpt, monkeypatch):   # noqa: F811
    """Behavioural, on the CPU with a stand-in stream: one prefetch issued through ``_bpf_issue`` with 512 B pieces. In
    the order the calls happen: the side stream's wait on the compute stream, the stats' start event, every copy, the
    stats' end event, then the copy's ready event (what the compute stream waits on). The stats record the copies that
    were issued (the pieces), not the shipped per-home count."""
    model = _load(ckpt)
    hs = offload_handles(model)
    log = []
    real_copy = torch.Tensor.copy_

    def spy(self, other, non_blocking=False):
        log.append(("copy", other.numel()))
        return real_copy(self, other, non_blocking=non_blocking)

    class _Stream:
        def wait_stream(self, s):
            log.append(("wait", s))

    class _Stats:
        def record_copy(self, start, end, nbytes, ncopies, policy):
            log.append(("record_copy", ncopies, policy))

    stream = _Stream()
    monkeypatch.setattr(offload, "_bpf_copy_stream", lambda dev: stream)
    monkeypatch.setattr(offload, "_stats_enabled", lambda: True)
    monkeypatch.setattr(offload, "_stats", lambda: _Stats())
    monkeypatch.setattr(offload, "backward_prefetch_chunk_bytes", lambda: 512)
    monkeypatch.setattr(torch.cuda, "Event", lambda **kw: _FakeEvent(log))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: "compute")
    cur, nxt = hs[0], hs[1]
    assert not nxt.staged and not nxt._bpf_pending
    cur._bpf_next = nxt
    monkeypatch.setattr(torch.Tensor, "copy_", spy)
    try:
        cur._bpf_issue()
    finally:
        monkeypatch.setattr(torch.Tensor, "copy_", real_copy)
        type(nxt)._staged_now.discard(nxt)
    assert offload.BPF_STATS["issued"] == 1, "the prefetch was not issued"
    kinds = [x[0] for x in log]
    copies = [i for i, k in enumerate(kinds) if k == "copy"]
    events = [i for i, k in enumerate(kinds) if k == "event"]
    rec = [x for x in log if x[0] == "record_copy"]
    assert kinds[0] == "wait" and log[0][1] == "compute"
    assert len(events) == 3 and all(log[i][1] is stream for i in events)
    assert events[0] < copies[0] and copies[-1] < events[1] < kinds.index("record_copy") < events[2]
    assert rec == [("record_copy", len(copies), "prefetch")]
    assert len(copies) == BPF_CHUNK_STATS["pieces"] + (len(nxt._bpf_dst) - BPF_CHUNK_STATS["chunked"])
    assert len(copies) > len(nxt._bpf_dst) and nxt.ready_event is not None


# --------------------------------------------------------------------------- the model

def test_unset_never_reaches_the_pieces(ckpt, monkeypatch):     # noqa: F811
    seen = []
    monkeypatch.setattr(offload, "_copy_in_pieces", lambda *a: seen.append(a))
    model = _load(ckpt)
    monkeypatch.setenv(BPF_ENV, "1")
    _step(model, "layer_major")
    _step(model, "layer_major")
    assert seen == [] and BPF_CHUNK_STATS == {"chunked": 0, "pieces": 0}


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("piece_bytes", [512, 4096])
def test_pieces_land_the_same_bytes_as_one_copy_and_as_flag_off(ckpt, monkeypatch, piece_bytes, dev):   # noqa: F811
    model = _load(ckpt, device=dev)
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
    _assert_grads(pieced, one, dev)
    _assert_grads(pieced, off, dev)


def _gated_side_pieces(monkeypatch, piece_bytes):
    """tests/test_backward_prefetch.py's ``_gated_side`` with the copy made in pieces through the shipped
    ``_copy_in_pieces``: each prefetch's copy starts only once the host stages its layer, after a sleep on the side
    stream, so the compute stream reaches the layer before any piece lands. Returns the count of gated copies."""
    gated = {"copies": 0}
    pending = {}
    real_copy, real_consume = _ExpertOffload._bpf_copy, _ExpertOffload._consume_ready_event

    def deferred(self, stream):
        if stream is None:
            return real_copy(self, stream)
        src = dict(self._arena_cpu) if self._arena_layout is not None else {
            n: self.home[n] for n in self._param_names + self._buffer_names}
        dst = {k: torch.empty_like(h, device=self.device) for k, h in src.items()}
        pending[id(self)] = (stream, src, dst)
        return dst

    def consume(self):
        job = pending.pop(id(self), None)
        if job is not None:
            stream, src, dst = job
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                torch.cuda._sleep(SIDE_SLEEP)
                for k, h in src.items():
                    offload._copy_in_pieces(dst[k], h, piece_bytes)
            ev = torch.cuda.Event(enable_timing=True)
            ev.record(stream)
            self.ready_event = ev
            gated["copies"] += 1
        return real_consume(self)

    monkeypatch.setattr(_ExpertOffload, "_bpf_copy", deferred)
    monkeypatch.setattr(_ExpertOffload, "_consume_ready_event", consume)
    return gated


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA: the side stream is a CUDA construct")
@pytest.mark.parametrize("held", ["side", "compute"])
@pytest.mark.parametrize("loop,group", CASES, ids=CASE_IDS)
def test_the_stream_order_keeps_the_bytes_with_pieces(ckpt, monkeypatch, loop, group, held):   # noqa: F811
    """tests/test_backward_prefetch.py's stream-order race test with 512 B pieces: destinations poisoned, ``side`` gates
    every pieced copy behind the host's stage, ``compute`` holds the compute stream so the next prefetch's pieces are
    issued into memory still being read (through the shipped ``_bpf_copy``). The bytes are checked in every case."""
    piece = 512
    monkeypatch.setenv("E4B_OFFLOAD_STATS", "1")
    model = _load(ckpt, device="cuda")
    _step(model, loop, group)
    monkeypatch.setenv(BPF_ENV, "1")
    _step(model, loop, group)
    monkeypatch.setenv(BPF_ENV, "0")
    off = _step(model, loop, group)
    _poisoned_destinations(monkeypatch)
    monkeypatch.setattr(offload, "backward_prefetch_chunk_bytes", lambda: piece)
    gated = None
    if held == "side":
        gated = _gated_side_pieces(monkeypatch, piece)
    else:
        HOLD["compute_cycles"] = SIDE_SLEEP // 4
    monkeypatch.setenv(BPF_ENV, "1")
    offload.reset_backward_prefetch_stats()
    offload.reset_offload_stats()
    on = _step(model, loop, group)
    nb = _backwards(loop)
    _assert_grads(on, off, "cuda")
    assert offload.BPF_STATS["consumed"] == nb * (N_LAYERS - 1) and offload.BPF_STATS["unused"] == 0
    assert BPF_CHUNK_STATS["pieces"] > BPF_CHUNK_STATS["chunked"] > 0
    rep = offload.offload_stats_report()
    if held == "side":
        assert gated["copies"] == nb * (N_LAYERS - 1)
        assert rep["stall_ms"] > 0
    else:
        assert rep["by_policy"]["prefetch"]["stages"] == nb * (N_LAYERS - 1)
