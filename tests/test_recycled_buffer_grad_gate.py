"""Offloaded NF4 training against a RECYCLED device buffer: the gradient must not move (CPU, bitsandbytes).

bitsandbytes #2034 (fix proposed in #2035, open at the time of writing): ``MatMul4Bit`` keeps the packed weight and its
``QuantState`` as plain ``ctx`` attributes. Under ``checkpoint(use_reentrant=False)`` the backward runs on the nodes
of the FIRST forward, so those attributes are the objects that forward saw. A streaming runtime that reuses a small
ring of device buffers has overwritten them by then, and the backward reads another layer's weight or statistics.
The forward and the loss stay exact; only the gradient is wrong.

This package has two backward paths that read frozen NF4 storage, and both are held to that scenario here:

* dense offload (``engines/dense_offload.py``): ``_LateBoundMatMul4Bit`` keeps the MODULE and the module's
  ``QuantState`` object. Backward reads ``mod.weight`` as bound then, and the statistics through that object.
* expert offload (``engines/offload.py`` with the ``Experts4bit`` the package exports): the closure
  ``_FrozenLinearRecomputeBackward`` keeps holds the packed ``Parameter`` (staging rebinds its ``.data``) and the
  absmax buffer's NAME, read from the module when the backward calls it. It used to hold the absmax TENSOR the
  forward read: staging replaces a buffer, so that tensor was the forward's, read stale against the ring and kept
  alive from every layer's forward to its backward. Only a base an offload handle has marked binds by name; any
  other module keeps its forward's tensors, as ``torch.func.functional_call`` requires (tested below).

Neither engine hands a staged buffer to another layer today. Dense offload copies into a new tensor at every stage.
Expert offload binds ``home.to(device)``: a new tensor on a card, and on the home's own device with pinning off (this
file's case) the home tensor itself, which no other layer's stage writes. So the ring is this file's: ``_RingDense``
and ``_RingExpert`` call the
engine's own staging and then move what it staged into one of ``SLOTS`` buffers per tensor, fewer than ``LAYERS``,
overwritten in place. Everything that produces the gradient is the engine's: the hooks, the residency policy, the
bind and evict, the autograd Functions, and the checkpoint (PyTorch's non-reentrant one, the reentrant one
``ckpt_offload`` installs, and none for the dense path, whose backward pre-hook re-stages).

The packed weight and the quantization statistics go through the ring separately and together, with and without
bitsandbytes' nested statistics (``compress_statistics``: uint8 absmax, ``offset``, ``state2.absmax``,
``state2.code``). Dense offload does not stream a ``QuantState`` at all (it stays on the device), so the dense
"stats" arms model a runtime that would: the ring's buffers are bound on the module's own ``QuantState`` objects at
each stage, the way a stage rebinds ``Parameter.data``. The expert path has no nested arm: ``enable_expert_offload``
refuses a double-quantized expert absmax by name (``tests/test_absmax_dq.py``).

What the dense "stats" arms do not claim: ``ctx.state`` is the ``QuantState`` OBJECT of the forward. A runtime that
built a new ``QuantState`` per stage, instead of rebinding tensors on the module's, would be read stale. And
``state2.code`` goes through the ring but cannot move a gradient: it is the same 256 values for every layer.

Equality is BITWISE (``torch.equal``), not a tolerance. The ring changes where bytes live, never the bytes, the
operations or their order, and both runs are on the CPU in one process; a stale read of a neighbouring layer's
``offset`` can be small, and a tolerance wide enough for comfort is wide enough to pass it.

A passing arm also asserts its premise (``_assert_the_ring_was_hostile``): buffers were reused and, per step and per
recycled tensor, layers were re-staged for their backward after the buffer their forward of that step had filled took
another layer's bytes. The reentrant arms are exact by structure
(the graph a backward runs is built by the recompute, inside that layer's own staging), so they check the offload,
not the binding.

The expert arms build their bases from ``experts4bit_qlora.Experts4bit``, the class ``__init__`` selects (the vendored
copy today, bitsandbytes' own once a release satisfies the contract), wrapped in ``ExpertsLoRA`` and bare. A selected
class whose closure keeps the forward's absmax fails the "stats" arms and the residency test at the end of this file.
"""
from __future__ import annotations

import warnings

import pytest

from quant_guard import require_quantize

torch = pytest.importorskip("torch")
bnb = pytest.importorskip("bitsandbytes")

from torch import nn  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from experts4bit_qlora import Experts4bit, ExpertsLoRA, enable_expert_offload  # noqa: E402
from experts4bit_qlora.engines import dense_offload as do  # noqa: E402
from experts4bit_qlora.engines.ckpt_offload import reentrant_checkpoint  # noqa: E402
from experts4bit_qlora.engines.offload import _ExpertOffload  # noqa: E402

DEVICE = "cpu"                       # a CPU gate by design: nothing here needs a card, and CI has none
LAYERS, SLOTS = 5, 3                 # five layers through three buffers per tensor
H, INTER = 64, 128                   # each dense projection packs to 4096 bytes
N_EXP, TOP_K, N_TOK = 4, 2, 8

RECYCLE = {"fresh": frozenset(), "packed": frozenset({"packed"}), "stats": frozenset({"stats"}),
           "both": frozenset({"packed", "stats"})}


# ---------------------------------------------------------------------------------------------- the ring --
class _Ring:
    """``SLOTS`` buffers per role, reused in turn and overwritten in place.

    A buffer is handed out again only once the staging that filled it is over (its handle evicted, or staged again
    since): a runtime never overwrites a tensor a staged layer still has bound. A reference an autograd node kept is
    exactly what that rule does not see, so such a reference reads whatever was staged into the buffer afterwards.
    """

    def __init__(self, slots: int = SLOTS):
        self.slots = slots
        self._bufs: dict = {}        # role -> [[buffer, owner, owner's staging generation], ...]
        self._turn: dict = {}
        self._last: dict = {}        # (role, owner) -> the entry that owner's previous staging filled
        self._in_step: dict = {}     # (role, owner) -> the same, for stagings of the CURRENT step only
        self.staged = 0              # tensors that went through the ring
        self.recycled = 0            # of those, into a buffer an earlier staging had filled
        self.overwritten: list = []  # per step: role -> layers re-staged after their forward's buffer was overwritten

    def begin_step(self) -> None:
        """A training step starts. No autograd graph spans two steps, so a buffer overwritten across the boundary
        proves nothing; the count below is of a step's own forward-time buffers only. A layer still staged from the
        step before (the train-prefetch schedule ends a backward with two) uses that buffer in this step's forward
        without a new staging, so its buffer carries over; every other layer's is whatever this step stages."""
        self._in_step = {key: e for key, e in self._last.items()
                         if e[1] is key[1] and e[1].staged and e[1]._ring_gen == e[2]}
        self.overwritten.append({})

    def put(self, role: str, src, owner):
        """A ring buffer holding ``src``'s bytes, owned by ``owner``'s current staging.

        A layer is not handed the buffer its own previous staging filled while another is free. Plain rotation can
        land every backward re-stage in the buffer that layer's forward used (two buffers under the train-prefetch
        schedule do exactly that), and a stale reference then reads the right bytes by coincidence."""
        bufs = self._bufs.setdefault(role, [])
        prev = self._last.get((role, owner))
        earlier = self._in_step.get((role, owner))        # this layer's staging earlier in this step: its forward's
        foreign = earlier is not None and earlier[1] is not owner     # read BEFORE this staging takes a buffer
        self.staged += 1
        if len(bufs) < self.slots:
            entry = [torch.empty_like(src), owner, owner._ring_gen]
            bufs.append(entry)
        else:
            free = []
            for _ in range(self.slots):
                turn = self._turn.get(role, 0)
                self._turn[role] = turn + 1
                cand = bufs[turn % self.slots]
                if not (cand[1].staged and cand[1]._ring_gen == cand[2]):
                    free.append(cand)
            if not free:
                raise AssertionError(f"ring too small: every {role} buffer is bound to a staged layer")
            entry = next((c for c in free if c is not prev), free[0])
            self.recycled += 1
            entry[1], entry[2] = owner, owner._ring_gen
        entry[0].copy_(src)
        if self.overwritten:
            count = self.overwritten[-1].setdefault(role, set())
            if foreign and entry is not earlier:
                # A reference the forward kept reads another layer's bytes at this backward: its buffer was taken by
                # another layer AND this re-stage went elsewhere. A re-stage that lands back in the forward's own
                # buffer refills it with this layer's bytes, and a stale reader is right again by coincidence.
                count.add(owner)
        self._last[(role, owner)] = self._in_step[(role, owner)] = entry
        return entry[0]

    def buffers(self) -> int:
        return max((len(b) for b in self._bufs.values()), default=0)


def _quant_fields(qs) -> dict:
    """The tensors a 4-bit backward reads from a ``QuantState``: name -> (holder object, attribute)."""
    out = {"absmax": (qs, "absmax")}
    if qs.nested:
        out.update({"offset": (qs, "offset"), "state2.absmax": (qs.state2, "absmax"),
                    "state2.code": (qs.state2, "code")})
    return out


class _RingDense(do._DenseOffload):
    """Dense offload's handle, with what it stages moved into the ring. The copy itself is the parent's."""

    ring: _Ring | None = None
    recycle: frozenset = frozenset()

    def _copy_home_to_device(self, policy: str = "sync") -> None:
        super()._copy_home_to_device(policy)
        self._ring_gen = getattr(self, "_ring_gen", 0) + 1
        ring, recycle = type(self).ring, type(self).recycle
        if "packed" in recycle:
            self._staged_dev = {i: ring.put(f"packed.{i}", t, self) for i, t in self._staged_dev.items()}
        if "stats" in recycle:
            # Dense offload leaves the QuantState on the device. A runtime that streamed it would bind each stage's
            # buffers on the module's own QuantState objects (as a stage rebinds Parameter.data); this does that.
            homes = self.__dict__.setdefault("_stat_homes", {})       # this layer's own statistics, kept off the ring
            for i, (mod, _attr, _is_param, _home) in enumerate(self.slots):
                fields = _quant_fields(mod.weight.quant_state)
                if i not in homes:
                    homes[i] = {k: getattr(obj, attr).clone() for k, (obj, attr) in fields.items()}
                for k, (obj, attr) in fields.items():
                    setattr(obj, attr, ring.put(f"stats.{i}.{k}", homes[i][k], self))


class _RingExpert(_ExpertOffload):
    """Expert offload's handle (the ``handle_cls`` seam), with what it stages moved into the ring."""

    ring: _Ring | None = None
    recycle: frozenset = frozenset()

    def _copy_home_to_device(self, policy: str = "sync") -> None:
        super()._copy_home_to_device(policy)
        self._ring_gen = getattr(self, "_ring_gen", 0) + 1
        ring, recycle, b = type(self).ring, type(self).recycle, self.base
        if "packed" in recycle:
            for n in self._param_names:
                b._parameters[n].data = ring.put(f"packed.{n}", b._parameters[n].data, self)
        if "stats" in recycle:
            for n in self._buffer_names:
                b._buffers[n] = ring.put(f"stats.{n}", b._buffers[n], self)


@pytest.fixture(autouse=True)
def _clean_class_state():
    def clean():
        do._DenseOffload._staged_now.clear()
        do._DenseOffload._resident.clear()
        _ExpertOffload._resident = None
        _ExpertOffload._staged_now.clear()
        for cls in (_RingDense, _RingExpert):
            cls.ring, cls.recycle = None, frozenset()
    clean()
    yield
    clean()


def _checkpointed(layer, x, ckpt: str):
    if ckpt == "nonreentrant":
        return checkpoint(layer, x, use_reentrant=False)
    if ckpt == "reentrant":
        return reentrant_checkpoint(layer, x)          # the function ckpt_offload installs on a decoder layer
    return layer(x)


def _same(ref, got) -> bool:
    return all(torch.equal(a, b) for a, b in zip(ref, got, strict=True))


def _assert_the_ring_was_hostile(ring: _Ring, recycle: frozenset, steps: int) -> None:
    """The premise of a passing arm, without which a stale reader would pass too. In EVERY step and for EVERY recycled
    tensor, at least ``LAYERS - SLOTS`` layers were re-staged for their backward after the buffer their forward of
    that same step had filled took another layer's bytes: a reference kept from that forward reads foreign bytes."""
    if not recycle:
        assert ring.staged == 0
        return
    assert ring.buffers() == SLOTS < LAYERS, (ring.buffers(), SLOTS, LAYERS)
    assert ring.recycled > 0, "the ring never reused a buffer"
    assert len(ring.overwritten) == steps, "begin_step was not called once per step"
    for step, per_role in enumerate(ring.overwritten):
        assert set(per_role) == set(ring._bufs), "a recycled tensor was not staged in this step"
        for role, layers in per_role.items():
            assert len(layers) >= LAYERS - SLOTS, f"step {step}, {role}: {len(layers)} forward buffers overwritten"


# ------------------------------------------------------------------------------------------- dense offload --
def _q4(i: int, o: int, nested: bool, scale: float):
    q = bnb.nn.Linear4bit(i, o, bias=False, compute_dtype=torch.float32, compress_statistics=nested, quant_type="nf4",
                          device=DEVICE)
    q.weight = bnb.nn.Params4bit(torch.randn(o, i) * scale / i ** 0.5, requires_grad=False, compress_statistics=nested,
                                 quant_type="nf4", blocksize=64)
    return q


class _DenseBlock(nn.Module):
    def __init__(self, idx: int, nested: bool):
        super().__init__()
        scale = 1.0 + 0.5 * idx                        # a scale per layer: absmax, offset and state2.absmax all differ
        self.up = _q4(H, INTER, nested, scale)
        self.down = _q4(INTER, H, nested, scale)
        self.norm = nn.Parameter(torch.ones(H) + 0.01 * idx)      # trainable, 1-D: stays resident

    def forward(self, x):
        return x + self.down(torch.relu(self.up(x * self.norm)))


class _DenseToy(nn.Module):
    def __init__(self, nested: bool, ckpt: str):
        super().__init__()
        self.layers = nn.ModuleList(_DenseBlock(i, nested) for i in range(LAYERS))
        self.ckpt = ckpt

    def forward(self, x):
        for layer in self.layers:
            x = _checkpointed(layer, x, self.ckpt)
        return x


def _dense_model(nested: bool, ckpt: str):
    torch.manual_seed(3)
    m = _DenseToy(nested, ckpt).to(DEVICE)             # Params4bit quantizes on the move
    m.train()
    assert all(lay.up.weight.dtype == torch.uint8 and lay.up.weight.quant_state.nested == nested for lay in m.layers)
    return m


def _dense_step(m):
    for p in m.parameters():
        p.grad = None
    x = torch.randn(N_TOK, H, generator=torch.Generator().manual_seed(11)).requires_grad_(True)
    loss = m(x).pow(2).mean()
    loss.backward()
    return [loss.detach(), x.grad.detach().clone()] + [lay.norm.grad.detach().clone() for lay in m.layers]


def _offload_dense(m, recycle: frozenset, train_prefetch: bool, monkeypatch) -> _Ring:
    ring = _RingDense.ring = _Ring()
    _RingDense.recycle = recycle
    monkeypatch.setattr(do, "_DenseOffload", _RingDense)         # enable_dense_offload builds its handles by this name
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        handles = do.enable_dense_offload(m, DEVICE, pin=False, min_bytes=1024, prefetch=False,
                                          train_prefetch=train_prefetch)
    assert len(handles) == LAYERS and all(type(h) is _RingDense and len(h.slots) == 2 for h in handles)
    return ring


#: Names the ONE bitsandbytes version whose missing late-bound route is accepted (see the tripwire test below).
ACCEPT_ENV = "E4B_GRAD_GATE_ACCEPT_BNB"
DENSE_RING_ARMS = 3 * 2 * 3 * 2      # the dense arms with something in the ring: they need the route


def test_the_dense_late_bound_route_is_installed_or_its_absence_is_accepted_by_name():
    """The tripwire for this file's quiet failure mode. ``enable_dense_offload`` installs the late-bound backward only
    while four bitsandbytes sources match their sha256 pins; CI installs bitsandbytes unpinned, so the day a release
    changes one of them the route is off and the dense ring arms have nothing to hold. They skip, and without this
    test the file would stay green with most of it not running.

    So a missing route FAILS here, unless ``E4B_GRAD_GATE_ACCEPT_BNB`` names the installed bitsandbytes version
    exactly: then this test skips, counted and with the reason, as the ring arms do. The pins are not relaxed by
    either path. What still runs without the route: the "fresh" dense arms (stock bitsandbytes through the package's
    own staging must be exact whatever it keeps), the fresh half of the control, and every expert test."""
    import os

    why = do.late_bound_4bit_refusal()
    if why is None:
        return
    accepted, have = os.environ.get(ACCEPT_ENV, ""), bnb.__version__
    if accepted != have:
        pytest.fail(f"the late-bound 4-bit backward is not installed, so {DENSE_RING_ARMS} dense ring arms of this "
                    f"gate do not run: {why}. Re-pin dense_offload._BNB_MIRRORED_SOURCES against the new sources, "
                    f"or accept this version by name with {ACCEPT_ENV}={have} (it is set to {accepted!r}).")
    pytest.skip(f"accepted by {ACCEPT_ENV}={accepted}: no late-bound route ({why}); "
                f"{DENSE_RING_ARMS} dense ring arms skip")


@pytest.mark.parametrize("train_prefetch", [False, True], ids=["sync", "train_prefetch"])
@pytest.mark.parametrize("ckpt", ["nonreentrant", "reentrant", "none"])
@pytest.mark.parametrize("nested", [False, True], ids=["absmax", "nested"])
@pytest.mark.parametrize("recycle", list(RECYCLE), ids=list(RECYCLE))
def test_dense_offload_gradient_is_bitwise_the_resident_one_through_a_recycled_ring(
        recycle, nested, ckpt, train_prefetch, monkeypatch):
    routed = do.late_bound_4bit_refusal() is None
    if not routed and RECYCLE[recycle]:
        pytest.skip("no late-bound route here (the tripwire test in this file fails or names the acceptance): what "
                    "stock bitsandbytes keeps for its backward is not known, so a ring arm cannot be judged")
    ref = _dense_step(_dense_model(nested, ckpt))
    assert ref[1].abs().max() > 0 and all(g.abs().max() > 0 for g in ref[2:])
    m = _dense_model(nested, ckpt)
    ring = _offload_dense(m, RECYCLE[recycle], train_prefetch, monkeypatch)
    late = [bool(getattr(p, "_dense_offload_late_bound", False)) for lay in m.layers for p in (lay.up, lay.down)]
    assert late == [routed] * (2 * LAYERS), "the route is on some projections and off others"
    for step in range(2):                             # twice: the second step starts from a ring that is already full
        ring.begin_step()
        assert _same(ref, _dense_step(m)), step
    _assert_the_ring_was_hostile(ring, RECYCLE[recycle], steps=2)


def test_the_ring_gives_a_backward_that_kept_the_forwards_weight_a_wrong_gradient(monkeypatch):
    """The control that shows the ring bites. With the late-bound route off, bitsandbytes' own ``MatMul4Bit`` (the
    0.50.2 sources ``_BNB_MIRRORED_SOURCES`` pins) keeps the forward's packed weight on ``ctx``: against the ring that
    is #2034, a healthy loss and a wrong gradient. Through this package's own staging the same stock path is exact (it
    only frees nothing), which is why the route exists for memory and the ring is what exposes the read.

    The exact half runs on any bitsandbytes. The wrong-gradient half is a statement about the pinned sources, so it
    runs only while they match (otherwise what stock keeps is not known; the tripwire test above reports that)."""
    pinned = not do._bnb_mirror_mismatches()
    ref = _dense_step(_dense_model(True, "nonreentrant"))
    for recycle, exact in (("fresh", True), ("packed", False)):
        if not exact and not pinned:
            continue
        _RingDense._staged_now.clear()
        _RingDense._resident.clear()
        m = _dense_model(True, "nonreentrant")
        with monkeypatch.context() as mp:
            mp.setattr(do, "_install_late_bound_backward", lambda handles: 0)
            _offload_dense(m, RECYCLE[recycle], False, mp)
        assert not any(getattr(lay.up, "_dense_offload_late_bound", False) for lay in m.layers)
        got = _dense_step(m)
        assert torch.equal(ref[0], got[0]), "the forward must stay exact: only a backward reads the recycled buffer"
        assert torch.equal(ref[1], got[1]) is exact, recycle


# ------------------------------------------------------------------------------------------ expert offload --
class _ExpertBlock(nn.Module):
    """``wrap="lora"``: the base under an ``ExpertsLoRA`` (the reference training loop). ``wrap="bare"``: the base's
    own forward, which is also how the gpt-oss and DeepSeek-V4 stacks reach ``_project``."""

    def __init__(self, idx: int, wrap: str):
        super().__init__()
        scale = 1.0 + 0.5 * idx
        base = Experts4bit.from_float(torch.randn(N_EXP, 2 * INTER, H) * scale / H ** 0.5,
                                      torch.randn(N_EXP, H, INTER) * scale / INTER ** 0.5,
                                      quant_type="nf4", compute_dtype=torch.float32)
        if wrap == "lora":
            self.experts = ExpertsLoRA(base, r=4, alpha=8, dtype=torch.float32)
            nn.init.normal_(self.experts.gate_up_lora_B, std=0.02)   # a zero adapter hands the forward to the base
            nn.init.normal_(self.experts.down_lora_B, std=0.02)
        else:
            self.experts = base
        self.register_buffer("top_k_index", torch.randint(0, N_EXP, (N_TOK, TOP_K)))
        self.mix = nn.Parameter(torch.ones(TOP_K) + 0.1 * idx)

    def forward(self, x):
        weights = torch.softmax(x[:, :TOP_K] * self.mix, dim=-1)
        return x + 0.1 * self.experts(x, self.top_k_index, weights)


class _ExpertToy(nn.Module):
    def __init__(self, ckpt: str, wrap: str):
        super().__init__()
        self.layers = nn.ModuleList(_ExpertBlock(i, wrap) for i in range(LAYERS))
        self.ckpt = ckpt

    def forward(self, x):
        for layer in self.layers:
            x = _checkpointed(layer, x, self.ckpt)
        return x


def _expert_model(ckpt: str, wrap: str = "lora"):
    require_quantize(DEVICE, "nf4")
    torch.manual_seed(5)
    m = _ExpertToy(ckpt, wrap).to(DEVICE)
    m.train()
    return m


def _expert_step(m):
    for p in m.parameters():
        p.grad = None
    x = torch.randn(N_TOK, H, generator=torch.Generator().manual_seed(13)).requires_grad_(True)
    loss = m(x).pow(2).mean()
    loss.backward()
    out = [loss.detach(), x.grad.detach().clone()]
    for lay in m.layers:
        out += [lay.mix.grad.detach().clone()] + [p.grad.detach().clone() for n, p in lay.experts.named_parameters()
                                                  if "lora" in n]
    return out


def _offload_experts(m, recycle: frozenset, handle_cls=_RingExpert) -> _Ring:
    ring = _RingExpert.ring = _Ring()
    _RingExpert.recycle = recycle
    for lay in m.layers:
        h = enable_expert_offload(lay.experts, DEVICE, pin=False, handle_cls=handle_cls)
        assert type(h) is handle_cls and h._buffer_names == ("gate_up_absmax", "down_absmax")
    return ring


@pytest.mark.parametrize("wrap", ["lora", "bare"])
@pytest.mark.parametrize("ckpt", ["nonreentrant", "reentrant"])
@pytest.mark.parametrize("recycle", list(RECYCLE), ids=list(RECYCLE))
def test_expert_offload_gradient_is_bitwise_the_resident_one_through_a_recycled_ring(recycle, ckpt, wrap):
    ref = _expert_step(_expert_model(ckpt, wrap))
    assert all(g.abs().max() > 0 for g in ref[1:])
    m = _expert_model(ckpt, wrap)
    ring = _offload_experts(m, RECYCLE[recycle])
    for step in range(2):
        ring.begin_step()
        got = _expert_step(m)
        assert torch.equal(ref[0], got[0]), "the forward must stay exact under every arm"
        assert _same(ref, got), step
    _assert_the_ring_was_hostile(ring, RECYCLE[recycle], steps=2)


class _TrackedExpert(_ExpertOffload):
    """Stages like a device does: every stage binds NEW storage (on the CPU the parent's ``.to`` returns the home
    itself). Each storage is a numpy array a weak reference follows, so the array dies exactly when nothing, an
    autograd closure included, holds the staged tensor any more."""

    live: list = []                  # (kind, weakref to the array behind one staged tensor)
    at_stage: list = []              # staged tensors still alive each time a layer is about to be staged

    @classmethod
    def alive(cls, kind=None) -> int:
        return sum(ref() is not None for k, ref in cls.live if kind in (None, k))

    def _copy_home_to_device(self, policy: str = "sync") -> None:
        import weakref

        type(self).at_stage.append(type(self).alive())
        super()._copy_home_to_device(policy)
        b = self.base
        stores = (("packed", self._param_names, b._parameters), ("stats", self._buffer_names, b._buffers))
        for kind, names, store in stores:
            for n in names:
                arr = (store[n].data if kind == "packed" else store[n]).numpy().copy()
                type(self).live.append((kind, weakref.ref(arr)))
                if kind == "packed":
                    store[n].data = torch.from_numpy(arr)
                else:
                    store[n] = torch.from_numpy(arr)


def _tensors_the_backward_closures_hold(root) -> tuple[int, list]:
    """``(closures found, the tensors they keep)`` over the autograd graph under ``root``.

    A closure is the ``dequant_fn`` on a recompute-in-backward node. What it keeps is read structurally: a partial's
    arguments and keywords, and a nested function's cells. A ``Parameter`` is the module's handle (staging rebinds its
    data) and a single element is the expert index; any other tensor is storage the closure itself keeps alive from
    the forward to the backward, whether a staged buffer or a private copy of one."""
    nodes, stack, closures, held = [], [root], 0, []
    while stack:
        node = stack.pop()
        if node is None or any(node is n for n in nodes):
            continue
        nodes.append(node)
        stack.extend(fn for fn, _ in node.next_functions)
        fn = getattr(node, "dequant_fn", None)
        if fn is None:
            continue
        closures += 1
        kept = [*getattr(fn, "args", ()), *(getattr(fn, "keywords", None) or {}).values(),
                *(cell.cell_contents for cell in (getattr(fn, "__closure__", None) or ()))]
        held += [t for t in kept if isinstance(t, torch.Tensor) and not isinstance(t, nn.Parameter) and t.numel() > 1]
    return closures, held


# ---------------------------------------------------------- a module nobody re-stages keeps its forward's tensors --
def _experts_and_inputs(seed: int, idx: int, wrap: str):
    torch.manual_seed(seed)
    block = _ExpertBlock(idx, wrap)
    x = torch.randn(N_TOK, H, generator=torch.Generator().manual_seed(17))
    weights = torch.softmax(x[:, :TOP_K], dim=-1)
    index = torch.randint(0, N_EXP, (N_TOK, TOP_K), generator=torch.Generator().manual_seed(19))
    return block.experts, x, index, weights


def _named_tensors(mod) -> dict:
    return {**dict(mod.named_parameters()), **dict(mod.named_buffers())}


@pytest.mark.parametrize("wrap", ["lora", "bare"])
def test_functional_call_with_another_modules_tensors_gives_that_modules_gradient(wrap):
    """``torch.func.functional_call(a, b's tensors, ...)`` swaps the tensors in for the FORWARD and restores a's before
    the backward. The backward closure must therefore keep what its forward read: bound by name it would decode b's
    packed weight with a's absmax (an earlier head of this change did, off by up to 0.18 relative). So the closure
    binds by name only on a module an offload handle has marked, and an unmarked module is exactly as it always was."""
    require_quantize(DEVICE, "nf4")
    a, x, index, weights = _experts_and_inputs(1, 0, wrap)
    b, _x, _index, _weights = _experts_and_inputs(2, 3, wrap)
    assert not getattr(getattr(a, "base", a), "_restaged_storage", False), "an un-offloaded module is not marked"

    def grads(run, wrt):
        xg = x.clone().requires_grad_(True)
        out = run(xg)
        return [out.detach(), *torch.autograd.grad(out.pow(2).sum(), [xg, *wrt])]

    b_trainable = [p for p in b.parameters() if p.requires_grad]
    want = grads(lambda xg: b(xg, index, weights), b_trainable)
    got = grads(lambda xg: torch.func.functional_call(a, _named_tensors(b), (xg, index, weights)), b_trainable)
    own = grads(lambda xg: a(xg, index, weights), [])
    assert _same(want, got), "the gradient is not the one b's tensors give"
    assert not torch.equal(want[1], own[1]), "a and b must differ, or the comparison shows nothing"


@pytest.mark.parametrize("wrap", ["lora", "bare"])
def test_rebinding_an_unstaged_modules_absmax_after_the_forward_does_not_move_its_gradient(wrap):
    """The same contract from the other side: on a module nobody re-stages, the backward decodes with the absmax its
    forward read, whatever is assigned to the buffer in between."""
    require_quantize(DEVICE, "nf4")
    m, x, index, weights = _experts_and_inputs(1, 0, wrap)
    ref, _x, _index, _weights = _experts_and_inputs(1, 0, wrap)
    base = getattr(m, "base", m)
    xr, xm = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    ref(xr, index, weights).pow(2).sum().backward()
    loss = m(xm, index, weights).pow(2).sum()
    base.gate_up_absmax = base.gate_up_absmax * 2.0
    base.down_absmax = base.down_absmax * 0.5
    loss.backward()
    assert xr.grad.abs().max() > 0 and torch.equal(xr.grad, xm.grad)


def test_an_offload_handle_marks_the_base_it_restages():
    require_quantize(DEVICE, "nf4")
    for wrap in ("lora", "bare"):
        experts, _x, _index, _weights = _experts_and_inputs(1, 0, wrap)
        enable_expert_offload(experts, DEVICE, pin=False)
        assert getattr(experts, "base", experts)._restaged_storage is True


@pytest.mark.parametrize("wrap", ["lora", "bare"])
@pytest.mark.parametrize("ckpt", ["nonreentrant", "reentrant"])
def test_no_backward_closure_keeps_a_staged_expert_tensor_alive(ckpt, wrap):
    """What eviction frees. A closure that kept the forward's absmax held one staged copy per projection per layer
    from the forward to the backward under the non-reentrant checkpoint (the packed weight never was: the closure has
    the ``Parameter``). With the graph still alive after the forward, nothing staged may be; each time a layer is
    staged, in the forward and in the backward, the layer before it must already be gone."""
    pytest.importorskip("numpy")
    import gc

    _TrackedExpert.live, _TrackedExpert.at_stage = [], []
    m = _expert_model(ckpt, wrap)
    _offload_experts(m, frozenset(), handle_cls=_TrackedExpert)
    x = torch.randn(N_TOK, H, generator=torch.Generator().manual_seed(13)).requires_grad_(True)
    loss = m(x).pow(2).mean()
    gc.collect()
    staged = len(_TrackedExpert.live)
    assert staged == 4 * LAYERS, "the forward stages two packed weights and two absmax buffers per layer"
    assert (_TrackedExpert.alive("packed"), _TrackedExpert.alive("stats")) == (0, 0), "held after the forward"
    # The weak references follow the STAGED arrays only; a closure that kept a private copy of an absmax would pass
    # them. So the closures themselves are read off the graph: under the non-reentrant checkpoint every layer's are
    # there after the forward, and none may hold a tensor of its own.
    closures, held = _tensors_the_backward_closures_hold(loss.grad_fn)
    assert (closures >= 2 * LAYERS) is (ckpt == "nonreentrant"), closures
    assert held == [], f"{len(held)} tensors held by backward closures, e.g. {tuple(held[0].shape)} {held[0].dtype}"
    loss.backward()
    assert len(_TrackedExpert.live) == 2 * staged, "the backward re-stages every layer once"
    assert max(_TrackedExpert.at_stage) == 0, f"staged while another layer's tensors lived: {_TrackedExpert.at_stage}"
    assert _TrackedExpert.alive() == 4, "the instrument: the layer the backward ended on is staged, its four are alive"
    _ExpertOffload._resident.evict()
    del loss
    gc.collect()
    assert _TrackedExpert.alive() == 0
