# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The opt-in expert adapter designs (e4b#2242): one adapter per GROUP of experts, a frozen ``A`` (LoRA-FA), and an expert
rank and scale of their own, by ``ExpertsLoRA(design=...)`` or ``E4B_EXPERT_ADAPTER``.

CPU only, through the shipped classes and entry points. What is checked:

- the default: no design asks for the shipped adapter, with the same tensors, names, draw and kernel arguments as ever;
  a map that gives every expert its own group is byte-equal to it on both forwards, so the map changes nothing by itself;
- the group map: ``ExpertsLoRA.forward`` against an explicit one-adapter-per-expert module holding copies, for equal blocks
  and for an arbitrary map, forward byte for byte and each shared gradient the sum of its members';
- the fused training path (``enable_fast_train``) and the fused inference forward (``fused_experts_lora_forward``) against that
  same loop, and that equal blocks reach the kernel as one run of rows per group;
- the frozen ``A``: no gradient, not selected for training, and the first step's ``B`` gradients unchanged;
- adapter files: a map and a scale travel with the tensors and are never read under another; the server and the arena writer
  refuse a file that holds one;
- refusals by name on every path that reads one adapter per expert, or records one r and alpha;
- the trainer's own path: a tiny Qwen3-MoE through the real loader with the variable set, attention adapters untouched.

THE ONE STAND-IN: grouped-nf4-gemm needs CUDA and Triton, so modules named ``nf4_qlora``, ``nf4_grouped`` and ``nf4_route``
are put in ``sys.modules``. They keep the real composition (the frozen projection plus ``lora_delta_grouped``, cast to its
dtype) and the real signatures, and record what they are given.
"""
import copy
import json
import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("bitsandbytes")

from experts4bit_qlora import lora as L  # noqa: E402
from experts4bit_qlora.engines import down_skip, fast  # noqa: E402

E, HIDDEN, INTER, TOP_K = 8, 128, 64, 2                    # hidden != intermediate: a width mix-up shows
A_NAMES, B_NAMES = ("gate_up_lora_A", "down_lora_A"), ("gate_up_lora_B", "down_lora_B")
LORA = A_NAMES + B_NAMES
BLOCKS = (0, 0, 1, 1, 2, 2, 3, 3)                          # what groups=4 means over 8 experts
SCATTERED = (2, 0, 1, 0, 2, 1, 0, 2)                       # neighbours never share, and the groups differ in size


# --------------------------------------------------------------------------- the stand-in kernels

CALLS = {"fused": [], "delta": []}


def _weights(packed, absmax, expert):
    import bitsandbytes.functional as F
    from bitsandbytes.functional import QuantState
    n, half = packed.shape[1:]
    state = QuantState(absmax=absmax[expert].reshape(-1).float(), shape=torch.Size((n, 2 * half)), blocksize=64,
                       quant_type="nf4", code=F.get_4bit_type("nf4", device=packed.device), dtype=torch.float32)
    return F.dequantize_4bit(packed[expert].reshape(-1, 1), quant_state=state)


def _frozen(a_cat, packed, absmax, sizes, expert_ids):
    assert sum(sizes) == a_cat.shape[0] and len(sizes) == len(expert_ids)
    rows = a_cat.split(list(sizes))
    return torch.cat([x.float() @ _weights(packed, absmax, e).t() for x, e in zip(rows, expert_ids)]).to(a_cat.dtype)


def lora_delta_grouped(a_cat, lora_A, lora_B, sizes, expert_ids, scaling=1.0):
    assert sum(sizes) == a_cat.shape[0] and len(sizes) == len(expert_ids)
    assert all(type(i) is int and 0 <= i < lora_A.shape[0] for i in expert_ids)
    CALLS["delta"].append((lora_A, lora_B, list(sizes), list(expert_ids), scaling))
    rows = a_cat.split(list(sizes))
    return torch.cat([(x.to(lora_A.dtype) @ lora_A[i].t()) @ lora_B[i].t() * scaling for x, i in zip(rows, expert_ids)])


def fused_grouped_lora(a_cat, packed, absmax, sizes, expert_ids, lora_A=None, lora_B=None, weights_fn=None, scaling=1.0,
                       dgrad_kernel=True):
    CALLS["fused"].append((lora_A, lora_B, list(sizes), list(expert_ids), scaling, weights_fn))
    out = _frozen(a_cat, packed, absmax, sizes, expert_ids)
    if lora_A is None or lora_B is None:
        return out
    n = len(CALLS["delta"])
    delta = lora_delta_grouped(a_cat, lora_A, lora_B, sizes, expert_ids, scaling)
    del CALLS["delta"][n:]                                  # the kernel's own call; CALLS["delta"] holds e4b's
    return out + delta.to(out.dtype)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    q = types.ModuleType("nf4_qlora")
    q.fused_grouped_lora, q.lora_delta_grouped = fused_grouped_lora, lora_delta_grouped
    g = types.ModuleType("nf4_grouped")
    g.gemm_4bit_grouped = _frozen
    r = types.ModuleType("nf4_route")
    r.train_gemm_route = lambda dev=None, n_groups=None: "fused"
    for name, mod in (("nf4_qlora", q), ("nf4_grouped", g), ("nf4_route", r)):
        monkeypatch.setitem(sys.modules, name, mod)
    for var in ("E4B_EXPERT_ADAPTER", "E4B_LORA_INIT", "E4B_DOWN_SKIP", "E4B_ABSMAX_DQ", "E4B_TRAIN_DET_GATHER",
                "E4B_ROUTE_PLAN_REUSE", "E4B_HYBRID_TRAIN_GATHER"):
        monkeypatch.delenv(var, raising=False)
    CALLS["fused"].clear()
    CALLS["delta"].clear()
    yield


# --------------------------------------------------------------------------- the modules

def _wrapped(design=None, *, seed=11, trained=True, compute=torch.float32, r=2, alpha=4, **kw):
    """An ExpertsLoRA over NF4 experts; ``trained`` gives ``B`` values, so that the delta is not zero."""
    from experts4bit_qlora._vendor.experts import Experts4bit

    g = torch.Generator().manual_seed(3)
    gate_up = torch.randn(E, 2 * INTER, HIDDEN, generator=g) / HIDDEN ** 0.5
    down = torch.randn(E, HIDDEN, INTER, generator=g) / INTER ** 0.5
    base = Experts4bit.from_float(gate_up.to(torch.bfloat16), down.to(torch.bfloat16), quant_type="nf4", blocksize=64,
                                  compute_dtype=compute)
    torch.manual_seed(seed)
    m = L.ExpertsLoRA(base, r=r, alpha=alpha, dtype=torch.float32, init="fanin_uniform", design=design, **kw)
    if trained:
        g = torch.Generator().manual_seed(seed + 1)
        for n in B_NAMES:
            getattr(m, n).data.copy_(torch.randn(getattr(m, n).shape, generator=g) * 0.3)
    return m


def _unshared(m):
    """The same function with one adapter per expert: ``m``'s group tensors copied to each member."""
    ref = _wrapped(r=m.r, alpha=1)
    ref.scaling = m.scaling
    for n in LORA:
        getattr(ref, n).data.copy_(torch.stack([getattr(m, n).data[g] for g in m.lora_groups]))
    return ref


def _routing(tokens=40, seed=5):
    g = torch.Generator().manual_seed(seed)
    idx = torch.stack([torch.randperm(E, generator=g)[:TOP_K] for _ in range(tokens)])
    assert set(idx.flatten().tolist()) == set(range(E))
    return torch.randn(tokens, HIDDEN, generator=g), idx, torch.rand(tokens, TOP_K, generator=g)


def _step(m, inputs=None):
    """One forward and backward under a fixed cotangent: the output, dL/dx, and the adapters' gradients."""
    x, idx, w = inputs or _routing()
    x = x.clone().requires_grad_(True)
    m.train()
    m.zero_grad(set_to_none=True)
    out = m(x, idx, w)
    (out * torch.randn(out.shape, generator=torch.Generator().manual_seed(9))).sum().backward()
    return out.detach(), x.grad, {n: None if getattr(m, n).grad is None else getattr(m, n).grad.clone() for n in LORA}


def _bytes_equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


def _close(a, b, rel=1e-5):
    assert a.shape == b.shape and b.norm() > 0
    assert (a.double() - b.double()).norm() <= rel * b.double().norm()


# --------------------------------------------------------------------------- the default

def test_no_design_is_the_shipped_adapter(monkeypatch):
    for value in (None, "", "  "):
        if value is not None:
            monkeypatch.setenv("E4B_EXPERT_ADAPTER", value)
        m = _wrapped(trained=False)
        assert m.adapter_design is None and m.lora_groups is None and (m.r, m.scaling) == (2, 2.0)
        assert [k for k in m.state_dict() if "lora" in k] == ["gate_up_lora_A", "gate_up_lora_B", "down_lora_A", "down_lora_B"]
        assert all(getattr(m, n).requires_grad and getattr(m, n).shape[0] == E for n in LORA)
        torch.manual_seed(11)
        for n, d_in in (("gate_up_lora_A", HIDDEN), ("down_lora_A", INTER)):
            want = torch.nn.init.uniform_(torch.empty(E, 2, d_in), -d_in ** -0.5, d_in ** -0.5)
            assert _bytes_equal(getattr(m, n).data, want)


def test_the_default_fused_path_hands_the_kernel_what_it_always_did():
    m = _wrapped(compute=torch.bfloat16)
    assert fast.enable_fast_train(m, absmax_dq=False) == 1
    _step(m)
    assert CALLS["delta"] == []                              # no second call beside the kernel's own composition
    (a1, b1, sizes, ids, s1, w1), (a2, b2, sizes2, ids2, s2, w2) = CALLS["fused"]
    assert a1 is m.gate_up_lora_A and b1 is m.gate_up_lora_B and a2 is m.down_lora_A and b2 is m.down_lora_B
    assert ids == ids2 == list(range(E)) and sizes == sizes2 and s1 == s2 == 2.0 and w1 is not None and w2 is not None


@pytest.mark.parametrize("fused", [False, True])
def test_a_map_of_one_expert_per_group_is_byte_equal_to_no_map(fused):
    ref, one = _wrapped(compute=torch.bfloat16), _wrapped(f"groups={E}", compute=torch.bfloat16)
    assert one.lora_groups == tuple(range(E))
    if fused:
        assert fast.enable_fast_train(ref, absmax_dq=False) == fast.enable_fast_train(one, absmax_dq=False) == 1
    (o1, x1, g1), (o2, x2, g2) = _step(ref), _step(one)
    assert _bytes_equal(o1, o2) and _bytes_equal(x1, x2)
    assert all(_bytes_equal(g1[n], g2[n]) for n in LORA)


# --------------------------------------------------------------------------- the group map

def test_equal_blocks_are_consecutive_experts():
    m = _wrapped("groups=4", trained=False)
    assert m.lora_groups == BLOCKS and m.lora_group_of.tolist() == list(BLOCKS)
    assert [tuple(getattr(m, n).shape) for n in LORA] == [(4, 2, HIDDEN), (4, 2, INTER), (4, 2 * INTER, 2), (4, HIDDEN, 2)]


@pytest.mark.parametrize("groups", [4, 1, SCATTERED])
def test_a_shared_adapter_is_the_members_one_adapter(groups):
    m = _wrapped(L.ExpertAdapterDesign(groups=groups))
    ref = _unshared(m)
    (out, dx, g), (want, dx_want, per_expert) = _step(m), _step(ref)
    assert _bytes_equal(out, want) and _bytes_equal(dx, dx_want)
    slots = torch.tensor(m.lora_groups)
    for n in LORA:
        _close(g[n], torch.zeros_like(g[n]).index_add_(0, slots, per_expert[n]))


@pytest.mark.parametrize("groups", [4, 1, SCATTERED])
def test_the_fused_training_path_computes_the_same_function(groups):
    m = _wrapped(L.ExpertAdapterDesign(groups=groups, scale=0.7))
    want = _step(m)
    assert fast.enable_fast_train(m, absmax_dq=False) == 1
    got = _step(m)
    _close(got[0], want[0])
    _close(got[1], want[1])
    for n in LORA:
        _close(got[2][n], want[2][n])
    # the base is projected by expert and handed no adapter; the delta is e4b's own call, by group
    assert [(c[0], c[1], c[3]) for c in CALLS["fused"]] == [(None, None, list(range(E)))] * 2
    assert all(c[5] is not None for c in CALLS["fused"]), "the base's weights must be re-read in the backward (offload)"
    (a1, b1, sizes, slots, s1), (a2, b2, sizes2, slots2, s2) = CALLS["delta"]
    assert a1 is m.gate_up_lora_A and b1 is m.gate_up_lora_B and a2 is m.down_lora_A and b2 is m.down_lora_B
    assert slots == slots2 and sizes == sizes2 and s1 == s2 == 0.7
    assert slots == ([0, 1, 2, 3] if groups == 4 else [0] if groups == 1 else list(SCATTERED))


@pytest.mark.parametrize("path", ["auto", "padded", "bucketed", "loop"])
@pytest.mark.parametrize("groups", [None, 4, SCATTERED])
def test_the_installed_kernels_own_delta_takes_the_groups(path, groups, monkeypatch):
    """grouped-nf4-gemm's real ``fused_grouped_lora`` and ``lora_delta_grouped``, where they are installed: only the frozen
    projection, which needs CUDA, is stood in for. An arbitrary map hands the kernel a slot more than once."""
    monkeypatch.undo()
    monkeypatch.setenv("NF4_QLORA_LORA_PATH", "padded" if path == "bucketed" else path)
    monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS", "1" if path == "bucketed" else "0")
    real = pytest.importorskip("nf4_qlora")
    before = dict(real.LORA_PATH_STATS)
    monkeypatch.setattr(real, "gemm_4bit_grouped_train",
                        lambda a, packed, absmax, sizes, ids, weights_fn=None, dgrad_kernel=True: _frozen(a, packed, absmax, sizes, ids))
    m = _wrapped(None if groups is None else L.ExpertAdapterDesign(groups=groups), compute=torch.bfloat16)
    want = _step(m)
    assert fast.enable_fast_train(m, absmax_dq=False) == 1
    got = _step(m)
    for a, b in ((got[0], want[0]), (got[1], want[1]), *((got[2][n], want[2][n]) for n in LORA)):
        _close(a, b, rel=2e-2)                               # bf16 activations, folded in another order
    took = {k for k, v in real.LORA_PATH_STATS.items() if v != before[k]}
    assert took and (path == "auto" or took == {{"bucketed": "padded_bucketed"}.get(path, path)}), took


def test_neighbouring_experts_of_a_group_are_one_run():
    assert L.group_runs([3, 1, 4, 2], [0, 1, 3, 6], BLOCKS) == ([4, 4, 2], [0, 1, 3])
    assert L.group_runs([3, 1, 4], [0, 2, 3], (0, 1, 0, 0)) == ([8], [0])          # expert 1 is absent, 0-2-3 stay one run
    assert L.group_runs([3, 1, 4], [0, 1, 2], (0, 1, 0)) == ([3, 1, 4], [0, 1, 0])
    assert L.group_runs([], [], BLOCKS) == ([], [])


@pytest.mark.parametrize("groups", [4, SCATTERED])
def test_the_single_token_forward_and_the_fused_inference_path(groups, monkeypatch):
    m = _wrapped(L.ExpertAdapterDesign(groups=groups), compute=torch.bfloat16).eval()
    ref = _unshared(m).eval()
    ref.base.compute_dtype = torch.bfloat16
    x, idx, w = _routing()
    with torch.no_grad():
        decoded = m(x[:1], idx[:1], w[:1])                   # _forward_decode
        assert _bytes_equal(decoded, ref(x[:1], idx[:1], w[:1]))
        monkeypatch.setenv("E4B_DECODE_FASTPATH", "0")
        _close(decoded, m(x[:1], idx[:1], w[:1]), rel=1e-2)
        want = m(x, idx, w)
        for mod in (m, ref):                                 # enable_fast's patch; it will not install itself without CUDA
            mod._e4b_fast_ref = None                         # a fall back to the reference loop would raise here
        fused_grouped = fast.fused_experts_lora_forward(m, x, idx, w)
        assert _bytes_equal(fused_grouped, fast.fused_experts_lora_forward(ref, x, idx, w))   # the same rows, by slot
        _close(fused_grouped, want, rel=1e-2)                # bf16 against the reference loop


# --------------------------------------------------------------------------- rank, scale and the frozen A

def test_rank_and_scale_are_the_experts_own():
    m = _wrapped("r=6, groups=4, scale=0.25", trained=False)
    assert (m.r, m.scaling, m.gate_up_lora_A.shape) == (6, 0.25, (4, 6, HIDDEN))
    assert _wrapped("groups=4", trained=False).scaling == 2.0                        # alpha / r, as passed
    assert _wrapped("scale=0.5", trained=False).r == 2


def test_equal_parameters_at_sixteen_times_the_rank():
    count = {k: sum(getattr(m, n).numel() for n in LORA) for k, m in
             (("A", _wrapped()), ("B", _wrapped(f"groups=2,r={2 * E // 2},scale=2")), ("C", _wrapped("groups=2")))}
    assert count["B"] == count["A"] == E // 2 * count["C"]


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("groups", [None, 4])
def test_a_frozen_a_gets_no_gradient_and_leaves_bs_alone(fused, groups):
    full = _wrapped(None if groups is None else L.ExpertAdapterDesign(groups=groups))
    fa = _wrapped(L.ExpertAdapterDesign(groups=groups, freeze_a=True))
    if fused:
        assert fast.enable_fast_train(full, absmax_dq=False) == fast.enable_fast_train(fa, absmax_dq=False) == 1
    (o1, x1, g1), (o2, x2, g2) = _step(full), _step(fa)
    assert _bytes_equal(o1, o2) and _bytes_equal(x1, x2)
    for n in B_NAMES:
        assert _bytes_equal(g1[n], g2[n])
    for n in A_NAMES:
        assert g1[n].any() and g2[n] is None


def _select_like_the_trainer(model):
    experts, attention = L.trainable_lora_param_ids(model)
    for p in model.parameters():
        p.requires_grad_(id(p) in experts | attention)
    return [p for p in model.parameters() if p.requires_grad]


def test_the_trainers_selection_leaves_a_frozen_a_frozen():
    model = torch.nn.ModuleDict({"experts": _wrapped("freeze_a=1", trained=False),
                                 "q_proj": L.LoRALinear(torch.nn.Linear(HIDDEN, HIDDEN, bias=False), r=2, alpha=4, dtype=torch.float32)})
    m, attn = model["experts"], model["q_proj"]
    params = _select_like_the_trainer(model)
    assert {id(p) for p in params} == {id(m.gate_up_lora_B), id(m.down_lora_B), id(attn.lora_A), id(attn.lora_B)}
    before = {n: getattr(m, n).detach().clone() for n in LORA}
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.01)
    x, idx, w = _routing()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        m.train()(attn(x), idx, w).square().sum().backward()
        opt.step()
    assert all(_bytes_equal(getattr(m, n).data, before[n]) for n in A_NAMES)
    assert all(not _bytes_equal(getattr(m, n).data, before[n]) for n in B_NAMES)
    # and with no design, every expert tensor is selected
    plain = _wrapped()
    assert L.trainable_lora_param_ids(plain)[0] == {id(getattr(plain, n)) for n in LORA}


# --------------------------------------------------------------------------- adapter files

def _file(m):
    return {k: v.clone() for k, v in m.state_dict().items() if "lora" in k}      # train.save_adapter's filter


def test_a_group_adapter_travels_with_its_map():
    m = _wrapped(L.ExpertAdapterDesign(groups=SCATTERED))
    sd = _file(m)
    assert sd["lora_group_of"].tolist() == list(SCATTERED)
    back = _wrapped(L.ExpertAdapterDesign(groups=SCATTERED), seed=99)
    back.load_state_dict(sd, strict=False)
    assert _bytes_equal(_step(back)[0], _step(m)[0])


def test_an_adapter_file_is_never_read_under_another_map():
    shuffled = tuple(reversed(range(E)))                                          # E groups: every shape matches the default's
    grouped, plain = _wrapped(L.ExpertAdapterDesign(groups=shuffled)), _wrapped()
    for sd, into in ((_file(grouped), plain), (_file(plain), grouped),
                     (_file(grouped), _wrapped(f"groups={E}")),
                     (_file(_wrapped("groups=4")), _wrapped(L.ExpertAdapterDesign(groups=(3, 3, 2, 2, 1, 1, 0, 0)))),
                     ({"lora_group_of": torch.tensor(BLOCKS)}, plain)):
        before = _file(into)
        with pytest.raises(RuntimeError, match="E4B_EXPERT_ADAPTER"):
            into.load_state_dict(sd, strict=False)
        assert all(_bytes_equal(before[k], v) for k, v in _file(into).items())
    plain.load_state_dict(_file(_wrapped(seed=5)), strict=False)                  # the default still loads the default


def test_an_adapter_file_is_never_read_under_another_scale():
    """``r=2,scale=0.25`` writes the names and shapes of an ordinary rank-2 adapter, which runs at alpha / r = 2."""
    m, plain = _wrapped("r=2,scale=0.25"), _wrapped()
    sd = _file(m)
    assert set(sd) == set(_file(plain)) | {"lora_scale"} and float(sd["lora_scale"]) == 0.25
    for saved, into, told in ((sd, plain, "holds scale 0.25, this model no scale"), (sd, _wrapped("scale=0.5"), "this model scale 0.5"),
                              (_file(plain), m, "holds no scale"), ({"lora_scale": sd["lora_scale"]}, plain, "scale 0.25"),
                              (_file(_wrapped("scale=0.5,groups=4")), _wrapped("scale=0.25,groups=4"), "holds scale 0.5")):
        before = _file(into)
        with pytest.raises(RuntimeError, match=told):
            into.load_state_dict(saved, strict=False)
        assert all(_bytes_equal(before[k], v) for k, v in _file(into).items())
    for text in ("scale=0.7", "r=3,scale=0.1", "groups=4,r=6,scale=0.3"):           # none is a float32, nor r * scale / r exact
        trained, back = _wrapped(text), _wrapped(text, seed=99)
        back.load_state_dict(_file(trained), strict=False)
        assert _bytes_equal(_step(back)[0], _step(trained)[0])
        back.to(torch.bfloat16).load_state_dict(_file(trained), strict=False)       # the module's copy was rounded by a cast
        trained.load_state_dict({k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in _file(trained).items()}, strict=False)
    # A frozen A changes how an adapter was trained, not what it computes: no record, and it loads as any other
    assert set(_file(_wrapped("freeze_a=1"))) == set(_file(plain))


def test_the_server_refuses_a_design(monkeypatch, tmp_path):
    from experts4bit_qlora import loader, serve

    plain = {k: v for k, v in _wrapped().named_parameters() if "lora" in k}
    serve.validate_adapter("plain", _file(_wrapped()), plain)
    for text, record in (("groups=4", "lora_group_of"), ("scale=0.25", "lora_scale")):
        with pytest.raises(ValueError, match=record):
            serve.validate_adapter("designed", _file(_wrapped(text)), plain)
    monkeypatch.setattr(loader, "load_moe_4bit_streaming", lambda *a, **k: pytest.fail("the model was loaded"))
    monkeypatch.setenv("E4B_EXPERT_ADAPTER", "scale=0.25")
    engine = object.__new__(serve.Engine)
    engine.cfg = types.SimpleNamespace(adapters={})
    with pytest.raises(ValueError, match="the adapter server does not support"):
        engine._load()


@pytest.mark.parametrize("text", [f"groups={E}", "scale=0.25"])
def test_the_arena_writer_refuses_a_design(text):
    """Both write tensors of exactly the shapes the writer reads by expert at alpha / r."""
    from experts4bit_qlora import merged_arena as MA

    geo = {"gate_up": {"shape": (2 * INTER, HIDDEN)}, "down": {"shape": (HIDDEN, INTER)}}
    for m, refused in ((_wrapped(), False), (_wrapped(text), True)):
        tensors = {f"layers.0.mlp.experts.{k}": v for k, v in _file(m).items()}
        lora = tuple(k for k in tensors if k.endswith(("_A", "_B")))
        ad = types.SimpleNamespace(setup={"r": 2}, tensors=tensors, expert_tensors=lora,
                                   other_tensors=tuple(k for k in tensors if k not in lora))
        if refused:
            with pytest.raises(MA.MergeRefused, match="expert adapter design"):
                MA._check_tensors(ad, {"0": "layers.0.mlp.experts"}, geo, E)
        else:
            MA._check_tensors(ad, {"0": "layers.0.mlp.experts"}, geo, E)


# --------------------------------------------------------------------------- refusals

@pytest.mark.parametrize("text", ["groups", "groups=", "groups=four", "groups=0", "groups=-4", "groups=4,groups=2", "ranks=4",
                                  "r=2", "scale=0", "scale=-1", "scale=nan", "scale=inf", "freeze_a=yes", "freeze_a=0",
                                  "groups=4,", "groups=3", "r=0,scale=1", "r=2.5,scale=1"])
def test_a_design_that_does_not_parse_raises(text, monkeypatch):
    monkeypatch.setenv("E4B_EXPERT_ADAPTER", text)
    with pytest.raises(ValueError, match="expert adapter design"):
        _wrapped()


@pytest.mark.parametrize("groups", [(0,) * (E - 1), (0, 1, 2, 3, 4, 5, 6, 8), (0, 1, 0, 1, 0, 1, 0, -1), (0.0,) * E, True, ()])
def test_a_map_that_is_not_one_raises(groups):
    with pytest.raises(ValueError, match="expert adapter design"):
        _wrapped(L.ExpertAdapterDesign(groups=groups))


def test_an_adapter_free_stack_has_nothing_to_design(monkeypatch):
    assert _wrapped(trained=False, _adapter_free=True).r == 0
    monkeypatch.setenv("E4B_EXPERT_ADAPTER", "groups=4")
    with pytest.raises(ValueError, match="adapter-free"):
        _wrapped(trained=False, _adapter_free=True)


def test_paths_that_read_one_adapter_per_expert_refuse_a_shared_one(monkeypatch):
    from experts4bit_qlora.engines import batched, hybrid, hybrid_train

    reached = []
    monkeypatch.setattr(hybrid, "enable_hybrid_tier", lambda *a, **k: reached.append(1) or 0)
    monkeypatch.setattr(hybrid_train, "target_modules", lambda model: [])
    grouped, frozen = _wrapped("groups=4"), _wrapped("freeze_a=1")
    ref = grouped.forward
    with pytest.raises(ValueError, match="enable_batched_train"):
        batched.enable_batched_train(grouped)
    with pytest.raises(ValueError, match="enable_hybrid_train"):
        hybrid_train.enable_hybrid_train(grouped, "arena", {})
    assert not reached and grouped.forward == ref
    assert batched.enable_batched_train(frozen) == 1                              # a frozen A is still one per expert
    hybrid_train.enable_hybrid_train(frozen, "arena", {})
    assert reached


def test_the_recipe_refuses_before_it_loads_anything(monkeypatch):
    from experts4bit_qlora import recipe

    monkeypatch.setenv("E4B_EXPERT_ADAPTER", "freeze_a=1")
    with pytest.raises(ValueError, match="prepare_qlora_training does not support"):
        recipe.prepare_qlora_training("no/such-model", None)


def test_the_down_skip_runs_a_shared_adapter_in_full(monkeypatch):
    monkeypatch.setattr(down_skip, "gnf4_contract", lambda: None)
    why = []
    monkeypatch.setattr(down_skip, "_refuse", why.append)
    for m, skipped in ((_wrapped(), True), (_wrapped("groups=4"), False)):
        scope = types.SimpleNamespace(calls=2, pos=0, records=[(m, torch.bfloat16)], probing=[])
        monkeypatch.setattr(down_skip, "_top", lambda scope=scope: scope)
        assert down_skip._would_probe(m) is skipped
        assert (down_skip.recompute_record(m) is not None) is skipped
        assert scope.pos == 1                                                     # the record is consumed either way
    assert len(why) == 1 and "share adapters" in why[0]


# --------------------------------------------------------------------------- through the loader

def _tiny_checkpoint(d):
    tr = pytest.importorskip("transformers")
    st = pytest.importorskip("safetensors.torch")
    torch.manual_seed(0)
    model = tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        hidden_size=HIDDEN, intermediate_size=256, moe_intermediate_size=INTER, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, num_experts=E, num_experts_per_tok=TOP_K, vocab_size=97, decoder_sparse_step=1,
        mlp_only_layers=[], max_position_embeddings=64))
    new = {}
    for key, v in model.state_dict().items():
        stem = key.rsplit(".", 1)[0]
        for e in range(E if key.endswith(("experts.gate_up_proj", "experts.down_proj")) else 0):
            if key.endswith("down_proj"):
                new[f"{stem}.{e}.down_proj.weight"] = v[e]
            else:
                new[f"{stem}.{e}.gate_proj.weight"], new[f"{stem}.{e}.up_proj.weight"] = v[e].chunk(2, dim=0)
        if not key.endswith(("experts.gate_up_proj", "experts.down_proj")):
            new[key] = v
    st.save_file({k: v.to(torch.bfloat16).contiguous().clone() for k, v in new.items()}, str(d / "model.safetensors"))
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(new, "model.safetensors")}))
    model.config.save_pretrained(str(d))
    return str(d)


def test_the_variable_reaches_a_loaded_model_and_only_its_experts(tmp_path, monkeypatch):
    """The trainer's own order: load, wrap the attention, select, enable the fused path, step. ``R`` and ``ALPHA`` stay the
    attention adapters'."""
    from quant_guard import load_or_skip

    path = _tiny_checkpoint(tmp_path)
    ids = torch.randint(1, 97, (2, 12), generator=torch.Generator().manual_seed(1))

    def run(value):
        if value:
            monkeypatch.setenv("E4B_EXPERT_ADAPTER", value)
        else:
            monkeypatch.delenv("E4B_EXPERT_ADAPTER", raising=False)
        torch.manual_seed(0)
        model, _ = load_or_skip(path, "cpu", torch.float32, r=2, alpha=4, quant_type="nf4")
        torch.manual_seed(1)
        assert L.add_attention_lora(model, 2, 4, torch.float32) == 8
        params = _select_like_the_trainer(model)
        model.train()
        assert fast.enable_fast_train(model, absmax_dq=False) == 2
        opt = torch.optim.AdamW(params, lr=1e-2)
        losses = []
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids=ids, labels=ids).loss
            loss.backward()
            opt.step()
            losses.append(loss.item())
        return model, losses, sum(p.numel() for p in params)

    plain, l0, n0 = run(None)
    grouped, l1, n1 = run("groups=2,r=8,scale=0.5")
    shared, l2, n2 = run("groups=2,freeze_a=1")
    assert l0[0] == l1[0] == l2[0]                                                # B is zero in every design: one start
    assert all(losses[-1] < losses[0] for losses in (l0, l1, l2)) and len({l0[-1], l1[-1], l2[-1]}) == 3
    assert n1 == n0 and n2 < n1                                                   # 2 groups at r8 hold 8 experts at r2
    for model, r, scale in ((plain, 2, 2.0), (grouped, 8, 0.5), (shared, 2, 2.0)):
        for m in model.modules():
            if isinstance(m, L.ExpertsLoRA):
                assert (m.r, m.scaling) == (r, scale)
            elif isinstance(m, L.LoRALinear):
                assert (m.lora_A.shape[0], m.scaling) == (2, 2.0) and m.lora_A.requires_grad
    # an adapter saved as the trainer saves it reloads into a fresh model under the same variable
    sd = {k: v.detach().cpu() for k, v in grouped.state_dict().items() if "lora" in k}
    monkeypatch.setenv("E4B_EXPERT_ADAPTER", "groups=2,r=8,scale=0.5")
    fresh = copy.deepcopy(grouped)
    for m in fresh.modules():
        if isinstance(m, L.ExpertsLoRA):
            for n in B_NAMES:
                getattr(m, n).data.zero_()
    assert not fresh.load_state_dict(sd, strict=False).unexpected_keys
    assert sum(k.endswith("lora_scale") for k in sd) == sum(k.endswith("lora_group_of") for k in sd) == 2
    with pytest.raises(RuntimeError, match="holds scale 0.5, this model no scale"):
        plain.load_state_dict(sd, strict=False)
    with torch.no_grad():
        assert torch.equal(fresh.eval()(input_ids=ids).logits, grouped.eval()(input_ids=ids).logits)
