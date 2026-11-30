# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Three correctness properties other serving stacks lost, pinned here on tiny CPU configurations through this
package's own code.

A. Gate normalisation (the failure: an fp32 ``sigmoid(x) / sum(sigmoid(x))`` gate turns a token row into 0/0 once
   every selected logit is below about -104). Every routing epilogue this package owns is a softmax shifted by the
   row's maximum, so the largest term is exp(0) and the denominator is at least 1 on any finite row. The rows below
   are the ones an unshifted or sigmoid-normalised gate cannot survive; they go through ``cpu_router.route_on_host``,
   the references the fused epilogue is licensed against (``router_epilogue._ref_epilogue`` and
   ``_ref_topk_softmax``), the native CPU epilogue when this host can build it, and the upstream router modules the
   eager path runs. The one upstream router that IS sigmoid-normalised (the DeepSeek-V3 lineage) must never be
   fused as a softmax: the semantic probe refuses it and the host router's table does not list it.

B. A second reader of the MoE input (the failure: the routed path wrote its output over the hidden-state buffer
   while a shared expert still read it). No experts forward here may write its inputs or hand back their storage:
   each is run with the input already in its compute dtype (the case where ``hidden_states.to(dtype)`` is the
   caller's own tensor, not a copy), and a reader holding that tensor must see the same bytes afterwards.

C. Placement invariance (the claim: the output does not depend on where an expert lives). What is registered here
   is narrower and exact: a DRAM-placed expert and an NVMe-placed expert executed on the CPU run one kernel over
   the same packed bytes, so the two are BITWISE equal (``tests/test_hybrid_cold_dest.py`` pins one pair, on CUDA
   only). This file sweeps placements, hot_rows and tier eviction through the real hybrid tier on the CPU, at a
   fixed row count: served outputs may change with the row count, so placement is the only thing varied. A
   VRAM-placed expert runs a different (GPU) arithmetic and is NOT registered bitwise against these; that
   comparison needs a card and is out of this file's reach.
"""
import ctypes
import importlib

import numpy as np
import pytest
from quant_guard import require_quantize

torch = pytest.importorskip("torch")

from experts4bit_qlora.engines import cpu_router as cr  # noqa: E402
from experts4bit_qlora.engines import router_epilogue as rep  # noqa: E402

NEG_INF = float("-inf")

# ------------------------------------------------------------------ A: gates --
GE, GK, GH = 8, 2, 16

#: Finite-result rows. Every one defeats ``sigmoid(x) / sum(sigmoid(x))`` or an unshifted ``exp(x) / sum(exp(x))``
#: in fp32: the terms underflow to zero (or overflow) together, and the quotient is 0/0 or inf/inf.
EXTREME_ROWS = {
    "below_the_fp32_sigmoid_floor": [-200.0 - e for e in range(GE)],
    "astride_minus_104": [-104.0 - 1.5 * e for e in range(GE)],
    "all_equal_minus_1e30": [-1e30] * GE,
    "all_equal_near_fp32_lowest": [-3e38] * GE,
    "all_equal_near_fp32_highest": [3e38] * GE,
    "widely_spread_huge": [-1e30 * (e + 1) for e in range(GE)],
    "one_finite_among_minus_inf": [-150.0] + [NEG_INF] * (GE - 1),
}
ROW_IDS = sorted(EXTREME_ROWS)
KINDS = (cr._SOFTMAX_THEN_TOPK, cr._TOPK_THEN_SOFTMAX)


def _truth(row, kind, norm, dtype=torch.float32):
    """The weights and the stable top-k of ``row`` in fp64, from the logits as ``dtype`` stores them."""
    x = torch.tensor(row, dtype=dtype).double()
    order = torch.sort(x, descending=True, stable=True).indices[:GK]
    if kind == cr._SOFTMAX_THEN_TOPK:
        w = torch.softmax(x, dim=-1)[order]
        if norm:
            w = w / w.sum()
    else:
        w = torch.softmax(x[order], dim=-1)
    return w, order


def _sums_to_one(kind, norm):
    return norm or kind == cr._TOPK_THEN_SOFTMAX


def _assert_weights(w, kind, norm, want, rtol, atol, what):
    w = w.double().reshape(-1)
    assert torch.isfinite(w).all(), f"{what}: non-finite routing weights {w.tolist()}"
    assert bool((w >= 0).all()) and bool((w <= 1 + atol).all()), f"{what}: weights outside [0, 1]: {w.tolist()}"
    assert torch.allclose(w, want, rtol=rtol, atol=atol), f"{what}: {w.tolist()} != {want.tolist()}"
    if _sums_to_one(kind, norm):
        assert abs(float(w.sum()) - 1.0) <= 4 * atol + 4 * rtol, f"{what}: weights sum to {float(w.sum())}"


def test_the_rows_do_defeat_a_sigmoid_normalised_and_an_unshifted_gate():
    """Calibrates the rows: the two gate forms this file guards against fail on them, in fp32, on this host. The
    two overflow or underflow differently, so each row need only defeat one of them."""
    for name, row in EXTREME_ROWS.items():
        x = torch.tensor(row, dtype=torch.float32)
        top = torch.topk(x, GK).values
        sig = torch.sigmoid(top) / torch.sigmoid(top).sum()
        raw = torch.exp(x) / torch.exp(x).sum()
        assert not torch.isfinite(sig).all() or not torch.isfinite(raw).all(), name


@pytest.mark.parametrize("name", ROW_IDS)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("norm", [False, True])
def test_route_on_host_keeps_an_extreme_row_finite_and_exact(name, kind, norm):
    w, idx = cr.route_on_host(torch.tensor([EXTREME_ROWS[name]], dtype=torch.float32), GK, kind, norm)
    want, order = _truth(EXTREME_ROWS[name], kind, norm)
    assert idx[0].tolist() == order.tolist(), "stable descending top-k, ties to the lower expert"
    _assert_weights(w, kind, norm, want, 1e-5, 1e-7, f"route_on_host {kind} norm={norm} {name}")


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("norm", [False, True])
def test_an_extreme_row_does_not_change_its_neighbours_in_the_batch(kind, norm):
    """The reported symptom was one token row; a row's weights here are a function of that row alone."""
    g = torch.Generator().manual_seed(51182)
    plain = torch.randn(3, GE, generator=g)
    batch = torch.cat([plain[:1]] + [torch.tensor([r], dtype=torch.float32) for r in EXTREME_ROWS.values()] + [plain[1:]])
    w, idx = cr.route_on_host(batch, GK, kind, norm)
    assert torch.isfinite(w).all()
    ws, ids = cr.route_on_host(plain, GK, kind, norm)
    keep = [0, batch.shape[0] - 2, batch.shape[0] - 1]
    assert torch.equal(w[keep], ws) and torch.equal(idx[keep], ids)


@pytest.mark.parametrize("name", ROW_IDS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("norm", [False, True])
def test_the_fused_epilogues_softmax_reference_keeps_an_extreme_row_finite(name, dtype, norm):
    """``_ref_epilogue`` is what the probe compares a router's forward to before the fused kernel may replace it.
    Its top-k is taken on the probabilities, where underflowed entries tie at zero, so the slot order is not part
    of the contract (as the module says of the kernel): the weights are compared as a sorted set."""
    x = torch.tensor([EXTREME_ROWS[name]], dtype=dtype)
    probs, w, idx = rep._ref_epilogue(x, GK, norm)
    assert torch.isfinite(probs).all()
    assert len(set(idx[0].tolist())) == GK and all(0 <= i < GE for i in idx[0].tolist())
    want, _ = _truth(EXTREME_ROWS[name], cr._SOFTMAX_THEN_TOPK, norm, dtype)
    got = torch.sort(w[0].double(), descending=True).values
    _assert_weights(got, cr._SOFTMAX_THEN_TOPK, norm, want, 1e-5, 1e-7, f"_ref_epilogue norm={norm} {name}")


@pytest.mark.parametrize("name", ROW_IDS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_fused_epilogues_select_on_logits_reference_keeps_an_extreme_row_finite(name, dtype):
    x = torch.tensor([EXTREME_ROWS[name]], dtype=dtype)
    first, w, idx = rep._ref_topk_softmax(x, GK)
    assert len(set(idx[0].tolist())) == GK
    want, _ = _truth(EXTREME_ROWS[name], cr._TOPK_THEN_SOFTMAX, False, dtype)
    got = torch.sort(w[0].double(), descending=True).values
    _assert_weights(got, cr._TOPK_THEN_SOFTMAX, False, want, 1e-5, 1e-7, f"_ref_topk_softmax {name}")


@pytest.mark.parametrize("name", ROW_IDS)
@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("norm", [0, 1])
def test_the_native_cpu_epilogue_keeps_an_extreme_row_finite(name, mode, norm):
    """The host router's one-call epilogue (bf16 weights out), when this install can build the CPU library."""
    lib = cr._native_lib()
    if lib is None:
        pytest.skip("the kernel package's CPU library is not buildable here")
    logits = np.ascontiguousarray(np.array([EXTREME_ROWS[name]], dtype=np.float32))
    idx = np.zeros((1, GK), dtype=np.int64)
    wts = np.zeros((1, GK), dtype=np.uint16)
    lib.gnf4_route_epilogue_bf16(ctypes.c_void_p(logits.ctypes.data), 1, GE, GK, mode, norm,
                                 ctypes.c_void_p(idx.ctypes.data), GK, ctypes.c_void_p(wts.ctypes.data), GK)
    kind = cr._SOFTMAX_THEN_TOPK if mode == 0 else cr._TOPK_THEN_SOFTMAX
    want, order = _truth(EXTREME_ROWS[name], kind, bool(norm))
    assert idx[0].tolist() == order.tolist()
    w = torch.from_numpy(wts.view(np.int16).copy()).view(torch.bfloat16)
    # the store rounds fp32 weights to bf16: half an ulp is 2**-9 relative
    _assert_weights(w, kind, bool(norm), want, 2 ** -7, 2 ** -12, f"native mode={mode} norm={norm} {name}")


#: The upstream routers whose forward the eager path (and any row count above the fused decode cap) runs:
#: (module, class, config class, config arguments).
_UPSTREAM = {
    "qwen3_moe": ("qwen3_moe", "Qwen3MoeTopKRouter", "Qwen3MoeConfig",
                  dict(hidden_size=GH, num_experts=GE, num_experts_per_tok=GK, norm_topk_prob=True)),
    "olmoe": ("olmoe", "OlmoeTopKRouter", "OlmoeConfig",
              dict(hidden_size=GH, num_experts=GE, num_experts_per_tok=GK, norm_topk_prob=True)),
    "gpt_oss": ("gpt_oss", "GptOssTopKRouter", "GptOssConfig",
                dict(hidden_size=GH, num_local_experts=GE, num_experts_per_tok=GK)),
    "mixtral": ("mixtral", "MixtralTopKRouter", "MixtralConfig",
                dict(hidden_size=GH, num_local_experts=GE, num_experts_per_tok=GK)),
    "granitemoe": ("granitemoe", "GraniteMoeTopKRouter", "GraniteMoeConfig",
                   dict(hidden_size=GH, num_local_experts=GE, num_experts_per_tok=GK)),
}
#: Two groupings. With one group the sigmoid router selects the SAME experts a softmax-then-top-k router would
#: (a sigmoid is monotonic), so only the weights tell the two functions apart.
_DEEPSEEK_V3 = [("deepseek_v3", "DeepseekV3TopkRouter", "DeepseekV3Config",
                 dict(hidden_size=GH, num_local_experts=GE, n_routed_experts=GE, num_experts_per_tok=GK,
                      n_group=groups, topk_group=1, norm_topk_prob=True)) for groups in (1, 2)]


def _upstream_router(spec):
    modname, cls, cfgname, kw = spec
    transformers = pytest.importorskip("transformers")
    try:
        module = importlib.import_module(f"transformers.models.{modname}.modeling_{modname}")
    except ImportError:
        pytest.skip(f"this transformers has no {modname}")
    if not hasattr(module, cls) or not hasattr(transformers, cfgname):
        pytest.skip(f"this transformers has no {cls}")
    return getattr(module, cls)(getattr(transformers, cfgname)(**kw)).eval()


def _forced(router, row, dtype):
    """``router``'s weights on a token whose logits are exactly ``row`` (as ``dtype`` stores them): the row sits
    in the weight's first column and the token is the first basis vector."""
    with torch.no_grad():
        router.float()
        router.weight.zero_()
        router.weight[:, 0] = torch.tensor(row)
        if getattr(router, "bias", None) is not None:
            router.bias.zero_()
        router.to(dtype)
        hidden = torch.zeros(1, GH, dtype=dtype)
        hidden[0, 0] = 1.0
        out = router(hidden)
    pos = rep._out_positions(out)
    assert pos is not None, "a router returns (first, weights, index) in some order"
    return out[pos[1]], out[pos[2]]


@pytest.mark.parametrize("family", sorted(_UPSTREAM))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("name", ROW_IDS)
def test_the_upstream_routers_this_package_serves_keep_an_extreme_row_finite(family, dtype, name):
    router = _upstream_router(_UPSTREAM[family])
    w, idx = _forced(router, EXTREME_ROWS[name], dtype)
    assert torch.isfinite(w.float()).all(), f"{family} {dtype}: {w.tolist()}"
    assert len(set(idx[0].tolist())) == GK
    # every one of these renormalises or softmaxes over the k selected; bf16 weights carry half an ulp each
    assert abs(float(w.double().sum()) - 1.0) <= 2 ** -6, f"{family} {dtype}: weights sum to {float(w.double().sum())}"


def _randomised(router, seed=4242):
    with torch.no_grad():
        g = torch.Generator().manual_seed(seed)
        router.weight.copy_(torch.randn(router.weight.shape, generator=g))
    return router


def test_a_sigmoid_normalised_router_is_never_fused_as_a_softmax():
    """The DeepSeek-V3-lineage router is the sigmoid-over-sum form. Upstream guards its denominator, so an extreme
    row is finite there; what this package owes is never to replace that function with a softmax epilogue. The
    semantic probe must refuse every structural candidate, and the host router must not list the class. The same
    probe licenses a softmax router of the same shape, so the refusal is the probe's and not a broken fixture."""
    softmax_router = _randomised(_upstream_router(_UPSTREAM["qwen3_moe"]))
    cands = rep._structural(softmax_router)
    assert cands and any(rep._probe_matches(softmax_router, kind, dict(spec)) for kind, spec in cands)

    for spec_v3 in _DEEPSEEK_V3:
        router = _randomised(_upstream_router(spec_v3))
        assert type(router).__name__ not in cr._ROUTER_KINDS
        cands = rep._structural(router)
        # The refusal under test is the PROBE's. Were the structural match to stop offering this module at all, the
        # loop below would pass over nothing; that would be a different (and also safe) refusal, and this says so.
        assert cands, "the structural match no longer offers the sigmoid router: the probe is not being exercised"
        assert {kind for kind, _ in cands} == {"softmax_topk", "topk_softmax"}, cands
        for kind, spec in cands:
            assert not rep._probe_matches(router, kind, dict(spec)), f"a sigmoid-normalised gate was licensed as {kind}"
        for name in ROW_IDS:
            w, _ = _forced(router, EXTREME_ROWS[name], torch.float32)
            assert torch.isfinite(w.float()).all(), name


# ------------------------------------------------- B: a second reader's view --
BE, BH, BI, BT, BK = 6, 128, 64, 5, 2


def _routing(seed, tokens=BT, experts=BE, k=BK):
    g = torch.Generator().manual_seed(seed)
    idx = torch.stack([torch.randperm(experts, generator=g)[:k] for _ in range(tokens)])
    return idx, torch.softmax(torch.randn(tokens, k, generator=g), dim=-1)


def _stock(dtype):
    from experts4bit_qlora import Experts4bit
    g = torch.Generator().manual_seed(51990)
    require_quantize("cpu")
    return Experts4bit.from_float(torch.randn(BE, 2 * BI, BH, generator=g) * 0.05,
                                  torch.randn(BE, BH, BI, generator=g) * 0.05, quant_type="nf4", compute_dtype=dtype)


def _gptoss(dtype):
    from experts4bit_qlora.arch.gptoss import GptOssExperts4bit
    g = torch.Generator().manual_seed(51991)
    require_quantize("cpu")
    return GptOssExperts4bit.from_gptoss(
        torch.randn(BE, BH, 2 * BI, generator=g) * 0.05, torch.randn(BE, 2 * BI, generator=g) * 0.05,
        torch.randn(BE, BI, BH, generator=g) * 0.05, torch.randn(BE, BH, generator=g) * 0.05, quant_type="nf4",
        compute_dtype=dtype)


def _deepseek_v4(dtype):
    from experts4bit_qlora.arch.deepseek_v4 import _DeepseekV4ForwardMixin
    g = torch.Generator().manual_seed(51992)
    require_quantize("cpu")
    return _DeepseekV4ForwardMixin.from_deepseek_v4(
        torch.randn(BE, 2 * BI, BH, generator=g) * 0.05, torch.randn(BE, BH, BI, generator=g) * 0.05, limit=2.0,
        quant_type="nf4", compute_dtype=dtype)


def _lora(dtype):
    """A trained-looking adapter (B is not zero), so the forward runs its own per-expert loop. The other branch,
    a fresh adapter handing the call to an attached engine, is covered over the hybrid tier below."""
    from experts4bit_qlora import ExpertsLoRA
    mod = ExpertsLoRA(_stock(dtype), r=2, alpha=4, dtype=dtype)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=torch.Generator().manual_seed(7)) * 0.02)
    assert not mod._adapter_is_zero()
    return mod


def _cold(dtype):
    from experts4bit_qlora import enable_cold_engine
    mod = _stock(dtype)
    assert enable_cold_engine(mod, hot_sets=[[]], device="cpu") == 1
    return mod


_FORWARDS = {"stock": _stock, "gpt_oss": _gptoss, "deepseek_v4": _deepseek_v4, "lora": _lora, "cold_engine": _cold}


def _storage(t):
    return t.untyped_storage().data_ptr()


def _assert_inputs_survive(forward, hidden, idx, wts, what):
    """Run ``forward`` twice with a reader holding ``hidden``: the inputs keep their bytes, the output owns its
    storage, and the second call (what a shared expert reading the same buffer would be fed) repeats the first."""
    kept = hidden.clone(), idx.clone(), wts.clone()
    with torch.no_grad():
        first = forward(hidden, idx, wts)
        assert torch.equal(hidden, kept[0]), f"{what}: the forward wrote the hidden-state buffer it was handed"
        assert torch.equal(idx, kept[1]) and torch.equal(wts, kept[2]), f"{what}: the forward wrote its routing"
        second = forward(hidden, idx, wts)
    assert _storage(first) not in {_storage(hidden), _storage(wts)}, f"{what}: the output aliases an input"
    assert torch.isfinite(first.float()).all() and float(first.float().abs().max()) > 0
    assert torch.equal(first, second), f"{what}: a second read of the same input saw another function"
    assert torch.equal(hidden, kept[0])


@pytest.mark.parametrize("which", sorted(_FORWARDS))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens", [1, BT])
def test_an_experts_forward_never_writes_its_input_or_returns_its_storage(which, dtype, tokens):
    """The input arrives in the module's compute dtype, so the forward's own cast is the caller's tensor. One
    token is its own case: a single decode row takes a different branch in several of these forwards."""
    pytest.importorskip("bitsandbytes")
    mod = _FORWARDS[which](dtype).eval()
    g = torch.Generator().manual_seed(3)
    hidden = (torch.randn(tokens, BH, generator=g) * 0.5).to(dtype)
    idx, wts = _routing(11, tokens=tokens)
    _assert_inputs_survive(mod, hidden, idx, wts.to(dtype), f"{which} {dtype} tokens={tokens}")


# ----------------------------------------------- C: placement, on the CPU --
TIER_DTYPES = [torch.bfloat16, torch.float32]


def _tier_module():
    """test_hybrid's geometry, quantised from fp32 weights: the per-block absmax is then NOT exactly representable
    in bf16, so an engine that narrows it on one tier changes that tier's arithmetic (with test_hybrid's own
    bf16-cast weights every absmax is bf16-exact and a narrowing is invisible)."""
    import test_hybrid as th

    from experts4bit_qlora import Experts4bit
    g = torch.Generator().manual_seed(20261130)
    require_quantize("cpu")
    return Experts4bit.from_float(torch.randn(th.E, 2 * th.INTER, th.H, generator=g) * 0.05,
                                  torch.randn(th.E, th.H, th.INTER, generator=g) * 0.05, has_gate=True,
                                  activation=torch.nn.functional.silu, quant_type="nf4",
                                  compute_dtype=torch.bfloat16)


@pytest.fixture
def cpu_tier(tmp_path, monkeypatch):
    """The real hybrid tier on the CPU: one layer of eight NF4 experts baked to an arena, the cold tier's landing
    buffer unpinned (pinned host memory needs a driver), and the GPU kernel replaced by a refusal, since no row
    here may take it. Returns ``serve(vram, dram, nvme, hot_rows) -> model``."""
    pytest.importorskip("bitsandbytes", reason="Experts4bit quantization needs bnb")
    nvme_arena = pytest.importorskip("nvme_arena", reason="needs the kernel package's N-series")
    nvme_residency = pytest.importorskip("nvme_residency")
    pytest.importorskip("cpu_grouped")
    pytest.importorskip("cold_cpu_view", reason="needs a kernel package carrying the cold CPU destination")
    import test_hybrid as th

    from experts4bit_qlora.engines import hot_residency as hr
    from experts4bit_qlora.engines import hybrid as hy
    from experts4bit_qlora.engines.nvme_experts import NF4_SEGMENTS

    mod = _tier_module()
    n1, k1 = mod._gate_up_shape
    n2, k2 = mod._down_shape
    payload = {"nf4.gate_up_blocks": mod.gate_up_proj.view(th.E, n1, k1 // 2),
               "nf4.gate_up_absmax": mod.gate_up_absmax.view(th.E, n1, k1 // 64).float(),
               "nf4.down_blocks": mod.down_proj.view(th.E, n2, k2 // 2),
               "nf4.down_absmax": mod.down_absmax.view(th.E, n2, k2 // 64).float()}
    dt = {torch.uint8: "U8", torch.float32: "F32"}
    tensors = {f"model.layers.{th.LAYER}.mlp.experts.{e}.{kind}": (tuple(t.shape), dt[t.dtype], t.numpy().tobytes())
               for kind, stack in payload.items() for e, t in ((e, stack[e].contiguous().cpu()) for e in range(th.E))}
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "model.safetensors").write_bytes(th._st_bytes(tensors))
    path = str(tmp_path / "m.arena")
    nvme_arena.bake_expert_tensors(str(snap), path, name_template="model.layers.{layer}.mlp.experts.{expert}.{kind}",
                                   kinds=tuple(NF4_SEGMENTS.values()), align=4096, log=lambda *a: None)

    real = nvme_residency.ColdTier

    class CpuTier(real):
        def __init__(self, *a, **k):
            k["pinned"] = False
            super().__init__(*a, **k)

    def _no_gpu_kernel(*a, **k):
        raise AssertionError("a row reached the GPU kernel: this sweep varies CPU placements only")

    monkeypatch.setattr(nvme_residency, "ColdTier", CpuTier)
    monkeypatch.setattr(hr, "_fused_over_stack", _no_gpu_kernel)
    served = []

    def serve(vram, dram, nvme, hot_rows, adapter=False):
        mod = _tier_module()
        if adapter:
            from experts4bit_qlora import ExpertsLoRA
            mod = ExpertsLoRA(mod, r=2, alpha=4)
        model = th._Wrap(mod.eval())
        assert hy.enable_hybrid_tier(model, path, th._manifest(vram, dram, nvme), hot_rows=hot_rows, device="cpu",
                                     verbose=False, cold_dest="cpu") == 1
        served.append(model)
        return model

    yield serve
    for model in served:
        hy.disable_hybrid_tier(model)


def _run(model, hidden, idx, wts):
    with torch.no_grad():
        return model.experts(hidden, idx, wts)


def _cold_stats(model):
    from experts4bit_qlora.engines.hybrid import cold_stats
    return cold_stats(model)


#: (DRAM experts, NVMe experts): every expert of the layer is on one of the two CPU-executed tiers.
PLACEMENTS = {
    "all_dram": (list(range(8)), []),
    "all_nvme": ([], list(range(8))),
    "low_half_dram": ([0, 1, 2, 3], [4, 5, 6, 7]),
    "high_half_dram": ([4, 5, 6, 7], [0, 1, 2, 3]),
    "interleaved": ([0, 2, 4, 6], [1, 3, 5, 7]),
    "one_nvme": ([0, 1, 2, 3, 4, 5, 6], [7]),
    "one_dram": ([3], [0, 1, 2, 4, 5, 6, 7]),
}


def _sweep_inputs(dtype):
    """A FRESH copy of the sweep's inputs on every call. Each forward below is handed its own copy and never one
    that has been through an engine, and what a forward left behind is compared with a copy no forward has seen:
    a reference cloned from a tensor an engine already wrote would carry an idempotent in-place write with it.
    An fp32 hidden state keeps the output in fp32, where no final rounding to bf16 can hide a difference."""
    import test_hybrid as th
    assert (th.E, th.K) == (8, 2), "the placements below are written for 8 experts, top-2"
    g = torch.Generator().manual_seed(2611)
    idx = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [7, 0], [3, 4]])     # every expert is routed
    hidden = (torch.randn(idx.shape[0], th.H, generator=g) * 0.3).to(dtype)
    wts = torch.rand(idx.shape[0], th.K, generator=g).to(dtype)
    return hidden, idx, wts


def _assert_untouched(used, pristine, what):
    for name, a, b in zip(("hidden state", "routing indices", "routing weights"), used, pristine):
        assert torch.equal(a, b), f"{what}: the forward wrote the {name} it was handed"


def test_the_arenas_absmax_is_not_exactly_representable_in_bf16():
    """Calibrates the fixture: without this an absmax narrowed to bf16 on one tier would compare equal."""
    pytest.importorskip("bitsandbytes")
    mod = _tier_module()
    for a in (mod.gate_up_absmax.float(), mod.down_absmax.float()):
        assert bool((a.to(torch.bfloat16).float() != a).any())


@pytest.mark.parametrize("dtype", TIER_DTYPES)
def test_the_all_dram_placement_is_the_stock_forward_within_bf16(cpu_tier, dtype):
    """Anchors the sweep: bitwise agreement among placements means nothing if they agree on the wrong numbers."""
    import test_hybrid as th
    ref = _run(th._Wrap(_tier_module()), *_sweep_inputs(dtype)).float()
    got = _run(cpu_tier([], *PLACEMENTS["all_dram"], hot_rows=8), *_sweep_inputs(dtype)).float()
    assert float(ref.abs().max()) > 0
    assert float((got - ref).abs().max() / ref.abs().max()) < 2e-2


@pytest.mark.parametrize("placement", sorted(set(PLACEMENTS) - {"all_dram"}))
@pytest.mark.parametrize("dtype", TIER_DTYPES)
def test_a_cpu_placement_is_bitwise_the_all_dram_placement(cpu_tier, placement, dtype):
    """Same token rows, same routing, same row count: only where each expert lives changes."""
    pristine = _sweep_inputs(dtype)
    base_in, got_in = _sweep_inputs(dtype), _sweep_inputs(dtype)
    base = _run(cpu_tier([], *PLACEMENTS["all_dram"], hot_rows=8), *base_in)
    dram, nvme = PLACEMENTS[placement]
    model = cpu_tier([], dram, nvme, hot_rows=8)
    got = _run(model, *got_in)
    st = _cold_stats(model)
    cold_rows = int(torch.isin(pristine[1], torch.tensor(nvme)).sum())
    assert cold_rows > 0 and st["cold_rows_cpu"] == cold_rows, "the NVMe-placed rows did run from the cold tier"
    assert st["cold_rows_gpu"] == 0
    assert got.dtype == dtype
    assert torch.equal(got, base), f"{placement}: an expert's output depends on which CPU tier holds it"
    _assert_untouched(base_in, pristine, "hybrid tier all_dram")
    _assert_untouched(got_in, pristine, f"hybrid tier {placement}")
    # and with a reader holding the buffer across two calls, on inputs no engine has seen
    _assert_inputs_survive(model.experts, *_sweep_inputs(dtype), f"hybrid tier {placement}")


def test_a_fresh_adapter_over_the_tier_is_the_tier_and_keeps_its_input(cpu_tier):
    """An untrained adapter under no-grad eval hands the call to the engine attached to its base: the same bytes
    as the bare tier at the same placement, and the caller's buffer untouched on that branch too. Stated at the
    module's compute dtype only: the adapter hands its base a compute-dtype copy of the hidden state, so with a
    wider hidden state the delegated output is rounded through the compute dtype and the bare tier's is not."""
    dtype = torch.bfloat16
    pristine = _sweep_inputs(dtype)
    dram, nvme = PLACEMENTS["interleaved"]
    base = _run(cpu_tier([], dram, nvme, hot_rows=8), *_sweep_inputs(dtype))
    model = cpu_tier([], dram, nvme, hot_rows=8, adapter=True)
    with torch.no_grad():
        assert model.experts._delegate_to_base(), "a fresh adapter over an attached engine delegates"
    got_in = _sweep_inputs(dtype)
    assert torch.equal(_run(model, *got_in), base)
    _assert_untouched(got_in, pristine, "fresh adapter over the hybrid tier")
    _assert_inputs_survive(model.experts, *_sweep_inputs(dtype), "fresh adapter over the hybrid tier")


def _eviction_steps(dtype):
    import test_hybrid as th
    g = torch.Generator().manual_seed(70636)
    routings = [[[0, 1], [2, 3]], [[4, 5], [6, 7]], [[0, 1], [2, 3]], [[5, 2], [7, 0]]]
    return [((torch.randn(2, th.H, generator=g) * 0.3).to(dtype), torch.tensor(ids),
             torch.rand(2, th.K, generator=g).to(dtype)) for ids in routings]


@pytest.mark.parametrize("dtype", TIER_DTYPES)
def test_eviction_under_a_small_hot_rows_never_changes_the_output(cpu_tier, dtype):
    """Every expert on NVMe and a tier of four rows: steps whose routings share no expert force the tier to evict
    and re-read, and each step is bitwise the same step served with every expert resident in DRAM."""
    pristine = _eviction_steps(dtype)
    want_in, got_in = _eviction_steps(dtype), _eviction_steps(dtype)
    resident = cpu_tier([], *PLACEMENTS["all_dram"], hot_rows=8)
    want = [_run(resident, *s) for s in want_in]
    paged = cpu_tier([], *PLACEMENTS["all_nvme"], hot_rows=4)
    got = [_run(paged, *s) for s in got_in]
    st = _cold_stats(paged)
    assert st["cold_rows_cpu"] == 16 and st["evictions"] >= 8, st
    for n, (a, b) in enumerate(zip(got, want)):
        assert torch.equal(a, b), f"step {n}: a re-read expert computed something else"
        _assert_untouched(want_in[n], pristine[n], f"resident step {n}")
        _assert_untouched(got_in[n], pristine[n], f"paged step {n}")
    assert not torch.equal(got[0], got[1]), "the steps are different functions, so equality above is not vacuous"
