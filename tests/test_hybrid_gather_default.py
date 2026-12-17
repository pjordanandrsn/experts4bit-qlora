# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The default of ``E4B_HYBRID_TRAIN_GATHER`` is ``tokens`` (lane HTG, #2191; bench/htg/RESULTS-htg.md).

The arms themselves are compared in ``tests/test_hybrid_token_gather.py`` (Level 1), which this file borrows its
stand-in kernels and tier state from. Here: what an UNSET flag runs. It is ``tokens`` where the compute dtype is
bf16, fp16 or fp32, and ``rows`` for any other dtype, so the default never refuses a model that trained before the
change; an explicit ``tokens`` still refuses that dtype. Nothing here skips: the imports are plain.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experts4bit_qlora.engines import hybrid_train as ht  # noqa: E402
from test_hybrid_token_gather import (  # noqa: E402
    DTYPES, HID, TOKENS, _adapters, _bytes_equal, _params, _routing, _state, kernels,  # noqa: F401  (kernels: a fixture)
)

ENV = "E4B_HYBRID_TRAIN_GATHER"


def _inputs(cd, hidden_dtype=None, k=8, kind="three_bus"):
    st, masks = _state(cd)
    g = torch.Generator().manual_seed(11)
    lora = _adapters(g)
    hidden = torch.randn(TOKENS, HID, generator=g).to(hidden_dtype or cd)
    idx = _routing(kind, k, masks, g)
    weights = torch.rand(TOKENS, k, generator=g).to(hidden_dtype or cd)
    upstream = torch.randn(TOKENS, HID, generator=g).to(hidden_dtype or cd)
    return st, lora, hidden, idx, weights, upstream


def _call(st, lora, hidden, idx, weights, upstream, *gather):
    """One forward and backward. ``gather`` is empty for the default, else the arm's name."""
    stats = {"train_forward_calls": 0, "token_gather_calls": 0}
    for p in _params(lora):
        p.grad = None
    x = hidden.clone().requires_grad_()
    out = ht._train_forward(st, lora, x, idx, weights, *(gather + (stats,) if gather else (None, stats)))
    out.backward(upstream)
    return out.detach(), x.grad.clone(), [p.grad.clone() for p in _params(lora)], stats


def test_the_setting_is_none_when_unset_and_the_mode_is_tokens(monkeypatch):
    for value in (None, "", "  "):
        if value is None:
            monkeypatch.delenv(ENV, raising=False)
        else:
            monkeypatch.setenv(ENV, value)
        assert ht._gather_setting() is None and ht._gather_mode() == "tokens"
    for value in ("rows", "tokens", " rows "):
        monkeypatch.setenv(ENV, value)
        assert ht._gather_setting() == value.strip() == ht._gather_mode()
    monkeypatch.setenv(ENV, "token")
    with pytest.raises(ValueError, match=r"use 'tokens' \(the default\) or 'rows'"):
        ht._gather_setting()
    with pytest.raises(ValueError, match=ENV):
        ht._gather_mode()
    assert ht._GATHER_DEFAULT == "tokens" and set(ht._GATHER_MODES) == {"rows", "tokens"}


@pytest.mark.parametrize("dtype", DTYPES + (torch.float64, torch.int32), ids=lambda d: str(d).split(".")[-1])
def test_resolve_gather(dtype):
    supported = dtype in DTYPES
    assert ht._resolve_gather(None, dtype) == ("tokens" if supported else "rows")      # unset never refuses
    assert ht._resolve_gather("rows", dtype) == "rows"
    assert ht._resolve_gather("tokens", dtype) == "tokens"     # asked for by name: the refusal is the caller's


@pytest.mark.parametrize("cd", DTYPES, ids=lambda d: str(d).split(".")[-1])
def test_the_default_is_the_tokens_arm_byte_for_byte(kernels, cd):  # noqa: F811
    """Unset runs exactly what ``tokens`` runs: output, input gradient and adapter gradients are the same bytes, the
    composed index is taken on the call, and the stats record the mode."""
    args = _inputs(cd)
    out_d, gin_d, ad_d, stats_d = _call(*args)
    out_t, gin_t, ad_t, stats_t = _call(*args, "tokens")
    out_r, gin_r, _ad_r, stats_r = _call(*args, "rows")
    assert _bytes_equal(out_d, out_t) and _bytes_equal(gin_d, gin_t)
    assert all(_bytes_equal(a, b) for a, b in zip(ad_d, ad_t))
    assert stats_d == {"train_forward_calls": 1, "token_gather_calls": 1, "gather": "tokens"}
    assert stats_t == {"train_forward_calls": 1, "token_gather_calls": 1}       # a named arm leaves the mode alone
    assert stats_r == {"train_forward_calls": 1, "token_gather_calls": 0}
    assert _bytes_equal(out_d, out_r)                                           # Level 1: the forward is the same bytes
    if cd is not torch.float32:
        assert not _bytes_equal(gin_d, gin_r), "the default took the rows fold of the input gradient"


def test_unset_keeps_rows_for_a_dtype_tokens_refuses(kernels):  # noqa: F811
    """float64 trained under ``rows`` before the default moved. Unset, it still does, and the stats say so; an explicit
    ``tokens`` still refuses it by name."""
    args = _inputs(None, hidden_dtype=torch.float64, k=2, kind="hot_only")     # the module declares no compute dtype
    out_d, gin_d, ad_d, stats_d = _call(*args)
    out_r, gin_r, ad_r, _stats_r = _call(*args, "rows")
    assert out_d.dtype == torch.float64 and torch.equal(out_d, out_r) and torch.equal(gin_d, gin_r)
    assert all(torch.equal(a, b) for a, b in zip(ad_d, ad_r))
    assert stats_d == {"train_forward_calls": 1, "token_gather_calls": 0, "gather": "rows"}
    with pytest.raises(TypeError, match="or set it to rows"):
        _call(*args, "tokens")


def test_the_refusal_names_both_ways_out():
    with pytest.raises(TypeError) as err:
        ht._refuse_token_dtype(torch.float64, "at enable time (module 3)")
    text = str(err.value)
    assert "E4B_HYBRID_TRAIN_GATHER=tokens at enable time (module 3)" in text and "bf16, fp16 or fp32" in text
    assert "Unset E4B_HYBRID_TRAIN_GATHER, or set it to rows" in text


# --------------------------------------------------------------------------- #
# through the shipped enable_hybrid_train, over a stand-in tier
# --------------------------------------------------------------------------- #

E_, H_, I_, K_ = 8, 16, 16, 2


def _enabled(monkeypatch, compute_dtype):
    """One ``Experts4bit`` under an ``ExpertsLoRA`` with the shipped training seam on, every expert on the hot bus.
    Only the tier is stood in for (``tests/test_htg_measure_smoke.py``'s, over dense stacks)."""
    import test_htg_measure_smoke as smoke
    from experts4bit_qlora import Experts4bit
    from experts4bit_qlora.engines import hybrid
    from experts4bit_qlora.engines.hot_residency import target_modules
    from experts4bit_qlora.lora import ExpertsLoRA

    g = torch.Generator().manual_seed(7)
    gate_up = torch.randn(E_, 2 * I_, H_, generator=g) * 0.05
    down = torch.randn(E_, H_, I_, generator=g) * 0.05
    base = Experts4bit(num_experts=E_, hidden_dim=H_, intermediate_dim=I_, has_gate=True,
                       activation=torch.nn.functional.silu, compute_dtype=compute_dtype, quant_type="nf4",
                       blocksize=H_, device="meta")
    model = torch.nn.Sequential(ExpertsLoRA(base, r=2, alpha=4, dtype=torch.float32))

    def tier(model, arena_path, manifest, **kw):
        mods = target_modules(model)
        for mod in mods:
            mod._e4b_hot_ref = mod.forward
            mod._hot_residency = smoke._SmokeTier(mod, gate_up, down, list(range(E_)), [], 1)
        return len(mods)

    monkeypatch.setattr(hybrid, "enable_hybrid_tier", tier)
    assert ht.enable_hybrid_train(model, "arena", {}) == 1
    return model


def _train_once(model, dtype):
    g = torch.Generator().manual_seed(9)
    hidden = torch.randn(4, H_, generator=g).to(dtype).requires_grad_()
    idx = torch.stack([torch.randperm(E_, generator=g)[:K_] for _ in range(4)])
    weights = torch.rand(4, K_, generator=g).to(dtype)
    out = model[0](hidden, idx, weights)
    out.float().sum().backward()
    return out


@pytest.mark.parametrize("flag,compute_dtype,gather,source", [
    (None, torch.bfloat16, "tokens", "default"),
    (None, torch.float32, "tokens", "default"),
    (None, torch.float64, "rows", "default"),              # unset never refuses: this dtype keeps rows
    ("rows", torch.bfloat16, "rows", ENV),
    ("tokens", torch.bfloat16, "tokens", ENV),
])
def test_enable_resolves_the_default_per_module(kernels, monkeypatch, flag, compute_dtype, gather, source):  # noqa: F811
    if flag is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, flag)
    model = _enabled(monkeypatch, compute_dtype)
    assert ht.hybrid_train_stats(model) == [{"gather": gather, "gather_source": source, "train_forward_calls": 0,
                                             "token_gather_calls": 0}]
    out = _train_once(model, compute_dtype)
    assert out.requires_grad and out.dtype == compute_dtype
    assert ht.hybrid_train_stats(model) == [{"gather": gather, "gather_source": source, "train_forward_calls": 1,
                                             "token_gather_calls": 1 if gather == "tokens" else 0}]


def test_an_explicit_tokens_still_refuses_at_enable_time(kernels, monkeypatch):  # noqa: F811
    monkeypatch.setenv(ENV, "tokens")
    from experts4bit_qlora.engines import hybrid
    monkeypatch.setattr(hybrid, "disable_hybrid_tier", lambda model: 0)
    with pytest.raises(TypeError, match=r"at enable time \(module 0\).*or set it to rows"):
        _enabled(monkeypatch, torch.float64)
