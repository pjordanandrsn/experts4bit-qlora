"""The package's fp32 router (``experts4bit_qlora/engines/fp32_router.py``, #2296): off unless enabled, the same bytes as
lane FRL's bench switch (``bench/frl/frl_router.py``) on every family it covers, restorable, outside the module tree."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "frl"))

import frl_router as FR  # noqa: E402



@pytest.fixture(autouse=True)
def no_kernels(monkeypatch):
    """The CI image installs the ``kernels`` package, which the bench switch refuses outright (its registration's rule);
    as tests/test_frl_router.py does, a None entry makes ``import kernels`` raise ImportError for these tests only."""
    monkeypatch.setitem(sys.modules, "kernels", None)

from experts4bit_qlora.engines import fp32_router as F  # noqa: E402

TOKENS, HIDDEN = 11, 32


def _family(name):
    from transformers import (MixtralConfig, MixtralForCausalLM, OlmoeConfig, OlmoeForCausalLM, Qwen3MoeConfig,
                              Qwen3MoeForCausalLM)
    common = dict(vocab_size=64, hidden_size=HIDDEN, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, eos_token_id=0, bos_token_id=0, pad_token_id=0)
    if name == "olmoe":
        return OlmoeForCausalLM, OlmoeConfig(num_experts=8, num_experts_per_tok=2, **common)
    if name == "qwen3":
        return Qwen3MoeForCausalLM, Qwen3MoeConfig(num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1,
                                                    mlp_only_layers=[], moe_intermediate_size=32, **common)
    return MixtralForCausalLM, MixtralConfig(num_local_experts=8, num_experts_per_tok=2, **common)


FAMILIES = ("olmoe", "qwen3", "mixtral")


def _model(name, seed=0):
    cls, cfg = _family(name)
    torch.manual_seed(seed)
    return cls(cfg).to(torch.bfloat16).eval()


def _inputs(seed=7):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(TOKENS, HIDDEN, generator=gen).to(torch.bfloat16)


def _outputs(model, x):
    return [model.model.layers[la].mlp.gate(x) for la in range(len(model.model.layers))]


def _same(a, b):
    return all(t.dtype == u.dtype and torch.equal(t, u) for oa, ob in zip(a, b) for t, u in zip(oa, ob))


@pytest.mark.parametrize("family", FAMILIES)
def test_off_unless_enabled(family):
    m = _model(family)
    for _, g in F.routers(m):
        assert F.STATE not in vars(g) and "forward" not in vars(g)
    assert F.fp32_router_calls(m) == [None, None]


@pytest.mark.parametrize("family", FAMILIES)
def test_the_same_bytes_as_frls_bench_switch(family):
    pkg, frl = _model(family), _model(family)
    rec = F.enable_fp32_router(pkg)
    FR.enable_fp32_router(frl)
    x = _inputs()
    with torch.no_grad():
        a, b = _outputs(pkg, x), _outputs(frl, x)
    assert _same(a, b)
    assert a[0][0].dtype == torch.float32                                  # the logits are fp32
    want = torch.float32 if family == "mixtral" else torch.bfloat16
    assert a[0][1].dtype == want and rec["weights_dtype"] == str(want)    # the stock weights dtype is kept


@pytest.mark.parametrize("family", FAMILIES)
def test_the_input_gradient_is_frls(family):
    pkg, frl = _model(family), _model(family)
    F.enable_fp32_router(pkg)
    FR.enable_fp32_router(frl)
    xa, xb = _inputs().requires_grad_(True), _inputs().requires_grad_(True)
    for m, x in ((pkg, xa), (frl, xb)):
        logits, weights, _ = m.model.layers[0].mlp.gate(x)
        (logits.float().square().sum() + weights.float().sum()).backward()
    assert torch.equal(xa.grad, xb.grad)
    for _, g in F.routers(pkg):
        assert vars(g)[F.STATE].copy.weight.grad is None and not vars(g)[F.STATE].copy.weight.requires_grad


@pytest.mark.parametrize("family", FAMILIES)
def test_disable_restores_the_stock_router(family):
    m = _model(family)
    x = _inputs()
    with torch.no_grad():
        stock = _outputs(m, x)
        F.enable_fp32_router(m)
        on = _outputs(m, x)
        assert F.disable_fp32_router(m) == 2
        back = _outputs(m, x)
    assert _same(stock, back) and not _same(stock, on)
    for _, g in F.routers(m):
        assert F.STATE not in vars(g) and "forward" not in vars(g)
    assert F.disable_fp32_router(m) == 0                                   # idempotent


def test_the_copy_is_outside_the_module_tree():
    m = _model("olmoe")
    params = {n: p.data_ptr() for n, p in m.named_parameters()}
    keys = list(m.state_dict())
    mods = [n for n, _ in m.named_modules()]
    F.enable_fp32_router(m)
    assert {n: p.data_ptr() for n, p in m.named_parameters()} == params
    assert list(m.state_dict()) == keys and [n for n, _ in m.named_modules()] == mods


def test_calls_are_counted():
    m = _model("olmoe")
    F.enable_fp32_router(m)
    with torch.no_grad():
        _outputs(m, _inputs())
        m.model.layers[1].mlp.gate(_inputs())
    assert F.fp32_router_calls(m) == [1, 2]


def test_it_refuses_a_second_enable_a_hooked_router_and_a_replaced_class_forward(monkeypatch):
    m = _model("olmoe")
    F.enable_fp32_router(m)
    with pytest.raises(F.Fp32RouterError, match="already rebound"):
        F.enable_fp32_router(m)
    h = _model("olmoe")
    h.model.layers[1].mlp.gate.register_forward_hook(lambda *a: None)
    with pytest.raises(F.Fp32RouterError, match="carries a hook"):
        F.enable_fp32_router(h)
    k = _model("olmoe")
    cls = type(k.model.layers[0].mlp.gate)

    def kernel_forward(self, hidden_states):          # stands in for a hub kernel installed on the class
        raise AssertionError("never called")
    kernel_forward.__module__ = "kernels.layer"
    monkeypatch.setattr(cls, "forward", kernel_forward)
    with pytest.raises(F.Fp32RouterError, match="replaced forward"):
        F.enable_fp32_router(k)


def test_it_refuses_a_model_without_mlp_gate_routers():
    class Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])

    class Outer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()

    with pytest.raises(F.Fp32RouterError, match="mlp.gate"):
        F.enable_fp32_router(Outer())


def test_the_bench_comparison_kills_a_router_that_skips_the_upcast(monkeypatch):
    """A mutant that feeds the copy the bf16 hidden state (no upcast) must fail the byte comparison above."""
    def mutant(state):
        def forward(hidden_states):
            logits, weights, idx = state.copy(hidden_states)
            return logits, weights.to(state.stock_dtype), idx
        return forward
    monkeypatch.setattr(F, "_rebound", mutant)
    pkg, frl = _model("olmoe"), _model("olmoe")
    F.enable_fp32_router(pkg)
    FR.enable_fp32_router(frl)
    x = _inputs()
    with torch.no_grad():
        try:
            same = _same(_outputs(pkg, x), _outputs(frl, x))
        except RuntimeError:                 # a dtype mismatch inside the copy also counts as caught
            same = False
    assert not same
