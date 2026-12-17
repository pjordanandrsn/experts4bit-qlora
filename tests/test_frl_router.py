# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane FRL's switch (bench/frl/frl_router.py, FRL-PREREG.md Stage 0), on a CPU, on tiny models of all four families
built by transformers' own classes from the pinned configs (tests/fixtures/topology_controls/, shrunk to a few layers
and tiny widths): Qwen3-30B-A3B, OLMoE, Mixtral and Qwen3.6.

- the copy runs the family's own router code, in fp32, and is the router's own class;
- the routing weights it hands on have the stock router's dtype (bf16, and fp32 for Mixtral);
- its fp32 logits, rounded to bf16, are within one bf16 ulp of the stock router's bf16 logits on the same input;
- the exactly-bf16 share is far under 1%, and a bf16 GEMM behind an fp32 cast (a mutant) fails that check, both in the
  switch's own evidence and in the reducer's binding;
- the probe leaves the global RNG untouched;
- the copy is in no module tree: absent from named_modules(), named_parameters(), state_dict() and router_param_ids();
- the input's gradient flows through the upcast; the copy's weight has none;
- the refusals: the kernels package, gradient checkpointing already on, a hook already on a router, a second switch.

The ``kernels`` package is made unimportable here, as on the box (transformers 5.18.0 does not install it; newer
transformers does): the switch refuses while it imports, and one test shows that refusal.
"""
import copy
import importlib.util
import json
import struct
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

REPO = Path(__file__).resolve().parents[1]
FRL = REPO / "bench" / "frl"
TOPOLOGY = REPO / "tests" / "fixtures" / "topology_controls"
FIXTURE = {"qwen3": "qwen3-30b-a3b", "olmoe": "olmoe-1b-7b-0924-instruct", "mixtral": "mixtral-8x7b-instruct-v0.1",
           "qwen36": "qwen3.6-35b-a3b"}
STOCK = {"qwen3": torch.bfloat16, "olmoe": torch.bfloat16, "mixtral": torch.float32, "qwen36": torch.bfloat16}
ROUTER = {"qwen3": "transformers.models.qwen3_moe.modeling_qwen3_moe:Qwen3MoeTopKRouter",
          "olmoe": "transformers.models.olmoe.modeling_olmoe:OlmoeTopKRouter",
          "mixtral": "transformers.models.mixtral.modeling_mixtral:MixtralTopKRouter",
          "qwen36": "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe:Qwen3_5MoeTopKRouter"}
FAMILIES = tuple(FIXTURE)
LAYERS, HIDDEN, TOKENS = 4, 64, 256


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def no_kernels(monkeypatch):
    """The box installs no ``kernels``: a None entry makes ``import kernels`` raise ImportError."""
    monkeypatch.setitem(sys.modules, "kernels", None)


@pytest.fixture(scope="module")
def fr():
    return _module("frl_router", FRL / "frl_router.py")


def tiny(family, seed=2224):
    """transformers' own class for the family's pinned config: LAYERS layers, tiny widths, the real expert and top-k
    counts, bf16, eval mode. Built under a fixed seed so every call builds the same weights."""
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(str(TOPOLOGY / FIXTURE[family]))
    cfg = getattr(cfg, "text_config", None) or cfg
    small = {"vocab_size": 128, "hidden_size": HIDDEN, "num_attention_heads": 2, "num_key_value_heads": 1,
             "intermediate_size": 64, "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
             "max_position_embeddings": 256, "linear_key_head_dim": 8, "linear_value_head_dim": 8,
             "linear_num_key_heads": 2, "linear_num_value_heads": 2, "head_dim": 32}
    for key, value in small.items():
        if getattr(cfg, key, None) is not None:
            setattr(cfg, key, value)
    cfg.num_hidden_layers = LAYERS
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = list(cfg.layer_types)[:LAYERS]
    if getattr(cfg, "mlp_only_layers", None):
        cfg.mlp_only_layers = []
    rng = torch.get_rng_state()
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16).eval()
    for layer in model.model.layers:                     # routers with spread logits, as a trained checkpoint's are
        torch.nn.init.normal_(layer.mlp.gate.weight, std=0.5)
    torch.set_rng_state(rng)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _hidden(seed=7, tokens=TOKENS, requires_grad=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, HIDDEN, generator=g).to(torch.bfloat16)
    return x.requires_grad_(requires_grad)


def _ulp(v):
    """The bf16 spacing at each value: 2^(floor(log2 |v|) - 7)."""
    v = v.float().abs().clamp_min(2.0 ** -126)
    return torch.exp2(torch.floor(torch.log2(v)) - 7)


@pytest.mark.parametrize("family", FAMILIES)
def test_the_switch_runs_the_familys_own_router_code_in_fp32(fr, family):
    model = tiny(family)
    gates = [layer.mlp.gate for layer in model.model.layers]
    assert f"{type(gates[0]).__module__}:{type(gates[0]).__qualname__}" == ROUTER[family]
    x = _hidden()
    stock = [g(x) for g in gates]
    reference = []                       # the class's own forward on an independent fp32 copy and the upcast input
    for g in gates:
        ref = copy.deepcopy(g).float()
        reference.append(type(g).forward(ref, x.float()))
    probe = fr.enable_fp32_router(model)
    assert probe["weights_dtype"] == str(STOCK[family]) and probe["logits_dtype"] == "torch.bfloat16"
    for la, g in enumerate(gates):
        logits, weights, idx = g(x)
        assert logits.dtype == torch.float32 and idx.dtype == torch.int64
        assert weights.dtype == STOCK[family], "the weights handed on have the stock router's dtype"
        assert weights.dtype == stock[la][1].dtype
        r_logits, r_weights, r_idx = reference[la]
        assert torch.equal(logits, r_logits) and torch.equal(idx, r_idx), "the copy is the family's own code in fp32"
        assert torch.equal(weights, r_weights.to(STOCK[family]))
        state = vars(g)[fr.STATE]
        assert type(state.copy) is type(g) and state.copy.weight.dtype == torch.float32
    ev = fr.router_evidence(model)
    assert [e["calls"] for e in ev] == [1] * LAYERS and all(e["weight_bits_equal"] for e in ev)
    assert all(e["copy_class"] == e["router_class"] == ROUTER[family] for e in ev)
    assert all(e["weights_dtypes"] == [str(STOCK[family])] and e["logits_dtypes"] == ["torch.float32"] for e in ev)


@pytest.mark.parametrize("family", FAMILIES)
def test_the_fp32_logits_rounded_to_bf16_are_within_one_ulp_of_the_stock_logits(fr, family):
    """On an input whose logits are sums without cancellation (non-negative hidden states, each router row of one
    sign), two fp32 summation orders differ by far less than a bf16 ulp, so the property is exact: every fp32 logit,
    rounded to bf16, is within one bf16 ulp of the stock bf16 logit."""
    model = tiny(family)
    gates = [layer.mlp.gate for layer in model.model.layers]
    with torch.no_grad():
        for g in gates:
            sign = torch.where(torch.arange(g.weight.shape[0]) % 2 == 0, 1.0, -1.0).to(g.weight.dtype)
            g.weight.copy_(g.weight.abs() * sign[:, None])
    x = _hidden(seed=11).abs()
    stock = [g(x)[0] for g in gates]
    fr.enable_fp32_router(model)
    for la, g in enumerate(gates):
        got = g(x)[0]
        assert stock[la].dtype == torch.bfloat16 and got.dtype == torch.float32
        diff = (got.to(torch.bfloat16).float() - stock[la].float()).abs()
        assert bool((diff <= _ulp(stock[la])).all()), (la, float(diff.max()))
        assert float((diff == 0).float().mean()) > 0.9, "most round to the stock value itself"


@pytest.mark.parametrize("family", FAMILIES)
def test_on_any_input_a_logit_further_than_one_ulp_is_one_that_cancels(fr, family):
    """On random hidden states and weights, the same holds except where a logit cancels to near zero: there two fp32
    summation orders (the stock bf16 GEMM accumulates in fp32 in its own order) may differ by more than that tiny
    value's ulp, and only by the fp32 summation bound, hidden x 2^-23 x sum |x_i w_i|."""
    model = tiny(family)
    gates = [layer.mlp.gate for layer in model.model.layers]
    x = _hidden(seed=11)
    stock = [g(x)[0] for g in gates]
    fr.enable_fp32_router(model)
    for la, g in enumerate(gates):
        got = g(x)[0]
        diff = (got.to(torch.bfloat16).float() - stock[la].float()).abs()
        far = diff > _ulp(stock[la])
        bound = HIDDEN * 2.0 ** -23 * (x.float().abs() @ g.weight.float().abs().t()) + _ulp(stock[la])
        assert bool((diff[far] <= bound[far]).all()), (la, float(diff.max()))
        assert float(far.float().mean()) < 0.01, "within one ulp but for a few cancelling logits"


@pytest.mark.parametrize("family", FAMILIES)
def test_the_exactly_bf16_share_is_far_under_one_percent(fr, family):
    model = tiny(family)
    fr.enable_fp32_router(model)
    for seed in range(3):
        for layer in model.model.layers:
            layer.mlp.gate(_hidden(seed=seed))
    for e in fr.router_evidence(model):
        assert e["calls"] == 3 and e["logits"] == 3 * TOKENS * model.model.layers[0].mlp.gate.weight.shape[0]
        assert e["bf16_exact"] / e["logits"] < 0.01, e


class _Bf16GemmBehindAnFp32Cast(torch.nn.Module):
    """A MUTANT copy: the GEMM runs in bf16 and only its output is cast to fp32. The logits' dtype says fp32; every
    value is still a bf16 value."""

    def __init__(self, router):
        super().__init__()
        self.inner = router                           # bf16, the stock code (its class's forward, not the rebound one)
        self.register_buffer("weight", router.weight.detach().float())   # what the evidence reads: an honest upcast

    def forward(self, hidden_states):
        logits, weights, idx = type(self.inner).forward(self.inner, hidden_states.to(torch.bfloat16))
        return logits.float(), weights, idx


@pytest.mark.parametrize("family", FAMILIES)
def test_a_bf16_gemm_behind_an_fp32_cast_fails_the_exactly_bf16_check(fr, family):
    model = tiny(family)
    fr.enable_fp32_router(model)
    for layer in model.model.layers:
        state = vars(layer.mlp.gate)[fr.STATE]
        state.copy = _Bf16GemmBehindAnFp32Cast(layer.mlp.gate)
        logits, _w, _i = layer.mlp.gate(_hidden())
        assert logits.dtype == torch.float32, "the mutant's logits look fp32"
    ev = fr.router_evidence(model)
    assert all(e["bf16_exact"] == e["logits"] > 0 for e in ev), "every logit is a bf16 value"
    reduce = _module("frl_reduce", FRL / "frl_reduce.py")
    frl = {"router": "fp32", "FRL_ROUTER": "fp32", "tf32_at_start": reduce.TF32_OFF, "tf32_at_receipt": reduce.TF32_OFF,
           "probe_dtype": str(STOCK[family]),
           "switch": {"router": "fp32", "gradient_checkpointing_at_switch": False, "router_hooks_at_switch": 0},
           "evidence": json.loads(json.dumps(ev))}
    for e in frl["evidence"]:            # the mutant's class is not the router's: take the router's, so only the share fails
        e["copy_class"] = e["router_class"]
    S = {"n_layers": LAYERS, "stock_weights": str(STOCK[family]), "router": ROUTER[family]}
    why = reduce.switch_binding(frl, S, "fp32", [1] * LAYERS)
    assert len(why) == 1 and "logits exactly bf16 (the bar: fewer than 1%)" in why[0], why
    honest = tiny(family)
    fr.enable_fp32_router(honest)
    for layer in honest.model.layers:
        layer.mlp.gate(_hidden())
    frl["evidence"] = json.loads(json.dumps(fr.router_evidence(honest)))
    assert reduce.switch_binding(frl, S, "fp32", [1] * LAYERS) == []


@pytest.mark.parametrize("family", FAMILIES)
def test_the_probe_leaves_the_global_rng_untouched(fr, family):
    model = tiny(family)
    torch.manual_seed(99)
    before = torch.get_rng_state()
    for variant in ("bf16", "fp32"):
        m = tiny(family)
        torch.set_rng_state(before)
        rec = fr.apply(m, variant)
        assert torch.equal(torch.get_rng_state(), before), variant
        assert rec["probe"]["weights_dtype"] == str(STOCK[family])
    assert fr.probe(model) == fr.probe(model), "the probe reads the same input every time"


@pytest.mark.parametrize("family", FAMILIES)
def test_the_copy_is_in_no_module_tree(fr, family):
    from experts4bit_qlora import Experts4bit
    from experts4bit_qlora.lora import ExpertsLoRA, router_param_ids
    model = tiny(family)
    for layer in model.model.layers:                   # the loader's experts, so router_param_ids reads the MoE block
        e = layer.mlp.gate.weight.shape[0]
        base = Experts4bit(num_experts=e, hidden_dim=HIDDEN, intermediate_dim=64, has_gate=True,
                           activation=torch.nn.functional.silu, compute_dtype=torch.bfloat16, quant_type="nf4",
                           blocksize=64, device="meta")
        layer.mlp.experts = ExpertsLoRA(base, r=8, alpha=16, dtype=torch.bfloat16)
    names = [n for n, _ in model.named_modules()]
    params = [n for n, _ in model.named_parameters()]
    keys = list(model.state_dict())
    routers = {id(layer.mlp.gate.weight) for layer in model.model.layers}
    assert router_param_ids(model) == routers
    fr.enable_fp32_router(model)
    assert [n for n, _ in model.named_modules()] == names
    assert [n for n, _ in model.named_parameters()] == params and list(model.state_dict()) == keys
    copies = [vars(layer.mlp.gate)[fr.STATE].copy for layer in model.model.layers]
    assert not {id(m) for m in model.modules()} & {id(c) for c in copies}
    assert not {id(p) for p in model.parameters()} & {id(c.weight) for c in copies}
    assert router_param_ids(model) == routers, "router_param_ids sees only the original"
    assert all(layer.mlp.gate.weight.dtype == torch.bfloat16 for layer in model.model.layers)


@pytest.mark.parametrize("family", ["qwen3", "mixtral"])
def test_the_input_gradient_flows_through_the_upcast_and_the_copy_has_none(fr, family):
    model = tiny(family)
    fr.enable_fp32_router(model)
    g = model.model.layers[0].mlp.gate
    x = _hidden(requires_grad=True)
    logits, weights, _idx = g(x)
    (logits.sum() + weights.float().sum()).backward()
    assert x.grad is not None and x.grad.dtype == torch.bfloat16 and float(x.grad.abs().sum()) > 0
    copy_ = vars(g)[fr.STATE].copy
    assert copy_.weight.grad is None and not copy_.weight.requires_grad and g.weight.grad is None


def test_the_switch_refuses_when_the_kernels_package_imports(fr, monkeypatch):
    monkeypatch.setitem(sys.modules, "kernels", types.ModuleType("kernels"))
    model = tiny("qwen36")
    with pytest.raises(fr.RouterSwitchError, match="kernels package imports"):
        fr.enable_fp32_router(model)
    with pytest.raises(fr.RouterSwitchError, match="kernels package imports"):
        fr.apply(model, "bf16")
    assert fr.STATE not in vars(model.model.layers[0].mlp.gate)


def test_the_switch_goes_before_gradient_checkpointing_and_before_any_hook(fr):
    model = tiny("mixtral")
    model.gradient_checkpointing_enable()
    with pytest.raises(fr.RouterSwitchError, match="before gradient_checkpointing_enable"):
        fr.apply(model, "fp32")
    model = tiny("mixtral")
    model.model.layers[1].mlp.gate.register_forward_hook(lambda m, i, o: None)
    with pytest.raises(fr.RouterSwitchError, match="before any hook"):
        fr.apply(model, "bf16")
    model = tiny("mixtral")
    fr.apply(model, "fp32")
    with pytest.raises(fr.RouterSwitchError, match="already rebound"):
        fr.apply(model, "fp32")
    with pytest.raises(fr.RouterSwitchError, match="registered variants"):
        fr.apply(tiny("mixtral"), "fp16")


def test_bf16_leaves_every_router_as_loaded(fr):
    model = tiny("olmoe")
    x = _hidden()
    before = [layer.mlp.gate(x) for layer in model.model.layers]
    rec = fr.apply(model, "bf16")
    assert rec["router"] == "bf16" and rec["probe"]["weights_dtype"] == "torch.bfloat16"
    for la, layer in enumerate(model.model.layers):
        assert "forward" not in vars(layer.mlp.gate) and fr.STATE not in vars(layer.mlp.gate)
        assert all(torch.equal(a, b) for a, b in zip(layer.mlp.gate(x), before[la]))
    assert [e["rebound"] for e in fr.router_evidence(model)] == [False] * LAYERS


def test_the_kit_records_the_tf32_state_and_refuses_another_variant(fr):
    fr.set_tf32_off()
    with pytest.raises(SystemExit, match="registered variants"):
        fr.Kit("fp16")
    kit = fr.Kit("fp32")
    assert kit.tf32_at_start == {"allow_tf32": False, "float32_matmul_precision": "highest"}
    model = tiny("qwen3")
    kit.switch(model)
    model.model.layers[0].mlp.gate(_hidden())
    rec = kit.receipt({"frl_step": {"seed": 5}})
    assert rec["router"] == "fp32" and rec["probe_dtype"] == "torch.bfloat16" and rec["seed"] == 5
    assert rec["tf32_at_receipt"] == rec["tf32_at_start"] and len(rec["evidence"]) == LAYERS
    with pytest.raises(fr.RouterSwitchError, match="once per process"):
        kit.switch(model)


def test_the_bf16_share_check_reads_the_low_sixteen_bits():
    """The switch's own test of exactness, against a value's bit pattern."""
    fr = _module("frl_router", FRL / "frl_router.py")
    state = fr._State(0, lambda h: (h, h, torch.zeros(1, dtype=torch.long)), torch.float32)
    forward = fr._rebound(state)
    vals = [1.0, 1.5, 2.0 ** -3, struct.unpack("<f", struct.pack("<I", 0x3F800001))[0], 3.14159]
    forward(torch.tensor([vals]))
    assert state.logits == 5 and int(state.exact) == 3
