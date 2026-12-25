"""The fused rotary embedding (on by default in enable_fast_train; E4B_FUSED_ROPE=0 turns it off) is BIT-IDENTICAL to Hugging
Face's apply_rotary_pos_emb, forward and both gradients; calls outside its contract go to the original; the patch is scoped to
the model's own attention modules and unwinds. It engages on transformers' real modeling files as installed, and as the ``kernels``
package wraps them: transformers 5.25.0 made that package a requirement, and the fusion was silently off from there to 0.60.0."""
import importlib.util
import inspect
import sys
import types
import warnings

import pytest
import torch

CUDA = torch.cuda.is_available()


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def hf_apply(q, k, cos, sin, unsqueeze_dim=1):              # transformers' function, verbatim
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def _qkcs(B, L, Hq, Hk, D, cos_batch=None):
    q = torch.randn(B, L, Hq, D, device="cuda", dtype=torch.bfloat16).transpose(1, 2)   # as the attention builds it
    k = torch.randn(B, L, Hk, D, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    inv = 1.0 / (1e6 ** (torch.arange(0, D, 2, device="cuda").float() / D))
    fr = torch.outer(torch.arange(L, device="cuda").float(), inv)
    emb = torch.cat((fr, fr), -1)
    cb = cos_batch or B
    return q, k, emb.cos()[None].expand(cb, L, D).to(torch.bfloat16), emb.sin()[None].expand(cb, L, D).to(torch.bfloat16)


@pytest.mark.skipif(not CUDA, reason="the fused kernel needs CUDA")
@pytest.mark.parametrize("B,L,Hq,Hk,D,cb", [(2, 190, 32, 4, 128, None), (1, 7, 4, 2, 64, None), (2, 33, 8, 8, 128, 1)])
def test_fused_rope_is_bit_identical_forward_and_backward(B, L, Hq, Hk, D, cb):
    from experts4bit_qlora.engines.rope_train import rope_qk
    torch.manual_seed(0)
    q, k, cos, sin = _qkcs(B, L, Hq, Hk, D, cb)
    qa, ka = q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True)
    qb, kb = q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True)
    ya, yb = hf_apply(qa, ka, cos, sin), rope_qk(qb, kb, cos, sin)
    gq, gk = torch.randn_like(ya[0]), torch.randn_like(ya[1])
    torch.autograd.backward(ya, (gq, gk))
    torch.autograd.backward(yb, (gq, gk))
    for a, b in ((ya[0], yb[0]), (ya[1], yb[1]), (qa.grad, qb.grad), (ka.grad, kb.grad)):
        assert torch.equal(a, b)


def _fake_model():
    """A model whose attention class lives in a throwaway module that defines apply_rotary_pos_emb, like transformers'."""
    mod = types.ModuleType("e4b_test_fake_modeling")
    mod.apply_rotary_pos_emb = hf_apply
    exec("import torch.nn as nn\nclass FakeAttention(nn.Module):\n    pass\n", mod.__dict__)
    sys.modules[mod.__name__] = mod
    m = torch.nn.Sequential(mod.FakeAttention())
    return m, mod


def test_patch_is_scoped_falls_through_and_unwinds():
    from experts4bit_qlora.engines import rope_train as rt
    m, mod = _fake_model()
    try:
        n = rt.enable_fused_rope(m)
        if rt.triton is None:
            assert n == 0
            return
        assert n == 1 and mod.apply_rotary_pos_emb is not hf_apply and mod.apply_rotary_pos_emb._e4b_orig is hf_apply
        q, k = torch.randn(1, 2, 3, 8), torch.randn(1, 2, 3, 8)
        c, s = torch.randn(1, 3, 8), torch.randn(1, 3, 8)
        before = rt.ROPE_TRAIN_STATS["calls"]
        out = mod.apply_rotary_pos_emb(q, k, c, s)                   # CPU fp32: outside the contract -> the original
        assert rt.ROPE_TRAIN_STATS["calls"] == before and torch.equal(out[0], hf_apply(q, k, c, s)[0])
        assert rt.enable_fused_rope(m) == 0                          # idempotent
        assert rt.disable_fused_rope(m) == 1 and mod.apply_rotary_pos_emb is hf_apply
    finally:
        sys.modules.pop(mod.__name__, None)


def _wrap(func):
    """What ``kernels`` makes of a decorated function: a module that takes anything and passes it on."""
    class Func(torch.nn.Module):
        def forward(self, *args, **kwargs):
            return func(*args, **kwargs)
    return Func()


@pytest.mark.skipif(importlib.util.find_spec("kernels") is None, reason="needs the kernels package")
def test_the_stand_in_is_what_the_real_package_makes():
    from kernels import use_kernel_forward_from_hub

    from experts4bit_qlora.engines.fast import _wrapped_function
    real, ours = use_kernel_forward_from_hub("rotary_pos_emb")(hf_apply), _wrap(hf_apply)
    for f in (real, ours):
        assert isinstance(f, torch.nn.Module) and list(inspect.signature(f).parameters) == ["args", "kwargs"]
        assert _wrapped_function(f) is hf_apply
    assert _wrapped_function(hf_apply) is hf_apply


def _family(family, monkeypatch, wrapped, **kw):
    """A tiny model of ``family`` and its modeling file, whose rotary is the installed one or that one wrapped."""
    pytest.importorskip("transformers")
    from test_chunked_lm_loss import _model

    from experts4bit_qlora.engines.rope_train import disable_fused_rope
    m = _model(family, **kw)
    disable_fused_rope(m)                                            # an earlier test's model may have left the family's module patched
    mod = sys.modules[type(m).__module__]
    if wrapped and not isinstance(mod.apply_rotary_pos_emb, torch.nn.Module):
        monkeypatch.setattr(mod, "apply_rotary_pos_emb", _wrap(mod.apply_rotary_pos_emb))
    return m, mod


@pytest.mark.parametrize("wrapped", [False, True], ids=["as-installed", "wrapped"])
@pytest.mark.parametrize("family", ["qwen3_moe", "qwen3", "mixtral", "olmoe", "granitemoe", "granitemoeshared"])
def test_it_engages_on_transformers_own_attention(family, wrapped, monkeypatch):
    from experts4bit_qlora.engines import rope_train as rt
    monkeypatch.setattr(rt, "triton", object())                      # the patch needs no kernel
    m, mod = _family(family, monkeypatch, wrapped)
    orig = mod.apply_rotary_pos_emb
    assert rt.fused_rope_modules(m) == 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert rt.enable_fused_rope(m) == 1
    assert rt.enable_fused_rope(m) == 0 and rt.fused_rope_modules(m) == 1       # a second model of the family finds it on
    assert rt.disable_fused_rope(m) == 1 and mod.apply_rotary_pos_emb is orig and rt.fused_rope_modules(m) == 0


@pytest.mark.parametrize("family", ["ernie4_5_moe", "gpt_oss"])
def test_another_rotary_is_left_alone_with_a_warning(family, monkeypatch):
    from experts4bit_qlora.engines import rope_train as rt
    monkeypatch.setattr(rt, "triton", object())
    m, mod = _family(family, monkeypatch, wrapped=True)
    orig = mod.apply_rotary_pos_emb
    with pytest.warns(RuntimeWarning, match=f"rotary embedding stays on the model's own path.*{family}"):
        assert rt.enable_fused_rope(m) == 0
    assert mod.apply_rotary_pos_emb is orig and rt.fused_rope_modules(m) == 0


def test_only_its_four_tensors_reach_the_kernel(monkeypatch):
    """Any other call goes to the original as it came: one tensor alone, another ``unsqueeze_dim``, a fifth argument."""
    from experts4bit_qlora.engines import rope_train as rt
    seen = []

    def own(q, k=None, cos=None, sin=None, *rest, **kw):
        seen.append((q, k, cos, sin, *rest, kw))
        return (q, k) if k is None else hf_apply(q, k, cos, sin)
    m, mod = _fake_model()
    mod.apply_rotary_pos_emb = own
    monkeypatch.setattr(rt, "triton", object())
    monkeypatch.setattr(rt, "_eligible", lambda *a: True)
    monkeypatch.setattr(rt, "rope_qk", lambda *a: ("fused", *a))
    try:
        assert rt.enable_fused_rope(m) == 1
        seen.clear()
        q, k, c, s = (torch.zeros(1) for _ in range(4))
        f = mod.apply_rotary_pos_emb
        for got in (f(q, k, c, s), f(q, k, cos=c, sin=s), f(sin=s, cos=c, k=k, q=q), f(q, k, c, s, unsqueeze_dim=1)):
            assert got[0] == "fused" and all(a is b for a, b in zip(got[1:], (q, k, c, s)))
        assert not seen
        f(q, cos=c, sin=s)
        assert seen.pop() == (q, None, c, s, {})
        q, k, c, s = torch.ones(1, 1, 1, 2), torch.ones(1, 1, 1, 2), torch.ones(1, 1, 2), torch.ones(1, 1, 2)
        for args, kw in (((q, k, c, s), {"unsqueeze_dim": 2}), ((q, k, c, s, 1), {}), ((q, k, c, s), {"position_ids": None})):
            f(*args, **kw)
            assert len(seen) == 1 and all(a is b for a, b in zip(seen[0], args)) and seen.pop()[-1] == kw
    finally:
        sys.modules.pop(mod.__name__, None)


@pytest.mark.parametrize("asked, rotaries, norms", [("1", 1, 9), ("0", 0, 0)])
def test_the_recipe_reports_what_runs_fused_not_what_was_asked_for(tmp_path, monkeypatch, asked, rotaries, norms):
    pytest.importorskip("nf4_qlora")
    from experts4bit_qlora import QLoRASetup, adapter_schema
    from experts4bit_qlora.engines import rmsnorm_train as rn
    from experts4bit_qlora.engines import rope_train as rt
    from experts4bit_qlora.recipe import prepare_qlora_training
    monkeypatch.setenv("E4B_FUSED_ROPE", asked)
    monkeypatch.setenv("E4B_FUSED_RMSNORM", asked)
    monkeypatch.setattr(rt, "triton", object())
    monkeypatch.setattr(rn, "triton", object())
    monkeypatch.setattr(adapter_schema, "resolved_training_facts", lambda *a, **k: {})
    tiny, _ = _family("qwen3_moe", monkeypatch, wrapped=True)
    tiny.config.moe_intermediate_size = 64                           # a multiple of the store's block size
    type(tiny)(tiny.config).to(torch.bfloat16).save_pretrained(tmp_path)
    run = prepare_qlora_training(str(tmp_path), QLoRASetup(r=4, alpha=8, pin=False), device="cpu")
    try:
        assert (run.report["fused_rope"], run.report["fused_rmsnorm"]) == (rotaries, norms)
        assert rt.fused_rope_modules(run.model) == rotaries
    finally:
        rt.disable_fused_rope(run.model)


@pytest.mark.skipif(not CUDA, reason="the fused kernel needs CUDA")
@pytest.mark.parametrize("wrapped", [False, True], ids=["as-installed", "wrapped"])
def test_a_real_attention_trains_to_the_same_bytes(wrapped, monkeypatch, record_property):
    """transformers' own Qwen3-MoE attention, forward and every gradient, on its rotary and on the kernel the patch puts there: the
    same bytes. On a card where the stock path does not repeat its own, bytes tell nothing, and each tensor has to be within 2 %."""
    from experts4bit_qlora.engines import rope_train as rt
    if rt.triton is None:
        pytest.skip("needs triton")
    m, mod = _family("qwen3_moe", monkeypatch, wrapped, dev="cuda", dtype=torch.bfloat16)
    attn = m.model.layers[0].self_attn
    g = torch.Generator(device="cuda").manual_seed(1)
    h = torch.randn(2, 33, m.config.hidden_size, device="cuda", generator=g).to(torch.bfloat16).requires_grad_(True)
    pos = m.model.rotary_emb(h, torch.arange(33, device="cuda")[None])
    up = torch.randn(h.shape, device="cuda", generator=g).to(torch.bfloat16)

    def run():
        attn.zero_grad()
        h.grad = None
        out = attn(hidden_states=h, position_embeddings=pos, attention_mask=None)[0]
        out.backward(up)
        return [out.detach(), h.grad, *(p.grad for p in attn.parameters())]

    def same(a, b):
        return len(a) == len(b) and all(map(torch.equal, a, b))
    stock = run()
    again = run()
    repeats = same(stock, again)
    assert rt.enable_fused_rope(m) == 1
    try:
        before = rt.ROPE_TRAIN_STATS["calls"]
        fused = run()
        assert rt.ROPE_TRAIN_STATS["calls"] == before + 1
    finally:
        rt.disable_fused_rope(m)
    # before any comparison: a NaN is unequal to itself, and max() can pass over it
    assert all(torch.isfinite(t).all() and t.any() for t in (*stock, *again, *fused))
    far = max(((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item() for a, b in zip(fused, stock, strict=True))
    for name, value in (("the stock path repeats itself", repeats), ("the fused path gives its bytes", same(stock, fused)), ("furthest tensor, relative", f"{far:.1e}")):
        record_property(name, value)
    assert same(stock, fused) if repeats else far <= 2e-2


def test_requested_defaults_on(monkeypatch):
    from experts4bit_qlora.engines.rope_train import fused_rope_requested
    monkeypatch.delenv("E4B_FUSED_ROPE", raising=False)
    assert fused_rope_requested()
    monkeypatch.setenv("E4B_FUSED_ROPE", "0")
    assert not fused_rope_requested()
