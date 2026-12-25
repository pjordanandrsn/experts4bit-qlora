# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""On a card, with the real kernels: kept MoE layers train NF4 attention and checkpoint it once, and the default recipe takes NF4 attention.

``tests/test_moe_keep_attention.py`` reads every way of keeping layers on the CPU, with a stand-in for the expert kernel, and there
the gradients are the same bytes. On a card the fused kernels do not repeat themselves to the byte, so this asks for what
``tests/test_ckpt_offload.py`` asks of the same kernels: 1 % of each gradient's norm.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")
pytest.importorskip("accelerate")

LAYERS, KEPT, VOCAB, REL = 4, 2, 192, 1e-2


def _checkpoint(path):
    torch.manual_seed(0)
    tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        hidden_size=128, intermediate_size=256, moe_intermediate_size=64, num_experts=8, num_experts_per_tok=2, num_hidden_layers=LAYERS,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, vocab_size=VOCAB, max_position_embeddings=128, decoder_sparse_step=1,
        norm_topk_prob=True, tie_word_embeddings=False)).to(torch.bfloat16).save_pretrained(path)


def _nonzero_b(model):
    """B starts at zero, and then every A's gradient is zero."""
    g = torch.Generator().manual_seed(77)
    with torch.no_grad():
        for n, t in sorted(model.named_parameters()):
            if t.requires_grad and "lora_B" in n:
                t.copy_(torch.randn(t.shape, generator=g) * 1e-2)
    return model.train()


def _model(path, monkeypatch, how, device):
    """NF4 attention and experts with adapters, ``enable_fast_train`` on; the last two layers kept by ``how`` (None: none)."""
    from experts4bit_qlora import enable_fast_train
    from experts4bit_qlora.engines import train_qkv_fuse
    from experts4bit_qlora.engines.moe_keep import keep_moe_activations
    from experts4bit_qlora.recipe import QLoRASetup, prepare_qlora_training

    monkeypatch.delenv("E4B_MOE_KEEP_LAYERS", raising=False)
    torch.manual_seed(1234)
    model = prepare_qlora_training(str(path), QLoRASetup(r=4, alpha=8, adapter_dtype="fp32", attn_4bit=True, pin=False,
                                                         expert_kernel="reference"), device=device).model
    if how == "environment":
        monkeypatch.setenv("E4B_MOE_KEEP_LAYERS", str(KEPT))
    assert enable_fast_train(model, dgrad=True) == LAYERS
    if how == "by hand":                                 # after enable_fast_train, whose checkpoint is the reentrant one
        assert keep_moe_activations(model, KEPT) == KEPT
    assert sum(isinstance(m, train_qkv_fuse.FusedQKVLoRA) for m in model.modules()) == LAYERS
    return _nonzero_b(model)


def _step(model, device):
    """``(gradients, runs)``: ``runs[layer]`` is how often attention and the experts ran during the backward."""
    runs, in_backward = [[0, 0] for _ in range(LAYERS)], [False]
    for i, layer in enumerate(model.model.layers):
        for k, m in enumerate((layer.self_attn.o_proj, layer.mlp.experts)):
            m.register_forward_pre_hook(lambda *_, i=i, k=k: runs[i].__setitem__(k, runs[i][k] + in_backward[0]))
    ids = torch.randint(0, VOCAB, (2, 64), generator=torch.Generator().manual_seed(3)).to(device)
    loss = model(input_ids=ids, labels=ids).loss
    in_backward[0] = True
    loss.backward()
    return {n: p.grad for n, p in model.named_parameters() if p.requires_grad}, [tuple(r) for r in runs]


def _check(tmp_path, monkeypatch, device):
    from experts4bit_qlora.engines.moe_keep import moe_keep_installed

    for var in ("E4B_CKPT_OFFLOAD", "E4B_TRAIN_FUSE_QKV", "E4B_FUSED_RMSNORM", "E4B_FUSED_ROPE"):
        monkeypatch.delenv(var, raising=False)            # the defaults
    _checkpoint(tmp_path)
    want, runs = _step(_model(tmp_path, monkeypatch, None, device), device)
    assert runs == [(1, 1)] * LAYERS and all(g is not None and g.norm() > 0 for g in want.values())
    assert any("self_attn" in n for n in want) and any("experts" in n for n in want)
    for how in ("environment", "by hand"):
        model = _model(tmp_path, monkeypatch, how, device)
        assert moe_keep_installed(model) == {"layers": KEPT, "checkpointed_children": KEPT}
        got, runs = _step(model, device)
        assert runs == [(1, 1)] * (LAYERS - KEPT) + [(1, 0)] * KEPT, how
        missing = [n for n, g in got.items() if g is None]
        assert got.keys() == want.keys() and not missing, (how, missing)
        assert all(torch.isfinite(g).all() for g in got.values()), how
        errors = {n: ((got[n].float() - want[n].float()).norm() / want[n].float().norm()).item() for n in want}
        worst = max(errors, key=errors.get)
        print(f"\nkept {how}: {sum(torch.equal(got[n], want[n]) for n in want)} of {len(want)} gradients the same bytes; "
              f"largest relative difference {errors[worst]:.2e} ({worst})")
        assert errors[worst] <= REL, (how, worst, errors[worst])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused training kernels are CUDA-only")
def test_kept_layers_train_fused_attention_on_a_card(tmp_path, monkeypatch):
    pytest.importorskip("nf4_qlora", reason="needs grouped-nf4-gemm")
    _check(tmp_path, monkeypatch, "cuda")


def _logits(model, device):
    ids = torch.randint(0, VOCAB, (2, 64), generator=torch.Generator().manual_seed(5)).to(device)
    with torch.no_grad():
        return model.eval()(input_ids=ids).logits.float()


def _check_recipe(tmp_path, monkeypatch, device):
    """Nothing set but ``attn_4bit``: the recipe enables the kernels itself, and that raised from 0.57.0 to 0.60.0. Then the adapter that one
    step made is saved, verified and loaded into a fresh model."""
    from test_recipe_attn_4bit import NESTED, SETUP, _save

    from experts4bit_qlora.adapter_dir import verify_adapter_dir
    from experts4bit_qlora.adapter_schema import quant_fingerprint
    from experts4bit_qlora.engines import fast
    from experts4bit_qlora.engines.train_qkv_fuse import FusedQKVLoRA
    from experts4bit_qlora.recipe import prepare_qlora_training

    for var in ("E4B_CKPT_OFFLOAD", "E4B_MOE_KEEP_LAYERS", "E4B_TRAIN_FUSE_QKV", "E4B_FUSED_RMSNORM", "E4B_FUSED_ROPE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(fast, "ABSMAX_DQ_DEFAULT", True)   # the default a user gets; tests/conftest.py pins it off
    base, saved = tmp_path / "model", tmp_path / "adapter"
    saved.mkdir()
    _checkpoint(base)

    def prepared():
        torch.manual_seed(1234)
        out = prepare_qlora_training(str(base), SETUP, device=device)
        assert out.report["attn_quant"] == NESTED and out.report["expert_absmax"]["form"] == "double-quantized"
        assert all(any(isinstance(m, FusedQKVLoRA) for m in layer.modules()) for layer in out.model.model.layers)
        return out
    trained = prepared()
    got, _ = _step(_nonzero_b(trained.model), device)
    assert any("self_attn" in n for n in got) and any("experts" in n for n in got)
    bad = [n for n, g in got.items() if g is None or not torch.isfinite(g).all() or not g.any()]
    assert not bad, bad
    torch.optim.SGD(trained.trainable, lr=1.0).step()
    want = _logits(trained.model, device)
    _save(trained, saved)

    adapter, fresh = verify_adapter_dir(saved), prepared().model
    assert adapter.tensors.keys() == got.keys()
    without = (_logits(fresh, device) - want).norm() / want.norm()
    with torch.no_grad():
        for n, p in fresh.named_parameters():
            if n in adapter.tensors:
                p.copy_(adapter.tensors[n])
    assert quant_fingerprint(fresh, "attention")["sha256"] == adapter.manifest["fingerprints"]["attention"]["sha256"]
    loaded = (_logits(fresh, device) - want).norm() / want.norm()
    print(f"\nlogits against the trained model's: {without:.2e} without the adapter, {loaded:.2e} with it loaded")
    assert without > 10 * REL and loaded <= REL


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused training kernels are CUDA-only")
def test_the_default_recipe_trains_nf4_attention_on_a_card(tmp_path, monkeypatch):
    pytest.importorskip("nf4_qlora", reason="needs grouped-nf4-gemm")
    _check_recipe(tmp_path, monkeypatch, "cuda")
