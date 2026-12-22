import pytest
import torch
from experts4bit_qlora import Experts4bit
from experts4bit_qlora.lora import ExpertsLoRA, trainable_lora_param_ids


def test_absent_adapter_matches_zero_delta_and_rejects_trained_state():
    torch.manual_seed(933)
    b = Experts4bit.from_float(torch.randn(3, 128, 128), torch.randn(3, 128, 64))
    plain = ExpertsLoRA(b, _adapter_free=True)
    old = ExpertsLoRA(b)
    assert not list(plain.parameters(recurse=False))
    assert not trainable_lora_param_ids(plain)[0]
    x = torch.randn(6, 128, requires_grad=True)
    ids = torch.tensor([[0, 1], [1, 2]] * 3)
    w = torch.randn(6, 2, requires_grad=True)

    def sample(module):
        y = module(x, ids, w)
        return (y,) + torch.autograd.grad(y.sum(), (x, w))

    a, z = sample(plain), sample(old)
    assert all(torch.equal(u, v) for u, v in zip(a, z))
    assert a[1].abs().max() > 0
    old.requires_grad_(False)
    old.down_lora_B.fill_(0.2)
    assert not torch.equal(a[0], sample(old)[0])
    with pytest.raises(RuntimeError, match="adapter-free"):
        plain.load_state_dict(old.state_dict(), strict=False)
    plain.load_state_dict(plain.state_dict())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_attention_only_recipe_matches_allocated_tensors(tmp_path, monkeypatch):
    pytest.importorskip("nf4_qlora")
    pytest.importorskip("accelerate")
    tr = pytest.importorskip("transformers")
    from experts4bit_qlora.arch.topology import describe_moe
    from experts4bit_qlora.recipe import QLoRASetup, estimate_qlora_footprint, prepare_qlora_training

    monkeypatch.setenv("E4B_CKPT_OFFLOAD", "0")
    cfg = tr.Qwen3MoeConfig(hidden_size=256, intermediate_size=256, moe_intermediate_size=128,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=64, num_hidden_layers=2,
                            num_experts=8, num_experts_per_tok=2, vocab_size=256, attention_dropout=0,
                            use_cache=False, tie_word_embeddings=False)
    tr.Qwen3MoeForCausalLM(cfg).to(torch.bfloat16).save_pretrained(tmp_path)
    setup = QLoRASetup(r=4, alpha=8, train_experts=False, expert_residency="host")
    plan = estimate_qlora_footprint(describe_moe(str(tmp_path)), setup, tokens_per_microbatch=32)
    items = {i.name: i.bytes for i in plan.items}
    run = prepare_qlora_training(str(tmp_path), setup)
    assert all(not m.r for m in run.model.modules() if isinstance(m, ExpertsLoRA))
    assert "expert LoRA adapters" not in items
    assert items["attention LoRA adapters"] == sum(p.numel() * p.element_size() for p in run.trainable)
    ids = torch.arange(32, device="cuda").unsqueeze(0)
    run.model.train()
    loss = run.model(input_ids=ids, labels=ids).loss
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None for p in run.trainable)
    assert any(p.grad.count_nonzero() for p in run.trainable)
    for m in run.model.modules():
        if isinstance(m, ExpertsLoRA):
            m._offload.evict()
