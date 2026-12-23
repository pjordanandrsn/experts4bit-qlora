import pytest
import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
from experts4bit_qlora import load_moe_4bit_streaming
from experts4bit_qlora.engines.frozen_prefix import FrozenPrefix
from experts4bit_qlora.lora import ExpertsLoRA


def test_qwen_layer_selection_and_exact_reuse(tmp_path):
    torch.manual_seed(44)
    cfg = Qwen3MoeConfig(hidden_size=128, intermediate_size=256, moe_intermediate_size=64,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=32, num_hidden_layers=3,
                         num_experts=4, num_experts_per_tok=2, vocab_size=128, attention_dropout=0,
                         use_cache=False, tie_word_embeddings=False)
    Qwen3MoeForCausalLM(cfg).save_pretrained(tmp_path)
    model, _ = load_moe_4bit_streaming(str(tmp_path), "cpu", torch.float32, 4, 8, expert_adapters=[2])
    model.train()
    from experts4bit_qlora.engines.chunked_lm_loss import enable_chunked_lm_loss
    assert enable_chunked_lm_loss(model, chunk=8, min_logits_bytes=1 << 30) == 1
    assert [m.r for m in model.modules() if isinstance(m, ExpertsLoRA)] == [0, 0, 4]
    with pytest.raises(ValueError, match="each suffix layer"):
        FrozenPrefix(model, 1)
    split = FrozenPrefix(model, 2, train_routers=True, max_bytes=4 * 128 * 6)
    assert len(split.parameters) == 5
    ids = torch.arange(6).unsqueeze(0)

    def step(cache):
        model.zero_grad(set_to_none=True)
        o = split(ids, labels=ids, cache=cache)
        o.loss.backward()
        return [o.logits.detach()] + [p.grad.clone() for p in split.parameters]

    ref = step(False)
    for _ in range(2):
        assert all(torch.equal(a, b) for a, b in zip(ref, step(True)))
    assert split.hits == split.misses == 1
    split(ids, labels=ids, attention_mask=torch.ones_like(ids))
    assert split.misses == 2 and split.bytes == split.max_bytes
    split(ids, labels=ids)
    assert split.misses == 3
    split(ids, labels=ids, position_ids=ids)
    assert split.misses == 4
    with torch.no_grad():
        model.model.embed_tokens.weight.add_(0.1)
    split(ids, labels=ids, position_ids=ids)
    assert split.misses == 5
    model.model.embed_tokens.weight.requires_grad_(True)
    with pytest.raises(RuntimeError, match="became trainable"):
        split(ids, labels=ids)
