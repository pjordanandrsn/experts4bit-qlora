from pathlib import Path

import pytest
import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
from experts4bit_qlora import load_moe_4bit_streaming
from experts4bit_qlora.engines.frozen_prefix import FrozenPrefix
from experts4bit_qlora.lora import ExpertsLoRA

SOLUTION = Path(__file__).resolve().parents[1] / "docs" / "solutions" / "offload-moe-experts-to-cpu-or-nvme.md"


def _tiny(tmp_path, layers):
    """A 3-layer Qwen3-MoE with expert adapters on ``layers`` (``True``: on all), in training mode."""
    torch.manual_seed(44)
    cfg = Qwen3MoeConfig(hidden_size=128, intermediate_size=256, moe_intermediate_size=64,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=32, num_hidden_layers=3,
                         num_experts=4, num_experts_per_tok=2, vocab_size=128, attention_dropout=0,
                         use_cache=False, tie_word_embeddings=False)
    Qwen3MoeForCausalLM(cfg).save_pretrained(tmp_path)
    model, _ = load_moe_4bit_streaming(str(tmp_path), "cpu", torch.float32, 4, 8, expert_adapters=layers)
    return model.train()


def test_a_frozen_adapter_matrix_stays_frozen(tmp_path, monkeypatch):
    """The design that keeps ``A`` as drawn: the suffix trains ``B`` alone, and ``A`` is not in the optimizer's list."""
    monkeypatch.setenv("E4B_EXPERT_ADAPTER", "freeze_a=1")
    model = _tiny(tmp_path, True)            # a design needs an adapter on every layer: the loader refuses a selection
    split = FrozenPrefix(model, 1, train_routers=True)
    names = {id(p): n for n, p in model.named_parameters()}
    want = [f"model.layers.{i}.mlp.{leaf}" for i in (1, 2)
            for leaf in ("experts.gate_up_lora_B", "experts.down_lora_B", "gate.weight")]
    assert [names[id(p)] for p in split.parameters] == want
    assert {n for n, p in model.named_parameters() if p.requires_grad} == set(want)


def test_a_suffix_layer_with_nothing_to_train_is_named(tmp_path):
    """An adapter the caller froze stays frozen, also one that an earlier, shorter suffix froze: said, not undone."""
    model = _tiny(tmp_path, [1, 2])
    assert len(FrozenPrefix(model, 2).parameters) == 4
    with pytest.raises(ValueError, match="suffix layer 1 is frozen"):
        FrozenPrefix(model, 1)
    assert not any(p.requires_grad for p in model.model.layers[1].parameters())
    for p in model.model.layers[1].mlp.experts.parameters(recurse=False):
        p.requires_grad_(True)
    assert len(FrozenPrefix(model, 1).parameters) == 8


def test_qwen_layer_selection_and_exact_reuse(tmp_path):
    model = _tiny(tmp_path, [2])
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


@pytest.mark.parametrize("change", ["top_k", "attention_dropout", "hook", "forward"])
def test_a_change_the_cache_cannot_see_needs_clear(tmp_path, change):
    """What the documentation says of these four: the cached prefix is reused after the change, and ``clear()`` is the remedy."""
    model = _tiny(tmp_path, [2])
    split, ids = FrozenPrefix(model, 2), torch.arange(12).unsqueeze(0)
    layer = model.model.layers[0]

    def logits(**kw):
        torch.manual_seed(5)
        with torch.no_grad():
            return split(ids, labels=ids, **kw).logits

    before = logits()
    if change == "top_k":
        layer.mlp.gate.top_k = 1
    elif change == "attention_dropout":
        layer.self_attn.attention_dropout = 0.5
    elif change == "hook":
        layer.mlp.register_forward_hook(lambda mod, args, out: jump(out))
    else:
        old = layer.input_layernorm.forward
        layer.input_layernorm.forward = lambda x: old(x) * 2
    assert torch.equal(logits(), before) and split.hits == 1
    split.clear()
    after = logits()
    assert split.misses == 2 and not torch.equal(after, before)
    for text in (FrozenPrefix.__doc__, SOLUTION.read_text()):
        said = " ".join(text.split())
        assert "clear()" in said and all(w in said for w in ("top_k", "attention_dropout", "a hook", "a replaced forward")), said[:60]


def jump(out):
    """A forward hook's changed output, for a block that returns a tensor or a tuple."""
    return (out[0] * 2, *out[1:]) if isinstance(out, tuple) else out * 2
