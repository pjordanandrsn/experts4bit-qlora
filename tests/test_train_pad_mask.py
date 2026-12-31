"""E4B_TRAIN_PAD_MASK=0: the training forward without its padding mask gives every token the same loss and gradient, up to rounding."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")

from experts4bit_qlora import train as T  # noqa: E402

ROWS = [{"input_ids": [3 + (7 * i + r) % 50 for i in range(n)], "labels": [-100] * 2 + [3 + (7 * i + r) % 50 for i in range(2, n)]} for r, n in enumerate((9, 14, 5))]


def small(**more):
    torch.manual_seed(0)
    cfg = transformers.Qwen3MoeConfig(vocab_size=64, hidden_size=32, intermediate_size=48, moe_intermediate_size=24, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                      head_dim=8, num_experts=4, num_experts_per_tok=2, max_position_embeddings=64, tie_word_embeddings=False, attn_implementation="sdpa", **more)
    cfg._experts_implementation = "eager"                    # the grouped matmul has no float64
    return transformers.Qwen3MoeForCausalLM(cfg).double().train()


def step(model, mask):
    seen = []
    hooks = [m.register_forward_pre_hook(lambda mod, a, kw: seen.append(kw.get("attention_mask") is not None), with_kwargs=True) for n, m in model.named_modules() if n.endswith("self_attn")]
    ids, lbl, att = T._pad_batch(ROWS, 0, "cpu")
    model.zero_grad()
    loss = model(input_ids=ids, labels=lbl, attention_mask=att if mask else None).loss
    loss.backward()
    for h in hooks:
        h.remove()
    return loss.item(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}, seen


def test_the_loss_and_every_gradient_are_the_same_without_the_mask():
    m = small()
    (a, ga, with_mask), (b, gb, without) = step(m, True), step(m, False)
    assert all(with_mask) and not any(without) and len(without) == 2           # the switch reaches the attention
    assert a == pytest.approx(b, rel=1e-12) and ga.keys() == gb.keys()
    for n in ga:
        assert torch.allclose(ga[n], gb[n], rtol=0, atol=1e-12), n


def test_padding_on_the_left_would_not_be_the_same():
    """The rule rests on the side of the padding: on the left, leaving the mask out changes the loss."""
    m, (ids, lbl, att) = small(), T._pad_batch(ROWS, 0, "cpu")
    ids, lbl, att = ids.flip(1), lbl.flip(1), att.flip(1)
    pos = (att.cumsum(1) - 1).clamp(min=0)
    with torch.no_grad():
        a, b = (m(input_ids=ids, labels=lbl, attention_mask=x, position_ids=pos).loss.item() for x in (att, None))
    assert abs(a - b) > 1e-6


def test_the_mask_stays_unless_it_is_switched_off(monkeypatch):
    cfg = small().config
    monkeypatch.delenv(T.PAD_MASK_ENV, raising=False)
    assert T._wants_pad_mask(cfg)
    monkeypatch.setenv(T.PAD_MASK_ENV, "0")
    assert not T._wants_pad_mask(cfg)
    monkeypatch.setenv(T.PAD_MASK_ENV, "off")
    with pytest.raises(ValueError, match="E4B_TRAIN_PAD_MASK"):
        T._wants_pad_mask(cfg)


@pytest.mark.parametrize("setting, why", [({"output_router_logits": True}, "balancing loss"), ({"is_causal": False}, "looks ahead"), ({"use_bidirectional_attention": True}, "looks ahead")])
def test_it_is_refused_where_the_mask_does_more(monkeypatch, setting, why):
    cfg = small().config
    for k, v in setting.items():
        setattr(cfg, k, v)
    monkeypatch.setenv(T.PAD_MASK_ENV, "0")
    with pytest.raises(ValueError, match=why):
        T._wants_pad_mask(cfg)
    monkeypatch.setenv(T.PAD_MASK_ENV, "1")
    assert T._wants_pad_mask(cfg)
