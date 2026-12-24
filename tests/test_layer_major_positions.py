"""Rows that pack several examples (``position_ids`` restart at 0), and what the layer-major step's guard has to see.

``layer_major_step`` used to build positions 0..T-1 whatever the batch held. A first step whose rows held one example each
passed the drift guard, which then never ran again, and later rows with two examples trained with attention across them.
STRICT, on every supported class, both checkpoint kinds, the first step with one example a row and the second with two:
- each micro-batch's loss is ``torch.equal`` to the stock forward's;
- the gradients are the stock loop's weighted sum (fp32: summation order only);
- with the old behaviour put back, the second step refuses before any backward.
"""
import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")

from experts4bit_qlora.engines import layer_major as lm  # noqa: E402
from experts4bit_qlora.engines.layer_major import LayerMajorDriftError, layer_major_step  # noqa: E402
from test_layer_major_families import DEVICE, FAMILIES, VOCAB, _tiny, gemma4_stock_forward  # noqa: E402, F401

M, T = 3, 12
WEIGHTS = [0.5, 0.2, 0.3]                                     # token shares, as a caller with a loss mask passes them
CLASSES = ("qwen3", *sorted(FAMILIES))


@pytest.fixture(autouse=True)
def _qwen3(monkeypatch):
    monkeypatch.setitem(FAMILIES, "qwen3", lambda: tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        hidden_size=64, intermediate_size=128, moe_intermediate_size=32, num_experts=8, num_experts_per_tok=2,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=VOCAB,
        max_position_embeddings=64, decoder_sparse_step=1, norm_topk_prob=True)))


def _model(family, reentrant, request):
    if family == "gemma4":
        request.getfixturevalue("gemma4_stock_forward")
    return _tiny(family, reentrant)


def _packed(cuts, seed):
    """One micro-batch per entry of ``cuts``: two rows of T tokens, the second example of a row starting at ``cut`` (0: one
    example a row). Shaped as Loggetta packs chat data: no attention mask, positions from 0 for each example."""
    g, out = torch.Generator().manual_seed(seed), []
    for cut in cuts:
        ids = torch.randint(1, VOCAB, (2, T), generator=g).to(DEVICE)
        pos = torch.arange(T, device=DEVICE).repeat(2, 1)
        if cut:
            pos[0, cut:] -= cut
        out.append({"input_ids": ids, "labels": ids.clone(), "position_ids": pos})
    return out


ONE, TWO = (0, 0, 0), (5, 0, 7)


def _stock(model, batches):
    model.zero_grad(set_to_none=True)
    losses = []
    for b, w in zip(batches, WEIGHTS):
        loss = model(**b, use_cache=False).loss
        (loss * w).backward()
        losses.append(loss.detach())
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return losses, grads


def _same_as_stock(model, batches, **kw):
    want, ref = _stock(model, batches)
    losses = layer_major_step(model, batches, WEIGHTS, handles=[], **kw)
    if kw.get("moe_group", 1) == 1:
        assert all(torch.equal(a, b) for a, b in zip(losses, want))
    got = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert got.keys() == ref.keys() and len(got) > 0
    for n in ref:
        torch.testing.assert_close(got[n], ref[n], rtol=1e-5, atol=1e-7, msg=n)
    model.zero_grad(set_to_none=True)
    return losses, want


@pytest.mark.parametrize("reentrant", [False, True], ids=["nonreentrant", "reentrant"])
@pytest.mark.parametrize("family", CLASSES)
def test_packed_rows_train_as_the_stock_loop_does(family, reentrant, request):
    model = _model(family, reentrant, request)
    _same_as_stock(model, _packed(ONE, 1))
    two = _packed(TWO, 2)
    _same_as_stock(model, two)
    # the rows are a real test: without their positions the stock loop itself reads another loss
    bare = [{k: v for k, v in b.items() if k != "position_ids"} for b in two]
    assert [float(a) == float(b) for a, b in zip(_stock(model, two)[0], _stock(model, bare)[0])] == [False, True, False]


@pytest.mark.parametrize("family", [c for c in CLASSES if c != "gemma4"])
def test_packed_rows_with_moe_group(family, request):
    model = _model(family, False, request)
    for cuts, seed in ((ONE, 1), (TWO, 2)):
        losses, want = _same_as_stock(model, _packed(cuts, seed), moe_group=2)
        for a, b in zip(losses, want):
            torch.testing.assert_close(a, b, rtol=1e-6, atol=0)


@pytest.mark.parametrize("group", [1, 2])
@pytest.mark.parametrize("family", CLASSES)
def test_the_old_behaviour_is_refused_at_the_later_step(monkeypatch, family, group, request):
    """The mutant: the preamble drops the batch's positions. The first step cannot tell; the second must."""
    if family == "gemma4" and group > 1:
        pytest.skip("moe_group > 1 does not support Gemma-4")
    model = _model(family, False, request)
    real = lm._preamble
    monkeypatch.setattr(lm, "_preamble", lambda m, i, c, b: real(m, i, c, {k: v for k, v in b.items() if k != "position_ids"}))
    layer_major_step(model, _packed(ONE, 1), WEIGHTS, handles=[], moe_group=group)
    model.zero_grad(set_to_none=True)
    with pytest.raises(LayerMajorDriftError, match=r"micro-batch\(es\) \[0, 2\] lose torch.equal"):
        layer_major_step(model, _packed(TWO, 2), WEIGHTS, handles=[], moe_group=group)
    assert all(p.grad is None for p in model.parameters())     # no backward ran


def _watch(model):
    """Each forward of the model, in order: "stock" for the guard's, "head" for the step's own head-only call."""
    calls = []
    model.register_forward_pre_hook(lambda m, a, kw: calls.append("stock" if kw.get("input_ids") is not None else "head"),
                                    with_kwargs=True)
    return calls


def test_the_guard_runs_again_for_a_new_kind_and_for_that_micro_batch_alone(request):
    model = _model("qwen3", False, request)
    calls = _watch(model)

    def step(batches):
        calls.clear()
        layer_major_step(model, batches, WEIGHTS, handles=[])
        return list(calls)

    # the guard's forwards come first, so they never sit on top of the step's saved state
    assert step(_packed(ONE, 1)) == ["stock"] * (M + 1) + ["head"] * M
    assert step(_packed(ONE, 2)) == ["head"] * M
    assert step(_packed((0, 5, 0), 3)) == ["stock"] * 2 + ["head"] * M       # the new micro-batch, twice
    assert step(_packed(TWO, 4)) == ["head"] * M
    padded = _packed(ONE, 5)
    for b in padded:
        b.pop("position_ids")
        b["attention_mask"] = torch.ones_like(b["input_ids"])
    assert step(padded) == ["stock"] * (M + 1) + ["head"] * M                 # a mask that hides nothing: a kind of its own
    padded[2]["attention_mask"][1, T - 2:] = 0
    assert step(padded) == ["stock"] * 2 + ["head"] * M
    assert step(padded) == ["head"] * M


def test_rows_wider_than_the_sliding_window_are_a_kind_of_their_own(monkeypatch, request):
    """A preamble that builds the wrong mask shows only on rows the window cuts: Gemma-4's sliding layers here."""
    import transformers.masking_utils as mu

    model = _model("gemma4", False, request)
    window = model.model.config.sliding_window
    narrow = [{k: v[:, :window] for k, v in b.items()} for b in _packed(ONE, 1)]
    monkeypatch.setattr(lm, "_preamble", _with_full_masks(lm._preamble, mu))
    layer_major_step(model, narrow, WEIGHTS, handles=[])
    model.zero_grad(set_to_none=True)
    with pytest.raises(LayerMajorDriftError, match=r"\[0, 1, 2\] lose torch.equal"):
        layer_major_step(model, _packed(ONE, 2), WEIGHTS, handles=[])
    assert all(p.grad is None for p in model.parameters())


def _with_full_masks(real, mu):
    def preamble(*a):
        sliding, mu.create_sliding_window_causal_mask = mu.create_sliding_window_causal_mask, mu.create_causal_mask
        try:
            return real(*a)
        finally:
            mu.create_sliding_window_causal_mask = sliding
    return preamble


def test_a_refused_kind_is_not_taken_as_checked(monkeypatch, request):
    model = _model("qwen3", False, request)
    real = lm._preamble
    layer_major_step(model, _packed(ONE, 1), WEIGHTS, handles=[])
    monkeypatch.setattr(lm, "_preamble", lambda m, i, c, b: real(m, i, c, {k: v for k, v in b.items() if k != "position_ids"}))
    for _ in range(2):
        with pytest.raises(LayerMajorDriftError):
            layer_major_step(model, _packed(TWO, 2), WEIGHTS, handles=[])


@pytest.mark.parametrize("key", ["token_type_ids", "num_items_in_batch", "inputs_embeds"])
def test_an_unknown_batch_key_is_refused_by_name(key, request):
    model = _model("qwen3", False, request)
    calls = _watch(model)
    batches = _packed(ONE, 1)
    batches[1][key] = torch.ones(1)
    with pytest.raises(ValueError, match=rf"micro-batch 1 holds \['{key}'\]"):
        layer_major_step(model, batches, WEIGHTS, handles=[])
    assert not calls and model not in lm._VERIFIED
