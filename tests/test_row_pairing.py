# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""``pair_by_length``: the same rows a step, less padding, and the same gradient. CPU, a tiny random Qwen3-MoE in float64; no 4-bit kernel."""
import random

import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")

from experts4bit_qlora.engines.layer_major import layer_major_step  # noqa: E402
from experts4bit_qlora.row_pairing import pair_by_length  # noqa: E402
from experts4bit_qlora.train import _pad_batch  # noqa: E402

VOCAB = 97


def _row(length, trained, seed=0):
    """``length`` random tokens, of which the last ``trained`` are the answer."""
    ids = random.Random(1000 * seed + length).choices(range(1, VOCAB), k=length)
    return {"input_ids": ids, "labels": [-100] * (length - trained) + ids[length - trained:]}


def _slots(rows):
    return len(rows) * max(len(r["input_ids"]) for r in rows)


def test_by_hand():
    a, b, c, d = _row(4, 1), _row(9, 5), _row(8, 2), _row(3, 3)       # d is all answer: its first token is never predicted
    groups, weights = pair_by_length([[a, b], [c, d]])
    assert groups == [[b, c], [a, d]] and weights == [7 / 10, 3 / 10]


@pytest.mark.parametrize("seed", range(40))
def test_the_same_rows_and_no_micro_batch_grows(seed):
    r = random.Random(seed)
    groups = [[_row(n := r.randint(2, 200), r.choice((0, r.randint(1, n))), seed) for _ in range(r.randint(1, 6))]
              for _ in range(r.randint(1, 6))]
    groups[0].append(_row(50, 9, seed))
    before = [list(g) for g in groups]
    out, weights = pair_by_length(groups)
    assert groups == before                                           # the caller's lists are left alone
    assert sorted(id(x) for g in out for x in g) == sorted(id(x) for g in groups for x in g)
    assert [len(g) for g in out] == [len(g) for g in groups] and all(_slots(n) <= _slots(o) for n, o in zip(out, groups))
    assert sum(weights) == pytest.approx(1)
    assert all(weights) or not all(_share(groups))                    # a micro-batch without an answer only where the caller had one
    assert sum(map(_slots, pair_by_length(out)[0])) == sum(map(_slots, out))   # nothing left to gain by pairing again


def test_a_step_without_an_answer_is_refused():
    with pytest.raises(ValueError, match="no row of this step"):
        pair_by_length([[_row(5, 0)], [_row(7, 0)]])


# ---- the gradient ---------------------------------------------------------------------------------------------------
STEP = [[_row(5, 1, 1), _row(30, 24, 1)], [_row(6, 5, 2), _row(28, 3, 2)], [_row(12, 9, 3), _row(13, 2, 3)]]


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        hidden_size=64, intermediate_size=128, moe_intermediate_size=32, num_experts=8, num_experts_per_tok=2, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=VOCAB, max_position_embeddings=64, decoder_sparse_step=1,
        norm_topk_prob=True, experts_implementation="eager")).double()   # the default expert kernel has no float64
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.config.use_cache = False
    return m.train()


def _step(model, groups, weights, layer_major=False):
    """One accumulation step: its loss and each parameter's gradient."""
    model.zero_grad(set_to_none=True)
    batches = [dict(zip(("input_ids", "labels", "attention_mask"), _pad_batch(g, 0, "cpu"))) for g in groups]
    if layer_major:
        losses = layer_major_step(model, batches, weights)
    else:
        losses = []
        for b, w in zip(batches, weights):
            loss = model(**b).loss
            (loss * w).backward()
            losses.append(loss.detach())
    return sum(w * float(x) for w, x in zip(weights, losses)), {n: p.grad.clone() for n, p in model.named_parameters()}


def _apart(a, b):
    """The relative distance of the two gradients, one number per parameter."""
    return [float((a[n] - b[n]).norm() / b[n].norm()) for n in b]


def _share(groups):
    """Each micro-batch's part of the trained tokens, counted from the padded labels as the loss sees them."""
    n = [int((_pad_batch(g, 0, "cpu")[1][:, 1:] != -100).sum()) for g in groups]
    return [x / sum(n) for x in n]


@pytest.mark.parametrize("layer_major", [False, True], ids=["standard", "layer-major"])
def test_the_gradient_is_the_unpaired_one(model, layer_major):
    paired, weights = pair_by_length(STEP)
    assert paired != STEP and sum(map(_slots, paired)) < sum(map(_slots, STEP)) and weights == _share(paired)
    loss, grad = _step(model, paired, weights, layer_major)
    alone = [[r] for g in STEP for r in g]                            # no padding at all
    for name, other in (("unpaired", STEP), ("row by row", alone)):
        want_loss, want = _step(model, other, _share(other), layer_major)
        assert loss == pytest.approx(want_loss, rel=1e-6), name       # transformers takes the loss and the softmaxes in float32
        assert max(_apart(grad, want)) < 1e-6, name
    _, equal = _step(model, paired, [1 / 3] * 3, layer_major)         # what the weights are for
    assert min(_apart(equal, grad)) > 0.05


@pytest.mark.parametrize("layer_major", [False, True], ids=["standard", "layer-major"])
def test_no_micro_batch_is_left_without_an_answer(model, layer_major):
    """By length alone the two rows without an answer would share one, and its loss would be nan."""
    step = [[_row(30, 0), _row(5, 3)], [_row(28, 0), _row(6, 3)]]
    groups, weights = pair_by_length(step)
    assert groups == step and weights == [0.5, 0.5]
    loss, grad = _step(model, groups, weights, layer_major)
    want_loss, want = _step(model, [step[0][1:], step[1][1:]], weights, layer_major)      # a row without an answer adds nothing
    assert loss == pytest.approx(want_loss, rel=1e-6) and max(_apart(grad, want)) < 1e-6
