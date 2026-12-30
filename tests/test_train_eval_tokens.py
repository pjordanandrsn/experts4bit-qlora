# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""``EVAL_TOKENS``: a held-out evaluation with rows of like length in one forward gives the number that it gives row by row. CPU only, on a tiny Qwen3-MoE. What it saves on a card, no
test here says."""
import random
import weakref

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from experts4bit_qlora import train  # noqa: E402


@pytest.fixture()
def model(monkeypatch):
    torch.manual_seed(0)
    monkeypatch.setattr(train, "DEVICE", "cpu")
    config = transformers.Qwen3MoeConfig(vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                         head_dim=8, num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1)
    made = transformers.Qwen3MoeForCausalLM(config).float()
    made.seen, real = [], made.forward

    def forward(input_ids=None, **k):
        made.seen.append((tuple(input_ids.shape), "labels" in k, k.get("attention_mask") is not None))
        if made.fails and input_ids.shape[0] > 1:
            made.fails -= 1
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.20 GiB")
        return real(input_ids=input_ids, **k)
    made.fails, made.forward = 0, forward
    return made


def _rows(n=40):
    """Questions of different length, whose last few tokens alone are asked for. The long rows are the hard ones: their answers are random and those of the short ones are not."""
    rng, rows = random.Random(0), []
    for i in range(n):
        size = 6 + rng.randrange(60)
        ids = [rng.randrange(1, 64) if size > 30 else 1 + i % 3 for _ in range(size)]
        rows.append({"input_ids": ids, "labels": [-100] * (size // 2) + ids[size // 2:]})
    return rows


def _look(model, monkeypatch, tokens, rows):
    monkeypatch.setattr(train, "EVAL_TOKENS", tokens)
    model.seen.clear()
    return train.eval_loss(model, rows), list(model.seen)


@pytest.mark.parametrize("mask", ["1", "0"])
def test_rows_together_give_the_number_that_they_give_alone(model, monkeypatch, mask):
    monkeypatch.setenv("E4B_TRAIN_PAD_MASK", mask)
    rows = _rows()
    alone, one_by_one = _look(model, monkeypatch, 0, rows)
    assert one_by_one == [((1, len(r["input_ids"])), True, False) for r in rows]          # what it always was
    together, seen = _look(model, monkeypatch, 256, rows)
    assert together == pytest.approx(alone, rel=1e-5) and sum(shape[0] for shape, *_ in seen) == len(rows) and len(seen) < len(rows) / 3
    assert all(n * width <= 256 and not labels and masked == (mask == "1") for (n, width), labels, masked in seen)
    losses = [torch.tensor(x) for x in train._eval_losses(model, rows)]
    asked = torch.tensor([sum(x != -100 for x in r["labels"][1:]) for r in sorted(rows, key=lambda r: len(r["input_ids"]))])
    assert abs((torch.stack(losses) * asked).sum() / asked.sum() - alone) > 50e-5 * alone  # by tokens it would be another number, fifty times as far as is allowed above


def test_a_row_without_an_answer_is_left_out_both_ways(model, monkeypatch):
    rows = _rows(8)
    want = _look(model, monkeypatch, 0, rows)[0]
    rows.insert(3, {"input_ids": [5] * 9, "labels": [-100] * 9})
    assert _look(model, monkeypatch, 0, rows)[0] == want and _look(model, monkeypatch, 256, rows)[0] == pytest.approx(want, rel=1e-5)


def test_what_does_not_fit_together_goes_one_by_one_and_any_other_error_is_one(model, monkeypatch):
    rows = _rows()
    want, _ = _look(model, monkeypatch, 0, rows)
    model.fails = 2
    got, seen = _look(model, monkeypatch, 256, rows)
    assert got == pytest.approx(want, rel=1e-5) and model.fails == 0 and sum(labels for _, labels, _ in seen) == sum(shape[0] for shape, *_ in [s for s in seen if s[0][0] > 1][:2])
    alone = model.forward

    def forward(input_ids=None, **k):
        if input_ids.shape[0] > 1:
            raise RuntimeError("shapes do not match")
        return alone(input_ids=input_ids, **k)
    model.forward = forward
    with pytest.raises(RuntimeError, match="shapes"):
        _look(model, monkeypatch, 256, rows)


def test_running_out_of_memory_while_the_rows_are_counted_ends_nothing_either(model, monkeypatch):
    rows, real, n = _rows(), torch.nn.functional.cross_entropy, [0]
    want, _ = _look(model, monkeypatch, 0, rows)

    def cross_entropy(*a, **k):
        n[0] += 1
        if n[0] == 5:                                      # in the middle of a forward's rows: none of them may count twice
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.30 GiB")
        return real(*a, **k)
    monkeypatch.setattr(torch.nn.functional, "cross_entropy", cross_entropy)
    got, seen = _look(model, monkeypatch, 256, rows)
    assert got == pytest.approx(want, rel=1e-5) and any(labels for _, labels, _ in seen) and len(list(train._eval_losses(model, rows))) == len(rows)


def test_one_forwards_logits_are_gone_before_the_next_one(model, monkeypatch):
    real, held, alive = model.forward, [], []

    def forward(**k):
        alive.append(sum(x() is not None for x in held))
        out = real(**k)
        held.append(weakref.ref(out.logits.untyped_storage()))
        return out
    monkeypatch.setattr(model, "forward", forward)
    _look(model, monkeypatch, 256, _rows())
    assert len(alive) > 3 and not any(alive)


def test_a_model_with_a_routers_loss_keeps_its_rows_alone(model, monkeypatch):
    model.config.output_router_logits = True
    rows = _rows(6)
    _, seen = _look(model, monkeypatch, 256, rows)
    assert len(seen) == len(rows) and all(labels for _, labels, _ in seen)


def test_nothing_of_it_is_kept_for_a_gradient(model, monkeypatch):
    monkeypatch.setattr(train, "EVAL_TOKENS", 256)
    model.train()
    train.eval_loss(model, _rows(6))
    assert all(p.grad is None for p in model.parameters()) and not model.training
