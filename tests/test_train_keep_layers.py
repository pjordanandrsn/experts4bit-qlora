# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""E4B_TRAIN_KEEP_LAYERS_GB: the trainer keeps whole decoder layers (engines/keep_layers.py) instead of recomputing them, also with the padding left out of the experts. On
test_keep_layers.py's tiny model, whose stand-ins run on a CPU: the same bytes, no more held than is priced, and what the trainer does when the card is full. No time and no card's peak."""
from __future__ import annotations

import contextlib
import weakref

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")
pytest.importorskip("nf4_qlora")

import test_dnm_card as small  # noqa: E402
import test_dnm_loop as loop  # noqa: E402
import test_keep_layers as layers  # noqa: E402
import test_train_pad_experts as pads  # noqa: E402
from experts4bit_qlora import recipe  # noqa: E402
from experts4bit_qlora import train as T  # noqa: E402
from experts4bit_qlora.engines import kept_tensors  # noqa: E402
from experts4bit_qlora.engines import pad_experts as P  # noqa: E402
from experts4bit_qlora.engines import train_determinism as deterministic  # noqa: E402

_cpu, checkpoint, card, rows, trained = layers._cpu, layers.checkpoint, small.card, small.rows, loop.trained
_model = layers._model


def step(model, left_out, mask):
    """One step of three micro-batches of other shapes, as the trainer makes it: each loss, and every adapter's gradient."""
    model.zero_grad(set_to_none=True)
    losses = []
    for ids, labels, att in pads.micro_batches():
        with P.computing(P.real_places(att) if left_out else None):
            loss = model(input_ids=ids, labels=labels, attention_mask=att if mask else None).loss
        (loss / 3).backward()
        losses.append(loss.detach())
    return losses, {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("buckets", ["auto", "1"])
@pytest.mark.parametrize("mask", [True, False], ids=["mask", "no mask"])
@pytest.mark.parametrize("n", [1, layers.LAYERS])
def test_with_the_padding_left_out_a_kept_layer_gives_the_recomputed_ones_bytes(checkpoint, monkeypatch, n, mask, buckets):
    monkeypatch.setenv("NF4_QLORA_PAD_BUCKETS", buckets)
    monkeypatch.setenv(kept_tensors.COMPACT, "1")                      # the setting turns it on for all layers, so both sides have it
    got = {}
    for gb in (None, 50.0):
        model = _model(checkpoint, monkeypatch, gb=gb)
        P.leave_padding_out(model)
        if gb:
            model._e4b_kept_layers.choose = lambda *_: n
        got[gb] = step(model, True, mask)
        assert gb is None or model._e4b_kept_layers.report()["layer_passes_kept"] == 3 * n
        P.compute_padding_again(model)
    assert P.STATS["left_out"] > 0 and got[None][1] and got[None][1].keys() == got[50.0][1].keys()
    assert all(torch.equal(a, b) for a, b in zip(got[None][0], got[50.0][0])) and all(torch.equal(g, got[50.0][1][k]) for k, g in got[None][1].items())


@pytest.mark.parametrize("left_out", [True, False])
def test_a_kept_layer_holds_no_more_than_its_price_with_the_padding_left_out(checkpoint, monkeypatch, left_out):
    ids = torch.randint(0, layers.VOCAB, (2, 256), generator=torch.Generator().manual_seed(3))
    mask = torch.ones_like(ids)
    mask[-1, 96:] = 0                                                  # on the right, as the trainer pads

    def made(*a, **k):
        model = _model(*a, **k)
        P.leave_padding_out(model)
        return model
    monkeypatch.setattr(layers, "_model", made)
    with P.computing(P.real_places(mask) if left_out else None):
        held, what = layers._held_by_a_layer(checkpoint, monkeypatch, dict(input_ids=ids, labels=ids, attention_mask=mask))
    price = recipe.kept_layer_bytes(layers.describe_moe(checkpoint), layers._setup(), 512, 256)
    assert 0 < held <= price, (held, price, sorted(what.items(), key=lambda x: -abs(x[0][0] * x[1]))[:12])
    if not left_out:
        assert held > 0.75 * price


# -- the trainer's own main() --------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("left_out", ["0", "1"])
def test_the_trainer_ends_where_it_ends_without_it(trained, monkeypatch, left_out):
    monkeypatch.setenv(P.ENV, left_out)
    monkeypatch.setenv(kept_tensors.COMPACT, "1")
    without = trained("both")
    monkeypatch.setenv(T.KEEP_ENV, "50")
    doc = trained("both")
    assert [s["loss"] for s in doc["steps"]] == [s["loss"] for s in without["steps"]] and doc["held_out"] == without["held_out"] and doc["batches"] == without["batches"]
    said = [x for x in doc["log"] if " kept instead of " in x or "kept layers:" in x]
    passes = len(doc["batches"]) * layers.LAYERS
    assert len(said) == 2 and "under 50 GB (E4B_TRAIN_KEEP_LAYERS_GB)" in said[0] and f"kept layers: {passes} of {passes} layer passes" in said[1]
    assert not any(" kept instead of " in x or "kept layers:" in x for x in without["log"])


@pytest.mark.parametrize("times", [1, 2])
def test_a_full_card_ends_the_keeping_first_and_halves_the_budget_only_then(trained, monkeypatch, times):
    monkeypatch.setenv(kept_tensors.COMPACT, "1")
    monkeypatch.setenv(T.KEEP_ENV, "50")
    failed = []

    def low(Trainer):
        Trainer._MIN_TOKEN_BUDGET = 16

    @contextlib.contextmanager
    def full():
        if len(failed) < times:
            failed.append(1)
            raise torch.cuda.OutOfMemoryError("stand-in")
        with backward():
            yield
    backward = deterministic.deterministic_backward
    monkeypatch.setattr(deterministic, "deterministic_backward", full)
    doc = trained("both", low)
    ooms = [x for x in doc["log"] if "[oom]" in x]
    assert len(ooms) == times and "recomputed from here on" in ooms[0] and doc["budget"] == (96 if times == 1 else 48)
    assert not any("kept layers:" in x for x in doc["log"])            # nothing was kept to the end
    monkeypatch.delenv(T.KEEP_ENV)
    monkeypatch.setitem(loop.red.COMMON, "TOKEN_BUDGET", str(doc["budget"]))
    failed.extend([1] * 9)
    clean = trained("both", low)
    assert [s["loss"] for s in doc["steps"]] == [s["loss"] for s in clean["steps"]] and doc["held_out"] == clean["held_out"]


def test_the_trainer_does_not_hold_the_logits_in_the_backward(trained, monkeypatch):
    logits, seen = [], []

    def watched(Trainer):
        load = Trainer.load_moe_4bit_streaming

        def loaded(*a, **k):
            model, rest = load(*a, **k)
            model.register_forward_hook(lambda m, args, out: logits.append(weakref.ref(out.logits)) if m.training else None)
            return model, rest
        Trainer.load_moe_4bit_streaming = loaded

    @contextlib.contextmanager
    def looks():
        seen.append(logits[-1]() is None)
        with backward():
            yield
    backward = deterministic.deterministic_backward
    monkeypatch.setattr(deterministic, "deterministic_backward", looks)
    doc = trained("both", watched)
    assert len(seen) == len(doc["batches"]) and all(seen)


@pytest.mark.parametrize("env, says", [
    ({T.KEEP_ENV: "lots"}, "a peak in GB"), ({T.KEEP_ENV: "-1"}, "a peak in GB"), ({T.KEEP_ENV: "inf"}, "a peak in GB"), ({T.KEEP_ENV: "nan"}, "a peak in GB"),
    ({T.KEEP_ENV: "24", "FAST_TRAIN": "0"}, "FAST_TRAIN=1"), ({T.KEEP_ENV: "24", "OFFLOAD_EXPERTS": "1"}, "OFFLOAD_EXPERTS=0"), ({T.KEEP_ENV: "24", "TRAIN_ROUTER": "1"}, "TRAIN_ROUTER=0"),
    ({T.KEEP_ENV: "24", "TRAIN_EXPERTS": "0"}, "TRAIN_EXPERTS=1"), ({T.KEEP_ENV: "24", "TRAIN_ATTENTION": "0"}, "TRAIN_ATTENTION=1"), ({T.KEEP_ENV: "24", "QUANT_TYPE": "fp4"}, "QUANT_TYPE=nf4")],
    ids=lambda x: " ".join(f"{k[-14:]}={v}" for k, v in x.items()) if isinstance(x, dict) else "")
def test_what_it_cannot_do_is_refused_before_the_load(trained, monkeypatch, env, says):
    def none(Trainer):
        for k, v in env.items():                                       # after the run's own variables, which name some of these
            monkeypatch.setenv(k, v)
            if hasattr(Trainer, k):
                setattr(Trainer, k, v if k == "QUANT_TYPE" else v == "1")
        Trainer.load_moe_4bit_streaming = lambda *a, **k: pytest.fail("the model was loaded")
    with pytest.raises(SystemExit, match=says):
        trained("both", none)


def test_what_only_the_model_shows_is_refused_with_the_reason(trained, monkeypatch):
    monkeypatch.setenv(T.KEEP_ENV, "50")
    monkeypatch.setenv("E4B_MOE_KEEP_LAYERS", "1")
    with pytest.raises(SystemExit, match="E4B_TRAIN_KEEP_LAYERS_GB=50: keep_layers_under: .*use one of the two"):
        trained("both")


@pytest.mark.parametrize("value", ["", "0", "0.0"])
def test_without_a_number_every_layer_is_recomputed(monkeypatch, value):
    monkeypatch.setenv(T.KEEP_ENV, value)
    assert T._keep_layers_gb() is None
