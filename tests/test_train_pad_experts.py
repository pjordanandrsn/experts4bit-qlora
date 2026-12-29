# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""E4B_TRAIN_PAD_EXPERTS=0 (engines/pad_experts.py): the experts leave the padding out in training. On test_keep_layers.py's tiny model, whose stand-ins run on a CPU: every token's
loss and gradient stay, each recompute has its own micro-batch's places, and the trainer follows the switch in both of its loops. What it saves on a card, no test shows."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")
pytest.importorskip("nf4_qlora")

import test_dnm_card as small  # noqa: E402
import test_dnm_loop as loop  # noqa: E402
import test_keep_layers as layers  # noqa: E402
from experts4bit_qlora import train as T  # noqa: E402
from experts4bit_qlora.engines import down_skip  # noqa: E402
from experts4bit_qlora.engines import pad_experts as P  # noqa: E402
from experts4bit_qlora.engines.fast import enable_fast_train  # noqa: E402
from experts4bit_qlora.engines.layer_major import layer_major_step  # noqa: E402
from experts4bit_qlora.lora import ExpertsLoRA, add_attention_lora  # noqa: E402

_cpu, checkpoint, card, rows, trained = layers._cpu, layers.checkpoint, small.card, small.rows, loop.trained
#: three micro-batches with other widths, other padding and other numbers of tokens: 30, 23 and 41
LENGTHS = ((17, 4, 9), (11, 12), (3, 25, 13))
WEIGHTS = [1 / 3] * 3


def micro_batches():
    out = []
    for m, lengths in enumerate(LENGTHS):
        ids = [[1 + (7 * i + 5 * r + 11 * m) % (layers.VOCAB - 1) for i in range(n)] for r, n in enumerate(lengths)]
        out.append(T._pad_batch([{"input_ids": x, "labels": [-100] * 2 + x[2:]} for x in ids], 0, "cpu"))
    return out


def model_of(checkpoint, way="fused", reentrant=True):
    """The trainer's model: adapters on experts and attention, none of them zero, so that each gets a gradient."""
    from experts4bit_qlora.loader import load_moe_4bit_streaming
    model, _ = load_moe_4bit_streaming(checkpoint, "cpu", torch.float32, 4, 8, offload=False, pin=False)
    add_attention_lora(model, 4, 8, torch.float32)
    g = torch.Generator().manual_seed(5)
    for n, p in model.named_parameters():
        p.requires_grad_("lora_" in n)
        if "lora_" in n:
            p.data.copy_(0.05 * torch.randn(p.shape, generator=g))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    model.enable_input_require_grads()
    if way == "fused":
        assert enable_fast_train(model, dgrad=True, absmax_dq=False) == layers.LAYERS
    return model.train()


def stacks(model):
    return [m for m in model.modules() if isinstance(m, ExpertsLoRA)]


def step(model, major, places=True, mask=True):
    """One accumulation step. (the losses, every adapter's gradient, how many places each expert call was given, whether it was a recompute)."""
    seen, back = [], []
    hooks = [m.register_forward_pre_hook(lambda mod, a: seen.append((a[0].shape[0], bool(back)))) for m in stacks(model)]
    model.zero_grad(set_to_none=True)
    data = [(ids, lbl, att if mask else None, P.real_places(att) if places else None) for ids, lbl, att in micro_batches()]
    if major:
        real = torch.Tensor.backward
        torch.Tensor.backward = lambda self, *a, **k: (back.append(1), real(self, *a, **k))[1]
        try:
            losses = layer_major_step(model, [{"input_ids": i, "labels": b, "attention_mask": a, **({"real_places": p} if places else {})} for i, b, a, p in data], WEIGHTS, handles=[])
        finally:
            torch.Tensor.backward = real
    else:
        losses = []
        for (ids, lbl, att, p), w in zip(data, WEIGHTS):
            with P.computing(p):
                out = model(input_ids=ids, labels=lbl, attention_mask=att)
            back.append(1)
            (out.loss * w).backward()
            back.clear()
            losses.append(out.loss.detach())
    for h in hooks:
        h.remove()
    return [x.item() for x in losses], {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}, seen


def furthest(a, b):
    """The furthest gradient, as a share of its own size."""
    assert a.keys() == b.keys() and len(a) == (4 + 8) * layers.LAYERS
    return max(((a[n] - b[n]).norm() / a[n].norm()).item() for n in a)


REAL, ALL = [sum(x) for x in LENGTHS], [len(x) * max(x) for x in LENGTHS]


@pytest.mark.parametrize("mask", [True, False], ids=["mask", "no mask"])
@pytest.mark.parametrize("way", ["fused", "reference"])
@pytest.mark.parametrize("reentrant", [True, False], ids=["reentrant", "non-reentrant"])
@pytest.mark.parametrize("major", [False, True], ids=["one by one", "layer-major"])
def test_every_loss_and_gradient_stays_and_each_call_has_its_own_tokens(checkpoint, monkeypatch, major, reentrant, way, mask):
    if not reentrant:
        monkeypatch.setenv("E4B_CKPT_OFFLOAD", "0")        # or the fused path puts e4b's own checkpoint in
    model = model_of(checkpoint, way, reentrant)
    losses, grads, seen = step(model, major, places=False, mask=mask)
    assert {n for n, _ in seen} == set(ALL)
    assert P.leave_padding_out(model) == layers.LAYERS
    fewer, less, calls = step(model, major, mask=mask)
    assert fewer == pytest.approx(losses, rel=2e-6) and furthest(grads, less) < 2e-5
    assert {n for n, _ in calls} == set(REAL) and len(calls) >= len(seen) // 2
    for real, every in zip(REAL, ALL):                     # as often in the recompute as before, for each micro-batch by itself
        assert calls.count((real, True)) == seen.count((every, True)) == layers.LAYERS
    P.compute_padding_again(model)
    again = step(model, major, places=False, mask=mask)
    assert again[0] == losses and furthest(grads, again[1]) == 0 and {n for n, _ in again[2]} == set(ALL)


@pytest.mark.parametrize("major", [False, True], ids=["one by one", "layer-major"])
@pytest.mark.parametrize("full", [0, 1, 2])
def test_a_micro_batch_without_padding_beside_padded_ones(checkpoint, monkeypatch, major, full):
    lengths = [*LENGTHS[:full], (12, 12), *LENGTHS[full + 1:]]
    monkeypatch.setitem(globals(), "LENGTHS", lengths)
    model = model_of(checkpoint)
    losses, grads, _ = step(model, major, places=False)
    P.leave_padding_out(model)
    fewer, less, calls = step(model, major)
    assert fewer == pytest.approx(losses, rel=2e-6) and furthest(grads, less) < 2e-5
    assert [calls.count((sum(x), True)) for x in lengths] == [layers.LAYERS] * 3 and {n for n, _ in calls} == {sum(x) for x in lengths}


def test_the_first_steps_guard_leaves_the_padding_out_too_and_looks_again_at_a_new_kind(checkpoint):
    """Rows with positions of their own bring the guard's changed copies in, whose forwards must have the places as well."""
    model, seen = model_of(checkpoint), []
    P.leave_padding_out(model)
    for m in stacks(model):
        m.register_forward_pre_hook(lambda mod, a: seen.append(a[0].shape[0]))
    ids, lbl, att = micro_batches()[0]
    ones = {"input_ids": ids[:1], "labels": lbl[:1], "position_ids": torch.arange(17).expand(1, -1)}         # its first row is the longest
    batch = {"input_ids": ids, "labels": lbl, "position_ids": torch.arange(17).expand(3, -1), "real_places": P.real_places(att)}

    def calls(*batches):
        seen.clear()
        layer_major_step(model, list(batches), [1 / len(batches)] * len(batches), handles=[])
        return len(seen) / layers.LAYERS
    first = calls(batch)
    assert set(seen) == {30} and first == 6                # forward twice and once more, a copy both ways, the step's own forward and its recompute: less the one compared
    assert calls(batch) == 2 and set(seen) == {30}         # the same kind again: the step alone
    assert calls(ones) > 2 and set(seen) == {17}           # without padding to leave out it is another kind
    assert calls(ones) == 2 and calls(batch) == 2


def test_a_padded_place_gets_zeros_and_the_backward_holds_no_output(checkpoint):
    out = torch.randn(4, 3, requires_grad=True)
    with P.computing(P.RealPlaces(torch.tensor([0, 1, 4, 5]), 7)):
        full = P._put_back(None, None, out * 1)
    assert torch.equal(full[[0, 1, 4, 5]], out) and not full[[2, 3, 6]].any() and full.shape == (7, 3)
    assert not [x for x in dir(full.grad_fn) if x.startswith("_saved")] and not full.grad_fn.saved_tensors
    w = torch.randn(7, 3)
    (full * w).sum().backward()
    assert torch.equal(out.grad, w[[0, 1, 4, 5]])


def test_nothing_reads_what_stands_at_a_padded_place(checkpoint, monkeypatch):
    """The reason why the padding can be left out: with any numbers there, the tokens' losses and gradients are the same."""
    model = model_of(checkpoint)
    P.leave_padding_out(model)
    losses, grads, _ = step(model, False, mask=False)

    def noise(module, args, out):
        full = put(module, args, out)
        if full is None:
            return None
        there = torch.ones(full.shape[0], dtype=torch.bool)
        there[P._NOW.index] = False
        return torch.where(there[:, None], torch.full_like(full, 3.0), full)
    put, model = P._put_back, model_of(checkpoint)
    monkeypatch.setattr(P, "_put_back", noise)
    P.leave_padding_out(model)
    other, less, _ = step(model, False, mask=False)
    assert other == pytest.approx(losses, rel=2e-6) and furthest(grads, less) < 2e-5


@pytest.mark.parametrize("major", [False, True], ids=["one by one", "layer-major"])
def test_these_tests_see_a_token_that_is_left_out(checkpoint, monkeypatch, major):
    model, real = model_of(checkpoint), P.real_places
    P.leave_padding_out(model)
    _, grads, _ = step(model, major)
    monkeypatch.setattr(P, "real_places", lambda mask: P.RealPlaces(real(mask).index[1:], mask.numel()))
    assert furthest(grads, step(model, major)[1]) > 1e-2


def test_a_recompute_with_another_micro_batchs_places_would_be_refused_or_seen(checkpoint, monkeypatch):
    """What the checkpoint carries is needed: in layer-major the last forward's places are another micro-batch's."""
    model = model_of(checkpoint)
    P.leave_padding_out(model)
    last = P.real_places(micro_batches()[-1][2])
    monkeypatch.setattr(P, "_carried", lambda checkpoint: lambda fn, *a, **k: checkpoint(lambda *x: _under(last if torch.is_grad_enabled() else P._NOW, fn, x), *a, **k))
    P.compute_padding_again(model)
    P.leave_padding_out(model)
    with pytest.raises(ValueError, match="and the micro-batch has 75"):
        step(model, True)


def _under(places, fn, args):
    with P.computing(places):
        return fn(*args)


def test_checkpointing_that_is_switched_on_again_costs_time_and_no_gradient(checkpoint, monkeypatch):
    model = model_of(checkpoint)
    P.leave_padding_out(model)
    _, grads, _ = step(model, False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    _, less, seen = step(model, False)
    assert furthest(grads, less) < 2e-5 and {n for n, back in seen if back} == set(ALL) and {n for n, back in seen if not back} == set(REAL)
    now = [m._gradient_checkpointing_func for m in model.modules() if "_gradient_checkpointing_func" in m.__dict__]
    P.compute_padding_again(model)                         # and what was set since stays
    assert now and [m._gradient_checkpointing_func for m in model.modules() if "_gradient_checkpointing_func" in m.__dict__] == now


def test_it_is_put_in_first_and_taken_out_whole(checkpoint):
    model = model_of(checkpoint)
    for m in stacks(model):
        m.register_forward_pre_hook(lambda *a: None)
    state = lambda: [(list(m._forward_pre_hooks), list(m._forward_hooks), m.__dict__.get("_gradient_checkpointing_func")) for m in model.modules()]  # noqa: E731
    before = state()
    P.leave_padding_out(model)
    assert all(next(iter(m._forward_pre_hooks.values())) is P._select for m in stacks(model)) and state() != before          # so an offload stages the tokens' experts only
    with pytest.raises(RuntimeError, match="already"):
        P.leave_padding_out(model)
    P.compute_padding_again(model)
    assert state() == before and not P.padding_is_left_out(model)
    P.compute_padding_again(model)                         # nothing left to undo


def test_without_places_or_padding_every_place_is_computed(checkpoint):
    assert P.real_places(torch.ones(2, 5, dtype=torch.long)) is None
    got = P.real_places(torch.tensor([[1, 1, 0], [1, 0, 0]]))
    assert got.index.tolist() == [0, 1, 3] and got.places == 6
    with pytest.raises(ValueError, match="without a single token"):
        P.real_places(torch.zeros(2, 3))
    model = model_of(checkpoint)
    want = step(model, False, places=False)
    P.leave_padding_out(model)
    got = step(model, False, places=False)
    assert got[0] == want[0] and furthest(want[1], got[1]) == 0 and P.STATS == {"calls": 0, "places": 0, "left_out": 0}
    step(model, False)
    twice = 2 * layers.LAYERS
    assert P.STATS == {"calls": 3 * twice, "places": twice * sum(ALL), "left_out": twice * (sum(ALL) - sum(REAL))} and P._NOW is None


def test_what_it_cannot_do_is_refused(checkpoint, monkeypatch):
    model = model_of(checkpoint)
    data = [{"input_ids": i, "labels": b, "attention_mask": a, "real_places": P.real_places(a)} for i, b, a in micro_batches()]
    with pytest.raises(ValueError, match="leave_padding_out"):
        layer_major_step(model, data, WEIGHTS, handles=[])
    P.leave_padding_out(model)
    with pytest.raises(NotImplementedError, match="moe_group"):
        layer_major_step(model, data, WEIGHTS, handles=[], moe_group=2)
    x, i, w = torch.zeros(6, 128), torch.zeros(6, 2, dtype=torch.long), torch.ones(6, 2)
    with P.computing(P.RealPlaces(torch.tensor([0, 1]), 7)), pytest.raises(ValueError, match="7"):
        stacks(model)[0](x, i, w)
    with P.computing(P.RealPlaces(torch.tensor([0, 1]), 6)), pytest.raises(NotImplementedError, match="alone"):
        stacks(model)[0](x, i, top_k_weights=w)
    assert P._NOW is None                                  # also after an error
    with pytest.raises(NotImplementedError, match="no expert stack"):
        P.leave_padding_out(torch.nn.Linear(2, 2))
    for value, says in (("1", True), ("0", False)):
        monkeypatch.setenv(P.ENV, value)
        assert P.experts_see_padding() is says
    monkeypatch.setenv(P.ENV, "off")
    with pytest.raises(ValueError, match=P.ENV):
        P.experts_see_padding()
    monkeypatch.delenv(P.ENV)
    assert P.experts_see_padding()


# -- the trainer's own main() ------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["today", "both", "major-today", "major-both"])
def test_the_trainer_follows_the_switch_in_both_loops(trained, monkeypatch, name):
    today = trained(name)
    monkeypatch.setenv(P.ENV, "0")
    doc = trained(name)
    assert not any("padding" in x for x in today["log"]) and any(f"{layers.LAYERS} expert stacks leave the padding out" in x for x in doc["log"])
    assert doc["batches"] == today["batches"] and doc["calls"] == today["calls"] and doc["evaluation"]["unmasked"] == today["evaluation"]["unmasked"]
    assert [s["loss"] for s in doc["steps"]] == pytest.approx([s["loss"] for s in today["steps"]], rel=2e-3) and doc["held_out"] == pytest.approx(today["held_out"], rel=2e-3)
    assert doc["held_out"][0] == today["held_out"][0] and not doc["adapter"]["not finite"] and not doc["adapter"]["never trained"]
    left = next(x for x in doc["log"] if "were left out" in x)
    n, places, calls = (int(x) for x in loop.re.search(r"padding: (\d+) of (\d+) places in (\d+) expert calls", left).groups())
    if not name.startswith("major"):                       # layer-major's first step makes some forwards more
        padded = [b for b in doc["batches"] if b[2] < b[0] * b[1]]
        assert (n, places, calls) == tuple(2 * layers.LAYERS * x for x in (sum(a * b - c for a, b, c in padded), sum(a * b for a, b, _ in padded), len(padded)))
    assert 0 < n < places


@pytest.mark.parametrize("name", ["both", "major-both"])
def test_a_recompute_that_ran_out_of_memory_is_made_again_with_the_new_places(trained, monkeypatch, name):
    """The first step fails in its backward and is made again at half the budget. From there on the run is the one that began with that budget."""
    monkeypatch.setenv(P.ENV, "0")
    select, failed = P._select, []

    def fails(module, args, kwargs):
        if P._NOW is not None and torch.is_grad_enabled() and not failed:
            failed.append(P._NOW)
            raise torch.cuda.OutOfMemoryError("stand-in")
        return select(module, args, kwargs)

    def low(Trainer):
        Trainer._MIN_TOKEN_BUDGET = 16
    monkeypatch.setattr(P, "_select", fails)
    doc = trained(name, low)
    assert failed and sum("[oom]" in x for x in doc["log"]) == 1 and P._NOW is None and doc["budget"] == 48
    monkeypatch.setitem(loop.red.COMMON, "TOKEN_BUDGET", "48")
    clean = trained(name, low)
    assert [s["loss"] for s in doc["steps"]] == [s["loss"] for s in clean["steps"]] and doc["held_out"] == clean["held_out"] and not any("[oom]" in x for x in clean["log"])


def _projection(ctx, a_cat, packed, absmax, sizes, expert_ids, weights_fn=None, dgrad_kernel=True):
    return layers._StandInProj.forward(ctx, a_cat, packed, absmax, sizes, expert_ids, weights_fn)


def _projection_backward(ctx, grad_out):
    return (layers._StandInProj.backward(ctx, grad_out)[0],) + (None,) * 6


@pytest.mark.parametrize("name", ["today", "major-today"])
def test_it_goes_together_with_the_skipped_down_projection(trained, monkeypatch, name):
    """E4B_DOWN_SKIP=1 looks in its first backward for whatever reads the experts' output. Putting the tokens back is no such reader. Compared with a run that
    skips too, since the skipping rounds by itself (7.6e-5 of a loss here)."""
    monkeypatch.setattr(layers.kernel.FusedGroupedNf4, "forward", staticmethod(_projection))          # the skipping reads the source, and takes no stand-in with fields of its own
    monkeypatch.setattr(layers.kernel.FusedGroupedNf4, "backward", staticmethod(_projection_backward))
    monkeypatch.setattr(down_skip, "_CONTRACT", {})
    assert down_skip.gnf4_contract() is None
    monkeypatch.setenv(down_skip.ENV, "1")
    down_skip.reset_down_skip(probes=True)
    alone = trained(name)
    monkeypatch.setenv(P.ENV, "0")
    down_skip.reset_down_skip(probes=True)
    doc = trained(name)
    assert [s["loss"] for s in doc["steps"]] == pytest.approx([s["loss"] for s in alone["steps"]], rel=1e-5) and not down_skip.STATS["probe_failures"]
    assert down_skip.STATS["skipped"] >= layers.LAYERS * len(doc["steps"]) and not down_skip.STATS["refused"] and down_skip.STATS["disabled"] is None


def test_a_wrong_setting_ends_the_trainer_before_the_model_is_loaded(trained, monkeypatch):
    def none(Trainer):
        Trainer.load_moe_4bit_streaming = lambda *a, **k: pytest.fail("the model was loaded")
    monkeypatch.setenv(P.ENV, "no")
    with pytest.raises(ValueError, match=P.ENV):
        trained("today", none)
    monkeypatch.setenv(P.ENV, "0")
    monkeypatch.setenv("TRAIN_ARENA", "/x")
    monkeypatch.setitem(loop.red.COMMON, "FAST_TRAIN", "0")
    with pytest.raises(SystemExit, match="TRAIN_ARENA"):
        trained("today", none)
