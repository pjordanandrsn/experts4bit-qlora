"""``estimate_qlora_footprint(layer_major_microbatches=...)``: the price of a layer-major step against lane OFP's peaks (experts4bit-qlora#2328).

OFP read one step per cell on one RTX 5090 with grouped-nf4-gemm 0.52.0 (bench/ofp/receipts/ofp-5090-1/peak.json): Qwen3-30B-A3B, experts
offloaded and pinned, rank-16 bf16 adapters on the experts, four micro-batches. ``PEAKS`` are its ``peak_requested``. The prices are this
tree's. They were compared after the read, so these are the measurements the change was made for, not a held-out claim."""
import dataclasses
import json
import os
from pathlib import Path

import pytest
import torch

from experts4bit_qlora import QLoRASetup, describe_moe, estimate_qlora_footprint, recipe

PEAKS = {(512, 1): 8_008_205_400, (512, 4): 8_127_824_528, (1024, 1): 10_248_499_204, (1024, 4): 10_248_254_764,
         (2048, 1): 8_545_424_884, (2048, 4): 9_968_019_936, (4096, 1): 10_631_666_676, (4096, 4): 13_567_014_528}
#: (the stock loop, moe_group 1, moe_group 4) by tokens, for a kernel that frees the bucketed output's gradient early (0.52.0, which OFP
#: ran). From 2,048 tokens ofp_reduce.FROZEN_2319; below it the layer-major prices were revised since: a step holds no logits for its caller,
#: and the losses-at-once bound counts the last hidden states ...
PRICES = {512: (8_479_600_704, 8_965_746_816, 8_965_746_816), 1024: (9_669_341_248, 10_621_186_112, 10_621_186_112),
          2048: (8_634_396_736, 10_182_094_976, 11_979_092_096), 4096: (9_464_606_784, 12_220_264_576, 16_328_585_344)}
#: ... and ofp_reduce.FROZEN, for one before it
OLDER = PRICES | {2048: (8_634_396_736, 10_182_094_976, 12_381_745_280), 4096: (9_665_933_376, 12_421_591_168, 17_133_891_712)}
ADDED = "layer-major accumulation, above one micro-batch"
OPTIMIZER = "optimizer step, above the rest"
GiB = 2 ** 30
V, H, LAYERS = 151_936, 2048, 48
FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "topology_controls")
STAGED = 32_614_907_904                                                         # bytes each of OFP's layer-major steps copied to the card


@pytest.fixture(scope="module")
def topo():
    return _other("qwen3-30b-a3b")


def _other(name):
    return describe_moe(os.path.join(FIXTURES, name))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    from experts4bit_qlora.engines import fast
    monkeypatch.setattr(fast, "ABSMAX_DQ_DEFAULT", True)
    for k in [k for k in os.environ if k.startswith(("E4B_", "GNF4_", "NF4_QLORA_"))] + ["OFFLOAD_EXPERTS", "TRAIN_ARENA", "CUBLASLT_WORKSPACE_SIZE"]:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(recipe, "_compact_grad_released", lambda: True)          # OFP's kernel, whatever is installed here


def _price(topo, tokens, residency="host", keep=0, dtype="bf16", kernel="grouped_nf4", r=16, card=(12, 0), **kw):
    setup = QLoRASetup(r=r, alpha=16, adapter_dtype=dtype, train_attention=False, expert_residency=residency, pin=residency == "host",
                       keep_moe_layers=keep, expert_kernel=kernel)
    return estimate_qlora_footprint(topo, setup, tokens_per_microbatch=tokens, fixed_length=True, optimizer="adamw_8bit", compute_capability=card,
                                    torch_version="2.8.0+cu128", **kw)


def _items(fp):
    return {i.name: i for i in fp.items}


def _added(topo, tokens, **kw):
    return _items(_price(topo, tokens, **kw))[ADDED]


def _bound(topo, sizes, name, **kw):
    """What one of the bounds says in the item's detail, in GB to two decimals."""
    return float(_added(topo, max(sizes), layer_major_microbatches=sizes, **kw).detail.split(name + " ")[1].split(" GB")[0])


def _training(topo, tokens, **kw):
    """The stock price of one micro-batch without what a layer-major step does not hold: the caller's logits, and an evaluation's peak."""
    items = _items(_price(topo, tokens, **kw))
    return sum(i.bytes for n, i in items.items() if i.where == "device" and n not in ("logits held by the caller", "held-out evaluation, above the training step"))


def _staged(topo, **kw):
    return _items(_price(topo, 512, **kw))["frozen expert stacks, one layer staged"].bytes


@pytest.mark.parametrize("tokens", sorted(PRICES))
def test_it_covers_every_layer_major_peak_of_lane_ofp(topo, tokens):
    alone, *want = PRICES[tokens]
    stock = _price(topo, tokens)
    assert stock.device_bytes == alone and ADDED not in _items(stock)
    for g, price in zip((1, 4), want):
        fp = _price(topo, tokens, layer_major_microbatches=4, moe_group=g)
        assert fp.device_bytes == price
        assert 0.372e9 < price - PEAKS[tokens, g] < 2.762e9                     # the docstring's 0.37 to 2.76 GB


@pytest.mark.parametrize("tokens", (2048, 4096))
def test_the_prices_for_an_older_kernel(topo, monkeypatch, tokens):
    monkeypatch.setattr(recipe, "_compact_grad_released", lambda: False)
    assert (_price(topo, tokens).device_bytes, *(_price(topo, tokens, layer_major_microbatches=4, moe_group=g).device_bytes for g in (1, 4))) == OLDER[tokens]


def test_the_default_price_is_short_in_five_of_the_eight():
    assert sum(PRICES[t][0] < peak for (t, _), peak in PEAKS.items()) == 5


def test_the_other_items_are_the_stock_ones_and_staging_is_shared(topo):
    stock, fp = _price(topo, 512), _price(topo, 512, layer_major_microbatches=4)
    link = "expert staging, host to device per micro-batch"
    a, b = _items(stock), _items(fp)
    assert list(b) == [*a, ADDED] and all(b[k] == a[k] for k in a if k != link)
    assert b[link].bytes == -(-a[link].bytes // 4) and STAGED <= 4 * b[link].bytes < 1.001 * STAGED
    assert fp.host_bytes == stock.host_bytes and fp.unmodelled == stock.unmodelled


def test_every_micro_batch_keeps_its_loss_until_the_one_backward(topo):
    """Under the stock loss, a further micro-batch costs its layer inputs, its last hidden state with the norm's fp32 copy (6 H a token) and
    T x V x 4 bytes. At OFP's 1,024 tokens this bound decides: 10.62 GB over the 10.25 GB measured."""
    T, inputs, probs = 1024, LAYERS * H * 2 * 1024, 1024 * V * 4
    at8, at9 = (_added(topo, T, layer_major_microbatches=m) for m in (8, 9))
    assert at9.bytes - at8.bytes == inputs + 6 * H * T + probs and "the largest is 'every loss at once'" in at8.detail
    assert "the largest is 'every loss at once'" in _added(topo, T, layer_major_microbatches=4).detail
    from experts4bit_qlora.engines.chunked_lm_loss import DEFAULT_CHUNK
    # the chunked loss (from 1,767 tokens at this vocabulary) keeps no log-probabilities, but the rows it gathered: 8 H a token, and one chunk
    long = _added(topo, 2048, layer_major_microbatches=9)
    assert long.bytes == 8 * 2 * inputs + _staged(topo) and "the largest is 'each alone'" in long.detail
    fp, stock = _price(topo, 2048, layer_major_microbatches=400), _items(_price(topo, 2048))
    held = sum(i.bytes for n, i in stock.items() if i.where == "device" and n not in ("adapter gradients", "activations", "held-out evaluation, above the training step"))
    assert fp.device_bytes == held + 400 * 2048 * (LAYERS * H * 2 + 8 * H) + DEFAULT_CHUNK * V * 12 and "the largest is 'every loss at once'" in _items(fp)[ADDED].detail


def test_every_micro_batchs_last_hidden_gradient_waits_beside_the_layer_inputs(monkeypatch):
    """At a layer-major backward's first layer no adapter has a gradient yet, but every micro-batch's last-hidden gradient waits: ``2 x H``
    bytes a token. The price takes whichever is more, and with a small rank and many tokens that is the waiting ones."""
    monkeypatch.setenv("E4B_CHUNKED_LM_LOSS", "1")
    topo, T = _other("mixtral-8x7b-instruct-v0.1"), 2048
    inputs, waiting = topo.n_layers * topo.hidden_size * 2 * T, 2 * topo.hidden_size * T
    at = {m: _price(topo, T, r=2, layer_major_microbatches=m) for m in (1, 2, 3, 32, 33)}
    assert all("the largest is 'each alone'" in _items(fp)[ADDED].detail for fp in at.values())
    grads = _items(at[1])["adapter gradients"].bytes
    assert 3 * waiting < grads < 32 * waiting
    size = {m: fp.device_bytes for m, fp in at.items()}
    assert size[3] - size[2] == size[2] - size[1] == inputs and size[33] - size[32] == inputs + waiting
    assert size[32] - size[1] == 31 * inputs + 32 * waiting - grads


def test_the_gemm_route_of_another_card_is_in_the_price(monkeypatch):
    """Capability 9.0 runs Mixtral's padded projections through torch's grouped matmul, whose buffers stand beside one layer's recompute."""
    topo = _other("mixtral-8x7b-instruct-v0.1")

    def price(tokens, **kw):
        return _price(topo, tokens, dtype="fp32", card=(9, 0), **kw).device_bytes

    def all_three():
        return price(512), price(256, layer_major_microbatches=4), price(256, layer_major_microbatches=4, moe_group=4)
    want = all_three()
    assert want == (8_441_077_824, 9_228_279_936, 9_549_193_344)
    monkeypatch.setattr(recipe, "_grouped_nf4_route_moments", lambda *a: (0, ""))
    assert [round((a - b) / 1e9, 2) for a, b in zip(want, all_three())] == [1.08, 1.48, 0.28]


def _shorter(fp):
    return [u for u in fp.unmodelled if "micro-batches shorter than" in u]


def test_the_losses_of_a_mixed_step_are_priced_by_their_own_lengths(topo):
    """Fifteen micro-batches of 1,766 tokens and one of 2,048: the long one's loss is chunked, the short ones' are not, and those keep their
    log-probabilities. Sixteen of 2,048 keep none, so their price is far below what the mix holds."""
    whole, mix = 15 * 1766, [1766] * 7 + [2048] + [1766] * 8
    assert _price(topo, 2048, layer_major_microbatches=16).device_bytes < whole * V * 4
    stock, fp = _items(_price(topo, 2048)), _price(topo, 2048, layer_major_microbatches=mix)
    away = ("adapter gradients", "activations", "held-out evaluation, above the training step", "logits held by the caller")
    held = sum(i.bytes for n, i in stock.items() if i.where == "device" and n not in away)
    last = 1766 * V * (recipe.LOGITS_LOSS_BYTES - 4)                                 # the last loss's other two fp32 blocks
    assert fp.device_bytes == held + LAYERS * H * 2 * sum(mix) + whole * (4 * V + 6 * H) + 2048 * 8 * H + last
    assert _price(topo, 2048, layer_major_microbatches=sorted(mix)).device_bytes == fp.device_bytes
    for t, m in ((512, 4), (1766, 3), (4096, 4)):                                    # a count is the same as the list it stands for
        assert _price(topo, t, layer_major_microbatches=[t] * m) == _price(topo, t, layer_major_microbatches=m)


@pytest.mark.parametrize("model,dtype,sizes,dearest,gb", [
    ("qwen3-30b-a3b", "fp32", [2048, 1760, 1760, 1760], 1760, 16.57), ("qwen3-30b-a3b", "fp32", [256, 2048, 1024], 1024, 13.65),
    ("qwen3-30b-a3b", "bf16", [2048, 256, 2048], 2048, 9.43), ("mixtral-8x7b-instruct-v0.1", "fp32", [8192, 8000], 8000, 27.25)])
def test_the_dearest_micro_batch_need_not_be_the_longest(monkeypatch, model, dtype, sizes, dearest, gb):
    """Under 16,384 routed rows the kernel pads every expert's rows to the widest expert's. All losses in chunks, so that the padding alone tells
    the lengths apart; the stock loop's price turns the same way."""
    topo = _other(model)
    kw, inputs = {"dtype": dtype}, topo.n_layers * topo.hidden_size * 2
    named = _price(topo, max(sizes), layer_major_microbatches=sizes, **kw).device_bytes
    assert round(named / 1e9, 2) == gb
    monkeypatch.setenv("E4B_CHUNKED_LM_LOSS", "1")
    want = {t: _training(topo, t, **kw) + (sum(sizes) - t) * inputs + _staged(topo) for t in set(sizes)}
    assert max(want, key=want.get) == dearest
    for order in (sizes, sizes[::-1]):
        assert _bound(topo, order, "each alone", **kw) == round(want[dearest] / 1e9, 2)


def test_the_stock_loops_price_falls_where_the_padding_or_the_loss_changes(topo):
    """The docstring's 11.2 GB at 2,048 tokens and 15.9 at 2,047, with fp32 adapters, each length alone; and one token under the chunked loss's gate."""
    prices = {t: round(_price(topo, t, dtype="fp32").device_bytes / 1e9, 1) for t in (2047, 2048)}
    assert prices == {2047: 15.9, 2048: 11.2} and _price(topo, 1766).device_bytes > 1.1 * _price(topo, 1767).device_bytes
    step = [round(_price(topo, 2048, layer_major_microbatches=s, card_bytes=12 * GiB).device_bytes / 1e9, 1) for s in (4, [2048, 1400, 1400, 1400])]
    assert step == [10.2, 11.6]


def test_a_count_says_when_shorter_micro_batches_could_need_more(topo, monkeypatch):
    def why(t, m=16, **kw):
        notes = _shorter(_price(topo, t, layer_major_microbatches=m, **kw))
        return [w for w in ("log-probabilities", "widest expert") if notes and w in notes[0]] if len(notes) <= 1 else notes

    assert "Price it by its token counts" in _shorter(_price(topo, 2048, layer_major_microbatches=16))[0]
    assert why(2048) == ["log-probabilities", "widest expert"] and why(1767) == ["log-probabilities"] and why(1766) == why(512) == []
    assert why(2048, 1) == why(2048, [2048] * 3 + [1024]) == [] and why(2048, kernel="reference") == []
    assert why(1024) == why(1024, moe_group=1) == [] and why(1024, moe_group=2) == ["widest expert"]                 # a group's rows together
    # the stock loop says the same when one length alone is priced; otherwise it asks the shorter ones itself (tests/test_estimate_worst_length.py)
    assert why(2048, None) == ["log-probabilities", "widest expert"] and why(1767, None) == ["log-probabilities"] and why(1766, None) == []
    assert "Price each length a run will have" in _shorter(_price(topo, 2048))[0] and why(2048, None, kernel="reference") == []
    monkeypatch.setenv("E4B_CHUNKED_LM_LOSS", "1")
    assert why(2048) == why(2048, None) == ["widest expert"] and why(2047) == why(2047, None) == []


@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_the_groups_of_a_mixed_step_are_priced_as_the_step_forms_them(topo, dtype):
    """``moe_group`` takes neighbours, in the order given. Every group's tokens are priced as one pass, the rest leave their inputs, and the
    dearest group decides: the largest wherever it stands, or one under 16,384 routed rows. A vocabulary of eight keeps the losses out of it."""
    small = dataclasses.replace(topo, vocab_size=8, config_vocab_size=8)
    inputs, second = LAYERS * H * 2, _staged(small, dtype=dtype)
    alone = {t: _training(small, t, dtype=dtype) for t in (256, 512, 1000, 2000, 2048, 2304, 4096)}
    for sizes, groups in (([2048, 2048, 256, 256], (4096, 512)), ([256, 256, 2048, 2048], (512, 4096)), ([2048, 256, 2048, 256], (2304,)),
                          ([256, 2048, 2048], (2304, 2048)), ([2048, 2048, 1000, 1000], (4096, 2000))):
        want = {name: round(max(alone[t] + (sum(sizes) - t) * inputs + second for t in ask) / 1e9, 2) for name, ask in (("2 pooled", groups), ("each alone", sizes))}
        assert {name: _bound(small, sizes, name, dtype=dtype, moe_group=2) for name in want} == want, sizes
        assert _price(small, 2048, dtype=dtype, layer_major_microbatches=sizes, moe_group=2).device_bytes / 1e9 == pytest.approx(max(want.values()), abs=0.006)


def test_a_group_is_not_priced_with_one_loss_over_all_of_it(topo, monkeypatch):
    """Each micro-batch has its own loss: the group's price is the same whole or in chunks, and has no evaluation or caller's logits in it."""
    pooled = {}
    for setting in ("0", "1"):
        monkeypatch.setenv("E4B_CHUNKED_LM_LOSS", setting)
        pooled[setting] = _bound(topo, [4096] * 4, "4 pooled", moe_group=4)
    assert pooled["0"] == pooled["1"] == round(PRICES[4096][2] / 1e9, 2)
    monkeypatch.setenv("E4B_CHUNKED_LM_LOSS", "0")
    fp = _price(topo, 4096, layer_major_microbatches=4, moe_group=4)
    assert round(fp.device_bytes / 1e9, 2) == 24.39 and "the largest is 'every loss at once'" in _items(fp)[ADDED].detail


@pytest.mark.parametrize("card,sizes,over", [(12, [1766] * 4, True), (24, [1766] * 4, False), (12, [1024] * 4, False), (12, [1024] * 5, True),
                                             (12, [2048, 1400, 1400, 1400], False), (12, [2048, 1766, 1766, 1766], True), (24, [600] * 16, True)])
def test_the_card_decides_the_loss_as_the_step_does(topo, monkeypatch, card, sizes, over):
    """``auto_chunks_update`` is the step's own function. Where it says chunks, the price is that of chunks asked for by hand; where not, that of
    a caller who names no card."""
    from experts4bit_qlora.engines.chunked_lm_loss import auto_chunks_update
    T, size = max(sizes), card * GiB - 300 * 2 ** 20                                 # as a card reports itself, below its round number
    assert auto_chunks_update(sizes, V, size) == over

    def price(g, **kw):
        return _price(topo, T, layer_major_microbatches=sizes, moe_group=g, **kw)

    auto, unnamed = {g: price(g, card_bytes=size) for g in (1, 2)}, {g: price(g) for g in (1, 2)}
    assert ("for what they would hold together" in _items(auto[1])[ADDED].detail) == over
    monkeypatch.setenv("E4B_CHUNKED_LM_LOSS", "1")
    forced = {g: price(g).device_bytes for g in (1, 2)}
    assert {g: f.device_bytes for g, f in auto.items()} == (forced if over else {g: f.device_bytes for g, f in unnamed.items()})
    for setting in ("0", "1"):                                                       # an explicit setting is never overruled
        monkeypatch.setenv("E4B_CHUNKED_LM_LOSS", setting)
        assert price(2, card_bytes=size) == price(2)


@pytest.mark.parametrize("model,kernel,head,card,sizes", [("gemma-4-26b-a4b-it", "grouped_nf4", 0, 12, [512] * 8), ("gemma-4-26b-a4b-it", "grouped_nf4", 0, 24, [512] * 32),
                                                          ("qwen3-30b-a3b", "reference", 0, 12, [1024] * 8), ("qwen3-30b-a3b", "grouped_nf4", 64, 12, [1024] * 8)])
def test_a_model_without_the_chunked_loss_keeps_whole_losses_on_any_card(model, kernel, head, card, sizes):
    """Gemma-4 is not in the chunked loss's table, the reference kernel's loop never turns it on, and it refuses a head that is not as wide as the
    vocabulary. The step's rule says chunks for these sums, but there is nothing to chunk with."""
    from experts4bit_qlora.engines.chunked_lm_loss import auto_chunks_update
    topo = _other(model)
    topo = dataclasses.replace(topo, config_vocab_size=topo.vocab_size + head)
    assert auto_chunks_update(sizes, topo.vocab_size, card * GiB)
    named, unnamed = (_price(topo, max(sizes), kernel=kernel, layer_major_microbatches=sizes, card_bytes=c) for c in (card * GiB, None))
    assert named == unnamed and named.device_bytes > sum(sizes) * topo.vocab_size * 4
    assert "for what they would hold together" not in _items(named)[ADDED].detail


@pytest.mark.parametrize("model,runs", [("qwen3-30b-a3b", 4), ("mixtral-8x7b-instruct-v0.1", 4), ("olmoe-1b-7b-0924-instruct", 4), ("gemma-4-26b-a4b-it", 1),
                                        ("granite-3.1-3b-a800m-instruct", 0), ("qwen3.6-35b-a3b", 0), ("ernie-4.5-21b-a3b-pt", 0)])
def test_a_model_the_step_refuses_is_refused(model, runs):
    """``runs``: the largest ``moe_group`` of 1 and 4 the step takes this class at. A refusal, never an exception, and only where the step is asked for."""
    from experts4bit_qlora.engines import layer_major
    topo = _other(model)
    for t in (topo, dataclasses.replace(topo, architecture=None)):                   # some configs name no class
        assert not _price(t, 512).refusals
        for g in (1, 4):
            why = _price(t, 512, layer_major_microbatches=4, moe_group=g).refusals
            assert len(why) == (g > runs)
            assert not why or ("moe_group > 1" in why[0]) == bool(runs) and ", ".join(layer_major.XMB_SUPPORTED if runs else layer_major.SUPPORTED) in why[0]


def test_a_refused_model_is_refused_before_its_sizes_are_read(topo):
    broken = dataclasses.replace(topo, loader_refusal="no such layout", vocab_size=None)
    assert "no such layout" in _price(broken, 1766, layer_major_microbatches=4, card_bytes=12 * GiB).refusals[0]


def test_the_stock_loop_asks_no_card(topo):
    assert _price(topo, 1766, card_bytes=12 * GiB) == _price(topo, 1766)


def _saved_alive(run, *shape):
    """The most fp32 tensors of ``shape`` that autograd holds at once while ``run`` goes, by storage."""
    import weakref
    held, most = weakref.WeakSet(), 0

    class Saved:
        def __init__(self, t):
            self.t = t

    def pack(t):
        nonlocal most
        keep = Saved(t)
        if t.dtype == torch.float32 and t.shape == shape:
            held.add(keep)
            most = max(most, len({s.t.untyped_storage().data_ptr() for s in held}))
        return keep

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda keep: keep.t):
        run()
    return most


def _most_alive(run, *sizes):
    """The most bytes alive at once in the new storages ``run`` makes, those of ``sizes`` bytes only if any are given. No hook on autograd, so
    that a graph someone discards goes as it would without this."""
    import weakref
    from torch.utils._python_dispatch import TorchDispatchMode

    now, most, seen = 0, 0, set()

    def freed(at, size):
        nonlocal now
        now -= size
        seen.discard(at)

    class Live(TorchDispatchMode):
        def __torch_dispatch__(self, f, types, args=(), kwargs=None):
            nonlocal now, most
            before = {t.untyped_storage().data_ptr() for a in args for t in (a if isinstance(a, (list, tuple)) else [a]) if isinstance(t, torch.Tensor)}
            out = f(*args, **(kwargs or {}))
            for t in out if isinstance(out, (list, tuple)) else [out]:
                if isinstance(t, torch.Tensor):
                    store = t.untyped_storage()
                    at, size = store.data_ptr(), store.nbytes()
                    if at not in before and at not in seen and (size in sizes or not sizes):
                        seen.add(at)
                        now += size
                        most = max(most, now)
                        weakref.finalize(store, freed, at, size)
            return out

    with Live():
        run()
    return most


@pytest.mark.parametrize("moe_group", [1, 2])
def test_a_layer_major_step_really_keeps_every_loss_alive(moe_group):
    """What the third bound rests on, counted on a tiny model by the step itself: one ``[T, V]`` block of fp32 log-probabilities per micro-batch,
    all alive at once. The stock loop, which goes backward after each, never holds two."""
    tr = pytest.importorskip("transformers")
    from experts4bit_qlora.engines.layer_major import layer_major_step
    vocab, tokens, m = 101, 24, 4
    torch.manual_seed(0)
    model = tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        hidden_size=32, intermediate_size=64, moe_intermediate_size=16, num_experts=4, num_experts_per_tok=2, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, head_dim=16, vocab_size=vocab, max_position_embeddings=64, decoder_sparse_step=1))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    ids = [torch.randint(1, vocab, (2, tokens // 2)) for _ in range(m)]
    batches = [{"input_ids": i, "labels": i.clone(), "attention_mask": torch.ones_like(i)} for i in ids]

    def stock():
        for b in batches:
            (model(**b).loss / m).backward()

    def step():
        layer_major_step(model, batches, [1 / m] * m, moe_group=moe_group)
    sizes = tokens * vocab * 4, tokens * 32 * 4                                 # a loss's fp32 blocks, a layer's input
    first = _most_alive(step, *sizes)                                           # with the drift guard, which this step alone runs ...
    assert first == _most_alive(step, *sizes) >= m * sizes[0]                   # ... beforehand and one forward at a time: it adds nothing
    assert _saved_alive(stock, tokens, vocab) == 1
    assert _saved_alive(step, tokens, vocab) == m
    # the final norm's fp32 copy of each last hidden state; the stock loop holds that of one, and its layers' own within a recompute
    model.bfloat16()
    one = _saved_alive(lambda: model.lm_head(model.model.norm(torch.zeros(2, tokens // 2, 32, dtype=torch.bfloat16, requires_grad=True))), 2, tokens // 2, 32)
    assert one >= 1 and _saved_alive(step, 2, tokens // 2, 32) >= m * one


def test_the_backward_starts_with_every_loss():
    """What the waiting gradients rest on: in the step's one backward every micro-batch's last hidden state has its gradient before the last
    layer starts. The stock loop's never wait for another micro-batch."""
    tr = pytest.importorskip("transformers")
    from experts4bit_qlora.engines.layer_major import layer_major_step
    torch.manual_seed(0)
    model = tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        hidden_size=32, intermediate_size=64, moe_intermediate_size=16, num_experts=4, num_experts_per_tok=2, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, head_dim=16, vocab_size=101, max_position_embeddings=64, decoder_sparse_step=1))
    model.config.use_cache = False
    model.train()
    batches = [{"input_ids": i, "labels": i.clone(), "attention_mask": torch.ones_like(i)} for i in (torch.randint(1, 101, (2, 12)) for _ in range(3))]
    layer_major_step(model, batches, [1 / 3] * 3)                                                    # the drift guard's forwards are behind us
    order = []

    def told(name):                                                             # a tensor's hook runs when the node that made it does
        def hook(module, args):
            if args[0].requires_grad:
                args[0].register_hook(lambda g: order.append(name))
        return hook
    model.lm_head.register_forward_pre_hook(told("loss"))                       # the final norm: it hands out the last-hidden gradient
    model.model.norm.register_forward_pre_hook(told("layer"))                   # the last layer
    layer_major_step(model, batches, [1 / 3] * 3)
    assert order == ["loss"] * 3 + ["layer"] * 3
    order.clear()
    for b in batches:
        (model(**b).loss / 3).backward()
    assert order == ["loss", "layer"] * 3


def test_resident_experts_stage_no_second_layer_and_kept_activations_are_kept_by_all(topo):
    T, inputs = 2048, LAYERS * H * 2 * 2048
    assert _added(topo, T, residency="device", layer_major_microbatches=4).bytes == 3 * inputs
    kept = _items(_price(topo, T, residency="device", keep=2))["kept MoE activations"].bytes
    assert kept and _added(topo, T, residency="device", keep=2, layer_major_microbatches=4).bytes == 3 * (inputs + kept)


def test_one_micro_batch_adds_the_second_layer_alone(topo):
    fp = _items(_price(topo, 2048, layer_major_microbatches=1))
    assert fp[ADDED].bytes == fp["frozen expert stacks, one layer staged"].bytes


@pytest.mark.parametrize("kw,error", [
    ({"moe_group": 4}, ValueError), ({"moe_group": True}, ValueError), ({"layer_major_microbatches": 0}, ValueError),
    ({"layer_major_microbatches": True}, ValueError), ({"layer_major_microbatches": 4.0}, ValueError),
    ({"layer_major_microbatches": 4, "moe_group": 5}, ValueError), ({"layer_major_microbatches": 4, "moe_group": 0}, ValueError),
    ({"layer_major_microbatches": []}, ValueError), ({"layer_major_microbatches": [512, 1024]}, ValueError),
    ({"layer_major_microbatches": [256, 256]}, ValueError), ({"layer_major_microbatches": [512, 0]}, ValueError),
    ({"layer_major_microbatches": [512, True]}, ValueError), ({"layer_major_microbatches": "512"}, ValueError),
    ({"layer_major_microbatches": [512, 256], "moe_group": 3}, ValueError),
    ({"card_bytes": 0}, ValueError), ({"card_bytes": 12}, ValueError), ({"card_bytes": GiB - 1}, ValueError), ({"card_bytes": True}, ValueError), ({"card_bytes": 12e9}, ValueError),
    ({"optimizer_copy_bytes": -1}, ValueError), ({"optimizer_copy_bytes": True}, ValueError), ({"optimizer_copy_bytes": 6.4e7}, ValueError),
    ({"layer_major_microbatches": 4, "moe_group": 2.5}, TypeError), ({"layer_major_microbatches": 4, "moe_group": True}, TypeError)])
def test_what_the_step_would_refuse_is_refused(topo, kw, error):
    with pytest.raises(error):
        _price(topo, 512, **kw)


def test_a_price_draws_no_random_number(topo):
    """The adapters are built for their shapes only. A caller who seeds, prices and then builds gets the adapters of one who did not price."""
    before = torch.random.get_rng_state()
    _price(topo, 2048, layer_major_microbatches=4, moe_group=4)
    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize("dtype,want", [("bf16", torch.bfloat16), ("fp32", torch.float32)])
def test_the_adapters_of_a_price_are_on_meta_and_as_large_as_real_ones(topo, dtype, want):
    from experts4bit_qlora.lora import ExpertsLoRA

    base, lora = recipe._stack_modules(topo.expert_stacks[0], QLoRASetup(r=16, alpha=16, adapter_dtype=dtype))
    adapters = {n: p for n, p in lora.named_parameters() if "lora" in n}
    assert adapters and all(t.is_meta for t in (*lora.parameters(), *lora.buffers()))
    real = {n: p for n, p in ExpertsLoRA(base, r=16, alpha=16, dtype=want).named_parameters() if "lora" in n}          # on the default device, as before
    assert not any(p.is_meta for p in real.values()) and {n: (p.shape, p.dtype) for n, p in adapters.items()} == {n: (p.shape, p.dtype) for n, p in real.items()}


# --- the optimizer's step ------------------------------------------------------------------------------------------------------------

HUGE = 1 << 40                                                                       # a copy that makes the optimizer's step the peak


def _optimizer_phase(topo, tokens, dtype="bf16", copy=None, **kw):
    """What the estimate counts at the optimizer's step, whether or not that is the peak."""
    fp = estimate_qlora_footprint(topo, QLoRASetup(adapter_dtype=dtype), tokens_per_microbatch=tokens, fixed_length=True, optimizer="adamw",
                                  optimizer_copy_bytes=HUGE, **kw)
    return fp.device_bytes - HUGE + copy


@pytest.mark.parametrize("run,card", [("tpeak-5090-1", (12, 0)), ("tpeak-h100nvl-1", (9, 0)), ("tpeak-l40s-1", (8, 9))])
def test_the_optimizers_step_against_lane_tpeaks_own_readings(topo, monkeypatch, run, card):
    """Lane TPEAK's committed receipts hold the requested peak inside each optimizer step, eight steps an arm, torch's AdamW with one group."""
    arms = sorted((Path(__file__).parents[1] / "bench" / "tpeak" / "receipts" / run / "receipts").glob("*.json"))
    assert len(arms) == 9
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")                                     # as the lane ran
    for path in arms:
        arm = json.loads(path.read_text())
        steps = [r for r in arm["rows"] if r["kind"] == "optimizer"]
        assert len(steps) == 8 and "CUBLAS_WORKSPACE_CONFIG" not in arm["env"]
        with monkeypatch.context() as m:
            if "E4B_CHUNKED_LM_LOSS" in arm["env"]:
                m.setenv("E4B_CHUNKED_LM_LOSS", arm["env"]["E4B_CHUNKED_LM_LOSS"])
            tokens, dtype = 4096 if arm["arm"].endswith("32") else 1024, "fp32" if arm["arm"] == "f32a8" else "bf16"
            read, copy = max(r["peak_req"] for r in steps), arm["static_after_train"]["trainable_adapters"]
            named = _optimizer_phase(topo, tokens, dtype, copy, compute_capability=card, torch_version="2.8.0+cu128") - read
            assert -28e6 < named < -2e6 and named > -0.0014 * read, (path.name, named)
            assert -28e6 < _optimizer_phase(topo, tokens, dtype, copy) - read < 48e6, path.name


def _adamw(topo, tokens, optimizer="adamw", **kw):
    setup = QLoRASetup(r=16, alpha=16, adapter_dtype="fp32", train_attention=False, expert_residency="host", pin=True)
    return estimate_qlora_footprint(topo, setup, tokens_per_microbatch=tokens, fixed_length=True, optimizer=optimizer, compute_capability=(8, 6),
                                    torch_version="2.8.0+cu128", **kw)


def test_adamws_copy_is_in_the_price_where_it_makes_the_peak(topo):
    adapters = _items(_adamw(topo, 512))["expert LoRA adapters"].bytes
    for tokens, needs in ((128, True), (512, True), (1766, False), (2048, True), (4096, False)):
        fp, none = _adamw(topo, tokens), _adamw(topo, tokens, optimizer_copy_bytes=0)
        assert (OPTIMIZER in _items(fp)) == needs and OPTIMIZER not in _items(none)
        assert _adamw(topo, tokens, optimizer_copy_bytes=adapters) == fp                       # by default one group: all of them
        assert _adamw(topo, tokens, optimizer_copy_bytes=64 << 20) == none                     # groups of 64 MiB: no peak of their own
        assert fp.items[:len(none.items)] == none.items and fp.unmodelled == none.unmodelled
        if needs:                                                                             # held + gradients + the copy, and a stock loss's logits
            held = sum(i.bytes for n, i in _items(none).items() if i.where == "device" and n not in (
                "activations", "held-out evaluation, above the training step", "logits held by the caller"))
            assert fp.device_bytes == held + adapters + (0 if tokens > 1766 else tokens * V * 2)
        assert OPTIMIZER not in _items(_adamw(topo, tokens, "adamw_8bit"))                     # tensor by tensor, no copy


def test_adamws_copy_holds_the_attention_adapters_too(topo):
    """One parameter group holds every adapter, so by default the temporary is as large as both kinds together."""
    def price(**kw):
        return estimate_qlora_footprint(topo, QLoRASetup(r=16, alpha=16, adapter_dtype="fp32", expert_residency="host"), tokens_per_microbatch=128, **kw)

    items = _items(price())
    experts, attention = (items[f"{k} LoRA adapters"].bytes for k in ("expert", "attention"))
    assert price() == price(optimizer_copy_bytes=experts + attention) and OPTIMIZER in items
    assert price().device_bytes == price(optimizer_copy_bytes=experts).device_bytes + attention > price(optimizer_copy_bytes=experts).device_bytes


def test_the_optimizers_step_does_not_grow_with_the_micro_batches(topo):
    """By then their graphs are gone. A layer-major step returns detached losses, so no logits are held either."""
    ends = {_adamw(topo, 512, layer_major_microbatches=m, moe_group=g, optimizer_copy_bytes=HUGE).device_bytes for m, g in ((1, 1), (4, 1), (4, 4), (16, 2))}
    assert len(ends) == 1 and ends.pop() == _adamw(topo, 512, optimizer_copy_bytes=HUGE).device_bytes - 512 * V * 2


def test_what_torchs_adamw_holds_beside_its_state_is_one_group():
    """The rule the default rests on, counted on the CPU: ``foreach``, which torch takes for tensors on a card, allocates the bytes of the
    group it is at and frees them before the next."""
    params = [torch.nn.Parameter(torch.randn(64, 32)) for _ in range(12)]
    size = 64 * 32 * 4
    for groups, largest in ((1, 12), (3, 4), (12, 1)):
        opt = torch.optim.AdamW([{"params": params[i::groups]} for i in range(groups)], lr=1e-3, foreach=True)
        for q in params:
            q.grad = torch.randn_like(q)
        opt.step()                                                                    # makes the moments, which stay
        assert _most_alive(opt.step, size) == largest * size
