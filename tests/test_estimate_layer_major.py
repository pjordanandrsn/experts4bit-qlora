"""``estimate_qlora_footprint(layer_major_microbatches=...)``: the price of a layer-major step against lane OFP's peaks (experts4bit-qlora#2328).

OFP read one step per cell on one RTX 5090 with grouped-nf4-gemm 0.52.0 (bench/ofp/receipts/ofp-5090-1/peak.json): Qwen3-30B-A3B, experts
offloaded and pinned, rank-16 bf16 adapters on the experts, four micro-batches. ``PEAKS`` are its ``peak_requested``. The prices are this
tree's. They were compared after the read, so these are the measurements the change was made for, not a held-out claim."""
import json
import os
from pathlib import Path

import pytest
import torch

from experts4bit_qlora import QLoRASetup, describe_moe, estimate_qlora_footprint, recipe

PEAKS = {(512, 1): 8_008_205_400, (512, 4): 8_127_824_528, (1024, 1): 10_248_499_204, (1024, 4): 10_248_254_764,
         (2048, 1): 8_545_424_884, (2048, 4): 9_968_019_936, (4096, 1): 10_631_666_676, (4096, 4): 13_567_014_528}
#: (one micro-batch alone, moe_group 1, moe_group 4) by tokens: ofp_reduce.FROZEN_2319, for a kernel that frees the bucketed output's
#: gradient early (0.52.0, which OFP ran) ...
PRICES = {512: (8_479_600_704, 9_121_329_280, 9_121_329_280), 1024: (9_669_341_248, 10_613_059_712, 10_613_059_712),
          2048: (8_634_396_736, 10_182_094_976, 11_979_092_096), 4096: (9_464_606_784, 12_220_264_576, 16_328_585_344)}
#: ... and ofp_reduce.FROZEN, for one before it
OLDER = PRICES | {2048: (8_634_396_736, 10_182_094_976, 12_381_745_280), 4096: (9_665_933_376, 12_421_591_168, 17_133_891_712)}
ADDED = "layer-major accumulation, above one micro-batch"
OPTIMIZER = "optimizer step, above the rest"
GiB = 2 ** 30
V, H, LAYERS = 151_936, 2048, 48
STAGED = 32_614_907_904                                                         # bytes each of OFP's layer-major steps copied to the card


@pytest.fixture(scope="module")
def topo():
    return describe_moe(os.path.join(os.path.dirname(__file__), "fixtures", "topology_controls", "qwen3-30b-a3b"))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    from experts4bit_qlora.engines import fast
    monkeypatch.setattr(fast, "ABSMAX_DQ_DEFAULT", True)
    for k in [k for k in os.environ if k.startswith(("E4B_", "GNF4_", "NF4_QLORA_"))] + ["OFFLOAD_EXPERTS", "TRAIN_ARENA", "CUBLASLT_WORKSPACE_SIZE"]:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(recipe, "_compact_grad_released", lambda: True)          # OFP's kernel, whatever is installed here


def _price(topo, tokens, residency="host", keep=0, **kw):
    setup = QLoRASetup(r=16, alpha=16, adapter_dtype="bf16", train_attention=False, expert_residency=residency, pin=residency == "host",
                       keep_moe_layers=keep)
    return estimate_qlora_footprint(topo, setup, tokens_per_microbatch=tokens, optimizer="adamw_8bit", compute_capability=(12, 0),
                                    torch_version="2.8.0+cu128", **kw)


def _items(fp):
    return {i.name: i for i in fp.items}


def _added(topo, tokens, **kw):
    return _items(_price(topo, tokens, **kw))[ADDED]


@pytest.mark.parametrize("tokens", sorted(PRICES))
def test_it_covers_every_layer_major_peak_of_lane_ofp(topo, tokens):
    alone, *want = PRICES[tokens]
    stock = _price(topo, tokens)
    assert stock.device_bytes == alone and ADDED not in _items(stock)
    for g, price in zip((1, 4), want):
        fp = _price(topo, tokens, layer_major_microbatches=4, moe_group=g)
        assert fp.device_bytes == price
        assert 0.36e9 < price - PEAKS[tokens, g] < 2.77e9                       # the docstring's 0.36 to 2.76 GB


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


def test_every_micro_batch_keeps_its_log_probabilities_until_the_one_backward(topo):
    """Under the stock loss, a further micro-batch costs its layer inputs and T x V x 4 bytes. No cell of OFP's reads this bound: at 1,024 tokens
    and four micro-batches it is 10.57 GB, under the 10.61 GB that binds and over the 10.25 GB measured."""
    T, inputs, probs = 1024, LAYERS * H * 2 * 1024, 1024 * V * 4
    at8, at9 = (_added(topo, T, layer_major_microbatches=m) for m in (8, 9))
    assert at9.bytes - at8.bytes == inputs + probs and "the largest is 'every loss at once'" in at8.detail
    four = _added(topo, T, layer_major_microbatches=4).detail
    assert "each alone 10.61 GB" in four and "every loss at once 10.57 GB" in four and "the largest is 'each alone'" in four
    # the chunked loss (from 1,767 tokens at this vocabulary) keeps none
    long = _added(topo, 2048, layer_major_microbatches=9)
    assert long.bytes == 8 * 2 * inputs + _items(_price(topo, 2048))["frozen expert stacks, one layer staged"].bytes and "every loss" not in long.detail


def _shorter(fp):
    return [u for u in fp.unmodelled if "micro-batches shorter than" in u]


def test_a_step_of_mixed_lengths_is_priced_by_its_token_counts(topo, monkeypatch):
    """Fifteen micro-batches of 1,766 tokens and one of 2,048: the long one's loss is chunked, the short ones' are not, and those keep their
    log-probabilities. Sixteen of 2,048 keep none, so their price is far below what the mix holds, and says so."""
    whole, mix = 15 * 1766 * V * 4, [1766] * 7 + [2048] + [1766] * 8
    longest = _price(topo, 2048, layer_major_microbatches=16)
    assert longest.device_bytes < whole and len(_shorter(longest)) == 1 and "token counts" in _shorter(longest)[0]
    stock, fp = _items(_price(topo, 2048)), _price(topo, 2048, layer_major_microbatches=mix)
    away = ("adapter gradients", "activations", "held-out evaluation, above the training step", "logits held by the caller")
    held = sum(i.bytes for n, i in stock.items() if i.where == "device" and n not in away)
    last = 1766 * V * (recipe.LOGITS_LOSS_BYTES - 4)                                 # the last loss's other two fp32 blocks
    assert fp.device_bytes == held + LAYERS * H * 2 * sum(mix) + whole + last and not _shorter(fp)
    assert _price(topo, 2048, layer_major_microbatches=sorted(mix)).device_bytes == fp.device_bytes
    # a count is the same as the list it stands for; where every loss is whole, or chunked by hand, shorter ones need no more
    for t, m in ((512, 4), (1766, 3), (4096, 4)):
        assert _price(topo, t, layer_major_microbatches=[t] * m) == _price(topo, t, layer_major_microbatches=m)
    assert not _shorter(_price(topo, 1766, layer_major_microbatches=16)) and not _shorter(_price(topo, 2048, layer_major_microbatches=1))
    monkeypatch.setenv("E4B_CHUNKED_LM_LOSS", "1")
    assert not _shorter(_price(topo, 2048, layer_major_microbatches=16))


def test_the_groups_of_a_mixed_step_are_priced_as_the_step_forms_them(topo):
    """``moe_group`` takes neighbours, in the order given: the largest group's tokens are priced as one micro-batch, the rest leave their inputs.
    Beside it stands the longest micro-batch alone, with the inputs of the others."""
    def bound(sizes, name):
        return _added(topo, 2048, layer_major_microbatches=sizes, moe_group=2).detail.split(name + " ")[1].split(" GB")[0]

    inputs, second = LAYERS * H * 2, _items(_price(topo, 2048))["frozen expert stacks, one layer staged"].bytes
    for sizes, group in (([2048, 2048, 256, 256], 4096), ([2048, 256, 2048, 256], 2304), ([256, 2048, 2048], 2304)):
        for name, tokens in (("2 pooled", group), ("each alone", 2048)):
            assert bound(sizes, name) == f"{(_price(topo, tokens).device_bytes + (sum(sizes) - tokens) * inputs + second) / 1e9:.2f}"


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


def test_the_stock_loop_asks_no_card(topo):
    assert _price(topo, 1766, card_bytes=12 * GiB) == _price(topo, 1766)


def _losses_alive(run, rows, vocab):
    """The most ``[rows, vocab]`` fp32 tensors that autograd holds at once while ``run`` goes, by storage."""
    import weakref
    held, most = weakref.WeakSet(), 0

    class Saved:
        def __init__(self, t):
            self.t = t

    def pack(t):
        nonlocal most
        keep = Saved(t)
        if t.dtype == torch.float32 and t.shape == (rows, vocab):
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
    assert _losses_alive(stock, tokens, vocab) == 1
    assert _losses_alive(step, tokens, vocab) == m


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
    ({"card_bytes": 0}, ValueError), ({"card_bytes": True}, ValueError), ({"card_bytes": 12e9}, ValueError),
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
    fp = estimate_qlora_footprint(topo, QLoRASetup(adapter_dtype=dtype), tokens_per_microbatch=tokens, optimizer="adamw",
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
    return estimate_qlora_footprint(topo, setup, tokens_per_microbatch=tokens, optimizer=optimizer, compute_capability=(8, 6),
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
