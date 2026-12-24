"""``estimate_qlora_footprint(layer_major_microbatches=...)``: the price of a layer-major step against lane OFP's peaks (experts4bit-qlora#2328).

OFP read one step per cell on one RTX 5090 with grouped-nf4-gemm 0.52.0 (bench/ofp/receipts/ofp-5090-1/peak.json): Qwen3-30B-A3B, experts
offloaded and pinned, rank-16 bf16 adapters on the experts, four micro-batches. ``PEAKS`` are its ``peak_requested``. The prices are this
tree's. They were compared after the read, so these are the measurements the change was made for, not a held-out claim."""
import os

import pytest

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
    assert fp.host_bytes == stock.host_bytes and fp.unmodelled[:-1] == stock.unmodelled and "drift guard" in fp.unmodelled[-1]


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
    ({"layer_major_microbatches": 4, "moe_group": 2.5}, TypeError), ({"layer_major_microbatches": 4, "moe_group": True}, TypeError)])
def test_what_the_step_would_refuse_is_refused(topo, kw, error):
    with pytest.raises(error):
        _price(topo, 512, **kw)
