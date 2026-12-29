"""The training estimate with the card named (``compute_capability``, ``torch_version``): torch's own cuBLAS workspaces for that
card and release, and the frozen projections' GEMM route grouped-nf4-gemm takes there, against lane TPEAK's census of e4b's
training loop on three cards (#2213).

The boxes, each torch 2.8.0 and grouped-nf4-gemm b4c44dbf (f0f78573 for the ``pre`` arms), Qwen3-30B-A3B at e4b's defaults:
``tpeak-5090-1`` (RTX 5090, sm_120; bench/tpeak/RESULTS-tpeak.md, #2221), ``tpeak-l40s-1`` (L40S, sm_89) and
``tpeak-h100nvl-1`` (H100 NVL, sm_90; both bench/tpeak/RESULTS-tpeak-a1.md, #2227). Every census number below is from the box's
``bench/tpeak/receipts/<box>/receipts/<arm>.json``; ``test_the_literals_are_the_receipts`` re-derives them from every receipt
file the tree holds. In sample: these measurements are what the card-aware items were checked against, not a held-out claim.

Without a card the estimate is what it was at c4120a53 (#2225), byte for byte: ``test_no_card_is_byte_identical``."""
import hashlib
import importlib.util
import json
import os
from dataclasses import replace

import pytest

from experts4bit_qlora import QLoRASetup, describe_moe, estimate_qlora_footprint
from experts4bit_qlora import recipe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures", "topology_controls")
RECEIPTS = os.path.join(ROOT, "bench", "tpeak", "receipts")
MiB = 2 ** 20
H, INTER, FIRST_OUT, TOP_K, E = 2048, 768, 1536, 8, 128     # Qwen3-30B-A3B
SWITCHES = ("E4B_CHUNKED_LM_LOSS", "E4B_ABSMAX_DQ", "E4B_CHUNKED_EVAL_LOSS", "E4B_TRAIN_FUSE_QKV", "E4B_MOE_KEEP_LAYERS",
            "OFFLOAD_EXPERTS", "TRAIN_ARENA", "GNF4_TRAIN_GEMM", "GNF4_DECODED_MAX_BYTES", "GNF4_DECODED_FROM_ROWS",
            "CUBLAS_WORKSPACE_CONFIG", "CUBLASLT_WORKSPACE_SIZE")

#: Each box's card, as its receipts' ``gpu.capability`` records it, and the torch every box ran.
CARDS = {"tpeak-5090-1": (12, 0), "tpeak-l40s-1": (8, 9), "tpeak-h100nvl-1": (9, 0)}
TORCH = "2.8.0+cu128"
#: Per box and arm: (the highest requested peak, the highest allocated peak) over the window's brackets, steps 2-8.
CENSUS = {
    "tpeak-5090-1": {
        "fd8": (23_008_813_616, 23_145_473_024), "fd32": (22_423_501_948, 22_555_937_280),
        "f32a8": (26_695_488_604, 26_811_881_984), "pre8": (23_008_813_564, 23_145_236_480),
        "pre32": (22_560_242_876, 22_685_017_600), "cd8": (23_008_813_576, 23_121_436_160),
        "cl8": (22_108_635_912, 22_238_321_152), "keep8": (29_177_624_456, 29_302_882_304),
        "ref8": (23_012_976_068, 23_124_953_600),
    },
    "tpeak-l40s-1": {
        "fd8": (23_008_812_904, 23_144_223_232), "fd32": (22_423_537_888, 22_556_372_480),
        "f32a8": (26_695_488_528, 26_806_426_112), "pre8": (23_008_813_584, 23_144_722_944),
        "pre32": (22_551_121_840, 22_678_364_672), "cd8": (23_008_813_492, 23_118_819_328),
        "cl8": (22_098_939_472, 22_227_552_256), "keep8": (29_177_282_272, 29_312_135_168),
        "ref8": (23_012_976_020, 23_124_610_560),
    },
    "tpeak-h100nvl-1": {
        "fd8": (23_058_883_432, 23_188_897_792), "fd32": (22_808_425_416, 22_936_517_120),
        "f32a8": (26_745_553_836, 26_862_521_344), "pre8": (23_058_883_456, 23_194_560_512),
        "pre32": (22_814_716_892, 22_937_022_464), "cd8": (23_058_883_384, 23_169_630_208),
        "cl8": (22_152_224_508, 22_274_288_640), "keep8": (29_227_641_440, 29_357_565_952),
        "ref8": (23_063_045_564, 23_181_738_496),
    },
}
#: Each arm's setup, micro-batch tokens and environment, as tpeak_census.estimate_for builds them (cd8's NF4_QLORA_COMPACT_DELTA
#: and the pre arms' build are the kernel's, which the estimate does not read).
ARMS = {"fd8": ({}, 1024, {}), "pre8": ({}, 1024, {}), "cd8": ({}, 1024, {}), "cl8": ({}, 1024, {"E4B_CHUNKED_LM_LOSS": "1"}),
        "f32a8": ({"adapter_dtype": "fp32"}, 1024, {}), "keep8": ({"keep_moe_layers": 48}, 1024, {}),
        "ref8": ({"expert_kernel": "reference"}, 1024, {}), "fd32": ({}, 4096, {}), "pre32": ({}, 4096, {})}
#: The estimate without a card, per arm: #2225's (c4120a53). The barred arms' are TPEAK's frozen bars plus exactly
#: tests/test_tpeak_node_census.py's ADDED_SINCE_THE_BARS.
NO_CARD = {"fd8": 23_060_807_040, "pre8": 23_060_807_040, "cd8": 23_060_807_040, "cl8": 22_365_863_296,
           "f32a8": 26_614_431_104, "keep8": 29_342_825_856, "ref8": 24_412_584_960, "fd32": 23_057_399_168,
           "pre32": 23_057_399_168}
#: The cuBLAS workspace blocks live at each box's fd8 peak, two per box (RESULTS-tpeak-a1.md, "the three cards side by side")
CENSUS_CUBLAS_BLOCK = {"tpeak-5090-1": 8_519_680, "tpeak-l40s-1": 8_519_680, "tpeak-h100nvl-1": 33_554_432}
#: With the card the estimate changes only its cuBLAS item at TPEAK's setups: two handles at torch 2.8's default for the card,
#: where the card-independent bound prices two at 32 MiB. The route's moments stay under the MoE-backward branch that binds.
CARD_SAVING = {box: 2 * (32 * MiB - block) for box, block in CENSUS_CUBLAS_BLOCK.items()}
#: Arms the card-aware estimate stays under, by exactly these requested bytes: f32a8's spread past the recompute's working set
#: (RESULTS-tpeak.md and -a1.md, "f32a8"; the named follow-up of #2225).
UNDER = {
    "tpeak-5090-1": {"f32a8": 131_127_004},
    "tpeak-l40s-1": {"f32a8": 131_126_928},
    "tpeak-h100nvl-1": {"f32a8": 131_122_732},
}

#: The H100 NVL's fd32 peak, s3.mb2 moe L47 (bracket 1026), and the recompute of the same layer before it (1024): its live
#: set's groups (tpeak-h100nvl-1/receipts/fd32.json, ``targets``), requested bytes. Layer 47's calls there have 119 present groups
#: (``calls``, bracket 1024: compact_bucketed, G 119).
H100_FD32 = {
    "groups": 119,
    "static": 14_495_514_624 + 3_082_186_752 + 1_285_029_888 + 642_514_944 + 642_514_944 + 460_161_408,
    "saved_inputs": 788_529_152,                          # 47 blocks at ckpt_offload.py:98, the forward's
    "cublas": 2 * 33_554_432,                             # _eval_forward (before the window) and _head_forward (loss_bwd)
    "moe": {"peak": 22_808_425_416, "dequant_groups": 748_683_264, "grouped_mm_dgrad": 134_309_372,
            "delta_input_grad": 134_217_728, "incoming_grad": 100_663_296, "absmax": 25_165_824},
    "rc": {"peak": 22_675_518_408, "dequant_groups": 748_683_264, "grouped_mm_forward": 100_754_940,
           "absmax": 25_165_824},
}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    """TPEAK's switches: all unset, enable_fast_train's absmax default on (the suite's conftest pins it off elsewhere). Since
    #2319 the bucketed width follows the installed kernel's release; every table and census here is of a kernel before that one."""
    from experts4bit_qlora.engines import fast

    monkeypatch.setattr(fast, "ABSMAX_DQ_DEFAULT", True)
    monkeypatch.setattr(recipe, "_compact_grad_released", lambda: False)
    for k in SWITCHES:
        monkeypatch.delenv(k, raising=False)


@pytest.fixture(scope="module")
def qwen3():
    return describe_moe(os.path.join(FIXTURES, "qwen3-30b-a3b"))


def _estimate(topo, arm, monkeypatch, **card):
    kw, T, env = ARMS[arm]
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    fp = estimate_qlora_footprint(topo, QLoRASetup(**kw), tokens_per_microbatch=T, fixed_length=True, optimizer="adamw", **card)
    for k in env:
        monkeypatch.delenv(k)
    return fp


def _items(fp):
    return {i.name: i for i in fp.items}


# --- without a card: c4120a53's estimate, byte for byte ------------------------------------------------------------------------

#: (fixture, QLoRASetup kwargs, tokens, optimizer, environment, enable_fast_train's absmax default)
NO_CARD_CONFIGS = [
    ("qwen3-30b-a3b", {}, 1024, "adamw", {}, True),
    ("qwen3-30b-a3b", {}, 4096, "adamw", {}, True),
    ("qwen3-30b-a3b", {"adapter_dtype": "fp32"}, 1024, "adamw", {}, True),
    ("qwen3-30b-a3b", {}, 1024, "adamw", {"E4B_CHUNKED_LM_LOSS": "1"}, True),
    ("qwen3-30b-a3b", {"keep_moe_layers": 48}, 1024, "adamw", {}, True),
    ("qwen3-30b-a3b", {"expert_kernel": "reference"}, 1024, "adamw", {}, True),
    ("qwen3-30b-a3b", {"attn_4bit": True, "r": 16, "alpha": 16, "adapter_dtype": "fp32"}, 4096, "adamw_8bit", {}, False),
    ("qwen3-30b-a3b", {"expert_residency": "host"}, 2048, "adamw", {}, True),
    ("qwen3-30b-a3b", {}, 2048, "adamw", {"E4B_CHUNKED_EVAL_LOSS": "0"}, False),
    ("qwen3-30b-a3b", {"adapter_dtype": "bf16", "attention_adapter_dtype": "fp32"}, 8192, "adamw_8bit", {}, True),
    ("mixtral-8x7b-instruct-v0.1", {}, 1024, "adamw", {}, True),
    ("mixtral-8x7b-instruct-v0.1", {"adapter_dtype": "fp32"}, 4096, "adamw_8bit", {}, True),
    ("olmoe-1b-7b-0924-instruct", {}, 512, "adamw", {}, True),
    ("olmoe-1b-7b-0924-instruct", {"attn_4bit": True}, 8192, "adamw", {}, True),
    ("qwen3-235b-a22b-instruct-2507", {"expert_residency": "host"}, 2048, "adamw_8bit", {}, False),
    ("qwen3.6-35b-a3b", {}, 4096, "adamw", {}, True),
    ("gpt-oss-20b", {}, 1024, "adamw", {}, True),
    ("granite-3.1-3b-a800m-instruct", {}, 4096, "adamw", {}, True),
    ("nemotron-3.5-lightning-30b-a3b", {}, 1024, "adamw", {}, True),
    ("ernie-4.5-21b-a3b-pt", {"adapter_dtype": "fp32"}, 1024, "adamw", {}, True),
    ("gemma-4-26b-a4b-it", {}, 1024, "adamw", {}, True),
    ("lfm2-8b-a1b", {}, 2048, "adamw", {}, True),
]
#: Each config's (device bytes, the first 16 hex digits of the sha256 of its Footprint's to_dict as sorted JSON), computed at
#: c4120a53 (#2225), the commit before this change.
NO_CARD_WANT = [
    (23_060_807_040, "cf555bcfd5388a38"), (23_057_399_168, "14dd0ceeb528a372"), (26_614_431_104, "a686166260141487"),
    (22_365_863_296, "51d94679494cb7c1"), (29_342_825_856, "c7164d3c01f70a2a"), (24_412_584_960, "c22f12aced5d03f7"),
    (27_701_558_272, "7908ccd283e3ee58"), (7_409_922_112, "194e0435e9c33802"), (24_544_181_248, "d755310c890bc796"),
    (24_827_735_424, "c03e50d2842a45ea"), (29_114_345_728, "c7f0ee9ddd28cf1b"), (37_108_607_232, "220b779d6a550df9"),
    (5_391_815_808, "c80817e2884ac141"), (8_735_528_064, "c268aad66b92b054"), (28_153_641_536, "6829a4b8952f0c6b"),
    (40_203_006_016, "eed0b53a6b97fe96"), (0, "e2d7e2e05450047e"), (5_808_986_368, "506f93ff98658f89"),
    (24_008_841_208, "e5958de8160240d9"), (18_175_512_856, "a31deed5130a7b7a"), (22_525_422_704, "8e0db824414fe55b"),
    (7_761_955_888, "ce40a399e570caa5"),
]
assert len(NO_CARD_WANT) == len(NO_CARD_CONFIGS)
NO_CARD_TABLE = list(zip(NO_CARD_CONFIGS, NO_CARD_WANT))


def _no_card_digest(cfg, monkeypatch):
    fixture, kw, T, opt, env, dq = cfg
    from experts4bit_qlora.engines import fast

    monkeypatch.setattr(fast, "ABSMAX_DQ_DEFAULT", dq)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    fp = estimate_qlora_footprint(describe_moe(os.path.join(FIXTURES, fixture)), QLoRASetup(**kw), tokens_per_microbatch=T, fixed_length=True,
                                  optimizer=opt)
    for k in env:
        monkeypatch.delenv(k)
    told = fp.to_dict()
    told["unmodelled"] = [u for u in told["unmodelled"] if not u.startswith("micro-batches shorter than")]           # said since #2367
    return fp.device_bytes, hashlib.sha256(json.dumps(told, sort_keys=True).encode()).hexdigest()[:16]


@pytest.mark.parametrize("cfg, want", NO_CARD_TABLE, ids=[f"{c[0]}-{i}" for i, (c, _) in enumerate(NO_CARD_TABLE)])
def test_no_card_is_byte_identical(cfg, want, monkeypatch):
    """No card, no change: every item, detail, unmodelled line and refusal is what c4120a53 returned for the same call. Two rows
    (7 and 14, the offloaded ones) were re-pinned in #2319, which reworded the staging item's detail and moved no byte. The note on shorter micro-batches is newer and left out. Row 4
    (kept MoE layers) was re-pinned when their price was corrected to what lane TPEAK measured."""
    assert _no_card_digest(cfg, monkeypatch) == want


def test_torch_version_alone_is_refused(qwen3):
    with pytest.raises(ValueError, match="compute_capability"):
        estimate_qlora_footprint(qwen3, QLoRASetup(), tokens_per_microbatch=1024, torch_version="2.8.0")
    with pytest.raises(ValueError, match="major, minor"):
        estimate_qlora_footprint(qwen3, QLoRASetup(), tokens_per_microbatch=1024, compute_capability=9)


# --- the census: every box, every arm -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("box", CARDS)
@pytest.mark.parametrize("arm", ARMS)
def test_card_aware_estimate_against_the_census(box, arm, qwen3, monkeypatch):
    """The card-aware estimate is the card-independent one less the cuBLAS bound's slack on that card, and covers the census's
    requested peak in every arm whose live items it models; f32a8 stays under by exactly its documented spread."""
    before = _estimate(qwen3, arm, monkeypatch).device_bytes
    after = _estimate(qwen3, arm, monkeypatch, compute_capability=CARDS[box], torch_version=TORCH).device_bytes
    assert before == NO_CARD[arm]
    assert after == NO_CARD[arm] - CARD_SAVING[box]
    req, _alloc = CENSUS[box][arm]
    if arm in UNDER[box]:
        assert req - after == UNDER[box][arm]
    else:
        assert after >= req, (box, arm, after - req)


@pytest.mark.parametrize("box", CARDS)
@pytest.mark.parametrize("arm", ["fd8", "pre8", "cd8"])
def test_8x128_loss_peak_is_covered_inside_the_cublaslt_bound(box, arm, qwen3, monkeypatch):
    """At the 8 x 128 loss-backward peak every named item is live at its own size (RESULTS-tpeak.md, -a1.md), and the card-aware
    estimate covers the requested peak by under 2 MiB: the two cuBLASLt workspaces it prices as a bound (torch 2.8 allocates
    them per call, so none is live there) less the 171,940-174,080 B by which the census's sub-MiB blocks pass the 4 MiB
    small-allocations heuristic. Stated, not hidden: on items alone that heuristic is short at this peak."""
    after = _estimate(qwen3, arm, monkeypatch, compute_capability=CARDS[box], torch_version=TORCH).device_bytes
    margin = after - CENSUS[box][arm][0]
    assert 0 <= margin < recipe.CUBLAS_HANDLES * recipe.CUBLASLT_WORKSPACE_BYTES
    assert margin == {"tpeak-5090-1": {"fd8": 1_923_920, "pre8": 1_923_972, "cd8": 1_923_960},
                      "tpeak-l40s-1": {"fd8": 1_924_632, "pre8": 1_923_952, "cd8": 1_924_044},
                      "tpeak-h100nvl-1": {"fd8": 1_923_608, "pre8": 1_923_584, "cd8": 1_923_656}}[box][arm]


@pytest.mark.parametrize("box", CARDS)
def test_the_cublas_item_is_the_census_blocks(box, qwen3, monkeypatch):
    """Two handles, each at the block size the census found live (two blocks at every box's fd8 peak), plus cuBLASLt's 1 MiB."""
    fp = _estimate(qwen3, "fd8", monkeypatch, compute_capability=CARDS[box], torch_version=TORCH)
    item = _items(fp)["cuBLAS workspaces"]
    assert item.bytes == 2 * (CENSUS_CUBLAS_BLOCK[box] + MiB) and item.where == "device"
    assert recipe.cublas_workspace_bytes(CARDS[box], TORCH, env={})[0] == CENSUS_CUBLAS_BLOCK[box]


def _kept(tokens, r, adapter_dtype, **kw):
    kw = {"hidden": H, "first_out": FIRST_OUT, "intermediate": INTER, "n_experts": E, "top_k": TOP_K, **kw}
    return recipe.kept_moe_layer_bytes(tokens=tokens, r=r, adapter_dtype=adapter_dtype, **kw)


@pytest.mark.parametrize("box", CARDS)
def test_kept_layers_cost_what_the_census_measured(box):
    """keep8 less cd8, the same compact form without kept layers: 48 layers, covered and within 3 %."""
    measured = CENSUS[box]["keep8"][0] - CENSUS[box]["cd8"][0]
    assert 1.0 <= 48 * _kept(1024, 8, "bf16") / measured < 1.03


@pytest.mark.parametrize("arm,layers,adapter_dtype", [("shipped", 32, "bf16"), ("m", 16, "fp32")])
def test_kept_layers_against_an_older_run_at_another_shape(arm, layers, adapter_dtype):
    """Real rows, rank 16, both adapter dtypes (tc1-5090-52). The arm without kept layers ran without the compact form, so the
    difference of the peaks is a check of size, not an exact reading: covered, and within 12 %."""
    folder = os.path.join(ROOT, "bench", "h2h-2026-10-02", "tc1", "receipts", "tc1-5090-52")
    runs = [json.load(open(os.path.join(folder, f"qwen3keepab_e4b_fused_attn4_{arm}_keep{k}_d2.json"))) for k in (0, 1)]
    assert [d["keep_ab"]["layers_kept"] for d in runs] == [0, layers] and runs[1]["keep_ab"]["gnf4_compact_delta"] == "1"
    tokens = runs[1]["micro_batch"] * max(n for step in runs[1]["microbatch_padded_len"] for n in step)
    measured = (runs[1]["peak_vram_gb"] - runs[0]["peak_vram_gb"]) * 1e9
    assert tokens == 1110 and 1.0 <= layers * _kept(tokens, 16, adapter_dtype) / measured < 1.12


def test_a_kept_layer_is_its_tensors():
    """At TPEAK's shape, tensor by tensor (the list of ``keep8`` less that of ``cd8``, per layer)."""
    rows = 1024 * TOP_K
    outputs, gathered, activation = 58_720_256, 33_554_432, 25_165_824
    assert outputs == rows * (FIRST_OUT + H) * 2 and gathered == rows * H * 2 and activation == rows * FIRST_OUT * 2
    two_hidden_states, router, small = 2 * 1024 * H * 2, 1024 * E * 4, rows * 40
    assert _kept(1024, 0, "bf16") == outputs + gathered + activation + two_hidden_states + router + small
    # A x of both adapters, over the padded rows
    padded, _ = recipe.grouped_nf4_padded_rows_bound(n_experts=E, top_k=TOP_K, tokens=1024, hidden=H, first_out=FIRST_OUT,
                                                     intermediate=INTER, adapter_dtype="bf16")
    assert _kept(1024, 8, "bf16") - _kept(1024, 0, "bf16") == 2 * padded * 8 * 2
    assert _kept(1024, 8, "fp32") - _kept(1024, 0, "fp32") == 2 * padded * 8 * 4


@pytest.mark.parametrize("r,adapter_dtype", [(8, "bf16"), (16, "bf16"), (16, "fp32")])
def test_the_estimate_prices_kept_layers_for_its_own_adapters(r, adapter_dtype, qwen3):
    setup = QLoRASetup(keep_moe_layers=32, r=r, alpha=r, adapter_dtype=adapter_dtype)
    item = _items(estimate_qlora_footprint(qwen3, setup, tokens_per_microbatch=1110))["kept MoE activations"]
    assert item.bytes == 32 * _kept(1110, r, adapter_dtype) and "NF4_QLORA_COMPACT_DELTA=1" in item.detail


def test_kept_layers_hold_no_expert_adapter_when_the_experts_are_frozen(qwen3):
    def kept(r):
        setup = QLoRASetup(keep_moe_layers=32, r=r, alpha=r, train_experts=False)
        return _items(estimate_qlora_footprint(qwen3, setup, tokens_per_microbatch=1110))["kept MoE activations"].bytes
    assert kept(8) == kept(64) > 0


def test_the_literals_are_the_receipts():
    """Every census literal above, re-derived from each receipt file the tree holds (tpeak-5090-1 since #2221; the other two
    boxes from #2227); a box whose receipts are not in the tree yet is named in the skip."""
    missing = []
    for box, arms in CENSUS.items():
        d = os.path.join(RECEIPTS, box, "receipts")
        if not os.path.isdir(d):
            missing.append(box)
            continue
        for arm, (req, alloc) in arms.items():
            r = json.load(open(os.path.join(d, f"{arm}.json")))
            assert tuple(r["gpu"]["capability"]) == CARDS[box] and r["versions"]["torch"] == TORCH
            rows = [x for x in r["rows"] if 2 <= x["step"] <= 8 and "peak_req" in x]
            assert (max(x["peak_req"] for x in rows), max(x["peak_alloc"] for x in rows)) == (req, alloc), (box, arm)
            if arm in ("fd8", "fd32", "f32a8"):
                assert r["estimate"]["device_bytes"] == {"fd8": 22_991_601_024, "fd32": 22_820_420_992,
                                                         "f32a8": 26_184_514_944}[arm]           # the frozen bars
        h = os.path.join(d, "fd32.json")
        r = json.load(open(h))
        dequant = [g for gs in r["targets"].values() for g in gs if "dequant_groups" in g["group"]]
        assert bool(dequant) == (CARDS[box] == (9, 0)), box      # the grouped_mm route ran on sm_90 only
        if box == "tpeak-h100nvl-1":
            moe = {g["group"]: g["bytes"] for g in r["targets"]["1026"]}
            rc = {g["group"]: g["bytes"] for g in r["targets"]["1024"]}
            want = H100_FD32
            assert moe["site:nf4_route.py:211 dequant_groups | alloc:moe"] == want["moe"]["dequant_groups"]
            assert moe["site:nf4_route.py:269 grouped_mm_dgrad | alloc:moe"] == want["moe"]["grouped_mm_dgrad"]
            assert moe["site:nf4_qlora.py:860 backward | alloc:moe"] == want["moe"]["delta_input_grad"]
            assert moe["unattributed:python frames | alloc:moe"] == want["moe"]["incoming_grad"]
            assert moe["site:bitsandbytes/backends/cuda/ops.py:337 _ | alloc:moe"] == want["moe"]["absmax"]
            assert rc["site:nf4_route.py:211 dequant_groups | alloc:rc"] == want["rc"]["dequant_groups"]
            assert rc["site:nf4_route.py:257 grouped_mm_forward | alloc:rc"] == want["rc"]["grouped_mm_forward"]
            assert sum(v for k, v in moe.items() if k.startswith("static:")) == want["static"]
            calls = [c for c in r["calls"] if c[0] == 1024]
            assert {c[5] for c in calls} == {want["groups"]} and len(calls) == 2
            rows = {x["id"]: x for x in r["rows"]}
            assert (rows[1026]["peak_req"], rows[1024]["peak_req"]) == (want["moe"]["peak"], want["rc"]["peak"])
    if missing:
        pytest.skip(f"receipts not in this tree yet (#2227): {missing}")


# --- the H100 NVL's fd32 peak, item by item -------------------------------------------------------------------------------------

def test_h100_fd32_dgrad_moment_is_priced_item_by_item(qwen3, monkeypatch):
    """At s3.mb2 moe L47 the grouped_mm route's gate_up dgrad holds, besides the static items, 47 saved layer inputs and the two
    32 MiB cuBLAS workspaces: the dequantized stack [119, 1536, 2048] bf16, the dgrad's incoming gradient [R, first_out], the
    LoRA delta's input gradient [R, H] and the dgrad's output [R, H] (with torch._grouped_mm's 91,644 B of argument buffer and
    CUTLASS workspace, under 1 MiB, in the small-allocations item), and gate_up's expanded absmax. Each item is the route
    moment's at the census's 119 groups; at the bound (128) the moment covers what was live, and the estimate covers the peak."""
    T, R = 4096, 4096 * TOP_K
    m, want = H100_FD32["moe"], H100_FD32
    assert recipe.grouped_nf4_route_weight_bytes("grouped_mm", n_groups=want["groups"], out_features=FIRST_OUT,
                                                 in_features=H) == m["dequant_groups"]
    assert m["incoming_grad"] == R * FIRST_OUT * 2
    assert m["delta_input_grad"] == R * H * 2
    assert 0 < m["grouped_mm_dgrad"] - R * H * 2 < MiB
    assert m["absmax"] == E * FIRST_OUT * (H // 64) * 4
    fp = _estimate(qwen3, "fd32", monkeypatch, compute_capability=(9, 0), torch_version=TORCH)
    items = _items(fp)
    assert items["cuBLAS workspaces"].bytes - want["cublas"] == 2 * MiB      # the cuBLASLt bound; none live here
    kw, _, _ = ARMS["fd32"]
    branch = items["activations"].bytes - 48 * T * H * 2                    # the activation item above the saved inputs
    routes, _, why = recipe.grouped_nf4_train_routes((9, 0), torch_version=TORCH, n_experts=E, top_k=TOP_K, routed_rows=R)
    assert why is None and set(routes) == {"grouped_mm"}
    one_layer = T * ((H + 1024 + H) * 2 + TOP_K * (FIRST_OUT + INTER + H) * 2 + E * 4)
    moment, how = recipe._grouped_nf4_route_moments(qwen3, QLoRASetup(**kw), T, one_layer, routes)
    assert "gate_up dgrad" in how and "grouped_mm" in how
    at_119 = one_layer + m["dequant_groups"] + m["absmax"] + R * (FIRST_OUT + 2 * H) * 2
    assert moment == at_119 + (E - want["groups"]) * FIRST_OUT * H * 2 == 1_528_823_808
    live = m["peak"] - want["static"] - want["saved_inputs"] - want["cublas"]
    assert live == 1_344_864_840
    assert at_119 >= live and moment >= live
    assert m["dequant_groups"] + m["incoming_grad"] + m["delta_input_grad"] + m["grouped_mm_dgrad"] + m["absmax"] <= at_119
    assert branch >= moment and f"{moment / 1e9:.2f} GB" in items["activations"].detail
    assert branch == 1_570_766_848          # the bucketed delta's backward still binds: padded 0.74 + workspaces 0.50 + one layer
    assert fp.device_bytes - m["peak"] == 248_973_752


def test_h100_fd32_recompute_moment_is_priced(qwen3, monkeypatch):
    """s3.mb2 rc L47, 132,907,008 B under the MoE backward: gate_up's grouped_mm forward with the dequantized stack live, its
    output [R, first_out] (+ the same 91,644 B) and the expanded absmax. The recompute moment, 2 x one layer + the stack + the
    absmax, covers it at 119 groups."""
    T, R = 4096, 4096 * TOP_K
    rc, want = H100_FD32["rc"], H100_FD32
    assert H100_FD32["moe"]["peak"] - rc["peak"] == 132_907_008
    assert 0 < rc["grouped_mm_forward"] - R * FIRST_OUT * 2 < MiB
    one_layer = T * ((H + 1024 + H) * 2 + TOP_K * (FIRST_OUT + INTER + H) * 2 + E * 4)
    live = rc["peak"] - want["static"] - want["saved_inputs"] - want["cublas"]
    assert 2 * one_layer + rc["dequant_groups"] + rc["absmax"] >= live


@pytest.mark.parametrize("box", ["tpeak-5090-1", "tpeak-l40s-1"])
def test_off_sm90_the_route_moments_stay_under_the_fused_branch(box, qwen3, monkeypatch):
    """On sm_120 and sm_89 auto runs the fused kernels (and, for a call of 16 or fewer present groups, the dense route): neither
    holds more than two experts' bf16 weights, so the MoE-backward branch that binds without a card still binds."""
    for arm in ("fd8", "fd32", "f32a8", "cl8"):
        fp = _estimate(qwen3, arm, monkeypatch, compute_capability=CARDS[box], torch_version=TORCH)
        assert "route" in _items(fp)["activations"].detail
        assert _items(fp)["activations"].bytes == _items(_estimate(qwen3, arm, monkeypatch))["activations"].bytes


def test_the_tpeak_bars_stay_the_estimate_at_b765fe43(qwen3, monkeypatch):
    """TPEAK's P0 bars are frozen in its reducer; without a card the estimate is each bar plus exactly #2225's terms
    (tests/test_tpeak_node_census.py), and with one it moves by the cuBLAS item alone."""
    spec = importlib.util.spec_from_file_location("tpeak_reduce", os.path.join(ROOT, "bench", "tpeak", "tpeak_reduce.py"))
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    added = {"fd8": 2 * (32 + 1) * MiB, "fd32": 2 * (32 + 1) * MiB + 65_536 * (5_632 - 4_352) * 2,
             "f32a8": 2 * (32 + 1) * MiB + 131_072 * (4_864 - 4_352) * 4 + 8_192 * (2_048 + 768) * 4}
    for arm in ("fd8", "fd32", "f32a8"):
        assert tr.ESTIMATE[arm] + added[arm] == NO_CARD[arm]
        for box, cap in CARDS.items():
            fp = _estimate(qwen3, arm, monkeypatch, compute_capability=cap, torch_version=TORCH)
            assert fp.device_bytes == tr.ESTIMATE[arm] + added[arm] - CARD_SAVING[box]


# --- the route rule -------------------------------------------------------------------------------------------------------------

@pytest.fixture(params=["mirror", "installed"])
def resolver(request, monkeypatch):
    """Both ways the estimate asks the route: the installed kernel's route_for, and the mirror it falls back on."""
    if request.param == "installed":
        pytest.importorskip("nf4_route")
        assert "nf4_route.route_for" in recipe._gnf4_route_for()[1] and "mirror" not in recipe._gnf4_route_for()[1]
    else:
        monkeypatch.setattr(recipe, "_gnf4_route_for", lambda: (recipe._route_for_mirror, "the mirror"))
    return request.param


ROUTE_CASES = [
    # (card, torch, E, top_k, tokens, GNF4_TRAIN_GEMM, routes or None for a refusal)
    ((9, 0), "2.8.0", 128, 8, 1024, None, {"grouped_mm"}),
    ((9, 0), "2.8.0", 128, 8, 4096, None, {"grouped_mm"}),
    ((12, 0), "2.8.0", 128, 8, 1024, None, {"dense", "fused"}),
    ((8, 9), "2.8.0", 128, 8, 4096, None, {"dense", "fused"}),
    ((12, 0), "2.8.0", 8, 2, 4096, None, {"dense"}),             # Mixtral: 8 experts, every call dense off sm_90
    ((12, 0), "2.8.0", 128, 8, 2, None, {"dense"}),              # 16 routed rows: at most 16 present groups
    ((12, 0), "2.8.0", 128, 8, 3, None, {"dense", "fused"}),     # 24 rows: 8 to 24 groups
    ((9, 0), "2.7.1", 128, 8, 1024, None, {"dense", "fused"}),   # no torch._grouped_mm before 2.8
    ((10, 0), "2.15.0", 128, 8, 1024, None, {"dense", "fused"}),  # grouped_mm on 9.0 only, whatever the torch
    ((9, 0), "2.8.0", 128, 8, 1024, "fused", {"fused"}),
    ((9, 0), "2.8.0", 128, 8, 1024, "decoded", {"decoded"}),
    ((12, 0), "2.8.0", 128, 8, 1024, "grouped_mm", None),
    ((9, 0), "2.7.0", 128, 8, 1024, "grouped_mm", None),
    ((7, 5), "2.8.0", 128, 8, 1024, None, None),                  # below the fused kernels' floor
    ((9, 0), "2.8.0", 128, 8, 1024, "cutlass", None),             # not a route
]


@pytest.mark.parametrize("case", ROUTE_CASES, ids=lambda c: f"{c[0][0]}.{c[0][1]}-t{c[1]}-E{c[2]}-T{c[4]}-{c[5]}")
def test_routes(case, resolver, monkeypatch):
    cap, ver, n_exp, k, T, req, want = case
    if req is not None:
        monkeypatch.setenv("GNF4_TRAIN_GEMM", req)
    routes, how, why = recipe.grouped_nf4_train_routes(cap, torch_version=ver, n_experts=n_exp, top_k=k, routed_rows=T * k)
    if want is None:
        assert why and not routes
    else:
        assert why is None and set(routes) == want, how


def test_the_mirror_is_the_installed_route_for():
    nr = pytest.importorskip("nf4_route")
    assert recipe.GNF4_TRAIN_ROUTES == nr.ROUTES
    assert recipe.GNF4_GROUPED_MM_CAPABILITY == nr.GROUPED_MM_CAPABILITY
    assert recipe.GNF4_DENSE_AUTO_MAX_GROUPS == nr.DENSE_AUTO_MAX_GROUPS
    assert recipe.GNF4_MIN_CAPABILITY == nr.MIN_CAPABILITY
    assert recipe.GNF4_DECODED_MAX_BYTES_DEFAULT == nr.DECODED_MAX_BYTES_DEFAULT
    for cap in ((7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (11, 0), (12, 0), (12, 1)):
        for has in (True, False):
            for req in nr.ROUTES:
                for n in (None, 1, 8, 16, 17, 128):
                    got = recipe._route_for_mirror(cap, has_grouped_mm=has, requested=req, n_groups=n)[0]
                    assert got == nr.route_for(cap, has_grouped_mm=has, requested=req, n_groups=n, vendor="nvidia")[0], \
                        (cap, has, req, n)


def test_a_route_for_without_vendor_is_asked_without_it(monkeypatch):
    """grouped-nf4-gemm 0.43.0 to 0.45.0 (the fast floor is 0.43.0) have route_for without ``vendor``: asked without it."""
    import sys
    import types

    seen = []

    def old_route_for(capability, *, has_grouped_mm, requested="auto", n_groups=None):
        seen.append(n_groups)
        return recipe._route_for_mirror(capability, has_grouped_mm=has_grouped_mm, requested=requested, n_groups=n_groups)

    monkeypatch.setitem(sys.modules, "nf4_route", types.SimpleNamespace(route_for=old_route_for))
    routes, _, why = recipe.grouped_nf4_train_routes((12, 0), torch_version=TORCH, n_experts=E, top_k=TOP_K,
                                                     routed_rows=1024 * TOP_K)
    assert why is None and set(routes) == {"dense", "fused"} and seen[0] == TOP_K and seen[-1] == E


def test_a_card_no_route_trains_on_is_a_refusal(qwen3):
    fp = estimate_qlora_footprint(qwen3, QLoRASetup(), tokens_per_microbatch=1024, compute_capability=(7, 5),
                                  torch_version=TORCH)
    assert not fp.items and fp.refusals and "7.5" in fp.refusals[0]
    ref = estimate_qlora_footprint(qwen3, QLoRASetup(expert_kernel="reference"), tokens_per_microbatch=1024,
                                   compute_capability=(7, 5), torch_version=TORCH)
    assert ref.items and not ref.refusals                # the reference loop takes no grouped-nf4-gemm route


def test_route_weight_bytes():
    one = FIRST_OUT * H * 2
    assert recipe.grouped_nf4_route_weight_bytes("fused", n_groups=128, out_features=FIRST_OUT, in_features=H) == 0
    assert recipe.grouped_nf4_route_weight_bytes("grouped_mm", n_groups=128, out_features=FIRST_OUT, in_features=H) == 128 * one
    assert recipe.grouped_nf4_route_weight_bytes("dense", n_groups=128, out_features=FIRST_OUT, in_features=H) == 2 * one
    assert recipe.grouped_nf4_route_weight_bytes("dense", n_groups=1, out_features=FIRST_OUT, in_features=H) == one
    assert recipe.grouped_nf4_route_weight_bytes("decoded", n_groups=128, out_features=FIRST_OUT,
                                                 in_features=H) == (256 * MiB // one) * one


def test_decoded_chunk_follows_its_switch(monkeypatch):
    one = FIRST_OUT * H * 2
    monkeypatch.setenv("GNF4_DECODED_MAX_BYTES", "1")
    assert recipe.grouped_nf4_route_weight_bytes("decoded", n_groups=128, out_features=FIRST_OUT, in_features=H) == one
    monkeypatch.setenv("GNF4_DECODED_MAX_BYTES", str(3 * one))
    assert recipe.grouped_nf4_route_weight_bytes("decoded", n_groups=128, out_features=FIRST_OUT, in_features=H) == 3 * one
    monkeypatch.setenv("GNF4_DECODED_MAX_BYTES", "-5")
    with pytest.raises(ValueError):
        recipe.grouped_nf4_route_weight_bytes("decoded", n_groups=128, out_features=FIRST_OUT, in_features=H)


def test_decoded_max_bytes_is_the_kernels(monkeypatch):
    nr = pytest.importorskip("nf4_route")
    for v in ("", "1", "268435456", "4096"):
        monkeypatch.setenv("GNF4_DECODED_MAX_BYTES", v)
        assert recipe._decoded_max_bytes() == nr.decoded_max_bytes()


# --- long calls that decode their weights once (GNF4_DECODED_FROM_ROWS) --------------------------------------------------------

@pytest.fixture
def switch(monkeypatch):
    """The switch as a kernel with it reads it, whichever release is installed. Every such kernel is later than #2319's."""
    monkeypatch.setattr(recipe, "_decoded_from_rows", recipe._decoded_from_rows_mirror)
    monkeypatch.setattr(recipe, "_compact_grad_released", lambda: True)
    return lambda value: monkeypatch.setenv("GNF4_DECODED_FROM_ROWS", value)


def _routes(tokens, cap=(12, 0)):
    routes, how, why = recipe.grouped_nf4_train_routes(cap, torch_version=TORCH, n_experts=E, top_k=TOP_K, routed_rows=tokens * TOP_K)
    return {route: n for route, (n, _) in routes.items()}, how, why


@pytest.mark.parametrize("value, tokens, want", [
    ("off", 4096, {"dense": 16, "fused": 128}),
    ("on", 271, {"dense": 16, "fused": 128}),                    # 2,168 rows: 17 experts would get 127 each
    ("on", 272, {"dense": 16, "decoded": 17, "fused": 128}),
    ("on", 2047, {"dense": 16, "decoded": 127, "fused": 128}),
    ("on", 2048, {"dense": 16, "decoded": 128}),                 # 128 rows for each of the 128: no call is left to the fused kernels
    ("300", 4096, {"dense": 16, "decoded": 109, "fused": 128}),
])
def test_a_long_call_is_priced_on_the_decoded_route(value, tokens, want, switch):
    switch(value)
    routes, how, why = _routes(tokens)
    assert why is None and routes == want and ("GNF4_DECODED_FROM_ROWS" in how) == (value != "off")


def test_the_switch_changes_only_what_auto_leaves_to_the_fused_kernels(switch, monkeypatch):
    switch("on")
    assert _routes(4096, cap=(9, 0))[0] == {"grouped_mm": 128}
    for named in ("fused", "dense", "decoded"):
        monkeypatch.setenv("GNF4_TRAIN_GEMM", named)
        assert _routes(4096)[0] == {named: 128}


def test_a_value_the_kernels_refuse_is_a_refusal(qwen3, switch):
    for value in ("1", "yes", "-3", "2.5"):
        switch(value)
        got = estimate_qlora_footprint(qwen3, QLoRASetup(), tokens_per_microbatch=1024, compute_capability=(12, 0), torch_version=TORCH)
        assert not got.items and "GNF4_DECODED_FROM_ROWS" in got.refusals[0]


def test_an_installed_kernel_without_the_switch_ignores_it(monkeypatch):
    import sys
    import types

    monkeypatch.setitem(sys.modules, "nf4_route", types.SimpleNamespace(route_for=lambda cap, **kw: recipe._route_for_mirror(cap, **kw)))
    monkeypatch.setenv("GNF4_DECODED_FROM_ROWS", "on")
    assert _routes(4096)[0] == {"dense": 16, "fused": 128}


def test_the_length_rule_is_the_kernels(monkeypatch):
    nr = pytest.importorskip("nf4_route")
    if not hasattr(nr, "route_by_rows"):
        pytest.skip("the installed grouped-nf4-gemm has no GNF4_DECODED_FROM_ROWS")
    assert recipe.GNF4_DECODED_FROM_ROWS_ON == nr.DECODED_FROM_ROWS
    for value in ("", "off", "0", "on", " ON ", "2", "64", "300", "1", "yes", "-3", "2.5"):
        monkeypatch.setenv("GNF4_DECODED_FROM_ROWS", value)
        try:
            want = nr.decoded_from_rows()
        except ValueError:
            with pytest.raises(ValueError):
                recipe._decoded_from_rows_mirror()
            continue
        assert recipe._decoded_from_rows_mirror() == recipe._decoded_from_rows() == want
        for tokens in (34, 272, 1000, 2047, 2048, 4096):
            theirs = {}
            for n in range(TOP_K, E + 1):
                route = nr.route_for((12, 0), has_grouped_mm=True, requested="auto", n_groups=n, vendor="nvidia")[0]
                theirs[nr.route_by_rows(route, n, tokens * TOP_K)] = n
            assert _routes(tokens)[0] == theirs, (value, tokens)


CARD = dict(compute_capability=(12, 0), torch_version=TORCH)


def test_at_the_default_chunk_the_other_moments_already_cover_long_micro_batches(qwen3, switch):
    """Lane DNM's fourth box: the same layers kept and the same peak, 29.86 GB under a limit of 30, with the switch and without. The decoded
    weights stand in a frozen product, and the adapters' backward, which needs more, comes at another time."""
    setup = QLoRASetup(r=16, adapter_dtype="bf16", keep_layers_under_gb=30, output_kept=False)

    def plan():
        foot = estimate_qlora_footprint(qwen3, setup, tokens_per_microbatch=4096, optimizer="adamw", **CARD)
        held, card = recipe.held_bytes(foot), recipe._card((12, 0), TORCH)
        return foot.device_bytes, [recipe.kept_layers(qwen3, setup, t, held, card=card, width=t // 2)[0] for t in (272, 512, 1024, 2048, 3264, 4030, 4096)]
    off = plan()
    switch("on")
    assert "decoded" in _routes(4030)[0] and plan() == off


def test_a_larger_chunk_raises_the_price_and_keeps_fewer_layers(qwen3, switch, monkeypatch):
    """The whole stack in one chunk, 0.8 GB: now the frozen product is the dearest moment, and the limit still has to hold."""
    monkeypatch.setenv("GNF4_DECODED_MAX_BYTES", str(1 << 30))
    setup, card = QLoRASetup(r=16, adapter_dtype="bf16", keep_layers_under_gb=30, output_kept=False), recipe._card((12, 0), TORCH)

    def plan(tokens):
        foot = estimate_qlora_footprint(qwen3, setup, tokens_per_microbatch=tokens, fixed_length=True, **CARD)
        return _items(foot)["activations"], recipe.kept_layers(qwen3, setup, tokens, recipe.held_bytes(foot), card=card, width=tokens // 2)[0]
    (price, kept), short = plan(4030), plan(256)
    switch("on")
    dearer, fewer = plan(4030)
    assert dearer.bytes > price.bytes + 150e6 and fewer == kept - 1 and "the decoded route's" in dearer.detail
    assert plan(256)[0].bytes == short[0].bytes and plan(256)[1] == short[1]


def test_only_the_experts_that_such_a_call_can_have_are_counted(qwen3, switch):
    """272 tokens decode once only where they reach 17 experts or fewer: 17 experts' weights, and not the 42 that fill a chunk."""
    switch("on")
    setup, one = QLoRASetup(r=16, adapter_dtype="bf16"), FIRST_OUT * H * 2
    routes = recipe._card_routes(qwen3, setup, recipe._card((12, 0), TORCH), 272)[0]
    assert "at 17 groups" in recipe._grouped_nf4_route_moments(qwen3, setup, 272, 0, {"decoded": routes["decoded"]})[1]
    assert recipe._grouped_nf4_route_forward_bytes(qwen3, setup, 272, routes) == 17 * one + E * FIRST_OUT * (H // 64) * 4


def test_stacks_of_different_sizes_are_priced_at_the_larger_count(qwen3, switch):
    switch("on")
    small = replace(qwen3, expert_stacks=(qwen3.expert_stacks[0], replace(qwen3.expert_stacks[1], n_experts=32)))
    assert recipe._card_routes(small, QLoRASetup(), recipe._card((12, 0), TORCH), 1024)[0]["decoded"][0] == 64


def test_pooled_micro_batches_are_priced_at_their_own_length(qwen3, switch, monkeypatch):
    """Eight micro-batches of 256 tokens never decode alone. Their pooled calls have 2,048, and do."""
    monkeypatch.setenv("GNF4_DECODED_MAX_BYTES", str(1 << 30))

    def price(group):
        return estimate_qlora_footprint(qwen3, QLoRASetup(r=16, adapter_dtype="bf16"), tokens_per_microbatch=256, layer_major_microbatches=8,
                                        moe_group=group, optimizer="adamw_8bit", **CARD).device_bytes
    alone, pooled = price(1), price(8)
    switch("on")
    assert "decoded" not in _routes(256)[0] and price(1) == alone
    assert price(8) > pooled + 100e6


# --- the cuBLAS workspace table -------------------------------------------------------------------------------------------------

BIG, SMALL = 32 * MiB, 8_519_680
WORKSPACE_CASES = [
    ((9, 0), "2.8.0+cu128", BIG), ((12, 0), "2.8.0", SMALL), ((8, 9), "2.8.0", SMALL), ((10, 0), "2.11.0", SMALL),
    ((9, 0), "2.2.0", BIG), ((8, 0), "2.7.1", SMALL), ((12, 0), "2.12.0", BIG), ((10, 0), "2.12.1", BIG),
    ((11, 0), "2.13.0", SMALL), ((11, 0), "2.14.1", BIG), ((12, 1), "2.15.0", BIG), ((8, 6), "2.15.0", SMALL),
    ((8, 9), "2.16.0", BIG), ((8, 9), "2.1.2", BIG),             # releases not read: the larger default, as a bound
]


@pytest.mark.parametrize("cap, ver, want", WORKSPACE_CASES, ids=lambda x: str(x))
def test_cublas_default_by_card_and_release(cap, ver, want):
    assert recipe.cublas_workspace_bytes(cap, ver, env={})[0] == want


@pytest.mark.parametrize("val, want", [(":4096:8", BIG), (":4096:2:16:8", SMALL), (":16:8", 16 * 1024 * 8),
                                       ("garbage", SMALL), ("", SMALL), (":0:4", 0)])
def test_cublas_workspace_config_parses_as_torch_does(val, want):
    assert recipe.cublas_workspace_bytes((12, 0), "2.8.0", env={"CUBLAS_WORKSPACE_CONFIG": val})[0] == want


@pytest.mark.parametrize("val, want", [(None, MiB), ("2048", 2 * MiB), ("0", 0), ("abc", MiB), (" 512kb", 512 * 1024),
                                       ("-4", MiB)])
def test_cublaslt_workspace_size(val, want):
    assert recipe.cublaslt_workspace_bytes(env={} if val is None else {"CUBLASLT_WORKSPACE_SIZE": val}) == want


def test_the_card_aware_item_reads_the_switches(qwen3, monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setenv("CUBLASLT_WORKSPACE_SIZE", "0")
    fp = estimate_qlora_footprint(qwen3, QLoRASetup(), tokens_per_microbatch=1024, compute_capability=(12, 0),
                                  torch_version=TORCH)
    assert _items(fp)["cuBLAS workspaces"].bytes == 2 * BIG
    nocard = estimate_qlora_footprint(qwen3, QLoRASetup(), tokens_per_microbatch=1024)
    assert _items(nocard)["cuBLAS workspaces"].bytes == 2 * (BIG + MiB)          # the bound ignores them, as before


# --- mutants: the checks above catch a wrong route rule or workspace table ------------------------------------------------------

def _census_mismatches(qwen3):
    """What the census contradicts in the card-aware estimate, per box: its cuBLAS block size, whether the route it prices
    dequantizes the whole present stack (the census saw dequant_groups on sm_90 only), and the stack's bytes at 119 groups."""
    out = []
    for box, cap in CARDS.items():
        if recipe.cublas_workspace_bytes(cap, TORCH, env={})[0] != CENSUS_CUBLAS_BLOCK[box]:
            out.append(f"{box}: cuBLAS block")
        routes, _, why = recipe.grouped_nf4_train_routes(cap, torch_version=TORCH, n_experts=E, top_k=TOP_K,
                                                         routed_rows=4096 * TOP_K)
        if why or ("grouped_mm" in routes) != (cap == (9, 0)):
            out.append(f"{box}: route {sorted(routes)}")
        w = max((recipe.grouped_nf4_route_weight_bytes(r, n_groups=119, out_features=FIRST_OUT, in_features=H)
                 for r in routes), default=0)
        if (w == H100_FD32["moe"]["dequant_groups"]) != (cap == (9, 0)):
            out.append(f"{box}: decoded stack {w}")
    return out


def test_the_census_contradicts_nothing(qwen3, resolver):
    assert _census_mismatches(qwen3) == []


MUTANTS = {
    "route: grouped_mm on no card": lambda cap, **kw: ("fused", "mutant"),
    "route: grouped_mm on every card": lambda cap, **kw: ("grouped_mm", "mutant"),
    "route: grouped_mm from sm_90 up": lambda cap, **kw: (("grouped_mm" if tuple(cap) >= (9, 0) else "fused"), "mutant"),
}


@pytest.mark.parametrize("name", MUTANTS)
def test_route_mutants_are_caught(name, qwen3, monkeypatch):
    monkeypatch.setattr(recipe, "_gnf4_route_for", lambda: (MUTANTS[name], "mutant"))
    assert _census_mismatches(qwen3)


@pytest.mark.parametrize("name, attr, value", [
    ("32 MiB everywhere", "CUBLAS_DEFAULT_WORKSPACE_BYTES", 32 * MiB),
    ("2.12's rule from 2.2", "CUBLAS_32MIB_DEFAULT_RULES", (((2, 2), (9, 10, 12)),)),
    ("8.5 MB on sm_90", "CUBLAS_32MIB_DEFAULT_RULES", (((2, 2), ()),)),
    ("the default as 4096 KiB x 2", "CUBLAS_DEFAULT_WORKSPACE_BYTES", 4096 * 1024 * 2),
])
def test_workspace_mutants_are_caught(name, attr, value, qwen3, monkeypatch):
    monkeypatch.setattr(recipe, attr, value)
    assert _census_mismatches(qwen3)


def test_weight_mutants_are_caught(qwen3, monkeypatch):
    real = recipe.grouped_nf4_route_weight_bytes
    monkeypatch.setattr(recipe, "grouped_nf4_route_weight_bytes",
                        lambda route, *, n_groups, out_features, in_features: real(
                            "dense" if route == "grouped_mm" else route, n_groups=n_groups, out_features=out_features,
                            in_features=in_features))
    assert _census_mismatches(qwen3)
