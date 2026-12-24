"""The training estimate's terms against lane TPEAK's census of e4b's own training loop (#2213).

TPEAK ran train.py on Qwen3-30B-A3B at e4b's defaults on one RTX 5090 (torch 2.8; grouped-nf4-gemm b4c44dbf, and f0f78573 for
the ``pre`` arms, whose kernel/nf4_qlora.py is the blob CI installs at 30adb1bf) and listed what was live at each bracket's
peak (bench/tpeak/RESULTS-tpeak.md, receipts tpeak-5090-1). Each number below is a live-set byte count from those receipts,
and each test pins one of the estimate's terms against it. In sample: these are the measurements the terms were checked
against, not a held-out claim. The allocator's block rounding the read also named is not priced (the estimate's docstring
says why), so no test here compares an allocated peak."""
import pytest

from experts4bit_qlora import QLoRASetup, describe_moe, estimate_qlora_footprint
from experts4bit_qlora import recipe

H, INTER, FIRST_OUT, TOP_K = 2048, 768, 1536, 8            # Qwen3-30B-A3B: hidden, moe_intermediate, 2 x INTER (gated)
#: fd8 (8 x 128, bf16 adapters), its binding peak s3.mb2 loss_bwd: every item the estimate names, live at its own size
FD8_LIVE = {"frozen expert stacks": 14_955_676_032, "dense weights (bf16)": 3_082_186_752,
            "expert LoRA adapters": 629_145_600, "attention LoRA adapters": 13_369_344, "adapter gradients": 642_514_944,
            "optimizer state (adamw)": 1_285_029_888, "logits held by the caller": 311_164_928}
FD8_SAVED_INPUTS, FD8_STOCK_LOSS = 201_326_592, 3 * 622_329_856
FD8_REQUESTED_PEAK = 23_008_811_392
CUBLAS_BLOCK_TORCH28_SM120 = 8_519_680                     # 4,096 KiB x 2 + 16 KiB x 8: two live at fd8's peak
#: (bracket, P, [P, K] bytes live, [P, N] bytes live, adapter-dtype copies of the routed rows live), each from its receipt's
#: ``rows`` (the bracket's ``delta``) and ``calls`` (that layer's P)
F32A8_RC = ("s4.mb2 rc L38", 131_072, 1_476_395_008, 1_073_741_824, 92_274_688)     # fp32 adapters, the binding peak
F32A8_MOE = ("s2.mb1 moe L47", 40_960, 461_373_440, 335_544_320, 92_274_688)        # its MoE backward
CL8_RC = ("s6.mb2 rc L38", 109_113, 614_524_416, 446_926_848, 0)                    # chunked loss, bf16: the binding peak
PRE32_MOE = ("s2.mb1 moe L47", 42_642, 130_996_224, 174_661_632, 0)                 # 32 x 128, CI's nf4_qlora: bucketed


@pytest.fixture
def qwen3(monkeypatch):
    """Qwen3-30B-A3B's config at the estimate-read switches TPEAK ran under: all unset, enable_fast_train's absmax default on
    (the suite's conftest pins it off for other tests)."""
    import os

    from experts4bit_qlora.engines import fast
    monkeypatch.setattr(fast, "ABSMAX_DQ_DEFAULT", True)
    for k in ("E4B_CHUNKED_LM_LOSS", "E4B_ABSMAX_DQ", "E4B_CHUNKED_EVAL_LOSS", "E4B_TRAIN_FUSE_QKV", "OFFLOAD_EXPERTS", "TRAIN_ARENA"):
        monkeypatch.delenv(k, raising=False)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    topo = describe_moe(os.path.join(root, "tests", "fixtures", "topology_controls", "qwen3-30b-a3b"))
    st = topo.expert_stacks[0]
    assert (topo.hidden_size, st.intermediate, recipe._first_out(st), topo.top_k) == (H, INTER, FIRST_OUT, TOP_K)
    return topo


def _items(topo, setup, T):
    return {i.name: i.bytes for i in estimate_qlora_footprint(topo, setup, tokens_per_microbatch=T, optimizer="adamw").items}


def test_fd8_prices_every_live_item_at_its_size_and_now_the_cublas_workspaces(qwen3):
    """At fd8's peak the read found every priced item at its own size (the frozen stacks 3,072 B over); the requested peak's
    17,210,368 B over the old estimate were two cuBLAS workspaces and 171,008 B (the small allocations' 174,080 B past the
    4 MiB heuristic, less the frozen stacks' 3,072). The workspaces are now an item, at a bound that covers the two blocks,
    so the estimate covers the requested peak."""
    items = _items(qwen3, QLoRASetup(), 1024)
    for name, live in FD8_LIVE.items():
        assert items[name] - live == (3_072 if name == "frozen expert stacks" else 0), name
    assert items["activations"] == FD8_SAVED_INPUTS + FD8_STOCK_LOSS          # the stock loss's branch binds at 8 x 128
    assert items["cuBLAS workspaces"] == 2 * (32 + 1) * 2 ** 20 >= 2 * CUBLAS_BLOCK_TORCH28_SM120
    old = sum(items.values()) - items["cuBLAS workspaces"]
    assert old + 2 * CUBLAS_BLOCK_TORCH28_SM120 + 171_008 == FD8_REQUESTED_PEAK
    assert sum(items.values()) >= FD8_REQUESTED_PEAK


@pytest.mark.parametrize("census", [F32A8_RC, F32A8_MOE], ids=lambda c: c[0])
def test_f32a8_single_block_is_priced_as_it_was_live(qwen3, census):
    """fp32 adapters at 8 x 128: the single block on its ladder. Live in layer 38's recompute and in layer 47's MoE backward:
    gate_up's block [P, H], down's block [P, I] and a [P, H] (down's output, then its gradient) -- P x (2H + I) x 4, where the
    old term priced P x (H + first_out + I) x 4 -- and the fp32 copies of the 8,192 routed rows, [8,192, H] + [8,192, I]."""
    _, P, pk, pn, cast = census
    width, _ = recipe.grouped_nf4_padded_width(hidden=H, first_out=FIRST_OUT, intermediate=INTER, bucketed=False)
    assert pk + pn == P * width * 4 and width == 2 * H + INTER
    assert recipe.grouped_nf4_routed_cast_bytes(top_k=TOP_K, tokens=1024, hidden=H, intermediate=INTER, adapter_dtype="fp32") == cast
    rows, _ = recipe.grouped_nf4_padded_rows_bound(n_experts=128, top_k=TOP_K, tokens=1024, hidden=H, first_out=FIRST_OUT,
                                                   intermediate=INTER, adapter_dtype="fp32")
    assert rows == F32A8_RC[1] >= P                          # the bound is the binding peak's P: 128 groups x 1,024 on the ladder
    assert rows * width * 4 - rows * (H + FIRST_OUT + INTER) * 4 == 268_435_456      # what the old columns left out at the peak


def test_f32a8_branch_holds_the_padded_block_and_the_copies(qwen3):
    """The MoE-backward branch binds f32a8's activation item, and carries the block at the binding peak's bytes plus the copies."""
    T, s = 1024, QLoRASetup(adapter_dtype="fp32")
    _, _, pk, pn, cast = F32A8_RC
    branch, _ = recipe._grouped_nf4_backward(qwen3, s, T, layer=0)
    assert branch - recipe.GNF4_FUSED_WORKSPACES * T * TOP_K * FIRST_OUT * 2 == pk + pn + cast
    stock_loss = T * qwen3.vocab_size * recipe.LOGITS_LOSS_BYTES
    assert _items(qwen3, s, T)["activations"] > 48 * T * H * 2 + stock_loss      # the branch, not the loss, binds


def test_cl8_single_block_columns_at_bf16(qwen3):
    """The chunked loss at 8 x 128 moves the peak into layer 38's recompute: the same columns at bf16, P = 109,113 under the
    bound's 131,072, and no copies (bf16 adapters take the routed rows themselves)."""
    _, P, pk, pn, cast = CL8_RC
    width, _ = recipe.grouped_nf4_padded_width(hidden=H, first_out=FIRST_OUT, intermediate=INTER, bucketed=False)
    assert pk + pn == P * width * 2
    assert recipe.grouped_nf4_routed_cast_bytes(top_k=TOP_K, tokens=1024, hidden=H, intermediate=INTER, adapter_dtype="bf16") == cast
    rows, _ = recipe.grouped_nf4_padded_rows_bound(n_experts=128, top_k=TOP_K, tokens=1024, hidden=H, first_out=FIRST_OUT,
                                                   intermediate=INTER, adapter_dtype="bf16")
    assert rows >= P


def test_pre32_bucketed_backward_holds_the_down_calls_moment(qwen3, monkeypatch):
    """32 x 128 with CI's kernel/nf4_qlora.py (the pre arm): the compact bucketed node holds nothing padded between the calls;
    layer 47's MoE-backward peak held down's output gradient [P, H] and its block and gradient, 2 x [P, I], at bf16:
    P x (H + 2I) x 2. The bucketed columns are the wider of the two calls' moments, gate_up's first_out + 2H at these widths."""
    monkeypatch.setattr(recipe, "_compact_grad_released", lambda: False)       # the kernel the census ran: before #2319's narrower block
    _, P, pk, pn, cast = PRE32_MOE
    assert pk == 2 * P * INTER * 2 and pn == P * H * 2
    width, _ = recipe.grouped_nf4_padded_width(hidden=H, first_out=FIRST_OUT, intermediate=INTER, bucketed=True)
    assert width == max(FIRST_OUT + 2 * H, H + 2 * INTER) and P * width * 2 >= pk + pn
    assert recipe.grouped_nf4_routed_cast_bytes(top_k=TOP_K, tokens=4096, hidden=H, intermediate=INTER, adapter_dtype="fp32") == 0


@pytest.mark.parametrize("setup", [QLoRASetup(), QLoRASetup(adapter_dtype="fp32"), QLoRASetup(expert_kernel="reference"),
                                   QLoRASetup(expert_residency="host")], ids=["fd", "f32a", "ref", "offload"])
def test_every_setup_prices_the_cublas_workspaces_once(qwen3, setup):
    fp = estimate_qlora_footprint(qwen3, setup, tokens_per_microbatch=1024, optimizer="adamw")
    ws = [i for i in fp.items if i.name == "cuBLAS workspaces"]
    assert len(ws) == 1 and ws[0].where == "device" and ws[0].basis == "heuristic"
    assert ws[0].bytes == recipe.CUBLAS_HANDLES * (recipe.CUBLAS_WORKSPACE_BOUND_BYTES + recipe.CUBLASLT_WORKSPACE_BYTES)
    assert ws[0].bytes >= 2 * CUBLAS_BLOCK_TORCH28_SM120 and ws[0].bytes >= 2 * 32 * 2 ** 20   # TPEAK's two; torch 2.12+ on sm_120
