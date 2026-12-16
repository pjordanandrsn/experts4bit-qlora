### Training estimate: the fused path's padded LoRA buffers and fp32 routed copies are priced as allocated, and the cuBLAS workspaces as a bound (#2213)

Lane TPEAK's census of e4b's own training loop (Qwen3-30B-A3B, one RTX 5090) found `estimate_qlora_footprint` under the
measured peak at 8 x 128 tokens and with fp32 adapters, and named what it missed. This change prices the items that the
code determines and states the one it does not price. No default and nothing outside the estimate changes.

- **The padded LoRA delta's columns, per route.** The single block (fewer than 16,384 routed rows) keeps gate_up's padded
  block saved through the down call. The old term priced `P x (H + first_out + I)`, but at the peak the live set is
  gate_up's block, down's block and down's output (then its gradient): `P x (H + max(first_out, H + I, 2I))`. At
  Qwen3-30B-A3B's widths that is `P x (2H + I)`, 268,435,456 B more at TPEAK's fp32 peak (P = 131,072). The bucketed
  node (16,384 rows or more) keeps nothing padded between the calls. Its backward rebuilds a block and its gradient while the
  padded output gradient is still pinned (grouped-nf4-gemm 0.51.0): `P x max(first_out + 2H, H + 2I)`. Both are read from
  `kernel/nf4_qlora.py` at the commit CI installs. Both are checked against the census:
  - `P x (2H + I)` live in TPEAK's fp32 and chunked-loss arms;
  - `P x (H + 2I)` at the bucketed node's down-call backward in the `pre32` arm.
- **The routed activations' fp32 copies.** With fp32 adapters the single block copies each call's routed bf16 rows into
  fp32, and `index_copy_`'s backward keeps that copy until the backward. The term is `T x top_k x (H + I) x 4`: 92,274,688 B
  at TPEAK's fp32 peak. bf16 adapters and the bucketed node keep no copy.
- **cuBLAS workspaces, a new item at a stated bound.** PyTorch keeps a cuBLAS handle per thread, and a training step
  runs cuBLAS on two: the loop's and autograd's. TPEAK found two 8,519,680 B workspaces live at its 8 x 128 peak. The
  size depends on the card and the torch release (32 MiB on sm_90, and on sm_100 / sm_120 from torch 2.12), and the
  estimate touches no device, so the item is the bound `2 x (32 MiB + 1 MiB cuBLASLt)`, 69,206,016 B. A larger
  `CUBLAS_WORKSPACE_CONFIG` than `:4096:8` is the caller's to add.
- **Not priced: the caching allocator's block rounding** (the allocated peak over the requested one). It follows the
  order of allocations and frees, not the setup. TPEAK read 112 to 137 MB of it, 0.43 to 0.59 % of the allocated peak, at nine binding
  peaks. The callers that decide a fit already hold their own headroom outside the estimate, and the lanes that compare it
  with a measured peak need the priced items alone. The docstring now says the estimate prices requested bytes and
  names the rounding as the caller's to add.
- **Effect at TPEAK's setups:**

  | setup | estimate, B | change, B |
  |---|---|---|
  | `fd8` | 23,060,807,040 | +69,206,016 |
  | `fd32` | 23,057,399,168 | +236,978,176 |
  | `f32a8` | 26,614,431,104 | +429,916,160 |

  `fd8` now covers its requested peak (`fd32` already did). `f32a8` stays 81 MB under its requested peak: the rest of
  that recompute's working set, which the read found is not one item.
- **The registered bars do not move.** TPEAK's P0 bars stay frozen in `bench/tpeak/tpeak_reduce.py`, and its verdict on the
  committed receipts is unchanged. `tests/test_tpeak_node_census.py` now pins the shipped estimate as each bar plus exactly
  the terms above.
- **Tests:**
  - `tests/test_grouped_nf4_backward_estimate.py` runs one layer's two delta calls and their backward through the
    installed kernel on CPU, on both routes and both adapter dtypes. It follows every storage and checks the padded
    high-water and the held copies against the estimate's terms byte for byte.
  - `tests/test_estimate_tpeak_census.py` pins each term against TPEAK's live-set bytes.
