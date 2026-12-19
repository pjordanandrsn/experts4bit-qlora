### Default change: backward prefetch and the backward index cache are on in `layer_major_step` (`E4B_BACKWARD_PREFETCH`, `E4B_BACKWARD_INDEX_CACHE`)

- **What changes.** With both variables unset, `layer_major_step` now runs with backward prefetch (the next offloaded
  layer's experts copied on a side stream while this layer's backward runs) and the backward index cache
  (grouped-nf4-gemm's upload memo widened for the step, so the backward reuses the forward's device index tensors). The
  same bytes: neither changes a loss or a gradient.
- **Why.** Lane BIX (#2303, #2304) read the pair at 1.16-1.17x at `moe_group=1` and about 1.12x at `moe_group=4` on a
  GPU-bound RTX 5090 host; lane BXS (#2307) repeated it on a slow-CPU host (single-thread loop 17.44) at 1.008x and
  1.067x with every identity, memory and upload check held, which is its registered gate for this default. Either
  flag alone changed nothing. No claim row (BXS's Q1 read NO_GAIN at `moe_group=1`).
- **Opting out.** `E4B_BACKWARD_PREFETCH=0` and `E4B_BACKWARD_INDEX_CACHE=0` (any value but `1` is off) give the old
  path, call for call. `1` keeps its old meaning: prefetch on everywhere, not only in `layer_major_step`, and the cache
  refusing a missing upload memo.
- **Where it applies.** Only inside `layer_major_step`. The stock training loop, serving and the non-offload paths are
  unchanged. Unset and with grouped-nf4-gemm's memo unavailable (no [fast] extra, `GNF4_HOST_REUSE=0`), the cache stays
  off for the step after one `RuntimeWarning` instead of failing the run; without a CUDA device the prefetch copies run
  inline, with the same bytes.
