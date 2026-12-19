### Default change: backward prefetch and the backward index cache are on in `layer_major_step` with experts offloaded (`E4B_BACKWARD_PREFETCH`, `E4B_BACKWARD_INDEX_CACHE`)

- **What changes.** With both variables unset, a `layer_major_step` whose experts are offloaded now runs with backward
  prefetch (the next offloaded layer's experts copied on a side stream while this layer's backward runs) and the
  backward index cache (grouped-nf4-gemm's upload memo widened for the step, so the backward reuses the forward's
  device index tensors). The same bytes: neither changes a loss or a gradient.
- **Memory.** About one layer's expert stack more peak memory in the backward, since two layers' experts are resident
  there instead of one (261.4 MiB on P140, lane BPF). `E4B_BACKWARD_PREFETCH=0` restores single-slot residency.
- **Why.** Lane BIX (#2303, #2304) read the pair at 1.16-1.17x at `moe_group=1` and about 1.12x at `moe_group=4` on a
  GPU-bound RTX 5090 host; lane BXS (#2307) repeated it on a slow-CPU host (single-thread loop 17.44) at 1.008x and
  1.067x with every identity, memory and upload check held, which is its registered gate for this default. Either
  flag alone changed nothing. No claim row (BXS's Q1 read NO_GAIN at `moe_group=1`).
- **Opting out, and the values each flag reads** (as the repo's other default-on flags do, case-insensitive): `0`,
  `false`, `off`, `no` give the old path, call for call. `1`, `true`, `on`, `yes` keep the old explicit meaning:
  prefetch on everywhere, not only in `layer_major_step`, and the cache refusing a missing upload memo. Unset or empty
  is the default; any other value warns once, naming the flag and the value, and reads as the default.
- **Where it applies.** Only inside a `layer_major_step` with offloaded experts. A resident step, the stock training
  loop and serving are unchanged. At the default with grouped-nf4-gemm's memo unavailable (no [fast] extra,
  `GNF4_HOST_REUSE=0`), the step runs without the cache after a `RuntimeWarning` (once per process; checked again
  every step) instead of failing the run; backward prefetch is not affected. Without a CUDA device the prefetch copies
  run inline, with the same bytes.
