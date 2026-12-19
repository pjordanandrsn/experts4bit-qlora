### BXS results (#2307): on a slow-CPU host, backward prefetch with the index cache slows neither `moe_group`, so the gate reads DEFAULT_ON

Lane BXS read `bxs-5090-1` (`bench/bxs/RESULTS-bxs.md`, receipts in `bench/bxs/receipts/bxs-5090-1/`): VALID, on a host
whose single-thread CPU loop read 17.44 (BIX's read 29.96).
- **The gate, DEFAULT_ON:** `E4B_BACKWARD_PREFETCH=1` with `E4B_BACKWARD_INDEX_CACHE=1` ran P140's layer-major step at
  S = 1.0075 / 1.0085 of both off at `moe_group=1` and 1.0661 / 1.0672 at `moe_group=4`, and every identity, memory and
  upload check held. With BIX's reading, the pair may become the default (a separate package pull request, then 0.60.0).
- **Q1 NO_GAIN** on this host (the bar is 1.05): at `moe_group=1` the step here is not bound by the device. **Q2
  FALSIFIED:** the busy-time drop was 0.2878 s against the bar 0.2929 s. **P2 HELD:** no backward index upload with the
  cache.
- No claim row (Q1 is not LICENSED).
