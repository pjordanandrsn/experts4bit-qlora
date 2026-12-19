### BIX results (#2303): with the backward's index tensors kept on the device, backward prefetch makes P140's layer-major step 1.16x faster on one RTX 5090 (Q1 LICENSED; Q2, P2 and every identity check HELD)

Lane BIX read `bix-5090-1` (`bench/bix/RESULTS-bix.md`, receipts in `bench/bix/receipts/bix-5090-1/`): VALID.
- **Q1 LICENSED:** at `moe_group=1`, `E4B_BACKWARD_PREFETCH=1` with `E4B_BACKWARD_INDEX_CACHE=1` ran the step at S =
  1.1636 and 1.1740 of both flags off (bar 1.05; self-pairs 1.0029 and 0.9982), on a GPU-bound host. Either flag alone
  stayed within 1 % of off. At `moe_group=4` (REPORTING) the pair read 1.1161 and 1.1145.
- **Q2 HELD:** the device's busy time fell by 0.5905 s, more than half the prefetch copies' 1.1253 s: the copies now
  overlap the backward's kernels. With the prefetch alone they overlapped none.
- **P2 HELD:** with the change the backward made no pinned index upload in any timed presentation; without it, about
  637 a step at `moe_group=1`.
- P1, P1x, P4, P1g, P1s and P3 HELD: the same bytes in every arm, and at most 790,016 B more peak memory.
- As registered, one host grants no claim row and no default: both flags stay opt-in. The change's docstring may cite
  this reading in its own pull request after this one merges.
