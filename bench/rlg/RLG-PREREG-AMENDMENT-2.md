# RLG Amendment 2 (2026-12-16, before its boxes start): the same reading on Ada and Hopper

A sibling of `RLG-PREREG.md` and `RLG-PREREG-AMENDMENT-1.md`, neither of which is edited. No arm, statistic, rule, bar,
fixture or pin moves.

Box `rlg-5090-2` (one RTX 5090, Blackwell, under Amendment 1) read P1 HELD (337 of 337 statistics end to end and 336 of
336 in the replay inside the envelope, both F draws), P2 HELD, P3, P4 and P6 REPORTED and P5 UNTESTED (no swaps: P1
held). One card cannot separate that reading from the card's arithmetic. This amendment registers the same reading on two
more architectures, before the boxes start, each read on its own:

- `rlg-l40s-1`: one L40S (Ada, sm_89).
- `rlg-h100nvl-1`: one H100 NVL (Hopper, sm_90).

- **The kit** is Amendment 1's launch commit (`ad9b44b5`) plus this file: the same `bench/rlg/` kit, start-up order,
  download block, Qwen3-30B-A3B at `ad44e777`, fixture, adapters (drawn from CPU generators, so the same bytes on every
  card), arms, statistics, envelope and reducer.
- **What it licenses.** Per box, as the registration licenses `rlg-5090-2`'s reading. P1 HELD on a box adds that
  architecture to the licence that the fused path matches the reference's gradients to the reference's own precision
  at this fixture, step 0. A P1 FALSIFIED is published at full volume, runs the registered swaps on that box, and
  narrows the licence to the architectures where P1 held; `rlg-5090-2`'s reading stands whatever these boxes read.
- **Two strikes** apply per box as the registration states them.
- **Cost.** Worst cases from the launcher's estimate: the L40S box 3.60 USD (2.0 h at 1.00 USD/h plus 80 GB at 0.02
  USD/GB); the H100 NVL box 8.60 USD (2.0 h at 3.50 USD/h plus 80 GB). The owner line is on #2211.
