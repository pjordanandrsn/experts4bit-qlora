### RLG results (#2211): P1 and P2 HELD on Blackwell, Hopper and Ada; the fused path matches the reference's step-0 gradients under the lock (receipts, two amendments and three claim rows; no code)

Three readings of `bench/rlg/RLG-PREREG.md`, one per GPU architecture, each read alone: `rlg-5090-2` (RTX 5090, under
Amendment 1), `rlg-h100nvl-1` (H100 NVL, Amendment 2) and `rlg-l40s-2` (L40S, Amendment 2's box re-rented under
Amendment 3). Qwen3-30B-A3B with NF4 experts, 512 tokens of Alpaca text, every layer's routing locked to the
reference's own top-8 choice and weights, one training step at step 0. On all three, P1 and P2 read HELD, P3, P4 and P6
are REPORTED, and P5 is UNTESTED, because the swaps run only after a gate failure. Nothing is VOID.

- `enable_fast_train`'s MoE fusion is within twice the fp32-expert envelope of the per-expert reference on all 337
  gated statistics end to end and all 336 in each layer's local replay, in both draws, on each card. The largest is
  1.597, 1.555 and 1.103 times the envelope end to end and 1.283, 0.774 and 1.197 in the replay (bar 2). No unrouted
  expert's adapter slice has a gradient.
- Under `E4B_TRAIN_DETERMINISTIC=1` the reference repeats its own step byte for byte, all 434 recorded tensors, on each
  card, and so does the fp32 arm.
- The shipped defaults (all four non-MoE fusions at their defaults) are nowhere beyond the same envelope (at most 1.444,
  1.323 and 1.284), reported and not gated. The arms' own routers would have chosen otherwise on about 7% of the
  decisions on each card.
- Two boxes read nothing, and their records are published beside the readings: `rlg-5090-1` stopped in its first
  process on a kit fault (the deterministic mode was enabled after bitsandbytes had initialised CUDA) that Amendment 1
  named before the reading ran, and `rlg-l40s-1` was refused at the launcher's pre-flight (a slow host download) before
  anything was installed.
- `bench/rlg/RLG-PREREG-AMENDMENT-2.md` and `-3.md` reach `main` unchanged from their registration branches.
- One card per architecture, one model, one fixture, step 0 only. This changes no gate, no default and no code.

`bench/rlg/RESULTS-rlg.md`, the receipts in `bench/rlg/receipts/` (`rlg-5090-2`, `rlg-h100nvl-1`, `rlg-l40s-2`,
`rlg-5090-1`, `rlg-l40s-1`), three claims-register rows
(`e4b.parity.rlg.fused-train-grad-locked.qwen3.5090.2026-12-16`,
`e4b.parity.rlg.fused-train-grad-locked.qwen3.h100nvl.2026-12-16` and
`e4b.parity.rlg.fused-train-grad-locked.qwen3.l40s.2026-12-16`) and their `docs/STATUS.md` paragraph.
