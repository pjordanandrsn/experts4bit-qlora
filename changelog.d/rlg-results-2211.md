### RLG results (#2211): P1 and P2 HELD on one RTX 5090; the fused path matches the reference's step-0 gradients under the lock (receipts and a claim row; no code)

`rlg-5090-2`, the reading of `bench/rlg/RLG-PREREG.md` with its Amendment 1: Qwen3-30B-A3B with NF4 experts, 512 tokens
of Alpaca text, every layer's routing locked to the reference's own top-8 choice and weights, one training step at
step 0. P1 and P2 read HELD; P3, P4 and P6 are REPORTED; P5 is UNTESTED, because the swaps run only after a gate
failure. Nothing is VOID.

- `enable_fast_train`'s MoE fusion is within twice the fp32-expert envelope of the per-expert reference on all 337
  gated statistics end to end and all 336 in each layer's local replay, in both draws. The largest is 1.597 times the
  envelope end to end and 1.283 in the replay (bar 2). No unrouted expert's adapter slice has a gradient.
- Under `E4B_TRAIN_DETERMINISTIC=1` the reference repeats its own step byte for byte, all 434 recorded tensors, and so
  does the fp32 arm.
- The shipped defaults (all four non-MoE fusions at their defaults) are nowhere beyond the same envelope (at most
  1.444), reported and not gated. The arms' own routers would have chosen otherwise on about 7% of the decisions.
- The lane's first box, `rlg-5090-1`, stopped in its first process on a kit fault (the deterministic mode was enabled
  after bitsandbytes had initialised CUDA) and measured nothing; Amendment 1 named the cause before the reading ran.
  Its record is published beside the reading's.
- One box, one model, one fixture, step 0 only. This changes no gate, no default and no code.

`bench/rlg/RESULTS-rlg.md`, the receipts in `bench/rlg/receipts/rlg-5090-2/` and `bench/rlg/receipts/rlg-5090-1/`, one
claims-register row (`e4b.parity.rlg.fused-train-grad-locked.qwen3.5090.2026-12-16`) and its `docs/STATUS.md`
paragraph.
