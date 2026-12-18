### RLG on three more families (#2211): P1 and P2 HELD on OLMoE, Mixtral and Qwen3.6; the fused path matches the reference's step-0 gradients under the lock on each (receipts, Amendment 4 with its kit, and three claim rows; no code)

- `registration/rlg-a4` merges whole: Amendment 4, its family kit (`bench/rlg/rlg_family.py`, `bench/rlg/family-*/`,
  the family support in `rlg_measure.py`, `rlg_reduce.py` and `rlg_run.sh`, and its tests) and the GPU pre-flight kit
  (`bench/rlg/preflight/`) reach `main` byte-identical to that branch's head, `dc3c6dc2`.
- `bench/rlg/RESULTS-rlg-families.md` reads three boxes, each alone: `rlg-olmoe-5090-1` (OLMoE-1B-7B-0924-Instruct, RTX
  5090), `rlg-mixtral-l40s-1` (Mixtral-8x7B-Instruct-v0.1, L40S) and `rlg-qwen36-l40s-1` (Qwen3.6-35B-A3B, L40S). On
  each, P1 and P2 read HELD, P3, P4 and P6 are REPORTED, and P5 is UNTESTED, because the swaps run only after a gate
  failure. Nothing is VOID.
- `enable_fast_train`'s MoE fusion is within twice the fp32-expert envelope of the per-expert reference on all 113, 225
  and 281 gated statistics end to end and all 112, 224 and 280 in the local replay, in both draws: at most 1.364,
  1.208 and 1.249 times the envelope end to end and 1.131, 1.058 and 1.377 in the replay (bar 2). Under
  `E4B_TRAIN_DETERMINISTIC=1` the reference repeats its own step byte for byte on each card, and so does the fp32 arm,
  Qwen3.6's DeltaNet layers included.
- On Mixtral every expert was routed, so the unrouted-slice check read nothing and is not part of the evidence, as
  Amendment 4 registered. On Qwen3.6 the replay is read at the routed experts' boundary, beside the shared expert. On
  Mixtral and Qwen3.6 the end-to-end envelopes are wide, and the replay carries the sharp reading.
- The shipped defaults are nowhere beyond the same envelope (at most 1.363, 1.880 and 1.067), reported and not gated.
  Their fused RMSNorm ran on all three; the fused rotary ran on OLMoE and Mixtral and not on Qwen3.6; the q/k/v fusion,
  which fuses only Qwen3-MoE attention modules, did nothing; the chunked loss ran the stock loss.
- Every box-written `rlg_verdict.json` is reproduced byte for byte by the reducer from the committed receipts and the
  staged `rlg_family.env`. One card per family, one fixture, step 0 only. This changes no gate, no default and no code.

The receipts in `bench/rlg/receipts/` (`rlg-olmoe-5090-1`, `rlg-mixtral-l40s-1`, `rlg-qwen36-l40s-1`), three
claims-register rows (`e4b.parity.rlg.fused-train-grad-locked.olmoe.5090.2026-12-17`,
`e4b.parity.rlg.fused-train-grad-locked.mixtral.l40s.2026-12-17` and
`e4b.parity.rlg.fused-train-grad-locked.qwen36.l40s.2026-12-17`) and their `docs/STATUS.md` paragraph.
