### FRL results (#2224): fp32 router logits leave most local route flips in place on three of four families (P1 FALSIFIED on OLMoE, Mixtral and Qwen3-30B-A3B, HELD on Qwen3.6) and do not shrink Mixtral's loss divergence (part (b) FALSIFIED) (receipts and eight claim rows; no code)

Seven readings of `bench/frl/FRL-PREREG.md` with Amendment 1, all launched from the `registration/frl` head that #2228
merged with the same `bench/frl/`. The switch computes each MoE router's logits with a frozen fp32 copy of the router;
it is bench code in the kit.

- Part (a), the local top-k flips one layer of fp32 expert compute produces (lane RFM's count). The fp32 router's local
  flips against the bf16 router's: 1,213 against 2,157 on Qwen3-30B-A3B on an RTX 5090 (ratio 0.562, FALSIFIED), 1,209
  against 2,590 on an L40S (0.467, HELD, its interval 0.00003 under the bar), 378 against 383 on OLMoE (0.987,
  FALSIFIED), 1,327 against 2,882 on Qwen3.6-35B-A3B (0.460, HELD) and 273 against 286 on Mixtral-8x7B (0.955,
  FALSIFIED). Per family: OLMoE, Mixtral and Qwen3-30B-A3B FALSIFIED, Qwen3.6 HELD. Where P1 reads FALSIFIED, fp32
  router logits do not remove most local flips; the registration licenses no claim about which rounding drives them.
- Part (b), Mixtral-8x7B on the hybrid training path, eight steps, three seeds. On an L40S the median largest loss gap
  between the two token-gather orders is 0.108 with fp32 router logits against 0.082 with bf16 ones (bar 0.01): P5
  FALSIFIED, so part (b) reads FALSIFIED. On an H100 NVL the bf16 gap, 0.027, is under the 0.03 test gate (UNTESTED).
  P6, across the two cards, is UNTESTED because neither arm's bf16 gap reaches the 0.15 gate; every seed's adapters
  matched across the cards.
- P7 HELD on both cards: the fp32 router's median step time is 0.997 to 1.011 times the bf16 router's, and its peak at
  most 7.1 MiB higher.
- P2, P3, P4 and P8 are reported. Nothing is VOID. A GPU pre-flight on tiny stand-ins ran first and read clean; it is not
  a reading.
- `bench/frl/frl_reduce.py` at `main` writes each box's verdict byte for byte from the committed receipts, and its lane
  reduction reads the answers above. No code, gate or default changes.

`bench/frl/RESULTS-frl.md`, the receipts in `bench/frl/receipts/` (`frl-qwen3-5090-1`, `frl-qwen3-l40s-1`,
`frl-olmoe-5090-1`, `frl-qwen36-5090-1`, `frl-mixtral-l40s-1`, `frl-step-mixtral-l40s-1`,
`frl-step-mixtral-h100nvl-1`), eight claims-register rows (`e4b.parity.frl.fp32-router-local-flips.*`,
`e4b.train.frl.fp32-router-gather-divergence.mixtral.l40s.2026-12-16`, `e4b.train.frl.fp32-router-cost.*`) and their
`docs/STATUS.md` paragraph.
