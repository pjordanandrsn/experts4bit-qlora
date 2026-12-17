### SB results (#2200): no usable shared basis across Qwen3-30B-A3B expert adapters (P3 HELD, P1 and P6 FALSIFIED; bench and docs only)

- `bench/shared-basis/RESULTS-sb-qwen.md` and `receipts/sb-qwen-5090-1/`: SB's Qwen box (Amendment 2), one RTX 5090,
  USD 1.888. Two 1,000-step runs of expert LoRA at r 8 saved their init; the read ran on the box over 16 of 48 layers.
- The learned update to gate_up's input factor is shared across experts beyond chance in 16 of 16 layers on both runs
  (P3 HELD), but the best 16-direction shared basis holds a median 0.124 and 0.134 of a typical expert's update, against
  the registered 0.50: SHARED_NOT_LICENSED. Down's output factor misses the registered margin on both runs (P1, P6
  FALSIFIED): NULL_RESULT. No licence; no default moves.
- Two measured rows in `docs/claims.json` and their `docs/STATUS.md` line. The receipts reduce to `verdicts.json` byte
  for byte.
