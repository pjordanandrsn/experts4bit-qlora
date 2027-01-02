### SB results: no usable shared basis across five OLMoE expert adapters (P1 FALSIFIED, P3 UNTESTED; bench only)

- `bench/shared-basis/RESULTS-sb-olmoe.md` and `receipts/sb-olmoe-cpu-1/`: the registered CPU read of five existing OLMoE
  expert adapters. Down's `B` columns overlap across experts beyond chance in every layer (p = 1/201), but the best
  16-direction basis holds at most 0.239 of the pooled energy, short of the registered margin on the two primaries.
- Raw gate_up `A` reads as its random init; whether training's change to `A` is shared is UNTESTED, because no init could
  be reconstructed. No licence; no claim is added; no code changes.
