### TPEAK results (#2213): e4b's training peak at its defaults, bracket by bracket (P0 FALSIFIED, P1 to P6 HELD; bench and docs only)

- `bench/tpeak/RESULTS-tpeak.md` and `receipts/tpeak-5090-1/`: TPEAK's census, one RTX 5090, Qwen3-30B-A3B under train.py's
  own loop on packed Alpaca rows, nine arms, USD 0.975. The training peak is the LM loss backward at 8 x 128 tokens per
  micro-batch (23,145,473,024 B allocated), layer 47's recompute at 32 x 128 (22,555,937,280 B) with no padded delta buffer
  live, and layer 38's recompute with fp32 adapters (26,811,881,984 B): P1 to P3 HELD.
- P0 FALSIFIED: `estimate_qlora_footprint` under-prices the 8 x 128 peak by 153,872,000 B (the allocator's rounding and two
  cuBLAS-workspace-sized blocks, which its docstring leaves to the caller) and the fp32-adapter peak by 627,367,040 B (down's
  padded output priced at first_out instead of H, and the activations' fp32 copies), and covers 32 x 128. By the registration a
  fix naming those items may be proposed; this changes no code.
- grouped-nf4-gemm#594 lowers 95 of 96 MoE backwards of a 32 x 128 step within their bounds and the step's peak by 123,226,688 B
  (requested), and changes nothing at 8 x 128 (P4 to P6 HELD). R1 KEEP: the NO-GO on tile-local LoRA B accumulation stands,
  because the delta does not bind. R2 NO CHANGE: `NF4_QLORA_COMPACT_DELTA` stays opt-in (24,036,864 B lower at 8 x 128).
- Three measured rows in `docs/claims.json` and their `docs/STATUS.md` paragraph. The committed receipts reduce to
  `tpeak_verdict.json` byte for byte.
