### TPEAK registered with its box kit: where e4b's QLoRA training peak falls at today's defaults (bench and tests only; #2213)

- `bench/tpeak/TPEAK-PREREG.md` registers a census, before any run: on Qwen3-30B-A3B at e4b's defaults (r 8, bf16 adapters,
  the fused grouped-nf4-gemm path, checkpointing on, train.py's torch AdamW and loop), at 8 x 128 and 32 x 128 tokens per
  micro-batch, which bracket of a training step holds the memory peak: the forward, the LM loss, each layer's recompute, its MoE
  (LoRA delta) backward, its attention backward, or the optimizer. Nine arms on one RTX 5090, among them grouped-nf4-gemm just
  before #594 beside the pin, `NF4_QLORA_COMPACT_DELTA=1`, `E4B_CHUNKED_LM_LOSS=1`, fp32 adapters and `FAST_TRAIN=0`. Bars on the
  recipe's own estimate, the binding bracket at each shape, a null control between the two kernel builds and #594's bound; rules
  for reopening tile-local LoRA B accumulation and for a `COMPACT_DELTA` default.
- `bench/tpeak/tpeak_census.py` runs `experts4bit_qlora.train.main()` itself, with the memory brackets attached through
  train.py's own `census.PhaseClock` hook, module and gradient hooks inside the backward, and the allocator's history split at
  a sentinel per bracket; `bench/tpeak/tpeak_run.sh` is the box side, started by `bench/tc1/tc1_drive.sh`;
  `bench/tpeak/tpeak_reduce.py` turns the receipts into the predictions and rules with the standard library only.
- `tests/test_tpeak_node_census.py` (USD 0): grouped-nf4-gemm's own `nf4_qlora.py` at both commits on recorded Qwen3 routing:
  #594 leaves the single block's memory alone and lowers the compact bucketed backward by exactly min(gd, x + gx + gAt - B);
  `tests/test_tpeak_reduce.py` self-tests the reducer and the census's per-bracket reduction on synthetic receipts;
  `tests/test_tpeak_census_smoke.py` rehearses the box script on a CPU with a tiny Qwen3-MoE, real NF4 experts, train.py's
  own loop and every exit code. No package code changes and no default moves.
