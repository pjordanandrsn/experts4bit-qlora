### Hybrid training no longer fails at large batches with a DRAM tier (#2203)

QLoRA training through `enable_hybrid_train` with experts on the DRAM tier stopped with
`ValueError: gnf4_gemv_nf4_grouped rejected the call (rc=-1)` once one layer's DRAM-tier rows needed more than 512 groups
of up to 8 rows, which happens from roughly 4,000 rows (box run `htg4k-h100nvl-1`, lane HTG #2191: Qwen3-30B-A3B, 4,096 tokens, top-8, a quarter of each layer's experts
on DRAM; the 1,024-token fixture ran). Anyone training hybrid with a DRAM tier at that batch size should upgrade.
Results are unchanged wherever training ran before.

- grouped-nf4-gemm's CPU grouped kernels take at most 512 groups per call, and the DRAM bus splits its groups to at
  most 8 rows, so a bus of R rows asked for at least R / 8 groups in one call.
- The DRAM bus's three kernel calls (the forward of `_HybridProjFn` and `_HybridProjTokFn`, the backward's dgrad) now
  go through `hybrid_train._cpu_grouped`, which cuts the bus at group boundaries into calls of at most
  `_CPU_MAX_GROUPS` = 512 groups and concatenates the outputs in order. Every output row of these kernels depends only
  on its own row, its group's expert and its group's size, so the result is the same bytes as one call; at or under
  512 groups it is the one call. The 8-row split is unchanged.
- `tests/test_hybrid_cpu_group_cap.py` runs the shipped code over stand-in kernels that enforce the native contract,
  in both `E4B_HYBRID_TRAIN_GATHER` arms, against the one-call path byte for byte, with four mutants that must fail;
  its last section repeats the check on the real CPU kernels where they build. `tests/test_hybrid_train.py` adds a CUDA
  case over 512 groups. Capability only, no performance claim.
