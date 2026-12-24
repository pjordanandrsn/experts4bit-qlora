### The memory estimate for kept MoE layers was about 2.7 GB too low

`estimate_qlora_footprint` with `keep_moe_layers` counted 71 MB for a layer that holds 129 MB (Qwen3-30B-A3B, 8 rows of 128 tokens). It left out the experts' input, half of the activation's own tensors, the layer's hidden states and the adapters' inner results. With all 48 layers kept it now says 29.34 GB where 29.30 GB was measured, before it said 26.48.

| measured on Qwen3-30B-A3B | layers kept | measured | estimate, now | before |
|---|---|---|---|---|
| 1,024 tokens, rank 8, bf16 adapters | 48 | 6.17 GB | 6.28 GB | 3.42 GB |
| 1,110 tokens, rank 16, bf16 adapters | 32 | 4.51 GB | 4.69 GB | 2.47 GB |
| 1,110 tokens, rank 16, fp32 adapters | 16 | 2.24 GB | 2.49 GB | 1.24 GB |

- The estimate is for `NF4_QLORA_COMPACT_DELTA=1`. Without it a kept layer holds more, and the item says so.
- The last two rows also contain what the compact form saves in the working peak, so they check the size and are not exact.
- Estimates without kept layers do not change.
