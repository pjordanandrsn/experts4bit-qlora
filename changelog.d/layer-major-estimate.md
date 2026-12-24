### `estimate_qlora_footprint` can price a layer-major step

By default it prices the stock accumulation loop, one micro-batch at a time. `layer_major_step` holds more: lane OFP (#2327) read the default
price short on five of eight such steps on Qwen3-30B-A3B, by up to 3.90 GB. Pass `layer_major_microbatches` (micro-batches a step) and the
step's own `moe_group`, and the estimate adds one item, "layer-major accumulation, above one micro-batch". Without them every item is what it
was.

- **It errs high.** With grouped-nf4-gemm 0.52.0 it is 0.36 to 2.76 GB above the eight measured peaks, the most at `moe_group` 4 and 4,096
  tokens a micro-batch.
- **Under the stock LM loss** it also counts every micro-batch's saved log-probabilities, which stay until the one backward. That part comes
  from the code. It was not the largest term at any measured length, so no measurement tests it where it decides the price.
- The expert staging item is shared by the step's micro-batches, since such a step stages each layer at most twice.
- **Not priced:** the first step's drift guard, which runs stock forwards beside the step's own saved state.
