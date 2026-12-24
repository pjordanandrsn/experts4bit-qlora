### `estimate_qlora_footprint` can price a layer-major step

By default it prices the stock accumulation loop, one micro-batch at a time. `layer_major_step` holds more: lane OFP (#2327) read the default
price short on five of eight such steps on Qwen3-30B-A3B, by up to 3.90 GB. Pass `layer_major_microbatches` (micro-batches a step) and the
step's own `moe_group`, and the estimate adds one item, "layer-major accumulation, above one micro-batch". Without them every item is what it
was.

- **It errs high.** With grouped-nf4-gemm 0.52.0 it is 0.36 to 2.76 GB above the eight measured peaks, the most at `moe_group` 4 and 4,096
  tokens a micro-batch.
- **Under the stock LM loss** it also counts every micro-batch's saved log-probabilities, which stay until the one backward. That part is
  derived from the code and was not measured on a card: it decides the price at none of the eight measured steps. A test counts, on a tiny
  model on a CPU, that a step really holds all of them at once.
- **All micro-batches of the step are taken to be equally long.** A step of mixed lengths has no price here, and its longest micro-batch's
  can be too low: the chunked LM loss engages per micro-batch. The estimate says so in `unmodelled`.
- The expert staging item is shared by the step's micro-batches, since such a step stages each layer at most twice.
- **Not priced:** the first step's drift guard, which runs stock forwards beside the step's own saved state.
- **A price draws no random numbers any more.** The adapters were built for real to read their shapes, which moved torch's random state and took
  seconds. They are now built on the meta device; every price is the same.
