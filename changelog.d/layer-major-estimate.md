### `estimate_qlora_footprint` can price a layer-major step, and the optimizer's

By default it prices the stock accumulation loop, one micro-batch at a time. `layer_major_step` holds more: lane OFP (#2327) read the default
price short on five of eight such steps on Qwen3-30B-A3B, by up to 3.90 GB.

**Changes the default price:** torch's `adamw` holds a temporary as large as its parameter group. Where that makes the peak, the estimate has a
new item, "optimizer step, above the rest". On Qwen3-30B-A3B at rank 16 it adds up to 1.03 GB with bf16 adapters and 2.19 GB with fp32 ones, the
most at 128 tokens a micro-batch and nothing at 4,096. Higher ranks rise more: rank 64 with fp32 adapters goes from 45.0 to 54.9 GB at 128 tokens,
experts offloaded. `adamw_8bit` prices are what they were. A caller who splits the adapters into smaller groups passes the largest one's bytes as
`optimizer_copy_bytes`.

**New arguments for a layer-major step:**
- `layer_major_microbatches`: how many micro-batches a step, or a list of each one's tokens when they differ. A shorter one can need more than
  a longer one, in the stock loop too, so price each length a run will have; the result's `unmodelled` now says when that can matter.
- `moe_group`: the step's own.
- `card_bytes`: the card's `total_memory`. `E4B_CHUNKED_LM_LOSS=auto` decides by the card's size whether all losses run in chunks; without it
  they are priced whole, which is the larger. It must be in bytes, at least 1 GiB, and does nothing for the stock loop.

A model `layer_major_step` does not support (Granite, or Gemma-4 with `moe_group` above 1) comes back as a refusal.

**How good it is:**
- With grouped-nf4-gemm 0.52.0 it is 0.37 to 2.76 GB above the eight measured peaks, the most at `moe_group` 4 and 4,096 tokens. The bounds were
  revised after that read, so it is no independent check.
- Mixed lengths, other models and resident experts have **no reading on a card**. Their prices are formulas, checked by counts on a CPU.
- The optimizer's step was checked against lane TPEAK's 27 readings on three cards: with the card named, at most 0.14 % short.

A price draws no random numbers any more: the adapters whose shapes it reads are built on the meta device.
