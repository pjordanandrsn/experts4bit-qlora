### The memory estimate knows of `GNF4_DECODED_FROM_ROWS`

- grouped-nf4-gemm's switch makes long training calls decode their weights once. With the card named, `estimate_qlora_footprint` and
  `keep_layers_under_gb` now count those weights, by the kernels' own length rule.
- On Qwen3-30B-A3B the numbers stay as they were at the default chunk of 256 MiB: the adapters' backward needs more, at another
  time. A larger `GNF4_DECODED_MAX_BYTES` raises the price and keeps fewer layers.
- A layer-major step's pooled micro-batches are priced at the routes of their pooled length.
