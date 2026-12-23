### OFP drafted (#2327): does the memory estimate cover an offloaded layer-major step on packed rows, and does step time hold over 480 steps? (bench and prereg only)

`bench/ofp/OFP-PREREG.md` drafts lane OFP before any run. Part P compares `estimate_qlora_footprint`, and two candidate
corrections, with the requested peak of twelve offloaded training cells on Qwen3-30B-A3B: the stock accumulation loop and
`layer_major_step` at `moe_group` 1 and 4, at 512 to 4,096 packed tokens a micro-batch. Part S times 480 layer-major steps
and splits a step's time with and without exact-row staging (#2319). Committed receipts already show the estimate short on
some steps of lanes BIX and BXS; those steps are not evidence for this lane. The kit is rehearsed on CPU only. No package
code changes and no result is claimed.
