### OFP read (#2327): `estimate_qlora_footprint` is short on five of eight offloaded layer-major cells, by up to 3.90 GB; step time over 480 steps is UNTESTED (bench only)

One RTX 5090, Qwen3-30B-A3B, package tree `95f35d24`. The estimate is short of the requested peak for `layer_major_step` at `moe_group` 1
with 1,024 and 4,096 packed tokens a micro-batch, and at `moe_group` 4 with 1,024, 2,048 and 4,096. It covers the stock accumulation loop in
all four cells. The candidate that prices a whole group of micro-batches covers all twelve cells and errs high by up to 3.57 GB. The step-time
question is neither passed nor failed: the host was too uneven. Memory was flat over the 480 steps. No package code changes;
`bench/ofp/RESULTS-ofp.md` has the tables.
