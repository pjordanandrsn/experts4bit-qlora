### The hybrid tier's DRAM prefill route on the GPU can stage through one bounded, reusable pinned slot, and copy it while the resident experts compute (`enable_dram_staging`, off by default; #2314)

`engines.dram_staging.enable_dram_staging(model, "serial")`, called after `enable_hybrid_tier`, gives every hybrid
layer of one stack geometry ONE pinned host slot and ONE device slot, sized for the most DRAM experts any of those
layers can route at once (`max_experts=` caps it), reused for every layer and chunk. When a prefill chunk computes a
layer's DRAM experts on the GPU (`prefill_gpu_only`), their indices are read and the experts gathered into the pinned
slot before the resident experts are dispatched. The copy to the device slot is one `non_blocking` copy per segment;
the absmax crosses in fp32 and is cast to the compute dtype on the device. Two events guard the slots: the host slot is
refilled only after the last copy out of it has landed, and the device slot is overwritten only after the last kernel
has read it. Mode `serial` issues the copy on the compute stream, after the resident work: the control. Mode `early` issues the
same copy on a side stream (one per stage) right after the gather, before the resident experts are dispatched, so it
runs while they compute; the compute stream waits for it only at the cold kernel. The side stream only copies, and
whole-layer prefetch is unchanged.

- **Same output, bit for bit**: the same bytes, kernel, rows and row order, and the same rounding of the absmax.
  `tests/test_dram_staging.py` pins it through both forward bodies (with and without the dispatch diet) on the CPU,
  in both modes, across layers sharing one slot and chunk sizes from 1 to 17 rows.
- **Stands down to the stock route, counting why** (`dram_staging_stats`): DRAM rows not on the GPU route, NVMe experts
  in the layer's placement, autograd on (a kernel may save the slot for backward; training never stages), a capturing
  CUDA stream, gpt-oss biases, the amortization instrument armed, a routed set larger than a capped slot, or an
  earlier call that gathered and never computed (`stale`).
- **Memory**: each stage holds its capacity's NF4 and fp32 absmax twice, pinned on the host and on the device, from
  the first call that stages until `disable_dram_staging` (which `disable_hybrid_tier` now calls);
  `enable_dram_staging` returns the bytes; `allocate=True` allocates them there, so a shortage raises at enable. The paged server's footprint estimate does not price them yet.
- Every GNF4 kernel still runs on the compute stream, so nothing new is needed from grouped-nf4-gemm.
- Off unless called; `disable_dram_staging` detaches it. No server switch reads it yet, and no speed is claimed: a
  registered lane measures it.
