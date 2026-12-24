### Stream only the experts selected by the router

Pinned host NF4 training with grouped input gradients and uncompressed scales uses exact rows by default. Adjacent expert rows share a transfer. Backward verifies coverage before each frozen projection reads its weights. Set `E4B_TRAIN_EXACT_ROWS=0` for whole-layer transfers. The log says once which of the two ran and why. Inference and specialized staging policies keep their existing behavior.

Offloaded layer-major steps keep whole stacks through recomputation even when backward prefetch is off. The expert profiler counts actual exact-row transfers and skips coverage hits.

The profile summary uses per-expert copy counts when estimating transfer savings. Older whole-stack profiles still use the count for the layer.
