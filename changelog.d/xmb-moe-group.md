### layer_major_step(moe_group=g): one MoE dispatch per group of micro-batches (opt-in, default 1)

Cross-micro-batch expert execution ("XMB") in `engines/layer_major.py`. With `moe_group=g > 1`, each decoder layer that
holds an MoE block runs every group of `g` consecutive micro-batches as one unit: the layer's own forward runs once per
micro-batch with its MoE block deferred, then the block (router and experts) runs once over the group's tokens, and its
output is split back onto each micro-batch's residual. Attention and everything before the block stay per micro-batch.
`moe_group=1`, the default, is the existing path, call for call; nothing changes for a caller who does not pass it. No
speed is claimed: the measurement is its own lane.
- **How the layer is split.** A stand-in takes the block's place while the layer runs one micro-batch: it records the
  block's input and returns negative zeros, so the layer's `residual + block(...)` returns the residual bit for bit. No
  decoder layer is re-implemented; the layer's own forward runs.
- **Checkpointing and residency.** The group is the checkpoint unit, under the layer's own checkpoint function (reentrant,
  non-reentrant or e4b's), with the layer's own checkpointing switched off inside it. The saved inputs are the same `g`
  tensors as before. The backward recomputes the group's `g` attention passes and one block dispatch, so that recompute's
  working set is about `g` micro-batches' worth. Under expert offload a step stages exactly what a `g = 1` step stages.
- **Numerics.** The split alone adds no arithmetic: with one micro-batch per group it is `torch.equal` to the stock
  forward, and the first `g > 1` step of each model checks that before its backward (`LayerMajorDriftError` otherwise).
  The grouped dispatch is NOT promised the same bytes: the router's linear and the adapter delta's batched products run
  at the group's row count, and their kernels choose an algorithm by shape, so a router score near a top-k tie can route
  differently. At `g > 1` the losses are the model's own to rounding, and the first step records how far the grouped
  losses are from the stock forward's in `XMB_STATS["guard"]` instead of refusing on it; it warns past a relative 1e-2
  (`XMB_WARN_REL`), a gross check for a wrong split or block, not a bound on rounding. The split's check runs one
  micro-batch at a time, once per model: `2M + 1` extra forwards on the first `g > 1` step. `moe_group=1` keeps the
  drift guard exactly as it was.
- **Supported:** Qwen3-MoE, Mixtral and OLMoE (`XMB_SUPPORTED`), whose decoder layers end `residual +
  block(norm(residual))`; a layer without an expert block runs per micro-batch. **Refused:** Gemma-4; dense offload; a model
  with no expert block to defer; forward hooks on a decoder layer or its MoE block (a layer hook would see the output
  without the block's, a block hook one call per group); and a `moe_group` that is not an integer from 1 to the number of
  micro-batches.
- **Tests** (`tests/test_layer_major_xmb.py`, CPU, tiny random models):
  - `g = 1` never enters the split and is byte-identical to the call without the argument;
  - the split, one micro-batch per group, is `torch.equal` to the stock forward on Qwen3-MoE, OLMoE and Mixtral, and a
    dense layer beside MoE layers runs per micro-batch;
  - the stand-in's negative zeros leave the residual's bits unchanged, signed zeros and infinities included;
  - a model verified at `g = 1` still runs the split's check on its first `g > 1` step;
  - with a row-independent stand-in block, `g = 2` and `g = 3` are `torch.equal` to the stock forward, and their
    gradients are the stock loop's sum, under the reentrant, non-reentrant and no checkpoint, with micro-batches of unequal
    widths and a short last group;
  - one dispatch per group per layer, on the group's rows in micro-batch order, and one checkpoint call per group;
  - under NF4 expert offload, `g = 2` and `g = 3` stage 2n layers cold and 2n - 1 steady, as `g = 1` does, one layer at a
    time;
  - a block whose rows see each other warns on the first step; no checkpoint without a backward;
  - a decoder layer that is not `residual + block(...)` is refused before any backward, and a failure inside the deferred
    pass restores the block and the layer's checkpoint flag;
  - the refusals.
