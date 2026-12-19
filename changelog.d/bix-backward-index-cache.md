### Device-resident backward indices for the layer-major step (`E4B_BACKWARD_INDEX_CACHE=1`, opt-in, default off)

grouped-nf4-gemm uploads each MoE call's routing integers (the group sizes and expert ids, the LoRA bucket plan) to the
device through a value-keyed memo of 8 entries. In `layer_major_step`'s single backward every other layer's forward has
gone through that memo before a layer's recompute, so the recompute and the backward upload their indices again, on the
compute stream, right where backward prefetch has just queued a layer's expert copy. With `E4B_BACKWARD_INDEX_CACHE=1`
(`engines/index_cache.py`) the step widens the memo to enough entries for every distinct upload it makes
(`capacity()`: 5 per MoE dispatch per layer: the expert ids, the forward's M-tiles, the LoRA bucket plan, the dgrad's
M-tiles, and a spare), and on the `fused` route each forward also builds the dgrad's 32-row tiles ahead (`stage_dgrad_tiles`, after
the down projection, never in a recompute), so the backward takes back every device index tensor and uploads nothing;
when the step ends the memo goes back to its own size and is trimmed to it.
- **Values do not change.** A hit returns a tensor holding the integers the upload would have carried (the key is those
  integers and the stream), so every kernel reads the same values.
- **Memory:** at most four entries per dispatch: at most 8,060,928 B on P140's step at `moe_group=1` (7,323,648 B at 4),
  freed when the step ends.
- **Refuses** (`IndexCacheUnavailableError`) when grouped-nf4-gemm has no such memo or tile builder, or
  `GNF4_HOST_REUSE=0` turns the memo off.
- **With the flag off** the step is the path as it was, call for call. The flag is read when a step starts.
- **Tests** (`tests/test_backward_index_cache.py`, with a stand-in for the grouped kernel that makes the fused route's
  uploads, built by grouped-nf4-gemm's own functions and sent through its real memo; CPU, and CUDA where available): at
  `moe_group` 1 and 3, with route-plan reuse and backward prefetch each off and on, the backward makes no pinned index
  upload with the flag on (and some with it off), every loss and adapter gradient is the same bytes, and the memo ends
  the step at its own size; mutants that do not widen the memo, do not build the dgrad's tiles ahead, or do not trim it,
  fail.
