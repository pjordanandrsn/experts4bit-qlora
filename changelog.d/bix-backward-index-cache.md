### Device-resident backward indices for the layer-major step (`E4B_BACKWARD_INDEX_CACHE=1`, opt-in, default off)

grouped-nf4-gemm uploads each MoE call's routing integers (the group sizes and expert ids, the LoRA bucket plan) to the
device through a value-keyed memo of 8 entries. In `layer_major_step`'s single backward every other layer's forward has
gone through that memo before a layer's recompute, so the recompute and the backward upload their indices again, on the
compute stream, right where backward prefetch has just queued a layer's expert copy. With `E4B_BACKWARD_INDEX_CACHE=1`
(`engines/index_cache.py`) the step widens the memo to enough entries for every distinct upload it makes
(`capacity()`: 4 per MoE dispatch per layer), so the backward takes back the forward's device tensors and uploads
nothing; when the step ends the memo goes back to its own size and is trimmed to it.
- **Values do not change.** A hit returns a tensor holding the integers the upload would have carried (the key is those
  integers and the stream), so every kernel reads the same values.
- **Memory:** at most `capacity()` entries of one call's int32 integers each: at most 2,359,296 B on P140's 48-layer
  step of four micro-batches at `moe_group=1`, freed when the step ends.
- **Refuses** (`IndexCacheUnavailableError`) when grouped-nf4-gemm has no such memo or `GNF4_HOST_REUSE=0` turns it off.
- **With the flag off** the step is the path as it was, call for call. The flag is read when a step starts.
- **Tests** (`tests/test_backward_index_cache.py`, with a stand-in for the grouped kernel that uploads through
  grouped-nf4-gemm's real memo; CPU, and CUDA where available): at `moe_group` 1 and 3, with route-plan reuse and
  backward prefetch each off and on, the backward makes no pinned index upload with the flag on (and some with it off),
  the forward makes the flag-off uploads, every loss and adapter gradient is the same bytes, and the memo ends the step
  holding the flag-off step's keys; mutants that do not widen the memo, or do not trim it, fail.
