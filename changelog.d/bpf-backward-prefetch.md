### Backward prefetch of offloaded experts (`E4B_BACKWARD_PREFETCH=1`, opt-in, default off)

Under expert offload a training stage copies a layer's whole expert stack synchronously on the compute stream, so in a
checkpointed backward each layer's recompute first waits for its own copy. With `E4B_BACKWARD_PREFETCH=1`
(`engines/offload.py`, `_ExpertOffload._stage_bpf`), a backward learns the order it stages its layers in (layer A staged,
then B, in the same backward: A's next is B), and from then on, while it stages layer L, it starts the copy of the layer
it will stage next, so that copy overlaps L's recompute and backward. The flag is read at every stage, so it can be turned
on and off between steps.
- **No router output is needed.** A training stage is the whole stack, and the backward's layer order is fixed (the
  reverse of the forward's, for the stock loop and `layer_major_step` at any `moe_group`). The first backward of a process
  only learns.
- **Values do not change.** The same bytes land in the same parameters; the compute stream waits on the copy's event
  before it reads the layer. The destinations are allocated on the compute stream, the pool every synchronous stage uses,
  and the copy runs on the prefetch side stream after waiting for the compute stream's work so far, so device memory
  stays at two layers inside a backward (one outside it) however far the host runs ahead.
- **A link that does not hold** costs one unused copy, evicted when the layer that is actually staged is copied.
  Routed, speculative and NVMe-arena handles and inference policies are never prefetched.
- **Counters:** `engines.offload.BPF_STATS` (`linked`, `issued`, `consumed`, `ready`, `in_flight`, `unused`,
  `backward_sync`); `reset_backward_prefetch_stats()` zeroes them. With `E4B_OFFLOAD_STATS=1` the copies report as the
  `prefetch` policy, and the compute stream's waits as prefetch stall and slack.
- **With the flag off** `stage()` is the path as it was, call for call: nothing is learned and every copy is synchronous.
- **Tests** (`tests/test_backward_prefetch.py`, with a stand-in for the grouped kernel; CPU, and CUDA where available):
  every loss and adapter gradient is the same bytes with the flag on as off, under the stock loop and `layer_major_step`
  (`moe_group` 1 and 3), with route-plan reuse off and on, and with arena homes; after one learning backward every layer
  but the backward's first arrives by prefetch and is used, and the number of copies is unchanged; at most two layers are
  staged inside a backward and one outside (a mutant that keeps the previous layer breaks it); a wrong link costs exactly
  one unused copy and is relearned; a routed handle is never prefetched; an issued copy is not bound before its layer is
  staged; flag off never reaches the new path. On CUDA, with every prefetch destination poisoned, a side stream held
  back (the compute stream's wait on the copy) and a compute stream held back (the side stream's wait before it copies)
  leave the bytes unchanged.
- No speed is claimed. Lane BPF measured it on an RTX 5090 against P140's layer-major configuration: the bytes held and
  the step was not faster by the bar (P2 NO_GAIN, `bench/bpf/RESULTS-bpf.md`).
