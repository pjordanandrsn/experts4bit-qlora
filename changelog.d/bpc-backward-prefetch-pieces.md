### Backward prefetch can issue its copy in pieces (`E4B_BACKWARD_PREFETCH_CHUNK_MB`, opt-in)

- **What it does:** with backward prefetch on (`E4B_BACKWARD_PREFETCH=1`), `E4B_BACKWARD_PREFETCH_CHUNK_MB=N` copies each
  offloaded layer's home tensors larger than N MiB as consecutive N MiB pieces of their flat storage, in order, on the
  prefetch's side stream.
  - Unset, `0`, or anything but a positive whole number in ASCII digits is the shipped copy, one `copy_` per home tensor,
    call for call.
  - The copy's event is recorded after the last piece, and the same bytes land in the same destinations.
- **Why:** lane BPH's trace showed backward prefetch's copies never overlapping the kernels. Lane BPC (#2298) tests
  whether the cause is the host-to-device copy engine's queue: the compute stream's small index uploads waiting behind one
  340 MB copy. If it is, pieces let them through.
- **Counters:** `BPF_CHUNK_STATS` counts the tensors pieced and the pieces issued, and is cleared by
  `reset_backward_prefetch_stats()`; `BPF_STATS` is unchanged. Under the knob the offload stats' prefetch copy count is
  the copies issued, the pieces included.
- **Cost:** host calls. At 16 MiB, P140's layer takes 21 `cudaMemcpyAsync` instead of 4, about 800 more per training
  step, which a host-bound host pays.
- **Tests:** `tests/test_bpf_chunked.py`, on the CPU and on CUDA (byte identity, and the stream-order race test with
  the knob set).
