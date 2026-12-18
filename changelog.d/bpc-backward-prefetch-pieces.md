### Backward prefetch can issue its copy in pieces (`E4B_BACKWARD_PREFETCH_CHUNK_MB`, opt-in)

- **What it does:** with backward prefetch on (`E4B_BACKWARD_PREFETCH=1`), `E4B_BACKWARD_PREFETCH_CHUNK_MB=N` copies each
  offloaded layer's home tensors larger than N MiB as consecutive N MiB pieces of their flat storage, in order, on the
  prefetch's side stream.
  - Unset, `0`, or anything but a positive whole number is the shipped copy, one `copy_` per home tensor, call for call.
  - The copy's event is recorded after the last piece, and the same bytes land in the same destinations.
- **Why:** lane BPH's trace showed backward prefetch's copies never overlapping the kernels. Lane BPC (#2298) tests
  whether the cause is the host-to-device copy engine's queue: the compute stream's small index uploads waiting behind one
  340 MB copy. If it is, pieces let them through.
- **Counters:** `BPF_CHUNK_STATS` counts the tensors pieced and the pieces issued; `BPF_STATS` is unchanged.
- **Tests:** `tests/test_bpf_chunked.py`.
