### BPC read (#2298): a 64 KiB index upload waits behind the whole expert prefetch copy, and 16 MiB pieces do not let it in

- **`bench/bpc/RESULTS-bpc.md` reads lane BPC's box, `bpc-5090-1`** (one RTX 5090, a microbenchmark with no model): **A1
  FALSIFIED**, **A2 HELD**, **A3 HELD**, with Q1 and P5 **NOT RUN (Part A gate)**. A 512 B pinned upload queued after a
  340 MB host-to-device copy on another stream waited 0.015 ms, so at the registered size the copy queue is not why
  backward prefetch overlapped no compute in lane BPH.
- **REPORTING:** a 64 KiB upload, the size of grouped-nf4-gemm's index ring slots, waited 5.23 ms, the whole copy. Cut into
  16 MiB pieces, the copy still made it wait for every piece (5.17 ms). At that size the copies behave as one in-order queue,
  so pieces are not the fix. The profiler traces agree with the events in every arm.
- **The opt-in `E4B_BACKWARD_PREFETCH_CHUNK_MB` does not ship:** no consequence of the registration licenses it for this
  outcome. #2301 records the waits and names the fixes that fit one queue (keep the backward's index tensors on the
  device, or issue a layer's prefetch after its recompute's uploads); the next lane reads a per-stream trace first.
