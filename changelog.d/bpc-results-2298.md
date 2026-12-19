### BPC results (#2298): void for citation; a 64 KiB index upload was seen waiting behind the whole expert prefetch copy, and the knob was not merged

- **`bench/bpc/RESULTS-bpc.md` reports lane BPC's box, `bpc-5090-1`** (one RTX 5090, a microbenchmark with no model). It
  read A1 FALSIFIED, A2 HELD and A3 HELD, with Q1 and P5 NOT RUN (Part A gate), but it is **void for citation**: its
  package tree (`main`'s plus the knob) was never on `main`, because the knob was not merged and `main`'s package moved
  after the launch (AGENTS.md §10). Its readings are recorded as observations only.
- **Observed:** a 512 B pinned upload queued after a 340 MB host-to-device copy on another stream waited 0.015 ms. A
  64 KiB upload, the size of grouped-nf4-gemm's index ring slots, waited 5.23 ms, the whole copy, and 16 MiB pieces still
  made it wait for every piece (5.17 ms). The profiler traces agree with the events in every arm.
- **The opt-in `E4B_BACKWARD_PREFETCH_CHUNK_MB` was not merged:** no consequence of the registration licenses it. #2301
  records the observed waits and the fixes that fit one queue.
- **The box's directory, byte-identical to the receipt store**, is under `bench/bpc/receipts/`. Its store-only files are
  listed in `STORE-ONLY.sha256`. The launcher's `registration.json` is among them, because the merge-before-citation
  check refuses it for good.
- **`tests/test_bpc_results.py` re-derives the verdict** byte for byte from the committed receipts.
