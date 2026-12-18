### BPC registered (#2298): backward prefetch's copy in pieces, the copy engine's queue, and P140's step

- **Where it lives:** `bench/bpc/BPC-PREREG.md`, pushed alone on `registration/bpc` before the change and the kit.
- **Part A:** a microbenchmark on one RTX 5090. Does a small pinned upload wait for a whole 340 MB copy issued earlier on
  another stream (A1)? Do the matmuls overlap the copy without it (A2)? Do 16 MiB pieces bound the wait to about one
  piece (A3)?
- **Part B:** lane BPH's box and reducer, vendored byte for byte, run twice on P140's step: without the knob and with 16
  MiB pieces.
  - **Q1:** do pieces make backward prefetch pay, by BPF's bars? It is UNTESTED (mechanism) if A3 fails.
  - **P5:** the bytes are equal across the two processes.
- **The kit:** `bench/bpc/bpc_micro.py`, `bpc_reduce.py`, `bpc_run.sh`, `bpc_drive.sh` and the template, with
  `tests/test_bpc_kit.py`.
