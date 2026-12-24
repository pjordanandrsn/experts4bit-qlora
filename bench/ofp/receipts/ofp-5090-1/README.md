# `ofp-5090-1`: lane OFP's box, estimate SHORT, step time UNTESTED, memory FLAT

One rented NVIDIA GeForce RTX 5090 (32,607 MiB, compute capability 12.0, driver 615.71.09, a PCIe link of gen 4 x16) on an AMD EPYC 7543
host with 128 logical CPUs visible (a CPU quota of 30.72) and 241 GiB of memory the box could use. It ran on 2026-12-24 and both parts
passed. The reading is in [`../../RESULTS-ofp.md`](../../RESULTS-ofp.md), the plan in [`../../OFP-PREREG.md`](../../OFP-PREREG.md) (#2327).

- **Code:** experts4bit-qlora 0.60.0 at `727021eccc24e476488a92cdd801bf8789a64e59`, the head of `registration/ofp`, with package tree
  `95f35d24363353ac4e74d829f3c0d3f00df58cfd`; grouped-nf4-gemm 0.52.0 at `5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d`; torch 2.8.0+cu128,
  transformers 5.18.0, bitsandbytes 0.50.2, triton 3.4.0.
- **Before the weights:** the box's own estimates equalled the registered table in all twelve cells, and the premise passed with 177 tests,
  none failing and none skipped.
- **Model and data:** `Qwen/Qwen3-30B-A3B` at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, experts quantized to NF4 on the box and offloaded
  to pinned host memory, 48 of 48 layers; the data slice at the registered sha256 `68e3d31c...`.

## What is here

- `peak.json`: part P, the twelve cells with their estimates, peaks, copies and counters.
- `sustain.json`: part S, the time split and the 480 steps.
- `verdict.json`: the reducer's output, written on the box. Its `q2` is the plan's question 1 (the estimate) and its `q1` the plan's
  question 2 (the step time).
- `summary.txt`, `outer.log`, `forensics.txt`, `constraints.txt` and `logs/`: what the runner and its scripts printed.
- `registration.json`: the launcher's record of what was registered and installed, not a box file.
- `SHA256SUMS`: the digests of all 41 files. The 28 in `STORE-ONLY.sha256` are in the receipt store alone: the staged data slice and its
  manifest, twelve staged copies of kit files (each with the bytes of its file here at the launch commit) and Python's cache of them, four
  marker files, an empty log, the download logs, and the box's `pip freeze` (`versions.txt`), whose numpy line holds a build path that this
  repository's guard refuses.

## Checking the verdict

Copy `peak.json` and `sustain.json` to an empty directory and run `python bench/ofp/ofp_reduce.py <that directory>`. It writes the committed
`verdict.json` byte for byte (sha256 `ce1b51fea667e9d7e04777a41510f63f862191264153bf2d9d49f8d4ede9c478`).
