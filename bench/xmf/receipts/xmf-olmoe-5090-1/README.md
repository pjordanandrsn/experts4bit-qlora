# `xmf-olmoe-5090-1`: lane XMF on OLMoE-1B-7B-0924-Instruct, NUMERICS_FALSIFIED

One rented RTX 5090 (32,607 MiB, driver 595.91.07, a PCIe gen 4 x16 link) on an AMD EPYC 7763 host, 256 logical CPUs visible under a 61.44-CPU quota, 1,056,597,400 kB of memory (`forensics.txt`, `logs/box.log`). The pinned host-to-device ceiling read 20.25 GB/s. This box reads XMF's registration ([`XMF-PREREG.md`](../../XMF-PREREG.md), #2277) for OLMoE. It was launched on
2026-12-18. The reading is in [`../../RESULTS-xmf.md`](../../RESULTS-xmf.md).

- **Code:** experts4bit-qlora 0.59.0 at `93e2dfaa65ccec2c4156b5b7232bd9f4ae532cfc` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, with torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2 (the
  tripwire's line in `summary.txt`, and each record's `versions`).
- **Registered first.** The registration was pushed alone on the protected branch `registration/xmf` (`d87c827f`, the
  branch's first commit, 2026-12-17 20:02:02Z), then the kit (`ad657381`, 20:08:18Z). The launch commit is
  `main` at `40fe40169f7f5a3dd93bbef988fd74c5e4de6bfd` (the 0.59.0 release) merged into the kit head, pushed at 13:59:43Z. The owner line naming this box is on #2277 at 14:00:34Z.
- **Package:** the launch commit's package tree is `c21188d6`, `main`'s since the 0.59.0 release.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed; it names
  `bench/xmf/XMF-PREREG.md` as `pushed` on `registration/xmf` at the launch commit, with that commit's package tree.
- **Model:** `allenai/OLMoE-1B-7B-0924-Instruct` at revision `7f1c97f440f06ce36705e4f2b843edb5925f4498`, loaded in 14.3 s with 16 of 16 MoE layers fast-patched, offloaded and on e4b's reentrant checkpoint (`summary.txt`'s `XMF_LOAD`).
- **Fixture and recipe:** P140's: alpaca `train[:400]`, staged from the controller and checked against its sha256
  `68e3d31c...` before the fetch, seq 2048, micro-batch 2 x accumulation 4, r 16 / alpha 16, AdamW 8-bit, lr 2e-4, seed
  3407; 34 steps (2 warm, 32 timed) in the speed run and in every held-out arm; P140's 16 held rows.
- **Process:** the premise (XMB's 72 and RPF's 10 family tests at the launch commit) passed 82 of 82 with none skipped.
  Then one process: XMB's warm-up, the speed run, the 20 held-out rounds. Times from `outer.log` and the launcher:
  started 14:05:21Z, the install from 14:06:41Z, the fetch from 14:08:36Z, the one process from 14:11:14Z; finished 14:42:19Z. The process exited 0 and the reducer wrote `verdict.json`.
- **Reading:** NUMERICS_FALSIFIED: the warm-up guard at `g = 4` read 0.02096 against 1e-2 (G1 fails), so the held-out reading at `g = 4` is GROSS_FAIL. The speed reading is LICENSED (S_4 1.3947), and the `g = 2` held-out reading is NOISE.
- **Cost:** USD 0.757 against the registration's worst case of 2.90. The launcher's receipt, its teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `warmup.json`: the load's counts, the adapter snapshot's hash, the untrained held-out loss, the warm-up calls at
  `g` = 1, 2 and 4 with each `g > 1` guard's reading, the memory baseline, and the stack.
- `speed.json`: the speed run, per step and presentation: the wall, the four losses (as floats and hex), the stagings,
  the peak allocated memory, the dispatch counters and grouped-nf4-gemm's route and tile counters, and at step 0 the
  gradient comparison against `G1_a`.
- `arm_<tag>.json`: 60 arm records (`G1`, `G2` and `G4`, draws 01 to 20): per step the wall, the four losses (as floats and hex), the stagings, the peak allocated
  memory, the dispatch and route counters, and at step 0 the gradient comparison against `G1-01`; per arm the held-out
  loss (as a float and hex), the snapshot hashes, the start time and the start memory.
- `heldout_stop.json`: the rounds done and whether the deadline rule stopped them (it did not).
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: the runner's lines, the second with its timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link, the CPU model, memory and disk.
- `constraints.txt`: the install's torch pin.
- `logs/`: the tripwire, the premise, the install (`pip.log`), the clone and the box process.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/xmf/xmf_reduce.py --family olmoe --dir <this directory> --out verdict.json` reads the committed records
and writes the verdict. It writes the committed `verdict.json` byte for byte (sha256 `ac087f77ff2eda84...`), and its stdout is
`summary.txt`'s `XMF_VERDICT` line. `tests/test_xmf_results.py` runs it.

## What is not here

`SHA256SUMS` lists all 95 files: the 94 of the box's directory as it was fetched, and `registration.json`. The 21
that are not committed are in `STORE-ONLY.sha256`, each at the same sha256: the box's `pip freeze` (`versions.txt`; its
numpy line carries a conda build path under a home directory), the download's log (carriage returns), the run's four
markers, the shared driver's dataset manifest, the staged data slice, Python's bytecode cache, and the staged copies of
committed code, each with the bytes of its file in this tree.
