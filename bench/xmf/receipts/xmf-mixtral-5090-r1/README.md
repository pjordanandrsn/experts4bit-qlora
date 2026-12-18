# `xmf-mixtral-5090-r1`: lane XMF on Mixtral-8x7B-Instruct-v0.1, LICENSED

One rented RTX 5090 (32,607 MiB, driver 580.82.09, a PCIe gen 4 x16 link) on an AMD EPYC 7742 host, 256 logical CPUs visible under a 61.44-CPU quota, 1,056,602,600 kB of memory (`forensics.txt`, `logs/box.log`). The pinned host-to-device ceiling read 24.11 GB/s. This box reads XMF's registration ([`XMF-PREREG.md`](../../XMF-PREREG.md), #2277) for Mixtral. It was launched on
2026-12-18. The reading is in [`../../RESULTS-xmf.md`](../../RESULTS-xmf.md).

- **Code:** experts4bit-qlora 0.59.0 at `d90d4abcfa528c2db4f7b79c697f2d5fb678f0d1` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, with torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2 (the
  tripwire's line in `summary.txt`, and each record's `versions`).
- **Registered first.** The registration was pushed alone on the protected branch `registration/xmf` (`d87c827f`, the
  branch's first commit, 2026-12-17 20:02:02Z), then the kit (`ad657381`, 20:08:18Z). The launch commit is
  Amendment 1 (`07005561`, pushed alone at 14:17:10Z) and the token check's fix (`d90d4abc`, 14:17:20Z) on top of `93e2dfaa`. The owner line naming this box is on #2277 at 14:17:39Z, with Runs rule 1's pre-run note.
- **Package:** the launch commit's package tree is `c21188d6`, `main`'s since the 0.59.0 release.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed; it names
  `bench/xmf/XMF-PREREG.md` as `pushed` on `registration/xmf` at the launch commit, with that commit's package tree.
- **Model:** `mistralai/Mixtral-8x7B-Instruct-v0.1` at revision `eba92302a2861cdc0098cc54bc9f17cb2c47eb61`, loaded in 98.0 s with 32 of 32 MoE layers fast-patched, offloaded and on e4b's reentrant checkpoint (`summary.txt`'s `XMF_LOAD`).
- **Fixture and recipe:** P140's: alpaca `train[:400]`, staged from the controller and checked against its sha256
  `68e3d31c...` before the fetch, seq 2048, micro-batch 2 x accumulation 4, r 16 / alpha 16, AdamW 8-bit, lr 2e-4, seed
  3407; 34 steps (2 warm, 32 timed) in the speed run and in every held-out arm; P140's 16 held rows.
- **Process:** the premise (XMB's 72 and RPF's 10 family tests at the launch commit) passed 82 of 82 with none skipped.
  Then one process: XMB's warm-up, the speed run, the 20 held-out rounds. Times from `outer.log` and the launcher:
  started 14:18:11Z, the install from 14:20:41Z, the fetch from 14:22:50Z, the one process from 14:35:03Z; finished 16:09:50Z. The process exited 0 and the reducer wrote `verdict.json`.
- **Reading:** LICENSED: speed LICENSED (S_4 1.5128, D_4 1.3500 s against 0.686 s; self-pairs 0.9998 and 1.0000), and the held-out reading at `g = 4` WITHIN_BAR_SHIFT (gap -0.00901, 95% interval -0.01231 to -0.00571, bar 0.02).
- **Cost:** USD 3.085 against the registration's worst case of 5.95. The launcher's receipt, its teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `warmup.json`: the load's counts, the adapter snapshot's hash, the untrained held-out loss, the warm-up calls at
  `g` = 1, 2 and 4 with each `g > 1` guard's reading, the memory baseline, and the stack.
- `speed.json`: the speed run, per step and presentation: the wall, the four losses (as floats and hex), the stagings,
  the peak allocated memory, the dispatch counters and grouped-nf4-gemm's route and tile counters, and at step 0 the
  gradient comparison against `G1_a`.
- `arm_<tag>.json`: 40 arm records (`G1` and `G4`, draws 01 to 20): per step the wall, the four losses (as floats and hex), the stagings, the peak allocated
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

`python bench/xmf/xmf_reduce.py --family mixtral --dir <this directory> --out verdict.json` reads the committed records
and writes the verdict. It writes the committed `verdict.json` byte for byte (sha256 `fdc94fa44fa7662f...`), and its stdout is
`summary.txt`'s `XMF_VERDICT` line. `tests/test_xmf_results.py` runs it.

## What is not here

`SHA256SUMS` lists all 75 files: the 74 of the box's directory as it was fetched, and `registration.json`. The 21
that are not committed are in `STORE-ONLY.sha256`, each at the same sha256: the box's `pip freeze` (`versions.txt`; its
numpy line carries a conda build path under a home directory), the download's log (carriage returns), the run's four
markers, the shared driver's dataset manifest, the staged data slice, Python's bytecode cache, and the staged copies of
committed code, each with the bytes of its file in this tree.
