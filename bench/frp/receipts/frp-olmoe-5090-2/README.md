# `frp-olmoe-5090-2`: lane FRP on OLMoE-1B-7B-0924-Instruct, READ

One rented RTX 5090 (32,607 MiB, driver 595.99.02; the host's facts are in `forensics.txt`). This box reads FRP's
registration ([`FRP-PREREG.md`](../../FRP-PREREG.md), #2297) and its Amendment 1
([`FRP-PREREG-AMENDMENT-1.md`](../../FRP-PREREG-AMENDMENT-1.md)). It was launched on 2026-12-18 as the lane's first spare:
`frp-olmoe-5090-1` ended before any measurement (see [`../../RESULTS-frp.md`](../../RESULTS-frp.md), "The two boxes"). The
reading is in [`../../RESULTS-frp.md`](../../RESULTS-frp.md).

- **Code:** experts4bit-qlora at the launch commit `5da94d9917e026baeb411fa3025584a771f94e36` (the head of
  `registration/frp`, with `main` at `3599af93` merged in) and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, with torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2 (the
  tripwire's line in `summary.txt` and `logs/tripwire.log`).
- **Registered first.** The registration was pushed alone on the protected branch `registration/frp` (`960a39dd`), then
  the package option and the kit; Amendment 1 (`945cf756`) was pushed alone before any box, then the option's refusals
  (`2869c7d4`) and the kit carrying the amendment (`5da94d99`, the launch commit). The owner line naming this box is on
  #2297.
- **Package:** the launch commit's package tree is `85278f28`: `main`'s plus the new module
  `experts4bit_qlora/engines/fp32_router.py`.
- **Registration record:** `registration.json` is the launcher's record of what the box read; it names
  `bench/frp/FRP-PREREG.md` as `pushed` on `registration/frp` at the launch commit, with that commit's package tree.
- **Model:** `allenai/OLMoE-1B-7B-0924-Instruct` at revision `7f1c97f440f06ce36705e4f2b843edb5925f4498`, loaded in 6.2 s
  (package process) and 6.6 s (bench-switch process), 16 of 16 MoE layers fast-patched and offloaded (`summary.txt`'s
  `FRP_LOAD` lines).
- **Fixture and recipe:** P140's: alpaca `train[:400]`, staged from the controller and checked against its sha256
  `68e3d31c...` before the fetch, seq 2048, micro-batch 2 x accumulation 4, r 16 / alpha 16, AdamW 8-bit, lr 2e-4, seed
  3407; 34 steps an arm (2 warm, 32 timed); P140's 16 held-out rows.
- **Process:** the premise (109 tests at the launch commit) passed 109 of 109 with none skipped. Then the package
  process (XMB's warm-up, 20 rounds of `P1`, `P4` and `B1`) and the bench-switch process (its warm-up, `F1-01` and
  `F4-01`). Times from `outer.log`: the install from 20:43:49Z, the fetch from 20:45:06Z, the package process from
  20:46:18Z, the bench-switch process from 21:01:44Z. Both processes exited 0 and the reducer wrote `verdict.json`.
- **Reading:** READ. Q1 PASSES (NOISE: gap +0.00127, 90% interval -0.00127 to 0.00380, bar 0.02; G1 and G2 held). Q2
  BYTE_EQUAL (both pairs, largest difference 0). Q3 UNTESTED (self-pairs: `P1`'s half ratio 1.0339 is outside [0.98, 1.02];
  its computed readings, NO_COST and FASTER, are reported and not read).
- **Cost:** USD 0.533 against the registration's worst case of 2.90. The launcher's receipt, its teardown proof and its
  ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `warmup_pkg.json` and `warmup_frl.json`: each process's load counts, adapter snapshot hash, untrained held-out loss,
  the warm-up calls at `g` = 1, 2 and 4 with each `g > 1` guard's reading, the memory baseline and the stack.
- `arm_<tag>.json`: 62 arm records (`P1`, `P4` and `B1`, draws 01 to 20; `F1-01` and `F4-01`): per step the wall, the
  four losses (as floats and hex), the stagings, the peak allocated memory, the dispatch and router counters, and at step
  0 the gradient comparison against `P1-01`; per arm the held-out loss (as a float and hex), the snapshot hashes, the
  start time and the start memory.
- `router_pkg.json`: the package process's router record: the option's enable record (with `copy_bytes`), each arm's
  toggle and call counts, the TF32 state, and the sha256 of each file the process ran (`copies`, Amendment 1's A1.8).
- `router_frl.json`: the bench-switch process's: the rounds run, the deadline and its receipt.
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: the runner's lines, the second with its timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link, the CPU model, memory and disk.
- `constraints.txt`: the install's torch pin.
- `logs/`: the tripwire, the premise, the install (`pip.log`), the clone and each box process.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/frp/frp_reduce.py --dir <this directory> --out verdict.json` reads the committed records and writes the
committed `verdict.json` byte for byte (sha256 `83a6dca0e319ca98...`); its stdout is `summary.txt`'s `FRP_VERDICT` line.
`tests/test_frp_results.py` runs it.

## What is not here

`SHA256SUMS` lists all 107 files: the 106 of the box's directory as it was fetched, and `registration.json`. The 29 that
are not committed are in `STORE-ONLY.sha256`, each at the same sha256: the box's `pip freeze` (`versions.txt`), the
download's log (carriage returns), the run's four markers, the shared driver's dataset manifest, the staged data slice,
Python's bytecode cache, and the staged copies of committed code, each with the bytes of its file in this tree.
