# `lin-pre-2`: lane LIN's second pre-flight, on the fused expert path: plan SIX (read for no prediction)

One rented NVIDIA H100 NVL (95,830 MiB, driver 570.133.07) on an AMD Ryzen 9 9900X 12-Core Processor host (24 logical
CPUs visible, 123 GiB of `MemTotal`; `forensics.txt`). It is Amendment 3's pre-flight of lane LIN
([`LIN-PREREG.md`](../../LIN-PREREG.md) with [Amendments 1](../../LIN-PREREG-AMENDMENT-1.md),
[2](../../LIN-PREREG-AMENDMENT-2.md) and [3](../../LIN-PREREG-AMENDMENT-3.md), #2242), launched on 2026-12-20: one
process, `normal` at r = 16, seed 0, 20 steps, on the fused expert path. It is read for no prediction; its plan cut the
study into six boxes. The lane's reading is in [`../../RESULTS-lin.md`](../../RESULTS-lin.md).

- **Code:** experts4bit-qlora at `075528334c9935ea9b22d648ce0d9a690c0af6ed` (the head of `registration/lin`: the
  registration, Amendments 1 to 3 with the erratum, the kit and the feature, with `main` at `2d22a5ba2` merged in),
  package tree `7d4379a9`; grouped-nf4-gemm 0.51.0 at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`; torch 2.8.0+cu128,
  transformers 5.18.0, bitsandbytes 0.50.2 (`launch.json`, `logs/tripwire.log`).
- **Path:** `FAST_TRAIN=1`; all 40 expert modules patched with the dgrad backward, none skipped; the expert route
  `grouped_mm`; neither 0.60.0 default engaged (the receipt's path block).
- **Reading:** load 33 s, median step 3.88 s, evaluation 5.2 s; T = 838 s against C = 10,602 s, so `lin_plan.py` named
  **SIX**: six boxes (each seed split into ranks {2, 4} and {8, 16}), each with a 2.114 h deadline, projected 5,854 s,
  worst case USD 9.00 (`lin_plan.json`, `summary.txt`).
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed.
- **Cost:** USD 0.797 actual against the worst case USD 7.97. The launcher's receipt, its teardown proof and its ledger
  row are only in the receipt store.

## What is here

`receipts/` holds one receipt per process (`lin_measure.py`'s), `summary.txt` the runner's summary, `launch.json` the
tripwire's launch record, `lin_plan.json` the plan, `constraints.txt` the torch pin, `forensics.txt` the card, CPU,
memory and disk, `outer.log` the runner's own log and `logs/` the clone, install, dependency-fetch and tripwire logs,
and the plan's.

## What is not here

`SHA256SUMS` lists all 33 files: the 32 of the box's directory as it was fetched, and the launcher's
`registration.json`. The 20 that are not committed are in `STORE-ONLY.sha256`, each at the same sha256: `versions.txt`
(its Brotli and numpy lines carry build paths under a home directory); the run's 4 marker files; `ds_manifest.json` (the
staged data's manifest; the process receipts record the data's sha256); Python's bytecode cache of 2 files; 3 logs with
carriage returns (`logs/dataset.log`, `logs/fetch_qwen36.log` and `logs/lin_pre_s0_r16_normal.log`); and 9 staged copies
of committed files (`lin_measure.py`, `lin_plan.py`, `lin_reduce.py`, `lin_run.sh`, `n9_datasets.py`, `tc1_arm.py`,
`tc1_reduce.py`, `tc1_run.sh` and `tp4_alpaca.py`), each byte-identical to its file at the launch commit `07552833`,
which this tree carries unchanged.
