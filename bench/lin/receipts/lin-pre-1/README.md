# `lin-pre-1`: lane LIN's first pre-flight, on the reference loop: plan STOP (read for no prediction; void for citation)

One rented NVIDIA H100 NVL (95,830 MiB, driver 595.91.07) on an AMD EPYC 9534 64-Core Processor host (224 logical CPUs
visible, 1,512 GiB of `MemTotal`; `forensics.txt`). It is the pre-flight of lane LIN
([`LIN-PREREG.md`](../../LIN-PREREG.md) with [Amendments 1](../../LIN-PREREG-AMENDMENT-1.md) and
[2](../../LIN-PREREG-AMENDMENT-2.md), #2242), launched on 2026-12-18: one process, `normal` at r = 16, seed 0, 20 steps.
By Amendment 2 it is read for no prediction; its plan decided how the study's boxes are cut. [Amendment
3](../../LIN-PREREG-AMENDMENT-3.md) followed from it. The lane's reading is in
[`../../RESULTS-lin.md`](../../RESULTS-lin.md).

- **Code:** experts4bit-qlora at `93b611c7b40a3ff0563c830ecb579c571ae44cec` (the head of `registration/lin` then: the
  registration, Amendments 1 and 2, the kit and the feature, with `main` at `3599af930` merged in), package tree
  `d3db5b60`; grouped-nf4-gemm 0.51.0 at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`; torch 2.8.0+cu128, transformers
  5.18.0, bitsandbytes 0.50.2 (`launch.json`, `logs/tripwire.log`).
- **Path:** the trainer's default then, the per-expert reference loop (`FAST_TRAIN` unset; the receipt's path block
  records `fast_train: false`).
- **Reading:** load 89 s, median step 112.9 s, evaluation 182 s; T = 23,844 s against a box's cap C = 10,602 s, so
  `lin_plan.py` named **STOP** (`lin_plan.json`, `summary.txt`).
- **Void for citation** (AGENTS.md section 10): the package tree it installed (`d3db5b60`) was never on `main`, so its
  `registration.json` is store-only and `scripts/check_premerge_receipts.py` would refuse it. Its numbers are cited only
  as the reason for Amendment 3, which records them.
- **Cost:** USD 3.386 actual against the worst case USD 7.9. The launcher's receipt, its teardown proof and its ledger
  row are only in the receipt store.

## What is here

`receipts/` holds one receipt per process (`lin_measure.py`'s), `summary.txt` the runner's summary, `launch.json` the
tripwire's launch record, `lin_plan.json` the plan, `constraints.txt` the torch pin, `forensics.txt` the card, CPU,
memory and disk, `outer.log` the runner's own log and `logs/` the clone, install, dependency-fetch and tripwire logs,
and the plan's.

## What is not here

`SHA256SUMS` lists all 32 files: the 31 of the box's directory as it was fetched, and the launcher's
`registration.json`. The 20 that are not committed are in `STORE-ONLY.sha256`, each at the same sha256: the launcher's
`registration.json` (above); `versions.txt` (its Brotli and numpy lines carry build paths under a home directory); the
run's 4 marker files; `ds_manifest.json` (the staged data's manifest; the process receipts record the data's sha256);
Python's bytecode cache of one file; 3 logs with carriage returns (`logs/dataset.log`, `logs/fetch_qwen36.log` and
`logs/lin_pre_s0_r16_normal.log`); and 9 staged copies of committed files (`lin_measure.py`, `lin_plan.py`,
`lin_reduce.py`, `lin_run.sh`, `n9_datasets.py`, `tc1_arm.py`, `tc1_reduce.py`, `tc1_run.sh` and `tp4_alpaca.py`), each
byte-identical to its file at the launch commit `93b611c7`.

The kit's files changed after this box (Amendment 3's kit), so its staged copies match `93b611c7`'s files, not this
tree's.
