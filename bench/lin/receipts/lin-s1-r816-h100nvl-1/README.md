# `lin-s1-r816-h100nvl-1`: lane LIN, seed 1, ranks 8 and 16: six processes, every one OK

One rented NVIDIA H100 NVL (95,830 MiB, driver 595.91.07) on an AMD EPYC 9534 64-Core Processor host (224 logical CPUs
visible, 1,512 GiB of `MemTotal`; `forensics.txt`). It is one of the six study boxes of lane LIN
([`LIN-PREREG.md`](../../LIN-PREREG.md) with [Amendments 1](../../LIN-PREREG-AMENDMENT-1.md),
[2](../../LIN-PREREG-AMENDMENT-2.md) and [3](../../LIN-PREREG-AMENDMENT-3.md), #2242), launched on 2026-12-20. The
lane's reading, over all six boxes, is in [`../../RESULTS-lin.md`](../../RESULTS-lin.md).

- **Code:** experts4bit-qlora at `075528334c9935ea9b22d648ce0d9a690c0af6ed` (the head of `registration/lin`: the
  registration, Amendments 1 to 3 with the erratum, the kit and the feature, with `main` at `2d22a5ba2` merged in),
  package tree `7d4379a9`; grouped-nf4-gemm 0.51.0 at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`; torch 2.8.0+cu128,
  transformers 5.18.0, bitsandbytes 0.50.2 (`launch.json`, `logs/tripwire.log`).
- **Path:** `FAST_TRAIN=1` in every process; all 40 expert modules patched with the dgrad backward, none skipped; the
  expert route `grouped_mm`; neither 0.60.0 default engaged (each receipt's path block).
- **Processes,** in this order: `lin_s1_r8_fanin_uniform`, `lin_s1_r8_fanin_normal`, `lin_s1_r8_normal`,
  `lin_s1_r16_fanin_uniform`, `lin_s1_r16_fanin_normal` and `lin_s1_r16_normal`. Each exited 0, none diverged
  (`summary.txt`; one receipt each in `receipts/`).
- **This box's own `lin_verdict.json`** reduces only its own six runs: the other 30 read VOID there (missing), so every
  prediction reads UNTESTED. It is the box's record, not the reading; the reading reduces all six boxes.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed.
- **Cost:** USD 5.489 actual against the worst case USD 8.999. The launcher's receipt, its teardown proof and its ledger
  row are only in the receipt store.

## What is here

`receipts/` holds one receipt per process (`lin_measure.py`'s), `summary.txt` the runner's summary, `launch.json` the
tripwire's launch record, `lin_verdict.json` this box's own reduction, `constraints.txt` the torch pin, `forensics.txt`
the card, CPU, memory and disk, `outer.log` the runner's own log and `logs/` the clone, install, dependency-fetch and
tripwire logs, the reduction's and five of the six processes'.

## What is not here

`SHA256SUMS` lists all 41 files: the 40 of the box's directory as it was fetched, and the launcher's
`registration.json`. The 18 that are not committed are in `STORE-ONLY.sha256`, each at the same sha256: `versions.txt`
(its Brotli and numpy lines carry build paths under a home directory); the run's 4 marker files; `ds_manifest.json` (the
staged data's manifest; the process receipts record the data's sha256); Python's bytecode cache of one file; 3 logs with
carriage returns (`logs/dataset.log`, `logs/fetch_qwen36.log` and `logs/lin_s1_r8_fanin_uniform.log`); and 8 staged
copies of committed files (`lin_measure.py`, `lin_reduce.py`, `lin_run.sh`, `n9_datasets.py`, `tc1_arm.py`,
`tc1_reduce.py`, `tc1_run.sh` and `tp4_alpaca.py`), each byte-identical to its file at the launch commit `07552833`,
which this tree carries unchanged.
