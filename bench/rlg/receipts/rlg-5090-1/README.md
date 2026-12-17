# `rlg-5090-1`: lane RLG's first box, stopped in its first process by a kit fault; no measurement

One rented RTX 5090 (32,607 MiB, driver 595.91.07, a PCIe link of at most gen 5 x16) on an AMD Ryzen 9 9950X host with
129,453,540 kB of memory (`forensics.txt`). The run is RLG's first box ([`RLG-PREREG.md`](../../RLG-PREREG.md), #2211),
on 2026-12-16. It wrote no receipt. [Amendment 1](../../RLG-PREREG-AMENDMENT-1.md) names the cause and the fix, and the
lane's reading is the next box, [`rlg-5090-2`](../rlg-5090-2/README.md).

- **Code:** experts4bit-qlora 0.58.1 at `b73ead40e58be7711ed3014c0230cfa07e73f984` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2: the
  tripwire's line in `summary.txt`. The tripwire passed, so the installed commits were the launch's and the pins were
  the registered ones.
- **Registered first.** `b73ead40` is the head of the protected branch `registration/rlg`, created at 17:43:37Z
  (GitHub's record of the branch). The runner's log starts at 17:54:34Z (`outer.log`). #2217 merged that head at
  17:53:59Z as `303be915`, with the same registration bytes and the same `bench/rlg/` tree.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/rlg/RLG-PREREG.md` as `pushed` on `registration/rlg`, the launch commit and its package tree, `f71b312b`
  (`main`'s before #2207); `scripts/check_premerge_receipts.py` finds both on `main`.

## What happened

- **Before the processes, everything passed.** The tripwire, the model fetch (`57G` by `du`, from 17:55:45Z to
  18:24:07Z) and the dataset, whose sha256 was the registered one (`summary.txt`, `outer.log`).
- **R0's capture stopped at its start-up.** `capture_R0` started at 18:24:10Z and exited 1 in `rlg_measure.py`'s
  `_load` -> `_environment` -> `enable_training_determinism()`, which refused with "E4B_TRAIN_DETERMINISTIC=1 must be
  enabled before any CUDA work: CUDA is already initialized" (`logs/capture_R0.log`). It had loaded no model.
- **The runner stopped there,** as registered: R0 failing stops the box, because every later process reads its lock.
  It wrote `R0 FAILED: stopping` and exited 32. The driver does not register 32, so the launcher saw 26, recorded the
  run as HARNESS_ERROR and tore the instance down at 18:24:45Z.
- **No receipt and no verdict.** `receipts/` was empty when it was fetched, and the reducer did not run. There is
  nothing to reduce: no prediction was measured on this box.
- **Cost:** USD 1.241 actual, most of it the model download, against the registration's worst case of USD 3.60. The
  launcher's receipt, its teardown proof and its ledger row are only in the receipt store.

## Why, and what it is not

The fault is the kit's ([Amendment 1](../../RLG-PREREG-AMENDMENT-1.md), "The cause"). `_load` imported transformers and
experts4bit_qlora before it enabled the deterministic mode. On a CUDA host, importing the package imports
bitsandbytes, and bitsandbytes 0.50.2 reads each device's capability at import, which initialises CUDA. The package's
own check then refused, as it is written to. Enabling the mode first through the package would not have been enough:
importing `experts4bit_qlora.engines.train_determinism` runs the package's `__init__` first. That is the package bug
#2218, fixed by #2220. On a CPU, CUDA stays uninitialised, so neither Stage 0 nor the box rehearsal could see it.

- **Not a strike.** The registration's two strikes are for a box that ends early for a reason outside the kit (a dud
  box, a host fault, the deadline). This one ended on the kit's own start-up order, so it is not one of them, and the
  stop rules made the next box wait for the amendment.
- **Named before the next box.** Amendment 1 changes the kit's start-up order (and hardens its model download), and
  its text was pushed on `registration/rlg-a1` at 19:55:44Z, before `rlg-5090-2`'s runner log starts at 19:58:48Z.
  Nothing the registration measures moved.

## What is here

The files the box left, byte-identical to the fetched copy:

- `summary.txt` and `outer.log`: the tripwire's line, the fetch, the dataset, the failed process and the stop, and the
  same with the runner's timestamps and the traceback.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model, memory and disk.
- `logs/`: the tripwire, the install, the dataset and `capture_R0`.
- `registration.json`: the launcher's record, not a box file.

## What is not here

`SHA256SUMS` lists all 22 files of the box's directory as it was fetched, and `registration.json`. The 15 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line.
- `logs/fetch_qwen3.log`, which carries carriage returns from the download's progress output.
- `data/ds_alpaca.json`, the dataset, at the registered sha256.
- the run's three marker files (`TC1_EXIT_CODE` reads 32; there is no success marker), and the shared driver's
  `ds_manifest.json`, which lists datasets this lane does not read.
- the eight staged copies of committed code. Each is the named file at the launch commit and at `303be915`, and
  `tests/test_receipt_sums.py` checks the second.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
