# RLG Amendment 1 (2026-12-16): the deterministic mode is enabled before anything imports bitsandbytes, and the model download is hardened

Amends `bench/rlg/RLG-PREREG.md` (#2211), written before the run it affects (rlg-5090-2). It changes the kit's start-up
order and hardens its model download. Nothing the registration measures moves: no arm, statistic, rule, bar, fixture, pin or
box condition.

## What happened

Box rlg-5090-1 (one RTX 5090, launched from the registration's head b73ead40) passed the tripwire, fetched the model and the
dataset (its sha256 matched), and stopped in its first process. `capture_R0` exited 1 in `rlg_measure.py`'s `_load` ->
`_environment` -> `enable_training_determinism()`:

> E4B_TRAIN_DETERMINISTIC=1 must be enabled before any CUDA work: CUDA is already initialized, ...

No measurement exists. The box cost 1.241 USD. The fault is the kit's, not the host's, so it is not one of the two strikes
(RLG-PREREG.md, "The box"); the registration's stop rules make a re-run wait for this amendment.

## The cause

`_load` imported transformers and experts4bit_qlora before it called `_environment`. On a CUDA host every import of
experts4bit_qlora initialises CUDA:

1. `experts4bit_qlora/_vendor/experts.py` line 14 imports `bitsandbytes.functional` at module level;
2. `bitsandbytes/functional.py` line 18 imports `.cextension`, whose line 393 runs `lib = get_native_library()` at import
   (bitsandbytes 0.50.2, the box's pin);
3. that reads each device's capability (`get_cuda_specs()` -> `torch.cuda.get_device_capability()`), which runs
   `torch.cuda._lazy_init()`.

Calling `_environment` first would not have been enough: importing `experts4bit_qlora.engines.train_determinism` runs the
package's `__init__` first, so `enable_training_determinism()` finds CUDA initialised for every caller that reaches it through
the package. That is a package bug, #2218, and the trainer's `E4B_TRAIN_DETERMINISTIC=1` has it too. On a CPU,
`torch.cuda.is_initialized()` stays False, so neither Stage 0 nor the box rehearsal could see it. The rehearsal's harness also
imports the package before the script runs.

## The fix (kit only)

- `_load` calls `_environment` before it imports anything.
- `_environment` takes `train_determinism.py` from the installed package's directory, without importing the package. It
  loads the file under its own module name, `experts4bit_qlora.engines.train_determinism`, into `sys.modules`, and calls that
  module's own `enable_training_determinism()`. The module imports only contextlib, os and torch. Nothing has imported
  bitsandbytes yet, so CUDA is not initialised and the package's check passes on its merits. The package's later imports
  find that module in `sys.modules` and reuse it, with its `STATE`. `_load` refuses unless the package's
  `train_determinism` is that module and is enabled.
- Each receipt's `env` records `bitsandbytes_imported_at_enable` and `cuda_initialized_at_enable`; both read false on a
  correct start. They are recorded, not new binding checks: the package's own refusal is the check.
- The deterministic mode is the registered one (RLG-PREREG.md, "Held fixed in every arm"): the same function, the same
  checks, the same deterministic gather, the same deterministic algorithms around each backward.

`tests/test_rlg_startup_order.py` runs the start-up in a fresh interpreter. A `sys.meta_path` hook makes the import of
bitsandbytes set `torch.cuda.is_initialized()` to True, as a CUDA host does. The test checks three things:

1. Importing the package before enabling the mode refuses with the box's message.
2. The fixed `_environment` enables the mode before the package import, and the package reuses that module.
3. `_load` itself gets past the mode and fails only at the missing snapshot.

Against the registration's `rlg_measure.py`, cases 2 and 3 fail with the box's message.

## The pre-flight on a GPU

rlgp-x-1 was a shake rental, not a reading. It ran on one RTX 5090 (driver 610.57.04) on 2026-12-16 for about 56 minutes,
at about 0.54 USD (budget line on #2211). It had the box's pins: torch 2.8.0+cu128 (the image's), transformers 5.18.0,
bitsandbytes 0.50.2, experts4bit-qlora at d6f984bb (this amendment's kit) and grouped-nf4-gemm at 30adb1bf.

The model was a tiny stand-in, built on the box:
- the pinned revision's config, with the widths reduced: hidden 128, the experts' intermediate 64, two query heads and one
  KV head of 64;
- the real checkpoint's 18,867 tensor names (48 layers, 128 experts, top-8) and the real tokenizer;
- random weights.

The fixture was the real one (`ds_alpaca.json`, sha256 matched).

Every main process of the registration ran in `rlg_run.sh`'s order and environment and exited 0. That covers R0's capture;
R, C and F under Variant A in two draws; R, C and F under Variant B; and FS. The reducer's `--next` read P1 HELD on those
receipts, so every one of them bound. Each fetched receipt records `bitsandbytes_imported_at_enable` and
`cuda_initialized_at_enable` as false on CUDA. Arm C's swaps also ran, and exited 0 after 17 minutes for 48 steps. Arm F's
swaps were still running when the guard ended the box.

The stand-in's numbers say nothing about Qwen3-30B-A3B.

## The model download

`rlg_run.sh`'s model download is hardened between markers, as HTG Amendment 13 (#2191) did for its own kit, and nothing
else in the script changes:
- the box installs `brotli>=1.2.0`;
- it checks that httpx2 decodes a br body (the versions go to `summary.txt`);
- it fetches with up to 3 attempts, 30 s apart, under the existing 3,600 s alarm.

A failed check, or three failed attempts, ends the box with 10, the fetch's code. The block also holds the script's existing
`pip freeze > versions.txt`, unchanged and placed after the install, so `versions.txt` lists the brotli the fetch used.

The check was run against the real libraries before this text was frozen. With what pip resolves today (brotli 1.2.1,
httpx2 2.18.1, huggingface_hub 2.7.0, which requires httpx2) it prints its line. With brotli 1.1.0 it fails with
`TypeError: process() takes no keyword arguments`, the HTG boxes' error.

The reason: huggingface_hub 2.x downloads through httpx2, which decodes br with
`Decompressor.process(data, output_buffer_limit=...)`. Only brotli 1.2.0 and later accept that argument, the image's conda
Brotli is older, and the CDN sends some JSON files br-encoded. Two HTG boxes died in `snapshot_download` with "process() takes
no keyword arguments". rlg-5090-1's fetch passed because its JSON came back gzip-encoded, which was luck.
`tests/test_rlg_measure_smoke.py` rehearses the check, an old Brotli and a retried fetch.

## The next box

rlg-5090-2, from the launch commit that holds this amendment, under the registration's own conditions (RLG-PREREG.md, "The
box"). Nothing else changes.

If the package fix (#2220) is on the launch commit, the package's own check would also pass on the box: the box starts
with `CUBLAS_WORKSPACE_CONFIG` in its environment. The kit's order does not depend on it, and its start-up test passes on
both versions of the package.
