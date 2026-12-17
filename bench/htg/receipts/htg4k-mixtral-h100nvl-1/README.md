# `htg4k-mixtral-h100nvl-1`: Amendment 7's Mixtral box at 4,096 tokens, stopped in the model download by a kit fault; no measurement

One rented H100 NVL (Hopper, sm_90; 95,830 MiB, driver 570.133.07, a PCIe link of at most gen 5 x16), with the CPU
model, memory and disk in `forensics.txt`. The run is [Amendment 7](../../HTG-PREREG-AMENDMENT-7.md)'s box
([Amendment 7](../../HTG-PREREG-AMENDMENT-7.md)'s family `mixtral` at Amendment 5's 4,096-token fixture;
[`HTG-PREREG.md`](../../HTG-PREREG.md), #2191), on 2026-12-16. It wrote no receipt.

- **Registered first.** Amendment 7 was pushed alone on the protected branch `registration/htg-a7` at 16:05:35Z, and its
  kit at 17:04:49Z (GitHub's record of the branch). The runner's log starts at 17:42:38Z (`outer.log`).
- **Code:** experts4bit-qlora 0.58.1 at `d7e68dce81b4600b72bee37e7ea94f0d346f0564` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0: the tripwire's line in
  `summary.txt`. The tripwire passed, so the installed commits were the launch's and the pins were the registered ones.
  `d7e68dce` is the head of the protected branch `registration/htg-a7` when the box started: Amendment 7 (`b3635dda`),
  `main` merged in at `3c0fd24c` (#2204, #2209, #2212, #2210), then Amendment 7's kit. Its `bench/htg/` kit differs from
  the one this pull request brings to `main` only in `htg_run.sh`'s model download, which Amendment 13 changed after
  this box ran; the merge brings this commit into `main`'s history.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/htg/HTG-PREREG.md` as `merged`, the launch commit and its package tree, `95f594cf`;
  `scripts/check_premerge_receipts.py` finds both on `main`.

## What happened

- **Before the download, everything passed:** the staged family file (`family.vars`, an empty `logs/family.log`), the
  install and the tripwire (`summary.txt`, `outer.log`).
- **The model download stopped.** With 14 of the 26 files of `mistralai/Mixtral-8x7B-Instruct-v0.1` at
  `eba92302a2861cdc0098cc54bc9f17cb2c47eb61` fetched, huggingface_hub's download raised `TypeError: process() takes no
  keyword arguments` in httpx2's brotli decoder (`_decoders.py`, line 192; the traceback's tail is in `outer.log`). The
  box wrote `mixtral: FETCH FAILED` and exited 10 before the bake. The driver passed 26 to the launcher, which records
  the run as HARNESS_ERROR.
- **No receipt and no verdict.** `receipts/` was empty when it was fetched, and the reducer did not run. No prediction
  was measured on this box.
- **Cost:** USD 0.845 actual, against the amendment's worst case of USD 10.75. The launcher's receipt, its teardown
  proof and its ledger row are only in the receipt store.

## Why, and what it is not

The fault is the kit's ([Amendment 13](../../HTG-PREREG-AMENDMENT-13.md), "The cause, read in the installed sources").
httpx2 offers `br` whenever a brotli module imports, and decodes it with `Decompressor.process(data,
output_buffer_limit=...)`, which brotli takes only from 1.2.0; the image's conda Brotli is older. The model hub's CDN
answers some of the repository's JSON files with `br` and others not, so a box can fetch the same revision on the same
image without error. Amendment 13's kit installs `brotli>=1.2.0`, checks the decoder before the fetch and retries the
download.

- **Not a reading.** [Amendment 11](../../HTG-PREREG-AMENDMENT-11.md) took the failure as transient and named
  [`htg4k-mixtral-h100nvl-2`](../htg4k-mixtral-h100nvl-2/README.md) for the reading, before it started, with the rule
  that a second download failure stops the reading until the kit retries the download.

## What is here

The files the box left, byte-identical to the fetched copy:

- `summary.txt` and `outer.log`: the fixture and family lines, the tripwire's line and the failed fetch, and the same
  with the runner's timestamps and the traceback's tail.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model, memory and disk.
- `htg_family.env` (the staged family file, `bench/htg/family-mixtral/htg_family.env` at the launch commit) and
  `family.vars` (what the box script read from `htg_family.py`'s table for it).
- `logs/`: the tripwire, the install and the family reader (empty).
- `registration.json`: the launcher's record, not a box file.

## What is not here

`SHA256SUMS` lists all 25 files of the box's directory as it was fetched, and `registration.json`. The 17 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. It records the image's conda Brotli, httpx2 2.18.1 and
  huggingface_hub 2.7.0.
- `logs/fetch_mixtral.log`, the download's whole log with the full traceback, which carries carriage returns from the
  download's progress output.
- the run's three marker files (`TC1_EXIT_CODE` reads 10; there is no success marker), and the shared driver's
  `ds_manifest.json`, which lists datasets this lane does not read.
- the eleven staged copies of committed code, the fixture and placement files among them. Each is the named file at the
  launch commit, and `tests/test_receipt_sums.py` checks that.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
