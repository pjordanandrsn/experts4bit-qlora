# `rlg-l40s-2`: lane RLG on Ada, P1 and P2 HELD, P3, P4 and P6 REPORTED, P5 UNTESTED

One rented L40S (Ada, sm_89; 46,068 MiB, driver 610.57.04, a PCIe link of at most gen 4 x16) on an Intel Xeon Gold 6430
host with 128 logical CPUs visible and 527,938,628 kB of memory (`forensics.txt`, the process logs). The run is
[Amendment 3](../../RLG-PREREG-AMENDMENT-3.md)'s box: exactly [Amendment 2](../../RLG-PREREG-AMENDMENT-2.md)'s Ada box,
rented again after [`rlg-l40s-1`](../rlg-l40s-1/README.md) was refused at the launcher's pre-flight
([`RLG-PREREG.md`](../../RLG-PREREG.md), [Amendment 1](../../RLG-PREREG-AMENDMENT-1.md), #2211), on 2026-12-16. It
is the L40S reading's second strike, and it finished with its eleven receipts.

- **Code:** experts4bit-qlora 0.58.1 at `fef36f1dec2629067c4309e5471d2556441d19db` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2. Every
  receipt records these in its `versions` block, and the box's tripwire refused any other commit or pin before the
  model was fetched.
- **Registered first.** `fef36f1d` is the head of the protected branch `registration/rlg-a3`, created at 21:46:02Z
  with that commit (GitHub's record of the branch): Amendment 2's `b3ca0f93` plus Amendment 3's text, and no other
  file. The runner's log starts at 21:47:42Z (`outer.log`). The package tree, `95f594cf`, is `rlg-5090-2`'s, and every
  receipt records `bitsandbytes_imported_at_enable` and `cuda_initialized_at_enable` as false.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/rlg/RLG-PREREG.md` as `merged` on `main`, the launch commit and its package tree;
  `scripts/check_premerge_receipts.py` finds both on `main`. It does not name Amendments 2 and 3, whose text this pull
  request brings to `main`.
- **Model and fixture:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, NF4 experts
  resident on the card at blocksize 64, every other weight in bf16, bf16 expert adapters; the adapters' and the token
  ids' sha256 are `rlg-5090-2`'s. The lock is this box's own R0 capture.
- **Reading:** P1 and P2 HELD; P3, P4 and P6 REPORTED; P5 UNTESTED (the swaps run only after a P1 failure). No receipt
  was refused by a binding check (`rlg_verdict.json`, `run_void` is empty). The numbers are in
  [`../../RESULTS-rlg.md`](../../RESULTS-rlg.md).
- **Cost:** USD 0.31 actual, against Amendment 3's worst case of USD 3.60. The launcher's receipt, its teardown proof
  and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the eleven process receipts (`rlg-proc/1`): `capture_R0.json`, `step_{R,C,F}_A_{1,2}.json`,
  `step_{R,C,F}_B_1.json` and `step_FS_A_1.json`, with the fields `rlg-5090-2`'s README describes.
- `rlg_verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: one line per finished process, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model, memory and disk.
- `logs/`: the tripwire, the install, the fetch decoder check (`fetch_deps.log`), the dataset, the eleven processes,
  the reducer's `--next` call (its stderr, empty) and the reducer.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/rlg/rlg_reduce.py <a copy of this directory>` reads `receipts/` and writes `rlg_verdict.json`. On these
files it writes the committed file byte for byte (sha256 `b5246807a4961008117324a7d78a3a328b8d07649fa2f33e71ee2aa0bd73b7c3`),
and its stdout equals `logs/reduce.log`. The reducer has no output option, so run it on a copy: it writes into the
directory it reads. It writes in text mode, so on Windows the copy has CRLF line endings; on Linux the bytes match.

## What is not here

`SHA256SUMS` lists all 48 files of the box's directory as it was fetched, and `registration.json`. The 16 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line.
- `logs/fetch_qwen3.log`, which carries carriage returns from the download's progress output.
- `data/ds_alpaca.json`, the dataset, at the registered sha256.
- the run's four marker files, and the shared driver's `ds_manifest.json`, which lists datasets this lane does not
  read.
- the eight staged copies of committed code. Each is the named file at the launch commit and at `main`'s `0ed5aec8`,
  and `tests/test_receipt_sums.py` checks the second.

The lock and the saved tensors were never in the fetched directory: the runner kept them outside it and removed them at
its exit. Their sha256 are in the receipts (`lock_file`, `saved`).

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
