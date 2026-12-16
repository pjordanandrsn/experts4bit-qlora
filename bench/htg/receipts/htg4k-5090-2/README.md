# `htg4k-5090-2`: lane HTG at 4,096 tokens on an RTX 5090, on the CPU fix (Amendment 9), P1 to P4 HELD, P5 VOID

One rented RTX 5090 (Blackwell, sm_120; 32,607 MiB, driver 580.82.09, a PCIe link of at most gen 4 x16), with the CPU
model, memory and disk in `forensics.txt`. The run is [Amendment 9](../../HTG-PREREG-AMENDMENT-9.md)'s reading of
[Amendment 5](../../HTG-PREREG-AMENDMENT-5.md)'s fixture on Blackwell, on the code that holds #2207's fix
([`HTG-PREREG.md`](../../HTG-PREREG.md), [Amendment 1](../../HTG-PREREG-AMENDMENT-1.md), #2191), on 2026-12-16.

- **Registered first.** Amendment 9 was pushed on the protected branch `registration/htg-a9` at 16:20:46Z (GitHub's
  record of the branch). The runner's log starts at 16:24:54Z (`outer.log`).
- **Another machine than `htg4k-5090-1`'s,** as Amendment 9 asks: the launcher's receipt records that this launch
  excluded that box's machine, which was still running.
- **Code:** experts4bit-qlora 0.58.1 at `907c75b473e15c341e6f596c6478f6eaed55a2fb` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0. Every receipt records these in
  its `versions` block. `907c75b4` is Amendment 9 on Amendment 8's commit. Its package tree, `95f594cf`, is `main`'s
  from #2207's merge (`5e3ed7eb`) on, and its `bench/htg/` kit is byte-identical to `main`'s at #2212's merge
  (`225170bf`).
- **Fixture:** 32 sequences of 128 random token ids, seed 1689 (4,096 tokens), from the staged
  `bench/htg/fixture-4k/htg_fixture.env`. Every receipt records it.
- **Model:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, bf16 compute, its NF4 arena
  baked on the box (`outer.log`, `logs/bake.log`).
- **Registration record:** `registration.json` is the launcher's record of what the box installed. It names
  `bench/htg/HTG-PREREG.md` as `merged` and the package tree above; `scripts/check_premerge_receipts.py` finds both on
  `main`. It does not name Amendment 9, which was only on its branch; this pull request brings that file to `main`
  byte-identical to `907c75b4`'s.
- **Reading:** P1 to P4 HELD, P5 VOID (`htg_verdict.json`, written on the box). All four M4 processes ran out of the
  card's memory (`logs/step_*.log`), as Amendment 9 allowed for: arm R in its warm-up step, arm T after it, with 26.59
  and 26.45 GiB allocated by PyTorch at the failure. The numbers are in
  [`../../RESULTS-htg-4k.md`](../../RESULTS-htg-4k.md).
- **Exit code:** the box ran its reducer and then exited 11 (`HTG done: 4 of 8 measurement receipts`; Amendment 1
  lists 11 as an incomplete run). The driver does not register 11, so it passed 26 to the launcher, which records the run
  as HARNESS_ERROR. That label is the exit code's, not the reading's.
- **Cost:** USD 1.315 actual, against Amendment 9's worst case of USD 4.10. The launcher's receipt, its teardown proof
  and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the six process receipts the box wrote (`htg-proc/1`). `capture_A.json` and `capture_B.json` record
  the captured inputs' hashes. `standalone_{A,B}_{R,T}.json` hold M1 to M3 for one placement and one arm. There is no
  `step_*.json`: no M4 process finished.
- `captures/`: the runner's own copies of the two capture receipts, and the `B` scale arm R found for each placement.
- `htg_verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: one line per process, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model, memory and disk.
- `logs/`: the tripwire, the install, the bake, the ten processes (the four M4 logs end in the out-of-memory error) and
  the reducer.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/htg/htg_reduce.py <a copy of this directory>` reads `receipts/` and writes `htg_verdict.json`. On these
files it writes the committed file byte for byte. The reducer has no output option, so run it on a copy: it writes
into the directory it reads.

## What is not here

`SHA256SUMS` lists all 44 files of the box's directory as it was fetched, and `registration.json`. The 16 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. Every receipt records the four versions above;
  `versions.txt` also reads bitsandbytes 0.50.2, Amendment 1's pin, and triton 3.4.0.
- `logs/fetch_qwen3.log`, which carries carriage returns from the download's progress output.
- the run's three marker files (`TC1_EXIT_CODE.<nonce>` holds `11`; with no success marker), and the shared driver's
  `ds_manifest.json`: this lane reads no dataset.
- the ten staged copies of committed code, the fixture file among them. Each is the named file at the launch commit
  and at `225170bf` on `main`, and `tests/test_receipt_sums.py` checks the second.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
