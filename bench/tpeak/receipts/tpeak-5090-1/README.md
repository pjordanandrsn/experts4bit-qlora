# `tpeak-5090-1`: lane TPEAK's box, P0 FALSIFIED (`fd8`, `f32a8`), P1 to P6 HELD, R1 KEEP, R2 NO CHANGE

One rented RTX 5090 (32,607 MiB, driver 610.57.04, PCIe gen 5 x16) on an AMD EPYC 9755 host with 48 logical CPUs visible and
113,302,932 kB of memory (`forensics.txt`, the arm logs). The run is TPEAK's census
([`TPEAK-PREREG.md`](../../TPEAK-PREREG.md), #2213) on 2026-12-16.

- **Registered first.** The registration (`05f51740`) and the kit (`09f915c8`) were pushed on the branch
  `registration/tpeak` before the box started. The launcher checked the branch at 18:08:00Z (`registration.json`); the
  runner's log starts at 18:11:57Z (`outer.log`). #2219 merged the branch as `54b9c1d447ae`.
- **Code:** experts4bit-qlora 0.58.1 at `09f915c84b0e4582f3c2b11cd4679bae75e681cb`, grouped-nf4-gemm 0.51.0 at
  `b4c44dbf2a4847ab64850830263bc6c26242347c` (the pin) and, for `pre8` and `pre32`, at
  `f0f78573e8a8fee5ee3dcced55f00af9b65c24ac` beside it; torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2. Every
  receipt records these (`code`, `versions`), with the git blob of the `nf4_qlora.py` it imported, and the box's two
  tripwires refused any other build before the model was fetched (`logs/tripwire_post.log`, `logs/tripwire_pre.log`).
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/tpeak/TPEAK-PREREG.md` as `pushed` on `refs/heads/registration/tpeak` and the package tree of `09f915c8`;
  `scripts/check_premerge_receipts.py` finds both on `main` once #2219 merged.
- **Model:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, NF4 experts resident, every other
  weight in bf16.
- **Reading:** P0 FALSIFIED (`fd8` and `f32a8` over their bars, `fd32` under it), P1 to P6 HELD, R1 KEEP, R2 NO CHANGE, no
  VOID (`tpeak_verdict.json`). The numbers are in [`../../RESULTS-tpeak.md`](../../RESULTS-tpeak.md).
- **Cost:** USD 0.975 actual, against the registered worst case of USD 3.60 and the owner line on #2213. The launcher's
  receipt, its teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the nine arm receipts (`tpeak-arm/1`), one per process, `fd8.json` to `ref8.json`. Each holds every
  bracket's allocator peaks (allocated, requested, reserved) and, where the history held it, its trace peak and the delta
  classes live there (`rows`); the top 20 groups live at the window's highest brackets and each kind's highest (`targets`);
  every grouped-nf4-gemm delta call (`calls`); the static census after setup and after training; the recipe's estimate for
  the arm's setup; the losses; the facts the validity checks read.
- `tpeak_verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: one line per finished step and process, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model, memory and disk.
- `logs/`: the install, the two tripwires, the dataset, the packing, the nine arms and the reducer.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/tpeak/tpeak_reduce.py <a copy of this directory>` reads `receipts/` and writes `tpeak_verdict.json`. On these
files it writes the committed file byte for byte, and prints the line `logs/reduce.log` holds. The reducer has no output
option, so run it on a copy: it writes into the directory it reads.

## What is not here

`SHA256SUMS` lists all 48 files of the box's directory as it was fetched, and `registration.json`. The 19 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. Every receipt records the versions above;
  `versions.txt` also reads triton 3.4.0 and accelerate 1.16.0.
- `logs/fetch_qwen3.log`, which carries carriage returns from the download's progress output.
- `data/ds_alpaca.json`, the dataset the fixture is cut from. `bench/tp4/tp4_alpaca.py` builds it from a public dataset at
  a pinned revision, and its sha256 is the registered one.
- `tokens.json`, the packed rows every arm read. `tpeak_census.py prepare` built it on the box from `data/ds_alpaca.json`
  with the model's tokenizer; every receipt records its sha256, `14a2c4d1c7d552e6d552d24e7cbf606503f3c237e8c57240237286304841dcd2`.
- the run's four marker files, and the shared driver's `ds_manifest.json`, which lists datasets this lane does not read.
- the two files of bytecode the box's Python wrote, `__pycache__/`.
- the eight staged copies of committed code. Each is the named file at the launch commit and at `54b9c1d447ae`, and
  `tests/test_receipt_sums.py` checks that.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
