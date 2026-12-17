# `tpeak-h100nvl-1`: TPEAK Amendment 1's Hopper box, P0 FALSIFIED (`fd8`, `fd32`, `f32a8`), P1 to P6 HELD, R1 KEEP, R2 NO CHANGE

One rented H100 NVL (Hopper, sm_90; 95,830 MiB, driver 595.91.07, PCIe gen 5 x16) on an AMD EPYC 9534 host with 224 logical
CPUs visible and 1,584,940,888 kB of memory (`forensics.txt`, the arm logs). The run is TPEAK's census under [Amendment 1](../../TPEAK-PREREG-AMENDMENT-1.md) to
[`TPEAK-PREREG.md`](../../TPEAK-PREREG.md) (#2213), on 2026-12-16.

- **Registered first.** Amendment 1 was pushed alone on the protected branch `registration/tpeak-a1` at `4c37f4e5` before
  the box started; `4c37f4e5` is the registration's launch commit `09f915c8` plus the amendment file. The launcher checked
  the registration at 22:04:30Z (`registration.json`); the runner's log starts at 22:05:53Z (`outer.log`).
- **Code:** experts4bit-qlora 0.58.1 at `4c37f4e5384439545c5087c6171350ccaa568fc2`, grouped-nf4-gemm 0.51.0 at
  `b4c44dbf2a4847ab64850830263bc6c26242347c` (the pin) and, for `pre8` and `pre32`, at
  `f0f78573e8a8fee5ee3dcced55f00af9b65c24ac` beside it; torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2. Every
  receipt records these (`code`, `versions`), with the git blob of the `nf4_qlora.py` it imported, and the box's two
  tripwires refused any other build before the model was fetched (`logs/tripwire_post.log`, `logs/tripwire_pre.log`).
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/tpeak/TPEAK-PREREG.md` as `merged` on `main` (#2219 had merged it as `54b9c1d447ae` before this launch) and the
  registration's package tree, which `4c37f4e5` shares; `scripts/check_premerge_receipts.py` finds both on `main`. It does
  not name Amendment 1, which was only on its branch; this pull request brings that file to `main` byte-identical to
  `4c37f4e5`'s.
- **Model:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, NF4 experts resident, every other
  weight in bf16.
- **Reading:** P0 FALSIFIED (`fd8`, `fd32` and `f32a8` over their bars), P1 to P6 HELD, R1 KEEP, R2 NO CHANGE, no
  VOID (`tpeak_verdict.json`). The numbers are in [`../../RESULTS-tpeak-a1.md`](../../RESULTS-tpeak-a1.md).
- **Cost:** USD 1.612 actual, against Amendment 1's worst case of USD 8.60 and the owner line on #2213. The launcher's receipt, its teardown proof and its
  ledger row are only in the receipt store.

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
  with the model's tokenizer. Every receipt's `tokens_sha256`,
  `14a2c4d1c7d552e6d552d24e7cbf606503f3c237e8c57240237286304841dcd2`, is the sha256 of its train and eval rows as compact
  JSON (`tpeak_census.tokens_sha`), not of the file's bytes, which are at their own sha256 in `STORE-ONLY.sha256`.
- the run's four marker files, and the shared driver's `ds_manifest.json`, which lists datasets this lane does not read.
- the two files of bytecode the box's Python wrote, `__pycache__/`.
- the eight staged copies of committed code. Each is the named file at the launch commit (`4c37f4e5`) and at
  `54b9c1d447ae`, the squash merge of #2219, and `tests/test_receipt_sums.py` checks that.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
