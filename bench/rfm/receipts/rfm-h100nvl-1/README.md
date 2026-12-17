# `rfm-h100nvl-1`: lane RFM on an H100 NVL (Amendment 2), P1 to P3 HELD, P4 REPORTED

One rented H100 NVL (Hopper, sm_90; 95,830 MiB, driver 570.133.07, a PCIe link of at most gen 5 x16) on an AMD Ryzen
9 9900X host with 24 logical CPUs visible and 129,430,524 kB of memory (`forensics.txt`, `logs/tripwire.log`, the
process logs). The run is RFM's reading on another GPU architecture ([`RFM-PREREG.md`](../../RFM-PREREG.md),
[Amendment 1](../../RFM-PREREG-AMENDMENT-1.md), [Amendment 2](../../RFM-PREREG-AMENDMENT-2.md), #2199), on
2026-12-16.

- **Registered first.** Amendment 2 was pushed on the protected branch `registration/rfm-a2` at 16:03:54Z (GitHub's
  record of the branch). The runner's log starts at 16:06:07Z (`outer.log`).
- **Code:** experts4bit-qlora 0.58.1 at `acbd3ff5f8808079817f5868c14e7880e0a20ef9`, torch 2.8.0+cu128, transformers
  5.18.0, bitsandbytes 0.50.2; grouped-nf4-gemm not installed. Every receipt records these in its `versions` block,
  and the box's tripwire refused any other commit or pin before the model was fetched. `acbd3ff5` is box 1's
  `a6b14f49` plus Amendment 2, so its package tree and its `bench/rfm/` kit are box 1's, byte for byte.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/rfm/RFM-PREREG.md` as `merged` on `main` (#2202 merged it as `b765fe43` before this launch) and box 1's
  package tree; `scripts/check_premerge_receipts.py` finds both on `main`. It does not name Amendment 2, which was
  only on its branch; this pull request brings that file to `main` byte-identical to `acbd3ff5`'s.
- **Model:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, NF4 experts resident on the
  card, every other weight in bf16.
- **Reading:** P1, P2 and P3 HELD, P4 REPORTED, no VOID (`rfm_verdict.json`). The numbers are in
  [`../../RESULTS-rfm-boxes-2-4.md`](../../RESULTS-rfm-boxes-2-4.md).
- **Cost:** USD 0.652 actual, against Amendment 2's worst case of USD 8.60 and the owner line on #2199 (at most 3.50
  USD/h). The launcher's receipt, its teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the four process receipts (`rfm-proc/1`), `route_{R,C}_{1,2}.json`. Each holds, per pass and layer,
  the router's top-8 sets and the sha256 of its bf16 logits. `route_R_1.json` also holds R1's margins per decision.
- `rfm_verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: one line per finished process, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model, memory and disk.
- `logs/`: the tripwire, the install, the dataset, the four processes and the reducer.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/rfm/rfm_reduce.py <a copy of this directory>` reads `receipts/` and writes `rfm_verdict.json`. On these
files it writes the committed file byte for byte. The reducer has no output option, so run it on a copy: it writes
into the directory it reads.

## What is not here

`SHA256SUMS` lists all 32 files of the box's directory as it was fetched, and `registration.json`. The 16 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. Every receipt records the versions above;
  `versions.txt` also reads triton 3.4.0.
- `logs/fetch_qwen3.log`, which carries carriage returns from the download's progress output.
- `data/ds_alpaca.json`, the dataset the fixture is cut from. `bench/tp4/tp4_alpaca.py` builds it from a public
  dataset at a pinned revision, and its sha256 is the registered one.
- the run's four marker files, and the shared driver's `ds_manifest.json`, which lists datasets this lane does not
  read.
- the eight staged copies of committed code. Each is the named file at the launch commit and at `b765fe43`, and
  `tests/test_receipt_sums.py` checks that.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
