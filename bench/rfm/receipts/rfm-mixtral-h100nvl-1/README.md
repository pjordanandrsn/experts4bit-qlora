# `rfm-mixtral-h100nvl-1`: lane RFM's Mixtral box on an H100 NVL (Amendment 7), P1 and P3 HELD, P2 UNTESTED, P4 REPORTED

One rented H100 NVL (Hopper, sm_90; 95,830 MiB, driver 595.91.07, a PCIe link of at most gen 5 x16) on an Intel Xeon
Gold 6548Y+ host with 128 logical CPUs visible and 527,823,060 kB of memory (`forensics.txt`, `logs/tripwire.log`, the
process logs). The run is RFM's reading of Mixtral-8x7B on another GPU architecture
([`RFM-PREREG.md`](../../RFM-PREREG.md), [Amendment 1](../../RFM-PREREG-AMENDMENT-1.md),
[Amendment 4](../../RFM-PREREG-AMENDMENT-4.md), [Amendment 7](../../RFM-PREREG-AMENDMENT-7.md), #2199), on 2026-12-16.

- **Registered first.** Amendment 7 was pushed on the protected branch `registration/rfm-a7` at 22:15:19Z (GitHub's
  record of the branch). The launcher checked the registration at 22:15:40Z, and the runner's log starts at 22:16:38Z
  (`outer.log`).
- **Code:** experts4bit-qlora 0.58.1 at `f5a917fa379955f2fe3298714e8893aca2d1f540`, torch 2.8.0+cu128, transformers
  5.18.0, bitsandbytes 0.50.2; grouped-nf4-gemm not installed. Every receipt records these in its `versions` block, and
  the box's tripwire refused any other commit or pin, or a router other than the family table's lines, before the model
  was fetched. `f5a917fa` is Amendment 6's `9c00a5c5` plus Amendment 7, so its package tree and its `bench/rfm/` kit are
  Amendment 4's, byte for byte, the kit #2223 merged as `a01992fb`. The fetch alone installed brotli 1.2.1 to decode the
  model hub's responses (`logs/fetch_deps.log`), as Amendment 4 registers.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/rfm/RFM-PREREG.md` as `merged` on `main` (#2202 merged it as `b765fe43` before this launch) and the package
  tree `95f594cf` (`main`'s before #2220); `scripts/check_premerge_receipts.py` finds both on `main`. It does not name
  Amendment 7, which was only on its branch; this pull request brings that file to `main` byte-identical to
  `f5a917fa`'s.
- **Model:** `mistralai/Mixtral-8x7B-Instruct-v0.1` at revision `eba92302a2861cdc0098cc54bc9f17cb2c47eb61`, NF4 experts
  resident on the card, every other weight in bf16. The staged `rfm_family.env` names `mixtral`, and every receipt's
  `family` block records the family table's row: 32 layers, 8 experts, top-2, router `MixtralTopKRouter`.
- **Reading:** P1 and P3 HELD; P2 UNTESTED, 143 local flips under the floor of 200; P4 REPORTED, no VOID
  (`rfm_verdict.json`). The numbers are in [`../../RESULTS-rfm-families.md`](../../RESULTS-rfm-families.md).
- **Cost:** USD 0.963 actual, against Amendment 7's worst case of USD 9.00 and the owner line on #2199. The launcher's
  receipt, its teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the four process receipts (`rfm-proc/1`), `route_{R,C}_{1,2}.json`. Each holds, per pass and layer, the
  router's top-2 sets and the sha256 of its bf16 logits, and records the `family` it loaded and its CUDA memory peak.
  `route_R_1.json` also holds R1's margins per decision (`l8_hex` and `l9_hex` hold l(2) and l(3)).
- `rfm_verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: one line per finished process, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model, memory and disk.
- `logs/`: the tripwire, the install, the family parse (`family.log`, empty), the fetch decoder check, the dataset, the
  four processes and the reducer.
- `rfm_family.env`: the staged family file, `bench/rfm/family-mixtral/rfm_family.env` byte for byte, which the reducer
  reads (Amendment 4: a results commit carries it); `family.vars`: the runner's parse of it.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/rfm/rfm_reduce.py <a copy of this directory>` reads `receipts/` and the staged `rfm_family.env` and writes
`rfm_verdict.json`. On these files it writes the committed file byte for byte. The reducer has no output option, so run
it on a copy: it writes into the directory it reads.

## What is not here

`SHA256SUMS` lists all 38 files of the box's directory as it was fetched, and `registration.json`. The 18 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. Every receipt records the versions above.
- `logs/fetch_mixtral.log`, which carries carriage returns from the download's progress output.
- `data/ds_alpaca.json`, the dataset the fixture is cut from. `bench/tp4/tp4_alpaca.py` builds it from a public dataset
  at a pinned revision, and its sha256 is the registered one.
- the run's four marker files, and the shared driver's `ds_manifest.json`, which lists datasets this lane does not read.
- `__pycache__/rfm_family.cpython-311.pyc`, Python's bytecode cache of the staged `rfm_family.py`, written on the box: a
  binary.
- the nine staged copies of committed code. Each is the named file at the launch commit and at `a01992fb`, and
  `tests/test_receipt_sums.py` checks that.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
