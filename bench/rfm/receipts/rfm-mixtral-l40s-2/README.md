# `rfm-mixtral-l40s-2`: lane RFM's Mixtral box at 4,096 tokens on an L40S (Amendment 5), P2 and P3 HELD, P1 and P4 REPORTED

One rented L40S (Ada, sm_89; 46,068 MiB, driver 595.99.02, a PCIe link of at most gen 4 x16) on an Intel Xeon w9-3595X
host with 120 logical CPUs visible and 527,617,248 kB of memory (`forensics.txt`, `logs/tripwire.log`, the process
logs). The run is the one re-ask of Mixtral-8x7B's P2, at a 4,096-token fixture ([`RFM-PREREG.md`](../../RFM-PREREG.md),
[Amendment 1](../../RFM-PREREG-AMENDMENT-1.md), [Amendment 4](../../RFM-PREREG-AMENDMENT-4.md),
[Amendment 5](../../RFM-PREREG-AMENDMENT-5.md), #2199), on 2026-12-16.

- **Registered first.** Amendment 5 was pushed on the protected branch `registration/rfm-a5` at 21:21:53Z, and the kit
  change it names (the staged fixture file and the reducer's reading of it) at 22:25:31Z as `bf64694d` (GitHub's record
  of the branch). The launcher checked the registration at 22:26:29Z, and the runner's log starts at 22:29:07Z
  (`outer.log`).
- **Code:** experts4bit-qlora 0.58.1 at `bf64694d8564df9d2311191468f50f52746b00a2`, torch 2.8.0+cu128, transformers
  5.18.0, bitsandbytes 0.50.2; grouped-nf4-gemm not installed. Every receipt records these in its `versions` block, and
  the box's tripwire refused any other commit or pin, or a router other than the family table's lines, before the model
  was fetched. `bf64694d` is Amendment 4's `6d3867e1` plus Amendment 5 and its kit change, the kit #2231 merged as
  `95748d1c`; its package tree is Amendment 4's. The fetch alone installed brotli 1.2.1 to decode the model hub's
  responses (`logs/fetch_deps.log`), as Amendment 4 registers.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/rfm/RFM-PREREG.md` as `merged` on `main` (#2202 merged it as `b765fe43` before this launch) and the package
  tree `95f594cf` (`main`'s before #2220); `scripts/check_premerge_receipts.py` finds both on `main`. It does not name
  Amendment 5, which #2231 merged as `95748d1c` after this box ran.
- **Model:** `mistralai/Mixtral-8x7B-Instruct-v0.1` at revision `eba92302a2861cdc0098cc54bc9f17cb2c47eb61`, NF4 experts
  resident on the card, every other weight in bf16. The staged `rfm_family.env` names `mixtral`, and every receipt's
  `family` block records the family table's row: 32 layers, 8 experts, top-2, router `MixtralTopKRouter`.
- **Fixture:** the staged `rfm_fixture.env` (`RFM_BATCH=16`) reads the first 4,096 token ids as 16 x 256, sha256
  `e8ac1e5c8463...` in all four receipts. Each receipt also records the hash of the first 2,048, `830ebf187d57...`,
  which is `rfm-mixtral-l40s-1`'s fixture.
- **Reading:** P2 and P3 HELD, P1 and P4 REPORTED, no VOID. The box's `rfm_verdict.json` writes P1 HELD, adds P1's
  licence line and scopes the licence to "2,048 tokens": its reducer predates #2234. By Amendment 5 P1 at 4,096 tokens
  is a description, not a verdict, so it is published as REPORTED. #2234, merged as `06c3b670`, makes the reducer on
  `main` write it so; the committed verdict file stays as the box wrote it, with P1 HELD. The numbers are in
  [`../../RESULTS-rfm-families.md`](../../RESULTS-rfm-families.md).
- **Cost:** USD 0.804 actual, against Amendment 5's worst case of USD 4.00 and the owner line on #2199. The launcher's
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
  reads (Amendment 4: a results commit carries it); `family.vars`: the runner's parse of it. `rfm_fixture.env`: the
  staged fixture file, `bench/rfm/fixture-4k/rfm_fixture.env` byte for byte, which the reducer also reads.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/rfm/rfm_reduce.py <a copy of this directory>` reads `receipts/` and the staged `rfm_family.env` and
`rfm_fixture.env` and writes `rfm_verdict.json`. On these files the reducer the box ran, `bench/rfm/rfm_reduce.py` at
`95748d1c`, writes the committed file byte for byte. The reducer on `main` since #2234 (`06c3b670`) writes the same file
but for P1, which it writes REPORTED, and the licence lines that follow from it. The reducer has no output option, so
run it on a copy: it writes into the directory it reads.

## What is not here

`SHA256SUMS` lists all 39 files of the box's directory as it was fetched, and `registration.json`. The 18 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. Every receipt records the versions above.
- `logs/fetch_mixtral.log`, which carries carriage returns from the download's progress output.
- `data/ds_alpaca.json`, the dataset the fixture is cut from. `bench/tp4/tp4_alpaca.py` builds it from a public dataset
  at a pinned revision, and its sha256 is the registered one.
- the run's four marker files, and the shared driver's `ds_manifest.json`, which lists datasets this lane does not read.
- `__pycache__/rfm_family.cpython-311.pyc`, Python's bytecode cache of the staged `rfm_family.py`, written on the box: a
  binary.
- the nine staged copies of committed code. Each is the named file at the launch commit and at `95748d1c`, and
  `tests/test_receipt_sums.py` checks that.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
