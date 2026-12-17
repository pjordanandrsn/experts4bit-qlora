# `escale-5090-2`: lane ESCALE's re-ask under Amendment 1, P0 FALSIFIED, everything else UNTESTED

One rented RTX 5090 (32,607 MiB, driver 610.57.04, a 400 W power cap, 3,090 MHz maximum clock) on an AMD EPYC 9655 host with
113,303,352 kB of memory (`forensics.txt`). The run is ESCALE's re-ask under
[Amendment 1](../../ESCALE-PREREG-AMENDMENT-1.md) (#2226) on 2026-12-17, 01:17:11Z to 01:32:21Z, 910 s.

- **Registered first.** Amendment 1 (`53993ea6`) was pushed alone on `registration/escale` before its kit change
  (`5d84c330`) and before the box started; the launcher checked the branch at 01:17:11Z (`registration.json`).
- **Code:** experts4bit-qlora 0.58.1 at `5d84c33028f1e3adc0a68ddfc21ef45f608ec268`, grouped-nf4-gemm 0.51.0 at
  `b4c44dbf2a4847ab64850830263bc6c26242347c`; torch 2.8.0+cu128, triton 3.4.0, bitsandbytes 0.50.2 (`logs/tripwire.log`).
- **Reading:** P0 **FALSIFIED**: the served builder at E = 128 read 6.688 µs at 128 rows (bar 7.4-11.2) and 11.393 at
  256 (bar 15.5-23.3), faster than both. P1-P4, D1 and D2 are UNTESTED; D3 REPORT_GUARD; no identity failure, no fault
  (`escale_verdict.json`). As Amendment 1 says, ESCALE's read stops here. The numbers are in
  [`../../RESULTS-escale.md`](../../RESULTS-escale.md).
- **Cost:** USD 0.182 actual, against the registered worst case of USD 2.08 and the owner line on #2226. The launcher's
  receipt, its teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the twelve process receipts: `tables_{fixed,uniform}_{128,256,512,4096,16384}.json` (the builder arms per
  cell: identity against the host reference, compile record, the profiler's per-kernel records, graph times per rep) and
  `gemm_{qwen36,qwen3}.json` (K25's four arms per cell: tables, outputs compared with F's, replay times per rep).
- `escale_verdict.json`: the reducer's output, written on the box.
- `escale_run.sh`, `escale_measure.py`, `escale_reduce.py`: the kit the box ran, as staged (the files of `bench/escale/` at
  `5d84c330`, byte for byte the files at `bench/escale/` in this tree).
- `summary.txt` and `outer.log`: one line per finished step and process, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory, driver, power cap and clock; the CPU model, memory and disk.
- `logs/`: the constraint line, the install, the tripwire, the twelve processes and the reducer.
- `registration.json`: the launcher's record of the registration the box read and the package tree it installed, not a
  box file. `scripts/check_premerge_receipts.py` finds both on `main` once this pull request merges.

## Checking the verdict

`python bench/escale/escale_reduce.py <a copy of this directory>` reads `receipts/` and writes `escale_verdict.json`: on
these files it writes the committed file byte for byte, and prints the line `logs/reduce.log` holds. It writes into the
directory it reads, so run it on a copy.

## What is not here

`SHA256SUMS` lists all 46 files of the box's directory as it was fetched, and `registration.json`. The 11 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home directory,
  which the public tree does not take on a new line. The tripwire line records the versions that matter (torch
  2.8.0+cu128, triton 3.4.0, grouped-nf4-gemm 0.51.0, experts4bit-qlora 0.58.1).
- the run's four marker files.
- the six files `tc1_drive.sh` always stages and this lane does not run: each is the named file at `a01992fbf724`, on
  `main`, and `tests/test_receipt_sums.py` checks that.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an address, an endpoint or the GPU's
  UUID.
