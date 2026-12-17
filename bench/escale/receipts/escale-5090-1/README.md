# `escale-5090-1`: lane ESCALE's first box, P0 VOID (a kit fault), everything else UNTESTED

One rented RTX 5090 (32,607 MiB, driver 615.71.09, a 575 W power cap, 3,090 MHz maximum clock) on an AMD EPYC 7713 host with
527,971,880 kB of memory (`forensics.txt`). The run is ESCALE's microbenchmark ([`ESCALE-PREREG.md`](../../ESCALE-PREREG.md),
#2226) on 2026-12-17, 00:40:46Z to 01:00:54Z, 1,209 s.

- **Registered first.** The registration (`fce532fd`) and the kit (`1368818a`) were pushed on `registration/escale` before
  the box started; the launcher checked the branch at 00:40:46Z (`registration.json`), and the runner's log starts at
  00:42:00Z (`outer.log`).
- **Code:** experts4bit-qlora 0.58.1 at `1368818ac10fc3a0d11319387a34c12977aa7f86`, grouped-nf4-gemm 0.51.0 at
  `b4c44dbf2a4847ab64850830263bc6c26242347c`; torch 2.8.0+cu128, triton 3.4.0, bitsandbytes 0.50.2. The tripwire refused any
  other build before any process ran (`logs/tripwire.log`).
- **Reading:** P0 **VOID**, so P1-P4, D1 and D2 are UNTESTED; D3 REPORT_GUARD; no identity failure, no fault
  (`escale_verdict.json`). The VOID is the kit's: torch.profiler delivered 19 of 20 records of the served kernel in every
  E = 128 cell after the process's first session, and this kit's measurement stored the kernel time as null unless all 20
  arrived. [Amendment 1](../../ESCALE-PREREG-AMENDMENT-1.md) names the cause and changes the read; this box is not
  re-graded under it. The numbers are in [`../../RESULTS-escale.md`](../../RESULTS-escale.md).
- **Cost:** USD 0.213 actual, against the registered worst case of USD 2.08 and the owner line on #2226. The launcher's
  receipt, its teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the twelve process receipts: `tables_{fixed,uniform}_{128,256,512,4096,16384}.json` (the builder arms per
  cell: identity against the host reference, compile record, the profiler's per-kernel records, graph times per rep) and
  `gemm_{qwen36,qwen3}.json` (K25's four arms per cell: tables, outputs compared with F's, replay times per rep).
- `escale_verdict.json`: the reducer's output, written on the box.
- `escale_run.sh`, `escale_measure.py`, `escale_reduce.py`: the kit the box ran, as staged (the files of `bench/escale/` at
  `1368818a`). `escale_measure.py` and `escale_reduce.py` differ from the files at `bench/escale/` in this tree by Amendment
  1's change, the kernel-time read, and by the rename of a loop variable that had shadowed the gate's reason in P4 (`why4`),
  both at `5d84c330`.
- `summary.txt` and `outer.log`: one line per finished step and process, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory, driver, power cap and clock; the CPU model, memory and disk.
- `logs/`: the constraint line, the install, the tripwire, the twelve processes and the reducer.
- `registration.json`: the launcher's record of the registration the box read and the package tree it installed, not a
  box file. `scripts/check_premerge_receipts.py` finds both on `main` once this pull request merges.

## Checking the verdict

`python bench/escale/receipts/escale-5090-1/escale_reduce.py <a copy of this directory>` reads `receipts/` and writes
`escale_verdict.json`: on these files it writes the committed file byte for byte. The reducer at `bench/escale/` (Amendment
1's read) gives P0 FALSIFIED on the same receipts (7.936 and 13.472 µs at E = 128, the 256-row cell under its bar); that
re-reading is descriptive. Both reducers write into the directory they read, so run them on a copy.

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
