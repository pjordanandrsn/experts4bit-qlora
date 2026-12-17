# `escale2-5090-1`: lane ESCALE2's box, G0 HELD, R1 REPLICATED, D1 NO_ACTION, D2 NO_ACTION

One rented RTX 5090 (32,607 MiB, driver 615.71.09, a 480 W power cap, 3,090 MHz maximum clock) on an AMD Ryzen Threadripper
3960X host with 263,786,072 kB of memory (`forensics.txt`). The run is ESCALE2's declared replication
([`ESCALE2-PREREG.md`](../../ESCALE2-PREREG.md), #2232) on 2026-12-17, 01:45:01Z to 02:07:36Z, 1,355 s.

- **Registered first.** The registration (`88093224`) and the kit (`fb248452`) were pushed on `registration/escale2`
  before the box started; the launcher checked the branch at 01:45:01Z (`registration.json`).
- **Code:** experts4bit-qlora 0.58.1 at `fb248452ae4a728280d0886de898b68b567f73cc`, grouped-nf4-gemm 0.51.0 at
  `b4c44dbf2a4847ab64850830263bc6c26242347c`; torch 2.8.0+cu128, triton 3.4.0, bitsandbytes 0.50.2 (`logs/tripwire.log`).
- **Reading:** G0 (the verdict's `P0`) **HELD** at 6.656 and 11.360 µs; R1a-R1c **REPLICATED** (T1 at E = 256: 15.665 and
  22.208 µs; T3 at E = 256 and 256 rows: 12.352 µs); ESCALE's P1-P4 HELD; **D1 NO_ACTION** (15.665 µs, under 17.595;
  no cliff); **D2 NO_ACTION** (compaction 1.0075); D3 REPORT_GUARD; no identity failure, no fault (`escale_verdict.json`).
  The numbers are in [`../../RESULTS-escale2.md`](../../RESULTS-escale2.md).
- **Cost:** USD 0.252 actual, against the registered worst case of USD 1.08 and the owner line on #2232. The launcher's
  receipt, its teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the twelve process receipts: `tables_{fixed,uniform}_{128,256,512,4096,16384}.json` (the builder arms per
  cell: identity against the host reference, compile record, the profiler's per-kernel records, graph times per rep) and
  `gemm_{qwen36,qwen3}.json` (K25's four arms per cell: tables, outputs compared with F's, replay times per rep).
- `escale_verdict.json`: the reducer's output, written on the box.
- `escale_run.sh`, `escale_measure.py`, `escale_reduce.py`: the kit the box ran, as staged (the files of `bench/escale2/` at
  `fb248452`, byte for byte the files at `bench/escale2/` in this tree).
- `summary.txt` and `outer.log`: one line per finished step and process, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory, driver, power cap and clock; the CPU model, memory and disk.
- `logs/`: the constraint line, the install, the tripwire, the twelve processes and the reducer.
- `registration.json`: the launcher's record of the registration the box read and the package tree it installed, not a
  box file. `scripts/check_premerge_receipts.py` finds both on `main` once this pull request merges.

## Checking the verdict

`python bench/escale2/escale_reduce.py <a copy of this directory>` reads `receipts/` and writes `escale_verdict.json`: on
these files it writes the committed file byte for byte, and prints the line `logs/reduce.log` holds. R1 is read from the
verdict's E = 256 kernel times against the registration's bars (`ESCALE2-PREREG.md`, "The declared replication"). The
reducer writes into the directory it reads, so run it on a copy.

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
