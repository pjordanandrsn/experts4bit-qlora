# ESCALE Amendment 1 (2026-12-17 UTC): the kernel time is read from the records the profiler delivered (written after `escale-5090-1`, before `escale-5090-2`)

Amends `bench/escale/ESCALE-PREREG.md` (registered at `fce532fde78341b1616ac9ed45e8d48d2e580531`; the kit it ran is
`1368818ac10fc3a0d11319387a34c12977aa7f86`). Issue #2226. This file is committed and pushed alone on `registration/escale`
before the kit change it describes and before `escale-5090-2` starts. The registration's text is not edited.

## What happened on `escale-5090-1`

The box ran to completion on one RTX 5090 (rc 0, twelve of twelve receipts complete, no identity failure, no fault). The
reducer read P0 **VOID**, so P1-P4, D1 and D2 are UNTESTED; D3 reported the refused cells.

P0 was VOID because the kit's reading of the kernel time refused every E = 128 cell. The registration reads it "only when
the count is exactly 20" ("The instrument", step 2), and the measurement stored `kernel_us` as null whenever the profiler
delivered fewer than 20 records of the expected kernel. It did, in most profile sessions after a process's first:

| process | records of the expected kernel per profile session (T1-T3), cell by cell |
|---|---|
| fixed, E = 128 | 20 in the first cell (B = 1); 19 in every later cell, every arm |
| fixed, E = 256 | 20 everywhere |
| fixed, E = 512 | 20, 20/20/19, then 19, 19, 18, 17, 16-17 |
| fixed, E = 4,096 | 20, then 18-19, 13-16, 9, 4, 0 (T2) |
| fixed, E = 16,384 | 20 (T1) and 9 (T2), its only profiled Triton cells |
| uniform, all E | 20 everywhere but one cell at E = 4,096 (18) |

The chained builder's sessions lost records in the same processes (899 of about 900 kernels at E = 128; 872 by the end of
E = 4,096). Every lost record is a whole kernel record, never a malformed one, and the records that were delivered are the
kernel's: at every E = 128 and 256 cell the same cell's graph time per call exceeds their median by 0.01 to 1.2 µs, the launch
gap between graph nodes (T1 at E = 128: 7.94 µs against 7.99 at 128 rows, 13.47 against 13.48 at 256). Why torch 2.8's profiler
drops records after a process's first session is not established here; it is the instrument on this stack, not the card or the
kernel.

So the fault is the kit's reading rule: it made a complete profile a condition of reading the kernel at all.

## The change

- **The kernel time** of T1 and T2 (`_tile_table_r1`) and of T3 (`_tile_table_cumsum_mp`) is the median duration over the
  records of that kernel the profiler delivered in the cell's 20 profiled calls, read when it delivered **at least 10 and at
  most 20** (`escale_reduce.MIN_KERNEL_RECORDS = PROF_CALLS // 2`). Fewer, or more, and the arm's kernel time is VOID in that
  cell, as before.
- **The reducer computes it** from each arm's raw per-kernel record (`kernels`: count, total, median), never from the stored
  `kernel_us` field. The measurement stores the same value and the record count beside it.
- Nothing else changes: the box class and terms, the sweep, the procedure (20 profiled calls, unchanged), every prediction and
  every bar, the rules, the validity rows and the licences are the registration's.

## What is known before the re-ask

Stated before `escale-5090-2` exists, so it cannot be mistaken for a later reading:

- `escale-5090-1`'s descriptive numbers are known to the session that writes this. From its verdict's `reported` block: T1 at
  E = 128 (fixed), `dev_us` 7.53 µs at 128 rows and 12.80 at 256 (total over 20, with one record lost), graph time 7.99 and
  13.48 µs, spill counts 26 and 72; T1 at E = 256, kernel time 18.46 µs at 128 rows and 26.18 at 256, spill counts 250 and
  446; T3 at E = 256 and 256 rows, 14.75 µs. Under this amendment's rule the delivered records at E = 128 give 7.94 and 13.47
  µs; 13.47 is below P0's registered 256-row bar (15.5-23.3 µs).
- None of that is graded. `escale-5090-1` stays VOID for P0 and UNTESTED for the rest, and its numbers are not pooled with the
  re-ask's.

## The re-ask

- **`escale-5090-2`**: one RTX 5090, the registration's terms (the manifest template's 2.0 h cap: worst case 2.08 USD;
  expected about an hour, about 1.00 USD), launched from the kit commit that carries this amendment's change, after this file
  is pushed.
- **Its P0 is read on its own box**, with the registered bars, and gates its own read exactly as the registration says. Every
  prediction and rule is graded on `escale-5090-2`'s receipts alone.
- This is the amendment the stop rules ask for before anything is re-run. It is the only re-ask on this amendment: if
  `escale-5090-2` reads P0 VOID or FALSIFIED, the read stops there.
