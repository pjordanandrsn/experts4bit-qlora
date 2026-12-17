# ESCALE2: does a third RTX 5090 reproduce ESCALE's reading of the served tile builder at 256 experts, and what does D1 decide on it? (a declared replication; registered before its run)

Registered 2026-12-17 against experts4bit-qlora `5d84c33028f1e3adc0a68ddfc21ef45f608ec268` (`registration/escale`'s head, the
kit of ESCALE's two boxes) and grouped-nf4-gemm `b4c44dbf2a4847ab64850830263bc6c26242347c`.

- **Lane: ESCALE2**, the successor of lane ESCALE (#2226), named at registration. It has no P-number.
- **Issue: #2232.** It is the work item and authorizes no run. A run needs an owner line on it naming the box class and a spend
  ceiling.
- This text is frozen at the commit that adds it, which is pushed alone on `registration/escale2` before any ESCALE2 data
  exists. A change after that is a dated amendment in a sibling file, written before the run it affects.
- No package code changes and no default moves. The kit is ESCALE's at `5d84c330`, copied to `bench/escale2/`, with one
  change: the gate's bars (below).

## Why a successor, and what it may and may not claim

ESCALE (`bench/escale/ESCALE-PREREG.md` with `ESCALE-PREREG-AMENDMENT-1.md`) gated its read on P0. The served builder (T1) at
128 experts had to reproduce P119's 9.3 and 19.4 µs within 20 %. Those receipts came from grouped-nf4-gemm 0.42.0 and e4b 0.50.0,
in October. Both of ESCALE's boxes read it faster:

- `escale-5090-1`: 7.94 µs at 128 rows and 13.47 µs at 256, under Amendment 1's read. Its P0 was VOID under the original read.
- `escale-5090-2`: 6.69 µs and 11.39 µs. P0 FALSIFIED, and ESCALE stopped there, as registered.

That leaves open the two questions ESCALE was built for:

- **D1:** does the served builder at E = 256 cost at least 17.595 µs a launch (a fix lane)?
- **D2:** do K25's empty tiles cost at least 2 % at Qwen3.6's shapes?

Both boxes' E = 256 numbers have been seen, so this lane cannot predict them blind. It asks three narrower things and says so:

- whether a third box reads the served kernel as the two did (the gate);
- whether it reproduces their E = 256 readings within the spread between them (the replication);
- what D1 and D2, unchanged, decide on it.

A replication can confirm or fail to confirm a reading. It cannot turn a reading into a prediction.

## What is known before this registration

Both boxes ran ESCALE's kit: `escale-5090-2` at `5d84c330`, `escale-5090-1` at `1368818a`. The two kits' box files differ only
in the kernel-time read and the gate's reason text. Both read rc 0 with 12 of 12 receipts and no identity failure, on one RTX
5090 each. Their receipts are re-reduced here with Amendment 1's read. Fixed routing, kernel times in µs:

| quantity | `escale-5090-1` | `escale-5090-2` |
|---|---|---|
| card cap and host | 575 W, AMD EPYC 7713 | 400 W, AMD EPYC 9655 |
| box wall time, cost | 1,209 s, 0.213 USD | 910 s, 0.182 USD |
| T1, E = 128: 128 / 256 rows | 7.936 / 13.472 (19 of 20 records each) | 6.688 / 11.393 (20 of 20) |
| T1, E = 256: 128 / 256 rows | 18.464 / 26.177 | 15.808 / 22.480 |
| T1 ratio E = 256 over E = 128: 128 / 256 rows | 2.327 / 1.943 | 2.364 / 1.973 |
| T3, E = 256, 256 rows; its graph time over T1's | 14.752; 0.566 | 12.448; 0.560 |
| T4 graph time, E = 16,384 over E = 128: 128 / 256 rows | 1.295 / 1.229 | 1.284 / 1.222 |
| T1, E = 4,096, 32 rows | 199.07 | 180.96 |
| Triton's refusals | as ESCALE's P2 predicted | as ESCALE's P2 predicted |
| K25 compaction, Qwen3.6: E = 128 / 256 / 512 / 4,096 / 16,384 | 1.0028 / 1.0105 / 1.0388 / 1.7201 / 5.2257 | 1.0022 / 1.0070 / 1.0172 / 1.1867 / 3.0739 |
| the same, Qwen3-30B-A3B | 1.0009 / 1.0060 / 1.0102 / 1.4706 / 3.7701 | 1.0015 / 1.0049 / 1.0142 / 1.2285 / 3.1309 |

On both boxes, ESCALE's P1 to P4 would have read HELD and D2 NO_ACTION, but none of that was graded: P0 failed first. On D1 the
two boxes split. 18.464 µs fires (at least 17.595) and 15.808 µs does not.

## The instrument, the box and the arms: ESCALE's

- **The kit** is `bench/escale2/escale_run.sh`, `escale_measure.py` and `escale_reduce.py`. They are byte for byte ESCALE's at
  `5d84c330` except the gate's bars in `escale_reduce.P0_BARS`. They are started by `bench/tc1/tc1_drive.sh` with the manifest's
  command, so the receipts and the verdict keep ESCALE's names: the verdict's `P0` is this lane's G0.
- **Unchanged from ESCALE:** the tripwire and its pins (grouped-nf4-gemm `b4c44dbf`, torch `2.8.0+cu128`, triton `3.4.0`,
  sm_120); the sweep, the routing, the four builder arms and the GEMM arms; the compile limits, the alarms and the process
  order; Amendment 1's kernel time (the median of the arm's own records, with at least 10 of 20); and the validity rules.

## The replication gate (G0)

T1's kernel time with the fixed routing at E = 128 must fall within **±20 % of the geometric mean of the two boxes' readings**:

| rows | `escale-5090-1` | `escale-5090-2` | centre | G0 bar |
|---|---|---|---|---|
| 128 | 7.936 µs | 6.688 µs | 7.285 µs | **5.82-8.75 µs** |
| 256 | 13.472 µs | 11.393 µs | 12.389 µs | **9.91-14.87 µs** |

The bounds are rounded outward to 0.01 µs.

- **The centres were observed, and that is declared.** G0 is not a prediction. Its one job is to show that this box's card and
  instrument read the served kernel as ESCALE's boxes did, so its E = 256 numbers are comparable with theirs. A gate centred on
  the quantity's own earlier readings is the right check for that, and it licenses nothing by itself.
- **The tolerance covers the host-to-host spread on receipt.** The two boxes differ 1.19x at 128 rows and 1.18x at 256; each
  sits about 9 % from the centre. P126 read the one-program tile table on two RTX 5090s at 65.5 and 54.8 µs a launch, 1.195x
  apart, with SM clock logs of 2,130-2,242 and 2,385-2,632 MHz (`bench/p126/RESULTS-p126.md` 24, 34-35, 172-173). A
  single-program kernel runs at the SM clock, so its time follows the card's clock and cap: here the 400 W card was the faster
  one, as in P126. ±20 % around the centre admits both boxes with about 11 % to spare on each side, and a spread up to 1.5x.
- **A G0 miss or VOID stops the read.** Every other grade is UNTESTED (ESCALE's P0 gate, unchanged), and the numbers are
  reported.

## The declared replication (R1)

Read from the verdict's E = 256 cells, which hold the kernel times. Each bar is ±20 % around the two boxes' geometric mean,
rounded outward:

| | the reading | `escale-5090-1` / `-2` | bar |
|---|---|---|---|
| **R1a** | T1, E = 256, 128 rows | 18.464 / 15.808 µs | **13.66-20.51 µs** |
| **R1b** | T1, E = 256, 256 rows | 26.177 / 22.480 µs | **19.40-29.11 µs** |
| **R1c** | T3, E = 256, 256 rows | 14.752 / 12.448 µs | **10.84-16.27 µs** |

- **REPLICATED** when the reading falls inside its bar; **NOT_REPLICATED** outside it.
- **VOID** when the cell is VOID, that is when its kernel time is unreadable under ESCALE's rules.
- R1 is read only after G0 HELD.

## D1 and D2: ESCALE's, unchanged

- **D1, a fix lane for the served builder.**
  - Licensed if G0 HELD, and either a CLIFF is recorded (either of T1's E = 256 over E = 128 ratios above 2.5), or this box's
    T1 kernel time at E = 256 and 128 rows is **at least 17.595 µs a launch**.
  - That is 3 % of P105's 23.46 ms 16-row Qwen3.6 graph step (`bench/p105/RESULTS-p105.md` 38), over its 40 MoE layers.
  - The threshold is ESCALE's, unchanged (`bench/escale/ESCALE-PREREG.md`, "Rules").
  - **Declared in advance:** the threshold lies inside R1a's bar, and ESCALE's two boxes already sit on either side of it
    (18.464 and 15.808 µs). So this box's D1 reflects this box's card as much as the kernel. No correction for the card is
    made: a normalisation chosen now, with both boxes in view, would be a rule fitted to data.
- **D2, K25's empty tiles.**
  - At E = 256 on Qwen3.6's shapes (fixed routing), compaction under **1.02** means no action.
  - At or above it, a dead-tile lane may be registered, naming the cap as its first candidate if it recovers at least half.
  - Both earlier boxes read under 1.02, and the ratio is taken inside one box.
- **ESCALE's P1 to P4** are graded by the kit's reducer with ESCALE's own bars, unchanged. They are declared here as
  replication checks against bars that both earlier boxes would have met, not as predictions.
- **Reported, never graded:** everything else the sweep reads (the uniform routing, T2, T4, E >= 512, the other GEMM cells, the
  compile records), each set against the two boxes' values.

## What a result licenses

| outcome | licence |
|---|---|
| G0 HELD | this box reads the served kernel as ESCALE's boxes did; R1 and the rules are read |
| G0 FALSIFIED or VOID | nothing; the numbers are reported. The cards disagree beyond the spread on receipt |
| R1a-R1c REPLICATED | ESCALE's E = 256 readings stand on three boxes, within one card spread |
| any R1 NOT_REPLICATED | that reading does not stand; the disagreement is named, and D1 is still read on this box |
| D1 REGISTER_FIX_LANE | a registration of a fix to the served builder at large E may be proposed. It cites all three boxes and states that the cost straddles the threshold across cards (one of three, two of three, or every box over it). The first candidate is the fastest arm whose tables matched at E = 256 (T3, at 0.56-0.57 of T1's graph time on both earlier boxes) |
| D1 NO_ACTION | no fix lane on this evidence. On this box the builder at E = 256 is under 3 % of Qwen3.6's step, and the boxes' split is the finding |
| D2 NO_ACTION / REGISTER_DEAD_TILE_LANE | as ESCALE registered |
| ESCALE's P1-P4 HELD / FALSIFIED | the earlier readings hold, or do not, on a third box |
| any VOID or UNTESTED | nothing is licensed by that row |

No result moves a default. Results are cited only once this registration and its kit are on `main` with green CI.

## The box

- One RTX 5090, `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel`. Run id **`escale2-5090-1`**. The manifest
  (`bench/escale2/escale2_manifest_template.json`) is ESCALE's, with this lane's work id, registration, staged files and
  guards, and a wall-clock cap of **1.0 h**.
- ESCALE's boxes ran 1,209 and 910 s in all. Expected about 20 minutes, about 0.25 USD.
- **Worst case, by the launcher's formula:** 1.0 h x 1.00 USD/h + 4 GB x 0.02 USD/GB = **1.08 USD**.
- If the cap is reached, ESCALE's process order puts the cells this lane grades first (fixed E = 128, 256, 512, then the GEMM
  arm). A missing receipt VOIDs only its own cells.

## Stop rules

- Any rc other than 0 from the box: read the summary and the logs. Nothing is re-run without an amendment.
- A G0 miss stops this lane. A fourth box would need its own registration, saying what three readings tell it.

## Not in scope

- New predictions about E = 256 (they would not be blind).
- Correcting D1 for the card.
- Other cards.
- Any change to ESCALE's kit beyond the gate's bars.
- Any default.
