# ESCALE2 results: a third RTX 5090 reproduces ESCALE's reading at 256 experts, and D1 and D2 both read NO_ACTION. D1 was declared card-sensitive in advance, and this box's card decided it (#2232)

**Status:** closed.
- **Readings:** G0 HELD; R1a-R1c REPLICATED; ESCALE's P1-P4 HELD.
- **D1 NO_ACTION:** no fix lane for the served tile builder.
- **D2 NO_ACTION:** the tile budget stays `ceil(R/16) + E`.

No default, gate or bar moves. [The registration](ESCALE2-PREREG.md) is a declared replication: the numbers it reads had been
seen on ESCALE's two boxes ([`../escale/RESULTS-escale.md`](../escale/RESULTS-escale.md)), and it predicts none of them blind.

| run | kit | card | cost | verdict |
|---|---|---|---|---|
| [`escale2-5090-1`](receipts/escale2-5090-1/README.md) | `fb248452` (ESCALE's `5d84c330` with only the gate's bars changed) | RTX 5090, 480 W cap, AMD Ryzen Threadripper 3960X host | $0.252 | G0 HELD, R1 REPLICATED, P1-P4 HELD, D1 NO_ACTION, D2 NO_ACTION |

The box finished whole: rc 0, 12 of 12 receipts, and no identity failure in any arm at any cell. It ran 1,355 s against the
registered worst case of $1.08. The reducer at `bench/escale2/` writes the committed `escale_verdict.json` byte for byte.

## The gate and the replication

Fixed routing, kernel times (Amendment 1's read: the median of the delivered records; 20 of 20 at every graded cell).

| | the reading | bar | ESCALE's boxes | grade |
|---|---|---|---|---|
| G0 | T1, E = 128, 128 rows: **6.656 µs** | 5.82-8.75 | 7.936, 6.688 | HELD |
| G0 | T1, E = 128, 256 rows: **11.360 µs** | 9.91-14.87 | 13.472, 11.393 | HELD |
| R1a | T1, E = 256, 128 rows: **15.665 µs** | 13.66-20.51 | 18.464, 15.808 | REPLICATED |
| R1b | T1, E = 256, 256 rows: **22.208 µs** | 19.40-29.11 | 26.177, 22.480 | REPLICATED |
| R1c | T3, E = 256, 256 rows: **12.352 µs** | 10.84-16.27 | 14.752, 12.448 | REPLICATED |

This card read within 1.2 % of `escale-5090-2` at every graded cell, and 15-16 % under `escale-5090-1`.

## D1: NO_ACTION, decided by this box's card

**The decision.** T1 at E = 256 and 128 rows read **15.665 µs a launch**, under D1's **17.595 µs**. That threshold is 3 % of
P105's 23.46 ms 16-row Qwen3.6 graph step over 40 MoE layers, unchanged from ESCALE. The builder is 2.67 % of that step, and no
E = 256 over E = 128 ratio passed 2.5 (2.353 and 1.955), so there is no cliff.

**D1 was card-sensitive, and the registration said so in advance.**
- The threshold sits inside R1a's bar, and ESCALE's two boxes had already landed on either side of it.
- The three boxes read **18.46, 15.81 and 15.66 µs**. On the first card D1 would have fired; on the other two it does not.
- So this box's card decided D1. The kernel's cost at E = 256 is within one card's spread of the threshold on the cards these
  lanes rented.
- No card correction was made, as registered.

**What it licenses.** By the licence table, no fix lane comes from this evidence. If a fix is wanted, the candidate the
receipts point at is the four-program cumsum table (T3). On this box T3 ran at 0.42 of T1's graph time at 128 rows and 0.56 at
256 rows. That is a lead, not a licence.

## D2: NO_ACTION

K25's compaction (the full tile table over its live prefix), both projections of all 40 layers at Qwen3.6's shapes and
served plan, fixed routing:
- at E = 256 it read **1.0075**, under 1.02;
- the capped budget (arm C) read 1.0054, recovering 71 % of that excess.

ESCALE's two boxes read 1.0105 and 1.0070, so all three boxes are under the threshold.

## ESCALE's P1-P4 on a third box (replication checks, ESCALE's bars)

| | reading | bar | grade |
|---|---|---|---|
| P1 | T1, E = 256 over E = 128: 2.353 (128 rows), 1.955 (256 rows) | at least 2.0 and 1.8 | HELD |
| P2 | Triton refused T1 exactly at E = 16,384 with 128 and 256 rows, and T3 at E ≥ 4,096; T1 at E = 4,096 and 32 rows took 171.3 µs | refusals as predicted; at least 35 µs | HELD |
| P3 | T3 over T1 (graph time) at E = 256 and 256 rows: 0.562. T4 at E = 16,384 over E = 128: 1.326 and 1.256 | at most 0.6; at most 1.5 | HELD |
| P4 | compaction: Qwen3.6 1.0023 / 1.0075 (E = 128 / 256), Qwen3-30B-A3B 1.0013 / 1.0052. At E = 4,096 and 16,384: 1.2572 and 3.3658 (Qwen3.6), 1.3578 and 3.5404 (Qwen3-30B-A3B) | E = 128: 0.998-1.010. E = 256: 1.003-1.060 and 1.001-1.030. E ≥ 4,096: at least the dead-program floors 1.1389 / 1.6443 (Qwen3.6) and 1.0735 / 1.3407 (Qwen3-30B-A3B) | HELD |

By the licence table these say the earlier readings hold on a third box. Over the three boxes:
- the served builder's cost at decode shapes grows faster than the expert count;
- Triton's refusals are exactly its element limit;
- the four-program table is the faster arm at 32 rows;
- the chained builder barely notices E;
- K25's empty tiles cost as modelled.

They were checks against bars both earlier boxes would have met, not blind predictions.

## Reported

- **At E = 16,384, empty tiles cost 3.4-3.5x on this box.** ESCALE's boxes read 3.1-5.2x. Capping the tile budget at the routed
  rows recovers nearly all of it (cap ratios 3.3527 and 3.5276). That only matters for a model with thousands of experts.
- **The latent refusal (D3).** e4b's served call would raise at E > 8,192 and 128 rows. No family e4b serves comes near.

## What it means

- **No change to the served tile builder or to K25's tile budget at today's expert counts.** On the evidence of three rented
  cards, the builder at E = 256 costs 2.67-3.15 % of Qwen3.6's 16-row step, within 0.08 ms a step of the threshold either
  side.
- **A future fix lane would cite these receipts and measure on its own card.** It would compare the builder with the step on
  the same box, rather than with a step timed elsewhere.

## Claims

Rows are written only for graded HELD or FALSIFIED predictions. G0 is a gate, not a prediction, and R1 is graded
REPLICATED; both appear inside the rows below, with D1 and D2, rather than as rows of their own.

- `e4b.kernel.escale2.tile-builder-scaling.5090.2026-12-17`: ESCALE's P1-P3 HELD on the third box, with R1 REPLICATED and D1
  NO_ACTION.
- `e4b.kernel.escale2.k25-empty-tiles.5090.2026-12-17`: ESCALE's P4 HELD, with D2 NO_ACTION.

## Reproduce

```
python bench/escale2/escale_reduce.py RUN_DIR      # RUN_DIR: a copy of receipts/escale2-5090-1
```

It writes `RUN_DIR/escale_verdict.json`, equal to the committed one byte for byte. R1 reads that verdict's E = 256 kernel
times (`predictions.P1.cells`, and `reported["fixed|256|256|T3"].kernel_us`) against the registration's bars.
