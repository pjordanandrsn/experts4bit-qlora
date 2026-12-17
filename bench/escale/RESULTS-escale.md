# ESCALE results: the read stopped at P0 on both boxes. The served tile builder is faster than the October receipts P0 was built on (#2226)

**Status:** closed at P0.
- `escale-5090-1` was VOID, from a kit fault that Amendment 1 fixed.
- `escale-5090-2` was FALSIFIED. As registered, P1-P4, D1 and D2 are UNTESTED, and nothing is licensed.

No default, gate or bar moves. The one claims row records P0's FALSIFIED reading. The successor, ESCALE2 (#2232), answers D1
and D2 ([`../escale2/RESULTS-escale2.md`](../escale2/RESULTS-escale2.md)).

The registration ([`ESCALE-PREREG.md`](ESCALE-PREREG.md)) and [Amendment 1](ESCALE-PREREG-AMENDMENT-1.md) asked how
grouped-nf4-gemm's decode grouping cost grows with the expert count E. P0 required the served one-launch builder (T1) at
E = 128 to reproduce P119's 9.3 and 19.4 µs a launch within 20 %.

| run | kit | card | cost | verdict |
|---|---|---|---|---|
| [`escale-5090-1`](receipts/escale-5090-1/README.md) | `1368818a` | RTX 5090, 575 W cap, AMD EPYC 7713 host | $0.213 | **P0 VOID** (see below) |
| [`escale-5090-2`](receipts/escale-5090-2/README.md) | `5d84c330` | RTX 5090, 400 W cap, AMD EPYC 9655 host | $0.182 | **P0 FALSIFIED**: 6.688 µs at 128 rows (bar 7.4-11.2), 11.393 at 256 (bar 15.5-23.3) |

- **The VOID on `escale-5090-1`.** torch.profiler delivered 19 of 20 kernel records in every E = 128 cell, and the registered
  read required all 20 ([Amendment 1](ESCALE-PREREG-AMENDMENT-1.md)).
- **Both boxes finished whole:** rc 0, 12 of 12 receipts, and no identity failure in any arm at any cell.
- **Each box's verdict re-derives byte for byte** with the reducer it ran (`receipts/<run>/README.md`).
- **The public receipt copies** are under `receipts/`, with `SHA256SUMS` and `STORE-ONLY.sha256`. The launcher's receipts are in
  the private receipt store.

## What the boxes read (descriptive; nothing here is graded)

Fixed routing, kernel times in µs. `escale-5090-1`'s numbers come from re-reducing its receipts under Amendment 1's read.

| | `escale-5090-1` | `escale-5090-2` |
|---|---|---|
| T1, E = 128: 128 / 256 rows | 7.936 / 13.472 | 6.688 / 11.393 |
| T1, E = 256: 128 / 256 rows | 18.464 / 26.177 | 15.808 / 22.480 |
| T1, E = 256 over E = 128: 128 / 256 rows | 2.327 / 1.943 | 2.364 / 1.973 |
| T3 over T1 (graph time), E = 256, 256 rows | 0.566 | 0.560 |
| T1, E = 4,096, 32 rows | 199.1 | 181.0 |
| K25 compaction, Qwen3.6 at E = 256 | 1.0105 | 1.0070 |

- **P0's bars came from another stack.** P119 timed grouped-nf4-gemm 0.42.0 under e4b 0.50.0 in October. Today's served
  kernel at E = 128 takes 15-41 % less time, depending on the cell and the card.
- **The two cards differ by 1.16-1.19x.** The 400 W card was the faster one, as in P126.
- **D1's threshold falls between the two boxes.** D1 is 17.595 µs a launch, 3 % of Qwen3.6's 16-row step. At E = 256 and 128
  rows one box read over it (18.46) and the other under (15.81). Their ratios to E = 128 agree within 2 %.
- **Triton's refusals fell exactly where P2 predicted**, on both boxes. T1 is refused at E = 16,384 at 128 and 256 rows, and T3
  at E ≥ 4,096.
- **K25's empty tiles cost under 2 % at E ≤ 256 on both boxes.** At E = 16,384 they cost 3-5x. Capping the tile budget at the
  routed rows (arm C) recovers nearly all of it.

Under ESCALE's other bars, P1-P4 would have read HELD on both boxes. None of that was graded.

## What it means

- **No fix lane and no dead-tile lane come from ESCALE.** Its gate failed on an outdated reference, not on a broken kernel.
- **ESCALE2 re-asked D1 and D2 as a declared replication on a third card.** It answered both NO_ACTION
  ([`../escale2/RESULTS-escale2.md`](../escale2/RESULTS-escale2.md)).
- **torch.profiler's dropped records matter beyond this lane.** Any lane that reads kernel durations from torch.profiler in a
  long process should expect them; see [Amendment 1](ESCALE-PREREG-AMENDMENT-1.md).

## Claims

`e4b.kernel.escale.tile-builder-p0.5090.2026-12-17` records P0's FALSIFIED reading on `escale-5090-2`.

## Reproduce

```
python bench/escale/receipts/escale-5090-1/escale_reduce.py RUN_DIR    # escale-5090-1, with the reducer it ran
python bench/escale/escale_reduce.py RUN_DIR                           # escale-5090-2
```

`RUN_DIR` is a copy of the run's receipt directory. Each command writes `RUN_DIR/escale_verdict.json`, equal to the committed
one byte for byte.
