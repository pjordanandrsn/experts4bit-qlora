# LIN read: on Qwen3.6-35B-A3B at LR 2e-4 and 200 steps, the fan-in `A` draws end with a lower held-out loss than `normal` at r = 2 and a higher one at r = 8 and 16 (P5 FALSIFIED; P1, P2u and P6 HELD; P1u FALSIFIED; P2 and P3 UNTESTED)

Lane LIN ([`LIN-PREREG.md`](LIN-PREREG.md) with Amendments [1](LIN-PREREG-AMENDMENT-1.md),
[2](LIN-PREREG-AMENDMENT-2.md) and [3](LIN-PREREG-AMENDMENT-3.md), #2242) asks whether LoRA's `A` draw changes how a
Qwen3.6-35B-A3B adapter trains. e4b draws `A` from N(0, (1/r)²). The fan-in draws (`fanin_uniform`, U(±1/√d_in), and
`fanin_normal`) are √(3·d_in)/r smaller: 39.2 at r = 2 for gate/up and 19.6 for down. The draw applies to every adapter
the trainer builds, the 40 attention adapters included; P1 to P3 and P7 read the expert adapters. The lane ran 36
processes: three draws × r ∈ {2, 4, 8, 16} × seeds 0, 1 and 2, each 200 steps at `LR` 2e-4 with alpha/r = 2. Each
process runs the package trainer's `experts4bit_qlora.train.main()` unchanged, on the fused expert path, under
`lin_measure.py`'s read-only wrappers (Amendment 1, section 2). They ran on six H100 NVL boxes on four rented hosts, one
box per seed and rank pair, all from lane head `07552833`. All 36 runs are valid: none void, none diverged. Receipts are
in [`receipts/`](receipts/), one directory per box, and the reading is
[`receipts/lin_verdict.json`](receipts/lin_verdict.json), `lin_reduce.py` over all six.

| | kind | verdict | reading |
|---|---|---|---|
| P1 | STRICT | **HELD** | `normal` over `fanin_normal`, first-backward `B`-gradient RMS: 24 of 24 cells within 1 % of √(3·d_in)/r, the largest deviation 0.063 % |
| P1u | STRICT | **FALSIFIED** | over `fanin_uniform`: 21 of 24 within 5 %; seed 1 gate/up r = 2 (−5.32 %), seed 0 down r = 2 (+5.10 %), seed 2 down r = 4 (−8.30 %) |
| P2 | STRICT | **UNTESTED** | no cell is gradeable: the two arms' k = a₁/a₂ never agree within 0.1 % (they differ by 1.2 % to 12 %); the 24 REPORTING cells read 0.9937 to 1.0067, inside [0.99, 1.01] |
| P2u | STRICT | **HELD** | 24 of 24 in [0.90, 1.10] (0.9932 to 1.0061) |
| P3 | STRICT | **UNTESTED** | as P2; the 24 REPORTING cells sit within 0.68 % of √(3·d_in)/r (bar 2 %) |
| P3u | REPORTING | REPORTED, bar met | 24 of 24 within 1.421 % (bar 25 %) |
| P4 | REPORTING | REPORTED, bar met | at r = 2 `normal` clips 71.8 % of steps, `fanin_uniform` 2.2 %, `fanin_normal` 2.3 % |
| P5 | STRICT | **FALSIFIED** | the first half fails on direction, the second half holds (below) |
| P6 | STRICT | **HELD** | 12 of 12 box × rank cells: peak memory within 0.18 % (bar 0.5 %), median step within 0.90 % (bar 3 %) |
| P7 | REPORTING | REPORTED | the fan-in draws move `A` far more relative to its start, by more than 1/c at every rank (below) |

## The held-out loss (P5)

Δ is the held-out loss at step 200 under a fan-in draw minus under `normal`, the mean over the three seeds. It reads
DIFFERENT when |Δ| > max(0.01, 3·SE). All three seeds' training and held-out data digests are equal, so every comparison
is tested.

| r | `fanin_normal` Δ | `fanin_uniform` Δ | 3·SE (`fanin_normal` / `fanin_uniform`) | reading |
|---|---|---|---|---|
| 2 | −0.3168 | −0.3222 | 0.0871 / 0.0992 | DIFFERENT: the fan-in draws are **better** |
| 4 | −0.0484 | −0.0556 | 0.1546 / 0.1560 | NO DIFFERENCE DETECTED |
| 8 | +0.1075 | +0.1075 | 0.0747 / 0.0336 | DIFFERENT: the fan-in draws are worse |
| 16 | +0.1120 | +0.1165 | 0.0790 / 0.0854 | DIFFERENT: the fan-in draws are worse |

- **First half, FALSIFIED.** The registration predicted both fan-in draws DIFFERENT with Δ > 0 at r = 2, worse at this
  learning rate. Both read DIFFERENT with Δ < 0: better, by about 0.32 nats.
- **Second half, HELD.** |Δ| at r = 16 is smaller than at r = 2 for both draws.
- The sign of Δ changes between r = 4 and r = 8.

At step 200, 27 of the 36 runs sit above the untrained step-0 held-out loss (1.5552): every run at r = 8 and 16, every
`normal` run at r = 2, and six of the nine at r = 4. So each Δ is the gap between two runs past their lowest held-out
loss (at step 50, below), not a ranking of trained quality.

Per seed, the step-200 held-out losses at r = 2 are 1.684, 1.586 and 1.652 under `normal`, against 1.327, 1.316 and
1.328 (`fanin_normal`) and 1.328, 1.287 and 1.340 (`fanin_uniform`).

**The curves, reported and not graded.** At step 0 all 36 runs read the same held-out loss (1.5552), since `B` starts at
zero and the held-out rows are the same in every seed. In all 36 runs the held-out loss is lowest at step 50 and rises
at every reading after it, so step 200, the registered reading, comes after each run's lowest held-out loss. Means over
the seeds:

| r | draw | step 0 | 50 | 100 | 150 | 200 |
|---|---|---|---|---|---|---|
| 2 | `normal` | 1.555 | 1.103 | 1.397 | 1.510 | 1.641 |
| 2 | `fanin_uniform` | 1.555 | 0.946 | 1.049 | 1.266 | 1.318 |
| 2 | `fanin_normal` | 1.555 | 0.946 | 1.049 | 1.278 | 1.324 |
| 4 | `normal` | 1.555 | 1.114 | 1.374 | 1.533 | 1.613 |
| 4 | `fanin_uniform` | 1.555 | 0.949 | 1.168 | 1.449 | 1.557 |
| 4 | `fanin_normal` | 1.555 | 0.949 | 1.160 | 1.432 | 1.565 |
| 8 | `normal` | 1.555 | 1.104 | 1.369 | 1.565 | 1.606 |
| 8 | `fanin_uniform` | 1.555 | 0.975 | 1.250 | 1.694 | 1.713 |
| 8 | `fanin_normal` | 1.555 | 0.973 | 1.268 | 1.696 | 1.713 |
| 16 | `normal` | 1.555 | 1.094 | 1.325 | 1.559 | 1.624 |
| 16 | `fanin_uniform` | 1.555 | 0.980 | 1.361 | 1.698 | 1.741 |
| 16 | `fanin_normal` | 1.555 | 0.977 | 1.335 | 1.689 | 1.736 |

## The scale (P1 to P3)

- **P1 holds to rounding.** The first backward's `B`-gradient RMS under `normal` over `fanin_normal` is √(3·d_in)/r:
  39.19 and 19.60 at r = 2 down to 4.90 and 2.45 at r = 16 (gate/up, down), the largest deviation 0.063 %.
- **P1u fails at low rank.** `fanin_uniform` is a different draw, not a scalar multiple of `normal`'s, so its ratio is
  not exact. Three cells, all at r = 2 and 4, deviate by 5.10 % to 8.30 %, past the registered 5 %. From r = 8 every
  cell is within 4.9 %.
- **P2 and P3 could not be graded.** They are STRICT only where the two arms' k = a₁/a₂ agree within 0.1 % (Amendment 1,
  section 3), where a₁ and a₂ are the clip factors at steps 1 and 2. Every arm clips at step 2, and `normal` clips at
  step 1 too. The fan-in draws clip at step 1 from r = 4 up but not at r = 2. So the two arms' k differ by 1.2 % to
  2.4 % at r ≥ 4 and by 4.6 % to 12 % at r = 2, and no cell qualifies. Both k values of every cell are in the verdict's
  `numbers.P2.cells` (`k_normal`, `k_fanin_normal`). Reported, `B`'s update RMS ratio stays within ±0.7 % of 1 (0.9937
  to 1.0067) while k differs by up to 12 %, and ‖ΔW‖_F's ratio sits within 0.68 % of the scale: inside both bars.

## Clipping and `A`'s movement (P4, P7)

Mean share of the 200 steps clipped, over the seeds:

| r | `normal` | `fanin_uniform` | `fanin_normal` |
|---|---|---|---|
| 2 | 0.718 | 0.022 | 0.023 |
| 4 | 0.578 | 0.047 | 0.047 |
| 8 | 0.417 | 0.028 | 0.032 |
| 16 | 0.138 | 0.032 | 0.033 |

At step 1 at r = 2, `normal`'s pre-clip gradient norm is 27.0 to 28.3 times each fan-in draw's (the registration said
about 30 to 40).

‖A_T − A_0‖/‖A_0‖ under each fan-in draw over `normal`, as the ratio of the seed means (gate/up, down):

| r | `fanin_normal` | `fanin_uniform` |
|---|---|---|
| 2 | 481.8, 153.5 | 477.2, 145.5 |
| 4 | 130.8, 43.6 | 129.7, 41.4 |
| 8 | 34.4, 12.7 | 34.2, 12.1 |
| 16 | 9.5, 3.9 | 9.4, 3.7 |

The registration expected this ratio to be roughly 1/c = √(3·d_in)/r in the first steps and less later. At step 200 it
is above 1/c at every rank and projection: 12.3 times 1/c at r = 2 gate/up (`fanin_normal`), falling to 1.5 times at r =
16 down (`fanin_uniform`).

## Memory and time (P6)

On every box and rank the three draws' peak allocated memory agrees within 0.18 % and their median step time within
0.90 %. Peak memory runs from 25.3 GiB at r = 2 to 31.4 GiB at r = 16. The median step runs from 3.89 s to 4.22 s, not
ordered by rank: it differs from box to box.

## What it licenses

As the registration's Consequence words it, two claim rows:

- `e4b.train.lin.init-scale.qwen36.h100nvl.2026-12-20` for P1 to P3: P1 HELD, P2 and P3 UNTESTED, with P1u FALSIFIED and
  P2u HELD beside them.
- `e4b.train.lin.init-heldout.qwen36.h100nvl.2026-12-20` for P5: the per-rank verdicts above, at `LR` 2e-4, 200 steps,
  the fused expert path and this model.

No row extends a reading to another learning rate, schedule, budget, path or model.

## Consequence, as registered

- **The default stays `normal`.** The feature, the selectable draw (`init=` / `E4B_LORA_INIT`), merges with these
  results whatever they read.
- **P5 is FALSIFIED because the fan-in draws are better at r = 2.** By the registration, a separate issue may propose
  another default, with its own registration. Nothing here changes it.

## The boxes

| box | seed, ranks | host | USD actual / worst case |
|---|---|---|---|
| [`lin-pre-1`](receipts/lin-pre-1/README.md) | 0, 16 (pre-flight, reference loop: plan STOP; void for citation) | AMD EPYC 9534 | 3.386 / 7.90 |
| [`lin-pre-2`](receipts/lin-pre-2/README.md) | 0, 16 (pre-flight, fused path: plan SIX) | AMD Ryzen 9 9900X | 0.797 / 7.97 |
| [`lin-s0-r24-h100nvl-1`](receipts/lin-s0-r24-h100nvl-1/README.md) | 0; 2, 4 | AMD Ryzen 9 9900X | 4.581 / 8.999 |
| [`lin-s0-r816-h100nvl-1`](receipts/lin-s0-r816-h100nvl-1/README.md) | 0; 8, 16 | AMD EPYC 9534 | 5.446 / 8.999 |
| [`lin-s1-r24-h100nvl-1`](receipts/lin-s1-r24-h100nvl-1/README.md) | 1; 2, 4 | AMD EPYC 9534 | 5.555 / 8.999 |
| [`lin-s1-r816-h100nvl-1`](receipts/lin-s1-r816-h100nvl-1/README.md) | 1; 8, 16 | AMD EPYC 9534 | 5.489 / 8.999 |
| [`lin-s2-r24-h100nvl-1`](receipts/lin-s2-r24-h100nvl-1/README.md) | 2; 2, 4 | AMD EPYC 9V84 | 5.547 / 8.999 |
| [`lin-s2-r816-h100nvl-1`](receipts/lin-s2-r816-h100nvl-1/README.md) | 2; 8, 16 | AMD EPYC 9V84 | 5.378 / 8.999 |

Every card is an H100 NVL (95,830 MiB). The six study boxes ran on four rented hosts: the three AMD EPYC 9534 boxes on
one host, the two AMD EPYC 9V84 boxes on two. They cost USD 32.00 of the owner's 54 USD (#2242,
issuecomment-7877709885); the lane, with both pre-flights, USD 36.18. No spare was run.

## Checking it

`python bench/lin/lin_reduce.py --lane-head 075528334c9935ea9b22d648ce0d9a690c0af6ed --lane-tree
7d4379a916d31797d58f73e5c00b138d503358a3 --out <elsewhere>/lin_verdict.json bench/lin/receipts/lin-s*-h100nvl-1`
writes the committed `receipts/lin_verdict.json` byte for byte; run over one box's directory, it writes that box's own
`lin_verdict.json`. `tests/test_lin_results.py` runs both.

The verdict's `registration` block lists `"amendments": [1, 2]`. That label is the kit's, frozen before Amendment 3; the
reducer still enforces Amendment 3's path rule (a run off the fused expert path is VOID).
