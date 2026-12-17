# MNULL Amendment 1 (2026-12-16, before any box): the regime declared, and the gap reported against the loss descent

A sibling of `MNULL-PREREG.md`, which is not edited. It is written before any run, box or pre-flight. No arm, gate,
statistic, prediction, bar, box or cost moves. It does two things: it declares what is known about the regime the box
runs in, and it adds one descriptive table to P3.

## 1. The regime, declared as known

On the random-token fixture every family starts at a loss of 12 to 14 with every `B` zero. The table reads each box's
arm R loss at steps 1 and 8, the descent between them, and the largest R-T gap over the 8 steps.

| box | family, tokens, card | arm R loss, step 1 to 8 | descent | largest R-T gap | gap / descent |
|---|---|---|---|---|---|
| `htg-5090-1` | Qwen3-30B-A3B, 1,024, RTX 5090 | 13.28 to 11.53 | 1.75 | 0.0025 | 0.14% |
| `htg4k-olmoe-5090-1` | OLMoE, 4,096, RTX 5090 | 13.09 to 10.73 | 2.36 | 0.0025 | 0.11% |
| `htg4k-qwen36-h100nvl-1` | Qwen3.6-35B-A3B, 4,096, H100 NVL | 13.84 to 11.77 | 2.07 | 0.0043 | 0.21% |
| `htg4k-mixtral-h100nvl-5` | Mixtral-8x7B, 4,096, H100 NVL | 12.11 to 9.25 | 2.86 | 0.0137 | 0.48% |
| `htg-mixtral-h100nvl-1` | Mixtral-8x7B, 1,024, H100 NVL | 12.09 to 5.60 | 6.49 | 0.3844 | 5.9% |
| `frl-step-mixtral-l40s-1`, seeds 1689 / 2711 / 3733 | Mixtral-8x7B, 1,024, L40S | 12.09 / 12.12 / 12.19 to 5.74 / 5.47 / 5.32 | 6.35 / 6.64 / 6.86 | 0.0361 / 0.1011 / 0.0819 | 0.57% / 1.52% / 1.19% |

Where each row comes from:
- **HTG's rows** are each box's `receipts/step_R_1.json` against `step_T_1.json`: one draw pair, at seed 1689, in HTG's
  kit. HTG's kit drew the adapters from the card's generator, where FRL's draws them on the CPU.
- `htg-5090-1`'s receipts are on `main`. The other four HTG boxes' receipts are in the receipt store, not yet in a pull
  request. They are context, and nothing below rests on them.
- **The last row** is this lane's regime: FRL's three first-draw pairs (#2233), with the same model, card, fixture, steps
  and seeds as this lane.

What the table shows, without a mechanism:
- At 1,024 tokens Mixtral's loss falls several times further in 8 steps than the other families' does.
- On FRL's L40S, the gather-order gap opens where the loss falls fastest. Every `g_b` is largest at step 5, 6 or 8
  (`RESULTS-frl.md` 210-212).

## 2. The null runs in that regime, and the licences stay in it

- **Same run, all three arms.** Arm N runs on the same model, card, fixture (1,024 random token ids), steps, seeds and
  process order as arms A and B, as registered. So the comparison is made in the regime above.
- **No 4,096-token cell.** MNULL has no 4,096-token cell. There Mixtral's descent over 8 steps is milder: 2.86 against
  6.49 on the H100 NVL above.
- **What every licence now also does not cover.** Each licence in `MNULL-PREREG.md` is read in this regime. Every row's
  "not licensed" also covers:
  - the 4,096-token fixture;
  - any fixture or text batch on which the loss falls less steeply over the 8 steps.

## 3. P3 also reports the gap against the descent

For each seed, `D(s)` is arm A's first-draw loss at step 1 minus its loss at step 8. P3 adds:
- `D(s)`;
- `g_B(s) / D(s)`, `g_N(s) / D(s)` and `g_NB(s) / D(s)`;
- the median of each of those over the three seeds.

They are reported, with no bar:
- a bar on the normalized gap has no registered precedent;
- the descent is itself part of the regime the gap grows in, so dividing by it says how large the gap is, not why.

P1 and P2 read the raw gaps `G_B` and `G_N`, as registered.

`bench/mnull/mnull_reduce.py` writes the table under `numbers.P3.descent`, and `tests/test_mnull_reduce.py` checks it on
a synthetic box. These are kit changes in a commit after this one.
