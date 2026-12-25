# HTG read at 4,096 tokens: five boxes

Registered in [`HTG-PREREG.md`](HTG-PREREG.md) with [Amendment 1](HTG-PREREG-AMENDMENT-1.md); this reading is
[Amendment 5](HTG-PREREG-AMENDMENT-5.md)'s fixture and the amendments that followed it
([6](HTG-PREREG-AMENDMENT-6.md), [8](HTG-PREREG-AMENDMENT-8.md), [9](HTG-PREREG-AMENDMENT-9.md)); work item #2191.
The 1,024-token reading is [`RESULTS-htg.md`](RESULTS-htg.md). The question is the same: if hybrid training gathers
each bus's rows straight from the token rows (`E4B_HYBRID_TRAIN_GATHER=tokens`, arm T) and never builds the fp32 copy
with one row per (token, expert) (`rows`, arm R, the default), is the layer's output the same bytes, how far does the
gradient to the layer input move, and how much less does one layer's forward allocate?

Amendment 5 asks it at four times the tokens: 32 sequences of 128 random token ids, seed 1689, so 4,096 tokens and
32,768 (token, expert) rows per layer. The copy arm T does not build is then 256 MiB (32,768 x 2,048 x 4 B), and P4's
bar is **224 MiB (234,881,024 B)**. P1, P2, P3 and P5 keep the registration's bars.

## The reading

- **On the code with the CPU fix (#2207), P1 to P5 all read HELD on an H100 NVL (`htg4k-h100nvl-2`, Amendment 6)
  and on an L40S (`htg4k-l40s-1`, Amendment 8).** One layer-0 forward allocates 257.00 and 256.53 MiB less on the
  all-VRAM placement; the output and the adapter gradients are the same bytes in every cell; the input gradient moves
  by at most 4.76e-3; eight steps' losses stay within 0.0023 and 0.0015.
- **On an RTX 5090 with the same code (`htg4k-5090-2`, Amendment 9), P1 to P4 read HELD and P5 VOID.** No M4 process
  fit in the card's 32 GB at this fixture, in either arm, as Amendment 9 allowed for. One layer-0 forward allocates
  255.01 MiB less.
- **On the code before #2207 (Amendment 5's two boxes), placement B stopped at the native CPU kernels' 512-group cap
  on both** (#2203): `htg4k-h100nvl-1` read P4 and P5 HELD and P1 to P3 VOID; `htg4k-5090-1` ran out of its wallclock
  on a slow host and, reduced here, reads P4 HELD and P1 to P3 and P5 VOID. On the three boxes with the fix, placement
  B ran in both arms with rows on every bus.
- **No prediction read FALSIFIED on any box.**
- **Each verdict file is reproduced.** `bench/htg/htg_reduce.py` at `main` is byte-identical to the copy every box
  staged, and on each of the four boxes that wrote `htg_verdict.json` it writes the same file, byte for byte, from the
  receipts committed here. `htg4k-5090-1` wrote none: its verdict is this reducer's, written here as
  `htg_verdict.local.json`.

By the amendments, the pull request that proposes `tokens` as the default may say the reading holds at 4,096 tokens
on Hopper and Ada, with both placements. It may not say so for Blackwell. [What it licenses](#what-it-licenses) has
the detail.

## The five boxes side by side

Each box is read alone, against the registration's bars and Amendment 5's P4 bar. P3 and P4 have four cells per box:
layers 0 and 47 on placements A (all-VRAM) and B (three buses). The boxes before the fix have placement A's two.

| | `htg4k-h100nvl-2` | `htg4k-l40s-1` | `htg4k-5090-2` | `htg4k-h100nvl-1` | `htg4k-5090-1` |
|---|---|---|---|---|---|
| registered by | Amendment 6 (the re-ask) | Amendment 8 | Amendment 9 | Amendment 5 | Amendment 5 |
| experts4bit-qlora | `108160b3`, with #2207 | `fc0ec4eb`, with #2207 | `907c75b4`, with #2207 | `27056357c8`, before #2207 | `27056357c8`, before #2207 |
| GPU | H100 NVL | L40S | RTX 5090 | H100 NVL | RTX 5090 |
| architecture | Hopper, sm_90 | Ada, sm_89 | Blackwell, sm_120 | Hopper, sm_90 | Blackwell, sm_120 |
| driver | 570.133.07 | 610.57.04 | 580.82.09 | 570.133.07 | 620.70.06 |
| measurement receipts (of 8) | 8 | 8 | 4 | 6 | 2 |
| P1, forward bytes equal | 8 of 8 | 8 of 8 | 8 of 8 | 4 of 4 (A only) | 4 of 4 (A only) |
| P2, adapter gradient bytes equal | 16 of 16 | 16 of 16 | 16 of 16 | 8 of 8 (A only) | 8 of 8 (A only) |
| P3, arm T against arm R, largest cell (bar 1e-2) | 4.76e-3 | 4.56e-3 | 4.61e-3 | 4.76e-3 | 4.61e-3 |
| P3, smallest cell | 4.47e-3 | 4.36e-3 | 4.39e-3 | 4.47e-3 | 4.40e-3 |
| arm R against itself, largest cell | 4.47e-3 | 4.52e-3 | 4.57e-3 | 4.48e-3 | 4.50e-3 |
| arm R against itself, smallest cell | 4.39e-3 | 4.45e-3 | 4.49e-3 | 4.44e-3 | 4.49e-3 |
| arm T against itself, every cell | 0 | 0 | 0 | 0 | 0 |
| P4, fall on layer 0, placement A, MiB (bar 224) | 257.00 | 256.53 | 255.01 | 257.00 | 255.01 |
| fall in the other cells, MiB (no bar) | 255.55 to 256.53 | 255.51 to 257.50 | 255.62 to 257.50 | 255.55 | 254.92 |
| P5, largest gap between an arm T and an arm R loss (bar 0.01) | 0.0023 | 0.0015 | no draw | 0.0029 | no draw |
| arm R's two draws, largest gap | 0.0017 | 0.0014 | no draw | 0.0012 | no draw |
| arm T's two draws | the same losses | the same losses | no draw | the same losses | no draw |
| **verdict** | **P1 to P5 HELD** | **P1 to P5 HELD** | **P1 to P4 HELD, P5 VOID** | **P1 to P3 VOID, P4 and P5 HELD** | **P1 to P3 VOID, P4 HELD, P5 VOID** |
| verdict file | the box's | the box's | the box's | the box's | reduced here |
| box exit code | 0 | 0 | 11 | 11 | none (torn down) |
| launcher | OK | OK | HARNESS_ERROR | HARNESS_ERROR | ALARM |
| cost, USD (worst case) | 0.972 (10.35) | 0.373 (4.10) | 1.315 (4.10) | 0.87 (10.35) | 2.868 (4.10) |

The five boxes cost USD 6.398 together. The runner exits 11 when it reaches its reducer with fewer than eight
measurement receipts (Amendment 1 lists 11 as "an incomplete run"). The driver does not register it and hands the launcher 26, which the launcher
records as HARNESS_ERROR. On `htg4k-5090-2` and `htg4k-h100nvl-1` that label describes the exit code, not the reading.

## `htg4k-h100nvl-2`: the re-ask on Hopper, P1 to P5 all HELD

[Amendment 6](HTG-PREREG-AMENDMENT-6.md) re-asked `htg4k-h100nvl-1`'s VOID measurements on a commit that holds
Amendment 5's harness and #2207. The protected branch `registration/htg-a6` was created at 15:09:23Z holding the
amendment alone, and #2207's merge into it was pushed at 15:12:24Z (GitHub's record of the branch); the runner's log
starts at 15:14:45Z. #2207 merged to `main` as `5e3ed7eb` with green CI, and Amendments 5 and 6 as #2212 (`225170bf`),
whose pull request checks were green. The box's package tree is `main`'s from `5e3ed7eb` on. The launcher's receipts
record the same machine for this box and `htg4k-h100nvl-1`. Receipts:
[`receipts/htg4k-h100nvl-2/`](receipts/htg4k-h100nvl-2/README.md).

**P1 and P2: byte-equal.** On layers 0 and 47, both placements: the forward output with and without gradients (8
comparisons; arm R's two evaluations equal each other in all 8), and the four adapter gradients (16 cells; arm R's three
evaluations reproduce each other in all 16, and both of arm T's equal them).

**P3: the input gradient.** The largest `||gT - gR|| / ||gR||` over arm T's two evaluations and arm R's three.

| placement, layer | arm T against arm R | arm R against itself | arm T against itself |
|---|---|---|---|
| A, 0 | 4.76e-3 | 4.39e-3 | 0 |
| A, 47 | 4.48e-3 | 4.41e-3 | 0 |
| B, 0 | 4.72e-3 | 4.47e-3 | 0 |
| B, 47 | 4.47e-3 | 4.39e-3 | 0 |

The `B` scale reached the registered share at the first scale tried, 0.01: the gate_up delta's share of the input
gradient was 0.33 on layer 0 and 0.25 on layer 47, on both placements.

**P4: the allocation of one layer forward.** Median allocated bytes over 20 calls, above the level at entry; in every
cell the 20 calls gave one value.

| placement, layer | arm R, MiB | arm T, MiB | fall, MiB | fall, bytes | fall under `no_grad`, MiB |
|---|---|---|---|---|---|
| A, 0 (the registered cell) | 6,165.59 | 5,908.59 | 257.00 | 269,488,128 | 255.91 |
| A, 47 | 6,264.34 | 6,008.79 | 255.55 | 267,966,464 | 256.26 |
| B, 0 | 6,165.59 | 5,909.06 | 256.53 | 268,988,416 | 256.25 |
| B, 47 | 6,217.71 | 5,961.53 | 256.18 | 268,626,432 | 256.09 |

The registered cell falls by 33.00 MiB more than the bar. Only that cell carries the bar.

**P5: the loss over eight steps.** Two draws per arm on placement A, as four processes in the order R T R T, under the
runner's gradient checkpointing. The largest gap between an arm T loss and an arm R loss at the same step is 0.0023
(0.002294, at step 3). Arm R's two draws differ by up to 0.0017 (0.001671), so the arms differ a little more than arm R
differs from itself, inside the bar. Arm T's two draws recorded the same eight losses. All four draws share the first
step's loss.

**Placement B put rows on all three buses**, the same counts in both arms: layer 0 had 15,139 hot, 5,799 cold and
11,830 DRAM rows; layer 47 had 15,095, 7,641 and 10,032. Placement A put all 32,768 on the hot bus.

**Binding: clean.** Every receipt records its arm's flag as read at enable time and an enable count of 48; arm R never
took the composed index and arm T took it on every call; both arms of a placement ran the same manifest, placement B's
is Amendment 1's; the ten receipts carry the same versions and the same fixture; every captured file matched its hash.

## `htg4k-l40s-1`: Ada, P1 to P5 all HELD

[Amendment 8](HTG-PREREG-AMENDMENT-8.md) registers the same reading on an L40S. It was pushed on the protected branch
`registration/htg-a8` at 16:04:10Z; the runner's log starts at 16:17:25Z. The box installed `fc0ec4eb`: Amendment 8
on Amendment 6's launch branch with `main` merged in, the same package tree and `bench/htg/` kit as
`htg4k-h100nvl-2`. This pull request brings Amendment 8 to `main`, byte-identical to that commit's. Receipts:
[`receipts/htg4k-l40s-1/`](receipts/htg4k-l40s-1/README.md).

**P1 and P2: byte-equal** in all 8 comparisons and all 16 cells, and arm R reproduced itself in every one.

| placement, layer | P3: arm T against arm R | arm R against itself | arm T against itself | P4: arm R, MiB | arm T, MiB | fall, MiB | fall under `no_grad`, MiB |
|---|---|---|---|---|---|---|---|
| A, 0 (P4's registered cell) | 4.56e-3 | 4.52e-3 | 0 | 6,165.43 | 5,908.90 | 256.53 | 256.75 |
| A, 47 | 4.36e-3 | 4.46e-3 | 0 | 6,264.56 | 6,009.05 | 255.51 | 256.42 |
| B, 0 | 4.56e-3 | 4.47e-3 | 0 | 6,166.12 | 5,908.62 | 257.50 | 256.38 |
| B, 47 | 4.36e-3 | 4.45e-3 | 0 | 6,259.72 | 6,002.99 | 256.73 | 256.65 |

- **P4:** the registered cell falls by 268,990,464 B, 32.53 MiB more than the bar.
- **P5:** the largest gap between an arm T and an arm R loss is 0.0015 (0.001497, at step 2); arm R's two draws differ
  by up to 0.0014 (0.001370). Arm T's two draws recorded the same eight losses; all four share the first step's loss.
- **The scale** reached the share at 0.01 (0.33 on layer 0, 0.25 on layer 47). **Placement B's rows**: layer 0 15,140
  hot, 5,799 cold, 11,829 DRAM; layer 47 15,116, 7,666, 9,986. **Binding: clean**, as on `htg4k-h100nvl-2`.

## `htg4k-5090-2`: Blackwell, P1 to P4 HELD, P5 VOID

[Amendment 9](HTG-PREREG-AMENDMENT-9.md) registers one RTX 5090 on the fixed code, on a machine other than
`htg4k-5090-1`'s, and says in advance that if M4 runs out of memory, P5 is VOID and P1 to P4 are read as usual. It was
pushed on `registration/htg-a9` at 16:20:46Z; the runner's log starts at 16:24:54Z. The launcher's receipt records that
the launch excluded `htg4k-5090-1`'s machine. The box installed `907c75b4`, Amendment 9 on Amendment 8's commit: the
same package tree and kit. This pull request brings Amendment 9 to `main`, byte-identical to that commit's. Receipts:
[`receipts/htg4k-5090-2/`](receipts/htg4k-5090-2/README.md).

**P1 and P2: byte-equal** in all 8 comparisons and all 16 cells, and arm R reproduced itself in every one.

| placement, layer | P3: arm T against arm R | arm R against itself | arm T against itself | P4: arm R, MiB | arm T, MiB | fall, MiB | fall under `no_grad`, MiB |
|---|---|---|---|---|---|---|---|
| A, 0 (P4's registered cell) | 4.61e-3 | 4.57e-3 | 0 | 6,163.92 | 5,908.90 | 255.01 | 255.25 |
| A, 47 | 4.39e-3 | 4.52e-3 | 0 | 6,265.96 | 6,010.34 | 255.62 | 255.45 |
| B, 0 | 4.61e-3 | 4.53e-3 | 0 | 6,166.12 | 5,908.62 | 257.50 | 256.38 |
| B, 47 | 4.39e-3 | 4.49e-3 | 0 | 6,265.65 | 6,009.44 | 256.21 | 256.65 |

- **P4:** the registered cell falls by 267,401,216 B, 31.01 MiB more than the bar.
- **P5: VOID.** All four M4 processes stopped with `torch.OutOfMemoryError` in the backward pass (`logs/step_*.log`).
  Arm R's two stopped in the warm-up step, asking for 1.86 GiB with 26.59 GiB allocated by PyTorch; arm T's two
  finished the warm-up step and stopped inside the eight measured steps, asking for 2.32 GiB with 26.45 GiB allocated.
  Each process had 30.2 GiB of the card's 31.36 GiB in use. So no draw recorded eight losses, and the reducer reads P5
  VOID: `M4: not two draws per arm of 8 losses each`. For scale, M4's training-phase peak on the H100 NVL was 29.88 GiB
  allocated in arm R and 29.62 GiB in arm T (`htg4k-h100nvl-2`).
- **Correction, 2026-12-23 (#2329): M4 ran Hugging Face's stock loss. By arithmetic and elimination, not measured, arm
  T's out-of-memory error is that loss's, so the harness's and not the default training path's.** `htg_measure.py`
  calls `enable_hybrid_train` and never installs the chunked loss (`engines/chunked_lm_loss.py`), which the
  command-line trainer and `enable_fast_train` install by default wherever the fp32 logits would reach 1 GiB.
  - Arm T's 2.32 GiB is the stock loss's fp32 logits block: 4,096 tokens x 151,936 vocabulary entries x 4 B =
    2,489,319,424 B. No padded adapter block can be that large here. The adapters are bf16, so the largest possible is
    128 experts x 4,096 rows x 2,048 x 2 B = 2.00 GiB.
  - `htg_measure.py`'s `_train_loop` keeps `out` alive through `out.loss.backward()`, and with it the stock loss's bf16
    logits, 1.16 GiB. They were there when arm R asked for 1.86 GiB with 1.18 GiB free, so arm R's failure may be the
    harness's too.
  - "Do not fit in 32 GB in either arm", at the end of this document, therefore holds for the stock loss only. This
    fixture has not been run with the chunked loss. No verdict here changes.
- **The scale** reached the share at 0.01 (0.32 on layer 0, 0.25 on layer 47). **Placement B's rows**: layer 0 15,139
  hot, 5,799 cold, 11,830 DRAM; layer 47 15,108, 7,670, 9,990. **Binding: clean** for the six processes with a receipt.
- The box exited 11 after its reducer ran, and the launcher labels the run HARNESS_ERROR (see the table above).

## `htg4k-h100nvl-1`: Hopper before the fix, placement B stopped at the CPU cap

[Amendment 5](HTG-PREREG-AMENDMENT-5.md)'s H100 NVL box. The protected branch `registration/htg-a5` was created at
14:26:46Z holding the amendment alone, and the harness change was pushed at 14:30:45Z; the runner's log starts at
14:33:17Z. The box installed `27056357c8`, whose package is `main`'s before #2207. Receipts:
[`receipts/htg4k-h100nvl-1/`](receipts/htg4k-h100nvl-1/README.md).

- **Placement B stopped.** Its first standalone process, in arm R, raised `ValueError: gnf4_gemv_nf4_grouped rejected
  the call (rc=-1)` (`logs/standalone_B_R.log`): the native CPU kernels take at most 512 groups per call, and the DRAM
  bus handed them more at 4,096 tokens (#2203). Arm T's placement B process did not start, so P1, P2 and P3 take VOID
  from the missing cells. Amendment 6 re-asked them on the fix (`htg4k-h100nvl-2` above).
- **Placement A and M4 ran.** P1: 4 of 4 comparisons equal; P2: 8 of 8 cells equal; P3: 4.76e-3 on layer 0 and 4.47e-3
  on layer 47 (arm R against itself 4.48e-3 and 4.44e-3). Those cells are HELD; the predictions are VOID.
- **P4: HELD.** One layer-0 forward on placement A falls by 269,488,128 B (257.00 MiB; 6,165.59 against 5,908.59 MiB),
  the same bytes as on `htg4k-h100nvl-2`. Layer 47 falls by 255.55 MiB.
- **P5: HELD.** The largest gap between an arm T and an arm R loss is 0.0029 (0.002895, at step 3); arm R's two draws
  differ by up to 0.0012 (0.001193). The arms differ by more than arm R differs from itself, inside the bar. Arm T's
  eight losses are the same in both draws, and the same as on `htg4k-h100nvl-2`.

## `htg4k-5090-1`: Blackwell before the fix, out of its wallclock

Amendment 5's RTX 5090 box, on the same commit as `htg4k-h100nvl-1`. Receipts:
[`receipts/htg4k-5090-1/`](receipts/htg4k-5090-1/README.md).

- **The run did not finish.** Every stage ran many times longer than the same stage on `htg4k-5090-2`: the bake took
  1,076 s against 145 s, and the four processes both boxes finished took 23 to 25 minutes each against 44 s to 2 min
  40 s, 9 to 33 times as long (`outer.log`). Most of each process's time passed while the arena entered the hybrid
  tier (16 to 23.5 minutes, against 12 to 25 seconds; the process logs). M4's first process started at 16:53:39Z, and
  the launcher's guard tore the instance down at the run's 2.5 h wallclock about 8 minutes later. The launcher records
  the run as ALARM, invalid. This is a host whose stages ran far slower, not a finding about HTG, and this document
  does not diagnose it.
- **Placement B stopped at the same CPU cap** as on `htg4k-h100nvl-1`, in arm R's first placement B process
  (`logs/standalone_B_R.log`).
- **The receipts are the launcher's incremental copy** of the box's directory at 16:53:45Z; the final fetch failed. The
  box's reducer never ran, so `htg_verdict.local.json` is `htg_reduce.py` at `main` run on the four receipts here:
  **P1 to P3 VOID, P4 HELD, P5 VOID.** Placement A's cells are HELD: 4 of 4 forward comparisons and 8 of 8 adapter
  cells equal; P3 4.61e-3 and 4.40e-3 (arm R against itself 4.50e-3 and 4.49e-3).
- **P4: HELD.** One layer-0 forward on placement A falls by 267,401,216 B (255.01 MiB), the same bytes as on
  `htg4k-5090-2`. Layer 47 falls by 254.92 MiB.

## Also recorded, with no bar

The registration did not predict the step's peak or its time. These are two draws per arm on one box each, on the three
boxes where M4 ran, and they license nothing. The ratio is arm T's median step time over arm R's, over the four
cross pairs; beside it, each arm's second draw over its first is that arm's own noise.

| box | arm R peak allocated, GiB (draw 1, draw 2) | arm T peak allocated, GiB | arm R median step, s | arm T median step, s | arm T over arm R | arm R, draw 2 over draw 1 | arm T, draw 2 over draw 1 |
|---|---|---|---|---|---|---|---|
| `htg4k-h100nvl-2` | 29.877, 29.875 | 29.625, 29.625 | 3.2892, 3.2965 | 3.1672, 3.1706 | 0.961 to 0.964 | 1.0022 | 1.0010 |
| `htg4k-l40s-1` | 29.836, 29.837 | 29.585, 29.584 | 7.6801, 7.6964 | 7.1897, 7.1927 | 0.934 to 0.937 | 1.0021 | 1.0004 |
| `htg4k-h100nvl-1` | 29.880, 29.873 | 29.625, 29.625 | 3.2898, 3.2974 | 3.1673, 3.1696 | 0.961 to 0.963 | 1.0023 | 1.0007 |

The peaks fall by 254.8 to 261.1 MiB between the arms, about the size of the copy. Arm T's two peaks are the same
number of bytes on both H100 NVL boxes and differ by 358,400 B on the L40S.

## What it licenses

By the registration and the amendments, read on each box alone:

- **Hopper, both placements: the 4,096-token reading holds.** Amendment 6: `htg4k-h100nvl-2` read P1 to P5 all HELD.
- **Hopper and Ada: the 4,096-token reading holds.** Amendment 8: `htg4k-l40s-1` read P1 to P5 all HELD.
- **Blackwell is not added.** Amendment 9 adds Blackwell only if `htg4k-5090-2` reads P1 to P5 HELD, and it read P5
  VOID. Its P1 to P4 are published as read and license nothing by themselves. By the registration, one re-ask of the
  VOID measurement may be registered by amendment, naming what made it VOID: eight training steps at this fixture do
  not fit in 32 GB in either arm.
- **Amendment 5's own clause is not met:** neither of its boxes read P1 to P5 all HELD. Its H100 NVL box was re-asked by
  Amendment 6. Its RTX 5090 box's reading stands as it reads (Amendment 9), and licenses nothing.
- **No prediction read FALSIFIED,** so nothing here must be published at full volume or carried into the default-flip
  pull request as a failure.

So the pull request proposing `tokens` as the default (#2205) may say the reading holds at 4,096 tokens on Hopper and
Ada, with both placements, as well as at 1,024 tokens on Blackwell, Hopper and Ada. No reading here moves a default.

## What it does not show

- **One model at bf16, on random token ids,** at two fixture sizes. Nothing here was read on a second model family;
  Amendment 7's families are on their own branch and are not part of this reading.
- **Blackwell at 4,096 tokens has no loss comparison.** M4 did not fit on the RTX 5090 in either arm.
- **Hopper at 4,096 tokens is one machine.** The launcher's receipts record the same machine for both H100 NVL boxes.
  Their placement A allocations and arm T's losses are the same bytes on both.
- **fp16 and fp32 were not measured on a box.** They rest on the CPU tests (`tests/test_hybrid_token_gather.py`).
- **Arm R is not reproducible at the level of the measured difference.** Its input gradient differs from itself by
  about as much as arm T differs from it, on every box. On the two H100 NVL boxes the arms' losses differ by more than
  arm R's two draws do (0.0029 against 0.0012, and 0.0023 against 0.0017), inside the bar. So P3 and P5 bound the
  difference; they do not say which arm is nearer a true value.
- **The step's peak and time were not predicted.** The table of them is a description.
- **P2's fallback could not have been met,** as at 1,024 tokens: the receipts hold hashes only, so a cell where arm R
  did not reproduce itself could not have reported both differences. It did not arise.
- **The slow host is not explained.** `htg4k-5090-1`'s timings are reported as the receipts show them.
- **Every box ran before its amendment merged.** Each amendment was pushed on a protected branch before its box
  started. Amendments 5 and 6 merged in #2212, and #2207 before it; Amendments 8 and 9 reach `main` with these
  receipts. Each box installed a branch commit whose package tree was already, or later became, `main`'s.

## Where each number comes from

Every number above was recomputed from the receipts committed here by a script separate from the reducer, and agrees
with the reducer's cells. In each box's directory:

- **P1:** `receipts/standalone_{A,B}_{R,T}.json`, `cells.<layer>.m1`: the SHA-256 of the output bytes, per evaluation
  and grad mode.
- **P2:** the same files, `cells.<layer>.m2_adapter_sha256`: per evaluation, the four adapter gradients' SHA-256.
- **P3:** arm T's `cells.<layer>.m2_ratio`; each arm's `cells.<layer>.m2_self_pair`; the share and scale under
  `scale` (also `captures/scale_{A,B}.json`).
- **P4:** `cells.<layer>.m3_grad_bytes.median` (and `.min`, `.max`), and `m3_no_grad_bytes` for the `no_grad` column.
  The bar is in `bench/htg/htg_reduce.py` (56 MiB x 4,096 / 1,024).
- **P5 and the no-bar table:** `receipts/step_{R,T}_{1,2}.json`: `losses`, `peak_allocated_bytes`, `median_step_s`.
- **Bus rows and binding:** `cells.<layer>.bus_rows`, `counters`, `flag_at_enable`, `enable_count`,
  `manifest_sha256`, `versions`, `fixture`, `captures_ok`.
- **The out-of-memory figures:** `logs/step_{R,T}_{1,2}.log` (`htg4k-5090-2`).
- **Times:** `outer.log` and the process logs; push times from GitHub's record of each `registration/htg-a*` branch.
- **Costs and launcher statuses:** the launcher's receipts, which are only in the receipt store.
