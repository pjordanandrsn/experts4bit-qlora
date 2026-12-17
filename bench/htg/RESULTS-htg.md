# HTG read: four boxes

Registered in [`HTG-PREREG.md`](HTG-PREREG.md) with [Amendment 1](HTG-PREREG-AMENDMENT-1.md), both on `main` before
box 1 started; work item #2191. The question: if hybrid training gathers each bus's rows straight from the token rows
(`E4B_HYBRID_TRAIN_GATHER=tokens`, arm T) and never builds the fp32 copy with one row per (token, expert) (`rows`, arm
R, the default), is the layer's output the same bytes, how far does the gradient to the layer input move, and how much
less does one layer's forward allocate?

**P1 to P5 all read HELD, with no VOID, on each of four boxes.** Each box's reducer wrote its verdict, and
`bench/htg/htg_reduce.py` writes the same file, byte for byte, from that box's receipts committed here.

This is the 1,024-token reading. The 4,096-token reading (Amendments 5, 6, 8 and 9) is in
[`RESULTS-htg-4k.md`](RESULTS-htg-4k.md).

Box 1, `htg-5090-1`, is read in full below. Three more boxes followed the same day, each registered by an amendment
that was pushed before its box started: the same card on another machine
([Amendment 3](HTG-PREREG-AMENDMENT-3.md)), and an H100 NVL and an L40S ([Amendment 4](HTG-PREREG-AMENDMENT-4.md)).
Their sections come after box 1's, and [one table](#the-four-boxes-side-by-side) puts the four side by side.

**Box 1, the run.**
- One rented RTX 5090 (32,607 MiB, driver 615.71.09) on an AMD Ryzen 7 5700X3D host (`forensics.txt`).
- experts4bit-qlora 0.58.1 at `575fa66b`, the commit that holds the harness, with grouped-nf4-gemm 0.51.0 at
  `30adb1bf`, torch 2.8.0+cu128 and transformers 5.18.0 (each receipt's `versions`).
- Qwen3-30B-A3B at bf16 compute, its NF4 arena baked on the box: 6,144 rows, 16.3 GB, 71 s (`summary.txt`).
- The fixture is the G5 gate runner's batch: 8 sequences of 128 random token ids, seed 1689. That is 1,024 tokens and
  8,192 (token, expert) rows per layer.
- Ten processes, each with its own receipt, on 2026-12-16. The runner's log starts at 10:38:33Z and its last process
  starts at 10:57:33Z (`outer.log`). The lane finished on the box: `HTG done: 8 of 8 measurement receipts`.
- **USD 0.473**, against Amendment 1's worst case of USD 4.10 and the USD 5 owner line on #2191. The cost and the
  teardown proof are in the launcher's receipt, which is only in the receipt store.

Receipts: [`receipts/htg-5090-1/`](receipts/htg-5090-1/README.md): `receipts/*.json` (`htg-proc/1`),
`htg_verdict.json`, `summary.txt`, `forensics.txt`, `outer.log`, the process logs.

## Box 1: the predictions

| id | prediction | bar | measured | verdict |
|---|---|---|---|---|
| P1 | the layer's forward output is the same bytes in both arms | equal | equal in all 8 comparisons | HELD |
| P2 | the adapter gradients at the layer are the same bytes | equal | equal in all 16 cells | HELD |
| P3 | the input gradient moves by a relative L2 norm of at most | 1e-2 | 4.62e-3 at most | HELD |
| P4 | one layer-0 forward allocates less, on the all-VRAM placement, by at least | 56 MiB | 64.43 MiB | HELD |
| P5 | over eight training steps, each arm T loss is within this of each arm R loss | 0.01 | 0.0049 at most | HELD |

**P1 and P2: byte-equal.** Both are read on layers 0 and 47, on both placements. P1 is read with and without
gradients; arm R's two evaluations equal each other in every cell. P2 is read on all four adapter tensors
(`gate_up_lora_A`, `gate_up_lora_B`, `down_lora_A`, `down_lora_B`); arm R's three evaluations reproduce each other,
and both of arm T's equal them. Comparisons are SHA-256 of the raw bytes.

**P3: the input gradient.** The ratio is the largest `||gT - gR|| / ||gR||` over arm T's two evaluations and arm R's
three. Beside it is each arm against itself.

| placement, layer | arm T against arm R | arm R against itself | arm T against itself |
|---|---|---|---|
| A, 0 | 4.62e-3 | 4.52e-3 | 0 |
| A, 47 | 4.42e-3 | 4.27e-3 | 0 |
| B, 0 | 4.61e-3 | 4.40e-3 | 0 |
| B, 47 | 4.38e-3 | 4.39e-3 | 0 |

Arm R does not reproduce its own input gradient, and the difference between the arms is the size of arm R's difference
from itself. Arm T reproduced its own exactly. The `B` scale reached the registered share at the first scale tried,
0.01: the gate_up delta's share of the input gradient was 0.33 on layer 0 and 0.25 on layer 47, on both placements.

**P4: the allocation of one layer forward.** Median allocated bytes over 20 calls, above the level at entry. In every
cell the 20 calls gave one value. The copy that arm T does not build is 64 MiB (8,192 x 2,048 x 4 B).

| placement, layer | arm R, MiB | arm T, MiB | fall, MiB | fall under `no_grad`, MiB |
|---|---|---|---|---|
| A, 0 (the registered cell) | 1,507.73 | 1,443.30 | 64.43 | 64.16 |
| A, 47 | 1,396.38 | 1,332.53 | 63.85 | 64.06 |
| B, 0 | 1,506.96 | 1,443.77 | 63.20 | 63.97 |
| B, 47 | 1,411.31 | 1,346.29 | 65.02 | 64.24 |

Only the first row carries the bar. The others are reported without one.

**P5: the loss over eight steps.** Two draws per arm on the all-VRAM placement, as four processes in the order R T R
T, under the runner's gradient checkpointing. The largest difference between an arm T loss and an arm R loss at the
same step is 0.0049. Arm R's two draws differ from each other by up to 0.0063. Arm T's two draws recorded the same
eight losses, equal to the last digit. All four draws share the first step's loss.

**Placement B put rows on all three buses** on both measured layers, the same counts in both arms: layer 0 had 3,807
hot, 1,448 cold and 2,937 DRAM rows; layer 47 had 3,733, 1,765 and 2,694. Placement A put all 8,192 on the hot bus.

**Binding: clean.** Every receipt records its arm's flag as read at enable time and an enable count of 48. Arm R never
took the composed index and arm T took it on every call. Both arms of a placement ran the same manifest, placement B's
is the one Amendment 1 hashes, and all ten receipts carry the same versions. Every captured file matched its hash.

## Box 1: also recorded, with no bar

The registration did not predict the step's peak or its time. These are two draws per arm on one box, and they license
nothing.

| arm | training-phase peak allocated, GiB (draw 1, draw 2) | median step, s (draw 1, draw 2) |
|---|---|---|
| R | 22.748, 22.748 | 1.0849, 1.0850 |
| T | 22.681, 22.681 | 1.0646, 1.0645 |

Arm R's two peaks differ by 115,200 B; arm T's are the same number of bytes.

## Amendment 3: the same card on another machine (`htg-5090-2`)

One box on one machine cannot separate the change from that machine, so [Amendment 3](HTG-PREREG-AMENDMENT-3.md)
registers one more RTX 5090 box. It was pushed on the protected branch `registration/htg-a3` at 13:21:22Z on
2026-12-16 (GitHub's record of the branch). The box's runner log starts at 13:22:59Z.

- **The kit and the pins are box 1's.** The box installed experts4bit-qlora at `c8a5ca10`, the `main` commit the
  amendment was written on. Its package and its `bench/htg/` kit are byte-identical to `575fa66b`'s. The kernel
  package, the model revision, the fixture, the ten processes and the reducer are the same.
- **Another machine.** An AMD EPYC 7K62 host on driver 595.91.07, where box 1 was an AMD Ryzen 7 5700X3D on
  615.71.09. The launcher's receipt records this box on machine 152440 and box 1 on machine 34018, and that this
  launch excluded box 1's machine.
- **P1 to P5 all HELD, with no VOID.** Binding is clean, as on box 1.
- **USD 0.525**, which with box 1 is USD 0.998 of the USD 5 owner line on #2191.

Receipts: [`receipts/htg-5090-2/`](receipts/htg-5090-2/README.md).

## Amendment 4: two other architectures (`htg-h100nvl-1`, `htg-l40s-1`)

Boxes 1 and 2 are Blackwell (sm_120). [Amendment 4](HTG-PREREG-AMENDMENT-4.md) registers one H100 NVL (Hopper, sm_90)
and one L40S (Ada, sm_89). It was pushed on the protected branch `registration/htg-a4` at 13:33:27Z. The runner logs
start at 13:41:56Z on the H100 NVL and 13:43:29Z on the L40S.

- **The same kit, pins and commit as box 2.**
- **Both read P1 to P5 all HELD, with no VOID.** Binding is clean on both.
- **The routing is computed on the card.** The fixture is the same token ids, but placement B's row counts differ a
  little by architecture: layer 47 has 3,733 hot rows on both RTX 5090s, 3,745 on the H100 NVL and 3,746 on the L40S.
  Every bus has rows on every box.
- **USD 1.452** for the H100 NVL and **USD 0.645** for the L40S. Amendment 4 wrote the H100 NVL's worst case as USD
  8.10, at 2.60 USD/h. No offer was at that rate, and an owner line on #2191 raised the box's ceiling to 3.50 USD/h,
  a worst case of USD 10.35, before it started. The L40S's worst case was USD 4.10.

Receipts: [`receipts/htg-h100nvl-1/`](receipts/htg-h100nvl-1/README.md),
[`receipts/htg-l40s-1/`](receipts/htg-l40s-1/README.md).

## The four boxes side by side

Each box is read alone, against the registration's bars. P3 and P4 have four cells per box: layers 0 and 47 on
placements A and B.

| | `htg-5090-1` | `htg-5090-2` | `htg-h100nvl-1` | `htg-l40s-1` |
|---|---|---|---|---|
| registered by | the registration, Amendment 1 | Amendment 3 | Amendment 4 | Amendment 4 |
| GPU | RTX 5090 | RTX 5090 | H100 NVL | L40S |
| architecture | Blackwell, sm_120 | Blackwell, sm_120 | Hopper, sm_90 | Ada, sm_89 |
| host | AMD Ryzen 7 5700X3D, machine 34018 | AMD EPYC 7K62, machine 152440 | AMD EPYC 9V84 | Intel Xeon w9-3595X |
| driver | 615.71.09 | 595.91.07 | 620.70.06 | 595.99.02 |
| P1, forward bytes, 8 comparisons | equal | equal | equal | equal |
| P2, adapter gradient bytes, 16 cells | equal | equal | equal | equal |
| P3, arm T against arm R, largest cell (bar 1e-2) | 4.62e-3 | 4.64e-3 | 4.72e-3 | 4.57e-3 |
| P3, smallest cell | 4.38e-3 | 4.39e-3 | 4.44e-3 | 4.36e-3 |
| arm R against itself, largest cell | 4.52e-3 | 4.46e-3 | 4.57e-3 | 4.56e-3 |
| arm R against itself, smallest cell | 4.27e-3 | 4.29e-3 | 4.45e-3 | 4.46e-3 |
| arm T against itself, every cell | 0 | 0 | 0 | 0 |
| P4, fall on layer 0, placement A, MiB (bar 56) | 64.43 | 63.80 | 65.59 | 63.03 |
| fall in the other three cells, MiB (no bar) | 63.20 to 65.02 | 64.13 to 64.94 | 63.90 to 64.12 | 62.14 to 64.23 |
| P5, largest gap between an arm T and an arm R loss (bar 0.01) | 0.0049 | 0.0050 | 0.0044 | 0.0060 |
| arm R's two draws, largest gap | 0.0063 | 0.0079 | 0.0051 | 0.0040 |
| arm T's two draws | the same losses | the same losses | the same losses | the same losses |
| verdict, P1 to P5 | all HELD | all HELD | all HELD | all HELD |
| cost, USD | 0.473 | 0.525 | 1.452 | 0.645 |

The machine ids are given for the two RTX 5090 boxes only, because that reading is a replication on another machine.
The four boxes cost USD 3.095 together.

## Boxes 2 to 4: also recorded, with no bar

As on box 1: two draws per arm on one box each, not predicted, and they license nothing.

| box | arm R peak allocated, GiB (draw 1, draw 2) | arm T peak allocated, GiB | arm R median step, s | arm T median step, s |
|---|---|---|---|---|
| `htg-5090-2` | 22.743, 22.756 | 22.675, 22.675 | 1.1701, 1.1684 | 1.1476, 1.1465 |
| `htg-h100nvl-1` | 22.792, 22.790 | 22.730, 22.730 | 1.1810, 1.1883 | 1.1643, 1.1653 |
| `htg-l40s-1` | 22.747, 22.744 | 22.679, 22.679 | 1.8105, 1.8121 | 1.7327, 1.7329 |

On every box arm T's two peaks are the same number of bytes.

## What it licenses

- By the registration, with P1 to P5 all HELD on box 1: `tokens` may be proposed as the default in a separate pull
  request that cites the receipt.
- By Amendment 3, with box 2 all HELD: that pull request may cite both boxes.
- By Amendment 4, with both of its boxes all HELD: it may say the reading holds on Blackwell, Hopper and Ada.
  Blackwell was read on two machines.

No reading here moves a default. That is the separate pull request's change.

## What it does not show

- **One model at bf16.** Four boxes on three GPU architectures, each read once. Nothing here was read on a second
  model family.
- **A fixture, not text.** The batch is random token ids at 1,024 tokens. The routing it produces is the row counts
  above.
- **fp16 and fp32 were not measured on a box.** They rest on the CPU tests (`tests/test_hybrid_token_gather.py`).
- **The step's peak and time were not predicted.** The two tables of them are descriptions.
- **Arm R is not reproducible at the level of the measured difference.** On every box its input gradient differs
  from itself by about as much as arm T differs from it. On three boxes its losses differ between draws by more than
  the arms differ; on the L40S the arms differ by more. So P3 and P5 bound the difference; they do not say which arm
  is nearer a true value.
- **P2's fallback could not have been met.** The registration says a cell where arm R does not reproduce itself is
  UNTESTED "with both differences reported". The receipts hold hashes only, so no difference could have been reported.
  It did not arise: arm R reproduced every adapter gradient.
- **The kernel package is e4b CI's pin**, `30adb1bf`, as Amendment 1 says, not the commit the registration's kernel
  line citations were read from.
- **Boxes 2 to 4 ran before their amendments merged.** Each amendment was pushed on a protected branch first, and
  reaches `main` together with these receipts. The boxes installed a `main` commit, not the amendment's own commit:
  the amendment adds one document to it.
