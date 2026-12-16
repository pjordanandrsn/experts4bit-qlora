# HTG read: `htg-5090-1`

Registered in [`HTG-PREREG.md`](HTG-PREREG.md) with [Amendment 1](HTG-PREREG-AMENDMENT-1.md), both on `main` before the
box started; work item #2191. The question: if hybrid training gathers each bus's rows straight from the token rows
(`E4B_HYBRID_TRAIN_GATHER=tokens`, arm T) and never builds the fp32 copy with one row per (token, expert) (`rows`, arm
R, the default), is the layer's output the same bytes, how far does the gradient to the layer input move, and how much
less does one layer's forward allocate?

**P1 to P5 all read HELD, with no VOID.** The box's reducer wrote that verdict, and `bench/htg/htg_reduce.py` writes
the same file, byte for byte, from the receipts committed here.

**The run.**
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

## The predictions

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

## Also recorded, with no bar

The registration did not predict the step's peak or its time. These are two draws per arm on one box, and they license
nothing.

| arm | training-phase peak allocated, GiB (draw 1, draw 2) | median step, s (draw 1, draw 2) |
|---|---|---|
| R | 22.748, 22.748 | 1.0849, 1.0850 |
| T | 22.681, 22.681 | 1.0646, 1.0645 |

Arm R's two peaks differ by 115,200 B; arm T's are the same number of bytes.

## What it licenses

By the registration, with P1 to P5 all HELD: `tokens` may be proposed as the default in a separate pull request that
cites this receipt. This pull request does not change the default. `E4B_HYBRID_TRAIN_GATHER` stays opt-in at `rows`.

## What it does not show

- **One box, one host, one model at bf16.** Nothing here was read on a second card or a second family.
- **A fixture, not text.** The batch is random token ids at 1,024 tokens. The routing it produces is the row counts
  above.
- **fp16 and fp32 were not measured on a box.** They rest on the CPU tests (`tests/test_hybrid_token_gather.py`).
- **The step's peak and time were not predicted.** The table above is a description.
- **Arm R is not reproducible at the level of the measured difference.** Its input gradient differs from itself by
  about as much as arm T differs from it, and its losses differ between draws by more than the arms differ. So P3 and
  P5 bound the difference; they do not say which arm is nearer a true value.
- **P2's fallback could not have been met.** The registration says a cell where arm R does not reproduce itself is
  UNTESTED "with both differences reported". The receipts hold hashes only, so no difference could have been reported.
  It did not arise: arm R reproduced every adapter gradient.
- **The kernel package is e4b CI's pin**, `30adb1bf`, as Amendment 1 says, not the commit the registration's kernel
  line citations were read from.
