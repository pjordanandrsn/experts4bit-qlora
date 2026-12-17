# HTG on three more families: OLMoE, Mixtral and Qwen3.6

Registered in [`HTG-PREREG.md`](HTG-PREREG.md) with [Amendment 1](HTG-PREREG-AMENDMENT-1.md), Amendment 5's 4,096-token
fixture ([Amendment 5](HTG-PREREG-AMENDMENT-5.md)), [Amendment 7](HTG-PREREG-AMENDMENT-7.md), which registered the
families, and Amendments [10](HTG-PREREG-AMENDMENT-10.md), [11](HTG-PREREG-AMENDMENT-11.md),
[12](HTG-PREREG-AMENDMENT-12.md), [13](HTG-PREREG-AMENDMENT-13.md), [14](HTG-PREREG-AMENDMENT-14.md) and
[15](HTG-PREREG-AMENDMENT-15.md), which named replacement boxes and re-asks; work item #2191. Qwen3-30B-A3B's 1,024-token
reading is [`RESULTS-htg.md`](RESULTS-htg.md); its 4,096-token reading is #2216's.

The question is the registration's: if hybrid training gathers each tier's rows straight from the token rows
(`E4B_HYBRID_TRAIN_GATHER=tokens`, arm T) and never builds the fp32 copy with one row per (token, expert) (`rows`, arm
R, the default), is the layer's output the same bytes (P1), are the adapter gradients the same bytes (P2), how far does
the gradient to the layer input move (P3, bar 1e-2), how much less does one layer's forward allocate (P4, bar 7/8 of the
copy), and do eight training steps' losses agree (P5, bar 0.01)? Amendment 7 asks it of
`allenai/OLMoE-1B-7B-0924-Instruct` (16 layers, 64 experts, top-8), `mistralai/Mixtral-8x7B-Instruct-v0.1` (32
layers, 8 experts, top-2) and `Qwen/Qwen3.6-35B-A3B` (40 layers, 256 experts, top-8), each at bf16, at 1,024 and at
4,096 random token ids. Its P4 bars are 56 MiB (OLMoE, Qwen3.6) and 28 MiB (Mixtral) at 1,024 tokens, and 224 MiB and
112 MiB at 4,096.

## The reading

- **OLMoE: at 4,096 tokens P1 to P5 all read HELD, on an RTX 5090 and on an L40S.** At 1,024 tokens P1 to P4 read HELD
  and P5 UNTESTED on both cards: arm R's own two draws differ by 0.0123 and 0.0119, above P5's bar, so the reference
  cannot resolve it.
- **Mixtral: P1 to P4 read HELD and P5 FALSIFIED on all four boxes that measured it.** At 1,024 tokens on an L40S
  (two boxes on two hosts, the same bytes on both), arm T's loss leaves arm R's by 0.0430 at step 8; on an H100 NVL by
  0.3844 at step 8. At 4,096 tokens on an H100 NVL, by 0.0137 at step 8. In every one each arm repeats its own eight
  losses exactly, so the gap is the arms' difference, not noise.
- **Qwen3.6: at 4,096 tokens P1 to P5 all read HELD on an H100 NVL** (Amendment 14's re-ask). On an L40S at 4,096
  tokens P1 to P4 read HELD and P5 VOID: no training step fit in the card's memory, in either arm. At 1,024 tokens on an
  RTX 5090 P1 to P4 read HELD and P5 UNTESTED (arm R's own draws differ by 0.0830).
- **P1 never read FALSIFIED.** In every cell of every box the layer's output with arm T is the same bytes as with arm
  R, and so are the four adapter gradients (P2). One layer-0 forward allocates 63.34 to 64.06 MiB less at 1,024 tokens
  on OLMoE and Qwen3.6, 31.52 MiB on Mixtral, and 255.71 to 256.44 MiB (Mixtral 127.56) at 4,096.
- **Each verdict file is reproduced.** `bench/htg/htg_reduce.py`, the same bytes at `main` after this merge and at
  every box's launch commit, writes each box's `htg_verdict.json` byte for byte from the receipts and the staged
  `htg_family.env` committed here.
- **Four boxes read nothing:** two were refused at the launcher's pre-flight with nothing installed, and two stopped in
  the model download on the kit before Amendment 13's fix. They are recorded below and license nothing.

## Read each box alone: the adapters differ between card models

**No number here is compared across card models.** HTG's kit sets each adapter's starting values with
`torch.manual_seed` and a random fill on the GPU (`_reinit_adapters` and M2's `B` draw in `htg_measure.py`). A CUDA
random fill's values depend on how many multiprocessors the card has (an L40S has 142, an H100 NVL 132, an RTX 5090
170), so boxes on different card models trained from different adapters. The receipts show it: the adapter hashes
(`a_sha256`, `b_base_sha256`) are the same on every box of one card model, across hosts, drivers and token counts, and
differ between card models. Each verdict compares arm T with arm R on one box, where both arms start from the same
adapters, so the verdicts are unaffected. A comparison of Mixtral's losses, or of the size of its P5 gap, across the
L40S and the H100 NVL is **CONFOUNDED** by adapter initialisation: such a difference cannot be told apart from the
different starting adapters, so none is drawn here, and no claims row rests on one.

## The boxes side by side

Each box is read alone, against the registration's bars and Amendment 7's P4 bar for its family and fixture. P1 counts
the forward comparisons (with and without gradients) that were byte-equal, P2 the adapter-gradient cells; P3 gives the
largest arm T against arm R ratio over four cells (layers 0 and the last, placements A and B) and, in brackets, the
largest arm R against itself; P4 is the registered cell's fall, placement A, layer 0, with its bar; P5 gives the
largest gap between an arm T and an arm R loss over eight steps and, in brackets, arm R's own largest gap.

| box | family | tokens | card | registered by | P1 | P2 | P3 (bar 1e-2) | P4, MiB (bar) | P5 (bar 0.01) | cost, USD (worst case) | driver | host |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `htg-olmoe-5090-1` | OLMoE | 1,024 | RTX 5090 (Blackwell) | Amendment 7 | HELD, 8 of 8 | HELD, 16 of 16 | HELD, 4.71e-3 (4.59e-3) | HELD, 64.06 (56) | **UNTESTED**, arm R 0.0123 | 0.317 (4.10) | 615.71.09 | AMD EPYC 7713, 504 GiB |
| `htg-olmoe-l40s-1` | OLMoE | 1,024 | L40S (Ada) | Amendment 15 | HELD, 8 of 8 | HELD, 16 of 16 | HELD, 4.60e-3 (4.65e-3) | HELD, 64.06 (56) | **UNTESTED**, arm R 0.0119 | 0.29 (4.10) | 580.178.04 | Intel Xeon Platinum 8558, 2,015 GiB |
| `htg4k-olmoe-5090-1` | OLMoE | 4,096 | RTX 5090 (Blackwell) | Amendment 7 | HELD, 8 of 8 | HELD, 16 of 16 | HELD, 4.66e-3 (4.63e-3) | HELD, 256.25 (224) | HELD, 0.0029 (0.0017) | 0.266 (4.10) | 615.71.09 | AMD Ryzen Threadripper 3960X, 252 GiB |
| `htg4k-olmoe-l40s-1` | OLMoE | 4,096 | L40S (Ada) | Amendment 15 | HELD, 8 of 8 | HELD, 16 of 16 | HELD, 4.60e-3 (4.59e-3) | HELD, 256.25 (224) | HELD, 0.0016 (0.0022) | 0.358 (4.10) | 595.91.07 | Intel Xeon Platinum 8558, 2,016 GiB |
| `htg-mixtral-l40s-1` | Mixtral | 1,024 | L40S (Ada) | Amendment 7 | HELD, 8 of 8 | HELD, 16 of 16 | HELD, 3.37e-3 (0) | HELD, 31.52 (28) | **FALSIFIED**, 0.0430 at step 8 (0) | 0.463 (4.50) | 610.57.04 | Intel Xeon Gold 6430, 503 GiB |
| `htg-mixtral-l40s-2` | Mixtral | 1,024 | L40S (Ada), another host | Amendment 15 | HELD, 8 of 8 | HELD, 16 of 16 | HELD, 3.37e-3 (0) | HELD, 31.52 (28) | **FALSIFIED**, 0.0430 at step 8 (0) | 1.031 (4.50) | 595.112.07 | Intel Xeon w9-3495X, 503 GiB |
| `htg-mixtral-h100nvl-1` | Mixtral | 1,024 | H100 NVL (Hopper) | Amendment 15 | HELD, 8 of 8 | HELD, 16 of 16 | HELD, 3.37e-3 (0) | HELD, 31.52 (28) | **FALSIFIED**, 0.3844 at step 8 (0) | 1.569 (10.75) | 595.91.07 | AMD EPYC 9534, 1,512 GiB |
| `htg4k-mixtral-h100nvl-5` | Mixtral | 4,096 | H100 NVL (Hopper) | Amendment 13 | HELD, 8 of 8 | HELD, 16 of 16 | HELD, 3.35e-3 (0) | HELD, 127.56 (112) | **FALSIFIED**, 0.0137 at step 8 (0) | 2.955 (10.75) | 595.112.07 | Intel Xeon Gold 6438M, 377 GiB |
| `htg-qwen36-5090-1` | Qwen3.6 | 1,024 | RTX 5090 (Blackwell) | Amendment 7 | HELD, 8 of 8 | HELD, 16 of 16 | HELD, 4.77e-3 (4.66e-3) | HELD, 63.34 (56) | **UNTESTED**, arm R 0.0830 | 1.163 (4.10) | 615.71.09 | AMD EPYC 7713, 504 GiB |
| `htg4k-qwen36-l40s-2` | Qwen3.6 | 4,096 | L40S (Ada) | Amendment 10 | HELD, 8 of 8 | HELD, 16 of 16 | HELD, 4.70e-3 (4.76e-3) | HELD, 256.44 (224) | **VOID**, no step fit | 1.178 (4.10) | 580.178.04 | Intel Xeon Platinum 8558, 2,015 GiB |
| `htg4k-qwen36-h100nvl-1` | Qwen3.6 | 4,096 | H100 NVL (Hopper) | Amendment 14 | HELD, 8 of 8 | HELD, 16 of 16 | HELD, 4.85e-3 (4.70e-3) | HELD, 255.71 (224) | HELD, 0.0043 (0.0052) | 1.472 (10.35) | 595.91.07 | AMD EPYC 9534, 1,512 GiB |

The host column is the CPU model and the memory `forensics.txt` records. Every box ran experts4bit-qlora 0.58.1 at its
launch commit, grouped-nf4-gemm 0.51.0 at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128 and
transformers 5.18.0, with bitsandbytes 0.50.2 (`versions.txt`, in the store). The eleven boxes cost USD 11.062.

The four boxes that read nothing:

| box | registered by | what happened | launcher | cost, USD (worst case) |
|---|---|---|---|---|
| `htg4k-qwen36-l40s-1` | Amendment 7 | refused at the launcher's pre-flight: the host's model-hub download rate read 11.6 MB/s against the 20 MB/s gate; nothing installed | NOT_RUN | 0.039 (4.10) |
| `htg4k-mixtral-h100nvl-1` | Amendment 7 | stopped in the model download (14 of 26 files), `TypeError: process() takes no keyword arguments`; box exit 10 | HARNESS_ERROR | 0.845 (10.75) |
| `htg4k-mixtral-h100nvl-2` | Amendment 11 | refused at the launcher's pre-flight: 25 GB of free disk against the 110 GB the check requires; nothing installed | NOT_RUN | 0.005 (10.75) |
| `htg4k-mixtral-h100nvl-3` | Amendment 12 | stopped in the model download at the same point with the same error, on another host; box exit 10 | HARNESS_ERROR | 0.759 (10.75) |

They cost USD 1.648, so the fifteen boxes here cost USD 12.71. `htg4k-mixtral-h100nvl-4`, which Amendment 12 reserved
for a pre-flight refusal of `-3`, was never rented: `-3` ran and failed in the download, and Amendment 13 records `-4`
as unused. Three more family boxes, registered by Amendments 16 and 17 on their own protected branches, are not part of
this reading; they come with those amendments.

## OLMoE

### `htg4k-olmoe-5090-1` and `htg4k-olmoe-l40s-1`: 4,096 tokens, P1 to P5 all HELD

Amendment 7's box on an RTX 5090, and Amendment 15's on an L40S. Receipts:
[`receipts/htg4k-olmoe-5090-1/`](receipts/htg4k-olmoe-5090-1/README.md),
[`receipts/htg4k-olmoe-l40s-1/`](receipts/htg4k-olmoe-l40s-1/README.md).

**P1 and P2: byte-equal** on both boxes, in all 8 forward comparisons and all 16 adapter-gradient cells; arm R
reproduced its own forward and its own adapter gradients in every one.

| box, placement, layer | P3: arm T against arm R | arm R against itself | arm T against itself | P4: arm R, MiB | arm T, MiB | fall, MiB | fall under `no_grad`, MiB |
|---|---|---|---|---|---|---|---|
| 5090, A, 0 (P4's registered cell) | 4.66e-3 | 4.63e-3 | 0 | 4,660.25 | 4,404.00 | 256.25 | 384.25 |
| 5090, A, 15 | 4.59e-3 | 4.59e-3 | 0 | 3,981.21 | 3,725.91 | 255.29 | 384.25 |
| 5090, B, 0 | 4.63e-3 | 4.59e-3 | 0 | 4,660.25 | 4,404.00 | 256.25 | 384.25 |
| 5090, B, 15 | 4.58e-3 | 4.63e-3 | 0 | 3,982.07 | 3,726.53 | 255.54 | 384.25 |
| L40S, A, 0 (P4's registered cell) | 4.60e-3 | 4.57e-3 | 0 | 4,660.25 | 4,404.00 | 256.25 | 384.25 |
| L40S, A, 15 | 4.56e-3 | 4.57e-3 | 0 | 3,980.34 | 3,724.09 | 256.25 | 384.25 |
| L40S, B, 0 | 4.59e-3 | 4.59e-3 | 0 | 4,660.25 | 4,404.00 | 256.25 | 384.25 |
| L40S, B, 15 | 4.55e-3 | 4.55e-3 | 0 | 3,982.93 | 3,727.15 | 255.79 | 384.25 |

- **P4:** on both cards the registered cell falls by 268,697,600 B, 32.25 MiB more than the 224 MiB bar. In every cell
  the 20 calls gave one value.
- **P5:** the largest gap between an arm T and an arm R loss is 0.0029 (0.002896, at step 6) on the RTX 5090 and 0.0016
  (0.001590, at step 7) on the L40S; arm R's two draws differ by up to 0.0017 and 0.0022. Arm T's two draws recorded the
  same eight losses on each box, and all four draws share the first step's loss.
- **The scale** reached the registered share at the first scale tried, 0.01 (0.48 on layer 0, 0.42 on layer 15).
  **Placement B** put rows on all three of its tiers in both arms: on the RTX 5090, layer 0 had 13,697 hot, 12,251 cold
  and 6,820 DRAM rows and layer 15 18,035, 6,538 and 8,195; on the L40S 13,698, 12,249, 6,821 and 18,030, 6,549, 8,189.
- **Binding: clean** on both. Every receipt records its arm's flag as read at enable time and an enable count of 16;
  arm R never took the composed index and arm T took it on every call; both arms of a placement ran the same manifest,
  placement B's is OLMoE's (`ae58a767`); the ten receipts carry the same versions, the same fixture and the same family
  block (`olmoe`, the pinned revision, 64 experts, top-8, hidden 2,048); every captured file matched its hash.

### `htg-olmoe-5090-1` and `htg-olmoe-l40s-1`: 1,024 tokens, P1 to P4 HELD, P5 UNTESTED

Amendment 7's box on an RTX 5090, and Amendment 15's on an L40S. Receipts:
[`receipts/htg-olmoe-5090-1/`](receipts/htg-olmoe-5090-1/README.md),
[`receipts/htg-olmoe-l40s-1/`](receipts/htg-olmoe-l40s-1/README.md).

**P1 and P2: byte-equal** on both, in all 8 comparisons and all 16 cells, and arm R reproduced itself in every one.

| box, placement, layer | P3: arm T against arm R | arm R against itself | arm T against itself | P4: arm R, MiB | arm T, MiB | fall, MiB | fall under `no_grad`, MiB |
|---|---|---|---|---|---|---|---|
| 5090, A, 0 (P4's registered cell) | 4.71e-3 | 4.59e-3 | 0 | 1,197.43 | 1,133.37 | 64.06 | 96.06 |
| 5090, A, 15 | 4.62e-3 | 4.52e-3 | 0 | 986.35 | 922.29 | 64.06 | 94.99 |
| 5090, B, 0 | 4.61e-3 | 4.28e-3 | 0 | 1,197.43 | 1,133.37 | 64.06 | 96.06 |
| 5090, B, 15 | 4.60e-3 | 4.39e-3 | 0 | 976.17 | 912.11 | 64.06 | 93.56 |
| L40S, A, 0 (P4's registered cell) | 4.60e-3 | 4.65e-3 | 0 | 1,197.43 | 1,133.37 | 64.06 | 96.06 |
| L40S, A, 15 | 4.57e-3 | 4.60e-3 | 0 | 973.02 | 908.96 | 64.06 | 93.10 |
| L40S, B, 0 | 4.60e-3 | 4.61e-3 | 0 | 1,197.43 | 1,133.37 | 64.06 | 96.06 |
| L40S, B, 15 | 4.56e-3 | 4.62e-3 | 0 | 974.55 | 910.49 | 64.06 | 93.33 |

- **P4:** on both cards the registered cell falls by 67,174,400 B, 8.06 MiB more than the 56 MiB bar.
- **P5: UNTESTED.** Arm R's two draws differ by up to 0.0123 (0.012280, at step 8) on the RTX 5090 and 0.0119
  (0.011873, at step 7) on the L40S, above the 0.01 bar, so by the registration the reference cannot resolve it. Arm T's
  two draws recorded the same eight losses on each box. For the record, the largest gap between an arm T and an arm R
  loss is 0.0121 and 0.0132.
- **The scale** reached the share at 0.01 (0.487 and 0.486 on layer 0, 0.425 on layer 15). **Placement B's rows**: on
  the RTX 5090 layer 0 3,414 hot, 3,124 cold, 1,654 DRAM and layer 15 4,423, 1,658, 2,111; on the L40S 3,412, 3,125,
  1,655 and 4,418, 1,661, 2,113. **Binding: clean** on both, as at 4,096 tokens.

## Mixtral

### `htg-mixtral-l40s-1` and `htg-mixtral-l40s-2`: 1,024 tokens on Ada, P1 to P4 HELD, P5 FALSIFIED

Amendment 7's L40S box, and Amendment 15's second L40S on another host. The launcher's receipts record different
machines, and the boxes ran different drivers (610.57.04 and 595.112.07) on different CPUs. Every field of their ten
receipts other than the versions block and the step times is the same on both: the output and gradient hashes, the
allocations, the losses. Receipts: [`receipts/htg-mixtral-l40s-1/`](receipts/htg-mixtral-l40s-1/README.md),
[`receipts/htg-mixtral-l40s-2/`](receipts/htg-mixtral-l40s-2/README.md).

**P1 and P2: byte-equal** in all 8 comparisons and all 16 cells, on both boxes.

| placement, layer (both boxes) | P3: arm T against arm R | arm R against itself | arm T against itself | P4: arm R, MiB | arm T, MiB | fall, MiB | fall under `no_grad`, MiB |
|---|---|---|---|---|---|---|---|
| A, 0 (P4's registered cell) | 3.37e-3 | 0 | 0 | 1,016.54 | 985.02 | 31.52 | 48.02 |
| A, 31 | 3.32e-3 | 0 | 0 | 988.90 | 956.88 | 32.02 | 48.02 |
| B, 0 | 3.34e-3 | 0 | 0 | 1,016.54 | 984.84 | 31.70 | 48.02 |
| B, 31 | 3.27e-3 | 0 | 0 | 988.06 | 956.04 | 32.02 | 48.02 |

- **P4:** the registered cell falls by 33,046,528 B, 3.52 MiB more than the 28 MiB bar.
- **P5: FALSIFIED.** Arm R's two draws recorded the same eight losses, and so did arm T's: on Mixtral each arm repeats
  itself exactly. The arms agree on steps 1 and 2 and then part: the largest gap at each step is 0, 0, 0.0011, 0.0010,
  0.0102, 0.0264, 0.0020 and 0.0430 (0.043026, at step 8, arm R 5.7880 against arm T 5.8310). Steps 5, 6 and 8 are
  above the bar.
- **The scale** reached the share at 0.01 (0.60 on layer 0, 0.67 on layer 31). **Placement B** put rows on all three
  tiers: layer 0 1,252 hot, 219 cold, 577 DRAM; layer 31 924, 442, 682. Amendment 7 named this family's placement B,
  with two experts on each of its DRAM and NVMe tiers, as the likeliest to leave a tier empty; it did not.
- **Binding: clean**, with an enable count of 32 and Mixtral's placement B (`577f1e46`).

### `htg-mixtral-h100nvl-1`: 1,024 tokens on Hopper, P1 to P4 HELD, P5 FALSIFIED

Amendment 15's H100 NVL box. Receipts: [`receipts/htg-mixtral-h100nvl-1/`](receipts/htg-mixtral-h100nvl-1/README.md).

**P1 and P2: byte-equal** in all 8 comparisons and all 16 cells.

| placement, layer | P3: arm T against arm R | arm R against itself | arm T against itself | P4: arm R, MiB | arm T, MiB | fall, MiB | fall under `no_grad`, MiB |
|---|---|---|---|---|---|---|---|
| A, 0 (P4's registered cell) | 3.37e-3 | 0 | 0 | 1,016.54 | 985.02 | 31.52 | 48.02 |
| A, 31 | 3.32e-3 | 0 | 0 | 985.65 | 953.63 | 32.02 | 48.02 |
| B, 0 | 3.34e-3 | 0 | 0 | 1,016.54 | 985.03 | 31.52 | 48.02 |
| B, 31 | 3.28e-3 | 0 | 0 | 988.06 | 955.67 | 32.39 | 48.39 |

- **P4:** the registered cell falls by 33,046,528 B, 3.52 MiB more than the bar.
- **P5: FALSIFIED.** Each arm's two draws recorded the same eight losses. The arms agree on steps 1 and 2; the largest
  gap at each step is then 0.0042, 0.0044, 0.0438, 0.0896, 0.0570 and 0.3844 (0.384372, at step 8, arm R 5.6000
  against arm T 5.9843). Steps 5 to 8 are above the bar.
- **The scale** reached the share at 0.01 (0.60 on layer 0, 0.72 on layer 31). **Placement B's rows**: layer 0 1,252
  hot, 219 cold, 577 DRAM; layer 31 923, 459, 666. **Binding: clean.**

### `htg4k-mixtral-h100nvl-5`: 4,096 tokens on Hopper, P1 to P4 HELD, P5 FALSIFIED

Amendment 13's box, on the kit with its download fix: the box installed brotli 1.2.1, decoded a `br` body through
httpx2 2.18.1 before the fetch, and fetched the model on its first attempt (`summary.txt`). It takes Amendment 7's
`htg4k-mixtral-h100nvl-1` reading. The launcher's receipts record a machine other than those of `-1`, `-2` and `-3`.
Receipts: [`receipts/htg4k-mixtral-h100nvl-5/`](receipts/htg4k-mixtral-h100nvl-5/README.md).

**P1 and P2: byte-equal** in all 8 comparisons and all 16 cells.

| placement, layer | P3: arm T against arm R | arm R against itself | arm T against itself | P4: arm R, MiB | arm T, MiB | fall, MiB | fall under `no_grad`, MiB |
|---|---|---|---|---|---|---|---|
| A, 0 (P4's registered cell) | 3.35e-3 | 0 | 0 | 4,050.38 | 3,922.82 | 127.56 | 192.06 |
| A, 31 | 3.32e-3 | 0 | 0 | 3,901.60 | 3,773.54 | 128.06 | 192.06 |
| B, 0 | 3.32e-3 | 0 | 0 | 4,050.38 | 3,922.82 | 127.56 | 192.06 |
| B, 31 | 3.29e-3 | 0 | 0 | 3,906.48 | 3,778.42 | 128.06 | 192.06 |

- **P4:** the registered cell falls by 133,758,976 B, 15.56 MiB more than the 112 MiB bar.
- **P5: FALSIFIED.** Each arm's two draws recorded the same eight losses. The arms agree on steps 1 and 2; the largest
  gap at each step is then 0.0003, 0.0004, 0.0011, 0.0057, 0.0090 and 0.0137 (0.013652, at step 8, arm R 9.2475
  against arm T 9.2612). Only step 8 is above the bar.
- **The scale** reached the share at 0.01 (0.60 on layer 0, 0.72 on layer 31). **Placement B's rows**: layer 0 5,039
  hot, 861 cold, 2,292 DRAM; layer 31 4,036, 1,919, 2,237. **Binding: clean.**

## Qwen3.6

### `htg4k-qwen36-h100nvl-1`: 4,096 tokens on Hopper, P1 to P5 all HELD

Amendment 14's re-ask of `htg4k-qwen36-l40s-2`'s VOID P5, on the kit with Amendment 13's download fix (brotli 1.2.1,
the model fetched on its first attempt). Receipts:
[`receipts/htg4k-qwen36-h100nvl-1/`](receipts/htg4k-qwen36-h100nvl-1/README.md).

**P1 and P2: byte-equal** in all 8 comparisons and all 16 cells, and arm R reproduced itself in every one.

| placement, layer | P3: arm T against arm R | arm R against itself | arm T against itself | P4: arm R, MiB | arm T, MiB | fall, MiB | fall under `no_grad`, MiB |
|---|---|---|---|---|---|---|---|
| A, 0 (P4's registered cell) | 4.85e-3 | 4.68e-3 | 0 | 4,902.52 | 4,646.81 | 255.71 | 256.38 |
| A, 39 | 4.80e-3 | 4.68e-3 | 0 | 11,428.73 | 11,172.35 | 256.38 | 256.14 |
| B, 0 | 4.81e-3 | 4.65e-3 | 0 | 4,902.32 | 4,646.17 | 256.16 | 256.28 |
| B, 39 | 4.78e-3 | 4.70e-3 | 0 | 11,507.05 | 11,250.53 | 256.52 | 256.52 |

- **P4:** the registered cell falls by 268,127,232 B, 31.71 MiB more than the 224 MiB bar.
- **P5: HELD.** The largest gap between an arm T and an arm R loss is 0.0043 (0.004251, at step 5); arm R's two draws
  differ by up to 0.0052 (0.005207, at step 5). Arm T's two draws recorded the same eight losses.
- **The scale** reached the share at 0.01 (0.76 on layer 0, 0.56 on layer 39). **Placement B's rows**: layer 0 16,317
  hot, 8,210 cold, 8,241 DRAM; layer 39 17,526, 4,954, 10,288. **Binding: clean**, with an enable count of 40 and
  Qwen3.6's placement B (`9ff3edf8`).

### `htg4k-qwen36-l40s-2`: 4,096 tokens on Ada, P1 to P4 HELD, P5 VOID

Amendment 10's box, which took the reading of `htg4k-qwen36-l40s-1` (refused at pre-flight). The launcher's receipts
record a machine other than `-1`'s. Receipts: [`receipts/htg4k-qwen36-l40s-2/`](receipts/htg4k-qwen36-l40s-2/README.md).

**P1 and P2: byte-equal** in all 8 comparisons and all 16 cells, and arm R reproduced itself in every one.

| placement, layer | P3: arm T against arm R | arm R against itself | arm T against itself | P4: arm R, MiB | arm T, MiB | fall, MiB | fall under `no_grad`, MiB |
|---|---|---|---|---|---|---|---|
| A, 0 (P4's registered cell) | 4.70e-3 | 4.76e-3 | 0 | 4,898.62 | 4,642.18 | 256.44 | 256.38 |
| A, 39 | 4.67e-3 | 4.76e-3 | 0 | 11,456.68 | 11,200.98 | 255.71 | 256.00 |
| B, 0 | 4.69e-3 | 4.72e-3 | 0 | 4,897.79 | 4,641.57 | 256.22 | 256.22 |
| B, 39 | 4.64e-3 | 4.76e-3 | 0 | 11,353.57 | 11,096.46 | 257.10 | 256.25 |

- **P4:** the registered cell falls by 268,894,208 B, 32.44 MiB more than the bar.
- **P5: VOID.** All four M4 processes stopped with `torch.OutOfMemoryError` (`summary.txt`, `logs/step_*.log`): arm R
  asking for 3.84 GiB with 36.10 GiB allocated by PyTorch, arm T for 3.56 to 3.58 GiB with 36.77 to 36.82 GiB
  allocated, on a card with 44.39 GiB in all. So no draw recorded eight losses, and the reducer reads P5 VOID: `M4: not
  two draws per arm of 8 losses each`. Amendment 7 had estimated 35.0 GiB for this box; the training-phase peak of the
  same step on the H100 NVL was 41.82 to 41.86 GiB allocated in arm R and 41.57 GiB in arm T (`htg4k-qwen36-h100nvl-1`).
- **The scale** reached the share at 0.01 (0.77 on layer 0, 0.55 on layer 39). **Placement B's rows**: layer 0 16,314
  hot, 8,210 cold, 8,244 DRAM; layer 39 17,581, 4,930, 10,257. **Binding: clean** for the six processes with a receipt.
- The box ran its reducer and exited 11 (`HTG done: 4 of 8 measurement receipts`). The driver does not register 11 and
  hands the launcher 26, which records the run as HARNESS_ERROR. That label is the exit code's, not the reading's.

### `htg-qwen36-5090-1`: 1,024 tokens on Blackwell, P1 to P4 HELD, P5 UNTESTED

Amendment 7's RTX 5090 box. The launcher's receipts record the same machine as `htg-olmoe-5090-1`'s. Receipts:
[`receipts/htg-qwen36-5090-1/`](receipts/htg-qwen36-5090-1/README.md).

**P1 and P2: byte-equal** in all 8 comparisons and all 16 cells, and arm R reproduced itself in every one.

| placement, layer | P3: arm T against arm R | arm R against itself | arm T against itself | P4: arm R, MiB | arm T, MiB | fall, MiB | fall under `no_grad`, MiB |
|---|---|---|---|---|---|---|---|
| A, 0 (P4's registered cell) | 4.77e-3 | 4.66e-3 | 0 | 1,211.22 | 1,147.88 | 63.34 | 64.06 |
| A, 39 | 4.72e-3 | 4.66e-3 | 0 | 2,493.07 | 2,428.79 | 64.28 | 63.99 |
| B, 0 | 4.76e-3 | 4.59e-3 | 0 | 1,211.84 | 1,146.91 | 64.93 | 64.09 |
| B, 39 | 4.67e-3 | 4.58e-3 | 0 | 2,482.26 | 2,418.20 | 64.06 | 64.16 |

- **P4:** the registered cell falls by 66,419,200 B, 7.34 MiB more than the 56 MiB bar.
- **P5: UNTESTED.** Arm R's two draws differ by up to 0.0830 (0.083019, at step 8), above the bar, so the reference
  cannot resolve it. Here arm T did not repeat itself either: its two draws differ by up to 0.1732 (at step 7), the
  only box in this reading where arm T's draws differ. The largest gap between an arm T and an arm R loss is 0.2382.
- **The scale** reached the share at 0.01 (0.76 on layer 0, 0.54 on layer 39). **Placement B's rows**: layer 0 4,070
  hot, 1,975 cold, 2,147 DRAM; layer 39 4,327, 1,227, 2,638. **Binding: clean.**
- **The launcher's label is ALARM.** The box finished: its directory holds the reducer's verdict, `HTG done: 8 of 8
  measurement receipts` and the run's exit-code marker, 0. The launcher's guard then destroyed the instance at
  17:29:17Z on a lost heartbeat, before the launcher's own teardown, and the launcher records ALARM, invalid. The label
  describes the launcher's bookkeeping, not the reading.

## The boxes that read nothing

- **`htg4k-qwen36-l40s-1`** (Amendment 7): rented at 17:10:08Z and refused by the launcher's pre-flight, which measured
  the host's download rate from the model hub's CDN at 11.6 MB/s against its 20 MB/s gate; the instance was destroyed
  at 17:15:17Z. Nothing was installed or measured. Amendment 10 named `htg4k-qwen36-l40s-2` for its reading. Record:
  [`receipts/htg4k-qwen36-l40s-1/`](receipts/htg4k-qwen36-l40s-1/README.md).
- **`htg4k-mixtral-h100nvl-1`** (Amendment 7): the tripwire passed, and the model download stopped with 14 of the 26
  files fetched, raising `TypeError: process() takes no keyword arguments` in httpx2's brotli decoder (`outer.log`).
  The box exited 10 (`FETCH FAILED`) before the bake. Amendment 11 named `htg4k-mixtral-h100nvl-2`. Record:
  [`receipts/htg4k-mixtral-h100nvl-1/`](receipts/htg4k-mixtral-h100nvl-1/README.md).
- **`htg4k-mixtral-h100nvl-2`** (Amendment 11): rented at 18:01:09Z and refused by the pre-flight, which found 25 GB of
  free disk where the check requires 110 GB; destroyed at 18:05:51Z, nothing installed. Amendment 12 named `-3`.
  Record: [`receipts/htg4k-mixtral-h100nvl-2/`](receipts/htg4k-mixtral-h100nvl-2/README.md).
- **`htg4k-mixtral-h100nvl-3`** (Amendment 12): on another machine, the download stopped at the same point with the same
  error, and the box exited 10. By Amendment 11's rule a second download failure stopped the reading until the kit
  retried the download; Amendment 13 found the cause (the image's Brotli predates 1.2.0, whose `process` takes the
  keyword httpx2 passes) and fixed the kit, and `-5` took the reading. Record:
  [`receipts/htg4k-mixtral-h100nvl-3/`](receipts/htg4k-mixtral-h100nvl-3/README.md).

The two download failures are kit faults (the kit before Amendment 13 did not install a decoder httpx2 can drive); the
two refusals are host faults the launcher caught before anything ran. None of the four measured anything.

## Also recorded, with no bar

The registration did not predict the step's peak or its time. These are two draws per arm on one box each, and they
license nothing. The ratio is arm T's median step time over arm R's, over the four cross pairs.

| box | arm R peak allocated, GiB (draw 1, draw 2) | arm T peak allocated, GiB | arm R median step, s | arm T median step, s | arm T over arm R |
|---|---|---|---|---|---|
| `htg-olmoe-5090-1` | 6.103, 6.105 | 6.041, 6.041 | 0.3997, 0.4082 | 0.3922, 0.4178 | 0.961 to 1.045 |
| `htg-olmoe-l40s-1` | 6.103, 6.103 | 6.041, 6.041 | 0.5763, 0.5822 | 0.5622, 0.5510 | 0.946 to 0.975 |
| `htg4k-olmoe-5090-1` | 10.431, 10.432 | 10.181, 10.181 | 1.2748, 1.2742 | 1.2076, 1.2087 | 0.947 to 0.949 |
| `htg4k-olmoe-l40s-1` | 10.435, 10.430 | 10.184, 10.184 | 2.3297, 2.3332 | 2.1641, 2.1620 | 0.927 to 0.929 |
| `htg-mixtral-l40s-1` | 28.839, 28.839 | 28.791, 28.791 | 2.8965, 2.8920 | 2.8716, 2.8736 | 0.991 to 0.994 |
| `htg-mixtral-l40s-2` | 28.839, 28.839 | 28.791, 28.791 | 2.8505, 2.8517 | 2.8280, 2.8299 | 0.992 to 0.993 |
| `htg-mixtral-h100nvl-1` | 28.887, 28.887 | 28.838, 28.838 | 2.8128, 2.7943 | 2.8614, 2.8807 | 1.017 to 1.031 |
| `htg4k-mixtral-h100nvl-5` | 33.385, 33.385 | 33.194, 33.194 | 9.4606, 9.4637 | 9.4110, 9.4118 | 0.994 to 0.995 |
| `htg-qwen36-5090-1` | 28.853, 28.859 | 28.793, 28.794 | 1.4762, 1.5059 | 1.4819, 1.4674 | 0.974 to 1.004 |
| `htg4k-qwen36-h100nvl-1` | 41.824, 41.863 | 41.566, 41.566 | 3.5719, 3.5720 | 3.4710, 3.4864 | 0.972 to 0.976 |

## What it licenses

Each box licenses what its governing amendment says, read on that box alone. The licences, quoted from the amendments:

**Amendment 7** (`htg-olmoe-5090-1`, `htg-mixtral-l40s-1`, `htg-qwen36-5090-1`, `htg4k-olmoe-5090-1`, and the readings
that Amendments 10 to 14 hand on), "What a result licenses, per family":

> - **P1 to P5 all HELD** on a family's box: the default flip (#2205) may say the reading holds on that family at that
>   box's token count.
> - **P2, P3, P4 or P5 FALSIFIED** on a family's box, P1 not: the result is published at full volume, and the default
>   flip's scope must say so, naming the family and the prediction. What Qwen3-30B-A3B's boxes read still stands.
> - **P1 FALSIFIED** on any family's box: the registration's rule applies. Arm T is wrong, not different, and the change
>   is withdrawn for every family.
> - **UNTESTED or VOID, none FALSIFIED:** nothing is licensed for that family at that token count. One re-ask of the
>   affected measurement may be registered by amendment.

**Amendment 10** (`htg4k-qwen36-l40s-2`): "`htg4k-qwen36-l40s-1` reads nothing: no prediction is read from it, and it
licenses nothing."

**Amendment 11** (`htg4k-mixtral-h100nvl-2`): "`htg4k-mixtral-h100nvl-1` reads nothing: no prediction is read from it,
and it licenses nothing."

**Amendment 12** (`htg4k-mixtral-h100nvl-3`), of `htg4k-mixtral-h100nvl-2`: "Its receipt is `NOT_RUN` (0.005 USD) and
holds no measurement; it reads nothing and licenses nothing."

**Amendment 13** (`htg4k-mixtral-h100nvl-5`), of `-1` and `-3`: "Neither reads or licenses anything." Of `-5`: it "takes
the reading on the same terms as Amendment 7's `htg4k-mixtral-h100nvl-1`".

**Amendment 14** (`htg4k-qwen36-h100nvl-1`): "**This is the one re-ask.** Its reading stands as it reads; no further
Qwen3.6 4,096-token box is rented without a further amendment, except that a box refused at the launcher's pre-flight
with nothing installed (`NOT_RUN`) may be replaced once by `htg4k-qwen36-h100nvl-2` on the same terms." No such
replacement was needed.

**Amendment 15** (`htg-mixtral-h100nvl-1`, `htg-mixtral-l40s-2`, `htg-olmoe-l40s-1`, `htg4k-olmoe-l40s-1`):

> - **What the Mixtral boxes license.** Each reads its own verdict. A second P5 FALSIFIED adds its architecture or host to
>   the scope the default flip must name; a P5 HELD on Hopper is published beside the L40S falsification and narrows the
>   scope to the architectures where P5 was falsified, not to "none". Neither box can overturn `htg-mixtral-l40s-1`'s
>   verdict.
> - **What the OLMoE boxes license.** As Amendment 7: the reading on Ada, per fixture, when P1 to P5 read HELD. P5 may
>   read UNTESTED at 1,024 tokens, as it did on the RTX 5090 (arm R's own drift there was 0.0123).

Read against those rules:

- **OLMoE at 4,096 tokens:** P1 to P5 HELD on Blackwell (`htg4k-olmoe-5090-1`) and on Ada (`htg4k-olmoe-l40s-1`). The
  default flip may say the reading holds on OLMoE at 4,096 tokens, on those two architectures.
- **OLMoE at 1,024 tokens:** UNTESTED on both cards, none FALSIFIED: nothing is licensed. One re-ask may be registered.
- **Mixtral:** P5 FALSIFIED at 1,024 tokens on Ada, on two hosts, and on Hopper, and at 4,096 tokens on Hopper. The
  result is published at full volume, here, and the default flip's scope must name Mixtral-8x7B-Instruct-v0.1 and P5:
  at 1,024 tokens on Ada and Hopper, and at 4,096 tokens on Hopper. P1 was not falsified, so the change is not
  withdrawn, and what Qwen3-30B-A3B's boxes read still stands.
- **Qwen3.6 at 4,096 tokens:** P1 to P5 HELD on Hopper (`htg4k-qwen36-h100nvl-1`, the one re-ask). The default flip may
  say the reading holds on Qwen3.6 at 4,096 tokens, on Hopper. `htg4k-qwen36-l40s-2`'s VOID P5 licenses nothing, and by
  Amendment 14 no further 4,096-token Qwen3.6 box is rented without a further amendment.
- **Qwen3.6 at 1,024 tokens:** UNTESTED on Blackwell, none FALSIFIED: nothing is licensed.
- **P1 was not falsified on any box,** so nothing here withdraws the change. Nothing here moves a default: the flip is
  #2205's, and it must carry the Mixtral scope above.

## What it does not show

- **No comparison across card models.** The adapters differ between card models (above), so every reading here is a
  comparison of two arms on one box. That Mixtral's P5 gap is larger on the H100 NVL than on the L40S is not read as an
  effect of the card.
- **Why Mixtral's losses part.** Both arms repeat themselves exactly, the forward is the same bytes and the input
  gradient moves by at most 3.37e-3, yet eight AdamW steps carry the arms apart by more than 0.01. The receipts show
  that it happens, from step 3 on; they do not show why, or which arm is nearer a true value.
- **Random token ids, bf16, one revision per family.** Nothing here measures quality on real text, fp16 or fp32.
- **OLMoE and Qwen3.6 at 1,024 tokens are unresolved** on the cards read here: arm R does not repeat itself within the
  bar. Hopper is registered for them by Amendments 16 and 17 and is not read here.
- **Mixtral was not read on Blackwell,** and Qwen3.6 at 4,096 tokens not on Ada: Amendment 7 put Mixtral at 1,024
  tokens on an L40S because its estimate was within 1 GiB of an RTX 5090's memory, and Qwen3.6's 4,096-token step did
  not fit in an L40S.
- **Some boxes share a machine** (the launcher's receipts): `htg-olmoe-5090-1` and `htg-qwen36-5090-1`;
  `htg-olmoe-l40s-1` and `htg4k-qwen36-l40s-2`; `htg-mixtral-h100nvl-1`, `htg4k-qwen36-h100nvl-1` and
  `htg4k-mixtral-h100nvl-3`. Each is read alone; the amendments asked for another host only where they say so, and those
  asks were met.
- **Every box ran before its amendment merged.** Each amendment was pushed on a protected branch before its box
  started, and this pull request brings Amendments 7 and 10 to 15, with Amendment 7's kit and Amendment 13's change,
  to `main` byte-identical to `registration/htg-a15`'s head `75845a89`.
- **The step's peak and time were not predicted.** Their table is a description.

## Where each number comes from

Every number above was recomputed from the receipts committed here by a script separate from the reducer, and agrees
with the reducer's cells. In each box's directory:

- **P1:** `receipts/standalone_{A,B}_{R,T}.json`, `cells.<layer>.m1`: the SHA-256 of the output bytes, per evaluation
  and grad mode.
- **P2:** the same files, `cells.<layer>.m2_adapter_sha256`: per evaluation, the four adapter gradients' SHA-256.
- **P3:** arm T's `cells.<layer>.m2_ratio`; each arm's `cells.<layer>.m2_self_pair`; the share and scale under `scale`
  (also `captures/scale_{A,B}.json`).
- **P4:** `cells.<layer>.m3_grad_bytes.median` (and `.min`, `.max`), and `m3_no_grad_bytes` for the `no_grad` column.
  The bar is `htg_family.py`'s `p4_bar` for the family and the fixture.
- **P5 and the no-bar table:** `receipts/step_{R,T}_{1,2}.json`: `losses`, `peak_allocated_bytes`, `median_step_s`.
- **Placement B's rows, binding and the family:** the per-tier row counts in each `cells.<layer>`, `counters`,
  `flag_at_enable`, `enable_count`, `manifest_sha256`, `versions`, `fixture`, `family`, `captures_ok`.
- **The adapter hashes:** `cells.<layer>.a_sha256` and `cells.<layer>.b_base_sha256` in the standalone receipts.
- **The out-of-memory figures and the download errors:** `summary.txt`, `outer.log` and `logs/` of each box.
- **Times:** `outer.log`; push times from GitHub's record of each `registration/htg-a*` branch.
- **Costs, launcher statuses, machines and the pre-flight readings:** the launcher's receipts, which are only in the
  receipt store.
