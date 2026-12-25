# CC12 read: Qwen3-30B-A3B on two 12 GB desktop cards with the plain command (RTX 3060: FITS, OVER_8_H; RTX 5070: FITS, WITHIN_8_H)

**Question.** Does this command train the model on a 12 GB desktop card, and how long does a step take?

```bash
MODEL=Qwen/Qwen3-30B-A3B OFFLOAD_EXPERTS=1 LAYER_MAJOR=1 python -m experts4bit_qlora.train
```

**Answer, for one RTX 3060 and one RTX 5070, each with nothing else on it.** The first 34 steps and the largest micro-batches stayed
within 11.0 GB on each card, with a peak of 9.87 GB. A step took 33.7 seconds on the RTX 3060 and 15.7 on the RTX 5070. The trainer's
default run of 1,000 steps is worked out from 32 timed steps at 10.1 and 5.2 hours, because it passes over its 2,000 rows
35 times.

**Neither card has room for a screen as well**, by the plan's rule of 0.8 GB for one. The whole card held at least 11.83 and 12.41 GB of its
12.49 on the RTX 3060, and 11.80 and 12.32 of 12.34 on the RTX 5070. **9.06 GB allocated does not mean 3 GB of
room:** of those 12.32 GB, PyTorch had reserved up to 11.97, to use again, and at most 9.06 were in use at once. How little a run can do with
was not tried, nor a run beside a screen.

**No run was made to its end, and nothing was scored.** Measured were, the same on both cards, 40 different steps of 1,000, and 37
different of 190 for the longer rows.

| | plain command, Alpaca rows | tool-calling rows up to 1,024 tokens, `E4B_CHUNKED_LM_LOSS=1` | the same rows without that setting | standard offload loop, Alpaca rows |
|---|---|---|---|---|
| **RTX 3060**, fit, bar 11.0 GB | **FITS** | **FITS** | **DOES_NOT_FIT** | **FITS** |
| RTX 3060, highest memory allocated | 9.87 GB | 9.07 GB | ran out at 10.27 GB | 9.87 GB |
| RTX 3060, seconds a step, median (range) | 33.7 (32.2 to 34.9) | 32.6 (29.5 to 34.9) | not timed | 42.2 (40.6 to 43.3) |
| RTX 3060, tokens a second, all / answers only | 158 / 106 | 203 / 27 | not timed | 126 / 84 |
| RTX 3060, full run, worked out from 32 timed steps | 10.1 h for 1,000 steps, OVER_8_H | 1.9 h for 190 steps, WITHIN_8_H, 3,014 rows from a set of 3,000 | not timed | 12.4 h for 1,000 steps, OVER_8_H |
| **RTX 5070**, fit, bar 11.0 GB | **FITS** | **FITS** | **DOES_NOT_FIT** | **FITS** |
| RTX 5070, highest memory allocated | 9.87 GB | 9.06 GB | ran out at 9.49 GB | 9.87 GB |
| RTX 5070, seconds a step, median (range) | 15.7 (14.9 to 16.2) | 15.4 (13.9 to 16.6) | not timed | 25.3 (24.5 to 26.0) |
| RTX 5070, tokens a second, all / answers only | 340 / 227 | 428 / 56 | not timed | 210 / 141 |
| RTX 5070, full run, worked out from 32 timed steps | 5.2 h for 1,000 steps, WITHIN_8_H | 1.0 h for 190 steps, WITHIN_8_H, 3,014 rows from a set of 3,000 | not timed | 7.8 h for 1,000 steps, WITHIN_8_H |
| either card, upper bound for the measured steps | 11.61 GB | 10.83 GB | 12.67 GB | 10.11 GB |

- **For longer rows, set `E4B_CHUNKED_LM_LOSS=1`.** Without it the third step ran out of memory on both cards, so this recipe does not fit
  on either as asked. The trainer halved its token budget to 1,024 and went on. The plan expected it, and for the RTX 5070 this page said so
  before that recipe started. That very step was not among those of this table with the setting. They had up to 7,872 padded tokens, against its
  6,465. In the first step, where one micro-batch is below the size at which the default starts to split the loss,
  the setting took the peak from 8.70 to 7.19 GB on the RTX 3060 and from 8.71 to 7.18 on the RTX 5070. In the second, where none is, the
  peaks were the same.
- **It is not always enough on an RTX 5070.** The RTX 3060 has since run the failed step with the setting. Another RTX 5070 ran out of memory in
  its second step all the same ([below](#with-the-setting-on-both-cards)). With room kept for the driver a further RTX 5070 ran the same steps
  ([below](#with-room-kept-for-the-driver-on-both-cards)).
- **The package with #2362 does not change that advice.** It cured the third step on an RTX 5070 and ran out at the fifth
  ([below](#without-the-setting-on-the-newer-package)). The table is of the package from before it.
- **The seconds compare two boxes, not only two cards.** Hosts and links differ: 13.2 GB/s to the RTX 3060, 11.7 to the RTX 5070.
- **Host memory** peaked at 63.6 and 87.1 GB; at most 25.5 and 25.6 GB of it, as read about once a second, was the program's own memory. Most of the
  rest is the checkpoint, held as file cache. How little host memory would do was not measured.
- **The standard offload loop** (`FAST_TRAIN=1` in place of `LAYER_MAJOR=1`) took 1.25 times as long a step on the RTX 3060 and 1.61 times on the
  RTX 5070, on the same steps and with the same peak. On an RTX 4090 that ratio was 1.46 ([lane P146](../p146/RESULTS-p146.md)). Why it differs was not
  measured.

## Without the setting, on the newer package

Since #2362 the trainer splits every loss of an update by itself, where its whole logits would together pass a fifth of the card (2.40 GiB on
12 GB). [Amendment 1](CC12-PREREG-AMENDMENT-1.md) asked one more RTX 5070, in another host, for the failed recipe alone. It has two answers:

| tool-calling rows up to 1,024 tokens, no setting, RTX 5070 | before #2362 | with #2362 |
|---|---|---|
| **step 43**, which ran out of memory | ran out at 9.49 GB | **CURED**: ran at the full token budget, all four losses in chunks, 8.45 GB |
| **the recipe**, bar 11.0 GB | **DOES_NOT_FIT**, out of memory at step 43 | **DOES_NOT_FIT**, out of memory at step 91 |
| highest memory allocated | 9.49 GB | 9.87 GB, in step 78 |

- **Step 91 stays under the new limit and still did not fit.** By the rule its two smaller micro-batches keep 1.91 GiB of whole logits. It asked
  for 1,022 MiB with 975 free, while PyTorch had 9.00 GiB in use and 1.27 GiB more in reserve that did not serve. The size matches the second
  one's logits; no trace shows where the request came from. So a fifth of a 12 GB card is too much for this recipe.
- **Only four of the 19 steps ran at the full token budget**: 0, 1, 43 and 78. After step 91 the trainer halved it, and the other fifteen
  took smaller micro-batches. Step 36, which the amendment had added, was therefore not tested.
- After the first step, which also checks itself, as many losses were in chunks as the rule gives. A number does not say which of the four.
- That package has other changes too, so the reading is the package's and not #2362's alone. The RTX 3060 was not run again
  without the setting.

## With the setting, on both cards

[Amendment 2](CC12-PREREG-AMENDMENT-2.md) asked an RTX 5070 for the 19 steps planned in Amendment 1, with
`E4B_CHUNKED_LM_LOSS=1`, and [Amendment 3](CC12-PREREG-AMENDMENT-3.md) an RTX 3060. One card's reading says nothing for the other.

| the 19 steps, with `E4B_CHUNKED_LM_LOSS=1` | RTX 3060 | RTX 5070 |
|---|---|---|
| **reading with the setting**, bar 11.0 GB | **FITS** | **VOID**: the card ran out of memory in step 1, the second |
| steps finished at the full token budget | 19 of 19 | 1 of 19 |
| highest memory allocated with the setting | 9.07 GB, in step 33 | 7.98 GB, in the step that stopped |
| step 43 | 8.45 GB | not reached |
| step 91 | 8.93 GB | not reached |
| step 36 | 8.87 GB | not reached |
| the whole card held | at least 12.44 of 12.49 GB | at least 12.32 of 12.39 GB before the error |

- **RTX 3060:** the setting is enough for the step that failed there. 13 of the 19 had not run with it before. With those of the first table
  it is now 50 of 190.
- **RTX 5070: no fit is claimed.** The error came when the program first asked CUDA for a separate stream for its copies. PyTorch's peaks in
  that step were 7.98 GB allocated and 12.03 reserved. What it only reserves it gives back for its own requests, not for CUDA's. CUDA can report
  an error later than its cause, so the call is where it showed, not proof of what caused it.
- **Why VOID and not DOES_NOT_FIT:** the plan's reducer knows only PyTorch's own out-of-memory error, and this was another. The trainer does not
  know it either: it stopped, where it would have halved its token budget. The plan allows no repeat when the log shows the card out of memory.
- **Runs that fit came as close.** Between the fullest sample of the whole card, one a second, and the size CUDA gives for it lay 61 MiB here before the
  error, 28 in the first table's RTX 5070 run with the setting, 72 in the RTX 3060's and 44 in the new one, but 518 with the plain command on
  the RTX 5070. That is a margin from two instruments, not a reading of free memory, and it alone does not explain why this run stopped and
  the others did not. The bar counts what PyTorch has allocated, so it does not see the margin.
- Both ran on a newer package than the tables above. The first box for this RTX 5070 reading never started; this one was its one repeat.

## With room kept for the driver, on both cards

**With nothing else on it each card ran the 19 steps, but neither has room for a screen as well, and whether the RTX 3060 kept its margin was
not read.** [Amendment 4](CC12-PREREG-AMENDMENT-4.md) asked for the same steps on a package that keeps 256 MiB of the card away from PyTorch, makes
its copy stream before training, and tries a step again after CUDA's own out-of-memory error. The first box of each card, `cc12-3060m-1` and
`cc12-5070m-1`, was **VOID**: a fault of that package ended it before its first step. [Amendment 5](CC12-PREREG-AMENDMENT-5.md) mended it and gave
each its one repeat, read here.

```bash
MODEL=Qwen/Qwen3-30B-A3B OFFLOAD_EXPERTS=1 LAYER_MAJOR=1 SEQ=1024 TOKEN_BUDGET=2048 GRAD_ACCUM=4 N_TRAIN=3000 \
  E4B_CHUNKED_LM_LOSS=1 E4B_DRIVER_MARGIN_MIB=256 python -m experts4bit_qlora.train
```

These are the boxes' settings. They left the last one unset, which on the package measured was the same 256 MiB, and took the tool-calling rows and
19 chosen steps of 190, not a full run.

| the 19 steps, with `E4B_CHUNKED_LM_LOSS=1` and 256 MiB kept | RTX 3060 | RTX 5070 |
|---|---|---|
| **reading with the margin**, bar 11.0 GB | **FITS** | **FITS** |
| **the margin**, bar 128 MiB free at every sample | **UNREAD**: 5.7 s without a sample, at most 5 allowed | **KEPT**: at least 361 MiB, in step 36 |
| highest memory allocated with the margin | 9.05 GB, in step 33 | 9.06 GB, in step 33 |
| upper bound for these 19 steps | 10.82 GB | 10.82 GB |
| samples a second, longest gap | 9.2, 5.72 s | 9.9, 0.26 s |
| the whole card held, with the margin | at least 12.21 of 12.54 GB | at least 11.97 of 12.35 GB |
| seconds for the 19 steps, and without the first | 841, 698 | 273, 248 |

- **RTX 5070:** with 256 MiB kept for the driver this card ran the 19 measured steps; the least free memory sampled was 361 MiB. Samples miss
  short dips: PyTorch's highest reservation, in step 33, came within 31 MiB of its cap, while the least sampled in that step was 519 MiB.
- **RTX 3060: nothing is said about its margin.** Four gaps were longer than the plan allows, all in the first step and before its first
  backward. The watch is a thread of the training process.
- **The margin is off by default since.** The plan kept it only if both cards read KEPT. `E4B_DRIVER_MARGIN_MIB=256` asks for what was measured
  here. A run without it, on the package with the early stream and the retry, was not measured.
- **What made the RTX 5070 fit is not known.** Three things changed at once, and it was another card in another host. The new retry never ran on
  either card, so it is not tested on one.
- **What the cap costs in time is not known.** The RTX 3060 took 698 seconds without the first step, against 594 before, but in another host with a
  slower link (10.8 GB/s against 13.2).
- **A screen** is counted at 0.8 GB, the plan's rule: 13.01 and 12.77 GB would be needed. That is worked out, not tried.

## What it does not show

- That a full run fits. The largest micro-batches were found by size, not by which experts their words crowd. A step that crowds one expert
  more could take more memory, and the upper bound for the plain command is over the bar.
- Anything about another card, a slower link or a smaller host.
- What the model learned.

These are not the first 12 GB cards this model trained on here. Lane TC3 did it on a workstation RTX A2000, with one long row a micro-batch
([receipts](../h2h-2026-10-02/tc3/README.md)). New are desktop cards, the plain command and the largest micro-batches of a whole run.

## Checked

Registered in [`CC12-PREREG.md`](CC12-PREREG.md) (#2352) before the boxes ran, on package tree `c161040fff18edcb67432476d5b610216771c160`.
The amendments were registered the same way before their boxes: 1 on package tree `35be62b5c5829eefc364020e3bc05803ac009664`, 2 and 3 on
package tree `22d34851fd5a8de9e2b7aded7a9ee162c8291cc8`, 4 on package tree `8c8292b221970d7f7188aec01bf900b293257e1b`, which
never reached `main` and gave no reading, and 5 on package tree `226ab88a00e64c8c873bcb52abac182c9e5d36cf`. By the plan, an arm cut off by time
or ended by another error than out of memory would have read VOID, not DOES_NOT_FIT.
Each verdict recomputes byte for byte from its receipts, [`cc12-3060-1`](receipts/cc12-3060-1/README.md), [`cc12-5070-1`](receipts/cc12-5070-1/README.md),
[`cc12-5070u-1`](receipts/cc12-5070u-1/README.md), [`cc12-3060c-1`](receipts/cc12-3060c-1/README.md),
[`cc12-5070c-2`](receipts/cc12-5070c-2/README.md), [`cc12-3060m-1`](receipts/cc12-3060m-1/README.md), [`cc12-5070m-1`](receipts/cc12-5070m-1/README.md),
[`cc12-3060m-2`](receipts/cc12-3060m-2/README.md) and [`cc12-5070m-2`](receipts/cc12-5070m-2/README.md) (`tests/test_cc12_results.py`). No claim or release changes.
