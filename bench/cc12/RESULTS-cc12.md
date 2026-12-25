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
  before that recipe started. That very step was not run with the setting. The steps that were had up to 7,872 padded tokens, against its
  6,465. In the first step, where one micro-batch is below the size at which the default starts to split the loss,
  the setting took the peak from 8.70 to 7.19 GB on the RTX 3060 and from 8.71 to 7.18 on the RTX 5070. In the second, where none is, the
  peaks were the same.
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
- That package has other changes too, so the reading is the package's and not #2362's alone. The RTX 3060 was not run again. Neither step 43 nor
  step 91 has run with the setting.

## What it does not show

- That a full run fits. The largest micro-batches were found by size, not by which experts their words crowd. A step that crowds one expert
  more could take more memory, and the upper bound for the plain command is over the bar.
- Anything about another card, a slower link or a smaller host.
- What the model learned.

These are not the first 12 GB cards this model trained on here. Lane TC3 did it on a workstation RTX A2000, with one long row a micro-batch
([receipts](../h2h-2026-10-02/tc3/README.md)). New are desktop cards, the plain command and the largest micro-batches of a whole run.

## Checked

Registered in [`CC12-PREREG.md`](CC12-PREREG.md) (#2352) before the boxes ran, on package tree `c161040fff18edcb67432476d5b610216771c160`.
Amendment 1 was registered the same way before its box, on package tree `35be62b5c5829eefc364020e3bc05803ac009664`. By the plan, an arm cut off by time
or ended by another error than out of memory would have read VOID, not DOES_NOT_FIT.
Each verdict recomputes byte for byte from its receipts, [`cc12-3060-1`](receipts/cc12-3060-1/README.md), [`cc12-5070-1`](receipts/cc12-5070-1/README.md)
and [`cc12-5070u-1`](receipts/cc12-5070u-1/README.md) (`tests/test_cc12_results.py`). No default, claim or release changes.
