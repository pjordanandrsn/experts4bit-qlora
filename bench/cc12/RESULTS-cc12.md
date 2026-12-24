# CC12 read: Qwen3-30B-A3B on a 12 GB desktop card with the plain command (RTX 3060: FITS, OVER_8_H)

**Question.** Does this command train the model on a 12 GB desktop card, and how long does a step take?

```bash
MODEL=Qwen/Qwen3-30B-A3B OFFLOAD_EXPERTS=1 LAYER_MAJOR=1 python -m experts4bit_qlora.train
```

**Answer, for one RTX 3060 with nothing else on it.** Its first 34 steps and its largest micro-batches stayed within 11.0 GB on this card,
with a peak of 9.87 GB. A step took 33.7 seconds. The trainer's default run of 1,000 steps is worked out at 10.1 hours, because it
passes over its 2,000 rows 35 times.

**No run was made to its end, and nothing was scored.** Measured were 40 different steps of 1,000, and 37 different of 190 for the longer
rows. The RTX 5070, the plan's second card, is not read yet.

| RTX 3060 12 GB | plain command, Alpaca rows | tool-calling rows up to 1,024 tokens, `E4B_CHUNKED_LM_LOSS=1` | the same rows without that setting | standard offload loop, Alpaca rows |
|---|---|---|---|---|
| fit, bar 11.0 GB | **FITS** | **FITS** | **DOES_NOT_FIT** | **FITS** |
| highest memory allocated | 9.87 GB | 9.07 GB | ran out at 10.27 GB | 9.87 GB |
| upper bound, for the measured steps | 11.61 GB | 10.83 GB | 12.67 GB | 10.11 GB |
| seconds a step, median (range) | 33.7 (32.2 to 34.9) | 32.6 (29.5 to 34.9) | not timed | 42.2 (40.6 to 43.3) |
| tokens a second, all / answers only | 158 / 106 | 203 / 27 | not timed | 126 / 84 |
| full run, worked out | 10.1 h for 1,000 steps, OVER_8_H | 1.9 h for 190 steps, WITHIN_8_H, one pass over 3,000 rows | not timed | 12.4 h for 1,000 steps, OVER_8_H |

- **For longer rows, set `E4B_CHUNKED_LM_LOSS=1`.** Without it the third step ran out of memory, so this recipe does not fit on this card as
  asked. The trainer halved its token budget to 1,024 and went on. The two arms share their first two steps. In the first, where one
  micro-batch is below the size at which the default starts to split the loss, the peak was 8.70 GB without the setting and 7.19 GB with
  it. In the second, where none is, the peaks were the same.
- **Leave the card to the training.** The whole card held at least 11.83 and 12.41 GB of its 12.49. By the plan's rule,
  that plus 0.8 GB for a screen, there is no room for one. Part of it is memory PyTorch keeps for reuse, and a run beside a screen was not
  tried.
- **Host memory** peaked at 63.6 GB, of which at most 25.5 GB cannot be dropped. Most of the rest is the checkpoint, held as file
  cache.
- **The standard offload loop** (`FAST_TRAIN=1` in place of `LAYER_MAJOR=1`) took 1.25 times as long a step, on the same
  steps and with the same peak. On an RTX 4090 that ratio was 1.46 ([lane P146](../p146/RESULTS-p146.md)), so the plain command gains less on
  this card and host. Why was not measured.

## Expected of the RTX 5070

Written on 2026-12-24 at 23:20 UTC, while that box was on its first recipe, the plain command.

- **Longer rows without the setting: does not fit, as the plan expected.** The box runs the same package tree as the RTX 3060, from before
  #2362, on the same rows, and the card has 0.15 GB less memory. So it should run out in the same step.
- **That will say nothing about #2362**, which by itself splits the loss of that step on a 12 GB card and has not run on one. The nearest
  reading is the same rows with `E4B_CHUNKED_LM_LOSS=1`, which splits the loss of every step.

## What it does not show

- That a full run fits. The largest micro-batches were found by size, not by which experts their words crowd. A step that crowds one expert
  more could take more memory, and the upper bound for the plain command is over the bar.
- Anything about another card, a slower link or a smaller host. The card's link measured 13.2 GB/s.
- What the model learned.

It is not the first 12 GB card this model trained on here. Lane TC3 did it on a workstation RTX A2000, with one long row a micro-batch
([receipts](../h2h-2026-10-02/tc3/README.md)). New are a desktop card, the plain command and the largest micro-batches of a whole run.

## Checked

Registered in [`CC12-PREREG.md`](CC12-PREREG.md) (#2352) before the box ran, on package tree `c161040fff18edcb67432476d5b610216771c160`.
The verdict recomputes byte for byte from [`receipts/cc12-3060-1/`](receipts/cc12-3060-1/README.md) (`tests/test_cc12_results.py`). No default, claim or release changes.
