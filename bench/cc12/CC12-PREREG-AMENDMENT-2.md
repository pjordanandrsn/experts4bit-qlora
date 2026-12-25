# CC12 amendment 2 (2026-12-25): the longer rows with `E4B_CHUNKED_LM_LOSS=1`, on the steps that ran out of memory without it

Work item: #2352. It is registered when this file is on `registration/cc12`, before its box runs. The boxes of the
[plan](CC12-PREREG.md) and of [amendment 1](CC12-PREREG-AMENDMENT-1.md) had read when it was written; their readings stay as they are.

## Why

For rows up to 1,024 tokens the results page advises `E4B_CHUNKED_LM_LOSS=1` on a 12 GB card. The two steps that ran out of memory without it,
43 and 91, have never run with it. Nor has step 36 run at the full token budget at all. This asks whether the advised recipe takes them.

## What runs

One box with an RTX 5070 12 GB, run id `cc12-5070c-*`, and only the arm `long_set`: the settings of the plan's `long`, that variable among them,
on package tree `04e436981b24dcd85c68431575bf07d1a03063d2`, that of `main` at `f3a75536e`. Rows, model, other software, instruments and
refusals are those of amendment 1.

It takes amendment 1's 19 steps in the same order: 0, 1, then 43, 78, 91, 114, 87, 89, 17, 33, 178, 150, then 151 to 156, then 36. For 151 to
156 the stream is left where it is after 150, and this box counts them by their numbers too.

The steps were picked for runs without the setting. With it, the plan's own rule picks five as the worst: 89, 17, 33, 178 and 90. Four of
them are among the 19; step 90 is not, and both cards have run it with the setting, at no more than 9.05 GB.

## What is read

One reading, by the plan's bar.

**FITS**: all 19 steps ran with their registered numbers and micro-batches at 2,048 tokens, the run never ran out of memory, and PyTorch
never had more than 11.0 GB allocated at any moment.

**DOES_NOT_FIT**: it ran out of memory at any moment, or held more than 11.0 GB. The steps before it still count as run. A step is named only
where the record of the failure is of the next registered step, by its place, its number and the micro-batches it had made.

**VOID**: the evidence does not show this run. That includes a step after the first in which any of the four losses was not in chunks, since the
setting asks for all, or whose record of the calls contradicts the count. The first step also checks itself against the ordinary loop, so its
count is recorded and not judged.

Recorded, with no bar: the highest memory allocated in each step, by its number, and the memory figures of the plan. No step is timed.

## What each outcome allows

| outcome | what may be said, and what follows |
|---|---|
| FITS | "with `E4B_CHUNKED_LM_LOSS=1` the 19 measured steps, among them the two that ran out of memory without it, stayed within 11.0 GB on this card". The advice stays, now with these steps behind it. Not that a full run fits |
| DOES_NOT_FIT, out of memory | the page names the step, or says that the evidence does not. It says that the setting is not enough on this card at a token budget of 2,048, and the advice is changed to match |
| DOES_NOT_FIT, over 11.0 GB without running out | the page names the step and its peak, and that the run went on |
| VOID, refused, interrupted or never started | no reading: published as such. One repeat, as a new run id, inside the budget, unless its log shows the card out of memory |

Whatever it reads, nothing follows for the rule that chunks losses without the setting, for the RTX 3060, for a run beside a screen, for speed, or
for any other recipe.

## Expected

FITS. The package's estimate for the 19 steps is at most 10.82 GB, for step 89, which both cards have run with the setting at 8.97 and 8.99 GB. For
steps 91, 36 and 43 it is 10.72, 10.38 and 10.12. Out of memory is possible under the bar again: at step 91 of amendment 1's box PyTorch held
1.27 GiB that did not serve the request that failed, and about 0.36 GB of the card were outside PyTorch. With as much again, 10.7 GB in use
would fill the card.

## Limits

One box, one seed, minutes of training. Micro-batches are ranked by size, not by which experts their words crowd. The kit is rehearsed on
a CPU, where memory and kernels are not real. Budget: at most $0.60, inside the plan's $3, of which $1.10 is used.
