# CC12 amendment 1 (2026-12-25): the recipe that ran out of memory, once more, on the package meant to cure it

Work item: #2352. It is registered when this file is on `registration/cc12`, before its box runs. Both boxes of the
[plan](CC12-PREREG.md) had read when it was written; their readings stay as they are.

## Why

On both cards `long_auto` (rows up to 1,024 tokens, no `E4B_CHUNKED_LM_LOSS`) ran out of memory at step 43 of its run, the third step it
took. Since then #2362 changed the package: when the small micro-batches of one layer-major update would together hold more whole logits
than a fifth of the card (2.4 GiB on 12 GB), all its losses are taken in chunks. Step 43 holds 3.66 GiB. No card has run that. The arm
`long`, with every loss in chunks, does not show it either, because it never ran step 43.

The plan never repeats an arm that did not fit on a card. This is another package on the same card model: the old verdict stands for the
package it names.

## What runs

One box with an RTX 5070 12 GB, run id `cc12-5070u-*`, and only the arm `long_auto`, on package tree
`35be62b5c5829eefc364020e3bc05803ac009664`: `main`'s with #2362, and with the other changes merged since the first boxes, one of which
moves the self-check of the very first step. So what is read belongs to that package, not to #2362 alone. Model, rows, settings, other
software, instruments and refusals are the plan's. A card whose size would give another limit is refused too.

It takes 19 steps. The first 18 are those of the plan, in its order: 0, 1, then the ten worst (43, 78, 91, 114, 87, 89, 17, 33, 178, 150),
then the six that follow (151 to 156). Neither card took them all at the full token budget, since both halved it at step 43.

**The 19th is step 36.** The ten worst steps were picked for the old loss rule. The same way of picking, with the new rule, gives the same
ten with 36 in place of 43: it keeps 2.39 GiB of whole logits, and no step of the run that stays under the limit keeps more.
`cc12_steps.json` is unchanged; `cc12_steps_update.json` holds the seven steps after the ten. The box makes both again and refuses if they differ.

## What is read

Two readings, each on its own.

**Step 43**, at 2,048 tokens and with its four registered micro-batches:

| reading | when |
|---|---|
| CURED | it ran, and all four losses were counted in chunks |
| PASSED_WITH_WHOLE_LOGITS | it ran, and at least one loss was not in chunks |
| RAN_OUT | it ran out of memory, at any point up to its optimizer step. Recorded beside it: whether the package had chosen chunks for it, whole logits, or nothing yet |
| NOT_REACHED | the run halved its token budget, or ended, before it |

**The recipe** FITS by the plan's bar: it never ran out of memory, and PyTorch never had more than 11.0 GB allocated at any moment, over all
19 steps. Otherwise it DOES_NOT_FIT. Running out at a later step does not undo a CURED step 43.

Recorded, with no bar: how many of each step's four losses were taken in chunks, beside the number the package's rule gives; the memory
figures of the plan. The first step also checks itself against the ordinary loop, which adds losses, so its number is not graded. A number
does not say which of the four was in chunks; the order of the calls is kept as information. No step is timed.

The comparison is `long_auto` of `cc12-5070-1`, the older package on the same card model in another host. Both take steps 0 and 1 and try
step 43; after that the old run went on at half the budget, so nothing else compares.

## What each outcome allows

| outcome | what may be said, and what follows |
|---|---|
| CURED | "step 43, which ran out of memory on an RTX 5070, ran at the full token budget with the package that has #2362, its losses in chunks" |
| PASSED_WITH_WHOLE_LOGITS | that it ran, and that the new rule did not act. Nobody says #2362 cured it |
| RAN_OUT | with chunks chosen: "the package with #2362 still runs out at the step it was written for". With whole logits chosen: that the rule did not act. With nothing chosen yet: only that it ran out |
| the recipe FITS | "its 19 measured steps, the largest micro-batches among them, stayed within 11.0 GB on this card without the setting". Not that a full run fits |
| the recipe FITS, step 43 is CURED, and on each of the 18 steps after the first as many losses were in chunks as the rule gives | the page may also drop, for an RTX 5070 with this package, the advice to set `E4B_CHUNKED_LM_LOSS=1`. In every other case the advice stays |
| the recipe DOES_NOT_FIT | the page names the step, or the part of the run, where it failed |
| NOT_REACHED | nothing about step 43 |
| VOID, refused, interrupted or never started | no reading: published as such. One repeat, as a new run id, inside the budget, unless its log shows the card out of memory |

Whatever it reads, nothing follows for the RTX 3060, which is not run again, for a run beside a screen, or for any other recipe.

## Expected

Step 43 CURED: the package's estimate gives it at most 10.12 GB in chunks, 12.67 before. The recipe FITS, with less certainty. The estimate
for the 19 steps is at most 11.60 GB, over the bar, and at most 10.91 for step 36. Out of memory is possible under the bar too: when step 43
failed on this card model, PyTorch held 1.92 GiB that it could not use for the 914 MiB it asked for.

## Limits

One box, one seed, minutes of training. Micro-batches are ranked by size, not by which experts their words crowd. The kit is rehearsed on
a CPU, where memory and kernels are not real. Budget: at most $0.60, inside the plan's $3.
