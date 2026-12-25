# CC12 amendment 4 (2026-12-25): the same steps with room kept for the driver

Work item: #2352. It is registered when this file is on `registration/cc12`, before its boxes run. The boxes of
[amendment 2](CC12-PREREG-AMENDMENT-2.md) and [3](CC12-PREREG-AMENDMENT-3.md) had read when it was written; their readings stay as they are.

## Why

With `E4B_CHUNKED_LM_LOSS=1` the RTX 3060 ran all 19 steps, and the RTX 5070 stopped in its second with CUDA's own out-of-memory error. PyTorch
gives back what it only reserves for its own requests, not for CUDA's, and the trainer did not know that error. The package now makes its copy
stream when offloading is set up, caps PyTorch so that 256 MiB of a card of up to 16 GB are left for the driver, and answers CUDA's error as it does
PyTorch's. Where PyTorch already holds more than the cap, it first gives back what it only keeps. None of this has run on a card.

**The question:** with that package, does each card run the 19 steps, and does the margin hold?

## What runs

One RTX 5070 12 GB, run id `cc12-5070m-*`, and one RTX 3060 12 GB, `cc12-3060m-*`, in either order or at the same time. Each takes the arm
`long_set` with amendment 2's 19 steps in their order. 33 and 36 are among them: on the RTX 3060 PyTorch allocated most in the one and reserved
most in the other. Rows, model, other software and refusals are amendment 2's. It runs on package tree
`678214842a977d0dcb4f487270886ca56ea08a30`, that of `main` at `236600ad9` with this change. The margin's variable is not set, so its default runs.

New is a watch. A thread of the training process asks CUDA ten times a second how much of the card is free, whoever holds the rest. It takes no
memory on the card. It also looks just before and after three moments: the copy stream is made, the cap is set, the first backward runs.

## What is read, for each card

**The steps**, by amendment 2's reading and bar: FITS, DOES_NOT_FIT or VOID. One thing differs: CUDA's own out-of-memory error counts as
running out of memory. Whose error it was is read from the record of that very failure, and is unknown where it has none.

**The margin**, beside it:

- **KEPT**: at least 128 MiB of the card were free at every sample from the cap to the end of the last step, or to its death if the run died.
- **NOT_KEPT**: at one sample or more they were not.
- **UNREAD**: that stretch was not watched as registered: over 5 s without a sample, fewer than 5 samples a second overall, a look missing or
  failed, or another cap than the card less 256 MiB and less what was outside PyTorch. It leaves the reading of the steps alone.

The bar is under the margin for a reason known before the run: CUDA loads a kernel's code when the kernel first runs, and those of the backward
run first after the cap is set. What they take comes out of the margin.

Recorded, with no bar: the three pairs of looks, the least that was free and in which step, and the time of each step. Beside the time stands
`cc12-3060c-1`, 657.6 s for the 19 steps and 594.2 s without the first, which also checks itself. The host differs, so it is no reading of speed.

## What each outcome allows

| the steps | the margin | what may be said, and what follows |
|---|---|---|
| FITS | KEPT | "with 256 MiB kept for the driver this card ran the 19 measured steps; the least free memory sampled was ... MiB", with the samples a second and the longest gap. The default stays if the other card reads KEPT too. Not that a full run fits |
| FITS | NOT_KEPT | the size of the margin is wrong, not the idea: the page gives the least that was free, and its step. The default is changed before the change is merged, and the page says that the new one was not measured |
| FITS | UNREAD | the reading of the steps, and nothing about the margin |
| DOES_NOT_FIT, PyTorch's error first | any | the steps do not fit in this configuration. On the RTX 3060 it lost a fit that the one before had, on another host and with several things changed; the cap is not merged as a default |
| DOES_NOT_FIT, CUDA's error first | any | the margin does not prevent the failure it was made for. The page says so, and whether the trainer went on |
| DOES_NOT_FIT, unknown error first | any | the steps do not fit, and the page does not say why. The cap is not merged as a default |
| DOES_NOT_FIT, over 11.0 GB | any | amendment 2's row |
| VOID, refused, interrupted or never started | | no reading. One repeat, as a new run id, inside the budget, unless its log shows the card out of memory |

**The two cards stay apart**, as in amendment 3: each keeps its own reading. The default stays only if BOTH read KEPT. A fit does not say which
of the three changes made it. The two looks around the copy stream say what a stream takes on that card, not what stopped the earlier box.

## Expected

FITS and KEPT on both. What the card held outside PyTorch, by the card's fullest sample in a step less PyTorch's highest reservation in it, grew after
the first evaluation, which comes just before the cap, by 30 MiB on the RTX 3060 and by 78 to 82 on the RTX 5070, and then no more. So about 226
and 174 MiB should stay free, or more, since the copy stream is now made before the cap.

By the same estimate the RTX 5070 that stopped had 343 MiB left for all that is outside PyTorch, and would have come to need 350 to 354. That fits a
card a few MiB too full. It proves nothing: the figures come from two instruments and from other boxes.

## Limits

- One box a card, one seed, minutes of training. A dip shorter than a tenth of a second can be missed.
- Of the 76 micro-batches, ten have 2,000 to 2,047 padded tokens, the largest of them 2,028, and one has 2,048. From 2,048 on the experts are
  padded by buckets, so those just below may be the dearest. None of the 19 steps has one of 2,029 to 2,047. The plan's boxes ran three steps
  that have, on an older package with the setting: 4, 16 and 90, each below that box's step 33, on the RTX 5070 by as little as 1.5 MB.
- Nothing follows for another margin, a card beside a screen, other programs on the card, or a larger card, where nothing is capped.
- The kit is rehearsed on a CPU, where memory and kernels are not real.

Budget: at most $0.60 for the RTX 5070 and $0.53 for the RTX 3060, inside the plan's $3, of which $1.46 is used: at most $2.59 in all.
