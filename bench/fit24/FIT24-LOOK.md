# FIT24: does this training fit a real 24 GB card, and how fast can it go there?

**An unregistered look on one box.** None of its numbers is a result, and none may be quoted. It decides whether a registered test on this card is worth planning, and with which
setting.

- **Pins:** `E4B_SHA` and `GNF4_SHA` in [`fit24_look.py`](fit24_look.py), torch 2.14.1+cu130, Triton 3.7.1.
- **Training:** the model, rows, recipe, four micro-batches a step and 60 steps of [lane KBR](../kbr/KBR-PREREG.md), whose files are used byte for byte.
- **Card:** one RTX 4090 with nothing else on it. It is refused under 2,400 MHz. The host's processor is written down; it has a floor and no ceiling.
- **Cost:** one start, cut after one hour. The spending limit stands in [issue 2391](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2391).

## Settings

| setting | `keep_layers_under_gb` | layer passes kept |
|---|---|---|
| D | not set, the default | 0 % |
| L225 | 22.5 | 43 % |
| L235 | 23.5 | 66 % |

The shares come from the package's own formula for this card ([`fit24_layers.json`](fit24_layers.json)). The box computes them again and stops if they differ. The limit counts what
PyTorch has allocated. Its cache and CUDA's own memory come on top, so a limit under 24 does not promise a fit.

## Order

1. **Gradients of one step:** D, D again, L225, L235. Every gradient should have D's bytes.
2. **One draw each:** D, L225, L235, the riskiest last. A draw is 60 steps, then the two longest texts, each forward and backward twice, untimed: first with PyTorch's cache as the
   steps left it, then the longest again with the cache emptied.

A setting that runs out of memory does not end the run; the next one still starts. No draw is repeated.

## What the words mean

| word | when |
|---|---|
| **fits with room** | all 60 steps and both longest texts finish, PyTorch never had to give its cache back, and at least 0.5 GB of what CUDA hands out was never used |
| **fits, tight** | all of that finishes, but one of the other two fails |
| **does not fit** | out of memory anywhere in the draw |
| **not read** | a number that decides is missing, or another number of layers was kept than planned |

The card's used memory is read five times a second from outside the process, and by the process itself between steps and after each long text; the higher one counts. A peak shorter
than that can be missed, so PyTorch's own peaks of allocated and reserved memory stand beside it. A gradient check that runs out of memory is named beside the word and does not change it.

## Limits

- One card, one host, one draw for each setting. Two draws of one setting can differ by tens of milliseconds a step.
- Two of the kernels' newest defaults are for the RTX 5090 alone and stay off here. A step time from that card says nothing about this one.
- No screen is attached to the card. A desktop takes some of its room.
- The longest text has 1,510 positions in two rows. Longer ones need more.
