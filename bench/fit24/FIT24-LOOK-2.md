# FIT24, the second look: does a leaner loss give this training room on a 24 GB card?

**An unregistered look on one box.** None of its numbers is a result, and none may be quoted. It decides whether a registered test on this card is worth planning, and with which
setting.

The [first look](FIT24-LOOK.md) ran from commit `059934d3659d72d0a08d333fa4ce6523cd3491c2`. It fitted, with little room, and the longest text set the peak while its loss was
computed. This look runs the same training on code where that loss can be [one autograd node](../../experts4bit_qlora/engines/one_node_loss.py) that works 128 positions at a time.
On a processor it gives the same bytes in less than half the memory. No card had run it.

- **Pins:** `E4B_SHA` and `GNF4_SHA` in [`fit24_look.py`](fit24_look.py), torch 2.14.1+cu130, Triton 3.7.1.
- **Training, card and words:** those of the first look. One RTX 4090 with nothing else on it, refused under 2,400 MHz.
- **Cost:** one start, cut after one hour. The spending limit stands in [issue 2391](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2391).

## Settings

| setting | loss | `keep_layers_under_gb` | layer passes kept |
|---|---|---|---|
| S | today's | not set, the default | 0 % |
| N | one node | not set, the default | 0 % |
| N230 | one node | 23.0 | 55 % |

The node is switched on by `E4B_ONE_NODE_LOSS=1`. The estimate behind the limit goes on counting today's loss, so the node changes no number of kept layers. The box computes the
[layers by length](fit24_layers.json) again and stops if they differ.

## Order

1. **Gradients of one step:** S, S again, N, N230. Every gradient should have S's bytes.
2. **One draw each:** S, N, N230, the riskiest last. A draw is 60 steps, then the two longest texts, as in the first look.

A setting that runs out of memory does not end the run; the next one still starts. No draw is repeated.

## What counts

- **fits with room**, **fits, tight** and **does not fit** mean what they meant in the first look. Room is at least 0.5 GB of what CUDA hands out.
- **not read** also stands for a draw of N or N230 in which the node did not take every training micro-batch and every long text, and for one of S in which it took any.
- **Time:** a difference under 5 % of a step is called none. Two draws of one setting have lain further apart than that before, so with one draw each even a larger one is a hint.

## Limits

- One card, one host, one draw for each setting.
- No screen is attached to the card. A desktop takes some of its room.
- The longest text has 1,510 positions in two rows. From 1,767 positions on, the package takes another loss and the node is not used.
