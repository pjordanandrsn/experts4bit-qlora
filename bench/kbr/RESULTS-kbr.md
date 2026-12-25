# KBR read: a step under 1,925 ms with less than 24 GB allocated, on one RTX 5090

**Question.** Is a step of the field recipe under 1,925 ms in both draws, with every allocated peak under 24 GB, on what a user gets with `keep_layers_under_gb=24.0` and nothing else set?

**Answer. Yes, on this configuration: the registered requirement is met.** Qwen3-30B-A3B in NF4, r 16, four micro-batches of two rows a step.

- **One machine**, of a class named beforehand: an RTX 5090 with 32 GB and a slow processor, whose core read 18.49 Mops at the start and 18.56 at the door. The bar of 15.0 to 19.0 was registered
  on the door's reading.
- **Not for a 24 GB card.** 23.8 GB is what PyTorch allocated. It reserved 25.3 GB, and the whole card is estimated at 26.0 GB.
- **torch 2.14.1 with Triton 3.7.1**, which was installed separately, outside the range that torch declares.
- **No part's own share.** All changes since [lane KBL](../kbl/RESULTS-kbl.md) ran together.

| arm | ms a step, two draws | over D, four ratios | allocated, 60 steps | allocated, longest text | reserved | whole card, estimated |
|---|---|---|---:|---:|---:|---:|
| D: both packages as installed | 2233.2, 2205.6 | | 23.00 GB | 23.77 GB | 23.73 GB | 24.42 GB |
| F: `keep_layers_under_gb=24.0` | 1740.0, 1789.0 | 0.779, 0.789, 0.801, 0.811 | 23.79 GB | 23.77 GB | 25.31 GB | 25.99 GB |

A time is the median of steps 11 to 60, with the profiler on in steps 58 to 60 of every draw. Memory is the higher of the two draws.

**Two draws of one arm differ:** by 49 ms in F, the later one slower, and by 28 ms in D, the later one faster. The cause is not known. F's slower draw is 136 ms under the bar.

Registered in [`KBR-PREREG.md`](KBR-PREREG.md) ([#2391](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2391)), with no amendment, and run on 2026-12-25 in 45 minutes on an EPYC 7702P:
[`receipts/kbr-5090-1-r2/`](receipts/kbr-5090-1-r2/README.md). Order D F F D, none repeated, none void.

## What ran

- experts4bit-qlora at `3ba15753aa3de66d4c125ade9af604bd2593d1ec`, package tree `0e144a4b27ff756bf0eb25a846b0b65d61fa904d`, and grouped-nf4-gemm at `7615b745a61ef9e61d4bf51911838fb9a124ae7b`
  ([grouped-nf4-gemm#639](https://github.com/pjordanandrsn/grouped-nf4-gemm/pull/639)). **This page measures these two trees and no release**: what a release adds to them was not in the test.
- The three registered overrides were absent. In each of the 240 steps every count that the plan names was exact: what is on by default was on, and no counted path fell back.
- In steps 11 to 60 of every draw 580 of the trainer's launches still went through Triton's own launcher, some 12 a step, and none of the kernels'.
- Two hosts before this one were refused at the door, at 34.73 and 20.03 Mops. Nothing was installed on them and nothing measured.

## Where the time goes

| micro-batches | padded positions, median | layers kept, mean of 48 | saved a micro-batch | saved for each kept layer |
|---|---:|---:|---|---|
| the shorter half | 360 | 46.1 | 145 to 158 ms | 3.1 to 3.4 ms |
| the longer half | 758 | 23.5 | 76 to 94 ms | 3.2 to 4.0 ms |

In steps 11 to 57, 73 % of the layer passes were kept.

## Gradients and loss

Before any timing, one step's four micro-batches gave the same bytes in all 576 adapters, for D against itself and for F against D. Of the 24,576 expert slices compared, 2,904 were zero in both
arms; the check says something about the other 21,672. Held-out loss moved by +0.0017, within the 0.005 allowed.

## Limits

- One host, one model, one recipe, one text, two draws an arm. D's time belongs to this slow processor too, and so does the ratio.
- **A fast processor was not tested.** There the setting may gain less.
- Not tested: another limit, another model, longer rows, fp32 expert adapters, a newer Triton, a 24 GB card, other trainers.
