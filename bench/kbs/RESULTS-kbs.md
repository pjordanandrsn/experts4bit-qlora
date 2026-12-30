# KBS read: the release's code under 1,925 ms a step on two more machines, one with a faster processor

**Question.** Does the code that is about to be released meet [lane KBR's requirement](../kbr/RESULTS-kbr.md) on two other machines: a step under 1,925 ms in both draws, every allocated peak under
24 GB, the same gradients and a held-out loss within 0.005, with `keep_layers_under_gb=24.0` and nothing else set?

**Answer. The release's code met the requirement on two machines, one of the class and one with a faster processor.** That is the rule of [amendment 2](KBS-PREREG-AMENDMENT-2.md).
**By the registered plan alone it is not established**: that asks for two machines of the class, whose core reads 15.0 to 19.0 Mops, and only one of these is.

| machine | code | one core, start / door | F, ms a step | D, ms a step | F over D |
|---|---|---:|---|---|---|
| first, lane KBR's (EPYC 7702P) | tested commits | 18.49 / 18.56 Mops | 1740.0, 1789.0 | 2233.2, 2205.6 | 0.779 to 0.811 |
| `kbs-5090-1-r1` (EPYC 7K62) | the release's | 18.30 / 18.22 Mops | 1761.0, 1822.5 | 2247.1, 2218.5 | 0.784 to 0.821 |
| `kbs-5090-2-r4` (Ryzen 9 7950X) | the release's | 30.53 / 32.66 Mops | 1153.3, 1141.9 | 1419.6, 1420.3 | 0.804 to 0.812 |

**Later change, 2026-12-29:** both releases then got more package code, lane DNM's training switches, all off by default ([results](../dnm/RESULTS-dnm.md)). So this page is about the commits named under
"What ran" and not about 0.61.0 and 0.54.0 as they are published. The run was not repeated with the added code.

F keeps whole layers under 24.0 GB; D is both packages as installed. Qwen3-30B-A3B in NF4, r 16, four micro-batches of two rows a step. A time is the median of steps 11 to 60, with the profiler on in
steps 58 to 60. Order D F F D on each box, none repeated, none void.

- **The rule was made easier after the first box had run.** No machine of the plan was to be had for the second side, so amendment 2 let a faster processor in. Both readings of that core were above 19.0.
- **Not for a 24 GB card.** Every card here has 32 GB. PyTorch allocated 23.79 GB, reserved 25.29 GB, and the whole card is estimated at 25.97 GB, on both boxes.
- **The 1.15 s result was measured on the faster host.** Three machines do not show why it is shorter there; the card and the host are both other ones.
- **No error bar.** Three machines are listed, none averaged, and they say nothing certain about a fourth.

Registered in [`KBS-PREREG.md`](KBS-PREREG.md) ([#2391](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2391)), run on 2026-12-25. Receipts: [`kbs-5090-1-r1`](receipts/kbs-5090-1-r1/README.md),
[`kbs-5090-2-r4`](receipts/kbs-5090-2-r4/README.md). All three machines and cards are different ones, by their own ids.

## What ran

- experts4bit-qlora at `1d54d01557ac6562855a9404d1152dd0af84a9d8`, package tree `f8a9fcd0f66ab70a258c80d10e21085309e627da`, and grouped-nf4-gemm at `00b10cb020adf9c0d37888bf418616b7cbe6063e`,
  tree `kernel/` `dce80a7982d713898258b3e02dd5120749bff026`; torch 2.14.1, transformers 5.18.0, and Triton 3.7.1, installed separately and
  outside the range that torch declares.
- **The same code as the releases' commits of 2026-12-25, compared by git and not run again:** experts4bit-qlora at `2e3c374f83551dfddae76fd91a123d836ac3d618` has the same package tree, and grouped-nf4-gemm 0.54.0 at
  `fff2909bf4c3ed6ca2fc1582ab4876111a5b383b` the same `kernel/` and `gnf4_native/`.
- In each of the 240 steps of each box every count that the plan names was exact, and no counted path fell back.

## Checks

| | `kbs-5090-1-r1` | `kbs-5090-2-r4` |
|---|---|---|
| gradients at step 43, F against D and D against itself | the same bytes in 576 of 576 tensors | the same bytes in 576 of 576 tensors |
| held-out loss, F minus D (within 0.005) | -0.0014 | +0.0009 |
| highest allocated peak | 23,791,810,560 bytes | 23,791,813,632 bytes |
| D minus F over the kept layer passes, shorter / longer micro-batches | 3.1 to 3.4 ms / 3.0 to 4.0 ms | 1.6 ms / 2.0 to 2.2 ms |

The last row is the whole difference between the arms in the card's time of steps 11 to 57, divided by the layer passes that were kept. It is no measurement of a single layer.

The gradients have one digest on all three machines. **Every written prediction held**: both draws of F between 1,700 and 1,880 ms on the machine of the class and under 1,880 ms on the faster one, F over D
between 0.77 and 0.83 on the machine of the class, peaks within 1 MB of the first machine's, and that digest.

## Attempts that are no start

None of these began a card test, so by the plan none is a result.

| attempt | why it ended |
|---|---|
| `kbs-5090-1` | clock check: 2,677 MHz under load where 2,700 is asked |
| `kbs-5090-2` | at the door: driver 620, where 580 to 614 is asked |
| `kbs-5090-2-r1` | the machine never came up |
| `kbs-5090-2-r2` | it came up and let nobody in |
| `kbs-5090-2-r3` | the machine of `-r1` once more, and it never came up. The plan does not say whether a machine may be tried twice; it was decided before any draw of the first box had come home |

## Who saw a time before both boxes had ended

- While the second box was still open, a search in unrelated work showed four step times of the first box to someone with no part in this lane. They passed no value on.
- At 19:46 UTC, before the second box had ended, the maintainer printed the times of day at which the stages of both boxes had ended, enough for rough durations with their set-up.
- The author, the maintainer and the reviewer read no step time, median or score until both boxes had ended, and amendment 2 was written before that. Each then scored the runs alone, with the same
  decision and numbers.

## Limits

- A second machine of the class is still wanted. It needs its own amendment and will be published beside this, a miss included.
- One model, one recipe, one text, two draws an arm. Not tested: another limit, longer rows, fp32 expert adapters, a newer Triton in these draws, a 24 GB card, other trainers.
- No part's own share was read. Whether the release is as fast as the tested commits was not asked: no two boxes ran both.
