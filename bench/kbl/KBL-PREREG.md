# KBL: does keeping layers by length bring the step to 1.975 s under 24.0 GB?

Registered on 2026-12-25, before any data: this page as it was pushed to the branch `registration/kbl`.

- Pins: experts4bit-qlora `3f66b7320528d456ce8a745ae4752a8ba0327d8f`, package tree `experts4bit_qlora/` `6e1ce17fd68fcbd7694e31cf680034c1e7bc284d`, grouped-nf4-gemm
  `8867ec56081cb75c317d383a7620bc63827c1a2f`, torch 2.14.1+cu130, Triton 3.7.1, and the training arm's file `bench/tc1/tc1_trainer_arm.py` by its SHA-256,
  `cdaf26d92c2d46579a15bc7f27aa85ae4a09e300b1794819cbf4a74bfd191889`. All but the package are lane KML's.
- Issue: [#2387](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2387). It is the work item; a run needs the maintainer's authorization on it.
- A change after registration is a dated amendment in its own file, written before the run it affects.

## The question

With gradient checkpointing every decoder layer runs forward twice. A short micro-batch has room to keep its layers instead. The new setting
`keep_layers_under_gb` takes one number, the peak that PyTorch may allocate, and keeps for each micro-batch as many of the last layers as fit, by a price
computed from its length. **Does it bring the field recipe on one RTX 5090 to 1.975 s a step or less, with under 24.0 GB allocated in the same run?**

**Setting:** as in lane KML ([its plan](../kml/KML-PREREG.md)): Qwen3-30B-A3B at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, NF4 experts and attention, r 16,
bf16 expert adapters, four micro-batches of two rows a step, 60 steps, the pinned Alpaca text, seed 3407, the same checks of card, clock and host.

## Arms

One process a draw, one host, two draws an arm, in this order: **D K F F K D**.

| arm | what it is |
|---|---|
| D | today's defaults; every layer runs twice |
| K | the setting at 24.0 GB. Every micro-batch is priced as if all gradients were there |
| F | the same, but a step's first micro-batch is priced without them: at that moment they do not exist yet. They are added layer by layer as its backward makes them |

**F is the arm named for the goal.** K tells what keeping alone brings. No arm takes another's place after the data. Both have the kernel's compact adapter form on, make eight
cheap tensors again in the backward instead of holding them, and say that the loop holds no logits, which is true of this training arm.

Layers kept, of 48, by padded positions of the micro-batch. The full table is [`kbl_layers.json`](kbl_layers.json), computed on a CPU from the pinned package by
[`kbl_layers.py`](kbl_layers.py); the box computes it again after the install and stops if it differs.

| positions | 322 | 432 | 498 | 570 | 662 | 828 | 930 | 1,130 | 1,510 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K, and F after a step's first micro-batch | 48 | 48 | 39 | 32 | 25 | 16 | 12 | 6 | 0 |
| F, a step's first micro-batch | 48 | 48 | 48 | 48 | 43 | 30 | 25 | 17 | 8 |

**The loss in pieces is not an arm.** It would lower the peak too, but it costs time: TC1 amendment 41 (`tc1-5090-89`, torch 2.8) read 1.049 [1.017, 1.082] of the step at 512
tokens a piece, more than the added layers would save.

## What is known already

Lane KML ran before this page was written. On its host (EPYC 7702P, card at 2,902 to 2,910 MHz) and on the older pin:

| arm of lane KML | s a step | GB allocated |
|---|---:|---:|
| D, today's defaults | 2.402 | 23.0 |
| last 16 layers kept whole | 2.136, 2.139 | 26.5 |
| last 32 layers kept whole | 1.927 | 29.9 |

- A whole layer that is kept saved about 3.5 ms a pass there. **The arm with 32 layers is the weakest part of that**: one draw,
  and with gradients held it ran out of memory on the longest text.
- By that saving and the table above, K is expected at 1.95 to 2.00 s and F at 1.92 to 1.97 s. **What the rebuilt tensors cost in time has never been measured**, and it decides
  within that range. The savings of the first 16 layers have not been measured either.
- A step's first micro-batch has a full gradient buffer to spare at the loss, but not always in the rest of its backward: in lane TPEAK 42 of 126 had less. So F does not get
  the whole buffer. Its price checks three moments, the loss without gradients, the last layer's backward with its own, and the first recomputed layer with all of them.

## Gradients

Before any draw, D, D again, K and F each run one optimizer step's four micro-batches, forward and backward, untimed and in e4b's deterministic mode, from
the same weights and small adapter values that are not zero, read by the gate that lane KML used ([`kml_grad_gate.py`](../kml/kml_grad_gate.py)).

- **The step is number 43**: 930, 828, 498 and 322 positions. In the first step K and F keep the same layers, so it could not tell them apart.
- **All 576 gradients of K and of F must be D's bytes.** There is no tolerance. The sign of a zero does not count, and the record says where it is the only difference.
- Every installed adapter must have a gradient, finite and not all zero, expert by expert where the text reached the expert. The layers kept in each micro-batch must be the
  table's, and attention must have run once in a kept layer and twice in another, counted from the model.
- If D does not repeat itself, the run ends. If K or F fails, that arm is not timed and nothing is said about its speed.

## What is read

- **The goal:** `s_per_step_median_11plus`, the median of steps 11 to 60, profiled steps included in every arm alike, and the allocated peak of the same draw.
- **The longest text.** After its steps every draw runs the longest micro-batch that the text can form, 1,510 positions, twice: as the first of a step and as a later one. Both peaks
  must be under 24.0 GB, for two arms of lane KML ran out of memory there and not in the 60 steps.
- **The rebuilds:** after K's steps, twelve micro-batches run with the rebuilt tensors and with everything held, the same layers kept, in the order with, without, without, with. The
  difference for each kept pass is their price. No bar.
- **By length**, on steps 11 to 57 split at the median length: layers kept, and milliseconds saved over D for each kept pass.
- Printed beside it: reserved memory, an estimate of the whole card's, the base's peak at two lengths, held-out loss, and the host.

## A draw counts only if

its arm passed the gradient check and its rows form the step that was checked; it finished, on the pinned commits, torch, Triton, arm file and rows; **in each of its 240
micro-batches it kept the table's number of layers, and each step ran the frozen products that follow from that**; attention's products are fused in all 48 layers; the experts'
adapters never went one by one; in the untimed passes attention ran as often as the table says and every trainable tensor got a usable gradient; and the card's clock passes at
2,700 MHz during its timed steps. Everything else is void, and so is what needs it. Clocks, repeats, draws that run out of memory, one host for all draws and the end of a run
that is cut follow lane KML's rules, word for word and by the same code.

## Bars

| what F's two draws show | what is said |
|---|---|
| both medians at most 1.975 s, all peaks under 24.0 GB | **the goal is met** |
| not that, and their mean within 0.013 s of 1.975 s | at the goal within the spread, **not met**. Two draws of one arm differed by 0.013 s in lane KML |
| slower than that, and all four ratios to D below 1 | a gain, and not the goal |
| a ratio to D of 1 or more | no gain |
| a peak of 24.0 GB or more, or out of memory, in the steps or in the longest text | not met, whatever the time |

K gets the same reading, printed beside it. Held-out loss, the mean of two draws, must be within 0.005 of D's; otherwise nothing is recommended until that is explained.

## What follows

| outcome | what is done |
|---|---|
| F's gradients are D's | the setting works as F does, whatever its speed, and the switch between K and F goes |
| only K's are | the setting works as K does |
| neither's | the setting is not merged |
| the goal is met | the docs name the setting for this recipe with its number, its memory and its host |
| a gain | the same, as a gain |
| no gain | the page says that it did not pay here |

## Limits

- **24.0 GB is what PyTorch allocated. This is no claim that the recipe runs on a 24 GB card**: in lane KML the defaults reserved 23.6 GB and used about 24.3 GB of the card.
- One host, one model, one recipe, one text with a median micro-batch of about 540 positions. The time is this host's; D of the same box is printed beside it.
- Two draws an arm. The gradient check covers one step's micro-batches and the experts that they reach.

## Files

[`kbl_run.sh`](kbl_run.sh), [`kbl_box.py`](kbl_box.py), [`kbl_hook.py`](kbl_hook.py) and [`kbl_reduce.py`](kbl_reduce.py) are thin layers over lane KML's files, which the box holds to
their registered bytes. [`tests/test_kbl.py`](../../tests/test_kbl.py) and [`tests/test_kbl_box.py`](../../tests/test_kbl_box.py) cover them without a GPU, the second one with
the whole run in miniature.
