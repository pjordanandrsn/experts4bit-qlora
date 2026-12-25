# KML: what does a kept layer pass cost in memory, and what does it save in time?

Registered on 2026-12-25, before any data: this page as it was pushed to the branch `registration/kml`.

- Pins: experts4bit-qlora `270dde4be107f2cf2b52395e3b69a120eab7aaf5`, package tree `experts4bit_qlora/` `ad6ec5202b1c80ddfa9ca1964eb92dfddaf0e047` (it holds the fix for the attention adapters of kept layers), grouped-nf4-gemm
  `8867ec56081cb75c317d383a7620bc63827c1a2f`, torch 2.14.1+cu130, Triton 3.7.1, and the training arm's file `bench/tc1/tc1_trainer_arm.py` by its SHA-256,
  `cdaf26d92c2d46579a15bc7f27aa85ae4a09e300b1794819cbf4a74bfd191889`.
- Issue: [#2379](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2379). It is the work item; a run needs the maintainer's authorization on it.
- A change after registration is a dated amendment in its own file, written before the run it affects.
- No package code changes and no default moves on this lane.

## The question

With gradient checkpointing every decoder layer runs forward twice in each micro-batch. Keeping a layer's forward saves the second run and
costs memory until the backward. A layer can be kept in two ways: **its MoE half**, which `E4B_MOE_KEEP_LAYERS` does while attention still
runs twice, or **the whole layer**. What does each kind save per pass, what does it hold, and does the length of the micro-batch change the price?

Two decisions wait for it: whether the docs recommend `E4B_MOE_KEEP_LAYERS` on a 32 GB card, and what a later choice for each micro-batch
under a memory limit should keep.

**Setting:** Qwen3-30B-A3B at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, NF4 experts and attention, one RTX 5090, the field recipe of TC1: r 16, bf16 expert
adapters, four micro-batches of two rows a step, 60 steps, the pinned Alpaca text.

## Arms

One process a draw, one host, two draws an arm, in this order: **D C M24 W16 M48 W32 W32 M48 W16 M24 C D**.

| arm | what is kept | compact form | frozen products a step | layers whose attention runs once |
|---|---|---|---:|---:|
| D | nothing: today's defaults | off | 768 | 0 |
| C | nothing | on | 768 | 0 |
| M24 | the MoE half of the last 24 layers | on | 576 | 0 |
| M48 | the MoE half of all 48 | on | 384 | 0 |
| W16 | the last 16 layers, whole | on | 640 | 16 |
| W32 | the last 32 layers, whole | on | 512 | 32 |

- **Over D** is what a user gets. **C less an arm** is the price of keeping alone: C has the compact form (`NF4_QLORA_COMPACT_DELTA=1`), without
  which a kept layer would hold the padded block too.
- M24 and W16 are expected to hold about the same bytes, and so are M48 and W32: two budgets, each with both kinds.
- The package has no setting for whole layers. This lane's observer turns the checkpoint off on those layers before the first step
  (`KML_WHOLE_LAYERS`, [`kml_hook.py`](kml_hook.py)). W16 and W32 are therefore a measurement and not a feature that anybody can switch on.
- A layer that is not kept runs through PyTorch's reentrant checkpoint, the default, in every arm. The attention of an M layer runs through the
  non-reentrant one, so an M pass also carries that difference.
- **Triton 3.7.1 goes over the 3.8 that this torch asks for**, installed after it and without dependencies. Both packages bind their own kernel launches
  under Triton 3.4, 3.6 and 3.7 only. Under 3.8 the results are the same bytes and a step is slightly slower. No arm compiles through torch, the one
  place where torch uses Triton. Every draw records the version, what torch asked for and each package's counter of such launches. The version is judged; the
  counters are recorded and not judged.
- e4b's fused rotary, a default, must take over transformers' function, or the box stops after the install: it stays off, silently, where the package `kernels`
  is installed. Every draw records its calls.

## What is known already

All on RTX 5090s with this recipe, each on its own machine and at the defaults of its day:

| read | what changed | time |
|---|---|---:|
| TC1 amendment 21, `tc1-5090-52` | 32 layers kept and the compact form, for 4.5 GB more | 0.835 |
| amendment 38, `tc1-5090-85` | the compact form alone, bf16 expert adapters | 1.013 |
| amendment 62, `tc1-5090-127` | the reentrant checkpoint alone, torch 2.12 | 0.900 |
| amendment 64, `tc1-5090-128` | the same, torch 2.8, a slow host | 0.838 |

- **The 0.835 predates today's default.** Both its sides ran the non-reentrant checkpoint. That is why the question is open again.
- All 48 MoE halves have fitted on a 32 GB card once, `tpeak-5090-1/keep8`, at a peak of 29.3 GB: r 8, bf16 adapters, 8 rows of 128 tokens, 8 steps, read for memory
  only. New here are this recipe, today's checkpoint and the time.
- **Up to 0.60.0 the setting had two faults** ([#2370](https://github.com/pjordanandrsn/experts4bit-qlora/pull/2370)). The recipe's form of it, `keep_moe_layers`,
  trained with missing and wrong gradients from 0.49.0 on. So did `E4B_MOE_KEEP_LAYERS`, which this lane sets, from 0.44.0 on, but only under the reentrant checkpoint
  and where attention's products were not fused. Where they are fused, as here, its gradients were right, but from 0.53.0 on it kept attention as well and not
  the MoE half alone. The pin has the fixes. On the version before them this lane's run in miniature refuses M24 and M48 by itself.
- TC1 amendment 85 read today's default on this recipe. Its result was known when this page was written. It sets no bar here and is
  compared with nothing here, since it ran on another machine.

## Gradients

The gate is a copy of the shared one at `4531739ad7d6d78fb79d48605c5c9f159841ff60`, unchanged: [`kml_grad_gate.py`](kml_grad_gate.py), SHA-256
`bdd3f4c027eef5c69efcf10aac8e6890be52f91ff359a83c8dce9487f079f5d7`. The box runs these bytes and no others. The shared one has moved on since, on purpose without this lane.

A step that skips part of the backward is faster, and no clock can see that. So before any draw is timed, each arm runs the first step's four micro-batches
once, forward and backward, from the same weights, in e4b's deterministic mode. The gate gives every installed adapter the same small
values that are not zero, reads its gradient and holds it against C's. The order is C, C again, D, M48, W32, M24, W16.

- **The model must be in training mode**, every module of it. In inference mode no checkpoint runs, and the fault above would read as equal gradients.
- **Every installed adapter** must have a gradient that is finite and not all zero, the adapters that train must be the installed ones, and as many must have
  been compared. In both readings of C and in every arm attention must run as often as the table says.
- **An expert adapter is one tensor over all experts, so it is also read expert by expert.** An expert that lost its gradient makes the arm fail, however small
  its share of the tensor. An expert that no token reached in this step has a gradient of zero in both arms. That says nothing about it, and the record
  counts such experts.
- **C read again must give its own bytes**, in a check of its own that proves nothing about another arm. If it does not, the run stops.
- **The four keeping arms must give C's bytes.** The sign of a zero is not counted as a difference, and the record says where it is the only one.
- **D may differ by 1 % of the norm**, for each tensor and for each expert. It runs the same products as C in another autograd graph, which may add the parts of a
  gradient in another order. No claim rests on D's bytes, and the largest difference is printed with its tensor. Prediction: the same bytes. Above 1 % the run stops,
  since every bar is a ratio to D.
- A keeping arm that fails is not timed, and nothing is said about its speed. A keeping arm with no room for the check is still timed, to learn whether it
  fits, and is not read for speed. If C or D has no room for it, the run stops as at any other failure of theirs.

## What is read

- **Speed:** `s_per_step_median_11plus` of each draw, steps 11 to 60.
- **Price of a pass:** the time of C less the arm's, over the arm's kept passes in a step (four times its kept layers). Two draws each give four values, which
  share draws and are not independent.
- **By length:** in every arm the start of each micro-batch and the moment before the gradients are clipped are marked on the card and on the host, with the
  micro-batch's padded positions. Steps 11 to 57 are split at the median length. The same micro-batch is compared in C and in the arm, and clipping and
  the optimizer are outside all four.
- **Bytes:** after the run, untimed, two micro-batches run twice each, the second time with the first one's gradients held: one of about a third of the longest
  one's positions, then the longest that the text can form. A kept layer holds what is live between that second forward and its backward, the
  arm less C, for each layer and padded position; the bar takes the longest one alone. The two lengths tell what grows with a position from what is there at
  any length. That is printed and has no bar. Allocated memory before
  the forward, right after it, after the backward and at the peak of each is recorded.
- **Peaks** of allocated and reserved memory, for the timed run. The whole card's is an estimate: the allocator's highest reserve plus the most that was
  seen outside it at the edge of a step. The two need not have come together, and a short rise between two edges is missed.
- **The trainable side:** bytes of adapters, gradients and optimizer state, after the first optimizer step.
- **The host:** its CPU by name, its cores, its memory and one core's speed. Python on the host sets much of this step, so a time without its
  host says little.
- **Distance to the goal** for this card, 1.975 s a step and a peak under 24.0 GB in the same run. For information; it decides nothing.

The last three steps are profiled. They count in the median, where three of 50 move little, and not in the split by length.

## A draw counts only if

- its arm passed the gradient check;
- its first step is the one that was checked, by the digest of its micro-batches;
- it finished, on the pinned commits, torch, Triton, arm file and rows, and every micro-batch was the pinned one;
- its frozen products are the table's number in every one of the 60 steps, and attention's products are fused in all 48 layers;
- the experts' adapters never went one by one, the kernel's slow way, in any step;
- the kept layers are the last ones of the model, by their numbers and not only by their count;
- in the untimed passes, at both lengths, attention ran as often as the table says, layer by layer. That is counted from the model and not taken from a setting;
- every trainable tensor had a gradient in the first step, and in the untimed passes, at both lengths, one that is finite and not zero;
- the card's clock during its timed steps passes `bench/common/card_clock_timed.py check-draw` at 2,700 MHz.

A draw that fails one of these is void, and so is every number that needs it. All draws must share one host, card, set of initial values,
initial held-out loss and order of micro-batches; otherwise the box is void. So it is if the plan that lay on the box is not this file, byte for byte.

**An arm does not fit** if either draw runs out of memory, in the 60 steps or in the longest micro-batch afterwards. That is a reading and not a void. The record
says in which step and at how many positions. Its second draw is then not run, and the other arms go on. An arm that finished its steps and failed
only afterwards keeps its printed time.

**Running out of memory is a word about an arm only if the draw shows what it was.** It must be on the pinned commits, torch, Triton and arm file, on the host
and card of the draws that finished, and that arm by its own record, from the step whose gradients were checked. What was on the card outside
PyTorch's allocator must have been read, and be at most 1 GB more than in any draw that finished, since another process there would look like the arm's own need.
Otherwise the draw is void and its second one is run. A gradient check that runs out of memory must show its commits, its arm and that reading; otherwise it is void
and its arm is not timed.

**When the clock fails.** The card is tested before anything is installed; one under 2,700 MHz ends the run there, and so does a driver outside 580 to
614. A draw that fails later is repeated once, at the end, at most four on the box. The first try stays in the receipts and is never scored. The clock
is judged before anyone looks at the time, and nothing else earns a repeat. An arm that did not fit is not repeated either. If the first two draws both
fail, or the very first draw gives no reading, the run stops and nothing is decided. If time runs out, the draws that ran are scored by the same rules.
The last draw of the order is D's second one, so **a run that is cut before it decides nothing over D**. Without C's second one, the last but one, there is no price of
a pass and no order by length either.

## Bars and predictions

| quantity | bar | prediction |
|---|---|---|
| M48 over D, W32 over D | PASS: the worst of the four ratios at most 0.90. FAIL: the best above 0.95. Else INCONCLUSIVE | 0.76 to 0.88, 0.78 to 0.88 |
| M24 over D, W16 over D | the same | 0.87 to 0.95, 0.88 to 0.95 |
| C over D | none | 1.00 to 1.03 |
| ms a kept pass, MoE half; whole layer | none | 2.0 to 3.2; 3.1 to 3.9 |
| kB a padded position a layer, MoE half; whole layer | 104 to 156; 157 to 235 (counted on a CPU: 130 and 196, and 20 %) | 130; 196 |
| MB a kept layer at any length | none | near 0 |
| ms saved a step for a GB held, MoE halves against whole layers, at each budget | one kind is better there only if all four of its values beat all four of the other and are above 0 | no difference seen |
| µs a position, the short half less the long half; every keeping arm that fits, at least one of each kind | short ones first only if all readings are above 0; long ones first only if all are below. An arm that fits and has no reading leaves it undecided | short ones first |
| held-out loss, mean of two draws, against D; not judged with one draw missing | within 0.005 | no difference |
| does it fit | | all four do; M48 and W32 with about 2 GB to spare |

## What follows

| outcome | what is done |
|---|---|
| M48 PASS | the docs recommend the setting for this recipe on a 32 GB card, with its price in memory |
| M48 INCONCLUSIVE | it stays opt-in, with its number |
| M48 FAIL | no recommendation; the page says that keeping does not pay at today's step |
| M48 does not fit | no recommendation on 32 GB, with the position where it ended. M24 is then information; the earlier idea that a smaller count speaks for the setting is dropped |
| an arm's gradients differ from C's | no recommendation and no speed for it; the fault is reported |
| one kind is better at both budgets | the choice for each micro-batch keeps that kind |
| another kind at each budget, no difference, or a saving that is not above 0 | no general winner. The MoE half stays, since the package has it |
| a budget where one of the two arms did not fit, is void or has other gradients | which kind is better is not decided. What was read is printed |
| both kinds FAIL | that choice is not built. A kind whose larger count does not fit is judged by its smaller one. Only times that were read can say this |
| the split by length | it orders which micro-batches are kept first; with no clear sign, length does not matter |
| held-out loss outside its bar | nothing is recommended until that is explained |
| memory outside its bar | the estimate's rule is corrected before any page names a number of layers |
| a draw that a line needs is void or missing | that line is not decided; a second box needs a new authorization |

## Limits

- One host, one model, one recipe, lengths up to about 1,130 positions in a micro-batch. No claim about 24 GB cards, longer rows or fp32 expert adapters.
- **A pair at one budget compares two choices there and not the cost of attention.** W16 and W32 also keep fewer MoE halves than M24 and M48. The bytes that each arm
  holds over C are printed at each budget, as measured. A price for attention alone, taken by subtraction, would be a model that assumes one cost for every MoE pass.
- Always the last layers are kept; which layers are kept is not tested. Marking the micro-batches costs a little time, the same in every arm.
- The gradient check covers one step's micro-batches, and the experts that they reach, in the deterministic mode. The timed steps run in the ordinary one, held to the loss bar.

## Files

[`kml_run.sh`](kml_run.sh) and [`kml_box.py`](kml_box.py) are the box side, [`kml_hook.py`](kml_hook.py) records, [`kml_reduce.py`](kml_reduce.py) scores.
[`tests/test_kml.py`](../../tests/test_kml.py) and [`tests/test_kml_box.py`](../../tests/test_kml_box.py) cover them without a GPU, the second one with the whole run in miniature.
