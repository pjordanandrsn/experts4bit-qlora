# KBL, Amendment 2 (2026-12-25): the same question on the code that ships

A dated amendment to [`KBL-PREREG.md`](KBL-PREREG.md) and [Amendment 1](KBL-PREREG-AMENDMENT-1.md), for a second box, `kbl-5090-2`. It is pushed after the first box's verdict and
before any data of its own.

- Pins: experts4bit-qlora `9c4018925a8ff57c3f2ba69312bceda3c5a46e28`, package tree `experts4bit_qlora/` `7efde55eb4e661dd3ebab98aa5b73f48da5bab15`.
  The rest is the plan's: grouped-nf4-gemm `8867ec56081cb75c317d383a7620bc63827c1a2f`, torch 2.14.1+cu130, Triton 3.7.1, the training arm's file, the model, the text, the seed and
  the recipe.
- Issue: [#2387](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2387).

## A2.1 Why a second box

The first box, `kbl-5090-1`, read OPEN: arm F's verdict and its numbers. It ran the package at `3f66b732`. What ships is not that commit: a review closed gaps in the setting, other
changes joined it, and the switch between K and F is gone. None of this is meant to move a time or a peak here. **This box reads whether that is so, and its number is the one that
the docs may give.**

It runs only because the first box met the goal. So the first number alone would be a chosen one: the two boxes are printed side by side and **never pooled**.

## A2.2 What runs

- **Draws:** D F F D, one process each, on one host. Arm F is the setting as a user gets it, `keep_layers_under_gb` at 24.0. Arm K is not run.
- **Gradient checks first:** D, D again, F, on step 43 as before. All 576 of F's gradients must be D's bytes.
- **The layers kept** are those of [`kbl_layers.json`](kbl_layers.json), which the box computes again from what it installed. A package that gives another table is refused.
- The twelve micro-batches that timed the rebuilt tensors belonged to arm K and are not repeated.

## A2.3 What is read

The goal, the bars, the clock rule and its repeats, the longest text, held-out loss, void draws and a run that is cut: all as registered, with Amendment 1, by the same scorer. No bar
moves. The box has **1.25 hours** from its start; what ran by then is scored.

A draw is void in two more cases: a peak that is not above zero, and step times that are all those of another draw. Neither changes a byte of the first box's verdict.

| this box's F | what the results page and the docs say |
|---|---|
| the goal is met | met on both boxes. The docs give this box's number, its memory and its host |
| at the goal within the spread, or one draw on each side | **not confirmed.** Both readings are shown, and the docs do not say that the goal is met |
| a gain and not the goal | the same, and the docs give the gain of this box |
| held-out loss moved by more than 0.005 (`STOP`) | **no number of this box is given in the docs**, and nothing is recommended until the loss is explained |
| no gain, no room, or gradients that are not D's | the setting is not recommended until the difference between the two commits is explained |
| not read | the first box's reading stands for `3f66b732` alone, and the page says that the code that ships was not read |

**Both boxes are published whatever this one says.** A result is not repeated. Another start is allowed only after a box that was refused at the door, never came up, or was lost before
its first draw.
