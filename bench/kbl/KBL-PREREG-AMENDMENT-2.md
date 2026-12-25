# KBL, Amendment 2 (OPEN: date): the gain and the memory of the code that ships

A dated amendment to [`KBL-PREREG.md`](KBL-PREREG.md) and [Amendment 1](KBL-PREREG-AMENDMENT-1.md), for a second box, `kbl-5090-2`. It is pushed after the first box's verdict and
before any data of its own.

- Pins: experts4bit-qlora `3853852221d415bd6d110062f1872e07eedec969`, package tree `experts4bit_qlora/` `c0ff9f3a01ab837a03efa42f7dd6a36133532d0d`: the code on `main`.
  The rest is the plan's: grouped-nf4-gemm `8867ec56081cb75c317d383a7620bc63827c1a2f`, torch 2.14.1+cu130, Triton 3.7.1, the training arm's file, the model, the text, the seed and
  the recipe.
- Issue: [#2387](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2387).

## A2.1 The goal was missed, and stays missed

The first box, `kbl-5090-1`, gave its answer: **a gain and not the goal.** Arm F read 1.9794 and 2.0202 s a step against D's 2.4016 and 2.3994, four ratios from 0.824 to 0.842, with
23.792 GB allocated. Both medians are over 1.975 s.

**This box does not ask again whether the goal is met.** A second try at a bar that was missed confirms nothing, so the goal stays not met whatever is read here, also with both medians
under 1.975 s.

## A2.2 What it asks

**What does the setting gain, and what does it hold, in the code that ships?** The first box ran the package at `3f66b732`, which never was on `main`: a review closed gaps in the
setting, other changes joined it, and the switch between K and F is gone. The setting is on `main` now, merged without a measured speed. By this repository's rule a run on a package that
was not on `main` is not cited, so the first box's numbers are not. None of the changes is meant to move a time or a peak here, and the kept layers at every length are the same.

The two boxes are never pooled.

**One package tree.** This box claims the rule of `AGENTS.md`, section 10, for a lane whose pull request changes no file under `experts4bit_qlora/`. It reads one package tree, the one
pinned above, `main`'s own when this amendment is pushed. The box installs it, the kit refuses any other, and a `main` with another package tree is not merged into the lane's head before
the run. If `main`'s package changes before this lane's pull request merges, the read stays about the installed tree. The results page names both trees and lists the changes between them;
a changed file that the lane imports or runs touches the measured path unless the page says why it does not. The page and any claim row name the installed tree and claim nothing about a
newer one. If a change touches the measured path, no claim row or document speaks of current `main` from this read.

## A2.3 What runs

- **Draws:** D F F D, one process each, on one host. Arm F is the setting as a user gets it, `keep_layers_under_gb` at 24.0. Arm K is not run.
- **Gradient checks first:** D, D again, F, on step 43 as before. All 576 of F's gradients must be D's bytes.
- **The layers kept** are those of [`kbl_layers.json`](kbl_layers.json), which the box computes again from what it installed. A package that gives another table is refused.
- The box has **1.25 hours** from its start; what ran by then is scored.

## A2.4 What is read

The clock rule and its repeats, the longest text, held-out loss, void draws and a run that is cut: as registered, with Amendment 1. A draw is void in two more cases: a peak that is not
above zero, and step times that are all those of another draw. Neither changes a byte of the first box's verdict.

**As description only**, the same way in D and F: before the first step and after each one, what PyTorch's allocator has reserved, in how many segments, and how much of it lies split
and unused. It is read between two steps, in neither one's time. No bar reads it, and it can void no draw.

**A gain** means that all four ratios of F to D are below 1, as registered. The page gives the four ratios, both draws of either arm, and what F allocates, what it reserves, and the
estimate for the whole card. The scorer prints whether there is a gain, whether both medians were at or below 1.975 s, as a description only and only with both draws of D, and that the goal stays not
met. It has no words for this box that say anything else about the goal.

**Memory is read from every draw of F that is not void.** One of them at 24.0 GB or more shows that the setting does not hold its limit, also when the other is missing or void, and also
when the held-out loss moved.

The setting is on `main`, so what is read here changes documents, and the package only where the third and fourth row say so.

| this box's F | what follows |
|---|---|
| a gain, every allocated peak under 24.0 GB | the results page and the docs give the gain of this box with its memory and its host, and in the same place that the goal was missed. The docstring that says "not measured" lies in the package, `keep_layers.py`; it changes only after this lane has merged |
| a ratio to D of 1 or more | the docs say that the setting did not pay here. No speed is named |
| a peak of 24.0 GB or more, or out of memory | the docs say that the setting does not hold its limit. It is not recommended until that is explained, and mended in the package if the cause lies there |
| gradients that are not D's | no number of this box is given. The docstring and the change note, which promise equal bytes, are corrected, and the setting is made to refuse or is taken out, before any release |
| held-out loss moved by more than 0.005 (`STOP`) | no number of this box is given in the docs, and nothing is recommended until the loss is explained |
| not read | no speed is named |

**It is published whatever it says.** A result is not repeated. Another start is allowed only after a box that was refused at the door, never came up, or was lost before its first draw.

## A2.5 What goes beside any number

- **F's two draws on the first box were 41 ms apart**, three times the spread of lane KML, and the cause is not known. If this box's draws of one arm differ by more than 0.013 s, the
  page says so next to the gain.
- **24.0 GB is what PyTorch allocated.** On the first box F reserved 25.26 GB, and the whole card was put at 25.95 GB. This is no setting for a 24 GB card.
- One host, one model, one recipe, one text, two draws an arm.
