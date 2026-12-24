# EAD read: with no expert adapter at all, held-out loss was only 0.010 nats worse, so the designs cannot be compared (CANNOT_TELL)

Registered in [`EAD-PREREG.md`](EAD-PREREG.md) (#2242) and run once, on one H100: [`receipts/ead-h100-1-r1/`](receipts/ead-h100-1-r1/README.md),
which also describes the first attempt, a box that never started.

**small: CANNOT_TELL** Expert adapters add too little here to compare them.

**fixed: UNTESTED** There was no time for it: it needed 2,944 s and 2,775 s were left. It is judged against the same control, so it would
have read CANNOT_TELL too.

The rule asked first whether this test can see the expert adapters. It trained the attention adapters alone (the control) and needed
that to be clearly worse than one adapter per expert ("own"): by more than 0.020 nats after taking off two standard errors. It was
0.0053. So a smaller design as good as own would have shown nothing, and the lane stopped after 8 runs.

Test loss minus own's, on the same 1,024 held-out rows, each at its own best step size. Above zero is worse.

| design | step size | replicate 1 | replicate 2 | replicate 3 | mean | standard error |
|---|---|---|---|---|---|---|
| none | 256 | +0.0100 | not run | not run | +0.0100 | 0.0023 |

- **Most of what training gains here needs no expert adapter.** Validation loss started at 1.554. Own brought it to 0.949 and the control to
  0.959, with 269 times fewer trained parameters.
- **The control needed a large step.** At today's setting for rank 2 (step size 4) its loss on the choice rows was 1.0648. At 256, the
  largest tried, it was 0.9492, level with own's best of 0.9505. It was still improving there, so 0.0100 may even overstate the gap. On the
  test rows it was closer at 64 (+0.0056) than at 256, but the step is chosen on the choice rows alone.
- **Own's best step size was 16**, inside the grid.

## Size and memory

Recorded for each run, at step size 16 here. They decide nothing, and they say nothing about quality.

| design | trained parameters | adapter file, MB | peak memory, GB |
|---|---|---|---|
| own | 115,773,440 | 231.6 | 27.1 |
| small | 7,639,040 | 15.5 | 24.2 |
| none | 430,080 | 0.9 | 24.1 |

This is why the option stays, opt-in: a shared adapter takes less memory and a smaller file. Its quality is not settled.

## Every run

| design | step size | replicate | choice loss | test loss | best step | peak GB | adapter MB | seconds |
|---|---|---|---|---|---|---|---|---|
| own | 4 | 1 | 0.9631 | not scored | 50 | 27.1 | 231.6 | 365 |
| own | 16 | 1 | 0.9505 | 1.0235 | 30 | 27.1 | 231.6 | 452 |
| own | 64 | 1 | 0.9660 | not scored | 10 | 27.2 | 231.6 | 360 |
| small | 16 | 1 | 0.9496 | 1.0282 | 40 | 24.2 | 15.5 | 400 |
| none | 4 | 1 | 1.0648 | not scored | 50 | 24.1 | 0.9 | 281 |
| none | 16 | 1 | 0.9796 | 1.0503 | 40 | 24.1 | 0.9 | 355 |
| none | 64 | 1 | 0.9545 | 1.0291 | 50 | 24.1 | 0.9 | 356 |
| none | 256 | 1 | 0.9492 | 1.0336 | 50 | 24.1 | 0.9 | 355 |

"own" is one adapter per expert, "small" one per 16 experts, "none" the attention adapters alone; for "none" the step size is that of the
attention adapters. "Not scored": a step size that did not beat an earlier one on the choice rows is never scored on the test rows.

## What it does not show

- **Anything about the smaller design.** Its one run was there to show that it fits on the card. One step size and one replicate are not a
  reading, and the registration allows none.
- **How much expert adapters matter.** The control was tuned over its attention adapters' step size, while own kept its attention adapters
  at today's setting. That was registered, because it makes the test harder to pass. It also means that this gap may understate what the
  expert adapters are worth.
- **That training experts is pointless.** This is loss on short instructions, one model, 50 steps, one draw of the adapters, one learning
  rate. The standard error covers the test rows, not the draw. No task score was read.

## What a later test would need (a note for a proposal, not a claim)

Rule 1 passes only on a task where own clearly beats the control. At this test's standard error the gap must exceed about 0.025 nats.

- **Read own and the control first, and nothing else.** That was 7 of the 8 runs here. If the gap is too small, no design is worth a run.
- **Give both the same freedom.** Sweep the attention adapters' step size for own too, and go beyond 256 for the control.
- **Pick a task that attention adapters cannot learn alone.** Short instructions are not one. The SQL and API-call data of
  [lane SAPI](../sapi/RESULTS-sapi.md) are candidates: held-out loss fell by 0.44 and 0.23 nats there in 200 steps. That lane trained no
  control, so whether they would pass is unknown.

## Checked

`verdict.json` recomputes from the receipts byte for byte, and so does every number in the tables (`tests/test_ead_results.py`). A second calculation, sharing no code
with the reducer, gave the same difference and standard error. No default or claim changes.
