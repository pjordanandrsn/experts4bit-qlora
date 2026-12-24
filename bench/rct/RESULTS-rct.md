# RCT read: trained on SQL, the frozen 128-expert cut did not meet the bar (STOP_SQL)

Registered in [`RCT-PREREG.md`](RCT-PREREG.md) (#2341) and run once, on one H100: [`receipts/rct-h100-1/`](receipts/rct-h100-1/README.md).
RAZOR's published half-size Qwen3.6-35B-A3B, trained with SAPI's recipe and rows, against SAPI's receipts of the whole model.

**Verdict: STOP_SQL.** On SQL this trained cut did not meet the bar. The bar has two halves. The score met its half. The held-out loss
did not: it fell 80% as far as the whole model's, and 90% was required. By the plan the API task was then not run, so there is no pooled
loss, and no claim that it is above 4.5 points. There is no documentation entry and no second run.

| SQL, one run each | whole model (SAPI) | cut, 128 experts | bar for the cut | |
|---|---|---|---|---|
| right of 800 | 588 (73.5%) | 563 (70.4%) | at least 552 | met |
| fall of the held-out loss, nats | 0.438 | 0.350 (80%) | at least 0.394 (90%) | **missed** |

- **Score:** the cut has 25 fewer right, 3.1 points, paired standard error 1.0. 21 items were won and 46 lost. This is one run and one
  seed of each model, and the standard error covers the items only.
- **Memory:** training peaked at 17.23 GB allocated and 17.99 GB reserved, counted from the end of the load. The limit was 24.16 GB
  (22.5 GiB). This is the SQL task alone. The API task's peak is not known.

## After the fact

Nothing in this section was registered, and none of it changes the verdict.

**The cut started lower, and the bar counted that against it.** Both models' held-out loss is read on the same 64 rows:

| held-out loss | untrained | step 50 | step 100 | step 150 | step 200 |
|---|---|---|---|---|---|
| whole model | 0.584 | 0.170 | 0.156 | 0.149 | 0.146 |
| cut | 0.504 | 0.169 | 0.611 | 0.170 | 0.154 |

From its start the cut had to end at 0.110 or lower. The whole model itself ended at 0.146, and a cut that ended exactly there would have
been read as 82% and missed the bar too. The rule was there to stop a cut that learned nothing from passing on its score. This cut did
learn, so the rule stopped a case it was not written for. That is a fault in the plan: nobody had read the cut's untrained loss, and the
plan did not say what a different start would do. **For a next plan:** read both untrained losses first, and set the bar on where the loss
ends, not on how far it fell.

**The cut's training broke down once and recovered.** From step 21 to 93 the median gradient norm was 2.1 for the whole model and 2.3 for
the cut, the largest 6.8 and 16.2. At step 94 the cut's norm rose from 2.3 to 21. Its training loss reached 0.58 at step 100, and its norm
peaked at 3,440 at step 119. The whole model's norm stayed at or below 19.25 after step 20. Every step of both runs was clipped to a norm
of 1. In the last 60 steps the cut's mean training loss was 0.174, against 0.158.

The rows, their order and the learning rates were the same in both runs, and the whole model passed the same steps without this. The cause
is not known. The cut may be less stable under this recipe, or it may be chance: there is one seed, and the box and the package version
differ. The receipts cannot say how much of the 25 items comes from it.

## Which package this is about

The box installed package tree `95f35d24363353ac4e74d829f3c0d3f00df58cfd`, `main`'s own when the registration was pushed. This reading is
about that tree and claims nothing about a newer one. `main`'s tree at the merge is `d278d1eeb740ccbcd37b2827452d9dd5b3973e7c`. Between them
is one change, #2326, in two files:

- `engines/layer_major.py`: this lane does not import it. It is loaded only under `LAYER_MAJOR`, which the launch check refuses.
- `engines/route_plan.py`: this lane runs its `dispatch_plan` in every expert call. The change adds a branch that is taken only inside
  `shared_builds`, which only `layer_major_step(..., route_group=g)` opens. Without it the function builds the plan as before. So the
  measured path is untouched. This is from reading the code, not from a second run.

## What it does not show

- That the cut trains worse than the whole model in general. One recipe, one task and one seed were read.
- Anything about the cut on API calls after training.
- What training added to the cut's score. The untrained cut was not scored on the raw SQL prompt.
- That the recipe fits a 24 GB card. The limit was set on an H100, and only the SQL task ran under it.
- Any speed. None was registered.

## Checked

The verdict recomputes byte for byte from the receipts (`tests/test_rct_results.py`). All 1,600 SQL answers, the cut's and the whole
model's, were scored again on another machine with SAPI's scorer, and no score changed. All 17 files the box downloaded, the 5 weight files
included, are the published revision's by digest. No default, claim or release changes.
