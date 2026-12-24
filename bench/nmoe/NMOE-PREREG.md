# NMOE: do 128 recovered experts answer like the original 256 on Qwen3.6-35B-A3B?

Work item and owner line: issue #2331. This document is a draft until it is pushed on `registration/nmoe`, before any
measurement. The harness follows on the same branch, and the box runs that branch's head. SAPI, whose items these are,
has already reported.

Nested-MoE (arXiv 2612.37744) ranks the experts of each layer and distils the model at several sizes together, so that
its first 128 of 256 experts per layer can be exported as a smaller model. If that model answers as well as the
original, it frees 7.76 GiB of a training card in NF4. NMOE asks only whether it does, on two tasks, before any
training. It trains nothing and times nothing.

## Model, stack and path

| arm | weights | experts per layer |
|---|---|---|
| `orig256` | `Qwen/Qwen3.6-35B-A3B` at `995ad96eacd98c81ed38be0c5b274b04031597b0` | 256 |
| `rec128` | `Transl/Nested-MoE-Qwen3.6-35B-A3B` at `35e0a8a96bf752ec1561c733b9957d01b01a6b6b`, the first 128 of its own `expert_order.json` | 128 |
| `razor128` | the original weights cut to the 128 experts RAZOR's authors published | 128 |
| `rec256` | the Nested-MoE release uncut | 256 |

- The release is Apache-2.0, 65.41 GiB, fused bf16, with the original's tensor names and no multi-token-prediction
  block. Its config differs from the original's only in that block's layer count. Config SHA-256
  `391def4a2c1a1c348eb9d2022871eac50e1d2f8c4025598a7b55acbeb0258d3c`, order file
  `b8761b9bfcae0899f6cfef09bb6ebd6d957d15727e9ff62b743dbb7479c51468`.
- The control is RAZOR's (arXiv 2609.30465) kept list, `kept_expert_indices.json` of
  `Nickyang/Qwen3.6-35B-A3B-RAZOR-19B-A3B-E128of256` at `d897617a6431c5c8fca70fd646cb14f7632162e8`, SHA-256
  `a692647ffa92c3944a60f332ccebfeb6a74403fd5e74727f8dfbe5911f37e306` (Apache-2.0). Only the list is fetched. The cut
  is made from the original weights, so the control is frozen by construction.
- `nmoe_cut.py` makes both cuts on the box. Three tensors per layer lose rows, in ascending native order: the two
  expert stacks and the router. The config's `num_experts` follows and top-k stays 8. Every written tensor is read
  back and compared with its source, all 1,026 of them.
- The release's own exporter was compared with this cutter by reading only; it was never run. What was compared byte
  for byte is RAZOR's published 128-expert checkpoint: with its kept list, the cutter's row selection gives its router
  in all 40 layers, and one expert of each stack in 8 layers.
- Stack, package tree, kernel and original model: SAPI's pins (`bench/sapi/sapi_reduce.py`, `PINS`). `main` itself is
  recorded, not pinned: other files may move, but if the package or the stack has moved, an amendment comes before the
  launch. Loading, the fused path, prompts, generation and scoring are SAPI's code, called unchanged. The package
  trainer runs up to its first evaluation, where every adapter is zero, and is stopped there. Experts are resident in
  NF4 with compressed absmax.
- One 32 GB card. All arms run on the same card, so its class does not enter the comparison.
- A launch check in its own process records the commit, the stack, the card, both checkpoints, both kept lists and the
  items before any arm is paid for, and any difference from the pins is VOID. It also builds all 1,600 prompts with
  each checkpoint's own tokenizer and requires the same token ids. The two repositories' `tokenizer.json` and chat
  template are the same bytes.

**Does e4b load a cut checkpoint?** Yes, unchanged. The loader takes the expert count from the tensors and the
router's from the config, and refuses a router that disagrees with the config. It does not compare the expert stacks
with either, so whole stacks behind a cut router would load and answer with the wrong experts (#2325). The kit
therefore stops before the first answer unless both stacks and the router of every layer hold the config's count.
`tests/test_nmoe_smoke.py` holds all three statements on a tiny model. It also holds that a cut gives exactly the
logits of the whole model routed over the kept experts, on the reference path with uncompressed scales. The arms
compress the scales stack by stack, so there a kept expert's scales can differ slightly between a cut and the whole
model.

## Items and scoring

SAPI's 800 SQL and 800 API test items (`bench/sapi/sapi_ids.json`) with its scorers: the SQL is run, the calls are
compared. Greedy, at most 320 new tokens. One prompt form, the model's chat template with thinking off. Batches of 32,
or of 16 if the 32 longest prompts do not fit the card with the original model. `orig256` settles that before its
first answer, and every arm uses the same.

The form was chosen after seeing SAPI's base scores, from its run while it was still going: the original's raw-prompt
API score is too low to show a loss, and its chat scores are not. No score of any of the three other arms on any SAPI
item was known. A digest of every prompt's token ids must be the same in all arms.

## Runs

Four processes in the table's order, no retries. `orig256` also answers the first 64 items of each task again in
batches half as large. If it scores below 50% on a task, or more than 8% of those 128 items change score, nothing else
is run. The first bar keeps 4 points to at most 8% of the original's right answers. The second is loose on purpose: at
a true rate of 3% a bar of 5% would stop one good run in ten, and a rate of 8% adds only 8 items of standard error per
task to a bar of 32.

`rec256` is last because it decides nothing: it says whether a loss came with the release or with the cut. If it fails
or there is no time for it, the verdict of the other three stands and the result says so.

**The stop for time.** 300 s before the deadline are kept in reserve. The first arm needs 1,500 s before that. Every
later arm needs 1.5 times the longest arm so far, and 400 s more if its cut is still to be made. The runner asks
before the cut and again after it, so a slow cut ends in a stop, not a failure. The 1,500 and the 400 are allowances,
not measurements. The reducer recomputes the need and accepts a stop only beside the arms it was computed from.

## Verdict

`nmoe_reduce.py` decides, in this order. Counts are out of 800 items per task.

| verdict | when | what may be said, and what follows |
|---|---|---|
| VOID | evidence of the first three arms is missing, malformed or unpinned, or an arm did not hold its expert count in all 40 modules and routers | nothing |
| UNTESTED | the original is below 50% on a task, or its scores are unsteady | nothing about the cuts. Fix the scoring first |
| REPRICE | the runner stopped for time before the first three arms were in | nothing. Propose a new budget |
| DROP_TRAILS | `rec128` answers more than 32 fewer items than `orig256` on either task (4 points) | in NF4, the 128-expert release loses more than the bar on that task. No step 2 with it |
| DROP_MATCHED | `rec128` answers fewer than 32 more items than `razor128` over both tasks together (2 points), or its lead is under two paired standard errors | recovery is not shown to beat a frozen cut of the same size. No step 2 with the release |
| PASS | none of the above | in NF4 on these items, 128 recovered experts stay within 4 points of the original on both tasks and beat one frozen cut by at least 2 points and two standard errors. Step 2 may be proposed |

`control_within_bar` is reported beside every verdict that has all three arms: whether the frozen cut itself stays
within 32 items on both tasks. It is reported, not acted on. DROP_MATCHED with it true means the release is not needed
for a 128-expert model, not that such a model is useless; a step 2 would then be a new registration with the frozen
cut as an arm.

**What 32 of 800 means in noise.** Only items that one arm gets right and the other wrong move the difference. If they
are 15 to 20% of the items, its paired standard error is 11 to 13 items, 1.4 to 1.6 points, so 32 items is two and a
half to three standard errors. A cut that loses nothing fails a given task less than once in a hundred runs, one that
truly loses 2 points up to once in ten, and one that truly loses 6 points passes that task about once in ten. For both
tasks together the standard error is 15 to 18 of 1,600 items, so 32 is about two of them, and PASS asks for both. A
cut no better than the control then passes for better less than once in forty runs, and one that is truly 2 points
better is recognised only about half the time, so a miss is not evidence against it. The bars are engineering bars;
the result reports the measured standard errors beside them, the lead's included.

## What NMOE cannot say

- Nothing about other tasks, long prompts, images, thinking mode, bf16 weights, or any trained model.
- Not why `rec128` differs from `razor128`. They differ in ranking, in calibration data and in recovery at once.
- RAZOR's list was made from text that includes code and tool calls; the Nested-MoE ranking was made from
  image-question data. For these two tasks the control is a strong one. It was published before its authors' December
  2026 fix to their selection code, so it is their released list, not what the current code would give. The two lists
  share 90 of 128 experts per layer on average (64 by chance).
- One order of items, one decoding setting, no seeds.
- Scores are those of the fused path, whose logits differ slightly from the reference path's. All four arms share it.

## Memory

From shapes: the 128 experts removed from each of 40 layers are 16,106,127,360 weights. In NF4 that is 7.50 GiB, plus
0.24 GiB of compressed absmax (0.94 GiB uncompressed) and 0.02 GiB of router rows: 7.76 GiB (8.46 GiB). The runner
records the bytes the expert modules really hold, and the reducer requires them to be within 1% of the formula.

The card has to hold the original model, its caches and one prefill of the longest prompts. Whether batches of 32 fit
has not been measured, which is why the first arm settles it.

## Limits and ids

- Reading id `nmoe-5090-1`, one started box at most. Retry ids `nmoe-5090-1-r1` to `-r8` are only for a box that was
  created and did not start. An id is never reused.
- The total ceiling is the one in the owner line on the issue. A launch that could exceed what is left of it is
  refused.
- Downloads are 142.1 GB, and one cut is on disk at a time beside them: about 180 GB, so at least 250 GB of disk.
- With batches of 16, the slower case, the four arms are estimated at about two hours after set-up. The deadline has
  to leave that, or the run ends in a stop.
- A VOID, or a box that began its install and was not read, ends the lane. No automatic retry.
- The scripts that rent, guard, download and install are not in this repository.

## Step 2, not built

If NMOE passes: on one 24 GB card, the original with expert offload against the resident 128-expert model, same rank-2
recipe, data and steps, for step time, peak memory and held-out loss. It needs its own registration. Halving the
experts does not by itself make a recipe fit such a card: SAPI's token budget is too large for it, so both arms need
the same smaller one, set first.
