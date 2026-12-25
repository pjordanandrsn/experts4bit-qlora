# HSR: does the half-size Qwen3.6-35B-A3B train on SQL as well as the whole one, five times over?

The work item and the spending ceiling are in issue #2355. This document is a draft until its commit is pushed on `registration/hsr`,
before any measurement. The boxes run that branch's head.

Lane RCT trained a frozen 128-expert cut of Qwen3.6-35B-A3B once and compared it with one earlier run of the whole model.
On SQL the cut had 25 fewer of 800 items right and its held-out loss fell too little for the bar (STOP_SQL, which stands),
and its gradients broke down between steps 94 and 119 of 200. One run cannot say whether either was chance. HSR
trains both models five times with new seeds and scores them on 2,304 SQL items no lane has used.

## What is compared

| | whole | cut |
|---|---|---|
| repository | `Qwen/Qwen3.6-35B-A3B` | `Nickyang/Qwen3.6-35B-A3B-RAZOR-19B-A3B-E128of256` |
| revision | `995ad96eacd98c81ed38be0c5b274b04031597b0` | `d897617a6431c5c8fca70fd646cb14f7632162e8` |
| config SHA-256 | `93a4693fa9d8392fbfccd4b3c9873f4bfdcb14fdede978b123d07d19675efe99` | `ff4aec4bf7c997922191e31618d29149d4bec20d1646ee8d126500286dfa67cc` |
| experts per layer | 256 | 128, chosen once by its authors, not retrained |
| trainable parameters | 115,773,440 | 58,101,760 |

The runner checks the experts, routers, stored expert bytes and trainable parameters of the loaded model before the first
step. RCT-PREREG.md says how far the cut's weights were compared with the original's.

**Recipe.** SAPI's SQL recipe, unchanged but for the seed: rank 2, alpha 4, experts and attention, LR 2e-4, 200 steps with
20 warmup, gradients clipped at norm 1, SEQ 1024, TOKEN_BUDGET 2048, GRAD_ACCUM 4, experts resident in NF4, bf16 adapters,
SAPI's 8,000 training and 64 held-out rows. The checkpoint with the lowest held-out loss at steps 50, 100, 150 and 200 is
reloaded and tested: raw prompt, greedy, batches of 48, at most 320 new tokens, SAPI's scorer.

**Seeds** 11, 12, 13, 14 and 15. A seed sets the adapter's start and, through `hsr_select.ordered`, the order of the
training rows. (The trainer's own seed leaves the order alone.) Both models of a seed get the same rows in the same order:
the digests of the encoded rows are frozen, and the reducer compares the tokens of every step.

**Test items.** `hsr_ids.json`, digest `fe903d434913886392cdbdf35d5f9586f2838cdfed994f4bcbbab27b7504c68a`. They come from SAPI's pool by its filters. None was a training,
held-out or test item of an earlier lane, none has the question or the whole set of table definitions of a training or held-out row,
and none is a near copy of a training question. Single tables are shared: 142 of the 2,304 items have at least one table definition that
is also in a training row, 26 of these have only such tables, and 2 items share one with a held-out row (`hsr_select.shared`). Both
models train on the same rows, so this favours neither.

**Stack.** Package tree `c161040fff18edcb67432476d5b610216771c160`; kernel and libraries as in SAPI. One 32 GB card (RTX 5090).
Before anything is installed the card has to pass the repository's clock check (`bench/common/card_clock.py`): a median of 2,600 MHz
under a 20 s load and none of the slowdown flags it refuses. A slower card, or one that cannot be read, might not finish five pairs
within the ceiling. No line reads the clock.

## Runs

Five pairs, one process per run, no resume. The whole model goes first for seeds 11, 13 and 15, the cut for 12 and 14. Each
run also reads the loss of all 2,304 reference answers. The two runs of seed 11 then set their adapter to zero and
read the same losses and the first 800 items: the untrained models on the raw prompt. Their last adapters (step 200, not always the
one tested) are kept for work on adapters. No line reads them, and a copy that fails or is lost changes nothing here.

The runner records, and changes nothing by it, the gradient norm of every layer, experts and attention apart, before
clipping. Its time is measured and taken off the step in both models.

**The first pair is a gate.** If either model runs out of memory, in training or in the test and in any pair, the lane ends as NO_FIT.
After the first pair the box goes on only if the time left, less 300 s, covers four more at 1.05 times its speed, and before each later
pair only if it covers that one.

**A pair is read only if a box finished it.** One that was cut off is not read and not continued; RESULTS names it and what cut it
off. **If a box dies late** or runs out of time, a second box does go on with the first missing pair whenever all missing pairs and
its set-up, at the first box's allowances, fit in what is left of the ceiling. Nobody chooses. It repeats no finished pair and runs
the same commit. If they do not fit, the lane ends INCOMPLETE: the finished pairs are published as such, and no line is read from
fewer than five.

**A run that fails on a live box is not a lost box.** If a training or test process fails there, the lane ends, NO_FIT for memory
and INCOMPLETE for anything else, and no box follows. **A box whose set-up fails** (install, download or launch check) has measured
nothing. RESULTS names it with its cost and its reason, and its directory is not given to the reducer. The next box takes the next
reading id and starts with the first missing pair, if the rest still fits.

## The lines

The bounds are one-sided at 95% with Student's t. "Gap" is what the cut loses, averaged over the seeds: points
it scores lower, nats its loss is higher. For score and loss the squared error is the variance of the seed-averaged item differences over the number of items, plus
the two models' variances between seeds over five (8 degrees of freedom). If only the cut's scores moved with the seed, 8 would be too
many: the error of these bounds would then be up to 6.8% instead of 5%. If the seeds moved the two models in exactly opposite
directions, it could reach 12.9%.

| line | passes when |
|---|---|
| score | the upper bound of the gap is at most 4.5 points. A lower bound of 4.5 or more reads WORSE, anything between UNRESOLVED |
| learning | in all ten runs the loss on the test answers ends at least 0.25 nats below the untrained model's |
| stability | the gradients broke down in at most 1 of the 5 cut runs |
| speed | non-padding training tokens per second over steps 21 to 200, cut over whole: the lower bound of the mean ratio (paired logs, 4 degrees of freedom) is above 1.10 and no seed is below 1.00 |
| memory | no cut run has more than 22.5 GiB (24,159,191,040 bytes) reserved and held outside the allocator together, and in every pair the cut's training peak is at least 8.3 GB lower allocated and 7.0 GB lower reserved |
| loss | *published, does not decide*: whether the cut's loss on the test answers is higher at all (lower bound above zero), and whether the upper bound is at most 0.015 nats |

**A breakdown** is five steps in a row, after the 20 warmup steps, whose gradient norm is more than ten times the median of the 50
steps before (of all steps before it for steps 21 to 50). This fires on RCT's SQL run and on none of 38 earlier whole-model runs. A
loss that is not a number counts too. The trainer leaves rows whose loss is not a number out of its held-out loss, so a checkpoint
that is broken throughout reads 0.0 there and is the one selected: its test answers are then what the score counts. A breakdown
never stops, repeats or drops a run. **The count of both models stands in the same sentence as the score wherever the result is
stated, also when it is 0 or 1.**

**Why the loss does not decide.** In RCT's SQL run the cut's training loss was already 0.0166 nats higher over the last 60
steps, and nobody has tied such a margin to right answers. A gap that close to 0.015 cannot be placed on either side of it by this
test. What the test can show is whether the cut's loss is higher at all. It is published beside the score with these sentences.

**The cut trains under a limit** of 22.5 GiB on its allocator, set before the load and lifted before the test (RCT's, tried in the
launch check). The whole model has none. Peaks run from the end of the load to the end of training. The time and the
peak of the load are reported without a bar.

## Verdict

`hsr_reduce.py` decides.

| verdict | when | what may be said |
|---|---|---|
| VOID | anything is missing, malformed, unpinned or not what this document describes | nothing |
| NO_FIT | a run ran out of memory | which model, and at what peak |
| INCOMPLETE | fewer than five pairs, whatever the reason | nothing about the lines; the finished pairs are published |
| PASS | every line but the loss passes | with this recipe on this task the cut trains to within 4.5 points of the whole model, at the measured speed and memory |
| WITHIN_BUT | the score passes and another line does not | the score, and the line that failed in the same sentence |
| WORSE | the score reads WORSE | the cut trained worse by more than the margin. It is not recommended |
| UNRESOLVED | the score reads UNRESOLVED | the interval, and that this test does not settle it |

RCT's STOP_SQL stands whatever this says. No verdict changes a default.

## What the test can see

From `hsr_power.py`: the reducer's own rule, 2,000 simulated tests a cell. **How far another seed moves a score or this loss has not
been measured, so every spread below is an assumption.** RESULTS gives the measured ones beside it.

**Score.** The table also assumes that 5% of the items differ between the two models for good and another 5% change from run to run. The
stored answers of RCT and SAPI suggest nearer 2% for good; with that the line reads WITHIN more often (91 and 71% instead of 86 and 66%).

| true gap, points | WITHIN at a spread of 0 / 1 / 1.5 / 2 points | WORSE |
|---|---|---|
| 0 | 100 / 100 / 99 / 92% | 0% |
| 2 | 100 / 86 / 66 / 48% | 0% |
| 3 | 83 / 49 / 35 / 26% | 0% |
| 4.5 | 3 / 3 / 4 / 4% | 2 to 4% |
| 6 | 0% | 80 / 47 / 33 / 26% |
| 8 | 0% | 100 / 98 / 89 / 72% |

**Stability is the likeliest reason for no PASS.** The rate is not known; the only SQL run of the cut on file broke down.

| chance that one cut run breaks down | 5% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|
| the line holds (at most 1 of 5) | 98% | 92% | 74% | 53% | 19% |

**Loss.** Each cell: shown to be higher at all / bound of 0.015 met. The held-out gap of RCT's run was 0.0084, its late training gap 0.0166.

| true gap, nats | spread 0.003 | spread 0.006 | spread 0.012 |
|---|---|---|---|
| 0 | 3 / 100% | 4 / 93% | 5 / 52% |
| 0.004 | 37 / 98% | 20 / 75% | 11 / 36% |
| 0.0084 | 88 / 70% | 54 / 40% | 25 / 18% |
| 0.0166 | 100 / 1% | 97 / 2% | 60 / 3% |

## What HSR cannot say

- Nothing about other tasks, recipes, cuts or models. SQL only: the API task is not run.
- Not that it runs on a 24 GB card. The limit is one on an allocator, on a 32 GB card.
- Not that the cut saves as much with experts in host memory. Reading the code gives about 0.7 GB there, not 9.
- Not what causes a breakdown. The layer norms are recorded to help answer that later.

## Limits and ids

- One package tree for every box, named above; RESULTS names it and any later one. `main` with another tree is not merged into the
  lane's head before the last run.
- Reading ids `hsr-5090-1`, then `-2` for the next box after one that was lost or failed once its install had begun. Retry suffixes
  `-r1` to `-r8` are for a box that never began its install. An id is never reused.
- Everything together costs at most the ceiling on the issue. A launch that could exceed what is left is refused.
- The scripts that rent, install and download are not in this repository.
- Results ship in the pull request that carries this document and the harness.
