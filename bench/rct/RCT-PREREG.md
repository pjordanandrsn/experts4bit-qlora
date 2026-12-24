# RCT: does a frozen 128-expert cut of Qwen3.6-35B-A3B train as well as the whole model?

Work item and owner line: issue #ISSUE. This document is a draft until its commit is pushed on `registration/rct`, before
any measurement. The box runs that branch's head.

RAZOR's authors (arXiv 2609.30465) publish Qwen3.6-35B-A3B with 128 of 256 experts per layer, chosen once and not
retrained. Lane NMOE read the same cut untrained: 1.4 points below the original on 800 SQL items and 2.1 below on 800
API-call items. The cut is 7.76 GiB smaller in NF4, so SAPI's training recipe, which peaked at 27.08 GB with the whole
model, should fit a 24 GB budget with it. RCT asks what that costs after training: with SAPI's recipe and rows, does the
cut end up within 4.5 points of the whole model? SAPI has already trained and scored the whole model, item by item. Its
receipts are the other arm, so only the cut is run.

## Model, stack and path

- `Nickyang/Qwen3.6-35B-A3B-RAZOR-19B-A3B-E128of256` at `d897617a6431c5c8fca70fd646cb14f7632162e8` (Apache-2.0, 38.9 GB),
  config SHA-256 `ff4aec4bf7c997922191e31618d29149d4bec20d1646ee8d126500286dfa67cc`. Tokenizer and chat template are the
  original's files by digest.
- Its weights were compared with `Qwen/Qwen3.6-35B-A3B` at `995ad96eacd98c81ed38be0c5b274b04031597b0` **by sampling only**.
  All 693 text tensors have the expected type and shape. 653 of them were sampled in 1,497 windows (21 MB from each
  side), expert rows through the published list of kept experts, and every window was equal. All 40 routers had been
  compared whole. So "the original's own weights, cut" is well supported, not proven.
- Package tree `95f35d24363353ac4e74d829f3c0d3f00df58cfd` and SAPI's kernel and library versions (`rct_reduce.py`,
  `PINS`). `main` is recorded, not pinned. If the package or the stack moves first, an amendment comes before the launch.
- One H100, SAPI's card class. The package trainer runs unchanged (`train.main()`, `FAST_TRAIN=1`), experts resident in NF4
  with compressed absmax. Rows, recorder, generation and scoring are SAPI's code, called unchanged.
- Before the first step the kit stops unless both expert stacks and the router of all 40 layers hold 128 experts: the
  loader does not compare the stacks with the config (#2325).

**The package changed after SAPI ran** (#2321: the token budget is halved after an out-of-memory error and the order of
rows no longer depends on it). On SAPI's own rows, whose digests match its receipts, the old and the new trainer give the
same 800 micro-batches for each task. On a tiny model with stand-in kernels they give the same losses, the same adapter
file and the same answers. The change should therefore not separate the two arms. On the real model this is not measured.

## Recipe

SAPI's, for each task: rank 2, alpha 4, experts and attention, LR 2e-4, 200 steps with 20 warmup, SEQ 1024, TOKEN_BUDGET
2048, GRAD_ACCUM 4, bf16 adapters, seed 3, its 8,000 SQL or 3,000 API rows. The digests of the encoded rows must equal
those in SAPI's receipts. The checkpoint with the lowest held-out loss at steps 50, 100, 150 and 200 is reloaded and
answers its own task's 800 items: raw prompt, greedy, batches of 128, at most 320 new tokens.

## The memory cap

The process that loads and trains may reserve at most 22.5 GiB (24,159,191,040 bytes) of the card: a 24 GB card less an
allowance of about 1.5 GiB for the driver and the process. The limit is set before the model is loaded and lifted before
the answers, whose batches of 128 are SAPI's and not a claim about a small card. A check before the weights are downloaded
shows that the limit lets through an allocation just below it, refuses one just above it, and is gone once lifted.

An out-of-memory error under the cap ends the run as NO_FIT: a smaller token budget would be another recipe. Peak allocated
and reserved bytes are recorded, and what the card holds outside this allocator. If the card did not have 8 GiB more than
the cap to give, the error was not the cap's and the reading is VOID.

## Runs

Two processes, seed 3, no retries: SQL, then API. The API task is not started when the SQL reading already rules WITHIN
out. The runner starts a task only if the time left, less a reserve of 300 s, covers it: 2,000 s for the first, which is
an allowance; for the second, 150 s to load and 1.25 times the first one's training and three times its answering. (SAPI's
runs took 1,180 and 1,160 s to train and 90 and 273 s to answer.) Otherwise it records the stop, and the reducer
recomputes it.

## Verdict

`rct_reduce.py` decides. A task's **loss** is the share of the 800 items the whole model answers correctly less the cut's,
and its **standard error** is the paired one over the items. **Pooled**, the loss is the mean of the two tasks', and the
standard error is the root of the summed squares, halved. SAPI's trained models have 588 SQL and 567 API items right. A
task is **met** when the cut has at most 36 fewer right (at least 552 and 531) and its held-out loss fell at least 90% as far
as SAPI's did (0.438 and 0.233 nats). The second half is there because 552 is about what the *untrained* original scores on
the raw SQL prompt (554): a cut that learned nothing could pass the first.

| verdict | when | what may be said |
|---|---|---|
| VOID | anything is missing, malformed, unpinned, or not what this document describes | nothing |
| REPRICE | the runner stopped for time | nothing. Propose a new budget |
| NO_FIT | out of memory under the cap | this recipe does not fit a 22.5 GiB allocator limit with the cut |
| STOP_SQL | the SQL task is not met | on SQL this trained cut did not meet the bar. No claim that the pooled loss is above it |
| WITHIN | both tasks are met, and pooled loss + 2 standard errors is at most 4.5 points | in one run each, the frozen half-size model trained to within 4.5 points of the whole one on these two tasks, under a 24 GB cap on an H100 |
| OUTSIDE | pooled loss - 2 standard errors is at least 4.5 points | in one run each, the cut trained worse than the whole model by more than the margin |
| UNRESOLVED | none of the above | the numbers, and that this run does not settle it |

WITHIN allows a documentation entry that names the repository, revision, result and margin, and names expert offload beside it as
the way to fit the whole model on a small card without a cut. No other verdict allows one. None changes a default, and none
starts a second run.

**Why 4.5 points, and what it can see.** The margin is an engineering bar, chosen as the smallest that a cut with the
untrained loss would usually meet. `rct_power.py` simulates the reducer's own rule (20,000 runs a cell; the same true loss
on both tasks; "flips" is the share of items on which the two models differ):

| true loss, points | WITHIN at 10 / 15 / 20% flips | OUTSIDE | STOP_SQL |
|---|---|---|---|
| 0 | 100 / 100 / 99% | under 0.5% | under 0.5% |
| 2 | 88 / 73 / 61% | under 0.5% | 1 to 3% |
| 3 | 46 / 31 / 23% | under 0.5% | 7 to 13% |
| 4.5 | 2 / 2 / 1% | under 0.5% | 48% |
| 6 | under 0.5% | under 0.5% | 84 to 91% |

The rest is UNRESOLVED. A bad cut therefore mostly ends as STOP_SQL. OUTSIDE needs a cut that meets SQL and fails API badly. The table assumes the
held-out rule is met and leaves out the spread between training runs, which nobody has measured here and which makes every
cell less sharp.

## What RCT cannot say

- **One run each.** The standard error covers the items, not the seed or the box. The whole model was trained on another
  box, on another day, with the package before #2321.
- Not that training helps on these tasks. SAPI ended on that: its gains were 2.5 and 1.4 points.
- Not that this runs on a 24 GB card. The cap is an allocator limit on an H100, and the card has other uses for its memory.
- Not that the cut is the only way to fit one, or faster than offload. Neither is measured.
- Nothing about other tasks, recipes, cuts or models, long inputs, or bf16 weights. RAZOR's list was made from text that
  includes code and tool calls, which favours it here. Its authors later fixed their selection code; this is their
  published list.

## Limits and ids

- Reading id `rct-h100-1`, one started box at most. Retry ids `rct-h100-1-r1` to `-r8` are only for a box that was created
  and did not start. An id is never reused.
- Everything together costs at most the ceiling in the owner line on the issue. A launch that could exceed what is left of
  it is refused.
- A box runs at most 8,400 s from its creation: 500 s to boot, 3,000 s of set-up, 4,600 s for the run with the runner's
  reserve, 300 s for the way back. The box checks that the last three are left before it installs anything.
- A box that began its install and gave no verdict other than VOID, or was not read, ends the lane. No automatic retry.
- The scripts that rent, guard, install and download are not in this repository.
- Results ship in the pull request that carries this document and the harness.
