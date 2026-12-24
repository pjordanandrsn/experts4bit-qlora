# RCT: does a frozen 128-expert cut of Qwen3.6-35B-A3B train as well as the whole model?

Work item and owner line: issue #2341. This document is a draft until its commit is pushed on `registration/rct`, before
any measurement. The box runs that branch's head.

RAZOR's authors (arXiv 2609.30465) publish Qwen3.6-35B-A3B with 128 of 256 experts per layer, chosen once and not
retrained. Lane NMOE read a cut made from their list, untrained and with the chat prompt: 1.4 points below the original on
800 SQL items and 2.1 below on 800 API-call items.

In NF4 the cut is 7.76 GiB smaller. SAPI's training recipe peaked at 27.08 GB with the whole model on the API task, so with
the cut it should fit a 24 GB budget. (On the SQL task the same counter also held answers in batches of 128, so that
training peak is not known.) RCT asks what this costs after training: with SAPI's recipe and rows, does the cut end up
within 4.5 points of the whole model? SAPI has already trained and scored the whole model, item by item. Its receipts are
the other arm, so only the cut is run.

## Model, stack and path

- `Nickyang/Qwen3.6-35B-A3B-RAZOR-19B-A3B-E128of256` at `d897617a6431c5c8fca70fd646cb14f7632162e8` (Apache-2.0, 38.9 GB),
  config SHA-256 `ff4aec4bf7c997922191e31618d29149d4bec20d1646ee8d126500286dfa67cc`. Tokenizer and chat template are the
  original's files by digest.
- Its weights were compared with `Qwen/Qwen3.6-35B-A3B` at `995ad96eacd98c81ed38be0c5b274b04031597b0` **by sampling only**.
  All 693 text tensors have the expected type and shape. 653 of them were sampled in 1,497 windows (21 MB from each
  side), expert rows through the published list of kept experts, and every window was equal. All 40 routers had been
  compared whole. So "the original's own weights, cut" is well supported, not proven.
- Package tree `95f35d24363353ac4e74d829f3c0d3f00df58cfd` and SAPI's kernel and library versions (`rct_reduce.py`,
  `PINS`). If `main`'s package moves before this registration is pushed, the pin and this document change first.
- One H100, SAPI's card class. The package trainer runs unchanged (`train.main()`, `FAST_TRAIN=1`), experts resident in NF4
  with compressed absmax. Rows, recorder, generation and scoring are SAPI's code, called unchanged.
- Before the first step the runner stops unless both expert stacks and the router of all 40 layers hold 128 experts and
  the 58,101,760 trainable parameters are those of 128: the loader does not compare the stacks with the config (#2325).
- A launch check in its own process comes before the weights are downloaded. It records the commit, the stack, the card,
  the config and the digests of the encoded rows, and tries the memory cap. Any difference from the pins or from the rows
  in SAPI's receipts is VOID.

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
the answers, whose batches of 128 are SAPI's and not a claim about a small card. The launch check shows that the limit lets
through an allocation 256 MiB below it, refuses one 256 MiB above it, and is gone once lifted. torch 2.8.0 holds the size of
a request to the limit and then maps whole segments of 20 MiB, so reserved memory may end up to one segment above it.

An out-of-memory error under the cap ends the run as NO_FIT: a smaller token budget would be another recipe. Peak allocated
and reserved bytes are recorded from the end of the model load, where the trainer resets the counters (the limit covers the
load too), and what the card holds outside this allocator. Two cases are VOID, because the error was then not this
recipe's under the cap: the card did not have 8 GiB more than the cap to give, or less than half of the cap was ever
reserved. The second covers the load only, because the loaded cut alone holds more than half. The size of the refused
request is not recorded. A NO_FIT is therefore reported with its peak, and if that is far below the cap, the reading says
that one large request was refused.

## Runs

Two processes, seed 3, no retries: SQL, then API. The API task is not started when the SQL reading already rules WITHIN
out. The runner starts a task only if the time left, less a reserve of 300 s, covers it: 2,000 s for the first, which is
an allowance; for the second, 150 s to load and 1.25 times the first one's training and three times its answering. (SAPI's
runs took 1,180 and 1,160 s to train and 90 and 273 s to answer.) Otherwise it records the stop, and the reducer
recomputes it. A task that is started and still running at the reserve is ended, and the reading is VOID.

## Verdict

`rct_reduce.py` decides. A task's **loss** is the share of the 800 items the whole model answers correctly less the cut's,
and its **standard error** is the paired one over the items. **Pooled**, the loss is the mean of the two tasks', and the
standard error is the root of the summed squares, halved. SAPI's trained models have 588 SQL and 567 API items right. A
task is **met** when the cut has at most 36 fewer right (at least 552 and 531) and its held-out loss fell at least 90% as far
as SAPI's did (0.438 and 0.233 nats). The second half is there because 552 is about what the *untrained* original scores on
the raw SQL prompt (554): a cut that learned nothing could pass the first. It shows that the cut learned, not that it ends at
the same held-out loss, because each model's fall is counted from its own start.

| verdict | when | what may be said |
|---|---|---|
| VOID | anything is missing, malformed, unpinned, or not what this document describes | nothing |
| REPRICE | the runner did not start a task for lack of time | nothing. Propose a new budget |
| NO_FIT | out of memory under the cap | this recipe does not fit a 22.5 GiB allocator limit with the cut |
| STOP_SQL | the SQL task is not met | on SQL this trained cut did not meet the bar. No claim that the pooled loss is above it |
| WITHIN | both tasks are met, and pooled loss + 2 standard errors is at most 4.5 points | in one run each, the frozen half-size model trained to within 4.5 points of the whole one on these two tasks, under a 24 GB cap on an H100 |
| OUTSIDE | pooled loss - 2 standard errors is at least 4.5 points | in one run each, the cut trained worse than the whole model by more than the margin |
| UNRESOLVED | none of the above | the numbers, and that this run does not settle it |

WITHIN allows a documentation entry that names the repository, revision, result and margin, and names expert offload beside it as
the way to fit the whole model on a small card without a cut. No other verdict allows one. None changes a default, and none
starts a second run.

**Why 4.5 points, and what it can see.** The margin is an engineering bar. It was chosen so that a cut that loses after
training what it loses untrained reads WITHIN in 94 / 82 / 70% of cases at 10 / 15 / 20% flips, before any spread between
training runs. "Flips" is the share of
items on which the two models differ: 7 and 9% for NMOE's untrained arms, not known for trained ones. `rct_power.py`
simulates the reducer's own rule (20,000 runs a cell, the same true loss on both tasks):

| true loss, points | WITHIN at 10 / 15 / 20% flips | OUTSIDE | STOP_SQL |
|---|---|---|---|
| 0 | 100 / 100 / 99% | under 0.5% | under 0.5% |
| 2 | 88 / 74 / 60% | under 0.5% | 1 to 3% |
| 3 | 45 / 31 / 22% | under 0.5% | 7 to 13% |
| 4.5 | 2 / 2 / 1% | under 0.5% | 48% |
| 6 | under 0.5% | under 0.5% | 85 to 91% |

The rest is UNRESOLVED. A bad cut therefore mostly ends as STOP_SQL. OUTSIDE needs a cut that meets SQL and fails API badly.
The table assumes the held-out rule is met and leaves out the spread between training runs, which nobody has measured
here. As an example: if a second run of the same training moved each model's score on each task by 1.5 points (one
standard deviation, assumed), a true loss of 4.5 points would read WITHIN in about 12% of cases instead of 2%, at 15%
flips.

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

- **Which package this is about.** This lane follows the rule in AGENTS.md section 10 for a lane whose pull request changes
  no file under `experts4bit_qlora/`. It reads one package tree, `95f35d24363353ac4e74d829f3c0d3f00df58cfd`, `main`'s own
  when this registration is pushed. Every box of the lane installs it, a retry included (the kit refuses any other), and a
  `main` with another package tree is not merged into the lane's head before the last run. If `main`'s package changes
  before this pull request merges, the read stays about the installed tree. RESULTS names both trees and lists the changes
  between them; a changed file that the lane imports or runs touches the measured path unless RESULTS says why it does
  not. RESULTS, any claim row and any documentation entry name the installed tree and claim nothing about a newer one.
- Reading id `rct-h100-1`. One box at most begins its install. Retry ids `rct-h100-1-r1` to `-r8` are only for a box that
  was created and never got that far: it did not start, or its first check refused it (pins, time left, a used host, disk,
  memory). An id is never reused.
- Everything together costs at most the ceiling in the owner line on the issue. A launch that could exceed what is left of
  it is refused.
- A box runs at most 8,400 s from its creation: 500 s to boot, 3,000 s of set-up, 4,600 s for the run with the runner's
  reserve, 300 s for the way back. The box checks that the last three are left before it installs anything.
- A box that began its install and gave no verdict other than VOID, or was not read, ends the lane. No automatic retry.
- The scripts that rent, guard, install and download are not in this repository.
- Results ship in the pull request that carries this document and the harness.
