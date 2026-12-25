# XSK: does an adapter trained on SQL cost the model its API calls?

This document is a draft until its commit is pushed on `registration/xsk`, before any measurement. The box runs that branch's head.

Published work filters a finished adapter so that it keeps what it was trained for and disturbs less of the rest (arXiv 2612.31817). That
is worth trying here only if our adapters disturb something. The one figure we have cannot say so: an SQL adapter scored 36.0 % on API
calls on the bare prompt, where the model without it scores 5.0 % ([SAPI](../sapi/RESULTS-sapi.md)). In chat form the model scores 69.5 %, and no adapter
was ever asked in chat form.

**Question.** In chat form, does either SQL adapter of the half-size test lose at least 5 points on API calls against its own base?

## Models and adapters

| | model | adapter, sha256 | held-out SQL loss HSR read, without and with it |
|---|---|---|---|
| whole | `Qwen/Qwen3.6-35B-A3B` at `995ad96eacd98c81ed38be0c5b274b04031597b0` | `fd6a5942f25b21468c83cee188893418dd4a4af24d8e19f76d290f05869100de` | 0.5875 and 0.1395 nats |
| cut | `Nickyang/Qwen3.6-35B-A3B-RAZOR-19B-A3B-E128of256` at `d897617a6431c5c8fca70fd646cb14f7632162e8` | `10f716472da8aaef39723d23493a8cae6fb9eb34ff5da4f023d7139cfb2eca77` | 0.5060 and 0.1416 nats |

The adapters are [HSR](../hsr/RESULTS-hsr.md)'s, seed 11, step 200, which is also the step HSR tested: rank 2, experts and attention, SQL only. The files are
not published, their digests are. Nothing is trained here.

**Stack.** Package tree `45c8e21b547f45e611eee689ff454472b83aa5ee`; kernel and libraries as in SAPI. Experts in NF4 on the card. One 32 GB card (RTX 5090).

## Measurement

One process per model, the whole model first. The package trainer builds the model and is stopped at its first evaluation, where every adapter is zero.
The model answers SAPI's 800 API test items. Then the adapter is copied into the same loaded model, and it answers the same items again.
Chat template with thinking off, greedy, batches of 32, at most 320 new tokens, SAPI's scorer. Both arms get the same prompts in the same batches.

**Is the adapter in use?** Both arms first read the loss of SAPI's 64 held-out SQL rows. Each must be within 0.01 nats of HSR's. An adapter
that is missing, wrong or not applied misses that by 0.36 nats or more, and the run is VOID.

A launch check records the commit, stack, card, both configs, both adapter files, the items and all prompts before any weight is loaded. The
items are compared with SAPI's frozen digests there and again by each model's process, so a changed reference answer is refused too.

## Verdict

`xsk_reduce.py` decides. The loss is the base's right answers less the adapter's, on the same items.

| verdict | when | what follows |
|---|---|---|
| VOID | evidence is missing, malformed or unpinned | nothing |
| LOSS | either adapter loses at least 40 of the 800 (5 points) | a plan for a repair trial on that adapter may be written, with its own price. Nothing starts from this verdict |
| INCOMPLETE | no such loss, and a model was not read | nothing. The finished model is published. No second box |
| NO_LOSS | both adapters lose fewer than 40 | **the idea ends here:** no filtering trial on these adapters, on this skill or another chosen afterwards |

Published beside it and deciding nothing: items won, items lost to an answer that no longer parses and to a wrong call, each by its own count, the paired
standard error, answers that do not parse, and the untrained counts of
[NMOE](../nmoe/RESULTS-nmoe.md) for the same models, items and batches (555 and 538 right).

**What the line can see.** The chance that one adapter with this true loss is read as LOSS, if 15 % of the items change score:

| true loss, points | read as LOSS |
|---|---|
| 0 | under 1 % |
| 2.5 | 4 % |
| 5 | 52 % |
| 7.5 | 97 % |

So a real loss of 5 points is missed about every second time. That is accepted: a loss that small leaves a filter little to win back.

## Time and money

The first model starts only if 2,400 s are left before the 300 s kept in reserve, the second only if 1.25 times the first one's time is.
One reading of these 800 items at this batch size took NMOE 753 s on the whole model and 719 s on the cut, on such a card. The ceiling is on the work item, and one box is all there is. A box that
never began its set-up may be replaced once if the ceiling still covers a full one.

## What it cannot say

- Anything about another skill, prompt form, recipe, rank or seed. There is one adapter of each model.
- Whether filtering repairs a loss.
- That an adapter keeps its SQL score in chat form. It was trained and tested on the bare prompt.
