# MCR read: untrained, the 128-expert cut loses less than 4 points on math, and code is not settled (UNCLEAR)

Registered in [`MCR-PREREG.md`](MCR-PREREG.md) and [Amendment 1](MCR-PREREG-AMENDMENT-1.md) (#2404). Two boxes, one RTX 5090 each:
[`receipts/mcr-5090-1/`](receipts/mcr-5090-1/README.md) under the first plan, which left the cut untested, and
[`receipts/mcr-5090-2/`](receipts/mcr-5090-2/README.md) under the amendment. Qwen3.6-35B-A3B in NF4, greedy, chat prompt with thinking
off, no training.

**Verdict: UNCLEAR.** Published as read. It decides nothing: no repair test is proposed on these grounds, and
[`docs/HALF-SIZE-MOE.md`](../../docs/HALF-SIZE-MOE.md) does not change.

On math the cut loses 1.6 points over 1,050 items, with an upper bound of 2.7, so that family reads as nothing to recover. On code it
loses 2.7 points over 662 items, between bounds of 0.9 and 4.5. That is under the 4 points at which a loss would count, and its upper
bound is above them, so that family is unclear, and with it the reading. Most of it is MBPP: 33 items right in the original alone
against 17 in the cut alone. The plan said beforehand that for a true loss on code between 1 and 6 points this is the likely reading
of 662 items. Nothing to recover means less than 4 points, not no loss: both families' lower bounds are above zero.

| right answers, second box | experts per layer | GSM8K, of 800 | MATH-500, of 250 | HumanEval, of 164 | MBPP, of 498 |
|---|---|---|---|---|---|
| original (`orig256`) | 256 | 752 (94.0%) | 223 (89.2%) | 157 (95.7%) | 394 (79.1%) |
| frozen cut, RAZOR's list (`razor128`) | 128 | 739 (92.4%) | 219 (87.6%) | 155 (94.5%) | 378 (75.9%) |

| what the cut loses | items | right in the original alone / in the cut alone | loss in points (standard error; one-sided 95% bounds) | reads as |
|---|---|---|---|---|
| **math**: `gsm8k` and `math500` | 1,050 | 32 / 15 | +1.6 (0.7; +0.5 to +2.7) | nothing to recover |
| **code**: `humaneval` and `mbpp` | 662 | 36 / 18 | +2.7 (1.1; +0.9 to +4.5) | unclear |
| `gsm8k` | 800 | 25 / 12 | +1.6 (0.8; +0.4 to +2.9) | no vote |
| `math500` | 250 | 7 / 3 | +1.6 (1.3; -0.5 to +3.7) | no vote |
| `humaneval` | 164 | 3 / 1 | +1.2 (1.2; -0.8 to +3.2) | no vote |
| `mbpp` | 498 | 33 / 17 | +3.2 (1.4; +0.9 to +5.5) | no vote |

A family reads as a loss when the loss is at least 4 points and its lower bound is above 2, and as nothing to recover when its upper
bound is at most 4.

- **The original can carry the comparison:** yes. Its lowest score on a new test is 79.1%, against a floor of 50%.
  6 of 256 repeated items changed score in batches half as large, against 20 allowed. At most 6.8% of its answers
  to one test were cut off by the limit, against 10% allowed.
- **Cut off by the limit on new tokens** (GSM8K, MATH-500, HumanEval, MBPP): `orig256` 1.9%, 6.8%, 1.8%, 6.2%;
  `razor128` 3.0%, 9.2%, 1.2%, 4.8%.
  An answer cut off counts as wrong, and on both math tests more of the cut's answers were. Of the 32 math items that the original
  alone got right, 20 are answers of the cut that ran into the limit, and of the 15 that the cut alone got right, 7 are the
  original's. That is a description, with no vote.
- **Not scored as an answer** (same order): `orig256` 1.9%, 6.8%, 4.3%, 20.9%;
  `razor128` 2.9%, 9.2%, 5.5%, 24.1%.
  On the math tests that is an answer with no answer line. On the code tests it is a program that raised an error, a failed assert
  included, which is every wrong answer there.
- **The harness reads the earlier tests as NMOE did:** yes. Right answers of SAPI's first 400 items, NMOE's count and then this box's:
  `orig256` SQL 282 and 280, API calls 264 and 266; `razor128` SQL 283 and 279, API calls 261 and 264. Up to 12 apart was allowed.
- **Memory:** the expert modules hold 15.48 GiB with 256 experts and 7.74 GiB with 128. Peak allocated while
  answering: `orig256` 29.35 GiB; `razor128` 21.49 GiB.

## The first box

`mcr-5090-1` ran the plan as first registered: all 500 MATH-500 items at a limit of 1,024 new tokens. 88 of the original's 500
answers (17.6%) were cut off there, against 10% allowed, so it ended UNTESTED and the cut was not made. Amendment 1 doubled
that limit and halved the items, and the second box read both arms again. The amendment put about 4% of the original's answers
above the new limit; the second box read 6.8%.

| right answers, original | SQL, of 400 | API calls, of 400 | GSM8K, of 800 | MATH-500 | HumanEval, of 164 | MBPP, of 498 |
|---|---|---|---|---|---|---|
| first box | 280 | 266 | 752 | 395 of 500, limit 1,024 | 157 | 394 |
| second box | 280 | 266 | 752 | 223 of 250, limit 2,048 | 157 | 394 |

On the 250 MATH-500 items both boxes read, the first box's original had 199 right and 45 cut off, and the second has
223 and 17. On the other five tests, whose items and limits did not change, the two boxes' originals wrote the same
answer to 2,262 of 2,262 items and got the same score on 2,262.

## What it does not show

- Anything about training. HSR's result on SQL stands whatever this reads.
- Anything about another cut, another size, or a model that narrows its experts. Only this kept list was read.
- Why the cut loses where it does.
- How either arm does in full precision. Both are NF4.
- How either arm does with thinking on, with sampling, or under another prompt. One order of items and one decoding setting were read.
- The scores other work reports on these tests. The prompts, the limits and the scoring are this plan's, and MATH-500 here is 250 of
  its 500 items.
- Any speed. None was registered.

## Checked

Both boxes' verdicts, the tables and the lines under them recompute from the receipts (`tests/test_mcr_results.py`). Every answer of
both boxes was scored a second time on another machine and another Python version, the programs in a sandbox with no network and
nothing secret within reach: every count is the same. The 14 rows that differ are API answers whose parse error is worded differently,
scored 0 both times. No default, claim or release changes.
