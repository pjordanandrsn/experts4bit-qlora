# MCR read: untrained, the 128-expert cut loses on code, and less than 4 points on math (RECOVER)

Registered in [`MCR-PREREG.md`](MCR-PREREG.md), [Amendment 1](MCR-PREREG-AMENDMENT-1.md) and [Amendment 2](MCR-PREREG-AMENDMENT-2.md)
(#2404). Three boxes, one RTX 5090 each: [`receipts/mcr-5090-1/`](receipts/mcr-5090-1/README.md) under the first plan, which left the
cut untested, [`receipts/mcr-5090-2/`](receipts/mcr-5090-2/README.md) under Amendment 1, which left code unclear, and
[`receipts/mcr-5090-3/`](receipts/mcr-5090-3/README.md) under Amendment 2, which read code again on items that no box had seen.
Qwen3.6-35B-A3B in NF4, greedy, chat prompt with thinking off, no training.

**Verdict: RECOVER.** Untrained and in NF4, the cut loses on code. A test of a repair may be proposed and priced. This says nothing
about any repair.

On 2,551 new code items the cut loses 11.1 points, between bounds of 9.8 and 12.5. Nearly all of it is LeetCode: 356 problems solved
by the original alone against 79 by the cut alone, a loss of 13.3 points. On MBPP's other rows the loss is 1.5 points, between
bounds of -0.9 and 3.8. So the loss is on the harder and longer of the code tests, and much of it comes with answers that do not
end: the cut ran into the limit of 1,024 new tokens on 18.4% of its LeetCode answers and the original on 6.5%, and such an answer
counts as wrong. Where neither arm ran into the limit the cut still loses 5.4 points. On math the second box's reading stands: a loss
of 1.6 points with an upper bound of 2.7, under the 4 points at which a loss would count.

The registered table allows the proposal of a repair test and no more, and none was run. No default or release changes.
[`docs/HALF-SIZE-MOE.md`](../../docs/HALF-SIZE-MOE.md), which describes the cut, gains one line that names this loss.

## The third box: code, on items no box had seen

| right answers, third box | experts per layer | LeetCode, of 2,077 | MBPP's other rows, of 474 |
|---|---|---|---|
| original (`orig256`) | 256 | 1,584 (76.3%) | 401 (84.6%) |
| frozen cut, RAZOR's list (`razor128`) | 128 | 1,307 (62.9%) | 394 (83.1%) |

| what the cut loses | items | right in the original alone / in the cut alone | loss in points (standard error; one-sided 95% bounds) | reads as |
|---|---|---|---|---|
| **code**: `leetcode` and `mbpp2` | 2,551 | 382 / 98 | +11.1 (0.8; +9.8 to +12.5) | a loss |
| `leetcode` | 2,077 | 356 / 79 | +13.3 (1.0; +11.8 to +14.9) | no vote |
| `mbpp2` | 474 | 26 / 19 | +1.5 (1.4; -0.9 to +3.8) | no vote |
| every code item of the second and third boxes | 3,213 | 418 / 116 | +9.4 (0.7; +8.2 to +10.6) | no vote |

`leetcode` is 2,077 of LeetCode's Easy and Medium problems, answered with a whole class at a limit of 1,024 new tokens and run
against the problem's own asserts with the standard library alone. `mbpp2` is the 474 MBPP problems outside the split that the second
box read. Amendment 2 fixed both lists, the limit and the rule before any answer to them existed: these 2,551 items alone decide. A
family reads as a loss when the loss is at least 4 points and its lower bound is above 2, and as nothing to recover when its upper
bound is at most 4.

- **The original can carry the comparison:** yes. Its lowest score on a new test is 76.3%, against a floor of 50%.
  4 of 128 repeated items changed score in batches half as large, against 10 allowed. At most 6.5% of its answers
  to one test were cut off by the limit, against 10% allowed.
- **Cut off by the limit on new tokens** (LeetCode, MBPP's other rows): `orig256` 6.5%, 3.2%;
  `razor128` 18.4%, 4.0%.
  An answer cut off counts as wrong, and none that was cut off passed its tests. Of the 356 LeetCode problems that the original
  alone solved, 197 are answers of the cut that ran into the limit, and of the 79 that the cut alone solved, 10 are the
  original's. On the 1,674 problems where neither answer ran into the limit, the original alone solved 159 and the cut alone 69, a
  loss of 5.4 points. That is a description, with no vote, and those 1,674 were not chosen beforehand.
- **What the answers at the limit are:** workings that reach no answer. None of them closes its code block, which every answer that
  ended does, and on LeetCode 258 of the cut's 383 and 108 of the original's 135 are mostly comment lines. The cut's answers are
  longer throughout: half of the original's LeetCode answers have at most 207 new tokens, and half of the cut's at most 295.
- **Not scored as an answer** (same order): `orig256` 23.7%, 15.4%;
  `razor128` 37.1%, 16.9%.
  That is a program that raised an error, a failed assert included, which is every wrong answer here.
- **The harness reads the earlier tests as NMOE did:** yes. Right answers of SAPI's first 400 items, NMOE's count and then this box's:
  `orig256` SQL 282 and 280, API calls 264 and 266; `razor128` SQL 283 and 279, API calls 261 and 264. Up to 12 apart was allowed.
  Both arms wrote the same answer to 1,600 of these 1,600 items as on the second box.
- **Memory:** the expert modules hold 15.48 GiB with 256 experts and 7.74 GiB with 128. Peak allocated while
  answering: `orig256` 29.81 GiB; `razor128` 21.95 GiB.

The shorter code tests read little loss: HumanEval 1.2 points and MBPP 3.2 on the second box, MBPP's other rows 1.5 here. Amendment 2
said beforehand that interview problems with a hundred asserts each are another kind of item, and that the loss on them need not
equal the loss on HumanEval and MBPP.

## The second box: math, and the first code tests

Its own verdict was UNCLEAR, which decides nothing, and Amendment 2 followed from it. Its reading of math stands.

On math the cut loses 1.6 points over 1,050 items, with an upper bound of 2.7, so that family reads as nothing to recover. On code it
loses 2.7 points over 662 items, between bounds of 0.9 and 4.5. That is under the 4 points at which a loss would count, and its upper
bound is above them, so that family was unclear, and with it the reading. Most of it is MBPP: 33 items right in the original alone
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

- Anything about training, or about a repair. HSR's result on SQL stands whatever this reads.
- Anything about another cut, another size, or a model that narrows its experts. Only this kept list was read.
- Why the cut loses where it does, or why its answers run on.
- What a higher limit on new tokens would read on LeetCode. The answers at the limit had reached no answer by 1,024 tokens, and
  whether more tokens would bring one was not tested.
- That the loss is the same on every kind of code. It is LeetCode's: HumanEval and the two parts of MBPP read 1.2 to 3.2 points.
- How either arm does in full precision. Both are NF4.
- How either arm does with thinking on, with sampling, or under another prompt. One order of items and one decoding setting were read.
- The scores other work reports on these tests. The prompts, the limits and the scoring are this plan's, MATH-500 here is 250 of
  its 500 items, and LeetCode is 2,077 of its Easy and Medium problems. Those are old and public, so both arms may have met them
  in training: the reading compares the two arms and is no score of either.
- Any speed. None was registered.

## Checked

All three boxes' verdicts, the tables and the lines under them recompute from the receipts (`tests/test_mcr_results.py`). Every answer
of all three boxes was scored a second time on another machine and another Python version, the programs in a sandbox with no network
and nothing secret within reach. Every count is the same but one: two of the cut's 2,077 LeetCode answers were wrong on the third
box and right at the second scoring, which counts 1,309 where the box counted 1,307. One is a correct but slow program that ran out
of its 10 seconds on the box. The other returns whichever element a set yields first, and that order changes from run to run,
because the hash seed that the harness sets does not reach a program run in isolated mode. Run 40 times, that program passed 27.
With both counted as right the loss on the new items would be 11.05 points, where the box read 11.13. None of that box's other
5,228 programs scored differently. The 24 other rows that differ, over the three boxes, are API answers whose parse error is worded
differently, scored 0 both times.
