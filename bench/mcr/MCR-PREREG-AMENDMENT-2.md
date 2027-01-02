# MCR, Amendment 2 (2027-01-01): the code family read again on items no box has read, after a reading that left it unclear

A dated amendment to `bench/mcr/MCR-PREREG.md` (registered at `bf0b3c54` on `registration/mcr`) and to its Amendment 1
(`56f14d88` on `registration/mcr-a1`), written after the second box and before a third. It is pushed alone on
`registration/mcr-a2`, which continues from the published result, before the kit changes that carry it out. The arms, the
stack and its pins, the decoding, the three conditions on the original, the control on SAPI's items, the rule for a
family and its margins stand, except where a section below says otherwise.

## What the second box read

Reading `mcr-5090-2` ended **UNCLEAR** ([`RESULTS-mcr.md`](RESULTS-mcr.md)). On math the cut loses 1.6 points over 1,050
items, with an upper bound of 2.7: nothing to recover. On code it loses 2.7 points over 662 items, between bounds of 0.9
and 4.5: neither a loss nor nothing to recover. Only 54 of the 662 code items were answered correctly by one arm alone,
and the plan had said that so few would most likely leave a true loss between 1 and 6 points unclear.

The plan gives UNCLEAR no sequel: it is published and decides nothing. This amendment adds one further reading of the
code family and no more than that one.

It was written knowing every answer and score of both arms on the second box. None of them enters the third box's
verdict, which reads both arms on items that no box has read.

## A2.1 Two code tests of items not read so far

| test | items | source | limit on new tokens |
|---|---|---|---|
| `leetcode` | 2,077 | `newfacade/LeetCodeDataset` at `215604ae`, both of its files: the problems its `difficulty` field calls Easy or Medium | 1,024 |
| `mbpp2` | 474 | `google-research-datasets/mbpp` at the revision the plan pins, configuration `full`: its `train`, `validation` and `prompt` splits, which is every row outside the test split that the plan read | 512 |

- **Why these.** Both are scored as the plan scores code: the answer is run with the item's own tests, in a process with
  limits and with nothing secret within reach. MBPP's other splits are the same test as before, so their prompt, limit
  and scoring are the plan's, unchanged. The other set gives function-level problems with a `check` function of about a
  hundred asserts each.
- **Why not the Hard problems.** The choice reads the data set's `difficulty` field and nothing else. A problem that
  both arms fail says nothing about the cut and costs as much time as one that does, and a test on which the original
  is right less than half of the time cannot carry a comparison under the plan's first condition.
- **The prompt** of `leetcode` gives the problem's text and the data set's starter code, and asks for the whole class
  in one code block and nothing else. The program that is run is the data set's own imports and helpers, the answer,
  the data set's `check` function, and a call of it on the entry point the data set names.
- **These programs see Python's standard library alone.** An answer that imports anything else fails, on the box and
  at the second scoring alike. MBPP's programs run as the plan has them.
- **Left out at the freeze, by rule:** a problem whose text is longer than 2,600 characters (25 of the Easy and
  Medium ones), so that the longest prompt and its answer stay inside what a batch of 32 was measured to hold on the
  second box; and, by name, one whose own reference solution does not pass in this harness within 3 seconds
  (82: 60 import a module outside the standard library, 22 take longer). The 3 seconds leave a slower
  host room under the 10 seconds a program is given. `mcr_ids_code.json` holds the ids and the digests, and
  `mcr_items.py --freeze --reading code` writes it. No answer and no score was read to choose an item.
- **The limit of 1,024** for `leetcode` is judged from the model's own answers, as Amendment 1 learned to: the longest
  answer of the original to HumanEval that came to an end had 657 tokens, and the reference solutions here are shorter
  than 400 tokens for 99 in 100 problems. It remains a judgment, since no answer of either arm to these items exists.
  The answers that ran into the limit on MBPP were workings written into comments, and a longer limit does not end
  those.

## A2.2 The reading

- The box runs `mcr_run.py --reading code`. Each arm answers SAPI's first 400 SQL and 400 API items, then `leetcode`,
  then `mbpp2`. The original then answers the first 64 items of each of the two again, in batches half as large.
- **The control** is the plan's, on this box's own answers: each of the four counts within 12 of NMOE's.
- **The three conditions** are the plan's, read on the two new tests: the original's score on each is at least 50%, at
  most 8% of its 128 repeated items change score, and at most 10% of its answers to either test are cut off by the
  limit. If one fails, the reading is UNTESTED and the cut is not made.
- **The family** is code: `leetcode` and `mbpp2`, 2,551 items. Its loss, its bounds and its state follow the plan's
  rule, from this box's items alone.
- **The verdict**, after VOID, UNTESTED, REPRICE and UNMATCHED as the plan has them:

| verdict | when | what it licenses |
|---|---|---|
| RECOVER | on these items the cut loses at least 4 points, and the lower bound of the loss is above 2 points | as the plan: untrained and in NF4 the cut loses on code. A test of a repair may be proposed and priced. Nothing about any repair |
| NOTHING_TO_RECOVER | on these items the upper bound of the loss is at most 4 points | with math as the second box read it, the cut stays within 4 points on both families. [`docs/HALF-SIZE-MOE.md`](../../docs/HALF-SIZE-MOE.md) may report the tests of both readings, and no more |
| UNCLEAR | neither | published. Decides nothing. No third reading of more items is proposed on these grounds |

Each test's own loss, the items won and lost, the share of answers that could not be scored and the share cut off by the
limit are published for both arms, without a vote. So is the loss over every code item of the second and the third box
together, 3,213 items.

## A2.3 What this reading can and cannot show

- **Two looks.** This is a second reading of one question after a first that was unclear. Each reading's bounds are
  its own and are not widened for that. A cut that truly loses exactly 4 points on code reads as nothing to recover
  once in twenty at either look.
- **What these item counts can show.** If one item in ten to one in seven is answered correctly by one arm alone, the
  standard error over 2,551 items is 0.6 to 0.8 points, and a bound lies 1.0 to 1.3 points from the loss that is read.
  A cut that truly loses 2 points then reads NOTHING_TO_RECOVER at least five times in six. One that truly loses 2.7
  points, which is what the second box read, does so in half to two thirds of readings, and one that loses 3.2 points
  in about a third. A true loss of 5 points reads RECOVER nine times in ten. A true loss between 3 and 5 points most
  likely stays UNCLEAR, and no number of items within reach here settles one that lies at the margin.
- **Another kind of item.** Interview problems with a hundred asserts each are not MBPP's short tasks. The loss read
  here is a loss on these two tests. It need not equal the loss on HumanEval and MBPP, whose reading stands as it was
  published.
- **Old and public problems.** Both arms may have met them in training, and both hold the same weights for every
  expert that was kept. The reading compares the two arms and is no score of either.
- Math is not read again.

## A2.4 The third box

- Reading id `mcr-5090-3`, one started box at most. Retry ids `mcr-5090-3-r1` to `-r8` are only for a box that was
  created and did not start. The earlier boxes' ids are not used again.
- The ceiling is the third authorization line on the work item, #2404.
- **An early end.** `leetcode` is the third of the original's four passes. If it shows a score under 50% or more than
  10% of answers cut off, the reading is UNTESTED whatever the later passes show, and the box may be stopped there. The
  passes it had finished are published.
- **The stop for time** is the plan's rule with one number changed: the original's arm needs 17,500 s left before it
  starts, where the plan has 9,000. On the second box both arms decoded about six steps a second in batches of 32, and
  nearly every MBPP batch ran to its limit because one answer in sixteen did. If every batch does so here, the
  original's arm is estimated at 14,900 s and the cut's at 14,200 s, the running of the programs included.
- Every answer is scored a second time on another machine, as the plan has it.
