# MCR, Amendment 1 (2027-01-01): more room for MATH-500's answers and half of its items, after a first box that left the cut untested

A dated amendment to `bench/mcr/MCR-PREREG.md` (registered at `bf0b3c54` on `registration/mcr`), written after the
first box and before a second. It is pushed alone on `registration/mcr-a1`, which continues that branch, before the kit
changes that carry it out. The arms, the stack and its pins, the prompts, the scoring, the three conditions on the
original, the families' rule, the margins and the verdict table stand, except where a section below says otherwise.

## What the first box read

Reading `mcr-5090-1` ended **UNTESTED**, as the plan rules. On MATH-500 the limit of 1,024 new tokens cut off 88 of the
original's 500 answers (17.6%), and the cut is not run when that share is above 10% on any new test. The other two
conditions held: the original's lowest score on a new test was 79.0%, and 3 of the 256 repeated items changed score.
The cut was not made. Nothing about it was measured.

The limit had been judged against the data set's reference solutions, and the original writes longer than they do. Of
its 412 answers that came to an end, half are longer than 381 tokens and a quarter are longer than 624. The 88 that did
not are workings still under way at the limit, 77 of them on problems of the two highest levels of difficulty. None had
reached an answer line or a boxed answer, so all 88 count as wrong, and the 79.0% is 395 right of the 412 that ended.

This amendment was written knowing the original's answers and scores on all six tests from that box. They do not enter
the second box's verdict, which reads both arms again on one box. The first box's evidence is published with the result.

## A1.1 MATH-500's limit is 2,048 new tokens

`math500`'s limit on new tokens is 2,048 where the plan has 1,024. The other five limits stand, and so does the prompt,
which still asks for a few short steps.

The condition stands as well: if the limit of 2,048 cuts off more than 10% of the original's MATH-500 answers, the
reading is UNTESTED again. The first box cannot say how long the 88 would have become. A log-normal curve through the
lengths it recorded, with those 88 known only to exceed 1,024, puts about 4% of answers above 2,048. That is an
extrapolation, and the condition is there because it may be wrong.

## A1.2 MATH-500 is read on 250 of its 500 items

A batch runs until its longest answer ends, so at twice the limit the same items can take twice the time. To keep the
test's time where the plan had it, half of the items are read:

- from each of the data set's five levels of difficulty, half of its items;
- drawn by one generator started with the plan's seed, 20270101, which takes the levels in rising order;
- where a level's count is odd, the lowest such level gives one item more than half, until 250 are reached.

That is 22 of the 43 items of level 1, 45 of 90, 52 of 105, 64 of 128 and 67 of 134. The draw reads the data set's
`level` field and nothing else: no answer, no length and no score. `mcr_items.py --freeze` writes the 250 ids. The ids
and digests of the other three tests do not change.

The original answers the first 64 of the 250 a second time, as the plan has it for every new test.

## A1.3 What follows for the verdict

- The math family has 1,050 items (800 and 250) where the plan has 1,300, and MATH-500 is 24% of it where it was 38%.
  The rule is the plan's: one loss over the family's items, paired item by item. If the items that one arm gets right
  and the other wrong are a tenth of the family, its standard error is 1.0 point.
- MATH-500's own loss is published beside the family as before, now from 250 pairs. Its standard error is then about
  2 points, so on its own it shows only a large loss. It has no vote, as before.
- An arm that writes longer workings than the other has more of its answers cut off, and those count as wrong. The
  share cut off is published for each arm and each test, as the plan has it.
- A MATH-500 score from this reading is a score on these 250 items under this prompt and limit, not one on the whole
  set.

## A1.4 The second box

- Reading id `mcr-5090-2`, one started box at most. Retry ids `mcr-5090-2-r1` to `-r8` are only for a box that was
  created and did not start. The first box's ids are not used again.
- The ceiling is the second authorization line on the work item, #2404.
- **An early end.** The original's MATH-500 pass is the fourth of its six. If it shows more than 10% of answers cut
  off, the reading is UNTESTED whatever the later passes show, and the box may be stopped there. The passes it had
  finished are published.
- **The stop for time** is the plan's, with the plan's numbers. On the first box the original's arm took 7,958 s at
  6.1 decode steps a second. With this amendment it is estimated at 8,400 s, and at 8,750 s if every MATH-500 batch
  runs to its limit. The cut's arm, which repeats nothing, is estimated at 6,700 s.
