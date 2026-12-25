# KBS amendment 2 (2026-12-25): the second machine may have a faster processor

Work item: #2391. It holds once this file is on `registration/kbs`, and only for the side `kbs-5090-2`, whose card tests have not begun. The [plan](KBS-PREREG.md) and
[amendment 1](KBS-PREREG-AMENDMENT-1.md) keep their bytes, SHA-256 `f498ed3ce74b70c2d77ab6b453225577eef2b698ac2b3751d123d25162b4c2f4` and
`eb935bf80e6b26fc3f8af003fe373d9b6dbb81b84303579afdd4566ffd418a61`. So does everything that the first side ran with.

**This makes the rule for the release easier, after the first side has run its four draws.** A faster core shortens the host's share of a step, so 1,925 ms is easier to meet. The result
therefore gets a weaker sentence, and what the plan alone would say is printed beside it.

## Why, and who knew what

- **No machine of the plan was to be had.** Four attempts on the second side ended before a start: one was refused at the door for its driver, three never came up or never let us in. After the last
  of them, in 189 readings of the offers from 17:51 to 18:57 UTC, no machine that the plan or amendment 1 allows was free, but for the two that had already failed so.
- **Nobody who decides here knows a time of the first side**: not the author, not the maintainer, not the reviewer. Its four step times were seen once by someone outside this lane, during a search
  through files. They passed no value on and have no part in this lane.

## The rule for the second side

1. **The upper limit of 19.0 Mops for one core falls, at the door and in the scorer. The lower one, 15.0, stays**, and so does Python 3.11.
2. **Any processor may join.** All other conditions of amendment 1 stay: the card, driver 580 to 614, a power limit of at least 520 W, the lane's other limits. So does what keeps a machine out:
   it is the first machine or on either list already, or a door or a clock check refused an earlier box on it. A core that was ever read under 15.0 at a start under Python 3.11 keeps it out too; one
   that was read above 19.0 no longer does.
3. **A machine that the plan or amendment 1 allows goes first**, if one is free at that moment. Otherwise it is the first free one in the order in which the machines joined: an earlier reading of
   the offers before a later one, and within one reading by their ids as numbers. Nobody chooses, and no step time enters.

## What is said

**Of the class is a machine whose core reads 15.0 to 19.0 both at the start and at the door.** Until now the door kept the faster ones out, so the start reading was enough. Both readings are published.

| first side | second side | the release |
|---|---|---|
| meets it, of the class | meets it, of the class | as in the plan: **the release's code meets the requirement, on two machines** |
| meets it, of the class | meets it, no reading under 15.0 and at least one above 19.0 | cleared: **the release's code meets the requirement on two machines, one of the class and one with a faster processor.** By the plan alone it would not be cleared |
| one of them misses it, on whatever host | | as in the plan: held, and the miss is published |
| anything else, a start reading under 15.0 on the second side included | | as in the plan: not cleared |

- **What such a second machine shows:** another card and host on which the kernels' card tests, the gradient checks, the counts, the peaks, the held-out loss and the bar hold for the release's code.
- **What it does not show:** that a second machine *of the class* meets the bar. That stays open. It is never written as "on two machines of the class".
- A box of the class stays wanted afterwards, and the release does not wait for it. It needs its own amendment, and is published beside this side's answer, a miss included, never in its place.

## Prediction, for a machine with a faster processor

Both draws of F under 1,880 ms, the upper end of the plan's range. The lower end, 1,700 ms, was reckoned for the class and does not hold there, and no range is given for F over D. The peaks and the
gradient digest as in the plan.

## The kit

One line of the scorer changes, for the second side alone. [`kbs_kit.py`](kbs_kit.py) holds it and stages it with `stage . 2`:

| file | SHA-256 | `MOPS` |
|---|---|---|
| [`bench/kbs/kbr_reduce.py`](kbr_reduce.py), the first side's | `db4697077287cc603b47bd0b882fac8fa7cd086bdb7a052ee4e22233e75ca1e4` | `(15.0, 19.0)` |
| [`bench/kbs2/kbr_reduce.py`](../kbs2/kbr_reduce.py), the second side's | `d2f56a91fb406aff39c393fcf25e133d1302c492b7a885599ef52cbb0d255ff5` | `(15.0, float("inf"))` |

[`kbs_beside.py`](kbs_beside.py) has the bounds of the class itself, so neither scorer decides who is of it. The box still holds the plan and no amendment.

## What stays

All else: the pins, the draws and their order, every bar, the clock check, what counts as a start, both boxes counting whatever they read, the next changes after a miss, and the budget.
