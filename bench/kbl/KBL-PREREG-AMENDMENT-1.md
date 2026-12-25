# KBL, Amendment 1 (2026-12-25): a number that is missing or not finite (before any data)

A dated amendment to [`KBL-PREREG.md`](KBL-PREREG.md), registered at `0a6d8505` on `registration/kbl`. An independent reader planted faults in receipts, and the registered scorer still
said that the goal was met. This text is pushed alone, before the first gradient check or draw has run. The arms, the draws, their order, the bars and the cost stand.

## A1.1 Which scorer decides

The box carries the scorer of `0a6d8505`. The verdict that it prints there **is not the result**. The result is the verdict of the amended scorer, over the same receipts. The commit
after this one on `registration/kbl` holds it, with its tests. If the two verdicts differ, the results page shows both.

## A1.2 Without the held-out loss the goal is not met

An arm's held-out loss is compared with D's only when both of its draws and both of D's count. Where that comparison is missing and the rest would say "met", the goal is **not read**.
A reading that says "not met" stands, because no held-out loss could turn it around.

## A1.3 Numbers that a draw must have

A draw is void, and is not repeated for it, when one of these is missing or not a finite number:

- any of its 60 step times, its median, or the card's time of any micro-batch;
- its allocated, reserved or whole-card peak;
- its training losses or its held-out loss;
- the peaks or losses of the two passes over the longest text. A pass that ran out of memory is still read as registered: not met.

It is void as well when

- its median is not the median of its own step times 11 to 60, to 0.1 ms;
- the longest text it ran is not 1,510 positions;
- the name inside the receipt is not the draw's.

## A1.4 One draw on each side of 1.975 s

The table of bars has no row for one median at or under 1.975 s and one over it, with a mean more than 0.013 s away. That is **not met**, and it is said in these words. Whether the
arm gains over D is said beside it, by the registered rule: all four ratios below 1.
