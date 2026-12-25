# KBS amendment 1 (2026-12-25): more machines for a side that has not started

Work item: #2391. It holds once this file is on `registration/kbs`, and only for a side of the [plan](KBS-PREREG.md) whose card tests have not begun by then. The plan keeps its bytes, SHA-256
`f498ed3ce74b70c2d77ab6b453225577eef2b698ac2b3751d123d25162b4c2f4`, and so does everything that a box holds. No step time of either side was known to the author when this was written.

## Why

The first host of `kbs-5090-2` was refused at the door: its driver, 620, is outside 580 to 614. No card test had begun, so it was not a start. No other host of that list was free within the
limits then. The driver limit stays. Under the clock rule a card on a newer driver can pass at the door and lose a timed draw later.

## The rule

A machine joins if its offer shows all of this:

- one RTX 5090, driver 580 to 614, power limit of at least 520 W, and the lane's other limits;
- a second-generation EPYC: a model of four characters that starts with 7 and ends with 2, with or without a `P` behind it, such as 7402P, 7642 or 7V12. First-generation models end with 1,
  third-generation ones with 3. The plan gives the readings of that generation.

It does not join if one of these is known:

- it is the first machine, or on either list already;
- an earlier box on it was refused by a door or a clock check;
- its core was ever read outside 15.0 to 19.0 Mops at a start, under Python 3.11.

**Names come after the rule.** The offers are read once this file is pushed, and again whenever a side that has not started finds no listed host free. A reading is a sample of what is offered at
that moment, not of all there is. At each reading:

1. The machines that fit and are on neither list, each once however many offers it has, are sorted by id, as numbers.
2. Each goes to the end of the list that has gained fewer so far, or to that of `kbs-5090-1` if both have gained as many. A side whose card tests have begun gains none, and all go to the other.
3. Nothing moves and nothing is taken off, so the plan's own hosts stay in front.

A machine seen for the first time at a later reading is placed in the same way. No step time enters. Before a box is rented, the launch record holds the reading's UTC time and SHA-256, how many
machines joined, how many did not and for which reason, and both lists with their SHA-256. Earlier refusals stay listed.

## What stays

All else: the kit, the bars, what counts as a start, the door, the start reading that decides whether it is a machine of the class, two boxes that both have to meet the requirement, and the budget.
