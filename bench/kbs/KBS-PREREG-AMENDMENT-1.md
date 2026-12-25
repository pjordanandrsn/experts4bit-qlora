# KBS amendment 1 (2026-12-25): more machines for a side that has not started

Work item: #2391. It holds once this file is on `registration/kbs`, and only for a side of the [plan](KBS-PREREG.md) whose card tests have not begun by then. The plan keeps its bytes, SHA-256
`f498ed3ce74b70c2d77ab6b453225577eef2b698ac2b3751d123d25162b4c2f4`, and so does everything that a box holds. No step time of either side was known to the author when this was written.

## Why

The first host of each side was refused before anything was installed: that of `kbs-5090-2` at the door, for driver 620 where 580 to 614 is asked, that of `kbs-5090-1` by the clock check, at
2,677 MHz under load where 2,700 is asked. No card test had begun, so neither is a start. At 16:53 UTC no listed host was free within the limits. Both limits stay. Under the clock rule a card on
a newer driver can pass at the door and lose a timed draw later.

## The rule

A machine joins if its offer shows all of this:

- one RTX 5090, driver 580 to 614, power limit of at least 520 W, and the lane's other limits;
- a second-generation EPYC, whose readings the plan gives. With or without a `P` at the end, that is one of
  `7232 7252 7262 7272 7282 7302 7352 7402 7452 7502 7532 7542 7552 7642 7662 7702 7742 7F32 7F52 7F72 7H12 7B12 7K62 7R32 7V12`.

It does not join if one of these is known:

- it is the first machine, or on either list already;
- an earlier box on it was refused by a door or a clock check;
- its core was ever read outside 15.0 to 19.0 Mops at a start, under Python 3.11.

**Names come after the rule.** These conditions were written at 16:56 UTC. One reading of the offers was made at 16:57, before this file was pushed. It names nobody. The author was told that at
least one machine in it fits, and not which. From the push on the offers are read each time that a side looks for a host. A reading is a sample of what is offered at that
moment, not of all there is. At each reading:

1. The machines that fit and are on neither list, each once however many offers it has, are taken in the order of their ids, as numbers.
2. One after the other, each joins the side that has fewer hosts left, its own and its added ones, less those that were refused. If both have as many, it joins `kbs-5090-1`. A side whose card tests
   have begun gains none, and all join the other.
3. Added machines stand behind the plan's list, in the order in which they joined. Nothing moves and nothing is taken off. **An added machine is taken only if no host of the plan's list for that
   side fits at that moment.**

No step time enters. The plan's lists keep their bytes. What is added to a side stands in a second file, with the SHA-256 of the first and the UTC time and SHA-256 of each reading. Before a box is
rented, the launch record holds the digests of both files, how many machines joined, how many did not and for which reason. Earlier refusals stay listed. The two attempts so far keep the commit that
they ran from; later ones are bound to the commit that holds this file.

## What stays

All else: the kit, the bars, what counts as a start, the door, the start reading that decides whether it is a machine of the class, two boxes that both have to meet the requirement, and the budget.
