# LGC: does one command choose well, say how long it takes, and finish?

Work item: [loggetta#137](https://github.com/pjordanandrsn/loggetta/pull/137). It is registered when this file is on `registration/lgc4`, before any box of it runs.

On cards that people own, does this command, with no other setting, finish with a usable adapter, in a way close to the best one we could
set by hand, in about the time it said?

```bash
loggetta train Qwen/Qwen3-30B-A3B --dataset rows.jsonl
```

It runs before the three packages are published, because it decides whether they are. It compares no other tool.

## The fourth registration

It tests one change, on one card. The third registration, `registration/lgc3` at `f5c0f31e2`, ran on 30 December 2026. Its results stand and are published
as they are:

| third registration | automatic run against the finalist | the other bars |
|---|---|---|
| RTX 3060, 12 GB, two hosts | 1.05 and 0.99: PASS | PASS |
| RTX A4000, 16 GB, one host; the second was still running | 1.00: PASS | PASS |
| **RTX 4090, 24 GB, two hosts** | **1.22 and 1.26: FAIL** | PASS |
| RTX 5090, 32 GB, one host; the other's downloads were too slow to count | 1.02: PASS | PASS |

On both 24 GB hosts the tool kept the experts in host memory, and the best way had them on the card. There was room: that way's tensors were
estimated at 21.3 GiB, and the driver saw 22.9 of 23.5 GiB at most. The tool did not take it because it wanted a fifth of the estimate and 5
percent of the card on top. Most of that estimate is frozen weights, which leave no gaps between blocks.

What changed in Loggetta: on a card of more than 16 GB the experts go on the card when 1.25 GiB is left above the estimate, a **close fit**. If memory
runs out there and fewer rows at a time do not help, the same command starts over by itself, from the first update, with the experts in host memory.
Four things differ from the third plan, and nothing else:

- Loggetta's wheel. The other two are the same, byte for byte.
- **Only the RTX 4090 is run again.** The new Loggetta was asked for its plan on the hardware, rows and free memory that six earlier full runs had
  recorded. On the 12, 16 and 32 GB hosts the plan is the same as before, to the byte: setup, rows at a time, loop, both memory
  figures. Their readings stay those of the earlier wheel, and are published with its name. On both 24 GB hosts the plan is now the finalist's way.
- **Two short runs on each host have to start over**, below, each with its own bar. The `attention` screen is not run on this card.
- Run ids begin with `lgc4`.

**What this makes easy, and what it does not.** The way that the tool now picks was the best one on the last two hosts, so the choice is likely to
pass, and its pass says little by itself: that the tool picks what we knew to be best. The change was made after its failure was
seen, and these are the hosts that show whether it holds. What can fail here is the memory bar, because the fit is close: if the automatic run runs
out of memory, that bar has failed, also when the run then starts over and ends well. The time that it lost counts in the choice.

## The third registration

It was the second one, `registration/lgc2` at `b686ed974`, with another Loggetta wheel. The second ran on 30 December 2026:

| second registration | outcome |
|---|---|
| extra box: `killed`, `cut`, `tight` | PASS, all three; so did the install and the optimizer's own test there |
| the two full tests | never began: four hosts were refused by the look at the driver, a fifth was never reached |

One of the refused hosts was looked at more closely. Its driver did show what our process held, but under the number that the process has on the
host, and a container counts its processes itself. Loggetta looked for its own number. On such a host it trains and saves the adapter, and
then ends as unchecked, with an exit code of its own. Five things differ from the second plan, and nothing else:

- Loggetta's wheel. A run that is not listed under its own number takes 194 MiB from the driver for a moment before the load. The one entry that
  grew by exactly that, and shrank by it again, is this run. The report also has another line for a way that finished no update. The other two
  wheels are the same, byte for byte.
- The look at the driver before the install asks in the same way. A host where neither is seen is still refused.
- **A driver of 615 or newer is taken on every host.** The rule against it came from another lane, whose verdict reads a warning that these drivers give
  on every sample. No bar here reads it: the clock, the heat and the power are written down each second, and they are published beside both times. It
  was dropped when hosts with older drivers had become rare, before any full run of this plan.
- **The extra box does not run again.** Its three bars read nothing that changed in Loggetta, and its results stand as read under the second plan.
  They were known when this was decided.
- Run ids began with `lgc3`.

## The first registration, and the second

The first one, `registration/lgc` at `0333d37c8`, ran on 30 December 2026 and found a fault in its candidates. Where the experts are kept in host
memory and the last update runs in one part, the run trained to its end and then gave its own adapter up: the check of the frozen weights read
the card's passing copy, which that update had filled in part, and not the weights. A short run on such a card, compared expert by expert,
shows it: the weights in host memory were the same before and after it, the 125 experts that its last update used lay on the card unchanged, and
the 3 others there held the next layer's, which had been in that memory before. Both packages now read the host's copy. Everything was to run
again on the new candidates, and what the first ones did stays published:

| first registration | outcome |
|---|---|
| `killed` | FAIL: it went on after its save and trained every update, and saved no adapter for that reason |
| `tight` | FAIL: it trained every update with 26 GiB free, and saved no adapter for that reason |
| `cut` | FAIL: it ran out of memory four times and went on each time, then no smaller way was left in update 17 |
| second host, finalist | trained its 106 updates in 51 minutes, and saved no adapter for that reason |
| second host, automatic run | trained its 106 updates in 66 minutes, and saved no adapter for that reason; another program used the card during it, for 1,459 of 3,830 seconds |
| two other hosts | refused after the first run: their driver does not show what a process holds on the card, so no run there can be checked |

Five things differ between the first plan and the second, and nothing else:

- The candidates: Loggetta's and experts4bit-qlora's wheels.
- **The bar of `cut` is easier.** The card's allocator counts the gaps between tensors into its grant, and the first plan did not. Its 92 percent of
  what the tensors had needed was less than any way of this model takes on this card: the leanest one's tensors needed 6.60 GiB at most, and it
  ran out of 7.25. The run gets all that its tensors have needed, 100 percent, and still nothing for the gaps.
- A host whose driver does not show what a process holds is refused before anything is installed.
- There is a rule for another program on the card, below: the first plan would have called what one did to the automatic run a bad choice.
- Run ids began with `lgc2`.

## The bars, each for each box

| bar | it passes when |
|---|---|
| choice | the automatic run takes at most 1.10 times as long as the finalist, the best way of our screen on that host, also run in full |
| forecast | the first time it printed, start to end, is within 20 percent of the true time |
| recipe | both full runs trained the frozen rows in the frozen updates, one pass, none cut or left out |
| result | the saved adapter, loaded in a fresh process, lowers the held-out loss of 64 rows the run never saw |
| memory | the automatic run ended well, nothing shows that memory ran out in it, and its output and the system's count could both be read; a sign of that fails it however the run ended, and a run that recovered is published as recovered |

The time of a full run is taken from outside: from the start of the command to its exit, with the adapter saved. Measuring, trials and repeats
count. The checkpoint is on the disk already and nothing is fetched. Every length, and the order of the two runs, comes from a clock that nobody
sets. The time of day is written beside it, to be read and no more.

**The choice is one pair of runs on one host.** Two hosts of a card are two such readings, with the host and the order of the runs changed at
once, so neither can be told apart from the other. Both ratios are published with both times, clocks and temperatures: a host that was held
back slows a run as a bad choice does. They are not averaged, and cards are not ranked. The bar has an answer only when both runs trained the
frozen rows to the end and the finalist kept its way throughout.

**A finalist that may not be the best way can fail the choice, but not pass it.** There are three such cases, and each is published:

- The screen was not whole. The finalist is then the fastest way that was timed.
- The planner refused a faster way. The next best one that it takes then runs in full. The refused ways stand beside it, with their times and
  the planner's words.
- The finalist was held back: its full run, or its updates alone, took more than 1.25 times what its own screen says. For the run that is 106
  updates at the way's median, its one loading, 300 seconds to start, plan, save and check, and 60 more for its first two updates, which can be
  far slower than the rest. The updates are compared without those two: the other 104 against 104 medians. In 43 finished runs on file, of 32
  to 1,000 updates, the mean update was 0.86 to 1.11 times the median of the second to the sixth.

If the automatic run takes more than 1.10 times as long all the same, a faster way was there and was run in full: the choice has failed. The
ratio is published as one against that way. It says nothing about how long the best way would have taken.

**Another program on the card can only slow a run.** The host may start one during ours. It counts as there when, in more than 10 looks of one a
second, more than 100 MiB of the card were in use beyond what was before the run and the most that the run's own process ever held. In the
automatic run: the choice can pass and not fail, and the forecast has no answer. In the finalist's: the choice can fail and not pass. The figures
are published. A run that left no receipt has no figure of its own, and nothing is excused there.

**Our own time limit is no failure of the tool.** Code 124 means one thing: the run was seen running after its limit, and then left a kill's
code or nothing. It does not say who ended it. Beside it stand whether an end was attempted and the code that the process left. An automatic
run with 124, or one that never started, answers none of the five bars. One that ended badly by itself fails them all, also when the host's
system killed it. Two exceptions for a run with 124. If the finalist counts, the run was still seen running after more than 1.10 times as long,
and its plan shows the same stored weights, the choice has failed. If something shows that memory ran out in it, the memory bar has failed.
Otherwise the time after which it was last seen running is published. The time it took to die is not part of that.

**One box says nothing about the choice, whatever its automatic run did:** one on which no way of any screen but `attention` was timed or ran out of
memory, neither full run finished, and nothing shows that memory ran out in one. No bar reads the `attention` group, so it does not decide this
either. How the automatic run ended is published all the same. Such a box is PART, and it does not count as a host. Where a way of another
screen read DOES_NOT_FIT, or a full run shows that memory ran out, the box counts, and an automatic run that ended badly has failed: a card on
which nothing fits is a finding.

**"Out of memory" is written only where something shows it:** a count of the tool's own, an error that says so, or the system's own record that
it ended a process for want of memory. That record is a count for the whole container: where it is the only sign, only that is written. A code
alone, -9 included, shows nothing. A failed run without such a sign reads: failed, cause unknown.

**Reported, with no bar:** tool calls right out of 100 unseen items, with the adapter and without it; the way chosen on each host, and whether
the two hosts of a card agree; the path the expert adapters took, and apart from it whether the loss was taken in chunks; how often the fused
rotary ran; the memory peak inside the optimizer step apart from the rest; host memory that cannot be dropped, beside the plan's figure; the
card's clock, heat and power in both full runs; the candidate's own test that its optimizer step gives the same bits without a copy of all
adapters. Its part for a card first ran in the first registration, on two hosts, and passed on both.

## Boxes

| run id | card | host |
|---|---|---|
| `lgc4-4090-1`, `-2` | RTX 4090, 24 GB | two; the second has no C compiler at first |
| `lgc3-3060-1`, `-2` | RTX 3060, 12 GB | two: done, under the third plan |
| `lgc3-a4000-1`, `-2` | RTX A4000, 16 GB | two: the first done, the second running, under the third plan |
| `lgc3-5090-2` | RTX 5090, 32 GB | one: done, under the third plan |
| `lgc2-3060-x-r1` | RTX 3060, 12 GB | the three extra runs below, and nothing else: done, under the second plan |

The two boxes run at the same time. On the second host every order is turned round: the screen's, and which full run goes first.

Each box, in this order (`lgc_run.sh`; every constant is in `lgc_plan.py`):

1. **A reader's first run.** Loggetta's own `scripts/first_run.sh` makes a new environment, installs the three candidate wheels with everything
   else from the public index, and trains a small model for ten steps. Three of those packages turn rows into tokens and are held at the
   versions that made the digests below: transformers 5.27.1, tokenizers 0.23.3, jinja2 3.1.6. Everything after it uses that environment. On a
   second host it is first refused by name, for want of a compiler, before the small model is fetched. Then the optimizer's own test, reported.
2. **The rows**, packed by the candidate and compared with the digests below before the model is fetched.
3. **The screen.** One loaded model for each group, updates of 8 rows, adapters and optimizer back at the same start for every way: first 3
   updates each, then 6 for the best three. The first update of each is not timed. A way that runs out of memory reads DOES_NOT_FIT, which is an
   answer. A way that crashes gives none: the screen is then not whole, and the others go on.

   | group | ways: rows at a time, loop | on |
   |---|---|---|
   | `host` | stock 8, 4, 2, 1; layer by layer 4, 2, 1; experts in host memory | every card |
   | `card` | stock 8, 4; experts on the card | 24 and 32 GB |
   | `attention` | stock 8, layer by layer 4; attention stored in 4 bits | every card but the 24 GB one, last, only with time |

4. **The finalist** is the way with the lowest median second among the best three of the first two groups: by the second look, or by the first
   for a way that the screen did not get to again. If the planner refuses it, the next best one is asked for, and after those three the other
   ways that were timed. It is written down before either full run, with what the screen missed and what was refused. Only when no way of the
   screen ended, or the planner takes none, is the outcome "no finalist". The automatic run goes all the same, and the choice has no answer.
5. **The automatic run and the finalist in full**, one after the other, each a fresh process. A run starts only when the time left holds it by
   the screen's own times. On a second host the finalist also leaves the automatic run its time. A step, of this kind or another, that is not
   gone 60 seconds after a kill may still hold the card: that is written down, nothing more is started there, and the verdict is made from what
   there is. Before the download the box ends instead, from the first question to the card on. One limit is known: when a step is killed, only
   the process that the box started itself is seen not to go. One that this process started, and that no kill ends, goes unseen until the next
   step hangs on the card and reaches its own limit.
6. **The adapter**: the loss of the 64 rows; on the 24 GB card then the two runs that start over; then the tool calls, with at most an hour. If that does not do for all 100, both models have
   answered the same first ones, and the count is published. Before the first answer the last 8 tokens of each of the first five questions are
   read one by one and compared with the question read in one pass. If one of the 48 layers did not have all earlier tokens at some step, if the
   worst difference is a fifth of the largest value or more in the median of the five, or if the comparison itself ends with an error, no answer
   is written, no count is published, and the page says why. In half precision a sound model is not exact: two small ones were off by 0.07 in
   the median, real faults by 0.25 and more. One limit is known: the comparison reads one row at a time, without padding. A fault that shows
   only in the padded batch of 25, in which the answers are written, goes unseen.

`attention` learns on differently stored weights, so it is timed apart and can never be the finalist. If the automatic run chose it, the
choice bar has no answer.

## The two runs that start over

On each 24 GB host, the same command on the screen's rows, 20 updates, with half an hour at most for each. The plan is made on the free card and puts
the experts there. Then something takes the room away:

| run | what is done | it passes when |
|---|---|---|
| `crowded` | once the run has written down its plan, before its load ends, another program takes 8 GiB of the card in one piece and keeps it to the end | the command started over by itself, because memory ran out, with the experts in host memory; that start did every update once, and the adapter is saved |
| `squeezed` | after update 8 the card's allocator grants the run only 80 percent of the most that its tensors have needed, and the program that it becomes gets no more either | the same, and the second start stayed inside what was granted |

By the third registration's figures the model alone takes 18.7 GiB while it loads with the experts on the card, and a whole run with the experts in host
memory takes 9.7. So with 15 GiB left, or 17, every way on the card runs out of memory, and the way back has room. `squeezed` starts over while the
card is full of the run's own memory: it shows that the driver gets that back. Both shortages are forced, and no run is made to look as if it had met
one by itself. A run that ends badly fails its bar. One that finishes without starting over, or whose shortage was not as registered, has no answer.

## The extra box

It ran under the second plan. The same command three times on the screen's rows, 20 updates each, with one thing done to it. Each has its own bar, and none moves another.

| run | what is done | it passes when |
|---|---|---|
| `killed` | started with `--save-minutes 1`, killed without warning after update 5, once two saves are on the disk, then `loggetta train --resume` | the second command went on right after the newest save, every update counts once, and the adapter is saved |
| `cut` | after update 8 the card's allocator grants only the most that the run's tensors have needed, and nothing for the gaps between them | it ran out of memory in training after that, did that update again in another way that stayed inside what was granted, and finished every update |
| `tight` | a helper holds the host's memory until 26 GiB are free, under the host's own hard limit | it finished every update while the helper held |

"Every update" is the screen rows' own frozen recipe: 153 packed rows, 20 updates, one pass. The out-of-memory of `cut` is forced: no run of this test is made to look as if it had met one by itself. `tight` has no answer on a host without a hard limit, or if anything was swapped out. The losses of the three runs are published side by side.

## Rows

Tool-calling examples in a chat file, from `Team-ACE/ToolACE` at `6bda777c88d21e5a204703c1ee45597a8fa4f734`: 1,750 to train on, 300 for the
screen, 64 held out, 100 scored. **They are reused.** They are the frozen items of lane SAPI, and earlier lanes have read them. Nothing was
chosen on them for this test. Held-out and scored items share no question, near copy or function name with any other part. The screen's items
serve timing alone; what they share with the training items is not checked. Ids and digests: `lgc_ids.json`.

From these rows the recipe follows by itself, and is frozen here:

| | |
|---|---|
| packed rows | 844 of **1,024 tokens**; the longest example has 1,019 |
| updates | 106 of 8 rows, the last of 4; above 100, so that the tool also tries its second way |
| trained tokens | 93,560 |
| tokens | `b4d241cc00662598bf5b6f84101f3fbbe58309b709688970a0a996989a0d28a3` |
| loss mask | `6f8822e95316c3c06eeb745a5f3134c68ad3c1b255289f09b54fa96af64809e5` |
| positions | `77778ced3daf11bb28963e446b2be1ee386bc86aa6fb170bf5121b39a64efd68` |

Learning rate, adapters and optimizer are the tool's defaults. Model: `Qwen/Qwen3-30B-A3B` at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`.

## The candidates

| package | version | commit | wheel, sha256 |
|---|---|---|---|
| loggetta | 0.8.0 | `b29a9d7ae8ba466e5ff2e21d356cc9f596e5a194` | `fcf2dd15573c7e3c12066869dc179a8e257f0f3c6af0af85496cfed41b2f0d01` |
| experts4bit-qlora | 0.61.0 | `77eb658ae11a14771839624a4c53fa8be38f2182` | `8e53c07d7c42f1aeb1ab928829b5b322ada7f5b38822bda73ede05c209a14642` |
| grouped-nf4-gemm | 0.54.0 | `4dd4f227dfc5bc9b40640e9f775ada5f00037fc6` | `493e55e0ee7f67bc6e30510f584b22a1213bf0dd20966bd03e7d3641db9d7f14` |

The box compares every code file it installed with these wheels. From the Loggetta commit it also takes `scripts/first_run.sh`
(`aa4fad5f4b2b9fa2f8dfd3e2fe93e11d3ad0df74261a12d0eb34de8ed8705a29`) and `tests/test_optimizer_copy.py` (`475160d97f6cba379aab58bbf14f8e9614edc77067bedb8e32b9f778971d60d5`). The published packages are to hold the
same code, file for file; only the text of their pages may still change.

## What each outcome allows

| outcome | what may be said |
|---|---|
| choice PASS | "within 10 percent of the best way our screen found, in one pair of runs on this host", with both clocks; never "of the best way there is" |
| choice FAIL | the ratio, for that card, with both clocks; "at least" that ratio when the automatic run was over its limit; "against the fastest way that was timed" when the screen was not whole, "and that the planner takes" when it refused a faster one |
| choice UNRESOLVED | nothing about the choice, with the reason: another program used the card; the automatic run was over its limit or never started, or left no plan; there was no finalist, because no way of the screen ended or the planner took none; the ratio is within the bar but a way of the screen crashed or was not looked at, the planner refused a faster one, or the finalist was held back; the finalist did not end or left its way; a run trained other rows; or the two learned on differently stored weights |
| memory UNRESOLVED on a run that ended well | that the run ended well, and that this host did not show whether the system ended a process for want of memory |
| any bar UNRESOLVED | nothing but the reason, and the time that had passed |
| forecast PASS or FAIL | the error, for that card |
| result PASS | "the adapter reloads and lowers the held-out loss"; the tool calls beside it, with both counts |
| memory FAIL | with a sign that memory ran out: published as out of memory, recovered or not. Without one: published as failed, cause unknown, and no page says out of memory |
| `killed` PASS | "a run that was killed goes on from its last save" |
| `cut` PASS | "when we forced it out of card memory, the run went on in a smaller way", with the way, and that a harder cut ended the run in the first registration |
| `tight` PASS | "trained 20 updates with 26 GiB of host memory free", never "runs on a 32 GB machine" |
| `crowded` PASS | "when another program took the card's memory, the run started over by itself with the experts in host memory", with the time it took |
| `squeezed` PASS | the same, "when we forced it out of card memory in the middle of training" |
| either FAIL | the way it ended, and the close fit does not go out as it is |
| memory FAIL on a 24 GB host | that the close fit ran out of memory on a card with that much free, whether it started over or not; the choice for this card is then looked at again before anything is published |
| box READ | every bar has an answer. A failed bar is an answer: it is published and not repeated |
| box PART | the bars with an answer stand |
| box refused, never started, or lost before the checkpoint was fetched | no reading, published as such. Another machine takes its place under the next run id, `-r1` to `-r3`, inside the budget |
| box VOID, or a bar without an answer because another program used the card | published as such. One repeat, as a new run id, inside the budget |

**What was timed must be the package's defaults.** A box is VOID when a full run that finished, or a timed way of the screens that
give the finalist,

- ran the fused rotary fewer times than once in each of the model's 48 layers in each of its updates;
- left no count of how it took its losses, or gave up the loss in chunks on the way;
- took a loss whole where its plan takes every loss in chunks, as it does on a card of up to 16 GB.

So is a box on which a full run finished and the counters of its process cannot be read: that is its own reason, and says nothing about the
rotary. The screen loads its model by the same rule for the loss as the full runs; a box on which the two differ is VOID too.

**What no bar reads voids nothing.** That is the `attention` group, the tool calls, the optimizer's own test, the refusal without a compiler and
the figures beside the bars. They are looked at in the same way. Where one is not as registered, or cannot be read, its counts stay in the
evidence and the page has a plain line about it. A step that left nothing is named, with whether it was started. The verdict's line on the box
says how many such lines there are.

A step time never goes from here to another lane, or back, without its path named: these rows give every expert product 16,384 routed rows, the
size from which the kernel groups them, and the 12 GB lane's hardly reach it.

## Refused before anything is measured

Another card, more than one, a card in use, a driver that does not say which it is or that does not show what a process holds on the card, under
any number (every run there would end unchecked), a pinned host-to-card link under 5 GB/s, under 40 GiB of host memory or 120 GB of disk, a host
that shows no count of the processes that the system ended for want of memory (the memory bar would have no answer), a setting of the three
packages in the environment, another install, one that cannot plan a way of the screen or that leaves the fused rotary off, other rows or tokens,
another revision of the model. All but the last come before the model is fetched.

## Limits

Short tool-calling rows, one model, one seed, at most two hosts a card. The close fit is tested with this model alone, on cards without a screen. **Rows are of 1,024 tokens: longer ones are not tested here.** The longest run
is a few hours, not a night. The hosts are servers without a screen. No quality claim beyond the held-out loss and the 100 calls.
`tests/test_lgc_box.py` rehearses the whole box on a CPU with a tiny model, where memory, kernels and time are not real. A spending limit
for all boxes, repeats included, is set before the first one. Another program that used the card before a run began as well, or during a screen, goes
unseen.
