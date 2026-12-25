# KRM: what is more room for kept layers worth, and can the optimizer's state travel without a wait?

- Pins: experts4bit-qlora `2e3c374f83551dfddae76fd91a123d836ac3d618` (package tree `f8a9fcd0f66ab70a258c80d10e21085309e627da`), grouped-nf4-gemm `6641b32b16b21dadff05697dae5712fc1fbbeca5`
  (tree `kernel/` `dce80a7982d713898258b3e02dd5120749bff026`), both on `main`. All else as in [lane KBR](../kbr/KBR-PREREG.md): torch 2.14.1+cu130, Triton 3.7.1, Python 3.11, the training
  arm's file, model, text and rows.
- Issue: [#2399](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2399). A run needs the maintainer's authorization on it. One box: `krm-5090-1`.
- A change after registration is a dated amendment in its own file, written before the run it affects.

## The question

Lane KBR's recipe keeps whole layers as far as 24.0 GB allow, and still repeats 52 of 192 layer passes a step ([its results](../kbr/RESULTS-kbr.md)). Three changes would free memory: the
optimizer's state leaves the card between two updates (1.305 GB), the word table lives in host memory (0.622 GB), the loss needs less. **Before any of them is built: what is that room worth
in time, and does a step wait when the state's bytes travel?** A card with more than 24 GB can answer, with the package as it is: the limit is raised by what the changes would free.

| setting | `keep_layers_under_gb` | what it is for |
|---|---|---|
| now | 24.0 | lane KBR's arm F |
| room | 25.93 | the room that the state and the word table would leave. **In every other step 48 stand-ins of 27.2 MB also leave the card and come back** |
| all | 30.0 | every layer kept up to 1,256 positions: the card's own pace |

Order: **now, room, all, all, room, now.** One process a draw, one host.

**The stand-ins** are 48 tensors, each as large as the state of one layer's adapters. The real state stays where it is, and nothing that is trained depends on them. They leave at the step's
first micro-batch and come back when 16 layers of the last backward are over: from then on all of it fits under 24.0 GB in every recorded step of lane KBR. The update waits for them on the
card, as it would for the state. The first draw of "room" does so in the even steps, the second in the odd ones. So every step is read with and without, and what makes one draw slower as a
whole falls out.

**Not in it:** the loss that needs less. A later lane can add it.

## Before any time: the gradients

Lane KBR's check, unchanged: D twice, then each setting, on the four micro-batches of step 43. All 576 gradients must be D's bytes, but for the sign of a zero.
**If one setting differs, nothing is timed.**

## What is read

- **Step time:** lane KBR's, the median of steps 11 to 60. For "room", what the copies take is taken off the steps in which they ran.
- **The copies:** half the difference between the median gap of the two "room" draws in even and in odd steps, steps 11 to 57. The same sum over "now" and over "all", where nothing travels,
  shows its noise.
- **The card's pace:** ms a position on the card's clock, the median over micro-batches of more than 870 positions, steps 11 to 57 of "all".
- Beside them: how long the update waited, both ways' speed, the processor's time in the calls, peaks, held-out losses.

## The rule, and what each answer decides

| if | then |
|---|---|
| "room" saves less than 60 ms against "now" in either pair | **stop**: none of the three changes is built for its room |
| it saves at least 100 ms in both pairs, and the copies take at most 25 ms | **go on** with the state, the word table and the loss |
| anything between | the word table and the loss only; the state stays on the card |
| beside any of them: the card's pace is over 0.50 ms a position | the step budget is redone before anything is built |
| a draw of "now" took over 1,839 ms | only "stop" stands, all else is no answer |
| a draw of "now" took under 1,690 ms | all but "stop" stands, and "stop" is no answer. "Anything between" then does not count against the state, unless the copies took over 25 ms |

**"Anything between" promises less than it reads.** By the package's own table, over steps 11 to 60, "room" avoids 40 of the 52 repeats a step and the word table alone 18. So a reading of 60
ms suggests about 27 ms for the word table.

The pairs are the two draws numbered 1 and the two numbered 2. Lane KBR's two draws of one setting lay 49 ms apart, so 60 ms is about what two draws can differ by themselves. The draws of a
pair follow each other, so what drifts over the run mostly falls out: one slot of it stays in each pair, with opposite signs.

## Prediction, written before the run

From a model fitted to lane KBR's draws, for its machine:

| | predicted |
|---|---|
| gradients | all five checks one digest with lane KBR's, `1e09edbe985b7e1f883adbe843b778dca422c8ffbbb16a1b9843df98cadc42ec` |
| "now" | 1,690 to 1,839 ms in each draw |
| "room" saves | 147 and 162 ms |
| "all" saves | 186 and 205 ms |
| the copies take | 0 to 5 ms |
| the card's pace | 0.45 ms a position |
| allocated peak | "now" 23.79 GB, "room" at most 27.3 with its stand-ins, "all" at most 30.0 |

A prediction that fails is written down as failed. The rule above decides, not the prediction.

**What was known when**, all on 2026-12-25, UTC. The predictions, the bars and the range for "now" were made from lane KBR's draws and have not changed since commit `9ee60a15` (19:02). The
rule for a host outside that range came later, from the review (`b5d3aafa`, 19:42). Lane KBS had run its first side by then: those receipts were stored at 17:48, those of its second side at
19:46, and they were closed to this lane until 19:49. Its author first read the times then. Changed since: the sentence above on what two draws can differ by, and what the review's second
reading asked for, which is text and the wording of one verdict.

## The host, and the comparison with 1.45 s

The next aim is a step of 1.45 s. Its budget starts from lane KBR's step, 1,740 and 1,789 ms, on a host whose one core reads 18.5 Mops and whose processor is a second-generation EPYC.

- **The door is lane KBR's:** one RTX 5090 with a power limit of at least 520 W, driver 580 to 614, one core at 15.0 to 19.0 Mops, 64 GiB of memory, 100 GB of free disk, 2,700 MHz under load
  at the door and in the timed steps of every draw.
- **Fourteen hosts are named beforehand** and the lane takes no other; the list's SHA-256 is `d45aa2ea978930ab10ea3b77a14743a143efb91f01759d5e5b2e66253903b8b8`. The first is lane KBR's
  machine. The other thirteen are second-generation EPYCs whose start readings in earlier receipts were 17.5 to 19.0 Mops every time, less those that a door or a clock check refused. They
  join only once lane KBS, which goes first, has its second box. Of those named, the cheapest one that is free within the limits is taken. No step time entered the list.
- **Two things are asked of the host after the run**, by the scorer: is its processor of that generation, and do both draws of "now" lie between 1,690 and 1,839 ms, 50 ms around lane KBR's
  two? **If either fails, no saving is taken off lane KBR's step and nothing is set against 1.45 s.** The budget is then fitted again from this host's own draws.
- **The bars were set for a host in that range.** A slower one takes longer to repeat a layer, so the same room saves more there and the bars are easier to pass; on a quicker one it is the
  other way. So outside the range no answer stands that the host made easier to reach. On a quick host "go on" is harder to reach, so one that reads "anything between" may still be worth the
  state as well. An older processor may also have a slower link, and then the copies take longer.

## Which box counts

- A box counts **from the start of the kernels' card tests**, the first test of this code on its card. From then on its result is the answer, a void one included.
- Before that nothing was learned: a refusal at the door or at the clock check, or a machine that never came up. **That is not a start.** The next host of the list may follow by itself, as
  `krm-5090-1-r1`, `-r2` and so on, with the same kit, and each attempt is listed with its reason. The budget bounds them.
- Two other faults say nothing of the question either: a failed install, and, the one after the card tests, a model or rows that could not be fetched. There a person decides, and the same
  kit may run again. A box that is lost once its card tests have begun is incomplete.

## A draw counts only if

lane KBR's rules for its arm F hold, at this setting's limit and table of layers ([`krm_layers.json`](krm_layers.json)), which the box computes again from what it installed. In "room" the
stand-ins travelled in exactly the planned steps, the backward called them back, and their bytes are what they were. A draw that ran out of memory at one of the two untimed lengths is lost
as well, and a receipt whose start was not written down voids the run. A draw that is lost ends the run, since its pair is gone. One draw may be repeated, at once, for its clock alone.

## If it fails: the smallest next change

| what is seen | what is done next, and nothing more |
|---|---|
| **refused** at the door or the clock check | the next host of the list, same kit |
| **card tests** fail | the failing test is read against lane KBR's log. No box before its cause is known |
| **D** does not repeat its own gradients | nothing was timed. The same check under lane KBR's pins, where D did repeat them, on a card of this class: it says whether the new pins or the card is to blame |
| **gradients** of a setting differ | that setting's check alone, untimed, with the layers added in halves until the first one that differs is found |
| **out of memory** in "all", in its check, its steps or an untimed length | the same kit with its limit 1 GB lower, by amendment |
| **out of memory** in D, "now" or "room", which leave over 4 GB by the estimate below | no limit is changed. What else held the card is read from the record first; then the same kit on another host, by amendment |
| **a draw died**, or left no receipt | its log names the cause. A fault of the kit is found on a processor first; then the same six draws, by amendment |
| **the stand-ins** did not leave, came back late, or changed | a fault of the kit, found on a processor; then the same six draws, by amendment |
| **the copies** take more than 25 ms | nothing on a card: both ways' speed and the wait of this run say whether the link or the moment of the call is to blame. The state stays until then |
| **"room"** saves less than 60 ms | nothing is built. The model is fitted again with the draws of "all" |
| **the host** was too slow or too quick for its answer | the same kit on another host of the list, by amendment |
| **the pace** is over 0.50 ms | nothing is built before the budget is redone with it |
| **void**, or cut by the deadline | what was read stays and is published. Another box needs an amendment that names what was wrong |

## Limits

- **No result of this lane is a speed of the package.** "Room" and "all" use more memory than 24 GB, and "room" holds 1.305 GB more than its limit says, for the stand-ins.
- The stand-ins are not the optimizer. That the real state survives the way was shown on a processor only.
- In lane KBR the whole card held 2.2 GB more than the allocated peak. So "all" would come to about 32.2 GB and "room" to 29.4, of 33.7: an estimate. [Lane KML](../kml/RESULTS-kml.md)'s two
  arms at 29.9 GB ran out on the longest text. They kept the same layers at every length; here the limit holds at every length.
- One host of a named class, one card, one recipe, two draws a setting.

## Files

[`krm_run.sh`](krm_run.sh), [`krm_box.py`](krm_box.py), [`krm_hook.py`](krm_hook.py), [`krm_reduce.py`](krm_reduce.py) and [`krm_layers.py`](krm_layers.py) are thin layers over lane KBR's
files, which the box holds to their registered bytes.
