# Amendment 3 to lane DNM's plan: decoding once is judged over nine pairs of micro-batches, and both changes run as they are built

**Written on 2026-12-29, after the third box and before the fourth (`dnm-5090-4`), which decides on both changes.** The bars of [the plan](DNM-PREREG.md) and of [Amendment 1](DNM-AMENDMENT-1.md) keep their numbers. New is what the experts' adapters are measured on.

**What was known when this was written:** [everything from three boxes](RESULTS-dnm.md). Decoding once saved time on each of them. The second box gave it no yes because of one adapter, and the third showed that a single pair of micro-batches says little about a single adapter.

## 1. The arms are the switches themselves

Until now an arm was made by the test. Now both changes exist, off by default, and the arms are those.

| arm | `GNF4_DECODED_FROM_ROWS` | `E4B_TRAIN_PAD_MASK` | |
|---|---|---|---|
| A | | | today |
| B | `on` | | each expert decoded once, in long calls only |
| C | `on` | `0` | both |
| E | | `0` | no padding mask |

- `on` decodes once where a call has at least 128 rows for each expert that got any. The long micro-batches here have about 240, so there every call has to take that route, and it is counted.
- The packages are two development commits: experts4bit-qlora `6097ab0bf45c4a25bb63c33f7b680e57bebec09d` and grouped-nf4-gemm `d86d7b7bcac468ccb48780164fa1a9bc5c57fb8c`. With both switches off they do what the earlier boxes' commits did.
- **The kernels' commit changes more than the choice by length.** It also makes the decoded route send its tables once a call instead of once a chunk, and share them with the adapters. The arithmetic is the same. So B's code is not quite what the three boxes timed.
- experts4bit-qlora's commit calls itself 0.60.0, where the earlier one said 0.61.0. Within the package they differ in `train.py` alone, by this switch.
- For the mask the box asks the trainer's own function, and then calls the model as before. The trainer's own loop with its switch has only run in tests without a card.
- **The kernels' switch has never run on a card.** If the first part ends without a receipt, the box ends there.

## 2. The experts' adapters, over nine pairs

The first part stays as it was: one pair of micro-batches, all seven groups, all four arms. A second part follows in a process of its own.

- It takes nine other pairs. No box has read a gradient on any of them.
- All 48 layers' experts run on each pair as in the first part: A, B, and fp32.
- **An adapter's distance is now the middle one of its distances over the pairs.** It counts if its expert got tokens in at least 6 of them. At least 8 pairs have to be done.

| the experts' adapters of B | have to hold |
|---|---|
| the middle distances of all adapters | all five bars of the plan, 1.5 times and 2 times |
| each of the nine pairs, and the first part's, by itself | the three bars of 1.5 times. They rest on hundreds of adapters and more |
| one pair's 25 furthest, and its furthest | nothing any more. They are reported |

- What a broken bar means stays: one of 1.5 times is `WORSE THAN A`, one of 2 times is `CANNOT TELL`.
- **Planted:** one expert's adapter a tenth too strong, in B, on every pair. Its middle distance has to read more than 2 times A's furthest. For B and C this takes the place of the first part's planted expert.
- C has B's experts. If its adapters' gradients in the first part are B's to the last bit, B's nine pairs count for C too. If they are not, C is not read.
- The other six groups, the losses and E are judged as before.

**The rule was tried before it was chosen,** on the third box's nine pairs of one layer, with 484 adapters. There the furthest adapter read 1.13 times A's furthest and the 25 furthest 1.10 times. Of the nine pairs by themselves the furthest read from 0.39 to 1.20 times, and up to 1.87 when the first of them was taken again. The mean in place of the middle one would have said 0.65 and 1.03, so it would not have changed the answer.

**What this can't see:** an adapter that is far off in fewer than half of the pairs. How many adapters are more than twice as far as today is reported, and how many the other way round.

**Also reported: do the errors add up?** The nine pairs' gradients are added, as an update over 18 micro-batches would, and the sum is compared with the sum in fp32. Errors that go in all directions shrink there, and those that always go the same way stay. It decides nothing here. If B's sum is in the middle more than 1.5 times as far off as A's, a whole training has to look at that before anything else.

## 3. The times

As in Amendment 2, with the same turns, blocks and orders. Three changes decide, each by the plan's rules:

| change | arms |
|---|---|
| decoding once | B against A |
| no mask | E against A |
| both | C against A |

**The short lengths now ask whether the length rule does its work.** A and B run on the four micro-batches nearest to 512, 1,024 and 2,048 positions. There a call may take either route, and how many were decoded once is counted.

- Where no call was decoded once, B ran today's code and the rule holds by the counts. The times are reported. On two boxes one turn of eight was 40 ms slower than the others, and that would have read as a fault of the rule.
- Where some were, it holds if the whole interval of what B saves is above −3 % of A's time.

## 4. What follows

| the box says | then |
|---|---|
| decoding once `PAYS`, and the length rule holds | the switch is worth having. It stays off by default. Before a release e4b's memory plan has to know of it: it can hold up to 256 MiB that the plan doesn't count |
| decoding once `PAYS`, and the length rule does not hold | the rule gets another number first, and that is tested |
| `CANNOT TELL` or `WORSE THAN A` on B | **decoding once is given up in this form.** No further box asks the same question |
| no mask `PAYS` | the switch may go into a release, off by default, once the trainer's own loop has run with it on a card |
| both `PAYS` | the two may be used together |
| anything else | as in the plan |

A default needs whole trainings, whatever is said here.

## What is expected

In ms a micro-batch, from the second box, whose card ran at 2,812 MHz. For B and C that was the older form of the route, so they may be faster:

| A | B | E | C |
|---:|---:|---:|---:|
| 1,340 | 1,140 | 1,236 | 1,037 |

1. B is `AS NEAR AS A`. The middle adapter is 1.05 to 1.1 times as far as today, the 25 furthest 1.0 to 1.5 times, the furthest 0.8 to 1.7 times.
2. At 512 and 1,024 positions no call is decoded once, so nothing is saved and nothing is lost. At 2,048 most are.
3. B and C hold at most 0.3 GB more than A.
4. For the added gradients there is no forecast. Nobody has looked.

## 5. The box

- One RTX 5090, `dnm-5090-4`. It has to pass the plan's floors.
- At most 1,200 s for the first part with the losses in fp32, 900 s for the nine pairs and 1,500 s for the times. With less than 3,600 s left at the door nothing is begun.
- A machine that is refused before anything of ours ran may be replaced. After that there is no other try without a new amendment.
