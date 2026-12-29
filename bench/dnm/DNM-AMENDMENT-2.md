# Amendment 2 to lane DNM's plan: the mask gets an arm of its own, and one expert is looked into

**Written on 2026-12-29, after the second box had decided and before the third (`dnm-5090-3`).** What the second box said [stands](RESULTS-dnm.md). The bars of [the plan](DNM-PREREG.md) and of [Amendment 1](DNM-AMENDMENT-1.md) stay as they are, for the gradients, the losses and the times.

**What was known when this was written:** everything from both boxes. So the mask's worth beside decoding once was known, and nothing of it on today's route: no box has run that arm.

## 1. The mask on today's route

The second box gave no yes to leaving out the padding mask, because it was only tried on top of decoding once. So it gets an arm without that, as the plan already foresees for a decoding once that can't be built.

| arm | the experts | the attention gets |
|---|---|---|
| A | today's route | the mask |
| B | decoded once | the mask |
| C | decoded once | no mask |
| **E** | **today's route** | **no mask** |

- E takes D's place. D's smaller chunks had shown nothing. The orders are `ABEC`, `BCAE`, `CEBA` and `EACB`, so every arm still stands at every place and behind every other.
- **E against A decides, and nothing else on this box does.** What B and C read is reported. It can't turn the second box's verdict on decoding once.
- The planted faults are now planted in E.
- The three short lengths compare E with A, on micro-batches that have padding. Without padding transformers leaves the mask out by itself, and there is nothing to compare.

| E against A says | then |
|---|---|
| `PAYS` | the switch that leaves out the mask is worth having. It stays off by default, and is checked again on its own before a release |
| anything else | as in the plan |

**Expected,** in ms a micro-batch, from the second box:

| | today | with the change |
|---|---:|---:|
| the attention, E | 112 | 29 |
| a whole micro-batch, E | 1,340 | 1,236 |
| the experts' frozen products, B | 554 | 327 |

E saves 85 to 125 ms and costs nothing on the short lengths. Its experts' gradients are A's to the last bit, since they run the same route on the same input.

## 2. What makes one expert stand out?

Decoding once got `CANNOT TELL` from one adapter, `gate_up` of expert 103 of layer 18. That was one draw a box. Both boxes had the same rows, and yet it read 0.0224 on one and 0.0338 on the other. Even the size of its gradient moved by 2.4 % between them, where that of the next five moved by 0.5 % at most.

**This part is a diagnosis. It changes no verdict.** It runs last, in a process of its own, so whatever becomes of it the first part stands.

- The layer's experts run alone, as in the gradients' part. The same two micro-batches are taken 4 times, and 8 other pairs once. A pair is one answer, however often it was taken, and the middle one of all pairs is read. The expert needs tokens in at least 6 pairs.
- Today's route rounds the weights to TF32 at most, and decoding once rounds them to bf16. So the fp32 calculation runs a second time with **nothing but the frozen weights rounded to bf16**. Its error is what the rounding alone does.
- The slope says how much of that error is found in an arm's own error: 1 is all of it and 0 is none. A is the control: if it has more than 0.25 of it either way, the rounding is not named as the cause.

| for each half of the adapter | when | then |
|---|---|---|
| `NOT CLEARLY FURTHER THAN A` | B is less than 1.5 times as far from fp32 as A | the second box's number was one draw. Decoding once may get a new test, with several draws, in a plan of its own |
| `THE WEIGHTS' ROUNDING` | B is further, its slope is between 0.75 and 1.25, and from the calculation with rounded weights it is at most 1.5 times as far as A is from fp32 | the next try keeps the weights in fp32 after decoding them once |
| `NOT THE WEIGHTS' ROUNDING ALONE` | B is further, and one of the two does not hold | the route's own code is read at this expert before anything else |

`THE WEIGHTS' ROUNDING` doesn't rule out a second, smaller cause beside it: up to about today's own distance from fp32, it would not be seen.

**Also reported:** how far A is from itself when it runs again, how far fp32's own answer moves when the same rows are taken once more, and which tokens make up the expert's gradient, with their places in the row.

**Expected:** B is 1.5 to 2.5 times as far as A, and the slope is near 1. One token makes up more than a third of the gradient. When the same rows are taken again, fp32's own answer moves by 0.01 or more. If that last one holds, a single draw at this expert says little about any route.

## 3. The box

- One RTX 5090, `dnm-5090-3`, on another machine than the first two boxes, which were the same one. It has to pass the plan's floors.
- The limits are Amendment 1's, and at most 420 s for the one expert. It gets what the times leave over.
- A machine that is refused before anything of ours ran may be replaced. After that there is no other try without a new amendment.
