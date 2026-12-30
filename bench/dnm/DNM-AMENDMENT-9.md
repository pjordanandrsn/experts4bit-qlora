# Amendment 9 to lane DNM's plan: the held-out evaluation with several rows in one forward

**Written on 2026-12-29, before the box that it is for (`dnm-5090-10`) and before `EVAL_TOKENS` ran on any card.**

The trainer looks at the held-out loss before the training, every `EVAL_EVERY` steps and at the end. It sends every row through the model alone, about 75 tokens in a forward. On this lane's fifth box one look at the trainer's own 64 rows took 10 to 17 s with the experts on the card, and 46 to 54 s with the experts in the host's memory, because then every row moves the whole model once. Ten steps of training took 43 s there.

`EVAL_TOKENS=4096` puts rows of like length into one forward of at most 4,096 places, padding included. Every row still counts with the mean of its own tokens, so the number is the same but for rounding. It is off unless it is set.

**This box asks how much sooner a look is done that way, and how far its number lies from the usual one.**

## 1. The runs

Four short trainings of 10 steps by e4b's own trainer, and seven looks in each:

| run | the experts are | settings | rows a look | forwards, usual | forwards, new |
|---|---|---|---:|---:|---:|
| `card-today` | on the card | today's | 256 rows | 256 | 6 |
| `card-new` | on the card | the three switches | 256 rows | 256 | 6 |
| `host-today` | in the host's memory, layer-major | today's | 64 rows | 64 | 3 |
| `host-new` | in the host's memory, layer-major | the three switches | 64 rows | 64 | 3 |

- The forwards of the new way were counted on the trainer's own rows, without a card. 19 % of their places are padding for 256 rows, and 38 % for 64.
- **The first look** is before the training, with what the environment says: `EVAL_TOKENS=4096`. It only shows that the setting is followed.
- **The other six** are where the trainer looks when its training is done, by turns: usual, new, new, usual, usual, new. Nothing trains between them, so all six have the same weights.
- The three switches are `GNF4_DECODED_FROM_ROWS=on`, `E4B_TRAIN_PAD_MASK=0` and `E4B_TRAIN_PAD_EXPERTS=0`. For a look only two of them count: the second one decides whether the new way's forwards get the padding mask, which a row alone never has, and the first one how long calls are decoded. **The third one has no effect here:** in a look the experts always compute the padding.
- Everything else is as in [Amendment 4](DNM-AMENDMENT-4.md): the installed trainer, Qwen3-30B-A3B, alpaca, two micro-batches of 4,096 a step. The rows held out are those behind `N_TRAIN=4000`.
- The packages are two development commits: experts4bit-qlora `764cb042baf8a52b1aeae7c3d9a130ff2f152688` and grouped-nf4-gemm `d86d7b7bcac468ccb48780164fa1a9bc5c57fb8c`.

**A run counts if** it makes its 10 steps, every loss is a number, the adapter that it saves is finite and trained, and each of its seven looks has every row once, the mean of the rows' own losses as its number, and one call of each layer's attention for each forward, with the mask or without it as its settings say. A forward that did not fit and went row by row has more calls than that, so it is seen.

## 2. The verdict

It is said for each place of the experts, and needs both of its runs.

| | when |
|---|---|
| the number is `SAME` | in both runs the new way's loss, as the mean of its three looks, lies within 0.3 % of the usual way's |
| the number is `OTHER` | it lies further away in one of them |
| the number is `CANNOT TELL` | in one of them the three looks of one way lie more than 0.1 % apart among themselves. They should be equal |
| the time is `FASTER` | in both runs the slowest of the three new looks is shorter than the shortest of the three usual ones |
| the time is `NOT FASTER` | otherwise |
| `NOT READ` | one of the two runs doesn't count |

Four processes of this trainer ended within 0.3 % of each other ([P146](../p146/RESULTS-p146.md)). **It is a bar for the mean of the rows, and for looks that are compared with looks of the other way.** Looks of one training all have the same way. How far a single row's loss moves is published too.

**Reported, and decides nothing:** the memory that a look needs at its peak beside the training's, and with 64 rows the share of a training's time that goes to looks every 50 steps, both ways.

## 3. What follows

| the box says | then |
|---|---|
| `SAME` and `FASTER` for a place | the trainer's text may name the setting for it, with both times and the difference. The default stays a row at a time unless the owner changes it |
| `OTHER` or `CANNOT TELL` | it is not recommended for that place, and where the difference comes from is asked first |
| `NOT FASTER` or `NOT READ` | nothing is said of that place |

**What this can't see:** other models, longer rows, cards on which 4,096 places don't fit beside the model, and models without a card.

## What is expected

1. **On the card a look at 256 rows takes 2 to 3 s instead of about 45.** A training micro-batch of this size took 440 to 480 ms on the fifth box, with its backward and its second forward, and a forward alone is a part of that.
2. **With the experts in the host's memory a look at 64 rows takes 2 to 4 s instead of about 50.** The model then moves three times and not 64 times.
3. **`SAME`,** with a difference below 0.1 % and single rows that move by up to 2 %.
4. The peak of a look is about 1.5 GB higher than with a row alone, for the logits of 4,096 places, which take 1.24 GB. It is below the training's on the card. With the experts in the host's memory the two are close: the fifth box's training there had 10.4 GB.

## 4. The box

- One RTX 5090, `dnm-5090-10`. It has to pass the plan's floors, and for 20 s others may keep no more than 12 of the host's cores busy.
- At most 540 s a run. A run is not begun with less than 330 s left. With less than 2,100 s left at the door nothing is begun.
- What one run loses the others keep.
- A machine that is refused before anything of ours ran may be replaced. After that there is no other try without a new amendment.
