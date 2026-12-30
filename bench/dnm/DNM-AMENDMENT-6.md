# Amendment 6 to lane DNM's plan: whole trainings with all three switches

**Written on 2026-12-29, after the sixth box and before the seventh (`dnm-5090-7`).** On [the sixth box](RESULTS-dnm.md) leaving the padding out of the experts paid, alone and beside the two earlier switches. All three together saved 46 % of a step in the trainer's own loop, and the experts' gradients stayed as near to fp32 as today's. So these trainings run with all three.

Until now the lane compared single steps, or forty of them. **This box asks whether a whole training learns as much with the three switches as with today's settings, and how much sooner it is done.**

## 1. The runs

The trainer is the installed one, and nothing in it is changed. The switches are set from outside, as a user sets them.

| setting | `GNF4_DECODED_FROM_ROWS=on` | `E4B_TRAIN_PAD_MASK=0` | `E4B_TRAIN_PAD_EXPERTS=0` |
|---|---|---|---|
| today | | | |
| new | yes | yes | yes |

- Six seeds, 0 to 5, each with both settings. The seed is where the adapters begin. By turns today's run comes first and the new one.
- A training is 80 steps of two micro-batches on `N_TRAIN=4000` rows of alpaca, which is about once through them. Every run sees the same rows in the same order.
- One by one, with the fifth box's settings: Qwen3-30B-A3B, `TOKEN_BUDGET=4096`, `GRAD_ACCUM=2`, `SEQ=2048`, `R=16`, `ALPHA=32`, `LR=0.0002`, `TRAIN_ATTN_4BIT=1`, `FAST_TRAIN=1`.
- **The held-out loss is taken on the 256 rows behind the training's**, before and after. The trainer itself takes 64. That is the only thing that the test changes, and it has no part in the training.
- The packages are Amendment 5's.

**A run counts if** it makes all its steps at its token budget, every loss is a number, the adapter that it saves is finite and trained, and its counts show its switches: the padding left out to the last position, and the products decoded once wherever a micro-batch has 2,048 tokens or more.

## 2. The verdict

What is judged is how much higher the new setting's loss is, as a share of today's with the same seed. The interval is the two-sided 95 % one over the seeds. Two losses are read, and both have to hold the bar:

- **the held-out loss** after training. On the fifth box it no longer fell after step 20, so by itself it would hardly notice a training that learns nothing later on;
- **the training's own loss**, as the mean of steps 21 to 80. The rows are gone through once, so every step's loss is on rows that the training has not seen.

| verdict | when |
|---|---|
| `BREAKS` | one run with the new setting stops by itself, or has a loss or an adapter that is no number, and today's run with that seed is sound. A run that our time ends, or that is killed or never begun, is no such one |
| `HIGHER` | for one of the two losses the whole interval is above zero, and not at 0.5 % or below |
| `AS GOOD` | for both the whole interval is at 0.5 % or below |
| `CANNOT TELL` | anything else, or one of today's runs lowered its held-out loss by 3 % or less |
| `NOT READ` | fewer than 5 seeds have both runs |

An interval that is above zero and still below 0.5 % is `AS GOOD`, and the results say so in words. On the fifth box two trainings with the same seed and today's settings ended 0.09 % apart in the held-out loss, after 40 steps and on 64 rows. If the pairs here differ by up to about 0.3 %, six of them are enough to see that a setting is as good.

**The time** is that of all steps by the trainer's own clock, compared within a seed, with the lane's words: `PAYS` if the whole interval is at 3 % of today's time or above. The first run of all is one of today's and finds the machine's caches empty, which may favour the new setting by about 1 % in that one pair. The host's load is looked at before the runs, and not during them.

## 3. What follows

| the box says | then |
|---|---|
| `AS GOOD` and `PAYS` | the three switches go into the next release, off by default, and the trainer's text names them together. Whether they become the default is the owner's choice, on these numbers |
| `AS GOOD`, and the time is anything else | they may go into a release, off by default, and its text says what the time was |
| `BREAKS` or `HIGHER` | no release has any of the three until it is known which of them it is. This box compares them only together |
| `CANNOT TELL` or `NOT READ` | nothing is decided |

**What this can't see:** other models, other data, longer trainings, and a card on which the experts are offloaded.

## What is expected

1. **`AS GOOD`.** Every rounding of a step is as far from fp32 as today's, so the two trainings of a seed should end as near to each other as two of today's: within 0.3 % for the held-out loss, and within 0.1 % for the training's own.
2. **`PAYS`, with 40 to 48 % of the training's time saved.** By the sixth box 80 steps take about 250 s with today's settings and about 135 s with all three.
3. The new setting holds 1 to 1.5 GB more memory at its peak, as on the sixth box.
4. Different seeds of one setting lie further apart than the two settings of one seed.

## 4. The box

- One RTX 5090, `dnm-5090-7`. It has to pass the plan's floors, and for 20 s others may keep no more than 12 of the host's cores busy.
- At most 780 s a run. A run is not begun with less than 480 s left. With less than 6,300 s left at the door nothing is begun.
- What one run loses the others keep: with one seed lost the rest is still read.
- A machine that is refused before anything of ours ran may be replaced. After that there is no other try without a new amendment.
