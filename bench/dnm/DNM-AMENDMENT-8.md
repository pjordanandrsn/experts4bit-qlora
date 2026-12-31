# Amendment 8 to lane DNM's plan: all of it against today's settings

**Written on 2026-12-29, while the seventh and the eighth box ran, and before any that this plan is for (`dnm-5090-9`).** **This had been seen by then:**

- of the seventh, for [Amendment 6](DNM-AMENDMENT-6.md), two of six pairs: 304 and 303 s of training with today's settings, 144 and 139 s with the three switches, and held-out losses within 0.02 % of each other,
- of the eighth, for [Amendment 7](DNM-AMENDMENT-7.md), one of six pairs: 134 s with 64 rows sorted and 109 s with 256, and a held-out loss of 1.043 and 1.037 at the end.

A micro-batch costs about 355 ms whatever is in it. So half as many micro-batches of twice the size cost less. What then grows is the padding, unless twice as many rows are sorted at a time. All three are settings that the trainer has: `TOKEN_BUDGET=8192`, `GRAD_ACCUM=1` and `SORT_ROWS=512`. A step then trains on as many rows as with two micro-batches of 4,096 and 256 rows sorted.

**This box asks how much sooner one pass over the same rows is done with all of it than with today's settings, whether it ends at the same held-out loss, and whether the bigger micro-batch adds anything, with the sorting that it needs.**

## 1. The runs

| | `today` | `two` | `one` |
|---|---:|---:|---:|
| the three switches | no | yes | yes |
| `TOKEN_BUDGET` | 4,096 | 4,096 | 8,192 |
| `GRAD_ACCUM` | 2 | 2 | 1 |
| `SORT_ROWS` | 64 | 256 | 512 |
| steps | 80 | 51 | 51 |
| rows a step | 50 | 78 | 78 |
| padding | 49 % | 23 % | 23 % |

The last two rows were counted on the trainer's own rows, without a card. With `two` a step averages the losses of its two micro-batches, and with `one` it has one mean over all tokens. That too is part of what is compared.

- The three switches are `GNF4_DECODED_FROM_ROWS=on`, `E4B_TRAIN_PAD_MASK=0` and `E4B_TRAIN_PAD_EXPERTS=0`.
- Five seeds, 0 to 4, each with all three sides. By turns another side comes first.
- **The seed is where the adapters begin, and nothing else.** Every run has the same 4,000 rows, and the interval over the seeds doesn't hold what other rows or another order would change.
- Everything else is as in Amendment 6: the installed trainer, one by one, Qwen3-30B-A3B, alpaca with `N_TRAIN=4000`, and the same learning rate.
- The held-out loss is taken on the 128 rows behind the training's: before, halfway (step 40 of 80, or 26 of 51) and at the end.
- The packages are two development commits: experts4bit-qlora `f506c0a8c8898649213a80d7ca9045ce63b40854` and grouped-nf4-gemm `d86d7b7bcac468ccb48780164fa1a9bc5c57fb8c`.

**A run counts if** it makes all its steps at its own token budget and on 97 % of the rows at least, every loss is a number, the adapter that it saves is finite and trained, and its counts show its switches.

## 2. The verdict

What is judged is how much higher the held-out loss of `one` is at the end, as a share of that of `today` with the same seed. The interval is the two-sided 95 % one over the seeds.

| verdict | when |
|---|---|
| `BREAKS` | one run of `one` stops by itself after its first micro-batch, or has a loss or an adapter that is no number, and the run of `today` with that seed is sound. A run that our time ends, or that is killed or never begun, is no such one |
| `HIGHER` | the whole interval is above zero, and not at 1 % or below |
| `AS GOOD` | the whole interval is at 1 % or below |
| `CANNOT TELL` | anything else, or a run of `today` lowered its held-out loss by 3 % or less |
| `NOT READ` | fewer than 4 seeds have both runs |

**`AS GOOD` is a statement about the end alone.** The held-out loss of these rows stops falling after about 1,000 of them, so a training that learns more slowly, but arrives within 4,000 rows, is `AS GOOD` too. The loss halfway is published with it.

**The time** is that of all steps by the trainer's own clock, without the looks, for 4,000 rows, compared within a seed. It `PAYS` if the whole interval is at 3 % of the time of the usual side or above. Three pairs are read: `one` against `today`, `one` against `two`, and `two` against `today`. Their held-out losses are published the same way, and only the first is judged.

**Reported, and decides nothing:** the memory that was live at the peak and what PyTorch held, the allocations that failed at first and were tried again, and the share of adapter calls that went expert by expert.

## 3. What follows

| the box says | then |
|---|---|
| `AS GOOD`, and `one` `PAYS` against `today` and against `two` | the settings of `one` may be named in the trainer's text as the fast ones for a 32 GB card, with both times, the memory live and held, and the loss at the end of one pass. **Not that a training learns as much from each row.** No default changes without the owner |
| `AS GOOD`, and `one` `PAYS` against `today` alone | the bigger micro-batch is not recommended. What is said of `two` rests on Amendment 7's box, and this one's numbers for it stand beside |
| `AS GOOD` and `PAYS` against `today`, and fewer than 4 seeds for `one` against `two` | nothing is said of the bigger micro-batch. That the settings of `one` are faster than today's may be said |
| `AS GOOD`, and `one` doesn't `PAY` against `today` | nothing is recommended, and the forecast below was wrong |
| `BREAKS` or `HIGHER` | nothing is recommended. The next question would be the learning rate for fewer steps |
| `CANNOT TELL` or `NOT READ` | nothing is decided. If the runs of `one` had to lower their token budget, that is said: it then doesn't fit on this card |

**What this can't see:** trainings that end while the loss still falls, other rows or another order of them, other models, longer rows, longer trainings and smaller cards.

## What is expected

1. **`one` needs 60 to 70 % less time than `today`, and 5 to 15 % less than `two`.** From the sixth box's steps: 249, 108 and 90 s, and about 5 s more for `one` by the next point.
2. **About a fifth of the adapter calls of `one` go expert by expert.** The kernels pad every expert's rows to those of the busiest expert, unless that block would have more than 2 GiB. With 8,192 places that happens in about 22 % of the calls, by the experts' shares on the sixth box, and with 4,096 in about 2 %. Such a call costs about 2.4 ms more.
3. **`AS GOOD`.**
4. The live memory at the peak is about 26 GB for `one`, by the package's own estimate for 8,192 places, and about 25 GB for `two`. The estimate gave 24.1 and 25.3 GB where the sixth box had measured 23.9 and 25.3. PyTorch holds more than that: on the sixth box one step of 48 with the three switches had already to try an allocation again, and it took about 300 ms longer. If that happens in every step of `one`, its gain over `two` is gone.
5. **What speaks against it:** in one trial for the [whole runs](https://github.com/pjordanandrsn/experts4bit-qlora/blob/b24998b9913366787da91f9569a5ccf95cd28ab8/bench/fullpass/WHOLERUNS-PREREG.md) an update with one micro-batch of 8,192 took 5.3 s, and with two of 4,096 2.7 s. The card drew much less power, so it waited. e4b also kept layers up to 30 GB there, and here none are kept. **The cause was not found**, so it may show here too.

## 4. The box

- One RTX 5090, `dnm-5090-9`. It has to pass the plan's floors, and for 20 s others may keep no more than 12 of the host's cores busy.
- At most 780 s a run. A run is not begun with less than 480 s left. With less than 6,300 s left at the door nothing is begun.
- What one run loses the others keep: with one seed lost the rest is still read.
- A machine that is refused before anything of ours ran may be replaced. After that there is no other try without a new amendment.
