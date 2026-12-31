# Amendment 12 to lane DNM's plan: whole trainings at the trainer's default token budget, with all four settings

**Written on 2026-12-29, after the first two parts of the thirteenth box were read, and before the box that it is for (`dnm-5090-14`).** It is rented only because buckets pay there beside the three switches, at 2,048 places, and because their gradients are as near to fp32.

- [The seventh box](RESULTS-dnm.md) showed that a whole training with the three switches ends at the same loss and takes 54 % less time. Its micro-batches had up to 4,096 places. The trainer's own default is 2,048.
- The thirteenth box, for [Amendment 10](DNM-AMENDMENT-10.md), takes single steps at 2,048 places. Its first two parts were read before the rest was done. Beside the three switches buckets saved 66 ms of 725 a micro-batch (47 to 84, 9 %), and all four together 248 of 908 (220 to 277, 27 %). With buckets the gradients are `AS NEAR AS A`, in nine pairs.

**This box asks what a user of this lane's recipe gets at the default token budget: does a whole training learn as much with the four settings, and how much sooner is it done?**

## 1. The runs

| setting | `GNF4_DECODED_FROM_ROWS=on` | `E4B_TRAIN_PAD_MASK=0` | `E4B_TRAIN_PAD_EXPERTS=0` | `NF4_QLORA_PAD_BUCKETS=1` |
|---|---|---|---|---|
| today | | | | |
| new | yes | yes | yes | yes |

- `TOKEN_BUDGET=2048`, in both. 124 steps of two micro-batches are once through the `N_TRAIN=4000` rows of alpaca, counted on the trainer's own rows without a card. A third of all places is padding, and a micro-batch has about 1,270 tokens.
- **The first switch has hardly anything to do here.** Decoding once needs 128 rows on average for each expert that got any. In the sixth box's steps no short micro-batch of up to 1,641 tokens had one such product, and here the fullest has 1,775. So this is in effect a test of the other three, with the first one on. The number of products that were decoded once is published.
- Five seeds, 0 to 4, each with both settings. The seed is where the adapters begin. By turns today's run comes first and the new one.
- Everything else is as in [Amendment 6](DNM-AMENDMENT-6.md): the installed trainer, one by one, Qwen3-30B-A3B, the same rank, learning rate and rows. The held-out loss is taken on the 128 rows behind the training's, before and after.
- **It is the lane's recipe, and not the trainer's defaults.** `FAST_TRAIN=1`, `GRAD_ACCUM=2`, `R=16`, `ALPHA=32`, `SEQ=2048` and `TRAIN_ATTN_4BIT=1` are set. Without `FAST_TRAIN=1` there are no grouped products for buckets to act on. The token budget, the sorting and the learning rate are the defaults.
- The packages are two development commits: experts4bit-qlora `f506c0a8c8898649213a80d7ca9045ce63b40854` and grouped-nf4-gemm `d86d7b7bcac468ccb48780164fa1a9bc5c57fb8c`.

**A run counts if** it makes all its steps at its token budget, every loss is a number, the adapter that it saves is finite and trained, and its counts show its settings. For the fourth one that means: no call of the adapters in one block with it, and none in buckets without it, but for micro-batches of 2,048 places. All calls have to be there, those of the held-out rows too. A block of more than 2 GiB goes expert by expert both ways, and how many did is published.

## 2. The verdict

As in Amendment 6. What is judged is how much higher the new setting's loss is, as a share of today's with the same seed, with the two-sided 95 % interval over the seeds. Both losses have to hold the bar: the held-out loss after training, and the training's own as the mean of steps 31 to 124, on rows that it hasn't seen before.

| verdict | when |
|---|---|
| `BREAKS` | one run with the new setting stops by itself, or has a loss or an adapter that is no number, and today's run with that seed is sound |
| `HIGHER` | for one of the two losses the whole interval is above zero, and not at 0.5 % or below |
| `AS GOOD` | for both the whole interval is at 0.5 % or below |
| `CANNOT TELL` | anything else, or one of today's runs lowered its held-out loss by 3 % or less |
| `NOT READ` | fewer than 4 seeds have both runs |

**The time** is that of all steps by the trainer's own clock, compared within a seed. It `PAYS` if the whole interval is at 3 % of today's time or above.

## 3. What follows

| the box says | then |
|---|---|
| `AS GOOD` and `PAYS` | the trainer's text may name the settings together for this token budget, with both times, the memory and the losses, and with the note that the first one hardly acts there. All stay off by default. Another default is the owner's choice |
| `AS GOOD`, and the time is anything else | nothing is recommended for this budget. What the seventh box allows at 4,096 places stays |
| `BREAKS` or `HIGHER` | buckets in every call are recommended nowhere, and the three switches not at this budget, until it is known which of the four it is |
| `CANNOT TELL` or `NOT READ` | nothing is decided. What the seventh and the thirteenth box allow stays as it is |

**What this can't see:** which of the four a difference comes from, other models, other data, longer trainings, and offloaded experts.

## What is expected

1. **`AS GOOD`,** with the pairs' held-out losses within 0.5 % and the training's own within 0.1 %. On the seventh box they were within 0.35 and 0.05 %, with twice as many held-out rows.
2. **`PAYS`, with 25 to 35 % of the time saved.** By the thirteenth box's steps 124 steps take about 225 s with today's settings and about 165 s with all four. On the seventh box the whole trainings saved more (54 %) than the sixth box's steps had said (46 %).
3. The peak of the memory is about the same with both. In the thirteenth box's steps it was 25.96 GB with either.

## 4. The box

- One RTX 5090, `dnm-5090-14`. It has to pass the plan's floors, and for 20 s others may keep no more than 12 of the host's cores busy.
- At most 780 s a run. A run is not begun with less than 400 s left. With less than 3,900 s left at the door nothing is begun.
- What one run loses the others keep: with one seed lost the rest is still read.
- The install may take 900 s. Up to three machines that are refused before anything of ours ran may be replaced, as in [Amendment 11](DNM-AMENDMENT-11.md). After that there is no other try without a new amendment.
