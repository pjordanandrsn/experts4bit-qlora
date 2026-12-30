# Lane DNM, results: with the three switches a whole training takes less than half the time and ends at the same loss

**Six trainings each, Qwen3-30B-A3B on one RTX 5090, 4,000 rows of alpaca, about half of all positions padding: 302 s with today's settings, 139 s with all three switches.** The held-out loss ends 0.12 % lower (95 % interval: 0.25 % lower to 0.01 % higher), which is `AS GOOD`. The new setting holds 1.5 GB more memory at its peak.

With the three switches on, sorting 256 rows by length at a time in place of 64 (`SORT_ROWS=256`) takes another 17 % off one pass, and it ends at a held-out loss that is no higher. Measured together against today's settings the four take 56 % less time. One micro-batch of 8,192 places in place of two of 4,096 saves another 6 % and ends 0.8 % higher, so it isn't recommended.

At the trainer's default token budget, 2,048, single steps take 20 % less time with the three switches and 27 % less if the adapters' products are also padded by buckets in every call (`NF4_QLORA_PAD_BUCKETS=1`). Five whole trainings each with all four took 191 s in place of 233, 18 % less, and ended at the same loss with the same memory. That host's processor was slow and seems to have held them back. A held-out evaluation with several rows in one forward (`EVAL_TOKENS=4096`) is 13 to 14 times as fast with the experts on the card and gives the same number.

Whole decoder layers kept instead of recomputed (`E4B_TRAIN_KEEP_LAYERS_GB=28`, new in the trainer) take another 10 % off a step at 2,048 places and 7 % at 4,096, beside the three switches and buckets, with the same gradients, byte for byte. They hold 1.8 and 3.3 GB more.

What each switch saves of a step:

| switches, all off by default | one by one | layer-major, experts offloaded |
|---|---:|---:|
| today, ms a micro-batch | 1,562 | 1,701 |
| the padding left out of the experts, `E4B_TRAIN_PAD_EXPERTS=0` | 976, **38 % less** | 1,139, **33 % less** |
| `GNF4_DECODED_FROM_ROWS=on` and `E4B_TRAIN_PAD_MASK=0` | 1,224, 22 % less | 1,396, 18 % less |
| **all three** | 839, **46 % less** | 1,018, **40 % less** |

Qwen3-30B-A3B, one RTX 5090, e4b's own trainer on alpaca, where half of all positions are padding. The sixth box decided it. The experts' gradients are as near to fp32 as today's. **The switches come with 0.61.0 and, for `GNF4_DECODED_FROM_ROWS`, with grouped-nf4-gemm 0.54.0.** Every box ran a commit from before; the fifteenth box's package code is the release's but for five lines of help text. [Receipts](receipts/README.md).

On long micro-batches with little padding (about 3,800 positions, the fourth box) the two earlier switches had these savings:

| change | switch, off by default | verdict | saves of a micro-batch |
|---|---|---|---:|
| each expert decoded once, in long calls only | `GNF4_DECODED_FROM_ROWS=on` | **`PAYS`** | 17 % |
| no padding mask | `E4B_TRAIN_PAD_MASK=0` | **`PAYS`** | 8 % |
| both | | **`PAYS`** | 25 % |
| chunks of 64 MiB | | nothing shown | |

# The fifteenth box: whole decoder layers kept instead of recomputed

**Read on 2026-12-30.** [Amendment 13](DNM-AMENDMENT-13.md) was public before it ran. Kit: `f8a5fc5fb`. The four settings took turns inside the installed trainer's own loop, on the same rows and with the same weights. All 48 turns of the 24 groups count at both token budgets. The card ran at 2,820 and 2,730 MHz and was limited to 500 W, below the usual 575.

Gradient checkpointing runs every decoder layer twice. `E4B_TRAIN_KEEP_LAYERS_GB=28` keeps the last layers of a micro-batch instead, as many as fit under 28 GB of allocated memory. In all rows the lane's four settings are on: `E4B_TRAIN_PAD_EXPERTS=0`, `E4B_TRAIN_PAD_MASK=0`, `GNF4_DECODED_FROM_ROWS=on` and `NF4_QLORA_PAD_BUCKETS=1`.

| `TOKEN_BUDGET=2048`, the trainer's default | layers kept of 48, on average | saves, ms a micro-batch | 95 % interval | share | memory at the peak | verdict |
|---|---:|---:|---:|---:|---:|---|
| layers kept under 28 GB | 17.1 | 64.4 | 59.0 to 69.9 | 10 % | 27.23 GB | **`PAYS`** |
| layers kept under 26 GB | 7.3 | 28.8 | 26.6 to 31.0 | 4 % | 25.74 GB | **`PAYS`** |
| A once more | 0 | 0.1 | -0.2 to 0.3 | 0 % | 25.45 GB | `NOTHING SHOWN` |

| `TOKEN_BUDGET=4096` | layers kept of 48, on average | saves, ms a micro-batch | 95 % interval | share | memory at the peak | verdict |
|---|---:|---:|---:|---:|---:|---|
| layers kept under 28 GB | 12.2 | 56.3 | 51.4 to 61.3 | 7 % | 27.08 GB | **`PAYS`** |
| layers kept under 26 GB | 6.9 | 31.3 | 27.7 to 34.9 | 4 % | 25.46 GB | **`PAYS`** |
| A once more | 0 | -0.3 | -0.5 to 0.0 | 0 % | 23.77 GB | `NOTHING SHOWN` |

| ms a micro-batch | every layer recomputed | under 26 GB | under 28 GB |
|---|---:|---:|---:|
| 2,048 places, 1,304 tokens on average | 641 | 612 | 577 |
| 4,096 places, 1,958 tokens on average | 796 | 764 | 739 |

"A once more" is the same setting as the one that all are held against. It says how well the clock reads zero.

**The gradients are the same bytes:** all 576 adapters, in all four groups of rows, at both token budgets and under both limits, with 4 to 21 layers of 48 kept. This was read in the trainer's deterministic mode, in which a step repeats itself on the card.

- **Both limits held.** The highest peak was 27.23 GB under 28 and 25.74 GB under 26, warm steps included. PyTorch had reserved up to 30.62 GB in all, on a card of 33.6 GB in the same unit.
- A kept layer saves 3.8 to 3.9 ms at 2,048 places and 4.5 to 4.6 ms at 4,096. More of them fit into the shorter micro-batches.
- A step behind one with kept layers takes no longer: 0.3 ms more at 2,048 places, and 0.1 ms less at 4,096.

| expected | read |
|---|---|
| the same bytes for all three, at both token budgets | yes |
| at 2,048 places 7 to 11 % saved under 28 GB, and 25 to 30 ms under 26 GB, where `PAYS` wasn't sure | yes, 10 %, and 29 ms |
| at 4,096 places 6 to 9 % under 28 GB, and about 4 % under 26 GB | yes, 7 % and 4 % |
| nothing between the two that are the same | yes |
| at most 28.0 GB allocated | yes |
| about 29.5 GB reserved | **more: 30.62 GB** |

**What follows by the plan:** the trainer's text names `E4B_TRAIN_KEEP_LAYERS_GB=28` for a card of 32 GB beside the four settings, at both token budgets, and says what 26 saved. It stays off by default. Since the gradients are the same bytes, no whole training is needed to see whether it learns as much. The formula prices a layer with its padding, so more would fit than are kept.

**What this doesn't show:** a whole training with it, today's settings without the other four, other models, cards with less memory, and rows longer than alpaca's.

# The fourteenth box: whole trainings at the trainer's default token budget

**Read on 2026-12-30.** [Amendment 12](DNM-AMENDMENT-12.md) was public before it ran. Kit: `c51422079`. Five seeds, each with today's settings and with all four new ones, on the same rows in the same order: 124 steps of two micro-batches of up to 2,048 places, once through 4,000 rows. All ten runs count. The verdict is **`AS GOOD`** for both losses, and **`PAYS`** for the time.

| seed | held-out loss, today | new | training's own loss, today | new | time, today | new |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1.0414 | 1.0407 | 1.2155 | 1.2157 | 236 s | 194 s |
| 1 | 1.0472 | 1.0415 | 1.2163 | 1.2156 | 232 s | 190 s |
| 2 | 1.0382 | 1.0406 | 1.2154 | 1.2157 | 232 s | 191 s |
| 3 | 1.0387 | 1.0398 | 1.2162 | 1.2160 | 232 s | 190 s |
| 4 | 1.0464 | 1.0441 | 1.2151 | 1.2160 | 231 s | 191 s |

| new against today, within a seed | the mean | 95 % interval |
|---|---:|---:|
| held-out loss, 128 rows, 2.9852 before training | 0.10 % lower | 0.47 % lower to 0.28 % higher |
| training's own loss, steps 31 to 124 | 0.01 % higher | 0.05 % lower to 0.07 % higher |
| time of all steps | 41.3 s less, **18 %** | 40.2 to 42.5 s |

- Real tokens a second: 1,354 with today's settings, 1,646 with the new ones.
- The peak of the memory was the same: 26.10 GB with today's settings and 26.11 with the new ones.
- `GNF4_DECODED_FROM_ROWS=on` hardly acts at this budget: 4 % of the products were decoded once.
- **On this host the processor seems to set the pace of the new settings.** A micro-batch took 765 ms with them, with a standard deviation of 19 ms from step to step, and 933 ± 54 ms with today's. The card drew about 400 W with them and 500 W, its limit, with today's. On the fifteenth box the same four settings kept the card at 500 W and took 641 ms. No run was made to prove it.

| expected | read |
|---|---|
| `AS GOOD` | yes |
| the held-out losses of a seed within 0.5 %, the training's own within 0.1 % | 0.54 % once, otherwise within 0.23 %; the training's own within 0.07 % |
| 25 to 35 % of the time saved | **less: 18 %** |
| the same peak of the memory | yes |

**What follows by the plan:** the trainer's text names the four settings together for this token budget, with both times, the memory and the losses, and with the note that the first one hardly acts there. All stay off by default. Another default is the owner's choice.

**What this doesn't show:** which of the four a difference comes from, other models or data, longer trainings, and offloaded experts.

# The thirteenth box: the adapters padded by buckets in every call

**Read on 2026-12-30.** [Amendment 10](DNM-AMENDMENT-10.md) and, for this box, [Amendment 11](DNM-AMENDMENT-11.md) were public before it ran. Kit: `1d042f71d`. The four settings took turns inside the installed trainer's own loop, on the same rows and with the same weights. All 48 turns of the 24 groups count at both token budgets. The card ran at 2,805 MHz.

`NF4_QLORA_PAD_BUCKETS=1` sorts the experts of a call by how many rows they got, and pads the adapters' products by groups of like size. Without it that happens from 2,048 real tokens a micro-batch on. Shorter ones are padded in one block.

| `TOKEN_BUDGET=2048`, the trainer's default | saves, ms a micro-batch | 95 % interval | share | verdict |
|---|---:|---:|---:|---|
| buckets beside the three switches | 66 | 47 to 84 | 9 % | **`PAYS`** |
| buckets with today's settings | 128 | 115 to 142 | 14 % | **`PAYS`** |
| the three switches | 183 | 140 to 226 | 20 % | **`PAYS`** |
| all four against today | 248 | 220 to 277 | 27 % | **`PAYS`** |

| `TOKEN_BUDGET=4096` | saves, ms a micro-batch | 95 % interval | share | verdict |
|---|---:|---:|---:|---|
| buckets beside the three switches | 8 | -8 to 24 | 1 % | `NOTHING SHOWN` |
| buckets with today's settings | 0 | -1 to 1 | 0 % | `NOTHING SHOWN` |
| the three switches | 922 | 747 to 1,096 | 53 % | **`PAYS`** |
| all four against today | 930 | 760 to 1,100 | 54 % | **`PAYS`** |

| ms a micro-batch | today | buckets | the three switches | all four |
|---|---:|---:|---:|---:|
| 2,048 places, 1,304 tokens on average | 908 | 779 | 725 | 660 |
| 4,096 places, 1,958 tokens on average | 1,730 | 1,731 | 809 | 800 |

**The gradients: both settings with buckets are `AS NEAR AS A`,** in nine pairs at 2,048 places. The middle one of the experts' adapters lies 0.50 % from fp32 with today's settings, with buckets and with all four alike. 99 of 100 are nearer than 0.57 %, and the furthest lies 1.22 % away. The planted fault, one adapter a tenth too strong, read 9.9 %.

- **All the difference is at the short micro-batches.** At 4,096 places two thirds of the adapters' calls had buckets already. With today's settings all did that didn't go expert by expert, so there both runs are the same.
- **At 4,096 places buckets hold less:** 23.77 GB at the peak in place of 25.26 beside the three switches. At 2,048 places all four settings had the same peak, 25.96 GB. No verdict was asked for this.
- **The first switch hardly acts at 2,048 places:** 2 % of the products were decoded once, and 71 % at 4,096.

| expected | read |
|---|---|
| at 2,048 places 60 to 130 ms saved beside the three switches, 10 to 20 % | 66 ms, 9 %: at the low end |
| more with today's settings | yes, 128 ms |
| **at 4,096 places 30 to 70 ms saved beside the three switches** | **no: 8 ms, and it could be nothing** |
| nothing at 4,096 places with today's settings | yes |
| the peak falls by about 1.5 GB at 4,096 places | yes |

On two boxes of an earlier lane buckets had cost time in calls of about 4,000 rows. Here the calls have about 10,000 rows on average at the shorter token budget, so nothing is said of calls as short as those.

**What follows:** whole trainings with all four settings at the trainer's default token budget ([Amendment 12](DNM-AMENDMENT-12.md)). Its box was rented after the first two parts of this one were read, as its plan says. The trainer's text names buckets since that was read. The tenth and the eleventh box, for the same two tests as this one and the twelfth, measured nothing: their machines were refused or too slow for the install.

# The twelfth box: several rows in one forward of an evaluation

**Read on 2026-12-30.** [Amendment 9](DNM-AMENDMENT-9.md) and, for this box, [Amendment 11](DNM-AMENDMENT-11.md) were public before it ran. Kit: `1d042f71d`. Four short trainings, and behind each six looks at the held-out loss with the same weights, by turns with a row a forward and with `EVAL_TOKENS=4096`. All four count.

| the experts are | loss, a row a forward | together | apart | time, a row a forward | together | times as fast |
|---|---:|---:|---:|---:|---:|---:|
| on the card, today's settings | 1.0740 | 1.0760 | +0.19 % | 39.8 to 42.9 s | 3.1 s | 13 |
| on the card, the three switches | 1.0734 | 1.0735 | +0.01 % | 40.3 s | 2.8 s | 14 |
| in the host's memory, today's settings | 1.0347 | 1.0378 | +0.31 % | 46.9 to 47.6 s | 2.8 to 2.9 s | 16 |
| in the host's memory, the three switches | 1.0349 | 1.0371 | +0.21 % | 47.3 to 48.1 s | 2.8 s | 17 |

- **On the card: the number is `SAME` and the time is `FASTER`.** 256 rows take 6 forwards in place of 256.
- **In the host's memory: the time is `FASTER`, and the number is `OTHER`.** 0.31 % is above the bar of 0.3 %. 64 rows take 3 forwards in place of 64. So the setting is not recommended there.
- Looks of the same way gave the same number each time, to the last digit.
- A look needs 0.9 GB more at its peak (23.5 GB on the card in place of 22.5), and stays below the training's own.
- With the experts in the host's memory and a look at 64 rows every 50 steps, the looks took 17 % of the training's time with today's settings and 27 % with the three switches. Together they take 1 and 2 %.

**Where the difference comes from,** counted afterwards from the same receipts: from rows with very short answers. The trainer's number is the mean of the rows' own means, so an answer of two tokens weighs as much as one of 130. In both runs with the experts in the host's memory one row with a two-token answer moved by about 0.2, and that alone is about 0.3 % of the mean of 64 rows. How far a row moves follows how short its answer is (correlation with one over its tokens: 0.86 there, 0.5 on the card). Counted by token the two ways lie 0.02 to 0.04 % apart in all four runs. That was not the plan's measure, so the verdict stays. A test of the token's mean would need a plan of its own.

| expected | read |
|---|---|
| on the card 2 to 3 s in place of about 45 | 2.8 to 3.1 s in place of 40 to 43 |
| in the host's memory 2 to 4 s in place of about 50 | 2.8 to 2.9 s in place of 47 to 48 |
| **`SAME`, with less than 0.1 % between them, and single rows that move by up to 2 %** | **no: up to 0.31 %, and one row moved by 28 %** |
| the peak about 1.5 GB higher | 0.9 GB |

# The ninth box: all of it against today's settings, and one bigger micro-batch

**Read on 2026-12-30.** [Amendment 8](DNM-AMENDMENT-8.md) was public before it ran. Kit: `223d2a7bf`. Five seeds, each with three settings, once through the same 4,000 rows. All fifteen runs count. The verdict for `one` against `today` is **`AS GOOD`**, higher but within the bar, and all three times **`PAY`**.

| | `today` | `two` | `one` |
|---|---:|---:|---:|
| the three switches | no | yes | yes |
| micro-batches a step, places in one | 2 of 4,096 | 2 of 4,096 | 1 of 8,192 |
| `SORT_ROWS` | 64 | 256 | 512 |
| time of all steps for 4,000 rows | 247 s | 108 s | 102 s |
| held-out loss halfway, the mean of five seeds | 1.052 | 1.054 | 1.081 |
| held-out loss at the end | 1.0405 | 1.0371 | 1.0456 |
| memory live at the peak | 23.9 GB | 24.8 GB | 24.2 GB |
| **memory that PyTorch held** | 25.9 GB | 29.4 GB | **31.3 GB** |
| adapter calls of the training that went expert by expert | 12 % | 2 % | 30 % |

| compared within a seed | held-out loss at the end | time |
|---|---|---|
| `one` against `today`, judged | 0.48 % higher (0.25 to 0.72 % higher) | **59 % less** |
| `two` against `today` | 0.33 % lower (0.05 to 0.62 % lower) | **56 % less** |
| `one` against `two` | **0.82 % higher** (0.71 to 0.93 % higher) | 6 % less |

**`two` is the better choice.** The plan allows to name the settings of `one` as the fast ones, because they hold the bar against `today`. They aren't recommended all the same: against `two` they save 6 s of 108, end at a higher loss in every seed, and leave under 2 GB of a 32 GB card.

The higher loss of `one` isn't explained here. It makes as many steps as `two` on as many rows. What differs is that a step takes one mean over all tokens in place of the mean of two micro-batches, and that 512 rows are sorted at a time.

| expected | read |
|---|---|
| `one` needs 60 to 70 % less time than `today` | 59 % |
| `one` needs 5 to 15 % less than `two` | yes, 6 % |
| about a fifth of the adapter calls of `one` go expert by expert, and 2 % of those of `two` | more: 30 %, and 2 % |
| `AS GOOD` | yes, and higher |
| 26 GB live for `one`, 25 for `two` | less for `one`: 24.2, and 24.8 |
| allocations tried again would cost `one` its gain | there were none |
| a micro-batch of 8,192 places may make the card wait, as in one earlier trial | not seen |

**The plan's reason was wrong.** It said that a micro-batch costs about 355 ms whatever is in it. That came from a fit without a term for short micro-batches, and [Amendment 10](DNM-AMENDMENT-10.md) corrects it: micro-batches below 2,048 tokens cost more, and with 256 rows sorted there are few of them. The measurement here doesn't depend on it.

**What this doesn't show:** trainings that end while the loss still falls, other rows or another order of them, other models, longer rows and smaller cards. The seed is only where the adapters begin.

# The eighth box: 256 rows sorted at a time in place of 64

**Read on 2026-12-30.** [Amendment 7](DNM-AMENDMENT-7.md) was public before it ran. Kit: `38db76595`. Six seeds, each with 64 and with 256 rows sorted by length at a time, once through the same 4,000 rows. The three switches are on in all twelve runs, and all twelve count. The verdict is **`AS GOOD`**, and **`PAYS`** for the time.

| | `SORT_ROWS=64`, the default | `SORT_ROWS=256` |
|---|---:|---:|
| time of all steps for 4,000 rows | 131 s | 109 s, **17 % less** (20.4 to 23.9 s) |
| steps of two micro-batches | 80 | 51 |
| padding | 49 % | 23 % |
| tokens a micro-batch | 1,965 | 3,077 |
| held-out loss at the end, the mean of the six seeds | 1.0423 | 1.0364 |
| peak of the memory | 25.4 GB | 24.8 GB |

**The held-out loss ends 0.56 % lower with 256** (95 % interval: 0.78 to 0.34 % lower). It was to be at most 1 % higher. **It learns more slowly at first:** after about 500 rows its loss is 10 % higher, because it has made a third fewer steps.

| rows trained on, about | held-out loss, 64 | 256 |
|---:|---:|---:|
| 0 | 2.985 | 2.985 |
| 500 | 1.102 | 1.212 |
| 1,000 | 1.077 | 1.093 |
| 1,500 | 1.058 | 1.061 |
| 2,000 | 1.053 | 1.052 |
| 2,500 | 1.058 | 1.050 |
| 3,000 | 1.045 | 1.043 |
| 3,500 | 1.042 | 1.038 |
| 4,000 | 1.042 | 1.036 |

From about 3,000 rows on both stay within 1 % of their end. **So this isn't a statement about how much a training learns from each row.** A training that stops after 1,000 rows is better off with 64.

| expected | read |
|---|---|
| `PAYS`, with 15 to 25 % of the time saved: 134 and 108 s | yes: 17 %, 131 and 109 s |
| `AS GOOD` | yes |
| at the first look a higher loss with 256 | yes, 10 % |
| the peak of the memory within 2 GB | yes, 0.6 GB lower |

**What follows by the plan:** the setting may go into a release. 64 stays the default, and another default is the owner's choice.

**What this doesn't show:** trainings that end while the loss still falls, other rows or another order of them, and other models. Where all rows have one length, sorting changes nothing.

# The seventh box: whole trainings with all three switches

**Read on 2026-12-30.** [Amendment 6](DNM-AMENDMENT-6.md) was public before it ran. Kit: `f23ba612e`. Six seeds, each with both settings, on the same rows in the same order: 80 steps of two micro-batches, once through 4,000 rows. All twelve runs count. The verdict is **`AS GOOD`** for both losses, and **`PAYS`** for the time.

| seed | held-out loss, today | new | training's own loss, today | new | time, today | new |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1.0258 | 1.0257 | 1.2307 | 1.2301 | 304 s | 144 s |
| 1 | 1.0229 | 1.0228 | 1.2307 | 1.2313 | 303 s | 139 s |
| 2 | 1.0232 | 1.0219 | 1.2302 | 1.2304 | 302 s | 139 s |
| 3 | 1.0257 | 1.0221 | 1.2304 | 1.2307 | 304 s | 139 s |
| 4 | 1.0245 | 1.0233 | 1.2310 | 1.2306 | 299 s | 138 s |
| 5 | 1.0227 | 1.0215 | 1.2307 | 1.2308 | 300 s | 138 s |

| new against today, within a seed | the mean | 95 % interval |
|---|---:|---:|
| held-out loss, 256 rows, 3.3151 before training | 0.12 % lower | 0.25 % lower to 0.01 % higher |
| training's own loss, steps 21 to 80 | the same | 0.03 % lower to 0.04 % higher |
| time of all steps | 162.5 s less, **54 %** | 160.9 to 164.1 s |

- Real tokens a second: 1,042 with today's settings, 2,256 with the new ones.
- The time is that of the steps by the trainer's own clock. Loading the model and looking at the held-out rows come on top, and cost the same in both.
- This card was limited to 450 W, below the usual 575. Its clock was 2,737 MHz in the middle of all samples under load.

| expected | read |
|---|---|
| `AS GOOD` | yes |
| the held-out losses of a seed within 0.3 %, the training's own within 0.1 % | 0.35 % once, otherwise within 0.13 %; the training's own within 0.05 % |
| 40 to 48 % of the time saved | **more: 54 %** |
| 1 to 1.5 GB more memory | yes, 25.38 GB in place of 23.93 |
| the seeds of one setting lie further apart than the two settings of one seed | not shown: about as far (0.14 % and 0.12 %, standard deviations) |

**What follows by the plan:** the three switches go into the next release, off by default, and the trainer's text names them together. Whether they become the default is the owner's choice.

**What this doesn't show:** other models or data, longer trainings, and whole trainings with offloaded experts. The switches were compared only together.

# The sixth box: the padding left out of the experts

**Read on 2026-12-29.** [Amendment 5](DNM-AMENDMENT-5.md) was public before it ran. Kit: `6ca791ba4`. The arms took turns inside the installed trainer's own loop, on the same rows and with the same weights. All 48 turns of the 24 groups count one by one, and all 20 layer-major. The card ran at 2,707 MHz.

| what is left out or added | loop | saves, ms a micro-batch | 95 % interval | share | verdict |
|---|---|---:|---:|---:|---|
| the padding left out of the experts | one by one | 586 | 520 to 653 | 38 % | **`PAYS`** |
| the same beside the two earlier switches | one by one | 384 | 324 to 445 | 31 % | **`PAYS`** |
| all three against today | one by one | 723 | 660 to 786 | 46 % | **`PAYS`** |
| the padding left out of the experts | layer-major | 562 | 490 to 634 | 33 % | **`PAYS`** |
| the same beside the two earlier switches | layer-major | 379 | 297 to 460 | 27 % | **`PAYS`** |
| all three against today | layer-major | 683 | 611 to 756 | 40 % | **`PAYS`** |

**The gradients: both arms are `AS NEAR AS A`.** The distance from fp32 of 11,884 experts' adapters, in the middle of nine pairs:

| | today | padding left out | all three |
|---|---:|---:|---:|
| the middle one | 0.50 % | 0.50 % | 0.52 % |
| 99 of 100 are nearer | 0.58 % | 0.58 % | 0.61 % |
| the furthest | 1.36 % | 1.36 % | 1.29 % |

- The planted fault, one adapter a tenth too strong, read 10 % in every pair.
- The furthest loss of a step was 0.6 % from today's with the padding left out, and 1.1 % with all three. The means lie within 0.1 %.
- The length of a step's whole gradient was up to 7.6 % from today's in single steps, and equal in the mean (within 0.4 %). The two earlier switches, which leave no padding out, differ as much (6.9 %). So this is rounding, and not the padding.

## Why it saves so much

| one by one, all timed steps | today | padding left out |
|---|---:|---:|
| adapter calls that went expert by expert | 2,812 of 18,432 | 0 |
| kernel launches a micro-batch | 38,896 | 20,836 |
| the frozen products, ms on the card | 697 | 409 |
| everything else, ms on the card | 757 | 534 |
| the time follows the share of padding (correlation) | 0.66 | -0.86 |
| the time follows the number of tokens (correlation) | -0.42 | 0.94 |

Padding tokens are alike, so they all go to the same few experts. Those get so many rows that the adapters' padded block grows too large, and each expert is computed by itself. Without the padding that doesn't happen. A step's time now follows the tokens in it.

## Against the forecast

| expected | read |
|---|---|
| 30 to 50 % saved one by one | 38 % |
| as much beside the two earlier switches | 31 %, somewhat less |
| 20 to 40 % layer-major | 33 % |
| about two thirds of the calls still decoded once | 71 % |
| today's time follows the padding, the new one the tokens | yes |
| **no more memory than today** | **no: 25.27 GB in place of 23.93 one by one, and 11.9 in place of 10.5 layer-major** |
| no loss more than 1 % from today's | 1.06 % once, with all three |

The memory was not measured further. One likely cause is that a third of the adapter calls now go in one padded block and not by groups of like size, which is quicker and holds more at once.

## What follows

As the plan says, whole trainings with all three switches were next ([Amendment 6](DNM-AMENDMENT-6.md)). The seventh box read them.

# The fifth box: e4b's own training loop with both switches

**Read on 2026-12-29.** [Amendment 4](DNM-AMENDMENT-4.md) was public before it ran. Kit: `333e7ef40`. The installed trainer ran unchanged, on its own data (alpaca), and the card ran at 2,887 MHz. The question was whether the loop runs, and not how fast.

| loop | steps | verdict |
|---|---:|---|
| one by one | 40 | **`RUNS`** |
| layer-major, experts offloaded | 10 | **`RUNS`** |

| both switches against today | bar | one by one | today against itself | layer-major |
|---|---:|---:|---:|---:|
| the furthest step's loss | 10 % | 0.47 % | 0.28 % | 0.25 % |
| the mean loss | 3 % | 0.03 % | 0.01 % | 0.02 % |
| the furthest held-out loss | 1 % | 0.30 % | 0.19 % | 0.37 % |
| the peak of the card's memory, GB | +0.3 | 25.13 and 25.13 | 25.13 | 10.44 and 10.37 |

- Every switch did what it says: no attention call in training got a mask, and every call on 2,048 positions or more was decoded once. One micro-batch of 80 was shorter and stayed on today's route.
- The held-out loss before training was the same to the last bit. One by one it fell from 2.394 to 0.997 with today's settings and to 0.999 with both.
- Layer-major compares two forward passes bit by bit on its first step. With both switches they were equal.
- **After training, the held-out loss with both switches was the higher one in both loops, by 0.17 % and 0.37 %.** Today's second run was higher than its first too, by 0.09 %. So few runs can't tell that from chance. A whole training has to.

## What was expected

| expected | read | |
|---|---|---|
| both loops `RUNS` | both | held |
| no step more than 5 % apart, held-out within 0.5 % | 0.47 %, 0.37 % | held |
| as much memory as today, give or take 0.1 GB | the same, and 0.07 less | held |
| layer-major repeats itself on its first step | it did | held |
| 15 to 25 % less time a micro-batch, one by one | 10 % | **missed** |

One by one a micro-batch took 1,619 ms with today's settings, 1,621 the second time, and 1,450 with both. In layer-major it was 1,996 and 1,819. These are medians of runs that did not take turns, and they decide nothing.

## Padding costs more than length here

Nobody had asked this, so it is an observation and no verdict. Half of all positions in these micro-batches are padding. **In all five runs a step's time follows its share of padding (correlation 0.82 to 0.91) and not its number of positions (−0.54 to 0.10).** With today's settings, one by one:

| steps | padding | ms a step |
|---|---:|---:|
| the quarter with the least padding | 37 % | 2,853 |
| the quarter with the most | 62 % | 4,915 |

The first three steps are left out. On the fourth box a tenth of all positions were padding, so it could show little of this. The cause is not known. Padding tokens are alike, so they may all go to the same few experts, and then the adapters' padded blocks grow. The run did not count that.

## What follows

- By the plan both switches may go into a release, off by default, for both loops.
- A default still needs whole trainings.
- The next question for speed is why padded micro-batches are slow.

# The fourth box: both changes as they are built

**Read on 2026-12-29.** [Amendment 3](DNM-AMENDMENT-3.md) was public before it ran. Kit: `4b3dd7f72`. It was the first two boxes' machine, and its card ran at 2,790 MHz.

| arm | ms a micro-batch | forecast | the change | saves | 95 % interval | |
|---|---:|---:|---|---:|---:|---|
| A, today | 1,340 | 1,340 | | | | |
| B, decoded once | 1,114 | 1,140 | decoding once | 227 | 222 to 231 | **`PAYS`** |
| E, no mask | 1,235 | 1,236 | no mask | 105 | 94 to 116 | **`PAYS`** |
| C, both | 1,008 | 1,037 | both | 332 | 321 to 343 | **`PAYS`** |

No arm needs more memory than today, and each keeps the same number of layers.

## The gradients

**B, C and E are `AS NEAR AS A`, and so are their losses.** For decoding once, each of 23,488 adapters was judged by the middle one of its distances over nine pairs of micro-batches that no box had read before:

| distance from fp32 | today | decoded once | times | bar |
|---|---:|---:|---:|---:|
| the middle adapter | 0.0048 | 0.0052 | 1.07 | 1.5 |
| 99 of 100 are nearer | 0.0058 | 0.0062 | 1.08 | 1.5 |
| the 1 in 100 furthest, mean | 0.0064 | 0.0072 | 1.13 | 1.5 |
| the 25 furthest, mean | 0.0096 | 0.0112 | 1.17 | 2 |
| the furthest | 0.0127 | 0.0155 | 1.23 | 2 |

- In every pair by itself the bars of 1.5 times held as well: 1.17 times at most.
- The planted fault read 0.101, four times the bar.
- Three adapters are more than twice as far from fp32 as today, and one is the other way round. None of the four is among the 25 furthest.
- The adapter that kept decoding once from a yes on the second box, `gate_up` of expert 103 of layer 18, reads 0.83 and 0.90 times today's distance.
- 696 adapters had tokens in fewer than six pairs. They are judged only within each pair.
- **Do the errors add up?** Over the sum of all nine pairs the middle adapter is 0.0042 from fp32, where today's is 0.0038: 1.11 times.

**So decoding once is a little less exact than today, by about 7 %, and everywhere by about the same.** That is well inside the bars. It is not nothing, and only a whole training can say whether it matters.

## The length rule holds

| positions | calls decoded once | saves | of |
|---:|---:|---:|---:|
| 512 | none | −0.5 ms (−1.4 to 0.4) | 250 ms |
| 1,024 | none | 0.1 ms (−0.3 to 0.5) | 435 ms |
| 2,048 | 97 % | 65 ms (65 to 65) | 884 ms |

Decoding every call once had cost 65 ms at 512 positions and 14 at 1,024. The switch leaves those calls on today's route.

## What follows

- Both switches are worth having. They stay off by default.
- **e4b's memory plan now knows of decoding once.** For this model its numbers stay as they were at every length up to 4,096, at the
  default chunk of 256 MiB. The adapters' backward needs more, at another time. That agrees with the equal peaks above. A larger
  `GNF4_DECODED_MAX_BYTES` can cost kept layers, and the plan counts that.
- Before a release, the trainer's own loop has to run with `E4B_TRAIN_PAD_MASK=0` on a card. Here the kit called the model. (The fifth box did that.)
- A default needs whole trainings.

# The third box: the mask on today's route

**Read on 2026-12-29.** [Amendment 2](DNM-AMENDMENT-2.md) was public before it ran. Kit: `78605ae43`. It was another machine than before, and its card ran at 2,355 MHz where the last one ran at 2,812. So its times are longer, and they are not set beside the forecast.

| arm | ms a micro-batch | the change | saves | 95 % interval | |
|---|---:|---|---:|---:|---|
| A, today | 1,481 | | | | |
| **E, no mask** | **1,357** | **no mask** | **125** | **111 to 138** | **`PAYS`** |
| B, decoded once | 1,246 | decode once | 235 | 231 to 239 | reported only |
| C, both | 1,123 | both | 358 | 341 to 374 | reported only |

- **The gradients of E are `AS NEAR AS A`.** The experts' are A's to the last bit, and the attention's are within 1 % of A's in the middle. So are the losses: 0.0051 from fp32 in the mean, where A is 0.0054.
- **It saves time on short micro-batches too:** 18 ms of 280 at 512 positions (6 to 31), 34 of 494 at 1,024 and 71 of 979 at 2,048.
- It takes 0.1 GB less memory at the peak, and keeps the same layers.
- The attention's time on the card goes from 128 to 34 ms.

By the plan, the switch that leaves out the mask is worth having: `E4B_TRAIN_PAD_MASK=0`, on a development branch. It stays off by default, and is checked again on its own before a release.

## The one expert

Expert 103 of layer 18 was what kept decoding once from a yes. Here its layer's experts ran on nine pairs of micro-batches, the first pair four times.

| distance from fp32, the middle of nine pairs | today | decoded once | |
|---|---:|---:|---|
| `gate_up`, first half | 0.0051 | 0.0051 | `NOT CLEARLY FURTHER THAN A` |
| `gate_up`, second half | 0.0045 | 0.0048 | `NOT CLEARLY FURTHER THAN A` |

**So the second box's number was one draw, and this page was wrong to call it a pattern.** On that same pair of micro-batches decoding once read 0.56, 1.18, 1.23 and 1.87 times today's distance in four tries.

**Why this expert swings so much:** it is where the first token of many rows goes. In every draw the eight tokens that weigh most in its gradient are first tokens, and all of such a token's input sits in a single number. On that pair their parts are up to 4.5 times as large as the whole gradient, so they nearly cancel, and small rounding errors in them show up large in what is left. Taking the same rows again moves even fp32's own answer by 2 to 14 %.

The forecast was wrong here: it expected 1.5 to 2.5 times today's distance, from the rounding of the weights. The error of rounded weights is not found in the route's error, and the control was not clean either. Over the whole layer decoding once is 6 to 9 % further from fp32 than today in the middle, and no expert is 1.4 times as far.

**What followed:** a plan that judges each expert over several pairs of micro-batches, because one draw says little. The fourth box ran it.

# The second box: both changes, one on top of the other

**Read on 2026-12-29.** The [plan](DNM-PREREG.md) and its [Amendment 1](DNM-AMENDMENT-1.md) were public before this box ran. Kit: `59f3c1f21`.

**The verdict, by the plan's rules: `NO YES` for decoding an expert once and for leaving out the padding mask.** The times alone would say `PAYS` for both. The gradients say `CANNOT TELL`, because of one expert out of about 23,300 adapter gradients. No speed is claimed from this page, no default changes, and nothing of it is in a release.

## The times

Qwen3-30B-A3B, one RTX 5090, micro-batches of about 3,800 positions, 16 cycles over 8 blocks of rows, learning rate 0. In ms a micro-batch:

| arm | time | the change | saves | 95 % interval |
|---|---:|---|---:|---:|
| A, today | 1,340 | | | |
| B, each expert decoded once | 1,140 | decode once | 200 | 196 to 203 |
| C, and no padding mask | 1,037 | no mask | 104 | 89 to 119 |
| D, and chunks of 64 MiB | 1,036 | smaller chunks | 0 | −5 to 6 |

C against A is 304 ms (290 to 317), 23 % of today's time. Memory and the number of kept layers are the same in all four.

**Decoding once costs time on short micro-batches:** 65 ms of 255 at 512 positions and 14 of 440 at 1,024. At 2,048 it saves 41 of 884. So it could only ever be chosen by length.

The mask does what was expected of it: without it PyTorch takes its flash kernel, and the attention's time on the card goes from 112 to 29 ms.

## The gradients

| against fp32 | today's furthest | decoded once | bar |
|---|---:|---:|---:|
| experts' adapters: the middle one | 0.0048 | 0.0051 | 1.5 times |
| the 1 in 100 furthest, mean | 0.0075 | 0.0087 | 1.5 times |
| the 25 furthest, mean | 0.0102 | 0.0133 | 2 times |
| **the furthest** | **0.0160** | **0.0338** | **2 times** |

All other bars hold in all seven groups. The three arms share this one number, because all three decode once.

**The plan asks to look into the module that is named before anything is built.** It is the `gate_up` adapter of expert 103 in layer 18, with 244 tokens:

| distance from fp32 | today, first box | decoded once, first box | today, this box | decoded once, this box |
|---|---:|---:|---:|---:|
| its first half (A) | 0.0227 | 0.0224 | 0.0160 | 0.0338 |
| its second half (B) | 0.0102 | 0.0198 | 0.0107 | 0.0252 |

- It is the furthest expert on both boxes, and on today's path as well. Something about it is sensitive to rounding whatever the path.
- It is not a small gradient that makes a small error look large. The gradient is three times the layer's median, and the error 7 to 20 times the median, on both paths.
- Decoding once is about twice as far off in three of the four readings. ~~That is a pattern and not one unlucky draw.~~ **The third box showed that it was a draw.**
- ~~A likely cause: this route rounds the weights to bf16 before it multiplies.~~ The third box did not find that either.

**The mask is not what is in doubt.** In the attention's three groups, C is within 2.1 % of today's distances. It has no yes because it was only tested on top of decoding once. The plan says what follows: an arm of its own, on today's route.

## The losses

Mean distance from the losses in fp32, over 32 updates (mean loss 0.4408): today 0.0054, decoded once 0.0041, and without the mask as well 0.0037. All arms are `AS NEAR AS A`. Without the mask the loss is 0.0041 higher than today's, as on the first box, and nearer to fp32.

## The first box beside it

Its times of B, C and D were opened after this box had decided. They are 199 ms for decoding once and 104 ms for the mask. **Both boxes ran on the same machine,** so this shows that the reading repeats, and nothing about other machines.

## Against the forecast

| ms a micro-batch | expected | read |
|---|---:|---:|
| the frozen experts' products, today | 675 | 554 |
| the same, decoded once | 379 | 327 |
| the attention, with and without the mask | 146 and 21 | 112 and 29 |
| a micro-batch with both changes | 920 | 1,037 |

Today's input gradient takes 5.6 ms a layer, so of the three earlier readings the one of 6.0 was nearest. The saving fell short because today's products were cheaper than thought.

**Not tested on any of the four boxes:** another kind of card, another model, a whole training, and what small differences add up to over many steps.
