# Amendment 4 to lane DNM's plan: e4b's own training loop with both switches

**Written on 2026-12-29, after the fourth box and before the fifth (`dnm-5090-5`).** The fourth box said that both changes pay. There the test called the model itself. The trainer that users start, `python -m experts4bit_qlora.train`, has a loop of its own, and with `E4B_TRAIN_PAD_MASK=0` that has only run in tests without a card. [Amendment 3](DNM-AMENDMENT-3.md) asks for this run before the switch may go into a release.

**This box asks whether the loop runs, and not how fast.** Speed and gradients were judged on the boxes before.

## 1. The runs

The trainer is the installed one and nothing in it is changed. Each run is a process of its own, in this order:

| run | loop | `GNF4_DECODED_FROM_ROWS` | `E4B_TRAIN_PAD_MASK` |
|---|---|---|---|
| `today` | one by one | | |
| `both` | one by one | `on` | `0` |
| `major-today` | layer-major | | |
| `major-both` | layer-major | `on` | `0` |
| `today-again` | one by one | | |

- The switch for the mask acts at two places, one in each loop. So both loops run.
- All runs: Qwen3-30B-A3B, `FAST_TRAIN=1`, `TOKEN_BUDGET=4096`, `GRAD_ACCUM=2`, `SEQ=2048`, `R=16`, `ALPHA=32`, `LR=0.0002`, seed 0.
- One by one: `STEPS=40`, `EVAL_EVERY=20`, `TRAIN_ATTN_4BIT=1`.
- Layer-major: `STEPS=10`, `EVAL_EVERY=50`, so none in between, `OFFLOAD_EXPERTS=1`, `LAYER_MAJOR=1`.
- Everything else is the trainer's default, its data too: alpaca, 2,000 rows to train on and 64 held out. Its rows are much shorter than the lane's: about 25 to a micro-batch of 3,800 positions, and half of those are padding. Forty steps take each row once.
- The packages are two development commits: experts4bit-qlora `4b9a2dcc1d27477aaba3c9c3a7fdc4fa81736ef8` and grouped-nf4-gemm `d86d7b7bcac468ccb48780164fa1a9bc5c57fb8c`.

A watcher takes notes. It wraps the loader, the padding, the held-out loss and the log, and hooks onto the attention modules. The steps' losses and times are the trainer's own record (`TR1_CENSUS=1`).

## 2. What has to hold

**A run counts if** it makes all its steps at its token budget, every loss is a number, and the adapter that it saves is finite and trained. The counts have to show the switches:

- With the mask off, no attention call in training gets a mask. With it on, every one on a padded micro-batch does.
- With decoding once on, every call on 2,048 positions or more is decoded once. There each of the 128 experts can have 128 rows. A shorter call may stay on today's route. With the switch off, none is decoded.

**Then `both` is held against `today`, on the same micro-batches:**

| what | bar | from |
|---|---|---|
| the loss of each step | within 10 % | the plan's bar for one update |
| the mean of all steps | within 3 % | the plan's bar for the mean |
| each held-out loss, before, during and after | within 1 % | four processes of this trainer ended within 0.3 % of each other, with other settings ([lane P146](../p146/RESULTS-p146.md)) |
| the peak of the card's memory | 0.3 GB more at most | Amendment 3's forecast |

- After some steps the two runs have different adapters, because the kernels round differently and every step builds on the last. So the losses can't be equal. `today-again` shows how far today's loop is from itself.
- **These bars find gross faults and no small ones.** Two processes of this trainer have differed by 0.6 % at most in one step and by 0.05 % in the mean. On the fourth box the losses without the mask and with decoding once were 0.9 % above today's in the mean. Small differences were the gradients' question, and the earlier boxes answered it.
- One by one, today's loop has to lower the held-out loss by more than 3 %. If it doesn't, the bars show nothing.

## 3. The verdict, for each loop by itself

| verdict | when |
|---|---|
| `RUNS` | all of the above holds |
| `DOES NOT RUN` | `today` counts and `both` does not, by its own doing |
| `OTHER LOSSES` | a bar on the losses is broken |
| `NEEDS MORE MEMORY` | only the bar on the memory is broken |
| `CANNOT TELL` | a bar on the losses is broken, and today's second run breaks one too or is missing. Or today's loop learned nothing |
| `NOT READ` | `today` does not count, or `both` was stopped by our time limit or killed, or a receipt is missing, or the micro-batches differ |

A run that hangs is stopped by the time limit. So a hang reads `NOT READ` too, and its log has to be looked at.

`today-again` is only made one by one. In layer-major a broken bar is `OTHER LOSSES`.

**The times are reported and decide nothing.** Each run is one process, and nothing takes turns.

## 4. What follows

| the box says | then |
|---|---|
| one by one `RUNS` | both switches may go into a release, off by default |
| layer-major `RUNS` | there too |
| layer-major anything else, one by one `RUNS` | before a release the trainer refuses `E4B_TRAIN_PAD_MASK=0` together with `LAYER_MAJOR=1`, or the fault is found and fixed |
| one by one `DOES NOT RUN`, `OTHER LOSSES` or `NEEDS MORE MEMORY` | no release has the switches until the cause is known |
| one by one `CANNOT TELL` or `NOT READ` | nothing is decided |

A default still needs whole trainings. Forty steps are none.

## What is expected

1. Both loops `RUNS`.
2. No step is more than 5 % apart, and the held-out losses are within 0.5 %. The one before training is the same to the last bit, because the trainer evaluates one short row at a time and without a mask, whatever the switches say. On the fourth box the furthest update was 0.022 apart, on losses of 0.26 to 0.72 and with adapters that did not train.
3. `both` holds as much memory as `today`, give or take 0.1 GB.
4. One by one a micro-batch takes 15 to 25 % less time with both switches. That box read 25 %, on longer rows and with 17 layers kept, which this trainer does not do.
5. **The one real doubt is layer-major.** On its first step it runs the model's forward twice and refuses if the two differ in one bit. Nobody has seen whether decoding once or PyTorch's flash attention repeats itself there.

## 5. The box

- One RTX 5090, `dnm-5090-5`. It has to pass the plan's floors.
- At most 600 s a run, and none is begun with less than 240 s left. With less than 3,600 s left at the door nothing is begun at all.
- The trainer's rows are fetched once before the first run.
- A run that is lost ends nothing but itself. A loop whose `today` is lost can't be read.
- A machine that is refused before anything of ours ran may be replaced. After that there is no other try without a new amendment.
