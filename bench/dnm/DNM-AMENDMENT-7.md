# Amendment 7 to lane DNM's plan: more rows sorted at a time

**Written on 2026-12-29, after the sixth box and before any that this plan is for (`dnm-5090-8`).** The seventh box, for [Amendment 6](DNM-AMENDMENT-6.md), had not been read when this was written, so nothing here rests on it.

On [the sixth box](RESULTS-dnm.md) with all three switches, a fit over the timed steps gave a micro-batch about 355 ms that it costs whatever is in it, 219 ms for each 1,000 tokens and 29 ms for each 1,000 places of padding. So a micro-batch pays best when it is full of tokens.

The trainer sorts its rows by length, 64 at a time, and cuts them into micro-batches of at most 4,096 places. Each lot begins with its shortest rows, right behind the longest of the lot before, and a micro-batch across that border is mostly padding. `SORT_ROWS=256` sorts 256 at a time. It is a new setting of the trainer. 64 stays the default.

**This box asks whether one pass over the same rows ends at the same held-out loss with it, and how much sooner it is there.**

## 1. The runs

| | `SORT_ROWS=64` | `SORT_ROWS=256` |
|---|---:|---:|
| steps of two micro-batches | 80 | 51 |
| rows trained on, of 4,000 | 3,998 | 3,996 |
| tokens a micro-batch | 1,965 | 3,077 |
| padding | 49 % | 23 % |

The numbers were counted on the trainer's own rows, without a card.

- Six seeds, 0 to 5, each sorted both ways. By turns 64 comes first and 256.
- **The seed is where the adapters begin, and nothing else.** The trainer doesn't shuffle, so every run has the same 4,000 rows in the same order, and the interval over the seeds doesn't hold what other rows or another order would change.
- **Every run has all three switches:** `GNF4_DECODED_FROM_ROWS=on`, `E4B_TRAIN_PAD_MASK=0` and `E4B_TRAIN_PAD_EXPERTS=0`.
- Everything else is as in Amendment 6: the installed trainer, one by one, Qwen3-30B-A3B, alpaca with `N_TRAIN=4000`, `TOKEN_BUDGET=4096`, `GRAD_ACCUM=2` and `LR=0.0002`.
- The held-out loss is taken on the 128 rows behind the training's: before, then every 10 steps with 64 and every 6 with 256, which is about every 500 rows, and at the end.
- The packages are two development commits: experts4bit-qlora `f506c0a8c8898649213a80d7ca9045ce63b40854` and grouped-nf4-gemm `d86d7b7bcac468ccb48780164fa1a9bc5c57fb8c`.

**The two differ in more than speed.** With 256 a step has more rows, so there are fewer steps, and the rows of a micro-batch are more alike in length. The learning rate goes through the same curve in fewer steps. That is what a user gets who only sets the variable, and it is what is compared.

**A run counts if** it makes all its steps at its token budget and on 97 % of the rows at least, every loss is a number, the adapter that it saves is finite and trained, and its counts show all three switches.

## 2. The verdict

What is judged is how much higher the held-out loss is at the end with 256, as a share of that with 64 and the same seed. The interval is the two-sided 95 % one over the seeds.

| verdict | when |
|---|---|
| `BREAKS` | one run with 256 stops by itself after its first micro-batch, or has a loss or an adapter that is no number, and the run with 64 and that seed is sound. A run that our time ends, or that is killed or never begun, is no such one |
| `HIGHER` | the whole interval is above zero, and not at 1 % or below |
| `AS GOOD` | the whole interval is at 1 % or below |
| `CANNOT TELL` | anything else, or a run with 64 lowered its held-out loss by 3 % or less |
| `NOT READ` | fewer than 5 seeds have both runs |

**`AS GOOD` is a statement about the end alone.** On the fifth box the held-out loss of these rows had stopped falling after about 1,000 of them. A training that learns more slowly, but arrives within 4,000 rows, is `AS GOOD` too. So these are always published with the verdict, though they decide nothing:

- the held-out loss after every 500 rows or so, both ways,
- from how many rows on it stays within 1 % of its end, both ways,
- how much higher it is with 256 at the first look, where it still falls.

The bar is twice that of Amendment 6. There the two sides calculate the same steps, and here they are different steps. The training's own loss can't be compared, because its micro-batches hold other rows. How far the seeds lie apart and the peak of the card's memory are reported too.

**The time** is that of all steps by the trainer's own clock, without the looks, for 4,000 rows, compared within a seed: `PAYS` if the whole interval is at 3 % of the time with 64 or above.

## 3. What follows

| the box says | then |
|---|---|
| `AS GOOD` and `PAYS` | the setting may go into a release. 64 stays the default. The text may say what 256 saves, and that one pass over 4,000 rows ended at the same held-out loss. It says from how many rows on, and **not that a training learns as much from each row**. Another default is the owner's choice |
| `AS GOOD`, and the time is anything else | it goes into no release: it would be a setting without a use |
| `BREAKS` or `HIGHER` | it goes into no release with a recommendation. The next question would be the learning rate for fewer steps |
| `CANNOT TELL` or `NOT READ` | nothing is decided. If the runs with 256 had to lower their token budget, that is said: they then don't fit at this budget |

**What this can't see:** trainings that end while the loss still falls, other rows or another order of them, data whose rows are all of one length, where sorting changes nothing, other models, and longer trainings.

## What is expected

1. **`PAYS`, with 15 to 25 % of the time saved.** The fit gives 134 s with 64 and 108 s with 256.
2. **`AS GOOD`,** because the loss has room to arrive with a third fewer steps.
3. At the first look the loss with 256 is higher.
4. The peak of the memory is within 2 GB of that with 64. No micro-batch so far had more than 2,803 tokens, and here the fullest has 3,730.

## 4. The box

- One RTX 5090, `dnm-5090-8`. It has to pass the plan's floors, and for 20 s others may keep no more than 12 of the host's cores busy.
- At most 700 s a run. A run is not begun with less than 420 s left. With less than 5,700 s left at the door nothing is begun.
- What one run loses the others keep: with one seed lost the rest is still read.
- A machine that is refused before anything of ours ran may be replaced. After that there is no other try without a new amendment.
