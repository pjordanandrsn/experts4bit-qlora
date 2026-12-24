# TRS: do 64-row tiles make a real Qwen3-30B-A3B training step faster on an RTX 5090? (grouped-nf4-gemm#625)

**Status: REGISTERED before any data.** Lane TRS, work item grouped-nf4-gemm#625. The kit is that repository's `bench/real-tiles/` at
`2aa70d327331d1cba8655c2e1ede90f37d5dab8f`, and its `PREREG-trs.md` is the draft of this text. This copy, on experts4bit-qlora's protected branch
`registration/trs`, is the registration; the results go to that repository. File names below are that repository's.

`GNF4_PREFILL_TILE_MAX=64` keeps the fused forward from cutting tiles taller than 64 rows. The shipped rule takes 128 from about 1,280 tokens up. The output is the same bit for bit.
[Lane FTH](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/2aa70d327331d1cba8655c2e1ede90f37d5dab8f/bench/fwd-tiles/RESULTS-fth.md) read the cap on eight stand-in layers with made-up routing: a step of 4,096 tokens took 0.948 of the time with bf16 adapters and 0.965 with fp32. **What is left of that in a whole step of the real model?**

| arm | set | the forward's tiles at these lengths | the input gradient's |
|---|---|---|---|
| `ship` | nothing | 128 rows | 32 rows |
| `cap` | `GNF4_PREFILL_TILE_MAX=64` | at most 64 | 32 |

- **Left out: the backward rule, `GNF4_DGRAD_TILE_RULE=cost`. Lane DTH's bar for that rule failed, and it stays failed.** An earlier draft had an arm and a bar, B4, for it. B4 was dropped before any run, so it did not fail, and this lane
  says nothing about the rule.
- **grouped-nf4-gemm#623 is not in the commit.** It rewrites the loop that a few delta calls take, in both arms alike. Here it is
  **plain autograd, as before grouped-nf4-gemm#623**. The receipts and the results name it too.

## What we expect

`power.py` ([receipt](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/2aa70d327331d1cba8655c2e1ede90f37d5dab8f/bench/real-tiles/receipts/power.json)): what FTH saved in eight layers, times six, over the step that [lane BKA](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/2aa70d327331d1cba8655c2e1ede90f37d5dab8f/bench/bucket-admission/RESULTS-bka.md) timed on this model.

| at 4,096 tokens | bf16 adapters | fp32 |
|---|---|---|
| the shipped step | 3,048 ms | 3,666 ms |
| `cap` over `ship`, a row's repeats | **0.976** | **0.979** |
| the same on a new row, if it costs what it cost on FTH's box; on DTH's | 0.976; 0.976 | 0.981; 0.984 |

In training every row is new, and with fp32 adapters a new row costs more: an fp32 step of eight layers 65 and 189 ms (medians) on those two boxes. Nobody timed the step at 2,048 tokens. At half the longer one, `cap` over `ship` would be
0.974 (bf16) and 0.979 (fp32). BKA's card ran under a lower power limit than this lane asks for.

## Run

- **Box:** one RTX 5090, image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel` (torch 2.8.0+cu128), triton 3.4.0, transformers 5.18.0, bitsandbytes 0.50.2. One process an adapter dtype, both arms in it.
- **The commits:** the grouped-nf4-gemm one named above, whose `kernel/` is `main`'s at `51a3abe43c4d19200aa3061605fba2a7fa310fca`.
  experts4bit-qlora is `main` at `6923073f25cc51602ef44c4044f8852e11f32cde`, with this file on top.
- **Host memory: at least 72 GiB,** the machine's or the container's own limit. Where lane TC1 loaded this model onto the card, the peak was 60.3 GiB at most, on hosts with 108 GiB or more.
- **The card's clock:** experts4bit-qlora's rule for timed steps (`bench/common/card_clock_timed.py`), at least 575 W and at least 2,700 MHz under load before the install, and the same floor inside each arm's own timed steps.
- **Text:** the 1,200 examples of experts4bit-qlora's lane tp4, joined. The run uses 188,416 of their 192,652 tokens, none twice.
- **Limits:** one started box, one run, **$2.50 in total**. Estimate: 36 minutes at 1 Gbit/s, 44 at 500 Mbit/s, the slowest link asked for. **A box has started once its install is done.** One that is refused or fails before that has
  read nothing, and may be replaced under the registered retry ids.

`trs_run.sh`, in this order. A step that fails ends the run, the fourth excepted:

1. **The host, the clock, the commit,** which has to hold exactly the registered `kernel/` and scripts. **The cap's tests** on the card, none skipped.
2. **The gate,** lane FTH's: one changed bit in the forward's output at another height ends the run as `BITS_CHANGED`.
3. **The stop rule:** if 64 rows take more than **0.92** of the time of 128 in the forward kernel alone at 4,096 tokens (FTH read 0.85), the run ends as `STOPPED_EARLY`.
4. **What makes a row new?** FTH's eight layers step on a new routing, again, once more after the allocator's cache was emptied, and a last time. One minute, reported only: no rule depends on it, and its failure ends nothing.
5. **The model stage with bf16 adapters,** lane BKA's: its loader, `enable_fast_train`, checkpointing, rank 16 on the experts. Then its clock and its bars. **If one failed or has no answer, fp32 could not mend it, and the run ends as
   `STOPPED_AFTER_BF16`.**
6. **The same with fp32,** then the reducer.

| adapters | tokens | rows both arms run | more rows, for the price only |
|---|---|---|---|
| bf16 | 4,096 | 12 | 0 |
| fp32 | 4,096 | 12 | 20 |
| bf16 | 2,048 | 12 | 0 |
| fp32 | 2,048 | 12 | 12 |

- **A row runs five times in a row:** the arm that leads, the first time the process ever meets that row; the same arm again; the other arm twice; the leader a last time. An extra row has only the first two runs.
- **The lead goes `ship`, `cap`, `cap`, `ship` along the rows.** Nothing empties the allocator's cache in between, as nothing does in training.
- **Before the timing,** two more rows run under `ship`, `ship` and `cap`, for the gradients. **After it,** AdamW's step is timed alone, reported only.

## Bars

**A bar on time is read on the repeats and on new rows,** in this way and no other:

1. **The price of a new row, one for each dtype and length:** a row's very first run less the mean of the same arm's repeats of it, as a trimmed mean over all rows, the extra ones included.
2. **One ratio for each of the 12 rows:** `cap`'s mean repeat over `ship`'s. For the reading on new rows, the price is added to both.
3. **The trimmed mean of the ratios,** over all 12 and over each half. A trimmed mean cuts a fifth of the values from each side, rounded down: of 32 rows 6, of 24 rows 4, of 12 rows 2, of 6 rows 1.
4. **The strict reading, on new rows once more, with each arm's own price:** the price from the rows that `cap` led is added to `cap`, the one from `ship`'s to `ship`.

| | reads | the bar |
|---|---|---|
| **C4** (primary) | `cap` over `ship`, 4,096 tokens | at most **0.985** |
| **C2** | `cap` over `ship`, 2,048 tokens | at most **1.00** |
| **X** | the loss is `ship`'s number on every row, and the gradient's cosine with `ship`'s is at least **0.999** on both check rows | all of it |
| **M** | the highest peak of each row over `ship`'s | at most **32 MiB** |

X and M are HELD or FALSIFIED. **In one dtype, C4 or C2 is**

- **HELD** if both readings and the strict one are at or under the bar;
- **HELD_ON_REPEATS** if both readings are and the strict one is not;
- **FALSIFIED** if both readings are over it.

**It is UNTESTED if**

- the two readings, all rows and both halves, do not all fall on one side;
- `ship` does not repeat itself within 0.995 to 1.005, its first repeat of a row over its last, by the same trimmed mean;
- **the arms pay different prices:** the price from the rows that `cap` led and the one from `ship`'s lie more than **0.01** (C4) or **0.04** (C2) of `ship`'s step on a new row apart;
- either arm's clock was below the floor or could not be read.

A length reads nothing, and X and M neither, if a run is missing, out of order, not a finite number, or did not take its arm's tiles in every call, or made a call of an unknown
kind. X is also UNTESTED if `ship` does not repeat its own loss and gradient, or if the six check runs are not all there, in order and sound.

**Which verdict wins:** each bar needs both dtypes. It reads the first of FALSIFIED, UNTESTED, HELD_ON_REPEATS and HELD that either of them says.

### How sure the bars are

`power.py` draws 20,000 runs of this design, resampling the rows, with BKA's noise (a step repeats to 0.03 %). What C4 reads, in % of the runs, if `cap` saves the same on a new row:

| true ratio on the repeats | a new row costs as on | true ratio on new rows | HELD or HELD_ON_REPEATS | HELD | a HELD is |
|---|---|---|---|---|---|
| 0.979, fp32's forecast | FTH's box | 0.981 | 99.7 | 88.6 | right |
| | DTH's box | 0.984 | 98.4 | 61.2 | right |
| 0.982 | FTH's box | 0.984 | 99.2 | 64.6 | right |
| | DTH's box | 0.986 | 0.0 | 0.0 | **wrong** |
| 0.984 | FTH's box | 0.986 | 0.5 | 0.3 | **wrong** |
| | DTH's box | 0.988 | 0.0 | 0.0 | **wrong** |

- **HELD is strict: at the forecast it comes in 89 % or 61 % of the runs,** and C2's in 100 % or 80 %. Nearly every other run says HELD_ON_REPEATS.
- With the true ratio on new rows on the bar, a run reads HELD in 15 %; at 0.0005 over it in 1 %, at 0.001 over in 0.0 %.
- What makes a row new does not matter, an emptied cache or only a first meeting: its first run is the one that pays. If a row were new to each arm, `ship` would not repeat itself, and nothing would be read.
- A true ratio of 0.986 or more on the repeats reads FALSIFIED in at least 98 %, and never HELD.

**The weak point: part of what `cap` saves may be lost on a new row.** The saving is the card's time. What a new row costs more is probably the host's, and while the card waits for the host, time saved on it is worth nothing. In lane TC1
such times did not add up: a change that saves host time took a step to 0.797 where the card waited, and to 1.031 where it did not. With fp32 adapters and a true 0.979 on the repeats:

| lost on a new row, of what `cap` saves | none | 10 % | 25 % | 50 % | all |
|---|---|---|---|---|---|
| true ratio on new rows (FTH's box, DTH's) | 0.9811, 0.9839 | 0.9830, 0.9855 | 0.9858, 0.9879 | 0.9905, 0.9919 | 1.0000, 1.0000 |
| HELD or HELD_ON_REPEATS, in % | 100, 98 | 99, 98 | 95, 94 | 57, 69 | 0, 5 |
| HELD, in % | 88, 61 | 74, 45 | 42, 22 | 5, 3 | 0, 0 |

- **So a HELD can still be wrong while the truth is close to the bar,** and rarely once half of the saving is lost. HELD_ON_REPEATS says nothing about new rows.
- The switch is read in one function, which picks the height of the forward's tiles, and the adapters' products never see it. That rules out one way for the arms to pay different prices, not this one.
- **Only this box's price of a new row is read.** A host on which new rows are dearer is not covered.

## What follows

| outcome | what it licenses |
|---|---|
| `BITS_CHANGED` | Nothing is proposed. The kernel's promise that the height does not change the output is corrected. |
| `STOPPED_EARLY` | Nothing, and no bar is FALSIFIED. The cap stays opt-in. A second box needs an amendment. |
| **C4, C2, X and M HELD** | **A pull request that proposes 64 rows as the default on the RTX 5090 only.** It quotes the strict reading for each dtype, and how often a HELD would be wrong. **It rests on real-step evidence at 2,048 and 4,096 tokens only.** 1,536 and 8,192 tokens rest on FTH's stand-in, and it may not present them as read in a real step. |
| **C4 or C2 HELD_ON_REPEATS,** all the rest HELD | One sentence: the cap makes a step faster on routings that the process has met before. No default. The next step is a small check of its own, a second load with the lead swapped, and needs an amendment. |
| C4 FALSIFIED | The cap stays an opt-in experiment. No further lane on it. |
| C4 HELD or HELD_ON_REPEATS, and C2 or M FALSIFIED | The same: no default. The results say where it costs. |
| X FALSIFIED | No proposal, whatever C4 reads, until the difference is explained. |
| Any of these UNTESTED | No proposal. |
| `STOPPED_AFTER_BF16` | What bf16 failed is FALSIFIED, as above. Everything else is UNTESTED. |
| No verdict (a refusal, a crash, the deadline) | Nothing. |

- **No outcome changes a default by itself, on this card or another.** By July 2026's sweep a B200, an H200 or an A100 would lose with the cap.
- **The results page puts all three readings of every bar, the price and each arm's own, in the same table as the verdict.** There is no second run without an amendment pushed before it.
- The run ends 0 with a verdict, the named ends included; 19 when a bar was left without an answer or the tests failed; and with a failure's own code otherwise.

## What it cannot show

- **Training quality.** The adapters never move. X says that one step gives the same loss and nearly the same gradient.
- **A step with its optimizer.** The ratio with one AdamW step for every one and every four rows is reported.
- **Other recipes:** adapters on the attention (a longer step, so a smaller share), offloaded experts, other models, ranks or cards, short rows, or more than 4,096 tokens.

**Rehearsed without a card:** every bar at its edge, every way the runner can end, and the whole model stage on a tiny random Qwen3-MoE with a stand-in for the frozen projection. **Not rehearsed:** CUDA, the real model, the real install and
the real clone.

## Limits and ids

- **At most $2.50 in total**, set-up and transfer included, over all ids below. The owner line on grouped-nf4-gemm#625 authorizes it.
- **Reading id `trs-5090-1`**, one started box at most. As above, a box has started once its install is done.
- **Retry ids `trs-5090-1-r1` to `-r8`** are only for a box that ended before that, refused or failed. An id names one box at most, and a launch that could
  pass what is left of the ceiling is refused.
- **After a started box there is no second run**, whatever it read, without an amendment pushed alone to `registration/trs` before it.
- The scripts that rent, guard and fetch are not in either repository.
