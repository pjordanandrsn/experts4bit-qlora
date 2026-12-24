# CC12: does Qwen3-30B-A3B train on a 12 GB desktop card with the plain command?

Work item: #2352. It is registered when this file is on `registration/cc12`, before any box runs.

The question is whether this command trains the model on a 12 GB desktop card, and how many seconds a step takes:

```bash
MODEL=Qwen/Qwen3-30B-A3B OFFLOAD_EXPERTS=1 LAYER_MAJOR=1 python -m experts4bit_qlora.train
```

This is a fit and speed reading. It scores nothing, says nothing about quality, and compares no other framework.

## What runs

Two boxes, each one card and one run id: first an RTX 3060 12 GB (`cc12-3060-*`), then, once that evidence reads whole, an RTX 5070
(`cc12-5070-*`). An RTX 4070 Super (`cc12-4070s-*`) was the first choice for the second card, but on 2026-12-24 none was to be had with
enough host memory. Kit: `cc12_run.sh` (order and exit codes), `cc12_box.py` (each process), `cc12_reduce.py` (the verdict), and
`cc12_recipes.py`, which holds every constant and the one table of arms.

Each arm is the package trainer's own `main()` in a fresh process, in this order:

| arm | settings beside `MODEL` and `OFFLOAD_EXPERTS=1` | rows | steps |
|---|---|---|---|
| `default` | `LAYER_MAJOR=1` | Alpaca, 2,000 | 2 warm-up, 32 timed, 8 worst |
| `long` | `LAYER_MAJOR=1 SEQ=1024 TOKEN_BUDGET=2048 GRAD_ACCUM=4 N_TRAIN=3000 E4B_CHUNKED_LM_LOSS=1` | tool calling, 3,000 | 2 warm-up, 32 timed, 5 worst |
| `long_auto` | as `long`, without `E4B_CHUNKED_LM_LOSS` | the same | 2 warm-up, 10 worst, 6 more |
| `stock` | `FAST_TRAIN=1`, for the ratio to `default` | Alpaca, 2,000 | 2 warm-up, 32 timed, 8 worst |

- Everything else is the trainer's default: rank 8, alpha 16, bf16 adapters on the experts and the attention, AdamW, `SEQ` 192,
  `TOKEN_BUDGET` 2048, `GRAD_ACCUM` 4. `DO_GEN=0` leaves out the sample texts. Two instruments are on, the trainer's step clock
  (`TR1_CENSUS=1`) and the offload copy counter (`E4B_OFFLOAD_STATS=1`). No allocator setting is made, because a reader would make none.
- Model: `Qwen/Qwen3-30B-A3B` at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`.
- Alpaca: `tatsu-lab/alpaca` at `dce01c9b08f87459cf36a430d809084718273017`. The trainer reads only Alpaca's three columns, so the
  tool-calling rows are staged in those columns: the 3,000 API-call training rows that lane SAPI froze (`bench/sapi/sapi_ids.json`, digest
  `4b5619af9ab60fe433d5105046df1e04c9818566e02daf05997a5ca63a31ab73`), request as instruction, functions as input, calls as output, and
  SAPI's 64 validation rows as the held-out set. They come from `Team-ACE/ToolACE` at `6bda777c88d21e5a204703c1ee45597a8fa4f734`. None is
  cut at 1,024 tokens. The prompt is the trainer's, not SAPI's.
- Software: this repository's package tree `c161040fff18edcb67432476d5b610216771c160` (`main`'s, newer than release 0.60.0),
  grouped-nf4-gemm 0.52.0 (`5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d`; PyPI's build record names that commit for the released wheel), torch
  2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2, datasets 5.2.0. `SAVE_EVERY` and `RESUME_FROM` stay off.
- The trainer gives `layer_major_step` only `input_ids`, `labels` and `attention_mask`, so its handling of `position_ids` is not in play.

## The worst steps

Rows have unequal lengths, so the peak of 32 steps does not bound a run. `cc12_box.py plan` makes every micro-batch of the whole run with
the trainer's own row stream: 1,000 steps for `default`, and for `long` 190, the first whole number of steps that covers its 3,000 rows (14
rows of the next pass fill the last one). The table is committed as `cc12_steps.json`, and the box makes it again before the checkpoint is
fetched. The steps to measure are those that rank first by:

1. most tokens in micro-batches whose loss keeps whole logits: under `auto`, those below 1,767 padded tokens;
2. the same, for each of the four places in the step;
3. most padded tokens; 4. largest micro-batch; 5. longest row; 6. most rows;
7. most answer tokens in a micro-batch whose loss is taken in chunks.

After the timed steps the same process moves the row stream to each of them in turn. That move is the only change to the trainer's path. If
the trainer halves its token budget there, the worst steps of the smaller budget follow. This finds the worst micro-batches by size, not by
routing: below 2,048 padded tokens the kernel gives every expert the room of the busiest one, so rows that crowd one expert take more. Each
step records the largest such ratio of padded to real rows.

## What is read

**Fit.** An arm FITS only if all of this holds. Otherwise it DOES_NOT_FIT, and the page says which one failed and the token budget it
settled at.

- It never ran out of memory. The trainer halves `TOKEN_BUDGET` and goes on, so a run that finishes is not yet a fit.
- The most memory PyTorch had allocated at any moment, loading, evaluations and worst steps included, is at most 11.0 GB (10⁹ bytes).

**Time** is judged apart and never changes the fit: WITHIN_8_H or OVER_8_H, for an arm that never backed off. The seconds a step are the
median of the 32 timed steps. The hours are
`set-up + steps × mean step × (mean padded tokens of the run ÷ of the timed steps, if above 1) + evaluations`,
with one evaluation before, one after and one every 50 steps. The run is those 1,000 steps for `default` and those 190 for `long`. Rows
trained in 8 hours are given beside it, because 1,000 default steps pass over the 2,000 Alpaca rows 35 times. Not in the sum: sample texts
(`DO_GEN=0` here) and saving the adapter at each new best, which a reader's run also does.

**Reported, with no bar:**

- Card memory: allocated while loading, in evaluations, in the timed and in the worst steps, each apart. Beside each arm's peak: reserved, and
  in use on the whole card, seen once a second and so "at least".
- For a desktop: that whole-card use plus 0.8 GB, against the card's size, yes or no. The 0.8 GB is an allowance, not a measurement.
- Host memory at its highest, the part of it the system cannot drop, and swap. The page names the host memory of the boxes. Whether 32 GB
  would do is then arithmetic from that part, not a test.
- Tokens a second without padding, and those of the answers, which alone carry the loss; the load; the ratio `stock` ÷ `default`.
- The card's clocks, power, temperature and slow-down reasons, in the samples `bench/common/card_clock_timed.py` takes for its rule. The
  rule's bar is left out: its floor was set for a server's RTX 5090, and a desktop card is slowed by its own limits in a reader's machine too.

## What each outcome allows

| outcome | what may be said, and what follows |
|---|---|
| an arm FITS | "its first 34 steps and its largest micro-batches stayed within 11.0 GB on this card" (`long_auto`: its first 2), with the peak and the upper bound below. Not that a full run fits: none was made |
| an arm DOES_NOT_FIT | "this recipe does not fit on this card as asked", with the budget it settled at, if any. Final for that card: never repeated |
| WITHIN_8_H, OVER_8_H | "a full run is worked out at N hours on this card", never "took" |
| an arm VOID or NOT_RUN | nothing about that arm |
| box READ: `default` and `long` both read | all of the above |
| box PART: one of the two read | that one stands, the other stays unread. Not repeated |
| `default` fits and `long` does not, or the other way | both are published, and a sentence names only the recipe that fits |
| the two cards disagree | both are published, and a sentence names only the card that fits |
| box VOID, refused after its start (exit 9 to 19), or never started | no reading: published as such. One repeat per card, as a new run id, inside the budget |

A reading of one card says nothing about another. That faster 12 GB cards also fit is an expectation, not a result.

**Upper bound.** The package's own memory estimate, with one more staged expert layer for the layer-major arms (`cc12_bound.py`), assumes
the most crowded routing and gives 11.61, 10.83 and 12.67 GB for the measured steps of `default`, `long` and `long_auto`, and 10.11 for
`stock`.

**Expected.** `default` fits, though its bound is over the bar: on an RTX 4090 (lane P146) its first 34 steps peaked at 10.13 GB. `long`
fits. `long_auto` does not: lane OFP's layer-major points, extended, give about 12.9 GB for its worst step. The seconds a step are not
predicted.

## Refused before anything is measured

Another card, less than 11.0 or more than 12.1 GiB of memory, more than 600 MiB already in use, a pinned host-to-card link under 5 GB/s,
under 40 GiB of host memory or 90 GB of disk, any trainer or allocator setting already in the environment, another install, other rows or
micro-batches.

## Limits

One box per card, one model, one seed, minutes of training per arm: fragmentation over a full run is not covered. The boxes are servers
without a screen. The command needs a release that holds this package tree. `tests/test_cc12_box.py` rehearses the kit on a CPU, where
memory, kernels and time are not real. Budget: at most $3 for all boxes, repeats included.
