# CC12: does Qwen3-30B-A3B train on a 12 GB desktop card with the plain command?

Work item: #2352. It is registered when this file is on `registration/cc12`, before any box runs.

The question is whether `python -m experts4bit_qlora.train` with `OFFLOAD_EXPERTS=1 LAYER_MAJOR=1` fits on a 12 GB card with room to
spare, and how many seconds a step takes. This is a fit and speed reading. It scores nothing, says nothing about quality, and compares no
other framework.

## What runs

Two boxes, each one card and one run id: first an RTX 3060 12 GB (`cc12-3060-*`), then, once that evidence reads whole, an RTX 5070
(`cc12-5070-*`). An RTX 4070 Super (`cc12-4070s-*`) was the first choice for the second card, but on 2026-12-24 none was to be had with
enough host memory. Kit: `cc12_run.sh` (order and exit codes), `cc12_box.py` (each process), `cc12_reduce.py` (the verdict), and
`cc12_recipes.py`, which holds every constant and the one table of arms.

Each arm is the package trainer's own `main()` in a fresh process, in this order:

| arm | settings beside `OFFLOAD_EXPERTS=1` | rows | steps |
|---|---|---|---|
| `default` | `LAYER_MAJOR=1` | Alpaca, 2,000 | 2 warm-up, 32 timed, 8 worst |
| `long` | `LAYER_MAJOR=1 SEQ=1024 TOKEN_BUDGET=2048 GRAD_ACCUM=4 N_TRAIN=3000 E4B_CHUNKED_LM_LOSS=1` | tool calling, 3,000 | 2 warm-up, 32 timed, 4 worst |
| `long_auto` | as `long`, without `E4B_CHUNKED_LM_LOSS` | the same | 2 warm-up, 9 worst, 6 more |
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
- Software: this repository's package tree `c161040fff18edcb67432476d5b610216771c160` (`main`'s), grouped-nf4-gemm 0.52.0
  (`5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d`, what pip installs), torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2, datasets
  5.2.0. `SAVE_EVERY` and `RESUME_FROM` stay off.
- The trainer gives `layer_major_step` only `input_ids`, `labels` and `attention_mask`, so its handling of `position_ids` is not in play.

## The worst steps

Rows have unequal lengths, so the peak of 32 steps does not bound a run. `cc12_box.py plan` makes every micro-batch of the whole run with
the trainer's own row stream: 1,000 steps for `default`, and for `long` 190, the first whole number of steps that covers its 3,000 rows (14
rows of the next pass fill the last one). The table is committed as `cc12_steps.json`, and the box makes it again before the checkpoint is
fetched. The steps to measure are those that rank first by:

1. most tokens in micro-batches whose loss keeps whole logits: under `auto`, those below 1,767 padded tokens;
2. the same, for each of the four places in the step;
3. most padded tokens; 4. largest micro-batch; 5. longest row; 6. most rows.

After the timed steps the same process moves the row stream to each of them in turn. That move is the only change to the trainer's path. If
the trainer halves its token budget there, the worst steps of the smaller budget follow. This finds the worst micro-batches by size, not by
routing: below 2,048 padded tokens the kernel gives every expert the room of the busiest one, so rows that crowd one expert take more. Each
step records the largest such ratio of padded to real rows.

## What is read

**Fit.** An arm FITS only if all of this holds. Otherwise it DOES_NOT_FIT, and the page says which one failed and the token budget it
settled at.

- It never ran out of memory. The trainer halves `TOKEN_BUDGET` and goes on, so a run that finishes is not yet a fit.
- The most memory PyTorch had allocated at any moment, loading, evaluations and worst steps included, is at most 11.0 GB (10⁹ bytes).

**Time.** For an arm that never backed off: median seconds a step over the 32 timed steps, and this sum against 8 hours:
`set-up + steps × mean step × (mean padded tokens of the run ÷ of the timed steps, if above 1) + evaluations`, with one evaluation before,
one after and one every 50 steps. The run is those 1,000 steps for `default` and those 190 for `long`. Rows trained in 8 hours are
given beside it, because 1,000 default steps pass over the 2,000 Alpaca rows 35 times.

**Reported, with no bar:**

- Card memory: allocated while loading, in evaluations, in the timed and in the worst steps, each apart; reserved, requested, and in use on
  the whole card.
- Host memory at its highest, the part of it the system cannot drop, and swap. The page names the host memory of the boxes. Whether 32 GB
  would do is then arithmetic from that part, not a test.
- Tokens a second without padding, and those of the answers, which alone carry the loss; the load; the ratio `stock` ÷ `default`.
- The card's clocks, power, temperature and slow-down reasons, in the samples `bench/common/card_clock_timed.py` takes for its rule. The
  rule's bar is left out: its floor was set for a server's RTX 5090, and a desktop card is slowed by its own limits in a reader's machine too.

An arm's step times are never read after it backed off.

| verdict of an arm | what it allows |
|---|---|
| FITS | "this recipe trained on this card within 11.0 GB", with the peak, the seconds a step and the rows |
| DOES_NOT_FIT | "this recipe does not fit on this card as asked", with the budget it settled at, if any |
| VOID | nothing: the evidence does not show the registered run |
| NOT_RUN | nothing: no time was left |

A box counts as read when `default` and `long` are. A reading of one card says nothing about another. That faster 12 GB cards also fit is
an expectation, not a result. A repeat after VOID, or after a box that did not start, is a new run under this registration, and both are reported.

**Expected.** `default` fits: on an RTX 4090 (lane P146) its first 34 steps peaked at 10.13 GB. `long` fits. `long_auto` does not: lane
OFP's layer-major points, extended, give about 12.9 GB for its worst step. An upper bound worked out from the recipes before any box ran,
which assumes the most crowded routing, gives 11.6, 10.8 and 12.7 GB for the three, so `default` may miss the bar. The seconds a step are
not predicted.

## Refused before anything is measured

Another card, less than 11.0 or more than 12.1 GiB of memory, more than 600 MiB already in use, a pinned host-to-card link under 5 GB/s, under
40 GiB of host memory or 90 GB of disk, any trainer setting already in the environment, another install, other rows or micro-batches.

## Limits

One box per card, one model, one seed, minutes of training per arm. The boxes are servers without a screen: a desktop session takes some of
a reader's 12 GB. `tests/test_cc12_box.py` rehearses the kit on a CPU, where memory, kernels and time are not real. Budget: at most $3 for
all boxes, repeats included.
