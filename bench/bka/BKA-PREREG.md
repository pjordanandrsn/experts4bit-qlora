# BKA: does bucket-aware admission make skewed training steps faster without raising the peak? (grouped-nf4-gemm#609)

**Status: REGISTERED before any data.** Lane BKA, one feature with
[grouped-nf4-gemm#610](https://github.com/pjordanandrsn/grouped-nf4-gemm/pull/610). The kit is that repository's
`bench/bucket-admission/` at `924cc0d2f367bc6c2969f244f6d85c461106af9e`. This copy, on experts4bit-qlora's protected branch
`registration/bka`, is the registration; the results go to that pull request. At most one box is started, for at most $3.

## Question

`NF4_QLORA_BUCKET_ADMISSION=1` sends a delta call that the byte limit refuses as a single padded block to the bucketed delta instead of
the per-expert loop, when the buckets fit. Existing receipts say such a call costs about 33 ms more on the loop, about 4 % of a packed
step (grouped-nf4-gemm#609). That is a regression, not an A/B. This is the A/B.

## Run

- **Box:** one RTX 5090, image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel` (torch 2.8.0+cu128, and it has git).
- **Model:** Qwen3-30B-A3B at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, experts resident, `enable_fast_train(dgrad=True)`, gradient
  checkpointing.
- **Adapters:** rank 16, alpha 16, on the experts only. TC1 also trained attention adapters, so its step is not this step.
- **Data:** alpaca `train[:400]`, the slice experts4bit-qlora's lanes P140 and RPA used (`data.json`, sha256
  `68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`), as one token stream with an end-of-text between examples: 38,910
  tokens with this model's tokenizer, of which the first 32,768 are used.
- **Pins:** experts4bit-qlora `99e470bf7cbd5f3462516efa9c3db7183d432d5b`, transformers 5.18.0, bitsandbytes 0.50.2. grouped-nf4-gemm
  `924cc0d2f367bc6c2969f244f6d85c461106af9e`. Every other switch is at its default.

`bka_run.sh` runs the cheap stages first:

1. **Tests on the card:** `test_bucket_admission.py` must pass, or the run stops. The older delta suites run beside it and are reported.
2. **Replay, no model:** one projection's forward, recompute and backward on made-up occupancies whose single block is over the limit,
   flag off and on, bf16 and fp32 adapters.
3. **Model, one load per adapter dtype:** eight rows of 4,096 tokens. Each row runs as 1 x 4,096 (`packed`) and as 32 x 128 (`short`),
   four times side by side (off on on off, then on off off on), in two rounds: 64 presentations for each dtype and shape. Before that,
   every row runs once with each arm, uncounted. No optimizer step, so every presentation of a row starts from the same weights.
   Gradients stay allocated throughout, as in an accumulating step. The optimizer's state is not there.

## Stop rule

After stage 2: stop, and fetch no checkpoint, if the median saving is under **10 ms per counted call** with **either** adapter dtype. T needs
both, so one is enough to settle it. At TC1's 11 loop calls a step, 10 ms is about 1.1 % of the step. A replayed call that does not take
the path it was meant to is a failed run, not a stop.

## Bars

| | reads | HELD | otherwise |
|---|---|---|---|
| T, step time | `packed`, each dtype: time on over time off, all presentations | at most **0.985** with both dtypes | FALSIFIED. UNTESTED if the off self-pair leaves [0.99, 1.01] or fewer than 10 calls were admitted |
| M, peak | every dtype, shape and row: the row's highest allocated peak, on against off | on is at most **32 MiB** above off in every row | FALSIFIED |
| G, gradients | every dtype and shape, the first two rows that admitted a call in the uncounted pass: cosine against the row's first presentation | at least **0.999** everywhere | FALSIFIED. UNTESTED if there are not two such rows with three finite cosines each |

- **The off self-pair** is each row's earlier off presentation against its later one: the sum of the earlier times over the sum of the
  later times, over all rows and rounds of one dtype. It is 1 when nothing drifts.
- **T, M and G HELD:** a pull request may turn admission on by default.
- **Anything else:** it stays opt-in, and the result is written up as it is. A failure with one adapter dtype is not a licence for the
  other.

**A cell that is not whole reads nothing.** T, M and G are all UNTESTED if, for any dtype and shape:

- the file is missing, or the 64 presentations are not exactly the registered rows, rounds and order;
- a time, a loss or a peak is not a finite number;
- an off presentation's loop calls differ from its refused calls, or it admitted one;
- an on presentation's loop calls differ from its refused calls less its admitted ones;
- a row's presentations made different numbers of delta calls; or
- no call was admitted.

A crash in any stage ends the run with a non-zero code and no success marker. What it left behind reads UNTESTED. There is no second run
without an amendment pushed before it.

`short` is reported beside T: it is the shape with the larger fraction of loop calls (4.4 % in experts4bit-qlora's lane TPEAK), whose
time share nobody has read.

Also reported, with no bar: `ExpertsMxfp4LoRA._lora_rows` against the bucketed delta at GPT-OSS-20B's widths, time and peak for one call
(grouped-nf4-gemm#598, arm 2).

## What it cannot show

- Held-out loss or training quality. The two paths differ by rounding only, and G is a gross check.
- Another card, model, rank or batch shape, or a run with attention adapters.
- The peak with an optimizer's state live. Both arms would carry the same state.

## Rehearsed on a CPU

- `test_bka.py` (in CI): the replay stage at a small size takes the paths it means to; the stop rule; the bars at and past each edge; and
  each way a cell can fail to be whole.
- `bka_rehearse.py`: the model stage and the reducer on a tiny random Qwen3-MoE through experts4bit-qlora's loader and
  `enable_fast_train`, with the real delta and a stand-in for the frozen projection. What it wrote passes the whole-cell checks above, and
  the reducer refuses it as a reading because it is marked as a rehearsal.
- `test_bka_run.py` (in CI): `bka_run.sh` with stand-ins for every command it calls. Each failure ends the run at once, with its own
  code and no success marker, and the stop rule fetches nothing.
- **Not rehearsed:** anything that needs CUDA, the real install and the real fetch.
