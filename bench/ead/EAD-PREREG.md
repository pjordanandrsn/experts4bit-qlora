# EAD: is a 16x smaller expert adapter as good, on held-out loss?

Work item: issue #2242. This document is pushed alone, before the harness and before any measurement. The harness follows
on the same branch, and the box runs that branch's head. The change it measures is #2322: `E4B_EXPERT_ADAPTER`, off by
default.

Today every one of the 256 experts in a layer gets its own LoRA. EAD asks whether one LoRA shared by 16 experts, at the
same rank, trains to the same held-out loss. If there is time left it asks the same of LoRA-FA, which freezes A and trains
B (arXiv 2308.03303).

**It is a question about loss, not skill.** The designs are expected to differ by about 0.01 nats of loss or less, and no task
score we can afford would show that: 800 scored items give a paired standard error near 1.5 to 2 points (SAPI's
registration, #2320). So EAD cannot find a better adapter. It can only find that a cheaper one costs little or nothing in loss.

## What changed from the issue

The issue proposed three other arms: sharing at equal parameters (groups of 16 at rank 32), rank 8 against rank 2, and
shrinking rare experts' updates. They are dropped. Each looks for a small gain in loss, and a small gain in loss would
change nothing we ship.

## Model, stack and path

- `Qwen/Qwen3.6-35B-A3B` at `995ad96eacd98c81ed38be0c5b274b04031597b0`, config SHA-256
  `93a4693fa9d8392fbfccd4b3c9873f4bfdcb14fdede978b123d07d19675efe99`.
- e4b main `398b62bed9b8f26dc00672b09e94c5ce977a6ba4` with #2322 merged in: package tree
  `c2847d53f7a0786837421ace1c8e5841955f8578`, digest of its Python files
  `317652768014a35c1a70be4b1c49a627bb4dc7311d21eb25f4ed20c93ee05db8`.
  grouped-nf4-gemm 0.52.0 at `5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d`. torch 2.8.0+cu128, triton 3.4.0, transformers
  5.18.0, bitsandbytes 0.50.2, datasets 5.2.0. `PINS` in `ead_reduce.py` holds the same values; an empty or different one
  refuses the launch, and the reading is UNTESTED.
- One H100, all experts resident in NF4 with compressed absmax. The package trainer is run unchanged (`train.main()`,
  `FAST_TRAIN=1`), one process per run.
- Every run: 50 steps with 5 warmup, LR 2e-4, `SEQ` 192, `TOKEN_BUDGET` 2048, `GRAD_ACCUM` 4, `fanin_normal` A draws,
  attention adapters at rank 2.

## Designs

| name | expert adapters | trained parameters |
|---|---|---|
| own | one per expert, rank 2 (the shipped design) | 115,773,440 |
| small | one per group of 16 experts (ids 0 to 15, 16 to 31, ...), rank 2 | 7,639,040 |
| fixed | one per expert, rank 2, A frozen at its draw | 63,344,640 |
| none | none: the attention adapters alone (the control) | 430,080 |

Every count includes the 430,080 attention parameters. They sit in 10 of the 40 layers: every fourth layer has full
attention, and the 30 linear-attention layers get no adapter. So the control adapts little of the model. Within a replicate
the designs get the same attention draw, the same training rows in the same order and the same scoring rows.

**Step size.** A design's first update grows with its LoRA scale times its rank, so one fixed scale would favour some
designs. Each is read at its own best size out of scale x rank = 4, 16, 64. If 4 or 64 wins, one more is run (1 or 256). The
winner has the lowest mean loss on the 256 choice rows in replicate 1, and the earlier run wins a tie. For the control the
size is that of its attention adapters; the other designs keep those at 4, today's setting for rank 2. That can only help
the control, so it makes the test harder to pass.

## Rows

All from `tatsu-lab/alpaca`, encoded by the trainer (the prompt is masked). Rows are named by their place in the train
split.

| use | rows |
|---|---|
| training, replicates 1, 2, 3 (draw seeds 6, 7, 8) | `[:2000]`, `[4000:6000]`, `[6000:8000]` |
| checkpoint (steps 10, 20, 30, 40, 50; lowest wins) | `[2000:2064]`, 64 rows |
| choice of step size | the first 256 of `[2064:2600]` whose prompt is new (LIN50's test rows) |
| test | the first 1,024 of `[2600:4000]` whose prompt is in none of the rows above |

`KNOWN` in `ead_reduce.py` pins the digest of every list. The first training block, the checkpoint rows and the choice rows
are as in LIN50's receipt. The others were encoded beforehand on a CPU, with a tokenizer that reproduces those three. The
code keeps every training, checkpoint and choice prompt out of the test rows. It keeps out of the choice rows only the
prompts of the first training block and the checkpoint; the other two blocks were compared beforehand and share none. A step
size that did not beat an earlier one on the choice rows is never scored on the test rows.

## Rule

`ead_reduce.py` decides, and the driver asks the same function which run comes next. "Worse by" is a design's mean test
loss minus own's, on the same rows and replicate. Errors are paired over the 1,024 rows, after averaging the replicates.
The margin is **0.010 nats**, 1.3% of what training gained for own in LIN50 (1.718 to 0.962).

1. Run own, the control and small once at size 16, so that one that cannot run on the card shows early. Sweep own, then the
   control. If the control, less two standard errors, is not worse than own by more than **0.020**, stop: with no expert
   adapter nearly as good, "a smaller one is as good" would mean nothing. The control runs in replicate 1 only. That shows
   that this test can see the expert adapters. It does not measure how much they matter.
2. Sweep small. Then own and small in replicates 2 and 3. Stop at the first replicate where small is worse by more than
   0.010.
3. If small's three replicates lie more than **0.010** apart and it is worse in any of them, nothing is read: one odd run of
   own would make a pass easier. LIN50's three seeds gave rank 8 minus rank 2 as -0.0125, -0.0102 and -0.0088, a range of
   0.0037. These are the `fanin_normal` draws, as here; with the `normal` draw the range was 0.0104 (sd 0.0057).
   This has two costs. One odd run of up to about 0.010 still gets through, and moves the mean by about 0.003. And a design
   that is truly equal can read UNTESTED (see below).
4. small passes if it is no more than 0.010 worse in all three replicates and its mean plus two standard errors is below
   0.010.
5. If the time left covers it, the same for fixed (its own sweep, then replicates 2 and 3), against the same own and control.

| verdict | when | what may be said |
|---|---|---|
| AS_GOOD | rule 4 holds | "On Qwen3.6-35B-A3B, 50 steps on Alpaca at rank 2, a 16x smaller expert adapter had held-out loss no more than 0.010 nats worse than one per expert." For fixed: "45% fewer trained parameters". Loss only. |
| NOT_SHOWN | rule 2 or 4 fails, and the design had stopped improving with step size | "Not shown to be no more than 0.010 worse." The measured differences are given. The design stays opt-in. |
| CANNOT_TELL | rule 1 stops | "Expert adapters add too little here to compare them." Nothing about the designs. |
| UNTESTED | anything else | Nothing. |

UNTESTED covers a run that is missing, malformed or not finite anywhere, has the same loss for every row, or repeats another
run's adapter or losses; a crashed process, or one stopped after three times the slowest run so far (900 s at least); an
out-of-memory back-off; a path other than the fused one on all 40 modules; a commit, package, pin, setting, row digest or
parameter count that differs; own not improving its validation loss by 0.1 in every replicate; rule 3; own still improving
at size 1 or 256; the control still improving there and yet clearly worse; a design that failed rule 2 or 4 while still
improving there; no time left. The driver exits 0 only when small has one of the first three verdicts and no process failed.
It retries nothing.

**What the rule can see.** From LIN50 (256 rows): the paired error scales to about 0.002 at 1,024 rows, and the difference
varied by 0.0018 between seeds. Simulated with those, a design that is truly equal passes 99% of the time; one that is 0.005
worse, 63%; 0.008 worse, 18%; 0.010 worse, 4%; 0.012 worse, under 1%. The replicates here also differ in their training rows,
which LIN50 did not measure. If the difference varied by 0.004, an equal design would pass 80% of the time and read UNTESTED
by rule 3 15% of the time; at 0.0057, as with LIN50's `normal` draw, 55% and 30%. One 0.010 worse would pass 7% to
8% of the time in either case.

## Limits

- One model, one data set, 50 steps, one learning rate, loss on short instructions. Nothing about skill, longer training,
  serving speed or another grouping. No default changes on any verdict.
- Peak memory and adapter file size are recorded for each run and reported. They decide nothing.
- The groups are blocks of expert ids. The ShLoRA paper (arXiv 2612.29764) found that kind at least as good as the
  four others it tried; EAD does not test the choice.
- 13 runs answer the first question and 18 answer both, plus one for each design whose best size is at an end of the grid.
  The earliest answer is after 7. Before each run the driver sets aside the slowest run so far plus 15% (900 s before the
  first), and before fixed's first run the average run plus 15% for all it needs. If that does not fit before the deadline
  less 180 s, it stops and says so.
- Reading id `ead-h100-1`, one started box. Retry ids `ead-h100-1-r1` to `-r8` are only for a box that was created and did
  not start. The time limit and the spending limit are on the issue's owner line.
- The scripts that rent, guard, install and fetch are not in this repository.
