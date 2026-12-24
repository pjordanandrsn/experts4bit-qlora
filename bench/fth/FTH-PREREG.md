# FTH: is a training step faster on an RTX 5090 when no forward tile is taller than 64 rows? (grouped-nf4-gemm#621)

**Status: REGISTERED before any data.** Lane FTH, work item grouped-nf4-gemm#621. The kit is that repository's `bench/fwd-tiles/` at
`781d686090191b2d27d2cb65744344c838c4f311`, and its `PREREG-fth.md` is the draft of this text. This copy, on experts4bit-qlora's protected branch
`registration/fth`, is the registration; the results go to that repository. File names below are that repository's.
**This text differs from the draft** in what an independent review asked for: the tests' own bit check, the crash rule, the note in the 8,192 row, the chance at a true value on
a bar, and what a HELD at 4,096 tokens licenses and does not say. Where the two differ, this one counts.

## The question

The fused forward cuts each expert's rows into tiles of 16, 32, 64 or 128 rows and takes the height with the lowest total of *tiles x (96 + rows)*. The **96** was timed
on an RTX A2000. It says that a 128-row tile costs 1.4 times a 64-row one, so from about 1,280 tokens up (top-8 of 128 experts) every call takes 128 rows.

July 2026's sweep ([receipts](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/781d686090191b2d27d2cb65744344c838c4f311/bench/phase2/arch/sweep_20260715)) says that this depends on the card. Cost of a 128-row tile over a 64-row one, at the config the forward uses today:

| card | 128 rows over 64, eight cells (today's rule: 1.4) | a cap at 64 rows |
|---|---|---|
| **RTX 5090** | **1.90 to 2.14** | should help: about twice the price for at most half the tiles |
| L40, RTX 2000 Ada, RTX 4000 Ada, RTX PRO 4500, A4000, A4500, L4 | 1.33 to 2.03 | might, card by card; not asked here |
| A100 | 1.19 to 1.46 | would make the forward slower |
| **B200, H200** | **1.07 to 1.35** | would make the forward slower |

**So this can never become a general default.** The lane asks about one card class.

**The lever:** `GNF4_PREFILL_TILE_MAX=64`, off by default (128). The rule stays as it is and only loses its tallest choice. Another constant instead of 96 cannot do this: to take 64 rows in every
call at 8,192 tokens it would have to be at most about 4.5, and then every call at 512 tokens would drop to 32 or 16 rows, which nobody has timed.

**Only the forward's height is asked.** Lane DTH's rule for the input gradient runs beside it because it costs nothing more, and is reported only. DTH's plan allowed no second run
with other heights. **Whatever this box reads, it neither revives nor licenses the backward rule.**

## What we expect

`forecast.py` ([receipt](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/781d686090191b2d27d2cb65744344c838c4f311/bench/fwd-tiles/receipts/forecast.json)), fixed before any data:

| tokens | tiles a layer, 128 to 64 rows | forward kernel, 64 over 128 | step, bf16 | step, fp32 |
|---|---|---|---|---|
| 1,536 | 151 to 259 | 0.85 | 0.948 | 0.958 |
| 2,048 | 177 to 323 | 0.90 | 0.967 | 0.974 |
| 4,096 | 324 to 575 | 0.88 | 0.958 | 0.967 |
| 8,192 | 575 to 1087 | 0.93 | 0.978 | 0.983 |

- **The weak number** is the 5090's price per tile. It comes from an older kernel and from groups that were all 128 rows. The gate times the forward alone, which tests that column.
- The step's columns take the forward's time from a profiled training step and the stack's from lanes DTH and GRT. 1,536 and 8,192 tokens lie on a
  straight line through DTH's 2,048 and GRT's 4,096, which were two boxes.

**In a real step** the cap could save, by the same prices and experts4bit-qlora's profiled 5090 runs:

| recipe | forward launches at 128 rows | saved, of wall time |
|---|---|---|
| packed, 1 x 4,096 tokens | all | **2.7 to 3.5 %** |
| short rows, 2 a micro-batch (two boxes) | 9 to 10 % | 0.8 to 1.6 % |
| layer-major with offloaded experts, 4 micro-batches pooled | 30 % | 0.6 to 0.7 % |
| the same, 1 micro-batch | 0.1 % | nothing |

## Run

- **Box:** one RTX 5090, image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel` (torch 2.8.0+cu128), triton 3.4.0. No model, no data, no token.
- **Commit:** grouped-nf4-gemm `781d686090191b2d27d2cb65744344c838c4f311`. The runner stops before the install unless the clone holds exactly the registered `kernel/`, `fwd_ab.py`, `tiles_ab.py`,
  `layer_ab.py` and runner.
- **Limits:** one box, one run, **$1 in total**. Every stage has a time limit, 15 minutes at most, and none runs past the driver's deadline.

`fth_run.sh`, in this order:

1. **The tests** of both rules on the card. One failure or skip ends the run.
   The tests also compare 64 and 32 rows with 128 on a small case. A difference there ends the run 19 and is reported as a changed bit; nothing else is read.
2. **The gate** (`fwd_ab.py gate`): the forward alone at the four lengths and at 1,024 and 512 tokens, three routings each, both projections. The output with 64 rows must equal the
   output with 128 **bit for bit**. 128 rows have to repeat themselves first, and each call gets memory full of NaN, so that a row left out shows. 32 rows are compared and timed, and decide
   nothing. **Expected: no change.** Compiled for sm_120, the kernel multiplies with one instruction at all three heights ([receipt](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/781d686090191b2d27d2cb65744344c838c4f311/bench/fwd-tiles/receipts/compiled.json)).
3. **The A/B** (`fwd_ab.py run`) at 4,096, 2,048, 1,536 and 8,192 tokens, only if the gate HELD.
4. **The reducer.**

**The stack** is lanes GRT's and DTH's: eight fused MoE layers at Qwen3-30B-A3B's shape under the re-entrant checkpoint, random frozen weights, rank-16 adapters, made-up Zipf routing. Each arm
is a whole step, forward and backward:

| arm | forward | input gradient |
|---|---|---|
| `reuse` | as shipped: 128 rows in every call here | as shipped: 32 rows |
| **`cap`** | **at most 64 rows** | as shipped |
| `dgrad`, reported | as shipped | lane DTH's rule: 64 rows |
| `both`, reported | at most 64 rows | lane DTH's rule |

- **Timed:** 24 blocks for each adapter dtype and length. A block runs the four arms and then the same four backwards. Over four blocks every arm takes every place once and follows every
  other arm once.
- **One routing a block.** Before its eight timed steps, each arm runs once on it uncounted.
- **Paired, not timed:** six more routings, each once under every arm. Gradients, loss and peak are compared there. `reuse` runs twice in a row there, which shows what a routing costs the
  first time.
- **One limit is raised, in every arm:** at 8,192 tokens 40 % of the adapter-delta calls (399 of 992) would pass the shipped 2 GiB limit and take the per-expert loop. With 4 GiB they stay
  in buckets. The largest call at the other lengths is 1.6 GiB.

## Bars

`cap` over `reuse`: the time of an arm's two steps in a block, the median of the 24 blocks. Each bar needs **both** adapter dtypes.

| | HELD | otherwise |
|---|---|---|
| **Gate** | every bit equal | FALSIFIED: no A/B, and nothing else is read |
| **4,096 tokens** (primary) | at most **0.98** | FALSIFIED |
| **1,536 tokens** | at most **1.00** | FALSIFIED |
| **2,048 tokens** | at most **1.00** | FALSIFIED |
| **8,192 tokens**, read with the raised limit | at most **1.00** | FALSIFIED |

- **The bars say what would be worth proposing, not what we expect.** 4,096 tokens is the packed recipe's length and has to pay for the change: 0.98 here is about 1.6 % of that recipe's
  wall time. At the other lengths the cap only has to do no harm, so that one number covers a range.
- **Each bar also needs** a peak at most 32 MiB higher on every paired routing, and the same answer: every adapter tensor's gradient within 3 % and the loss within 1 % of `reuse`'s, as in lanes
  GRT and DTH. A wrong answer is FALSIFIED.
- **UNTESTED if the answer does not repeat.** The ratio is also read from the first pass of the blocks, the second pass, the first 12 blocks and the last 12. All five readings have to fall on the
  same side of the bar. One dtype that clearly fails is enough for FALSIFIED.
- **A length that is not whole reads nothing:** steps missing or out of order, a routing shared otherwise, a number that is not finite, or an arm that did not run the heights, reads and
  delta path of its table row in every call. **If the A/B crashes at a length**, that length and those after it are UNTESTED, and the ones before it stand.
  A crash is reported with any finished cell, the last block it printed, and its arm where the log shows it: the runner does not print the arm. If `cap` caused the crash, or the arm is not
  known, no proposal is made until it is explained.

### How sure the bars are

`power.py` ([receipt](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/781d686090191b2d27d2cb65744344c838c4f311/bench/fwd-tiles/receipts/power.json)) draws 20,000 runs from the noise of **both** 5090 boxes that ran this stack: lane GRT's at 512 and 4,096 tokens, lane DTH's at 512, 1,024 and
2,048. Chance that a bar ends as it should:

| noise of | stands for | true 0.97 reads HELD at 0.98 | true 0.99 reads FALSIFIED at 0.98 | true 0.98 reads HELD at 1.00 | true 1.01 reads FALSIFIED at 1.00 |
|---|---|---|---|---|---|
| GRT, 4,096 | 4,096 and 8,192 | > 99.9 % | > 99.9 % | > 99.9 % | > 99.9 % |
| the same, twice as loud | 8,192, never timed | > 99.9 % | > 99.9 % | > 99.9 % | > 99.9 % |
| DTH, 2,048 | 2,048 | > 99.9 % | > 99.9 % | > 99.9 % | > 99.9 % |
| DTH, 1,024 | 1,536 | 98.5 % | > 99.9 % | > 99.9 % | > 99.9 % |
| the same, twice as loud |  | 80.3 % | 98.8 % | 98.5 % | 98.8 % |
| DTH, 512, the loudest |  | 92.6 % | 99.9 % | > 99.9 % | > 99.9 % |
| the same, twice as loud | the worst case | 44.6 % | 89.8 % | 91.7 % | 88.7 % |

- **What is left over is nearly all UNTESTED, not a wrong answer:** at the measured noise no case of the receipt gives a wrong one in more than 0.7 % of runs, at twice the noise 6.3 %.
- **A true ratio exactly on a bar** reads HELD in 1.2 to 2.0 % of runs, FALSIFIED in 26 to 36 % and UNTESTED in 62 to 73 %, at the measured noise and at twice it. (`power.py`'s simulation with that
  true value, 20,000 runs a case. The receipt does not hold these cases.)
- **Why the repeat rule is new.** Lane DTH asked every arm to repeat *itself* within 1 %. Its steps at 512 tokens and, with bf16 adapters, at 1,024 got 1.3 to 2.2 % slower through a block. In a
  mirrored order most of that cancels in the ratio, but the old rule would leave such a run without an answer in 10 and 74 % of cases. Here the answer has to repeat, not the arm.
- **Not in the simulation:** what a new routing costs, which spoiled lane DTH's 4,096 bar. Here no timed step pays it.

## What follows

| outcome | what it licenses |
|---|---|
| Gate FALSIFIED | Nothing is proposed. The kernel's promise that the height does not change the output is corrected. |
| **4,096 HELD** | A proposal to cap the forward at 64 rows **on the RTX 5090**, at this layer shape (128 experts, top-8, 2,048 x 768, rank 16), for calls from the shortest to the longest length that HELD without a gap around 4,096, in routed rows (tokens x 8). It is a constant measured on this card class, in place of the A2000's 96. Then, and only then, a separate proposal for an A/B on a real training step. **The results and any proposal give `cap_with_a_new_routing` for both dtypes at every length beside the bar's ratio, and say that its cost was measured on `reuse` only. If it is above 0.98 at 4,096 for either dtype, the outcome is written as HELD on a shared routing only, and no gain for a training step is claimed.** |
| 4,096 FALSIFIED | The switch stays off or is removed. No second run with another cap. |
| 4,096 UNTESTED | Nothing. |

**No outcome changes a default, on this card or another.** B200 and H200 are expected to lose, and no other card is read here. A changed bit that the gate finds is a result, and the run ends 0. One that the tests find ends it 19. A bar without an
answer ends it 19, after the rest has run. A crash or a gate without a sound reference ends it with 29. There is no second run without an amendment pushed before it.

## What it cannot show

- **A real step's gain.** The stack has no attention, router, norms or optimizer, so its ratio flatters the cap. The table above says what is left.
- **The cost of unseen shapes. A shared routing hides it, and that favours `cap`:** the saving is the same, but it is divided by a shorter step. In training every step has a new
  routing. On lane DTH's box that made an fp32 step at 4,096 tokens take 499 ms, and the 10 ms we expect to save would be 0.980 of that, not 0.967: **right at the bar.** The run measures the cost
  on its own box, and the results will give the ratio with it in both arms. The real-step table above already contains it.
- **8,192 tokens as shipped.** There the per-expert loop would run in 40 % of the delta calls, and the cap's saving would be a smaller share of a longer step.
- **Real routing.** This one is made up. On the real router's group sizes the prices put the forward at 0.87 to 0.88 at 4,096 tokens, the same as here.
- **What the two reported arms cost each other.** In `both` the backward finds the forward's 64-row tile table; in `dgrad` it has to build one.
- **Calls of other sizes that take 128 rows**, such as short batches with one very hot expert. The proposal would not cover them.

## Rehearsed without a card

- `test_fth.py`: every bar at and past its edge, each gap in the lengths, each way a cell or a file can be damaged, both measurements on a small stack with stand-ins for the compiled kernels (as they are, and with a
  fault in the 64-row tiles), the heights and paths of every routing the run will draw, and the three receipts above.
- `test_fth_run.py`: `fth_run.sh` with stand-ins for every command it calls.
- `fwd_ab.py --smoke`: both stages with the real kernels through Triton's interpreter. There the height does move the last bits: the CPU's matrix routine rounds by block shape.
- **Not rehearsed:** anything that needs CUDA, the full shape, the real install and the real clone.

## Limits and ids

- **At most $1 in total**, set-up and transfer included, over all ids below. The owner line on grouped-nf4-gemm#621 authorizes it.
- **Reading id `fth-5090-1`**, one started box at most. A box has started once the driver has read the runner's first file, its nonce.
- **Retry ids `fth-5090-1-r1` to `-r8`** are only for a box that was created and did not start. An id names one box at most, and a launch that
  could pass what is left of the ceiling is refused.
- **Once a box has started there is no second run**, whatever it read, without an amendment pushed alone to `registration/fth` before it.
- The scripts that rent, guard and fetch are not in either repository.
