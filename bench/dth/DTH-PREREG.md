# DTH: is a training step faster when the frozen input gradient's tile height follows the group sizes? (grouped-nf4-gemm#596)

**Status: REGISTERED before any data.** Lane DTH, work item grouped-nf4-gemm#619. The kit is that repository's `bench/dgrad-tiles/` at
`541aba09073c6d240064457fde3959858ec52e73`, and its `PREREG-dth.md` is the draft of this text. This copy, on experts4bit-qlora's protected branch
`registration/dth`, is the registration; the results go to that repository. File names below are that repository's.

## Why

Lane GRT ([results](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/541aba09073c6d240064457fde3959858ec52e73/bench/device-routes/RESULTS-grt.md)) read grouped-nf4-gemm#613's prototype at **0.92** of a step's time at 4,096 tokens. The host read it was built
to remove is worth 0.1 to 0.2 %. The prototype differs from the shipped code in two more ways: its input gradient runs in tiles of **64** rows where the
shipped one always takes **32**, and its adapter delta is padded in tiles, not in buckets. Neither needs device routes. This lane reads each by itself.

## The rule under test

`GNF4_DGRAD_TILE_RULE=cost` (off by default): for each call, tiles of 32 or of 64 rows, whichever cost less in total. The cost of a tile is the number
of instructions its warps issue, counted in the compiled kernel by `tile_cost.py`: triton **3.4.0**, target sm_120 (the 5090's), `gate_up` of
Qwen3-30B-A3B, no GPU. Raw counts: [`receipts/tile-cost.json`](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/541aba09073c6d240064457fde3959858ec52e73/bench/dgrad-tiles/receipts/tile-cost.json).

| tile rows | cheapest that keeps every register on the chip | warps | issued per tile | against 32 rows |
|---|---|---|---|---|
| 32 | 64 x 64 weights a step (the shipped default) | 2 | 36,374 | 1 |
| **64** | 64 x 64 | 2 | 49,646 | 1.36, for up to twice the rows |
| 128 | 32 x 64 | 4 | 103,616 | 2.85 |

- **Why 128 is not in the rule:** a 128-row tile can at most halve the number of tiles, and it costs 2.09 times a 64-row one. The cheaper-looking 128-row
  configs run out of registers: at the default's other settings the kernel spills (61 loads and stores).
- **The same ratio elsewhere:** 32 against 64 rows is 0.733 here, and within 3 % of that for `down` and on sm_86 and sm_90.
- **Not the A2000's number.** The forward's rule prices a tile at its rows plus **96**, a figure timed on an RTX A2000. That is an assumption on every other
  card. This rule does not use it.

**On this lane's routing the rule picks** 64 rows in every call at 4,096, 2,048 and 1,024 tokens, for a median of 0.72 to 0.77 of the shipped cost (0.71 to 0.80 in single calls). At 512 tokens the two
heights cost about the same, and it keeps 32 in 95 % of calls. That is where the choice flips.

### The risk

**Issued instructions are not time.** The count gives a memory load the weight of an addition, and knows nothing about caches, stalls or how many tiles run
at once. So the count only picks the arms, and the timing decides.

One check of the count exists, on another card. Lane TC1 timed eight configs of this kernel on an H100 over 128 recorded calls
([timings](https://github.com/pjordanandrsn/experts4bit-qlora/blob/023e6f337578128bd868fc8e513c4ad6faf8146b/bench/h2h-2026-10-02/tc1c/receipts/tc1c-h100-8/FUSEDSWEEP.json),
[calls](https://github.com/pjordanandrsn/experts4bit-qlora/blob/69e79623cbe5bd04c5b64185a60d769f7903a56a/bench/tc1/routecalls-qwen3.json)). `tile_cost.py check` sets
the counts for that card beside them:

| rows, weights a step, warps | counted | timed |
|---|---|---|
| 32, 64 x 64, 2 (default) | 1 | 1 |
| 64, 128 x 64, 4 | **0.83** | **0.86** |
| 32, 128 x 64, 4 | 1.23 | 1.05 |
| 64, 64 x 64, 4 | 1.28 | 1.43 |
| 128, 64 x 64, 4 | 1.39 | 1.34 |
| 128, 128 x 64, 8 | 1.55 | 1.47 |
| 64, 64 x 64, 8 | 1.85 | 1.46 |
| 64, 64 x 32, 4 | 1.85 | 1.44 |

It finds the one faster config and puts every slower one above 1. **A single prediction misses by up to 28 %.** The rule's own 64-row config was not timed there.

## Run

- **Box:** one RTX 5090, image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel` (torch 2.8.0+cu128). No model, no data, no checkpoint, no token.
- **Commit:** grouped-nf4-gemm `541aba09073c6d240064457fde3959858ec52e73`. The runner is staged from it and everything else runs from a clone of it.
- **Pins:** triton 3.4.0.
- **Limits:** one box, one run, **$1 in total**. Every stage has its own time limit, 15 minutes at most, and none runs past the driver's deadline. The runner
  stops before the install unless the clone holds exactly the registered `kernel/` directory, `tiles_ab.py`, `layer_ab.py` and runner.

`dth_run.sh` runs, in this order:

1. **The rule's tests and the prototype's** (`test_dgrad_tile_rule.py`, `test_device_routes.py`). One failure or skip ends the run.
2. **The gate: does a tile height change a bit of the gradient?**
3. **The A/B** at 4,096, 2,048, 1,024 and 512 tokens, only if the gate HELD.
4. **The reducer.**

### The gate (`tiles_ab.py gate`)

The kernel alone, at all four lengths, on three routings each and both projections. The output with 64 rows and 2 warps, and with 128 rows and 2 or 8 warps, must
equal the default's **bit for bit**. 128 rows are not in the rule. They are gated because `dgrad_4bit_grouped` promises that the output does not depend on the
height, and the prototype's table allows them. Three configs at 4 warps are compared and timed, and decide nothing.

On an H100, 64 or more rows at 4 or more warps did change bits (5e-5 relative, TC1). There Triton multiplies another way at those settings. The compiled sm_120 code
uses one multiply instruction in every config, so the expected answer is no change.

### The A/B (`tiles_ab.py run`)

Lane GRT's stack ([its plan](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/541aba09073c6d240064457fde3959858ec52e73/bench/device-routes/PREREG-grt.md)): eight fused MoE layers at Qwen3-30B-A3B's shape under the re-entrant checkpoint, random frozen weights,
rank-16 adapters, made-up Zipf routing. No per-expert loop. The arms, each a whole step with one read of the counts a layer:

| arm | input gradient | adapter delta |
|---|---|---|
| `reuse` | tiles of 32 (today, with route-plan reuse) | padded, in buckets from 16,384 routed rows |
| `reuse_dgrad` | **the rule** | the same |
| `reuse_tiles` | tiles of 32 | in tiles of 64, made from the host's sizes |
| `reuse_both` | the rule | in tiles of 64 |
| `device_read` | the prototype, plus a read it does not need | the prototype's |

- **Timed:** 20 blocks for each adapter dtype and length. A block runs the five arms and then the same five backwards. Over the 20 blocks every arm takes every place, and
  follows every other arm, equally often.
- **Routing of the timed steps.** At 4,096 tokens every step draws a new one, as in training. At 2,048, 1,024 and 512 tokens the ten steps of a block **share one**, and each block
  draws a new one. Before them come two uncounted steps, one with each kind of delta, so that no timed step pays for a new delta shape. Why: [below](#why-the-short-lengths-share-a-routing).
- **Paired, not timed:** before those, six routings each run once under every arm. Gradients, loss and peak are compared there.
- The kernels' memory of earlier group sizes is emptied before every step and before its backward, as in lane GRT. What a step finds again within itself is part of its arm: at
  1,024 tokens the forward takes tiles of 64 rows too, so the rule's backward finds the recompute's tile table there and `reuse` builds a second one.
- The tiled arms keep their row index from the forward for the recompute; the buckets are planned anew. The Delta bar includes that.

### Why the short lengths share a routing

In lane GRT every step had its own routing. At 512 tokens the padded rows of that routing explain 89 % (bf16) and 96 % (fp32) of the variance of `reuse`'s step times. With such steps
this lane would end without an answer most of the time. `noise.py` replays GRT's routing, takes its effect out, and draws 20,000 runs of this lane from what is left
([`receipts/noise.json`](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/541aba09073c6d240064457fde3959858ec52e73/bench/dgrad-tiles/receipts/noise.json)):

| tokens | routing | the rule's arm really takes | noise | HELD | FALSIFIED | UNTESTED |
|---|---|---|---|---|---|---|
| 512 | each step its own (not used) | 1.003 | as in GRT | 28.5 % | 8.0 % | **63.5 %** |
| 512 | shared | 1.003 | as in GRT | **100 %** | 0 | 0 |
| 512 | shared | 1.006 | as in GRT | **99.9 %** | 0.1 % | 0 |
| 512 | shared | 1.02 | as in GRT | 0 | **100 %** | 0 |
| 512 | shared | 1.003 | twice | 98.6 % | 0.2 % | 1.2 % |
| 512 | shared | 1.006 | twice | 91.0 % | 8.0 % | 1.0 % |
| 512 | shared | 1.02 | twice | 0 | 99.0 % | 1.0 % |
| 4,096 (bar 0.97) | each step its own | 0.95 | twice | 100 % | 0 | 0 |
| 4,096 (bar 0.97) | each step its own | 0.99 | twice | 0 | 100 % | 0 |

- **Limits:** the noise is one machine's, at 512 and 4,096 tokens; both were used for the bars at 1.01. 2,048 and 1,024 tokens were not measured there. With three times that noise a true
  1.006 at 512 tokens would read HELD in 66 % of runs and FALSIFIED in 20 %. A wrong FALSIFIED there moves the proposal from 4,096 rows to 8,192.
- **Not simulated:** a step that gets faster because its routing was run just before. If that made the second pass of the blocks 1 % faster, the drift rule would leave the bar
  without an answer, not with a wrong one. The two uncounted steps are there to take most of it away.
- **What sharing hides:** the time a delta needs for a shape it has not seen. The rule's two arms use the same delta, so their bar loses nothing. The Delta bar would, which is why
  4,096 tokens keep a routing per step. Below that length the tiled arms' times are reported and flatter the buckets.

## Bars

Each bar needs both adapter dtypes (bf16 and fp32). Time is the time of one arm over the other's in each block; the median of the 20.

| | reads | HELD | otherwise |
|---|---|---|---|
| **Gate** | the three gated configs, everywhere | every bit equal | FALSIFIED: no A/B, and nothing else is read |
| **4,096 tokens** | `reuse_dgrad` over `reuse` | at most **0.97** | FALSIFIED |
| **2,048 tokens** | the same | at most **1.01** | FALSIFIED |
| **1,024 tokens** | the same | at most **1.01** | FALSIFIED |
| **512 tokens** | the same | at most **1.01** | FALSIFIED |
| **Delta** | `reuse_both` over `reuse_dgrad`, at 4,096 tokens | at most **0.97** | FALSIFIED |

- **Each time bar also needs** a peak at most **32 MiB** higher on every paired routing, and the same answer: every adapter tensor's gradient within 3 % of `reuse`'s and the loss
  within 1 %, as in lane GRT, whose steps did not repeat bit for bit even without a change.
- **A bar is UNTESTED** if either of its arms drifts: the median of an arm's first step in a block over its second leaves [0.99, 1.01]. A wrong answer is FALSIFIED even then.
- **1.01 is "not slower"** here. At 512 tokens the rule's own arithmetic on the host is expected to cost 0.3 to 0.6 % of a step, by the box's CPU, and that counts against it.
- **A length that is not whole reads nothing:** steps missing or out of order; routings shared otherwise than above; a time or peak that is not a finite number above 0; an arm that read the counts another number of
  times, took another delta path, or ran its input gradient in other tiles than the table says.

## What follows

| outcome | what it licenses |
|---|---|
| Gate FALSIFIED | The rule is not proposed. `dgrad_4bit_grouped`'s promise about the height is corrected. |
| 4,096 HELD, and every shorter length HELD | A proposal to turn the rule on by default for calls of **4,096 routed rows and more** (512 tokens, 8 a token). Shorter calls are not read here. |
| **4,096 HELD, but a shorter length is not** | A proposal for long calls only: **from the shortest length down to which every length HELD**, in routed rows. If 512 alone misses, that is 8,192 rows and more. If 2,048 misses, it is 32,768 and more, whatever the lengths below it read. |
| 4,096 FALSIFIED | The rule stays off, and the switch is removed or left as an experiment. No second run with other heights. |
| 4,096 UNTESTED | Nothing. |
| Delta HELD | The tiled delta is worth a design of its own, from host sizes. |
| Delta FALSIFIED | The tiled delta is not pursued. |

No outcome changes a default by itself. Device routes are not wired into experts4bit-qlora whatever this reads. Reported without a bar: the two delta arms against `reuse`, the
prototype against `reuse`, and the time of each config in the gate.

**Failures.** A changed bit is a result, and the run ends 0. A bar left without an answer ends it with code 19 after the rest has run. A crash, or a gate whose reference output is not
finite, ends it at once with 29. Neither leaves the success marker. There is no second run without an amendment pushed before it.

## What it cannot show

- **A real step's gain.** The stack has no attention, router, norms or optimizer, so a real step gains less.
- **Real routing.** The routing here is made up. In the recorded calls above, about 3,400 rows each, the rule would keep 32 in 38 of the 64 calls. It is meant for packed
  lengths.
- **Other cards, models or Triton versions.** The table is one compiler's code for one card. Another Triton may compile it differently, and a test holds the table to 3.4.0.
- **Offloaded experts**, or calls that take the per-expert loop.
- **Why** the tiled delta is faster or slower, if it is.

## Rehearsed without a card

- `noise.py`: the noise of the time bars, above.
- `test_dth.py`: every bar at and past its edge, each gap in the lengths, each way a cell or file can be damaged, and both measurements on a small stack with stand-ins for the
  compiled kernels, read by the reducer: as they are, and with a fault in the tiled gradients or in the 64-row tiles.
- `test_dth_run.py`: `dth_run.sh` with stand-ins for every command it calls.
- `test_tile_cost.py`: the kernel's table against the receipt, and a fresh compile at triton 3.4.0.
- `tiles_ab.py --smoke`: both stages with the real kernels through Triton's interpreter.
- **Not rehearsed:** anything that needs CUDA, the full shape, the real install and the real clone.

## Limits and ids

- **At most $1 in total**, set-up and transfer included, over all ids below. The owner line on grouped-nf4-gemm#619 authorizes it.
- **Reading id `dth-5090-1`**, one started box at most. A box has started once the driver has read the runner's first file, its nonce.
- **Retry ids `dth-5090-1-r1` to `-r8`** are only for a box that was created and did not start. An id names one box at most, and a launch that
  could pass what is left of the ceiling is refused.
- **Once a box has started there is no second run**, whatever it read, without an amendment pushed alone to `registration/dth` before it.
- The scripts that rent, guard and fetch are not in either repository.
