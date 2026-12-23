# GRT: is a training step faster when the group sizes never reach the host, and do two pull requests' tests pass on a card? (grouped-nf4-gemm#617)

**Status: REGISTERED before any data.** Lane GRT, one feature with
[grouped-nf4-gemm#612](https://github.com/pjordanandrsn/grouped-nf4-gemm/pull/612) and
[grouped-nf4-gemm#613](https://github.com/pjordanandrsn/grouped-nf4-gemm/pull/613). The kit is that repository's `bench/device-routes/` at
`49f696aee0e4f2fe6095650ed156aaaf8caef2f3`, and its `PREREG-grt.md` is the draft of this text. This copy, on experts4bit-qlora's protected
branch `registration/grt`, is the registration; the results go to those pull requests. Below, #612, #613 and file names are that
repository's.

## Questions

1. **C:** do the tests of #612 (GPT-OSS's grouped adapter delta) and of #613 (device routes) pass on an RTX 5090? Neither has run on one.
2. **B:** at Qwen3-30B-A3B's per-layer shape, is #613's prototype at least 3 % faster than route-plan reuse, with no higher peak?

Route-plan reuse (`E4B_ROUTE_PLAN_REUSE=1`) is the comparison, not the default: it already removes the recompute's read with no kernel
change, so only what the prototype adds to it counts.

## Run

- **Box:** one RTX 5090, image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel` (torch 2.8.0+cu128). No model, no data, no checkpoint.
- **Commit:** grouped-nf4-gemm `49f696aee0e4f2fe6095650ed156aaaf8caef2f3`, the merge of both pull requests' branches. The runner is staged from
  it and everything else runs from a clone of it. experts4bit-qlora is not installed.
- **Pins:** triton 3.4.0, transformers 5.18.0, bitsandbytes 0.50.2 (only the tests need the last two).
- **Limits:** every stage has its own time limit, 15 minutes at most, and none runs past the driver's deadline. The runner
  stops before the install unless the clone holds exactly the registered `kernel/` directory, `layer_ab.py` and runner, by git's own hashes
  and a comparison. The box needs no token.
- **Ids and ceiling:** see the end.

`grt_run.sh` runs, in this order:

1. **#612's tests:** `test_mxfp4_lora_grouped.py` and `test_mxfp4_qlora.py`.
2. **#613's tests:** `test_device_routes.py`.
3. **The A/B at 4,096 tokens**, only if #613's tests PASSED.
4. **The A/B at 512 tokens**, reported only.
5. **The reducer**, then two older suites that cover the one shipped function #613 changes, reported only.

### The A/B (`layer_ab.py`)

- **The stack:** eight fused MoE layers, each with 128 experts, top-8, hidden 2,048, expert width 768, rank-16 adapters. Frozen weights are
  random NF4 bytes, different for each expert. Each layer runs under the re-entrant checkpoint: forward, then recompute and backward.
- **The routing** is made up: Zipf over the experts, with an exponent between 0.3 and 0.6 and an order of the experts drawn anew for every
  layer and step. No host-size call then passes the 2 GiB limit (the largest is 1.57 GiB), so the per-expert loop (lane BKA's subject) is
  not in this comparison.
- **The arms**, each a whole step:

| arm | reads of the counts | stands for |
|---|---|---|
| `host` | two a layer | experts4bit-qlora's default |
| `reuse` | one a layer | `E4B_ROUTE_PLAN_REUSE=1` |
| `device` | none | #613's prototype, its plan kept for the recompute |
| `device_read` | one a layer, result unused | how much of `device` against `reuse` is the read itself |

- **Timed steps:** 24 blocks for each adapter dtype. A block runs all four arms and then the same four backwards, and the blocks take the 24
  possible orders once each: 192 steps, 48 an arm. **Every one has a routing of its own**, as in training.
- **Paired steps, not timed:** before those, six routings each run once under every arm. Gradients, loss and peak are compared there, on
  equal routings and from equal memory.
- **Memory of earlier sizes:** the kernels keep recent group sizes in a few small tables. These are emptied before every step and again
  before its backward, because in a model of 48 layers with its experts on the card nearly every recompute finds its sizes gone.

## Outcomes

**C, each suite by itself:** PASSED if pytest ends 0, nothing is skipped, and every test that needs a card ran. FAILED if pytest ends 1 and
a test failed for a reason that is not the machine's. Anything else is UNTESTED: a crash, a timeout, no report, a skip, or only failures
that name a lost card, too little memory or a missing package. An illegal memory access or a failed device assert is the code's.

**B, at 4,096 tokens, for both adapter dtypes (bf16 and fp32):**

| | reads | HELD | otherwise |
|---|---|---|---|
| A, same answer | both device arms against `reuse` on each of the six paired routings | every adapter tensor's gradient within **3 %** (length of the difference over length of the reference), the loss within **1 %**, and no loss that is not a number, timed steps included | FALSIFIED, and T and M are then not read |
| M, peak | the highest allocated peak of each paired routing, `device` against `reuse` | at most **32 MiB** above in every one | FALSIFIED |
| T, step time | time of `device` over time of `reuse` in each block; the median of the 24 | at most **0.97** with both dtypes | FALSIFIED. UNTESTED if the self-pair of either arm leaves [0.99, 1.01] |

- **The self-pair** is an arm's first step in a block over its second; the median of the 24. It is 1 when nothing drifts,
  up to the difference between two routings (about 0.15 % on the median of the 24 by a CPU estimate).
- **Medians, not sums:** one stalled step moves one block, not the reading. The ratio of sums is reported beside it.
- **32 MiB** is what "no higher peak" means here, as in lane BKA. The prototype keeps about a quarter of a MiB more per layer between
  forward and backward by design.
- **3 % is about four times the expected noise.** On a CPU, on a smaller eight-layer stack whose bf16 additions ran in random order, as a card's
  may, the worst tensor differed by 0.67 % between `device` and `reuse`, and by 0.65 % between `host` and `reuse`. One expert's adapter
  gradient left out differed by 7 % at the least, and a halved gradient by 50 %.

**A cell that is not whole reads nothing.** T, M and A are all UNTESTED if, for either dtype:

- the file is missing, or its steps are not exactly the registered ones in the registered order;
- a time or a peak is not a finite number above 0;
- an arm read the counts another number of times than the table says;
- a host-size delta call did not take the bucketed path, or a device arm made one;
- `host` does not give the same answer as `reuse`, by bar A's measure; or
- one `device` step with synchronizing calls turned into errors did not finish.

**What follows:**

- **T, M and A HELD:** idea 2 goes on to a proposal for the experts4bit-qlora side. It licenses no default and no claim about a real step.
- **T FALSIFIED:** idea 2 stops for training with the experts on the card.
- **What would justify a look at the offloaded case after that, fixed now:** T FALSIFIED, M and A HELD, and `device` no slower than `reuse`
  (a ratio of at most **1.00**) with both dtypes. The prototype's extra work is then paid for even where the device seldom waits. Offloaded
  training is where lane RPA measured the read's cost, and there the device waits more. It would justify writing a proposal, not a run.
  A ratio above 1.00 with either dtype, a higher peak or a different answer justifies nothing further.
- **A FALSIFIED:** the prototype is wrong at this shape, and idea 2 stops until it is not.

The 512-token cells are reported and move no verdict. At that length the baseline pads one single block, with fp32 adapters to one of a few
fixed shapes, so the arms differ in more than the read. Routing alone can move these ratios by about 1 %, and with fp32 adapters two timed
steps may hold a kernel's first compile.

**Failures.** A failed test is a result, and the run ends 0. If #613's tests do not pass, B is not run and reads UNTESTED. A suite without an
answer, or a B that ran and left T, M or A UNTESTED, ends the run with code 19 after everything else has run. A crash in the 4,096-token A/B
or the reducer ends it with 29. Neither leaves the success marker.

## What it cannot show

- **The offloaded case.** The layers stay on the card. With experts offloaded, experts4bit-qlora also keeps the backward's index tensors
  (`E4B_BACKWARD_INDEX_CACHE`, on by default there), which this stack does not have. A miss stops the resident case and says
  nothing about the offloaded one.
- **A real step's ratio.** The stack has no attention, router, norms or optimizer. A real step spends time elsewhere too, so its gain is
  likely to be smaller than this one. A plan kept for the recompute also has to be checked against the recompute's routes, which
  experts4bit-qlora does with one read per backward. Both `reuse` and `device` would need that check, and both leave it out.
- **The full cost of new shapes.** A batched product costs the host more time on a shape the process has not met. In training nearly every
  bucket shape is new; here 78 % are, for each adapter dtype by itself: 88 to 89 % in the first third of the timed steps and 67 % in the last.
  `device` has one shape and does not pay this, so on this point T can only be too hard on it. The ratios of the first and of
  the last eight blocks are reported.
- **Why**, from T alone: the prototype also pads its delta differently from the buckets. `device` against `device_read` is reported for that.
- Real routing, another card, model, rank or batch shape, or training quality.

## Rehearsed on a CPU

- `test_grt.py` (in CI): the bars at and past each edge, each way a cell or a file can be damaged, stalled steps, the outcome of a test run, and
  the whole measurement on a small stack with stand-ins for the compiled kernels, read by the reducer: once as it is, once with the
  prototype's adapter gradients halved.
- `test_grt_run.py` (in CI): `grt_run.sh` with stand-ins for every command it calls: codes, markers, order, limits, and what each failure skips.
- `layer_ab.py run --smoke`: all four arms with the real kernels through Triton's interpreter. The reducer refuses its file as a reading.
- **Not rehearsed:** anything that needs CUDA, the full shape, the real install and the real clone.

## Limits and ids

- **At most $2 in total**, set-up and transfer included, over all ids below. The owner line on grouped-nf4-gemm#617 authorizes it.
- **Reading id `grt-5090-1`**, one started box at most. A box has started once the driver has read the runner's first file, its nonce.
- **Retry ids `grt-5090-1-r1` to `-r8`** are only for a box that was created and did not start. An id names one box at most, and a launch that
  could pass what is left of the ceiling is refused.
- **Once a box has started there is no second run**, whatever it read, without an amendment pushed alone to `registration/grt` before it.
- The scripts that rent, guard and fetch are not in either repository.
