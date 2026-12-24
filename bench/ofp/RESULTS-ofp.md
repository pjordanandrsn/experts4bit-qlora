# OFP read: the memory estimate is short on 5 of 8 layer-major cells (SHORT); step time over 480 steps is not settled (UNTESTED)

Registered in [`OFP-PREREG.md`](OFP-PREREG.md) (#2327) and run once, on one RTX 5090:
[`receipts/ofp-5090-1/`](receipts/ofp-5090-1/README.md). Qwen3-30B-A3B with its NF4 experts offloaded to host memory, two rows a
micro-batch, four micro-batches a step. GB is 10⁹ bytes.

**The memory estimate: SHORT.** `estimate_qlora_footprint` asks for less memory than the training step used in 5 of the 12 registered
cells (three loops, each at four row lengths). All five are `layer_major_step`. The worst is 3.90 GB short, at `moe_group` 4 and 4,096
tokens a micro-batch. The stock accumulation loop is covered in all four of its cells.

**Step time over 480 steps: UNTESTED.** That is neither a pass nor a fail: this host was too uneven to tell. Memory over the same steps
is **FLAT**.

**What this licenses:** a change that prices the layer-major loop, and a claim row naming the five short cells.
**Proposed change, not built:** let the caller name the loop, and price layer-major with the `group` formula
([below](#proposed-change-not-built)).

## The estimate against the measured peak

The peak is the bytes the step requested from PyTorch, optimizer update included. The other columns are the estimate minus the peak, so a
negative number is memory the user was not told about. `shipped` is the package's own estimate and the only one that gives the verdict.
`terms` and `group` are two candidate corrections, fixed before the run.

| loop | tokens a micro-batch | measured peak, GB | `shipped` | `terms` | `group` | `group` over the peak by |
|---|---|---|---|---|---|---|
| stock | 512 | 8.136 | +0.344 | +0.344 | +0.344 | 4.2% |
| stock | 1,024 | 9.328 | +0.341 | +0.341 | +0.341 | 3.7% |
| stock | 2,048 | 8.303 | +0.332 | +0.332 | +0.332 | 4.0% |
| stock | 4,096 | 9.068 | +0.598 | +0.598 | +0.598 | 6.6% |
| layer-major, `moe_group` 1 | 512 | 8.008 | +0.471 | +1.113 | +1.113 | 13.9% |
| layer-major, `moe_group` 1 | 1,024 | 10.248 | **-0.579** | +0.365 | +0.365 | 3.6% |
| layer-major, `moe_group` 1 | 2,048 | 8.545 | +0.089 | +1.637 | +1.637 | 19.2% |
| layer-major, `moe_group` 1 | 4,096 | 10.632 | **-0.966** | +1.790 | +1.790 | 16.8% |
| layer-major, `moe_group` 4 | 512 | 8.128 | +0.352 | +0.994 | +0.994 | 12.2% |
| layer-major, `moe_group` 4 | 1,024 | 10.248 | **-0.579** | +0.365 | +0.365 | 3.6% |
| layer-major, `moe_group` 4 | 2,048 | 9.968 | **-1.334** | +0.214 | +2.414 | 24.2% |
| layer-major, `moe_group` 4 | 4,096 | 13.567 | **-3.901** | **-1.145** | +3.567 | 26.3% |

- **`terms`: SHORT**, in one cell.
- **`group`: COVERS** all twelve. Its tightest margin is 0.33 GB, on the stock loop at 2,048 tokens. It errs high by up to 3.57 GB.
- **Predictions:** all three held. `shipped` is short in a `moe_group` 4 cell (P1) and covers every stock cell (P2); `group` covers (P3).

### Proposed change, not built

`estimate_qlora_footprint` would take the loop and its `moe_group` as an optional argument. Without it the price stays as it is, which
covers the stock loop here. With it, layer-major is priced by `group`. That is the larger of two sums: `terms` (the shipped estimate plus
the other micro-batches' layer inputs and one more staged layer), and the shipped estimate for `moe_group` times the tokens plus the inputs
outside the group and one staged layer. On these cells it asks for more than the step used by 0.36 to 1.79 GB at `moe_group` 1 (3.6% to
19.2%) and by 0.36 to 3.57 GB at `moe_group` 4 (3.6% to 26.3%). The worst case is `moe_group` 4 with 4,096 tokens: it asks for 17.13 GB
for a step that used 13.57 GB. Someone who sizes by it could shorten rows, or pass over a card, without needing to. It is a safe place to
start, not a close fit.

### With the price of #2319

The plan also fixed the same three estimates as #2319's head `ab6e32a8` prices them. Against these peaks they get the same verdicts, with
the same short cells. Only these margins differ, in GB:

| loop | tokens a micro-batch | `shipped_2319` | `terms_2319` | `group_2319` |
|---|---|---|---|---|
| stock | 4,096 | +0.397 | +0.397 | +0.397 |
| layer-major, `moe_group` 1 | 4,096 | -1.167 | +1.589 | +1.589 |
| layer-major, `moe_group` 4 | 2,048 | -1.334 | +0.214 | +2.011 |
| layer-major, `moe_group` 4 | 4,096 | -4.102 | -1.347 | +2.762 |

#2319 itself was not installed or run, so this says nothing about its exact-row staging.

## Step time over 480 steps

Sixteen fixed steps at `moe_group` 1 were repeated 30 times.

- **Why it is not read:** in the middle of the run the odd cycles took 1.023 times as long as the even ones. The plan reads the
  step time only if that ratio is between 0.98 and 1.02.
- **The number it would have judged:** the late steps took 0.986 of the early steps' time. The plan's line for a slowdown is 1.05. This
  is reported and counts for nothing.
- **What the unevenness looks like:** ten times after the first cycle, four or five steps in a row took over 1.25 times their usual time,
  at most 1.52 times. These stretches began 41 to 58 steps apart. The time to copy a layer stayed between 12.0 and 13.7 ms, and the card's
  clock read 1,815 MHz at the end of every cycle.
- **The likelier cause is this host, but that is not proven.** Lane BIX timed the same trainer for 25 minutes on another host and ran every
  step twice within a minute: the largest gap in its 256 pairs is 10.0%. Here 123 of 224 repeats, one cycle apart, differ by more than that.
  The record holds nothing that names the cause.
- **Memory is FLAT:** what the card held after a step did not grow, and the process's own host memory grew by 8,192 bytes. This was
  predicted, and it is for these 480 steps only.

The plan allows a rerun to fill the step-time verdict and nothing else. None is planned.

### Where a step's time goes (reported, no verdict)

Seconds a step. The wall is the median of four timed steps; the split is the median of two profiled ones, so it need not add up to it.

| micro-batches | loop | wall | kernels running | only copying | neither | copied to the card, GB |
|---|---|---|---|---|---|---|
| short, 220 to 280 tokens | stock | 6.78 | 1.36 | 4.57 | 1.25 | 129.1 |
| short, 220 to 280 tokens | layer-major | 2.90 | 1.36 | 0.74 | 0.76 | 32.3 |
| packed, 4,096 tokens | stock | 17.41 | 11.32 | 5.00 | 1.09 | 129.1 |
| packed, 4,096 tokens | layer-major | 13.19 | 11.33 | 1.04 | 1.44 | 32.3 |

## Seen, but not a reading

In the twelve memory cells, `moe_group` 4 was faster than `moe_group` 1 on short rows and much slower on long ones. Each number is one
step taken just after the allocator's cache was emptied, so one-time costs may be in it. It is a reason to measure, not a result.

| tokens a micro-batch | `moe_group` 1, s | `moe_group` 4, s |
|---|---|---|
| 512 | 2.97 | 2.50 |
| 1,024 | 4.49 | 3.64 |
| 2,048 | 6.65 | 10.58 |
| 4,096 | 13.32 | 33.75 |

## Which package this is about

The box installed experts4bit-qlora 0.60.0 at `727021ec`, package tree `95f35d24363353ac4e74d829f3c0d3f00df58cfd`, and
grouped-nf4-gemm 0.52.0. This pull request merges onto a `main` with that same package tree, so there is no change between the two to
list. In between, `main` held another one: #2326 added `route_group` to `layer_major.py` and `route_plan.py`, and #2344 removed it again.
Nothing here is about a newer package.

## What it does not show

- Other cards, other models, other adapter types or attention adapters. This is one card and one model.
- `moe_group` 2, or another number of micro-batches.
- How much room to leave above the peak. The estimate does not count the allocator's rounding and spare blocks: PyTorch had reserved
  14.10 GB in the largest cell, where the step requested 13.57 GB.
- That either loop is faster in general. The plan makes no speed claim.

## Checked

The verdict file recomputes byte for byte from the two records, and `tests/test_ofp_results.py` recomputes every number on this page
from the receipts. A second comparison, written without the reducer, gave the same margins in all twelve cells. `verdict.json` numbers the
questions the other way round from the plan: its `q2` is the estimate and its `q1` the step time. Its `q3` and `q4` belong to parts C and G,
which were never proposed for a box. No default, claim or release changes.
