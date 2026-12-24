# OLN: does the per-expert loop, written as one autograd node, keep its bits on a card and stop costing rows times experts? (grouped-nf4-gemm#623)

**Status: REGISTERED before any data.** Lane OLN, work item grouped-nf4-gemm#623. The kit is that repository's `bench/loop-node/` at
`f1a9e52e86abe342ea74467391ec5acaef86a07b`, and its `PREREG-oln.md` is the draft of this text. This copy, on experts4bit-qlora's protected branch
`registration/oln`, is the registration; the results go to that repository. File names below are that repository's.

## The question

An adapter call whose padded block would pass 2 GiB runs one expert at a time. As plain autograd that loop's backward copied the whole output block, and zeroed and added the whole input
block, once **per expert**. grouped-nf4-gemm#623 replaces it by one autograd node with the same products, which writes each expert's rows once.

- **`old`** is `_lora_delta_loop_reference`, the body `main` ships today. **`new`** is `_lora_delta_grouped_loop` at grouped-nf4-gemm#623. Both are in the installed kernel. An arm is which of them the
  dispatcher finds under the loop's name, in one process, so nothing else differs. No setting is changed.
- **Known, on CPUs only:** the same output and gradient bits at ranks 1, 2, 3, 4, 8, 16 and 32; the same matrix products with the same operands, order and strides; and, by the CPU allocator's own trace, no
  higher peak with even groups.
- **Not known:** the bits, the time and the peak on a card. And that the loop runs in the slow steps below is *inferred* from the byte limit. No path counter was logged there.

**Where it should show.** Layer-major training with offloaded experts and four micro-batches pooled (`moe_group` 4) was much slower than without pooling (`moe_group` 1) on long rows
([lane OFP](https://github.com/pjordanandrsn/experts4bit-qlora/blob/main/bench/ofp/RESULTS-ofp.md); one step each, reported there as "not a reading"):

| tokens a micro-batch | tokens a call, pooled | calls past the limit, predicted | pooled, s | not pooled, s |
|---|---|---|---|---|
| 2,048 | 8,192 | 55 % | 10.58 | 6.65 |
| 4,096 | 16,384 | 100 % | 33.75 | 13.32 |

The predicted shares come from recorded calls: lane TPEAK's 3,072 adapter calls at 4,096 tokens on another text (experts4bit-qlora,
[`bench/tpeak/receipts/tpeak-5090-1/receipts/fd32.json`](https://github.com/pjordanandrsn/experts4bit-qlora/blob/main/bench/tpeak/receipts/tpeak-5090-1/receipts/fd32.json), `calls`). Each call's busiest
expert keeps its share of the rows, all 128 experts are present, and the padded block's bytes are held against the limit: 1,684 and 3,070 of the 3,072 calls are past it.

## Run

- **Box:** one RTX 5090, image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel` (torch 2.8.0+cu128), triton 3.4.0, transformers 5.18.0, bitsandbytes 0.50.2.
- **Commits:** grouped-nf4-gemm `f1a9e52e86abe342ea74467391ec5acaef86a07b`. experts4bit-qlora `5a33e45f599bf93c31d3d7efb13b821bde44b426`, whose package tree `95f35d24363353ac4e74d829f3c0d3f00df58cfd` is the
  one lane OFP ran. The runner stops before the install if experts4bit-qlora's commit, that tree or the clone's runner is another.
- **Unlike lane OFP:** OFP ran grouped-nf4-gemm 0.52.0 (`5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d`). This lane runs grouped-nf4-gemm#623 with that repository's `main` merged in, in both arms.
- **Launch:** experts4bit-qlora's `bench/tc1/tc1_drive.sh` with `TC1_BOX=A E4B_SHA=5a33e45f599bf93c31d3d7efb13b821bde44b426 GNF4_SHA=<the registered commit>`. Without the two commits it takes its own checkout's and an
  old kernel. The registered commit must still be on a branch, or a plain clone does not have it.
- **Environment:** lane OFP's, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` (the second sizes a workspace that counts in the peak). A run that inherits any other lever
  is refused.
- **Refused before the trial:** less than 120 GB of free disk or 60 GiB of host memory. git is installed if the image lacks it.
- **Limits:** one started box, one run. It is expected to take 41 to 44 minutes, and its deadline is 60. Every stage has a limit of its own, for one that hangs; they add up to 10,020 s, so the deadline comes first, and
  a stage gets what is left before it, less 180 s for the reducer and the copy back. Downloads get up to three attempts inside their limit.

**The trial comes first,** right after the install, before the checkpoint is fetched and before anything is timed: does this kit run on this card? It is new, and nothing in it has run on one. The file `STARTED` is
written when it has passed.

- One small file of the checkpoint's, its `tokenizer.json`, is fetched from where the weights come from.
- The card's tests (stage 1), with their comparison taken out (`oln_trial.py`). Both bodies run. The test of the peaks may fail there without a word.
- Two cells of the single-call stage (stage 2) at a small size, with `old` in both places. What it reads is thrown away.
- Every kind of step below, on the tiny model of stage 3, as shipped and in the deterministic mode. Each must take the loop and the loss in chunks. The one comparison that counts is `old` with itself in the
  deterministic mode, because without that GRADS can have no answer.
- It says that it passed, or the error. It tells nothing about `new`'s bits, times or peaks, so it cannot answer the question.
- **A box counts as started only when the trial has passed,** or when the runner was launched and its last file did not come back, because then nobody can say. One that is known to have ended before that has used up
  nothing, and the next box is a new try of the same run. If the code must change for it, that is an amendment which quotes the error. If `old` does not repeat itself there, GRADS is read in another way
  only by an amendment, and never on that box.

`oln_run.sh`, after the trial, in this order:

1. **The tests on the card.** The card's cases of `kernel/test_lora_delta_loop.py` (`-k cuda`, 326 of them), with nothing skipped. They compare the bits as well: where the two bodies differ, the test
   runs `old` again, and says `BITS CHANGED` only for a tensor that `old` repeats. Tests that fail for another reason do not end the run, but nothing merges on it.
2. **Single calls, no model** (`oln_box.py calls`): 128 experts, rank 16, both of Qwen3-30B-A3B's projections (2,048 to 1,536 and 768 to 2,048), bf16 activations, bf16 and fp32 adapters, 65,536 and
   131,072 routed rows, and made-up group sizes in which the busiest expert takes 70 % or 90 % of the tokens. Sixteen cells, all past the shipped limit.
   - **The bits first.** `old`, `old` again, `new`: the output and three gradients. If a tensor changed, `old` runs once more. All sixteen cells are compared, and on the disk, before anything is timed.
   - **Then time and peak,** on the same inputs. A unit is what one projection does in a checkpointed step: the forward, its recompute and the backward. Twelve blocks of four units, `old new new old` and `new old old new`
     in turn, after one block that is not counted.
3. **A tiny random model**, two layers and 16 experts, takes the deterministic steps of stage 4 (`oln_box.py tiny`), with the loss in chunks and the loop switched on by setting, because it is too small for
   either. If it raises, `old` does not repeat itself, or a loss was not taken in chunks, the run ends before the checkpoint's 61 GB. If a bit changed, that counts for GRADS.
4. **Whole training steps**, if no bit has changed so far and nothing crashed. Both kinds go through lane OFP's own loader and step: Qwen3-30B-A3B at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, experts
   offloaded and pinned, `enable_fast_train(dgrad=True)`, rank-16 bf16 adapters on the experts, two rows a micro-batch, four micro-batches a step, all pooled. The text is the alpaca slice of lanes P140 and
   OFP (`data.json`, sha256 `68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`).
   - **First the bits** (`oln_box.py strict`), in experts4bit-qlora's deterministic mode (`E4B_TRAIN_DETERMINISTIC=1`), in a process of its own. One step that updates the adapters, whose second half starts at zero.
     Then `old`, `old` again and `new` at 2,048 and at 4,096 tokens a micro-batch, all from the same weights; `old` once more if `new` differs, and no longer rows if a bit has then changed. The loss and every adapter's gradient
     are compared, each on its own. As shipped, these steps do not repeat their own bits on a card, so nothing could be said about the node. In this mode the same model with the same pooling repeated them in
     [lane BIX](https://github.com/pjordanandrsn/experts4bit-qlora/blob/main/bench/bix/RESULTS-bix.md) (P1x), but on short padded rows: no call took the loop there, and the loss was not taken in chunks. Here both
     happen at both lengths, which is why the tiny model comes first. If a bit changed, the steps are not timed.
   - **Then time and peak** (`oln_box.py step`), as shipped, in another process. One step with an update makes the optimizer's state, and is not kept. Then each length runs one step with each arm and one without
     pooling. These update the adapters. Their peak is reported, because it includes the optimizer's update as lane OFP's peaks did. OFP read 9.968 GB at 2,048 tokens and 13.567 GB at 4,096, with kernel 0.52.0.
     The verdict file gives `old`'s peak over OFP's at each length.
   - **Three blocks** of four steps at 2,048 and at 4,096 tokens a micro-batch follow, in the same mirrored orders, without an update: every step starts from the same weights. The allocator's cache is emptied before
     every step, as in OFP, so each time includes filling it again, in both arms.
   - Two more steps without pooling (`moe_group` 1) with `new`, reported.
5. **The reducer**, whatever happened before it.

## Bars

| | reads | HELD | otherwise |
|---|---|---|---|
| **BITS** | the sixteen cells and the card's tests: `new` against `old`, output and three gradients | every bit equal, and all the tests passed | FALSIFIED if any tensor that `old` repeats has changed, wherever it was found. UNTESTED if none has, and a cell is missing, `old` did not repeat some tensor, or a test failed or was skipped |
| **GRADS** | the steps of the deterministic mode, at both lengths: the loss and every adapter's gradient | every bit equal | the same rule, without the tests. Also FALSIFIED if a bit changed in the tiny model, or the timed steps' gradients are "other bits" (below) |
| **PEAK** | each cell's highest peak above the start | `new` at most 32 MiB above `old`, in every cell | FALSIFIED |
| **CALLS** | time, `new` over `old`: the four cells of one adapter dtype and row count summed in each block, the median of the blocks | at most **1.00** in all four groups | FALSIFIED |
| **LOOP** | the path counter in every pooled step at 4,096 tokens | at least **90 %** of the adapter calls took the loop and were turned away by the byte limit | FALSIFIED: the explanation above is wrong |
| **STEP_4096** | time of a block's two `new` steps over its two `old` steps, the median of the blocks | at most **0.60** | FALSIFIED |
| **STEP_2048** | the same | at most **0.80** | FALSIFIED |
| **STEP_TIME** | the same two ratios | at most **1.00** at both lengths | FALSIFIED: a whole step got slower |
| **STEP_PEAK** | the highest bytes requested by any pooled step without an update, at each length | `new` at most 32 MiB above `old`, at both | FALSIFIED |

- **What we expect.** BITS, GRADS, PEAK, LOOP, STEP_TIME and STEP_PEAK hold. The single calls take well under half the time: by count, the old backward moves about 155 GB at 65,536 rows and 309 GB at 131,072 (bf16,
  the mean of the two projections). If all the time the pooled steps lost to the unpooled ones was the loop, STEP_4096 reads about 0.4 and STEP_2048 about 0.6. The bars leave room for a loop that costs something,
  and for an uneven host.
- **UNTESTED if the answer does not repeat.** For the steps, each of the three blocks must fall on the same side of the bar. For the calls, the first six blocks and the last six must.
- **A bar of several parts** (BITS, GRADS, PEAK, CALLS, STEP_PEAK and STEP_TIME) is FALSIFIED if one part is, whatever the others read; else UNTESTED if one part is. PEAK and CALLS
  need all sixteen cells.
- **A cell or length that is not whole reads nothing:** something missing, repeated or out of order, a time or peak that is not a finite number above zero, a loss that is not finite, a gradient without its hash, a
  timed single call that did not take the loop twice because of the byte limit, or a step of the deterministic mode in which no call took the loop. What was read before a crash stands, a finished length
  included. In the deterministic mode a loss of `new` that is not finite is a changed value, since `old`'s must be finite.
- **A changed bit counts from any cell or length that is whole in this sense, whatever the rest of the file lacks.** Of a cell, only its four comparisons must be there: its times may be missing.
- **The gradients of the timed steps** are hashed too, and reported as "the same bits", "other bits", or that the old or the new body does not repeat itself. We expect that of both, because those steps run as shipped. "Other
  bits", at either length, falsifies GRADS. It means that all six `old` steps gave the same gradients, all six `new` steps did, and the two differ.

## What follows

| outcome | what it licenses |
|---|---|
| BITS, GRADS, PEAK, CALLS, STEP_PEAK and STEP_TIME HELD | grouped-nf4-gemm#623 may merge as it is: no setting, the same bits. |
| ... and STEP_4096 or STEP_2048 HELD as well | The step's gain at that length may be stated, for this card, model and loop. |
| ... and STEP_4096 or STEP_2048 FALSIFIED | grouped-nf4-gemm#623 may still merge, since STEP_TIME says no step got slower. The measured ratio is stated, and no gain is claimed at that length. |
| LOOP HELD | "The loop ran because of the byte limit" may be stated as measured. |
| LOOP FALSIFIED | The cause of lane OFP's slow long rows is open again, and grouped-nf4-gemm#623's text is corrected. |
| BITS or GRADS FALSIFIED | No merge. It goes back to the maintainer, who decides whether it needs a setting. |
| PEAK, CALLS, STEP_PEAK or STEP_TIME FALSIFIED | No merge as it is. |
| the card's tests did not all pass, and no bit is known to have changed | No merge. The other bars may be stated. The log names the tests. |
| `old`'s peak with an update within 1 % of OFP's at a length (`old_peak_over_ofp`; read by hand) | `new`'s peak with an update at that length replaces OFP's figure. |
| ... or not within 1 % | Both are stated, each with its box, and OFP's figure stays. |
| any bar UNTESTED | Nothing from that bar, and no merge on this run if it is one of the six in the first row. |

**How the run ends.** After the trial the reducer decides, once every stage that could still run has.

| exit | when |
|---|---|
| 0 | every bar has an answer, or **a bit changed**. That is the result even if a stage crashed as well. After a changed bit only the single calls and the reducer still run. |
| 19 | a bar has no answer, the tiny model said nothing about bits, or the card's tests did not all pass. |
| 29 | a stage crashed or ran out of time, except the card's tests, which then end 19. A crash in the deterministic steps does not stop the timed ones. Or the reducer failed: a changed bit then stands in the log and the files. |
| 26 | the trial failed. The box had not started. |
| 15 | the checkpoint could not be fetched. The verdict on the single calls is there. |
| 9, 12, 13, 18, 78 | refused before the trial, without a verdict; the box had not started: a setting, commit, package or install; the card or torch; disk or memory; CUDA; the text. |
| 130 | interrupted, without a verdict. The file `STARTED` says whether the box had started. |

The log's last `OLN_AT` line names the cell or step and the arm that was running. After a box that started there is no second run without an amendment pushed before it.

## What it cannot show

- **Anything about bucketing.** Lanes BKA and BEX compared it with the *old* loop. Their figures say nothing about bucketing against this one. A later run of
  BKA's kit would time this loop as its arm without buckets.
- **That pooling is worth using on long rows.** The steps without pooling are two, not interleaved and read by no bar.
- **Another card, model, rank, adapter dtype in a whole step, or `moe_group`.** The whole steps use bf16 adapters only.
- **Real routing in the single calls.** Those group sizes are made up, and the smallest group has 171 rows. Groups of a few rows are compared on the card only in the tests, which use small widths, and in
  the whole steps, which use the model's own router.
- **The bits of a step as shipped.** GRADS is about the deterministic mode, which picks other kernels for the attention and the token gather, and the same ones for the adapters.
- **A later experts4bit-qlora.** The steps are about the package tree named above.

## Rehearsed without a card

- `test_oln.py`: each bar at and past its edge, each way a file can be damaged, and the single-call stage over all sixteen cells at a small size, with and without an error planted in either body. All three step
  stages, with a stand-in for lane OFP's helpers that records what they ask for.
- `test_oln_run.py`: `oln_run.sh` with stand-ins for every command it calls.
- `oln_rehearse.py`: the trial and the three step stages on a tiny random Qwen3-MoE through experts4bit-qlora's loader, offload, layer-major step, chunked loss and deterministic mode, with the real adapter delta and a
  stand-in for the frozen projection. All adapter gradients of a step are the same bits with both bodies, and an error planted in `new` shows as other bits. Not in CI: it needs experts4bit-qlora.
- **Not rehearsed:** anything that needs CUDA, the registered sizes, the real install, clone and fetch.

## Limits and ids

- The owner line on grouped-nf4-gemm#623 sets the spending limit, set-up and transfer included, over all ids below.
- **Reading id `oln-5090-1`**, one started box at most. A box has started once the runner has written `STARTED`, after its trial. It also counts
  as started if the runner was launched and its last file did not come back.
- **Retry ids `oln-5090-1-r1` to `-r8`** are only for a box that was created and did not start. An id names one box at most, and a launch that
  could pass what is left of the limit is refused.
- **Which machines:** none whose RTX 5090 ran below 2,700 MHz under load in an earlier lane, and none whose NVIDIA driver is 615 or newer or
  cannot be read. That is asked before the run starts, so a box refused for it has not started. The newer drivers set a flag that this project's clock
  rule refuses, and one rule holds for every lane with timed steps. This lane does not record its card's clock.
- **Once a box has started there is no second run**, whatever it read, without an amendment pushed alone to `registration/oln` before it.
- The scripts that rent, guard and fetch are not in either repository.
