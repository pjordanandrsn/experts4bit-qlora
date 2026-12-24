# TPEAK read: where e4b's QLoRA training peak falls at its defaults (`tpeak-5090-1`)

Registered in [`TPEAK-PREREG.md`](TPEAK-PREREG.md), pushed on `registration/tpeak` (`05f51740`, the kit `09f915c8`) before
the box started and merged by #2219; work item #2213. The question: at e4b's defaults on Qwen3-30B-A3B, under train.py's own
loop, which bracket of a training step holds the allocator's peak, what is live there, does the recipe's own estimate cover it,
and what did grouped-nf4-gemm#594 change?

**P0 reads FALSIFIED: `estimate_qlora_footprint` does not cover the peak at 8 x 128 tokens per micro-batch or with fp32
adapters, and covers it at 32 x 128. P1 to P6 read HELD, R1 KEEP, R2 NO CHANGE, and no arm is VOID.** The box's reducer wrote
that verdict, and `bench/tpeak/tpeak_reduce.py` at `main`, run on a copy of the committed receipts, writes the same
`tpeak_verdict.json` byte for byte (sha256 `d4db512f5f7e69e651cad58a7c17d7f3901017177f8d7fee656ebfc57780dfc0`), and prints the
line `logs/reduce.log` holds.

**A recorded exception to AGENTS.md section 10 (2026-12-24, #2340).** Section 10, as it stood when this lane merged,
reaches this run: when a lane's change "merges with different package code than the box installed, the run is void and is
re-run". The box installed package tree `f71b312b`; #2219 merged the lane's registration and kit as `54b9c1d4`, on tree
`95f594cf`. This note compares those two trees. The results merged later, in #2221, after one more package change (#2218);
section 10 is about the merge of the lane's own change, so a later results merge is outside it.
- **What changed between them:** `engines/hybrid_train.py` only (#2207). It splits a CPU-memory call of more than 512
  groups into several.
- **Why that code is not in what was measured:** the package imports that module in one place, train.py's `TRAIN_ARENA`
  branch. `tpeak_census.py` removes every `TRAIN_` variable before an arm starts, and no arm's receipt has `TRAIN_ARENA`
  set. Importing the package modules the kit names, from the installed tree, does not load it. This was checked by reading
  the code and by an import trace on CPU, not by a re-run.
- **The maintainer keeps this box's three claim rows** as a recorded exception under #2340. It is not a
  precedent: a lane whose changed code is called gets no such exception.

**The run.**
- One rented RTX 5090 (32,607 MiB, driver 610.57.04, PCIe gen 5 x16) on an AMD EPYC 9755 host with 48 logical CPUs visible
  and 113,302,932 kB of memory (`forensics.txt`, the arm logs).
- experts4bit-qlora 0.58.1 at `09f915c84b0e4582f3c2b11cd4679bae75e681cb`, grouped-nf4-gemm 0.51.0 at `b4c44dbf` (the pin,
  #594 merged) and, for `pre8` and `pre32` only, at `f0f78573` (its parent) first on `PYTHONPATH`; torch 2.8.0+cu128,
  transformers 5.18.0, bitsandbytes 0.50.2 (every receipt's `code` and `versions`; the two tripwires in `logs/`).
- `Qwen/Qwen3-30B-A3B` at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`: NF4 experts resident with the double-quantized absmax,
  bf16 attention, bf16 LoRA r 8 (`f32a8`: fp32) on experts and attention; train.py under `FAST_TRAIN=1` (e4b's reentrant
  checkpoint, the fused grouped-nf4-gemm path), torch AdamW, 8 steps x accumulation 2.
- The fixture: TC1's pinned Alpaca file (sha256 `5324987a...`, `logs/dataset_alpaca.log`) rendered by train.py's
  `encode_alpaca` and packed into rows of exactly 128 tokens (tokens sha256 `14a2c4d1...`, the same in every receipt).
- Nine processes on 2026-12-16; the runner's log starts at 18:11:57Z and the last arm starts at 18:25:12Z (`outer.log`). The
  box finished: `TPEAK done: 9 of 9 arm receipts` (`summary.txt`).
- **USD 0.975**, against the registered worst case of USD 3.60 and the owner line on #2213 (one RTX 5090, at most USD
  3.60). The cost and the teardown proof are in the launcher's receipt, which is only in the receipt store.

Receipts: [`receipts/tpeak-5090-1/`](receipts/tpeak-5090-1/README.md). Every number below was re-derived from
`receipts/<arm>.json` by a script that does not import the reducer, and agrees with `tpeak_verdict.json` wherever the verdict
holds the same number; the file each number comes from is named beside it. A "bracket" is named
`s<step>.mb<micro-batch> <kind> [L<layer>]`; the window is steps 2 to 8; a peak is the highest bracket in it, the earliest on
a tie (`TPEAK-PREREG.md`, "Predictions").

## The predictions

| id | prediction | bar | measured | verdict |
|---|---|---|---|---|
| P0 | `estimate_qlora_footprint` covers the training peak (allocated) | `fd8` 22,991,601,024 B; `fd32` 22,820,420,992 B; `f32a8` 26,184,514,944 B | 23,145,473,024; 22,555,937,280; 26,811,881,984 B | FALSIFIED (`fd8`, `f32a8`); `fd32` HELD |
| P1 | at 8 x 128 the LM loss backward holds the peak | `fd8`'s binding bracket is `loss_bwd` | `s3.mb2 loss_bwd` | HELD |
| P2 | at 32 x 128 a backward bracket holds it | `fd32`'s is `loss_bwd`, `rc`, `gl` or `moe` | `s2.mb2 rc L47` | HELD |
| P3 | with fp32 adapters a recompute or MoE backward holds it | `f32a8`'s is `rc`, `gl` or `moe` | `s4.mb2 rc L38` | HELD |
| P4 | at 8 x 128 the two builds are the same bytes | step 2: every bracket's requested peak equal | 407 of 407 equal | HELD |
| P5 | #594 lowers each MoE backward by at most its padded grads, nothing else | step 2: 0 <= `pre32` - `fd32` <= B per bracket | 407 of 407 inside | HELD |
| P6 | #594 lowers step 2's peak only if a MoE backward holds it | `pre32` binds in `moe`: 0 <= drop <= B | drop 123,226,688 B, B 182,786,624 B | HELD |

| rule | reads | result |
|---|---|---|
| R1, tile-local LoRA B accumulation | `fd8`, `fd32`: a recompute or MoE peak with at least 1 MiB of [P, N] delta live, and min(those bytes, the margin) >= 250,000,000 B | KEEP: `fd8` binds in the loss backward; `fd32` binds in a recompute with 0 B of [P, N] live |
| R2, a `COMPACT_DELTA` default | `fd8` binds in `rc`, `gl` or `moe` with delta live, and `cd8` is 250,000,000 B lower | NO CHANGE: `fd8` binds in the loss backward; `cd8` is 24,036,864 B lower |
| R3, the next lever | each default arm's binding bracket | `fd8`: the loss; `fd32`: the compact bucket backward (below) |

Validity, each counted against what it must equal (`TPEAK-PREREG.md`, "Validity"; every receipt): status `ok`; the run's
tokens and e4b commit; each arm's grouped-nf4-gemm commit and `nf4_qlora.py` blob (`82376e30` at `b4c44dbf`, `c5160411` at
`f0f78573`); 16 micro-batches of [M, 128] with `token_budget_effective` M x 128; eight finite losses; the allocator's history
recorded and no census error; 48 layers and 48 MoE blocks, 48 of 48 ExpertsLoRA modules patched (`ref8`: 0) and 48 layers on
e4b's reentrant checkpoint (`keep8`: 0, with 48 MoE layers kept; `ref8`: Hugging Face's checkpoint on 48); bf16 trainables
only (`f32a8`: fp32 only); the chunked loss on 16 of 16 training forwards in `fd32`, `pre32` and `cl8` and on none elsewhere;
3,072 delta calls (`keep8`: 1,536; `ref8`: none), every one the single block at 8 x 128, and at 32 x 128 2,936 on the
compact bucketed node and 136 on the per-expert loop (`pre32`: 2,934 and 138); and in every micro-batch one forward, one loss
backward, 48 MoE backwards and 48 recomputes (`keep8`: none).

## P0: the peak against the estimate

| arm | binding bracket | allocated peak, B | estimate (the bar), B | peak - bar, B | requested peak, B | requested - estimate, B |
|---|---|---|---|---|---|---|
| `fd8` (8 x 128) | `s3.mb2 loss_bwd` | 23,145,473,024 | 22,991,601,024 | **+153,872,000** | 23,008,811,392 | +17,210,368 |
| `fd32` (32 x 128) | `s2.mb2 rc L47` | 22,555,937,280 | 22,820,420,992 | -264,483,712 | 22,423,486,592 | -396,934,400 |
| `f32a8` (fp32 adapters) | `s4.mb2 rc L38` | 26,811,881,984 | 26,184,514,944 | **+627,367,040** | 26,695,488,604 | +510,973,660 |

Sources: each arm's `receipts/<arm>.json`: the binding row's `peak_alloc` and `peak_req` (bracket ids 1023, 617, 1467), and
`estimate.device_bytes`, which the arm recorded from the shipped `estimate_qlora_footprint` and which equals the registered
bar. The registration gates P0 on the allocated basis; the requested basis is reported beside it.

### What the estimate does not price (P0's licence)

The registration's licence for a FALSIFIED P0 cell: "a fix to `estimate_qlora_footprint` may be proposed, naming the missing
item from the live set". The live set is the top 20 groups the census kept at the binding bracket's peak
(`targets["<id>"]` in the receipt, requested bytes and block counts), set against the estimate's items (`estimate.items`) and
the static census (`static_after_train`). No fix is made here.

**`fd8`: every item the estimate names is live at the peak at its own size (the frozen stacks to within 3,072 B), and the
shortfall is what the estimate lists as unmodelled.** At `s3.mb2 loss_bwd` (`receipts/fd8.json`, `targets["1023"]`):

| the estimate's item | estimated, B | live at the peak, B (group) |
|---|---|---|
| frozen expert stacks | 14,955,679,104 | 14,955,676,032 (`frozen_expert_weights` 14,495,514,624 + `expert_absmax` 460,161,408) |
| dense weights (bf16) | 3,082,186,752 | 3,082,186,752 (`other_frozen.bf16`) |
| adapters, their gradients, AdamW state | 642,514,944 + 642,514,944 + 1,285,029,888 | the same three numbers (`trainable_adapters`, `adapter_grads`, `optimizer_state`) |
| activations: 48 saved layer inputs (T x H bf16) | 201,326,592 | 201,326,592 (48 blocks at `ckpt_offload.py:98 reentrant_checkpoint`, allocated in the forward) |
| activations: the stock loss, three fp32 logits-sized tensors (T x V x 12 B) | 1,866,989,568 | 622,329,860 (2 blocks at `chunked_lm_loss.py:388`, the loss forward) + 1,253,179,392 (3 blocks with no Python frame, the loss backward): 3 x 622,329,856, plus one 8,519,680 B block and a 4 B scalar |
| logits held by the caller (T x V x 2) | 311,164,928 | 311,164,928 (1 block at `chunked_lm_loss.py:507 _head_forward`) |
| small allocations | 4,194,304 | 4,368,384: the other listed groups but one (4,364,788), 8 B the list leaves out, 3,584 B of module buffers and that 4 B scalar |

So the requested peak's 17,210,368 B over the estimate are two blocks of 8,519,680 B, 17,039,360 B in all (one in the loss
backward's group above; the other is the one listed group the table leaves out, allocated by the held-out evaluation's forward
before training, `chunked_lm_loss.py:444 _eval_forward`, and still live), and 171,008 B: the small allocations' 174,080 B over
the 4 MiB heuristic, less the 3,072 B by which the estimate over-prices the frozen stacks. 8,519,680 B is 4,096 KiB x 2 +
16 KiB x 8, the cuBLAS workspace torch 2.8 allocates through the caching allocator for each handle on a card other than sm_90
(`aten/src/ATen/cuda/CublasHandlePool.cpp`). The receipts record sizes and sites, not the allocating call, so that reading
rests on the size and on both blocks outliving the brackets that allocated them. On the allocated basis the bracket's peak is a further 136,661,632 B above its
requested peak: the caching allocator's block bytes over the bytes asked for. The estimate's docstring lists both as not
covered ("CUDA context, cuBLAS/Triton workspaces and allocator fragmentation (the caller's to add)", `recipe.py`). **The
missing items for `fd8`: the allocator's rounding, 136,661,632 B, and two cuBLAS-workspace-sized blocks, 17,039,360 B**, of
the 153,872,000 B.

**`f32a8`: the single block's padded buffers at the peak are wider than the estimate's, and the fp32 copies of the
activations are not priced.** At `s4.mb2 rc L38` (`receipts/f32a8.json`, `targets["1467"]`; layer 38's calls in that
micro-batch have P = 131,072 padded rows, r 8, fp32 adapters, `calls`):

| what | estimated, B | live at the peak, B |
|---|---|---|
| static (frozen stacks, dense, fp32 adapters, gradients, AdamW state) | 23,177,985,408 | 23,177,985,920 (`static_after_train`) |
| logits held by the caller | 311,164,928 | 311,164,928 (`_head_forward`, allocated in the loss forward) |
| the padded LoRA delta: P x (H + first_out + I) x 4 = P x 4,352 x 4 | 2,281,701,376 | `PK` 1,476,395,008 (2 blocks: gate_up's padded input [P, 2,048] and down's [P, 768]) + `PN` 1,073,741,824 (1 block: down's padded output [P, 2,048]) = P x 4,864 x 4 = 2,550,136,832 |
| the activations copied into the adapters' fp32 (`cast`) | none | 92,274,688 (2 blocks: [8,192, 2,048] + [8,192, 768] fp32) |
| saved layer inputs, fused workspaces, one layer's recompute, small allocations | 201,326,592 + 125,829,120 + 82,313,216 + 4,194,304 | 563,926,236: everything else at the peak |

The estimate prices the block's padded buffers as one [P, H], one [P, first_out] and one [P, I]; at this peak the live ones are
gate_up's input, down's input and down's output, so the [P, first_out] is a [P, H] (H = 2,048 > first_out = 1,536). **The
missing items for `f32a8`: down's padded output counted at first_out instead of H, P x (H - first_out) x 4 = 268,435,456 B,
and the fp32 copies of the routed activations, 92,274,688 B**: 360,710,144 B of the requested 510,973,660 B. The other
150,263,516 B are the rest of the live set, 563,926,236 B, beyond the estimate's 413,663,232 B for saved inputs, workspaces,
one layer's recompute and small allocations (and 512 B on the static side). That rest is not one item: 39 blocks of 4,194,304 B
allocated in the forward, the saved layer inputs among them (163,577,856 B, booked as `Pr` by size; below), the delta's output
gathered back to the routed rows and its scaled copy (67,108,864 B each, fp32, at `nf4_qlora.py` 418 and 436), and 25 to 42 MB
at each of six more sites of the recompute. The allocator's rounding adds 116,393,380 B
on the allocated basis. Which [P, N] / [P, K] block is which is the census's statement rule (`TPEAK-PREREG.md`, "Live sets and
delta bytes"): the sizes collide at Qwen3's widths and the allocating statement settles them.

`fd32` (HELD): its peak is 264,483,712 B under the estimate. At its peak no padded delta buffer is live (below), so the
estimate's MoE-backward branch, which it prices, is not what binds.

## P1 to P3: the binding brackets

| arm | the three highest brackets, allocated B | each kind's maximum, allocated B |
|---|---|---|
| `fd8` | `s3.mb2 loss_bwd` 23,145,473,024; `s7.mb2 loss_bwd` 23,142,740,480; `s4.mb2 loss_bwd` 23,141,983,232 | loss_bwd 23,145,473,024; loss_fwd 22,846,974,464; rc 22,552,489,472; moe 22,506,024,448; fwd 22,169,016,320; gl 22,021,599,232; optimizer 21,729,506,816; attn 21,370,696,192 |
| `fd32` | `s2.mb2 rc L47` 22,555,937,280; `s6.mb2 rc L47` 22,554,756,608; `s5.mb2 rc L47` 22,554,621,440 | rc 22,555,937,280; moe 22,545,524,224; loss_bwd 22,541,242,368; fwd 22,386,298,880; loss_fwd 22,266,050,560; gl 22,219,279,360; attn 21,955,098,112; optimizer 21,441,289,216 |
| `f32a8` | `s4.mb2 rc L38` 26,811,881,984; `s4.mb2 moe L38` 26,685,725,184; `s5.mb2 rc L38` 26,490,509,824 | rc 26,811,881,984; moe 26,685,725,184; fwd 25,881,991,168; loss_bwd 25,695,790,080; gl 25,544,956,928; loss_fwd 25,397,291,520; optimizer 24,925,512,704; attn 23,943,081,984 |

Sources: `receipts/{fd8,fd32,f32a8}.json`, `rows`, steps 2 to 8. At 8 x 128 the loss backward is 592,983,552 B above the
highest recompute. At 32 x 128 the recompute, the MoE backward and the loss backward are within 14,694,912 B of each other;
P2 registered their order as reported, not predicted. Every arm's binding bracket is in a step's second micro-batch (`mb2`), with the
first micro-batch's gradients live.

## P4 to P6: grouped-nf4-gemm#594, bracket by bracket

**P4, the null control.** In step 2 `fd8` and `pre8` have the same 407 brackets in the same order, the same 384 routing
records (the hash of every delta call's group sizes and expert ids), and every bracket's requested peak and allocated peak
equal, 407 of 407 (`receipts/{fd8,pre8}.json`). Both processes reset the requested peak with the others
(`census.requested_peak_resets`). From step 3 on the two builds' brackets differ (384 to 400 of 407 per step): the backward's
float atomics move the routing, as the registration expected, and no later step is compared.

**P5.** In step 2 `fd32` and `pre32` again have the same 407 brackets and the same routing (`receipts/{fd32,pre32}.json`).
B for a layer's MoE backward is the largest P x (N + r) x 2 over that layer's compact bucketed recompute calls
(`receipts/fd32.json`, `calls`). On the requested basis:
- 95 of the 96 MoE-backward brackets are lower in `fd32` than in `pre32`, by 124,341,248 to 141,966,336 B (median
  133,921,792), each within its B (169,698,128 to 193,317,456 B); the drop is 0.732 to 0.735 of B in all 95.
- The 96th, `s2.mb2 moe L38`, is the same bytes: both of that layer's recompute calls took the per-expert loop (widest group
  3,429 rows; the 2 GiB rule, correction 2), which #594 does not touch, so its B is 0. Step 2's ten loop calls, five in the
  forward and five in the recompute, are on layers 14, 25 and 38.
- No bracket reached its node identity bound, P x min(N, 2K) x 2.
- The 311 other brackets have the same requested peak in both builds. On the allocated basis, reported and not gated, they
  differ by -3,538,944 to +6,973,952 B, and the 96 MoE brackets by 5,401,088 to 146,679,296 B.

| layer | mb 1: drop, B | mb 1: B, B | mb 2: drop, B | mb 2: B, B |
|---|---|---|---|---|
| 47 | 128,559,104 | 175,343,904 | 134,180,864 | 182,786,624 |
| 46 | 132,423,680 | 180,516,800 | 134,068,224 | 182,498,784 |
| 45 | 136,770,560 | 186,335,280 | 137,266,176 | 186,697,136 |
| 44 | 134,807,552 | 183,707,712 | 135,298,048 | 184,172,368 |
| 43 | 131,280,896 | 178,987,136 | 130,244,608 | 177,408,128 |
| 42 | 130,950,144 | 178,571,824 | 135,981,056 | 184,949,536 |
| 41 | 134,370,304 | 183,177,264 | 134,995,968 | 183,740,608 |
| 40 | 137,978,880 | 188,062,320 | 133,505,024 | 181,717,504 |
| 39 | 129,613,824 | 176,947,584 | 133,500,928 | 181,849,088 |
| 38 | 135,018,496 | 184,127,136 | 0 | 0 (the loop) |
| 37 | 132,440,064 | 180,648,384 | 134,262,784 | 182,786,624 |
| 36 | 134,173,696 | 183,078,576 | 136,876,032 | 186,503,872 |
| 35 | 133,921,792 | 182,741,392 | 140,039,168 | 190,710,448 |
| 34 | 138,296,320 | 188,596,880 | 138,274,816 | 188,321,376 |
| 33 | 133,178,368 | 181,746,288 | 141,966,336 | 193,317,456 |
| 32 | 136,951,808 | 186,824,608 | 132,422,656 | 180,488,016 |
| 31 | 136,255,488 | 185,837,728 | 127,734,784 | 174,213,104 |
| 30 | 136,634,368 | 186,372,288 | 129,099,776 | 176,067,616 |
| 29 | 137,090,048 | 186,927,408 | 137,781,248 | 187,605,888 |
| 28 | 132,995,072 | 181,446,112 | 131,254,272 | 178,814,432 |
| 27 | 128,098,304 | 174,973,824 | 130,278,400 | 177,617,840 |
| 26 | 138,964,992 | 189,464,512 | 127,613,952 | 174,023,952 |
| 25 | 126,809,088 | 173,193,328 | 129,779,712 | 176,840,672 |
| 24 | 128,205,824 | 175,117,744 | 136,772,608 | 186,392,848 |
| 23 | 138,130,432 | 188,374,832 | 131,717,120 | 179,571,040 |
| 22 | 133,197,824 | 181,799,744 | 135,806,976 | 185,072,896 |
| 21 | 131,539,968 | 179,525,808 | 132,608,000 | 180,681,280 |
| 20 | 136,841,216 | 186,676,576 | 134,793,216 | 183,715,936 |
| 19 | 132,820,992 | 181,240,512 | 135,398,400 | 184,443,760 |
| 18 | 134,192,128 | 183,103,248 | 130,114,560 | 177,453,360 |
| 17 | 136,315,904 | 185,891,184 | 124,341,248 | 169,698,128 |
| 16 | 133,787,648 | 182,507,008 | 135,986,176 | 185,093,456 |
| 15 | 133,197,824 | 181,799,744 | 136,570,880 | 186,068,000 |
| 14 | 134,901,760 | 184,053,120 | 130,410,496 | 177,794,656 |
| 13 | 125,857,792 | 171,865,152 | 127,827,968 | 174,365,248 |
| 12 | 138,678,272 | 189,135,552 | 126,173,184 | 172,259,904 |
| 11 | 136,912,896 | 186,717,696 | 136,172,544 | 185,562,224 |
| 10 | 127,780,864 | 174,521,504 | 133,986,304 | 182,663,264 |
| 9 | 134,517,760 | 183,539,120 | 138,346,496 | 188,526,976 |
| 8 | 141,478,912 | 192,856,912 | 131,962,880 | 179,982,240 |
| 7 | 133,215,232 | 181,795,632 | 135,694,336 | 184,785,056 |
| 6 | 131,790,848 | 179,834,208 | 133,222,400 | 181,585,920 |
| 5 | 130,971,648 | 178,765,088 | 141,581,312 | 192,856,912 |
| 4 | 135,707,648 | 185,077,008 | 130,697,216 | 178,205,856 |
| 3 | 132,969,472 | 181,384,432 | 132,901,888 | 181,211,728 |
| 2 | 132,101,120 | 180,249,520 | 129,233,920 | 176,302,000 |
| 1 | 133,228,544 | 181,840,864 | 131,992,576 | 180,159,056 |
| 0 | 137,963,520 | 188,124,000 | 136,555,520 | 186,211,920 |

The drop is `pre32`'s requested peak minus `fd32`'s for that bracket (`rows`, step 2, kind `moe`); B is from `fd32`'s `calls`.

**P6.** On the requested basis `pre32`'s step-2 peak is `s2.mb2 moe L47` at 22,546,713,280 B and `fd32`'s is `s2.mb2 rc L47` at
22,423,486,592 B: #594 lowers the step's peak by 123,226,688 B, inside that MoE bracket's B of 182,786,624 B. The MoE bracket
itself fell 134,180,864 B; the step's peak fell less because the recompute of the same layer then holds it. On the allocated
basis (reported) the step-2 peaks are 22,684,712,960 B (`pre32`, the same bracket) and 22,555,937,280 B (`fd32`).

## The rules

**R1 KEEP.** `fd8` binds in the loss backward, not a recompute or MoE backward. `fd32` binds in `s2.mb2 rc L47` with no [P, N]
delta bytes live at its peak (0 B; the delta classes there are 1,422,464 B of r-wide size only), so its margin over the highest
window bracket without 1 MiB of them (`s6.mb2 rc L47`, 22,554,756,608 B), 1,180,672 B, does not enter: min(0, margin) = 0,
under 250,000,000 B. The most [P, N] bytes live at any `fd32` window bracket's peak are 196,456,448 B, at `s7.mb2 rc L1`,
whose peak is 768,723,456 B under the binding one (`receipts/fd8.json`, `receipts/fd32.json`, `rows`, their `delta`).

**R2 NO CHANGE.** `fd8` binds in the loss backward. `cd8` (`NF4_QLORA_COMPACT_DELTA=1`) binds in the same bracket,
`s3.mb2 loss_bwd`, at 23,121,436,160 B: 24,036,864 B under `fd8` (`receipts/{fd8,cd8}.json`).

**R3, the next lever** (the registration's pointer per binding bracket; `tpeak_verdict.json`, `R3`):
- `fd8`: "the loss: a training gate below 1 GiB, or drop the held output before backward()". Its transient, the peak less the
  static census after training (20,607,926,144 B), is 2,537,546,880 B, 11.0 % of the peak, so the static levers do not apply.
- `fd32`: "the compact bucket backward: _CompactPaddedDelta's order (gAt before gx, free x), then the engine-held g". Its
  transient is 1,948,011,136 B, 8.6 % of the peak. That is the registered pointer for a recompute bracket on a bucketed arm;
  what is live at this peak is the recompute's forward, not a delta backward: besides the 47 saved layer inputs
  (788,529,152 B), layer 47's routed working set, the largest groups `fast.py:475` 268,435,456 B (the fp32 [T x top_k, H]
  combine buffer), `nf4_qlora.py:1052` 234,881,024 B (2 blocks) and `fast.py:773` 134,217,728 B (the gathered [T x top_k, H]
  rows) (`receipts/fd32.json`, `targets["617"]`).

## The arms with no bar

| arm | binding bracket | allocated peak, B | minus `fd8`'s, B | its estimate, B | peak - estimate, B |
|---|---|---|---|---|---|
| `pre8` (#594's parent) | `s7.mb2 loss_bwd` | 23,145,236,480 | -236,544 | 22,991,601,024 | +153,635,456 |
| `cd8` (`NF4_QLORA_COMPACT_DELTA=1`) | `s3.mb2 loss_bwd` | 23,121,436,160 | -24,036,864 | 22,991,601,024 | +129,835,136 |
| `cl8` (`E4B_CHUNKED_LM_LOSS=1`) | `s6.mb2 rc L38` | 22,238,321,152 | -907,151,872 | 22,162,439,552 | +75,881,600 |
| `f32a8` (fp32 adapters) | `s4.mb2 rc L38` | 26,811,881,984 | +3,666,408,960 | (P0) | (P0) |
| `keep8` (`E4B_MOE_KEEP_LAYERS=all` + compact delta) | `s7.mb2 loss_bwd` | 29,302,882,304 | +6,157,409,280 | 26,414,153,088 | +2,888,729,216 |
| `ref8` (`FAST_TRAIN=0`, the reference loop) | `s3.mb2 loss_bwd` | 23,124,953,600 | -20,519,424 | 24,343,378,944 | -1,218,425,344 |

`pre32` against `fd32` over the whole window: +129,080,320 B (`pre32` binds at `s4.mb2 moe L47`, 22,685,017,600 B). Sources:
each arm's receipt (`rows`, `estimate.device_bytes`); the differences are `tpeak_verdict.json`'s `deltas`.

- **`cl8`:** the chunked loss at 8 x 128 removes the held logits and the stock loss's fp32 tensors and moves the peak to layer
  38's recompute, where the single block's padded buffers are live: 614,524,416 B of [P, K] and 446,926,848 B of [P, N]
  (P = 109,113, bf16; `targets["2281"]`). R1 reads only the default arms, and `cl8` is not one.
- **`keep8`:** keeping every MoE layer costs 6,157,409,280 B at 8 x 128 and puts the peak back in the loss backward. The
  estimate under-prices it by 2,888,729,216 B: the tensors its kept layers hold at the peak are listed at
  `fused_grouped_lora` (96 blocks, 2,818,572,288 B), `fast.py:773` (48, 1,610,612,736 B), `lora.py:200 _epilogue`
  (96, 1,207,959,552 B) and more, against the estimate's 3,422,552,064 B of kept MoE activations (`targets["1403"]`).
- **`ref8`:** the CLI's own default reaches within 20,519,424 B of `fd8`'s peak, in the same bracket. Its estimate prices the
  expert absmax at fp32 (frozen stacks 16,307,457,024 B), but train.py compressed it (`static_after_train`: 14,495,514,624 +
  460,161,408 B; `logs/ref8.log`, `[absmax-dq]`), 1,351,780,992 B less: correction 8. `ref8`'s ring filled in every reduction,
  so 757 of its 2,488 brackets, the first of each micro-batch's (every loss backward among them), have no live set; their
  allocator peaks are recorded.
- **Losses** (reported): step 1 is the same in every 8 x 128 fused arm (1.751419723033905) and in both 32 x 128 arms
  (1.7437691688537598); `ref8` reads 1.7540367245674133. After eight steps the 8 x 128 fused arms end between 1.5884 and
  1.5927 (each receipt's `losses`).

## What the census could not see

- **One draw per arm on one card and one host**, eight steps of one fixture: real text, packed, at 8 x 128 and 32 x 128.
- **The class sums and the listed groups can disagree.** A row's `delta` and the top-group listing at the same peak come from
  two passes over the same history that should agree; at some brackets the row counts more `PK` or `Pr` bytes than the listing
  can hold (for one, `cl8`'s `s2.mb1 rc L3`: 276,215,808 B of `PK` in the row, 200,884,224 B listed, 2,348,344 B unlisted). No
  verdict reads a class sum except R1's [P, N] bytes at `fd32`'s peak, which are 0 in both. The `f32a8` reading above uses
  only the `PK`, `PN` and `cast` groups, where the two agree.
- **`Pr` is not a count of [P, r] buffers at fp32.** At P = 131,072 and r = 8 a [P, r] fp32 buffer is 4,194,304 B, the size
  of one [1,024, 2,048] bf16 tensor, and blocks with no grouped-nf4-gemm frame are booked by size (the registered rule). So
  `f32a8`'s 331,350,016 B of `Pr` at its peak include the saved layer inputs (39 blocks allocated in the forward are booked
  there; `cl8` shows 38 under the checkpoint's own site at the same bracket).
- **The 8,519,680 B blocks are identified by size**, not by call.
- **Allocated minus requested at a bracket is a difference of two peaks**, which need not fall at the same instant.
- **train.py's own "peak GPU mem" line in each arm's log is not the run's peak**: the census resets the allocator's peaks at
  every bracket edge, and train.py reads them after the last.
- **No speed:** the census slows the step (`wall_s` 58 to 240 s an arm, `census.snapshot_seconds` 31 to 60 s of it).

## What it licenses, in the registration's words

| outcome here | the registration's licence |
|---|---|
| P0 FALSIFIED (`fd8`, `f32a8`) | "a fix to `estimate_qlora_footprint` may be proposed, naming the missing item from the live set" |
| P0 HELD (`fd32`) | "the estimate covers that arm's peak at this fixture" |
| P1, P2, P3 HELD | "the note's per-phase model orders that shape's brackets as measured; R3 reads the same bracket" |
| P4 HELD | "the 32 x 128 pair is read (P5, P6)" |
| P5, P6 HELD | "#594's effect on the training peak is as bounded" |
| R1 KEEP | "the NO-GO stands, on the ground that the delta does not bind" |
| R2 NO CHANGE | "the flag stays opt-in" |

And, for every outcome: "No result here moves a default." The items a fix would name are above: for `fd8`, the allocator's
rounding (136,661,632 B) and two cuBLAS-workspace-sized blocks (17,039,360 B); for `f32a8`, down's padded output priced at
first_out instead of H (268,435,456 B) and the adapters' fp32 copies of the routed activations (92,274,688 B). This pull
request changes no code; a fix is a separate pull request that cites this read.

## Re-deriving

`python bench/tpeak/tpeak_reduce.py <a copy of receipts/tpeak-5090-1>` reads `receipts/` and writes `tpeak_verdict.json`.
On these files it writes the committed file byte for byte; the reducer has no output option, so run it on a copy.
