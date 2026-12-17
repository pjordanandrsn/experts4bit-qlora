# TPEAK Amendment 1 read: the census on Hopper and Ada (`tpeak-h100nvl-1`, `tpeak-l40s-1`)

Registered by [Amendment 1](TPEAK-PREREG-AMENDMENT-1.md) to [`TPEAK-PREREG.md`](TPEAK-PREREG.md), pushed alone on the
protected branch `registration/tpeak-a1` at `4c37f4e5` before either box started; work item #2213. `4c37f4e5` is the
registration's launch commit `09f915c8` plus the amendment file, so both boxes ran box 1's kit, model, fixture, arms, pins,
bars and reducer. Box 1, `tpeak-5090-1` (one RTX 5090, Blackwell), is read in [`RESULTS-tpeak.md`](RESULTS-tpeak.md) (#2221).
Each box here is read on its own, as the amendment registers, and then the three are set side by side.

**`tpeak-h100nvl-1` (H100 NVL, Hopper, sm_90): P0 FALSIFIED in all three barred arms (`fd8`, `fd32` and `f32a8` over their
bars), P1 to P6 HELD, R1 KEEP, R2 NO CHANGE, no VOID. `tpeak-l40s-1` (L40S, Ada, sm_89): P0 FALSIFIED (`fd8` and `f32a8`
over, `fd32` under), P1 to P6 HELD, R1 KEEP, R2 NO CHANGE, no VOID.** Each box's reducer wrote its verdict, and
`bench/tpeak/tpeak_reduce.py` at `main`, run on a copy of each box's committed receipts, writes that box's `tpeak_verdict.json`
byte for byte (sha256 `43a98bad...` and `9dc9f3c5...`) and prints the line its `logs/reduce.log` holds.

Every number below was re-derived from the committed `receipts/<arm>.json` of the box named by a script that does not import
the reducer, and agrees with that box's `tpeak_verdict.json` wherever the verdict holds the same number. Brackets are named
`s<step>.mb<micro-batch> <kind> [L<layer>]`; the window is steps 2 to 8; bytes are allocated unless marked requested.

## The runs

- **`tpeak-h100nvl-1`:** one rented H100 NVL (95,830 MiB, driver 595.91.07, PCIe gen 5 x16) on an AMD EPYC 9534 host with
  224 logical CPUs visible and 1,584,940,888 kB of memory (`forensics.txt`, `logs/fd8.log`). The launcher checked the
  registration at 22:04:30Z (`registration.json`); the runner's log starts at 22:05:53Z and its last arm at 22:25:47Z
  (`outer.log`). `TPEAK done: 9 of 9 arm receipts` (`summary.txt`). **USD 1.612**, against Amendment 1's worst case of
  USD 8.60.
- **`tpeak-l40s-1`:** one rented L40S (46,068 MiB, driver 610.57.04, PCIe gen 4 x16) on an Intel Xeon Gold 6430 host with
  128 logical CPUs visible and 527,938,628 kB of memory. Launcher check 22:05:15Z; the runner's log starts at 22:07:01Z and its
  last arm at 22:37:45Z. `TPEAK done: 9 of 9 arm receipts`. **USD 0.444**, against a worst case of USD 3.60.
- Both: experts4bit-qlora 0.58.1 at `4c37f4e5384439545c5087c6171350ccaa568fc2`, grouped-nf4-gemm 0.51.0 at `b4c44dbf` and,
  for `pre8` and `pre32`, at `f0f78573` first on `PYTHONPATH`; torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2
  (every receipt's `code` and `versions`; the tripwires in `logs/`); `Qwen/Qwen3-30B-A3B` at `ad44e777`, the same packed
  Alpaca tokens as box 1 (sha256 `14a2c4d1...` in every receipt). The owner line on #2213 covered both boxes at most USD
  12.20; the costs and teardown proofs are in the launcher's receipts, which are only in the receipt store.
- **Validity** reads as on box 1 in every arm of both boxes: status `ok`, the run's tokens and commit, each build's
  `nf4_qlora.py` blob, 16 micro-batches of [M, 128], eight finite losses, no census error, 48 of 48 layers patched and
  checkpointed as each arm registers, the chunked loss on 16 of 16 training forwards in `fd32`, `pre32` and `cl8` only, and
  every micro-batch's bracket count. The delta paths: 3,072 single-block calls in each 8 x 128 arm (`keep8` 1,536); at 32 x
  128, compact bucketed and per-expert loop calls 2,938 and 134 in both `fd32` and `pre32` on the H100 NVL, 2,936 and 136 in
  both on the L40S (box 1: 2,936 and 136 in `fd32`, 2,934 and 138 in `pre32`).

## The three cards side by side

| | RTX 5090, `tpeak-5090-1` (#2221) | H100 NVL, `tpeak-h100nvl-1` | L40S, `tpeak-l40s-1` |
|---|---|---|---|
| P0 `fd8`: peak (bar 22,991,601,024) | 23,145,473,024 (+153,872,000) | 23,188,897,792 (+197,296,768) | 23,144,223,232 (+152,622,208) |
| P0 `fd32`: peak (bar 22,820,420,992) | 22,555,937,280 (-264,483,712) | 22,936,517,120 (+116,096,128) | 22,556,372,480 (-264,048,512) |
| P0 `f32a8`: peak (bar 26,184,514,944) | 26,811,881,984 (+627,367,040) | 26,862,521,344 (+678,006,400) | 26,806,426,112 (+621,911,168) |
| P0 | FALSIFIED (`fd8`, `f32a8`) | FALSIFIED (all three) | FALSIFIED (`fd8`, `f32a8`) |
| `fd8` requested peak minus the estimate | +17,210,368 | +67,280,804 | +17,211,880 |
| `fd32` requested peak minus the estimate | -396,934,400 | -11,995,576 | -396,883,104 |
| `f32a8` requested peak minus the estimate | +510,973,660 | +561,038,892 | +510,973,584 |
| P1: `fd8`'s binding bracket | `s3.mb2 loss_bwd` | `s7.mb2 loss_bwd` | `s4.mb2 loss_bwd` |
| P2: `fd32`'s | `s2.mb2 rc L47` | **`s3.mb2 moe L47`** | `s4.mb2 rc L47` |
| P3: `f32a8`'s | `s4.mb2 rc L38` | `s4.mb2 rc L38` | `s4.mb2 rc L38` |
| P4: step-2 brackets differing (of 407) | 0 | 0 | 0 |
| P5: MoE backwards #594 lowers (of 96); largest drop (requested) | 95; 141,966,336 | **0; 0** | 95; 143,558,656 |
| P6: step-2 peak drop (requested), bound | 123,226,688, 182,786,624 | **0**, 173,736,112 | 121,782,704, 181,960,112 |
| P1 to P6 | HELD | HELD | HELD |
| R1: [P, N] bytes at `fd32`'s peak; margin | 0; 1,180,672 | 0; 14,753,792 | 0; 1,010,688 |
| R1, R2 | KEEP, NO CHANGE | KEEP, NO CHANGE | KEEP, NO CHANGE |
| R2: `cd8` below `fd8` | 24,036,864 | 19,267,584 | 25,403,904 |
| `pre32` minus `fd32`, whole window | +129,080,320 | **+505,344** | +121,992,192 |
| `cl8` minus `fd8` | -907,151,872 | -914,609,152 | -916,670,976 |
| `f32a8` minus `fd8` | +3,666,408,960 | +3,673,623,552 | +3,662,202,880 |
| `keep8` minus `fd8` | +6,157,409,280 | +6,168,668,160 | +6,167,911,936 |
| `ref8` minus `fd8` | -20,519,424 | -7,159,296 | -19,612,672 |
| the two cuBLAS-workspace-sized blocks live at `fd8`'s peak | 2 x 8,519,680 | 2 x 33,554,432 | 2 x 8,519,680 |

Sources: each box's `receipts/<arm>.json` (`rows`, `calls`, `estimate.device_bytes`) and `tpeak_verdict.json`; box 1's numbers
are `RESULTS-tpeak.md`'s, re-derived again here from `receipts/tpeak-5090-1/`.

## The differences between the cards, named

**cuBLAS's default workspace is 32 MiB on sm_90 and 8,519,680 B below it.** torch 2.8 allocates one cuBLAS workspace per
handle through the caching allocator, `4096 * 8 * 1024` bytes on sm_90 and `4096 * 1024 * 2 + 16 * 1024 * 8` elsewhere
(`aten/src/ATen/cuda/CublasHandlePool.cpp`). At `fd8`'s peak each box has two blocks of exactly that size live, one allocated
in the loss backward with no Python frame and one by the held-out evaluation's forward before training
(`chunked_lm_loss.py:444`): 33,554,432 B each on the H100 NVL (its `fd8.json`, `targets["2651"]`: the loss backward's three
blocks are 1,278,214,144 B = 2 x 622,329,856 + 33,554,432), 8,519,680 B on the L40S and the RTX 5090. That is
2 x (33,554,432 - 8,519,680) = 50,069,504 B, and it is the whole of the H100 NVL's larger requested excess on `fd8`
(67,280,804 against the RTX 5090's 17,210,368: 50,070,436 B more, the other 932 B small allocations) and nearly all of it on
`f32a8` (561,038,892 against 510,973,660: 50,065,232 B more). The identification rests on the size, which now matches each
card's default, and not on the allocating call.

**On Hopper `fd32` binds in a MoE backward, not a recompute, because grouped-nf4-gemm takes another route there.** On sm_90
grouped-nf4-gemm's `GNF4_TRAIN_GEMM=auto` takes its grouped_mm route: it dequantizes the present experts' NF4 weights to a
bf16 [G, N, K] stack and runs `torch._grouped_mm` (`kernel/nf4_route.py` at `b4c44dbf`, its module docstring and
`grouped_mm_dgrad`). At the H100 NVL's `fd32` peak, `s3.mb2 moe L47` (22,936,517,120 B; its `fd32.json`, `targets["1026"]`),
that stack is live: 748,683,264 B at `nf4_route.py:211 dequant_groups`, with 134,309,372 B at `grouped_mm_dgrad`, the 47 saved
layer inputs (788,529,152 B) and no padded LoRA-delta buffer (0 B of [P, N], [P, K] and [P, r]). The MoE backward stands
132,907,008 B above the highest recompute there (22,803,610,112 B), where on the RTX 5090 and the L40S the recompute leads, by
10,413,056 and 4,691,456 B. On the requested basis the H100 NVL's `fd32` peak is 11,995,576 B under the estimate; the
allocator's rounding at that bracket (128,091,704 B) puts it over the bar.

**On Hopper #594 changes nothing at the peak, or anywhere in step 2.** With the same routing in both builds in step 2 (384
records equal), none of the 96 MoE backwards has a lower requested peak in `fd32` than in `pre32`, and the other 311 brackets
are equal too, so P5 holds with every drop 0 (each inside its B, 168,304,160 to 192,717,104 B on the 95 bucketed layers).
Each of those 96 peaks is at the base weights' dgrad with no padded delta buffer live (`rows`, step 2, kind `moe`: 0 B of
`PN` and `PK` at every one; on the RTX 5090, 95 of 96 hold [P, N] bytes), so the padded grads #594 frees early do not set
them. Both builds' step-2 peak is `s2.mb2 moe L47` at 22,789,549,884 B requested: P6's drop is 0, inside that bracket's B
(173,736,112 B), and HELD. Over the whole window both builds bind at `s3.mb2 moe L47`, `pre32` 505,344 B above `fd32`
(22,937,022,464 against 22,936,517,120 B; 6,291,476 B requested), but step 3's routing differs between the builds, so that is
not a #594 reading. On the allocated basis, reported and not gated, the 96 step-2 MoE brackets differ by -8,486,912 to
+4,724,224 B. On the L40S #594 reads as on the RTX 5090: 95 of 96 MoE backwards lower by 123,904,000 to 143,558,656 B
(median 133,394,432), each within its B (169,085,440 to 195,640,736 B), and the step's peak 121,782,704 B lower (bound
181,960,112 B) as it moves from `s2.mb2 moe L47` to `s2.mb2 rc L47`; the 96th MoE backward, `s2.mb2 L38`, ran both
projections on the per-expert loop on every box.

## `tpeak-h100nvl-1`, read on its own

**P0 FALSIFIED in all three cells.** What each peak holds that the estimate does not price (the live set at the binding peak,
`targets`, against `estimate.items` and `static_after_train`, each `receipts/<arm>.json`):
- **`fd8`** (`s7.mb2 loss_bwd`, 197,296,768 B over): every item the estimate names is live at its own size, as on box 1
  (48 saved layer inputs 201,326,592 B, the held bf16 logits 311,164,928 B, the stock loss's three fp32 logits-sized tensors,
  the static items). The shortfall is the allocator's rounding, 130,015,964 B (the bracket's allocated over its requested
  peak), two 33,554,432 B cuBLAS workspaces, 67,108,864 B, and 171,940 B of small allocations.
- **`fd32`** (`s3.mb2 moe L47`, 116,096,128 B over): on the requested basis the estimate covers the peak by 11,995,576 B; the
  allocator's rounding, 128,091,704 B, is the shortfall. The estimate prices this backward as the padded delta, fused
  workspaces and one layer's recompute; it does not name the grouped_mm route's dequantized stack (748,683,264 B live here),
  but its total covers what is live.
- **`f32a8`** (`s4.mb2 rc L38`, 678,006,400 B over): the same two items as on box 1, down's padded output live at H where
  the estimate prices first_out (268,435,456 B at P = 131,072) and the fp32 copies of the routed activations (92,274,688 B),
  are 360,710,144 B of the 561,038,892 B requested excess. The other 200,328,748 B include the two 33,554,432 B workspaces;
  the allocator's rounding adds 116,967,508 B.

**P1 to P3 HELD:** `fd8` at `s7.mb2 loss_bwd` (23,188,897,792 B), 598,142,976 B above the highest recompute
(22,590,755,840 B); `fd32` at `s3.mb2 moe L47` (above); `f32a8` at `s4.mb2 rc L38` (26,862,521,344 B), with
`s4.mb2 moe L38` next at 26,736,364,544 B. **P4 HELD:** step 2's 407 brackets equal in both builds on both bases, the 384
routing records equal, the requested peak resetting in both processes. **P5, P6 HELD** with every drop 0 (above).

**R1 KEEP:** `fd8` binds in the loss backward; `fd32` binds in a MoE backward with 0 B of [P, N] live, and no window bracket
of `fd32` holds any at its peak. **R2 NO CHANGE:** `fd8` binds in the loss backward; `cd8` binds in the same bracket at
23,169,630,208 B, 19,267,584 B lower. **R3** (`tpeak_verdict.json`): `fd8`, "the loss: a training gate below 1 GiB, or drop
the held output before backward()" (transient 2,580,971,648 B, 11.1 % of the peak); `fd32`, the registered pointer for a MoE
backward on a bucketed arm, "the compact bucket backward: _CompactPaddedDelta's order (gAt before gx, free x), then the
engine-held g" (transient 2,328,590,976 B, 10.2 %), though what holds this peak is the base dgrad's dequantized stack.

No bar: `pre8` binds at `s7.mb2 loss_bwd`, 5,662,720 B above `fd8`; `cl8` at `s6.mb2 rc L38` with 610,846,720 B of [P, K]
and 444,252,160 B of [P, N] live; `keep8` at `s7.mb2 loss_bwd`, 2,943,412,864 B over its estimate; `ref8` at `s8.mb2
loss_bwd`, 1,161,640,448 B under its estimate (the fp32 absmax it prices; correction 8), its ring full in every reduction
(756 brackets without a live set).

## `tpeak-l40s-1`, read on its own

**P0 FALSIFIED (`fd8`, `f32a8`); `fd32` HELD.**
- **`fd8`** (`s4.mb2 loss_bwd`, 152,622,208 B over): every named item live at its own size; the shortfall is the allocator's
  rounding, 135,410,328 B, two 8,519,680 B cuBLAS workspaces, 17,039,360 B, and 172,520 B of small allocations.
- **`fd32`** (`s4.mb2 rc L47`): 264,048,512 B under the bar, no padded delta buffer live at the peak (`PN` and `PK` 0).
- **`f32a8`** (`s4.mb2 rc L38`, 621,911,168 B over): the same two items, 360,710,144 B of the 510,973,584 B requested excess,
  the rest 150,263,440 B over the recompute's working set, and the allocator's rounding 110,937,584 B.

**P1 to P3 HELD** at those brackets; `fd32`'s recompute leads its MoE backward (`s4.mb2 moe L47`, 22,551,681,024 B) by
4,691,456 B. **P4 HELD** (407 of 407 equal, 384 routing records equal). **P5, P6 HELD** (above). **R1 KEEP:** `fd32`'s peak
holds 0 B of [P, N]; the most at any window bracket's peak is 198,041,600 B, at `s4.mb1 rc L11`, 768,806,400 B under the
binding one. **R2 NO CHANGE:** `cd8` binds at `s5.mb2 loss_bwd`, 25,403,904 B under `fd8`. **R3:** `fd8`, the loss (transient
2,536,297,088 B); `fd32`, the compact bucket backward (transient 1,948,446,336 B).

Against the RTX 5090 arm by arm, the L40S's allocated peaks differ by -10,768,896 B (`cl8`) to +9,252,864 B (`keep8`); the
barred arms by -1,249,792 B (`fd8`), +435,200 B (`fd32`) and -5,455,872 B (`f32a8`). On the requested basis `fd8` and
`f32a8` differ from the RTX 5090's by +1,512 B and -76 B.

## Context: the estimator fix (#2225), not read here

#2225, the fix the registration's P0 licence allows, merged after these boxes ran; it prices the items box 1 named and leaves
the allocator's rounding to the caller. Before it merged, the maintainer seat checked its new estimates against these two
boxes' allocated peaks in comments on that pull request: on the H100 NVL, `fd8` 128,090,752 B over (about 122 MiB, within the
allocator rounding the RTX 5090 shows), `fd32` covered by 120,882,048 B, `f32a8` 248,090,240 B over; on the L40S, `fd8`
83,416,192 B over, `fd32` covered by 501,026,688 B, `f32a8` 191,995,008 B over. Those are #2225's numbers against these
receipts' peaks; this read changes nothing in #2225 and #2225 changes nothing here.

## What the census could not see

As on box 1 (`RESULTS-tpeak.md`, "What the census could not see"): one draw per arm on one card and one host per architecture;
a row's class sums and its listed groups can disagree at some brackets; `Pr` at fp32 collides in size with a bf16 hidden state;
the workspace-sized blocks are identified by size; allocated minus requested is a difference of two peaks; train.py's own "peak
GPU mem" log line is not the run's peak; no speed. And:
- **The route is part of the card.** On Hopper the MoE backward ran grouped-nf4-gemm's grouped_mm route, on Ada and
  Blackwell its fused kernels, each by `GNF4_TRAIN_GEMM=auto`. The H100 NVL's `fd32` and #594 readings are of that route.

**A correction to box 1's receipt notes (#2221).** `receipts/tpeak-5090-1/README.md` and its `STORE-ONLY.sha256` say every
receipt records `tokens.json`'s sha256. Each receipt's `tokens_sha256` (`14a2c4d1...`) is the sha256 of the train and eval
rows as compact JSON (`tpeak_census.tokens_sha`), not of the file's bytes, which `STORE-ONLY.sha256` lists at their own
sha256 (`becdf2f9...` on box 1). Committed receipt notes are not edited; the two new boxes' notes say it correctly.

## What it licenses, in the amendment's words

The amendment: "Per box, in the registration's words. P0 on these cards says whether `estimate_qlora_footprint` covers the
peak there; any P0 FALSIFIED names its missing items from that box's live set, as the registration requires, and feeds the
estimator fix (#2225) without changing its bars. R1 and R2 are read per box; a different R1 or R2 on one card is published
beside `tpeak-5090-1`'s and decides nothing alone."

In the registration's words, per box:

| outcome | H100 NVL | L40S | the registration's licence |
|---|---|---|---|
| P0 FALSIFIED | `fd8`, `fd32`, `f32a8` | `fd8`, `f32a8` | "a fix to `estimate_qlora_footprint` may be proposed, naming the missing item from the live set" |
| P0 HELD | none | `fd32` | "the estimate covers that arm's peak at this fixture" |
| P1, P2, P3 HELD | yes | yes | "the note's per-phase model orders that shape's brackets as measured; R3 reads the same bracket" |
| P4 HELD | yes | yes | "the 32 x 128 pair is read (P5, P6)" |
| P5, P6 HELD | yes | yes | "#594's effect on the training peak is as bounded" |
| R1 KEEP | yes | yes | "the NO-GO stands, on the ground that the delta does not bind" |
| R2 NO CHANGE | yes | yes | "the flag stays opt-in" |

R1 and R2 read the same on all three cards, so nothing here is "a different R1 or R2 on one card". The missing items each
FALSIFIED cell names are above. And, for every outcome: "No result here moves a default."

## Re-deriving

`python bench/tpeak/tpeak_reduce.py <a copy of receipts/tpeak-h100nvl-1>` (or `tpeak-l40s-1`) reads `receipts/` and writes
`tpeak_verdict.json`; on each box's files it writes the committed file byte for byte. The reducer has no output option, so
run it on a copy.
