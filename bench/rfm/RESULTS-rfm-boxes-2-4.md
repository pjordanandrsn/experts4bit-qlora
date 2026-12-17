# RFM read: boxes 2 to 4 (`rfm-h100nvl-1`, `rfm-l40s-1`, `rfm-5090-2`)

Registered in [`RFM-PREREG.md`](RFM-PREREG.md) with [Amendment 1](RFM-PREREG-AMENDMENT-1.md); work item #2199. Each of
these three boxes was registered by a further amendment, pushed on a protected branch before its box started:

- [Amendment 2](RFM-PREREG-AMENDMENT-2.md), on `registration/rfm-a2` at 16:03:54Z: `rfm-h100nvl-1` (H100 NVL, Hopper,
  sm_90) and `rfm-l40s-1` (L40S, Ada, sm_89). Their runners' logs start at 16:06:07Z and 16:08:24Z.
- [Amendment 3](RFM-PREREG-AMENDMENT-3.md), on `registration/rfm-a3` at 16:20:49Z: `rfm-5090-2`, an RTX 5090
  (Blackwell, sm_120) on a machine other than box 1's. Its runner's log starts at 16:23:31Z.

The push times are GitHub's record of each branch; the start times are each box's `outer.log`. This pull request adds
both amendments to `main` byte-identical to the pushed commits (`acbd3ff5` and `09b0fb0c`). The package tree and the
`bench/rfm/` kit the boxes installed are box 1's (`a6b14f49`), which #2202 merged as `b765fe43`.

Box 1, `rfm-5090-1` (one RTX 5090), is read in #2208, which is not merged as this is written. This file reads boxes 2 to
4, each alone against the registration's bars, and sets them beside box 1's published numbers at the end.

**On all three boxes, P1, P2 and P3 read HELD. P4 is a description and reads REPORTED. Nothing is VOID.** Each box's
reducer wrote that verdict. `bench/rfm/rfm_reduce.py` at `main` (its `bench/rfm/` tree is `a6b14f49`'s, byte for byte)
writes each committed `rfm_verdict.json` byte for byte from that box's committed receipts. Every number below was
also re-derived from the four process receipts by a separate script, not the reducer's code, and agrees with the
reducer's `numbers` and `tables`.

## The runs

| | `rfm-h100nvl-1` | `rfm-l40s-1` | `rfm-5090-2` |
|---|---|---|---|
| card | H100 NVL, 95,830 MiB, driver 570.133.07 | L40S, 46,068 MiB, driver 595.99.02 | RTX 5090, 32,607 MiB, driver 615.71.09 |
| architecture | Hopper, sm_90 | Ada, sm_89 | Blackwell, sm_120 |
| host CPU, logical CPUs visible | AMD Ryzen 9 9900X, 24 | Intel Xeon w9-3595X, 120 | AMD Ryzen 7 5700X3D, 16 |
| amendment, launch commit | 2, `acbd3ff5` | 2, `acbd3ff5` | 3, `09b0fb0c` |
| runner log, first line to last process start | 16:06:07Z to 16:17:04Z | 16:08:24Z to 16:36:54Z | 16:23:31Z to 16:35:20Z |
| cost, USD (worst case registered) | 0.652 (8.60) | 0.553 (3.60) | 0.339 (3.60) |

- The same code on every box: experts4bit-qlora 0.58.1 at the launch commit, torch 2.8.0+cu128, transformers 5.18.0,
  bitsandbytes 0.50.2, grouped-nf4-gemm not installed (each receipt's `versions`; each box's `logs/tripwire.log`).
  Each launch commit is `a6b14f49` plus amendment files only, so the package and the kit are box 1's.
- The same model and fixture: `Qwen/Qwen3-30B-A3B` at `ad44e777`, NF4 experts resident on the per-expert reference
  loop, every other weight bf16; `ds_alpaca.json` (sha256 `5324987a...`), the first 2,048 token ids as 8 x 256, token
  sha256 `0b89647526ed...` in all twelve receipts (each receipt's `fixture`).
- Four processes per box, R1, C1, R2, C2, each a full pass and two local passes, and `RFM done: 4 of 4 receipts` on
  every box (`summary.txt`).
- **Binding: clean on every box** (`rfm_verdict.json`'s `run_void` is empty). Arm C switched all 48 expert bases to
  fp32 and arm R none; every projection ran in its arm's dtype only, twice per distinct expert hit; `E4B_INFER_GEMV=0`,
  no order-switch call, TF32 off at the start and at the receipt; the four processes agree on the token ids, the
  versions and R1's two work files; in C1 and C2 every injected layer and layer 0 route exactly as R1's full pass.
- The costs are the launcher's receipts, with the teardown proven on each; both are only in the receipt store. The
  owner lines on #2199 allowed 3.50 USD/h for the H100 NVL and 1.00 USD/h for the L40S and the RTX 5090.

Receipts: [`receipts/rfm-h100nvl-1/`](receipts/rfm-h100nvl-1/README.md),
[`receipts/rfm-l40s-1/`](receipts/rfm-l40s-1/README.md), [`receipts/rfm-5090-2/`](receipts/rfm-5090-2/README.md).
Below, a source file is named relative to a box's receipt directory.

## The predictions, box by box

| id | prediction | bar | H100 NVL | L40S | RTX 5090, second machine | verdict |
|---|---|---|---|---|---|---|
| P1(a) | local flips over layers 2 to 47, as a share of accumulated flips there, at most | 0.5 | 0.152 | 0.178 | 0.160 | HELD x3 |
| P1(b) | layers 2 to 47 where the local rate is below the accumulated rate, at least | 42 of 46 | 46 of 46 | 46 of 46 | 46 of 46 | HELD x3 |
| P2(a) | local flips over layers 1 to 47 in their layer's bottom margin decile, at least | 0.50 | 0.573 | 0.564 | 0.591 | HELD x3 |
| P2(b) | local flips within 4 bf16 ulps of a tie, at least | 0.90 | 1.00 | 1.00 | 1.00 | HELD x3 |
| P2(b) | flip rate within 4 ulps over the rate beyond them, at least | 5 | unbounded | unbounded | unbounded | HELD x3 |
| P3 | every arm R pass has R1's sets and logit bytes at every layer | equal | 240 of 240 | 240 of 240 | 240 of 240 | HELD x3 |
| P4 | flips by margin, per layer and pooled | none | below | below | below | REPORTED x3 |

"Unbounded": no decision beyond 4 ulps flips locally on any box, so the ratio has a zero denominator and the bar of 5
is met (Amendment 1). `rfm_verdict.json` writes it as `null`, as box 1's does.

### P1: most flips are carried from below

Source: `receipts/route_R_1.json` (R1's full pass, the reference sets) against `receipts/route_C_1.json` (C1's full
pass for accumulated flips; its two local passes for local ones); the reducer's `numbers.P1` in `rfm_verdict.json`.
Over layers 2 to 47 there are 94,208 decisions per box.

| | H100 NVL | L40S | RTX 5090, second machine |
|---|---|---|---|
| accumulated flips, layers 2 to 47 | 12,945 (13.7%) | 14,103 (15.0%) | 13,004 (13.8%) |
| local flips, layers 2 to 47 | 1,965 (2.1%) | 2,508 (2.7%) | 2,077 (2.2%) |
| ratio (bar: at most 0.5) | **0.152** | **0.178** | **0.160** |
| layers with local below accumulated (bar: at least 42) | **46 of 46** | **46 of 46** | **46 of 46** |
| the closest layer, local against accumulated | 3: 70 against 99 | 3: 88 against 134 | 3: 83 against 116 |
| layer 1, local and accumulated (equal by construction) | 69 | 82 | 80 |

Layer 1's two counts are equal on every box, as they must be: in both passes its router reads arm C's layer 0 applied
to the same embeddings.

### P2: local flips sit at small margins

Source: `receipts/route_R_1.json`'s `margins` (`l8_hex`, `l9_hex` and the fp32-recomputed `s_margin_hex`, per layer
and token) with C1's local passes in `receipts/route_C_1.json`; the reducer's `numbers.P2`. Over layers 1 to 47 there
are 96,256 decisions per box.

| | H100 NVL | L40S | RTX 5090, second machine |
|---|---|---|---|
| local flips, layers 1 to 47 (P2 reads at 200 or more) | 2,034 | 2,590 | 2,157 |
| in their layer's bottom decile `D10(L)` | 1,166 | 1,460 | 1,275 |
| **share in the bottom decile (bar 0.50)** | **0.573** (lift 5.7) | **0.564** (lift 5.6) | **0.591** (lift 5.9) |
| **share within 4 ulps (bar 0.90)** | **1.00** (2,034) | **1.00** (2,590) | **1.00** (2,157) |
| the widest local flip | (1, 2] ulps | (1, 2] ulps | (1, 2] ulps |
| decisions within 4 ulps | 54,468 (0.566) | 54,490 (0.566) | 54,345 (0.565) |
| local flip rate within 4 ulps | 3.73% | 4.75% | 3.97% |
| decisions beyond 4 ulps, and their local flips | 41,788, 0 | 41,766, 0 | 41,911, 0 |
| **rate ratio, within over beyond (bar 5)** | **unbounded** | **unbounded** | **unbounded** |

The bottom decile holds 0.100 of the decisions, so the lift is the share over 0.1. The 4-ulp window holds 0.565 to
0.566 of the decisions on each box, so the largest lift a 4-ulp share can show is about 1.77; every box reaches it.

### P3: the reference repeats itself

Source: `receipts/route_R_1.json`'s two local passes and `receipts/route_R_2.json`'s three passes, each against
`receipts/route_R_1.json`'s full pass; the reducer's `numbers.P3_layers_differing` (empty on every box).

- On each box, R1's two local passes and R2's three passes have R1's top-8 sets and logit bytes at all 48 layers:
  **240 layer comparisons, every one equal**, on each of the three boxes.
- Arm C repeats itself too: C2's three passes equal C1's at every layer, 144 of 144 per box
  (`receipts/route_C_2.json` against `receipts/route_C_1.json`; `numbers.C_layers_differing` empty). So the
  perturbation is one function on each box, and P1 and P2 can be read.

### P4: the tables

Source: re-derived from `receipts/route_R_1.json` and `receipts/route_C_1.json`; the same counts are in
`rfm_verdict.json`'s `tables` (`ulp_bins`, `local_by_decile`, `acc_by_decile`, `swapped`, `prob_decile`,
`bf16_decile`, `abs_l8_quantiles`, `logit_delta_C1`).

Pooled over layers 1 to 47, by margin in bf16 ulps (decisions / local flips / accumulated flips):

| margin, ulps | H100 NVL | L40S | RTX 5090, second machine |
|---|---|---|---|
| 0 (a tie) | 9,057 / 1,076 / 3,879 | 9,023 / 1,340 / 3,994 | 8,915 / 1,138 / 3,720 |
| (0, 1] | 15,155 / 945 / 4,821 | 15,082 / 1,211 / 5,203 | 15,126 / 1,011 / 4,859 |
| (1, 2] | 12,213 / 13 / 2,049 | 12,075 / 39 / 2,362 | 12,158 / 8 / 2,130 |
| (2, 4] | 18,043 / 0 / 1,540 | 18,310 / 0 / 1,817 | 18,146 / 0 / 1,627 |
| (4, 8] | 20,969 / 0 / 636 | 20,950 / 0 / 704 | 21,030 / 0 / 644 |
| (8, 16] | 15,159 / 0 / 84 | 15,138 / 0 / 98 | 15,210 / 0 / 102 |
| above 16 | 5,660 / 0 / 5 | 5,678 / 0 / 7 | 5,671 / 0 / 2 |

By decile of the fp32-recomputed margin, pooled over layers 1 to 47 (decile 1 is the smallest margins):

| box, flips | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| H100 NVL, local | 1,166 | 822 | 43 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| H100 NVL, accumulated | 4,208 | 3,427 | 2,174 | 1,307 | 857 | 541 | 302 | 138 | 51 | 9 |
| L40S, local | 1,460 | 967 | 157 | 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| L40S, accumulated | 4,424 | 3,663 | 2,368 | 1,598 | 989 | 573 | 351 | 147 | 55 | 17 |
| RTX 5090, local | 1,275 | 835 | 46 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| RTX 5090, accumulated | 4,148 | 3,352 | 2,243 | 1,410 | 872 | 539 | 303 | 141 | 69 | 7 |

- On every box, local flips stop by the fourth decile and accumulated flips reach the tenth.
- Ranked by the margin of the router's fp32 probabilities instead, 1,104, 1,352 and 1,163 local flips fall in the
  bottom decile (H100 NVL, L40S, RTX 5090). By the bf16 margin itself, ties make the bottom bin 18,559, 17,444 and
  18,022 decisions, and it holds 1,672, 2,018 and 1,712 local flips.
- Local flips swap one expert in all but 3, 2 and 2 cases, which swap two. Accumulated flips swap one expert 12,312,
  13,354 and 12,329 times, two 582, 660 and 604 times, and three to seven 120, 171 and 151 times.
- The accumulated flips over layers 1 to 47, read without a bar: 13,014, 14,185 and 13,084, of which 32.3%, 31.2% and
  31.7% lie in the bottom decile and 94.4%, 94.3% and 94.3% within 4 ulps; 725, 809 and 748 lie beyond 4 ulps.
- `|l(8)|` over layers 1 to 47 has its 1st percentile at 3.0, its median at 3.53 and its 99th percentile at 4.09 on
  all three boxes. For a boundary logit between 2 and 4, 4 ulps is 0.0625 of a logit.
- A local pass changes 6.8% to 14.0% (H100 NVL), 8.7% to 16.6% (L40S) and 7.4% to 15.1% (RTX 5090) of a layer's bf16
  logits; the full pass changes up to 65.2%, 67.3% and 65.2%, each at layer 36.

## Box 1 beside boxes 2 to 4

Box 1's column is as published in #2208 (`bench/rfm/RESULTS-rfm.md` and `bench/rfm/receipts/rfm-5090-1/` there);
the other three are this file's.

| | `rfm-5090-1` (#2208) | `rfm-5090-2` | `rfm-h100nvl-1` | `rfm-l40s-1` |
|---|---|---|---|---|
| card | RTX 5090 | RTX 5090, another machine | H100 NVL | L40S |
| architecture | Blackwell, sm_120 | Blackwell, sm_120 | Hopper, sm_90 | Ada, sm_89 |
| registered by | the registration and Amendment 1 | Amendment 3 | Amendment 2 | Amendment 2 |
| P1(a) ratio (bar 0.5): local / accumulated | 0.160: 2,077 / 13,004 | 0.160: 2,077 / 13,004 | 0.152: 1,965 / 12,945 | 0.178: 2,508 / 14,103 |
| P1(b) layers (bar 42 of 46) | 46 | 46 | 46 | 46 |
| P2 local flips, layers 1 to 47 | 2,157 | 2,157 | 2,034 | 2,590 |
| P2(a) bottom-decile share (bar 0.50) | 0.591 | 0.591 | 0.573 | 0.564 |
| P2(b) within-4-ulp share (bar 0.90) | 1.00 | 1.00 | 1.00 | 1.00 |
| decisions within 4 ulps | 0.565 | 0.565 | 0.566 | 0.566 |
| P2(b) rate ratio (bar 5) | unbounded | unbounded | unbounded | unbounded |
| P3 (240 layer comparisons) | equal | equal | equal | equal |
| verdict | P1-P3 HELD | P1-P3 HELD | P1-P3 HELD | P1-P3 HELD |
| cost, USD | 0.90 | 0.339 | 0.652 | 0.553 |

The two RTX 5090 columns are the same numbers because they are the same bytes (below).

## Also checked, not registered

These checks were not registered and license nothing. They read the committed receipts against themselves and against
box 1's as #2208 publishes them.

- **The second RTX 5090 wrote box 1's results byte for byte.** Its `rfm_verdict.json` has box 1's sha256
  (`648f87db...`), and its four process receipts equal box 1's in every field but `timings` and `versions.e4b_sha`:
  every top-8 set, every logit hash and every margin, and R1's two work files hash the same. The two hosts differ
  (an AMD Ryzen 7 5700X3D with 16 logical CPUs visible against an AMD EPYC 7713 with 128), and the driver is the same,
  615.71.09.
- **Across architectures the bf16 reference is not one routing.** R1's full-pass router logits differ at all 48
  layers between any two architectures, and its top-8 sets agree on 86.2% of the 98,304 decisions (RTX 5090 against
  H100 NVL), 85.3% (RTX 5090 against L40S) and 85.4% (H100 NVL against L40S); at layer 0 alone, on 97.1%, 95.9% and
  96.9% of the 2,048 tokens. Source: each box's `receipts/route_R_1.json`. Each box's reference repeats itself
  exactly (P3), but one box's reference is not another's.
- **MORE-MoE's bound (arXiv 2612.20491, Eq. 6), as box 1's file reads it.** A flip needs `m <= 2ε_L`, where `ε_L` is
  the largest absolute change in any router logit at layer `L` (`delta.max_abs` in C1's rows). No local and no
  accumulated flip on any box has `m > 2ε_L`.
  - Local `ε_L` over layers 1 to 47: on the H100 NVL 0.0625 at 43 layers, 0.09375 at 1 and 0.125 at 3; on the L40S
    0.0625 at 27, 0.09375 at 8 and 0.125 at 12; on the RTX 5090 0.0625 at 40, 0.09375 at 2 and 0.125 at 5.
  - Accumulated `ε_L` runs up to 3.15625 (H100 NVL, layer 34), 4.953125 (L40S, layer 36) and 3.5625 (RTX 5090,
    layer 36).
  - The bound is looser than 4 ulps: 0.792, 0.841 and 0.803 of the decisions have `m <= 2ε_L` locally.

## What the amendments license

**Amendment 2**, in its words: "If both boxes read P1 to P3 HELD, the registration's licences may say they hold on
Blackwell, Hopper and Ada." Both boxes read P1 to P3 HELD. So the registration's licences, with Amendment 1's P3 row,
now hold on Blackwell, Hopper and Ada:

- **P3 HELD** (Amendment 1): "The reference repeats itself exactly on this box, so a repeat of it is a valid control
  for an end-to-end comparison."
- **P1 HELD:** "End-to-end route agreement is not a correctness gate: on this model two valid paths diverge mostly by
  accumulation. Gradient and output parity are compared with the routing locked to the reference's sets."
- **P2 HELD:** "A local route check (each layer fed the reference's input) may accept a flip where the reference's
  margin is at most 4 bf16 ulps and treat a local flip above it as a defect signal. Its false-alarm rate on a valid
  path is the measured share of local flips above 4 ulps (at most 10% by the bar)." That share is zero on every box.
  Amendment 1 adds that such a gate passes the share of all decisions within 4 ulps without looking at them: 0.566,
  0.566 and 0.565 here.
- **P1 and P2 both HELD:** "Both of the above: lock routing for parity, and gate route flips only above 4 ulps of the
  reference's margin, measured locally."
- **P4 REPORTED** (Amendment 1): "No licence: a description."

The Blackwell part rests on box 1 (#2208) and, on its own, on `rfm-5090-2`, which is a Blackwell box.

**Amendment 3**, in its words: "P1 to P3 HELD: the RTX 5090 reading repeats on a second machine." It did, to the byte.

Each licence is a proposal a later pull request may cite. This pull request changes no gate, no default and no code.

## What it does not show

- **One model.** Qwen3-30B-A3B at one revision, NF4 experts on the per-expert reference loop. No other model or
  family was read, and nothing here says the structure holds on one.
- **One fixture.** The same 2,048 tokens of Alpaca text (12 rows) on every box. No other text, length or batch was
  read; the flip rates are this text's.
- **One perturbation.** The arms differ only in the expert compute dtype, bf16 against fp32, over the same NF4 bytes.
  The fused, grouped, hybrid and arena paths, any kernel and fp16 were not measured.
- **One card per architecture, one software stack.** One H100 NVL, one L40S and two RTX 5090s, all on torch
  2.8.0+cu128 with the same pins. The drivers differ by box; no driver, CUDA or torch version was varied on purpose.
- **A reference per box.** P3 holds on each box, but the bf16 reference routes differently on each architecture
  (unregistered, above). A parity comparison must take its reference on the same box, not another card's.
- **A 4-ulp gate is loose.** It would pass about 0.566 of all decisions without looking, on every box.
- **The bound is local.** End to end, 725, 809 and 748 valid flips lie beyond 4 ulps: an end-to-end route check at
  that bound would flag a valid path.
- **Neither arm is the true routing**, and only forward routing was read: no gradient, loss or training step.
