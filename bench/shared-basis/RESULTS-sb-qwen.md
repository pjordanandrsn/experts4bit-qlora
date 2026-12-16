# SB read: `sb-qwen-5090-1` (Qwen3-30B-A3B expert LoRA, two runs that saved their init)

Registered in [`SHARED-BASIS-PREREG.md`](SHARED-BASIS-PREREG.md) with [Amendment 1](SHARED-BASIS-PREREG-AMENDMENT-1.md),
[Amendment 2](SHARED-BASIS-PREREG-AMENDMENT-2.md) (this box) and [Amendment 3](SHARED-BASIS-PREREG-AMENDMENT-3.md) (the
work item, #2200). The box ran from the pushed `registration/shared-basis` branch at `3179de20` before #2201 merged it.
#2201 merged as `8c797515`, with the same `bench/shared-basis/` and package tree as the launch commit. The question: do
the experts' LoRA factors share a low-dimensional subspace beyond what independent random subspaces would?

**No pilot is licensed.**
- **The input side:** the learned update to gate_up's input factor (`gu_in_delta`, `A` minus the run's own saved init)
  is shared across experts beyond chance in **16 of 16 layers on both runs**. But it is far below usable: the best
  16-direction shared basis holds a median **0.124** (run Q1) and **0.134** (Q2) of a typical expert's update, against
  the registered 0.50.
- **The output side:** down's `B` columns (`dn_out`) clear the registered margin in only 1 of 16 layers on each run, so
  P1 and P6 are FALSIFIED and the side reads NULL_RESULT. Its overlap still beats the isotropic null at the smallest p
  the draws can give in every layer. But the excess, a median +0.017, is about half the smallest the OLMoE read's
  primaries showed (+0.033) and a third of the 0.05 margin.

**The run.**
- **Box:** one rented RTX 5090 (32,607 MiB, driver 615.71.09) on an AMD EPYC 7713 host, 128 logical CPUs visible
  (`forensics.txt`).
- **Code:** experts4bit-qlora 0.58.1 at `3179de20`, grouped-nf4-gemm 0.51.0 at `30adb1bf`, torch 2.8.0+cu128,
  transformers 5.18.0 (each training receipt's `versions`). The tripwire checked the installed commits and the pinned
  bytes of `sb_analyze.py` and `sb_train.py`.
- **Model:** Qwen3-30B-A3B at `ad44e777`, bf16 compute, its NF4 arena baked on the box (6,144 rows, 16.3 GB, 118 s).
  The read covers 16 of its 48 MoE layers (0, 3, …, 45).
- **Runs:** Q1 (seed 42) and Q2 (seed 43), 1,000 steps each on disjoint Alpaca text (8 x 128 tokens per step),
  adapters at r = 8 in fp32 over bf16 compute, on e4b's hybrid training path. Snapshots: Q1 after steps 0, 100, 300
  and 1,000; Q2 after steps 0 and 1,000. Each snapshot is 1,258,313,808 B (314,572,800 fp32 numbers plus the header).
  All six stayed on the box; their sha256 are in the training receipts.
- **Timeline:** 2026-12-16, 14:35:31Z to 16:06:28Z.
  - The fetch took 6 minutes. Q1 trained from 14:45:15Z, Q2 from 15:15:48Z.
  - Q1's 16 analysis processes ran while Q2 trained, and Q2's 8 after it. Each took 868 to 1,097 s, single-threaded.
  - `SB done: 4 of 4 readings, 0 failed processes` (`summary.txt`).
- **Cost:** USD 1.888 actual, against Amendment 2's worst case of USD 4.60 and the owner line on #2200. The cost and
  the teardown proof are in the launcher's receipt, which is only in the receipt store.

Receipts: [`receipts/sb-qwen-5090-1/`](receipts/sb-qwen-5090-1/README.md).

## The predictions

| id | prediction | cells | measured | verdict |
|---|---|---|---|---|
| P1 | `dn_out` is DETECTED | Q1 | DETECTED in 1 of 16 layers | **FALSIFIED** |
| P2 | raw `gu_in` is NOT_DETECTED | Q1 | NOT_DETECTED in 16 of 16 | HELD |
| P3 | `gu_in_delta` is DETECTED | Q1 | DETECTED in 16 of 16 | **HELD** |
| P4 | `gu_out` and `dn_in` are NOT_DETECTED | Q1, each side | NOT_DETECTED in 16 of 16, both sides | HELD |
| P5 | Q1's and Q2's labels agree in at least 90 % of cells | Q1~Q2 | 64 of 64 (`gu_out`, `dn_out`, `gu_in_delta`, `dn_in_delta`) | HELD |
| P6 | `dn_out` is DETECTED on the second run | Q2 | DETECTED in 1 of 16 layers | **FALSIFIED** |

**Outcomes** (Amendment 2's rules, in order):
- **`dn_out`: NULL_RESULT** (rule 4). It is NOT_DETECTED in 15 of 16 layers on both runs, and P4 and P5 HELD.
- **`gu_in_delta`: SHARED_NOT_LICENSED** (rule 3). P3 is HELD and the side is DETECTED on Q2. Rule 2 fails because no
  layer is USABLE on Q1, and none on Q2 either.
- **No licence.**

The reading is a reading (`reading` true in `verdicts.json`): all four outputs, each with its 16 layers and its sides,
bound to their runs' snapshots and inits, at the registered draws and steps. Every expert was counted in every layer of
both 1,000-step readings, except one layer of Q2 with 127. Every cell passed the power check.

## Each side at step 1,000

Medians over the 16 layers, with ranges.
- **Excess:** `F(2r)` minus its null's 0.99 quantile, for the weighted statistic (b) and the unweighted (b′). The
  registered bar is 0.05.
- **Capture:** the median expert's share of its own energy in the best 16-direction shared basis. USABLE needs 0.50.
- **Pairwise:** the median mean squared cosine between experts, as a multiple of what random subspaces give (`r / n`).

| run | side | labels | `F(2r)` | excess (b) | excess (b′) | capture at 2r | pairwise, x chance |
|---|---|---|---|---|---|---|---|
| Q1 | `gu_in_delta` | 16 DETECTED | 0.179 [0.138, 0.263] | +0.088 [+0.058, +0.107] | +0.066 [+0.050, +0.081] | 0.124 [0.102, 0.158] | 3.42 [2.64, 4.31] |
| Q2 | `gu_in_delta` | 16 DETECTED | 0.183 [0.141, 0.275] | +0.088 [+0.062, +0.122] | +0.067 [+0.050, +0.087] | 0.134 [0.102, 0.158] | 3.49 [2.55, 4.42] |
| Q1 | `dn_out` | 1 DETECTED, 15 NOT | 0.069 [0.066, 0.132] | +0.017 [+0.015, +0.061] | +0.017 [+0.015, +0.046] | 0.057 [0.048, 0.093] | 1.29 [1.19, 1.77] |
| Q2 | `dn_out` | 1 DETECTED, 15 NOT | 0.068 [0.065, 0.137] | +0.018 [+0.016, +0.068] | +0.017 [+0.015, +0.050] | 0.058 [0.045, 0.103] | 1.30 [1.20, 1.84] |
| Q1 | `dn_in_delta` | 16 NOT | 0.089 [0.080, 0.141] | −0.001 [−0.001, −0.000] | −0.000 [−0.001, −0.000] | 0.054 [0.040, 0.065] | 0.99 [0.99, 1.00] |
| Q2 | `dn_in_delta` | 16 NOT | 0.089 [0.082, 0.176] | −0.001 [−0.001, −0.000] | −0.000 [−0.001, −0.000] | 0.052 [0.044, 0.060] | 0.99 [0.99, 0.99] |
| Q1 | `gu_in` (raw `A`) | 16 NOT | 0.043 [0.043, 0.043] | −0.000 [−0.000, −0.000] | −0.000 [−0.000, −0.000] | 0.043 [0.042, 0.044] | 0.99 [0.99, 0.99] |
| Q1 | `gu_out` | 16 NOT | 0.063 [0.060, 0.097] | −0.000 [−0.001, +0.000] | −0.000 [−0.000, −0.000] | 0.038 [0.026, 0.045] | 0.99 [0.99, 0.99] |
| Q1 | `dn_in` | 16 NOT | 0.067 [0.067, 0.068] | −0.000 [−0.001, −0.000] | −0.001 [−0.001, −0.000] | 0.067 [0.066, 0.068] | 0.99 [0.98, 0.99] |

Q2's `gu_in`, `gu_out` and `dn_in` have the same medians as Q1's to the third decimal, all 16 NOT_DETECTED.

- **`gu_in_delta`:**
  - Every layer of both runs clears the margin on both statistics, at p = 1/201, the floor of the 200 draws. Pairs of
    experts overlap a median 3.4 times as much as random subspaces would (2.6 to 4.4 across layers and runs).
  - But 16 directions capture about an eighth of a typical expert's update. The pooled energy (`F(2r)`) has a median
    under a fifth, and at most 0.275 in any layer.
  - The update itself is small: `‖A − A0‖ / ‖A0‖` is a median 0.043 on both runs, and almost every entry moves (the
    median unchanged share is 4.8e-7 on Q1).
- **`dn_out`:**
  - Every layer of both runs beats its null at p = 1/201, so the overlap is not chance.
  - Only layer 0 clears the 0.05 margin, on both runs (+0.061 and +0.068). Elsewhere the excess is +0.015 to +0.030.
  - The OLMoE read's primaries had +0.033 to +0.079 (bf16 OLMoE adapters read on a CPU, pull request #2206).
- **The expert-coordinate sides** (`gu_out`, `dn_in`, `dn_in_delta`) and raw `A` sit at their nulls, as registered.
  Raw `A` is its random init at this scale of motion.

## The trajectory over Q1's steps (descriptive, no bar)

From `verdicts.json`'s `trajectory` (medians are 0.5 quantiles, interpolated).

| step | side | labels | `F(2r)` | excess (b) | excess (b′) | capture at 2r | relative motion of `A` |
|---|---|---|---|---|---|---|---|
| 100 | `gu_in_delta` | 16 DETECTED | 0.230 | +0.110 | +0.082 | 0.136 | 0.0171 |
| 300 | `gu_in_delta` | 16 DETECTED | 0.188 | +0.087 | +0.068 | 0.127 | 0.0342 |
| 1,000 | `gu_in_delta` | 16 DETECTED | 0.179 | +0.088 | +0.066 | 0.124 | 0.0433 |
| 100 | `dn_out` | 1 DETECTED | 0.092 | +0.032 | +0.027 | 0.061 | |
| 300 | `dn_out` | 1 DETECTED | 0.075 | +0.020 | +0.019 | 0.056 | |
| 1,000 | `dn_out` | 1 DETECTED | 0.069 | +0.017 | +0.017 | 0.057 | |
| 100 | `dn_in_delta` | 16 NOT | 0.118 | −0.001 | −0.000 | 0.043 | 0.0170 |
| 300 | `dn_in_delta` | 16 NOT | 0.091 | −0.001 | −0.000 | 0.054 | 0.0339 |
| 1,000 | `dn_in_delta` | 16 NOT | 0.089 | −0.001 | −0.000 | 0.054 | 0.0430 |

The shared part is largest early, then settles. The `gu_in_delta` excess falls from +0.110 at step 100 to +0.087 at
step 300 and holds there; the `dn_out` excess falls from +0.032 to +0.017. At step 100, 121 to 128 experts per layer
had both `B` factors non-zero, the registered eligibility; from step 300 on, all 128. None of this carries a bar or licenses anything.

## Training, recorded with no bar

| run | loss, first step / mean of the last 10 | median step | training peak allocated | text |
|---|---|---|---|---|
| Q1 | 2.003 / 1.078 | 1.723 s | 28,256,221,696 B (26.32 GiB) | rows 0 to 7,999: 1,024,000 tokens from 5,236 examples |
| Q2 | 2.492 / 1.143 | 1.761 s | 28,421,494,784 B (26.47 GiB) | rows 8,000 to 15,999: 1,024,000 tokens; the cut read through 10,464 examples |

- **The step:** at 1.72 s it is slower than HTG's 1.085 s on random ids with bf16 adapters. Q2's steps ran beside
  Q1's 16 analysis processes, so they are not comparable with Q1's.
- **The peak** sits 3.6 GiB above HTG's 22.75 GiB. Amendment 2 estimated about 25 GiB.
- **Trainable:** 314,572,800 numbers, all expert LoRA tensors; the loader had frozen everything else. Each run's
  `enable_hybrid_train` patched 48 modules, and every module took 2,000 training forwards (1,000 steps, each recomputed
  once under gradient checkpointing).

## What it licenses

Nothing. By Amendment 2, `dn_out` is NULL_RESULT and `gu_in_delta` is SHARED_NOT_LICENSED, and no shared-basis pilot
is registered. The two measured rows this read adds to `docs/claims.json` record the findings; neither moves a default.

## What it does not show

- **One model, one recipe, one length.** Qwen3-30B-A3B at r = 8, 1,000 steps of Alpaca, fp32 adapters.
- **Not a frozen or trained shared basis.** Whether training with a shared `A` (or a frozen random one) matches
  per-expert `A` in quality is a different question, not asked here.
- **A null that matches the hidden states' anisotropy.** Experts drawn independently from one anisotropic distribution
  would also beat this null. The input update's shared part may be no more than the common directions of the routed
  hidden states.
- **The adapters are not public.** The snapshots never left the box; their sha256 are in the training receipts, and
  every number here is re-derived from the committed outputs.
