# LIN50 — Does a smaller Gaussian draw help rank 2 more than rank 8 in a short nightly retrain?

Registered for #2316, the separate follow-up to [LIN](../lin/RESULTS-lin.md) (#2242 item 1, #2254).
This commit contains only the protocol. No measurements or paid work have been authorized.
A positive result would justify proposing a preset for **fresh** rank-2 adapters on this exact recipe.
It changes no defaults, existing weights, explicit choices or claims.

## Why this comparison

Every LIN arm had its lowest sampled validation loss at step 50. Its registered step-200 advantage at
rank 2 reversed at ranks 8 and 16. LIN50 asks about a native 50-step schedule and the checkpoint a
nightly job would keep. LIN's step 50 had 20 warmup steps. Here warmup lasts five. The effect of the
schedule alone cannot be identified by comparing the studies. The [correction](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2242#issuecomment-7879528898)
stands. The two-step clip ratios left LIN P2 and P3 untested. Clipping here is descriptive.

## Fixed experiment

One H100 NVL, twelve fresh processes, one per cell. N means `normal` (A standard deviation 1/r).
F means `fanin_normal` (A standard deviation 1/sqrt(3 times the matrix input width)).
Both set B to zero. Apply the draw to all 40 expert modules and 40 attention adapters.
Keep the Gaussian family fixed. No selection between different fan-in distributions.

| Seed | First | Second | Third | Fourth |
| --- | --- | --- | --- | --- |
| 3 | 2 N | 2 F | 8 F | 8 N |
| 4 | 8 N | 8 F | 2 F | 2 N |
| 5 | 2 F | 2 N | 8 N | 8 F |

- Qwen/Qwen3.6-35B-A3B at `995ad96eacd98c81ed38be0c5b274b04031597b0`, LIN's config digest.
  The source is main `6103c00bdee14c4b21c62f6adb70a76d8628478e` plus this lane's bench and tests.
  The launch commit will be the single frozen kit head on `registration/lin50`, containing current main.
  Record its full SHA before launch. Install e4b from that commit (source version 0.60.0,
  package tree `38b158a972dcd2d2c6982ec18da8c70c769a6b50`). The 0.60.0 release predates the draw option.
- Pin grouped-nf4-gemm 0.52.0 at `5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d` (LIN used 0.51.0).
  Its stream memo and compact delta changes can affect time and memory. Compare arms within this lane only.
  Torch 2.8.0+cu128, Triton 3.4.0, transformers 5.18.0, bitsandbytes 0.50.2, datasets 5.2.0.
  If the head or stack must move, document every intervening measured-path change and why the design
  still applies in a separate pre-data amendment. Never amend this file in place.
- Run the package trainer `train.main()` with fresh, resident NF4 experts, compressed absmax,
  bf16 adapters, train experts and attention, frozen router, bf16 attention base, `FAST_TRAIN=1`,
  grouped_mm dgrad, no layer-major, offload, backward prefetch or index cache. Keep LIN's torch
  recurrent fallbacks. Check actual draws, scaling, route and engagement. No OOM backoff.
- Alpha = 2r, LR 2e-4, AdamW (0.9, 0.999), epsilon 1e-8, weight decay 0.01, clip norm 1.
  STEPS 50, cosine with five warmup steps, SEQ 192, padded TOKEN_BUDGET 2048, GRAD_ACCUM 4,
  EVAL_EVERY 10. Same training order and tokenization throughout. No continuation across runs.

## Freeze the data and select before testing

Use the package's Alpaca response-only encoding and arithmetic mean of per-example losses.
Require finite scores for every row, including validation. Freeze the cached dataset before the first
process. Use the same encoded-row digest convention as LIN, storing row counts and SHA-256 for each split.

- Training uses train[:2000], 1,999 encoded rows, SHA-256
  `60dbe083bfcdf72b69e790e8aca14b95d33ca7f018d626b862c95eb7d4e1b5ee`.
- Validation uses train[2000:2064], 64 encoded rows, SHA-256
  `58db0f5d0bc63720330ce350fe4c9b581aadfc03d2b40a97f9ee17bc54978e32`.
- From train[2064:2600] take the first 256 surviving examples in order whose masked prompt tokens
  have not occurred in training, validation or earlier selected test rows. Require exactly 256.
  Freeze these IDs by digest before optimization. A single test digest must hold across all arms.
- Score the untrained model on the test rows as a baseline. Select strictly by validation at steps
  10, 20, 30, 40 and 50, earliest minimum wins. Step 0 and the repeated final evaluation are excluded.
  Verify the saved step, save the checkpoint digest, reload the exact best adapter and check its validation
  loss against the recorded minimum (absolute tolerance 0.0001 nats). Score that adapter once on the
  reserved rows. Record individual test losses for the baseline and winner. Test scores cannot change
  checkpoint choice, training length, thresholds, order or membership. Keep validation curves, clipping,
  actual elapsed time, adapter bytes and peak allocation for diagnosis.

## Decision rule

Three paired seeds are the replicates. For seed s and rank r let d(r,s) = test loss(F) minus test loss(N)
at the selected checkpoints. All means below weight seeds equally. SE(x) = sample SD(x) / sqrt(3)
with denominator 2 in the sample variance. These are engineering thresholds on one task, with no
population-level significance claim. The tests are a conjunction.

1. **Quality.** Every d(2,s) < 0 and every rank-2 F beats its own untrained test mean.
   The mean of d(2) is at most −0.05 nats and strictly below −3 SE(d(2)).
2. **Economics.** Mean test loss of rank-2 F minus rank-8 N is at most +0.01 nats.
   Report the cross-rank peak, trainable parameters, adapter bytes and elapsed times.
3. **Rank interaction.** For the three paired values x(s) = d(2,s) − d(8,s), mean(x) < −3 SE(x).
   A benefit at both ranks without this separation motivates studying a general short-budget recipe.
4. **Cost of the draw.** Within each of the six seed/rank pairs, max/min − 1 must be at most
   0.005 for peak allocated GPU bytes through training and 0.03 for median optimizer step wall time
   over all 50 steps using LIN's synchronized recorder. No averaging away a failed pair.
5. **Integrity.** All twelve complete receipts must bind the one launch, stack, model, path, data,
   seed, rank, draw, schedule, optimizer and checkpoint. Missing, duplicate, malformed, mismatched,
   rehearsal or incomplete evidence, fallback or backoff gives VOID and no recommendation. A nonfinite
   training or evaluation loss is DIVERGED and blocks promotion. Do not discard or replace a bad seed.
   No passing verdict from partial results. Exercise each gate with missing evidence in CPU tests.

Only a complete pass warrants **PROPOSE_R2**. Otherwise keep normal. Report all contrasts and failures.
There is no automatic promotion, generalization to other ranks, hardware or tasks, or inference about
retraining an existing adapter. Consumer-card fit and multi-night retention need separate evidence.

## Launch limits and record keeping

- Preparation costs $0. A future launch requires separate explicit approval, a clean CPU rehearsal,
  a verified registration and stack, a checked budget and a hard deadline. No paid preflight or retry.
  Exclude LIN's timing outlier machine 34917. One H100 NVL at at most $3.50/hour for 7,200 seconds from
  creation plus at most 80 GB at $0.02/GB gives **$8.60 total** including setup and transfer. Refuse
  any plan that could exceed this. Stop at the first failed process or insufficient time. Verify teardown.
- One reading ID `lin50-h100nvl-1`. The shared retry suffixes `-r1` through `-r8` are reserved and
  disabled. No automatic retry. IDs never supply budget or control flow. At most one created box and
  one started box. A refusal at creation costs zero and consumes no ID. A possible orphan keeps its ID.
  NOT_RUN or pre-install refusal consumes the created box and any actual charges, without a start.
  A started box always counts. An unread start is one strike and stops the lane. Two consecutive guard
  refusals would count as a strike under the shared rule. The one-creation cap stops earlier.
- Apply [the shared guard](../common/README.md#guard-fit) before installation. Allow 540 s boot
  (420 s SSH plus 120 s staging), 3,600 s setup, 900 s per process gate and 600 s reserve.
  Static fit is 1.25 × (540 + 3,600 + 900 + 600) = 7,050 s. Require 6,375 s remaining at the
  pre-install check and at least 1,500 s before each process. Bound every process by remaining time
  less reserve. A missed gate leaves the reading incomplete.
- Fetch regular files only, reject links before reading, keep raw receipts, registration, hashes,
  actual spend and teardown evidence. Test closed-lane pins against the frozen commit per
  [the shared rules](../common/README.md#registration-rules-new-lanes). Follow AGENTS.md §10 for
  the single results PR after a reading. No public result or change of default from a rehearsal.
