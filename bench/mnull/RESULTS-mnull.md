# MNULL read: Mixtral's gather-order loss gap is within three times what a valid re-rounding of the same gradient makes

Registered in [`MNULL-PREREG.md`](MNULL-PREREG.md) and [Amendment 1](MNULL-PREREG-AMENDMENT-1.md); the work item is
#2238. Both were pushed alone on the protected branch `registration/mnull` before any box. The one box launched from that
branch's head, `754213a0`.

**The question.** On Mixtral-8x7B, HTG's P5 and FRL's part (b) read a loss gap above HTG's 0.01 between the token gather
(`E4B_HYBRID_TRAIN_GATHER=tokens`) and the expert gather (`rows`) over 8 training steps. Mixtral's arms repeat
themselves exactly, so that bar stood beside no null. MNULL adds the null, and asks whether the gather-order gap is more
than a valid rounding change of the same kind and size makes.

**Three arms, on FRL part (b)'s kit, model, fixture, steps and seeds, on one L40S:**
- **A:** the expert gather, stock (FRL's arm R);
- **B:** the token gather (FRL's arm T);
- **N:** the expert gather with the MoE input gradient's fold rounded once.

N is the correctly rounded bf16 value of the four-term sum (`p0 + d0 + p1 + d1`, the projection's and the delta's
gradients for a token's two slots) that A and B each round in two steps. It runs none of the token gather's code.
`g_X(s)` is the largest absolute gap over the 8 steps between arm X's and arm A's losses at seed `s`, first draws, and
`G_X` its median over the seeds.

**P1 reads HELD, P2 HELD, P3 REPORTED.**
- **All four gates pass.** G1: arm A's 24 losses are FRL's arm-R losses exactly, and arm B's are FRL's arm-T losses
  exactly. G2: every arm repeats itself. G3: B and N are backward-only changes. G4: N has the gather order's size and is
  a third rounding.
- **Nothing is VOID,** and no process was refused by a binding check.
- **The reducer reproduces the file.** `bench/mnull/mnull_reduce.py`, the copy the box staged, writes the box's
  `mnull_verdict.json` from the receipts committed here, byte for byte under Python 3.11 ([below](#re-deriving-the-verdict)).

## What it means

- **The null moved Mixtral further than the token gather did.** Across the two gather orders the median largest gap is
  `G_B` = 0.0819, FRL's number, measured again. The correctly rounded fold, with expert gather throughout, moves the
  losses by a median `G_N` = 0.1151, and its gaps are larger on every seed (0.1151 / 0.1207 / 0.1037, against
  0.0361 / 0.1011 / 0.0819). P1 needs `G_N >= G_B / 3`, about 0.0273: HELD.
- **A valid re-rounding of that sum alone moves Mixtral beyond HTG's bar.** `G_N` is above 0.01, so P2 reads HELD.
- **Three seeds make this a coarse test.** It tells a gap several times the null's from the null's, and no more. The
  registration estimates that P1 would still read HELD about one time in four if the token gather's gaps were truly
  five times the null's. Here they are smaller than the null's on every seed.
- **No mechanism is claimed.** The divergence grows where Mixtral's loss collapses: from about 12.1 to about 5.5 in eight
  steps on this fixture (Amendment 1). The reading is of that regime only.

## The reading

| seed | `g_B` (B against A) | `g_N` (N against A) | `g_NB` (N against B) | arm A's loss descent, step 1 to 8 |
|---|---|---|---|---|
| 1689 | 0.0361 | 0.1151 | 0.1180 | 6.348 |
| 2711 | 0.1011 | 0.1207 | 0.0604 | 6.643 |
| 3733 | 0.0819 | 0.1037 | 0.0218 | 6.865 |
| **median** | **`G_B` = 0.0819** | **`G_N` = 0.1151** | `G_NB` = 0.0604 | 6.643 |

| | rule | value | verdict |
|---|---|---|---|
| P1 | tested when G2 to G4 pass and `G_B >= 0.03`; HELD if `G_N >= G_B / 3`, FALSIFIED if `G_N < G_B / 4`, UNTESTED between | `G_N / G_B` = 1.405; `G_B / 3` = 0.0273 | **HELD** |
| P2 | HELD if `G_N > 0.01` | 0.1151 | **HELD** |

- **What was known before the box.** The registration declared that, if G1 passed, `G_B` would be FRL's 0.0819 and P1
  would then read HELD at a `G_N` of about 0.0273 or more. Arm B repeated FRL's arm T exactly, so `G_B` is that number.
  The new measurement is `G_N`.
- **Where each gap peaks:**
  - `g_N` is largest at step 8 on all three seeds;
  - `g_B` at steps 5, 6 and 8 (as in FRL);
  - in every arm the losses are equal to arm A's at steps 1 and 2, and part from step 3.
- **The gap against the descent** (Amendment 1, reported with no bar): `g_B / D` is 0.57%, 1.52% and 1.19%, and
  `g_N / D` is 1.81%, 1.82% and 1.51%.

## The gates

| gate | what it checks | read |
|---|---|---|
| G1 | arm A's first-draw losses equal FRL's `frl-step-mixtral-l40s-1` arm-R losses, as float64 values | all 24 equal; arm B's equal FRL's arm T too (reported) |
| G2 | every arm's second draw of seed 1689 is within 0.01 of its first at every step | A, B and N each repeat exactly (gap 0) |
| G3 | B's and N's losses at steps 1 and 2 equal A's, and their adapter gradients after step 1 are A's bytes | yes on every seed: 128 of 128 gradients and adapters equal after step 1 |
| G4 | the shadow's counts: zero at the warm step and step 1; over steps 2 to 8, `1/3 <= n_AN / n_AB <= 3` and `n_BN / n_AB >= 1/4` | zero rows held; `n_AN / n_AB` = 0.823, `n_BN / n_AB` = 0.602 |

- **G1 passed**, so the verdicts apply to the gap HTG and FRL reported on Mixtral and the L40S. The box was another
  host (AMD EPYC 9474F, driver 615.71.09) than FRL's (Intel Xeon Platinum 8558, driver 595.91.07), and reproduced FRL's
  arms bit for bit.
- **G4's counts**, pooled over steps 2 to 8, the 32 layers and the three seeds, are of the expert path's input gradient
  (4,194,304 elements per layer and step). Arm A's rounding and the null's differ in 924,059,186 elements, A's and the
  token gather's in 1,123,065,279, and the token gather's and the null's in 676,404,348.

## P3, reported

- **Losses and gaps** at every step, for every arm and draw: `numbers.P3.losses` and `numbers.P3.gaps_per_step`.
- **Route counts against arm A** (decisions whose top-2 set differs, of 32,768 per step):
  - none at steps 1 and 2 for B or N;
  - at step 3, 638 to 770;
  - at step 8, 1,695 / 1,882 / 1,977 for B, and 1,940 / 1,875 / 1,971 for N (seeds 1689, 2711, 3733).
- **The shadow, per step** (every seed):
  - at the warm step and step 1 every count is zero;
  - from step 2, arm A's rounding and the null's differ in 32% to 33% of the expert path's input-gradient elements, A's
    and the token gather's in 39% to 40%, and the token gather's and the null's in 23% to 25%;
  - in relative L2, A-N is 0.0027 to 0.0028 and A-B 0.0031 to 0.0034 at every step;
  - the RMS ratio of the delta's gradient to the projection's, `d / p`, grows from 0.032 to 0.037 at step 2 to between
    0.07 and 0.15 by steps 6 to 8.
- **The post-hook's hashes:**
  - after step 1, all 128 adapter gradients and all 128 adapters of B and of N equal A's, on every seed;
  - after step 2, only 4 of 128 do: the last layer's four tensors, which no rounded input gradient reaches.
- **Arm N's counts:** 576 forward calls under grad and none under no grad (non-reentrant checkpointing: the forward and
  the recompute, nine steps, 32 layers), and 288 backward calls, on every seed. The kit files' sha256 are the same in
  all twelve processes.

## The box

| box | card | host CPU, logical CPUs visible | launcher start to finish (UTC, 2026-12-17) | USD (worst case) |
|---|---|---|---|---|
| [`mnull-step-mixtral-l40s-1`](receipts/mnull-step-mixtral-l40s-1/README.md) | L40S | AMD EPYC 9474F, 96 | 03:50:37 to 04:43:05 | 0.95 (5.00) |

- **Code:** experts4bit-qlora 0.58.1 at `754213a0`, grouped-nf4-gemm 0.51.0 at `30adb1bf`, torch 2.8.0+cu128,
  transformers 5.18.0, bitsandbytes 0.50.2. The launch commit's package tree, `5df6e60c`, is `main`'s, unchanged since
  `95748d1c`.
- **Registered first:** `registration/mnull` was created with the registration alone (`ea3b3d58`, 03:39:30Z). It then
  took the kit (`55ae0b25`, 03:44:21Z), Amendment 1 alone (`bb53b215`, 03:45:26Z) and the reducer's descent table
  (`754213a0`, 03:48:07Z), all on 2026-12-17 (GitHub's record of the branch).
- **The owner line** is on #2238 (03:50:22Z), worst case USD 5.00. `registration.json` names
  `bench/mnull/MNULL-PREREG.md` as `pushed` on that branch.
- **The kit in this pull request** is that branch's, byte for byte. It rides with these receipts, so that the
  registration, the kit and the reading reach `main` together.

## Re-deriving the verdict

`python bench/mnull/mnull_reduce.py <a copy of the box's directory>` writes `mnull_verdict.json`.

- **Under Python 3.11** (the box's, and CI's), on any platform, it writes the committed file byte for byte (sha256
  `616fbf80...`), and its stdout equals `logs/reduce.log`.
- **Under Python 3.12 and later**, `sum()` over floats is compensated. The last digit of 15 descriptive floats therefore
  moves: the per-step `rel_l2_A_N`, `rel_l2_A_B` and `rms_d_over_p` under `numbers.P3.shadow`. Every verdict, gate and
  graded number is the same.
  - This was checked on macOS with Python 3.14 and on Linux with Python 3.12, and the same 15 floats move on both.
  - With a left-to-right `sum()` put into the reducer, both write the committed bytes. So the cause is the Python
    version, not the platform.
- **The test:** `tests/test_mnull_results.py` runs the re-derivation both ways. Under Python 3.11 it requires the bytes.

A separate script, not the reducer, recomputed `g_B`, `g_N`, `g_NB`, the descent, the repeats and the step-8 route
counts from the receipts, and agrees.

## What it licenses

In the registration's words (`MNULL-PREREG.md`, "What a result licenses, and what it does for #2205"), with G1 passing:

- **P1 HELD:**
  - Licensed: "On Mixtral-8x7B and this L40S, over 8 steps on random token ids, a valid rounding change of the gather
    order's kind and size, made without the token gather, moves the losses at least a third as far from expert gather's
    as the token gather does. With G1 passing, the gather-order gap HTG and FRL read on Mixtral is no more than three
    times what such a change makes. About one reading in four would still say this if the token gather's gaps were
    truly five times the null's (above)."
  - For #2205's Mixtral note: "The note may say that on Mixtral the 8-step losses under `tokens` part from those under
    `rows` by no more than three times what a different valid rounding of the same gradient does, citing this lane's
    `G_B` and `G_N`, and that the gap is therefore no evidence of a token-gather defect."
  - Not licensed: "That the token gather is correct (HTG's Level 1 and P1 to P4 carry that); that the two gaps are
    equal; other families, cards, fixtures or longer training; training quality; any rounding change at another site."
- **P2 HELD:**
  - Licensed: "On Mixtral-8x7B and this L40S, two valid roundings of the same backward sum part in 8-step loss by more
    than HTG's 0.01, so a loss gap above that bar on Mixtral cannot by itself tell the token gather from a valid
    rounding change."
  - For #2205's Mixtral note: "The note may say that HTG's 0.01 bar is below Mixtral's own sensitivity to a valid
    rounding change of that kind."
  - Not licensed: "A new bar for any family; anything about the families where P5 held."
- **Amendment 1** adds to every row's "not licensed": "the 4,096-token fixture" and "any fixture or text batch on which
  the loss falls less steeply over the 8 steps."
- **P3** reads REPORTED; the licence table gives it no row.

| box | reading | what it licenses |
|---|---|---|
| `mnull-step-mixtral-l40s-1` | P1 HELD, P2 HELD, G1 passing | the two licences above, for Mixtral-8x7B on an L40S at 1,024 random token ids over 8 steps |

No gate, default or code moves here. The licence is the text #2205's Mixtral note may use, and no wider.

## What it does not show

- **Why the gap grows.** No mechanism is claimed. P3's counts and Amendment 1's descent table are descriptions.
- **That the token gather is correct.** HTG's Level 1 tests and its P1 to P4 carry that. A defect of rounding size would
  not be told apart by this test.
- **That the two gaps are equal.** The null's gaps are larger here; with three seeds the test cannot resolve a 50%
  difference.
- **Other regimes.** One card (Ada), one family, 1,024 random token ids, eight steps, three seeds, all experts in VRAM,
  and no deterministic mode. It says nothing about the 4,096-token fixture, text batches, the H100 NVL (where FRL's `G_b`
  was under the 0.03 gate), longer training or training quality.
- **Any other rounding site.** The null is one re-rounding of one sum, the MoE input gradient's fold.

## Where each number comes from

- **The verdicts and gates:** `receipts/mnull-step-mixtral-l40s-1/mnull_verdict.json` (`verdicts`, `gates`,
  `run_void`, `licence`, `numbers`), written on the box by `bench/mnull/mnull_reduce.py`.
- **`g_X`, `G_X`, the repeats and G3's losses:** `losses` in `receipts/step_{A,B,N}_<seed>_<draw>.json`.
- **G1:** the reducer's `FRL_R` and `FRL_T`. These are the losses of FRL's `step_{R,T}_b_<seed>_1.json` on the
  `frl/results` branch (#2233, at `a807294c`). Their sha256 and the constants' digest are in the registration.
- **G3's gradients and the post-hook's hashes:** `frl.mnull.step_hashes` in each receipt.
- **G4 and the shadow:** `frl.mnull.null.shadow` in the three `step_N_<seed>_1.json` receipts, and the reducer's
  `gates.G4` and `numbers.P3.shadow`.
- **The route counts:** `frl.top_k_sets` in each receipt, and `numbers.P3.route_diffs_vs_A`.
- **The descent:** `numbers.P3.descent`.
- **The box:** `forensics.txt`, the process logs' `host CPUs` line, `summary.txt` and `outer.log`.
- **Push times:** GitHub's record of `registration/mnull`. **The owner line:** #2238.
- **Cost, launch-to-finish times, the launcher's status and teardown:** the launcher's receipt, which is only in the
  receipt store.
