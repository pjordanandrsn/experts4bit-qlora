# XN3 read: at 12 draws an arm, `moe_group = 2` raises the held-out loss by a real amount that cannot be placed against the 0.02 bar; `g = 4` is unresolved

Registered in [`XN3-PREREG.md`](XN3-PREREG.md), with [Amendment 1](XN3-PREREG-AMENDMENT-1.md); the work item is #2253. The
registration was pushed alone on the protected branch `registration/xn3` (`84ed3f66`) before the kit and before any
box, and Amendment 1 was pushed alone (`079a315e`) before the spare existed. The lane changes no package code: it
re-draws lane XMB's held-out check (N3) on `layer_major_step(..., moe_group=g)` (#2246) as `main` ships it.

**The question.** XMB read `g = 2` NUMERICS_FALSIFIED on N3 alone, with two draws an arm: `g = 2`'s held-out loss after 34
steps was 0.0216 above `g = 1`'s against a bar of 0.02, while `g = 4`'s was 0.0028 below it
([`RESULTS-xmb.md`](../xmb/RESULTS-xmb.md)). With 12 draws at each `g` in {1, 2, 4}, same recipe, same start: is
`g = 2`'s gap real, and is it beyond the bar? Does `g = 4`'s hold? Do the two `g` differ?

**The reading is the spare's, `xn3-5090-2`: READ.** The answer to #2253 is REAL_UNSIZED.
- **`g = 2` against `g = 1`: SHIFT_UNSIZED.** The mean held-out loss is 0.0142 higher at `g = 2` (standard error 0.0067,
  95% interval 0.0004 to 0.0280). The interval excludes zero, so the gap is real; its upper end is past the 0.02 bar and
  its lower end is far below it, so the gap is placed neither within the bar nor beyond it.
- **`g = 4` against `g = 1`: UNRESOLVED.** The mean held-out loss is 0.0109 higher at `g = 4` (standard error 0.0074, 95%
  interval -0.0044 to 0.0262). The interval includes zero and reaches past the bar, so XN3 can say neither that `g = 4`
  moves the held-out loss nor where a move would sit against the bar.
- **`g = 4` against `g = 2`: NOT_DISTINGUISHED** (difference 0.0033, 95% interval -0.0101 to 0.0166).
- **The direction, plainly:** both grouped settings ended with a higher mean held-out loss than `g = 1`; at `g = 2` the
  interval excludes zero, at `g = 4` it does not.
- **XMB's two-draw figure at `g = 4` is not borne out.** XMB's N3 held there with `g = 4` 0.0028 below `g = 1`. Over 12
  draws `g = 4` is 0.0109 above, and its interval runs from -0.0044 to 0.0262: it cannot say the gap is within 0.0028, or
  within 0.02. XMB's verdicts stand as XMB's rule read them; this file adds a reading beside them.
- **The first box, `xn3-5090-1`, is VOID** by the registration's launch clause, as Amendment 1 records: `main`'s package
  tree moved while it ran. Its numbers are reported [beside the spare's](#the-void-box), not read.
- **The reducer reproduces both verdicts.** `bench/xn3/xn3_reduce.py`, the copy each box staged, writes each box's
  `verdict.json` from the receipts committed here, byte for byte ([below](#re-deriving-the-verdicts)).

## The reading (`xn3-5090-2`)

The held-out loss after 34 steps, per draw in round order (rounds 1 to 12):

| `g` | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | mean | sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `g = 1` | 1.0869 | 1.0632 | 1.0770 | 1.0599 | 1.0929 | 1.0590 | 1.0610 | 1.0762 | 1.0425 | 1.0771 | 1.1077 | 1.0521 | 1.07128 | 0.01853 |
| `g = 2` | 1.0839 | 1.1054 | 1.0797 | 1.0929 | 1.0825 | 1.0963 | 1.0685 | 1.0968 | 1.0753 | 1.0957 | 1.0919 | 1.0569 | 1.08547 | 0.01380 |
| `g = 4` | 1.0789 | 1.0698 | 1.0863 | 1.0723 | 1.0686 | 1.1170 | 1.0705 | 1.1146 | 1.0945 | 1.0682 | 1.0709 | 1.0749 | 1.08221 | 0.01756 |

The contrasts (22 degrees of freedom; `t` = 1.7171 for the 90% interval and 2.0739 for the 95%; bar 0.02):

| contrast | gap | se | 90% interval | 95% interval | EQUIV | BEYOND | SHIFT | reading | `N3_K` |
|---|---|---|---|---|---|---|---|---|---|
| `g = 2` − `g = 1` | +0.0142 | 0.0067 | 0.0027 to 0.0256 | 0.0004 to 0.0280 | no | no | yes | **SHIFT_UNSIZED** | HELD |
| `g = 4` − `g = 1` | +0.0109 | 0.0074 | -0.0017 to 0.0236 | -0.0044 to 0.0262 | no | no | no | **UNRESOLVED** | HELD |
| `g = 2` − `g = 4` | +0.0033 | 0.0064 | | -0.0101 to 0.0166 | | | no | **NOT_DISTINGUISHED** | |

- **Every VOID term passed.** All 36 main records and the warm-up present and readable, no OOM; the pins, the card
  (compute capability 12.0) and the registered recipe record; 48 patched modules, 48 offload handles and 48 layers on
  e4b's reentrant checkpoint in every record; the warm-up's calls at `g` = 1, 2, 4 with both guard readings; every arm
  from the snapshot and within 16 MiB of the memory baseline; 34 steps, a step-0 gradient comparison and a finite
  held-out loss in every arm; stagings 96 at step 0 and 95 after; no grouped dispatch at `g = 1`, 192 dispatches a step
  at `g = 2` and 96 at `g = 4`, each over 384 micro-batch passes; no deterministic-gather call in any main arm.
- **Gross checks (XMB's):** the warm-up guard's grouped losses within a relative 0.00942 of the stock forward's at both
  `g` (bar 1e-2); the step-0 adapter-gradient cosines against `G1-01`'s at least 0.98182 at `g = 2` and 0.98253 at
  `g = 4` (bar 0.9). Neither `g` is GROSS_FAIL.
- **`N3_K`**, XMB's rule at 12 draws (`|gap| <= 0.02`), holds at both `g`. The registration reports it beside the
  reading, never in its place: the intervals reach past the bar.
- **The non-monotonic pattern #2253 named is not supported.** `g = 2`'s mean is further from `g = 1`'s than `g = 4`'s
  (the reducer's `g2_further_from_g1` is true), but the two are NOT_DISTINGUISHED, and the registration supports the
  pattern only with DIFFER.
- **Independence.** The Spearman correlation of each `g`'s held-out losses with the round is -0.182 (`g = 1`), -0.280
  (`g = 2`) and -0.035 (`g = 4`), all below 0.6 in size, so no reading is stated as conditional on independence.

### The noise

| | `xn3-5090-2` |
|---|---|
| pooled same-arm standard deviation (33 df) | **0.01676**, 95% interval 0.01352 to 0.02206 |
| each arm's sd, `g` = 1, 2, 4 | 0.01853, 0.01380, 0.01756 (largest over smallest 1.342) |
| the registration's planning value / its estimate from five read pairs | 0.015 / 0.0104 |

The draw-to-draw spread is a little above the planning value, so the intervals are a little wider than the power table
assumed. A draw is one sample of this recipe's run-to-run variation from one fixed start: every draw had the same
snapshot (sha256 `505f1b1c...`), seeds and micro-batches.

### Reported (no reading rests on these)

- **Step 0.** The 12 draws of each `g` have byte-equal step-0 losses, and the draws of every `g` first part at step 1.
  Step-0 gradients against `G1-01`'s: cosine 0.99992 to 0.99993 and median per-tensor relative difference 0.0148 to
  0.0160 for the other `g = 1` draws; cosine 0.98182 to 0.98200 and 0.3001 to 0.3013 at `g = 2`; 0.98253 to 0.98275 and
  0.2942 to 0.2972 at `g = 4`.
- **The last step's training loss**, mean over 12 draws (range): `g = 1` 1.6942 (1.6857 to 1.7044), `g = 2` 1.7041
  (1.6877 to 1.7172), `g = 4` 1.6978 (1.6874 to 1.7076).
- **The deterministic pair.** With `E4B_TRAIN_DET_GATHER=1`, both `g = 1` draws ran, each counting 384 deterministic
  gathers a step, with no failed check. Their held-out losses are 1.05401 (`D1a`) and 1.07708 (`D1b`): not byte-equal,
  and their step losses part too. So the token gather's atomics are not the only source of the run-to-run variation at
  `g = 1`; another remains, which the registration does not name.
- **Speed.** `S_g`, the median of `G1`'s 12 per-arm medians over the median of `Gg`'s: `S_4` = 1.3599 and `S_2` =
  1.2022 (medians 3.216, 2.675 and 2.365 s a step), against XMB's 1.3211 and 1.2075 on another host.
- **The guards and the untrained loss.** The warm-up's grouped and stock losses are XMB's bytes; the untrained held-out
  loss is 4.2481.

## Against the predictions

| prediction (registered) | reading |
|---|---|
| the pooled sd in [0.007, 0.020], point about 0.012, about 80% | 0.01676, inside, above the point |
| no arm's sd more than twice another's, about 60% | so: 1.342 |
| each `g`'s 12 draws byte-equal at step 0, about 95% | so |
| they part at step 1 for every `g`, about 90% | so |
| Question 1: NOISE about 35%, WITHIN_BAR_SHIFT about 20%, SHIFT_UNSIZED about 15%, BEYOND_BAR about 10%, UNRESOLVED about 15% | **SHIFT_UNSIZED** |
| Question 2: NOISE about 55%, WITHIN_BAR_SHIFT about 15%, SHIFT_UNSIZED about 5%, BEYOND_BAR about 3%, UNRESOLVED about 17% | **UNRESOLVED** |
| Question 3: DIFFER about 35% | NOT_DISTINGUISHED |
| `N3_K` HELD for `g = 2` about 70%, for `g = 4` about 90% | HELD for both |
| the deterministic pair runs both draws, about 90% | so |
| given that, their held-out losses byte-equal, about 30% | not byte-equal |
| every `g`'s round trend below 0.6 in size, about 85% | so: 0.280 at most |
| `S_4` in [1.25, 1.40] and `S_2` in [1.15, 1.27], about 70% each | 1.3599 and 1.2022, both inside |

The answer to #2253 the registration rated most likely, noise against the bar (NOISE or WITHIN_BAR_SHIFT, about 55%), is
not what this box read.

## The void box

`xn3-5090-1` ran the registration and kit from `a1e2d486` (package tree `47e45d01`) on the same host, vast machine
34351. #2261 merged into `main` at 16:53:22Z, while it ran, and moved `main`'s package tree to `5a782e95`. The
registration's launch clause therefore voids it, and Amendment 1 says so; the spare installed `5a782e95` from
`c0e92fee`. The reducer itself read the void box as READ, with no VOID reason. Its numbers, beside the spare's and not in
place of them:

| | `xn3-5090-1` (void) | `xn3-5090-2` |
|---|---|---|
| mean held-out, `g` = 1, 2, 4 | 1.06750, 1.08521, 1.08204 | 1.07128, 1.08547, 1.08221 |
| sd, `g` = 1, 2, 4 | 0.00872, 0.01731, 0.01254 | 0.01853, 0.01380, 0.01756 |
| pooled sd (95% interval) | 0.01333 (0.01075 to 0.01754) | 0.01676 (0.01352 to 0.02206) |
| `g = 2` − `g = 1`: gap, se, 95% interval | +0.0177, 0.0056, 0.0061 to 0.0293: SHIFT_UNSIZED | +0.0142, 0.0067, 0.0004 to 0.0280: SHIFT_UNSIZED |
| `g = 4` − `g = 1`: gap, se, 95% interval | +0.0145, 0.0044, 0.0054 to 0.0237: SHIFT_UNSIZED | +0.0109, 0.0074, -0.0044 to 0.0262: UNRESOLVED |
| `g = 2` − `g = 4` | 0.0032, NOT_DISTINGUISHED | 0.0033, NOT_DISTINGUISHED |
| `D1a`, `D1b` held-out | 1.08098, 1.07312 (not byte-equal) | 1.05401, 1.07708 (not byte-equal) |
| `S_2`, `S_4` | 1.2092, 1.3767 | 1.2022, 1.3599 |

- The two boxes' warm-up guard readings, the snapshot hash and every arm's step-0 losses are the same bits. From step 1
  the draws part, and the boxes' draws differ, as draws of one box do.
- One VOID followed by a READ: the registration's stop rule (two consecutive VOID or HARNESS_ERROR results) is not met.

## The boxes

| box | card | host CPU, logical CPUs visible | launcher start to finish (UTC, 2026-12-17) | USD (worst case) | reading |
|---|---|---|---|---|---|
| [`xn3-5090-1`](receipts/xn3-5090-1/README.md) | RTX 5090, PCIe gen 4 x16 | AMD EPYC 7742, 256 | 15:55:00 to 17:14:38 | 2.118 (3.80) | VOID (Amendment 1) |
| [`xn3-5090-2`](receipts/xn3-5090-2/README.md) | RTX 5090, PCIe gen 4 x16 | AMD EPYC 7742, 256 | 17:20:12 to 18:41:07 | 2.139 (3.80) | READ |

- **Code (the spare):** experts4bit-qlora 0.58.1 at `c0e92fee`, grouped-nf4-gemm 0.51.0 at `30adb1bf` (e4b CI's pin),
  torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2. The launch commit's package tree `5a782e95` is `main`'s,
  since #2261 and at this pull request's base.
- **Registered first** (GitHub's record of `registration/xn3`, 2026-12-17, UTC): the branch was created with the
  registration alone (`84ed3f66`, 14:55:38Z); `main` (#2256) and the kit (`0f068a8e`, `a1e2d486`) followed at 15:39:00Z;
  Amendment 1 alone (`079a315e`) at 17:19:31Z; `main` (#2261) merged in (`c0e92fee`) at 17:19:41Z.
- **The owner lines** are on #2253: 15:54:10Z for `xn3-5090-1` and 17:19:48Z for the spare, each one RTX 5090 at most
  1.00 USD/h, a 2.5 h cap and a worst case of USD 3.80, machines 56838 and 34917 excluded. Together the two boxes cost
  USD 4.257, under the USD 6 the lane was proposed at.
- **No A2000 pre-flight ran;** the kit's CPU tests passed (the first owner line on #2253).
- **The premise** (the layer-major and offload test files at each launch commit) passed 72 of 72 with none skipped on
  both boxes.
- **The kit in this pull request** is `registration/xn3`'s `bench/xn3/` and `tests/test_xn3_kit.py` at `c0e92fee`, byte
  for byte, the same bytes as at `a1e2d486`; both boxes staged the same `xn3_box.py`, `xn3_reduce.py` and `xn3_run.sh`,
  and XMB's and P140's box scripts with their bytes on `main`.
- **The time.** A `g = 1` arm's 34 steps took about 110 s here (about 3.2 s a step), against the registration's 46 s
  and 79 s from XMB's two hosts. Speed reads nothing, and each box finished inside its 2.5 h cap.

## Re-deriving the verdicts

`python bench/xn3/xn3_reduce.py --dir <a box's directory> --out verdict.json` writes the verdict.

- For each box it writes the committed `verdict.json` byte for byte (sha256 `b1e67f71...` for `xn3-5090-2`, `4fb3408d...`
  for `xn3-5090-1`), and its stdout is that box's `summary.txt` `XN3_VERDICT` line. That was checked under Python 3.11 (the
  box's, and CI's), 3.12 and 3.13 on Linux, and under Python 3.15 on macOS.
- **Python's float `sum()` does not move it:** means and standard deviations go through `statistics.fmean` and
  `statistics.stdev`, correctly rounded on every Python, and the one plain `sum()` adds exact rank products.
- **The platform's maths library could, in the interval ends only.** The t and chi-square quantiles run through
  `math.lgamma`, `math.exp`, `math.log` and `math.log1p`. No platform tried moved a byte, but another libm could move
  the `ci90` and `ci95` ends and the pooled standard deviation's `ci95` in their last digits.
- **The test:** `tests/test_xn3_results.py` requires the bytes on Linux, and elsewhere every other value equal and those
  interval ends within 1e-12.

## What it licenses

In the registration's words (`XN3-PREREG.md`, "Consequence, registered now" and "The rule"), for this reading:

- **Question 1, SHIFT_UNSIZED.** The reading "says a difference is real but cannot be placed against the bar". Its
  consequence: "RESULTS records a real gap that cannot be placed against the bar; #2253 stays open with that reading."
  The gap and its interval are [above](#the-reading-xn3-5090-2); #2253 stays open.
- **Question 2, UNRESOLVED.** "UNRESOLVED: recorded." Recorded above. Neither of the question's other consequences
  applies: the one for NOISE or WITHIN_BAR_SHIFT (XMB's `g = 4` N3 HELD standing at 12 draws), nor the one for
  BEYOND_BAR or SHIFT_UNSIZED (an issue asking the maintainer about the held-out clause of XMB's `g = 4` claim row).
- **Question 3, NOT_DISTINGUISHED.** "RESULTS records DIFFER or NOT_DISTINGUISHED. The non-monotonic pattern #2253 named
  (`g = 2` further from `g = 1` than `g = 4` is) is supported only by DIFFER together with `|mean_2 - mean_1| >
  |mean_4 - mean_1|` (the reducer reports that comparison beside DIFFER); otherwise RESULTS says it is not." It is not.
- **No claim row and no STATUS clause from XN3.** "**No reading** moves a default, a gate or a registered claim." None of
  the consequences for this reading grants a claim row, a STATUS clause or a README sentence, so this pull request adds
  none on XN3's licence.
- **XMB is not re-read.** "XMB's verdicts stand as registered and read. XN3 adds a reading beside them."
- **The void box:** Amendment 1 says "Its numbers are reported beside the spare's, never in their place, and they are not
  read."

| question | reading | what it licenses |
|---|---|---|
| 1, `g = 2` against `g = 1` | SHIFT_UNSIZED | a real gap of +0.0142 (95% interval 0.0004 to 0.0280) on this recipe from one fixed start, not placed against 0.02; #2253 stays open |
| 2, `g = 4` against `g = 1` | UNRESOLVED | the interval, recorded |
| 3, `g = 2` against `g = 4` | NOT_DISTINGUISHED | that the non-monotonic pattern is not supported |

No default moves. `moe_group` stays opt-in, default 1.

## XMB's text on `main`

- **`docs/STATUS.md`, by a maintainer ruling, not by XN3's licence.** The ruling is on #2272, the registration's channel
  for questions about XMB's `g = 4` held-out clause. It replaces STATUS's "with the held-out loss within 0.0028", the
  difference of two two-draw means, with XMB's licensed wording (within XMB's 0.02 bar on its two draws) and a pointer
  to this file's 12-draw reading at `g = 4`. The 1.321× and the 0.55 GiB stand. AGENTS.md: "a correction replaces the
  wrong sentence rather than adding a qualifier."
- **XMB's claim row is unchanged.** `e4b.train.xmb.moe-group-4.layer-major-offload.qwen3.5090.2026-12-17` keeps its
  value, verdict and notes: XMB's own rule read LICENSED, and the registration's one consequence that names that row
  (for BEYOND_BAR or SHIFT_UNSIZED at `g = 4`, which this box did not read) says "XN3 does not change that row".
- **The README is unchanged.** Its layer-major bullet already says "within 0.02", XMB's licensed wording.
- **`RESULTS-xmb.md` is unchanged.** It is XMB's record of XMB's reading.

## What it does not show

- **Why.** The registration does not ask "why a gap exists, if one does", and "XN3 can say whether the means differ, not
  why." Each `g` also changes step 0's arithmetic deterministically (cosine about 0.982 against 0.99993 for another
  `g = 1` draw), so "A real gap would then not by itself say that two-micro-batch groups train worse."
- **Over seeds or data orders.** Every draw started from the same snapshot, seeds and micro-batches; the spread is this
  recipe's run-to-run variation from one fixed start, which may be narrower than a spread over seeds.
- **Where `g = 2`'s gap sits against 0.02**, or whether `g = 4` has a gap at all.
- **Longer training, other models, cards, recipes or `g`, or a default.** One card class (RTX 5090), one model
  (Qwen3-30B-A3B), P140's recipe and data, 34 steps, `g` = 1, 2 and 4.

## Context (not this lane's reading)

- **XFR** (`bench/xfr/RESULTS-xfr.md`, on `main`): on the same model, card and step-0 fixture, lane FRL's fp32 router
  removed about 95% of the route flips grouping causes (168 against 3,387 at `g = 4`) and the step-0 loss gap at `g = 4`
  fell from 0.0094 to 0.0016. That is context only: XN3 asked nothing about the router, and its registration licenses no
  account of why the held-out loss moved.
- **XMB** (`bench/xmb/RESULTS-xmb.md`): `g = 4` LICENSED for speed with N3 HELD at two draws an arm (gap -0.0028);
  `g = 2` NUMERICS_FALSIFIED on N3 alone (gap 0.0216).

## Where each number comes from

- **The verdicts:** `receipts/<box>/verdict.json`, written on the box by `bench/xn3/xn3_reduce.py`.
- **Held-out losses, step losses, stagings, engagement counts, step-0 comparisons, the deterministic pair and step
  times:** `arm_<tag>.json` (`steps`, `heldout`), as summarized in `verdict.json`'s `heldout` and `reporting`.
- **The warm-up, the guards, the untrained held-out loss, the load:** `warmup.json`, and `summary.txt`'s `XN3_LOAD` and
  `XMB_WARMUP` lines.
- **The box:** `summary.txt`, `outer.log`, `logs/box.log` and `forensics.txt`.
- **Push times:** GitHub's record of `registration/xn3`. **The owner lines:** #2253. **The ruling on STATUS:** #2272.
- **Cost, launch-to-finish times and teardown:** the launcher's receipts, which are only in the receipt store.
