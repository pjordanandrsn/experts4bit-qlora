# XNF read: under the fp32 router, `moe_group`'s held-out shift reads NOISE at `g = 2` and `g = 4` (VANISHES); the attribution to the router is NOT_SHOWN

Registered in [`XNF-PREREG.md`](XNF-PREREG.md); the work item is #2269. The registration was pushed alone on the
protected branch `registration/xnf` (`564dc34f`) before the kit and before any box. The lane changes no package code: the
dispatch is `layer_major_step(..., moe_group=g)` (#2246) and the fp32 router is lane FRL's bench switch,
`bench/frl/frl_router.py`, both as `main` ships them.

**The question.** Lane XN3 re-drew lane XMB's held-out check with 12 draws an arm and found grouping's held-out loss
above `g = 1`'s under the stock bf16 router. Lane XFR found that FRL's fp32 router removes about 95% of the route flips
grouping causes at step 0. On P140's configuration (Qwen3-30B-A3B, experts offloaded, `enable_fast_train(dgrad=True)`,
one RTX 5090), XMB's recipe of 34 steps from one fixed start: under the fp32 router, does grouping's held-out shift
vanish at `g = 4`, and at `g = 2`? And is that the router's doing, against a bf16-router control on the same box?

**The reading is `xnf-5090-1`'s: READ.**
- **Under the fp32 router, grouping's held-out shift reads NOISE at `g = 2` and at `g = 4`: both answers VANISHES.**
  Read it with the [reported comparison](#reported-no-reading-rests-on-these), which the registration names "a different
  model numerically: REPORTING only": under the fp32 router, `g = 1`'s own held-out loss is 0.0119 above the bf16
  router's `g = 1` (Welch's 95% interval 0.0046 to 0.0193), while the fp32 grouped means (1.07657 at `g = 2`, 1.07447 at
  `g = 4`) sit near the control's `g = 4` mean (1.07336). The gaps close against a higher `g = 1`, not because the
  grouped arms are lower.
  - `g = 4` against `g = 1`: gap -0.0035, standard error 0.0045, 90% interval -0.0112 to 0.0042, 95% interval -0.0128
    to 0.0058.
  - `g = 2` against `g = 1`: gap -0.0014, standard error 0.0046, 90% interval -0.0092 to 0.0065, 95% interval -0.0109 to
    0.0082.

  Neither gap is a shift, and each 90% interval lies inside the 0.02 bar.
- **The bf16 control is READ on all 12 rounds, and it read NOISE too:** `g = 4` against `g = 1`, gap +0.0074, standard
  error 0.0043, 95% interval -0.0015 to 0.0162. Its `SHIFT` does not hold: this box did not show the bf16 router's shift.
- **The interaction at `g = 4` reads REDUCED:** I = 0.0108, standard error 0.0062, 44 degrees of freedom, one-sided 95%
  lower bound 0.0004.
- **The attribution, THE_ROUTER, is NOT_SHOWN.** The registration reads THE_ROUTER only "iff the `g = 4` answer is
  VANISHES, the control's `SHIFT` holds and the interaction is REDUCED", and the control's `SHIFT` does not hold. The
  registration's own note on that outcome: "NOT_SHOWN is therefore not evidence against the router."
- **The reducer reproduces the verdict.** `bench/xnf/xnf_reduce.py`, the copy the box staged, writes `verdict.json` from
  the receipts committed here, byte for byte on Linux ([below](#re-deriving-the-verdict)).

## The reading (`xnf-5090-1`)

The held-out loss after 34 steps, per draw in round order (rounds 1 to 12); `F` is the fp32 router's process, `B` the
bf16 control:

| arm | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | mean | sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `F1` | 1.0849 | 1.0719 | 1.0767 | 1.0912 | 1.0885 | 1.0769 | 1.0719 | 1.0891 | 1.0811 | 1.0630 | 1.0709 | 1.0689 | 1.07793 | 0.00906 |
| `F2` | 1.0862 | 1.0558 | 1.0851 | 1.0817 | 1.0841 | 1.0975 | 1.0789 | 1.0613 | 1.0715 | 1.0871 | 1.0722 | 1.0574 | 1.07657 | 0.01307 |
| `F4` | 1.0775 | 1.0583 | 1.1050 | 1.0714 | 1.0726 | 1.0848 | 1.0729 | 1.0663 | 1.0568 | 1.0772 | 1.0711 | 1.0798 | 1.07447 | 0.01263 |
| `B1` | 1.0552 | 1.0626 | 1.0724 | 1.0638 | 1.0720 | 1.0680 | 1.0703 | 1.0779 | 1.0532 | 1.0597 | 1.0594 | 1.0772 | 1.06598 | 0.00823 |
| `B4` | 1.0654 | 1.0820 | 1.0858 | 1.0836 | 1.0706 | 1.0674 | 1.0621 | 1.0741 | 1.0995 | 1.0697 | 1.0643 | 1.0560 | 1.07336 | 0.01225 |

The contrasts (22 degrees of freedom each; `t` = 1.7171 for the 90% interval and 2.0739 for the 95%; bar 0.02):

| contrast | gap | se | 90% interval | 95% interval | EQUIV | BEYOND | SHIFT | reading | answer |
|---|---|---|---|---|---|---|---|---|---|
| `F4` − `F1` (question 1) | -0.0035 | 0.0045 | -0.0112 to 0.0042 | -0.0128 to 0.0058 | yes | no | no | **NOISE** | **VANISHES** |
| `F2` − `F1` (question 2) | -0.0014 | 0.0046 | -0.0092 to 0.0065 | -0.0109 to 0.0082 | yes | no | no | **NOISE** | **VANISHES** |
| `B4` − `B1` (the control) | +0.0074 | 0.0043 | 0.0001 to 0.0147 | -0.0015 to 0.0162 | yes | no | no | NOISE | |
| `F2` − `F4` (REPORTING) | +0.0021 | 0.0052 | | -0.0088 to 0.0130 | | | no | NOT_DISTINGUISHED | |

The interaction and the attribution at `g = 4`:

| | value |
|---|---|
| I = (mean_B4 − mean_B1) − (mean_F4 − mean_F1) | 0.0074 − (−0.0035) = **0.0108** |
| standard error, degrees of freedom, `t_{0.95}` | 0.0062, 44, 1.6802 |
| 90% interval | 0.0004 to 0.0212 |
| reading | **REDUCED** (I − t se > 0) |
| the control's `SHIFT` | no |
| attribution, question 3 | **NOT_SHOWN** |

- **What the REDUCED reading is made of.** The interaction is the bf16 gap less the fp32 gap. About two thirds of it is
  the control's +0.0074, which is not a shift on this box, and the rest is the fp32 gap's -0.0035, which is NOISE. The
  registration names it "how much the fp32 router shrinks the `g = 4` gap"; with no bf16 shift shown here, it is not
  read as an amount the router removed.
- **Every VOID term passed.** The fp32 process's warm-up and its 36 records present and readable, no OOM or error; the
  pins, the card (compute capability 12.0), the registered recipe record and the same stack in every record; 48 patched
  modules, 48 offload handles and 48 layers on e4b's reentrant checkpoint; the warm-up's calls at `g` = 1, 2, 4 with both
  guard readings; every arm from the snapshot and within 16 MiB of the memory baseline; 34 steps, a step-0 gradient
  comparison and a finite held-out loss in every arm; stagings 96 at step 0 and 95 after; no grouped dispatch at
  `g = 1`, 192 dispatches a step at `g = 2` and 96 at `g = 4`, each over 384 micro-batch passes; no
  deterministic-gather call. **The switch took:** every one of the 48 gates rebound, fp32 logits only, at most 0.0017% of
  a layer's logits exactly bf16 values (bar 1%), the copy's weight the bf16 weight upcast bit for bit, frozen, and the
  routing weights handed on in bf16; TF32 off and precision `highest` at start and at the receipt. **Each arm's router
  calls** were 280, 144 and 76 a layer at `g` = 1, 2, 4, as registered.
- **The control's checks passed:** its warm-up and FRL receipt readable, no gate rebound, TF32 off, the same stack as the
  fp32 process, and all 24 arms complete, so it is READ on 12 rounds. Its deadline did not stop it.
- **Gross checks (XMB's).** The warm-up guard's largest relative difference from the stock forward's losses: 0.00070
  (`g = 2`) and 0.00164 (`g = 4`) under fp32, 0.009420458309198486 at `g = 4` in the control (bar 1e-2). The step-0
  adapter-gradient cosines against the process's first `g = 1` draw: at least 0.99913 (`g = 2`) and 0.99985 (`g = 4`)
  under fp32, 0.98242 at `g = 4` in the control (bar 0.9). No `g` is GROSS_FAIL.
- **Independence.** The Spearman correlation of each arm's held-out losses with the round: -0.524 (`F1`), -0.259 (`F2`),
  -0.112 (`F4`), 0.084 (`B1`), -0.392 (`B4`), all below 0.6 in size, so no reading is stated as conditional on
  independence.

### The noise

| | fp32 process | bf16 control |
|---|---|---|
| pooled same-arm standard deviation | **0.01172** (33 df), 95% interval 0.00946 to 0.01543 | **0.01043** (22 df), 95% interval 0.00807 to 0.01477 |
| each arm's sd | 0.00906, 0.01307, 0.01263 at `g` = 1, 2, 4 (largest over smallest 1.443) | 0.00823, 0.01225 at `g` = 1, 4 |
| the registration's planning value | 0.0133 (95% interval 0.0107 to 0.0175) | 0.0133 |

Both spreads sit below the planning sigma, so the intervals are a little narrower than the power table assumed. A draw
is one sample of this recipe's run-to-run variation from one fixed start: every draw in both processes had the same
adapter snapshot (sha256 `505f1b1c...`), seeds and micro-batches.

### Reported (no reading rests on these)

- **The fp32 router's `g = 1` against the bf16 router's `g = 1`:** the fp32 mean is 0.0119 higher (Welch's 95% interval
  0.0046 to 0.0193, 21.8 degrees of freedom). The registration names this "a different model numerically: REPORTING
  only". It is not a reading on whether the fp32 router trains better or worse.
- **Step 0.** In each process, same-`g` draws have byte-equal step-0 losses and first part at step 1. The fp32 warm-up's
  `g = 1` losses repeat XFR's fp32 stock losses byte for byte, and `B1-01`'s step-0 losses repeat XMB's and XN3's. Step-0
  gradients against the process's first `g = 1` draw: cosine 0.99992 to 0.99993 for the other `g = 1` draws in both
  processes; under fp32, 0.99913 to 0.99916 at `g = 2` and 0.99985 to 0.99986 at `g = 4`; in the control, 0.98242 to
  0.98262 at `g = 4`.
- **The last step's training loss** under fp32, mean over 12 draws (range): `g = 1` 1.6949 (1.6860 to 1.7013), `g = 2`
  1.6979 (1.6903 to 1.7067), `g = 4` 1.7025 (1.6906 to 1.7146).
- **The untrained held-out loss:** 4.2909 under fp32, 4.2481 under bf16.
- **Speed.** `S_g`, the median of `g = 1`'s per-arm medians over `g`'s: under fp32 `S_4` = 1.3676 and `S_2` = 1.2060
  (medians 3.284, 2.723 and 2.401 s a step); in the control `S_4` = 1.3792 (3.362 and 2.438 s). Speed reads nothing.

## Against the predictions

| prediction (registered) | reading |
|---|---|
| the fp32 pooled sd in [0.007, 0.018], about 80% | 0.01172, inside |
| the fp32 pooled sd smaller than the control's, about 60% | not so: 0.01172 against 0.01043 |
| same-`g` draws byte-equal at step 0 in each process, about 95% | so |
| they part at step 1, about 90% | so |
| the fp32 warm-up's `g = 1` losses repeat XFR's bytes, about 90% | so |
| `B1-01`'s step-0 losses repeat XMB's and XN3's, about 90% | so |
| question 1 (`g = 4`): VANISHES about 55%, STAYS about 35%, UNRESOLVED about 5%, GROSS_FAIL or VOID about 5% | **VANISHES** |
| question 2 (`g = 2`): VANISHES about 45%, STAYS about 45%, UNRESOLVED about 5%, GROSS_FAIL or VOID about 5% | **VANISHES** |
| the control: READ with 12 rounds about 45%, READ at 6 to 11 about 35%, UNTESTED about 20% | READ with 12 rounds |
| given READ, the control's `SHIFT` about 60% | no `SHIFT` |
| the interaction: REDUCED about 23%, NOT_SHOWN about 50%, INCREASED about 2%, not read about 25% | REDUCED |
| question 3: THE_ROUTER about 20% | NOT_SHOWN |
| every arm's round trend below 0.6 in size, about 85% | so: 0.524 at most |
| the fp32 `g = 1` mean differs from the bf16 `g = 1` mean (Welch's 95% interval excludes 0), about 35% | so |
| `S_4` under fp32 in [1.25, 1.45], about 70% | 1.3676, inside |

## The box

| box | card | host CPU, logical CPUs | launcher start to finish (UTC, 2026-12-17) | USD (worst case) | reading |
|---|---|---|---|---|---|
| [`xnf-5090-1`](receipts/xnf-5090-1/README.md) | RTX 5090, PCIe gen 4 x16 | AMD EPYC 7742, 256 | 17:46:59 to 19:49:27 | 2.817 (3.80) | READ |

- **Code:** experts4bit-qlora 0.58.1 at `9f125fb5`, grouped-nf4-gemm 0.51.0 at `30adb1bf` (e4b CI's pin), torch
  2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2. The launch commit's package tree `5a782e95` is `main`'s, since
  #2261 and at this pull request's base.
- **Registered first** (GitHub's record of `registration/xnf`, 2026-12-17, UTC): the branch was created with the
  registration alone (`564dc34f`, 17:43:29Z); the kit (`9f125fb5`) followed at 17:45:48Z.
- **The owner line** is on #2269 at 17:46:42Z: one RTX 5090 at most 1.00 USD/h, a 2.5 h cap and a worst case of USD
  3.80, machines 56838 and 34917 excluded. The box was vast machine 34351, the host of both of XN3's boxes.
- **No A2000 pre-flight ran;** the kit's CPU tests passed (the owner line).
- **The premise** (the layer-major and offload test files at the launch commit) passed 72 of 72 with none skipped.
- **The kit in this pull request** is `registration/xnf`'s `bench/xnf/`, `tests/test_xnf_kit.py` and its changelog
  fragment at `9f125fb5`, byte for byte, in its own commit after the registration's. The box staged the same
  `xnf_box.py`, `xnf_reduce.py` and `xnf_run.sh`, and FRL's, XFR's, XMB's and P140's files with their bytes on `main`.
- **The time.** An arm's 34 steps took 96 s on average under fp32 and 99 s in the control. The fp32 process ran from
  17:57:47Z, the control from 19:03:47Z; the control's twelfth round ended inside its deadline (20:01:59Z).

## Re-deriving the verdict

`python bench/xnf/xnf_reduce.py --dir bench/xnf/receipts/xnf-5090-1 --out verdict.json`, the runner's invocation, writes
the verdict.

- On Linux it writes the committed `verdict.json` byte for byte (sha256 `b70e89ab...`), and its stdout is `summary.txt`'s
  `XNF_VERDICT` line. That was checked under Python 3.11 (the box's, and CI's), 3.12 and 3.13.
- **Python's float `sum()` does not move it:** means and standard deviations go through `statistics.fmean` and
  `statistics.stdev`, and the test swaps in a left-to-right `sum()` for the few plain ones and requires the same bytes.
- **The platform's maths library can, in a REPORTING interval only.** On macOS (Python 3.15) the two ends of Welch's
  interval for the fp32 `g = 1` against the bf16 `g = 1` move in their last digits (under 1e-14 relative): its
  fractional degrees of freedom take the t quantile through `math.lgamma`, `math.exp`, `math.log` and `math.log1p`. No
  verdict, answer, interaction or attribution reads that interval.
- **The test:** `tests/test_xnf_results.py` requires the bytes on Linux, and elsewhere every other value equal and the
  interval ends within 1e-12.

## What it licenses

In the registration's words (`XNF-PREREG.md`, "What a result licenses" and "Consequence, registered now"). The rows of
its licence table that this reading meets, verbatim:

| outcome | licence | not licensed |
|---|---|---|
| `g = 4` VANISHES, attribution NOT_SHOWN or UNTESTED | Under the fp32 router no `g = 4` shift is found there, and the gap is inside 0.02. | That the router removed it (the control did not show the bf16 shift on this host, or the interaction did not reach its bound). |
| `g = 2` VANISHES or STAYS | The same as `g = 4`'s first clause, at `g = 2`, without a same-host control. | Anything the `g = 4` rows do not license. |

- **`g = 4`, VANISHES with the attribution NOT_SHOWN.** "Under the fp32 router no `g = 4` shift is found there, and the
  gap is inside 0.02." Not licensed: "That the router removed it (the control did not show the bf16 shift on this host,
  or the interaction did not reach its bound)." Here the first of those happened: the control did not show the bf16
  shift, though the interaction reached its bound.
- **`g = 2`, VANISHES.** "The same as `g = 4`'s first clause, at `g = 2`, without a same-host control." Not licensed:
  "Anything the `g = 4` rows do not license."
- **The power caveat.** The consequence for this reading: "RESULTS records it with the power caveat above; no follow-up
  is opened on it alone." The caveat, in the registration's words: "VANISHES does not mean zero." "VANISHES says: no
  shift is found, and the 90% interval lies inside 0.02;" and "if the fp32 router removes nothing, the `g = 4` answer
  still reads VANISHES 20% of the time". On the attribution: "NOT_SHOWN is therefore not evidence against the router."
- **The row this reading does not meet.** The licence that lets a later pull request cite XNF "when proposing the fp32
  router for `moe_group > 1` training, under its own registration" belongs to the row "`g = 4` VANISHES and THE_ROUTER",
  which this box did not read. This file makes no claim that the fp32 router should be used with `moe_group`; that would
  need a lane of its own.
- **No claim row and no STATUS clause.** "No claim is added to `docs/claims.json` by this document. No reading moves a
  default, a gate or a registered claim." The consequence for this reading grants no claim row, STATUS clause or README
  sentence, so this pull request adds none. XMB's claim row is unchanged.

| question | reading | what it licenses |
|---|---|---|
| 1, `F4` against `F1` | NOISE: VANISHES | under the fp32 router no `g = 4` shift is found on this box, and the gap is inside 0.02 |
| 2, `F2` against `F1` | NOISE: VANISHES | the same at `g = 2`, without a same-host control |
| 3, the attribution at `g = 4` | NOT_SHOWN (the control's `SHIFT` does not hold; the interaction REDUCED) | nothing about whether the router removed a shift |

No default moves. `moe_group` stays opt-in, default 1, and the fp32 router stays a bench switch.

## What it does not show

- **That the router removed a shift.** The bf16 control on this box read NOISE (+0.0074, standard error 0.0043), so the
  box did not show the shift the fp32 router could remove. Not licensed: "That the router removed it (the control did not
  show the bf16 shift on this host, or the interaction did not reach its bound)."
- **A zero gap.** The licence table's first row lists "A zero gap; any default;" among what even the strongest reading
  does not license, and this reading is weaker than that row.
- **That the fp32 router trains as well as the bf16 router.** The fp32 `g = 1` mean sits 0.0119 above the bf16 `g = 1`
  mean on this box, which the registration reports as "a different model numerically: REPORTING only".
- **Other models, recipes, steps, seeds, cards or `g`.** One card class (RTX 5090), one model (Qwen3-30B-A3B), P140's
  recipe and data, 34 steps from one fixed start, `g` = 1, 2 and 4.

## Context (not this lane's reading)

- **XN3** (#2253; its results are in pull request #2276): on vast machine 34351, the host this box ran on, under the
  stock bf16 router at 12 draws an arm, its spare read the held-out loss +0.0142 above `g = 1` at `g = 2` (SHIFT_UNSIZED)
  and +0.0109 at `g = 4` (UNRESOLVED); its void first box read +0.0177 and +0.0145, which were XNF's planning input. This
  box's bf16 control read +0.0074 at `g = 4`. The registration reports XN3's gaps beside XNF's as "cross-host, never a
  reading", and no account of the difference is offered here.
- **XFR** (`bench/xfr/RESULTS-xfr.md`, on `main`): on the same model, card and step-0 fixture, the fp32 router removed
  about 95% of the route flips grouping causes (168 against 3,387 at `g = 4`), and the step-0 loss gap at `g = 4` fell
  from 0.0094 to 0.0016. This box's fp32 warm-up repeated those losses byte for byte. That is context only: no
  attribution beyond the licence above follows from it.

## Where each number comes from

- **The verdict:** `receipts/xnf-5090-1/verdict.json`, written on the box by `bench/xnf/xnf_reduce.py`.
- **Held-out losses, step losses, stagings, engagement and router-call counts, step-0 comparisons and step times:**
  `arm_<tag>.json` (`steps`, `heldout`, `router_calls`), as summarized in `verdict.json`.
- **The warm-ups, the guards, the untrained held-out losses, the loads:** `warmup_fp32.json` and `warmup_bf16.json`, and
  `summary.txt`'s `XNF_LOAD` and `XMB_WARMUP` lines.
- **The switch's evidence and TF32:** `router_fp32.json` and `router_bf16.json`.
- **The box:** `summary.txt`, `outer.log`, `logs/box_fp32.log`, `logs/box_bf16.log` and `forensics.txt`.
- **Push times:** GitHub's record of `registration/xnf`. **The owner line:** #2269.
- **Cost, launch-to-finish times and teardown:** the launcher's receipts, which are only in the receipt store.
