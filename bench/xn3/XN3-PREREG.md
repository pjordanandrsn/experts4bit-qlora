# XN3: is `moe_group = 2`'s held-out gap in lane XMB real, or two-draw noise? (registered before any run)

Registered 2026-12-17 against experts4bit-qlora `60e0ec34bd8d6dac6605f89bd27920ade1063b00` (`main`), whose package tree
`experts4bit_qlora/` is `47e45d012629bdf001bd272866391ec408603b16`, the tree of `66ebfb29`, which merged the change
`layer_major_step(..., moe_group=g)` (#2246). grouped-nf4-gemm is pinned at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (0.51.0,
the kernel commit e4b's CI installs). Lane XMB is cited at two commits: its registration and kit at
`fe2f67f55ed4c7081b412f942dabc758e6b0c946`, the head of `registration/xmb`; its RESULTS and receipts at
`fa9afa39d1dc6c93126ee74257004e7c47d6d794`, the head of its results pull request #2256, which carries the registration and
kit byte for byte.

- **Lane: XN3** (XMB's N3, re-drawn), named at registration. It has no P-number.
- **Work item: #2253** ("XMB: why does g = 2 fail N3 while g = 4 holds?"). It authorizes no run. A run needs an owner line on
  #2253 that names the box class and a spend ceiling.
- **No package change.** The lane is bench-only: its kit is XMB's by import and named substitution, and the box installs a
  lane head whose package tree is `47e45d01`.
- **The kit needs XMB's on `main`.** `xn3_box.py` imports XMB's box from `bench/xmb/`, which reaches `main` with #2256. The
  kit commit follows #2256's merge, with `main` merged into `registration/xn3` first; its test pins `bench/xmb/xmb_box.py` to
  the bytes cited here (sha256 `ca889a865a149f7175f6a127320bea49a9fa84ea5a6c7868d9efde6de975dfd2`).
- This text is frozen at the commit that adds it, which is pushed alone on `registration/xn3` before any measurement exists. A
  change after that is a dated amendment in a sibling file, written before the run it affects.

## The question

Lane XMB's spare box `xmb-5090-2` read `g = 2` NUMERICS_FALSIFIED on one check only, N3, the held-out loss after 34 steps
with two draws an arm (`XMB-PREREG.md` 210-211): the gap of `g = 2`'s mean from `g = 1`'s was 0.0216 against a bar of 0.02,
while `g = 4`'s was 0.0028 (`RESULTS-xmb.md` 29 and 42). XMB's registration said of that check: "Its power is limited"
(`XMB-PREREG.md` 247-252).

1. **Is `g = 2`'s gap real, or two-draw noise?** With K draws an arm, does `g = 2`'s mean held-out loss lie within 0.02 of
   `g = 1`'s, beyond it, or neither?
2. **Does `g = 4`'s hold the same way?** The same test.
3. **Is `g = 4` really closer to `g = 1` than `g = 2` is?** Do `g = 2`'s and `g = 4`'s means differ at all?

What is not asked: speed (reported, never read); any other model, card, recipe or `g`; a default; why a gap exists, if one does.
XN3 does not re-read XMB: XMB's verdicts stand as registered and read. XN3 adds a reading beside them.

## What a draw is (read from source)

XMB's box (`bench/xmb/xmb_box.py` at `fe2f67f5`) runs every arm in one process after one load. Before each arm `reset`
(171-193) copies the adapters back from one host snapshot, sets every gradient to `None`, evicts every offloaded layer,
empties the allocator cache and reseeds `torch`, `random` and `numpy` with 3407 (191-193); the arm then builds a new optimizer
(344) and trains on the same `plan`, P140's micro-batches, built once from the staged data slice (319-322). So two draws of one
arm share their weights, seeds, data and order. **Nothing a draw is told varies.** What varies is the arithmetic:

- **The token gather's backward.** The fused training forward copies each token to its k expert rows with `index_select`,
  whose backward "scatters the k gradient copies back with `index_add_` -- CUDA float atomics -- so dL/dx changes in its last
  bits call to call on identical inputs" (`experts4bit_qlora/engines/fast.py` 776-777 at `66ebfb29`). A deterministic backward
  for the same gather exists behind `E4B_TRAIN_DET_GATHER=1` (777-784, `det_gather_enabled` 160-164), off by default.
- **Any other nondeterministic kernel in the backward.** Not enumerated here; the REPORTING pair below asks whether one exists.

The receipts agree. In both XMB boxes each arm's two draws have byte-equal step-0 losses (the forward repeats), while `G1b`'s
step-0 adapter gradients differ from `G1a`'s: global cosine 0.99993, median per-tensor relative difference about 0.015
(`xmb-5090-2`'s `arm_G1b.json`, step 0's `grads_vs_ref`). From step 1 the draws train on different weights, and routing
amplifies the difference: a changed last bit near a top-8 tie moves a token's experts (`XMB-PREREG.md` 78-79; XMB's step-0
guard read grouped losses up to 0.94 % from the stock forward's; it did not establish why).

So **a draw is one sample of this recipe's run-to-run variation from one fixed start**: not a seed, not a data order. Its
spread is what N3's bar must be read against, and it may be narrower than a spread over seeds would be.

What that implies for a gap between `g`s: each `g` also changes step 0's arithmetic deterministically (XMB's `G2` and `G4`
step-0 gradients have cosine about 0.982 with `G1a`'s, against 0.99993 for `G1b`). If 34 steps of run-to-run variation do not
wash that out, each `g` has its own mean held-out loss, as two seeds might. A real gap would then not by itself say that
two-micro-batch groups train worse. XN3 can say whether the means differ, not why.

## The noise, measured so far

XMB's power statement rested on P140's two same-arm pairs, 0.0098 and 0.0018 apart (`XMB-PREREG.md` 248-249): "very roughly
0.005" for the standard deviation of the two-draw gap, which for two draws an arm equals the standard deviation of one draw.
A pair's difference has variance `2 sigma^2`, so `sigma_hat^2 = sum(d^2) / (2 n)` on `n` degrees of freedom.

| pairs read | source | differences | sigma_hat (one draw) | df | 80 % upper bound |
|---|---|---|---|---|---|
| P140 L1, A0 | `RESULTS-p140.md` 30-33 | 0.0098, 0.0018 | 0.0050 | 2 | |
| + `xmb-5090-2` G1, G2, G4 | its `arm_<tag>.json` `heldout` | 0.0101, 0.0044, 0.0293 | **0.0104** | 5 | **0.0152** |
| sensitivity only: + `xmb-5090-1` (void, not read) | its `arm_<tag>.json` `heldout` | 0.0057, 0.0570, 0.0142 | 0.0169 | 8 | 0.0223 |

The upper bound is `sigma_hat sqrt(n / chi2_{0.20, n})`. With the five pairs this registration reads, the two-draw gap XMB
tested had a standard deviation of about 0.010, twice the registration's figure: a true gap of 0 then fails N3 about 5 % of
the time, and a true gap of 0.02 passes it about half the time (the table below, K = 2). The planning value is
**sigma = 0.015**, the 80 % upper bound rounded; the power is also given at 0.010 and 0.020. The void box's pairs are shown
because they exist; they set nothing.

The registered estimate of the same-arm standard deviation is the one XN3 itself measures: the three arms' sample variances
pooled (each on K - 1 = 11 degrees of freedom, 33 in all), with its 95 % chi-square interval (REPORTING; no reading rests on it).

## The arms and the run

- **Stack (XMB's, unchanged):** e4b at the launch commit, whose package tree is `47e45d01`; grouped-nf4-gemm
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`; torch 2.8.0+cu128 (the image's), transformers 5.18.0, bitsandbytes 0.50.2,
  `huggingface_hub>=0.23,<2`; Qwen/Qwen3-30B-A3B @ `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`; P140's data slice (sha256
  `68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`), staged from the controller and checked on the box. XMB's
  tripwire, unchanged, plus one line: e4b's `FAST_TRAIN_STATS` has its `det_gather` counter and `det_gather_enabled()` is
  false. Every lever at its default: the runner refuses any `E4B_*`, `GNF4_*` or `NF4_QLORA_*` variable but the launcher's two
  pins, as XMB's does.
- **Model, recipe, load and warm-up:** XMB's, by import of XMB's box: P140's load (bf16 adapters, r 16 / alpha 16, experts
  offloaded and pinned, NF4, `enable_fast_train(dgrad=True)` on 48 modules, 48 layers on e4b's reentrant checkpoint); seq
  2048, micro-batch 2 x accumulation 4, AdamW 8-bit at lr 2e-4, seed 3407, 34 steps; the held-out loss on P140's 16 held
  rows after the last step; XMB's warm-up (the untrained held-out loss, one stock forward and backward, the gradient self-check,
  `layer_major_step` on step 0's micro-batches at `g` = 1, 2, 4 with the split guard, then the memory baseline).
- **K = 12** draws at each `g` in {1, 2, 4}: 36 arms in one process, in 12 **rounds**. Odd rounds run `g` = 1, 2, 4; even
  rounds 4, 2, 1. Tags are `G<g>-<round>` (`G1-01`, `G2-01`, `G4-01`, `G4-02`, `G2-02`, `G1-02`, ...): the first two rounds are
  XMB's order. Each arm runs XMB's arm loop body (`xmb_box.py` 339-362) with XMB's own `reset`, `run_steps` at
  `moe_group=g` and `heldout`, imported: a reset, a new optimizer, 34 steps, the held-out loss.
  `G1-01`'s step-0 adapter gradients are the reference every arm's step 0 is compared with, as `G1a`'s were.
- **Each arm keeps** every step's four losses as floats and hex (XMB kept step 0's), its held-out loss as a float and hex,
  and per step XMB's records plus one counter: e4b's `FAST_TRAIN_STATS["det_gather"]` as a delta.
- **Then, REPORTING only, the deterministic pair:** with every main arm written, the box sets `E4B_TRAIN_DET_GATHER=1` in its
  own process and runs two more `g = 1` arms, `D1a` and `D1b`, the same way; any raise there is recorded and ends nothing.
  Byte-equal held-out losses for `D1a` and `D1b` would say the gather's atomics are the run-to-run variation's only source at
  `g = 1`; different ones, that another source remains. No reading rests on them.
- **The kit** (`bench/xn3/`): `xn3_box.py` (XMB's box by import, with the two named substitutions: the arm list and recipe
  from `xn3_reduce.py`, and the one added counter); `xn3_reduce.py`; `xn3_run.sh` (XMB's runner by named substitution);
  `xn3_power.py` (the tables below); `xn3_manifest_template.json`; `tests/test_xn3_kit.py`.

## The rule (`bench/xn3/xn3_reduce.py`)

**VOID (the whole run), STRICT:**
- the warm-up record is missing or unreadable, or it records a raise (no arm ran);
- any of the 36 main arm records is missing, unreadable or ended in OOM;
- off-pin stacks or model revision, a card other than compute capability 12.0, stacks that differ across records, or a recipe
  record other than the registered one (it carries K and the 36 tags in order);
- other than 48 patched modules, 48 offload handles, or 48 layers on e4b's reentrant checkpoint, on any record;
- the warm-up's calls other than `g` = 1, 2, 4, or a missing `g = 2` or `g = 4` guard reading;
- a main arm that did not start from the snapshot, or whose arm-start memory is more than 16 MiB off the baseline;
- a main arm with other than 34 steps, no step-0 gradient comparison, or a held-out loss that is not a finite number;
- stagings other than 96 at step 0 and 95 after, in any main arm;
- engagement: a `g = 1` step with a dispatch counted, a `g = 2` step with other than 192 dispatches, a `g = 4` step with other
  than 96, a `g > 1` step with other than 384 micro-batches (XMB's counts); and any main-arm step whose deterministic-gather
  count is not 0.

No self-pair speed band voids XN3: speed decides nothing here. `D1a` and `D1b` never void the run.

**Otherwise the run is READ.** With `H` a draw's held-out loss, for each `g`: `mean_g` and `sd_g` (the sample standard
deviation, K - 1 degrees of freedom) over its 12 draws.

**Gross checks (XMB's, borrowed unchanged):** for `g` in {2, 4}, the warm-up guard's grouped losses within a relative 1e-2 of
the stock forward's (`max_rel_diff <= 1e-2`), and every one of that `g`'s 12 step-0 gradient cosines against `G1-01`'s at least
0.9. If either fails, that `g` reads **GROSS_FAIL** and no contrast involving it is read.

**One contrast** (`contrast()`), of an arm `b` against an arm `a`, 12 draws each: `gap = mean_b - mean_a`,
`se = sqrt((sd_a^2 + sd_b^2) / 12)` on `2 (12 - 1) = 22` degrees of freedom (Student's two-sample interval; with equal K its
standard error is Welch's), `t1 = t_{0.95, 22} = 1.7171`, `t2 = t_{0.975, 22} = 2.0739`, bar `B = 0.02`:

- `N3_K`: XMB's rule at K draws, HELD iff `|gap| <= B` (reported beside the reading, never in its place);
- `EQUIV`: the 90 % interval lies inside `(-B, B)`, the two one-sided tests at 0.05: `|gap| + t1 se <= B`;
- `BEYOND`: the true `|gap|` exceeds `B`, one-sided at 0.05: `|gap| - t1 se > B`;
- `SHIFT`: the 95 % interval excludes 0: `|gap| > t2 se`.

| `EQUIV` | `BEYOND` | `SHIFT` | reading |
|---|---|---|---|
| no | yes | (any) | **BEYOND_BAR** |
| yes | no | no | **NOISE** |
| yes | no | yes | **WITHIN_BAR_SHIFT** |
| no | no | yes | **SHIFT_UNSIZED** |
| no | no | no | **UNRESOLVED** |

(`EQUIV` and `BEYOND` cannot both hold.)

- **Questions 1 and 2:** the contrast of `g` against `g = 1`, for `g = 2` and `g = 4`.
- **Question 3:** the contrast of `g = 2` against `g = 4`: **DIFFER** iff `SHIFT`, else **NOT_DISTINGUISHED**. Not read if
  either `g` is GROSS_FAIL.
- **The answer to #2253** is question 1's reading: NOISE says XMB's `g = 2` N3 FALSIFIED was two-draw noise and no difference
  from `g = 1` is found; **WITHIN_BAR_SHIFT** says it was noise against the bar, but `g = 2`'s mean does differ from `g = 1`'s by
  less than 0.02; **BEYOND_BAR** says it is real: the gap exceeds the bar; **SHIFT_UNSIZED** says a difference is real but
  cannot be placed against the bar; **UNRESOLVED** says XN3 cannot tell either.

Each test is at its own level; there is no family-wise correction over the three contrasts (under a global null, at least one
of three SHIFTs fires about 14 % of the time). The intervals assume the 12 draws of an arm are independent and roughly normal.
The draws of an arm share a process, so a drift through the run would break that: the round trend below is reported for it,
and if any `g`'s |Spearman| is 0.6 or more, RESULTS states every reading as conditional on independence and #2253 does not
close on it.
XMB's rule that N3 is UNTESTED when `G1`'s own two draws differ by more than 0.02 has no counterpart: `G1`'s spread enters the
interval, which is what it widens, and never the bar.

**REPORTING (no reading rests on these):** the pooled same-arm standard deviation and its 95 % interval; each arm's
standard deviation and the largest over the smallest; the 12 held-out losses of each `g`; `N3_K`; whether the 12 draws of each
`g` have byte-equal step-0 losses, and the first step at which they part; each draw's step-0 gradient comparison against
`G1-01`; the last step's training loss of each draw; the Spearman correlation of each `g`'s held-out losses with the round;
the deterministic pair (its records' engagement, whether its held-out losses and every step's losses are byte-equal); the
speed, `S_g` = the median of `G1`'s 12 per-arm medians over the median of `Gg`'s, against XMB's 1.3211 and 1.2075; the guards'
readings and the untrained held-out loss.

## How K was chosen

`bench/xn3/xn3_power.py` simulates the shipped `contrast()` (not a copy): for K draws an arm, a draw standard deviation
`sigma` and a true gap `delta`, an arm's mean is `N(mu, sigma^2 / K)` and its variance `sigma^2 chi2_{K-1} / (K - 1)`,
independent; 20,000 draws an entry from `random.Random("2253/<K>/<sigma>/<delta>")`. Each cell reads
`P(N3_K HELD) P(EQUIV) P(BEYOND) P(SHIFT)`:

| sigma | K | delta 0 | delta 0.01 | delta 0.02 | delta 0.03 | delta 0.04 |
|---|---|---|---|---|---|---|
| 0.010 | 2 | 0.95 0.18 0.00 0.05 | 0.84 0.13 0.01 0.10 | 0.50 0.05 0.05 0.22 | 0.16 0.01 0.17 0.39 | 0.02 0.00 0.39 0.56 |
| 0.010 | 6 | 1.00 0.88 0.00 0.05 | 0.96 0.49 0.00 0.35 | 0.50 0.05 0.05 0.88 | 0.04 0.00 0.50 1.00 | 0.00 0.00 0.94 1.00 |
| 0.010 | 12 | 1.00 1.00 0.00 0.05 | 0.99 0.77 0.00 0.65 | 0.50 0.05 0.05 1.00 | 0.01 0.00 0.77 1.00 | 0.00 0.00 1.00 1.00 |
| 0.015 | 2 | 0.82 0.07 0.01 0.05 | 0.72 0.05 0.02 0.07 | 0.49 0.03 0.05 0.13 | 0.25 0.01 0.12 0.22 | 0.09 0.00 0.24 0.33 |
| 0.015 | 4 | 0.94 0.17 0.00 0.05 | 0.82 0.12 0.01 0.12 | 0.49 0.04 0.05 0.36 | 0.17 0.01 0.21 0.66 | 0.03 0.00 0.51 0.88 |
| 0.015 | 6 | 0.98 0.40 0.00 0.05 | 0.88 0.23 0.00 0.18 | 0.50 0.05 0.05 0.55 | 0.12 0.00 0.28 0.88 | 0.01 0.00 0.69 0.99 |
| 0.015 | 8 | 0.99 0.62 0.00 0.05 | 0.91 0.34 0.00 0.24 | 0.51 0.05 0.05 0.70 | 0.09 0.00 0.35 0.96 | 0.00 0.00 0.82 1.00 |
| 0.015 | 12 | 1.00 0.87 0.00 0.05 | 0.95 0.47 0.00 0.34 | 0.50 0.05 0.05 0.88 | 0.05 0.00 0.47 1.00 | 0.00 0.00 0.94 1.00 |
| 0.015 | 16 | 1.00 0.96 0.00 0.05 | 0.97 0.58 0.00 0.44 | 0.49 0.05 0.05 0.96 | 0.03 0.00 0.57 1.00 | 0.00 0.00 0.98 1.00 |
| 0.020 | 2 | 0.69 0.03 0.02 0.05 | 0.62 0.03 0.02 0.06 | 0.47 0.02 0.05 0.10 | 0.30 0.01 0.10 0.15 | 0.16 0.01 0.18 0.22 |
| 0.020 | 6 | 0.92 0.11 0.00 0.05 | 0.80 0.08 0.01 0.13 | 0.50 0.03 0.05 0.35 | 0.20 0.00 0.20 0.65 | 0.04 0.00 0.48 0.88 |
| 0.020 | 12 | 0.99 0.53 0.00 0.05 | 0.89 0.30 0.00 0.22 | 0.50 0.05 0.05 0.65 | 0.11 0.00 0.31 0.94 | 0.01 0.00 0.77 1.00 |

The rule for K, set before the table was read against it: the smallest K in {2, 4, 6, 8, 12, 16} for which, at the planning
sigma 0.015, a true gap of 0 reads EQUIV at least 85 % of the time and a true gap of 0.04 (twice the bar) reads BEYOND at least
90 %. K = 8 gives 0.62 and 0.82; **K = 12** gives 0.87 and 0.94. At K = 12 and sigma 0.015 question 3 finds a true
difference of 0.02 between `g = 2` and `g = 4` 88 % of the time (XMB's two-draw means differed by 0.0244). K = 6 would
meet the rule only if the draws are as tight as the five read pairs say (sigma 0.010: 0.88 and 0.94); K = 4 would not
(0.61 and 0.80 there).

What K = 12 does not buy: at a true gap near the bar itself (0.02) no K places it (EQUIV and BEYOND each about 5 %), and the
reading is mostly SHIFT_UNSIZED (SHIFT 1.00, 0.88 and 0.65 at sigma 0.010, 0.015 and 0.020); at sigma 0.020, a true gap of 0
reads NOISE only about half the time.

## Predictions (written before any data)

- **The noise.** The pooled same-arm standard deviation is in [0.007, 0.020], point about 0.012, about 80 %. No arm's standard
  deviation is more than twice another's, about 60 %.
- **Step 0.** The 12 draws of each `g` have byte-equal step-0 losses, about 95 % (both XMB boxes did, two draws each). They part
  at step 1 for every `g`, about 90 %.
- **Question 1 (`g = 2` against `g = 1`):** NOISE about 35 %, WITHIN_BAR_SHIFT about 20 %, SHIFT_UNSIZED about 15 %,
  BEYOND_BAR about 10 %, UNRESOLVED about 15 %, GROSS_FAIL or VOID about 5 %. So the answer to #2253 is "noise against the bar"
  (NOISE or WITHIN_BAR_SHIFT) about 55 %. The reason it is not higher: XMB's two boxes both put `g = 2`'s two-draw mean about
  0.02 above `g = 1`'s (0.0216 on the read box, 0.0200 on the void one, which sets nothing).
- **Question 2 (`g = 4` against `g = 1`):** NOISE about 55 %, WITHIN_BAR_SHIFT about 15 %, SHIFT_UNSIZED about 5 %, BEYOND_BAR
  about 3 %, UNRESOLVED about 17 %, GROSS_FAIL or VOID about 5 %.
- **Question 3:** DIFFER about 35 %.
- **`N3_K`** (XMB's rule at 12 draws): HELD for `g = 2` about 70 %, for `g = 4` about 90 %.
- **The deterministic pair** runs both draws about 90 %; given that, their held-out losses are byte-equal about 30 % (another
  nondeterministic kernel may remain).
- **Drift.** Every `g`'s round trend has |Spearman| below 0.6, about 85 %.
- **Speed (REPORTING).** `S_4` in [1.25, 1.40] and `S_2` in [1.15, 1.27], about 70 % each (XMB read 1.3211 and 1.2075).

## Consequence, registered now

- **The answer to #2253:**
  - **NOISE or WITHIN_BAR_SHIFT:** XN3's RESULTS answers #2253: XMB's `g = 2` N3 FALSIFIED is the two-draw noise against its
    bar (and, for WITHIN_BAR_SHIFT, a difference under the bar is real). XMB's verdict stays as it was read; `g = 2` gets no
    claim row from XN3. A lane that wants `g = 2` licensed registers its own run, and may cite XN3's standard deviation.
    #2253 closes.
  - **BEYOND_BAR:** #2253 is answered "real": RESULTS records the gap and its interval; `layer_major_step`'s docstring gains
    one sentence that `moe_group=2` moved the held-out loss by more than 0.02 at this recipe, from one fixed start (one seed
    and data order), not over seeds (a docs-only pull request); an
    issue asks for the mechanism (something in two-micro-batch groups, or a fixed routing perturbation) before any further
    `g = 2` run.
  - **SHIFT_UNSIZED:** RESULTS records a real gap that cannot be placed against the bar; #2253 stays open with that reading.
  - **UNRESOLVED:** RESULTS records the interval; #2253 stays open; no further run without a registration that says what it
    would tell apart that this one could not.
- **Question 2:** NOISE or WITHIN_BAR_SHIFT: RESULTS says XMB's `g = 4` N3 HELD stands at 12 draws. BEYOND_BAR or
  SHIFT_UNSIZED: an issue asks the maintainer whether the held-out clause of XMB's `g = 4` claim row stands; XN3 does not
  change that row. UNRESOLVED: recorded.
- **Question 3:** RESULTS records DIFFER or NOT_DISTINGUISHED. The non-monotonic pattern #2253 named (`g = 2` further from
  `g = 1` than `g = 4` is) is supported only by DIFFER together with `|mean_2 - mean_1| > |mean_4 - mean_1|` (the reducer
  reports that comparison beside DIFFER); otherwise RESULTS says it is not.
- **GROSS_FAIL:** an issue on the grouped path, as XMB's registration would have opened; for `g = 2`, #2253 stays open.
- **VOID:** two consecutive VOID or HARNESS_ERROR results (HARNESS_ERROR is the launcher's outcome for a run that ends
  without the reducer's `verdict.json`) stop the lane until an amendment simplifies the kit.
- **No reading** moves a default, a gate or a registered claim.

## Runs, cost and the guards

- **Run ids:** `xn3-5090-1` is the reading; `xn3-5090-2` is the spare under the flicker rule (an id refused before the create,
  or refused by the box before any arm, is consumed and is not an attempt).
- **Box:** one RTX 5090, compute capability 12.0, at most **1.00 USD/h** including storage, at least 120 GB free disk (the box
  refuses less, rc 13) and 64 GB of host RAM. Vast machines excluded: **56838** (XMB's, a slow RTX 5090) and **34917**: on
  2026-12-17 it ran `xmb-5090-1` and `rpr-5090-2`, and neither held its self-pair band (`xmb-5090-1` 1.0456 and 0.9065 against
  [0.97, 1.03]; `rpr-5090-2` 0.9517 and 0.9419 against [0.997, 1.003]; lane RPR's Amendment 1 tabulates both), while the
  day's other RTX 5090 boxes held theirs. Speed reads nothing here, but `xmb-5090-1`'s `g = 1` median there was 2.53 s against
  1.53 s on `xmb-5090-2`, and XN3's 36 arms are what its time cap must hold. This attributes nothing to that host's hardware.
- **Time:** an arm's 34 steps took 46 s on average on `xmb-5090-2` and 79 s on `xmb-5090-1` (the six arms' `wall_s`). With
  the held-out loss and the reset, 36 arms and the pair are about 40 minutes at the first pace and about an hour at the
  second. The box process's alarm is XMB's 6,000 s.
- **Cost:** the wallclock cap is **2.5 h**; the download is the checkpoint plus the install, counted as 65 GB at 0.02 USD/GB, as
  XMB's. **Worst case 2.5 x 1.00 + 65 x 0.02 = 3.80 USD**, under the 6 USD this lane was proposed at. Expected about 1 to 1.5 USD.
- **Launch before merge:** the box installs the lane head on `registration/xn3`: this registration, then the kit. No result is
  cited until this registration and the kit are on `main` with green CI; if the lane head's package tree is not `47e45d01`,
  or `main`'s package tree when the kit merges is not the one the box installed, the run is void.
- **Pre-flight:** the kit's CPU tests (a rehearsal of the real box script and reducer on a tiny model) and the launcher's
  `--validate` before any paid box. A correctness-only run on an RTX A2000 may precede it; it is never a reading.
