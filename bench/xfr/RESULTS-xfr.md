# XFR read: the fp32 router removes at least half of grouped MoE dispatch's route flips (168 against 3,387), but not all of them

Registered in [`XFR-PREREG.md`](XFR-PREREG.md); the work item is #2255. The registration was pushed alone on the
protected branch `registration/xfr` (`fbd28faa`) before any kit on that branch and before any box. The lane changes no
package code: the dispatch is XMB's `layer_major_step(..., moe_group=g)` (#2246) and the fp32 router is lane FRL's bench
switch, `bench/frl/frl_router.py`, both as `main` ships them.

**The question.** With `moe_group=g`, each layer's router runs once over a group of `g` micro-batches, so its GEMM runs
at another row count and a logit can change in its last bit. On P140's configuration (Qwen3-30B-A3B, experts offloaded,
`enable_fast_train(dgrad=True)`, one RTX 5090), at step 0: how many routing decisions does grouping change under the stock
bf16 router, and does FRL's fp32 router (`FRL_ROUTER=fp32`) remove most of them, or all of them?

**The reading, `xfr-5090-1`: P2 HELD, P5 FALSIFIED.** The lane's answer is P2's verdict, with P5 beside it.
- **P2 HELD.** At `g = 4` the fp32 router has 168 accumulated flips against the bf16 router's 3,387, out of 36,768
  decisions: r = 0.0496, exact 95% interval 0.0422 to 0.0579, under FRL's bar of 0.5.
- **P5 FALSIFIED.** Under fp32, grouping still flips 627 decisions at `g = 2` and 168 at `g = 4`.
- **P4 HELD.** The fp32 loss gap at `g = 4` is 0.00164 (at `g = 2`, 0.00070), against a bar of 7.5e-3.
- **P0 HELD** under both routers; **P1 and P3 REPORTED.** The bf16 process reproduced XMB's warm-up losses byte for byte,
  gap 0.009420458309198486 at `g = 2` and `g = 4`.
- **The reading went against the author's expectation.** The registration put P2 HELD at about 20% and FALSIFIED at
  about 60%, with a point of r = 0.75. P5 FALSIFIED was the expected outcome (P5 HELD about 15%).
- **The reducer reproduces the verdict.** `bench/xfr/xfr_reduce.py`, the copy the box staged, writes `verdict.json` from
  the receipts committed here, byte for byte on Linux ([below](#re-deriving-the-verdict)).

## The reading

| | bf16 router | fp32 router |
|---|---|---|
| P0 (warm-up: identity at `g = 1`, the split at `g` = 2 and 4) | HELD | HELD |
| accumulated flips, `g = 2` (`A_v,2`) | 3,379 (9.19% of 36,768) | 627 |
| accumulated flips, `g = 4` (`A_v,4`) | 3,387 (9.21%) | 168 |
| local flips, replay R2 / R4 against R1 (`L_v,2`, `L_v,4`) | 438 / 439 | 0 / 0 |
| exact ties in G1a's logits (8th = 9th largest) | 3,485 (9.48%) | 0 |
| top-k-only flips (logits bytes equal), every pass and replay | 0 | 0 |
| loss gap at `g = 2` / `g = 4` (the warm-up guard's `max_rel_diff`) | 0.009420458309198486 / 0.009420458309198486 | 0.0007007032521142695 / 0.0016370315688966897 |
| G1b against G1a (sets, logits, weights, losses) | byte-equal | byte-equal |

Every binding check passed in both processes, with no repeat or replay failure: 48 patched modules, 48 offload handles
and 48 layers on e4b's reentrant checkpoint; every pass started from the hash-checked snapshot; every gate made
`ceil(4/g)` kept and `ceil(4/g)` recompute calls per pass over 1,116 rows; `XMB_STATS` counted 0, 192, 96 and 0
dispatches in G1a, G2, G4 and G1b; G2's and G4's losses repeat the warm-up's grouped losses; R1 repeats G1a, and at
layer 0 R2 and R4 repeat G2 and G4.

**The switch took.** Under fp32 every layer's gate was rebound and served 66 calls, its logits were fp32 only, at most
0.004% of a layer's logits were exactly bf16 values (FRL's bar is 1%), the copy's weight equals the bf16 weight upcast
bit for bit, and the weights handed on are bf16. Under bf16 no gate was rebound and the logits are bf16. TF32 was off,
matmul precision `highest`, at start and at the receipt in both processes.

### P2, by FRL's rule on accumulated flips

| `g` | `n_f` (fp32) | `n_b` (bf16) | r = `n_f / n_b` | r's exact 95% interval | rule | verdict |
|---|---|---|---|---|---|---|
| 4 | 168 | 3,387 | 0.0496 | 0.0422 to 0.0579 | upper bound below 0.5 | **HELD** |
| 2 (reported) | 627 | 3,379 | 0.1856 | 0.1701 to 0.2021 | the same rule | HELD |

`n_b` is far above the floor of 200, P0 held under both routers and no repeat check failed, so the rule applies as
registered. The fp32 flips are concentrated, and the registration warned that the interval is narrower than the
evidence: accumulated flips cluster in a perturbed sequence, so 36,768 decisions are far fewer independent draws. The
per-sequence counts, which it asks to be reported beside the rule:

| sequence | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| bf16, `g = 4` | 319 | 208 | 488 | 444 | 598 | 136 | 286 | 908 |
| fp32, `g = 4` | 160 | 0 | 0 | 0 | 5 | 3 | 0 | 0 |
| bf16, `g = 2` | 325 | 208 | 455 | 463 | 598 | 136 | 286 | 908 |
| fp32, `g = 2` | 0 | 0 | 0 | 0 | 0 | 0 | 14 | 613 |

- Under bf16 every sequence flips at both `g`. Under fp32 five of the eight sequences flip nowhere at `g = 4`, and six at
  `g = 2`.
- One sequence carries almost all the fp32 flips at each `g`: sequence 0 has 160 of the 168 at `g = 4`, about half its
  bf16 count (319); sequence 7 has 613 of the 627 at `g = 2`, about two thirds of its bf16 count (908).
- **`A_f,2` > `A_f,4`** (627 against 168), while under bf16 the two are within 0.3% of each other. Reported, not explained.

### P5, the strict reading

`A_f,2` = 627, `A_f,4` = 168, `L_f,2` = 0, `L_f,4` = 0. Any nonzero count falsifies it, so P5 is FALSIFIED by the
accumulated flips. On G1a's own router inputs, the replay, grouping changed no fp32 decision. Every fp32 flip in the
passes is on a row whose router input already differed from G1a's (under bf16, 15 of the 3,387 at `g = 4` are not: layer
0's, where every pass reads the same input). Each fp32 sequence whose input moved was first moved at a layer where that
sequence's handed-on weights or top-8 sets had changed (a router seed): sequence 0 at layer 2, 4 at layer 44 and 5 at
layer 40 at `g = 4`; 3 at layer 41, 6 at layer 26 and 7 at layer 5 at `g = 2`. No seed under either router, at either `g`, is an
expert seed.

### P4, the loss gap

The bf16 process reproduced XMB's warm-up losses byte for byte: the stock forward `0x1.937a12p+0`, `0x1.a2ae2ap+0`,
`0x1.dccddap+0`, `0x1.04d90ap+1`, and the grouped losses at `g = 2` and `g = 4`, as `bench/xmb/RESULTS-xmb.md` and
XFR's registration record them. So the bar's basis holds and P4 was tested.

| `g` | stock (fp32 router) | grouped (fp32 router) | `gap_f,g` | bar |
|---|---|---|---|---|
| 2 | 1.5651, 1.6285, 1.8829, 2.0392 | 1.5651, 1.6282, 1.8829, 2.0406 | 0.00070 | |
| 4 | 1.5651, 1.6285, 1.8829, 2.0392 | 1.5626, 1.6285, 1.8801, 2.0392 | **0.00164** | 7.5e-3: **HELD** |

`gap_f,4 / gap_b,4` = 0.174. Under fp32 two of the four grouped losses are byte-equal to the stock forward's at each `g`
(the first and third at `g = 2`, the second and fourth at `g = 4`). The registration does not let this gap be put down to
the router: it mixes the router's channel with the experts' ([below](#what-it-licenses)).

### P1 and P3, described

- **By margin.** G1a's own margin between its 8th and 9th largest logits, in bf16 ulps, for the flipped decisions:

  | pass | 0 (exact tie) | (0, 1] | (1, 2] | (2, 4] | (4, 8] | (8, 16] | > 16 |
  |---|---|---|---|---|---|---|---|
  | bf16 G4 | 1,190 | 1,344 | 477 | 289 | 82 | 5 | 0 |
  | bf16 R4 (local) | 254 | 179 | 6 | 0 | 0 | 0 | 0 |
  | fp32 G4 | 0 | 107 | 40 | 17 | 4 | 0 | 0 |

- **Local flips under bf16 are all in the first two micro-batches** (sequences 0 to 3: 110, 64, 134 and 131 at R4), none
  in the third and fourth. XMB found the third and fourth micro-batches' grouped losses byte-equal between `g = 2` and
  `g = 4`.
- **Changed rows in the replay** (per layer, over the 766 real tokens). Under fp32 the logits' bytes change with the row
  count on every real token of whole micro-batches: 493 rows at every layer at R2 (the second and fourth micro-batches),
  448 at R4 (the first three). Yet the replay changed no fp32 top-8 set, and the handed-on bf16 weights of only 7 rows at
  R2 and 4 at R4 over all 48 layers. Under bf16 the replay changed 13,321 logit rows and 8,886 / 8,892 weight rows over
  the 48 layers.
- **G4 against G2, flips by micro-batch:** bf16 110, 603, 0, 0; fp32 160, 0, 8, 627.

## Against the predictions

| prediction (registered) | reading |
|---|---|
| P0: identity per router, about 95% each | HELD under both |
| P1: `A_b,4 > 0` and `A_b,2 > 0`, about 95% | so: 3,387 and 3,379 |
| P1: `A_b,4` about 5% of `D`, band 0.5% to 15% | 9.21%, inside the band, above the point |
| P1: `A_b,2` within a factor of two of `A_b,4`, about 70% | so: 3,379 against 3,387 |
| P1: the bf16 process reproduces XMB's warm-up losses, about 85% | so, stock, `g = 2` and `g = 4` |
| P2: r about 0.75, band 0 to 0.95; HELD about 20%, FALSIFIED about 60%, UNTESTED about 20% | r = 0.0496, **HELD**: inside the band, far below the point, against the expected outcome |
| P3: `L_b,4` under 200, about 70% | **missed**: 439 |
| P3: `L_f,4 <= L_b,4`, about 85% | so: 0 |
| P3: `L_f,4 = 0`, about 70% | so |
| P3: changed-logit rows under fp32 at `g = 4` more than 0, about 75% | so: 448 at every layer in the replay |
| P3: changed-weight rows under fp32 at `g = 4` at least as many as under bf16, about 55% | **missed**: 4 against 8,892 in the replay (2,296 against 32,699 in the G4 passes) |
| P3: no expert seeds at `g = 4` under either router, about 65% | so: every seed is a router seed |
| P4: `gap_f,4 <= 7.5e-3`, point about 0.007, about 55% | 0.00164, **HELD** |
| P5: no fp32 decision changes at all, about 15% | **FALSIFIED**: 627 and 168 accumulated, 0 and 0 local |

## The box

| box | card | host CPU, logical CPUs visible | launcher start to finish (UTC, 2026-12-17) | USD (worst case) | reading |
|---|---|---|---|---|---|
| [`xfr-5090-1`](receipts/xfr-5090-1/README.md) | RTX 5090, PCIe gen 4 x16 | AMD Ryzen Threadripper 3960X, 48 | 15:18:55 to 16:04:59 | 0.708 (3.30) | P2 HELD, P4 HELD, P5 FALSIFIED |

- **Code:** experts4bit-qlora 0.58.1 at `5d740b5c`, grouped-nf4-gemm 0.51.0 at `30adb1bf` (e4b CI's pin), torch
  2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2. The launch commit's package tree `47e45d01` is `main`'s.
- **Registered first:** `registration/xfr` was created with the registration alone (`fbd28faa`, 14:16:25Z), then took the
  kit (`6c2193b0` 14:48:32Z, `5ed1bf44` 14:57:35Z, `5d740b5c` 15:03:39Z), all on 2026-12-17 (GitHub's record of the
  branch). The owner line is on #2255 at 15:18:38Z: one RTX 5090, at most 1.00 USD/h, a 2.0 h cap, a worst case of USD
  3.30 and a lane ceiling of USD 6.
- **The premise** (the change's, the layer-major and the offload test files at the launch commit) passed 72 of 72 with
  none skipped.
- **The host is vast machine 34917,** which RPR's Amendment 1 excluded for RPR's last spare: it held no self-pair band
  that day for `xmb-5090-1` or `rpr-5090-2`. XFR times nothing. Its verdicts count route decisions and compare bytes, and
  no bar or binding check reads a time, so none depends on the host's speed. XFR's registration excluded machine 56838
  only.
- **The kit in this pull request** is `registration/xfr`'s `bench/xfr/` and `tests/test_xfr_kit.py` at `5d740b5c`, byte
  for byte; the box staged the same `xfr_box.py`, `xfr_reduce.py` and `xfr_run.sh`, and FRL's `frl_router.py` and
  `frl_reduce.py` with their bytes on `main`.
- **No spare was used.** The registration's spares, `xfr-5090-2` and `xfr-5090-3`, were not rented.

## Re-deriving the verdict

`python bench/xfr/xfr_reduce.py --dir bench/xfr/receipts/xfr-5090-1 --out verdict.json` writes the verdict.

- On Linux it writes the committed `verdict.json` byte for byte (sha256 `1f330af0...`), and its stdout is
  `summary.txt`'s `XFR_VERDICT` line. That was checked under Python 3.11 (the box's, and CI's), 3.12 and 3.13.
- **Python's float `sum()` does not move it:** every `sum()` in the reducer adds integers, so Python 3.12's compensated
  float `sum()` cannot change a byte.
- **The platform's maths library does, in four reported floats.** FRL's exact interval runs through `math.lgamma`,
  `math.exp` and `math.log1p`. On macOS the lower ends of P2's `p_interval` and `r_interval` and the upper ends of
  P2_g2's differ in their last digits, under 1e-12 relative, on every Python tried. No verdict moves: P2's rule decides
  on exact rational tails, not on those floats.
- **The test:** `tests/test_xfr_results.py` requires the bytes on Linux, and elsewhere every other value equal and those
  four within 1e-12.

## What it licenses

In the registration's words (`XFR-PREREG.md`, "What a result licenses"):

- **P2 HELD:** "On Qwen3-30B-A3B, an RTX 5090, P140's step-0 fixture, the fp32 router removes at least half of the route
  flips that grouping micro-batches into one MoE dispatch causes. A later pull request may cite it when proposing an fp32
  router for `moe_group > 1`." Not licensed: "Any default; other models, cards, fixtures or steps; training quality;
  which channel the flips came from."
- **P5 FALSIFIED:** "Under the fp32 router, grouping still changes some decisions there." Not licensed: "A rate beyond
  the counts."
- **P4 HELD:** "The measured step-0 loss gap at `g = 4` under the fp32 router on that box, against 7.5e-3." Not licensed:
  "A bound on any other step or box; a claim that the router causes the gap (it mixes channels 3 and 4)."
- **P0 HELD, under each router:** "Under that router, layer-major at `g = 1` and XMB's split were byte-exact on the card
  at step 0." Not licensed: "Any claim about grouped routing."
- **P1 and P3 REPORTED:** "Descriptions, with the counts." Not licensed: "A mechanism."
- **No claim row and no STATUS clause.** The registration says "No claim is added to `docs/claims.json` by this
  document." and puts "any default, gate or claim" out of scope. It has no consequence clause that grants a claim, a
  STATUS line or a README sentence, so this pull request adds none. A later pull request proposing an fp32 router for
  grouped dispatch may cite this file.
- **Citation waits for the merge:** "No result is cited until the registration is on `main` with green CI." This pull
  request carries the registration.

| outcome | what it licenses |
|---|---|
| P2 HELD | the sentence above, on this model, card and fixture; citable by a later fp32-router proposal for `moe_group > 1` |
| P5 FALSIFIED | that grouping still changes some fp32 decisions there: 627 at `g = 2`, 168 at `g = 4` |
| P4 HELD | the measured gap, 0.00164 at `g = 4`, against 7.5e-3, on this box |
| P0 HELD, P1 and P3 REPORTED | descriptions, with the counts |

No default moves. `moe_group` stays opt-in, default 1, and the fp32 router stays a bench switch.

## What it does not show

- **That routing moves the loss.** The loss gap shrank under fp32 (0.00942 to 0.00164 at `g = 4`), but the registration
  licenses no claim that the router causes it: a grouped dispatch also changes the experts' bytes.
- **Which channel the fp32 flips came from.** The counts above describe where they are; the registration licenses no
  mechanism.
- **Invariance.** P5 is falsified: the fp32 router does not make grouped dispatch batch-invariant in its routing here.
- **A rate.** P5's licence stops at the counts, and P2's interval treats decisions as independent when the flips cluster
  by sequence (one sequence holds 160 of the 168 at `g = 4`).
- **Other regimes.** One card (RTX 5090), one model (Qwen3-30B-A3B), P140's step-0 fixture, `g` = 1, 2 and 4 only, step 0
  only, no gradients, no training. Not other routers, families or cards; not a default.

## Context (not this lane's reading)

- **XMB** (`bench/xmb/RESULTS-xmb.md`, on `main`): `moe_group=4` LICENSED for speed on this configuration, its warm-up gap
  0.009420458309198486, the bytes this box reproduced under bf16.
- **FRL** (#2224; its results pull request #2233 is not on `main` yet, so they are context only, as the registration
  cites them): on Qwen3-30B-A3B on an RTX 5090, the fp32 router's local flips were 0.562 of the bf16 router's and its
  accumulated flips 0.90. P2's point, 0.75, was placed between them. Grouped dispatch's accumulated flips fell much
  further, to 0.0496.

## Where each number comes from

- **The verdict:** `receipts/xfr-5090-1/verdict.json`, written on the box by `bench/xfr/xfr_reduce.py`.
- **Flips, ties, margins, changed rows, seeds, per-sequence and per-micro-batch counts:** `verdict.json`'s `numbers`,
  from the records `xfr_bf16.json` and `xfr_fp32.json` (`passes`, `replay`).
- **Losses, guards and the loss gap:** the records' `warmup`, and `summary.txt`'s `XFR_WARMUP` and `XFR_PASS` lines.
- **The switch's evidence and TF32:** the records' `receipt`.
- **The box:** `summary.txt`, `outer.log`, `logs/` and `forensics.txt`.
- **Push times:** GitHub's record of `registration/xfr`. **The owner line:** #2255.
- **Cost, launch-to-finish times and teardown:** the launcher's receipts, which are only in the receipt store.
