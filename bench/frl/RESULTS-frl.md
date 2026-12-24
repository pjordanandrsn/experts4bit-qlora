# FRL read: fp32 router logits against local route flips on four families, and against Mixtral's loss divergence

Registered in [`FRL-PREREG.md`](FRL-PREREG.md) with [Amendment 1](FRL-PREREG-AMENDMENT-1.md) (#2228); work item #2224.
Both were pushed alone on the protected branch `registration/frl` before any kit or box, and the seven boxes launched
from that branch's head, `b2f64d22`, which #2228 merged during the runs as `e769f814` with the same `bench/frl/` tree.
Five boxes read part (a), the route stage; two read part (b), the step stage. A GPU pre-flight on tiny stand-ins ran
first; it is not a reading ([below](#the-gpu-pre-flight-not-a-reading)).

The switch: each MoE router's logits are computed by a frozen fp32 copy of the router (the family's own code, the weight
upcast from bf16, the hidden state upcast to fp32), and the routing weights handed to the experts keep the stock
router's dtype (`FRL_ROUTER=fp32`). `FRL_ROUTER=bf16` is the stock router. The switch is bench code in the kit; no
package code and no default changed.

- **Part (a):** a local route flip is lane RFM's: a top-k set at layer L that differs from the reference's when only
  layer L-1 ran its experts in fp32 instead of bf16. P1 asks whether the fp32 router's local flips, `n_f`, are at most
  half of the bf16 router's, `n_b`, on the same box, read with the exact 95% interval of `r = n_f / n_b`: HELD if the
  interval lies below 0.5, FALSIFIED if it lies above.
- **Part (b):** Mixtral-8x7B on e4b's hybrid training path, eight AdamW steps, three seeds. P5 asks whether the largest
  loss gap between the two token-gather orders (`E4B_HYBRID_TRAIN_GATHER=rows` and `tokens`), as a median over the
  seeds, falls to 0.01 or less with fp32 router logits (`G_f`), read only when the bf16 router's (`G_b`) is at least
  0.03. P6 asks the same of the gap between the two cards, at bars of 0.05 and 0.15. P7 bounds the switch's cost.

**Part (a): P1 reads FALSIFIED on `frl-qwen3-5090-1`, `frl-olmoe-5090-1` and `frl-mixtral-l40s-1`, and HELD on
`frl-qwen3-l40s-1` and `frl-qwen36-5090-1`. Per family: OLMoE FALSIFIED, Qwen3.6-35B-A3B HELD, Mixtral-8x7B FALSIFIED,
and Qwen3-30B-A3B FALSIFIED (FALSIFIED on the RTX 5090, HELD on the L40S). Part (b): P5 reads FALSIFIED on the L40S and
UNTESTED on the H100 NVL, P6 UNTESTED, so part (b) reads FALSIFIED; P7 HELD on both boxes. P2, P3, P4 and P8 are
REPORTED. Nothing is VOID, and no process was refused by a binding check.** `bench/frl/frl_reduce.py` at `main`,
byte-identical to the copy every box staged, writes each box's `frl_verdict.json` byte for byte from the receipts
committed here, and its lane reduction over the seven reads the answers above.

**A recorded exception to AGENTS.md section 10 (2026-12-24, #2340).** Section 10, as it stood when this lane merged,
would void all seven runs: when a lane's change "merges with different package code than the box installed, the run is void
and is re-run". The boxes installed package tree `03f28da5`; #2228 merged the lane's registration and kit as `e769f814`, on
tree `ada07ce5`. This note compares those two trees. The results merged later, in #2233, after further package changes;
section 10 is about the merge of the lane's own change, so a later results merge is outside it.
- **What changed between them:** `recipe.py` only (#2225, the QLoRA footprint estimate). It adds three constants and three
  functions, and changes three functions: `estimate_qlora_footprint`, `_grouped_nf4_backward` and
  `grouped_nf4_padded_rows_bound`.
- **Loaded at import, never called.** The package's `__init__.py` imports `recipe.py`, so every FRL process loaded that
  file. No changed function ran in any of them: outside `recipe.py` the package only re-exports
  `estimate_qlora_footprint`, and no file of this lane's kit names any of the six.
- **No figure here comes from the estimator.** The flips are counted from recorded top-k sets. The losses and step times are
  recorded by the processes, and the peaks are `torch.cuda.max_memory_allocated()`.
- **The evidence** is reading the code, and an import trace of both trees on CPU. No box was re-run on the later tree.
- **The maintainer keeps the lane's eight claim rows** as an exception under #2340. It is not a precedent: a lane whose
  changed code is called gets no such exception.

## What it means

- **On three of the four families, fp32 router logits did not bring local route flips under the registered bar.** On
  OLMoE and Mixtral they left them almost where they were: 378 against 383 and 273 against 286 (ratios 0.987 and 0.955).
  On Qwen3-30B-A3B they removed 44% on the RTX 5090 (ratio 0.562, interval 0.524 to 0.604, wholly above the bar) and 53%
  on the L40S (0.467, interval 0.436 to 0.49997, just under it); the family's answer is FALSIFIED by the registration's
  rule for that family (FALSIFIED on either card). On Qwen3.6-35B-A3B they removed 54% (0.460, interval 0.431 to 0.492):
  HELD.
- **On the boxes that read FALSIFIED, fp32 router logits do not remove most local route flips.** A local flip is, by
  RFM's definition, what a change in the router's input alone does: only
  the layer below ran on the other path. With fp32 logits that input still flips 0.56 (Qwen3-30B-A3B, RTX 5090), 0.99
  (OLMoE) and 0.95 (Mixtral) times as many decisions as with bf16 logits. On the two Qwen families about half do go
  away, and the two routers flip mostly different decisions (P3). The registration's words for a FALSIFIED are "fp32
  router logits do not remove most local flips there", and it licenses no claim about which rounding drives them:
  nothing here says which rounding moved the hidden state.
- **On Mixtral, fp32 router logits did not shrink the loss divergence.** Across the two gather orders, on the L40S the
  median largest gap over eight steps is 0.108 with fp32 logits against 0.082 with bf16 ones (bar 0.01). On the H100 NVL
  the bf16 router's gap, 0.027, is under the 0.03 that tests the prediction, so it is UNTESTED there; the fp32 router's
  is 0.042. Across the two cards the medians are 0.106 and 0.177 with fp32 logits against 0.127 and 0.109 with bf16
  ones, under the 0.15 that tests that prediction, so P6 is UNTESTED. The registration's words for part (b) FALSIFIED
  are "fp32 router logits do not bring that divergence under the bars. No mechanism is licensed by this alone."
- **The switch is cheap:** on both cards and both arms the fp32 router's median step time is 0.997 to 1.011 times the
  bf16 router's, and its training-phase peak 3.1 to 7.1 MiB higher (bars 1.10 and 256 MiB).

## The lane's answers

The registration reads the parts separately and combines no verdict across them.

| part | the registration's rule | the boxes | answer |
|---|---|---|---|
| (a), OLMoE | P1's verdict on its box | `frl-olmoe-5090-1` FALSIFIED | **FALSIFIED** |
| (a), Qwen3.6-35B-A3B | P1's verdict on its box | `frl-qwen36-5090-1` HELD | **HELD** |
| (a), Mixtral-8x7B | P1's verdict on its box | `frl-mixtral-l40s-1` FALSIFIED | **FALSIFIED** |
| (a), Qwen3-30B-A3B | HELD if HELD on both cards; FALSIFIED if FALSIFIED on either | `frl-qwen3-5090-1` FALSIFIED, `frl-qwen3-l40s-1` HELD | **FALSIFIED** |
| (b) | HELD if P5 is HELD on both boxes and P6 is HELD; FALSIFIED if P5 is FALSIFIED on either box or P6 is FALSIFIED | P5: `frl-step-mixtral-l40s-1` FALSIFIED, `frl-step-mixtral-h100nvl-1` UNTESTED; P6 UNTESTED | **FALSIFIED** |
| cost | P7, per box | `frl-step-mixtral-l40s-1` HELD, `frl-step-mixtral-h100nvl-1` HELD | **HELD**, **HELD** |

The lane reduction, `python bench/frl/frl_reduce.py --lane BOX=DIR ...` over copies of the seven boxes' directories,
prints:

```
FRL_LANE {"answers": {"a": {"olmoe": "FALSIFIED", "qwen36": "HELD", "mixtral": "FALSIFIED", "qwen3": "FALSIFIED"}, "b": "FALSIFIED", "cost": {"frl-step-mixtral-l40s-1": "HELD", "frl-step-mixtral-h100nvl-1": "HELD"}}, "P4": "REPORTED", "P6": "UNTESTED"}
```

## Part (a): the five route boxes side by side

Each box ran eight processes: R1, C1, R2 and C2 under `FRL_ROUTER=bf16`, then the same four under `fp32`. Arm R computes
the experts in bf16 and arm C in fp32 from the same NF4 bytes; each process runs a full pass and two local passes (the
even, then the odd, layers fed R1's saved inputs). Each router variant is compared within itself, against its own R1.
Counts are over layers 1 to N-1. The ulp is the bf16 spacing at R1's own k-th and (k+1)-th logits.

| | `frl-qwen3-5090-1` | `frl-qwen3-l40s-1` | `frl-olmoe-5090-1` | `frl-qwen36-5090-1` | `frl-mixtral-l40s-1` |
|---|---|---|---|---|---|
| model @ revision | Qwen3-30B-A3B @`ad44e777` | Qwen3-30B-A3B @`ad44e777` | OLMoE-1B-7B-0924-Instruct @`7f1c97f4` | Qwen3.6-35B-A3B @`995ad96e` | Mixtral-8x7B-Instruct-v0.1 @`eba92302` |
| layers x experts, top-k | 48 x 128, 8 | 48 x 128, 8 | 16 x 64, 8 | 40 x 256, 8 | 32 x 8, 2 |
| tokens; local decisions per pass | 2,048; 96,256 | 2,048; 96,256 | 2,048; 30,720 | 2,048; 79,872 | 4,096; 126,976 |
| GPU, driver | RTX 5090, 615.71.09 | L40S, 595.99.02 | RTX 5090, 595.91.07 | RTX 5090, 615.71.09 | L40S, 615.71.09 |
| host CPU | AMD Ryzen Threadripper 3960X | Intel Xeon w9-3595X | AMD EPYC 7763 | AMD EPYC 7713 | AMD EPYC 9474F |
| local flips, bf16 router (`n_b`) | 2,157 (2.24%) | 2,590 (2.69%) | 383 (1.25%) | 2,882 (3.61%) | 286 (0.23%) |
| local flips, fp32 router (`n_f`) | 1,213 (1.26%) | 1,209 (1.26%) | 378 (1.23%) | 1,327 (1.66%) | 273 (0.22%) |
| `r = n_f / n_b` | 0.562 | 0.467 | 0.987 | 0.460 | 0.955 |
| `p = n_f / (n_f + n_b)`, exact 95% interval | 0.360 (0.344 to 0.376) | 0.318 (0.303 to 0.333) | 0.497 (0.461 to 0.533) | 0.315 (0.301 to 0.330) | 0.488 (0.446 to 0.531) |
| `r`'s interval, against 0.5 | 0.524 to 0.604 | 0.436 to 0.49997 | 0.854 to 1.141 | 0.431 to 0.492 | 0.806 to 1.131 |
| **P1** | **FALSIFIED** | **HELD** | **FALSIFIED** | **HELD** | **FALSIFIED** |
| P2: accumulated flips, bf16 / fp32 | 13,084 / 11,768 | 14,185 / 11,828 | 1,627 / 1,603 | 16,898 / 13,922 | 1,804 / 1,774 |
| P3, paired (bf16 processes): both / bf16 only / fp32 only | 185 / 1,972 / 1,035 | 212 / 2,378 / 939 | 192 / 191 / 147 | 135 / 2,747 / 1,178 | 158 / 128 / 101 |
| P3: local flips within 1 ulp, bf16 / fp32 | 2,149 / 1,211 | 2,551 / 1,208 | 283 / 241 | 2,877 / 1,327 | 203 / 193 |
| P3: of them exact ties (bf16) | 1,138 | 1,340 | 126 | 1,656 | 82 |
| P3: decisions tied exactly, bf16 / fp32 | 9.29% / 0 | 9.40% / 0 | 1.55% / 0 | 19.92% / 1 decision | 0.23% / 0 |
| switch: most exactly-bf16 logits in a layer under fp32 (bar: under 1%) | 0.0034% | 0.0034% | 0.0046% | 0.0029% | 0.0244% |
| R2 repeats R1, C2 repeats C1 (sets and logit bytes), both routers | yes | yes | yes | yes | yes |
| verdict file's sha256 (the box's, rewritten here byte for byte) | `02cd9f61...` | `86716ee3...` | `84dde1af...` | `cbf5b2f7...` | `1a1b8cc9...` |
| cost, USD (worst case) | 0.421 (3.60) | 0.568 (3.60) | 0.328 (3.60) | 1.166 (3.60) | 0.642 (4.00) |

The percentages after `n_b` and `n_f` are of the local decisions per pass. Every interval is above or below 0.5 by its
whole width, except the L40S's Qwen3-30B-A3B reading: its upper end, 0.49997, is 0.00003 under the bar. It is HELD by
the reducer's exact integer test (the binomial tail at the bar is 0.0249, under 0.025), and an independent recomputation
of the interval agrees.

### P1, family by family

- **Qwen3-30B-A3B.** The bf16 router flips 2,157 local decisions on the RTX 5090 and 2,590 on the L40S; the fp32 router
  flips 1,213 and 1,209. The two cards differ in the bf16 count, not the fp32 one, and that moves the ratio across the
  bar: 0.562 (FALSIFIED) against 0.467 (HELD). The family's answer is FALSIFIED.
- **Qwen3.6-35B-A3B.** 2,882 against 1,327, 0.460: HELD. It has the most exact bf16 ties of the five (19.92% of all
  decisions, 1,656 of its local flips).
- **OLMoE.** 383 against 378, 0.987: FALSIFIED. A quarter of its bf16 local flips (100 of 383) sit more than one ulp
  from a tie.
- **Mixtral-8x7B.** 286 against 273, 0.955: FALSIFIED. Its router chooses 2 of 8, and 83 of its 286 bf16 local flips sit
  more than one ulp from a tie. Its local flips are the rarest of the five (0.23% of decisions, at 4,096 tokens).

The registration reads P1 against what independent perturbations of the two boundary logits would give, a ratio of about
0.71 ("Reading P1 against what independence predicts"); a bar of 0.5 needs their correlation to be at least about 0.5.
The two Qwen families read 0.460 to 0.562, the other two 0.955 and 0.987, both above 0.71. That section's model assumes
perturbations under one ulp; on OLMoE and Mixtral, P3's margins show many local flips well beyond one. This is a reading
aid, and licenses nothing.

### P2: accumulated flips, reported

C1's full pass against R1's, over layers 1 to N-1: fewer under the fp32 router on every box (11,768 against 13,084 on
Qwen3-30B-A3B's RTX 5090; 1,774 against 1,804 on Mixtral). Per layer in `frl_verdict.json` (`numbers.P2`). No licence.

### P3: the paired diagnostic, the margins and the ties, reported

- **The paired diagnostic.** On the bf16 processes' own hidden states, each local decision is counted as flipped by the
  bf16 decision, by the fp32 shadow's decision (the fp32 copy's top-k on the same input), or by both. On the two Qwen
  families the two rarely flip the same decision (both: 185 of Qwen3-30B-A3B's 2,157 bf16 flips on the RTX 5090, 135 of
  Qwen3.6's 2,882). On OLMoE half of the bf16 flips also flip under the fp32 decision (192 of 383), and on Mixtral more
  than half (158 of 286).
- **The margins.** Every local flip of either router on Qwen3-30B-A3B and Qwen3.6 sits within 2 ulps of a tie except
  two: one on Qwen3.6 (bf16, between 8 and 16 ulps) and one on Qwen3-30B-A3B's L40S (fp32, between 2 and 4). On OLMoE 23
  bf16 and 34 fp32 local flips sit beyond 4 ulps, on Mixtral 17 and 18. The tables by layer and ulp bin are in
  `frl_verdict.json` (`tables.P3.margins`).

| local flips by R1's margin, bf16 / fp32 router | `frl-qwen3-5090-1` | `frl-qwen3-l40s-1` | `frl-olmoe-5090-1` | `frl-qwen36-5090-1` | `frl-mixtral-l40s-1` |
|---|---|---|---|---|---|
| exactly 0 | 1,138 / 0 | 1,340 / 0 | 126 / 0 | 1,656 / 1 | 82 / 0 |
| (0, 1] ulp | 1,011 / 1,211 | 1,211 / 1,208 | 157 / 241 | 1,221 / 1,326 | 121 / 193 |
| (1, 2] | 8 / 2 | 39 / 0 | 50 / 62 | 4 / 0 | 40 / 37 |
| (2, 4] | 0 / 0 | 0 / 1 | 27 / 41 | 0 / 0 | 26 / 25 |
| beyond 4 | 0 / 0 | 0 / 0 | 23 / 34 | 1 / 0 | 17 / 18 |
| total | 2,157 / 1,213 | 2,590 / 1,209 | 383 / 378 | 2,882 / 1,327 | 286 / 273 |

- **The ties.** Under the bf16 router 9.29% (RTX 5090) and 9.40% (L40S) of Qwen3-30B-A3B's decisions have a margin of
  exactly zero, 19.92% of Qwen3.6's, 1.55% of OLMoE's and 0.23% of Mixtral's. Under the fp32 router none do, except one
  decision on Qwen3.6.

No licence: descriptions.

### P4: the two Qwen3-30B-A3B cards, reported

R1's full-pass top-8 sets agree across the RTX 5090 and the L40S on 83,864 of 98,304 decisions (85.31%) under the bf16
router and 86,364 (87.85%) under the fp32 router, over all 48 layers (the lane reduction's `P4`). No licence.

### The switch and the binding

The reducer's `run_void` is empty on every box. Among the checks: under `fp32` every layer's router ran its fp32 copy on
every call, the gate's logits are fp32, fewer than 1% of each layer's logits are exactly bf16 values (at most 0.0244%,
on Mixtral; a true fp32 output gives about 2^-16, 0.0015%), the copy's weight is the bf16 weight upcast bit for bit, and
the routing weights handed on have the stock router's dtype (bf16 for Qwen3, OLMoE and Qwen3.6, fp32 for Mixtral). Under
`bf16` no router is rebound and the logits are bf16. TF32 is off at start and at every receipt. Within each router, R2
repeats R1 and C2 repeats C1 in sets and logit bytes at every layer of every pass. The token ids and the versions block
are the same in all eight processes of a box, and every process records the registered sha256 of the copied files it
ran.

### Also seen, not registered

On Qwen3-30B-A3B the bf16 router's R1 and C1 are lane RFM's, byte for byte: every pass's top-8 sets and logit sha256 at
every layer equal those of `rfm-5090-1` (an RTX 5090 on an AMD EPYC 7713 host, where this box's host is an AMD Ryzen
Threadripper 3960X; the same driver) and of `rfm-l40s-1` (an L40S), in RFM's results pull requests (#2208 and #2215, not
merged). So the bf16 counts are RFM's: 2,157 local and 13,084 accumulated flips on the RTX 5090, 2,590 and 14,185 on the
L40S, and RFM's second RTX 5090 box, on a third host, read the same counts. FRL's kit, which adds the fp32 shadow and
the switch's hooks to RFM's measure, left the bf16 arm's routing unchanged.

## Part (b): the two step boxes side by side

Each box ran sixteen processes: for each seed (1689, 2711, 3733) arms R and T under each router, then seed 1689's four
again. `g(s)` is the largest absolute loss gap over the eight steps between arm T and arm R for one router and seed
(first draws); `G` is its median over the three seeds.

| | `frl-step-mixtral-l40s-1` | `frl-step-mixtral-h100nvl-1` |
|---|---|---|
| GPU, memory, driver | L40S, 46,068 MiB, 595.91.07 | H100 NVL, 95,830 MiB, 595.91.07 |
| host CPU | Intel Xeon Platinum 8558 | Intel Xeon Gold 6548Y+ |
| receipts | 16 of 16 | 16 of 16 |
| `g_b`, seeds 1689 / 2711 / 3733 | 0.0361 / 0.1011 / 0.0819 | 0.0270 / 0.0192 / 0.1997 |
| `G_b` (tested when at least 0.03) | 0.0819: tested | 0.0270: not tested |
| `g_f`, seeds 1689 / 2711 / 3733 | 0.1941 / 0.0292 / 0.1084 | 0.0340 / 0.0418 / 0.0530 |
| `G_f` (bar 0.01) | 0.1084 | 0.0418 |
| **P5** | **FALSIFIED** | **UNTESTED** |
| the repeat: largest gap to the first draw, Rb / Tb / Rf / Tf | 0 / 0 / 0 / 0 (the same losses) | 0 / 0 / 0 / 0 (the same losses) |
| P7, arm R: median step time bf16 / fp32, ratio | 2.924 s / 2.955 s, 1.011 | 2.708 s / 2.721 s, 1.005 |
| P7, arm T: median step time bf16 / fp32, ratio | 2.921 s / 2.912 s, 0.997 | 2.700 s / 2.707 s, 1.003 |
| P7, arm R: largest training-phase peak bf16 / fp32, difference | 30,965,797,888 / 30,971,008,000 B, +5,210,112 B | 31,018,685,440 / 31,021,929,984 B, +3,244,544 B |
| P7, arm T: largest training-phase peak bf16 / fp32, difference | 30,915,122,176 / 30,922,494,976 B, +7,372,800 B | 30,964,864,000 / 30,972,302,848 B, +7,438,848 B |
| **P7** (bars 1.10 and 256 MiB, each arm) | **HELD** | **HELD** |
| verdict file's sha256 (the box's, rewritten here byte for byte) | `e8ebc855...` | `4753cac9...` |
| cost, USD (worst case) | 1.726 (5.50) | 1.791 (14.25) |

- **P5 on the L40S.** The bf16 router's gaps (0.036, 0.101, 0.082) clear the 0.03 gate, so P5 is tested, and the fp32
  router's (0.194, 0.029, 0.108) have a median of 0.108, against a bar of 0.01. FALSIFIED: the gap did not shrink at
  all. Every `g_f` is largest at step 8; `g_b` at steps 5, 6 and 8.
- **P5 on the H100 NVL.** The bf16 router's median, 0.0270, is under the 0.03 gate: seed 3733 reads 0.200, but 1689 and
  2711 read 0.027 and 0.019. P5 is UNTESTED, as registered. The fp32 router's median is 0.042, and every gap on this
  card is largest at step 8.
- **The repeats.** On both cards each arm's second draw of seed 1689 has its first draw's losses at every step, exactly,
  so no comparison is UNTESTED for want of a repeat.
- **P7.** Each median is over 32 step times (four processes of eight steps) per arm and router; each peak is the largest
  over the same four processes. The largest fp32 slowdown is 1.1% (arm R on the L40S) and the largest extra peak
  7,438,848 B (7.09 MiB, arm T on the H100 NVL).

### P6: across the two cards, UNTESTED

`c` is the largest gap over the eight steps between the L40S's and the H100 NVL's losses for one arm, router and seed
(first draws), and `C` its median over the seeds whose adapter hashes match across the boxes.

| arm | router | `c`, seeds 1689 / 2711 / 3733 | `C` | tested (`C_b` at least 0.15, and the arm repeats on both boxes) |
|---|---|---|---|---|
| R | bf16 | 0.1272 / 0.0766 / 0.1745 | 0.1272 | no: 0.1272 is under 0.15 |
| R | fp32 | 0.0644 / 0.1064 / 0.1980 | 0.1064 | |
| T | bf16 | 0.1087 / 0.1894 / 0.1071 | 0.1087 | no: 0.1087 is under 0.15 |
| T | fp32 | 0.1051 / 0.1775 / 0.2141 | 0.1775 | |

**Why P6 is UNTESTED: the registration's gate, `C_b >= 0.15`, failed for both arms (R 0.1272, T 0.1087). It is not the
adapter hashes.** All three seeds' adapters bound across the two cards: every process of a seed, on either box, records
the same sha256 for all 128 adapter tensors after the re-init (the CPU generator the registration added for this), and
the same token ids, so `matching_seeds` is 1689, 2711 and 3733. Every arm repeats on both boxes under both routers. With
no arm tested, the registration reads P6 as UNTESTED. Read without the gate, the fp32 router's `C` is no smaller than
the bf16 router's on arm T (0.1775 against 0.1087) and a little smaller on arm R (0.1064 against 0.1272): a description,
not a verdict.

### P8: losses and route counts, reported

- **Losses.** Every process's eight losses are in `frl_verdict.json` (`numbers.P8.losses`). Within a card, arms R and T
  have the same loss at steps 1 and 2 for every seed and router, and part from step 3. The two routers differ from step
  1 (for seed 1689 on the L40S, 12.08594 under bf16 and 12.08897 under fp32), and so do the two cards (12.08594 on the
  L40S and 12.08788 on the H100 NVL, bf16, arm R).
- **Route counts, T against R** (decisions whose top-2 set differs, of 32,768 per step: 32 layers x 1,024 tokens): none
  at steps 1 and 2 on any seed, router or card; at step 8, 1,695 to 1,977 on the L40S and 1,687 to 1,929 on the H100
  NVL, under either router (`numbers.P8.t_vs_r`).
- **Route counts, across the cards:** at step 1, 874 to 1,032 under the bf16 router and 833 to 920 under the fp32
  router; at step 8, 2,405 to 3,276 and 2,658 to 2,983 (the lane reduction's `P8_cross_card`).

No licence: descriptions. The registration's licence for part (b) FALSIFIED says P8's route counts are descriptions.

### The binding, part (b)

The reducer's `run_void` is empty on both boxes. Among the checks: every process is the step receipt its name says, with
its arm's gather flag at enable and in every module's counters, all 32 modules enabled and called, the family block
Mixtral's, the fixture 8 x 128 at its seed, eight finite losses and step times, and a training-phase peak; the
environment without the deterministic mode; the switch as in part (a), with fp32 routing weights for Mixtral under both
routers; every adapter tensor hashed after the re-init, the gate hook's calls at every layer, and 8 steps of top-2 sets;
the copied files' registered sha256; one versions block per box.

## The boxes

All seven launched from `b2f64d22` after the owner line on #2224 at 23:55:44Z on 2026-12-16, and each finished with all
its receipts. The launcher recorded every one as OK, and each instance's teardown is proven in the receipt store.

| box | card | host CPU, logical CPUs visible | launcher start to finish (UTC) | USD (worst case) |
|---|---|---|---|---|
| `frl-qwen3-5090-1` | RTX 5090 | AMD Ryzen Threadripper 3960X, 48 | 12-16 23:58:11 to 12-17 00:20:34 | 0.421 (3.60) |
| `frl-qwen3-l40s-1` | L40S | Intel Xeon w9-3595X, 120 | 12-16 23:58:53 to 12-17 00:33:17 | 0.568 (3.60) |
| `frl-olmoe-5090-1` | RTX 5090 | AMD EPYC 7763, 256 | 12-16 23:59:32 to 12-17 00:09:12 | 0.328 (3.60) |
| `frl-qwen36-5090-1` | RTX 5090 | AMD EPYC 7713, 128 | 12-17 00:00:12 to 00:22:31 | 1.166 (3.60) |
| `frl-mixtral-l40s-1` | L40S | AMD EPYC 9474F, 96 | 12-17 00:10:01 to 00:34:55 | 0.642 (4.00) |
| `frl-step-mixtral-l40s-1` | L40S | Intel Xeon Platinum 8558, 192 | 12-16 23:57:33 to 12-17 01:04:08 | 1.726 (5.50) |
| `frl-step-mixtral-h100nvl-1` | H100 NVL | Intel Xeon Gold 6548Y+, 128 | 12-16 23:56:53 to 12-17 00:35:07 | 1.791 (14.25) |

The seven cost USD 6.642 together, against the owner line's ceiling of USD 38.15; the GPU pre-flight's USD 0.115 is not
among them. Each box's README gives its registration record, package tree, model, fixture and timeline:
[`frl-qwen3-5090-1`](receipts/frl-qwen3-5090-1/README.md), [`frl-qwen3-l40s-1`](receipts/frl-qwen3-l40s-1/README.md),
[`frl-olmoe-5090-1`](receipts/frl-olmoe-5090-1/README.md), [`frl-qwen36-5090-1`](receipts/frl-qwen36-5090-1/README.md),
[`frl-mixtral-l40s-1`](receipts/frl-mixtral-l40s-1/README.md),
[`frl-step-mixtral-l40s-1`](receipts/frl-step-mixtral-l40s-1/README.md),
[`frl-step-mixtral-h100nvl-1`](receipts/frl-step-mixtral-h100nvl-1/README.md).

- **Code:** experts4bit-qlora 0.58.1 at `b2f64d22`, torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2; the
  step boxes also grouped-nf4-gemm 0.51.0 at `30adb1bf`. The launch commit's package tree, `03f28da5`, is `main`'s from
  #2220 to #2223, before #2225 changed the QLoRA footprint estimate, which this lane does not call.
- **Registered first:** `registration/frl` was created with the registration alone (`17dd8ca6`, 20:45:30Z), then took
  Amendment 1 alone (`b4853eab`, 23:01:49Z), the kit and pre-flight (`449dc34c`, 23:43:34Z) and the launcher manifests
  (`b2f64d22`, 23:45:48Z), all on 2026-12-16 (GitHub's record of the branch). Each box's `registration.json` names
  `bench/frl/FRL-PREREG.md` as `pushed` on that branch, and `scripts/check_premerge_receipts.py` finds its bytes and the
  package tree on `main`.
- **The staged kit:** every box staged the kit files of `b2f64d22`, and each is byte-identical to the same file at
  `main` (`STORE-ONLY.sha256`, "same bytes", checked by `tests/test_receipt_sums.py`).

## The GPU pre-flight (not a reading)

Before the paid boxes, `frl-preflight-5090-1` ran the whole kit on one RTX 5090 (driver 610.57.04) from `449dc34c`,
under its own owner line on #2224 (23:44:10Z), on random-weight stand-ins of the four families (hidden width 128). It
measured nothing about any real model. Every process exited 0, and its check (`bench/frl/preflight/check_preflight.py`)
read `PREFLIGHT ALL OK`. On the stand-ins the box's own reducer reads VOID wherever a stand-in carries a family block
(OLMoE, Qwen3.6 and Mixtral, in both stages), because the stand-in's hidden width, 128, is not the registered one; that
is expected there. USD 0.115, from 23:44:37Z to 23:54:21Z. Its receipts are only in the receipt store, as lane RLG's GPU
pre-flight's are.

## What it licenses

Each box is read alone; the answers are read per part. In the words of the registration's licence table
(`FRL-PREREG.md`, "What a result licenses"):

- **P1 HELD:** "On that family and card, at that fixture, fp32 router logits remove at least half of the local route
  flips that bf16 logits produce. A later pull request may cite it when proposing an fp32 router." Not licensed: "Any
  default change; other families, fixtures or cards; training quality; a claim about why."
- **P1 FALSIFIED:** "fp32 router logits do not remove most local flips there." Not licensed: "A claim about which
  rounding drives them."
- **(b) FALSIFIED:** "fp32 router logits do not bring that divergence under the bars. No mechanism is licensed by this
  alone. P8's route counts are descriptions." Not licensed: "A defect claim; a claim that routing is or is not the
  amplifier."
- **P7:** "The measured cost of the switch on that card and arm." Not licensed: "Any other path, placement or size."
- **Any UNTESTED or VOID:** "Nothing. One re-ask may be registered by amendment, naming the cause." This covers P5 on
  the H100 NVL and P6.
- **P2, P3, P4 and P8** read REPORTED; the licence table gives them no row.
- **The answers** (registration, "The lane's answers"): "A family named in a claim needs its own tested box."
- **Amendment 1** changes no licence: "No arm, statistic, prediction, bar, box or cost moves"
  (`FRL-PREREG-AMENDMENT-1.md`).

Per box:

| box | reading | what it licenses |
|---|---|---|
| `frl-qwen3-5090-1` | P1 FALSIFIED | fp32 router logits do not remove most local flips on Qwen3-30B-A3B on this RTX 5090 |
| `frl-qwen3-l40s-1` | P1 HELD | on Qwen3-30B-A3B and this L40S, at this fixture, fp32 router logits remove at least half of the local flips; the family's answer is still FALSIFIED |
| `frl-olmoe-5090-1` | P1 FALSIFIED | fp32 router logits do not remove most local flips on OLMoE on this RTX 5090 |
| `frl-qwen36-5090-1` | P1 HELD | on Qwen3.6-35B-A3B and this RTX 5090, at this fixture, fp32 router logits remove at least half of the local flips |
| `frl-mixtral-l40s-1` | P1 FALSIFIED | fp32 router logits do not remove most local flips on Mixtral-8x7B on this L40S |
| `frl-step-mixtral-l40s-1` | P5 FALSIFIED, P7 HELD | with P5 it makes part (b) FALSIFIED: fp32 router logits do not bring Mixtral's gather-order divergence under the bars; the switch's measured cost on this L40S, per arm |
| `frl-step-mixtral-h100nvl-1` | P5 UNTESTED, P7 HELD | nothing from P5; the switch's measured cost on this H100 NVL, per arm |

Each licence is a proposal a later pull request may cite. This one changes no gate, no default and no code.

## What it does not show

- **Why.** Neither a HELD nor a FALSIFIED says which rounding drives the flips, and part (b)'s FALSIFIED names no
  mechanism. P3's tables are descriptions.
- **One card per family, two for Qwen3-30B-A3B, one fixture.** Part (a) read 2,048 tokens of Alpaca text (4,096 on
  Mixtral) with one perturbation, fp32 expert compute at one layer. Qwen3-30B-A3B's two cards fall on opposite sides of
  the bar, and the L40S's HELD is 0.00003 inside it.
- **Forward routing only in part (a):** no gradient, loss or training step.
- **Part (b) is eight steps on random token ids**, Mixtral-8x7B only, all experts in VRAM, without the deterministic
  mode, three seeds. Not longer training, other families or placements, or training quality.
- **The H100 NVL did not test P5**, and P6 was tested on neither arm: the bf16 router's own gaps were under the gates.
- **The fp32 router is bench code in the kit.** No package code, gate or default moved, and nothing here proposes one.

## Where each number comes from

Every number above was recomputed from the receipts committed here by a script separate from the reducer (its own set
comparison, its own Clopper-Pearson bounds from exact binomial tails, its own bf16 spacing), and agrees with each box's
`frl_verdict.json` and with the lane reduction.

- **The verdicts:** each box's `frl_verdict.json` (`verdicts`, `run_void`, `licence`, `numbers`, `tables`);
  `bench/frl/frl_reduce.py` at `main` (sha256 `b577b7b4...`, the same as every box's staged copy) run on a copy of each
  box's directory writes it byte for byte, and its stdout equals each box's `logs/reduce.log`. The answers, P4, P6 and
  P8's cross-card counts: the same reducer's `--lane` over the seven copies.
- **P1:** in `receipts/route_{R,C}_1_{b,f}.json`, `passes.full[L].sets_hex` of R1 against `passes.local0[L]` (odd L) and
  `passes.local1[L]` (even L) of C1, layers 1 to N-1; the reducer's `numbers.P1` and `numbers.local_flips`.
- **P2:** `passes.full[L].sets_hex` of C1 against R1; `numbers.P2`.
- **P3:** `shadow_sets_hex` in `route_R_1_b.json` and `route_C_1_b.json` for the paired counts; R1's `margins[L]`
  (`l8_hex`, `l9_hex`) for the margins and ties; `tables.P3`.
- **P4:** `passes.full[L].sets_hex` of `route_R_1_{b,f}.json` in `receipts/frl-qwen3-5090-1/` and
  `receipts/frl-qwen3-l40s-1/`.
- **The switch and the repeats:** each receipt's `frl` block (`router`, `probe_dtype`, `switch`, `tf32_at_start`,
  `tf32_at_receipt`, `evidence[L]`: `calls`, `logits`, `bf16_exact`, `logits_dtypes`, `weights_dtypes`,
  `weight_bits_equal`; `copies`), and `passes.*[L].logits_sha256` and `logits_dtype` of R2 and C2 against R1 and C1.
- **P5, P6, P7, P8:** in `receipts/step_{R,T}_{b,f}_<seed>_<draw>.json`, `losses`, `step_s`, `peak_allocated_bytes`,
  `frl.adapter_sha256`, `frl.token_ids_sha256` and `frl.top_k_sets`; the reducer's `numbers.P5`, `numbers.P7`,
  `numbers.P8`, `numbers.repeat`, `numbers.repeat_gap` and `seeds`, and the lane reduction's `P6` and `P8_cross_card`.
- **The boxes:** `forensics.txt`, the process logs' `host CPUs` line, `summary.txt` (the tripwire's line, the bake) and
  `outer.log` in each box's directory.
- **Push and merge times:** GitHub's record of the `registration/frl` branch and of #2228; the owner lines on #2224.
- **Costs, launch-to-finish times, launcher statuses and teardowns:** the launcher's receipts, which are only in the
  receipt store. For the pre-flight, its launcher receipt and its `summary.txt`, also only in the store.
