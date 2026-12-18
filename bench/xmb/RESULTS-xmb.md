# XMB read: one MoE dispatch per four micro-batches makes P140's layer-major step 1.321 times as fast on one RTX 5090

Registered in [`XMB-PREREG.md`](XMB-PREREG.md); the work item is #2245 and the change is #2246, merged to `main` at
`66ebfb29`. The registration was pushed alone on the protected branch `registration/xmb` (`970dffb9`) before any code on
that branch and before any box.

**The question.** `layer_major_step` dispatches each layer's MoE block once per micro-batch. With `moe_group=g` it runs
each group of `g` micro-batches through the block as one dispatch. On P140's configuration (Qwen3-30B-A3B under expert
offload, `enable_fast_train(dgrad=True)`, P140's recipe and data, one RTX 5090), is the step faster at `g` = 4 and at
`g` = 2 than at `g` = 1, inside the card's memory, without a gross change to its losses and gradients, and does it
reach the same held-out loss?

**The reading is the spare's, `xmb-5090-2`: LICENSED.** The lane's verdict is `g = 4`'s.
- **g = 4: LICENSED.** S_4 = 1.3211 (the smaller of two pairs, 1.3367 and 1.3211), inside the predicted band
  [1.07, 1.55] and above the 1.05 bar. The gross checks held, the held-out loss is within 0.0028 of `g = 1`'s (N3
  HELD, bar 0.02), and the timed peak is 8,503,014,400 B against a 24 GiB bar.
- **g = 2: NUMERICS_FALSIFIED.** S_2 = 1.2075 is inside its band [1.04, 1.32], but N3 failed: the held-out gap is 0.0216
  against 0.02. Issue #2253 asks why; no further run at `g = 2` until it is answered.
- **The first box, `xmb-5090-1`, is VOID** (two self-pairs outside [0.97, 1.03]) and void under AGENTS.md section 10 as
  well. Its numbers are reported [beside the spare's](#the-void-box), never in its place.
- **The reducer reproduces both verdicts.** `bench/xmb/xmb_reduce.py`, the copy each box staged, writes each box's
  `verdict.json` from the receipts committed here, byte for byte ([below](#re-deriving-the-verdicts)).

## The reading (`xmb-5090-2`)

| arm | G1a | G2a | G4a | G4b | G2b | G1b |
|---|---|---|---|---|---|---|
| median s/step (32 timed steps) | 1.5319 | 1.2567 | 1.1460 | 1.1482 | 1.2562 | 1.5170 |
| held-out loss after 34 steps | 1.0701 | 1.0844 | 1.0476 | 1.0769 | 1.0888 | 1.0600 |
| timed peak allocated (B) | 7,912,820,224 | 8,231,709,184 | 8,501,878,784 | 8,503,014,400 | 8,231,709,184 | 7,912,820,224 |

The arms ran in that order, in one process, each from one hash-checked adapter snapshot. Self-pairs (later draw over
earlier): G1b/G1a 0.9903, G2b/G2a 0.9997, G4b/G4a 1.0020, all inside [0.97, 1.03].

| term | rule | g = 4 | g = 2 |
|---|---|---|---|
| the VOID terms (records, pins, 48 layers, stagings 96 then 95, engagement, the snapshot, memory at arm start, self-pairs) | none holds | passed | passed |
| M_g | timed peak <= 24 GiB, no OOM | 8,503,014,400 B | 8,231,709,184 B |
| G1_g | the warm-up guard's grouped losses within a relative 1e-2 of the stock forward's | 0.00942 | 0.00942 |
| G2_g | step-0 adapter-gradient cosine against G1a >= 0.9, both arms | 0.9827, 0.9827 | 0.9817, 0.9818 |
| S_g | `min(median(G1a) / median(Ga), median(G1b) / median(Gb))` >= 1.05 | **1.3211** (1.3367, 1.3211) | **1.2075** (1.2190, 1.2075) |
| N3_g | `|mean(H(Ga), H(Gb)) - mean(H(G1a), H(G1b))|` <= 0.02, tested since G1's draws are 0.0101 apart | 0.0028, HELD | **0.0216, FALSIFIED** |
| verdict | | **LICENSED** | **NUMERICS_FALSIFIED** |

- **Engagement.** Every G1 step counted no grouped dispatch; every G2 step 192 dispatches and every G4 step 96, each over
  384 micro-batch passes (the forward and the reentrant checkpoint's recompute, 48 layers). Every arm staged 96 layers
  at step 0 and 95 at every later step, as `g = 1` does.
- **The warm-up.** The change's split check passed at `g = 2` and `g = 4` (no `LayerMajorDriftError`: N0 as
  predicted). Its grouped-against-stock readings are the G1 terms above: the largest relative difference is 0.00942, on
  the fourth micro-batch, under the change's own warning line of 1e-2 by 0.00058.

## g = 2: which check failed, and by how much

The registration's consequence for NUMERICS_FALSIFIED is quoted [below](#what-it-licenses). The check that failed is
N3, the held-out comparison, and only N3:

| `g` | draws | mean | gap to G1's mean (1.0651) | bar |
|---|---|---|---|---|
| 1 | 1.0701, 1.0600 | 1.0651 | | |
| 2 | 1.0844, 1.0888 | 1.0866 | +0.0216 | 0.02: FALSIFIED by 0.0016 |
| 4 | 1.0476, 1.0769 | 1.0622 | -0.0028 | 0.02: HELD |

- Every other term at `g = 2` passed: the speed, the memory, both gross checks.
- **The pattern is not monotonic in `g`.** `g = 2`'s gap is larger than `g = 4`'s, and of the opposite sign. Both G2
  draws lie above both G1 draws; the G4 draws lie one below and one above them.
- **Same-arm spreads on this box:** G1 0.0101, G2 0.0044, G4 0.0293. G4's own two draws are further apart than the bar.
  N3's UNTESTED rule reads G1's spread only, so `g = 4`'s spread does not change its verdict.
- **The registration's power statement applies.** It estimated the difference of two two-draw means at a standard
  deviation of very roughly 0.005, under which a true gap of 0.02 passes about half the time. `g = 2`'s 0.0216 is in that
  region.
- **No cause is offered.** This file does not explain the pattern. Issue #2253 asks why, before any further run at
  `g = 2`.

## Against the predictions

| prediction (registered) | reading |
|---|---|
| N0: both warm-up guards pass, about 95 % | both passed |
| N1: G4's step-0 losses not all byte-equal to G1a's, about 75 %; G2's likewise, about 70 % (premise: G1a and G1b equal) | premise held; G4's and G2's differ from G1a's |
| N2: G1a against itself, cosine 1 and zero differences | so |
| N2: G1b's median per-tensor difference the smallest of the other five | 0.0152, against about 0.295 to 0.302 for G2 and G4 |
| N2: G2's and G4's larger, about 85 % | so |
| N2: G4's global cosine against G1a at least 0.99, about 80 % | **missed**: 0.9827 and 0.9827 (G2: 0.9817 and 0.9818) |
| N2: every `lora_A` gradient exactly zero in every arm | 96 zero-reference tensors in every arm, each compared arm's norm 0.0 |
| census: every adapter-delta call on the single padded block | so: 26,112 calls per G1 arm, 13,056 per G2 arm, 6,528 per G4 arm, none on another route |
| census: no dispatch on grouped-nf4-gemm's dense route | `ROUTE_STATS` counted zero calls in every key in every arm, the non-dense ones included, so it shows no dense call but not which route each call took |
| census: G4's prefill launches on taller tiles (a larger share of 32- and 64-row launches, a smaller share of 16-row) | taller: G1a's launches by tile height 16 / 32 / 64 / 128 are 16.8 / 63.0 / 20.1 / 0.2 %, G4a's 0 / 0.9 / 68.8 / 30.3 %; the 32-row share fell, not rose |
| S_4 in [1.07, 1.55], point about 1.25 | 1.3211, inside |
| S_2 in [1.04, 1.32], point about 1.15 | 1.2075, inside |
| M_4: G4's timed peak within [0, +1.0] GiB of G1's, point about +0.5 GiB | +0.550 GiB (590,194,176 B) |
| N3 HELD for `g = 4` and `g = 2`, about 75 % each | HELD at `g = 4`; FALSIFIED at `g = 2` |
| G1 and G2 hold for both `g`, about 95 % | both held for both |
| the lane LICENSED, about 55 % | LICENSED |

**Reported (no verdict rests on these):** the untrained held-out loss 4.2481; `S_4 >= S_2` (true); G1's median against
P140's L1 (2.597 s), 0.590, on another stack and host, so no bar.

## The void box

`xmb-5090-1` ran the same registration, kit and fixture from `379d3755` on another host (a Ryzen Threadripper 3960X with
a PCIe gen 4 link, pinned host-to-device ceiling 27.13 GB/s, against the spare's Ryzen 9 7950X, gen 5, 43.67 GB/s).

- **VOID by the registration's rule:** self-pairs G1b/G1a 1.0456 and G2b/G2a 0.9065, outside [0.97, 1.03] (G4b/G4a
  0.9860). A self-pair outside the band voids the arms, so no `g` is read.
- **Void under AGENTS.md section 10 as well:** it installed the change on `main` as it stood before #2205 and #2248, so
  its package tree (`2b6641b7`) was never on `main`. `scripts/check_premerge_receipts.py` refuses its
  `registration.json`, which is therefore kept in the receipt store only ([its README](receipts/xmb-5090-1/README.md)).
- **Its numbers, beside the spare's and not in place of them:**

| arm | G1a | G2a | G4a | G4b | G2b | G1b |
|---|---|---|---|---|---|---|
| `xmb-5090-1` median s/step (void) | 2.5327 | 2.3489 | 1.9893 | 1.9613 | 2.1293 | 2.6483 |
| `xmb-5090-2` median s/step | 1.5319 | 1.2567 | 1.1460 | 1.1482 | 1.2562 | 1.5170 |
| `xmb-5090-1` held-out (void) | 1.0709 | 1.1165 | 1.0720 | 1.0862 | 1.0596 | 1.0652 |
| `xmb-5090-2` held-out | 1.0701 | 1.0844 | 1.0476 | 1.0769 | 1.0888 | 1.0600 |

- The two boxes' warm-ups (the guards' readings, the snapshot hash) and every arm's step-0 losses are the same bits.
- One VOID followed by a reading that is not VOID: the registration's stop rule (two consecutive VOID or HARNESS_ERROR
  results) is not met.

## The boxes

| box | card | host CPU, logical CPUs visible | launcher start to finish (UTC, 2026-12-17) | USD (worst case) | reading |
|---|---|---|---|---|---|
| [`xmb-5090-1`](receipts/xmb-5090-1/README.md) | RTX 5090 | AMD Ryzen Threadripper 3960X, 48 | 12:35:42 to 13:09:14 | 0.554 (3.80) | VOID |
| [`xmb-5090-2`](receipts/xmb-5090-2/README.md) | RTX 5090 | AMD Ryzen 9 7950X, 32 | 13:40:26 to 13:59:51 | 0.42 (3.80) | LICENSED |

- **Code (the spare):** experts4bit-qlora 0.58.1 at `fe2f67f5`, grouped-nf4-gemm 0.51.0 at `30adb1bf` (e4b CI's pin),
  torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2. The launch commit's package tree `47e45d01` is `main`'s
  at `66ebfb29`, #2246's squash-merge.
- **Registered first:** `registration/xmb` was created with the registration alone (`970dffb9`, 04:56:08Z), then took
  the change and the kit (05:01:54Z), the launcher pin (`2cc975c2`, 12:03:58Z), the offload staging test's tolerance
  (`379d3755`, 12:34:48Z, after an RTX A2000 correctness pre-flight) and `main` at `66ebfb29` (`fe2f67f5`, 13:40:08Z),
  all on 2026-12-17 (GitHub's record of the branch).
- **The owner lines** are on #2245: 12:35:29Z for `xmb-5090-1`, 13:40:09Z for the spare, each at most 1.00 USD/h, a
  2.5 h cap and a worst case of USD 3.80. Together the two boxes cost USD 0.974.
- **The premise** (the change's, the layer-major and the offload test files at each launch commit) passed 72 of 72 with
  none skipped on both boxes.
- **The kit in this pull request** is `registration/xmb`'s `bench/xmb/` and `tests/test_xmb_kit.py` at `fe2f67f5`, byte
  for byte; both boxes staged the same `xmb_box.py`, `xmb_reduce.py` and `xmb_run.sh`.

## Re-deriving the verdicts

`python bench/xmb/xmb_reduce.py --dir <a box's directory> --out verdict.json` writes the verdict.

- For each box it writes the committed `verdict.json` byte for byte (sha256 `0fa33c13...` for `xmb-5090-2`, `4915409f...`
  for `xmb-5090-1`), and its stdout is that box's `summary.txt` `XMB_VERDICT` line. That was checked under Python 3.11
  (the box's, and CI's) on Linux, and under Python 3.15 on macOS.
- The reducer adds no list of floats with `sum()`: its only arithmetic on readings is `statistics.median`, ratios and
  two-term means. So the Python-version caveat lane MNULL met does not move anything here.
- **The test:** `tests/test_xmb_results.py` runs both re-derivations and requires the bytes on any Python.

## What it licenses

In the registration's words (`XMB-PREREG.md`, "Consequence, registered now" and "The question"):

- **g = 4, LICENSED:** "a claim row for that `moe_group` on `layer_major_step` at this recipe on the RTX 5090 class, a
  STATUS clause, and a sentence in the layer-major docs naming it as an opt-in lever. No default changes: a default
  needs its own lane, on more than one card and recipe."
- **g = 2, NUMERICS_FALSIFIED:** "the RESULTS file records which check failed and by how much; an issue asks why before
  any further run." The check and its size are [above](#g--2-which-check-failed-and-by-how-much); the issue is #2253.
- **Not asked, so not licensed:** "any other model, card, recipe or `g`; a default; the stock accumulation loop (P140
  measured it)."
- **The contract at `g > 1`:** "**Not promised:** the grouped losses' and gradients' bytes." The licence rests on the
  gross checks and N3, not on byte equality.
- **The first box:** the launch rule says "if the change merges with package code other than what the box installed,
  the run is void and is re-run", which is why the spare was run.

| box | reading | what it licenses |
|---|---|---|
| `xmb-5090-1` | VOID | nothing |
| `xmb-5090-2` | LICENSED (`g = 4`); NUMERICS_FALSIFIED (`g = 2`) | one claim row, one STATUS clause and one sentence in the README's layer-major bullet: S_4 = 1.3211 for `layer_major_step(..., moe_group=4)` at P140's recipe on Qwen3-30B-A3B under expert offload on the RTX 5090 class, held-out loss within 0.02 of `g = 1`'s; for `g = 2`, this file and #2253 |

No default moves. `moe_group` stays opt-in, default 1.

## What it does not show

- **`g = 2`.** It is not licensed, and why its held-out loss parted from `g = 1`'s while `g = 4`'s did not is not known.
- **Byte equality.** At `g > 1` the losses after the split and every adapter gradient differ from `g = 1`'s in their
  bytes, as the registration found they must; the step-0 gradients' cosine to G1a's is about 0.983.
- **Equivalence of training.** N3 checks for a gross difference over 34 steps with two draws per arm. It is not an
  equivalence test, and longer training is not read.
- **Other regimes.** One card class (RTX 5090), one model (Qwen3-30B-A3B), one recipe and data slice (P140's), expert
  offload, e4b's reentrant checkpoint, `layer_major_step`, `g` = 2 and 4 only, 32 timed steps per arm on one host.
- **Why S_4 is where it is.** It is inside the band the registration derived from a cost model of the fused GEMMs and
  the host share; no term of that model was measured.

## Where each number comes from

- **The verdicts:** `receipts/<box>/verdict.json`, written on the box by `bench/xmb/xmb_reduce.py`.
- **Medians, held-out losses, peaks, stagings, engagement counts, step-0 losses and gradient comparisons, and the route
  and tile counters:** `arm_<tag>.json` (`steps`, `heldout`), as summarized in `verdict.json`'s `reporting`.
- **The warm-up, the guards, the untrained held-out loss, the load:** `warmup.json`, and `summary.txt`'s `XMB_LOAD` and
  `XMB_WARMUP` lines.
- **The box:** `summary.txt`, `outer.log`, `logs/box.log` and `forensics.txt`.
- **Push times:** GitHub's record of `registration/xmb`. **The owner lines:** #2245.
- **Cost, launch-to-finish times and teardown:** the launcher's receipts, which are only in the receipt store.
