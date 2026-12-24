# XMF, void for citation: `moe_group=4` speeds up the layer-major step on Mixtral within the held-out bar (LICENSED), and on OLMoE past the gross bar (NUMERICS_FALSIFIED)

Registered in [`XMF-PREREG.md`](XMF-PREREG.md), with [Amendment 1](XMF-PREREG-AMENDMENT-1.md); the work item is #2277.
The registration was pushed alone on the protected branch `registration/xmf` (`d87c827f`, the branch's first commit,
2026-12-17 20:02:02Z) before the kit (`ad657381`, 20:08:18Z) and before any box. The lane changes no package code: the
lever is XMB's `layer_major_step(..., moe_group=g)` (#2246) as `main` ships it.

**Both boxes' readings are void for citation (corrected 2026-12-24, #2340).** The registration says: "If `main`'s package
tree when that pull request merges is not the tree a box installed, that box's run is void and is re-run". Both boxes
installed package tree `c21188d6`. When the lane merged (`3599af93`), `main`'s was `7105ac5b`: #2274 had landed after the
boxes launched and added 218 lines to `engines/offload.py`, for `E4B_BACKWARD_PREFETCH`, opt-in and off by default. The
lane merged without a re-run, and this file did not say so.
- **What follows is kept as observations.** No claim, STATUS clause or README sentence rests on it. The claim row
  `e4b.train.xmf.moe-group-4.layer-major-offload.mixtral.5090.2026-12-18` is retired.
- **This does not say the numbers are wrong.** Whether #2274 would have changed any of them is not known: it was not
  checked before the merge.
- `scripts/check_premerge_receipts.py` passes both boxes because it asks only whether the installed tree was ever on
  `main`.
- **A new reading needs a new registration.** `main`'s defaults on this path have changed since (#2310), so it would not
  be a spare of this one.

**The question.** Lane XMB found that `moe_group=4` makes P140's layer-major step 1.321 times as fast on Qwen3-30B-A3B.
Does it speed up the same step on OLMoE-1B-7B-0924-Instruct and on Mixtral-8x7B-Instruct-v0.1, each under expert offload
on one RTX 5090 at P140's recipe, and what does it cost the held-out loss? Each family is read alone.

**The readings.** Each family's verdict for `moe_group = 4` is the first row of the registration's table that applies.

| | OLMoE (`xmf-olmoe-5090-1`) | Mixtral (`xmf-mixtral-5090-r1`) |
|---|---|---|
| **verdict** | **NUMERICS_FALSIFIED** | **LICENSED** |
| speed reading | LICENSED: S_4 = 1.3947 (draws 1.3947 and 1.4068), D_4 = 0.2506 s against the 0.044 s bar; above the band [1.053, 1.371] | LICENSED: S_4 = 1.5128 (draws 1.5140 and 1.5128), D_4 = 1.3500 s against the 0.686 s bar; inside the band [1.206, 1.765] |
| self-pairs (band [0.98, 1.02]) | G1 1.0053, G4 0.9943 | G1 0.9998, G4 1.0000 |
| G1 at `g = 4` (the warm-up guard, bar 1e-2) | **0.02096: fails** | 0.00687: holds |
| held-out at `g = 4` against `g = 1` (20 draws an arm) | **GROSS_FAIL** (G1) | **WITHIN_BAR_SHIFT**: gap -0.00901 (95% interval -0.01231 to -0.00571; bar 0.02) |
| held-out at `g = 2` against `g = 1` | NOISE: gap -0.00058 (95% interval -0.00388 to 0.00273) | not registered |
| timed peak, `G4` minus `G1` | +458,464,256 B (437 MiB) | +475,309,568 B (453 MiB) |

- **Mixtral: LICENSED.** `moe_group=4` steps 1.51 times as fast as `moe_group=1`, and over 20 draws an arm the held-out
  loss after 34 steps is 0.009 lower, a shift inside XMB's 0.02 bar on both sides (WITHIN_BAR_SHIFT). The gross checks
  held: the warm-up guard's grouped losses within a relative 0.00687 of the stock forward's, every step-0 gradient cosine
  at least 0.99806 against `G1-01`'s.
- **OLMoE: NUMERICS_FALSIFIED.** `moe_group=4` steps 1.39 times as fast, above the band predicted a priori, but the
  warm-up guard's grouped losses at `g = 4` depart from the stock forward's by a relative 0.02096, past XMB's 1e-2 bar, so
  the registration's table reads NUMERICS_FALSIFIED before the speed or the held-out contrast is consulted. The
  held-out losses themselves are reported below; they are not a reading at `g = 4`. Its consequence, an issue on the
  grouped path for OLMoE before any further run, is #2286.
- **Against the author's expectation.** OLMoE's S_4 point was put at about 1.15, inside the band about 65% and above it
  about 25%; it read 1.39, above. Mixtral's D_4 point was about 1.0 s and S_4 about 1.45; it read 1.35 s and 1.51. A
  held-out NOISE was put at about 40% a family and WITHIN_BAR_SHIFT at about 15%; Mixtral read WITHIN_BAR_SHIFT, with
  `g = 4` the lower. G1 was expected to hold at `g = 4` on each family at about 88%; it failed on OLMoE.
- **The reducer reproduces both verdicts.** `bench/xmf/xmf_reduce.py`, the copy each box staged, writes each `verdict.json`
  from the receipts committed here, byte for byte ([below](#re-deriving-the-verdicts)).

## Mixtral (`xmf-mixtral-5090-r1`)

- **Box.** One rented RTX 5090 (32,607 MiB, driver 580.82.09, a PCIe gen 4 x16 link) on an AMD EPYC 7742 host, 256
  logical CPUs visible under a 61.44-CPU quota; the pinned host-to-device ceiling read 24.11 GB/s (`logs/box.log`).
  Launched 2026-12-18 at 14:18:11Z from `d90d4abc`, finished 16:09:50Z; USD 3.085 against the registration's worst case
  of 5.95.
- **Load.** `MixtralForCausalLM` at revision `eba92302`, 32 of 32 MoE layers fast-patched, offloaded and on e4b's
  reentrant checkpoint, in 98.0 s; the route premise held (the dense route at both `g`, no fused prefill launch).
- **Speed.** Medians over the 32 timed steps: G1a 4.0103 s, G4a 2.6558 s, G4b 2.6558 s, G1b 4.0121 s. S per draw 1.5140
  (`a`) and 1.5128 (`b`); D per draw 1.3500 s and 1.3515 s. Timed peaks: G1 5,995,865,088 B, G4 6,471,174,656 B.
- **Held-out.** 20 complete rounds, no deadline stop. Means: `g = 1` 0.964871 (sd 0.005278), `g = 4` 0.955862 (sd
  0.005037); gap -0.009008, standard error 0.001631 on 38 df; 90% interval -0.011759 to -0.006258, 95% interval -0.012311
  to -0.005706. EQUIV holds (|gap| + 1.6860 se = 0.0118 is under 0.02), BEYOND does not, SHIFT does (|gap| is over 2.0244
  se): WITHIN_BAR_SHIFT. The pooled same-arm sd is 0.005159 (95% interval 0.004216 to 0.006649, 38 df). Each `g`'s
  step-0 losses are byte-equal across its 20 draws. The Spearman correlations of the held-out losses with the round are
  0.271 (`g = 1`) and 0.119 (`g = 4`), both under 0.6, so the reading is not stated as conditional on independence.
- **Gross checks.** G1 at `g = 2` 0.00571 and at `g = 4` 0.00687 (bar 1e-2); G2's minimum step-0 cosine at `g = 4`
  0.99806 (bar 0.9).

## OLMoE (`xmf-olmoe-5090-1`)

- **Box.** One rented RTX 5090 (32,607 MiB, driver 595.91.07, PCIe gen 4 x16) on an AMD EPYC 7763 host, 256 logical CPUs
  visible under a 61.44-CPU quota; pinned ceiling 20.25 GB/s. Launched 2026-12-18 at 14:05:21Z from `93e2dfaa`, finished
  14:42:19Z; USD 0.757 against a worst case of 2.90.
- **Load.** `OlmoeForCausalLM` at revision `7f1c97f4`, 16 of 16 MoE layers patched, offloaded and on the reentrant
  checkpoint, in 14.3 s; the route premise held (the fused route at both `g`, no dense-route call).
- **Speed** (licensed as a speed reading, not a family verdict). Medians: G1a 0.8789 s, G4a 0.6268 s, G4b 0.6231 s, G1b
  0.8732 s. S per draw 1.3947 and 1.4068; D 0.2506 s and 0.2520 s. Timed peaks: G1 2,448,541,696 B, G4 2,907,005,952 B.
- **The failed check.** XMB's G1 at `g = 4`: the warm-up's `layer_major_step` with `moe_group=4` on step 0's
  micro-batches gave the losses 1.25728, 1.75288, 1.40162, 1.65436 against the stock forward's 1.23147, 1.75062, 1.40867,
  1.65595: a largest relative difference of 0.02096 (micro-batch 0), against 1e-2. At `g = 2` it read 0.00752 and held.
  The step-0 gradient cosines held at both `g` (minimum 0.99572 at `g = 2`, 0.99592 at `g = 4`; bar 0.9).
- **Held-out, reported.** 20 complete rounds. Means: `g = 1` 1.021360 (sd 0.004763), `g = 2` 1.020785 (sd 0.005521),
  `g = 4` 1.020275 (sd 0.003641). The `g = 2` reading is NOISE: gap -0.000575, se 0.001630, 95% interval -0.003876 to
  0.002726. The `g = 4` contrast is not read (GROSS_FAIL), and neither is `g = 2` against `g = 4` (the registration reads
  it only when neither `g` is GROSS_FAIL). The pooled sd is 0.004706 (95% interval 0.003978 to 0.005761, 57 df). Step-0
  losses are byte-equal across each `g`'s draws. Spearman with the round: -0.042, 0.143, 0.104.
- **What lane XFF adds** (not this lane's reading; [`RESULTS-xff.md`](../xff/RESULTS-xff.md)): on the same model, card
  class and fixture, XFF counted 603 routing decisions that grouping at `g = 4` changes under the bf16 router, the same
  0.02096 guard gap, and 0 changed decisions and a gap of 0 under lane FRL's fp32 router. Lane XOF (#2292) asks whether
  `moe_group=4` passes this check on OLMoE under the fp32 router.

## The consumed box

`xmf-mixtral-5090-1` was launched at 14:06:41Z and refused on the box before its paid install (rc 27, "no hf token
staged for the gated mistralai/Mixtral-8x7B-Instruct-v0.1"): the controller's token check had called the token
unverified after the Hub added a field to its answer. USD 0.055, nothing installed or measured. Under the registration's
Runs rule 3 that box did not start, so it is no strike; [Amendment 1](XMF-PREREG-AMENDMENT-1.md), pushed alone at
14:17:10Z, records it and names the retry id `xmf-mixtral-5090-r1`. The fix to the check is the change #2285 made on
`main`; this branch carried the same commit (`d90d4abc`). Its receipt stays in the receipt store.

## Pre-run notes and owner lines

Each box's owner line is on #2277: `xmf-olmoe-5090-1` and `xmf-mixtral-5090-1` at 14:00:34Z, `xmf-mixtral-5090-r1` at
14:17:39Z. The last also carried Runs rule 1's pre-run note: `xmf-mixtral-5090-r1` launched from a later head than
`xmf-olmoe-5090-1`, and the two commits between them (Amendment 1 and `bench/common/token_scope.py` with its test) touch
nothing on the measured path. Both launch commits' package tree is `c21188d6`, `main`'s since the 0.59.0 release, so
`scripts/check_premerge_receipts.py` passes both boxes.

## Re-deriving the verdicts

`python bench/xmf/xmf_reduce.py --family <olmoe|mixtral> --dir bench/xmf/receipts/<run> --out <file>` reads the
committed records and writes each `verdict.json` byte for byte (sha256 `ac087f77...` OLMoE, `fdc94fa4...` Mixtral), and
its stdout is that box's `XMF_VERDICT` line in `summary.txt`. Checked under Python 3.15 (macOS);
`tests/test_xmf_results.py` runs it on CI's Linux.

## What it licenses

Nothing: both runs are void (above). This is what the registration's "Consequence, registered now" grants these outcomes,
and what became of it:

- **Mixtral, LICENSED:** "a claim row for `moe_group=4` on `layer_major_step` for that family, at this recipe on the RTX
  5090 class, citing S_4, D_4 and the held-out interval, with a STATUS clause and one sentence in the layer-major docs
  naming the family beside Qwen3-30B-A3B. No default changes." All three shipped with the lane and were withdrawn on
  2026-12-24: the claim row is retired, and the STATUS clause and the README sentence are gone.
- **OLMoE, NUMERICS_FALSIFIED:** "an issue on the grouped path for that family, before any further run." It is #2286,
  filed before any further run. The docs still do not recommend the lever for OLMoE under the stock router, on lane XFF's
  reading of the same step-0 departure ([XFF](../xff/RESULTS-xff.md)), whose run is not void.
- **OLMoE `g = 2`:** "reported; BEYOND_BAR or SHIFT_UNSIZED there is added to #2253's record of `g = 2` on
  Qwen3-30B-A3B." It read NOISE, so nothing is added to #2253.

Not licensed: any default; other models, cards, recipes or `g`; longer training than 34 steps; a mechanism for OLMoE's
departure (XFF's counts point at the router; this lane licenses no cause); a speed claim for OLMoE's family verdict.
