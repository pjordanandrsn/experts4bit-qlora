# XOF, void for citation: under the fp32 router, `moe_group = 4` and `moe_group = 2` pass XMF's held-out check on OLMoE (both NOISE), and the router's own cost at `g = 1` reads NOISE

Registered in [`XOF-PREREG.md`](XOF-PREREG.md), with [Amendment 1](XOF-PREREG-AMENDMENT-1.md); the work item is #2292, and
it was run to answer #2286. The registration was pushed alone on the protected branch `registration/xof` (`ae7448d5`) before the
kit and before any box, and Amendment 1 alone (`97ea8081`) before the kit changes that carry it out. The lane changes no
package code: the dispatch is `layer_major_step(..., moe_group=g)` (#2246) and the fp32 router is lane FRL's bench
switch, `bench/frl/frl_router.py`, both as `main` ships them.

**The box's reading is void for citation (corrected 2026-12-24, #2340).** The registration says that if "`main`'s package
tree when the lane's pull request merges is not the one the box installed, the run is void and a spare runs on the new
tree." The box installed package tree `7105ac5b`. When the lane merged (`19302b10`), `main`'s was `201cba75`: seven files
had changed, `engines/fast.py` and `engines/layer_major.py` among them, which this lane runs. The changes are the fp32
router as a package option (#2299) and the backward index cache (#2304), both opt-in, and comments (#2308). No spare ran,
and this file did not say so.
- **What follows is kept as observations.** No claim, STATUS clause or README sentence rests on it.
- **This does not say the numbers are wrong.** Whether those changes would have moved any of them is not known: it was not
  checked before the merge.
- **Lane FRP asked question 1 again** of the package option, on the tree it merged with, and read PASSES at `g = 4`
  ([FRP](../frp/RESULTS-frp.md)). Nothing citable replaces this lane's `g = 2` reading. FRP reports the router's own
  `g = 1` cost, but rests no reading on it.
- `scripts/check_premerge_receipts.py` passes the box because it asks only whether the installed tree was ever on `main`.

**The question.** Lane XMF read `moe_group = 4` on OLMoE-1B-7B-0924-Instruct 1.395 times as fast as `g = 1`, but its
held-out reading at `g = 4` was GROSS_FAIL: the warm-up guard's step-0 loss difference against the stock forward was
0.02096, above XMB's 1e-2 (#2286). Lane XFF measured the same model and fixture at step 0: under FRL's fp32 router,
grouping changed no routing decision and the guard read 0.0. On P140's recipe on one RTX 5090, this lane asks:
1. under the fp32 router, does `moe_group = 4` pass XMF's held-out check?
2. the same at `g = 2`;
3. what does the fp32 router itself cost at `g = 1`, against the bf16 router on the same box?

**The reading is `xof-olmoe-5090-1`'s: READ.**
- **Question 1 PASSES.** XMB's gross checks held at `g = 4` (the guard's largest relative step-0 difference 0.0, every
  step-0 gradient cosine at least 0.99996), and `g = 4` against `g = 1` reads **NOISE**: gap +0.00015, standard error
  0.0017, 90% interval -0.0028 to 0.0031, 95% interval -0.0034 to 0.0037, inside the 0.02 bar.
- **Question 2 PASSES.** At `g = 2` the gross checks held the same way, and `g = 2` against `g = 1` reads **NOISE**: gap
  +0.00023, standard error 0.0017, 90% interval -0.0026 to 0.0031, 95% interval -0.0032 to 0.0036.
- **Question 3 reads NOISE.** The fp32 router's `g = 1` held-out loss against the bf16 router's: gap +0.0021 (a cost in
  sign), standard error 0.0018, 90% interval -0.0009 to 0.0050, 95% interval -0.0015 to 0.0056. Every condition
  Amendment 1 puts on question 3 held: both processes started from the same adapter snapshot, training plan and held-out
  rows, and each process's 20 `g = 1` draws repeated their step-0 losses byte for byte. Amendment 1 adds to every
  question-3 row: "a process or order effect is not separated from the router's."
- **On Qwen3-30B-A3B the picture differed.** Lane XNF reported the fp32 router's `g = 1` mean 0.0119 above the bf16
  router's there (Welch's 95% interval 0.0046 to 0.0193, REPORTING). On OLMoE this lane reads no such cost, as the
  registration expected: "OLMoE's bf16 router ties on far fewer decisions than Qwen3's (1.7% against 9.48%), so its fp32
  router should move training less than XNF saw."
- **The reducer reproduces the verdict.** `bench/xof/xof_reduce.py`, the copy the box staged, writes `verdict.json` from
  the receipts committed here, byte for byte ([below](#re-deriving-the-verdict)).

## The reading (`xof-olmoe-5090-1`)

The held-out loss after 34 steps, per draw in round order (rounds 1 to 20); `F` is the fp32 router's process, `B` the
bf16 router's:

| arm | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | mean | sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `F1` | 1.0209 | 1.0147 | 1.0192 | 1.0218 | 1.0261 | 1.0206 | 1.0145 | 1.0272 | 1.0319 | 1.0219 | 1.0183 | 1.0163 | 1.0189 | 1.0246 | 1.0234 | 1.0156 | 1.0344 | 1.0259 | 1.0221 | 1.0228 | 1.02205 | 0.00531 |
| `F2` | 1.0108 | 1.0278 | 1.0288 | 1.0175 | 1.0174 | 1.0164 | 1.0228 | 1.0306 | 1.0222 | 1.0225 | 1.0266 | 1.0330 | 1.0235 | 1.0219 | 1.0219 | 1.0182 | 1.0188 | 1.0177 | 1.0250 | 1.0223 | 1.02228 | 0.00537 |
| `F4` | 1.0156 | 1.0279 | 1.0133 | 1.0191 | 1.0190 | 1.0211 | 1.0339 | 1.0209 | 1.0253 | 1.0166 | 1.0203 | 1.0249 | 1.0247 | 1.0257 | 1.0136 | 1.0220 | 1.0311 | 1.0224 | 1.0172 | 1.0293 | 1.02220 | 0.00568 |
| `B1` | 1.0194 | 1.0288 | 1.0231 | 1.0242 | 1.0138 | 1.0203 | 1.0116 | 1.0276 | 1.0225 | 1.0083 | 1.0202 | 1.0291 | 1.0251 | 1.0212 | 1.0211 | 1.0185 | 1.0207 | 1.0136 | 1.0125 | 1.0181 | 1.01999 | 0.00576 |

| contrast | gap | standard error | df | 90% interval | 95% interval | reading |
|---|---|---|---|---|---|---|
| `F4` − `F1` (question 1) | +0.00015 | 0.0017 | 38 | -0.0028 to 0.0031 | -0.0034 to 0.0037 | **NOISE**: PASSES |
| `F2` − `F1` (question 2) | +0.00023 | 0.0017 | 38 | -0.0026 to 0.0031 | -0.0032 to 0.0036 | **NOISE**: PASSES |
| `F1` − `B1` (question 3) | +0.0021 | 0.0018 | 38 | -0.0009 to 0.0050 | -0.0015 to 0.0056 | **NOISE** |
| `F4` − `F2` (REPORTING) | +0.00008 | 0.0017 | 38 | | -0.0035 to 0.0036 | NOT_DISTINGUISHED |

### The gross checks

- **G1, the warm-up guard, under the fp32 router:** the grouped forward's step-0 losses equal the stock forward's at
  `g = 2` and at `g = 4` (largest relative difference 0.0), as XFF's guard read. Under the bf16 router, in the same box's
  second process, the guard read 0.02096 at `g = 4` and 0.00752 at `g = 2` (REPORTING), XMF's and XFF's values.
- **G2, the step-0 gradients against `F1-01`:** the smallest cosine is 0.99996 at `g = 2` and at `g = 4`, and `F1`'s own
  draws against `F1-01` are at least 0.99996, so the reference repeated itself (Amendment 1's condition).

### The noise

The fp32 process's pooled standard deviation of a draw is 0.00546 (57 df; 95% interval 0.00461 to 0.00668); by arm,
0.00531, 0.00537 and 0.00568 at `g` = 1, 2, 4, and the bf16 `g = 1` arm's 0.00576. No arm's held-out losses trend with
their round: Spearman 0.299, 0.053 and 0.284 for `F1`, `F2` and `F4`, and -0.302 for `B1` (the drift flag, 0.6, is not
reached in either process).

### Reported (no reading rests on these)

- **Speed under the fp32 router**, the median of each arm's step medians: 0.9996 s at `g = 1`, 0.8457 s at `g = 2`,
  0.7573 s at `g = 4`, so `S_4` = 1.3199 and `S_2` = 1.1819. XMF's bf16 `S_4` on its own box was 1.395. This lane licenses
  no speed reading.
- **The routers at `g = 1`:** the bf16 router's median step was 0.9875 s against the fp32 router's 0.9996 s, a ratio of
  0.9879.
- **Repeats:** every `F` arm's step-0 losses are byte-equal within its `g`; `B1-01`'s step-0 losses repeat XMF's `G1-01`
  byte for byte.
- **The untrained held-out loss:** 1.5464 under the fp32 router and 1.5291 under the bf16 router.

## Against the predictions

| prediction (registered before any data) | outcome |
|---|---|
| the fp32 process's pooled sd in [0.003, 0.007], about 80% | 0.00546: in |
| the fp32 guards read exactly 0.0, about 85%; both under 1e-2, about 95% | 0.0 at `g = 2` and `g = 4` |
| question 1 PASSES, about 85% | PASSES |
| question 2 PASSES, about 85% | PASSES |
| question 3 NOISE about 40%, WITHIN_BAR_SHIFT about 40% | NOISE |
| every round trend under 0.6, about 85% | all under 0.31 |
| `S_4` under the fp32 router in [1.25, 1.50], about 70% | 1.3199: in |
| the fp32 router's `g = 1` step within 3% of the bf16 router's, about 70% | 1.2% slower: in |
| `B1-01` repeats XMF's `G1-01`, about 90% | it does |

## The box

One RTX 5090 on an AMD EPYC 7713 host, with experts4bit-qlora 0.59.0 at the launch commit `121d5536` (package tree
`7105ac5b`, `main`'s) and grouped-nf4-gemm 0.51.0. The premise, XMF's four test files for OLMoE, passed 82 of 82. Two
processes, the fp32 router's (60 arms) then the bf16 router's (20 arms), each one load; both exited 0 and the deadline
stopped neither. USD 0.781, against the registration's worst case of USD 2.90. Details, times and the file list:
[`receipts/xof-olmoe-5090-1/README.md`](receipts/xof-olmoe-5090-1/README.md).

## Re-deriving the verdict

`python bench/xof/xof_reduce.py --dir bench/xof/receipts/xof-olmoe-5090-1 --out verdict.json`, as the runner invokes it,
writes the committed `verdict.json` byte for byte (sha256 `0f9eb27d83220d4f0cef76101f24ed2c31ff503c0db6806a2e3ff97a4d6eb8bf`)
on Linux and on macOS, and its stdout is `summary.txt`'s `XOF_VERDICT` line. `tests/test_xof_results.py` checks it,
checks that every committed file is the receipt store's and every file of the run is accounted for, and checks that the
kit and the box's staged copies are this tree's files.

## What it licenses

Nothing: the run is void (above). These are the registration's rows its outcomes would meet, verbatim:

| outcome | licence | not licensed |
|---|---|---|
| Q1 PASSES | On OLMoE-1B-7B-0924-Instruct, P140's recipe, one RTX 5090: under FRL's fp32 router, `moe_group = 4` passes XMF's held-out check (XMB's gross checks held, and the 90% interval of the 34-step held-out gap against `g = 1` lies inside 0.02). With XMF's bf16 speed reading it supports proposing `moe_group = 4` with the fp32 router there, under its own registration. | A zero gap; any default; other models, recipes, steps, seeds or cards; a speed licence under the fp32 router; that the bf16 router at `g = 4` is safe or unsafe beyond XMF's reading; that the fp32 router is a package feature (it is a bench switch). |
| Q2 (any) | The same as Q1's row, at `g = 2`. | Anything the `g = 4` rows do not license. |
| Q3 NOISE | No held-out cost (or gain) of the fp32 router at `g = 1` is found there; the 90% interval lies inside 0.02. | A zero difference; other models; that the two routers train alike beyond 34 steps. |

Amendment 1 adds to every question-3 row's "not licensed" column: "a process or order effect is not separated from the
router's." The registration's closing line: "No claim is added to `docs/claims.json` by this document. No reading moves a
default, a gate or a registered claim." No claim row and no STATUS clause.

## Consequence

The registration's consequence for this outcome, "Q1 PASSES and Q3 NOISE or WITHIN_BAR_SHIFT": "RESULTS records it and
answers #2286 there. An issue may propose making the fp32 router available to `moe_group > 1` training as a package option
(today it is only FRL's bench switch), under its own registration and pull request; no default changes on this lane."

- **#2286 is not answered by this lane**, whose run is void. For `moe_group = 4` under the fp32 router, the reading to
  cite is lane FRP's ([FRP](../frp/RESULTS-frp.md)).
- **The package option is proposed in its own issue**, which links here. It would need its own registration and pull
  request.

## What it does not show

- A zero gap or a zero cost: NOISE says only that each 90% interval lies inside 0.02.
- Anything about other models: on Qwen3-30B-A3B the fp32 router's `g = 1` cost was reported at +0.0119 (XNF), and on
  Mixtral-8x7B the fp32 router removed few of grouping's route flips (XFF), while XMF's bf16 `moe_group = 4` reading
  there passed.
- A speed licence under the fp32 router, or any default.
- That the two routers train alike beyond 34 steps, or that the fp32 router is a package feature (it is a bench switch).

## Where each number comes from

Every number above is `verdict.json`'s or `summary.txt`'s in [`receipts/xof-olmoe-5090-1/`](receipts/xof-olmoe-5090-1/),
except XMF's (#2277; its results pull request is #2293), XFF's (`bench/xff/RESULTS-xff.md`) and XNF's (`bench/xnf/RESULTS-xnf.md`).
