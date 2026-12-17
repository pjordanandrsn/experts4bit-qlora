# FRL: do fp32 router logits remove rounding-driven route flips, and shrink Mixtral's loss divergence across gather order and cards? (registered before any run)

Registered 2026-12-16 against experts4bit-qlora `0ed5aec8` (`main`).

- **Lane: FRL** (fp32 router logits), named at registration. It has no P-number.
- **Issue: experts4bit-qlora#2224.** It is the work item and authorizes no run. A run needs an owner line on the issue that
  names the boxes and a spend ceiling.
- This text is frozen at the commit that adds it, pushed alone, before any kit and before any measurement. A change after
  that is a dated amendment in a sibling file, written before the run it affects.
- No package code changes and no default moves. The fp32 router is bench code in the kit.

## The question

Every MoE router in the four families below computes its logits as a bf16 GEMM, then takes an fp32 softmax and top-k of
those bf16 values. The GEMM accumulates in fp32 and rounds its output to bf16. The fp32 router this lane builds differs from
the stock router, in the forward, chiefly in that step: it does not round the GEMM's output to bf16, so the softmax, top-k and
renormalisation read fp32 logits. Two lesser differences remain: the summation order of the fp32 kernel, and the stock bf16
GEMM's reduced-precision reductions where torch allows them. The backward also runs in fp32 (below). With that change:

- **(a)** do most of the local route flips that lane RFM measures go away; and
- **(b)** does Mixtral-8x7B's 8-step training-loss divergence, across token-gather order and across GPU architectures,
  shrink below a registered bar?

The lane also bounds the change's speed and memory cost.

## Why

- **Lane RFM** (#2199, `bench/rfm/RFM-PREREG.md`) compares two valid forward paths: expert compute in bf16 (arm R) and in
  fp32 (arm C). A **local** flip is a top-k flip at layer L when only layer L-1 ran on the other path (RFM-PREREG.md,
  141-144). RFM's results are in pull requests not yet merged, so no bar here rests on them. As context only: on
  Qwen3-30B-A3B, every local flip on four boxes lay within 4 bf16 ulps of the router's own margin, and about half were
  exact bf16 ties.
- **Lane HTG** (#2191) compares two token-gather orders in e4b's hybrid training path (`E4B_HYBRID_TRAIN_GATHER=rows`, arm
  R, and `tokens`, arm T), whose forward is byte-equal. Its P5 (`bench/htg/HTG-PREREG.md`, 185) bars the loss gap at 0.01 at
  each of 8 steps.
  - On Qwen3-30B-A3B, P5 HELD on four boxes, with gaps of 0.0044 to 0.0060 (`bench/htg/RESULTS-htg.md`, 153).
  - On Mixtral-8x7B, per HTG Amendment 15 on its registration branch: P5 was FALSIFIED. Both arms repeated themselves
    exactly, and arm T's loss differed from arm R's by up to 0.043 at step 8.
- That flips sit at small margins is expected under any decision rule when the perturbation is under one ulp. So this is a
  hypothesis to test, not established evidence that bf16 rounding of the logits drives the flips.

## What exists today (read from source; transformers 5.18.0, e4b `0ed5aec8`)

- **The routers.** The four routers are `Qwen3MoeTopKRouter` (`modeling_qwen3_moe.py`, 249-267), `OlmoeTopKRouter`
  (`modeling_olmoe.py`, 328-346), `MixtralTopKRouter` (`modeling_mixtral.py`, 96-111) and `Qwen3_5MoeTopKRouter`
  (`modeling_qwen3_5_moe.py`, 884-900, decorated `@use_kernel_forward_from_hub`). All four:
  - compute `F.linear(hidden_states, self.weight)` with no bias, in the input's dtype (bf16 here);
  - take an fp32 softmax over every expert, then `torch.topk`.

  Qwen3, OLMoE and Qwen3.5 cast the routing weights back to the logits' dtype, and Mixtral leaves them fp32. No config field
  selects a router dtype.
- **e4b.**
  - The router weight is loaded in the checkpoint's dtype and frozen (`experts4bit_qlora/loader.py`, 709-711 and 816-826).
    It trains only under `TRAIN_ROUTER=1` (`train.py`, 66).
  - No knob changes the router's dtype on the training path.
  - `engines/cpu_router.py` computes fp32 logits on the host at decode, and falls back to the stock router under grad and
    training (233-239).
  - `engines/router_epilogue.py` moves only the decode epilogue.

## The fp32 router (the kit's switch, `FRL_ROUTER=fp32`)

For each decoder layer's router module `g = layer.mlp.gate`, the kit makes a frozen copy `s` of `g` in fp32: same class, same
code, the weight upcast from bf16 (an exact conversion). The copy is held outside the module tree: in a closure, or set with
`object.__setattr__`, because `nn.Module.__setattr__` would register it. So `named_modules`, `named_parameters`,
`state_dict` and `router_param_ids` see only the original. The kit rebinds `g.forward` to:
1. upcast the hidden state to fp32;
2. call `s`, the family's own router code;
3. cast the routing weights to **the dtype the stock router returns for this family**: bf16 for Qwen3, OLMoE and Qwen3.5;
   fp32 for Mixtral.

The kit reads that dtype at switch time from the stock router, on a probe built from a local generator (the global RNG is
not drawn). The probe runs identically under both variants. The fp32 logits and indices are returned as the router returns
them. The input's gradient flows through the upcast, so the router's backward also runs in fp32. The copy's weight has no
gradient.

TF32 is off and matmul precision is `highest` in every process, set at start and read again at the receipt. For the
router's own GEMM this changes nothing: its inputs are bf16 values, which TF32 holds exactly, and it accumulates in fp32
either way. It keeps every other fp32 matmul at full precision in both variants. The kit refuses if the `kernels` package
imports, since it could replace Qwen3.5's router forward. `FRL_ROUTER=bf16` leaves every router as loaded.

## The kit: copied, changed only as listed

- **Part (a)** is copied from RFM Amendment 4's kit at `5ee72469`: `bench/rfm/rfm_measure.py`, `rfm_family.py` and the
  family files (PR #2223).
- **Part (b)** is copied from HTG Amendment 13's kit at `ac6ad7b2`: `bench/htg/htg_measure.py` and its family row, load,
  bake and placement A, on its protected registration branch.

The copies live under `bench/frl/`, each with its source commit and blob id, and a test pins each copy's sha256. They
change only as follows.
- **Both:** the router switch, applied after the load and before any hook or `gradient_checkpointing_enable()`. Every
  process sets TF32 off and records it. New receipt fields: the switch's evidence, and the probe's dtype.
- **(a):** the batch is per family (Mixtral 16 x 256, the rest 8 x 256). In the bf16 processes, the fp32 shadow's top-k set
  is recorded in every pass, not only R1's (RFM's measure computes that shadow at `rfm_measure.py` 227). The gate hook's
  `changed_share` counts 32-bit patterns for fp32 logits.
- **(b):**
  - The step stage takes a seed `s`, which sets the global seed, the token ids and the adapters' re-initialisation;
    `s = 1689` is HTG's own.
  - **The adapters are re-initialised on a CPU `torch.Generator(s)` and copied to the GPU**, and the sha256 of every adapter
    tensor after re-initialisation is recorded. A CUDA generator fills a tensor according to the card's streaming
    multiprocessor count (PyTorch 2.8's `DistributionTemplates.h`). So the same seed gives different adapters on an L40S
    (142 SMs) and an H100 NVL (132 SMs), and a cross-card comparison would start from different points.
  - A gate hook keeps each layer's top-2 sets at the first router call of each step on the GPU. They are copied to the CPU
    after the step's `synchronize()`, so the timed step carries no extra synchronisation.
- **The reducer is FRL's own,** `bench/frl/frl_reduce.py`. It applies RFM's and HTG's definitions with these differences:
  - logits must be fp32 under `fp32` and bf16 under `bf16`;
  - RFM's bf16-value check on `l(k)` and `l(k+1)` applies under `bf16` only;
  - the token count is per family, so Mixtral's bottom decile is 410 decisions per layer;
  - the token ids are equal across all of a box's processes;
  - C2 not repeating C1 makes P1 on that box UNTESTED, as RFM's rule does, not VOID.

## Part (a): routes (lane RFM's measurement)

RFM's definitions hold:
- flips are top-k set differences against R1's full pass;
- accumulated flips are C1's full pass against R1's;
- local flips are C1's local passes against R1's full pass, at layers 1 to L-1 (RFM's P2 count).

RFM's arms, passes, fixture text and held-fixed settings are also unchanged.

**Processes, per box:** R1b C1b R2b C2b with `FRL_ROUTER=bf16`, then R1f C1f R2f C2f with `FRL_ROUTER=fp32`. Each variant
is compared within itself: fp32 flips against R1f, bf16 flips against R1b. R1f's work files replace R1b's once R1b's
processes are done.

**Fixture:** RFM's rendered text: the first 2,048 ids (8 x 256), and for Mixtral the first 4,096 (16 x 256). Mixtral's
router makes 2 choices of 8, so at 2,048 tokens it makes 65,536 decisions per pass. Doubling the tokens doubles its local
decisions. Each family tokenizes with its own tokenizer, as in RFM Amendment 4.

| box | family @ revision (RFM Amendment 4's pins) | card |
|---|---|---|
| frl-qwen3-5090-1 | Qwen/Qwen3-30B-A3B @ `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` | RTX 5090 |
| frl-qwen3-l40s-1 | the same | L40S |
| frl-olmoe-5090-1 | allenai/OLMoE-1B-7B-0924-Instruct @ `7f1c97f440f06ce36705e4f2b843edb5925f4498` | RTX 5090 |
| frl-qwen36-5090-1 | Qwen/Qwen3.6-35B-A3B @ `995ad96eacd98c81ed38be0c5b274b04031597b0` | RTX 5090 |
| frl-mixtral-l40s-1 | mistralai/Mixtral-8x7B-Instruct-v0.1 @ `eba92302a2861cdc0098cc54bc9f17cb2c47eb61` | L40S |

## Part (b): steps (lane HTG's step stage)

Each step process:
- loads Mixtral-8x7B in the NF4 arena with e4b's hybrid training path, all experts in VRAM (HTG's placement A);
- takes one warm step and re-initialises the adapters;
- runs **eight** AdamW steps at lr 1e-4 on 1,024 random token ids (8 x 128) under gradient checkpointing;
- records the loss at each step, the training-phase peak allocated memory, each step's time, and the top-2 sets.

The environment is HTG's: no deterministic mode. `CUBLAS_WORKSPACE_CONFIG` and the gather mode are recorded.

**Processes, per box:** for each seed `s` in 1689, 2711 and 3733: Rb Tb Rf Tf. Then a repeat of seed 1689's four. R and T
are the two gather orders; b and f are `FRL_ROUTER=bf16` and `fp32`. That makes 16 processes per box.

| box | card |
|---|---|
| frl-step-mixtral-l40s-1 | L40S |
| frl-step-mixtral-h100nvl-1 | H100 NVL |

## Binding checks (each VOIDs what its own process measured)

- The environment, the pins and the model, as held fixed above. The copied files' sha256 equal the registered ones.
- **The switch took.** Under `fp32`:
  - every layer's router ran its fp32 copy on every call;
  - the logits the gate's output carries are fp32;
  - **at every layer, fewer than 1% of those logits are exactly bf16 values** (low 16 bits zero), against about 2^-16
    expected for a true fp32 output. A bf16 GEMM behind an fp32 cast fails this;
  - the copy's weight equals the bf16 weight upcast, bit for bit;
  - the weights handed to the experts have the probe's stock dtype.

  Under `bf16`, no router is rebound and the logits are bf16. TF32 is off at start and at the receipt.
- **Part (a):** within each variant, R2 repeats R1 in sets and logit bytes, as in RFM's P3; a difference makes P1 on that
  box VOID. C2 not repeating C1 makes P1 on that box UNTESTED, as RFM's rule does.
- **Part (b):**
  - In seed 1689's repeat, each of the four arms must repeat its first draw within 0.01 at every step. An arm that does not
    repeat makes every comparison using it on that box UNTESTED, arm by arm. This is HTG's P5 rule, applied per arm.
  - Every process's adapter hashes after re-initialisation must equal those of the same seed's other processes, on both
    boxes. A seed whose hashes differ across the two boxes binds nothing in P6 or P8's cross-card counts.

## Predictions

| id | prediction | verdict rule |
|---|---|---|
| **P1** | (a), per family box: the fp32 router's local flips `n_f` are at most **0.5** of the bf16 router's, `n_b`, on the same box. | With `p = n_f / (n_f + n_b)` and its exact 95% (Clopper-Pearson) interval, read as `r = p / (1 - p)`: **HELD** if `r`'s upper bound is below 0.5; **FALSIFIED** if its lower bound is above 0.5; UNTESTED otherwise, or when `n_b < 200` (RFM's floor). VOID if a variant does not bind. |
| **P2** | (a), reported: accumulated flips under each router, by layer and pooled. | REPORTED. |
| **P3** | (a), reported. **The paired diagnostic:** on the bf16 processes' own hidden states, local flips counted by the bf16 decision and by the fp32 shadow's decision, as both, bf16 only and fp32 only. **The margins:** the fp32 router's local flips by fp32 margin, layer and ulp bin, beside RFM's tables for the bf16 router. **The ties:** each router's share of decisions with a margin of exactly zero. | REPORTED. |
| **P4** | (a), reported: the share of R1's full-pass top-k sets that agree across the two Qwen3-30B-A3B cards, under each router. | REPORTED. |
| **P5** | (b), gather order, per box. `g(s)` is the largest gap over the 8 steps between arm T and arm R for one router and seed, using each arm's first draw. `G` is its median over the three seeds: `G_b` for the bf16 router, `G_f` for fp32. | Tested if `G_b >= 0.03` (three times HTG's bar). If tested: **HELD** if `G_f <= 0.01`, which with the test gate is a reduction of at least three times; **FALSIFIED** otherwise. UNTESTED if not tested, or when an arm of either router does not repeat. |
| **P6** | (b), across the two cards. For each arm (R, T), seed and router, `c` is the largest gap over the 8 steps between the L40S's loss and the H100 NVL's, using first draws, over seeds whose adapter hashes match across the boxes. `C_b` and `C_f` are the medians over those seeds (at least two are needed). | An arm is tested if its `C_b >= 0.15` (three times the bar) and it repeats on both boxes under both routers. **HELD** if every tested arm has `C_f <= 0.05`; **FALSIFIED** if any tested arm does not; UNTESTED if no arm is tested. |
| **P7** | (b), cost, per box and arm. Speed: the median of every fp32 step time is at most **1.10** times the median of every bf16 step time, over all seeds and draws. Memory: the largest fp32 training-phase peak allocated is at most **256 MiB** above the largest bf16 one. | HELD if both hold for both arms; FALSIFIED otherwise; VOID if a process does not bind. |
| **P8** | (b), reported: every process's per-step losses. Per step, the number of decisions whose top-2 set differs between T and R (per router), and between the two cards (per router and arm), from the gate hook. | REPORTED. |

**Reading P1 against what independence predicts.** Model the perturbation of the two boundary logits by a uniform rounding
phase. Then the expected ratio of fp32 local flips to bf16 local flips is `E|Δa - Δb| / E(|Δa| + |Δb|)`, which is at most 1.
For Gaussian perturbations with correlation ρ it equals `sqrt((1 - ρ) / 2)`. Independent perturbations (ρ = 0) give about
**0.71**. So fp32 logits are not expected to increase local flips; an observed increase is noise, and FALSIFIED reads it.
P1's bar of 0.5 holds only if the boundary pair's perturbations are positively correlated (ρ of at least about 0.5). P3's
paired counts show which case the box is in.

**The lane's answers, read separately; no verdict is combined across parts.**

| part | the answer, per family or per part |
|---|---|
| (a) | Per family: P1's verdict on its box. For Qwen3-30B-A3B: HELD if HELD on both cards; FALSIFIED if FALSIFIED on either; UNTESTED otherwise. A family named in a claim needs its own tested box. |
| (b) | HELD if P5 is HELD on both boxes and P6 is HELD. FALSIFIED if P5 is FALSIFIED on either box or P6 is FALSIFIED. UNTESTED otherwise. |
| cost | P7, per box. |

### Where the numbers come from

- **P1's 0.5** is the question's own word, "most". The floor of **200** bf16 local flips is RFM's P2 floor
  (RFM-PREREG.md, 172). The interval guards against a ratio near the bar reading HELD or FALSIFIED by chance.
- **P5's 0.01** is HTG's P5 bar. The test gate `G_b >= 3 x 0.01` means that a HELD is always a reduction of at least three
  times. A low fp32 realisation therefore cannot pass merely because a high bf16 realisation was selected (regression to
  the mean). The three seeds give each median three chaotic realisations.
- **P6's 0.05:** on Qwen3-30B-A3B, a model on which HTG's P5 held, P6's own statistic is small. It is the largest gap over
  the 8 steps between the L40S's and the H100 NVL's losses, across every draw pair: at most **0.0136** for arm R and **0.018**
  for arm T (`bench/htg/receipts/htg-l40s-1/` and `htg-h100nvl-1/`, `receipts/step_{R,T}_{1,2}.json`). 0.05 is about 2.8
  times the larger. Those HTG runs started from different adapters on the two cards (the CUDA generator, above), so the
  bar is generous rather than tight. The tested-arm floor of 0.15 plays the same role as P5's gate.
- **P7's 1.10 and 256 MiB** are engineering bounds. Mixtral's router GEMM at 1,024 tokens is 1,024 x 4,096 x 8. Its fp32
  input is 16 MiB per layer and transient under checkpointing. HTG's own step medians repeat within 0.6% draw to draw.

## Stage 0 (CPU, USD 0)

`tests/test_frl_*.py` run before any rental:
- The switch on tiny models of all four families (transformers' own classes):
  - the copy runs the family's own code;
  - the weights handed on have the stock router's dtype;
  - the fp32 logits, rounded to bf16, are within one bf16 ulp of the stock router's bf16 logits on the same input;
  - the exactly-bf16 share check passes;
  - a mutant with a bf16 GEMM behind an fp32 cast fails that check;
  - the probe leaves the global RNG untouched;
  - the copy is absent from `named_modules()` and `state_dict()`.
- The step stage's adapters, re-initialised from a CPU generator, have the same hashes whatever device they are copied to.
- The copied stages, under both variants, with their binding checks.
- The reducer, self-tested on synthetic receipts covering every verdict above, including P1's interval edges and P5's and
  P6's tested floors.
- The box scripts, rehearsed on a CPU.

A GPU pre-flight of the start-up runs before the first paid box. It is a shake, not a reading, under its own owner line.

## What a result licenses

| outcome | licence | not licensed |
|---|---|---|
| P1 HELD | On that family and card, at that fixture, fp32 router logits remove at least half of the local route flips that bf16 logits produce. A later pull request may cite it when proposing an fp32 router. | Any default change; other families, fixtures or cards; training quality; a claim about why. |
| P1 FALSIFIED | fp32 router logits do not remove most local flips there. | A claim about which rounding drives them. |
| (b) HELD | On Mixtral-8x7B, with fp32 router logits, over 8 steps on random token ids, the two gather orders agree within HTG's bar on both cards. The two cards agree within 0.05, and both gaps shrink to at most a third. | Longer training, other families, placements or fixtures, a claim that it trains better, a claim about why. |
| P5 HELD on one box | On that card, the two gather orders' gap shrinks at least three times to within HTG's bar with fp32 router logits, over 8 steps on random token ids. | The same on the other card; anything P6 covers. |
| (b) FALSIFIED | fp32 router logits do not bring that divergence under the bars. No mechanism is licensed by this alone. P8's route counts are descriptions. | A defect claim; a claim that routing is or is not the amplifier. |
| P7 | The measured cost of the switch on that card and arm. | Any other path, placement or size. |
| any UNTESTED or VOID | Nothing. One re-ask may be registered by amendment, naming the cause. | |

No claim is added to `docs/claims.json` by this document.

## The boxes and the spend

Each box runs through `bench/tc1/tc1_drive.sh` with the lane's own runner. The pins:
- e4b at the launch commit;
- transformers 5.18.0;
- bitsandbytes 0.50.2;
- grouped-nf4-gemm at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (part (b) only);
- image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel`.

The model download is RLG Amendment 1's block: `brotli>=1.2.0`, httpx2's br decode checked, up to 3 attempts. Each box's
worst case is the launcher's formula: wall-clock cap x card rate cap + download GB x 0.02 USD.

| box | rate cap (USD/h) | wall cap (h) | download (GB) | worst (USD) |
|---|---|---|---|---|
| frl-qwen3-5090-1 | 1.00 | 2.0 | 80 | 3.60 |
| frl-qwen3-l40s-1 | 1.00 | 2.0 | 80 | 3.60 |
| frl-olmoe-5090-1 | 1.00 | 2.0 | 80 | 3.60 |
| frl-qwen36-5090-1 | 1.00 | 2.0 | 80 | 3.60 |
| frl-mixtral-l40s-1 | 1.00 | 2.0 | 100 | 4.00 |
| frl-step-mixtral-l40s-1 | 1.00 | 3.5 | 100 | 5.50 |
| frl-step-mixtral-h100nvl-1 | 3.50 | 3.5 | 100 | 14.25 |
| **total** | | | | **38.15** |

- **Disk floors** are the copied kits' own. Part (b) adds the arena, as HTG's Mixtral boxes did.
- **The owner line's ceiling covers these boxes.** A re-rent under the two-strikes rule, and the GPU pre-flight, each need
  their own line.
- **Two strikes.** A box that ends without its receipts for a reason outside the kit may be rented once more with the same
  kit. A second such box, or any kit fault, stops that box's line until an amendment names the cause.

## Stop rules

- No re-run to move a verdict.
- A failure of the load, the tripwire, the fetch or the dataset is REFUSE, not a result.
- Receipts ship in their own pull request.
- The reducer is self-tested before any receipt exists.
- Anything this document did not foresee is a dated amendment in a sibling file, before the run it affects.

## Not in scope

Training the router; the 4,096-token step fixture; placements other than all-VRAM; families other than these four; serving
and decode; optimizer steps beyond eight; any default, gate or claim change.
