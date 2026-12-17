# MNULL: is Mixtral's gather-order gap more than a valid rounding change of the same size makes? (registered before any run)

Registered 2026-12-16 against experts4bit-qlora `95748d1c43982a3b08654019774fd09d4a348db4` (`main`) and grouped-nf4-gemm
`30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (the pin of FRL part (b)).

- **Lane: MNULL** (Mixtral null), named at registration. It has no P-number.
- **Issue: experts4bit-qlora#2238.** It is the work item and authorizes no run. A run needs an owner line on the
  issue that names the box and a spend ceiling.
- This text is frozen at the commit that adds it, pushed alone on `registration/mnull` before any kit and before any
  measurement. A change after that is a dated amendment in a sibling file, written before the run it affects.
- No package code changes and no default moves. Arm N is bench code in the kit.
- Before this text was written, arm N and its shadow (below) were run on a CPU with stand-in kernels against the shipped
  `_train_forward` in both gather modes. That is not a receipt, and no bar below rests on it.

## The question

On Mixtral-8x7B, HTG's P5 and FRL's part (b) read the loss gap between the token gather (`E4B_HYBRID_TRAIN_GATHER=tokens`)
and the expert gather (`rows`) over 8 training steps, and found it above HTG's 0.01. Routing is chaotic: lanes RFM and FRL
put route flips within one or two bf16 ulps of a tie, so any small change to a hidden state flips some decisions. Does
the gather-order gap measure anything about the token gather, or only how far any valid rounding change of the same kind
and size carries Mixtral in eight steps?

The lane adds the missing control. Arm N is expert gather with one valid rounding changed: a different rounding of the
same backward sum that the gather order re-rounds, of the same size, made without any of the token gather's code. The
prediction compares the gap of arm B (token gather) to arm A (expert gather) with the gap of arm N to arm A, on the same
seeds and card.

## What is already observed (declared here; nothing below is centred on it)

- **FRL part (b)** (#2224; results in #2233, not merged; branch `frl/results` at
  `a807294c0adca11379957e89959ec6dd79f86998`, `bench/frl/RESULTS-frl.md` 185-220 and the receipts under
  `bench/frl/receipts/frl-step-mixtral-{l40s,h100nvl}-1/receipts/`). FRL ran HTG's step stage on Mixtral-8x7B: 8 AdamW steps on
  1,024 random token ids, seeds 1689, 2711 and 3733. `g(s)` is the largest absolute gap over the 8 steps between arm T's
  and arm R's losses (first draws), and `G` is its median over the seeds. With the stock bf16 router:

  | box | `g(s)`, seeds 1689 / 2711 / 3733 | `G` |
  |---|---|---|
  | `frl-step-mixtral-l40s-1` (L40S) | 0.0361 / 0.1011 / 0.0819 | **0.0819** |
  | `frl-step-mixtral-h100nvl-1` (H100 NVL) | 0.0270 / 0.0192 / 0.1997 | **0.0270**, under FRL's 0.03 test gate |

  On both cards every arm's second draw of seed 1689 repeated its first draw's losses exactly. Arms T and R have the
  same loss at steps 1 and 2 for every seed, part from step 3, and their top-2 sets do not differ at steps 1 and 2
  (`RESULTS-frl.md` 244-250).
- **The L40S's arm-R and arm-T losses**, the numbers this lane's arm A and arm B are expected to repeat (gate G1), are
  in FRL's L40S receipts `step_R_b_<seed>_1.json` and `step_T_b_<seed>_1.json`, with these sha256:

  | file | sha256 |
  |---|---|
  | `step_R_b_1689_1.json` | `b5e1e6df12b928c3827681d7a6af100d7e852e7acac4536b008894f1098b4352` |
  | `step_R_b_2711_1.json` | `108254c884adf74a86c850e3e35f364ec780742f2c55cfe1ee3e4a2f370db4ec` |
  | `step_R_b_3733_1.json` | `91f052da70214ad1d6b998c21850f748c6c7708c05ffc2129dc86c895cf7836f` |
  | `step_T_b_1689_1.json` | `ac0e0da8d484d63fd843d3f79b15a998972258cdbd1db8c6fcf00ded5c3f90d4` |
  | `step_T_b_2711_1.json` | `b597e10dd0ea1f11a4dbcf431cf5fcbfbe88cb7c8ba31e039c3aad8804cd6766` |
  | `step_T_b_3733_1.json` | `bb47ec4a2e15065ba03e0a1abe0d5d403beb95fc486524cbe20cd5f0df0035ba` |

  The kit's reducer holds the 24 arm-R losses and the 24 arm-T losses of those files as constants. Their digest, the
  sha256 of `json.dumps({"R": {seed: losses}, "T": {seed: losses}}, sort_keys=True)` with the seeds as strings, is
  `a4bdfd98656444bed1702ae263cdd61e5ba605374d65b499faf7c921963181a7`.
- **HTG** (#2191). HTG's P5 (`bench/htg/HTG-PREREG.md` 185) bars every cross pair `|T_i - R_j|` at 0.01 and reads
  UNTESTED when arm R's two draws differ by more. On Qwen3-30B-A3B (top-8) arm R did not repeat itself: on `htg-5090-1`
  its two draws part at step 2 (`bench/htg/receipts/htg-5090-1/receipts/step_R_{1,2}.json`), so P5 compared the token
  gather with the expert gather's own run-to-run drift, which served as its null. On Mixtral (top-2) every arm repeats
  exactly, so the 0.01 bar stood beside no null. HTG Amendment 15's text (on `registration/htg-a15`) reports
  `htg-mixtral-l40s-1`'s P5 FALSIFIED, arm T's loss up to 0.043 from arm R's at step 8. HTG's other Mixtral readings are
  not cited here: no public branch holds their results yet.
- **A forward rounding change, for context only.** In the same FRL receipts, the fp32 router against the bf16 router
  with the gather fixed (FRL's Rf against Rb) gives `g(s)` 0.1759 / 0.1128 / 0.0706 on the L40S, median 0.1128. That
  change acts on the forward from step 1 (the two routers' losses differ at step 1), so it is not of the gather order's
  kind (below), and its gaps are already known. It is not this lane's null, and no bar rests on it.

## What the gather order changes (read from source at `95748d1c`)

In `experts4bit_qlora/engines/hybrid_train.py`, each MoE layer's gate_up input reaches the layer input `x` (`[t, K]`,
bf16 here) along two paths: the frozen projection (`_HybridProjFn`) and the LoRA delta (`_lora_delta`). Per (token,
slot) row, the backward has two gradients: `p`, the projection's dgrad, and `d`, the delta's input gradient.

- **`p` is a bf16 value.** On placement A every row is on the hot bus, whose dgrad is grouped-nf4-gemm's
  `dgrad_4bit_grouped`; it returns bf16 (`kernel/nf4_grouped.py` 2348 at `30adb1bf`), cast to fp32 at
  `hybrid_train.py` 254-256.
- **`d` is a bf16 value.** `_lora_delta_padded` (`engines/batched.py` 169-177) upcasts its bf16 input to the adapters'
  dtype (175), so the backward of that cast hands the delta's input gradient back in bf16.
- **Arm A (`rows`, 374-381).** `x_rows = x.index_select(0, row_token).to(torch.float32)` (376) feeds the projection,
  and `x_rows.to(cd)` feeds the delta (379). Autograd adds `p + d` per row in fp32, the `.to(float32)`'s backward casts
  that row to bf16, and `index_select`'s backward adds the token's `k` bf16 rows. For `k = 2`:
  `rb(rb(p0 + d0) + rb(p1 + d1))`, with `rb` round to bf16.
- **Arm B (`tokens`, 364-373).** `_HybridProjTokFn.backward` (301-303) folds the projection's rows in fp32 and casts
  once: `rb(p0 + p1)`. `_GatherTokenRows.backward` (`batched.py` 218-222) folds the delta's rows in bf16: `rb(d0 + d1)`.
  Autograd adds the two: `rb(rb(p0 + p1) + rb(d0 + d1))`.
- **Both arms then add the router's own input gradient** to `x`'s gradient, one bf16 add in each.

So the gather order changes where the bf16 roundings fall in the same four-term sum, at every MoE layer, in every
backward. The forward is the same bytes (HTG's P1). Two consequences follow from the source, and FRL's receipts agree
with both:
- **At the first measured step nothing differs.** `_reinit_adapters` zeroes every `B`, so `d` is exactly zero; `p0`
  and `p1` are bf16 values, so both arms compute `rb(p0 + p1)`. The adapters' gradients at step 1 are the same bytes in
  both arms, and so are the adapters after step 1.
- **The arms first differ in step 2's backward**, once `B` is non-zero, so the losses first differ at step 3. FRL saw
  exactly that.

## The arms

One build, the stock bf16 router (`FRL_ROUTER=bf16`), placement A, every process its own Python process.

| arm | `E4B_HYBRID_TRAIN_GATHER` | what runs |
|---|---|---|
| **A** | `rows` | the shipped expert gather: FRL's arm Rb, unchanged |
| **B** | `tokens` | the shipped token gather: FRL's arm Tb, unchanged |
| **N** | `rows` | arm A with the MoE input gradient's fold rounded once (below) |

**Arm N, exactly.** The kit reads the installed `hybrid_train._train_forward`, refuses unless its source
(`inspect.getsource`) has sha256 `4f0820b4f8c6981e921f56b683b153ece04abad39db920a6506f5b627e7eaf54` (lines 351-395 of
blob `ce918a13a4edd7d627d706fd3bfc0ba0d12753ea`), changes exactly two lines, compiles the result in a copy of the
module's namespace and sets it as `hybrid_train._train_forward`. The training seam looks that name up at every call
(462). The two lines:
- `x_rows = x.index_select(0, row_token).to(torch.float32)` becomes `x_rows, x_rows_cd = _mnull_rows(x, row_token, k)`;
- `_lora_delta(x_rows.to(cd), ...` becomes `_lora_delta(x_rows_cd, ...`.

`_mnull_rows` counts its calls by grad mode and applies one autograd function, `_RowsRoundOnce`. **Forward:**
`rows = x.index_select(0, row_token)`; it returns `rows.to(torch.float32)` and `rows`: the values arm A gives the
projection and the delta. **Backward:** it receives the projection's fp32 gradient and the delta's bf16 gradient, adds
them per row in fp32 (the add autograd makes in arm A), adds each token's `k` rows in fp32 along a fixed axis, and casts
once: for `k = 2`, `rb((p0 + d0) + (p1 + d1))`. Nothing else in `_train_forward` changes: the routing plan, both
projections, the GLU, both deltas and the combine are the installed code.

**Why N is legitimate.** Each `p` and `d` is a bf16 value, so the fp32 sum of the four is exact whenever their exponents
lie within 14 of each other, and then N's value is the correctly rounded bf16 value of the sum that arms A and B round
in two steps. It is the textbook way to evaluate that sum: accumulate wide, round once. N adds nothing and drops
nothing: the same terms, one rounding. It is not an injected error.

**Why N is of the gather order's kind.** It acts on the same tensor (the MoE input gradient), at the same 32 layers, in
every backward, and nowhere else. Its forward is arm A's bytes. At the first measured step `d` is zero and N computes
`rb(p0 + p1)`, the value both other arms compute. So N, like B, first changes a gradient in step 2's backward and the
loss at step 3. Gate G3 checks this on the box.

**Why N is of the gather order's size, and is not B.** From step 2, arms A, B and N are three different roundings of
one sum. The kit measures how far apart they are on the box, in each of arm N's backward calls (the shadow, below), and
gate G4 refuses a null whose size is not within a factor of 3 of the gather order's, or that sits too close to B. The
expected regime: after one AdamW step every `B` entry is about the learning rate, 1e-4, which by a rough estimate puts
`d` at 2^-8 to 2^-5 of `p` at step 2, and `B` grows after that. In CPU simulations of four bf16 terms in that range
(not a receipt) the three roundings differ pairwise in 15% to 45% of elements, with A-N at 0.7 to 1.0 times A-B. If `d`
were far below half an ulp of `p`, A and B would agree and N alone would break ties, and G4 would refuse it.

**Why N does not share the token gather's code.** N builds `x_rows` and its twin by `index_select` over `row_token`, as
arm A does. It calls no `_token_index`, no `_fold_rows`, no `_HybridProjTokFn` and no `_GatherTokenRows`, and its
processes run with `E4B_HYBRID_TRAIN_GATHER=rows` (the step receipt's counters show no token-gather call).

**The shadow.** In each backward call (when `k = 2` and the compute dtype is bf16), arm N also computes, from the same
per-row gradients, arm A's rounding (`rb(rb(p0 + d0) + rb(p1 + d1))`) and arm B's rounding of the expert path
(`rb(rb(p0 + p1) + rb(d0 + d1))`). It records, on the device and without a synchronisation, the element count of the
`[t, K]` result, how many elements differ in value between each pair (A-N, A-B, B-N), the fp64 sums of their squared
differences and of A's squares, and the fp64 sums of squares of `p` and `d` (so a G4 failure can be read). One row per
backward call. Nothing it computes reaches a gradient. The shadow's B rounding is B's fold of the expert path
alone; the router's term is added afterwards in every arm. On a CPU, with the stand-in kernels, the shadow's three
values equal the input gradients that the shipped arms A and B and arm N return, element for element (Stage 0).

**Candidates not chosen.**
- **RFM's one-layer fp32 expert compute** (`bench/rfm/RFM-PREREG.md`, arm C). It is a forward change: it flips routes in
  the forward itself (FRL's Mixtral route box, at 4,096 tokens: 286 bf16 local flips, 0.23% of local decisions;
  `RESULTS-frl.md` 89), so it would move Mixtral at step 1, where the gather order moves nothing until step 3. And the
  arena load has no fp32 switch (RFM-PREREG.md 98-99): on the hybrid path fp32 expert compute exists only on the DRAM
  bus, a placement change that also moves the work to the host CPU.
- **The fp32 router.** A forward change from step 1, and its gaps are already known (above), so a prediction about it
  would test nothing.
- **A reordered batch, or another reduction order of an fp32 sum.** Each changes fp32 roundings only, a perturbation
  about 2^16 times smaller per element than a bf16 rounding.
- **Other roundings of the same sum.** For `k = 2` the bf16 fold of two rows has no order to change (a two-term sum is
  commutative), and casting each projection row to bf16 before adding `d` changes nothing (`p` is already a bf16 value).
  Folding in fp32 and casting once is the one other rounding of this sum that needs no new arithmetic.

## The kit: FRL part (b)'s, reused

The box script, the entry point and the reducer are new files under `bench/mnull/`; everything the processes measure
with is FRL part (b)'s, staged from `bench/frl/` at the launch commit, byte for byte:
- `bench/frl/steps/htg_measure.py` (the step stage), `bench/frl/steps/htg_family.py` and
  `bench/frl/steps/family-mixtral/htg_family.env`, whose sha256 FRL's reducer pins (`frl_reduce.py` 86-97);
- `bench/frl/frl_router.py` (with `FRL_ROUTER=bf16`: the checks and the probe, no rebinding; TF32 off) and
  `bench/frl/frl_reduce.py` (its `step_binding`, 737-800, is reused).

FRL's boxes installed e4b at `b2f64d22`. The package at `95748d1c` differs from it only in `recipe.py` (the footprint
estimates, which the step stage does not call).

`bench/mnull/mnull_measure_steps.py` is FRL's entry point (`frl_measure_steps.py` 34-44) with three additions, none of
which touches a value the processes compute:
- under `MNULL_ARM=N`, it installs arm N before the model loads;
- in every arm, an optimizer step post-hook (`torch.optim.optimizer.register_optimizer_step_post_hook`) records, after
  measured steps 1 and 2, the sha256 of every adapter's gradient and of every adapter (the step-1 identity and its end).
  It copies to the host inside the timed step, so steps 1 and 2's recorded times include the hashing; no time is read;
- the receipt's `frl` block gains an `mnull` block: the arm, arm N's evidence (installed or not; the installed source's
  sha256; the patched source's sha256; the null's forward calls under grad and under no grad, its backward calls, the
  shadow's rows) and the post-hook's hashes.

## The box: processes and order

`bench/mnull/mnull_run_steps.sh` is FRL's `frl_run_steps.sh` with only these changes: the runner's name and tags, the
arms and their order, arm N's check in the tripwire, and the reducer.
- **Load, fixture, steps:** FRL part (b)'s. Mixtral-8x7B-Instruct-v0.1 at `eba92302a2861cdc0098cc54bc9f17cb2c47eb61` in
  the NF4 arena, all experts in VRAM (placement A); one warm step; the adapters re-initialised from a CPU generator at
  seed `s`; eight AdamW steps at lr 1e-4 on 1,024 random token ids (8 x 128, drawn from seed `s`) under gradient
  checkpointing (`gradient_checkpointing_enable()` with no arguments). HTG's environment: no deterministic mode.
- **Processes:** for each seed `s` in 1689, 2711 and 3733: A, B, N (draw 1). Then seed 1689's A, B, N again (draw 2).
  Twelve processes, each its own Python process; the arena is baked once. A failed first process stops the box.
- **The tripwire** is FRL's, plus: the installed `engines/hybrid_train.py` and `engines/batched.py` have the sha256 of
  their bytes at `95748d1c` (`bbef01deda4821b9e9b471c25980e6cb1e8999596d1d9ff53d21ae7c07df9496` and
  `72923a1a2804f6f18c9004ad16bd63fbfb21dee337d7271e30c654f589c2721a`: the gather code of all three arms); the installed
  `_train_forward`'s source has the registered sha256 and both lines to change occur exactly once in it; and the
  optimizer step post-hook API exists. A box that fails it is refused before the model download.
- **The reducer,** `bench/mnull/mnull_reduce.py`, runs on the box at the end and writes `mnull_verdict.json`. It is the
  standard library only, and is self-tested on synthetic receipts before any receipt exists.

## Binding checks (each VOIDs what its own process measured)

- **FRL's step binding** (`frl_reduce.step_binding`) with arm R's rules for A and N and arm T's for B, the bf16 router:
  the receipt is the step receipt its name says; the gather flag at enable and every module's counters are the arm's;
  all 32 modules enabled and called; Mixtral's family block; the fixture 8 x 128 at seed `s`; eight finite losses and
  step times; the training-phase peak; no deterministic mode; every adapter tensor hashed after the re-init; the gate
  hook at every layer with bf16 logits; eight steps of top-2 sets; no router rebound; TF32 off at start and at the
  receipt; the copied files' registered sha256.
- **The arm.** The `mnull` block names the arm its file name says.
- **A and B ran the shipped function.** Arm N is not installed, and the installed `_train_forward`'s source has the
  registered sha256.
- **N ran arm N.** Installed; the source it read, measured at install, has the registered sha256; the patched source
  has sha256 `c25c028867bf789393e6939f00f85ba8fdeb5c70ae5dd1ab0222ad3823e20b50`; `hybrid_train._train_forward` is the
  patched function at the receipt, and every name the patched function reads from its namespace copy is still the same
  object in the module.
- **N's counts, against sibling counters.** transformers 5.18.0's `gradient_checkpointing_enable()` with no arguments is
  non-reentrant and calls `enable_input_require_grads()` (Mixtral's main input is `input_ids`), so every layer's MoE
  input requires grad, and each module's `_train_forward` runs under grad twice per optimizer step, in the forward and in
  the recompute: FRL's receipts show 18 `train_forward_calls` per module, 9 steps x 2. Arm N's `_train_forward` calls
  `_mnull_rows` once per call, so its forward calls (under grad plus under no grad) must equal the sum over the 32
  modules of the step receipt's `train_forward_calls`; 576 under grad and none under no grad are expected and reported.
  The recompute reuses the first forward's graph, so `_RowsRoundOnce.backward` runs once per layer per step: 288 calls
  (32 layers x 9 steps). 288 shadow rows, none skipped, each with an element count of 4,194,304 (1,024 x 4,096).
- **The post-hook** saw 9 optimizer steps and hashed all 128 adapter tensors' gradients and values after measured
  steps 1 and 2.
- **The seed** (FRL's check): every process of one seed has the same adapter hashes after the re-init and the same
  token ids.
- **The box** (FRL's check): every process records the same versions block, and the same sha256 for the kit files it
  ran (`frl_router.py`, `mnull_null.py`, `mnull_measure_steps.py`), which are reported.

## Gates

G2 to G4 make the predictions UNTESTED when they fail. G1 decides what a verdict may be cited for, not whether it is
read: B and N are compared with the same box's A, so the comparison stands on any L40S, but only a box that computes
FRL's arm R measures the gap HTG and FRL reported. None VOIDs.

- **G1, the box is FRL's L40S.** Arm A's 24 first-draw losses (three seeds x 8 steps) equal FRL's
  `frl-step-mixtral-l40s-1` arm-R losses, as float64 values. Why exact is expected: FRL's arms repeated themselves
  exactly on both cards, and Mixtral's two-term folds have no order to vary. HTG's arm T, which is deterministic, gave the
  same 8 losses on two RTX 5090 hosts (Qwen3-30B-A3B at an earlier e4b commit; `bench/htg/receipts/htg-5090-1/` and
  `htg-5090-2/`, `receipts/step_T_1.json`). Arm A runs FRL's code with recording added, so G1 passing also shows the
  recording changed nothing. Whether arm B repeats FRL's arm-T losses is reported (P3).
  - **G1 passes:** the verdicts apply to the gap HTG and FRL reported on Mixtral and the L40S.
  - **G1 fails:** P1 and P2 are read on this box's own A, B and N, and are cited only as this box's reading. `G_B` is then
    a new measurement, and no licence below may say it explains HTG's or FRL's numbers.
- **G2, every arm repeats.** Each arm's draw 2 of seed 1689 is within 0.01 of its draw 1 at every step (FRL's rule,
  `frl_reduce.py` 77).
- **G3, B and N are backward-only changes, as registered.** At every seed (first draws), arms B's and N's losses at
  steps 1 and 2 equal arm A's exactly, and arms B's and N's adapter gradients after step 1's backward are arm A's bytes
  (the step-1 identity, from the post-hook).
- **G4, N has the gather order's size and is a third rounding.** From arm N's three first-draw processes:
  - at the warm step and step 1 (the shadow's rows 0 to 63 of each process) every A-N, A-B and B-N count is zero;
  - pooled over steps 2 to 8 (rows 64 to 287), the 32 layers and the three seeds, with `n_AN`, `n_AB` and `n_BN` the
    counts of differing elements: `n_AB > 0`, `1/3 <= n_AN / n_AB <= 3` and `n_BN / n_AB >= 1/4`.

  Steps 2 to 8 are pooled because each row compares three roundings of the same per-row gradients, a local measure that
  holds on any trajectory, and because at step 2 `B` is at its smallest.

## Predictions

`g_X(s)` is the largest absolute gap over the 8 steps between arm X's and arm A's losses at seed `s`, first draws; `G_X`
is its median over the three seeds. This is FRL's statistic with arm A as the reference.

| id | prediction | verdict rule |
|---|---|---|
| **P1** | The gather order moves Mixtral's losses no more than three times as far as a valid rounding change of its own kind and size does: `G_N >= G_B / 3`. | VOID first: when any of the twelve processes does not bind. Else tested when G2 to G4 pass and `G_B >= 0.03` (FRL's test gate). If tested: **HELD** if `G_N >= G_B / 3`; **FALSIFIED** if `G_N < G_B / 4`; UNTESTED between the two (three seeds cannot decide it). UNTESTED when not tested. |
| **P2** | A valid rounding change of the gather order's kind and size alone moves Mixtral beyond HTG's bar: `G_N > 0.01`. | VOID as P1. Else tested when G2 to G4 pass. If tested: **HELD** if `G_N > 0.01`; **FALSIFIED** if `G_N <= 0.01`. UNTESTED when not tested. |
| **P3** | Reported: every process's losses; per seed and step the gaps B-A, N-A and N-B, with `g_NB(s)` and `G_NB`; per step the decisions whose top-2 set differs from arm A's, for B and N; the shadow's shares of differing elements, relative L2 sizes and RMS `d / p` per step (pooled over the layers), and its per-layer counts at step 2; the post-hook's hash comparisons at steps 1 and 2; G1's detail, and whether arm B's losses equal FRL's arm-T losses. | REPORTED; VOID as P1. |

**What G1 makes known in advance.** If G1 passes, the box computes FRL's arm R, and arm B is expected to repeat FRL's arm
T, so `G_B` is expected to be 0.0819: P1 then reads HELD at `G_N` of about 0.0273 or more and FALSIFIED below about
0.0205. That is said
here, before the run, rather than presented as a new measurement. The factors and the gate were chosen without reference
to 0.0819. P2 is expected to read HELD: on the L40S every perturbation FRL compared moved Mixtral's median gap by 0.08 to
0.11. It asks whether this one does too.

### Where the numbers come from

- **P1's factors.** The 3 is borrowed from FRL, where it is the reduction a HELD must show (FRL-PREREG.md 182 and
  206-208), a different use. In FRL's own receipts, the medians of comparable perturbations within one box differ by at
  most 1.9 times: arm T against arm R under the two routers, 0.0819 and 0.1084 on the L40S (1.32 times) and 0.0270 and
  0.0418 on the H100 NVL (1.55 times); the fp32 router against the bf16 one under the two gathers, 0.1128 and 0.0971
  (1.16 times) and 0.1028 and 0.1928 (1.88 times). Single seeds vary far more: the 24 per-seed gaps run from 0.0175 to
  0.2155. So the rule's error rates were estimated by drawing two medians of three from FRL's per-seed gaps, independently
  (seeds shared by the arms may correlate their gaps, which would lower these rates):

  | if the token gather's gaps are truly | HELD | FALSIFIED | UNTESTED (between) |
  |---|---|---|---|
  | the null's size | 0.92 (L40S gaps) to 0.87 (both cards' gaps) | 0.03 to 0.07 | 0.05 to 0.06 |
  | five times the null's | 0.22 to 0.32 | 0.69 to 0.61 | 0.09 to 0.07 |
  | ten times the null's | 0.05 to 0.11 | 0.88 to 0.83 | 0.07 to 0.06 |

  FALSIFIED at 4 rather than 3 holds the false-FALSIFIED rate near 5%; between 3 and 4 is left UNTESTED. With three seeds
  this test tells a gap several times the null's from the null's; it cannot tell a 50% difference.
- **The gate `G_B >= 0.03`** is FRL's P5 gate, three times HTG's bar: with no gap to explain, P1 tests nothing.
- **P2's 0.01** is HTG's P5 bar, borrowed as a number.
- **G4's bounds.** A factor of 3 either way is the factor P1's HELD uses. The B-N floor of a quarter keeps a null that
  sits within B's rounding from counting as a different rounding; in the CPU simulations above the ratio ran 0.38 to
  0.84. The CPU rehearsal of this box on a tiny Mixtral (Stage 0, not a receipt) read `n_AN / n_AB` 0.84 and
  `n_BN / n_AB` 0.48.

## What a result licenses, and what it does for #2205

The owner holds #2205 (`tokens` the default everywhere, with a Mixtral scope note). Each verdict says what that note may
say.

| outcome | licence | for #2205's Mixtral note | not licensed |
|---|---|---|---|
| P1 HELD | On Mixtral-8x7B and this L40S, over 8 steps on random token ids, a valid rounding change of the gather order's kind and size, made without the token gather, moves the losses at least a third as far from expert gather's as the token gather does. With G1 passing, the gather-order gap HTG and FRL read on Mixtral is no more than three times what such a change makes. About one reading in four would still say this if the token gather's gaps were truly five times the null's (above). | The note may say that on Mixtral the 8-step losses under `tokens` part from those under `rows` by no more than three times what a different valid rounding of the same gradient does, citing this lane's `G_B` and `G_N`, and that the gap is therefore no evidence of a token-gather defect. With G1 failing, it may say so of this lane's reading only. | That the token gather is correct (HTG's Level 1 and P1 to P4 carry that); that the two gaps are equal; other families, cards, fixtures or longer training; training quality; any rounding change at another site. |
| P1 FALSIFIED | The token gather moves Mixtral's losses more than four times as far as a valid rounding change of its own kind and size does, on this L40S, over 8 steps. The gather-order gap is not explained by a rounding change of that kind alone. About one reading in twenty would say this when the two are truly the same size (above). | The note may not call the gap rounding sensitivity. It must say that on Mixtral (Ada) the token gather's losses part from the expert gather's more than a same-size rounding change does, cause not established. | A defect claim or any mechanism; other families or cards. |
| P2 HELD | On Mixtral-8x7B and this L40S, two valid roundings of the same backward sum part in 8-step loss by more than HTG's 0.01, so a loss gap above that bar on Mixtral cannot by itself tell the token gather from a valid rounding change. | The note may say that HTG's 0.01 bar is below Mixtral's own sensitivity to a valid rounding change of that kind. | A new bar for any family; anything about the families where P5 held. |
| P2 FALSIFIED | A valid rounding change of that kind keeps Mixtral within HTG's 0.01 over 8 steps on this L40S. | Nothing beyond P1's row. | As P2 HELD. |
| any UNTESTED or VOID | Nothing. One re-ask may be registered by amendment, naming the cause. | Nothing. | |

No claim is added to `docs/claims.json` by this document, and no verdict is combined across P1 and P2.

## Stage 0 (CPU, USD 0)

`tests/test_mnull_*.py`, run before any rental:
- **Arm N on the shipped code.** The shipped `_train_forward` in both gather modes and arm N, with stand-in kernels and
  `k = 2`, bf16, on the hot bus:
  - N's forward is arm A's bytes under grad and no grad, and N's adapter gradients at the layer are arm A's bytes;
  - with every `B` zero, the three arms' input gradients are equal;
  - with non-zero `B` at a scale that keeps the four terms' exponents within 14, N's input gradient is the correctly
    rounded sum (an exact rational sum of the four bf16 terms, rounded to nearest even once) and differs from both A's
    and B's;
  - the shadow's three roundings equal A's, B's and N's input gradients, element for element;
  - the installer refuses a source with another sha256 and a line that does not occur exactly once.
- **N's other paths, each isolated:** no adapter (`lora` None: the delta's gradient arrives as zeros, and N's input
  gradient is A's), an fp32 compute dtype (two distinct outputs; the shadow skips), `k` other than 2 (the shadow skips;
  N still folds once), and more than the shadow's row capacity (counted, not recorded). None is reachable on the box
  (Mixtral is top-2 at bf16 with adapters, 288 calls); the tests show each does what the code says.
- **Mutants of arm N, each turning a test red:** the fold cast per row (arm A's rounding); the delta's gradient dropped;
  the delta's twin gathered in another row order; the delta still reading `x_rows.to(cd)` (the same gradient, caught by
  the shadow); the shadow's A and B swapped.
- **The reducer,** on synthetic receipts covering every verdict and gate, with mutants that would flip a verdict: the
  bar's direction, a mean for the median, the last step for the largest gap, the second draw for the first, a tolerance
  in G1, G1 failing made UNTESTED, no repeat check, no G3, G4's bounds reversed or widened, G4's zero rows unchecked, G4
  read at a shifted row window, no `G_B` gate, the band's two bounds swapped, UNTESTED before VOID, and `>=` for P2's
  `>`.
- **The box script,** rehearsed on a CPU in a sandbox as FRL's is (`tests/test_frl_steps_smoke.py`), every process a real
  process on a tiny Mixtral with stand-in kernels, the real reducer at the end, and every exit code.

A GPU pre-flight is not required. If one is run, it is a shake under its own owner line, not a reading.

## The box and the spend

The box runs through `bench/tc1/tc1_drive.sh` with the lane's runner, on FRL part (b)'s pins: e4b at the launch commit;
transformers 5.18.0; bitsandbytes 0.50.2; grouped-nf4-gemm at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`; image
`pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel`. The model download is FRL's block (RLG Amendment 1's, `brotli>=1.2.0`, up
to 3 attempts). The worst case is the launcher's formula on FRL's L40S terms: wall-clock cap x rate cap + download GB x
0.02 USD.

| box | card | rate cap (USD/h, GPU + 220 GB storage) | wall cap (h) | download (GB) | worst (USD) |
|---|---|---|---|---|---|
| `mnull-step-mixtral-l40s-1` | L40S | 1.00 | 3.0 | 100 | **5.00** |

- **One L40S only.** It is the card where the gap is large and FRL's test gate passed. On the H100 NVL FRL's `G` was
  0.0270, under the 0.03 gate, so a box there that repeats FRL would read P1 UNTESTED by this registration's own gate,
  and its worst case on FRL's terms (14.25 USD) is over this lane's 10 USD.
- **Time.** FRL's L40S box ran its sixteen step processes, the install, the download and the bake in 67 minutes. This
  box runs twelve. The cap is 3.0 h.
- **Disk:** the floor is FRL part (b)'s, 160 GB (the model, the arena, the install and headroom).
- **The owner line** names the box and a ceiling of 5.00 USD. **Two strikes:** a box that ends without its receipts for
  a reason outside the kit may be rented once more with the same kit, under a line that raises the ceiling to 10.00 USD.
  A second such box, or any kit fault, stops the lane until an amendment names the cause.

## Stop rules

- No re-run to move a verdict.
- A failure of the load, the tripwire, the fetch or the bake is REFUSE, not a result.
- Receipts ship in their own pull request.
- Anything this document did not foresee is a dated amendment in a sibling file, before the run it affects.

## Not in scope

Other families, cards, fixtures, placements and step counts; text batches; the fp32 router; rounding changes at any other
site; training quality; any default, gate or claim change.
