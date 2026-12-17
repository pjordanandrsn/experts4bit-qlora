# RLG: with every layer's routing locked to the reference's, does the fused MoE training path match the reference's gradients? (e4b against itself; registered before any run)

Registered 2026-12-16 against experts4bit-qlora `b765fe43419157d59638b6a7cd1e36e808614934` (`main`).

- **Lane: RLG** (routing-locked gate), named at registration. It has no P-number.
- **Issue: experts4bit-qlora#2211.** It is the work item, and it authorizes no run. A run needs an owner line on the issue that
  names the box class and a spend ceiling.
- This text is frozen at the commit that adds it, which is pushed before any measurement exists. A change after that is a dated
  amendment in a sibling file, written before the run it affects.
- No package code changes on this lane, and no default moves. The mutants below are test code.
- **Two stages.** Stage 0 is plain test code on a CPU, USD 0, and is not this registration's measurement: `tests/test_rlg_stage0.py`
  runs the gate on a tiny model with the kernel stood in for, and with mutants that must fail it. Stage 2 is the registered box:
  one RTX 5090 on Qwen3-30B-A3B. Its kit is `bench/rlg/` (`rlg_run.sh`, `rlg_measure.py`, `rlg_reduce.py`,
  `rlg_manifest_template.json`), rehearsed on a CPU by `tests/test_rlg_measure_smoke.py`; the reducer is self-tested by
  `tests/test_rlg_reduce.py`.

## The question

When every layer of Qwen3-30B-A3B routes each token to the experts the reference chose, with the reference's routing weights,
is e4b's fused training path (`enable_fast_train`) as close to the reference's training step as a more precise evaluation of
the same quantized function is? The step is one forward and one backward of the expert LoRA, at step 0, on 512 tokens of text.

## Why: the evidence, and what it cannot separate

Lane RFM's registration (`bench/rfm/RFM-PREREG.md`, 26-40) quotes a private reproduction of MoEFactory's training of
Qwen3-30B-A3B on one RTX 5090: two valid forward paths agree on only 79.41% of top-8 expert sets (bf16 against fp32 expert
compute), the accelerated forward on 78.58%, and a candidate's own router disagreed with forced routes in 9.5% to 10.2% of the
decisions. Gradients follow the routing, so an end-to-end gradient comparison mixes a defect with the routing on which two
correct paths disagree. RFM's licence for its P1 HELD (`RFM-PREREG.md`, 211) is that gradient and output parity are compared with
the routing locked to the reference's sets. No model-wide lock exists in this repository: routes are forced only at module level
(`tests/test_expertslora_paths.py`, `tests/test_fused_train_parity.py`).

The existing model-level gradient gate, `bench/dgrad-gate/`, compares end to end with live routing, and it has a gap this lane
closes: it captures gradients at step 0 (`dgrad_gate.py`, 104-109) with every LoRA B at its zero initialisation
(`experts4bit_qlora/lora.py`, 515 and 517), so every LoRA A gradient is exactly zero in every arm, and its `rel()` reads a zero
against a zero as 0.0 (`dgrad_gate.py`, 83-86). Half the tensors it compared were vacuous.

## What exists today (read from source at the pinned commit)

- `fused_experts_train_forward(lora_mod, hidden_states, top_k_index, top_k_weights)` (`experts4bit_qlora/engines/fast.py`, 726)
  groups the rows from the indices it is handed (760-763) and weights them with the weights it is handed: `_PermGather` gathers
  them, `_ScatterCombine` combines (834-836). The kernel is grouped-nf4-gemm's `nf4_qlora.fused_grouped_lora`, imported at every
  call (746); it needs CUDA and Triton (870).
- `enable_fast_train` rebinds the `ExpertsLoRA` module's `forward` and nothing else of the MoE block (957-961). It counts what it
  patched and skipped in `FAST_TRAIN_STATS` (155-156). Its shipped defaults also fuse the rotary embedding, the RMSNorms and q/k/v,
  route the loss through the chunked LM loss when the logits would reach 1 GiB, and put the checkpointed layers on e4b's reentrant
  checkpoint (977-1015). It compresses the expert absmax unless `E4B_ABSMAX_DQ=0`, and the compression survives
  `disable_fast_train` (873-883); the reference reads the compressed absmax too (`lora.py`, 717-720).
- `ExpertsLoRA.forward` (`lora.py`) reads `compute_dtype = base.compute_dtype` on every call and casts its input to it (679-680),
  accumulates in fp32 (704), multiplies each expert's output by its routing weight in the compute dtype (766) and adds it with
  `index_add_` (767). Its adapters are built in the load's dtype (`experts4bit_qlora/loader.py`, 1878-1882): bf16 on this load,
  as the recipe's default `adapter_dtype` is (`experts4bit_qlora/recipe.py`, 44).
- transformers' `Qwen3MoeTopKRouter.forward` computes bf16 logits, an fp32 softmax and `torch.topk` on it (RFM-PREREG.md, 59-62),
  renormalises the top-k values when `norm_topk_prob` is set (Qwen3-30B-A3B sets it) and casts them to the logits' dtype; the MoE
  block hands the router's weights and indices to `self.experts`. The box's tripwire checks these lines by content.
- The deterministic mode, `E4B_TRAIN_DETERMINISTIC=1` (`experts4bit_qlora/engines/train_determinism.py`, 45-91): the deterministic
  token gather, deterministic algorithms around each backward, cuBLAS's workspace setting checked before any CUDA work.
- The trainer enables Hugging Face's non-reentrant checkpoint and the inputs' gradients (`experts4bit_qlora/train.py`, 593-594).

## The lock

A forward hook on each layer's `mlp.gate` (RFM's hook point) receives the router's own `(logits, weights, indices)` and returns
`(its own logits, the forced weights, the forced indices)`. The block passes the last two to `mlp.experts`. Nothing is bypassed:
the fused path consumes what it is handed.

- **R0, the capture.** The reference's own training step, unlocked. Per layer it records the indices in the router's top-k order
  (the order is part of the bytes), the bf16 weights and the MoE block's input, from the first router call of the step. They are
  written to the lock file, whose sha256 is in R0's receipt; every later process checks it.
- **Variant A, the gate.** Indices and weight values from R0. The weights are a fresh bf16 leaf with `requires_grad`, one per layer
  per step, returned by every router call of that step: dL/d(weights) flows through the fused path's weight backward
  (`_PermGather`, `_ScatterCombine`) and stops there. The router's branch of dL/d(MoE input) is cut in every arm.
- **Variant B, diagnostic.** Indices from R0; the weights are the step's own fp32 softmax gathered at them, renormalised, cast to the
  logits' dtype: the router's arithmetic with its top-k replaced by a gather. It carries the router branch of dL/d(MoE input).
- **The would-be log, never acted on.** Per arm, layer and router call: the router's own top-8 set against the forced one, the
  number of tokens whose set differs, the forced experts outside the own top-8, their ranks in the own order, and the own bf16
  margin `l(8) - l(9)` of each token whose set differs. It is the drift-only flip rate under a fixed routing, and it shows a
  checkpoint recompute that would choose differently.
- **Checkpointing.** The router runs once per layer in the forward and again in the recompute. Hugging Face's non-reentrant
  checkpoint (arms R and C) stops its recompute once it has what the backward needs, so the experts' second call may not run to the
  end; e4b's reentrant checkpoint (arm F) runs it whole. The lock returns the same leaf in every call of a step, and the counts
  below are taken over the calls that ran to the end.

## The arms

One load per process, one arm. The process's `--arm` selects it, and the receipt records it.

| arm | expert path | how |
|---|---|---|
| **R** | the reference, bf16 expert compute as loaded | `ExpertsLoRA.forward` |
| **C** | the reference with fp32 expert compute: the envelope | `base.compute_dtype = torch.float32` on all 48 expert bases (RFM's arm C) |
| **F** | the fused path, the gate's configuration | `enable_fast_train(model)` with `E4B_FUSED_ROPE=0 E4B_FUSED_RMSNORM=0 E4B_TRAIN_FUSE_QKV=0 E4B_CHUNKED_LM_LOSS=0` |
| **FS** | the fused path as shipped, reported only | `enable_fast_train(model)` with those four at their defaults |

Arm F changes only the expert forward and its backward: with the four fusions off, attention, norms, embeddings, the loss and the
residual adds are the same modules in every arm, and with the routes locked every input of the expert forward but the layer's
own input is byte-equal across arms. Arm F's checkpoint is e4b's reentrant one, which `enable_fast_train` installs for any user
(`E4B_CKPT_OFFLOAD` at its default); it recomputes the same forward.

**Held fixed in every arm**, each checked by the receipt:
- `E4B_TRAIN_DETERMINISTIC=1` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`, which turns on `E4B_TRAIN_DET_GATHER=1`;
- `E4B_ABSMAX_DQ=0`: every arm reads the stored fp32 absmax (the compression is lossy and would differ between arms);
- `E4B_REFERENCE_EXPERT_ORDER`, `E4B_CKPT_OFFLOAD`, `E4B_MOE_KEEP_LAYERS`, `E4B_GROUPING`, `E4B_COMBINE_CHUNK` unset;
- TF32 off and fp32 matmul precision `highest`, read again when the receipt is written;
- only the expert adapters train; `output_router_logits` false, so the load-balancing loss (which re-runs softmax and top-k on the
  recorded logits) is not in the step;
- **the adapters:** A drawn from a fixed generator (seed 2211) with the constructor's std 1/r, B from another (seed 77) with
  std **1e-2**, in fp32 on the CPU and cast to bf16, the same bytes in every process (their sha256 asserted equal to R0's);
- Hugging Face's gradient checkpointing and `enable_input_require_grads()`, as the trainer does.

## The load

`Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` (RFM's pin), loaded by
`load_moe_4bit_streaming(snapshot, "cuda", torch.bfloat16, r=8, alpha=16, quant_type="nf4")`: RFM's resident load, NF4 experts
at blocksize 64, bf16 elsewhere, bf16 expert adapters. The arena load is not chosen for RFM's reason (`RFM-PREREG.md`, 98-103): it
has no fp32-compute arm. A resident load of the model on an RTX 5090 took 43.9 s (`RFM-PREREG.md`, 102), and dgrad-gate's
resident 48-layer step at 512 tokens with this checkpointing peaked at 23.1 to 27.9 GB on an RTX A6000
(`bench/dgrad-gate/gate_48L_qwen30b_truth_a6000.json`), under the card's 32 GB.

## The fixture

RFM's fixture (`RFM-PREREG.md`, 105-116), its first 512 ids: `ds_alpaca.json` as `bench/tp4/tp4_alpaca.py` builds it, sha256
**`5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb`**, the `train` rows in stored order rendered with
`ALPACA_PROMPT`, eos after each, concatenated; the first 512 ids as 2 sequences of 256 (RFM's first two rows). Labels are the
ids (the model shifts them). 512 x 151,936 x 4 B of fp32 logits is 311 MB, under the chunked loss's 1 GiB threshold, so arm FS
takes the stock loss too. Every process records the sha256 of the 512 ids; they must equal R0's.

## Processes, in this order

Each is its own process with its own receipt (`receipts/<tag>.json`): **R0** `capture`; under Variant A **R1**, **C1**, **F1**,
**R2**, **C2**, **F2** (`step --arm X --variant A --draw N`); under Variant B **RB**, **CB**, **FB**; **FS** under Variant A.
Then the reducer decides two bounded follow-ups:
- **the swaps, only after a gate FAIL** (P1 FALSIFIED): `swaps --arm C` and `swaps --arm F`, each one process that runs 48 locked
  steps, arm X at one layer and the reference elsewhere (`set_site`: arm C's fp32 at that layer, or `enable_fast_train` on that
  layer's experts alone);
- **the knob toggles, only when FS is beyond the envelope** on some statistic: FS four more times, each with one of the four
  fusions off (`--knob-off`).

Then the reducer again. R0 or R1 failing stops the box: every later process reads their files.

**Each step process**, after its training step under Variant A, runs **the local replay**: each layer's `mlp.experts` alone on
R0's captured input, indices and weights (a leaf), with R1's dL/d(MoE output) at that layer as the upstream gradient. R1's replay
must equal R1's own step at every layer byte for byte (it is the same arithmetic on the same bytes); the other arms' replays are
compared with it.

**Saved for later processes** (outside the driver's copy, removed at every exit): the lock (R0), every tensor of R1, C1, RB and CB,
C1's replay, and the loss and dL/d(embeddings) of C1 and F1 (the swaps' additivity). About 5 GB.

## What is recorded

Distances are computed on the box in fp64, every one normalised by the reference's norm:
`d(X, Y) = ||X - Y|| / ||R||`, so that `d(X, R) <= d(X, C) + d(C, R)` holds exactly. The reference R is R1 under Variant A and RB
under Variant B; arm C is C1 or CB.

| statistic | where | dtype |
|---|---|---|
| the loss | the model | fp32 |
| dL/d(embeddings' output) | the model | bf16 |
| the MoE block's output | per layer | bf16 |
| dL/d(MoE block's input) | per layer | bf16 |
| dL/d(routing weights) (the leaf under A) | per layer | bf16 |
| dL/d(gate_up_lora_A), dL/d(gate_up_lora_B), dL/d(down_lora_A), dL/d(down_lora_B), pooled over the layer's 128 experts | per layer | bf16 |

The loss is recorded and **reported beside the gate, never gated** ("The loss", below). So 1 + 7 x 48 = **337 gated statistics
end to end** (dL/d(embeddings) and the per-layer seven), and 7 x 48 = **336 in the local replay** (its output, dL/d(input),
dL/d(weights) and the four adapter groups). Reported beside each, without a bar: max |X - R| / max |R|; the worst row (token) of the
per-token tensors; the worst expert slice of the adapter gradients; rho. Every process also records the sha256 of every tensor
its step produced, the would-be log, the evidence below, and, for arms F and FS, the kernel package's and the fusions' own
counters.

## Binding checks, each VOIDs what its own process measured

- **The environment and the model**, as held fixed above; 48 layers, 128 experts, top-8, `norm_topk_prob` true, bf16 router
  logits, the pinned snapshot; the dataset's sha256, the token ids and the versions block equal R0's.
- **The arm took.** Arm C switched 48 bases and arm R none, and every base held the arm's dtype; in every layer every reference
  projection (`base._project`) ran in the arm's dtype and arm F ran none. `enable_fast_train` patched 48 and skipped none in arms F
  and FS (`FAST_TRAIN_STATS`), compressed no absmax, and routed all 48 checkpointed layers; arms R and C patched nothing.
- **The adapters** are R0's bytes, B non-zero, unchanged through the step.
- **The lock took.** The lock file is R0's. In every layer: the router ran, and the experts ran to the end at least once; a
  forward pre-hook on `mlp.experts` saw the forced indices and weights in every call; the rows per expert equalled
  `bincount(forced indices)` in every call that ran to the end (read where each path computes them: the reference's gate_up
  projections, the fused path's `sizes` and `expert_ids` at the kernel's entry, two kernel calls per experts call); each leaf
  (the weights, each adapter tensor) and each captured gradient arrived once.
- **The adapter slices of unrouted experts have no gradient.** For arms R and C a non-zero slice VOIDs the process; for arm F it is
  a gate failure at that layer (P1).
- **The reference's recompute equals its forward** (its own top-8 sets and its MoE outputs), for arms R and C.
- **R reproduces R0.** R1's and RB's forward bytes (every layer's MoE output and the loss) equal R0's. R2's are compared with
  R1's by P2: a difference there is P2 FALSIFIED, never a binding failure.
- **Saved files.** Every file a process saved is named in its receipt with its sha256, and every process that reads one checks it.

## Predictions

The rule, for one statistic s and one candidate draw F, with C = C1 and R = R1: the envelope is `e = d(C1, R1)`, and

> **d(F, R1) <= **2** x d(C1, R1)**.

k = 2 is the triangle inequality's: a path no further from C than R is satisfies `d(F, R) <= d(F, C) + d(C, R) <= 2e`.

| id | prediction | verdict rule |
|---|---|---|
| **P1** | Under Variant A, the fused path F is inside the envelope: **(a)** end to end, on all 337 gated statistics; **(b)** in each layer's local replay, on all 336, with arm C's replay as that statistic's envelope; and no adapter slice of an unrouted expert has a gradient. Both draws, F1 and F2. | HELD if (a) and (b) hold for both draws. **FALSIFIED** if any statistic that can be read exceeds its bar in either draw, or an unrouted slice has a gradient. VOID otherwise: a draw refused by a binding check or missing, a statistic that cannot be read, R1's replay not equal to its step. |
| **P2** | The reference repeats itself: R2's every recorded tensor (the loss, dL/d(embeddings), and per layer the MoE input and output, dL/d(MoE input), dL/d(MoE output), dL/d(weights) and the four adapter gradients) has R1's bytes. | HELD or FALSIFIED. VOID if R2 is missing or does not bind. |
| **P3** | Variant B, reported: d(FB, RB) against `2 x d(CB, RB)` on the same 337 statistics, and the ones beyond it; the loss beside them. | REPORTED; VOID if RB, CB or FB does not bind (RB must reproduce R0's forward). |
| **P4** | The would-be log, reported: per layer and router call, the tokens whose own top-8 differs from the forced one, for R1 (zero by construction), C1 and F1. | REPORTED; VOID if one of them does not bind. |
| **P5** | The swaps' additivity, reported: per arm X in {C, F}, `||sum_L (X_L - R1) - (X_all - R1)|| / ||X_all - R1||` for the loss and for dL/d(embeddings), with the per-site table: F at layer L alone against C at layer L alone, the same rule on layer L's own seven statistics (the other layers' statistics carry the site's perturbation only as propagated rounding, whose envelope can sit near zero, and are reported, not judged). | REPORTED when the swaps ran; UNTESTED when they did not (no FAIL); VOID if a swaps receipt does not bind. |
| **P6** | The shipped defaults, reported: d(FS, R1) against the same envelope on the 337 statistics (the loss beside them), and, when FS is beyond it somewhere, each knob toggle's count beyond it. | REPORTED; VOID if FS or C1 does not bind. |

**The lane is VOID unless P2 is HELD:** P1 is then VOID too, since the reference does not define one step. **Arm C must repeat
itself the same way** (C2's tensors equal C1's), or P1 is VOID: the envelope is not one function.

**A statistic is VOID** when the reference's norm is zero (a comparison of zeros is never agreement: dgrad-gate's gap) or when the
envelope is empty (`d(C1, R1) = 0`: arm C did not perturb it, and `2e = 0` separates nothing).

**rho > 1, stated in advance.** `rho = d(F, C1) / d(C1, R1)`, reported for every statistic. By the triangle inequality every
statistic beyond the bar has rho > 1, so rho cannot tell a defect from a correct path that is less precise than the reference (a
different bf16 accumulation order, say). The registration's reading: **a statistic beyond `2e` is P1 **FALSIFIED**, whatever rho is.**
The lane grants no separate pass to a less precise path: a candidate further from the fp32-expert arm than twice the reference's
own distance is not accepted as the reference's equal here, whatever the cause. A FALSIFIED P1 is therefore not by itself a defect
claim (its licence says so); a statistic inside the bar with rho > 1 passes, and its rho is reported.

**The localisation**, reported with P1: the layers whose local replay fails (clause b), the layers whose unrouted slices have a
gradient, the layers a binding refusal names, the per-layer end-to-end statistics that fail (a defect at layer L moves the forward
above L and the backward below it), and, after a FAIL, the swap sites whose own layer's statistics fail.

### Why clause (b) is in the gate

Stage 0 (below) measured, before this text was frozen, that the end-to-end statistics alone do not resolve a 1% error in the LoRA
scaling at one layer: on the Stage 0 model it reads 1.75 to 1.93 times the envelope end to end, under the bar, and 2.44 to 2.75
times it in that layer's local replay, over it. The local replay removes the drift every layer below carries, so its envelope is
smaller (Stage 0: about 5e-3 against 9e-3 for the adapter gradients). Both clauses use the same rule, and the replay runs in every
step process (it costs one expert forward and backward per layer).

### The loss: reported, not gated

The loss is one number. For a tensor, a path as precise as the reference whose rounding is independent of it reads about
sqrt(2) times the envelope, because the norm averages over the elements: under the bar. For one number the same ratio does not
concentrate. With independent rounding errors of equal size it is |X - 1| for a standard Cauchy X, which exceeds 2 with
probability 0.35 per draw. Stage 0 measured this before this text was frozen: the correct code reads 0.86 times the envelope on
the loss with the registered adapters, and 1.24, 1.50, 2.93 and 30.0 times it under four other draws (seeds 3/4, 1/2, 5/6 and
11/13), while its worst tensor statistic stays between 1.07 and 1.09 end to end and between 0.97 and 0.98 in the replay under
all five.
`tests/test_rlg_stage0.py` runs the gate under two of those draws. The loss is therefore reported with d / e and rho in P1, P3
and P6, and still read where its bytes are what matters: R1 against R0, P2's repeat, and P5's additivity. The forward is gated
through every layer's MoE output, and the backward through dL/d(embeddings), which carries every layer's.

### Where the numbers come from

- **k = 2:** the triangle inequality, above. Not fitted: no box has run this kit, and the locked envelope on the real model is
  unmeasured (dgrad-gate's live-routing 5.2e-2 bounds it from above).
- **B's std 1e-2:** `tests/test_chunked_loss_qlora_golden.py`'s perturbation of LoRA B (11-12), required non-zero by the review.
- **The mutant floors:** Stage 0's own measurements, below.

## Stage 0: the gate on a CPU (plain test code, USD 0)

`tests/test_rlg_stage0.py` runs this kit's own `prepare`, `Instrument`, `run_step`, `local_replay` and `set_site`, and the
reducer's rule, in one process on a tiny `Qwen3MoeForCausalLM` (four layers, 128 experts, top-8, hidden 64, `output_router_logits`
false), NF4 experts under `ExpertsLoRA` with bf16 adapters, 2 x 256 tokens, `E4B_TRAIN_DETERMINISTIC=1`. Arms R, C and F; R0's lock;
Variant A; the local replay; every single-site swap of arms C and F.

**The one stand-in:** `nf4_qlora.fused_grouped_lora` needs CUDA and Triton, and `tests/test_fused_train_parity.py` skips the
fused path on a CPU (177). Stage 0 substitutes it behind its signature: per group, bitsandbytes' NF4 dequantize of that expert to
fp32, an fp32 GEMM, the result in the activation's dtype (the kernel's contract: NF4 decoded to fp32, fp32 accumulation, a bf16
epilogue), plus grouped-nf4-gemm's own `_lora_delta_grouped_loop`. Everything else on arm F's path is fast.py's.

**It must PASS on the correct code**, and it does (measured when this text was written): the worst end-to-end statistic is 1.09 of
the envelope (rho 0.96), the worst replay statistic 0.98 (rho 0.86), no swap site fails, no statistic is VOID. A byte-equal
candidate reads zero: `enable_batched_train`'s forward (byte-equal, `tests/test_fused_train_parity.py` 301-308) reads `d = 0` on the
loss and every layer's MoE output under the lock.

**The mutants**, each a monkeypatch active only while the fused forward runs for layer 2's experts. Each must fail the gate, and
the localisation must name layer 2 and no other. Measured (the worst statistic, as a multiple of its envelope):

| mutant | end to end (a) | local replay (b) | named by |
|---|---|---|---|
| a wrong expert id (the kernel reads the next expert's weights for one group) | 21.3 | 35.1 | replay, swap |
| a routing weight dropped, the row not renormalised | 39.3 | 61.8 | replay, swap |
| the weights not renormalised (the router's own top-k probabilities) | 109.6 | 173.2 | replay, swap |
| gate and up swapped in the epilogue | 24.5 | 40.2 | replay, swap |
| the LoRA scaling x 1.01 | **1.77 (passes)** | 2.75 | replay, swap |
| the LoRA scaling applied twice | 204.9 | 349.5 | replay, swap |
| a wrong `_PermGather` backward (dL/d(weights) to the wrong slots) | 149.6 | 230.2 | replay, swap |
| a path that re-derives its own top-k | 31.4 | (inside) | the rows-per-expert check refuses it |
| a backward-only sign error (the kernel's dgrad negated) | 204.4 | 342.3 | replay, swap |

**The floors**, registered as measured: end to end, a one-layer scaling error of 1% is not resolved and one of 2% is (about 3.2
times the envelope); in the local replay, 1% is resolved and 0.5% is not (about 1.6 to 1.8). The re-derived top-k is invisible to
the replay (on R0's input the router's own choice is the forced one) and is refused by the count check, which needs the candidate's
own top-8 to differ from the forced one at that layer (asserted). Stage 0 also measured the swaps' additivity for arm C on
dL/d(embeddings) at a residual of about 2.3: rounding perturbations do not add the way a smooth one does, which is why P5 has no bar.
The box rehearsal (`tests/test_rlg_measure_smoke.py`, 48 layers) showed why a site is judged on its own layer only: judged on every
statistic of the model, about a third of the correct sites failed on statistics far from the site, where a single site's envelope is a few
propagated roundings.

**Stage 1** is the same test with the real kernel on any sm_80+ CI GPU; it is not this registration's.

## What a result licenses

The licences are about how e4b's fused training path and the MoEFactory reproduction gate correctness. This lane changes no gate;
each licence is a proposal a later pull request may cite.

| outcome | licence | not licensed |
|---|---|---|
| P1 HELD | Under the lock, the fused training path (the MoE fusion alone) is within twice the fp32-expert envelope of the reference on every registered statistic, end to end and layer by layer: it may be cited as matching the reference's step-0 gradients on Qwen3-30B-A3B at this fixture, to the reference's own precision. | Training quality over steps, the live routing, other fixtures, models or families, the shipped defaults (P6), a defect smaller than the floors. |
| P1 FALSIFIED | The fused path is further from the reference than twice the fp32-expert envelope on the listed statistics (every such failure has rho > 1); it is not accepted as the reference's equal here. The localisation names the layers. | A defect claim by itself: one needs a later pull request that reproduces the named layer's failure in isolation. |
| P2 HELD | The reference's training step repeats itself byte for byte on this box under `E4B_TRAIN_DETERMINISTIC=1`: a repeat of it is a valid control. | Determinism of any other path or card. |
| P2 FALSIFIED | The lane is VOID: the reference's step does not repeat itself on this box, and a parity gate against it must first make it repeat. | Anything about the fused path. |
| P3, P4, P5, P6 REPORTED | No licence: descriptions. | |
| any UNTESTED or VOID | Nothing is licensed by that prediction. One re-ask of the affected measurement may be registered by amendment, naming what made it UNTESTED or VOID. | |

No claim is added to `docs/claims.json` by this document. A measured row is added with its receipt, in the receipts' pull request.

**The MoEFactory reproduction.** The lock and the rule are written against transformers' Qwen3-MoE router and block, not against
e4b: the reproduction can capture R0 per micro-batch, run its rank-1 and rank-2 candidates under Variant A against its own R and C
envelope, set the would-be logs beside its replay's 9.5% to 10.2% own-router disagreement, and localise a failure with the replay
and the swaps. Not established by this lane: training quality (optimizer steps, held-out evaluation: `bench/dgrad-gate/traj_gate.py`'s
job), whether live-route flips harm training, the router's numerics under Variant A, the auxiliary loss, other fixtures and families,
and bugs in code every arm shares (`_epilogue`, fast.py 809-813; the router; attention under arm F).

## The box

- One RTX 5090 through `bench/tc1/tc1_drive.sh` with `TC1_RUNNER=rlg_run.sh` (`bench/rlg/`), as RFM and HTG run. The launch command
  is the manifest template's (`bench/rlg/rlg_manifest_template.json`); its guards are patterns the launcher checks in the launch
  tree.
- experts4bit-qlora at the launch commit (`E4B_SHA`), which holds this kit; grouped-nf4-gemm at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (HTG's Amendment 2 pin, the commit e4b's CI installs), refused before the install when
  `GNF4_SHA` is another (9); transformers 5.18.0 and bitsandbytes 0.50.2 (RFM's pins); torch as the image ships it.
- The tripwire refuses (9) before the model is fetched when an installed commit is not the pinned one, when transformers or
  bitsandbytes is not the pin, when `Experts4bit` does not resolve to the vendored class, or when the router, the MoE block or the
  fused forward does not hold the lines the lock relies on.
- A box with less than 100 GB free on `/root` is refused before the install (13, the launcher's disk code). The model fetch (10),
  the dataset (30), a failed R0 or R1 (32) and fewer than eleven receipts (11) are not registered with the driver, so the launcher
  sees 26 and acts on none of them.
- **Cost screen:** at no more than 1.00 USD/h with storage and 0.02 USD/GB of download, the worst case is 2.0 h x 1.00 + 80 GB x
  0.02 = **3.60 USD** (RFM's screen). Expected: eleven processes of about a load (44 s), a step (dgrad-gate's A6000 read 12.6 / 13.3 /
  5.1 s per step for the reference / fp32 / fused arms at 512 tokens) and a replay each, about 15 minutes, after a fetch of 57 GB;
  about 35 minutes of box. The swaps add 96 steps (about 17 minutes) only after a FAIL, the knob toggles four processes only when
  FS is beyond the envelope. Each process is bounded at 40 minutes. The launcher's deadline at 2.0 h ends any box first.
- **Two strikes.** A box that ends without its eleven receipts for a reason outside the kit (a dud box, a host fault, the deadline)
  may be rented once more with the same kit. A second such box stops the lane until an amendment names the cause.

## Stop rules

- No re-run to move a verdict.
- A failure of the load, the tripwire or the dataset is REFUSE, not a result.
- Receipts ship in their own pull request.
- The reducer is self-tested before a receipt exists (`tests/test_rlg_reduce.py`), on synthetic receipts covering at least:
  - a clean run (P1 and P2 HELD; P3, P4, P6 REPORTED; P5 UNTESTED);
  - a statistic at exactly 2e (HELD) and just above (FALSIFIED), rho above 1 inside the bar (HELD) and beyond it (FALSIFIED);
  - a comparison of zeros and an empty envelope (VOID), and a failure elsewhere still FALSIFIED;
  - clause (b) failing alone, R1's replay not equal to its step (VOID), an unrouted slice with a gradient in F (FALSIFIED) and in C
    (VOID);
  - a candidate refused by the rows-per-expert check, alone (VOID, the layer named) and beside a failing draw (FALSIFIED);
  - R2 differing in one tensor (P2 FALSIFIED, P1 VOID), R2 missing, R0 or R1 missing, R1 not reproducing R0, C2 not repeating C1,
    C1 missing, F2 missing;
  - each binding check broken in a candidate draw and in C1;
  - Variant B beyond its envelope (REPORTED) and RB not reproducing R0 (VOID); the swaps naming a site, half the swaps missing, a
    site that did not switch; the shipped defaults beyond the envelope (the knob toggles run) and a toggle with the wrong knob off.
- Stage 0 passes on the commit that launches the box.
- Anything this document did not foresee is an amendment in a sibling file, dated, before the run it affects.

## Not in scope

- Optimizer steps, training quality, held-out evaluation; the live routing; the auxiliary loss.
- The dgrad route and the delta routes grouped-nf4-gemm picks are its defaults at the pin, reported, not varied.
- Any model other than Qwen3-30B-A3B; fp16; the arena, offload, hybrid and batched training paths.
- Changing any default, gate or claim.
