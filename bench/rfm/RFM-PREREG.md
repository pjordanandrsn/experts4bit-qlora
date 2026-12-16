# RFM: are the top-k route flips between two valid forward paths the decisions with a small router margin? (e4b against itself; registered before any run)

Registered 2026-12-16 against experts4bit-qlora `c8a5ca108dd67e3bed88e7b3eb777b1b803b0670` (`main`). No grouped-nf4-gemm code is
on the measured path: both arms run bitsandbytes' dequantize and torch's GEMMs, and the box does not install the kernel package.

- **Lane: RFM** (route-flip margin), named at registration. It has no P-number.
- **Issue: #2199.** It is the work item, and it authorizes no run. A run needs an owner line on the issue that names the box
  class and a spend ceiling.
- This text is frozen at the commit that adds it, which is pushed before any measurement exists. A change after that is a dated
  amendment in a sibling file, written before the run it affects.
- No package code changes on this lane, and no default moves.

## The question

When two numerically different but equally valid forward paths route the same tokens, are the top-k flips concentrated at the
decisions whose router score gap at the top-k boundary is small?

For every (token, layer) decision of Qwen3-30B-A3B (top-8 of 128 experts), the lane records the router's margin
`m = l(8) - l(9)`, the gap between its 8th and 9th largest scores in the router's own output dtype, under arm R, and whether the
decision's top-8 SET differs under arm C. It does so twice: end to end, where each layer reads the arm's own output of the layer
before (accumulated flips), and with arm R's input to the layer below fed to both arms (local flips: one layer of the arm's
arithmetic, nothing carried from earlier layers).

## Why: the evidence, and what it cannot separate

A private reproduction of MoEFactory's rank-1 and rank-2 training of Qwen3-30B-A3B on one RTX 5090 (reports dated 2026-12-14;
they are not in this repository and cannot be checked from it; correctness archive sha256
`418482c1e43f0917ac21776e9b4b5d8ed1bc93512c107b97fa47e37396bc7bed`, replay archive sha256
`c3f79c919d9c2d78406346d47b6c0c75721924efcdfbdc4e8ec1f6c35eded48a`) compared the first micro-batch's routing, 268 tokens by 48
layers, as exact top-8 set agreement:

| comparison | exact top-8 sets agreeing |
|---|---|
| the bf16 resident reference against its own repeat | 100% |
| the reference against the same model with only the experts computed in fp32 | 79.41% (layer 0: 100%; layer 1: 95.52%) |
| the reference against the accelerated (fused) forward | 78.58% (layer 1: 93.66%; layer 45, its lowest: 68.66%) |

A replay that forced the reference's routes onto a candidate found the candidate's own router disagreeing in 25,051 to 26,929 of
263,376 token-layer decisions (9.5% to 10.2%). Gradients follow the routing, so an end-to-end gradient comparison cannot tell a
defect from the routing on which two correct paths disagree; the reproduction's next step named the router margin at the first
divergent layer. This lane measures where the disagreements sit, on e4b's own reference path.

## What exists today (read from source at the pinned commit)

- `ExpertsLoRA.forward` (`experts4bit_qlora/lora.py`) reads `compute_dtype = base.compute_dtype` on every call and casts its input
  to it (679-680), accumulates in fp32 (704), multiplies each expert's output by its routing weight (766), adds it with
  `index_add_` (767) and returns in the input's dtype (770).
- Each expert projection is `self.base._project(...)` (669): the vendored `ExpertsNbit._project`
  (`experts4bit_qlora/_vendor/experts.py`, 460-467) dequantizes that expert to `compute_dtype` (`_dequantize_expert`, 429-458,
  `F.dequantize_4bit` at 458) and runs `F.linear` (99). `compute_dtype` is a plain attribute (234), documented as "the dtype
  expert weights are dequantized to for the matmul" (178-179). bitsandbytes 0.50.2 ships no `Experts4bit`, so the package
  resolves the vendored class (`experts4bit_qlora/__init__.py`, 45-52).
- The streaming loader builds every expert stack with `compute_dtype=dtype`, the load's dtype (`loader.py`, 1878-1882), under an
  `ExpertsLoRA` whose `B` starts at zero (`lora.py`, 515 and 517), so the adapter's delta (598) is identically zero.
- With no engine attached, `_delegate_to_base` is False (523-556), so the forward is the per-expert reference loop.
- Under `no_grad` in eval mode on CUDA, an expert that receives exactly one token takes bitsandbytes' GEMV instead of the
  dequantize path (631, 731) unless `E4B_INFER_GEMV=0` (103-105). The P67 order switch, `E4B_REFERENCE_EXPERT_ORDER`, re-orders
  the expert loop when set and counts its calls (130-143, 715).
- transformers 5.18.0's `Qwen3MoeTopKRouter.forward` (`modeling_qwen3_moe.py`): `router_logits = F.linear(hidden_states,
  self.weight)` (260) in the input's dtype, bf16 here; `softmax(router_logits, dtype=torch.float)` (261); `torch.topk` on those
  fp32 probabilities (262). The MoE block hands the selected indices to `self.experts` (279-280). The decoder stack calls each
  layer with the hidden states as its first positional argument (495-496).

## The arms

One load, one attribute. The process's `--arm` selects it, and the receipt records it.

| arm | expert compute | how |
|---|---|---|
| **R** | bf16, as loaded (the reference) | every expert base keeps `compute_dtype = torch.bfloat16` |
| **C** | fp32 | `base.compute_dtype = torch.float32` on all 48 expert bases, set once after the load |

**Arm C is legitimate, from source.** It is the documented attribute (178-179) set to another dtype, read on every call
(679-680). Arm C dequantizes the SAME NF4 bytes to fp32 rather than bf16, runs the two expert GEMMs, SiLU and the gate-times-up
product in fp32 rather than bf16, and multiplies by the routing weight in fp32. Both arms accumulate in fp32 and return bf16. The
router, attention, norms, embeddings and residual adds are the same modules in the same dtype. Arm C is the more precise
evaluation of the same quantized function, the counterpart of the reproduction's fp32-experts arm.

Not chosen: the fused grouped path (it needs the kernel package, and `ExpertsLoRA` reaches it only through `_delegate_to_base`
with a zero adapter; it changes the kernel, the grouping and the cast points at once, where arm C changes one dtype); the P67
order switch (exact in real arithmetic, a smaller perturbation, kept for another lane); `E4B_HYBRID_TRAIN_GATHER` (its forward is
byte-equal, HTG's P1).

**Held fixed in both arms**, each checked by the receipt:
- `E4B_INFER_GEMV=0`: no single-row expert takes the GEMV kernel, so both arms run the dequantize path for every expert. Without
  it, a single-row expert would take a kernel in one arm that the other dtype's probe may refuse.
- `E4B_REFERENCE_EXPERT_ORDER` unset, and its call counter at 0.
- `torch.backends.cuda.matmul.allow_tf32 = False` and `torch.set_float32_matmul_precision("highest")`: otherwise arm C's GEMMs
  would run in TF32. The bf16 reduced-precision-reduction flag is left at torch's default and recorded.
- `model.eval()`, everything under `torch.no_grad()`, no gradient checkpointing.

## The load

`Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` (SV1's and HTG's pin), loaded by
`load_moe_4bit_streaming(snapshot, "cuda", torch.bfloat16, r=8, alpha=16, quant_type="nf4")`: NF4 experts resident on the GPU at
the default blocksize of 64, every other weight in bf16 as the checkpoint holds it. The router's logits are therefore bf16.

**Why the resident load and not the NF4 arena.** The arena load builds the experts on `meta` and reaches them only through the
hybrid tier's grouped kernels (HTG's load), whose per-bus dtypes are fixed; it has no switch to fp32 expert compute. The resident
load fits one 32 GB card: the NF4 experts are 16.3 GB (HTG's bake of the same checkpoint: 6,144 rows,
`bench/htg/receipts/htg-5090-1/logs/bake.log`) and the bf16 attention, embeddings and head about 3 GB more; arm C's fp32 copy of
one expert at a time is under 20 MB. A resident load of the same model on an RTX 5090 took 43.9 s
(`bench/h2h-2026-10-02/tc1/receipts/tc1-5090-14/logs/run_qwen3native_e4b_fused_attn4_m.log`, line 12).

## The fixture: real text

- **Text:** `ds_alpaca.json` as `bench/tp4/tp4_alpaca.py` builds it from `unsloth/alpaca-cleaned` (a public dataset, no gated
  download) at its pinned revision and source hash, sha256 **`5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb`**,
  the value `bench/tc1/tc1_run.sh` registers (line 81) and many TC1 boxes reproduced. `bench/tc1/tc1_drive.sh` stages the builder
  (line 29).
- **Tokens:** the `train` rows in stored order, each rendered with `bench/tp4/tp4_arm.py`'s `ALPACA_PROMPT` (144-146; an empty
  Input slot when a row has none), tokenized with no special tokens added and followed by the tokenizer's `eos_token_id`,
  concatenated; the first 2,048 ids, as 8 sequences of 256. No padding, no attention mask: causal attention over each sequence.
- So **98,304 decisions per pass** (2,048 tokens by 48 layers): 96,256 local decisions (layers 1 to 47) and as many accumulated.
- Every process records the sha256 of the 2,048 ids (int64, little-endian). It is not pinned here: it needs the tokenizer at the
  pinned revision, which only the box fetches. The four processes must agree, or the run is VOID.

## Processes, in this order

Each is its own process with its own receipt: **R1** `route --arm R --draw 1`, **C1** `route --arm C --draw 1`, **R2**
`route --arm R --draw 2`, **C2** `route --arm C --draw 2`. Each one loads the model, sets its arm and runs three passes of the
decoder stack, `model.model(input_ids=ids, use_cache=False)` (the LM head is not run), in this order:

1. **full**: the plain forward. In R1 only, a forward pre-hook on every decoder layer saves that layer's input (bf16, `[8, 256,
   2048]`), and the 48 inputs and the 48 layers' router logits are written to a work directory outside the driver's copy, their
   sha256 in R1's receipt. Every later process checks both files against those hashes before using them.
2. **local 0**: a forward pre-hook replaces the input of every decoder layer with an even index with R1's saved input to that
   layer. The router of each odd layer `L` then reads arm X's layer `L - 1` applied to R1's input: the local decisions of layers
   1, 3, ..., 47.
3. **local 1**: the same at every odd layer: the local decisions of layers 2, 4, ..., 46.

Layer 0 has no local decision: its router reads the embeddings, the same in every arm and pass.

**Recorded, per pass, layer and token:** the router's selected set (its `router_indices`, sorted) and, per layer, the sha256 of
the router's bf16 logits. R1's full pass also records, per decision: `l(8)` and `l(9)`, the 8th and 9th largest bf16 logits
(exactly, as fp32); `p(8)` and `p(9)`, the same ranks of the router's own fp32 softmax (the call at line 261); and the margin of an
fp32 recomputation of the same logits, `s(8) - s(9)` from `F.linear` of the router's bf16 input and weight in fp32 with TF32 off.
Every pass also records, per layer, against R1's logits: the share of the 2,048 x 128 logits whose bf16 value differs, and the
largest and mean absolute difference (description only).

**Definitions.**
- A **flip** at decision `(t, L)`: the arm's top-8 set differs from R1's full pass as a set.
- **Accumulated** flips at layer `L`: C1's full pass against R1's full pass. **Local** flips at layer `L >= 1`: C1's local pass for
  `L` against R1's full pass.
- **Margin** `m = l(8) - l(9)`: the exact difference of two bf16 values, taken in fp64. A tie is `m = 0`.
- **ulp** `u`: the larger of the bf16 spacings at `l(8)` and `l(9)`, where the spacing at `v` is `2^(floor(log2 |v|) - 7)`.
- **Bottom decile** `D10(L)`: the 205 decisions (`ceil(0.1 x 2048)`) of layer `L` with the smallest fp32-recomputed margin
  `s(8) - s(9)` under R1, ties broken by token index. It is ranked on the recomputation because the router's bf16 margins sit on
  a grid a few hundredths of a logit wide and tie: when more than a tenth of a layer's decisions tie, no bf16 value splits off
  its lowest tenth.

## Binding checks, each VOIDs what its own process measured

- **The arm took.** Arm C switched 48 expert bases and arm R switched none, and every base held the arm's dtype. A pass-through
  counter around each base's `_project` counts calls by `(compute_dtype, input dtype)`: in every pass and layer, the calls in the
  arm's dtype equal twice the number of distinct experts in that layer's sets (gate_up and down per expert hit), and there is no
  call in any other dtype.
- **The environment.** `E4B_INFER_GEMV=0`; `E4B_REFERENCE_EXPERT_ORDER` unset and `reference_order_stats()["calls"] == 0`;
  TF32 off; fp32 matmul precision `highest`.
- **The model and the fixture.** 48 layers, 128 experts, top-8; the router's logits are bf16 and every recorded `l(8)`, `l(9)` is
  a bf16 value; the dataset's sha256 is the registered one; the four processes agree on the token ids and on the versions block;
  R1's two work files match R1's hashes in every process.
- **The injection is faithful.** In every local pass of every process, 24 layers are injected and each injected layer's sets and
  logit bytes equal R1's full pass. Layer 0's sets and logits equal R1's full pass in every pass of every process. C's local
  decision at layer 1 equals its full pass's at layer 1, sets and logits: both read layer 0 applied to the same embeddings.

## Predictions

| id | prediction | verdict rule |
|---|---|---|
| **P1** | Local flips are far rarer than accumulated ones. **(a)** Pooled over layers 2 to 47, the local flip rate is at most **0.5** times the accumulated flip rate. **(b)** The local rate is below the accumulated rate at no fewer than **42 of the 46** layers 2 to 47. | HELD if (a) and (b); otherwise FALSIFIED. UNTESTED if layers 2 to 47 hold no accumulated flip. |
| **P2** | Local flips concentrate at small margins. Over C1's local flips, layers 1 to 47: **(a)** at least **0.50** of them lie in their layer's bottom decile `D10(L)`; **(b)** at least **0.90** of them have `m <= 4u` (four bf16 ulps). | HELD if (a) and (b); otherwise FALSIFIED. UNTESTED below **200** local flips. |
| **P3** | Arm R repeats itself exactly. Every arm R pass, R1's local passes and all three of R2's, has the same sets and the same logit bytes as R1's full pass at every layer: same sets, same margins. | HELD or FALSIFIED. VOID if R2's receipt is missing or does not bind. |
| **P4** | Description, no bar: flip rate by margin decile per layer, local and accumulated. | Reported when P3 is HELD and C1 binds. |

**The lane is VOID unless P3 is HELD:** P1 and P2 are then VOID too, since the reference does not define one routing. **Arm C
must repeat itself the same way**, C2's three passes equal to C1's at every layer, sets and logits: otherwise P1 and P2 are
UNTESTED, because the perturbation is not one function. A missing or non-binding R1 VOIDs everything; a missing or non-binding C1
or C2 VOIDs P1 and P2.

**P4's tables:** per layer 1 to 47, local and accumulated flips by decile of `s(8) - s(9)`; pooled, flips by bf16 margin in ulps
(`0`, `(0, 1]`, `(1, 2]`, `(2, 4]`, `(4, 8]`, `(8, 16]`, above 16); pooled, flips by decile of `p(8) - p(9)` and by decile of the
bf16 margin itself (ties included in the decile they fall in, the bin's real size reported); per layer, the flip rates, the share
of ties, and the logit-difference description; for each flip, how many of the 8 experts changed. P2's two shares are also
reported for the accumulated flips, without a bar.

**Where the numbers come from.** None is fitted to a measurement of margins: the reproduction recorded none, and no box has run
this kit.
- **P1's 0.5.** In the reproduction's fp32-experts arm, layer 1's 4.48% of flipped sets is a local rate by construction (only
  layer 0's expert arithmetic differs below it), and the pooled rate over 48 layers is 20.59%, about 21.0% over layers 1 to 47. If
  every layer's local rate were layer 1's, the ratio would be about 0.21. The bar allows local rates up to about 2.3 times layer
  1's. The text, batch and length differ from the reproduction's, so the bar borrows the scale, not the ratio.
- **P1's 42 of 46.** The accumulated perturbation at layer `L` contains the local one plus everything carried from below, so a
  layer whose local rate is not below its accumulated rate is expected only near the bottom of the stack, where the two are
  close. Four layers of slack are for those.
- **P2's 0.50.** Five times the 0.10 a margin-blind flip would land in the bottom decile.
- **P2's 4 ulps and 0.90.** A flip needs the change in the boundary pair's scores to exceed the margin, and topk reads bf16
  logits whose grid near the boundary is a few hundredths of a logit. A one-layer perturbation that flips about 4.5% of the sets
  (the reproduction's layer 1) is small against that grid, so its flips should sit within a few grid steps of a tie. The 0.90
  leaves a tenth of the flips for the decisions where several experts sit near the boundary at once.
- **P2's 200.** At layer 1's 4.48%, 47 layers of 2,048 decisions would give about 4,300 local flips. Under 200, the shares are not
  read.

## What a result licenses

The licences are about how e4b's accelerated paths and the MoEFactory reproduction gate correctness. This lane changes no gate;
each licence is a proposal a later pull request may cite.

| outcome | licence |
|---|---|
| P1 HELD | End-to-end route agreement is not a correctness gate: on this model two valid paths diverge mostly by accumulation. Gradient and output parity are compared with the routing locked to the reference's sets. |
| P1 FALSIFIED | Most flips arise within one layer's arithmetic, not by accumulation. Locking the routing is still how parity is compared; the local flip rate, not the end-to-end overlap, is the quantity a gate would bound, and this lane licenses no bar on it. |
| P2 HELD | A local route check (each layer fed the reference's input) may accept a flip where the reference's margin is at most 4 bf16 ulps and treat a local flip above it as a defect signal. Its false-alarm rate on a valid path is the measured share of local flips above 4 ulps (at most 10% by the bar). |
| P2 FALSIFIED | No margin threshold is licensed: valid flips are not confined to small margins. |
| P1 and P2 both HELD | Both of the above: lock routing for parity, and gate route flips only above 4 ulps of the reference's margin, measured locally. |
| any UNTESTED or VOID | Nothing is licensed by that prediction. One re-ask of the affected measurement may be registered by amendment, naming what made it UNTESTED or VOID. |

No claim is added to `docs/claims.json` by this document. A measured row is added with its receipt, in the receipts' pull request.

## The box

- One RTX 5090 through `bench/tc1/tc1_drive.sh` with `TC1_RUNNER=rfm_run.sh` (`bench/rfm/`), as HTG ran.
- experts4bit-qlora at the launch commit (`E4B_SHA`), which holds this kit. transformers 5.18.0 and bitsandbytes 0.50.2 (SV1's
  and HTG's pins); torch as the image ships it. grouped-nf4-gemm is not installed.
- The box script's tripwire refuses (exit 9) before the model is fetched when the installed e4b is not `E4B_SHA`, when
  transformers or bitsandbytes is not the pin, when `Experts4bit` does not resolve to the vendored class, when the router's code
  is not the cited lines, or when `E4B_INFER_GEMV` is not 0.
- A box with less than 100 GB free on `/root` is refused before the install (13, the launcher's disk code). The model fetch (10),
  the dataset (30), a failed R1 (32) and fewer than four receipts (11) are not registered with the driver, so the launcher sees 26
  and acts on none of them. A failed R1 stops the box: every later process reads R1's files.
- R1's work files (about 430 MB) live outside the driver's copy, and every exit removes them.
- **Cost screen:** at no more than 1.00 USD/h with storage and 0.02 USD/GB of download, the worst case is 2.0 h x 1.00 + 80 GB x
  0.02 = **3.60 USD**. The expected box is about 20 minutes of runner log, as HTG's (its box: about 19 minutes, USD 0.473), most of
  it the 57 GB fetch. Each process is bounded at 40 minutes.

## Stop rules

- No re-run to move a verdict.
- A failure of the load, the tripwire or the dataset is REFUSE, not a result.
- Receipts ship in their own pull request.
- The reducer is self-tested before a receipt exists, on synthetic receipts covering at least:
  - a clean run (P1, P2, P3 HELD);
  - R2 differing at one decision, and R2 differing only in its logit bytes (P3 FALSIFIED, P1 and P2 VOID);
  - R2 missing (P3 VOID, P1 and P2 VOID); R1 missing (all VOID);
  - C2 differing from C1 (P1 and P2 UNTESTED); C2 missing (P1 and P2 VOID);
  - arm C with one base left at bf16, and arm C with a `_project` call in bf16 (VOID);
  - an injected layer that differs from R1, layer 0 differing, and C's local layer 1 differing from its full pass (VOID);
  - P1 at a pooled ratio of 0.51 (FALSIFIED) and 0.50 (HELD); 41 of 46 layers (FALSIFIED) and 42 (HELD); no accumulated flip
    (UNTESTED);
  - P2 at a decile share of 0.49 (FALSIFIED) and 0.50 (HELD); an ulp share of 0.89 (FALSIFIED) and 0.90 (HELD); 199 local flips
    (UNTESTED);
  - a wrong dataset hash, disagreeing token ids, disagreeing versions, `E4B_INFER_GEMV` not 0, a counted order switch, TF32 on,
    and a non-bf16 router (VOID).
- Anything this document did not foresee is an amendment in a sibling file, dated, before the run it affects.

## Not in scope

- Gradients, training steps and optimizers: this lane measures forward routing only.
- The fused, batched, hybrid and arena paths; any kernel; fp16; any model other than Qwen3-30B-A3B.
- Which arm is nearer a true routing. Both are valid; the lane measures where they disagree.
- Changing any default, gate or claim.
